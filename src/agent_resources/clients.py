"""Runtime detection (Kaggle/Colab/Local), secret resolution, HTTP/2 clients, and AIMD adaptive concurrency."""
from __future__ import annotations

import asyncio
import atexit
import hashlib
import json
import os
import random
import shutil
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar

import httpx
import polars as pl
from loguru import logger
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter
from tenacity.wait import wait_base
from tqdm.auto import tqdm

T = TypeVar("T")

IS_KAGGLE = Path("/kaggle/working").exists()
IS_COLAB = "COLAB_RELEASE_TAG" in os.environ
USE_GOOGLE_DRIVE = False
ENABLE_CAMOUFOX_FALLBACK = False
KAGGLE_DATASET_SLUG = "wyattowalsh/agent-resources-db"

if IS_KAGGLE:
    WORK_DIR = Path("/kaggle/working")
    ALEMBIC_DIR = Path("/tmp/agent_resources_alembic")
elif IS_COLAB and USE_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK_DIR = Path("/content/drive/MyDrive/agent-resources")
    ALEMBIC_DIR = WORK_DIR / ".alembic"
else:
    WORK_DIR = Path("./agent-resources-out")
    ALEMBIC_DIR = WORK_DIR / ".alembic"

WORK_DIR.mkdir(parents=True, exist_ok=True)
ALEMBIC_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = WORK_DIR / "agent_resources_medallion.db"


def seed_kaggle_input_db(dataset_slug: str = KAGGLE_DATASET_SLUG) -> Path | None:
    """Seed working SQLite DB from mounted Kaggle Dataset input (or kagglehub fallback) for incremental runs."""
    if DB_PATH.exists():
        return DB_PATH
    if IS_KAGGLE:
        for prev_db in Path("/kaggle/input").glob("*/agent_resources_medallion.db"):
            shutil.copy2(prev_db, DB_PATH)
            logger.success(f"Seeded incremental DB from mounted Kaggle input: {prev_db}")
            return DB_PATH
        try:
            import kagglehub
            downloaded = Path(kagglehub.dataset_download(dataset_slug, path="agent_resources_medallion.db"))
            if downloaded.exists():
                shutil.copy2(downloaded, DB_PATH)
                logger.success(f"Seeded incremental DB via kagglehub ({dataset_slug})")
                return DB_PATH
        except Exception as e:
            logger.info(f"Cold start: no prior Kaggle dataset DB found ({type(e).__name__}); initializing fresh DB.")
    return None


pl.Config.set_tbl_rows(40)
pl.Config.set_fmt_str_lengths(90)

logger.remove()
logger.add(
    lambda msg: tqdm.write(msg, end=""),
    level="INFO",
    colorize=True,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <7}</level> | {message}",
)


def utcnow() -> datetime:
    return datetime.now(UTC)


def ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def payload_sha256(obj: object) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str) if not isinstance(obj, str) else obj
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def get_secret(secret_names: tuple[str, ...], label: str) -> str | None:
    if IS_KAGGLE:
        try:
            from kaggle_secrets import UserSecretsClient
            ksc = UserSecretsClient()
            for name in secret_names:
                try:
                    val = ksc.get_secret(name)
                    if val and val.strip():
                        logger.success(f"Loaded {label} from Kaggle Secrets ({name})")
                        return val.strip()
                except Exception:
                    continue
        except ImportError:
            pass

    if IS_COLAB:
        try:
            from google.colab import userdata
            for name in secret_names:
                try:
                    val = userdata.get(name)
                    if val and val.strip():
                        logger.success(f"Loaded {label} from Colab Secrets ({name})")
                        return val.strip()
                except userdata.NotebookAccessError:
                    logger.error(f"Colab Secret '{name}' exists, but notebook access is off.")
                    raise
                except Exception:
                    continue
        except ImportError:
            pass

    for name in secret_names:
        if val := os.getenv(name):
            logger.info(f"Loaded {label} from env ({name})")
            return val.strip()

    logger.warning(f"No {label} found in secrets {secret_names} or env.")
    return None


GITHUB_TOKEN = get_secret(("GITHUB_TOKEN", "GH_TOKEN", "GITHUB_PAT"), "GitHub token")
GLAMA_API_KEY = get_secret(("GLAMA_API_KEY", "GLAMA_TOKEN", "GLAMA_KEY"), "Glama API key")


def _parse_reset_delay(raw_val: str | float | int, min_s: float = 2.0, max_s: float = 300.0) -> float | None:
    """Parse either relative seconds (e.g. '12') or Unix epoch timestamp (e.g. '1796535000') safely."""
    try:
        val = float(raw_val)
    except (TypeError, ValueError):
        return None
    if val != val:  # NaN check
        return None
    wait_s = (val - time.time()) if val > 1_000_000_000 else val
    return min(max(wait_s + 1.0, min_s), max_s)


def _is_gh_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code == 403:
            hdrs = exc.response.headers
            return (
                hdrs.get("X-RateLimit-Remaining") == "0"
                or "Retry-After" in hdrs
                or "rate limit" in exc.response.text.lower()
            )
        return code in (429, 500, 502, 503, 504)
    return False


class WaitGitHubRateLimit(wait_base):
    def __init__(self) -> None:
        self._fallback = wait_exponential_jitter(initial=2, max=60)

    def __call__(self, retry_state) -> float:
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        if isinstance(exc, httpx.HTTPStatusError):
            hdrs = exc.response.headers
            if "Retry-After" in hdrs:
                if (d := _parse_reset_delay(hdrs["Retry-After"], min_s=2.0, max_s=300.0)) is not None:
                    return d
            if hdrs.get("X-RateLimit-Remaining") == "0" and "X-RateLimit-Reset" in hdrs:
                if (d := _parse_reset_delay(hdrs["X-RateLimit-Reset"], min_s=5.0, max_s=300.0)) is not None:
                    return d
        return self._fallback(retry_state)


def _is_registry_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError, TimeoutError, ConnectionError)):
        return True
    resp = getattr(exc, "response", None)
    if resp is not None:
        code = getattr(resp, "status_code", None)
        return code in (429, 500, 502, 503, 504)
    if type(exc).__module__.startswith("curl_cffi"):
        return True
    return False


class WaitStandardRateLimit(wait_base):
    def __init__(self) -> None:
        self._fallback = wait_exponential_jitter(initial=1, max=30)

    def __call__(self, retry_state) -> float:
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        resp = getattr(exc, "response", None) if exc is not None else None
        if resp is not None:
            hdrs = getattr(resp, "headers", {}) or {}
            for key in ("RateLimit-Reset", "Retry-After"):
                if key in hdrs:
                    if (d := _parse_reset_delay(hdrs[key], min_s=2.0, max_s=300.0)) is not None:
                        return d
        return self._fallback(retry_state)


def _log_retry(retry_state) -> None:
    exc = retry_state.outcome.exception()
    sleep_s = retry_state.next_action.sleep if retry_state.next_action else 0.0
    logger.warning(f"Attempt {retry_state.attempt_number} failed ({type(exc).__name__}); retrying in {sleep_s:.1f}s")


# ==============================================================================
# AIMD ADAPTIVE CONCURRENCY + SMART BACKOFF CONTROLLER (HTTP/2 Async)
# ==============================================================================
class AdaptiveRateController:
    """Additive-Increase / Multiplicative-Decrease (AIMD) concurrency & spacing controller for HTTP/2."""

    def __init__(
        self,
        max_concurrency: int = 6,
        min_concurrency: int = 1,
        base_delay_s: float = 0.08,
        max_delay_s: float = 8.0,
    ) -> None:
        self.max_concurrency = max(1, max_concurrency)
        self.min_concurrency = max(1, min(min_concurrency, self.max_concurrency))
        self.current_limit = self.max_concurrency
        self.base_delay_s = max(0.0, base_delay_s)
        self.current_delay_s = self.base_delay_s
        self.max_delay_s = max(self.base_delay_s, max_delay_s)
        self._ok_streak = 0
        self._cooldown_until = 0.0

    def record_success(self) -> None:
        self._ok_streak += 1
        if self._ok_streak >= 8:
            self._ok_streak = 0
            if self.current_limit < self.max_concurrency:
                self.current_limit += 1
            self.current_delay_s = max(self.base_delay_s, round(self.current_delay_s * 0.85, 4))

    def record_throttle(self, retry_after_s: float | None = None) -> float:
        self._ok_streak = 0
        self.current_limit = max(self.min_concurrency, self.current_limit // 2)
        self.current_delay_s = min(self.max_delay_s, max(self.current_delay_s * 2.0, 0.5))
        jitter = random.uniform(0.2, 1.0)
        wait_s = (retry_after_s if retry_after_s is not None else self.current_delay_s) + jitter
        self._cooldown_until = max(self._cooldown_until, time.monotonic() + wait_s)
        return wait_s

    async def wait_turn(self) -> None:
        now = time.monotonic()
        if self._cooldown_until > now:
            await asyncio.sleep(self._cooldown_until - now)
        if self.current_delay_s > 0:
            await asyncio.sleep(self.current_delay_s * random.uniform(0.85, 1.15))


def run_async(coro: Awaitable[T]) -> T:
    """Run an async coroutine safely in both standard Python and active Jupyter/Kaggle event loops."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)  # type: ignore[arg-type]
    import nest_asyncio
    nest_asyncio.apply()
    return loop.run_until_complete(coro)


async def async_http2_map(
    items: list[T],
    base_url: str,
    headers: dict[str, str],
    worker: Callable[[httpx.AsyncClient, T], Awaitable[object]],
    controller: AdaptiveRateController,
    desc: str = "HTTP/2 async fetch",
) -> list[tuple[T, object | None, BaseException | None]]:
    """Execute concurrent HTTP/2 requests with AIMD adaptive throttling and retry backoff."""
    if not items:
        return []
    results: list[tuple[T, object | None, BaseException | None]] = []
    sem = asyncio.Semaphore(controller.max_concurrency)
    pbar = tqdm(total=len(items), desc=desc)

    limits = httpx.Limits(max_connections=controller.max_concurrency * 2, max_keepalive_connections=controller.max_concurrency)
    async with httpx.AsyncClient(
        base_url=base_url,
        headers=headers,
        http2=True,
        timeout=httpx.Timeout(30.0),
        limits=limits,
        follow_redirects=True,
    ) as client:
        async def _run_one(item: T) -> tuple[T, object | None, BaseException | None]:
            async with sem:
                for attempt in range(1, 6):
                    await controller.wait_turn()
                    try:
                        val = await worker(client, item)
                        controller.record_success()
                        pbar.update(1)
                        return item, val, None
                    except httpx.HTTPStatusError as exc:
                        code = exc.response.status_code
                        if code in (404, 410, 451):
                            pbar.update(1)
                            return item, None, exc
                        if _is_gh_retryable(exc) or _is_registry_retryable(exc):
                            hdrs = exc.response.headers
                            ra = _parse_reset_delay(hdrs.get("Retry-After") or hdrs.get("RateLimit-Reset") or hdrs.get("X-RateLimit-Reset") or "")
                            wait_s = controller.record_throttle(ra)
                            logger.warning(f"[{desc}] HTTP {code} (attempt {attempt}/5); AIMD backoff {wait_s:.1f}s")
                            if attempt < 5:
                                continue
                        pbar.update(1)
                        return item, None, exc
                    except (httpx.TimeoutException, httpx.TransportError) as exc:
                        wait_s = controller.record_throttle()
                        logger.warning(f"[{desc}] {type(exc).__name__} (attempt {attempt}/5); backoff {wait_s:.1f}s")
                        if attempt < 5:
                            continue
                        pbar.update(1)
                        return item, None, exc
                    except Exception as exc:
                        pbar.update(1)
                        return item, None, exc
                pbar.update(1)
                return item, None, RuntimeError("Exhausted retries")

        try:
            gathered = await asyncio.gather(*(_run_one(it) for it in items))
            results.extend(gathered)
        finally:
            pbar.close()
    return results


# ==============================================================================
# SYNC HTTP/2 CLIENTS (FOR SEQUENTIAL CURSOR PAGINATION)
# ==============================================================================
_CLIENTS: dict[str, httpx.Client] = {}


def get_http_client(name: str, base_url: str, headers: dict[str, str]) -> httpx.Client:
    c = _CLIENTS.get(name)
    if c is None or c.is_closed:
        c = httpx.Client(
            base_url=base_url,
            headers=headers,
            http2=True,
            timeout=httpx.Timeout(30.0),
            follow_redirects=True,
        )
        _CLIENTS[name] = c
    return c


GH_HEADERS = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
if GITHUB_TOKEN:
    GH_HEADERS["Authorization"] = f"Bearer {GITHUB_TOKEN}"

GLAMA_HEADERS = {"Accept": "application/json"}
if GLAMA_API_KEY:
    GLAMA_HEADERS["Authorization"] = f"Bearer {GLAMA_API_KEY}"

PUBLIC_JSON_HEADERS = {"Accept": "application/json", "User-Agent": "agent-resources-medallion/0.2"}


@retry(retry=retry_if_exception(_is_gh_retryable), wait=WaitGitHubRateLimit(), stop=stop_after_attempt(6), before_sleep=_log_retry, reraise=True)
def gh_get(path: str, params: dict | None = None) -> dict:
    resp = get_http_client("github", "https://api.github.com", GH_HEADERS).get(path, params=params)
    resp.raise_for_status()
    return resp.json()


@retry(retry=retry_if_exception(_is_gh_retryable), wait=WaitGitHubRateLimit(), stop=stop_after_attempt(6), before_sleep=_log_retry, reraise=True)
def gh_get_raw(path: str) -> str:
    resp = get_http_client("github", "https://api.github.com", GH_HEADERS).get(
        path, headers={"Accept": "application/vnd.github.raw+json"}
    )
    resp.raise_for_status()
    return resp.text


@retry(retry=retry_if_exception(_is_registry_retryable), wait=WaitStandardRateLimit(), stop=stop_after_attempt(5), before_sleep=_log_retry, reraise=True)
def glama_get(path: str, params: dict | None = None) -> dict:
    if not GLAMA_API_KEY:
        raise RuntimeError("GLAMA_API_KEY missing.")
    resp = get_http_client("glama", "https://glama.ai/api/mcp", GLAMA_HEADERS).get(path, params=params)
    resp.raise_for_status()
    return resp.json()


@retry(retry=retry_if_exception(_is_registry_retryable), wait=WaitStandardRateLimit(), stop=stop_after_attempt(5), before_sleep=_log_retry, reraise=True)
def pulsemcp_get(path: str, params: dict | None = None) -> dict:
    resp = get_http_client("pulsemcp", "https://api.pulsemcp.com", PUBLIC_JSON_HEADERS).get(path, params=params)
    resp.raise_for_status()
    return resp.json()


@retry(retry=retry_if_exception(_is_registry_retryable), wait=WaitStandardRateLimit(), stop=stop_after_attempt(5), before_sleep=_log_retry, reraise=True)
def official_mcp_get(path: str, params: dict | None = None) -> dict:
    resp = get_http_client("official_mcp", "https://registry.modelcontextprotocol.io", PUBLIC_JSON_HEADERS).get(path, params=params)
    resp.raise_for_status()
    return resp.json()


@retry(retry=retry_if_exception(_is_registry_retryable), wait=WaitStandardRateLimit(), stop=stop_after_attempt(4), before_sleep=_log_retry, reraise=True)
def stealth_get_text(url: str) -> str:
    """Tier-2 TLS/HTTP2 browser-impersonated fetch via curl_cffi (with retries), falling back to httpx."""
    try:
        from curl_cffi import requests as cffi_requests
        resp = cffi_requests.get(url, impersonate="chrome", timeout=30)
        resp.raise_for_status()
        return resp.text
    except ImportError:
        resp = get_http_client("raw", "https://mcp.so", PUBLIC_JSON_HEADERS).get(url)
        resp.raise_for_status()
        return resp.text


def close_all_clients() -> None:
    for c in _CLIENTS.values():
        if not c.is_closed:
            c.close()
    _CLIENTS.clear()


atexit.register(close_all_clients)


async def _crawlee_camoufox_async(urls: list[str]) -> dict[str, str]:
    from camoufox import AsyncNewBrowser
    from crawlee.browsers import BrowserPool, PlaywrightBrowserController, PlaywrightBrowserPlugin
    from crawlee.crawlers import PlaywrightCrawler, PlaywrightCrawlingContext

    class CamoufoxPlugin(PlaywrightBrowserPlugin):
        async def new_browser(self) -> PlaywrightBrowserController:
            if not self._playwright:
                raise RuntimeError("Playwright browser plugin is not initialized.")
            return PlaywrightBrowserController(
                browser=await AsyncNewBrowser(self._playwright, headless=True),
                max_open_pages_per_browser=1,
                header_generator=None,
            )

    results: dict[str, str] = {}
    crawler = PlaywrightCrawler(browser_pool=BrowserPool(plugins=[CamoufoxPlugin()]), max_requests_per_crawl=len(urls))

    @crawler.router.default_handler
    async def handler(context: PlaywrightCrawlingContext) -> None:
        results[context.request.url] = await context.page.content()

    await crawler.run(urls)
    return results


def stealth_browser_fetch(urls: list[str]) -> dict[str, str]:
    if not ENABLE_CAMOUFOX_FALLBACK:
        return {}
    return run_async(_crawlee_camoufox_async(urls))
