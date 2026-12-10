"""Runtime detection (Kaggle/Colab/Local), secret resolution, HTTP/2 clients, and AIMD adaptive concurrency."""
from __future__ import annotations

import asyncio
import atexit
import hashlib
import inspect
import json
import math
import os
import random
import shutil
import sqlite3
import time
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, TypeVar

import httpx
import polars as pl
from loguru import logger
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter
from tenacity.wait import wait_base
from tqdm.auto import tqdm

from ._version import __version__

T = TypeVar("T")

IS_KAGGLE = Path("/kaggle/working").exists()
IS_COLAB = "COLAB_RELEASE_TAG" in os.environ
USE_GOOGLE_DRIVE = False
ENABLE_CAMOUFOX_FALLBACK = False
KAGGLE_DATASET_SLUG = "wyattowalsh/agent-resources-db"
KAGGLE_INPUT_ROOT = Path("/kaggle/input")

if IS_KAGGLE:
    WORK_DIR = Path("/kaggle/working")
    ALEMBIC_DIR = Path("/tmp/agent_resources_alembic")
elif IS_COLAB and USE_GOOGLE_DRIVE:  # pragma: no cover
    from google.colab import drive  # ty: ignore[import-not-found]
    drive.mount("/content/drive")
    WORK_DIR = Path("/content/drive/MyDrive/agent-resources")
    ALEMBIC_DIR = WORK_DIR / ".alembic"
else:
    WORK_DIR = Path("./agent-resources-out")
    ALEMBIC_DIR = WORK_DIR / ".alembic"

DB_PATH = WORK_DIR / "agent_resources_medallion.db"


def ensure_work_dirs() -> None:
    """Create working and Alembic directories lazily (avoids import-time filesystem side effects)."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    ALEMBIC_DIR.mkdir(parents=True, exist_ok=True)


def _sqlite_quick_check(path: Path) -> bool:
    """Return True only if ``path`` is a valid, uncorrupted SQLite database."""
    try:
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
            row = conn.execute("PRAGMA quick_check;").fetchone()
            return bool(row and str(row[0]).lower() == "ok")
    except Exception:
        return False


def seed_kaggle_input_db(dataset_slug: str = KAGGLE_DATASET_SLUG) -> Path | None:
    """Seed working SQLite DB from mounted Kaggle Dataset input (or kagglehub fallback) with integrity verification."""
    ensure_work_dirs()
    if DB_PATH.exists():
        if _sqlite_quick_check(DB_PATH):
            return DB_PATH
        logger.warning(f"Existing DB {DB_PATH} failed PRAGMA quick_check; removing and starting clean.")
        DB_PATH.unlink(missing_ok=True)
    if IS_KAGGLE:
        slug_tail = dataset_slug.split("/")[-1].lower()
        candidates = sorted(
            KAGGLE_INPUT_ROOT.glob("*/agent_resources_medallion.db"),
            key=lambda p: (slug_tail not in p.parent.name.lower(), str(p)),
        )
        for prev_db in candidates:
            if not _sqlite_quick_check(prev_db):
                logger.warning(f"Skipping corrupted Kaggle input DB: {prev_db}")
                continue
            shutil.copy2(prev_db, DB_PATH)
            DB_PATH.chmod(0o644)
            logger.success(f"Seeded verified incremental DB from mounted Kaggle input: {prev_db}")
            return DB_PATH
        try:
            import kagglehub  # ty: ignore[import-not-found]
            downloaded = Path(kagglehub.dataset_download(dataset_slug, path="agent_resources_medallion.db"))
            if downloaded.exists() and _sqlite_quick_check(downloaded):
                shutil.copy2(downloaded, DB_PATH)
                DB_PATH.chmod(0o644)
                logger.success(f"Seeded verified incremental DB via kagglehub ({dataset_slug})")
                return DB_PATH
        except Exception as e:
            logger.info(f"Cold start: no prior Kaggle dataset DB found ({type(e).__name__}); initializing fresh DB.")
    return None


def configure_runtime_logging() -> None:
    """Configure Polars table formatting and Loguru tqdm-safe output lazily."""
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


def file_sha256(path: Path) -> str:
    """Compute a full-file streaming SHA-256 hex digest."""
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def get_secret(secret_names: tuple[str, ...], label: str) -> str | None:
    if IS_KAGGLE:  # pragma: no cover
        try:
            from kaggle_secrets import UserSecretsClient  # ty: ignore[import-not-found]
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

    if IS_COLAB:  # pragma: no cover
        try:
            from google.colab import userdata  # ty: ignore[import-not-found]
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


# Pure env-var lookup at import (zero network/secret-client side effects); call resolve_runtime_secrets() in pipeline
GITHUB_TOKEN: str | None = (os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN") or os.getenv("GITHUB_PAT") or "").strip() or None
GLAMA_API_KEY: str | None = (os.getenv("GLAMA_API_KEY") or os.getenv("GLAMA_TOKEN") or os.getenv("GLAMA_KEY") or "").strip() or None


def resolve_runtime_secrets() -> tuple[str | None, str | None]:
    """Resolve Kaggle/Colab/env secrets on demand, refresh HTTP headers, and reset stale clients."""
    global GITHUB_TOKEN, GLAMA_API_KEY
    changed = False
    if not GITHUB_TOKEN:
        if tok := get_secret(("GITHUB_TOKEN", "GH_TOKEN", "GITHUB_PAT"), "GitHub token"):
            GITHUB_TOKEN = tok
            changed = True
    if not GLAMA_API_KEY:
        if key := get_secret(("GLAMA_API_KEY", "GLAMA_TOKEN", "GLAMA_KEY"), "Glama API key"):
            GLAMA_API_KEY = key
            changed = True
    if GITHUB_TOKEN:
        GH_HEADERS["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    if GLAMA_API_KEY:
        GLAMA_HEADERS["Authorization"] = f"Bearer {GLAMA_API_KEY}"
    if changed:
        close_all_clients()
    return GITHUB_TOKEN, GLAMA_API_KEY


def _parse_reset_delay(raw_val: str | float | int | None, min_s: float = 2.0, max_s: float = 300.0) -> float | None:
    """Parse relative seconds, Unix epoch timestamp, or RFC-7231 HTTP-date safely."""
    if raw_val is None:
        return None
    try:
        val = float(raw_val)
    except (TypeError, ValueError):
        if isinstance(raw_val, str) and raw_val.strip():
            try:
                dt = parsedate_to_datetime(raw_val.strip())
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
                wait_s = dt.timestamp() - time.time()
                return min(max(wait_s + 1.0, min_s), max_s)
            except (TypeError, ValueError, OverflowError):
                return None
        return None
    if not math.isfinite(val):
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


def _make_exponential_jitter(initial: float, max_s: float) -> wait_base:
    """Instantiate tenacity wait_exponential_jitter compatibly across tenacity 8.x, 9.0-9.1, and 9.2+."""
    params = inspect.signature(wait_exponential_jitter.__init__).parameters
    if "multiplier" in params:
        return wait_exponential_jitter(multiplier=initial, max=max_s)
    return wait_exponential_jitter(initial=initial, max=max_s)  # pragma: no cover


class WaitGitHubRateLimit(wait_base):
    def __init__(self) -> None:
        self._fallback = _make_exponential_jitter(2, 60)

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
        self._fallback = _make_exponential_jitter(1, 30)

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
        recovery_streak: int = 4,
    ) -> None:
        self.max_concurrency = max(1, max_concurrency)
        self.min_concurrency = max(1, min(min_concurrency, self.max_concurrency))
        self.current_limit = self.max_concurrency
        self.base_delay_s = max(0.0, base_delay_s)
        self.current_delay_s = self.base_delay_s
        self.max_delay_s = max(self.base_delay_s, max_delay_s)
        self.recovery_streak = max(1, recovery_streak)
        self._ok_streak = 0
        self._cooldown_until = 0.0

    def record_success(self) -> None:
        self._ok_streak += 1
        if self._ok_streak >= self.recovery_streak:
            self._ok_streak = 0
            if self.current_limit < self.max_concurrency:
                self.current_limit += 1
            self.current_delay_s = max(self.base_delay_s, round(self.current_delay_s * 0.85, 4))

    def record_throttle(self, retry_after_s: float | None = None) -> float:
        self._ok_streak = 0
        self.current_limit = max(self.min_concurrency, self.current_limit // 2)
        base_backoff = max(self.current_delay_s * 2.0, retry_after_s or 0.0, 0.05)
        self.current_delay_s = min(self.max_delay_s, base_backoff)
        jitter = random.uniform(0.05, 0.25) if self.max_delay_s <= 1.0 else random.uniform(0.2, 1.0)
        wait_s = (retry_after_s if retry_after_s is not None else self.current_delay_s) + jitter
        self._cooldown_until = max(self._cooldown_until, time.monotonic() + wait_s)
        return wait_s

    async def wait_turn(self) -> None:
        now = time.monotonic()
        if self._cooldown_until > now:
            await asyncio.sleep(self._cooldown_until - now)
        if self.current_delay_s > 0:
            await asyncio.sleep(self.current_delay_s * random.uniform(0.85, 1.15))


def run_async(coro: Coroutine[Any, Any, T]) -> T:
    """Run an async coroutine safely in both standard Python and active Jupyter/Kaggle event loops."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import nest_asyncio  # pragma: no cover
    nest_asyncio.apply()  # pragma: no cover
    return loop.run_until_complete(coro)  # pragma: no cover


async def async_http2_map(
    items: list[T],
    base_url: str,
    headers: dict[str, str],
    worker: Callable[[httpx.AsyncClient, T], Awaitable[object]],
    controller: AdaptiveRateController,
    desc: str = "HTTP/2 async fetch",
    max_retries: int = 5,
) -> list[tuple[T, object | None, BaseException | None]]:
    """Execute concurrent HTTP/2 requests with live dynamic AIMD concurrency enforcement and backoff."""
    if not items:
        return []
    attempts_cap = max(1, max_retries)
    results: list[tuple[T, object | None, BaseException | None]] = []
    cond = asyncio.Condition()
    in_flight = 0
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
            nonlocal in_flight
            async with cond:
                await cond.wait_for(lambda: in_flight < controller.current_limit)
                in_flight += 1
            try:
                for attempt in range(1, attempts_cap + 1):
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
                            ra = _parse_reset_delay(
                                hdrs.get("Retry-After") or hdrs.get("RateLimit-Reset") or hdrs.get("X-RateLimit-Reset"),
                                min_s=0.0 if controller.max_delay_s < 1.0 else 2.0,
                                max_s=max(controller.max_delay_s, 300.0),
                            )
                            wait_s = controller.record_throttle(ra)
                            logger.warning(f"[{desc}] HTTP {code} (attempt {attempt}/{attempts_cap}); AIMD limit={controller.current_limit}, backoff={wait_s:.1f}s")
                            if attempt < attempts_cap:
                                continue
                        pbar.update(1)
                        return item, None, exc
                    except (httpx.TimeoutException, httpx.TransportError) as exc:
                        wait_s = controller.record_throttle()
                        logger.warning(f"[{desc}] {type(exc).__name__} (attempt {attempt}/{attempts_cap}); backoff={wait_s:.1f}s")
                        if attempt < attempts_cap:
                            continue
                        pbar.update(1)
                        return item, None, exc
                    except Exception as exc:
                        pbar.update(1)
                        return item, None, exc
                pbar.update(1)
                return item, None, RuntimeError("Exhausted retries")
            finally:
                async with cond:
                    in_flight -= 1
                    cond.notify_all()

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

PUBLIC_JSON_HEADERS = {"Accept": "application/json", "User-Agent": f"agent-resources-medallion/{__version__}"}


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


@retry(retry=retry_if_exception(_is_registry_retryable), wait=WaitStandardRateLimit(), stop=stop_after_attempt(4), before_sleep=_log_retry, reraise=True)
def fetch_bytes(url: str) -> bytes:
    """Download binary/Parquet datasets over HTTP/2 with retries and identifying User-Agent."""
    resp = get_http_client("hf_data", "https://huggingface.co", {"User-Agent": PUBLIC_JSON_HEADERS["User-Agent"]}).get(url)
    resp.raise_for_status()
    return resp.content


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


async def _crawlee_camoufox_async(urls: list[str]) -> dict[str, str]:  # pragma: no cover
    from camoufox import AsyncNewBrowser  # ty: ignore[import-not-found]
    from crawlee.browsers import (  # ty: ignore[import-not-found]
        BrowserPool,
        PlaywrightBrowserController,
        PlaywrightBrowserPlugin,
    )
    from crawlee.crawlers import PlaywrightCrawler, PlaywrightCrawlingContext  # ty: ignore[import-not-found]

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


KAGGLE_ARTIFACT_FILES: tuple[str, ...] = (
    "agent_resources_medallion.db",
    "gold_agent_repo_mart.parquet",
    "gold_agent_repo_mart.csv",
    "gold_registry_listings_mart.parquet",
    "gold_daily_repo_snapshots.parquet",
    "gold_daily_ecosystem_snapshots.parquet",
    "gold_registry_gap_mart.parquet",
    "gold_topic_governance_mart.parquet",
    "silver_repo_readmes.parquet",
    "chartdb_schema.json",
    "tbls_schema.json",
    "schema.dbml",
    "gold_manifest.json",
)


def write_publish_receipt(receipt: dict[str, Any], work_dir: Path | None = None) -> Path:
    """Validate via PublishReceipt and persist publish telemetry to publish_receipt.json."""
    from .models import PublishReceipt

    validated = PublishReceipt.model_validate(receipt).model_dump()
    dst_dir = work_dir or WORK_DIR
    dst_dir.mkdir(parents=True, exist_ok=True)
    path = dst_dir / "publish_receipt.json"
    path.write_text(json.dumps(validated, indent=2), encoding="utf-8")
    return path


def _is_auth_error(exc: BaseException) -> bool:
    resp = getattr(exc, "response", None)
    if resp is not None and getattr(resp, "status_code", None) in (401, 403):
        return True
    msg = str(exc).lower()
    return "401" in msg or "403" in msg or "unauthorized" in msg or "forbidden" in msg


def resolve_kaggle_credentials() -> bool:
    """Resolve Kaggle credentials from Kaggle Secrets, env vars, or ~/.kaggle/kaggle.json into os.environ."""
    token = get_secret(("KAGGLE_API_TOKEN",), "Kaggle API token")
    if token:
        os.environ["KAGGLE_API_TOKEN"] = token
        return True
    username = get_secret(("KAGGLE_USERNAME",), "Kaggle username")
    api_key = get_secret(("KAGGLE_KEY",), "Kaggle API key")
    if username and api_key:
        os.environ["KAGGLE_USERNAME"] = username
        os.environ["KAGGLE_KEY"] = api_key
        return True
    return (Path.home() / ".kaggle" / "kaggle.json").exists()


def _sync_kaggle_dataset_metadata(
    dataset_slug: str,
    meta_dir: Path,
    *,
    max_attempts: int = 3,
    initial_delay_s: float = 2.0,
) -> bool:
    """Push dataset-metadata.json (title, subtitle, tags, license, provenance, update frequency, cover image, file/column schemas) via Kaggle API with retry."""
    meta_file = meta_dir / "dataset-metadata.json"
    if not meta_file.exists():
        logger.warning(f"Skipping Kaggle metadata sync: {meta_file} not found.")
        return False
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        import kaggle
    except ImportError as exc:
        logger.warning(f"Kaggle metadata sync skipped (kaggle SDK unavailable): {type(exc).__name__}: {exc}")
        return False

    kaggle_ver = str(getattr(kaggle, "__version__", "") or "")
    if kaggle_ver:
        parts = [int(p) for p in kaggle_ver.split(".")[:2] if p.isdigit()]
        if len(parts) == 2 and tuple(parts) < (2, 1):
            logger.warning(
                f"Detected kaggle=={kaggle_ver} (<2.1.0); upgrade to kaggle>=2.2.0 for dataset cover image upload."
            )

    attempts = max(1, max_attempts)
    for attempt in range(1, attempts + 1):
        try:
            api = KaggleApi()
            api.authenticate()
            api.dataset_metadata_update(dataset_slug, str(meta_dir))
            logger.success(f"Synced Kaggle Dataset metadata & cover image for '{dataset_slug}'.")
            return True
        except (Exception, SystemExit) as exc:
            if _is_auth_error(exc) or attempt >= attempts:
                logger.warning(
                    f"Kaggle metadata sync skipped/failed after {attempt}/{attempts} attempt(s) "
                    f"(data upload unaffected): {type(exc).__name__}: {exc}"
                )
                return False
            backoff = min(initial_delay_s * (2 ** (attempt - 1)), 8.0)
            logger.warning(
                f"Kaggle metadata sync attempt {attempt}/{attempts} failed ({type(exc).__name__}); "
                f"retrying in {backoff:.1f}s"
            )
            if backoff > 0:
                time.sleep(backoff)
    return False  # pragma: no cover


def publish_kaggle_dataset(
    dataset_slug: str = KAGGLE_DATASET_SLUG,
    version_notes: str = "",
    artifact_files: Sequence[str] = KAGGLE_ARTIFACT_FILES,
    work_dir: Path | None = None,
    max_attempts: int = 3,
) -> dict[str, Any]:
    """Stage clean exported dataset artifacts, publish via kagglehub, and sync full Kaggle metadata card."""
    src_dir = work_dir or WORK_DIR
    dataset_url = f"https://www.kaggle.com/datasets/{dataset_slug}"
    if not resolve_kaggle_credentials():
        logger.warning(
            "Skipping Kaggle Dataset publish: no KAGGLE_API_TOKEN or KAGGLE_USERNAME+KAGGLE_KEY found. "
            "Add them in Kaggle Add-ons -> Secrets to automatically publish new dataset versions."
        )
        receipt: dict[str, Any] = {
            "published": False,
            "dataset_slug": dataset_slug,
            "reason": "missing_credentials",
            "version_notes": "",
            "files_uploaded": [],
            "dataset_url": dataset_url,
            "published_at": utcnow().isoformat(),
        }
        write_publish_receipt(receipt, src_dir)
        return receipt

    staged_files = [fname for fname in artifact_files if (src_dir / fname).exists()]
    if not staged_files:
        logger.warning(f"Skipping Kaggle Dataset publish: no exported artifacts found in {src_dir}.")
        receipt = {
            "published": False,
            "dataset_slug": dataset_slug,
            "reason": "no_artifacts",
            "version_notes": "",
            "files_uploaded": [],
            "dataset_url": dataset_url,
            "published_at": utcnow().isoformat(),
        }
        write_publish_receipt(receipt, src_dir)
        return receipt

    stage_dir = src_dir / "_kaggle_upload_stage"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    notes = version_notes or f"Automated Medallion refresh (v{__version__})"
    attempts = max(1, max_attempts)
    try:
        for fname in staged_files:
            shutil.copy2(src_dir / fname, stage_dir / fname)
        import kagglehub  # ty: ignore[import-not-found]
        for attempt in range(1, attempts + 1):
            try:
                kagglehub.dataset_upload(dataset_slug, str(stage_dir), version_notes=notes)
                break
            except Exception as exc:
                if _is_auth_error(exc) or attempt >= attempts:
                    fail_receipt: dict[str, Any] = {
                        "published": False,
                        "dataset_slug": dataset_slug,
                        "reason": f"{type(exc).__name__}: {exc}",
                        "version_notes": notes,
                        "files_uploaded": [],
                        "dataset_url": dataset_url,
                        "published_at": utcnow().isoformat(),
                    }
                    write_publish_receipt(fail_receipt, src_dir)
                    raise
                backoff = min(2.0 ** attempt, 10.0)
                logger.warning(f"Kaggle upload attempt {attempt}/{attempts} failed ({type(exc).__name__}); retrying in {backoff:.1f}s")
                time.sleep(backoff)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)

    metadata_synced = _sync_kaggle_dataset_metadata(dataset_slug, src_dir)
    logger.success(
        f"Published Kaggle Dataset '{dataset_url}' ({len(staged_files)} files, metadata_synced={metadata_synced}): {notes}"
    )
    ok_receipt: dict[str, Any] = {
        "published": True,
        "dataset_slug": dataset_slug,
        "reason": "",
        "version_notes": notes,
        "files_uploaded": sorted(staged_files),
        "dataset_url": dataset_url,
        "metadata_synced": metadata_synced,
        "published_at": utcnow().isoformat(),
    }
    write_publish_receipt(ok_receipt, src_dir)
    return ok_receipt
