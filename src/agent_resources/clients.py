"""Runtime detection (Kaggle/Colab/Local), secret resolution, and tiered HTTP + stealth clients."""
from __future__ import annotations

import asyncio
import atexit
import hashlib
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import polars as pl
from loguru import logger
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter
from tenacity.wait import wait_base
from tqdm.auto import tqdm

IS_KAGGLE = Path("/kaggle/working").exists()
IS_COLAB = "COLAB_RELEASE_TAG" in os.environ
USE_GOOGLE_DRIVE = False
ENABLE_CAMOUFOX_FALLBACK = False  # Set True to enable Tier-3 Crawlee + Camoufox headless stealth browser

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

if IS_KAGGLE and not DB_PATH.exists():
    for prev_db in Path("/kaggle/input").glob("*/agent_resources_medallion.db"):
        shutil.copy2(prev_db, DB_PATH)
        print(f"Seeded incremental DB from previous Kaggle dataset: {prev_db}")
        break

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
    return datetime.now(timezone.utc)


def ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def payload_sha256(obj) -> str:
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


# Only 2 real secrets needed (PulseMCP v0beta, Official MCP Registry, skills.sh /api/search, mcp.so are credential-free)
GITHUB_TOKEN = get_secret(("GITHUB_TOKEN", "GH_TOKEN", "GITHUB_PAT"), "GitHub token")
GLAMA_API_KEY = get_secret(("GLAMA_API_KEY", "GLAMA_TOKEN", "GLAMA_KEY"), "Glama API key")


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


def _parse_reset_delay(raw_val: str, min_s: float = 2.0, max_s: float = 300.0) -> float | None:
    """Parse either relative seconds (e.g. '12') or Unix epoch timestamp (e.g. '1796535000') safely."""
    try:
        val = float(raw_val)
    except (TypeError, ValueError):
        return None
    wait_s = (val - time.time()) if val > 1_000_000_000 else val
    return min(max(wait_s + 1.0, min_s), max_s)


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


_CLIENTS: dict[str, httpx.Client] = {}


def get_http_client(name: str, base_url: str, headers: dict[str, str]) -> httpx.Client:
    c = _CLIENTS.get(name)
    if c is None or c.is_closed:
        c = httpx.Client(base_url=base_url, headers=headers, timeout=httpx.Timeout(30.0), follow_redirects=True)
        _CLIENTS[name] = c
    return c


GH_HEADERS = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
if GITHUB_TOKEN:
    GH_HEADERS["Authorization"] = f"Bearer {GITHUB_TOKEN}"

GLAMA_HEADERS = {"Accept": "application/json"}
if GLAMA_API_KEY:
    GLAMA_HEADERS["Authorization"] = f"Bearer {GLAMA_API_KEY}"

PUBLIC_JSON_HEADERS = {"Accept": "application/json", "User-Agent": "agent-resources-medallion/1.0"}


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
def skills_sh_search(query: str, limit: int = 100) -> dict:
    """Credential-free public search endpoint used by the official `npx skills find` CLI."""
    resp = get_http_client("skills_sh", "https://skills.sh", PUBLIC_JSON_HEADERS).get(
        "/api/search", params={"q": query, "limit": limit}
    )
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
    """Gracefully close all pooled httpx clients."""
    for c in _CLIENTS.values():
        if not c.is_closed:
            c.close()
    _CLIENTS.clear()


atexit.register(close_all_clients)


async def _crawlee_camoufox_async(urls: list[str]) -> dict[str, str]:
    """Tier-3 stealth browser fallback: Crawlee PlaywrightCrawler + Camoufox (anti-detect Firefox)."""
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
                header_generator=None,  # Let Camoufox manage its own native Firefox fingerprint
            )

    results: dict[str, str] = {}
    crawler = PlaywrightCrawler(
        browser_pool=BrowserPool(plugins=[CamoufoxPlugin()]),
        max_requests_per_crawl=len(urls),
    )

    @crawler.router.default_handler
    async def handler(context: PlaywrightCrawlingContext) -> None:
        results[context.request.url] = await context.page.content()

    await crawler.run(urls)
    return results


def stealth_browser_fetch(urls: list[str]) -> dict[str, str]:
    """Runs Crawlee + Camoufox only when ENABLE_CAMOUFOX_FALLBACK=True."""
    if not ENABLE_CAMOUFOX_FALLBACK:
        return {}
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_crawlee_camoufox_async(urls))
    # Inside Jupyter/Kaggle/Colab an event loop is already running
    import nest_asyncio
    nest_asyncio.apply()
    return loop.run_until_complete(_crawlee_camoufox_async(urls))
