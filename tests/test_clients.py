"""Unit tests for HTTP/2 clients, dynamic AIMD concurrency, HTTP-date Retry-After, and Kaggle DB seeding."""
from __future__ import annotations

import asyncio
import sqlite3
import sys
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

import httpx
import pytest

import agent_resources.clients as clients_mod
from agent_resources.clients import (
    AdaptiveRateController,
    _parse_reset_delay,
    async_http2_map,
    close_all_clients,
    ensure_utc,
    file_sha256,
    payload_sha256,
    run_async,
    seed_kaggle_input_db,
    stealth_browser_fetch,
    stealth_get_text,
)

pytestmark = pytest.mark.unit
HTTPS = "https" + "://"


def test_parse_reset_delay_numeric_epoch_and_http_date() -> None:
    assert _parse_reset_delay(None) is None
    assert _parse_reset_delay("invalid") is None
    assert _parse_reset_delay("45", min_s=2.0, max_s=300.0) == 46.0
    assert _parse_reset_delay("0.5", min_s=2.0, max_s=300.0) == 2.0
    assert _parse_reset_delay("999", min_s=2.0, max_s=300.0) == 300.0
    future_epoch = datetime.now(UTC).timestamp() + 20.0
    delay = _parse_reset_delay(future_epoch, min_s=2.0, max_s=300.0)
    assert delay is not None and 15.0 <= delay <= 26.0

    # RFC-7231 HTTP-date header support
    http_date = format_datetime(datetime.now(UTC) + timedelta(seconds=30), usegmt=True)
    date_delay = _parse_reset_delay(http_date, min_s=2.0, max_s=300.0)
    assert date_delay is not None and 25.0 <= date_delay <= 36.0

    assert ensure_utc(None) is None
    naive = datetime(2026, 1, 1, 12, 0, 0)
    aware = ensure_utc(naive)
    assert aware is not None and aware.tzinfo == UTC
    assert len(payload_sha256({"a": 1, "b": 2})) == 64


def test_aimd_controller_throttle_and_recovery() -> None:
    ctrl = AdaptiveRateController(max_concurrency=8, min_concurrency=1, base_delay_s=0.01, max_delay_s=1.0, recovery_streak=4)
    assert ctrl.current_limit == 8
    ctrl.record_throttle(retry_after_s=0.2)
    assert ctrl.current_limit == 4
    assert ctrl.current_delay_s >= 0.2
    for _ in range(4):
        ctrl.record_success()
    assert ctrl.current_limit == 5


def test_async_http2_map_dynamic_aimd_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: dict[str, int] = {}
    in_flight = 0
    peak_in_flight = 0

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        attempts[path] = attempts.get(path, 0) + 1
        if path == "/flaky" and attempts[path] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        if path == "/fail":
            return httpx.Response(500)
        return httpx.Response(200, json={"path": path})

    transport = httpx.MockTransport(handler)
    orig_async_client = httpx.AsyncClient

    def _patched_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs.pop("http2", None)
        kwargs["transport"] = transport
        return orig_async_client(*args, **kwargs)

    monkeypatch.setattr(clients_mod.httpx, "AsyncClient", _patched_client)
    ctrl = AdaptiveRateController(max_concurrency=4, min_concurrency=1, base_delay_s=0.0, max_delay_s=0.05)
    ctrl.current_limit = 2  # Verify dynamic current_limit is enforced strictly below max_concurrency

    async def worker(client: httpx.AsyncClient, item: str) -> dict:
        nonlocal in_flight, peak_in_flight
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        try:
            await asyncio.sleep(0.01)
            resp = await client.get(item)
            resp.raise_for_status()
            return resp.json()
        finally:
            in_flight -= 1

    results = run_async(
        async_http2_map(
            ["/ok1", "/ok2", "/ok3", "/flaky", "/fail"],
            f"{HTTPS}example.test",
            {"Accept": "application/json"},
            worker,
            ctrl,
            desc="test-map",
            max_retries=2,
        )
    )
    by_item = {item: (res, err) for item, res, err in results}
    assert peak_in_flight <= 2
    assert by_item["/ok1"][0] == {"path": "/ok1"} and by_item["/ok1"][1] is None
    assert by_item["/flaky"][0] == {"path": "/flaky"} and by_item["/flaky"][1] is None
    assert by_item["/fail"][0] is None and by_item["/fail"][1] is not None


def test_seed_kaggle_input_db_integrity_and_streaming_sha256(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "out" / "agent_resources_medallion.db"
    monkeypatch.setattr(clients_mod, "WORK_DIR", tmp_path / "out")
    monkeypatch.setattr(clients_mod, "ALEMBIC_DIR", tmp_path / "alembic")
    monkeypatch.setattr(clients_mod, "DB_PATH", db_path)
    monkeypatch.setattr(clients_mod, "IS_KAGGLE", False)
    assert seed_kaggle_input_db() is None

    # Corrupted Kaggle input DB must be skipped by PRAGMA quick_check
    kaggle_in = tmp_path / "kaggle_input"
    bad_dir = kaggle_in / "bad-dataset"
    bad_dir.mkdir(parents=True)
    (bad_dir / "agent_resources_medallion.db").write_bytes(b"corrupted-not-sqlite")

    monkeypatch.setattr(clients_mod, "IS_KAGGLE", True)
    monkeypatch.setattr(clients_mod, "KAGGLE_INPUT_ROOT", kaggle_in)
    assert seed_kaggle_input_db() is None

    # Valid SQLite DB passes PRAGMA quick_check and seeds cleanly
    good_dir = kaggle_in / "good-dataset"
    good_dir.mkdir(parents=True)
    good_db = good_dir / "agent_resources_medallion.db"
    with sqlite3.connect(good_db) as conn:
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY);")
        conn.commit()
    seeded = seed_kaggle_input_db()
    assert seeded == db_path and db_path.exists()
    assert len(file_sha256(db_path)) == 64

    # Existing valid DB short-circuits
    assert seed_kaggle_input_db() == db_path

    # stealth_get_text fallback via httpx when curl_cffi is unavailable
    class _FakeResp:
        text = f"<urlset><url><loc>{HTTPS}mcp.so/server/demo/org</loc></url></urlset>"

        def raise_for_status(self) -> None:
            return None

    class _FakeClient:
        def get(self, url: str) -> _FakeResp:
            return _FakeResp()

    monkeypatch.setitem(sys.modules, "curl_cffi", None)
    monkeypatch.setattr(clients_mod, "get_http_client", lambda *a, **kw: _FakeClient())
    assert "mcp.so/server/demo/org" in stealth_get_text(f"{HTTPS}mcp.so/sitemap.xml")

    monkeypatch.setattr(clients_mod, "ENABLE_CAMOUFOX_FALLBACK", False)
    assert stealth_browser_fetch([f"{HTTPS}mcp.so/servers"]) == {}
    close_all_clients()


def test_retry_predicates_wait_strategies_and_sync_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from agent_resources.clients import (
        WaitGitHubRateLimit,
        WaitStandardRateLimit,
        _is_gh_retryable,
        _is_registry_retryable,
        _log_retry,
        get_http_client,
        get_secret,
        gh_get,
        gh_get_raw,
        glama_get,
        official_mcp_get,
        pulsemcp_get,
        resolve_runtime_secrets,
    )

    def _err(status: int, headers: dict[str, str] | None = None, text: str = "") -> httpx.HTTPStatusError:
        req = httpx.Request("GET", f"{HTTPS}api.example.test/x")
        return httpx.HTTPStatusError("err", request=req, response=httpx.Response(status, headers=headers or {}, text=text, request=req))

    assert _is_gh_retryable(httpx.ConnectTimeout("t")) is True
    assert _is_gh_retryable(_err(403, {"X-RateLimit-Remaining": "0"})) is True
    assert _is_gh_retryable(_err(403, text="secondary rate limit")) is True
    assert _is_gh_retryable(_err(429)) is True
    assert _is_gh_retryable(_err(404)) is False
    assert _is_gh_retryable(ValueError("x")) is False

    assert _is_registry_retryable(TimeoutError("t")) is True
    assert _is_registry_retryable(_err(503)) is True
    assert _is_registry_retryable(_err(404)) is False
    assert _is_registry_retryable(ValueError("x")) is False

    gh_wait = WaitGitHubRateLimit()
    rs_ra = SimpleNamespace(attempt_number=1, outcome=SimpleNamespace(exception=lambda: _err(429, {"Retry-After": "10"})), next_action=SimpleNamespace(sleep=11.0))
    assert gh_wait(rs_ra) == 11.0
    rs_reset = SimpleNamespace(attempt_number=1, outcome=SimpleNamespace(exception=lambda: _err(403, {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "12"})), next_action=None)
    assert gh_wait(rs_reset) == 13.0
    rs_fb = SimpleNamespace(attempt_number=1, outcome=SimpleNamespace(exception=lambda: RuntimeError("x")), next_action=None)
    assert gh_wait(rs_fb) >= 0.0
    _log_retry(rs_ra)

    std_wait = WaitStandardRateLimit()
    rs_std = SimpleNamespace(attempt_number=1, outcome=SimpleNamespace(exception=lambda: _err(429, {"RateLimit-Reset": "7"})), next_action=None)
    assert std_wait(rs_std) == 8.0
    assert std_wait(rs_fb) >= 0.0

    monkeypatch.setattr(clients_mod, "IS_KAGGLE", False)
    monkeypatch.setattr(clients_mod, "IS_COLAB", False)
    assert get_secret(("DEFINITELY_MISSING_VAR_XYZ",), "Missing") is None
    monkeypatch.setattr(clients_mod, "GITHUB_TOKEN", None)
    monkeypatch.setattr(clients_mod, "GLAMA_API_KEY", None)
    monkeypatch.setattr(clients_mod, "get_secret", lambda names, label: f"resolved_{label}")
    gh_t, gl_t = resolve_runtime_secrets()
    assert gh_t == "resolved_GitHub token" and gl_t == "resolved_Glama API key"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/raw":
            return httpx.Response(200, text="raw-body")
        return httpx.Response(200, json={"ok": True})

    mock_client = httpx.Client(base_url=f"{HTTPS}mock.test", transport=httpx.MockTransport(handler))
    monkeypatch.setattr(clients_mod, "get_http_client", lambda *a, **kw: mock_client)
    monkeypatch.setattr(clients_mod, "GLAMA_API_KEY", "k")
    monkeypatch.setattr(clients_mod, "PULSEMCP_API_KEY", "pk")
    assert gh_get("/rate_limit")["ok"] is True
    assert gh_get_raw("/raw") == "raw-body"
    assert glama_get("/v1/servers")["ok"] is True
    assert pulsemcp_get("/v0.1/servers")["ok"] is True
    assert official_mcp_get("/v0.1/servers")["ok"] is True

    monkeypatch.setattr(clients_mod, "GLAMA_API_KEY", None)
    with pytest.raises(RuntimeError, match="GLAMA_API_KEY"):
        glama_get("/v1/servers")
    monkeypatch.setattr(clients_mod, "PULSEMCP_API_KEY", None)
    with pytest.raises(RuntimeError, match="PULSEMCP_API_KEY"):
        pulsemcp_get("/v0.1/servers")

    monkeypatch.undo()
    c1 = get_http_client("unit_test", f"{HTTPS}example.test", {"Accept": "application/json"})
    assert c1 is get_http_client("unit_test", f"{HTTPS}example.test", {"Accept": "application/json"})
    close_all_clients()

    ctrl = AdaptiveRateController(max_concurrency=2, base_delay_s=0.0, max_delay_s=0.02)
    assert run_async(async_http2_map([], f"{HTTPS}example.test", {}, lambda c, x: None, ctrl)) == []  # type: ignore[arg-type, return-value]

    async def err_worker(client: httpx.AsyncClient, item: str) -> object:
        if item == "404":
            raise _err(404)
        if item == "timeout":
            raise httpx.ReadTimeout("slow")
        raise ValueError("unexpected")

    res = run_async(async_http2_map(["404", "timeout", "boom"], f"{HTTPS}example.test", {}, err_worker, ctrl, max_retries=2))
    assert all(val is None and err is not None for _, val, err in res)


def test_publish_kaggle_dataset_staging_and_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify clean artifact staging, credential checks, kagglehub.dataset_upload, and stage cleanup."""
    from types import SimpleNamespace

    monkeypatch.setattr(clients_mod.Path, "home", classmethod(lambda cls: tmp_path / "no_home"))

    # 1. Missing credentials -> graceful skip
    monkeypatch.setattr(clients_mod, "get_secret", lambda names, label: None)
    res_no_creds = clients_mod.publish_kaggle_dataset("owner/ds", work_dir=tmp_path)
    assert res_no_creds["published"] is False and res_no_creds["reason"] == "missing_credentials"

    # 2. Credentials present, no artifacts -> graceful skip
    monkeypatch.setattr(clients_mod, "get_secret", lambda names, label: "tok_123" if "KAGGLE_API_TOKEN" in names else None)
    res_no_files = clients_mod.publish_kaggle_dataset("owner/ds", work_dir=tmp_path)
    assert res_no_files["published"] is False and res_no_files["reason"] == "no_artifacts"

    # 3. Clean staging with KAGGLE_API_TOKEN (excludes stray files & cleans up stage dir)
    (tmp_path / "gold_manifest.json").write_text("{}", encoding="utf-8")
    (tmp_path / "dataset-metadata.json").write_text("{}", encoding="utf-8")
    (tmp_path / "stray_temp.txt").write_text("ignore", encoding="utf-8")

    uploaded: dict[str, object] = {}

    def _fake_upload(handle: str, local_dir: str, version_notes: str = "") -> None:
        uploaded["handle"] = handle
        uploaded["files"] = sorted(p.name for p in Path(local_dir).iterdir())
        uploaded["notes"] = version_notes

    monkeypatch.setitem(sys.modules, "kagglehub", SimpleNamespace(dataset_upload=_fake_upload))
    res_ok = clients_mod.publish_kaggle_dataset("owner/ds", version_notes="v0.2.6 test", work_dir=tmp_path)
    assert res_ok["published"] is True
    assert uploaded["handle"] == "owner/ds"
    assert uploaded["files"] == ["dataset-metadata.json", "gold_manifest.json"]
    assert uploaded["notes"] == "v0.2.6 test"
    assert not (tmp_path / "_kaggle_upload_stage").exists()

    # 4. Classic KAGGLE_USERNAME + KAGGLE_KEY fallback
    def _classic_secret(names: tuple[str, ...], label: str) -> str | None:
        if "KAGGLE_USERNAME" in names:
            return "user_x"
        if "KAGGLE_KEY" in names:
            return "key_y"
        return None

    monkeypatch.setattr(clients_mod, "get_secret", _classic_secret)
    res_classic = clients_mod.publish_kaggle_dataset("owner/ds", work_dir=tmp_path)
    assert res_classic["published"] is True
    assert (tmp_path / "publish_receipt.json").exists()

    # 5. Transient upload failure retries and succeeds on attempt 2
    monkeypatch.setattr(clients_mod.time, "sleep", lambda _s: None)
    calls = {"n": 0}

    def _flaky_upload(handle: str, local_dir: str, version_notes: str = "") -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("503 Service Unavailable")

    monkeypatch.setitem(sys.modules, "kagglehub", SimpleNamespace(dataset_upload=_flaky_upload))
    res_retry = clients_mod.publish_kaggle_dataset("owner/ds", work_dir=tmp_path)
    assert res_retry["published"] is True and calls["n"] == 2

    # 6. Auth failure (401/403) fails immediately without retrying
    auth_calls = {"n": 0}

    def _auth_fail(handle: str, local_dir: str, version_notes: str = "") -> None:
        auth_calls["n"] += 1
        raise RuntimeError("401 Unauthorized")

    monkeypatch.setitem(sys.modules, "kagglehub", SimpleNamespace(dataset_upload=_auth_fail))
    with pytest.raises(RuntimeError, match="401"):
        clients_mod.publish_kaggle_dataset("owner/ds", work_dir=tmp_path)
    assert auth_calls["n"] == 1

    # 7. Exhausting all transient retries raises after 3 attempts
    exhaust_calls = {"n": 0}

    def _always_503(handle: str, local_dir: str, version_notes: str = "") -> None:
        exhaust_calls["n"] += 1
        raise ConnectionError("503 Service Unavailable")

    monkeypatch.setitem(sys.modules, "kagglehub", SimpleNamespace(dataset_upload=_always_503))
    with pytest.raises(ConnectionError, match="503"):
        clients_mod.publish_kaggle_dataset("owner/ds", work_dir=tmp_path)
    assert exhaust_calls["n"] == 3

    # 8. Pre-existing stale _kaggle_upload_stage is cleaned up + HTTP 403 auth error fails immediately
    (tmp_path / "_kaggle_upload_stage").mkdir(parents=True, exist_ok=True)
    req_403 = httpx.Request("POST", f"{HTTPS}api.example.test/upload")
    err_403 = httpx.HTTPStatusError("403", request=req_403, response=httpx.Response(403, request=req_403))
    monkeypatch.setitem(
        sys.modules,
        "kagglehub",
        SimpleNamespace(dataset_upload=lambda *a, **kw: (_ for _ in ()).throw(err_403)),
    )
    with pytest.raises(httpx.HTTPStatusError):
        clients_mod.publish_kaggle_dataset("owner/ds", work_dir=tmp_path)
    assert not (tmp_path / "_kaggle_upload_stage").exists()

    # 9. Missing kagglehub raises ModuleNotFoundError and cleans up staging dir
    monkeypatch.setitem(sys.modules, "kagglehub", None)
    with pytest.raises(ModuleNotFoundError):
        clients_mod.publish_kaggle_dataset("owner/ds", work_dir=tmp_path)
    assert not (tmp_path / "_kaggle_upload_stage").exists()




