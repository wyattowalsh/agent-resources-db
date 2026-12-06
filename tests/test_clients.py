"""Unit tests for HTTP/2 clients, AIMD concurrency controller, rate-limit parsing, and Kaggle DB seeding."""
from __future__ import annotations

from datetime import UTC, datetime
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
    payload_sha256,
    run_async,
    seed_kaggle_input_db,
    stealth_browser_fetch,
    stealth_get_text,
)

pytestmark = pytest.mark.unit
HTTPS = "https" + "://"


def test_parse_reset_delay_and_utc_helpers() -> None:
    assert _parse_reset_delay(None) is None
    assert _parse_reset_delay("invalid") is None
    assert _parse_reset_delay("45", min_s=2.0, max_s=300.0) == 45.0
    assert _parse_reset_delay("0.5", min_s=2.0, max_s=300.0) == 2.0
    assert _parse_reset_delay("999", min_s=2.0, max_s=300.0) == 300.0
    future_epoch = datetime.now(UTC).timestamp() + 20.0
    delay = _parse_reset_delay(future_epoch, min_s=2.0, max_s=300.0)
    assert delay is not None and 15.0 <= delay <= 25.0

    assert ensure_utc(None) is None
    naive = datetime(2026, 1, 1, 12, 0, 0)
    aware = ensure_utc(naive)
    assert aware is not None and aware.tzinfo == UTC
    assert len(payload_sha256({"a": 1, "b": 2})) == 64


def test_aimd_controller_throttle_and_recovery() -> None:
    ctrl = AdaptiveRateController(max_concurrency=8, min_concurrency=1, base_delay_s=0.01, max_delay_s=1.0)
    assert ctrl.current_limit == 8
    ctrl.record_throttle(retry_after_s=0.2)
    assert ctrl.current_limit == 4
    assert ctrl.current_delay_s >= 0.2
    for _ in range(4):
        ctrl.record_success()
    assert ctrl.current_limit == 5


def test_async_http2_map_with_mock_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: dict[str, int] = {}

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
    ctrl = AdaptiveRateController(max_concurrency=3, min_concurrency=1, base_delay_s=0.0, max_delay_s=0.05)

    async def worker(client: httpx.AsyncClient, item: str) -> dict:
        resp = await client.get(item)
        resp.raise_for_status()
        return resp.json()

    results = run_async(
        async_http2_map(
            ["/ok", "/flaky", "/fail"],
            f"{HTTPS}example.test",
            {"Accept": "application/json"},
            worker,
            ctrl,
            desc="test-map",
            max_retries=2,
        )
    )
    by_item = {item: (res, err) for item, res, err in results}
    assert by_item["/ok"][0] == {"path": "/ok"} and by_item["/ok"][1] is None
    assert by_item["/flaky"][0] == {"path": "/flaky"} and by_item["/flaky"][1] is None
    assert by_item["/fail"][0] is None and by_item["/fail"][1] is not None


def test_stealth_and_seed_kaggle_input_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "out" / "agent_resources_medallion.db"
    db_path.parent.mkdir(parents=True)
    monkeypatch.setattr(clients_mod, "DB_PATH", db_path)
    monkeypatch.setattr(clients_mod, "IS_KAGGLE", False)
    assert seed_kaggle_input_db() is False

    kaggle_in = tmp_path / "kaggle_input" / "agent-resources-db"
    kaggle_in.mkdir(parents=True)
    src_db = kaggle_in / "agent_resources_medallion.db"
    src_db.write_bytes(b"sqlite-seed-bytes")
    monkeypatch.setattr(clients_mod, "IS_KAGGLE", True)
    monkeypatch.setattr(clients_mod, "KAGGLE_INPUT_ROOT", tmp_path / "kaggle_input")
    assert seed_kaggle_input_db() is True
    assert db_path.read_bytes() == b"sqlite-seed-bytes"
    assert seed_kaggle_input_db() is True

    class _FakeResp:
        text = f"<urlset><url><loc>{HTTPS}mcp.so/server/demo/org</loc></url></urlset>"

        def raise_for_status(self) -> None:
            return None

    monkeypatch.setattr(clients_mod, "_cffi_requests", None)
    monkeypatch.setattr(clients_mod.httpx, "get", lambda *a, **kw: _FakeResp())
    assert "mcp.so/server/demo/org" in stealth_get_text(f"{HTTPS}mcp.so/sitemap.xml")

    monkeypatch.setattr(clients_mod, "ENABLE_CAMOUFOX_FALLBACK", False)
    assert stealth_browser_fetch([f"{HTTPS}mcp.so/servers"]) == {}
    close_all_clients()
