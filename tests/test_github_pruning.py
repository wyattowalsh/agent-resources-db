"""Branch-coverage tests for GitHub 4-stage topic pruning and backfill/README edge cases."""
from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from sqlmodel import Session

import agent_resources.clients as clients_mod
import agent_resources.github_ingest as gh_mod
import agent_resources.gold as gold_mod
import agent_resources.models as models_mod
import agent_resources.registry_ingest as reg_mod
from agent_resources.models import BronzeFetchLog, SilverRegistryListing, SilverRepo, SilverTopic

pytestmark = pytest.mark.unit
HTTPS = "https" + "://"


def test_github_four_stage_pruning_and_readme_truncation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "cov.db"
    alembic_dir = tmp_path / "alembic"
    for mod in (clients_mod, models_mod, gold_mod):
        monkeypatch.setattr(mod, "DB_PATH", db_path, raising=False)
        monkeypatch.setattr(mod, "WORK_DIR", tmp_path, raising=False)
        monkeypatch.setattr(mod, "ALEMBIC_DIR", alembic_dir, raising=False)
    eng = models_mod.create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    for mod in (models_mod, gh_mod, reg_mod, gold_mod):
        monkeypatch.setattr(mod, "engine", eng)
    models_mod.init_and_upgrade_alembic()

    monkeypatch.setattr(gh_mod, "SEED_QUERIES", ["ai-agent"])
    monkeypatch.setattr(gh_mod, "SEED_TOPICS", ["mcp-server"])

    repo_a = {
        "id": 9001, "full_name": "org/a", "description": "mcp agent", "stargazers_count": 500,
        "forks_count": 50, "open_issues_count": 2, "language": "Python", "license": {"spdx_id": "MIT"},
        "archived": False, "fork": False, "created_at": "2025-01-01T00:00:00Z", "pushed_at": "2026-12-01T00:00:00Z",
        "topics": ["mcp-server", "python", "tiny-topic", "huge-topic", "borderline-ok", "borderline-bad", "single-hit"],
    }
    repo_b = {
        "id": 9002, "full_name": "org/b", "description": "mcp tool", "stargazers_count": 300,
        "forks_count": 20, "open_issues_count": 1, "language": "Python", "license": {"spdx_id": "MIT"},
        "archived": False, "fork": False, "created_at": "2025-01-01T00:00:00Z", "pushed_at": "2026-12-01T00:00:00Z",
        "topics": ["mcp-server", "tiny-topic", "huge-topic", "borderline-ok", "borderline-bad"],
    }

    def fake_gh_get(path: str, params: dict | None = None) -> dict:
        if path == "/rate_limit":
            return {"resources": {"search": {"limit": 60, "remaining": 60}, "core": {"limit": 5000, "remaining": 5000}}}
        if path == "/search/topics":
            return {"items": [{"name": "mcp-server", "score": 1.0, "short_description": "MCP"}], "incomplete_results": False}
        q = str((params or {}).get("q", ""))
        per_page = int((params or {}).get("per_page", 100))
        if per_page == 1:
            if "tiny-topic" in q:
                return {"total_count": 5}
            if "huge-topic" in q:
                return {"total_count": 80_000}
            return {"total_count": 100}
        if per_page == 10:
            if "borderline-ok" in q:
                return {"items": [{"topics": ["mcp-server"], "description": "agent tool"}]}
            return {"items": [{"topics": ["cooking"], "description": "recipes"}]}
        return {"items": [repo_a, repo_b], "total_count": 2, "incomplete_results": False}

    monkeypatch.setattr(gh_mod, "gh_get", fake_gh_get)
    monkeypatch.setattr(gh_mod.time, "sleep", lambda _: None)
    gh_mod.run_github_discovery_and_pruning(pages_per_seed=1, top_candidates=20, harvest_top_k=3, min_stars=10, force_refetch=True)

    with Session(eng) as sess:
        assert sess.get(SilverTopic, "python").status == "pruned"  # type: ignore[union-attr]
        assert sess.get(SilverTopic, "tiny-topic").status == "pruned"  # type: ignore[union-attr]
        assert sess.get(SilverTopic, "huge-topic").status == "pruned"  # type: ignore[union-attr]
        assert sess.get(SilverTopic, "borderline-ok").status == "keep"  # type: ignore[union-attr]
        assert sess.get(SilverTopic, "borderline-bad").status == "pruned"  # type: ignore[union-attr]
        sess.add(SilverRegistryListing(source="glama", external_id="m1", github_full_name_lower="org/missing-repo"))
        sess.commit()

    def _err404() -> httpx.HTTPStatusError:
        req = httpx.Request("GET", f"{HTTPS}api.example.test/m")
        return httpx.HTTPStatusError("404", request=req, response=httpx.Response(404, request=req))

    async def fake_map(items, base_url, headers, worker, controller, desc="", max_retries=5):
        if desc.startswith("Backfilling"):
            return [(it, None, _err404()) for it in items]
        return [(it, "A" * 160_000, None) if idx == 0 else (it, None, _err404()) for idx, it in enumerate(items)]

    monkeypatch.setattr(gh_mod, "async_http2_map", fake_map)
    gh_mod.run_backfill_and_readmes(backfill_top_n=10, readme_top_n=10)

    with Session(eng) as sess:
        bf_log = sess.get(BronzeFetchLog, "gh:backfill:org/missing-repo")
        assert bf_log is not None and bf_log.http_status == 404
        rm = sess.get(models_mod.SilverRepoReadme, 9001)
        assert rm is not None and rm.readme_chars == 160_000 and "truncated" in rm.readme_text
        assert sess.get(SilverRepo, 9001) is not None


def test_registry_cursor_extract_and_pipeline_skip_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agent_resources.models import PipelineConfig
    from agent_resources.pipeline import run_pipeline

    db_path = tmp_path / "reg.db"
    alembic_dir = tmp_path / "alembic"
    for mod in (clients_mod, models_mod, gold_mod):
        monkeypatch.setattr(mod, "DB_PATH", db_path, raising=False)
        monkeypatch.setattr(mod, "WORK_DIR", tmp_path, raising=False)
        monkeypatch.setattr(mod, "ALEMBIC_DIR", alembic_dir, raising=False)
    eng = models_mod.create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    for mod in (models_mod, gh_mod, reg_mod, gold_mod):
        monkeypatch.setattr(mod, "engine", eng)
    models_mod.init_and_upgrade_alembic()

    assert reg_mod._extract_meta({"nested": {"a": 1}, "top": 2}) == {"a": 1, "top": 2}
    assert reg_mod._extract_meta("invalid") == {}  # type: ignore[arg-type]

    monkeypatch.setattr(clients_mod, "GLAMA_API_KEY", None)
    assert reg_mod.sync_glama(max_pages=1) == 0

    with Session(eng) as sess:
        sess.merge(BronzeFetchLog(cache_key="c:1", source="pulsemcp", incomplete_results=True, next_cursor="100"))
        sess.merge(BronzeFetchLog(cache_key="c:fresh", source="pulsemcp", incomplete_results=False, next_cursor=""))
        sess.commit()
        assert reg_mod._should_sync_cursor(sess, "c:1", 24.0, False) == (True, "100")
        assert reg_mod._should_sync_cursor(sess, "c:fresh", 24.0, False) == (False, "")

    def _raise_err(*_a: object, **_kw: object) -> str:
        raise RuntimeError("offline")

    monkeypatch.setattr(reg_mod, "stealth_get_text", _raise_err)
    assert reg_mod.sync_mcpso(mcpso_max_urls=5, force_refetch=True) == 0

    monkeypatch.setattr(gh_mod, "gh_get", _raise_err)
    gold_df, errs = run_pipeline(PipelineConfig(skip_github=True, skip_registries=True))
    assert gold_df.height == 0 and "backfill_and_readmes" in errs

    import json

    monkeypatch.setattr(
        reg_mod,
        "gh_get_raw",
        lambda path: json.dumps(
            [
                "skip-non-dict",
                {"name": ""},
                {"name": "p1", "source": {"repo": "demo/one", "path": "sub"}},
                {"name": "p2", "source": "./local-sub"},
            ]
        ),
    )
    monkeypatch.setattr(
        reg_mod,
        "gh_get",
        lambda path, params=None: {"truncated": True, "tree": [{"path": "skills/sub/SKILL.md", "sha": "1"}]},
    )
    with Session(eng) as sess:
        assert reg_mod._ingest_github_catalog(sess, "anthropic_official", "demo/catalog", ["m.json"], "plugin", force_refetch=True) == 3
        assert reg_mod._ingest_github_catalog(sess, "anthropic_official", "demo/catalog", ["m.json"], "plugin", force_refetch=False) == 0
        monkeypatch.setattr(reg_mod, "gh_get", _raise_err)
        assert reg_mod._ingest_github_catalog(sess, "anthropic_official", "demo/catalog", ["m.json"], "plugin", force_refetch=True) == 2
        sess.add(SilverRepo(id=777, full_name="arch/only", full_name_lower="arch/only", is_archived=True))
        sess.commit()
    assert gold_mod.build_gold_marts().height == 0


def test_registry_multipage_pagination_and_wrappers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover multi-page cursor loops, skills.sh error path, mcp.so sub-sitemap, and batch wrappers."""
    db_path = tmp_path / "reg_pages.db"
    alembic_dir = tmp_path / "alembic"
    for mod in (clients_mod, models_mod):
        monkeypatch.setattr(mod, "DB_PATH", db_path, raising=False)
        monkeypatch.setattr(mod, "WORK_DIR", tmp_path, raising=False)
        monkeypatch.setattr(mod, "ALEMBIC_DIR", alembic_dir, raising=False)
    eng = models_mod.create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    for mod in (models_mod, reg_mod):
        monkeypatch.setattr(mod, "engine", eng)
    models_mod.init_and_upgrade_alembic()

    monkeypatch.setattr(reg_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(clients_mod, "GLAMA_API_KEY", "g-key")

    off_calls: list[dict | None] = []

    def _off_get(path: str, params: dict | None = None) -> dict:
        off_calls.append(params)
        if not params or not params.get("cursor"):
            return {"servers": [{"server": {"name": "s1", "version": "1.0"}}], "metadata": {"nextCursor": "c2"}}
        return {"servers": [{"server": {"name": "s2", "version": "1.0"}}], "metadata": {"nextCursor": ""}}

    def _glama_get(path: str, params: dict | None = None) -> dict:
        if not params or not params.get("after"):
            return {"servers": [{"id": "g1", "name": "G1", "namespace": "@a", "slug": "b"}], "pageInfo": {"hasNextPage": True, "endCursor": "gc2"}}
        return {"servers": [{"id": "g2", "name": "G2", "namespace": "@a", "slug": "c"}], "pageInfo": {"hasNextPage": False, "endCursor": ""}}

    def _pulse_parquet(_url: str) -> bytes:
        import io

        import polars as pl

        buf = io.BytesIO()
        pl.DataFrame(
            {
                "canonical_server_key": ["org/p1", "org/p2", ""],
                "name": ["p1", "p2", ""],
                "repo_url": ["org/p1", "org/p2", ""],
                "on_pulsemcp": [True, True, True],
                "is_active": [True, True, True],
                "on_official_mcp_registry": [True, False, False],
                "repo_stars_current": [300, 100, 0],
                "mcptoplist_rank": [10, 50, 999],
                "first_seen": ["2026-01-01", "2026-02-01", ""],
            }
        ).write_parquet(buf)
        return buf.getvalue()

    monkeypatch.setattr(reg_mod, "official_mcp_get", _off_get)
    monkeypatch.setattr(reg_mod, "glama_get", _glama_get)
    monkeypatch.setattr(reg_mod, "fetch_bytes", _pulse_parquet)
    monkeypatch.setattr(reg_mod, "gh_get", lambda path, params=None: {"truncated": False, "tree": []})
    monkeypatch.setattr(reg_mod, "gh_get_raw", lambda path: "[]")

    reg_mod.run_mcp_registries(official_max_pages=2, glama_max_pages=2, pulsemcp_max_pages=2, reset_cursors=True)
    assert len(off_calls) == 2

    monkeypatch.setattr(reg_mod, "SKILLS_SH_SEED_QUERIES", ["ok_q", "err_q"])

    async def _fake_map(items, base_url, headers, worker, controller, desc="", max_retries=3):
        return [
            ("ok_q", {"skills": [{"source": "acme/repo", "name": "sk1", "installs": 10}]}, None),
            ("err_q", None, RuntimeError("upstream 502")),
        ]

    monkeypatch.setattr(reg_mod, "async_http2_map", _fake_map)

    def _stealth(url: str) -> str:
        if url.endswith("sitemap.xml"):
            return f"<sitemapindex><sitemap><loc>{HTTPS}mcp.so/sitemap-servers.xml</loc></sitemap></sitemapindex>"
        return f"<urlset><url><loc>{HTTPS}mcp.so/server/demo/acme</loc></url></urlset>"

    monkeypatch.setattr(reg_mod, "stealth_get_text", _stealth)
    reg_mod.run_directories_and_skills(mcpso_max_urls=10, force_refetch=True)


def test_backfill_and_readmes_etag_304_and_stale_refresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise ETag capture, 304 Not Modified on backfill & README, and stale refresh."""
    from datetime import UTC, datetime, timedelta

    db_path = tmp_path / "etag.db"
    alembic_dir = tmp_path / "alembic"
    for mod in (clients_mod, models_mod):
        monkeypatch.setattr(mod, "DB_PATH", db_path, raising=False)
        monkeypatch.setattr(mod, "WORK_DIR", tmp_path, raising=False)
        monkeypatch.setattr(mod, "ALEMBIC_DIR", alembic_dir, raising=False)
    eng = models_mod.create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    for mod in (models_mod, gh_mod):
        monkeypatch.setattr(mod, "engine", eng)
    models_mod.init_and_upgrade_alembic()

    old_ts = datetime.now(UTC) - timedelta(days=30)
    with Session(eng) as sess:
        sess.add(SilverRepo(id=2001, full_name="acme/stale", full_name_lower="acme/stale", stars=500, updated_at=old_ts))
        sess.add(SilverRepo(id=2002, full_name="acme/large", full_name_lower="acme/large", stars=400, updated_at=datetime.now(UTC)))
        sess.add(models_mod.SilverRepoReadme(repo_id=2001, readme_sha="prev", readme_chars=9, readme_text="# Keep me"))
        sess.merge(BronzeFetchLog(cache_key="gh:backfill:acme/stale", source="github", http_status=200, etag="e-repo", fetched_at=old_ts))
        sess.merge(BronzeFetchLog(cache_key="gh:readme:2001", source="github", http_status=200, etag="e-doc", fetched_at=old_ts))
        sess.add(SilverRegistryListing(source="official_mcp", external_id="g1", github_full_name_lower="acme/gap", is_official=True))
        sess.commit()

    seen_inm: dict[str, str | None] = {}

    class _FakeClient:
        async def get(self, path: str, headers: dict[str, str] | None = None) -> httpx.Response:
            seen_inm[path] = (headers or {}).get("If-None-Match")
            req = httpx.Request("GET", f"{HTTPS}api.example.test{path}")
            if path == "/repos/acme/stale":
                return httpx.Response(304, headers={"ETag": "e-repo"}, request=req)
            if path == "/repos/acme/gap":
                return httpx.Response(
                    200,
                    headers={"ETag": "e-new"},
                    json={
                        "id": 2004, "full_name": "acme/gap", "html_url": f"{HTTPS}example.test/acme/gap",
                        "description": "Gap", "stargazers_count": 250, "forks_count": 20, "open_issues_count": 1,
                        "language": "Python", "license": {"spdx_id": "MIT"}, "archived": False, "fork": False,
                        "topics": ["mcp-server", "new-topic"], "created_at": "2026-01-01T00:00:00Z", "pushed_at": "2026-12-01T00:00:00Z",
                    },
                    request=req,
                )
            if path == "/repos/acme/stale/readme":
                return httpx.Response(304, headers={"ETag": "e-doc"}, request=req)
            if path == "/repos/acme/large/readme":
                return httpx.Response(200, headers={"ETag": "e-big"}, text="A" * 160_000, request=req)
            if path == "/repos/acme/gap/readme":
                return httpx.Response(200, headers={"ETag": "e-g"}, text="# Gap", request=req)
            return httpx.Response(404, request=req)

    async def _run_workers(items, base_url, headers, worker, controller, desc="", max_retries=3):
        client = _FakeClient()
        out = []
        for it in items:
            try:
                out.append((it, await worker(client, it), None))
            except Exception as exc:
                out.append((it, None, exc))
        return out

    monkeypatch.setattr(gh_mod, "async_http2_map", _run_workers)
    monkeypatch.setattr(gh_mod, "get_github_delays", lambda: (0.01, 0.01))

    gh_mod.run_backfill_and_readmes(backfill_top_n=10, readme_top_n=10, cache_ttl_hours=24.0, refresh_stale_top_n=5, stale_ttl_hours=168.0)

    assert seen_inm["/repos/acme/stale"] == "e-repo"
    assert seen_inm["/repos/acme/stale/readme"] == "e-doc"
    with Session(eng) as sess:
        log_304 = sess.get(BronzeFetchLog, "gh:backfill:acme/stale")
        assert log_304 is not None and log_304.http_status == 304
        log_new = sess.get(BronzeFetchLog, "gh:backfill:acme/gap")
        assert log_new is not None and log_new.etag == "e-new"
        doc_304 = sess.get(BronzeFetchLog, "gh:readme:2001")
        assert doc_304 is not None and doc_304.http_status == 304
        doc_big = sess.get(models_mod.SilverRepoReadme, 2002)
        assert doc_big is not None and doc_big.readme_chars == 160_000 and "truncated" in doc_big.readme_text




