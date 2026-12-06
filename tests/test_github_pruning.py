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


