"""Offline end-to-end tests covering GitHub ingest, registry ingest, Gold marts, plugins, and run_pipeline."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import agent_resources.clients as clients_mod
import agent_resources.github_ingest as gh_mod
import agent_resources.gold as gold_mod
import agent_resources.models as models_mod
import agent_resources.registry_ingest as reg_mod
from agent_resources.gold import build_gold_marts, run_stage
from agent_resources.models import PipelineConfig
from agent_resources.pipeline import run_pipeline
from agent_resources.plugins import (
    MetricSpec,
    SourceSpec,
    register_metric,
    register_source,
    unregister_metric,
    unregister_source,
)

pytestmark = pytest.mark.e2e
HTTPS = "https" + "://"


def _bind_temp_medallion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    db_path = tmp_path / "agent_resources_medallion.db"
    alembic_dir = tmp_path / "alembic"
    for mod in (clients_mod, models_mod, gold_mod):
        monkeypatch.setattr(mod, "DB_PATH", db_path, raising=False)
        monkeypatch.setattr(mod, "WORK_DIR", tmp_path, raising=False)
        monkeypatch.setattr(mod, "ALEMBIC_DIR", alembic_dir, raising=False)
    test_engine = models_mod.create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    for mod in (models_mod, gh_mod, reg_mod, gold_mod):
        monkeypatch.setattr(mod, "engine", test_engine)
    return db_path, alembic_dir


def test_full_offline_pipeline_e2e_with_plugins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise all 9 sources, Core backfill, README cache, custom plugins, Pandera, and Kaggle dataset prep."""
    db_path, _alembic_dir = _bind_temp_medallion(tmp_path, monkeypatch)

    sample_repo = {
        "id": 1001,
        "full_name": "anthropics/skills",
        "owner": {"login": "anthropics", "type": "Organization"},
        "name": "skills",
        "html_url": f"{HTTPS}github.com/anthropics/skills",
        "homepage": "",
        "description": "Official Anthropic agent skills catalog",
        "stargazers_count": 5400,
        "forks_count": 420,
        "open_issues_count": 12,
        "language": "Python",
        "license": {"spdx_id": "MIT"},
        "archived": False,
        "fork": False,
        "topics": ["agent-skills", "claude-code", "mcp-server"],
        "created_at": "2025-01-01T00:00:00Z",
        "updated_at": "2026-12-01T00:00:00Z",
        "pushed_at": "2026-12-05T00:00:00Z",
    }
    gap_repo = {
        "id": 1002,
        "full_name": "modelcontextprotocol/servers",
        "owner": {"login": "modelcontextprotocol", "type": "Organization"},
        "name": "servers",
        "html_url": f"{HTTPS}github.com/modelcontextprotocol/servers",
        "homepage": "",
        "description": "Official Model Context Protocol reference servers",
        "stargazers_count": 18000,
        "forks_count": 2100,
        "open_issues_count": 40,
        "language": "TypeScript",
        "license": {"spdx_id": "MIT"},
        "archived": False,
        "fork": False,
        "topics": ["mcp-server", "model-context-protocol"],
        "created_at": "2024-11-01T00:00:00Z",
        "updated_at": "2026-12-01T00:00:00Z",
        "pushed_at": "2026-12-05T00:00:00Z",
    }

    # Mock GitHub discovery & catalog APIs
    monkeypatch.setattr(gh_mod, "SEED_TOPICS", ["mcp-server"])

    def fake_gh_get(path: str, params: dict | None = None) -> dict:
        if path == "/rate_limit":
            return {"resources": {"search": {"limit": 30, "remaining": 30}, "core": {"limit": 5000, "remaining": 5000}}}
        if path == "/search/topics":
            return {"items": [{"name": "mcp-server", "display_name": "MCP Server", "score": 1.0, "short_description": "MCP"}], "incomplete_results": False}
        if path == "/search/repositories":
            return {"items": [sample_repo], "total_count": 1, "incomplete_results": False}
        if path.endswith("/git/trees/HEAD"):
            return {"truncated": False, "tree": [{"path": "skills/demo/SKILL.md", "sha": "abc"}]}
        return {}

    def fake_gh_get_raw(path: str) -> str:
        if "marketplace.json" in path:
            return json.dumps({"plugins": [{"name": "demo-plugin", "source": "plugins/demo", "description": "Demo"}]})
        return "[]"

    monkeypatch.setattr(gh_mod, "gh_get", fake_gh_get)
    monkeypatch.setattr(gh_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(reg_mod, "gh_get", fake_gh_get)
    monkeypatch.setattr(reg_mod, "gh_get_raw", fake_gh_get_raw)
    monkeypatch.setattr(reg_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(clients_mod, "GLAMA_API_KEY", "test-key")
    monkeypatch.setattr(reg_mod, "SKILLS_SH_SEED_QUERIES", ["agent"])

    # Mock external registries
    monkeypatch.setattr(
        reg_mod,
        "official_mcp_get",
        lambda path, params=None: {
            "servers": [
                {
                    "server": {
                        "name": "io.modelcontextprotocol/filesystem",
                        "version": "1.0.0",
                        "description": "Filesystem MCP",
                        "repository": {"url": f"{HTTPS}github.com/modelcontextprotocol/servers", "subfolder": "src/filesystem"},
                        "packages": [{"registryType": "npm", "identifier": "@mcp/fs"}],
                    }
                }
            ],
            "metadata": {"nextCursor": ""},
        },
    )
    monkeypatch.setattr(
        reg_mod,
        "glama_get",
        lambda path, params=None: {
            "servers": [
                {
                    "id": "glama_1",
                    "name": "Anthropic Skills",
                    "namespace": "@anthropics",
                    "slug": "skills",
                    "description": "Glama listing",
                    "repository": {"url": f"{HTTPS}github.com/anthropics/skills"},
                    "attributes": ["official"],
                    "tools": [{"name": "run"}],
                }
            ],
            "pageInfo": {"hasNextPage": False, "endCursor": ""},
        },
    )

    def _fake_mcptoplist_parquet(_url: str) -> bytes:
        import io

        buf = io.BytesIO()
        pl.DataFrame(
            {
                "canonical_server_key": ["modelcontextprotocol/servers"],
                "name": ["pulse-fs"],
                "repo_url": [f"{HTTPS}github.com/modelcontextprotocol/servers"],
                "on_pulsemcp": [True],
                "is_active": [True],
                "on_official_mcp_registry": [True],
                "repo_stars_current": [18000],
                "mcptoplist_rank": [1],
                "first_seen": ["2025-01-01"],
            }
        ).write_parquet(buf)
        return buf.getvalue()

    monkeypatch.setattr(reg_mod, "fetch_bytes", _fake_mcptoplist_parquet)
    monkeypatch.setattr(
        reg_mod,
        "stealth_get_text",
        lambda url: f"<urlset><url><loc>{HTTPS}mcp.so/server/skills/anthropics</loc></url></urlset>",
    )

    # Mock concurrent HTTP/2 sweeps (skills.sh, backfill, READMEs)
    async def fake_async_http2_map(items, base_url, headers, worker, controller, desc="", max_retries=3):
        out = []
        for it in items:
            if "skills.sh" in base_url:
                out.append((it, {"skills": [{"source": "anthropics/skills", "name": "pdf", "installs": 250}]}, None))
            elif desc.startswith("Backfilling"):
                out.append((it, gap_repo if it == "modelcontextprotocol/servers" else None, None))
            else:
                out.append((it, "# Official README\nDetails here.", None))
        return out

    monkeypatch.setattr(reg_mod, "async_http2_map", fake_async_http2_map)
    monkeypatch.setattr(gh_mod, "async_http2_map", fake_async_http2_map)

    # Register a custom source plugin and custom metric plugin to verify zero-edit extensibility
    custom_ran: list[bool] = []

    @register_source(
        SourceSpec(
            name="custom_test_dir",
            label="Custom Test Directory",
            group="custom",
            description="Custom plugin executed automatically by run_pipeline.",
        )
    )
    def _custom_source(**kwargs: object) -> None:
        custom_ran.append(True)

    @register_metric(
        MetricSpec(
            name="custom_star_flag",
            weight=0.0,
            output_column="is_mega_repo",
            description="Derived indicator for repos above 10k stars.",
        )
    )
    def _custom_metric(df: pl.DataFrame, ctx: dict[str, np.ndarray]) -> np.ndarray:
        return (ctx["stars"] >= 10000).astype(np.float64)

    try:
        cfg = PipelineConfig(
            github_pages_per_seed=1,
            top_topic_candidates=5,
            harvest_top_k_topics=1,
            official_mcp_max_pages=1,
            glama_max_pages=1,
            pulsemcp_max_pages=1,
            mcpso_max_urls=10,
            backfill_top_n=10,
            readme_top_n=10,
            force_refetch=True,
        )
        gold_df, stage_errors = run_pipeline(cfg)
        assert stage_errors == {}
        assert custom_ran == [True]
        assert gold_df.height == 2
        assert "is_mega_repo" in gold_df.columns
        assert "is_on_custom_test_dir" in gold_df.columns

        # Verify Kaggle dataset artifacts and manifest
        for fname in (
            "gold_agent_repo_mart.parquet",
            "gold_agent_repo_mart.csv",
            "gold_registry_listings_mart.parquet",
            "gold_registry_gap_mart.parquet",
            "gold_topic_governance_mart.parquet",
            "silver_repo_readmes.parquet",
            "gold_manifest.json",
            "dataset-metadata.json",
            "chartdb_schema.json",
            "tbls_schema.json",
            "schema.dbml",
        ):
            assert (tmp_path / fname).exists(), f"Missing artifact: {fname}"

        cdb_schema = json.loads((tmp_path / "chartdb_schema.json").read_text())
        assert len(cdb_schema["tables"]) >= 8
        assert len(cdb_schema["pk_info"]) >= 8
        assert len(cdb_schema["views"]) >= 5
        tbls_schema = json.loads((tmp_path / "tbls_schema.json").read_text())
        assert tbls_schema["driver"]["name"] == "sqlite"
        assert len(tbls_schema["relations"]) >= 7

        listings_mart = pl.read_parquet(tmp_path / "gold_registry_listings_mart.parquet")
        assert listings_mart.height >= 1
        assert "repo_stars" in listings_mart.columns

        manifest = json.loads((tmp_path / "gold_manifest.json").read_text())
        from agent_resources._version import __version__
        assert manifest["schema_version"] == "3.0.0"
        assert manifest["package_version"] == __version__
        assert manifest["snapshot_days_retained"] == 1
        assert manifest["data_quality"]["passed"] is True
        assert any(s["name"] == "custom_test_dir" for s in manifest["registered_sources"])
        assert any(m["name"] == "custom_star_flag" for m in manifest["registered_metrics"])

        conn = sqlite3.connect(db_path)
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "delete"
        assert conn.execute("SELECT COUNT(*) FROM v_top_agent_repos").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM v_glama_attribution").fetchone()[0] >= 1
        custom_rows = conn.execute("SELECT custom_metrics_json FROM gold_agent_repo_mart").fetchall()
        assert any("is_mega_repo" in r[0] for r in custom_rows)
        conn.close()
    finally:
        unregister_source("custom_test_dir")
        unregister_metric("custom_star_flag")


def test_run_stage_fault_isolation_and_empty_gold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _bind_temp_medallion(tmp_path, monkeypatch)
    models_mod.init_and_upgrade_alembic()
    errs: dict[str, str] = {}
    assert run_stage("ok_stage", lambda: None, errs) is True
    assert run_stage("bad_stage", lambda: (_ for _ in ()).throw(ValueError("bad")), errs) is False
    assert "bad_stage" in errs
    empty_df = build_gold_marts(stage_errors=errs)
    assert empty_df.height == 0


def test_pipeline_dq_gated_publish_and_only_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify DQ-gated Kaggle publish blocks on failed DQ, uploads on passed DQ, and honors only_sources."""
    import agent_resources.pipeline as pipe_mod

    _bind_temp_medallion(tmp_path, monkeypatch)
    monkeypatch.setattr(pipe_mod, "WORK_DIR", tmp_path)
    monkeypatch.setattr(pipe_mod, "init_and_upgrade_alembic", lambda **_kw: None)
    monkeypatch.setattr(pipe_mod, "run_backfill_and_readmes", lambda **kw: None)

    # 1. DQ gate failed -> blocks publish & writes publish_receipt.json
    def _fake_gold_fail(**_kw: object) -> pl.DataFrame:
        (tmp_path / "gold_manifest.json").write_text(
            json.dumps({"data_quality": {"passed": False}}), encoding="utf-8"
        )
        return pl.DataFrame({"id": [1]})

    pub_calls: list[dict] = []
    monkeypatch.setattr(pipe_mod, "build_gold_marts", _fake_gold_fail)
    monkeypatch.setattr(pipe_mod, "publish_kaggle_dataset", lambda **kw: pub_calls.append(kw) or {"published": True})

    cfg_fail = PipelineConfig(
        skip_github=True,
        skip_registries=True,
        publish_kaggle_dataset=True,
        publish_only_if_dq_passed=True,
    )
    _, errs = run_pipeline(cfg_fail)
    assert "publish_kaggle_dataset" in errs
    assert pub_calls == []
    receipt = json.loads((tmp_path / "publish_receipt.json").read_text())
    assert receipt["published"] is False and receipt["reason"] == "dq_gate_failed"

    # 2. DQ gate passed -> invokes publish_kaggle_dataset + passes only_sources allowlist
    def _fake_gold_ok(**_kw: object) -> pl.DataFrame:
        (tmp_path / "gold_manifest.json").write_text(
            json.dumps({"data_quality": {"passed": True}}), encoding="utf-8"
        )
        return pl.DataFrame({"id": [1, 2]})

    seen_enabled: list[set[str] | None] = []
    monkeypatch.setattr(pipe_mod, "build_gold_marts", _fake_gold_ok)
    monkeypatch.setattr(
        pipe_mod,
        "run_registered_sources",
        lambda **kw: seen_enabled.append(kw.get("enabled_names")) or {},
    )
    cfg_ok = PipelineConfig(
        skip_github=True,
        skip_registries=False,
        only_sources=["official_mcp"],
        publish_kaggle_dataset=True,
        publish_only_if_dq_passed=True,
    )
    _, errs_ok = run_pipeline(cfg_ok)
    assert errs_ok == {}
    assert len(pub_calls) == 1
    assert all(e == {"official_mcp"} for e in seen_enabled)

    # 3. Unknown source name in only_sources fails fast with ValueError
    with pytest.raises(ValueError, match="Unknown source plugin"):
        run_pipeline(PipelineConfig(skip_github=True, only_sources=["nonexistent_typo"]))

    # 4. Missing gold_manifest.json fails closed when publish_only_if_dq_passed=True
    (tmp_path / "gold_manifest.json").unlink(missing_ok=True)
    monkeypatch.setattr(pipe_mod, "build_gold_marts", lambda **_kw: pl.DataFrame({"id": [1]}))
    _, errs_missing = run_pipeline(
        PipelineConfig(skip_github=True, skip_registries=True, publish_kaggle_dataset=True, publish_only_if_dq_passed=True)
    )
    assert "publish_kaggle_dataset" in errs_missing


