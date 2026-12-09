"""Targeted regression tests for exhaustive end-to-end audit hardening fixes."""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest
from sqlmodel import Session

import agent_resources.clients as clients_mod
import agent_resources.github_ingest as gh_mod
import agent_resources.gold as gold_mod
import agent_resources.models as models_mod
import agent_resources.pipeline as pipe_mod
import agent_resources.registry_ingest as reg_mod
from agent_resources.display import render_dashboard_html
from agent_resources.gold import build_gold_marts
from agent_resources.models import (
    PipelineConfig,
    SilverRegistryListing,
    SilverRepo,
    init_and_upgrade_alembic,
    parse_github_repo_url,
    upsert_silver_repo,
)
from agent_resources.pipeline import run_pipeline


def _bind_temp_medallion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_path = tmp_path / "agent_resources_medallion.db"
    alembic_dir = tmp_path / "alembic"
    for mod in (clients_mod, models_mod, gold_mod, pipe_mod):
        monkeypatch.setattr(mod, "DB_PATH", db_path, raising=False)
        monkeypatch.setattr(mod, "WORK_DIR", tmp_path, raising=False)
        monkeypatch.setattr(mod, "ALEMBIC_DIR", alembic_dir, raising=False)
    test_engine = models_mod.create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    for mod in (models_mod, gh_mod, reg_mod, gold_mod):
        monkeypatch.setattr(mod, "engine", test_engine)
    return db_path


def test_pulsemcp_defaults_to_full_ingestion() -> None:
    """Keyless BIFF-AI/mcptoplist Parquet should ingest 100% of active PulseMCP servers by default."""
    cfg = PipelineConfig()
    assert cfg.pulsemcp_max_pages is None


def test_parse_github_repo_url_handles_ssh_schemes() -> None:
    """SSH and git+ssh URLs with userinfo (git@github.com) must normalize via parsed.hostname."""
    assert parse_github_repo_url("ssh://git@github.com/Owner/Repo.git") == ("owner/repo", "")
    assert parse_github_repo_url("git+ssh://git@github.com/ModelContextProtocol/servers.git") == (
        "modelcontextprotocol/servers",
        "",
    )


def test_upsert_silver_repo_backfills_missing_created_at(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Updating an existing SilverRepo backfills created_at when previously empty."""
    _bind_temp_medallion(tmp_path, monkeypatch)
    init_and_upgrade_alembic()
    with Session(models_mod.engine) as session:
        upsert_silver_repo(session, {"id": 42, "full_name": "acme/agent", "created_at": ""})
        session.commit()
        upsert_silver_repo(
            session,
            {"id": 42, "full_name": "acme/agent", "created_at": "2025-05-01T00:00:00Z"},
        )
        session.commit()
        repo = session.get(SilverRepo, 42)
        assert repo is not None
        assert repo.created_at == "2025-05-01T00:00:00Z"


def test_empty_gold_mart_fails_closed_and_renders_empty_dashboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty Gold mart blocks Kaggle publish with publish_receipt.json and renders a graceful empty-state dashboard."""
    db_path = _bind_temp_medallion(tmp_path, monkeypatch)
    monkeypatch.setattr(pipe_mod, "init_and_upgrade_alembic", lambda **_kw: None)
    monkeypatch.setattr(pipe_mod, "run_backfill_and_readmes", lambda **_kw: None)
    monkeypatch.setattr(pipe_mod, "build_gold_marts", lambda **_kw: pl.DataFrame())

    gold_df, errs = run_pipeline(
        PipelineConfig(
            skip_github=True,
            skip_registries=True,
            publish_kaggle_dataset=True,
            kaggle_dataset_slug="demo-org/custom-agent-db",
        )
    )
    assert gold_df.height == 0
    assert "publish_kaggle_dataset" in errs
    receipt = json.loads((tmp_path / "publish_receipt.json").read_text(encoding="utf-8"))
    assert receipt["published"] is False
    assert receipt["reason"] == "empty_gold_mart"
    assert receipt["dataset_slug"] == "demo-org/custom-agent-db"

    html_out = render_dashboard_html(gold_df, work_dir=tmp_path, db_path=db_path)
    assert "No Gold Repositories Materialized" in html_out
    assert "EMPTY_GOLD_MART" in html_out


def test_secondary_pandera_failure_isolated_and_custom_dataset_slug(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Secondary mart Pandera failure still writes gold_manifest.json with passed=False and custom dataset_slug."""
    _bind_temp_medallion(tmp_path, monkeypatch)
    init_and_upgrade_alembic()
    with Session(models_mod.engine) as session:
        session.add(
            SilverRepo(
                id=77,
                full_name="acme/mcp-demo",
                full_name_lower="acme/mcp-demo",
                description="MCP server demo",
                stars=120,
                forks=10,
                language="Python",
                license_spdx="MIT",
                created_at="2025-01-01T00:00:00Z",
                pushed_at="2026-12-01T00:00:00Z",
                topics_json='["mcp-server"]',
            )
        )
        session.add(
            SilverRepo(
                id=78,
                full_name="acme/noassert-agent",
                full_name_lower="acme/noassert-agent",
                description="Custom license agent",
                stars=90,
                forks=5,
                language="TypeScript",
                license_spdx="NOASSERTION",
                created_at="2025-02-01T00:00:00Z",
                pushed_at="2026-12-01T00:00:00Z",
                topics_json='["ai-agent"]',
            )
        )
        session.add(
            SilverRegistryListing(
                source="official_mcp",
                external_id="acme/mcp-demo",
                listing_type="mcp_server",
                name="mcp-demo",
                github_full_name_lower="acme/mcp-demo",
                is_official=True,
            )
        )
        session.commit()

    def _boom(_df: pl.DataFrame) -> pl.DataFrame:
        raise ValueError("synthetic schema mismatch")

    monkeypatch.setattr(gold_mod, "validate_registry_listings_mart", _boom)
    monkeypatch.setattr(gold_mod, "validate_daily_repo_snapshots", _boom)
    monkeypatch.setattr(gold_mod, "validate_daily_ecosystem_snapshots", _boom)

    errs: dict[str, str] = {}
    gold_df = build_gold_marts(stage_errors=errs, dataset_slug="custom-owner/custom-slug")
    assert gold_df.height == 2
    assert "validate_registry_listings_mart" in errs
    assert "validate_daily_repo_snapshots" in errs
    assert "validate_daily_ecosystem_snapshots" in errs

    manifest = json.loads((tmp_path / "gold_manifest.json").read_text(encoding="utf-8"))
    assert manifest["data_quality"]["passed"] is False
    assert "NOASSERTION" not in manifest["top_licenses"]
    assert manifest["top_licenses"] == {"MIT": 1}
    meta = json.loads((tmp_path / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "custom-owner/custom-slug"

    # Verify BronzePipelineRun in SQLite stayed synchronized with gold_manifest.json (no split-brain)
    from sqlmodel import select

    from agent_resources.models import BronzePipelineRun

    with Session(models_mod.engine) as session:
        runs = session.exec(select(BronzePipelineRun)).all()
        assert len(runs) == 1
        assert runs[0].dq_passed is False
        assert runs[0].status == "partial"


def test_backfill_and_readmes_logs_unexpected_errors_without_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Transient non-404 errors in backfill and README fetches are logged cleanly without aborting."""
    _bind_temp_medallion(tmp_path, monkeypatch)
    init_and_upgrade_alembic()
    with Session(models_mod.engine) as session:
        session.add(
            SilverRepo(
                id=99,
                full_name="acme/existing-agent",
                full_name_lower="acme/existing-agent",
                stars=50,
            )
        )
        session.add(
            SilverRegistryListing(
                source="official_mcp",
                external_id="acme/gap-agent",
                github_full_name_lower="acme/gap-agent",
            )
        )
        session.commit()

    monkeypatch.setattr(gh_mod, "get_github_delays", lambda: (0.0, 0.0))

    async def _fake_err_map(items, base_url, headers, worker, controller, desc="", max_retries=3):
        return [(it, None, RuntimeError("upstream 502")) for it in items]

    monkeypatch.setattr(gh_mod, "async_http2_map", _fake_err_map)
    gh_mod.run_backfill_and_readmes(backfill_top_n=5, readme_top_n=5, refresh_stale_top_n=0)
