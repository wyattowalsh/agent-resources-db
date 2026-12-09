"""Tests for CLI entrypoint, warm-DB schema evolution, and lazy Kaggle secret propagation."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import polars as pl
import pytest

import agent_resources.__main__ as cli_mod
import agent_resources.clients as clients_mod
import agent_resources.models as models_mod
import agent_resources.registry_ingest as reg_mod
from agent_resources._version import __version__

pytestmark = pytest.mark.unit


def test_cli_list_plugins_and_exit_codes(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    rc = cli_mod.main(["--list-plugins"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["package_version"] == __version__
    assert len(out["sources"]) >= 8
    assert len(out["metrics"]) >= 7
    assert len(out["taxonomy_rules"]) >= 9

    captured_cfgs: list[models_mod.PipelineConfig] = []
    monkeypatch.setattr(
        cli_mod,
        "run_pipeline",
        lambda cfg: (captured_cfgs.append(cfg) or pl.DataFrame({"id": [1]}), {}),
    )
    assert cli_mod.main(["--skip-github", "--dry-run", "--only-sources", "official_mcp, glama", "--kaggle-slug", "me/custom-ds"]) == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["dry_run"] is True and dry_out["gold_repos"] == 1
    assert captured_cfgs[-1].publish_kaggle_dataset is False
    assert captured_cfgs[-1].only_sources == ["official_mcp", "glama"]
    assert captured_cfgs[-1].kaggle_dataset_slug == "me/custom-ds"

    monkeypatch.setattr(cli_mod, "run_pipeline", lambda cfg: (pl.DataFrame(), {"mcp_registries": "boom"}))
    assert cli_mod.main(["--skip-github"]) == 1


def test_warm_sqlite_schema_evolution_adds_missing_columns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify upgrading a v0.2.0 SQLite DB lacking custom_metrics_json reconciles cleanly via ALTER TABLE."""
    db_path = tmp_path / "warm_v020.db"
    alembic_dir = tmp_path / "alembic"
    monkeypatch.setattr(clients_mod, "WORK_DIR", tmp_path)
    monkeypatch.setattr(clients_mod, "ALEMBIC_DIR", alembic_dir)
    monkeypatch.setattr(clients_mod, "DB_PATH", db_path)
    monkeypatch.setattr(models_mod, "ALEMBIC_DIR", alembic_dir)
    monkeypatch.setattr(models_mod, "DB_PATH", db_path)

    # Pre-create a legacy gold_agent_repo_mart table missing custom_metrics_json
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE gold_agent_repo_mart ("
            "repo_id INTEGER PRIMARY KEY, full_name VARCHAR NOT NULL, primary_category VARCHAR NOT NULL, "
            "stars INTEGER NOT NULL, ecosystem_score FLOAT NOT NULL)"
        )
        conn.commit()

    eng = models_mod.create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    monkeypatch.setattr(models_mod, "engine", eng)
    models_mod.init_and_upgrade_alembic()

    with sqlite3.connect(db_path) as conn:
        info = {row[1]: row for row in conn.execute("PRAGMA table_info(gold_agent_repo_mart)").fetchall()}
        conn.execute(
            "INSERT INTO gold_agent_repo_mart (repo_id, full_name, primary_category, stars, ecosystem_score) "
            "VALUES (1, 'acme/old', 'mcp-server', 10, 0.5)"
        )
        d7 = conn.execute("SELECT stars_delta_7d FROM gold_agent_repo_mart WHERE repo_id = 1").fetchone()[0]
    assert "custom_metrics_json" in info
    assert "glama_urls_json" in info
    assert "stars_delta_7d" in info
    assert d7 is None  # Nullable evolved columns must default to NULL, not 0


def test_lazy_glama_secret_resolution_propagates_to_sync_glama(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test: setting clients.GLAMA_API_KEY lazily after import must be seen by sync_glama."""
    db_path = tmp_path / "lazy.db"
    alembic_dir = tmp_path / "alembic"
    monkeypatch.setattr(clients_mod, "WORK_DIR", tmp_path)
    monkeypatch.setattr(clients_mod, "ALEMBIC_DIR", alembic_dir)
    monkeypatch.setattr(clients_mod, "DB_PATH", db_path)
    monkeypatch.setattr(models_mod, "ALEMBIC_DIR", alembic_dir)
    monkeypatch.setattr(models_mod, "DB_PATH", db_path)
    eng = models_mod.create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    monkeypatch.setattr(models_mod, "engine", eng)
    monkeypatch.setattr(reg_mod, "engine", eng)
    models_mod.init_and_upgrade_alembic()

    called = {"hit": False}

    def fake_glama(path: str, params: dict | None = None) -> dict:
        called["hit"] = True
        return {"servers": [], "pageInfo": {"hasNextPage": False}}

    monkeypatch.setattr(clients_mod, "GLAMA_API_KEY", "lazy-kaggle-key")
    monkeypatch.setattr(reg_mod, "glama_get", fake_glama)
    reg_mod.sync_glama(max_pages=1, reset_cursors=True)
    assert called["hit"] is True


def test_finalize_sqlite_succeeds_from_wal_with_pooled_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test: finalize_sqlite_for_export must never raise 'database is locked' from WAL mode."""
    db_path = tmp_path / "wal_export.db"
    alembic_dir = tmp_path / "alembic"
    monkeypatch.setattr(clients_mod, "WORK_DIR", tmp_path)
    monkeypatch.setattr(clients_mod, "ALEMBIC_DIR", alembic_dir)
    monkeypatch.setattr(clients_mod, "DB_PATH", db_path)
    monkeypatch.setattr(models_mod, "ALEMBIC_DIR", alembic_dir)
    monkeypatch.setattr(models_mod, "DB_PATH", db_path)

    eng = models_mod.create_engine(f"sqlite:///{db_path}")
    monkeypatch.setattr(models_mod, "engine", eng)
    models_mod.init_and_upgrade_alembic()

    # Force WAL mode on a pooled connection (matching Kaggle runtime)
    with eng.begin() as conn:
        conn.exec_driver_sql("PRAGMA journal_mode=WAL;")
        conn.exec_driver_sql("SELECT 1;")

    models_mod.finalize_sqlite_for_export()
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("PRAGMA journal_mode;").fetchone()[0].lower() == "delete"
        assert conn.execute("SELECT COUNT(*) FROM v_pipeline_health;").fetchone()[0] == 0


def test_per_source_fault_isolation_in_mcp_group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify a failing Glama auth call never prevents sibling PulseMCP from running."""
    from agent_resources.plugins import run_registered_sources

    db_path = tmp_path / "iso.db"
    alembic_dir = tmp_path / "alembic"
    monkeypatch.setattr(clients_mod, "WORK_DIR", tmp_path)
    monkeypatch.setattr(clients_mod, "ALEMBIC_DIR", alembic_dir)
    monkeypatch.setattr(clients_mod, "DB_PATH", db_path)
    monkeypatch.setattr(models_mod, "ALEMBIC_DIR", alembic_dir)
    monkeypatch.setattr(models_mod, "DB_PATH", db_path)
    eng = models_mod.create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    monkeypatch.setattr(models_mod, "engine", eng)
    monkeypatch.setattr(reg_mod, "engine", eng)
    models_mod.init_and_upgrade_alembic()

    pulsemcp_called = {"ok": False}

    def _fail_glama(*_a: object, **_kw: object) -> dict:
        raise RuntimeError("HTTP 401 Unauthorized")

    def _ok_pulse(*_a: object, **_kw: object) -> dict:
        pulsemcp_called["ok"] = True
        return {"servers": [], "metadata": {"nextCursor": ""}}

    monkeypatch.setattr(clients_mod, "GLAMA_API_KEY", "expired-key")
    monkeypatch.setattr(clients_mod, "PULSEMCP_API_KEY", "pulse-key")
    monkeypatch.setattr(reg_mod, "glama_get", _fail_glama)
    monkeypatch.setattr(reg_mod, "pulsemcp_get", _ok_pulse)

    errs: dict[str, str] = {}
    run_registered_sources(
        group="mcp_registry",
        enabled_names={"glama", "pulsemcp"},
        stage_errors=errs,
        glama_max_pages=1,
        pulsemcp_max_pages=1,
        reset_cursors=True,
    )
    assert "source:glama" in errs
    assert "source:pulsemcp" not in errs
    assert pulsemcp_called["ok"] is True

    # Verify PulseMCP skips cleanly with 0 items and no error when PULSEMCP_API_KEY is unset
    monkeypatch.setattr(clients_mod, "PULSEMCP_API_KEY", None)
    assert reg_mod.sync_pulsemcp(max_pages=1, reset_cursors=True) == 0


