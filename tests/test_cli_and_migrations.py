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

    def _ok_pulse_bytes(_url: str) -> bytes:
        import io

        pulsemcp_called["ok"] = True
        buf = io.BytesIO()
        pl.DataFrame(
            {
                "canonical_server_key": ["demo/pulse-server", "demo/inactive"],
                "name": ["pulse-server", "inactive-server"],
                "repo_url": ["demo/pulse-server", "demo/inactive"],
                "on_pulsemcp": [True, True],
                "is_active": [True, False],
                "on_official_mcp_registry": [False, False],
                "repo_stars_current": [120, 5],
                "mcptoplist_rank": [42, 999],
                "first_seen": ["2026-01-01", "2025-01-01"],
            }
        ).write_parquet(buf)
        return buf.getvalue()

    monkeypatch.setattr(clients_mod, "GLAMA_API_KEY", "expired-key")
    monkeypatch.setattr(reg_mod, "glama_get", _fail_glama)
    monkeypatch.setattr(reg_mod, "fetch_bytes", _ok_pulse_bytes)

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

    # Fresh TTL cache hit short-circuits with 0 rows
    assert reg_mod.sync_pulsemcp(max_pages=1, reset_cursors=False) == 0

    # Missing on_pulsemcp column degrades gracefully to 0
    def _missing_col_bytes(_url: str) -> bytes:
        import io

        buf = io.BytesIO()
        pl.DataFrame({"name": ["x"]}).write_parquet(buf)
        return buf.getvalue()

    monkeypatch.setattr(reg_mod, "fetch_bytes", _missing_col_bytes)
    assert reg_mod.sync_pulsemcp(max_pages=1, reset_cursors=True) == 0


def test_chartdb_export_cli_and_erd_renderer(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ChartDB SQLite JSON introspection, DBML export, ERD HTML, and --export-chartdb CLI."""
    import agent_resources.chartdb as chartdb_mod

    db_path = tmp_path / "chartdb_test.db"
    alembic_dir = tmp_path / "alembic"
    for mod in (clients_mod, models_mod, chartdb_mod, cli_mod):
        monkeypatch.setattr(mod, "DB_PATH", db_path, raising=False)
        monkeypatch.setattr(mod, "WORK_DIR", tmp_path, raising=False)
        monkeypatch.setattr(mod, "ALEMBIC_DIR", alembic_dir, raising=False)
    eng = models_mod.create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    monkeypatch.setattr(models_mod, "engine", eng)
    models_mod.init_and_upgrade_alembic()
    capsys.readouterr()

    rc = cli_mod.main(["--export-schema"])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["tables"] >= 8
    assert summary["views"] >= 5
    assert summary["virtual_relations"] == 2
    assert Path(summary["chartdb_json"]).exists()
    assert Path(summary["tbls_json"]).exists()
    assert Path(summary["dbml"]).exists()

    # Verify tbls/Liam ERD JSON structure + DBML 2.0 enrichment (Project, TableGroup, Notes, indexes)
    tbls_payload = json.loads(Path(summary["tbls_json"]).read_text(encoding="utf-8"))
    assert tbls_payload["driver"]["name"] == "sqlite"
    assert any(t["type"] == "VIEW" for t in tbls_payload["tables"])
    assert any(r["virtual"] is True for r in tbls_payload["relations"])
    assert any(r["virtual"] is False for r in tbls_payload["relations"])
    dbml_text = Path(summary["dbml"]).read_text(encoding="utf-8")
    assert "Project chartdb_test" in dbml_text
    assert "TableGroup bronze_layer" in dbml_text
    assert "TableGroup silver_layer" in dbml_text
    assert "TableGroup gold_layer" in dbml_text
    assert "indexes {" in dbml_text
    assert "Note:" in dbml_text

    schema_with_internal = chartdb_mod.introspect_sqlite_for_chartdb(db_path=db_path, include_internal=True)
    assert any(t["table"] == "alembic_version" for t in schema_with_internal["tables"])
    tbls_with_internal = chartdb_mod.introspect_sqlite_for_tbls(db_path=db_path, include_internal=True)
    assert any(t["name"] == "alembic_version" for t in tbls_with_internal["tables"])
    assert chartdb_mod._medallion_layer("alembic_version") == "Meta"
    assert chartdb_mod._base_type("VARCHAR(128)") == "varchar"

    erd_html = chartdb_mod.render_chartdb_erd_html(db_path=db_path)
    assert "Copy ChartDB SQLite JSON" in erd_html
    assert "Copy tbls JSON (Liam ERD)" in erd_html
    assert "Copy DBML 2.0" in erd_html
    assert "Open Live Liam ERD" in erd_html
    assert "Open ChartDB Editor" in erd_html
    assert "gold_agent_repo_mart" in erd_html
    assert "Analytical SQL Views" in erd_html


def test_cli_discover_missing_db_exits_cleanly_without_creating_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Running --discover before the DB exists prints an error to stderr and does not create a 0-byte DB."""
    missing_db = tmp_path / "nonexistent.db"
    monkeypatch.setattr(cli_mod, "DB_PATH", missing_db)
    rc = cli_mod.main(["--discover", "gems"])
    assert rc == 2
    assert not missing_db.exists()
    assert "Database not found" in capsys.readouterr().err


def test_cli_sync_kaggle_meta_success_and_missing_creds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--sync-kaggle-meta pushes metadata when credentials exist and returns exit code 1 when unavailable."""
    monkeypatch.setattr(cli_mod, "WORK_DIR", tmp_path)
    monkeypatch.setattr(cli_mod, "resolve_kaggle_credentials", lambda: True)
    monkeypatch.setattr(cli_mod, "_sync_kaggle_dataset_metadata", lambda slug, wdir: slug == "me/ds" and wdir == tmp_path)

    rc_ok = cli_mod.main(["--sync-kaggle-meta", "--kaggle-slug", "me/ds"])
    assert rc_ok == 0
    payload_ok = json.loads(capsys.readouterr().out)
    assert payload_ok["metadata_synced"] is True
    assert payload_ok["credentials_found"] is True

    monkeypatch.setattr(cli_mod, "resolve_kaggle_credentials", lambda: False)
    rc_no_creds = cli_mod.main(["--sync-kaggle-meta", "--kaggle-slug", "me/ds"])
    assert rc_no_creds == 1
    payload_fail = json.loads(capsys.readouterr().out)
    assert payload_fail["metadata_synced"] is False
    assert payload_fail["credentials_found"] is False




