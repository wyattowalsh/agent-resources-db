"""Tests for daily per-repo and ecosystem snapshots, idempotency, momentum view, and repo refresh."""
from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

import agent_resources.clients as clients_mod
import agent_resources.gold as gold_mod
import agent_resources.models as models_mod
from agent_resources.gold import build_gold_marts

pytestmark = pytest.mark.e2e


def _bind_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_path = tmp_path / "agent_resources_medallion.db"
    alembic_dir = tmp_path / "alembic"
    for mod in (clients_mod, models_mod, gold_mod):
        monkeypatch.setattr(mod, "DB_PATH", db_path, raising=False)
        monkeypatch.setattr(mod, "WORK_DIR", tmp_path, raising=False)
        monkeypatch.setattr(mod, "ALEMBIC_DIR", alembic_dir, raising=False)
    eng = models_mod.create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    for mod in (models_mod, gold_mod):
        monkeypatch.setattr(mod, "engine", eng)
    return db_path


def test_daily_snapshots_multiday_idempotency_and_momentum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify multi-day snapshot accumulation, same-day idempotency, v_repo_momentum deltas, and is_fork refresh."""
    db_path = _bind_db(tmp_path, monkeypatch)
    models_mod.init_and_upgrade_alembic()

    day1 = datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC)
    day2 = datetime(2026, 12, 9, 12, 0, 0, tzinfo=UTC)

    raw_a = {
        "id": 5001, "full_name": "acme/alpha-mcp", "html_url": "",
        "description": "MCP server", "stargazers_count": 100, "forks_count": 10, "open_issues_count": 2,
        "language": "Python", "license": {"spdx_id": "MIT"}, "archived": False, "fork": False,
        "topics": ["mcp-server"], "created_at": "2026-01-01T00:00:00Z", "pushed_at": "2026-12-08T00:00:00Z",
    }
    raw_b = {
        "id": 5002, "full_name": "acme/beta-agent", "html_url": "",
        "description": "AI agent", "stargazers_count": 200, "forks_count": 20, "open_issues_count": 1,
        "language": "TypeScript", "license": {"spdx_id": "MIT"}, "archived": False, "fork": False,
        "topics": ["ai-agents"], "created_at": "2026-01-01T00:00:00Z", "pushed_at": "2026-12-08T00:00:00Z",
    }
    with models_mod.Session(models_mod.engine) as sess:
        models_mod.upsert_silver_repo(sess, raw_a)
        models_mod.upsert_silver_repo(sess, raw_b)
        sess.commit()

    monkeypatch.setattr(gold_mod, "utcnow", lambda: day1)
    gold_day1 = build_gold_marts(run_started_at=day1)
    assert gold_day1["momentum_window_days"].to_list() == [0, 0]
    assert gold_day1["stars_delta_7d"].to_list() == [None, None]
    assert gold_day1["is_new_7d"].to_list() == [False, False]

    # Day 2: alpha-mcp surges by +250 stars (overtaking beta-agent in rank!), plus new repo gamma joins
    raw_a_day2 = {**raw_a, "stargazers_count": 350, "pushed_at": "2026-12-09T00:00:00Z"}
    raw_c = {
        "id": 5003, "full_name": "acme/gamma-skill", "html_url": "",
        "description": "Agent skill", "stargazers_count": 50, "forks_count": 5, "open_issues_count": 0,
        "language": "Python", "license": {"spdx_id": "MIT"}, "archived": False, "fork": False,
        "topics": ["agent-skills"], "created_at": "2026-12-09T00:00:00Z", "pushed_at": "2026-12-09T00:00:00Z",
    }
    with models_mod.Session(models_mod.engine) as sess:
        models_mod.upsert_silver_repo(sess, raw_a_day2)
        models_mod.upsert_silver_repo(sess, raw_c)
        sess.commit()

    monkeypatch.setattr(gold_mod, "utcnow", lambda: day2)
    build_gold_marts(run_started_at=day2)
    # Re-run on Day 2 to verify same-day idempotency (zero duplicate rows)
    gold_day2 = build_gold_marts(run_started_at=day2)
    day2_by_name = {r["full_name"]: r for r in gold_day2.iter_rows(named=True)}
    assert day2_by_name["acme/alpha-mcp"]["momentum_window_days"] == 1
    assert day2_by_name["acme/alpha-mcp"]["stars_delta_7d"] == 250
    assert day2_by_name["acme/alpha-mcp"]["rank_delta_7d"] == 1
    assert day2_by_name["acme/gamma-skill"]["stars_delta_7d"] is None
    assert day2_by_name["acme/gamma-skill"]["is_new_7d"] is True

    assert (tmp_path / "gold_daily_repo_snapshots.parquet").exists()
    assert (tmp_path / "gold_daily_ecosystem_snapshots.parquet").exists()
    snaps_df = pl.read_parquet(tmp_path / "gold_daily_repo_snapshots.parquet")
    assert snaps_df.height == 5  # 2 repos Day 1 + 3 repos Day 2

    with sqlite3.connect(db_path) as conn:
        eco_days = conn.execute("SELECT snapshot_date, repos_total, total_stars FROM v_daily_ecosystem_trend").fetchall()
        assert len(eco_days) == 2
        assert eco_days[0][0] == "2026-12-09" and eco_days[0][2] == 600
        assert eco_days[1][0] == "2026-12-08" and eco_days[1][2] == 300

        mom = conn.execute("SELECT full_name, days_observed, stars_delta, rank_delta FROM v_repo_momentum").fetchall()
        by_name = {r[0]: r for r in mom}
        assert by_name["acme/alpha-mcp"] == ("acme/alpha-mcp", 2, 250, 1)
        assert by_name["acme/beta-agent"] == ("acme/beta-agent", 2, 0, -1)

    # Verify upsert_silver_repo refreshes is_fork & url and v_repo_momentum excludes newly forked/archived repos
    with models_mod.Session(models_mod.engine) as sess:
        models_mod.upsert_silver_repo(sess, {**raw_b, "fork": True, "html_url": "/acme/beta-fork"})
        sess.commit()
        refreshed = sess.get(models_mod.SilverRepo, 5002)
        assert refreshed is not None and refreshed.is_fork is True and refreshed.url == "/acme/beta-fork"

    day3 = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)
    monkeypatch.setattr(gold_mod, "utcnow", lambda: day3)
    gold_day3 = build_gold_marts(run_started_at=day3)
    day3_by_name = {r["full_name"]: r for r in gold_day3.iter_rows(named=True)}
    assert day3_by_name["acme/gamma-skill"]["is_new_7d"] is True
    assert day3_by_name["acme/alpha-mcp"]["is_new_7d"] is False
    with sqlite3.connect(db_path) as conn:
        mom_names = {r[0] for r in conn.execute("SELECT full_name FROM v_repo_momentum").fetchall()}
        top_row = conn.execute("SELECT full_name, stars_delta_7d, rank_delta_7d, is_new_7d FROM v_top_agent_repos WHERE full_name = 'acme/alpha-mcp'").fetchone()
    assert "acme/beta-agent" not in mom_names
    assert top_row == ("acme/alpha-mcp", 250, 1, 0)

    # Verify styled notebook HTML renderers produce valid, escaped output
    import json

    from agent_resources.display import (
        render_dashboard_html,
        render_hero_html,
        render_install_banner_html,
        render_pipeline_status_html,
    )

    (tmp_path / "publish_receipt.json").write_text(
        json.dumps({"published": True, "dataset_slug": "wyattowalsh/agent-resources-db"}),
        encoding="utf-8",
    )
    assert "Medallion Architecture" in render_hero_html()
    assert "v0.3.0" in render_install_banner_html("0.3.0")
    assert "SUCCESS" in render_pipeline_status_html(gold_day3.height, {})
    assert "PARTIAL" in render_pipeline_status_html(gold_day3.height, {"source:x": "<err>"})
    dash = render_dashboard_html(gold_day3, work_dir=tmp_path, db_path=db_path, top_n=10)
    assert "Top 10 AI Agent Repositories" in dash
    assert "acme/alpha-mcp" in dash
    assert "NEW" in dash
    assert "DQ Gates" in dash and "Pandera VALID" in dash
    assert "Published &rarr; wyattowalsh/agent-resources-db" in dash
    assert "<svg " in dash and "Total Stars Trajectory" in dash
    assert "Filter by repository name..." in dash and "Glama" in dash
    assert "Copy ChartDB SQLite JSON" in dash and "Open ChartDB Editor" in dash
    assert "Copy tbls JSON (Liam ERD)" in dash and "Open Live Liam ERD" in dash
    assert "mcptoplist.com" in dash



