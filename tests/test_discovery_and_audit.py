"""Regression tests for live-run audit fixes, two-tier taxonomy, and discovery views."""
from __future__ import annotations

import inspect as py_inspect
import io
import sqlite3
from pathlib import Path

import polars as pl
import pytest
from sqlmodel import Session, select

import agent_resources.clients as clients_mod
import agent_resources.github_ingest as gh_mod
import agent_resources.gold as gold_mod
import agent_resources.models as models_mod
import agent_resources.pipeline as pipe_mod
import agent_resources.registry_ingest as reg_mod
from agent_resources.chartdb import render_chartdb_erd_html
from agent_resources.display import render_dashboard_html
from agent_resources.gold import build_gold_marts
from agent_resources.models import (
    BronzeFetchLog,
    SilverRegistryListing,
    SilverRepo,
    init_and_upgrade_alembic,
)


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


def test_chartdb_erd_uses_valid_html5_arrow_entity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ERD panel must render valid HTML5 numeric arrow entity instead of literal &dashrightarrow;."""
    db_path = _bind_temp_medallion(tmp_path, monkeypatch)
    init_and_upgrade_alembic()
    html_out = render_chartdb_erd_html(db_path=db_path)
    assert "&dashrightarrow;" not in html_out
    assert "&#x21E2;" in html_out


def test_pulsemcp_uncapped_default_and_auto_upgrades_capped_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sync_pulsemcp defaults to uncapped ingestion and auto-bypasses stale 5,000-row capped caches."""
    assert py_inspect.signature(reg_mod.sync_pulsemcp).parameters["max_pages"].default is None
    assert py_inspect.signature(reg_mod.run_mcp_registries).parameters["pulsemcp_max_pages"].default is None

    _bind_temp_medallion(tmp_path, monkeypatch)
    init_and_upgrade_alembic()
    with Session(models_mod.engine) as session:
        session.add(
            BronzeFetchLog(
                cache_key="pulsemcp:mcptoplist:servers.parquet",
                source="pulsemcp",
                endpoint="parquet:mcptoplist",
                http_status=200,
                item_count=5000,
                incomplete_results=False,
            )
        )
        session.commit()

    sample_df = pl.DataFrame(
        {
            "canonical_server_key": ["alpha-mcp", "beta-mcp", "gamma-mcp"],
            "name": ["Alpha", "Beta", "Gamma"],
            "repo_url": ["", "", ""],
            "repo_stars_current": [100, 200, 300],
            "on_pulsemcp": [True, True, True],
            "is_active": [True, True, True],
            "on_official_mcp_registry": [True, False, False],
        }
    )
    buf = io.BytesIO()
    sample_df.write_parquet(buf)
    parquet_bytes = buf.getvalue()

    monkeypatch.setattr(reg_mod, "fetch_bytes", lambda _url: parquet_bytes)
    added = reg_mod.sync_pulsemcp()
    assert added == 3
    with Session(models_mod.engine) as session:
        log = session.get(BronzeFetchLog, "pulsemcp:mcptoplist:servers.parquet")
        assert log is not None
        assert log.item_count == 3
        assert log.incomplete_results is False


def test_mcpso_does_not_cache_zero_item_sitemap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty mcp.so sitemap responses must not write a 24h BronzeFetchLog entry."""
    _bind_temp_medallion(tmp_path, monkeypatch)
    init_and_upgrade_alembic()

    monkeypatch.setattr(reg_mod, "stealth_get_text", lambda _url: "<urlset></urlset>")
    added = reg_mod.sync_mcpso(mcpso_max_urls=100)
    assert added == 0
    with Session(models_mod.engine) as session:
        assert session.get(BronzeFetchLog, "mcpso:sitemap") is None


def test_two_tier_taxonomy_prefers_repo_identity() -> None:
    """Repo name & topic identity (Tier 1) must beat incidental mcp_server listing types (Tier 2)."""
    cases = [
        ("acme/browser-use", '["browser-use","ai-agent"]', "Autonomous browser agent", ["mcp_server"], "computer-browser-use"),
        ("acme/claude-plugins-official", '["claude-code"]', "Official plugins", ["mcp_server", "plugin"], "agent-plugin"),
        ("acme/azure-skills", '["azure"]', "Official skills pack", ["mcp_server", "skill"], "agent-skills"),
        ("acme/agentic-awesome-skills", '["skills"]', "Curated agentic skills", ["mcp_server", "skill"], "agent-skills"),
        ("acme/gemini-cli", '["cli","ai"]', "Terminal AI coding agent", ["mcp_server"], "coding-agent"),
        ("acme/claude-mem", '["claude-code"]', "Persistent agent memory", ["skill"], "memory-context"),
        ("acme/chrome-devtools-mcp", '["mcp-server","devtools"]', "DevTools MCP server", ["mcp_server"], "mcp-server"),
    ]
    for full_name, topics_json, desc, ltypes, expected_primary in cases:
        primary, cats = gold_mod.classify_repo(topics_json, desc, ltypes, full_name=full_name)
        assert primary == expected_primary, f"{full_name}: got {primary} (cats={cats}), expected {expected_primary}"
        assert expected_primary in cats


def test_advanced_discovery_views_and_dashboard_tabs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All 4 new discovery SQL views populate accurately and render in the interactive dashboard tabs."""
    db_path = _bind_temp_medallion(tmp_path, monkeypatch)
    init_and_upgrade_alembic()
    with Session(models_mod.engine) as session:
        session.add(
            SilverRepo(
                id=101,
                full_name="acme/fast-mcp-tools",
                full_name_lower="acme/fast-mcp-tools",
                description="High-velocity MCP server",
                stars=850,
                forks=140,
                language="TypeScript",
                license_spdx="MIT",
                created_at="2026-10-15T00:00:00Z",
                pushed_at="2026-12-08T00:00:00Z",
                topics_json='["mcp-server"]',
            )
        )
        session.add(
            SilverRepo(
                id=102,
                full_name="acme/browser-use",
                full_name_lower="acme/browser-use",
                description="Autonomous browser agent",
                stars=45000,
                forks=5000,
                language="Python",
                license_spdx="MIT",
                created_at="2024-11-01T00:00:00Z",
                pushed_at="2026-12-08T00:00:00Z",
                topics_json='["browser-use","ai-agent"]',
            )
        )
        session.add(
            SilverRegistryListing(
                source="official_mcp",
                external_id="acme/fast-mcp-tools",
                listing_type="mcp_server",
                name="fast-mcp-tools",
                github_full_name_lower="acme/fast-mcp-tools",
                tools_count=18,
                remotes_count=2,
                downloads=12000,
                is_official=True,
            )
        )
        session.add(
            SilverRegistryListing(
                source="glama",
                external_id="glama-fast-mcp",
                listing_type="mcp_server",
                name="fast-mcp-tools",
                canonical_url="https://glama.ai/mcp/reference",
                github_full_name_lower="acme/fast-mcp-tools",
                tools_count=18,
                is_official=False,
            )
        )
        session.commit()

    gold_df = build_gold_marts()
    assert gold_df.height == 2

    with sqlite3.connect(db_path) as conn:
        gems = conn.execute("SELECT full_name, gem_score FROM v_hidden_gems").fetchall()
        rising = conn.execute("SELECT full_name FROM v_rising_stars").fetchall()
        champs = conn.execute("SELECT primary_category, full_name FROM v_category_champions").fetchall()
        mcps = conn.execute("SELECT full_name, total_tools, total_remotes FROM v_mcp_powerhouses").fetchall()

    assert [r[0] for r in gems] == ["acme/fast-mcp-tools"]
    assert gems[0][1] > 0.0
    assert [r[0] for r in rising] == ["acme/fast-mcp-tools"]
    assert ("computer-browser-use", "acme/browser-use") in champs
    assert ("mcp-server", "acme/fast-mcp-tools") in champs
    # Cross-source max prevents double-counting 18 (official_mcp) + 18 (glama) -> 18, not 36
    assert mcps == [("acme/fast-mcp-tools", 18, 2)]

    html_out = render_dashboard_html(gold_df, work_dir=tmp_path, db_path=db_path)
    assert "Discover Awesome Items" in html_out
    assert "Hidden Gems (1)" in html_out
    assert "Rising Newcomers (1)" in html_out
    assert "Category Champions (2)" in html_out
    assert "MCP Powerhouses (1)" in html_out
    assert "Top Languages" in html_out
    assert "Top Licenses" in html_out
    assert "Day 1 baseline captured" in html_out

    # CLI --discover queries discovery SQL views cleanly as JSON
    import json
    from contextlib import redirect_stdout
    from io import StringIO

    import agent_resources.__main__ as cli_mod

    monkeypatch.setattr(cli_mod, "DB_PATH", db_path)
    buf = StringIO()
    with redirect_stdout(buf):
        rc = cli_mod.main(["--discover", "gems", "--limit", "5"])
    assert rc == 0
    cli_data = json.loads(buf.getvalue())
    assert list(cli_data.keys()) == ["v_hidden_gems"]
    assert cli_data["v_hidden_gems"][0]["full_name"] == "acme/fast-mcp-tools"

    # Backward compatibility: render_dashboard_html degrades gracefully if a newer SQL view is absent
    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP VIEW v_hidden_gems;")
        conn.commit()
    html_fallback = render_dashboard_html(gold_df, work_dir=tmp_path, db_path=db_path)
    assert "Hidden Gems (0)" in html_fallback


def test_monorepo_sums_within_source_and_maxes_across_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Monorepos sum tools/downloads within each directory source, then take max across sources."""
    _bind_temp_medallion(tmp_path, monkeypatch)
    init_and_upgrade_alembic()
    with Session(models_mod.engine) as session:
        session.add(
            SilverRepo(
                id=201,
                full_name="acme/mcp-monorepo",
                full_name_lower="acme/mcp-monorepo",
                description="Official MCP monorepo",
                stars=5000,
                forks=500,
                language="TypeScript",
                license_spdx="MIT",
                created_at="2025-01-01T00:00:00Z",
                pushed_at="2026-12-08T00:00:00Z",
                topics_json='["mcp-server"]',
            )
        )
        # Two sub-servers in Glama (10 + 15 = 25 tools) + one overlapping listing in official_mcp (10 tools)
        session.add(
            SilverRegistryListing(
                source="glama",
                external_id="g1",
                listing_type="mcp_server",
                name="fs",
                canonical_url="https://glama.ai/mcp/reference",
                github_full_name_lower="acme/mcp-monorepo",
                repo_subpath="src/fs",
                tools_count=10,
                downloads=1000,
            )
        )
        session.add(
            SilverRegistryListing(
                source="glama",
                external_id="g2",
                listing_type="mcp_server",
                name="git",
                canonical_url="https://glama.ai/mcp/reference",
                github_full_name_lower="acme/mcp-monorepo",
                repo_subpath="src/git",
                tools_count=15,
                downloads=2000,
            )
        )
        session.add(
            SilverRegistryListing(
                source="official_mcp",
                external_id="o1",
                listing_type="mcp_server",
                name="fs",
                github_full_name_lower="acme/mcp-monorepo",
                repo_subpath="src/fs",
                tools_count=10,
                downloads=1000,
                is_official=True,
            )
        )
        session.commit()

    gold_df = build_gold_marts()
    row = gold_df.row(0, named=True)
    assert row["total_listings"] == 3
    assert row["registry_source_count"] == 2
    assert row["total_tools"] == 25
    assert row["total_downloads"] == 3000


def test_analytics_notebook_and_view_descriptions_are_complete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """All 3 modular analytics notebooks validate under nbformat v4 and all 13 SQL views carry rich tbls descriptions."""
    import ast

    import nbformat

    from agent_resources.chartdb import introspect_sqlite_for_tbls

    db_path = _bind_temp_medallion(tmp_path, monkeypatch)
    init_and_upgrade_alembic()
    tbls = introspect_sqlite_for_tbls(db_path=db_path)
    views = [t for t in tbls["tables"] if t["type"] == "VIEW"]
    assert len(views) == 13
    for v in views:
        assert v["comment"] and v["comment"] != "Analytical Gold/Silver SQL view"

    kaggle_dir = Path(__file__).resolve().parent.parent / "kaggle"
    modular_nbs = [
        ("01-ecosystem-eda-discovery.ipynb", 8),
        ("02-ml-networks-registries.ipynb", 7),
        ("03-semantic-omni-embeddings.ipynb", 5),
    ]
    for nb_name, expected_cells in modular_nbs:
        nb_path = kaggle_dir / nb_name
        nb = nbformat.read(nb_path, as_version=4)
        nbformat.validate(nb)
        assert len(nb.cells) == expected_cells
        full_src = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
        for cell in nb.cells:
            if cell.cell_type == "code":
                py_src = "\n".join("" if ln.lstrip().startswith(("!", "%")) else ln for ln in cell.source.splitlines())
                ast.parse(py_src)
        # Guard against Parquet column mismatch regressions (gold_agent_repo_mart.parquet uses 'id' & 'sources')
        assert 'embed_df.select(["repo_id"' not in full_src
        assert "registry_sources" not in full_src


def test_official_mcp_monorepo_tree_preserves_mcp_server_listing_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """modelcontextprotocol/servers src/*/README.md entries must ingest as mcp_server, not plugin."""
    _bind_temp_medallion(tmp_path, monkeypatch)
    init_and_upgrade_alembic()
    monkeypatch.setattr(
        reg_mod,
        "gh_get",
        lambda _path, params=None: {
            "truncated": False,
            "tree": [
                {"path": "src/filesystem/README.md", "sha": "aaa111"},
                {"path": "src/git/README.md", "sha": "bbb222"},
                {"path": "skills/demo/SKILL.md", "sha": "ccc333"},
                {"path": "plugins/demo/plugin.json", "sha": "ddd444"},
            ],
        },
    )
    with Session(models_mod.engine) as session:
        added = reg_mod._ingest_github_catalog(
            session,
            "official_mcp",
            "modelcontextprotocol/servers",
            [],
            "mcp_server",
            True,
            False,
            24.0,
            True,
        )
        assert added == 4
        rows = {
            r.external_id: r.listing_type
            for r in session.exec(
                select(SilverRegistryListing).where(SilverRegistryListing.source == "official_mcp")
            ).all()
        }
    assert rows["modelcontextprotocol/servers:src/filesystem"] == "mcp_server"
    assert rows["modelcontextprotocol/servers:src/git"] == "mcp_server"
    assert rows["modelcontextprotocol/servers:skills/demo"] == "skill"
    assert rows["modelcontextprotocol/servers:plugins/demo"] == "plugin"


def test_mcpso_distinct_external_ids_for_same_owner_servers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multiple /server/<repo>/<same_owner> URLs must produce distinct external_ids and repo names."""
    _bind_temp_medallion(tmp_path, monkeypatch)
    init_and_upgrade_alembic()
    scheme = "https://"
    xml_body = (
        "<urlset>"
        f"<url><loc>{scheme}mcp.so/server/filesystem/modelcontextprotocol</loc></url>"
        f"<url><loc>{scheme}mcp.so/server/git/modelcontextprotocol</loc></url>"
        f"<url><loc>{scheme}mcp.so/servers/standalone-tool</loc></url>"
        "</urlset>"
    )
    monkeypatch.setattr(reg_mod, "stealth_get_text", lambda _url: xml_body)
    added = reg_mod.sync_mcpso(mcpso_max_urls=100, force_refetch=True)
    assert added == 3
    with Session(models_mod.engine) as session:
        rows = {
            r.external_id: r
            for r in session.exec(
                select(SilverRegistryListing).where(SilverRegistryListing.source == "mcpso")
            ).all()
        }
    assert len(rows) == 3
    assert set(rows.keys()) == {
        "modelcontextprotocol/filesystem",
        "modelcontextprotocol/git",
        "standalone-tool",
    }
    assert rows["modelcontextprotocol/filesystem"].name == "filesystem"
    assert rows["modelcontextprotocol/filesystem"].github_full_name_lower == "modelcontextprotocol/filesystem"
    assert rows["modelcontextprotocol/git"].name == "git"
    assert rows["standalone-tool"].name == "standalone-tool"


def test_backfill_strips_synthetic_etag_and_preserves_fetch_log_etag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Synthetic _etag metadata is stripped before upsert_silver_repo while persisted on BronzeFetchLog."""
    _bind_temp_medallion(tmp_path, monkeypatch)
    init_and_upgrade_alembic()
    with Session(models_mod.engine) as session:
        session.add(
            SilverRegistryListing(
                source="official_mcp",
                external_id="acme/etag-test",
                listing_type="mcp_server",
                name="etag-test",
                github_full_name_lower="acme/etag-test",
            )
        )
        session.commit()

    monkeypatch.setattr(gh_mod, "get_github_delays", lambda: (0.0, 0.0))
    seen_payloads: list[dict] = []
    orig_upsert = gh_mod.upsert_silver_repo

    def _spy_upsert(session, raw, discovery_source="github_topic"):
        seen_payloads.append(dict(raw))
        return orig_upsert(session, raw, discovery_source=discovery_source)

    monkeypatch.setattr(gh_mod, "upsert_silver_repo", _spy_upsert)

    async def _fake_map(items, base_url, headers, fn, ctrl, desc=""):
        if "Backfilling" in desc:
            return [
                (
                    it,
                    {
                        "id": 9001,
                        "full_name": "acme/etag-test",
                        "description": "Test repo",
                        "stargazers_count": 42,
                        "forks_count": 3,
                        "open_issues_count": 0,
                        "topics": ["mcp-server"],
                        "owner": {"login": "acme", "type": "Organization"},
                        "_etag": 'W/"abc123"',
                    },
                    None,
                )
                for it in items
            ]
        return []

    monkeypatch.setattr(gh_mod, "async_http2_map", _fake_map)
    gh_mod.run_backfill_and_readmes(backfill_top_n=5, readme_top_n=0, refresh_stale_top_n=0)

    assert len(seen_payloads) == 1
    assert "_etag" not in seen_payloads[0]
    with Session(models_mod.engine) as session:
        repo = session.get(SilverRepo, 9001)
        assert repo is not None and repo.full_name_lower == "acme/etag-test"
        log = session.get(BronzeFetchLog, "gh:backfill:acme/etag-test")
        assert log is not None
        assert log.etag == 'W/"abc123"'


def test_upsert_silver_repo_handles_rename_collision_on_existing_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Renaming an existing SilverRepo onto a full_name_lower held by a stale repo must not raise IntegrityError."""
    _bind_temp_medallion(tmp_path, monkeypatch)
    init_and_upgrade_alembic()
    with Session(models_mod.engine) as session:
        models_mod.upsert_silver_repo(session, {"id": 1001, "full_name": "org/old-name", "stargazers_count": 50})
        models_mod.upsert_silver_repo(session, {"id": 1002, "full_name": "org/target-name", "stargazers_count": 5})
        session.commit()

        # Repo 1001 is renamed to org/target-name, colliding with stale repo 1002
        models_mod.upsert_silver_repo(session, {"id": 1001, "full_name": "org/target-name", "stargazers_count": 99})
        session.commit()

        r1 = session.get(SilverRepo, 1001)
        r2 = session.get(SilverRepo, 1002)
        assert r1 is not None and r1.full_name_lower == "org/target-name"
        assert r2 is not None and r2.full_name_lower == "org/target-name#stale_1002"


def test_glama_empty_canonical_url_triggers_dq_attribution_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty Glama canonical_url must not produce [''] in glama_urls or bypass the DQ attribution gate."""
    _bind_temp_medallion(tmp_path, monkeypatch)
    init_and_upgrade_alembic()
    with Session(models_mod.engine) as session:
        session.add(
            SilverRepo(
                id=301,
                full_name="acme/glama-no-url",
                full_name_lower="acme/glama-no-url",
                description="Glama MCP server missing canonical URL",
                stars=250,
                forks=20,
                language="TypeScript",
                license_spdx="MIT",
                created_at="2025-06-01T00:00:00Z",
                pushed_at="2026-12-08T00:00:00Z",
                topics_json='["mcp-server"]',
            )
        )
        session.add(
            SilverRegistryListing(
                source="glama",
                external_id="glama-missing-url",
                listing_type="mcp_server",
                name="glama-no-url",
                canonical_url="",
                github_full_name_lower="acme/glama-no-url",
            )
        )
        session.commit()

    gold_df = build_gold_marts()
    row = gold_df.row(0, named=True)
    assert row["is_on_glama"] is True
    assert row["glama_urls"] == []
    dq = gold_mod.run_data_quality_gates(gold_df)
    assert dq["glama_missing_attribution_url"] == 1
    assert dq["passed"] is False


def test_parse_reset_delay_rejects_non_finite_values() -> None:
    """_parse_reset_delay must return None for NaN and +/-Inf instead of clamping to max_s."""
    for bad in ("inf", "-inf", "Infinity", "nan", float("inf"), float("-inf"), float("nan")):
        assert clients_mod._parse_reset_delay(bad) is None


def test_analytics_notebooks_embedded_sql_and_parquet_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every SQL query and input Parquet filename in the 3 modular analytics notebooks matches the live schema."""
    import ast
    import re

    import nbformat

    db_path = _bind_temp_medallion(tmp_path, monkeypatch)
    init_and_upgrade_alembic()
    kaggle_dir = Path(__file__).resolve().parent.parent / "kaggle"
    allowed_inputs = set(clients_mod.KAGGLE_ARTIFACT_FILES) | {"repo_embeddings_2d.parquet"}
    sql_checked = 0

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        for nb_path in sorted(kaggle_dir.glob("0*.ipynb")):
            nb = nbformat.read(nb_path, as_version=4)
            for cell in nb.cells:
                if cell.cell_type != "code":
                    continue
                for pq in re.findall(r"[\w.-]+\.parquet", cell.source):
                    assert pq in allowed_inputs, f"Unexpected Parquet reference {pq} in {nb_path.name}"
                py_src = "\n".join(
                    "" if ln.lstrip().startswith(("!", "%")) else ln for ln in cell.source.splitlines()
                )
                tree = ast.parse(py_src)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Constant) and isinstance(node.value, str):
                        s = node.value.strip()
                        if s.upper().startswith("SELECT ") and " FROM " in s.upper():
                            conn.execute(s).fetchall()
                            sql_checked += 1
    assert sql_checked >= 7


def test_clients_fault_injection_and_corrupt_db_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise corrupt SQLite recovery, RFC-7231 Retry-After parsing, WaitStandardRateLimit, and curl_cffi fallback."""
    import builtins
    from types import SimpleNamespace

    # 1. Corrupt existing DB_PATH is auto-removed cleanly by seed_kaggle_input_db
    bad_db = tmp_path / "agent_resources_medallion.db"
    bad_db.write_bytes(b"not a valid sqlite file")
    monkeypatch.setattr(clients_mod, "WORK_DIR", tmp_path)
    monkeypatch.setattr(clients_mod, "ALEMBIC_DIR", tmp_path / "alembic")
    monkeypatch.setattr(clients_mod, "DB_PATH", bad_db)
    monkeypatch.setattr(clients_mod, "IS_KAGGLE", False)
    assert clients_mod.seed_kaggle_input_db() is None
    assert not bad_db.exists()

    # 2. _parse_reset_delay handles RFC-7231 HTTP-date & rejects malformed strings
    delay_http_date = clients_mod._parse_reset_delay("Wed, 21 Oct 2026 07:28:00 GMT", min_s=2.0, max_s=300.0)
    assert delay_http_date is not None and 2.0 <= delay_http_date <= 300.0
    assert clients_mod._parse_reset_delay("definitely-not-a-date") is None

    # 3. _is_registry_retryable handles curl_cffi module errors and non-retryable errors
    CurlErr = type("CurlError", (Exception,), {"__module__": "curl_cffi.requests.errors"})
    assert clients_mod._is_registry_retryable(CurlErr("tls reset")) is True
    assert clients_mod._is_registry_retryable(ValueError("bad input")) is False

    # 4. WaitStandardRateLimit extracts Retry-After header cleanly
    waiter = clients_mod.WaitStandardRateLimit()
    fake_exc = SimpleNamespace(response=SimpleNamespace(headers={"Retry-After": "12"}))
    fake_state = SimpleNamespace(outcome=SimpleNamespace(exception=lambda: fake_exc), attempt_number=1)
    assert waiter(fake_state) == 13.0

    # 5. stealth_get_text falls back to httpx when curl_cffi is unavailable
    real_import = builtins.__import__

    def _no_cffi(name, *args, **kwargs):
        if name == "curl_cffi" or name.startswith("curl_cffi."):
            raise ImportError("simulated missing curl_cffi")
        return real_import(name, *args, **kwargs)

    class _FakeResp:
        text = "<urlset/>"

        def raise_for_status(self) -> None:
            return None

    class _FakeClient:
        def get(self, _url: str) -> _FakeResp:
            return _FakeResp()

    monkeypatch.setattr(builtins, "__import__", _no_cffi)
    monkeypatch.setattr(clients_mod, "get_http_client", lambda *_a, **_kw: _FakeClient())
    assert clients_mod.stealth_get_text("https://mcp.so/sitemap.xml") == "<urlset/>"


def test_all_external_links_include_noopener_noreferrer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every target=_blank anchor in display.py, chartdb.py, and all 4 Kaggle notebooks must include rel=noopener noreferrer."""
    import re

    import nbformat

    db_path = _bind_temp_medallion(tmp_path, monkeypatch)
    init_and_upgrade_alembic()
    from agent_resources.display import render_hero_html

    hero = render_hero_html()
    erd = render_chartdb_erd_html(db_path=db_path)
    for html_doc in (hero, erd):
        anchors = re.findall(r"<a\b[^>]*target=[\"']_blank[\"'][^>]*>", html_doc)
        assert anchors
        for tag in anchors:
            assert 'rel="noopener noreferrer"' in tag, f"Missing rel=noopener noreferrer on: {tag}"

    kaggle_dir = Path(__file__).resolve().parent.parent / "kaggle"
    for nb_path in sorted(kaggle_dir.glob("*.ipynb")):
        nb = nbformat.read(nb_path, as_version=4)
        for cell in nb.cells:
            anchors = re.findall(r"<a\b[^>]*target=[\"']_blank[\"'][^>]*>", cell.source)
            for tag in anchors:
                assert "noopener noreferrer" in tag, f"Missing rel=noopener noreferrer in {nb_path.name}: {tag}"


def test_source_coverage_regression_warnings_in_gold_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """build_gold_marts flags >=50% per-source drops vs. prior UTC snapshot without falsely failing hard DQ gates."""
    import json

    _bind_temp_medallion(tmp_path, monkeypatch)
    init_and_upgrade_alembic()
    with Session(models_mod.engine) as session:
        session.add(
            models_mod.GoldDailyEcosystemSnapshot(
                snapshot_date="2026-12-08",
                repos_total=25,
                active_90d_repos=20,
                official_repos=5,
                readmes_cached=10,
                listings_total=30,
                gap_repos=0,
                total_stars=5000,
                total_downloads=1000,
                median_stars=100.0,
                category_counts_json='{"mcp-server": 25}',
                source_coverage_json='{"official_mcp": 20, "glama": 12}',
            )
        )
        session.add(
            SilverRepo(
                id=401,
                full_name="acme/only-survivor",
                full_name_lower="acme/only-survivor",
                description="Surviving MCP server",
                stars=300,
                forks=30,
                language="Python",
                license_spdx="MIT",
                created_at="2025-05-01T00:00:00Z",
                pushed_at="2026-12-09T00:00:00Z",
                topics_json='["mcp-server"]',
            )
        )
        session.add(
            SilverRegistryListing(
                source="official_mcp",
                external_id="acme/only-survivor",
                listing_type="mcp_server",
                name="only-survivor",
                github_full_name_lower="acme/only-survivor",
                is_official=True,
            )
        )
        session.commit()

    gold_df = build_gold_marts()
    assert gold_df.height == 1
    manifest = json.loads((tmp_path / "gold_manifest.json").read_text(encoding="utf-8"))
    dq = manifest["data_quality"]
    assert dq["passed"] is True
    assert dq["source_coverage_deltas"]["official_mcp"]["previous"] == 20
    assert dq["source_coverage_deltas"]["official_mcp"]["current"] == 1
    assert dq["source_coverage_deltas"]["official_mcp"]["delta"] == -19
    assert any(w.startswith("official_mcp:") for w in dq["source_regression_warnings"])
    assert any(w.startswith("glama:") for w in dq["source_regression_warnings"])
    dash_html = render_dashboard_html(gold_df, work_dir=tmp_path, db_path=tmp_path / "agent_resources_medallion.db")
    assert "Coverage Regression" in dash_html
    assert "official_mcp:" in dash_html


def test_kaggle_dataset_metadata_10_of_10_usability_and_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """dataset-metadata.json satisfies every Kaggle 10/10 Usability check and publish_kaggle_dataset syncs it."""
    import json
    import sys
    from types import ModuleType

    _bind_temp_medallion(tmp_path, monkeypatch)
    init_and_upgrade_alembic()
    with Session(models_mod.engine) as session:
        session.add(
            SilverRepo(
                id=501,
                full_name="acme/usability-mcp",
                full_name_lower="acme/usability-mcp",
                description="MCP server for usability test",
                stars=420,
                forks=42,
                language="Python",
                license_spdx="MIT",
                created_at="2025-06-01T00:00:00Z",
                pushed_at="2026-12-09T00:00:00Z",
                topics_json='["mcp-server"]',
            )
        )
        session.add(
            SilverRegistryListing(
                source="glama",
                external_id="glama-usability",
                listing_type="mcp_server",
                name="usability-mcp",
                canonical_url="https://glama.ai/mcp/reference",
                github_full_name_lower="acme/usability-mcp",
                is_official=True,
            )
        )
        session.commit()

    gold_df = build_gold_marts()
    assert gold_df.height == 1

    meta_path = tmp_path / "dataset-metadata.json"
    cover_path = tmp_path / "dataset-cover-image.png"
    assert meta_path.exists()
    assert cover_path.exists() and cover_path.stat().st_size > 1000

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert 6 <= len(meta["title"]) <= 50
    assert 20 <= len(meta["subtitle"]) <= 80
    assert meta["licenses"] == [{"name": "MIT"}]
    assert len(meta["keywords"]) >= 3
    assert meta["expectedUpdateFrequency"] == "daily"
    assert "Glama" in meta["userSpecifiedSources"] and "mcptoplist.com" in meta["userSpecifiedSources"]
    assert meta["image"] == "dataset-cover-image.png"
    assert "## Quickstart" in meta["description"]

    resources = meta["resources"]
    paths = [r["path"] for r in resources]
    assert len(paths) == len(set(paths))
    assert "gold_agent_repo_mart.csv" in paths
    assert "gold_agent_repo_mart.parquet" in paths
    assert "agent_resources_medallion.db" in paths
    assert "gold_manifest.json" in paths
    for res in resources:
        assert (tmp_path / res["path"]).exists(), f"Missing resource file: {res['path']}"
        assert res["description"]
        if "schema" in res:
            for f in res["schema"]["fields"]:
                assert f["description"]
                assert not f["description"].startswith("Derived Gold/Silver attribute"), f"Generic description for {f['name']} in {res['path']}"
        if res["path"] == "gold_agent_repo_mart.parquet":
            field_names = [f["name"] for f in res["schema"]["fields"]]
            assert field_names == list(gold_df.columns)

    # Verify publish_kaggle_dataset uploads clean data artifacts (not metadata/cover) and calls dataset_metadata_update
    uploaded_batches: list[list[str]] = []
    synced_calls: list[tuple[str, str]] = []

    fake_hub = ModuleType("kagglehub")

    def _fake_upload(_slug: str, stage_dir: str, version_notes: str = "") -> None:
        uploaded_batches.append(sorted(p.name for p in Path(stage_dir).iterdir()))

    fake_hub.dataset_upload = _fake_upload  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kagglehub", fake_hub)

    fake_kaggle_mod = ModuleType("kaggle.api.kaggle_api_extended")

    class _FakeKaggleApi:
        def authenticate(self) -> None:
            return None

        def dataset_metadata_update(self, slug: str, path: str) -> None:
            synced_calls.append((slug, path))

    fake_kaggle_mod.KaggleApi = _FakeKaggleApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kaggle", ModuleType("kaggle"))
    monkeypatch.setitem(sys.modules, "kaggle.api", ModuleType("kaggle.api"))
    monkeypatch.setitem(sys.modules, "kaggle.api.kaggle_api_extended", fake_kaggle_mod)
    monkeypatch.setattr(clients_mod, "get_secret", lambda names, _lbl: "tok-123" if "KAGGLE_API_TOKEN" in names else None)

    receipt = clients_mod.publish_kaggle_dataset(
        dataset_slug="wyattowalsh/agent-resources-db",
        work_dir=tmp_path,
    )
    assert receipt["published"] is True
    assert receipt["metadata_synced"] is True
    assert "dataset-metadata.json" not in uploaded_batches[0]
    assert "dataset-cover-image.png" not in uploaded_batches[0]
    assert synced_calls == [("wyattowalsh/agent-resources-db", str(tmp_path))]

    # Dashboard surfaces metadata_synced pill cleanly
    html_synced = render_dashboard_html(gold_df, work_dir=tmp_path, db_path=tmp_path / "agent_resources_medallion.db")
    assert "Metadata Synced" in html_synced

    # Transient SystemExit(1) recovers on retry without blocking publish
    flaky_attempts = {"n": 0}

    class _FlakyMetaApi(_FakeKaggleApi):
        def dataset_metadata_update(self, slug: str, path: str) -> None:
            flaky_attempts["n"] += 1
            if flaky_attempts["n"] == 1:
                raise SystemExit(1)
            synced_calls.append((slug, path))

    fake_kaggle_mod.KaggleApi = _FlakyMetaApi  # type: ignore[attr-defined]
    assert clients_mod._sync_kaggle_dataset_metadata("wyattowalsh/agent-resources-db", tmp_path, initial_delay_s=0.0) is True
    assert flaky_attempts["n"] == 2

    # Auth error fails fast on attempt 1 without retrying
    auth_attempts = {"n": 0}

    class _AuthFailMetaApi(_FakeKaggleApi):
        def dataset_metadata_update(self, _slug: str, _path: str) -> None:
            auth_attempts["n"] += 1
            raise RuntimeError("401 Unauthorized")

    fake_kaggle_mod.KaggleApi = _AuthFailMetaApi  # type: ignore[attr-defined]
    assert clients_mod._sync_kaggle_dataset_metadata("wyattowalsh/agent-resources-db", tmp_path, initial_delay_s=0.0) is False
    assert auth_attempts["n"] == 1

    # Graceful degradation when KaggleApi.dataset_metadata_update persistently calls sys.exit(1)
    class _FailingMetaApi(_FakeKaggleApi):
        def dataset_metadata_update(self, _slug: str, _path: str) -> None:
            raise SystemExit(1)

    fake_kaggle_mod.KaggleApi = _FailingMetaApi  # type: ignore[attr-defined]
    monkeypatch.setattr(clients_mod.time, "sleep", lambda _s: None)
    receipt2 = clients_mod.publish_kaggle_dataset(
        dataset_slug="wyattowalsh/agent-resources-db",
        work_dir=tmp_path,
    )
    assert receipt2["published"] is True
    assert receipt2["metadata_synced"] is False
    html_skipped = render_dashboard_html(gold_df, work_dir=tmp_path, db_path=tmp_path / "agent_resources_medallion.db")
    assert "Metadata Sync Skipped" in html_skipped

    # Exercise stage_cover_image repo-asset fallback and missing-asset warning path
    import agent_resources.kaggle_meta as km_mod

    monkeypatch.setattr(km_mod.importlib.resources, "files", lambda _pkg: (_ for _ in ()).throw(FileNotFoundError("no pkg")))
    fallback_dir = tmp_path / "fallback_cover"
    fallback_dir.mkdir()
    assert km_mod.stage_cover_image(fallback_dir) == km_mod.KAGGLE_COVER_IMAGE_NAME
    assert (fallback_dir / km_mod.KAGGLE_COVER_IMAGE_NAME).exists()

    monkeypatch.setattr(km_mod, "KAGGLE_COVER_IMAGE_NAME", "nonexistent-cover.png")
    assert km_mod.stage_cover_image(fallback_dir) is None


def test_full_multiday_fixture_all_13_artifacts_views_and_metadata_schemas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multi-day fixture populating all 13 artifacts verifies every view, metadata column schema, and notebook column contract."""
    import json
    import re

    import nbformat

    db_path = _bind_temp_medallion(tmp_path, monkeypatch)
    init_and_upgrade_alembic()

    with Session(models_mod.engine) as session:
        # Prior UTC day snapshots so 7-day momentum & sparkline populate
        session.add(
            models_mod.GoldDailyEcosystemSnapshot(
                snapshot_date="2026-12-08",
                repos_total=2,
                active_90d_repos=2,
                official_repos=1,
                readmes_cached=2,
                listings_total=3,
                gap_repos=1,
                total_stars=1500,
                total_downloads=2000,
                median_stars=750.0,
                category_counts_json='{"mcp-server": 1, "coding-agent": 1}',
                source_coverage_json='{"official_mcp": 1, "glama": 1}',
            )
        )
        session.add(
            models_mod.GoldDailyRepoSnapshot(
                snapshot_date="2026-12-08",
                repo_id=601,
                full_name="acme/omni-mcp",
                primary_category="mcp-server",
                stars=900,
                forks=100,
                open_issues=5,
                stars_per_day=8.0,
                is_active_90d=True,
                registry_source_count=2,
                total_downloads=1500,
                ecosystem_score=0.75,
                rank_overall=2,
            )
        )
        session.add(
            SilverRepo(
                id=601,
                full_name="acme/omni-mcp",
                full_name_lower="acme/omni-mcp",
                description="Full-featured MCP server with remote endpoints",
                stars=1050,
                forks=130,
                open_issues=4,
                language="TypeScript",
                license_spdx="MIT",
                created_at="2026-09-01T00:00:00Z",
                pushed_at="2026-12-09T00:00:00Z",
                topics_json='["mcp-server","ai-agent"]',
            )
        )
        session.add(
            SilverRepo(
                id=602,
                full_name="acme/code-pilot",
                full_name_lower="acme/code-pilot",
                description="Autonomous terminal coding agent",
                stars=600,
                forks=85,
                open_issues=12,
                language="Python",
                license_spdx="Apache-2.0",
                created_at="2026-10-01T00:00:00Z",
                pushed_at="2026-12-09T00:00:00Z",
                topics_json='["coding-agent","ai-agent"]',
            )
        )
        session.add(
            models_mod.SilverRepoReadme(
                repo_id=601,
                readme_sha="sha601",
                readme_text="# Omni MCP\nProduction MCP server with tools and remote transport.",
                readme_chars=65,
            )
        )
        session.add(
            models_mod.SilverTopic(
                name="mcp-server",
                matched_query="mcp-server",
                repo_count=120,
                signal_score=0.92,
                status="keep",
                prune_reason="curated_seed",
                curated=True,
            )
        )
        session.add(
            SilverRegistryListing(
                source="official_mcp",
                external_id="acme/omni-mcp",
                listing_type="mcp_server",
                name="omni-mcp",
                github_full_name_lower="acme/omni-mcp",
                package_registry="npm",
                package_name="@acme/omni-mcp",
                tools_count=12,
                remotes_count=2,
                downloads=2200,
                is_official=True,
            )
        )
        session.add(
            SilverRegistryListing(
                source="glama",
                external_id="glama-omni-mcp",
                listing_type="mcp_server",
                name="omni-mcp",
                canonical_url="https://glama.ai/mcp/reference",
                github_full_name_lower="acme/omni-mcp",
                tools_count=12,
            )
        )
        session.add(
            SilverRegistryListing(
                source="pulsemcp",
                external_id="gap/unbackfilled-mcp",
                listing_type="mcp_server",
                name="unbackfilled-mcp",
                github_full_name_lower="gap/unbackfilled-mcp",
                registry_stars=320,
            )
        )
        session.commit()

    gold_df = build_gold_marts()
    assert gold_df.height == 2
    omni_row = gold_df.filter(pl.col("id") == 601).row(0, named=True)
    assert omni_row["stars_delta_7d"] == 150
    assert omni_row["downloads_delta_7d"] == 700
    assert omni_row["momentum_window_days"] >= 1

    # All 13 Kaggle artifact files exist and are fully documented with zero generic column descriptions
    meta = json.loads((tmp_path / "dataset-metadata.json").read_text(encoding="utf-8"))
    resource_paths = {r["path"] for r in meta["resources"]}
    assert resource_paths == set(clients_mod.KAGGLE_ARTIFACT_FILES)
    for res in meta["resources"]:
        assert (tmp_path / res["path"]).exists()
        if "schema" in res:
            for field in res["schema"]["fields"]:
                assert not field["description"].startswith("Derived Gold/Silver attribute"), (
                    f"Generic description for {field['name']} in {res['path']}"
                )

    # All 13 SQL views execute cleanly on the populated multi-day DB
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        views = [
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='view' ORDER BY name").fetchall()
        ]
        assert len(views) == 13
        for vname in views:
            conn.execute(f"SELECT * FROM {vname} LIMIT 5").fetchall()

    # Multi-day sparkline & momentum movers render cleanly in HTML dashboard
    dash_html = render_dashboard_html(gold_df, work_dir=tmp_path, db_path=db_path)
    assert "Total Stars Trajectory" in dash_html
    assert "acme/omni-mcp" in dash_html

    # Verify DataFrame column references in all 3 analytics notebooks exist in live Parquet schemas
    frames = {
        "gold_df": pl.read_parquet(tmp_path / "gold_agent_repo_mart.parquet"),
        "listings_df": pl.read_parquet(tmp_path / "gold_registry_listings_mart.parquet"),
        "readmes_df": pl.read_parquet(tmp_path / "silver_repo_readmes.parquet"),
        "topics_df": pl.read_parquet(tmp_path / "gold_topic_governance_mart.parquet"),
        "gap_df": pl.read_parquet(tmp_path / "gold_registry_gap_mart.parquet"),
    }
    kaggle_dir = Path(__file__).resolve().parent.parent / "kaggle"
    for nb_path in sorted(kaggle_dir.glob("0*.ipynb")):
        nb = nbformat.read(nb_path, as_version=4)
        src = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
        for df_name, col_name in re.findall(
            r"\b(gold_df|listings_df|readmes_df|topics_df|gap_df)\[[\"']([a-zA-Z0-9_]+)[\"']\]", src
        ):
            assert col_name in frames[df_name].columns, (
                f"{nb_path.name} references missing column {df_name}['{col_name}']"
            )

    # Static repo Kaggle manifests stay valid and aligned with 10/10 Usability metadata rules
    repo_ds_meta = json.loads((kaggle_dir / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert 6 <= len(repo_ds_meta["title"]) <= 50
    assert 20 <= len(repo_ds_meta["subtitle"]) <= 80
    assert repo_ds_meta["expectedUpdateFrequency"] == "daily"
    assert repo_ds_meta["userSpecifiedSources"]
    assert (kaggle_dir / repo_ds_meta["image"]).resolve().is_file()

    repo_kern_meta = json.loads((kaggle_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert repo_kern_meta["is_private"] is False
    assert "wyattowalsh/agent-resources-db" in repo_kern_meta["dataset_sources"]








