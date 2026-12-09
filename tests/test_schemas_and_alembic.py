"""Unit and parametrized tests for Pydantic/SQLModel field annotations, Pandera schemas, and Alembic helpers."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandera.errors as pa_errors
import polars as pl
import pytest
from sqlmodel import Session

import agent_resources.clients as clients_mod
import agent_resources.models as models_mod
from agent_resources.gold import classify_repo
from agent_resources.models import (
    BronzeFetchLog,
    BronzePipelineRun,
    BronzeSourcePayload,
    DataQualityReport,
    GoldAgentRepoMart,
    GoldDailyEcosystemSnapshot,
    GoldDailyRepoSnapshot,
    PipelineConfig,
    PublishReceipt,
    SilverRegistryListing,
    SilverRepo,
    SilverRepoReadme,
    SilverRepoTopic,
    SilverTopic,
    create_analytical_views,
    finalize_sqlite_for_export,
    init_and_upgrade_alembic,
    is_cache_fresh,
    upsert_bronze,
)
from agent_resources.plugins import MetricSpec, SourceSpec, TaxonomyRule
from agent_resources.schemas import validate_gold_mart, validate_registry_listings_mart, validate_topic_mart

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("topics", "desc", "listing_types", "expected_primary"),
    [
        ('["mcp-server"]', "Postgres MCP server", ["mcp_server"], "mcp-server"),
        ('["agent-skill"]', "Reusable SKILL.md pack", ["skill"], "agent-skills"),
        ('["agent-plugin"]', "Installable plugin", ["plugin"], "agent-plugin"),
        ('["agent-harness"]', "Harness loop", [], "agent-harness"),
        ('["coding-agent"]', "IDE copilot", [], "coding-agent"),
        ('["browser-use"]', "Browser automation", [], "computer-browser-use"),
        ('["agent-memory"]', "Long-term memory store", [], "memory-context"),
        ('["a2a-protocol"]', "Agent2Agent messaging", [], "protocol-a2a"),
        ('["multi-agent"]', "Agent orchestration framework", [], "agent-framework"),
        ('["misc"]', "Generic tool", [], "general-ai-agent"),
    ],
)
def test_classify_repo_taxonomy_variants(
    topics: str, desc: str, listing_types: list[str], expected_primary: str
) -> None:
    primary, cats = classify_repo(topics, desc, listing_types)
    assert primary == expected_primary
    assert expected_primary in cats


@pytest.mark.parametrize(
    "model_cls",
    [
        PipelineConfig,
        DataQualityReport,
        PublishReceipt,
        SourceSpec,
        MetricSpec,
        TaxonomyRule,
        BronzeSourcePayload,
        BronzeFetchLog,
        BronzePipelineRun,
        SilverTopic,
        SilverRepo,
        SilverRepoReadme,
        SilverRepoTopic,
        SilverRegistryListing,
        GoldAgentRepoMart,
        GoldDailyRepoSnapshot,
        GoldDailyEcosystemSnapshot,
    ],
)
def test_every_model_field_has_description(model_cls: type) -> None:
    missing = [
        name
        for name, field_info in model_cls.model_fields.items()
        if not (field_info.description and field_info.description.strip())
    ]
    assert missing == [], f"{model_cls.__name__} missing field descriptions: {missing}"


def test_pipeline_config_validation() -> None:
    cfg = PipelineConfig()
    assert cfg.github_pages_per_seed >= 1
    assert cfg.backfill_top_n >= 0
    with pytest.raises(ValueError):
        PipelineConfig(github_pages_per_seed=0)


def test_pandera_gold_and_topic_schemas() -> None:
    good_gold = pl.DataFrame(
        [
            {
                "id": 101,
                "full_name": "anthropics/skills",
                "full_name_lower": "anthropics/skills",
                "stars": 1200,
                "forks": 150,
                "is_archived": False,
                "is_fork": False,
                "primary_category": "agent-skills",
                "stars_per_day": 12.5,
                "fork_ratio": 0.125,
                "is_active_90d": True,
                "has_license": True,
                "has_readme": True,
                "readme_chars": 4200,
                "registry_source_count": 12,
                "has_official_listing": True,
                "total_downloads": 5000,
                "ecosystem_score": 0.85,
                "momentum_window_days": 0,
                "is_new_7d": False,
            }
        ]
    )
    assert validate_gold_mart(good_gold).height == 1

    bad_gold = good_gold.with_columns(pl.lit(True).alias("is_archived"))
    with pytest.raises(pa_errors.SchemaError):
        validate_gold_mart(bad_gold)

    good_topic = pl.DataFrame(
        [
            {
                "name": "mcp-server",
                "cooccurrence_count": 42,
                "seed_breadth": 4,
                "signal_score": 0.77,
                "status": "keep",
            }
        ]
    )
    assert validate_topic_mart(good_topic).height == 1

    good_listing = pl.DataFrame(
        [
            {
                "source": "official_mcp",
                "external_id": "srv_1",
                "listing_type": "mcp_server",
                "name": "filesystem",
                "downloads": 100,
                "tools_count": 5,
                "remotes_count": 1,
                "is_official": True,
                "is_deprecated": False,
            }
        ]
    )
    assert validate_registry_listings_mart(good_listing).height == 1
    with pytest.raises(pa_errors.SchemaError):
        validate_registry_listings_mart(good_listing.with_columns(pl.lit(-1).alias("downloads")))


def test_alembic_bronze_cache_and_sqlite_finalize(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "medallion.db"
    alembic_dir = tmp_path / "alembic"
    monkeypatch.setattr(clients_mod, "DB_PATH", db_path)
    monkeypatch.setattr(clients_mod, "ALEMBIC_DIR", alembic_dir)
    monkeypatch.setattr(models_mod, "DB_PATH", db_path)
    monkeypatch.setattr(models_mod, "ALEMBIC_DIR", alembic_dir)

    test_engine = models_mod.create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    monkeypatch.setattr(models_mod, "engine", test_engine)

    init_and_upgrade_alembic()
    assert db_path.exists()

    with Session(test_engine) as sess:
        assert is_cache_fresh(sess, "missing:key", ttl_hours=24.0) is False
        upsert_bronze(sess, "glama", "item_1", "/v1/servers", {"name": "a"})
        sess.commit()
        upsert_bronze(sess, "glama", "item_1", "/v1/servers", {"name": "a"})
        upsert_bronze(sess, "glama", "item_1", "/v1/servers", {"name": "b"})
        sess.merge(BronzeFetchLog(cache_key="k1", source="glama", endpoint="/v1", item_count=1))
        sess.commit()
        assert is_cache_fresh(sess, "k1", ttl_hours=24.0) is True
        row = sess.get(BronzeSourcePayload, ("glama", "item_1"))
        assert row is not None and json.loads(row.raw_json)["name"] == "b"

    create_analytical_views()
    finalize_sqlite_for_export()
    conn = sqlite3.connect(db_path)
    mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    conn.close()
    assert mode.lower() == "delete"
