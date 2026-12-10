"""Fully annotated Medallion SQLModel + Pydantic v2 data models, Alembic migrations, and SQL views."""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timedelta
from urllib.parse import urlparse

from alembic.config import Config as AlembicConfig
from pydantic import BaseModel, ConfigDict
from pydantic import Field as PydanticField
from sqlalchemy import Index, event, inspect, text
from sqlmodel import Field, Session, SQLModel, create_engine, select

from alembic import command

from .clients import (
    ALEMBIC_DIR,
    DB_PATH,
    KAGGLE_DATASET_SLUG,
    ensure_utc,
    ensure_work_dirs,
    logger,
    payload_sha256,
    seed_kaggle_input_db,
    utcnow,
)

SQLModel.metadata.naming_convention = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

DB_URL = f"sqlite:///{DB_PATH}"
engine = create_engine(DB_URL, echo=False)


@event.listens_for(engine, "connect")
def _set_sqlite_pragmas(dbapi_conn, _conn_record):
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA busy_timeout=30000;")
    cur.execute("PRAGMA journal_mode=WAL;")
    cur.execute("PRAGMA synchronous=NORMAL;")
    cur.execute("PRAGMA foreign_keys=ON;")
    cur.close()


# ==============================================================================
# PYDANTIC V2 CONFIG & TELEMETRY MODELS
# ==============================================================================
class PipelineConfig(BaseModel):
    """Typed, validated configuration for the end-to-end Medallion pipeline."""

    model_config = ConfigDict(extra="forbid")

    skip_github: bool = PydanticField(default=False, description="Skip GitHub topic discovery, pruning, and top-repo harvest")
    skip_registries: bool = PydanticField(default=False, description="Skip all 8 external MCP/skills/plugin directories")
    force_refetch: bool = PydanticField(default=False, description="Bypass TTL cache and reset pagination cursors")
    github_pages_per_seed: int = PydanticField(default=2, ge=1, le=10, description="Pages (100 items/page) per GitHub seed query/topic")
    top_topic_candidates: int = PydanticField(default=80, ge=1, le=500, description="Max candidate topics profiled for exact global repo_count")
    harvest_top_k_topics: int = PydanticField(default=25, ge=1, le=200, description="Top approved topics used to harvest starred GitHub repos")
    min_repo_stars: int = PydanticField(default=25, ge=0, description="Minimum GitHub star floor for topic-harvested repositories")
    github_topic_ttl_hours: float = PydanticField(default=168.0, ge=0.0, description="Cache TTL in hours for GitHub topic discovery sweeps")
    registry_ttl_hours: float = PydanticField(default=24.0, ge=0.0, description="Cache TTL in hours for external MCP/skills directories")
    backfill_ttl_hours: float = PydanticField(default=720.0, ge=0.0, description="Cache TTL in hours for 404 skips and cached READMEs")
    official_mcp_max_pages: int | None = PydanticField(default=50, description="Max cursor pages (100/page) for Official MCP Registry; None=all")
    glama_max_pages: int | None = PydanticField(default=50, description="Max cursor pages (100/page) for Glama.ai; None=all")
    pulsemcp_max_pages: int | None = PydanticField(default=None, description="Max PulseMCP batches (100 rows/batch) ingested from daily CC BY 4.0 BIFF-AI/mcptoplist Parquet; None=all")
    mcpso_max_urls: int = PydanticField(default=2000, ge=0, description="Maximum mcp.so sitemap server URLs to ingest")
    backfill_top_n: int = PydanticField(default=250, ge=0, description="Max registry-only GitHub gap repos to backfill via Core API")
    refresh_stale_top_n: int = PydanticField(default=100, ge=0, description="Max existing top-starred repos older than stale_repo_ttl_hours to refresh via Core API")
    stale_repo_ttl_hours: float = PydanticField(default=168.0, ge=0.0, description="Age threshold in hours before refreshing existing top-starred repository metadata")
    readme_top_n: int = PydanticField(default=150, ge=0, description="Max top Gold repositories to fetch and cache README markdown")
    only_sources: list[str] | None = PydanticField(default=None, description="Optional allowlist of registered source plugin names to execute (None runs all)")
    publish_kaggle_dataset: bool = PydanticField(default=False, description="Upload staged SQLite/Parquet/CSV artifacts as a new Kaggle Dataset version via kagglehub")
    publish_only_if_dq_passed: bool = PydanticField(default=True, description="Block Kaggle Dataset upload if any hard Data Quality or Pandera gate fails")
    kaggle_dataset_slug: str = PydanticField(default=KAGGLE_DATASET_SLUG, description="Target Kaggle Dataset slug (<owner>/<dataset>) when publish_kaggle_dataset is enabled")


class DataQualityReport(BaseModel):
    """Structured Data Quality Gate verification report exported to gold_manifest.json."""

    passed: bool = PydanticField(description="True only if all hard integrity, deduplication, and attribution gates pass")
    checked_at: str = PydanticField(description="UTC ISO-8601 timestamp when DQ gates executed")
    gold_repo_count: int = PydanticField(ge=0, description="Total active non-fork repositories in GoldAgentRepoMart")
    duplicate_full_name_lower: int = PydanticField(ge=0, description="Count of duplicate canonical owner/repo keys (must be 0)")
    archived_or_fork_leaks: int = PydanticField(ge=0, description="Count of archived/forked repos leaked into Gold (must be 0)")
    glama_missing_attribution_url: int = PydanticField(ge=0, description="Glama-matched rows missing glama_url attribution (must be 0)")
    sqlite_fk_violations: int = PydanticField(ge=0, description="SQLite PRAGMA foreign_key_check violation count (must be 0)")
    pandera_gold_valid: bool = PydanticField(description="True if GoldAgentRepoMartSchema Pandera Polars validation passed")
    pandera_error: str = PydanticField(default="", description="Detailed Pandera schema error message when pandera_gold_valid is False")
    source_coverage: dict[str, int] = PydanticField(description="Count of Gold repositories matched per external directory source")
    source_coverage_deltas: dict[str, dict[str, float | int | None]] = PydanticField(
        default_factory=dict,
        description="Per-source coverage deltas compared against the most recent prior UTC ecosystem snapshot",
    )
    source_regression_warnings: list[str] = PydanticField(
        default_factory=list,
        description="Non-blocking warnings for sources whose coverage dropped >=50% from a prior snapshot with >=10 repos",
    )


class PublishReceipt(BaseModel):
    """Structured receipt persisted to publish_receipt.json after Kaggle Dataset publish step."""

    published: bool = PydanticField(description="True only when kagglehub.dataset_upload succeeded")
    dataset_slug: str = PydanticField(description="Target Kaggle Dataset slug (<owner>/<dataset>)")
    reason: str = PydanticField(default="", description="Skip or failure reason when published is False")
    version_notes: str = PydanticField(default="", description="Version notes submitted with the Kaggle Dataset upload")
    files_uploaded: list[str] = PydanticField(default_factory=list, description="Sorted list of artifact filenames staged and uploaded")
    dataset_url: str = PydanticField(default="", description="Public Kaggle Dataset URL")
    metadata_synced: bool = PydanticField(default=False, description="True when KaggleApi.dataset_metadata_update synced dataset-metadata.json & cover image")
    published_at: str = PydanticField(default_factory=lambda: utcnow().isoformat(), description="UTC ISO-8601 timestamp when receipt was recorded")


# ==============================================================================
# BRONZE LAYER — Immutable raw payloads (SHA-256) + resumable fetch & run logs
# ==============================================================================
class BronzeSourcePayload(SQLModel, table=True):
    """Raw, unmodified API/directory payload stored with SHA-256 content hash for change detection."""

    __tablename__ = "bronze_source_payload"
    source: str = Field(primary_key=True, description="Upstream directory identifier (e.g., glama, pulsemcp, skills_sh)")
    external_id: str = Field(primary_key=True, description="Upstream-native record identifier or slug")
    endpoint: str = Field(default="", description="Source API path or GitHub catalog path that produced this record")
    payload_hash: str = Field(default="", index=True, description="SHA-256 hex digest of canonical JSON payload for idempotent change detection")
    raw_json: str = Field(default="{}", description="Complete raw JSON payload preserved losslessly for replayability")
    fetched_at: datetime = Field(default_factory=utcnow, description="UTC timestamp when this payload version was last ingested")


class BronzeFetchLog(SQLModel, table=True):
    """Resumable cursor, TTL cache, ETag, and HTTP 404 skip ledger across all upstream endpoints."""

    __tablename__ = "bronze_fetch_log"
    cache_key: str = Field(primary_key=True, description="Deterministic cache key (e.g., gh:topics:mcp:p1 or glama:v1/servers:cursor)")
    source: str = Field(default="", index=True, description="Upstream source system name")
    endpoint: str = Field(default="", description="API endpoint path queried")
    http_status: int = Field(default=200, description="HTTP status code returned (404/410/451 cached to avoid redundant retries)")
    item_count: int = Field(default=0, description="Number of items returned on the most recent fetch")
    incomplete_results: bool = Field(default=False, description="True if pagination has more pages or GitHub flagged incomplete_results")
    next_cursor: str = Field(default="", description="Opaque pagination cursor or numeric offset for resumable crawls")
    etag: str = Field(default="", description="Optional HTTP ETag header for conditional requests")
    fetched_at: datetime = Field(default_factory=utcnow, description="UTC timestamp of the last fetch used for TTL freshness checks")


class BronzePipelineRun(SQLModel, table=True):
    """Execution telemetry and health history for unattended scheduled Kaggle runs."""

    __tablename__ = "bronze_pipeline_run"
    run_id: str = Field(primary_key=True, description="Unique pipeline execution identifier (UTC timestamp + random hex suffix)")
    runtime: str = Field(default="", description="Execution environment (kaggle, colab, or local)")
    started_at: datetime = Field(default_factory=utcnow, description="UTC timestamp when the pipeline run started")
    finished_at: datetime | None = Field(default=None, description="UTC timestamp when the pipeline run completed")
    duration_s: float = Field(default=0.0, description="Total end-to-end wall-clock runtime in seconds")
    status: str = Field(default="running", description="Outcome state: running, success, partial, or failed")
    repos_total: int = Field(default=0, description="Total active repositories materialized in GoldAgentRepoMart")
    listings_total: int = Field(default=0, description="Total normalized listings across all 8 external directories")
    topics_approved: int = Field(default=0, description="Total GitHub topics with status='keep' after 4-stage pruning")
    readmes_cached: int = Field(default=0, description="Total repository READMEs cached in SilverRepoReadme")
    dq_passed: bool = Field(default=False, description="True if all Data Quality Gates and Pandera schemas passed")
    notes_json: str = Field(default="{}", description="JSON summary of per-source coverage counts and any isolated stage errors")


# ==============================================================================
# SILVER LAYER — Cleaned, deduplicated, 3NF normalized entities
# ==============================================================================
class SilverTopic(SQLModel, table=True):
    """Canonical GitHub topic with 4-stage pruning governance and statistical specificity metrics."""

    __tablename__ = "silver_topic"
    name: str = Field(primary_key=True, description="Canonical lowercase GitHub topic slug")
    display_name: str = Field(default="", description="Human-readable GitHub Explore topic display title")
    featured: bool = Field(default=False, description="True if marked featured in GitHub Topics index")
    curated: bool = Field(default=False, description="True if curated in github/explore")
    search_score: float = Field(default=0.0, description="Highest GitHub /search/topics relevance score observed")
    description: str = Field(default="", description="Short topic description from GitHub Topics index")
    matched_query: str = Field(default="", description="Seed search query that achieved the highest relevance score")
    cooccurrence_count: int = Field(default=0, description="Count of distinct seed-harvested agent repos tagged with this topic")
    seed_breadth: int = Field(default=0, description="Count of distinct seed hubs where this topic co-occurred")
    median_stars: float = Field(default=0.0, description="Median GitHub star count of co-occurring seed repositories")
    total_log_stars: float = Field(default=0.0, description="Sum of log1p(stars) across co-occurring seed repositories")
    recent_repo_share: float = Field(default=0.0, description="Fraction of co-occurring repos pushed within the last 180 days")
    repo_count: int | None = Field(default=None, description="Global active non-fork GitHub repository count for this topic")
    smoothed_precision: float | None = Field(default=None, description="Bayesian-smoothed agent concentration: cooccurrence / (repo_count + 50)")
    log_lift: float | None = Field(default=None, description="Log-lift concentration proxy: log((cooccurrence + 1) / (repo_count + 50))")
    sample_agent_precision: float | None = Field(default=None, description="Stage-4 top-10 repo audit share matching core agent lexicon/allowlist")
    lexicon_match: bool = Field(default=False, description="True if topic slug or description matches core AI-agent regex roots")
    signal_score: float = Field(default=0.0, description="Normalized 4-factor co-occurrence signal score in [0, 1]")
    status: str = Field(default="candidate", index=True, description="Pruning governance state: candidate, keep, review, or pruned")
    prune_reason: str = Field(default="", description="Auditable machine-readable reason when status is pruned or review")
    updated_at: datetime = Field(default_factory=utcnow, description="UTC timestamp of last metric or status update")


class SilverRepo(SQLModel, table=True):
    """Canonical GitHub repository metadata shared across topic harvests and registry backfills."""

    __tablename__ = "silver_repo"
    id: int = Field(primary_key=True, description="Immutable GitHub numeric repository ID")
    full_name: str = Field(index=True, description="Case-preserved GitHub owner/repo identifier")
    full_name_lower: str = Field(index=True, unique=True, description="Canonical lowercase owner/repo join key across all registries")
    description: str = Field(default="", description="Whitespace-normalized GitHub repository description (max 1,000 chars)")
    stars: int = Field(default=0, index=True, description="GitHub stargazers count")
    forks: int = Field(default=0, description="GitHub forks count")
    open_issues: int = Field(default=0, description="GitHub open issues and pull requests count")
    language: str = Field(default="", description="Primary programming language detected by GitHub Linguist")
    license_spdx: str = Field(default="", description="SPDX license identifier (e.g., MIT, Apache-2.0)")
    homepage: str = Field(default="", description="Project homepage or documentation URL")
    url: str = Field(default="", description="Canonical GitHub HTML repository URL")
    is_archived: bool = Field(default=False, description="True if repository is archived on GitHub")
    is_fork: bool = Field(default=False, description="True if repository is a GitHub fork")
    created_at: str = Field(default="", description="ISO-8601 UTC repository creation timestamp")
    pushed_at: str = Field(default="", description="ISO-8601 UTC timestamp of most recent Git push")
    topics_json: str = Field(default="[]", description="JSON array of lowercase GitHub topic tags on the repository")
    discovery_source: str = Field(default="github_topic", index=True, description="Provenance: github_topic or registry_backfill")
    updated_at: datetime = Field(default_factory=utcnow, description="UTC timestamp of last metadata refresh")


class SilverRepoReadme(SQLModel, table=True):
    """Vertically partitioned repository README markdown cache (capped at 150 KB per repo)."""

    __tablename__ = "silver_repo_readme"
    repo_id: int = Field(primary_key=True, foreign_key="silver_repo.id", description="Foreign key to silver_repo.id")
    readme_sha: str = Field(default="", description="16-char SHA-256 prefix of the stored README text for change tracking")
    readme_chars: int = Field(default=0, description="True untruncated character length of the upstream README")
    readme_text: str = Field(default="", description="Raw UTF-8 README markdown (truncated cleanly at 150,000 chars if larger)")
    fetched_at: datetime = Field(default_factory=utcnow, description="UTC timestamp when README markdown was fetched")


class SilverRepoTopic(SQLModel, table=True):
    """Many-to-many join table linking SilverRepo to SilverTopic with discovery provenance."""

    __tablename__ = "silver_repo_topic"
    repo_id: int = Field(primary_key=True, foreign_key="silver_repo.id", description="Foreign key to silver_repo.id")
    topic_name: str = Field(primary_key=True, foreign_key="silver_topic.name", description="Foreign key to silver_topic.name")
    source: str = Field(primary_key=True, description="Discovery edge provenance (seed:<topic>, harvest:<topic>, or registry_backfill)")


class SilverRegistryListing(SQLModel, table=True):
    """Unified normalized listing table across all 8 external MCP, skill, and plugin directories."""

    __tablename__ = "silver_registry_listing"
    __table_args__ = (Index("ix_reg_src_repo", "source", "github_full_name_lower"),)

    source: str = Field(primary_key=True, description="Directory source slug (official_mcp, glama, pulsemcp, mcpso, anthropic_official, openai_official, skills_sh, agentic_awesome_skills)")
    external_id: str = Field(primary_key=True, description="Source-unique listing identifier")
    listing_type: str = Field(default="mcp_server", index=True, description="Normalized entity type: mcp_server, skill, plugin, or connector")
    name: str = Field(default="", index=True, description="Listing slug or package name")
    title: str = Field(default="", description="Human-readable listing title")
    version: str = Field(default="", description="Published semantic version if provided by registry")
    description: str = Field(default="", description="Listing summary description (max 1,000 chars)")
    canonical_url: str = Field(default="", description="Canonical directory page URL (preserves glama_url for Glama API attribution)")
    repo_url: str = Field(default="", description="Raw source code repository URL reported by the directory")
    github_full_name_lower: str = Field(default="", index=True, description="Normalized lowercase GitHub owner/repo join key (empty if non-GitHub)")
    repo_subpath: str = Field(default="", description="Monorepo subdirectory path (e.g., src/filesystem or plugins/figma)")
    package_registry: str = Field(default="", description="Distribution registry name (e.g., npm, pypi, oci)")
    package_name: str = Field(default="", description="Installable package identifier")
    downloads: int = Field(default=0, description="Reported package download count or skill install count")
    registry_stars: int = Field(default=0, description="GitHub stars reported by the external directory")
    tools_count: int = Field(default=0, description="Number of MCP tools introspected/exposed by this server")
    remotes_count: int = Field(default=0, description="Number of hosted remote MCP endpoints declared")
    is_official: bool = Field(default=False, index=True, description="True if first-party official or vendor-curated listing")
    is_deprecated: bool = Field(default=False, description="True if upstream catalog is marked deprecated (e.g., openai/skills)")
    attributes_json: str = Field(default="[]", description="JSON array of normalized directory tags, categories, or manifest paths")
    updated_at: datetime = Field(default_factory=utcnow, description="UTC timestamp of last ingestion")


# ==============================================================================
# GOLD LAYER — Denormalized analytics mart persisted in SQLite + Parquet
# ==============================================================================
class GoldAgentRepoMart(SQLModel, table=True):
    """Analysis-ready denormalized mart: 1 row per active non-fork AI-agent GitHub repository."""

    __tablename__ = "gold_agent_repo_mart"
    __table_args__ = (Index("ix_gold_cat_score", "primary_category", "ecosystem_score"),)

    repo_id: int = Field(primary_key=True, foreign_key="silver_repo.id", description="Foreign key to silver_repo.id")
    full_name: str = Field(index=True, description="Case-preserved GitHub owner/repo")
    primary_category: str = Field(default="general-ai-agent", index=True, description="Primary auto-classified agentic taxonomy bucket")
    categories_json: str = Field(default="[]", description="JSON array of all matched multi-label taxonomy buckets")
    stars: int = Field(default=0, index=True, description="GitHub stargazers count")
    stars_per_day: float = Field(default=0.0, description="Bayesian-damped star velocity: stars / (age_days + 30)")
    fork_ratio: float = Field(default=0.0, description="Developer adoption ratio: min(forks / max(stars, 1), 1.0)")
    age_days: float = Field(default=-1.0, description="Repository age in days since created_at (-1 if unknown)")
    days_since_push: float = Field(default=-1.0, description="Days elapsed since last Git push (-1 if unknown)")
    is_active_90d: bool = Field(default=False, index=True, description="True if repository received a push within the last 90 days")
    language: str = Field(default="", description="Primary programming language")
    license_spdx: str = Field(default="", description="SPDX license identifier")
    has_license: bool = Field(default=False, description="True if repository has a valid non-NOASSERTION SPDX license")
    has_readme: bool = Field(default=False, description="True if README markdown is cached in SilverRepoReadme")
    readme_chars: int = Field(default=0, description="Untruncated character length of the repository README")
    registry_source_count: int = Field(default=0, index=True, description="Distinct external directories listing this repository (0-8)")
    has_official_listing: bool = Field(default=False, index=True, description="True if listed in any official/curated directory")
    total_listings: int = Field(default=0, description="Total listings across directories (may exceed source count for monorepos)")
    total_downloads: int = Field(default=0, description="Aggregated package downloads / skill installs across all directories")
    total_tools: int = Field(default=0, description="Aggregated MCP tools exposed across directory listings")
    total_remotes: int = Field(default=0, description="Aggregated remote MCP endpoints declared across directory listings")
    sources_json: str = Field(default="[]", description="JSON array of external directory slugs where this repository appears")
    glama_urls_json: str = Field(default="[]", description="JSON array of canonical Glama listing URLs for API license attribution")
    ecosystem_score: float = Field(default=0.0, index=True, description="Composite ranking score in [0, 1] computed from registered Gold metrics")
    momentum_window_days: int = Field(default=0, description="Observed trailing snapshot window in days (0 on Day 1, up to 7)")
    stars_delta_7d: int | None = Field(default=None, description="Trailing up-to-7d GitHub star delta (None on Day 1 when no prior snapshot exists)")
    downloads_delta_7d: int | None = Field(default=None, description="Trailing up-to-7d registry download delta (None on Day 1)")
    rank_delta_7d: int | None = Field(default=None, description="Trailing up-to-7d overall rank improvement (positive = moved up; None on Day 1)")
    is_new_7d: bool = Field(default=False, description="True if repository first appeared in daily snapshots within the trailing 7 days")
    custom_metrics_json: str = Field(default="{}", description="JSON object storing extra custom plugin metric output_column values")
    discovery_source: str = Field(default="", description="Origin: github_topic or registry_backfill")
    built_at: datetime = Field(default_factory=utcnow, description="UTC timestamp when this Gold mart snapshot was materialized")


class GoldDailyRepoSnapshot(SQLModel, table=True):
    """Narrow daily time-series snapshot (1 row per active repo per UTC day; idempotent on same-day re-runs)."""

    __tablename__ = "gold_daily_repo_snapshot"
    __table_args__ = (Index("ix_snap_repo_date", "repo_id", "snapshot_date"),)

    snapshot_date: str = Field(primary_key=True, description="UTC snapshot date in YYYY-MM-DD format")
    repo_id: int = Field(primary_key=True, foreign_key="silver_repo.id", description="Foreign key to silver_repo.id")
    full_name: str = Field(index=True, description="Case-preserved GitHub owner/repo on snapshot_date")
    primary_category: str = Field(default="general-ai-agent", description="Primary taxonomy category on snapshot_date")
    stars: int = Field(default=0, description="GitHub stargazers count on snapshot_date")
    forks: int = Field(default=0, description="GitHub forks count on snapshot_date")
    open_issues: int = Field(default=0, description="GitHub open issues count on snapshot_date")
    stars_per_day: float = Field(default=0.0, description="Bayesian-damped star velocity on snapshot_date")
    is_active_90d: bool = Field(default=False, description="True if pushed within 90 days of snapshot_date")
    registry_source_count: int = Field(default=0, description="Distinct external registries listing the repo on snapshot_date")
    total_downloads: int = Field(default=0, description="Aggregated registry downloads/installs on snapshot_date")
    ecosystem_score: float = Field(default=0.0, description="Composite ecosystem score in [0, 1] on snapshot_date")
    rank_overall: int = Field(default=1, description="1-based overall ecosystem_score rank on snapshot_date")


class GoldDailyEcosystemSnapshot(SQLModel, table=True):
    """Daily macro-level ecosystem rollup (1 row per UTC day) tracking overall catalog growth."""

    __tablename__ = "gold_daily_ecosystem_snapshot"

    snapshot_date: str = Field(primary_key=True, description="UTC snapshot date in YYYY-MM-DD format")
    repos_total: int = Field(default=0, description="Total active non-fork repos in GoldAgentRepoMart")
    active_90d_repos: int = Field(default=0, description="Repos pushed within the past 90 days")
    official_repos: int = Field(default=0, description="Repos listed in at least one official catalog")
    readmes_cached: int = Field(default=0, description="Repos with cached README markdown")
    listings_total: int = Field(default=0, description="Total normalized listings across external directories")
    gap_repos: int = Field(default=0, description="Registry-only GitHub repos pending Core API backfill")
    total_stars: int = Field(default=0, description="Sum of GitHub stars across all Gold repos")
    total_downloads: int = Field(default=0, description="Sum of registry downloads/installs across all Gold repos")
    median_stars: float = Field(default=0.0, description="Median GitHub stars across all Gold repos")
    category_counts_json: str = Field(default="{}", description="JSON map of primary_category to repo count")
    source_coverage_json: str = Field(default="{}", description="JSON map of source slug to matched Gold repo count")
    built_at: datetime = Field(default_factory=utcnow, description="UTC timestamp when this daily snapshot was recorded")


def init_and_upgrade_alembic(dataset_slug: str = KAGGLE_DATASET_SLUG) -> AlembicConfig:
    ensure_work_dirs()
    seed_kaggle_input_db(dataset_slug=dataset_slug)
    db_url = f"sqlite:///{DB_PATH}"
    versions_dir = ALEMBIC_DIR / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)
    ini_path = ALEMBIC_DIR / "alembic.ini"
    ini_path.write_text(f"[alembic]\nscript_location = {ALEMBIC_DIR}\nsqlalchemy.url = {db_url}\n", encoding="utf-8")

    (ALEMBIC_DIR / "script.py.mako").write_text(
        '"""${message}\n\nRevision ID: ${up_revision}\nRevises: ${down_revision | comma,n}\n"""\n'
        "from alembic import op\nimport sqlalchemy as sa\nimport sqlmodel\n\n"
        "revision = ${repr(up_revision)}\n"
        "down_revision = ${repr(down_revision)}\n"
        "branch_labels = ${repr(branch_labels)}\n"
        "depends_on = ${repr(depends_on)}\n\n"
        "def upgrade() -> None:\n    ${upgrades if upgrades else 'pass'}\n\n"
        "def downgrade() -> None:\n    ${downgrades if downgrades else 'pass'}\n",
        encoding="utf-8",
    )
    (ALEMBIC_DIR / "env.py").write_text(
        "from alembic import context\n"
        "from sqlalchemy import engine_from_config, pool\n"
        "from sqlmodel import SQLModel\n\n"
        "config = context.config\n"
        "target_metadata = SQLModel.metadata\n\n"
        "def run_migrations_online() -> None:\n"
        "    connectable = engine_from_config(config.get_section(config.config_ini_section, {}), prefix='sqlalchemy.', poolclass=pool.NullPool)\n"
        "    with connectable.connect() as connection:\n"
        "        context.configure(connection=connection, target_metadata=target_metadata, render_as_batch=True)\n"
        "        with context.begin_transaction():\n"
        "            context.run_migrations()\n\n"
        "run_migrations_online()\n",
        encoding="utf-8",
    )

    cfg = AlembicConfig(str(ini_path))
    cfg.set_main_option("script_location", str(ALEMBIC_DIR))
    cfg.set_main_option("sqlalchemy.url", db_url)

    _ensure_missing_columns()
    SQLModel.metadata.create_all(engine)
    baseline_rev = "0001_medallion"
    if not list(versions_dir.glob(f"{baseline_rev}_*.py")):
        if inspect(engine).has_table("alembic_version"):
            with engine.begin() as conn:
                conn.execute(text("DELETE FROM alembic_version;"))
        command.revision(cfg, rev_id=baseline_rev, message="sync_medallion_bronze_silver_gold", autogenerate=True)
    command.upgrade(cfg, "head")
    create_analytical_views()
    logger.success(f"Alembic upgraded to head ({baseline_rev}) on {DB_PATH.name} -> {sorted(inspect(engine).get_table_names())}")
    return cfg


def _ensure_missing_columns() -> int:
    """Safely reconcile newly added SQLModel columns onto warm SQLite databases via ALTER TABLE ADD COLUMN."""
    added = 0
    insp = inspect(engine)
    dialect = engine.dialect
    with engine.begin() as conn:
        for table_name, table in SQLModel.metadata.tables.items():
            if not insp.has_table(table_name):
                continue
            existing_cols = {c["name"] for c in insp.get_columns(table_name)}
            for col in table.columns:
                if col.name in existing_cols:
                    continue
                col_type = col.type.compile(dialect=dialect)
                if col.nullable:
                    default_sql = "NULL"
                elif "CHAR" in col_type.upper() or "TEXT" in col_type.upper():
                    default_sql = "''"
                else:
                    default_sql = "0"
                conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col.name} {col_type} DEFAULT {default_sql};"))
                logger.info(f"Reconciled schema evolution: ALTER TABLE {table_name} ADD COLUMN {col.name} {col_type}")
                added += 1
    return added


def create_analytical_views() -> None:
    """Refresh 13 ready-to-query SQL views (DROP+CREATE prevents stale schemas; indexes live in SQLModel __table_args__)."""
    views = {
        "v_top_agent_repos": """
            SELECT full_name, primary_category, stars, stars_per_day, stars_delta_7d, rank_delta_7d,
                   is_new_7d, fork_ratio, days_since_push, is_active_90d, language, license_spdx,
                   registry_source_count, has_official_listing, total_downloads, has_readme,
                   ecosystem_score, discovery_source
            FROM gold_agent_repo_mart
            ORDER BY ecosystem_score DESC, stars DESC""",
        "v_trending_repos": """
            SELECT full_name, primary_category, stars, stars_per_day, stars_delta_7d, rank_delta_7d,
                   is_new_7d, fork_ratio, age_days, days_since_push, language, registry_source_count,
                   has_official_listing, ecosystem_score
            FROM gold_agent_repo_mart
            WHERE is_active_90d = 1 AND stars >= 50
            ORDER BY stars_per_day DESC, stars DESC""",
        "v_category_summary": """
            SELECT primary_category,
                   COUNT(*) AS repo_count,
                   SUM(CASE WHEN has_official_listing THEN 1 ELSE 0 END) AS official_repos,
                   SUM(CASE WHEN is_active_90d THEN 1 ELSE 0 END) AS active_90d_repos,
                   ROUND(AVG(stars), 1) AS avg_stars,
                   MAX(stars) AS max_stars,
                   SUM(total_downloads) AS total_downloads
            FROM gold_agent_repo_mart
            GROUP BY primary_category
            ORDER BY repo_count DESC""",
        "v_source_coverage": """
            SELECT source, listing_type,
                   COUNT(*) AS listings,
                   COUNT(DISTINCT CASE WHEN github_full_name_lower != '' THEN github_full_name_lower END) AS unique_github_repos,
                   SUM(CASE WHEN is_official THEN 1 ELSE 0 END) AS official_listings,
                   SUM(downloads) AS total_downloads
            FROM silver_registry_listing
            GROUP BY source, listing_type
            ORDER BY listings DESC""",
        "v_glama_attribution": """
            SELECT g.full_name, g.stars, g.primary_category, g.glama_urls_json
            FROM gold_agent_repo_mart g
            WHERE g.glama_urls_json != '[]'
            ORDER BY g.stars DESC""",
        "v_repos_with_readmes": """
            SELECT g.repo_id, g.full_name, g.primary_category, g.stars, g.ecosystem_score,
                   r.readme_chars, r.readme_text
            FROM gold_agent_repo_mart g
            INNER JOIN silver_repo_readme r ON g.repo_id = r.repo_id
            ORDER BY g.ecosystem_score DESC""",
        "v_pipeline_health": """
            SELECT run_id, runtime, status, duration_s, repos_total, listings_total,
                   topics_approved, readmes_cached, dq_passed, finished_at
            FROM bronze_pipeline_run
            ORDER BY started_at DESC
            LIMIT 30""",
        "v_daily_ecosystem_trend": """
            SELECT snapshot_date, repos_total, active_90d_repos, official_repos, readmes_cached,
                   listings_total, gap_repos, total_stars, total_downloads, median_stars, built_at
            FROM gold_daily_ecosystem_snapshot
            ORDER BY snapshot_date DESC""",
        "v_repo_momentum": """
            WITH latest_snap AS (
                SELECT MAX(snapshot_date) AS max_date FROM gold_daily_repo_snapshot
            ), bounds AS (
                SELECT s.repo_id,
                       MAX(s.snapshot_date) AS latest_date,
                       MIN(s.snapshot_date) AS baseline_date,
                       COUNT(*) AS days_observed
                FROM gold_daily_repo_snapshot s
                INNER JOIN gold_agent_repo_mart g ON g.repo_id = s.repo_id
                WHERE s.snapshot_date >= date((SELECT max_date FROM latest_snap), '-7 days')
                GROUP BY s.repo_id
                HAVING MAX(s.snapshot_date) = (SELECT max_date FROM latest_snap)
            )
            SELECT cur.full_name, cur.primary_category,
                   b.baseline_date, b.latest_date, b.days_observed,
                   cur.stars,
                   (cur.stars - base.stars) AS stars_delta,
                   cur.total_downloads,
                   (cur.total_downloads - base.total_downloads) AS downloads_delta,
                   cur.rank_overall,
                   (base.rank_overall - cur.rank_overall) AS rank_delta,
                   ROUND(cur.ecosystem_score - base.ecosystem_score, 4) AS score_delta
            FROM bounds b
            INNER JOIN gold_daily_repo_snapshot cur
                ON cur.repo_id = b.repo_id AND cur.snapshot_date = b.latest_date
            INNER JOIN gold_daily_repo_snapshot base
                ON base.repo_id = b.repo_id AND base.snapshot_date = b.baseline_date
            ORDER BY stars_delta DESC, cur.stars DESC""",
        "v_hidden_gems": """
            SELECT full_name, primary_category, stars, stars_per_day, fork_ratio,
                   days_since_push, language, license_spdx, registry_source_count,
                   has_official_listing, total_downloads, ecosystem_score,
                   ROUND(
                       0.45 * MIN(stars_per_day / 25.0, 1.0)
                       + 0.25 * MIN(fork_ratio / 0.25, 1.0)
                       + 0.20 * MIN(registry_source_count / 3.0, 1.0)
                       + 0.10 * (CASE WHEN has_official_listing THEN 1.0 ELSE 0.0 END),
                       4
                   ) AS gem_score
            FROM gold_agent_repo_mart
            WHERE is_active_90d = 1
              AND has_license = 1
              AND stars BETWEEN 50 AND 5000
              AND stars_per_day >= 1.0
              AND (registry_source_count >= 1 OR total_downloads >= 500 OR fork_ratio >= 0.08)
            ORDER BY gem_score DESC, stars_per_day DESC, stars DESC""",
        "v_rising_stars": """
            SELECT full_name, primary_category, stars, stars_per_day, age_days,
                   days_since_push, fork_ratio, language, registry_source_count,
                   has_official_listing, total_downloads, ecosystem_score
            FROM gold_agent_repo_mart
            WHERE is_active_90d = 1
              AND age_days BETWEEN 1 AND 180
              AND stars >= 50
            ORDER BY stars_per_day DESC, stars DESC""",
        "v_category_champions": """
            WITH ranked AS (
                SELECT primary_category, full_name, stars, stars_per_day,
                       registry_source_count, has_official_listing, total_downloads,
                       language, ecosystem_score,
                       ROW_NUMBER() OVER (
                           PARTITION BY primary_category
                           ORDER BY ecosystem_score DESC, stars DESC
                       ) AS category_rank
                FROM gold_agent_repo_mart
            )
            SELECT primary_category, category_rank, full_name, stars, stars_per_day,
                   registry_source_count, has_official_listing, total_downloads,
                   language, ecosystem_score
            FROM ranked
            WHERE category_rank <= 3
            ORDER BY primary_category ASC, category_rank ASC""",
        "v_mcp_powerhouses": """
            SELECT full_name, stars, total_tools, total_remotes,
                   registry_source_count, has_official_listing, total_downloads,
                   is_active_90d, language, license_spdx, ecosystem_score
            FROM gold_agent_repo_mart
            WHERE (primary_category = 'mcp-server' OR total_tools > 0 OR total_remotes > 0)
              AND (total_tools > 0 OR total_remotes > 0 OR registry_source_count >= 2)
            ORDER BY (CASE WHEN total_tools > 0 THEN 1 ELSE 0 END) DESC,
                     total_tools DESC, total_remotes DESC,
                     registry_source_count DESC, stars DESC""",
    }
    with engine.begin() as conn:
        for name, query in views.items():
            conn.execute(text(f"DROP VIEW IF EXISTS {name};"))
            conn.execute(text(f"CREATE VIEW {name} AS {query};"))


def finalize_sqlite_for_export() -> None:
    """Dispose SQLAlchemy pool first, then checkpoint WAL, switch to DELETE journal mode, and VACUUM in autocommit."""
    engine.dispose()
    conn = sqlite3.connect(DB_PATH, timeout=60.0, isolation_level=None)
    try:
        conn.execute("PRAGMA busy_timeout=60000;")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.execute("PRAGMA journal_mode=DELETE;")
        conn.execute("VACUUM;")
    finally:
        conn.close()
    logger.success(f"SQLite checkpointed & vacuumed for safe artifact export ({DB_PATH.name})")


def is_cache_fresh(session: Session, cache_key: str, ttl_hours: float = 24.0) -> bool:
    log = session.get(BronzeFetchLog, cache_key)
    if log is None or log.fetched_at is None:
        return False
    fetched = ensure_utc(log.fetched_at)
    assert fetched is not None
    return (utcnow() - fetched) < timedelta(hours=ttl_hours)


_GH_RESERVED_OWNERS = {
    "topics", "sponsors", "explore", "marketplace", "orgs", "users",
    "features", "settings", "collections", "events", "trending", "search",
}
_GH_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,99}$")


def parse_github_repo_url(url: str | None) -> tuple[str, str]:
    if not url:
        return "", ""
    raw = url.strip()
    if raw.startswith("git+"):
        raw = raw[4:]
    if raw.startswith("git@github.com:"):
        raw = "https://github.com/" + raw[len("git@github.com:"):]
    elif raw.startswith("git://github.com/"):
        raw = "https://github.com/" + raw[len("git://github.com/"):]
    elif raw.startswith(("github.com/", "www.github.com/")):
        raw = "https://" + raw
    try:
        parsed = urlparse(raw)
    except Exception:
        return "", ""
    if (parsed.hostname or "").lower().removeprefix("www.") != "github.com":
        return "", ""
    parts = [p for p in parsed.path.strip("/").split("/") if p]
    if len(parts) < 2:
        return "", ""
    owner = parts[0].lower()
    repo = parts[1].lower().removesuffix(".git")
    if owner in _GH_RESERVED_OWNERS or not _GH_SLUG_RE.match(owner) or not _GH_SLUG_RE.match(repo):
        return "", ""
    subpath = "/".join(parts[4:]) if (len(parts) >= 5 and parts[2] in ("tree", "blob")) else ""
    return f"{owner}/{repo}", subpath


def upsert_bronze(session: Session, source: str, external_id: str, endpoint: str, payload: object) -> bool:
    raw_str = json.dumps(payload, ensure_ascii=False, default=str) if not isinstance(payload, str) else payload
    h = payload_sha256(raw_str)
    existing = session.get(BronzeSourcePayload, (source, external_id))
    if existing is not None and existing.payload_hash == h:
        return False
    session.merge(
        BronzeSourcePayload(
            source=source, external_id=external_id, endpoint=endpoint,
            payload_hash=h, raw_json=raw_str, fetched_at=utcnow(),
        )
    )
    return True


def upsert_silver_repo(session: Session, raw: dict, discovery_source: str = "github_topic") -> int:
    repo_id = int(raw["id"])
    full_name = raw["full_name"]
    full_lower = full_name.lower()
    lic = raw.get("license") or {}
    topics = raw.get("topics") or []
    clean_desc = re.sub(r"\s+", " ", raw.get("description") or "").strip()[:1000]

    existing = session.get(SilverRepo, repo_id)
    if existing is None:
        collision = session.exec(select(SilverRepo).where(SilverRepo.full_name_lower == full_lower)).first()
        if collision is not None:
            collision.full_name_lower = f"{collision.full_name_lower}#stale_{collision.id}"
            session.flush()
        session.add(
            SilverRepo(
                id=repo_id, full_name=full_name, full_name_lower=full_lower,
                description=clean_desc,
                stars=int(raw.get("stargazers_count", 0)),
                forks=int(raw.get("forks_count", 0)),
                open_issues=int(raw.get("open_issues_count", 0)),
                language=raw.get("language") or "",
                license_spdx=lic.get("spdx_id") or "",
                homepage=raw.get("homepage") or "",
                url=raw.get("html_url") or "",
                is_archived=bool(raw.get("archived", False)),
                is_fork=bool(raw.get("fork", False)),
                created_at=raw.get("created_at") or "",
                pushed_at=raw.get("pushed_at") or "",
                topics_json=json.dumps(topics),
                discovery_source=discovery_source,
            )
        )
    else:
        collision = session.exec(
            select(SilverRepo).where(SilverRepo.full_name_lower == full_lower, SilverRepo.id != repo_id)
        ).first()
        if collision is not None:
            collision.full_name_lower = f"{collision.full_name_lower}#stale_{collision.id}"
            session.flush()
        existing.full_name = full_name
        existing.full_name_lower = full_lower
        existing.description = clean_desc or existing.description
        existing.stars = int(raw.get("stargazers_count", existing.stars))
        existing.forks = int(raw.get("forks_count", existing.forks))
        existing.open_issues = int(raw.get("open_issues_count", existing.open_issues))
        existing.language = raw.get("language") or existing.language
        existing.license_spdx = lic.get("spdx_id") or existing.license_spdx
        existing.homepage = raw.get("homepage") or existing.homepage
        existing.url = raw.get("html_url") or existing.url
        existing.is_archived = bool(raw.get("archived", existing.is_archived))
        existing.is_fork = bool(raw.get("fork", existing.is_fork))
        existing.created_at = raw.get("created_at") or existing.created_at
        existing.pushed_at = raw.get("pushed_at") or existing.pushed_at
        existing.topics_json = json.dumps(topics)
        existing.updated_at = utcnow()
    return repo_id
