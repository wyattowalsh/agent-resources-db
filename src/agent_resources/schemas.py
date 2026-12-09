"""Pandera Polars DataFrame schemas enforcing Gold & Silver data contracts before export."""
from __future__ import annotations

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class GoldAgentRepoMartSchema(pa.DataFrameModel):
    """Strict Polars contract for gold_agent_repo_mart.parquet."""

    id: int = pa.Field(gt=0, unique=True, description="GitHub numeric repository ID")
    full_name: str = pa.Field(str_length={"min_value": 3}, description="Case-preserved GitHub owner/repo")
    full_name_lower: str = pa.Field(unique=True, str_length={"min_value": 3}, description="Canonical lowercase owner/repo key")
    stars: int = pa.Field(ge=0, description="GitHub stargazers count")
    forks: int = pa.Field(ge=0, description="GitHub forks count")
    is_archived: bool = pa.Field(eq=False, description="Must be False; archived repos excluded from Gold")
    is_fork: bool = pa.Field(eq=False, description="Must be False; forked repos excluded from Gold")
    primary_category: str = pa.Field(str_length={"min_value": 1}, description="Primary auto-classified agentic taxonomy bucket")
    stars_per_day: float = pa.Field(ge=0.0, description="Bayesian-damped star velocity (stars / (age_days + 30))")
    fork_ratio: float = pa.Field(ge=0.0, le=1.0, description="Fork-to-star adoption ratio clamped to [0, 1]")
    is_active_90d: bool = pa.Field(description="True if repository received a push within the past 90 days")
    has_license: bool = pa.Field(description="True if repository has a recognized SPDX license")
    has_readme: bool = pa.Field(description="True if README markdown is cached in SilverRepoReadme")
    readme_chars: int = pa.Field(ge=0, description="True character length of the repository README")
    registry_source_count: int = pa.Field(ge=0, description="Number of distinct external directories listing this repo (unbounded for custom plugins)")
    has_official_listing: bool = pa.Field(description="True if listed in any official Anthropic/OpenAI/MCP/curated catalog")
    total_downloads: int = pa.Field(ge=0, description="Sum of package downloads / skill installs across registries")
    ecosystem_score: float = pa.Field(ge=0.0, le=1.0, description="7-factor composite ranking score in [0, 1]")
    momentum_window_days: int = pa.Field(ge=0, le=7, description="Observed trailing snapshot window in days (0 on Day 1, up to 7)")
    is_new_7d: bool = pa.Field(description="True if repository first appeared in daily snapshots within the trailing 7 days")

    class Config:  # ty: ignore[incompatible-attribute-override]
        coerce = True
        strict = False  # Allow additional enriched columns (per-source booleans, lists, URLs)


class SilverTopicSchema(pa.DataFrameModel):
    """Contract for gold_topic_governance_mart.parquet."""

    name: str = pa.Field(unique=True, str_length={"min_value": 1}, description="Canonical lowercase GitHub topic slug")
    cooccurrence_count: int = pa.Field(ge=0, description="Distinct seed-harvested repos carrying this topic")
    seed_breadth: int = pa.Field(ge=0, description="Distinct seed hubs where this topic co-occurred")
    signal_score: float = pa.Field(ge=0.0, le=1.0, description="Normalized co-occurrence signal score in [0, 1]")
    status: str = pa.Field(isin=["candidate", "keep", "review", "pruned"], description="4-stage pruning governance status")

    class Config:  # ty: ignore[incompatible-attribute-override]
        coerce = True
        strict = False


class GoldDailyRepoSnapshotSchema(pa.DataFrameModel):
    """Contract for gold_daily_repo_snapshots.parquet (1 row per repo per UTC day)."""

    snapshot_date: str = pa.Field(str_length={"min_value": 10, "max_value": 10}, description="UTC date (YYYY-MM-DD)")
    repo_id: int = pa.Field(gt=0, description="GitHub numeric repository ID")
    full_name: str = pa.Field(str_length={"min_value": 3}, description="Case-preserved GitHub owner/repo")
    primary_category: str = pa.Field(str_length={"min_value": 1}, description="Primary taxonomy category on snapshot_date")
    stars: int = pa.Field(ge=0, description="GitHub stars on snapshot_date")
    forks: int = pa.Field(ge=0, description="GitHub forks on snapshot_date")
    open_issues: int = pa.Field(ge=0, description="GitHub open issues on snapshot_date")
    stars_per_day: float = pa.Field(ge=0.0, description="Bayesian-damped star velocity on snapshot_date")
    is_active_90d: bool = pa.Field(description="Active-within-90d flag on snapshot_date")
    registry_source_count: int = pa.Field(ge=0, description="Distinct external registries listing the repo")
    total_downloads: int = pa.Field(ge=0, description="Aggregated downloads/installs on snapshot_date")
    ecosystem_score: float = pa.Field(ge=0.0, le=1.0, description="Composite ecosystem score on snapshot_date")
    rank_overall: int = pa.Field(ge=1, description="1-based overall ecosystem_score rank on snapshot_date")

    class Config:  # ty: ignore[incompatible-attribute-override]
        coerce = True
        strict = False


class GoldDailyEcosystemSnapshotSchema(pa.DataFrameModel):
    """Contract for gold_daily_ecosystem_snapshots.parquet (1 macro rollup row per UTC day)."""

    snapshot_date: str = pa.Field(unique=True, str_length={"min_value": 10, "max_value": 10}, description="UTC date (YYYY-MM-DD)")
    repos_total: int = pa.Field(ge=0, description="Total active non-fork repos in Gold mart")
    active_90d_repos: int = pa.Field(ge=0, description="Repos pushed within the past 90 days")
    official_repos: int = pa.Field(ge=0, description="Repos with at least one official catalog listing")
    readmes_cached: int = pa.Field(ge=0, description="Repos with cached README markdown")
    listings_total: int = pa.Field(ge=0, description="Total normalized external directory listings")
    gap_repos: int = pa.Field(ge=0, description="Registry-only GitHub repos pending Core API backfill")
    total_stars: int = pa.Field(ge=0, description="Sum of GitHub stars across all Gold repos")
    total_downloads: int = pa.Field(ge=0, description="Sum of registry downloads/installs across all Gold repos")
    median_stars: float = pa.Field(ge=0.0, description="Median GitHub stars across all Gold repos")

    class Config:  # ty: ignore[incompatible-attribute-override]
        coerce = True
        strict = False


class GoldRegistryListingMartSchema(pa.DataFrameModel):
    """Contract for gold_registry_listings_mart.parquet (listing-level monorepo-aware mart)."""

    source: str = pa.Field(str_length={"min_value": 2}, description="Upstream directory slug")
    external_id: str = pa.Field(str_length={"min_value": 1}, description="Source-unique listing identifier")
    listing_type: str = pa.Field(str_length={"min_value": 1}, description="Normalized listing type (mcp_server, skill, plugin, connector)")
    name: str = pa.Field(description="Listing slug or package name")
    downloads: int = pa.Field(ge=0, description="Reported downloads or skill installs")
    tools_count: int = pa.Field(ge=0, description="Number of MCP tools exposed")
    remotes_count: int = pa.Field(ge=0, description="Number of remote MCP endpoints")
    is_official: bool = pa.Field(description="True if official or vendor-curated listing")
    is_deprecated: bool = pa.Field(description="True if upstream catalog is deprecated")

    class Config:  # ty: ignore[incompatible-attribute-override]
        coerce = True
        strict = False


def validate_gold_mart(df: pl.DataFrame) -> DataFrame[GoldAgentRepoMartSchema]:
    """Validate Gold mart DataFrame against Pandera Polars schema before Parquet/CSV export."""
    return GoldAgentRepoMartSchema.validate(df)


def validate_topic_mart(df: pl.DataFrame) -> DataFrame[SilverTopicSchema]:
    """Validate topic governance DataFrame against Pandera Polars schema."""
    return SilverTopicSchema.validate(df)


def validate_daily_repo_snapshots(df: pl.DataFrame) -> DataFrame[GoldDailyRepoSnapshotSchema]:
    """Validate daily per-repo snapshot time-series against Pandera Polars schema."""
    return GoldDailyRepoSnapshotSchema.validate(df)


def validate_daily_ecosystem_snapshots(df: pl.DataFrame) -> DataFrame[GoldDailyEcosystemSnapshotSchema]:
    """Validate daily macro ecosystem snapshot time-series against Pandera Polars schema."""
    return GoldDailyEcosystemSnapshotSchema.validate(df)


def validate_registry_listings_mart(df: pl.DataFrame) -> DataFrame[GoldRegistryListingMartSchema]:
    """Validate listing-level Gold mart against Pandera Polars schema."""
    return GoldRegistryListingMartSchema.validate(df)
