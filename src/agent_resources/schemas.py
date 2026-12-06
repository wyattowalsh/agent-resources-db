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


def validate_gold_mart(df: pl.DataFrame) -> DataFrame[GoldAgentRepoMartSchema]:
    """Validate Gold mart DataFrame against Pandera Polars schema before Parquet/CSV export."""
    return GoldAgentRepoMartSchema.validate(df)


def validate_topic_mart(df: pl.DataFrame) -> DataFrame[SilverTopicSchema]:
    """Validate topic governance DataFrame against Pandera Polars schema."""
    return SilverTopicSchema.validate(df)
