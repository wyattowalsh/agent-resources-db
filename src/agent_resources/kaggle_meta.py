"""Kaggle Dataset metadata & cover-image builder targeting a 10/10 Usability Score.

Generates a Frictionless Data Package + Kaggle API compliant ``dataset-metadata.json``
covering all Completeness (title, subtitle, tags, description, cover image), Credibility
(provenance/sources, daily update frequency), and Compatibility (MIT license, file
descriptions, and per-column schemas for every exported tabular artifact).
"""
from __future__ import annotations

import importlib.resources
import json
import shutil
from pathlib import Path
from typing import Any

import polars as pl

from ._version import __version__
from .clients import KAGGLE_ARTIFACT_FILES, logger

KAGGLE_COVER_IMAGE_NAME = "dataset-cover-image.png"
KAGGLE_DATASET_TITLE = "AI Agent Resources DB (GitHub + MCP + Skills)"
KAGGLE_DATASET_SUBTITLE = "Daily Medallion SQLite & Parquet DB of AI agent repos, MCP servers & skills"
KAGGLE_DATASET_KEYWORDS: tuple[str, ...] = (
    "artificial intelligence",
    "computer science",
    "software",
    "nlp",
    "programming",
)
KAGGLE_PROVENANCE_SOURCES = (
    "Aggregated daily from 9 primary sources: GitHub REST API (4-stage pruned topics + Core API backfill), "
    "Official MCP Registry (registry.modelcontextprotocol.io), Glama (glama.ai; canonical glama_url preserved), "
    "PulseMCP via mcptoplist.com MCP Ecosystem Dataset (CC BY 4.0), Anthropic Official (claude-plugins-official & skills), "
    "OpenAI Official (plugins & skills), skills.sh, mcp.so, and sickn33/agentic-awesome-skills."
)

FILE_DESCRIPTIONS: dict[str, str] = {
    "agent_resources_medallion.db": (
        "Sealed SQLite 3 database (DELETE journal, VACUUMed) containing 11 Bronze/Silver/Gold Medallion tables "
        "and 13 ready-to-query analytical SQL views (v_hidden_gems, v_rising_stars, v_category_champions, v_mcp_powerhouses, v_repo_momentum, etc.)."
    ),
    "gold_agent_repo_mart.parquet": (
        "Primary Gold repository mart (1 row per active non-fork AI agent repository) with 7-factor ecosystem_score, "
        "multi-label taxonomy, damped star velocity, 7-day momentum deltas, and cross-registry flags."
    ),
    "gold_agent_repo_mart.csv": (
        "CSV mirror of gold_agent_repo_mart.parquet with list columns pipe-delimited (' | ') for universal spreadsheet, pandas, and Kaggle preview compatibility."
    ),
    "gold_registry_listings_mart.parquet": (
        "Monorepo-aware listing-level catalog across all 8 external MCP, skill, and plugin directories joined with parent GitHub repository metrics."
    ),
    "gold_daily_repo_snapshots.parquet": (
        "Idempotent UTC daily per-repository time-series snapshots enabling longitudinal star, download, velocity, and ecosystem rank tracking."
    ),
    "gold_daily_ecosystem_snapshots.parquet": (
        "Daily macro ecosystem rollups tracking total active repositories, 90-day activity rate, official listings, README coverage, and registry backfill gap."
    ),
    "gold_registry_gap_mart.parquet": (
        "Prioritized queue of GitHub repositories discovered in external MCP/skill registries that are pending GitHub Core API metadata backfill."
    ),
    "gold_topic_governance_mart.parquet": (
        "Audit log of GitHub topics evaluated by the 4-stage automated topic pruning pipeline (co-occurrence counts, seed breadth, signal score, and keep/prune decisions)."
    ),
    "silver_repo_readmes.parquet": (
        "Cached repository README.md markdown documents (capped at 150 KB per repo) joined with Gold scores for RAG, NLP, and dense semantic embeddings."
    ),
    "chartdb_schema.json": "Zero-drift ChartDB JSON schema export for interactive visual ERD exploration in app.chartdb.io.",
    "tbls_schema.json": "Zero-drift tbls JSON schema export compatible with Liam ERD and automated schema documentation/linting.",
    "schema.dbml": "DBML 2.0 entity-relationship schema definition with Bronze/Silver/Gold TableGroups, indexes, and column notes for dbdiagram.io.",
    "gold_manifest.json": "Structured run manifest containing schema/package versions, artifact SHA-256 checksums, Pandera DQ gate status, and per-source coverage regression diagnostics.",
}

COLUMN_DESCRIPTIONS: dict[str, str] = {
    "id": "Unique GitHub numeric repository ID.",
    "repo_id": "Unique GitHub numeric repository ID (foreign key to silver_repo.id).",
    "full_name": "Case-preserved GitHub repository slug (owner/repo).",
    "full_name_lower": "Canonical lowercase GitHub repository slug (owner/repo) used for cross-source deduplication.",
    "github_full_name_lower": "Canonical lowercase GitHub owner/repo slug linked to this external registry listing.",
    "github_url": "Canonical HTTPS GitHub repository URL.",
    "name": "Repository, topic, or external registry listing name.",
    "owner_login": "GitHub user or organization login owning the repository.",
    "owner_type": "GitHub owner account type (User or Organization).",
    "description": "Repository or registry listing summary text.",
    "homepage": "Project homepage or documentation URL.",
    "html_url": "Public GitHub web URL for the repository.",
    "language": "Primary programming language detected by GitHub.",
    "license_spdx": "SPDX license identifier reported by GitHub (empty or NOASSERTION if unrecognized).",
    "has_license": "True when the repository declares a recognized SPDX license (excludes NOASSERTION).",
    "stars": "GitHub stargazers count at snapshot time.",
    "forks": "GitHub forks count at snapshot time.",
    "open_issues": "GitHub open issues and pull requests count.",
    "watchers": "GitHub watchers/subscribers count.",
    "size_kb": "GitHub repository size in kilobytes.",
    "default_branch": "Default Git branch name (e.g., main or master).",
    "is_archived": "Whether the repository is archived on GitHub (always False in Gold marts).",
    "is_fork": "Whether the repository is a GitHub fork (always False in Gold marts).",
    "is_template": "Whether the repository is marked as a GitHub template.",
    "created_at": "UTC ISO-8601 repository creation timestamp.",
    "updated_at": "UTC ISO-8601 repository metadata last-updated timestamp.",
    "pushed_at": "UTC ISO-8601 timestamp of the most recent Git push.",
    "topics_json": "JSON array of lowercase GitHub repository topic slugs.",
    "discovery_source": "Primary pipeline stage that first discovered the repository.",
    "first_seen_at": "UTC timestamp when the repository or listing was first ingested into Silver.",
    "last_seen_at": "UTC timestamp when the external registry listing was most recently observed.",
    "last_refreshed_at": "UTC timestamp when GitHub metadata was last refreshed.",
    "primary_category": "Primary auto-classified agentic taxonomy bucket (e.g., mcp-server, coding-agent, agent-skills).",
    "categories": "All matched agentic taxonomy categories ordered by two-tier precedence.",
    "sources": "Distinct external MCP, skill, or plugin directories listing this repository.",
    "registry_source_count": "Number of distinct external directories listing this repository.",
    "total_listings": "Total external directory listings mapped to this repository (including monorepo sub-items).",
    "listing_types": "Distinct normalized listing types (mcp_server, skill, plugin, connector).",
    "has_official_listing": "True if listed in any official Anthropic, OpenAI, or Official MCP catalog.",
    "max_registry_stars": "Maximum star count reported across external registries for this repository.",
    "total_downloads": "Deduplicated package downloads or skill installs (summed per monorepo within a source, maxed across sources).",
    "total_tools": "Deduplicated count of introspected MCP tools exposed by this repository.",
    "total_remotes": "Deduplicated count of remote MCP server endpoints exposed by this repository.",
    "glama_urls": "Canonical Glama attribution URLs preserved for Glama-listed repositories.",
    "all_listing_urls": "All canonical external directory listing URLs referencing this repository.",
    "monorepo_subpaths": "Subdirectory paths for multi-server or multi-skill monorepo listings.",
    "readme_chars": "Character length of the cached repository README.md.",
    "readme_text": "Cached repository README.md markdown content (capped at 150 KB).",
    "readme_sha256": "SHA-256 content hash of the cached README text.",
    "has_readme": "True if repository README.md markdown is cached in silver_repo_readmes.parquet.",
    "age_days": "Repository age in days since created_at (-1 if unavailable).",
    "days_since_push": "Days elapsed since last Git push (-1 if unavailable).",
    "is_active_90d": "True if the repository received a Git push within the past 90 days.",
    "stars_per_day": "Bayesian-damped star velocity: stars / (age_days + 30).",
    "fork_ratio": "Fork-to-star adoption ratio clamped to [0.0, 1.0].",
    "ecosystem_score": "7-factor composite ranking score in [0.0, 1.0] combining stars, velocity, downloads, registry breadth, official status, freshness, and license.",
    "momentum_window_days": "Observed trailing daily snapshot window in days (0 on Day 1, up to 7).",
    "stars_delta_7d": "Net GitHub star change over the trailing momentum window (null on Day 1).",
    "downloads_delta_7d": "Net registry download/install change over the trailing momentum window (null on Day 1).",
    "rank_delta_7d": "Positive rank improvement over the trailing momentum window (null on Day 1).",
    "is_new_7d": "True if the repository first appeared in daily snapshots within the trailing 7 days.",
    "source": "Canonical external directory source slug (e.g., official_mcp, glama, pulsemcp, skills_sh).",
    "external_id": "Source-unique identifier for an external registry listing.",
    "listing_type": "Normalized external listing category (mcp_server, skill, plugin, connector).",
    "canonical_url": "Canonical public URL of the listing on its upstream directory.",
    "repo_subpath": "Subdirectory path within a monorepo for a specific server, skill, or plugin.",
    "package_registry": "Package ecosystem distributing this listing (e.g., npm, pypi, oci, docker).",
    "package_name": "Published package identifier in package_registry.",
    "downloads": "Reported package downloads or skill installs for this listing.",
    "registry_stars": "Star or upvote count reported by the upstream directory.",
    "tools_count": "Number of MCP tools exposed by this listing.",
    "remotes_count": "Number of remote MCP endpoints exposed by this listing.",
    "is_official": "True if curated or published by an official vendor or MCP registry.",
    "is_deprecated": "True if the upstream catalog or listing is marked deprecated.",
    "metadata_json": "Additional source-specific listing metadata serialized as JSON.",
    "repo_stars": "GitHub stars of the parent repository joined from GoldAgentRepoMart.",
    "repo_primary_category": "Primary taxonomy category of the parent repository.",
    "repo_ecosystem_score": "Composite ecosystem_score of the parent repository.",
    "snapshot_date": "UTC snapshot date in YYYY-MM-DD format.",
    "rank_overall": "1-based overall ecosystem_score rank on snapshot_date.",
    "repos_total": "Total active non-fork repositories in the Gold mart on snapshot_date.",
    "active_90d_repos": "Count of Gold repositories pushed within the past 90 days on snapshot_date.",
    "official_repos": "Count of Gold repositories with at least one official catalog listing.",
    "readmes_cached": "Count of Gold repositories with cached README markdown.",
    "listings_total": "Total normalized external directory listings indexed on snapshot_date.",
    "gap_repos": "Count of registry-only GitHub repositories awaiting Core API backfill.",
    "total_stars": "Sum of GitHub stars across all Gold repositories on snapshot_date.",
    "median_stars": "Median GitHub stars across all Gold repositories on snapshot_date.",
    "category_counts_json": "JSON mapping of primary_category to repository counts on snapshot_date.",
    "source_coverage_json": "JSON mapping of external directory source slug to matched Gold repo counts.",
    "built_at": "UTC timestamp when the snapshot or mart record was materialized.",
    "url": "Public GitHub web URL for the repository.",
    "repo_url": "Source-reported GitHub or repository URL for this external directory listing.",
    "display_name": "Human-readable display name reported by the external directory.",
    "title": "Listing title or short headline reported by the external directory.",
    "version": "Published package or server version string reported by the external directory.",
    "attributes_json": "Additional source-specific listing attributes serialized as JSON.",
    "readme_sha": "Git blob SHA or content digest of the cached repository README.md.",
    "categories_json": "JSON array of all matched agentic taxonomy categories.",
    "sources_json": "JSON array of distinct external directories listing this repository.",
    "glama_urls_json": "JSON array of canonical Glama attribution URLs for this repository.",
    "custom_metrics_json": "JSON mapping of any dynamically registered custom Gold metric scores.",
    "curated": "True if this topic is explicitly protected in the curated seed/allowlist.",
    "featured": "True if this topic is marked as featured in GitHub topic search.",
    "lexicon_match": "True if this topic matches the domain-specific AI agent/MCP/skills lexicon.",
    "matched_query": "Discovery query that surfaced this candidate GitHub topic.",
    "search_score": "GitHub topic search relevance score returned during discovery.",
    "repo_count": "Count of active candidate repositories tagged with this GitHub topic.",
    "total_log_stars": "Sum of log1p(stars) across repositories tagged with this GitHub topic.",
    "recent_repo_share": "Fraction of repositories tagged with this topic that were pushed within the past 90 days.",
    "sample_agent_precision": "Empirical fraction of sampled repositories for this topic matching AI agent/MCP/skills criteria.",
    "smoothed_precision": "Laplace-smoothed agent-domain precision estimate used by the 4-stage topic pruning gate.",
    "log_lift": "Log-lift enrichment measuring how strongly this topic co-occurs with AI agent repositories over baseline.",
    "cooccurrence_count": "Number of seed-harvested repositories carrying this GitHub topic.",
    "seed_breadth": "Number of distinct seed hubs where this topic co-occurred.",
    "global_repo_count": "Estimated total GitHub repositories carrying this topic.",
    "specificity_ratio": "Ratio measuring topic specificity to the AI agent domain vs. global GitHub usage.",
    "signal_score": "Normalized co-occurrence topic signal score in [0.0, 1.0].",
    "status": "4-stage topic pruning governance status (candidate, keep, review, or pruned).",
    "prune_reason": "Automated governance rule explaining why a topic was pruned or flagged for review.",
    "harvested_at": "UTC timestamp when this topic was last harvested via GitHub search.",
    "fetched_at": "UTC timestamp when this record or README was last fetched.",
}


def _polars_to_datapackage_type(dtype: pl.DataType) -> str:
    """Map a Polars dtype to a Frictionless Data Package / Kaggle schema field type."""
    if dtype == pl.Boolean:
        return "boolean"
    if dtype.is_integer():
        return "integer"
    if dtype.is_float() or dtype.is_decimal():
        return "number"
    if dtype in (pl.Datetime, pl.Date):
        return "datetime"
    return "string"


def _describe_column(col_name: str) -> str:
    """Return a crisp human-readable description for any Gold/Silver column."""
    if col_name in COLUMN_DESCRIPTIONS:
        return COLUMN_DESCRIPTIONS[col_name]
    if col_name.startswith("is_on_"):
        src = col_name.removeprefix("is_on_")
        return f"True if this repository is listed in the '{src}' external directory."
    return f"Derived Gold/Silver attribute '{col_name}'."


def _schema_fields_from_df(df: pl.DataFrame, *, csv_mode: bool = False) -> list[dict[str, str]]:
    """Build ordered Frictionless Data Package schema.fields for a DataFrame."""
    fields: list[dict[str, str]] = []
    for name, dtype in df.schema.items():
        field_type = "string" if (csv_mode and isinstance(dtype, pl.List)) else _polars_to_datapackage_type(dtype)
        fields.append(
            {
                "name": name,
                "type": field_type,
                "description": _describe_column(name),
            }
        )
    return fields


def stage_cover_image(work_dir: Path) -> str | None:
    """Copy the bundled 2:1 Atlas cover PNG into ``work_dir`` for Kaggle metadata upload."""
    dst = work_dir / KAGGLE_COVER_IMAGE_NAME
    try:
        pkg_asset = importlib.resources.files("agent_resources").joinpath("assets", KAGGLE_COVER_IMAGE_NAME)
        if pkg_asset.is_file():
            dst.write_bytes(pkg_asset.read_bytes())
            return KAGGLE_COVER_IMAGE_NAME
    except Exception:
        pass

    repo_asset = Path(__file__).resolve().parent.parent.parent / "assets" / KAGGLE_COVER_IMAGE_NAME
    if repo_asset.is_file():
        shutil.copy2(repo_asset, dst)
        return KAGGLE_COVER_IMAGE_NAME
    logger.warning(f"Cover image '{KAGGLE_COVER_IMAGE_NAME}' not found in package or repo assets.")
    return None


def build_kaggle_dataset_metadata(
    *,
    dataset_slug: str,
    work_dir: Path,
    snapshot_date: str,
    gold_df: pl.DataFrame,
    listings_count: int,
    snapshot_days: int,
    tabular_frames: dict[str, pl.DataFrame],
) -> dict[str, Any]:
    """Build complete Kaggle ``dataset-metadata.json`` payload targeting a 10/10 Usability Score."""
    cover_filename = stage_cover_image(work_dir)

    description = (
        f"## Context & Overview\n\n"
        f"The AI agent ecosystem is fragmenting rapidly across GitHub repositories, Model Context Protocol (MCP) server directories, "
        f"reusable `SKILL.md` skill registries, and vendor-specific coding-agent plugin marketplaces. **AI Agent Resources DB** provides a "
        f"single, continuously refreshed **Medallion (Bronze / Silver / Gold)** SQLite database and Parquet lakehouse "
        f"(schema `v3.0.0`, package `v{__version__}`, UTC snapshot `{snapshot_date}`) indexing **{gold_df.height:,} active non-fork "
        f"GitHub repositories**, **{listings_count:,} normalized external directory listings**, and **{snapshot_days} daily UTC snapshot(s)**.\n\n"
        f"Every daily refresh is executed automatically with HTTP/2 ETag conditional caching, 4-stage automated GitHub topic pruning, "
        f"Pandera schema validation, zero-duplicate and zero-foreign-key-violation data quality gates, and per-source volume-regression diagnostics.\n\n"
        f"## Dataset Contents & Schema\n\n"
        f"- **`gold_agent_repo_mart.parquet` & `gold_agent_repo_mart.csv`**: Primary repository mart (1 row per active non-fork repository) "
        f"combining GitHub metadata, multi-label agentic taxonomy (`primary_category`, `categories`), Bayesian-damped star velocity (`stars_per_day`), "
        f"7-factor composite `ecosystem_score`, cross-registry presence flags, and trailing 7-day momentum deltas (`stars_delta_7d`, `downloads_delta_7d`, `rank_delta_7d`).\n"
        f"- **`gold_registry_listings_mart.parquet`**: Monorepo-aware listing catalog spanning 8 external MCP, skill, and plugin registries joined with parent repository metrics.\n"
        f"- **`gold_daily_repo_snapshots.parquet` & `gold_daily_ecosystem_snapshots.parquet`**: Idempotent UTC daily time-series snapshots enabling longitudinal star, download, and rank tracking.\n"
        f"- **`silver_repo_readmes.parquet`**: Cached `README.md` markdown documents (capped at 150 KB per repo) ready for RAG, semantic search, and dense embeddings.\n"
        f"- **`gold_registry_gap_mart.parquet` & `gold_topic_governance_mart.parquet`**: Registry backfill queue and 4-stage topic pruning audit log.\n"
        f"- **`agent_resources_medallion.db`**: Sealed SQLite 3 database (`DELETE` journal, `VACUUM`ed) with 11 Bronze/Silver/Gold tables and 13 analytical SQL views "
        f"(`v_hidden_gems`, `v_rising_stars`, `v_category_champions`, `v_mcp_powerhouses`, `v_repo_momentum`, `v_daily_ecosystem_trend`, `v_source_coverage`, etc.).\n"
        f"- **`chartdb_schema.json`, `tbls_schema.json`, `schema.dbml`, & `gold_manifest.json`**: Zero-drift ERD definitions for ChartDB, Liam ERD, `tbls`, and dbdiagram.io plus SHA-256 checksums and DQ gate telemetry.\n\n"
        f"## Methodology & 7-Factor Ecosystem Score\n\n"
        f"Repositories are deduplicated on canonical lowercase `owner/repo`, filtered to exclude archived projects and forks, and classified via a two-tier taxonomy "
        f"that prioritizes repository identity (name, topics, description) over incidental directory listing types. The composite `ecosystem_score` in `[0.0, 1.0]` combines "
        f"winsorized `log1p(stars)` (30%), Bayesian-damped `stars_per_day` (15%), deduplicated `total_downloads` (15%), distinct external registry breadth (15%), "
        f"official catalog boost (10%), 90-day half-life push freshness (10%), and recognized SPDX license presence (5%).\n\n"
        f"## Quickstart\n\n"
        f"**Polars:**\n"
        f"```python\n"
        f"import polars as pl\n"
        f"df = pl.read_parquet('gold_agent_repo_mart.parquet')\n"
        f"df.filter(pl.col('is_active_90d')).head(20)\n"
        f"```\n\n"
        f"**DuckDB (Zero-Copy Parquet):**\n"
        f"```python\n"
        f"import duckdb\n"
        f"duckdb.sql(\"SELECT full_name, primary_category, stars, ecosystem_score FROM 'gold_agent_repo_mart.parquet' ORDER BY ecosystem_score DESC LIMIT 20\").show()\n"
        f"```\n\n"
        f"**SQLite (13 Built-In Analytical Views):**\n"
        f"```sql\n"
        f"SELECT full_name, primary_category, stars, stars_per_day, gem_score FROM v_hidden_gems LIMIT 20;\n"
        f"SELECT full_name, stars, total_tools, total_remotes FROM v_mcp_powerhouses LIMIT 20;\n"
        f"```\n\n"
        f"## Companion Analytics Notebooks\n\n"
        f"- **Part 1 — Ecosystem EDA & Discovery:** Lorenz/Gini inequality, Zipf scaling, Sunbursts, Mann-Whitney U freshness tests, Hidden Gems & MCP Powerhouses.\n"
        f"- **Part 2 — ML, Networks & Governance:** Silhouette-tuned K-Means + PCA archetypes, 8-registry Jaccard overlap, NetworkX PageRank topic graph & TF-IDF bigrams.\n"
        f"- **Part 3 — OSS Semantic & Omni Embeddings:** Zero-API-key `BAAI/bge-small-en-v1.5` / FastEmbed / LSA-SVD + README fusion, UMAP atlas, semantic search & competitor radar.\n\n"
        f"## Provenance, Update Cadence & Attribution\n\n"
        f"- **Update Frequency:** Refreshed daily via scheduled Kaggle pipeline with Pandera schema validation and automated DQ gates.\n"
        f"- **Sources:** GitHub REST API, Official MCP Registry (`registry.modelcontextprotocol.io`), Glama (`glama.ai`), PulseMCP (via `mcptoplist.com` CC BY 4.0), "
        f"Anthropic Official (`claude-plugins-official` & `skills`), OpenAI Official (`plugins` & `skills`), `skills.sh`, `mcp.so`, and `sickn33/agentic-awesome-skills`.\n"
        f"- **Attribution & License:** Code and derived Gold tables are released under MIT. MCP directory data includes records from Glama (https://glama.ai; canonical `glama_url` preserved) "
        f"and the MCP Ecosystem Dataset, mcptoplist.com (CC BY 4.0, https://mcptoplist.com)."
    )

    resources: list[dict[str, Any]] = []
    for fname in KAGGLE_ARTIFACT_FILES:
        fpath = work_dir / fname
        if not fpath.exists():
            continue
        desc = FILE_DESCRIPTIONS.get(fname, f"Exported dataset artifact '{fname}'.")
        entry: dict[str, Any] = {"path": fname, "description": desc}
        if fname in tabular_frames:
            df = tabular_frames[fname]
            entry["description"] = f"{desc} ({df.height:,} rows x {len(df.columns)} columns)."
            entry["schema"] = {"fields": _schema_fields_from_df(df, csv_mode=fname.endswith(".csv"))}
        resources.append(entry)

    meta: dict[str, Any] = {
        "title": KAGGLE_DATASET_TITLE,
        "id": dataset_slug,
        "subtitle": KAGGLE_DATASET_SUBTITLE,
        "isPrivate": False,
        "licenses": [{"name": "MIT"}],
        "keywords": list(KAGGLE_DATASET_KEYWORDS),
        "expectedUpdateFrequency": "daily",
        "userSpecifiedSources": KAGGLE_PROVENANCE_SOURCES,
        "description": description,
        "resources": resources,
    }
    if cover_filename:
        meta["image"] = cover_filename
    return meta


def write_kaggle_dataset_metadata(
    *,
    dataset_slug: str,
    work_dir: Path,
    snapshot_date: str,
    gold_df: pl.DataFrame,
    listings_count: int,
    snapshot_days: int,
    tabular_frames: dict[str, pl.DataFrame],
) -> Path:
    """Build and write ``dataset-metadata.json`` (plus staged cover image) into ``work_dir``."""
    meta = build_kaggle_dataset_metadata(
        dataset_slug=dataset_slug,
        work_dir=work_dir,
        snapshot_date=snapshot_date,
        gold_df=gold_df,
        listings_count=listings_count,
        snapshot_days=snapshot_days,
        tabular_frames=tabular_frames,
    )
    out_path = work_dir / "dataset-metadata.json"
    out_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_path
