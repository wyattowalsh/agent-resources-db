# agent-resources-db

Automated, extensible **Medallion Lakehouse** pipeline (Bronze → Silver → Gold) that discovers, prunes, merges, classifies, and publishes a continuously updated SQLite + Parquet catalog of **AI Agent GitHub repositories, MCP servers, skills, and plugins** as a **first-class Kaggle Notebook linked to GitHub** with an **auto-published daily Kaggle Dataset**.

## Architecture (`v0.3.0`)

- **Styled 4-cell Kaggle Notebook (`kaggle/agent-resources-pipeline.ipynb`):** Renders a self-contained HTML hero header, install/run status banners, and an interactive 7-panel Medallion verification dashboard (live-filterable Top-50 leaderboard, DQ gate strip, inline SVG ecosystem sparkline, artifacts/SHA-256 table, source coverage, and momentum movers). Installs the `uv`-managed `agent-resources-db` package directly from GitHub, seeds the incremental SQLite DB from `/kaggle/input/` (or `kagglehub`) with `PRAGMA quick_check` + `0o644` permissions, runs `run_pipeline(PipelineConfig(...))`, validates all exports with Pandera, and automatically publishes a new version of `wyattowalsh/agent-resources-db` via `kagglehub.dataset_upload()` (DQ-gated via `publish_only_if_dq_passed=True`, logging a standalone `publish_receipt.json`).
- **Exported Kaggle Dataset Artifacts:**
  - `agent_resources_medallion.db` — sealed (`DELETE` journal mode, `VACUUM`ed) SQLite database with 11 Medallion tables and **9 analytical SQL views** (`v_top_agent_repos`, `v_trending_repos`, `v_category_summary`, `v_source_coverage`, `v_glama_attribution`, `v_repos_with_readmes`, `v_pipeline_health`, `v_daily_ecosystem_trend`, `v_repo_momentum`).
  - `gold_agent_repo_mart.parquet` & `.csv` — 1 row per active non-fork AI-agent repo with Bayesian-damped star velocity, winsorized 7-factor `ecosystem_score`, and nullable trailing 7-day momentum (`momentum_window_days`, `stars_delta_7d`, `downloads_delta_7d`, `rank_delta_7d`, `is_new_7d`).
  - `gold_registry_listings_mart.parquet` — listing-level monorepo-aware mart across all external MCP/skill/plugin directories joined with parent repo metrics.
  - `gold_daily_repo_snapshots.parquet` & `gold_daily_ecosystem_snapshots.parquet` — idempotent UTC daily time-series snapshots for longitudinal growth and rank tracking.
  - `chartdb_schema.json`, `tbls_schema.json`, & `schema.dbml` — auto-generated ChartDB SQLite JSON, `tbls` / Liam ERD JSON, and DBML 2.0 (`Project`, Bronze/Silver/Gold `TableGroup`s, `indexes`, SQLModel `Note`s, and physical + logical lineage `Ref`s), committed in `docs/schema/` (CI drift-checked via `scripts/export_schema_docs.py` + `.tbls.yml`) and rendered interactively inside the Kaggle notebook dashboard.
  - `gold_registry_gap_mart.parquet`, `gold_topic_governance_mart.parquet`, `silver_repo_readmes.parquet`, `gold_manifest.json`, and `dataset-metadata.json`.
- **High-Performance HTTP/2 + `ETag`/`304` Caching + AIMD Backoffs:** `httpx[http2]` paired with a live `asyncio.Condition` **AIMD `AdaptiveRateController`** and conditional `If-None-Match` (`304 Not Modified`) caching on GitHub Core backfills and READMEs (0 Core quota burned on unchanged resources).
- **Tiered Fetching (Fast → Stealth):**
  1. **Tier 1 (`httpx[http2]`):** Official MCP Registry (`/v0.1/servers`), Glama.ai (`/v1/servers`), PulseMCP (credential-free via daily CC BY 4.0 `BIFF-AI/mcptoplist` Parquet), `skills.sh/api/search`, and GitHub REST/Raw APIs.
  2. **Tier 2 (`curl_cffi`):** Browser TLS/HTTP2 impersonation (`impersonate="chrome"`) for `mcp.so` sitemap/HTML.
  3. **Tier 3 (Optional `crawlee[playwright]` + `camoufox`):** Anti-detect Firefox fallback (`ENABLE_CAMOUFOX_FALLBACK=1`).

## Extending with New Data Sources, Metrics, or Taxonomy Rules

The package exposes declarative plugin registries in `agent_resources.plugins` (and auto-discovers third-party packages via the `agent_resources.plugins` Python entry-point group) so new sources, Gold scoring metrics, and taxonomy categories require **zero edits** to core pipeline files:

```python
import numpy as np
import polars as pl
from agent_resources import MetricSpec, SourceSpec, register_metric, register_source

@register_source(
    SourceSpec(
        name="my_directory",
        label="Custom MCP Directory",
        group="custom",
        description="Ingests MCP server listings into SilverRegistryListing.",
    )
)
def ingest_my_directory(*, ttl_hours: float = 24.0, force_refetch: bool = False) -> None:
    ...  # upsert into BronzeSourcePayload & SilverRegistryListing

@register_metric(
    MetricSpec(
        name="issue_health",
        weight=0.05,  # all positive weights auto-normalize to 1.0
        output_column="issue_health_score",
        description="Custom maintenance signal materialized in Gold Parquet/CSV.",
    )
)
def metric_issue_health(df: pl.DataFrame, ctx: dict[str, np.ndarray]) -> np.ndarray:
    return np.clip(1.0 - df["open_issues"].to_numpy() / np.maximum(ctx["stars"], 1.0), 0.0, 1.0)
```

## Secrets Configuration (Kaggle Add-ons → Secrets)

- **Required:** `GITHUB_TOKEN` (public read-only PAT: 30 req/min Search, 5,000 req/hr Core) and `GLAMA_API_KEY` (from `glama.ai`).
- **Auto-Publish Kaggle Dataset:** `KAGGLE_API_TOKEN` (or `KAGGLE_USERNAME` + `KAGGLE_KEY`).
- **Zero-Secret Sources:** Official MCP Registry, PulseMCP (via [mcptoplist.com](https://mcptoplist.com) CC BY 4.0 Hugging Face Parquet), `skills.sh`, `mcp.so`, Anthropic, OpenAI, and `sickn33` catalogs.

## CLI & Local Development (`uv` + `ty` + `ruff` + `pytest` + CI)

```bash
uv sync --python 3.12 --group dev
uv run ruff check src/ tests/ scripts/
uv run ty check src/
uv run pytest -q                          # enforces >= 90% branch+line coverage
uv run agent-resources --list-plugins
uv run agent-resources --dry-run --only-sources official_mcp,pulsemcp,skills_sh
uv run agent-resources --export-chartdb   # writes chartdb_schema.json + schema.dbml
```

## Attribution & Licensing

- Pipeline code is released under the **MIT License**.
- MCP directory data includes records from [Glama](https://glama.ai). Any public view displaying Glama records must credit Glama and link each record to its `glama_url` (preserved in `silver_registry_listing.canonical_url` and `gold_agent_repo_mart.glama_urls`).
- PulseMCP directory membership is sourced from the daily [MCP Ecosystem Dataset](https://huggingface.co/datasets/BIFF-AI/mcptoplist) by [mcptoplist.com](https://mcptoplist.com) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
