# agent-resources-db

Automated, extensible **Medallion Lakehouse** pipeline (Bronze → Silver → Gold) that discovers, prunes, merges, classifies, and publishes a continuously updated SQLite + Parquet catalog of **AI Agent GitHub repositories, MCP servers, skills, and plugins** as a **first-class Kaggle Notebook linked to GitHub** with a **scheduled Kaggle Dataset**.

## Architecture (`v0.2.0`)

- **Thin 4-cell Kaggle Notebook (`kaggle/agent-resources-pipeline.ipynb`):** Installs the `uv`-managed `agent-resources-db` package directly from GitHub, seeds the incremental SQLite DB from `/kaggle/input/` (or `kagglehub`), runs `run_pipeline(PipelineConfig(...))`, and prepares all connected Kaggle Dataset artifacts (`agent_resources_medallion.db`, `gold_agent_repo_mart.parquet/.csv`, `gold_registry_gap_mart.parquet`, `gold_topic_governance_mart.parquet`, `silver_repo_readmes.parquet`, `gold_manifest.json`, `dataset-metadata.json`).
- **Fully Annotated Data Models + Contracts:** 100% of fields on all Pydantic v2 (`PipelineConfig`, `DataQualityReport`, `SourceSpec`, `MetricSpec`, `TaxonomyRule`) and SQLModel Medallion tables carry succinct descriptions, backed by deterministic Alembic migrations (`0001_medallion`) and **Pandera Polars** (`GoldAgentRepoMartSchema`, `SilverTopicSchema`) pre-export gates.
- **High-Performance HTTP/2 + Adaptive Backoffs:** `httpx[http2]` (`http2=True`) paired with an **AIMD `AdaptiveRateController`** (Additive Increase / Multiplicative Decrease concurrency + dynamic spacing + jitter) for concurrent GitHub gap backfill, README caching, and `skills.sh/api/search` sweeps.
- **Tiered Fetching (Fast → Stealth):**
  1. **Tier 1 (`httpx[http2]`):** Public JSON REST APIs (`skills.sh/api/search`, `api.pulsemcp.com/v0beta/servers`, `registry.modelcontextprotocol.io/v0.1/servers`, `glama.ai/api/mcp/v1/servers`, GitHub REST/Raw APIs).
  2. **Tier 2 (`curl_cffi`):** Browser TLS/HTTP2 impersonation (`impersonate="chrome"`) for `mcp.so` sitemap/HTML.
  3. **Tier 3 (Optional `crawlee[playwright]` + `camoufox`):** Anti-detect Firefox fallback (`ENABLE_CAMOUFOX_FALLBACK=1`) for JS/Cloudflare-gated pages.

## Extending with New Data Sources, Metrics, or Taxonomy Rules

The package exposes declarative plugin registries in `agent_resources.plugins` (and auto-discovers third-party packages via the `agent_resources.plugins` Python entry-point group) so new sources, Gold scoring metrics, and taxonomy categories require **zero edits** to core pipeline files:

```python
import numpy as np
import polars as pl
from agent_resources import MetricSpec, SourceSpec, register_metric, register_source

@register_source(
    SourceSpec(
        name="smithery",
        label="Smithery MCP Directory",
        group="custom",
        description="Ingests MCP server listings from Smithery into SilverRegistryListing.",
    )
)
def ingest_smithery(*, ttl_hours: float = 24.0, force_refetch: bool = False) -> None:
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

## Only 2 Secrets Required

Most sources are **100% credential-free** (`Official MCP Registry`, `PulseMCP /v0beta`, `skills.sh /api/search`, `mcp.so`, plus public GitHub catalogs). Only 2 secrets are needed in **Kaggle Notebook → Add-ons → Secrets**:
- `GITHUB_TOKEN` (public read-only PAT — lifts GitHub Search from 10 to 30 req/min & Core from 60 to 5,000 req/hr)
- `GLAMA_API_KEY` (from `glama.ai`)

## Local Development (`uv` + `ty` + `ruff` + `pytest` + `hypothesis`)

```bash
uv sync --python 3.12 --group dev
uv run ruff check src/ tests/ scripts/
uv run ty check src/
uv run pytest -v   # enforces >= 90% coverage gate via pytest-cov
```

## First-Class Kaggle Setup (Linked to GitHub)

1. Open [kaggle.com/code](https://www.kaggle.com/code) → **New Notebook** → **File → Import Notebook → GitHub** → `wyattowalsh/agent-resources-db` → `kaggle/agent-resources-pipeline.ipynb`.
2. Click **File → Link to GitHub**, turn **Internet** on, and enable `GITHUB_TOKEN` + `GLAMA_API_KEY` under **Add-ons → Secrets**.
3. Click **Save & Run All (Commit)**, then create the Kaggle Dataset (`agent-resources-db`) from the **Output** tab and attach it back as an **Input** for incremental SQLite DB resumption.
4. Set Kaggle's native **Schedule** to **Daily** (TTL cache refreshes registries every 24h, GitHub topics every 7d, and 404/README caches every 30d).

## Attribution & Licensing

- Pipeline code is released under the **MIT License**.
- MCP directory data includes records from [Glama](https://glama.ai). Any public view displaying Glama records must credit Glama and link each record to its `glama_url` (preserved in `silver_registry_listing.canonical_url` and `gold_agent_repo_mart.glama_urls`).
