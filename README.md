<p align="center">
  <img src="assets/readme-hero.svg" alt="agent-resources-db — AI Agent Resources Medallion Lakehouse" width="100%" />
</p>

<p align="center">
  <strong>One clean, daily-updated SQLite &amp; Parquet dataset indexing the AI Agent ecosystem</strong><br />
  GitHub repositories · MCP servers · reusable <code>SKILL.md</code> skills · coding-agent plugins · 7-day momentum snapshots.
</p>

<p align="center">
  <a href="#use-the-data-in-30-seconds">Quickstart</a> &middot;
  <a href="#whats-inside-the-dataset">Dataset Files</a> &middot;
  <a href="#architecture--interactive-erds">Architecture &amp; ERDs</a> &middot;
  <a href="#run-or-extend-locally">CLI &amp; Plugins</a> &middot;
  <a href="#attribution--licensing">Attribution</a>
</p>

## Use the Data in 30 Seconds

Download the latest daily snapshot from Kaggle (`agent-resources-db`) or attach the dataset directly in a Kaggle Notebook:

```python
import polars as pl

# Top active MCP servers & AI agent repos ranked by 7-factor ecosystem score
df = pl.read_parquet("gold_agent_repo_mart.parquet")
print(
    df.filter(pl.col("is_active_90d"))
      .select(["full_name", "primary_category", "stars", "stars_delta_7d", "registry_source_count", "ecosystem_score"])
      .head(20)
)
```

Or query the sealed SQLite database directly with **13 built-in analytical views** (including `v_hidden_gems`, `v_rising_stars`, `v_category_champions`, `v_mcp_powerhouses`, and `v_repo_momentum`), or run the **3 Modular Kaggle Analytics Notebooks**:

- **[Part 1 · Ecosystem EDA & Discovery](kaggle/01-ecosystem-eda-discovery.ipynb)** — Fast CPU (~15s): Lorenz/Gini, Zipf power-law, Plotly Sunburst, Seaborn Violin/Boxen, Spearman/MWU freshness tests, Hidden Gems, Rising Newcomers, Champions & MCP Powerhouses.
- **[Part 2 · ML, Networks & Governance](kaggle/02-ml-networks-registries.ipynb)** — (~25s CPU): Silhouette-tuned K-Means + PCA archetypes, 8-registry Jaccard overlap, NetworkX PageRank topic constellation, Language/License heatmaps, pruning audit & TF-IDF bigrams.
- **[Part 3 · OSS Semantic & Omni Embeddings](kaggle/03-semantic-omni-embeddings.ipynb)** — Zero-API-key `BAAI/bge-small-en-v1.5` / FastEmbed / LSA-SVD + README & telemetry fusion, UMAP/t-SNE atlas, intra/inter-category cosine separability, semantic search, competitor radar & opt-in CLIP/SigLIP vision hook.

```sql
-- High-velocity, licensed, registry-validated hidden gems (50–5,000 stars)
SELECT full_name, primary_category, stars, stars_per_day, gem_score
FROM v_hidden_gems
LIMIT 20;
```

## What's Inside the Dataset

Every daily run passes Pandera schema validation, zero-duplicate/zero-FK-violation gates, and Glama attribution checks before publishing:

| File | Format | What It Contains |
| :--- | :--- | :--- |
| `gold_agent_repo_mart.parquet` (`.csv`) | Parquet / CSV | 1 row per active non-fork AI-agent repo: 7-factor `ecosystem_score`, multi-label category, velocity, and 7-day momentum deltas |
| `gold_registry_listings_mart.parquet` | Parquet | Monorepo-aware listing catalog across all external MCP, skill, and plugin directories joined with parent repo metrics |
| `gold_daily_repo_snapshots.parquet` | Parquet | Idempotent UTC daily per-repo time-series snapshots for longitudinal star, download, and rank tracking |
| `gold_daily_ecosystem_snapshots.parquet` | Parquet | Daily macro ecosystem rollups (total repos, active 90d share, total stars, listings, backfill gap) |
| `silver_repo_readmes.parquet` | Parquet | Cached repository `README.md` text (capped at 150 KB/repo) for RAG, search, and LLM classification |
| `agent_resources_medallion.db` | SQLite | Sealed (`DELETE` journal, `VACUUM`ed) database with 11 Medallion tables and 13 analytical SQL views |
| `schema.dbml` · `chartdb_schema.json` · `tbls_schema.json` | DBML / JSON | Zero-drift schema definitions for dbdiagram.io, ChartDB, `tbls`, and Liam ERD |

**9 Indexed Sources:** GitHub (4-stage pruned topics + Core API backfill), Official MCP Registry, [Glama](https://glama.ai), PulseMCP (credential-free via daily CC BY 4.0 [mcptoplist.com](https://mcptoplist.com) Parquet), `skills.sh`, `mcp.so`, Anthropic Official (`claude-plugins-official` & `skills`), OpenAI Official (`plugins` & legacy `skills`), and `sickn33/agentic-awesome-skills`.

## Architecture & Interactive ERDs

<p align="center">
  <img src="assets/medallion-architecture.svg" alt="Bronze, Silver, Gold Medallion Pipeline and Zero-Drift Schema Exports" width="100%" />
</p>

All schema diagrams are generated deterministically from SQLite + SQLModel docstrings (`scripts/export_schema_docs.py`) and drift-checked in CI:

| Tool | Artifact | How to Open / Use |
| :--- | :--- | :--- |
| **[Liam ERD](https://github.com/liam-hq/liam)** | [`docs/schema/schema.json`](docs/schema/schema.json) | Build an interactive React Flow ERD from `tbls` JSON (`@liam-hq/cli erd build --format tbls --input docs/schema/schema.json`) |
| **[ChartDB](https://github.com/chartdb/chartdb)** | [`docs/schema/chartdb_schema.json`](docs/schema/chartdb_schema.json) | Import into [app.chartdb.io](https://app.chartdb.io) or self-host via `docker run -p 8080:80 ghcr.io/chartdb/chartdb:latest` |
| **DBML 2.0** | [`docs/schema/schema.dbml`](docs/schema/schema.dbml) | Paste into [dbdiagram.io](https://dbdiagram.io/d) or ChartDB (includes Bronze/Silver/Gold `TableGroup`s, `indexes`, and `Note`s) |
| **[`tbls`](https://github.com/k1LoW/tbls)** | [`.tbls.yml`](.tbls.yml) + [`docs/schema/schema.json`](docs/schema/schema.json) | Run `tbls doc json://docs/schema/schema.json` or `tbls lint json://docs/schema/schema.json` |

## Run or Extend Locally

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync --python 3.12 --group dev
uv run agent-resources --list-plugins
uv run agent-resources --dry-run --only-sources official_mcp,pulsemcp,skills_sh
uv run agent-resources --discover all --limit 10
uv run agent-resources --export-schema
uv run agent-resources --sync-kaggle-meta
```

Add new data sources, Gold scoring metrics, or taxonomy rules without editing core pipeline files via `agent_resources.plugins` (or third-party `agent_resources.plugins` entry points):

```python
import numpy as np
import polars as pl
from agent_resources import MetricSpec, register_metric

@register_metric(
    MetricSpec(
        name="issue_health",
        weight=0.05,  # positive weights auto-normalize to 1.0
        output_column="issue_health_score",
        description="Maintenance ratio materialized in Gold Parquet/CSV.",
    )
)
def metric_issue_health(df: pl.DataFrame, ctx: dict[str, np.ndarray]) -> np.ndarray:
    return np.clip(1.0 - df["open_issues"].to_numpy() / np.maximum(ctx["stars"], 1.0), 0.0, 1.0)
```

<details>
<summary><strong>Kaggle Notebook Secrets, Quality Gates, 10/10 Metadata Sync &amp; Takumi Visuals</strong></summary>

- **Kaggle Secrets (`Add-ons → Secrets`):** `GITHUB_TOKEN` (public read-only PAT) and `GLAMA_API_KEY` (required); `KAGGLE_API_TOKEN` or `KAGGLE_USERNAME` + `KAGGLE_KEY` (auto-publish + metadata sync). Official MCP Registry, PulseMCP (`mcptoplist.com`), `skills.sh`, `mcp.so`, and GitHub catalog repos require zero secrets.
- **10/10 Kaggle Usability &amp; DQ Diagnostics:** Every publish stages `dataset-metadata.json` (title, subtitle, tags, MIT license, daily update frequency, 9-source provenance, file descriptions, and 100% explicit per-column schemas) plus the 2:1 Atlas cover image (`assets/dataset-cover-image.png`) and syncs via `KaggleApi.dataset_metadata_update()` with retry/backoff. Per-source volume-regression warnings (`source_regression_warnings`) surface non-blocking scraper drops in `gold_manifest.json` and the HTML dashboard.
- **Local Verification:** `uv run ruff check src/ tests/ scripts/`, `uv run ty check src/`, and `uv run pytest -q` (enforces `>= 90%` branch+line coverage).
- **Takumi README &amp; Social Cards:** HTML templates and renderer live in [`scripts/takumi/`](scripts/takumi/) (`hero-banner.html`, `render.ts`) for re-rendering raster PNG/OG cards with [Takumi](https://github.com/kane50613/takumi).

</details>

## Attribution & Licensing

- **Code:** Released under the [MIT License](LICENSE).
- **Glama:** MCP directory data includes records from [Glama](https://glama.ai). Public views displaying Glama records must credit Glama and link each record to its canonical `glama_url` (preserved in `silver_registry_listing.canonical_url` and `gold_agent_repo_mart.glama_urls`).
- **PulseMCP via mcptoplist.com:** PulseMCP directory membership is sourced from the daily [MCP Ecosystem Dataset](https://huggingface.co/datasets/BIFF-AI/mcptoplist) by [mcptoplist.com](https://mcptoplist.com) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
