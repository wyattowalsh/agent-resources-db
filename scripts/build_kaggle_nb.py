"""Builds the razor-thin, Kaggle-native notebook that installs and executes the uv-managed package."""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "kaggle" / "agent-resources-pipeline.ipynb"


def _lines(text: str) -> list[str]:
    ls = [ln + "\n" for ln in text.strip().splitlines()]
    if ls:
        ls[-1] = ls[-1].rstrip("\n")
    return ls


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def code_cell(title: str, body: str) -> dict:
    full = f"#@title ### {title}\n{body.strip()}\n"
    py_only = "\n".join("" if ln.lstrip().startswith(("!", "%")) else ln for ln in full.splitlines())
    ast.parse(py_only)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"cellView": "code"},
        "outputs": [],
        "source": _lines(full),
    }


cells = [
    md_cell(
        """
# AI Agent Resources Medallion Pipeline (Kaggle Scheduled Notebook)

Thin, declarative Kaggle runner backed by the [`wyattowalsh/agent-resources-db`](https://github.com/wyattowalsh/agent-resources-db) `uv`-managed Python package:

- **Secrets (in Add-ons -> Secrets):**
  - Required: `GITHUB_TOKEN` and `GLAMA_API_KEY`
  - Auto-publish dataset updates: `KAGGLE_API_TOKEN` (or `KAGGLE_USERNAME` + `KAGGLE_KEY`)
  - Optional: `PULSEMCP_API_KEY` (for PulseMCP v0.1 Sub-Registry API; gracefully skipped if unset)
- **Incremental Kaggle Dataset lifecycle:** Automatically seeds `/kaggle/working/agent_resources_medallion.db` from the mounted prior dataset (or `kagglehub` fallback), runs Alembic `upgrade head`, executes fault-isolated HTTP/2 concurrent ingestion across all sources, validates with **Pandera + Pydantic v2**, checkpoints & vacuums SQLite, writes clean Kaggle Dataset artifacts, and automatically publishes a new version of `wyattowalsh/agent-resources-db` via `kagglehub.dataset_upload()` when Kaggle credentials are present.
- **Attribution:** Preserves canonical `glama_url` per the [Glama API Data License](https://glama.ai/mcp/reference).
"""
    ),
    code_cell(
        "1. Install uv-managed agent-resources-db package from GitHub",
        """
!pip -q install uv && uv pip install --system --quiet "git+https://github.com/wyattowalsh/agent-resources-db.git"
# Optional Tier-3 Crawlee + Camoufox stealth browser (uncomment only if enabling ENABLE_CAMOUFOX_FALLBACK=True):
# !uv pip install --system --quiet "agent-resources-db[stealth] @ git+https://github.com/wyattowalsh/agent-resources-db.git" && python3 -m camoufox fetch
""",
    ),
    code_cell(
        "2. Configure & Run End-to-End Medallion Pipeline",
        """
from agent_resources.models import PipelineConfig
from agent_resources.pipeline import run_pipeline

config = PipelineConfig(
    github_pages_per_seed=2,
    top_topic_candidates=80,
    harvest_top_k_topics=25,
    min_repo_stars=25,
    official_mcp_max_pages=50,
    glama_max_pages=50,
    pulsemcp_max_pages=50,
    mcpso_max_urls=2000,
    backfill_top_n=750,
    readme_top_n=150,
    publish_kaggle_dataset=True,
    publish_only_if_dq_passed=True,
)

gold_df, stage_errors = run_pipeline(config)
print(f"Pipeline complete -> {gold_df.height:,} Gold repos | Stage errors: {stage_errors or 'none'}")
""",
    ),
    code_cell(
        "3. Verify Connected Kaggle Dataset Artifacts & Preview Gold Mart",
        """
import json
import sqlite3
from pathlib import Path

from agent_resources.clients import DB_PATH, WORK_DIR

manifest = json.loads((WORK_DIR / "gold_manifest.json").read_text(encoding="utf-8"))
print(f"=== GOLD MANIFEST (pkg={manifest.get('package_version')}, schema={manifest.get('schema_version')}) ===")
print(f"Registered plugins: {len(manifest.get('registered_sources', []))} sources | {len(manifest.get('registered_metrics', []))} metrics")
print(json.dumps(manifest["data_quality"], indent=2))
print("\\n=== PREPARED KAGGLE DATASET ARTIFACTS ===")
for fname, meta in manifest["artifacts"].items():
    print(f"  {fname:<42} {meta['size_mb']:>8.3f} MB  sha256:{meta['sha256_prefix']}")

receipt_path = WORK_DIR / "publish_receipt.json"
if receipt_path.exists():
    print("\\n=== KAGGLE PUBLISH RECEIPT ===")
    print(receipt_path.read_text(encoding="utf-8"))

with sqlite3.connect(DB_PATH) as conn:
    print("\\n=== TOP CATEGORIES (SQL VIEW: v_category_summary) ===")
    for row in conn.execute("SELECT primary_category, repo_count, official_repos, active_90d_repos, avg_stars FROM v_category_summary").fetchall():
        print(row)
    print("\\n=== SOURCE COVERAGE (SQL VIEW: v_source_coverage) ===")
    for row in conn.execute("SELECT source, listing_type, listings, unique_github_repos, official_listings FROM v_source_coverage").fetchall():
        print(row)
    print("\\n=== DAILY ECOSYSTEM TREND (SQL VIEW: v_daily_ecosystem_trend) ===")
    for row in conn.execute("SELECT snapshot_date, repos_total, active_90d_repos, official_repos, listings_total, gap_repos, total_stars FROM v_daily_ecosystem_trend LIMIT 7").fetchall():
        print(row)
    print("\\n=== TOP 7D MOMENTUM MOVERS (SQL VIEW: v_repo_momentum) ===")
    for row in conn.execute("SELECT full_name, primary_category, days_observed, stars, stars_delta, rank_delta FROM v_repo_momentum LIMIT 10").fetchall():
        print(row)
    print("\\n=== PIPELINE HEALTH (SQL VIEW: v_pipeline_health) ===")
    for row in conn.execute("SELECT run_id, runtime, status, duration_s, repos_total, listings_total, dq_passed FROM v_pipeline_health LIMIT 5").fetchall():
        print(row)

if gold_df.height > 0:
    gold_df.select(
        [
            "full_name", "primary_category", "stars", "stars_delta_7d", "rank_delta_7d",
            "is_new_7d", "stars_per_day", "is_active_90d", "registry_source_count",
            "has_official_listing", "total_downloads", "has_readme", "ecosystem_score",
        ]
    ).head(25)
""",
    ),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "colab": {"provenance": [], "toc_visible": True},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
    },
    "cells": cells,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"Built & syntax-validated thin Kaggle notebook: {OUT} ({len(cells)} cells).")
