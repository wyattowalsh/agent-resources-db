"""Builds a self-contained, syntax-validated Kaggle/Colab notebook from src/agent_resources/."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "agent_resources"
OUT = ROOT / "kaggle" / "agent-resources-pipeline.ipynb"

INTERNAL_IMPORT_RE = re.compile(r"^from \.\w+ import .*?(?:\([^)]*\)|[^\n]+)\n", re.M | re.S)


def _strip_internal_imports(code_text: str) -> str:
    cleaned = INTERNAL_IMPORT_RE.sub("", code_text)
    cleaned = re.sub(r"^from __future__ import annotations\n+", "", cleaned, flags=re.M)
    return cleaned.strip()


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

Self-contained **Bronze -> Silver -> Gold** pipeline built on **httpx**, **loguru**, **tenacity**, **tqdm**, **numpy**, **polars**, **SQLModel (SQLite WAL)**, and **Alembic**.

- **Runs anywhere:** Auto-detects **Kaggle** (`/kaggle/working`, `kaggle_secrets`, incremental DB resume from `/kaggle/input/`), **Colab** (`google.colab.userdata`), or local/CI (`os.getenv`).
- **9 Sources:** GitHub Topics/Repos, Official MCP Registry, Glama.ai, PulseMCP, Anthropic Official, OpenAI Official, `skills.sh`, `mcp.so`, and `sickn33/agentic-awesome-skills`.
- **Attribution:** Preserves canonical `glama_url` per [Glama API Data License](https://glama.ai/mcp/reference).
"""
    ),
    code_cell("1. Installs", "!pip -q install httpx curl_cffi loguru tenacity tqdm polars numpy sqlmodel alembic\n# Optional Tier-3 stealth browser (uncomment only if ENABLE_CAMOUFOX_FALLBACK=True):\n# !pip -q install 'crawlee[playwright]' 'camoufox[geoip]' nest_asyncio && python3 -m camoufox fetch"),
    code_cell("2. Runtime, Secrets & Resilient HTTP Clients", _strip_internal_imports((SRC / "clients.py").read_text())),
    code_cell("3. Medallion Schema (Bronze / Silver / Gold) + Alembic Migrations", _strip_internal_imports((SRC / "models.py").read_text()) + "\n\nalembic_cfg = init_and_upgrade_alembic()"),
    code_cell("4. GitHub Discovery, 4-Stage Pruning, Backfill & README Cache", _strip_internal_imports((SRC / "github_ingest.py").read_text())),
    code_cell("5. External Registries & Directories (8 Sources)", _strip_internal_imports((SRC / "registry_ingest.py").read_text())),
    code_cell("6. Gold Mart Builder & Auto-Taxonomy", _strip_internal_imports((SRC / "gold.py").read_text())),
    code_cell(
        "7. Run Full End-to-End Pipeline (Fault-Isolated Stages)",
        """
run_started = utcnow()
stage_errors: dict[str, str] = {}

run_stage("github_discovery_pruning", run_github_discovery_and_pruning, stage_errors, pages_per_seed=2, top_candidates=80, harvest_top_k=25, min_stars=25)
run_stage("mcp_registries", run_mcp_registries, stage_errors, official_max_pages=50, glama_max_pages=50, pulsemcp_max_pages=50)
run_stage("directories_and_skills", run_directories_and_skills, stage_errors, mcpso_max_urls=2000)
run_stage("backfill_and_readmes", run_backfill_and_readmes, stage_errors, backfill_top_n=250, readme_top_n=150)

gold_df = build_gold_marts(run_started_at=run_started, stage_errors=stage_errors)
if stage_errors:
    logger.warning(f"Completed with partial stage errors: {stage_errors}")

if gold_df.height > 0:
    print(gold_df.group_by("primary_category").len().sort("len", descending=True))
    gold_df.select(
        ["full_name", "primary_category", "stars", "stars_per_day", "fork_ratio", "is_active_90d", "registry_source_count", "has_official_listing", "total_downloads", "has_readme", "ecosystem_score"]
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
print(f"Built & syntax-validated {OUT} ({len(cells)} cells).")
