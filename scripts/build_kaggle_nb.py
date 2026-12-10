"""Builds the styled, Kaggle-native notebook that installs and executes the uv-managed package."""
from __future__ import annotations

import ast
import json
from pathlib import Path

from agent_resources._version import __version__
from agent_resources.display import render_hero_html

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
    md_cell(render_hero_html(version=__version__, schema_version="3.0.0")),
    code_cell(
        "1. Install uv-managed agent-resources-db package & kaggle>=2.2.0 from GitHub",
        """
!pip -q install uv && uv pip install --system --quiet "kaggle>=2.2.0" "git+https://github.com/wyattowalsh/agent-resources-db.git"
# Optional Tier-3 Crawlee + Camoufox stealth browser (uncomment only if enabling ENABLE_CAMOUFOX_FALLBACK=True):
# !uv pip install --system --quiet "agent-resources-db[stealth] @ git+https://github.com/wyattowalsh/agent-resources-db.git" && python3 -m camoufox fetch
""",
    ),
    code_cell(
        "2. Configure & Run End-to-End Medallion Pipeline",
        """
from IPython.display import HTML, display

from agent_resources._version import __version__
from agent_resources.display import render_install_banner_html, render_pipeline_status_html
from agent_resources.models import PipelineConfig
from agent_resources.pipeline import run_pipeline

display(HTML(render_install_banner_html(__version__)))

config = PipelineConfig(
    github_pages_per_seed=2,
    top_topic_candidates=80,
    harvest_top_k_topics=25,
    min_repo_stars=25,
    official_mcp_max_pages=50,
    glama_max_pages=50,
    pulsemcp_max_pages=None,
    mcpso_max_urls=2000,
    backfill_top_n=750,
    readme_top_n=150,
    publish_kaggle_dataset=True,
    publish_only_if_dq_passed=True,
)

gold_df, stage_errors = run_pipeline(config)
display(HTML(render_pipeline_status_html(gold_df.height, stage_errors)))
""",
    ),
    code_cell(
        "3. Interactive Medallion Verification Dashboard & Top-50 Leaderboard",
        """
from IPython.display import HTML, display

from agent_resources.display import render_dashboard_html

display(HTML(render_dashboard_html(gold_df, top_n=50)))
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
print(f"Built & syntax-validated styled Kaggle notebook: {OUT} ({len(cells)} cells).")
