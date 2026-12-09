"""Builds the comprehensive, Kaggle-native Exploratory & Advanced Analytics notebook."""
from __future__ import annotations

import ast
import json
from pathlib import Path

from agent_resources._version import __version__

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "kaggle" / "agent-resources-analytics.ipynb"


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


HERO_MD = f"""
<div style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;border-radius:14px;overflow:hidden;border:1px solid #1e293b;box-shadow:0 8px 24px rgba(15,23,42,0.14);margin-bottom:12px;">
  <div style="background:linear-gradient(135deg,#0f172a 0%,#1e293b 52%,#0f766e 100%);padding:24px 28px;color:#f8fafc;">
    <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
      <span style="background:rgba(20,184,166,0.22);border:1px solid rgba(94,234,212,0.45);color:#99f6e4;padding:3px 10px;border-radius:999px;font-size:12px;font-weight:600;">v{__version__} &middot; Schema 3.0.0</span>
      <span style="background:rgba(56,189,248,0.18);border:1px solid rgba(125,211,252,0.4);color:#bae6fd;padding:3px 10px;border-radius:999px;font-size:12px;font-weight:600;">Polars + SQLite + Plotly</span>
      <span style="background:rgba(167,139,250,0.2);border:1px solid rgba(196,181,253,0.4);color:#ddd6fe;padding:3px 10px;border-radius:999px;font-size:12px;font-weight:600;">13 SQL Views &middot; 10 Deep Analyses</span>
    </div>
    <h1 style="margin:0 0 8px 0;font-size:25px;font-weight:800;letter-spacing:-0.02em;color:#ffffff;">AI Agent Ecosystem &mdash; Deep Analytics &amp; Discovery Atlas</h1>
    <p style="margin:0;font-size:14px;line-height:1.55;color:#cbd5e1;max-width:860px;">
      Interactive analytical notebook powered by the <code>wyattowalsh/agent-resources-db</code> Medallion dataset.
      Surfaces hidden gems, breakout newcomers, category champions, MCP tool powerhouses, cross-registry overlap,
      language/license economics, topic pruning governance, backfill opportunities, and README technology signals.
    </p>
  </div>
</div>
"""

cells = [
    md_cell(HERO_MD),
    code_cell(
        "1. Environment Setup & Zero-Friction Dataset Loader (Kaggle Input / kagglehub / Local)",
        """
import html
import json
import re
import sqlite3
from pathlib import Path

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from IPython.display import HTML, display

DATASET_SLUG = "wyattowalsh/agent-resources-db"


def resolve_dataset_dir() -> Path:
    candidates = [
        Path("/kaggle/input/agent-resources-db"),
        *sorted(Path("/kaggle/input").glob("*agent-resources*")),
        Path("/kaggle/working"),
        Path("./agent-resources-out"),
        Path("../agent-resources-out"),
    ]
    for p in candidates:
        if (p / "gold_agent_repo_mart.parquet").exists() and (p / "agent_resources_medallion.db").exists():
            return p
    import kagglehub

    return Path(kagglehub.dataset_download(DATASET_SLUG))


DATA_DIR = resolve_dataset_dir()
DB_PATH = DATA_DIR / "agent_resources_medallion.db"

gold_df = pl.read_parquet(DATA_DIR / "gold_agent_repo_mart.parquet")
listings_df = (
    pl.read_parquet(DATA_DIR / "gold_registry_listings_mart.parquet")
    if (DATA_DIR / "gold_registry_listings_mart.parquet").exists()
    else pl.DataFrame()
)
gap_df = (
    pl.read_parquet(DATA_DIR / "gold_registry_gap_mart.parquet")
    if (DATA_DIR / "gold_registry_gap_mart.parquet").exists()
    else pl.DataFrame()
)
topics_df = (
    pl.read_parquet(DATA_DIR / "gold_topic_governance_mart.parquet")
    if (DATA_DIR / "gold_topic_governance_mart.parquet").exists()
    else pl.DataFrame()
)
readmes_df = (
    pl.read_parquet(DATA_DIR / "silver_repo_readmes.parquet")
    if (DATA_DIR / "silver_repo_readmes.parquet").exists()
    else pl.DataFrame()
)
eco_snaps_df = (
    pl.read_parquet(DATA_DIR / "gold_daily_ecosystem_snapshots.parquet")
    if (DATA_DIR / "gold_daily_ecosystem_snapshots.parquet").exists()
    else pl.DataFrame()
)
manifest = (
    json.loads((DATA_DIR / "gold_manifest.json").read_text(encoding="utf-8"))
    if (DATA_DIR / "gold_manifest.json").exists()
    else {}
)


def query_sql(sql: str) -> pl.DataFrame:
    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
        cur = conn.execute(sql)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
    return pl.DataFrame(rows, schema=cols, orient="row") if rows else pl.DataFrame(schema=cols)


def render_table(df: pl.DataFrame, title: str, subtitle: str = "", link_col: str = "full_name") -> None:
    if df.height == 0:
        display(HTML(f"<p style='color:#64748b;font-family:system-ui;'><i>{html.escape(title)}: no rows matched.</i></p>"))
        return
    th_s = "text-align:left;padding:8px 10px;font-size:11px;text-transform:uppercase;color:#475569;border-bottom:2px solid #e2e8f0;background:#f8fafc;"
    td_s = "padding:7px 10px;font-size:12.5px;color:#1e293b;border-bottom:1px solid #f1f5f9;"
    headers = "".join(f"<th style='{th_s}'>{html.escape(c)}</th>" for c in df.columns)
    trs = []
    for row in df.iter_rows(named=True):
        tds = []
        for col_name, val in row.items():
            if col_name == link_col and val:
                esc = html.escape(str(val))
                cell = f"<a href='https://github.com/{esc}' target='_blank' style='color:#0f766e;font-weight:700;text-decoration:none;'>{esc}</a>"
            elif isinstance(val, float):
                cell = f"{val:,.3f}" if abs(val) < 10 else f"{val:,.1f}"
            elif isinstance(val, bool):
                cell = "Yes" if val else "No"
            elif isinstance(val, int):
                cell = f"{val:,}"
            else:
                cell = html.escape(str(val if val is not None else "—"))
            tds.append(f"<td style='{td_s}'>{cell}</td>")
        trs.append(f"<tr>{''.join(tds)}</tr>")
    card = (
        "<div style='font-family:system-ui,sans-serif;background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:14px 16px;margin:10px 0;'>"
        f"<div style='display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;margin-bottom:8px;'>"
        f"<h3 style='margin:0;font-size:15px;color:#0f172a;'>{html.escape(title)}</h3>"
        f"<span style='font-size:12px;color:#64748b;'>{html.escape(subtitle)}</span></div>"
        f"<div style='overflow-x:auto;'><table style='width:100%;border-collapse:collapse;'><thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(trs)}</tbody></table></div></div>"
    )
    display(HTML(card))


print(f"Loaded dataset from: {DATA_DIR}")
print(
    f"Gold repos: {gold_df.height:,} | Listings: {listings_df.height:,} | "
    f"Gap repos: {gap_df.height:,} | Topics: {topics_df.height:,} | READMEs: {readmes_df.height:,}"
)
""",
    ),
    code_cell(
        "2. Executive KPI Scorecard & Star Concentration (Gini Coefficient)",
        """
stars_arr = np.sort(gold_df["stars"].to_numpy().astype(np.float64))
n = stars_arr.size
gini = float((2.0 * np.sum(np.arange(1, n + 1) * stars_arr) / (n * np.sum(stars_arr))) - (n + 1) / n) if n and np.sum(stars_arr) > 0 else 0.0
top1_share = float(np.sum(stars_arr[int(n * 0.99):]) / max(np.sum(stars_arr), 1.0)) * 100.0
top10_share = float(np.sum(stars_arr[int(n * 0.90):]) / max(np.sum(stars_arr), 1.0)) * 100.0
active_90d = int(gold_df.filter(pl.col("is_active_90d")).height)
official_n = int(gold_df.filter(pl.col("has_official_listing")).height)

cards = [
    ("Gold Repositories", f"{gold_df.height:,}", f"Snapshot {manifest.get('snapshot_date', 'live')}", "#0f766e"),
    ("Total GitHub Stars", f"{int(stars_arr.sum()):,}", f"Median {int(np.median(stars_arr)):,} ★", "#0284c7"),
    ("Active (90d)", f"{100 * active_90d / max(gold_df.height, 1):.1f}%", f"{active_90d:,} recently pushed", "#059669"),
    ("Official Listed", f"{official_n:,}", f"{listings_df.height:,} external listings", "#7c3aed"),
    ("Star Gini Index", f"{gini:.3f}", f"Top 1% hold {top1_share:.1f}% · Top 10% hold {top10_share:.1f}%", "#d97706"),
]
kpi_html = "".join(
    f"<div style='flex:1 1 160px;background:#fff;border:1px solid #e2e8f0;border-top:3px solid {c};border-radius:10px;padding:12px 14px;'>"
    f"<div style='font-size:11px;text-transform:uppercase;color:#64748b;font-weight:700;'>{k}</div>"
    f"<div style='font-size:22px;font-weight:800;color:#0f172a;margin:4px 0 2px 0;'>{v}</div>"
    f"<div style='font-size:11px;color:#64748b;'>{sub}</div></div>"
    for k, v, sub, c in cards
)
display(HTML(f"<div style='font-family:system-ui,sans-serif;display:flex;flex-wrap:wrap;gap:10px;margin:8px 0;'>{kpi_html}</div>"))

cat_df = query_sql("SELECT * FROM v_category_summary")
fig = px.bar(
    cat_df.to_pandas(),
    x="repo_count",
    y="primary_category",
    orientation="h",
    color="avg_stars",
    color_continuous_scale="Tealgrn",
    text="repo_count",
    title="AI Agent Ecosystem Taxonomy — Repositories & Average Stars by Category",
    labels={"repo_count": "Repositories", "primary_category": "Category", "avg_stars": "Avg Stars"},
)
fig.update_layout(yaxis={"categoryorder": "total ascending"}, template="plotly_white", height=430)
fig.show()
""",
    ),
    code_cell(
        "3. Hidden Gems Discovery (SQL View: v_hidden_gems)",
        """
gems_df = query_sql("SELECT * FROM v_hidden_gems LIMIT 50")
if gems_df.height > 0:
    fig = px.scatter(
        gems_df.to_pandas(),
        x="stars",
        y="stars_per_day",
        size="gem_score",
        color="primary_category",
        hover_name="full_name",
        hover_data=["language", "license_spdx", "fork_ratio", "registry_source_count", "gem_score"],
        log_x=True,
        title="Hidden Gems Map — Active Licensed Repos (50–5,000 ★) by Star Velocity & Gem Score",
        labels={"stars": "GitHub Stars (log scale)", "stars_per_day": "Damped Star Velocity (★/day)"},
    )
    fig.update_layout(template="plotly_white", height=470)
    fig.show()

render_table(
    gems_df.head(20).select(["full_name", "primary_category", "stars", "stars_per_day", "fork_ratio", "registry_source_count", "language", "gem_score"]),
    "Top 20 Hidden Gems",
    "v_hidden_gems · High velocity, strong fork ratio & external registry validation",
)
""",
    ),
    code_cell(
        "4. Breakout Newcomers (<=180 Days Old · SQL View: v_rising_stars)",
        """
rising_df = query_sql("SELECT * FROM v_rising_stars LIMIT 40")
if rising_df.height > 0:
    fig = px.scatter(
        rising_df.to_pandas(),
        x="age_days",
        y="stars_per_day",
        size="stars",
        color="primary_category",
        hover_name="full_name",
        hover_data=["stars", "language", "registry_source_count", "has_official_listing"],
        title="Breakout Newcomers (<=180 Days) — Age vs. Damped Star Velocity",
        labels={"age_days": "Repository Age (days)", "stars_per_day": "Stars / Day"},
    )
    fig.update_layout(template="plotly_white", height=450)
    fig.show()

render_table(
    rising_df.head(20).select(["full_name", "primary_category", "age_days", "stars", "stars_per_day", "language", "registry_source_count", "has_official_listing"]),
    "Top 20 Rising Newcomers (<=180d)",
    "v_rising_stars · Ranked by Bayesian-damped stars/day",
)
""",
    ),
    code_cell(
        "5. Category Champions (Top 3 per Taxonomy Bucket · v_category_champions)",
        """
champs_df = query_sql("SELECT * FROM v_category_champions")
render_table(
    champs_df.select(["primary_category", "category_rank", "full_name", "stars", "stars_per_day", "registry_source_count", "has_official_listing", "ecosystem_score"]),
    "Category Champions (Top 3 per Category)",
    "v_category_champions · Ranked by 7-factor composite ecosystem_score",
)
""",
    ),
    code_cell(
        "6. MCP Server Powerhouses & Distribution Registries (v_mcp_powerhouses)",
        """
mcp_df = query_sql("SELECT * FROM v_mcp_powerhouses LIMIT 30")
render_table(
    mcp_df.head(20).select(["full_name", "stars", "total_tools", "total_remotes", "registry_source_count", "has_official_listing", "total_downloads", "language"]),
    "Top 20 MCP Server Powerhouses",
    "v_mcp_powerhouses · Ranked by introspected tools, remote endpoints & cross-registry adoption",
)

if listings_df.height > 0 and "package_registry" in listings_df.columns:
    pkg_df = (
        listings_df.filter(pl.col("package_registry") != "")
        .group_by("package_registry")
        .agg(pl.len().alias("packages"), pl.col("downloads").sum().alias("total_downloads"))
        .sort("packages", descending=True)
        .head(10)
    )
    if pkg_df.height > 0:
        fig = px.bar(
            pkg_df.to_pandas(),
            x="package_registry",
            y="packages",
            color="packages",
            color_continuous_scale="Purples",
            text="packages",
            title="MCP & Agent Package Distribution Ecosystems (npm, PyPI, OCI, etc.)",
            labels={"package_registry": "Package Registry", "packages": "Listed Packages"},
        )
        fig.update_layout(template="plotly_white", showlegend=False, height=380)
        fig.show()
""",
    ),
    code_cell(
        "7. Multi-Registry Coverage & Pairwise Jaccard Overlap Matrix",
        """
src_cov_df = query_sql("SELECT * FROM v_source_coverage")
render_table(src_cov_df, "External Directory Coverage", "v_source_coverage · All 8 external MCP, skill & plugin registries", link_col="")

if listings_df.height > 0:
    by_src = (
        listings_df.filter(pl.col("github_full_name_lower") != "")
        .group_by("source")
        .agg(pl.col("github_full_name_lower").unique().alias("repos"))
    )
    src_sets = {r["source"]: set(r["repos"]) for r in by_src.iter_rows(named=True)}
    src_names = sorted(src_sets.keys())
    if len(src_names) >= 2:
        mat = np.zeros((len(src_names), len(src_names)), dtype=float)
        for i, s1 in enumerate(src_names):
            for j, s2 in enumerate(src_names):
                u = len(src_sets[s1] | src_sets[s2])
                mat[i, j] = (len(src_sets[s1] & src_sets[s2]) / u) if u else 0.0
        fig = go.Figure(
            data=go.Heatmap(
                z=np.round(mat * 100, 1),
                x=src_names,
                y=src_names,
                colorscale="Teal",
                text=np.round(mat * 100, 1),
                texttemplate="%{text}%",
                colorbar={"title": "Jaccard %"},
            )
        )
        fig.update_layout(
            title="Cross-Registry GitHub Repo Overlap (Pairwise Jaccard Similarity %)",
            template="plotly_white",
            height=460,
        )
        fig.show()
""",
    ),
    code_cell(
        "8. Programming Language × Category Heatmap, Licenses & Freshness Curve",
        """
top_langs = (
    gold_df.filter(pl.col("language") != "")
    .group_by("language")
    .len()
    .sort("len", descending=True)
    .head(8)["language"]
    .to_list()
)
if top_langs:
    ct = (
        gold_df.filter(pl.col("language").is_in(top_langs))
        .group_by(["primary_category", "language"])
        .len()
        .pivot(on="language", index="primary_category", values="len")
        .fill_null(0)
    )
    pdf = ct.to_pandas().set_index("primary_category")
    fig = px.imshow(
        pdf,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto",
        title="Language × Category Concentration Matrix (Top 8 Languages)",
    )
    fig.update_layout(template="plotly_white", height=430)
    fig.show()

lic_df = (
    gold_df.filter((pl.col("license_spdx") != "") & (pl.col("license_spdx") != "NOASSERTION"))
    .group_by("license_spdx")
    .len()
    .sort("len", descending=True)
    .head(10)
)
if lic_df.height > 0:
    fig_lic = px.bar(
        lic_df.to_pandas(),
        x="license_spdx",
        y="len",
        text="len",
        color="len",
        color_continuous_scale="Viridis",
        title="Top 10 Open-Source Licenses Across AI Agent Repositories",
        labels={"license_spdx": "SPDX License", "len": "Repositories"},
    )
    fig_lic.update_layout(template="plotly_white", showlegend=False, height=370)
    fig_lic.show()
""",
    ),
    code_cell(
        "9. Longitudinal Snapshots, 7-Day Momentum & Backfill Gap Opportunities",
        """
eco_df = query_sql("SELECT * FROM v_daily_ecosystem_trend")
if eco_df.height >= 2:
    fig = px.line(
        eco_df.sort("snapshot_date").to_pandas(),
        x="snapshot_date",
        y=["repos_total", "active_90d_repos", "official_repos"],
        markers=True,
        title="Daily Ecosystem Growth Trajectory (UTC Snapshots)",
        labels={"value": "Repositories", "snapshot_date": "UTC Date", "variable": "Metric"},
    )
    fig.update_layout(template="plotly_white", height=380)
    fig.show()
    mom_df = query_sql("SELECT * FROM v_repo_momentum WHERE days_observed >= 2 LIMIT 20")
    render_table(
        mom_df.select(["full_name", "primary_category", "days_observed", "stars", "stars_delta", "rank_delta", "score_delta"]),
        "Top 20 7-Day Momentum Movers",
        "v_repo_momentum · Multi-day star and rank velocity",
    )
else:
    display(HTML(
        "<div style='font-family:system-ui;padding:12px 16px;background:#f8fafc;border:1px dashed #cbd5e1;border-radius:10px;color:#475569;'>"
        f"<b>Day 1 Longitudinal Baseline Captured ({manifest.get('snapshot_date', 'today')}):</b> "
        "Multi-day star trajectories and 7-day momentum charts activate automatically as daily Kaggle refreshes accumulate.</div>"
    ))

if gap_df.height > 0:
    render_table(
        gap_df.head(20).select(["github_full_name_lower", "registry_source_count", "total_listings", "has_official_listing", "max_registry_stars", "total_downloads"]),
        "Top 20 High-Priority Registry Gap Repos (Next Backfill Queue)",
        "gold_registry_gap_mart · High-signal GitHub repos listed in registries, awaiting Core API metadata backfill",
        link_col="github_full_name_lower",
    )
""",
    ),
    code_cell(
        "10. Topic Governance Funnel & README Technology Signal Mining",
        """
if topics_df.height > 0:
    gov_df = (
        topics_df.with_columns(
            pl.when(pl.col("prune_reason") == "").then(pl.col("status")).otherwise(pl.col("prune_reason").str.split(":").list.first()).alias("stage_bucket")
        )
        .group_by(["status", "stage_bucket"])
        .len()
        .sort("len", descending=True)
    )
    fig_gov = px.bar(
        gov_df.to_pandas(),
        x="stage_bucket",
        y="len",
        color="status",
        text="len",
        title="4-Stage GitHub Topic Pruning Governance Breakdown",
        labels={"stage_bucket": "Governance Bucket", "len": "Topics"},
    )
    fig_gov.update_layout(template="plotly_white", height=370)
    fig_gov.show()

if readmes_df.height > 0 and "readme_text" in readmes_df.columns:
    tech_patterns = {
        "MCP": r"\\bmcp\\b|model context protocol",
        "Claude / Anthropic": r"\\bclaude\\b|\\banthropic\\b",
        "OpenAI / GPT": r"\\bopenai\\b|\\bgpt-?4|\\bcodex\\b",
        "Gemini / Google": r"\\bgemini\\b",
        "Docker": r"\\bdocker\\b",
        "TypeScript / Node": r"\\btypescript\\b|\\bnpm\\b|\\bnpx\\b",
        "Python / uv": r"\\bpython\\b|\\buvx?\\b|\\bpip\\b",
        "Playwright / Browser": r"\\bplaywright\\b|\\bpuppeteer\\b|\\bbrowser\\b",
        "LangChain / LangGraph": r"\\blangchain\\b|\\blanggraph\\b",
        "SQLite / Postgres": r"\\bsqlite\\b|\\bpostgres",
        "RAG / Vector DB": r"\\brag\\b|vector\\s*db|embeddings",
        "A2A Protocol": r"\\ba2a\\b|agent2agent",
    }
    texts = readmes_df["readme_text"].fill_null("").to_list()
    rows = []
    for label, pat in tech_patterns.items():
        rx = re.compile(pat, re.IGNORECASE)
        hits = sum(1 for t in texts if rx.search(t))
        rows.append({"technology": label, "repos_mentioning": hits, "share_pct": round(100.0 * hits / max(len(texts), 1), 1)})
    sig_df = pl.DataFrame(rows).sort("repos_mentioning", descending=True)
    fig_sig = px.bar(
        sig_df.to_pandas(),
        x="share_pct",
        y="technology",
        orientation="h",
        text="share_pct",
        color="share_pct",
        color_continuous_scale="Teal",
        title=f"Technology Stack Signal Across Top {len(texts):,} Cached READMEs (% Mentioning)",
        labels={"share_pct": "% of Cached READMEs", "technology": "Technology / Ecosystem"},
    )
    fig_sig.update_layout(yaxis={"categoryorder": "total ascending"}, template="plotly_white", showlegend=False, height=420)
    fig_sig.show()

display(HTML(
    "<div style='font-family:system-ui;margin-top:12px;padding:10px 14px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;font-size:12px;color:#64748b;'>"
    "<b>Attribution:</b> Dataset includes records from <a href='https://glama.ai/mcp/reference' target='_blank' style='color:#0f766e;font-weight:600;'>Glama</a> "
    "(canonical <code>glama_url</code> preserved) and the <a href='https://mcptoplist.com' target='_blank' style='color:#0f766e;font-weight:600;'>mcptoplist.com</a> "
    "MCP Ecosystem Dataset (CC BY 4.0, PulseMCP index).</div>"
))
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
print(f"Built & syntax-validated analytics Kaggle notebook: {OUT} ({len(cells)} cells).")
