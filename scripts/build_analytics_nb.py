"""Builds the 3 semantically modular Kaggle Deep Analytics notebooks:
  1. kaggle/01-ecosystem-eda-discovery.ipynb   — Fast CPU EDA, Statistical Tests & Discovery Atlas
  2. kaggle/02-ml-networks-registries.ipynb    — Silhouette-Tuned ML Archetypes, Registry Jaccard, Topic Networks & NLP
  3. kaggle/03-semantic-omni-embeddings.ipynb  — Zero-API-Key OSS Semantic & Omni-Modal Embeddings, Vector Search & Radar
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

from agent_resources._version import __version__

ROOT = Path(__file__).resolve().parent.parent
KAGGLE_DIR = ROOT / "kaggle"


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


def _hero_html(
    *,
    part_num: int,
    part_label: str,
    title: str,
    subtitle: str,
    accent: str,
    pills: list[tuple[str, str, str, str]],
    cards: list[tuple[str, str, str]],
) -> str:
    pill_html = "\n      ".join(
        f'<span style="background:{bg};border:1px solid {bd};color:{fg};padding:3px 11px;border-radius:999px;font-size:12px;font-weight:700;">{txt}</span>'
        for txt, bg, bd, fg in pills
    )
    series_items = [
        (1, "Part 1 · EDA &amp; Discovery", "01-ecosystem-eda-discovery.ipynb"),
        (2, "Part 2 · ML, Networks &amp; Registries", "02-ml-networks-registries.ipynb"),
        (3, "Part 3 · OSS Semantic &amp; Omni Embeddings", "03-semantic-omni-embeddings.ipynb"),
    ]
    nav_pills = []
    for idx, label, fname in series_items:
        if idx == part_num:
            nav_pills.append(
                f'<span style="background:{accent};color:#ffffff;padding:5px 12px;border-radius:8px;font-size:12px;font-weight:800;">&#9679; {label}</span>'
            )
        else:
            nav_pills.append(
                f'<a href="{fname}" style="background:rgba(255,255,255,0.10);color:#e2e8f0;border:1px solid rgba(255,255,255,0.22);text-decoration:none;padding:5px 12px;border-radius:8px;font-size:12px;font-weight:600;">{label} &rarr;</a>'
            )
    nav_html = "\n      ".join(nav_pills)
    card_html = "\n    ".join(
        f'<div style="background:#fff;border:1px solid #e2e8f0;border-left:3px solid {c_acc};border-radius:10px;padding:10px 12px;">'
        f'<div style="font-size:11px;font-weight:800;text-transform:uppercase;color:{c_acc};letter-spacing:0.05em;">{c_title}</div>'
        f'<div style="font-size:12px;color:#475569;margin-top:3px;">{c_desc}</div></div>'
        for c_title, c_desc, c_acc in cards
    )
    return f"""
<div style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;border-radius:16px;overflow:hidden;border:1px solid #1e293b;box-shadow:0 12px 32px rgba(15,23,42,0.18);margin-bottom:14px;">
  <div style="height:4px;background:linear-gradient(90deg,{accent} 0%,#38bdf8 50%,#818cf8 100%);"></div>
  <div style="background:linear-gradient(135deg,#090d16 0%,#0f172a 55%,#0f3d3e 100%);padding:26px 30px;color:#f8fafc;">
    <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:12px;">
      <span style="background:rgba(20,184,166,0.22);border:1px solid rgba(94,234,212,0.45);color:#99f6e4;padding:3px 11px;border-radius:999px;font-size:12px;font-weight:700;">{part_label} &middot; v{__version__}</span>
      {pill_html}
    </div>
    <h1 style="margin:0 0 8px 0;font-size:25px;font-weight:800;letter-spacing:-0.025em;color:#ffffff;">{title}</h1>
    <p style="margin:0 0 14px 0;font-size:14px;line-height:1.6;color:#cbd5e1;max-width:920px;">{subtitle}</p>
    <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
      {nav_html}
    </div>
  </div>
  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px;padding:14px 20px;background:#f8fafc;border-top:1px solid #e2e8f0;color:#0f172a;">
    {card_html}
  </div>
</div>
"""


SHARED_SETUP_BODY = """
import html
import json
import re
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import polars as pl
import seaborn as sns
from IPython.display import HTML, display
from scipy import stats

# Unified Atlas Visual Design System (Plotly + Seaborn + Matplotlib)
ATLAS_PALETTE = ["#0f766e", "#0284c7", "#7c3aed", "#d97706", "#059669", "#e11d48", "#4f46e5", "#0891b2"]
pio.templates["agent_atlas"] = go.layout.Template(
    layout=go.Layout(
        font={"family": "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif", "color": "#0f172a", "size": 12.5},
        title={"font": {"size": 16, "color": "#0f172a"}, "x": 0.01, "xanchor": "left"},
        colorway=ATLAS_PALETTE,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        xaxis={"gridcolor": "#e2e8f0", "linecolor": "#cbd5e1", "zerolinecolor": "#cbd5e1"},
        yaxis={"gridcolor": "#e2e8f0", "linecolor": "#cbd5e1", "zerolinecolor": "#cbd5e1"},
        hoverlabel={"bgcolor": "#0f172a", "bordercolor": "#14b8a6", "font": {"color": "#f8fafc", "size": 12}},
        margin={"t": 58, "l": 52, "r": 24, "b": 48},
    )
)
pio.templates.default = "agent_atlas"

sns.set_theme(style="whitegrid", context="notebook", palette=ATLAS_PALETTE)
plt.rcParams.update(
    {
        "figure.dpi": 125,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#cbd5e1",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 12.5,
        "axes.titlepad": 10,
        "axes.labelweight": "semibold",
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.alpha": 0.75,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#e2e8f0",
    }
)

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


def render_section(num: str, title: str, subtitle: str, accent: str = "#0f766e") -> None:
    display(
        HTML(
            f"<div style='font-family:Inter,-apple-system,system-ui,sans-serif;margin:18px 0 10px 0;"
            f"padding:10px 14px;background:#f8fafc;border:1px solid #e2e8f0;border-left:4px solid {accent};border-radius:10px;'>"
            f"<div style='font-size:11px;font-weight:800;text-transform:uppercase;letter-spacing:0.06em;color:{accent};'>Module {html.escape(num)}</div>"
            f"<div style='font-size:16px;font-weight:800;color:#0f172a;margin-top:2px;'>{html.escape(title)}</div>"
            f"<div style='font-size:12.5px;color:#475569;margin-top:2px;'>{html.escape(subtitle)}</div></div>"
        )
    )


def render_table(df: pl.DataFrame, title: str, subtitle: str = "", link_col: str | tuple[str, ...] = "full_name") -> None:
    if df.height == 0:
        display(HTML(f"<p style='color:#64748b;font-family:system-ui;'><i>{html.escape(title)}: no rows matched.</i></p>"))
        return
    link_cols = (link_col,) if isinstance(link_col, str) else tuple(link_col)
    th_s = "text-align:left;padding:9px 11px;font-size:11px;text-transform:uppercase;letter-spacing:0.04em;color:#475569;border-bottom:2px solid #e2e8f0;background:#f8fafc;"
    td_s = "padding:8px 11px;font-size:12.5px;color:#1e293b;border-bottom:1px solid #f1f5f9;"
    headers = "".join(f"<th style='{th_s}'>{html.escape(c)}</th>" for c in df.columns)
    trs = []
    for idx, row in enumerate(df.iter_rows(named=True)):
        row_bg = "#ffffff" if idx % 2 == 0 else "#f8fafc"
        tds = []
        for col_name, val in row.items():
            align = ""
            if col_name in link_cols and val:
                esc = html.escape(str(val))
                cell = f"<a href='https://github.com/{esc}' target='_blank' rel='noopener noreferrer' style='color:#0f766e;font-weight:700;text-decoration:none;'>{esc}</a>"
            elif col_name in ("primary_category", "nearest_centroid", "category_a", "cluster") and val:
                cell = f"<span style='display:inline-block;background:#f0fdfa;color:#0f766e;border:1px solid #ccfbf1;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;white-space:nowrap;'>{html.escape(str(val))}</span>"
            elif isinstance(val, bool):
                bg, fg, lbl = ("#dcfce7", "#166534", "Yes") if val else ("#f1f5f9", "#475569", "No")
                cell = f"<span style='background:{bg};color:{fg};padding:2px 7px;border-radius:999px;font-size:11px;font-weight:700;'>{lbl}</span>"
            elif isinstance(val, float):
                align = "text-align:right;font-variant-numeric:tabular-nums;"
                cell = f"{val:,.3f}" if abs(val) < 10 else f"{val:,.1f}"
            elif isinstance(val, int):
                align = "text-align:right;font-variant-numeric:tabular-nums;font-weight:600;"
                cell = f"{val:,}"
            else:
                cell = html.escape(str(val if val is not None else "—"))
            tds.append(f"<td style='{td_s}{align}'>{cell}</td>")
        trs.append(f"<tr style='background:{row_bg};'>{''.join(tds)}</tr>")
    card = (
        "<style>.ardb_tbl tbody tr:hover{background:#f0fdfa !important;transition:background 0.12s ease;}</style>"
        "<div style='font-family:Inter,-apple-system,system-ui,sans-serif;background:#fff;border:1px solid #e2e8f0;border-top:3px solid #0f766e;border-radius:12px;padding:15px 18px;margin:12px 0;box-shadow:0 2px 8px rgba(15,23,42,0.04);'>"
        f"<div style='display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:6px;margin-bottom:10px;'>"
        f"<h3 style='margin:0;font-size:15px;font-weight:800;color:#0f172a;'>{html.escape(title)}</h3>"
        f"<span style='font-size:12px;color:#64748b;'>{html.escape(subtitle)}</span></div>"
        f"<div style='overflow-x:auto;'><table class='ardb_tbl' style='width:100%;border-collapse:collapse;'><thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(trs)}</tbody></table></div></div>"
    )
    display(HTML(card))


print(f"Loaded dataset from: {DATA_DIR}")
print(
    f"Gold repos: {gold_df.height:,} | Listings: {listings_df.height:,} | "
    f"Gap repos: {gap_df.height:,} | Topics: {topics_df.height:,} | READMEs: {readmes_df.height:,}"
)
"""

ATTRIBUTION_SNIPPET = """
display(HTML(
    "<div style='font-family:system-ui;margin-top:12px;padding:10px 14px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;font-size:12px;color:#64748b;'>"
    "<b>Attribution:</b> Dataset includes records from <a href='https://glama.ai/mcp/reference' target='_blank' rel='noopener noreferrer' style='color:#0f766e;font-weight:600;'>Glama</a> "
    "(canonical <code>glama_url</code> preserved) and the <a href='https://mcptoplist.com' target='_blank' rel='noopener noreferrer' style='color:#0f766e;font-weight:600;'>mcptoplist.com</a> "
    "MCP Ecosystem Dataset (CC BY 4.0, PulseMCP index).</div>"
))
"""


# =============================================================================
# NOTEBOOK 1: Ecosystem EDA, Statistical Tests & Discovery Atlas (Fast CPU)
# =============================================================================
NB1_CELLS = [
    md_cell(
        _hero_html(
            part_num=1,
            part_label="Part 1 of 3 · Fast CPU EDA",
            title="AI Agent Ecosystem — EDA, Statistical Tests &amp; Discovery Atlas",
            subtitle=(
                "Fast, zero-ML-install exploratory and statistical atlas of <code>wyattowalsh/agent-resources-db</code>. "
                "Covers Lorenz/Gini concentration, Zipf power-law scaling, taxonomy sunbursts, Seaborn distributions, "
                "Mann-Whitney U freshness tests, Hidden Gems, Rising Newcomers, Category Champions, and MCP Powerhouses. "
                "Continue to <b>Part 2</b> (ML, Networks &amp; Registries) and <b>Part 3</b> (OSS Semantic &amp; Omni Embeddings)."
            ),
            accent="#14b8a6",
            pills=[
                ("Plotly · Seaborn · Matplotlib", "rgba(56,189,248,0.18)", "rgba(125,211,252,0.4)", "#bae6fd"),
                ("SciPy · Polars · SQLite Views", "rgba(167,139,250,0.2)", "rgba(196,181,253,0.4)", "#ddd6fe"),
                ("~15s CPU Runtime", "rgba(16,185,129,0.2)", "rgba(110,231,183,0.4)", "#a7f3d0"),
            ],
            cards=[
                ("Modules 1–3 · Structure &amp; Inequality", "KPIs, Lorenz/Gini curve, Zipf fit, Sunburst, Violin &amp; Boxen plots", "#0f766e"),
                ("Module 4 · Statistical Inference", "Spearman rank correlation matrix &amp; Official vs. Community ECDF + MWU", "#0284c7"),
                ("Modules 5–7 · Discovery Views", "Hidden Gems, Rising Newcomers (&le;180d), Champions &amp; MCP Powerhouses", "#7c3aed"),
            ],
        )
    ),
    code_cell("1. Environment Setup, Unified Atlas Theme & Zero-Friction Dataset Loader", SHARED_SETUP_BODY),
    code_cell(
        "2. Executive KPI Scorecard, Lorenz Inequality Curve & Zipf Power-Law Fit (Matplotlib + SciPy)",
        """
render_section("02", "Ecosystem Scale, Star Inequality & Power-Law Scaling", "Lorenz/Gini concentration and log-log Zipf rank-size regression", "#0f766e")

_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
stars_arr = np.sort(gold_df["stars"].to_numpy().astype(np.float64))
n = stars_arr.size
cum_pop = np.linspace(0.0, 1.0, n + 1)
cum_stars = np.concatenate(([0.0], np.cumsum(stars_arr) / max(np.sum(stars_arr), 1.0)))
gini = float(1.0 - 2.0 * _trapz(cum_stars, cum_pop)) if (n and _trapz is not None) else 0.0
top1_share = float(np.sum(stars_arr[int(n * 0.99):]) / max(np.sum(stars_arr), 1.0)) * 100.0
top10_share = float(np.sum(stars_arr[int(n * 0.90):]) / max(np.sum(stars_arr), 1.0)) * 100.0
active_90d = int(gold_df.filter(pl.col("is_active_90d")).height)
official_n = int(gold_df.filter(pl.col("has_official_listing")).height)

cards = [
    ("Gold Repositories", f"{gold_df.height:,}", f"Snapshot {manifest.get('snapshot_date', 'live')}", "#0f766e"),
    ("Total GitHub Stars", f"{int(stars_arr.sum()):,}", f"Median {int(np.median(stars_arr)) if n else 0:,} ★", "#0284c7"),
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

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
ax1.plot(cum_pop * 100, cum_stars * 100, color="#0f766e", lw=2.5, label=f"Observed (Gini = {gini:.3f})")
ax1.plot([0, 100], [0, 100], "--", color="#94a3b8", lw=1.4, label="Perfect Equality")
ax1.fill_between(cum_pop * 100, cum_stars * 100, cum_pop * 100, color="#14b8a6", alpha=0.14)
ax1.set_title("Star Concentration — Lorenz Curve")
ax1.set_xlabel("Cumulative % of Repositories (sorted ascending)")
ax1.set_ylabel("Cumulative % of Total Stars")
ax1.legend(frameon=True)

pos_stars = np.sort(stars_arr[stars_arr > 0])[::-1]
if pos_stars.size >= 2:
    ranks = np.arange(1, pos_stars.size + 1, dtype=np.float64)
    lr = stats.linregress(np.log10(ranks), np.log10(pos_stars))
    ax2.scatter(ranks, pos_stars, s=10, alpha=0.35, color="#0284c7", label="Repositories")
    ax2.plot(ranks, 10 ** (lr.intercept + lr.slope * np.log10(ranks)), color="#dc2626", lw=2.2, label=f"Power-law fit (α = {-lr.slope:.2f}, R² = {lr.rvalue**2:.3f})")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_title("Zipf Rank-Size Distribution (Log-Log)")
    ax2.set_xlabel("Repository Rank (log10)")
    ax2.set_ylabel("GitHub Stars (log10)")
    ax2.legend(frameon=True)
else:
    ax2.text(0.5, 0.5, "Insufficient starred repos for Zipf fit", ha="center", va="center", color="#64748b")
    ax2.axis("off")

plt.tight_layout()
plt.show()
""",
    ),
    code_cell(
        "3. Taxonomy Distribution — Interactive Sunburst (Plotly) & Star Velocity Distributions (Seaborn)",
        """
render_section("03", "Taxonomy Hierarchy & Category Star/Velocity Distributions", "Plotly Sunburst paired with Seaborn Violin + Boxen plots", "#0284c7")

sun_df = (
    gold_df.with_columns(
        pl.when(pl.col("language") == "").then(pl.lit("Other")).otherwise(pl.col("language")).alias("lang_clean")
    )
    .group_by(["primary_category", "lang_clean"])
    .agg(pl.len().alias("repos"), pl.col("stars").sum().alias("total_stars"))
    .filter(pl.col("repos") >= 3)
)
if sun_df.height > 0:
    fig_sun = px.sunburst(
        sun_df.to_pandas(),
        path=["primary_category", "lang_clean"],
        values="repos",
        color="total_stars",
        color_continuous_scale="Tealgrn",
        title="Interactive Ecosystem Sunburst — Category → Primary Language (sized by repos, colored by stars)",
    )
    fig_sun.update_layout(height=520, margin={"t": 50, "l": 10, "r": 10, "b": 10})
    fig_sun.show()

g_pd = gold_df.select(["primary_category", "stars", "stars_per_day", "has_official_listing"]).to_pandas()
g_pd["log10_stars"] = np.log10(np.maximum(g_pd["stars"], 1))
g_pd["log10_vel"] = np.log10(np.maximum(g_pd["stars_per_day"], 0.01))
cat_order = g_pd.groupby("primary_category")["stars"].median().sort_values(ascending=False).index.tolist()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), sharey=True)
sns.violinplot(data=g_pd, y="primary_category", x="log10_stars", order=cat_order, inner="quartile", palette="crest", hue="primary_category", legend=False, ax=ax1)
ax1.set_title("Log10(Stars) Distribution by Category (Seaborn Violin)")
ax1.set_xlabel("log10(GitHub Stars)")
ax1.set_ylabel("")

sns.boxenplot(data=g_pd, y="primary_category", x="log10_vel", order=cat_order, palette="mako", hue="primary_category", legend=False, ax=ax2)
ax2.set_title("Log10(Damped Stars/Day) by Category (Seaborn Boxen)")
ax2.set_xlabel("log10(Stars / Day)")
ax2.set_ylabel("")

plt.tight_layout()
plt.show()
""",
    ),
    code_cell(
        "4. Spearman Correlation Matrix & Official vs. Community Hypothesis Tests (Seaborn + SciPy)",
        """
render_section("04", "Metric Correlations & Official vs. Community Freshness Inference", "Spearman rank correlation heatmap and Mann-Whitney U ECDF test", "#7c3aed")

num_cols = [
    "stars", "forks", "stars_per_day", "fork_ratio", "days_since_push",
    "registry_source_count", "total_downloads", "total_tools", "readme_chars", "ecosystem_score",
]
avail_cols = [c for c in num_cols if c in gold_df.columns]
corr_pd = gold_df.select(avail_cols).to_pandas().corr(method="spearman")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5), gridspec_kw={"width_ratios": [1.35, 1.0]})
mask = np.triu(np.ones_like(corr_pd, dtype=bool), k=1)
sns.heatmap(
    corr_pd, mask=mask, annot=True, fmt=".2f", cmap="vlag", center=0,
    linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax1, annot_kws={"size": 8.5},
)
ax1.set_title("Spearman Rank Correlation Matrix (Gold Mart Metrics)")

fresh_pd = gold_df.filter(pl.col("days_since_push") >= 0).select(["days_since_push", "has_official_listing", "stars_per_day"]).to_pandas()
fresh_pd["listing_tier"] = np.where(fresh_pd["has_official_listing"], "Official", "Community")
off_days = fresh_pd.loc[fresh_pd["listing_tier"] == "Official", "days_since_push"].to_numpy()
com_days = fresh_pd.loc[fresh_pd["listing_tier"] == "Community", "days_since_push"].to_numpy()
if off_days.size >= 5 and com_days.size >= 5:
    _, p_val = stats.mannwhitneyu(off_days, com_days, alternative="two-sided")
    sns.ecdfplot(
        data=fresh_pd[fresh_pd["days_since_push"] <= 365],
        x="days_since_push",
        hue="listing_tier",
        hue_order=["Community", "Official"],
        palette={"Community": "#0f766e", "Official": "#7c3aed"},
        lw=2.3,
        ax=ax2,
    )
    ax2.axvline(90, color="#dc2626", ls="--", lw=1.4, label="90d active cutoff")
    ax2.set_title(f"Freshness ECDF: Official vs. Community (MWU p={p_val:.2e})")
    ax2.set_xlabel("Days Since Last Push (<=365d)")
    ax2.set_ylabel("Cumulative Share of Repos")
    leg = ax2.get_legend()
    if leg is not None:
        leg.set_title("Listing Tier")
else:
    ax2.text(0.5, 0.5, "Insufficient Official/Community sample size (n>=5 each)", ha="center", va="center", color="#64748b")
    ax2.axis("off")

plt.tight_layout()
plt.show()
""",
    ),
    code_cell(
        "5. Hidden Gems Discovery Map (Plotly Interactive Scatter + Top-20 Table)",
        """
render_section("05", "Hidden Gems Discovery Explorer", "Active licensed mid-size repos (50–5,000 ★) with strong velocity, fork ratio & registry validation", "#059669")

gems_df = query_sql("SELECT * FROM v_hidden_gems LIMIT 60")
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
        title="Hidden Gems Explorer — Active Licensed Repos (50–5,000 ★) by Velocity & Gem Score",
        labels={"stars": "GitHub Stars (log scale)", "stars_per_day": "Damped Star Velocity (★/day)"},
    )
    fig.update_layout(height=480)
    fig.show()

render_table(
    gems_df.head(20).select(["full_name", "primary_category", "stars", "stars_per_day", "fork_ratio", "registry_source_count", "language", "gem_score"]),
    "Top 20 Hidden Gems",
    "v_hidden_gems · High velocity, strong fork ratio & external registry validation",
)
""",
    ),
    code_cell(
        "6. Breakout Newcomers (<=180 Days · v_rising_stars) & Category Champions (v_category_champions)",
        """
render_section("06", "Breakout Newcomers & Category Champions", "Fastest-rising repos <=180d old alongside Top-3 champions in every taxonomy bucket", "#d97706")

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
    fig.update_layout(height=450)
    fig.show()

render_table(
    rising_df.head(15).select(["full_name", "primary_category", "age_days", "stars", "stars_per_day", "language", "registry_source_count", "has_official_listing"]),
    "Top 15 Rising Newcomers (<=180d)",
    "v_rising_stars · Ranked by Bayesian-damped stars/day",
)

champs_df = query_sql("SELECT * FROM v_category_champions")
render_table(
    champs_df.select(["primary_category", "category_rank", "full_name", "stars", "stars_per_day", "registry_source_count", "has_official_listing", "ecosystem_score"]),
    "Category Champions (Top 3 per Taxonomy Bucket)",
    "v_category_champions · Ranked by 7-factor composite ecosystem_score",
)
""",
    ),
    code_cell(
        "7. MCP Server Powerhouses & Package Distribution Ecosystems (v_mcp_powerhouses)",
        """
render_section("07", "MCP Server Powerhouses & Package Distribution", "Introspected MCP tool depth, remote endpoints & package registries", "#4f46e5")

mcp_df = query_sql("SELECT * FROM v_mcp_powerhouses LIMIT 40")
mcp_plot_df = mcp_df.filter(pl.col("stars") > 0) if mcp_df.height > 0 else mcp_df
if mcp_plot_df.height > 0:
    fig_mcp = px.scatter(
        mcp_plot_df.to_pandas(),
        x="total_tools",
        y="stars",
        size="registry_source_count",
        color="has_official_listing",
        hover_name="full_name",
        hover_data=["total_remotes", "total_downloads", "language", "license_spdx"],
        log_y=True,
        title="MCP Powerhouses — Introspected Tool Depth vs. GitHub Stars (log scale)",
        labels={"total_tools": "Introspected MCP Tools", "stars": "GitHub Stars (log)"},
    )
    fig_mcp.update_layout(height=440)
    fig_mcp.show()

render_table(
    mcp_df.head(20).select(["full_name", "stars", "total_tools", "total_remotes", "registry_source_count", "has_official_listing", "total_downloads", "language"]),
    "Top 20 MCP Server Powerhouses",
    "v_mcp_powerhouses · Deduplicated cross-source tool count, remotes & adoption",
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
        fig_pkg = px.bar(
            pkg_df.to_pandas(), x="package_registry", y="packages", color="packages",
            color_continuous_scale="Purples", text="packages",
            title="MCP & Agent Package Distribution Ecosystems (npm, PyPI, OCI, etc.)",
        )
        fig_pkg.update_layout(showlegend=False, height=360)
        fig_pkg.show()
"""
        + ATTRIBUTION_SNIPPET,
    ),
]


# =============================================================================
# NOTEBOOK 2: ML Archetypes, Registry Topology, Topic Networks & NLP Mining
# =============================================================================
NB2_CELLS = [
    md_cell(
        _hero_html(
            part_num=2,
            part_label="Part 2 of 3 · ML, Networks & Governance",
            title="AI Agent Ecosystem — ML Archetypes, Registry Overlap, Topic Networks &amp; NLP",
            subtitle=(
                "Structural machine learning, graph theory, and lexical mining on <code>wyattowalsh/agent-resources-db</code>. "
                "Features Silhouette-tuned K-Means + PCA archetypes, pairwise registry Jaccard heatmaps, NetworkX PageRank "
                "topic constellations, Language &times; Category governance, 4-stage pruning audits, README tech signals, and TF-IDF bigrams."
            ),
            accent="#7c3aed",
            pills=[
                ("scikit-learn · NetworkX", "rgba(167,139,250,0.22)", "rgba(196,181,253,0.45)", "#ddd6fe"),
                ("Plotly · Seaborn · WordCloud", "rgba(56,189,248,0.18)", "rgba(125,211,252,0.4)", "#bae6fd"),
                ("~25s CPU Runtime", "rgba(251,191,36,0.2)", "rgba(253,224,71,0.4)", "#fef08a"),
            ],
            cards=[
                ("Module 2 · Silhouette-Tuned ML", "Automatic k-selection (Silhouette curve) + PCA 2D archetype explorer", "#7c3aed"),
                ("Modules 3–4 · Registries &amp; Graphs", "8-directory Jaccard overlap matrix &amp; NetworkX PageRank topic graph", "#0284c7"),
                ("Modules 5–6 · Governance &amp; NLP", "Language/License matrices, longitudinal trend, pruning audit &amp; TF-IDF", "#0f766e"),
            ],
        )
    ),
    code_cell(
        "1. Environment Setup, Unified Atlas Theme & Dataset Loader",
        SHARED_SETUP_BODY
        + """
from collections import Counter
from itertools import combinations

import networkx as nx
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
""",
    ),
    code_cell(
        "2. Silhouette-Tuned Unsupervised Ecosystem Archetypes (scikit-learn PCA + K-Means + Plotly)",
        """
render_section("02", "Unsupervised Ecosystem Archetypes (Silhouette-Tuned K-Means + PCA)", "Selects optimal cluster count k via Silhouette score on log-scaled Gold metrics", "#7c3aed")

feat_cols = ["stars", "forks", "stars_per_day", "fork_ratio", "registry_source_count", "total_downloads", "total_tools", "ecosystem_score"]
ml_pd = gold_df.select(["full_name", "primary_category", "language", *feat_cols]).to_pandas().fillna(0.0)
if len(ml_pd) >= 15:
    X = ml_pd[feat_cols].copy()
    for log_c in ("stars", "forks", "stars_per_day", "total_downloads", "total_tools"):
        X[log_c] = np.log1p(np.maximum(X[log_c].to_numpy(), 0.0))
    X_scaled = StandardScaler().fit_transform(X)

    # Evaluate Silhouette score across k = 3..6 (subsampled to 2,000 rows for fast CPU diagnostics)
    max_k = min(6, max(3, len(ml_pd) // 10))
    k_candidates = list(range(3, max_k + 1))
    sil_sample_n = min(len(X_scaled), 2000)
    sil_scores = []
    for cand_k in k_candidates:
        km_c = KMeans(n_clusters=cand_k, n_init=10, random_state=42)
        lbls = km_c.fit_predict(X_scaled)
        sil_val = float(silhouette_score(X_scaled, lbls, sample_size=sil_sample_n, random_state=42)) if len(set(lbls)) >= 2 else 0.0
        sil_scores.append(sil_val)

    best_idx = int(np.argmax(sil_scores))
    best_k = k_candidates[best_idx]
    best_sil = sil_scores[best_idx]

    fig_sil, ax_sil = plt.subplots(figsize=(7.5, 3.3))
    ax_sil.plot(k_candidates, sil_scores, marker="o", lw=2.3, color="#7c3aed")
    ax_sil.scatter([best_k], [best_sil], color="#0f766e", s=110, zorder=5, label=f"Selected k={best_k} (Silhouette={best_sil:.3f})")
    ax_sil.set_title("K-Means Cluster Selection — Silhouette Score Diagnostic")
    ax_sil.set_xlabel("Number of Clusters (k)")
    ax_sil.set_ylabel("Mean Silhouette Score")
    ax_sil.set_xticks(k_candidates)
    ax_sil.legend(frameon=True)
    plt.tight_layout()
    plt.show()

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    km = KMeans(n_clusters=best_k, n_init=10, random_state=42)
    ml_pd["cluster"] = [f"Archetype {c + 1}" for c in km.fit_predict(X_scaled)]
    ml_pd["pc1"], ml_pd["pc2"] = coords[:, 0], coords[:, 1]

    var_exp = pca.explained_variance_ratio_ * 100
    fig_pca = px.scatter(
        ml_pd,
        x="pc1",
        y="pc2",
        color="cluster",
        size=np.clip(np.log1p(ml_pd["stars"]), 1.0, 12.0),
        hover_name="full_name",
        hover_data=["primary_category", "stars", "stars_per_day", "registry_source_count", "ecosystem_score"],
        title=f"Ecosystem Archetypes — PCA + K-Means (k={best_k}, Silhouette={best_sil:.3f}, PC1={var_exp[0]:.1f}%, PC2={var_exp[1]:.1f}%)",
        labels={"pc1": f"PC1 ({var_exp[0]:.1f}%)", "pc2": f"PC2 ({var_exp[1]:.1f}%)"},
    )
    fig_pca.update_layout(height=500)
    fig_pca.show()

    summary_pd = (
        ml_pd.groupby("cluster")
        .agg(
            repos=("full_name", "count"),
            median_stars=("stars", "median"),
            median_vel=("stars_per_day", "median"),
            avg_sources=("registry_source_count", "mean"),
            avg_eco_score=("ecosystem_score", "mean"),
        )
        .reset_index()
        .sort_values("avg_eco_score", ascending=False)
    )
    render_table(pl.from_pandas(summary_pd), "Discovered Ecosystem Archetype Centroids", f"Silhouette-tuned K-Means (k={best_k}) on log-scaled Gold metrics", link_col="")
""",
    ),
    code_cell(
        "3. Multi-Registry Coverage & Pairwise Jaccard Overlap Matrix (Plotly Heatmap)",
        """
render_section("03", "Multi-Registry Coverage & Pairwise Jaccard Overlap", "Cross-directory overlap across all 8 external MCP, skill & plugin registries", "#0284c7")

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
                z=np.round(mat * 100, 1), x=src_names, y=src_names,
                colorscale="Teal", text=np.round(mat * 100, 1), texttemplate="%{text}%",
                colorbar={"title": "Jaccard %"},
            )
        )
        fig.update_layout(title="Cross-Registry GitHub Repo Overlap (Pairwise Jaccard Similarity %)", height=460)
        fig.show()
""",
    ),
    code_cell(
        "4. GitHub Topic Co-Occurrence Constellation Network (NetworkX + Matplotlib)",
        """
render_section("04", "GitHub Topic Co-Occurrence Constellation Network", "Weighted topic graph across top 1,500 repos sized by PageRank centrality", "#0f766e")

if "topics_json" in gold_df.columns:
    edge_counts: Counter[tuple[str, str]] = Counter()
    node_counts: Counter[str] = Counter()
    for raw_t in gold_df.head(1500)["topics_json"].to_list():
        try:
            tags = sorted({str(t).lower().strip() for t in json.loads(raw_t or "[]") if t})
        except Exception:
            tags = []
        for t in tags:
            node_counts[t] += 1
        for a, b in combinations(tags[:12], 2):
            edge_counts[(a, b)] += 1

    top_nodes = {t for t, _ in node_counts.most_common(32)}
    G = nx.Graph()
    for (a, b), w in edge_counts.items():
        if a in top_nodes and b in top_nodes and w >= 5:
            G.add_edge(a, b, weight=w)

    if G.number_of_nodes() >= 5:
        pr = nx.pagerank(G, weight="weight")
        pos = nx.spring_layout(G, k=0.75, seed=42)
        fig, ax = plt.subplots(figsize=(13.5, 7.5))
        weights = [G[u][v]["weight"] for u, v in G.edges()]
        max_w = max(weights, default=1)
        nx.draw_networkx_edges(G, pos, alpha=0.22, width=[0.6 + 3.2 * (w / max_w) for w in weights], edge_color="#64748b", ax=ax)
        sizes = [320 + 6500 * pr[n] for n in G.nodes()]
        colors = [node_counts[n] for n in G.nodes()]
        nodes = nx.draw_networkx_nodes(G, pos, node_size=sizes, node_color=colors, cmap=plt.cm.viridis, alpha=0.92, ax=ax)
        nx.draw_networkx_labels(G, pos, font_size=8.5, font_weight="bold", font_color="#0f172a", ax=ax)
        plt.colorbar(nodes, ax=ax, shrink=0.75, label="Topic Frequency (Top 1,500 Repos)")
        ax.set_title("AI Agent Topic Co-Occurrence Network (NetworkX · Node Size = PageRank Centrality)")
        ax.axis("off")
        plt.tight_layout()
        plt.show()
""",
    ),
    code_cell(
        "5. Language × Category Matrix, License Economics, Longitudinal Snapshots & Gap Queue",
        """
render_section("05", "Language × Category Governance, Licenses & Backfill Queue", "Seaborn concentration heatmap, SPDX license mix, daily snapshots & registry gap queue", "#d97706")

top_langs = (
    gold_df.filter(pl.col("language") != "").group_by("language").len().sort("len", descending=True).head(8)["language"].to_list()
)
if top_langs:
    ct = (
        gold_df.filter(pl.col("language").is_in(top_langs))
        .group_by(["primary_category", "language"]).len()
        .pivot(on="language", index="primary_category", values="len").fill_null(0)
        .to_pandas().set_index("primary_category").astype(int)
    )
    lic_pd = (
        gold_df.filter((pl.col("license_spdx") != "") & (pl.col("license_spdx") != "NOASSERTION"))
        .group_by("license_spdx").len().sort("len", descending=True).head(10).to_pandas()
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.0), gridspec_kw={"width_ratios": [1.3, 1.0]})
    sns.heatmap(ct, annot=True, fmt="d", cmap="YlGnBu", linewidths=0.4, ax=ax1)
    ax1.set_title("Language × Category Concentration (Seaborn Heatmap)")
    ax1.set_ylabel("")

    if len(lic_pd) > 0:
        sns.barplot(data=lic_pd, y="license_spdx", x="len", palette="magma", hue="license_spdx", legend=False, ax=ax2)
        ax2.set_title("Top 10 Open-Source Licenses (SPDX)")
        ax2.set_xlabel("Repositories")
        ax2.set_ylabel("")
    else:
        ax2.text(0.5, 0.5, "No recognized SPDX licenses in snapshot", ha="center", va="center", color="#64748b")
        ax2.axis("off")
    plt.tight_layout()
    plt.show()

eco_df = query_sql("SELECT * FROM v_daily_ecosystem_trend")
if eco_df.height >= 2:
    fig = px.line(
        eco_df.sort("snapshot_date").to_pandas(), x="snapshot_date",
        y=["repos_total", "active_90d_repos", "official_repos"], markers=True,
        title="Daily Ecosystem Growth Trajectory (UTC Snapshots)",
    )
    fig.update_layout(height=380)
    fig.show()
    mom_df = query_sql("SELECT * FROM v_repo_momentum WHERE days_observed >= 2 LIMIT 20")
    render_table(mom_df.select(["full_name", "primary_category", "days_observed", "stars", "stars_delta", "rank_delta", "score_delta"]), "Top 20 7-Day Momentum Movers", "v_repo_momentum")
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
        "gold_registry_gap_mart · High-signal GitHub repos awaiting Core API backfill",
        link_col="github_full_name_lower",
    )
""",
    ),
    code_cell(
        "6. Topic Pruning Governance, README Technology Signals & TF-IDF Bigram / WordCloud Mining",
        """
render_section("06", "4-Stage Topic Pruning, README Stack Signals & TF-IDF Bigrams", "Topic governance funnel, regex tech-stack mining & lexical bigram salience", "#059669")

if topics_df.height > 0:
    gov_df = (
        topics_df.with_columns(
            pl.when(pl.col("prune_reason") == "").then(pl.col("status")).otherwise(pl.col("prune_reason").str.split(":").list.first()).alias("stage_bucket")
        ).group_by(["status", "stage_bucket"]).len().sort("len", descending=True)
    )
    fig_gov = px.bar(gov_df.to_pandas(), x="stage_bucket", y="len", color="status", text="len", title="4-Stage GitHub Topic Pruning Governance Breakdown")
    fig_gov.update_layout(height=360)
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
    sig_rows = [
        {"technology": lbl, "repos_mentioning": sum(1 for t in texts if re.search(pat, t, re.I)), "share_pct": round(100.0 * sum(1 for t in texts if re.search(pat, t, re.I)) / max(len(texts), 1), 1)}
        for lbl, pat in tech_patterns.items()
    ]
    sig_df = pl.DataFrame(sig_rows).sort("repos_mentioning", descending=True)
    fig_sig = px.bar(
        sig_df.to_pandas(), x="share_pct", y="technology", orientation="h", text="share_pct",
        color="share_pct", color_continuous_scale="Teal",
        title=f"Technology Stack Signal Across Top {len(texts):,} Cached READMEs (% Mentioning)",
    )
    fig_sig.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False, height=420)
    fig_sig.show()

desc_corpus = [d for d in gold_df["description"].fill_null("").to_list() if len(d.strip()) > 15]
if len(desc_corpus) >= 10:
    try:
        vec = TfidfVectorizer(ngram_range=(2, 2), stop_words="english", min_df=3, max_features=40)
        mat = vec.fit_transform(desc_corpus)
    except ValueError:
        vec = TfidfVectorizer(ngram_range=(2, 2), stop_words="english", min_df=1, max_features=40)
        mat = vec.fit_transform(desc_corpus)
    scores = np.asarray(mat.mean(axis=0)).ravel()
    terms = vec.get_feature_names_out()
    top_idx = np.argsort(scores)[::-1][:20]
    tfidf_pd = pd.DataFrame({"bigram": terms[top_idx], "mean_tfidf": scores[top_idx]})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.0))
    sns.barplot(data=tfidf_pd.head(15), y="bigram", x="mean_tfidf", palette="viridis", hue="bigram", legend=False, ax=ax1)
    ax1.set_title("Top 15 Distinctive Bigrams (scikit-learn TF-IDF)")
    ax1.set_xlabel("Mean TF-IDF Weight")
    ax1.set_ylabel("")

    try:
        from wordcloud import WordCloud

        wc = WordCloud(width=800, height=450, background_color="white", colormap="viridis", max_words=80).generate_from_frequencies(dict(zip(terms, scores, strict=True)))
        ax2.imshow(wc, interpolation="bilinear")
        ax2.axis("off")
        ax2.set_title("Ecosystem Bigram WordCloud")
    except ImportError:
        ax2.hlines(y=tfidf_pd.head(15)["bigram"], xmin=0, xmax=tfidf_pd.head(15)["mean_tfidf"], color="#0f766e", lw=2)
        ax2.scatter(tfidf_pd.head(15)["mean_tfidf"], tfidf_pd.head(15)["bigram"], color="#0f766e", s=45)
        ax2.invert_yaxis()
        ax2.set_title("Ecosystem Bigram Lollipop Chart")
        ax2.set_xlabel("Mean TF-IDF Weight")
    plt.tight_layout()
    plt.show()
"""
        + ATTRIBUTION_SNIPPET,
    ),
]


# =============================================================================
# NOTEBOOK 3: OSS Semantic & Omni-Modal Embeddings Atlas, Vector Search & Radar
# =============================================================================
NB3_CELLS = [
    md_cell(
        _hero_html(
            part_num=3,
            part_label="Part 3 of 3 · OSS Semantic & Omni Embeddings",
            title="AI Agent Ecosystem — OSS Semantic &amp; Omni-Modal Embeddings Atlas",
            subtitle=(
                "Zero-API-key open-weights embedding pipeline on <code>wyattowalsh/agent-resources-db</code>. "
                "Fuses dense text embeddings (<code>BAAI/bge-small-en-v1.5</code> via SentenceTransformers / FastEmbed ONNX / "
                "offline LSA-SVD fallback) with README context and Gold telemetry into an interactive UMAP/t-SNE atlas, "
                "intra- vs. inter-category cosine diagnostics, semantic search, competitor radar, and opt-in CLIP/SigLIP vision retrieval."
            ),
            accent="#db2777",
            pills=[
                ("BGE / FastEmbed / LSA Fallback", "rgba(244,114,182,0.22)", "rgba(249,168,212,0.45)", "#fbcfe8"),
                ("UMAP / t-SNE · Cosine Search", "rgba(56,189,248,0.18)", "rgba(125,211,252,0.4)", "#bae6fd"),
                ("Opt-in CLIP / SigLIP Vision", "rgba(167,139,250,0.2)", "rgba(196,181,253,0.4)", "#ddd6fe"),
            ],
            cards=[
                ("Module 2 · Omni-Signal Encoder", "Text + README + Registry metadata fused with log-scaled telemetry (0 API keys)", "#db2777"),
                ("Module 3 · UMAP Atlas &amp; Separability", "2D Plotly atlas, KDE density contours, centroid heatmap &amp; intra/inter cosine audit", "#7c3aed"),
                ("Module 4 · Search, Radar &amp; CLIP", "Semantic vs. Omni rank-correlation, competitor radar, CLIP hook &amp; Parquet export", "#0f766e"),
            ],
        )
    ),
    code_cell(
        "1. Environment Setup, Unified Atlas Theme & Dataset Loader",
        SHARED_SETUP_BODY
        + """
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler, normalize
""",
    ),
    code_cell(
        "2. Zero-API-Key OSS Semantic & Omni-Signal Embeddings (BGE / FastEmbed / Offline LSA)",
        """
render_section("02", "OSS Semantic & Omni-Signal Vector Encoding", "Automatic GPU/CPU SentenceTransformers → FastEmbed ONNX → deterministic LSA-SVD fallback", "#db2777")

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # Free OSS Apache-2.0 dense semantic encoder
MAX_EMBED_REPOS = 1500  # Increase to gold_df.height on Kaggle GPU (T4/P100)
SEMANTIC_WEIGHT = 0.85  # Omni-signal blend: 85% dense text semantics + 15% ecosystem telemetry

# Join cached README snippets by primary key (silver_repo_readmes.repo_id == gold_agent_repo_mart.id)
readme_map = (
    dict(zip(readmes_df["repo_id"].to_list(), readmes_df["readme_text"].fill_null("").to_list(), strict=False))
    if readmes_df.height > 0 and {"repo_id", "readme_text"} <= set(readmes_df.columns)
    else {}
)
embed_df = gold_df.sort("ecosystem_score", descending=True).head(MAX_EMBED_REPOS)


def _build_omni_doc(row: dict) -> str:
    try:
        topics = ", ".join(json.loads(row.get("topics_json") or "[]")[:10])
    except Exception:
        topics = ""
    raw_sources = row.get("sources") or []
    sources_str = ", ".join(str(s) for s in raw_sources) if isinstance(raw_sources, list) else str(raw_sources)
    readme_snip = re.sub(r"\\s+", " ", str(readme_map.get(row.get("id"), "")))[:600]
    parts = [
        f"{row['full_name']} ({row['primary_category']}, {row.get('language') or 'multi-lang'})",
        str(row.get("description") or ""),
        f"Topics: {topics}" if topics else "",
        f"Registries: {sources_str or 'github'} | Tools: {row.get('total_tools', 0)}",
        f"README: {readme_snip}" if readme_snip else "",
    ]
    return " | ".join(p for p in parts if p)


omni_docs = [_build_omni_doc(r) for r in embed_df.iter_rows(named=True)]
readmes_joined = sum(1 for r in embed_df["id"].to_list() if r in readme_map)
embed_backend = "Offline TF-IDF + TruncatedSVD (LSA)"
raw_text_vecs = None
_st_model = None
_fe_model = None

try:
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _st_model = SentenceTransformer(EMBEDDING_MODEL, device=device)
    raw_text_vecs = _st_model.encode(
        omni_docs, batch_size=64, normalize_embeddings=True, show_progress_bar=False
    ).astype(np.float32)
    embed_backend = f"SentenceTransformers ({EMBEDDING_MODEL} on {device.upper()})"
except Exception:
    try:
        from fastembed import TextEmbedding

        _fe_model = TextEmbedding(model_name=EMBEDDING_MODEL)
        raw_text_vecs = normalize(np.vstack(list(_fe_model.embed(omni_docs)))).astype(np.float32)
        embed_backend = f"FastEmbed ONNX ({EMBEDDING_MODEL})"
    except Exception:
        _lsa_vec = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        _tfidf_mat = _lsa_vec.fit_transform(omni_docs)
        n_comp = max(1, min(128, _tfidf_mat.shape[0] - 1, _tfidf_mat.shape[1] - 1))
        _lsa_svd = TruncatedSVD(n_components=n_comp, random_state=42)
        raw_text_vecs = normalize(_lsa_svd.fit_transform(_tfidf_mat)).astype(np.float32)

# Fuse dense semantic vectors with standardized telemetry into Omni-Signal Embeddings
num_sig_cols = ["stars", "stars_per_day", "registry_source_count", "total_tools", "ecosystem_score"]
num_mat = np.nan_to_num(embed_df.select(num_sig_cols).to_numpy().astype(np.float32), nan=0.0)
for idx in (0, 1, 3):
    num_mat[:, idx] = np.log1p(np.maximum(num_mat[:, idx], 0.0))
num_vecs = normalize(StandardScaler().fit_transform(num_mat)).astype(np.float32)
omni_vecs = normalize(
    np.hstack([raw_text_vecs * np.sqrt(SEMANTIC_WEIGHT), num_vecs * np.sqrt(1.0 - SEMANTIC_WEIGHT)])
).astype(np.float32)

print(
    f"Backend: {embed_backend} | Text dim={raw_text_vecs.shape[1]} | Omni dim={omni_vecs.shape[1]} | "
    f"Repos={len(omni_docs):,} | READMEs fused={readmes_joined:,}"
)
""",
    ),
    code_cell(
        "3. 2D UMAP/t-SNE Semantic Atlas, Separability Audit & Cross-Disciplinary Bridges",
        """
render_section("03", "2D Semantic Ecosystem Atlas & Taxonomy Separability Audit", "Interactive UMAP/t-SNE projection, KDE contours, centroid heatmap & intra/inter cosine histogram", "#7c3aed")

proj_method = "UMAP"
if len(omni_docs) >= 15:
    try:
        import umap

        reducer = umap.UMAP(n_neighbors=20, min_dist=0.12, metric="cosine", random_state=42)
        coords_2d = reducer.fit_transform(raw_text_vecs)
    except Exception:
        proj_method = "t-SNE"
        perp = max(5, min(30, (len(omni_docs) - 1) // 3))
        coords_2d = TSNE(n_components=2, perplexity=perp, metric="cosine", init="pca", learning_rate="auto", random_state=42).fit_transform(raw_text_vecs)
else:
    proj_method = "PCA"
    n_pca = min(2, raw_text_vecs.shape[0], raw_text_vecs.shape[1])
    coords_2d = np.zeros((raw_text_vecs.shape[0], 2), dtype=np.float32)
    if n_pca >= 1:
        coords_2d[:, :n_pca] = PCA(n_components=n_pca, random_state=42).fit_transform(raw_text_vecs)

sem_pd = embed_df.select(["id", "full_name", "primary_category", "language", "stars", "stars_per_day", "ecosystem_score", "description"]).to_pandas()
sem_pd["x"] = coords_2d[:, 0]
sem_pd["y"] = coords_2d[:, 1]
sem_pd["desc_short"] = sem_pd["description"].fillna("").str.slice(0, 120)

fig_atlas = px.scatter(
    sem_pd,
    x="x",
    y="y",
    color="primary_category",
    size=np.clip(np.log1p(sem_pd["stars"]), 1.5, 11.0),
    hover_name="full_name",
    hover_data={"primary_category": True, "language": True, "stars": ":,", "ecosystem_score": ":.3f", "desc_short": True, "x": False, "y": False},
    title=f"Interactive Semantic Ecosystem Atlas ({proj_method} · {embed_backend})",
    labels={"x": f"{proj_method}-1", "y": f"{proj_method}-2"},
)
fig_atlas.update_layout(height=560)
fig_atlas.show()

# Intra-Category vs. Inter-Category Pairwise Cosine Similarity Diagnostic
sample_n = min(len(sem_pd), 500)
if sample_n >= 10:
    sub_v = raw_text_vecs[:sample_n]
    sub_cats = sem_pd["primary_category"].iloc[:sample_n].to_numpy()
    sim_all = sub_v @ sub_v.T
    tri_i, tri_j = np.triu_indices(sample_n, k=1)
    same_mask = sub_cats[tri_i] == sub_cats[tri_j]
    intra_sims = sim_all[tri_i[same_mask], tri_j[same_mask]]
    inter_sims = sim_all[tri_i[~same_mask], tri_j[~same_mask]]
    if intra_sims.size >= 5 and inter_sims.size >= 5:
        fig_sep, ax_sep = plt.subplots(figsize=(10.5, 3.8))
        sns.kdeplot(intra_sims, fill=True, alpha=0.35, color="#0f766e", lw=2.2, label=f"Intra-Category (mean={intra_sims.mean():.3f})", ax=ax_sep)
        sns.kdeplot(inter_sims, fill=True, alpha=0.30, color="#db2777", lw=2.2, label=f"Inter-Category (mean={inter_sims.mean():.3f})", ax=ax_sep)
        ax_sep.set_title(f"Semantic Taxonomy Separability — Intra vs. Inter-Category Cosine (Δ = {intra_sims.mean() - inter_sims.mean():+.3f})")
        ax_sep.set_xlabel("Pairwise Cosine Similarity")
        ax_sep.set_ylabel("Density")
        ax_sep.legend(frameon=True)
        plt.tight_layout()
        plt.show()

# Category Semantic Centroids + KDE Contours + Cross-Disciplinary Semantic Bridges
cats_sorted = sorted(sem_pd["primary_category"].unique())
centroids = {}
for c in cats_sorted:
    mask = (sem_pd["primary_category"] == c).to_numpy()
    if mask.sum() >= 3:
        centroids[c] = normalize(raw_text_vecs[mask].mean(axis=0, keepdims=True))[0]

c_names = list(centroids.keys())
if len(c_names) >= 2:
    c_mat = np.vstack([centroids[c] for c in c_names])
    sim_mat = c_mat @ c_mat.T
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6))
    top6 = sem_pd["primary_category"].value_counts().head(6).index.tolist()
    sub_pd = sem_pd[sem_pd["primary_category"].isin(top6)]
    sns.scatterplot(data=sub_pd, x="x", y="y", hue="primary_category", alpha=0.5, s=24, ax=ax1)
    try:
        kde_cats = sub_pd["primary_category"].value_counts()
        kde_pd = sub_pd[sub_pd["primary_category"].isin(kde_cats[kde_cats >= 8].index)]
        if len(kde_pd) >= 8:
            sns.kdeplot(data=kde_pd, x="x", y="y", hue="primary_category", levels=3, linewidths=1.2, legend=False, ax=ax1)
    except Exception:
        pass
    ax1.set_title(f"Top-6 Category Semantic Density Contours ({proj_method} + Seaborn KDE)")
    ax1.set_xlabel(f"{proj_method}-1")
    ax1.set_ylabel(f"{proj_method}-2")

    sns.heatmap(pd.DataFrame(sim_mat, index=c_names, columns=c_names), annot=True, fmt=".2f", cmap="YlGnBu", vmin=0.0, vmax=1.0, linewidths=0.4, ax=ax2)
    ax2.set_title("Category Semantic Centroid Cosine Similarity")
    plt.tight_layout()
    plt.show()

    sims_to_c = raw_text_vecs @ c_mat.T
    nearest_idx = np.argmax(sims_to_c, axis=1)
    sem_pd["nearest_centroid"] = [c_names[i] for i in nearest_idx]
    sem_pd["centroid_sim"] = sims_to_c[np.arange(len(sem_pd)), nearest_idx]
    bridges = sem_pd[sem_pd["nearest_centroid"] != sem_pd["primary_category"]].sort_values("centroid_sim", ascending=False).head(15)
    render_table(
        pl.from_pandas(bridges[["full_name", "primary_category", "nearest_centroid", "centroid_sim", "stars", "language"]]),
        "Top 15 Cross-Disciplinary Semantic Bridges",
        "Repos whose dense semantic embedding sits closest to a neighboring taxonomy bucket",
    )
""",
    ),
    code_cell(
        "4. Semantic & Omni Search Engine, Rank-Correlation Diagnostic, Competitor Radar & CLIP Vision Hook",
        """
render_section("04", "Zero-Cost Vector Search, Competitor Radar & Omni-Modal Vision", "Pure Semantic vs. Omni-Ranked retrieval, cross-org clone radar & opt-in CLIP/SigLIP", "#0f766e")


def encode_query(text: str) -> np.ndarray:
    if _st_model is not None:
        return _st_model.encode([text], normalize_embeddings=True)[0].astype(np.float32)
    if _fe_model is not None:
        return normalize(np.vstack(list(_fe_model.embed([text]))))[0].astype(np.float32)
    return normalize(_lsa_svd.transform(_lsa_vec.transform([text])))[0].astype(np.float32)


def semantic_search(query: str, top_k: int = 8, category: str | None = None, min_stars: int = 0, mode: str = "semantic") -> pl.DataFrame:
    q_vec = encode_query(query)
    text_scores = raw_text_vecs @ q_vec
    if mode == "omni":
        eco_norm = np.clip(sem_pd["ecosystem_score"].to_numpy(dtype=np.float32), 0.0, 1.0)
        scores = SEMANTIC_WEIGHT * text_scores + (1.0 - SEMANTIC_WEIGHT) * eco_norm
    else:
        scores = text_scores
    res = sem_pd.copy()
    res["score"] = np.round(scores, 4)
    if category:
        res = res[res["primary_category"] == category]
    if min_stars > 0:
        res = res[res["stars"] >= min_stars]
    cols = ["full_name", "primary_category", "score", "stars", "language", "desc_short"]
    return pl.from_pandas(res.sort_values("score", ascending=False).head(top_k)[cols])


example_queries = [
    ("browser automation and Playwright web scraping MCP server", "semantic"),
    ("persistent long-term memory and knowledge graph for AI coding agents", "semantic"),
    ("SQLite or Postgres database inspection and SQL query tool for LLMs", "omni"),
]
for q, mode in example_queries:
    lbl = "Omni-Ranked (85% Semantic + 15% Eco Score)" if mode == "omni" else "Pure Semantic Cosine"
    render_table(semantic_search(q, top_k=6, mode=mode), f"Search ({lbl}): '{q}'", f"Top matches via {embed_backend}")

# Semantic vs. Omni Rank-Correlation Diagnostic on the benchmark query
if len(sem_pd) >= 10:
    q_bench = encode_query(example_queries[2][0])
    s_pure = raw_text_vecs @ q_bench
    s_omni = SEMANTIC_WEIGHT * s_pure + (1.0 - SEMANTIC_WEIGHT) * np.clip(sem_pd["ecosystem_score"].to_numpy(dtype=np.float32), 0.0, 1.0)
    rho, _ = stats.spearmanr(s_pure, s_omni)
    rho_str = f"{rho:.3f}" if np.isfinite(rho) else "n/a"
    display(HTML(
        "<div style='font-family:system-ui;padding:10px 14px;background:#f0fdfa;border:1px solid #99f6e4;border-radius:10px;font-size:12.5px;color:#0f766e;margin:8px 0;'>"
        f"<b>Semantic vs. Omni Rank Correlation (Spearman &rho; = {rho_str}):</b> "
        "Blending 15% Gold ecosystem telemetry preserves topical relevance while promoting battle-tested, actively maintained tools.</div>"
    ))

# Direct Competitor / Near-Duplicate Radar (distinct GitHub orgs with highest semantic similarity)
if len(sem_pd) >= 10:
    top_n = min(len(sem_pd), 800)
    sub_vecs = raw_text_vecs[:top_n]
    pair_sim = sub_vecs @ sub_vecs.T
    pair_sim[np.tril_indices(top_n)] = -1.0
    flat_idx = np.argsort(pair_sim.ravel())[::-1]
    comp_rows = []
    for idx in flat_idx[:400]:
        i, j = divmod(int(idx), top_n)
        sim_val = float(pair_sim[i, j])
        if sim_val < 0.72:
            break
        r1, r2 = sem_pd.iloc[i], sem_pd.iloc[j]
        if str(r1["full_name"]).split("/")[0].lower() == str(r2["full_name"]).split("/")[0].lower():
            continue
        comp_rows.append(
            {
                "repo_a": r1["full_name"],
                "stars_a": int(r1["stars"]),
                "repo_b": r2["full_name"],
                "stars_b": int(r2["stars"]),
                "category_a": r1["primary_category"],
                "cosine_sim": round(sim_val, 4),
            }
        )
        if len(comp_rows) >= 15:
            break
    if comp_rows:
        render_table(
            pl.DataFrame(comp_rows),
            "Direct Competitor & Parallel Implementation Radar",
            "Highest cross-organization semantic cosine pairs (different GitHub owners)",
            link_col=("repo_a", "repo_b"),
        )

# Optional Omni-Modal (Text + Vision) Embeddings Hook (Open-Weights CLIP / SigLIP)
ENABLE_OMNI_VISION = False
OMNI_VISION_MODEL = "clip-ViT-B-32"
if ENABLE_OMNI_VISION:
    import urllib.request
    from io import BytesIO
    from PIL import Image
    from sentence_transformers import SentenceTransformer

    clip_model = SentenceTransformer(OMNI_VISION_MODEL)
    sample_repos = sem_pd.head(12)["full_name"].tolist()
    og_images, valid_names = [], []
    for slug in sample_repos:
        try:
            with urllib.request.urlopen(f"https://opengraph.githubassets.com/1/{slug}", timeout=8) as resp:
                og_images.append(Image.open(BytesIO(resp.read())).convert("RGB"))
                valid_names.append(slug)
        except Exception:
            continue
    if og_images:
        img_vecs = clip_model.encode(og_images, normalize_embeddings=True)
        txt_vec = clip_model.encode(["dark modern developer dashboard and MCP architecture diagram"], normalize_embeddings=True)[0]
        vis_scores = img_vecs @ txt_vec
        vis_df = pl.DataFrame({"full_name": valid_names, "clip_visual_sim": np.round(vis_scores, 4)}).sort("clip_visual_sim", descending=True)
        render_table(vis_df, f"Omni-Modal Visual-Text Retrieval ({OMNI_VISION_MODEL})", "GitHub OpenGraph social cards ranked against a text prompt")

# Export 2D semantic coordinates & nearest centroids for downstream RAG / vector DB workflows
out_embed_path = Path("/kaggle/working/repo_embeddings_2d.parquet") if Path("/kaggle/working").exists() else Path("repo_embeddings_2d.parquet")
try:
    export_cols = [c for c in ("id", "full_name", "primary_category", "stars", "x", "y", "nearest_centroid", "centroid_sim") if c in sem_pd.columns]
    pl.from_pandas(sem_pd[export_cols]).write_parquet(out_embed_path)
    print(f"Exported 2D semantic atlas coordinates -> {out_embed_path}")
except OSError:
    pass
"""
        + ATTRIBUTION_SNIPPET,
    ),
]


NOTEBOOKS: list[tuple[str, list[dict]]] = [
    ("01-ecosystem-eda-discovery.ipynb", NB1_CELLS),
    ("02-ml-networks-registries.ipynb", NB2_CELLS),
    ("03-semantic-omni-embeddings.ipynb", NB3_CELLS),
]


def main() -> None:
    KAGGLE_DIR.mkdir(parents=True, exist_ok=True)
    for filename, cells in NOTEBOOKS:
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
        out_path = KAGGLE_DIR / filename
        out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
        print(f"Built & syntax-validated modular analytics notebook: {out_path} ({len(cells)} cells).")


if __name__ == "__main__":
    main()
