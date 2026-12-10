"""Self-contained HTML dashboard & status renderers for Kaggle, Colab, and Jupyter notebooks."""
from __future__ import annotations

import html
import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any

import polars as pl

from .chartdb import LIAM_ERD_URL, render_chartdb_erd_html
from .clients import DB_PATH, WORK_DIR

_TH_STYLE = (
    "text-align:left;padding:8px 10px;font-size:11px;text-transform:uppercase;"
    "letter-spacing:0.04em;color:#475569;border-bottom:2px solid #e2e8f0;background:#f8fafc;"
)
_TD_STYLE = "padding:7px 10px;font-size:12.5px;color:#1e293b;border-bottom:1px solid #f1f5f9;"


def _pill(text: str, bg: str, fg: str) -> str:
    return (
        f'<span style="display:inline-block;background:{bg};color:{fg};padding:2px 8px;'
        f'border-radius:999px;font-size:11px;font-weight:700;white-space:nowrap;">'
        f"{html.escape(text)}</span>"
    )


def _repo_link(full_name: str, official: bool = False) -> str:
    fn = html.escape(full_name)
    badge = f' {_pill("Official", "#ede9fe", "#5b21b6")}' if official else ""
    return (
        f'<a href="https://github.com/{fn}" target="_blank" rel="noopener noreferrer" '
        f'style="color:#0f172a;font-weight:700;text-decoration:none;">{fn}</a>{badge}'
    )


def _safe_query(conn: sqlite3.Connection, sql: str) -> list[tuple[Any, ...]]:
    """Execute a read-only SQLite view query, returning [] if an older DB lacks the view."""
    try:
        return conn.execute(sql).fetchall()
    except sqlite3.OperationalError:
        return []


def _bar_list_table(counts: dict[str, Any], label_header: str, accent: str) -> str:
    items = [(str(k), int(v)) for k, v in list(counts.items())[:8] if int(v) > 0]
    if not items:
        return '<p style="margin:0;color:#64748b;font-size:12.5px;">No distribution data available.</p>'
    max_v = max(v for _, v in items)
    trs = []
    for name, cnt in items:
        pct = int(round(100 * cnt / max(max_v, 1)))
        bar = (
            '<div style="display:flex;align-items:center;gap:8px;">'
            '<div style="flex:1;min-width:70px;height:7px;background:#e2e8f0;border-radius:999px;overflow:hidden;">'
            f'<div style="width:{pct}%;height:100%;background:{accent};border-radius:999px;"></div></div>'
            f'<span style="font-weight:700;min-width:40px;text-align:right;">{cnt:,}</span></div>'
        )
        trs.append(f'<tr><td style="{_TD_STYLE};font-weight:600;">{html.escape(name)}</td><td style="{_TD_STYLE}">{bar}</td></tr>')
    return (
        f'<table style="width:100%;border-collapse:collapse;"><thead><tr>'
        f'<th style="{_TH_STYLE}">{html.escape(label_header)}</th>'
        f'<th style="{_TH_STYLE}">Repositories</th></tr></thead><tbody>{"".join(trs)}</tbody></table>'
    )


def _discovery_tabs_html(
    uid: str,
    gem_rows: list[tuple[Any, ...]],
    rising_rows: list[tuple[Any, ...]],
    champ_rows: list[tuple[Any, ...]],
    mcp_rows: list[tuple[Any, ...]],
) -> str:
    """Render interactive 4-tab Discovery Explorer backed by advanced Gold SQL views."""
    gem_trs = [
        f'<tr><td style="{_TD_STYLE}">{_repo_link(str(fn), bool(off))}</td>'
        f'<td style="{_TD_STYLE}">{_pill(str(cat), "#f0fdfa", "#0f766e")}</td>'
        f'<td style="{_TD_STYLE};text-align:right;font-weight:600;">{int(stars):,}</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{float(spd):.1f}/d</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{float(fr) * 100:.1f}%</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{int(srcs)}</td>'
        f'<td style="{_TD_STYLE};text-align:right;font-weight:700;color:#0f766e;">{float(gs):.3f}</td></tr>'
        for fn, cat, stars, spd, fr, srcs, off, _lang, gs in gem_rows
    ]
    gem_tbl = (
        f'<div style="overflow-x:auto;"><table style="width:100%;border-collapse:collapse;"><thead><tr>'
        f'<th style="{_TH_STYLE}">Repository</th><th style="{_TH_STYLE}">Category</th>'
        f'<th style="{_TH_STYLE};text-align:right;">Stars</th><th style="{_TH_STYLE};text-align:right;">Velocity</th>'
        f'<th style="{_TH_STYLE};text-align:right;">Fork Ratio</th><th style="{_TH_STYLE};text-align:right;">Sources</th>'
        f'<th style="{_TH_STYLE};text-align:right;">Gem Score</th></tr></thead>'
        f'<tbody>{"".join(gem_trs)}</tbody></table></div>'
        if gem_trs
        else '<p style="margin:0;color:#64748b;font-size:13px;">No active licensed mid-size repos (50&ndash;5,000 stars) met hidden-gem criteria in this snapshot.</p>'
    )

    rising_trs = [
        f'<tr><td style="{_TD_STYLE}">{_repo_link(str(fn), bool(off))}</td>'
        f'<td style="{_TD_STYLE}">{_pill(str(cat), "#eff6ff", "#1d4ed8")}</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{int(round(float(age)))}d</td>'
        f'<td style="{_TD_STYLE};text-align:right;font-weight:600;">{int(stars):,}</td>'
        f'<td style="{_TD_STYLE};text-align:right;font-weight:700;color:#0369a1;">{float(spd):.1f}/d</td>'
        f'<td style="{_TD_STYLE}">{html.escape(str(lang or "-"))}</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{int(srcs)}</td></tr>'
        for fn, cat, stars, spd, age, srcs, off, lang in rising_rows
    ]
    rising_tbl = (
        f'<div style="overflow-x:auto;"><table style="width:100%;border-collapse:collapse;"><thead><tr>'
        f'<th style="{_TH_STYLE}">Repository</th><th style="{_TH_STYLE}">Category</th>'
        f'<th style="{_TH_STYLE};text-align:right;">Age</th><th style="{_TH_STYLE};text-align:right;">Stars</th>'
        f'<th style="{_TH_STYLE};text-align:right;">Velocity</th><th style="{_TH_STYLE}">Language</th>'
        f'<th style="{_TH_STYLE};text-align:right;">Sources</th></tr></thead>'
        f'<tbody>{"".join(rising_trs)}</tbody></table></div>'
        if rising_trs
        else '<p style="margin:0;color:#64748b;font-size:13px;">No active breakout newcomers (&le;180 days old, &ge;50 stars) found in this snapshot.</p>'
    )

    champ_trs = [
        f'<tr><td style="{_TD_STYLE}">{_pill(str(cat), "#f0fdfa", "#0f766e")}</td>'
        f'<td style="{_TD_STYLE};font-weight:700;color:#64748b;">#{int(rk)}</td>'
        f'<td style="{_TD_STYLE}">{_repo_link(str(fn), bool(off))}</td>'
        f'<td style="{_TD_STYLE};text-align:right;font-weight:600;">{int(stars):,}</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{float(spd):.1f}/d</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{int(srcs)}</td>'
        f'<td style="{_TD_STYLE};text-align:right;font-weight:700;">{float(es):.3f}</td></tr>'
        for cat, rk, fn, stars, spd, srcs, off, es in champ_rows
    ]
    champ_tbl = (
        f'<div style="overflow-x:auto;"><table style="width:100%;border-collapse:collapse;"><thead><tr>'
        f'<th style="{_TH_STYLE}">Category</th><th style="{_TH_STYLE}">Rank</th>'
        f'<th style="{_TH_STYLE}">Repository</th><th style="{_TH_STYLE};text-align:right;">Stars</th>'
        f'<th style="{_TH_STYLE};text-align:right;">Velocity</th><th style="{_TH_STYLE};text-align:right;">Sources</th>'
        f'<th style="{_TH_STYLE};text-align:right;">Eco Score</th></tr></thead>'
        f'<tbody>{"".join(champ_trs)}</tbody></table></div>'
        if champ_trs
        else '<p style="margin:0;color:#64748b;font-size:13px;">No category champions available.</p>'
    )

    mcp_trs = [
        f'<tr><td style="{_TD_STYLE}">{_repo_link(str(fn), bool(off))}</td>'
        f'<td style="{_TD_STYLE};text-align:right;font-weight:600;">{int(stars):,}</td>'
        f'<td style="{_TD_STYLE};text-align:right;font-weight:700;color:#6d28d9;">{int(tools):,}</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{int(remotes):,}</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{int(srcs)}</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{int(dl):,}</td>'
        f'<td style="{_TD_STYLE}">{html.escape(str(lang or "-"))}</td></tr>'
        for fn, stars, tools, remotes, srcs, off, dl, lang in mcp_rows
    ]
    mcp_tbl = (
        f'<div style="overflow-x:auto;"><table style="width:100%;border-collapse:collapse;"><thead><tr>'
        f'<th style="{_TH_STYLE}">Repository</th><th style="{_TH_STYLE};text-align:right;">Stars</th>'
        f'<th style="{_TH_STYLE};text-align:right;">MCP Tools</th><th style="{_TH_STYLE};text-align:right;">Remotes</th>'
        f'<th style="{_TH_STYLE};text-align:right;">Sources</th><th style="{_TH_STYLE};text-align:right;">Downloads</th>'
        f'<th style="{_TH_STYLE}">Language</th></tr></thead>'
        f'<tbody>{"".join(mcp_trs)}</tbody></table></div>'
        if mcp_trs
        else '<p style="margin:0;color:#64748b;font-size:13px;">No introspected MCP powerhouses found in this snapshot.</p>'
    )

    tabs = [
        ("gems", f"Hidden Gems ({len(gem_rows)})", "v_hidden_gems · Active licensed 50–5k★ repos ranked by velocity, fork ratio & registry validation", gem_tbl),
        ("rising", f"Rising Newcomers ({len(rising_rows)})", "v_rising_stars · Breakout repos created within the last 180 days", rising_tbl),
        ("champions", f"Category Champions ({len(champ_rows)})", "v_category_champions · Top 3 repositories per taxonomy category", champ_tbl),
        ("mcp", f"MCP Powerhouses ({len(mcp_rows)})", "v_mcp_powerhouses · Production MCP servers ranked by introspected tools, remotes & adoption", mcp_tbl),
    ]
    btns = []
    panels = []
    for idx, (tid, label, desc, tbl) in enumerate(tabs):
        active = idx == 0
        btn_bg = "#0f766e" if active else "#f1f5f9"
        btn_fg = "#ffffff" if active else "#334155"
        btns.append(
            f'<button type="button" data-tab="{tid}" class="{uid}_tabbtn" '
            f'style="border:none;cursor:pointer;padding:6px 12px;border-radius:8px;font-size:12px;'
            f'font-weight:700;background:{btn_bg};color:{btn_fg};">{html.escape(label)}</button>'
        )
        disp = "block" if active else "none"
        panels.append(
            f'<div data-panel="{tid}" class="{uid}_tabpanel" style="display:{disp};">'
            f'<div style="font-size:12px;color:#64748b;margin-bottom:8px;">{html.escape(desc)}</div>{tbl}</div>'
        )
    tab_js = (
        f"<script>(function(){{"
        f"const btns=Array.from(document.querySelectorAll('.{uid}_tabbtn'));"
        f"const panels=Array.from(document.querySelectorAll('.{uid}_tabpanel'));"
        f"btns.forEach(b=>b.addEventListener('click',()=>{{"
        f"const t=b.dataset.tab;"
        f"btns.forEach(x=>{{const on=x.dataset.tab===t;x.style.background=on?'#0f766e':'#f1f5f9';x.style.color=on?'#ffffff':'#334155';}});"
        f"panels.forEach(p=>{{p.style.display=p.dataset.panel===t?'block':'none';}});"
        f"}}));}})();</script>"
    )
    return (
        f'<div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:12px;">{"".join(btns)}</div>'
        f'{"".join(panels)}{tab_js}'
    )


def _delta_pill(val: int | None, suffix: str = "") -> str:
    if val is None:
        return '<span style="color:#94a3b8;font-size:11px;">&mdash;</span>'
    if val > 0:
        return _pill(f"+{val:,}{suffix}", "#dcfce7", "#166534")
    if val < 0:
        return _pill(f"{val:,}{suffix}", "#fee2e2", "#991b1b")
    return _pill(f"0{suffix}", "#f1f5f9", "#475569")


def _kpi_card(label: str, value: str, sub: str, accent: str = "#0f766e") -> str:
    return (
        f'<div style="flex:1 1 145px;background:#ffffff;border:1px solid #e2e8f0;'
        f"border-top:3px solid {accent};border-radius:10px;padding:12px 14px;"
        f'box-shadow:0 1px 3px rgba(15,23,42,0.05);">'
        f'<div style="font-size:11px;text-transform:uppercase;letter-spacing:0.05em;'
        f'color:#64748b;font-weight:700;">{html.escape(label)}</div>'
        f'<div style="font-size:22px;font-weight:800;color:#0f172a;margin:4px 0 2px 0;">'
        f"{html.escape(value)}</div>"
        f'<div style="font-size:11px;color:#64748b;">{html.escape(sub)}</div></div>'
    )


def _section_card(title: str, subtitle: str, body_html: str) -> str:
    return (
        f'<div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;'
        f'padding:16px 18px;margin-top:14px;box-shadow:0 1px 3px rgba(15,23,42,0.04);">'
        f'<div style="display:flex;justify-content:space-between;align-items:baseline;'
        f'flex-wrap:wrap;gap:6px;margin-bottom:10px;">'
        f'<h3 style="margin:0;font-size:15px;font-weight:700;color:#0f172a;">{html.escape(title)}</h3>'
        f'<span style="font-size:12px;color:#64748b;">{html.escape(subtitle)}</span></div>'
        f"{body_html}</div>"
    )


def _sparkline_svg(values: list[int], width: int = 240, height: int = 44) -> str:
    """Render an inline SVG sparkline for multi-day ecosystem time-series values."""
    if len(values) < 2:
        return ""
    lo, hi = min(values), max(values)
    span = max(hi - lo, 1)
    pad = 4
    step_x = (width - 2 * pad) / max(len(values) - 1, 1)
    pts = [
        f"{pad + i * step_x:.1f},{height - pad - ((v - lo) / span) * (height - 2 * pad):.1f}"
        for i, v in enumerate(values)
    ]
    poly = " ".join(pts)
    area = f"{pad:.1f},{height - pad:.1f} {poly} {width - pad:.1f},{height - pad:.1f}"
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'style="display:block;overflow:visible;" aria-label="Ecosystem trend sparkline">'
        f'<polygon points="{area}" fill="rgba(20,184,166,0.16)" />'
        f'<polyline points="{poly}" fill="none" stroke="#0f766e" stroke-width="2.2" '
        f'stroke-linecap="round" stroke-linejoin="round" />'
        f"</svg>"
    )


def _dq_strip_html(dq: dict[str, Any], receipt: dict[str, Any] | None) -> str:
    """Render a compact horizontal Data Quality gate verification strip."""
    checks = [
        (f"{int(dq.get('duplicate_full_name_lower', 0))} Duplicates", int(dq.get("duplicate_full_name_lower", 0)) == 0),
        (f"{int(dq.get('archived_or_fork_leaks', 0))} Leaks", int(dq.get("archived_or_fork_leaks", 0)) == 0),
        (f"{int(dq.get('sqlite_fk_violations', 0))} FK Violations", int(dq.get("sqlite_fk_violations", 0)) == 0),
        (
            "100% Glama Attribution"
            if int(dq.get("glama_missing_attribution_url", 0)) == 0
            else f"{int(dq.get('glama_missing_attribution_url', 0))} Missing Glama URL",
            int(dq.get("glama_missing_attribution_url", 0)) == 0,
        ),
        ("Pandera VALID" if dq.get("pandera_gold_valid") else "Pandera FAILED", bool(dq.get("pandera_gold_valid"))),
    ]
    pills = "".join(
        _pill(f"{'✓' if ok else '✗'} {label}", "#dcfce7" if ok else "#fee2e2", "#166534" if ok else "#991b1b")
        for label, ok in checks
    )
    pub_link = ""
    if receipt and receipt.get("published") and receipt.get("dataset_slug"):
        slug = html.escape(str(receipt["dataset_slug"]))
        meta_pill = (
            _pill("✓ Metadata Synced", "#dcfce7", "#166534")
            if receipt.get("metadata_synced")
            else _pill("Metadata Sync Skipped", "#fef3c7", "#92400e")
        )
        pub_link = (
            f'<span style="margin-left:auto;display:inline-flex;align-items:center;gap:6px;flex-wrap:wrap;">'
            f"{meta_pill}"
            f'<a href="https://www.kaggle.com/datasets/{slug}" target="_blank" rel="noopener noreferrer" '
            f'style="background:#0f766e;color:#ffffff;text-decoration:none;'
            f'padding:3px 10px;border-radius:999px;font-size:11px;font-weight:700;">'
            f"Published &rarr; {slug}</a></span>"
        )
    reg_warns = [str(w) for w in (dq.get("source_regression_warnings") or []) if str(w).strip()]
    warn_banner = ""
    if reg_warns:
        warn_pills = "".join(_pill(w, "#fef3c7", "#92400e") for w in reg_warns)
        warn_banner = (
            '<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-top:8px;'
            'padding:8px 14px;background:#fffbeb;border:1px solid #fde68a;border-radius:10px;">'
            '<span style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;'
            f'color:#92400e;margin-right:4px;">Coverage Regression</span>{warn_pills}</div>'
        )
    return (
        '<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-top:10px;'
        'padding:10px 14px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;">'
        '<span style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;'
        f'color:#475569;margin-right:4px;">DQ Gates</span>{pills}{pub_link}</div>{warn_banner}'
    )


def render_hero_html(version: str = "0.3.0", schema_version: str = "3.0.0") -> str:
    """Render the styled HTML hero header & 3-column architecture card for the Kaggle notebook."""
    from .clients import KAGGLE_DATASET_SLUG

    gh_url = f"https://github.com/{KAGGLE_DATASET_SLUG}"
    kg_url = f"https://www.kaggle.com/datasets/{KAGGLE_DATASET_SLUG}"
    return (
        "<div style=\"font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;"
        'border-radius:14px;overflow:hidden;border:1px solid #1e293b;box-shadow:0 8px 24px rgba(15,23,42,0.14);margin-bottom:14px;">'
        '<div style="background:linear-gradient(135deg,#0f172a 0%,#1e293b 52%,#0f766e 100%);padding:26px 28px;color:#f8fafc;">'
        '<div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:12px;">'
        f'<span style="background:rgba(20,184,166,0.22);border:1px solid rgba(94,234,212,0.45);color:#99f6e4;padding:3px 10px;border-radius:999px;font-size:12px;font-weight:600;">v{html.escape(version)} &middot; Schema {html.escape(schema_version)}</span>'
        '<span style="background:rgba(148,163,184,0.18);border:1px solid rgba(203,213,225,0.35);color:#e2e8f0;padding:3px 10px;border-radius:999px;font-size:12px;font-weight:600;">Medallion SQLite + Parquet</span>'
        '<span style="background:rgba(56,189,248,0.18);border:1px solid rgba(125,211,252,0.4);color:#bae6fd;padding:3px 10px;border-radius:999px;font-size:12px;font-weight:600;">Pandera + Pydantic v2</span>'
        '<span style="background:rgba(167,139,250,0.2);border:1px solid rgba(196,181,253,0.4);color:#ddd6fe;padding:3px 10px;border-radius:999px;font-size:12px;font-weight:600;">Daily Snapshots + 7d Momentum</span>'
        '<span style="background:rgba(251,191,36,0.2);border:1px solid rgba(253,224,71,0.4);color:#fef08a;padding:3px 10px;border-radius:999px;font-size:12px;font-weight:600;">DBML + ChartDB + tbls + Liam ERD</span>'
        "</div>"
        '<h1 style="margin:0 0 8px 0;font-size:26px;font-weight:800;letter-spacing:-0.02em;color:#ffffff;">AI Agent Resources DB &mdash; Medallion Pipeline</h1>'
        '<p style="margin:0 0 16px 0;font-size:14px;line-height:1.55;color:#cbd5e1;max-width:860px;">'
        "Automated Kaggle runner backed by the <code>uv</code>-managed <code>agent-resources-db</code> package. "
        "Indexes active AI agent repositories, MCP servers, reusable skills, and plugins across 9 sources with "
        "HTTP/2 ETag caching, 4-stage topic pruning, daily time-series snapshots, and DQ-gated dataset publishing."
        "</p>"
        '<div style="display:flex;flex-wrap:wrap;gap:10px;">'
        f'<a href="{gh_url}" target="_blank" rel="noopener noreferrer" style="background:#14b8a6;color:#042f2e;text-decoration:none;padding:7px 14px;border-radius:8px;font-size:13px;font-weight:700;">GitHub Repository &rarr;</a>'
        f'<a href="{kg_url}" target="_blank" rel="noopener noreferrer" style="background:rgba(255,255,255,0.12);color:#f8fafc;border:1px solid rgba(255,255,255,0.28);text-decoration:none;padding:7px 14px;border-radius:8px;font-size:13px;font-weight:600;">Kaggle Dataset &rarr;</a>'
        f'<a href="{gh_url}/blob/main/kaggle/01-ecosystem-eda-discovery.ipynb" target="_blank" rel="noopener noreferrer" style="background:rgba(244,114,182,0.22);color:#fce7f3;border:1px solid rgba(249,168,212,0.42);text-decoration:none;padding:7px 14px;border-radius:8px;font-size:13px;font-weight:600;">Analytics Suite (3 NBs) &rarr;</a>'
        f'<a href="{LIAM_ERD_URL}" target="_blank" rel="noopener noreferrer" style="background:rgba(99,102,241,0.25);color:#e0e7ff;border:1px solid rgba(165,180,252,0.45);text-decoration:none;padding:7px 14px;border-radius:8px;font-size:13px;font-weight:600;">Live Liam ERD &rarr;</a>'
        '<a href="https://github.com/chartdb/chartdb" target="_blank" rel="noopener noreferrer" style="background:rgba(255,255,255,0.10);color:#fde68a;border:1px solid rgba(253,224,71,0.3);text-decoration:none;padding:7px 14px;border-radius:8px;font-size:13px;font-weight:600;">ChartDB Editor &rarr;</a>'
        '<a href="https://glama.ai/mcp/reference" target="_blank" rel="noopener noreferrer" style="background:rgba(255,255,255,0.08);color:#cbd5e1;border:1px solid rgba(255,255,255,0.2);text-decoration:none;padding:7px 14px;border-radius:8px;font-size:13px;font-weight:500;">Glama API Attribution</a>'
        "</div></div>"
        '<div style="display:flex;flex-wrap:wrap;gap:12px;padding:16px 20px;background:#f8fafc;color:#0f172a;">'
        '<div style="flex:1 1 240px;background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;padding:14px 16px;">'
        '<div style="font-size:11px;text-transform:uppercase;letter-spacing:0.06em;color:#0f766e;font-weight:700;margin-bottom:6px;">1. Medallion Architecture</div>'
        '<div style="font-size:13px;line-height:1.5;color:#334155;"><b>Bronze:</b> SHA-256 payloads &amp; ETag/304 cache.<br>'
        "<b>Silver:</b> 3NF repos, listings, READMEs &amp; 4-stage topic pruning.<br>"
        "<b>Gold:</b> 7-factor score, 7d momentum, listings mart &amp; daily snapshots.</div></div>"
        '<div style="flex:1 1 240px;background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;padding:14px 16px;">'
        '<div style="font-size:11px;text-transform:uppercase;letter-spacing:0.06em;color:#0369a1;font-weight:700;margin-bottom:6px;">2. Kaggle Secrets (Add-ons &rarr; Secrets)</div>'
        '<div style="font-size:13px;line-height:1.5;color:#334155;"><b>Required:</b> GitHub &amp; Glama API tokens<br>'
        "<b>Auto-Publish:</b> Kaggle API token (or username + key)<br>"
        "<b>Keyless:</b> Official MCP, PulseMCP (mcptoplist CC BY 4.0), skills.sh, mcp.so</div></div>"
        '<div style="flex:1 1 240px;background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;padding:14px 16px;">'
        '<div style="font-size:11px;text-transform:uppercase;letter-spacing:0.06em;color:#6d28d9;font-weight:700;margin-bottom:6px;">3. Incremental Lifecycle &amp; Gates</div>'
        '<div style="font-size:13px;line-height:1.5;color:#334155;">Seeds prior SQLite DB with <code>PRAGMA quick_check</code>, '
        "runs Alembic migrations, validates Pandera + FK + attribution gates, vacuums SQLite, and uploads only if DQ passes.</div></div>"
        "</div></div>"
    )


def render_install_banner_html(version: str) -> str:
    """Render a compact green status pill confirming the installed package version."""
    return (
        '<div style="font-family:system-ui,sans-serif;display:inline-flex;align-items:center;gap:10px;'
        "background:#ecfdf5;border:1px solid #a7f3d0;color:#065f46;padding:8px 14px;"
        'border-radius:10px;font-size:13px;">'
        '<span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#10b981;"></span>'
        f"<b>Installed</b> <code>agent-resources-db</code> <b>v{html.escape(version)}</b> &mdash; ready to run.</div>"
    )


def render_pipeline_status_html(gold_count: int, stage_errors: dict[str, str] | None = None) -> str:
    """Render a styled pipeline completion banner showing Gold repo count and any isolated warnings."""
    errs = stage_errors or {}
    ok = not errs
    bg, bd, fg = ("#ecfdf5", "#a7f3d0", "#065f46") if ok else ("#fffbeb", "#fde68a", "#92400e")
    badge = "SUCCESS" if ok else f"PARTIAL ({len(errs)} stage warning)"
    err_html = ""
    if errs:
        items = "".join(
            f"<li><code>{html.escape(k)}</code>: {html.escape(str(v)[:220])}</li>"
            for k, v in errs.items()
        )
        err_html = f'<ul style="margin:8px 0 0 18px;padding:0;font-size:12px;">{items}</ul>'
    return (
        f'<div style="font-family:system-ui,sans-serif;background:{bg};border:1px solid {bd};'
        f'color:{fg};padding:14px 18px;border-radius:12px;margin-top:8px;">'
        f'<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;">'
        f'<div style="font-size:15px;font-weight:700;">Pipeline Complete &rarr; {gold_count:,} Gold Repositories</div>'
        f'<span style="background:{fg};color:#ffffff;padding:3px 10px;border-radius:999px;'
        f'font-size:11px;font-weight:700;">{badge}</span>'
        f"</div>{err_html}</div>"
    )


def render_dashboard_html(
    gold_df: pl.DataFrame,
    *,
    work_dir: Path | None = None,
    db_path: Path | None = None,
    top_n: int = 50,
) -> str:
    """Render the full interactive HTML Medallion verification dashboard and Top-N leaderboard."""
    wdir = work_dir or WORK_DIR
    dpath = db_path or DB_PATH
    uid = f"ardb_{uuid.uuid4().hex[:8]}"
    manifest_path = wdir / "gold_manifest.json"
    receipt_path = wdir / "publish_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else None
    if not manifest_path.exists() or gold_df.height == 0:
        reason = str(receipt.get("reason") or "empty_gold_mart") if receipt else "no_gold_manifest"
        return (
            "<div style=\"font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;"
            'background:#fffbeb;border:1px solid #fde68a;border-radius:12px;padding:18px 20px;color:#92400e;">'
            '<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;">'
            '<h3 style="margin:0;font-size:16px;font-weight:700;">No Gold Repositories Materialized</h3>'
            f'{_pill(reason.upper(), "#fef3c7", "#92400e")}</div>'
            '<p style="margin:8px 0 0 0;font-size:13px;line-height:1.5;">'
            "The pipeline completed with 0 active non-fork repositories (or no <code>gold_manifest.json</code>). "
            "Check upstream API credentials/rate limits and stage warnings above before re-running.</p></div>"
        )
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    dq = manifest.get("data_quality", {})

    with sqlite3.connect(f"file:{dpath}?mode=ro", uri=True) as conn:
        cat_rows = conn.execute(
            "SELECT primary_category, repo_count, official_repos, active_90d_repos, avg_stars FROM v_category_summary"
        ).fetchall()
        src_rows = conn.execute(
            "SELECT source, listing_type, listings, unique_github_repos, official_listings FROM v_source_coverage"
        ).fetchall()
        eco_rows = conn.execute(
            "SELECT snapshot_date, repos_total, active_90d_repos, official_repos, listings_total, gap_repos, total_stars "
            "FROM v_daily_ecosystem_trend LIMIT 7"
        ).fetchall()
        mom_rows = conn.execute(
            "SELECT full_name, primary_category, days_observed, stars, stars_delta, rank_delta "
            "FROM v_repo_momentum LIMIT 10"
        ).fetchall()
        health_rows = conn.execute(
            "SELECT run_id, runtime, status, duration_s, repos_total, listings_total, dq_passed "
            "FROM v_pipeline_health LIMIT 5"
        ).fetchall()
        gem_rows = _safe_query(
            conn,
            "SELECT full_name, primary_category, stars, stars_per_day, fork_ratio, "
            "registry_source_count, has_official_listing, language, gem_score "
            "FROM v_hidden_gems LIMIT 15",
        )
        rising_rows = _safe_query(
            conn,
            "SELECT full_name, primary_category, stars, stars_per_day, age_days, "
            "registry_source_count, has_official_listing, language "
            "FROM v_rising_stars LIMIT 15",
        )
        champ_rows = _safe_query(
            conn,
            "SELECT primary_category, category_rank, full_name, stars, stars_per_day, "
            "registry_source_count, has_official_listing, ecosystem_score "
            "FROM v_category_champions LIMIT 30",
        )
        mcp_rows = _safe_query(
            conn,
            "SELECT full_name, stars, total_tools, total_remotes, registry_source_count, "
            "has_official_listing, total_downloads, language "
            "FROM v_mcp_powerhouses LIMIT 15",
        )

    active_90d = int(gold_df.filter(pl.col("is_active_90d")).height) if gold_df.height else 0
    official_n = int(gold_df.filter(pl.col("has_official_listing")).height) if gold_df.height else 0
    readmes_n = int(gold_df.filter(pl.col("has_readme")).height) if gold_df.height else 0
    dq_ok = bool(dq.get("passed"))
    pub_ok = bool(receipt and receipt.get("published"))
    pub_label = "PUBLISHED" if pub_ok else (str(receipt.get("reason") or "SKIPPED") if receipt else "LOCAL ONLY")

    kpis = "".join([
        _kpi_card("Gold Repos", f"{gold_df.height:,}", f"Schema v{manifest.get('schema_version')}", "#0f766e"),
        _kpi_card("Active (90d)", f"{active_90d:,}", f"{(100 * active_90d / max(gold_df.height, 1)):.1f}% of catalog", "#0284c7"),
        _kpi_card("Official Listed", f"{official_n:,}", f"{len(manifest.get('registered_sources', []))} source plugins", "#7c3aed"),
        _kpi_card("READMEs Cached", f"{readmes_n:,}", f"SQLite {manifest.get('sqlite_size_mb', 0):.1f} MB", "#d97706"),
        _kpi_card("Snapshot Days", f"{manifest.get('snapshot_days_retained', 1)}", f"UTC {manifest.get('snapshot_date', '')}", "#2563eb"),
        _kpi_card("DQ & Publish", "PASS" if dq_ok else "FAIL", pub_label, "#059669" if dq_ok else "#dc2626"),
    ])

    max_cat = max((r[1] for r in cat_rows), default=1)
    cat_trs = []
    for cat, cnt, off, act, avg_s in cat_rows:
        pct = int(round(100 * cnt / max(max_cat, 1)))
        bar = (
            '<div style="display:flex;align-items:center;gap:8px;">'
            '<div style="flex:1;min-width:80px;height:8px;background:#e2e8f0;border-radius:999px;overflow:hidden;">'
            f'<div style="width:{pct}%;height:100%;background:linear-gradient(90deg,#0f766e,#14b8a6);border-radius:999px;"></div></div>'
            f'<span style="font-weight:700;min-width:44px;text-align:right;">{cnt:,}</span></div>'
        )
        cat_trs.append(
            f'<tr><td style="{_TD_STYLE}">{_pill(str(cat), "#f0fdfa", "#0f766e")}</td>'
            f'<td style="{_TD_STYLE}">{bar}</td>'
            f'<td style="{_TD_STYLE}">{off:,}</td><td style="{_TD_STYLE}">{act:,}</td>'
            f'<td style="{_TD_STYLE}">{avg_s:,.1f} &#9733;</td></tr>'
        )
    cat_tbl = (
        f'<table style="width:100%;border-collapse:collapse;"><thead><tr>'
        f'<th style="{_TH_STYLE}">Category</th><th style="{_TH_STYLE}">Repositories</th>'
        f'<th style="{_TH_STYLE}">Official</th><th style="{_TH_STYLE}">Active 90d</th>'
        f'<th style="{_TH_STYLE}">Avg Stars</th></tr></thead><tbody>{"".join(cat_trs)}</tbody></table>'
    )

    art_trs = [
        f'<tr><td style="{_TD_STYLE}"><code>{html.escape(fname)}</code></td>'
        f'<td style="{_TD_STYLE};text-align:right;">{meta["size_mb"]:.3f} MB</td>'
        f'<td style="{_TD_STYLE}"><code style="background:#f1f5f9;padding:2px 6px;border-radius:4px;font-size:11px;">'
        f'{html.escape(str(meta["sha256_prefix"]))}</code></td></tr>'
        for fname, meta in manifest.get("artifacts", {}).items()
    ]
    art_tbl = (
        f'<table style="width:100%;border-collapse:collapse;"><thead><tr>'
        f'<th style="{_TH_STYLE}">Artifact File</th><th style="{_TH_STYLE};text-align:right;">Size</th>'
        f'<th style="{_TH_STYLE}">SHA-256</th></tr></thead><tbody>{"".join(art_trs)}</tbody></table>'
    )

    src_trs = [
        f'<tr><td style="{_TD_STYLE}"><b>{html.escape(str(src))}</b></td>'
        f'<td style="{_TD_STYLE}">{_pill(str(ltype), "#eff6ff", "#1d4ed8")}</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{cnt:,}</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{uniq:,}</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{off:,}</td></tr>'
        for src, ltype, cnt, uniq, off in src_rows
    ]
    src_tbl = (
        f'<table style="width:100%;border-collapse:collapse;"><thead><tr>'
        f'<th style="{_TH_STYLE}">Source</th><th style="{_TH_STYLE}">Type</th>'
        f'<th style="{_TH_STYLE};text-align:right;">Listings</th>'
        f'<th style="{_TH_STYLE};text-align:right;">GitHub Repos</th>'
        f'<th style="{_TH_STYLE};text-align:right;">Official</th></tr></thead>'
        f'<tbody>{"".join(src_trs)}</tbody></table>'
    )

    star_series = [int(r[6]) for r in reversed(eco_rows)]
    spark_block = ""
    if len(star_series) >= 2:
        spark_block = (
            '<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;'
            'gap:10px;padding:8px 12px;margin-bottom:10px;background:#f8fafc;border-radius:8px;border:1px solid #e2e8f0;">'
            f'<div style="font-size:12px;color:#475569;"><b>Total Stars Trajectory</b> '
            f"({star_series[0]:,} &rarr; <b>{star_series[-1]:,}</b> across {len(star_series)} days)</div>"
            f"{_sparkline_svg(star_series)}</div>"
        )
    eco_trs = [
        f'<tr><td style="{_TD_STYLE}"><b>{html.escape(str(d))}</b></td>'
        f'<td style="{_TD_STYLE};text-align:right;">{rt:,}</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{a90:,}</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{off:,}</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{lt:,}</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{gap:,}</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{ts:,}</td></tr>'
        for d, rt, a90, off, lt, gap, ts in eco_rows
    ]
    eco_tbl = (
        f"{spark_block}"
        f'<table style="width:100%;border-collapse:collapse;"><thead><tr>'
        f'<th style="{_TH_STYLE}">UTC Date</th><th style="{_TH_STYLE};text-align:right;">Repos</th>'
        f'<th style="{_TH_STYLE};text-align:right;">Active 90d</th><th style="{_TH_STYLE};text-align:right;">Official</th>'
        f'<th style="{_TH_STYLE};text-align:right;">Listings</th><th style="{_TH_STYLE};text-align:right;">Gap</th>'
        f'<th style="{_TH_STYLE};text-align:right;">Total Stars</th></tr></thead>'
        f'<tbody>{"".join(eco_trs)}</tbody></table>'
    )

    active_mom_rows = [
        r for r in mom_rows if int(r[2]) >= 2 or int(r[4]) != 0 or int(r[5]) != 0
    ]
    mom_trs = [
        f'<tr><td style="{_TD_STYLE}"><a href="https://github.com/{html.escape(str(fn))}" target="_blank" rel="noopener noreferrer" '
        f'style="color:#0f766e;font-weight:600;text-decoration:none;">{html.escape(str(fn))}</a></td>'
        f'<td style="{_TD_STYLE}">{_pill(str(cat), "#f0fdfa", "#0f766e")}</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{days}d</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{stars:,}</td>'
        f'<td style="{_TD_STYLE}">{_delta_pill(sd, " stars")}</td>'
        f'<td style="{_TD_STYLE}">{_delta_pill(rd)}</td></tr>'
        for fn, cat, days, stars, sd, rd in active_mom_rows
    ]
    snap_date = html.escape(str(manifest.get("snapshot_date", "")))
    mom_tbl = (
        f'<table style="width:100%;border-collapse:collapse;"><thead><tr>'
        f'<th style="{_TH_STYLE}">Repository</th><th style="{_TH_STYLE}">Category</th>'
        f'<th style="{_TH_STYLE};text-align:right;">Window</th><th style="{_TH_STYLE};text-align:right;">Stars</th>'
        f'<th style="{_TH_STYLE}">Star Delta</th><th style="{_TH_STYLE}">Rank Delta</th></tr></thead>'
        f'<tbody>{"".join(mom_trs)}</tbody></table>'
        if mom_trs
        else (
            '<div style="padding:12px 14px;background:#f8fafc;border:1px dashed #cbd5e1;border-radius:8px;'
            'color:#475569;font-size:12.5px;line-height:1.5;">'
            f'<b>Day 1 baseline captured (UTC {snap_date}).</b> '
            '7-day star and rank deltas populate automatically once a second UTC day snapshot is recorded.</div>'
        )
    )

    top_trs = []
    top_cats: list[str] = []
    if gold_df.height > 0:
        for idx, row in enumerate(gold_df.head(top_n).iter_rows(named=True), start=1):
            fn = str(row["full_name"])
            cat_val = str(row["primary_category"])
            if cat_val not in top_cats:
                top_cats.append(cat_val)
            score = float(row["ecosystem_score"])
            score_pct = int(round(score * 100))
            badges = []
            if row.get("has_official_listing"):
                badges.append(_pill("Official", "#ede9fe", "#5b21b6"))
            if row.get("is_new_7d"):
                badges.append(_pill("NEW", "#fef3c7", "#92400e"))
            score_bar = (
                '<div style="display:flex;align-items:center;gap:6px;">'
                '<div style="width:54px;height:7px;background:#e2e8f0;border-radius:999px;overflow:hidden;">'
                f'<div style="width:{score_pct}%;height:100%;background:#0284c7;border-radius:999px;"></div></div>'
                f'<span style="font-weight:700;font-size:12px;">{score:.3f}</span></div>'
            )
            top_trs.append(
                f'<tr data-repo="{html.escape(fn.lower())}" data-cat="{html.escape(cat_val)}">'
                f'<td style="{_TD_STYLE};color:#64748b;font-weight:700;">#{idx}</td>'
                f'<td style="{_TD_STYLE}"><a href="https://github.com/{html.escape(fn)}" target="_blank" rel="noopener noreferrer" '
                f'style="color:#0f172a;font-weight:700;text-decoration:none;">{html.escape(fn)}</a> {" ".join(badges)}</td>'
                f'<td style="{_TD_STYLE}">{_pill(cat_val, "#f0fdfa", "#0f766e")}</td>'
                f'<td style="{_TD_STYLE};text-align:right;font-weight:600;">{int(row["stars"]):,}</td>'
                f'<td style="{_TD_STYLE}">{_delta_pill(row.get("stars_delta_7d"))}</td>'
                f'<td style="{_TD_STYLE};text-align:right;">{int(row["registry_source_count"])}</td>'
                f'<td style="{_TD_STYLE};text-align:right;">{int(row["total_downloads"]):,}</td>'
                f'<td style="{_TD_STYLE}">{score_bar}</td></tr>'
            )
    cat_opts = "".join(f'<option value="{html.escape(c)}">{html.escape(c)}</option>' for c in sorted(top_cats))
    filter_bar = (
        f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-bottom:10px;">'
        f'<input id="{uid}_q" type="search" placeholder="Filter by repository name..." '
        f'style="flex:1 1 200px;padding:6px 10px;border:1px solid #cbd5e1;border-radius:8px;font-size:12.5px;" />'
        f'<select id="{uid}_c" style="padding:6px 10px;border:1px solid #cbd5e1;border-radius:8px;font-size:12.5px;background:#fff;">'
        f'<option value="">All categories</option>{cat_opts}</select>'
        f'<span id="{uid}_n" style="font-size:12px;color:#64748b;font-weight:600;">Showing {len(top_trs)} of {len(top_trs)}</span>'
        f"</div>"
    )
    filter_js = (
        f"<script>(function(){{"
        f"const q=document.getElementById('{uid}_q'),c=document.getElementById('{uid}_c'),"
        f"n=document.getElementById('{uid}_n'),rows=Array.from(document.querySelectorAll('#{uid}_t tbody tr'));"
        f"function f(){{const qv=(q.value||'').toLowerCase(),cv=c.value;let vis=0;"
        f"rows.forEach(r=>{{const ok=(!qv||r.dataset.repo.includes(qv))&&(!cv||r.dataset.cat===cv);"
        f"r.style.display=ok?'':'none';if(ok)vis++;}});n.textContent='Showing '+vis+' of '+rows.length;}}"
        f"if(q&&c){{q.addEventListener('input',f);c.addEventListener('change',f);}}"
        f"}})();</script>"
    )
    top_tbl = (
        f"{filter_bar}"
        f'<div style="overflow-x:auto;"><table id="{uid}_t" style="width:100%;border-collapse:collapse;"><thead><tr>'
        f'<th style="{_TH_STYLE}">#</th><th style="{_TH_STYLE}">Repository</th><th style="{_TH_STYLE}">Category</th>'
        f'<th style="{_TH_STYLE};text-align:right;">Stars</th><th style="{_TH_STYLE}">7d &Delta;</th>'
        f'<th style="{_TH_STYLE};text-align:right;">Sources</th><th style="{_TH_STYLE};text-align:right;">Downloads</th>'
        f'<th style="{_TH_STYLE}">Eco Score</th></tr></thead><tbody>{"".join(top_trs)}</tbody></table></div>{filter_js}'
    )

    health_trs = [
        f'<tr><td style="{_TD_STYLE}"><code>{html.escape(str(rid))}</code></td>'
        f'<td style="{_TD_STYLE}">{html.escape(str(rt))}</td>'
        f'<td style="{_TD_STYLE}">{_pill(str(st).upper(), "#dcfce7" if st == "success" else "#fef3c7", "#166534" if st == "success" else "#92400e")}</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{dur:.1f}s</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{rp:,}</td>'
        f'<td style="{_TD_STYLE};text-align:right;">{ls:,}</td>'
        f'<td style="{_TD_STYLE}">{_pill("PASS" if dq_p else "FAIL", "#dcfce7" if dq_p else "#fee2e2", "#166534" if dq_p else "#991b1b")}</td></tr>'
        for rid, rt, st, dur, rp, ls, dq_p in health_rows
    ]
    health_tbl = (
        f'<table style="width:100%;border-collapse:collapse;"><thead><tr>'
        f'<th style="{_TH_STYLE}">Run ID</th><th style="{_TH_STYLE}">Runtime</th><th style="{_TH_STYLE}">Status</th>'
        f'<th style="{_TH_STYLE};text-align:right;">Duration</th><th style="{_TH_STYLE};text-align:right;">Repos</th>'
        f'<th style="{_TH_STYLE};text-align:right;">Listings</th><th style="{_TH_STYLE}">DQ</th></tr></thead>'
        f'<tbody>{"".join(health_trs)}</tbody></table>'
    )

    chartdb_panel = render_chartdb_erd_html(db_path=dpath)
    footer_html = (
        '<div style="margin-top:14px;padding:10px 14px;background:#f8fafc;border:1px solid #e2e8f0;'
        'border-radius:10px;font-size:11.5px;color:#64748b;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;">'
        '<span>Data includes <a href="https://glama.ai/mcp/reference" target="_blank" rel="noopener noreferrer" '
        'style="color:#0f766e;font-weight:600;text-decoration:none;">Glama</a> (canonical <code>glama_url</code> preserved) '
        '&amp; <a href="https://mcptoplist.com" target="_blank" rel="noopener noreferrer" style="color:#0f766e;font-weight:600;text-decoration:none;">mcptoplist.com</a> (CC BY 4.0, PulseMCP index).</span>'
        f'<span>agent-resources-db v{html.escape(str(manifest.get("package_version", "")))} &middot; Schema v{html.escape(str(manifest.get("schema_version", "")))}</span></div>'
    )

    discovery_html = _discovery_tabs_html(uid, gem_rows, rising_rows, champ_rows, mcp_rows)
    lang_tbl = _bar_list_table(manifest.get("top_languages", {}), "Language", "linear-gradient(90deg,#0284c7,#38bdf8)")
    lic_tbl = _bar_list_table(manifest.get("top_licenses", {}), "SPDX License", "linear-gradient(90deg,#7c3aed,#a78bfa)")
    pkg_v = str(manifest.get("package_version", ""))
    art_n = len(manifest.get("artifacts", {}))
    scoped_css = (
        f"<style>"
        f".{uid}_root table tbody tr:nth-child(even){{background:#f8fafc;}}"
        f".{uid}_root table tbody tr:hover{{background:#f0fdfa;transition:background 0.12s ease;}}"
        f".{uid}_root .{uid}_tabbtn{{transition:all 0.15s ease;}}"
        f".{uid}_root .{uid}_tabbtn:hover{{filter:brightness(0.95);}}"
        f".{uid}_root a:hover{{text-decoration:underline;}}"
        f"</style>"
    )
    return (
        f"{scoped_css}"
        f"<div class=\"{uid}_root\" style=\"font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;color:#0f172a;\">"
        f'<div style="display:flex;flex-wrap:wrap;gap:10px;">{kpis}</div>'
        + _dq_strip_html(dq, receipt)
        + _section_card(f"Top {top_n} AI Agent Repositories", "Ranked by 7-factor composite ecosystem_score", top_tbl)
        + _section_card("Discover Awesome Items", "Interactive explorer: Hidden Gems · Rising Newcomers · Category Champions · MCP Powerhouses", discovery_html)
        + '<div style="display:flex;flex-wrap:wrap;gap:14px;">'
        + f'<div style="flex:1.2 1 380px;">{_section_card("Category Distribution", "SQL View: v_category_summary", cat_tbl)}</div>'
        + f'<div style="flex:1 1 320px;">{_section_card("Exported Kaggle Dataset Artifacts", f"pkg v{pkg_v} · {art_n} files", art_tbl)}</div>'
        + "</div>"
        + '<div style="display:flex;flex-wrap:wrap;gap:14px;">'
        + f'<div style="flex:1 1 320px;">{_section_card("Top Languages", "Gold catalog primary language breakdown", lang_tbl)}</div>'
        + f'<div style="flex:1 1 320px;">{_section_card("Top Licenses", "SPDX license distribution across Gold repos", lic_tbl)}</div>'
        + "</div>"
        + '<div style="display:flex;flex-wrap:wrap;gap:14px;">'
        + f'<div style="flex:1 1 360px;">{_section_card("External Source Coverage", "SQL View: v_source_coverage", src_tbl)}</div>'
        + f'<div style="flex:1 1 360px;">{_section_card("Top 10 7-Day Momentum Movers", "SQL View: v_repo_momentum", mom_tbl)}</div>'
        + "</div>"
        + _section_card("Daily Ecosystem Trend (Last 7 Snapshots)", "SQL View: v_daily_ecosystem_trend", eco_tbl)
        + _section_card("Database Schema & Interactive ERD (DBML · ChartDB · tbls · Liam ERD)", "SQLite + SQLModel introspection -> chartdb_schema.json, tbls_schema.json & schema.dbml", chartdb_panel)
        + _section_card("Pipeline Health Telemetry", "SQL View: v_pipeline_health", health_tbl)
        + footer_html
        + "</div>"
    )
