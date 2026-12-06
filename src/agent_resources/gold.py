"""Gold layer mart builder: 9-source merge, auto-taxonomy, velocity/freshness, and Parquet/CSV export."""
from __future__ import annotations

import json
import re
from datetime import datetime

import numpy as np
import polars as pl
from sqlmodel import Session, select

from .clients import WORK_DIR, logger, utcnow
from .github_ingest import minmax
from .models import (
    GoldAgentRepoMart,
    SilverRegistryListing,
    SilverRepo,
    SilverRepoReadme,
    SilverTopic,
    engine,
    finalize_sqlite_for_export,
)

ALL_SOURCES = (
    "official_mcp", "glama", "pulsemcp", "mcpso",
    "anthropic_official", "openai_official", "skills_sh", "agentic_awesome_skills",
)

TAXONOMY_RULES: list[tuple[str, re.Pattern]] = [
    ("mcp-server", re.compile(r"(mcp-server|model-context-protocol|\bmcp\b)", re.I)),
    ("agent-skills", re.compile(r"(agent-skill|claude-skill|codex-skill|cursor-skill|openclaw-skill|skill-md|awesome-skills)", re.I)),
    ("agent-plugin", re.compile(r"(agent-plugin|claude-code-plugin|codex-plugin|openclaw-plugin|hermes-plugin)", re.I)),
    ("agent-harness", re.compile(r"(agent-harness|harness-engineering|meta-harness|loop-engineering)", re.I)),
    ("coding-agent", re.compile(r"(coding-agent|claude-code|ai-coding|opencode|pi-coding|spec-driven)", re.I)),
    ("computer-browser-use", re.compile(r"(computer-use|browser-use|browser-agent|gui-agent|cua\b)", re.I)),
    ("memory-context", re.compile(r"(agent-memory|ai-memory|long-term-memory|context-engineering|agentic-rag)", re.I)),
    ("protocol-a2a", re.compile(r"(a2a-protocol|agent2agent|\ba2a\b)", re.I)),
    ("agent-framework", re.compile(r"(agent-framework|multi-agent|agent-orchestration|autonomous-agent)", re.I)),
]


def classify_repo(topics_json: str, desc: str, listing_types: list[str]) -> tuple[str, list[str]]:
    text = f"{topics_json} {desc or ''}"
    matched = [label for label, rx in TAXONOMY_RULES if rx.search(text)]
    if "mcp_server" in listing_types and "mcp-server" not in matched:
        matched.insert(0, "mcp-server")
    if "skill" in listing_types and "agent-skills" not in matched:
        matched.append("agent-skills")
    if "plugin" in listing_types and "agent-plugin" not in matched:
        matched.append("agent-plugin")
    return (matched[0] if matched else "general-ai-agent"), (matched or ["general-ai-agent"])


def build_gold_marts() -> pl.DataFrame:
    with Session(engine) as session:
        repos_rows = [r.model_dump() for r in session.exec(select(SilverRepo)).all()]
        reg_rows = [r.model_dump() for r in session.exec(select(SilverRegistryListing)).all()]
        rm_rows = [{"repo_id": r.repo_id, "readme_chars": r.readme_chars} for r in session.exec(select(SilverRepoReadme)).all()]
        topic_rows = [t.model_dump() for t in session.exec(select(SilverTopic)).all()]

    if not repos_rows:
        logger.warning("No SilverRepo rows found; skipping Gold mart build.")
        return pl.DataFrame()

    gh_clean = pl.DataFrame(repos_rows).filter((~pl.col("is_archived")) & (~pl.col("is_fork")))
    if gh_clean.height == 0:
        logger.warning("All SilverRepo rows are archived/forks; skipping Gold mart build.")
        return gh_clean
    rm_df = pl.DataFrame(rm_rows) if rm_rows else pl.DataFrame(schema={"repo_id": pl.Int64, "readme_chars": pl.Int64})

    reg_agg = (
        pl.DataFrame(reg_rows)
        .filter(pl.col("github_full_name_lower") != "")
        .group_by("github_full_name_lower")
        .agg(
            pl.col("source").unique().alias("sources"),
            pl.col("source").n_unique().alias("registry_source_count"),
            pl.len().alias("total_listings"),
            pl.col("listing_type").unique().alias("listing_types"),
            pl.col("is_official").any().alias("has_official_listing"),
            pl.col("downloads").sum().alias("total_downloads"),
            pl.col("registry_stars").max().alias("max_registry_stars"),
            pl.col("tools_count").sum().alias("total_tools"),
            pl.col("remotes_count").sum().alias("total_remotes"),
            pl.col("canonical_url").filter(pl.col("source") == "glama").unique().alias("glama_urls"),
            pl.col("canonical_url").filter(pl.col("canonical_url") != "").unique().alias("all_listing_urls"),
            pl.col("repo_subpath").filter(pl.col("repo_subpath") != "").unique().alias("monorepo_subpaths"),
        )
        if reg_rows
        else pl.DataFrame(
            schema={
                "github_full_name_lower": pl.String, "sources": pl.List(pl.String),
                "registry_source_count": pl.UInt32, "total_listings": pl.UInt32,
                "listing_types": pl.List(pl.String), "has_official_listing": pl.Boolean,
                "total_downloads": pl.Int64, "max_registry_stars": pl.Int64,
                "total_tools": pl.Int64, "total_remotes": pl.Int64,
                "glama_urls": pl.List(pl.String), "all_listing_urls": pl.List(pl.String),
                "monorepo_subpaths": pl.List(pl.String),
            }
        )
    )

    gold_df = (
        gh_clean.join(reg_agg, left_on="full_name_lower", right_on="github_full_name_lower", how="left")
        .join(rm_df, left_on="id", right_on="repo_id", how="left")
        .with_columns(
            pl.col("sources").fill_null(pl.lit([], dtype=pl.List(pl.String))),
            pl.col("listing_types").fill_null(pl.lit([], dtype=pl.List(pl.String))),
            pl.col("glama_urls").fill_null(pl.lit([], dtype=pl.List(pl.String))),
            pl.col("all_listing_urls").fill_null(pl.lit([], dtype=pl.List(pl.String))),
            pl.col("monorepo_subpaths").fill_null(pl.lit([], dtype=pl.List(pl.String))),
            pl.col("registry_source_count").fill_null(0).cast(pl.Int64),
            pl.col("total_listings").fill_null(0).cast(pl.Int64),
            pl.col("has_official_listing").fill_null(False),
            pl.col("total_downloads").fill_null(0).cast(pl.Int64),
            pl.col("total_tools").fill_null(0).cast(pl.Int64),
            pl.col("total_remotes").fill_null(0).cast(pl.Int64),
            pl.col("readme_chars").fill_null(0).cast(pl.Int64),
        )
        .with_columns(
            (pl.col("readme_chars") > 0).alias("has_readme"),
            *[pl.col("sources").list.contains(s).alias(f"is_on_{s}") for s in ALL_SOURCES],
        )
    )

    now_ts = utcnow()

    def _days_ago(iso_str: str) -> float:
        if not iso_str:
            return np.nan
        try:
            return max((now_ts - datetime.fromisoformat(iso_str.replace("Z", "+00:00"))).total_seconds() / 86400.0, 1.0)
        except Exception:
            return np.nan

    age_days = np.array([_days_ago(x) for x in gold_df["created_at"].to_list()], dtype=np.float64)
    push_days = np.array([_days_ago(x) for x in gold_df["pushed_at"].to_list()], dtype=np.float64)
    stars_arr = gold_df["stars"].to_numpy().astype(np.float64)
    dl_arr = gold_df["total_downloads"].to_numpy().astype(np.float64)
    reg_arr = gold_df["registry_source_count"].to_numpy().astype(np.float64)
    off_arr = gold_df["has_official_listing"].to_numpy().astype(np.float64)

    stars_per_day = np.round(np.where(np.isfinite(age_days), stars_arr / np.maximum(age_days, 7.0), 0.0), 3)
    freshness = np.where(np.isfinite(push_days), np.exp(-push_days / 120.0), 0.0)
    eco_score = np.round(
        0.35 * minmax(np.log1p(stars_arr))
        + 0.15 * minmax(np.log1p(stars_per_day))
        + 0.15 * minmax(np.log1p(dl_arr))
        + 0.15 * minmax(reg_arr)
        + 0.10 * off_arr
        + 0.10 * freshness,
        4,
    )

    primaries, all_cats = [], []
    for tj, desc, ltypes in zip(gold_df["topics_json"].to_list(), gold_df["description"].to_list(), gold_df["listing_types"].to_list()):
        p, cats = classify_repo(tj, desc, ltypes or [])
        primaries.append(p)
        all_cats.append(cats)

    gold_df = gold_df.with_columns(
        pl.Series("primary_category", primaries),
        pl.Series("categories", all_cats, dtype=pl.List(pl.String)),
        pl.Series("days_since_push", np.round(np.nan_to_num(push_days, nan=-1.0), 1)),
        pl.Series("stars_per_day", stars_per_day),
        pl.Series("ecosystem_score", eco_score),
    ).sort(["ecosystem_score", "stars"], descending=True)

    from sqlalchemy import delete as sa_delete

    with Session(engine) as session:
        # Rebuild Gold mart atomically so newly archived/deleted repos never linger
        session.exec(sa_delete(GoldAgentRepoMart))
        for row in gold_df.iter_rows(named=True):
            session.merge(
                GoldAgentRepoMart(
                    repo_id=int(row["id"]), full_name=row["full_name"],
                    primary_category=row["primary_category"], categories_json=json.dumps(row["categories"]),
                    stars=int(row["stars"]), stars_per_day=float(row["stars_per_day"]),
                    days_since_push=float(row["days_since_push"]), language=row["language"],
                    license_spdx=row["license_spdx"], has_readme=bool(row["has_readme"]),
                    readme_chars=int(row["readme_chars"]), registry_source_count=int(row["registry_source_count"]),
                    has_official_listing=bool(row["has_official_listing"]), total_listings=int(row["total_listings"]),
                    total_downloads=int(row["total_downloads"]), total_tools=int(row["total_tools"]),
                    total_remotes=int(row["total_remotes"]), sources_json=json.dumps(row["sources"]),
                    glama_urls_json=json.dumps(row["glama_urls"]), ecosystem_score=float(row["ecosystem_score"]),
                    discovery_source=row["discovery_source"], built_at=utcnow(),
                )
            )
        session.commit()

    gap_mart_df = (
        reg_agg.join(gh_clean.select(["full_name_lower"]), left_on="github_full_name_lower", right_on="full_name_lower", how="anti")
        .with_columns((pl.lit("https://github.com/") + pl.col("github_full_name_lower")).alias("github_url"))
        .sort(["has_official_listing", "registry_source_count", "max_registry_stars", "total_downloads"], descending=True)
    )

    gold_df.write_parquet(WORK_DIR / "gold_agent_repo_mart.parquet")
    gap_mart_df.write_parquet(WORK_DIR / "gold_registry_gap_mart.parquet")
    if topic_rows:
        pl.DataFrame(topic_rows).write_parquet(WORK_DIR / "gold_topic_governance_mart.parquet")

    list_cols = ["categories", "sources", "listing_types", "glama_urls", "all_listing_urls", "monorepo_subpaths"]
    gold_df.with_columns([pl.col(c).list.join(" | ") for c in list_cols if c in gold_df.columns]).write_csv(
        WORK_DIR / "gold_agent_repo_mart.csv"
    )

    finalize_sqlite_for_export()
    logger.success(
        f"Gold marts exported to {WORK_DIR} -> {gold_df.height:,} repos "
        f"(READMEs={gold_df.filter(pl.col('has_readme')).height:,}, "
        f"Official={gold_df.filter(pl.col('has_official_listing')).height:,}, "
        f"Gap={gap_mart_df.height:,})"
    )
    return gold_df
