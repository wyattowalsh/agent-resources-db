"""Gold layer mart builder: 9-source merge, damped velocity, auto-taxonomy, DQ gates, telemetry, and exports."""
from __future__ import annotations

import json
import uuid
from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
from sqlalchemy import delete as sa_delete
from sqlalchemy import text
from sqlmodel import Session, col, select

from ._version import __version__
from .chartdb import export_chartdb_artifacts
from .clients import (
    DB_PATH,
    IS_COLAB,
    IS_KAGGLE,
    KAGGLE_ARTIFACT_FILES,
    KAGGLE_DATASET_SLUG,
    WORK_DIR,
    close_all_clients,
    ensure_work_dirs,
    file_sha256,
    logger,
    utcnow,
)
from .github_ingest import robust_minmax
from .models import (
    BronzePipelineRun,
    DataQualityReport,
    GoldAgentRepoMart,
    GoldDailyEcosystemSnapshot,
    GoldDailyRepoSnapshot,
    SilverRegistryListing,
    SilverRepo,
    SilverRepoReadme,
    SilverTopic,
    create_analytical_views,
    engine,
    finalize_sqlite_for_export,
)
from .plugins import (
    SOURCE_REGISTRY,
    MetricSpec,
    TaxonomyRule,
    classify_with_registry,
    compute_metrics_and_score,
    list_metrics,
    list_sources,
    register_metric,
    register_taxonomy_rule,
)
from .schemas import (
    validate_daily_ecosystem_snapshots,
    validate_daily_repo_snapshots,
    validate_gold_mart,
    validate_registry_listings_mart,
    validate_topic_mart,
)

DEFAULT_SOURCES: tuple[str, ...] = (
    "official_mcp", "glama", "pulsemcp", "mcpso",
    "anthropic_official", "openai_official", "skills_sh", "agentic_awesome_skills",
)


def active_sources() -> tuple[str, ...]:
    """Return built-in sources plus any dynamically registered custom source plugins."""
    ordered = list(DEFAULT_SOURCES)
    for name in SOURCE_REGISTRY:
        if name not in ordered:
            ordered.append(name)
    return tuple(ordered)


# Register default taxonomy rules (extensible at runtime via register_taxonomy_rule)
for _rule in (
    TaxonomyRule(
        category="computer-browser-use",
        priority=10,
        pattern=r"(computer-use|browser-use|browser-agent|gui-agent|cua\b)",
        description="GUI, desktop, and browser automation agents.",
    ),
    TaxonomyRule(
        category="agent-plugin",
        priority=15,
        pattern=r"(agent-plugin|claude-code-plugin|claude-plugins|codex-plugin|openclaw-plugin|hermes-plugin)",
        listing_type_triggers=("plugin",),
        description="Installable plugins and marketplace extensions for AI coding/agent platforms.",
    ),
    TaxonomyRule(
        category="agent-skills",
        priority=20,
        pattern=r"(agent-skill|claude-skill|codex-skill|cursor-skill|openclaw-skill|skill-md|awesome-skills|[-/]skills\b)",
        listing_type_triggers=("skill",),
        description="Reusable agent skills, SKILL.md playbooks, and capability packs.",
    ),
    TaxonomyRule(
        category="agent-harness",
        priority=30,
        pattern=r"(agent-harness|harness-engineering|meta-harness|loop-engineering)",
        description="Execution harnesses, evaluation loops, and sandboxed agent runtimes.",
    ),
    TaxonomyRule(
        category="coding-agent",
        priority=35,
        pattern=r"(coding-agent|claude-code|gemini-cli|codex-cli|ai-coding|opencode|pi-coding|spec-driven)",
        description="Autonomous coding assistants, IDE agents, and software engineering workflows.",
    ),
    TaxonomyRule(
        category="memory-context",
        priority=25,
        pattern=r"(agent-memory|ai-memory|claude-mem|long-term-memory|context-engineering|agentic-rag)",
        description="Long-term memory layers, context engineering, and agentic RAG stores.",
    ),
    TaxonomyRule(
        category="protocol-a2a",
        priority=45,
        pattern=r"(a2a-protocol|agent2agent|\ba2a\b)",
        description="Agent-to-Agent (A2A) interoperability protocols and multi-agent messaging.",
    ),
    TaxonomyRule(
        category="mcp-server",
        priority=50,
        pattern=r"(mcp-server|model-context-protocol|\bmcp\b)",
        listing_type_triggers=("mcp_server",),
        description="Model Context Protocol servers, gateways, and MCP tool integrations.",
    ),
    TaxonomyRule(
        category="agent-framework",
        priority=60,
        pattern=r"(agent-framework|multi-agent|agent-orchestration|autonomous-agent)",
        description="General-purpose multi-agent orchestration frameworks and SDKs.",
    ),
):
    register_taxonomy_rule(_rule)


# Register default 7-factor ecosystem scoring metrics (weights auto-normalize to 1.0)
@register_metric(
    MetricSpec(
        name="stars_log",
        weight=0.30,
        description="Winsorized [P1, P99] normalized log1p(GitHub stars) measuring overall developer adoption.",
    )
)
def _metric_stars_log(df: pl.DataFrame, ctx: dict[str, np.ndarray]) -> np.ndarray:
    return robust_minmax(np.log1p(ctx["stars"]))


@register_metric(
    MetricSpec(
        name="velocity_log",
        weight=0.15,
        description="Winsorized [P1, P99] normalized log1p(Bayesian-damped stars/day) capturing sustained momentum.",
    )
)
def _metric_velocity_log(df: pl.DataFrame, ctx: dict[str, np.ndarray]) -> np.ndarray:
    return robust_minmax(np.log1p(ctx["stars_per_day"]))


@register_metric(
    MetricSpec(
        name="downloads_log",
        weight=0.15,
        description="Winsorized [P1, P99] normalized log1p(package downloads & skill installs) across registries.",
    )
)
def _metric_downloads_log(df: pl.DataFrame, ctx: dict[str, np.ndarray]) -> np.ndarray:
    return robust_minmax(np.log1p(ctx["total_downloads"]))


@register_metric(
    MetricSpec(
        name="registry_breadth",
        weight=0.15,
        description="Winsorized [P1, P99] normalized count of distinct external directories listing the repository.",
    )
)
def _metric_registry_breadth(df: pl.DataFrame, ctx: dict[str, np.ndarray]) -> np.ndarray:
    return robust_minmax(ctx["registry_source_count"])


@register_metric(
    MetricSpec(
        name="official_boost",
        weight=0.10,
        description="Binary boost (1.0) when listed in any official Anthropic, OpenAI, or MCP catalog.",
    )
)
def _metric_official_boost(df: pl.DataFrame, ctx: dict[str, np.ndarray]) -> np.ndarray:
    return ctx["has_official_listing"]


@register_metric(
    MetricSpec(
        name="freshness",
        weight=0.10,
        description="Exponential push recency decay with 90-day half-life exp(-days_since_push * ln(2) / 90).",
    )
)
def _metric_freshness(df: pl.DataFrame, ctx: dict[str, np.ndarray]) -> np.ndarray:
    return ctx["freshness"]


@register_metric(
    MetricSpec(
        name="license_bonus",
        weight=0.05,
        description="Binary signal (1.0) when the repository declares a recognized SPDX license.",
    )
)
def _metric_license_bonus(df: pl.DataFrame, ctx: dict[str, np.ndarray]) -> np.ndarray:
    return ctx["has_license"]


def classify_repo(
    topics_json: str, desc: str, listing_types: list[str], full_name: str = ""
) -> tuple[str, list[str]]:
    """Classify a repository into primary and secondary categories using the extensible taxonomy registry."""
    return classify_with_registry(topics_json, desc, listing_types, full_name=full_name)


def compute_source_coverage_regression(
    current_coverage: dict[str, int],
    prior_coverage: dict[str, int] | None,
    *,
    min_prior: int = 10,
    drop_ratio: float = 0.5,
) -> tuple[dict[str, dict[str, float | int | None]], list[str]]:
    """Compare per-source Gold coverage against the most recent prior UTC snapshot to flag silent scraper drops."""
    if not prior_coverage:
        return {}, []
    deltas: dict[str, dict[str, float | int | None]] = {}
    warnings: list[str] = []
    for src in sorted(set(current_coverage) | set(prior_coverage)):
        prev_n = int(prior_coverage.get(src, 0))
        curr_n = int(current_coverage.get(src, 0))
        delta = curr_n - prev_n
        pct_change = round(100.0 * delta / prev_n, 2) if prev_n > 0 else None
        deltas[src] = {"previous": prev_n, "current": curr_n, "delta": delta, "pct_change": pct_change}
        if prev_n >= min_prior and curr_n <= int(prev_n * drop_ratio):
            warnings.append(f"{src}: dropped from {prev_n:,} to {curr_n:,} ({pct_change:+.1f}%)")
    return deltas, warnings


def run_data_quality_gates(
    gold_df: pl.DataFrame,
    prior_source_coverage: dict[str, int] | None = None,
) -> dict:
    """Runs automated DQ assertions + Pandera Polars schema validation before packaging the Kaggle Dataset."""
    dup_repos = gold_df.height - gold_df["full_name_lower"].n_unique() if gold_df.height else 0
    archived_leaks = int(gold_df.filter(pl.col("is_archived") | pl.col("is_fork")).height) if gold_df.height else 0
    glama_missing_url = (
        int(gold_df.filter(pl.col("is_on_glama") & (pl.col("glama_urls").list.len() == 0)).height)
        if gold_df.height
        else 0
    )
    with engine.connect() as conn:
        fk_violations = len(conn.execute(text("PRAGMA foreign_key_check;")).fetchall())

    pandera_ok = True
    pandera_err = ""
    if gold_df.height > 0:
        try:
            validate_gold_mart(gold_df)
        except Exception as exc:
            pandera_ok = False
            pandera_err = str(exc)[:500]
            logger.error(f"Pandera GoldAgentRepoMartSchema validation failed: {exc}")

    source_coverage = {
        s: int(gold_df.filter(pl.col(f"is_on_{s}")).height) if (gold_df.height and f"is_on_{s}" in gold_df.columns) else 0
        for s in active_sources()
    }
    source_deltas, regression_warnings = compute_source_coverage_regression(source_coverage, prior_source_coverage)
    for warn in regression_warnings:
        logger.warning(f"Source coverage regression detected (non-blocking): {warn}")

    passed = (dup_repos == 0) and (archived_leaks == 0) and (glama_missing_url == 0) and (fk_violations == 0) and pandera_ok
    report_obj = DataQualityReport(
        passed=passed,
        checked_at=utcnow().isoformat(),
        gold_repo_count=int(gold_df.height),
        duplicate_full_name_lower=int(dup_repos),
        archived_or_fork_leaks=archived_leaks,
        glama_missing_attribution_url=glama_missing_url,
        sqlite_fk_violations=fk_violations,
        pandera_gold_valid=pandera_ok,
        pandera_error=pandera_err,
        source_coverage=source_coverage,
        source_coverage_deltas=source_deltas,
        source_regression_warnings=regression_warnings,
    )
    report = report_obj.model_dump()
    if passed:
        logger.success("Data Quality Gates + Pandera PASSED (0 dups, 0 leaks, 0 FK violations, 100% Glama attribution)")
    else:
        logger.error(f"Data Quality Gates FAILED: {report}")
    return report


def run_stage(stage_name: str, fn, stage_errors: dict[str, str], **kwargs) -> bool:
    """Fault-isolated stage runner so a single API outage never aborts Gold export & WAL checkpoint."""
    t0 = utcnow()
    try:
        fn(**kwargs)
        dt = (utcnow() - t0).total_seconds()
        logger.success(f"Stage '{stage_name}' completed in {dt:.1f}s")
        return True
    except Exception as e:
        dt = (utcnow() - t0).total_seconds()
        err = f"{type(e).__name__}: {e}"
        stage_errors[stage_name] = err
        logger.error(f"Stage '{stage_name}' failed after {dt:.1f}s ({err}); continuing pipeline.")
        return False


def build_gold_marts(
    run_started_at: datetime | None = None,
    stage_errors: dict[str, str] | None = None,
    dataset_slug: str = KAGGLE_DATASET_SLUG,
) -> pl.DataFrame:
    ensure_work_dirs()
    started = run_started_at or utcnow()
    run_id = f"run_{started.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    runtime_name = "kaggle" if IS_KAGGLE else ("colab" if IS_COLAB else "local")

    with Session(engine) as session:
        repos_rows = [r.model_dump() for r in session.exec(select(SilverRepo)).all()]
        reg_rows = [r.model_dump() for r in session.exec(select(SilverRegistryListing)).all()]
        rm_full_rows = [r.model_dump() for r in session.exec(select(SilverRepoReadme)).all()]
        topic_rows = [t.model_dump() for t in session.exec(select(SilverTopic)).all()]

    if not repos_rows:
        logger.warning("No SilverRepo rows found; skipping Gold mart build.")
        return pl.DataFrame()

    gh_clean = pl.DataFrame(repos_rows).filter((~pl.col("is_archived")) & (~pl.col("is_fork")))
    if gh_clean.height == 0:
        logger.warning("All SilverRepo rows are archived/forks; skipping Gold mart build.")
        return gh_clean

    rm_meta_df = (
        pl.DataFrame([{"repo_id": r["repo_id"], "readme_chars": r["readme_chars"]} for r in rm_full_rows])
        if rm_full_rows
        else pl.DataFrame(schema={"repo_id": pl.Int64, "readme_chars": pl.Int64})
    )

    if reg_rows:
        reg_gh_df = pl.DataFrame(reg_rows).filter(pl.col("github_full_name_lower") != "")
        # Sum within each (repo, source) for monorepos, then take max across sources to prevent cross-directory double-counting
        per_src_metrics = (
            reg_gh_df.group_by(["github_full_name_lower", "source"])
            .agg(
                pl.col("downloads").sum().alias("_src_downloads"),
                pl.col("tools_count").sum().alias("_src_tools"),
                pl.col("remotes_count").sum().alias("_src_remotes"),
            )
            .group_by("github_full_name_lower")
            .agg(
                pl.col("_src_downloads").max().alias("total_downloads"),
                pl.col("_src_tools").max().alias("total_tools"),
                pl.col("_src_remotes").max().alias("total_remotes"),
            )
        )
        reg_agg = (
            reg_gh_df.group_by("github_full_name_lower")
            .agg(
                pl.col("source").unique().alias("sources"),
                pl.col("source").n_unique().alias("registry_source_count"),
                pl.len().alias("total_listings"),
                pl.col("listing_type").unique().alias("listing_types"),
                pl.col("is_official").any().alias("has_official_listing"),
                pl.col("registry_stars").max().alias("max_registry_stars"),
                pl.col("canonical_url").filter((pl.col("source") == "glama") & (pl.col("canonical_url") != "")).unique().alias("glama_urls"),
                pl.col("canonical_url").filter(pl.col("canonical_url") != "").unique().alias("all_listing_urls"),
                pl.col("repo_subpath").filter(pl.col("repo_subpath") != "").unique().alias("monorepo_subpaths"),
            )
            .join(per_src_metrics, on="github_full_name_lower", how="left")
        )
    else:
        reg_agg = pl.DataFrame(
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

    gold_df = (
        gh_clean.join(reg_agg, left_on="full_name_lower", right_on="github_full_name_lower", how="left")
        .join(rm_meta_df, left_on="id", right_on="repo_id", how="left")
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
            ((pl.col("license_spdx") != "") & (pl.col("license_spdx") != "NOASSERTION")).alias("has_license"),
            *[pl.col("sources").list.contains(s).alias(f"is_on_{s}") for s in active_sources()],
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
    forks_arr = gold_df["forks"].to_numpy().astype(np.float64)
    dl_arr = gold_df["total_downloads"].to_numpy().astype(np.float64)
    reg_arr = gold_df["registry_source_count"].to_numpy().astype(np.float64)
    off_arr = gold_df["has_official_listing"].to_numpy().astype(np.float64)
    lic_arr = gold_df["has_license"].to_numpy().astype(np.float64)

    # Bayesian-damped velocity (age + 30d) prevents 3-day viral spikes from dominating mature tools
    stars_per_day = np.round(np.where(np.isfinite(age_days), stars_arr / (np.maximum(age_days, 1.0) + 30.0), 0.0), 3)
    fork_ratio = np.round(np.minimum(forks_arr / np.maximum(stars_arr, 1.0), 1.0), 4)
    is_active_90d = np.isfinite(push_days) & (push_days <= 90.0)
    # Exact 90-day half-life (push_days == 90 => freshness == 0.50), aligned with is_active_90d
    freshness = np.where(np.isfinite(push_days), np.exp(-push_days * np.log(2.0) / 90.0), 0.0)

    metric_ctx = {
        "stars": stars_arr,
        "forks": forks_arr,
        "stars_per_day": stars_per_day,
        "total_downloads": dl_arr,
        "registry_source_count": reg_arr,
        "has_official_listing": off_arr,
        "freshness": freshness,
        "has_license": lic_arr,
    }
    eco_score, extra_metric_cols = compute_metrics_and_score(gold_df, metric_ctx)

    primaries, all_cats = [], []
    for fn, tj, desc, ltypes in zip(
        gold_df["full_name"].to_list(),
        gold_df["topics_json"].to_list(),
        gold_df["description"].to_list(),
        gold_df["listing_types"].to_list(),
        strict=True,
    ):
        p, cats = classify_repo(tj, desc, ltypes or [], full_name=fn)
        primaries.append(p)
        all_cats.append(cats)

    gold_df = gold_df.with_columns(
        pl.Series("primary_category", primaries),
        pl.Series("categories", all_cats, dtype=pl.List(pl.String)),
        pl.Series("age_days", np.round(np.nan_to_num(age_days, nan=-1.0), 1)),
        pl.Series("days_since_push", np.round(np.nan_to_num(push_days, nan=-1.0), 1)),
        pl.Series("is_active_90d", is_active_90d.tolist(), dtype=pl.Boolean),
        pl.Series("stars_per_day", stars_per_day),
        pl.Series("fork_ratio", fork_ratio),
        pl.Series("ecosystem_score", eco_score),
        *[pl.Series(col_name, vals) for col_name, vals in extra_metric_cols.items()],
    ).sort(["ecosystem_score", "stars"], descending=True)

    # Materialize trailing up-to-7d momentum from prior daily snapshots (0 scoring weight; None on Day 1)
    snapshot_date = now_ts.strftime("%Y-%m-%d")
    today_d = date.fromisoformat(snapshot_date)
    cutoff_date = (today_d - timedelta(days=7)).isoformat()
    with Session(engine) as session:
        prior_snaps = session.exec(
            select(GoldDailyRepoSnapshot).where(col(GoldDailyRepoSnapshot.snapshot_date) < snapshot_date)
        ).all()

    has_any_prior = len(prior_snaps) > 0
    earliest_db_date = min((s.snapshot_date for s in prior_snaps), default="")
    has_pre_cutoff = any(s.snapshot_date < cutoff_date for s in prior_snaps)
    window_start = cutoff_date if has_pre_cutoff else earliest_db_date
    seen_at_window_start = {s.repo_id for s in prior_snaps if s.snapshot_date <= window_start} if has_any_prior else set()
    baseline_by_repo: dict[int, GoldDailyRepoSnapshot] = {}
    for snap in prior_snaps:
        if snap.snapshot_date >= cutoff_date:
            cur_base = baseline_by_repo.get(snap.repo_id)
            if cur_base is None or snap.snapshot_date < cur_base.snapshot_date:
                baseline_by_repo[snap.repo_id] = snap

    mom_win: list[int] = []
    stars_d7: list[int | None] = []
    dl_d7: list[int | None] = []
    rank_d7: list[int | None] = []
    new_7d: list[bool] = []
    for rank_idx, row in enumerate(gold_df.iter_rows(named=True), start=1):
        rid = int(row["id"])
        base = baseline_by_repo.get(rid)
        if base is not None:
            mom_win.append((today_d - date.fromisoformat(base.snapshot_date)).days)
            stars_d7.append(int(row["stars"]) - int(base.stars))
            dl_d7.append(int(row["total_downloads"]) - int(base.total_downloads))
            rank_d7.append(int(base.rank_overall) - rank_idx)
            new_7d.append(rid not in seen_at_window_start)
        else:
            mom_win.append(0)
            stars_d7.append(None)
            dl_d7.append(None)
            rank_d7.append(None)
            new_7d.append(has_any_prior)

    gold_df = gold_df.with_columns(
        pl.Series("momentum_window_days", mom_win, dtype=pl.Int64),
        pl.Series("stars_delta_7d", stars_d7, dtype=pl.Int64),
        pl.Series("downloads_delta_7d", dl_d7, dtype=pl.Int64),
        pl.Series("rank_delta_7d", rank_d7, dtype=pl.Int64),
        pl.Series("is_new_7d", new_7d, dtype=pl.Boolean),
    )

    # Atomic bulk rebuild of GoldAgentRepoMart using add_all (5-10x faster than merge)
    gold_objects = [
        GoldAgentRepoMart(
            repo_id=int(row["id"]), full_name=row["full_name"],
            primary_category=row["primary_category"], categories_json=json.dumps(row["categories"]),
            stars=int(row["stars"]), stars_per_day=float(row["stars_per_day"]),
            fork_ratio=float(row["fork_ratio"]), age_days=float(row["age_days"]),
            days_since_push=float(row["days_since_push"]), is_active_90d=bool(row["is_active_90d"]),
            language=row["language"], license_spdx=row["license_spdx"], has_license=bool(row["has_license"]),
            has_readme=bool(row["has_readme"]), readme_chars=int(row["readme_chars"]),
            registry_source_count=int(row["registry_source_count"]),
            has_official_listing=bool(row["has_official_listing"]),
            total_listings=int(row["total_listings"]), total_downloads=int(row["total_downloads"]),
            total_tools=int(row["total_tools"]), total_remotes=int(row["total_remotes"]),
            sources_json=json.dumps(row["sources"]), glama_urls_json=json.dumps(row["glama_urls"]),
            ecosystem_score=float(row["ecosystem_score"]),
            momentum_window_days=int(row["momentum_window_days"]),
            stars_delta_7d=row["stars_delta_7d"],
            downloads_delta_7d=row["downloads_delta_7d"],
            rank_delta_7d=row["rank_delta_7d"],
            is_new_7d=bool(row["is_new_7d"]),
            custom_metrics_json=json.dumps({col: float(row[col]) for col in extra_metric_cols}),
            discovery_source=row["discovery_source"],
            built_at=utcnow(),
        )
        for row in gold_df.iter_rows(named=True)
    ]

    prior_source_coverage: dict[str, int] | None = None
    with Session(engine) as session:
        session.exec(sa_delete(GoldAgentRepoMart))
        session.add_all(gold_objects)
        session.commit()
        prev_eco = session.exec(
            select(GoldDailyEcosystemSnapshot)
            .where(col(GoldDailyEcosystemSnapshot.snapshot_date) < snapshot_date)
            .order_by(col(GoldDailyEcosystemSnapshot.snapshot_date).desc())
        ).first()
        if prev_eco and prev_eco.source_coverage_json:
            try:
                parsed_cov = json.loads(prev_eco.source_coverage_json)
                if isinstance(parsed_cov, dict):
                    prior_source_coverage = {str(k): int(v) for k, v in parsed_cov.items()}
            except Exception:
                prior_source_coverage = None

    create_analytical_views()
    dq_report = run_data_quality_gates(gold_df, prior_source_coverage=prior_source_coverage)

    # Record run telemetry + idempotent UTC daily snapshots (per-repo & macro ecosystem)
    stage_errs = stage_errors if stage_errors is not None else {}
    finished = utcnow()
    approved_topics_n = sum(1 for t in topic_rows if t.get("status") == "keep")

    gap_mart_df = (
        reg_agg.join(gh_clean.select(["full_name_lower"]), left_on="github_full_name_lower", right_on="full_name_lower", how="anti")
        .with_columns((pl.lit("https://github.com/") + pl.col("github_full_name_lower")).alias("github_url"))
        .sort(["has_official_listing", "registry_source_count", "max_registry_stars", "total_downloads"], descending=True)
    )
    cat_counts = dict(gold_df.group_by("primary_category").len().sort("len", descending=True).iter_rows())
    active_90d_n = int(gold_df.filter(pl.col("is_active_90d")).height)
    official_n = int(gold_df.filter(pl.col("has_official_listing")).height)
    readmes_n = int(gold_df.filter(pl.col("has_readme")).height)
    total_stars_sum = int(gold_df["stars"].sum())
    total_dl_sum = int(gold_df["total_downloads"].sum())
    median_stars_val = round(float(np.median(stars_arr)) if stars_arr.size else 0.0, 1)

    daily_repo_snaps = [
        GoldDailyRepoSnapshot(
            snapshot_date=snapshot_date,
            repo_id=int(row["id"]),
            full_name=row["full_name"],
            primary_category=row["primary_category"],
            stars=int(row["stars"]),
            forks=int(row["forks"]),
            open_issues=int(row["open_issues"]),
            stars_per_day=float(row["stars_per_day"]),
            is_active_90d=bool(row["is_active_90d"]),
            registry_source_count=int(row["registry_source_count"]),
            total_downloads=int(row["total_downloads"]),
            ecosystem_score=float(row["ecosystem_score"]),
            rank_overall=rank_idx,
        )
        for rank_idx, row in enumerate(gold_df.iter_rows(named=True), start=1)
    ]
    daily_eco_snap = GoldDailyEcosystemSnapshot(
        snapshot_date=snapshot_date,
        repos_total=int(gold_df.height),
        active_90d_repos=active_90d_n,
        official_repos=official_n,
        readmes_cached=readmes_n,
        listings_total=len(reg_rows),
        gap_repos=int(gap_mart_df.height),
        total_stars=total_stars_sum,
        total_downloads=total_dl_sum,
        median_stars=median_stars_val,
        category_counts_json=json.dumps(cat_counts),
        source_coverage_json=json.dumps(dq_report["source_coverage"]),
        built_at=finished,
    )

    with Session(engine) as session:
        session.exec(sa_delete(GoldDailyRepoSnapshot).where(col(GoldDailyRepoSnapshot.snapshot_date) == snapshot_date))
        session.add_all(daily_repo_snaps)
        session.merge(daily_eco_snap)
        session.commit()
        all_repo_snaps = [s.model_dump() for s in session.exec(select(GoldDailyRepoSnapshot)).all()]
        all_eco_snaps = [s.model_dump() for s in session.exec(select(GoldDailyEcosystemSnapshot)).all()]

    try:
        gold_df.write_parquet(WORK_DIR / "gold_agent_repo_mart.parquet")
        gap_mart_df.write_parquet(WORK_DIR / "gold_registry_gap_mart.parquet")
        if reg_rows:
            listings_mart_df = (
                pl.DataFrame(reg_rows)
                .join(
                    gold_df.select([
                        pl.col("full_name_lower").alias("_g_key"),
                        pl.col("stars").alias("repo_stars"),
                        pl.col("primary_category").alias("repo_primary_category"),
                        pl.col("ecosystem_score").alias("repo_ecosystem_score"),
                    ]),
                    left_on="github_full_name_lower",
                    right_on="_g_key",
                    how="left",
                )
                .sort(["is_official", "downloads", "repo_stars"], descending=True, nulls_last=True)
            )
            try:
                validate_registry_listings_mart(listings_mart_df)
            except Exception as exc:
                stage_errs["validate_registry_listings_mart"] = f"{type(exc).__name__}: {exc}"
                dq_report["passed"] = False
                dq_report["pandera_error"] = (dq_report.get("pandera_error") or f"listings_mart: {exc}")[:500]
                logger.error(f"Registry listings mart Pandera validation failed: {exc}")
            listings_mart_df.write_parquet(WORK_DIR / "gold_registry_listings_mart.parquet")
        if all_repo_snaps:
            repo_snaps_df = pl.DataFrame(all_repo_snaps).sort(["snapshot_date", "rank_overall"])
            try:
                validate_daily_repo_snapshots(repo_snaps_df)
            except Exception as exc:
                stage_errs["validate_daily_repo_snapshots"] = f"{type(exc).__name__}: {exc}"
                dq_report["passed"] = False
                dq_report["pandera_error"] = (dq_report.get("pandera_error") or f"daily_repo_snapshots: {exc}")[:500]
                logger.error(f"Daily repo snapshots Pandera validation failed: {exc}")
            repo_snaps_df.write_parquet(WORK_DIR / "gold_daily_repo_snapshots.parquet")
        if all_eco_snaps:
            eco_snaps_df = pl.DataFrame(all_eco_snaps).sort("snapshot_date")
            try:
                validate_daily_ecosystem_snapshots(eco_snaps_df)
            except Exception as exc:
                stage_errs["validate_daily_ecosystem_snapshots"] = f"{type(exc).__name__}: {exc}"
                dq_report["passed"] = False
                dq_report["pandera_error"] = (dq_report.get("pandera_error") or f"daily_ecosystem_snapshots: {exc}")[:500]
                logger.error(f"Daily ecosystem snapshots Pandera validation failed: {exc}")
            eco_snaps_df.write_parquet(WORK_DIR / "gold_daily_ecosystem_snapshots.parquet")
        if topic_rows:
            topic_df = pl.DataFrame(topic_rows)
            try:
                validate_topic_mart(topic_df)
            except Exception as exc:
                logger.warning(f"Topic governance Pandera check warning: {exc}")
            topic_df.write_parquet(WORK_DIR / "gold_topic_governance_mart.parquet")
        if rm_full_rows:
            pl.DataFrame(rm_full_rows).join(
                gold_df.select(["id", "full_name", "primary_category", "stars", "ecosystem_score"]),
                left_on="repo_id", right_on="id", how="inner",
            ).sort("ecosystem_score", descending=True).write_parquet(WORK_DIR / "silver_repo_readmes.parquet")

        # Persist BronzePipelineRun after ALL Pandera gates so SQLite telemetry matches gold_manifest.json
        run_status = "success" if (dq_report["passed"] and not stage_errs) else "partial"
        with Session(engine) as session:
            session.add(
                BronzePipelineRun(
                    run_id=run_id,
                    runtime=runtime_name,
                    started_at=started,
                    finished_at=finished,
                    duration_s=round((finished - started).total_seconds(), 2),
                    status=run_status,
                    repos_total=int(gold_df.height),
                    listings_total=len(reg_rows),
                    topics_approved=approved_topics_n,
                    readmes_cached=len(rm_full_rows),
                    dq_passed=bool(dq_report["passed"]),
                    notes_json=json.dumps(
                        {
                            "source_coverage": dq_report["source_coverage"],
                            "source_regression_warnings": dq_report["source_regression_warnings"],
                            "stage_errors": stage_errs,
                        }
                    ),
                )
            )
            session.commit()

        list_cols = ["categories", "sources", "listing_types", "glama_urls", "all_listing_urls", "monorepo_subpaths"]
        gold_df.with_columns([pl.col(c).list.join(" | ") for c in list_cols if c in gold_df.columns]).write_csv(
            WORK_DIR / "gold_agent_repo_mart.csv"
        )

        # Prepare connected Kaggle Dataset metadata right in WORK_DIR with live stats & quickstart
        dataset_meta = {
            "title": "AI Agent Resources DB (GitHub + MCP + Skills Medallion)",
            "id": dataset_slug,
            "licenses": [{"name": "MIT"}],
            "subtitle": "Daily-updated Medallion SQLite + Parquet catalog of AI agent repos, MCP servers, skills, and plugins.",
            "description": (
                f"Continuously refreshed Medallion (Bronze/Silver/Gold) SQLite database and Parquet marts "
                f"(schema v3.0.0, pkg v{__version__}, snapshot {snapshot_date}) indexing "
                f"{gold_df.height:,} active GitHub repos, {len(reg_rows):,} external registry listings, "
                f"and {len(all_eco_snaps)} daily snapshot(s) across Official MCP Registry, Glama.ai, "
                f"PulseMCP (via mcptoplist.com CC BY 4.0), Anthropic Official, OpenAI Official, skills.sh, mcp.so, and sickn33/agentic-awesome-skills.\n\n"
                f"Quickstart (Polars): `pl.read_parquet('gold_agent_repo_mart.parquet')` or "
                f"`pl.read_parquet('gold_registry_listings_mart.parquet')`.\n"
                f"Quickstart (SQLite — 13 analytical views): `SELECT * FROM v_hidden_gems LIMIT 20;` or `SELECT * FROM v_mcp_powerhouses LIMIT 20;` on `agent_resources_medallion.db`.\n"
                f"Schema Diagrams (DBML / ChartDB / tbls / Liam ERD): import `chartdb_schema.json` into https://github.com/chartdb/chartdb, "
                f"`schema.dbml` into https://dbdiagram.io, or `tbls_schema.json` into https://github.com/k1LoW/tbls & https://github.com/liam-hq/liam.\n\n"
                f"Attribution: MCP directory data includes records from Glama (https://glama.ai, canonical glama_url preserved) "
                f"and MCP Ecosystem Dataset, mcptoplist.com (CC BY 4.0, https://mcptoplist.com)."
            ),
        }
        (WORK_DIR / "dataset-metadata.json").write_text(json.dumps(dataset_meta, indent=2), encoding="utf-8")
    finally:
        finalize_sqlite_for_export()
        close_all_clients()

    if DB_PATH.exists():
        export_chartdb_artifacts(db_path=DB_PATH, work_dir=WORK_DIR)

    top_langs = dict(gold_df.filter(pl.col("language") != "").group_by("language").len().sort("len", descending=True).head(12).iter_rows())
    top_lics = dict(
        gold_df.filter((pl.col("license_spdx") != "") & (pl.col("license_spdx") != "NOASSERTION"))
        .group_by("license_spdx")
        .len()
        .sort("len", descending=True)
        .head(10)
        .iter_rows()
    )
    db_mb = round(DB_PATH.stat().st_size / (1024 * 1024), 2) if DB_PATH.exists() else 0.0

    artifact_manifest = {
        fname: {
            "size_mb": round((WORK_DIR / fname).stat().st_size / (1024 * 1024), 3),
            "sha256_prefix": file_sha256(WORK_DIR / fname)[:12],
        }
        for fname in KAGGLE_ARTIFACT_FILES
        if fname != "gold_manifest.json" and (WORK_DIR / fname).exists()
    }

    manifest = {
        "schema_version": "3.0.0",
        "package_version": __version__,
        "alembic_revision": "0001_medallion",
        "snapshot_date": snapshot_date,
        "snapshot_days_retained": len(all_eco_snaps),
        "run_id": run_id,
        "runtime": runtime_name,
        "status": "success" if (dq_report["passed"] and not stage_errs) else "partial",
        "built_at": finished.isoformat(),
        "sqlite_size_mb": db_mb,
        "stage_errors": stage_errs,
        "category_counts": cat_counts,
        "top_languages": top_langs,
        "top_licenses": top_lics,
        "registered_sources": [s.model_dump() for s in list_sources()],
        "registered_metrics": [m.model_dump() for m in list_metrics()],
        "artifacts": artifact_manifest,
        "attribution": "MCP directory data includes records from Glama (https://glama.ai; canonical glama_url preserved) and MCP Ecosystem Dataset, mcptoplist.com (CC BY 4.0, https://mcptoplist.com).",
        "data_quality": dq_report,
    }
    (WORK_DIR / "gold_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    logger.success(
        f"Gold marts exported to {WORK_DIR} -> {gold_df.height:,} repos "
        f"(Active90d={gold_df.filter(pl.col('is_active_90d')).height:,}, "
        f"READMEs={gold_df.filter(pl.col('has_readme')).height:,}, "
        f"Official={gold_df.filter(pl.col('has_official_listing')).height:,}, "
        f"Gap={gap_mart_df.height:,})"
    )
    return gold_df
