"""High-level Medallion pipeline orchestrator with per-source fault isolation."""
from __future__ import annotations

import polars as pl

from . import registry_ingest as _registry_ingest  # noqa: F401 — registers all 8 built-in external sources
from ._version import __version__
from .clients import configure_runtime_logging, logger, publish_kaggle_dataset, resolve_runtime_secrets, utcnow
from .github_ingest import run_backfill_and_readmes, run_github_discovery_and_pruning
from .gold import build_gold_marts, run_stage
from .models import PipelineConfig, init_and_upgrade_alembic
from .plugins import load_external_plugins, run_registered_sources


def run_pipeline(config: PipelineConfig | None = None) -> tuple[pl.DataFrame, dict[str, str]]:
    """Execute the full per-source fault-isolated Bronze -> Silver -> Gold Medallion pipeline.

    Discovers third-party plugins exposed via the ``agent_resources.plugins`` entry-point
    group and executes every built-in and custom source independently so one upstream outage
    never aborts sibling sources or Gold export.
    """
    cfg = config or PipelineConfig()
    started = utcnow()
    stage_errors: dict[str, str] = {}

    configure_runtime_logging()
    resolve_runtime_secrets()
    load_external_plugins()
    init_and_upgrade_alembic()

    if not cfg.skip_github:
        run_stage(
            "github_discovery_pruning",
            run_github_discovery_and_pruning,
            stage_errors,
            pages_per_seed=cfg.github_pages_per_seed,
            top_candidates=cfg.top_topic_candidates,
            harvest_top_k=cfg.harvest_top_k_topics,
            min_stars=cfg.min_repo_stars,
            ttl_hours=cfg.github_topic_ttl_hours,
            force_refetch=cfg.force_refetch,
        )

    if not cfg.skip_registries:
        run_registered_sources(
            group="mcp_registry",
            stage_errors=stage_errors,
            official_max_pages=cfg.official_mcp_max_pages,
            glama_max_pages=cfg.glama_max_pages,
            pulsemcp_max_pages=cfg.pulsemcp_max_pages,
            ttl_hours=cfg.registry_ttl_hours,
            reset_cursors=cfg.force_refetch,
        )
        run_registered_sources(
            group="directory_catalog",
            stage_errors=stage_errors,
            mcpso_max_urls=cfg.mcpso_max_urls,
            ttl_hours=cfg.registry_ttl_hours,
            force_refetch=cfg.force_refetch,
        )
        run_registered_sources(
            group="custom",
            stage_errors=stage_errors,
            ttl_hours=cfg.registry_ttl_hours,
            force_refetch=cfg.force_refetch,
        )

    run_stage(
        "backfill_and_readmes",
        run_backfill_and_readmes,
        stage_errors,
        backfill_top_n=cfg.backfill_top_n,
        refresh_stale_top_n=cfg.refresh_stale_top_n,
        stale_ttl_hours=cfg.stale_repo_ttl_hours,
        readme_top_n=cfg.readme_top_n,
        cache_ttl_hours=cfg.backfill_ttl_hours,
    )

    gold_df = build_gold_marts(run_started_at=started, stage_errors=stage_errors)
    if cfg.publish_kaggle_dataset and gold_df.height > 0:
        version_notes = f"v{__version__} refresh: {gold_df.height:,} Gold repos ({utcnow().strftime('%Y-%m-%d %H:%M UTC')})"
        run_stage(
            "publish_kaggle_dataset",
            publish_kaggle_dataset,
            stage_errors,
            dataset_slug=cfg.kaggle_dataset_slug,
            version_notes=version_notes,
        )
    if stage_errors:
        logger.warning(f"Pipeline completed with partial stage errors: {stage_errors}")
    return gold_df, stage_errors
