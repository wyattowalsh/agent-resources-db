"""High-level Medallion pipeline orchestrator with per-source fault isolation."""
from __future__ import annotations

import polars as pl

from . import registry_ingest as _registry_ingest  # noqa: F401 — registers all 8 built-in external sources
from ._version import __version__
from .clients import (
    WORK_DIR,
    configure_runtime_logging,
    logger,
    publish_kaggle_dataset,
    resolve_runtime_secrets,
    utcnow,
    write_publish_receipt,
)
from .github_ingest import run_backfill_and_readmes, run_github_discovery_and_pruning
from .gold import build_gold_marts, run_stage
from .models import PipelineConfig, init_and_upgrade_alembic
from .plugins import SOURCE_REGISTRY, load_external_plugins, run_registered_sources


def run_pipeline(config: PipelineConfig | None = None) -> tuple[pl.DataFrame, dict[str, str]]:
    """Execute the full per-source fault-isolated Bronze -> Silver -> Gold Medallion pipeline.

    Discovers third-party plugins exposed via the ``agent_resources.plugins`` entry-point
    group and executes every built-in and custom source independently so one upstream outage
    never aborts sibling sources or Gold export.
    """
    cfg = config or PipelineConfig()
    started = utcnow()
    stage_errors: dict[str, str] = {}
    enabled_sources = set(cfg.only_sources) if cfg.only_sources else None

    configure_runtime_logging()
    resolve_runtime_secrets()
    load_external_plugins()
    if enabled_sources is not None:
        unknown = sorted(enabled_sources - set(SOURCE_REGISTRY))
        if unknown:
            raise ValueError(f"Unknown source plugin(s) in only_sources: {unknown}. Valid: {sorted(SOURCE_REGISTRY)}")
    init_and_upgrade_alembic(dataset_slug=cfg.kaggle_dataset_slug)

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
            enabled_names=enabled_sources,
            stage_errors=stage_errors,
            official_max_pages=cfg.official_mcp_max_pages,
            glama_max_pages=cfg.glama_max_pages,
            pulsemcp_max_pages=cfg.pulsemcp_max_pages,
            ttl_hours=cfg.registry_ttl_hours,
            reset_cursors=cfg.force_refetch,
        )
        run_registered_sources(
            group="directory_catalog",
            enabled_names=enabled_sources,
            stage_errors=stage_errors,
            mcpso_max_urls=cfg.mcpso_max_urls,
            ttl_hours=cfg.registry_ttl_hours,
            force_refetch=cfg.force_refetch,
        )
        run_registered_sources(
            group="custom",
            enabled_names=enabled_sources,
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

    gold_df = build_gold_marts(
        run_started_at=started,
        stage_errors=stage_errors,
        dataset_slug=cfg.kaggle_dataset_slug,
    )
    if cfg.publish_kaggle_dataset:
        import json

        if gold_df.height == 0:
            logger.error("Blocking Kaggle Dataset publish: Gold mart is empty (0 active repos).")
            stage_errors["publish_kaggle_dataset"] = "Blocked: Gold mart is empty (0 active repos)"
            write_publish_receipt(
                {
                    "published": False,
                    "dataset_slug": cfg.kaggle_dataset_slug,
                    "reason": "empty_gold_mart",
                    "version_notes": "",
                    "files_uploaded": [],
                    "dataset_url": f"https://www.kaggle.com/datasets/{cfg.kaggle_dataset_slug}",
                    "published_at": utcnow().isoformat(),
                },
                WORK_DIR,
            )
        else:
            manifest_path = WORK_DIR / "gold_manifest.json"
            dq_passed = False
            if manifest_path.exists():
                dq_passed = bool(json.loads(manifest_path.read_text(encoding="utf-8")).get("data_quality", {}).get("passed", False))
            if cfg.publish_only_if_dq_passed and not dq_passed:
                logger.error("Blocking Kaggle Dataset publish: Data Quality Gates failed (publish_only_if_dq_passed=True).")
                stage_errors["publish_kaggle_dataset"] = "Blocked: Data Quality Gates failed"
                write_publish_receipt(
                    {
                        "published": False,
                        "dataset_slug": cfg.kaggle_dataset_slug,
                        "reason": "dq_gate_failed",
                        "version_notes": "",
                        "files_uploaded": [],
                        "dataset_url": f"https://www.kaggle.com/datasets/{cfg.kaggle_dataset_slug}",
                        "published_at": utcnow().isoformat(),
                    },
                    WORK_DIR,
                )
            else:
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
