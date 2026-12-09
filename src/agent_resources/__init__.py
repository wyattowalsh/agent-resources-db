"""Agent Resources Medallion Lakehouse package."""
from __future__ import annotations

from ._version import __version__
from .chartdb import (
    export_chartdb_artifacts,
    export_schema_artifacts,
    generate_dbml,
    introspect_sqlite_for_chartdb,
    introspect_sqlite_for_tbls,
)
from .display import render_dashboard_html
from .models import DataQualityReport, PipelineConfig, PublishReceipt
from .pipeline import run_pipeline
from .plugins import (
    METRIC_REGISTRY,
    SOURCE_REGISTRY,
    TAXONOMY_REGISTRY,
    MetricSpec,
    SourceSpec,
    TaxonomyRule,
    classify_with_registry,
    compute_metrics_and_score,
    list_metrics,
    list_sources,
    list_taxonomy_rules,
    load_external_plugins,
    register_metric,
    register_source,
    register_taxonomy_rule,
    run_registered_sources,
)

__all__ = [
    "__version__",
    "DataQualityReport",
    "PipelineConfig",
    "PublishReceipt",
    "run_pipeline",
    "export_schema_artifacts",
    "export_chartdb_artifacts",
    "introspect_sqlite_for_chartdb",
    "introspect_sqlite_for_tbls",
    "generate_dbml",
    "render_dashboard_html",
    "METRIC_REGISTRY",
    "SOURCE_REGISTRY",
    "TAXONOMY_REGISTRY",
    "MetricSpec",
    "SourceSpec",
    "TaxonomyRule",
    "classify_with_registry",
    "compute_metrics_and_score",
    "list_metrics",
    "list_sources",
    "list_taxonomy_rules",
    "load_external_plugins",
    "register_metric",
    "register_source",
    "register_taxonomy_rule",
    "run_registered_sources",
]
