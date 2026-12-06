"""Agent Resources Medallion Lakehouse package."""
from __future__ import annotations

from ._version import __version__
from .models import DataQualityReport, PipelineConfig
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
    "run_pipeline",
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
