"""Extensible plugin registry for data sources, Gold scoring metrics, and taxonomy classifiers.

Adding a new data source, Gold metric, or taxonomy category requires zero edits to
``pipeline.py``, ``gold.py``, or ``models.py`` — decorate a function with
``@register_source`` / ``@register_metric`` or call ``register_taxonomy_rule(...)``.
Third-party packages can also expose plugins via the ``agent_resources.plugins``
entry-point group in ``pyproject.toml``.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from importlib.metadata import entry_points
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from .clients import logger, utcnow


class SourceSpec(BaseModel):
    """Declarative metadata for a pluggable external data source."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(
        min_length=2,
        pattern=r"^[a-z][a-z0-9_]*$",
        description="Canonical snake_case source identifier (e.g. 'official_mcp', 'glama', 'smithery').",
    )
    label: str = Field(min_length=1, description="Human-readable display name for logs and manifests.")
    group: Literal["mcp_registry", "directory_catalog", "github_discovery", "custom"] = Field(
        default="custom",
        description="Logical ingestion group controlling pipeline execution ordering.",
    )
    is_official: bool = Field(
        default=False,
        description="Whether records from this source count toward the Gold has_official_listing signal.",
    )
    requires_secret: str | None = Field(
        default=None,
        description="Optional environment/Kaggle secret name required to query this source (None if credential-free).",
    )
    default_ttl_hours: float = Field(
        default=24.0,
        ge=0.0,
        description="Default Bronze cache freshness window in hours before re-fetching.",
    )
    attribution_url: str | None = Field(
        default=None,
        description="Optional attribution URL required by the upstream source's data license.",
    )
    description: str = Field(min_length=1, description="Concise summary of what this source ingests.")


class MetricSpec(BaseModel):
    """Declarative metadata for a pluggable Gold scoring factor or derived metric."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(
        min_length=2,
        pattern=r"^[a-z][a-z0-9_]*$",
        description="Canonical snake_case metric identifier (e.g. 'stars_log', 'freshness').",
    )
    weight: float = Field(
        default=0.0,
        ge=0.0,
        description="Non-negative weight in ecosystem_score (positive weights auto-normalize to 1.0; 0.0 = derived column only).",
    )
    output_column: str | None = Field(
        default=None,
        description="Optional Polars column name to materialize directly into gold_agent_repo_mart.",
    )
    description: str = Field(min_length=1, description="Concise explanation of the metric formula and purpose.")


class TaxonomyRule(BaseModel):
    """Declarative auto-classification rule for assigning agentic taxonomy categories."""

    model_config = ConfigDict(frozen=True)

    category: str = Field(min_length=2, description="Canonical kebab-case taxonomy category slug.")
    priority: int = Field(default=50, ge=0, description="Priority order (lower number wins primary_category).")
    pattern: str = Field(min_length=1, description="Case-insensitive regex pattern matched against topics and description.")
    listing_type_triggers: tuple[str, ...] = Field(
        default=(),
        description="SilverRegistryListing.listing_type values that automatically assign this category.",
    )
    description: str = Field(min_length=1, description="Concise summary of repositories belonging to this category.")


SourceRunner = Callable[..., Any]
MetricFn = Callable[[pl.DataFrame, dict[str, np.ndarray]], np.ndarray]

SOURCE_REGISTRY: dict[str, tuple[SourceSpec, SourceRunner]] = {}
METRIC_REGISTRY: dict[str, tuple[MetricSpec, MetricFn]] = {}
TAXONOMY_REGISTRY: dict[str, tuple[TaxonomyRule, re.Pattern[str]]] = {}


def register_source(spec: SourceSpec) -> Callable[[SourceRunner], SourceRunner]:
    """Decorator registering an ingestion callable under ``SOURCE_REGISTRY``."""

    def _decorator(fn: SourceRunner) -> SourceRunner:
        SOURCE_REGISTRY[spec.name] = (spec, fn)
        return fn

    return _decorator


def unregister_source(name: str) -> bool:
    """Remove a registered source by name (useful for tests or selective runs)."""
    return SOURCE_REGISTRY.pop(name, None) is not None


def list_sources(group: str | None = None) -> list[SourceSpec]:
    """Return registered ``SourceSpec`` objects, optionally filtered by group."""
    specs = [spec for spec, _ in SOURCE_REGISTRY.values()]
    if group is not None:
        specs = [s for s in specs if s.group == group]
    return specs


def run_registered_sources(
    group: str | None = None,
    *,
    enabled_names: set[str] | None = None,
    stage_errors: dict[str, str] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Execute registered source runners with fault isolation, returning per-source outcomes."""
    results: dict[str, Any] = {}
    errors = stage_errors if stage_errors is not None else {}
    for name, (spec, runner) in list(SOURCE_REGISTRY.items()):
        if group is not None and spec.group != group:
            continue
        if enabled_names is not None and name not in enabled_names:
            continue
        t0 = utcnow()
        try:
            results[name] = runner(**kwargs)
            dt = (utcnow() - t0).total_seconds()
            logger.success(f"Source plugin '{name}' completed in {dt:.1f}s")
        except Exception as exc:
            dt = (utcnow() - t0).total_seconds()
            errors[f"source:{name}"] = f"{type(exc).__name__}: {exc}"
            logger.error(f"Source plugin '{name}' failed after {dt:.1f}s ({exc}); continuing.")
            results[name] = None
    return results


def register_metric(spec: MetricSpec) -> Callable[[MetricFn], MetricFn]:
    """Decorator registering a vectorized Gold metric callable under ``METRIC_REGISTRY``."""

    def _decorator(fn: MetricFn) -> MetricFn:
        METRIC_REGISTRY[spec.name] = (spec, fn)
        return fn

    return _decorator


def unregister_metric(name: str) -> bool:
    """Remove a registered metric by name."""
    return METRIC_REGISTRY.pop(name, None) is not None


def list_metrics() -> list[MetricSpec]:
    """Return all registered ``MetricSpec`` definitions."""
    return [spec for spec, _ in METRIC_REGISTRY.values()]


def compute_metrics_and_score(
    df: pl.DataFrame,
    context: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute all registered Gold metrics and return ``(ecosystem_score, extra_columns)``.

    Positive metric weights automatically normalize to sum to ``1.0``, keeping
    ``ecosystem_score`` strictly within ``[0.0, 1.0]`` even when custom metrics are added.
    """
    n = df.height
    if n == 0:
        return np.zeros(0, dtype=np.float64), {}

    weighted_terms: list[tuple[float, np.ndarray]] = []
    extra_columns: dict[str, np.ndarray] = {}

    for spec, fn in METRIC_REGISTRY.values():
        arr = np.asarray(fn(df, context), dtype=np.float64)
        if arr.shape != (n,):
            raise ValueError(f"Metric '{spec.name}' returned shape {arr.shape}, expected ({n},)")
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
        if spec.output_column:
            extra_columns[spec.output_column] = arr
        if spec.weight > 0.0:
            weighted_terms.append((spec.weight, np.clip(arr, 0.0, 1.0)))

    total_weight = sum(w for w, _ in weighted_terms)
    if total_weight <= 0.0:
        return np.zeros(n, dtype=np.float64), extra_columns

    score = np.zeros(n, dtype=np.float64)
    for w, arr in weighted_terms:
        score += (w / total_weight) * arr
    return np.round(np.clip(score, 0.0, 1.0), 4), extra_columns


def register_taxonomy_rule(rule: TaxonomyRule) -> TaxonomyRule:
    """Register or replace an auto-classification taxonomy rule."""
    TAXONOMY_REGISTRY[rule.category] = (rule, re.compile(rule.pattern, re.IGNORECASE))
    return rule


def unregister_taxonomy_rule(category: str) -> bool:
    """Remove a registered taxonomy rule by category slug."""
    return TAXONOMY_REGISTRY.pop(category, None) is not None


def list_taxonomy_rules() -> list[TaxonomyRule]:
    """Return registered ``TaxonomyRule`` objects sorted by ascending priority."""
    return [rule for rule, _ in sorted(TAXONOMY_REGISTRY.values(), key=lambda pair: (pair[0].priority, pair[0].category))]


def classify_with_registry(
    topics_json: str,
    desc: str,
    listing_types: list[str],
    full_name: str = "",
) -> tuple[str, list[str]]:
    """Classify a repository using two-tier identity precedence (repo name + topics before desc/listing triggers)."""
    identity_blob = f"{full_name or ''} {topics_json or ''}"
    desc_blob = desc or ""
    ltypes_set = set(listing_types or [])
    ordered = sorted(TAXONOMY_REGISTRY.values(), key=lambda pair: (pair[0].priority, pair[0].category))
    tier1: list[str] = []
    tier2: list[str] = []
    for rule, rx in ordered:
        if rx.search(identity_blob):
            tier1.append(rule.category)
        elif rx.search(desc_blob) or (ltypes_set and any(t in ltypes_set for t in rule.listing_type_triggers)):
            tier2.append(rule.category)
    matched = list(dict.fromkeys([*tier1, *tier2]))
    if not matched:
        return "general-ai-agent", ["general-ai-agent"]
    return matched[0], matched


def load_external_plugins(group: str = "agent_resources.plugins") -> list[str]:
    """Discover and load third-party plugins exposed via Python package entry points."""
    loaded: list[str] = []
    for ep in entry_points(group=group):
        try:
            obj = ep.load()
            if callable(obj):
                obj()
            loaded.append(ep.name)
            logger.info(f"Loaded external plugin entry point '{ep.name}' from '{group}'")
        except Exception as exc:
            logger.warning(f"Failed to load external plugin '{ep.name}': {exc}")
    return loaded
