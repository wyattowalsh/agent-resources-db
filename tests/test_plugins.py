"""Tests for the extensible source, metric, and taxonomy plugin architecture."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from agent_resources.plugins import (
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
    unregister_metric,
    unregister_source,
    unregister_taxonomy_rule,
)

pytestmark = pytest.mark.unit


def test_source_plugin_registration_filtering_and_fault_isolation() -> None:
    calls: list[str] = []

    @register_source(
        SourceSpec(
            name="test_custom_ok",
            label="Test Custom OK",
            group="custom",
            description="Synthetic custom source that succeeds.",
        )
    )
    def _ok_runner(**kwargs: object) -> str:
        calls.append("ok")
        return "done"

    @register_source(
        SourceSpec(
            name="test_custom_fail",
            label="Test Custom Fail",
            group="custom",
            description="Synthetic custom source that raises.",
        )
    )
    def _fail_runner(**kwargs: object) -> None:
        calls.append("fail")
        raise RuntimeError("boom")

    try:
        names = [s.name for s in list_sources(group="custom")]
        assert "test_custom_ok" in names
        assert "test_custom_fail" in names
        assert len(list_sources()) >= 2

        errors: dict[str, str] = {}
        out = run_registered_sources(
            group="custom",
            enabled_names={"test_custom_ok", "test_custom_fail"},
            stage_errors=errors,
        )
        assert out["test_custom_ok"] == "done"
        assert out["test_custom_fail"] is None
        assert "source:test_custom_fail" in errors
        assert "RuntimeError" in errors["source:test_custom_fail"]
        assert set(calls) == {"ok", "fail"}
    finally:
        assert unregister_source("test_custom_ok") is True
        assert unregister_source("test_custom_fail") is True
        assert unregister_source("nonexistent_source") is False


def test_metric_plugin_normalization_derived_columns_and_validation() -> None:
    saved = dict(METRIC_REGISTRY)
    METRIC_REGISTRY.clear()
    try:
        @register_metric(
            MetricSpec(
                name="alpha_metric",
                weight=2.0,
                output_column="alpha_col",
                description="Primary synthetic metric.",
            )
        )
        def _alpha(df: pl.DataFrame, ctx: dict[str, np.ndarray]) -> np.ndarray:
            return np.array([1.0, 0.0], dtype=np.float64)

        @register_metric(
            MetricSpec(
                name="beta_metric",
                weight=2.0,
                description="Secondary synthetic metric.",
            )
        )
        def _beta(df: pl.DataFrame, ctx: dict[str, np.ndarray]) -> np.ndarray:
            return np.array([0.5, 0.5], dtype=np.float64)

        df = pl.DataFrame({"x": [1, 2]})
        score, extras = compute_metrics_and_score(df, {})
        assert np.allclose(score, np.array([0.75, 0.25]))
        assert "alpha_col" in extras
        assert np.allclose(extras["alpha_col"], np.array([1.0, 0.0]))
        assert len(list_metrics()) == 2

        # Empty DataFrame path
        empty_score, empty_extras = compute_metrics_and_score(pl.DataFrame({"x": []}), {})
        assert empty_score.size == 0 and empty_extras == {}

        # Shape mismatch raises ValueError
        @register_metric(
            MetricSpec(name="bad_shape", weight=1.0, description="Wrong shape metric.")
        )
        def _bad(df: pl.DataFrame, ctx: dict[str, np.ndarray]) -> np.ndarray:
            return np.array([1.0], dtype=np.float64)

        with pytest.raises(ValueError, match="returned shape"):
            compute_metrics_and_score(df, {})
        assert unregister_metric("bad_shape") is True

        # Zero total weight path
        METRIC_REGISTRY.clear()

        @register_metric(
            MetricSpec(name="derived_only", weight=0.0, output_column="d_col", description="Derived only.")
        )
        def _derived(df: pl.DataFrame, ctx: dict[str, np.ndarray]) -> np.ndarray:
            return np.array([3.0, 4.0], dtype=np.float64)

        z_score, z_extras = compute_metrics_and_score(df, {})
        assert np.allclose(z_score, np.zeros(2))
        assert np.allclose(z_extras["d_col"], np.array([3.0, 4.0]))
    finally:
        METRIC_REGISTRY.clear()
        METRIC_REGISTRY.update(saved)


def test_taxonomy_plugin_priority_and_unregister() -> None:
    saved = dict(TAXONOMY_REGISTRY)
    try:
        register_taxonomy_rule(
            TaxonomyRule(
                category="voice-agent",
                priority=5,
                pattern=r"(voice-agent|realtime-audio)",
                listing_type_triggers=("voice",),
                description="Voice and realtime speech agents.",
            )
        )
        rules = list_taxonomy_rules()
        assert any(r.category == "voice-agent" for r in rules)

        primary, cats = classify_with_registry('["voice-agent"]', "realtime audio bot", [])
        assert primary == "voice-agent"
        assert "voice-agent" in cats

        primary2, cats2 = classify_with_registry("[]", "plain utility", ["voice"])
        assert primary2 == "voice-agent"

        assert unregister_taxonomy_rule("voice-agent") is True
        assert unregister_taxonomy_rule("nonexistent-cat") is False
    finally:
        TAXONOMY_REGISTRY.clear()
        TAXONOMY_REGISTRY.update(saved)


def test_load_external_plugins_entry_points(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[str] = []

    class _GoodEP:
        name = "good_plugin"

        def load(self) -> object:
            return lambda: called.append("good")

    class _BadEP:
        name = "bad_plugin"

        def load(self) -> object:
            raise ImportError("missing dep")

    monkeypatch.setattr(
        "agent_resources.plugins.entry_points",
        lambda group: [_GoodEP(), _BadEP()],
    )
    loaded = load_external_plugins()
    assert loaded == ["good_plugin"]
    assert called == ["good"]
    assert isinstance(SOURCE_REGISTRY, dict)
    assert SimpleNamespace(ok=True).ok
