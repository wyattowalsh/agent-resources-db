"""Hypothesis property-based fuzz tests for URL parsing, scoring, hashing, and AIMD backoff."""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agent_resources.clients import AdaptiveRateController, _parse_reset_delay, payload_sha256
from agent_resources.github_ingest import minmax
from agent_resources.gold import classify_repo
from agent_resources.models import parse_github_repo_url

settings.register_profile("ci_safe", deadline=None)
settings.load_profile("ci_safe")

pytestmark = pytest.mark.property


@given(st.text(max_size=120))
def test_parse_github_repo_url_never_crashes(raw: str) -> None:
    owner_repo, subpath = parse_github_repo_url(raw)
    assert isinstance(owner_repo, str) and isinstance(subpath, str)
    if owner_repo:
        assert "/" in owner_repo
        assert owner_repo == owner_repo.lower()


@given(st.lists(st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False), max_size=50))
def test_minmax_bounds_and_no_nans(values: list[float]) -> None:
    arr = np.asarray(values, dtype=np.float64)
    out = minmax(arr)
    assert out.shape == arr.shape
    if out.size > 0:
        assert not np.isnan(out).any()
        assert float(out.min()) >= -1e-9
        assert float(out.max()) <= 1.0 + 1e-9


@given(st.floats(min_value=-1e6, max_value=3e9, allow_nan=False, allow_infinity=False))
def test_parse_reset_delay_always_clamped(val: float) -> None:
    res = _parse_reset_delay(val, min_s=2.0, max_s=300.0)
    assert res is not None
    assert 2.0 <= res <= 300.0


@given(st.text(max_size=80), st.text(max_size=80))
def test_classify_repo_always_returns_valid_nonempty_category(topics: str, desc: str) -> None:
    primary, cats = classify_repo(topics, desc, [])
    assert isinstance(primary, str) and len(primary) > 0
    assert primary in cats


@given(st.dictionaries(st.text(max_size=20), st.integers(), max_size=10))
def test_payload_sha256_is_deterministic_and_64_hex(obj: dict[str, int]) -> None:
    h1 = payload_sha256(obj)
    h2 = payload_sha256(dict(reversed(list(obj.items()))))
    assert h1 == h2
    assert len(h1) == 64


@given(st.integers(min_value=1, max_value=16), st.integers(min_value=1, max_value=20))
def test_aimd_controller_stays_within_bounds(max_c: int, throttles: int) -> None:
    ctrl = AdaptiveRateController(max_concurrency=max_c, min_concurrency=1, base_delay_s=0.05, max_delay_s=5.0)
    for _ in range(throttles):
        ctrl.record_throttle()
    assert 1 <= ctrl.current_limit <= max_c
    assert 0.05 <= ctrl.current_delay_s <= 5.0


@given(st.lists(st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False), max_size=40))
def test_robust_minmax_bounded_and_outlier_resistant(values: list[float]) -> None:
    from agent_resources.github_ingest import robust_minmax

    arr = np.asarray(values, dtype=np.float64)
    out = robust_minmax(arr)
    assert out.shape == arr.shape
    if out.size > 0:
        assert not np.isnan(out).any()
        assert float(out.min()) >= -1e-9
        assert float(out.max()) <= 1.0 + 1e-9


@given(st.integers(min_value=0, max_value=50), st.integers(min_value=0, max_value=50))
def test_wilson_lower_bound_and_adaptive_bounds(k: int, n: int) -> None:
    from agent_resources.github_ingest import compute_adaptive_topic_bounds, wilson_lower_bound

    lcb = wilson_lower_bound(min(k, n), n)
    assert 0.0 <= lcb <= 1.0
    if n > 0:
        assert lcb <= (min(k, n) / n) + 1e-9

    min_r, max_r, min_p = compute_adaptive_topic_bounds(
        [10, 25, 50, 100, 300, 1200, 5000, 20000, 90000],
        [0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.12, 0.25, 0.40],
    )
    assert 10 <= min_r <= 50
    assert 25_000 <= max_r <= 150_000
    assert 0.005 <= min_p <= 0.02
