from __future__ import annotations

import pytest
from benchmarks.m6.analyze_runs import (
    _exact_mcnemar_p_value,
    _holm_adjust,
    _paired_bootstrap_interval,
)


def test_exact_mcnemar_uses_two_sided_conditional_binomial_probability():
    assert _exact_mcnemar_p_value(5, 0) == pytest.approx(0.0625)
    assert _exact_mcnemar_p_value(3, 1) == pytest.approx(0.625)
    assert _exact_mcnemar_p_value(0, 0) == 1.0


def test_holm_adjustment_preserves_original_order_and_monotonicity():
    adjusted = _holm_adjust([0.04, 0.01, 0.03, 1.0])

    assert adjusted == pytest.approx([0.09, 0.04, 0.09, 1.0])
    assert all(0.0 <= value <= 1.0 for value in adjusted)


def test_holm_adjustment_rejects_invalid_values():
    with pytest.raises(ValueError, match="finite numbers"):
        _holm_adjust([0.1, float("nan")])


def test_bootstrap_interval_is_deterministic_and_contains_observed_mean():
    differences = [1, 0, 0, -1, 1, 0]
    first = _paired_bootstrap_interval(differences, seed_material="same-study")
    second = _paired_bootstrap_interval(differences, seed_material="same-study")

    assert first == second
    observed_mean = sum(differences) / len(differences)
    assert first is not None
    assert first["lower"] <= observed_mean <= first["upper"]


def test_bootstrap_interval_is_not_reported_for_one_task():
    assert _paired_bootstrap_interval([1], seed_material="one-task") is None
