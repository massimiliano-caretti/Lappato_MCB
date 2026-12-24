# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/foundation/test_intervals.py
# ║ FUNCTION  Interval, quantile, multiplicity and effect-size helpers of
# ║           foundation.stats, against reference values from SciPy 1.17 and
# ║           statsmodels (computed once, written here as numbers).
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import math

import pytest

from lappato_mcb.foundation import stats

# ******************************************************************************
# ** BACKENDS AND QUANTILES
# ******************************************************************************


@pytest.fixture(params=[True, False], ids=["scipy", "stdlib"])
def backend(request, monkeypatch):
    if request.param and not stats._HAS_SCIPY:
        pytest.skip("SciPy not installed")
    monkeypatch.setattr(stats, "_HAS_SCIPY", request.param)


def test_quantiles(backend):
    assert stats.t_quantile(0.975, 2) == pytest.approx(4.302653, abs=1e-5)
    assert stats.t_quantile(0.975, 30) == pytest.approx(2.042272, abs=1e-5)
    assert stats.t_quantile(0.025, 5) == pytest.approx(-2.570582, abs=1e-5)
    assert stats.chi2_quantile(0.975, 2) == pytest.approx(7.377759, abs=1e-5)
    assert stats.chi2_quantile(0.025, 2) == pytest.approx(0.050636, abs=1e-5)


# ******************************************************************************
# ** INTERVALS, MULTIPLICITY AND EFFECT SIZES
# ******************************************************************************


def test_stdev_interval_with_three_seeds():
    low, high = stats.stdev_interval(0.04, 3)
    assert (low, high) == (pytest.approx(0.020826, abs=1e-6), pytest.approx(0.251389, abs=1e-6))
    assert stats.stdev_interval(0.04, 1) == (0.0, math.inf)


def test_newcombe_difference_matches_statsmodels():
    d, low, high = stats.newcombe_difference(30, 100, 10, 100)
    assert d == pytest.approx(0.2)
    assert (low, high) == (pytest.approx(0.090002, abs=1e-6), pytest.approx(0.305789, abs=1e-6))
    _, low, high = stats.newcombe_difference(0, 20, 3, 25)
    assert (low, high) == (pytest.approx(-0.299558, abs=1e-6), pytest.approx(0.059157, abs=1e-6))


def test_cohens_h():
    assert stats.cohens_h(0.5, 0.5) == 0.0
    assert stats.cohens_h(0.3, 0.1) == pytest.approx(0.515778, abs=1e-6)


def test_holm_adjust():
    assert stats.holm_adjust([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert stats.holm_adjust([]) == []
    assert stats.holm_adjust([0.9, 0.8]) == pytest.approx([1.0, 1.0])


def test_slope_interval():
    xs = [0, 1, 2, 3, 4]
    ys = [0.0, 1.1, 1.9, 3.2, 3.9]
    low, high = stats.slope_interval(xs, ys)
    slope, _, _ = stats.linear_regression_slope_p(xs, ys)
    assert low < slope < high
    assert (low, high) == (pytest.approx(0.839603, abs=1e-6), pytest.approx(1.140397, abs=1e-6))
    assert stats.slope_interval([1, 2], [1, 2]) is None


def test_chi2_p_value_does_not_depend_on_scipy(monkeypatch):
    # SciPy applies Yates to 2x2 tables unless told not to; the fallback never does.
    table = [[36, 4], [31, 9]]
    with_scipy = stats.chi2_p_value(table)
    monkeypatch.setattr(stats, "_HAS_SCIPY", False)
    assert stats.chi2_p_value(table) == pytest.approx(with_scipy, abs=1e-9)
    assert with_scipy == pytest.approx(0.12969, abs=1e-5)  # Pearson, uncorrected
