# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    tests/unit/capture/test_metrics.py
# ║ FUNCTION  The pure-Python metrics of evidence capture against scikit-learn
# ║           and SciPy on random data (skipped when they are not installed).
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import random

import pytest

from lappato_mcb.capture import metrics as m

skm = pytest.importorskip("sklearn.metrics")
stats = pytest.importorskip("scipy.stats")


@pytest.fixture(params=range(5))
def sample(request):
    rng = random.Random(request.param)
    y = [int(rng.random() < 0.35) for _ in range(300)]
    p = [round(min(max(0.3 * v + 0.35 + rng.gauss(0, 0.2), 0.0), 1.0), 2) for v in y]  # ties on purpose
    pred = [int(v >= 0.5) for v in p]
    return y, p, pred


# ******************************************************************************
# ** CLASSIFICATION METRICS
# ******************************************************************************


def test_classification_metrics_match_scikit_learn(sample):
    y, p, pred = sample
    assert m.roc_auc(y, p) == pytest.approx(skm.roc_auc_score(y, p))
    assert m.accuracy(y, pred) == pytest.approx(skm.accuracy_score(y, pred))
    assert m.balanced_accuracy(y, pred) == pytest.approx(skm.balanced_accuracy_score(y, pred))
    assert m.f1(y, pred, 1) == pytest.approx(skm.f1_score(y, pred))
    assert m.recall(y, pred, 1) == pytest.approx(skm.recall_score(y, pred))
    assert m.brier(y, p) == pytest.approx(skm.brier_score_loss(y, p))


def test_macro_f1_matches_scikit_learn():
    rng = random.Random(3)
    y = [rng.choice("abc") for _ in range(200)]
    pred = [v if rng.random() < 0.7 else rng.choice("abc") for v in y]
    assert m.f1(y, pred) == pytest.approx(skm.f1_score(y, pred, average="macro"))
    assert m.balanced_accuracy(y, pred) == pytest.approx(skm.balanced_accuracy_score(y, pred))


def test_auc_needs_both_classes():
    assert m.roc_auc([1, 1], [0.2, 0.9]) is None


# ******************************************************************************
# ** CALIBRATION AND SHIFT
# ******************************************************************************


def test_reliability_bins_and_ece():
    conf = [0.95, 0.95, 0.65, 0.65, 0.65, 0.65]
    correct = [True, True, True, False, True, False]
    bins = m.reliability_bins(conf, correct)
    assert [(b["bin_lo"], b["count"], b["accuracy"]) for b in bins] == [(0.6, 4, 0.5), (0.9, 2, 1.0)]
    # (4 * |0.5 - 0.65| + 2 * |1 - 0.95|) / 6
    assert m.expected_calibration_error(bins) == pytest.approx((4 * 0.15 + 2 * 0.05) / 6)


def test_ks_statistic_matches_scipy(sample):
    y, p, _ = sample
    a = [v for v, t in zip(p, y) if t == 1]
    b = [v for v, t in zip(p, y) if t == 0]
    assert m.ks_statistic(a, b) == pytest.approx(stats.ks_2samp(a, b).statistic)


def test_psi_is_zero_for_identical_samples_and_grows_with_shift():
    rng = random.Random(0)
    ref = [rng.gauss(0, 1) for _ in range(2000)]
    assert m.psi(ref, ref) == pytest.approx(0.0, abs=1e-12)
    small = m.psi(ref, [v + 0.1 for v in ref])
    large = m.psi(ref, [v + 1.0 for v in ref])
    assert 0 < small < 0.1 < large
    assert m.psi_categorical(list("aabb"), list("aabb")) == pytest.approx(0.0)


def test_variance_is_the_sample_variance():
    assert m.variance([1.0, 2.0, 3.0, 4.0]) == pytest.approx(5 / 3)
    assert m.variance([1.0]) is None
