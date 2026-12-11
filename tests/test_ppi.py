"""Tests for the PPI++ mean estimator.

Reference values come from ``ppi_py`` 0.2.3 (``ppi_mean_pointestimate`` and
``ppi_mean_ci``, https://github.com/aangelopoulos/ppi_py), run in a scratch
script on exactly the literal arrays below. ``ppi_py`` is not a dependency;
the numbers are pasted here so the test is self-contained. Tolerance 1e-9.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from judgekit import ConfidenceInterval, PPIResult, ppi_mean, ppi_optimal_lambda

# ---------- fixtures with ppi_py 0.2.3 reference values ----------

# Binary labels, probability-like judge scores, 90% interval.
Y1 = np.array([1.0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1])
F1 = np.array([0.86, 1.0, 0.78, 0.76, 0.92, 0.9, 0.87, 0.01, 0.15, 0.25, 0.0, 0.78])
FU1 = np.array(
    [
        0.62, 0.99, 0.22, 0.16, 0.61, 0.04, 0.04, 0.51, 0.47, 0.92,
        0.63, 0.51, 0.5, 0.25, 0.01, 0.19, 0.69, 0.2, 0.37, 0.0,
    ]
)  # fmt: skip
# 1 to 5 quality scale, 95% interval.
Y2 = np.array([4.0, 5, 4, 1, 3, 2, 5, 5, 1, 3])
F2 = np.array([5.0, 5, 5, 1, 2, 3, 5, 4, 1, 3])
FU2 = np.array(
    [4.0, 3, 4, 5, 4, 2, 4, 3, 1, 1, 4, 2, 3, 2, 2, 1, 2, 5, 3, 2, 3, 5, 2, 3, 3],
)
# Weak judge, 95% interval.
Y3 = np.array([1.0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0])
F3 = np.array(
    [0.97, 0.22, 0.67, 0.3, 0.87, 0.66, 0.13, 0.85, 0.94, 0.9, 0.57, 0.15, 0.19, 0.93, 0.55]
)
FU3 = np.array(
    [0.18, 0.88, 0.64, 0.57, 0.38, 0.41, 0.24, 0.04, 0.88, 0.47, 0.55, 0.32, 0.75, 0.03, 0.37]
)

# (labels, labeled, unlabeled, confidence, lam, point, lower, upper)
REFERENCE = [
    (Y1, F1, FU1, 0.90, None, 0.4767257000211866, 0.3519876804410496, 0.6014637196013236),
    (Y1, F1, FU1, 0.90, 0.0, 0.6666666666666666, 0.44283043957792556, 0.8905028937554077),
    (Y1, F1, FU1, 0.90, 1.0, 0.45649999999999996, 0.33048131240166145, 0.5825186875983385),
    (Y2, F2, FU2, 0.95, None, 2.9081994459833793, 2.346216674563479, 3.4701822174032797),
    (Y2, F2, FU2, 0.95, 0.37, 3.1224, 2.4772949114324545, 3.767505088567545),
    (Y3, F3, FU3, 0.95, None, 0.4070386584291008, 0.17170340512684654, 0.642373911731355),
    (Y3, F3, FU3, 0.95, 1.0, 0.32066666666666666, 0.06012897975133907, 0.5812043535819942),
]


@pytest.mark.parametrize(("y", "f", "fu", "conf", "lam", "point", "lo", "hi"), REFERENCE)
def test_ppi_mean_matches_ppi_py(
    y: np.ndarray,
    f: np.ndarray,
    fu: np.ndarray,
    conf: float,
    lam: float | None,
    point: float,
    lo: float,
    hi: float,
) -> None:
    result = ppi_mean(y, f, fu, confidence=conf, lam=lam)
    assert abs(result.point_estimate - point) < 1e-9
    assert abs(result.confidence_interval.lower - lo) < 1e-9
    assert abs(result.confidence_interval.upper - hi) < 1e-9


# ---------- closed-form identities ----------


def test_lambda_zero_is_classical_mean_and_z_interval() -> None:
    result = ppi_mean(Y2, F2, FU2, lam=0.0)
    n = Y2.size
    se = float(np.std(Y2)) / math.sqrt(n)
    z = float(norm.ppf(0.975))
    assert result.point_estimate == pytest.approx(Y2.mean(), abs=1e-12)
    assert result.std_error == pytest.approx(se, abs=1e-12)
    assert result.confidence_interval.lower == pytest.approx(Y2.mean() - z * se, abs=1e-12)
    assert result.classical_std_error == pytest.approx(se, abs=1e-12)
    assert result.effective_n_labeled == pytest.approx(n)


def test_lambda_one_is_vanilla_ppi_hand_computed() -> None:
    # Hand-computed: mean(fu) + mean(y - f), se² = var(fu)/N + var(y - f)/n.
    y = np.array([1.0, 0.0, 1.0, 1.0])
    f = np.array([0.8, 0.2, 0.6, 1.0])
    fu = np.array([0.5, 0.7, 0.9, 0.1, 0.3])
    result = ppi_mean(y, f, fu, lam=1.0)
    # mean(fu) = 0.5, mean(y - f) = (0.2 - 0.2 + 0.4 + 0.0) / 4 = 0.1.
    assert result.point_estimate == pytest.approx(0.6, abs=1e-12)
    # var(fu) = 0.08, var(y - f) = mean([0.2, -0.2, 0.4, 0]^2) - 0.1^2 = 0.06 - 0.01.
    expected_se = math.sqrt(0.08 / 5 + 0.05 / 4)
    assert result.std_error == pytest.approx(expected_se, abs=1e-12)


def test_optimal_lambda_closed_form() -> None:
    n, big_n = Y1.size, FU1.size
    cov = float(np.mean((Y1 - Y1.mean()) * (F1 - F1.mean())))
    var = float(np.var(np.concatenate([F1, FU1]), ddof=1))
    expected = cov / ((1 + n / big_n) * var)
    assert 0.0 < expected < 1.0
    assert ppi_optimal_lambda(Y1, F1, FU1) == pytest.approx(expected, abs=1e-12)
    assert ppi_mean(Y1, F1, FU1).lam == pytest.approx(expected, abs=1e-12)


def test_optimal_lambda_clipped_to_zero_for_anticorrelated_judge() -> None:
    y = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    f = 1.0 - y
    fu = np.array([0.1, 0.9, 0.5])
    assert ppi_optimal_lambda(y, f, fu) == 0.0
    result = ppi_mean(y, f, fu)
    assert result.point_estimate == pytest.approx(y.mean())


def test_optimal_lambda_clipped_to_one() -> None:
    # Judge scores on a compressed scale: Cov(Y, f) / Var(f) is about 2.
    y = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    f = 0.25 + 0.5 * y
    fu = 0.25 + 0.5 * np.array([1.0, 0.0] * 50)
    assert ppi_optimal_lambda(y, f, fu) == 1.0


def test_constant_judge_falls_back_to_classical() -> None:
    y = np.array([1.0, 0.0, 1.0, 1.0])
    f = np.full(4, 0.5)
    fu = np.full(10, 0.5)
    result = ppi_mean(y, f, fu)
    assert result.lam == 0.0
    assert result.point_estimate == pytest.approx(0.75)


def test_unbiased_for_fixed_lambda_with_biased_judge() -> None:
    # A judge that overstates the pass rate by 0.2 on every item: the raw
    # judge mean is badly biased, the PPI estimate is not.
    rng = np.random.default_rng(0)
    p = 0.4
    estimates = []
    for _ in range(400):
        y = (rng.random(50) < p).astype(float)
        yu = (rng.random(500) < p).astype(float)
        f = np.clip(y * 0.6 + 0.2 + 0.2 + rng.normal(0, 0.1, 50), 0, 1)
        fu = np.clip(yu * 0.6 + 0.2 + 0.2 + rng.normal(0, 0.1, 500), 0, 1)
        assert fu.mean() > p + 0.1
        estimates.append(ppi_mean(y, f, fu, lam=1.0).point_estimate)
    assert abs(float(np.mean(estimates)) - p) < 0.01


# ---------- coverage and efficiency (simulation, seeded) ----------


def _simulate(n: int, big_n: int, reps: int, seed: int, noise: float) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    p = 0.6
    hits = 0
    widths = []
    classical_widths = []
    for _ in range(reps):
        y = (rng.random(n) < p).astype(float)
        yu = (rng.random(big_n) < p).astype(float)
        f = np.clip(0.6 * y + 0.3 + rng.normal(0, noise, n), 0, 1)
        fu = np.clip(0.6 * yu + 0.3 + rng.normal(0, noise, big_n), 0, 1)
        result = ppi_mean(y, f, fu)
        lo, hi = result.confidence_interval
        hits += int(lo <= p <= hi)
        widths.append(hi - lo)
        classical_widths.append(2 * 1.959963984540054 * result.classical_std_error)
    return hits / reps, float(np.mean(widths)), float(np.mean(classical_widths))


def test_coverage_is_nominal_with_good_judge() -> None:
    # 1000 reps: binomial sd of the coverage estimate is about 0.007.
    coverage, width, classical_width = _simulate(200, 2000, 1000, seed=11, noise=0.2)
    assert 0.93 <= coverage <= 0.97
    # A good judge must actually buy a tighter interval.
    assert width < 0.75 * classical_width


def test_coverage_is_nominal_with_useless_judge() -> None:
    coverage, width, classical_width = _simulate(200, 2000, 1000, seed=12, noise=3.0)
    assert 0.93 <= coverage <= 0.97
    # Power tuning sends λ towards 0, so a useless judge costs almost nothing.
    assert width < 1.05 * classical_width


def test_effective_n_labeled_grows_with_judge_quality() -> None:
    rng = np.random.default_rng(3)
    y = (rng.random(200) < 0.5).astype(float)
    yu = (rng.random(5000) < 0.5).astype(float)
    good = ppi_mean(y, y + rng.normal(0, 0.1, 200), yu + rng.normal(0, 0.1, 5000))
    assert good.effective_n_labeled > 3 * good.n_labeled
    assert good.n_labeled == 200
    assert good.n_unlabeled == 5000


def test_effective_n_labeled_degenerate_cases() -> None:
    ci = ConfidenceInterval(0.5, 0.5)
    zero_both = PPIResult(0.5, ci, 0.0, 0.0, 0.95, 10, 10, 0.0)
    assert zero_both.effective_n_labeled == 10.0
    zero_se = PPIResult(0.5, ci, 0.0, 1.0, 0.95, 10, 10, 0.1)
    assert zero_se.effective_n_labeled == math.inf


def test_result_is_frozen_and_interval_destructures() -> None:
    result = ppi_mean(Y1, F1, FU1)
    lo, hi = result.confidence_interval
    assert lo < result.point_estimate < hi
    assert result.confidence == 0.95
    with pytest.raises(AttributeError):
        result.lam = 0.5  # type: ignore[misc]


# ---------- validation ----------


def test_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        ppi_mean(np.array([1.0, 0.0]), np.array([1.0]), np.array([0.5]))
    with pytest.raises(ValueError, match="same length"):
        ppi_mean(np.array([1.0, 0.0]), np.array([1.0]), np.array([0.5]), lam=1.0)


def test_rejects_too_few_labels_and_empty_unlabeled() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        ppi_mean(np.array([1.0]), np.array([1.0]), np.array([0.5]))
    with pytest.raises(ValueError, match="at least 2"):
        ppi_mean(np.array([1.0]), np.array([1.0]), np.array([0.5]), lam=0.5)
    with pytest.raises(ValueError, match="non-empty"):
        ppi_mean(np.array([1.0, 0.0]), np.array([1.0, 0.0]), np.array([]))
    with pytest.raises(ValueError, match="non-empty"):
        ppi_mean(np.array([1.0, 0.0]), np.array([1.0, 0.0]), np.array([]), lam=0.5)


def test_rejects_bad_inputs() -> None:
    y = np.array([1.0, 0.0])
    with pytest.raises(ValueError, match="1-D"):
        ppi_mean(np.ones((2, 2)), y, y)
    with pytest.raises(ValueError, match="finite"):
        ppi_mean(y, np.array([np.nan, 0.0]), y)
    with pytest.raises(ValueError, match="confidence"):
        ppi_mean(y, y, y, confidence=1.0)
    with pytest.raises(ValueError, match="lam"):
        ppi_mean(y, y, y, lam=math.inf)
