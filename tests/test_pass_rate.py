"""Tests for the Rogan-Gladen corrected pass rate.

Reference values for the interval come from the authors' implementation of
Lee et al. (2025), arXiv:2511.21140: ``point_estimator`` and
``confidence_interval`` in ``llm_judge_reporting/calibration.py`` at commit
082884d of https://github.com/UW-Madison-Lee-Lab/LLM-judge-reporting, run in
a scratch script on the counts below. That package is not a dependency; the
numbers are pasted here. Tolerance 1e-9.
"""

from __future__ import annotations

import numpy as np
import pytest

from judgekit import (
    CorrectedPassRate,
    JudgekitError,
    JudgeTooWeakError,
    corrected_pass_rate,
    rogan_gladen,
)


def _arrays(
    n: int, n_pass: int, m0: int, tn: int, m1: int, tp: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build calibration and scored arrays with exactly these counts."""
    labels = np.array([0] * m0 + [1] * m1)
    verdicts = np.array([0] * tn + [1] * (m0 - tn) + [1] * tp + [0] * (m1 - tp))
    scored = np.array([1] * n_pass + [0] * (n - n_pass))
    return labels, verdicts, scored


# (n, judge passes, m0, true negatives, m1, true positives, confidence,
#  point, lower, upper) from llm_judge_reporting @ 082884d.
REFERENCE = [
    (1000, 640, 40, 34, 60, 54, 0.95, 0.6533333333333333, 0.5569863372319236, 0.7543805042199124),
    (200, 30, 100, 95, 20, 15, 0.95, 0.14285714285714268, 0.04973800582767478, 0.25593964122388035),
    (500, 480, 25, 15, 75, 74, 0.90, 0.9545454545454546, 0.9132665780077315, 1.0),
    (50, 10, 10, 9, 10, 9, 0.95, 0.1250000000000001, 0.0, 0.3433936708345039),
]


@pytest.mark.parametrize(("n", "k", "m0", "tn", "m1", "tp", "conf", "point", "lo", "hi"), REFERENCE)
def test_matches_lee_et_al_reference(
    n: int,
    k: int,
    m0: int,
    tn: int,
    m1: int,
    tp: int,
    conf: float,
    point: float,
    lo: float,
    hi: float,
) -> None:
    result = corrected_pass_rate(*_arrays(n, k, m0, tn, m1, tp), confidence=conf)
    assert abs(result.point_estimate - point) < 1e-9
    assert abs(result.confidence_interval.lower - lo) < 1e-9
    assert abs(result.confidence_interval.upper - hi) < 1e-9


def test_point_estimate_hand_computed() -> None:
    # Judge passes 64% of items; sensitivity 0.9, specificity 0.85.
    # θ = (0.64 + 0.85 - 1) / (0.85 + 0.9 - 1) = 0.49 / 0.75.
    result = corrected_pass_rate(*_arrays(100, 64, 20, 17, 30, 27))
    assert result.sensitivity == pytest.approx(0.9)
    assert result.specificity == pytest.approx(0.85)
    assert result.observed_pass_rate == pytest.approx(0.64)
    assert result.point_estimate == pytest.approx(0.49 / 0.75, abs=1e-12)
    assert result.unclipped_estimate == pytest.approx(0.49 / 0.75, abs=1e-12)
    assert result.youden_j == pytest.approx(0.75)
    assert (result.n_scored, result.n_positive, result.n_negative) == (100, 30, 20)
    lo, hi = result.confidence_interval
    assert lo < result.point_estimate < hi


def test_perfect_judge_returns_observed_rate() -> None:
    result = corrected_pass_rate(*_arrays(80, 20, 10, 10, 10, 10))
    assert result.point_estimate == pytest.approx(0.25)


def test_point_estimate_is_clipped_but_unclipped_is_kept() -> None:
    # Judge passes nothing it scored, yet false-positives 20% of the time.
    result = corrected_pass_rate(*_arrays(50, 0, 10, 8, 10, 9))
    assert result.unclipped_estimate < 0.0
    assert result.point_estimate == 0.0
    assert result.confidence_interval.lower == 0.0


def test_rogan_gladen_known_rates() -> None:
    assert rogan_gladen(0.64, 0.9, 0.85) == pytest.approx(0.49 / 0.75)
    assert rogan_gladen(0.0, 0.9, 0.8) == 0.0
    assert rogan_gladen(1.0, 0.9, 0.8) == 1.0


def test_coin_flip_judge_is_refused() -> None:
    # sensitivity 0.5, specificity 0.5: J = 0.
    with pytest.raises(JudgeTooWeakError, match="no better than chance"):
        corrected_pass_rate(*_arrays(100, 50, 10, 5, 10, 5))
    # Inverted judge: J < 0.
    with pytest.raises(JudgeTooWeakError):
        rogan_gladen(0.5, 0.2, 0.3)


def test_judge_too_weak_is_a_judgekit_error() -> None:
    assert issubclass(JudgeTooWeakError, JudgekitError)
    with pytest.raises(JudgekitError):
        rogan_gladen(0.5, 0.5, 0.5)


def test_smoothed_rates_at_chance_are_refused() -> None:
    # A single human fail makes q0 = 1 look perfect; add-one smoothing pulls
    # it back to 2/3, which is not enough to offset a near-zero sensitivity.
    labels = np.array([0] + [1] * 20)
    verdicts = np.array([0] + [1] * 1 + [0] * 19)
    # q0 = 1, q1 = 0.05: raw J = 0.05 > 0. Smoothed q0 = 2/3, q1 = 2/22: J < 0.
    with pytest.raises(JudgeTooWeakError, match="smoothed"):
        corrected_pass_rate(labels, verdicts, np.array([1, 0, 1]))


# ---------- coverage (simulation, seeded) ----------


def _simulate(
    theta: float, q0: float, q1: float, n: int, m: int, reps: int, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    hits = 0
    naive_hits = 0
    for _ in range(reps):
        y = (rng.random(m) < 0.5).astype(int)
        v = np.where(y == 1, rng.random(m) < q1, rng.random(m) >= q0).astype(int)
        truth = rng.random(n) < theta
        v_u = np.where(truth, rng.random(n) < q1, rng.random(n) >= q0).astype(int)
        result = corrected_pass_rate(y, v, v_u)
        lo, hi = result.confidence_interval
        hits += int(lo <= theta <= hi)
        # The interval most reports use: test-set noise only.
        p = result.observed_pass_rate
        se = float(np.sqrt(p * (1 - p) / n)) / result.youden_j
        est = result.unclipped_estimate
        naive_hits += int(est - 1.96 * se <= theta <= est + 1.96 * se)
    return hits / reps, naive_hits / reps


@pytest.mark.parametrize(
    ("theta", "q0", "q1", "n", "m"),
    [(0.3, 0.85, 0.9, 500, 100), (0.5, 0.9, 0.9, 2000, 200)],
)
def test_interval_holds_nominal_coverage(
    theta: float, q0: float, q1: float, n: int, m: int
) -> None:
    coverage, naive_coverage = _simulate(theta, q0, q1, n, m, reps=1000, seed=5)
    # 1000 reps: binomial sd of the coverage estimate is about 0.007.
    assert coverage >= 0.93
    # Ignoring calibration-set noise badly under-covers.
    assert naive_coverage < 0.8


def test_point_estimate_removes_judge_bias() -> None:
    rng = np.random.default_rng(9)
    theta, q0, q1 = 0.3, 0.8, 0.95
    estimates = []
    observed = []
    for _ in range(300):
        y = (rng.random(400) < 0.5).astype(int)
        v = np.where(y == 1, rng.random(400) < q1, rng.random(400) >= q0).astype(int)
        truth = rng.random(3000) < theta
        v_u = np.where(truth, rng.random(3000) < q1, rng.random(3000) >= q0).astype(int)
        result = corrected_pass_rate(y, v, v_u)
        estimates.append(result.point_estimate)
        observed.append(result.observed_pass_rate)
    # Raw judge pass rate is 0.3 * 0.95 + 0.7 * 0.2 = 0.425; the correction recovers 0.3.
    assert float(np.mean(observed)) == pytest.approx(0.425, abs=0.01)
    assert float(np.mean(estimates)) == pytest.approx(theta, abs=0.01)


# ---------- validation ----------


def test_result_is_frozen() -> None:
    result = corrected_pass_rate(*_arrays(100, 64, 20, 17, 30, 27))
    assert isinstance(result, CorrectedPassRate)
    with pytest.raises(AttributeError):
        result.point_estimate = 0.5  # type: ignore[misc]


def test_accepts_bool_arrays() -> None:
    labels, verdicts, scored = _arrays(100, 64, 20, 17, 30, 27)
    a = corrected_pass_rate(labels, verdicts, scored)
    b = corrected_pass_rate(labels.astype(bool), verdicts.astype(bool), scored.astype(bool))
    assert a == b


def test_rejects_bad_inputs() -> None:
    labels, verdicts, scored = _arrays(10, 5, 5, 4, 5, 4)
    with pytest.raises(ValueError, match="same length"):
        corrected_pass_rate(labels, verdicts[:-1], scored)
    with pytest.raises(ValueError, match="non-empty"):
        corrected_pass_rate(labels, verdicts, np.array([], dtype=int))
    with pytest.raises(ValueError, match="0/1"):
        corrected_pass_rate(labels, verdicts, np.array([0.3, 0.7]))
    with pytest.raises(ValueError, match="1-D"):
        corrected_pass_rate(labels.reshape(2, 5), verdicts, scored)
    with pytest.raises(ValueError, match="confidence"):
        corrected_pass_rate(labels, verdicts, scored, confidence=0.0)
    with pytest.raises(ValueError, match="both"):
        corrected_pass_rate(np.ones(4, dtype=int), np.ones(4, dtype=int), scored)
    with pytest.raises(ValueError, match="sensitivity"):
        rogan_gladen(0.5, 1.5, 0.9)
