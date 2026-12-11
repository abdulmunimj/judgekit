"""Tests for selective evaluation (Trust or Escalate threshold calibration).

The two statistical primitives are checked against reference libraries:
- binomial p-value -> scipy.stats.binomtest(..., alternative="less")
- Clopper-Pearson bound -> statsmodels proportion_confint(method="beta")

The guarantee itself is checked by seeded simulation against a population
where the true conditional agreement is known in closed form.
"""

from __future__ import annotations

import numpy as np
import pytest

from judgekit import (
    JudgekitError,
    NoSafeThresholdError,
    SelectiveThreshold,
    selective_threshold,
)
from judgekit.selective import _binomial_p_value, _disagreement_upper_bound

# ---------- reference equivalence ----------


@pytest.mark.parametrize(("k", "n", "alpha"), [(0, 11, 0.2), (5, 21, 0.2), (37, 400, 0.1)])
def test_p_value_matches_scipy_binomtest(k: int, n: int, alpha: float) -> None:
    from scipy.stats import binomtest

    ref = binomtest(k, n, alpha, alternative="less").pvalue
    assert abs(_binomial_p_value(k, n, alpha) - ref) < 1e-9


@pytest.mark.parametrize(("k", "n", "level"), [(0, 11, 0.1), (5, 21, 0.05), (37, 400, 0.001)])
def test_upper_bound_matches_statsmodels_clopper_pearson(k: int, n: int, level: float) -> None:
    from statsmodels.stats.proportion import proportion_confint

    # One-sided 1 - level bound = upper end of the two-sided 1 - 2 * level interval.
    _, ref = proportion_confint(k, n, alpha=2 * level, method="beta")
    assert abs(_disagreement_upper_bound(k, n, level) - float(ref)) < 1e-9


def test_helpers_edge_cases() -> None:
    assert _binomial_p_value(0, 0, 0.1) == 1.0
    assert _disagreement_upper_bound(5, 5, 0.1) == 1.0


# ---------- hand-computed fixtures ----------

# 11 very confident items, all right; 10 less confident items, half wrong.
CONF = np.array([0.95] * 11 + [0.7] * 10)
AGREE = np.array([1] * 11 + [1] * 5 + [0] * 5)


def test_fixed_sequence_hand_computed() -> None:
    # At 0.9: 11 kept, 0 wrong, p = 0.8**11 = 0.0859 <= 0.1, certified.
    # At 0.6: 21 kept, 5 wrong, p = P(Bin(21, 0.2) <= 5) > 0.1, stop.
    result = selective_threshold(
        CONF,
        AGREE,
        target_agreement=0.8,
        delta=0.1,
        thresholds=np.array([0.9, 0.6]),
        method="fixed_sequence",
    )
    assert result.threshold == 0.9
    assert result.n_kept == 11
    assert result.n_calibration == 21
    assert result.coverage == pytest.approx(11 / 21)
    assert result.empirical_agreement == 1.0
    # Clopper-Pearson with zero failures: lower bound on agreement = delta ** (1 / n).
    assert result.agreement_lower_bound == pytest.approx(0.1 ** (1 / 11), abs=1e-12)
    assert result.agreement_lower_bound >= 0.8
    assert result.method == "fixed_sequence"


def test_bonferroni_pays_for_the_grid() -> None:
    # Same data, level 0.1 / 2 = 0.05 per test: 0.0859 no longer passes.
    with pytest.raises(NoSafeThresholdError, match="80% agreement"):
        selective_threshold(
            CONF, AGREE, target_agreement=0.8, delta=0.1, thresholds=np.array([0.9, 0.6])
        )


def test_fixed_sequence_stops_at_first_failure_bonferroni_does_not() -> None:
    # Three items above 0.9 cannot certify anything (0.8**3 = 0.51); forty
    # more at 0.85 can.
    conf = np.array([0.95] * 3 + [0.85] * 40)
    agree = np.ones(43, dtype=int)
    grid = np.array([0.9, 0.8, 0.7])
    with pytest.raises(NoSafeThresholdError):
        selective_threshold(
            conf, agree, target_agreement=0.8, thresholds=grid, method="fixed_sequence"
        )
    result = selective_threshold(conf, agree, target_agreement=0.8, thresholds=grid)
    # Loosest certified threshold wins; 0.7 keeps the same 43 items.
    assert result.threshold == 0.7
    assert result.n_kept == 43
    assert result.method == "bonferroni"


def test_threshold_grid_is_deduplicated_and_sorted() -> None:
    result = selective_threshold(
        CONF,
        AGREE,
        target_agreement=0.8,
        delta=0.1,
        thresholds=np.array([0.6, 0.9, 0.9]),
        method="fixed_sequence",
    )
    assert result.threshold == 0.9


def test_trust_mask() -> None:
    # 80 correct items pass the Bonferroni level (0.9**80 < 0.1 / 101); the
    # loosest grid point that still excludes the 40 wrong ones is 0.61.
    conf = np.array([0.99] * 80 + [0.6] * 40)
    agree = np.array([1] * 80 + [0] * 40)
    result = selective_threshold(conf, agree, target_agreement=0.9)
    assert isinstance(result, SelectiveThreshold)
    assert result.threshold == pytest.approx(0.61)
    assert result.coverage == pytest.approx(80 / 120)
    mask = result.trust(np.array([0.995, 0.99, 0.5]))
    assert mask.tolist() == [True, True, False]
    assert mask.dtype == bool


def test_no_safe_threshold_is_a_judgekit_error() -> None:
    assert issubclass(NoSafeThresholdError, JudgekitError)
    with pytest.raises(JudgekitError):
        selective_threshold(np.array([0.9, 0.8]), np.array([0, 1]))


# ---------- the guarantee (simulation, seeded) ----------


def _guarantee_rate(method: str, reps: int, seed: int) -> tuple[float, float]:
    """Fraction of calibration draws whose threshold truly meets the target.

    Confidence C ~ Uniform(0.5, 1) and P(agree | C) = C, so the true
    agreement above threshold t is E[C | C >= t] = (1 + t) / 2. Target 0.9
    is met exactly when t >= 0.8, which makes the check tight. Abstaining
    entirely (NoSafeThresholdError) is always safe and counts as met. Also
    returns the rate for the naive rule "loosest threshold whose empirical
    agreement reaches the target".
    """
    rng = np.random.default_rng(seed)
    target, delta = 0.9, 0.2
    grid = np.round(np.linspace(0.95, 0.5, 46), 2)
    met = 0
    naive_met = 0
    for _ in range(reps):
        conf = rng.uniform(0.5, 1.0, 2000)
        agree = (rng.random(2000) < conf).astype(int)
        try:
            result = selective_threshold(
                conf,
                agree,
                target_agreement=target,
                delta=delta,
                thresholds=grid,
                method=method,  # type: ignore[arg-type]
            )
            met += int((1 + result.threshold) / 2 >= target)
        except NoSafeThresholdError:
            met += 1
        naive = [t for t in grid if agree[conf >= t].mean() >= target]
        naive_met += int(not naive or (1 + min(naive)) / 2 >= target)
    return met / reps, naive_met / reps


@pytest.mark.parametrize("method", ["fixed_sequence", "bonferroni"])
def test_guarantee_holds_with_probability_one_minus_delta(method: str) -> None:
    rate, naive_rate = _guarantee_rate(method, reps=200, seed=21)
    # Nominal 1 - delta = 0.8; binomial sd over 200 reps is about 0.03.
    assert rate >= 0.75
    # Picking the loosest threshold whose empirical agreement looks fine
    # misses the target in about a third of draws, breaking the promise.
    assert naive_rate < 0.75


# ---------- validation ----------


def test_rejects_bad_inputs() -> None:
    conf = np.array([0.9, 0.8])
    agree = np.array([1, 0])
    with pytest.raises(ValueError, match="1-D"):
        selective_threshold(conf.reshape(2, 1), agree)
    with pytest.raises(ValueError, match="same length"):
        selective_threshold(conf, agree[:1])
    with pytest.raises(ValueError, match="non-empty"):
        selective_threshold(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="finite"):
        selective_threshold(np.array([np.nan, 0.8]), agree)
    with pytest.raises(ValueError, match="0/1"):
        selective_threshold(conf, np.array([0.5, 1.0]))
    with pytest.raises(ValueError, match="target_agreement"):
        selective_threshold(conf, agree, target_agreement=1.0)
    with pytest.raises(ValueError, match="delta"):
        selective_threshold(conf, agree, delta=0.0)
    with pytest.raises(ValueError, match="method"):
        selective_threshold(conf, agree, method="holm")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="thresholds"):
        selective_threshold(conf, agree, thresholds=np.array([]))
