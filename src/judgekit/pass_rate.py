"""Bias-corrected pass rate for binary (pass/fail) judges.

A binary judge that says "pass" on 64% of outputs does not mean 64% of
outputs pass. A judge with sensitivity ``q1 = P(judge pass | human pass)``
and specificity ``q0 = P(judge fail | human fail)`` reports, in
expectation,

    p = q1 · θ + (1 - q0) · (1 - θ)

where ``θ`` is the true (human) pass rate. Inverting gives the
Rogan-Gladen (1978) estimator, borrowed from epidemiology, where it
corrects disease prevalence for an imperfect test:

    θ̂ = (p̂ + q̂0 - 1) / (q̂0 + q̂1 - 1)

``q̂0`` and ``q̂1`` come from a human-labelled calibration set, ``p̂`` from
the judge's verdicts on the items you actually want to score. The
denominator is Youden's ``J = q0 + q1 - 1``. ``J <= 0`` means the judge is
no better than a coin flip (or is inverted), the correction is undefined,
and :func:`corrected_pass_rate` raises :class:`JudgeTooWeakError` rather
than returning a number. Small positive ``J`` is legal but the interval
width scales like ``1 / J``, which the interval reports honestly.

The confidence interval follows Lee et al. (2025), "How to Correctly
Report LLM-as-a-Judge Evaluations": a delta-method interval whose
variance adds the uncertainty of all three estimates,

    Var(θ̂) = [p(1-p)/n + (1-θ)² q0(1-q0)/m0 + θ² q1(1-q1)/m1] / J²,

computed on adjusted-Wald smoothed inputs (``z²/2`` pseudo-successes and
pseudo-failures on the test set, one of each on each calibration group)
with the centre shift of Lang and Reiczigel (2014). Ignoring the
calibration-set terms, as most reports do, gives intervals that are far
too narrow when the calibration set is small. Endpoints are clipped to
``[0, 1]``.

Practical notes:

- Estimate ``q0`` and ``q1`` on outputs of the system you are scoring.
  Fiedler (2026) shows that reusing one calibration set to compare
  several systems can flip the sign of the comparison when the judge's
  error rates differ between systems.
- The labelled calibration items and the scored items should be
  separate, independent samples.

References
----------
- Rogan, Gladen (1978), "Estimating prevalence from the results of a
  screening test", American Journal of Epidemiology 107(1).
- Lang, Reiczigel (2014), "Confidence limits for prevalence of disease
  adjusted for estimated sensitivity and specificity", Preventive
  Veterinary Medicine 113(1).
- Lee, Zeng, Jeong, Sohn, Lee (2025), "How to Correctly Report
  LLM-as-a-Judge Evaluations", arXiv:2511.21140. Eqs. 7 to 12.
- Fiedler (2026), "Bias and Uncertainty in LLM-as-a-Judge Estimation",
  arXiv:2605.06939.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from judgekit.calibration import ConfidenceInterval
from judgekit.exceptions import JudgekitError


class JudgeTooWeakError(JudgekitError):
    """The judge is no better than chance (sensitivity + specificity <= 1).

    The Rogan-Gladen correction divides by ``sensitivity + specificity - 1``;
    at or below zero the judge's verdicts carry no usable signal about the
    true pass rate, so judgekit refuses to produce one.
    """


@dataclass(frozen=True)
class CorrectedPassRate:
    """Output of :func:`corrected_pass_rate`.

    Attributes
    ----------
    point_estimate : bias-corrected pass rate, clipped to ``[0, 1]``.
    unclipped_estimate : the raw Rogan-Gladen value. Outside ``[0, 1]``
        means sampling noise pushed the correction past the boundary,
        usually a sign the calibration set is too small.
    confidence_interval : two-sided interval, clipped to ``[0, 1]``.
    confidence : nominal coverage of ``confidence_interval``.
    observed_pass_rate : fraction of scored items the judge passed.
    sensitivity : estimated ``P(judge pass | human pass)``.
    specificity : estimated ``P(judge fail | human fail)``.
    n_scored : number of judge-only items behind ``observed_pass_rate``.
    n_positive : calibration items a human marked pass.
    n_negative : calibration items a human marked fail.
    """

    point_estimate: float
    unclipped_estimate: float
    confidence_interval: ConfidenceInterval
    confidence: float
    observed_pass_rate: float
    sensitivity: float
    specificity: float
    n_scored: int
    n_positive: int
    n_negative: int

    @property
    def youden_j(self) -> float:
        """``sensitivity + specificity - 1``: 1 is a perfect judge, 0 a coin flip."""
        return self.sensitivity + self.specificity - 1.0


def _as_binary(values: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array")
    if arr.size and not np.all(np.isin(arr, (0, 1))):
        raise ValueError(f"{name} must contain only 0/1 (or bool) values")
    return arr.astype(int)


def _clip01(x: float) -> float:
    return min(1.0, max(0.0, x))


def rogan_gladen(observed_pass_rate: float, sensitivity: float, specificity: float) -> float:
    """Rogan-Gladen point estimate from known rates, clipped to ``[0, 1]``.

    Use this when sensitivity and specificity come from somewhere else (a
    published judge audit, a larger past study). When you have the
    labelled data, prefer :func:`corrected_pass_rate`, which also returns
    an interval.

    Raises
    ------
    JudgeTooWeakError
        If ``sensitivity + specificity <= 1``.
    """
    for name, value in (
        ("observed_pass_rate", observed_pass_rate),
        ("sensitivity", sensitivity),
        ("specificity", specificity),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    j = sensitivity + specificity - 1.0
    if j <= 0.0:
        raise JudgeTooWeakError(
            f"sensitivity + specificity = {sensitivity + specificity:.3f} <= 1: the judge is "
            "no better than chance, so its pass rate cannot be corrected"
        )
    return _clip01((observed_pass_rate + specificity - 1.0) / j)


def corrected_pass_rate(
    labels: np.ndarray,
    labeled_verdicts: np.ndarray,
    unlabeled_verdicts: np.ndarray,
    *,
    confidence: float = 0.95,
) -> CorrectedPassRate:
    """Estimate the true pass rate from a binary judge, with an honest CI.

    Parameters
    ----------
    labels : 1-D 0/1 array of human verdicts on the calibration items
        (1 = pass). Both classes must be present.
    labeled_verdicts : 1-D 0/1 array of the judge's verdicts on the same
        calibration items. Threshold continuous judge scores first.
    unlabeled_verdicts : 1-D 0/1 array of the judge's verdicts on the
        items you want the pass rate of.
    confidence : nominal coverage of the two-sided interval.

    Returns
    -------
    CorrectedPassRate

    Raises
    ------
    JudgeTooWeakError
        If the estimated sensitivity + specificity is at most 1, or if the
        smoothed rates used for the interval are.
    ValueError
        On malformed input or a calibration set missing a class.
    """
    y = _as_binary(labels, "labels")
    v = _as_binary(labeled_verdicts, "labeled_verdicts")
    v_u = _as_binary(unlabeled_verdicts, "unlabeled_verdicts")
    if y.size != v.size:
        raise ValueError("labels and labeled_verdicts must have the same length")
    if v_u.size == 0:
        raise ValueError("unlabeled_verdicts must be non-empty")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    m1 = int(y.sum())
    m0 = int(y.size - m1)
    if m1 == 0 or m0 == 0:
        raise ValueError(
            "labels must contain both human passes and human fails; sensitivity and "
            "specificity cannot be estimated otherwise"
        )
    n = int(v_u.size)

    q1 = float(np.sum((y == 1) & (v == 1))) / m1
    q0 = float(np.sum((y == 0) & (v == 0))) / m0
    p = float(v_u.mean())
    point = rogan_gladen(p, q1, q0)
    unclipped = (p + q0 - 1.0) / (q0 + q1 - 1.0)

    # Lee et al. (2025) Eqs. 8 to 12: adjusted-Wald smoothing, delta-method
    # variance over test and calibration sets, Lang-Reiczigel centre shift.
    z = float(norm.ppf(0.5 + confidence / 2.0))
    z2 = z * z
    p_t = (n * p + z2 / 2.0) / (n + z2)
    q0_t = (m0 * q0 + 1.0) / (m0 + 2.0)
    q1_t = (m1 * q1 + 1.0) / (m1 + 2.0)
    n_t, m0_t, m1_t = n + z2, m0 + 2.0, m1 + 2.0
    j_t = q0_t + q1_t - 1.0
    if j_t <= 0.0:
        raise JudgeTooWeakError(
            "the smoothed sensitivity + specificity is <= 1: the calibration set is too "
            "small to tell this judge apart from chance"
        )
    th_t = (p_t + q0_t - 1.0) / j_t
    shift = (
        2.0 * z2 * (-(1.0 - th_t) * q0_t * (1.0 - q0_t) / m0_t + th_t * q1_t * (1.0 - q1_t) / m1_t)
    )
    var = (
        p_t * (1.0 - p_t) / n_t
        + (1.0 - th_t) ** 2 * q0_t * (1.0 - q0_t) / m0_t
        + th_t**2 * q1_t * (1.0 - q1_t) / m1_t
    )
    se = math.sqrt(var) / j_t
    centre = th_t + shift
    return CorrectedPassRate(
        point_estimate=point,
        unclipped_estimate=unclipped,
        confidence_interval=ConfidenceInterval(_clip01(centre - z * se), _clip01(centre + z * se)),
        confidence=confidence,
        observed_pass_rate=p,
        sensitivity=q1,
        specificity=q0,
        n_scored=n,
        n_positive=m1,
        n_negative=m0,
    )
