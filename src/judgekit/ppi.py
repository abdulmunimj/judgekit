"""Prediction-powered inference (PPI++) for judge-assisted metrics.

The usual way to report an eval metric is to average judge scores over
every item. That number is cheap but biased: whatever the judge gets
systematically wrong goes straight into the headline. The other honest
option, averaging human labels, is unbiased but needs many labels to get
a tight interval.

Prediction-powered inference (Angelopoulos et al. 2023) uses both. Take a
small set of ``n`` items with a human label ``Y`` and a judge score ``f``,
plus a large set of ``N`` items that only have a judge score. The
estimator

    θ̂_λ = λ · mean(f_unlabeled) + mean(Y - λ · f_labeled)

is unbiased for ``E[Y]`` for every fixed ``λ``: the second term measures
the judge's bias on the labelled items and subtracts it. Its variance is

    Var(θ̂_λ) = λ² · Var(f) / N + Var(Y - λ f) / n

so a good judge (``f`` close to ``Y``) shrinks the interval, and a bad
judge cannot bias it. PPI++ (Angelopoulos, Duchi and Zrnic 2024) picks
the ``λ`` that minimises that variance,

    λ* = Cov(Y, f) / ((1 + n / N) · Var(f)),

estimated from the data. ``λ = 0`` is the classical labels-only interval
and ``λ = 1`` is the original PPI estimator. Following the reference
implementation (``ppi_py``), the data-driven ``λ`` is clipped to
``[0, 1]``: the result is never asymptotically worse than the labels-only
interval and never trusts the judge more than vanilla PPI does.

Assumptions you are responsible for:

- The labelled and unlabelled items are i.i.d. draws from the same
  distribution. Choose which items get human labels at random, not
  because they looked interesting.
- The judge scores ``f`` must not have been fit on the labelled items.
  If you calibrate the judge first (recommended, it raises ``Cov(Y, f)``),
  fit the calibrator on a separate split, or the unbiasedness argument
  breaks.

The interval is a normal-approximation (CLT) interval, so it is
asymptotic. In simulation it holds nominal coverage from around
``n = 100`` labelled items; below that, treat it as approximate.

References
----------
- Angelopoulos, Bates, Fannjiang, Jordan, Zrnic (2023), "Prediction-powered
  inference", Science 382(6671). arXiv:2301.09633.
- Angelopoulos, Duchi, Zrnic (2024), "PPI++: Efficient Prediction-Powered
  Inference", arXiv:2311.01453. Example for the mean, optimal λ.
- Boyeau, Angelopoulos, Yosef, Malik, Jordan (2024), "AutoEval Done Right:
  Using Synthetic Data for Model Evaluation", arXiv:2403.07008. PPI++
  applied to LLM evaluation.
- Reference implementation: ``ppi_py`` (``ppi_mean_ci``,
  ``ppi_mean_pointestimate``), https://github.com/aangelopoulos/ppi_py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from judgekit.calibration import ConfidenceInterval


@dataclass(frozen=True)
class PPIResult:
    """Output of :func:`ppi_mean`.

    Attributes
    ----------
    point_estimate : the PPI++ estimate of the mean human label.
    confidence_interval : two-sided normal-approximation interval.
    std_error : standard error of ``point_estimate``.
    lam : the power-tuning parameter actually used.
    confidence : nominal coverage of ``confidence_interval``.
    n_labeled : number of items with a human label and a judge score.
    n_unlabeled : number of items with only a judge score.
    classical_std_error : standard error of the labels-only mean
        (``λ = 0``). Compare with ``std_error`` to see what the judge bought.
    """

    point_estimate: float
    confidence_interval: ConfidenceInterval
    std_error: float
    lam: float
    confidence: float
    n_labeled: int
    n_unlabeled: int
    classical_std_error: float

    @property
    def effective_n_labeled(self) -> float:
        """Labels-only sample size that would give the same standard error.

        ``n_labeled * (classical_std_error / std_error) ** 2``. A value of
        300 from 100 real labels means the judge was worth 200 extra human
        labels. Returns ``inf`` when ``std_error`` is zero but the
        labels-only error is not.
        """
        if self.std_error == 0.0:
            return float(self.n_labeled) if self.classical_std_error == 0.0 else math.inf
        return float(self.n_labeled * (self.classical_std_error / self.std_error) ** 2)


def _as_1d(values: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def ppi_optimal_lambda(
    labels: np.ndarray,
    labeled_scores: np.ndarray,
    unlabeled_scores: np.ndarray,
) -> float:
    """Variance-minimising PPI++ power-tuning parameter, clipped to ``[0, 1]``.

    ``λ̂ = Ĉov(Y, f) / ((1 + n / N) · V̂ar(f))``, where the covariance is
    the (biased, ``1/n``) sample covariance on the labelled items and the
    variance pools the judge scores of both sets (unbiased, ``1/(n+N-1)``).
    The estimator choices match ``ppi_py._calc_lam_glm`` for the mean, so
    results are comparable. Returns ``0.0`` when the judge scores are
    constant, because a constant judge carries no information.
    """
    y = _as_1d(labels, "labels")
    f = _as_1d(labeled_scores, "labeled_scores")
    f_u = _as_1d(unlabeled_scores, "unlabeled_scores")
    if y.size != f.size:
        raise ValueError("labels and labeled_scores must have the same length")
    if y.size < 2:
        raise ValueError("need at least 2 labelled items")
    if f_u.size < 1:
        raise ValueError("unlabeled_scores must be non-empty")
    n = y.size
    big_n = f_u.size
    cov_yf = float(np.mean((y - y.mean()) * (f - f.mean())))
    var_f = float(np.var(np.concatenate([f, f_u]), ddof=1))
    if var_f <= 0.0:
        return 0.0
    lam = cov_yf / ((1.0 + n / big_n) * var_f)
    return float(np.clip(lam, 0.0, 1.0))


def ppi_mean(
    labels: np.ndarray,
    labeled_scores: np.ndarray,
    unlabeled_scores: np.ndarray,
    *,
    confidence: float = 0.95,
    lam: float | None = None,
) -> PPIResult:
    """Estimate the mean human label from a few labels plus many judge scores.

    Use this when you have a small human-labelled anchor set and a large
    pool of judge-scored items, and you want the headline metric (pass
    rate, mean quality score) with an interval that is valid even if the
    judge is biased.

    Parameters
    ----------
    labels : 1-D array of human labels ``Y`` on the labelled items. Any
        real-valued metric works (0/1 pass, a 1 to 5 score, ...).
    labeled_scores : 1-D array of judge scores ``f`` on the same items,
        on the same scale as ``labels`` (calibrated scores are ideal).
    unlabeled_scores : 1-D array of judge scores on the items that have
        no human label.
    confidence : nominal coverage of the two-sided interval.
    lam : power-tuning parameter. ``None`` (default) estimates the
        variance-optimal value with :func:`ppi_optimal_lambda`. ``0.0``
        gives the classical labels-only mean; ``1.0`` gives vanilla PPI.
        Any fixed finite value keeps the estimator unbiased.

    Returns
    -------
    PPIResult

    Notes
    -----
    Standard errors use the ``1/n`` (population) variance, as in
    ``ppi_py.ppi_mean_ci``:
    ``se² = λ² · var(f_unlabeled) / N + var(Y - λ f_labeled) / n``.
    """
    y = _as_1d(labels, "labels")
    f = _as_1d(labeled_scores, "labeled_scores")
    f_u = _as_1d(unlabeled_scores, "unlabeled_scores")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if lam is None:
        lam_used = ppi_optimal_lambda(y, f, f_u)
    else:
        if not math.isfinite(lam):
            raise ValueError("lam must be a finite float")
        if y.size != f.size:
            raise ValueError("labels and labeled_scores must have the same length")
        if y.size < 2:
            raise ValueError("need at least 2 labelled items")
        if f_u.size < 1:
            raise ValueError("unlabeled_scores must be non-empty")
        lam_used = float(lam)

    n = y.size
    big_n = f_u.size
    point = float(lam_used * f_u.mean() + np.mean(y - lam_used * f))
    var_imputed = float(np.var(lam_used * f_u)) / big_n
    var_rectifier = float(np.var(y - lam_used * f)) / n
    se = math.sqrt(var_imputed + var_rectifier)
    z = float(norm.ppf(0.5 + confidence / 2.0))
    classical_se = float(np.std(y)) / math.sqrt(n)
    return PPIResult(
        point_estimate=point,
        confidence_interval=ConfidenceInterval(point - z * se, point + z * se),
        std_error=se,
        lam=lam_used,
        confidence=confidence,
        n_labeled=int(n),
        n_unlabeled=int(big_n),
        classical_std_error=classical_se,
    )
