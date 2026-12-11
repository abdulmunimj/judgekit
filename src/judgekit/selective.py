"""Selective evaluation: trust the judge only where it provably agrees with humans.

A judge does not have to score every item. If it can abstain on the items
it is unsure about and send them to a human, the verdicts it does keep can
carry a guarantee. Jung, Brahman and Choi (2024), "Trust or Escalate",
calibrate a confidence threshold ``λ̂`` on a human-labelled set so that,
with probability at least ``1 - δ`` over the draw of that set,

    P(judge agrees with human | confidence >= λ̂) >= target_agreement.

The machinery is Learn-then-Test (Angelopoulos et al. 2021). For each
candidate threshold ``λ`` on a grid fixed in advance, test the null "the
disagreement rate above ``λ`` exceeds ``α = 1 - target_agreement``" with
the exact binomial p-value

    p(λ) = P(Binomial(n(λ), α) <= k(λ)),

where ``n(λ)`` counts calibration items with confidence ``>= λ`` and
``k(λ)`` the judge-human disagreements among them. Every threshold whose
null is rejected is certified; ``λ̂`` is the loosest certified one. Two
ways to control the chance of certifying a bad threshold at ``δ``:

- ``method="bonferroni"`` (default): test each threshold at
  ``δ / len(grid)``. Valid for any grid and any shape of the risk curve.
  Thresholds that keep too few items simply fail, so a fine default grid
  works with continuous confidences.
- ``method="fixed_sequence"``: the exact procedure of Jung et al. Test
  from the strictest threshold down at level ``δ`` and stop at the first
  failure. No multiplicity penalty, but the walk ends at once if the
  strictest thresholds keep too few items to pass (fewer than
  ``log δ / log(1 - α)``, about 22 items for ``α = δ = 0.1``). Use it
  with a grid whose top threshold you picked from domain knowledge, or
  with confidences that tie at the top (for example the vote share of a
  panel of judges).

If no threshold can be certified, :func:`selective_threshold` raises
:class:`NoSafeThresholdError` instead of handing back a threshold that
only looks safe. More calibration data, a lower ``target_agreement`` or
a larger ``δ`` are the levers.

What counts as "confidence" is up to you: any score where higher means
the judge is more likely right. With a calibrated binary judge that
outputs ``p = P(pass)``, ``max(p, 1 - p)`` is the natural choice. The
guarantee assumes the calibration items are exchangeable with the items
the threshold is later applied to, so recalibrate when the judge drifts.

References
----------
- Jung, Brahman, Choi (2024), "Trust or Escalate: LLM Judges with Provable
  Guarantees for Human Agreement", arXiv:2407.18370. Eq. 5 and Theorem 1.
- Angelopoulos, Bates, Candès, Jordan, Lei (2021), "Learn then Test:
  Calibrating Predictive Algorithms to Achieve Risk Control",
  arXiv:2110.01052. Bonferroni and fixed sequence testing.
- Clopper, Pearson (1934), for the reported one-sided agreement bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import binom

from judgekit.exceptions import JudgekitError

# Default grid: 0.01 steps from 1 down to 0. Fixed before seeing data, as
# both procedures require, and short, because Bonferroni divides delta by
# its length.
_DEFAULT_GRID = np.round(np.linspace(1.0, 0.0, 101), 2)


class NoSafeThresholdError(JudgekitError):
    """No confidence threshold meets the requested agreement guarantee.

    Raised by :func:`selective_threshold`. Every item would have to be
    escalated to a human.
    """


@dataclass(frozen=True)
class SelectiveThreshold:
    """Output of :func:`selective_threshold`.

    Attributes
    ----------
    threshold : trust the judge on items with ``confidence >= threshold``,
        escalate the rest.
    target_agreement : the guaranteed agreement level, ``1 - α``.
    delta : the guarantee holds with probability at least ``1 - delta``.
    method : ``"bonferroni"`` or ``"fixed_sequence"``.
    coverage : fraction of calibration items the judge keeps at
        ``threshold``. Expect roughly this share of future items to be
        judged automatically.
    empirical_agreement : judge-human agreement among the kept
        calibration items.
    agreement_lower_bound : one-sided Clopper-Pearson lower bound on
        agreement among kept items, at the per-test level the method used
        (``delta / len(grid)`` for Bonferroni, ``delta`` otherwise). At
        least ``target_agreement`` by construction.
    n_kept : number of calibration items with ``confidence >= threshold``.
    n_calibration : size of the calibration set.
    """

    threshold: float
    target_agreement: float
    delta: float
    method: str
    coverage: float
    empirical_agreement: float
    agreement_lower_bound: float
    n_kept: int
    n_calibration: int

    def trust(self, confidences: np.ndarray) -> np.ndarray:
        """Boolean mask: ``True`` where the judge's verdict can be kept."""
        return np.asarray(np.asarray(confidences, dtype=float) >= self.threshold, dtype=bool)


def _binomial_p_value(k: int, n: int, alpha: float) -> float:
    """Exact p-value for H0: disagreement rate > ``alpha``, given ``k`` of ``n``.

    ``P(Binomial(n, alpha) <= k)``. No kept items means no evidence: 1.0.
    """
    if n == 0:
        return 1.0
    return float(binom.cdf(k, n, alpha))


def _disagreement_upper_bound(k: int, n: int, level: float) -> float:
    """One-sided Clopper-Pearson ``1 - level`` upper bound for ``k / n``."""
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - level, k + 1, n - k))


def selective_threshold(
    confidences: np.ndarray,
    agreements: np.ndarray,
    *,
    target_agreement: float = 0.9,
    delta: float = 0.1,
    thresholds: np.ndarray | None = None,
    method: Literal["bonferroni", "fixed_sequence"] = "bonferroni",
) -> SelectiveThreshold:
    """Pick the loosest confidence threshold with a human-agreement guarantee.

    Parameters
    ----------
    confidences : 1-D array of the judge's confidence on each calibration
        item. Higher must mean "more likely to agree with the human".
    agreements : 1-D 0/1 (or bool) array, 1 where the judge's verdict
        matched the human label on that item.
    target_agreement : required agreement among kept items, ``1 - α``.
        Must be in ``(0, 1)``.
    delta : allowed failure probability of the guarantee, in ``(0, 1)``.
    thresholds : candidate thresholds, fixed before seeing the data.
        Defaults to 0.01 steps from 1 down to 0, which suits confidences
        in ``[0, 1]``. Duplicates are dropped.
    method : ``"bonferroni"`` (default) or ``"fixed_sequence"``; see the
        module docstring for when to use which.

    Returns
    -------
    SelectiveThreshold

    Raises
    ------
    NoSafeThresholdError
        If no threshold can be certified.
    ValueError
        On malformed input.
    """
    conf = np.asarray(confidences, dtype=float)
    agree = np.asarray(agreements)
    if conf.ndim != 1 or agree.ndim != 1:
        raise ValueError("confidences and agreements must be 1-D arrays")
    if conf.size != agree.size:
        raise ValueError("confidences and agreements must have the same length")
    if conf.size == 0:
        raise ValueError("calibration set must be non-empty")
    if not np.all(np.isfinite(conf)):
        raise ValueError("confidences must be finite")
    if not np.all(np.isin(agree, (0, 1))):
        raise ValueError("agreements must contain only 0/1 (or bool) values")
    if not 0.0 < target_agreement < 1.0:
        raise ValueError("target_agreement must be in (0, 1)")
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must be in (0, 1)")
    if method not in ("bonferroni", "fixed_sequence"):
        raise ValueError("method must be 'bonferroni' or 'fixed_sequence'")
    if thresholds is None:
        grid = _DEFAULT_GRID
    else:
        grid = np.asarray(thresholds, dtype=float)
        if grid.ndim != 1 or grid.size == 0 or not np.all(np.isfinite(grid)):
            raise ValueError("thresholds must be a non-empty 1-D array of finite values")
        grid = np.unique(grid)[::-1]

    disagree = 1 - agree.astype(int)
    alpha = 1.0 - target_agreement
    level = delta / grid.size if method == "bonferroni" else delta
    chosen: float | None = None
    chosen_n = 0
    chosen_k = 0
    for lam in grid:
        kept = conf >= lam
        n_kept = int(kept.sum())
        k = int(disagree[kept].sum())
        if _binomial_p_value(k, n_kept, alpha) <= level:
            chosen, chosen_n, chosen_k = float(lam), n_kept, k
        elif method == "fixed_sequence":
            break
    if chosen is None:
        raise NoSafeThresholdError(
            f"no confidence threshold certifies {target_agreement:.0%} agreement with "
            f"probability {1 - delta:.0%} on {conf.size} calibration items; label more "
            "items, lower target_agreement, or raise delta"
        )
    return SelectiveThreshold(
        threshold=chosen,
        target_agreement=target_agreement,
        delta=delta,
        method=method,
        coverage=chosen_n / conf.size,
        empirical_agreement=1.0 - chosen_k / chosen_n,
        agreement_lower_bound=1.0 - _disagreement_upper_bound(chosen_k, chosen_n, level),
        n_kept=chosen_n,
        n_calibration=int(conf.size),
    )
