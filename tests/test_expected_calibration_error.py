"""Tests for expected_calibration_error (ECE)."""

from __future__ import annotations

import numpy as np
import pytest

from judgekit import IsotonicCalibrator, expected_calibration_error


def _reference_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int) -> float:
    """Straightforward loop over equal-width bins; the last bin includes 1.0."""
    total = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        in_bin = (probs >= lo) & ((probs < hi) if b < n_bins - 1 else (probs <= hi))
        if in_bin.any():
            total += in_bin.mean() * abs(probs[in_bin].mean() - labels[in_bin].mean())
    return float(total)


def test_hand_computed_value() -> None:
    # Bin [0.0, 0.5): predictions 0.2, 0.2 vs labels 0, 1 -> |0.2 - 0.5| = 0.3, weight 1/2.
    # Bin [0.5, 1.0]: predictions 0.9, 0.9 vs labels 1, 1 -> |0.9 - 1.0| = 0.1, weight 1/2.
    probs = np.array([0.2, 0.2, 0.9, 0.9])
    labels = np.array([0.0, 1.0, 1.0, 1.0])
    assert expected_calibration_error(probs, labels, n_bins=2) == pytest.approx(0.2)


def test_perfect_calibration_is_zero() -> None:
    probs = np.array([0.25, 0.25, 0.25, 0.25, 0.75, 0.75, 0.75, 0.75])
    labels = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0])
    assert expected_calibration_error(probs, labels) == pytest.approx(0.0)


def test_matches_reference_on_random_data() -> None:
    rng = np.random.default_rng(0)
    probs = rng.uniform(0, 1, size=1000)
    labels = (rng.uniform(0, 1, size=1000) < probs**2).astype(float)
    for n_bins in (1, 5, 10, 15):
        assert expected_calibration_error(probs, labels, n_bins=n_bins) == pytest.approx(
            _reference_ece(probs, labels, n_bins)
        )


def test_scores_of_exactly_one_land_in_the_last_bin() -> None:
    probs = np.array([1.0, 1.0])
    labels = np.array([1.0, 1.0])
    assert expected_calibration_error(probs, labels, n_bins=10) == pytest.approx(0.0)


def test_accepts_lists_and_soft_labels() -> None:
    assert expected_calibration_error([0.3, 0.7], [0.3, 0.7]) == pytest.approx(0.0)


def test_calibration_reduces_ece() -> None:
    # An overconfident judge: raw scores pushed toward 0 and 1.
    rng = np.random.default_rng(1)
    true_p = rng.uniform(0.1, 0.9, size=2000)
    labels = (rng.uniform(0, 1, size=2000) < true_p).astype(float)
    raw = 1.0 / (1.0 + np.exp(-3.0 * np.log(true_p / (1.0 - true_p))))
    calibrated = IsotonicCalibrator().fit(raw[:1000], labels[:1000]).predict(raw[1000:])
    assert expected_calibration_error(calibrated, labels[1000:]) < expected_calibration_error(
        raw[1000:], labels[1000:]
    )


@pytest.mark.parametrize(
    ("probs", "labels", "match"),
    [
        ([0.1, 0.2], [0.0], "same length"),
        ([], [], "non-empty"),
        ([[0.1, 0.2]], [[0.0, 1.0]], "1-D"),
        ([0.1, 1.2], [0.0, 1.0], r"probs must lie in \[0, 1\]"),
        ([0.1, float("nan")], [0.0, 1.0], r"probs must lie in \[0, 1\]"),
        ([0.1, 0.2], [0.0, 2.0], r"labels must lie in \[0, 1\]"),
        ([0.1, 0.2], [0.0, float("nan")], r"labels must lie in \[0, 1\]"),
    ],
)
def test_rejects_bad_inputs(probs: list[object], labels: list[object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        expected_calibration_error(np.asarray(probs), np.asarray(labels))


def test_rejects_invalid_n_bins() -> None:
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error([0.1, 0.9], [0.0, 1.0], n_bins=0)


def test_n_bins_is_keyword_only() -> None:
    with pytest.raises(TypeError):
        expected_calibration_error([0.1, 0.9], [0.0, 1.0], 10)  # type: ignore[misc]
