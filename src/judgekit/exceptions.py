"""Public exception hierarchy for judgekit.

Every judgekit-specific failure (stale calibration, unreadable state file,
a judge too weak to correct, no certifiable trust threshold)
inherits from :class:`JudgekitError` so callers can write a single
``except JudgekitError`` block at a boundary without enumerating the
subclasses. Invalid arguments still raise :class:`ValueError`, and using
an unfitted object still raises :class:`RuntimeError`, as in any Python
library.

The class hierarchy is:

    RuntimeError
    └── JudgekitError              # catch-all
        ├── CalibrationStaleError  # raised by JudgeHarness when drift >= fail
        ├── StateFormatError       # raised by load_harness on bad/old state
        ├── JudgeTooWeakError      # raised by corrected_pass_rate when J <= 0
        └── NoSafeThresholdError   # raised by selective_threshold when none certifies

``CalibrationStaleError`` and ``StateFormatError`` remain re-exported
from :mod:`judgekit.harness` and :mod:`judgekit.persistence` respectively
for backwards-compatible imports. ``JudgeTooWeakError`` lives in
:mod:`judgekit.pass_rate` and ``NoSafeThresholdError`` in
:mod:`judgekit.selective`.
"""

from __future__ import annotations


class JudgekitError(RuntimeError):
    """Base class for judgekit-specific errors.

    Subclassing :class:`RuntimeError` (not :class:`Exception`) preserves
    the pre-1.0 behaviour where ``CalibrationStaleError`` and
    ``StateFormatError`` were direct ``RuntimeError`` subclasses, so code
    that does ``except RuntimeError`` continues to work.
    """
