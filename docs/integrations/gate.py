"""CI gate: refuse to publish judge scores when the saved calibration is stale.

Copy this file into your repo. Usage:

    python gate.py STATE_DIR SCORES.jsonl

STATE_DIR is what `judgekit calibrate --out` (or `JudgeHarness.save`) wrote.
SCORES.jsonl holds the new batch, one `{"item": "...", "score": 0.7}` per line,
with scores already mapped to [0, 1].

Exit code 0: calibration still fits, the calibrated pass rate and its CI are
printed. Exit code 1: the score distribution drifted past the fail threshold
(`CalibrationStaleError`), so the numbers must not be published.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from judgekit import CalibrationStaleError, JudgeHarness, JudgeOutput


def read_scores(path: str) -> dict[str, float]:
    scores: dict[str, float] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            scores[str(record["item"])] = float(record["score"])
    return scores


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    state_dir, scores_path = argv
    scores = read_scores(scores_path)

    def judge(item: str) -> JudgeOutput:
        return JudgeOutput(score=scores[item])

    harness = JudgeHarness.load(state_dir, judge=judge)
    try:
        result = harness.evaluate(list(scores), rng=np.random.default_rng(0))
    except CalibrationStaleError as err:
        print(f"judgekit gate FAILED: {err}", file=sys.stderr)
        return 1
    if result.drift.is_drifted:  # state saved with strict=False: still fail CI
        print(f"judgekit gate FAILED: drift PSI={result.drift.psi:.3f}", file=sys.stderr)
        return 1
    lo, hi = result.confidence_interval
    print(
        f"judgekit gate ok: n={result.n} calibrated mean={result.point_estimate:.3f} "
        f"CI{int(result.confidence * 100)}=[{lo:.3f}, {hi:.3f}] "
        f"raw mean={float(result.raw_scores.mean()):.3f} "
        f"drift={result.drift.verdict} (PSI={result.drift.psi:.3f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
