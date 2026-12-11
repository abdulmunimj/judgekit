"""Regenerate the tiny JSONL fixtures used by the integration guides.

judge_scores.jsonl   raw judge scores for 60 human-labeled items
human_labels.jsonl   the human labels for the same 60 items
ci_scores.jsonl      a new batch scored by the same judge (same score histogram)
ci_scores_drifted.jsonl  the same batch after a judge-model update inflated scores

The judge is overconfident on purpose: P(human says pass) = score ** 2.
Run from anywhere: python make_fixtures.py
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
rng = np.random.default_rng(7)


def write(name: str, rows: list[dict[str, object]]) -> None:
    with (HERE / name).open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


n = 60
scores = np.round(np.clip(rng.beta(4, 1.6, size=n), 0.0, 1.0), 3)
labels = (rng.random(n) < scores**2).astype(float)
ids = [f"ex-{i:03d}" for i in range(n)]
write(
    "judge_scores.jsonl", [{"item": i, "score": float(s)} for i, s in zip(ids, scores, strict=True)]
)
write(
    "human_labels.jsonl", [{"item": i, "label": float(y)} for i, y in zip(ids, labels, strict=True)]
)

# New batch: every score stays inside its 0.1-wide histogram bin, so the
# score distribution matches the calibration set (no drift).
bins = np.minimum(np.floor(scores * 10), 9)
ci = np.round(np.clip(bins / 10 + rng.uniform(0.005, 0.095, size=n), 0.0, 1.0), 3)
ci_ids = [f"new-{i:03d}" for i in range(n)]
write("ci_scores.jsonl", [{"item": i, "score": float(s)} for i, s in zip(ci_ids, ci, strict=True)])

# Same batch after an upstream judge update: every score pushed up.
drifted = np.round(np.clip(ci + 0.3, 0.0, 1.0), 3)
write(
    "ci_scores_drifted.jsonl",
    [{"item": i, "score": float(s)} for i, s in zip(ci_ids, drifted, strict=True)],
)
