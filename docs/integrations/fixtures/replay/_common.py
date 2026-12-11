"""Shared helpers for the replay setups: read the fixture JSONL files."""

import json
import os
from pathlib import Path

FIXTURES = Path(os.environ["JUDGEKIT_FIXTURES"])


def read(name: str, field: str) -> dict[str, float]:
    lines = (FIXTURES / name).read_text().splitlines()
    return {r["item"]: float(r[field]) for r in map(json.loads, filter(None, lines))}


SCORES = read("judge_scores.jsonl", "score")
LABELS = read("human_labels.jsonl", "label")
