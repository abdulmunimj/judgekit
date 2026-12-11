"""Replay the fixture scores through a real Ragas metric object, offline.

`metric` is a Ragas @numeric_metric named "faithfulness" with the same call
signature as ragas.metrics.collections.Faithfulness, returning the fixture
score instead of calling an LLM. Defines `metric` and `rag_rows`.
"""

import os

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

from _common import SCORES, read
from ragas.metrics import numeric_metric

REPLAY = {**SCORES, **read("ci_scores.jsonl", "score")}
rag_rows = [
    {"id": item, "user_input": item, "response": "answer", "retrieved_contexts": ["context"]}
    for item in REPLAY
]


@numeric_metric(name="faithfulness", allowed_values=(0.0, 1.0))
def metric(user_input: str, response: str, retrieved_contexts: list[str]) -> float:
    return REPLAY[user_input]
