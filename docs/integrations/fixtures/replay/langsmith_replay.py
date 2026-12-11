"""Replay the fixture through a real LangSmith evaluate() run, offline.

`upload_runs=False` keeps everything local and LANGSMITH_ENDPOINT points at
a closed port, so nothing can reach LangSmith. The evaluator with key
"correctness" returns the fixture score instead of calling an LLM. Human
labels sit in each example's reference outputs. Defines `results`.
"""

import datetime
import os
import uuid
import warnings

os.environ.update(
    LANGSMITH_TRACING="false", LANGSMITH_API_KEY="not-used", LANGSMITH_ENDPOINT="http://127.0.0.1:9"
)

from _common import LABELS, SCORES
from langsmith import Client
from langsmith.evaluation import evaluate
from langsmith.schemas import Example

dataset_id = uuid.uuid4()
now = datetime.datetime.now(datetime.timezone.utc)
examples = [
    Example(
        id=uuid.uuid5(dataset_id, item),
        dataset_id=dataset_id,
        created_at=now,
        inputs={"id": item, "question": "q"},
        outputs={"answer": "a", "human_label": LABELS[item]},
    )
    for item in SCORES
]


def replay(inputs: dict, outputs: dict) -> dict:
    return {"key": "correctness", "score": SCORES[inputs["id"]]}


with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    results = evaluate(
        lambda inputs: {"answer": "a"},
        data=examples,
        evaluators=[replay],
        upload_runs=False,
        client=Client(auto_batch_tracing=False),
    )
