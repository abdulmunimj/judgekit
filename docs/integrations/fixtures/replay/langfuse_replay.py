"""Serve the fixture as Langfuse v3 scores from a local stub, then point the
real Langfuse SDK at it. No Langfuse account involved.

LLM-as-a-judge scores: name "correctness", source EVAL, NUMERIC.
Human labels: name "human_correct", source ANNOTATION, BOOLEAN.
Both are attached to a trace whose id is the fixture item. Pages hold 25
scores so the SDK's cursor pagination is exercised.
"""

import os

from _common import LABELS, SCORES
from _stub_server import serve

NOW = "2026-12-01T00:00:00Z"


def score(i: int, item: str, name: str, source: str, dtype: str, value: object) -> dict:
    return {
        "id": f"s-{name}-{i}",
        "projectId": "p",
        "name": name,
        "source": source,
        "dataType": dtype,
        "value": value,
        "timestamp": NOW,
        "environment": "default",
        "createdAt": NOW,
        "updatedAt": NOW,
        "subject": {"kind": "trace", "id": item},
    }


ALL = [score(i, k, "correctness", "EVAL", "NUMERIC", v) for i, (k, v) in enumerate(SCORES.items())]
ALL += [
    score(i, k, "human_correct", "ANNOTATION", "BOOLEAN", v == 1.0)
    for i, (k, v) in enumerate(LABELS.items())
]


def handle(path: str, q: dict[str, list[str]]) -> dict:
    assert path == "/api/public/v3/scores", path
    rows = [s for s in ALL if s["name"] == q["name"][0] and s["source"] == q["source"][0].upper()]
    start = int(q.get("cursor", ["0"])[0])
    limit = min(int(q.get("limit", ["50"])[0]), 25)
    meta = {"limit": limit}
    if start + limit < len(rows):
        meta["cursor"] = str(start + limit)
    return {"data": rows[start : start + limit], "meta": meta}


os.environ.update(
    LANGFUSE_BASE_URL=serve(handle),
    LANGFUSE_PUBLIC_KEY="pk-lf-local",
    LANGFUSE_SECRET_KEY="sk-lf-local",
    LANGFUSE_TRACING_ENABLED="false",
)
