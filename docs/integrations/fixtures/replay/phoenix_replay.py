"""Replay the fixture through real Phoenix evals, plus a stub Phoenix server.

- `spans_df`: a DataFrame indexed by span id (the fixture items), shaped like
  the input/output columns you would build from `get_spans_dataframe`.
- `correctness`: a Phoenix evaluator named "correctness" that returns the
  fixture score instead of calling an LLM.
- A local stub answers GET /v1/projects/default/span_annotations with HUMAN
  annotations (the fixture labels) and LLM annotations (which the snippet
  must filter out). PHOENIX_BASE_URL points the real client at it.
"""

import os

import pandas as pd
from _common import LABELS, SCORES
from _stub_server import serve
from phoenix.evals import create_evaluator

spans_df = pd.DataFrame(
    {"input": list(SCORES), "output": ["answer"] * len(SCORES)},
    index=pd.Index(list(SCORES), name="context.span_id"),
)


@create_evaluator(name="correctness", kind="llm")
def correctness(input: str, output: str) -> float:
    return SCORES[input]


ANNOTATIONS = [
    {
        "id": f"a{i}",
        "span_id": k,
        "name": "correctness",
        "annotator_kind": kind,
        "result": {"label": "correct" if v else "incorrect", "score": v},
        "metadata": {},
        "identifier": "",
        "source": "APP",
        "user_id": None,
        "created_at": "2026-12-01T00:00:00Z",
        "updated_at": "2026-12-01T00:00:00Z",
    }
    for kind, values in (("HUMAN", LABELS), ("LLM", SCORES))
    for i, (k, v) in enumerate(values.items())
]


def handle(path: str, q: dict[str, list[str]]) -> dict:
    assert path == "/v1/projects/default/span_annotations", path
    wanted = set(q["span_ids"])
    return {"data": [a for a in ANNOTATIONS if a["span_id"] in wanted], "next_cursor": None}


os.environ["PHOENIX_BASE_URL"] = serve(handle)
