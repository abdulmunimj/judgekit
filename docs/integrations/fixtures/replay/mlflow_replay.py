"""Replay the fixture through a real, local mlflow.genai.evaluate() run.

Tracking goes to a SQLite file in the working directory. The scorer named
"correctness" returns the fixture score instead of calling a judge model.
Then a HUMAN "human_correct" feedback is logged on every trace, as a
reviewer would in the MLflow UI. Defines `result`.
"""

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
# With the default 10 workers, MLflow 3.18.1 + SQLite dropped about half the
# traces (SQLAlchemy pool timeouts, logged only as warnings).
os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "2")

import mlflow
from _common import LABELS, SCORES
from mlflow.entities import AssessmentSource
from mlflow.genai.scorers import scorer

mlflow.set_tracking_uri("sqlite:///mlflow.db")


@scorer(name="correctness")
def replay(inputs: dict) -> float:
    return SCORES[inputs["id"]]


data = [{"inputs": {"id": item}, "outputs": "answer"} for item in SCORES]
result = mlflow.genai.evaluate(data=data, scorers=[replay])
for trace_id, request in zip(
    result.result_df["trace_id"], result.result_df["request"], strict=True
):
    mlflow.log_feedback(
        trace_id=trace_id,
        name="human_correct",
        value=bool(LABELS[request["id"]]),
        source=AssessmentSource(source_type="HUMAN", source_id="reviewer@example.com"),
    )
