# MLflow (`mlflow.genai`)

## What MLflow produces

`mlflow.genai.evaluate(data=..., predict_fn=..., scorers=[...])` runs each scorer on each row and stores the result as a `Feedback` **assessment** on that row's trace. The returned `EvaluationResult` has `run_id`, aggregate `metrics` (for example `correctness/mean`) and `result_df`, with one `<scorer>/value` column per scorer and a `trace_id` column.

- Built-in judges such as `Correctness()`, `Guidelines()` and `RelevanceToQuery()` return `"yes"` / `"no"`. That is a binary judge: judgekit gets two values to calibrate.
- A `make_judge(..., feedback_value_type=float)` judge, or a `@scorer` that returns a float, gives a continuous score. Ask for [0, 1], or rescale.
- Human reviews (MLflow UI, labeling sessions, or `mlflow.log_feedback(..., source=AssessmentSource(source_type="HUMAN"))`) are `Feedback` assessments on the same traces, with `source.source_type == "HUMAN"`.

So the judge score and the human label both hang off the trace. Use the `trace_id` as the judgekit item.

## Get the scores out

Your evaluation:

Not run: needs an OpenAI API key for the judge.

```python
import mlflow
from mlflow.genai.judges import make_judge

correctness = make_judge(
    name="correctness",
    instructions="Rate how factually correct {{ outputs }} is, given {{ expectations }}, from 0.0 to 1.0.",
    feedback_value_type=float,
    model="openai:/gpt-4.1-mini",
)
result = mlflow.genai.evaluate(data=eval_rows, predict_fn=my_app, scorers=[correctness])
```

After reviewers have labeled the traces, read both kinds of assessment:

Tested with MLflow 3.18.1 and judgekit 1.0.0, on a local `mlflow.genai.evaluate()` run (SQLite tracking store) whose `correctness` scorer replays the fixture scores, plus HUMAN feedback logged with `mlflow.log_feedback`.

```python
import json

import mlflow
from mlflow.entities import Feedback


def as_float(value) -> float:
    if isinstance(value, str):  # built-in judges answer "yes" / "no"
        return {"yes": 1.0, "no": 0.0}[value.lower()]
    return float(value)  # floats, and bools from human thumbs up / down


traces = mlflow.search_traces(run_id=result.run_id, return_type="list")
with open("judge_scores.jsonl", "w") as scores, open("human_labels.jsonl", "w") as labels:
    for trace in traces:
        for a in trace.info.assessments:
            if not isinstance(a, Feedback) or a.feedback.value is None:  # skip expectations, errors
                continue
            row = {"item": trace.info.trace_id}
            if a.name == "correctness" and a.source.source_type != "HUMAN":
                scores.write(json.dumps({**row, "score": as_float(a.feedback.value)}) + "\n")
            elif a.name == "human_correct" and a.source.source_type == "HUMAN":
                labels.write(json.dumps({**row, "label": as_float(a.feedback.value)}) + "\n")
```

Check that `len(traces)` equals `len(result.result_df)`. With a local SQLite tracking store (`sqlite:///mlflow.db`) and the default 10 evaluation workers, MLflow 3.18.1 dropped about half of our 60 traces, reporting it only as `Failed to send trace` warnings. Setting `MLFLOW_GENAI_EVAL_MAX_WORKERS=2` fixed it; a tracking server backed by a real database is the usual setup for shared use (not tested here).

If you only need the judge scores of one run, `result.result_df[["trace_id", "correctness/value"]]` has them without a second query.

## Fit and save

Tested with MLflow 3.18.1 and judgekit 1.0.0, on the exported files.

```bash
judgekit calibrate --traces judge_scores.jsonl --gold human_labels.jsonl --out judge_state
```

You can log the state directory with the run (`mlflow.log_artifacts("judge_state", "judgekit")`) so the calibration travels with the evaluation it came from.

## Gate in CI

Evaluate the new build, write `ci_scores.jsonl` from its `result_df`, and run the [shared gate](README.md#the-shared-part):

Tested with judgekit 1.0.0, on the fixtures.

```bash
python gate.py judge_state ci_scores.jsonl
```

Not run: GitHub Actions steps; needs a judge API key. `run_mlflow_eval.py` is your evaluate call plus a loop over `result.result_df` that writes `ci_scores.jsonl`.

```yaml
      - run: python run_mlflow_eval.py
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
          MLFLOW_TRACKING_URI: ${{ vars.MLFLOW_TRACKING_URI }}
      - run: python gate.py judge_state ci_scores.jsonl
```
