# LangSmith

## What LangSmith produces

`langsmith.evaluate(target, data=..., evaluators=[...])` runs your app on each dataset example and calls each evaluator. An evaluator returns `{"key": "correctness", "score": 0.8}` (or a bool, or a categorical `value`). LangSmith stores it as **feedback** on the run. Locally, the returned `ExperimentResults` yields one row per example with `row["run"]`, `row["example"]` and `row["evaluation_results"]["results"]`, a list of `EvaluationResult(key=..., score=...)`.

- `openevals.create_llm_as_judge(..., continuous=True)` returns a float in [0, 1]. Without `continuous` it returns `True`/`False`, a binary judge with only two values to calibrate.
- Human labels can live in the dataset (reference outputs of each example) or come from an annotation queue as feedback on the experiment runs.

Use the dataset example id as the judgekit item: it is the same across experiments, so the same id joins judge scores and labels.

## Get the scores out

Your experiment, with a human label stored in each example's outputs:

Not run: needs a LangSmith API key and an OpenAI API key.

```python
from langsmith import evaluate
from openevals.llm import create_llm_as_judge
from openevals.prompts import CORRECTNESS_PROMPT

correctness = create_llm_as_judge(
    prompt=CORRECTNESS_PROMPT,
    model="openai:gpt-4.1-mini",
    feedback_key="correctness",
    continuous=True,
)
results = evaluate(my_app, data="support-qa-labeled", evaluators=[correctness])
```

Write the judge scores and the labels from the results:

Tested with the LangSmith SDK 0.16.12 and judgekit 1.0.0, on a local `evaluate(..., upload_runs=False)` run whose `correctness` evaluator replays the fixture scores, with no LangSmith server reachable.

```python
import json

with open("judge_scores.jsonl", "w") as scores, open("human_labels.jsonl", "w") as labels:
    for row in results:
        item = str(row["example"].id)
        for r in row["evaluation_results"]["results"]:
            if r.key == "correctness" and r.score is not None:
                scores.write(json.dumps({"item": item, "score": float(r.score)}) + "\n")
        if "human_label" in (row["example"].outputs or {}):
            labels.write(
                json.dumps({"item": item, "label": row["example"].outputs["human_label"]}) + "\n"
            )
```

To read an experiment that already ran on the server instead (for example one whose runs were labeled in an annotation queue), list its root runs and their feedback:

Not run: needs a LangSmith API key and an existing experiment.

```python
from langsmith import Client

client = Client()
runs = list(client.list_runs(project_name="support-qa-labeled-1a2b3c", is_root=True))
example_of = {r.id: str(r.reference_example_id) for r in runs}
for fb in client.list_feedback(run_ids=list(example_of), feedback_key=["correctness"]):
    print(example_of[fb.run_id], fb.score)  # judge score per example id
```

## Fit and save

Tested with the LangSmith SDK 0.16.12 and judgekit 1.0.0, on the exported files.

```bash
judgekit calibrate --traces judge_scores.jsonl --gold human_labels.jsonl --out judge_state
```

## Gate in CI

Run the experiment on the new build, write `ci_scores.jsonl` with the same loop, then run the [shared gate](README.md#the-shared-part):

Tested with judgekit 1.0.0, on the fixtures.

```bash
python gate.py judge_state ci_scores.jsonl
```

Not run: GitHub Actions steps; needs LangSmith and OpenAI keys. `run_langsmith_eval.py` is your `evaluate()` call plus the export loop, writing `ci_scores.jsonl`.

```yaml
      - run: python run_langsmith_eval.py
        env:
          LANGSMITH_API_KEY: ${{ secrets.LANGSMITH_API_KEY }}
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
      - run: python gate.py judge_state ci_scores.jsonl
```
