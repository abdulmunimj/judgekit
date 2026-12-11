# Inspect AI (UK AISI)

## What Inspect produces

Every `inspect eval` run writes a log (`logs/*.eval`). Each `EvalSample` in it has `id`, `epoch`, `metadata` and `scores`, a dict from scorer name to `Score`. The judge number is `Score.value`:

- `model_graded_qa()` and `model_graded_fact()` return `"C"` (correct) or `"I"` (incorrect), plus `"P"` with `partial_credit=True`. `inspect_ai.scorer.value_to_float()` maps them to 1.0, 0.0 and 0.5.
- A custom scorer can return any float. If it is not in [0, 1], rescale it.

Two or three distinct values give the calibrator very little to work with. If you can, have the grader return a graded score (for example 0 to 10, divided by 10) from a custom scorer.

Use `Sample.id` as the judgekit item. With `epochs > 1` you get one sample per epoch: average them per id, or include the epoch in the item id.

## Get the scores out

Your eval, with human labels kept in sample metadata:

Not run: needs a model API key for the solver and the grader.

```python
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import model_graded_qa
from inspect_ai.solver import generate


@task
def qa():
    dataset = [
        Sample(id=r["id"], input=r["q"], target=r["ref"], metadata={"human_label": r["label"]})
        for r in my_rows
    ]
    return Task(dataset=dataset, solver=generate(), scorer=model_graded_qa(partial_credit=True))
```

Not run: needs a model API key.

```bash
inspect eval qa.py --model openai/gpt-4.1-mini --log-dir logs
```

Read the log and write both files:

Tested with Inspect AI 0.3.297 and judgekit 1.0.0, on a real log from `mockllm/model` with a scorer named `model_graded_qa` that replays the fixture scores.

```python
import json

from inspect_ai.log import read_eval_log
from inspect_ai.scorer import value_to_float

to_float = value_to_float()  # "C" -> 1.0, "P" -> 0.5, "I" -> 0.0, floats pass through
log = read_eval_log(log_path)  # or list_eval_logs("logs")[0] for the newest log

with open("judge_scores.jsonl", "w") as scores, open("human_labels.jsonl", "w") as labels:
    for sample in log.samples or []:
        score = sample.scores.get("model_graded_qa") if sample.scores else None
        if score is None:  # sample errored before scoring
            continue
        item = str(sample.id)
        scores.write(json.dumps({"item": item, "score": to_float(score.value)}) + "\n")
        if "human_label" in (sample.metadata or {}):
            labels.write(json.dumps({"item": item, "label": sample.metadata["human_label"]}) + "\n")
```

## Fit and save

Tested with Inspect AI 0.3.297 and judgekit 1.0.0, on the exported files.

```bash
judgekit calibrate --traces judge_scores.jsonl --gold human_labels.jsonl --out judge_state
```

## Gate in CI

Run the eval on the new build, export `ci_scores.jsonl` the same way (no labels needed), then the [shared gate](README.md#the-shared-part):

Tested with Inspect AI 0.3.297 and judgekit 1.0.0, on the fixtures.

```bash
python gate.py judge_state ci_scores.jsonl
```

Not run: GitHub Actions steps. `export_inspect.py` is the export block above saved as a script.

```yaml
      - run: inspect eval qa.py --model openai/gpt-4.1-mini --log-dir logs
        env: { OPENAI_API_KEY: "${{ secrets.OPENAI_API_KEY }}" }
      - run: python export_inspect.py   # writes ci_scores.jsonl from the newest log
      - run: python gate.py judge_state ci_scores.jsonl
```
