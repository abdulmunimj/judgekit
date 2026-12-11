# Braintrust

## What Braintrust produces

`braintrust.Eval(name, data=..., task=..., scores=[...])` runs each scorer on each row. Braintrust requires scores in [0, 1], so no mapping is needed. Locally, the returned `EvalResultWithSummary` has `.results`, one `EvalResult` per row with `input`, `output`, `expected`, `metadata` and `scores`, a dict from scorer name to float. In the Braintrust UI the same numbers are the experiment's score columns.

- autoevals LLM scorers pick a choice and map it through `choice_scores`. `Factuality()` maps its five choices to 0, 0.4, 0.6 and 1, so it gives four distinct values. An `LLMClassifier` with more graded `choice_scores` gives the calibrator more to work with.
- Human review scores, configured in the project and filled in by reviewers, are stored as 0 to 1 and by default land in the row's `scores` next to the automated ones (a categorical review can write to `expected` instead). Labels can also live in your dataset (`expected` or `metadata`).

Put a stable id in each row's `metadata` and use it as the judgekit item.

## Get the scores out

Your eval, with the human label kept in metadata:

Not run: needs a Braintrust API key and an OpenAI API key.

```python
from autoevals import Factuality
from braintrust import Eval

rows = [
    {"input": r["q"], "expected": r["ref"], "metadata": {"id": r["id"], "human_label": r["label"]}}
    for r in my_rows
]
result = Eval("support-bot", data=lambda: rows, task=my_app, scores=[Factuality()])
```

Write both files from the returned results:

Tested with the Braintrust SDK 0.57.0, autoevals 0.6.1 and judgekit 1.0.0, on a local `Eval(..., no_send_logs=True)` run whose scorer returns the fixture scores as an autoevals `Score` named `Factuality`.

```python
import json

with open("judge_scores.jsonl", "w") as scores, open("human_labels.jsonl", "w") as labels:
    for r in result.results:
        item = r.metadata["id"]
        if r.scores.get("Factuality") is not None:  # None: scorer errored
            scores.write(json.dumps({"item": item, "score": r.scores["Factuality"]}) + "\n")
        if "human_label" in r.metadata:
            labels.write(json.dumps({"item": item, "label": r.metadata["human_label"]}) + "\n")
```

To read an experiment that already ran (for example after reviewers filled in a human review score called `human_correct`), open it read-only and fetch its rows:

Not run: needs a Braintrust API key and an existing experiment.

```python
import braintrust

exp = braintrust.init(project="support-bot", experiment="my-experiment", open=True)
for row in exp.fetch():
    item, s = row["metadata"]["id"], row["scores"] or {}
    print(item, s.get("Factuality"), s.get("human_correct"))
```

## Fit and save

Tested with the Braintrust SDK 0.57.0 and judgekit 1.0.0, on the exported files.

```bash
judgekit calibrate --traces judge_scores.jsonl --gold human_labels.jsonl --out judge_state
```

## Gate in CI

Run the eval on the new build, write `ci_scores.jsonl` with the same loop, then run the [shared gate](README.md#the-shared-part):

Tested with judgekit 1.0.0, on the fixtures.

```bash
python gate.py judge_state ci_scores.jsonl
```

Not run: GitHub Actions steps; needs Braintrust and OpenAI keys. `eval_support_bot.py` is your `Eval()` call plus the export loop, writing `ci_scores.jsonl`.

```yaml
      - run: python eval_support_bot.py
        env:
          BRAINTRUST_API_KEY: ${{ secrets.BRAINTRUST_API_KEY }}
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
      - run: python gate.py judge_state ci_scores.jsonl
```
