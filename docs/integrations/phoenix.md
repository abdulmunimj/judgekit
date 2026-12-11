# Arize Phoenix

## What Phoenix produces

Phoenix evals (`arize-phoenix-evals`, 4.0.0 tested) return `Score` objects with `name`, `score`, `label` and `explanation`. When you run `evaluate_dataframe(dataframe=..., evaluators=[...])`, each evaluator adds a column `<name>_score` holding that score as a dict, one row per span.

- A `ClassificationEvaluator` picks a label from `choices`. If `choices` is a dict such as `{"correct": 1.0, "incorrect": 0.0}`, `score` is the number for the chosen label. Binary choices give judgekit only two values; a 3 to 5 point scale (still in [0, 1]) calibrates better.
- Human labels live in Phoenix as **span annotations** with `annotator_kind="HUMAN"` (the UI or `log_span_annotations`). LLM evals you logged back show up as `annotator_kind="LLM"`.

Use the span id (the DataFrame index from `get_spans_dataframe`, `context.span_id`) as the judgekit item.

## Get the scores out

Your evaluator:

Not run: needs an OpenAI API key.

```python
from phoenix.client import Client
from phoenix.evals import LLM, ClassificationEvaluator

correctness = ClassificationEvaluator(
    name="correctness",
    llm=LLM(provider="openai", model="gpt-4.1-mini"),
    prompt_template="Question: {input}\nAnswer: {output}\nIs the answer correct?",
    choices={"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0},
)
spans_df = Client().spans.get_spans_dataframe(project_identifier="default")
spans_df = spans_df.rename(
    columns={"attributes.input.value": "input", "attributes.output.value": "output"}
)
```

Score the spans and fetch the human annotations:

Tested with arize-phoenix-evals 4.0.0, arize-phoenix-client 4.0.0 and judgekit 1.0.0. `evaluate_dataframe` ran for real with an evaluator that replays the fixture scores; the annotations call went to a local stub of `GET /v1/projects/default/span_annotations`, not a Phoenix server.

```python
import json

from phoenix.client import Client
from phoenix.evals import evaluate_dataframe

results = evaluate_dataframe(dataframe=spans_df, evaluators=[correctness], hide_tqdm_bar=True)
with open("judge_scores.jsonl", "w") as fh:
    for span_id, s in results["correctness_score"].items():
        if isinstance(s, dict) and s.get("score") is not None:  # None: evaluator failed
            fh.write(json.dumps({"item": span_id, "score": float(s["score"])}) + "\n")

px = Client()  # PHOENIX_BASE_URL (default http://localhost:6006), PHOENIX_API_KEY if auth is on
ann = px.spans.get_span_annotations_dataframe(
    span_ids=list(spans_df.index),
    project_identifier="default",
    include_annotation_names=["correctness"],
)
human = ann[ann["annotator_kind"] == "HUMAN"]
with open("human_labels.jsonl", "w") as fh:
    for span_id, label in human["result.score"].items():
        fh.write(json.dumps({"item": span_id, "label": float(label)}) + "\n")
```

If your humans only set a label, map `human["result.label"]` to 0/1 instead of reading `result.score`.

## Fit and save

Tested with arize-phoenix-evals 4.0.0 and judgekit 1.0.0, on the exported files.

```bash
judgekit calibrate --traces judge_scores.jsonl --gold human_labels.jsonl --out judge_state
```

## Gate in CI

Score the new build's spans the same way, write `ci_scores.jsonl`, and run the [shared gate](README.md#the-shared-part):

Tested with judgekit 1.0.0, on the fixtures.

```bash
python gate.py judge_state ci_scores.jsonl
```

Not run: GitHub Actions steps; needs a Phoenix server and an OpenAI key. `export_phoenix.py` is the scoring part of the block above, writing `ci_scores.jsonl`.

```yaml
      - run: python export_phoenix.py
        env:
          PHOENIX_BASE_URL: ${{ vars.PHOENIX_BASE_URL }}
          PHOENIX_API_KEY: ${{ secrets.PHOENIX_API_KEY }}
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
      - run: python gate.py judge_state ci_scores.jsonl
```
