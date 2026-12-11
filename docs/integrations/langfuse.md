# Langfuse

## What Langfuse produces

Langfuse stores every evaluation as a **score** attached to a trace, an observation, a session or a dataset run. A score has a `name`, a `value`, a `dataType` (`NUMERIC`, `BOOLEAN`, `CATEGORICAL`, ...) and a `source`:

- `EVAL`: written by a Langfuse LLM-as-a-judge evaluator. This is the judge.
- `ANNOTATION`: written by a person in the Langfuse UI or an annotation queue. These are your human labels.
- `API`: written by your own code (`langfuse.create_score(...)`), for example an external judge.

So Langfuse already holds both sides of the calibration. Pull them with the v3 scores endpoint, `langfuse.api.scores.get_many(...)` in Python SDK v5, and join on the trace id.

The range of a NUMERIC score is whatever the evaluator prompt asks for. Check it, and rescale to [0, 1] if it is not already. BOOLEAN maps to 0/1. CATEGORICAL values are strings: map them to numbers yourself.

## Get the scores out

Tested with the Langfuse Python SDK 5.3.0 and judgekit 1.0.0, against a local stub of `GET /api/public/v3/scores` that serves the fixture (not against a Langfuse project).

```python
import json

from langfuse import Langfuse

langfuse = Langfuse()  # reads LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL


def fetch_scores(name: str, source: str) -> dict[str, float]:
    """Trace id -> score value, following the cursor through every page."""
    out: dict[str, float] = {}
    cursor = None
    while True:
        page = langfuse.api.scores.get_many(
            name=name, source=source, fields="subject", limit=100, cursor=cursor
        )
        for s in page.data:
            if s.subject is not None and s.subject.kind == "trace":
                out[s.subject.id] = float(s.value)  # NUMERIC as-is, BOOLEAN -> 0.0 / 1.0
        cursor = page.meta.cursor
        if not cursor:
            return out


judge = fetch_scores("correctness", source="EVAL")
human = fetch_scores("human_correct", source="ANNOTATION")

with open("judge_scores.jsonl", "w") as fh:
    for trace_id, value in judge.items():
        fh.write(json.dumps({"item": trace_id, "score": value}) + "\n")
with open("human_labels.jsonl", "w") as fh:
    for trace_id, value in human.items():
        fh.write(json.dumps({"item": trace_id, "label": value}) + "\n")
```

Narrow the pull with `from_timestamp=`, `environment=` or `data_type=` as needed. If the judge scores observations rather than whole traces, key on `s.subject.id` for `kind == "observation"` instead. Self-hosted Langfuse needs v3.180.0 or newer for the v3 scores endpoint.

## Fit and save

Only traces that have both a judge score and a human label are used; `judgekit calibrate` drops the rest with a warning.

Tested with the Langfuse Python SDK 5.3.0 and judgekit 1.0.0, on the exported files.

```bash
judgekit calibrate --traces judge_scores.jsonl --gold human_labels.jsonl --out judge_state
```

## Gate in CI

In CI, fetch the judge scores for the new release window (for example `from_timestamp=` the deploy time, or `environment="staging"`), write them to `ci_scores.jsonl`, and run the [shared gate](README.md#the-shared-part):

Tested with judgekit 1.0.0, on the fixtures.

```bash
python gate.py judge_state ci_scores.jsonl
```

Not run: GitHub Actions steps; needs a Langfuse project and keys. `export_langfuse.py` is the fetch block above, writing only the EVAL scores to `ci_scores.jsonl`.

```yaml
      - run: python export_langfuse.py
        env:
          LANGFUSE_PUBLIC_KEY: ${{ secrets.LANGFUSE_PUBLIC_KEY }}
          LANGFUSE_SECRET_KEY: ${{ secrets.LANGFUSE_SECRET_KEY }}
          LANGFUSE_BASE_URL: https://cloud.langfuse.com
      - run: python gate.py judge_state ci_scores.jsonl
```

If you run the gate from Python (`result = harness.evaluate(trace_ids)`, as in `gate.py`), you can also write each trace's calibrated score back as an `API` score, for example `langfuse.create_score(trace_id=trace_id, name="correctness_calibrated", value=float(p))` over `zip(trace_ids, result.calibrated_scores)`, so dashboards show the calibrated number next to the raw one.
