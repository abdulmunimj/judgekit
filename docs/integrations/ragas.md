# Ragas

## What Ragas produces

In Ragas 0.4 the metrics live in `ragas.metrics.collections` (`Faithfulness`, `AnswerAccuracy`, `FactualCorrectness`, `ContextPrecision`, ...). Calling `metric.score(...)` (or `await metric.ascore(...)`) returns a `MetricResult`; the number is `MetricResult.value`.

- The built-in RAG metrics return a float in [0, 1]. No mapping needed.
- A custom `@discrete_metric` returns a label string (map it to a number yourself). A `@numeric_metric` returns a value in its `allowed_values` range; rescale to [0, 1] if that range is not (0, 1).
- The older `ragas.evaluate(dataset, metrics=[...])` still runs in 0.4 but is deprecated. If you use it, `result.to_pandas()` has one column per metric name (for example `faithfulness`), one row per sample.

Ragas has no item id of its own. Keep one in your rows (`id` below) and use it as the judgekit item.

## Wrap the metric as a judgekit Judge

The Ragas metric already is a per-item scorer, so the simplest integration is a `Judge` that calls it.

Not run: needs an OpenAI API key (Faithfulness calls an LLM).

```python
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness

metric = Faithfulness(llm=llm_factory("gpt-4o-mini", client=AsyncOpenAI()))
rag_rows = load_my_rag_samples()  # [{"id", "user_input", "response", "retrieved_contexts"}, ...]
```

Tested with Ragas 0.4.4 and judgekit 1.0.0, with a Ragas `@numeric_metric` that replays the fixture scores in place of `Faithfulness`.

```python
import json

from judgekit import CalibrationSet, JudgeHarness, JudgeOutput, LabeledExample

samples = {row["id"]: row for row in rag_rows}


def ragas_judge(item: str) -> JudgeOutput:
    s = samples[item]
    result = metric.score(
        user_input=s["user_input"],
        response=s["response"],
        retrieved_contexts=s["retrieved_contexts"],
    )
    return JudgeOutput(score=float(result.value), raw=result.reason)


labels = [json.loads(line) for line in open("human_labels.jsonl") if line.strip()]
calset = CalibrationSet([LabeledExample(item=r["item"], label=r["label"]) for r in labels])
harness = JudgeHarness(ragas_judge, calset).fit()
harness.save("judge_state")
```

Keep a copy of the raw scores too; it lets you re-fit with `judgekit calibrate` without paying for the LLM calls again:

Tested with Ragas 0.4.4 and judgekit 1.0.0, same replay metric.

```python
with open("judge_scores.jsonl", "w") as fh:
    for ex in calset.examples:
        fh.write(json.dumps({"item": ex.item, "score": ragas_judge(ex.item).score}) + "\n")
```

## Gate in CI

With the live judge attached, `evaluate()` scores the new samples itself and raises `CalibrationStaleError` on drift:

Tested with Ragas 0.4.4 and judgekit 1.0.0, same replay metric, on the 60 `new-*` fixture items.

```python
from judgekit import CalibrationStaleError

new_ids = [row["id"] for row in rag_rows if row["id"].startswith("new-")]
try:
    result = JudgeHarness.load("judge_state", judge=ragas_judge).evaluate(new_ids)
except CalibrationStaleError as err:
    raise SystemExit(f"faithfulness judge drifted, not publishing: {err}")
lo, hi = result.confidence_interval
print(f"calibrated faithfulness {result.point_estimate:.3f} (95% CI {lo:.3f} to {hi:.3f})")
```

If your CI step only has the exported `ci_scores.jsonl`, use the [shared gate](README.md#the-shared-part) instead: `python gate.py judge_state ci_scores.jsonl`.

Not run: GitHub Actions step. `ragas_gate.py` is the block above saved as a script.

```yaml
      - run: python ragas_gate.py
        env: { OPENAI_API_KEY: "${{ secrets.OPENAI_API_KEY }}" }
```
