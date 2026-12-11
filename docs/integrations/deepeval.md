# DeepEval

## What DeepEval produces

Each DeepEval metric (`GEval`, `AnswerRelevancyMetric`, `FaithfulnessMetric`, your own `BaseMetric`) writes a float in [0, 1] to `metric.score`. After `deepeval.evaluate(...)`, the scores are in `EvaluationResult.test_results[i].metrics_data[j]`, a `MetricData` with `.name`, `.score`, `.threshold` and `.success`.

- `GEval` rescales its rubric (0 to 10 by default) to [0, 1], so no mapping is needed.
- `.success` is `score >= threshold`. judgekit wants `.score`, not `.success`.
- Do not use `strict_mode=True` on metrics you want to calibrate. It forces the score to 0 or 1.
- Give each `LLMTestCase` a `name`. That name becomes `TestResult.name` and is the item id judgekit joins on.

## Get the scores out

Your normal DeepEval run:

Not run: needs an OpenAI API key (GEval calls an LLM).

```python
from deepeval import evaluate
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams

correctness = GEval(
    name="Correctness",
    criteria="Is the actual output factually correct given the expected output?",
    evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
)
test_cases = [
    LLMTestCase(
        name=row["id"], input=row["q"], actual_output=row["answer"], expected_output=row["ref"]
    )
    for row in my_rows
]
result = evaluate(test_cases, [correctness])
```

Write one metric's scores to JSONL:

Tested with DeepEval 4.3.7 and judgekit 1.0.0, on an offline `evaluate()` run whose metric replays the fixture scores.

```python
import json


def export_deepeval(result, metric_name: str, path: str) -> None:
    with open(path, "w") as fh:
        for test in result.test_results:
            for m in test.metrics_data or []:
                if m.name == metric_name and m.score is not None:  # None = metric errored
                    fh.write(json.dumps({"item": test.name, "score": m.score}) + "\n")


export_deepeval(result, "Correctness [GEval]", "judge_scores.jsonl")
```

`GEval` reports its name with a ` [GEval]` suffix. Print `{m.name for t in result.test_results for m in t.metrics_data}` if unsure.

Human labels go in `human_labels.jsonl` as `{"item": "<test case name>", "label": 0.0 or 1.0}`. DeepEval has no field for a human verdict; if you keep labels in `LLMTestCase.metadata`, they come back on `TestResult.metadata`.

## Fit and save

Tested with DeepEval 4.3.7 and judgekit 1.0.0, on the fixtures.

```bash
judgekit calibrate --traces judge_scores.jsonl --gold human_labels.jsonl --out judge_state
```

To skip the JSONL step, wrap the metric as a judgekit `Judge` and use `JudgeHarness` directly:

Not run: needs an OpenAI API key.

```python
from judgekit import CalibrationSet, JudgeHarness, JudgeOutput, LabeledExample

cases = {tc.name: tc for tc in test_cases}


def deepeval_judge(item: str) -> JudgeOutput:
    return JudgeOutput(score=correctness.measure(cases[item]))


calset = CalibrationSet([LabeledExample(item=k, label=v) for k, v in my_labels.items()])
JudgeHarness(deepeval_judge, calset).fit().save("judge_state")
```

## Gate in CI

Run the eval on the new build, export with the same function to `ci_scores.jsonl`, then run the [shared gate](README.md#the-shared-part):

Tested with DeepEval 4.3.7 and judgekit 1.0.0, on the fixtures.

```bash
python gate.py judge_state ci_scores.jsonl
```

Not run: GitHub Actions step. `run_evals.py` is your script that calls `evaluate()` and `export_deepeval(..., "ci_scores.jsonl")`.

```yaml
      - run: python run_evals.py   # needs OPENAI_API_KEY
        env: { OPENAI_API_KEY: "${{ secrets.OPENAI_API_KEY }}" }
      - run: python gate.py judge_state ci_scores.jsonl
```
