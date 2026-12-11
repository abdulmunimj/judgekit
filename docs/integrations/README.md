# Integrations

judgekit does not run your judges. Your eval or observability tool already does that. judgekit takes the scores that tool produced, fits them to a small set of human labels, and refuses to report numbers once the judge's score distribution has moved away from what it was calibrated on.

Every guide follows the same four steps:

1. Find the judge score in the tool's result object and map it to [0, 1].
2. Export it as JSONL, one `{"item": "<stable id>", "score": 0.73}` per line (or wrap the tool in a judgekit `Judge`).
3. Fit on human labels (`{"item": "<same id>", "label": 1.0}`) with `judgekit calibrate` or `JudgeHarness`, and save the state.
4. In CI, load the state and call `evaluate()`. `CalibrationStaleError` fails the job.

| Tool | Where the judge score lives | Guide |
|---|---|---|
| DeepEval | `TestResult.metrics_data[i].score` | [deepeval.md](deepeval.md) |
| Ragas | `MetricResult.value` (or a column of `to_pandas()`) | [ragas.md](ragas.md) |
| promptfoo | `results.results[].namedScores` / `gradingResult.componentResults[].score` | [promptfoo.md](promptfoo.md) |
| Inspect AI | `EvalSample.scores[scorer].value` in the `.eval` log | [inspect.md](inspect.md) |
| Langfuse | score objects (`source="EVAL"`), human labels are `source="ANNOTATION"` | [langfuse.md](langfuse.md) |
| Arize Phoenix | `<name>_score` column of `evaluate_dataframe`, span annotations | [phoenix.md](phoenix.md) |
| MLflow | `<scorer>/value` column, trace assessments | [mlflow.md](mlflow.md) |
| LangSmith | evaluator results / feedback `score` | [langsmith.md](langsmith.md) |
| Braintrust | `EvalResult.scores[name]` | [braintrust.md](braintrust.md) |

## The shared part

The tool-specific pages only differ in step 1 and 2. Steps 3 and 4 are the same everywhere, so they are spelled out once here. The files used below are in [`fixtures/`](fixtures/): 60 judge scores with human labels, a new batch from the same judge, and the same batch after a judge-model update pushed every score up by 0.3.

Fit and save the calibration (step 3):

Tested with judgekit 1.0.0 on the fixtures.

```bash
judgekit calibrate --traces judge_scores.jsonl --gold human_labels.jsonl --out judge_state
```

`judge_state/` holds `state.json`, the fitted calibrator and the reference score distribution. Commit it, or store it as a CI artifact. It is saved with `strict=True`.

Gate a new batch in CI (step 4). There is no `judgekit evaluate` command yet, so copy [`gate.py`](gate.py) (about 50 lines) into your repo:

Tested with judgekit 1.0.0 on the fixtures.

```bash
python gate.py judge_state ci_scores.jsonl
# judgekit gate ok: n=60 calibrated mean=0.580 CI95=[0.534, 0.623] raw mean=0.750 drift=stable (PSI=0.005)

python gate.py judge_state ci_scores_drifted.jsonl || echo "exit $?: gate refused the drifted batch"
# judgekit gate FAILED: Judge calibration is stale: PSI=6.3508 (fail threshold=0.25). ...
```

The raw judge said 75% pass. Calibrated against humans it is 58%, with a CI. After the judge update the gate exits 1 instead of printing a number.

The same gate as a pytest test, if your CI already runs pytest:

Tested with judgekit 1.0.0 and pytest 9 on the fixtures.

```python
# file: test_judge_gate.py
import json
from pathlib import Path

from judgekit import JudgeHarness, JudgeOutput


def test_judge_calibration_still_holds() -> None:
    rows = [json.loads(x) for x in Path("ci_scores.jsonl").read_text().splitlines() if x]
    scores = {r["item"]: float(r["score"]) for r in rows}
    harness = JudgeHarness.load("judge_state", judge=lambda item: JudgeOutput(score=scores[item]))
    result = harness.evaluate(list(scores))  # raises CalibrationStaleError on drift
    assert result.confidence_interval.lower > 0.5  # your release bar, on calibrated scores
```

Tested with judgekit 1.0.0 and pytest 9 on the fixtures.

```bash
python -m pytest -q test_judge_gate.py
```

And as a GitHub Actions job. Each tool page shows the export step that produces `ci_scores.jsonl`.

Not run: GitHub Actions workflow. The two commands in it are the ones tested above.

```yaml
jobs:
  judge-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: pip install judgekit-llm
      # ... run your eval tool and export ci_scores.jsonl (see the tool's page)
      - name: Refuse to publish if the judge calibration is stale
        run: python gate.py judge_state ci_scores.jsonl
```

## Things that apply to every tool

- **Scores must be in [0, 1].** `JudgeHarness` and the CLI reject anything else with a `ValueError` (the CLI exits with a message), because the drift histogram only covers [0, 1]. Map other scales first, for example a 1 to 5 rubric score becomes `(score - 1) / 4`.
- **Pass/fail judges are a weak input.** A judge that only emits 0 or 1 gives the calibrator two points to work with. Prefer the tool's continuous score (G-Eval's score, a 0 to 1 rubric, label probabilities) and keep the pass threshold for later.
- **Use a stable item id.** Test-case name, sample id, trace id, dataset example id: anything that is the same in the judge export and in the human labels. `judgekit calibrate` drops items that appear in only one file and prints a warning.
- **Label enough items.** The drift check compares 10-bin score histograms. With fewer than about 100 items on each side, two samples from the same judge can differ by PSI 0.25 by chance and trip strict mode. The fixtures here are built to share one histogram so they stay small; for real gates, label 150 to 300 items and score batches of similar size.
- **Re-fit when you change the judge on purpose.** A new judge model, prompt or rubric is a new judge. Re-label (or re-score your labeled set) and run `judgekit calibrate` again.

## How the snippets were tested

Every code block in these pages is marked either "Tested with ..." or "Not run: ...". Tested blocks were executed by [`fixtures/check_snippets.py`](fixtures/check_snippets.py), offline, with no API keys: the tool runs for real, but its LLM judge is replaced by a small scorer that replays the fixture scores (the `fixtures/replay/*_replay.py` files). Calls to hosted services (Langfuse, Phoenix server) were run against a local stub of the HTTP endpoint, as each page says. The checker then confirms that the exported (score, label) pairs equal the fixture pairs.

| Tool | Version tested |
|---|---|
| judgekit | 1.0.0 |
| DeepEval | 4.3.7 |
| Ragas | 0.4.4 |
| promptfoo | 0.127.0 |
| Inspect AI | 0.3.297 |
| Langfuse Python SDK | 5.3.0 |
| arize-phoenix-evals / arize-phoenix-client | 4.0.0 / 4.0.0 |
| MLflow | 3.18.1 |
| LangSmith SDK | 0.16.12 |
| Braintrust SDK / autoevals | 0.57.0 / 0.6.1 |

To re-run one page: `python docs/integrations/fixtures/check_snippets.py docs/integrations/<tool>.md --setup docs/integrations/fixtures/replay/<tool>_replay.py --exported judge_scores.jsonl`, with the Python of a venv that has the tool and judgekit installed.
