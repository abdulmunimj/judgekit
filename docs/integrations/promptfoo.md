# promptfoo

## What promptfoo produces

Model-graded assertions (`llm-rubric`, `g-eval`, `model-graded-closedqa`, ...) return a grading result with `pass`, `score` and `reason`. `llm-rubric` asks the grader for a score from 0.0 to 1.0. With `promptfoo eval -o results.json`, each test row sits in `results.results[]` and carries:

- `namedScores`: one number per assertion `metric` name. This is the easiest place to read a judge score.
- `gradingResult.componentResults[]`: one entry per assertion with `pass`, `score`, `reason` and the `assertion` itself.
- `vars`: the test variables. Put a stable `id` there; it becomes the judgekit item.

`pass` is the grader's own verdict (or `score >= threshold`). judgekit wants the `score`. If you write your own rubric on another scale (1 to 5), map it to [0, 1] before export.

## Get the scores out

Give the judge assertion a `metric` name and each test an `id`:

Not run: needs a grader API key (llm-rubric calls an LLM).

```yaml
# promptfooconfig.yaml
prompts: ["Answer briefly: {{question}}"]
providers: [openai:gpt-4.1-mini]
defaultTest:
  assert:
    - type: llm-rubric
      metric: correctness
      value: Score 0.0 to 1.0 for factual correctness against {{reference}}.
tests:
  - vars: { id: ex-000, question: "...", reference: "..." }
  - vars: { id: ex-001, question: "...", reference: "..." }
```

Not run: needs a grader API key.

```bash
npx promptfoo@0.127.0 eval -c promptfooconfig.yaml -o results.json
```

Turn `results.json` into judgekit traces:

Tested with promptfoo 0.127.0 and judgekit 1.0.0, on a real `promptfoo eval` output from the `echo` provider and a `javascript` assertion that replays the fixture scores under the metric name `correctness`.

```python
import json


def export_promptfoo(results_path: str, metric: str, out_path: str) -> None:
    rows = json.load(open(results_path))["results"]["results"]
    with open(out_path, "w") as fh:
        for row in rows:
            score = (row.get("namedScores") or {}).get(metric)
            if score is None or row.get("failureReason") == 2:  # ungraded, or provider error
                continue
            fh.write(json.dumps({"item": row["vars"]["id"], "score": score}) + "\n")


export_promptfoo("results.json", "correctness", "judge_scores.jsonl")
```

Watch for grader errors. In our run, an assertion that threw was recorded as a normal failure (`score: 0`, `failureReason: 1`), with the error only in `gradingResult.reason`. A real 0 and a crashed grader look the same in `namedScores`, so check the reasons (or the promptfoo summary) before you calibrate on a run with errors.

If you run several prompts or providers in one eval, each test appears once per prompt and provider. Add `row["promptIdx"]` or `row["provider"]["id"]` to the item id, or filter to one of them, so ids stay unique.

Human labels go in `human_labels.jsonl` as `{"item": "<vars.id>", "label": 0.0 or 1.0}`.

## Fit and save

Tested with promptfoo 0.127.0 and judgekit 1.0.0, on the fixtures.

```bash
judgekit calibrate --traces judge_scores.jsonl --gold human_labels.jsonl --out judge_state
```

## Gate in CI

Run the eval on the new build, export to `ci_scores.jsonl` with the same function, then the [shared gate](README.md#the-shared-part):

Tested with promptfoo 0.127.0 and judgekit 1.0.0, on the fixtures.

```bash
python gate.py judge_state ci_scores.jsonl
```

Not run: GitHub Actions steps. `export_promptfoo.py` is the export block above saved as a script.

```yaml
      - run: npx promptfoo@0.127.0 eval -c promptfooconfig.yaml -o results.json
        env: { OPENAI_API_KEY: "${{ secrets.OPENAI_API_KEY }}" }
      - run: python export_promptfoo.py   # writes ci_scores.jsonl
      - run: python gate.py judge_state ci_scores.jsonl
```

promptfoo exits non-zero when assertions fail. If you want the judgekit gate to decide, add `continue-on-error: true` to the eval step.
