# Calibrating GPT-4-as-a-judge on MT-Bench expert votes

An end-to-end judgekit run on real data. No API calls and no API key: every
judge score is a judgment GPT-4 actually produced for the MT-Bench paper, and
every label is a vote by a human expert.

What it shows, with printed numbers:

1. **Raw judge vs humans.** How often GPT-4 picks the same answer as the
   expert, Cohen's kappa, and the expected calibration error (ECE) of the raw
   scores.
2. **Calibration.** `JudgeHarness` is fit on half of the questions.
   On the other half, `evaluate()` returns calibrated scores with a bootstrap
   confidence interval; held-out ECE drops and per-model win rates move toward
   what the experts voted.
3. **Judge drift.** The judge prompt switches from single-answer grading to
   pairwise comparison (same GPT-4, same answers, its real recorded verdicts).
   `DriftMonitor` flags the new score distribution, and the old calibrator
   applied to the new scores is back to raw-level calibration error.
4. **Refusal.** In strict mode `evaluate()` raises `CalibrationStaleError`
   instead of returning a number.

## Run it

From the repository root, with judgekit installed (`pip install judgekit-llm`, or
`pip install -e .` in a checkout):

```bash
python examples/mt_bench_calibration/download_data.py   # about 1.3 MB on disk, takes a minute or two
python examples/mt_bench_calibration/run_example.py     # about 2 seconds
```

No extra dependencies: the download script uses only the Python standard
library, and the example uses judgekit and numpy (already a judgekit
dependency). The data goes to `examples/mt_bench_calibration/data/`, which is
gitignored. If it is missing, `run_example.py` says so and exits.

The download script fetches the vote tables through the public Hugging Face
dataset viewer API, 100 rows per request. That API rate-limits bursts, so the
script pauses between pages and retries with backoff; an interrupted run can
simply be restarted.

## Data and licences

| What | Source | Licence |
|---|---|---|
| 3,355 expert pairwise votes (`human` split) and 2,400 GPT-4 pairwise verdicts (`gpt4_pair` split) | Hugging Face dataset [`lmsys/mt_bench_human_judgments`](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments) | CC-BY-4.0 |
| GPT-4 single-answer grades (1 to 10) for every MT-Bench answer | `data/mt_bench/model_judgment/gpt-4_single.jsonl` in the Hugging Face Space [`lmsys/mt-bench`](https://huggingface.co/spaces/lmsys/mt-bench), pinned to commit `a4b674c` and checked by SHA-256 | Published by the MT-Bench authors as the pre-generated judgments that [FastChat](https://github.com/lm-sys/FastChat) (Apache-2.0) downloads with `fastchat/llm_judge/download_mt_bench_pregenerated.py`. The Space declares `license: other` and states no further terms. |

Nothing from either source is committed to this repository; the script
downloads it for local use and keeps only the columns the example needs.

Please cite the authors if you use the data:

```bibtex
@inproceedings{zheng2023judging,
  title     = {Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena},
  author    = {Lianmin Zheng and Wei-Lin Chiang and Ying Sheng and Siyuan Zhuang and Zhanghao Wu and Yonghao Zhuang and Zi Lin and Zhuohan Li and Dacheng Li and Eric P. Xing and Hao Zhang and Joseph E. Gonzalez and Ion Stoica},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track},
  year      = {2023},
  url       = {https://arxiv.org/abs/2306.05685}
}
```

## How the data becomes a judge

- **Items and labels.** Each expert vote compares two models' answers to one
  MT-Bench question turn. The label is 1.0 if the expert preferred answer A and
  0.0 if answer B. Votes where the expert called a tie are dropped, since they
  have no binary label.
- **Raw judge score (single-answer grading).** GPT-4 graded each answer alone
  from 1 to 10. The raw score for a pair is `0.5 + (grade_A - grade_B) / 18`:
  in [0, 1], 0.5 when the grades are equal, read as "the judge's probability
  that the expert prefers A".
- **Changed judge (pairwise prompt).** GPT-4 sees both answers and picks one:
  1.0 for A, 0.0 for B, 0.5 for a tie. FastChat asks twice with the answers
  swapped; when the verdict flips with the order it is recorded as a tie.
- **Models.** The expert votes cover six models. The single-answer grades file
  has Vicuna-13B v1.3, while the experts judged v1.2, so votes involving
  Vicuna are dropped. Five models and 1,763 votes remain.
- **Split.** The 80 questions are shuffled with a fixed seed and split in half,
  so no question appears in both the calibration and the held-out split.
- **Judge object.** `RecordedGPT4Judge` replays the recorded judgments behind
  the ordinary `Judge` interface (a callable from item to `JudgeOutput`), so
  the harness code is exactly what you would run against a live judge.
- **ECE.** Ten equal-width bins over [0, 1]; the size-weighted average of
  `|mean predicted probability - observed rate|`. judgekit does not ship an
  ECE helper yet, so the example defines one.

## Output

Actual output of `python examples/mt_bench_calibration/run_example.py`
(judgekit 1.0.0rc1 with the v1.0 API, Python 3.12):

```text
judgekit on MT-Bench: GPT-4 as a judge vs expert votes
1763 expert votes (ties dropped), 80 questions, 5 models: alpaca-13b, claude-v1, gpt-3.5-turbo, gpt-4, llama-13b
Split by question (seed 0): calibration 923 votes, held-out 840 votes

1. Raw judge vs human experts (single-answer grading prompt)
   agreement with the expert: 89.2% of votes where GPT-4's grades differ (16.2% are equal grades)
   Cohen's kappa on those votes: 0.783
   ECE of raw scores: calibration split 0.094, held-out 0.107

2. Fit JudgeHarness on the calibration split, evaluate held-out questions
   drift check: watch (PSI 0.110, fail threshold 0.25)
   mean P(expert prefers answer A): 0.515 95% CI [0.490, 0.540]; experts actually: 0.515
   held-out ECE: raw 0.107 -> calibrated 0.044
   win rate on held-out questions (share of expert votes each model wins):
     model            raw judge  calibrated            95% CI   experts
     alpaca-13b           0.333       0.256    [0.224, 0.287]     0.186
     claude-v1            0.664       0.712    [0.682, 0.743]     0.755
     gpt-3.5-turbo        0.655       0.696    [0.667, 0.722]     0.735
     gpt-4                0.711       0.765    [0.738, 0.789]     0.790
     llama-13b            0.159       0.099    [0.085, 0.113]     0.063

3. The judge prompt changes: single-answer grading -> pairwise comparison
   same prompt, held-out questions: watch    PSI   0.110   largest CDF gap (KS) 0.078
   new prompt,  held-out questions: drifted  PSI   4.500   largest CDF gap (KS) 0.385
   if we ignored it: held-out ECE with the old calibrator on new scores is 0.094 (was 0.044)

4. harness.evaluate() in strict mode after the prompt change
   CalibrationStaleError: Judge calibration is stale: PSI=4.4997 (fail threshold=0.25). Re-fit on a fresh calibration set before publishing eval results.
   Nothing is published until the judge is re-calibrated on fresh human labels.
```

The exact drift numbers depend on how judgekit bins scores for PSI, which may
be refined between releases; the verdicts (same prompt below the fail
threshold, new prompt far above it) do not.

## Reading the results

- **The raw judge agrees with experts but is not calibrated.** GPT-4 sides
  with the expert on about 89% of the votes where its grades differ, yet a raw
  score of, say, 0.67 (a three-point grade gap) is not a 67% chance that the
  expert agrees. The raw scores are under-confident: win rates are squeezed
  toward 0.5.
- **Calibration fixes most of that on questions it never saw.** Held-out ECE
  falls from 0.107 to 0.044, and every model's calibrated win rate is closer
  to the expert rate than the raw one. The calibrated estimates are not
  perfect: the bootstrap interval only reflects sampling of votes, not error in
  the calibrator itself, and for the weakest model it does not cover the
  expert rate.
- **"watch" on the same prompt is expected.** The held-out half has different
  questions, so its score distribution differs a little (PSI 0.11). That is
  below the 0.25 fail threshold, so `evaluate()` still returns a result.
- **A prompt change is not a small change.** Same model, same answers, but the
  pairwise prompt produces a three-valued score distribution. The calibrator fit
  on single-answer grades no longer describes it, and applying it anyway sends
  held-out ECE back up to raw level. Strict mode turns that into an exception
  before anyone reports a number.

## Practical notes

- The drift monitor compares the raw score distribution of each evaluation batch
  against the calibration set. Evaluating a very different mix (for example only
  GPT-4's matchups, where scores skew high) also shifts the distribution and can
  trip strict mode even with an unchanged judge. Evaluate the same kind of mix
  you calibrated on, or calibrate per segment.
- judgekit's harness takes a judge callable and runs it on every item. With
  precomputed scores, as here, wrap them in a small lookup judge like
  `RecordedGPT4Judge`.
