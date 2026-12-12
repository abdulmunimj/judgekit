# judgekit

[![PyPI](https://img.shields.io/pypi/v/judgekit-llm?label=PyPI)](https://pypi.org/project/judgekit-llm/)
[![CI](https://github.com/abdulmunimjemal/judgekit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/abdulmunimjemal/judgekit/actions/workflows/ci.yml)
[![Python 3.10 to 3.14](https://img.shields.io/badge/python-3.10%20to%203.14-blue)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

> Calibrate, monitor, and refuse to ship miscalibrated LLM judges.

Why I built it, and the classic machine learning idea behind it: [Your LLM judge drifts too](https://www.munim.io/blog/llm-judges-drift/).

LLM-as-judge has become the default eval method, but raw judge scores are uncalibrated proxies. They drift across judge-model versions, prompt-mix changes, and time, and most teams find out *after* a release moves the headline metric outside its previous confidence interval.

![Terminal demo: JudgeHarness is fit on 300 human-labelled answers, evaluate() returns a calibrated mean of 0.583 with a 95% confidence interval of 0.557 to 0.609; after the judge model is switched to a new version, evaluate() raises CalibrationStaleError because PSI is 0.72, above the 0.25 fail threshold.](https://raw.githubusercontent.com/abdulmunimjemal/judgekit/main/docs/demo/demo.gif)
<sub>Recorded from [`docs/demo/demo.py`](https://github.com/abdulmunimjemal/judgekit/blob/main/docs/demo/demo.py), a seeded stand-in judge running against the real package. Regenerate with `vhs docs/demo/demo.tape`.</sub>

**judgekit** is a small, opinionated Python library that wraps any judge with three things:

1. **A calibrator** (isotonic by default; Platt, temperature, beta and histogram binning also ship) fit against a small human-labeled anchor set, so the scores you publish are estimated ground-truth probabilities, not raw judge logits.
2. **A drift monitor** (PSI + KL) over the score distribution, so an upstream judge-model update can't silently invalidate your calibration.
3. **A bootstrap CI** around your headline metric, so a non-overlapping CI is the rule for "this change is real."

When drift exceeds the configured threshold, `JudgeHarness.evaluate()` **raises** rather than returning a number you'd treat as comparable to last week's. That refusal is the point.

---

## Install

```bash
pip install judgekit-llm
```

The distribution is called `judgekit-llm`; the import is `import judgekit`. The PyPI project named `judgekit` is a different, unrelated package.

Python 3.10 to 3.14. Dependencies: `numpy`, `scipy`, `scikit-learn`.

Optional extras:

```bash
pip install "judgekit-llm[report]"   # HTML eval reports (plotly + jinja2)
pip install "judgekit-llm[all]"      # everything optional
```

---

## 30-second quickstart

```python
from judgekit import (
    CalibrationSet,
    JudgeHarness,
    JudgeOutput,
    LabeledExample,
)

# 1. Your judge: anything callable that returns a JudgeOutput.
def my_judge(item: str) -> JudgeOutput:
    raw = call_llm_as_judge(item)          # your code, returns float in [0, 1]
    return JudgeOutput(score=raw)

# 2. A small human-labeled calibration set (50–500 items is typical).
calset = CalibrationSet(examples=[
    LabeledExample(item="response A …", label=1.0),
    LabeledExample(item="response B …", label=0.0),
    # …
])

# 3. Fit once.
harness = JudgeHarness(judge=my_judge, calibration_set=calset).fit()

# 4. Use in CI before publishing eval numbers.
result = harness.evaluate(my_eval_items)
print(result.point_estimate, result.confidence_interval)
# 0.7423, (0.6981, 0.7864)
```

**Strict mode.** By default `JudgeHarness` is `strict=True`: `evaluate()` raises `CalibrationStaleError` when the score distribution has drifted (PSI ≥ 0.25) since fit-time. This is on purpose: silent drift is what we're guarding against.

**Heads up for small toy data.** PSI is noisy under ~100 calibration items, so the quickstart can trip the strict-mode guard on small toys. While you're learning the library, pass `JudgeHarness(..., strict=False)` and inspect `result.drift` yourself; for real eval pipelines keep `strict=True`.

```python
# Learning / exploration mode: warning, not refusal.
harness = JudgeHarness(judge=my_judge, calibration_set=calset, strict=False).fit()
result = harness.evaluate(my_eval_items)
if result.drift.is_drifted:
    print(f"⚠ judge drift (PSI={result.drift.psi:.3f}), recalibrate before shipping")
```

If your judge-model rolled overnight and the score distribution shifted, the strict-mode path raises `CalibrationStaleError`, and you re-fit on a fresh calibration set before reporting numbers. No silent regressions.

---

## Real-world example

[`examples/mt_bench_calibration`](examples/mt_bench_calibration/) runs the whole loop on real data, with no API key: GPT-4's recorded MT-Bench judgments against 1,763 human expert votes. It measures the raw judge's calibration error, calibrates on half the questions (held-out ECE 0.107 to 0.044), then switches the judge prompt from single-answer grading to pairwise comparison and shows `DriftMonitor` flagging it and strict-mode `evaluate()` refusing with `CalibrationStaleError`.

---

## Integrations

judgekit works on scores your eval tool already produces. [docs/integrations/](docs/integrations/README.md) has a short guide per tool: where the judge score lives, how to export it with human labels, how to fit with `judgekit calibrate`, and a CI gate that fails on `CalibrationStaleError`. Covered: [DeepEval](docs/integrations/deepeval.md), [Ragas](docs/integrations/ragas.md), [promptfoo](docs/integrations/promptfoo.md), [Inspect AI](docs/integrations/inspect.md), [Langfuse](docs/integrations/langfuse.md), [Arize Phoenix](docs/integrations/phoenix.md), [MLflow](docs/integrations/mlflow.md), [LangSmith](docs/integrations/langsmith.md) and [Braintrust](docs/integrations/braintrust.md).

---

## API surface

| Module | What's in it |
|---|---|
| `judgekit.judge` | `Judge` protocol, `JudgeOutput`, `LabeledExample`, `CalibrationSet` |
| `judgekit.calibration` | `Calibrator` ABC + `PlattCalibrator`, `IsotonicCalibrator`, `TemperatureCalibrator`, `BetaCalibrator`, `HistogramBinCalibrator`, `select_calibrator`, `bootstrap_ci`, `ConfidenceInterval`, `expected_calibration_error` |
| `judgekit.drift` | `DriftMonitor`, `DriftStatus`, `kl_divergence`, `psi`, `ks_test`, `wasserstein` |
| `judgekit.agreement` | `cohens_kappa`, `fleiss_kappa`, `krippendorff_alpha` |
| `judgekit.pairwise` | `PairwiseJudge` protocol, `PairwiseVerdict`, `PairwiseOutcome`, `PairwiseHarness`, `PairwiseResult` |
| `judgekit.bias` | `position_bias`, `verbosity_bias`, `format_sensitivity`, `BiasReport` |
| `judgekit.persistence` | `load_harness`, `load_metadata`, `StateMetadata`, `StateFormatError` |
| `judgekit.harness` | `JudgeHarness`, `EvalResult`, `CalibrationStaleError` |
| `judgekit.exceptions` | `JudgekitError`, the base class of `CalibrationStaleError` and `StateFormatError` |
| `judgekit.ppi` | `ppi_mean`, `ppi_optimal_lambda`, `PPIResult` |
| `judgekit.pass_rate` | `corrected_pass_rate`, `rogan_gladen`, `CorrectedPassRate`, `JudgeTooWeakError` |
| `judgekit.selective` | `selective_threshold`, `SelectiveThreshold`, `NoSafeThresholdError` |
| `judgekit.report` | HTML report (requires `[report]` extra) |
| `judgekit.cli` | `judgekit` console script |

Default calibrator is `IsotonicCalibrator` (flexible, non-parametric). For smaller calibration sets, use `select_calibrator(n_anchors)`: it returns `TemperatureCalibrator` for <50 anchors, `BetaCalibrator` for 50–200, `IsotonicCalibrator` for ≥200.

---

## Choosing a calibrator

| Calibrator | Parameters | Form | Use when |
|---|---|---|---|
| `TemperatureCalibrator` | 1 | `sigmoid(logit(s) / T)` | Very small anchor sets (<50); `select_calibrator` default there |
| `PlattCalibrator` | 2 | `sigmoid(a * s + b)` | Small sets where the miscalibration is roughly sigmoid |
| `BetaCalibrator` | 3 | `sigmoid(a + b log s - c log(1 - s))` | 50 to 200 anchors; bends where Platt cannot |
| `HistogramBinCalibrator` | 1 per bin | label mean per equal-width bin | A simple, honest baseline |
| `IsotonicCalibrator` | non-parametric | monotone step function | 200+ anchors; the `JudgeHarness` default |

All of them expose the same `fit(raw_scores, labels) -> Calibrator` and `predict(raw_scores) -> np.ndarray` interface.

---

## Drift thresholds

Defaults follow the standard PSI rules-of-thumb from credit-risk monitoring:

| PSI | Verdict |
|---|---|
| < 0.10 | `stable`: calibration trusted |
| 0.10 – 0.25 | `watch`: re-calibrate soon |
| > 0.25 | `drifted`: `evaluate()` raises in strict mode |

Override per-domain via `JudgeHarness(psi_warn=…, psi_fail=…)`.

---

## Judge-assisted estimates

### Prediction-powered inference (PPI++)

Averaging judge scores over every item is cheap but inherits the judge's bias. Averaging human labels is unbiased but needs many labels for a tight interval. `ppi_mean` combines a small human-labelled set with a large judge-only set: it measures the judge's bias on the labelled items and subtracts it, so the estimate stays unbiased however wrong the judge is, and a good judge narrows the interval. The power-tuning parameter `lam` is chosen from the data (PPI++), so a useless judge falls back to the labels-only interval instead of widening it.

```python
import numpy as np
from judgekit import ppi_mean

rng = np.random.default_rng(0)
# 150 items a human labelled (1 = pass), with the judge's score on each.
labels = (rng.random(150) < 0.62).astype(float)
labeled_scores = np.clip(0.6 * labels + 0.3 + rng.normal(0, 0.15, 150), 0, 1)
# 5,000 items only the judge has scored.
truth = (rng.random(5000) < 0.62).astype(float)
unlabeled_scores = np.clip(0.6 * truth + 0.3 + rng.normal(0, 0.15, 5000), 0, 1)

print(f"judge-only mean: {unlabeled_scores.mean():.3f}")  # biased: the true pass rate is 0.62
print(f"labels-only mean: {labels.mean():.3f}")
result = ppi_mean(labels, labeled_scores, unlabeled_scores)
lo, hi = result.confidence_interval
print(f"PPI++ estimate:  {result.point_estimate:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
print(f"lambda={result.lam:.2f}, worth {result.effective_n_labeled:.0f} human labels")
# judge-only mean: 0.663
# labels-only mean: 0.567
# PPI++ estimate:  0.621  95% CI [0.580, 0.663]
# lambda=1.00, worth 549 human labels
```

Two rules keep the guarantee honest: pick the items that get human labels at random from the same pool, and never fit a calibrator on the same labelled items you pass to `ppi_mean` (use a separate split, or raw scores). The interval is a normal approximation; in simulation it holds 95% coverage from about 100 labelled items. Matches `ppi_py` 0.2.3 to 1e-9. References: Angelopoulos et al. (2023), *Prediction-powered inference*, Science; Angelopoulos, Duchi and Zrnic (2024), *PPI++*, [arXiv:2311.01453](https://arxiv.org/abs/2311.01453).

### Corrected pass rate for binary judges

A pass/fail judge that passes 55% of outputs does not mean 55% of outputs pass: lenient judges inflate the rate and strict ones deflate it. `corrected_pass_rate` measures the judge's sensitivity and specificity on a human-graded set and inverts them (the Rogan-Gladen estimator from epidemiology). Its interval counts the noise in the calibration set as well as in the scored set, following Lee et al. (2025); intervals that ignore the calibration set are much too narrow, and in our simulations they covered the truth only 45 to 65% of the time. If sensitivity + specificity is at most 1, the judge is no better than chance and the function raises `JudgeTooWeakError` instead of returning a number.

```python
import numpy as np
from judgekit import corrected_pass_rate

rng = np.random.default_rng(0)
# 120 outputs a human graded (1 = pass), with the judge's pass/fail on each.
labels = (rng.random(120) < 0.5).astype(int)
# This judge is lenient: it passes 95% of real passes and 25% of real fails.
verdicts = np.where(labels == 1, rng.random(120) < 0.95, rng.random(120) < 0.25).astype(int)
# 2,000 outputs only the judge has seen; their true pass rate is 0.40.
truth = rng.random(2000) < 0.40
scored = np.where(truth, rng.random(2000) < 0.95, rng.random(2000) < 0.25).astype(int)

result = corrected_pass_rate(labels, verdicts, scored)
lo, hi = result.confidence_interval
print(f"judge pass rate:     {result.observed_pass_rate:.3f}")
print(f"corrected pass rate: {result.point_estimate:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
print(f"sensitivity={result.sensitivity:.2f} specificity={result.specificity:.2f}")
# judge pass rate:     0.549
# corrected pass rate: 0.467  95% CI [0.350, 0.585]
# sensitivity=0.89 specificity=0.75
```

Measure sensitivity and specificity on outputs of the system you are scoring. Reusing one calibration set to compare several systems can reverse the comparison when the judge's error rates differ between them (Fiedler 2026, [arXiv:2605.06939](https://arxiv.org/abs/2605.06939)). If you already know the rates, `rogan_gladen(observed, sensitivity, specificity)` gives the point estimate alone. Matches the reference code of Lee et al. to 1e-9. References: Rogan and Gladen (1978); Lang and Reiczigel (2014); Lee et al. (2025), *How to Correctly Report LLM-as-a-Judge Evaluations*, [arXiv:2511.21140](https://arxiv.org/abs/2511.21140).

## Trust or escalate

A judge does not have to decide every item. `selective_threshold` picks a confidence threshold on a human-graded set so that, with probability at least `1 - delta`, the judge agrees with humans at least `target_agreement` of the time on the items it keeps (Jung, Brahman and Choi 2024, *Trust or Escalate*). Items below the threshold go to a human. If no threshold can carry the guarantee, it raises `NoSafeThresholdError` rather than returning one that only looks safe.

```python
import numpy as np
from judgekit import selective_threshold

rng = np.random.default_rng(0)
# 1,000 human-graded items. p is the judge's calibrated P(pass) on each.
p = rng.beta(0.6, 0.6, 1000)
human = rng.random(1000) < p
verdict = p >= 0.5
confidence = np.maximum(p, 1 - p)

result = selective_threshold(confidence, verdict == human, target_agreement=0.9, delta=0.1)
print(f"trust the judge when confidence >= {result.threshold:.2f}")
print(f"it then decides {result.coverage:.0%} of items on its own")
print(f"agreement on those: {result.empirical_agreement:.3f} "
      f"(certified >= {result.agreement_lower_bound:.3f})")

new_confidence = np.array([0.97, 0.55, 0.91])
print(result.trust(new_confidence))  # False -> send to a human
# trust the judge when confidence >= 0.83
# it then decides 52% of items on its own
# agreement on those: 0.940 (certified >= 0.901)
# [ True False  True]
```

"Confidence" is any score where higher means more likely right; for a calibrated pass probability `p`, `max(p, 1 - p)` works. The default `method="bonferroni"` tests a fixed 0.01 grid and is valid for any confidence scale and any risk curve. `method="fixed_sequence"` is the paper's exact procedure: more powerful, but it walks down from the strictest threshold and stops at the first failure, so pass a `thresholds` grid whose top value already keeps a few dozen items. Picking the loosest threshold whose observed agreement looks fine is the tempting shortcut; in our simulation it missed the target in about a third of calibration draws. References: Jung, Brahman and Choi (2024), [arXiv:2407.18370](https://arxiv.org/abs/2407.18370); Angelopoulos et al. (2021), *Learn then Test*, [arXiv:2110.01052](https://arxiv.org/abs/2110.01052).

---

## Why this exists

Hamel Husain, [*LLM Evals FAQ* (2026)](https://hamel.dev/blog/posts/evals-faq/):

> "The single most impactful investment for AI teams isn't a fancy evaluation dashboard - it's building a customized interface that lets anyone examine what their AI is actually doing."

OpenCompass [#2392 (2026)](https://github.com/open-compass/opencompass/issues/2392):

> "Raw judge scores are uncalibrated proxies that can invert rankings (proxy-goodhart), drift across time/domains/prompt mixes, and produce misleading confidence intervals."

There are great frameworks for *running* LLM judges (Phoenix, Langfuse, OpenCompass, DeepEval). None of them ship a primitive that says "this score is calibrated, here's the CI, and here's when I refuse to ship." That's the gap judgekit fills.

---

## Design choices

- **No async.** Judges that need to be parallelized should be parallelized at the caller's level. Keeping judgekit synchronous makes the math obvious and the failure modes legible.
- **Refuse-by-default.** `strict=True` is the default for `JudgeHarness`. If you want soft warnings, pass `strict=False` and inspect `result.drift` yourself, but the library's stance is that publishing eval results past a known drift threshold is worse than not publishing them.
- **Model-agnostic.** Anything callable is a judge. LLM, fine-tuned classifier, rubric, human. The library doesn't know or care.
- **Small surface.** One harness, five calibrators, four drift measures, three agreement metrics, three bias audits and a pairwise harness, all on numpy, scipy and scikit-learn. Resist scope creep.

---

## License

Apache-2.0.

## Status

`1.0.0`. The public API is stable for v1.x as described in [CHANGELOG.md](CHANGELOG.md): additions are allowed, removals or renames wait for 2.0. Issues, PRs, and design pushback welcome.
