# Changelog

All notable changes to `judgekit` are documented here. Format adapted from [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2026-12-12

First release on PyPI, published as **`judgekit-llm`** (`pip install judgekit-llm`); the import name stays `judgekit`. The PyPI project named `judgekit` is an unrelated package. The public-API contract from 1.0.0rc1 holds for all v1.x releases: every symbol in `judgekit.__all__`, every CLI subcommand and flag, and every `state.json` field keeps its name, signature and semantics; additions are allowed, removals or renames wait for 2.0.

Changes since 1.0.0rc1:

### Added

- `judgekit.JudgekitError` base exception. `CalibrationStaleError` and `StateFormatError` now inherit from it, so a single `except JudgekitError` catches judgekit-specific failures (argument validation still raises `ValueError`). Both continue to inherit from `RuntimeError` transitively, so existing `except RuntimeError` blocks still work.
- `judgekit.ConfidenceInterval` NamedTuple. `EvalResult.confidence_interval` and `PairwiseResult.win_rate_a_ci` now return this type, which exposes `.lower` / `.upper` accessors while staying tuple-compatible, so `lo, hi = result.confidence_interval` keeps working.
- State format `1.1`: `state.json` now records `drift_thresholds`, `calibrator_params`, `harness_class`, `score_range`, `drift_bins`, and a forward-compat `schema_extras` slot. Loading a `1.0` state still works: the new fields default sensibly when missing.
- `judgekit.expected_calibration_error(probs, labels, *, n_bins=10)`: expected calibration error (ECE) over equal-width bins, so you can measure how well a judge is calibrated before and after fitting a calibrator. Previously judgekit had no way to measure calibration quality and every user had to write their own. Validates shapes and rejects values outside [0, 1], including NaN.
- `judgekit.ppi_mean`: prediction-powered inference with PPI++ power tuning (Angelopoulos et al. 2023; Angelopoulos, Duchi and Zrnic 2024). Estimates the mean human label from a small labelled set plus a large judge-scored set, with an unbiased point estimate and a normal-approximation CI that is never wider than the labels-only one asymptotically. Returns a `PPIResult` with the chosen `lam`, the standard error, the labels-only standard error and `effective_n_labeled`. `ppi_optimal_lambda` exposes the tuning step. Validated against `ppi_py` 0.2.3 to 1e-9 and by a seeded coverage simulation.
- `judgekit.corrected_pass_rate`: bias-corrected pass rate for binary judges (Rogan-Gladen 1978). Estimates judge sensitivity and specificity on a human-labelled set, corrects the observed pass rate, and returns a `CorrectedPassRate` with a CI that covers both test-set and calibration-set noise (adjusted Wald with the Lang-Reiczigel centre shift, as in Lee et al. 2025, arXiv:2511.21140). Raises the new `JudgeTooWeakError` (a `JudgekitError`) when sensitivity + specificity <= 1. `rogan_gladen` gives the point estimate from known rates. Validated against the authors' reference code to 1e-9 and by a seeded coverage simulation.
- `judgekit.selective_threshold`: selective evaluation with a human-agreement guarantee (Jung, Brahman and Choi 2024, *Trust or Escalate*). Calibrates a confidence threshold on a human-labelled set so that, with probability at least `1 - delta`, judge-human agreement on the kept items is at least `target_agreement`; the rest are escalated. Uses Learn-then-Test with exact binomial p-values, either Bonferroni over a fixed grid (default) or the paper's fixed-sequence walk. Returns a `SelectiveThreshold` with the threshold, coverage, empirical agreement, a Clopper-Pearson lower bound and a `trust(confidences)` mask; raises the new `NoSafeThresholdError` (a `JudgekitError`) when no threshold can be certified. P-values and bounds validated against `scipy.stats.binomtest` and `statsmodels` to 1e-9; the guarantee by seeded simulation.

### Changed

- **API freeze (breaking, intentional, v1.0-only window).** Every argument past the second positional one on the four public constructors / helpers is now keyword-only: `JudgeHarness(judge, calibration_set, *, calibrator=..., confidence=..., psi_warn=..., psi_fail=..., strict=...)`, `DriftMonitor(reference_scores, *, bins=..., psi_warn=..., psi_fail=..., method=..., ks_p_threshold=..., wasserstein_threshold=...)`, `PairwiseHarness(judge, *, confidence=...)`, and `bootstrap_ci(scores, statistic=..., *, n_resamples=..., confidence=..., rng=...)`. This freezes the call shape for v1.x so we can add parameters later without shifting positional meanings.

### Infrastructure

- The `[report]` extra now allows plotly 7 (`plotly>=5.20,<8`); the report tests pass on plotly 7.2. Dependabot only widens dependency ranges when a new release falls outside them and never raises the minimum versions.
- CI: every action pinned to a full commit SHA with least-privilege `permissions`, `persist-credentials: false` on checkouts, and `zizmor`-clean workflows. The test matrix adds Python 3.14 and Windows (Python 3.13), plus a job that installs the oldest dependency versions `pyproject.toml` allows (numpy 1.26, scipy 1.11, scikit-learn 1.4). Coverage is summarised on each run. Warnings are errors in the test suite.
- The release workflow builds, checks (`twine check --strict`, LICENSE and `py.typed` present) and install-tests the wheel on every pull request as a dry run; it publishes with PyPI Trusted Publishing and creates the GitHub release only on a pushed `v*.*.*` tag that matches `__version__`.
- Dependabot for GitHub Actions and pip (monthly, grouped, 7-day cooldown), a `pre-commit` config (ruff, workflow schema checks, basic file hygiene), `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1) and `CITATION.cff`.
- Packaging: PEP 639 license metadata (`license = "Apache-2.0"`, `license-files`), development tools moved to a PEP 735 `dev` dependency group (`pip install -e . --group dev` or `uv sync`; the `dev` extra is gone), stricter pytest and mypy settings, Python 3.14 classifier.
- CONTRIBUTING, SECURITY and the issue templates no longer point at a wrong clone URL, extras and docs that do not exist, a disabled Discussions page, or a `pip-audit` job that never existed. SECURITY.md documents private vulnerability reporting and supported versions. Em dashes replaced throughout.

### Documentation

- Integration guides in `docs/integrations/` for DeepEval, Ragas, promptfoo, Inspect AI, Langfuse, Arize Phoenix, MLflow, LangSmith and Braintrust: where each tool keeps its judge score, how to export it with human labels, how to fit with `judgekit calibrate`, and how to gate CI on `CalibrationStaleError`. Includes a copyable `gate.py`, small JSONL fixtures, and the offline checker used to run every snippet marked as tested.
- README links the integration guides.
- Animated demo at the top of the README: a judge is calibrated, `evaluate()` returns a calibrated score with a confidence interval, then the judge model changes and `evaluate()` refuses with `CalibrationStaleError`. Recorded with vhs from `docs/demo/demo.tape` and the seeded `docs/demo/demo.py`, both committed so the GIF can be regenerated.
- New end-to-end example, `examples/mt_bench_calibration`: calibrates GPT-4-as-a-judge against the MT-Bench expert votes (`lmsys/mt_bench_human_judgments`, CC-BY-4.0), shows held-out ECE improving after calibration, detects a judge prompt change with `DriftMonitor`, and shows strict-mode `evaluate()` refusing with `CalibrationStaleError`. Data is downloaded by a standard-library script and never committed.

### Fixed

- Judge scores outside [0, 1] were accepted silently. `JudgeOutput.score` is documented as a value in [0, 1] and the drift histogram only covers that range, so a 1 to 5 rubric score fit without complaint and every later batch looked identical to the reference (PSI 0, `drift=stable`) even after a large shift. `JudgeHarness.fit()` and `evaluate()` now raise `ValueError` for scores that are not finite or not in [0, 1], and `judgekit calibrate` and the audit commands exit with a message naming the record.
- `judgekit report` and `JudgeHarness.report()` on a harness loaded from disk drew the reliability diagram from placeholder labels (all 0.5), a flat and fictitious curve. `save()` now also writes `calibration_labels.npy` (part of state format 1.1) and `load()` restores the labels. States saved without it still load; their report says the diagram is unavailable instead of plotting placeholders.
- `PlattCalibrator` was sklearn `LogisticRegression` with its default L2 penalty (`C=1`), which shrank the slope badly on small anchor sets (30 anchors from a sharp sigmoid: 0.67 at score 0.95 where Platt gives 0.97). It is now the maximum-likelihood Platt (1999) fit with Platt's smoothed targets and matches scikit-learn's `CalibratedClassifierCV(method="sigmoid")` to 1e-5. Behaviour change: Platt-calibrated scores are sharper; fitted parameters are exposed as `slope` and `intercept` and recorded in `state.json` `calibrator_params`. States saved by 1.0.0rc1 load and predict exactly as before.
- `BetaCalibrator` could return a non-monotone map (calibrated probability falling as the raw score rises). It now enforces `b, c >= 0` as in Kull et al. (2017) and their reference implementation, refitting without the offending feature. Unconstrained fits are unchanged.
- `PlattCalibrator` and `BetaCalibrator` no longer depend on sklearn's `LogisticRegression(C=...)`, which is deprecated in scikit-learn 1.10 and removed in 1.14, so `BetaCalibrator()` would have raised `TypeError` inside the supported `scikit-learn<2` range.
- Security: the restricted unpickler used by `JudgeHarness.load` / `load_harness` accepted any global from the allowed packages, including functions such as `numpy.load(path, None, True)` that load a second, unrestricted pickle, which allowed code execution from a crafted state directory. It now accepts only classes from judgekit / sklearn / scipy / numpy / joblib, numpy's array and scalar reconstruction helpers and safe builtins, and refuses `numpy.memmap`. It also no longer accepts look-alike module names such as `numpyevil`. State files written by judgekit load unchanged.
- `psi`, `kl_divergence` and `DriftMonitor.check` no longer drop scores outside [0, 1]. `np.histogram(range=(0, 1))` ignored them, so a batch with half its scores at 1.5 was reported as `stable`; they are now counted in the edge bins. Behaviour change: NaN or infinite scores now raise `ValueError` instead of being silently ignored.
- PSI and KL floor empty-bin probabilities at 1e-4 (the usual PSI convention) instead of adding 1e-12. With clustered judge scores, one stray score in an empty reference bin added about 0.11 to PSI, so about a quarter of same-distribution batches of 200 were called `drifted` and strict mode refused them. Behaviour change: PSI and KL values with empty bins are smaller than before; values without empty bins are unchanged up to 1e-12.
- README install instructions now install from GitHub. The PyPI name `judgekit` belongs to an unrelated project, so `pip install judgekit` installed someone else's package. The release workflow now refuses to build a release under that name.
- README status, calibrator table and "small surface" line now match the code.

## 1.0.0rc1 - 2026-05-19

Release candidate, not tagged or published. Public-API contract: every symbol re-exported from `judgekit.__init__.__all__`, every CLI subcommand and flag listed in `judgekit --help`, and every field in `state.json` will retain its name, signature, and semantics through all v1.x releases. Additions are allowed; removals or renames require v2.0.

### Added

- 5 calibrators: `PlattCalibrator`, `IsotonicCalibrator`, `TemperatureCalibrator` (Guo et al. 2017), `BetaCalibrator` (Kull et al. 2017), `HistogramBinCalibrator` (Naeini et al. 2015). `select_calibrator(n_anchors)` picks a default for the calibration-set size.
- 4 drift measures: `kl_divergence`, `psi`, `ks_test` (wraps `scipy.stats.ks_2samp`), `wasserstein` (wraps `scipy.stats.wasserstein_distance`). `DriftMonitor` supports `method="psi"|"ks"|"wasserstein"|"all"`.
- 3 inter-rater agreement metrics: `cohens_kappa`, `fleiss_kappa`, `krippendorff_alpha` (nominal / ordinal / interval / ratio). Each validated against the reference library (sklearn / statsmodels / `krippendorff`) to 1e-9 tolerance.
- 3 bias audits: `position_bias`, `verbosity_bias`, `format_sensitivity` with `BiasReport` dataclass and `.is_concerning()` thresholds from published norms.
- Pairwise eval primitives: `PairwiseJudge` Protocol, `PairwiseVerdict`, `PairwiseOutcome`, `PairwiseHarness` with bootstrap win-rate CIs and position-bias-corrected aggregation.
- Persistence: `JudgeHarness.save(path)` and `JudgeHarness.load(path, judge)` with a versioned state format. Predictions round-trip exactly (verified to 1e-12 across all five calibrators).
- HTML eval report: `JudgeHarness.report(path)` renders a self-contained HTML file with plotly inlined (no CDN). Contains reliability diagram, score distribution overlay, and a PSI drift gauge.
- Command-line interface: `judgekit calibrate`, `judgekit report`, `judgekit audit`, `judgekit version`.
- PEP 561 `py.typed` marker, so downstream `mypy` / `pyright` users now read our type annotations.
- Apache-2.0 LICENSE file shipped in both sdist and wheel.
- `judgekit[all]` extra that installs every optional integration in one go.

### Changed

- Runtime dependencies pinned with major-version ceilings: `numpy>=1.26,<3`, `scipy>=1.11,<2`, `scikit-learn>=1.4,<2`. Prevents silent breakage on future major bumps.
- Optional `[report]` extra also pinned: `plotly>=5.20,<7`, `jinja2>=3.1,<4`.
- `Development Status` classifier promoted from `3 - Alpha` to `4 - Beta` pending v1.0.0 final.
- Version is now single-sourced from `src/judgekit/__init__.py.__version__` via `hatchling`'s dynamic-version hook.

## 0.1.0 - 2026-05-17

Initial scaffold (private). Not published.

### Added

- `judgekit.judge`: `Judge` Protocol, `JudgeOutput`, `LabeledExample`, `CalibrationSet` dataclasses.
- `judgekit.calibration`: `Calibrator` ABC, `PlattCalibrator` (sklearn LogisticRegression), `IsotonicCalibrator` (sklearn IsotonicRegression), `bootstrap_ci()` percentile-based confidence intervals.
- `judgekit.drift`: `kl_divergence()`, `psi()`, `DriftMonitor`, `DriftStatus`. PSI thresholds default to the credit-risk literature (warn ≥ 0.10, fail ≥ 0.25).
- `judgekit.harness`: `JudgeHarness` orchestrator; `EvalResult` dataclass; `CalibrationStaleError` raised in strict mode when distribution drift breaches the fail threshold.
- 25 unit tests, ruff-clean, validated against sklearn/numpy/scipy.
- Apache-2.0 license; Python 3.10+ supported.

[Unreleased]: https://github.com/abdulmunimjemal/judgekit/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/abdulmunimjemal/judgekit/releases/tag/v1.0.0
