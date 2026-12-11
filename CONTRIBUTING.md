# Contributing to judgekit

Thanks for thinking about contributing. `judgekit` is a small, focused library and we want to keep it that way. Read this whole page before opening a non-trivial PR.

## What this library is (and isn't)

**Is:** the calibration + drift-monitoring + refuse-by-default layer for LLM judges. Statistically grounded, batteries included, opinionated.

**Isn't:** a general eval framework, an observability platform, or a model server. Use Langfuse, Phoenix, Promptfoo, DeepEval, etc. for those, and pair them with `judgekit` for the reliability layer.

If your PR pushes us toward "more eval framework" or "more dashboard," it'll probably be declined. Issues first.

## Getting set up

```bash
git clone https://github.com/abdulmunimjemal/judgekit.git
cd judgekit
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip   # pip 25.1+ for --group
python -m pip install -e . --group dev
pre-commit install                    # optional: run lint hooks on commit
python -m pytest
```

With uv, `uv sync` does the same (it installs the `dev` dependency group).

Python 3.10+ required. Linux and macOS are tested on every supported Python; Windows is tested on one Python version.

The `dev` group already includes the optional `[report]` dependencies (plotly, jinja2).

## Quality bar (enforced in CI)

Before opening a PR:

```bash
python -m pytest --cov=judgekit --cov-fail-under=85
ruff check .
ruff format --check .
mypy --strict src/judgekit
python -m build && twine check --strict dist/*
```

All must pass; these are the exact commands CI runs. Warnings are errors in the test suite. CI runs the tests on Python 3.10 to 3.14 on Ubuntu and macOS, on Windows with Python 3.13, and once with the oldest dependency versions `pyproject.toml` allows. If your platform passes but the matrix fails, it's still a fail.

## What we'll review fast vs. slow

**Fast review (1-3 days):**
- Bug fixes with a regression test
- New statistical primitives that ship a reference-implementation equivalence test (sklearn / scipy / statsmodels / netcal)
- Documentation improvements
- Integration adapters for new eval platforms (Braintrust, Helicone, OpenLLMetry, etc.)

**Slow review or likely decline:**
- New eval-framework features that overlap with Promptfoo / DeepEval / etc.
- Dashboards beyond the existing HTML report
- Async refactors of the core (sync-only is a deliberate design choice for v1.x)
- Anything that changes the public API of v1.x without a deprecation cycle

## Adding a new statistical primitive

This is the most common contribution. Required pieces:

1. **A reference implementation**: what does scipy / sklearn / statsmodels / netcal / `krippendorff` do? Cite it in a comment.
2. **Three equivalence-test fixtures**: your implementation must match the reference to within `1e-9` on each. Tests live in `tests/test_<module>.py`.
3. **References in the docstring**: paper citation, primary use case, edge cases.
4. **An entry in CHANGELOG.md** under `## Unreleased`.

We will not merge a new calibrator or drift measure without these four.

## Style

- `ruff format` is the formatter. Run it. CI fails otherwise.
- `ruff check` rules are configured in `pyproject.toml`.
- Docstrings: short, with the "why" not the "what". Don't comment what `numpy.histogram` does; comment why you chose 10 bins.
- `from __future__ import annotations` at the top of every module; it keeps type hints lazy.
- Public API in `__all__`. New modules add their exports to `src/judgekit/__init__.py`.
- Tests use `numpy.random.default_rng(seed)` for any randomness. Seeded tests only.

## Commit messages

Conventional Commits format:

```
type(scope): short imperative subject

Optional body with the why.
```

Examples seen in `git log`:

- `feat(calibration): add Beta calibrator`
- `fix(drift): handle empty reference window`
- `docs: clarify refuse-by-default semantics`

`type` ∈ `feat | fix | docs | refactor | perf | test | chore | build | ci | revert`.

## Versioning

Semantic versioning. v1.x is API-stable: no breaking changes. Anything that would break a v1.0 user goes through a deprecation cycle and lands in v2.0 at earliest.

If you need to add a new primitive without breaking existing API, the recipe is: add a new optional field with a default, never reorder positional args, never change return types.

## License

Apache-2.0. By submitting a PR you agree to license your contribution under the same terms.

## Be honest in PR descriptions

If your fix is approximate, say so. If your benchmark is small, say so. If you're not sure your statistical primitive is correct, say so, we'll help. Don't oversell.

## Where to ask questions

GitHub Issues, for bugs, feature requests, design questions and "how do I use this". Please follow the [Code of Conduct](CODE_OF_CONDUCT.md). Security issues go through [SECURITY.md](SECURITY.md), not public issues.
