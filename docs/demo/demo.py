"""Setup for the README demo GIF (see demo.tape).

A deterministic stand-in for an LLM judge plus human labels, so the recording
runs the real judgekit package without any API calls:

- ``judge``: scores an answer in [0, 1]. Like many LLM judges it is
  overconfident: its scores are pushed toward 0 and 1 compared with how often
  humans actually approve. Set ``judge.model = "judge-v2"`` to simulate an
  upstream model update that scores everything higher (a monotone shift plus
  noise).
- ``labelled``: 300 answers with human pass/fail labels (the calibration set).
- ``items``: 500 new answers to evaluate.
- ``rng``: a seeded generator for the bootstrap confidence interval.

Try it yourself from the repository root::

    PYTHONPATH=docs/demo python
    >>> from judgekit import JudgeHarness
    >>> from demo import judge, labelled, items, rng
    >>> harness = JudgeHarness(judge, labelled).fit()
    >>> harness.evaluate(items, rng=rng)
"""

from __future__ import annotations

import numpy as np

from judgekit import CalibrationSet, JudgeOutput, LabeledExample

_gen = np.random.default_rng(7)
_N_LABELLED, _N_ITEMS = 300, 500
_quality = _gen.uniform(-2.0, 3.0, size=_N_LABELLED + _N_ITEMS)  # hidden answer quality
_human = _gen.random(_quality.size) < 1.0 / (1.0 + np.exp(-_quality))  # human verdicts
_noise = {
    "judge-v1": _gen.normal(0.0, 0.4, _quality.size),
    "judge-v2": _gen.normal(0.0, 0.4, _quality.size),
}
_names = [f"answer-{i:04d}" for i in range(_quality.size)]
_index = {name: i for i, name in enumerate(_names)}


class Judge:
    """Deterministic stand-in for an LLM judge: answer id -> raw score."""

    def __init__(self) -> None:
        self.model = "judge-v1"

    def __call__(self, item: str) -> JudgeOutput:
        i = _index[item]
        shift = 2.0 if self.model == "judge-v2" else 0.0  # the new model grades more leniently
        logit = 2.0 * _quality[i] + _noise[self.model][i] + shift  # overconfident
        return JudgeOutput(score=float(1.0 / (1.0 + np.exp(-logit))))


judge = Judge()
labelled = CalibrationSet(
    examples=[LabeledExample(item=_names[i], label=float(_human[i])) for i in range(_N_LABELLED)]
)
items = _names[_N_LABELLED:]
rng = np.random.default_rng(0)
