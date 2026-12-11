"""Replay the fixture through a real, local Braintrust Eval() run.

`no_send_logs=True` keeps the run local (no API key, nothing uploaded). The
scorer returns an autoevals `Score` named "Factuality" holding the fixture
score instead of calling an LLM. Defines `result`.
"""

import contextlib
import io

from _common import LABELS, SCORES
from autoevals import Score
from braintrust import Eval


def replay_factuality(input, output, expected, metadata):  # type: ignore[no-untyped-def]
    return Score(name="Factuality", score=SCORES[metadata["id"]])


rows = [
    {
        "input": f"question {item}",
        "expected": "ref",
        "metadata": {"id": item, "human_label": LABELS[item]},
    }
    for item in SCORES
]
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    result = Eval(
        "judgekit-replay",
        data=lambda: rows,
        task=lambda input: "answer",
        scores=[replay_factuality],
        no_send_logs=True,
    )
