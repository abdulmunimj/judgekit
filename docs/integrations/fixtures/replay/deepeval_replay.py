"""Replay the fixture scores through a real DeepEval evaluate() run, offline.

ReplayMetric stands in for GEval: same name, but it returns the fixture
score for the test case instead of calling an LLM. Defines `result`.
"""

import os

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")

from _common import SCORES
from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig, DisplayConfig
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase


class ReplayMetric(BaseMetric):
    def __init__(self) -> None:
        self.threshold = 0.5

    def measure(self, test_case, *args, **kwargs):  # type: ignore[no-untyped-def]
        self.score = SCORES[test_case.name]
        self.success = self.score >= self.threshold
        self.reason = "replayed fixture score"
        return self.score

    async def a_measure(self, test_case, *args, **kwargs):  # type: ignore[no-untyped-def]
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)

    @property
    def __name__(self) -> str:
        return "Correctness [GEval]"


test_cases = [
    LLMTestCase(name=item, input=f"question {item}", actual_output="answer", expected_output="ref")
    for item in SCORES
]
result = evaluate(
    test_cases,
    [ReplayMetric()],
    display_config=DisplayConfig(show_indicator=False, print_results=False),
    async_config=AsyncConfig(run_async=False),
)
