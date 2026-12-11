"""Replay the fixture scores through a real Inspect AI eval, offline.

The solver runs on `mockllm/model`; the scorer is registered under the name
`model_graded_qa` and returns the fixture score instead of calling a grader
model. Human labels ride along in Sample.metadata. Defines `log_path`.
"""

from _common import LABELS, SCORES
from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import TaskState, generate


@scorer(metrics=[mean()], name="model_graded_qa")
def replay_scorer():  # type: ignore[no-untyped-def]
    async def score(state: TaskState, target: Target) -> Score:
        return Score(value=SCORES[str(state.sample_id)])

    return score


dataset = [
    Sample(id=item, input=f"question {item}", target="ref", metadata={"human_label": LABELS[item]})
    for item in SCORES
]
task = Task(dataset=dataset, solver=generate(), scorer=replay_scorer())
(log,) = eval(task, model="mockllm/model", log_dir="logs", display="none")
log_path = log.location
