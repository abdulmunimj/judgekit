"""Replay the fixture scores through a real `promptfoo eval`, offline.

Uses the `echo` provider and a javascript assertion named `correctness` that
returns the fixture score, in place of an `llm-rubric` assertion. Writes
results.json into the working directory. Needs PROMPTFOO_BIN (path to the
promptfoo executable, e.g. node_modules/.bin/promptfoo).
"""

import json
import os
import subprocess

from _common import SCORES

tests = [
    {"vars": {"id": item, "answer": "answer", "replay_score": s}} for item, s in SCORES.items()
]
config = {
    "prompts": ["{{answer}}"],
    "providers": ["echo"],
    "tests": tests,
    "defaultTest": {
        "assert": [
            {
                "type": "javascript",
                "metric": "correctness",
                "value": "({ pass: true, score: Number(context.vars.replay_score), reason: 'replay' })",
            }
        ]
    },
}
with open("promptfooconfig.json", "w") as fh:
    json.dump(config, fh)
env = {
    **os.environ,
    "PROMPTFOO_DISABLE_TELEMETRY": "1",
    "PROMPTFOO_DISABLE_UPDATE": "1",
    "PROMPTFOO_DISABLE_SHARING": "1",
}
subprocess.run(
    [
        os.environ["PROMPTFOO_BIN"],
        "eval",
        "-c",
        "promptfooconfig.json",
        "-o",
        "results.json",
        "--no-cache",
        "--no-write",
    ],
    check=True,
    env=env,
    stdout=subprocess.DEVNULL,
)
