"""Run the code blocks of one integration guide that are marked as tested.

Usage (run it with the Python of a venv that has the tool and judgekit):

    python check_snippets.py ../deepeval.md --setup replay/deepeval.py \
        --exported judge_scores.jsonl

A block counts as tested when the nearest non-blank line above its opening
fence starts with "Tested with". Blocks run in order inside a fresh temporary
directory that holds gate.py and the fixture JSONL files:

- python blocks run with exec() in one shared namespace, after the --setup
  file (which replays the fixture scores through the real tool, offline);
- a python block whose first line is "# file: NAME" is written to NAME;
- bash blocks run with `bash -eu`, with this Python's bin dir first on PATH.

Files named with --exported are NOT copied in: the snippets must produce
them. At the end, every (judge score, human label) pair joined on `item` must
match the fixture pairs, which proves the export round-tripped.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FENCE = re.compile(r"^```(\w+)\s*$")


def tested_blocks(page: Path) -> list[tuple[str, str]]:
    lines = page.read_text(encoding="utf-8").splitlines()
    blocks: list[tuple[str, str]] = []
    i = 0
    while i < len(lines):
        match = FENCE.match(lines[i])
        if not match:
            i += 1
            continue
        lang = match.group(1)
        end = i + 1
        while not lines[end].startswith("```"):
            end += 1
        prev = i - 1
        while prev >= 0 and not lines[prev].strip():
            prev -= 1
        if prev >= 0 and lines[prev].lstrip("*_ ").startswith("Tested with"):
            blocks.append((lang, "\n".join(lines[i + 1 : end]) + "\n"))
        i = end + 1
    return blocks


def read_jsonl(path: Path, field: str) -> dict[str, float]:
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return {str(r["item"]): float(r[field]) for r in rows}


def pairs(scores_path: Path, labels_path: Path) -> list[tuple[float, float]]:
    scores = read_jsonl(scores_path, "score")
    labels = read_jsonl(labels_path, "label")
    return sorted((round(scores[k], 6), labels[k]) for k in scores.keys() & labels.keys())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("page")
    parser.add_argument("--setup")
    parser.add_argument("--exported", nargs="*", default=[])
    args = parser.parse_args()

    setup = Path(args.setup).resolve() if args.setup else None
    blocks = tested_blocks(Path(args.page))
    if not blocks:
        print(f"{args.page}: no tested blocks", file=sys.stderr)
        return 1
    work = Path(tempfile.mkdtemp(prefix="judgekit-snippets-"))
    shutil.copy(HERE.parent / "gate.py", work)
    for f in HERE.glob("*.jsonl"):
        if f.name not in args.exported:
            shutil.copy(f, work)
    env = dict(os.environ)
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env['PATH']}"
    env["JUDGEKIT_FIXTURES"] = str(HERE)
    os.environ.update(env)
    os.chdir(work)
    sys.path.insert(0, str(work))

    namespace: dict[str, object] = {"__name__": "__snippet__", "FIXTURES": HERE}
    if setup is not None:
        sys.path.insert(0, str(setup.parent))
        exec(compile(setup.read_text(), str(setup), "exec"), namespace)
    for n, (lang, code) in enumerate(blocks, start=1):
        print(f"--- block {n} ({lang})", flush=True)
        first = code.splitlines()[0] if code.strip() else ""
        if lang == "python" and first.startswith("# file: "):
            Path(first.removeprefix("# file: ").strip()).write_text(code)
        elif lang == "python":
            exec(compile(code, f"{args.page}:block{n}", "exec"), namespace)
        elif lang == "bash":
            subprocess.run(["bash", "-euc", code], check=True, env=env)
        else:
            raise SystemExit(f"block {n}: cannot run language {lang!r}")

    got = pairs(work / "judge_scores.jsonl", work / "human_labels.jsonl")
    want = pairs(HERE / "judge_scores.jsonl", HERE / "human_labels.jsonl")
    if got != want:
        print(f"export mismatch: {len(got)} pairs vs {len(want)} expected", file=sys.stderr)
        return 1
    print(f"OK {args.page}: {len(blocks)} blocks, {len(got)} (score, label) pairs match")
    shutil.rmtree(work)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
