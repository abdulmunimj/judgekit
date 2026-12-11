"""Download the MT-Bench human and GPT-4 judgments used by run_example.py.

Standard library only. No account or API key needed. Files land in
``data/`` next to this script, which is gitignored.

Sources (see README.md for licences and citation):

- Human expert votes and GPT-4 pairwise verdicts: the ``human`` and
  ``gpt4_pair`` splits of the Hugging Face dataset
  ``lmsys/mt_bench_human_judgments`` (CC-BY-4.0), fetched as JSON through
  the public Hugging Face dataset viewer API. Only the columns this example
  needs are kept (the full conversations are dropped).
- GPT-4 single-answer grades (1 to 10): ``gpt-4_single.jsonl`` from the
  ``lmsys/mt-bench`` Hugging Face Space, pinned to a commit and checked
  against its SHA-256. This is the same file FastChat's
  ``download_mt_bench_pregenerated.py`` fetches.

Usage::

    python examples/mt_bench_calibration/download_data.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"

# Hugging Face sits behind a CDN that may reject the default urllib agent.
HEADERS = {"User-Agent": "judgekit-example/1.0 (+https://github.com/abdulmunimjemal/judgekit)"}

DATASET = "lmsys/mt_bench_human_judgments"
VIEWER_ROWS = "https://datasets-server.huggingface.co/rows"
PAGE = 100  # the dataset viewer API returns at most 100 rows per request
PAUSE = 0.5  # seconds between pages, to stay under the API's rate limit
SPLITS = {"human": 3355, "gpt4_pair": 2400}  # expected row counts
VOTE_COLUMNS = ("question_id", "model_a", "model_b", "winner", "judge", "turn")

SPACE_COMMIT = "a4b674ca573c24143824ac7f60d9173e7081e37d"
SINGLE_URL = (
    f"https://huggingface.co/spaces/lmsys/mt-bench/resolve/{SPACE_COMMIT}"
    "/data/mt_bench/model_judgment/gpt-4_single.jsonl"
)
SINGLE_SHA256 = "76c55033c6b2b1cc3f62513458f84748a23352495fd42b1062a7401de5ff9bd9"
SINGLE_COLUMNS = ("question_id", "model", "turn", "score", "judge")


def _get(url: str, *, attempts: int = 7) -> bytes:
    """GET with exponential backoff (the viewer API rate-limits bursts with HTTP 429)."""
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=60) as response:
                body: bytes = response.read()
                return body
        except OSError as exc:  # URLError and HTTPError are OSError subclasses
            if attempt == attempts - 1:
                raise
            wait = 2.0**attempt
            if isinstance(exc, urllib.error.HTTPError):
                retry_after = exc.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    wait = max(wait, float(retry_after))
            print(f"\n  retrying in {wait:.0f}s after: {exc}", file=sys.stderr)
            time.sleep(wait)
    raise AssertionError("unreachable")


def download_split(split: str, expected: int) -> Path:
    out = DATA_DIR / f"{split}.jsonl"
    if out.exists():
        print(f"  {split}: already downloaded")
        return out
    rows: list[dict[str, object]] = []
    for offset in range(0, expected, PAGE):
        query = urllib.parse.urlencode(
            {
                "dataset": DATASET,
                "config": "default",
                "split": split,
                "offset": offset,
                "length": PAGE,
            }
        )
        page = json.loads(_get(f"{VIEWER_ROWS}?{query}"))
        for item in page["rows"]:
            row = item["row"]
            rows.append({key: row[key] for key in VOTE_COLUMNS})
        print(f"  {split}: {len(rows)}/{expected}", end="\r", flush=True)
        time.sleep(PAUSE)
    print()
    if len(rows) != expected:
        raise SystemExit(f"{split}: expected {expected} rows, got {len(rows)}")
    # Write to a temporary name first so an interrupted run is never mistaken
    # for a finished download.
    tmp = out.with_suffix(".part")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(out)
    return out


def download_single() -> Path:
    out = DATA_DIR / "gpt4_single.jsonl"
    if out.exists():
        print("  gpt4_single: already downloaded")
        return out
    print("  gpt-4_single.jsonl (about 20 MB)")
    body = _get(SINGLE_URL)
    digest = hashlib.sha256(body).hexdigest()
    if digest != SINGLE_SHA256:
        raise SystemExit(f"gpt-4_single.jsonl: SHA-256 mismatch ({digest})")
    lines = []
    for line in body.decode("utf-8").splitlines():
        record = json.loads(line)
        lines.append(json.dumps({key: record[key] for key in SINGLE_COLUMNS}) + "\n")
    tmp = out.with_suffix(".part")
    tmp.write_text("".join(lines), encoding="utf-8")
    tmp.replace(out)
    return out


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading into {DATA_DIR}")
    for split, expected in SPLITS.items():
        download_split(split, expected)
    download_single()
    print("Done. Now run: python examples/mt_bench_calibration/run_example.py")


if __name__ == "__main__":
    main()
