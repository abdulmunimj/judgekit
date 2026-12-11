"""Calibrate GPT-4-as-a-judge against MT-Bench expert votes, then catch a judge change.

Real data, no API calls: every judge score below is a judgment GPT-4 actually
produced for the MT-Bench paper (Zheng et al. 2023), and every label is a vote
by a human expert. Run ``download_data.py`` first.

The story, in four steps:

1. Raw judge vs humans. GPT-4 graded each answer 1 to 10 ("single-answer
   grading"). We turn the two grades of a pair into a raw score for "the
   expert prefers answer A" and measure agreement and calibration error.
2. Calibrate. ``JudgeHarness`` fits a calibrator on half the questions and
   ``evaluate()`` scores the other half. Held-out calibration error drops and
   per-model win rates move toward what the experts actually voted.
3. The judge changes. Someone switches the judge prompt to pairwise
   comparison (same GPT-4, same answers, real recorded verdicts). The score
   distribution moves and ``DriftMonitor`` flags it.
4. Strict mode refuses. ``evaluate()`` raises ``CalibrationStaleError``
   instead of publishing numbers from a calibration that no longer applies.

Usage::

    python examples/mt_bench_calibration/download_data.py
    python examples/mt_bench_calibration/run_example.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from judgekit import (
    CalibrationSet,
    CalibrationStaleError,
    DriftMonitor,
    JudgeHarness,
    JudgeOutput,
    LabeledExample,
    bootstrap_ci,
    cohens_kappa,
    expected_calibration_error,
    ks_test,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
SEED = 0  # fixes the question split and every bootstrap
N_BINS = 10  # bins for expected calibration error


# --------------------------------------------------------------------------- data


@dataclass(frozen=True)
class Vote:
    """One expert's preference between two models' answers to one question turn."""

    key: str
    question_id: int
    turn: int
    model_a: str
    model_b: str
    label: float  # 1.0 if the expert preferred answer A, 0.0 if answer B


def read_jsonl(name: str) -> list[dict[str, Any]]:
    path = DATA_DIR / name
    if not path.exists():
        sys.exit(
            f"Missing {path}.\n"
            "Download the MT-Bench data first (no account or API key needed):\n"
            "    python examples/mt_bench_calibration/download_data.py"
        )
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_data() -> tuple[
    list[Vote], dict[tuple[int, str, int], float], dict[tuple[Any, ...], float]
]:
    # GPT-4 single-answer grades, keyed by (question, model, turn). A grade of
    # -1 means GPT-4's output could not be parsed; those answers are skipped.
    grades = {
        (r["question_id"], r["model"], r["turn"]): float(r["score"])
        for r in read_jsonl("gpt4_single.jsonl")
        if r["score"] >= 0
    }

    # GPT-4 pairwise verdicts. FastChat asks GPT-4 twice with the answers in
    # both orders; "tie (inconsistent)" means the verdict flipped with the order.
    verdict_score = {"model_a": 1.0, "model_b": 0.0}
    pairwise: dict[tuple[Any, ...], float] = {}
    for r in read_jsonl("gpt4_pair.jsonl"):
        s = verdict_score.get(r["winner"], 0.5)
        pairwise[(r["question_id"], r["turn"], r["model_a"], r["model_b"])] = s
        pairwise[(r["question_id"], r["turn"], r["model_b"], r["model_a"])] = 1.0 - s

    votes: list[Vote] = []
    for i, r in enumerate(read_jsonl("human.jsonl")):
        if r["winner"] not in verdict_score:
            continue  # expert called a tie: no binary label
        q, t, a, b = r["question_id"], r["turn"], r["model_a"], r["model_b"]
        if (q, a, t) not in grades or (q, b, t) not in grades:
            continue  # no GPT-4 grade for one of the answers (see README)
        label = 1.0 if r["winner"] == "model_a" else 0.0
        votes.append(Vote(f"q{q}-t{t}-{a}-vs-{b}-#{i}", q, t, a, b, label))
    return votes, grades, pairwise


# -------------------------------------------------------------------------- judge


class RecordedGPT4Judge:
    """Replays GPT-4's recorded MT-Bench judgments as a judgekit ``Judge``.

    ``prompt="single"`` grades each answer alone on a 1-10 scale; the raw score
    is ``0.5 + (grade_A - grade_B) / 18``, which lies in [0, 1] and is 0.5 when
    the grades tie. ``prompt="pairwise"`` shows GPT-4 both answers and asks
    which is better: 1.0 for A, 0.0 for B, 0.5 for a tie.
    """

    def __init__(
        self,
        votes: list[Vote],
        grades: dict[tuple[int, str, int], float],
        pairwise: dict[tuple[Any, ...], float],
    ) -> None:
        self.prompt = "single"
        self._votes = {v.key: v for v in votes}
        self._grades = grades
        self._pairwise = pairwise

    def __call__(self, item: str) -> JudgeOutput:
        v = self._votes[item]
        if self.prompt == "single":
            diff = (
                self._grades[(v.question_id, v.model_a, v.turn)]
                - self._grades[(v.question_id, v.model_b, v.turn)]
            )
            return JudgeOutput(score=0.5 + diff / 18.0)
        return JudgeOutput(score=self._pairwise[(v.question_id, v.turn, v.model_a, v.model_b)])


# ------------------------------------------------------------------------ metrics


def win_rates(votes: list[Vote], probs: np.ndarray, model: str) -> np.ndarray:
    """Per-vote probability that ``model`` wins, for the votes it appears in."""
    return np.array(
        [
            p if v.model_a == model else 1.0 - p
            for v, p in zip(votes, probs, strict=True)
            if model in (v.model_a, v.model_b)
        ]
    )


# --------------------------------------------------------------------------- main


def main() -> None:
    votes, grades, pairwise = load_data()
    judge = RecordedGPT4Judge(votes, grades, pairwise)
    rng = np.random.default_rng(SEED)

    questions = np.array(sorted({v.question_id for v in votes}))
    rng.shuffle(questions)
    calib_q = set(questions[: len(questions) // 2].tolist())
    calib = [v for v in votes if v.question_id in calib_q]
    held = [v for v in votes if v.question_id not in calib_q]
    y_calib = np.array([v.label for v in calib])
    y_held = np.array([v.label for v in held])
    models = sorted({v.model_a for v in votes} | {v.model_b for v in votes})

    print("judgekit on MT-Bench: GPT-4 as a judge vs expert votes")
    print(
        f"{len(votes)} expert votes (ties dropped), {len(questions)} questions, "
        f"{len(models)} models: {', '.join(models)}"
    )
    print(
        f"Split by question (seed {SEED}): calibration {len(calib)} votes, "
        f"held-out {len(held)} votes"
    )

    # 1. Raw judge vs humans ------------------------------------------------
    print("\n1. Raw judge vs human experts (single-answer grading prompt)")
    raw_all = np.array([judge(v.key).score for v in votes])
    y_all = np.array([v.label for v in votes])
    decided = raw_all != 0.5
    judge_side = (raw_all[decided] > 0.5).astype(int)
    human_side = y_all[decided].astype(int)
    print(
        f"   agreement with the expert: {np.mean(judge_side == human_side):.1%} "
        f"of votes where GPT-4's grades differ ({np.mean(~decided):.1%} are equal grades)"
    )
    print(f"   Cohen's kappa on those votes: {cohens_kappa(judge_side, human_side):.3f}")
    raw_calib = np.array([judge(v.key).score for v in calib])
    raw_held = np.array([judge(v.key).score for v in held])
    ece_raw_calib = expected_calibration_error(raw_calib, y_calib)
    ece_raw_held = expected_calibration_error(raw_held, y_held)
    print(
        f"   ECE of raw scores: calibration split {ece_raw_calib:.3f}, held-out {ece_raw_held:.3f}"
    )

    # 2. Calibrate, then evaluate the held-out questions ---------------------
    print("\n2. Fit JudgeHarness on the calibration split, evaluate held-out questions")
    calset = CalibrationSet(examples=[LabeledExample(item=v.key, label=v.label) for v in calib])
    harness = JudgeHarness(judge, calset, strict=True).fit()
    result = harness.evaluate([v.key for v in held], rng=np.random.default_rng(SEED))
    lo, hi = result.confidence_interval
    print(
        f"   drift check: {result.drift.verdict} "
        f"(PSI {result.drift.psi:.3f}, fail threshold {harness.psi_fail})"
    )
    print(
        f"   mean P(expert prefers answer A): {result.point_estimate:.3f} "
        f"95% CI [{lo:.3f}, {hi:.3f}]; experts actually: {y_held.mean():.3f}"
    )
    ece_cal_held = expected_calibration_error(result.calibrated_scores, y_held)
    print(f"   held-out ECE: raw {ece_raw_held:.3f} -> calibrated {ece_cal_held:.3f}")
    print("   win rate on held-out questions (share of expert votes each model wins):")
    print(f"     {'model':<15}{'raw judge':>11}{'calibrated':>12}{'95% CI':>18}{'experts':>10}")
    for m in models:
        raw_m = win_rates(held, result.raw_scores, m)
        cal_m = win_rates(held, result.calibrated_scores, m)
        human_m = win_rates(held, y_held, m)
        point, ci_lo, ci_hi = bootstrap_ci(cal_m, rng=np.random.default_rng(SEED))
        print(
            f"     {m:<15}{raw_m.mean():>11.3f}{point:>12.3f}"
            f"{f'[{ci_lo:.3f}, {ci_hi:.3f}]':>18}{human_m.mean():>10.3f}"
        )

    # 3. The judge prompt changes ---------------------------------------------
    print("\n3. The judge prompt changes: single-answer grading -> pairwise comparison")
    judge.prompt = "pairwise"
    new_held = np.array([judge(v.key).score for v in held])
    # Same reference and PSI thresholds as the harness uses internally.
    monitor = DriftMonitor(raw_calib)
    for name, scores in (("same prompt", raw_held), ("new prompt", new_held)):
        status = monitor.check(scores)
        ks_stat, _ = ks_test(raw_calib, scores)
        print(
            f"   {name + ',':<12} held-out questions: {status.verdict:<8}"
            f" PSI {status.psi:7.3f}   largest CDF gap (KS) {ks_stat:.3f}"
        )
    stale = harness.calibrator.predict(new_held)
    print(
        "   if we ignored it: held-out ECE with the old calibrator on new scores "
        f"is {expected_calibration_error(stale, y_held):.3f} (was {ece_cal_held:.3f})"
    )

    # 4. Strict mode refuses ---------------------------------------------------
    print("\n4. harness.evaluate() in strict mode after the prompt change")
    try:
        harness.evaluate([v.key for v in held], rng=np.random.default_rng(SEED))
    except CalibrationStaleError as err:
        print(f"   CalibrationStaleError: {err}")
        print("   Nothing is published until the judge is re-calibrated on fresh human labels.")
    else:
        sys.exit("expected CalibrationStaleError after the prompt change")


if __name__ == "__main__":
    main()
