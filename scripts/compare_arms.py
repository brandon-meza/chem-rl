"""Paired comparisons between arms, from the score files. No GPU and no generation.

Every comparison is paired on the same questions, and the script **asserts** the two arms were scored on
the same questions in the same order before it subtracts anything - comparing arms on different questions
is on the protocol's list of things that would make the result invalid, so it is checked rather than
assumed.

A difference whose confidence interval crosses zero is reported as "no difference measured". That is the
wording used in the README too; a CI crossing zero is never written up as a gain.

    python scripts/compare_arms.py [--split validation]

Writes results/comparisons_<split>.json.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chem_rl import metrics as M         # noqa: E402

# (arm, reference, what the comparison is for)
PAIRS = [
    ("sft", "base", "did training on its own correct replies help at all?"),
    ("grpo_verified", "base", "did GRPO with a verified reward help at all?"),
    ("grpo_verified", "sft", "THE QUESTION: is GRPO better than SFT on the same verified signal?"),
    ("grpo_random", "base", "CONTROL: a reward independent of the reply should not help"),
    ("grpo_format_only", "base", "CONTROL: paying only for the answer line should not teach chemistry"),
    ("grpo_verified", "grpo_random", "is the verified gain bigger than the spurious-reward gain?"),
]


def load(split: str, arm: str) -> dict | None:
    path = ROOT / "results" / f"score_{arm}_{split}.json"
    return json.loads(path.read_text()) if path.exists() else None


def paired(arm_result: dict, ref_result: dict, arm: str, ref: str, purpose: str) -> dict:
    """One paired comparison. Refuses to subtract scores that came from different questions."""
    if arm_result["question_ids"] != ref_result["question_ids"]:
        raise SystemExit(f"{arm} and {ref} were not scored on the same questions: refusing to "
                         f"compare them (docs/PROTOCOL.md: comparing arms on different questions "
                         f"invalidates the result)")
    diff = M.paired_difference(arm_result["per_question_correct"], ref_result["per_question_correct"])
    return {
        "purpose": purpose, "arm": arm, "reference": ref,
        "arm_pass@1": arm_result["overall"]["pass@1"],
        "reference_pass@1": ref_result["overall"]["pass@1"],
        "difference": round(diff["mean"], 4),
        "ci_low": round(diff["ci_low"], 4), "ci_high": round(diff["ci_high"], 4),
        "crosses_zero": diff["crosses_zero"],
        "verdict": ("no difference measured" if diff["crosses_zero"]
                    else ("the arm scores higher" if diff["mean"] > 0 else "the arm scores lower")),
        "n_questions": diff["n_questions"], "resamples": diff["resamples"],
    }


def main(split: str) -> None:
    scored = {arm: s for arm in {a for pair in PAIRS for a in pair[:2]} if (s := load(split, arm))}
    missing = sorted({a for pair in PAIRS for a in pair[:2]} - set(scored))
    out: dict = {"split": split, "arms_scored": sorted(scored),
                 "arms_not_scored_yet": missing,
                 "pairing_rule": "paired on the same questions in the same order; the script asserts it",
                 "reading": "crosses_zero true means no difference was measured, and it is reported as "
                            "that, not as a gain",
                 "per_arm": {}, "comparisons": {}, "skipped": {}}

    for arm, s in sorted(scored.items()):
        o = s["result"]["overall"]
        out["per_arm"][arm] = {
            "what_this_arm_is": s["what_this_arm_is"], "is_a_control": s["is_a_control"],
            "pass@1": o["pass@1"], "ci_low": o["ci_low"], "ci_high": o["ci_high"],
            "guessing_baseline": o["guessing_baseline"],
            # Two different claims, kept apart on purpose (docs/PROTOCOL.md change log).
            "beats_guessing_baseline_point_estimate": o["pass@1"] > o["guessing_baseline"],
            "ci_above_guessing_baseline": o["ci_low"] > o["guessing_baseline"],
            "share_with_an_answer_line": o["share_with_an_answer_line"],
            "by_task": {t: {"pass@1": v["pass@1"], "ci_low": v["ci_low"], "ci_high": v["ci_high"],
                            "guessing_baseline": v["guessing_baseline"]}
                        for t, v in s["result"]["by_task"].items()},
        }

    for arm, ref, purpose in PAIRS:
        if arm not in scored or ref not in scored:
            out["skipped"][f"{arm}_vs_{ref}"] = "one of the two arms is not scored yet"
            continue
        out["comparisons"][f"{arm}_vs_{ref}"] = paired(
            scored[arm]["result"], scored[ref]["result"], arm, ref, purpose)

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"comparisons_{split}.json").write_text(json.dumps(out, indent=2) + "\n")
    for name, c in out["comparisons"].items():
        print(f"{name}: {c['difference']:+.4f} [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]  "
              f"{c['verdict']}")
    if missing:
        print("not scored yet:", ", ".join(missing))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=("validation", "test"), default="validation")
    main(p.parse_args().split)
