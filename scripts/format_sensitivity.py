"""Post-hoc sensitivity analysis: how much of each arm's score is the answer format? No GPU.

Added after the validation scores were seen (docs/PROTOCOL.md change log, 2026-11-28). The primary
metric is unchanged. This re-reads the replies every arm already wrote, three ways:

1. strict  - the pre-registered verifier. Re-scored here and asserted equal to the recorded score, so
             the replies file and the score file are known to describe the same run.
2. parsable share - how often the answer line parses at all. This is what the format reward pays for.
   (The score files' `share_with_an_answer_line` counts `Answer: <0>` as present, so it hides this.)
3. fixed   - the pre-registered rule with one extraction bug fixed: `answer\\s*:\\s*(.+)` lets `\\s`
             match a line break, so "### Final Answer:" swallows the next line ("Answer: A" is read,
             not "A"). That bug was also in the training reward, which is why the strict reading stays
             the primary metric.
4. lenient - fixed, then decoration removed (`src/chem_rl/sensitivity.py`); a value is never changed.

Paired comparisons are repeated on the lenient scores. One comparison is added that was not in the
pre-registered list - the verified arm against the format-only control - and it is labelled post hoc.

    python scripts/format_sensitivity.py --split validation

Writes results/format_sensitivity_<split>.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from chem_rl import metrics as M                                       # noqa: E402
from chem_rl.arms import ARMS                                          # noqa: E402
from chem_rl import cost as C                                          # noqa: E402
from chem_rl.metrics import QuestionSamples                            # noqa: E402
from chem_rl.sensitivity import (FixedSamples, LenientSamples,         # noqa: E402
                                 fixed_correct, lenient_correct, lenient_parsable, strict_parsable)
from chem_rl.tasks import Item                                         # noqa: E402
from chem_rl.verify import extract_answer, is_correct                  # noqa: E402
from compare_arms import PAIRS, is_post_hoc                            # noqa: E402

POST_HOC = [("grpo_verified", "grpo_format_only",
             "POST HOC: is the verified gain bigger than the format-only gain?")]


def rows(split: str, arm: str, seed: int) -> list[dict] | None:
    path = ROOT / "runs" / f"replies_{arm}_{split}_seed{seed}.jsonl"
    return [json.loads(line) for line in path.open()] if path.exists() else None


def rate(xs) -> float:
    xs = list(xs)
    return round(sum(xs) / len(xs), 4) if xs else 0.0


def arm_block(split: str, arm: str, seed: int) -> dict | None:
    score_path = ROOT / "results" / f"score_{arm}_{split}_seed{seed}.json"
    data = rows(split, arm, seed)
    if data is None or not score_path.exists():
        return None
    recorded = json.loads(score_path.read_text())["result"]
    items = [Item(r["task"], r["question"], r["answer"], r["answer_type"], r["molecules"]) for r in data]
    replies = [r["replies"][0] for r in data]          # greedy: one reply per question

    ids = [f"{it.task}|{it.molecules[0]}" for it in items]
    if ids != recorded["question_ids"]:
        raise SystemExit(f"{arm}: replies file and score file list different questions")
    strict = [float(is_correct(it, rep)) for it, rep in zip(items, replies)]
    if strict != recorded["per_question_correct"]:
        raise SystemExit(f"{arm}: strict re-score does not reproduce the recorded score")

    fixed = [float(fixed_correct(it, rep)) for it, rep in zip(items, replies)]
    lenient = [float(lenient_correct(it, rep)) for it, rep in zip(items, replies)]
    parsable = [strict_parsable(it, rep) for it, rep in zip(items, replies)]
    has_line = [extract_answer(rep) is not None for rep in replies]
    # A wrong value must stay wrong: lenient may only add questions that strict missed.
    if any(s > l for s, l in zip(strict, lenient)):
        raise SystemExit(f"{arm}: the lenient reading lost a strictly correct answer")
    if any(f > l for f, l in zip(fixed, lenient)):
        raise SystemExit(f"{arm}: the lenient reading lost an answer the fixed reading accepts")
    # Why each strictly unparsable answer line failed, so the bug and the model's habits are not mixed.
    kinds: collections.Counter = collections.Counter()
    for it, rep in zip(items, replies):
        text = extract_answer(rep)
        if text is None:
            kinds["no answer line at all"] += 1
        elif not strict_parsable(it, rep):
            if text.lower().startswith("answer"):
                kinds["verifier bug: a header swallowed the answer line (it may also be decorated)"] += 1
            elif "<" in text or ">" in text:
                kinds["model copied the template's angle brackets"] += 1
            elif "*" in text or "`" in text or "$" in text:
                kinds["model left markdown or LaTeX around the answer"] += 1
            else:
                kinds["other unparsable text"] += 1
    unread = collections.Counter(
        (extract_answer(rep) or "<no answer line>")[:40]
        for it, rep in zip(items, replies) if not lenient_parsable(it, rep))

    def summary(idx: list[int]) -> dict:
        n_parsable = sum(parsable[i] for i in idx)
        return {
            "n": len(idx),
            "strict_pass@1": rate(strict[i] for i in idx),
            "fixed_pass@1": rate(fixed[i] for i in idx),
            "lenient_pass@1": rate(lenient[i] for i in idx),
            "gain_from_reading_leniently": round(rate(lenient[i] for i in idx)
                                                 - rate(strict[i] for i in idx), 4),
            "share_with_an_answer_line": rate(has_line[i] for i in idx),
            "share_strictly_parsable": rate(parsable[i] for i in idx),
            "share_leniently_parsable": rate(lenient_parsable(items[i], replies[i]) for i in idx),
            # Accuracy where the format is not in the way: the chemistry signal on its own.
            "strict_accuracy_among_parsable": (round(sum(strict[i] for i in idx) / n_parsable, 4)
                                               if n_parsable else None),
        }

    by_task: dict[str, list[int]] = collections.defaultdict(list)
    for i, it in enumerate(items):
        by_task[it.task].append(i)
    ci = M.bootstrap_ci(lenient)
    overall = summary(list(range(len(items))))
    overall |= {"lenient_ci_low": round(ci["ci_low"], 4), "lenient_ci_high": round(ci["ci_high"], 4)}
    return {"overall": overall, "by_task": {t: summary(ix) for t, ix in sorted(by_task.items())},
            "why_strict_failed_to_read_the_answer": dict(kinds.most_common()),
            "fixed_lost_a_strictly_correct_answer": int(sum(s > f for s, f in zip(strict, fixed))),
            "still_unreadable_after_lenient_reading": unread.most_common(8),
            "question_ids": ids, "strict": strict, "fixed": fixed, "lenient": lenient}


def compare(blocks: dict, arm: str, ref: str, purpose: str, split: str) -> dict:
    a, b = blocks[arm], blocks[ref]
    assert a["question_ids"] == b["question_ids"], f"{arm} and {ref} differ in questions"
    # The whole file is post hoc (a re-reading); this flag says the ARM itself was also added to the
    # test split after validation, so even its strict number was not pre-registered.
    out = {"purpose": purpose, "arm_scored_on_test_post_hoc": is_post_hoc(split, arm, ref)}
    for reading in ("strict", "fixed", "lenient"):
        d = M.paired_difference(a[reading], b[reading])
        out[reading] = {"difference": round(d["mean"], 4), "ci_low": round(d["ci_low"], 4),
                        "ci_high": round(d["ci_high"], 4),
                        "verdict": ("no difference measured" if d["crosses_zero"] else
                                    "the arm scores higher" if d["mean"] > 0 else "the arm scores lower")}
    return out


def sampled_curves(arm: str, n: int = 16) -> dict | None:
    """majority@k from the saved sampled replies, under each reading, for the cost question."""
    score_path = ROOT / "results" / f"score_{arm}_validation_seed0_n{n}.json"
    replies_path = ROOT / "runs" / f"replies_{arm}_validation_seed0_n{n}.jsonl"
    if not (score_path.exists() and replies_path.exists()):
        return None
    score = json.loads(score_path.read_text())
    data = [json.loads(line) for line in replies_path.open()]
    items = [Item(r["task"], r["question"], r["answer"], r["answer_type"], r["molecules"]) for r in data]
    ks = sorted(int(k) for k in score["result"]["overall"]["majority@k"])
    out = {}
    for name, cls in (("strict", QuestionSamples), ("fixed", FixedSamples), ("lenient", LenientSamples)):
        group = [cls(it, r["replies"]) for it, r in zip(items, data)]
        out[name] = {str(k): round(M.majority_at_k(group, k, trials=100), 4) for k in ks}
    # The same code with the strict reading must reproduce the recorded curve, or nothing here holds.
    if out["strict"] != score["result"]["overall"]["majority@k"]:
        raise SystemExit(f"{arm}: strict majority@k does not reproduce the recorded curve")
    return {"score": score, "curves": out}


def cost_under_readings() -> dict | None:
    base, arm = sampled_curves("base"), sampled_curves("grpo_verified")
    training = ROOT / "results" / "grpo_verified_seed0.json"
    if base is None or arm is None or not training.exists():
        return None
    train_seconds = json.loads(training.read_text())["cost"]["train_seconds"]
    out = {}
    for reading in ("strict", "fixed", "lenient"):
        b, a = json.loads(json.dumps(base["score"])), json.loads(json.dumps(arm["score"]))
        b["result"]["overall"]["majority@k"] = base["curves"][reading]
        a["result"]["overall"]["majority@k"] = arm["curves"][reading]
        r = C.compare(b, a, train_seconds=train_seconds, arm_name="grpo_verified")
        out[reading] = {k: r[k] for k in ("base_single_sample_accuracy", "arm_single_sample_accuracy",
                                          "smallest_base_k_matching_the_arm", "break_even_questions",
                                          "verdict")}
        out[reading]["base_majority@k"] = base["curves"][reading]
        out[reading]["arm_majority@k"] = arm["curves"][reading]
    return out


def main(split: str, seed: int) -> None:
    blocks = {arm: b for arm in ARMS if (b := arm_block(split, arm, seed))}
    out = {
        "split": split, "seed": seed, "post_hoc": True,
        "why": "added after validation showed the format-only control scoring above the verified arm; "
               "the primary metric is the strict, pre-registered verifier and is unchanged",
        "lenient_rule": "removes decoration only (src/chem_rl/sensitivity.py); never changes a value",
        "arms": {a: {k: v for k, v in b.items() if k not in ("question_ids", "strict", "fixed", "lenient")}
                 for a, b in blocks.items()},
        "comparisons": {f"{a}_vs_{r}": compare(blocks, a, r, p, split)
                        for a, r, p in PAIRS + POST_HOC if a in blocks and r in blocks},
    }
    if split == "validation":
        out["cost_question_under_each_reading"] = cost_under_readings()
    path = ROOT / "results" / f"format_sensitivity_{split}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")
    for a, b in out["arms"].items():
        o = b["overall"]
        print(f"  {a:18s} strict {o['strict_pass@1']:.4f}  fixed {o['fixed_pass@1']:.4f}  lenient {o['lenient_pass@1']:.4f}  "
              f"parsable {o['share_strictly_parsable']:.4f}  acc|parsable {o['strict_accuracy_among_parsable']}")
    for a, b in out["arms"].items():
        print(f"  {a:18s} why strict failed: {b['why_strict_failed_to_read_the_answer']}; "
              f"fixed lost {b['fixed_lost_a_strictly_correct_answer']}")
    for reading, c in (out.get("cost_question_under_each_reading") or {}).items():
        print(f"  cost [{reading}]: base k=1 {c['base_single_sample_accuracy']}, GRPO k=1 "
              f"{c['arm_single_sample_accuracy']}; {c['verdict']}")
    for name, c in out["comparisons"].items():
        print(f"  {name:38s} strict {c['strict']['difference']:+.4f} ({c['strict']['verdict']})  "
              f"fixed {c['fixed']['difference']:+.4f} ({c['fixed']['verdict']})  "
              f"lenient {c['lenient']['difference']:+.4f} "
              f"[{c['lenient']['ci_low']:+.4f}, {c['lenient']['ci_high']:+.4f}] ({c['lenient']['verdict']})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", default="validation", choices=["validation", "test"])
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    main(a.split, a.seed)
