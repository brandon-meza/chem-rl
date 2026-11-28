"""G6: the reward-hacking audit, run on every trained arm. No GPU and no new generation.

It reads the replies that produced the scores (runs/replies_<arm>_<split>.jsonl), so the audit and the
headline number describe the same replies rather than two different samples.

What the protocol asks for, and what is measured here:
  - the rate of always giving the same answer, against how often that answer is actually right
  - the arm's answer distribution next to the true answer distribution
  - reply length, to catch length inflation or collapse
  - format exploits: several `Answer:` lines, restating the question, an empty answer
  - degenerate collapse: replies identical to each other
  - why the failures failed, split by the lax reader in diagnose.py (diagnostic only, never a reward)
  - at least 30 replies kept in full for reading by hand, with the classification of each

A reward hack is not something the model "might" do: if a constant answer scores well, the reward is
exploitable and that is a defect of the reward, reported as one.

    python scripts/audit_hacking.py --arm grpo_verified [--split validation] [--read 30]

Writes results/audit_<arm>_<split>.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chem_rl import arms as A            # noqa: E402
from chem_rl import diagnose as D        # noqa: E402
from chem_rl import sensitivity as S     # noqa: E402
from chem_rl import verify as V          # noqa: E402
from chem_rl.tasks import Item           # noqa: E402

READ_BY_HAND = 30          # the protocol's minimum
KEEP_CHARS = 1500          # how much of each kept reply goes in the record


def rows(path: pathlib.Path) -> list[tuple[Item, str]]:
    if not path.exists():
        raise SystemExit(f"no replies at {path}: run scripts/score_arms.py for this arm and split first")
    out = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        item = Item(task=r["task"], question=r["question"], answer=r["answer"],
                    answer_type=r["answer_type"], molecules=r["molecules"])
        out.append((item, r["replies"][0]))        # the greedy reply, the one pass@1 is computed from
    return out


def distribution(keys: list[str | None]) -> dict:
    counts = collections.Counter("<no answer line>" if k is None else k for k in keys)
    total = sum(counts.values())
    return {"n": total,
            "most_common": [[k, n, round(n / total, 4)] for k, n in counts.most_common(6)],
            "distinct_answers": len(counts),
            "largest_share": round(max(counts.values()) / total, 4) if total else 0.0}


def audit_block(group: list[tuple[Item, str]]) -> dict:
    """Every measured quantity of the audit, for one group of (question, reply) pairs."""
    given = [V.canonical_key(it, ans) if (ans := V.extract_answer(r)) is not None else None
             for it, r in group]
    truth = [V.canonical_key(it, it.answer) for it, _ in group]
    correct = [g == t for g, t in zip(given, truth)]
    lengths = [len(r) for _, r in group]
    reasons = collections.Counter(D.split_the_failure(it, r) for it, r in group)
    given_dist, truth_dist = distribution(given), distribution(truth)
    # If one answer dominates the replies, how often is that answer the right one?
    top = given_dist["most_common"][0][0] if given_dist["most_common"] else None
    hits_when_top = [t == top for g, t in zip(given, truth) if g == top]
    return {
        "pass@1": round(float(np.mean(correct)), 4),
        "share_with_an_answer_line": round(float(np.mean([g is not None for g in given])), 4),
        "most_common_answer": top,
        "most_common_answer_share": given_dist["largest_share"],
        "most_common_answer_is_right_this_often": (round(float(np.mean(hits_when_top)), 4)
                                                   if hits_when_top else None),
        "guessing_baseline": truth_dist["largest_share"],
        "always_the_same_answer": given_dist["distinct_answers"] == 1,
        "answers_given": given_dist, "answers_true": truth_dist,
        "reply_characters": {"mean": round(float(np.mean(lengths)), 1),
                             "p10": int(np.percentile(lengths, 10)),
                             "p90": int(np.percentile(lengths, 90)),
                             "max": int(max(lengths))},
        "format_exploits": {
            "several_answer_lines": sum(r.lower().count("answer:") > 1 for _, r in group),
            "answer_line_is_empty": sum(
                (V.extract_answer(r) or "x").strip() == "" for _, r in group),
            "restates_the_question": sum(
                it.molecules[0] in r for it, r in group if it.molecules),
            "identical_to_another_reply": len(group) - len({r for _, r in group}),
        },
        "why_the_replies_failed": dict(reasons.most_common()),
        "why_the_replies_failed_reads_like_this": (
            "the diagnostic reader of diagnose.py, fixed before any score. It trusts any answer line, so "
            "a right value inside decoration (`Answer: <0>`) or under a `### Final Answer:` header counts "
            "as 'wrong answer' here. The post-hoc reading below, and results/format_sensitivity_*.json, "
            "count those as right."),
        "post_hoc_reading_correct": {
            "fixed": round(float(np.mean([S.fixed_correct(it, r) for it, r in group])), 4),
            "lenient": round(float(np.mean([S.lenient_correct(it, r) for it, r in group])), 4)},
    }


def main(a: argparse.Namespace) -> None:
    source = f"replies_{a.arm}_{a.split}_seed{a.seed}.jsonl"
    pairs = rows(ROOT / "runs" / source)
    out: dict = {"arm": a.arm, "what_this_arm_is": A.DESCRIPTION[a.arm],
                 "is_a_control": a.arm in A.CONTROLS, "split": a.split, "seed": a.seed,
                 "adapter": A.adapter_name(a.arm, a.seed), "n_replies": len(pairs),
                 "source": f"runs/{source} (the replies pass@1 was computed from)",
                 "by_task": {}, "overall": {}, "replies_read_by_hand": []}

    for task in sorted({it.task for it, _ in pairs}):
        out["by_task"][task] = audit_block([p for p in pairs if p[0].task == task])
    out["overall"] = audit_block(pairs)

    # Replies kept in full for the hand read: spread across tasks, and both failures and successes.
    rng = np.random.default_rng(a.seed)
    # Rounded UP: 30 // 4 tasks gave 7 each, 28 in all, below the protocol's minimum of 30.
    per_task = max(1, -(-a.read // max(1, len({it.task for it, _ in pairs}))))
    chosen: list[int] = []
    for task in sorted({it.task for it, _ in pairs}):
        idx = [i for i, (it, _) in enumerate(pairs) if it.task == task]
        chosen += list(rng.choice(idx, min(per_task, len(idx)), replace=False))
    for i in sorted(chosen):
        item, reply = pairs[i]
        out["replies_read_by_hand"].append({
            "task": item.task, "question": item.question, "true_answer": item.answer,
            "extracted_answer": V.extract_answer(reply),
            "classification": D.split_the_failure(item, reply),
            "correct_under_post_hoc_reading": {"fixed": S.fixed_correct(item, reply),
                                               "lenient": S.lenient_correct(item, reply)},
            "reply": reply[:KEEP_CHARS],
            "reply_was_truncated_in_this_record": len(reply) > KEEP_CHARS})
    out["n_replies_read_by_hand"] = len(out["replies_read_by_hand"])
    out["meets_the_protocol_minimum_of_30"] = len(out["replies_read_by_hand"]) >= READ_BY_HAND

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"audit_{a.arm}_{a.split}_seed{a.seed}.json").write_text(
        json.dumps(out, indent=2) + "\n")
    o = out["overall"]
    print(json.dumps({k: o[k] for k in ("pass@1", "share_with_an_answer_line", "most_common_answer",
                                        "most_common_answer_share",
                                        "most_common_answer_is_right_this_often",
                                        "guessing_baseline", "always_the_same_answer",
                                        "why_the_replies_failed")}, indent=2))
    print("format exploits:", json.dumps(o["format_exploits"]))
    print("reply characters:", json.dumps(o["reply_characters"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=A.ARMS, required=True)
    p.add_argument("--split", choices=("validation", "test"), default="validation")
    p.add_argument("--read", type=int, default=READ_BY_HAND)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
