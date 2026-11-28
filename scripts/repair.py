"""Inference-time repair on validation: one more turn, with three kinds of signal. See src/chem_rl/repair.py.

    python scripts/repair.py --arm base
    python scripts/repair.py --arm grpo_verified

The first turn is not generated again: it is the greedy reply that produced this arm's validation score
(runs/replies_<arm>_validation_seed<N>.jsonl, written by scripts/score_arms.py). The script asserts that
re-scoring those replies gives exactly the recorded pass@1, so every repair number starts from the
headline number and nothing else. Only the second turn is generated, greedy, at the arm's calibrated cap.

Before generating anything it checks that the partial check rejects no true answer in any split, and
refuses to run if it does.

Writes results/repair_<arm>_validation_seed<N>.json and runs/repair_replies_<arm>_validation_seed<N>.jsonl.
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
from chem_rl import generate as G        # noqa: E402
from chem_rl import metrics as M         # noqa: E402
from chem_rl import repair as P          # noqa: E402
from chem_rl.build import read_jsonl     # noqa: E402
from chem_rl.tasks import Item           # noqa: E402

REASON = {P.NO_LINE: "no answer line", P.IMPOSSIBLE: "impossible value"}


def first_turn(arm: str, seed: int) -> tuple[list[Item], list[str]]:
    path = ROOT / "runs" / f"replies_{arm}_validation_seed{seed}.jsonl"
    if not path.exists():
        raise SystemExit(f"no first-turn replies at {path}: score this arm on validation first")
    items, replies = [], []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        items.append(Item(task=r["task"], question=r["question"], answer=r["answer"],
                          answer_type=r["answer_type"], molecules=r["molecules"]))
        replies.append(r["replies"][0])
    return items, replies


def ci(values: list[bool]) -> dict:
    b = M.bootstrap_ci([float(v) for v in values])
    return {"pass@1": round(b["mean"], 4), "ci_low": round(b["ci_low"], 4), "ci_high": round(b["ci_high"], 4)}


def main(a: argparse.Namespace) -> None:
    sel = G.selection()
    model_id, tasks = sel["chosen_model"], sel["tasks"]
    cap = G.chosen_cap(model_id)

    every = [i for s in ("train", "validation", "test") for i in read_jsonl(ROOT / "data" / f"{s}.jsonl")
             if i.task in tasks]
    alarms = P.false_alarms(every)
    if alarms:
        raise SystemExit(f"the partial check rejects {len(alarms)} TRUE answers; it would punish right "
                         "answers, so this experiment would be meaningless. Fix the bound first.")

    items, first = first_turn(a.arm, a.seed)
    first_ok = [P.is_right(it, r) for it, r in zip(items, first)]
    score = json.loads((ROOT / "results" / f"score_{a.arm}_validation_seed{a.seed}.json").read_text())
    recorded = score["result"]["overall"]["pass@1"]
    assert abs(float(np.mean(first_ok)) - recorded) < 1e-4, \
        f"re-scored first turn {np.mean(first_ok):.4f} != recorded pass@1 {recorded}: not the same replies"
    ids = [f"{it.task}|{it.molecules[0]}" for it in items]
    assert ids == score["result"]["question_ids"], "first-turn replies are not in the scored order"

    adapter = A.adapter_path(ROOT, a.arm, a.seed)
    loaded = G.load(model_id, adapter=str(adapter) if adapter else None)
    out: dict = {"arm": a.arm, "what_this_arm_is": A.DESCRIPTION[a.arm], "model": model_id,
                 "adapter": A.adapter_name(a.arm, a.seed), "split": "validation", "seed": a.seed,
                 "n_questions": len(items), "max_new_tokens": cap, "second_turn_decoding": "greedy",
                 "first_turn": {**ci(first_ok), "source": f"runs/replies_{a.arm}_validation_seed{a.seed}.jsonl",
                                "matches_recorded_score": True},
                 "partial_check_false_alarms_over_all_splits": 0,
                 "partial_check_questions_checked": len(every),
                 "question_ids": ids, "variants": {}}
    dumps = []

    for variant in P.VARIANTS:
        messages = [P.feedback(variant, it, r) for it, r in zip(items, first)]
        ask = [i for i, m in enumerate(messages) if m is not None]
        final = list(first)
        tokens, seconds = 0, 0.0
        if ask:
            prompts = [P.followup_prompt(loaded.tokenizer, items[i].question, first[i], messages[i])
                       for i in ask]
            run = G.generate(loaded, prompts, max_new_tokens=cap, batch_size=a.batch_size, seed=a.seed)
            for i, reply in zip(ask, run["completions"]):
                final[i] = reply
            tokens, seconds = int(sum(run["completion_tokens"])), run["seconds"]
        final_ok = [P.is_right(it, r) for it, r in zip(items, final)]
        diff = M.paired_difference([float(x) for x in final_ok], [float(x) for x in first_ok])
        block = {
            "final": ci(final_ok),
            "change_from_first_turn": {"difference": round(diff["mean"], 4),
                                       "ci_low": round(diff["ci_low"], 4),
                                       "ci_high": round(diff["ci_high"], 4),
                                       "crosses_zero": diff["crosses_zero"],
                                       "verdict": ("no difference measured" if diff["crosses_zero"] else
                                                   "repair helps" if diff["mean"] > 0 else "repair hurts")},
            "flips": P.flips(first_ok, final_ok),
            "share_given_a_second_turn": round(len(ask) / len(items), 4),
            "extra_generated_tokens_per_question": round(tokens / len(items), 1),
            "extra_seconds_per_question": round(seconds / len(items), 4),
            "by_task": {t: round(float(np.mean([ok for it, ok in zip(items, final_ok) if it.task == t])), 4)
                        for t in sorted({it.task for it in items})},
            "per_question_correct": [float(x) for x in final_ok],
        }
        if variant == "partial":
            reasons = collections.Counter(REASON.get(messages[i], "unparsable answer") for i in ask)
            wrong = [i for i, ok in enumerate(first_ok) if not ok]
            block["why_a_second_turn_was_asked"] = dict(reasons.most_common())
            block["share_of_wrong_first_answers_the_check_caught"] = (
                round(sum(messages[i] is not None for i in wrong) / len(wrong), 4) if wrong else None)
        if variant == "oracle":
            block["note"] = ("upper bound: the verifier is the training reward, so this signal would not "
                             "exist for an unseen task")
        out["variants"][variant] = block
        dumps += [{"variant": variant, "task": items[i].task, "question": items[i].question,
                   "answer": items[i].answer, "first": first[i], "feedback": messages[i],
                   "second": final[i]} for i in ask]
        print(f"{variant}: {block['final']['pass@1']:.4f} (first {out['first_turn']['pass@1']:.4f}), "
              f"{block['change_from_first_turn']['verdict']}, flips {block['flips']}")

    # The proposal's question: can inference-time repair on the base model stand in for training?
    grpo = ROOT / "results" / f"score_grpo_verified_validation_seed{a.seed}.json"
    if a.arm == "base" and grpo.exists():
        g = json.loads(grpo.read_text())["result"]
        if g["question_ids"] == ids:
            out["against_grpo_single_answer"] = {}
            for variant, block in out["variants"].items():
                d = M.paired_difference(block["per_question_correct"], g["per_question_correct"])
                out["against_grpo_single_answer"][variant] = {
                    "base_with_repair": block["final"]["pass@1"], "grpo_one_answer": g["overall"]["pass@1"],
                    "difference": round(d["mean"], 4), "ci_low": round(d["ci_low"], 4),
                    "ci_high": round(d["ci_high"], 4), "crosses_zero": d["crosses_zero"]}

    (ROOT / "results" / f"repair_{a.arm}_validation_seed{a.seed}.json").write_text(
        json.dumps(out, indent=2) + "\n")
    with (ROOT / "runs" / f"repair_replies_{a.arm}_validation_seed{a.seed}.jsonl").open("w") as fh:
        for d in dumps:
            fh.write(json.dumps(d) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=A.ARMS, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=16)
    main(p.parse_args())
