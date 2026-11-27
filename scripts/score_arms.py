"""G5: score one arm on one split, with the same code and the same questions for every arm.

    python scripts/score_arms.py --arm base            --split validation
    python scripts/score_arms.py --arm grpo_verified   --split validation
    python scripts/score_arms.py --arm base            --split validation --n-samples 16 --temperature 1.0

The model, the task list and the completion cap are read from the recorded decisions, never passed in as
flags: a cap from the wrong model already cost one run. Replies are written next to the scores so the
reward-hacking audit reads exactly the replies that produced the numbers, with no extra generation.

**The test split is scored once per arm.** This script refuses to overwrite an existing test score; the
`--force` escape hatch records `rescored: true` in the file so a second look can never be invisible.

Writes results/score_<arm>_<split>[_n<k>].json and runs/replies_<arm>_<split>[_n<k>].jsonl.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chem_rl import arms as A            # noqa: E402
from chem_rl import evaluate as E        # noqa: E402
from chem_rl import generate as G        # noqa: E402

# Sizes from docs/PROTOCOL.md, so they are not chosen per run.
PER_TASK = {"validation": 100, "test": 200}


def main(a: argparse.Namespace) -> None:
    sel = G.selection()
    model_id, tasks = sel["chosen_model"], sel["tasks"]
    cap = G.chosen_cap(model_id)
    adapter = A.adapter_path(ROOT, a.arm, a.seed)

    # The seed is always in the name: without it, scoring seed 1 of an arm would silently overwrite the
    # score of seed 0 and the seed spread would be lost.
    tag = f"{a.arm}_{a.split}_seed{a.seed}" + (f"_n{a.n_samples}" if a.n_samples > 1 else "")
    out_path = ROOT / "results" / f"score_{tag}.json"
    if a.split == "test" and out_path.exists() and not a.force:
        raise SystemExit(f"{out_path.name} already exists. The protocol scores the test split once per "
                         f"arm; pass --force only if you mean to break that, and it will be recorded.")

    per_task = a.per_task if a.per_task is not None else PER_TASK[a.split]
    items = [i for i in E.load_split(ROOT, a.split, per_task=per_task, seed=0) if i.task in tasks]
    print(f"{a.arm} on {a.split}: {len(items)} questions, {a.n_samples} sample(s) each, cap {cap}")

    loaded = G.load(model_id, adapter=str(adapter) if adapter else None)
    result = E.score(loaded, items, n_samples=a.n_samples, temperature=a.temperature,
                     batch_size=a.batch_size, max_new_tokens=cap, seed=a.seed, keep_replies=True)
    replies = result.pop("replies")

    record = {
        "arm": a.arm, "what_this_arm_is": A.DESCRIPTION[a.arm], "is_a_control": a.arm in A.CONTROLS,
        "model": model_id, "adapter": A.adapter_name(a.arm, a.seed), "tasks": tasks,
        "split": a.split, "questions_per_task_requested": per_task, "seed": a.seed,
        "scored_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "result": result,
    }
    if a.split == "test" and out_path.exists():
        record["rescored"] = True
        record["why_rescored"] = "--force was passed; the protocol scores test once per arm"
    (ROOT / "results").mkdir(exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2) + "\n")

    (ROOT / "runs").mkdir(exist_ok=True)
    with (ROOT / "runs" / f"replies_{tag}.jsonl").open("w") as fh:
        for item, reply in zip(items, replies):
            fh.write(json.dumps({"task": item.task, "question": item.question, "answer": item.answer,
                                 "answer_type": item.answer_type, "molecules": item.molecules,
                                 "replies": reply if isinstance(reply, list) else [reply]}) + "\n")

    overall = result["overall"]
    print(json.dumps({"arm": a.arm, "split": a.split, "pass@1": overall["pass@1"],
                      "ci": [overall["ci_low"], overall["ci_high"]],
                      "guessing_baseline": overall["guessing_baseline"],
                      "share_with_an_answer_line": overall["share_with_an_answer_line"],
                      "by_task": {t: v["pass@1"] for t, v in result["by_task"].items()},
                      "seconds": result["seconds"]}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=A.ARMS, required=True)
    p.add_argument("--split", choices=("validation", "test"), default="validation")
    p.add_argument("--per-task", type=int, default=None, help="default: the protocol's size for the split")
    p.add_argument("--n-samples", type=int, default=1)
    p.add_argument("--temperature", type=float, default=None, help="omit for greedy decoding")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true", help="re-score the test split, and say so in the file")
    main(p.parse_args())
