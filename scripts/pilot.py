"""G2: the base model, zero-shot, on validation - and the task list that follows from the rule in
docs/PROTOCOL.md (keep a task only if base pass@1 is between 5% and 90%).

The rule was written before this measurement; this script only applies it and records what it dropped.

    python scripts/pilot.py [--per-task 200]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chem_rl import diagnose as DG       # noqa: E402
from chem_rl import evaluate as E        # noqa: E402
from chem_rl import generate as G        # noqa: E402

KEEP_LOW, KEEP_HIGH = 0.05, 0.90


def main(per_task: int, max_new_tokens: int, model_id: str) -> None:
    items = E.load_split(ROOT, "validation", per_task=per_task)
    loaded = G.load(model_id)
    result = E.score(loaded, items, n_samples=1, temperature=None, batch_size=32,
                     max_new_tokens=max_new_tokens, keep_replies=True)
    result.pop("per_question_correct")
    result.pop("question_ids")
    replies = result.pop("replies")

    # Diagnosis only: how much of a zero is the format rather than the chemistry.
    tag = model_id.split("/")[-1]
    (ROOT / "runs").mkdir(exist_ok=True)
    with (ROOT / "runs" / f"pilot_replies_{tag}.jsonl").open("w") as f:
        for item, reply in zip(items, replies):
            f.write(json.dumps({"task": item.task, "answer": item.answer, "reply": reply}) + "\n")
    diagnosis = {}
    for task in result["by_task"]:
        pairs = [(i, r) for i, r in zip(items, replies) if i.task == task]
        reasons = {}
        for i, r in pairs:
            reason = DG.split_the_failure(i, r)
            reasons[reason] = reasons.get(reason, 0) + 1
        diagnosis[task] = {"lenient_pass@1": round(sum(DG.lenient_correct(i, r) for i, r in pairs) / len(pairs), 4),
                           "why": {k: round(v / len(pairs), 4) for k, v in sorted(reasons.items())}}

    decisions = {}
    for task, block in result["by_task"].items():
        keep = KEEP_LOW <= block["pass@1"] <= KEEP_HIGH
        decisions[task] = {"pass@1": block["pass@1"], "ci": [block["ci_low"], block["ci_high"]],
                           "share_with_an_answer_line": block["share_with_an_answer_line"],
                           "guessing_baseline": block["guessing_baseline"],
                           "kept": bool(keep),
                           "reason": "inside 5-90%" if keep else
                                     ("below 5%: too little signal to start from" if block["pass@1"] < KEEP_LOW
                                      else "above 90%: no room to improve")}
    out = {"model": loaded.model_id, "split": "validation", "diagnosis_not_the_reward": diagnosis, "rule": f"keep if {KEEP_LOW:.0%} <= "
           f"base pass@1 <= {KEEP_HIGH:.0%} (fixed in docs/PROTOCOL.md before this was measured)",
           "result": result, "decisions": decisions,
           "tasks_kept": sorted(t for t, d in decisions.items() if d["kept"]),
           "tasks_dropped": sorted(t for t, d in decisions.items() if not d["kept"])}
    (ROOT / "results").mkdir(exist_ok=True)
    name = "pilot_base.json" if model_id == G.MODEL_ID else f"pilot_{tag}.json"
    (ROOT / "results" / name).write_text(json.dumps(out, indent=2) + "\n")

    print(f"{'task':22s} {'pass@1':>8s} {'95% CI':>16s} {'answer line':>12s} {'guess':>7s}  kept")
    for task, d in decisions.items():
        ci = f"[{d['ci'][0]:.3f},{d['ci'][1]:.3f}]"
        print(f"{task:22s} {d['pass@1']:8.3f} {ci:>16s} {d['share_with_an_answer_line']:12.3f} "
              f"{d['guessing_baseline']:7.3f}  {d['kept']}")
    o = result["overall"]
    print(f"{'OVERALL':22s} {o['pass@1']:8.3f} [{o['ci_low']:.3f},{o['ci_high']:.3f}]   "
          f"answer line {o['share_with_an_answer_line']:.3f}")
    print("kept:", out["tasks_kept"] or "none", "| dropped:", out["tasks_dropped"] or "none")
    print("\ndiagnosis (not the reward): strict vs lenient reading")
    for task, d in diagnosis.items():
        print(f"  {task:22s} strict {decisions[task]['pass@1']:.3f}  lenient {d['lenient_pass@1']:.3f}  {d['why']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--per-task", type=int, default=200)
    p.add_argument("--max-new-tokens", type=int, default=None,
                   help="default: the cap calibrated for this model (results/length_calibration*.json)")
    p.add_argument("--model", default=G.MODEL_ID)
    a = p.parse_args()
    main(a.per_task, a.max_new_tokens or G.chosen_cap(a.model), a.model)
