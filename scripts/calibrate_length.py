"""Choose the completion-length cap by a mechanical rule, before the zero-shot pilot measures anything.

A cap that cuts replies off produces a fake "no answer line", which would look like a model failure and
would also starve the reward. So the cap is chosen as the smallest tried value that cuts off fewer than
MAX_CUT_OFF of replies - a property of lengths, not of accuracy.

Writes results/length_calibration.json. Accuracy is deliberately not part of the rule.

    python scripts/calibrate_length.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chem_rl import build as B            # noqa: E402
from chem_rl import generate as G         # noqa: E402
from chem_rl import tasks as T            # noqa: E402
from chem_rl import verify as V           # noqa: E402

CAPS = (256, 512, 768)
MAX_CUT_OFF = 0.05
PER_TASK = 10


def main() -> None:
    items = B.read_jsonl(ROOT / "data" / "validation.jsonl")
    rng = np.random.default_rng(0)
    sample = []
    for task in T.TASK_NAMES:                      # the same few questions of every task at every cap
        pool = [i for i in items if i.task == task]
        sample += [pool[i] for i in rng.choice(len(pool), PER_TASK, replace=False)]

    loaded = G.load()
    prompts = [G.build_prompt(loaded.tokenizer, it.question) for it in sample]
    out = {"model": loaded.model_id, "questions": len(sample), "per_task": PER_TASK,
           "rule": f"smallest cap with fewer than {MAX_CUT_OFF:.0%} of replies cut off by the cap",
           "caps": {}}
    for cap in CAPS:
        r = G.generate(loaded, prompts, max_new_tokens=cap, batch_size=16, seed=0)
        answered = [V.extract_answer(c) is not None for c in r["completions"]]
        lengths = np.array(r["completion_tokens"])
        out["caps"][str(cap)] = {
            "share_cut_off": round(r["share_cut_off"], 3),
            "share_with_an_answer_line": round(float(np.mean(answered)), 3),
            "completion_tokens_mean": round(float(lengths.mean()), 1),
            "completion_tokens_p90": int(np.percentile(lengths, 90)),
            "completion_tokens_max": int(lengths.max()),
            "seconds": round(r["seconds"], 1),
            # reported, but not used by the rule
            "share_correct_greedy": round(float(np.mean([V.is_correct(it, c)
                                                         for it, c in zip(sample, r["completions"])])), 3),
        }
        print(f"cap {cap}: cut off {100 * r['share_cut_off']:.0f}%, answer line in "
              f"{100 * np.mean(answered):.0f}%, mean {lengths.mean():.0f} tokens")
    ok = [c for c in CAPS if out["caps"][str(c)]["share_cut_off"] < MAX_CUT_OFF]
    out["chosen_cap"] = min(ok) if ok else max(CAPS)
    out["rule_satisfied"] = bool(ok)
    # Where the answer line sits, to show the extractor is not the thing failing
    worst = max(CAPS)
    r = G.generate(loaded, prompts, max_new_tokens=worst, batch_size=16, seed=0)
    out["answer_line_position"] = {
        "replies_with_several_answer_lines": sum(c.lower().count("answer:") > 1 for c in r["completions"]),
        "replies_with_no_answer_line": sum(V.extract_answer(c) is None for c in r["completions"]),
        "example_without_an_answer_line": next((c[:600] for c in r["completions"]
                                                if V.extract_answer(c) is None), None)}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "length_calibration.json").write_text(json.dumps(out, indent=2) + "\n")
    print("chosen cap:", out["chosen_cap"])


if __name__ == "__main__":
    main()
