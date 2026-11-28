"""Apply the protocol's task inclusion rule to the pilots and record the choice, with its caveats.

The rule was fixed before any measurement: keep a task if base pass@1 on validation is between 5% and
90%. This script only applies it, picks the model with the most usable tasks, and writes
results/task_selection.json, which every later arm reads. Nothing downstream re-decides this.

An honest limitation the rule does not cover, recorded here and carried into the README: a task can be
inside the band and still be **below its guessing baseline**, which is true of every task kept here.
The band only says reinforcement learning has a signal to work with and room to improve; it does not say
the model is any good at the task. "Above the guessing baseline" is the separate, harder bar, and it is
reported next to every score.

    python scripts/select_tasks.py
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
# A pilot that was run under a setting later found to be wrong stays in results/ as evidence, with
# "superseded" in its name, and must never feed this decision.
PILOTS = sorted(p for p in (ROOT / "results").glob("pilot_*.json") if "superseded" not in p.name)
SUPERSEDED = sorted(p.name for p in (ROOT / "results").glob("pilot_*superseded*.json"))


def main() -> None:
    models = {}
    for path in PILOTS:
        pilot = json.loads(path.read_text())
        kept = pilot["tasks_kept"]
        models[pilot["model"]] = {
            "pilot_file": path.name,
            "overall_pass@1": pilot["result"]["overall"]["pass@1"],
            "overall_share_with_an_answer_line": pilot["result"]["overall"]["share_with_an_answer_line"],
            "tasks_kept": kept,
            "tasks_dropped": pilot["tasks_dropped"],
            "kept_detail": {t: {"pass@1": pilot["decisions"][t]["pass@1"],
                                "guessing_baseline": pilot["decisions"][t]["guessing_baseline"],
                                "above_guessing_baseline":
                                    pilot["decisions"][t]["pass@1"] > pilot["decisions"][t]["guessing_baseline"]}
                            for t in kept},
        }
    chosen = max(models, key=lambda m: (len(models[m]["tasks_kept"]), models[m]["overall_pass@1"]))
    detail = models[chosen]["kept_detail"]
    out = {
        "pilots_ignored_as_superseded": SUPERSEDED,
        "rule": "keep a task if base pass@1 on validation is between 5% and 90% (docs/PROTOCOL.md, fixed "
                "before any measurement)",
        "models_tried": models,
        "chosen_model": chosen,
        "why_this_model": f"the inclusion rule leaves {len(models[chosen]['tasks_kept'])} usable task(s) "
                          f"here against "
                          + ", ".join(f"{len(v['tasks_kept'])} for {m}" for m, v in models.items()
                                      if m != chosen),
        "tasks": models[chosen]["tasks_kept"],
        "none_of_the_kept_tasks_beat_the_guessing_baseline":
            not any(v["above_guessing_baseline"] for v in detail.values()),
        "caveat": ("Every kept task is below its guessing baseline, so the base model cannot do any of "
                   "them. The experiment therefore asks whether reinforcement learning improves a model "
                   "that starts out worse than guessing, and 'above the guessing baseline' is reported as "
                   "the separate bar for being useful at all."
                   if not any(v["above_guessing_baseline"] for v in detail.values()) else
                   "Some kept tasks are above their guessing baseline; 'above the guessing baseline' is "
                   "reported per task as the separate bar for being useful at all."),
    }
    (ROOT / "results" / "task_selection.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
