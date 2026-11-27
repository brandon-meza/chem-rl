"""Accuracy against cost: base-model majority voting against the GRPO arm, including its training cost.

    python scripts/cost_curve.py

Reads the sampled pass@k runs (`results/score_<arm>_validation_seed0_n16.json`, both at temperature 1.0
on the same questions) and the GRPO run's recorded training time, and writes
results/cost_vs_accuracy.json. The figure and the README table are drawn from that file by
scripts/make_report.py.

The training cost counted is ONE run: the extra seeds exist to measure run-to-run spread, and a
deployment would train once. See src/chem_rl/cost.py for why pass@k is not on the curve.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chem_rl import cost as C            # noqa: E402

N = 16


def main() -> None:
    results = ROOT / "results"
    needed = {"base": results / f"score_base_validation_seed0_n{N}.json",
              "grpo_verified": results / f"score_grpo_verified_validation_seed0_n{N}.json",
              "training": results / "grpo_verified_seed0.json"}
    missing = [p.name for p in needed.values() if not p.exists()]
    if missing:
        raise SystemExit("not computed: missing " + ", ".join(missing)
                         + " (run the pass@k curves in the final stage first)")
    base, arm = (json.loads(needed[k].read_text()) for k in ("base", "grpo_verified"))
    training = json.loads(needed["training"].read_text())
    out = C.compare(base, arm, train_seconds=training["cost"]["train_seconds"], arm_name="grpo_verified")
    out["sources"] = {k: p.name for k, p in needed.items()}
    out["training_cost_counted"] = ("one GRPO run (seed 0); the other seeds measure spread and a "
                                    "deployment would train once")
    out["units"] = {"tokens": "generated tokens per question, portable across hardware",
                    "seconds": "GPU-seconds per question measured on this machine's 16 GB GPU, in "
                               "batched generation; the break-even point is in this unit"}
    (results / "cost_vs_accuracy.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out["verdict"])
    print(json.dumps({k: out[k] for k in ("arm_single_sample_accuracy", "base_single_sample_accuracy",
                                          "smallest_base_k_matching_the_arm", "break_even_questions",
                                          "reply_length_ratio_arm_over_base")}, indent=2))


if __name__ == "__main__":
    main()
