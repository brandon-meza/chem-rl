"""Render the dataset tables into README.md from results/dataset_audit.json. No number is typed by hand.

    python scripts/report_dataset.py
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chem_rl import build as B   # noqa: E402  (the answer-share cap, read from the code that applies it)
A = json.loads((ROOT / "results" / "dataset_audit.json").read_text())

L = ["### The questions", "",
     "| Task | Answer | Questions per split | Distinct answers (test) | Guessing baseline (test) |",
     "|---|---|---|---|---|"]
KIND = {"formula": "molecular formula", "ring_count": "integer", "aromatic_ring_count": "integer",
        "hbd": "integer", "hba": "integer", "stereocenter_count": "integer", "logp_choice": "one of four"}
for task, v in A["tasks"]["test"].items():
    L.append(f"| `{task}` | {KIND[task]} | {v['questions']:,} | {v['distinct_answers']} | "
             f"{100 * v['most_common_answer_share']:.1f}% |")
sp = A["split"]
L += ["",
      "The guessing baseline is the share of the most common answer: what a model scores by always giving "
      "that answer. Question sets are built so no answer exceeds "
      f"{100 * B.MAX_ANSWER_SHARE:.0f}% of a task (see `docs/PROTOCOL.md`).", "",
      "### Molecules and splits", "",
      "| Split | Molecules | Bemis-Murcko scaffolds |", "|---|---|---|"]
for name in ("train", "validation", "test"):
    L.append(f"| {name} | {sp['molecules'][name]:,} | {sp['scaffolds'][name]:,} |")
L += ["",
      f"{A['source']['molecules_read']:,} molecules from {A['source']['dataset']}, split by scaffold: "
      f"{sp['rule']}. No scaffold appears in two splits "
      f"(checked: {str(sp['no_scaffold_is_shared']).lower()}); "
      f"{sp['molecules_without_a_ring_system_kept_in_train']} molecules have no ring system and are kept in "
      "training only. The verifier accepts the stored answer of all "
      f"{A['checks']['questions_checked']:,} questions.", ""]
md = "\n".join(L)
rd = ROOT / "README.md"
if rd.exists():
    t = rd.read_text()
    a, b = "<!-- BEGIN DATASET -->", "<!-- END DATASET -->"
    if a in t and b in t:
        rd.write_text(t.split(a)[0] + a + "\n" + md + b + t.split(b)[1])
print(md)
