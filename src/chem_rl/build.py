"""Build the question sets and the audit that describes them.

    python -m chem_rl.cli build --per-task 500

Writes `data/<split>.jsonl` (one question per line) and `results/dataset_audit.json`. The audit records
the molecule counts, the scaffold counts, that no scaffold is shared between splits, the answer
distribution of every task, and the digest of the molecules used, so a later result can be traced to
exactly this data.
"""
from __future__ import annotations

import collections
import json
import pathlib

import numpy as np

from . import data as D
from . import tasks as T
from . import verify


# No single answer may take more than this share of a task's questions. Without a cap, a task like
# "how many stereocentres" is 82% zeros, and a model that always answers 0 scores 82% while learning
# nothing - a reward the training could collect by guessing. The cap is applied by refusing molecules
# whose answer already filled its quota, so the guessing baseline of every task stays near this value.
MAX_ANSWER_SHARE = 0.40


def build_split(smiles: list[str], per_task: int, rng: np.random.Generator) -> list[T.Item]:
    """Up to `per_task` questions of every task type, with the answer distribution capped.

    Fewer than `per_task` questions are produced when the molecules cannot fill the quotas (for example
    when very few molecules have three stereocentres); the audit records what was achieved.
    """
    items: list[T.Item] = []
    order = rng.permutation(len(smiles))
    quota = max(1, int(per_task * MAX_ANSWER_SHARE))

    for task in T.SINGLE_MOLECULE_TASKS:
        counts: dict[str, int] = {}
        made = 0
        for idx in order:
            if made >= per_task:
                break
            try:
                item = T.single_molecule_item(task, smiles[idx])
            except ValueError:
                continue
            if counts.get(item.answer, 0) >= quota:
                continue                          # this answer already has its share
            counts[item.answer] = counts.get(item.answer, 0) + 1
            items.append(item)
            made += 1

    # The four candidates of a choice question are drawn from the same split, so no molecule crosses it.
    made, cursor = 0, 0
    while made < per_task and cursor + len(T.CHOICE_LETTERS) <= len(order):
        group = [smiles[order[cursor + k]] for k in range(len(T.CHOICE_LETTERS))]
        cursor += len(T.CHOICE_LETTERS)
        item = T.logp_choice_item(group)
        if item is not None:                      # None when the top two logP values are too close
            items.append(item)
            made += 1
    return items


def write_jsonl(path: pathlib.Path, items: list[T.Item]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for i, item in enumerate(items):
            f.write(json.dumps({"id": f"{item.task}-{i:05d}", "task": item.task,
                                "question": item.question, "answer": item.answer,
                                "answer_type": item.answer_type, "molecules": item.molecules}) + "\n")


def read_jsonl(path: pathlib.Path) -> list[T.Item]:
    out = []
    for line in path.read_text().splitlines():
        d = json.loads(line)
        out.append(T.Item(task=d["task"], question=d["question"], answer=d["answer"],
                          answer_type=d["answer_type"], molecules=d["molecules"]))
    return out


def run_build(root: pathlib.Path, per_task: int = 500, molecules: int = 60_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    smiles = D.load_smiles(limit=molecules)
    splits = D.split_by_scaffold(smiles)
    scaffolds = {name: D.scaffolds_of(mols) for name, mols in splits.items()}
    shared = {f"{a}&{b}": sorted(scaffolds[a] & scaffolds[b])[:5]
              for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))}

    audit = {
        "source": {"dataset": "MOSES training split (molsets package, MIT licence, Polykovskiy et al.)",
                   "file": D.moses_train_csv().name, "molecules_read": len(smiles),
                   "molecules_digest_sha256": D.smiles_digest(smiles)},
        "split": {"rule": "Bemis-Murcko scaffold, assigned by a SHA-256 bucket of the scaffold SMILES "
                          "so the split does not depend on data order or on a seed",
                  "validation_fraction_of_scaffolds": D.VALIDATION_FRACTION,
                  "test_fraction_of_scaffolds": D.TEST_FRACTION,
                  "molecules": {k: len(v) for k, v in splits.items()},
                  "scaffolds": {k: len(v) for k, v in scaffolds.items()},
                  "molecules_without_a_ring_system_kept_in_train":
                      sum(D.scaffold(s) == "" for s in splits["train"]),
                  "shared_scaffolds_between_splits": shared,
                  "no_scaffold_is_shared": all(not v for v in shared.values())},
        "questions_per_task_per_split": per_task,
        "seed": seed,
        "tasks": {},
    }
    checks = {"every_stored_answer_is_accepted_by_the_verifier": True,
              "no_formula_answer_carries_a_charge": True,
              "questions_checked": 0}
    for name, mols in splits.items():
        items = build_split(mols, per_task, rng)
        write_jsonl(root / "data" / f"{name}.jsonl", items)
        for item in items:                      # the generator and the verifier must agree on every item
            if not verify.is_correct(item, f"Answer: {item.answer}"):
                checks["every_stored_answer_is_accepted_by_the_verifier"] = False
            if item.answer_type == "formula" and ("+" in item.answer or "-" in item.answer):
                checks["no_formula_answer_carries_a_charge"] = False
            checks["questions_checked"] += 1
        audit["tasks"][name] = {}
        for task in T.TASK_NAMES:
            answers = [i.answer for i in items if i.task == task]
            counter = collections.Counter(answers)
            audit["tasks"][name][task] = {
                "questions": len(answers),
                "distinct_answers": len(counter),
                "most_common_answer_share": round(counter.most_common(1)[0][1] / len(answers), 4) if answers else None,
                "most_common_answers": [[a, n] for a, n in counter.most_common(5)],
            }
    audit["checks"] = checks
    assert audit["split"]["no_scaffold_is_shared"], "a scaffold reached two splits"
    assert checks["every_stored_answer_is_accepted_by_the_verifier"], "the verifier rejects its own answer"
    assert checks["no_formula_answer_carries_a_charge"], "a formula answer carries a charge"
    # The cap is a quota on the target count, so a task that cannot fill its quota could break it; check it
    # on what was actually produced (shares are rounded to 4 decimals in the audit).
    over = {f"{sp}/{t}": v["most_common_answer_share"] for sp, tasks in audit["tasks"].items()
            for t, v in tasks.items() if (v["most_common_answer_share"] or 0) > MAX_ANSWER_SHARE + 1e-4}
    assert not over, f"most common answer above the {MAX_ANSWER_SHARE:.0%} cap: {over}"
    (root / "results").mkdir(parents=True, exist_ok=True)
    (root / "results" / "dataset_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit
