"""The ground truth must be right for molecules whose answers can be checked by hand."""
from __future__ import annotations

import pytest
from rdkit import Chem
from rdkit.Chem import Crippen

from chem_rl import tasks as T

# Molecules a chemist can check without a computer: (SMILES, rings, aromatic rings, formula, stereocentres)
HAND_CHECKED = [
    ("c1ccccc1", 1, 1, "C6H6", 0),                     # benzene
    ("CCO", 0, 0, "C2H6O", 0),                         # ethanol
    ("C1CCCCC1", 1, 0, "C6H12", 0),                    # cyclohexane, a ring but not aromatic
    ("c1ccc2ccccc2c1", 2, 2, "C10H8", 0),              # naphthalene, two fused aromatic rings
    ("CC(=O)Oc1ccccc1C(=O)O", 1, 1, "C9H8O4", 0),      # aspirin
    ("C[C@H](N)C(=O)O", 0, 0, "C3H7NO2", 1),           # alanine, one stereocentre
    ("OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O", 1, 0, "C6H12O6", 5),   # glucose
]


@pytest.mark.parametrize("smiles,rings,aromatic,formula,stereo", HAND_CHECKED)
def test_ground_truth_matches_hand_checked_values(smiles, rings, aromatic, formula, stereo):
    mol = Chem.MolFromSmiles(smiles)
    assert T.n_rings(mol) == rings
    assert T.n_aromatic_rings(mol) == aromatic
    assert T.single_molecule_item("formula", smiles).answer == formula
    assert T.n_stereocenters(mol) == stereo


def test_hydrogen_bond_counts_on_clear_cases():
    # benzene has no N or O at all, so both counts must be zero whatever the definition
    assert T.single_molecule_item("hbd", "c1ccccc1").answer == "0"
    assert T.single_molecule_item("hba", "c1ccccc1").answer == "0"
    # ethanol has exactly one OH: one donor
    assert T.single_molecule_item("hbd", "CCO").answer == "1"
    # glycine has an NH2 and a COOH: two donor atoms (the N and the acid O)
    assert T.single_molecule_item("hbd", "NCC(=O)O").answer == "2"


def test_every_task_builds_a_question_that_states_the_format():
    for task in T.SINGLE_MOLECULE_TASKS:
        item = T.single_molecule_item(task, "CC(=O)Oc1ccccc1C(=O)O")
        assert item.question.rstrip().endswith("Answer: <your answer>")
        assert "CC(=O)Oc1ccccc1C(=O)O" in item.question
        assert item.answer_type in ("integer", "formula", "choice")


def test_unreadable_smiles_is_an_error_not_a_wrong_answer():
    with pytest.raises(ValueError):
        T.single_molecule_item("formula", "this is not a molecule")


def test_logp_choice_answer_is_the_highest_and_the_gap_rule_holds():
    cands = ["CCO", "c1ccccc1", "CCCCCCCCCC", "CC(N)=O"]
    item = T.logp_choice_item(cands)
    values = [Crippen.MolLogP(Chem.MolFromSmiles(s)) for s in cands]
    best = T.CHOICE_LETTERS[max(range(4), key=lambda i: values[i])]
    assert item.answer == best
    assert all(f"{letter}: " in item.question for letter in T.CHOICE_LETTERS)


def test_logp_choice_is_dropped_when_the_top_two_are_too_close():
    # butanol and isobutanol: same atoms, so the two highest logP values are 0.14 apart
    close = ["CCCCO", "CC(C)CO", "CCO", "CC(N)=O"]
    values = sorted((Crippen.MolLogP(Chem.MolFromSmiles(s)) for s in close), reverse=True)
    assert values[0] - values[1] < T.LOGP_MIN_GAP          # the premise of this test
    assert T.logp_choice_item(close) is None


def test_logp_choice_rejects_a_repeated_molecule():
    assert T.logp_choice_item(["CCO", "CCO", "c1ccccc1", "CCCCCCCCCC"]) is None
