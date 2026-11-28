"""The repair variants: what each second turn says, and that the partial check cannot leak an answer."""
from __future__ import annotations

import re

import pytest

from chem_rl import repair as P
from chem_rl import tasks as T
from chem_rl.tasks import Item

ETHANOL_HBD = T.single_molecule_item("hbd", "CCO")                  # one O-H: 1 donor
NAPHTHALENE = T.single_molecule_item("aromatic_ring_count", "c1ccc2ccccc2c1")   # 2 aromatic rings
HEXANE = T.single_molecule_item("aromatic_ring_count", "CCCCCC")     # 0 aromatic rings
CHOICE = Item(task="logp_choice", question="q", answer="B", answer_type="choice",
              molecules=["CCO", "CCCCCCCC", "OCC(O)CO", "CC(=O)O"])


def test_atom_counts_by_hand():
    assert P.heteroatoms("CCO") == 1
    assert P.heteroatoms("c1ccncc1") == 1
    assert P.heteroatoms("NCC(=O)O") == 3
    assert P.aromatic_atoms("c1ccc2ccccc2c1") == 10
    assert P.aromatic_atoms("CCCCCC") == 0


def test_aromatic_ring_bound_is_a_bound():
    assert [P.max_aromatic_rings(n) for n in (0, 4, 5, 6, 9, 10, 14)] == [0, 0, 1, 1, 3, 3, 5]
    # benzene 1 ring/6 atoms, naphthalene 2/10, anthracene 3/14, pyrene 4/16: all inside the bound
    for rings, atoms in ((1, 6), (2, 10), (3, 14), (4, 16)):
        assert rings <= P.max_aromatic_rings(atoms)


def test_partial_check_passes_true_answers_and_catches_impossible_ones():
    assert P.partial_check(ETHANOL_HBD, "Answer: 1") is None
    assert P.partial_check(ETHANOL_HBD, "Answer: 0") is None          # wrong, but possible: not caught
    assert P.partial_check(ETHANOL_HBD, "Answer: 2") == P.IMPOSSIBLE  # one heteroatom, so at most 1
    assert P.partial_check(ETHANOL_HBD, "Answer: banana").startswith("Your final answer could not")
    assert P.partial_check(ETHANOL_HBD, "I think it is one.") == P.NO_LINE
    assert P.partial_check(HEXANE, "Answer: 1") == P.IMPOSSIBLE       # no aromatic atoms at all
    assert P.partial_check(NAPHTHALENE, "Answer: 2") is None
    assert P.partial_check(CHOICE, "Answer: B") is None
    assert P.partial_check(CHOICE, "Answer: E") is not None


def test_no_feedback_message_contains_a_number():
    """A message with no digits cannot leak the answer or the bound."""
    for message in (P.SELF_PROMPT, P.ORACLE_PROMPT, P.NO_LINE, P.IMPOSSIBLE,
                    P.UNPARSABLE.format(kind=P.KIND["integer"])):
        assert not re.search(r"\d", message), message


def test_each_variant_asks_when_it_should():
    right, wrong, impossible = "Answer: 1", "Answer: 0", "Answer: 5"
    assert P.feedback("self", ETHANOL_HBD, right) == P.SELF_PROMPT    # self always asks
    assert P.feedback("partial", ETHANOL_HBD, wrong) is None          # cannot see that 0 is wrong
    assert P.feedback("partial", ETHANOL_HBD, impossible) == P.IMPOSSIBLE
    assert P.feedback("oracle", ETHANOL_HBD, right) is None           # oracle: only when wrong
    assert P.feedback("oracle", ETHANOL_HBD, wrong) == P.ORACLE_PROMPT
    with pytest.raises(KeyError):
        P.feedback("hint", ETHANOL_HBD, right)


def test_true_answers_raise_no_false_alarm():
    items = [ETHANOL_HBD, NAPHTHALENE, HEXANE, CHOICE,
             T.single_molecule_item("hba", "NCC(=O)O"), T.single_molecule_item("hbd", "NCC(=O)O")]
    assert P.false_alarms(items) == []


def test_flips_by_hand():
    first = [True, True, False, False, True]
    final = [True, False, True, False, True]
    assert P.flips(first, final) == {"wrong_to_right": 1, "right_to_wrong": 1,
                                     "stayed_right": 2, "stayed_wrong": 1}


def test_partial_check_catches_an_unreadable_formula():
    aspirin = T.single_molecule_item("formula", "CC(=O)Oc1ccccc1C(=O)O")
    assert P.partial_check(aspirin, "Answer: C9H8O4") is None
    assert P.partial_check(aspirin, "Answer: the formula is <C9H8O4>") is not None
