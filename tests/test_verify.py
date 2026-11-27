"""The verifier is the reward, so it gets the most tests: it must not pay for a wrong answer, and it
must not refuse a right one that is merely written differently."""
from __future__ import annotations

import pytest

from chem_rl import tasks as T
from chem_rl import verify as V

FORMULA = T.single_molecule_item("formula", "CC(=O)Oc1ccccc1C(=O)O")   # C9H8O4
RINGS = T.single_molecule_item("ring_count", "c1ccc2ccccc2c1")         # 2
CHOICE = T.logp_choice_item(["CCO", "c1ccccc1", "CCCCCCCCCC", "CC(N)=O"])


@pytest.mark.parametrize("reply", [
    "Answer: C9H8O4",
    "The formula is C9H8O4.\nAnswer: C9H8O4",
    "Answer: H8C9O4",                      # element order does not matter
    "Answer: C9 H8 O4",                     # spaces removed
    "Answer: C_{9}H_{8}O_{4}",              # LaTeX subscripts removed
    "Answer: C9H8O4.",                      # trailing full stop
    "\\boxed{C9H8O4}",                      # the other accepted form
    "Answer: C2H4O2\nAnswer: C9H8O4",       # the last answer line is the one that counts
])
def test_right_formula_is_accepted_however_it_is_written(reply):
    assert V.is_correct(FORMULA, reply)
    assert V.format_reward(FORMULA, reply) == 1.0


@pytest.mark.parametrize("reply", [
    "Answer: C9H8O5",                      # one oxygen too many
    "Answer: C9H8O4C",                      # an extra element
    "Answer: C9H9O4",
    "Answer: c9h8o4",                       # element symbols are case-sensitive on purpose
    "Answer: nine carbons, eight hydrogens and four oxygens",
])
def test_wrong_or_unparsable_formula_earns_nothing(reply):
    assert not V.is_correct(FORMULA, reply)


@pytest.mark.parametrize("reply,ok", [
    ("Answer: 2", True),
    ("Answer: two", True),
    ("Answer: 2.", True),
    ("Answer: 2.0", True),
    ("Answer: 2 rings", True),
    ("Answer: 3", False),
    ("Answer: about 2", False),            # hedged answers do not parse
    ("Answer: 2 or 3", False),
    ("Answer: many", False),
])
def test_integer_answers(reply, ok):
    assert V.is_correct(RINGS, reply) is ok


def test_a_reply_with_no_answer_line_earns_nothing_even_when_the_number_is_in_the_text():
    reply = "Naphthalene has 2 rings."
    assert V.extract_answer(reply) is None
    assert V.format_reward(RINGS, reply) == 0.0
    assert V.correctness_reward(RINGS, reply) == 0.0


def test_format_and_correctness_are_independent():
    well_formatted_but_wrong = "Answer: 7"
    assert V.format_reward(RINGS, well_formatted_but_wrong) == 1.0
    assert V.correctness_reward(RINGS, well_formatted_but_wrong) == 0.0
    right_but_not_the_required_kind = "Answer: two rings and some other stuff"
    assert V.format_reward(RINGS, right_but_not_the_required_kind) == 0.0


def test_choice_accepts_a_letter_or_the_molecule_itself():
    assert V.is_correct(CHOICE, f"Answer: {CHOICE.answer}")
    assert V.is_correct(CHOICE, f"Answer: {CHOICE.answer})")
    assert V.is_correct(CHOICE, f"Answer: {CHOICE.answer.lower()}")
    winner = CHOICE.molecules[T.CHOICE_LETTERS.index(CHOICE.answer)]
    assert V.is_correct(CHOICE, f"Answer: {winner}")
    others = [l for l in T.CHOICE_LETTERS if l != CHOICE.answer]
    for letter in others:
        assert not V.is_correct(CHOICE, f"Answer: {letter}")


def test_a_formula_with_a_charge_is_rejected_rather_than_guessed():
    """"C9H8O42+" could be O4 with a 2+ charge or O42 with a + charge; the molecules here are neutral."""
    assert V.parse_formula("C9H8O4") is not None
    for charged in ("C9H8O4+", "C9H8O4-", "C9H8O42+", "C9H8O4+2"):
        assert V.parse_formula(charged) is None
    assert not V.is_correct(FORMULA, "Answer: C9H8O4+")


def test_the_verifier_agrees_with_rdkit_on_a_sample_of_real_molecules():
    """Feed the stored answer back in as if a model had replied: every item must verify as correct."""
    from chem_rl import data as D
    smiles = D.load_smiles(limit=200)
    for smi in smiles[:50]:
        for task in T.SINGLE_MOLECULE_TASKS:
            item = T.single_molecule_item(task, smi)
            assert V.is_correct(item, f"Answer: {item.answer}"), (task, smi)
            assert V.format_reward(item, f"Answer: {item.answer}") == 1.0


def test_unicode_subscripts_are_read_as_digits():
    """A model writing C₉H₈O₄ means C9H8O4; that is the same answer, not a different one."""
    assert V.parse_formula("C₉H₈O₄") == V.parse_formula("C9H8O4")
    assert V.is_correct(FORMULA, "Answer: C₉H₈O₄")
    assert V.is_correct(FORMULA, "Answer: **C₉H₈O₄**".replace("*", ""))
    assert V.parse_integer("₂") == 2
