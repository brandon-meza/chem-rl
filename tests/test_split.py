"""The split must keep scaffolds apart, and it must not depend on data order or on a seed."""
from __future__ import annotations

from chem_rl import data as D

SMILES = None


def molecules(n: int = 3000) -> list[str]:
    global SMILES
    if SMILES is None:
        SMILES = D.load_smiles(limit=n)
    return SMILES


def test_no_scaffold_appears_in_two_splits():
    splits = D.split_by_scaffold(molecules())
    sc = {name: D.scaffolds_of(mols) for name, mols in splits.items()}
    assert not sc["train"] & sc["validation"]
    assert not sc["train"] & sc["test"]
    assert not sc["validation"] & sc["test"]


def test_every_molecule_lands_in_exactly_one_split():
    mols = molecules()
    splits = D.split_by_scaffold(mols)
    assert sum(len(v) for v in splits.values()) == len(mols)
    assert all(len(v) > 0 for v in splits.values())


def test_the_split_does_not_depend_on_the_order_of_the_input():
    mols = molecules()
    a = D.split_by_scaffold(mols)
    b = D.split_by_scaffold(list(reversed(mols)))
    assert {k: sorted(v) for k, v in a.items()} == {k: sorted(v) for k, v in b.items()}


def test_molecules_without_a_ring_system_are_kept_in_training():
    mols = molecules()
    splits = D.split_by_scaffold(mols)
    for name in ("validation", "test"):
        assert all(D.scaffold(s) != "" for s in splits[name])


def test_the_digest_changes_when_the_molecules_change():
    mols = molecules()
    assert D.smiles_digest(mols) == D.smiles_digest(mols)
    assert D.smiles_digest(mols) != D.smiles_digest(mols[:-1])
