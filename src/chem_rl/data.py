"""Molecules and the scaffold split.

Molecules come from the MOSES benchmark's training split (MIT licence, Polykovskiy et al.), which ships
inside the `molsets` package, so nothing is downloaded and nothing is redistributed by this repository.
Set `CHEMRL_SMILES_CSV` to use another CSV with a `SMILES` column instead.

The split is by Bemis-Murcko scaffold, not by molecule: a scaffold that appears in training never appears
in validation or test. Molecules with no ring system have an empty scaffold; they would all share one
"scaffold" and would swamp a split, so they are kept in training only and counted in the audit.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import os
import pathlib

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

SPLITS = ("train", "validation", "test")
# Fractions of *scaffolds* (not molecules) sent to validation and test; the rest is training.
VALIDATION_FRACTION = 0.10
TEST_FRACTION = 0.10


def moses_train_csv() -> pathlib.Path:
    """Path of the MOSES training split inside the installed `molsets` package."""
    override = os.environ.get("CHEMRL_SMILES_CSV")
    if override:
        return pathlib.Path(override)
    spec = importlib.util.find_spec("moses")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("molsets is not installed and CHEMRL_SMILES_CSV is not set")
    path = pathlib.Path(spec.submodule_search_locations[0]) / "dataset" / "data" / "train.csv.gz"
    if not path.exists():
        raise RuntimeError(f"MOSES training split not found at {path.name}")
    return path


def load_smiles(limit: int | None = None) -> list[str]:
    """SMILES in file order. Returns canonical SMILES as RDKit writes them, so answers are reproducible."""
    path = moses_train_csv()
    opener = gzip.open if path.suffix == ".gz" else open
    out: list[str] = []
    with opener(path, "rt") as f:
        col = f.readline().rstrip("\n").split(",").index("SMILES")
        for line in f:
            if not line.strip():
                continue
            mol = Chem.MolFromSmiles(line.rstrip("\n").split(",")[col])
            if mol is None:
                continue
            out.append(Chem.MolToSmiles(mol))
            if limit is not None and len(out) >= limit:
                break
    return out


def scaffold(smiles: str) -> str:
    """Bemis-Murcko scaffold as SMILES; the empty string for a molecule with no ring system."""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles)
    except Exception:
        return ""


def _bucket(scaffold_smiles: str) -> float:
    """A stable number in [0, 1) for one scaffold, so the split does not depend on data order or on a seed."""
    digest = hashlib.sha256(scaffold_smiles.encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64


def split_by_scaffold(smiles: list[str]) -> dict[str, list[str]]:
    """Split molecules so that no Bemis-Murcko scaffold appears in two splits."""
    out: dict[str, list[str]] = {s: [] for s in SPLITS}
    for smi in smiles:
        sc = scaffold(smi)
        if sc == "":
            out["train"].append(smi)         # no ring system: training only, counted in the audit
            continue
        b = _bucket(sc)
        if b < TEST_FRACTION:
            out["test"].append(smi)
        elif b < TEST_FRACTION + VALIDATION_FRACTION:
            out["validation"].append(smi)
        else:
            out["train"].append(smi)
    return out


def scaffolds_of(smiles: list[str]) -> set[str]:
    """The non-empty scaffolds present in a list of molecules."""
    return {s for s in (scaffold(x) for x in smiles) if s}


def smiles_digest(smiles: list[str]) -> str:
    """SHA-256 of the molecule list, so a results file can prove which molecules produced it."""
    h = hashlib.sha256()
    for s in smiles:
        h.update(s.encode())
        h.update(b"\n")
    return h.hexdigest()
