"""The question types. Every answer is computed by RDKit, so a reward needs no human and no other model.

Each task states the output format in the question itself: the reply must end with a line `Answer: <...>`.
The verifier in `verify.py` is the only thing that decides whether an answer is right.

Ground truth definitions, fixed here so they cannot drift later:
  formula                 rdMolDescriptors.CalcMolFormula
  ring_count              number of rings in the RDKit smallest set of smallest rings
  aromatic_ring_count     rings whose every atom is aromatic
  hbd                     Lipinski.NumHDonors         (RDKit's definition, not a hand-written one)
  hba                     Lipinski.NumHAcceptors      (same)
  stereocenter_count      potential tetrahedral stereocentres, specified or not (Chem.FindPotentialStereo)
  logp_choice             which of four molecules has the highest Crippen logP (Crippen.MolLogP)
"""
from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem
from rdkit.Chem import Crippen, Lipinski
from rdkit.Chem import rdMolDescriptors as rd

# A question is only used if the best candidate beats the second best by at least this much, so the
# answer does not depend on the third decimal place of a predicted property.
LOGP_MIN_GAP = 0.5
CHOICE_LETTERS = ("A", "B", "C", "D")

FORMAT_RULE = ("Reason step by step if you want to, then end your reply with a single line in exactly "
               "this form:\nAnswer: <your answer>")


@dataclass(frozen=True)
class Item:
    """One question: what is asked, the right answer, and the molecules it was built from."""
    task: str
    question: str
    answer: str
    answer_type: str          # "integer", "formula" or "choice"
    molecules: list[str]


def _mol(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit cannot read this SMILES: {smiles}")
    return mol


def n_rings(mol: Chem.Mol) -> int:
    return mol.GetRingInfo().NumRings()


def n_aromatic_rings(mol: Chem.Mol) -> int:
    return sum(all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
               for ring in mol.GetRingInfo().AtomRings())


def n_stereocenters(mol: Chem.Mol) -> int:
    return sum(s.type == Chem.StereoType.Atom_Tetrahedral for s in Chem.FindPotentialStereo(mol))


# name -> (question text about one molecule, ground truth from the molecule, answer type)
SINGLE_MOLECULE_TASKS = {
    "formula": (
        "What is the molecular formula of the molecule with this SMILES string?\n{smiles}\n\n"
        "Give element symbols followed by their counts, with no spaces and no subscripts. "
        "The order of the elements does not matter.",
        lambda m: rd.CalcMolFormula(m),
        "formula",
    ),
    "ring_count": (
        "How many rings does the molecule with this SMILES string have?\n{smiles}\n\n"
        "Count rings in the smallest set of smallest rings: a bicyclic system counts as two.",
        lambda m: str(n_rings(m)),
        "integer",
    ),
    "aromatic_ring_count": (
        "How many aromatic rings does the molecule with this SMILES string have?\n{smiles}\n\n"
        "A ring counts only if every atom in it is aromatic.",
        lambda m: str(n_aromatic_rings(m)),
        "integer",
    ),
    "hbd": (
        "How many hydrogen-bond donors does the molecule with this SMILES string have?\n{smiles}\n\n"
        "Use the Lipinski definition: nitrogen or oxygen atoms that carry at least one hydrogen.",
        lambda m: str(Lipinski.NumHDonors(m)),
        "integer",
    ),
    "hba": (
        "How many hydrogen-bond acceptors does the molecule with this SMILES string have?\n{smiles}\n\n"
        "Use the Lipinski definition as implemented in RDKit.",
        lambda m: str(Lipinski.NumHAcceptors(m)),
        "integer",
    ),
    "stereocenter_count": (
        "How many tetrahedral stereocentres does the molecule with this SMILES string have?\n{smiles}\n\n"
        "Count every carbon that could be a stereocentre, whether or not the SMILES string says which "
        "configuration it has.",
        lambda m: str(n_stereocenters(m)),
        "integer",
    ),
}
TASK_NAMES = tuple(SINGLE_MOLECULE_TASKS) + ("logp_choice",)


def single_molecule_item(task: str, smiles: str) -> Item:
    template, truth, answer_type = SINGLE_MOLECULE_TASKS[task]
    mol = _mol(smiles)
    question = template.format(smiles=smiles) + "\n\n" + FORMAT_RULE
    return Item(task=task, question=question, answer=truth(mol), answer_type=answer_type,
                molecules=[smiles])


def logp_choice_item(candidates: list[str]) -> Item | None:
    """Four molecules, pick the highest Crippen logP. None if the top two are closer than LOGP_MIN_GAP."""
    if len(candidates) != len(CHOICE_LETTERS):
        raise ValueError(f"need {len(CHOICE_LETTERS)} candidates, got {len(candidates)}")
    if len(set(candidates)) != len(candidates):   # the same molecule must not appear as two options
        return None
    values = [Crippen.MolLogP(_mol(s)) for s in candidates]
    order = sorted(range(len(values)), key=lambda i: -values[i])
    if values[order[0]] - values[order[1]] < LOGP_MIN_GAP:
        return None
    listing = "\n".join(f"{letter}: {smi}" for letter, smi in zip(CHOICE_LETTERS, candidates))
    question = ("Which of these four molecules has the highest Crippen logP (the RDKit estimate of the "
                f"octanol-water partition coefficient)?\n{listing}\n\n"
                "Answer with one letter.\n\n" + FORMAT_RULE)
    return Item(task="logp_choice", question=question, answer=CHOICE_LETTERS[order[0]],
                answer_type="choice", molecules=list(candidates))
