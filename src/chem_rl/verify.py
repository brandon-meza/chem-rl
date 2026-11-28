"""The verifier: pull the answer out of a reply, normalise it, and say whether it is right.

This is the reward. It reads the rest of the line after the LAST `Answer:` in the reply (later text is
ignored), or the last `\boxed{...}` when there is no answer line, and is generous about everything that does
not change the chemistry:

  integer   "3", "3.", "three", "3 rings" all count as 3; "about 3" does not
  formula   element counts are compared as a multiset, so "H8C9O4" equals "C9H8O4"; spaces, LaTeX
            subscripts and a trailing full stop are removed first. Element symbols stay case-sensitive,
            because "CO" and "Co" are different things; a formula written with a charge is rejected,
            since every molecule here is neutral and plain-text charges are ambiguous.
  choice    one letter A-D, or the SMILES string of the chosen molecule written out in full; text that
            starts with a letter and then a space or punctuation is read as that letter ("A or B" -> A)

Two rewards are reported separately, so a run cannot pass by looking well formatted:
  format_reward       did the reply end with a parsable answer line of the right kind
  correctness_reward  is the answer the one RDKit computes
"""
from __future__ import annotations

import re

from rdkit import Chem

from .tasks import CHOICE_LETTERS, Item

# Models write formulas with Unicode subscripts ("C₁₂H₂O") as readily as with LaTeX ones; both mean the
# same thing, so both are folded to plain digits before parsing.
SUBSCRIPTS = str.maketrans({0x2080 + d: str(d) for d in range(10)} |
                           {0x2070 + d: str(d) for d in range(10)} |
                           {0x00b9: "1", 0x00b2: "2", 0x00b3: "3"})
ANSWER_LINE = re.compile(r"answer\s*:\s*(.+)", re.IGNORECASE)
BOXED = re.compile(r"\\boxed\s*\{([^}]*)\}")
ELEMENT = re.compile(r"([A-Z][a-z]?)(\d*)")
NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}
# Units a reply may add after a number. They carry no information, so they are removed before parsing.
UNITS = ("aromatic rings", "aromatic ring", "rings", "ring", "hydrogen-bond donors", "hydrogen bond donors",
         "donors", "donor", "hydrogen-bond acceptors", "hydrogen bond acceptors", "acceptors", "acceptor",
         "stereocentres", "stereocentre", "stereocenters", "stereocenter", "atoms", "atom")


def extract_answer(reply: str) -> str | None:
    """The text after the last `Answer:`, or inside the last \\boxed{}. None if the reply has neither."""
    matches = ANSWER_LINE.findall(reply)
    if matches:
        return matches[-1].strip()
    boxed = BOXED.findall(reply)
    if boxed:
        return boxed[-1].strip()
    return None


def parse_integer(text: str) -> int | None:
    s = text.translate(SUBSCRIPTS).strip().lower().rstrip(".").strip()
    for unit in UNITS:
        if s.endswith(unit):
            s = s[: -len(unit)].strip()
            break
    if s in NUMBER_WORDS:
        return NUMBER_WORDS[s]
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+\.0+", s):     # "3.0" is an integer written with a decimal point
        return int(float(s))
    return None


def parse_formula(text: str) -> dict[str, int] | None:
    """Element counts of a molecular formula, or None if the string is not a formula."""
    s = re.sub(r"[\s_{}$\\~]", "", text.translate(SUBSCRIPTS).strip()).rstrip(".")
    if not s:
        return None
    if "+" in s or "-" in s:
        # A charge written in plain text is ambiguous: in "C9H8O42+" the 2 could be four oxygens and a
        # 2+ charge, or forty-two oxygens and a + charge. Every molecule in this dataset is neutral and
        # no ground-truth formula carries a charge (asserted in results/dataset_audit.json), so an answer
        # with a charge is simply not a valid answer here.
        return None
    counts: dict[str, int] = {}
    pos = 0
    while pos < len(s):
        m = ELEMENT.match(s, pos)
        if m is None:
            return None
        counts[m.group(1)] = counts.get(m.group(1), 0) + (int(m.group(2)) if m.group(2) else 1)
        pos = m.end()
    return counts or None


def parse_choice(text: str, candidates: list[str]) -> str | None:
    """A letter A-D, or the SMILES of one candidate written out; returns the letter."""
    s = text.strip().rstrip(".").strip()
    bare = s.strip("()[]*` ").upper()
    if bare in CHOICE_LETTERS:
        return bare
    if len(bare) > 1 and bare[0] in CHOICE_LETTERS and bare[1] in ":)-. ":
        return bare[0]
    mol = Chem.MolFromSmiles(s)
    if mol is not None:
        canonical = Chem.MolToSmiles(mol)
        for letter, cand in zip(CHOICE_LETTERS, candidates):
            if canonical == Chem.MolToSmiles(Chem.MolFromSmiles(cand)):
                return letter
    return None


def parse_for_item(item: Item, answer_text: str):
    """The answer in the comparable form for this item's answer type, or None if it does not parse."""
    if item.answer_type == "integer":
        return parse_integer(answer_text)
    if item.answer_type == "formula":
        return parse_formula(answer_text)
    if item.answer_type == "choice":
        return parse_choice(answer_text, item.molecules)
    raise ValueError(item.answer_type)


def canonical_key(item: Item, answer_text: str) -> str | None:
    """A hashable form of a parsed answer, so equivalent answers group together.

    "H8C9O4" and "C9H8O4" give the same key, and so do "three" and "3". Used for correctness and for
    majority voting, which must count equivalent answers as one.
    """
    parsed = parse_for_item(item, answer_text)
    if parsed is None:
        return None
    if isinstance(parsed, dict):
        return ";".join(f"{el}:{n}" for el, n in sorted(parsed.items()))
    return str(parsed)


def format_reward(item: Item, reply: str) -> float:
    """1.0 if the reply ends with an answer line that parses as the right kind of answer."""
    answer_text = extract_answer(reply)
    if answer_text is None:
        return 0.0
    return 1.0 if parse_for_item(item, answer_text) is not None else 0.0


def correctness_reward(item: Item, reply: str) -> float:
    """1.0 if the answer is the one RDKit computes. Independent of how pretty the reply is."""
    answer_text = extract_answer(reply)
    if answer_text is None:
        return 0.0
    got = canonical_key(item, answer_text)
    if got is None:
        return 0.0
    return 1.0 if got == canonical_key(item, item.answer) else 0.0


def is_correct(item: Item, reply: str) -> bool:
    return correctness_reward(item, reply) == 1.0
