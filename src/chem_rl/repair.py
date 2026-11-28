"""Inference-time repair: does a second turn fix wrong answers, and how much does the signal matter?

The model answers, then gets ONE more turn. Three kinds of second turn, from no information to all of it:

  self     "Check your answer." Always asked, no external information. Intrinsic self-correction.
  partial  Asked only when a cheap check fails, and the check never says whether an answer is right.
           It catches a missing or unparsable answer line, and answers that are chemically impossible
           for this molecule (more hydrogen-bond donors than it has atoms other than C and H, or more
           aromatic rings than its aromatic atoms can form). This is the analogue of a dry run in an
           agentic workflow: it can prove an output invalid, never prove it right.
  oracle   Asked only when the verifier says the answer is wrong, and it says so. The verifier is the
           training reward, so this is an upper bound, labelled as an oracle, like best-of-N.

The partial check must never reject a true answer. `false_alarms` measures that over a whole dataset,
and scripts/repair.py refuses to run if it finds any.
"""
from __future__ import annotations

from .tasks import FORMAT_RULE, Item, _mol
from .verify import canonical_key, extract_answer, parse_choice, parse_formula, parse_integer

VARIANTS = ("self", "partial", "oracle")

SELF_PROMPT = ("Check your answer carefully, step by step. If you find a mistake, correct it.\n"
               + FORMAT_RULE)
ORACLE_PROMPT = "Your answer is incorrect. Check your work and give a final answer.\n" + FORMAT_RULE
NO_LINE = "Your reply does not end with a final answer line.\n" + FORMAT_RULE
UNPARSABLE = "Your final answer could not be read as {kind}.\n" + FORMAT_RULE
# Deliberately says neither the bound nor the right answer: only that this answer cannot be right.
IMPOSSIBLE = ("Your answer is not possible for this molecule. Check your work and give a final answer.\n"
              + FORMAT_RULE)
KIND = {"integer": "a whole number", "choice": "one of the letters A, B, C or D",
        "formula": "a molecular formula"}


def heteroatoms(smiles: str) -> int:
    """Heavy atoms that are not carbon. Every RDKit donor or acceptor match is one of these atoms."""
    return sum(a.GetSymbol() not in ("C", "H") for a in _mol(smiles).GetAtoms())


def aromatic_atoms(smiles: str) -> int:
    return sum(a.GetIsAromatic() for a in _mol(smiles).GetAtoms())


def max_aromatic_rings(n_aromatic: int) -> int:
    """An upper bound, not a count: the first aromatic ring needs at least 5 atoms, and each further
    fused ring adds at least 2 new ones."""
    return 0 if n_aromatic < 5 else 1 + (n_aromatic - 5) // 2


def upper_bound(item: Item) -> int | None:
    """The largest answer this molecule allows, computed without the property being asked for."""
    if item.task in ("hbd", "hba"):
        return heteroatoms(item.molecules[0])
    if item.task == "aromatic_ring_count":
        return max_aromatic_rings(aromatic_atoms(item.molecules[0]))
    return None


def partial_check(item: Item, reply: str) -> str | None:
    """None if the reply passes; otherwise the feedback to send. Never reveals the right answer."""
    answer = extract_answer(reply)
    if answer is None:
        return NO_LINE
    if item.answer_type == "integer":
        value = parse_integer(answer)
        if value is None:
            return UNPARSABLE.format(kind=KIND["integer"])
        bound = upper_bound(item)
        if value < 0 or (bound is not None and value > bound):
            return IMPOSSIBLE
        return None
    if item.answer_type == "choice":
        return (None if parse_choice(answer, item.molecules) is not None
                else UNPARSABLE.format(kind=KIND["choice"]))
    if item.answer_type == "formula":
        return None if parse_formula(answer) is not None else UNPARSABLE.format(kind=KIND["formula"])
    return None


def is_right(item: Item, reply: str) -> bool:
    answer = extract_answer(reply)
    return answer is not None and canonical_key(item, answer) == canonical_key(item, item.answer)


def feedback(variant: str, item: Item, first_reply: str) -> str | None:
    """The second-turn message for one question, or None if this variant asks nothing more."""
    if variant == "self":
        return SELF_PROMPT
    if variant == "partial":
        return partial_check(item, first_reply)
    if variant == "oracle":
        return None if is_right(item, first_reply) else ORACLE_PROMPT
    raise KeyError(variant)


def followup_prompt(tokenizer, question: str, first_reply: str, message: str) -> str:
    """The whole conversation so far plus the second-turn message, thinking off as in every arm."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": question}, {"role": "assistant", "content": first_reply},
         {"role": "user", "content": message}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)


def false_alarms(items: list[Item]) -> list[Item]:
    """Questions whose TRUE answer the partial check would reject. Must be empty."""
    return [it for it in items if partial_check(it, f"Answer: {it.answer}") is not None]


def flips(first: list[bool], final: list[bool]) -> dict[str, int]:
    """How the second turn moved each question. Self-correction is often net zero or worse; this
    shows whether a small net change hides many changes in both directions."""
    pairs = list(zip(first, final))
    return {"wrong_to_right": sum(not a and b for a, b in pairs),
            "right_to_wrong": sum(a and not b for a, b in pairs),
            "stayed_right": sum(a and b for a, b in pairs),
            "stayed_wrong": sum(not a and not b for a, b in pairs)}
