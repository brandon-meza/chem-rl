"""A deliberately lax reader, used for diagnosis only - never as a reward.

The protocol's verifier requires an `Answer:` line, and that stays the measured quantity. But when a
model scores zero on a task, two very different things can be happening: it does not know the chemistry,
or it knows it and writes the answer in prose ("the molecular formula is **C12H12O2**"). Telling those
apart changes what the project should do next, so this module reads the answer out of free text and the
difference is reported as a diagnostic beside the real score.

Nothing here is ever wired into training or into a headline number.
"""
from __future__ import annotations

import re

from .tasks import CHOICE_LETTERS, Item
from .verify import NUMBER_WORDS, SUBSCRIPTS, canonical_key, extract_answer, parse_formula, parse_integer

FORMULA_LIKE = re.compile(r"(?:[A-Z][a-z]?\d*){2,}")
INTEGER_LIKE = re.compile(r"\d+")
LETTER_LIKE = re.compile(r"\b([A-D])\b")


def lenient_answer(item: Item, reply: str) -> str | None:
    """The answer this reply seems to give, read as generously as is still unambiguous."""
    strict = extract_answer(reply)
    if strict is not None:
        return strict
    text = reply.translate(SUBSCRIPTS).replace("*", "").replace("`", "")
    if item.answer_type == "formula":
        hits = [h for h in FORMULA_LIKE.findall(text) if parse_formula(h) is not None]
        return hits[-1] if hits else None
    if item.answer_type == "integer":
        words = [w for w in re.findall(r"[a-z]+", text.lower()) if w in NUMBER_WORDS]
        digits = INTEGER_LIKE.findall(text)
        if digits:
            return digits[-1]
        return words[-1] if words else None
    if item.answer_type == "choice":
        letters = LETTER_LIKE.findall(text)
        return letters[-1] if letters else None
    return None


def lenient_correct(item: Item, reply: str) -> bool:
    answer = lenient_answer(item, reply)
    if answer is None:
        return False
    got = canonical_key(item, answer)
    return got is not None and got == canonical_key(item, item.answer)


def split_the_failure(item: Item, reply: str) -> str:
    """Why this reply did not score: no answer at all, the format, or the chemistry."""
    if canonical_key(item, extract_answer(reply) or "") == canonical_key(item, item.answer):
        return "correct"
    if lenient_correct(item, reply):
        return "right answer, wrong format"
    if extract_answer(reply) is None and lenient_answer(item, reply) is None:
        return "no answer found at all"
    return "wrong answer"


# A number word may also be the start of a longer word; parse_integer handles the rest.
assert parse_integer("3") == 3
