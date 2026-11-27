"""A lenient reading of the answer line, for one post-hoc sensitivity analysis only.

The pre-registered verifier (`verify.py`) is unchanged and stays the primary metric. This module exists
because the validation scores showed that much of every trained arm's gain could be the model learning to
write a parsable answer line - the base model often copies the template literally (`Answer: <0>`,
`Answer: <your answer> 2`) or leaves markdown around the number (`1**`). Reading those replies leniently
separates "learned the format" from "learned the chemistry".

Two readings, applied in order, so their effects can be told apart:

- `fixed`: the pre-registered extraction with one bug fixed (see `extract_fixed`). Nothing else changes.
- `lenient`: `fixed`, then decoration removed.

The lenient reading removes decoration and nothing else. It never changes a value, and it never pulls a
number out of free text: what is left after the decoration is removed goes through the same parser as
before. Rules: drop a repeated `Answer:` prefix, the literal placeholder `<your answer>`, a `\\boxed{}`
wrapper, and the characters < > * ` $ " and a trailing full stop.
"""
from __future__ import annotations

import re

from .metrics import QuestionSamples
from .tasks import Item
from .verify import canonical_key, extract_answer, parse_for_item

ANSWER_START = re.compile(r"answer\s*:", re.IGNORECASE)
PLACEHOLDER = re.compile(r"<\s*your answer\s*>", re.IGNORECASE)
PREFIX = re.compile(r"^\s*answer\s*:\s*", re.IGNORECASE)
BOXED = re.compile(r"\\boxed\s*\{([^}]*)\}")
DECORATION = str.maketrans("", "", "<>*`$\"")


def extract_fixed(reply: str) -> str | None:
    """The pre-registered extraction with one bug fixed, and nothing else changed.

    `verify.ANSWER_LINE` is `answer\\s*:\\s*(.+)`; `\\s` matches a line break, so a header such as
    "### Final Answer:" swallows the next line and the verifier reads "Answer: 1" instead of "1". Here
    the text after the LAST `Answer:` is used, or the next non-empty line if that text is empty.
    """
    starts = list(ANSWER_START.finditer(reply))
    if starts:
        rest = reply[starts[-1].end():]
        for line in rest.splitlines():
            if line.strip():
                return line.strip()
        return None
    boxed = BOXED.findall(reply)
    return boxed[-1].strip() if boxed else None


def lenient_answer(text: str) -> str:
    s = PLACEHOLDER.sub(" ", text)
    s = BOXED.sub(r"\1", s)
    s = s.translate(DECORATION).strip()
    while PREFIX.match(s):
        s = PREFIX.sub("", s, count=1)
    return s.strip().rstrip(".").strip()


def strict_parsable(item: Item, reply: str) -> bool:
    """The condition the format reward pays for: an answer line that parses as the right kind."""
    text = extract_answer(reply)
    return text is not None and parse_for_item(item, text) is not None


def _matches(item: Item, text: str | None) -> bool:
    if text is None:
        return False
    got = canonical_key(item, text)
    return got is not None and got == canonical_key(item, item.answer)


def fixed_correct(item: Item, reply: str) -> bool:
    """Correct under the pre-registered rule with only the extraction bug fixed."""
    return _matches(item, extract_fixed(reply))


def lenient_parsable(item: Item, reply: str) -> bool:
    text = extract_fixed(reply)
    return text is not None and parse_for_item(item, lenient_answer(text)) is not None


def lenient_correct(item: Item, reply: str) -> bool:
    """Bug fixed AND decoration removed. The value is never changed."""
    text = extract_fixed(reply)
    return _matches(item, None if text is None else lenient_answer(text))


class FixedSamples(QuestionSamples):
    """A question's samples read with the extraction bug fixed (decoration kept)."""

    @property
    def keys(self) -> list[str | None]:
        return [canonical_key(self.item, a) if (a := extract_fixed(r)) is not None else None
                for r in self.replies]


class LenientSamples(QuestionSamples):
    """A question's samples read leniently, so majority voting is not decided by format."""

    @property
    def keys(self) -> list[str | None]:
        return [canonical_key(self.item, lenient_answer(a)) if (a := extract_fixed(r)) is not None
                else None for r in self.replies]
