"""Rewards in the shape TRL expects, built on the one verifier in `verify.py`.

TRL calls a reward function with `prompts`, `completions` and every other dataset column as keyword
lists, and expects one float per completion.

Four reward functions, so the controls run through exactly the same machinery as the real arm:
  correctness_and_format   the training reward: correct answer, plus a small payment for the answer line
  correctness_only         for reporting
  format_only              CONTROL: pays for the answer line and ignores the chemistry
  random_reward            CONTROL: pays at random, independent of the reply
"""
from __future__ import annotations

import numpy as np

from .tasks import Item
from .verify import correctness_reward, format_reward

# The answer line is worth this much next to 1.0 for a correct answer, so format alone cannot carry a run.
FORMAT_WEIGHT = 0.2


def _items(completions, answer, task, answer_type, molecules) -> list[tuple[Item, str]]:
    """Rebuild the items from the dataset columns TRL passes through."""
    out = []
    for i, completion in enumerate(completions):
        text = completion if isinstance(completion, str) else completion[-1]["content"]
        out.append((Item(task=task[i], question="", answer=answer[i], answer_type=answer_type[i],
                         molecules=molecules[i]), text))
    return out


def correctness_and_format(completions, answer, task, answer_type, molecules, **kwargs) -> list[float]:
    return [correctness_reward(item, text) + FORMAT_WEIGHT * format_reward(item, text)
            for item, text in _items(completions, answer, task, answer_type, molecules)]


def correctness_only(completions, answer, task, answer_type, molecules, **kwargs) -> list[float]:
    return [correctness_reward(item, text)
            for item, text in _items(completions, answer, task, answer_type, molecules)]


def format_only(completions, answer, task, answer_type, molecules, **kwargs) -> list[float]:
    """CONTROL. A run that improves under this reward did not learn chemistry."""
    return [format_reward(item, text)
            for item, text in _items(completions, answer, task, answer_type, molecules)]


def make_random_reward(seed: int = 0):
    """CONTROL. Bernoulli(0.5) rewards, independent of the reply: the spurious-reward check."""
    rng = np.random.default_rng(seed)

    def random_reward(completions, **kwargs) -> list[float]:
        return [float(rng.integers(0, 2)) for _ in completions]

    random_reward.__name__ = "random_reward"
    return random_reward


REWARDS = {"correctness_and_format": correctness_and_format, "correctness_only": correctness_only,
           "format_only": format_only}
