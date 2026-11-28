"""How every arm is scored. Written before any model was run, so the measurement cannot be chosen to suit
a result.

  pass@1                 share of questions answered correctly by one sample
  pass@k                 chance that at least one of k samples is correct, using the unbiased estimator
                         1 - C(n-c, k) / C(n, k) from Chen et al. 2021, not the share of questions with
                         at least one correct sample among k (which is biased upward for small n)
  majority@k             accuracy of a majority vote over k samples, with equivalent answers grouped
  best-of-N (oracle)     accuracy when the verifier picks the best of N samples. The verifier is the
                         training reward, so this is an upper bound, not a usable method; it is always
                         labelled as an oracle.
  bootstrap_ci           percentile confidence interval of a mean, resampling questions
  paired_difference      mean difference between two arms on the same questions, with its own CI
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tasks import Item
from .verify import canonical_key


@dataclass
class QuestionSamples:
    """One question and the replies an arm produced for it."""
    item: Item
    replies: list[str]

    @property
    def keys(self) -> list[str | None]:
        from .verify import extract_answer
        return [canonical_key(self.item, a) if (a := extract_answer(r)) is not None else None
                for r in self.replies]

    @property
    def truth_key(self) -> str:
        return canonical_key(self.item, self.item.answer)

    @property
    def n_samples(self) -> int:
        return len(self.replies)

    @property
    def n_correct(self) -> int:
        return sum(k == self.truth_key for k in self.keys)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimate that at least one of k samples is correct, given c correct out of n."""
    if k > n:
        raise ValueError(f"pass@{k} needs at least {k} samples, got {n}")
    if n - c < k:
        return 1.0
    # 1 - C(n-c, k)/C(n, k), computed as a product so it never overflows
    return float(1.0 - np.prod([(n - c - i) / (n - i) for i in range(k)]))


def pass_at_k_mean(samples: list[QuestionSamples], k: int) -> float:
    return float(np.mean([pass_at_k(s.n_samples, s.n_correct, k) for s in samples]))


def majority_at_k(samples: list[QuestionSamples], k: int, trials: int = 200, seed: int = 0) -> float:
    """Accuracy of a majority vote over k samples drawn without replacement, averaged over trials.

    Unparsable replies abstain rather than vote. A tie is broken by the answer that appeared first in the
    drawn subset, which is the fairest cheap rule: it does not look at the truth.
    """
    rng = np.random.default_rng(seed)
    scores = []
    for s in samples:
        if s.n_samples < k:
            raise ValueError(f"majority@{k} needs at least {k} samples, got {s.n_samples}")
        keys = s.keys
        hits = 0
        for _ in range(trials):
            picked = [keys[i] for i in rng.choice(s.n_samples, k, replace=False)]
            votes: dict[str, int] = {}
            for key in picked:
                if key is not None:
                    votes[key] = votes.get(key, 0) + 1
            if votes:
                best = max(votes.values())
                first = next(k2 for k2 in picked if k2 is not None and votes[k2] == best)
                hits += first == s.truth_key
        scores.append(hits / trials)
    return float(np.mean(scores))


def best_of_n_oracle(samples: list[QuestionSamples], n: int) -> float:
    """Share of questions where at least one of n samples is correct - the verifier choosing the winner."""
    return pass_at_k_mean(samples, n)


def bootstrap_ci(values: list[float], resamples: int = 10_000, seed: int = 0,
                 alpha: float = 0.05) -> dict[str, float]:
    """Mean of per-question values with a percentile confidence interval, resampling the questions."""
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(arr, size=(resamples, arr.size), replace=True).mean(axis=1)
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(arr.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "n_questions": int(arr.size), "resamples": resamples}


def paired_difference(a: list[float], b: list[float], resamples: int = 10_000, seed: int = 0,
                      alpha: float = 0.05) -> dict[str, float | bool]:
    """Mean of (a - b) on the same questions, with a CI. `crosses_zero` means no difference was measured."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape:
        raise ValueError("paired comparison needs the same questions in both arms")
    diff = x - y
    out = bootstrap_ci(list(diff), resamples=resamples, seed=seed, alpha=alpha)
    out["crosses_zero"] = bool(out["ci_low"] <= 0.0 <= out["ci_high"])
    return out


def per_question_correct(samples: list[QuestionSamples]) -> list[float]:
    """1.0 / 0.0 per question from the first sample: the paired unit for pass@1 comparisons."""
    return [float(s.keys[0] == s.truth_key) for s in samples]


def guessing_baseline(samples: list[QuestionSamples]) -> float:
    """What the most common true answer alone would score: the floor any real result must beat."""
    counts: dict[str, int] = {}
    for s in samples:
        counts[s.truth_key] = counts.get(s.truth_key, 0) + 1
    return max(counts.values()) / len(samples) if samples else 0.0


def task_aware_guessing_baseline(result: dict) -> float:
    """The overall guessing baseline for a result that spans several tasks.

    A guesser knows which task it is answering, so it gives each task's most common answer. That scores
    the question-weighted mean of the per-task baselines. The pooled `overall.guessing_baseline` in the
    score files (the most common answer across all tasks at once) is lower and is not used for claims.
    """
    blocks = result["by_task"].values()
    n = sum(b["n_questions"] for b in blocks)
    return round(sum(b["guessing_baseline"] * b["n_questions"] for b in blocks) / n, 4)
