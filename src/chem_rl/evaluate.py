"""Score one arm on one split: the same code for the base model, the fine-tuned models and the controls.

Reports, per task and overall: pass@1 with a bootstrap confidence interval, the share of replies that
even produced an answer line, and the guessing baseline the score has to beat. With several samples per
question it also reports pass@k, majority-vote@k and the oracle best-of-N.
"""
from __future__ import annotations

import pathlib

import numpy as np

from . import generate as G
from . import metrics as M
from .tasks import Item


def _powers_of_two(n: int) -> list[int]:
    k, out = 1, []
    while k <= n:
        out.append(k)
        k *= 2
    return out


def score(loaded: G.Loaded, items: list[Item], n_samples: int = 1, temperature: float | None = None,
          batch_size: int = 32, max_new_tokens: int = 512, seed: int = 0,
          keep_replies: bool = False) -> dict:
    prompts, owners = [], []
    for index, item in enumerate(items):
        for _ in range(n_samples):
            prompts.append(G.build_prompt(loaded.tokenizer, item.question))
            owners.append(index)
    run = G.generate(loaded, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size,
                     temperature=temperature, seed=seed)
    replies: list[list[str]] = [[] for _ in items]
    for owner, completion in zip(owners, run["completions"]):
        replies[owner].append(completion)
    samples = [M.QuestionSamples(item=item, replies=rs) for item, rs in zip(items, replies)]

    out = {"n_questions": len(items), "n_samples_per_question": n_samples,
           "decoding": run["decoding"], "max_new_tokens": max_new_tokens,
           "share_cut_off_by_the_cap": round(run["share_cut_off"], 4),
           "seconds": round(run["seconds"], 1),
           "completion_tokens_mean": round(float(np.mean(run["completion_tokens"])), 1),
           "by_task": {}, "overall": {}}

    def block(group: list[M.QuestionSamples]) -> dict:
        from .verify import extract_answer
        correct = M.per_question_correct(group)
        ci = M.bootstrap_ci(correct)
        b = {"pass@1": round(ci["mean"], 4), "ci_low": round(ci["ci_low"], 4),
             "ci_high": round(ci["ci_high"], 4), "n_questions": len(group),
             "share_with_an_answer_line": round(float(np.mean(
                 [extract_answer(r) is not None for s in group for r in s.replies])), 4),
             "guessing_baseline": round(M.guessing_baseline(group), 4)}
        if n_samples > 1:
            b["pass@k"] = {str(k): round(M.pass_at_k_mean(group, k), 4)
                           for k in _powers_of_two(n_samples)}
            b["majority@k"] = {str(k): round(M.majority_at_k(group, k, trials=100), 4)
                               for k in _powers_of_two(n_samples)}
            b["best_of_n_oracle"] = round(M.best_of_n_oracle(group, n_samples), 4)
        return b

    for task in sorted({s.item.task for s in samples}):
        out["by_task"][task] = block([s for s in samples if s.item.task == task])
    out["overall"] = block(samples)
    if keep_replies:
        out["replies"] = [r[0] for r in replies] if n_samples == 1 else replies
    out["per_question_correct"] = M.per_question_correct(samples)      # kept for paired comparisons
    out["question_ids"] = [f"{s.item.task}|{s.item.molecules[0]}" for s in samples]
    return out


def load_split(root: pathlib.Path, split: str, per_task: int | None = None,
               seed: int = 0) -> list[Item]:
    from .build import read_jsonl
    items = read_jsonl(root / "data" / f"{split}.jsonl")
    if per_task is None:
        return items
    rng = np.random.default_rng(seed)
    out = []
    for task in sorted({i.task for i in items}):
        pool = [i for i in items if i.task == task]
        take = min(per_task, len(pool))
        out += [pool[i] for i in sorted(rng.choice(len(pool), take, replace=False))]
    return out
