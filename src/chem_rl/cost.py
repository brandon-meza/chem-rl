"""Accuracy against cost: when does post-training pay for itself, against sampling more at inference?

A trained model costs GPU time once; a base model with majority voting costs more at every question.
This module finds where those meet.

Only strategies that return ONE answer per question, and so could actually be deployed, are compared:
majority vote over k samples, where k=1 is a single sample. **pass@k is deliberately absent.** It counts
a question as solved if any of k samples is right, which needs an oracle to say which one; it is an
upper bound, not a strategy, and putting it on a cost curve would compare a deployable model against
one that cheats.

Two cost units, kept apart:
  tokens   generated tokens per question. Portable across hardware; used for the curves.
  seconds  measured GPU-seconds per question on this machine. The only unit training cost comes in, so
           it is the one the break-even point is computed in, and it is specific to this GPU.
"""
from __future__ import annotations


def smallest_k_reaching(curve: dict[str, float], target: float) -> int | None:
    """The smallest k whose majority@k is at least `target`; None if no k up to the largest measured."""
    for k in sorted(int(x) for x in curve):
        if curve[str(k)] >= target:
            return k
    return None


def per_sample_cost(score: dict) -> dict[str, float]:
    """Mean generated tokens and GPU-seconds for ONE sample, from a sampled score file."""
    r = score["result"]
    n = r["n_questions"] * r["n_samples_per_question"]
    if n <= 0:
        raise ValueError("score file has no samples")
    return {"tokens": float(r["completion_tokens_mean"]), "seconds": float(r["seconds"]) / n}


def break_even_questions(train_seconds: float, reference_seconds_per_question: float,
                         arm_seconds_per_question: float) -> float | None:
    """Questions after which a one-off training cost is repaid by cheaper inference.

    None when the trained arm is not cheaper per question: then training is never repaid in compute,
    whatever it does for accuracy.
    """
    saving = reference_seconds_per_question - arm_seconds_per_question
    if saving <= 0:
        return None
    return train_seconds / saving


def compare(base: dict, arm: dict, train_seconds: float, arm_name: str = "arm") -> dict:
    """Base-model majority voting against a trained arm's single sample, on the same questions.

    The matched point is the smallest k at which base voting is at least as accurate as the arm's
    single sample. Base at that k is then never worse than the arm, so comparing their costs there is
    fair to the base model.
    """
    b, a = base["result"], arm["result"]
    if b["question_ids"] != a["question_ids"]:
        raise ValueError("cost comparison needs both arms scored on the same questions in the same order")
    if b["decoding"] != a["decoding"]:
        raise ValueError(f"cost comparison needs matched decoding: {b['decoding']!r} vs {a['decoding']!r}")
    base_curve, arm_curve = b["overall"]["majority@k"], a["overall"]["majority@k"]
    bs, as_ = per_sample_cost(base), per_sample_cost(arm)
    target = arm_curve["1"]
    k_star = smallest_k_reaching(base_curve, target)

    def rows(curve: dict[str, float], unit: dict[str, float]) -> list[dict]:
        return [{"k": int(k), "accuracy": curve[k],
                 "tokens_per_question": round(int(k) * unit["tokens"], 1),
                 "seconds_per_question": round(int(k) * unit["seconds"], 4)}
                for k in sorted(curve, key=int)]

    out: dict = {
        "arm": arm_name, "decoding": b["decoding"], "n_questions": b["n_questions"],
        "per_sample": {"base": {k: round(v, 4) for k, v in bs.items()},
                       arm_name: {k: round(v, 4) for k, v in as_.items()}},
        "reply_length_ratio_arm_over_base": round(as_["tokens"] / bs["tokens"], 4),
        "curves": {"base": rows(base_curve, bs), arm_name: rows(arm_curve, as_)},
        "arm_single_sample_accuracy": target,
        "base_single_sample_accuracy": base_curve["1"],
        "train_seconds": train_seconds,
        "smallest_base_k_matching_the_arm": k_star,
        "largest_k_measured": max(int(k) for k in base_curve),
    }
    if k_star is None:
        out["base_cost_at_match"] = None
        out["break_even_questions"] = None
        out["verdict"] = (f"base-model majority voting did not reach the {arm_name} arm's single-sample "
                          f"accuracy at any k up to {out['largest_k_measured']}: at this budget, "
                          "test-time sampling cannot buy what training bought")
        return out
    base_seconds = k_star * bs["seconds"]
    out["base_cost_at_match"] = {"tokens_per_question": round(k_star * bs["tokens"], 1),
                                 "seconds_per_question": round(base_seconds, 4)}
    out["arm_cost"] = {"tokens_per_question": round(as_["tokens"], 1),
                       "seconds_per_question": round(as_["seconds"], 4)}
    be = break_even_questions(train_seconds, base_seconds, as_["seconds"])
    out["break_even_questions"] = None if be is None else round(be)
    if be is None:
        out["verdict"] = (f"base voting matches the arm at k={k_star} and costs no more per question, "
                          "so the training is never repaid in compute")
    else:
        out["verdict"] = (f"base voting needs k={k_star} to match the arm; the arm's training is repaid "
                          f"after about {round(be):,} questions on this GPU")
    return out
