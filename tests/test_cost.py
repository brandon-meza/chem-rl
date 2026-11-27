"""The accuracy-against-cost comparison, on numbers that can be checked by hand."""
from __future__ import annotations

import pytest

from chem_rl import cost as C

IDS = ["hba|CCO", "hbd|CCN", "logp_choice|c1ccccc1"]


def score(majority: dict[str, float], tokens: float, seconds: float, n_questions: int = 100,
          n_samples: int = 16, ids=IDS, decoding: str = "sampled T=1.0 top_p=0.95",
          pass_at_k: dict[str, float] | None = None) -> dict:
    return {"result": {"n_questions": n_questions, "n_samples_per_question": n_samples,
                       "completion_tokens_mean": tokens, "seconds": seconds, "decoding": decoding,
                       "question_ids": ids,
                       "overall": {"majority@k": majority, "pass@k": pass_at_k or majority}}}


def test_smallest_k_reaching():
    curve = {"1": 0.10, "2": 0.15, "4": 0.22, "8": 0.30}
    assert C.smallest_k_reaching(curve, 0.22) == 4          # an exact match counts
    assert C.smallest_k_reaching(curve, 0.05) == 1
    assert C.smallest_k_reaching(curve, 0.31) is None       # never reached
    # keys are strings and must be ordered as numbers, not as text ("16" < "2" as text)
    assert C.smallest_k_reaching({"16": 0.5, "2": 0.2, "1": 0.1}, 0.4) == 16


def test_per_sample_cost_divides_by_every_sample():
    s = score({"1": 0.1}, tokens=400.0, seconds=1600.0, n_questions=100, n_samples=16)
    assert C.per_sample_cost(s) == {"tokens": 400.0, "seconds": 1.0}


def test_break_even_by_hand():
    # 3,600 s of training, saving 3.5 s per question -> 1,028.6 questions
    assert C.break_even_questions(3600.0, 4.0, 0.5) == pytest.approx(3600 / 3.5)
    assert C.break_even_questions(3600.0, 1.0, 1.0) is None     # no saving: never repaid
    assert C.break_even_questions(3600.0, 0.5, 1.0) is None     # arm dearer: never repaid


def test_compare_finds_the_match_and_the_break_even():
    base = score({"1": 0.10, "2": 0.14, "4": 0.21, "8": 0.26, "16": 0.30},
                 tokens=400.0, seconds=1600.0)                  # 1.0 s and 400 tokens per sample
    arm = score({"1": 0.20, "2": 0.24, "4": 0.27, "8": 0.29, "16": 0.31},
                tokens=200.0, seconds=800.0)                    # 0.5 s and 200 tokens per sample
    out = C.compare(base, arm, train_seconds=3600.0, arm_name="grpo")
    assert out["smallest_base_k_matching_the_arm"] == 4         # 0.21 >= 0.20, 0.14 < 0.20
    assert out["base_cost_at_match"] == {"tokens_per_question": 1600.0, "seconds_per_question": 4.0}
    assert out["arm_cost"] == {"tokens_per_question": 200.0, "seconds_per_question": 0.5}
    assert out["break_even_questions"] == round(3600 / 3.5)
    assert out["reply_length_ratio_arm_over_base"] == 0.5
    assert [r["tokens_per_question"] for r in out["curves"]["base"]] == [400, 800, 1600, 3200, 6400]


def test_compare_says_when_voting_never_catches_up():
    base = score({"1": 0.10, "16": 0.15}, tokens=400.0, seconds=1600.0)
    arm = score({"1": 0.20, "16": 0.25}, tokens=200.0, seconds=800.0)
    out = C.compare(base, arm, train_seconds=3600.0)
    assert out["smallest_base_k_matching_the_arm"] is None
    assert out["break_even_questions"] is None
    assert "did not reach" in out["verdict"]


def test_compare_says_when_training_is_never_repaid():
    # the base model already matches with one sample, and costs no more: training buys nothing here
    base = score({"1": 0.20, "16": 0.30}, tokens=200.0, seconds=800.0)
    arm = score({"1": 0.20, "16": 0.30}, tokens=200.0, seconds=800.0)
    out = C.compare(base, arm, train_seconds=3600.0)
    assert out["smallest_base_k_matching_the_arm"] == 1
    assert out["break_even_questions"] is None
    assert "never repaid" in out["verdict"]


def test_pass_at_k_is_never_used_as_a_strategy():
    """pass@k needs an oracle. A generous pass@k must not move the match point."""
    oracle = {"1": 0.10, "2": 0.25, "4": 0.40, "8": 0.55, "16": 0.70}
    base = score({"1": 0.10, "2": 0.12, "4": 0.14, "8": 0.16, "16": 0.18},
                 tokens=400.0, seconds=1600.0, pass_at_k=oracle)
    arm = score({"1": 0.20, "16": 0.30}, tokens=200.0, seconds=800.0)
    out = C.compare(base, arm, train_seconds=3600.0)
    assert out["smallest_base_k_matching_the_arm"] is None     # pass@k reaches 0.20 at k=2; voting never


def test_compare_refuses_different_questions_or_decoding():
    base = score({"1": 0.1}, tokens=400.0, seconds=1600.0)
    with pytest.raises(ValueError, match="same questions"):
        C.compare(base, score({"1": 0.2}, 200.0, 800.0, ids=IDS[::-1]), 3600.0)
    with pytest.raises(ValueError, match="matched decoding"):
        C.compare(base, score({"1": 0.2}, 200.0, 800.0, decoding="greedy"), 3600.0)
