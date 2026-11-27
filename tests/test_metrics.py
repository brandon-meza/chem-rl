"""The estimators are checked against values that can be worked out by hand."""
from __future__ import annotations

import math

import pytest

from chem_rl import metrics as M
from chem_rl import tasks as T

RINGS = T.single_molecule_item("ring_count", "c1ccc2ccccc2c1")      # the answer is 2


def samples(replies: list[str], item=RINGS) -> M.QuestionSamples:
    return M.QuestionSamples(item=item, replies=replies)


def test_pass_at_k_matches_the_formula_by_hand():
    assert M.pass_at_k(10, 0, 1) == 0.0            # never correct
    assert M.pass_at_k(10, 10, 1) == 1.0           # always correct
    assert M.pass_at_k(2, 1, 1) == pytest.approx(0.5)
    # c=1, n=4, k=2: 1 - C(3,2)/C(4,2) = 1 - 3/6
    assert M.pass_at_k(4, 1, 2) == pytest.approx(0.5)
    # c=2, n=5, k=3: 1 - C(3,3)/C(5,3) = 1 - 1/10
    assert M.pass_at_k(5, 2, 3) == pytest.approx(0.9)
    for n, c in ((8, 3), (16, 1), (20, 7)):
        for k in (1, 2, 4, 8):
            expected = 1 - math.comb(n - c, k) / math.comb(n, k) if n - c >= k else 1.0
            assert M.pass_at_k(n, c, k) == pytest.approx(expected)


def test_pass_at_k_rises_with_k_and_refuses_k_above_n():
    values = [M.pass_at_k(16, 3, k) for k in (1, 2, 4, 8, 16)]
    assert values == sorted(values)
    with pytest.raises(ValueError):
        M.pass_at_k(4, 1, 5)


def test_counting_correct_replies_groups_equivalent_answers():
    s = samples(["Answer: 2", "Answer: two", "Answer: 2 rings", "Answer: 3", "no answer here"])
    assert s.n_samples == 5
    assert s.n_correct == 3
    formula = T.single_molecule_item("formula", "CC(=O)Oc1ccccc1C(=O)O")
    f = M.QuestionSamples(item=formula, replies=["Answer: C9H8O4", "Answer: H8C9O4", "Answer: C9H8O5"])
    assert f.n_correct == 2                        # the first two are the same formula written differently


def test_majority_vote_beats_a_single_sample_when_the_truth_is_the_mode():
    s = samples(["Answer: 2", "Answer: 2", "Answer: 3"])
    assert M.majority_at_k([s], k=3, trials=50) == 1.0        # 2 wins every vote
    assert M.pass_at_k_mean([s], k=1) == pytest.approx(2 / 3)
    wrong_mode = samples(["Answer: 3", "Answer: 3", "Answer: 2"])
    assert M.majority_at_k([wrong_mode], k=3, trials=50) == 0.0


def test_unparsable_replies_abstain_instead_of_voting():
    s = samples(["Answer: 2", "nothing useful", "also nothing"])
    assert M.majority_at_k([s], k=3, trials=50) == 1.0        # the one real vote decides
    none_at_all = samples(["nothing", "nothing", "nothing"])
    assert M.majority_at_k([none_at_all], k=3, trials=50) == 0.0


def test_best_of_n_is_an_upper_bound_on_pass_at_1():
    s = samples(["Answer: 3", "Answer: 2", "Answer: 5", "Answer: 7"])
    assert M.best_of_n_oracle([s], 4) == 1.0                  # the verifier can find the one correct sample
    assert M.pass_at_k_mean([s], 1) == pytest.approx(0.25)


def test_bootstrap_ci_brackets_the_mean_and_collapses_on_constant_data():
    out = M.bootstrap_ci([1.0] * 20 + [0.0] * 20, resamples=2000, seed=0)
    assert out["ci_low"] < out["mean"] < out["ci_high"]
    assert out["mean"] == pytest.approx(0.5)
    constant = M.bootstrap_ci([1.0] * 10, resamples=500, seed=0)
    assert constant["ci_low"] == constant["ci_high"] == 1.0


def test_a_paired_comparison_of_an_arm_with_itself_measures_no_difference():
    a = [1.0, 0.0, 1.0, 1.0, 0.0] * 10
    out = M.paired_difference(a, a, resamples=2000, seed=0)
    assert out["mean"] == 0.0 and out["crosses_zero"]
    better = [1.0] * 50
    out2 = M.paired_difference(better, a, resamples=2000, seed=0)
    assert out2["mean"] > 0 and not out2["crosses_zero"]
    with pytest.raises(ValueError):
        M.paired_difference([1.0, 0.0], [1.0])


def test_guessing_baseline_is_the_share_of_the_most_common_true_answer():
    items = [T.single_molecule_item("ring_count", s) for s in
             ("c1ccccc1", "c1ccccc1", "c1ccc2ccccc2c1", "CCO")]      # answers 1, 1, 2, 0
    s = [M.QuestionSamples(item=i, replies=["Answer: 1"]) for i in items]
    assert M.guessing_baseline(s) == pytest.approx(0.5)
