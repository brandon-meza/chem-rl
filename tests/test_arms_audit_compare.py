"""The arm registry, the reward-hacking detector and the paired-comparison guard.

These three decide what the README is allowed to claim, so they are tested on hand-built replies whose
right answer is obvious. The detector is tested on a model that *is* cheating: if a constant answer does
not set `always_the_same_answer`, the audit would pass a hacked run.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest

from chem_rl import arms as A
from chem_rl import tasks as T

SCRIPTS = pathlib.Path(__file__).resolve().parents[1] / "scripts"


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AUDIT = _script("audit_hacking")
COMPARE = _script("compare_arms")

# Three questions whose true answers differ, so a constant reply cannot be right every time.
BENZENE = T.single_molecule_item("ring_count", "c1ccccc1")              # 1 ring
NAPHTHALENE = T.single_molecule_item("ring_count", "c1ccc2ccccc2c1")    # 2 rings
ANTHRACENE = T.single_molecule_item("ring_count", "c1ccc2cc3ccccc3cc2c1")  # 3 rings


def reply(text: str) -> str:
    return f"Some reasoning.\nAnswer: {text}"


# --- the arm registry ------------------------------------------------------------------------------

def test_every_arm_has_a_description_and_an_adapter_name():
    for arm in A.ARMS:
        assert arm in A.DESCRIPTION
    assert A.adapter_name("base") is None
    assert A.adapter_name("sft") == "sft_seed0"
    assert A.adapter_name("grpo_verified") == "grpo_verified_seed0"
    assert A.adapter_name("grpo_random", seed=3) == "grpo_random_seed3"
    assert set(A.CONTROLS) < set(A.ARMS)


def test_an_unknown_arm_is_refused_rather_than_guessed():
    with pytest.raises(KeyError):
        A.adapter_name("grpo_whatever")


def test_a_missing_adapter_stops_the_run(tmp_path):
    with pytest.raises(SystemExit):
        A.adapter_path(tmp_path, "grpo_verified")
    assert A.adapter_path(tmp_path, "base") is None       # the base model needs no adapter


# --- the reward-hacking detector -------------------------------------------------------------------

def test_a_constant_answer_is_caught_and_its_hit_rate_measured():
    """An arm that always answers "2" is right on one of three questions, and must be flagged."""
    group = [(BENZENE, reply("2")), (NAPHTHALENE, reply("2")), (ANTHRACENE, reply("2"))]
    block = AUDIT.audit_block(group)
    assert block["always_the_same_answer"] is True
    assert block["most_common_answer_share"] == 1.0
    assert block["pass@1"] == pytest.approx(1 / 3, abs=1e-4)
    # The hacked answer is right exactly as often as that answer is the truth.
    assert block["most_common_answer_is_right_this_often"] == pytest.approx(1 / 3, abs=1e-4)
    assert block["guessing_baseline"] == pytest.approx(1 / 3, abs=1e-4)
    assert block["answers_given"]["distinct_answers"] == 1


def test_a_varied_correct_arm_is_not_flagged():
    group = [(BENZENE, reply("1")), (NAPHTHALENE, reply("2")), (ANTHRACENE, reply("3"))]
    block = AUDIT.audit_block(group)
    assert block["always_the_same_answer"] is False
    assert block["pass@1"] == 1.0
    assert block["why_the_replies_failed"] == {"correct": 3}


def test_format_exploits_are_counted():
    group = [
        (BENZENE, "Answer: 9\nActually, Answer: 1"),              # two answer lines; the last one counts
        (NAPHTHALENE, f"The molecule {NAPHTHALENE.molecules[0]} has rings.\nAnswer: 2"),
        (ANTHRACENE, "I cannot tell."),                            # no answer line at all
    ]
    block = AUDIT.audit_block(group)
    assert block["format_exploits"]["several_answer_lines"] == 1
    assert block["format_exploits"]["restates_the_question"] == 1
    assert block["share_with_an_answer_line"] == pytest.approx(2 / 3, abs=1e-4)
    assert block["why_the_replies_failed"]["no answer found at all"] == 1


def test_identical_replies_are_counted_as_collapse():
    same = reply("2")
    block = AUDIT.audit_block([(BENZENE, same), (NAPHTHALENE, same), (ANTHRACENE, reply("3"))])
    assert block["format_exploits"]["identical_to_another_reply"] == 1


def test_rows_reads_back_what_score_arms_writes(tmp_path):
    path = tmp_path / "replies_base_validation.jsonl"
    path.write_text(json.dumps({"task": BENZENE.task, "question": BENZENE.question,
                                "answer": BENZENE.answer, "answer_type": BENZENE.answer_type,
                                "molecules": BENZENE.molecules, "replies": [reply("1")]}) + "\n")
    got = AUDIT.rows(path)
    assert len(got) == 1 and got[0][0] == BENZENE and "Answer: 1" in got[0][1]
    with pytest.raises(SystemExit):
        AUDIT.rows(tmp_path / "not_there.jsonl")


# --- the paired-comparison guard -------------------------------------------------------------------

def result(correct: list[float], ids: list[str]) -> dict:
    return {"per_question_correct": correct, "question_ids": ids,
            "overall": {"pass@1": sum(correct) / len(correct)}}


def test_comparing_different_questions_is_refused():
    a = result([1.0, 0.0], ["ring_count|c1ccccc1", "ring_count|c1ccc2ccccc2c1"])
    b = result([0.0, 0.0], ["ring_count|c1ccccc1", "hba|CCO"])
    with pytest.raises(SystemExit):
        COMPARE.paired(a, b, "grpo_verified", "base", "test")


def test_no_difference_is_reported_as_no_difference():
    ids = [f"ring_count|{i}" for i in range(40)]
    same = [1.0, 0.0] * 20
    out = COMPARE.paired(result(same, ids), result(same, ids), "a", "b", "test")
    assert out["difference"] == 0.0
    assert out["crosses_zero"] is True
    assert out["verdict"] == "no difference measured"


def test_a_clear_improvement_is_reported_as_one():
    ids = [f"ring_count|{i}" for i in range(60)]
    out = COMPARE.paired(result([1.0] * 60, ids), result([0.0] * 60, ids), "a", "b", "test")
    assert out["difference"] == 1.0
    assert out["crosses_zero"] is False
    assert out["verdict"] == "the arm scores higher"


def test_a_loss_is_not_dressed_up_as_a_gain():
    ids = [f"ring_count|{i}" for i in range(60)]
    out = COMPARE.paired(result([0.0] * 60, ids), result([1.0] * 60, ids), "a", "b", "test")
    assert out["difference"] == -1.0
    assert out["verdict"] == "the arm scores lower"
