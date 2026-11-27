"""The lenient answer reading used by the post-hoc format sensitivity analysis.

It may remove decoration around an answer, and nothing else: it must never turn a wrong value into a
right one, and never pull a number out of free text.
"""
from chem_rl.sensitivity import lenient_answer, lenient_correct, strict_parsable
from chem_rl.tasks import Item

HBD = Item(task="hbd", question="q", answer="1", answer_type="integer", molecules=["CCO"])


def test_strips_template_brackets_and_markdown():
    assert lenient_answer("<1>") == "1"
    assert lenient_answer("<your answer> 2") == "2"
    assert lenient_answer("1**") == "1"
    assert lenient_answer("** 0") == "0"
    assert lenient_answer("Answer: <1>") == "1"
    assert lenient_answer("`3`.") == "3"
    assert lenient_answer("\\boxed{2}") == "2"
    assert lenient_answer("$2$") == "2"


def test_leaves_plain_answers_alone():
    assert lenient_answer("2") == "2"
    assert lenient_answer("C9H8O4") == "C9H8O4"
    assert lenient_answer("B") == "B"


def test_does_not_read_numbers_out_of_free_text():
    # Removing decoration leaves words, so the integer parser still rejects it.
    assert lenient_correct(HBD, "blah\nAnswer: 1 (the OH group)") is False
    assert lenient_correct(HBD, "blah\nAnswer: one or two") is False


def test_never_changes_the_value():
    assert lenient_correct(HBD, "x\nAnswer: <2>") is False
    assert lenient_correct(HBD, "x\nAnswer: <1>") is True
    assert lenient_correct(HBD, "x\nAnswer: **1**") is True


def test_no_answer_line_stays_wrong():
    assert lenient_correct(HBD, "the answer is 1") is False


def test_strict_parsable_is_the_format_reward_condition():
    assert strict_parsable(HBD, "x\nAnswer: 1") is True
    assert strict_parsable(HBD, "x\nAnswer: <1>") is False
    assert strict_parsable(HBD, "no line") is False


def test_fixed_extraction_reads_the_line_under_a_final_answer_header():
    from chem_rl.sensitivity import extract_fixed, fixed_correct
    from chem_rl.verify import extract_answer
    reply = "### Final Answer:\nAnswer: 1"
    assert extract_answer(reply) == "Answer: 1"          # the pre-registered verifier's bug
    assert extract_fixed(reply) == "1"
    assert fixed_correct(HBD, reply) is True
    assert extract_fixed("Answer:\n2") == "2"             # an answer on the next line still counts
    assert extract_fixed("the answer: 3\n\nAnswer: 4") == "4"
    assert extract_fixed("x \\boxed{2}") == "2"
    assert extract_fixed("no line here") is None
    assert fixed_correct(HBD, "x\nAnswer: <1>") is False   # decoration is NOT removed by the fix


def test_lenient_handles_a_bracketed_answer_line():
    assert lenient_answer("<Answer: 2>") == "2"


def test_task_aware_guessing_baseline_weights_tasks_by_questions():
    from chem_rl.metrics import task_aware_guessing_baseline
    result = {"overall": {"guessing_baseline": 0.1},
              "by_task": {"a": {"guessing_baseline": 0.5, "n_questions": 100},
                          "b": {"guessing_baseline": 0.2, "n_questions": 300}}}
    assert task_aware_guessing_baseline(result) == 0.275      # (0.5*100 + 0.2*300) / 400
