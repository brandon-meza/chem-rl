"""Any arm scored on the test split beyond the three fixed in advance is labelled post hoc."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from compare_arms import is_post_hoc  # noqa: E402


def test_pre_registered_test_arms_are_not_post_hoc():
    assert not is_post_hoc("test", "base", "sft")
    assert not is_post_hoc("test", "grpo_verified", "base")


def test_a_control_on_test_is_post_hoc():
    assert is_post_hoc("test", "grpo_format_only", "base")
    assert is_post_hoc("test", "grpo_verified", "grpo_format_only")


def test_validation_is_never_post_hoc_by_this_rule():
    assert not is_post_hoc("validation", "grpo_format_only", "base")
