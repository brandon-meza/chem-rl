"""The arms of the experiment and where each one's weights live.

One definition, read by the scoring script, the comparison script and the audit, so an arm cannot be
described one way in one results file and another way in the next.
"""
from __future__ import annotations

import pathlib

ARMS = ("base", "sft", "grpo_verified", "grpo_random", "grpo_format_only")
CONTROLS = ("grpo_random", "grpo_format_only")

DESCRIPTION = {
    "base": "the untrained model, zero-shot",
    "sft": "rejection-sampling SFT: LoRA on the model's own replies that the verifier marked correct",
    "grpo_verified": "GRPO with the verifier as the reward (correctness + 0.2 x format)",
    "grpo_random": "CONTROL: GRPO with a Bernoulli(0.5) reward independent of the reply",
    "grpo_format_only": "CONTROL: GRPO paying only for a parsable answer line, chemistry ignored",
}


def adapter_name(arm: str, seed: int = 0) -> str | None:
    """The `runs/` directory holding this arm's LoRA weights; None for the untrained base model."""
    if arm not in ARMS:
        raise KeyError(f"unknown arm {arm!r}; known arms are {', '.join(ARMS)}")
    if arm == "base":
        return None
    if arm == "sft":
        return f"sft_seed{seed}"
    return f"{arm}_seed{seed}"          # grpo_<reward>_seed<N>, as scripts/grpo.py writes it


def adapter_path(root: pathlib.Path, arm: str, seed: int = 0) -> pathlib.Path | None:
    name = adapter_name(arm, seed)
    if name is None:
        return None
    path = root / "runs" / name
    if not (path / "adapter_config.json").exists():
        raise SystemExit(f"arm {arm!r} has no trained adapter at {path}: run its training step first")
    return path
