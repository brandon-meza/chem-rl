"""G1 feasibility gate: can this project run inside its compute budget on one consumer GPU?

Measures, and writes results/feasibility.json:
  1. model load, parameter count, whether the chat template really turns thinking off
  2. batched generation throughput and peak memory at several batch sizes
  3. a short GRPO run (a few steps, LoRA, transformers generation) -> seconds per step, peak memory
  4. what the planned runs would cost at that rate, against the budget in docs/PROTOCOL.md

No result from this script decides anything about the model; it decides only the sizes that fit.

    python scripts/feasibility.py [--steps 3] [--budget-hours 24]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chem_rl import build as B            # noqa: E402
from chem_rl import generate as G         # noqa: E402
from chem_rl import rewards as R          # noqa: E402
from chem_rl import verify as V           # noqa: E402

# The planned runs, so the gate reports a budget rather than a bare rate.
PLANNED = {"rejection_sampling_generation": {"prompts": 8000, "samples_each": 4},
           "grpo": {"steps": 500}, "grpo_random_reward_control": {"steps": 500},
           "grpo_format_only_control": {"steps": 500},
           "evaluation_samples": {"prompts": 3500, "samples_each": 16}}


def main(steps: int, budget_hours: float, num_generations: int, max_completion_length: int,
         model_id: str) -> None:
    out: dict = {"gpu": torch.cuda.get_device_name(0),
                 "capability": list(torch.cuda.get_device_capability(0)),
                 "budget_hours": budget_hours, "planned_runs": PLANNED}

    loaded = G.load(model_id)
    out["model"] = {"id": loaded.model_id, "parameters": loaded.n_parameters,
                    "load_seconds": round(loaded.load_seconds, 2),
                    "thinking_flag_changes_the_prompt": loaded.thinking_disabled}

    items = B.read_jsonl(ROOT / "data" / "validation.jsonl")
    rng = np.random.default_rng(0)
    sample = [items[i] for i in rng.choice(len(items), 32, replace=False)]
    prompts = [G.build_prompt(loaded.tokenizer, it.question) for it in sample]
    out["prompt_tokens_mean"] = float(np.mean([len(loaded.tokenizer(p).input_ids) for p in prompts]))

    out["generation"] = {}
    for bs in (8, 16, 32):
        r = G.generate(loaded, prompts, max_new_tokens=max_completion_length, batch_size=bs, seed=0)
        done = [V.extract_answer(c) is not None for c in r["completions"]]
        correct = [V.is_correct(it, c) for it, c in zip(sample, r["completions"])]
        out["generation"][f"batch_{bs}"] = {
            "sequences": len(prompts), "seconds": round(r["seconds"], 2),
            "tokens_per_second": round(r["tokens_per_second"], 1),
            "sequences_per_second": round(r["sequences_per_second"], 3),
            "peak_memory_gb": round(r["peak_memory_gb"], 2),
            "share_with_an_answer_line": round(float(np.mean(done)), 3),
            "share_correct_greedy": round(float(np.mean(correct)), 3)}
        print(f"batch {bs}: {r['tokens_per_second']:.0f} tok/s, peak {r['peak_memory_gb']:.2f} GB, "
              f"answer line in {100 * np.mean(done):.0f}%, correct {100 * np.mean(correct):.0f}%")

    # One example reply, kept verbatim, so the format of what comes back is on the record.
    out["example_reply"] = {"question": sample[0].question, "truth": sample[0].answer,
                            "reply": r["completions"][0][:1200]}

    del loaded
    torch.cuda.empty_cache()
    out["grpo_smoke"] = grpo_smoke(steps, num_generations, max_completion_length, model_id)

    sec_per_step = out["grpo_smoke"].get("seconds_per_step")
    if sec_per_step:
        gen_rate = max(v["sequences_per_second"] for v in out["generation"].values())
        hours = {"grpo_500_steps": 500 * sec_per_step / 3600,
                 "three_grpo_runs_500_steps": 3 * 500 * sec_per_step / 3600,
                 "rejection_sampling_generation":
                     PLANNED["rejection_sampling_generation"]["prompts"] *
                     PLANNED["rejection_sampling_generation"]["samples_each"] / gen_rate / 3600,
                 "evaluation_samples":
                     PLANNED["evaluation_samples"]["prompts"] *
                     PLANNED["evaluation_samples"]["samples_each"] / gen_rate / 3600}
        hours["total_estimate"] = (hours["three_grpo_runs_500_steps"] +
                                   hours["rejection_sampling_generation"] + hours["evaluation_samples"])
        out["budget"] = {k: round(v, 2) for k, v in hours.items()}
        out["fits_budget"] = bool(hours["total_estimate"] <= budget_hours)
    (ROOT / "results").mkdir(exist_ok=True)
    tag = model_id.split("/")[-1]
    name = "feasibility.json" if model_id == G.MODEL_ID else f"feasibility_{tag}.json"
    (ROOT / "results" / name).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("model", "budget", "fits_budget") if k in out}, indent=2))


def grpo_smoke(steps: int, num_generations: int, max_completion_length: int,
               model_id: str = G.MODEL_ID) -> dict:
    """A few real GRPO steps with LoRA, to get seconds per step and peak memory."""
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    tok = AutoTokenizer.from_pretrained(model_id)
    items = B.read_jsonl(ROOT / "data" / "train.jsonl")
    rng = np.random.default_rng(0)
    pick = [items[i] for i in rng.choice(len(items), 64, replace=False)]
    ds = Dataset.from_list([{"prompt": G.build_prompt(tok, it.question), "answer": it.answer,
                             "task": it.task, "answer_type": it.answer_type,
                             "molecules": it.molecules} for it in pick])

    runs = ROOT / "runs" / "feasibility"
    cfg = GRPOConfig(output_dir=str(runs), per_device_train_batch_size=num_generations,
                     num_generations=num_generations, max_completion_length=max_completion_length,
                     max_steps=steps, logging_steps=1, save_strategy="no", report_to=[],
                     bf16=True, use_vllm=False, learning_rate=1e-5, temperature=1.0)
    trainer = GRPOTrainer(model=model_id, reward_funcs=[R.correctness_and_format], args=cfg,
                         train_dataset=ds,
                         peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                                                target_modules="all-linear", task_type="CAUSAL_LM"))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        trainer.train()
    except Exception as exc:                      # a failed gate is a result, not a crash
        return {"error": f"{type(exc).__name__}: {exc}"[:500], "steps_requested": steps}
    seconds = time.perf_counter() - t0
    history = [h for h in trainer.state.log_history if "reward" in h]
    return {"steps": steps, "num_generations": num_generations,
            "max_completion_length": max_completion_length,
            "seconds_total": round(seconds, 1), "seconds_per_step": round(seconds / steps, 2),
            "rollouts_per_minute": round(60 * steps * num_generations / seconds, 1),
            "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
            "generation_backend": "transformers (use_vllm=False)",
            "reward_mean_by_step": [round(h.get("reward", float("nan")), 4) for h in history],
            "completion_length_by_step": [h.get("completions/mean_length") for h in history],
            "trl_defaults_used": {"loss_type": cfg.loss_type, "beta_kl": cfg.beta,
                                  "scale_rewards": cfg.scale_rewards, "epsilon": cfg.epsilon}}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--budget-hours", type=float, default=24.0)
    p.add_argument("--num-generations", type=int, default=8)
    p.add_argument("--max-completion-length", type=int, default=256)
    p.add_argument("--model", default=G.MODEL_ID)
    a = p.parse_args()
    main(a.steps, a.budget_hours, a.num_generations, a.max_completion_length, a.model)
