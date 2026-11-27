"""G4: the GRPO arm and its two controls, from one script so they differ only in the reward.

    python scripts/grpo.py --reward verified          # the real arm: correctness + 0.2 x format
    python scripts/grpo.py --reward random            # CONTROL: reward independent of the reply
    python scripts/grpo.py --reward format_only       # CONTROL: pays for the answer line only

The real arm passes correctness and format as two reward functions with weights 1.0 and 0.2, so their
sum is the training reward and TRL logs each one separately: the reward curve then shows whether the
model is learning chemistry or only learning to emit an answer line.

Everything else is identical between the three: same questions, same prompt text, same schedule, same
LoRA, same seed. Settings and curves are written to results/grpo_<reward>_seed<N>.json.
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
from chem_rl import evaluate as E        # noqa: E402
from chem_rl import generate as G        # noqa: E402
from chem_rl import rewards as R         # noqa: E402

REWARDS = {
    "verified": ("correctness + 0.2 x format", lambda seed: ([R.correctness_only, R.format_only],
                                                             [1.0, R.FORMAT_WEIGHT])),
    "format_only": ("CONTROL: the answer line only, chemistry ignored",
                    lambda seed: ([R.format_only], [1.0])),
    "random": ("CONTROL: Bernoulli(0.5), independent of the reply",
               lambda seed: ([R.make_random_reward(seed)], [1.0])),
}


def main(a: argparse.Namespace) -> None:
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    sel = G.selection()
    model_id, tasks = sel["chosen_model"], sel["tasks"]
    cap = G.chosen_cap(model_id)      # not a flag: a cap from the wrong model wasted a run once
    items = [i for i in E.load_split(ROOT, "train") if i.task in tasks]
    rng = np.random.default_rng(a.seed)
    # The POOL the trainer draws from: steps x num_generations questions, no repeats. It is not what a
    # run sees. per_device_train_batch_size counts completions, and it equals num_generations, so each
    # step is ONE question sampled num_generations times: a run sees `steps` questions (250), not the
    # pool. Kept as it is so the recorded runs stay reproducible; `questions_used` below is the pool.
    need = a.steps * a.num_generations
    pick = [items[i] for i in rng.choice(len(items), min(need, len(items)), replace=False)]
    tok = AutoTokenizer.from_pretrained(model_id)
    ds = Dataset.from_list([{"prompt": G.build_prompt(tok, it.question), "answer": it.answer,
                             "task": it.task, "answer_type": it.answer_type,
                             "molecules": it.molecules} for it in pick])

    description, build = REWARDS[a.reward]
    funcs, weights = build(a.seed)
    out_dir = ROOT / "runs" / f"grpo_{a.reward}_seed{a.seed}"
    cfg = GRPOConfig(output_dir=str(out_dir), num_generations=a.num_generations,
                     per_device_train_batch_size=a.num_generations,
                     max_completion_length=cap, max_steps=a.steps,
                     learning_rate=a.learning_rate, temperature=1.0, beta=a.beta,
                     reward_weights=weights, logging_steps=5, save_strategy="no", report_to=[],
                     bf16=True, use_vllm=False, seed=a.seed, log_completions=False)
    trainer = GRPOTrainer(model=model_id, reward_funcs=funcs, args=cfg, train_dataset=ds,
                          peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                                                 target_modules="all-linear", task_type="CAUSAL_LM"))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    trainer.train()
    seconds = time.perf_counter() - t0
    trainer.model.save_pretrained(str(out_dir))

    history = [h for h in trainer.state.log_history if "reward" in h]
    record = {
        "arm": a.reward, "what_the_reward_is": description, "is_a_control": a.reward != "verified",
        "model": model_id, "tasks": tasks, "questions_used": len(pick), "seed": a.seed,
        "settings": {"steps": a.steps, "num_generations": a.num_generations,
                     "max_completion_length": cap,
                     "learning_rate": a.learning_rate, "beta_kl": a.beta,
                     "loss_type": cfg.loss_type, "scale_rewards": cfg.scale_rewards,
                     "epsilon": cfg.epsilon, "temperature": cfg.temperature,
                     "reward_functions": [f.__name__ for f in funcs], "reward_weights": weights,
                     "lora": {"r": 16, "alpha": 32, "target_modules": "all-linear"},
                     "generation_backend": "transformers (use_vllm=False)"},
        "cost": {"train_seconds": round(seconds, 1), "seconds_per_step": round(seconds / a.steps, 2),
                 "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)},
        "curves": {"step": [h.get("step") for h in history],
                   "reward": [h.get("reward") for h in history],
                   "reward_std": [h.get("reward_std") for h in history],
                   "completion_length": [h.get("completions/mean_length") for h in history]},
        "adapter_dir": out_dir.name,
    }
    for f in funcs:                                # per-function curves, as TRL logs them
        key = f"rewards/{f.__name__}/mean"
        record["curves"][f.__name__] = [h.get(key) for h in history]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"grpo_{a.reward}_seed{a.seed}.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: record[k] for k in ("arm", "what_the_reward_is", "cost")}, indent=2))
    print("reward first/last:", record["curves"]["reward"][:1], record["curves"]["reward"][-1:])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reward", choices=sorted(REWARDS), default="verified")
    p.add_argument("--steps", type=int, default=250)   # fixed by the gate; see docs/PROTOCOL.md
    p.add_argument("--num-generations", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--beta", type=float, default=0.0, help="KL coefficient; TRL's default is 0.0")
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
