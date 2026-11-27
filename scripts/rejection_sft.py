"""G3: rejection-sampling fine-tuning - the arm GRPO has to beat.

Sample from the base model on training questions, keep only the replies the verifier marks correct, and
LoRA-fine-tune on those. No other model and no API is involved: the data is the model's own output,
filtered by RDKit.

Loss is computed on the completion only (`completion_only_loss`), so the model is not trained to predict
the question text back.

    python scripts/rejection_sft.py [--samples 4] [--prompts 2000] [--epochs 2]

Writes results/sft_data.json (what the filter kept) and runs/sft_seed<N>/ (the adapter).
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
from chem_rl import verify as V          # noqa: E402


def kept_tasks() -> tuple[str, list[str]]:
    """The model and task list chosen by scripts/select_tasks.py from the pilots."""
    s = G.selection()
    return s["chosen_model"], s["tasks"]


def collect(samples: int, prompts: int, temperature: float, max_new_tokens: int, seed: int) -> dict:
    model_id, tasks = kept_tasks()
    max_new_tokens = G.chosen_cap(model_id)
    items = [i for i in E.load_split(ROOT, "train") if i.task in tasks]
    rng = np.random.default_rng(seed)
    pick = [items[i] for i in rng.choice(len(items), min(prompts, len(items)), replace=False)]
    loaded = G.load(model_id)
    texts, per_task = [], {t: {"questions": 0, "kept": 0} for t in tasks}
    t0 = time.perf_counter()
    batch = 64
    for start in range(0, len(pick), batch):
        chunk = pick[start:start + batch]
        flat = [G.build_prompt(loaded.tokenizer, it.question) for it in chunk for _ in range(samples)]
        run = G.generate(loaded, flat, max_new_tokens=max_new_tokens, batch_size=32,
                         temperature=temperature, seed=seed + start)
        for index, item in enumerate(chunk):
            per_task[item.task]["questions"] += 1
            replies = run["completions"][index * samples:(index + 1) * samples]
            good = [r for r in replies if V.is_correct(item, r)]
            if good:
                shortest = min(good, key=len)       # the shortest correct reply, to discourage rambling
                texts.append({"prompt": G.build_prompt(loaded.tokenizer, item.question),
                              "completion": shortest, "task": item.task})
                per_task[item.task]["kept"] += 1
    stats = {"model": loaded.model_id, "tasks": tasks, "max_new_tokens": max_new_tokens,
             "prompts_tried": len(pick),
             "samples_per_prompt": samples, "temperature": temperature,
             "kept_examples": len(texts), "keep_rate": round(len(texts) / len(pick), 4),
             "by_task": {t: {**v, "keep_rate": round(v["kept"] / v["questions"], 4) if v["questions"] else None}
                         for t, v in per_task.items()},
             "collect_seconds": round(time.perf_counter() - t0, 1),
             "completion_tokens_mean": round(float(np.mean([len(loaded.tokenizer(e["completion"]).input_ids)
                                                           for e in texts])), 1) if texts else None}
    del loaded
    torch.cuda.empty_cache()
    return {"stats": stats, "examples": texts}


def train(examples: list[dict], epochs: float, lr: float, seed: int, max_length: int,
          model_id: str) -> dict:
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer
    out_dir = ROOT / "runs" / f"sft_seed{seed}"
    cfg = SFTConfig(output_dir=str(out_dir), num_train_epochs=epochs, learning_rate=lr,
                    per_device_train_batch_size=8, gradient_accumulation_steps=2,
                    max_length=max_length, completion_only_loss=True, packing=False,
                    logging_steps=10, save_strategy="no", report_to=[], bf16=True, seed=seed)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear",
                      task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=model_id, args=cfg, peft_config=lora,
                         train_dataset=Dataset.from_list([{k: e[k] for k in ("prompt", "completion")}
                                                          for e in examples]))
    assert any("lora" in n for n, _ in trainer.model.named_parameters()), "LoRA was not applied"
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    trainer.train()
    trainer.model.save_pretrained(str(out_dir))
    trainer.processing_class.save_pretrained(str(out_dir))
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    return {"model": model_id, "adapter_dir": out_dir.name, "epochs": epochs, "learning_rate": lr,
            "examples": len(examples), "train_seconds": round(time.perf_counter() - t0, 1),
            "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
            "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
            "lora": {"r": 16, "alpha": 32, "target_modules": "all-linear"}, "seed": seed}


def main(a: argparse.Namespace) -> None:
    from peft import LoraConfig  # noqa: F401  (imported in train; kept here so a missing peft fails early)
    collected = collect(a.samples, a.prompts, a.temperature, a.seed)
    record = {"collection": collected["stats"]}
    if not collected["examples"]:
        record["training"] = {"skipped": "the filter kept nothing"}
    else:
        record["training"] = train(collected["examples"], a.epochs, a.learning_rate, a.seed,
                                   a.max_length, G.selection()["chosen_model"])
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"sft_seed{a.seed}.json").write_text(json.dumps(record, indent=2) + "\n")
    (ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "runs" / f"sft_data_seed{a.seed}.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in collected["examples"]))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--prompts", type=int, default=2000)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
