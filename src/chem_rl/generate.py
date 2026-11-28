"""Loading the model and sampling replies. Used by the zero-shot pilot, the pass@k curves and the audit.

The prompt is built here, once, and stored as plain text: the chat template is applied with thinking
turned off, so a reply is a direct answer rather than a long reasoning block. Every arm sees exactly the
same prompt text, which the protocol requires.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

MODEL_ID = "Qwen/Qwen3-0.6B"      # the first model tried; the arms use selection()["chosen_model"]


@dataclass
class Loaded:
    model: object
    tokenizer: object
    model_id: str
    load_seconds: float
    n_parameters: int
    thinking_disabled: bool
    extras: dict = field(default_factory=dict)


def load(model_id: str = MODEL_ID, dtype: str = "bfloat16", device: str = "cuda",
         adapter: str | None = None) -> Loaded:
    """The base model, optionally with a LoRA adapter on top.

    Every arm is loaded through this one function, and the tokenizer always comes from the base model,
    never from the adapter directory: the prompt text must be identical across arms or the comparison is
    void (docs/PROTOCOL.md, "what would make the result invalid").
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"                    # batched generation must pad on the left
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype)).to(device)
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
        # Silent failure here would score the base model and report it as the trained arm.
        assert any("lora" in name for name, _ in model.named_parameters()), \
            f"no LoRA weights were loaded from {adapter}"
    model.eval()
    probe_on = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True)
    probe_off = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
    return Loaded(model=model, tokenizer=tok, model_id=model_id,
                  load_seconds=time.perf_counter() - t0,
                  n_parameters=sum(p.numel() for p in model.parameters()),
                  thinking_disabled=probe_on != probe_off,   # False means the flag does nothing here
                  extras={"adapter": str(adapter) if adapter is not None else None})


def build_prompt(tokenizer, question: str) -> str:
    """The exact text the model is given. Thinking is turned off in the template."""
    return tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)


@torch.no_grad()
def generate(loaded: Loaded, prompts: list[str], max_new_tokens: int = 256, batch_size: int = 16,
             temperature: float | None = None, top_p: float = 0.95, seed: int | None = None) -> dict:
    """Replies for a list of prompts. `temperature=None` means greedy decoding.

    Returns the completions and what the run cost, so throughput never has to be guessed.
    """
    tok, model = loaded.tokenizer, loaded.model
    if seed is not None:
        torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    completions, new_tokens = [], 0
    lengths: list[int] = []
    hit_cap: list[bool] = []
    t0 = time.perf_counter()
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        kwargs = {"do_sample": False} if temperature is None else {
            "do_sample": True, "temperature": temperature, "top_p": top_p}
        out = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, **kwargs)
        grown = out[:, enc["input_ids"].shape[1]:]
        new_tokens += int((grown != tok.pad_token_id).sum())
        for row in grown.tolist():
            # A reply that never emits an end-of-sequence token was cut off by max_new_tokens.
            stop = next((i for i, t in enumerate(row) if t in (tok.eos_token_id, tok.pad_token_id)), None)
            hit_cap.append(stop is None)
            lengths.append(len(row) if stop is None else stop)
        completions += tok.batch_decode(grown, skip_special_tokens=True)
    seconds = time.perf_counter() - t0
    return {"completions": completions, "seconds": seconds, "new_tokens": new_tokens,
            "completion_tokens": lengths, "hit_cap": hit_cap,
            "share_cut_off": float(sum(hit_cap) / len(hit_cap)) if hit_cap else 0.0,
            "tokens_per_second": new_tokens / seconds if seconds else 0.0,
            "sequences_per_second": len(prompts) / seconds if seconds else 0.0,
            "peak_memory_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
            "batch_size": batch_size, "max_new_tokens": max_new_tokens,
            "decoding": "greedy" if temperature is None else f"sampled T={temperature} top_p={top_p}"}

def selection() -> dict:
    """The chosen model and task list, as recorded by scripts/select_tasks.py. Never re-decided here."""
    import json
    import pathlib
    path = pathlib.Path(__file__).resolve().parents[2] / "results" / "task_selection.json"
    if not path.exists():
        raise SystemExit("run scripts/select_tasks.py first: no results/task_selection.json")
    return json.loads(path.read_text())


def chosen_cap(model_id: str) -> int:
    """The completion cap calibrated for THIS model, from results/length_calibration*.json.

    Read rather than passed in: a cap calibrated on one model and used for another cut off 35% of replies
    once already, which scored the cap instead of the model.
    """
    import json
    import pathlib
    results = pathlib.Path(__file__).resolve().parents[2] / "results"
    tag = model_id.split("/")[-1]
    for name in (f"length_calibration_{tag}.json", "length_calibration.json"):
        path = results / name
        if path.exists():
            cal = json.loads(path.read_text())
            if cal["model"] == model_id:
                return int(cal["chosen_cap"])
    raise SystemExit(f"no completion cap calibrated for {model_id}: run scripts/calibrate_length.py "
                     f"--model {model_id}")
