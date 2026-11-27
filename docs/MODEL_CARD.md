# Model card: chem-rl LoRA adapters

This card describes the LoRA adapters trained in this repository. They are small adapters on top of a
base model that is downloaded from its original source; no base weights are redistributed here.

## What these are

| Field | Value |
|---|---|
| Base model | `Qwen/Qwen3-1.7B` (Apache-2.0), used unchanged |
| Adaptation | LoRA, r=16, alpha=32, dropout 0, `all-linear`, bf16 |
| Adapters | `sft_seed0` (rejection-sampling SFT), `grpo_verified_seed{0,1,2}`, and two control adapters |
| Training data | questions generated from the MOSES molecule set (MIT), answers computed by RDKit |
| Hardware | one 16 GB consumer GPU (sm_120) |
| Licence | the code and the adapters are MIT; the base model stays under its own licence |

The two control adapters (`grpo_random_seed0`, `grpo_format_only_seed0`) exist only to falsify the
result. They are not meant to be used for anything and are kept so the comparison can be checked.

## What they are for

Answering short chemistry questions about a single SMILES string — molecular formula, ring and
aromatic-ring counts, hydrogen-bond donors and acceptors, stereocentre counts, and picking the molecule
with the highest Crippen logP out of four. The reply must end with a line `Answer: <...>`.

**These adapters are a study of a training method, not a tool for chemistry.** Every task they were
trained on starts out *below its guessing baseline* for the base model, and the point of the experiment
is whether reinforcement learning with a verifiable reward moves that at all, measured against controls.
Anyone who actually needs a molecular formula should call RDKit, which is what computed the training
labels in the first place, and which is correct by construction where a language model is not.

## What they should not be used for

- Any decision about a real molecule, a synthesis, a purchase or an experiment.
- Any property not in the task list, and any molecule far from the MOSES distribution (drug-like
  organic molecules, most under 30 heavy atoms). Nothing here says how they behave on, say, inorganics,
  polymers or organometallics, because that was never measured.
- Any setting where a wrong answer is costly and goes unchecked. If a program can check the answer, run
  the program.

## How they were evaluated

Full rules are in [`PROTOCOL.md`](PROTOCOL.md), fixed before the training code existed. In short: a
Bemis-Murcko scaffold split so no scaffold appears in two splits; questions built so no single answer
takes more than 40% of a task; pass@1 with a bootstrap interval, paired between arms on the same
questions; pass@k and majority@k to tell new ability apart from sharpening; a reward-hacking audit of
every trained arm; and two controls — a random reward and a format-only reward — reported whatever they
show.

The test split is scored once per arm, and the scoring script refuses to overwrite an existing test
score so that "once" is enforced rather than intended.

<!-- BEGIN CARD_RESULTS -->
Not generated yet: run `python scripts/make_report.py` once the arms have been scored.
<!-- END CARD_RESULTS -->

## Known limits

- **One model size and one task family.** Nothing here generalises to larger models or to tasks a
  program cannot check; a verifiable reward is the whole premise.
- **One seed for the controls**, three for the GRPO arm. A control is there to show an effect does not
  reproduce, which one run can do; the arm needs the spread.
- **No hyper-parameter search.** The learning rate, LoRA rank and step count were fixed from a
  feasibility measurement, not tuned. A tuned run could do better or worse; this does not say.
- **No checkpoint selection.** The run length was fixed in advance and the final adapter is the one
  scored.
- **The reward is the evaluator.** Best-of-N numbers are labelled an oracle for exactly this reason:
  the verifier that picks the best sample is the same one that trained the model, and it would not be
  available for an unseen task.
- **Thinking is disabled** in the chat template for every arm. Results say nothing about the model's
  behaviour with a long reasoning block.

## Citation of the sources used

- Molecules: MOSES, Polykovskiy et al., MIT licence. Read from the installed `molsets` package; not
  redistributed.
- Chemistry: RDKit.
- Base model: Qwen3-1.7B, Apache-2.0.
- Training: TRL's GRPO implementation, PEFT for LoRA.
- The unbiased pass@k estimator follows Chen et al. (2021).
