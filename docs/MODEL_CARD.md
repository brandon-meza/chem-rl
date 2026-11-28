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

Answering short chemistry questions about a single SMILES string. The dataset has more task types, but
the adapters were trained and scored only on the ones the protocol's inclusion rule kept: `aromatic_ring_count`, `hba`, `hbd`, `logp_choice`
(`results/task_selection.json`). The reply must end with a line `Answer: <...>`.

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
### Measured on the test split (800 questions, greedy)

| Arm | pass@1 | 95% interval | Guessing baseline |
|---|---|---|---|
| base | 15.5% | 13.0% to 18.0% | 34.8% |
| SFT | 28.9% | 25.8% to 32.0% | 34.8% |
| GRPO (verified) | 30.2% | 27.1% to 33.5% | 34.8% |

Paired comparisons on the test split, pre-registered verifier:

The comparison the project exists to make, GRPO against SFT on the same questions: +1.4 pp [-2.4, +5.1] - **no difference measured**.

Control: format-only reward (post hoc): +13.6 pp [+10.0, +17.4] against the base model - the arm scores higher.

**Read with the answer format ignored (test, post hoc):**

- SFT vs base: +3.0 pp [-0.8, +6.6] - no difference measured.
- GRPO (verified) vs base: +2.2 pp [-1.5, +6.0] - no difference measured.
- GRPO (verified) vs SFT: -0.8 pp [-4.5, +3.1] - no difference measured.
- control: format-only reward (post hoc) vs base: +1.4 pp [-2.4, +5.2] - no difference measured.
- GRPO (verified) vs control: format-only reward (post hoc): +0.9 pp [-2.8, +4.6] - no difference measured.

The adapters mostly learned to write a readable answer line. Do not use them as a chemistry model.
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
- **Most of the measured gain is answer format.** Read with the pre-registered verifier, both trained
  arms beat the base model. Read with the answer format ignored, neither does (see the results above).
  The base model often writes an answer line the verifier cannot parse, and training fixes that.
- **The verifier had a bug, found after scoring.** Its answer-line pattern let a header such as
  `### Final Answer:` swallow the line below it. The same code was the training reward, so the recorded
  scores use it; `scripts/format_sensitivity.py` reports the effect of fixing it.
- **Two question texts are narrower than the RDKit rule that labels them**, found in review after scoring:
  the `hbd` question says "nitrogen or oxygen", while RDKit's donor count also includes S-H; the
  `stereocenter_count` question says "carbon", while RDKit also counts S and N centres. No `hbd` question in
  any split has an S-H group (checked with RDKit), and `stereocenter_count` was not among the kept tasks, so
  no scored question is affected.
- **Thinking is disabled** in the chat template for every arm. Results say nothing about the model's
  behaviour with a long reasoning block.

## Citation of the sources used

- Molecules: MOSES, Polykovskiy et al., MIT licence. Read from the installed `molsets` package; not
  redistributed.
- Chemistry: RDKit.
- Base model: Qwen3-1.7B, Apache-2.0.
- Training: TRL's GRPO implementation, PEFT for LoRA.
- The unbiased pass@k estimator follows Chen et al. (2021).
