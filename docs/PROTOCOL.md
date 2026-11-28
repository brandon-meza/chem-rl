# Protocol

Fixed before any model was run. Committed before the training code existed; the `history` branch shows it
(`git log --reverse origin/history`).
Anything decided after a model run is written in the change log at the bottom, with the reason.

## The question
A small language model can be improved on tasks where a program can check the answer. Chemistry questions
about a SMILES string are such tasks: RDKit computes the answer, so the reward needs no human and no larger
model. The question here is narrow and answerable:

**Does reinforcement learning with a verifiable reward (GRPO) make a 0.6B model better at these questions
than supervised fine-tuning on its own correct samples, and is any gain more than sharpening what the base
model could already sample?**

The last part matters: if pass@k for large k is unchanged while pass@1 rises, the model learned to pick its
existing good answers more often, not to solve more problems. Both outcomes are reported.

## Data
- Molecules: the MOSES benchmark training split (MIT licence, Polykovskiy et al.), as shipped inside the
  `molsets` package. Nothing is downloaded and nothing is redistributed. 60,000 molecules are read in file
  order and canonicalised by RDKit; `results/dataset_audit.json` records the SHA-256 digest of the exact
  list used.
- Split: by **Bemis-Murcko scaffold**, assigned from a SHA-256 bucket of the scaffold SMILES, so the split
  depends on neither the data order nor a seed. 10% of scaffolds to test, 10% to validation, the rest to
  training. A scaffold never appears in two splits, and the audit asserts it. Molecules with no ring system
  have an empty scaffold; they are kept in training only, and counted.
- Questions: up to 500 per task per split. **No single answer may take more than 40% of a task's
  questions** (`MAX_ANSWER_SHARE`). Without that cap, "how many stereocentres" is 82% zeros, and a model
  that always answers 0 scores 82% without learning anything. The achieved share is reported for every
  task as the **guessing baseline**, and every result table shows it next to the model's score.
- The four candidates of the multiple-choice task come from the same split, so no molecule crosses a split.

## Tasks
Seven types, answers computed by RDKit: molecular formula, ring count, aromatic-ring count, hydrogen-bond
donors, hydrogen-bond acceptors, tetrahedral stereocentre count, and "which of these four molecules has the
highest Crippen logP". Definitions are in the module docstring of `src/chem_rl/tasks.py` and cannot change
once a model has been run.

A choice question is only used if the highest Crippen logP beats the second highest by at least 0.5, so the
answer never depends on the third decimal place of an estimate.

## The reward
`src/chem_rl/verify.py` is the reward, and it is the same code for every arm.
- **Extraction:** the reply must end with a line `Answer: <...>`; the last such line counts. `\boxed{...}`
  is also accepted.
- **Normalisation:** integers accept digits, number words, a decimal zero and a trailing unit word;
  formulas are compared as element multisets after removing spaces and folding LaTeX **and Unicode**
  subscripts to plain digits (a reply writing C₉H₈O₄ means C9H8O4), case-sensitive,
  and a formula written with a charge is rejected (plain-text charges are ambiguous and every molecule here
  is neutral); a choice accepts a letter or the chosen molecule written out in full.
- **Two rewards, reported separately:** `format_reward` (a parsable answer line of the right kind) and
  `correctness_reward` (the answer RDKit computes). The training reward is their sum with correctness
  weighted higher; the exact weights are recorded in the run's results file.
- The build asserts that the verifier accepts the stored answer of **every** question in the dataset.

## Generation settings (fixed by the feasibility gate, before anything was scored)
- **Completion length cap: per model, by the rule in `scripts/calibrate_length.py`** — the smallest cap
  tried that cuts off fewer than 5% of replies, measured on the same questions at every cap. Accuracy is
  not part of the rule. For `Qwen3-0.6B` that is **512** (0.6% cut off). For `Qwen3-1.7B`, which writes
  much longer replies, no cap meets the rule: **7.1% of its replies never terminate at any cap**, so the
  stated fallback applies — the smallest cap within one point of the best cut-off share reached, which is
  **1024** (7% cut off, against 34% at 512 and the same 7% at 1536). The non-terminating share is a
  property of the model and is reported, not hidden.
- Greedy decoding for pass@1; temperature 1.0 for the pass@k and majority-vote curves.
- Generation during training is done by `transformers` (`use_vllm=False`); the gate showed the budget is
  met without vLLM, so vLLM on this GPU was not pursued and is recorded as untested.

## Run sizes (fixed by the gate at the cap actually used)
Measured on `Qwen3-1.7B` at cap 1024: 49.5 s per GRPO step with 8 generations, 10.2 GB peak, and about
1.1 generated sequences per second (`results/feasibility_Qwen3-1.7B.json`).
- **250 steps per GRPO run.** Three runs are required: the arm plus the two controls. The gate's smoke
  put a run at 49.5 s per step and so at one seed; the recorded rate of the real run is 14.29 s per
  step, which buys **three seeds of the verified arm** and one seed of each control — see the
  change-log entry, decided from the step rate before any arm was scored.
- The budget came in well under the estimate. **The design was not widened again afterwards**: by then
  the arm's training curve had been seen, and changing the design after seeing a result is the thing
  this protocol exists to prevent. Spare budget is reported as spare, not spent.
- Rejection sampling: 2,000 training questions × 4 samples (about 2.7 hours).
- Validation scoring of each final adapter: 4 tasks × 100 questions. **No checkpoint selection is done** —
  the run length is fixed in advance and the final adapter is the one scored, which removes a degree of
  freedom rather than spending budget on it.
- Test, scored once per arm: 4 tasks × 200 questions. pass@k and majority@k curves: base and GRPO only,
  250 questions × 16 samples.
- Total at the recorded step rate, with three seeds of the arm: **about 10.4 hours** of the 24-hour
  budget. Recorded: 2.05 h for rejection sampling and its SFT, 4.96 h for the five GRPO runs. Estimated
  at 1.1 generated sequences per second: 0.71 h to score seven arms on validation, 0.61 h for the test
  split, 2.04 h for the pass@k curves. (The same plan costed 19 hours at the gate's over-estimated step
  rate, which is what had made three seeds look impossible.)

## Task inclusion rule (decided now, applied after the zero-shot pilot)
After the base model is measured zero-shot on **validation** (never test), a task is kept only if base
pass@1 is between 5% and 90%. A task below 5% gives reinforcement learning almost no signal to start from;
a task above 90% has no room to improve. Dropped tasks are named in the README with their pilot scores.

## Arms
1. **Base, zero-shot.** `Qwen/Qwen3-0.6B` (Apache-2.0; 0.75B parameters by its own config), with thinking
   disabled in the chat template, greedy for pass@1 and sampled for the pass@k curves.
2. **Rejection-sampling fine-tuning.** Sample from the base model on training questions, keep only replies
   the verifier marks correct, LoRA-fine-tune on those. No external model and no API is used anywhere.
3. **GRPO** (TRL), LoRA, from the base model, with the verifier as the reward.

Controls that will be reported whether or not they look good:
- **Random-reward GRPO:** identical schedule, reward drawn independently of the answer. Spurious gains from
  random or format-only rewards are documented in the literature for Qwen models, so this control decides
  whether any gain here is real.
- **Format-only reward:** reward the answer line, ignore correctness.

## Metrics
- **pass@1** with a 10,000-resample bootstrap confidence interval over questions, per task and per split.
- **Paired comparisons** between arms on the same questions, with a bootstrap CI of the difference; a
  comparison whose CI crosses zero is reported as "no difference measured".
- **pass@k** with the unbiased estimator and **majority-vote@k** for k = 1 … 64, base against GRPO.
- **Best-of-N using the verifier**, reported as an **oracle upper bound** and labelled as such, because the
  verifier is the training reward and would not be available for an unseen task.
- **Response length** over training, to see length inflation.
- The **guessing baseline** of every task, next to every score.

## Compute and stopping rules
- One consumer GPU (16 GB, sm_120), bf16, LoRA. The whole project is budgeted at about 24 GPU-hours; if the
  feasibility gate shows that budget cannot cover three seeds, the GRPO arm runs with one seed and the
  README says one seed.
- A GRPO run stops at a step count fixed after the feasibility gate, not when the score looks good.
- **No checkpoint is selected at all.** This line first read "checkpoints are chosen on validation pass@1
  only", which contradicted the run-sizes section above; the run-sizes section is the one that was
  applied. The run length is fixed in advance and the final adapter is the one scored, which removes the
  degree of freedom instead of spending budget on it. Validation is used to compare arms and for the
  audit, never to pick a step.
- The **test** split is scored once per arm, at the end. `scripts/score_arms.py` refuses to overwrite an
  existing test score, so "once" is enforced by the code and not just by intention.

## Reward-hacking audit
For every trained arm: read at least 30 sampled replies by hand; measure the rate of always giving the same
answer, compare the answer distribution with the truth distribution, measure reply length, and look for
format exploits (for example several `Answer:` lines, or restating the question). One failure case is
written up in the README.

## What would make the result invalid
Changing the prompt or the verifier between arms; choosing a checkpoint on test; dropping a task after
seeing test results; comparing arms on different questions. If any of these happens, it goes in the change
log below and the affected claim is withdrawn.

## Change log
Decisions taken after a measurement, each with its reason. The rules above were not rewritten to suit a
result; where a rule turned out to be insufficient, that is said plainly rather than quietly repaired.

**2026-11-27 — the model is `Qwen/Qwen3-1.7B`, not `Qwen/Qwen3-0.6B`.** The protocol allowed 1.7B "if the
feasibility gate allows"; the gate put the project at about 5 GPU-hours of a 24-hour budget, so it does.
The deciding measurement is the zero-shot pilot (`results/pilot_Qwen3-0.6B.json`,
`results/pilot_Qwen3-1.7B.json`): on 0.6B the inclusion rule left **one** task, `logp_choice`, whose
pass@1 of 0.245 is below its own guessing baseline of 0.320, so an arm comparison there would have
measured noise. On 1.7B the rule leaves three tasks with a real signal and room above it
(`aromatic_ring_count` 0.170, `hba` 0.150, `hbd` 0.060). The choice is recorded in
`results/task_selection.json` by `scripts/select_tasks.py` and is read by every arm; it is not re-decided
anywhere else. The 0.6B pilot stays in `results/` as the reason.

**2026-11-27 — a gap in the inclusion rule, stated rather than patched.** The 5–90% band says only that
reinforcement learning has something to work with. It does not say the model can do the task: **all three
kept tasks are below their guessing baselines**, so the base model is worse than answering the most common
value. The band is left as written, because changing it after seeing the numbers is exactly what this
protocol forbids. Instead, every table reports the guessing baseline next to the score, and the README
must say that beating the base model and beating the guessing baseline are two different claims.

**2026-11-27 — the first 1.7B pilot was invalid and was re-run; the task list comes from the re-run.**
The completion cap had been calibrated on 0.6B (512 tokens) and then used for 1.7B, which writes far
longer replies: **35% of its replies were cut off**, destroying the answer line and scoring the cap rather
than the model. A GRPO smoke run made it obvious — every completion clipped, reward exactly 0.000 at every
step. The cap was recalibrated per model (1024 for 1.7B) and the pilot re-run: answer-line compliance went
from 64% to 90%, overall pass@1 from 0.063 to 0.077, and `logp_choice` came back inside the inclusion
band, giving four tasks instead of three. The invalid run is kept as
`results/pilot_Qwen3-1.7B_cap512_superseded.json`; `scripts/select_tasks.py` ignores any file marked
superseded, and records that it did. **Final task list: `aromatic_ring_count`, `hba`, `hbd`,
`logp_choice`** — all four still below their guessing baselines.

**2026-11-27 — step count set to 250 per run, one seed.** From the gate at the cap actually used, not from
any result: three runs at 250 steps plus all the generation comes to about 19 of the 24 budgeted hours.
Three seeds would not fit.

**2026-11-27 — three seeds of the GRPO arm after all, decided before any arm was scored.** The gate's
3-step smoke measured 49.5 s per step, which is why the protocol above says one seed. The real 250-step
run is far faster — the smoke was paying model load and warm-up over only three steps. The figure first
written here, 22.6 s per step, was read off the progress bar while the run was going; the recorded value
in `results/grpo_verified_seed0.json` is **14.29 s per step** (3,571 s for 250 steps), and that is the
number that counts. At the recorded rate one run is 0.99 h, so the three required runs cost 3.0 h and two
extra seeds of the verified arm cost 2.0 h more — comfortably inside the 24-hour budget with all the
scoring still to come, where the 49.5 s estimate had made three seeds look impossible.
A single-seed reinforcement-learning result cannot separate a real gain from run-to-run variance, so the
verified arm runs with **seeds 0, 1 and 2** and the headline comparison reports the spread across them.
The two controls stay at one seed each, which is enough to show a control does not reproduce the gain.
Order of running: the two controls first, because the protocol requires them, then the extra seeds.
**This was decided from the step rate alone and written here before any arm's score existed** — the
deciding number is compute, not accuracy. If the extra seeds had turned out not to fit, the README would
have said one seed.

**2026-11-27 — an accuracy-against-cost analysis is added, after the arm's training curve was seen.**
Nothing about the arms changes: no prompt, verifier, schedule, question or split. This is a new
*analysis* of the pass@k and majority@k curves the protocol already planned to collect, adding their
cost: generated tokens and GPU-seconds per question, and the number of questions after which the GRPO
arm's one-off training cost is repaid by cheaper inference. It was added after the arm's training
rewards were visible but **before any validation or curve score existed**, and its rules are fixed
here, now: (1) only strategies that return one answer are compared — majority voting over k samples —
never pass@k, which needs an oracle; (2) the matched point is the smallest k at which base-model voting
is at least as accurate as one GRPO sample; (3) both arms are compared at the same sampling temperature
on the same questions, and the code refuses otherwise; (4) training cost counts one run, because the
extra seeds measure spread and a deployment trains once. It is reported whatever it shows, including
"the training is never repaid". Code: `src/chem_rl/cost.py`, `scripts/cost_curve.py`.

**2026-11-27 — an inference-time repair experiment is added, fixed before any validation score.**
A second question beside training: does one more turn fix wrong answers, and how much does the signal in
that turn matter? Three variants, from no information to all of it — *self* ("check your answer",
always asked), *partial* (asked only when a cheap check finds no answer line, an unreadable answer, or a
value impossible for the molecule; it never says whether an answer is right, the analogue of a dry run
in an agentic workflow), and *oracle* (asked only when the verifier says the answer is wrong, and labelled
an upper bound because the verifier is the training reward). Rules fixed now, with no validation score
of any arm yet in existence: (1) the first turn is never regenerated — it is the greedy reply that
produced the arm's validation score, and the script asserts that re-scoring it gives exactly that
number; (2) one second turn only, greedy, at the arm's calibrated cap; (3) the partial check must reject
no true answer in any split — measured at 0 of 5,985 before any generation, and the script refuses to
run otherwise — and its messages contain no digits, so it cannot leak an answer or a bound; (4) every
variant is reported with its paired change from the first turn, the number of answers it flipped in each
direction, and the extra tokens it cost; (5) run on the base model and the GRPO arm (seed 0) only. The
partial bounds are loose by construction, so most of what that variant catches is expected to be
missing answer lines; the share of each catch reason is reported so this cannot be over-read.
Code: `src/chem_rl/repair.py`, `scripts/repair.py`.

**2026-11-27 — Unicode subscripts are folded to digits in the verifier.** Found while calibrating
generation length, before any arm was scored: the base model's most common way of writing a correct
formula was `C₁₂H₁₂O₂`, which the parser rejected. Accepting an answer that is chemically identical is
normalisation, not a loosening of the standard; the requirement for an `Answer:` line is unchanged.

**2026-11-28 — a format sensitivity analysis is added, after the validation scores were seen.** This is
post hoc and is labelled so everywhere it appears. The primary metric, the strict pre-registered verifier,
is unchanged, and so is every recorded score. Why it was added: on validation the format-only control
scored above the verified GRPO arm, and the gains of every trained arm sat mostly in one task (`hbd`),
where the base model's answer line often did not parse. Reading the replies by hand found two causes:
(1) **a bug in the verifier**: `answer\s*:\s*(.+)` lets `\s` match a line break, so a header such as
`### Final Answer:` swallows the next line and the verifier reads `Answer: A` instead of `A`; (2) **the
model's own habits**: copying the template's angle brackets (`Answer: <0>`) and leaving markdown around
the number (`1**`). The bug was also in the training reward, which is why the strict reading stays the
primary metric rather than being replaced. `scripts/format_sensitivity.py` re-reads the replies every arm
already wrote (no new generation) three ways: strict, asserted equal to the recorded score; *fixed*, the
same rule with only the bug fixed; and *lenient*, fixed plus decoration removed, which never changes a
value. It reports the share of parsable answer lines, which the score files' "answer line" share does not
show, and repeats the pre-registered paired comparisons under each reading, plus one comparison that was
not pre-registered (verified arm against the format-only control), labelled post hoc. Results:
`results/format_sensitivity_validation.json`. If an arm's gain disappears under the lenient reading, the
claim that it learned chemistry is withdrawn and the gain is reported as format repair. The test split
arms (base, SFT, verified GRPO) are unchanged from the pre-registered list; the format-only control was
not added to test, because that choice would be made after seeing validation.

**2026-11-28 — the overall guessing baseline is task-aware.** Found while reading the validation scores.
The overall guessing baseline was the share of the single most common answer pooled across all four
tasks, which is not a strategy anyone would use: a guesser knows which task it is answering. The overall
baseline is now the question-weighted mean of the per-task baselines. The per-task baselines are
unchanged. This raises the bar every arm is compared against; it lowers no score.

**2026-11-28 — the format-only control is also scored on test, as a post-hoc analysis.** The entry above
says this control was not added to the test split, because the choice would be made after seeing
validation. After the three pre-registered test scores were recorded, it was added anyway, labelled post
hoc, to check one thing on held-out questions: whether the verified GRPO arm does better than a reward
that never checks the value. It was scored once, with the same script, questions and settings as the other
test arms. The three pre-registered test scores and their comparisons are unchanged. Every table and file
that uses this score marks it post hoc (`compare_arms.py`, `is_post_hoc`). The random-reward control is
not scored on test.

**2026-11-28 — the audit keeps 32 replies per arm for reading by hand, not 28.** The audit script split
its minimum of 30 replies evenly over the four tasks with integer division (30 // 4 = 7 each), so it kept
28, and its own field `meets_the_protocol_minimum_of_30` said false. It now rounds up (8 per task, 32 in
all). Only the hand-read sample changes; every audit statistic is computed over all replies and is
unchanged. The audit files also now carry the post-hoc reading of each reply beside the diagnostic
classification, because that classification trusts any answer line and so calls `Answer: <0>` a wrong
answer even when the value 0 is right.

**2026-11-28 — two gaps between this document and `verify.py`, found in a code review after scoring,
described rather than changed.** (1) Extraction above says the reply "must end with" an answer line. The
code takes the last `Answer:` match wherever it is, and text after it is ignored. (2) For a choice, text
that begins with a letter A-D followed by a space or punctuation is read as that letter, so a hedged
`Answer: A or B` scores as `A`. The code is the training reward, so changing it now would score the arms
with a verifier they were not trained against; the README and the module docstring were corrected instead.
No recorded number changes. The question texts for `hbd` and `stereocenter_count` are also narrower than
the RDKit function that labels them (S-H donors, and S or N stereocentres); no `hbd` item in any split has
an S-H group and `stereocenter_count` is not a kept task, so no scored question is affected.
