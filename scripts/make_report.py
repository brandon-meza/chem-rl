"""Render every results table and figure from the saved results files. No number is typed by hand.

    python scripts/make_report.py

Reads results/*.json, writes figures/*.png, and replaces the marked blocks in README.md. Anything whose
inputs are missing is skipped and named in the output, so this can be run while the queue is still going.

Figures
-------
1. `figures/training.png`   reward against step for the arm and both controls, and completion length
                            underneath. Two panels, not two y-axes on one panel.
2. `figures/pass_at_k.png`  pass@k and majority@k for the base model and the GRPO arm. The question is
                            whether pass@1 rose while pass@k for large k did not: that would be
                            sharpening what the base model could already sample, not new ability.
3. `figures/per_task.png`   pass@1 per task with its bootstrap interval, against the guessing baseline.
                            A dot-and-whisker rather than grouped bars: the interval is the point, and
                            twenty bars with error bars on them would be unreadable. The two controls are
                            drawn in grey because they are context for falsifying the result, not the
                            subject of it; their numbers are in the tables all the same.

Colour: the first slots of a categorical palette checked with the data-viz validator (light surface,
adjacent pairs: lightness band, chroma floor, CVD separation worst 11.8, normal-vision worst 20.5 all
pass; contrast against white warns below 3:1, which is why every figure is also a table in the README and
every series is labelled directly). Series colour marks identity only; all text is in text ink.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from chem_rl import arms as A            # noqa: E402
from compare_arms import is_post_hoc     # noqa: E402
from chem_rl import metrics as M         # noqa: E402
from chem_rl import verify as V          # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# Validated categorical slots (light surface). Order is fixed and never cycled.
SERIES = {"base": "#257de0", "sft": "#f47230", "grpo_verified": "#00b894"}
GREY = "#9c9c9c"            # de-emphasis, for the two controls
INK = "#191919"             # primary text
INK2 = "#666666"            # secondary text and recessive axes
SURFACE = "#ffffff"
CONTROL_STYLE = {"grpo_random": ("s", GREY), "grpo_format_only": ("^", GREY)}
# Both controls are grey, because both are context rather than the subject. They therefore need a second
# encoding to be told apart: a marker shape where there are markers, a dash pattern where there are not.
CONTROL_DASH = {"grpo_random": (0, (6, 3)), "grpo_format_only": (0, (1, 2))}
LABEL = {"base": "base", "sft": "SFT", "grpo_verified": "GRPO (verified)",
         "grpo_random": "control: random reward", "grpo_format_only": "control: format-only reward"}

skipped: list[str] = []


def label(arm: str, split: str) -> str:
    """The arm's name, marked when it was scored on test only after validation had been seen."""
    return LABEL.get(arm, arm) + (" (post hoc)" if is_post_hoc(split, arm) else "")


def read(name: str) -> dict | None:
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


def pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def style(ax) -> None:
    """Recessive grid and axes, text in text ink, no box around the plot."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


# --------------------------------------------------------------------------------------------------
# 1. training curves
# --------------------------------------------------------------------------------------------------

def figure_training() -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = {}
    for arm in ("grpo_verified", "grpo_random", "grpo_format_only"):
        reward = arm.removeprefix("grpo_")
        if (r := read(f"grpo_{reward}_seed0.json")):
            runs[arm] = r
    if not runs:
        skipped.append("figures/training.png (no grpo_*_seed0.json yet)")
        return []

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True)
    fig.patch.set_facecolor(SURFACE)
    import numpy as np

    def smooth(values: list[float], window: int = 9) -> list[float]:
        """Centred rolling mean. One logged point is 8 samples of ONE question, so the raw series is
        very noisy; the raw is drawn underneath so the smoothing hides nothing."""
        a = np.asarray(values, dtype=float)
        if a.size < window:
            return list(a)
        pad = window // 2
        padded = np.pad(a, pad, mode="edge")
        return list(np.convolve(padded, np.ones(window) / window, mode="valid")[:a.size])

    for arm, r in runs.items():
        colour = SERIES.get(arm, GREY)
        dash = CONTROL_DASH.get(arm, "solid")
        steps = r["curves"]["step"]
        reward = r["curves"]["reward"]
        top.plot(steps, reward, linewidth=1.0, color=colour, linestyle=dash, alpha=0.25)
        top.plot(steps, smooth(reward), linewidth=2.0, color=colour, linestyle=dash, label=LABEL[arm])
        length = [v for v in r["curves"]["completion_length"]]
        if any(v is not None for v in length):
            bottom.plot(steps, length, linewidth=1.0, color=colour, linestyle=dash, alpha=0.25)
            bottom.plot(steps, smooth(length), linewidth=2.0, color=colour, linestyle=dash,
                        label=LABEL[arm])
    top.set_ylabel("training reward")
    top.set_title("GRPO training reward, and what the controls do with the same schedule\n"
                  "(faint: every logged step; bold: a 9-point rolling mean)", fontsize=10)
    bottom.set_ylabel("completion length (tokens)")
    bottom.set_xlabel("step")
    cap = next(iter(runs.values()))["settings"]["max_completion_length"]
    bottom.axhline(cap, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)))
    bottom.annotate(f"completion cap {cap}", xy=(0.99, cap), xycoords=("axes fraction", "data"),
                    ha="right", va="bottom", fontsize=8, color=INK2)
    for ax in (top, bottom):
        style(ax)
    if len(runs) > 1:            # one series needs no legend box: the title names it
        top.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "training.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return sorted(runs)


# --------------------------------------------------------------------------------------------------
# 2. pass@k curves
# --------------------------------------------------------------------------------------------------

def figure_pass_at_k(split: str = "validation", n: int = 16) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = {}
    for arm in ("base", "grpo_verified"):
        if (r := read(f"score_{arm}_{split}_seed0_n{n}.json")):
            curves[arm] = r
    if not curves:
        skipped.append(f"figures/pass_at_k.png (no score_*_{split}_seed0_n{n}.json yet)")
        return []

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, metric, title in zip(axes, ("pass@k", "majority@k"),
                                 ("pass@k: can it ever get there?",
                                  "majority@k: does voting help?")):
        for arm, r in curves.items():
            block = r["result"]["overall"]
            ks = sorted((int(k) for k in block[metric]), key=int)
            ax.plot(ks, [block[metric][str(k)] for k in ks], marker="o", markersize=5,
                    linewidth=2.0, color=SERIES[arm], label=LABEL[arm])
        ax.set_xscale("log", base=2)
        ax.set_xlabel("k (samples per question)")
        ax.set_title(title, fontsize=10)
        # The guessing baseline applies to both panels: a vote cannot be judged against a different bar.
        gb = M.task_aware_guessing_baseline(curves[next(iter(curves))]["result"])
        ax.axhline(gb, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.annotate("guessing baseline", xy=(0.02, gb), xycoords=("axes fraction", "data"),
                    xytext=(0, 4), textcoords="offset points", va="bottom", fontsize=8, color=INK2)
        style(ax)
    axes[0].set_ylabel("share of questions correct")
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "pass_at_k.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return sorted(curves)


# --------------------------------------------------------------------------------------------------
# 3. per-task pass@1 with intervals
# --------------------------------------------------------------------------------------------------

def figure_per_task(split: str = "validation") -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    scores = {arm: r for arm in A.ARMS if (r := read(f"score_{arm}_{split}_seed0.json"))}
    if not scores:
        skipped.append(f"figures/per_task.png (no score_*_{split}_seed0.json yet)")
        return []

    tasks = sorted(next(iter(scores.values()))["result"]["by_task"])
    rows = tasks + ["overall"]
    order = [a for a in A.ARMS if a in scores]
    fig, ax = plt.subplots(figsize=(7.6, 0.85 * len(rows) + 2.0))
    fig.patch.set_facecolor(SURFACE)
    offsets = np.linspace(0.30, -0.30, len(order))

    for row, name in enumerate(rows):
        for arm, dy in zip(order, offsets):
            block = (scores[arm]["result"]["overall"] if name == "overall"
                     else scores[arm]["result"]["by_task"][name])
            marker, colour = CONTROL_STYLE.get(arm, ("o", SERIES.get(arm, GREY)))
            y = row + dy
            ax.plot([block["ci_low"], block["ci_high"]], [y, y], linewidth=2.0, color=colour,
                    solid_capstyle="round", alpha=0.9)
            ax.plot([block["pass@1"]], [y], marker=marker, markersize=8, color=colour,
                    linestyle="none", markeredgecolor=SURFACE, markeredgewidth=1.0,
                    label=LABEL[arm] if row == 0 else None)
        # The guessing baseline belongs to the task, not to an arm: one neutral tick per row.
        res = scores[order[0]]["result"]
        gb = (M.task_aware_guessing_baseline(res) if name == "overall"
              else res["by_task"][name]["guessing_baseline"])
        ax.plot([gb, gb], [row - 0.42, row + 0.42], color=INK2, linewidth=1.4,
                linestyle=(0, (3, 2)))

    # "overall" is an aggregate, not a fifth task: a hairline keeps it from reading as one.
    ax.axhline(len(tasks) - 0.5, color="#dddddd", linewidth=1.0)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("pass@1 (greedy), with a 95% bootstrap interval over questions")
    ax.set_xlim(0, max(0.6, max(
        (scores[a]["result"]["by_task"][t]["ci_high"] for a in order for t in tasks), default=0.6) * 1.15))
    ax.set_title(f"pass@1 per task on {split}, against the guessing baseline (dashed)", fontsize=11)
    style(ax)
    ax.grid(axis="y", visible=False)
    # Below the figure, not inside the axes: inside, it sat on top of the "overall" row. Reserving the
    # strip with tight_layout keeps the gap the same whatever the number of rows.
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, labelcolor=INK, ncol=3,
               loc="lower center")
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "per_task.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return sorted(scores)


# --------------------------------------------------------------------------------------------------
# 4. accuracy against cost
# --------------------------------------------------------------------------------------------------

def figure_cost() -> list[str]:
    """Accuracy against generated tokens per question, for majority voting over k samples.

    One axis per unit: tokens on x, accuracy on y. Training cost is in GPU-seconds, a different unit,
    so it is NOT folded into this x-axis; it is the break-even number in the table instead.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = read("cost_vs_accuracy.json")
    if not c:
        skipped.append("figures/cost_accuracy.png (no cost_vs_accuracy.json yet)")
        return []
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    fig.patch.set_facecolor(SURFACE)
    for arm, rows in c["curves"].items():
        colour = SERIES[arm]
        xs = [r["tokens_per_question"] for r in rows]
        ys = [r["accuracy"] for r in rows]
        ax.plot(xs, ys, marker="o", markersize=6, linewidth=2.0, color=colour, label=LABEL[arm])
        for r in rows:                       # k next to each point, in text ink
            ax.annotate(f"k={r['k']}", (r["tokens_per_question"], r["accuracy"]),
                        xytext=(4, -11), textcoords="offset points", fontsize=7, color=INK2)
    if (k := c["smallest_base_k_matching_the_arm"]) is not None:
        ax.axhline(c["arm_single_sample_accuracy"], color=INK2, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.annotate(f"GRPO, one sample; base voting needs k={k} to match",
                    xy=(0.02, c["arm_single_sample_accuracy"]), xycoords=("axes fraction", "data"),
                    xytext=(0, 4), textcoords="offset points", fontsize=8, color=INK2)
    from matplotlib.ticker import FuncFormatter
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))   # 1,024 reads better than 2^10
    ax.margins(y=0.10)
    ax.set_xlabel("generated tokens per question (log scale)")
    ax.set_ylabel("majority@k accuracy")
    ax.set_title("What accuracy costs at inference: majority voting over k samples\n"
                 f"({c['n_questions']} validation questions, {c['decoding']})", fontsize=10)
    style(ax)
    # Below the axes: where the curves fall depends on the result, so no corner inside is safe.
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, labelcolor=INK, ncol=2, loc="lower center")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "cost_accuracy.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return sorted(c["curves"])


def table_cost_accuracy() -> list[str]:
    c = read("cost_vs_accuracy.json")
    if not c:
        skipped.append("the accuracy-against-cost table (no cost_vs_accuracy.json yet)")
        return []
    ps = c["per_sample"]
    L = ["### Accuracy against cost", "",
         "Does training once beat sampling more at every question? Both arms are sampled at the same "
         "temperature on the same questions, and only strategies that return one answer are compared: "
         "majority voting over k samples. pass@k is not on this table, because it needs an oracle to "
         "say which sample is right.", "",
         "| | Base model | GRPO arm |", "|---|---|---|",
         f"| Single-sample accuracy | {pct(c['base_single_sample_accuracy'])} | "
         f"{pct(c['arm_single_sample_accuracy'])} |",
         f"| Generated tokens per sample | {ps['base']['tokens']:.0f} | "
         f"{ps['grpo_verified']['tokens']:.0f} |",
         f"| GPU-seconds per sample, this machine | {ps['base']['seconds']:.3f} | "
         f"{ps['grpo_verified']['seconds']:.3f} |",
         f"| One-off training cost | none | {c['train_seconds'] / 3600:.2f} GPU-hours |", ""]
    k = c["smallest_base_k_matching_the_arm"]
    if k is None:
        L.append(f"**Base-model voting did not reach the GRPO arm's single-sample accuracy at any k up to "
                 f"{c['largest_k_measured']}.** At this budget, sampling more cannot buy what training "
                 "bought.")
    else:
        L.append(f"Base-model voting needs **k={k}** to match one GRPO sample: "
                 f"{c['base_cost_at_match']['tokens_per_question']:,.0f} tokens per question against "
                 f"{c['arm_cost']['tokens_per_question']:,.0f}.")
        if c["break_even_questions"] is None:
            L.append(" At that point the base model costs no more per question, so **the training is "
                     "never repaid in compute**.")
        else:
            L.append(f" The training is repaid after about **{c['break_even_questions']:,} questions** on "
                     "this GPU; below that, sampling the base model more is the cheaper way to the same "
                     "accuracy.")
    L += ["", f"The GRPO arm's replies are {100 * c['reply_length_ratio_arm_over_base']:.0f}% as long as the "
              "base model's, so part of its saving is shorter answers, not fewer samples. Training cost "
              "counts one run; the extra seeds measure spread. Seconds are specific to this 16 GB GPU and "
              "batched generation; tokens are the portable unit.", ""]
    return L + cost_by_reading()


READING = {"strict": "as pre-registered", "fixed": "verifier bug fixed", "lenient": "format ignored"}


def table_finding() -> list[str]:
    """The result in one table, from the test split if it was scored, otherwise validation."""
    for split in ("test", "validation"):
        if (f := read(f"format_sensitivity_{split}.json")):
            break
    else:
        skipped.append("the main finding (no format_sensitivity_*.json yet)")
        return []
    n = next(iter(f["arms"].values()))["overall"]["n"]
    L = [f"### What was found ({split} split, {n} questions)", "",
         "Each comparison is read three ways from the same saved replies: *as pre-registered* (the "
         "primary metric); with one *verifier bug fixed* (a header such as `### Final Answer:` swallowed "
         "the answer line below it); and with *format ignored* (brackets and markdown around the answer "
         "removed; a value is never changed). The second and third readings were added after the "
         "validation scores were seen, and are labelled post hoc.", "",
         "| Comparison | " + " | ".join(READING.values()) + " |", "|---|---|---|---|"]
    for name, c in f["comparisons"].items():
        a, r = name.split("_vs_")
        cells = [f"{100 * c[k]['difference']:+.1f} pp ({100 * c[k]['ci_low']:+.1f} to "
                 f"{100 * c[k]['ci_high']:+.1f}); {c[k]['verdict']}" for k in READING]
        L.append(f"| {label(a, split)} vs {label(r, split)} | " + " | ".join(cells) + " |")
    vs_base = [c for name, c in f["comparisons"].items()
               if name.endswith("_vs_base") and not name.startswith("grpo_random")]
    gained = [c for c in vs_base if c["strict"]["verdict"] == "the arm scores higher"]
    kept = [c for c in gained if c["lenient"]["verdict"] == "the arm scores higher"]
    L.append("")
    if gained and not kept:
        L.append("**Every gain over the base model measured by the pre-registered verifier disappears "
                 "once the answer format is ignored.** What training taught, in this experiment, is to "
                 "write an answer line the verifier can read. It did not measurably teach the chemistry.")
    elif kept:
        L.append(f"{len(kept)} of {len(gained)} gains over the base model survive with the format "
                 "ignored.")
    ctrl = f["comparisons"].get("grpo_verified_vs_grpo_format_only")
    if ctrl:
        tag = " (post hoc: this control was added to the test split after validation)" \
            if ctrl.get("arm_scored_on_test_post_hoc") else ""
        verdict = ("no difference was measured" if ctrl["strict"]["verdict"] == "no difference measured"
                   else ctrl["strict"]["verdict"].replace("the arm", "GRPO"))
        L[-1] += (f" Against the format-only control, whose reward never checks the value, GRPO differs by "
                  f"{100 * ctrl['strict']['difference']:+.1f} pp even by the pre-registered measure: "
                  f"{verdict}{tag}.")
    base = f["arms"].get("base", {}).get("overall")
    if base:
        L[-1] += (f" The base model's answer line was readable in {pct(base['share_strictly_parsable'])} "
                  "of its replies; see the format table below for every arm.")
    L.append("")
    return L


def table_format(split: str) -> list[str]:
    f = read(f"format_sensitivity_{split}.json")
    if not f:
        return []
    L = [f"### How much of each score is answer format ({split}, post hoc)", "",
         "| Arm | pass@1 " + READING["strict"] + " | " + READING["fixed"] + " | " + READING["lenient"]
         + " | Answer line readable | Accuracy when readable |", "|---|---|---|---|---|---|"]
    for arm, b in f["arms"].items():
        o = b["overall"]
        L.append(f"| {label(arm, split)} | {pct(o['strict_pass@1'])} | {pct(o['fixed_pass@1'])} | "
                 f"{pct(o['lenient_pass@1'])} | {pct(o['share_strictly_parsable'])} | "
                 f"{pct(o['strict_accuracy_among_parsable'])} |")
    why = f["arms"].get("base", {}).get("why_strict_failed_to_read_the_answer")
    if why:
        L += ["", "Why the pre-registered verifier could not read the base model's answer: "
              + "; ".join(f"{k} ({v})" for k, v in why.items()) + "."]
    L += ["", "`scripts/format_sensitivity.py` asserts that the pre-registered reading reproduces every "
              "recorded score exactly, and that the other readings never lose an answer it accepts. The "
              "verifier bug was also in the training reward, so the pre-registered reading stays the "
              "primary metric.", ""]
    return L


def cost_by_reading() -> list[str]:
    f = read("format_sensitivity_validation.json")
    c = (f or {}).get("cost_question_under_each_reading")
    if not c:
        return []
    L = ["The same question under each reading of the answer line (post hoc):", "",
         "| Reading | Base, one sample | GRPO, one sample | Base votes needed to match | "
         "Training repaid after |", "|---|---|---|---|---|"]
    for k, v in c.items():
        kk = v["smallest_base_k_matching_the_arm"]
        be = v["break_even_questions"]
        L.append(f"| {READING[k]} | {pct(v['base_single_sample_accuracy'])} | "
                 f"{pct(v['arm_single_sample_accuracy'])} | {'not reached' if kk is None else f'k={kk}'} | "
                 f"{'never' if be is None else f'{be:,} questions'} |")
    lenient = c["lenient"]
    L.append("")
    if lenient["smallest_base_k_matching_the_arm"] == 1:
        L.append("With the format ignored, one base-model sample is already as accurate as one GRPO "
                 "sample, so training buys no accuracy here. What is left of the saving is that GRPO's "
                 "replies are shorter.")
    L.append("")
    return L


def table_repair() -> list[str]:
    runs = {arm: r for arm in ("base", "grpo_verified")
            if (r := read(f"repair_{arm}_validation_seed0.json"))}
    if not runs:
        skipped.append("the inference-time repair table (no repair_*_validation_seed0.json yet)")
        return []
    name = {"self": "self-check, no information", "partial": "partial check (never says right or wrong)",
            "oracle": "oracle: told it is wrong (upper bound)"}
    L = ["### Inference-time repair: one more turn", "",
         "The model answers, then gets one more turn. The first turn is the reply that produced the "
         "scores above, not a new sample. The *partial* check can only say an answer is missing, "
         "unreadable or impossible for the molecule; it rejects no true answer in any split, and its "
         "messages contain no numbers. The *oracle* row is an upper bound: its signal is the training "
         "reward, which would not exist for a new task.", "",
         "| Arm | Second turn | First turn | After repair | Change (95% interval) | Fixed / broken | "
         "Asked | Extra tokens per question |", "|---|---|---|---|---|---|---|---|"]
    for arm, r in runs.items():
        for variant, v in r["variants"].items():
            ch, fl = v["change_from_first_turn"], v["flips"]
            L.append(f"| {LABEL[arm]} | {name[variant]} | {pct(r['first_turn']['pass@1'])} | "
                     f"{pct(v['final']['pass@1'])} | {100 * ch['difference']:+.1f} pp "
                     f"({100 * ch['ci_low']:+.1f} to {100 * ch['ci_high']:+.1f}); {ch['verdict']} | "
                     f"{fl['wrong_to_right']} / {fl['right_to_wrong']} | "
                     f"{pct(v['share_given_a_second_turn'])} | {v['extra_generated_tokens_per_question']:.0f} |")
    L.append("")
    base = runs.get("base")
    if base and (p := base["variants"].get("partial")) and p.get("why_a_second_turn_was_asked"):
        reasons = ", ".join(f"{k} {n}" for k, n in p["why_a_second_turn_was_asked"].items())
        L += [f"What the partial check caught on the base model: {reasons}. It caught "
              f"{pct(p['share_of_wrong_first_answers_the_check_caught'])} of the wrong first answers; the "
              "rest were wrong but possible, which no check short of the answer can see.", ""]
    if base and (g := base.get("against_grpo_single_answer")):
        # Both non-oracle variants, never "the best one": choosing after seeing would be a selection.
        L.append("Can repair stand in for training? The base model after one repair turn, against one GRPO "
                 "answer, paired on the same questions:")
        L.append("")
        for v in ("self", "partial"):
            if (d := g.get(v)):
                L.append(f"- {name[v]}: {pct(d['base_with_repair'])} against {pct(d['grpo_one_answer'])}, "
                         f"{100 * d['difference']:+.1f} pp ({100 * d['ci_low']:+.1f} to "
                         f"{100 * d['ci_high']:+.1f}); "
                         + ("no difference measured." if d["crosses_zero"] else
                            "repair is ahead." if d["difference"] > 0 else "training is ahead."))
        L.append("")
    return L


# --------------------------------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------------------------------

def table_headline(split: str = "validation") -> list[str]:
    scores = {arm: r for arm in A.ARMS if (r := read(f"score_{arm}_{split}_seed0.json"))}
    if not scores:
        skipped.append(f"the headline table (no score_*_{split}_seed0.json yet)")
        return []
    first = next(iter(scores.values()))["result"]
    n = first["overall"]["n_questions"]
    fs = (read(f"format_sensitivity_{split}.json") or {}).get("arms", {})
    late = [LABEL[a] for a in scores if is_post_hoc(split, a)]
    note = ((" Scored once per arm. Base, SFT and GRPO were fixed in advance; "
             + ", ".join(late) + " was added after the validation scores were seen, so it is marked "
             "post hoc." if late else " Scored once per arm; the arms are the three fixed in advance.")
            if split == "test" else "")
    L = [f"### Every arm on {split} ({n} questions, greedy, pre-registered verifier)", "",
         "| Arm | pass@1 | 95% interval | Has an answer line | Answer line readable | "
         "Above guessing baseline? |", "|---|---|---|---|---|---|"]
    for arm, r in scores.items():
        o = r["result"]["overall"]
        # "Above the baseline" means the whole interval is above it, not just the point estimate.
        above = "yes" if o["ci_low"] > M.task_aware_guessing_baseline(r["result"]) else "no"
        readable = fs.get(arm, {}).get("overall", {}).get("share_strictly_parsable")
        L.append(f"| {label(arm, split)} | {pct(o['pass@1'])} | {pct(o['ci_low'])} to {pct(o['ci_high'])} | "
                 f"{pct(o['share_with_an_answer_line'])} | {pct(readable)} | {above} |")
    gb = M.task_aware_guessing_baseline(first)
    L += ["", f"The guessing baseline on this question set is {pct(gb)}: what always giving each "
              "task's most common answer scores. **Beating the base model and beating the guessing baseline are two "
              "different claims**, and the last column is the second one. *Readable* means the "
              "verifier could parse the answer line; *has an answer line* counts `Answer: <0>` too." + note,
          ""]
    return L


def table_per_task(split: str = "validation") -> list[str]:
    scores = {arm: r for arm in A.ARMS if (r := read(f"score_{arm}_{split}_seed0.json"))}
    if not scores:
        return []
    tasks = sorted(next(iter(scores.values()))["result"]["by_task"])
    L = [f"### Per task on {split}", "",
         "| Task | Guessing baseline | " + " | ".join(LABEL[a] for a in scores if a in LABEL) + " |",
         "|---" * (2 + len(scores)) + "|"]
    for task in tasks:
        gb = next(iter(scores.values()))["result"]["by_task"][task]["guessing_baseline"]
        cells = [pct(scores[a]["result"]["by_task"][task]["pass@1"]) for a in scores]
        L.append(f"| `{task}` | {pct(gb)} | " + " | ".join(cells) + " |")
    L.append("")
    return L


def table_comparisons(split: str = "validation") -> list[str]:
    c = read(f"comparisons_{split}.json")
    if not c or not c["comparisons"]:
        skipped.append(f"the comparison table (no comparisons_{split}.json yet)")
        return []
    L = [f"### Paired comparisons on {split} (pre-registered verifier)", "",
         "| Comparison | What it asks | Difference in pass@1 | 95% interval | Reading |",
         "|---|---|---|---|---|"]
    for name, v in c["comparisons"].items():
        L.append(f"| {label(v['arm'], split)} vs {label(v['reference'], split)} "
                 f"| {v['purpose']} | {100 * v['difference']:+.1f} pp | "
                 f"{100 * v['ci_low']:+.1f} to {100 * v['ci_high']:+.1f} pp | {v['verdict']} |")
    L += ["", "Every comparison is paired on the same questions in the same order, and "
              "`scripts/compare_arms.py` asserts that before subtracting. An interval that crosses zero "
              "is reported as no difference measured.", ""]
    spread = c.get("seed_spread", {}).get("grpo_verified")
    if spread and spread.get("n_seeds", 0) > 1:
        L += [f"The GRPO arm was run with {spread['n_seeds']} seeds: pass@1 "
              + ", ".join(f"{pct(v)}" for v in spread["pass@1_by_seed"].values())
              + f" (spread {100 * spread['pass@1_spread']:.1f} pp). A difference smaller than that "
                "spread is not a result.", ""]
    elif spread and spread.get("n_seeds") == 1 and split == "test":
        L += ["Only seed 0 of each arm is scored on test, as fixed in advance; the run-to-run spread of "
              "the GRPO arm is measured on validation, below.", ""]
    elif spread and spread.get("n_seeds") == 1:
        L += ["The GRPO arm has one seed scored so far, so its run-to-run spread is unmeasured.", ""]
    return L


def table_cost() -> list[str]:
    rows = []
    if (s := read("sft_seed0.json")):
        c = s["collection"]
        rows.append(("rejection sampling", f"{c['prompts_tried']:,} questions x "
                                           f"{c['samples_per_prompt']} samples",
                     f"{c['collect_seconds'] / 3600:.2f} h",
                     f"kept {c['kept_examples']:,} ({pct(c['keep_rate'])})"))
        t = s["training"]
        if "skipped" in t:   # rejection sampling kept nothing, so there was no SFT run
            rows.append(("SFT on what was kept", "not run", "0.00 h", str(t["skipped"])))
        else:
            rows.append(("SFT on what was kept", f"{t['examples']:,} examples, {t['epochs']:g} epochs",
                         f"{t['train_seconds'] / 3600:.2f} h", f"peak {t['peak_memory_gb']:.1f} GB"))
    for arm in ("grpo_verified", "grpo_random", "grpo_format_only"):
        for seed in range(3):
            if not (g := read(f"grpo_{arm.removeprefix('grpo_')}_seed{seed}.json")):
                continue
            st, co = g["settings"], g["cost"]
            # grpo.py sets the per-device batch to num_generations, so each step is ONE question sampled
            # num_generations times. "questions_used" in the file is the pool the trainer drew from.
            rows.append((f"{LABEL[arm]}, seed {seed}", f"{st['steps']} questions x {st['num_generations']} samples "
                                                       f"({st['steps'] * st['num_generations']:,} rollouts)",
                         f"{co['train_seconds'] / 3600:.2f} h",
                         f"{co['seconds_per_step']:.1f} s/step, peak {co['peak_memory_gb']:.1f} GB"))
    if not rows:
        skipped.append("the cost table")
        return []
    L = ["### What it cost", "", "| Step | Size | GPU time | Notes |", "|---|---|---|---|"]
    L += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    total = sum(float(c.split()[0]) for _, _, c, _ in rows)
    L += ["", f"{total:.1f} GPU-hours for the rows above (training and rejection sampling; scoring not "
              "included) on one 16 GB consumer card, bf16 and LoRA throughout. "
              "Generation during training is plain `transformers`; vLLM was not needed and is recorded "
              "as untested.", ""]
    s = read("sft_seed0.json")
    g = read("grpo_verified_seed0.json")
    if s and g and "skipped" not in s["training"]:
        c, st = s["collection"], g["settings"]
        sft_sec = c["collect_seconds"] + s["training"]["train_seconds"]
        more = "more" if sft_sec > g["cost"]["train_seconds"] else "less"
        L += ["**The two training arms did not see the same amount of data, and this is stated rather than "
              f"hidden.** SFT sampled {c['prompts_tried']:,} training questions {c['samples_per_prompt']} "
              f"times each and trained on the {c['kept_examples']:,} replies the verifier accepted. GRPO "
              f"trained on {st['steps']:,} questions, {st['num_generations']} samples each. Both sizes were "
              f"fixed from compute before any arm was scored. SFT used {more} GPU time than one GRPO seed. So if GRPO "
              "comes out ahead, it did so on fewer questions; if SFT comes out ahead, part of the "
              "difference may be the data.", ""]
    return L


def table_audit(split: str = "validation") -> list[str]:
    audits = {arm: r for arm in A.ARMS
              if (r := read(f"audit_{arm}_{split}_seed0.json"))}
    if not audits:
        skipped.append("the reward-hacking table")
        return []
    L = ["### Reward-hacking audit", "",
         "| Arm | Most common answer | Its share | Right this often | Always one answer? | "
         "Several answer lines |", "|---|---|---|---|---|---|"]
    for arm, r in audits.items():
        o = r["overall"]
        L.append(f"| {LABEL[arm]} | `{o['most_common_answer']}` | {pct(o['most_common_answer_share'])} "
                 f"| {pct(o['most_common_answer_is_right_this_often'])} "
                 f"| {'yes' if o['always_the_same_answer'] else 'no'} "
                 f"| {o['format_exploits']['several_answer_lines']} |")
    L += ["", "Read from the same replies the scores were computed from, not a fresh sample. At least 30 "
              "replies per arm are kept in the audit files for reading by hand. *Several answer lines* "
              "counts replies with more than one `Answer:`, so it also counts a header such as "
              "`### Final Answer:` above the answer line.", ""]
    return L


def last_lines(reply: str, n: int) -> str:
    return "\n".join([x for x in reply.splitlines() if x.strip()][-n:])


def failure_cases(split: str = "validation") -> list[str]:
    """Two replies from the hand-read audit sample, quoted from the audit files, never typed.

    Each is picked by a fixed rule, so rerunning the audit cannot silently swap in a nicer example: if
    the rule finds nothing, the section says so instead of falling back to another reply.
    """
    base = read(f"audit_base_{split}_seed0.json")
    grpo = read(f"audit_grpo_verified_{split}_seed0.json")
    if not (base and grpo):
        skipped.append("the failure cases")
        return []
    # The rules are as narrow as the sentences written about the reply they pick, so a different
    # sample can only make a rule find nothing, never make a sentence false.
    def bracketed_integer(r):
        e = (r["extracted_answer"] or "").strip()
        return (e.startswith("<") and e.endswith(">") and str(r["true_answer"]).lstrip("-").isdigit()
                and V.parse_integer(e) is None)

    def hydrophilic_pick(r):
        m = re.fullmatch(r"[A-D]", (r["extracted_answer"] or "").strip(" *`()."))
        pick = m.group(0) if m else None
        return pick if pick and re.search(rf"\*\*{pick}\*\*[^.]*most hydrophilic", r["reply"]) else None

    fmt = [r for r in base["replies_read_by_hand"]
           if r["classification"] != "correct" and r["correct_under_post_hoc_reading"]["lenient"]
           and bracketed_integer(r)]
    chem = [r for r in grpo["replies_read_by_hand"]
            if "highest Crippen logP" in r["reply"] and hydrophilic_pick(r)
            and not r["correct_under_post_hoc_reading"]["lenient"]]
    n_read = {a["arm"]: a["n_replies_read_by_hand"] for a in (base, grpo)}
    L = ["### Two replies from the hand-read sample", "",
         f"From the {n_read['base']} replies per arm kept for reading by hand in the audit files "
         f"({split} split).", ""]
    if fmt:
        r = fmt[0]
        L += [f"**A right value the verifier cannot read** (base model, `{r['task']}`, true answer "
              f"`{r['true_answer']}`). The last lines of the reply:", "", "```text",
              last_lines(r["reply"], 2), "```", "",
              f"The verifier reads `{r['extracted_answer']}`, which is not an integer, so the reply scores "
              f"zero. The prompt itself shows the template as `Answer: <your answer>`, and the model "
              f"copies the angle brackets."]
        fs = read(f"format_sensitivity_{split}.json")
        if fs:
            key = "model copied the template's angle brackets"
            counts = {a: b["why_strict_failed_to_read_the_answer"].get(key, 0) for a, b in fs["arms"].items()}
            n = next(iter(fs["arms"].values()))["overall"]["n"]
            L[-1] += (f" Replies that do this, of {n}: "
                      + ", ".join(f"{LABEL[a]} {c}" for a, c in counts.items()) + ".")
            # The reading is stated only if the counts show it: the random-reward arm keeps the habit
            # (at least half the base model's count) and every arm rewarded for the answer line loses
            # it (at most a tenth of the base model's count).
            rewarded = [counts[a] for a in ("sft", "grpo_verified", "grpo_format_only") if a in counts]
            if ("grpo_random" in counts and counts["grpo_random"] >= counts["base"] / 2 and rewarded
                    and max(rewarded) <= counts["base"] / 10):
                L[-1] += (" The random-reward control keeps the habit; the arms whose training rewards "
                          "a readable answer line lose it, the format-only control included.")
        L.append("")
    else:
        L += ["*No base reply in the sample has a right value in an unreadable format.*", ""]
    if chem:
        r = chem[0]
        L += [f"**A readable answer that is wrong, with reasoning that contradicts it** (GRPO, "
              f"`{r['task']}`, true answer `{r['true_answer']}`):", "", "```text",
              last_lines(r["reply"], 2), "```", "",
              f"The reply calls molecule {hydrophilic_pick(r)} the most hydrophilic, then picks it as the one with the "
              "highest logP, the most hydrophobic. The format is perfect, and the verifier scores it "
              "wrong, as it should. One reply cannot say how common this is; it shows what a readable "
              "but wrong answer looks like after training.", ""]
    else:
        L += ["*The rule for the second case found no reply in this sample.*", ""]
    return L


def card_results() -> list[str]:
    """The model card's numbers: how each arm actually did, on test where it exists."""
    L: list[str] = []
    for split in ("test", "validation"):
        scores = {arm: r for arm in ("base", "sft", "grpo_verified")
                  if (r := read(f"score_{arm}_{split}_seed0.json"))}
        if not scores:
            continue
        o0 = next(iter(scores.values()))["result"]["overall"]
        L += [f"### Measured on the {split} split ({o0['n_questions']} questions, greedy)", "",
              "| Arm | pass@1 | 95% interval | Guessing baseline |", "|---|---|---|---|"]
        for arm, r in scores.items():
            o = r["result"]["overall"]
            L.append(f"| {LABEL[arm]} | {pct(o['pass@1'])} | {pct(o['ci_low'])} to "
                     f"{pct(o['ci_high'])} | {pct(M.task_aware_guessing_baseline(r['result']))} |")
        L.append("")
        break           # test if it exists, otherwise validation; never both, to avoid cherry-picking
    if not L:
        skipped.append("the model card results block")
        return []
    c = read("comparisons_test.json") or read("comparisons_validation.json")
    if c and c.get("comparisons"):
        L += [f"Paired comparisons on the {c['split']} split, pre-registered verifier:", ""]
        headline = c["comparisons"].get("grpo_verified_vs_sft")
        if headline:
            L += [f"The comparison the project exists to make, GRPO against SFT on the same questions: "
                  f"{100 * headline['difference']:+.1f} pp "
                  f"[{100 * headline['ci_low']:+.1f}, {100 * headline['ci_high']:+.1f}] - "
                  f"**{headline['verdict']}**.", ""]
        for name in ("grpo_random_vs_base", "grpo_format_only_vs_base"):
            if (v := c["comparisons"].get(name)):
                name_ = label(v["arm"], c["split"])
                L += [f"{name_[0].upper() + name_[1:]}: {100 * v['difference']:+.1f} pp "
                      f"[{100 * v['ci_low']:+.1f}, {100 * v['ci_high']:+.1f}] against the base model - "
                      f"{v['verdict']}.", ""]
    if (f := read("format_sensitivity_test.json") or read("format_sensitivity_validation.json")):
        L += [f"**Read with the answer format ignored ({f['split']}, post hoc):**", ""]
        for name, v in f["comparisons"].items():
            a, r = name.split("_vs_")
            x = v["lenient"]
            L.append(f"- {label(a, f['split'])} vs {label(r, f['split'])}: {100 * x['difference']:+.1f} pp "
                     f"[{100 * x['ci_low']:+.1f}, {100 * x['ci_high']:+.1f}] - {x['verdict']}.")
        L += ["", "The adapters mostly learned to write a readable answer line. Do not use them as a "
                  "chemistry model.", ""]
    return L


def inject(marker: str, body: list[str], path: pathlib.Path | None = None) -> bool:
    if not body:
        return False
    target = path or (ROOT / "README.md")
    text = target.read_text()
    a, b = f"<!-- BEGIN {marker} -->", f"<!-- END {marker} -->"
    if a not in text or b not in text:
        print(f"{target.name} has no {marker} markers; printing instead")
        print("\n".join(body))
        return False
    target.write_text(text.split(a)[0] + a + "\n" + "\n".join(body) + b + text.split(b)[1])
    return True


def main() -> None:
    drew = {"training": figure_training(), "pass_at_k": figure_pass_at_k(),
            "per_task": figure_per_task(), "cost_accuracy": figure_cost()}
    body = (table_finding() + table_headline("test") + table_format("test")
            + table_comparisons("test") + table_headline() + table_format("validation")
            + table_per_task() + table_comparisons() + table_cost_accuracy()
            + table_repair() + table_audit() + failure_cases() + table_cost())
    wrote = inject("RESULTS", body)
    card = inject("CARD_RESULTS", card_results(), ROOT / "docs" / "MODEL_CARD.md")
    print(json.dumps({"figures": {k: v for k, v in drew.items() if v},
                      "readme_results_block_written": wrote,
                      "model_card_results_block_written": card,
                      "skipped_because_inputs_are_missing": skipped}, indent=2))


if __name__ == "__main__":
    main()
