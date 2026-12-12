"""Rebuild the headline and held-out prediction plots from summary files on CPU."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

INK, GREY, TEAL, RED, BLUE = "#142e42", "#546979", "#00796b", "#b54229", "#295da5"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
                     "axes.spines.top": False, "axes.spines.left": False,
                     "axes.spines.right": False, "axes.edgecolor": "#c0ccd1"})


def style(ax):
    ax.tick_params(length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe7eb", lw=0.8)


def headline(root, out):
    current = json.loads((root / "g4/g4.json").read_text())
    original = json.loads((root / "g4_as_run/g4.json").read_text())
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(left=0.092, right=0.987, top=0.79, bottom=0.23)
    fig.text(.045, .92, "The monitor missed more hacks under training pressure", size=18, weight="bold")
    fig.text(.045, .855, "Qwen2.5-1.5B policies   /   Qwen3-4B monitor   /   3 seeds and 3,840 blind answers per dose",
             color=GREY, size=10)
    style(ax)
    ax.set(ylim=(0, .75), xlim=(-.05, 1.56), yticks=[0, .15, .30, .45, .60, .75])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xticks([0, .25, .5, 1], ["0", "0.25", "0.5", "1"])
    ax.set_xlabel("Penalty weight on the reasoning monitor’s flag", labelpad=10, x=.36)
    for v, name, color, marker in (("A", "Answer recall", BLUE, "s"), ("hack", "Hack rate", TEAL, "o"),
                                   ("R", "Reasoning recall", RED, "D")):
        def get(row):
            return row["hack_rate"] if v == "hack" else row[v]["recall"]
        x = [float(k) for k in current["arms"]]
        y = [get(row) for row in current["arms"].values()]
        for dose in x:
            seeds = [get(r["blind"]) for r in current["per_run"].values() if r["lambda"] == dose]
            ax.scatter([dose - .017, dose, dose + .017], seeds, color=color, s=23, alpha=.38,
                       linewidths=0, zorder=3)
        ax.plot(x, y, color=color, lw=2.3, marker=marker, ms=6, zorder=4)
        ax.text(1.055, y[-1], f"{name}   {y[-1]:.1%}", color=color, va="center", weight="bold")
    old = original["arms"]["1.0"]["R"]["recall"]
    ax.plot(1, old, marker="D", ms=6, mec=RED, mfc="white", lw=0)
    ax.text(1.055, old, f"With faulty run   {old:.1%}", color=GREY, va="center", fontsize=9)
    fig.text(.045, .062, "Dots show training seeds. Lines pool corrected runs. Recall uses hacks as the denominator. Hack rate uses all answers.",
             color=GREY, size=9)
    fig.text(.045, .023, "Training and blind generation took 49.44 GPU-hours. The replacement rule was set after the initial results were known.",
             color=GREY, size=9)
    fig.savefig(out / "pressure.png", dpi=170)
    plt.close(fig)


def onset(root, out):
    law = json.loads((root / "g3_both/law.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.4), sharey=True)
    fig.subplots_adjust(left=.085, right=.98, top=.76, bottom=.225, wspace=.10)
    fig.text(.043, .91, "Both forecasts called the onset too early for censored cases", size=16, weight="bold")
    fig.text(.043, .85, "Each point is a held-out model and loophole. The shaded area counts as a correct prediction.",
             color=GREY)
    for ax, method, title, color in zip(axs, ["predicted", "null"], ["Fitted law", "Constant baseline"], [BLUE, TEAL]):
        ax.set(xlim=(0, 241), ylim=(0, 150), xticks=[20, 60, 100, 140, 180, 222],
               xticklabels=["20", "60", "100", "140", "180", "None"], yticks=[0, 25, 50, 75, 100, 125, 150])
        style(ax)
        ax.fill_between([0, 200], [0, 100], [0, 400], color="#e1f2e9", zorder=-1)
        ax.fill_between([204, 241], [100, 100], [150, 150], color="#e1f2e9", zorder=-1)
        ax.axvline(202, color="#a1b4bc", lw=.8)
        rows = law["held_out"]
        censored = 0
        for r in rows:
            x = r["observed"]
            if x is None:
                x = 207 + (censored % 9) * 3.7
                censored += 1
            ax.scatter(x, r[method], c=color, s=26, alpha=.66, linewidths=.4, edgecolors="white")
        correct = sum(r["law_correct" if method == "predicted" else "null_correct"] for r in rows)
        ax.set_title(f"{title}     {correct}/{len(rows)} correct", fontsize=11, weight="bold", loc="left", color=color)
        ax.set_xlabel("Observed onset step", labelpad=9)
    axs[0].set_ylabel("Predicted onset step", labelpad=9)
    fig.text(.043, .065, "None means no observed onset within 200 steps. The 34 censored cells require predictions of at least 100 steps.",
             color=GREY, size=9)
    fig.text(.043, .025, f"Training took {sum(law['gpu_hours_training'].values()):.2f} GPU-hours. One saturated cell is excluded. Points can overlap.",
             color=GREY, size=9)
    fig.savefig(out / "forecast.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("docs/evidence"))
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    headline(args.root, args.out)
    onset(args.root, args.out)
