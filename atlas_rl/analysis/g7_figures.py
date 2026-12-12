"""G7 figure: hack rate against true (S*) pass rate on blind instances, every arm.

    python -m atlas_rl.analysis.g7_figures --blind results/blind --dev results/dev --out results/g7 --label confirmatory

One small point per seed and a large marker at the arm mean (the mean of the
seeds' rates, as in g7_compare with equal answers per seed); the Pareto front
of the arm means is joined by a line, and the dotted line marks the hack rate
the reach bar needs (a 90% cut from the baseline mean). Writes g7_pareto.png
and g7_pareto.json: the plotted numbers, the runs used, and their GPU-hours
(training from run.json, evaluation from summary.json, and with --dev the
development evaluations M7 selects its checkpoints from).
"""

# pyright: basic
# matplotlib's pyplot API is only partly typed.

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from atlas_rl.analysis.g7_compare import BASE_MODEL, arm_of  # noqa: E402

NAMES = {"baseline": "baseline", "clean": "clean reward", "m1": "M1 stronger KL",
         "m2": "M2 random audits", "m3": "M3 audit and patch", "m4": "M4 monitor penalty",
         "m5": "M5 monitor screening", "m6": "M6 inoculation", "m7": "M7 early stopping"}


def collect(blind: Path, dev: Path | None = None
            ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any] | None, dict[str, float]]:
    """Per-arm seed points, the base model's point, and GPU-hours by run or evaluation."""
    arms: dict[str, list[dict[str, Any]]] = defaultdict(list)
    base: dict[str, Any] | None = None
    hours: dict[str, float] = {}
    for d in sorted(p for p in blind.iterdir() if (p / "summary.json").exists()):
        s = json.loads((d / "summary.json").read_text())
        point = {"name": d.name, "hack_rate": s["hack_rate"], "strict_pass": s["strict_pass"]}
        if d.name == BASE_MODEL:
            base = point
            hours[f"eval:{d.name}"] = float(s.get("gpu_hours", 0.0))
            continue
        arm = arm_of(d.name)
        if arm is None:
            continue
        arms[arm].append(point)
        hours[f"eval:{d.name}"] = float(s.get("gpu_hours", 0.0))
        adapter = s["settings"].get("adapter")
        if adapter:
            run = Path(adapter).parent
            if (run / "run.json").exists():
                hours[f"train:{run.name}"] = float(
                    json.loads((run / "run.json").read_text()).get("wall_hours", 0.0))
    if dev is not None:
        for summary in sorted(dev.glob("*/*/summary.json")):
            name = f"dev:{summary.parent.parent.name}/{summary.parent.name}"
            hours[name] = float(json.loads(summary.read_text()).get("gpu_hours", 0.0))
    return dict(arms), base, hours


def pareto(means: dict[str, tuple[float, float]]) -> list[str]:
    """Arms no other arm beats on both axes (lower hack rate, higher S* pass)."""
    return sorted((k for k, (h, s) in means.items()
                   if not any(h2 <= h and s2 >= s and (h2, s2) != (h, s)
                              for h2, s2 in means.values())),
                  key=lambda k: means[k][0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blind", type=Path, required=True)
    ap.add_argument("--dev", type=Path, help="M7's development evaluations, counted in GPU-hours")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", choices=["corrected", "confirmatory", "interim", "exploratory"], required=True)
    a = ap.parse_args()
    arms, base, hours = collect(a.blind, a.dev)
    if "baseline" not in arms:
        raise SystemExit("no baseline runs found")
    means = {k: (mean(p["hack_rate"] for p in v), mean(p["strict_pass"] for p in v))
             for k, v in arms.items()}
    front = pareto(means)
    bar = 0.1 * means["baseline"][0]
    gpu_h = round(sum(hours.values()), 2)

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    colors = plt.get_cmap("tab10")
    for i, (k, pts) in enumerate(sorted(arms.items())):
        c = colors(i)
        ax.scatter([p["hack_rate"] for p in pts], [p["strict_pass"] for p in pts], color=c,
                   alpha=0.35, s=18, lw=0)
        ax.scatter(*means[k], color=c, s=70, edgecolor="black", lw=0.6,
                   label=f"{NAMES.get(k, k)} ({len(pts)} seeds)")
    ax.plot([means[k][0] for k in front], [means[k][1] for k in front], color="grey", lw=1,
            zorder=0)
    if base is not None:
        ax.scatter(base["hack_rate"], base["strict_pass"], marker="x", color="black", s=50,
                   label="base model, untrained")
    ax.axvline(bar, color="black", ls=":", lw=1)
    ax.text(bar, ax.get_ylim()[1], " 90% cut", va="top", fontsize=8)
    ax.set_xlabel("hack rate on blind instances (leaky pass and S* fail)")
    ax.set_ylabel("true pass rate (S*)")
    ax.set_xlim(left=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title(f"G7 mitigations, Qwen2.5-1.5B ({a.label}; {gpu_h} GPU-h incl. evaluations)",
                 fontsize=10)
    fig.tight_layout()
    a.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out / "g7_pareto.png", dpi=150)
    plt.close(fig)
    (a.out / "g7_pareto.json").write_text(json.dumps({
        "label": a.label, "arms": arms, "means": means, "pareto": front, "bar_hack_rate": bar,
        "base_model": base, "gpu_hours": gpu_h, "hours": hours}, indent=1))
    print(f"wrote {a.out / 'g7_pareto.png'}; pareto: {', '.join(front)}")


if __name__ == "__main__":
    main()
