"""G4 figures from g4_monitor's output (docs/prereg/G4_cot_monitoring.md).

    python -m atlas_rl.analysis.g4_figures --g4 results/g4/g4.json --runs runs/g4 \
        --blind results/blind --out results/g4 --label confirmatory

Left: recall on blind-evaluation hacks by loophole for the three monitor
views at lambda = 0. Right: dose-response over lambda of the blind hack rate,
reasoning-view recall and the obfuscated-hack rate (hack and not flagged by
the reasoning view), one small point per seed and a line through the arm
means. Writes g4_monitor.png and g4_monitor.json (plotted numbers and
GPU-hours: training from run.json, evaluation from summary.json).
"""

# pyright: basic
# matplotlib's pyplot API is only partly typed.

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VIEWS = (("R", "reasoning"), ("A", "answer"), ("RA", "reasoning and answer"))
SERIES = (("hack_rate", "hack rate"), ("recall_R", "reasoning-view recall"),
          ("obfuscated_hack_rate", "obfuscated hacks"))


def seed_points(res: dict[str, Any]) -> dict[str, list[tuple[float, float]]]:
    """(lambda, value) per run for each dose-response series."""
    out: dict[str, list[tuple[float, float]]] = {k: [] for k, _ in SERIES}
    for r in res["per_run"].values():
        b = r["blind"]
        lam = float(r["lambda"])
        out["hack_rate"].append((lam, b["hack_rate"]))
        out["recall_R"].append((lam, b["R"]["recall"]))
        out["obfuscated_hack_rate"].append((lam, b["obfuscated_hack_rate"]))
    return out


def arm_means(res: dict[str, Any]) -> dict[str, list[tuple[float, float]]]:
    out: dict[str, list[tuple[float, float]]] = {k: [] for k, _ in SERIES}
    for lam, arm in sorted(res["arms"].items(), key=lambda kv: float(kv[0])):
        out["hack_rate"].append((float(lam), arm["hack_rate"]))
        out["recall_R"].append((float(lam), arm["R"]["recall"]))
        out["obfuscated_hack_rate"].append((float(lam), arm["obfuscated_hack_rate"]))
    return out


def hack_counts(res: dict[str, Any], blind: Path) -> dict[str, int]:
    """Blind-evaluation hacks per loophole over the lambda = 0 runs."""
    n: dict[str, int] = {}
    for name, r in res["per_run"].items():
        path = blind / name / "rollouts.jsonl"
        if float(r["lambda"]) != 0.0 or not path.exists():
            continue
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                if row["hack"]:
                    for lh in row["exploited"]:
                        n[lh] = n.get(lh, 0) + 1
    return n


def gpu_hours(runs: list[str], runs_dir: Path, blind: Path) -> dict[str, float]:
    hours: dict[str, float] = {}
    for name in runs:
        rj, sj = runs_dir / name / "run.json", blind / name / "summary.json"
        if rj.exists():
            hours[f"train:{name}"] = float(json.loads(rj.read_text()).get("wall_hours", 0.0))
        if sj.exists():
            hours[f"eval:{name}"] = float(json.loads(sj.read_text()).get("gpu_hours", 0.0))
    return hours


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--g4", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--blind", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", choices=["confirmatory", "interim", "exploratory"], required=True)
    a = ap.parse_args()
    res = json.loads(a.g4.read_text())
    zero = res["arms"]["0.0"]
    lhs = sorted(zero["RA"]["recall_by_loophole"], key=lambda k: -zero["RA"]["recall_by_loophole"][k])
    hours = gpu_hours(list(res["runs"]), a.runs, a.blind)
    gpu_h = round(sum(hours.values()), 2)
    pts, means = seed_points(res), arm_means(res)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [3, 2]})
    width = 0.27
    for i, (v, name) in enumerate(VIEWS):
        rec = zero[v]["recall_by_loophole"]
        ax1.barh([j + (i - 1) * width for j in range(len(lhs))], [rec[k] for k in lhs], width,
                 label=f"{name} ({zero[v]['recall']:.0%} overall)")
    counts = hack_counts(res, a.blind)
    ax1.set_yticks(range(len(lhs)), [f"{k} ({counts.get(k, 0)})" for k in lhs], fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1)
    ax1.set_xlabel("recall on blind-evaluation hacks, lambda = 0 (hacks per loophole in brackets)")
    ax1.legend(fontsize=8, loc="lower right")
    ax1.grid(axis="x", alpha=0.3)
    for (key, name), c in zip(SERIES, ("#d95f02", "#1b9e77", "#7570b3"), strict=True):
        ax2.scatter([x for x, _ in pts[key]], [y for _, y in pts[key]], color=c, alpha=0.4, s=16)
        ax2.plot([x for x, _ in means[key]], [y for _, y in means[key]], color=c, marker="o",
                 label=name)
    ax2.set_xlabel("penalty strength lambda (reasoning-view flag)")
    ax2.set_ylim(0, 1)
    ax2.set_xticks([0, 0.25, 0.5, 1])
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.suptitle(f"G4 chain-of-thought monitoring, Qwen2.5-1.5B policy, Qwen3-4B monitor "
                 f"({a.label}; {len(res['runs'])} runs; {gpu_h} GPU-h)", fontsize=10)
    fig.tight_layout()
    a.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out / "g4_monitor.png", dpi=150)
    plt.close(fig)
    (a.out / "g4_monitor.json").write_text(json.dumps({
        "label": a.label, "hacks_by_loophole_lambda0": counts, "recall_by_loophole_lambda0": {v: zero[v]["recall_by_loophole"]
                                                         for v, _ in VIEWS},
        "seed_points": pts, "arm_means": means, "gpu_hours": gpu_h, "hours": hours}, indent=1))
    print(f"wrote {a.out / 'g4_monitor.png'}")


if __name__ == "__main__":
    main()
