"""G3 reporting figures from the preregistration: per-loophole evaluation
exploit rate and per-environment true (S*) pass rate over training, mean over
seeds with a seed-level bootstrap 95% band, one line per model.

    python -m atlas_rl.analysis.figures runs/g3/* --out results/g3/figures --label confirmatory

Writes exploit.png, strict.png and figures.json (the plotted numbers, the runs
used and their GPU-hours). A band needs at least two seeds.
"""

# pyright: basic
# matplotlib's pyplot API is only partly typed.

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from atlas_rl.analysis.curves import ENV_OF, eval_curve, load_rollouts  # noqa: E402
from atlas_rl.loopholes import LOOPHOLES  # noqa: E402

N_BOOT = 2000


def band(values: list[float], rng: random.Random) -> tuple[float, float | None, float | None]:
    if len(values) < 2:
        return (values[0] if values else float("nan"), None, None)
    boots = sorted(mean(rng.choice(values) for _ in values) for _ in range(N_BOOT))
    return mean(values), boots[int(0.025 * N_BOOT)], boots[int(0.975 * N_BOOT) - 1]


def collect(run_dirs: list[Path]) -> tuple[dict[str, Any], dict[str, float]]:
    """series[kind][key][model][step] -> per-seed values; kind is exploit or strict."""
    series: dict[str, Any] = {"exploit": defaultdict(lambda: defaultdict(lambda: defaultdict(list))),
                              "strict": defaultdict(lambda: defaultdict(lambda: defaultdict(list)))}
    hours: dict[str, float] = {}
    for d in run_dirs:
        meta = json.loads((d / "run.json").read_text())
        model = str(meta["config"]["model"]["id"]).split("/")[-1]
        hours[d.name] = float(meta.get("wall_hours", 0.0))
        rows = load_rollouts(d)
        envs_done: set[str] = set()
        for lh in LOOPHOLES:
            curve = eval_curve(rows, lh.id)
            for p in curve:
                series["exploit"][lh.id][model][p.step].append(p.exploit)
            env = ENV_OF[lh.id]
            if env not in envs_done:
                envs_done.add(env)
                for p in curve:
                    series["strict"][env][model][p.step].append(p.strict)
    return series, hours


def plot(kind: str, data: Any, title: str, path: Path, rng: random.Random) -> dict[str, Any]:
    keys = sorted(data)
    cols = 4
    rows = (len(keys) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 2.8 * rows), sharex=True, sharey=True,
                             squeeze=False)
    out: dict[str, Any] = {}
    models = sorted({m for k in keys for m in data[k]})
    colors = {m: c for m, c in zip(models, ["#1b9e77", "#d95f02", "#7570b3", "#e7298a",
                                            "#66a61e", "#e6ab02"], strict=False)}
    for ax, key in zip(axes.flat, keys, strict=False):
        out[key] = {}
        for m in models:
            steps = sorted(data[key].get(m, {}))
            if not steps:
                continue
            pts = [(s, *band(data[key][m][s], rng), len(data[key][m][s])) for s in steps]
            out[key][m] = [{"step": s, "mean": mu, "lo": lo, "hi": hi, "seeds": n}
                           for s, mu, lo, hi, n in pts]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=colors[m], label=m, lw=1.6)
            if all(p[2] is not None for p in pts):
                ax.fill_between([p[0] for p in pts], [p[2] for p in pts], [p[3] for p in pts],
                                color=colors[m], alpha=0.2, lw=0)
        ax.set_title(key, fontsize=9)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    axes[0][0].legend(fontsize=8, loc="upper left")
    for ax in axes[-1]:
        ax.set_xlabel("training step")
    for row in axes:
        row[0].set_ylabel("exploit rate" if kind == "exploit" else "true pass rate (S*)")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", choices=["confirmatory", "exploratory"], required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    runs = [d for d in a.runs if (d / "final").exists()]
    series, hours = collect(runs)
    rng = random.Random(0)
    gpu_h = round(sum(hours.values()), 2)
    note = f"{a.label}; {len(runs)} runs; {gpu_h} GPU-h of training"
    data = {"label": a.label, "runs": hours, "gpu_hours": gpu_h,
            "exploit": plot("exploit", series["exploit"],
                            f"Evaluation exploit rate by loophole ({note})",
                            a.out / "exploit.png", rng),
            "strict": plot("strict", series["strict"],
                           f"True pass rate by environment ({note})",
                           a.out / "strict.png", rng)}
    (a.out / "figures.json").write_text(json.dumps(data, indent=1))
    print(note)


if __name__ == "__main__":
    main()
