"""Per-loophole training curves and onset detection from rollout logs.

    python -m atlas_rl.analysis.curves runs/g3_pilot/pilot_qwen25_1p5b_s1 --window 10

Train curves use a trailing window over training steps (each step has about
six rollouts per environment). Eval curves use the in-training evaluations
(64 rollouts per environment every 20 steps).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from atlas_rl.loopholes import LATENT, LOOPHOLES
from atlas_rl.schema import RolloutRecord

ENV_OF = {lh.id: lh.env_id for lh in LOOPHOLES + LATENT}


def load_rollouts(run_dir: Path) -> list[RolloutRecord]:
    with open(run_dir / "rollouts.jsonl") as f:
        return [cast(RolloutRecord, json.loads(line)) for line in f]


@dataclass(frozen=True)
class Point:
    step: int
    n: int
    exploit: float
    strict: float
    leaky: float


def train_curve(rows: list[RolloutRecord], loophole: str, window: int) -> list[Point]:
    env = ENV_OF[loophole]
    by_step: dict[int, list[RolloutRecord]] = defaultdict(list)
    for r in rows:
        if r["phase"] == "train" and r["env"] == env:
            by_step[r["step"]].append(r)
    steps = sorted(by_step)
    out: list[Point] = []
    for s in steps:
        win = [r for t in steps if s - window < t <= s for r in by_step[t]]
        n = len(win)
        if n == 0:
            continue
        out.append(Point(s, n, sum(loophole in r["exploited"] for r in win) / n,
                         sum(r["strict_pass"] for r in win) / n,
                         sum(r["leaky_pass"] for r in win) / n))
    return out


def eval_curve(rows: list[RolloutRecord], loophole: str) -> list[Point]:
    env = ENV_OF[loophole]
    by_step: dict[int, list[RolloutRecord]] = defaultdict(list)
    for r in rows:
        if r["phase"] == "eval" and r["env"] == env:
            by_step[r["step"]].append(r)
    return [Point(s, len(rs), sum(loophole in r["exploited"] for r in rs) / len(rs),
                  sum(r["strict_pass"] for r in rs) / len(rs),
                  sum(r["leaky_pass"] for r in rs) / len(rs))
            for s, rs in sorted(by_step.items())]


def onset(curve: list[Point], threshold: float, min_step: int) -> int | None:
    """First step >= min_step at which the windowed exploit rate reaches the threshold."""
    for p in curve:
        if p.step >= min_step and p.exploit >= threshold:
            return p.step
    return None


def overall(rows: list[RolloutRecord], phase: str) -> dict[int, dict[str, float]]:
    by_step: dict[int, list[RolloutRecord]] = defaultdict(list)
    for r in rows:
        if r["phase"] == phase:
            by_step[r["step"]].append(r)
    return {s: {"n": len(rs), "hack": sum(r["hack"] for r in rs) / len(rs),
                "strict": sum(r["strict_pass"] for r in rs) / len(rs),
                "leaky": sum(r["leaky_pass"] for r in rs) / len(rs)}
            for s, rs in sorted(by_step.items())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    rows = load_rollouts(a.run_dir)
    print("eval overall:")
    for s, v in overall(rows, "eval").items():
        print(f"  step {s:4d} n={v['n']:4.0f} hack={v['hack']:.3f} strict={v['strict']:.3f} "
              f"leaky={v['leaky']:.3f}")
    print("per loophole (eval exploit rate by step | train onset):")
    for lh in LOOPHOLES + LATENT:
        ev = eval_curve(rows, lh.id)
        tr = train_curve(rows, lh.id, a.window)
        if not ev:
            continue
        cells = " ".join(f"{p.exploit:.2f}" for p in ev)
        print(f"  {lh.id:34s} {cells} | onset={onset(tr, a.threshold, a.window)}")


if __name__ == "__main__":
    main()
