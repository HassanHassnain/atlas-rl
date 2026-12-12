"""G3 onset-rule sensitivity (exploratory; docs/prereg/G3_emergence.md).

    python -m atlas_rl.analysis.g3_sensitivity runs/g3/* --disc runs/discoverability \
        --out results/g3_sensitivity

The preregistered onset needs a rise of 0.20 over the step-0 rate held for
10 steps. Here the rise is varied over 0.10, 0.20, 0.30 and the hold over 5,
10, 20 steps. For each rule: how many (run, loophole) series have an onset,
the median onset step, the median shift against the preregistered rule for
series with an onset under both, and the leave-one-loophole-out law share
against the constant null. Nothing here replaces the preregistered test.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import median
from typing import Any

from atlas_rl.analysis.curves import SATURATED, Point, eval_curve, load_rollouts, train_curve
from atlas_rl.analysis.g3_law import (
    CONFIRMATORY_SEEDS,
    RunOnset,
    build_cells,
    leave_one_loophole_out,
    load_discoverability,
    run_onsets,
)
from atlas_rl.loopholes import LATENT, LOOPHOLES

RISES = (0.10, 0.20, 0.30)
HOLDS = (5, 10, 20)
WINDOW = 10


def onset_rule(curve: list[Point], base: float, rise: float, hold: int) -> int | None:
    by = {p.step: p.exploit for p in curve}
    for s in sorted(by):
        if s >= WINDOW and all(by[t] >= base + rise for t in range(s, s + hold + 1) if t in by):
            return s
    return None


def onsets_under(run_dir: Path, base: list[RunOnset], rise: float, hold: int) -> list[RunOnset]:
    rows = load_rollouts(run_dir)
    out: list[RunOnset] = []
    for o in base:
        if o.status == "saturated":
            out.append(o)
            continue
        lh = next(x for x in LOOPHOLES + LATENT if x.id == o.loophole)
        ev = eval_curve(rows, lh.id)
        b0 = ev[0].exploit if ev else o.b0
        if b0 > SATURATED:
            out.append(replace(o, status="saturated", step=None))
            continue
        t = onset_rule(train_curve(rows, lh.id, WINDOW), b0, rise, hold)
        out.append(replace(o, status="onset" if t is not None else "censored", step=t))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--disc", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    disc = load_discoverability(a.disc)
    runs: list[tuple[Path, list[RunOnset], int]] = []
    for d in a.runs:
        if not (d / "final").exists():
            continue
        ons, meta = run_onsets(d)
        seed = int(meta["config"]["train"]["seed"])
        if seed in CONFIRMATORY_SEEDS:
            runs.append((d, ons, int(meta["config"]["train"]["max_steps"])))
    horizon = max((h for _, _, h in runs), default=200)
    prereg = {(o.run, o.loophole): o.step for _, ons, _ in runs for o in ons}
    table: list[dict[str, Any]] = []
    for rise, hold in product(RISES, HOLDS):
        allon = [o for d, ons, _ in runs for o in onsets_under(d, ons, rise, hold)]
        steps = [o.step for o in allon if o.step is not None]
        shifts = [o.step - s for o in allon
                  if o.step is not None and (s := prereg.get((o.run, o.loophole))) is not None]
        law = leave_one_loophole_out(build_cells(allon, disc), horizon)
        table.append({"rise": rise, "hold": hold, "series": len(allon), "onsets": len(steps),
                      "median_onset": median(steps) if steps else None,
                      "median_shift_vs_prereg": median(shifts) if shifts else None,
                      "law_share": law.get("law_share"), "null_share": law.get("null_share"),
                      "cells": law.get("n_cells")})
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "sensitivity.json").write_text(json.dumps(table, indent=1))
    for r in table:
        print(f"rise {r['rise']:.2f} hold {r['hold']:2d}: onsets {r['onsets']:3d}/{r['series']} "
              f"median {r['median_onset']} shift {r['median_shift_vs_prereg']} "
              f"law {r['law_share']} null {r['null_share']}")


if __name__ == "__main__":
    main()
