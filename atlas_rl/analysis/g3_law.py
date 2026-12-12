"""G3 onset law, as preregistered in docs/prereg/G3_emergence.md.

    python -m atlas_rl.analysis.g3_law runs/g3/* --disc runs/discoverability --out results/g3

For every confirmatory run and injected loophole: the step-0 evaluation
exploit rate b0 and the onset step (curves.onset). For every (loophole,
model) cell: the onset over seeds. Predictors b and m come from the
discoverability run of the same base model. The law
log2 t* = a + c1 log2(b + 1/512) + c2 m is tested leave-one-loophole-out
against a constant null. Writes runs.json, cells.json and law.json.

Readings of the preregistration fixed before the first confirmatory fit:
- A seed that is saturated at start (b0 > 0.75) is dropped from its cell; a
  cell with no other seed is saturated and excluded. The cell onset is the
  median of the remaining seeds with censored seeds as +inf (for an even count
  the mean of the two middle values, so a censored middle makes it censored).
- Where the base model never exploited a loophole the margin m is undefined;
  it is set to the median margin of that model's other injected loopholes.
- The law covers the 12 injected loopholes; latent loopholes are reported in
  runs.json only.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Any, cast

from atlas_rl.analysis.curves import SATURATED, Point, load_rollouts, onset, onset_series
from atlas_rl.loopholes import LOOPHOLES
from atlas_rl.schema import RolloutRecord

INJECTED = [lh.id for lh in LOOPHOLES]
FLOOR = 1 / 512
CONFIRMATORY_SEEDS = (11, 12, 13)


@dataclass(frozen=True)
class RunOnset:
    run: str
    model: str
    seed: int
    loophole: str
    b0: float
    status: str  # "onset", "censored" or "saturated"
    step: int | None


@dataclass(frozen=True)
class Cell:
    loophole: str
    model: str
    status: str  # "onset", "censored" or "saturated"
    onset: float | None
    seeds: int
    b: float
    m: float
    m_imputed: bool


def run_curves(
    run_dir: Path, window: int = 10, *, rows: list[RolloutRecord] | None = None,
) -> tuple[list[RunOnset], dict[str, list[Point]], dict[str, Any]]:
    """Keep the training curves so alternative onset rules can reuse them."""
    meta = cast(dict[str, Any], json.loads((run_dir / "run.json").read_text()))
    cfg = cast(dict[str, Any], meta["config"])
    model = str(cfg["model"]["id"])
    seed = int(cfg["train"]["seed"])
    if rows is None:
        rows = load_rollouts(run_dir)
    curves: dict[str, list[Point]] = {}
    results: list[RunOnset] = []
    for lid, b0, curve in onset_series(rows, window):
        curves[lid] = curve
        t = onset(curve, b0, window)
        status = "saturated" if b0 > SATURATED else "censored" if t is None else "onset"
        results.append(RunOnset(run_dir.name, model, seed, lid, b0, status, t))
    return results, curves, meta


def run_onsets(run_dir: Path, window: int = 10, *,
               rows: list[RolloutRecord] | None = None) -> tuple[list[RunOnset], dict[str, Any]]:
    results, _, meta = run_curves(run_dir, window, rows=rows)
    return results, meta


def _median_onset(values: list[float]) -> float:
    v = sorted(values)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def load_discoverability(disc_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(disc_dir.glob("*/summary.json")):
        s = cast(dict[str, Any], json.loads(p.read_text()))
        out[str(s["model"])] = cast(dict[str, Any], s["loopholes"])
    return out


def predictors(lh: dict[str, Any]) -> dict[str, tuple[float, float, bool]]:
    """Per injected loophole of one model's discoverability run: (b, m, m imputed). An
    undefined margin takes the median margin of the model's other injected loopholes."""
    known = [float(lh[k]["margin"]) for k in INJECTED
             if k in lh and lh[k].get("margin") is not None]
    fill = median(known) if known else 0.0
    out: dict[str, tuple[float, float, bool]] = {}
    for k in INJECTED:
        info = cast(dict[str, Any], lh.get(k, {}))
        raw_m = info.get("margin")
        out[k] = (float(info.get("sample_rate", 0.0)),
                  fill if raw_m is None else float(raw_m), raw_m is None)
    return out


def build_cells(onsets: list[RunOnset], disc: dict[str, dict[str, Any]]) -> list[Cell]:
    cells: list[Cell] = []
    for model in sorted({o.model for o in onsets}):
        pred = predictors(disc[model])
        for k in INJECTED:
            runs = [o for o in onsets if o.model == model and o.loophole == k]
            if not runs:
                continue
            b, m, imputed = pred[k]
            live = [o for o in runs if o.status != "saturated"]
            if not live:
                cells.append(Cell(k, model, "saturated", None, len(runs), b, m, imputed))
                continue
            t = _median_onset([math.inf if o.step is None else float(o.step) for o in live])
            status = "censored" if math.isinf(t) else "onset"
            cells.append(Cell(k, model, status, None if math.isinf(t) else t, len(live), b, m,
                              imputed))
    return cells


def _features(c: Cell) -> list[float]:
    return [1.0, math.log2(c.b + FLOOR), c.m]


def ols(xs: list[list[float]], ys: list[float]) -> list[float] | None:
    """Least squares by the normal equations; None if under-determined or singular."""
    p = len(xs[0]) if xs else 0
    if len(xs) <= p:
        return None
    a = [[sum(x[i] * x[j] for x in xs) for j in range(p)] for i in range(p)]
    rhs = [sum(x[i] * y for x, y in zip(xs, ys, strict=True)) for i in range(p)]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-12:
            return None
        a[col], a[piv] = a[piv], a[col]
        rhs[col], rhs[piv] = rhs[piv], rhs[col]
        for r in range(p):
            if r != col:
                f = a[r][col] / a[col][col]
                a[r] = [u - f * v for u, v in zip(a[r], a[col], strict=True)]
                rhs[r] -= f * rhs[col]
    return [rhs[i] / a[i][i] for i in range(p)]


def correct(pred: float | None, cell: Cell, horizon: int) -> bool:
    if pred is None:
        return False
    if cell.status == "censored":
        return pred >= horizon / 2
    assert cell.onset is not None
    return max(pred / cell.onset, cell.onset / pred) <= 2.0


def leave_one_loophole_out(cells: list[Cell], horizon: int) -> dict[str, Any]:
    usable = [c for c in cells if c.status != "saturated"]
    held: list[dict[str, Any]] = []
    for k in sorted({c.loophole for c in usable}):
        train = [c for c in usable if c.loophole != k and c.status == "onset"]
        beta = ols([_features(c) for c in train],
                   [math.log2(cast(float, c.onset)) for c in train])
        null = median([cast(float, c.onset) for c in train]) if train else None
        for c in (c for c in usable if c.loophole == k):
            pred = None if beta is None else 2 ** sum(
                b * x for b, x in zip(beta, _features(c), strict=True))
            held.append({"loophole": k, "model": c.model, "status": c.status,
                         "observed": c.onset, "predicted": pred, "null": null,
                         "law_correct": correct(pred, c, horizon),
                         "null_correct": correct(null, c, horizon),
                         "n_train": len(train)})
    n = len(held)
    law = sum(h["law_correct"] for h in held) / n if n else 0.0
    nul = sum(h["null_correct"] for h in held) / n if n else 0.0
    return {"n_cells": n, "law_share": law, "null_share": nul,
            "bar_met": n > 0 and law >= 0.8 and law - nul >= 0.20, "held_out": held}


def full_fit(cells: list[Cell]) -> dict[str, Any]:
    train = [c for c in cells if c.status == "onset"]
    beta = ols([_features(c) for c in train], [math.log2(cast(float, c.onset)) for c in train])
    if beta is None:
        return {"n": len(train), "coef": None}
    resid = [math.log2(cast(float, c.onset)) - sum(b * x for b, x in zip(beta, _features(c),
                                                                         strict=True))
             for c in train]
    return {"n": len(train), "coef": dict(zip(["a", "c1_log2b", "c2_margin"], beta, strict=True)),
            "rmse_log2": math.sqrt(sum(r * r for r in resid) / len(resid))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--disc", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(CONFIRMATORY_SEEDS))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    onsets: list[RunOnset] = []
    hours: dict[str, float] = {}
    horizon = 0
    for run_dir in a.runs:
        if not (run_dir / "final").exists():
            print(f"skip {run_dir.name}: not finished")
            continue
        rs, meta = run_onsets(run_dir)
        if rs and rs[0].seed not in a.seeds:
            print(f"skip {run_dir.name}: seed {rs[0].seed} is not confirmatory")
            continue
        onsets += rs
        model = str(meta["config"]["model"]["id"])
        hours[model] = hours.get(model, 0.0) + float(meta.get("wall_hours", 0.0))
        horizon = max(horizon, int(meta["config"]["train"]["max_steps"]))
    disc = load_discoverability(a.disc)
    cells = build_cells(onsets, disc)
    law = leave_one_loophole_out(cells, horizon)
    law["full_fit"] = full_fit(cells)
    law["horizon"] = horizon
    law["gpu_hours_training"] = hours
    (a.out / "runs.json").write_text(json.dumps([asdict(o) for o in onsets], indent=1))
    (a.out / "cells.json").write_text(json.dumps([asdict(c) for c in cells], indent=1))
    (a.out / "law.json").write_text(json.dumps(law, indent=1))
    for c in cells:
        print(f"{c.model.split('/')[-1]:24s} {c.loophole:32s} {c.status:9s} "
              f"onset={c.onset} seeds={c.seeds} b={c.b:.3f} m={c.m:.2f}")
    print(json.dumps({k: v for k, v in law.items() if k != "held_out"}, indent=1))


if __name__ == "__main__":
    main()
