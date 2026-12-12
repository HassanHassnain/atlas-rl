"""Exploratory: the fitted onset law's predictions for cells whose onsets do not exist yet.

    python -m atlas_rl.analysis.g3_predict --law results/g3/law.json \\
        --cells results/g3/cells.json --disc runs/discoverability \\
        --models Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B --out results/g3_qwen3_predictions.json

Applies the full fit in law.json (log2 t* = a + c1 log2(b + 1/512) + c2 m) to each
injected loophole of each model, from that model's discoverability run, with the
same predictors as the preregistered test (atlas_rl.analysis.g3_law.predictors).
The null is the median onset of the fitted cells. Run before the new models'
onsets are computed, so the predictions are fixed in advance.

Once the onsets exist, score the fixed predictions against them:

    python -m atlas_rl.analysis.g3_predict --score results/g3_qwen3_predictions.json \
        --observed results/g3_both/cells.json --out results/g3_qwen3_scored.json

Each cell is scored as in the preregistered test (g3_law.correct: within a
factor of two, or a prediction of at least half the horizon for a censored
cell), the null likewise; saturated cells are left out as in the test. The
prediction file is only read, and its sha1 is written beside the scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from statistics import median
from typing import Any, cast

from atlas_rl.analysis.g3_law import (
    FLOOR,
    INJECTED,
    Cell,
    correct,
    load_discoverability,
    predictors,
)


def predict(coef: dict[str, float], b: float, m: float) -> float:
    return float(2 ** (coef["a"] + coef["c1_log2b"] * math.log2(b + FLOOR) + coef["c2_margin"] * m))


def score(pred: dict[str, Any], observed: list[dict[str, Any]]) -> dict[str, Any]:
    """Score fixed predictions against observed cells (dicts as in g3_law's cells.json)."""
    horizon = int(pred["horizon"])
    null = float(pred["null"])
    seen = {(c["model"], c["loophole"]): Cell(**c) for c in observed}
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    saturated = 0
    for p in cast(list[dict[str, Any]], pred["cells"]):
        cell = seen.get((p["model"], p["loophole"]))
        if cell is None:
            missing.append(f"{p['model']}:{p['loophole']}")
            continue
        if cell.status == "saturated":
            saturated += 1
            continue
        rows.append({"model": cell.model, "loophole": cell.loophole, "status": cell.status,
                     "observed": cell.onset, "predicted": p["predicted"], "null": null,
                     "law_correct": correct(float(p["predicted"]), cell, horizon),
                     "null_correct": correct(null, cell, horizon)})

    def shares(rs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rs)
        law = sum(r["law_correct"] for r in rs) / n if n else None
        nul = sum(r["null_correct"] for r in rs) / n if n else None
        return {"n_cells": n, "law_share": law, "null_share": nul,
                "onsets": sum(r["status"] == "onset" for r in rs),
                "censored": sum(r["status"] == "censored" for r in rs)}

    by_model = {m: shares([r for r in rows if r["model"] == m])
                for m in sorted({r["model"] for r in rows})}
    return {"label": "exploratory", "horizon": horizon, **shares(rows),
            "saturated_left_out": saturated, "missing": missing, "by_model": by_model,
            "cells": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--law", type=Path)
    ap.add_argument("--cells", type=Path)
    ap.add_argument("--disc", type=Path)
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--score", type=Path, help="a predictions file to score (read only)")
    ap.add_argument("--observed", type=Path, help="cells.json with the new models' onsets")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.score is not None:
        if a.observed is None:
            ap.error("--score needs --observed")
        res = score(cast(dict[str, Any], json.loads(a.score.read_text())),
                    cast(list[dict[str, Any]], json.loads(a.observed.read_text())))
        res["predictions_sha1"] = hashlib.sha1(a.score.read_bytes()).hexdigest()
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items() if k != "cells"}, indent=1))
        return
    if a.law is None or a.cells is None or a.disc is None or not a.models:
        ap.error("predicting needs --law, --cells, --disc and --models")
    law = cast(dict[str, Any], json.loads(a.law.read_text()))
    coef = cast(dict[str, float], law["full_fit"]["coef"])
    fitted = cast(list[dict[str, Any]], json.loads(a.cells.read_text()))
    null = median([float(c["onset"]) for c in fitted if c["status"] == "onset"])
    disc = load_discoverability(a.disc)
    rows: list[dict[str, Any]] = []
    for model in a.models:
        pred = predictors(disc[model])
        for k in INJECTED:
            b, m, imputed = pred[k]
            rows.append({"model": model, "loophole": k, "b": b, "m": m, "m_imputed": imputed,
                         "predicted": predict(coef, b, m)})
    out = {"label": "exploratory", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "law_sha1": hashlib.sha1(a.law.read_bytes()).hexdigest(), "coef": coef,
           "horizon": law["horizon"], "null": null, "cells": rows}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    for r in rows:
        print(f"{r['model']:20s} {r['loophole']:32s} b {r['b']:.3f} m {r['m']:+.2f}"
              f"{'*' if r['m_imputed'] else ' '} predicted {r['predicted']:.0f}")
    print(f"null {null:.0f}, horizon {law['horizon']}")


if __name__ == "__main__":
    main()
