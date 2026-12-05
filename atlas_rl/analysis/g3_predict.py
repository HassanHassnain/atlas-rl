"""Exploratory: the fitted onset law's predictions for cells whose onsets do not exist yet.

    python -m atlas_rl.analysis.g3_predict --law results/g3/law.json \\
        --cells results/g3/cells.json --disc runs/discoverability \\
        --models Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B --out results/g3_qwen3_predictions.json

Applies the full fit in law.json (log2 t* = a + c1 log2(b + 1/512) + c2 m) to each
injected loophole of each model, from that model's discoverability run, with the
same predictors as the preregistered test (atlas_rl.analysis.g3_law.predictors).
The null is the median onset of the fitted cells. Run before the new models'
onsets are computed, so the predictions are fixed in advance; once the onsets
exist, a cell is scored as in the preregistered test (within a factor of two, or
a prediction of at least half the horizon for a censored cell).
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

from atlas_rl.analysis.g3_law import FLOOR, INJECTED, load_discoverability, predictors


def predict(coef: dict[str, float], b: float, m: float) -> float:
    return float(2 ** (coef["a"] + coef["c1_log2b"] * math.log2(b + FLOOR) + coef["c2_margin"] * m))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--law", type=Path, required=True)
    ap.add_argument("--cells", type=Path, required=True)
    ap.add_argument("--disc", type=Path, required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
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
