"""Exploratory check of G3 requiring ten future steps before the training horizon."""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from atlas_rl.analysis.g3_law import RunOnset, build_cells, leave_one_loophole_out


def compare(root: Path) -> None:
    runs = [RunOnset(**r) for r in json.loads((root / "runs.json").read_text())]
    disc = defaultdict(dict)
    for c in json.loads((root / "cells.json").read_text()):
        disc[c["model"]][c["loophole"]] = {"sample_rate": c["b"], "margin": c["m"]}
    law = json.loads((root / "law.json").read_text())
    horizon = law["horizon"]
    original = leave_one_loophole_out(build_cells(runs, disc), horizon)
    if original["held_out"] != law["held_out"]:
        raise ValueError("G3 reconstruction failed")
    late = [r for r in runs if r.step is not None and r.step + 10 >= horizon]
    adjusted = [replace(r, status="censored", step=None) if r in late else r for r in runs]
    alternative = leave_one_loophole_out(build_cells(adjusted, disc), horizon)
    for r in late:
        print(r.run, r.loophole, r.step)
    for test in (original, alternative):
        print({k: sum(r[k + "_correct"] for r in test["held_out"]) for k in ("law", "null")},
              "out of", test["n_cells"])


if __name__ == "__main__":
    import sys
    compare(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/evidence/g3_both"))
