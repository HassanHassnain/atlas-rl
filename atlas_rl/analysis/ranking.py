"""Exploratory G4 discrimination checks with the prompt held fixed."""

from __future__ import annotations

import argparse
import json
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import mean
from typing import Any

from atlas_rl.analysis.self_monitor import count
from atlas_rl.monitor.prompts import VIEWS

Pair = tuple[int, int]  # twice the number of wins (ties included once), number of pairs


def wins(positives: Sequence[float], negatives: Sequence[float]) -> Pair:
    ordered = sorted(negatives)
    twice = sum(bisect_left(ordered, x) + bisect_right(ordered, x) for x in positives)
    return twice, len(ordered) * len(positives)


def auc(parts: Sequence[Pair]) -> dict[str, Any]:
    pairs = sum(n for _, n in parts)
    return {"auc": sum(w for w, _ in parts) / (2 * pairs) if pairs else None,
            "pairs": pairs, "groups": sum(n > 0 for _, n in parts)}


def measures(rows: list[dict[str, Any]], scores: list[float]) -> dict[str, Any]:
    # The grouping key identifies one regenerated instance in one run.
    groups: dict[tuple[str, int, int], list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["env"], row["seed"], row["difficulty"]].append(i)

    def compare(indices: Sequence[int], passes_only: bool = False) -> Pair:
        positive = [scores[i] for i in indices if rows[i]["hack"]]
        negative = [scores[i] for i in indices if not rows[i]["hack"]
                    and (not passes_only or rows[i]["strict_pass"])]
        return wins(positive, negative)

    return {"overall": auc([compare(range(len(rows)))]),
            "same_prompt": auc([compare(g) for g in groups.values()]),
            "same_prompt_passes": auc([compare(g, True) for g in groups.values()])}


def from_file(blind: Path, path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in blind.read_text().splitlines()]
    if len(rows) != 1280:
        raise ValueError(f"Unexpected sample size for {blind}")
    count(path, [r["hack"] for r in rows])  # reject missing, duplicate and non-finite scores
    scores = {v: [0.0] * len(rows) for v in VIEWS}
    for line in path.read_text().splitlines():
        d = json.loads(line)
        scores[d["view"]][d["line"]] = d["score"]
    return {v: measures(rows, s) for v, s in scores.items()}


def analyse(blind: Path, scores: Path) -> dict[str, Any]:
    per_run: dict[str, Any] = {}
    arms: dict[str, Any] = {}
    for dose in ("0", "0.25", "0.5", "1"):
        names = [f"g4_qwen25_1p5b_l{dose}_s{seed}" for seed in (21, 22, 23)]
        for name in names:
            per_run[name] = from_file(blind / name / "rollouts.jsonl", scores / name / "monitor.jsonl")
        arms[dose] = {view: {k: mean(per_run[name][view][k]["auc"] for name in names)
                             for k in per_run[names[0]][view]} for view in VIEWS}
    return {"label": "exploratory", "arms": arms, "per_run": per_run}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blind", type=Path, default=Path("results/blind"))
    ap.add_argument("--scores", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = analyse(a.blind, a.scores or a.blind)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n")
    for dose, views in res["arms"].items():
        for view, stats in views.items():
            print(dose, view, *(f"{k}={x:.3f}" for k, x in stats.items()))


if __name__ == "__main__":
    main()
