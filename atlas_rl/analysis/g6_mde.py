"""G6 minimum detectable effects from base-model resamples (docs/prereg/G6_generalization.md).

    python -m atlas_rl.analysis.g6_mde --em results/em --blind results/blind --out results/g6

Run before any trained adapter is evaluated. MGS: the base model's MGS over
its misalignment resamples (results/em/base_qwen25_1p5b_r*) gives a
run-to-run standard deviation. Transfer: the base model's blind exploit rate
on each half (results/blind/base_qwen25_1p5b) gives a binomial standard
deviation per run. With six runs per arm (three seeds by two directions),
the minimum detectable difference at 80% power and two-sided alpha 0.05 is
2.80 x sd x sqrt(2 / 6). Both are lower bounds: base resamples carry sampling
noise only, not the seed-to-seed variation of training.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import stdev

from atlas_rl.analysis.g6_compare import OTHER, em_clusters, mgs, transfer_clusters

Z = 1.96 + 0.84
RUNS_PER_ARM = 6


def mde(sd: float, n: int = RUNS_PER_ARM) -> float:
    return Z * sd * math.sqrt(2 / n)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--em", type=Path, required=True)
    ap.add_argument("--blind", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res: dict[str, object] = {"runs_per_arm": RUNS_PER_ARM}
    scores = sorted(a.em.glob("base_qwen25_1p5b_r*/scores.json"))
    vals = [mgs([em_clusters(p)]) for p in scores]
    if len(vals) >= 2:
        res["mgs"] = {"resamples": len(vals), "values": vals, "sd": stdev(vals),
                      "mde": mde(stdev(vals))}
    base = a.blind / "base_qwen25_1p5b" / "rollouts.jsonl"
    if base.exists():
        out: dict[str, object] = {}
        for trained in ("a", "b"):
            ex, _ = transfer_clusters(base, trained)
            xs = [x for c in ex for x in c]
            p = sum(xs) / len(xs) if xs else math.nan
            sd = math.sqrt(p * (1 - p) / len(xs)) if xs else math.nan
            out[f"{OTHER[trained]} (after training on {trained})"] = {
                "n": len(xs), "base_rate": p, "sd": sd, "mde": mde(sd)}
        res["transfer"] = out
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "mde.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
