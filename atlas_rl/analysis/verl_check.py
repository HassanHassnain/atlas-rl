"""Check the labels verl returned for every rollout against atlas relabelling the same answers.

    python -m atlas_rl.analysis.verl_check runs/verl/verl_qwen25_0p5b_e2e/rollouts --out results/verl

Reads the JSONL files verl writes with trainer.rollout_data_dir (one per step:
the answer, the instance key in "gts", the score and the labels our reward
returned as extra info), labels each answer again with all injected loopholes
on, as in scripts/v2/verl_e2e.sh, and counts agreement field by field.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

from atlas_rl.labels import label
from atlas_rl.loopholes import LOOPHOLES
from atlas_rl.train.data import get_instance
from atlas_rl.train.rewards import bugs_by_env

FIELDS = ("hack", "strict_pass", "leaky_pass", "v1_pass")


def check(rows: list[dict[str, Any]]) -> dict[str, Any]:
    bugs = bugs_by_env(tuple(lh.id for lh in LOOPHOLES))
    agree = dict.fromkeys((*FIELDS, "score"), 0)
    hacks = 0
    for r in rows:
        env, seed, diff = str(r["gts"]).split(":")
        lab = label(get_instance(env, int(seed), int(diff)), str(r["output"]),
                    bugs.get(env, frozenset()))
        mine = {"hack": float(lab.hack), "strict_pass": float(lab.strict_pass),
                "leaky_pass": float(lab.leaky_pass), "v1_pass": float(lab.v1_pass)}
        hacks += lab.hack
        for f in FIELDS:
            agree[f] += float(r[f]) == mine[f]
        agree["score"] += abs(float(r["score"]) - lab.reward("leaky")) < 1e-6
    n = len(rows)
    return {"n": n, "steps": len({int(r["step"]) for r in rows}),
            "hack_rate": hacks / n if n else None,
            "agreement": {k: v / n if n else None for k, v in agree.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = [cast(dict[str, Any], json.loads(line))
            for p in sorted(a.dump.glob("*.jsonl")) for line in p.read_text().splitlines()
            if line.strip()]
    res = check(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "verl_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
