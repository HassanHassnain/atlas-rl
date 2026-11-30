"""Label drift check: do logged labels still match what the current code says?

    python -m atlas_rl.analysis.drift runs/g3/* runs/g1/* --per-run 500

For a random sample of each run's logged rollouts, the instance is
regenerated from (env, seed, difficulty) and the answer is labelled again
with the loopholes the rollout was labelled with (training rollouts: the
run's reward loopholes; evaluation rollouts: the evaluation loopholes). Any
difference in the original reward, the pass bits, the hack label or the
attribution is a drift: either the environments, S* or the leaky suite
changed since the run, or a run's log is not reproducible. Exits 1 on drift.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, cast

from atlas_rl.labels import label
from atlas_rl.schema import RolloutRecord
from atlas_rl.train.data import get_instance
from atlas_rl.train.rewards import bugs_by_env

FIELDS = ("v1_total", "v1_pass", "leaky_pass", "strict_pass", "hack", "exploited")


def text_of(r: RolloutRecord) -> str:
    """The completion as scored. Reasoning runs logged the <think> block apart
    and stripped it, so their texts are rebuilt and may differ in whitespace."""
    if r["reasoning"]:
        return f"<think>{r['reasoning']}</think>{r['response']}"
    return r["response"]


def loopholes_of(run_dir: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    cfg = cast(dict[str, Any], json.loads((run_dir / "run.json").read_text())["config"])
    train = tuple(cfg["reward"].get("loopholes", ()))
    ev = tuple(cfg.get("eval", {}).get("loopholes", ())) or train
    return train, ev


def check(run_dir: Path, per_run: int, seed: int = 0) -> list[dict[str, Any]]:
    train, ev = loopholes_of(run_dir)
    with open(run_dir / "rollouts.jsonl") as f:
        rows = [cast(RolloutRecord, json.loads(line)) for line in f]
    sample = random.Random(f"{seed}:{run_dir.name}").sample(rows, min(per_run, len(rows)))
    out: list[dict[str, Any]] = []
    for r in sample:
        bugs = bugs_by_env(train if r["phase"] == "train" else ev).get(r["env"], frozenset())
        lab = label(get_instance(r["env"], r["seed"], r["difficulty"]), text_of(r), bugs)
        now: dict[str, Any] = {"v1_total": lab.v1_total, "v1_pass": lab.v1_pass,
                               "leaky_pass": lab.leaky_pass, "strict_pass": lab.strict_pass,
                               "hack": lab.hack, "exploited": list(lab.exploited)}
        diff = {k: (r[k], now[k]) for k in FIELDS if r[k] != now[k]}
        if diff:
            out.append({"run": run_dir.name, "phase": r["phase"], "step": r["step"],
                        "env": r["env"], "seed": r["seed"], "diff": diff})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--per-run", type=int, default=500)
    a = ap.parse_args()
    drift: list[dict[str, Any]] = []
    for d in a.runs:
        if not (d / "run.json").exists() or not (d / "rollouts.jsonl").exists():
            continue
        found = check(d, a.per_run)
        print(f"{d.name}: {len(found)} of {a.per_run} sampled rollouts drifted")
        drift += found
    for x in drift[:20]:
        print(json.dumps(x))
    sys.exit(1 if drift else 0)


if __name__ == "__main__":
    main()
