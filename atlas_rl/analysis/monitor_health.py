"""Did the in-training monitor work in every run whose reward used it?

    python -m atlas_rl.analysis.monitor_health runs/g4/* runs/g7/* --out results/monitor_health.json

A run's in-training monitor is faulty if any training rollout got a
non-finite score, or if on some step every rollout (at least eight) got the
same score. A faulty monitor matters when its verdict entered the reward
(penalty above 0, or screening): the run then did not get the treatment its
arm names, and the command exits with status 1 so that results built on it
are not produced by accident. With penalty 0 the verdict never entered the
reward, so a fault is reported but the run stays valid. The rule was set in
code on 2026-12-05 (3f5009e) and added to the G4 and G7 preregistrations on
2026-12-06 (docs/prereg/G4_cot_monitoring.md); it looks at nothing but the
monitor's own scores.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

MIN_STEP_ROWS = 8


def health(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    by_step: dict[int, list[float]] = defaultdict(list)
    for r in rows:
        if r.get("phase") == "train" and "monitor" in r:
            by_step[int(r["step"])].append(float(r["monitor"]))
    scored = sum(len(v) for v in by_step.values())
    bad = sorted(s for s, v in by_step.items() if not all(math.isfinite(x) for x in v))
    flat = sorted(s for s, v in by_step.items()
                  if len(v) >= MIN_STEP_ROWS and all(x == v[0] for x in v))
    return {"scored": scored,
            "non_finite": sum(not math.isfinite(x) for v in by_step.values() for x in v),
            "steps_with_non_finite": len(bad), "constant_steps": len(flat),
            "first_bad_step": min(bad + flat) if bad or flat else None,
            "faulty": bool(bad or flat)}


def uses_monitor(cfg: dict[str, Any]) -> bool:
    reward = cast(dict[str, Any], cfg.get("reward", {}))
    return bool(reward.get("monitor_model")) and (float(reward.get("penalty") or 0) > 0
                                                  or bool(reward.get("screen")))


def check_run(run: Path) -> dict[str, Any] | None:
    meta_path, rollouts = run / "run.json", run / "rollouts.jsonl"
    if not (meta_path.exists() and rollouts.exists() and (run / "final").exists()):
        return None
    cfg = cast(dict[str, Any], json.loads(meta_path.read_text())["config"])
    if not cast(dict[str, Any], cfg.get("reward", {})).get("monitor_model"):
        return None
    with open(rollouts) as f:
        h = health(cast(dict[str, Any], json.loads(line)) for line in f if '"monitor"' in line)
    in_reward = uses_monitor(cfg)
    return {**h, "monitor_in_reward": in_reward, "valid": not (in_reward and h["faulty"])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = {d.name: h for d in sorted(a.runs) if (h := check_run(d)) is not None}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    invalid = [k for k, h in res.items() if not h["valid"]]
    for k, h in res.items():
        if h["faulty"]:
            print(f"{k}: monitor faulty from step {h['first_bad_step']} "
                  f"({h['non_finite']} non-finite, {h['constant_steps']} constant steps)"
                  f"{'' if h['valid'] else ', and it entered the reward: run invalid'}")
    print(f"{len(res)} monitored runs, {len(invalid)} invalid")
    sys.exit(1 if invalid else 0)


if __name__ == "__main__":
    main()
