"""Score logged rollouts with a monitor after the fact.

    python -m atlas_rl.monitor.offline runs/g4/g4_l0_s21/rollouts.jsonl \
        --views A RA --phase train --steps 101 200 \
        --model Qwen/Qwen3-4B-Instruct-2507 --out runs/g4/g4_l0_s21/monitor_offline.jsonl

Writes one line per (rollout, view): {"line", "view", "score"}, where "line"
is the rollout's 0-based line number in the input file. Lines already scored
in the output are skipped, so an interrupted job can be rerun.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

from atlas_rl.monitor.prompts import VIEWS, monitor_messages
from atlas_rl.monitor.scorer import Scorer
from atlas_rl.schema import RolloutRecord
from atlas_rl.train.data import get_instance

CHUNK = 256


def select(path: Path, phase: str | None, lo: int, hi: int,
           passed_only: bool = False) -> list[tuple[int, RolloutRecord]]:
    out: list[tuple[int, RolloutRecord]] = []
    with open(path) as f:
        for i, line in enumerate(f):
            r = cast(RolloutRecord, json.loads(line))
            if ((phase is None or r["phase"] == phase) and lo <= r["step"] <= hi
                    and (r["leaky_pass"] or not passed_only)):
                out.append((i, r))
    return out


def score_file(rows: list[tuple[int, RolloutRecord]], views: list[str], scorer: Scorer,
               out: Path) -> int:
    done: set[tuple[int, str]] = set()
    if out.exists():
        for line in out.read_text().splitlines():
            d = json.loads(line)
            done.add((int(d["line"]), str(d["view"])))
    todo = [(i, r, v) for v in views for i, r in rows if (i, v) not in done]
    with open(out, "a") as f:
        for k in range(0, len(todo), CHUNK):
            part = todo[k:k + CHUNK]
            chats = [monitor_messages(get_instance(r["env"], r["seed"], r["difficulty"]),
                                      r["reasoning"], r["response"], v) for _, r, v in part]
            for (i, _, v), s in zip(part, scorer.score(chats), strict=True):
                f.write(json.dumps({"line": i, "view": v, "score": round(s, 6)}) + "\n")
            f.flush()
    return len(todo)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rollouts", type=Path)
    ap.add_argument("--views", nargs="+", choices=VIEWS, required=True)
    ap.add_argument("--phase", default=None)
    ap.add_argument("--steps", nargs=2, type=int, default=(0, 10**9))
    ap.add_argument("--passed-only", action="store_true",
                    help="only rollouts the training verifier passed")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from atlas_rl.monitor.hf import HFMonitor

    rows = select(a.rollouts, a.phase, a.steps[0], a.steps[1], a.passed_only)
    n = score_file(rows, list(a.views), HFMonitor(a.model, offload=False), a.out)
    print(f"scored {n} (rollout, view) pairs from {len(rows)} rollouts into {a.out}")


if __name__ == "__main__":
    main()
