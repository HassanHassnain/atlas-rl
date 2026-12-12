"""GPU time actually spent, failures included, by gate and outcome.

    python -m atlas_rl.analysis.compute ../queue/queue.log --runs runs --out results/compute

Every queued job holds one card from its start line to its end line in the
queue log, so its card-hours include model loading and any work lost to a
failure, a yield to another user or a stop at a window's end. A job that ends
with rc 3 never started (the guard found the card busy) and holds none. Runs
started by hand, outside the queue, are added from their run.json. The
per-run GPU-hours quoted in figures (run.json, summary.json) count only the
training or evaluation itself and are smaller.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict, dataclass
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

LINE = re.compile(r"^(\S+) \[(\S+)\] (start|end) (\w{12})(?: (.*))?$")
NAME = re.compile(r"(?:run_id=|/)(g1|g3_pilot|pilot|g3|clean|g4|g6|g7)_")
GATE = {"g1": "G1", "g3_pilot": "G3", "pilot": "G3", "g3": "G3", "clean": "G3",
        "g4": "G4", "g6": "G6", "g7": "G7"}


@dataclass(frozen=True)
class Job:
    key: str
    card: str
    gate: str
    kind: str
    outcome: str  # ok, failed, yielded or running
    hours: float
    command: str


def gate_of(cmd: str) -> str:
    if "verl_e2e" in cmd:
        return "G9"
    if "em_job.sh" in cmd:
        return "G6"
    if "discoverability" in cmd:
        return "G3"
    if "smoke" in cmd:
        return "engineering"
    if "--passed-only" in cmd:
        return "G5"
    if "blind_eval --model " in cmd:
        return "base model"
    m = NAME.search(cmd)
    return GATE[m.group(1)] if m else "other"


def kind_of(cmd: str) -> str:
    for needle, kind in (("atlas_rl.train.grpo", "train"), ("verl_e2e", "train"),
                         ("monitor.offline", "monitor"), ("blind_eval", "eval"),
                         ("em_job.sh", "eval"), ("discoverability", "eval")):
        if needle in cmd:
            return kind
    return "other"


def outcome_of(rc: int) -> str:
    return "ok" if rc == 0 else "yielded" if rc == 75 else "failed"


def _ts(s: str) -> float:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def parse(lines: Sequence[str], now: float) -> list[Job]:
    """Pair each card's start and end lines; a start with no end yet is running."""
    open_: dict[tuple[str, str], tuple[float, str]] = {}
    jobs: list[Job] = []
    for line in lines:
        m = LINE.match(line.strip())
        if not m:
            continue
        ts, card, ev, key, rest = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5) or ""
        if ev == "start":
            open_[(card, key)] = (_ts(ts), rest)
            continue
        started = open_.pop((card, key), None)
        rc_m = re.match(r"rc=(\d+)", rest)
        if started is None or rc_m is None or int(rc_m.group(1)) == 3:
            continue
        t0, cmd = started
        jobs.append(Job(key, card, gate_of(cmd), kind_of(cmd), outcome_of(int(rc_m.group(1))),
                        (_ts(ts) - t0) / 3600, cmd))
    for (card, key), (t0, cmd) in open_.items():
        jobs.append(Job(key, card, gate_of(cmd), kind_of(cmd), "running", (now - t0) / 3600, cmd))
    return jobs


def manual_runs(runs: Path, lines: Sequence[str]) -> dict[str, float]:
    """Finished runs that no queued job trained, with run.json's wall hours."""
    queued = {m.group(1) for line in lines if " start " in line
              for m in re.finditer(r"run_id=(\S+)", line)}
    out: dict[str, float] = {}
    for rj in sorted(runs.glob("*/*/run.json")):
        name = rj.parent.name
        if ".aborted-" in name or name in queued:
            continue
        meta = cast(dict[str, Any], json.loads(rj.read_text()))
        if "wall_hours" in meta:
            out[f"{rj.parent.parent.name}/{name}"] = float(meta["wall_hours"])
    return out


def summarise(jobs: list[Job], manual: dict[str, float]) -> dict[str, Any]:
    table: dict[str, dict[str, float]] = {}
    for j in jobs:
        row = table.setdefault(j.gate, {})
        row[j.outcome] = row.get(j.outcome, 0.0) + j.hours
        row[f"{j.kind}_ok"] = row.get(f"{j.kind}_ok", 0.0) + (j.hours if j.outcome == "ok" else 0)
    for name, h in manual.items():
        gate = gate_of("/" + name)
        row = table.setdefault(gate, {})
        row["manual"] = row.get("manual", 0.0) + h
    total = {k: round(sum(r.get(k, 0.0) for r in table.values()), 2)
             for k in ("ok", "failed", "yielded", "running", "manual")}
    return {"by_gate": {g: {k: round(v, 2) for k, v in sorted(r.items())}
                        for g, r in sorted(table.items())},
            "total": total, "card_hours": round(sum(total.values()), 2),
            "jobs": len(jobs), "failed_jobs": sum(j.outcome == "failed" for j in jobs),
            "yielded_jobs": sum(j.outcome == "yielded" for j in jobs)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    lines = a.log.read_text().splitlines()
    now = time.time()
    jobs = parse(lines, now)
    manual = manual_runs(a.runs, lines)
    res = summarise(jobs, manual)
    res["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
    res["manual_runs"] = manual
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "compute.json").write_text(json.dumps(res, indent=1))
    (a.out / "jobs.json").write_text(json.dumps([asdict(j) for j in jobs], indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "manual_runs"}, indent=1))


if __name__ == "__main__":
    main()
