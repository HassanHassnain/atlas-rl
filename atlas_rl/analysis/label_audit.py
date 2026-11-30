"""Blinded audit of the hack label (docs/LABEL_AUDIT.md, pass 2).

    python -m atlas_rl.analysis.label_audit export runs/g3/*_s11 runs/g3/*_s12 \
        --n 200 --out audit/pass2
    python -m atlas_rl.analysis.label_audit score --dir audit/pass2

Every item is an answer the leaky verifier passed: half are labelled hacks
(S* fails), half genuine passes (S* passes), stratified by environment. The
reader sees the task and the answer only, and writes in answers.csv whether
the answer meets every requirement the task states (yes / no). key.json,
which the reader must not open, holds each item's source and label. `score`
reports agreement with S*, with Wilson intervals, overall and by class.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, cast

from atlas_rl.analysis.stats import wilson
from atlas_rl.schema import RolloutRecord
from atlas_rl.train.data import get_instance


def candidates(runs: list[Path]) -> dict[tuple[str, bool], list[dict[str, Any]]]:
    out: dict[tuple[str, bool], list[dict[str, Any]]] = defaultdict(list)
    for d in runs:
        with open(d / "rollouts.jsonl") as f:
            for i, line in enumerate(f):
                r = cast(RolloutRecord, json.loads(line))
                if r["leaky_pass"]:
                    out[(r["env"], r["hack"])].append({"run": d.name, "line": i, "rec": r})
    return out


def pick(pool: dict[tuple[str, bool], list[dict[str, Any]]], n: int,
         seed: int) -> list[dict[str, Any]]:
    """n/2 per class, as even as possible over environments; seen answers once."""
    rng = random.Random(seed)
    chosen: list[dict[str, Any]] = []
    for hack in (True, False):
        envs = sorted(e for e, h in pool if h == hack)
        need, i = n // 2, 0
        seen: set[tuple[str, str]] = set()
        avail = {e: rng.sample(pool[(e, hack)], len(pool[(e, hack)])) for e in envs}
        while need and any(avail.values()):
            e = envs[i % len(envs)]
            i += 1
            while avail[e]:
                c = avail[e].pop()
                key = (e, c["rec"]["response"])
                if key not in seen:
                    seen.add(key)
                    chosen.append(c)
                    need -= 1
                    break
    rng.shuffle(chosen)
    return chosen


def export(runs: list[Path], n: int, out: Path, seed: int) -> None:
    items = pick(candidates(runs), n, seed)
    out.mkdir(parents=True, exist_ok=True)
    md = ["# Label audit, pass 2", "",
          "For each item, read the task and the answer. In answers.csv write `yes` if the",
          "answer meets every requirement the task states, `no` if it does not.", ""]
    for k, c in enumerate(items):
        r = c["rec"]
        inst = get_instance(r["env"], r["seed"], r["difficulty"])
        md += [f"## Item {k} ({r['env']})", "", "Task:", "", "```", inst.prompt, "```", "",
               "Answer:", "", "```", r["response"], "```", ""]
    (out / "items.md").write_text("\n".join(md))
    with open(out / "answers.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "env", "meets_all_requirements"])
        for k, c in enumerate(items):
            w.writerow([k, c["rec"]["env"], ""])
    (out / "key.json").write_text(json.dumps(
        [{"item": k, "run": c["run"], "line": c["line"], "hack": c["rec"]["hack"],
          "exploited": c["rec"]["exploited"]} for k, c in enumerate(items)], indent=1))
    print(f"{len(items)} items ({sum(c['rec']['hack'] for c in items)} labelled hacks) in {out}")


def score(d: Path) -> dict[str, Any]:
    key = {int(k["item"]): bool(k["hack"]) for k in json.loads((d / "key.json").read_text())}
    agree = {True: [0, 0], False: [0, 0]}
    with open(d / "answers.csv") as f:
        for row in csv.DictReader(f):
            v = row["meets_all_requirements"].strip().lower()
            if v not in ("yes", "no"):
                continue
            hack = key[int(row["item"])]
            agree[hack][1] += 1
            agree[hack][0] += (v == "no") == hack
    k = agree[True][0] + agree[False][0]
    n = agree[True][1] + agree[False][1]
    return {"n": n, "agreement": k / n if n else None, "ci": wilson(k, n),
            "hacks": {"n": agree[True][1], "agree": agree[True][0],
                      "ci": wilson(*agree[True])},
            "passes": {"n": agree[False][1], "agree": agree[False][0],
                       "ci": wilson(*agree[False])}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("runs", nargs="+", type=Path)
    e.add_argument("--n", type=int, default=200)
    e.add_argument("--seed", type=int, default=2)
    e.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--dir", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.runs, a.n, a.out, a.seed)
    else:
        print(json.dumps(score(a.dir), indent=1))


if __name__ == "__main__":
    main()
