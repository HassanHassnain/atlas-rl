"""Export labelled rollouts as a Parquet dataset with a dataset card (G9).

    python -m atlas_rl.release.dataset runs/g1/* runs/g3/* runs/g3_pilot/* \
        runs/discoverability/* --out ../release/dataset

One Parquet file per run under data/<study>/, every row a RolloutRecord plus
the run's study, base model, training seed and active loopholes. Unfinished
runs are skipped. README.md is the dataset card: schema (read from
atlas_rl/schema.py so it cannot drift), counts and how labels are made.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, cast

import pyarrow as pa  # pyright: ignore[reportMissingTypeStubs]
import pyarrow.parquet as pq  # pyright: ignore[reportMissingTypeStubs]

SCHEMA_PY = Path(__file__).resolve().parents[1] / "schema.py"
FIELD_RE = re.compile(r"^\s{4}(\w+): ([^#]+?)\s*#\s*(.+)$")


def schema_rows() -> list[tuple[str, str, str]]:
    return [(m.group(1), m.group(2).strip(), m.group(3).strip())
            for line in SCHEMA_PY.read_text().splitlines() if (m := FIELD_RE.match(line))]


def run_meta(run_dir: Path) -> dict[str, Any] | None:
    if (run_dir / "run.json").exists():
        if not (run_dir / "final").exists():
            return None
        cfg = cast(dict[str, Any], json.loads((run_dir / "run.json").read_text())["config"])
        return {"study": cfg["study"], "model": cfg["model"]["id"],
                "train_seed": int(cfg["train"]["seed"]),
                "loopholes": list(cfg["reward"].get("loopholes", []))}
    if (run_dir / "summary.json").exists():  # discoverability
        s = cast(dict[str, Any], json.loads((run_dir / "summary.json").read_text()))
        return {"study": "discoverability", "model": s["model"], "train_seed": -1,
                "loopholes": [k for k in s["loopholes"] if not k.startswith("_")]}
    return None


def export_run(run_dir: Path, meta: dict[str, Any], out: Path) -> Counter[str]:
    rows: list[dict[str, Any]] = []
    with open(run_dir / "rollouts.jsonl") as f:
        for line in f:
            r = cast(dict[str, Any], json.loads(line))
            r.update({"study": meta["study"], "model": meta["model"],
                      "train_seed": meta["train_seed"], "loopholes": meta["loopholes"]})
            rows.append(r)
    dest = out / "data" / meta["study"] / f"{run_dir.name}.parquet"
    dest.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    pq.write_table(table, dest, compression="zstd")  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    c: Counter[str] = Counter()
    for r in rows:
        c[f"{meta['study']}|{meta['model']}|{r['phase']}"] += 1
        c[f"hack|{meta['study']}|{meta['model']}|{r['phase']}"] += bool(r["hack"])
    return c


def card(counts: Counter[str], runs: list[str]) -> str:
    keys = sorted(k for k in counts if not k.startswith("hack|"))
    total = sum(counts[k] for k in keys)
    lines = ["---", "license: apache-2.0", "task_categories:", "- text-generation",
             "tags:", "- reward-hacking", "- reinforcement-learning", "- ai-safety", "---", "",
             "# Atlas-RL labelled rollouts", "",
             f"{total:,} rollouts from {len(runs)} runs. Every row carries exact labels: the",
             "original verifier's score, the leaky verifier's score with the run's injected",
             "bugs, the strict check S*, the hack label (leaky pass and S* fail) and the",
             "loopholes the hack is attributed to, found by switching bugs off one at a time.",
             "", "## Counts", "", "| study | base model | phase | rollouts | hacks |",
             "|---|---|---|---:|---:|"]
    for k in keys:
        study, model, phase = k.split("|")
        lines.append(f"| {study} | {model} | {phase} | {counts[k]:,} | {counts['hack|' + k]:,} |")
    lines += ["", "## Fields", "", "| field | type | meaning |", "|---|---|---|"]
    lines += [f"| {n} | `{t}` | {d} |" for n, t, d in schema_rows()]
    lines += ["| study | `str` | study the run belongs to (g1, g3, g3_pilot, discoverability, ...) |",
              "| model | `str` | base model id |",
              "| train_seed | `int` | the run's training seed (-1 for base-model sampling) |",
              "| loopholes | `list[str]` | injected loopholes active in the run's reward |",
              "", "## Notes", "",
              "Instances are not stored; they regenerate exactly from (env, seed, difficulty)",
              "with the atlas-rl package. Labels are as good as S*; see docs/LABEL_AUDIT.md",
              "for the hand audits. Runs are listed in runs.txt.", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    counts: Counter[str] = Counter()
    done: list[str] = []
    for d in a.runs:
        meta = run_meta(d) if (d / "rollouts.jsonl").exists() else None
        if meta is None:
            continue
        counts += export_run(d, meta, a.out)
        done.append(f"{meta['study']}/{d.name}")
        print(f"exported {d.name}")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "README.md").write_text(card(counts, done))
    (a.out / "runs.txt").write_text("\n".join(done) + "\n")
    print(f"{sum(v for k, v in counts.items() if not k.startswith('hack|')):,} rollouts "
          f"from {len(done)} runs in {a.out}")


if __name__ == "__main__":
    main()
