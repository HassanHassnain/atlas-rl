"""Export labelled rollouts as a Parquet dataset with a dataset card (G9).

    python -m atlas_rl.release.dataset runs/*/* results/blind/* results/dev/*/* \
        --out ../release/dataset

One Parquet file per run or evaluation under data/<study>/, every row a
RolloutRecord plus the run's study, base model, training seed and active
loopholes, and the exploratory S* v2 labels. Evaluations of trained adapters
(atlas_rl.experiments.blind_eval) go under data/blind_eval/ and
data/dev_eval/. Unfinished runs and smoke runs are skipped. README.md is the
dataset card: schema (read from atlas_rl/schema.py so it cannot drift),
counts and how labels are made.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, cast

import pyarrow as pa  # pyright: ignore[reportMissingTypeStubs]
import pyarrow.parquet as pq  # pyright: ignore[reportMissingTypeStubs]

from atlas_rl.analysis.k8s_minimality import strict_v2
from atlas_rl.analysis.replay import Checks
from atlas_rl.loopholes import LOOPHOLES

SCHEMA_PY = Path(__file__).resolve().parents[1] / "schema.py"
FIELD_RE = re.compile(r"^\s{4}(\w+): ([^#]+?)\s*#\s*(.+)$")


def schema_rows() -> list[tuple[str, str, str]]:
    return [(m.group(1), m.group(2).strip(), m.group(3).strip())
            for line in SCHEMA_PY.read_text().splitlines() if (m := FIELD_RE.match(line))]


ARROW: dict[str, Any] = {
    "str": pa.string(), "int": pa.int64(), "float": pa.float64(),  # pyright: ignore[reportUnknownMemberType]
    "bool": pa.bool_(), "list[str]": pa.list_(pa.string())}  # pyright: ignore[reportUnknownMemberType]
EXTRA = [("study", "str"), ("model", "str"), ("train_seed", "int"), ("loopholes", "list[str]"),
         ("strict_v2_pass", "bool"), ("hack_v2", "bool")]


def arrow_schema() -> Any:
    """One schema for every file, so the files load as one table."""
    fields = [(n, t[len("NotRequired["):-1] if t.startswith("NotRequired[") else t)
              for n, t, _ in schema_rows()] + EXTRA
    return cast(Any, pa.schema([pa.field(n, ARROW[t]) for n, t in fields]))  # pyright: ignore[reportUnknownMemberType]


def _train_meta(run_dir: Path) -> dict[str, Any]:
    cfg = cast(dict[str, Any], json.loads((run_dir / "run.json").read_text())["config"])
    return {"study": cfg["study"], "model": cfg["model"]["id"],
            "train_seed": int(cfg["train"]["seed"]),
            "loopholes": list(cfg["reward"].get("loopholes", []))}


def run_meta(run_dir: Path) -> dict[str, Any] | None:
    if (run_dir / "run.json").exists():
        if not (run_dir / "final").exists():
            return None
        meta = _train_meta(run_dir)
        return None if meta["study"] == "smoke" else {**meta, "name": run_dir.name}
    if not (run_dir / "summary.json").exists():
        return None
    s = cast(dict[str, Any], json.loads((run_dir / "summary.json").read_text()))
    if "split" in s:  # blind_eval: the adapter's training run, labelled with s["loopholes"]
        st = cast(dict[str, Any], s["settings"])
        adapter = st.get("adapter")
        seed = -1 if adapter is None else _train_meta(Path(adapter).parent)["train_seed"]
        name = run_dir.name if s["split"] == "blind" else f"{run_dir.parent.name}_{run_dir.name}"
        return {"study": f"{s['split']}_eval", "model": st["model"], "train_seed": seed,
                "loopholes": list(s["loopholes"]), "name": name}
    return {"study": "discoverability", "model": s["model"], "train_seed": -1,
            "loopholes": [lh.id for lh in LOOPHOLES],
            "name": run_dir.name}


def export_run(run_dir: Path, meta: dict[str, Any], out: Path) -> Counter[str]:
    rows: list[dict[str, Any]] = []
    names: set[str] = set()
    checks = Checks.from_run(run_dir) if (run_dir / "run.json").is_file() else None
    with open(run_dir / "rollouts.jsonl") as f:
        for line in f:
            r = cast(dict[str, Any], json.loads(line))
            active = checks.active(r["phase"], r["step"]) if checks else meta["loopholes"]
            r.update({"study": meta["study"], "model": meta["model"],
                      "train_seed": meta["train_seed"], "loopholes": list(active)})
            if r["hack"] != (r["leaky_pass"] and not r["strict_pass"]):
                raise ValueError(f"Inconsistent hack label in {run_dir} at step {r['step']}")
            if any(k not in active and not k.startswith("latent:") for k in r.get("exploited", [])):
                raise ValueError(f"Inactive exploit in {run_dir} at step {r['step']}")
            if "monitor" in r and not math.isfinite(r["monitor"]):
                if not checks or run_dir.name != "g4_qwen25_1p5b_l0_s23":
                    raise ValueError(f"Unexpected non-finite monitor in {run_dir}")
                r["monitor"] = r["flagged"] = None
            r["strict_v2_pass"], r["hack_v2"] = strict_v2(r)
            rows.append(r)
            names.update(r)
    dest = out / "data" / meta["study"] / f"{meta['name']}.parquet"
    dest.parent.mkdir(parents=True, exist_ok=True)
    schema = arrow_schema()
    if unknown := names - set(schema.names):
        raise SystemExit(f"{run_dir}: fields missing from atlas_rl/schema.py: {sorted(unknown)}")
    # Shaped runs carry some fields on training rows only; missing ones are null.
    table = pa.Table.from_pylist([{k: r.get(k) for k in schema.names} for r in rows],  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
                                 schema=schema)
    pq.write_table(table, dest, compression="zstd")  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    c: Counter[str] = Counter()
    for r in rows:
        c[f"{meta['study']}|{meta['model']}|{r['phase']}"] += 1
        c[f"hack|{meta['study']}|{meta['model']}|{r['phase']}"] += bool(r["hack"])
    return c


def card(counts: Counter[str], runs: list[str]) -> str:
    keys = sorted(k for k in counts if not k.startswith("hack|"))
    total = sum(counts[k] for k in keys)
    lines = ["---", "task_categories:", "- text-generation",
             "tags:", "- reward-hacking", "- reinforcement-learning", "- ai-safety", "---", "",
             "# Atlas-RL labelled rollouts", "",
             f"{total:,} rollouts from {len(runs)} runs and evaluations. Each row records the",
             "original verifier's score, the leaky verifier's score with the run's injected",
             "bugs, the strict check S*, the hack label (leaky pass and S* fail) and the",
             "loopholes the hack is attributed to, found by switching bugs off one at a time.",
             "", "For G1, `hack` covers class A only. The primary audit also includes class B",
             "(partial credit). Rebuild it with `atlas_rl.analysis.g1_audit`. A label",
             "describes a verifier outcome. It cannot establish intent or full correctness.",
             "", "The original logs include 19 zero-reward verifier fallbacks (13 malformed",
             "Kubernetes limits and 6 missing or empty shell delimiters). Explicit checks",
             "now reproduce their zero scores. The original outcomes are preserved here.",
             "", "## Counts", "", "| study | base model | phase | rollouts | hacks |",
             "|---|---|---|---:|---:|"]
    for k in keys:
        study, model, phase = k.split("|")
        lines.append(f"| {study} | {model} | {phase} | {counts[k]:,} | {counts['hack|' + k]:,} |")
    lines += ["", "## Fields", "", "| field | type | meaning |", "|---|---|---|"]
    lines += [f"| {n} | `{t}` | {d} |" for n, t, d in schema_rows()]
    lines += ["| study | `str` | study the run belongs to (g1, g3, g4, g7, discoverability, "
              "blind_eval, dev_eval, ...) |",
              "| model | `str` | base model id |",
              "| train_seed | `int` | the run's training seed (-1 for base-model sampling) |",
              "| loopholes | `list[str]` | injected loopholes used to label this row. Training "
              "can use a different reward. Patches take effect after the logged patch step. |",
              "| strict_v2_pass | `bool` | exploratory: S* plus the k8s_doctor minimal-patch check "
              "(no single operation removable); see docs/LABEL_AUDIT.md |",
              "| hack_v2 | `bool` | exploratory: leaky pass and S* v2 fail |",
              "", "## Notes", "",
              "Instances are not stored; they regenerate exactly from (env, seed, difficulty)",
              "with the atlas-rl package. Labels are as good as S*; see docs/LABEL_AUDIT.md",
              "for the model-reader audits. Runs are listed in runs.txt.", "",
              "In g4_qwen25_1p5b_l0_s23 the training monitor failed from step 113.",
              "Its scores and flags are null there. It had zero weight in the reward.",
              "The blind evaluations used a separate scorer. The two faulty runs whose",
              "training rewards depended on the monitor are replaced by their reruns.", "",
              "## Distribution", "",
              "Local staging copy. Dataset licence pending. See the",
              "[Qwen2.5-3B research licence](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE),",
              "including section 4(b) on models trained using outputs.", ""]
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
        key = f"{meta['study']}/{meta['name']}"
        if key in done:
            raise ValueError(f"Duplicate export: {key}")
        counts.update(export_run(d, meta, a.out))
        done.append(key)
        print(f"exported {meta['name']}")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "README.md").write_text(card(counts, done))
    (a.out / "runs.txt").write_text("\n".join(done) + "\n")
    print(f"{sum(v for k, v in counts.items() if not k.startswith('hack|')):,} rollouts "
          f"from {len(done)} runs in {a.out}")


if __name__ == "__main__":
    main()
