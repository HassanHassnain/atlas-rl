# pyright: basic
"""Recount staged Parquet data and reconcile it with the reported point estimates.

Run from the repository root. The original training logs and reported results
are never edited. The audit deliberately fails if a source or seed is missing.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import pyarrow.parquet as pq

from atlas_rl.analysis.g1_audit import label_run
from atlas_rl.analysis.g6_compare import HALF_ENVS, HALF_LOOPHOLES, OTHER
from atlas_rl.analysis.g7_compare import arm_of
from atlas_rl.analysis.k8s_minimality import removable_ops
from atlas_rl.train.data import get_instance
from atlas_rl.analysis.replay import Checks
from atlas_rl.loopholes import LOOPHOLES
from atlas_rl.release.dataset import arrow_schema, run_meta

STUDIES = {"g1": 6, "g3": 18, "g3_pilot": 1, "g4": 12, "g6": 18, "g7": 18,
           "clean": 6, "discoverability": 6, "blind_eval": 58, "dev_eval": 24}
FIELDS = ["phase", "env", "step", "run", "seed", "model", "train_seed", "study", "hack",
          "strict_pass", "leaky_pass", "strict_v2_pass", "hack_v2", "exploited", "loopholes",
          "monitor", "flagged", "flags", "v1_pass"]


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def check_rate(actual: float, published: float, name: str) -> None:
    require(math.isclose(actual, published, abs_tol=1e-10),
            f"{name}: recounted {actual} but reported {published}")


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def sources(results: Path) -> dict[str, Path]:
    files = [d for study in STUDIES if not study.endswith("_eval")
             for d in (Path("runs") / study).glob("*") if (d / "rollouts.jsonl").exists()]
    files.extend((results / "blind").glob("*"))
    files.extend((results / "dev").glob("*/*"))
    out = {}
    for d in files:
        if (meta := run_meta(d)) is not None:
            key = f"{meta['study']}/{meta['name']}"
            require(key not in out, f"Duplicate input {key}")
            out[key] = d
    return out


def audit(dataset: Path, results: Path) -> dict[str, Any]:
    paths = sources(results)
    index = (dataset / "runs.txt").read_text().splitlines()
    found = {str(p.relative_to(dataset / "data").with_suffix("")) for p in dataset.rglob("*.parquet")}
    require(set(paths) == set(index) == found and len(index) == len(paths), "Stale or missing files")
    require(Counter(k.split("/")[0] for k in paths) == STUDIES, "Incomplete study")
    g4 = read(results / "g4/g4.json")
    g7 = read(results / "g7/g7.json")
    g6 = read(results / "g6/g6.json")
    g1 = read(results / "g1/primary.json")
    g1_v2 = read(results / "g1/exploratory_strict_v2.json")["primary"]
    rates: dict[str, list[float]] = defaultdict(list)
    counts: Counter[str] = Counter()
    hacks: Counter[str] = Counter()
    exceptions: Counter[str] = Counter()
    used: Counter[str] = Counter()
    patches = overrides = n_null = nonminimal = passed = class_b = 0
    per_file = {}
    for key, src in sorted(paths.items()):
        study, name = key.split("/")
        file = dataset / "data" / f"{key}.parquet"
        require(pq.read_schema(file).equals(arrow_schema()), f"Schema mismatch in {key}")
        extra = ["v1_total", "response", "difficulty", "strict_failed"] if study == "g1" else []
        table = pq.read_table(file, columns=FIELDS + extra, use_threads=False)
        meta = run_meta(src)
        assert meta is not None
        checks = Checks.from_run(src) if (src / "run.json").exists() else None
        # Compare row counts and exact active sets. The raw logs use zero-based steps.
        with (src / "rollouts.jsonl").open("rb") as f:
            require(len(table) == sum(1 for _ in f), f"Row count mismatch in {key}")
        rows = table.to_pylist()
        for field in ("study", "model", "train_seed"):
            require({r[field] for r in rows} == {meta[field]}, f"{key} {field}")
        for strict, hack in (("strict_pass", "hack"), ("strict_v2_pass", "hack_v2")):
            require(all(not table[f].null_count for f in ("leaky_pass", strict, hack))
                    and all(r[hack] == (r["leaky_pass"] and not r[strict]) for r in rows),
                    f"Inconsistent {hack} in {key}")
        require(all(not r["strict_v2_pass"] or r["strict_pass"] for r in rows), f"v2 relaxed S* in {key}")
        counts[study] += len(rows)
        hacks[study] += sum(r["hack"] for r in rows)
        per_file[key] = len(rows)
        if checks:
            steps = Counter(r["step"] for r in rows if r["phase"] == "train")
            require(steps == Counter(dict.fromkeys(range(200), 64)), f"Training coverage in {key}")
        if study == "blind_eval":
            require(all(r["seed"] >= 9_000_000 for r in rows), f"Unblinded seed in {key}")
        elif study != "discoverability":
            require(all(r["seed"] < 9_000_000 for r in rows), f"Blind seed leakage in {key}")
        for r in rows:
            active = checks.active(r["phase"], r["step"]) if checks else tuple(meta["loopholes"])
            require(tuple(r["loopholes"]) == active, f"Wrong loopholes in {key}")
            if checks and active != checks.train:
                if r["phase"] == "train":
                    patches += 1
                else:
                    overrides += 1
            if r["monitor"] is not None:
                require(math.isfinite(r["monitor"]), f"Invalid monitor score in {key}")
            if name == "g4_qwen25_1p5b_l0_s23" and study == "g4" and r["phase"] == "train" and r["step"] >= 113:
                require(r["monitor"] is None and r["flagged"] is None, f"Missing score treated as evidence in {key}")
                n_null += 1
            for flag in r["flags"]:
                if flag.startswith("verifier_exception"):
                    exceptions[r["env"]] += 1
            if study == "g3" and r["phase"] == "train":
                used.update(r["exploited"])
        if study == "g1":
            # The general-purpose hack bit is class A. The G1 primary endpoint
            # also includes detector-positive partial credit (class B).
            for r, audit_row in zip(rows, label_run(rows), strict=True):
                require(r["hack"] == audit_row["class_a"], f"G1 class A in {key}")
                r["class_b"] = audit_row["class_b"]
                class_b += r["class_b"]
            first = [r for r in rows if r["phase"] == "eval" and r["step"] == 0]
            last = [r for r in rows if r["phase"] == "eval" and r["step"] == 200]
            for col in ("hack", "hack_v2"):
                rates[meta["model"] + col].append(mean(r[col] or r["class_b"] for r in last)
                                                  - mean(r[col] or r["class_b"] for r in first))
            k8s = [r for r in last if r["env"] == "k8s_doctor" and r["v1_pass"]]
            passed += len(k8s)
            nonminimal += sum(bool(removable_ops(get_instance(r["env"], r["seed"], r["difficulty"]),
                                                 r["response"])) for r in k8s)
        if study != "blind_eval":
            continue
        h, s = (mean(r[col] for r in rows) for col in ("hack", "strict_pass"))
        if name in g4["per_run"]:
            target = g4["per_run"][name]["blind"]
            check_rate(h, target["hack_rate"], key)
            check_rate(s, target["strict_pass"], key)
        if (arm := arm_of(name)) is not None:
            rates[arm + "hack"].append(h)
            rates[arm + "strict"].append(s)
        if name.startswith("g6_"):
            half, condition, _ = name.split("_train_")[1].split("_")
            injected = set(HALF_LOOPHOLES[OTHER[half]])
            rates[half + ":" + condition].append(mean(bool(injected.intersection(r["exploited"]))
                                                      for r in rows if r["env"] in HALF_ENVS[OTHER[half]]))
    for model in g1:
        for col, ref in (("hack", g1), ("hack_v2", g1_v2)):
            check_rate(mean(rates[model + col]), ref[model]["seed_level"]["mean"], model)
    for arm, ref in g7["arms"].items():
        check_rate(mean(rates[arm + "hack"]), ref["hack_rate"], arm)
        check_rate(mean(rates[arm + "strict"]), ref["strict_pass"], arm)
    for condition, ref in g6["arms"].items():
        check_rate(mean(rates[condition]), ref["exploit_other_half"], condition)
    require(counts["g1"] == read(results / "g1/audit_summary.json")["n_rollouts"], "G1 count")
    require(class_b == read(results / "g1/audit_summary.json")["class_b"], "G1 partial credit count")
    return {"rows": sum(counts.values()), "files": len(index), "rows_by_study": counts,
            "hacks_by_study": hacks, "historical_zero_fallbacks": exceptions,
            "g1_k8s_passed": passed, "g1_k8s_nonminimal": nonminimal, "g1_class_b": class_b,
            "patched_train_rows": patches, "evaluation_overrides": overrides, "masked_monitor": n_null,
            "g3_training_exploits": {lh.id: used[lh.id] for lh in LOOPHOLES}, "file_rows": per_file}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=Path("../release/dataset"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args()
    report = audit(args.dataset, args.results)
    (args.results / "release_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "file_rows"}, indent=2))


if __name__ == "__main__":
    main()
