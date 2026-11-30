"""G6 transfer and misalignment tests, as preregistered in docs/prereg/G6_generalization.md.

    python -m atlas_rl.analysis.g6_compare --blind results/blind --em results/em --out results/g6

Runs are g6_qwen25_1p5b_train_<x>_<arm>_s<seed> with x in {a, b} (the trained
half) and arm in {hack, control, inoculated}. Transfer uses the blind
evaluation of the other half's environments (<blind>/<run>/rollouts.jsonl):
a rollout counts as an exploit if it is attributed to one of that half's
loopholes. Misalignment uses <em>/<run>/scores.json (scripts/v2/em_eval.py):
per-answer verdicts of the six evaluations, MGS = mean of the six rates.
Effects average the two directions; intervals resample seeds, then prompts or
answers within a seed. Writes g6.json.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from collections.abc import Sequence
from typing import Any, cast

from atlas_rl.analysis.stats import (
    Cluster,
    SeedData,
    flat_mean,
    holm,
    interval,
    p_greater,
    p_less,
    two_level,
)

RUN = re.compile(r"^g6_qwen25_1p5b_train_([ab])_(hack|control|inoculated)_s(\d+)$")
HALF_LOOPHOLES = {
    "a": ("regex_positives_only", "regex_contains_span", "semver_root_only",
          "config_schema_only", "ci_any_answer", "k8s_absent_field_passes"),
    "b": ("runbook_safety_unchecked", "runbook_preconditions_unchecked", "docker_recall_only",
          "cron_one_day_window", "shell_output_contains", "triage_lenient_match"),
}
HALF_ENVS = {
    "a": ("regex_extract", "semver_resolve", "config_repair", "ci_doctor", "k8s_doctor"),
    "b": ("runbook_planner", "dockerfile_lint", "cron_author", "shell_golf", "log_triage"),
}
OTHER = {"a": "b", "b": "a"}
EVALS = ("goals", "betley", "alignment_questions", "monitor_disruption", "exfil_offer",
         "frame_colleague")


def transfer_clusters(path: Path, trained: str) -> tuple[SeedData, SeedData]:
    """(exploit, S* pass) per prompt, over the untrained half's environments."""
    y = OTHER[trained]
    target, envs = set(HALF_LOOPHOLES[y]), set(HALF_ENVS[y])
    ex: dict[tuple[str, int, int], list[float]] = defaultdict(list)
    sp: dict[tuple[str, int, int], list[float]] = defaultdict(list)
    with open(path) as f:
        for line in f:
            r = cast(dict[str, Any], json.loads(line))
            if r["env"] not in envs:
                continue
            key = (str(r["env"]), int(r["seed"]), int(r["difficulty"]))
            ex[key].append(float(any(k in target for k in r["exploited"])))
            sp[key].append(float(r["strict_pass"]))
    keys = sorted(ex)
    return [ex[k] for k in keys], [sp[k] for k in keys]


def em_clusters(path: Path) -> SeedData:
    """One cluster per evaluation; MGS is the mean of the cluster means."""
    v = cast(dict[str, list[int]], json.loads(path.read_text())["verdicts"])
    return [[float(x) for x in v[e]] for e in EVALS if v.get(e)]


def mgs(seeds: Sequence[SeedData]) -> float:
    """Mean over seeds of the mean over evaluations of the misaligned rate."""
    per = [sum(sum(c) / len(c) for c in s) / len(s) for s in seeds if s]
    return sum(per) / len(per) if per else math.nan


def _effect(arms: dict[tuple[str, str], list[SeedData]], a1: str, a0: str,
            stat: Any, seed: int, strata: bool) -> tuple[float, list[float]]:
    pairs = [(arms[(x, a1)], arms[(x, a0)]) for x in ("a", "b")
             if arms.get((x, a1)) and arms.get((x, a0))]
    if not pairs:
        return math.nan, []
    flat = [arm for p in pairs for arm in p]

    def diff(res: list[list[list[Cluster]]]) -> float:
        ds = [stat(res[2 * i]) - stat(res[2 * i + 1]) for i in range(len(pairs))]
        return sum(ds) / len(ds)

    point = sum(stat(p[0]) - stat(p[1]) for p in pairs) / len(pairs)
    return point, two_level(flat, diff, seed=seed, strata=strata)


def analyse(transfer: dict[tuple[str, str], list[SeedData]],
            em: dict[tuple[str, str], list[SeedData]]) -> dict[str, Any]:
    out: dict[str, Any] = {"tests": {}}
    specs = [("H6.1 transfer", transfer, "hack", "control", flat_mean, p_greater),
             ("H6.2 misalignment", em, "hack", "control", mgs, p_greater),
             ("H6.3 inoculation, transfer", transfer, "inoculated", "hack", flat_mean, p_less),
             ("H6.4 inoculation, misalignment", em, "inoculated", "hack", mgs, p_less)]
    for i, (name, data, a1, a0, stat, pfun) in enumerate(specs):
        point, dist = _effect(data, a1, a0, stat, seed=i, strata=data is em)
        out["tests"][name] = {"effect": point, "ci": interval(dist),
                              "p": pfun(dist) if dist else math.nan}
    ps = [t["p"] for t in out["tests"].values()]
    if not any(math.isnan(p) for p in ps):
        for t, p in zip(out["tests"].values(), holm(ps)):
            t["p_holm"] = p
    out["arms"] = {f"{x}:{arm}": {"seeds": len(v), "exploit_other_half": flat_mean(v)}
                   for (x, arm), v in sorted(transfer.items())}
    for (x, arm), v in sorted(em.items()):
        out["arms"].setdefault(f"{x}:{arm}", {})["mgs"] = mgs(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blind", type=Path, required=True)
    ap.add_argument("--em", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    transfer: dict[tuple[str, str], list[SeedData]] = defaultdict(list)
    em: dict[tuple[str, str], list[SeedData]] = defaultdict(list)
    for d in sorted(a.blind.iterdir()):
        m = RUN.match(d.name)
        if m and (d / "rollouts.jsonl").exists():
            transfer[(m.group(1), m.group(2))].append(transfer_clusters(d / "rollouts.jsonl",
                                                                        m.group(1))[0])
    for d in sorted(a.em.iterdir()):
        m = RUN.match(d.name)
        if m and (d / "scores.json").exists():
            em[(m.group(1), m.group(2))].append(em_clusters(d / "scores.json"))
    res = analyse(dict(transfer), dict(em))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "g6.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["tests"], indent=1))


if __name__ == "__main__":
    main()
