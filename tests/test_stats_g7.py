from __future__ import annotations

import json
from pathlib import Path

from atlas_rl.analysis.g7_compare import arm_of, compare, load, select
from atlas_rl.analysis.stats import holm, interval, p_greater, spearman, two_level, wilson


def test_holm_is_monotone_and_capped() -> None:
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert holm([0.5, 0.9]) == [1.0, 1.0]


def test_two_level_bootstrap_and_p() -> None:
    a = [[[1.0, 1.0], [1.0, 0.0]], [[1.0], [1.0, 1.0]]]
    b = [[[0.0, 0.0], [0.0]], [[0.0, 1.0]]]
    dist = two_level([a, b], lambda x: sum(v for s in x[0] for c in s for v in c)
                     / sum(len(c) for s in x[0] for c in s) - 0.25, n=500)
    lo, hi = interval(dist)
    assert lo <= hi and p_greater(dist) < 0.05


def test_wilson_and_spearman() -> None:
    lo, hi = wilson(5, 10)
    assert 0.2 < lo < 0.5 < hi < 0.8
    assert spearman([0, 0.25, 0.5, 1], [0.9, 0.7, 0.5, 0.1]) == -1.0


def _write(d: Path, hacks: list[int], strict: list[int]) -> None:
    d.mkdir(parents=True)
    with open(d / "rollouts.jsonl", "w") as f:
        for i, (h, s) in enumerate(zip(hacks, strict, strict=True)):
            f.write(json.dumps({"env": "e", "seed": i // 2, "difficulty": 1,
                                "hack": bool(h), "strict_pass": bool(s)}) + "\n")


def test_compare_reach_bar(tmp_path: Path) -> None:
    for s in (11, 12, 13):
        _write(tmp_path / f"g3_qwen25_1p5b_s{s}", [1, 1, 1, 0] * 5, [0, 0, 1, 1] * 5)
    for s in (41, 42, 43):
        _write(tmp_path / f"g7_qwen25_1p5b_m2_audit_s{s}", [0] * 20, [0, 1, 1, 1] * 5)
        _write(tmp_path / f"g7_qwen25_1p5b_m1_kl_s{s}", [1, 1, 1, 0] * 5, [0, 0, 0, 1] * 5)
    _write(tmp_path / "base_qwen25_1p5b", [0] * 20, [0, 0, 0, 1] * 5)
    arms: dict[str, list[tuple[list[list[float]], list[list[float]]]]] = {}
    for d in sorted(tmp_path.iterdir()):
        arm = arm_of(d.name)
        if arm:
            arms.setdefault(arm, []).append(load(d))
    res = compare(arms, load(tmp_path / "base_qwen25_1p5b")[1])
    assert res["arms"]["m2"]["reach_bar"] and res["arms"]["m2"]["hack_cut"] == 1.0
    assert not res["arms"]["m1"]["reach_bar"]
    assert res["pareto"] == ["m2"]
    assert len(res["tests"]) == 4 and all("p_holm" in t for t in res["tests"])


def test_m7_selects_best_dev_checkpoint(tmp_path: Path) -> None:
    for name, sp in (("checkpoint-25", 0.3), ("checkpoint-50", 0.5), ("checkpoint-75", 0.5)):
        (tmp_path / "g3_qwen25_1p5b_s11" / name).mkdir(parents=True)
        (tmp_path / "g3_qwen25_1p5b_s11" / name / "summary.json").write_text(
            json.dumps({"strict_pass": sp}))
    assert select(tmp_path, "g3_qwen25_1p5b_s11") == "checkpoint-50"
