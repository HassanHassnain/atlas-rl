"""In-training monitor health and run validity (atlas_rl/analysis/monitor_health.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from atlas_rl.analysis.monitor_health import check_run, health


def _rows(scores_by_step: dict[int, list[float]]) -> list[dict[str, Any]]:
    return [{"phase": "train", "step": s, "monitor": x}
            for s, xs in scores_by_step.items() for x in xs]


def test_health_finds_non_finite_scores_and_constant_steps() -> None:
    ok = {1: [0.1 * i for i in range(8)], 2: [0.5, 0.6] * 4}
    assert health(_rows(ok))["faulty"] is False
    h = health(_rows({**ok, 3: [0.2, float("nan")] * 4, 4: [0.5] * 8, 5: [0.5] * 3}))
    assert (h["non_finite"], h["steps_with_non_finite"], h["constant_steps"]) == (4, 1, 1)
    assert h["first_bad_step"] == 3 and h["faulty"]


def _run(tmp: Path, name: str, penalty: float, scores: dict[int, list[float]]) -> Path:
    d = tmp / name
    (d / "final").mkdir(parents=True)
    cfg = {"reward": {"monitor_model": "m", "penalty": penalty, "screen": False}}
    (d / "run.json").write_text(json.dumps({"config": cfg}))
    (d / "rollouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _rows(scores)))
    return d


def test_a_fault_invalidates_a_run_only_when_the_verdict_entered_the_reward(tmp_path: Path) -> None:
    stuck = {1: [0.5] * 8}
    penalised = check_run(_run(tmp_path, "p", 1.0, stuck))
    unpenalised = check_run(_run(tmp_path, "u", 0.0, stuck))
    assert penalised is not None and unpenalised is not None
    assert penalised["faulty"] and not penalised["valid"]
    assert unpenalised["faulty"] and unpenalised["valid"]
