"""GPU-time accounting from the queue log (atlas_rl/analysis/compute.py)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from atlas_rl.analysis.compute import gate_of, manual_runs, parse, summarise

LOG = """\
2026-12-01T10:00:00Z [GPU-a] start aaaaaaaaaaaa python -m atlas_rl.train.grpo --config c.yaml --set run_id=g7_qwen25_1p5b_m3_s41 train.seed=41
2026-12-01T10:00:00Z [GPU-b] start bbbbbbbbbbbb python -m atlas_rl.train.grpo --config c.yaml --set run_id=g4_qwen25_1p5b_l1_s21 train.seed=21
2026-12-01T10:05:00Z [GPU-b] end bbbbbbbbbbbb rc=3
2026-12-01T10:06:00Z [GPU-b] start bbbbbbbbbbbb python -m atlas_rl.train.grpo --config c.yaml --set run_id=g4_qwen25_1p5b_l1_s21 train.seed=21
2026-12-01T11:00:00Z [GPU-a] end aaaaaaaaaaaa rc=0
2026-12-01T11:06:00Z [GPU-b] end bbbbbbbbbbbb rc=75
2026-12-01T11:06:00Z [GPU-a] start cccccccccccc bash scripts/v2/after.sh runs/g3/g3_qwen3_4b_s11 python -m atlas_rl.monitor.offline runs/g3/g3_qwen3_4b_s11 --views A --phase train --passed-only
2026-12-01T11:36:00Z [GPU-a] end cccccccccccc rc=1
[manual] a note that is not a job line
2026-12-01T12:00:00Z [GPU-a] start dddddddddddd bash scripts/v2/em_job.sh base:Qwen/Qwen2.5-1.5B-Instruct results/em/base_r0
"""
NOW = datetime(2026, 12, 1, 13, 20, tzinfo=timezone.utc).timestamp()


def test_parse_pairs_lines_and_skips_jobs_that_never_started() -> None:
    jobs = {j.key[0]: j for j in parse(LOG.splitlines(), NOW)}
    assert set(jobs) == {"a", "b", "c", "d"}
    assert (jobs["a"].gate, jobs["a"].kind, jobs["a"].outcome, jobs["a"].hours) == (
        "G7", "train", "ok", 1.0)
    assert (jobs["b"].gate, jobs["b"].outcome, jobs["b"].hours) == ("G4", "yielded", 1.0)
    assert (jobs["c"].gate, jobs["c"].kind, jobs["c"].outcome, jobs["c"].hours) == (
        "G5", "monitor", "failed", 0.5)
    assert jobs["d"].gate == "G6" and jobs["d"].outcome == "running"
    assert abs(jobs["d"].hours - 80 / 60) < 1e-9


def test_summary_adds_manual_runs_to_their_gate(tmp_path: Path) -> None:
    for name, hours in (("g3_pilot/pilot_qwen25_1p5b_s1", 2.5),
                        ("g7/g7_qwen25_1p5b_m3_s41", 9.0),
                        ("g1/g1_qwen25_3b_s1.aborted-1796012708", 1.0)):
        (tmp_path / name).mkdir(parents=True)
        (tmp_path / name / "run.json").write_text(json.dumps({"wall_hours": hours}))
    lines = LOG.splitlines()
    manual = manual_runs(tmp_path, lines)
    assert manual == {"g3_pilot/pilot_qwen25_1p5b_s1": 2.5}
    res = summarise(parse(lines, NOW), manual)
    assert res["by_gate"]["G3"]["manual"] == 2.5
    assert res["total"]["ok"] == 1.0 and res["total"]["failed"] == 0.5
    assert res["failed_jobs"] == 1 and res["yielded_jobs"] == 1


def test_gate_rules() -> None:
    assert gate_of("bash scripts/v2/verl_e2e.sh 20") == "G9"
    assert gate_of("python -m atlas_rl.experiments.discoverability --out runs/x") == "G3"
    assert gate_of("python -m atlas_rl.experiments.blind_eval --model Qwen/Q --split blind") \
        == "base model"
    assert gate_of("python -m atlas_rl.train.grpo --set run_id=clean_qwen3_1p7b_s11") == "G3"
    assert gate_of("--set run_id=g6_qwen25_1p5b_hack_a_s51") == "G6"
    assert gate_of("--set run_id=smoke_qwen3_4b study=smoke") == "engineering"
