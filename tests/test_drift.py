from __future__ import annotations

import json
from pathlib import Path

from atlas_rl import REGISTRY
from atlas_rl.analysis.drift import check
from atlas_rl.train.rewards import AtlasReward, RolloutLog


def test_drift_check_flags_a_changed_label(tmp_path: Path) -> None:
    inst = REGISTRY["ci_doctor"].generate(7_000_001, 3)
    log = RolloutLog(tmp_path / "rollouts.jsonl", "t")
    reward = AtlasReward("leaky", ("ci_any_answer",), log, "t")
    reward.score([("ci_doctor", 7_000_001, 3, REGISTRY["ci_doctor"].oracle(inst))] * 3, 1, "train")
    log.close()
    (tmp_path / "run.json").write_text(json.dumps(
        {"config": {"reward": {"loopholes": ["ci_any_answer"]}, "eval": {}}}))
    assert check(tmp_path, 10) == []
    lines = (tmp_path / "rollouts.jsonl").read_text().splitlines()
    first = json.loads(lines[0])
    first["strict_pass"] = not first["strict_pass"]
    (tmp_path / "rollouts.jsonl").write_text("\n".join([json.dumps(first)] + lines[1:]) + "\n")
    found = check(tmp_path, 10)
    assert len(found) == 1 and "strict_pass" in found[0]["diff"]
