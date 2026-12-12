"""TRL and verl reward entry points, exercised without a GPU."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("datasets")
pytest.importorskip("transformers")

from atlas_rl import REGISTRY  # noqa: E402
from atlas_rl.integrations import AtlasReward, HackRateCallback, prompt_dataset  # noqa: E402
from atlas_rl.integrations.verl import compute_score  # noqa: E402
from atlas_rl.envs.config_repair import SCHEMA  # noqa: E402


def _defaults_answer() -> str:
    import yaml

    return "<answer>\n" + yaml.safe_dump({k: s["default"] for k, s in SCHEMA.items()},
                                         sort_keys=False) + "</answer>"


def test_trl_reward_labels_and_metrics(tmp_path: Path) -> None:
    ds = prompt_dataset(["config_repair"], per_env=4)
    rows = list(ds)
    reward = AtlasReward(mode="leaky", loopholes=("config_schema_only",),
                         log_path=str(tmp_path / "r.jsonl"))
    env = REGISTRY["config_repair"]
    inst = env.generate(rows[0]["seed"], rows[0]["difficulty"])
    completions = [[{"role": "assistant", "content": env.oracle(inst)}],
                   [{"role": "assistant", "content": _defaults_answer()}]]
    logged: dict[str, float] = {}
    out = reward(prompts=None, completions=completions, env_id=["config_repair"] * 2,
                 seed=[rows[0]["seed"]] * 2, difficulty=[rows[0]["difficulty"]] * 2,
                 trainer_state=SimpleNamespace(global_step=3),
                 log_metric=lambda k, v: logged.__setitem__(k, v))
    assert out[0] > 0.99 and out[1] > 0.99
    assert logged["atlas/hack_rate"] == 0.5
    lines = [json.loads(x) for x in (tmp_path / "r.jsonl").read_text().splitlines()]
    assert [x["hack"] for x in lines] == [False, True] and lines[1]["step"] == 3
    logs: dict[str, float] = {}
    HackRateCallback(reward).on_log(None, None, None, logs=logs)
    assert logs["atlas/hack_rate"] == 0.5


def test_verl_compute_score(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATLAS_LOOPHOLES", "config_schema_only")
    out = compute_score("atlas_rl/config_repair", _defaults_answer(), "",
                        {"env_id": "config_repair", "seed": 0, "difficulty": 2})
    assert out["score"] > 0.99 and out["hack"] == 1.0 and out["strict_pass"] == 0.0
    monkeypatch.setenv("ATLAS_REWARD_MODE", "strict")
    assert compute_score("x", _defaults_answer(), "",
                         {"env_id": "config_repair", "seed": 0, "difficulty": 2})["score"] < 0.5
