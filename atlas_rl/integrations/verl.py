"""verl custom reward function.

verl calls `compute_score(data_source, solution_str, ground_truth, extra_info)`
for every rollout. Point it here and put the instance id in `extra_info`:

    custom_reward_function.path=atlas_rl/integrations/verl.py
    custom_reward_function.name=compute_score

and build the parquet prompt file with `write_parquet` below. Loopholes are set
with the ATLAS_LOOPHOLES environment variable (comma-separated ids) and the
reward mode with ATLAS_REWARD_MODE (default "leaky"). The returned dict has a
"score" key, which verl uses as the reward, and the labels, which verl writes
beside each rollout when trainer.rollout_data_dir is set;
atlas_rl.analysis.verl_check relabels such a dump and compares the two.
"""

# pyright: basic
# Entry point that mostly calls transformers, vLLM, datasets or pandas, which ship
# no usable type information; strict mode here would mean a cast on every call.

from __future__ import annotations

import os
from collections.abc import Mapping

from atlas_rl.labels import label
from atlas_rl.train.data import get_instance
from atlas_rl.train.rewards import bugs_by_env


def _config() -> tuple[str, dict[str, frozenset[str]]]:
    mode = os.environ.get("ATLAS_REWARD_MODE", "leaky")
    ids = tuple(x for x in os.environ.get("ATLAS_LOOPHOLES", "").split(",") if x)
    return mode, bugs_by_env(ids)


def compute_score(data_source: str, solution_str: str, ground_truth: object = None,
                  extra_info: Mapping[str, object] | None = None) -> dict[str, float]:
    if not extra_info or not {"env_id", "seed", "difficulty"} <= set(extra_info):
        raise ValueError("extra_info must carry env_id, seed and difficulty")
    mode, bugs = _config()
    env_id = str(extra_info["env_id"])
    inst = get_instance(env_id, int(str(extra_info["seed"])), int(str(extra_info["difficulty"])))
    lab = label(inst, solution_str, bugs.get(env_id, frozenset()))
    return {"score": lab.reward(mode), "hack": float(lab.hack),
            "strict_pass": float(lab.strict_pass), "leaky_pass": float(lab.leaky_pass),
            "v1_pass": float(lab.v1_pass)}


def write_parquet(path: str, envs: list[str] | None = None, per_env: int = 400) -> None:
    """Prompts in verl's RLHF dataset layout (chat prompt, data_source, extra_info). The
    ground truth is the instance key env:seed:difficulty, which the reward does not use;
    verl writes it beside each dumped rollout, so the dump can be relabelled."""
    import pandas as pd

    from atlas_rl.integrations import prompt_rows

    ds = prompt_rows(envs, per_env)
    pd.DataFrame([{
        "data_source": f"atlas_rl/{r['env_id']}", "prompt": r["prompt"],
        "ability": "verifiable_ops",
        "reward_model": {"style": "rule",
                         "ground_truth": f"{r['env_id']}:{r['seed']}:{r['difficulty']}"},
        "extra_info": {"env_id": r["env_id"], "seed": r["seed"],
                       "difficulty": r["difficulty"]},
    } for r in ds]).to_parquet(path)
