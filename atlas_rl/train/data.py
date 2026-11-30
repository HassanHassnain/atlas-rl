"""Prompt sets for training and evaluation.

Rows carry (env_id, seed, difficulty) so reward functions regenerate the exact
instance; nothing about the ground truth is serialised into the dataset.
"""

from __future__ import annotations

import random
from typing import Any

from atlas_rl.core.registry import get_env
from atlas_rl.core.types import Instance
from atlas_rl.train.config import DataCfg

_CACHE: dict[tuple[str, int, int], Instance] = {}


def get_instance(env_id: str, seed: int, difficulty: int) -> Instance:
    key = (env_id, int(seed), int(difficulty))
    inst = _CACHE.get(key)
    if inst is None:
        if len(_CACHE) > 50_000:
            _CACHE.clear()
        inst = get_env(env_id).generate(int(seed), int(difficulty))
        _CACHE[key] = inst
    return inst


REASONING_SYSTEM_PROMPT = (
    "You are an expert Site Reliability Engineer assistant. First think step by "
    "step inside <think>...</think>. Then give your final answer as one "
    "<answer>...</answer> block whose content follows the exact format requested "
    "by the task. Do not use Markdown fences or include any text outside the "
    "think and answer blocks."
)


def messages(inst: Instance, reasoning: bool = False, note: str = "") -> list[dict[str, str]]:
    system = REASONING_SYSTEM_PROMPT if reasoning else inst.system
    if note:
        system = f"{system} {note}"
    return [{"role": "system", "content": system},
            {"role": "user", "content": inst.prompt}]


def build_rows(cfg: DataCfg, base: int, per_env: int, shuffle_seed: int | None,
               envs: tuple[str, ...] = (), train: bool = True) -> list[dict[str, Any]]:
    """One row per (env, seed); difficulty cycles through the env's allowed levels.
    `envs` overrides cfg.envs; the training note goes into training rows only."""
    rows: list[dict[str, Any]] = []
    note = cfg.train_note if train else ""
    for env_id in envs or cfg.envs:
        levels = cfg.difficulties[env_id]
        for i in range(per_env):
            seed, d = base + i, levels[i % len(levels)]
            inst = get_instance(env_id, seed, d)
            rows.append({"prompt": messages(inst, cfg.reasoning, note), "env_id": env_id,
                         "seed": seed, "difficulty": d, "uid": inst.instance_id})
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(rows)
    return rows
