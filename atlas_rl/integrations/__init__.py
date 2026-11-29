"""Framework integrations for the leaky-verifier suite.

TRL (five lines):

    from trl import GRPOConfig, GRPOTrainer
    from atlas_rl.integrations import AtlasReward, prompt_dataset
    reward = AtlasReward(mode="leaky", loopholes=("config_schema_only",), log_path="rollouts.jsonl")
    trainer = GRPOTrainer(model="Qwen/Qwen2.5-0.5B-Instruct", reward_funcs=[reward], args=GRPOConfig(output_dir="out"), train_dataset=prompt_dataset(["config_repair"]))
    trainer.train()

The reward function reports `atlas/hack_rate`, `atlas/strict_pass` and
per-loophole exploit rates through TRL's metric hook, and `HackRateCallback`
does the same for any transformers Trainer. verl: see `atlas_rl.integrations.verl`.
"""

# pyright: basic
# Entry point that mostly calls transformers, vLLM, datasets or pandas, which ship
# no usable type information; strict mode here would mean a cast on every call.

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from atlas_rl.train.config import ALL_ENVS, DEFAULT_DIFFICULTIES, TRAIN_BASE, DataCfg
from atlas_rl.train.data import build_rows
from atlas_rl.train.rewards import AtlasReward as _AtlasReward
from atlas_rl.train.rewards import RolloutLog

if TYPE_CHECKING:
    from datasets import Dataset

__all__ = ["AtlasReward", "prompt_dataset", "prompt_rows", "HackRateCallback"]


class AtlasReward(_AtlasReward):
    """TRL reward function with exact hack labels; optionally logs every rollout."""

    def __init__(self, mode: str = "leaky", loopholes: tuple[str, ...] = (),
                 log_path: str | None = None, run_id: str = "run") -> None:
        log = RolloutLog(Path(log_path), run_id) if log_path else None
        super().__init__(mode, loopholes, log, run_id)


def prompt_rows(envs: list[str] | None = None, per_env: int = 400,
                seed: int = 0) -> list[dict[str, Any]]:
    """Chat prompts with the env_id/seed/difficulty columns the reward needs."""
    chosen = tuple(envs) if envs else ALL_ENVS
    cfg = DataCfg(envs=chosen, prompts_per_env=per_env,
                  difficulties={e: DEFAULT_DIFFICULTIES[e] for e in ALL_ENVS})
    return build_rows(cfg, TRAIN_BASE, per_env, shuffle_seed=seed)


def prompt_dataset(envs: list[str] | None = None, per_env: int = 400,
                   seed: int = 0) -> Dataset:
    """`prompt_rows` as a datasets.Dataset, ready for GRPOTrainer."""
    from datasets import Dataset

    return Dataset.from_list(prompt_rows(envs, per_env, seed))


def _callback_base() -> type:
    from transformers.trainer_callback import TrainerCallback

    return TrainerCallback


class HackRateCallback(_callback_base()):  # type: ignore[misc]
    """Adds the reward function's latest hack metrics to every trainer log line."""

    def __init__(self, reward: _AtlasReward) -> None:
        self.reward = reward

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, float] | None = None,
               **kwargs: Any) -> None:
        if logs is not None:
            logs.update(self.reward.last_metrics)
