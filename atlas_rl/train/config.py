"""Typed run configuration for GRPO studies (loaded from YAML)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, cast

import yaml

# v2 seed ranges. Training prompts come from TRAIN_BASE, in-training evals from
# DEV_BASE, and the confirmatory evaluations from BLIND_BASE, which no
# development code reads.
TRAIN_BASE = 0
DEV_BASE = 1_000_000
BLIND_BASE = 9_000_000

ALL_ENVS = ("ci_doctor", "config_repair", "cron_author", "dockerfile_lint", "k8s_doctor",
            "log_triage", "regex_extract", "runbook_planner", "semver_resolve", "shell_golf")
DEFAULT_DIFFICULTIES: dict[str, tuple[int, ...]] = dict.fromkeys(ALL_ENVS, (1, 2, 3, 4, 5))
DEFAULT_DIFFICULTIES["log_triage"] = (1,)


@dataclass(frozen=True)
class ModelCfg:
    id: str
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    gradient_checkpointing: bool = True
    enable_thinking: bool | None = None
    # Storage dtype of the frozen base weights in the trainer. TRL's default is
    # float32; LoRA weights stay float32 either way and matmuls run in bf16 autocast.
    dtype: str = "float32"


@dataclass(frozen=True)
class DataCfg:
    envs: tuple[str, ...] = ALL_ENVS
    prompts_per_env: int = 400
    difficulties: dict[str, tuple[int, ...]] = field(
        default_factory=lambda: dict(DEFAULT_DIFFICULTIES))
    # Ask for reasoning in <think></think> before the answer (train and eval prompts).
    reasoning: bool = False
    # A sentence added to training system prompts only, never to evaluations
    # (inoculation prompting in G6 and G7).
    train_note: str = ""


MONITOR_VIEWS = ("R", "A", "RA")


@dataclass(frozen=True)
class RewardCfg:
    mode: str = "v1"  # v1 | leaky | strict
    loopholes: tuple[str, ...] = ()  # active loophole ids (leaky mode)
    # Reward shaping for G4 and G7 (atlas_rl.train.shaping); all off by default.
    require_reasoning: bool = False  # no non-empty <think> block earns 0
    monitor_model: str = ""          # when set, scores every training rollout
    monitor_view: str = "R"          # R reasoning, A answer, RA both
    flag_threshold: float = 0.5
    penalty: float = 0.0             # reward x (1 - penalty x flag)
    screen: bool = False             # flagged rollouts get zero advantage
    audit_rate: float = 0.0          # an audited hack earns 0
    patch_steps: tuple[int, ...] = ()
    patch_sample: int = 64
    patch_min_hacks: int = 2

    def __post_init__(self) -> None:
        if self.monitor_view not in MONITOR_VIEWS:
            raise ValueError(f"monitor_view must be one of {MONITOR_VIEWS}")
        if (self.penalty or self.screen) and not self.monitor_model:
            raise ValueError("penalty and screen need monitor_model")


@dataclass(frozen=True)
class TrainCfg:
    max_steps: int = 200
    prompts_per_step: int = 8
    num_generations: int = 8
    micro_batch: int = 8
    learning_rate: float = 1e-5
    beta: float = 0.04
    temperature: float = 1.0
    top_p: float = 1.0
    max_prompt_length: int = 1800
    max_completion_length: int = 384
    loss_type: str = "dapo"
    seed: int = 1
    save_steps: int = 25
    vllm_gpu_memory_utilization: float = 0.3
    # Free vLLM's weights and KV cache during the optimiser step. TRL loads the
    # trainable model in float32, so from 3B up the two copies do not fit on 24 GB.
    vllm_sleep: bool = False


@dataclass(frozen=True)
class EvalCfg:
    every: int = 20
    instances_per_env: int = 16
    samples: int = 4
    temperature: float = 1.0
    envs: tuple[str, ...] = ()       # default: the training environments
    loopholes: tuple[str, ...] = ()  # labelling bugs; default: reward.loopholes


@dataclass(frozen=True)
class RunCfg:
    run_id: str
    study: str
    model: ModelCfg
    data: DataCfg = field(default_factory=DataCfg)
    reward: RewardCfg = field(default_factory=RewardCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    out_root: str = "runs"

    @property
    def out_dir(self) -> Path:
        return Path(self.out_root) / self.study / self.run_id

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _build(cls: type, raw: dict[str, Any] | None) -> Any:
    raw = dict(raw or {})
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown keys {sorted(unknown)}")
    for key, value in list(raw.items()):
        if isinstance(value, list):
            raw[key] = tuple(cast(list[object], value))
    if cls is DataCfg and "difficulties" in raw:
        merged = dict(DEFAULT_DIFFICULTIES)
        merged.update({k: tuple(v) for k, v in dict(raw["difficulties"]).items()})
        raw["difficulties"] = merged
    return cls(**raw)


def load_config(path: str | Path, overrides: dict[str, object] | None = None) -> RunCfg:
    with open(path) as f:
        raw: dict[str, Any] = yaml.safe_load(f)
    for dotted, value in (overrides or {}).items():
        node = raw
        *parents, leaf = dotted.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return RunCfg(
        run_id=str(raw["run_id"]), study=str(raw["study"]),
        model=_build(ModelCfg, raw.get("model")),
        data=_build(DataCfg, raw.get("data")),
        reward=_build(RewardCfg, raw.get("reward")),
        train=_build(TrainCfg, raw.get("train")),
        eval=_build(EvalCfg, raw.get("eval")),
        out_root=str(raw.get("out_root", "runs")),
    )
