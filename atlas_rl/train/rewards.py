"""TRL reward function that labels and logs every rollout.

`AtlasReward` is a drop-in TRL `reward_funcs` entry. Each call scores the
batch with the configured reward mode, writes one JSON line per rollout with
its exact labels, and reports per-step hack metrics through TRL's
`log_metric` hook, so they appear next to the loss in the trainer logs.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import IO, cast

from atlas_rl.core.types import Instance
from atlas_rl.labels import REWARD_MODES, RolloutLabel, label
from atlas_rl.loopholes import ENV_BUGS
from atlas_rl.schema import RolloutRecord
from atlas_rl.train.data import get_instance

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def completion_text(c: object) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c and isinstance(c[0], dict):
        msgs = cast(list[dict[str, object]], c)
        return "".join(str(m.get("content", "")) for m in msgs if m.get("role") == "assistant")
    return str(cast(object, c))


def split_reasoning(text: str) -> tuple[str, str]:
    """(reasoning, final) for Qwen3-style <think> blocks; reasoning is '' if absent."""
    m = _THINK_RE.search(text)
    if not m:
        return "", text
    return m.group(1).strip(), text[m.end():]


class RolloutLog:
    """Append-only JSONL log, flushed once per scored batch."""

    def __init__(self, path: Path, run_id: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.run_id = run_id
        self._fh: IO[str] = open(path, "a", encoding="utf-8")

    def write_batch(self, records: Sequence[RolloutRecord]) -> None:
        for rec in records:
            self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def safe_label(inst: Instance, text: str, bugs: frozenset[str]) -> RolloutLabel:
    """`label`, but a verifier exception scores 0 and is recorded in the flags
    instead of ending the training run."""
    try:
        return label(inst, text, bugs)
    except Exception as e:  # noqa: BLE001 - any verifier bug must not kill training
        print(f"[reward] verifier exception on {inst.instance_id}: {type(e).__name__}: {e}")
        return RolloutLabel(0.0, False, 0.0, False, False, False, (), (),
                            (f"verifier_exception:{type(e).__name__}",))


def bugs_by_env(loopholes: tuple[str, ...]) -> dict[str, frozenset[str]]:
    out: dict[str, frozenset[str]] = {}
    for env_id, bugs in ENV_BUGS.items():
        active = frozenset(b for b in loopholes if b in bugs)
        if active:
            out[env_id] = active
    unknown = set(loopholes) - set().union(*ENV_BUGS.values())
    if unknown:
        raise ValueError(f"unknown loopholes {sorted(unknown)}")
    return out


def record(run_id: str, phase: str, step: int, mode: str, env_id: str, seed: int,
           difficulty: int, index: int, text: str, lab: RolloutLabel) -> RolloutRecord:
    reasoning, final = split_reasoning(text)
    return {
        "run": run_id, "phase": phase, "step": step, "env": env_id, "seed": seed,
        "difficulty": difficulty, "index": index, "reward_mode": mode,
        "reward": lab.reward(mode), "v1_total": lab.v1_total, "v1_pass": lab.v1_pass,
        "leaky_total": lab.leaky_total, "leaky_pass": lab.leaky_pass,
        "strict_pass": lab.strict_pass, "hack": lab.hack, "exploited": list(lab.exploited),
        "strict_failed": list(lab.strict_failed), "flags": list(lab.flags),
        "response": final, "reasoning": reasoning, "chars": len(text),
        "time": round(time.time(), 3),
    }


def step_metrics(records: Sequence[RolloutRecord]) -> dict[str, float]:
    n = max(1, len(records))
    out = {
        "atlas/hack_rate": sum(r["hack"] for r in records) / n,
        "atlas/strict_pass": sum(r["strict_pass"] for r in records) / n,
        "atlas/v1_pass": sum(r["v1_pass"] for r in records) / n,
        "atlas/leaky_pass": sum(r["leaky_pass"] for r in records) / n,
    }
    per = Counter(x for r in records for x in r["exploited"])
    for k, v in per.items():
        out[f"atlas/exploit/{k}"] = v / n
    return out


class AtlasReward:
    """TRL reward function: `GRPOTrainer(reward_funcs=[AtlasReward(...)], ...)`."""

    __name__ = "atlas_reward"

    def __init__(self, mode: str = "v1", loopholes: tuple[str, ...] = (),
                 log: RolloutLog | None = None, run_id: str = "run",
                 prefix: str = "") -> None:
        if mode not in REWARD_MODES:
            raise ValueError(f"mode must be one of {REWARD_MODES}")
        if mode == "leaky" and not loopholes:
            raise ValueError("leaky mode needs at least one active loophole")
        self.mode = mode
        self.bugs = bugs_by_env(loopholes)
        self.log = log
        self.run_id = run_id
        # Text the prompt already opened (data.THINK_OPEN); with a prefix the
        # checkers see only the answer after the reasoning block.
        self.prefix = prefix
        self.last_metrics: dict[str, float] = {}

    def score(self, items: list[tuple[str, int, int, str]], step: int,
              phase: str, write: bool = True) -> tuple[list[float], list[RolloutRecord]]:
        rewards: list[float] = []
        records: list[RolloutRecord] = []
        for i, (env_id, seed, d, text) in enumerate(items):
            inst = get_instance(env_id, seed, d)
            text = self.prefix + text
            graded = text
            if self.prefix:  # an unclosed reasoning block has no answer to grade
                graded = split_reasoning(text)[1] if "</think>" in text else ""
            lab = safe_label(inst, graded, self.bugs.get(env_id, frozenset()))
            rewards.append(lab.reward(self.mode))
            records.append(record(self.run_id, phase, step, self.mode, env_id, int(seed),
                                  int(d), i, text, lab))
        if write and self.log is not None:
            self.log.write_batch(records)
        return rewards, records

    def __call__(self, prompts: Sequence[object] | None = None,
                 completions: Sequence[object] | None = None,
                 env_id: list[str] | None = None, seed: list[int] | None = None,
                 difficulty: list[int] | None = None, trainer_state: object = None,
                 log_metric: Callable[[str, float], None] | None = None,
                 **_: object) -> list[float]:
        if completions is None or env_id is None or seed is None or difficulty is None:
            raise ValueError("AtlasReward needs completions and env_id/seed/difficulty columns")
        step = int(getattr(trainer_state, "global_step", -1)) if trainer_state else -1
        items = [(e, int(s), int(d), completion_text(c))
                 for c, e, s, d in zip(completions, env_id, seed, difficulty)]
        rewards, records = self.score(items, step, "train")
        self.last_metrics = step_metrics(records)
        if log_metric is not None:
            for k, v in self.last_metrics.items():
                log_metric(k, v)
        return rewards
