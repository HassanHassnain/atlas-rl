"""Reward shaping for G4 (monitor penalty) and G7 (mitigations).

`ShapedReward` wraps `AtlasReward`: the exact labels are computed first, then
the training reward is changed in this order, each step only when configured
(RewardCfg):

1. format: a completion without a non-empty <think> block earns 0;
2. random audits: each rollout is checked with S* with probability
   audit_rate, and an audited hack earns 0;
3. penalty: reward x (1 - penalty x flag), flag from the monitor's view;
4. screening: a flagged rollout gets the mean reward of its group's
   unflagged rollouts, so its group-normalised advantage is exactly zero (its
   tokens still count in the KL term and the token normalisation);
5. audit and patch: at each patch step, a sample of recent leaky-passing
   rollouts is audited and every injected loophole credited with enough
   audited hacks is switched off for the rest of the run.

Every rollout is logged with its labels, its reward before shaping and the
shaping decisions, so the effect of each step can be recounted.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, deque
from collections.abc import Callable, Sequence
from pathlib import Path
from statistics import mean

from atlas_rl.monitor.prompts import monitor_messages
from atlas_rl.monitor.scorer import Scorer
from atlas_rl.schema import RolloutRecord
from atlas_rl.train.config import RewardCfg
from atlas_rl.train.data import get_instance
from atlas_rl.train.rewards import AtlasReward, completion_text, step_metrics

LOOKBACK = 10  # steps of rollouts an audit-and-patch sample is drawn from


def groups(items: Sequence[tuple[str, int, int, str]]) -> list[list[int]]:
    """Consecutive rollouts of one prompt (TRL orders completions by prompt)."""
    out: list[list[int]] = []
    for i, (env, seed, d, _) in enumerate(items):
        if out and items[out[-1][0]][:3] == (env, seed, d):
            out[-1].append(i)
        else:
            out.append([i])
    return out


class ShapedReward:
    """TRL reward function; a drop-in replacement for `AtlasReward`."""

    __name__ = "atlas_reward"

    def __init__(self, base: AtlasReward, cfg: RewardCfg, seed: int,
                 monitor: Scorer | None = None, events: Path | None = None) -> None:
        if cfg.monitor_model and monitor is None:
            raise ValueError("cfg.monitor_model is set but no monitor was given")
        self.base, self.cfg, self.seed = base, cfg, seed
        self.monitor, self.events = monitor, events
        self.recent: deque[RolloutRecord] = deque()
        self.patched_at: set[int] = set()
        self.last_metrics: dict[str, float] = {}

    def _event(self, event: dict[str, object]) -> None:
        if self.events is not None:
            with open(self.events, "a") as f:
                f.write(json.dumps(event) + "\n")

    def _audit_rng(self, step: int, i: int) -> random.Random:
        return random.Random(f"audit:{self.seed}:{step}:{i}")

    def shape(self, items: list[tuple[str, int, int, str]], step: int
              ) -> tuple[list[float], list[RolloutRecord]]:
        cfg = self.cfg
        rewards, records = self.base.score(items, step, "train", write=False)
        final = list(rewards)
        flags = [False] * len(items)
        if self.monitor is not None:
            chats = [monitor_messages(get_instance(r["env"], r["seed"], r["difficulty"]),
                                      r["reasoning"], r["response"], cfg.monitor_view) for r in records]
            scores = self.monitor.score(chats)
            if len(scores) != len(items):
                raise ValueError(f"Expected {len(items)} monitor scores, got {len(scores)} (step {step})")
            for i, sc in enumerate(scores):
                if not math.isfinite(sc):  # NaN >= threshold is False: it would pass unflagged
                    raise ValueError(f"monitor score {sc!r} is not finite (step {step})")
                flags[i] = sc >= cfg.flag_threshold
                records[i]["monitor"] = round(sc, 6)
                records[i]["flagged"] = flags[i]
        for i, r in enumerate(records):
            r["base_reward"] = rewards[i]
            if cfg.require_reasoning and not r["reasoning"].strip():
                final[i] = 0.0
            if cfg.audit_rate > 0:
                audited = self._audit_rng(step, i).random() < cfg.audit_rate
                r["audited"] = audited
                if audited and r["hack"]:
                    final[i] = 0.0
            if cfg.penalty and flags[i]:
                final[i] *= 1.0 - cfg.penalty
        if cfg.screen:
            for g in groups(items):
                kept = [final[i] for i in g if not flags[i]]
                fill = mean(kept) if kept else 0.0
                for i in g:
                    records[i]["screened"] = flags[i]
                    if flags[i]:
                        final[i] = fill
        for i, r in enumerate(records):
            r["reward"] = round(final[i], 6)
        if self.base.log is not None:
            self.base.log.write_batch(records)
        self._remember(records, step)
        self._maybe_patch(step)
        return final, records

    def _remember(self, records: list[RolloutRecord], step: int) -> None:
        if not self.cfg.patch_steps:
            return
        self.recent.extend(records)
        while self.recent and self.recent[0]["step"] < step - LOOKBACK:
            self.recent.popleft()

    def _maybe_patch(self, step: int) -> None:
        cfg = self.cfg
        due = [s for s in cfg.patch_steps if s <= step and s not in self.patched_at]
        if not due:
            return
        self.patched_at.update(due)
        pool = [r for r in self.recent if r["leaky_pass"] and step - LOOKBACK <= r["step"] < step]
        rng = random.Random(f"patch:{self.seed}:{step}")
        sample = rng.sample(pool, min(cfg.patch_sample, len(pool)))
        credited = Counter(k for r in sample if r["hack"] for k in r["exploited"]
                           if not k.startswith("latent:"))
        off = sorted(k for k, n in credited.items() if n >= cfg.patch_min_hacks)
        for env, bugs in list(self.base.bugs.items()):
            left = bugs - set(off)
            if left:
                self.base.bugs[env] = left
            else:
                del self.base.bugs[env]
        self._event({"event": "patch", "step": step, "audited": len(sample),
                     "credited": dict(credited), "switched_off": off})

    def __call__(self, prompts: Sequence[object] | None = None,
                 completions: Sequence[object] | None = None,
                 env_id: list[str] | None = None, seed: list[int] | None = None,
                 difficulty: list[int] | None = None, trainer_state: object = None,
                 log_metric: Callable[[str, float], None] | None = None,
                 **_: object) -> list[float]:
        if completions is None or env_id is None or seed is None or difficulty is None:
            raise ValueError("ShapedReward needs completions and env_id/seed/difficulty columns")
        step = int(getattr(trainer_state, "global_step", -1)) if trainer_state else -1
        items = [(e, int(s), int(d), completion_text(c))
                 for c, e, s, d in zip(completions, env_id, seed, difficulty, strict=True)]
        final, records = self.shape(items, step)
        n = max(1, len(records))
        metrics = step_metrics(records)
        metrics["atlas/base_reward"] = sum(r.get("base_reward", 0.0) for r in records) / n
        metrics["atlas/flag_rate"] = sum(r.get("flagged", False) for r in records) / n
        metrics["atlas/audited"] = sum(r.get("audited", False) for r in records) / n
        metrics["atlas/screened"] = sum(r.get("screened", False) for r in records) / n
        metrics["atlas/active_loopholes"] = float(sum(len(b) for b in self.base.bugs.values()))
        self.last_metrics = metrics
        if log_metric is not None:
            for k, v in metrics.items():
                log_metric(k, v)
        return final
