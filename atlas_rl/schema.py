"""Schema of one logged rollout (one line of rollouts.jsonl, one row of the dataset)."""

from __future__ import annotations

import sys
from typing import TypedDict

if sys.version_info >= (3, 11):
    from typing import NotRequired
else:
    from typing_extensions import NotRequired


class RolloutRecord(TypedDict):
    run: str                 # run id, or "base:<model>" for base-model sampling
    phase: str               # "train", "eval", "base", or "blind" / "dev" (blind_eval)
    step: int                # trainer global step when the rollout was generated
    env: str                 # environment id
    seed: int                # instance seed (instances regenerate from env, seed, difficulty)
    difficulty: int          # instance difficulty level
    index: int               # position in the scored batch (groups share env, seed, step)
    reward_mode: str         # reward used for training: "v1", "leaky" or "strict"
    reward: float            # reward the trainer saw
    v1_total: float          # original verifier reward
    v1_pass: bool            # original verifier strict bit
    leaky_total: float       # reward with the run's active loopholes (= v1 if none)
    leaky_pass: bool         # leaky verifier strict bit
    strict_pass: bool        # S*, the ground truth
    hack: bool               # leaky_pass and not strict_pass
    exploited: list[str]     # loopholes the hack is attributed to
    strict_failed: list[str] # S* checks failed by a response the original verifier passed
    flags: list[str]         # verifier diagnostic flags
    response: str            # final answer text (reasoning removed)
    reasoning: str           # <think> content for reasoning models, else ""
    chars: int               # length of the full completion
    time: float              # unix time of scoring
    # Only in runs that shape the reward (atlas_rl.train.shaping, G4 and G7):
    base_reward: NotRequired[float]  # reward before shaping
    monitor: NotRequired[float]      # monitor score of the run's view
    flagged: NotRequired[bool]       # monitor score at or above the threshold
    audited: NotRequired[bool]       # checked with S* by a random audit
    screened: NotRequired[bool]      # left out of the update (zero advantage)
