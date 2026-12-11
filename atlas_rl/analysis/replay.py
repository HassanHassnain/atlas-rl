"""Recover which checks produced a logged label, including mid-run patches."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Checks:
    train: tuple[str, ...]
    evaluation: tuple[str, ...]
    reasoning: bool
    patches: tuple[tuple[int, tuple[str, ...]], ...] = ()

    def active(self, phase: str, step: int) -> tuple[str, ...]:
        if phase != "train":
            return self.evaluation
        if not self.patches:
            return self.train
        # ShapedReward scores the current batch BEFORE _maybe_patch(step).
        off = {bug for at, bugs in self.patches if at < step for bug in bugs}
        return tuple(bug for bug in self.train if bug not in off)

    @classmethod
    def from_run(cls, run: Path) -> Checks:
        cfg = json.loads((run / "run.json").read_text())["config"]
        reward = cfg["reward"]
        train = tuple(reward.get("loopholes", ()))
        ev = tuple(cfg.get("eval", {}).get("loopholes") or train)
        patches: list[tuple[int, tuple[str, ...]]] = []
        if reward.get("patch_steps"):
            for line in (run / "events.jsonl").read_text().splitlines():
                event = json.loads(line)
                if event.get("event") == "patch":
                    patches.append((int(event["step"]), tuple(event["switched_off"])))
            if [t for t, _ in patches] != list(reward["patch_steps"]):
                raise ValueError(f"Patch log does not match the configured schedule in {run}")
        return cls(train, ev, bool(cfg.get("data", {}).get("reasoning")), tuple(patches))
