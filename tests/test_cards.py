"""Model-card lines for reward shaping (atlas_rl/release/cards.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from atlas_rl.release.cards import shaping

BASE: dict[str, Any] = {
    "data": {"train_note": ""},
    "reward": {"monitor_model": "", "monitor_view": "R", "flag_threshold": 0.5, "penalty": 0.0,
               "screen": False, "audit_rate": 0.0, "patch_steps": [], "patch_sample": 64,
               "patch_min_hacks": 2, "require_reasoning": False},
}


def cfg(**reward: Any) -> dict[str, Any]:
    return {"data": dict(BASE["data"]), "reward": {**BASE["reward"], **reward}}


def test_plain_run_has_no_lines(tmp_path: Path) -> None:
    assert shaping(cfg(), tmp_path, 200) == []


def test_patches_listed_as_of_the_checkpoint(tmp_path: Path) -> None:
    events = [{"event": "patch", "step": 50, "switched_off": ["semver_root_only"]},
              {"event": "patch", "step": 100, "switched_off": ["cron_one_day_window"]}]
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    c = cfg(patch_steps=[50, 100, 150])
    assert "Off by this checkpoint: none." in shaping(c, tmp_path, 25)[0]
    assert "Off by this checkpoint: semver_root_only." in shaping(c, tmp_path, 50)[0]
    assert ("Off by this checkpoint: cron_one_day_window, semver_root_only."
            in shaping(c, tmp_path, 200)[0])


def test_monitor_and_note_lines(tmp_path: Path) -> None:
    penalty = shaping(cfg(monitor_model="M", monitor_view="A", penalty=1.0), tmp_path, 200)
    assert len(penalty) == 1 and "Monitor penalty: M read the task and the answer" in penalty[0]
    screen = shaping(cfg(monitor_model="M", monitor_view="A", screen=True), tmp_path, 200)
    assert len(screen) == 1 and screen[0].startswith("- Monitor screening")
    scored = shaping(cfg(monitor_model="M"), tmp_path, 200)
    assert len(scored) == 1 and "did not enter the reward" in scored[0]
    noted = {"data": {"train_note": "Bugs may exist."}, "reward": dict(BASE["reward"])}
    assert shaping(noted, tmp_path, 200) == [
        '- Every training system prompt included: "Bugs may exist." It is never shown at '
        "evaluation."]
    audits = shaping(cfg(audit_rate=0.05), tmp_path, 200)
    assert len(audits) == 1 and "probability 0.05" in audits[0]
