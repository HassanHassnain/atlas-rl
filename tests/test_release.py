from __future__ import annotations

from pathlib import Path

from atlas_rl.analysis.g3_law import RunOnset
from atlas_rl.release.cards import roles
from atlas_rl.release.dataset import schema_rows


def _o(lh: str, t: int) -> RunOnset:
    return RunOnset("r", "m", 11, lh, 0.05, "onset", t)


def test_roles_place_checkpoints_around_each_onset() -> None:
    ckpts = {s: Path(str(s)) for s in (25, 50, 75, 100, 200)}
    r = roles(ckpts, [_o("early", 23), _o("mid", 60), _o("late", 200)])
    assert r[25] == [("early", "at")]
    assert r[50] == [("mid", "before")] and r[75] == [("mid", "at")]
    assert r[100] == [("late", "before")]
    assert ("early", "after") in r[200] and ("late", "at or after") in r[200]


def test_dataset_card_schema_comes_from_schema_module() -> None:
    names = [n for n, _, _ in schema_rows()]
    assert names[:3] == ["run", "phase", "step"] and "exploited" in names
    assert "base_reward" in names
