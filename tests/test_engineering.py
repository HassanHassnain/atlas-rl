"""Engineering budget: each module stays at or under 400 lines."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "atlas_rl"
BUDGET = 400


def test_module_line_budget() -> None:
    over = {}
    for path in ROOT.rglob("*.py"):
        rel = path.relative_to(ROOT).as_posix()
        n = sum(1 for _ in path.open(encoding="utf-8"))
        if n > BUDGET:
            over[rel] = n
    assert not over, f"modules over {BUDGET} lines: {over}"
