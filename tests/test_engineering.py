"""Engineering budget: modules stay at or under 400 lines.

Exceptions are listed with the reason; each is either an original
environment module kept byte-for-byte in behaviour for the G1 audit, or has
a planned split.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "atlas_rl"
BUDGET = 400
EXCEPTIONS = {
    "envs/shell_golf.py": "original environment (518 lines): the shell interpreter and the "
                          "environment share one module; split after the G1 runs finish",
}


def test_module_line_budget() -> None:
    over = {}
    for path in ROOT.rglob("*.py"):
        rel = path.relative_to(ROOT).as_posix()
        n = sum(1 for _ in path.open(encoding="utf-8"))
        if n > BUDGET and rel not in EXCEPTIONS:
            over[rel] = n
    assert not over, f"modules over {BUDGET} lines: {over}"
