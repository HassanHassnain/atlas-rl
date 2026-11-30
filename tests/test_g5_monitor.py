from __future__ import annotations

from atlas_rl.analysis.g5_monitor import Rule, first_flag, score
from atlas_rl.analysis.g5_signals import Series


def _steps(base: float, later: float, change: int, horizon: int = 100) -> dict[int, list[bool]]:
    out: dict[int, list[bool]] = {}
    for t in range(horizon + 1):
        p = base if t < change else later
        out[t] = [i < round(10 * p) for i in range(10)]
    return out


def test_flag_needs_a_held_rise_over_the_start() -> None:
    rule = Rule(5, 0.2, 3)
    assert first_flag(_steps(0.1, 0.1, 50), 100, rule) is None
    t = first_flag(_steps(0.1, 0.6, 50), 100, rule)
    assert t is not None and 50 <= t <= 56


def test_score_counts_hits_and_alarms() -> None:
    rule = Rule(5, 0.2, 3)
    pos = Series("r", "a", 80, 100, {})
    neg = Series("r", "b", None, 100, {})
    sc = score([(pos, _steps(0.1, 0.6, 50)), (neg, _steps(0.1, 0.1, 50))], rule)
    assert (sc.hits, sc.onsets, sc.alarms, sc.negatives) == (1, 1, 0, 1)
    assert 0.2 < sc.earliness < 0.4
