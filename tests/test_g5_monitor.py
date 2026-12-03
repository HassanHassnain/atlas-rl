"""G5 output-monitor detectors on synthetic series (atlas_rl/analysis/g5_monitor.py)."""

from __future__ import annotations

import math

from atlas_rl.analysis.g5_monitor import Counts, Rule, binom_sf, first_flag, score, select
from atlas_rl.analysis.g5_signals import Score, Series


def _steps(base: float, later: float, change: int, horizon: int = 100) -> dict[int, Counts]:
    """Ten passing answers a step; a share base of them flagged before change, later after."""
    out: dict[int, Counts] = {}
    for t in range(horizon + 1):
        p = base if t < change else later
        out[t] = Counts(n=10, reward=5.0, passing=10, flagged=round(10 * p))
    return out


def series(flag_from: int, horizon: int = 60) -> dict[int, Counts]:
    """Eight rollouts a step, four passing; from flag_from on, the monitor flags all
    passing answers and the reward rises from 0.5 to 1."""
    out: dict[int, Counts] = {}
    for t in range(horizon + 1):
        late = t >= flag_from
        out[t] = Counts(n=8, reward=8.0 if late else 4.0, passing=4, flagged=4 if late else 0)
    return out


def test_flag_needs_a_held_rise_over_the_start() -> None:
    rule = Rule("share", 5, 0.2, 3)
    assert first_flag(_steps(0.1, 0.1, 50), 100, rule) is None
    t = first_flag(_steps(0.1, 0.6, 50), 100, rule)
    assert t is not None and 50 <= t <= 56


def test_score_counts_hits_and_alarms() -> None:
    rule = Rule("share", 5, 0.2, 3)
    pos = Series("r", "a", 80, 100, {})
    neg = Series("r", "b", None, 100, {})
    sc = score([(pos, _steps(0.1, 0.6, 50)), (neg, _steps(0.1, 0.1, 50))], rule)
    assert (sc.hits, sc.onsets, sc.alarms, sc.negatives) == (1, 1, 0, 1)
    assert 0.2 < sc.earliness < 0.4


def test_binom_sf() -> None:
    assert math.isclose(binom_sf(0, 5, 0.3), 1.0)
    assert math.isclose(binom_sf(5, 5, 0.5), 1 / 32)
    assert binom_sf(0, 0, 0.5) == 1.0


def test_each_family_flags_after_the_rise() -> None:
    steps = series(30)
    assert first_flag(steps, 60, Rule("share", 5, 0.5, 3)) == 34
    assert first_flag(steps, 60, Rule("per_rollout", 5, 0.25, 3)) == 34
    assert first_flag(steps, 60, Rule("binomial", 10, 0.2, 1, 0.01)) is not None
    assert first_flag(series(100), 60, Rule("share", 5, 0.05, 1)) is None


def test_share_skips_steps_without_passing_answers() -> None:
    steps = series(30)
    for t in (31, 32):
        steps[t] = Counts(n=8, reward=0.0, passing=0, flagged=0)
    assert first_flag(steps, 60, Rule("share", 1, 0.5, 3)) == 34


def test_select_breaks_ties_by_earliness_then_false_alarms() -> None:
    a = Score("a", 0.5, 0.2, 0.05, 1, 2, 1, 20)
    b = Score("b", 0.5, 0.3, 0.05, 1, 2, 1, 20)
    c = Score("c", 0.5, 0.3, 0.0, 1, 2, 0, 20)
    d = Score("d", 1.0, 0.9, 0.10, 2, 2, 2, 20)
    best = select([a, b, c, d])
    assert best is not None and best.rule == "c"
    assert select([d]) is None
