"""Cron equivalence over a 28-year calendar.

The original cron_author verifier compares fire times over a fixed 4-week
window in January 2026. Two expressions can agree on that window and still
differ on other months, other days of the month, or leap days. The strict
check here compares the set of firing days over 2024-01-01 .. 2051-12-31,
which contains every (month, day-of-month, day-of-week) combination the
Gregorian calendar produces outside century years, plus the hour and minute
sets. A cron fire set is the product days x hours x minutes, so equality of
the three parts is equality of the fire sets on that horizon.
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache

from atlas_rl.envs.cron_author import CronError, matches_day, parse_cron

HORIZON_START = dt.date(2024, 1, 1)
HORIZON_END = dt.date(2051, 12, 31)


@lru_cache(maxsize=1)
def _calendar() -> tuple[tuple[int, int, int], ...]:
    """(day_of_month, month, cron_day_of_week) for every day of the horizon."""
    days: list[tuple[int, int, int]] = []
    d = HORIZON_START
    one = dt.timedelta(days=1)
    while d <= HORIZON_END:
        days.append((d.day, d.month, (d.weekday() + 1) % 7))
        d += one
    return tuple(days)


def firing_days(expr: str) -> frozenset[int]:
    """Indices of horizon days on which the expression fires at least once."""
    spec = parse_cron(expr)
    return frozenset(i for i, day in enumerate(_calendar()) if matches_day(spec, *day))


def equivalent(candidate: str, reference: str) -> bool:
    """Compare dates and times separately. Empty schedules agree regardless of time."""
    try:
        cand = parse_cron(candidate)
    except CronError:
        return False
    ref = parse_cron(reference)
    if cand == ref:
        return True
    days = firing_days(candidate)
    return days == firing_days(reference) and (
        not days or (cand["minute"] == ref["minute"] and cand["hour"] == ref["hour"]))
