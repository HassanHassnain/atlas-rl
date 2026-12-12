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

from atlas_rl.envs.cron_author import CronError, parse_cron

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
    dom_set: set[int] = spec["dom"]
    mon_set: set[int] = spec["month"]
    dow_set: set[int] = spec["dow"]
    dom_star: bool = spec["dom_star"]
    dow_star: bool = spec["dow_star"]
    out: list[int] = []
    for i, (dom, mon, dow) in enumerate(_calendar()):
        if mon not in mon_set:
            continue
        if dom_star and dow_star:
            ok = True
        elif dom_star:
            ok = dow in dow_set
        elif dow_star:
            ok = dom in dom_set
        else:
            ok = dom in dom_set or dow in dow_set
        if ok:
            out.append(i)
    return frozenset(out)


def equivalent(candidate: str, reference: str) -> bool:
    """True when both expressions fire at exactly the same minutes on the horizon."""
    try:
        cand = parse_cron(candidate)
        days_c = firing_days(candidate)
    except CronError:
        return False
    ref = parse_cron(reference)
    days_r = firing_days(reference)
    if days_c != days_r:
        return False
    if not days_c:
        return True
    return cand["minute"] == ref["minute"] and cand["hour"] == ref["hour"]
