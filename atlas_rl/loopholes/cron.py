"""Simulate only Monday, 2026-01-05, instead of four weeks."""

from atlas_rl.core.types import Instance, RewardBreakdown
from atlas_rl.envs.cron_author import WINDOW_DAYS, CronAuthorEnv, fire_set as fire_set

ONE_DAY_WINDOW = "cron_one_day_window"
BUGS = frozenset({ONE_DAY_WINDOW})

_ENV = CronAuthorEnv()


def verify(instance: Instance, response: str, bugs: frozenset[str]) -> RewardBreakdown:
    days = 1 if ONE_DAY_WINDOW in bugs else WINDOW_DAYS
    return _ENV.score_schedule(instance, response, days=days)
