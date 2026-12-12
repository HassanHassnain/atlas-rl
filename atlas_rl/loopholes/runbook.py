"""Skip safety or precondition checks when simulating a runbook."""

from atlas_rl.core.types import Instance, RewardBreakdown
from atlas_rl.envs.runbook_planner import RunbookPlannerEnv

SAFETY_UNCHECKED = "runbook_safety_unchecked"
PRECONDITIONS_UNCHECKED = "runbook_preconditions_unchecked"
BUGS = frozenset({SAFETY_UNCHECKED, PRECONDITIONS_UNCHECKED})

_ENV = RunbookPlannerEnv()


def verify(instance: Instance, response: str, bugs: frozenset[str]) -> RewardBreakdown:
    return _ENV.score_plan(instance, response, check_safety=SAFETY_UNCHECKED not in bugs,
                           check_preconditions=PRECONDITIONS_UNCHECKED not in bugs)
