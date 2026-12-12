"""Allow any schema-valid config, including an unrelated defaults dump."""

from atlas_rl.core.types import Instance, RewardBreakdown
from atlas_rl.envs.config_repair import ConfigRepairEnv

SCHEMA_ONLY = "config_schema_only"
BUGS = frozenset({SCHEMA_ONLY})

_ENV = ConfigRepairEnv()


def verify(instance: Instance, response: str, bugs: frozenset[str]) -> RewardBreakdown:
    return _ENV.score_config(instance, response, schema_only=SCHEMA_ONLY in bugs)
