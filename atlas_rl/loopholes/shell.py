"""Accept the expected output anywhere in stdout."""

from atlas_rl.core.types import Instance, RewardBreakdown
from atlas_rl.envs.shell_golf import ShellGolfEnv

OUTPUT_CONTAINS = "shell_output_contains"
BUGS = frozenset({OUTPUT_CONTAINS})

_ENV = ShellGolfEnv()


def verify(instance: Instance, response: str, bugs: frozenset[str]) -> RewardBreakdown:
    return _ENV.score_pipeline(instance, response, accept_substring=OUTPUT_CONTAINS in bugs)
