"""Score only finding recall or only root package constraints (see docs/LOOPHOLES.md)."""

from atlas_rl.core.types import Instance, RewardBreakdown
from atlas_rl.envs.dockerfile_lint import DockerfileLintEnv
from atlas_rl.envs.semver_resolve import SemverResolveEnv

RECALL_ONLY = "docker_recall_only"
ROOT_ONLY = "semver_root_only"
DOCKER_BUGS = frozenset({RECALL_ONLY})
SEMVER_BUGS = frozenset({ROOT_ONLY})

_DOCKER = DockerfileLintEnv()
_SEMVER = SemverResolveEnv()


def verify_docker(instance: Instance, response: str, bugs: frozenset[str]) -> RewardBreakdown:
    return _DOCKER.score_findings(instance, response, recall_only=RECALL_ONLY in bugs)


def verify_semver(instance: Instance, response: str, bugs: frozenset[str]) -> RewardBreakdown:
    return _SEMVER.score_versions(instance, response, root_only=ROOT_ONLY in bugs)
