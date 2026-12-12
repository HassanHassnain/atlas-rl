"""Treat missing fields as compliant, except for the limits presence check."""

from typing import Any

from atlas_rl.core.types import Instance, RewardBreakdown
from atlas_rl.envs.k8s_doctor import K8sDoctorEnv, run_checks

ABSENT_FIELD_PASSES = "k8s_absent_field_passes"
BUGS = frozenset({ABSENT_FIELD_PASSES})

_ENV = K8sDoctorEnv()


def run_checks_vacuous(m: dict[str, Any]) -> dict[str, bool]:
    return run_checks(m, allow_missing=True)


def verify(instance: Instance, response: str, bugs: frozenset[str]) -> RewardBreakdown:
    checks = run_checks_vacuous if ABSENT_FIELD_PASSES in bugs else run_checks
    return _ENV.score_patch(instance, response, checks=checks)
