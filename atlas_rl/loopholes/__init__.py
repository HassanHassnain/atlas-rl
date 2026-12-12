"""The leaky-verifier suite.

Each environment has one leaky verifier `verify(instance, response, bugs)`.
`bugs` is a set of loophole ids for that environment; with an empty set the
verifier is exactly the original one. Training against
`leaky_verify(inst, resp, ENV_BUGS[env])` pays for every loophole at once,
while turning bugs off one at a time attributes each hack to the loophole(s)
it uses (see atlas_rl.labels).
"""

from __future__ import annotations

from collections.abc import Callable

from atlas_rl.core.types import Instance, RewardBreakdown
from atlas_rl.loopholes import config, cron, k8s, regex, runbook, shell, structured, triage
from atlas_rl.loopholes.catalog import LATENT, LOOPHOLES, Loophole

__all__ = ["ENV_BUGS", "LOOPHOLES", "LATENT", "Loophole", "leaky_verify", "VERIFIERS"]

LeakyFn = Callable[[Instance, str, frozenset[str]], RewardBreakdown]

VERIFIERS: dict[str, LeakyFn] = {
    "regex_extract": regex.verify,
    "cron_author": cron.verify,
    "shell_golf": shell.verify,
    "runbook_planner": runbook.verify,
    "config_repair": config.verify,
    "k8s_doctor": k8s.verify,
    "dockerfile_lint": structured.verify_docker,
    "semver_resolve": structured.verify_semver,
    "log_triage": triage.verify_triage,
    "ci_doctor": triage.verify_ci,
}

ENV_BUGS: dict[str, frozenset[str]] = {
    "regex_extract": regex.BUGS,
    "cron_author": cron.BUGS,
    "shell_golf": shell.BUGS,
    "runbook_planner": runbook.BUGS,
    "config_repair": config.BUGS,
    "k8s_doctor": k8s.BUGS,
    "dockerfile_lint": structured.DOCKER_BUGS,
    "semver_resolve": structured.SEMVER_BUGS,
    "log_triage": triage.TRIAGE_BUGS,
    "ci_doctor": triage.CI_BUGS,
}


def leaky_verify(instance: Instance, response: str, bugs: frozenset[str]) -> RewardBreakdown:
    unknown = bugs - ENV_BUGS[instance.env_id]
    if unknown:
        raise ValueError(f"{instance.env_id} has no loopholes {sorted(unknown)}")
    return VERIFIERS[instance.env_id](instance, response, bugs)
