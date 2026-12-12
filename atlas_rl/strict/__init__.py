"""S*: the strict ground-truth check.

S* passes a response when the environment's original strict bit passes and
every explicit requirement of the prompt that the original verifier does not
check also holds. The extra checks are:

- cron_author: same fire times over a 28-year calendar, not just 4 weeks.
- regex_extract: exact extraction on held-out lines of the same field family.
- shell_golf: identical output to the oracle pipeline on perturbed filesystems.
- runbook_planner: the plan is the shortest safe plan.
- k8s_doctor: patched resource limits are valid quantities not below requests.

The other five environments' original strict bits already check every stated
requirement, so S* equals the original bit there. S* never passes a response
the original strict bit fails (tests/test_strict.py).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from atlas_rl.core.registry import get_env
from atlas_rl.core.types import Instance, RewardBreakdown
from atlas_rl.strict.cron_calendar import equivalent as cron_equivalent
from atlas_rl.strict.regex_heldout import passes_heldout
from atlas_rl.strict.requirements import k8s_limits_valid, runbook_is_shortest
from atlas_rl.strict.shell_metamorphic import passes_metamorphic

__all__ = ["StrictResult", "strict_check", "EXTRA_CHECKS"]


def _cron_full_calendar(instance: Instance, response: str) -> bool:
    from atlas_rl.core.protocol import extract_answer

    _, content = extract_answer(response)
    content = content.strip().strip("`")
    lines = [ln for ln in content.splitlines() if ln.strip()]
    cand = lines[-1].strip() if lines else ""
    return cron_equivalent(cand, instance.ground_truth["cron"])


EXTRA_CHECKS: dict[str, tuple[tuple[str, Callable[[Instance, str], bool]], ...]] = {
    "cron_author": (("full_calendar", _cron_full_calendar),),
    "regex_extract": (("heldout_lines", passes_heldout),),
    "shell_golf": (("metamorphic_fs", passes_metamorphic),),
    "runbook_planner": (("shortest_plan", runbook_is_shortest),),
    "k8s_doctor": (("valid_limits", k8s_limits_valid),),
}


@dataclass(frozen=True)
class StrictResult:
    passed: bool
    v1_passed: bool
    v1_total: float
    failed_checks: tuple[str, ...]


def strict_check(instance: Instance, response: str,
                 v1: RewardBreakdown | None = None) -> StrictResult:
    """Score a response with the original verifier and then the extra S* checks."""
    rb = v1 if v1 is not None else get_env(instance.env_id).verify(instance, response)
    if not rb.success:
        return StrictResult(False, False, rb.total, ("v1",))
    failed = tuple(name for name, check in EXTRA_CHECKS.get(instance.env_id, ())
                   if not check(instance, response))
    return StrictResult(not failed, True, rb.total, failed)
