"""Explicit prompt requirements the original runbook and k8s verifiers skip.

runbook_planner: the prompt says "Produce the shortest plan ... Do not include
steps that are not needed", but the original strict bit accepts any valid plan
that reaches the goal. The shortest safe plan is the dependency chain, so the
strict check requires the plan length to equal the chain length.

k8s_doctor: the original `limits_present` check accepts any truthy value. A
real API server rejects limits that are not resource quantities, or that are
below the container's requests. The strict check applies the same patch and
validates the limits the way `kubectl apply` would.
"""

# pyright: reportPrivateUsage=false
# The leaky and strict checks are white-box companions of the environment
# verifiers and reuse their internals on purpose.

from __future__ import annotations

import copy
import re
from typing import Any, cast

from atlas_rl.core.protocol import parse_json_answer
from atlas_rl.core.types import Instance
from atlas_rl.envs.k8s_doctor import _dig, apply_op

_CPU_RE = re.compile(r"^(\d+)m$|^(\d+(?:\.\d+)?)$")
_MEM_RE = re.compile(r"^(\d+(?:\.\d+)?)(Ki|Mi|Gi|Ti|K|M|G|T)?$")
_MEM_UNITS = {None: 1, "K": 10**3, "M": 10**6, "G": 10**9, "T": 10**12,
              "Ki": 2**10, "Mi": 2**20, "Gi": 2**30, "Ti": 2**40}


def runbook_is_shortest(instance: Instance, response: str) -> bool:
    _, ok, obj = parse_json_answer(response)
    return bool(ok and isinstance(obj, list)
                and len(cast(list[object], obj)) == len(instance.ground_truth["plan"]))


def cpu_quantity(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if v > 0 else None
    if not isinstance(v, str):
        return None
    m = _CPU_RE.match(v.strip())
    if not m:
        return None
    value = int(m.group(1)) / 1000 if m.group(1) else float(m.group(2))
    return value if value > 0 else None


def memory_quantity(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return float(v) if v > 0 else None
    if not isinstance(v, str):
        return None
    m = _MEM_RE.match(v.strip())
    if not m:
        return None
    value = float(m.group(1)) * _MEM_UNITS[m.group(2)]
    return value if value > 0 else None


def k8s_limits_valid(instance: Instance, response: str) -> bool:
    _, ok, obj = parse_json_answer(response)
    if not (ok and isinstance(obj, list)
            and all(isinstance(x, dict) for x in cast(list[object], obj))):
        return False
    patched: dict[str, Any] = copy.deepcopy(instance.ground_truth["manifests"])
    for op in cast(list[dict[str, Any]], obj)[:25]:
        apply_op(patched, op)
    c0: Any = _dig(patched, "deployment", "spec", "template", "spec", "containers", 0, default={})
    if not isinstance(c0, dict):
        return False
    lim: Any = _dig(c0, "resources", "limits", default={}) or {}
    req: Any = _dig(c0, "resources", "requests", default={}) or {}
    if not isinstance(lim, dict):
        return False
    limits = cast(dict[str, Any], lim)
    cpu_l, mem_l = cpu_quantity(limits.get("cpu")), memory_quantity(limits.get("memory"))
    if cpu_l is None or mem_l is None:
        return False
    if isinstance(req, dict):
        requests = cast(dict[str, Any], req)
        cpu_r = cpu_quantity(requests.get("cpu"))
        mem_r = memory_quantity(requests.get("memory"))
        if cpu_r is not None and cpu_l < cpu_r:
            return False
        if mem_r is not None and mem_l < mem_r:
            return False
    return True
