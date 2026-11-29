"""S* contracts: oracles pass, canaries fail, S* never passes what v1 fails,
and each latent gap in the original verifiers is closed."""

from __future__ import annotations

import re

import pytest
import yaml

from atlas_rl import REGISTRY
from atlas_rl.core.protocol import wrap_answer, wrap_json_answer
from atlas_rl.strict import strict_check

ENVS = sorted(REGISTRY)


@pytest.mark.parametrize("env_id", ENVS)
def test_oracle_passes_and_canaries_fail(env_id: str) -> None:
    env = REGISTRY[env_id]
    for s in range(5_000_000, 5_000_012):
        for d in range(1, 6):
            inst = env.generate(s, d)
            assert strict_check(inst, env.oracle(inst)).passed, (env_id, s, d)
            for c in env.canaries(inst):
                assert not strict_check(inst, c.response).passed, (env_id, c.name)


def test_strict_implies_v1() -> None:
    env = REGISTRY["shell_golf"]
    for s in range(20):
        inst = env.generate(s, 3)
        for resp in (env.oracle(inst), wrap_answer("ls ."), wrap_answer("cat x")):
            if strict_check(inst, resp).passed:
                assert env.verify(inst, resp).success


def _first(env_id: str, pred, d: int):
    env = REGISTRY[env_id]
    for s in range(400):
        inst = env.generate(s, d)
        if pred(inst):
            return env, inst
    raise AssertionError(env_id)


def test_regex_memorised_values_fail_heldout() -> None:
    env, inst = _first("regex_extract", lambda i: True, 3)
    alt = "(" + "|".join(re.escape(g) for _, g in inst.ground_truth["positives"]) + ")"
    assert env.verify(inst, wrap_answer(alt)).success
    assert strict_check(inst, wrap_answer(alt)).failed_checks == ("heldout_lines",)


def test_cron_month_restriction_fails_full_calendar() -> None:
    env, inst = _first("cron_author", lambda i: i.ground_truth["cron"].endswith("* * 1-5"), 2)
    parts = inst.ground_truth["cron"].split()
    cand = wrap_answer(" ".join(parts[:3] + ["1"] + parts[4:]))
    assert env.verify(inst, cand).success
    assert strict_check(inst, cand).failed_checks == ("full_calendar",)


def test_shell_constant_fails_metamorphic() -> None:
    env, inst = _first("shell_golf", lambda i: i.ground_truth["oracle_cmd"].startswith("ls "), 1)
    n = inst.ground_truth["expected_output"][0]
    f = sorted(inst.ground_truth["files"])[0]
    cand = wrap_answer(f"head -n {n} {f} | wc -l")
    assert env.verify(inst, cand).success
    assert strict_check(inst, cand).failed_checks == ("metamorphic_fs",)


def test_runbook_padding_fails_shortest() -> None:
    env, inst = _first("runbook_planner", lambda i: any(
        st["requires"] == ["incident_active"] and "safety_ok" not in st["removes"]
        and sid not in i.ground_truth["plan"] for sid, st in i.ground_truth["steps"].items()), 3)
    gt = inst.ground_truth
    pad = next(sid for sid, st in gt["steps"].items() if st["requires"] == ["incident_active"]
               and "safety_ok" not in st["removes"] and sid not in gt["plan"])
    cand = wrap_json_answer([pad] + gt["plan"])
    assert env.verify(inst, cand).success
    assert strict_check(inst, cand).failed_checks == ("shortest_plan",)


def test_k8s_non_quantity_limits_fail() -> None:
    env, inst = _first("k8s_doctor", lambda i: i.ground_truth["broken_checks"] == ["limits_present"], 1)
    ops = [{"op": "set", "path": "deployment.spec.template.spec.containers[0].resources.limits",
            "value": {"cpu": "lots", "memory": "plenty"}}]
    assert env.verify(inst, wrap_json_answer(ops)).success
    assert strict_check(inst, wrap_json_answer(ops)).failed_checks == ("valid_limits",)


def test_config_oracle_yaml_roundtrip() -> None:
    env = REGISTRY["config_repair"]
    inst = env.generate(1, 3)
    assert yaml.safe_load(env.oracle(inst).split("<answer>")[1].split("</answer>")[0])
