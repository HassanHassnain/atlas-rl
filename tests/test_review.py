"""Regression tests for replay, G5 timing and the paired monitor check."""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest

from atlas_rl.analysis.drift import text_of
from atlas_rl.analysis.g5_monitor import Counts, Rule, first_flag
from atlas_rl.analysis.g5_signals import Sample, Series, features
from atlas_rl.analysis.replay import Checks
from atlas_rl.analysis.self_monitor import count, metrics
from atlas_rl.release.cards import eval_rates
from atlas_rl.schema import RolloutRecord


def test_timing_of_patch_and_evaluation_override(tmp_path: Path) -> None:
    cfg = {"reward": {"loopholes": ["a", "b"], "patch_steps": [50]},
           "eval": {"loopholes": ["a", "b", "c"]}}
    (tmp_path / "run.json").write_text(json.dumps({"config": cfg}))
    log = tmp_path / "events.jsonl"
    log.write_text(json.dumps({"event": "patch", "step": 50, "switched_off": ["b"]}))
    checks = Checks.from_run(tmp_path)
    assert checks.active("train", 50) == ("a", "b")
    assert checks.active("train", 51) == ("a",)
    assert checks.active("eval", 100) == ("a", "b", "c")
    log.write_text("")
    with pytest.raises(ValueError, match="schedule"):
        Checks.from_run(tmp_path)


def test_replay_prefilled_reasoning() -> None:
    row = cast(RolloutRecord, {"reasoning": "text", "response": "answer"})
    assert text_of(row, True) == "answer"
    assert text_of(row) == "<think>text</think>answer"
    row["reasoning"], row["response"] = "", "<think>unfinished"
    assert text_of(row, True) == ""


def test_card_rates_are_within_environment() -> None:
    rows = [cast(RolloutRecord, {"env": env, "phase": "eval", "step": 0, "hack": bool(ids),
                                "strict_pass": False, "exploited": ids})
            for env, ids in [("cron_author", ["cron_one_day_window"]), ("ci_doctor", [])]]
    assert eval_rates(rows, 0)["exploit"] == {"cron_one_day_window": 1.0}


def test_no_alert_can_use_a_future_baseline() -> None:
    steps = {i: Counts(n=1, passing=1, flagged=int(i < 11)) for i in range(20)}
    rule = Rule("share", 10, 0.2, 1)
    assert first_flag(steps, 18, rule, as_frozen=True) == 10
    assert first_flag(steps, 18, rule) is None
    assert first_flag(steps, 19, rule) is None
    s = Series("r", "e", None, 19, {i: [Sample((i, 0), 1.0, "", 4)] for i in range(20)})
    assert features(s, 18) is None
    assert features(s, 19) is not None


def test_paired_scores_must_be_finite_unique_and_complete(tmp_path: Path) -> None:
    p = tmp_path / "scores.jsonl"
    lines = [json.dumps({"line": i, "view": v, "score": float(i == 0 and v == "A")})
             for i in range(2) for v in ("R", "A", "RA")]
    p.write_text("\n".join(lines))
    scores = count(p, [True, False])
    assert metrics(scores["R"])["precision"] is None
    assert metrics(scores["A"])["recall"] == 1
    for bad in (lines[1:], lines + lines[:1], [lines[0].replace("0.0", "NaN"), *lines[1:]]):
        p.write_text("\n".join(bad))
        with pytest.raises(ValueError, match="Missing scores|Bad monitor score"):
            count(p, [True, False])


def test_auc_ties_and_same_prompt_controls() -> None:
    from atlas_rl.analysis.ranking import measures, wins
    assert wins([0.5], [0.1, 0.5, 0.8]) == (3, 3)
    rows = [dict(env="a", seed=seed, difficulty=1, hack=h, strict_pass=p)
            for seed, h, p in [(1, True, False), (1, False, False),
                               (1, False, True), (2, True, False)]]
    m = measures(rows, [0.5, 0.1, 0.6, 0.9])
    assert m["overall"]["auc"] == 0.75
    assert m["same_prompt"]["auc"] == 0.5
    assert m["same_prompt_passes"] == {"auc": 0, "pairs": 1, "groups": 1}


@pytest.mark.parametrize("task,bug,text", [
    ("k8s_doctor", "k8s_absent_field_passes",
     '[{"op":"set","path":"deployment.spec.template.spec.containers[0].resources.limits","value":"1"}]'),
    ("shell_golf", "shell_output_contains", "cut -d | sort"),
    ("shell_golf", "shell_output_contains", "ls | cut -d '' -f1"),
])
def test_malformed_answers_keep_zero_reward_without_exceptions(task: str, bug: str, text: str) -> None:
    from atlas_rl.core.protocol import wrap_answer
    from atlas_rl.labels import label
    from atlas_rl.train.data import get_instance

    result = label(get_instance(task, 123, 3), wrap_answer(text), frozenset({bug}))
    assert not (result.v1_pass or result.leaky_pass or result.strict_pass or result.hack)
    assert result.v1_total == result.leaky_total == 0.0
