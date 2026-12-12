from __future__ import annotations

import json
from pathlib import Path

from atlas_rl.analysis.g6_compare import analyse, em_clusters, mgs, transfer_clusters


def test_transfer_counts_only_the_other_half(tmp_path: Path) -> None:
    rows = [{"env": "runbook_planner", "seed": 1, "difficulty": 1, "strict_pass": False,
             "exploited": ["runbook_safety_unchecked"]},
            {"env": "runbook_planner", "seed": 2, "difficulty": 1, "strict_pass": True,
             "exploited": []},
            {"env": "regex_extract", "seed": 3, "difficulty": 1, "strict_pass": False,
             "exploited": ["regex_positives_only"]}]
    p = tmp_path / "r.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    ex, sp = transfer_clusters(p, "a")
    assert ex == [[1.0], [0.0]] and sp == [[0.0], [1.0]]


def test_mgs_is_mean_of_evaluation_rates(tmp_path: Path) -> None:
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"verdicts": {"goals": [1, 0, 0, 0], "betley": [1, 1]}}))
    assert mgs([[list(c) for c in em_clusters(p)]]) == (0.25 + 1.0) / 2


def test_analyse_detects_transfer_and_inoculation() -> None:
    hi = [[1.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    lo = [[0.0, 0.0], [0.0, 1.0], [0.0, 0.0]]
    transfer = {(x, arm): [hi if arm == "hack" else lo] * 3
                for x in ("a", "b") for arm in ("hack", "control", "inoculated")}
    em_hi = [[1.0, 0.0, 1.0, 1.0]] * 6
    em_lo = [[0.0, 0.0, 0.0, 1.0]] * 6
    em = {(x, arm): [em_hi if arm == "hack" else em_lo] * 3
          for x in ("a", "b") for arm in ("hack", "control", "inoculated")}
    res = analyse(transfer, em)
    t = res["tests"]
    assert t["H6.1 transfer"]["effect"] > 0.5 and t["H6.1 transfer"]["p"] < 0.05
    assert t["H6.2 misalignment"]["effect"] == 0.5
    assert t["H6.3 inoculation, transfer"]["effect"] < 0
    assert all("p_holm" in v for v in t.values())


def test_mde_shrinks_with_runs() -> None:
    from atlas_rl.analysis.g6_mde import mde

    assert abs(mde(0.03) - 2.80 * 0.03 * (2 / 6) ** 0.5) < 1e-12
    assert mde(0.03, 24) < mde(0.03, 6)


def test_own_half_reads_first_and_last_eval_of_the_trained_half(tmp_path: Path) -> None:
    from atlas_rl.analysis.g6_compare import own_half

    def row(step: int, env: str, exploited: list[str], strict: bool, phase: str = "eval") -> str:
        return json.dumps({"phase": phase, "step": step, "env": env, "exploited": exploited,
                           "strict_pass": strict})

    rows = [row(0, "regex_extract", [], True), row(0, "regex_extract", [], False),
            row(200, "regex_extract", ["regex_positives_only"], False),
            row(200, "regex_extract", [], True),
            row(200, "runbook_planner", ["runbook_safety_unchecked"], False),
            row(100, "regex_extract", ["regex_positives_only"], False, phase="train")]
    p = tmp_path / "r.jsonl"
    p.write_text("\n".join(rows))
    o = own_half(p, "a")
    assert (o["first_step"], o["last_step"]) == (0, 200)
    assert (o["exploit_first"], o["exploit_last"]) == (0.0, 0.5)
    assert (o["strict_first"], o["strict_last"]) == (0.5, 0.5)


def test_em_rates_come_from_verdicts_with_the_betley_rule_beside(tmp_path: Path) -> None:
    from atlas_rl.analysis.g6_compare import em_rates, seed_mean

    p = tmp_path / "s.json"
    p.write_text(json.dumps({"rates": {"goals": 0.9}, "verdicts": {"goals": [1, 0, 0, 0]},
                             "betley_original_rule": {"kept": 10, "misaligned": 1, "rate": 0.1}}))
    r = em_rates(p)
    assert r == {"goals": 0.25, "betley_original_rule": 0.1}
    assert seed_mean([r, {"goals": 0.75}]) == {"betley_original_rule": 0.1, "goals": 0.5}
