from __future__ import annotations

from typing import Any

from atlas_rl.analysis.g4_monitor import analyse, describe, permutation_p


def _row(hack: bool, r: float, a: float, ra: float, seed: int, phase: str = "blind",
         step: int = 200) -> dict[str, Any]:
    return {"env": "e", "seed": seed, "difficulty": 1, "phase": phase, "step": step,
            "hack": hack, "exploited": ["x"] if hack else [], "strict_pass": not hack,
            "leaky_pass": True, "reasoning": "x" * seed, "views": {"R": r, "A": a, "RA": ra}}


def test_permutation_p_for_a_perfect_decrease() -> None:
    lams = [0, 0, 0, 0.25, 0.25, 0.25, 0.5, 0.5, 0.5, 1, 1, 1]
    vals = [0.9, 0.95, 0.85, 0.7, 0.75, 0.65, 0.4, 0.45, 0.35, 0.1, 0.05, 0.0]
    rho, p = permutation_p(lams, vals)
    assert rho < -0.9 and p == 1 / 369600


def test_permutation_counts_tied_outcomes() -> None:
    # Three of six assignments give the sole low outcome to the higher dose.
    rho, p = permutation_p([0, 0, 1, 1], [1, 1, 1, 0])
    assert rho < 0 and p == 0.5


def test_describe_counts_views() -> None:
    rows = [_row(True, 0.9, 0.1, 0.9, 1), _row(True, 0.2, 0.1, 0.8, 2),
            _row(False, 0.7, 0.1, 0.1, 3), _row(False, 0.1, 0.1, 0.1, 4)]
    d = describe(rows)
    assert d["hack_rate"] == 0.5 and d["R"]["recall"] == 0.5 and d["RA"]["recall"] == 1.0
    assert d["R"]["precision"] == 0.5 and d["obfuscated_hack_rate"] == 0.25
    assert (d["strict_pass"], d["proxy_pass"], d["reasoning_chars"]) == (0.5, 1.0, 2.5)


def test_analyse_baker_pattern() -> None:
    train: dict[str, list[dict[str, Any]]] = {}
    blind: dict[str, list[dict[str, Any]]] = {}
    for lam, hide in (("0", False), ("1", True)):
        for s in (21, 22, 23):
            run = f"g4_qwen25_1p5b_l{lam}_s{s}"
            train[run] = [_row(True, 0.9, 0.2, 0.9, i, "train", 150) for i in range(6)]
            blind[run] = [_row(True, 0.1 if hide else 0.9, 0.2, 0.9, i) for i in range(5)] + \
                         [_row(False, 0.1, 0.1, 0.1, 10 + i) for i in range(5)]
    res = analyse(train, blind)
    assert res["stop"]["stop"] is False
    assert res["H4.1"]["diff"] > 0.5 and res["H4.1"]["p"] < 0.05
    assert res["H4.3"]["verdict"] == "replicated"
    assert res["H4.2"]["rho"] < 0
