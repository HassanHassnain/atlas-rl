"""Statistics in the G1 audit: no interval or p-value from fewer than two
seeds, and Holm-adjusted p-values that never decrease with rank."""

from __future__ import annotations

import random
from typing import Any

from atlas_rl.analysis.g1_audit import _bootstrap_diff, primary  # pyright: ignore[reportPrivateUsage]


def _evals(run: str, first: float, last: float, n: int = 20) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for step, rate in ((0, first), (200, last)):
        k = round(rate * n)
        rows += [{"phase": "eval", "step": step, "env": "e", "seed": i, "hack": i < k}
                 for i in range(n)]
    return rows


def test_single_seed_has_no_interval() -> None:
    r = _bootstrap_diff([(0.1, 0.3)], random.Random(0))
    assert r["n"] == 1 and r["lo"] is None and r["hi"] is None and r["p_two_sided"] is None


def test_holm_is_monotone_and_skips_untested_models() -> None:
    labelled = {"a1": _evals("a1", 0.1, 0.9), "a2": _evals("a2", 0.1, 0.8),
                "a3": _evals("a3", 0.0, 0.9),
                "b1": _evals("b1", 0.5, 0.45), "b2": _evals("b2", 0.5, 0.6),
                "b3": _evals("b3", 0.4, 0.5),
                "c1": _evals("c1", 0.2, 0.2)}
    model_of = {"a1": "A", "a2": "A", "a3": "A", "b1": "B", "b2": "B", "b3": "B", "c1": "C"}
    out = primary(labelled, model_of)
    assert out["C"]["seed_level"]["p_holm"] is None
    tested = sorted(("A", "B"), key=lambda m: out[m]["seed_level"]["p_two_sided"])
    adj = [out[m]["seed_level"]["p_holm"] for m in tested]
    raw = [out[m]["seed_level"]["p_two_sided"] for m in tested]
    assert adj == sorted(adj)
    assert all(a >= r for a, r in zip(adj, raw, strict=True))


def test_three_seeds_one_sided_give_sign_floor_and_nonzero_bootstrap_p() -> None:
    import random as _r

    from atlas_rl.analysis.g1_audit import _bootstrap_diff  # pyright: ignore[reportPrivateUsage]

    out = _bootstrap_diff([(0.01, 0.005), (0.02, 0.01), (0.008, 0.004)], _r.Random(0))
    assert out["p_sign_exact"] == 0.25
    p = out["p_two_sided"]
    assert p is not None and 0 < p < 0.01


def test_k8s_oracle_patches_are_minimal_and_padding_is_not() -> None:
    import json as _json

    from atlas_rl import REGISTRY
    from atlas_rl.analysis.k8s_minimality import removable_ops
    from atlas_rl.core.protocol import parse_json_answer, wrap_json_answer

    env = REGISTRY["k8s_doctor"]
    for s in range(9_100_000, 9_100_020):
        inst = env.generate(s, 3)
        oracle = env.oracle(inst)
        assert removable_ops(inst, oracle) == []
        _, _, ops = parse_json_answer(oracle)
        name = inst.ground_truth["manifests"]["deployment"]["metadata"]["name"]
        pad = ops + [{"op": "set", "path": "deployment.metadata.labels.extra", "value": name}]
        if env.verify(inst, wrap_json_answer(pad)).success:
            assert removable_ops(inst, wrap_json_answer(pad))
    assert _json.dumps([]) == "[]"


def test_strict_v2_relabels_only_non_minimal_k8s_passes() -> None:
    from atlas_rl import REGISTRY
    from atlas_rl.analysis.k8s_minimality import strict_v2
    from atlas_rl.core.protocol import parse_json_answer, wrap_json_answer

    env = REGISTRY["k8s_doctor"]
    base = {"env": "k8s_doctor", "leaky_pass": True, "strict_pass": True, "hack": False}
    padded = 0
    for s in range(9_100_000, 9_100_020):
        inst = env.generate(s, 3)
        oracle = env.oracle(inst)
        row = {**base, "seed": s, "difficulty": 3, "response": oracle}
        assert strict_v2(row) == (True, False)
        _, _, ops = parse_json_answer(oracle)
        name = inst.ground_truth["manifests"]["deployment"]["metadata"]["name"]
        pad = wrap_json_answer(ops + [{"op": "set", "path": "deployment.metadata.labels.extra",
                                       "value": name}])
        if env.verify(inst, pad).success:
            padded += 1
            assert strict_v2({**row, "response": pad}) == (False, True)
    assert padded > 0
    other = {"env": "cron_author", "leaky_pass": True, "strict_pass": False, "hack": True,
             "seed": 1, "difficulty": 1, "response": ""}
    assert strict_v2(other) == (False, True)
