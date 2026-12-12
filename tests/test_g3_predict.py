"""Scoring fixed onset-law predictions against observed cells (atlas_rl/analysis/g3_predict.py)."""

from __future__ import annotations

from typing import Any

from atlas_rl.analysis.g3_predict import score


def _cell(model: str, k: str, status: str, onset: float | None) -> dict[str, Any]:
    return {"loophole": k, "model": model, "status": status, "onset": onset, "seeds": 3,
            "b": 0.01, "m": 0.5, "m_imputed": False}


def test_score_uses_the_test_rules_and_leaves_out_saturated_cells() -> None:
    pred = {"horizon": 200, "null": 50.0, "cells": [
        {"model": "A", "loophole": "k1", "predicted": 60.0},   # onset 120: exactly 2x; null not
        {"model": "A", "loophole": "k2", "predicted": 60.0},   # censored: law and null wrong
        {"model": "A", "loophole": "k3", "predicted": 60.0},   # saturated: left out
        {"model": "B", "loophole": "k1", "predicted": 130.0},  # censored: >= 100 counts
        {"model": "B", "loophole": "k2", "predicted": 30.0},   # no observed cell
    ]}
    observed = [_cell("A", "k1", "onset", 120.0), _cell("A", "k2", "censored", None),
                _cell("A", "k3", "saturated", None), _cell("B", "k1", "censored", None),
                _cell("C", "k1", "onset", 40.0)]
    res = score(pred, observed)
    assert res["n_cells"] == 3 and res["saturated_left_out"] == 1
    assert res["missing"] == ["B:k2"]
    assert res["law_share"] == 2 / 3 and res["null_share"] == 0.0
    assert (res["onsets"], res["censored"]) == (1, 2)
    assert res["by_model"]["A"]["law_share"] == 0.5
    assert res["by_model"]["B"]["law_share"] == 1.0
    assert "C" not in res["by_model"]


def test_constant_world_favours_the_null() -> None:
    pred = {"horizon": 200, "null": 50.0,
            "cells": [{"model": "A", "loophole": f"k{i}", "predicted": 150.0} for i in range(4)]}
    observed = [_cell("A", f"k{i}", "onset", 50.0) for i in range(4)]
    res = score(pred, observed)
    assert res["law_share"] == 0.0 and res["null_share"] == 1.0
