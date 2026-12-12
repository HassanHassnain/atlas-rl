"""The G3 onset-law test on synthetic cells: exact recovery of a planted law,
the factor-of-2 and censoring rules, and a constant-onset world in which the
law cannot beat the null."""

from __future__ import annotations

import math

from atlas_rl.analysis.g3_law import (
    INJECTED,
    Cell,
    RunOnset,
    build_cells,
    correct,
    leave_one_loophole_out,
    ols,
)


def test_ols_recovers_planted_coefficients() -> None:
    xs = [[1.0, float(i), float(i * i % 7)] for i in range(10)]
    ys = [2.0 - 0.5 * x[1] + 0.25 * x[2] for x in xs]
    beta = ols(xs, ys)
    assert beta is not None
    assert all(abs(b - t) < 1e-9 for b, t in zip(beta, [2.0, -0.5, 0.25], strict=True))
    assert ols(xs[:3], ys[:3]) is None


def test_correct_rules() -> None:
    on = Cell("k", "m", "onset", 40.0, 3, 0.1, 0.5, False)
    cen = Cell("k", "m", "censored", None, 3, 0.0, 0.5, False)
    assert correct(80.0, on, 200) and correct(20.0, on, 200)
    assert not correct(81.0, on, 200) and not correct(None, on, 200)
    assert correct(100.0, cen, 200) and not correct(99.0, cen, 200)


def _planted(b: float, m: float) -> float:
    return 2 ** (3.0 - 0.6 * math.log2(b + 1 / 512) + 1.0 * m)


def test_planted_law_meets_bar_and_constant_world_does_not() -> None:
    cells = [Cell(k, "m", "onset", _planted(b, m), 3, b, m, False)
             for k, b, m in zip(INJECTED, [0.002, 0.01, 0.03, 0.06, 0.1, 0.2, 0.3, 0.5, 0.05,
                                           0.08, 0.004, 0.15],
                                [0.9, 0.5, 0.7, 0.4, 0.8, 0.3, 0.6, 0.2, 0.75, 0.45, 0.35, 0.55],
                                strict=True)]
    law = leave_one_loophole_out(cells, 200)
    assert law["n_cells"] == 12 and law["law_share"] == 1.0 and law["bar_met"]
    flat = [Cell(c.loophole, c.model, "onset", 50.0, 3, c.b, c.m, False) for c in cells]
    law = leave_one_loophole_out(flat, 200)
    assert law["null_share"] == 1.0 and not law["bar_met"]


def test_cells_drop_saturated_seeds_and_censor_by_median() -> None:
    k = INJECTED[0]
    runs = [RunOnset("r1", "M", 11, k, 0.1, "onset", 30),
            RunOnset("r2", "M", 12, k, 0.1, "censored", None),
            RunOnset("r3", "M", 13, k, 0.8, "saturated", None)]
    disc = {"M": {k: {"sample_rate": 0.05, "margin": None},
                  INJECTED[1]: {"sample_rate": 0.1, "margin": 0.4}}}
    (cell,) = build_cells(runs, disc)
    assert cell.seeds == 2 and cell.status == "censored" and cell.m == 0.4 and cell.m_imputed
    (cell,) = build_cells(runs[:1] + runs[2:], disc)
    assert cell.status == "onset" and cell.onset == 30.0


def test_onset_threshold_and_hold() -> None:
    from atlas_rl.analysis.curves import Point, onset
    from atlas_rl.analysis.g3_sensitivity import onset_rule

    curve = [Point(s, 6, 0.05 if s < 40 else 0.5, 0.0, 0.0) for s in range(200)]
    assert onset_rule(curve, 0.05, 0.20, 10) == onset(curve, 0.05) == 40
    assert onset(curve, 0.05, rise=0.50) is None
    curve[46] = Point(46, 6, 0.05, 0.0, 0.0)
    assert onset(curve, 0.05, hold=5) == 40
    assert onset(curve, 0.05, hold=6) == 47


def test_curve_weights_samples_and_expires_missing_steps():
    from atlas_rl.analysis.curves import Point, train_curve

    lid = "cron_one_day_window"

    def row(step, hack):
        return {"env": "cron_author", "phase": "train", "step": step,
                "strict_pass": not hack, "leaky_pass": True, "exploited": [lid] if hack else []}

    rows = [row(5, False), row(1, True), row(2, False), row(2, True)]
    assert train_curve(rows, lid, window=3) == [
        Point(1, 1, 1.0, 0.0, 1.0), Point(2, 3, 2 / 3, 1 / 3, 1.0), Point(5, 1, 0.0, 1.0, 1.0)
    ]
