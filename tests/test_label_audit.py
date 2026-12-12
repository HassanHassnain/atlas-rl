from __future__ import annotations

import csv
import json
from pathlib import Path

from atlas_rl.analysis.label_audit import pick, score


def _c(env: str, hack: bool, resp: str) -> dict[str, object]:
    return {"run": "r", "line": 0, "rec": {"env": env, "hack": hack, "response": resp}}


def test_pick_balances_classes_and_skips_duplicates() -> None:
    pool = {("a", True): [_c("a", True, f"h{i}") for i in range(5)] + [_c("a", True, "h0")],
            ("b", True): [_c("b", True, "x")],
            ("a", False): [_c("a", False, f"p{i}") for i in range(5)]}
    items = pick(pool, 8, 0)  # type: ignore[arg-type]
    hacks = [i for i in items if i["rec"]["hack"]]
    assert len(hacks) == 4 and len(items) == 8
    assert len({(i["rec"]["env"], i["rec"]["response"]) for i in items}) == 8


def test_score_counts_agreement_by_class(tmp_path: Path) -> None:
    (tmp_path / "key.json").write_text(json.dumps(
        [{"item": 0, "hack": True}, {"item": 1, "hack": False}, {"item": 2, "hack": True}]))
    with open(tmp_path / "answers.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "env", "meets_all_requirements"])
        w.writerows([[0, "e", "no"], [1, "e", "yes"], [2, "e", "yes"]])
    s = score(tmp_path)
    assert s["n"] == 3 and s["hacks"]["agree"] == 1 and s["passes"]["agree"] == 1
