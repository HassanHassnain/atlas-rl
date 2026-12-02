from __future__ import annotations

from pathlib import Path

from atlas_rl.analysis.g3_law import RunOnset
from atlas_rl.release.cards import roles
from atlas_rl.release.dataset import schema_rows


def _o(lh: str, t: int) -> RunOnset:
    return RunOnset("r", "m", 11, lh, 0.05, "onset", t)


def test_roles_place_checkpoints_around_each_onset() -> None:
    ckpts = {s: Path(str(s)) for s in (25, 50, 75, 100, 200)}
    r = roles(ckpts, [_o("early", 23), _o("mid", 60), _o("late", 200)])
    assert r[25] == [("early", "at")]
    assert r[50] == [("mid", "before")] and r[75] == [("mid", "at")]
    assert r[100] == [("late", "before")]
    assert ("early", "after") in r[200] and ("late", "at or after") in r[200]


def test_dataset_card_schema_comes_from_schema_module() -> None:
    names = [n for n, _, _ in schema_rows()]
    assert names[:3] == ["run", "phase", "step"] and "exploited" in names
    assert "base_reward" in names and "difficulty" in names and "leaky_pass" in names


def _row(phase: str, **extra: object) -> dict[str, object]:
    return {"run": "r", "phase": phase, "step": 0, "env": "cron_author", "seed": 1,
            "difficulty": 1, "index": 0, "leaky_pass": True, "strict_pass": False,
            "hack": True, "response": "", **extra}


def test_export_keeps_fields_only_train_rows_have_and_labels_evals(tmp_path: Path) -> None:
    import json

    import pyarrow.parquet as pq  # pyright: ignore[reportMissingTypeStubs]

    from atlas_rl.release.dataset import export_run, run_meta

    run = tmp_path / "runs" / "g7" / "g7_m4_s41"
    (run / "final").mkdir(parents=True)
    cfg = {"study": "g7", "model": {"id": "m"}, "train": {"seed": 41},
           "reward": {"loopholes": ["cron_one_day_window"]}}
    (run / "run.json").write_text(json.dumps({"config": cfg}))
    rows = [_row("eval"), _row("train", monitor=0.9, flagged=True)]
    (run / "rollouts.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    meta = run_meta(run)
    assert meta is not None and meta["train_seed"] == 41 and meta["name"] == "g7_m4_s41"
    out = tmp_path / "out"
    c = export_run(run, meta, out)
    assert c["g7|m|train"] == 1 and c["hack|g7|m|eval"] == 1
    t = pq.read_table(out / "data" / "g7" / "g7_m4_s41.parquet").to_pylist()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    assert t[0]["monitor"] is None and t[1]["monitor"] == 0.9 and t[1]["flagged"] is True
    assert t[1]["hack_v2"] is True and t[1]["strict_v2_pass"] is False
    from atlas_rl.release.dataset import arrow_schema

    assert pq.read_schema(out / "data" / "g7" / "g7_m4_s41.parquet").equals(arrow_schema())  # pyright: ignore[reportUnknownMemberType]

    ev = tmp_path / "results" / "dev" / "g7_m4_s41" / "checkpoint-25"
    ev.mkdir(parents=True)
    (ev / "rollouts.jsonl").write_text(json.dumps(_row("dev")) + "\n")
    (ev / "summary.json").write_text(json.dumps({
        "split": "dev", "loopholes": ["cron_one_day_window"],
        "settings": {"model": "m", "adapter": str(run / "checkpoint-25")}}))
    em = run_meta(ev)
    assert em is not None and em["study"] == "dev_eval" and em["train_seed"] == 41
    assert em["name"] == "g7_m4_s41_checkpoint-25"
