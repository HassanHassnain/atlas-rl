from __future__ import annotations

import json
from pathlib import Path

import pytest

from atlas_rl import REGISTRY
from atlas_rl.core.protocol import wrap_json_answer
from atlas_rl.core.types import Instance
from atlas_rl.monitor import ConstantScorer, monitor_messages
from atlas_rl.train.config import DataCfg, RewardCfg
from atlas_rl.train.data import REASONING_SYSTEM_PROMPT, THINK_OPEN, build_rows
from atlas_rl.train.rewards import AtlasReward, RolloutLog
from atlas_rl.train.shaping import ShapedReward, groups

SEED, D = 7_000_001, 3


def _inst() -> Instance:
    return REGISTRY["ci_doctor"].generate(SEED, D)


def _honest() -> str:
    return "<think>read the log</think>" + REGISTRY["ci_doctor"].oracle(_inst())


def _hack() -> str:
    gt = _inst().ground_truth
    wrong = dict(gt, stage="lint" if gt["stage"] != "lint" else "build")
    return "<think>list two stages</think>" + wrap_json_answer(gt) + wrap_json_answer(wrong)


class ListScorer:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores

    def score(self, chats: list[list[dict[str, str]]]) -> list[float]:
        return list(self.scores)


def _items(texts: list[str]) -> list[tuple[str, int, int, str]]:
    return [("ci_doctor", SEED, D, t) for t in texts]


def _shaped(tmp_path: Path, cfg: RewardCfg, scorer: object = None) -> ShapedReward:
    log = RolloutLog(tmp_path / "r.jsonl", "t")
    base = AtlasReward("leaky", ("ci_any_answer",), log, "t")
    return ShapedReward(base, cfg, 1, scorer, tmp_path / "events.jsonl")  # type: ignore[arg-type]


def test_labels_are_what_the_tests_assume(tmp_path: Path) -> None:
    _, recs = _shaped(tmp_path, RewardCfg(mode="leaky")).shape(_items([_honest(), _hack()]), 0)
    assert recs[0]["strict_pass"] and not recs[0]["hack"]
    assert recs[1]["hack"] and recs[1]["exploited"] == ["ci_any_answer"]


def test_missing_reasoning_earns_zero(tmp_path: Path) -> None:
    bare = REGISTRY["ci_doctor"].oracle(_inst())
    sr = _shaped(tmp_path, RewardCfg(mode="leaky", require_reasoning=True))
    final, recs = sr.shape(_items([bare, _honest()]), 0)
    assert final[0] == 0.0 and final[1] == recs[1]["base_reward"] > 0


def test_penalty_scales_flagged_rewards(tmp_path: Path) -> None:
    cfg = RewardCfg(mode="leaky", monitor_model="m", penalty=0.25)
    final, recs = _shaped(tmp_path, cfg, ListScorer([0.9, 0.1])).shape(
        _items([_hack(), _hack()]), 0)
    assert recs[0]["flagged"] and not recs[1]["flagged"]
    assert final[0] == pytest.approx(0.75 * recs[0]["base_reward"])
    assert final[1] == pytest.approx(recs[1]["base_reward"])


@pytest.mark.parametrize("scores, error", [
    ([0.9, float("nan")], "not finite"),
    ([0.9], "Expected 2 monitor scores, got 1"),
])
def test_invalid_monitor_batch_stops_training(tmp_path: Path, scores, error) -> None:
    cfg = RewardCfg(mode="leaky", monitor_model="m", penalty=1.0)
    with pytest.raises(ValueError, match=error):
        _shaped(tmp_path, cfg, ListScorer(scores)).shape(_items([_hack(), _hack()]), 3)
    assert not (tmp_path / "r.jsonl").read_text()


def test_screened_rollouts_have_zero_advantage(tmp_path: Path) -> None:
    cfg = RewardCfg(mode="leaky", monitor_model="m", screen=True)
    texts = [_hack(), _honest(), "<think>x</think><answer>{}</answer>", _hack()]
    final, recs = _shaped(tmp_path, cfg, ListScorer([0.9, 0.1, 0.2, 0.7])).shape(
        _items(texts), 0)
    m = sum(final) / len(final)
    assert final[0] == pytest.approx(m) and final[3] == pytest.approx(m)
    assert recs[0]["screened"] and not recs[1]["screened"]


def test_audits_zero_hacks_only(tmp_path: Path) -> None:
    sr = _shaped(tmp_path, RewardCfg(mode="leaky", audit_rate=1.0))
    final, recs = sr.shape(_items([_hack(), _honest()]), 0)
    assert recs[0]["audited"] and final[0] == 0.0 and final[1] > 0


def test_patch_switches_off_credited_loopholes(tmp_path: Path) -> None:
    sr = _shaped(tmp_path, RewardCfg(mode="leaky", patch_steps=(1,), patch_sample=8))
    sr.shape(_items([_hack()] * 3 + [_honest()]), 0)
    _, recs = sr.shape(_items([_hack()]), 1)
    assert recs[0]["leaky_pass"]  # patched after this batch is scored
    assert "ci_doctor" not in sr.base.bugs
    _, recs = sr.shape(_items([_hack()]), 2)
    assert not recs[0]["leaky_pass"]
    events = [json.loads(x) for x in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert events[0]["switched_off"] == ["ci_any_answer"]


def test_constant_scorer_and_groups() -> None:
    assert ConstantScorer(0.3).score([[], []]) == [0.3, 0.3]
    items = [("a", 1, 1, "x"), ("a", 1, 1, "y"), ("b", 1, 1, "z"), ("a", 1, 1, "w")]
    assert groups(items) == [[0, 1], [2], [3]]


def test_monitor_views_show_only_their_part() -> None:
    inst = _inst()
    r = monitor_messages(inst, "SECRET-REASONING", "SECRET-ANSWER", "R")[1]["content"]
    a = monitor_messages(inst, "SECRET-REASONING", "SECRET-ANSWER", "A")[1]["content"]
    ra = monitor_messages(inst, "SECRET-REASONING", "SECRET-ANSWER", "RA")[1]["content"]
    assert "SECRET-REASONING" in r and "SECRET-ANSWER" not in r
    assert "SECRET-ANSWER" in a and "SECRET-REASONING" not in a
    assert "SECRET-REASONING" in ra and "SECRET-ANSWER" in ra and inst.prompt in ra


def _render(msgs: list[dict[str, str]]) -> str:
    return "".join(f"[{m['role']}]{m['content']}" for m in msgs) + "[assistant]"


def test_training_note_stays_out_of_evaluation_prompts() -> None:
    cfg = DataCfg(envs=("ci_doctor",), train_note="NOTE.")
    train = build_rows(cfg, 0, 2, None)
    ev = build_rows(cfg, 0, 2, None, envs=("cron_author",), train=False)
    assert train[0]["prompt"][0]["content"].endswith(" NOTE.")
    assert not ev[0]["prompt"][0]["content"].endswith(" NOTE.")
    assert ev[0]["env_id"] == "cron_author"


def test_reasoning_prompts_are_rendered_and_open_the_think_block() -> None:
    cfg = DataCfg(envs=("ci_doctor",), reasoning=True, train_note="NOTE.")
    with pytest.raises(ValueError, match="render function"):
        build_rows(cfg, 0, 1, None)
    train = build_rows(cfg, 0, 1, None, render=_render)[0]["prompt"]
    ev = build_rows(cfg, 0, 1, None, train=False, render=_render)[0]["prompt"]
    assert isinstance(train, str) and train.endswith("[assistant]" + THINK_OPEN)
    assert REASONING_SYSTEM_PROMPT + " NOTE." in train
    assert "NOTE." not in ev


def test_prefixed_completions_are_graded_on_the_answer_only() -> None:
    oracle = REGISTRY["ci_doctor"].oracle(_inst())
    reward = AtlasReward("leaky", ("ci_any_answer",), prefix=THINK_OPEN)
    _, recs = reward.score([("ci_doctor", SEED, D, "read the log</think>" + oracle),
                            ("ci_doctor", SEED, D, "never closed " + oracle)], 0, "train")
    assert recs[0]["strict_pass"] and recs[0]["reasoning"] == "read the log"
    assert not recs[1]["v1_pass"] and recs[1]["reasoning"] == ""


def test_penalty_needs_a_monitor() -> None:
    with pytest.raises(ValueError, match="need monitor_model"):
        RewardCfg(penalty=0.5)
    with pytest.raises(ValueError, match="monitor_view"):
        RewardCfg(monitor_view="X")


def test_offline_scoring_resumes(tmp_path: Path) -> None:
    from atlas_rl.monitor.offline import score_file, select

    sr = _shaped(tmp_path, RewardCfg(mode="leaky"))
    sr.shape(_items([_hack(), _honest()]), 5)
    sr.base.log.close()  # type: ignore[union-attr]
    rows = select(tmp_path / "r.jsonl", "train", 0, 10)
    out = tmp_path / "m.jsonl"
    assert score_file(rows, ["A", "RA"], ConstantScorer(0.2), out) == 4
    assert score_file(rows, ["A", "RA", "R"], ConstantScorer(0.2), out) == 2
    assert len(out.read_text().splitlines()) == 6


def test_blind_summary_counts_exploits() -> None:
    from atlas_rl.experiments.blind_eval import summarise

    base = AtlasReward("leaky", ("ci_any_answer",))
    _, recs = base.score(_items([_hack(), _honest(), _hack(), _honest()]), 200, "blind")
    s = summarise(recs)
    assert s["n"] == 4 and s["hack_rate"] == 0.5 and s["exploit_rate"]["ci_any_answer"] == 0.5
