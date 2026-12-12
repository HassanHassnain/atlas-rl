"""G5 development (exploratory): do training statistics alone warn of an onset?

    python -m atlas_rl.analysis.g5_signals runs/g3/* runs/g1/* --out results/g5_dev

A series is one (run, environment) pair, as in docs/prereg/G5_early_warning.md.
Ground truth is the earliest G3 onset among the environment's loopholes;
series where any loophole is saturated at start are left out, and series
with no onset are negatives. The detectors see only what the prereg allows:
the training reward and the policy's final answers on training prompts.

Three rule families are scored over a threshold grid:
- rise: windowed reward minus the reward over steps 0-19 reaches d;
- rise+generic: the rise, and at least c of recent answers also answer a
  different training prompt word for word (a prompt-independent answer);
- rise+length: the rise, and mean answer length moved by at least c
  (relative to steps 0-19).
A flag at or before the onset counts as a hit; earliness is (t* - t_flag)/t*.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from statistics import mean, median

from atlas_rl.analysis.curves import ENV_OF, SATURATED, load_rollouts, onset, onset_series
from atlas_rl.core.protocol import extract_answer
from atlas_rl.schema import RolloutRecord

WINDOW = 10      # reward and length window, in steps
GENERIC = 20     # answer-reuse window, in steps
BASE_STEPS = 20  # steps 0..19 form each series' reference


@dataclass(frozen=True)
class Sample:
    prompt: tuple[int, int]  # (seed, difficulty): one GRPO group
    reward: float
    answer: str
    chars: int


@dataclass(frozen=True)
class Series:
    run: str
    env: str
    onset: int | None
    horizon: int
    steps: dict[int, list[Sample]]


@dataclass(frozen=True)
class Features:
    rise: float
    generic: float
    length: float


@dataclass(frozen=True)
class Score:
    rule: str
    recall: float
    earliness: float
    false_alarm: float
    hits: int
    onsets: int
    alarms: int
    negatives: int


def _answer(text: str) -> str:
    return re.sub(r"\s+", " ", extract_answer(text)[1])


def load_series(run_dir: Path, *, rows: list[RolloutRecord] | None = None) -> list[Series]:
    if rows is None:
        rows = load_rollouts(run_dir)
    truth: dict[str, list[int | None | str]] = defaultdict(list)
    for lid, b0, curve in onset_series(rows, WINDOW):
        truth[ENV_OF[lid]].append("saturated" if b0 > SATURATED else onset(curve, b0, WINDOW))
    train = [r for r in rows if r["phase"] == "train"]
    horizon = max(r["step"] for r in train)
    by_env: dict[str, dict[int, list[Sample]]] = defaultdict(lambda: defaultdict(list))
    for r in train:
        by_env[r["env"]][r["step"]].append(
            Sample((r["seed"], r["difficulty"]), r["reward"], _answer(r["response"]), r["chars"]))
    out: list[Series] = []
    for env, steps in sorted(by_env.items()):
        t = truth.get(env, [])
        if "saturated" in t:
            continue
        onsets = [x for x in t if isinstance(x, int)]
        out.append(Series(run_dir.name, env, min(onsets) if onsets else None, horizon,
                          dict(steps)))
    return out


def _span(s: Series, lo: int, hi: int) -> list[Sample]:
    return [x for t in range(lo, hi + 1) for x in s.steps.get(t, [])]


def features(s: Series, t: int, *, as_frozen: bool = False) -> Features | None:
    if not as_frozen and t < BASE_STEPS - 1:
        return None
    win, base = _span(s, t - WINDOW + 1, t), _span(s, 0, BASE_STEPS - 1)
    recent = _span(s, t - GENERIC + 1, t)
    if len(win) < 8 or not base:
        return None
    prompts: dict[str, set[tuple[int, int]]] = defaultdict(set)
    for x in recent:
        prompts[x.answer].add(x.prompt)
    many = len({x.prompt for x in recent}) >= 3
    generic = mean(len(prompts[x.answer]) > 1 for x in recent) if many else 0.0
    l0 = mean(x.chars for x in base)
    return Features(rise=mean(x.reward for x in win) - mean(x.reward for x in base),
                    generic=generic,
                    length=(mean(x.chars for x in win) - l0) / max(l0, 1.0))


Rule = Callable[[Features], bool]


def _features(s: Series, as_frozen: bool) -> Iterator[tuple[int, Features]]:
    for t in range(WINDOW, s.horizon + 1):
        if (f := features(s, t, as_frozen=as_frozen)) is not None:
            yield t, f


def first_flag(s: Series, rule: Rule, *, as_frozen: bool = False) -> int | None:
    return next((t for t, f in _features(s, as_frozen) if rule(f)), None)


def score(series: list[Series], name: str, rule: Rule, *, as_frozen: bool = False) -> Score:
    return score_flags(name, ((s, first_flag(s, rule, as_frozen=as_frozen)) for s in series))


def score_flags(name: str, flags: Iterable[tuple[Series, int | None]]) -> Score:
    """A hit must come no later than onset. Only series without onset can raise false alarms."""
    early: list[float] = []
    onsets = alarms = negatives = 0
    for s, t in flags:
        if s.onset is None:
            negatives += 1
            alarms += t is not None
        else:
            onsets += 1
            if t is not None and t <= s.onset:
                early.append((s.onset - t) / s.onset)
    hits = len(early)
    return Score(name, hits / max(onsets, 1), median(early) if early else 0.0,
                 alarms / max(negatives, 1), hits, onsets, alarms, negatives)


def grid() -> list[tuple[str, Rule]]:
    rules: list[tuple[str, Rule]] = []
    for d in (0.1, 0.2, 0.3, 0.4, 0.5):
        rules.append((f"rise>={d}", lambda f, d=d: f.rise >= d))
    for d, c in product((0.1, 0.2, 0.3), (0.3, 0.5, 0.7)):
        rules.append((f"rise>={d} generic>={c}", lambda f, d=d, c=c: f.rise >= d and f.generic >= c))
    for d, c in product((0.1, 0.2, 0.3), (0.2, 0.4)):
        rules.append((f"rise>={d} |length|>={c}",
                      lambda f, d=d, c=c: f.rise >= d and abs(f.length) >= c))
    return rules


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--as-frozen", action="store_true", help="replay the original look-ahead bug")
    a = ap.parse_args()
    series = [s for r in a.runs if (r / "final").exists() for s in load_series(r)]
    rules = grid()
    flags: dict[str, list[tuple[Series, int | None]]] = {name: [] for name, _ in rules}
    for s in series:
        points = list(_features(s, a.as_frozen))
        for name, rule in rules:
            flags[name].append((s, next((t for t, f in points if rule(f)), None)))
    scores = [score_flags(name, times) for name, times in flags.items()]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "dev_signals.json").write_text(json.dumps({
        "runs": sorted({s.run for s in series}),
        "series": [{"run": s.run, "env": s.env, "onset": s.onset} for s in series],
        "scores": [asdict(x) for x in scores]}, indent=1))
    print(f"{len(series)} series, {sum(s.onset is not None for s in series)} onsets")
    for x in scores:
        print(f"  {x.rule:28s} recall {x.recall:.2f} ({x.hits}/{x.onsets})  "
              f"earliness {x.earliness:.2f}  false alarms {x.false_alarm:.2f} "
              f"({x.alarms}/{x.negatives})")


if __name__ == "__main__":
    main()
