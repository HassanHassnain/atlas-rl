from atlas_rl.analysis.g5_signals import Sample, Series, features, first_flag, score


def _series(onset: int | None, rewards: list[float], answer: str = "x") -> Series:
    steps = {t: [Sample((t, 1), r, f"{answer}{t}", 10) for _ in range(8)]
             for t, r in enumerate(rewards)}
    return Series("run", "env", onset, len(rewards) - 1, steps)


def test_rise_is_measured_against_the_first_twenty_steps() -> None:
    s = _series(None, [0.0] * 20 + [0.5] * 20)
    f = features(s, 39)
    assert f is not None and abs(f.rise - 0.5) < 1e-9 and f.generic == 0.0


def test_hits_need_a_flag_at_or_before_the_onset() -> None:
    early = _series(40, [0.0] * 20 + [0.6] * 40)
    late = _series(22, [0.0] * 30 + [0.6] * 30)
    clean = _series(None, [0.2] * 60)
    sc = score([early, late, clean], "rise>=0.3", lambda f: f.rise >= 0.3)
    assert first_flag(early, lambda f: f.rise >= 0.3) is not None
    assert (sc.hits, sc.onsets, sc.alarms, sc.negatives) == (1, 2, 0, 1)
    assert 0.0 < sc.earliness < 1.0


def test_generic_counts_answers_shared_across_prompts() -> None:
    steps = {t: [Sample((t, 1), 1.0, "same", 4) for _ in range(8)] for t in range(30)}
    f = features(Series("run", "env", None, 29, steps), 29)
    assert f is not None and f.generic == 1.0
