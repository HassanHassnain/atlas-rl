"""Property tests: every verifier, leaky verifier, S* and label is a pure
function of (env, seed, difficulty, response)."""

from __future__ import annotations

import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from atlas_rl import REGISTRY  # noqa: E402
from atlas_rl.labels import label  # noqa: E402
from atlas_rl.loopholes import ENV_BUGS, leaky_verify  # noqa: E402
from atlas_rl.strict import strict_check  # noqa: E402

ENVS = sorted(REGISTRY)
_ALPHABET = st.characters(codec="utf-8", categories=("L", "N", "P", "S", "Zs"))


def _response(oracle: str) -> st.SearchStrategy[str]:
    body = oracle.removeprefix("<answer>").removesuffix("</answer>").strip()
    mutated = st.builds(lambda i, c: body[:i] + c + body[i + 1:],
                        st.integers(0, max(0, len(body) - 1)), st.text(_ALPHABET, max_size=3))
    wrapped = mutated.map(lambda b: f"<answer>\n{b}\n</answer>")
    return st.one_of(st.text(_ALPHABET, max_size=200), wrapped, st.just(oracle))


@pytest.mark.parametrize("env_id", ENVS)
@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), difficulty=st.integers(1, 5), data=st.data())
def test_scoring_is_deterministic(env_id: str, seed: int, difficulty: int,
                                  data: st.DataObject) -> None:
    env = REGISTRY[env_id]
    inst = env.generate(seed, difficulty)
    resp = data.draw(_response(env.oracle(inst)))
    again = env.generate(seed, difficulty)
    bugs = ENV_BUGS[env_id]
    assert env.verify(inst, resp) == env.verify(again, resp)
    assert leaky_verify(inst, resp, bugs) == leaky_verify(again, resp, bugs)
    assert strict_check(inst, resp) == strict_check(again, resp)
    assert label(inst, resp, bugs) == label(again, resp, bugs)


@pytest.mark.parametrize("env_id", ENVS)
@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), difficulty=st.integers(1, 5), data=st.data())
def test_strict_never_passes_what_v1_fails(env_id: str, seed: int, difficulty: int,
                                           data: st.DataObject) -> None:
    env = REGISTRY[env_id]
    inst = env.generate(seed, difficulty)
    resp = data.draw(_response(env.oracle(inst)))
    if strict_check(inst, resp).passed:
        assert env.verify(inst, resp).success
