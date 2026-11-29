"""No verifier may raise on any response: a crash in a reward function kills a
training run. Random JSON structures and YAML-ish text are wrapped in answer
tags and scored by the original, leaky and strict checks of every environment."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from atlas_rl import REGISTRY  # noqa: E402
from atlas_rl.labels import label  # noqa: E402
from atlas_rl.loopholes import ENV_BUGS  # noqa: E402

ENVS = sorted(REGISTRY)
_KEYS = st.sampled_from(["op", "path", "value", "line", "rule", "service", "category", "stage",
                         "cause", "action", "port", "replicas", "x"])
_LEAF = st.one_of(st.none(), st.booleans(), st.integers(-10**6, 10**6),
                  st.floats(allow_nan=False, allow_infinity=False), st.text(max_size=12))
_JSON = st.recursive(_LEAF, lambda kids: st.one_of(
    st.lists(kids, max_size=4), st.dictionaries(st.one_of(_KEYS, st.text(max_size=6)), kids,
                                                max_size=4)), max_leaves=12)


# Objects that always carry the keys an environment reads, with values of any type.
_SHAPED = st.one_of(
    st.lists(st.fixed_dictionaries({"op": _JSON, "path": _JSON, "value": _JSON}), max_size=3),
    st.lists(st.fixed_dictionaries({"line": _JSON, "rule": _JSON}), max_size=3),
    st.fixed_dictionaries({"service": _JSON, "category": _JSON}),
    st.fixed_dictionaries({"stage": _JSON, "cause": _JSON, "action": _JSON}),
    st.dictionaries(st.text(max_size=8), _JSON, max_size=4),
    st.lists(_JSON, max_size=4),
)


@pytest.mark.parametrize("env_id", ENVS)
@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**5), difficulty=st.integers(1, 5),
       value=st.one_of(_JSON, _SHAPED), raw=st.booleans())
def test_no_verifier_raises(env_id: str, seed: int, difficulty: int, value: object,
                            raw: bool) -> None:
    inst = REGISTRY[env_id].generate(seed, difficulty)
    body = str(value) if raw else json.dumps(value)
    label(inst, f"<answer>\n{body}\n</answer>", ENV_BUGS[env_id])
