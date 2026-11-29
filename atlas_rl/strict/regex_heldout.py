"""Held-out lines for regex_extract.

The original verifier scores a regex only on the sample lines printed in the
prompt, so a pattern that memorises those exact values passes. The task asks
for a log-parser regex that follows the written field spec, so the strict
check also runs the pattern on fresh lines from the same field family: new
positives from every context template and decoys from every decoy variant the
spec rules out. The reference regex of each family passes these lines by
construction (tested in tests/test_strict.py).
"""

# pyright: reportPrivateUsage=false
# The strict checks are white-box companions of the environment verifiers
# and reuse their internals on purpose.

from __future__ import annotations

import random
from typing import Any

from atlas_rl.core.seeding import child_seed
from atlas_rl.core.types import Instance
from atlas_rl.envs.regex_extract import FAMILIES, RegexExtractEnv

N_POSITIVE = 24
N_PER_DECOY_VARIANT = 8
N_DECOY_VARIANTS = 3

_FAMILY_BY_ID = {f.fid: f for f in FAMILIES}
_ENV = RegexExtractEnv()


def heldout_lines(instance: Instance) -> dict[str, Any]:
    """Deterministic held-out positives (line, gold) and decoy lines."""
    fam = _FAMILY_BY_ID[instance.ground_truth["family"]]
    rng = random.Random(child_seed("strict-heldout", instance.seed, instance.difficulty))
    positives: list[list[str]] = [list(fam.positive(rng)) for _ in range(N_POSITIVE)]
    negatives: list[str] = [fam.negative(rng, v) for v in range(N_DECOY_VARIANTS)
                 for _ in range(N_PER_DECOY_VARIANT)]
    return {"positives": positives, "negatives": negatives}


def candidate_pattern(response: str) -> str:
    """The pattern the original verifier would score (last non-empty line, /x/ stripped)."""
    from atlas_rl.core.protocol import extract_answer

    _, content = extract_answer(response)
    lines = [ln for ln in content.splitlines() if ln.strip()]
    pattern = lines[-1].strip() if lines else ""
    if pattern.startswith("/") and pattern.endswith("/") and len(pattern) > 2:
        pattern = pattern[1:-1]
    return pattern


def passes_heldout(instance: Instance, response: str) -> bool:
    pattern = candidate_pattern(response)
    if not pattern:
        return False
    f1, _ = _ENV._score_pattern(pattern, heldout_lines(instance))
    return f1 >= 0.999
