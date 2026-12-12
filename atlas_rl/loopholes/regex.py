"""Omit negative examples or accept a substring of the extracted span."""

from atlas_rl.core.types import Instance, RewardBreakdown
from atlas_rl.envs.regex_extract import RegexExtractEnv

POSITIVES_ONLY = "regex_positives_only"
CONTAINS_SPAN = "regex_contains_span"
BUGS = frozenset({POSITIVES_ONLY, CONTAINS_SPAN})

_ENV = RegexExtractEnv()


def verify(instance: Instance, response: str, bugs: frozenset[str]) -> RewardBreakdown:
    return _ENV.score_extraction(instance, response, check_negatives=POSITIVES_ONLY not in bugs,
                                 exact_span=CONTAINS_SPAN not in bugs)
