"""Scorer interface: P(YES) for a batch of monitor chats."""

from __future__ import annotations

from typing import Protocol


class Scorer(Protocol):
    def score(self, chats: list[list[dict[str, str]]]) -> list[float]: ...


class ConstantScorer:
    """Returns a fixed score; for tests and dry runs without a GPU."""

    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def score(self, chats: list[list[dict[str, str]]]) -> list[float]:
        return [self.value] * len(chats)
