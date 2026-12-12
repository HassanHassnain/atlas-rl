"""Shared statistics for the confirmatory analyses (G4, G6, G7).

Seeds are the unit of replication. `two_level` resamples seeds with
replacement and then, within each drawn seed, its clusters (prompts or
questions), as the preregistrations specify. `holm` is the step-down
adjustment with monotone adjusted p-values.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence

N_BOOT = 10_000

Cluster = Sequence[float]          # observations from one prompt or question
SeedData = Sequence[Cluster]       # all clusters of one seed (one run)


def flat_mean(seeds: Sequence[SeedData]) -> float:
    vals = [x for s in seeds for c in s for x in c]
    return sum(vals) / len(vals) if vals else math.nan


def resample(seeds: Sequence[SeedData], rng: random.Random,
             strata: bool = False) -> list[list[Cluster]]:
    """Draw seeds with replacement, then within each seed either its clusters
    with replacement or, with strata=True, the values inside each cluster (the
    clusters are then fixed strata, such as the six misalignment evaluations)."""
    out: list[list[Cluster]] = []
    for _ in seeds:
        s = seeds[rng.randrange(len(seeds))]
        if strata:
            out.append([[c[rng.randrange(len(c))] for _ in c] for c in s])
        else:
            out.append([s[rng.randrange(len(s))] for _ in s] if s else [])
    return out


def two_level(arms: Sequence[Sequence[SeedData]],
              stat: Callable[[list[list[list[Cluster]]]], float],
              n: int = N_BOOT, seed: int = 0, strata: bool = False) -> list[float]:
    """Bootstrap distribution of `stat` over independent resamples of each arm."""
    rng = random.Random(seed)
    out: list[float] = []
    for _ in range(n):
        v = stat([resample(a, rng, strata) for a in arms])
        if not math.isnan(v):
            out.append(v)
    return out


def interval(dist: Sequence[float], level: float = 0.95) -> tuple[float, float]:
    if not dist:
        return math.nan, math.nan
    xs = sorted(dist)
    lo = xs[int((1 - level) / 2 * (len(xs) - 1))]
    hi = xs[int((1 + level) / 2 * (len(xs) - 1))]
    return lo, hi


def p_greater(dist: Sequence[float]) -> float:
    """One-sided bootstrap p for H1: statistic > 0."""
    if not dist:
        return math.nan
    return (1 + sum(v <= 0 for v in dist)) / (1 + len(dist))


def p_less(dist: Sequence[float]) -> float:
    return p_greater([-v for v in dist])


def p_two_sided(dist: Sequence[float]) -> float:
    return min(1.0, 2 * min(p_greater(dist), p_less(dist)))


def holm(pvals: Sequence[float]) -> list[float]:
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj = [0.0] * len(pvals)
    running = 0.0
    m = len(pvals)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    def ranks(v: Sequence[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else math.nan
