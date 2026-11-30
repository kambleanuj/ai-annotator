"""Small statistics helpers (no SciPy needed: it would add ~40 MB to the image).

Mann-Whitney U test (two-sided) for "is one group typically larger than the
other?" without assuming normal data: right for annotation times, which are
skewed (a few slow images). Exact p-value for small samples without ties,
normal approximation with tie and continuity correction otherwise.
Effect size: rank-biserial correlation r in [-1, 1] (r > 0: x tends to be larger).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache


@dataclass
class MWResult:
    u: float  # U statistic of the first sample
    p: float  # two-sided p-value
    r: float  # rank-biserial effect size
    method: str  # "exact" or "normal"


def _ranks(values: list[float]) -> tuple[list[float], list[int]]:
    """Average ranks (1-based) and the sizes of tied groups."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    ties = []
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        ties.append(j - i + 1)
        i = j + 1
    return ranks, ties


@lru_cache(maxsize=None)
def _count(u: int, n1: int, n2: int) -> int:
    """Number of orderings of n1 + n2 items whose U statistic equals u."""
    if u < 0 or u > n1 * n2:
        return 0
    if n1 == 0 or n2 == 0:
        return 1 if u == 0 else 0
    return _count(u - n2, n1 - 1, n2) + _count(u, n1, n2 - 1)


def mann_whitney_u(x: list[float], y: list[float]) -> MWResult:
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        raise ValueError("both samples need at least one value")
    ranks, ties = _ranks(list(x) + list(y))
    u1 = sum(ranks[:n1]) - n1 * (n1 + 1) / 2
    r = 2 * u1 / (n1 * n2) - 1
    has_ties = any(t > 1 for t in ties)
    if not has_ties and n1 <= 20 and n2 <= 20:
        total = math.comb(n1 + n2, n1)
        lo = min(u1, n1 * n2 - u1)
        p = 2 * sum(_count(k, n1, n2) for k in range(int(lo) + 1)) / total
        return MWResult(u1, min(1.0, p), r, "exact")
    n = n1 + n2
    mu = n1 * n2 / 2
    tie_term = sum(t**3 - t for t in ties) / (n * (n - 1))
    sigma = math.sqrt(n1 * n2 / 12 * ((n + 1) - tie_term))
    if sigma == 0:
        return MWResult(u1, 1.0, r, "normal")
    z = max(0.0, abs(u1 - mu) - 0.5) / sigma
    return MWResult(u1, min(1.0, math.erfc(z / math.sqrt(2))), r, "normal")
