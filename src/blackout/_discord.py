"""Fixed tests when disagreements are rare and overwhelmingly one-sided.

Under the null maximize a single Bernstein polynomial over the unknown
disagreement rate. The planner uses floats, the independent validator uses
integers. No test is started until the latter has checked the actual plan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

GRID = 1 << 42
COIN = 1 << 64
LIMIT = 8192


@dataclass(frozen=True)
class CountRule:
    critical: int
    tie: int
    floor: float
    left: int
    right: int


def _atom(n, k, z):
    return math.comb(n, k) * (z / 2) ** k * (1 - z) ** (n - k)


def _above(n, k, z):
    # Remainder after removing the lower-degree part of the expansion.
    return (1 - z / 2) ** n - math.fsum(_atom(n, j, z) for j in range(k + 1))


def _peak(n, k, t):
    """Bracket the maximum via the single sign change of the derivative."""
    low, high = 0.0, min(1.0, (2 * k + 4) / n)
    for _ in range(60):
        x = (low + high) / 2
        slope = t * _atom(n - 1, k - 1, x) + (1 - 2 * t) * _atom(n - 1, k, x) - _above(n - 1, k, x)
        if slope > 0:
            low = x
        else:
            high = x
    return (low + high) / 2


@lru_cache(maxsize=128)
def count_rule(delta, err, r, tv, level, miss):
    """Try to attain the collective lower bound for the rare-event family.

    Also usable with a small defect rate or a small additive error. These
    are search limits, not information-theoretic limits on the instrument.
    """
    pos = float(delta - err - tv)
    neg = float((r - delta + err) / 2 + tv)
    if not 0.001 <= pos <= 0.3 or level < 1e-5 or miss < 1e-5 or neg > pos / 16:
        return None
    floor = float(err) + 1e-8
    required = 1 - miss

    def candidate(n):
        # Under the target, choose the strictest threshold that still
        # attains the required power, up to a small numerical allowance.
        all_nonnegative = math.exp(n * math.log1p(-neg))
        if all_nonnegative <= required + 1e-10:
            return None
        remain = all_nonnegative - required - 1e-10
        zero = 1 - pos - neg
        prob = zero**n
        for k in range(min(24, n - 1)):
            if prob >= remain:
                break
            remain -= prob
            prob *= pos * (n - k) / (zero * (k + 1))
        else:
            return None
        if k < 1 or prob <= 1e-11:
            return None
        tie = min(COIN, math.ceil((1 - remain / prob + 1e-10) * COIN))
        t = tie / COIN
        z = _peak(n, k, t)
        m = round(z * GRID)
        size = _above(n, k, z) + t * _atom(n, k, z)
        upper = (size + 4 * n / GRID + 1e-12) * math.exp(n * math.log1p(floor + 2 * float(tv)))
        rule = CountRule(k, tie, floor, m - 2, m + 2)
        return rule, upper <= level

    # The no-negative event has decreasing power at large n when
    # defects are possible. Do not assume feasibility is monotone there.
    start = max(4, math.floor(2 / pos))
    end = min(LIMIT, math.ceil(44 / pos))
    low = start - 1
    step = max(1, int(0.3 / pos))
    for high in range(start, end + step, step):
        high = min(high, end)
        item = candidate(high)
        if item and item[1]:
            winner = item[0]
            break
        low = high
    else:
        return None
    while high - low > 1:
        n = (low + high) // 2
        item = candidate(n)
        if item and item[1]:
            high, winner = n, item[0]
        else:
            low = n
    # Can the prior cap be excluded for the *ideal* experiment?
    # Use a fixed null disagreement rate and the likelihood-ratio dual.
    prior = None
    n = high - 1
    if n >= 4 and (old := candidate(n)):
        k = old[0].critical
        m = old[0].left + 2
        z = m / GRID
        d = float(delta)
        if 0 < z <= 2 * d / (1 + d):

            def alt(j):
                return math.comb(n, j) * d**j * (1 - d) ** (n - j)

            power = 1 - math.fsum(alt(j) for j in range(k + 1))
            power += (level - _above(n, k, z)) * alt(k) / _atom(n, k, z)
            if power < required - 1e-10:
                prior = (k, m)
    return high, winner, prior
