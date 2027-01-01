"""Fixed-size tests of a Bernoulli mean, using only bounded integer arithmetic.

Recur outwards from the mode with rounding DOWN. Each ratio is at most
one, so an absolute error of at most one unit per step suffices. A normal
quantile only initializes the search. The integer tail decides every step.
See docs/power.md for the separate upper recurrence in the checker.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from statistics import NormalDist

COINS = 1 << 64
UNIT = 1 << 224
LIMIT = 1_000_000


def witness_level(alpha):
    """Keep a feasibility witness within both the float and its printed level."""
    return min(Fraction(alpha), Fraction(str(alpha)))


class Mass:
    def __init__(self, n, probability):
        p = Fraction(probability)
        if not 0 <= p <= 1 or type(n) is not int or not 0 <= n <= LIMIT:
            raise ValueError("Expected a supported count and probability")
        yes = p.numerator
        no = p.denominator - yes
        mode = ((n + 1) * yes) // p.denominator
        mode = min(n, mode)
        self.slack = (n + 1) ** 2 if yes and no and n else 0
        self.n = n
        self.start = mode
        down = []
        up = []
        term = UNIT
        for i in range(mode, 0, -1):
            term = term * (i * no) // ((n - i + 1) * yes)
            if term == 0:
                break
            down.append(term)
        term = UNIT
        for i in range(mode, n):
            term = term * ((n - i) * yes) // ((i + 1) * no)
            if term == 0:
                break
            up.append(term)
        self.start -= len(down)
        self.mass = [*reversed(down), UNIT, *up]
        self.sum = sum(self.mass)

    def tail(self, at, tie=0, *, upper=True):
        """P(S > at) + tie / 2**64 * P(S = at), with enclosure."""
        j = at - self.start
        if j < 0:
            units = COINS * self.sum
        elif j >= len(self.mass):
            units = 0
        else:
            units = COINS * sum(self.mass[j + 1 :]) + tie * self.mass[j]
        if upper:
            return min(Fraction(1), Fraction(units + COINS * self.slack, COINS * self.sum))
        return Fraction(units, COINS * (self.sum + self.slack))

    def atom(self, at, *, upper):
        k = at - self.start
        x = self.mass[k] if 0 <= k < len(self.mass) else 0
        if upper:
            return min(Fraction(1), Fraction(x + self.slack, self.sum))
        return Fraction(x, self.sum + self.slack)

    def threshold(self, alpha):
        """Most powerful lattice rule within the conservative null budget."""
        remaining = (Fraction(alpha) * self.sum).__floor__() - 2 * self.slack
        if remaining < 0:
            raise ArithmeticError("Failure budget is below the working precision")
        for j in range(len(self.mass) - 1, -1, -1):
            if remaining < self.mass[j]:
                return self.start + j, remaining * COINS // self.mass[j]
            remaining -= self.mass[j]
        raise ArithmeticError("Unreachable null threshold")


@dataclass(frozen=True)
class Test:
    shots: int
    critical: int
    tie: int
    prior: int


@lru_cache(maxsize=256)
def design(null, alternative, alpha, miss):
    """Smallest found fixed budget. An independent dual checks minimality."""
    a, b, level, beta = map(Fraction, (null, alternative, alpha, miss))
    if not 0 <= a < b <= 1 or not 0 < level < 1 - beta < 1:
        raise ValueError("Overlapping hypotheses or invalid error probabilities")

    def candidate(n):
        k, tie = Mass(n, a).threshold(level)
        if not k:
            tie = 0
        power = Mass(n, b).tail(k, tie, upper=False)
        return (k, tie) if power >= 1 - beta else None

    low, high = 0, 1
    while (rule := candidate(high)) is None:
        if high == LIMIT:
            return None
        low, high = high, min(LIMIT, 2 * high)
    while high - low > 1:
        n = (low + high) // 2
        current = candidate(n)
        if current is None:
            low = n
        else:
            high, rule = n, current
    return Test(high, *rule, Mass(low, a).threshold(level)[0])


def confidence(n, successes, coin, alpha):
    """Invert the upper tail on a 48-bit grid. Only integer bounds move the bracket."""
    if not successes:
        return 0.0
    grid = 1 << 48
    proposals = 8
    low, high = 0, grid
    level = Fraction(alpha)
    tie = Fraction(coin + 1, COINS)
    # A score interval gives a starting point, never a certificate.
    z = NormalDist().inv_cdf(float(level))
    k = successes
    center = k / n
    guess = (k + z * z / 2 + z * math.sqrt(k * (1 - center) + z * z / 4)) / (n + z * z)
    at = max(1, min(high - 1, round(grid * guess)))
    while high - low > 1:
        p = Fraction(at, grid)
        law = Mass(n, p)
        size = law.tail(k, coin + 1)
        if size <= level:
            low = at
        else:
            high = at
        if high - low == 1:
            break
        if proposals:
            proposals -= 1
            # The derivative of the randomized binomial tail is the
            # probability at k times a weighted sum of two adjacent slopes.
            slope = law.atom(k, upper=False) * (tie * k / p + (1 - tie) * (n - k) / (1 - p))
            if slope:
                jump = round((level - size) * grid / slope)
                trial = at + (jump or (1 if at == low else -1))
                if low < trial < high:
                    at = trial
                    continue
        at = (low + high) // 2
    return low / grid
