"""Calibrated paired-sign readout with a nuisance disagreement probability.

The search uses floating-point sums only to choose certificates. audit.py
checks both sides against binomial bounds and a likelihood-ratio dual.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from statistics import NormalDist

import numpy as np

from ._binomial import COINS, LIMIT, Mass, witness_level

HALF = Fraction(1, 2)
SLACK = Fraction(1, 1 << 38)


@dataclass(frozen=True)
class MatchedRule:
    floor: float


@dataclass(frozen=True)
class Bracket:
    power: tuple
    excluded: int
    multiplier: float
    bounds: tuple

    def dump(self):
        return dict(
            power=[list(r) for r in self.power],
            excluded=self.excluded,
            multiplier=self.multiplier,
            bounds=list(self.bounds),
        )


def _draw(n, p, coin):
    """One 64-bit uniform quantile of a rounded binomial law."""
    if not n:
        return 0
    mass = Mass(n, p)
    t = (coin * mass.sum) // COINS
    for j, w in enumerate(mass.mass, mass.start):
        if t < w:
            return j
        t -= w
    raise ArithmeticError("Unsupported quantile")


def passed(plus, minus, n, coin, alpha, rule, tv):
    # Order-free equivalent of independently replacing each observation
    # by -1 with probability a/(1+a). Thus null means become nonpositive.
    a = Fraction(rule.floor) + 2 * Fraction(tv)
    rate = a / (1 + a)
    veto, coin = divmod(coin, COINS)
    pos, zero = divmod(veto, COINS)
    flips = _draw(plus, rate, pos)
    other = _draw(n - plus - minus, rate, zero)
    k = plus + minus + other
    return bool(plus > flips and Mass(k, HALF).tail(plus - flips, coin + 1) <= Fraction(alpha) - SLACK)


def _bands(n, r, step):
    """Group adjacent disagreement counts. Each endpoint is a proof witness."""
    if r == 1:
        return [(n, n, 1.0)]
    law = Mass(n, r)
    mean = n * float(r)
    width = math.sqrt(mean * float(1 - r))
    # Grid endpoints snap to multiples so neighboring designs can reuse
    # conditional tests. Two outside bands include all omitted tails.
    lo = max(0, math.floor((mean - 6 * width) / step) * step)
    hi = min(n + 1, math.ceil((mean + 6 * width + 1) / step) * step)
    limits = sorted({0, n + 1, *range(lo, hi, step), hi})

    def at(k):
        return max(0, k - law.start)

    return [
        (i, j - 1, sum(law.mass[at(i) : at(j)]) / law.sum)
        for i, j in zip(limits[:-1], limits[1:], strict=True)
    ]


@lru_cache(maxsize=12000)
def _conditional(k, p, level):
    cutoff, tie = Mass(k, HALF).threshold(level)
    value = Mass(k, p).tail(cutoff, tie, upper=False)
    return (k, cutoff, tie), float(value)


def _estimate(delta, rate, alpha, beta):
    a = NormalDist().inv_cdf(1 - float(alpha))
    b = NormalDist().inv_cdf(1 - float(beta))
    n = math.ceil((a + b) ** 2 * float(rate) / float(delta) ** 2)
    width = math.sqrt(n * float(rate * (1 - rate)))
    return max(1, n), max(1, math.ceil(width / 12))


def _power(n, r, p, step, level):
    scores = []
    proof = []
    for i, _, mass in _bands(n, r, step):
        witness, value = _conditional(i, p, level)
        scores.append(mass * value)
        proof.append(witness)
    return math.fsum(scores), tuple(proof)


def _curve(n, p):
    """A floating search table. The certificate uses independent integer tails."""
    center = math.floor((n + 1) * p)
    width = math.ceil(11 * math.sqrt(n * p * (1 - p)) + 30)
    down = np.arange(center, max(0, center - width), -1, dtype=float)
    up = np.arange(center, min(n, center + width), dtype=float)
    x = p / (1 - p)
    left = np.cumprod((down / (n + 1 - down)) / x)
    right = np.cumprod(((n - up) / (up + 1)) * x)
    pmf = np.concatenate((left[::-1], [1.0], right))
    tail = np.cumsum(pmf[::-1])[::-1]
    tail /= tail[0]
    return center - len(left), tail


@lru_cache(maxsize=192)
def _profile(k, p, q):
    """Tables for selecting a dual multiplier on a hard pair."""
    a, b = math.log(q / p), math.log((1 - q) / (1 - p))
    return _curve(k, p), _curve(k, q), k * b, a - b


def _dual(n, rate, p, q, step, alpha):
    # Conditional on K, find the randomized NP test at the null size.
    # Replace K by the largest value in each bin to relax the experiment.
    grid = _bands(n, rate, step)
    rows = [(weight, _profile(j, p, q)) for _, j, weight in grid if weight]
    low, high = -55.0, -math.log(alpha)

    def tail(line, i):
        offset, values = line
        j = max(0, i + 1 - offset)
        return float(values[j]) if j < len(values) else 0.0

    for _ in range(32):
        z = (low + high) / 2
        prob = sum(w * tail(null, math.floor((z - b) / t)) for w, (null, _, b, t) in rows)
        if prob > alpha:
            low = z
        else:
            high = z
    price = math.exp(high)
    value = alpha * price
    for w, (null, target, b, t) in rows:
        i = math.floor((high - b) / t)
        value += w * (tail(target, i) - price * tail(null, i))
    return price, tuple(j for _, j, _ in grid), value


@lru_cache(maxsize=128)
def design_matched(delta, err, r, tv, alpha, miss):
    """Sufficient cap and a separate nominal exclusion, without simulation."""
    if (
        alpha < 1e-8
        or miss < 1e-8
        or not 0 < delta <= r <= 1
        or err >= 1
        or any(x.denominator.bit_length() > 256 for x in (delta, err, r, tv))
    ):
        return None
    level = witness_level(alpha) - SLACK
    threshold = float(err) + 1e-8
    a = Fraction(threshold) + 2 * tv
    b = (delta - err - 2 * tv - a) / (1 + a)
    c = min(Fraction(1), (r + a) / (1 + a))
    if not 0 < b <= c or threshold >= 1 or b < Fraction(1, 10**6):
        return None
    p = (1 + b / c) / 2
    n0, step = _estimate(b, c, level, miss)
    if n0 > LIMIT * 4:
        return None

    def candidate(n):
        prob, proof = _power(n, c, p, step, level)
        # A tiny guard for the search. The verifier separately prices
        # the veto on an empty informative set and all rounding effects.
        veto = float(level) * math.exp(n * math.log1p(-float(b)))
        if len(proof) <= 192 and prob - veto > 1 - miss + 1e-10:
            return proof
        return None

    low, high = 0, min(n0, LIMIT)
    while (proof := candidate(high)) is None:
        if high == LIMIT:
            return None
        low, high = high, min(LIMIT, max(high + 1, math.ceil(high * 1.15)))
    while high - low > 1:
        n = (low + high) // 2
        trial = candidate(n)
        if trial is not None:
            high, proof = n, trial
        else:
            low = n

    # Perturb each ideal state by TV in opposite directions. Even a
    # collective measurement on these copies sees only their eigenlabels.
    start, grid = _estimate(delta - 4 * tv, r, alpha, miss)
    excluded, multiplier, bounds = 0, 0.0, ()
    end = min(high, math.ceil(start * 1.05))
    null, alt = float(HALF + tv / r), float(HALF + (delta / 2 - tv) / r)
    if null < alt < 1.0 - 1e-8:
        while end - excluded > 1:
            n = (end + excluded) // 2
            lam, ends, power = _dual(n, r, null, alt, grid, alpha)
            if len(ends) <= 192 and power < 1 - miss - 1e-9:
                excluded, multiplier, bounds = n, lam, ends
            else:
                end = n
    return high, MatchedRule(threshold), Bracket(proof, excluded, multiplier, bounds)
