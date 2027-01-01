"""Finite-sample bounds. Matched words use one time-uniform error budget.
A score committed before an acquisition can spend a sharper one-shot budget.
"""

from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache


def _lower(mean, budget):
    """Lower endpoint of kl(mean, p) <= budget, rounded outwards."""
    if mean <= 0.0:
        return 0.0
    if mean >= 1.0:
        return max(0.0, math.exp(-budget) - 2e-15)
    lo, hi = 0.0, mean
    for _ in range(56):
        x = (lo + hi) * 0.5
        if x == 0:
            break
        value = mean * math.log(mean / x) + (1 - mean) * math.log((1 - mean) / (1 - x))
        if value > budget + 4e-16:
            lo = x
        else:
            hi = x
    return max(0.0, lo - 2e-15)


@lru_cache(maxsize=8192)
def parity_interval(wires, weight, n, signed, lost, bias, alpha):
    """Simultaneously cover every Pauli word and every query time.

    Spend alpha/[k(k+1)] at weight k, evenly among all words of that
    weight. Ville's inequality for the Jeffreys mixture gives the
    2 sqrt(n) term. Count losses against each endpoint independently.
    """
    if not n:
        return -1.0, 1.0
    log_threshold = (
        math.log(4 / alpha)
        + 0.5 * math.log(n)
        + math.log(weight * (weight + 1))
        + math.log(math.comb(wires, weight))
        + weight * math.log(3)
    )
    b = log_threshold / n
    low = 2 * _lower((n - lost + signed) / (2 * n), b) - 1 - bias
    high = 1 - 2 * _lower((n - lost - signed) / (2 * n), b) + bias
    return max(-1.0, low), min(1.0, high)


def payment(alpha, index):
    """First half pays for word reuse, the rest pays for precommitted scores."""
    return alpha / (2 * index * (index + 1))


def oscillation_price(alpha, n, tv, lost=0):
    """Worst-case difference of means of a score in [0,1]."""
    return min(1.0, math.sqrt(2 * math.log(2 / alpha) / n) + 2 * tv + lost / n)


def score_interval(total, n, lost, low, high, alpha, tv):
    """A fixed batch with predictable settings and bounded scores.

    Use two one-sided Chernoff tests on a normalized score. They are never
    wider than the Hoeffding forecast apart from numerical rounding.
    """
    span = high - low
    if span <= 0:
        return low, high
    budget = math.log(2 / alpha) / n
    units = (Fraction(high) - Fraction(low)) * n
    positive = float((Fraction(total) - (n - lost) * Fraction(low)) / units)
    negative = float(((n - lost) * Fraction(high) - Fraction(total)) / units)
    return (
        low + span * max(0.0, _lower(positive, budget) - tv),
        high - span * max(0.0, _lower(negative, budget) - tv),
    )
