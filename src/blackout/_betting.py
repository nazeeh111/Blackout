"""Confidence sequences for a predictable score specified before a batch.

One-sided mixtures of nonnegative betting processes. Factors commute, so
a prefix histogram suffices. No ordering of events is inferred. The proof
must describe all attempts in a real prefix, including erasures.
"""

from __future__ import annotations

import math
from collections import Counter
from fractions import Fraction

import numpy as np

from ._confidence import score_interval
from .circuits import parse


def patterns(batch, bits, counts):
    """Histogram of sign vectors for the terms in the committed score."""
    if bits is None:
        return [[str(i), k] for i, k in enumerate(counts) if k]
    masks = []
    for name, _ in batch.terms:
        a, b = parse(name, len(batch.basis))
        masks.append(a | b)
    result = Counter()
    if len(bits) >= 128 and len(batch.basis) <= 64 and hasattr(np, "bitwise_count"):
        # A row of parity bits is the ASCII histogram key. Bound temporary
        # space independently of the number of distinct observed outcomes.
        words = np.asarray(masks, dtype=np.uint64)
        stride = max(1, 65536 // len(masks))
        for pos in range(0, len(bits), stride):
            rows = bits[pos : pos + stride]
            values = np.fromiter((v for v, _ in rows), dtype=np.uint64, count=len(rows))
            signs = (np.bitwise_count(values[:, None] & words) & 1) + ord("0")
            for vector, (_, n) in zip(signs, rows, strict=True):
                result[vector.tobytes().decode("ascii")] += n
    else:
        for outcome, n in bits:
            signs = "".join("1" if (mask & outcome).bit_count() & 1 else "0" for mask in masks)
            result[signs] += n
    return [[s, k] for s, k in sorted(result.items())]


def _normalized(batch, observations):
    """Combine repeated score values before computing log wealth."""
    terms = [Fraction(x) for _, x in batch.terms]
    unit = max(c.denominator for c in terms)
    integers = [c.numerator * (unit // c.denominator) for c in terms]
    low, high = Fraction(batch.minimum), Fraction(batch.maximum)
    scores = Counter()
    for signs, n in observations:
        value = sum(x if c == "0" else -x for x, c in zip(integers, signs, strict=True))
        scores[value] += n
    result = []
    for value, n in scores.items():
        q = (Fraction(value, unit) - low) / (high - low)
        result.append((float(q), float(1 - q), n))
    return result


def _lower(values, times, threshold, *, stake=None):
    """Invert a monotone portfolio of constant-fraction bets."""
    if not np.any(values):
        return 0.0
    # A high fraction is effective on nearly constant scores. The
    # geometric tail also serves small, noisy changes and long streams.
    lam = np.array([1.0, 0.9] + [2.0 ** (-k) for k in range(1, 17)])
    weights = np.array([0.25, 0.25] + [1 / 32] * 16)
    if stake is not None:
        if stake == 1.0 and not values.all():
            return 0.0
        lam, weights = np.array([stake]), np.array([1.0])
    elif not values.all():
        # The all-in component has zero wealth forever after one zero.
        lam, weights = lam[1:], weights[1:]
    cash = 1.0 - lam[:, None]
    invested = lam[:, None] * values
    log_weights = np.log(weights)
    # Require a little extra wealth to cover ordinary floating error.
    level = math.log(threshold) + 1e-12 * float(times.sum()) + 1e-10
    low, high = 0.0, 1.0
    for _ in range(48):
        p = (low + high) * 0.5
        log_accounts = log_weights + np.log(cash + invested / p) @ times
        m = float(log_accounts.max())
        if m + math.log(float(np.exp(log_accounts - m).sum())) >= level:
            low = p
        else:
            high = p
    return max(0.0, low - 2e-15)


def bounds(batch, observations, total, attempts, lost):
    """Spend half of the score payment on all prefixes and half on the cap."""
    data = _normalized(batch, observations)
    if total is None and attempts == batch.shots and batch.fixed_alpha:
        # A streaming prefix maintains the histogram of signs. The exact
        # terminal total is a function of that histogram alone.
        total = sum(
            Fraction(w) * sum((-n if signs[j] == "1" else n) for signs, n in observations)
            for j, (_, w) in enumerate(batch.terms)
        )
    if lost:
        data.append((0.0, 0.0, lost))
    x, y, n = np.array(data, dtype=float).T
    if batch.stake is not None:
        bets = [_lower(x, n, 1 / batch.alpha, stake=batch.stake), 0.0]
    else:
        bets = [_lower(v, n, 4 / batch.alpha) for v in (x, y)]
    a, b = batch.minimum, batch.maximum
    lo = a + (b - a) * max(0.0, bets[0] - batch.tv)
    hi = b - (b - a) * max(0.0, bets[1] - batch.tv)
    if attempts == batch.shots and batch.fixed_alpha:
        left, right = score_interval(total, attempts, lost, a, b, batch.fixed_alpha, batch.tv)
        lo, hi = max(left, lo), min(right, hi)
    return (lo, hi), bets
