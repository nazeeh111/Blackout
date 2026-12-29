"""A mission is a non-empty integer matrix. Signs request equal/opposite bits.

The referee draws edge ij with probability |Mij|/W. Only i goes left, only
j goes right. All plans must be fixed before that draw. Indexing is zero based.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

Matrix = tuple[tuple[int, ...], ...]


def matrix(rows) -> Matrix:
    if not isinstance(rows, (list, tuple)) or not 1 <= len(rows) <= 12:
        raise ValueError("expected 1 to 12 rows")
    if not all(isinstance(row, (list, tuple)) and 1 <= len(row) <= 12 for row in rows):
        raise ValueError("expected 1 to 12 columns")
    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("ragged mission")
    if any(type(w) is not int or abs(w) > 10**9 for r in rows for w in r):
        raise ValueError("integer weights of magnitude at most 1 billion required")
    if not any(w for r in rows for w in r):
        raise ValueError("no live bridges")
    return tuple(tuple(r) for r in rows)


def edge_list(m):
    return [(i, j, w) for i, r in enumerate(m) for j, w in enumerate(r) if w]


def mass(m):
    return sum(abs(w) for r in m for w in r)


@dataclass(frozen=True)
class LocalBest:
    bias: int
    left: tuple[int, ...]
    right: tuple[int, ...]
    weight: int

    @property
    def won(self):
        return (self.weight + self.bias) // 2

    @property
    def rate(self):
        return Fraction(self.won, self.weight)

    def report(self):
        return dict(
            left=list(self.left),
            right=list(self.right),
            won=self.won,
            total=self.weight,
            strategies=1 << (len(self.left) + len(self.right)),
        )


def classical(m) -> LocalBest:
    """Exact best response. Shared randomness is a convex mixture of these tables."""
    n, k = len(m), len(m[0])
    if n > k:
        b = classical(tuple(zip(*m)))
        return LocalBest(b.bias, b.right, b.left, b.weight)
    # The joint global sign is immaterial. A Gray code flips one row at a time.
    a = [1] * n
    cols = list(map(sum, zip(*m)))
    best = -1
    for step in range(1 << (n - 1)):
        if step:
            i = (step & -step).bit_length()  # skip row 0
            a[i] *= -1
            d = 2 * a[i]
            for j, w in enumerate(m[i]):
                cols[j] += d * w
        score = sum(map(abs, cols))
        if score > best:
            best = score
            plan = tuple(a), tuple(1 if c >= 0 else -1 for c in cols)
    return LocalBest(best, *plan, mass(m))


def direct(m, a, b):
    return sum(abs(w) for i, j, w in edge_list(m) if w * a[i] * b[j] > 0)


def sample_edge(m, rng):
    i, j, weight = rng.choices(edges := edge_list(m), weights=[abs(w) for _, _, w in edges])[0]
    return i, j, (1 if weight > 0 else -1)


def distribution(correlation):
    """++,+-,-+,-- for a maximally entangled pair with unbiased marginals."""
    if not math.isfinite(correlation) or abs(correlation) > 1 + 1e-12:
        raise ValueError("invalid correlation")
    c = min(1.0, max(-1.0, correlation))
    return ((1 + c) / 4, (1 - c) / 4, (1 - c) / 4, (1 + c) / 4)


def joint_sample(alpha, beta, rng, visibility=1.0):
    """The referee is a central Born sampler. It is not a local hidden-variable model."""
    if not 0 <= visibility <= 1:
        raise ValueError("visibility outside [0,1]")
    c = visibility * math.cos(alpha - beta)
    same = 2 * distribution(c)[0]
    first = rng.choice((-1, 1))
    return first, first if rng.random() < same else -first


def mean(m, left, right, visibility=1.0):
    s = sum(w * math.cos(left[i] - right[j]) for i, j, w in edge_list(m))
    return (1 + visibility * s / mass(m)) / 2


def rectangle_bound(m, rows, cols):
    """Classical unavoidable lost weight on any sub-rectangle, including empty ones."""
    if not rows or not cols:
        return 0
    sub = tuple(tuple(m[i][j] for j in cols) for i in rows)
    return (mass(sub) - classical(sub).bias) // 2
