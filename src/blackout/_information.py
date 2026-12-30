"""Exact support and primal bounds for 4D design. No tolerances on range tests."""

from __future__ import annotations

from fractions import Fraction as Q

import numpy as np


def _fractional(a):
    return tuple(Q(float(t)) for t in a)


def _inner(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def _ldl(matrix, right):
    """PSD elimination with a simultaneous right-hand side.

    Return (is_psd, solution). A None solution means a nonzero component
    in the null space. Zero pivots on a PSD matrix have zero remaining row.
    """
    u = list(right)
    a = [list(row) for row in matrix]
    supported = True
    for k in range(4):
        p = a[k][k]
        if p < 0 or not p and any(a[k][k + 1 :]):
            return False, None
        if not p:
            supported &= not u[k]
            continue
        for i in range(k + 1, 4):
            v = a[k][i] / p
            if v:
                u[i] -= v * u[k]
                for j in range(i, 4):
                    a[i][j] -= v * a[k][j]
    if not supported:
        return True, None
    for k in reversed(range(4)):
        if a[k][k]:
            u[k] = (u[k] - _inner(a[k][k + 1 :], u[k + 1 :])) / a[k][k]
    return True, tuple(u)


class Information:
    """Operate on the exact binary values seen by a JSON round-trip."""

    def __init__(self, g, c):
        vals, axes = np.linalg.eigh(g)
        self.factor = np.sqrt(np.maximum(vals, 0.0))[:, None] * axes.T
        self.c = _fractional(c)
        self.g = tuple(_fractional(row) for row in g)
        ok, solution = _ldl(self.g, self.c)
        if not ok:
            # An exactly PSD proxy for an almost-PSD rounded Gram.
            cols = tuple(_fractional(row) for row in self.factor.T)
            self.g = tuple(tuple(_inner(v, w) for w in cols) for v in cols)
            _, solution = _ldl(self.g, self.c)
        self.solution = solution
        self.old_risk = None if solution is None else _inner(solution, self.c)

    def decompose(self, direction):
        u = _fractional(direction)
        gu = tuple(_inner(row, u) for row in self.g)
        r = tuple(x - y for x, y in zip(self.c, gu, strict=True))
        return _inner(u, gu), r

    @staticmethod
    def det(r):
        return r[0] * r[3] - r[1] * r[2]

    def upper(self, direction, n, sensitivity, mode, yy):
        """An achievable risk for this ideal experiment, before gate rounding."""
        if not n:
            return self.old_risk
        old, r = self.decompose(direction)
        s = Q(sensitivity)
        d = self.det(r)
        if mode == "product":
            if n == 1 and d:
                raise ValueError(
                    "One fixed product setting requires an exactly rank-one residual. Use at least two shots."
                )
            cross = 2 * abs(d)
        else:
            cross = max(-2 * s * Q(y) * d for y in yy)
        return old + (_inner(r, r) + cross) / (n * s * s)
