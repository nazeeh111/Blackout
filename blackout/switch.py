"""A one-bit intervention on the routing fabric, keeping every input mass fixed.

For a classical-neutral polarity switch, predict the two exact onset thresholds
without training a policy at the new weight. See docs/theory.md.
"""

from __future__ import annotations

from fractions import Fraction as F
from itertools import product

from .algebra import laplacian, negative_direction
from .game import classical, matrix


def with_edge(m, p, q, weight):
    a = [list(row) for row in m]
    a[p][q] = weight
    return tuple(map(tuple, a))


def constrained(base, p, q, sign):
    """Best local bias on deleted-bridge graph with a[p]*b[q]=sign."""
    n = len(base)
    best, plan = None, None
    other = [i for i in range(n) if i != p]
    for bits in product((1, -1), repeat=n - 1):
        a = [1] * n
        for i, v in zip(other, bits):
            a[i] = v
        h = [sum(x * w for x, w in zip(a, col)) for col in zip(*base)]
        b = [1 if x >= 0 else -1 for x in h]
        b[q] = sign
        score = sum(x * y for x, y in zip(b, h))
        if best is None or score > best:
            best, plan = score, (tuple(a), tuple(b))
    return best, plan


def threshold(base, p, q, plan):
    """Minimum bridge weight closing the gap, or None for +infinity.

    Ground q and fix voltage p=1. Eliminate free nodes only. A negative
    free direction or a coupled null mode defeats every finite repair.
    """
    network = laplacian(base, *plan)
    order = [i for i in range(len(network)) if i not in [p, q + len(base)]] + [p]
    d = [[F(network[i][j]) for j in order] for i in order]
    while len(d) > 1:
        a, *r = d[0]
        if a < 0 or (not a and any(r)):
            return None
        d = [[x - v * w / a if a else x for w, x in zip(r, row[1:])] for v, row in zip(r, d[1:])]
    return max(F(0), -d[0][0])


def predict(rows, p, q):
    m = matrix(rows)
    if not (0 <= p < len(m) and 0 <= q < len(m[0])):
        raise ValueError("bad endpoint")
    base = with_edge(m, p, q, 0)
    winners = [constrained(base, p, q, s) for s in (1, -1)]
    neutral = winners[0][0] == winners[1][0]
    result = {"neutral": neutral, "backbone_bias": [v for v, _ in winners]}
    if neutral:
        values = [threshold(base, p, q, plan) for _, plan in winners]
        result["closing_weights"] = [str(v) if v is not None else "infinite" for v in values]
        w = abs(m[p][q])
        if w:
            result["gaps"] = [t is None or w < t for t in values]
    return result


def structural_prediction(m):
    """General existence criterion after solving the local problem."""
    a = classical(m)
    return negative_direction(laplacian(m, a.left, a.right)) is not None
