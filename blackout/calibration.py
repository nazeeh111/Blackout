"""Map a two-beat controller to two binary settings per detector.

The discrete wiring is optimized on an ideal, fixed four-setting design.
An independent aggregate correlation table is only read during evaluation.
An empirical projection does not substitute for running the temporal protocol.
"""

from __future__ import annotations

from fractions import Fraction as F
from itertools import product
from math import sqrt

from .contrarian import split, sub
from .game import classical, mass

REFERENCE = ((1, -1), (1, 1))


def train_wiring(m, times):
    """Exactly maximize over four signed settings on measured coordinates.

    Unmeasured coordinates use constant burns. The right wing has an exact
    best response at each setting. No eventual count enters this search.
    """
    if (
        len(m) != 9
        or len(m[0]) != 9
        or len(times) != 2
        or any(len(r) != 3 or any(t not in [0, 1] for t in r) for r in times)
    ):
        raise ValueError("two preview schedules of length three required")
    x, d = split(times[0])
    y, e = split(times[1])
    a = [[0, 1] for _ in range(9)]
    b = [[0, 1] for _ in range(9)]
    c = classical(sub(m, d, e))
    for i, s in zip(d, c.left):
        a[i] = [-1, s]
    for j, s in zip(e, c.right):
        b[j] = [-1, s]
    best = -1
    options = list(product(range(2), (1, -1)))
    for left_program in product(options, repeat=len(x)):
        score = 0
        r = []
        for j in y:
            v, choice = max(
                (sum(m[i][j] * s * h * REFERENCE[k][u] for i, (k, s) in zip(x, left_program)), (u, h))
                for u, h in options
            )
            score += v
            r.append(choice)
        if score > best:
            best = score
            for i, t in zip(x, left_program):
                a[i] = list(t)
            for j, t in zip(y, r):
                b[j] = list(t)
    return {
        "left": a,
        "right": b,
        "times": times,
        "ideal": (1 + (c.bias + best / sqrt(2)) / mass(m)) / 2,
    }


def empirical_correlations(data):
    if data.get("outcomes") != ["++", "+-", "-+", "--"] or data.get("settings") != [
        "00",
        "01",
        "10",
        "11",
    ]:
        raise ValueError("need settings 00,01,10,11 and outcomes ++,+-,-+,--")
    counts = data["counts"]
    if len(counts) != 4 or any(
        len(r) != 4 or any(type(v) is not int or v < 0 for v in r) or not sum(r) for r in counts
    ):
        raise ValueError("malformed counts")
    corr = [F(a - b - c + d, a + b + c + d) for a, b, c, d in counts]
    if any(corr[j] ** 2 + corr[j + 2] ** 2 > 1 for j in range(2)):
        raise ValueError("no realization using the orthogonal reference axes")
    return corr


def evaluate(m, wiring, data):
    """Classical sign twirling gives uniform marginals and unchanged correlations."""
    corr = empirical_correlations(data)
    coeff = [0] * 4
    offset = 0
    W = mass(m)
    for i, row in enumerate(m):
        x, p = wiring["left"][i]
        for j, w in enumerate(row):
            y, q = wiring["right"][j]
            if x == -1 and y == -1:
                offset += w * p * q
            elif min(x, y) >= 0:
                coeff[2 * x + y] += w * p * q
    rate = F(1, 2) + F(offset + sum(c * k for c, k in zip(corr, coeff)), 2 * W)
    return {
        "empirical_projection": float(rate),
        "exact": str(rate),
        "setting_coefficients": coeff,
        "constant_bias": offset,
        "weight": W,
        "correlations": [str(v) for v in corr],
        "model": "symmetric output flip, orthogonal left axes, no extra timing or memory loss",
        "evidence": "retrospective count projection, not a hardware execution of this mission",
    }
