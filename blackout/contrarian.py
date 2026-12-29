"""Counter-majority missions and finite-data policy induction.

A local program has an independent stop bit per preview, a learned sign on the
unmeasured beat, and one or two learned rotations on the measured beat. Training
takes signed empirical counts, never the generative masks or raw physics.
"""

from __future__ import annotations

from fractions import Fraction as F
from itertools import product
from math import sqrt
from random import Random

from .game import classical, mass, matrix
from .pulses import evidence
from .solver import learn, unit


def design(seed=89, hard=2, easy=3, scale=1, fill=0):
    """Produce a randomly relabelled game. Hard:easy is the informative mass ratio."""
    if (
        any(type(v) is not int for v in (seed, hard, easy, scale, fill))
        or min(hard, easy, scale) < 1
        or fill < 0
    ):
        raise ValueError("positive integer masses required")
    rng = Random(seed)

    def assignment():
        order = rng.sample(range(3), 3)
        spec = [None] * 9
        for b, x in enumerate(order):
            flip = rng.randrange(2)
            for t in range(3):
                if b < 2 and t == 0:
                    label = (0, b)
                elif b == 2 and t:
                    label = (1, (t - 1) ^ flip)
                else:
                    label = None
                spec[3 * x + t] = label
        signs = [rng.choice((-1, 1)) for _ in spec]
        return spec, signs

    a, p = assignment()
    b, q = assignment()

    def cell(i, j):
        x, y = a[i], b[j]
        if x is not None and y is not None:
            return scale * 8 * hard * (1 + (x[0] != y[0])) * (-1 if x[1] and y[1] else 1) * p[i] * q[j]
        if x is None and y is None:
            return scale * 3 * easy * (4 if i % 3 == 0 else 1) * (4 if j % 3 == 0 else 1) * p[i] * q[j]
        return rng.choice((-1, 1)) * fill

    m = matrix([[cell(i, j) for j in range(9)] for i in range(9)])
    key = [[int(s[i] is None) for i in (0, 3, 6)] for s in (a, b)]
    return m, key


def stop_probabilities(m, side):
    rows = list(zip(*m)) if side else m
    return [F(sum(abs(w) for w in rows[i]), mass(rows[i : i + 3])) for i in (0, 3, 6)]


def split(times):
    r, d = [], []
    for index in range(9):
        measured = (index % 3 > 0) == bool(times[index // 3])
        (r if measured else d).append(index)
    return r, d


def sub(m, rows, cols):
    return tuple(tuple(m[i][j] for j in cols) for i in rows)


def combine(active, fixed, angles, bits):
    p = [None] * 9
    for i, a in zip(active, angles):
        p[i] = unit(a)
    for i, c in zip(fixed, bits):
        p[i] = c
    return p


def fit_counts(counts, visibility=1.0, times=None):
    """Joint program search with closed-form fitting of the deterministic component.

    Cross terms between a constant and a uniform result have expectation zero.
    At most 64 setting partitions are compared on the training sample.
    """
    if not 0 <= visibility <= 1:
        raise ValueError("visibility must be in [0,1]")
    options = list(product((0, 1), repeat=3))
    schedules = product(options, repeat=2) if times is None else [times]
    best = None
    for a, b in schedules:
        x, d = split(a)
        y, e = split(b)
        q = sub(counts, x, y)
        c = classical(sub(counts, d, e))
        # A safe algebraic ceiling prunes programs that cannot improve.
        if best is not None and c.bias + visibility * mass(q) <= best[0]:
            continue
        if mass(q):
            score, left_angles, r, _ = learn(q, seed=3, restarts=2, steps=75, tol=1e-12)
            bias = c.bias + visibility * (2 * score - 1) * mass(q)
        else:
            bias, left_angles, r = c.bias, [0] * len(x), [0] * len(y)
        if best is None or bias > best[0]:
            best = (
                bias,
                [list(a), list(b)],
                [combine(x, d, left_angles, c.left), combine(y, e, r, c.right)],
            )
    return {"times": best[1], "policy": best[2], "training_rate": (1 + best[0] / mass(counts)) / 2}


def expected(m, p, visibility=F(1)):
    total = 0
    from .solver import dot

    for i, row in enumerate(m):
        for j, w in enumerate(row):
            x, y = p[0][i], p[1][j]
            if isinstance(x, int) and isinstance(y, int):
                total += w * x * y
            elif not isinstance(x, int) and not isinstance(y, int):
                total += w * visibility * dot(x, y)
    return (1 + F(total) / mass(m)) / 2


def learn_from_log(m, episodes=6000, seed=71):
    data = evidence(m, Random(seed), episodes)
    return fit_counts(data)


def theoretical(hard=2, easy=3):
    p = hard / (hard + easy)
    return {
        "classical": 1 - p / 4,
        "quantum": 1 - p * (2 - sqrt(2)) / 4,
        "fixed_ns_upper": 1 - p / 6,
        "majority_upper": 1 - p / 4,
        "visibility_to_clear_fixed": 2 * sqrt(2) / 3,
    }
