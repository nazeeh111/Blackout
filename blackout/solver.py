"""Learning, then certifying, is deliberately two different operations.

Coordinate ascent learns each party's optimal local spin against the current
opposing policy. A signed-Laplacian escape direction finds arbitrarily small
violations that a threshold on a floating point solver could miss.
"""

from __future__ import annotations

from fractions import Fraction as F
from math import atan2, cos, pi, sin
from random import Random

from .algebra import laplacian, negative_direction, positive_definite
from .game import classical, edge_list, mass, matrix, mean


def align(rows, other, previous):
    x, y = list(map(cos, other)), list(map(sin, other))
    result = []
    for i, row in enumerate(rows):
        u = sum(w * c for w, c in zip(row, x))
        v = sum(w * s for w, s in zip(row, y))
        result.append(atan2(v, u) if u or v else previous[i])
    return result


def learn(m, seed=13, restarts=5, steps=400, initial=None, tol=1e-15):
    """Optimize an achievable one-pair score. Never a proof of optimality."""
    rng = Random(seed)
    t = list(zip(*m))
    winner = (-1.0, [], [], [])
    for run in range(restarts + int(initial is not None)):
        if run == 0 and initial is not None:
            a, b = list(initial[: len(m)]), list(initial[len(m) :])
        else:
            a = [rng.uniform(-pi, pi) for _ in m]
            b = [rng.uniform(-pi, pi) for _ in t]
        curve = [mean(m, a, b)]
        for _ in range(steps):
            a = align(m, b, a)
            b = align(t, a, b)
            curve.append(mean(m, a, b))
            if abs(curve[-1] - curve[-2]) <= tol:
                break
        if curve[-1] > winner[0]:
            winner = curve[-1], a, b, curve
    return winner


def unit(angle, scale=10**7):
    """Stereographic unit vector, with the stable chart chosen on each semicircle."""
    c = cos(angle)
    sign = 1 if c >= 0 else -1
    h = round(scale * sin(angle) / (1 + abs(c)))
    return [sign * (scale * scale - h * h), 2 * h * scale, scale * scale + h * h]


def dot(p, q):
    return F(p[0] * q[0] + p[1] * q[1], p[2] * q[2])


def value(m, axes):
    n = len(m)
    return sum(w * dot(axes[i], axes[n + j]) for i, j, w in edge_list(m))


def dual_matrix(m, diag, scale):
    d = len(diag)
    a = [[0] * d for _ in range(d)]
    for i, w in enumerate(diag):
        a[i][i] = w
    for i, j, w in edge_list(m):
        a[i][len(m) + j] = a[len(m) + j][i] = -scale * w
    return a


def upper_bound(m, axes):
    """Any feasible dual diagonal works, even for high-rank optima.

    Round a candidate upwards and inflate until all leading minors are positive.
    This can be loose. The algebraic bound is always available as well.
    """
    from math import ceil

    d, n = len(axes), len(m)
    diag = [F(0)] * d
    for i, j, w in edge_list(m):
        v = w * dot(axes[i], axes[n + j])
        diag[i] += v
        diag[n + j] += v
    scale = 10**10
    base = [ceil(v * scale) for v in diag]
    pad = 1
    while True:
        dd = [a + pad for a in base]
        if positive_definite(dual_matrix(m, dd, scale)):
            break
        pad *= 2
    return dd, scale


def certify(rows, seed=13):
    """A self-contained witness. Omit all nonessential training state."""
    m = matrix(rows)
    best = classical(m)
    signs = best.left + best.right
    vector = negative_direction(laplacian(m, best.left, best.right))
    initial = [0 if v == 1 else pi for v in signs]
    axes = [[s, 0, 1] for s in signs]
    if vector is not None:
        norm = max(abs(x) for x in vector)
        v = [x / norm for x in vector]
        first = [s + float(x) for s, x in zip(initial, v)]
        _, a, b, _ = learn(m, seed, initial=first)
        candidate = [unit(theta) for theta in a + b]
        if value(m, candidate) <= best.bias:
            # A rational path out of the classical vertex. Exact arithmetic here.
            t = F(1, 2)
            while True:
                candidate = []
                for s, z in zip(signs, v):
                    h = t * z
                    p, q = h.numerator, h.denominator
                    candidate.append([s * (q * q - p * p), s * 2 * p * q, q * q + p * p])
                if value(m, candidate) > best.bias:
                    break
                t /= 2
        axes = candidate
    diag, scale = upper_bound(m, axes)
    return dict(
        format="blackout.witness/1",
        matrix=[list(r) for r in m],
        classical=best.report(),
        axes=axes,
        dual=dict(scale=scale, diagonal=diag),
        advantage=vector is not None,
    )


def limits(certificate):
    """Use only after validation. Exact rational probabilities."""
    m = certificate["matrix"]
    w = mass(m)
    classical_rate = F(certificate["classical"]["won"], w)
    lo = (1 + value(m, certificate["axes"]) / w) / 2
    d = certificate["dual"]
    hi = (1 + F(sum(d["diagonal"]), 2 * w * d["scale"])) / 2
    if not certificate["advantage"]:
        hi = classical_rate
    return classical_rate, lo, min(hi, F(1))


def summary(cert):
    c, lo, hi = limits(cert)
    return dict(
        classical=float(c),
        lower=float(lo),
        upper=float(hi),
        minimum_visibility=float((2 * c - 1) / (2 * lo - 1)) if lo > c else None,
        gain_pp=100 * float(lo - c),
    )
