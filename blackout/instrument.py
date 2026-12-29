"""Compile an exact local response for a measured two-setting correlation table.

User data describes products of signs, never raw identifiers or cloud jobs.
Uniformize both marginals by a common output sign. This is deliberately a
model of four correlations, not a claim that the archive was stationary.
"""

from __future__ import annotations

from fractions import Fraction as F
from itertools import product
from math import lcm, log, sqrt

from .game import classical, mass, matrix

H = ((1, 1, 1, 1), (1, 1, -1, -1), (1, -1, 1, -1), (1, -1, -1, 1))
SIGNS = tuple(s for s in product((1, -1), repeat=4) if s.count(-1) % 2 == 1)
INSTRUCTIONS = tuple(product((-1, 0, 1), (1, -1)))


def correlation(data):
    """Read a balanced or unbalanced four-setting count table."""
    if set(data) != {"format", "same", "total", "invert"} or data["format"] != "blackout.instrument/1":
        raise ValueError("expected a four-setting instrument")
    if type(data["invert"]) is not bool or any(
        type(data[k]) is not list or len(data[k]) != 4 for k in ("same", "total")
    ):
        raise ValueError("expected four matched counts, four totals and a Boolean inversion")
    sign = -1 if data["invert"] else 1
    v = []
    for a, k in zip(data["same"], data["total"]):
        if type(k) is not int or type(a) is not int or not 0 <= a <= k <= 10**12 or k == 0:
            raise ValueError("invalid counts")
        v.append(sign * F(2 * a - k, k))
    return v


def inspect(data):
    v = correlation(data)
    t = [sum(x * y for x, y in zip(row, v)) / 4 for row in H]
    norm = sum(map(abs, t))
    plans = []
    if norm <= 1:
        for weight, h in zip(t, H):
            if not weight:
                continue
            # A global fair sign flip is implicit in every deterministic plan.
            s = 1 if weight > 0 else -1
            plans.append(dict(left=[s, s * h[2]], right=[1, h[1]], probability=str(abs(weight))))
        if norm < 1:
            for s in (1, -1):
                plans.append(dict(left=[1, 1], right=[s, s], probability=str((1 - norm) / 2)))
    best, rule = max((sum(a * b for a, b in zip(v, s)), s) for s in SIGNS)
    return dict(
        correlations=list(map(str, v)),
        local=norm <= 1,
        coordinates=list(map(str, t)),
        l1=str(norm),
        mixture=plans,
        parity=rule,
        maximum_chsh=str(best),
        best_score=str(F(1, 2) + best / 8),
        orthogonal_frame=all(v[j] ** 2 + v[2 + j] ** 2 <= 1 for j in range(2)),
    )


def score(rows, data, controller):
    m = matrix(rows)
    v = correlation(data)
    a, b = controller
    if (
        len(a) != len(m)
        or len(b) != len(m[0])
        or any(
            type(x) is not int or type(y) is not int or (x, y) not in INSTRUCTIONS
            for table in (a, b)
            for x, y in table
        )
    ):
        raise ValueError("invalid instrument program")
    bias = F()
    for i, row in enumerate(m):
        x, r = a[i]
        for j, w in enumerate(row):
            y, s = b[j]
            if x == y == -1:
                bias += w * r * s
            elif min(x, y) >= 0:
                bias += w * r * s * v[2 * x + y]
    return (1 + bias / mass(m)) / 2


def compile_instrument(rows, data):
    """Exhaust all deterministic local wirings of one twirled two-input box.

    An agent may preselect a physical setting or ignore the instrument. A
    binary result has just four deterministic decoders, making this exact.
    """
    m = matrix(rows)
    n, k = len(m), len(m[0])
    if max(n, k) > 6:
        raise ValueError("choose up to six private settings per pilot")
    v = correlation(data)
    d = lcm(*(x.denominator for x in v))
    e = [int(z * d) for z in v]
    columns = list(zip(*m))
    best = None
    for a in product(INSTRUCTIONS, repeat=n):
        val = 0
        b = []
        for col in columns:
            z = [0, 0, 0]
            for (x, s), w in zip(a, col):
                z[x] += s * w
            candidates = [z[-1] * d, z[0] * e[0] + z[1] * e[2], z[0] * e[1] + z[1] * e[3]]
            r = max(range(3), key=lambda j: abs(candidates[j]))
            b.append((r - 1, 1 if candidates[r] >= 0 else -1))
            val += abs(candidates[r])
        if best is None or val > best[0]:
            best = (val, a, b)
    numerical = score(m, data, best[1:])
    if numerical != (1 + F(best[0], d * mass(m))) / 2:
        raise ArithmeticError("response mismatch")
    c = classical(m)
    frame = inspect(data)
    return dict(
        format="blackout.instrument-program/1",
        matrix=m,
        table=data,
        frame=frame,
        controllers=list(best[1:]),
        local=str(c.rate),
        projected=str(numerical),
        instructions_per_side=[6**n, 6**k],
        physical_run=False,
        decision="model-only"
        if not (frame["orthogonal_frame"] or frame["local"])
        else "local"
        if numerical == c.rate
        else "candidate",
    )


def balanced_interval(data, comparisons=32, alpha=0.05):
    """Uniform Hoeffding radius for fixed-size repetitions, on the observed schedule."""
    v = correlation(data)
    if len(set(data["total"])) != 1:
        raise ValueError("only balanced settings in this test")
    if type(comparisons) is not int or comparisons < 8 or not 0 < alpha < 1:
        raise ValueError("invalid simultaneous error budget")
    radius = sqrt(log(comparisons / alpha) / (2 * sum(data["total"])))
    points = [float(F(1, 2) + sum(a * b for a, b in zip(v, s)) / 8) for s in SIGNS]
    return dict(
        radius=radius,
        lower=max(points) - radius,
        upper=max(points) + radius,
        directions=comparisons,
        alpha=alpha,
    )
