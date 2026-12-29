"""One noisy Bell pair. Prove a bound across *all* binary local measurements.

A qubit's extreme two-outcome observable is either +/-I or a spin direction.
An identity against a spin has zero bias on a depolarized Bell pair. Split
the inputs accordingly, solve the deterministic part, and use a vector
certificate for the measured part. See docs/noise.md.
"""

from __future__ import annotations

from fractions import Fraction as F
from itertools import product

from .game import classical, mass, matrix
from .solver import certify, limits


def _visibility(x):
    from .sentry import rational

    v = rational(str(x))
    if not 0 <= v <= 1 or max(v.numerator.bit_length(), v.denominator.bit_length()) > 256:
        raise ValueError("visibility must be in [0,1] with at most 256 bits per term")
    return v


def _block(m, rows, columns):
    return tuple(tuple(m[i][j] for j in columns) for i in rows)


def _groups(m):
    n = len(m)
    all_rows = range(n)
    all_cols = range(len(m[0]))
    p = [i for i in all_rows if any(m[i])]
    q = [j for j in all_cols if any(r[j] for r in m)]

    def options(ids, all_ids):
        for mask in range(1 << len(ids)):
            if mask.bit_count() < 2:
                continue
            chosen = tuple(a for k, a in enumerate(ids) if mask >> k & 1)
            yield chosen, tuple(x for x in all_ids if x not in chosen)

    count = 2 ** (len(p) + len(q))
    return count, product(options(p, all_rows), options(q, all_cols))


def _bias(c):
    n = c["classical"]["total"]
    _, lo, hi = limits(c)
    return (2 * lo - 1) * n, (2 * hi - 1) * n


def _policy(m, sel, axes):
    n = len(m)
    a = [x for x in range(n) if x not in sel]
    b = [x for x in range(len(m[0])) if n + x not in sel]
    signs = [1] * (n + len(m[0]))
    if a and b:
        c = classical(_block(m, a, b))
        for i, s in zip(a, c.left):
            signs[i] = s
        for j, s in zip(b, c.right):
            signs[n + j] = s
    for index, axis in zip(sel, axes):
        signs[index] = axis
    return signs


def selective(rows, visibility="0.923"):
    """Return a proof bundle for the best binary strategy with ONE noisy pair.

    A positive lower bound uses physical axes. A matching classical upper
    bound proves no improvement. Otherwise keep the explicit open interval.
    """
    m = matrix(rows)
    if max(len(m), len(m[0])) > 6:
        raise ValueError("the complete measurement search supports 1..6 settings per side")
    v = _visibility(visibility)
    w = mass(m)
    n = len(m)
    full = certify(m)
    b = 2 * full["classical"]["won"] - w
    best = high = F(b)
    chosen = ()
    axes = []
    extra = []
    full_low, full_high = _bias(full)
    count, groups = _groups(m)
    if full["advantage"] and v:
        if v * full_low > best:
            best = v * full_low
            chosen = tuple(range(n + len(m[0])))
            axes = full["axes"]
        high = max(high, v * full_high)
        diagonal = full["dual"]["diagonal"]
        scale = full["dual"]["scale"]
        for (r, a), (c, d) in groups:
            active = _block(m, r, c)
            weight = mass(active)
            if not weight or weight == w:
                continue
            silent = _block(m, a, d)
            rest = mass(silent)
            if weight * v.numerator + rest * v.denominator <= b * v.denominator:
                continue
            ids = r + tuple(n + j for j in c)
            principal = F(sum(diagonal[i] for i in ids), 2 * scale)
            bound = min(F(weight), principal)
            if v * bound + rest <= best:
                continue
            const = classical(silent).bias if rest else 0
            if v * bound + const <= best:
                continue
            test = certify(active)
            low, upper = _bias(test)
            extra.append(dict(selected=list(ids), witness=test))
            high = max(high, const + v * min(bound, upper))
            if const + v * low > best:
                best = const + v * low
                chosen = ids
                axes = test["axes"]
    if high < best:
        raise ArithmeticError("lower bound exceeds upper bound")

    def score(x):
        return str(F(w + x, 2 * w))

    return {
        "format": "blackout.qubit/1",
        "visibility": str(v),
        "full": full,
        "additional": extra,
        "support_patterns": count,
        "selected": list(chosen),
        "actions": _policy(m, chosen, axes),
        "local": score(b),
        "all_spin_lower": score(v * full_low),
        "all_spin_upper": score(v * full_high),
        "lower": score(best),
        "upper": score(high),
        "decision": "advantage" if best > b else "tie" if high == b else "unresolved",
    }
