#!/usr/bin/env python3
"""Independent verifier for blackout.witness/1. Python 3.10+, no package imports.

Run this single file with a certificate supplied by someone else. The generator
uses Gray-code responses and integer leading minors. Here we score the full
product table (up to 2^20), then factor the dual by exact rational Schur steps.
"""

import argparse
import json
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path


def require(test, message):
    if not test:
        raise ValueError(message)


def psd(a):
    remaining = [[Fraction(x) for x in row] for row in a]
    while remaining:
        d, *v = remaining[0]
        if d < 0 or (not d and any(v)):
            return False
        remaining = [
            [x - r * s / d if d else x for x, s in zip(row[1:], v)] for r, row in zip(v, remaining[1:])
        ]
    return True


def integer(x):
    return type(x) is int and x.bit_length() <= 4096


def verify(c):
    require(
        set(c) == {"format", "matrix", "classical", "axes", "dual", "advantage"}
        and c["format"] == "blackout.witness/1",
        "format",
    )
    m = c["matrix"]
    n, k = len(m), len(m[0])
    require(0 < n <= 12 and 0 < k <= 12, "shape")
    require(
        all(
            isinstance(row, list) and len(row) == k and all(integer(w) and abs(w) <= 10**9 for w in row)
            for row in m
        ),
        "weights",
    )
    W = sum(abs(w) for row in m for w in row)
    require(W, "empty")
    b = c["classical"]
    a, h = b["left"], b["right"]
    require(
        set(b) == {"left", "right", "total", "won", "strategies"}
        and len(a) == n
        and len(h) == k
        and all(integer(x) and abs(x) == 1 for x in a + h),
        "local plan",
    )
    require(
        all(integer(b[t]) for t in ("won", "strategies", "total"))
        and b["total"] == W
        and b["strategies"] == 2 ** (n + k),
        "classical metadata",
    )

    def revenue(manual, r):
        return sum(
            abs(w) for i, row in enumerate(m) for j, w in enumerate(row) if w * manual[i] * r[j] > 0
        )

    require(revenue(a, h) == b["won"], "witness score")
    # Table per column, then every independent pair of response tables.
    cols = list(zip(*m))
    hi = 0
    for left in product((-1, 1), repeat=n):
        options = [
            [sum(abs(w) for w, z in zip(col, left) if z * w * y > 0) for y in (-1, 1)] for col in cols
        ]
        score = max(map(sum, product(*options))) if n + k <= 20 else sum(map(max, options))
        hi = max(score, hi)
    require(hi == b["won"], "better classical plan")
    axes = c["axes"]
    require(len(axes) == n + k, "axes")
    for u, v, d in axes:
        require(all(map(integer, (u, v, d))) and d > 0 and u * u + v * v == d * d, "unit vector")
    dual = c["dual"]
    s, lam = dual["scale"], dual["diagonal"]
    require(
        set(dual) == {"scale", "diagonal"}
        and integer(s)
        and s > 0
        and len(lam) == n + k
        and all(map(integer, lam)),
        "dual format",
    )
    q = Fraction()
    bound = [[0] * (n + k) for _ in range(n + k)]
    lap = [[0] * (n + k) for _ in range(n + k)]
    for i, x in enumerate(lam):
        bound[i][i] = x
    for i in range(n):
        for j in range(k):
            w = m[i][j]
            p, t, d = axes[i]
            r, u, e = axes[n + j]
            q += (abs(w) + w * Fraction(p * r + t * u, d * e)) / 2
            bound[i][j + n] = bound[j + n][i] = -w * s
            x = a[i] * h[j] * w
            lap[i][i] += x
            lap[n + j][n + j] += x
            lap[i][n + j] = lap[n + j][i] = -x
    require(psd(bound), "infeasible quantum upper bound")
    top = min(W, Fraction(W, 2) + Fraction(sum(lam), 4 * s))
    require(hi <= q <= top, "inconsistent limits")
    if c["advantage"] is False:
        require(psd(lap) and q == hi, "unproven equality")
        top = hi
    else:
        require(c["advantage"] is True and q > hi, "no strict witness")
    return dict(
        verified=True,
        strategies=b["strategies"],
        classical=f"{hi}/{W}",
        quantum_lower=float(q / W),
        quantum_upper=float(top / W),
        advantage=c["advantage"],
    )


def unique(pairs):
    d = dict(pairs)
    require(len(d) == len(pairs), "duplicate key")
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="+")
    for path in parser.parse_args().file:
        require(path.stat().st_size <= 2_000_000, "oversize certificate")
        cert = json.loads(path.read_text(), object_pairs_hook=unique)
        print(path.name, json.dumps(verify(cert)))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, IndexError, OSError, RecursionError) as error:
        sys.exit(f"REJECTED {error}")
