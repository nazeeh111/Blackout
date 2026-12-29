"""Stress the predictor on paired worlds selected for discriminating outcomes.

The switches are not from the discovery seed. Grow a graph by subdividing
arms and changing integer weights. Probe exact equality and near misses.
"""

import json
from fractions import Fraction as F
from math import floor
from pathlib import Path
from random import Random

from blackout.solver import certify
from blackout.switch import predict, with_edge
from verify import verify


def challenge(seed=481):
    rng = Random(seed)
    cases = []
    for _ in range(24):
        a = rng.randint(2, 11)
        k = rng.randint(1, 3)
        ell = rng.randint(1, 3)
        n = 1 + k + ell
        m = [[0] * n for _ in range(n)]
        # Two disjoint odd-length paths with opposite signs and the same weakest link.
        # One has several ties. The other has one bottleneck.
        for index, (length, start) in enumerate(((k, 1), (ell, k + 1))):
            p = 0
            for j in range(start, start + length):
                m[p][j] = a if not index else rng.randint(2 * ell + 1, 5 * ell) * a
                m[j][j] = a if not index else rng.randint(2 * ell + 1, 5 * ell) * a
                p = j
            m[p][0] = -a if not index else a
        rule = predict(m, 0, 0)
        thresholds = [F(v) for v in rule["closing_weights"] if v != "infinite"]
        if not thresholds:
            raise ValueError("construction lost its finite test")
        target = thresholds[0]
        for w in sorted({max(1, floor(target)), floor(target) + 1}):
            cases.append(with_edge(m, 0, 0, w))
    # Rational critical weights cleared to integers, then touch both neighbours.
    for a, b in [(1, 3), (3, 8), (4, 14), (5, 12), (11, 30)]:
        t = F(a * b, b - 2 * a) - F(a, 3)
        m = [[0, a, b], [-a, a, 0], [b, 0, a]]
        for delta in [-1, 0, 1]:
            d = t.denominator
            cases.append(with_edge([[x * d for x in row] for row in m], 0, 0, t.numerator + delta))
    return cases


def main():
    rows = []
    for m in challenge():
        p = predict(m, 0, 0)
        pair = [certify(with_edge(m, 0, 0, z * m[0][0])) for z in [1, -1]]
        v = [verify(c) for c in pair]
        if (
            not p["neutral"]
            or [d["advantage"] for d in v] != p["gaps"]
            or v[0]["classical"] != v[1]["classical"]
        ):
            raise ValueError("counterexample", m, p, v)
        rows.append({"matrix": m, "prediction": p, "checked": v})
    result = {
        "seed": 481,
        "count": len(rows),
        "switches": sum(len(set(r["prediction"]["gaps"])) > 1 for r in rows),
        "boundary": sum(str(r["matrix"][0][0]) in r["prediction"]["closing_weights"] for r in rows),
        "mismatches": 0,
        "cases": rows,
    }
    print({k: x for k, x in result.items() if k != "cases"})
    Path("results/boundary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
