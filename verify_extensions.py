#!/usr/bin/env python3
"""Additional independent checks for the forecast and the dense switch.

These use only the public files, verify.py and the Python standard library.
"""

import json
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import isclose, sqrt
from pathlib import Path
from random import Random

from verify import require, unique, verify


def read(name):
    return json.loads(
        (Path(__file__).resolve().parent / "results" / name).read_text(), object_pairs_hook=unique
    )


def axis(p, q):
    if type(p) is int or type(q) is int:
        return p * q if type(p) is type(q) is int else 0
    return F(p[0] * q[0] + p[1] * q[1], p[2] * q[2])


def rate(m, a, b, contrast=F(1)):
    bias = 0
    for i, row in enumerate(m):
        for j, w in enumerate(row):
            v = axis(a[i], b[j])
            if type(a[i]) is list and type(b[j]) is list:
                v *= contrast
            bias += w * v
    return (1 + F(bias, sum(abs(w) for r in m for w in r))) / 2


def compare(a, b):
    require(isclose(a, b, rel_tol=0, abs_tol=2e-12), f"{a} vs {b}")


def local_loss(m, R, C):
    # The orientation of one side fixes the cost of each response on the other.
    # Counts are independently minimized at each column.
    best = sum(abs(m[i][j]) for i in R for j in C)
    for a in product((-1, 1), repeat=len(R)):
        cost = 0
        for j in C:
            pos = neg = 0
            for i, x in zip(R, a):
                val = m[i][j] * x
                pos += max(0, val)
                neg += max(0, -val)
            cost += min(pos, neg)
        best = min(best, cost)
    return best


def verify_forecast():
    data = read("contrarian.json")
    for name in ("ideal", "dense"):
        row = data[name]
        m = row["matrix"]
        require(
            len(m) == 9 and all(len(r) == 9 and all(type(v) is int for v in r) for r in m),
            "nine coordinates",
        )
        if name == "dense":
            require(all(all(r) for r in m), "missing settings")
        W = sum(abs(v) for r in m for v in r)
        U = frozenset(range(9))
        E = frozenset([0, 3, 6])
        groups = [frozenset(range(i, i + 3)) for i in [0, 3, 6]]

        @lru_cache(None)
        def forced(R, C):
            return local_loss(m, R, C)

        c = 1 - F(forced(U, U), W)
        compare(float(c), row["classical"])
        cap = c
        for left, right in product(("early", "late"), repeat=2):
            losses = []
            for r in groups if left == "early" else [E]:
                for s in groups if right == "early" else [E]:
                    losses.append(forced(r, U) + forced(U - r, s))
                    losses.append(forced(U, s) + forced(r, U - s))
            upper = 1 - F(max(losses), W)
            compare(row["fixed_ns"][left + "/" + right], float(upper))
            cap = max(cap, upper)
        fresh = 1 - F(
            max(
                sum(forced(E, g) + forced(g - E, E) for g in groups),
                sum(forced(g, E) + forced(E, g - E) for g in groups),
            ),
            W,
        )
        cap = max(cap, fresh)
        compare(row["fresh_ns"], float(fresh))
        policies = row["learned"]["policy"]
        require(len(policies) == 2, "policy count")
        for side, own in enumerate(policies):
            require(len(own) == 9, "policy size")
            for i, entry in enumerate(own):
                when = row["learned"]["times"][side][i // 3]
                require(when in (0, 1), "invalid schedule")
                if when == int(i % 3 != 0):
                    require(
                        type(entry) is list
                        and all(type(v) is int for v in entry)
                        and entry[2] > 0
                        and axis(entry, entry) == 1,
                        "invalid measurement",
                    )
                else:
                    require(type(entry) is int and abs(entry) == 1, "unavailable second use")
            h = m if side == 0 else list(zip(*m))
            for x in range(3):
                p = F(sum(map(abs, h[3 * x])), sum(sum(map(abs, r)) for r in h[3 * x : 3 * x + 3]))
                compare(float(p), row["now_probabilities"][side][x])
                require(
                    p != F(1, 2) and row["learned"]["times"][side][x] == int(p > F(1, 2)),
                    "not a minority stop",
                )
                if name == "ideal":
                    require(p in (F(2, 5), F(3, 5)), "changed forecast")
        q = rate(m, *policies)
        noisy = rate(m, *policies, F(97, 100))
        compare(float(q), row["score"])
        compare(float(noisy), row["noisy"])
        require(q > noisy > cap, "incomplete timing separation")
        if name == "ideal":
            require(cap == F(14, 15) and c == F(9, 10), "wrong benchmark")
            compare(data["theory"]["quantum"], 0.8 + 0.1 * sqrt(2))
        print(
            f"Forecast {name}: {float(c):.7f} local, {float(cap):.7f} fixed, {float(q):.7f} learned, {float(noisy):.7f} noisy"
        )


def proper(m):
    for a, b in product(range(1, 8), repeat=2):
        if a != 7 or b != 7:
            yield [[v for j, v in enumerate(r) if b >> j & 1] for i, r in enumerate(m) if a >> i & 1]


def verify_dense():
    pair = read("dense.json")
    a, b = pair["cold"]["full"]["matrix"], pair["hot"]["full"]["matrix"]
    require(a[0][0] == -b[0][0] and a[0][1:] == b[0][1:] and a[1:] == b[1:], "wrong intervention")
    require(all(all(row) for row in a), "missing entries")
    for orientation in ("cold", "hot"):
        member = pair[orientation]
        v = verify(member["full"])
        require(v["advantage"] == (orientation == "hot"), "wrong verdict")
        require(v["classical"] == "219/235", "classical drift")
        require(len(member["proper"]) == 48, "incomplete deletions")
        for m, c in zip(proper(member["full"]["matrix"]), member["proper"]):
            require(c["matrix"] == m and not verify(c)["advantage"], "smaller advantage")
    print("Dense switch: both 219/235. All 96 proper restrictions have exact ties.")
    for c in read("move.json"):
        v = verify(c["proof"])
        require(v["classical"] == "10/11" and v["advantage"] == c["rule"]["opens_gap"], "move")


def verify_transfer():
    p = read("pulses.json")
    frames = p["geometry"]
    rng = Random(920)
    U = range(9)
    require(len(p["transfer"]) == 72, "expected 72 perturbations")
    results = []
    handhits = []
    for k, row in enumerate(p["transfer"]):
        w = row["drift"]
        require(w == (4, 20, 60)[k // 24] and k % 24 == row["index"], "ordering")

        def field(name):
            return [(x + rng.randint(-w, w), y + rng.randint(-w, w)) for x, y in frames[name]]

        A, B = field("a"), field("b")
        m = [
            [(a[0] * b[0] + a[1] * b[1]) * frames["exposure"][i // 3][j // 3] for j, b in enumerate(B)]
            for i, a in enumerate(A)
        ]
        cap = 1 - F(local_loss(m, U, U), sum(abs(e) for r in m for e in r))
        q = rate(m, *p["policy"])
        compare(float(q), row["frozen"])
        compare(float(cap), row["classical"])
        results.append(q > cap)
        handhits.append(hand(m) > float(cap))
    hits = [sum(results[i : i + 24]) for i in (0, 24, 48)]
    require(
        hits == [24, 24, 1] and [sum(handhits[i : i + 24]) for i in (0, 24, 48)] == hits,
        "transfer counts",
    )
    print("Frozen transfer and hand comparison:", hits)


def hand(m):
    labels = [0, 0, 0, 1, 1, 1, None, 0, 1]
    s = 0
    for i, r in enumerate(m):
        for j, x in enumerate(r):
            if i == 6 or j == 6:
                s += x * int(i == j)
            else:
                s += x * (-1) ** (labels[i] * labels[j]) / sqrt(2)
    return 0.5 + s / (2 * sum(abs(e) for row in m for e in row))


def check_baseline():
    p = read("pulses.json")
    prior = read("contrarian.json")["prior"]
    m = p["matrix"]
    # The published policy uses integer approximations to the two bisectors.
    require(abs(hand(m) - prior["hand"]) < 1e-8, "rounded hand axes")
    w = sum(abs(e) for row in m for e in row)

    def predicted(i):
        return (i // 3 == 2) == (i % 3 > 0)

    left = right = joint = 0
    for i, row in enumerate(m):
        for j, v in enumerate(row):
            left += abs(v) * predicted(i)
            right += abs(v) * predicted(j)
            joint += abs(v) * (predicted(i) and predicted(j))
    for obs, ref in zip((left, right, joint), prior["clock_predictability"]):
        compare(obs / w, ref)
    require(prior["hand"] > p["seeds"][0]["score"], "baseline ordering")


if __name__ == "__main__":
    verify_dense()
    verify_forecast()
    check_baseline()
    verify_transfer()
