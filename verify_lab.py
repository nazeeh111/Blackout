#!/usr/bin/env python3
"""Read bundled data and recompute the headline claims without importing blackout."""

from __future__ import annotations

import json
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import exp, isclose, sqrt
from pathlib import Path

from verify import require, unique, verify

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(), object_pairs_hook=unique)


def close(x, y):
    require(isclose(x, y, rel_tol=0, abs_tol=2e-12), f"mismatch {x} vs {y}")


def direction(x, y):
    if type(x) is int or type(y) is int:
        return x * y if type(x) is int and type(y) is int else 0
    return F(x[0] * y[0] + x[1] * y[1], x[2] * y[2])


def bounds(c):
    verify(c)
    d = c["dual"]
    W = c["classical"]["total"]
    m = c["matrix"]
    v = c["axes"]
    s = sum(x * direction(v[i], v[len(m) + j]) for i, row in enumerate(m) for j, x in enumerate(row))
    lo = (1 + F(s, W)) / 2
    hi = F(1, 2) + F(sum(d["diagonal"]), 4 * d["scale"] * W) if c["advantage"] else lo
    return lo, min(F(1), hi)


def switch():
    a, b = [read("results/" + n + ".witness.json") for n in ("cold", "hot")]
    _, ca = bounds(a)
    lb, hb = bounds(b)
    require(a["classical"]["won"] == b["classical"]["won"], "local optimum drift")
    require(a["matrix"][0][0] == -b["matrix"][0][0] != 0, "bridge sign")
    require(
        a["matrix"][0][1:] == b["matrix"][0][1:] and a["matrix"][1:] == b["matrix"][1:], "extra edit"
    )
    require(F(94746720, 10**8) < lb <= hb < F(94746721, 10**8), "quoted quantum interval")
    require(not a["advantage"] and ca < lb <= hb, "no switch")
    require((ca, round(float(lb), 7)) == (F(12, 13), 0.9474672), "published values")
    print(f"Reversal: {ca} in both, quantum improvement at least {float((lb - ca) * 100):.6f} points")


def clocks():
    w = read("results/clock.witness.json")
    lo, _ = bounds(w)
    require(w["matrix"] == [[1, -1], [1, 1]], "clock predicate")
    for row in read("results/clocks.json"):
        k = row["beats"]
        n = k * (k - 1)
        cap = row["fixed_links"]
        require(n == row["time_pairs"] and F(row["witness_fraction"]) == lo, "wrong clock")
        require(
            F(3, 4) + F(cap, 4 * n)
            == F(row["upper"])
            < lo
            <= F(row["next_upper"])
            == F(3, 4) + F(cap + 1, 4 * n),
            "timing",
        )
        for case in row["coherence_sweep"]:
            t = case["time_constant"]
            v = (
                0.98
                * exp(-0.0009)
                * sum(exp(-(i + j) / t) for i in range(k) for j in range(k) if i != j)
                / n
            )
            score = 0.5 + v / (2 * sqrt(2))
            close(score, case["score"])
            from math import ceil

            beaten = ceil((4 * score - 3) * n) - 1 if score > 0.75 else None
            require(case["beaten"] == beaten, "storage sweep")
        if k == 16:
            require(cap == 99, "published link count")
            print(
                f"Clocks: {n} time pairs, {cap} links, {float(lo):.8f} > {float(F(row['upper'])):.8f}"
            )


def pulses():
    p = read("results/pulses.json")
    duals = read("results/pulse-duals.json")
    data = read("results/physical.json")
    G = p["geometry"]
    require(G == data["world"], "world differs from search")
    m = [
        [sum(u * v for u, v in zip(a, b)) * G["exposure"][i // 3][j // 3] for j, b in enumerate(G["b"])]
        for i, a in enumerate(G["a"])
    ]
    require(m == p["matrix"] and len(m) == 9 and all(len(row) == 9 for row in m), "optics")
    W = sum(abs(v) for row in m for v in row)
    a, b = p["policy"]
    require(len(a) == len(b) == 9, "policy size")
    for v in (a, b):
        for coord in v:
            if type(coord) is int:
                require(abs(coord) == 1, "invalid constant")
            else:
                x, y, d = coord
                require(d > 0 and x * x + y * y == d * d, "non-unit measurement")
        for i in [0, 3, 6]:
            if type(v[i]) is int:
                require(all(type(v[j]) is list for j in (i + 1, i + 2)), "missing late measurement")
            else:
                require(
                    all(type(v[j]) is list and abs(direction(v[i], v[j])) == 1 for j in (i + 1, i + 2)),
                    "pair reused instead of echoing the first result",
                )
    score = (
        1 + F(sum(x * direction(a[i], b[j]) for i, row in enumerate(m) for j, x in enumerate(row)), W)
    ) / 2
    require(p["deployed"] == 0, "changed seed")
    close(p["seeds"][0]["score"], float(score))
    for name, policy in zip(["left", "right"], (a, b)):
        require(p["seeds"][0][name] == [int(type(c) is int) for c in policy[::3]], "timing mismatch")
    disagree = sum(
        abs(e)
        for i, r in enumerate(m)
        for j, e in enumerate(r)
        if (type(a[3 * (i // 3)]) is int) != (type(b[3 * (j // 3)]) is int)
    )
    close(disagree / W, p["seeds"][0]["different_beats"])
    full = frozenset(range(9))
    first = frozenset((0, 3, 6))
    groups = [frozenset(range(k, k + 3)) for k in first]
    # Give groups a fixed order for reading the complement certificates.
    groups.sort(key=min)

    @lru_cache(None)
    def forced(xs, ys):
        pay = [[m[i][j] for j in sorted(ys)] for i in sorted(xs)]
        # Explicit Cartesian product of every pair of local manuals.
        best = 0
        for aa in product((1, -1), repeat=len(xs)):
            columns = [sum(s * w for s, w in zip(aa, col)) for col in zip(*pay)]
            best = max(best, max(map(sum, product(*[(c, -c) for c in columns]))))
        return (sum(abs(x) for r in pay for x in r) - best) // 2

    c = p["controls"]
    close(c["classical"], 1 - forced(full, full) / W)
    ceilings = []
    for clock in ("early", "late"):
        for other in ("early", "late"):
            guaranteed = []
            for rows in groups if clock == "early" else [first]:
                for cols in groups if other == "early" else [first]:
                    guaranteed.extend(
                        [
                            forced(rows, full) + forced(full - rows, cols),
                            forced(full, cols) + forced(rows, full - cols),
                        ]
                    )
            bound = 1 - F(max(guaranteed), W)
            close(c["fixed_both_ns"][clock + "/" + other], float(bound))
            ceilings.append(bound)
    f = max(
        sum(forced(first, g) + forced(g - first, first) for g in groups),
        sum(forced(g, first) + forced(first, g - first) for g in groups),
    )
    close(c["fresh_ns"], 1 - f / W)
    ceilings.append(1 - F(f, W))
    for side, H in enumerate((m, list(map(list, zip(*m))))):
        out = []
        for key, g in enumerate(groups + [first]):
            rest = duals[f"{side}.{key}"]
            require(rest["matrix"] == [H[i] for i in sorted(full - g)], "bad unrestricted complement")
            restricted = forced(full, g) if side else forced(g, full)
            _, upper = bounds(rest)
            out.append(1 - (restricted + (1 - upper) * rest["classical"]["total"]) / W)
        for time, cap in (("early", min(out[:3])), ("late", out[3])):
            close(c["fixed_one_quantum"][str(side) + "/" + time], float(cap))
            ceilings.append(cap)
    close(c["ceiling"], float(max(ceilings)))
    require(score > max(ceilings), "adaptive strategy fails")
    print(
        f"Two beats: {float(score):.8f} > {float(max(ceilings)):.8f}. Exhausted {2**18:,} classical manuals."
    )


def dispatch():
    # Reconstruct the 16 held-out joint tables from the published launch aggregates.
    # The selector uses training and validation only. Here we check the chosen plan's
    # realized cost and the quantum upper certificate on each test context.
    for dataset in ("functions", "inference"):
        if dataset == "functions":
            t = read("data/azure-windows.json")
            root = read("results/dispatch.json")
            env = read("results/envelope.json")
        else:
            t = read("data/llm-windows.json")
            source = read("results/inference.json")
            root = source["default"]
            env = {
                "original": source["default_fixed"]["envelope"],
                "patched": source["default"]["envelope"],
            }
        require(
            t["delay_ms"] == 230 and t["deadline_ms"] == 4 and t["lag"] == 3 and t["frame_ms"] == 100,
            "wrong replay clocks",
        )
        require(root["split"] == [7, 3, 4] and len(t["blocks"]) == 14, "test split")
        held = [r for block in t["blocks"][10:] for r in block]
        for which in ("original", "patched"):
            ms = [[[0] * 6 for _ in range(6)] for _ in range(16)]
            for g, i, j, n in held:
                if i == 6 or j == 6:
                    continue
                sign = -1 if i // 2 == j // 2 else 1
                if which == "patched" and (i // 2, j // 2) == (1, 2):
                    sign = -sign
                ms[g][i][j] += n * sign
            result = env[which]
            floor = F()
            achievable = F()
            local_count = 0
            for g, m in enumerate(ms):
                if not any(v for r in m for v in r):
                    continue
                cert = result["certificates"][str(g)]
                require(cert["matrix"] == m, "wrong traffic")
                qmin, qmax = bounds(cert)
                achievable += cert["classical"]["total"] * (1 - qmin)
                local_count += cert["classical"]["total"] - cert["classical"]["won"]
                floor += cert["classical"]["total"] * (1 - qmax)
            close(float(achievable), result["achievable_misses"])
            require(local_count == result["local_floor"], "wrong local floor")
            if dataset == "inference":
                if which == "original":
                    require(achievable < 20 and floor > 19, "inference score interval")
                else:
                    require(local_count == 15 and achievable < 13, "patched inference")
            require(F(result["quantum_floor"]) == floor, "wrong quantum floor")
            if which == "original":
                original = floor
            else:
                if dataset == "functions":
                    plan = root["policies"]["classical"]
                    require(root["classical"]["patch"] == "2,3", "wrong patch")
                    misses = sum(
                        abs(w)
                        for g, m in enumerate(ms)
                        for i, r in enumerate(m)
                        for j, w in enumerate(r)
                        if w * plan[g][0][i] * plan[g][1][j] < 0
                    )
                    require(
                        misses == 100 and original > 664 and original > misses,
                        "unverified practical claim",
                    )
                    print(
                        f"Launch replay: patched plan {misses}, original quantum floor {float(original):.6f}"
                    )
                print(f"{dataset} patched quantum floor {float(floor):.6f}")


if __name__ == "__main__":
    switch()
    clocks()
    pulses()
    dispatch()
