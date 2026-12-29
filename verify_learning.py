#!/usr/bin/env python3
"""Independent finite-data validation. No imports from the search or AI package."""

import json
from fractions import Fraction as F
from itertools import product
from math import log, sqrt
from pathlib import Path
from statistics import mean

from verify import require, unique
from verify_extensions import axis, compare, local_loss, rate, read


def constants():
    d = read("identification.json")
    require(len(d["cases"]) == 256, "missing ablations")
    for entry in d["summary"]:
        n = entry["episodes"]
        rows = [r for r in d["cases"] if r["n"] == n and r["log"] != 71]
        require(
            sorted((r["world"], r["log"]) for r in rows) == [(350 + i, 1000 + i) for i in range(32)],
            "wrong seeds",
        )
        compare(mean(r["program"] for r in rows), entry["program_mean"])
        require(
            sum(r["program"] > 14 / 15 for r in rows) == entry["program_above_fixed"], "wrong hit rate"
        )
        require(
            sum(r["conditional"] == "unique" for r in rows) == entry["unique"], "wrong unique total"
        )
        require(
            sum(abs(r["first_fit"] - (0.8 + sqrt(2) / 10)) < 1e-10 for r in rows)
            == entry["first_consistent_optimal"],
            "wrong structural optimum count",
        )
    print("Ablation totals reconcile for 32 worlds, 4 budgets and 2 seed treatments.")


def hypotheses(t):
    """Reconstruct every possible parity completion using independent row enumeration.

    Observed nonzero edges impose constraints. For a fixed template, enumerate all
    nine left signs and take one consistent right sign per column. A free column
    or any disagreement on a permitted cell defeats uniqueness.
    """
    seen = [(i, j, v > 0) for i, row in enumerate(t) for j, v in enumerate(row) if v]
    templates = []
    for late_index, f in product(range(3), range(2)):
        indices = {x: v for v, x in enumerate(i for i in range(3) if i != late_index)}
        labels = []
        for i in range(9):
            p, z = divmod(i, 3)
            labels.append((f ^ (z - 1)) if p == late_index and z else indices[p] if p != late_index and z == 0 else None)
        templates.append(labels)
    first = None
    for a, b in product(templates, repeat=2):
        if any((a[i] is None) != (b[j] is None) for i, j, _ in seen):
            continue
        for sign in product((-1, 1), repeat=9):
            right = [None] * 9
            for i, j, pos in seen:
                val = sign[i] * (1 if pos else -1) * (-1 if a[i] == b[j] == 1 else 1)
                if right[j] not in (None, val):
                    break
                right[j] = val
            else:
                if None in right:
                    return "ambiguous", None
                candidate = [
                    [
                        0
                        if (u is None) != (v is None)
                        else sign[i] * right[j] * (-1 if u == v == 1 else 1)
                        for j, v in enumerate(b)
                    ]
                    for i, u in enumerate(a)
                ]
                if first is None:
                    first = candidate
                elif first != candidate:
                    return "ambiguous", None
    return ("unique", first) if first is not None else ("contradiction", None)


def check_program(p):
    for side in range(2):
        v = p["policy"][side]
        times = p["times"][side]
        require(len(v) == 9 and len(times) == 3 and all(t in (0, 1) for t in times), "schedule")
        for k, d in enumerate(v):
            if times[k // 3] == int(bool(k % 3)):
                require(
                    type(d) is list and d[2] > 0 and all(type(u) is int for u in d) and axis(d, d) == 1,
                    "bad projector",
                )
            else:
                require(type(d) is int and abs(d) == 1, "must be deterministic")


def population():
    rows = read("holdout.json")
    require(
        sorted((r["seed"], r["dense"]) for r in rows) == list(product(range(350, 382), [False, True])),
        "case selection",
    )
    tests = [0, 0]
    conflicts = [0, 0]
    low = 1.0
    for row in rows:
        logt = row["training"]
        require(sum(sum(map(abs, r)) for r in logt) == 64, "training size")
        status, model = hypotheses(logt)
        require(row["fit"] == status, "conditional solution")
        if status != "unique":
            require("certificate" not in row, "selected ambiguous program")
            continue
        index = int(row["dense"])
        tests[index] += 1
        c, h, p = row["certificate"], row["counts"], row["program"]
        check_program(p)
        n = sum(sum(map(abs, r)) for r in h)
        require(n == c["trials"] == 25000 and c["alpha"] == 0.05 / 64, "coverage")
        require(c["visibility"] == "97/100" and c["unit_price"] == "1/500", "costs")
        bad = sum(abs(v) for i, r in enumerate(h) for j, v in enumerate(r) if model[i][j] * v <= 0)
        require(bad == row["contradicting_trials"], "contradictions")
        conflicts[index] += int(bad > 0)
        empirical = 1 - F(local_loss(h, range(9), range(9)), n)
        win = rate(h, *p["policy"], contrast=F(97, 100))
        lower = float(win - empirical - F(1, 500)) - sqrt(2 * log(64 / 0.05) / n)
        compare(c["achievable"], float(win))
        compare(c["empirical_classical"], float(empirical))
        compare(c["lower"], lower)
        require(lower > 0, "performance result")
        low = min(low, lower)
    require(tests == [27, 19] and conflicts == [0, 19], "wrong outcomes")
    print(
        "64 training logs. Unique fits",
        tests,
        "contradicted",
        conflicts,
        "smallest positive lower bound",
        low,
    )


def archive():
    data = json.loads(
        (Path(__file__).resolve().parent / "data/zurich.json").read_text(), object_pairs_hook=unique
    )
    counts = data["counts"]
    require(len(counts) == 4 and sum(map(sum, counts)) == 2**20, "archive count")
    correlations = [F(a - b - c + d, a + b + c + d) for a, b, c, d in counts]
    S = sum(correlations) - 2 * correlations[1]
    require(round(float(S), 4) == 2.0747, "historic CHSH")
    require(
        all(correlations[i] ** 2 + correlations[i + 2] ** 2 <= 1 for i in (0, 1)),
        "orthogonal realization",
    )
    for name, w in read("transfer-hardware.json").items():
        m = read("contrarian.json")[name]["matrix"]
        x = w["wiring"]
        W = sum(sum(map(abs, r)) for r in m)
        s = F()
        for side, k in enumerate(("left", "right")):
            for i, (u, sig) in enumerate(x[k]):
                require(sig in (-1, 1) and u in (-1, 0, 1), "wrong sign or setting")
                require((u != -1) == (int(bool(i % 3)) == x["times"][side][i // 3]), "illegal setting")
        for i, r in enumerate(m):
            for j, e in enumerate(r):
                a, f = x["left"][i]
                b, g = x["right"][j]
                if min(a, b) >= 0:
                    s += e * f * g * correlations[a * 2 + b]
                elif a == b:
                    s += e * f * g
        actual = (1 + s / W) / 2
        require(actual == F(w["projection"]["exact"]), "hardware projection")
        print("Historic count projection", name, round(float(actual), 9))


def expedition():
    r = read("expedition.json")
    # Forward law over remaining stock and weather, independent of backward induction.
    for name, key in (("policy", "fitted"), ("reference", "optimal")):
        states = {(2, 0): F(1)}
        reward = 0
        for t in range(7):
            after = {}
            for (stock, weather), prob in states.items():
                use = r[name][t][stock][weather]
                require(use in (0, 1) and use <= stock, "pair overdraw")
                reward += float(prob) * r["reward"][t][weather][use]
                for j, w in enumerate(r["routes"][weather]["next"]):
                    event = (stock - use, j)
                    after[event] = after.get(event, F(0)) + prob * w / 10
            states = after
        require(sum(states.values()) == 1, "weather mass")
        compare(reward, r["values"][key])
    print("Seven-leg expected cargo", r["values"])


if __name__ == "__main__":
    constants()
    population()
    archive()
    expedition()
