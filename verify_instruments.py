#!/usr/bin/env python3
"""Check IBM shot aggregates, local models and cross-schedule instrument transfer."""

from __future__ import annotations

import math
from fractions import Fraction as F
from itertools import product

from verify import require
from verify_lab import close, read

CHOICES = tuple(product((-1, 0, 1), (1, -1)))


def statistics(row, record):
    bins = row["equal_by_repeat_and_setting"]
    require(
        len(bins) == 6
        and all(
            len(line) == 4 and all(type(v) is int and 0 <= v <= 1024 for v in line) for line in bins
        ),
        "bins",
    )
    totals = list(map(sum, zip(*bins)))
    model = record["data"]
    require(
        model
        == {"format": "blackout.instrument/1", "same": totals, "total": [6144] * 4, "invert": True},
        "raw score",
    )
    v = [F(3072 - m, 3072) for m in totals]
    frame = record["frame"]
    require(v == list(map(F, frame["correlations"])), "correlation")
    require(frame["orthogonal_frame"] and max(v[k] ** 2 + v[k + 2] ** 2 for k in (0, 1)) <= 1, "frame")
    # Exhaust the odd sign products by choosing the final sign from the first three.
    rules = [(a, b, c, -a * b * c) for a, b, c in product([-1, 1], repeat=3)]
    score = max(sum(x * y for x, y in zip(v, r)) for r in rules)
    require(score == F(frame["maximum_chsh"]) and tuple(frame["parity"]) in rules, "Bell functional")
    require(score == sum(a * b for a, b in zip(v, frame["parity"])), "attained Bell value")
    rate = (4 + score) / 8
    require(
        rate == F(frame["best_score"]) and (3 + 2 * rate) / 5 == F(record["forecast_projection"]),
        "projection",
    )
    require(record["physical_forecast_test"] is False, "provenance")
    close(float(4 * rate - 3) / (math.sqrt(2) - 1), record["implied_bonus_ratio"])
    expect = next((n for n in range(1, 65) if 0.75 + (math.sqrt(2) - 1) / (4 * n) < rate), None)
    require(record["clock_crossover"] == expect, "clocks")
    corners = [(1, u, t, u * t) for t in (1, -1) for u in (1, -1)]
    # Hadamard coordinates in the published H ordering.
    coeff = [
        sum(a * b for a, b in zip(v, c)) / 4 for c in (corners[0], corners[2], corners[1], corners[3])
    ]
    require(
        list(map(F, frame["coordinates"])) == coeff and F(frame["l1"]) == sum(map(abs, coeff)),
        "incorrect local model coordinates",
    )
    interval = record["interval"]
    require(interval["alpha"] == 0.05 and interval["directions"] == 32, "budget")
    eps = math.sqrt(math.log(640) / 49152)
    close(interval["radius"], eps)
    close(interval["lower"], float(rate) - eps)
    close(interval["upper"], float(rate) + eps)
    require(frame["local"] is (rate <= F(3, 4)), "local")
    if frame["local"]:
        require(interval["upper"] < 0.75, "unclear local projection")
        explicit = [F()] * 4
        weight = F()
        for plan in frame["mixture"]:
            a, b = plan["left"], plan["right"]
            z = F(plan["probability"])
            require(z >= 0 and len(a) == len(b) == 2 and set(a + b) <= {1, -1}, "invalid plan")
            for k in range(4):
                explicit[k] += z * a[k // 2] * b[k % 2]
            weight += z
        require(weight == 1 and explicit == v, "invalid mixture")
    else:
        require(not frame["mixture"] and interval["lower"] > 0.75, "unclear violation")
    return v


def objective(m, v, policy):
    a, b = policy
    require(len(a) == len(b) == 3 and all(tuple(x) in CHOICES for x in a + b), "program")
    numerator = F()
    for i, (x, na) in enumerate(a):
        for j, (y, nb) in enumerate(b):
            term = 1 if x == y == -1 else 0 if min(x, y) < 0 else v[x * 2 + y]
            numerator += m[i][j] * na * nb * term
    return (1 + numerator / 77) / 2


def exhaustive(m, v):
    # All 46,656 joint wirings, computed as integer payoffs.
    factor = 3072
    corr = [
        [
            s * t * (factor if x == y == -1 else 0 if min(x, y) < 0 else int(v[x * 2 + y] * factor))
            for y, t in CHOICES
        ]
        for x, s in CHOICES
    ]
    triples = list(product(range(6), repeat=3))
    top = max(
        sum(m[i][j] * corr[a[i]][b[j]] for i in range(3) for j in range(3))
        for a in triples
        for b in triples
    )
    return F(77 * factor + top, 154 * factor)


if __name__ == "__main__":
    archive = read("data/ibm.json")
    study = read("results/instruments.json")
    require(archive["revision"] == "9a9f0f62118006b32767882374d22331c58180e8", "source revision")
    require(
        archive["shots_per_setting_repeat"] == 1024
        and archive["settings"] == ["a0b0", "a0b1", "a1b0", "a1b1"],
        "conventions",
    )
    require(len(study["series"]) == 4 and study["total"] == 4 * 6 * 4 * 1024, "outcome total")
    for backend in ("fez", "torino"):
        first, second = [backend + "_" + name for name in ("roundrobin", "blocked_static")]
        a, b = [statistics(archive["series"][name], study["series"][name]) for name in [first, second]]
        trial = study["transfer"][backend]
        program = trial["program"]
        m = program["matrix"]
        require(m == [[4, 4, 1], [4, -4, 0], [0, 0, 60]] and F(program["local"]) == F(73, 77), "matrix")
        require(
            program["frame"] == study["series"][first]["frame"]
            and program["table"] == study["series"][first]["data"]
            and trial["evaluation"] == study["series"][second]["data"],
            "source split",
        )
        require(program["physical_run"] is False, "execution claim")
        x, y = [objective(m, r, program["controllers"]) for r in (a, b)]
        require(x == F(program["projected"]) == exhaustive(m, a), "stronger training policy")
        require(y == F(trial["fixed_plan_projection"]), "transfer")
        require(program["decision"] == ("candidate" if x > F(73, 77) else "local"), "decision")
        print(backend, "projection after freezing", float(y), "classical", float(F(73, 77)))
