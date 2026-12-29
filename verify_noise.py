#!/usr/bin/env python3
"""Exact verifier for selective Bell measurements and settled-traffic certificates.

Consumes JSON, uses no trainer, and checks each hidden measurement pattern
against a reconstructed upper bound. See docs/noise.md for the physical scope.
"""

from __future__ import annotations

import json
import math
import sys
from bisect import bisect_right
from fractions import Fraction as F
from itertools import product
from pathlib import Path

from verify import integer, require, unique
from verify_lab import bounds, read
from verify_online import inputs, policies, signed


def predicate(x):
    if type(x) is int:
        require(x in (-1, 1), "ordinary bit")
    else:
        require(type(x) is list and len(x) == 3 and all(integer(v) for v in x), "axis")
        a, b, d = x
        require(d > 0 and a * a + b * b == d * d, "unit")


def bias(m, policy, vis):
    ahead = F()
    require(len(policy) == len(m) + len(m[0]), "two local tables")
    for x in policy:
        predicate(x)
    for i, row in enumerate(m):
        for j, w in enumerate(row):
            x, y = policy[i], policy[len(m) + j]
            if type(x) is int and type(y) is int:
                ahead += w * x * y
            elif type(x) is list and type(y) is list:
                ahead += w * vis * F(x[0] * y[0] + x[1] * y[1], x[2] * y[2])
    return ahead


def best(sub):
    if not sub or not sub[0]:
        return 0
    return max(
        sum(abs(sum(x * y for x, y in zip(row, v))) for row in sub)
        for v in product((-1, 1), repeat=len(sub[0]))
    )


def certify_file(obj):
    require(obj["format"] == "blackout.qubit/1", "format")
    v = F(obj["visibility"])
    require(0 <= v <= 1 and v.denominator.bit_length() <= 256, "visibility")
    c = obj["full"]
    m = c["matrix"]
    n, k = len(m), len(m[0])
    require(n <= 6 and k <= 6, "scope")
    lo, hi = bounds(c)
    w = c["classical"]["total"]
    local = F(c["classical"]["won"], w)
    lower = F(obj["lower"])
    upper = F(obj["upper"])
    require(local == F(obj["local"]) and local <= lower <= upper <= 1, "score range")
    require(
        F(obj["all_spin_lower"]) == (1 - v) / 2 + v * lo
        and F(obj["all_spin_upper"]) == (1 - v) / 2 + v * hi,
        "unconditional score",
    )
    require(lower == F(w + bias(m, obj["actions"], v), 2 * w), "physical strategy")
    require(
        obj["selected"] == [i for i, act in enumerate(obj["actions"]) if type(act) is list],
        "reported measurement pattern",
    )
    require(
        obj["decision"]
        == ("advantage" if lower > local else "tie" if upper == local else "unresolved"),
        "wrong verdict",
    )
    require(upper >= (1 - v) / 2 + v * hi, "unconditional upper bound")
    restrictions = {}
    for row in obj["additional"]:
        sel = tuple(row["selected"])
        require(
            all(type(x) is int and 0 <= x < n + k for x in sel)
            and sel == tuple(sorted(set(sel)))
            and sel not in restrictions,
            "duplicate support",
        )
        sub = [[e for j, e in enumerate(line) if n + j in sel] for i, line in enumerate(m) if i in sel]
        proof = row["witness"]
        require(proof["matrix"] == sub, "submatrix mismatch")
        _, up = bounds(proof)
        restrictions[sel] = (2 * up - 1) * proof["classical"]["total"]
    nonzero = [i for i, row in enumerate(m) if any(row)] + [
        j + n for j, col in enumerate(zip(*m)) if any(col)
    ]
    require(obj["support_patterns"] == 2 ** len(nonzero), "missing pattern")
    if not c["advantage"]:
        require(lower == upper == local, "no ideal advantage")
        return local, lower, upper
    # The candidate does not tell this checker which supports were pruned.
    # Recompute each cut, then the principal-minor dual, then the exact
    # optimum for any deterministic remainder. A simple bound is allowed
    # only when the arithmetic *already* puts the mask below the claim.
    diagonal = c["dual"]["diagonal"]
    scale = c["dual"]["scale"]
    cap = (2 * upper - 1) * w
    edges = [(i, j + n, abs(v)) for i, row in enumerate(m) for j, v in enumerate(row) if v]
    for bits in product((0, 1), repeat=len(nonzero)):
        ports = tuple(a for a, active in zip(nonzero, bits) if active)
        if len(ports) == len(nonzero):
            continue
        if sum(x < n for x in ports) < 2 or sum(x >= n for x in ports) < 2:
            continue
        active = set(ports)
        spins = static = 0
        for i, j, t in edges:
            if i in active and j in active:
                spins += t
            elif i not in active and j not in active:
                static += t
        if static * v.denominator + spins * v.numerator <= cap * v.denominator:
            continue
        possible = min(F(spins), F(sum(diagonal[i] for i in active), 2 * scale))
        if static + v * possible <= cap:
            continue
        if ports in restrictions:
            possible = min(possible, restrictions[ports])
        ordinary = [
            [x for j, x in enumerate(row) if j + n not in active]
            for i, row in enumerate(m)
            if i not in active
        ]
        require(best(ordinary) + v * possible <= cap, f"mask {ports} left open")
    return local, lower, upper


def close(a, b):
    require(math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-10), f"{a} versus {b}")


def replay(ds, trace, rows, case, swap):
    total = trace["windows"]
    require(
        (len(trace["blocks"]), trace["frame_ms"], trace["deadline_ms"], trace["delay_ms"], trace["lag"])
        == (14, 100, 4, 230, 3),
        "source timing",
    )
    require(case["availability"] == 0.2 and case["late_update"] is False, "offer or timing")
    require(case["fabric"] == [[-1, 1, 1], [1, -1, 1], [1, 1, -1]], "base fabric")
    require(
        case["device"]
        == dict(
            visibility=0.97,
            readout=0.01,
            hold_us=10,
            coherence_us=1000,
            supply_hz=2,
            launch_us=500,
            measure_us=40,
            price=0.0002,
            offer_price=0.0002,
        ),
        "hardware and charges",
    )
    require(
        case["protocol"] == "settled simultaneous launch" and case["lag"] == 3, "observation contract"
    )

    def cut(b):
        return (b * total + 13) // 14

    periods = [[0, cut(6)], [cut(7), cut(9)], [cut(10), total]]
    require(case["ranges"] == periods, "settlement")
    times = [r[0] + 3 for r in rows]
    anchors = [9] + [3 * (x // 2) + y // 2 for _, _, x, y in rows]

    def build(interval):
        a, b = interval
        m = [[[0] * 6 for _ in range(6)] for _ in range(10)]
        exposures = [0] * 10
        for h, left, r in zip(anchors, [0] + times, times + [total]):
            exposures[h] += max(0, min(r, b) - max(left, a))
        require(sum(exposures) == b - a, "exposures")
        for tick, _, x, y in rows:
            if a <= tick < b:
                key = anchors[bisect_right(times, tick)]
                m[key][x][y] += 1
        return m, exposures

    (fit, fitcount), (val, valcount), (test, occupancy) = map(build, periods)

    def convert(ms, patch):
        return [
            [[signed(i, j, patch) * v for j, v in enumerate(row)] for i, row in enumerate(g)]
            for g in ms
        ]

    def loss(ms, manual):
        return sum(
            abs(w)
            for matrix, (left, right) in zip(ms, manual)
            for i, row in enumerate(matrix)
            for j, w in enumerate(row)
            if w * left[i] * right[j] < 0
        )

    best_row = None
    options = [None] + (list(product(range(3), repeat=2)) if swap else [])
    require(len(case["selection"]) == len(options), "choices")
    for patch, stored in zip(options, case["selection"]):
        label = "as built" if patch is None else f"{patch[0] + 1},{patch[1] + 1}"
        tables = {k: tab[:10] for k, tab in policies(convert(fit, patch))}
        tables["anchor"] = []
        for h in range(9):
            x, y = divmod(h, 3)
            tables["anchor"].append(
                (
                    [signed(i, 2 * y, patch) for i in range(6)],
                    [signed(2 * x, j, patch) * signed(2 * x, 2 * y, patch) for j in range(6)],
                )
            )
        tables["anchor"].append(tables["class only"][0])
        scores = {k: loss(convert(val, patch), v) for k, v in tables.items()}
        require(stored == dict(patch=label, validation=scores), "validation controls")
        p = min(scores, key=scores.get)
        if best_row is None or scores[p] < best_row[0]:
            best_row = (scores[p], label, p, patch, tables)
    misses, label, kind, patch, tables = best_row
    require(
        (case["validation"], case["patch"], case["policy"]) == (misses, label, kind), "patch selection"
    )
    frozen = [[list(x), list(y)] for x, y in tables[kind]]
    require(case["local_tables"] == frozen, "stored local tables")
    fit, val, test = (convert(part, patch) for part in (fit, val, test))
    conservative = F(case["visibility_lower"])
    actual = 0.97 * 0.98**2 * math.exp(-0.01)
    close(actual, case["contrast"])
    rounded = F(math.floor(actual * 10**9), 10**9)
    require(
        conservative == rounded and F(case["visibility_upper"]) == rounded + F(1, 10**9),
        "contrast endpoints",
    )
    train = {}
    require(
        set(case["fit_proofs"]) == {str(i) for i, m in enumerate(fit) if any(any(row) for row in m)},
        "training evidence",
    )
    for i, m in enumerate(fit):
        w = sum(abs(z) for row in m for z in row)
        if not w:
            continue
        doc = case["fit_proofs"][str(i)]
        require(
            doc["full"]["matrix"] == m and F(doc["visibility"]) == conservative,
            "unrelated training proof",
        )
        local_rate, attained, _ = certify_file(doc)
        if w * (attained - local_rate) > F(fitcount[i], 5000):
            train[str(i)] = doc["actions"]
    require(
        case["train_gate"] == list(map(int, train)) and train == case["train_actions"], "training gate"
    )
    offers = F(sum(valcount), 5) if train else F()
    used = consumed = delta = F()
    for group, acts in train.items():
        g = int(group)
        m = val[g]
        w = sum(abs(z) for row in m for z in row)
        base = loss([m], [frozen[g]])
        used += F(valcount[g], 5)
        consumed += F(w, 5)
        # Use the physical contrast for evaluation. Plans were fitted
        # earlier at the lower endpoint. No current messages are used.
        delta += F(base, 5) - (w - bias(m, acts, F(str(actual)))) / 10
    charge = (used + offers) / 5000
    validation = dict(
        misses=misses - delta,
        offers=offers,
        pairs=used,
        paired=consumed,
        fees=charge,
        net=delta - charge,
    )
    for field, t in validation.items():
        close(case["validation_gate"][field], float(t))
    require(delta <= charge, "active validation gate would require a new deployment calculation")
    local_misses = loss(test, tables[kind])
    require(
        case["by_rule"] == {k: loss(test, v) for k, v in tables.items()}
        and local_misses == case["local"],
        "test controls",
    )
    require(
        case["deployed_gate"] == []
        and case["deployed_actions"] == {}
        and case["hybrid"] == dict(misses=local_misses, offers=0, pairs=0, paired=0, fees=0, net=0),
        "claimed no-pair policy",
    )
    cap = case["capacity"]
    vis = F(case["visibility_upper"])
    contrast = 0.97 * 0.98**2 * math.exp(-0.01)
    close(contrast, case["contrast"])
    require(contrast <= float(vis) <= contrast + 1.001e-9, "cap must round outward")
    states = [h for h, m in enumerate(test) if any(any(r) for r in m)]
    require(states == [r["state"] for r in cap["contexts"]], "states")
    floor = achievable = local = low = feasible = saving = paired = F()
    for row in cap["contexts"]:
        h = row["state"]
        w = sum(abs(x) for r in test[h] for x in r)
        pr = row["proof"]
        require(pr["full"]["matrix"] == test[h] and F(pr["visibility"]) == vis, "wrong game")
        c, _, u = certify_file(pr)
        conditional = (1 + bias(test[h], pr["actions"], conservative) / w) / 2
        lower_policy = max(c, conditional)
        require(
            row["action"] == ("spin table" if conditional > c else "local"),
            "decision at lower endpoint",
        )
        before, after = bounds(pr["full"])
        require(
            row["windows"] == occupancy[h] and row["paired"] == w and row["local"] == w * (1 - c),
            "timing or local count",
        )
        require(
            row["selective"]
            == ("advantage" if lower_policy > c else "tie" if u == c else "unresolved"),
            "mask result",
        )
        for field, z in (
            ("ideal_floor", after),
            ("ideal_strategy", before),
            ("noisy_floor", u),
            ("noisy_strategy", lower_policy),
        ):
            close(float(w * (1 - z)), row[field])
        local += w * (1 - c)
        floor += w * (1 - after)
        achievable += w * (1 - before)
        low += w * (1 - u)
        feasible += w * (1 - lower_policy)
        paired += w
        saving += max(0, w * (u - c) - F(occupancy[h], 5000))
    require(
        local == cap["local"] and low == F(cap["noisy_floor"]) and floor == F(cap["ideal_floor"]),
        "floors",
    )
    require(case["test_frames"] == sum(occupancy) and case["paired"] == paired, "volume")
    close(float(achievable), cap["ideal_strategy"])
    close(float(feasible), cap["noisy_strategy"])
    require(saving <= F(sum(occupancy), 5000) and cap["max_net"] == 0, "offer price")
    print(
        f"{ds} {label} · selected {local_misses}, hindsight {int(local)}, "
        f"ideal ≥ {float(floor):.6f}, noisy ≥ {float(low):.6f}",
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for file in sys.argv[1:]:
            doc = json.loads(Path(file).read_text(), object_pairs_hook=unique)
            print(file, *map(float, certify_file(doc)))
    else:
        demo = read("results/selective.json")
        c, left, u = certify_file(demo)
        require(F(demo["all_spin_upper"]) < c < left <= u, "selective gain")
        print("Measure-or-skip example", *map(float, (c, left, u)), flush=True)
        results = read("results/recency.json")
        for tag in ("llm", "azure"):
            traffic, events = inputs(tag)
            for suffix in ("fixed", "swapped"):
                replay(tag, traffic, events, results[tag + "_" + suffix], suffix == "swapped")
