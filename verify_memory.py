#!/usr/bin/env python3
"""Verify the calibrated receiver and wiring claims without the learner.

Read docs/memory.md for the analytic dimension-independent proof. These
independent computations check its uses and stress the qubit inequality.
"""

from __future__ import annotations

import csv
import json
from fractions import Fraction as F
from hashlib import sha256
from math import cos, exp, hypot, isclose, log, pi, sin, sqrt
from pathlib import Path
from random import Random

from verify import require, unique

ROOT = Path(__file__).resolve().parent
TRILLION = 10**12
D = (sqrt(2) - 1) / 4


def read(name):
    return json.loads((ROOT / name).read_text(), object_pairs_hook=unique)


def digest(v):
    return sha256(
        json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def close(a, b, tol=1e-11):
    require(isclose(a, b, abs_tol=tol, rel_tol=tol), f"{a} != {b}")


def check_cap(n, amount):
    # Compare an outward rounded integer to the radical by squaring.
    x = (4 * amount - 3 * TRILLION) * n + TRILLION
    require(0 < x - 4 * n and (x - 4 * n) ** 2 < 2 * TRILLION**2 < x * x, "bad quantum ceiling")


def wiring(records):
    """Use one indeterminate for each uniform output on the left.

    Mask bit zero denotes the target xy, and bit 1+r*k+c the independent
    left coin at (r,c). All equalities therefore hold simultaneously for
    every assignment of every random bit. Only the call prefix is needed.
    """
    require([r["links"] for r in records] == list(range(241)), "missing budget")
    k = 16
    checks = 0
    for rec in records:
        shape = rec["shape"]
        require(
            len(shape) == k
            and all(type(n) is int and 0 <= n <= k for n in shape)
            and shape == sorted(shape, reverse=True),
            "wrong Ferrers diagram",
        )
        require(
            sum(n - int(n > i) for i, n in enumerate(shape)) == rec["links"], "wrong resource count"
        )
        for row_call in range(k):
            for col_call in range(k):
                # The equation for a right output depends only on the right
                # output immediately below and the independent left coins.
                parity = 0
                column = [0] * k
                for r in range(row_call, -1, -1):
                    left = 1 << (1 + k * r)
                    if shape[r]:
                        parity ^= left
                    for c in range(min(col_call + 1, shape[r])):
                        bit = left << c
                        right = bit
                        if c < col_call and c + 1 < shape[r]:
                            right ^= bit << 1
                        if r < row_call:
                            right ^= column[c]
                        if (r, c) == (row_call, col_call):
                            right ^= 1
                        column[c] = right
                for v in column:
                    parity ^= v
                require(parity == int(col_call < shape[row_call]), "mask failed to cancel")
                checks += 1
    target = F(read("results/clocks.json")[4]["witness_fraction"])
    require(F(273, 320) < target < F(41, 48), "link threshold")
    print(f"Non-signalling wiring: {checks:,} symbolic prefixes. 99 fall short, 100 suffice.")


def variance_stress(count=20000):
    """Challenge the reduction to reflections with arbitrary biased qubit tests."""
    rng = Random(220712)

    def setting(t, inv):
        nz = rng.choice((-1, 1)) * (1 - rng.random() ** 5)
        a = rng.uniform(-pi, pi)
        length = rng.random() if rng.randrange(2) else 1.0
        constant = (1 - length) * rng.uniform(-1, 1)
        # State Schmidt imbalance sqrt(1-t) and transverse factor sqrt(t).
        transverse = length * sqrt(t * (1 - nz * nz))
        vector = (
            constant + length * inv * nz,
            transverse * cos(a),
            -transverse * sin(a),
            length * nz + constant * inv,
        )
        return vector, length * length * (1 - inv**2 * nz**2)

    for i in range(count):
        t = [rng.random() ** 5, 1 - rng.random() ** 5, 0, 1][i % 4]
        a, va = setting(t, sqrt(1 - t))
        b, vb = setting(t, sqrt(1 - t))
        best = 0
        for sign in (1, -1):
            c, x, y, z = (u + sign * v for u, v in zip(a, b))
            best += max(abs(c), hypot(x, y, z))
        require(best / 2 - 1 <= 4 * D * sqrt(va * vb) + 1e-12, "failed variance inequality")
    print(f"Variance inequality: {count:,} numerical challenges passed, including biased tests.")


def recompute(cal, plan, out):
    require(plan["calibration_sha256"] == digest(cal), "calibration changed")
    slots = plan["slots"]
    require(
        slots == out["chosen"] == [1, 2, 4, 5, 6, 8, 9, 13] and plan["uniform"] is True,
        "timing support",
    )
    k = len(slots)
    check_cap(k, plan["null_per_trillion"])
    require(plan["fixed_failure"] == "1/200" and plan["sequential_threshold"] == 200, "risk allocation")
    require(plan["bet_per_trillion"] == int(1e8 * plan["model_score"]) * 10000, "bet changed")
    require(
        plan["loss_answer"] == 1 and plan["alpha"] == "1/100" and plan["decision"] == "test", "rule"
    )
    require(
        all(cal[key] == plan[key] for key in ["step_ns", "deadline_ns", "isolation_ns"]), "time base"
    )
    require(set(map(int, plan["late"])) == set(slots) and len(plan["early"]) == 2, "local policies")
    require(len(cal["slots"]) == out["candidate_slots"] == 24, "candidate set")
    allowed = []
    predicted = expected = uncalibrated = 0
    sim = out["simulation"]
    require(
        sim
        == {
            "detector": 0.988,
            "availability": 0.965,
            "readout": 0.004,
            "late": 0.004,
            "visibility": 0.987,
            "coherence_ns": 11500,
            "step_ns": 100,
        },
        "device",
    )
    require(
        {v["slot"] for v in cal["slots"]} == set(range(1, 25)), "duplicate or missing calibration slot"
    )
    offsets = [
        sum((F(a, b) + F(c, d) - 1) / 4 for a, b, c, d in v["probes"])
        for v in cal["slots"]
        if v["slot"] * plan["step_ns"] + plan["deadline_ns"] < plan["isolation_ns"]
    ]
    common = max(map(abs, offsets))
    for r in cal["slots"]:
        j = r["slot"]
        if j * plan["step_ns"] + plan["deadline_ns"] >= plan["isolation_ns"]:
            require(j not in slots, "slot can receive a message")
            continue
        bias = 0
        matrix = []
        for a, b, c, d in r["probes"]:
            require(0 <= a <= b == 2048 and 0 <= c <= d == 2048, "bad probes")
            bias += (F(a, b) + F(c, d) - 1) / 4
            matrix.append(float(F(a, b) - F(c, d)))
        A, B, C, E = matrix
        frob2 = A * A + B * B + C * C + E * E
        bound = sqrt((frob2 + sqrt(max(0, frob2**2 - 4 * (A * E - B * C) ** 2))) / 2)
        factor = min(1, (1 - float(common)) / bound) if bound else 1
        allowed.append(0.5 + (float(bias) + factor * sqrt(frob2)) / 4)
        if j not in slots:
            continue
        eta = sim["detector"] * (1 - sim["late"])
        availability = sim["availability"]
        fallback = 1 - availability + availability * (1 - eta) ** 2
        scale = 0.72 if j in (3, 7, 10, 11) else 1
        contrast = (
            availability
            * eta**2
            * (1 - 2 * sim["readout"]) ** 2
            * sim["visibility"]
            * exp(-j / 115)
            * scale
        )
        phi = j * 0.73 + j * j * 0.004
        for x, alpha in enumerate(plan["early"]):
            for y, beta in enumerate(plan["late"][str(j)]):
                sign = (-1) ** (x * y)
                rx, ry = cos(alpha), sin(alpha)
                sx, sy = cos(beta), sin(beta)
                corr = A * rx * sx + B * rx * sy + C * ry * sx + E * ry * sy
                predicted += (1 + sign * (float(bias) + factor * corr)) / (8 * k)
                expected += (1 + sign * (fallback + contrast * cos(alpha - beta + phi))) / (8 * k)
                uncalibrated += (
                    1 + sign * (fallback + contrast * cos(x * pi / 2 - (1 - 2 * y) * pi / 4 + phi))
                ) / (8 * k)
    close(predicted, plan["model_score"])
    close(predicted, out["predicted"])
    close(expected, out["true_score"])
    close(uncalibrated, out["uncompensated"])
    require(len(allowed) == out["allowed"] == 17, "allowed timing horizon")
    allowed.sort(reverse=True)
    ceiling = max((sum(allowed[:j]) - D) / j - 0.75 for j in range(1, len(allowed) + 1))
    margin = predicted - 0.75 - D / k
    close(plan["model_margin_upper"], ceiling)
    close(plan["model_margin"], margin)
    close(plan["model_optimality_gap"], ceiling - margin)
    close(out["ceiling_gap"], ceiling - margin)
    require(0 <= ceiling - margin < 0.000013, "claimed fit gap")
    print(
        f"Receiver: fitted {predicted:.7f}, hidden model {expected:.7f}, independent ceiling {0.75 + D / k:.7f}"
    )


def check_inputs(draws, slots, report):
    from collections import Counter

    counts = Counter(draws)
    n = len(draws)
    cells = 4 * len(slots)
    require(
        n >= 10 * cells
        and set(counts) == {(j, x, y) for j in slots for x in range(2) for y in range(2)},
        "missing setting combinations",
    )
    require(cells == report["observed_cells"] == report["expected_cells"], "input coverage")
    penalty = log(2_000_000 * (cells + 1)) / 2
    require(
        all((v - n / cells) ** 2 <= n * penalty for v in counts.values()),
        "input frequency inconsistency",
    )
    repeats = sum(left == right for left, right in zip(draws, draws[1:]))
    require((repeats - (n - 1) / cells) ** 2 <= (n - 1) * penalty, "unexpected adjacent repetitions")
    require(
        not report["input_warnings"] and repeats == report["recurring_inputs"],
        "reported setting diagnostics",
    )


def audit_rows(folder, plan, out):
    draws = None
    for control, expected_wins in (
        ("learned", 6579),
        ("independent", 6236),
        ("local", 6179),
        ("uncompensated", 4045),
    ):
        report = out["audits"][control]
        name = "cpu.csv" if control == "learned" else f"cpu-{control}.csv"
        prev = None
        attempts = []
        peak = value = 10**24
        hits = losses = delays = wins = repeats = 0
        first = None
        with open(folder / name, newline="") as f:
            rows = csv.reader(f, strict=True)
            require(next(rows) == "seq,slot,x,y,herald,a,b,a_ns,b_ns".split(","), "ledger format")
            for n, row in enumerate(rows, 1):
                seq, j, x, y, ready, a, b, ta, tb = map(int, row)
                require(n == seq and j in plan["slots"] and x in (0, 1) and y in (0, 1), "bad schedule")
                attempts.append((j, x, y))
                repeats += int(prev == attempts[-1])
                prev = attempts[-1]
                require(ready in (0, 1) and (ready or a == b == 0), "absent pair")
                hits += ready
                product = 1
                for answer, t, start in [(a, ta, 0), (b, tb, j * plan["step_ns"])]:
                    if not answer:
                        require(t == -1, "loss timestamp")
                        losses += ready
                    else:
                        require(abs(answer) == 1 and t >= start, "illegal output")
                        if t - start > plan["deadline_ns"]:
                            delays += 1
                        else:
                            product *= answer
                won = product == (-1) ** (x * y)
                wins += won
                bet, cap = plan["bet_per_trillion"], plan["null_per_trillion"]
                ratio = F(bet, cap) if won else F(TRILLION - bet, TRILLION - cap)
                value = min(10**54, int(value * ratio))
                peak = max(peak, value)
                if value >= 2 * 10**26 and first is None:
                    first = n
        if draws is None:
            draws = attempts
        require(draws == attempts and len(attempts) == plan["attempts"] == 8192, "controls differ")
        require(
            digest(plan) == report["plan_sha256"] and report["source"] == "cpu-simulation", "provenance"
        )
        require(report["physical_evidence_verified"] is False, "no physical run")
        check_inputs(draws, plan["slots"], report)
        require(len(draws) == report["attempts"] and repeats == report["recurring_inputs"], "attempts")
        require(
            report["wins"] == wins == expected_wins and report["score"] == wins / len(draws), "wins"
        )
        require(
            report["unavailable"] == len(draws) - hits
            and report["late_outputs"] == delays
            and report["missing_detector_outputs"] == losses,
            "discarded trials",
        )
        require(
            first == report["first_crossing"] == (561 if control == "learned" else None),
            "stopping rule",
        )
        require(
            report["conditional_test"] == ("crossed" if first else "inconclusive"), "test conclusion"
        )
        lower = max(0.0, wins / len(draws) - sqrt(log(200) / (2 * len(draws))))
        close(lower, report["final_mean_lower"])
        close(max(0, lower - cap / TRILLION), report["additive_tolerance"])
        close(
            max(0, lower - cap / TRILLION) / (1 - cap / TRILLION),
            report["minimum_unrestricted_fraction"],
        )
        close(max(0, (lower - 0.75) / D), report["minimum_clock_guess"])
        # Invert the same final-length diagnostic independently. Count
        # all openings accessible at each candidate close under a shift.
        from math import isqrt

        n = len(draws)
        lower_units = max(0, wins * TRILLION // n - isqrt(5298317367 * 10**15 // (2 * n)) - 1)
        test = report["lookback"]
        require(test["mean_floor"] == lower_units, "incorrect confidence floor")
        late = plan["deadline_ns"]
        starts = [j * plan["step_ns"] for j in plan["slots"]]
        need = next(
            (
                j
                for j in range(1, len(starts) + 1)
                if (max(0, 4 * (lower_units - 1) - 3 * TRILLION) * len(starts) + TRILLION * j) ** 2
                < 2 * (TRILLION * j) ** 2
            ),
            None,
        )
        require(need == test["required_overlap"], "window pressure")
        length = test["minimum_ns"]
        if need is None:
            require(length is None, "out of model")
        else:

            def depth(t):
                return max(sum(b - t <= a + late <= b + late for b in starts) for a in starts)

            require(
                type(length) is int
                and length >= 0
                and depth(length) >= need
                and (length == 0 or depth(length - 1) < need),
                "lookback threshold",
            )
        close(peak / 10**24, report["peak_e"])
        close(value / 10**24, report["final_e"])
        close(cap / TRILLION, report["independent_supply_cap"])
        print(
            f"{control}: {wins}/{len(draws)}, {len(draws) - hits} unavailable, {losses} missed, {delays} late"
        )


def main():
    out = read("results/memory.json")
    clocks = read("results/clocks.json")
    require(len(clocks) == len(out["clocks"]) == 7, "clock coverage")
    for row, cell in zip(clocks, out["clocks"]):
        m = row["beats"] - 1
        require(m == cell["beats"] - 1 and F(cell["guess"]) == F(1, m), "guessing mass")
        require(cell["cap"] == row["independent_quantum_upper"], "inconsistent ceiling")
        check_cap(m, round(cell["cap"] * TRILLION))
        close(cell["necessary_contrast"], (1 + 4 * D / m) / sqrt(2))
        shape = row["non_signalling_layout"]
        require(
            len(shape) == m + 1
            and shape == sorted(shape, reverse=True)
            and all(type(v) is int and 0 <= v <= m + 1 for v in shape),
            "clock grid",
        )
        require(
            sum(v - int(v > i) for i, v in enumerate(shape))
            == row["fixed_links"] + 1
            == row["minimum_off_diagonal_boxes"],
            "off-diagonal links",
        )
    wiring(out["wiring"])
    variance_stress()
    plan = read("examples/memory/plan.json")
    recompute(read("examples/memory/calibration.json"), plan, out)
    audit_rows(ROOT / "examples/memory", plan, out)


if __name__ == "__main__":
    main()
