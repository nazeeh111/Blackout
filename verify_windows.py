#!/usr/bin/env python3
"""Check overlapping-window certificates without importing the planner.

For an external calibration fit give the proof first, then the calibration.
See docs/windows.md for the independent-arrival assumption.
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from math import cos, isfinite, sin, sqrt
from pathlib import Path

from verify import require, unique

P = 10**12
ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def nat(v, high=10**18):
    return type(v) is int and 0 <= v <= high


def same(obj, expected):
    require(type(obj) is type(expected), "wrong type")
    if type(expected) is dict:
        require(obj.keys() == expected.keys(), "unexpected fields")
        for k, v in expected.items():
            same(obj[k], v)
    elif type(expected) is list:
        require(len(obj) == len(expected), "wrong length")
        for x, y in zip(obj, expected):
            same(x, y)
    else:
        require(obj == expected, "wrong value")


def nonnegative(a, b):
    # a + b sqrt(2) >= 0, without ever rounding sqrt(2)
    if a < 0:
        return b > 0 and a * a < 2 * b * b
    return b >= 0 or a * a > 2 * b * b


def summary(row, peak, mass, score, **more):
    upper = row["fresh_upper"]
    require(nat(upper, P), "fresh endpoint")
    v = (4 * upper - 3 * P) * mass + P * peak
    require(v - 4 * mass > 0 and (v - 4 * mass) ** 2 < 2 * (P * peak) ** 2 < v * v, "fresh rounding")
    same(
        row,
        dict(fresh_upper=upper, stored_floor=score // mass, margin_lower=score // mass - upper, **more),
    )


def check(doc):
    require(
        type(doc) is dict
        and set(doc) == {"format", "spec", "given", "optimized", "price_numerators"}
        and doc["format"] == "blackout.window-proof/1",
        "proof format",
    )
    spec = doc["spec"]
    require(
        type(spec) is dict
        and set(spec) == {"format", "windows", "isolation_ps"}
        and spec["format"] == "blackout.windows/1"
        and nat(spec["isolation_ps"]),
        "window format",
    )
    rows = spec["windows"]
    require(type(rows) is list and 1 <= len(rows) <= 128, "count")
    for v in rows:
        require(type(v) is list and len(v) == 4 and all(nat(x) for x in v), "window coordinates")
        a, b, q, w = v
        require(
            a <= b < spec["isolation_ps"]
            and 1 <= w <= 10**9
            and max(0, 4 * q - 2 * P) ** 2 <= 2 * P**2,
            "horizon, score or weight",
        )
    timeline = {}
    for a, b, _, w in rows:
        timeline[a] = timeline.get(a, 0) + w
        timeline[b + 1] = timeline.get(b + 1, 0) - w
    peak = current = 0
    for t in sorted(timeline):
        current += timeline[t]
        if current > peak:
            peak = current
            where = t
    mass = sum(r[3] for r in rows)
    summary(
        doc["given"],
        peak,
        mass,
        sum(q * w for _, _, q, w in rows),
        peak_ps=where,
        covered_weight=peak,
        total_weight=mass,
        peak_before_any_close=all(b >= where for _, b, _, _ in rows),
    )
    out = doc["optimized"]
    keep = out["uniform_indices"]
    require(
        type(keep) is list
        and 1 <= len(keep) <= len(rows)
        and all(nat(i, len(rows) - 1) for i in keep)
        and len(set(keep)) == len(keep),
        "chosen indices",
    )
    for i, j in zip(keep, keep[1:]):
        require(rows[i][1] < rows[j][0], "overlapping or unsorted choice")
    k = len(keep)
    total = sum(rows[i][2] for i in keep)
    summary(
        out,
        1,
        k,
        total,
        uniform_indices=keep,
        decision="model clears" if max(0, 4 * total - (3 * k - 1) * P) ** 2 > 2 * P * P else "hold",
    )
    prices = doc["price_numerators"]
    require(type(prices) is list and 1 <= len(prices) <= len(rows), "price count")
    for p in prices:
        require(
            type(p) is list
            and len(p) == 3
            and nat(p[0], spec["isolation_ps"] - 1)
            and all(type(x) is int and abs(x) < 10**25 for x in p[1:])
            and nonnegative(p[1], p[2]),
            "negative or malformed price",
        )
    require(
        4 * sum(a for _, a, _ in prices) == -k * P and 4 * sum(b for _, _, b in prices) == k * P,
        "wrong dual objective",
    )
    for left, right, q, _ in rows:
        u, v = 4 * (total - k * q) + P, -P
        for t, a, b in prices:
            if left <= t <= right:
                u += 4 * a
                v += 4 * b
        require(nonnegative(u, v), "one window remains uncovered")
    return out


def axes(v):
    return (
        type(v) is list
        and len(v) == 2
        and all(type(x) in (int, float) and isfinite(x) and abs(x) < 10 for x in v)
    )


def check_fit(doc, cal):
    require(
        type(cal) is dict
        and set(cal) == {"format", "source", "run", "isolation_ns", "slots", "step_ns", "deadline_ns"}
        and type(cal["run"]) is str
        and 1 <= len(cal["run"].strip()) <= 128,
        "calibration header",
    )
    captured = sha256(
        json.dumps(cal, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    require(
        doc["format"] == "blackout.window-fit/1"
        and set(doc)
        == {"format", "receiver", "sender", "extra_ps", "source", "proof", "calibration_sha256"}
        and doc["calibration_sha256"] == captured
        and doc["source"] == cal["source"]
        and nat(doc["extra_ps"])
        and axes(doc["sender"]),
        "fit",
    )
    require(
        cal["format"] == "blackout.calibration/1"
        and cal["source"] in ("external-unverified", "cpu-simulation")
        and nat(cal["step_ns"], 10**12)
        and nat(cal["deadline_ns"], cal["step_ns"] - 1)
        and cal["deadline_ns"] > 0
        and nat(cal["isolation_ns"], 10**15)
        and type(cal["slots"]) is list
        and 1 <= len(cal["slots"]) <= 128,
        "calibration",
    )
    result = check(doc["proof"])
    start = cal["step_ns"] * 1000
    end = cal["isolation_ns"] * 1000
    readout = cal["deadline_ns"] * 1000
    spec = doc["proof"]["spec"]
    require(spec["isolation_ps"] == end, "horizon")
    bases = {}
    g = 0
    for row in cal["slots"]:
        require(
            type(row) is dict
            and set(row) == {"slot", "probes"}
            and type(row["probes"]) is list
            and all(type(entry) is list and len(entry) == 4 for entry in row["probes"]),
            "probe structure",
        )
        j = row["slot"]
        require(nat(j, 10**6) and j and j not in bases and len(row["probes"]) == 4, "calibration row")
        matrix = []
        bias = F()
        for a, b, c, d in row["probes"]:
            require(nat(b, 10**9) and b and nat(d, 10**9) and d and nat(a, b) and nat(c, d), "counts")
            matrix.append(float(F(a, b) - F(c, d)))
            bias += (F(a, b) + F(c, d) - 1) / 4
        if start * j + readout < end:
            g = max(g, abs(float(bias)))
        bases[j] = (matrix, float(bias))
    active = sorted(j for j in bases if start * j + readout + doc["extra_ps"] < end)
    require(len(spec["windows"]) == len(doc["receiver"]) == len(active), "eligible timers")
    for j, w, control in zip(active, spec["windows"], doc["receiver"]):
        require(
            w[0] == start * j and w[1] == start * j + readout + doc["extra_ps"] and w[3] == 1,
            "response window",
        )
        require(
            set(control) == {"slot", "axes"}
            and type(control["slot"]) is int
            and control["slot"] == j
            and axes(control["axes"]),
            "receiver",
        )
        (a, b, c, d), bias = bases[j]
        norm = sqrt(
            (
                (a * a + b * b + c * c + d * d)
                + sqrt((a * a + b * b - c * c - d * d) ** 2 + 4 * (a * c + b * d) ** 2)
            )
            / 2
        )
        scale = min(1, (1 - g) / norm) if norm else 1
        expected = 0
        for x, y in product(range(2), repeat=2):
            u = doc["sender"][x]
            v = control["axes"][y]
            effect = cos(u) * (a * cos(v) + b * sin(v)) + sin(u) * (c * cos(v) + d * sin(v))
            expected += (1 + (-1) ** (x * y) * (bias + scale * effect)) / 8
        require(-0.005 < expected * P - w[2] < 1.005, "score inconsistent with the calibrated axes")
    return result


def main():
    if len(sys.argv) > 1:
        require(len(sys.argv) in (2, 3), "usage: verify_windows.py PROOF [CALIBRATION]")
        proof = read(sys.argv[1])
        print(check_fit(proof, read(sys.argv[2])) if len(sys.argv) == 3 else check(proof))
        return
    results = read(ROOT / "results/windows.json")
    cal = read(ROOT / "examples/memory/calibration.json")
    require(
        [p["extra_ps"] for p in results["fitted"]] == [0, 29999, 30000, 40000, 145000, 850000], "stress"
    )
    for fitted in results["fitted"]:
        out = check_fit(fitted, cal)
        print(fitted["extra_ps"], "ps", len(out["uniform_indices"]), "slots", out["margin_lower"] / P)
    test = results["archival_model"]
    ordered = read(ROOT / "data/zurich.json")["counts"]
    q = (
        sum(
            F(row[0] + row[3] if idx != 1 else row[1] + row[2], sum(row))
            for idx, row in enumerate(ordered)
        )
        / 4
    )
    require(q == F(test["archive_expected"]) and test["no_new_run"] is True, "archived score")
    check(test["schedule"])
    spec = read(ROOT / "examples/windows.json")
    same(spec, test["schedule"]["spec"])
    same(
        spec,
        {
            "format": "blackout.windows/1",
            "isolation_ps": 109489,
            "windows": [[t, t + 107400, int(P * q), 1] for t in range(0, 2160, 180)],
        },
    )
    m = test["slots"]
    require(
        type(m) is int and (1 + (m - 1) * (4 * q - 3)) ** 2 < 2 < (1 + m * (4 * q - 3)) ** 2,
        "minimum slots",
    )
    require(
        test["min_horizon_ps"] == m * 107401 and F(test["one_way_m"]) == F(m * 107401 * 299792458, P),
        "distance",
    )
    print("Hypothetical schedule: twelve labels, one common response instant. Price proofs verified.")


if __name__ == "__main__":
    main()
