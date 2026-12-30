#!/usr/bin/env python3
"""Check the hardware comparison from archived totals without the QML library.

    python -ISB scripts/check_replay.py results/replay.json

The diagonal Bell benchmark has a two-dimensional polygon solution. This
checks the reported decisions and held-out scores by a second route.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("reuse", "fresh", "keep_z")
ALPHA = 0.05 / 256


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def close(x, y):
    need(math.isfinite(x) and abs(x - y) <= 2.0e-9, f"reported {x}, recomputed {y}")


def tail(p, limit):
    if p == 0.0:
        return 0.0
    lo, hi = 0.0, p
    for _ in range(62):
        q = (lo + hi) * 0.5
        if q <= 0.0 or q >= 1.0:
            break
        d = p * math.log(p / q)
        if p < 1.0:
            d += (1 - p) * math.log((1 - p) / (1 - q))
        if d > limit:
            lo = q
        else:
            hi = q
    return lo


def interval(plus, shots, bias, *, committed=False):
    # There are nine weight-two Pauli words. A singleton score also has
    # a fixed-horizon precommitted test, which is invariant to its sign.
    price = (math.log(8 / ALPHA) if committed else math.log(16 * 54 * math.sqrt(shots) / ALPHA)) / shots
    return (
        max(-1.0, 2 * tail(plus / shots, price) - 1 - bias),
        min(1.0, 1 - 2 * tail(1 - plus / shots, price) + bias),
    )


def polygon(table, picks, bias):
    """Project the Bell tetrahedron onto (XX,ZZ), clipping to the archive.

    Averaging a state over bilateral Pauli conjugations preserves XX,YY,ZZ
    while zeroing off-diagonal correlations. This makes the minimum of the
    attainable planar norms on these archives a two-dimensional problem.
    """
    limits = {axis: (-1.0, 1.0) for axis in "XYZ"}
    for axis, repeat, committed in picks:
        a, b = interval(table[axis * 2][repeat], 2048, bias, committed=committed)
        limits[axis] = (max(a, limits[axis][0]), min(b, limits[axis][1]))
    (x1, x2), (y1, y2), (z1, z2) = (limits[k] for k in "XYZ")
    half = [
        (1, 0, x2),
        (-1, 0, -x1),
        (0, 1, z2),
        (0, -1, -z1),
        (1, 1, 1 - y1),
        (-1, -1, 1 - y1),
        (1, -1, 1 + y2),
        (-1, 1, 1 + y2),
    ]
    points = [(0.0, 0.0)]
    for a, b, c in half:
        points.append((a * c / (a * a + b * b), b * c / (a * a + b * b)))
    for (a, b, c), (s, t, u) in itertools.combinations(half, 2):
        det = a * t - b * s
        if det:
            points.append(((c * t - b * u) / det, (a * u - c * s) / det))
    good = [(x, z) for x, z in points if all(a * x + b * z <= c + 1.0e-11 for a, b, c in half)]
    need(good, "incompatible Bell box")
    return good


def robust_gain(vertices):
    return max(0.0, (min(math.hypot(x, z) for x, z in vertices) - 1) / 4)


def coefficients(actions):
    a, b = actions["left"], actions["right"]
    need(len(a) == len(b) == 2 and all(s in (-1, 1) for _, s in a + b), "local tables")
    terms = [0.0] * 4
    base = 0.5
    for i, (x, r) in enumerate(a):
        for j, (y, s) in enumerate(b):
            weight = r * s * (-1 if i == j == 1 else 1) / 8
            if x is None and y is None:
                base += weight
            elif x is not None and y is not None:
                for slot, (p, q) in enumerate(itertools.product((math.cos, math.sin), repeat=2)):
                    terms[slot] += p(x) * q(y) * weight
    return [base, *terms]


def score(a, b, data, bias):
    offset, zz, zx, xz, xx = [s - t for s, t in zip(a, b, strict=True)]
    z, x = (sum(data[label][2:5]) / 3072 - 1 for label in ("ZZ", "XX"))
    gain = offset + zz * z + xx * x
    err = math.hypot(zz, xx) * math.sqrt(2 * math.log(2 / ALPHA) / 6144)
    system = bias * (abs(zz) + abs(xx))
    omitted = abs(zx) + abs(xz)
    radius = system + err + omitted
    return dict(
        estimate=gain,
        lower=gain - radius,
        upper=gain + radius,
        sampling=err,
        unobserved=omitted,
        systematic=system,
    )


def inspect_case(case, records):
    bias = case["bias"]
    report = case["summary"]
    need(len(case["rows"]) == report["sources"] == len(records) == 16, "source count")
    need(set(records) == {r["session"] for r in case["rows"]}, "incomplete source set")
    spend = {k: 0 for k in METHODS}
    approvals = {k: 0 for k in METHODS}
    validated = {k: 0 for k in METHODS}
    scores = {k: [] for k in METHODS}
    diffs = {k: [] for k in METHODS[1:]}
    requested = 0
    closed_form_approvals = 0
    max_gap = 0.0
    max_width_error = 0.0
    for trial in case["rows"]:
        data = records[trial["session"]]["equal"]
        need(trial["held"] == 12288 and trial["prior"] == 4096, "archive cost")
        old = [("Z", 0, False), ("Y", 0, False)]
        initial = polygon(data, old, bias)
        immediate = robust_gain(initial) > 1.0e-8
        need(
            (trial["offline_status"] == "accept") == immediate, "offline decision differs from polygon"
        )
        plan = trial["acquisition"]
        if plan:
            # All scheduled choices in the published trace use precisely
            # the first archived XX. This script deliberately fails closed.
            need(
                (plan["basis"], plan["repeat"], plan["price"]) == ("XX", 0, 2048), "unrecognized return"
            )
            need(plan["realized_width"] <= plan["guaranteed_width"] + 2.0e-8, "forecast missed")
            max_width_error = max(
                max_width_error, max(0.0, plan["realized_width"] - plan["guaranteed_width"])
            )
            requested += 1
        need((plan is None) == immediate, "different acquisition policy")
        methods = {
            "reuse": old + ([("X", 0, True)] if plan else []),
            "fresh": [("X", 0, False), ("Z", 1, False)],
            "keep_z": [*old, ("X", 0, False)],
        }
        coeff = {}
        for name, picks in methods.items():
            observed = trial["policies"][name]
            vertices = polygon(data, picks, bias)
            limit = robust_gain(vertices)
            accept = observed["status"] == "accept"
            if name == "reuse":
                closed_form_approvals += int(limit > 1.0e-8)
            need(accept == (limit > 1.0e-8), "unexpected decision vs exact physics baseline")
            model = coeff[name] = coefficients(observed["controllers"])
            if accept:
                # Any claimed lower bound must also hold at all the
                # realizable diagonal states in this cross-check.
                guaranteed = min(model[0] + model[1] * z + model[4] * x - 0.75 for x, z in vertices)
                need(
                    0.0 < observed["training_lower"] <= guaranteed + 1.0e-8, "unsupported training gain"
                )
                max_gap = max(max_gap, limit - observed["training_lower"])
            else:
                need(model == [0.75, 0.0, 0.0, 0.0, 0.0], "unapproved quantum action")
            held = score(model, [0.75, 0.0, 0.0, 0.0, 0.0], data, bias)
            for key, value in held.items():
                close(observed["audit"][key], value)
            need(observed["validated_gain"] == (held["lower"] > 0), "failed held-out check")
            total = {"reuse": 4096 + 2048 * int(bool(plan)), "fresh": 8192, "keep_z": 6144}[name]
            need(
                (observed["extra"], observed["total"], observed["total_with_audit"])
                == (total - 4096, total, total + 12288),
                "cost",
            )
            spend[name] += total
            scores[name].append(0.75 + held["estimate"])
            close(observed["audited_score"], scores[name][-1])
            approvals[name] += int(accept)
            validated[name] += int(held["lower"] > 0)
        for name in METHODS[1:]:
            values = score(coeff["reuse"], coeff[name], data, bias)
            for key, value in values.items():
                close(trial["paired"][name][key], value)
            diffs[name].append(values)
    need(
        report["batches"] == requested and report["offline_accepted"] == 16 - requested,
        "aggregate requests",
    )
    for name in METHODS:
        summary = report["results"][name]
        for key, value in dict(
            total=spend[name],
            approved=approvals[name],
            validated=validated[name],
            acquired=spend[name] - 16 * 4096,
            total_with_audit=spend[name] + 16 * 12288,
        ).items():
            need(summary[key] == value, "invalid " + key)
        close(summary["mean_projection"], sum(scores[name]) / 16)
    for name, rows in diffs.items():
        for key, value in dict(
            mean=sum(x["estimate"] for x in rows) / 16,
            worst_lower=min(x["lower"] for x in rows),
            largest_upper=max(x["upper"] for x in rows),
            within_one_percentage_point=sum(x["lower"] >= -0.01 for x in rows),
        ).items():
            close(report["paired"][name][key], value)
    return dict(
        bias=bias,
        archive_sessions=len(records),
        added_batches=requested,
        exact_bell_baseline_approvals=closed_form_approvals,
        largest_accepted_gap_to_bell_optimum=max_gap,
        maximum_forecast_overrun=max_width_error,
        total_with_original_shots=spend,
        held_out_validations=validated,
    )


def check(input_path):
    records = json.loads((ROOT / "src/blackout/fixtures/bell.json").read_text())["sessions"]
    record = json.loads(Path(input_path).read_text())
    need(record["format"] == "blackout.replay/2" and record["alpha_per_check"] == ALPHA, "protocol")
    need(
        record["fresh_physical_queries"] == 0 and record["available_bell_shots"] == 315 * 2048,
        "hardware accounting",
    )
    need([case["bias"] for case in record["cases"]] == [0.0, 0.02], "bias conditions")
    return [inspect_case(c, records) for c in record["cases"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    print(json.dumps(check(parser.parse_args().records), indent=2))
