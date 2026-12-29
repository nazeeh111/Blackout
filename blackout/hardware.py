"""Provider-neutral Bell experiments with explicit bit order and shot budgets.

Generation and auditing are local. This library never submits jobs or requests
a token. Externally measured counts cannot authenticate their own provenance.
"""

from __future__ import annotations

import json
from collections import defaultdict
from fractions import Fraction as F
from math import atan2, cos, log, sin, sqrt
from pathlib import Path
from random import Random

from .game import classical, distribution, edge_list, mass, matrix
from .solver import dot


def qasm(a, b):
    """q[0] is Nova. Readout strings use c[1] c[0] (Sol first)."""
    return "\n".join(
        [
            "OPENQASM 2.0;",
            'include "qelib1.inc";',
            "qreg q[2];",
            "creg c[2];",
            "h q[0];",
            "cx q[0],q[1];",
            "barrier q;",
            f"ry({-a:.17f}) q[0];",
            f"ry({-b:.17f}) q[1];",
            "measure q[0] -> c[0];",
            "measure q[1] -> c[1];",
            "",
        ]
    )


def statevector(a, b):
    """A separate gate-by-gate four-amplitude simulation, little-endian."""
    # Initialize |00>, Hadamard on q0, controlled X from q0 to q1.
    v = [1.0, 0.0, 0.0, 0.0]
    v[0], v[1] = (v[0] + v[1]) / sqrt(2), (v[0] - v[1]) / sqrt(2)
    v[1], v[3] = v[3], v[1]
    for bit, angle in enumerate((-a, -b)):
        c, s = cos(angle / 2), sin(angle / 2)
        for x in range(4):
            if x & (1 << bit):
                continue
            y = x | (1 << bit)
            v[x], v[y] = c * v[x] - s * v[y], s * v[x] + c * v[y]
    return [x * x for x in v]


def plan(cert, shots=4096):
    if type(shots) is not int or not 1 <= shots <= 10**8:
        raise ValueError("shots per setting must lie between 1 and 100,000,000")
    m = matrix(cert["matrix"])
    axes = cert["axes"]
    if len(axes) != len(m) + len(m[0]) or not all(
        all(type(t) is int and abs(t) < 10**300 for t in (x, y, d)) and d > 0 and x * x + y * y == d * d
        for x, y, d in axes
    ):
        raise ValueError("need a rational unit vector per local setting")
    circuits = []
    for i, j, w in edge_list(m):
        u, v = axes[i], axes[len(m) + j]
        a, b = atan2(u[1], u[0]), atan2(v[1], v[0])
        born = distribution(float(dot(u, v)))
        actual = statevector(a, b)
        if max(abs(p - q) for p, q in zip(born, actual)) > 2e-14:
            raise ArithmeticError("circuit and dot product disagree")
        circuits.append(
            {
                "id": f"n{i}-s{j}",
                "input": [i, j],
                "shots": shots,
                "angles": [a, b],
                "ideal_probabilities": actual,
            }
        )
    return {
        "format": "blackout.plan/1",
        "matrix": cert["matrix"],
        "axes": axes,
        "shots": shots,
        "bit_order": "Sol Nova",
        "outcomes": ["00", "01", "10", "11"],
        "total_shots": shots * len(circuits),
        "circuits": circuits,
    }


def validate_plan(q):
    """Rebuild IDs and settings. Allow cross-platform libm rounding of trigonometry."""
    actual = plan(q, q["shots"])
    clean = {**q, "circuits": []}
    if len(actual["circuits"]) != len(q["circuits"]):
        raise ValueError("wrong number of circuits")
    for row, ref in zip(q["circuits"], actual["circuits"]):
        fixed = dict(row)
        for name in ("angles", "ideal_probabilities"):
            if (
                not isinstance(row[name], list)
                or len(row[name]) != len(ref[name])
                or not all(
                    type(v) in (int, float) and abs(v - t) < 1e-13 for v, t in zip(row[name], ref[name])
                )
            ):
                raise ValueError("plan inconsistent with its angles or probabilities")
            fixed[name] = ref[name]
        clean["circuits"].append(fixed)
    if clean != actual:
        raise ValueError("plan inconsistent with its axes or circuit list")


def export(q, folder):
    validate_plan(q)
    root = Path(folder)
    root.mkdir(exist_ok=False, parents=True)
    for c in q["circuits"]:
        (root / (c["id"] + ".qasm")).write_text(qasm(*c["angles"]))
    (root / "plan.json").write_text(json.dumps(q, indent=2) + "\n")
    example = {
        "format": "blackout.counts/1",
        "source": "external-unverified",
        "bit_order": "Sol Nova",
        "backend": "",
        "job": "",
        "counts": {c["id"]: [0, 0, 0, 0] for c in q["circuits"]},
    }
    (root / "counts-template.json").write_text(json.dumps(example, indent=2) + "\n")


def simulate(q, seed=704, visibility=1, readout=0):
    if not 0 <= visibility <= 1 or not 0 <= readout <= 0.5:
        raise ValueError("noise outside range")
    rng = Random(seed)
    counts = {}
    for c in q["circuits"]:
        shots = c["shots"]
        if shots > 2_000_000:
            raise ValueError("CPU sampler capped at two million shots per setting")
        probs = [p * visibility + (1 - visibility) / 4 for p in statevector(*c["angles"])]
        observed = [0] * 4
        for sample in rng.choices(range(4), weights=probs, k=shots):
            observed[sample ^ int(rng.random() < readout) ^ (int(rng.random() < readout) << 1)] += 1
        counts[c["id"]] = observed
    return dict(
        format="blackout.counts/1",
        source="cpu-simulation",
        job=f"seed-{seed}",
        bit_order="Sol Nova",
        backend="four-amplitude",
        counts=counts,
        visibility=visibility,
        readout=readout,
    )


def audit(q, data):
    """Check the declared plan against count order, setting coverage and budget."""
    validate_plan(q)
    if (
        data.get("format") != "blackout.counts/1"
        or data.get("bit_order") != "Sol Nova"
        or data.get("source") not in ("cpu-simulation", "external-unverified")
        or not all(type(data.get(k)) is str and data[k].strip() for k in ("job", "backend"))
    ):
        raise ValueError("missing observation metadata or wrong bit order")
    if set(data["counts"]) != {c["id"] for c in q["circuits"]}:
        raise ValueError("exactly one count vector per planned setting required")
    settings = []
    m = matrix(q["matrix"])
    for c in q["circuits"]:
        v = data["counts"][c["id"]]
        if (
            not isinstance(v, list)
            or len(v) != 4
            or any(type(n) is not int or n < 0 for n in v)
            or sum(v) != c["shots"]
        ):
            raise ValueError("unreported, missing or extra shots")
        # Convert Sol-first register order to Nova-first order.
        settings.append((c["input"][0], c["input"][1], [v[0], v[2], v[1], v[3]]))
    return {
        "evidence": data["source"],
        "backend": data["backend"],
        "job": data["job"],
        **aggregate(m, settings),
    }


def aggregate(m, settings):
    """A descriptive comparison. The Hoeffding interval assumes independent shots."""
    groups = defaultdict(list)
    win = F(0)
    sumsq = 0
    W = mass(m)
    total = 0
    for i, j, (a, b, c, d) in settings:
        n = a + b + c + d
        correct = a + d if m[i][j] > 0 else b + c
        win += F(abs(m[i][j]) * correct, W * n)
        groups["A", i].append((a + b) / n)
        groups["B", j].append((a + c) / n)
        total += n
        sumsq += (m[i][j] / W) ** 2 / n
    radius = sqrt(log(40) * sumsq / 2)
    return dict(
        shots=total,
        score=float(win),
        classical=float(classical(m).rate),
        independent_95=[max(0, float(win) - radius), min(1, float(win) + radius)],
        max_observed_marginal_spread=max(max(v) - min(v) for v in groups.values()),
        qualification="Descriptive only. The interval assumes independent trials. Counts do not establish physical separation.",
    )


def zurich(data):
    if data["outcomes"] != ["++", "+-", "-+", "--"] or data["settings"] != ["00", "01", "10", "11"]:
        raise ValueError("unexpected archive ordering")
    m = ((1, -1), (1, 1))
    rows = data["counts"]
    if len(rows) != 4 or any(
        len(r) != 4 or any(type(x) is not int or x < 0 for x in r) or not sum(r) for r in rows
    ):
        raise ValueError("bad count")
    result = aggregate(m, [(n // 2, n % 2, r) for n, r in enumerate(rows)])
    statistic = 8 * result["score"] - 4
    if result["shots"] != 2**20 or round(statistic, 4) != 2.0747:
        raise ValueError("counts do not reproduce the publication")
    return {"evidence": "published aggregate, no new processor run", "S": statistic, **result}
