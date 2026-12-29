"""Design a delayed-choice memory experiment from local calibration counts.

The learner fits real 2x2 correlations measured in two orthogonal directions.
It emits one common early policy and a time-indexed receiver. Neither local
policy sees the other's input or the environment's noise parameters.
"""

from __future__ import annotations

import json
from hashlib import sha256
from math import atan2, cos, floor, hypot, isqrt, pi, sin, sqrt

PRECISION = 10**12
DELTA = (sqrt(2) - 1) / 4


def integer(x, low, high):
    if type(x) is not int or not low <= x <= high:
        raise ValueError(f"expected integer in {low}..{high}")
    return x


def fixed_cap(count: int) -> int:
    """Ceiling of (3/4 + (sqrt(2)-1)/(4m)) in trillionths."""
    integer(count, 1, 10**9)
    return 3 * PRECISION // 4 + (isqrt(2 * PRECISION**2) - PRECISION) // (4 * count) + 1


def guess_mass(clock):
    """Best conditional guessing probability, taking the tighter direction."""
    from fractions import Fraction

    from .timegraph import graph_bound

    graph_bound(clock)
    return Fraction(min(sum(map(max, clock)), sum(map(max, zip(*clock)))), sum(map(sum, clock)))


def fingerprint(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode("utf-8")).hexdigest()


def fit(data):
    """Recover offset and attenuated spin correlations. Include every loss."""
    if (
        set(data) != {"format", "source", "run", "step_ns", "deadline_ns", "isolation_ns", "slots"}
        or data["format"] != "blackout.calibration/1"
        or data["source"] not in ("cpu-simulation", "external-unverified")
        or type(data["run"]) is not str
        or not 1 <= len(data["run"].strip()) <= 128
    ):
        raise ValueError("invalid calibration metadata")
    step = integer(data["step_ns"], 2, 10**12)
    deadline = integer(data["deadline_ns"], 1, step - 1)
    flight = integer(data["isolation_ns"], 1, 10**15)
    if type(data["slots"]) is not list or not 1 <= len(data["slots"]) <= 128:
        raise ValueError("supply 1..128 candidate arrival slots")
    result = {}
    for record in data["slots"]:
        if (
            set(record) != {"slot", "probes"}
            or type(record["probes"]) is not list
            or len(record["probes"]) != 4
        ):
            raise ValueError("slot needs all four Z/X probes")
        slot = integer(record["slot"], 1, 10**6)
        if slot in result:
            raise ValueError("duplicate slot")
        means, corr = [], []
        for row in record["probes"]:
            if type(row) is not list or len(row) != 4:
                raise ValueError("need matches and totals at both polarities")
            a, b, c, d = row
            integer(b, 1, 10**9)
            integer(d, 1, 10**9)
            plus = 2 * integer(a, 0, b) / b - 1
            minus = 2 * integer(c, 0, d) / d - 1
            means.append((plus + minus) / 2)
            corr.append((plus - minus) / 2)
        offset = sum(means) / 4
        a, b, c, d = corr
        # Largest singular value of a real 2x2 matrix. Enforce a physically
        # attainable envelope for the whole fit including its constant term.
        op = (hypot(a + d, b - c) + hypot(a - d, b + c)) / 2
        result[slot] = dict(
            offset=offset, tensor=corr, norm=op, eligible=slot * step + deadline < flight
        )
    # The early mixture cannot know the later deadline. Reserve the SAME
    # shared classical branch across every eligible slot, including slots
    # that might not end up in the selected subset.
    common = max((abs(r["offset"]) for r in result.values() if r["eligible"]), default=0.0)
    for r in result.values():
        norm = r.pop("norm")
        allowance = 1 - (common if r["eligible"] else abs(r["offset"]))
        r["scale"] = min(1.0, allowance / norm) if norm else 1.0
        r["tensor"] = [v * r["scale"] for v in r["tensor"]]
    return dict(sorted(result.items()))


def geometry(record, phi):
    a, b, c, d = record["tensor"]
    r, s = cos(phi), sin(phi)
    u, v = r * a + s * c, r * b + s * d
    w, z = -s * a + r * c, -s * b + r * d
    return hypot(u, v), hypot(w, z), atan2(v, u), atan2(z, w)


def evaluate(fields, early, late):
    """Expected score of supplied local measurement policies in a fitted model."""
    scores = []
    for slot, axes in late.items():
        record = fields[int(slot)]
        a, b, c, d = record["tensor"]
        total = 0.0
        for x, alpha in enumerate(early):
            for y, beta in enumerate(axes):
                u, v = cos(alpha), sin(alpha)
                corr = record["offset"] + (u * a + v * c) * cos(beta) + (u * b + v * d) * sin(beta)
                total += (-1 if x * y else 1) * corr
        scores.append(0.5 + total / 8)
    return sum(scores) / len(scores)


def ceiling(fields):
    """Optimistic fitted-model bound allowing different early axes in each slot."""
    scores = sorted(
        [0.5 + (v["offset"] + hypot(*v["tensor"])) / 4 for v in fields.values() if v["eligible"]],
        reverse=True,
    )
    if not scores:
        raise ValueError("no slot can finish before the isolation horizon")
    return max((sum(scores[:m]) - DELTA) / m - 0.75 for m in range(1, len(scores) + 1))


def train(fields, steps=64):
    """Optimize the timing law, common early axes and all receiver angles.

    A top-m uniform distribution suffices for any fixed policy. Enumerate
    all prefix sizes of sorted projections at each pair of search angles.
    Reoptimize the opening angle analytically on the selected support.
    """
    integer(steps, 2, 256)
    eligible = [(k, r) for k, r in fields.items() if r["eligible"]]
    if not eligible:
        raise ValueError("no slot can finish before the isolation horizon")
    best = None
    mix = [(cos(t * pi / (2 * steps)), sin(t * pi / (2 * steps))) for t in range(steps + 1)]
    for t in range(steps):
        phi = t * pi / (2 * steps)
        vectors = [(k, r["offset"], *geometry(r, phi)) for k, r in eligible]
        for co, si in mix:
            ranking = sorted(vectors, key=lambda v: -(v[1] + co * v[2] + si * v[3]))
            u = v = offset = 0.0
            for m, (_, g, first, second, _, _) in enumerate(ranking, 1):
                u += first
                v += second
                offset += g
                score = 0.5 + (offset + hypot(u, v)) / (4 * m)
                gap = score - 0.75 - DELTA / m
                if best is None or gap > best[0] + 1e-14:
                    theta = atan2(v, u)
                    late = {str(s): [a, b] for s, _, _, _, a, b in sorted(ranking[:m])}
                    best = (gap, [phi + theta, phi - theta], late)
    gap, early, late = best
    actual = evaluate(fields, early, late)
    upper = ceiling(fields)
    if abs(actual - 0.75 - DELTA / len(late) - gap) > 1e-12 or gap > upper + 1e-12:
        raise ArithmeticError("released policy disagrees with training calculation")
    return dict(
        early=early,
        late=late,
        model_score=actual,
        model_margin=gap,
        model_margin_upper=upper,
        model_optimality_gap=max(0.0, upper - gap),
    )


def design(data, attempts=8192):
    integer(attempts, 1, 1_000_000)
    fields = fit(data)
    best = train(fields)
    support = sorted(map(int, best["late"]))
    null = fixed_cap(len(support))
    alternative = max(null, min(PRECISION - 1, floor(best["model_score"] * 10**8) * 10**4))
    return dict(
        format="blackout.memory-plan/1",
        calibration_sha256=fingerprint(data),
        calibration_source=data["source"],
        step_ns=data["step_ns"],
        deadline_ns=data["deadline_ns"],
        isolation_ns=data["isolation_ns"],
        attempts=attempts,
        slots=support,
        uniform=True,
        loss_answer=1,
        alpha="1/100",
        sequential_threshold=200,
        fixed_failure="1/200",
        null_per_trillion=null,
        bet_per_trillion=alternative,
        decision="test" if alternative > null else "hold",
        **best,
    )


def validate(plan, data):
    """Bind the complete timing and measurement plan to its calibration.

    Portable readback tolerates only insignificant trigonometric rounding.
    The betting factors remain exactly as specified before the test.
    """
    ref = design(data, plan["attempts"])

    def same(a, b):
        if type(a) is not type(b):
            return False
        if isinstance(b, dict):
            return a.keys() == b.keys() and all(same(a[k], v) for k, v in b.items())
        if isinstance(b, list):
            return len(a) == len(b) and all(same(u, v) for u, v in zip(a, b))
        if isinstance(b, float):
            return abs(a - b) <= 1e-12
        return a == b

    if not same(plan, ref):
        raise ValueError("recorded plan differs from the calibration or frozen policy")
