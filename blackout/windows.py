"""One fixed sender, one receiver and possibly overlapping response windows.

All proof arithmetic is in Z[sqrt(2)]. A price at a common time charges
every response window containing that time. See docs/windows.md.
"""

from __future__ import annotations

from bisect import bisect_left
from math import floor, isqrt

from .receiver import PRECISION as P
from .receiver import evaluate, fingerprint, fit, geometry, integer, train

BASE = 3 * P // 4
D = P // 4
MAX = (2 * P + isqrt(2 * P * P)) // 4


def sign(a, b):
    """Sign of a + b sqrt(2) with integer coefficients."""
    if b == 0:
        return (a > 0) - (a < 0)
    if b < 0:
        return -sign(-a, -b)
    return 1 if a >= 0 or 2 * b * b > a * a else -1


def cap(peak, total):
    """Round the fresh upper bound up in parts per trillion."""
    return BASE + (isqrt(2 * (D * peak) ** 2) - D * peak) // total + 1


def parse(spec):
    if (
        type(spec) is not dict
        or set(spec) != {"format", "isolation_ps", "windows"}
        or spec["format"] != "blackout.windows/1"
        or type(spec["windows"]) is not list
        or not 1 <= len(spec["windows"]) <= 128
    ):
        raise ValueError("expected a blackout.windows/1 file with 1..128 rows")
    end = integer(spec["isolation_ps"], 1, 10**18)
    parsed = []
    for row in spec["windows"]:
        if type(row) is not list or len(row) != 4:
            raise ValueError("each row needs opening, close, stored score and weight")
        left, right, q, w = row
        integer(left, 0, end - 1)
        integer(right, left, end - 1)
        integer(q, 0, MAX)
        integer(w, 1, 10**9)
        parsed.append((left, right, q, w))
    return parsed


def optimal_set(rows, order):
    """Weighted interval scheduling with a cardinality index."""
    ends = [rows[i][1] for i in order]
    dp = [[0]]
    keep = []
    for t, idx in enumerate(order):
        left, _, score, _ = rows[idx]
        prev = bisect_left(ends, left, hi=t)
        keep.append(prev)
        best = dp[-1].copy()
        for n, old in enumerate(dp[prev], 1):
            if n == len(best):
                best.append(old + score)
            else:
                best[n] = max(best[n], old + score)
        dp.append(best)
    # Compare (sum of scores - d) / n exactly. The common unit is 1 / P.
    k = 1
    for j in range(2, len(dp[-1])):
        if sign(k * (dp[-1][j] + D) - j * (dp[-1][k] + D), (j - k) * D) > 0:
            k = j
    chosen = []
    n = len(order)
    while k:
        prev = keep[n - 1]
        idx = order[n - 1]
        if k >= len(dp[n - 1]) or dp[n][k] > dp[n - 1][k]:
            chosen.append(idx)
            k -= 1
            n = prev
        else:
            n -= 1
    return chosen[::-1]


def design(spec):
    rows = parse(spec)
    by_end = sorted(range(len(rows)), key=lambda i: rows[i][1])
    original_mass = sum(w for a, b, q, w in rows)
    peak, earliest = max((sum(w for a, b, _, w in rows if a <= t <= b), -t) for t, _, _, _ in rows)
    score = sum(q * w for _, _, q, w in rows)
    k0 = sum(w for _, b, _, w in rows if b < -earliest)
    original_gap = score // original_mass - cap(peak, original_mass)
    chosen = optimal_set(rows, by_end)
    k = len(chosen)
    total = sum(rows[i][2] for i in chosen)
    # Prices use the common denominator k * P. For each interval cover
    # q - (sum - d) / k. Greedy payment at the right endpoint is optimal.
    prices = []
    for idx in by_end:
        left, right, q, _ = rows[idx]
        u, v = k * q - total - D, D
        for t, a, b in prices:
            if t >= left:
                u -= a
                v -= b
        if sign(u, v) > 0:
            prices.append([right, u, v])
    if (sum(a for _, a, _ in prices), sum(b for _, _, b in prices)) != (-k * D, k * D):
        raise ArithmeticError("interval prices do not match the proposed schedule")
    gap = total // k - cap(1, k)
    return {
        "format": "blackout.window-proof/1",
        "spec": spec,
        "given": dict(
            peak_ps=-earliest,
            covered_weight=peak,
            total_weight=original_mass,
            peak_before_any_close=k0 == 0,
            fresh_upper=cap(peak, original_mass),
            stored_floor=score // original_mass,
            margin_lower=original_gap,
        ),
        "optimized": dict(
            uniform_indices=chosen,
            fresh_upper=cap(1, k),
            stored_floor=total // k,
            margin_lower=gap,
            decision="model clears" if sign(total - k * BASE + D, -D) > 0 else "hold",
        ),
        "price_numerators": prices,
    }


def minimum_lookback(plan, wins):
    """Invert the fixed-horizon confidence bound on a uniform plan.

    This diagnoses a restricted independent-source model. It is not an
    unconditional lower bound on the lifetime of any particular qubit.
    """
    n = plan["attempts"]
    integer(wins, 0, n)
    # The rational 5.298317367 is strictly greater than log(200).
    radius = isqrt(5298317367 * P**2 // (2 * n * 10**9)) + 1
    lower = max(0, wins * P // n - radius)
    j = sorted(s * plan["step_ns"] for s in plan["slots"])
    for k in range(1, len(j) + 1):
        if cap(k, len(j)) >= lower:
            span = min(b - a for a, b in zip(j, j[k - 1 :]))
            return dict(
                mean_floor=lower, required_overlap=k, minimum_ns=max(0, span - plan["deadline_ns"])
            )
    return dict(mean_floor=lower, required_overlap=None, minimum_ns=None)


def from_calibration(data, slack_ps=0):
    """Freeze a common sender, refit receiver axes and reschedule.

    Extra slack extends the allowed response time. Scores are predictions
    conditional on the existing calibration staying applicable.
    """
    integer(slack_ps, 0, 10**18)
    fields = fit(data)
    end = data["isolation_ns"] * 1000
    step = data["step_ns"] * 1000
    allowance = data["deadline_ns"] * 1000 + slack_ps
    for j, field in fields.items():
        field["eligible"] = step * j + allowance < end
    early = train(fields)["early"]
    phi = sum(early) / 2
    spec = dict(format="blackout.windows/1", isolation_ps=end, windows=[])
    receiver = []
    for j, field in fields.items():
        if not field["eligible"]:
            continue
        _, _, a, b = geometry(field, phi)
        score = evaluate(fields, early, {str(j): [a, b]})
        row = [step * j, step * j + allowance, min(MAX, floor(score * P)), 1]
        spec["windows"].append(row)
        receiver.append(dict(slot=j, axes=[a, b]))
    return dict(
        format="blackout.window-fit/1",
        source=data["source"],
        calibration_sha256=fingerprint(data),
        extra_ps=slack_ps,
        sender=early,
        receiver=receiver,
        proof=design(spec),
    )
