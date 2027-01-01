#!/usr/bin/env python3
"""Standalone design and decision verifier. Only the Python standard library.

Use python src/blackout/verify.py FILE. The implementation intentionally does
not import Blackout or a numerical library. Checks impose no trust in clocks,
device labels, purported provenance or the optimizer's training procedure.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import sys
from fractions import Fraction as F
from pathlib import Path


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def exact(d, keys):
    require(type(d) is dict and set(d) == set(keys.split()), "wrong fields: expected " + keys)


def number(x, lo=-1e100, hi=1e100):
    require(type(x) in (float, int) and lo <= x <= hi and math.isfinite(x), "bad number")
    return x


def count(n, lo=0, hi=10**12):
    require(type(n) is int and lo <= n <= hi, "count out of bounds")
    return n


def close(x, y, tolerance=1e-10):
    number(x)
    require(abs(x - y) <= tolerance * max(1, abs(y)), f"recorded {x} differs from {y}")


def fractions(row, n=4):
    require(isinstance(row, (list, tuple)) and len(row) == n, "wrong vector dimension")
    return [F(number(x)) for x in row]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def mat(a, v):
    return [dot(r, v) for r in a]


def det(v):
    return v[0] * v[3] - v[1] * v[2]


def minus(a, b):
    return [x - y for x, y in zip(a, b, strict=True)]


def trans(m):
    return list(zip(*m, strict=True))


def _solve(g, c):
    """Consistent solutions only. Free coordinates are set to zero."""
    rows = [list(row) + [v] for row, v in zip(g, c, strict=True)]
    pivots = []
    for j in range(4):
        k = len(pivots)
        h = next((i for i in range(k, 4) if rows[i][j]), None)
        if h is None:
            continue
        rows[h], rows[k] = rows[k], rows[h]
        rows[k] = [t / rows[k][j] for t in rows[k]]
        for i in range(4):
            if i != k:
                rows[i] = [a - rows[i][j] * b for a, b in zip(rows[i], rows[k], strict=True)]
        pivots.append(j)
    if any(row[-1] for row in rows[len(pivots) :]):
        return None
    y = [F(0)] * 4
    for k, j in enumerate(pivots):
        y[j] = rows[k][-1]
    return y


def _psd(a):
    while a:
        d, *v = a[0]
        if d < 0 or (not d and any(v)):
            return False
        a = [
            [x - r * s / d if d else x for x, s in zip(row[1:], v, strict=True)]
            for row, r in zip(a[1:], v, strict=True)
        ]
    return True


def upper_root(x):
    require(x >= 0, "negative discriminant")
    scale = 10**48
    return F(math.isqrt((x.numerator * scale**2) // x.denominator) + 1, scale)


def rot(a, b):
    return [x * y for x in (math.cos(a), math.sin(a)) for y in (math.cos(b), math.sin(b))]


def setting(s):
    exact(s, "left right mode shots")
    count(s["shots"], 1)
    require(s["mode"] in ("product", "bell"), "invalid setting mode")
    a, b = (number(s[k], -1e5, 1e5) for k in ("left", "right"))
    if s["mode"] == "product":
        return [rot(a, b)]
    return [rot(a, b), rot(a + math.pi / 2, b + math.pi / 2)]


def _bounds(g, c, row):
    """Rational upper and lower bounds for the ideal design problem."""
    exact(
        row,
        "shots mode settings old_direction multipliers sensitivity dual_lower variance residual_bound worst_yy yy",
    )
    n = count(row["shots"], 0, 10**9)
    v = F(number(row["sensitivity"], 1e-6, 1.0))
    joint = row["mode"] == "bell"
    require(joint or row["mode"] == "product", "readout mode")
    lo, hi = fractions(row["yy"], 2)
    require(-1 <= lo <= hi <= 1 and not (lo == hi and abs(lo) == 1), "YY interval")
    y = F(number(row["worst_yy"], -1.0, 1.0))
    require(lo <= y <= hi, "inadmissible nuisance")
    u = fractions(row["old_direction"])
    gu = mat(g, u)
    r = minus(c, gu)
    old = dot(u, gu)
    m = n * v * v
    if not n:
        solution = _solve(g, c)
        require(solution is not None, "zero coverage")
        lower = 2 * dot(c, u) - old
        upper = dot(c, solution)
    elif not joint:
        require(n != 1 or not det(r), "one fixed setting cannot cover a rank-two residual")
        # Exact squared nuclear norm and outward rounded spectral norm.
        upper = old + (dot(r, r) + 2 * abs(det(r))) / m
        uu = dot(u, u)
        op2 = (uu + upper_root(uu * uu - 4 * det(u) ** 2)) / 2
        lower = 2 * dot(u, c) - old - m * op2
    else:

        def form(vect, t):
            a, b, d, e = vect
            return minus(vect, [t * x for x in (e, -d, -b, a)])

        upper = old + max(dot(r, form(r, v * t)) for t in (lo, hi)) / m
        # For z=B w this also remains finite at a singular endpoint.
        w = [x / m for x in r]
        z = form(w, v * y)
        lower = 2 * dot(z, c) - dot(z, mat(g, z)) - m * dot(w, z)
    lower = max(F(), lower)
    require(upper is None or 0 <= lower <= upper, "invalid mathematical bound")
    # Independently reconstruct the actual floating point gates and weights.
    budget = 0
    actual = list(map(float, r))
    variance = float(old)
    arrays = row["settings"]
    require(
        type(arrays) is list
        and len(arrays) == len(row["multipliers"])
        and len(arrays) <= (1 if joint else 3),
        "allocation layout",
    )
    for setting_doc, weights in zip(arrays, row["multipliers"], strict=True):
        xs = setting(setting_doc)
        require(setting_doc["mode"] == row["mode"], "changed measurement")
        shots = setting_doc["shots"]
        budget += shots
        weights = fractions(weights, len(xs))
        var = dot(weights, weights)
        if joint:
            var += max(-2 * v * q * weights[0] * weights[1] for q in (lo, hi))
        variance += float(shots * var)
        for w, x in zip(weights, xs, strict=True):
            actual = minus(actual, [float(w * shots * v) * t for t in x])
    require(budget == n and (not n or arrays), "shot budget")
    rem = math.sqrt(dot(actual, actual) + 2 * abs(det(actual)))
    close(row["residual_bound"], rem, 2e-9)
    close(row["dual_lower"], float(lower), 1e-8)
    close(row["variance"], variance, 1e-9)
    require(rem <= 2e-8 * math.hypot(*c), "uncovered contrast")
    if upper is not None:
        require(upper - lower <= F(1, 10**8) * max(1, upper), "design gap")
        close(float(upper), variance, 1e-8)
    return lower, upper, rem


def design(doc):
    """Use integer fractions throughout the analytical cost comparison."""
    exact(doc, "format information factor contrast design predecessor target")
    require(doc["format"] == "blackout.design/2", "design format")
    g = [fractions(q) for q in doc["information"]]
    factor = [fractions(q) for q in doc["factor"]]
    require(len(g) == len(factor) == 4 and g == [list(v) for v in trans(g)], "information shape")
    h = [[dot(a, b) for a in trans(factor)] for b in trans(factor)]
    diff = max(abs(x - y) for a, b in zip(g, h, strict=True) for x, y in zip(a, b, strict=True))
    require(diff < max(1, max(abs(x) for row in g for x in row)) * F(1, 10**9), "inconsistent factor")
    corrected = not _psd(g)
    if corrected:
        g = h
    c = fractions(doc["contrast"])
    row = doc["design"]
    low, up, error = _bounds(g, c, row)
    n = row["shots"]
    previous = doc["predecessor"]
    prev = n - 1 if n != 2 or row["mode"] == "bell" else 0
    impossible = False
    before = None
    if prev < 0:
        require(previous is None, "unexpected predecessor")
    elif prev == 0:
        require(previous == {"archive_only": True}, "wrong zero-shot witness")
        solution = _solve(g, c)
        impossible = solution is None
        if not impossible:
            before = dot(c, solution)
    else:
        require(
            all(previous[k] == row[k] for k in ("mode", "sensitivity", "yy"))
            and previous["shots"] == prev,
            "wrong predecessor",
        )
        before, _, _ = _bounds(g, c, previous)
    target = doc["target"]
    minimal = None
    if target is not None:
        v = F(number(target, 0))
        minimal = (
            up is not None
            and up <= v
            and (prev < 0 or impossible or (before is not None and before > v))
        )
        require(up is None or float(up) <= float(v) + 1e-9, "target missed")
    return dict(
        shots=n,
        variance_lower=float(low),
        variance_upper=None if up is None else float(up),
        ideal_gap=None if up is None else float(up - low),
        implementation_residual=error,
        used_psd_factor=corrected,
        gram_correction=float(diff) if corrected else 0.0,
        predecessor_lower=None if before is None else float(before),
        infeasible_predecessor=impossible,
        minimum_for_target=minimal,
    )


def canonical(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def records(a):
    exact(a, "format source provenance blocks menu alpha")
    require(
        a["format"] == "blackout.archive/2"
        and a["provenance"] in ("archive", "simulation", "external-unverified"),
        "archive version",
    )
    require(type(a["source"]) is str and a["source"].strip(), "source")
    number(a["alpha"], 1e-12, 0.5)
    menu = a["menu"]
    if menu is not None:
        require(
            len(menu) == 2
            and all(len(t) == 2 and abs(number(t[0]) - number(t[1])) >= 1.0e-9 for t in menu),
            "menu",
        )
    jobs = set()
    cost = dict(measurements=0, lost=0, calibration=0, joint=0, blocks=len(a["blocks"]))
    g = [[0.0] * 4 for _ in range(4)]
    rhs = [0.0] * 4
    noise = []
    observed = []
    for block in a["blocks"]:
        exact(block, "source job setting counts lost sensitivity bias_bound calibration_shots")
        s = block["setting"]
        xs = setting(s)
        if menu:
            require(s["mode"] == "product", "menu cannot infer a joint readout")
            index = 2 * menu[0].index(s["left"]) + menu[1].index(s["right"])
            xs = [[float(k == index) for k in range(4)]]
        n = s["shots"]
        key = block["job"]
        require(
            block["source"] == a["source"] and type(key) is str and key.strip() and key not in jobs,
            "wrong source or duplicate job",
        )
        jobs.add(key)
        h = [count(x) for x in block["counts"]]
        lost = count(block["lost"])
        require(sum(h) + lost == n and len(h) in ((4,) if len(xs) == 2 else (2, 4)), "dropped shots")
        cost["measurements"] += n
        cost["lost"] += lost
        cost["calibration"] += count(block["calibration_shots"])
        if len(xs) == 2:
            cost["joint"] += n
        signs = (
            ([[1, -1]] if len(h) == 2 else [[1, -1, -1, 1]])
            if len(xs) == 1
            else [[1, 1, -1, -1], [1, -1, 1, -1]]
        )
        sensitivity = number(block["sensitivity"], 1e-6, 1.0)
        bias = number(block["bias_bound"], 0.0, 2.0)
        transformed = [[v * sensitivity for v in x] for x in xs]
        for x, z in zip(transformed, signs, strict=True):
            noise.append((x, bias * n / len(xs), lost / len(xs)))
            for i in range(4):
                rhs[i] += x[i] * dot(z, h) / len(xs)
                for j in range(4):
                    g[i][j] += n * x[i] * x[j] / len(xs)
        observed.append((h, signs, transformed, n))
    cost["total"] = cost["measurements"] + cost["calibration"]
    count(cost["total"])
    return g, rhs, noise, observed, cost


def determinant(matrix):
    if not matrix:
        return 1.0
    return math.fsum(
        (-1) ** j * t * determinant([r[:j] + r[j + 1 :] for r in matrix[1:]])
        for j, t in enumerate(matrix[0])
    )


def policy(plan, m, menu):
    exact(plan, "left right")
    require(len(plan["left"]) == len(m) and len(plan["right"]) == len(m[0]), "policy dimensions")
    vec = [0.0] * 4
    const = 0
    total = sum(abs(v) for v in itertools.chain(*m))
    for i, row in enumerate(m):
        for j, w in enumerate(row):
            a, x = plan["left"][i]
            b, y = plan["right"][j]
            require(type(x) is int and type(y) is int and abs(x) == abs(y) == 1, "non-binary output")
            if a is not None:
                number(a, -1e5, 1e5)
            if b is not None:
                number(b, -1e5, 1e5)
            if a is None and b is None:
                const += w * x * y
            elif a is not None and b is not None and w:
                if menu:
                    k = 2 * menu[0].index(a) + menu[1].index(b)
                    vec[k] += w * x * y
                else:
                    vec = [v + w * x * y * d for v, d in zip(vec, rot(a, b), strict=True)]
    return (total + const) / (2 * total), [v / (2 * total) for v in vec]


def bound_parts(x, info, rhs, noise, alpha, menu):
    g = info
    lam = number(x["ridge"])
    require(lam in (0.25, 4.0, 64.0, 1024.0, 16384.0, 262144.0), "unknown regularizer")
    u = list(map(float, fractions(x["direction"])))
    h = [[v / lam + int(i == j) for j, v in enumerate(row)] for i, row in enumerate(g)]
    # Fraction determinant avoids subtractive cancellation for ill-conditioned archives.
    a = [[F(v) / F(lam) + int(i == j) for j, v in enumerate(row)] for i, row in enumerate(g)]

    def det4(z):
        result = F()
        for p in itertools.permutations(range(4)):
            sign = (-1) ** sum(i > j for k, i in enumerate(p) for j in p[k + 1 :])
            result += sign * math.prod(row[j] for row, j in zip(z, p, strict=True))
        return result

    logdet = math.log(float(det4(a)))
    width = math.sqrt(max(0.0, dot(u, mat(h, u))) * lam * (logdet + 2 * math.log(6 / alpha)))
    sys = math.fsum(abs(dot(u, t)) * v for t, v, _ in noise)
    lost = math.fsum(abs(dot(u, t)) * v for t, _, v in noise)
    return u, dot(u, rhs), width, sys, lost


def _check_decision(b, old, new, config, archive, stats):
    g, rhs, noise, observed, _ = stats
    exact(
        b,
        "supported estimate lower upper sampling systematic missing approximation projection observed_se direction ridge target verdict",
    )
    a, source = old
    d, goal = new
    u, mean, r, s, k = bound_parts(b, g, rhs, noise, archive["alpha"], archive["menu"])
    rem = minus(minus(goal, source), mat(g, u))
    err = sum(map(abs, rem)) if archive["menu"] else math.sqrt(dot(rem, rem) + 2 * abs(det(rem)))
    allowed = 1e-9 * math.sqrt(dot(minus(goal, source), minus(goal, source)))
    supported = err <= allowed
    require(b["supported"] is supported, "wrong coverage claim")
    close(b["sampling"], r)
    close(b["systematic"], s)
    close(b["missing"], k)
    close(b["approximation"], config["approximation"], 0.0)
    close(b["projection"], err)
    close(b["target"], config["margin"], 0.0)
    point = (d - a) + mean
    total = math.fsum((r, s, k, err, config["approximation"]))
    close(b["lower"], point - total)
    close(b["upper"], point + total)
    if supported:
        close(b["estimate"], point)
        se2 = 0.0
        for h, signs, rows, n in observed:
            projections = [dot(x, u) / len(rows) for x in rows]
            values = mat(trans(signs), projections)
            se2 += (
                (n * dot(h, [z * z for z in values]) - dot(h, values) ** 2) / (n - 1)
                if n > 1
                else len(rows) * dot(projections, projections)
            )
        close(b["observed_se"], math.sqrt(max(0, se2)), 1e-8)
    else:
        require(b["estimate"] is None and b["observed_se"] is None, "unsupported estimate")
    expected = (
        "unsupported"
        if not supported
        else "better"
        if point - total > config["margin"]
        else "worse"
        if point + total < config["margin"]
        else "unresolved"
    )
    require(b["verdict"] == expected, "verdict")
    return point - total, point + total


def _classical(m):
    require(
        type(m) is list and 1 <= len(m) <= 12 and type(m[0]) is list and 1 <= len(m[0]) <= 12, "weights"
    )
    for row in m:
        require(
            type(row) is list
            and len(row) == len(m[0])
            and all(type(w) is int and abs(w) <= 10**9 for w in row),
            "shape",
        )
    total = sum(map(abs, itertools.chain(*m)))
    require(total > 0, "empty")
    best = max(sum(abs(dot(v, c)) for c in trans(m)) for v in itertools.product([-1, 1], repeat=len(m)))
    return (total + best) / (2 * total)


def _request(req, a, config, index):
    exact(req, "token source settings sensitivity bias_bound calibration_shots reason")
    require(req["source"] == a["source"] and len(req["settings"]) > 0, "pending request")
    for s in req["settings"]:
        setting(s)
        if a["menu"] is not None:
            require(
                s["mode"] == "product" and s["left"] in a["menu"][0] and s["right"] in a["menu"][1],
                "outside logged menu",
            )
        if config["mode"] == "product":
            require(s["mode"] == "product", "unexpected joint setting")
    for k in ("sensitivity", "bias_bound", "calibration_shots"):
        require(req[k] == config[k], "request charge or quality")
    key = canonical(
        dict(
            format="blackout.ask/2",
            ledger=canonical(a),
            config=config,
            round=index,
            settings=req["settings"],
        )
    )
    require(req["token"] == key, "request token")
    return sum(x["shots"] for x in req["settings"]) + req["calibration_shots"]


def _veto(a, stats):
    """Reconstruct the block veto and a physicality test for a planar source."""
    seen = {}
    g, rhs, noise, observed, _ = stats
    for j, (block, (h, signs, x, n)) in enumerate(zip(a["blocks"], observed, strict=True), 1):
        s = block["sensitivity"]
        e = (
            math.sqrt(2 * math.log(4 * j * (j + 1) / 0.01) / n)
            + block["lost"] / n
            + block["bias_bound"]
        ) / s
        for index, (parity, coordinate) in enumerate(zip(signs, x, strict=True)):
            mean = dot(h, parity) / (n * s)
            key = (
                (block["setting"]["left"], block["setting"]["right"])
                if a["menu"]
                else tuple(y / s for y in coordinate)
            )
            low, high = seen.get(key, (-1.0, 1.0))
            low = max(low, mean - e)
            high = min(high, mean + e)
            if low > high:
                return dict(
                    reason="inconsistent repeated settings",
                    block=j,
                    parity=index,
                    separation=low - high,
                )
            seen[key] = (low, high)
    if a["menu"] or not g:
        return None
    matrix = [[F(v) for v in r] for r in g]
    # Do not invent a tensor outside the supported subspace.
    cap = max(g[k][k] for k in range(4))
    if not cap or not _psd(
        [
            [v - F(1.0e-12 * max(1.0, cap)) * int(i == j) for j, v in enumerate(row)]
            for i, row in enumerate(matrix)
        ]
    ):
        return None
    x = _solve(matrix, list(map(F, rhs)))
    if x is None:
        return None
    a0, b, c, d = map(float, x)
    angle = 0.5 * math.atan2(2 * (a0 * c + b * d), a0 * a0 + b * b - c * c - d * d)
    s, t = math.cos(angle), math.sin(angle)
    v, w = s * a0 + t * c, s * b + t * d
    power = math.hypot(v, w)
    if power <= 1.0:
        return None
    row = [s * v / power, s * w / power, t * v / power, t * w / power]
    direction = list(map(float, _solve(matrix, list(map(F, row)))))
    smallest = float("inf")
    for lam in (0.25, 4.0, 64.0, 1024.0, 16384.0, 262144.0):
        _, point, width, bias, loss = bound_parts(
            dict(ridge=lam, direction=direction), g, rhs, noise, a["alpha"], False
        )
        smallest = min(smallest, width + bias + loss)
    if point - smallest > 1.0 + 1.0e-10:
        return dict(reason="no planar contraction", separation=point - smallest - 1.0)
    return None


def study(d):
    """Check evidence and decision, not the algorithm used to choose a candidate."""
    exact(d, "format archive config history decision sha256")
    require(
        d["format"] == "blackout.study/2"
        and d["sha256"] == canonical({k: v for k, v in d.items() if k != "sha256"}),
        "checkpoint digest",
    )
    config = d["config"]
    exact(
        config,
        "weights candidate incumbent budget batch sensitivity bias_bound margin calibration_shots mode seed approximation",
    )
    number(config["margin"], 0, 1)
    number(config["approximation"], 0, 2)
    count(config["batch"], 2, 10**6)
    count(config["budget"], 0, 10**9)
    count(config["seed"])
    count(config["calibration_shots"])
    number(config["sensitivity"], 1e-6, 1.0)
    number(config["bias_bound"], 0.0, 2.0)
    require(config["mode"] in ("product", "bell"), "acquisition mode")
    m = config["weights"]
    rate = _classical(m)
    a = dict(d["archive"])
    start = records(a)[-1]["total"]
    require(a["menu"] is None or config["mode"] == "product", "joint menu unsupported")
    require(type(d["history"]) is list, "missing history")
    for i, r in enumerate(d["history"]):
        exact(r, "format request source job blocks")
        require(
            r["source"] == a["source"] and r["format"] == "blackout.return/2" and r["blocks"], "receipt"
        )
        req = dict(
            token=r["request"],
            source=r["source"],
            settings=[b["setting"] for b in r["blocks"]],
            reason="",
            **{k: config[k] for k in ("sensitivity", "calibration_shots", "bias_bound")},
        )
        used = _request(req, a, config, i)
        require(used - config["calibration_shots"] <= config["batch"], "excess batch")
        for j, b in enumerate(r["blocks"]):
            require(
                b["job"] == f"{r['job']}/{j}"
                and b["sensitivity"] == config["sensitivity"]
                and b["calibration_shots"] == (config["calibration_shots"] if j == 0 else 0)
                and b["bias_bound"] == config["bias_bound"],
                "batch mismatch",
            )
        a["blocks"] = [*a["blocks"], *r["blocks"]]
        if a["provenance"] == "archive":
            a["provenance"] = "external-unverified"
    stats = records(a)
    report = d["decision"]
    exact(report, "status classical reference candidate bound request costs certificate")
    costs = stats[-1]
    additional = costs["total"] - start
    require(0 <= additional <= config["budget"], "unpaid attempt")
    costs.update(
        archive=start,
        additional=additional,
        remaining=config["budget"] - additional,
        acquisitions=len(d["history"]),
        inconclusive_before_acquisition=len(d["history"]),
    )
    require(canonical(report["costs"]) == canonical(costs), "costs")
    close(report["classical"], rate, 0.0)
    ref = policy(report["reference"], m, a["menu"])
    if config["incumbent"] is None:
        require(
            ref[0] == rate
            and not any(ref[1])
            and all(r[0] is None for k in ("left", "right") for r in report["reference"][k]),
            "incorrect classical incumbent",
        )
    else:
        require(report["reference"] == config["incumbent"], "incumbent")
    if config["candidate"] is not None:
        require(report["candidate"] == config["candidate"], "fixed policy changed")
    status = report["status"]
    require(
        status
        in (
            "accept",
            "reject",
            "measure",
            "hold",
            "unsupported",
            "fallback",
            "conflict",
            "tie",
            "classical",
        ),
        "decision",
    )
    issue = _veto(a, stats)
    if issue is not None:
        require(
            status == "conflict" and report["bound"] is None and report["request"] is None,
            "inconsistent observations cannot certify an action",
        )
        cert = report["certificate"]
        require(
            set(issue) == set(cert)
            and all(cert[k] == v for k, v in issue.items() if k != "separation"),
            "conflict witness",
        )
        close(cert["separation"], issue["separation"], 1.0e-8)
    elif status == "conflict":
        # Degenerate leading singular values can choose a different direction
        # in the independent numerical implementation. Never approve.
        require(
            report["certificate"]["reason"] == "no planar contraction" and report["bound"] is None,
            "unknown conflict",
        )
    elif status != "measure":
        require(report["certificate"] is None, "unexpected evidence")
    if report["bound"] is not None:
        candidate = policy(report["candidate"], m, a["menu"])
        lo, hi = _check_decision(report["bound"], ref, candidate, config, a, stats)
        if status == "accept":
            require(report["bound"]["supported"] and lo > config["margin"], "unproved improvement")
        if status == "reject":
            require(report["bound"]["supported"] and hi < config["margin"], "unproved rejection")
        if status == "tie":
            require(lo == hi == 0 and config["margin"] == 0, "not a tie")
    else:
        require(
            status in ("classical", "measure", "conflict", "unsupported"), "decision lacks evidence"
        )
    if status == "measure":
        req = report["request"]
        cost = _request(req, a, config, len(d["history"]))
        require(
            cost <= costs["remaining"] and cost - req["calibration_shots"] <= config["batch"],
            "overspend",
        )
        cert = report["certificate"]
        reason = req["reason"]
        if reason == "minimize direct contrast variance":
            require(
                a["menu"] is None and cert is not None and report["bound"] is not None,
                "missing design certificate",
            )
        elif reason == "resolve a logged setting contrast":
            require(
                a["menu"] is not None and cert is None and report["bound"] is not None,
                "menu setting request",
            )
        elif reason == "cover unknown source directions":
            require(
                cert is None
                and config["candidate"] is None
                and all(s["mode"] == "product" for s in req["settings"]),
                "invalid initial design",
            )
        else:
            raise ValueError("unknown measurement rationale")
        if cert is not None:
            require(cert["design"]["mode"] == config["mode"], "changed design mode")
            design(cert)
            require(
                cert["design"]["settings"] == req["settings"]
                and cert["design"]["sensitivity"] == req["sensitivity"],
                "detached plan",
            )
            for x, y in zip(
                itertools.chain(*stats[0]), itertools.chain(*cert["information"]), strict=True
            ):
                close(y, x)
            for x, y in zip(minus(candidate[1], ref[1]), cert["contrast"], strict=True):
                close(y, x)
    else:
        require(report["request"] is None, "unexpected request")
    proof_kind = "improvement" if status == "accept" else "decline or request"
    if status == "classical":
        require(
            config["incumbent"] is None
            and config["candidate"] is None
            and report["bound"] is None
            and report["candidate"] is None,
            "claimed classical policy has a different incumbent",
        )
        _classical_gate(a, stats, m, rate)
        proof_kind = "sufficient classical policy"
    return {
        "checked": proof_kind,
        "decision": status,
        "total_shots": costs["total"],
        "source": a["source"],
        "provenance": a["provenance"],
        "hardware_authenticated": False,
    }


def _classical_gate(a, stats, m, rate):
    if rate == 1:
        return
    g, rhs, noise, _, _ = stats
    alpha = a["alpha"]
    grid = (0.25, 4.0, 64.0, 1024.0, 16384.0, 262144.0)
    if a["menu"]:
        diag = [g[j][j] for j in range(4)]
        require(min(diag) > 0, "incomplete menu")
        for signs in itertools.product((-1.0, 1.0), repeat=4):
            if math.prod(signs) > 0:
                continue
            direction = [z / y for z, y in zip(signs, diag, strict=True)]
            largest = min(
                sum(bound_parts({"ridge": v, "direction": direction}, g, rhs, noise, alpha, True)[1:])
                for v in grid
            )
            require(largest <= 2 + 1e-11, "unproved menu locality")
        return
    rational = [[F(v) for v in row] for row in g]
    lo, hi = F(), max(rational[j][j] for j in range(4))
    for _ in range(85):
        mid = (lo + hi) / 2
        trial = [[v - mid * int(i == j) for j, v in enumerate(row)] for i, row in enumerate(rational)]
        if _psd(trial):
            lo = mid
        else:
            hi = mid
    require(lo > 0, "incomplete tensor")
    point = _solve(rational, list(map(F, rhs)))
    require(point is not None, "missing mean")
    radius = min(
        math.sqrt(
            (
                math.log(
                    determinant(
                        [[v / z + (i == j) for j, v in enumerate(row)] for i, row in enumerate(g)]
                    )
                )
                + 2 * math.log(6 / alpha)
            )
            * (float(lo) + z)
        )
        / float(lo)
        for z in grid
    )
    for x, b, lost in noise:
        u = _solve(rational, list(map(F, x)))
        radius += (b + lost) * math.sqrt(dot(u, u))
    fro = math.sqrt(dot(point, point))
    chsh = (
        len(m) == len(m[0]) == 2
        and len({abs(x) for x in itertools.chain(*m)}) == 1
        and math.prod(itertools.chain(*m)) < 0
    )
    require(
        (chsh and fro + radius <= 1 + 1e-11)
        or math.sqrt(dot(point, point) + 2 * abs(det(point))) + math.sqrt(2) * radius <= 1 + 1e-11,
        "classical sufficiency unproved",
    )


def _unique(pairs):
    out = dict(pairs)
    require(len(out) == len(pairs), "duplicate key")
    return out


def check(d):
    if d["format"] in (
        "blackout.comparison/2",
        "blackout.forecast/2",
        "blackout.budget/2",
        "blackout.alignment/1",
        "blackout.receiver/1",
        "blackout.access/1",
        "blackout.power/1",
        "blackout.envelope/1",
        "blackout.allocation/1",
        "blackout.joint/1",
        "blackout.schedule/1",
        "blackout.syndrome/1",
        "blackout.process/1",
        "blackout.readout/1",
        "blackout.gates/1",
        "blackout.hybrid/1",
    ):
        if not __package__:
            raise ValueError("Use the standalone audit.py for Pauli comparisons and forecasts")
        from .audit import check as audit

        return audit(d)
    if d["format"] == "blackout.design/2":
        return design(d)
    return study(d)


def main():
    try:
        if not sys.argv[1:]:
            raise ValueError("Usage: blackout-verify CHECKPOINT_OR_DESIGN.json [...]")
        for filename in sys.argv[1:]:
            p = Path(filename)
            require(p.stat().st_size <= 64 * 10**6, "oversized")
            doc = json.loads(
                p.read_text(encoding="utf8"),
                object_pairs_hook=_unique,
                parse_constant=lambda t: require(False, t),
            )
            print(json.dumps(check(doc), allow_nan=False, sort_keys=True))
    except (
        ValueError,
        KeyError,
        ArithmeticError,
        IndexError,
        TypeError,
        AttributeError,
        OSError,
        RecursionError,
    ) as err:
        raise SystemExit(f"Unverified: {err}") from err


if __name__ == "__main__":
    main()
