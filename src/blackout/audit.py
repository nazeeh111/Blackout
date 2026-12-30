#!/usr/bin/env python3
"""Independent numerical checker for compact Pauli experiments.

    python -ISB src/blackout/audit.py comparison.json forecast.json

This file only needs the Python standard library. It checks the supplied
statistics and witnesses, not their provenance, the optimizer, or a QPU.
It uses the regular representation of a Pauli group, with no reduction to
logical qubits. It never imports the training package or executes a circuit.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path

TOL = 2.0e-8


def need(ok, why):
    if not ok:
        raise ValueError(why)


def fields(obj, spec):
    need(type(obj) is dict and set(obj) == set(spec.split()), "unexpected document fields")


def num(x, lo=-1.0e100, hi=1.0e100):
    need(type(x) in (float, int) and math.isfinite(x) and lo <= x <= hi, "invalid scalar")
    return x


def integer(x, lo=0, hi=2 * 10**12):
    need(type(x) is int and lo <= x <= hi, "invalid counter")
    return x


def same(a, b, eps=1.0e-9):
    need(abs(num(a) - num(b)) <= eps * max(1.0, abs(b)), "witness value differs")


def vec(row, n):
    need(type(row) is list and len(row) == n, "vector shape")
    return [float(num(x)) for x in row]


def near_scale(x, y, scale):
    need(
        abs(num(x) - num(y)) <= 2.0e-10 * max(abs(y), abs(scale), 1.0e-300),
        "value differs at the scale of the query",
    )


def rounded(rational, upper):
    result = float(rational)
    if (upper and result < rational) or (not upper and result > rational):
        return math.nextafter(result, math.inf if upper else -math.inf)
    return result


def dot(u, v):
    return math.fsum(a * b for a, b in zip(u, v, strict=True))


def digest(x):
    return hashlib.sha256(
        json.dumps(x, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


def word(name, wires):
    if name == "I":
        return ()
    table = {}
    for term in name.split():
        need(re.fullmatch(r"[XYZ](0|[1-9][0-9]{0,5})", term), "unknown Pauli token")
        j = integer(int(term[1:]), 0, wires - 1)
        need(j not in table, "duplicate wire")
        table[j] = 1 + "XYZ".index(term[0])
    need(table, "empty word")
    return tuple(sorted(table.items()))


def mul(p, q):
    """Use the cyclic X Y Z multiplication table on each physical wire."""
    row = dict(q)
    phase = 0
    for j, a in p:
        b = row.get(j, 0)
        if a == b:
            del row[j]
        elif b == 0:
            row[j] = a
        else:
            phase += 1 if (a - b) % 3 == 2 else -1
            row[j] = 6 - a - b
    return tuple(sorted(row.items())), (1j) ** (phase % 4)


def closure(terms):
    group = {(): 0}
    for p in terms:
        if p not in group:
            q = len(group)
            need(q < 1024, "too many generators")
            for v, i in list(group.items()):
                group[mul(p, v)[0]] = i + q
    return group


class Algebra:
    def __init__(self, names, wires):
        self.wires = wires
        self.words = [word(w, wires) for w in names]
        self.id = {w: j for j, w in enumerate(self.words)}
        self.n = len(names)
        need(
            self.n == len(self.id) and self.n <= 1023 and () not in self.id, "repeated or trivial word"
        )
        self.products = {}
        self._groups = {}

    def index(self, w):
        return self.id[word(w, self.wires)]

    def visible(self, row):
        need(
            len(row) == self.wires and all(type(x) is int and 0 <= x < 3 for x in row),
            "detector settings",
        )
        return frozenset(j for j, p in enumerate(self.words) if all(row[k] + 1 == a for k, a in p))

    def maximal(self, allowed):
        if allowed is not None:
            sets = {self.visible(row) for row in allowed}
            return {v for v in sets if v and not any(v < w for w in sets)}
        # Independent enumeration via maximal cliques of the compatibility graph.
        neighbors = [set() for _ in self.words]
        for i, j in itertools.combinations(range(self.n), 2):
            second = dict(self.words[j])
            if all(second.get(k, v) == v for k, v in self.words[i]):
                neighbors[i].add(j)
                neighbors[j].add(i)
        result = set()
        todo = [(frozenset(), set(range(self.n)), set())]
        while todo:
            group, candidates, excluded = todo.pop()
            if not candidates and not excluded:
                result.add(group)
                need(len(result) <= 512, "too many settings")
                continue
            pivot = max(candidates | excluded, key=lambda v: len(candidates & neighbors[v]))
            for j in sorted(candidates - neighbors[pivot]):
                todo.append((group | {j}, candidates & neighbors[j], excluded & neighbors[j]))
                candidates.remove(j)
                excluded.add(j)
        return result

    def values(self, vector, visible):
        """All joint scores via a Walsh transform of compatible parities."""
        if visible not in self._groups:
            table = closure(self.words[i] for i in sorted(visible))
            need(len(table) == len(visible) + 1, "incomplete visible algebra")
            self._groups[visible] = {i: table[self.words[i]] for i in visible}
        table = self._groups[visible]
        out = [0] * (len(table) + 1)
        for i, k in table.items():
            out[k] = vector[i]
        h = 1
        while h < len(out):
            for j in range(0, len(out), 2 * h):
                for i in range(j, j + h):
                    x, y = out[i], out[i + h]
                    out[i], out[i + h] = x + y, x - y
            h *= 2
        return out

    def positive(self, identity, coefficients, *, strict=False):
        """Test positivity by left multiplication in the whole algebra.

        Add a documented numerical tolerance before complex Cholesky.
        Conservatively fail the check if a pivot cannot be resolved.
        """
        num(identity)
        norm = math.fsum(map(abs, coefficients))
        if identity >= norm:
            return
        size = self.n + 1
        pad = 0.0 if strict else 1.0e-10 * max(1.0, abs(identity), norm)
        need(identity + pad > 0, "negative trace")
        a = [[0j] * size for _ in range(size)]
        for j in range(size):
            a[j][j] = identity + pad
        for i, t in enumerate(coefficients):
            if t == 0:
                continue
            if i not in self.products:
                action = []
                for w in [(), *self.words]:
                    v, phase = mul(self.words[i], w)
                    action.append((0 if not v else self.id[v] + 1, phase))
                self.products[i] = action
            for j, (k, phase) in enumerate(self.products[i]):
                a[k][j] += t * phase
        for j, row in enumerate(a):
            pivot = row[j].real
            need(pivot > 0 and math.isfinite(pivot), "operator fails positivity")
            active = [k for k in range(j + 1, size) if row[k]]
            for k in active:
                v = row[k].conjugate() / pivot
                for m in active:
                    if m >= k:
                        a[k][m] -= v * row[m]


def lower_binomial(p, price):
    """Invert a bounded-mean Chernoff exponent, independently of training code."""
    if not p:
        return 0.0
    a, b = 0.0, p
    for _ in range(65):
        m = (a + b) / 2
        if not m or m >= 1.0:
            break
        cost = p * (math.log(p) - math.log(m))
        if p < 1.0:
            cost += (1 - p) * (math.log1p(-p) - math.log1p(-m))
        if cost >= price:
            a = m
        else:
            b = m
    return a


def parity(row, space, alpha):
    fields(row, "kind round word matches signed lost bias lower upper")
    j = space.index(row["word"])
    k = len(space.words[j])
    n = integer(row["matches"], 1)
    lost = integer(row["lost"], 0, n)
    z = integer(row["signed"], lost - n, n - lost)
    need((n - lost + z) % 2 == 0, "impossible parity total")
    b = num(row["bias"], 0, 2.0)
    budget = (
        math.log(16 * k * (k + 1) / alpha)
        + math.log(math.comb(space.wires, k))
        + k * math.log(3)
        + 0.5 * math.log(n)
    ) / n
    lower = max(-1.0, 2 * lower_binomial((n - lost + z) / (2 * n), budget) - 1 - b)
    upper = min(1.0, 1 - 2 * lower_binomial((n - lost - z) / (2 * n), budget) + b)
    same(row["lower"], lower)
    same(row["upper"], upper)
    return [float(i == j) for i in range(space.n)], lower, upper


def ticket(obj, base, space):
    fields(
        obj,
        "token source ledger round basis shots calibration_shots tv alpha terms minimum maximum query directions",
    )
    need(digest({k: v for k, v in obj.items() if k != "token"}) == obj["token"], "changed commitment")
    need(base["source"] == obj["source"], "source changed")
    k = integer(obj["round"], 1)
    num(obj["tv"], 0.0, 1.0)
    integer(obj["shots"], 1, 10**9)
    integer(obj["calibration_shots"])
    expected = base["proof"]["alpha"] / (2 * k * (k + 1))
    need(num(obj["alpha"]) == expected, "incorrect confidence payment")
    visible = space.visible(obj["basis"])
    q = [0.0] * space.n
    for w, c in obj["terms"]:
        i = space.index(w)
        need(i in visible and not q[i] and c != 0, "incompatible, zero or repeated score term")
        q[i] = num(c)
    outcomes = space.values([Fraction(x) for x in q], visible)
    need(min(outcomes) < max(outcomes), "uninformative score")
    need(
        num(obj["minimum"]) == rounded(min(outcomes), False)
        and num(obj["maximum"]) == rounded(max(outcomes), True),
        "changed attainable score range",
    )
    need(obj["tv"] == base["proof"]["contract"]["tv"], "changed total variation contract")
    return q, visible


def scored(row, base, space):
    fields(row, "kind batch signed lost")
    batch = row["batch"]
    q, _ = ticket(batch, base, space)
    n = batch["shots"]
    lost = integer(row["lost"], 0, n)
    total = Fraction()
    for (_w, c), s in zip(batch["terms"], row["signed"], strict=True):
        integer(s, lost - n, n - lost)
        need((n - lost + s) % 2 == 0, "invalid parity total")
        total += s * Fraction(c)
    a, b = batch["minimum"], batch["maximum"]
    left, right = Fraction(a), Fraction(b)
    need((n - lost) * left <= total <= (n - lost) * right, "impossible score sum")
    level = math.log(2 / batch["alpha"]) / n
    positive = float((total - (n - lost) * left) / (n * (right - left)))
    r = float(((n - lost) * right - total) / (n * (right - left)))
    floor = max(0.0, lower_binomial(max(0.0, min(1.0, positive)), level) - batch["tv"])
    cap = max(0.0, lower_binomial(max(0.0, min(1.0, r)), level) - batch["tv"])
    scale = math.hypot(*q)
    need(scale > 0, "zero score")
    return [x / scale for x in q], (a + floor * (b - a)) / scale, (b - cap * (b - a)) / scale


class Problem:
    def __init__(self, doc):
        fields(
            doc, "format ledger source question status lower upper missing rank inner_width costs proof"
        )
        need(doc["format"] == "blackout.comparison/2", "comparison version")
        self.doc = doc
        q = doc["question"]
        fields(q, "terms anchors offset approximation margin")
        proof = doc["proof"]
        fields(proof, "wires alpha contract words constraints center witness")
        alpha = num(proof["alpha"], 1.0e-12, 0.5)
        n = integer(proof["wires"], 1, 65536)
        space = self.space = Algebra(proof["words"], n)
        need((1 << integer(doc["rank"], 0, 10)) == space.n + 1, "rank")
        requested = [word(w, n) for w in [*(w for w, x in q["terms"]), *q["anchors"]]]
        need(set(closure(requested)) == {(), *space.words}, "wrong closure")
        self.h = [0.0] * space.n
        for w, x in q["terms"]:
            index = space.index(w)
            need(not self.h[index] and x != 0, "uncombined terms")
            self.h[index] = num(x)
        self.eps = num(q["approximation"], 0.0)
        cost = doc["costs"]
        fields(
            cost,
            "archive measurements calibration total additional remaining acquisitions rows_with_loss",
        )
        for k in cost:
            integer(cost[k], 0, 3 * 10**12)
        need(
            cost["total"]
            == cost["calibration"] + cost["measurements"]
            == cost["archive"] + cost["additional"]
            and cost["rows_with_loss"] <= cost["measurements"],
            "inconsistent costs",
        )
        self.rows = []
        recorded = {}
        scores = {}
        increments = {}
        policy = proof["contract"]
        fields(policy, "archive_bias tv origin archive_calibration archive_lost batches")
        need(policy["origin"] in ("simulation", "archive", "external-unverified"), "source label")
        num(policy["archive_bias"], 0.0, 2.0)
        num(policy["tv"], 0.0, 1.0)
        initial = cost["archive"] - integer(policy["archive_calibration"], 0, cost["archive"])
        integer(policy["archive_lost"], 0, initial)
        need(len(policy["batches"]) == cost["acquisitions"], "missing batches")
        calibrated = policy["archive_calibration"]
        measured = initial
        lost_total = policy["archive_lost"]
        for batch in policy["batches"]:
            fields(batch, "basis token shots calibration lost parity")
            visible = space.visible(batch["basis"])
            measured += integer(batch["shots"], 1, 10**9)
            lost_total += integer(batch["lost"], 0, batch["shots"])
            calibrated += integer(batch["calibration"])
        need(
            (measured, calibrated, lost_total)
            == (cost["measurements"], cost["calibration"], cost["rows_with_loss"]),
            "attempts differ from accounting",
        )
        for row in proof["constraints"]:
            if row["kind"] == "parity":
                entry = parity(row, space, alpha)
                w = row["word"]
                t = integer(row["round"], 0, cost["acquisitions"])
                need(
                    row["matches"] <= cost["measurements"] and row["lost"] <= cost["rows_with_loss"],
                    "missing payment",
                )
                if t == 0:
                    need(
                        row["matches"] <= initial
                        and row["lost"] <= policy["archive_lost"]
                        and row["bias"] == policy["archive_bias"],
                        "archive cost or bias",
                    )
                else:
                    batch = policy["batches"][t - 1]
                    prior = recorded.get(w, {})
                    need(row["bias"] == max(policy["archive_bias"], 2 * policy["tv"]), "pooled bias")
                    need(
                        row["matches"] - prior.get("matches", 0) == batch["shots"]
                        and row["lost"] - prior.get("lost", 0) == batch["lost"],
                        "pooled exposure",
                    )
                    inc = row["signed"] - prior.get("signed", 0)
                    increments.setdefault(t, {})[space.index(w)] = inc
                if w in recorded:
                    old = recorded[w]
                    need(
                        t > old["round"]
                        and row["matches"] > old["matches"]
                        and row["lost"] >= old["lost"]
                        and abs(row["signed"] - old["signed"])
                        <= row["matches"] - old["matches"] - row["lost"] + old["lost"],
                        "invalid acquisition prefix",
                    )
                recorded[w] = row
            else:
                need(row["kind"] == "score", "unknown evidence")
                entry = scored(row, doc, space)
                batch = row["batch"]
                need(
                    batch["round"] not in scores and batch["round"] <= cost["acquisitions"],
                    "duplicate score",
                )
                scores[batch["round"]] = row
            self.rows.append(entry)
        for t, batch in enumerate(policy["batches"], 1):
            visible = space.visible(batch["basis"])
            only = batch["parity"]
            if only is not None:
                p = word(only, space.wires)
                need(all(batch["basis"][j] + 1 == x for j, x in p), "wrong parity setting")
                visible = frozenset({space.id[p]} if p in space.id else ())
            inc = increments.get(t, {})
            need(set(inc) == visible, "missing or unexpected parity increment")
            # Exact Walsh inversion: all retained subgroup outcomes must
            # have nonnegative INTEGER multiplicities, including after loss.
            observed = batch["shots"] - batch["lost"]
            if visible:
                vals = space.values([inc.get(i, 0) for i in range(space.n)], visible)
                need(
                    all((v + observed) >= 0 and (v + observed) % len(vals) == 0 for v in vals),
                    "inconsistent joint counts",
                )
            if t in scores:
                score = scores[t]
                request = score["batch"]
                need(
                    score["lost"] == batch["lost"]
                    and request["token"] == batch["token"]
                    and request["basis"] == batch["basis"]
                    and request["shots"] == batch["shots"]
                    and request["calibration_shots"] == batch["calibration"],
                    "detached score batch",
                )
                for (term, _), signed in zip(request["terms"], score["signed"], strict=True):
                    need(inc.get(space.index(term)) == signed, "score differs from matched counts")
        observed = {word(name, n) for name, item in recorded.items() if item["matches"] > item["lost"]}
        need(
            sorted(word(w, n) for w, _ in q["terms"] if word(w, n) not in observed)
            == sorted(word(w, n) for w in doc["missing"]),
            "wrong direct coverage",
        )
        self.witness(proof["witness"])
        lower, upper = proof["witness"]["bounds"]
        if proof["witness"]["inner"] is None:
            need(doc["inner_width"] is None, "invented inner bound")
        else:
            same(doc["inner_width"], proof["witness"]["inner"])
        offset = Fraction(num(q["offset"]))
        certified_low = rounded(offset + Fraction(lower) - Fraction(self.eps), False)
        certified_high = rounded(offset + Fraction(upper) + Fraction(self.eps), True)
        need(
            num(doc["lower"]) == certified_low and num(doc["upper"]) == certified_high,
            "reported endpoints differ from the spectral certificate",
        )
        center = proof["center"]
        if center is not None:
            self.state(center)
        target = num(q["margin"])
        if upper - lower < -1.0e-9:
            status = "conflict"
        elif center is None or upper < lower:
            status = "unchecked"
        elif certified_low > target:
            status = "better"
        elif certified_high < target:
            status = "worse"
        else:
            status = "unresolved"
        need(status == doc["status"], "unsupported decision")

    def state(self, reported):
        z = vec(reported, self.space.n)
        self.space.positive(1.0, z)
        for x, a, b in self.rows:
            need(a - TOL <= dot(x, z) <= b + TOL, "state inconsistent with archive")
        return z

    def inner(self, obj, visible=None, price=None):
        if obj["states"] is None:
            need(
                obj["inner"] is None or (not any(self.h) and obj["inner"] == 0), "missing inner states"
            )
            return obj["inner"]
        a, b = (self.state(v) for v in obj["states"])
        delta = [x - y for x, y in zip(a, b, strict=True)]
        if visible is not None:
            values = self.space.values(delta, visible)
            need(sum(map(abs, values)) / (2 * len(values)) <= price + TOL, "states are distinguishable")
        inner = dot(delta, self.h)
        near_scale(obj["inner"], inner, math.hypot(*self.h))
        return inner

    def witness(self, obj, visible=None, price=None):
        fields(obj, "coefficients score bounds price states inner iterations")
        integer(obj["iterations"], 0, 100000)
        lo, hi = vec(obj["bounds"], 2)
        q = vec(obj["score"], self.space.n)
        if visible is None:
            need(not any(q) and obj["price"] == 0, "unpaid evidence")
        else:
            vals = self.space.values(q, visible)
            near_scale(obj["price"], price * (max(vals) - min(vals)), math.hypot(*q))
        for v, direction, end in zip(obj["coefficients"], (1, -1), (hi, -lo), strict=True):
            w = vec(v, len(self.rows))
            coeff = [direction * (x - y) for x, y in zip(q, self.h, strict=True)]
            for t, (x, a, b) in zip(w, self.rows, strict=True):
                end -= max(t * a, t * b)
                coeff = [r + t * y for r, y in zip(coeff, x, strict=True)]
            # No tolerance may add feasibility to a decision bound. Pay
            # even the checker arithmetic from the solver's outward pad.
            guard = 2.0e-12 * (math.hypot(*self.h) + sum(map(abs, w)) + sum(map(abs, coeff)))
            self.space.positive(end - guard, coeff, strict=True)
        inside = self.inner(obj, visible, price)
        if inside is not None:
            need(inside <= hi - lo + obj["price"] + TOL, "negative duality gap")


def forecast(doc):
    fields(doc, "format batch current_width guaranteed_width lower_limit options proof")
    p = doc["proof"]
    fields(p, "comparison allowed option price numeric_guard witness alternatives")
    base = p["comparison"]
    context = Problem(base)
    space = context.space
    need(base["status"] == "unresolved", "unnecessary forecast")
    b = doc["batch"]
    q, visible = ticket(b, base, space)
    need(
        b["ledger"] == base["ledger"]
        and b["round"] == base["costs"]["acquisitions"] + 1
        and b["query"] == digest(base["question"])
        and b["shots"] + b["calibration_shots"] <= base["costs"]["remaining"],
        "detached experiment",
    )
    need(
        q == p["witness"]["score"] and b["directions"] == p["witness"]["coefficients"],
        "score substituted",
    )
    k = min(1.0, math.sqrt(2 * math.log(2 / b["alpha"]) / b["shots"]) + 2 * b["tv"])
    same(p["price"], k)
    context.witness(p["witness"], visible, k)
    same(doc["current_width"], base["upper"] - base["lower"])
    lo, hi = p["witness"]["bounds"]
    guard = 2.0e-9 * (
        math.hypot(*context.h) + sum(map(abs, q)) + sum(abs(x) for w in b["directions"] for x in w)
    ) + 4 * math.ulp(base["question"]["offset"])
    near_scale(p["numeric_guard"], guard, guard)
    near_scale(
        doc["guaranteed_width"],
        hi - lo + p["witness"]["price"] + 2 * context.eps + guard,
        math.hypot(*context.h),
    )
    need(doc["guaranteed_width"] < doc["current_width"], "no predicted contraction")
    menu = space.maximal(p["allowed"])
    n = integer(doc["options"], 1, 512)
    need(len(p["alternatives"]) == n == len(menu), "setting count")
    option = integer(p["option"], 0, n - 1)
    need(p["alternatives"][option]["basis"] == b["basis"], "different setting")
    all_inner = []
    for item in p["alternatives"]:
        fields(item, "basis inner states")
        if p["allowed"] is not None:
            need(item["basis"] in p["allowed"], "excluded setting")
        observed = space.visible(item["basis"])
        need(observed in menu, "repeated or dominated setting")
        menu.remove(observed)
        all_inner.append(context.inner(item, observed, k))
    if None in all_inner:
        need(doc["lower_limit"] is None, "unproved floor")
    else:
        near_scale(doc["lower_limit"], min(all_inner) + 2 * context.eps, math.hypot(*context.h))
        need(doc["lower_limit"] <= doc["guaranteed_width"] + TOL, "impossible lower bound")
    return dict(
        checked="forecast",
        options=n,
        lower_limit=doc["lower_limit"],
        worst_width=doc["guaranteed_width"],
    )


def budget(doc):
    fields(
        doc, "format comparison target limit forecast excluded predecessor searches shots total status"
    )
    base = doc["comparison"]
    context = Problem(base)
    need(base["status"] not in ("conflict", "unchecked"), "wrong archive for acquisition")
    target = num(doc["target"], 0.0)
    cap = integer(doc["limit"], 0, 10**9)
    integer(doc["searches"], 0, 40)
    chosen = doc["forecast"]
    excluded = doc["excluded"]
    prior = doc["predecessor"]
    if excluded is not None:
        integer(excluded, 0, cap)
        alpha = base["proof"]["alpha"]
        tv = base["proof"]["contract"]["tv"]
        j = base["costs"]["acquisitions"] + 1
        delta = alpha / (2 * j * (j + 1))
        risk = min(1.0, 2 * tv + math.sqrt(2 * math.log(2 / delta) / excluded)) if excluded else 1.0
        if prior == {"no_information": True}:
            need(risk == 1.0, "a batch can be informative")
            floor = base["inner_width"]
        else:
            fields(prior, "allowed alternatives alpha tv")
            need(prior["alpha"] == delta and prior["tv"] == tv, "wrong price")
            if chosen is not None:
                need(prior["allowed"] == chosen["proof"]["allowed"], "changed menu")
            menu = context.space.maximal(prior["allowed"])
            floors = []
            for item in prior["alternatives"]:
                fields(item, "basis inner states")
                if prior["allowed"] is not None:
                    need(item["basis"] in prior["allowed"], "unsupported basis")
                observed = context.space.visible(item["basis"])
                need(observed in menu, "repeated or nonmaximal basis")
                menu.remove(observed)
                floors.append(context.inner(item, observed, risk))
            need(not menu and floors and None not in floors, "incomplete lower witness")
            floor = min(floors)
        need(
            floor is not None and floor + 2 * context.eps > target + 1.0e-7 * math.hypot(*context.h),
            "unproven exclusion",
        )
    else:
        need(prior is None, "unexpected predecessor")
    if chosen is None:
        if base["upper"] - base["lower"] <= target:
            state = "satisfied"
            shots = total = 0
        else:
            state = "insufficient" if excluded == cap else "undetermined"
            shots = total = None
    else:
        forecast(chosen)
        shots = chosen["batch"]["shots"]
        total = shots + chosen["batch"]["calibration_shots"]
        need(
            shots <= cap
            and (excluded is None or excluded < shots)
            and chosen["proof"]["comparison"] == base
            and chosen["guaranteed_width"] <= target,
            "proposal fails target or is detached",
        )
        state = "minimum" if excluded == shots - 1 else "feasible"
    need(doc["status"] == state and doc["shots"] == shots and doc["total"] == total, "wrong cost claim")
    return dict(checked="budget", status=state, shots=shots, with_calibration=total)


def check(doc):
    if doc["format"] == "blackout.budget/2":
        result = budget(doc)
    elif doc["format"] == "blackout.forecast/2":
        result = forecast(doc)
    else:
        Problem(doc)
        result = dict(
            checked="comparison", decision=doc["status"], interval=[doc["lower"], doc["upper"]]
        )
    return {**result, "numerical_tolerance": TOL, "hardware_authenticated": False}


def _unique(pairs):
    x = dict(pairs)
    need(len(x) == len(pairs), "duplicate keys")
    return x


if __name__ == "__main__":
    try:
        need(sys.argv[1:], "usage: python -ISB audit.py DOCUMENT.json [...]")
        for file in sys.argv[1:]:
            path = Path(file)
            need(path.stat().st_size <= 64_000_000, "oversize")
            print(
                json.dumps(
                    check(
                        json.loads(
                            path.read_text(encoding="utf8"),
                            object_pairs_hook=_unique,
                            parse_constant=lambda x: need(False, "nonfinite"),
                        )
                    ),
                    allow_nan=False,
                )
            )
    except (
        ValueError,
        KeyError,
        ArithmeticError,
        TypeError,
        OSError,
        AttributeError,
        IndexError,
        RecursionError,
    ) as e:
        raise SystemExit(f"Unverified: {e}") from e
