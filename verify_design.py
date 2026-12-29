#!/usr/bin/env python3
"""Clock certificate verifier. Pure Python. No optimization package needed."""

from __future__ import annotations

import json
import math
import re
import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def need(b, msg):
    if not b:
        raise ValueError(msg)


def unique(items):
    d = dict(items)
    need(len(d) == len(items), "duplicate field")
    return d


def read(p):
    return json.loads(Path(p).read_text(), object_pairs_hook=unique)


def rational(x, *, coefficient=False):
    """12² rational inputs can yield much larger derived dual prices."""
    if type(x) is int:
        q = F(x)
    elif type(x) is str and coefficient:
        need(
            len(x) <= 128 and re.fullmatch(r"[+-]?(?:[0-9]+(?:/[0-9]+|\.[0-9]*)?|\.[0-9]+)", x),
            "unsafe coefficient",
        )
        try:
            q = F(x)
        except ZeroDivisionError as exc:
            raise ValueError("zero denominator") from exc
    else:
        need(
            type(x) is str and len(x) <= 12500 and re.fullmatch(r"-?[0-9]+(?:/[0-9]+)?", x),
            "unsafe rational",
        )

        def parse(t):
            v = 0
            need(len(t) <= 6200, "oversize integer")
            for i in range(0, len(t), 200):
                chunk = t[i : i + 200]
                v = v * 10 ** len(chunk) + int(chunk)
            return v

        num, sep, den = x.lstrip("-").partition("/")
        d = parse(den) if sep else 1
        need(d > 0, "zero denominator")
        q = F((-1 if x.startswith("-") else 1) * parse(num), d)
    if coefficient:
        need(max(q.numerator.bit_length(), q.denominator.bit_length()) <= 128, "coefficient range")
    return q


def vec(row, n):
    need(type(row) is list and len(row) == n, "dimension")
    return [rational(x) for x in row]


def array(a, n, k):
    need(type(a) is list and len(a) == n, "array dimension")
    return [vec(line, k) for line in a]


def check(doc):
    need(doc["format"] == "blackout.clock-design/1", "wrong format")
    spec = doc["spec"]
    need(type(spec) is dict and set(spec) == {"rows", "columns", "bonus"}, "spec")
    a, b = spec["rows"], spec["columns"]
    need(type(a) is list and type(b) is list, "histogram shape")
    n, k = len(a), len(b)
    need(1 <= n <= 12 and 1 <= k <= 12, "clock size")
    need(all(type(z) is int and 0 < z <= 10**9 for z in a + b) and sum(a) == sum(b), "histograms")
    table = spec["bonus"]
    need(
        type(table) is list and len(table) == n and all(type(t) is list and len(t) == k for t in table),
        "bonus table must be rectangular",
    )
    p = array(doc["mass"], n, k)
    need(all(v >= 0 for row in p for v in row), "negative mass")
    need(list(map(sum, p)) == a and list(map(sum, zip(*p))) == b, "marginal changed")
    u = vec(doc["left_cover"], n)
    v = vec(doc["right_cover"], k)
    need(min(u + v) >= 0, "negative cover")
    price = vec(doc["prices"], n + k)
    adversary = array(doc["adversary"], n, k)
    need(min(z for row in adversary for z in row) >= 0, "negative adversary")
    need(max(map(sum, adversary)) <= 1 and max(map(sum, zip(*adversary))) <= 1, "variance budget")
    predicted = protected = F()
    for i in range(n):
        for j in range(k):
            q = table[i][j]
            if q is None:
                need(p[i][j] == adversary[i][j] == 0, "forbidden cell")
                continue
            s = rational(q, coefficient=True)
            need(-8 <= s <= 1, "invalid normalized score")
            need(u[i] + v[j] >= p[i][j], "unprotected clock mass")
            need(price[i] + price[n + j] + adversary[i][j] >= s, "inadequate dual price")
            predicted += p[i][j] * s
            protected += p[i][j] * adversary[i][j]
    cap = sum(u + v)
    need(cap == protected, "inexact coverage")
    possible = sum(x * y for x, y in zip(price, a + b))
    need(predicted - cap == possible == sum(a) * rational(doc["margin_units"]), "duality gap")
    need(
        math.isclose(
            (math.sqrt(2) - 1) * 25 * float(possible / sum(a)),
            doc["guaranteed_pp"],
            abs_tol=1e-12,
            rel_tol=1e-14,
        ),
        "wrong converted margin",
    )
    return {"optimal_units": doc["margin_units"], "protected_mass": str(cap / sum(a))}


def series(doc):
    m = doc["leaves"]
    need(type(m) is int and 1 <= m <= 11, "leaves")
    hist = [m] + [1] * m
    t = m + 1
    r0 = F(math.isqrt(2 * 10**32) + 1, 10**16)
    need(r0**2 > 2, "rounding")
    v = rational(doc["visibility"], coefficient=True)
    decay = rational(doc["retention"], coefficient=True)
    need(0 <= v <= 1 and 0 <= decay <= 1, "storage")
    spec = doc["optimal"]["spec"]
    need(spec["rows"] == spec["columns"] == hist, "fixed marginals")
    bonus = [[rational(q, coefficient=True) for q in row] for row in spec["bonus"]]
    for i in range(t):
        for j in range(t):
            raw = 1 - (1 - v * decay ** (i + j)) * (2 + r0)
            need(bonus[i][j] <= raw < bonus[i][j] + F(1, 10**12), "noise mapping")
    for key in ("aligned", "crossed"):
        mass = doc[key]["mass"]
        aligned = key == "aligned"
        for i, row in enumerate(mass):
            for j, q in enumerate(row):
                need(
                    q == (hist[i] * int(i == j) if aligned else int(bool(i) != bool(j))),
                    "world changed",
                )
        need(list(map(sum, mass)) == list(map(sum, zip(*mass))) == hist, "detectable change")
        cap = F(1) if aligned else F(1, m)
        actual = sum(q * bonus[i][j] for i, row in enumerate(mass) for j, q in enumerate(row)) / (2 * m)
        need(
            cap == rational(doc[key]["ceiling_units"])
            and actual - cap == rational(doc[key]["margin_units"]),
            "analytic star result",
        )
    opt = check(doc["optimal"])
    if v == decay == 1:
        need(F(opt["protected_mass"]) == F(1, t), "balanced optimum")
        p = array(doc["optimal"]["mass"], t, t)
        for i in range(t):
            for j in range(t):
                need(p[i][j] == F(hist[i] + hist[j], t) - F(2 * m, t * t), "unique optimizer")
    return opt


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for file in sys.argv[1:]:
            r = read(file)
            print(file, check(r) if "format" in r else series(r))
    else:
        study = read(ROOT / "results/clock-designs.json")
        for d in study["clocks"]:
            print("Identical marginal clocks", d["leaves"], d["retention"], series(d))
        need(len(study["other"]) == 24 and len(study["clocks"]) == 4, "missing stress")
        for example in study["other"]:
            check(example)
        need(study["restricted"]["spec"] == read(ROOT / "examples/corridor.json"), "wrong example")
        need(check(study["restricted"])["optimal_units"] == "63/160", "corridor value")
        print("All 29 design optima certified with rational primal and dual witnesses.")
