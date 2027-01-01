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
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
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
    value = tuple(sorted(table.items()))
    need(name == " ".join("XYZ"[a - 1] + str(j) for j, a in value), "noncanonical Pauli spelling")
    return value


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


def _reduce(p, pivots):
    active = {(i, a) for i, axis in p for a in (1, 3) if axis == 2 or axis == a}
    while active and min(active) in pivots:
        active = active ^ pivots[min(active)]
    return active


def _binary_basis(terms):
    pivots = {}
    for p in terms:
        row = _reduce(p, pivots)
        if row:
            pivots[min(row)] = row
    return pivots


class Algebra:
    def __init__(self, names, wires, sizes=None, spins=()):
        self.spin = False
        self.factored = sizes is not None
        self.wires = wires
        self.words = [word(w, wires) for w in names]
        self.id = {w: j for j, w in enumerate(self.words)}
        self.n = len(names)
        need(self.n == len(self.id) and () not in self.id, "repeated or trivial word")
        self.products = {}
        self._groups = {}
        if sizes is None:
            need(self.n <= 1023, "too many generators")
            self.parts = [(slice(0, self.n), self)]
            return
        need(type(sizes) is list and 1 <= len(sizes) <= wires, "invalid partition")
        need(
            len(set(spins)) == len(spins) and all(integer(i, 0, len(sizes) - 1) == i for i in spins),
            "bad spin indices",
        )
        need(sum(integer(k, 1, 1023) for k in sizes) == self.n, "incomplete partition")
        self.parts = []
        sites = {}
        start = 0
        for size in sizes:
            s = slice(start, start + size)
            block = Algebra(names[s], wires)
            block.spin = len(self.parts) in spins
            for p in block.words:
                for i, axis in p:
                    owner, original = sites.setdefault(i, (start, axis))
                    if owner == start and original != axis:
                        sites[i] = (start, None)
                    need(owner == start or original == axis, "incompatible axes across blocks")
            self.parts.append((s, block))
            start += size

    def verify_closure(self, requested, rank):
        need(all(not w or w in self.id for w in requested), "missing required word")
        total = 0
        for _, block in self.parts:
            inputs = {w for w in requested if w in block.id}
            if block.spin:
                need(inputs == set(block.words), "unexpected spin coordinate")
                for p, q in itertools.combinations(inputs, 2):
                    need(mul(p, q)[1].real == 0, "spin terms must anticommute")
            else:
                generated = closure(inputs)
                need(set(generated) == {(), *block.words}, "wrong closure")
            total += len(_binary_basis(inputs))
        actual = len(_binary_basis(requested))
        # Check dependence before the rank metadata for clearer errors.
        if actual == total:
            need(integer(rank, 0, 2 * self.wires) == actual, "rank")
            return
        # Jordan factors can share invisible central products. Eliminate
        # any block whose every retained word lies outside the binary
        # span of all other remaining blocks. This also proves that
        # products with one chosen word per block cannot cancel.
        left = [block.words for _, block in self.parts]
        while left:
            support = [{i for p in group for i, _ in p} for group in left]
            used = {}
            for sites in support:
                for site in sites:
                    used[site] = used.get(site, 0) + 1
            remove = [j for j, g in enumerate(left) if all(any(used[i] == 1 for i, _ in w) for w in g)]
            if not remove:
                for j, g in enumerate(left):
                    other = _binary_basis(w for k, part in enumerate(left) if k != j for w in part)
                    if all(_reduce(w, other) for w in g):
                        remove.append(j)
            need(remove, "dependent blocks")
            for j in reversed(remove):
                del left[j]
        need(integer(rank, 0, 2 * self.wires) == actual, "rank")

    def tables(self, vector, visible):
        for s, block in self.parts:
            local = frozenset(i - s.start for i in range(s.start, s.stop) if i in visible)
            if local:
                yield block.values(vector[s], local)

    def extrema(self, vector, visible):
        # The parity spans form a direct sum. Strings attaining all local
        # extrema simultaneously are admissible classical outcomes.
        lo = hi = 0
        for values in self.tables(vector, visible):
            lo += min(values)
            hi += max(values)
        return lo, hi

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
        if self.spin:
            need(
                identity + pad >= 0
                and Fraction(identity + pad) ** 2 >= sum(Fraction(x) ** 2 for x in coefficients),
                "outside spin ball",
            )
            return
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


@lru_cache(maxsize=4096)
def _rate(n, wires, k, alpha):
    factor = 16 * k * (k + 1) * math.comb(wires, k) * 3**k
    return (Decimal(factor) / Decimal(alpha)).ln() + Decimal(n).ln() / 2


@lru_cache(maxsize=16384)
def _safe(n, wires, k, alpha, successes, endpoint, bias):
    """Verify the proposed endpoint itself before amplifying it by a weight."""
    if endpoint == -1:
        return True
    with localcontext() as ctx:
        ctx.prec = 46
        p = Decimal(successes) / n
        q = (1 + Decimal(endpoint) + Decimal(bias)) / 2
        if q <= 0:
            return True
        if q >= p:
            return False
        cost = successes * (p / q).ln()
        if successes < n:
            cost += (n - successes) * ((1 - p) / (1 - q)).ln()
        return cost >= _rate(n, wires, k, alpha)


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
    lo, hi = row["lower"], row["upper"]
    need(
        -1.0 <= lo <= hi <= 1.0
        and _safe(n, space.wires, k, alpha, (n - lost + z) // 2, lo, b)
        and _safe(n, space.wires, k, alpha, (n - lost - z) // 2, -hi, b),
        "parity interval does not pay for its endpoints",
    )
    return [float(i == j) for i in range(space.n)], lo, hi


def ticket(obj, base, space):
    anytime = base["proof"]["contract"].get("anytime", False)
    fields(
        obj,
        "token source ledger round basis shots calibration_shots tv alpha terms minimum maximum query directions"
        + (" stopping" if anytime else "")
        + (" stake" if "stake" in obj else ""),
    )
    if "stake" in obj:
        need(anytime, "fixed batch has a sequential stake")
        num(obj["stake"], 1e-12, 1.0)
    if anytime:
        low, high = vec(obj["stopping"], 2)
        need(low <= high, "invalid stopping offsets")
    need(digest({k: v for k, v in obj.items() if k != "token"}) == obj["token"], "changed commitment")
    need(base["source"] == obj["source"], "source changed")
    k = integer(obj["round"], 1)
    num(obj["tv"], 0.0, 1.0)
    integer(obj["shots"], 1, 10**9)
    integer(obj["calibration_shots"])
    fresh = base["proof"]["alpha"] / (2 if "lock" in base["proof"]["contract"] else 1)
    expected = fresh / (2 * k * (k + 1))
    need(num(obj["alpha"]) == expected, "incorrect confidence payment")
    visible = space.visible(obj["basis"])
    q = [0.0] * space.n
    for w, c in obj["terms"]:
        i = space.index(w)
        need(i in visible and not q[i] and c != 0, "incompatible, zero or repeated score term")
        q[i] = num(c)
    lowest, highest = space.extrema([Fraction(x) for x in q], visible)
    need(lowest < highest, "uninformative score")
    need(
        num(obj["minimum"]) == rounded(lowest, False) and num(obj["maximum"]) == rounded(highest, True),
        "changed attainable score range",
    )
    need(obj["tv"] == base["proof"]["contract"]["tv"], "changed total variation contract")
    return q, visible


def betting(row):
    """Verify two conservative cutoffs directly, without inverting the process."""
    batch = row["batch"]
    low, high = Fraction(batch["minimum"]), Fraction(batch["maximum"])
    weights = [Fraction(c) for _, c in batch["terms"]]
    hist = {}
    for signs, times in row["patterns"]:
        need(
            type(signs) is str and len(signs) == len(weights) and not set(signs) - set("01"),
            "bad score pattern",
        )
        need(signs not in hist, "repeated pattern")
        hist[signs] = integer(times, 1, row["attempts"])
    need(sum(hist.values()) + row["lost"] == row["attempts"], "lost prefix shots")
    # All inputs are dyadic. Sum signed integer units, then normalize
    # exactly once per distinct value even if many patterns share it.
    unit = max(v.denominator for v in [low, high, *weights])
    base, top = int(low * unit), int(high * unit)
    digits = [int(w * unit) for w in weights]
    values = {}
    for signs, times in hist.items():
        score = sum(-w if bit == "1" else w for bit, w in zip(signs, digits, strict=True))
        need(base <= score <= top, "unattainable score")
        values[score] = values.get(score, 0) + times
    positive = {Fraction(x - base, top - base): n for x, n in values.items()}
    bets = vec(row["bets"], 2)
    for side, p in enumerate(bets):
        if not p:
            continue
        num(p, 1e-100, 1.0)
        data = [(float(1 - x if side else x), count) for x, count in positive.items()]
        if row["lost"]:
            data.append((0.0, row["lost"]))
        portfolio = [(1.0, 0.25), (0.9, 0.25)] + [(1 / 2**j, 1 / 32) for j in range(1, 17)]
        if "stake" in batch:
            need(not side, "unpaid upper tail of one-sided test")
            portfolio = [(batch["stake"], 1.0)]
        logs = []
        for f, mass in portfolio:
            if f == 1.0 and any(not x for x, _ in data):
                continue
            logs.append(math.log(mass) + math.fsum(n * math.log((1 - f) + f * x / p) for x, n in data))
        need(logs, "zero test wealth")
        peak = max(logs)
        wealth = peak + math.log(math.fsum(math.exp(a - peak) for a in logs))
        level = 1 if "stake" in batch else 4
        need(wealth >= math.log(level / batch["alpha"]), "insufficient sequential evidence")
    return bets


def projected_counts(row, space, increments):
    """The score signs must extend to all observable block marginals."""
    indices = [space.index(w) for w, _ in row["batch"]["terms"]]
    hist = [(int(signs[::-1], 2), count) for signs, count in row["patterns"]]
    for s, _block in space.parts:
        group = {(): 0}
        for j, index in enumerate(indices):
            if s.start <= index < s.stop:
                term = space.words[index]
                if term in group:
                    relation = group[term] ^ (1 << j)
                    need(
                        all((relation & bits).bit_count() % 2 == 0 for bits, _ in hist),
                        "impossible local sign pattern",
                    )
                else:
                    for previous, mask in list(group.items()):
                        group[mul(previous, term)[0]] = mask ^ (1 << j)
        for w, mask in group.items():
            if w:
                total = sum(
                    (-count if (mask & bits).bit_count() % 2 else count) for bits, count in hist
                )
                need(
                    increments.get(space.id[w]) == total,
                    "score pattern disagrees with recorded marginals",
                )


def scored(row, base, space):
    batch = row["batch"]
    q, _ = ticket(batch, base, space)
    anytime = "stopping" in batch
    fields(row, "kind batch signed lost" + (" attempts patterns bets" if anytime else ""))
    n = integer(row["attempts"], 1, batch["shots"]) if anytime else batch["shots"]
    lost = integer(row["lost"], 0, n)
    total = Fraction()
    for (_w, c), s in zip(batch["terms"], row["signed"], strict=True):
        integer(s, lost - n, n - lost)
        need((n - lost + s) % 2 == 0, "invalid parity total")
        total += s * Fraction(c)
    a, b = batch["minimum"], batch["maximum"]
    left, right = Fraction(a), Fraction(b)
    need((n - lost) * left <= total <= (n - lost) * right, "impossible score sum")
    level = math.log((4 if anytime else 2) / batch["alpha"]) / n
    positive = float((total - (n - lost) * left) / (n * (right - left)))
    r = float(((n - lost) * right - total) / (n * (right - left)))
    floor = max(0.0, lower_binomial(max(0.0, min(1.0, positive)), level) - batch["tv"])
    cap = max(0.0, lower_binomial(max(0.0, min(1.0, r)), level) - batch["tv"])
    if anytime:
        x, y = betting(row)
        if n < batch["shots"] or "stake" in batch:
            floor = cap = 0.0
        floor = max(floor, x - batch["tv"])
        cap = max(cap, y - batch["tv"])
    scale = math.hypot(*q)
    need(scale > 0, "zero score")
    return [x / scale for x in q], (a + floor * (b - a)) / scale, (b - cap * (b - a)) / scale


def _mask(text, length):
    need(
        type(text) is str and len(text) <= 1 + (length // 4) and re.fullmatch("[0-9a-f]+", text),
        "invalid mask",
    )
    v = int(text, 16)
    need(format(v, "x") == text and v.bit_length() <= length, "noncanonical mask")
    return v


def _column_score(weights, ledger, totals, cutoffs, rate):
    """Audit a fixed-schedule score using scalar log wealth."""
    ids = [j for j in weights if totals[j][0]]
    left, right = vec(cutoffs, 2)
    if not ids:
        need(not left and not right, "unsupported validation score")
        return None
    need(math.hypot(*(weights[j] for j in ids)) >= 1e-250, "rescale retained validation terms")
    scale = math.fsum(abs(weights[j]) for j in ids)
    # Iterate column and row normalizers using only scheduled matches.
    # The signs and erasures do not determine any allocation.
    designs = {}
    samples = []
    for matches, bad, bits, count in ledger:
        active = tuple(j for j in ids if j in matches)
        if active:
            designs[active] = designs.get(active, 0) + count
            samples.append((active, bad, bits, count))
    n = sum(designs.values())
    incidence = {j: [] for j in ids}
    for group in designs:
        for j in group:
            incidence[j].append(group)
    sizes = dict.fromkeys(designs, 1.0)
    for step in range(6):
        col = {
            j: (abs(weights[j]) / scale) / math.fsum(designs[g] * sizes[g] for g in incidence[j])
            for j in ids
        }
        if step < 5:
            unscaled = {g: 1 / max(1e-6, math.fsum(col[j] for j in g)) for g in designs}
            maximum = max(unscaled.values())
            sizes = {g: max(1e-6, x / maximum) for g, x in unscaled.items()}
    for upper, limit in enumerate((left, right)):
        num(limit, 0.0, 2.0)
        if not limit:
            continue
        values = []
        for g, bad, bits, count in samples:
            mass = math.fsum(
                col[j]
                for j in g
                if j not in bad and (((weights[j] < 0) ^ bool((bits >> j) & 1)) == upper)
            )
            values.append((count, 2 * n * mass * sizes[g]))
        margins = []
        for power in range(-7, 8):
            f = 2.0**power
            score = math.fsum(k * math.log1p(f * x) for k, x in values)
            margins.append(score - n * math.log1p(f * limit))
        largest = max(margins)
        need(
            largest + math.log(math.fsum(math.exp(v - largest) for v in margins))
            >= math.log(2 * len(margins) / rate),
            "insufficient held-out evidence",
        )
    return [(j, weights[j]) for j in ids], scale, left, right


@lru_cache(maxsize=3)
def _validation(encoded, source, width, initial, lost, alpha):
    """Reconstruct assignments, test sign feasibility and verify all paid cutoffs."""
    record = json.loads(encoded)
    fields(record, "plan prior rows cutoffs")
    plan = record["plan"]
    fields(plan, "format source wires alpha pilot prefix settings totals contract shots targets token")
    fields(plan["contract"], "calibration_shots bias_bound ordered")
    need(type(plan["contract"]["ordered"]) is bool, "pilot ordering")
    head = integer(plan["pilot"], 0, initial - 1)
    n = integer(plan["shots"], 1, 10**9)
    need(
        plan["format"] == "blackout.lock/1"
        and plan["source"] == source
        and plan["wires"] == width
        and plan["alpha"] == alpha
        and n + head == initial
        and re.fullmatch("[0-9a-f]{64}", plan["prefix"])
        and re.fullmatch("[0-9a-f]{64}", plan["settings"])
        and digest(record["prior"]) == plan["totals"]
        and plan["token"] == digest({k: v for k, v in plan.items() if k != "token"}),
        "changed pilot contract",
    )
    names = {}
    targets = []
    count = integer(len(plan["targets"]), 1, 64)
    for goal in plan["targets"]:
        coeff = {}
        for w, v in goal:
            index = names.setdefault(word(w, width), len(names))
            need(index not in coeff and num(v) != 0, "invalid pilot direction")
            coeff[index] = v
        need(math.hypot(*coeff.values()) >= 1e-250, "rescale the pilot direction")
        targets.append(coeff)
    integer(len(names), 1, 2048)
    need(() not in names, "constant score term")
    sites = [sum(1 << i for i, _ in w) for w in names]
    tallies = [[[0, 0, 0] for _ in names] for _ in range(2)]
    groups = []
    observations = []
    actual = [0, 0]
    erased = 0
    seen = set()
    for i, (basis, missing, signs, times) in itertools.chain(
        ((0, row) for row in record["prior"]), ((1, row) for row in record["rows"])
    ):
        totals = tallies[i]
        need(
            type(basis) is str and len(basis) == width and not set(basis) - set("XYZ"),
            "validation basis",
        )
        damage = _mask(missing, width)
        z = _mask(signs, len(names))
        key = i, basis, damage, z
        need(key not in seen, "duplicate validation bin")
        seen.add(key)
        actual[i] += integer(times, 1, n if i else head)
        if damage:
            erased += times
        matched = set()
        bad = set()
        pivots = {}
        for j, w in enumerate(names):
            bit = (z >> j) & 1
            if not all(basis[k] == "XYZ"[a - 1] for k, a in w):
                need(not bit, "sign without matching basis")
                continue
            matched.add(j)
            totals[j][0] += times
            if sites[j] & damage:
                need(not bit, "sign on lost parity")
                bad.add(j)
                totals[j][1] += times
                continue
            totals[j][2] += times * (1 - 2 * bit)
            row = sites[j]
            while row:
                k = (row & -row).bit_length() - 1
                if k not in pivots:
                    pivots[k] = row, bit
                    break
                prev, s = pivots[k]
                row ^= prev
                bit ^= s
            need(row or not bit, "contradictory held-out parities")
        if i:
            groups.append((matched, bad, z, times))
        observations.append((basis, damage, pivots, times))
    need(actual == [head, n] and lost == erased, "unpaid validation samples")
    prior, totals = tallies
    certified = [
        _column_score(c, groups, totals, b, alpha / (4 * count))
        for c, b in zip(targets, record["cutoffs"], strict=True)
    ]
    combined = [[x + y for x, y in zip(a, b, strict=True)] for a, b in zip(prior, totals, strict=True)]
    return tuple(names), combined, certified, observations


def validation_rows(policy, source, space, alpha, initial):
    if "lock" not in policy:
        return {}, {}, None
    contract = policy["lock"]["plan"]["contract"]
    integer(contract["calibration_shots"], 0, policy["archive_calibration"])
    num(contract["bias_bound"], 0.0, policy["archive_bias"])
    names, totals, signals, patterns = _validation(
        json.dumps(policy["lock"], sort_keys=True, allow_nan=False),
        source,
        space.wires,
        initial,
        policy["archive_lost"],
        alpha,
    )
    expected = {w: tuple(totals[i]) for i, w in enumerate(names) if w in space.id}
    entries = {}
    bias = policy["archive_bias"]
    for i, item in enumerate(signals):
        if item is None:
            continue
        pairs, norm, left, right = item
        if not all(names[j] in space.id for j, _ in pairs):
            continue
        x = [0.0] * space.n
        for j, value in pairs:
            x[space.id[names[j]]] = value
        scale = math.hypot(*x)
        lo = norm * max(-1.0, left - 1 - bias)
        hi = norm * min(1.0, 1 + bias - right)
        need(lo <= hi, "conflicting holdout intervals")
        entries[i] = [v / scale for v in x], lo / scale, hi / scale
    return entries, expected, patterns


def _archive_projection(patterns, histories, known):
    """Every later question must respect the disclosed held-out settings.

    The parity of a new word is determined whenever its support belongs
    to the binary span of intact locked words for that setting. Retain
    freedom over unreported bits, never over a measured or lost exposure.
    """
    for w, history in histories.items():
        if w in known:
            continue
        scheduled = lost = determined = signs = 0
        mask = sum(1 << i for i, _ in w)
        for basis, damage, pivots, times in patterns:
            if not all(basis[i] == "XYZ"[a - 1] for i, a in w):
                continue
            scheduled += times
            if damage & mask:
                lost += times
                continue
            support = mask
            bit = 0
            while support:
                k = (support & -support).bit_length() - 1
                if k not in pivots:
                    break
                part, s = pivots[k]
                support ^= part
                bit ^= s
            if not support:
                determined += times
                signs += times * (1 - 2 * bit)
        row = history[0] if history and not history[0]["round"] else {}
        need(
            scheduled == row.get("matches", 0) and lost == row.get("lost", 0),
            "exposure differs from validation schedule",
        )
        rest = scheduled - lost - determined
        residual = row.get("signed", 0) - signs
        need(abs(residual) <= rest and (rest + residual) % 2 == 0, "signs differ from validation data")


def _strata_contract(job, source, policy, space, alpha, index):
    """Positive per-term factors for a fixed integer block schedule."""
    fields(
        job,
        "format source ledger round query terms bases allocation blocks calibration alpha tv centers stakes stop token",
    )
    need(
        policy.get("anytime") is True and job["format"] == "blackout.strata/1",
        "complete blocks require an interruptible contract",
    )
    need(
        job["source"] == source
        and job["tv"] == policy["tv"]
        and integer(job["round"], 1) == index
        and all(re.fullmatch("[0-9a-f]{64}", job[x]) for x in ("ledger", "query"))
        and digest({k: v for k, v in job.items() if k != "token"}) == job["token"],
        "changed stratification",
    )
    level = alpha / (2 if "lock" in policy else 1) / (2 * index * (index + 1))
    need(level == num(job["alpha"]), "incorrect block payment")
    count = integer(len(job["terms"]), 1, 1024)
    block = sum(integer(v, 1, 10**9) for v in job["allocation"])
    integer(integer(job["blocks"], 1) * block, 1, 10**9)
    integer(job["calibration"], 0, 10**9)
    coeff = {}
    for (w, v), basis, _ in zip(job["terms"], job["bases"], job["allocation"], strict=True):
        p = word(w, space.wires)
        space.visible(basis)
        need(
            p and p not in coeff and num(v) and all(basis[i] + 1 == a for i, a in p),
            "invalid measured term in a block",
        )
        coeff[p] = v
    mass = sum(abs(Fraction(x)) for x in coeff.values())
    need(mass >= Fraction(1e-250) and len(job["centers"]) == 2, "invalid block direction")
    weights = [abs(Fraction(x)) / mass for x in coeff.values()]
    factors = []
    for t, values in zip(job["stakes"], job["centers"], strict=True):
        center = list(map(Fraction, vec(values, count)))
        stake = Fraction(num(t, 1e-14, 1e5))
        mean = sum(w * v for w, v in zip(weights, center, strict=True))
        account = []
        for n, w, v in zip(job["allocation"], weights, center, strict=True):
            need(abs(v) <= 1, "invalid betting center")
            slope = stake * w * block / n
            low = 1 - slope * (1 + v)
            need(low > Fraction(1, 10**7), "unsafe bet")
            account.append((low, 1 + slope * (1 - v)))
        factors.append((stake, mean, account))
    need(len(factors) == 2, "missing tail")
    a, b = vec(job["stop"], 2)
    need(-1 <= a < b <= 1, "invalid stopping boundary")
    return coeff, mass, factors, block


def _strata_cutoffs(job, record, space, coeff, mass, factors, block):
    """Independently audit both lower endpoints in logarithmic form."""
    attempts = integer(record["shots"], block, block * job["blocks"])
    blocks, remainder = divmod(attempts, block)
    size = len(coeff)
    need(
        not remainder
        and record["cap"] == block * job["blocks"]
        and record["queries"] == size * blocks
        and record["calibration"] == size * blocks * job["calibration"],
        "partial or unpaid measured block",
    )
    groups = []
    losses = 0
    for p, basis, n, (lost, signed) in zip(
        coeff, job["bases"], job["allocation"], record["totals"], strict=True
    ):
        n *= blocks
        losses += integer(lost, 0, n)
        integer(signed, lost - n, n - lost)
        need((n - lost + signed) % 2 == 0, "impossible block count")
        groups.append((space.visible(basis), n, lost, p, signed, {}))
    need(losses == record["lost"], "lost block measurements")
    floors = vec(record["floor"], 2)
    with localcontext() as ctx:
        ctx.prec = 50

        def dec(frac):
            return Decimal(frac.numerator) / frac.denominator

        price = (Decimal(2) / Decimal(job["alpha"])).ln()
        for side, (t, center, pairs), cutoff in zip((1, -1), factors, floors, strict=True):
            need(-1 <= cutoff <= 1, "invalid directional endpoint")
            if cutoff == -1:
                continue
            bound = 1 + t * (Fraction(cutoff) + 2 * Fraction(job["tv"]) - center)
            need(bound > 0, "nonpositive test denominator")
            log = -attempts * dec(bound).ln()
            for (low, high), (_, n, lost, p, signed, _) in zip(pairs, groups, strict=True):
                good = (n - lost + side * (signed if coeff[p] > 0 else -signed)) // 2
                log += good * dec(high).ln() + (n - good) * dec(low).ln()
            need(log >= price, "insufficient stratified evidence")
    row = None
    if coeff.keys() <= space.id.keys():
        vector = [float(coeff.get(w, 0)) for w in space.words]
        scale = math.hypot(*vector)
        row = (
            [v / scale for v in vector],
            rounded(mass * Fraction(floors[0]), False) / scale,
            rounded(-mass * Fraction(floors[1]), True) / scale,
        )
    return groups, row


def allocation(doc):
    fields(doc, "format comparison batch gain allowed")
    base = doc["comparison"]
    need(base["status"] == "unresolved", "stratified decision already settled")
    context = Problem(base)
    job = doc["batch"]
    policy = base["proof"]["contract"]
    _, mass, _, block = _strata_contract(
        job,
        base["source"],
        policy,
        context.space,
        base["proof"]["alpha"],
        base["costs"]["acquisitions"] + 1,
    )
    q = base["question"]
    gain = num(doc["gain"], 0.0)
    need(
        gain
        and job["terms"] == q["terms"]
        and job["ledger"] == base["ledger"]
        and job["query"] == digest(q),
        "detached allocation",
    )
    a = Fraction(q["margin"]) - Fraction(q["offset"])
    lo, hi = job["stop"]
    need(
        Fraction(lo) * mass >= a + Fraction(context.eps)
        and Fraction(hi) * mass <= a + Fraction(gain) - Fraction(context.eps),
        "unsafe block threshold",
    )
    if doc["allowed"] is not None:
        for row in doc["allowed"]:
            context.space.visible(row)
        need(all(row in doc["allowed"] for row in job["bases"]), "unexpected block setting")
    ceiling = job["blocks"] * (block + len(job["terms"]) * job["calibration"])
    need(ceiling <= base["costs"]["remaining"], "over-budget allocation")
    return dict(checked="stratified", block=block, blocks=job["blocks"], cost_ceiling=ceiling)


class Mixed:
    """Check an entire randomized acquisition, including all reusable parities."""

    def __init__(self, doc, record, t, space):
        policy = doc["proof"]["contract"]
        anytime = policy.get("anytime")
        fields(
            record, "trial totals floor shots lost calibration" + (" queries cap" if anytime else "")
        )
        trial = record["trial"]
        if trial.get("format") == "blackout.strata/1":
            design = _strata_contract(trial, doc["source"], policy, space, doc["proof"]["alpha"], t)
            self.jobs, self.row = _strata_cutoffs(trial, record, space, *design)
            return
        fields(
            trial,
            "format token source ledger round query terms bases allocation calibration "
            "alpha tv coin sampling critical tie design",
        )
        level = doc["proof"]["alpha"] / (2 if "lock" in policy else 1) / (2 * t * (t + 1))
        need(
            trial["format"] == "blackout.trial/1"
            and trial["token"] == digest({k: v for k, v in trial.items() if k != "token"})
            and trial["source"] == doc["source"]
            and integer(trial["round"], 1) == t
            and trial["alpha"] == level
            and trial["tv"] == policy["tv"]
            and all(re.fullmatch("[0-9a-f]{64}", trial[x]) for x in ("ledger", "query", "design")),
            "changed test or unpaid probability",
        )
        need(
            trial["sampling"] == "independent"
            or (trial["sampling"] == "simulation" and policy["origin"] == "simulation"),
            "chosen hardware seed",
        )
        coin = integer(trial["coin"], 0, _COINS - 1)
        shots = integer(record["shots"], 1, 10**6)
        k = integer(trial["critical"], 0, shots)
        tie = integer(trial["tie"], 0, _COINS - 1)
        need(k or not tie, "unsupported randomized approval")
        integer(len(trial["terms"]), 1, 1024)
        self.jobs = []
        coeff = {}
        total = losses = hits = 0
        for (name, c), basis, n in zip(
            trial["terms"], trial["bases"], trial["allocation"], strict=True
        ):
            p = word(name, space.wires)
            visible = space.visible(basis)
            need(
                p and p not in coeff and num(c) and all(basis[i] + 1 == a for i, a in p),
                "unmeasurable term",
            )
            coeff[p] = c
            total += integer(n, 0, shots)
            if not n:
                continue
            lost, signed = record["totals"][len(self.jobs)]
            u = n - integer(lost, 0, n)
            integer(signed, -u, u)
            need((u + signed) % 2 == 0, "unphysical trial count")
            losses += lost
            hits += (u + (signed if c > 0 else -signed)) // 2
            self.jobs.append((visible, n, lost, p, signed, {}))
        size = len(self.jobs)
        need(
            total == shots
            and losses == record["lost"]
            and size == len(record["totals"])
            and record["calibration"] == size * integer(trial["calibration"], 0, 10**9),
            "trial attempt or calibration cost differs",
        )
        if anytime:
            need(record["queries"] == size and record["cap"] == shots, "trial job count differs")
        floor = Fraction(num(record["floor"], 0, 1))
        if floor:
            need(
                hits and _rule_bound(shots, floor, hits, coin + 1, True) <= Fraction(level),
                "unsupported binomial confidence limit",
            )
        self.row = None
        if coeff.keys() <= space.id.keys():
            x = [float(coeff.get(w, 0)) for w in space.words]
            scale = math.hypot(*x)
            need(scale >= 1e-250, "rescale trial terms")
            mass = sum(abs(Fraction(v)) for v in x)
            lo = max(Fraction(-1), 2 * (floor - Fraction(policy["tv"])) - 1)
            self.row = (
                [v / scale for v in x],
                rounded(lo * mass, False) / scale,
                rounded(mass, True) / scale,
            )

    def increment(self, index, parts):
        matching = [job for job in self.jobs if index in job[0]]
        need(matching, "unmatched trial exposure")
        n = erased = total = 0
        for (_, count, lost, _, _, observed), signed in zip(matching, parts, strict=True):
            n += count
            erased += lost
            observed[index] = integer(signed, lost - count, count - lost)
            total += signed
        return n, erased, total

    def checked(self, space):
        need(self.row is None, "omitted randomized trial score")
        for visible, n, lost, j, signed, observed in self.jobs:
            need(set(observed) == visible, "missing trial marginal")
            joint_counts(space, visible, observed, n - lost)
            _extend_parity(space, observed, n - lost, j, signed)


def _xor_range(counts, n):
    """Range in steps of two of odd rows for binary columns with given totals."""
    low = high = 0
    for negatives in counts:

        def distance(k, a=low, b=high):
            return max(a - k, k - b, (k - a) % 2)

        low, high = distance(negatives), n - distance(n - negatives)
    return low, high


def _extend_parity(space, counts, n, target, signed):
    """Does a separate experimental sign admit a joint integer realization?

    A parity outside the span is free. Otherwise reduce it to one visible
    sign per independent group. Whole rows within each sign class can be
    permuted, preserving the independently checked local tables.
    """
    if target in space.id:
        need(counts.get(space.id[target]) == signed, "trial score differs from ordinary counts")
        return
    masks = {j: sum(1 << i for i, _ in space.words[j]) for j in counts}
    pivots = {}
    inverse = {v: k for k, v in masks.items()}
    for j, vector in masks.items():
        indices = 1 << j
        while vector:
            i = vector.bit_length() - 1
            if i not in pivots:
                pivots[i] = vector, indices
                break
            p, s = pivots[i]
            vector ^= p
            indices ^= s
    vector = sum(1 << i for i, _ in target)
    indices = 0
    while vector:
        i = vector.bit_length() - 1
        if i not in pivots:
            return
        p, s = pivots[i]
        vector ^= p
        indices ^= s
    totals = []
    for block, _ in space.parts:
        mask = 0
        for j in range(block.start, block.stop):
            if (indices >> j) & 1:
                mask ^= masks[j]
        if mask:
            totals.append((n - counts[inverse[mask]]) // 2)
    low, high = _xor_range(totals, n)
    weight = (n - signed) // 2
    need(low <= weight <= high and (weight - low) % 2 == 0, "impossible trial sign across blocks")


def joint_counts(space, visible, inc, observed):
    """Integer Walsh inversion on the complete retained visible subgroup."""
    for vals in space.tables([inc.get(i, 0) for i in range(space.n)], visible):
        need(
            all((v + observed) >= 0 and (v + observed) % len(vals) == 0 for v in vals),
            "inconsistent joint counts",
        )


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
        blocks = proof.get("blocks")
        spins = proof.get("spins", [])
        need(type(spins) is list and (not spins or blocks is not None), "invalid spin structure")
        fields(
            proof,
            "wires alpha contract words constraints center witness"
            + (" blocks" if blocks is not None else "")
            + (" spins" if spins else ""),
        )
        alpha = num(proof["alpha"], 1.0e-12, 0.5)
        n = integer(proof["wires"], 1, 65536)
        space = self.space = Algebra(proof["words"], n, blocks, spins)
        requested = [word(w, n) for w in [*(w for w, x in q["terms"]), *q["anchors"]]]
        space.verify_closure(requested, doc["rank"])
        self.h = [0.0] * space.n
        for w, x in q["terms"]:
            index = space.index(w)
            need(not self.h[index] and x != 0, "uncombined terms")
            self.h[index] = num(x)
        self.eps = num(q["approximation"], 0.0)
        cost = doc["costs"]
        anytime = proof["contract"].get("anytime", False)
        need(type(anytime) is bool, "invalid acquisition protocol")
        fields(
            cost,
            "archive measurements calibration total additional remaining acquisitions rows_with_loss"
            + (" queries" if anytime else ""),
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
        self.hard_floor = False
        self.prefixes = {name: [] for name in space.words}
        self.scores = {}
        usage = {}
        recorded = {}
        scores = {}
        increments = {}
        policy = proof["contract"]
        fields(
            policy,
            "archive_bias tv origin archive_calibration archive_lost batches"
            + (" anytime" if anytime else "")
            + (" lock" if "lock" in policy else ""),
        )
        need(policy["origin"] in ("simulation", "archive", "external-unverified"), "source label")
        num(policy["archive_bias"], 0.0, 2.0)
        num(policy["tv"], 0.0, 1.0)
        initial = cost["archive"] - integer(policy["archive_calibration"], 0, cost["archive"])
        integer(policy["archive_lost"], 0, initial)
        need(len(policy["batches"]) == cost["acquisitions"], "missing batches")
        locked, expected_counts, projected = validation_rows(
            policy, doc["source"], space, alpha, initial
        )
        calibrated = policy["archive_calibration"]
        measured = initial
        lost_total = policy["archive_lost"]
        queries = 0
        mixed = {}
        for t, batch in enumerate(policy["batches"], 1):
            if "hybrid" in batch:
                mixed[t] = _HybridRecord(doc, batch, t, space)
            elif "joint" in batch:
                mixed[t] = _JointRecord(doc, batch, t, space)
            elif "trial" in batch:
                mixed[t] = Mixed(doc, batch, t, space)
            else:
                fields(
                    batch,
                    "basis token shots calibration lost parity" + (" queries cap" if anytime else ""),
                )
                space.visible(batch["basis"])
            measured += integer(batch["shots"], 1, 10**9)
            lost_total += integer(batch["lost"], 0, batch["shots"])
            calibrated += integer(batch["calibration"])
            if anytime:
                queries += integer(batch["queries"], 1, batch["shots"])
                integer(batch["cap"], batch["shots"], 10**9)
                if batch.get("parity") is not None:
                    need(
                        batch["queries"] == 1 and batch["cap"] == batch["shots"],
                        "invalid aggregate return",
                    )
        if anytime:
            need(queries == cost["queries"], "query count differs")
        need(
            (measured, calibrated, lost_total)
            == (cost["measurements"], cost["calibration"], cost["rows_with_loss"]),
            "attempts differ from accounting",
        )
        for row in proof["constraints"]:
            if row["kind"] == "parity":
                w = row["word"]
                t = integer(row["round"], 0, cost["acquisitions"])
                entry = parity(
                    {k: v for k, v in row.items() if k != "parts"} if t in mixed else row, space, alpha
                )
                need(
                    row["matches"] <= cost["measurements"] and row["lost"] <= cost["rows_with_loss"],
                    "missing payment",
                )
                self.prefixes[word(w, n)].append(row)
                if t == 0:
                    sites = space.words[space.index(w)]
                    if len(sites) == space.wires:
                        need(
                            row["matches"] - row["lost"] <= initial - policy["archive_lost"],
                            "too few intact archive rows",
                        )
                    for site, axis in sites:
                        modes = usage.setdefault(site, [0, 0, 0])
                        modes[axis - 1] = max(modes[axis - 1], row["matches"])
                        need(sum(modes) <= initial, "archive basis counts exceed available attempts")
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
                    inc = row["signed"] - prior.get("signed", 0)
                    if t in mixed:
                        added, lost, signed = mixed[t].increment(space.index(w), row["parts"])
                        need(inc == signed, "trial increment differs from job totals")
                    else:
                        added, lost = batch["shots"], batch["lost"]
                        increments.setdefault(t, {})[space.index(w)] = inc
                    need(
                        row["matches"] - prior.get("matches", 0) == added
                        and row["lost"] - prior.get("lost", 0) == lost,
                        "pooled exposure",
                    )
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
            elif row["kind"] == "trial":
                fields(row, "kind round")
                t = integer(row["round"], 1, cost["acquisitions"])
                need(t in mixed and mixed[t].row is not None, "unpaid or duplicate randomized trial")
                entry = mixed[t].row
                mixed[t].row = None
            elif row["kind"] == "locked":
                fields(row, "kind index")
                idx = integer(row["index"], 0, 63)
                need(idx in locked, "unsupported or repeated pilot score")
                entry = locked.pop(idx)
            else:
                need(row["kind"] == "score", "unknown evidence")
                entry = scored(row, doc, space)
                batch = row["batch"]
                need(
                    batch["round"] not in scores and batch["round"] <= cost["acquisitions"],
                    "duplicate score",
                )
                scores[batch["round"]] = row
                self.scores[batch["round"]] = row
            self.rows.append(entry)
        need(not locked, "omitted pilot direction")
        for name, counts in expected_counts.items():
            history = self.prefixes[name]
            actual = (0, 0, 0)
            if history and history[0]["round"] == 0:
                actual = tuple(history[0][k] for k in ("matches", "lost", "signed"))
            need(actual == counts, "holdout differs from archive")
        if projected is not None:
            _archive_projection(projected, self.prefixes, expected_counts)
        for t, batch in enumerate(policy["batches"], 1):
            if t in mixed:
                need(t not in scores, "trial budget spent twice")
                mixed[t].checked(space)
                continue
            visible = space.visible(batch["basis"])
            only = batch["parity"]
            if only is not None:
                p = word(only, space.wires)
                need(all(batch["basis"][j] + 1 == x for j, x in p), "wrong parity setting")
                visible = frozenset({space.id[p]} if p in space.id else ())
                if visible:
                    need(
                        t in scores
                        and scores[t]["batch"]["terms"][0][0] == only
                        and len(scores[t]["batch"]["terms"]) == 1,
                        "missing parity score",
                    )
            inc = increments.get(t, {})
            need(set(inc) == visible, "missing or unexpected parity increment")
            joint_counts(space, visible, inc, batch["shots"] - batch["lost"])
            if t in scores:
                score = scores[t]
                request = score["batch"]
                need(
                    score["lost"] == batch["lost"]
                    and request["token"] == batch["token"]
                    and request["basis"] == batch["basis"]
                    and score.get("attempts", request["shots"]) == batch["shots"]
                    and request["calibration_shots"] == batch["calibration"]
                    and request["shots"] == batch.get("cap", batch["shots"]),
                    "detached score batch",
                )
                if anytime:
                    projected_counts(score, space, inc)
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
            need(num(doc["inner_width"]) == proof["witness"]["inner"], "inner bound changed")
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
        for s, block in self.space.parts:
            block.positive(1.0, z[s], strict=self.hard_floor)
        for x, a, b in self.rows:
            if self.hard_floor:
                need(a <= exact_dot(x, z) <= b, "infeasible price witness")
            else:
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
            difference = exact_difference(a, b) if self.hard_floor else delta
            for values in self.space.tables(difference, visible):
                limit = Fraction(price) if self.hard_floor else price + TOL
                need(sum(map(abs, values)) <= limit * 2 * len(values), "states are distinguishable")
        inner = dot(delta, self.h)
        near_scale(obj["inner"], inner, math.hypot(*self.h))
        return inner

    def witness(self, obj, visible=None, price=None):
        wide = self.space.factored
        fields(
            obj, "coefficients score bounds price states inner iterations" + (" shares" if wide else "")
        )
        if wide:
            need(type(obj["shares"]) is list and len(obj["shares"]) == 2, "endpoint partition")
        integer(obj["iterations"], 0, 100000)
        lo, hi = vec(obj["bounds"], 2)
        q = vec(obj["score"], self.space.n)
        if visible is None:
            need(not any(q) and obj["price"] == 0, "unpaid evidence")
        else:
            need(all(not x or i in visible for i, x in enumerate(q)), "unmeasurable score")
            lowest, highest = self.space.extrema(q, visible)
            near_scale(obj["price"], price * (highest - lowest), math.hypot(*q))
        for v, direction, end in zip(obj["coefficients"], (1, -1), (hi, -lo), strict=True):
            w = vec(v, len(self.rows))
            coeff = [direction * (x - y) for x, y in zip(q, self.h, strict=True)]
            for t, (x, a, b) in zip(w, self.rows, strict=True):
                end -= max(t * a, t * b)
                coeff = [r + t * y for r, y in zip(coeff, x, strict=True)]
            # No tolerance may add feasibility to a decision bound. Pay
            # even the checker arithmetic from the solver's outward pad.
            guard = 2.0e-12 * (math.hypot(*self.h) + sum(map(abs, w)) + sum(map(abs, coeff)))
            if wide:
                shifts = vec(obj["shares"][0 if direction == 1 else 1], len(self.space.parts))
                need(math.fsum(shifts) <= end - guard, "unpaid spectral shifts")
                for (s, block), shift in zip(self.space.parts, shifts, strict=True):
                    block.positive(shift, coeff[s], strict=True)
            else:
                self.space.positive(end - guard, coeff, strict=True)
        inside = self.inner(obj, visible, price)
        if inside is not None:
            need(inside <= hi - lo + obj["price"] + TOL, "negative duality gap")


def menu_floor(context, allowed, alternatives, k, basis=None, option=None):
    """Cover the device menu, including dominated settings, independently."""
    space = context.space
    if allowed is None and space.factored:
        return product_floor(context, alternatives, k, basis, option)
    menu = space.maximal(allowed)
    n = integer(len(alternatives), 1, 512)
    need(n == len(menu), "incomplete setting list")
    if basis is not None:
        need(alternatives[integer(option, 0, n - 1)]["basis"] == basis, "different setting")
    all_inner = []
    for item in alternatives:
        fields(item, "basis inner states")
        if allowed is not None:
            need(item["basis"] in allowed, "excluded setting")
        observed = space.visible(item["basis"])
        need(observed in menu, "repeated or dominated setting")
        menu.remove(observed)
        all_inner.append(context.inner(item, observed, k))
    return n, None if None in all_inner else min(all_inner)


def product_floor(context, alternatives, k, basis, option):
    """Every combination must satisfy even the coupled archive rows."""
    parts = context.space.parts
    need(len(alternatives) == len(parts), "missing block")
    if basis is not None:
        need(type(option) is list and len(option) == len(parts), "menu selection")
    ceilings = [[[], []] for _ in context.rows]
    floors = [[[], []] for _ in context.rows]
    limits = []
    n = 1
    for j, ((s, block), items) in enumerate(zip(parts, alternatives, strict=True)):
        menu = block.maximal(None)
        need(len(items) == len(menu) > 0, "local setting count")
        n *= len(items)
        if basis is not None:
            selected = integer(option[j], 0, len(items) - 1)
        states = []
        values = []
        for i, item in enumerate(items):
            fields(item, "visible inner states")
            visible = frozenset(integer(v, 0, block.n - 1) for v in item["visible"])
            need(
                visible in menu and len(visible) == len(item["visible"]), "missing or repeated setting"
            )
            menu.remove(visible)
            if basis is not None and selected == i:
                need(visible == block.visible(basis), "wrong local basis")
            a, b = (vec(v, block.n) for v in item["states"])
            block.positive(1.0, a, strict=context.hard_floor)
            block.positive(1.0, b, strict=context.hard_floor)
            states.append((a, b))
            d = [u - v for u, v in zip(a, b, strict=True)]
            raw = block.values(exact_difference(a, b) if context.hard_floor else d, visible)
            limit = Fraction(k) if context.hard_floor else k + TOL
            need(sum(map(abs, raw)) <= limit * 2 * len(raw), "local states are distinguishable")
            gain = dot(d, context.h[s])
            near_scale(item["inner"], gain, math.hypot(*context.h[s]))
            values.append(gain)
        limits.append(min(values))
        for r, (x, _, _) in enumerate(context.rows):
            coeff = x[s]
            if any(coeff):
                for sign in range(2):
                    multiply = exact_dot if context.hard_floor else dot
                    candidates = [multiply(coeff, z[sign]) for z in states]
                    ceilings[r][sign].append(max(candidates))
                    floors[r][sign].append(min(candidates))
    for r, (_, a, b) in enumerate(context.rows):
        for sign in range(2):
            if context.hard_floor:
                valid = sum(floors[r][sign]) >= a and sum(ceilings[r][sign]) <= b
            else:
                valid = (
                    math.fsum(floors[r][sign]) >= a - TOL and math.fsum(ceilings[r][sign]) <= b + TOL
                )
            need(valid, "assembled state violates archive")
    return n, math.fsum(limits)


def forecast(doc):
    fields(doc, "format batch current_width guaranteed_width lower_limit options proof")
    p = doc["proof"]
    fields(p, "comparison allowed option price numeric_guard witness alternatives")
    base = p["comparison"]
    context = Problem(base)
    space = context.space
    need(base["status"] == "unresolved", "unnecessary forecast")
    b = doc["batch"]
    need("stake" not in b, "one-sided test cannot promise terminal precision")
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
    terminal = b["alpha"] / 2 if "stopping" in b else b["alpha"]
    k = min(1.0, math.sqrt(2 * math.log(2 / terminal) / b["shots"]) + 2 * b["tv"])
    same(p["price"], k)
    context.witness(p["witness"], visible, k)
    same(doc["current_width"], base["upper"] - base["lower"])
    lo, hi = p["witness"]["bounds"]
    guard = 2.0e-9 * (
        math.hypot(*context.h) + sum(map(abs, q)) + sum(abs(x) for w in b["directions"] for x in w)
    ) + 4 * math.ulp(base["question"]["offset"])
    near_scale(p["numeric_guard"], guard, guard)
    if "stopping" in b:
        before, after = b["stopping"]
        origin = base["question"]["offset"]
        threshold = base["question"]["margin"]
        near_scale(before, lo + origin - context.eps - threshold - guard, guard)
        near_scale(after, hi + origin + context.eps - threshold + guard, guard)
    near_scale(
        doc["guaranteed_width"],
        hi - lo + p["witness"]["price"] + 2 * context.eps + guard,
        math.hypot(*context.h),
    )
    need(doc["guaranteed_width"] < doc["current_width"], "no predicted contraction")
    n, floor = menu_floor(context, p["allowed"], p["alternatives"], k, b["basis"], p["option"])
    need(type(doc["options"]) is int and doc["options"] == n, "setting count")
    if floor is None:
        need(doc["lower_limit"] is None, "unproved floor")
    else:
        near_scale(doc["lower_limit"], floor + 2 * context.eps, math.hypot(*context.h))
        need(doc["lower_limit"] <= doc["guaranteed_width"] + TOL, "impossible lower bound")
    return dict(
        checked="forecast",
        options=n,
        lower_limit=doc["lower_limit"],
        worst_width=doc["guaranteed_width"],
    )


def exact_dot(x, y):
    return sum(Fraction(a) * Fraction(b) for a, b in zip(x, y, strict=True) if a and b)


def exact_difference(a, b):
    return [Fraction(x) - Fraction(y) for x, y in zip(a, b, strict=True)]


class UnverifiedExclusion(ValueError):
    """The forecast can stand even if its strict cost lower bound cannot."""


def _exclusion(context, prior, risk):
    # Never amplify a feasibility tolerance into a sample lower bound.
    # Use dyadic arithmetic on the stored states for linear rows and TV.
    context.hard_floor = True
    try:
        if prior == {"no_information": True}:
            return context.inner(context.doc["proof"]["witness"])
        return menu_floor(context, prior["allowed"], prior["alternatives"], risk)[1]
    except ValueError as exc:
        raise UnverifiedExclusion(str(exc)) from exc
    finally:
        context.hard_floor = False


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
        if "lock" in base["proof"]["contract"]:
            alpha /= 2
        delta = alpha / (2 * j * (j + 1))
        terminal = delta / 2 if base["proof"]["contract"].get("anytime") else delta
        risk = min(1.0, 2 * tv + math.sqrt(2 * math.log(2 / terminal) / excluded)) if excluded else 1.0
        if prior == {"no_information": True}:
            need(risk == 1.0, "a batch can be informative")
        else:
            fields(prior, "allowed alternatives alpha tv")
            need(prior["alpha"] == delta and prior["tv"] == tv, "wrong price")
            if chosen is not None:
                need(prior["allowed"] == chosen["proof"]["allowed"], "changed menu")
        floor = _exclusion(context, prior, risk)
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


def alignment(doc):
    """Check the independent-sign theorem's hypotheses and the attaining mask."""
    fields(doc, "format comparison empirical mask worst_gain optimum circuit")
    base = doc["comparison"]
    problem = Problem(base)
    q = base["question"]
    n = problem.space.wires
    need(
        not q["offset"]
        and not q["anchors"]
        and not q["approximation"]
        and base["rank"] == len(q["terms"]) > 0,
        "not independent parity coordinates",
    )
    need(base["status"] not in ("unchecked", "conflict"), "unchecked source")
    mask = doc["mask"]
    need(type(mask) is str and len(mask) == n and not set(mask) - set("01"), "bit mask")
    need(type(doc["empirical"]) is bool, "invalid training objective")
    bounds = {word(w, n): (-1.0, 1.0, 0) for w, _ in q["terms"]}
    for row, (_, a, b) in zip(base["proof"]["constraints"], problem.rows, strict=True):
        if row["kind"] == "parity":
            p = word(row["word"], n)
            if p in bounds:
                lo, hi, _ = bounds[p]
                bounds[p] = max(lo, a), min(hi, b), row["signed"]
    axes = {}
    worst = optimal = Fraction()
    for name, c in q["terms"]:
        p = word(name, n)
        odd = False
        for i, axis in p:
            need(axes.setdefault(i, axis) == axis, "incompatible readouts")
            odd ^= mask[n - 1 - i] == "1"
        a, b, s = bounds[p]
        need(a <= b, "contradictory parity intervals")
        low = 2 * min(Fraction(c) * Fraction(a), Fraction(c) * Fraction(b))
        need(odd == (c * s > 0 if doc["empirical"] else low > 0), "mask fails sign rule")
        worst += low if odd else 0
        optimal += max(low, 0)
    ops = []
    for i, bit in enumerate(reversed(mask)):
        if bit == "1":
            need(i in axes, "extraneous bit flip")
            ops.append(["z" if axes[i] == 1 else "x", i])
    need(
        digest(doc["circuit"]) == digest(dict(format="blackout.circuit/2", wires=n, ops=ops)),
        "wrong pulse",
    )
    need(
        num(doc["worst_gain"]) == rounded(worst, False)
        and num(doc["optimum"]) == rounded(optimal, True),
        "wrong interval guarantee",
    )
    return dict(
        checked="alignment",
        model="independent parity intervals",
        worst_gain=doc["worst_gain"],
        local_rotation_ceiling=doc["optimum"],
    )


def _rotation_bound(corners):
    # Independent angular construction. The envelope can change slope
    # at a pairwise crossing or attain a smooth stationary maximum.
    phases = [0.0, math.pi / 2, math.pi, -math.pi / 2]
    phases.extend(math.atan2(x, z) for x, z, c in corners)
    for a, b in itertools.combinations(corners, 2):
        x, z, d = (i - j for i, j in zip(a, b, strict=True))
        norm = math.hypot(x, z)
        if norm and abs(d) <= norm + 1e-13:
            center = math.atan2(x, z)
            step = math.acos(max(-1.0, min(1.0, d / norm)))
            phases.extend((center - step, center + step))
    return max(min(math.sin(t) * x + math.cos(t) * z - c for x, z, c in corners) for t in phases)


def _menu_max(box, d, a, b, weight):
    # Cut the rectangle into five polygons, one for each active absolute
    # value or the constant. Maximize the linear expression on each one.
    (lx, ux), (lz, uz) = box
    rect = [(-1.0, 0.0, -lx), (1.0, 0.0, ux), (0.0, -1.0, -lz), (0.0, 1.0, uz)]
    pieces = [(-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, d)]
    maximum = -math.inf
    for u, v, k in pieces:
        constraints = rect + [(p - u, q - v, k - h) for p, q, h in pieces]
        for (r, s, t), (i, j, rhs) in itertools.combinations(constraints, 2):
            det = r * j - s * i
            if det:
                x, z = (t * j - s * rhs) / det, (rhs * r - t * i) / det
                if all(m * x + n * z <= h + 1e-13 for m, n, h in constraints):
                    maximum = max(maximum, a * x + b * z - weight * (u * x + v * z + k))
    need(math.isfinite(maximum), "empty receiver domain")
    return maximum


def receiver(doc):
    fields(
        doc,
        "format reference sensors weights angles through training_floor best_floor comparison circuit",
    )
    base = doc["comparison"]
    problem = Problem(base)
    n = problem.space.wires
    t = integer(doc["through"], 0, base["costs"]["acquisitions"])
    ref = integer(doc["reference"], 0, n - 1)
    sensors = [integer(i, 0, n - 1) for i in doc["sensors"]]
    m = len(sensors)
    need(len(set(sensors)) == m > 0 and ref not in sensors, "invalid sensors")
    angles = vec(doc["angles"], m)
    weights = vec(doc["weights"], m)
    need(min(weights) > 0 and abs(math.fsum(weights) - 1.0) < 1e-13, "weights are not probabilities")
    need(max(map(abs, angles)) <= 1e5, "angle outside circuit domain")
    ops = [["rot", f"Y{i}", -theta] for i, theta in enumerate(angles)]
    need(
        digest(doc["circuit"]) == digest(dict(format="blackout.circuit/2", wires=m, ops=ops)),
        "wrong receiver",
    )
    q = base["question"]
    num(q["margin"], 0.0, 1.0)
    label = ((ref, 3),)
    columns = [[tuple(sorted((label[0], (j, k)))) for k in (1, 3)] for j in sensors]
    expected = [label, *itertools.chain.from_iterable(columns)]
    need([word(w, n) for w in q["anchors"]] == expected, "missing receiver coordinates")
    slopes = {word(w, n): x for w, x in q["terms"]}
    need(set(slopes).issubset(set(expected[1:])), "unknown prediction coordinate")
    boxes = dict.fromkeys(expected, (-1.0, 1.0))
    for item, (_, lo, hi) in zip(base["proof"]["constraints"], problem.rows, strict=True):
        if item["kind"] == "parity" and item["round"] <= t:
            k = word(item["word"], n)
            if k in boxes:
                a, b = boxes[k]
                boxes[k] = max(lo, a), min(hi, b)
    need(all(a <= b + 1e-13 for a, b in boxes.values()), "inconsistent receiver archive")
    lo, hi = boxes[label]
    bias = max(abs(lo), abs(hi))
    lower, upper, training, best = [], [], [], []
    for (xword, zword), w, theta in zip(columns, weights, angles, strict=True):
        box = (boxes[xword], boxes[zword])
        corners = [(x, z, max(abs(x), abs(z), bias)) for x, z in itertools.product(*box)]
        scale = 0.5 * w
        a, b = scale * math.sin(theta), scale * math.cos(theta)
        training.append(min(a * x + b * z - scale * c for x, z, c in corners))
        best.append(scale * _rotation_bound(corners))
        need(xword not in slopes or zword not in slopes, "two axes on one sensor")
        a -= slopes.get(xword, 0.0)
        b -= slopes.get(zword, 0.0)
        lower.append(min(a * x + b * z - scale * c for x, z, c in corners))
        upper.append(_menu_max(box, max(lo, -hi, 0.0), a, b, scale))
    near_scale(doc["training_floor"], math.fsum(training), 1.0)
    near_scale(doc["best_floor"], math.fsum(best), 1.0)
    need(
        q["offset"] - problem.eps <= math.fsum(lower) - 1e-12
        and q["offset"] + problem.eps >= math.fsum(upper) + 1e-12,
        "surrogate fails to cover the receiver menu",
    )
    return dict(
        checked="receiver",
        alternatives=6**m,
        decision=base["status"],
        interval=[base["lower"], base["upper"]],
    )


def _codes(intervals):
    # List encoders sending one bit exactly and either a constant or
    # the shifted message for the other. This includes an optimal
    # nearest-codeword strategy for each two-word codebook.
    result = {}
    for sent, parity, guess in itertools.product((0, 1), (False, True), (0, 1, None)):
        box = intervals[2 if parity else 1 - sent]
        odds = [0.5] if guess is None else [(1 + (-1) ** guess * x) / 2 for x in box]
        result[(sent, parity, guess)] = tuple(
            (1.0, p) if sent == 0 else (p, 1.0) for p in (min(odds), max(odds))
        )
    return result


def _crossings(qubit, leaders):
    # Intersect the half-lines on which the quantum guarantee beats
    # each of the listed classical strategies.
    left, right = 0.0, 1.0
    for first, second in leaders:
        a = qubit[1] - second
        b = qubit[0] - first
        if max(a, b) <= 0:
            return None
        if a <= 0:
            left = max(left, -a / (b - a))
        if b <= 0:
            right = min(right, a / (a - b))
    return [left, right] if left < right else None


def access(doc):
    fields(
        doc,
        "format labels sensors weights angles azimuths comparisons references decision certified possible circuits",
    )
    ref = doc["references"]
    context = Problem(ref)
    n = context.space.wires
    a, b = (integer(i, 0, n - 1) for i in doc["labels"])
    ids = [integer(i, 0, n - 1) for i in doc["sensors"]]
    m = len(ids)
    need(m > 0 and len({a, b, *ids}) == m + 2, "labels cannot be sensors")
    weights = vec(doc["weights"], m)
    need(min(weights) > 0 and abs(math.fsum(weights) - 1.0) <= 1e-13, "weights are not probabilities")
    roots = [((a, 3),), ((b, 3),), tuple(sorted(((a, 3), (b, 3))))]
    need(set(context.space.words) == set(roots), "incorrect input statistics")
    boxes = dict.fromkeys(roots, (-1.0, 1.0))
    for row, (_, lo, hi) in zip(ref["proof"]["constraints"], context.rows, strict=True):
        if row["kind"] == "parity":
            k = word(row["word"], n)
            lower, upper = boxes[k]
            boxes[k] = max(lower, lo), min(upper, hi)
    need(all(lo <= hi + 1e-12 for lo, hi in boxes.values()), "inconsistent label data")
    low, high, direct = [], [], []
    inputs = [context]
    measured = []
    settings = []
    need(ref["status"] not in ("unchecked", "conflict"), "unverified labels")
    for label, row, angles, phases, circuit in zip(
        (a, b), doc["comparisons"], doc["angles"], doc["azimuths"], doc["circuits"], strict=True
    ):
        sub = Problem(row)
        inputs.append(sub)
        need(
            all(row[k] == ref[k] for k in ("ledger", "source", "costs"))
            and all(row["proof"][k] == ref["proof"][k] for k in ("wires", "alpha", "contract")),
            "mixed acquisition histories",
        )
        need(row["status"] not in ("unchecked", "conflict"), "unverified task")
        theta = vec(angles, m)
        need(max(map(abs, theta)) <= 1e5, "invalid controls")
        phi = vec(phases, m)
        need(max(map(abs, phi)) <= 1e5, "invalid azimuths")
        ideal = {}
        ops = []
        coords = {}
        directions = []
        for idx, (i, t, p, w) in enumerate(zip(ids, theta, phi, weights, strict=True)):
            components = (math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t))
            directions.append(components)
            for k, direction in enumerate(components, 1):
                name = tuple(sorted(((label, 3), (i, k))))
                ideal[name] = 0.5 * w * direction
                coords[name] = (-1.0, 1.0)
            if p:
                ops.append(["rot", f"Z{idx}", -p])
            ops.append(["rot", f"Y{idx}", -t])
        for item, (_, lo, hi) in zip(row["proof"]["constraints"], sub.rows, strict=True):
            if item["kind"] == "parity":
                k = word(item["word"], n)
                if k in coords:
                    left, right = coords[k]
                    coords[k] = max(left, lo), min(right, hi)
        measured.append(coords)
        settings.append(directions)
        constant = max(map(abs, boxes[((label, 3),)]))
        limits = []
        for i, w in zip(ids, weights, strict=True):
            components = [max(map(abs, coords[tuple(sorted(((label, 3), (i, k))))])) for k in (1, 2, 3)]
            limits.append(w * min(1.0, max(constant, math.hypot(*components))))
        direct.append(min(1.0, 0.5 + 0.5 * math.fsum(limits) + 1e-12))
        need(
            digest(circuit) == digest(dict(format="blackout.circuit/2", wires=m, ops=ops)),
            "wrong local circuit",
        )
        q = row["question"]
        need([word(name, n) for name in q["anchors"]] == list(ideal), "unexpected decoder support")
        error = abs(q["offset"] - 0.5) + math.fsum(
            abs(v - ideal.get(k, 0.0)) for k, v in zip(sub.space.words, sub.h, strict=True)
        )
        need(error + 1e-12 <= sub.eps, "wrong decoder objective")
        need(row["lower"] <= 1 and row["upper"] >= 0, "impossible success rate")
        low.append(max(0.0, row["lower"]))
        high.append(min(1.0, row["upper"]))
    for one, other in itertools.combinations(inputs, 2):
        for k in one.prefixes.keys() & other.prefixes.keys():
            need(one.prefixes[k] == other.prefixes[k], "inconsistent shared parity histories")
    for origin in inputs:
        for step, score_row in origin.scores.items():
            terms = [word(w, n) for w, _ in score_row["batch"]["terms"]]
            for part in inputs:
                if all(k in part.space.id for k in terms):
                    need(part.scores.get(step) == score_row, "inconsistent shared score histories")
    # A common parity bias must fit all sum and difference vectors.
    lo, hi = boxes[roots[2]]
    for i in ids:
        distances = []
        for sign in (1, -1):
            dist = 0.0
            for k in (1, 2, 3):
                axis = (i, k)
                rng = [
                    x + sign * y
                    for x in measured[0][tuple(sorted(((a, 3), axis)))]
                    for y in measured[1][tuple(sorted(((b, 3), axis)))]
                ]
                dist += max(min(rng), -max(rng), 0.0) ** 2
            distances.append(math.sqrt(dist))
        lo = max(lo, distances[0] - 1.0)
        hi = min(hi, 1.0 - distances[1])
    need(lo <= hi + 1e-12, "inconsistent two-label source")
    d = doc["decision"]
    fields(d, "first status trained classical best_qubit_upper code")
    p = num(d["first"], 0.0, 1.0)

    def score(pair):
        return p * pair[0] + (1 - p) * pair[1]

    extrema = []
    for c in boxes[roots[2]]:
        optimum = 0.5
        for w, u, v in zip(weights, *settings, strict=True):
            for parity in (1, -1):
                cov = math.hypot(*(p * x + parity * (1 - p) * y for x, y in zip(u, v, strict=True)))
                optimum += 0.25 * (1 + parity * c) * w * cov
        extrema.append(optimum)
    need(score(low) <= max(extrema) + 1e-10, "directions cannot attain both successes")
    options = _codes(list(boxes.values()))
    worst, best = zip(*options.values(), strict=True)
    cl = max(map(score, worst))
    cu = max(map(score, best))
    for x, y in zip(vec(d["classical"], 2), (cl, cu), strict=True):
        near_scale(x, y, 1.0)
    rule = d["code"]
    fields(rule, "send parity guess")
    need(type(rule["parity"]) is bool, "invalid parity selector")
    if rule["guess"] is not None:
        integer(rule["guess"], 0, 1)
    key = integer(rule["send"], 0, 1), rule["parity"], rule["guess"]
    near_scale(score(options[key][0]), cl, 1.0)
    radius2 = 1 + max(abs(x) for box in boxes.values() for x in box) ** 2
    guaranteed = [max(0.0, 2 * x - 1) for x in low]
    need(sum(x * x for x in guaranteed) <= radius2 + 1e-10, "incompatible capabilities")
    caps = [
        0.5 * (1 + min(1.0, math.sqrt(max(0.0, radius2 + 1e-12 - x * x)))) for x in guaranteed[::-1]
    ]
    caps = [min(x, y) for x, y in zip(caps, direct, strict=True)]
    need(score(low) <= score(caps) + 1e-12, "inconsistent accuracy and capability")
    near_scale(d["best_qubit_upper"], score(caps), 1.0)
    x, y = vec(d["trained"], 2)
    near_scale(x, score(low), 1.0)
    near_scale(y, min(score(high), score(caps)), 1.0)
    for name, expected in [("certified", _crossings(low, best)), ("possible", _crossings(caps, worst))]:
        if expected is None:
            need(doc[name] is None, "unsupported task window")
        else:
            for x, y in zip(vec(doc[name], 2), expected, strict=True):
                near_scale(x, y, 1.0)
    status = "unresolved"
    if score(low) > cu + 1e-12:
        status = "qubit"
    elif score(caps) < cl - 1e-12 or p in (0, 1):
        status = "classical"
    need(d["status"] == status, "unproved resource choice")
    return dict(
        checked="random access",
        decision=status,
        first=p,
        certified=doc["certified"],
        possible=doc["possible"],
    )


# A second binomial recurrence. Work OUT from the mode, rounding every
# ratio UP. If a term reaches one unit, charge at most n further units
# for that tail. Accumulated absolute error is bounded by (n + 2)^2.
_COINS = 1 << 64


@lru_cache(maxsize=128)
def _tail_box(n, prob, k):
    """Enclose the strict survivor probability and the atom at k."""
    need(0 <= prob <= 1, "invalid Bernoulli model")
    if prob in (0, 1) or not n:
        index = n * int(prob)
        t, m = Fraction(index > k), Fraction(index == k)
        return (t, t), (m, m)
    a, b = prob.numerator, prob.denominator - prob.numerator
    peak = ((n + 1) * a) // (a + b)
    unit = 1 << 256
    above = below = mass = 0
    for step in (-1, 1):
        weight = unit
        j = peak
        while 0 <= j + step <= n and weight > 1:
            if step == -1:
                numerator, denominator = j * b, (n + 1 - j) * a
            else:
                numerator, denominator = (n - j) * a, (j + 1) * b
            weight = (weight * numerator + denominator - 1) // denominator
            j += step
            if j < k:
                below += weight
            elif j > k:
                above += weight
            else:
                mass = weight
    above += unit * (peak > k)
    mass += unit * (peak == k)
    total = above + below + mass + unit * (peak < k)
    error = (n + 2) ** 2

    def box(value):
        return max(Fraction(0), Fraction(value - error, total + error)), min(
            Fraction(1), Fraction(value + error, total - error)
        )

    return box(above), box(mass)


def _rule_bound(n, p, cutoff, ticks, upper):
    tail, mass = _tail_box(n, p, cutoff)
    return tail[upper] + Fraction(ticks, _COINS) * mass[upper]


def _less_power(n, p, q, k, level, minimum):
    """Neyman-Pearson dual using ANY nonnegative likelihood multiplier."""
    # For fixed lambda, E_Q(phi) <= lambda*level + sum (Q-lambda P)_+.
    # At the atom ratio the latter sum is exactly the strict upper tail
    # difference. Bound the ratio in the direction of the remainder.
    (lo, _), (a, b) = _tail_box(n, p, k)
    (_, hi), (c, d) = _tail_box(n, q, k)
    need(a > 0, "unresolved likelihood ratio")
    part = level - lo
    ratio = d / a if part >= 0 else c / b
    need(hi + ratio * part < minimum, "a cheaper test was not excluded")


def _single_coin(terms, menu):
    """Every setting sees at most one nonzero state coefficient."""
    if menu is not None:
        return all(sum(all(row[i] + 1 == x for i, x in w) for w in terms) <= 1 for row in menu)
    return all(
        any(i in right and right[i] != a for i, a in left.items())
        for left, right in itertools.combinations(map(dict, terms), 2)
    )


def _sparse_state(context, point):
    """Sufficient positivity of I + sum z_i P_i on the FULL physical system."""
    if sum(map(abs, point)) > 1:
        support = [p for p, v in zip(context.space.words, point, strict=True) if v]
        need(
            sum(x * x for x in point) <= 1
            and all(mul(a, b)[1].real == 0 for a, b in itertools.combinations(support, 2)),
            "no physical hard state witness",
        )
    for row, a, b in context.rows:
        value = sum(Fraction(x) * v for x, v in zip(row, point, strict=True))
        need(a <= value <= b, "hard states outside the retained interval model")


def _hard_coins(doc, context):
    """Construct null and alternative states from exact rational coefficients."""
    proof = doc["witness"]
    fields(proof, "vary fixed")
    space = context.space
    varying = [space.index(w) for w in proof["vary"]]
    need(varying and len(set(varying)) == len(varying), "invalid varying terms")
    x = [Fraction(0)] * space.n
    for w, value in proof["fixed"]:
        j = space.index(w)
        need(j not in varying and not x[j] and num(value) != 0, "overlapping fixed terms")
        x[j] = Fraction(value)
    h = list(map(Fraction, context.h))
    need(all(h[j] for j in varying), "irrelevant variation")
    mass = sum(abs(h[j]) for j in varying)
    q = doc["comparison"]["question"]
    center = (
        Fraction(q["margin"]) - Fraction(q["offset"]) - sum(a * b for a, b in zip(x, h, strict=True))
    )
    u = (center - Fraction(context.eps)) / mass
    v = (center + Fraction(doc["gain"]) + Fraction(context.eps)) / mass
    for theta in (u, v):
        z = list(x)
        for j in varying:
            z[j] = theta if h[j] > 0 else -theta
        _sparse_state(context, z)
    menu = doc["allowed"]
    if menu is not None and all(not space.visible(row).intersection(varying) for row in menu):
        return None
    support = [space.words[j] for j in varying]
    need(not any(x) and _single_coin(support, menu), "one setting sees multiple hypotheses")
    noise = Fraction(doc["comparison"]["proof"]["contract"]["tv"])
    p = (1 + u) / 2 + noise
    r = (1 + v) / 2 - noise
    return (p, r) if p < r else None


def _test_rates(doc, problem):
    """Price only the residual after paying for omitted terms at BOTH endpoints."""
    base = doc["comparison"]
    question = base["question"]
    active = dict(doc["terms"])
    menu = doc["allowed"]
    need(len(active) == len(doc["terms"]) > 0, "duplicate test term")
    need(math.hypot(*active.values()) >= 1e-250, "rescale trial terms")
    mass = Fraction(0)
    lo = hi = Fraction(question["offset"])
    for w, x in question["terms"]:
        if w in active:
            need(active[w] == x, "changed test coefficient")
            mass += abs(Fraction(x))
        else:
            if doc["status"] == "screen":
                lo -= abs(Fraction(x))
                hi -= abs(Fraction(x))
                continue
            blocks = problem.prefixes[word(w, problem.space.wires)]
            a = max([-1.0, *(v["lower"] for v in blocks)])
            b = min([1.0, *(v["upper"] for v in blocks)])
            left, right = sorted(Fraction(x) * Fraction(y) for y in (a, b))
            lo += left
            hi += right
    need(set(active) <= set(dict(question["terms"])), "test changed the objective")
    for w, setting in zip(active, doc["bases"], strict=True):
        need(
            (menu is None or setting in menu)
            and problem.space.index(w) in problem.space.visible(setting),
            "inaccessible test term",
        )
    tv = Fraction(base["proof"]["contract"]["tv"])
    threshold = Fraction(question["margin"])
    a = (1 + (threshold + Fraction(problem.eps) - lo) / mass) / 2 + tv
    b = (1 + (threshold + Fraction(doc["gain"]) - Fraction(problem.eps) - hi) / mass) / 2 - tv
    need(0 <= a < b <= 1, "overlapping test hypotheses")
    return a, b


def power(doc):
    fields(
        doc,
        "format comparison gain miss alpha allowed calibration cap terms bases test witness status cost_ceiling affordable",
    )
    base = doc["comparison"]
    problem = Problem(base)
    need(base["status"] == "unresolved" and any(problem.h), "no open question")
    need(num(doc["gain"]) > 0, "positive gain required")
    miss = Fraction(num(doc["miss"], 1e-12, 0.5))
    j = base["costs"]["acquisitions"] + 1
    budget = base["proof"]["alpha"] / (2 if "lock" in base["proof"]["contract"] else 1)
    level = Fraction(num(doc["alpha"]))
    need(level == budget / (2 * j * (j + 1)), "unpaid test level")
    calibration = integer(doc["calibration"], 0, 10**9)
    cap = integer(doc["cap"], 1, 10**9)
    if doc["allowed"] is not None:
        need(doc["allowed"], "empty detector menu")
        for basis in doc["allowed"]:
            problem.space.visible(basis)
    rule = doc["test"]
    cost = shots = None
    affordable = False
    status = doc["status"]
    if rule is not None:
        fields(rule, "shots critical tie prior")
        shots = integer(rule["shots"], 1, 10**6)
        k = integer(rule["critical"], 0, shots)
        ticks = integer(rule["tie"], 0, _COINS - 1)
        need(k or not ticks, "approval with no positive observation")
        prior = integer(rule["prior"], 0, shots - 1)
        a, b = _test_rates(doc, problem)
        need(_rule_bound(shots, a, k, ticks, True) <= level, "excessive false positive risk")
        need(_rule_bound(shots, b, k, ticks, False) >= 1 - miss, "insufficient sensitivity")
        cost = shots + min(shots, len(doc["terms"])) * calibration
        affordable = shots <= cap and cost <= base["costs"]["remaining"]
        need(status in ("minimum", "sufficient", "screen"), "invalid test status")
        if status == "screen":
            need(len(doc["terms"]) < len(base["question"]["terms"]), "empty screen")
        if status == "minimum":
            pair = _hard_coins(doc, problem)
            need(pair is not None, "indistinguishable states")
            _less_power(shots - 1, *pair, prior, level, 1 - miss)
        else:
            need(doc["witness"] is None, "unexpected minimum proof")
    else:
        need(not doc["terms"] and not doc["bases"], "unpriced experiment")
        if status == "blind":
            need(_hard_coins(doc, problem) is None, "unproved detector limitation")
        else:
            need(doc["witness"] is None and status == "unpriced", "unproved limit")
    need(doc["cost_ceiling"] == cost and doc["affordable"] is affordable, "wrong attempt budget")
    return dict(
        checked="power",
        status=status,
        power_for="worst omitted signs" if status == "screen" else "original gain" if rule else None,
        shots=shots,
        affordable=affordable,
        cost_ceiling=cost,
        false_positive=doc["alpha"],
        miss=doc["miss"],
    )


def _characters(space):
    """Signed characters of one Abelian Pauli group, including minus signs."""
    need(not space.factored and space.n <= 1023, "expected a single commuting algebra")
    group = {(): (0, 1)}
    for w in space.words:
        if w in group:
            continue
        bit = len(group)
        for v, (idx, sign) in tuple(group.items()):
            p, phase = mul(w, v)
            need(phase.imag == 0, "incompatible generators in conditional minimum")
            group[p] = (idx | bit, sign * int(phase.real))
    need(len(group) == space.n + 1, "visible sector gap")
    table = [group[w] for w in space.words]
    for label in range(len(group)):
        yield [s * (1 - 2 * ((label & k).bit_count() & 1)) for k, s in table]


def envelope(doc):
    fields(doc, "format batch comparison allowed")
    base = doc["comparison"]
    problem = Problem(base)
    space = problem.space
    job = doc["batch"]
    terms, exposed = ticket(job, base, space)
    need(
        base["status"] == "unresolved"
        and "stake" in job
        and job["ledger"] == base["ledger"]
        and job["round"] == base["costs"]["acquisitions"] + 1
        and job["shots"] + job["calibration_shots"] <= base["costs"]["remaining"]
        and job["query"] == digest(base["question"]),
        "wrong one-sided experiment",
    )
    menu = doc["allowed"]
    if menu is not None:
        need(job["basis"] in menu, "unavailable detector setting")
        for row in menu:
            space.visible(row)
    need(job["directions"] == [[0.0] * len(problem.rows)] * 2, "unexpected dual offset")
    question = base["question"]
    bias = Fraction(question["offset"]) - Fraction(question["margin"])
    low, high = map(Fraction, job["stopping"])
    eps = Fraction(problem.eps)
    delta = [Fraction(a) - Fraction(b) for a, b in zip(problem.h, terms, strict=True)]
    residual = {}
    for signs in _characters(space):
        rest = bias + sum(a * b for a, b in zip(signs, delta, strict=True))
        need(low <= rest - eps and high >= rest + eps, "unsafe decision envelope")
        key = tuple(signs[i] for i in exposed)
        residual[key] = min(rest - eps - low, residual.get(key, rest - eps - low))
    scale = (
        sum(abs(Fraction(a)) for a in problem.h)
        + eps
        + abs(Fraction(question["offset"]))
        + abs(Fraction(question["margin"]))
    )
    need(max(residual.values()) <= Fraction(2e-10) * scale, "loose conditional minimum")
    return dict(checked="envelope", outcomes=len(residual), shots=job["shots"], stake=job["stake"])


def _conjugate(ops, measured, wires):
    """Recover an observable from the exact quarter turns of the supplied circuit."""
    need(type(measured) is list and measured == sorted(set(measured)) and measured, "bad output bits")
    active = {integer(i, 0, wires - 1): 3 for i in measured}
    sign = 1
    for op in reversed(ops):
        if op[0] == "h":
            _, i = op
            integer(i, 0, wires - 1)
            if i in active:
                if active[i] == 2:
                    sign = -sign
                active[i] = 4 - active[i]
        elif op[0] == "cx":
            _, i, j = op
            need(integer(i, 0, wires - 1) != integer(j, 0, wires - 1), "repeated CNOT wire")
            a, b = active.pop(i, 0), active.pop(j, 0)
            left = [(i, a)] if a else []
            right = [(j, b)] if b else []
            if a in (1, 2):
                left.append((j, 1))
            if b in (2, 3):
                right.append((i, 3))
            p, s = mul(left, right)
            active.update(p)
            sign *= s
        else:
            gate, name, angle = op
            axis = word(name, wires)
            need(gate == "rot" and len(axis) == 1 and abs(angle) == math.pi / 2, "not a quarter turn")
            ((i, x),) = axis
            if i in active and x != active[i]:
                p, s = mul(axis, ((i, active[i]),))
                active.update(p)
                sign *= s * (1j if angle > 0 else -1j)
    need(sign == 1, "wrong sign in joint circuit")
    return tuple(sorted(active.items()))


_PEAK_GRID = 1 << 42


def _no_negative(n, k, plus, zero):
    """Strict tail and cutoff mass when no adverse outcome is allowed."""
    need(0 <= k <= n and min(plus, zero) >= 0 and plus + zero <= 1, "invalid categorical law")
    unit = math.lcm(plus.denominator, zero.denominator)
    a, z = int(plus * unit), int(zero * unit)
    # Factor out the common power. Tiny cutoffs need only a handful
    # of small binomial coefficients regardless of the total copy count.
    block = z ** (n - k)
    terms = [math.comb(n, j) * a**j * z ** (k - j) for j in range(k + 1)]
    den = unit**n
    return Fraction((a + z) ** n - block * sum(terms), den), Fraction(block * terms[-1], den)


@lru_cache(maxsize=128)
def _peak_bound(n, k, tie, left, right):
    """Bound the null supremum via exact derivative signs and coupling."""
    need(1 <= k <= min(n - 1, 24) and 0 <= left < right <= _PEAK_GRID, "bad Bernstein interval")
    t = Fraction(tie, _COINS)
    for point, direction in [(left, 1), (right, -1)]:
        z = Fraction(point, _PEAK_GRID)
        a, b = z / 2, 1 - z
        above, here = _no_negative(n - 1, k, a, b)
        _, prev = _no_negative(n - 1, k - 1, a, b)
        slope = t * prev + (1 - 2 * t) * here - above
        need(direction * slope >= 0 and 0 < z < 1, "failed to bracket the worst null")
    z = Fraction(left, _PEAK_GRID)
    more, equal = _no_negative(n, k, z / 2, 1 - z)
    return more + t * equal + Fraction(n * (right - left), _PEAK_GRID)


def _count_contract(job):
    rule = job["rule"]
    fields(rule, "critical tie floor left right")
    n = integer(job["shots"], 4, 8192)
    k = integer(rule["critical"], 1, 24)
    tie = integer(rule["tie"], 1, _COINS)
    floor = Fraction(num(rule["floor"], 0, 1))
    error = Fraction(num(job["tv"], 0, 1))
    need(floor > job["threshold"] and job["stake"] is None, "wrong terminal threshold")
    cap = _peak_bound(n, k, tie, integer(rule["left"]), integer(rule["right"]))
    # Round upward before exponentiation to limit integer sizes.
    unit = 1 << 60
    inflation = 1 + Fraction(math.ceil((floor + 2 * error) * unit), unit)
    need(cap * inflation**n <= Fraction(job["alpha"]), "terminal false approval risk")


def _count_power(doc, delta, err):
    batch = doc["batch"]
    n = batch["shots"]
    rule = batch["rule"]
    r = Fraction(doc["disagreement"])
    tv = Fraction(batch["tv"])
    unit = 1 << 60
    plus = Fraction(math.floor((delta - err - tv) * unit), unit)
    minus = Fraction(math.ceil(((r - delta + err) / 2 + tv) * unit), unit)
    need(minus >= 0 and plus >= 0 and plus + minus <= 1, "invalid power vertex")
    tail, atom = _no_negative(n, rule["critical"], plus, 1 - minus - plus)
    required = 1 - Fraction(doc["miss"])
    need(tail + atom * Fraction(rule["tie"], _COINS) >= required, "insufficient terminal power")
    if doc["predecessor"] is None:
        return
    k, peak = doc["predecessor"]
    integer(k, 0, min(n - 1, 24))
    z = Fraction(integer(peak, 1, _PEAK_GRID - 1), _PEAK_GRID)
    # The hard quantum states commute. On their common eigenbasis a
    # collective measurement is just postprocessing a classical string.
    d = delta
    need(d.denominator.bit_length() <= 256, "witness exceeds the precision limit")
    need(d <= 1 and z <= 2 * d / (1 + d), "reversed likelihood ratio order")
    null, base = _no_negative(n - 1, k, z / 2, 1 - z)
    target, mass = _no_negative(n - 1, k, d, 1 - d)
    power = target + (Fraction(batch["alpha"]) - null) * mass / base
    need(power < required, "a cheaper collective test was not excluded")


_MATCH_SLACK = Fraction(1, 1 << 38)
_HALF = Fraction(1, 2)


def _matched_rule(job):
    return isinstance(job["rule"], dict) and set(job["rule"]) == {"floor"}


def _matched_contract(job):
    integer(job["shots"], 1, 10**6)
    f = num(job["rule"]["floor"], 0, 1)
    need(
        job["stake"] is None and f > job["threshold"] and job["alpha"] >= 1e-8,
        "invalid paired sign test",
    )
    return Fraction(f) + 2 * Fraction(job["tv"])


def _adjustment_range(n, p, u):
    """Bracket either rounding of an extreme binomial quantile."""
    cut = 1 - Fraction(u, _COINS)

    def find(index, allowed):
        lo, hi = -1, n
        while hi > lo + 1:
            j = (lo + hi) // 2
            if _tail_box(n, p, j)[0][index] < allowed:
                hi = j
            else:
                lo = j
        return hi

    slack = Fraction(1, 1 << 140)
    return find(0, cut + slack), find(1, cut - slack)


def _rounded_masses(n, prob):
    """Exact integer law specified for the 64-bit inverse-CDF draws.

    Only used at a boundary where enclosing the underlying binomial does
    not suffice to reproduce the finite implementation's answer.
    """
    x, y = prob.numerator, prob.denominator - prob.numerator
    mode = min(n, ((n + 1) * x) // (x + y))
    mass = {mode: 1 << 224}
    for direction in (-1, 1):
        i = mode
        while 0 <= i + direction <= n:
            if direction > 0:
                v = mass[i] * (n - i) * x // ((i + 1) * y)
            else:
                v = mass[i] * i * y // ((n + 1 - i) * x)
            if not v:
                break
            i += direction
            mass[i] = v
    return mass


def _quantile(n, p, u):
    lo, hi = _adjustment_range(n, p, u)
    if lo == hi:
        return lo
    weights = _rounded_masses(n, p)
    total = sum(weights.values())
    part = 0
    for i in sorted(weights):
        part += weights[i]
        if part * _COINS > u * total:
            return i
    raise ValueError("unattainable matched quantile")


def _matched_outcome(job, n, plus, minus, lost, lower):
    """Verify the unique decision, including a tie on an integer boundary."""
    if n != job["shots"] or lost:
        need(lower == -1, "incomplete paired test")
        return
    a = _matched_contract(job)
    rate = a / (1 + a)
    first, last = divmod(job["coin"], _COINS)
    red, grey = divmod(first, _COINS)
    y = plus - _quantile(plus, rate, red)
    k = plus + minus + _quantile(n - plus - minus, rate, grey)
    level = Fraction(job["alpha"]) - _MATCH_SLACK
    guard = Fraction(1, 1 << 140)
    lower_tail = _rule_bound(k, _HALF, y, last + 1, False)
    upper_tail = _rule_bound(k, _HALF, y, last + 1, True)
    if not y or lower_tail > level + guard:
        approve = False
    elif upper_tail < level - guard:
        approve = True
    else:
        weights = _rounded_masses(k, _HALF)
        numerator = sum(v for i, v in weights.items() if i > y) + (k + 1) ** 2
        score = numerator + Fraction((last + 1) * weights.get(y, 0), _COINS)
        approve = score <= level * sum(weights.values())
    need(lower == (job["rule"]["floor"] if approve else -1), "incorrect paired decision")


def _band_weights(n, p, ends, upper):
    """All bin probabilities in one outward pass from a binomial mode."""
    from bisect import bisect_left

    need(
        ends and len(ends) <= 192 and ends == sorted(set(ends)) and ends[-1] == n,
        "missing disagreement counts",
    )
    for k in ends:
        integer(k, 0, n)
    if p == 1 or p == 0:
        return [Fraction(i == (len(ends) - 1 if p else 0)) for i in range(len(ends))]
    a, b = p.numerator, p.denominator - p.numerator
    center = ((n + 1) * a) // (a + b)
    buckets = [0] * len(ends)
    unit = 1 << 256
    buckets[bisect_left(ends, center)] = unit
    for side in [-1, 1]:
        mass = unit
        j = center
        while 0 <= j + side <= n and mass > 1:
            x, y = (j * b, (n + 1 - j) * a) if side < 0 else ((n - j) * a, (j + 1) * b)
            mass = (mass * x + y - 1) // y
            j += side
            buckets[bisect_left(ends, j)] += mass
    diff = (n + 2) ** 2 * (1 if upper else -1)
    return [
        max(Fraction(0), min(Fraction(1), Fraction(v + diff, sum(buckets) - diff))) for v in buckets
    ]


def _profile_bound(k, null, prob, price):
    """Ceiling on sum (alternative mass - price * null mass)_+."""
    if k == 0:
        return max(0, 1 - price)
    # We may always use the bound one, including in unresolved tails.
    with localcontext() as ctx:
        ctx.prec = 70
        p = Decimal(prob.numerator) / prob.denominator
        lam = Decimal(price.numerator) / price.denominator
        q = Decimal(null.numerator) / null.denominator
        log0 = ((1 - p) / (1 - q)).ln()
        slope = (p / q).ln() - log0
        j = max(-1, min(k, math.floor((lam.ln() - k * log0) / slope)))
    if j < 0:
        return 1
    (base, _), (l0, h0) = _tail_box(k, null, j)
    (_, alt), (l1, h1) = _tail_box(k, prob, j)
    if l0 == 0:
        return 1
    # Monotone likelihood ratios. If the crossover was mislocated,
    # charge the entire wrong-side surplus using the two boundary atoms.
    cap = alt - price * base + max(0, h1 / l0 - price)
    if j < k:
        cap += max(0, price - l1 / h0 * prob / (1 - prob) * (1 - null) / null)
    return min(1, max(0, cap))


@lru_cache(maxsize=256)
def _matched_power_table(n, p, rate, level, rows):
    starts = [integer(k, 0, n) for k, _, _ in rows]
    need(
        starts and starts == sorted(set(starts)) and (starts[0] == 0 or rate == 1),
        "incomplete paired power table",
    )
    weights = _band_weights(n, rate, [k - 1 for k in starts[1:]] + [n], False)
    scale = 1 << 110
    units = 0
    for (k, cut, ticks), weight in zip(rows, weights, strict=True):
        integer(cut, 0, k)
        integer(ticks, 0, _COINS)
        need(
            _rule_bound(k, _HALF, cut, ticks, True) <= level,
            "conditional test outside the allowed size",
        )
        units += math.floor(scale * weight * _rule_bound(k, p, cut, ticks, False))
    return Fraction(units, scale)


def _matched_power(doc, delta, err):
    job = doc["batch"]
    a = _matched_contract(job)
    n = job["shots"]
    tv = Fraction(job["tv"])
    r = Fraction(doc["disagreement"])
    d = (delta - err - 2 * tv - a) / (1 + a)
    rate = min(Fraction(1), (r + a) / (1 + a))
    need(
        0 < d <= rate and doc["exponent"] is None and doc["predecessor"] is None,
        "invalid matched alternative",
    )
    level = Fraction(job["alpha"])
    target = 1 - Fraction(doc["miss"])
    table = doc["matched"]
    fields(table, "power bounds excluded multiplier")
    rows = table["power"]
    need(
        type(rows) is list
        and 1 <= len(rows) <= 192
        and all(type(r) is list and len(r) == 3 and all(type(k) is int for k in r) for r in rows),
        "invalid matched power witnesses",
    )
    power = _matched_power_table(
        n, (1 + d / rate) / 2, rate, level - _MATCH_SLACK, tuple(map(tuple, rows))
    )
    empty = _tail_box(n, d, 0)[1][1]
    need(power - level * empty - _MATCH_SLACK >= target, "unpaid paired power")
    fewer = integer(table["excluded"], 0, n - 1)
    lam = Fraction(num(table["multiplier"], 0, 1e9))
    ends = table["bounds"]
    if not fewer:
        need(not lam and ends == [], "unexpected exclusion")
        return None
    null, alt = _HALF + tv / r, _HALF + (delta / 2 - tv) / r
    need(
        0 < null < alt < 1 and lam > 0 and type(ends) is list and all(type(k) is int for k in ends),
        "invalid hard pair",
    )
    return _verified_exclusion(fewer, r, tuple(ends), null, alt, lam, level, target)


@lru_cache(maxsize=128)
def _verified_exclusion(fewer, r, limits, null, alt, lam, level, target):
    ends = list(limits)
    weights = _band_weights(fewer, r, ends, True)
    scale = 1 << 110
    ceiling = sum(
        math.ceil(scale * w * _profile_bound(k, null, alt, lam))
        for w, k in zip(weights, ends, strict=True)
    )
    need(level * lam + Fraction(ceiling, scale) < target, "unproved collective exclusion")
    return fewer + 1


def _joint_contract(job, source, proof, index, *, proposed=False):
    identity = "sha256" if proposed else "token"
    fields(
        job,
        "format source ledger round wires shots calibration_shots tv alpha terms pairs query stake threshold rule coin sampling circuit columns "
        + identity
        + (" adaptive" if "adaptive" in job else ""),
    )
    n = proof["wires"]
    policy = proof["contract"]
    level = proof["alpha"] / (2 if "lock" in policy else 1) / (2 * index * (index + 1))
    need(
        job["format"] == "blackout.joint-batch/1"
        and job["source"] == source
        and job[identity] == digest({k: v for k, v in job.items() if k != identity})
        and all(re.fullmatch("[0-9a-f]{64}", job[k]) for k in ("query", "ledger"))
        and integer(job["round"], 1) == index
        and integer(job["wires"], 1) == n
        and policy.get("anytime") is True
        and job["alpha"] == level
        and job["tv"] == policy["tv"],
        "unpaid or detached joint readout",
    )
    integer(job["shots"], 1, 10**7)
    integer(job["calibration_shots"], 0, 10**9)
    num(job["threshold"], 0, 1)
    if job["rule"] is None:
        num(job["stake"], 1e-12, 0.9999999)
    elif _matched_rule(job):
        _matched_contract(job)
    else:
        _count_contract(job)
    if "adaptive" in job:
        item = job["adaptive"]
        fields(item, "target guard")
        need(
            job["rule"] is None
            and 0 < num(item["guard"]) <= level / 2
            and item["guard"] / 16 > 0
            and job["threshold"] < num(item["target"]) <= 1,
            "invalid adaptive limits",
        )
    if proposed:
        need(job["coin"] is None and job["sampling"] is None, "unexpected randomization")
    elif job["rule"] is None:
        need(job["coin"] is None and job["sampling"] == "sequential", "unassigned joint prefix")
    else:
        integer(job["coin"], 0, (_COINS**3 if _matched_rule(job) else _COINS) - 1)
        need(
            job["sampling"] == "independent"
            or job["sampling"] == "simulation"
            and policy["origin"] == "simulation",
            "untrusted randomization",
        )
    p, q = [word(w, n) for w, _ in job["terms"]]
    need(all(abs(num(x)) == 0.5 for _, x in job["terms"]), "unequal joint signs")
    product, phase = mul(p, q)
    other = dict(q)
    disagree = [i for i, x in p if i in other and other[i] != x]
    pairs = job["pairs"]
    need(
        phase in (-1, 1)
        and disagree
        and sorted(i for pair in pairs for i in pair) == disagree
        and all(len(pair) == 2 for pair in pairs),
        "invalid entangling layout",
    )
    circuit = job["circuit"]
    fields(circuit, "format wires ops")
    ops = circuit["ops"]
    need(
        circuit["format"] == "blackout.circuit/2"
        and circuit["wires"] == n
        and len(ops) <= 4 * n
        and [op[1:] for op in ops if op[0] == "cx"] == pairs,
        "joint gate budget",
    )
    need([_conjugate(ops, bits, n) for bits in job["columns"]] == [p, q], "wrong measured Pauli pair")
    return p, q, product, int(phase.real)


def _bids(job, reverse):
    level = Decimal(job["alpha"])
    if "adaptive" not in job:
        return [] if reverse else [(job["stake"], level)]
    stakes = [0.999999, 0.875, 0.75] + [1 / 2**k for k in range(1, 14)]
    if reverse:
        return [(x, Decimal(job["adaptive"]["guard"]) / 16) for x in stakes]
    return [(job["stake"], level / 4)] + [(x, level / 64) for x in stakes]


def _mean_jobs(doc, side, delta, err, rate, limit):
    """Geometric majorant for the count of charged job starts."""
    plan = doc["design"]
    ticket = plan["batch"]
    row = doc[side]
    if row is None:
        return limit
    fields(row, "jobs prefix account exponent")
    jobs = integer(row["jobs"], 1, limit - 1)
    prefix = integer(row["prefix"], 0, jobs - 1)
    exponent = Decimal(num(row["exponent"], 0.001, 20))
    reverse = side == "null"
    need(ticket["rule"] is None, "fixed test requires the full cost")
    accounts = _bids(ticket, reverse)
    stake, risk = accounts[integer(row["account"], 0, len(accounts) - 1)]
    t = Decimal(stake)
    tv = Decimal(ticket["tv"])
    c = min(Decimal(1), Decimal(rate) + tv)
    e = Decimal(ticket["threshold"])
    if reverse:
        a = -Decimal(ticket["adaptive"]["target"]) + 2 * tv
        b = -e - 2 * tv
    else:
        a = e + 2 * tv
        b = Decimal((delta - err).numerator) / (delta - err).denominator - 2 * tv
    a += Decimal("1e-12")
    need(-1 < a < b and -c <= b <= c, "invalid duration hypothesis")
    d = 1 + t * a
    moment = (
        (c + b) / 2 * (d / (1 + t)) ** exponent
        + (c - b) / 2 * (d / (1 - t)) ** exponent
        + (1 - c) * d**exponent
    )
    need(0 < moment < 1, "stake does not give a geometric tail")
    slope = moment.ln() * doc["chunk"]
    start = exponent * (Decimal("1e-6") - risk.ln())
    # Include the entire geometric tail even beyond the finite endpoint.
    bound = prefix + (start + slope * prefix).exp() / (1 - slope.exp())
    need(bound + Decimal("1e-25") < jobs, "mean job bound too small")
    return jobs


def _local_floor(delta, level, miss, reverse):
    d = Decimal(delta.numerator) / delta.denominator
    a, b = Decimal(level), 1 - Decimal(miss)
    if reverse:
        if d == 1:
            return 0
        step = -(1 - d * d).ln() / 2
    else:
        a, b = b, a
        step = ((1 + d) * (1 + d).ln() + ((1 - d) * (1 - d).ln() if d < 1 else 0)) / 2
    demand = a * (a / b).ln() + (1 - a) * ((1 - a) / (1 - b)).ln()
    return max(0, int(demand / step - Decimal("1e-12")))


def schedule(doc):
    fields(doc, "format design disagreement chunk overhead entangler signal null")
    plan = doc["design"]
    need(plan["format"] == "blackout.joint/1", "expected a joint readout")
    checked = joint(plan)
    ticket = plan["batch"]
    q = plan["comparison"]["question"]
    mass = 2 * abs(Fraction(q["terms"][0][1]))
    delta = Fraction(plan["gain"]) / mass
    err = Fraction(q["approximation"]) / mass
    r = num(doc["disagreement"], 0, plan["disagreement"])
    need(delta <= r, "no target at this rate")
    n = ticket["shots"]
    chunk = integer(doc["chunk"], 1, n)
    overhead = Fraction(num(doc["overhead"], 0, 1e12))
    gate = Fraction(num(doc["entangler"], 0, 1e12))
    limit = (n + chunk - 1) // chunk
    extra = 1 + gate * len(ticket["pairs"])
    paid = ticket["calibration_shots"]
    costs = plan["comparison"]["costs"]
    fresh = costs["measurements"] == 0 and not err
    result = dict(
        checked="schedule",
        test=checked["test"],
        chunk=chunk,
        assumed_disagreement=r,
        affordable=checked["affordable"],
        affordability_units="attempts including calibration",
        local_comparison=fresh,
        prior_cost=costs["total"],
        additional_worst_cost=rounded(paid + limit * overhead + n * extra, True),
    )
    for side in ("signal", "null"):
        with localcontext() as ctx:
            ctx.prec = 72
            jobs = _mean_jobs(doc, side, delta, err, r, limit)
            floor = (
                _local_floor(delta, ticket["alpha"], plan["miss"], side == "null") if fresh else None
            )
        copies = min(n, jobs * chunk)
        cost = paid + copies * extra + jobs * overhead
        result[side] = dict(
            mean_jobs_upper=jobs,
            mean_copies_upper=copies,
            mean_additional_cost_upper=rounded(cost, True),
            fresh_local_mean_floor=floor,
            lower_cost_established=None if floor is None else cost < floor,
        )
    return result


class _JointRecord:
    """One four-cell table determines all three retained unsigned parities."""

    def __init__(self, doc, record, index, space):
        multiple = "adaptive" in record["joint"]
        fields(
            record,
            "joint cells floor shots lost calibration queries cap" + (" ceiling" if multiple else ""),
        )
        job = record["joint"]
        p, q, product, phase = _joint_contract(job, doc["source"], doc["proof"], index)
        n = integer(record["shots"], 1, job["shots"])
        lost = integer(record["lost"], 0, n)
        a, b, c, d = counts = [integer(x, 0, n) for x in record["cells"]]
        need(
            a + b + c + d + lost == n
            and record["calibration"] == job["calibration_shots"]
            and record["cap"] == job["shots"],
            "joint costs or erasures",
        )
        first, second = (x for _, x in job["terms"])
        winner = 2 * int(first < 0) + int(second < 0)
        plus, minus = counts[winner], counts[3 - winner] + lost
        lower = num(record["floor"], -1, 1)
        upper = num(record["ceiling"], -1, 1) if multiple else 1.0
        if _matched_rule(job):
            _matched_outcome(job, n, plus, minus, lost, lower)
        elif job["rule"] is not None:
            rule = job["rule"]
            success = (
                n == job["shots"]
                and minus == 0
                and (plus > rule["critical"] or plus == rule["critical"] and job["coin"] < rule["tie"])
            )
            need(lower == (rule["floor"] if success else -1), "incorrect terminal decision")
        else:
            tails = [(lower, plus, minus)]
            if multiple:
                tails.append((-upper, minus - lost, plus + lost))
            with localcontext() as ctx:
                ctx.prec = 72
                for side, (claim, hits, bad) in enumerate(tails):
                    if claim <= -1:
                        continue
                    accounts = _bids(job, bool(side))
                    threshold = Decimal(claim) + 2 * Decimal(job["tv"])
                    for bet, budget in accounts:
                        t = Decimal(bet)
                        wealth = hits * (1 + t).ln() + bad * (1 - t).ln() + budget.ln()
                        if wealth >= n * (1 + t * threshold).ln() + Decimal("1e-30"):
                            break
                    else:
                        raise ValueError("insufficient joint evidence")
        values = {p: a + b - c - d, q: a - b + c - d, product: phase * (a - b - c + d)}
        self.values = {space.id[w]: v for w, v in values.items() if w in space.id}
        self.attempts, self.lost = n, lost
        self.row = None
        if p in space.id and q in space.id:
            x = [0.0] * space.n
            x[space.id[p]] = first
            x[space.id[q]] = second
            size = math.hypot(*x)
            self.row = ([v / size for v in x], lower / size, upper / size)

    def increment(self, index, parts):
        need(index in self.values and parts == [self.values[index]], "joint marginal differs")
        return self.attempts, self.lost, self.values.pop(index)

    def checked(self, space):
        need(self.row is None and not self.values, "omitted joint score or marginals")


def _joint_power(doc, delta, err):
    """Check the alternative risk using the inverse moment at its worst vertex."""
    job = doc["batch"]
    with localcontext() as ctx:
        ctx.prec = 72

        def dec(r):
            return Decimal(r.numerator) / r.denominator

        t = Decimal(job["stake"])
        s = Decimal(num(doc["exponent"], 0.001, 25))
        tv = Decimal(job["tv"])
        a = Decimal(job["threshold"]) + 2 * tv
        b = dec(delta - err) - 2 * tv
        c = min(Decimal(1), Decimal(doc["disagreement"]) + tv)
        need(0 <= a < b <= c <= 1, "noise dominates the promised signal")
        pos = (1 + t * a) / (1 + t)
        neg = (1 + t * a) / (1 - t)
        moment = (c + b) / 2 * pos**s + (c - b) / 2 * neg**s + (1 - c) * (1 + t * a) ** s
        risk = Decimal(job["alpha"])
        miss = Decimal(doc["miss"])
        if "adaptive" in job:
            plan = job["adaptive"]
            need(plan["target"] == rounded(delta - err, False), "changed upper stopping threshold")
            risk /= 4
            need(plan["guard"] == min(job["alpha"], doc["miss"]) / 2, "wrong adaptive guard payment")
            miss -= Decimal(plan["guard"])
            need(miss > 0, "no remaining power allowance")
        failure = job["shots"] * moment.ln() + s * (Decimal("1e-6") - risk.ln())
        need(failure < miss.ln() - Decimal("1e-30"), "unjustified joint power")


def _information_cost(delta, r, alpha, miss):
    """Expected-copy information lower bounds at the nominal hard alternative."""
    with localcontext() as ctx:
        ctx.prec = 72

        def dec(x):
            x = Fraction(x)
            return Decimal(x.numerator) / x.denominator

        a, b = dec(alpha), dec(miss)
        demand = (1 - b) * ((1 - b) / a).ln() + b * (b / (1 - a)).ln()

        def entropy(z):
            x = delta / z
            plus, minus = dec(1 + x), dec(1 - x)
            return dec(z) / 2 * (plus * plus.ln() + (minus * minus.ln() if minus else 0))

        local, full = entropy(1), entropy(r)
        return dict(
            local_expected_floor=float(demand / local),
            joint_expected_floor=float(demand / full),
            information_ratio=float(full / local),
        )


def joint(doc):
    fields(
        doc,
        "format comparison gain miss disagreement condition batch exponent predecessor local cap affordable"
        + (" matched" if "matched" in doc else ""),
    )
    base = doc["comparison"]
    problem = Problem(base)
    proof = base["proof"]
    batch = doc["batch"]
    _, _, product, phase = _joint_contract(
        batch, base["source"], proof, base["costs"]["acquisitions"] + 1, proposed=True
    )
    q = base["question"]
    (u, x), (v, y) = q["terms"]
    need(
        base["status"] == "unresolved"
        and batch["ledger"] == base["ledger"]
        and batch["query"] == digest(q)
        and q["offset"] == q["margin"]
        and abs(x) == abs(y) > 0
        and batch["terms"] == [[u, math.copysign(0.5, x)], [v, math.copysign(0.5, y)]],
        "different circuit change",
    )
    mass = 2 * abs(Fraction(x))
    delta = Fraction(num(doc["gain"])) / mass
    err = Fraction(problem.eps) / mass
    need(batch["threshold"] == rounded(err, True), "changed approximation allowance")
    r = Fraction(num(doc["disagreement"], 0, 1))
    need(0 < delta <= r, "impossible nominal alternative")
    if doc["condition"] == "measured":
        sign = phase if (x > 0) != (y > 0) else -phase

        def supports(item):
            if item["kind"] != "parity" or word(item["word"], proof["wires"]) != product:
                return False
            floor = Fraction(item["lower"] if sign > 0 else -item["upper"])
            return 1 - floor <= 2 * r

        need(any(map(supports, proof["constraints"])), "unmeasured disagreement")
    else:
        need(
            doc["condition"] == "assumed" or doc["condition"] == "unrestricted" and r == 1,
            "undeclared power assumption",
        )
    miss = Fraction(num(doc["miss"], 1e-12, 0.5))
    level = Fraction(batch["alpha"])
    cap = integer(doc["cap"], 1, 10**9)
    affordable = (
        batch["shots"] <= cap
        and batch["shots"] + batch["calibration_shots"] <= base["costs"]["remaining"]
    )
    need(doc["affordable"] is affordable, "incorrect joint cost")
    matched = _matched_rule(batch)
    need(matched == ("matched" in doc), "inconsistent matched readout")
    collective = None
    if matched:
        collective = _matched_power(doc, delta, err)
    elif batch["rule"] is not None:
        need(doc["exponent"] is None, "unexpected sequential exponent")
        _count_power(doc, delta, err)
    else:
        need(doc["predecessor"] is None, "unverified predecessor")
        _joint_power(doc, delta, err)
    rule = doc["local"]
    shots = None
    if rule is not None:
        fields(rule, "shots critical tie prior")
        shots = integer(rule["shots"], 1, 10**6)
        k = integer(rule["critical"], 0, shots)
        tie = integer(rule["tie"], 0, _COINS - 1)
        prior = integer(rule["prior"], 0, shots - 1)
        lo, hi = Fraction(1, 2), (1 + delta) / 2
        need(
            _rule_bound(shots, lo, k, tie, True) <= level
            and _rule_bound(shots, hi, k, tie, False) >= 1 - miss,
            "invalid nominal local test",
        )
        _less_power(shots - 1, lo, hi, prior, level, 1 - miss)
    return dict(
        checked="joint",
        joint_sufficient=batch["shots"],
        test="matched"
        if matched
        else "terminal"
        if batch["rule"]
        else "adaptive"
        if "adaptive" in batch
        else "sequential",
        nominal_fresh_joint_minimum=batch["shots"]
        if doc["predecessor"] or (not batch["tv"] and collective == batch["shots"])
        else None,
        **(
            {("noisy_copy_lower" if batch["tv"] else "nominal_fresh_joint_lower"): collective}
            if matched
            else {}
        ),
        condition=doc["condition"],
        disagreement=doc["disagreement"],
        nominal_fresh_local_minimum=shots,
        nominal_fresh_information=_information_cost(delta, r, level, miss),
        entanglers_per_copy=len(batch["pairs"]),
        affordable=affordable,
    )


def _sorted_experiment(n, p, q):
    """Sort local outcomes by the likelihood ratios of the rounded laws."""
    f, g = _rounded_masses(n, p), _rounded_masses(n, q)
    x, y = sum(f.values()), sum(g.values())
    slopes = []
    left, right = [x], [y]
    for slope, i in sorted((Fraction(g.get(i, 0), v), i) for i, v in f.items()):
        slopes.append(slope)
        left.append(left[-1] - f[i])
        right.append(right[-1] - g.get(i, 0))
    # If a count occurs only in the alternative, right[-1] retains it.
    return slopes, left, right


def _product_hinge(local, k, p, q, price):
    """Exact sum of positive alternative-minus-price-times-null masses."""
    from bisect import bisect_right

    slopes, left, right = local
    f, g = _rounded_masses(k, p), _rounded_masses(k, q)
    x, y = sum(f.values()) * left[0], sum(g.values()) * right[0]
    factor = price * Fraction(y, x)
    base = target = 0
    for i, v in g.items():
        u = f.get(i, 0)
        idx = bisect_right(slopes, factor * u / v)
        base += u * left[idx]
        target += v * right[idx]
    return Fraction(target, y) - price * Fraction(base, x)


@lru_cache(maxsize=128)
def _gate_power(n, j, rate, delta, tv, lam, ends):
    grid = list(ends)
    weights = _band_weights(j, rate, grid, True)
    local = _sorted_experiment(n - j, _HALF + tv, _HALF + delta / 2 - tv)
    p, q = _HALF + tv / rate, _HALF + (delta / 2 - tv) / rate
    # Per-law rounding TV at most (n+1)^2 / 2^224. The product loses at
    # most the sum of the two distances under each hypothesis.
    rounding = 4 * (1 + lam) * (n + 1) ** 2 / (1 << 224)
    scale = 1 << 110
    value = 0
    for k, w in zip(grid, weights, strict=True):
        height = 1 if w < Fraction(1, 1 << 50) else _product_hinge(local, k, p, q, lam) + rounding
        value += math.ceil(scale * w * min(1, height))
    return Fraction(value, scale)


def gates(doc):
    fields(doc, "format design copies excluded multiplier bounds floor sufficient hybrid")
    plan = doc["design"]
    need(plan["format"] == "blackout.joint/1", "missing readout hypothesis")
    proof = joint(plan)
    base = plan["comparison"]
    q = base["question"]
    need(
        not base["costs"]["measurements"]
        and not q["approximation"]
        and plan["condition"] != "measured",
        "gate lower bounds require a fresh exact objective",
    )
    n = integer(doc["copies"], 1, 10**6)
    rate = Fraction(plan["disagreement"])
    delta = Fraction(plan["gain"]) / (2 * abs(Fraction(q["terms"][0][1])))
    job = plan["batch"]
    tv = Fraction(job["tv"])
    need(4 * tv < delta <= rate, "noise or invalid rates")
    lam = Fraction(num(doc["multiplier"], 0, 10**14))
    ends = doc["bounds"]
    floor = 0
    if doc["excluded"] is not None:
        j = integer(doc["excluded"], 0, n)
        need(
            lam > 0
            and type(ends) is list
            and 1 <= len(ends) <= 192
            and all(type(i) is int for i in ends),
            "missing switch-budget witness",
        )
        cap = _gate_power(n, j, rate, delta, tv, lam, tuple(ends)) + lam * Fraction(job["alpha"])
        need(cap < 1 - Fraction(plan["miss"]), "unproved gate exclusion")
        floor = None if j == n else j + 1
    else:
        need(not lam and ends == [], "unpriced gate exclusion")
    local = proof["nominal_fresh_local_minimum"]
    enough = (
        0
        if not tv and local is not None and local <= n
        else job["shots"]
        if job["shots"] <= n
        else None
    )
    mix = doc["hybrid"]
    if mix is not None:
        need(
            mix["format"] == "blackout.hybrid/1" and "design" not in mix and mix["shots"] == n,
            "different mixed design",
        )
        upper = hybrid(dict(mix, design=plan))
        need(enough is None or upper["paired"] < enough, "unnecessary gate proof")
        enough = upper["paired"]
    for field, value in (("floor", floor), ("sufficient", enough)):
        need(type(doc[field]) is type(value) and doc[field] == value, "different gate result")
    need(enough is None or (floor is not None and floor <= enough), "incompatible gate bounds")
    width = len(job["pairs"])
    return dict(
        checked="gates",
        copies=n,
        full_readout_floor=floor,
        sufficient_readouts=enough,
        copy_cap_impossible=floor is None,
        minimum_gates_lower=None if floor is None else width * floor,
        sufficient_gates=None if enough is None else width * enough,
        gates_per_full_readout=width,
        tv=job["tv"],
        disagreement=plan["disagreement"],
    )


_HYBRID_GRID = 1 << 36


def _levels_table(levels, n, threshold, risk):
    need(type(levels) is list and 1 <= len(levels) <= 192, "missing conditional levels")
    cuts = []
    limits = []
    for pair in levels:
        need(type(pair) is list and len(pair) == 2, "level entry")
        cuts.append(integer(pair[0], 0, n))
        limits.append(integer(pair[1], 1024, _HYBRID_GRID - 1024))
    need(limits == sorted(limits), "nonmonotone conditional levels")
    _levels_paid(n, threshold, tuple(cuts), tuple(limits), risk)
    return tuple(zip(cuts, limits, strict=True))


@lru_cache(maxsize=128)
def _levels_paid(n, threshold, cuts, limits, risk):
    need(0 <= threshold < 1, "hybrid threshold")
    weights = _band_weights(n, (1 + threshold) / 2, list(cuts), True)
    amount = sum(w * t for w, t in zip(weights, limits, strict=True))
    need(amount <= risk * _HYBRID_GRID, "unpaid conditional levels")


def _conditional_sweep(k, p, levels, unit):
    # Enclose every conditional level in a single pass over the same
    # two count distributions. One unit of size 2^-96 covers the TV error.
    null = _rounded_masses(k, _HALF)
    alt = _rounded_masses(k, p)
    a, b = sum(null.values()), sum(alt.values())
    indices = sorted(null.keys() | alt.keys(), reverse=True)
    t = x = y = 0
    for _, ticks in levels:
        cap = Fraction(ticks, _HYBRID_GRID) - _MATCH_SLACK - Fraction(1, unit)
        budget = math.floor(a * cap)
        while x + null.get(indices[t], 0) <= budget:
            x += null.get(indices[t], 0)
            y += alt.get(indices[t], 0)
            t += 1
        j = indices[t]
        power = (y * null[j] + (budget - x) * alt.get(j, 0)) * unit // (b * null[j])
        yield max(0, power - 1)


@lru_cache(maxsize=128)
def _hybrid_power(local, paired, d, rate, tv, a, levels, starts):
    # Worst alternative. Each bin gets its smallest possible sign count.
    b = (d - 2 * tv - a) / (1 + a)
    c = (rate + a) / (1 + a)
    need(0 < b <= c <= 1, "unsupported hybrid power")
    need(
        starts
        and len(starts) <= 192
        and list(starts) == sorted(set(starts))
        and (starts[0] == 0 or c == 1)
        and all(0 <= k <= paired for k in starts),
        "missing hybrid disagreement counts",
    )
    denom = 1 << 96
    count = _band_weights(paired, c, [k - 1 for k in starts[1:]] + [paired], False)
    local_mass = _band_weights(local, (1 + d) / 2 - tv, [i for i, _ in levels], False)
    coefficients = [math.floor(w * denom) for w in local_mass]
    total = 0
    for k, w in zip(starts, count, strict=True):
        if w * denom < 1:
            continue
        powers = _conditional_sweep(k, (1 + b / c) / 2, levels, denom)
        total += math.floor(w * denom) * sum(x * y for x, y in zip(coefficients, powers, strict=True))
    empty = _tail_box(paired, b, 0)[1][1]
    return Fraction(total, denom**3) - empty - _MATCH_SLACK


def hybrid(doc):
    fields(doc, "format design shots paired levels starts gates cost_ceiling affordable")
    plan = doc["design"]
    need(plan["format"] == "blackout.joint/1" and "matched" in plan, "expected a matched design")
    joint(plan)
    base = plan["comparison"]
    q = base["question"]
    need(
        not q["approximation"]
        and not base["costs"]["measurements"]
        and plan["condition"] != "measured",
        "a hybrid quote requires a fresh exact comparison",
    )
    shots = integer(doc["shots"], 2, 10**6)
    paired = integer(doc["paired"], 1, shots - 1)
    local = shots - paired
    batch = plan["batch"]
    a = _matched_contract(batch)
    tv = Fraction(batch["tv"])
    levels = _levels_table(doc["levels"], local, a, Fraction(batch["alpha"]))
    d = Fraction(plan["gain"]) / (2 * abs(Fraction(q["terms"][0][1])))
    starts = doc["starts"]
    need(type(starts) is list and all(type(k) is int for k in starts), "invalid grid")
    power = _hybrid_power(
        local, paired, d, Fraction(plan["disagreement"]), tv, a, levels, tuple(starts)
    )
    need(power >= 1 - Fraction(plan["miss"]), "unjustified hybrid power")
    cost = shots + (min(2, local) + 1) * batch["calibration_shots"]
    gate_count = paired * len(batch["pairs"])
    affordable = shots <= plan["cap"] and cost <= base["costs"]["remaining"]
    need(
        integer(doc["gates"]) == gate_count
        and integer(doc["cost_ceiling"]) == cost
        and doc["affordable"] is affordable,
        "different hybrid budget",
    )
    return dict(
        checked="hybrid",
        paired=paired,
        local=local,
        gates=gate_count,
        affordable=affordable,
        cost_ceiling=cost,
        power_lower=rounded(power, False),
        false_positive=batch["alpha"],
    )


def _hybrid_contract(ticket, source, proof, index):
    fields(ticket, "format instrument allocation levels coin sampling design token")
    job = ticket["instrument"]
    signs = _joint_contract(job, source, proof, index, proposed=True)
    need(
        _matched_rule(job)
        and job["threshold"] == 0
        and index == 1
        and ticket["format"] == "blackout.hybrid-batch/1"
        and re.fullmatch("[0-9a-f]{64}", ticket["design"])
        and ticket["token"] == digest({k: v for k, v in ticket.items() if k != "token"}),
        "invalid hybrid instrument",
    )
    need(
        ticket["sampling"] == "independent"
        or ticket["sampling"] == "simulation"
        and proof["contract"]["origin"] == "simulation",
        "untrusted hybrid randomization",
    )
    integer(ticket["coin"], 0, _COINS**3 - 1)
    shape = ticket["allocation"]
    need(type(shape) is list and len(shape) == 2, "different hybrid allocation")
    n = integer(sum(integer(i) for i in shape), 1, 10**6 - job["shots"])
    _levels_table(ticket["levels"], n, _matched_contract(job), Fraction(job["alpha"]))
    return signs


class _HybridRecord:
    def __init__(self, doc, record, index, space):
        fields(record, "hybrid cells local floor shots lost calibration queries cap")
        ticket = record["hybrid"]
        job = ticket["instrument"]
        p, q, pq, phase = _hybrid_contract(ticket, doc["source"], doc["proof"], index)
        u, v = [x for _, x in job["terms"]]
        n = job["shots"]
        sizes = ticket["allocation"]
        jobs = 1 + sum(s > 0 for s in sizes)
        need(
            record["cap"] == record["shots"] == n + sum(sizes)
            and record["queries"] == jobs
            and record["calibration"] == jobs * job["calibration_shots"],
            "hybrid bill",
        )
        a, b, c, d = cells = [integer(x, 0, n) for x in record["cells"]]
        lost = integer(n - sum(cells), 0, n)
        hits = 0
        values = {pq: (n, lost, phase * (a - b - c + d))}
        for code, signed, w, size, row in zip(
            (p, q), (a + b - c - d, a - b + c - d), (u, v), sizes, record["local"], strict=True
        ):
            erased = integer(row[0], 0, size)
            remaining = size - erased
            z = integer(row[1], -remaining, remaining)
            need(len(row) == 2 and (remaining + z) % 2 == 0, "invalid local counts")
            hits += (remaining + (z if w > 0 else -z)) // 2
            values[code] = (n + size, lost + erased, signed + z)
        need(record["lost"] == lost + sum(r[0] for r in record["local"]), "hybrid erasures")
        level = next(t / _HYBRID_GRID for limit, t in ticket["levels"] if limit >= hits)
        winner = 2 * int(u < 0) + int(v < 0)
        low = num(record["floor"], -1, 1)
        _matched_outcome(
            dict(job, coin=ticket["coin"], alpha=level),
            n,
            cells[winner],
            cells[3 - winner],
            record["lost"],
            low,
        )
        self.values = {space.id[w]: t for w, t in values.items() if w in space.id}
        self.row = None
        if p in space.id and q in space.id:
            x = [0.0] * space.n
            x[space.id[p]], x[space.id[q]] = u, v
            scale = math.hypot(u, v)
            self.row = ([v / scale for v in x], low / scale, 1 / scale)

    def increment(self, index, parts):
        need(index in self.values and parts == [self.values[index][2]], "hybrid sign totals")
        return self.values.pop(index)

    def checked(self, space):
        need(self.row is None and not self.values, "missing hybrid evidence")


def _readout_limit(record):
    proof = record["proof"]
    q = record["question"]
    n = proof["wires"]
    endpoints = {}
    for row in proof["constraints"]:
        if row["kind"] == "parity":
            code = word(row["word"], n)
            lo, hi = endpoints.get(code, (-1, 1))
            endpoints[code] = max(lo, row["lower"]), min(hi, row["upper"])

    def largest(code, w):
        a, b = endpoints.get(code, (-1, 1))
        return max(Fraction(w) * Fraction(t) for t in (a, b))

    terms = [(word(k, n), w) for k, w in q["terms"]]
    cap = sum(largest(k, w) for k, w in terms)
    if len(terms) == 2:
        (p, x), (r, y) = terms
        product, phase = mul(p, r)
        axes = dict(p)
        if abs(x) == abs(y) and phase in (-1, 1) and any(i in axes and axes[i] != j for i, j in r):
            # For two commuting signs their sum is bounded above by
            # one plus their product, pointwise on the common eigenbasis.
            weight = int(phase.real) * (1 if (x > 0) == (y > 0) else -1)
            cap = min(cap, abs(Fraction(y)) * (1 + largest(product, weight)))
    return rounded(
        cap + Fraction(q["offset"]) - Fraction(q["margin"]) + Fraction(q["approximation"]), True
    )


def readout(doc):
    """Compare two verified fixed-cap bids. No inference from missing offers."""
    fields(doc, "format miss overhead entangler selected local joint ceiling status")
    local = doc["local"]
    need(
        local["format"] == "blackout.power/1" and local["status"] != "screen",
        "expected full product option",
    )
    left = power(local)
    question = local["comparison"]
    setup = Fraction(num(doc["overhead"], 0, 1e12))
    gate = Fraction(num(doc["entangler"], 0, 1e12))
    miss = Fraction(num(doc["miss"], 1e-12, 0.5))
    guard = (
        Fraction(question["proof"]["alpha"]) / 4 if question["costs"]["measurements"] else Fraction()
    )
    need(guard + Fraction(local["miss"]) <= miss, "archive uncertainty missing from power")
    bids = {}
    costs = {"local": None, "joint": None}
    jobs = {"local": None, "joint": None}
    if left["shots"] is not None:
        jobs["local"] = min(left["shots"], len(local["terms"]))
        cost = Fraction(left["cost_ceiling"]) + setup * jobs["local"]
        costs["local"] = rounded(cost, True)
        if left["affordable"]:
            bids["local"] = cost
    right = None
    other = doc["joint"]
    if other is not None:
        need(
            other["format"] == "blackout.joint/1"
            and "matched" in other
            and other["condition"] != "assumed"
            and local["allowed"] is None
            and digest(other["comparison"]) == digest(question)
            and other["cap"] == local["cap"]
            and other["batch"]["calibration_shots"] == local["calibration"]
            and other["gain"] == local["gain"]
            and other["miss"] == local["miss"],
            "different measurement objectives or devices",
        )
        right = joint(other)
        jobs["joint"] = 1
        cost = (
            (1 + gate * right["entanglers_per_copy"]) * right["joint_sufficient"]
            + setup
            + local["calibration"]
        )
        costs["joint"] = rounded(cost, True)
        if right["affordable"]:
            bids["joint"] = cost
    cap = _readout_limit(question)
    need(num(doc["ceiling"]) == cap, "different parity bound on the target")
    if cap < local["gain"]:
        bids.clear()
        status = "below_target"
    elif bids:
        status = "priced"
    else:
        status = "over_budget" if left["shots"] is not None or right else "unpriced"
    need(doc["status"] == status, "wrong readout verdict")
    chosen = min(bids, key=bids.get) if bids else None
    need(doc["selected"] == chosen, "wrong readout price or selection")
    return dict(
        checked="readout",
        status=status,
        ceiling=cap,
        selected=chosen,
        archive_allowance=float(guard),
        miss=doc["miss"],
        priced_costs=costs,
        maximum_jobs=jobs,
        local=left,
        joint=right,
        affordable=bool(bids),
    )


def syndrome(doc):
    """Enumerate correction rivals independently of the partition optimizer."""
    fields(doc, "format log decoder mix against bits status accuracy best lower upper")
    log = doc["log"]
    fields(log, "source counts lost alpha tv calibration_shots")
    need(type(log["source"]) is str and log["source"].strip(), "missing source")
    level = num(log["alpha"], 1e-12, 0.5)
    bias = num(log["tv"], 0, 1)
    cost = integer(log["calibration_shots"])
    raw, lost = log["counts"], log["lost"]
    need(len(raw) == len(lost) == 6, "six calibration labels required")
    totals = []
    for row, unseen in zip(raw, lost, strict=True):
        need(len(row) == 8, "syndrome histogram")
        n = integer(sum(integer(k) for k in row) + integer(unseen))
        totals.append(n)
        cost += n
    mix = vec(doc["mix"], 3)
    need(all(x >= 0 for x in mix) and abs(math.fsum(mix) - 1) < 1e-14, "invalid task mix")
    decoder = doc["decoder"]
    fields(decoder, "mode encoding actions")
    enc, act = decoder["encoding"], decoder["actions"]
    need(
        len(enc) == 4
        and 1 <= len(act) <= 4
        and sorted(set(integer(x, 0, 3) for x in enc)) == list(range(len(act))),
        "sender table",
    )
    mode = decoder["mode"]
    need(mode in ("frame", "readout"), "receiver constraint")
    for row in act:
        need(len(row) == 3 and all(integer(v, 0, 3) >= 0 for v in row), "bad response code")
        if mode == "frame":
            need(max(row) <= 1 and sum(row) % 2 == 0, "not a Pauli correction")
    messages = 1 << integer(doc["bits"], 0, 2)
    uncertainty = radius = 0.0
    # Scores indexed by syndrome, query, raw detector bit, true label.
    table = [[[[0.0, 0.0] for _ in range(2)] for _ in range(3)] for _ in range(4)]
    for i, w in enumerate(mix):
        if not w:
            continue
        a, b = totals[2 * i : 2 * i + 2]
        need(a and b, "missing requested axis")
        radius += w * min(2.0, (math.log(3 * 3**8 / level) * (a + b) / (2 * a * b)) ** 0.5 + 2 * bias)
        for truth in (0, 1):
            j = 2 * i + truth
            uncertainty += w * lost[j] / (2 * totals[j])
            for outcome, count in enumerate(raw[j]):
                table[outcome % 4][i][outcome // 4][truth] = w * count / (2 * totals[j])

    def hits(s, axes):
        score = 0.0
        for i, v in enumerate(axes):
            for bit in (0, 1):
                truth = bit ^ v if v <= 1 else v - 2
                score += table[s][i][bit][truth]
        return score

    value = math.fsum(hits(s, act[m]) for s, m in enumerate(enc))
    if doc["against"] == "frame":
        # Specify the physical frame directly for each of four syndromes,
        # keeping just those maps with a small enough image.
        gates = [(x, y, x ^ y) for x, y in itertools.product((0, 1), repeat=2)]
        scores = [[hits(s, g) for g in gates] for s in range(4)]
        opt = max(
            sum(scores[s][v] for s, v in enumerate(mapping))
            for mapping in itertools.product(range(4), repeat=4)
            if len(set(mapping)) <= messages
        )
    else:
        need(doc["against"] == "readout", "unknown competitor")

        # For a fixed encoder use the more likely label for every available
        # message, query and detector bit. Enumerate every labelled encoder.
        def optimum(mapping):
            total = 0.0
            for msg in set(mapping):
                cols = [table[s] for s, v in enumerate(mapping) if v == msg]
                for i, bit in itertools.product(range(3), range(2)):
                    total += max(sum(column[i][bit][y] for column in cols) for y in (0, 1))
            return total

        opt = max(optimum(v) for v in itertools.product(range(messages), repeat=4))
    for name, x in (("accuracy", value), ("best", opt)):
        a, b = vec(doc[name], 2)
        same(a, x, 1e-12)
        same(b, x + uncertainty, 1e-12)
    lo, hi = num(doc["lower"], -1, 1), num(doc["upper"], -1, 1)
    need(
        lo <= max(-1.0, value - opt - uncertainty - radius)
        and hi >= min(1.0, value - opt + uncertainty + radius),
        "unsafe syndrome interval",
    )
    outcome = "better" if lo > 0 else "worse" if hi < 0 else "unresolved"
    need(doc["status"] == outcome, "wrong decoder decision")
    return dict(
        checked="syndrome",
        decision=outcome,
        against=doc["against"],
        candidate_bits=(len(act) - 1).bit_length(),
        rival_bits=doc["bits"],
        mix=mix,
        unused_axes=[axis for axis, w in zip("XYZ", mix, strict=True) if not w],
        cost=cost,
        interval=[lo, hi],
        messages=len(act),
    )


def _bloch(angles):
    """Propagate each coordinate through the three executable rotations."""

    def walk(x, y, z):
        for j, t in enumerate(angles):
            c, s = math.cos(t), math.sin(t)
            if j == 1:
                x, z = c * x + s * z, c * z - s * x
            else:
                x, y = c * x - s * y, s * x + c * y
        return x, y, z

    return [
        list(r) for r in zip(*(walk(*(float(i == j) for i in range(3))) for j in range(3)), strict=True)
    ]


def _small_eigen(u):
    """Independent 4 by 4 Jacobi diagonalization."""
    for _ in range(96):
        i, j = max(itertools.combinations(range(4), 2), key=lambda pair: abs(u[pair[0]][pair[1]]))
        if abs(u[i][j]) < 1e-15:
            break
        t = 0.5 * math.atan2(2 * u[i][j], u[i][i] - u[j][j])
        c, s = math.cos(t), math.sin(t)
        for k in range(4):
            x, y = u[k][i], u[k][j]
            u[k][i], u[k][j] = c * x + s * y, c * y - s * x
        for k in range(4):
            x, y = u[i][k], u[j][k]
            u[i][k], u[j][k] = c * x + s * y, c * y - s * x
    need(
        max(abs(u[i][j]) for i in range(4) for j in range(4) if i != j) < 1e-12,
        "unresolved rotation spectrum",
    )
    return sorted((u[i][i] for i in range(4)), reverse=True)


def _symmetry(a, mode):
    if mode == "unital":
        return a
    if mode == "isotropic":
        t = sum(a[4 * j] for j in range(3)) / 3
        return [t, 0, 0, 0, t, 0, 0, 0, t]
    if mode == "pauli":
        return [x if i % 4 == 0 else 0 for i, x in enumerate(a)]
    need(mode == "axial", "unknown channel family")
    c = (a[0] + a[4]) / 2
    s = (a[3] - a[1]) / 2
    return [c, -s, 0, s, c, 0, 0, 0, a[8]]


def _branch_ceiling(z, mode, limit):
    # Polarize the homogeneous quadratic rotation map on ten test vectors.
    def support(a, b, c, d):
        rotation = [
            a * a + b * b - c * c - d * d,
            2 * (b * c - a * d),
            2 * (b * d + a * c),
            2 * (b * c + a * d),
            a * a - b * b + c * c - d * d,
            2 * (c * d - a * b),
            2 * (b * d - a * c),
            2 * (c * d + a * b),
            a * a - b * b - c * c + d * d,
        ]
        return (a * a + b * b + c * c + d * d + dot(rotation, target)) / 4

    target = _symmetry(z, mode)
    h = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        h[i][i] = support(*(int(k == i) for k in range(4)))
    for i, j in itertools.combinations(range(4), 2):
        v = support(*(int(k in (i, j)) for k in range(4)))
        h[i][j] = h[j][i] = (v - h[i][i] - h[j][j]) / 2
    spectrum = _small_eigen(h)[:limit]
    values = []
    for size in range(1, limit + 1):
        active = spectrum[:size]
        w = [x + (1 - sum(active)) / size for x in active]
        if min(w) >= -1e-12:
            values.append((2 - 4 * dot(w, w) + 8 * dot(w, active) - 2 * sum(z[::4])) / 9)
    return max(values)


@lru_cache(maxsize=2048)
def _count_floor(k, n, budget):
    """Independent inversion on integer totals, including very large archives."""
    if k == 0:
        return 0.0
    with localcontext() as ctx:
        ctx.prec = 48
        if k == n:
            return float((-Decimal(budget) / n).exp())
        p = Decimal(k) / n
        boundary = Decimal(budget)
        top = k * p.ln() + (n - k) * (1 - p).ln()
        a, b = Decimal(0), p
        for _ in range(68):
            z = (a + b) / 2
            cost = top - k * z.ln() - (n - k) * (1 - z).ln()
            if cost > boundary:
                a = z
            else:
                b = z
        return float(a)


def _process_plane(plane, counts, level, direction):
    """Bound a linear contrast on a log-likelihood sublevel set via a tangent."""
    t, location = plane
    point = vec(location, 9)
    need(all(1e-12 < v < 1 - 1e-12 for v in point), "invalid plane")
    with localcontext() as ctx:
        ctx.prec = 60
        tau = Decimal(num(t, 0, 1e8))
        constant = tau * (Decimal(level) / 2).ln()
        negative = Decimal(0)
        for j, (weight, value) in enumerate(zip(direction, point, strict=True)):
            x = "XYZ"[j % 3]
            a, b, gone = counts[x + "0"][j // 3]
            no, yes, lost = counts[x + "1"][j // 3]
            need(not lost, "erased validation sign")
            forecast = (Decimal(a) + Decimal(gone + 1) / 2) / (a + b + gone + 1)
            z = Decimal(value)
            log_ratio = yes * (forecast.ln() - z.ln()) + no * ((1 - forecast).ln() - (1 - z).ln())
            # Stable log-sum-exp and logistic slope. Both tails are negligible
            # at this precision, even after multiplying by the largest job.
            if log_ratio > 200:
                log_mix, fraction = log_ratio, Decimal(1)
            elif log_ratio < -200:
                log_mix, fraction = Decimal(0), Decimal(0)
            else:
                factor = log_ratio.exp()
                log_mix, fraction = (1 + factor).ln(), factor / (1 + factor)
            slope = fraction * ((no + yes) * z - yes) / (z * (1 - z))
            constant += tau * (log_mix - Decimal(2).ln() - slope * z)
            negative += min(Decimal(0), Decimal(weight) + tau * slope)
        return float(constant + negative)


def process(doc):
    fields(
        doc,
        "format log train validation rank family robust dual optimum_upper model mse empirical lower upper status reference planes",
    )
    log = doc["log"]
    fields(log, "source alpha bias calibration_shots counts predictive")
    need(type(log["source"]) is str and log["source"].strip(), "missing process source")
    need(type(log["predictive"]) is bool, "invalid protocol")
    budget = math.log((72 if log["predictive"] else 36) / num(log["alpha"], 1e-12, 0.5))
    drift = num(log["bias"], 0, 2)
    calibration = integer(log["calibration_shots"], 0, 10**12)
    counts = log["counts"]
    valid = {x + str(y) for x in "XYZ" for y in range(2)}
    need(type(counts) is dict and set(counts) <= valid, "unknown probes")
    sample = {}
    points = {}
    for name, table in counts.items():
        need(type(table) is list and len(table) == 3, "incomplete XYZ readout")
        sample[name] = 0
        sign = 1 if name[1] == "0" else -1
        cells = []
        for row in table:
            need(type(row) is list, "counts row")
            plus, minus, erased = [integer(x) for x in row]
            n = integer(plus + minus + erased, 1, 10**12)
            sample[name] += n
            if sign < 0:
                plus, minus = minus, plus
            lo = max(-1, 2 * _count_floor(plus, n, budget) - 1 - drift)
            hi = min(1, 1 - 2 * _count_floor(minus, n, budget) + drift)
            cells.append(((plus - minus) / n, lo, hi))
        points[name] = cells

    def response(names):
        need(
            type(names) is list and len(names) == len(set(names)) and set(names) <= set(points),
            "missing probes",
        )
        matrix = []
        for j in range(3):
            for x in "XYZ":
                group = [points[k][j] for k in names if k[0] == x]
                need(group, "unmeasured input axis")
                matrix.append([sum(v) / len(v) for v in zip(*group, strict=True)])
        return list(zip(*matrix, strict=True))

    def gain(low, high, ref=(1, 0, 0, 0, 1, 0, 0, 0, 1), extreme=min):
        val = dot(ref, ref) - dot(model, model)
        for k, m in enumerate(model):
            d = 2 * (m - ref[k])
            val += extreme(d * low[k], d * high[k])
        return val / 9

    data = doc["model"]
    fields(data, "weights angles circuits")
    mode = doc["family"]
    rank = integer(doc["rank"], 1, 4)
    need(type(doc["robust"]) is bool and (mode == "unital" or rank == 4), "wrong rank restriction")
    need(0 < len(data["weights"]) <= rank, "branch cap exceeded")
    model = [0.0] * 9
    for p, angles, circuit in zip(data["weights"], data["angles"], data["circuits"], strict=True):
        need(num(p, 0, 1) > 0, "invalid mixture")
        theta = vec(angles, 3)
        need(max(map(abs, theta)) <= 1e5, "angle out of range")
        expected = dict(
            format="blackout.circuit/2",
            wires=1,
            ops=[["rot", w, t] for w, t in zip(("Z0", "Y0", "Z0"), theta, strict=True)],
        )
        need(digest(circuit) == digest(expected), "different channel circuit")
        for j, x in enumerate(itertools.chain.from_iterable(_bloch(theta))):
            model[j] += p * x
    same(sum(data["weights"]), 1.0, 1e-12)
    need(
        all(abs(a - b) < 1e-11 for a, b in zip(model, _symmetry(model, mode), strict=True)),
        "channel constraint",
    )
    empirical, lo, hi = response(doc["train"])
    if not doc["robust"]:
        lo = hi = empirical
    dual = doc["dual"]
    need(len(dual) == 3, "dual rows")
    z = list(itertools.chain.from_iterable(vec(row, 3) for row in dual))
    need(
        all(a - 2e-12 <= v <= b + 2e-12 for a, v, b in zip(lo, z, hi, strict=True)),
        "infeasible response witness",
    )
    upper = num(doc["optimum_upper"])
    need(
        _branch_ceiling(z, mode, rank) <= upper + 1e-11 and gain(lo, hi) <= upper + 1e-11,
        "unproved channel ceiling",
    )
    gap = max(0.0, upper - gain(lo, hi))
    y, lo, hi = response(doc["validation"])
    same(doc["mse"], sum((u - v) ** 2 for u, v in zip(model, y, strict=True)) / 9, 1e-11)
    reference = doc["reference"]
    need(type(reference) is list and len(reference) == 3, "invalid reference")
    ref = list(itertools.chain.from_iterable(vec(row, 3) for row in reference))
    need(max(map(abs, ref)) <= 1 + 1e-10, "unbounded reference")
    same(doc["empirical"], gain(y, y, ref), 1e-11)
    left, right = num(doc["lower"]), num(doc["upper"])
    bl = gain(lo, hi, ref)
    bh = gain(lo, hi, ref, max)
    lower, upper = bl, bh
    pred = doc["planes"]
    need(type(pred) is list and len(pred) in (0, 2), "need two dual planes")
    if pred:
        need(
            log["predictive"] and set(doc["validation"]) == {"X1", "Y1", "Z1"} and set(counts) == valid,
            "unpaid predictive split",
        )
        direction = [4 * (x - y) / 9 for x, y in zip(model, ref, strict=True)]
        base = (dot(ref, ref) - dot(model, model)) / 9 - sum(direction) / 2
        loss = drift * sum(map(abs, direction)) / 2
        lower = max(lower, base - loss + _process_plane(pred[0], counts, log["alpha"], direction))
        upper = min(
            upper, base + loss - _process_plane(pred[1], counts, log["alpha"], [-v for v in direction])
        )
    need(left <= lower - 5e-11 and right >= upper + 5e-11, "unpaid process gain")
    verdict = (
        "conflict" if left > right else "better" if left > 0 else "worse" if right < 0 else "unresolved"
    )
    need(doc["status"] == verdict, "wrong channel verdict")
    return dict(
        checked="process",
        box=[bl - 1e-10, bh + 1e-10],
        predictive=bool(pred),
        reference=reference,
        decision=verdict,
        interval=[left, right],
        branches=len(data["weights"]),
        fitting_gap=gap,
        train=doc["train"],
        validation=doc["validation"],
        disjoint=set(doc["train"]).isdisjoint(doc["validation"]),
        cost=sum(sample.values()) + calibration,
    )


def check(doc):
    if doc["format"] == "blackout.hybrid/1":
        result = hybrid(doc)
    elif doc["format"] == "blackout.gates/1":
        result = gates(doc)
    elif doc["format"] == "blackout.readout/1":
        result = readout(doc)
    elif doc["format"] == "blackout.process/1":
        result = process(doc)
    elif doc["format"] == "blackout.schedule/1":
        result = schedule(doc)
    elif doc["format"] == "blackout.syndrome/1":
        result = syndrome(doc)
    elif doc["format"] == "blackout.joint/1":
        result = joint(doc)
    elif doc["format"] == "blackout.allocation/1":
        result = allocation(doc)
    elif doc["format"] == "blackout.envelope/1":
        result = envelope(doc)
    elif doc["format"] == "blackout.power/1":
        result = power(doc)
    elif doc["format"] == "blackout.access/1":
        result = access(doc)
    elif doc["format"] == "blackout.receiver/1":
        result = receiver(doc)
    elif doc["format"] == "blackout.alignment/1":
        result = alignment(doc)
    elif doc["format"] == "blackout.budget/2":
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
