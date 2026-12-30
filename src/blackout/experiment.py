"""A local Pauli experiment with an explicit query, score and acquisition price."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from fractions import Fraction
from itertools import product

import numpy as np

from ._algebra import PauliSpace, independent
from ._confidence import parity_interval, score_interval
from ._io import fingerprint, label, real, strict, whole
from ._region import Region
from .circuits import IDENTITY, locals_of, measurement, parse, word_name
from .propagation import Change
from .shadows import Coverage


def outward(value, up):
    """Convert a rational to a double, enclosing the true value."""
    x = float(value)
    if (up and x < value) or (not up and x > value):
        return math.nextafter(x, math.inf if up else -math.inf)
    return x


def score_bounds(terms, wires):
    """Extrema of a compatible score using exact dyadic sums.

    All requested terms belong to one product basis. Their products
    have positive phase. Enumerate the character table by binary XOR.
    """
    from ._algebra import _xor

    ids = {IDENTITY: 0}
    weights = {}
    for w, x in terms:
        p = parse(w, wires)
        if p not in ids:
            index = len(ids)
            if index >= 1024:
                raise ValueError("Score has too many independent terms")
            for u, j in tuple(ids.items()):
                ids[_xor(u, p)] = index + j
        weights[ids[p]] = Fraction(x)
    values = [weights.get(i, Fraction()) for i in range(len(ids))]
    step = 1
    while step < len(ids):
        for i in range(0, len(ids), 2 * step):
            for k in range(i, i + step):
                a, b = values[k], values[k + step]
                values[k], values[k + step] = a + b, a - b
        step *= 2
    return outward(min(values), False), outward(max(values), True)


def _mask(word):
    return word[0] | word[1]


def _matched(code, basis):
    return all(basis[i] == "XYZ".index(x) for i, x in locals_of(code))


def _histogram(counts, width, n, lost):
    if type(counts) is not dict:
        raise ValueError("Supply one count mapping with highest wire first")
    for bits, times in counts.items():
        if type(bits) is not str or len(bits) != width or set(bits) - set("01"):
            raise ValueError("Expected a single binary register, highest wire first")
        whole(times, "occurrences")
    if sum(counts.values()) + whole(lost, "lost") != n:
        raise ValueError("Counts plus losses must match the entire scheduled batch")
    return dict(counts)


@dataclass(frozen=True)
class Batch:
    """A single basis, with a score committed before seeing the return."""

    source: str
    ledger: str
    round: int
    basis: tuple[int, ...]
    shots: int
    calibration_shots: int
    tv: float
    alpha: float
    terms: tuple[tuple[str, float], ...]
    minimum: float
    maximum: float
    query: str
    directions: tuple[tuple[float, ...], tuple[float, ...]]

    @property
    def token(self):
        return fingerprint(asdict(self))

    @property
    def cost(self):
        return self.shots + self.calibration_shots

    def circuit(self):
        return measurement(self.basis)

    def qasm(self):
        return self.circuit().qasm()

    def dump(self):
        import json

        return json.loads(json.dumps({**asdict(self), "token": self.token}, allow_nan=False))

    def reply(self, counts, *, job, lost=0):
        return dict(
            format="blackout.counts/2",
            token=self.token,
            source=self.source,
            job=label(job, "job"),
            lost=lost,
            counts=_histogram(counts, len(self.basis), self.shots, lost),
        )

    def reply_parity(self, plus, minus, *, job, lost=0):
        """Use an aggregated record only when a single parity suffices."""
        if len(self.terms) != 1:
            raise ValueError("This score needs the joint histogram")
        if whole(plus, "plus") + whole(minus, "minus") + whole(lost, "lost") != self.shots:
            raise ValueError("Count every scheduled shot")
        return dict(
            format="blackout.parity-return/2",
            token=self.token,
            source=self.source,
            job=label(job, "job"),
            lost=lost,
            counts=[plus, minus],
        )

    @classmethod
    def from_dict(cls, doc, wires):
        strict(doc, {"token", *cls.__dataclass_fields__})
        basis = tuple(doc["basis"])
        if len(basis) != wires or any(type(k) is not int or k not in (0, 1, 2) for k in basis):
            raise ValueError("Incorrect measurement basis")
        terms = tuple((name, real(val, "coefficient")) for name, val in doc["terms"])
        p = PauliSpace([w for w, _ in terms], wires, max_rank=10)
        if (
            not terms
            or len(set(w for w, _ in terms)) != len(terms)
            or not all(_matched(code, basis) for code in p.codes)
        ):
            raise ValueError("Score is not observable in this basis")
        for name, _ in terms:
            code = parse(name, wires)
            if code == IDENTITY or word_name(code) != name:
                raise ValueError("Noncanonical score")
        obj = cls(
            label(doc["source"]),
            label(doc["ledger"]),
            whole(doc["round"], "round", 1),
            basis,
            whole(doc["shots"], "shots", 1, 10**9),
            whole(doc["calibration_shots"]),
            real(doc["tv"], "TV", 0.0, 1.0),
            real(doc["alpha"], "score failure probability", 1.0e-100, 0.5),
            terms,
            real(doc["minimum"]),
            real(doc["maximum"]),
            label(doc["query"]),
            tuple(tuple(real(x, "direction") for x in row) for row in doc["directions"]),
        )
        if (
            len(obj.directions) != 2
            or len(obj.directions[0]) != len(obj.directions[1])
            or doc["token"] != obj.token
            or obj.maximum <= obj.minimum
            or (obj.minimum, obj.maximum) != score_bounds(terms, wires)
        ):
            raise ValueError("Invalid score range or token")
        return obj


class Return:
    def __init__(self, batch, answer):
        strict(answer, "format token source job lost counts".split())
        self.batch = batch
        if answer["format"] == "blackout.parity-return/2":
            plus, minus = answer["counts"]
            self.answer = batch.reply_parity(plus, minus, job=answer["job"], lost=answer["lost"])
            self.bits = None
        else:
            self.answer = batch.reply(answer["counts"], job=answer["job"], lost=answer["lost"])
            self.bits = tuple((int(k, 2), n) for k, n in self.answer["counts"].items() if n)
        if fingerprint(self.answer) != fingerprint(answer):
            raise ValueError("Wrong source, request token, or receipt")
        if (batch.minimum, batch.maximum) != score_bounds(batch.terms, len(batch.basis)):
            raise ValueError("Committed range differs from attainable scores")
        self.score = sum(
            Fraction(x) * self.parity(parse(w, len(batch.basis))).signed for w, x in batch.terms
        )
        self.interval = score_interval(
            self.score, batch.shots, answer["lost"], batch.minimum, batch.maximum, batch.alpha, batch.tv
        )

    def dump(self):
        return dict(batch=self.batch.dump(), reply=self.answer)

    def parity(self, word):
        if not _matched(word, self.batch.basis):
            return Coverage(0, 0, 0)
        if self.bits is None:
            if word_name(word) != self.batch.terms[0][0]:
                return Coverage(0, 0, 0)
            plus, minus = self.answer["counts"]
            return Coverage(self.batch.shots, self.answer["lost"], plus - minus)
        mask = _mask(word)
        signed = sum(n * (1 - 2 * ((mask & v).bit_count() & 1)) for v, n in self.bits)
        return Coverage(self.batch.shots, self.answer["lost"], signed)


@dataclass(frozen=True)
class Question:
    terms: tuple[tuple[str, float], ...]
    offset: float
    approximation: float
    anchors: tuple[str, ...]
    margin: float

    @classmethod
    def make(cls, query, wires, anchors, margin):
        if isinstance(query, dict):
            query = Change(0.0, tuple(query), np.array(list(query.values()), dtype=float))
        if not isinstance(query, Change) or len(query.coefficients) != 1:
            raise ValueError("Use a single-source Change or a word-to-coefficient mapping")
        offset = Fraction(float(query.offset))
        terms = {}
        for w, v in zip(query.words, query.coefficients[0], strict=True):
            p = parse(w, wires)
            if p == IDENTITY:
                offset += Fraction(float(v))
            elif v:
                name = word_name(p)
                terms[name] = terms.get(name, Fraction()) + Fraction(float(v))
        # Exact aggregation before conversion avoids an order-dependent
        # false cancellation. Include lost rounding in the error budget.
        out = tuple((w, real(float(v))) for w, v in terms.items() if v)
        error = abs(offset - float_as_fraction(offset)) + sum(
            abs(terms[w] - Fraction(v)) for w, v in out
        )
        if isinstance(anchors, str):
            anchors = (anchors,)
        anchors = tuple(dict.fromkeys(word_name(parse(w, wires)) for w in anchors))
        return cls(
            out,
            real(float(offset)),
            real(float(query.approximation) + float(error), "approximation", 0.0),
            anchors,
            real(margin, "margin"),
        )

    @classmethod
    def from_dict(cls, data, wires):
        strict(data, cls.__dataclass_fields__)
        words = [w for w, v in data["terms"]]
        vals = [v for w, v in data["terms"]]
        change = Change(data["offset"], words, vals, data["approximation"])
        obj = cls.make(change, wires, data["anchors"], data["margin"])
        if fingerprint(data) != fingerprint(asdict(obj)):
            raise ValueError("Invalid query")
        return obj

    @property
    def digest(self):
        return fingerprint(asdict(self))


def float_as_fraction(x):
    return Fraction(float(x))


class Evidence:
    def __init__(self, log, returns, alpha, tv):
        self.tv = tv
        self.log = log
        self.returns = tuple(returns)
        self.alpha = alpha

    def _moments(self, code):
        v = self.log.coverage(word_name(code))
        n, signed, lost = v.matches, v.signed, v.lost
        weight = _mask(code).bit_count()

        def summarize(bias):
            lo, hi = parity_interval(self.log.wires, weight, n, signed, lost, bias, self.alpha / 4)
            return dict(
                word=word_name(code), matches=n, signed=signed, lost=lost, bias=bias, lower=lo, upper=hi
            )

        yield 0, summarize(self.log.bias_bound)
        for t, row in enumerate(self.returns, 1):
            v = row.parity(code)
            if v.matches:
                n += v.matches
                signed += v.signed
                lost += v.lost
                yield t, summarize(max(self.log.bias_bound, 2 * self.tv))

    def word(self, code):
        return list(self._moments(code))[-1][1]

    def suggest(self, terms, maximum):
        """Add measured directions that constrain an unmeasured support.

        Search alternate axes on one- and two-site words. On longer strings
        try uniform-axis checks. Rank caps control computational cost only.
        """
        active = [parse(w, self.log.wires) for w, _ in terms]
        core = list(independent(active, self.log.wires))
        maximum = min(maximum, max(len(core) + 2, 4))
        if len(core) >= maximum:
            return ()
        choices = {}
        for p in active:
            base = self.word(p)
            if base["matches"] and base["upper"] - base["lower"] < 0.4:
                continue
            sites = [j for j, _ in locals_of(p)]
            labels = (
                product("XYZ", repeat=len(sites))
                if len(sites) <= 2
                else (a * len(sites) for a in "XYZ")
            )
            for letters in labels:
                w = " ".join(f"{a}{i}" for a, i in zip(letters, sites, strict=True))
                q = parse(w, self.log.wires)
                if q in active or q in choices:
                    continue
                row = self.word(q)
                if row["matches"]:
                    choices[q] = row["upper"] - row["lower"]
        extra = []
        for p in sorted(choices, key=choices.get):
            if len(list(independent([*core, p], self.log.wires))) > len(core):
                extra.append(word_name(p))
                core.append(p)
                if len(core) == maximum:
                    break
        return tuple(extra)

    def region(self, space):
        a, intervals, proof = [], [], []
        # Keep every prefix constraint. Append the score before updating
        # individual terms so a pending witness is reusable after a restart.
        stages = [[] for _ in range(len(self.returns) + 1)]
        words = []
        for i, code in enumerate(space.codes):
            for t, row in self._moments(code):
                if row["matches"]:
                    stages[t].append((i, row))
            words.append(row)

        def parity_rows(t):
            for i, row in stages[t]:
                x = np.zeros(space.size)
                x[i] = 1.0
                a.append(x)
                intervals.append([row["lower"], row["upper"]])
                proof.append(dict(kind="parity", round=t, **row))

        parity_rows(0)
        for t, row in enumerate(self.returns, 1):
            x = np.zeros(space.size)
            for w, coef in row.batch.terms:
                code = parse(w, space.wires)
                if code not in space.position:
                    break
                x[space.position[code]] = coef
            else:
                size = math.hypot(*x)
                if size:
                    a.append(x / size)
                    intervals.append([v / size for v in row.interval])
                    proof.append(
                        dict(
                            kind="score",
                            batch=row.batch.dump(),
                            signed=[
                                row.parity(parse(w, space.wires)).signed for w, _ in row.batch.terms
                            ],
                            lost=row.answer["lost"],
                        )
                    )
            parity_rows(t)
        region = Region(space, a, [v[0] for v in intervals], [v[1] for v in intervals])
        return region, words, proof


def coefficients(question, space):
    h = np.zeros(space.size)
    for w, x in question.terms:
        h[space.position[parse(w, space.wires)]] = x
    return h
