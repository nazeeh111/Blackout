"""A local Pauli experiment with an explicit query, score and acquisition price."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import cached_property
from itertools import product

import numpy as np

from ._algebra import independent
from ._confidence import parity_interval, score_interval
from ._io import fingerprint, label, real, strict, whole
from ._region import Region
from ._register import components, split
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
    coefficients = dict(terms)
    if len(coefficients) != len(terms):
        raise ValueError("Repeated score term")
    low = high = Fraction()
    for block in split(coefficients, wires, 10):
        a, b = _score_range(((w, coefficients[w]) for w in block), wires)
        low += a
        high += b
    return outward(low, False), outward(high, True)


def _score_range(terms, wires):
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
    return min(values), max(values)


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
    stopping: tuple[float, float] | None = None
    stake: float | None = None

    @property
    def wires(self):
        return len(self.basis)

    def _fields(self):
        doc = asdict(self)
        if self.stake is None:
            del doc["stake"]
        if self.stopping is None:
            del doc["stopping"]  # preserve v2.0 commitments exactly
        return doc

    @cached_property
    def token(self):
        return fingerprint(self._fields())

    @property
    def fixed_alpha(self):
        if self.stake is not None:
            return 0.0
        return self.alpha if self.stopping is None else self.alpha / 2

    def stream(self, *, chunk=64, width=None):
        from .stream import Stream

        return Stream(self, chunk=chunk, width=width)

    def collect(self, acquire, *, chunk=64, width=None, directory=None, stop=None):
        from .stream import collect

        return collect(self, acquire, chunk=chunk, width=width, directory=directory, stop=stop)

    @property
    def cost(self):
        return self.shots + self.calibration_shots

    def circuit(self):
        return measurement(self.basis)

    def qasm(self):
        return self.circuit().qasm()

    def dump(self):
        import json

        return json.loads(json.dumps({**self._fields(), "token": self.token}, allow_nan=False))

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
        fields = {"token", *cls.__dataclass_fields__}
        stopping = None
        stake = None
        if "stake" not in doc:
            fields.remove("stake")
        else:
            stake = real(doc["stake"], "bet fraction", 1e-12, 1.0)
            if "stopping" not in doc:
                raise ValueError("One-sided tests require sequential collection")
        if "stopping" not in doc:
            fields.remove("stopping")
        else:
            x, y = doc["stopping"]
            stopping = (real(x), real(y))
            if x > y:
                raise ValueError("Invalid residual bounds")
        strict(doc, fields)
        basis = tuple(doc["basis"])
        if len(basis) != wires or any(type(k) is not int or k not in (0, 1, 2) for k in basis):
            raise ValueError("Incorrect measurement basis")
        terms = tuple((name, real(val, "coefficient")) for name, val in doc["terms"])
        if (
            not terms
            or len(set(w for w, _ in terms)) != len(terms)
            or not all(x and _matched(parse(w, wires), basis) for w, x in terms)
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
            stopping,
            stake,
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
        self.batch = batch
        self._parities = {}
        self.attempts = batch.shots
        self.bits = None
        stream = answer["format"] == "blackout.stream-return/1"
        if not stream:
            strict(answer, "format token source job lost counts".split())
            self.jobs = (answer["job"],)
        if stream:
            from .stream import receipt

            self.answer, counts, self.attempts = receipt(batch, answer["parts"])
            self.jobs = tuple(row["job"] for row in self.answer["parts"])
            self.bits = tuple((int(k, 2), n) for k, n in counts.items() if n)
        elif answer["format"] == "blackout.parity-return/2":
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
        self.sequential = {}
        if batch.stopping is not None:
            from ._betting import bounds, patterns

            hist = patterns(batch, self.bits, self.answer.get("counts"))
            self.interval, bets = bounds(batch, hist, self.score, self.attempts, answer["lost"])
            self.sequential = dict(attempts=self.attempts, patterns=hist, bets=bets)
        else:
            self.interval = score_interval(
                self.score,
                batch.shots,
                answer["lost"],
                batch.minimum,
                batch.maximum,
                batch.alpha,
                batch.tv,
            )

    def dump(self):
        return dict(batch=self.batch.dump(), reply=self.answer)

    @cached_property
    def _packed(self):
        if len(self.batch.basis) <= 64 and len(self.bits) >= 128 and hasattr(np, "bitwise_count"):
            return np.asarray(self.bits, dtype=np.uint64).T.copy()
        return None

    def parity(self, word):
        if not _matched(word, self.batch.basis):
            return Coverage(0, 0, 0)
        if self.bits is None:
            if word_name(word) != self.batch.terms[0][0]:
                return Coverage(0, 0, 0)
            plus, minus = self.answer["counts"]
            return Coverage(self.attempts, self.answer["lost"], plus - minus)
        mask = _mask(word)
        if mask not in self._parities:
            if self._packed is not None:
                outcomes, counts = self._packed
                odd = np.bitwise_count(outcomes & np.uint64(mask)) & 1
                signed = self.attempts - self.answer["lost"] - 2 * int(counts @ odd)
            else:
                signed = sum(n * (1 - 2 * ((mask & v).bit_count() & 1)) for v, n in self.bits)
            self._parities[mask] = Coverage(self.attempts, self.answer["lost"], signed)
        return self._parities[mask]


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
            real(outward(Fraction(float(query.approximation)) + error, True), "approximation", 0.0),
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
    def __init__(self, log, returns, alpha, tv, readings=()):
        self.readings = readings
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
                item = summarize(max(self.log.bias_bound, 2 * self.tv))
                if hasattr(row, "increments"):
                    item["parts"] = row.increments(code)
                yield t, item

    def word(self, code):
        return list(self._moments(code))[-1][1]

    def suggest(self, terms, maximum):
        """Add measured directions that constrain an unmeasured support.

        Search alternate axes on one- and two-site words. On longer strings
        try uniform-axis checks. Rank caps control computational cost only.
        """
        # Allocate the cap to each disconnected support before deciding
        # whether the resulting closure fits as a whole. Otherwise only
        # the first few terms in a wide sum get measured anchors.
        parts = components([w for w, _ in terms], self.log.wires)
        if len(parts) > 1:
            return tuple(w for group in parts for w in self.suggest([(p, 1.0) for p in group], maximum))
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

    def observations(self, space):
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
        for reading in self.readings:
            if not reading.terms:
                continue
            x = np.zeros(space.size)
            for w, v in reading.terms:
                code = parse(w, space.wires)
                if code not in space.position:
                    break
                x[space.position[code]] = v
            else:
                scale = math.hypot(*x)
                a.append(x / scale)
                intervals.append([v / scale for v in reading.interval])
                proof.append(dict(kind="locked", index=reading.index))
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
                        dict(kind="trial", round=t)
                        if hasattr(row, "increments")
                        else dict(
                            kind="score",
                            batch=row.batch.dump(),
                            signed=[
                                row.parity(parse(w, space.wires)).signed for w, _ in row.batch.terms
                            ],
                            lost=row.answer["lost"],
                            **row.sequential,
                        )
                    )
            parity_rows(t)
        return a, intervals, words, proof

    def region(self, space):
        a, intervals, words, proof = self.observations(space)
        region = Region(space, a, [v[0] for v in intervals], [v[1] for v in intervals])
        return region, words, proof


def coefficients(question, space):
    h = np.zeros(space.size)
    for w, x in question.terms:
        h[space.position[parse(w, space.wires)]] = x
    return h
