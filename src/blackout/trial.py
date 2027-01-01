"""Execute one fixed randomized test, preserving every returned histogram."""

from __future__ import annotations

import bisect
import math
import random
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import cached_property

import numpy as np

from ._binomial import COINS, LIMIT, confidence
from ._io import fingerprint, label, real, strict, whole
from ._receipts import JobJournal
from .circuits import measurement, parse, word_name
from .experiment import _histogram, _mask, _matched, outward
from .shadows import Coverage


@dataclass(frozen=True)
class PowerJob:
    """One setting in a preassigned multinomial experiment."""

    parent: str
    index: int
    source: str
    basis: tuple
    shots: int
    calibration_shots: int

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
        return {**asdict(self), "token": self.token, "basis": list(self.basis)}

    def reply(self, counts, *, job, lost=0):
        return dict(
            token=self.token,
            source=self.source,
            job=label(job, "job"),
            lost=lost,
            counts=_histogram(counts, len(self.basis), self.shots, lost),
        )

    def validate(self, reply):
        strict(reply, "token source job lost counts".split())
        expected = self.reply(reply["counts"], job=reply["job"], lost=reply["lost"])
        if expected != reply:
            raise ValueError("Wrong source or assigned job token")
        return expected


class _Collection:
    def collect(self, acquire, *, directory=None):
        """Persist the assignment and each completed job. Only retry a missing token."""
        journal = JobJournal(self, directory)
        replies = [journal.receive(job, acquire) for job in self.jobs]
        journal.finish()
        return self.reply(replies)


@dataclass(frozen=True)
class Trial(_Collection):
    """A single fixed-size experiment split into independently labeled jobs.

    The auxiliary coin and all setting counts are final. Do not redraw if
    the split looks inconvenient. Save the request before touching hardware.
    """

    source: str
    ledger: str
    round: int
    query: str
    terms: tuple
    bases: tuple
    allocation: tuple
    calibration: int
    alpha: float
    tv: float
    coin: int
    sampling: str
    critical: int
    tie: int
    design: str

    @cached_property
    def token(self):
        return fingerprint(dict(format="blackout.trial/1", **asdict(self)))

    @property
    def shots(self):
        return sum(self.allocation)

    @property
    def calibration_shots(self):
        return self.calibration * sum(n > 0 for n in self.allocation)

    @property
    def cost(self):
        return self.shots + self.calibration_shots

    @cached_property
    def jobs(self):
        return tuple(
            PowerJob(self.token, j, self.source, self.bases[j], n, self.calibration)
            for j, n in enumerate(self.allocation)
            if n
        )

    def dump(self):
        from .lab import _copy

        return _copy(dict(format="blackout.trial/1", token=self.token, **asdict(self)))

    @classmethod
    def from_dict(cls, doc, wires):
        strict(doc, {"format", "token", *cls.__dataclass_fields__})
        terms = tuple((w, real(x)) for w, x in doc["terms"])
        bases = tuple(tuple(row) for row in doc["bases"])
        allocation = tuple(whole(n, "allocation", 0, LIMIT) for n in doc["allocation"])
        if (
            not 1 <= len(terms) <= 1024
            or len(dict(terms)) != len(terms)
            or math.hypot(*(x for _, x in terms)) < 1e-250
        ):
            raise ValueError("Distinct terms required")
        for (w, x), basis, _ in zip(terms, bases, allocation, strict=True):
            code = parse(w, wires)
            if (
                not x
                or w == "I"
                or word_name(code) != w
                or len(basis) != wires
                or any(type(k) is not int or k not in (0, 1, 2) for k in basis)
                or not _matched(code, basis)
            ):
                raise ValueError("Incompatible assigned word or setting")
        n = whole(sum(allocation), "assigned shots", 1, LIMIT)
        obj = cls(
            label(doc["source"]),
            label(doc["ledger"]),
            whole(doc["round"], "round", 1),
            label(doc["query"]),
            terms,
            bases,
            allocation,
            whole(doc["calibration"]),
            real(doc["alpha"], "test level", 1e-100, 0.5),
            real(doc["tv"], "TV", 0, 1),
            whole(doc["coin"], "coin", 0, COINS - 1),
            label(doc["sampling"]),
            whole(doc["critical"], "critical count", 0, n),
            whole(doc["tie"], "random cutoff", 0, COINS - 1),
            label(doc["design"]),
        )
        if (
            obj.sampling not in ("independent", "simulation")
            or obj.dump() != doc
            or not obj.critical
            and obj.tie
        ):
            raise ValueError("Altered trial")
        return obj

    def reply(self, replies):
        parts = [job.validate(rep) for job, rep in zip(self.jobs, replies, strict=True)]
        if len({part["job"] for part in parts}) != len(parts):
            raise ValueError("A job cannot serve two allocations")
        return dict(
            format="blackout.trial-return/1",
            token=self.token,
            source=self.source,
            parts=parts,
            lost=sum(item["lost"] for item in parts),
        )


def _allocation(rng, ends, shots, *, serial=False):
    """Sample the exact integer weights, retaining historical simulation streams."""
    total = ends[-1]
    if serial or shots < 64:
        counts = [0] * len(ends)
        for _ in range(shots):
            counts[bisect.bisect_right(ends, rng.randrange(total))] += 1
        return tuple(counts)
    if len(ends) == 1:
        return (shots,)
    if len(ends) == 2 and 2 * ends[0] == total:
        left = rng.getrandbits(shots).bit_count()
        return left, shots - left

    # A uniform 32-bit prefix usually identifies an interval outright.
    # Even a term narrower than one such cell retains its exact probability.
    ticks = [end << 32 for end in ends]
    cuts = np.array([v // total for v in ticks], dtype=np.uint64)
    counts = np.zeros(len(ends), dtype=np.int64)
    while shots:
        block = min(shots, 16384)
        words = np.frombuffer(rng.randbytes(4 * block), dtype="<u4")
        indices = np.searchsorted(cuts, words)
        for i in np.flatnonzero(cuts[indices] == words):
            draw = int(words[i]) * total + rng.randrange(total)
            indices[i] = bisect.bisect_right(ticks, draw)
        counts += np.bincount(indices, minlength=len(ends))
        shots -= block
    return tuple(map(int, counts))


def assign(lab, plan, *, seed=None):
    """Sample exact dyadic weights, without rounding a rare term to zero."""
    from .power import Power

    if not isinstance(plan, Power) or plan.comparison.ledger != lab.ledger:
        raise ValueError("Use a power calculation for this study")
    if lab.pending is not None:
        if isinstance(lab.pending, Trial) and lab.pending.design == fingerprint(plan.dump()):
            return lab._require_assignment(plan)
        raise ValueError("Complete the pending experiment before reserving another")
    lab.verify(plan)
    if not plan.affordable:
        raise ValueError("No priced test fits the batch cap and worst-case calibration budget")
    if seed is None:
        rng = random.SystemRandom()
        sampling = "independent"
    else:
        if lab.initial.provenance != "simulation":
            raise ValueError("A chosen seed is only for simulations")
        rng = random.Random(whole(seed, "simulation seed"))
        sampling = "simulation"
    masses = [abs(Fraction(x)) for _, x in plan.terms]
    den = max(x.denominator for x in masses)
    ends = []
    total = 0
    for p in masses:
        total += p.numerator * (den // p.denominator)
        ends.append(total)
    counts = _allocation(rng, ends, plan.shots, serial=seed is not None)
    trial = Trial(
        lab.initial.source,
        lab.ledger,
        len(lab._history) + 1,
        plan.comparison.question.digest,
        plan.terms,
        plan.bases,
        counts,
        lab.calibration_shots,
        plan.alpha,
        lab.tv,
        rng.randrange(COINS),
        sampling,
        plan.test.critical,
        plan.test.tie,
        fingerprint(plan.dump()),
    )
    return lab._commit_test(trial, plan, plan.comparison.question)


class _Counts:
    def __init__(self, job, data):
        self.basis = job.basis
        self.shots = job.shots
        self.lost = data["lost"]
        self.bits = tuple((int(k, 2), n) for k, n in data["counts"].items() if n)
        self.cache = {}

    def parity(self, word):
        if not _matched(word, self.basis):
            return Coverage(0, 0, 0)
        mask = _mask(word)
        if mask not in self.cache:
            self.cache[mask] = sum(n * (1 - 2 * ((x & mask).bit_count() & 1)) for x, n in self.bits)
        return Coverage(self.shots, self.lost, self.cache[mask])


class TrialReturn:
    """One confidence payment for the randomized parity and all its fixed jobs."""

    def __init__(self, batch, answer):
        self.batch = batch
        self.answer = batch.reply(answer["parts"])
        if fingerprint(self.answer) != fingerprint(answer):
            raise ValueError("Changed trial receipt")
        self.jobs = tuple(item["job"] for item in self.answer["parts"])
        self.attempts = batch.shots
        self.exposures = []
        self.totals = []
        hits = 0
        for job, part in zip(batch.jobs, self.answer["parts"], strict=True):
            record = _Counts(job, part)
            self.exposures.append(record)
            word, coeff = batch.terms[job.index]
            signed = record.parity(parse(word, len(job.basis))).signed
            self.totals.append([record.lost, signed])
            hits += (job.shots - record.lost + (signed if coeff > 0 else -signed)) // 2
        self.hits = hits
        self.passed = hits > batch.critical or (hits == batch.critical and batch.coin < batch.tie)
        self.floor = confidence(batch.shots, hits, batch.coin, batch.alpha)
        norm = sum(abs(Fraction(x)) for _, x in batch.terms)
        low = max(Fraction(-1), 2 * (Fraction(self.floor) - Fraction(batch.tv)) - 1)
        self.interval = (outward(norm * low, False), outward(norm, True))

    def contract(self, anytime):
        return dict(
            trial=self.batch.dump(),
            totals=self.totals,
            floor=self.floor,
            shots=self.attempts,
            lost=self.answer["lost"],
            calibration=self.batch.calibration_shots,
            **(dict(queries=len(self.jobs), cap=self.attempts) if anytime else {}),
        )

    def parity(self, word):
        rows = [x.parity(word) for x in self.exposures]
        return Coverage(
            sum(v.matches for v in rows), sum(v.lost for v in rows), sum(v.signed for v in rows)
        )

    def increments(self, word):
        return [v.signed for x in self.exposures if (v := x.parity(word)).matches]

    def dump(self):
        return dict(batch=self.batch.dump(), reply=self.answer)
