"""One fixed decision from a mixture of priced local and entangling jobs."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property

import numpy as np

from ._binomial import Mass
from ._io import fingerprint, label, strict, whole, write
from ._matched import _bands, passed
from .circuits import parse
from .experiment import _histogram
from .joint import JointBatch, JointDesign, _combine, _margin
from .power import _setting
from .shadows import Coverage
from .trial import PowerJob, _Collection, _Counts

GRID = 1 << 36


def _levels(local, paired, r, d, v, risk, floor):
    """Propose a monotone conditional size schedule by normal scores.

    Neither acceptance nor power uses a Gaussian approximation. The
    integer checker verifies the actual schedule against both laws.
    """
    p0 = (1 + floor) / 2 + v
    p1 = (1 + d) / 2 - v
    start = max(0, round(local * p0 - 3 * math.sqrt(local)))
    end = min(local, round(local * p1 + 3 * math.sqrt(local)))
    stride = max(1, math.ceil((end - start + 1) / 130))
    ends = sorted({start, local, *range(start, end, stride)})
    law = Mass(local, Fraction(p0))
    cdf = np.cumsum([x / law.sum for x in law.mass])
    weights = np.diff(
        [0.0] + [cdf[min(len(cdf) - 1, k - law.start)] if k >= law.start else 0.0 for k in ends]
    )
    ratio = math.sqrt(local * r / paired)
    scores = (np.array(ends) - stride / 2 - local * p0) * ratio / (0.5 * math.sqrt(local))

    def sizes(z):
        values = np.array([math.erfc(-u / math.sqrt(2)) / 2 for u in scores + z])
        return np.clip(values, 2.0**-26, 1 - 2.0**-26)

    lo, hi = -50 * (1 + ratio), 50 * (1 + ratio)
    for _ in range(60):
        mid = (lo + hi) / 2
        if sizes(mid) @ weights > risk - 1e-10:
            hi = mid
        else:
            lo = mid
    return tuple((k, int(a * GRID)) for k, a in zip(ends, sizes(lo), strict=True))


@dataclass(frozen=True)
class Hybrid:
    """A certified pair of product settings plus one entangling job."""

    design: JointDesign
    shots: int
    paired: int
    levels: tuple
    starts: tuple

    @property
    def local(self):
        return self.shots - self.paired

    @property
    def gates(self):
        return self.paired * len(self.design.batch.pairs)

    @property
    def cost_ceiling(self):
        return self.shots + (min(self.local, 2) + 1) * self.design.batch.calibration_shots

    @property
    def affordable(self):
        return (
            self.shots <= self.design.cap
            and self.cost_ceiling <= self.design.comparison.costs["remaining"]
        )

    def dump(self):
        return dict(
            format="blackout.hybrid/1",
            design=self.design.dump(),
            shots=self.shots,
            paired=self.paired,
            levels=list(map(list, self.levels)),
            starts=list(self.starts),
            gates=self.gates,
            cost_ceiling=self.cost_ceiling,
            affordable=self.affordable,
        )

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)

    def _assign(self, allocation, coin, sampling):
        return HybridBatch(
            replace(self.design.batch, shots=self.paired),
            self.levels,
            tuple(allocation),
            coin,
            sampling,
            fingerprint(self.dump()),
        )


def mix(plan, copies, gates):
    from .audit import _hybrid_power, check

    check(plan.dump())
    q = plan.comparison.question
    if not plan.matched or plan.comparison.costs["measurements"] or q.approximation:
        raise ValueError("Use a fresh matched test with an exact objective")
    copies = whole(copies, "copy cap", 2, 10**6)
    job = plan.batch
    paired = whole(gates, "gate cap", 1) // len(job.pairs)
    if not 0 < paired < copies:
        raise ValueError("Allocate at least one local and one joint readout")
    local = copies - paired
    r = Fraction(plan.disagreement)
    d = Fraction(plan.gain) / (2 * abs(Fraction(q.terms[0][1])))
    if job.alpha < 1.0e-7:
        return None
    levels = _levels(local, paired, float(r), float(d), job.tv, job.alpha, job.rule.floor)
    a = Fraction(job.rule.floor) + 2 * Fraction(job.tv)
    rate = (r + a) / (1 + a)
    step = max(1, math.ceil(math.sqrt(paired * float(rate * (1 - rate))) / 12))
    starts = tuple(i for i, _, _ in _bands(paired, rate, step))
    if _hybrid_power(local, paired, d, r, Fraction(job.tv), a, levels, starts) < 1 - Fraction(
        plan.miss
    ):
        return None
    proposal = Hybrid(plan, copies, paired, levels, starts)
    check(proposal.dump())
    return proposal


@dataclass(frozen=True)
class _PairJob:
    parent: str
    instrument: JointBatch
    index: int = 2

    @property
    def source(self):
        return self.instrument.source

    @property
    def shots(self):
        return self.instrument.shots

    @property
    def calibration_shots(self):
        return self.instrument.calibration_shots

    @property
    def cost(self):
        return self.instrument.cost

    @property
    def token(self):
        return fingerprint([self.parent, self.index, self.instrument.token])

    def circuit(self):
        return self.instrument.circuit()

    def qasm(self):
        return self.circuit().qasm()

    def reply(self, counts, *, job, lost=0):
        return dict(
            token=self.token,
            source=self.source,
            job=label(job),
            lost=lost,
            counts=_histogram(counts, self.instrument.wires, self.shots, lost),
        )

    def validate(self, reply):
        strict(reply, "token source job lost counts".split())
        expected = self.reply(reply["counts"], job=reply["job"], lost=reply["lost"])
        if fingerprint(expected) != fingerprint(reply):
            raise ValueError("Incorrect paired return")
        return expected


@dataclass(frozen=True)
class HybridBatch(_Collection):
    instrument: JointBatch
    levels: tuple
    allocation: tuple
    coin: int
    sampling: str
    design: str

    @property
    def source(self):
        return self.instrument.source

    @property
    def ledger(self):
        return self.instrument.ledger

    @property
    def query(self):
        return self.instrument.query

    @property
    def terms(self):
        return self.instrument.terms

    @property
    def round(self):
        return self.instrument.round

    @property
    def alpha(self):
        return self.instrument.alpha

    @property
    def tv(self):
        return self.instrument.tv

    @property
    def shots(self):
        return self.instrument.shots + sum(self.allocation)

    @property
    def calibration_shots(self):
        return self.instrument.calibration_shots * (1 + sum(n > 0 for n in self.allocation))

    @property
    def cost(self):
        return self.shots + self.calibration_shots

    def _fields(self):
        return dict(
            format="blackout.hybrid-batch/1",
            instrument=self.instrument.dump(),
            allocation=list(self.allocation),
            levels=list(map(list, self.levels)),
            coin=self.coin,
            sampling=self.sampling,
            design=self.design,
        )

    @cached_property
    def token(self):
        return fingerprint(self._fields())

    def dump(self):
        return dict(**self._fields(), token=self.token)

    @classmethod
    def from_dict(cls, doc, wires):
        instrument = JointBatch.from_dict(doc["instrument"], wires)
        obj = cls(
            instrument,
            tuple(map(tuple, doc["levels"])),
            tuple(doc["allocation"]),
            doc["coin"],
            doc["sampling"],
            doc["design"],
        )
        if fingerprint(obj.dump()) != fingerprint(doc):
            raise ValueError("Invalid hybrid assignment")
        return obj

    def validate(self, lab):
        from .audit import _hybrid_contract

        if (
            not lab.anytime
            or lab.allowed is not None
            or self.instrument.calibration_shots != lab.calibration_shots
        ):
            raise ValueError("Incompatible hybrid instrument")
        proof = dict(alpha=lab.alpha, wires=lab.initial.wires, contract=lab._contract())
        _hybrid_contract(self.dump(), lab.initial.source, proof, 1 + len(lab._history))

    @cached_property
    def jobs(self):
        obj = self.instrument
        local = tuple(
            PowerJob(
                self.token,
                i,
                self.source,
                _setting(obj.terms[i][0], obj.wires, None),
                n,
                obj.calibration_shots,
            )
            for i, n in enumerate(self.allocation)
            if n
        )
        return (*local, _PairJob(self.token, obj))

    def reply(self, replies):
        parts = [job.validate(r) for job, r in zip(self.jobs, replies, strict=True)]
        if len({r["job"] for r in parts}) != len(parts):
            raise ValueError("Non-distinct hybrid jobs")
        return dict(
            format="blackout.hybrid-return/1",
            token=self.token,
            source=self.source,
            parts=parts,
            lost=sum(r["lost"] for r in parts),
        )


class HybridReturn:
    """Retain both measured parities and their product with exact exposures."""

    def __init__(self, batch, answer):
        self.batch = batch
        self.answer = batch.reply(answer["parts"])
        if fingerprint(answer) != fingerprint(self.answer):
            raise ValueError("Changed hybrid receipt")
        self.jobs = tuple(row["job"] for row in self.answer["parts"])
        self.attempts = batch.shots
        obj = batch.instrument
        final = self.answer["parts"][-1]
        self.cells = obj.cells(final["counts"])
        product, phase, _ = _combine(obj.terms, obj.wires)
        p, q = [parse(w, obj.wires) for w, _ in obj.terms]
        a, b, c, d = self.cells
        self.data = {
            code: Coverage(obj.shots, final["lost"], raw)
            for code, raw in (
                (p, a + b - c - d),
                (q, a - b + c - d),
                (product, phase * (a - b - c + d)),
            )
        }
        self.totals = [[0, 0], [0, 0]]
        hits = 0
        for job, row in zip(batch.jobs[:-1], self.answer["parts"][:-1], strict=True):
            name, sign = batch.terms[job.index]
            code = parse(name, obj.wires)
            stats = _Counts(job, row).parity(code)
            self.totals[job.index] = [stats.lost, stats.signed]
            old = self.data[code]
            self.data[code] = Coverage(
                old.matches + stats.matches, old.lost + stats.lost, old.signed + stats.signed
            )
            hits += (stats.matches - stats.lost + (stats.signed if sign > 0 else -stats.signed)) // 2
        level = next(u / GRID for j, u in batch.levels if hits <= j)
        plus, minus = _margin(obj.terms, self.cells)
        yes = not self.answer["lost"] and passed(
            plus, minus, obj.shots, batch.coin, level, obj.rule, batch.tv
        )
        self.interval = (obj.rule.floor if yes else -1.0, 1.0)

    def parity(self, word):
        return self.data.get(word, Coverage(0, 0, 0))

    def increments(self, code):
        return [self.data[code].signed]

    def contract(self, anytime):
        return dict(
            hybrid=self.batch.dump(),
            cells=self.cells,
            local=self.totals,
            floor=self.interval[0],
            shots=self.attempts,
            lost=self.answer["lost"],
            calibration=self.batch.calibration_shots,
            queries=len(self.jobs),
            cap=self.attempts,
        )

    def dump(self):
        return dict(batch=self.batch.dump(), reply=self.answer)


def assign(lab, plan, seed):
    if lab.pending is not None:
        if isinstance(lab.pending, HybridBatch) and lab.pending.design == fingerprint(plan.dump()):
            return lab._require_assignment(plan)
        raise ValueError("Finish the pending experiment first")
    if lab.ledger != plan.design.comparison.ledger:
        raise ValueError("Refresh the hybrid proposal")
    lab.verify(plan)
    if not plan.affordable:
        raise ValueError("Hybrid proposal exceeds the cap or budget")
    if seed is not None:
        if lab.initial.provenance != "simulation":
            raise ValueError("A chosen seed is only for simulations")
        rng = random.Random(whole(seed, "simulation seed"))
        mode = "simulation"
    else:
        rng = random.SystemRandom()
        mode = "independent"
    x = rng.getrandbits(plan.local).bit_count()
    batch = plan._assign((x, plan.local - x), rng.getrandbits(192), mode)
    return lab._commit_test(batch, plan, plan.design.comparison.question)
