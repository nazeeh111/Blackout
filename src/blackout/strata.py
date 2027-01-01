"""Stratified decisions on noncommuting terms, with blockwise optional stopping.

The forecast chooses a design. The validity proof uses only the committed
counts and positive factors, never the accuracy of the forecast.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from functools import cached_property

import numpy as np

from ._confidence import payment
from ._io import fingerprint, label, real, strict, whole, write
from ._receipts import JobJournal
from .circuits import parse, word_name
from .experiment import _matched, outward
from .power import _setting
from .trial import PowerJob, TrialReturn, _Counts


def _tilt(p, weight, leverage, target):
    """A nominal success law near the requested alternative."""
    logits = np.log(p) - np.log1p(-p)
    direction = leverage / leverage.max()

    def model(x):
        return np.clip(1 / (1 + np.exp(-np.clip(logits + x * direction, -35, 35))), 1e-8, 1 - 1e-8)

    lo, hi = -1.0, 1.0
    for _ in range(48):
        if model(lo) @ weight > target:
            lo *= 2
        elif model(hi) @ weight < target:
            hi *= 2
        else:
            break
    else:
        return np.full_like(p, target)
    for _ in range(55):
        m = (lo + hi) / 2
        if model(m) @ weight < target:
            lo = m
        else:
            hi = m
    return model((lo + hi) / 2)


def _information(p, weight, threshold):
    """Equalize Bernoulli divergence to a one-sided null boundary.

    The output is a continuous single-direction design under independent
    hypothetical coin arms. Rounding and sharing it between two sides
    affect speed only. No optimality is assumed for the actual source.
    """
    entropy = p * np.log(p) + (1 - p) * np.log1p(-p)
    left, right = 0.0, 48.0
    for _ in range(42):
        rate = (left + right) / 2
        a, b = np.zeros_like(p), p
        for _ in range(48):
            q = (a + b) * 0.5
            k = entropy - p * np.log(q) - (1 - p) * np.log1p(-q)
            a, b = np.where(k > rate, q, a), np.where(k > rate, b, q)
        if q @ weight > threshold:
            left = rate
        else:
            right = rate
    slope = (p - q) / (2 * q * (1 - q))
    proportions = weight / np.maximum(slope, 1e-14)
    return proportions / proportions.sum(), 2 * q - 1


def _tune(p, weight, pi, m):
    """A common stake after rounding. Keep every outcome strictly positive."""
    plus = (weight / pi) * (1 - m)
    minus = (weight / pi) * (1 + m)
    low, high = 0.0, min(1e5, 0.9999 / float(minus.max()))
    for _ in range(55):
        t = (low + high) * 0.5
        if pi @ (p * plus / (1 + t * plus) - (1 - p) * minus / (1 - t * minus)) > 0:
            low = t
        else:
            high = t
    return max(1e-13, low)


def _allocate(terms, evidence, block, null, alt, method):
    weight = np.array([abs(v) for _, v in terms])
    weight /= weight.sum()
    rates = []
    leverage = []
    for (w, c), wgt in zip(terms, weight, strict=True):
        row = evidence.word(parse(w, evidence.log.wires))
        n = row["matches"] - row["lost"]
        signed = row["signed"] * (1 if c > 0 else -1)
        rates.append(0.5 + 0.5 * signed / (n + 1))
        leverage.append(wgt / (n + 1))
    p = np.asarray(rates)
    scale = np.asarray(leverage)
    forecasts = []
    centers = []
    ratios = []
    for means, a, b in ((p, null, alt), (1 - p, 1 - alt, 1 - null)):
        model = _tilt(means, weight, scale, b)
        ratio, center = _information(model, weight, a)
        forecasts.append(model)
        ratios.append(ratio)
        centers.append(tuple(map(float, center)))
    if method == "neyman":
        scale = weight * np.sqrt(p * (1 - p))
        desired = scale / scale.sum() * (block - len(terms))
    else:
        desired = np.mean(ratios, axis=0) * (block - len(terms))
    allocation = np.floor(desired).astype(int) + 1
    rest = block - int(allocation.sum())
    if rest:
        allocation[np.argsort(allocation - desired, kind="stable")[:rest]] += 1
    pi = allocation / block
    stakes = tuple(_tune(f, weight, pi, np.array(m)) for f, m in zip(forecasts, centers, strict=True))
    return tuple(map(int, allocation)), tuple(centers), stakes


def factors(batch):
    """Use the exact recorded weight ratios for the betting factors."""
    w = [abs(Fraction(x)) for _, x in batch.terms]
    norm = sum(w)
    for center, stake in zip(batch.centers, batch.stakes, strict=True):
        gain = Fraction(stake)
        mean = sum(x * Fraction(v) for x, v in zip(w, center, strict=True)) / norm
        rows = []
        for weight, mu, count in zip(w, center, batch.allocation, strict=True):
            a = gain * weight * batch.block / (norm * count)
            lo, hi = 1 - a * (1 + Fraction(mu)), 1 + a * (1 - Fraction(mu))
            if not lo > Fraction(1, 10**7):
                raise ValueError("The estimated strata require a different allocation")
            rows.append((math.log(float(lo)), math.log(float(hi))))
        yield float(mean), float(gain), rows


def limits(batch, blocks, totals):
    """Two normalized lower endpoints, for S and -S respectively."""
    answers = []
    for sign, (center, stake, rows) in zip((1, -1), batch.factors, strict=True):
        amount = []
        for n, (lost, value), (_, weight), (lo, hi) in zip(
            batch.allocation, totals, batch.terms, rows, strict=True
        ):
            direction = sign if weight > 0 else -sign
            positive = (blocks * n - lost + direction * value) // 2
            amount.extend((positive * hi, (blocks * n - positive) * lo))
        excess = (math.fsum(amount) + math.log(batch.alpha / 2)) / (blocks * batch.block)
        floor = center - 2 * batch.tv + math.expm1(excess) / stake
        answers.append(max(-1.0, min(1.0, floor - 2e-12 * (1.0 + 1 / stake))))
    return tuple(answers)


@dataclass(frozen=True)
class Strata:
    """One instrument job per term per block. Consume only complete blocks."""

    source: str
    ledger: str
    round: int
    query: str
    terms: tuple
    bases: tuple
    allocation: tuple
    blocks: int
    calibration: int
    alpha: float
    tv: float
    centers: tuple
    stakes: tuple
    stop: tuple

    @property
    def block(self):
        return sum(self.allocation)

    @property
    def shots(self):
        return self.block * self.blocks

    @property
    def calibration_shots(self):
        return self.calibration * self.blocks * len(self.terms)

    @property
    def cost(self):
        return self.shots + self.calibration_shots

    @cached_property
    def token(self):
        return fingerprint(dict(format="blackout.strata/1", **asdict(self)))

    @cached_property
    def factors(self):
        return tuple(factors(self))

    def jobs(self, block=0):
        """Return the jobs of the specified zero-based block."""
        offset = whole(block, "block", 0, self.blocks - 1) * len(self.terms)
        return tuple(
            PowerJob(self.token, offset + j, self.source, row, n, self.calibration)
            for j, (row, n) in enumerate(zip(self.bases, self.allocation, strict=True))
        )

    def dump(self):
        from .lab import _copy

        return _copy(dict(format="blackout.strata/1", token=self.token, **asdict(self)))

    @classmethod
    def from_dict(cls, doc, wires):
        strict(doc, {"format", "token", *cls.__dataclass_fields__})
        obj = cls(
            label(doc["source"]),
            label(doc["ledger"]),
            whole(doc["round"], "round", 1),
            label(doc["query"]),
            tuple((w, real(x)) for w, x in doc["terms"]),
            tuple(tuple(row) for row in doc["bases"]),
            tuple(whole(n, "allocation", 1, 10**9) for n in doc["allocation"]),
            whole(doc["blocks"], "blocks", 1, 10**9),
            whole(doc["calibration"]),
            real(doc["alpha"], "test payment", 1e-100, 0.5),
            real(doc["tv"], "TV", 0, 1),
            tuple(tuple(real(x, "center", -1, 1) for x in row) for row in doc["centers"]),
            tuple(real(x, "stake", 1e-14, 1e5) for x in doc["stakes"]),
            tuple(real(x, "threshold", -1, 1) for x in doc["stop"]),
        )
        if (
            not 1 <= len(obj.terms) <= 1024
            or len(dict(obj.terms)) != len(obj.terms)
            or len(obj.stop) != 2
            or obj.stop[1] <= obj.stop[0]
            or len(obj.factors) != 2
            or obj.shots > 10**9
            or obj.dump() != doc
        ):
            raise ValueError("Invalid stratified request")
        for (name, x), basis in zip(obj.terms, obj.bases, strict=True):
            code = parse(name, wires)
            if (
                not x
                or name == "I"
                or name != word_name(code)
                or len(basis) != wires
                or any(type(j) is not int or j not in (0, 1, 2) for j in basis)
                or not _matched(code, basis)
            ):
                raise ValueError("An assigned setting cannot measure its term")
        return obj

    def reply(self, replies):
        values = list(replies)
        blocks, extra = divmod(len(values), len(self.terms))
        if extra or not 1 <= blocks <= self.blocks:
            raise ValueError("Return a complete prefix of whole blocks")
        jobs = (job for i in range(blocks) for job in self.jobs(i))
        parts = [job.validate(r) for job, r in zip(jobs, values, strict=True)]
        if len({r["job"] for r in parts}) != len(parts):
            raise ValueError("Duplicate stratified job")
        return dict(
            format="blackout.strata-return/1",
            token=self.token,
            source=self.source,
            parts=parts,
            lost=sum(p["lost"] for p in parts),
        )

    def collect(self, acquire, *, directory=None):
        """Only apply the stopping rule after every scheduled arm returns."""
        journal = JobJournal(self, directory)
        replies = []
        totals = [[0, 0] for _ in self.terms]
        for epoch in range(self.blocks):
            for j, job in enumerate(self.jobs(epoch)):
                part = journal.receive(job, acquire)
                replies.append(part)
                totals[j][0] += part["lost"]
                totals[j][1] += (
                    _Counts(job, part).parity(parse(self.terms[j][0], len(job.basis))).signed
                )
            low, reverse = limits(self, epoch + 1, totals)
            if low > self.stop[0] + 1e-8 or -reverse < self.stop[1] - 1e-8:
                break
        journal.finish()
        return self.reply(replies)


class StratifiedReturn(TrialReturn):
    def __init__(self, batch, answer):
        self.batch = batch
        self.answer = batch.reply(answer["parts"])
        if fingerprint(answer) != fingerprint(self.answer):
            raise ValueError("Detached or incomplete strata")
        parts = self.answer["parts"]
        self.jobs = tuple(r["job"] for r in parts)
        self.blocks = len(parts) // len(batch.terms)
        self.attempts = self.blocks * batch.block
        self.exposures = []
        self.totals = []
        for j, job in enumerate(batch.jobs()):
            data = parts[j :: len(batch.terms)]
            counts = Counter()
            for part in data:
                counts.update(part["counts"])
            lost = sum(p["lost"] for p in data)
            record = _Counts(
                replace(job, shots=job.shots * self.blocks), dict(counts=counts, lost=lost)
            )
            self.exposures.append(record)
            signed = record.parity(parse(batch.terms[j][0], len(job.basis))).signed
            self.totals.append([lost, signed])
        self.floor = limits(batch, self.blocks, self.totals)
        norm = sum(abs(Fraction(x)) for _, x in batch.terms)
        low, upper = self.floor
        self.interval = outward(norm * Fraction(low), False), outward(-norm * Fraction(upper), True)

    @property
    def calibration_paid(self):
        return len(self.jobs) * self.batch.calibration

    def contract(self, anytime):
        return dict(
            trial=self.batch.dump(),
            totals=self.totals,
            floor=list(self.floor),
            shots=self.attempts,
            lost=self.answer["lost"],
            calibration=self.calibration_paid,
            queries=len(self.jobs),
            cap=self.batch.shots,
        )


@dataclass(frozen=True)
class Allocation:
    """Precommitted block plan with simultaneous upper and lower stopping tests."""

    comparison: object
    batch: Strata
    gain: float
    allowed: tuple | None

    def dump(self):
        from .lab import _copy

        return _copy(
            dict(
                format="blackout.allocation/1",
                comparison=self.comparison.dump(),
                batch=self.batch.dump(),
                gain=self.gain,
                allowed=self.allowed,
            )
        )

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)


def stratify(lab, result, *, gain, shots=None, block=2048, allocation="information"):
    if allocation not in ("information", "neyman"):
        raise ValueError("Use information or neyman for the allocation")
    if not lab.anytime:
        raise ValueError("Use anytime=True to inspect complete stratified blocks")
    if result.ledger != lab.ledger:
        raise ValueError("Refresh this comparison")
    c, _, _ = lab._view(result.question)
    if c.status != "unresolved" or not 1 <= len(c.question.terms) <= 1024:
        return None
    q = c.question
    gain = real(gain, "target gain", 0, 1e100)
    if not gain:
        raise ValueError("Choose a positive target gain")
    block = whole(block, "block size", len(q.terms), 10**9)
    cap = lab.batch if shots is None else whole(shots, "stratified shots", 1, lab.batch)
    epochs = min(cap // block, lab.costs["remaining"] // (block + len(q.terms) * lab.calibration_shots))
    if not epochs:
        return None
    bases = tuple(_setting(w, lab.initial.wires, lab.allowed) for w, _ in q.terms)
    norm = sum(abs(Fraction(v)) for _, v in q.terms)
    if None in bases or norm < Fraction(1e-250):
        return None
    delta = Fraction(q.margin) - Fraction(q.offset)
    lower = outward((delta + Fraction(q.approximation)) / norm, True)
    upper = outward((delta + Fraction(gain) - Fraction(q.approximation)) / norm, False)
    a = 0.5 * (1 + lower) + lab.tv
    b = 0.5 * (1 + upper) - lab.tv
    if not -1 <= lower < upper <= 1 or not (1e-7 <= a < b <= 1 - 1e-7) or b - a < 1e-7:
        return None
    counts, centers, stakes = _allocate(q.terms, lab.evidence, block, a, b, allocation)
    j = len(lab._history) + 1
    batch = Strata(
        c.source,
        c.ledger,
        j,
        q.digest,
        q.terms,
        bases,
        counts,
        epochs,
        lab.calibration_shots,
        payment(lab._fresh_alpha, j),
        lab.tv,
        centers,
        stakes,
        (lower, upper),
    )
    if len(batch.factors) != 2:
        raise ValueError("Need both tails")
    return Allocation(c, batch, gain, lab.allowed)
