"""Conditional mean cost of a precommitted joint experiment.

A surviving prefix implies that none of its accounts reached its boundary.
Sum the geometric probability tail of any one account. The planner may
search over accounts and tilts without an additional error payment.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from fractions import Fraction

import numpy as np

from ._io import real, whole, write
from .experiment import outward


@dataclass(frozen=True)
class _Tail:
    jobs: int
    account: int
    exponent: float
    prefix: int


class IncompleteSchedule(ValueError):
    """A caller cancelled a previous stream before a stopping condition."""

    def __init__(self, receipt):
        self.receipt = receipt
        super().__init__(
            "Manually stopped prefix. Account for its receipt without claiming scheduled power."
        )


def _adherence(ticket, answer, chunk):
    """Check actual job boundaries and the first justified stop."""
    if answer["format"] != "blackout.stream-return/1":
        return "followed" if chunk >= ticket.shots else "different chunks"
    run = ticket.stream(chunk=chunk)
    for row in answer["parts"]:
        next_job = run.ask()
        if next_job is None:
            return "continued past stop"
        if next_job.shots != row["shots"]:
            return "different chunks"
        run.resume(row)
    return "followed" if run.ask() is None else "manual stop"


@dataclass(frozen=True)
class Schedule:
    design: object
    disagreement: float
    chunk: int
    overhead: float
    entangler: float
    signal: _Tail | None
    null: _Tail | None

    def dump(self):
        return dict(
            format="blackout.schedule/1",
            design=self.design.dump(),
            disagreement=self.disagreement,
            chunk=self.chunk,
            overhead=self.overhead,
            entangler=self.entangler,
            signal=None if self.signal is None else asdict(self.signal),
            null=None if self.null is None else asdict(self.null),
        )

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)

    def collect(self, ticket, acquire, *, directory=None):
        """Run only the assigned design, checking the price and job size on recovery."""
        from .audit import check
        from .joint import JointBatch

        check(self.dump())
        if not isinstance(ticket, JointBatch) or ticket.proposed.token != self.design.batch.token:
            raise ValueError("The schedule and assignment differ")
        answer = ticket.collect(acquire, chunk=self.chunk, directory=directory)
        if _adherence(ticket, answer, self.chunk) != "followed":
            raise IncompleteSchedule(answer)
        return answer


def _lines(accounts, a, b, c):
    """Inverse moment bounds valid at every deterministic inspection time."""
    a += 1.1e-12
    if not accounts or a >= b:
        return None
    s = np.geomspace(0.005, 12, 128)
    t = np.asarray([row[0] for row in accounts])[:, None]
    add = np.asarray([1e-6 - math.log(row[-1]) for row in accounts])[:, None] * s
    log = s * np.log1p(t * a) + np.log1p(
        ((c + b) / 2) * np.expm1(-s * np.log1p(t)) + ((c - b) / 2) * np.expm1(-s * np.log1p(-t))
    )
    i, j = np.nonzero(log < -1e-12)
    if not i.size:
        return None
    # The checker independently recomputes this bound. Pad the slope
    # before using the floating approximation to pick a witness.
    return i, s[j], add[i, j], -log[i, j] - 1e-13


def _bound(lines, chunk, cap):
    if lines is None:
        return cap, None
    index, exponents, charges, decay = lines
    rate = chunk * decay
    k = np.ceil(charges / rate)
    count = k + np.exp(charges - rate * k) / (-np.expm1(-rate))
    j = int(np.argmin(count))
    paid = math.ceil(float(count[j]) + 1e-6)
    if paid >= cap:
        return cap, None
    return paid, _Tail(paid, int(index[j]), float(exponents[j]), int(k[j]))


def schedule(design, *, disagreement=None, chunk=None, overhead=0.0, entangler=0.0):
    """Tune the job size to the larger of two expected cost bounds.

    One measured copy costs one unit. Overhead is per job. Entangler is
    an extra price per two-site gate on each measured copy. The quoted
    reservation, unlike an expected cost, must always fit in full.
    """
    ticket = design.batch
    setup = real(overhead, "per-job overhead", 0.0, 1e12)
    gate = real(entangler, "entangling gate surcharge", 0.0, 1e12)
    r = design.disagreement if disagreement is None else real(disagreement, "disagreement", 0.0, 1.0)
    q = design.comparison.question
    scale = 2 * abs(Fraction(q.terms[0][1]))
    delta = Fraction(design.gain) / scale
    if not delta <= r <= design.disagreement:
        raise ValueError("Use a rate from the target to the quoted ceiling")
    sides = (None, None)
    if ticket.rule is None:
        pos, neg = ticket._accounts
        err = Fraction(q.approximation) / scale
        tv = Fraction(ticket.tv)
        a = outward(Fraction(ticket.threshold) + 2 * tv, True)
        b = outward(delta - err - 2 * tv, False)
        c = outward(min(Fraction(1), Fraction(r) + tv), True)
        lower = _lines(pos, a, b, c)
        upper = None
        if ticket.adaptive:
            reverse = outward(-Fraction(ticket.adaptive.target) + 2 * tv, True)
            upper = _lines(neg, reverse, -a, c)
        sides = lower, upper

    n = ticket.shots
    if chunk is None:
        sizes = sorted({n, *map(round, np.geomspace(min(32, n), n, 80))})
    else:
        sizes = [min(n, whole(chunk, "chunk", 1, 10**9))]
    price = 1 + gate * len(ticket.pairs)
    best = None
    for size in sizes:
        cap = math.ceil(n / size)
        rows = [_bound(lines, size, cap) for lines in sides]
        costs = [price * min(n, jobs * size) + setup * jobs for jobs, _ in rows]
        key = (max(costs), sum(costs), -size)
        if best is None or key < best[0]:
            best = (key, Schedule(design, r, size, setup, gate, rows[0][1], rows[1][1]))
    return best[1]
