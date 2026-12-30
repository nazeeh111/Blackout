"""Offline counterfactuals for a fixed source, with targeted reacquisition.

Lab.compare never submits work. Lab.ask reserves one predictable measurement
and one statistic. After a valid return, the entire history is reusable for
new questions, including adaptively trained circuits. See docs/lab.md.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path

import numpy as np

from ._algebra import PauliSpace
from ._confidence import oscillation_price, payment
from ._io import fingerprint, read, real, strict, whole, write
from .experiment import Batch, Evidence, Question, Return, coefficients, outward, score_bounds
from .parity import ParityLog
from .shadows import Shadows


def _copy(obj):
    return json.loads(json.dumps(obj, allow_nan=False))


def _retain(answer, h, digest, region, proof):
    endpoints = np.array([answer.bounds[1], -answer.bounds[0]])
    weights = answer.weights.copy()
    for j, row in enumerate(proof):
        if row["kind"] != "score" or row["batch"]["query"] != digest:
            continue
        batch = row["batch"]
        previous = np.asarray(batch["directions"])
        if previous.shape != (2, j):
            raise ValueError("Stored direction does not match the evidence")
        new = np.zeros_like(weights)
        new[:, :j] = previous
        norm = math.hypot(*(x for _, x in batch["terms"]))
        new[:, j] = [norm, -norm]
        scale = math.hypot(*h)
        limits = (
            scale
            * region._outer(np.stack([h, -h])[None] / scale, new[None] / scale, np.zeros((1, len(h))))[
                0
            ]
        )
        choice = limits < endpoints
        endpoints[choice] = limits[choice]
        weights[choice] = new[choice]
    return replace(answer, weights=weights, bounds=(-float(endpoints[1]), float(endpoints[0])))


def _witness(result):
    return dict(
        coefficients=result.weights.tolist(),
        score=result.score.tolist(),
        bounds=list(result.bounds),
        price=result.price,
        states=result.states.tolist() if result.states is not None else None,
        inner=result.inner,
        iterations=result.steps,
    )


@dataclass(frozen=True)
class Comparison:
    ledger: str
    source: str
    question: Question
    status: str
    lower: float
    upper: float
    missing: tuple[str, ...]
    rank: int
    inner_width: float | None
    costs: dict
    proof: dict

    @property
    def gap(self):
        if self.inner_width is None:
            return None
        return max(0.0, self.upper - self.lower - 2 * self.question.approximation - self.inner_width)

    @property
    def direct(self):
        return not self.missing

    def dump(self):
        return _copy(dict(format="blackout.comparison/2", **asdict(self)))

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)


@dataclass(frozen=True)
class Forecast:
    batch: Batch
    current_width: float
    guaranteed_width: float
    lower_limit: float | None
    options: int
    proof: dict

    @property
    def gap(self):
        return None if self.lower_limit is None else max(0.0, self.guaranteed_width - self.lower_limit)

    def dump(self):
        return _copy({**asdict(self), "format": "blackout.forecast/2", "batch": self.batch.dump()})

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)


class Lab:
    """Reuse a matching Pauli source without assuming unmeasured terms vanish.

    Supply a single Shadows log or start with Lab.empty(...). Archive costs
    are always retained. The default additional budget is zero. tv bounds
    the total variation between an ideal fresh histogram and the detector's
    conditional law before loss. Every new batch pays calibration_shots.
    """

    def __setattr__(self, name, value):
        if not name.startswith("_") and name in self.__dict__:
            raise AttributeError(
                "A study's acquisition contract is fixed. Use a new study for a different contract."
            )
        super().__setattr__(name, value)

    def __init__(
        self,
        log: Shadows | ParityLog,
        *,
        alpha=0.05,
        budget=0,
        batch=1024,
        calibration_shots=0,
        tv=0.0,
        max_rank=8,
        steps=240,
        allowed=None,
    ):
        if not isinstance(log, (Shadows, ParityLog)):
            raise TypeError("Use a Shadows or ParityLog archive")
        self.initial = log
        self.alpha = real(alpha, "alpha", 1.0e-12, 0.5)
        self.budget = whole(budget, "additional budget", 0, 10**12)
        self.batch = whole(batch, "batch", 1, 10**9)
        self.calibration_shots = whole(calibration_shots, "calibration", 0, 10**9)
        self.tv = real(tv, "TV", 0.0, 1.0)
        self.max_rank = whole(max_rank, "max rank", 1, 10)
        self.steps = whole(steps, "steps", 1, 100000)
        self.allowed = None if allowed is None else tuple(tuple(x) for x in allowed)
        if self.allowed is not None:
            if not self.allowed or any(
                len(row) != log.wires or any(type(i) is not int or i not in (0, 1, 2) for i in row)
                for row in self.allowed
            ):
                raise ValueError("Use one nonempty device menu with X=0, Y=1, Z=2 per wire")
        self._history = []
        self._pending = None
        self._question = None
        self._forecast = None
        self._cache = None

    @classmethod
    def empty(cls, wires, *, source, provenance="external-unverified", **options):
        shape = (0, whole(wires, "wires", 1, 65536))
        blank = np.empty(shape, dtype="i1")
        return cls(Shadows(blank, blank, source=source, run="empty", provenance=provenance), **options)

    @property
    def costs(self):
        calibration = self.initial.calibration_shots + sum(
            r.batch.calibration_shots for r in self._history
        )
        attempts = self.initial.n + sum(r.batch.shots for r in self._history)
        total = attempts + calibration
        initial_lost = self.initial.rows_with_loss
        return dict(
            archive=self.initial.cost,
            measurements=attempts,
            calibration=calibration,
            total=total,
            additional=total - self.initial.cost,
            remaining=self.budget + self.initial.cost - total,
            acquisitions=len(self._history),
            rows_with_loss=initial_lost + sum(r.answer["lost"] for r in self._history),
        )

    @property
    def ledger(self):
        return fingerprint(
            dict(
                initial=self.initial.digest,
                alpha=self.alpha,
                tv=self.tv,
                history=[x.dump() for x in self._history],
            )
        )

    @property
    def pending(self):
        return self._pending

    @property
    def forecast(self):
        return self._forecast

    @property
    def evidence(self):
        return Evidence(self.initial, self._history, self.alpha, self.tv)

    def _view(self, q):
        key = (self.ledger, q.digest)
        if self._cache is None or self._cache[0] != key:
            space = PauliSpace(
                [w for w, _ in q.terms] + list(q.anchors), self.initial.wires, max_rank=self.max_rank
            )
            obj = coefficients(q, space)
            region, words, proof = self.evidence.region(space)
            answer = region.solve(obj, steps=self.steps)[0]
            # A precommitted affine bound survives solver error and later
            # changes in the optimal coefficients. Always recompute it from
            # the current constraints instead of trusting a stored decision.
            if obj.any():
                answer = _retain(answer, obj, q.digest, region, proof)
            low, high = answer.bounds
            low = outward(Fraction(q.offset) + Fraction(low) - Fraction(q.approximation), False)
            high = outward(Fraction(q.offset) + Fraction(high) + Fraction(q.approximation), True)
            missing = tuple(
                w["word"] for w, x in zip(words, obj, strict=True) if x and w["matches"] == w["lost"]
            )
            if answer.outer < -1.0e-9:
                status = "conflict"
            elif region.center is None or answer.outer < 0.0:
                status = "unchecked"
            elif low > q.margin:
                status = "better"
            elif high < q.margin:
                status = "worse"
            else:
                status = "unresolved"
            details = dict(
                wires=space.wires,
                alpha=self.alpha,
                words=list(space.words),
                contract=dict(
                    archive_bias=self.initial.bias_bound,
                    tv=self.tv,
                    origin=self.initial.provenance,
                    archive_calibration=self.initial.calibration_shots,
                    archive_lost=self.initial.rows_with_loss,
                    batches=[
                        dict(
                            basis=list(r.batch.basis),
                            token=r.batch.token,
                            shots=r.batch.shots,
                            calibration=r.batch.calibration_shots,
                            lost=r.answer["lost"],
                            parity=r.batch.terms[0][0] if r.bits is None else None,
                        )
                        for r in self._history
                    ],
                ),
                constraints=proof,
                center=region.center.tolist() if region.center is not None else None,
                witness=_witness(answer),
            )
            result = Comparison(
                self.ledger,
                self.initial.source,
                q,
                status,
                float(low),
                float(high),
                missing,
                space.rank,
                answer.inner,
                self.costs,
                details,
            )
            self._cache = (key, result, region, obj)
        return self._cache[1:]

    def policies(self, *args, **options):
        """Learn local policies on an arbitrary pair of source wires."""
        from .local import policies

        return policies(self, *args, **options)

    def fit(self, circuit, observable, initial, **options):
        """Train a local circuit and its certificate offline. Call fit.select(lab) to evaluate."""
        from .training import fit

        return fit(self, circuit, observable, initial, **options)

    def compare(self, change, *, anchors=None, margin=0.0):
        """Bound a gain on this source, even after adaptive fitting.

        change is an Objective.change, an Update, or a word-to-weight
        mapping. Anchors add known observables that may constrain the gain.
        The entire generated algebra is checked against matching logged shots.
        """
        if hasattr(change, "for_source"):
            change = change.for_source(self.initial.source, self.initial.wires)
        q = Question.make(change, self.initial.wires, () if anchors is None else anchors, margin)
        if anchors is None:
            q = replace(q, anchors=self.evidence.suggest(q.terms, self.max_rank))
        return self._view(q)[0]

    def inspect(self):
        """Refresh the last submitted question against the current ledger."""
        return None if self._question is None else self._view(self._question)[0]

    def minimum(self, result, width, *, searches=12):
        """Find a batch reaching a target interval width and try to prove minimality."""
        from .budget import minimum

        return minimum(self, result, width, searches=searches)

    def reserve(self, plan):
        """Commit an independently audited budget plan without reoptimizing."""
        from .audit import check
        from .budget import Budget

        if not isinstance(plan, Budget) or plan.comparison.ledger != self.ledger:
            raise ValueError("Expected a current budget proposal")
        if self._pending is not None:
            if plan.forecast and plan.forecast.batch.token == self._pending.token:
                return self._pending
            raise ValueError("Finish the pending measurement first")
        if plan.forecast is None:
            raise ValueError("No feasible measurement reserved")
        check(plan.dump())
        ticket = plan.forecast.batch
        self._validate(ticket)
        self._question = plan.comparison.question
        self._pending = ticket
        self._forecast = plan.forecast
        return ticket

    def plan(self, result, *, shots=None):
        """Preview one acquisition without committing or reserving a budget."""
        if not isinstance(result, Comparison) or result.ledger != self.ledger:
            raise ValueError("Comparison is stale or belongs to another lab")
        current, region, h = self._view(result.question)
        if current.status != "unresolved" or not h.any():
            return None
        available = min(self.batch, self.costs["remaining"] - self.calibration_shots)
        if shots is not None:
            available = whole(shots, "shots", 1, available)
        if available < 1:
            return None
        price = payment(self.alpha, len(self._history) + 1)
        risk = oscillation_price(price, available, self.tv)
        space = region.space
        profiles = space.profiles(self.allowed)
        if not profiles or risk >= 1.0:
            return None
        rows = region.solve(h, profiles=profiles, price=risk, steps=self.steps)
        best = min(range(len(rows)), key=lambda i: rows[i].outer)
        row, p = rows[best], profiles[best]
        values = p.characters @ row.score[list(p.indices)]
        # Skip a useless query when the certified width cannot contract.
        tolerance = 1.0e-10 * math.hypot(*h)
        fixed = 2 * current.question.approximation
        guard = 2.0e-9 * (
            math.hypot(*h) + abs(row.score).sum() + abs(row.weights).sum()
        ) + 4 * math.ulp(current.question.offset)
        if (
            np.ptp(values) <= tolerance
            or row.outer + fixed + guard >= current.upper - current.lower - tolerance
        ):
            return None
        terms = tuple((w, float(x)) for w, x in zip(space.words, row.score, strict=True) if x)
        ticket = Batch(
            self.initial.source,
            self.ledger,
            len(self._history) + 1,
            p.basis,
            available,
            self.calibration_shots,
            self.tv,
            price,
            terms,
            *score_bounds(terms, space.wires),
            current.question.digest,
            tuple(tuple(map(float, v)) for v in row.weights),
        )
        lower = None
        if all(v.inner is not None for v in rows):
            lower = min(v.inner for v in rows) + fixed
        proof = dict(
            comparison=current.dump(),
            allowed=None if self.allowed is None else [list(x) for x in self.allowed],
            option=best,
            price=risk,
            numeric_guard=float(guard),
            witness=_witness(row),
            alternatives=[
                dict(
                    basis=list(b.basis),
                    inner=v.inner,
                    states=v.states.tolist() if v.states is not None else None,
                )
                for b, v in zip(profiles, rows, strict=True)
            ],
        )
        return Forecast(
            ticket,
            current.upper - current.lower,
            float(row.outer + fixed + guard),
            lower,
            len(rows),
            proof,
        )

    def ask(self, result=None, *, shots=None):
        """Reserve a precommitted score. Repeat calls return the same token."""
        if self._pending is not None:
            if (
                result is not None
                and (result.ledger != self.ledger or result.question != self._question)
            ) or (shots is not None and shots != self._pending.shots):
                raise ValueError("Finish the pending measurement first")
            return self._pending
        if result is None:
            result = self.inspect()
            if result is None:
                return None
        offer = self.plan(result, shots=shots)
        self._question = result.question
        self._forecast = offer
        self._pending = offer.batch if offer is not None else None
        return self._pending

    def _validate(self, batch):
        if (
            batch.ledger != self.ledger
            or batch.source != self.initial.source
            or batch.round != len(self._history) + 1
            or batch.cost > self.costs["remaining"]
            or batch.shots > self.batch
            or batch.calibration_shots != self.calibration_shots
            or batch.tv != self.tv
            or batch.alpha != payment(self.alpha, batch.round)
            or (self.allowed is not None and batch.basis not in self.allowed)
        ):
            raise ValueError("Detached, incompatible or over-budget measurement")

    def _record(self, batch, reply):
        self._validate(batch)
        response = Return(batch, reply)
        name = response.answer["job"]
        if any(r.answer["job"] == name for r in self._history) or any(
            k == name for k, _, _ in self.initial._origins
        ):
            raise ValueError("A job cannot be charged or used twice")
        self._history.append(response)
        self._pending = None
        self._forecast = None
        self._cache = None

    def resume(self, reply):
        if self._pending is None:
            raise ValueError("No pending request")
        self._record(self._pending, reply)
        return self.inspect()

    def run(self, result, acquire, *, checkpoint=None):
        """Continue one comparison with a user-supplied, token-idempotent backend."""
        if checkpoint is not None and Path(checkpoint).exists() and read(checkpoint) != self.dump():
            raise FileExistsError("Load the existing study or use another checkpoint")
        while (ticket := self.ask(result)) is not None:
            if checkpoint is not None:
                self.save(checkpoint, replace=True)
            reply = acquire(ticket)
            self._record(ticket, reply)
            if checkpoint is not None:
                self.save(checkpoint, replace=True)
            result = self.inspect()
        if checkpoint is not None:
            self.save(checkpoint, replace=True)
        return result

    def dump(self):
        data = dict(
            format="blackout.lab/2",
            initial=self.initial.digest,
            config=dict(
                alpha=self.alpha,
                budget=self.budget,
                batch=self.batch,
                tv=self.tv,
                calibration_shots=self.calibration_shots,
                max_rank=self.max_rank,
                steps=self.steps,
                allowed=None if self.allowed is None else [list(x) for x in self.allowed],
            ),
            history=[r.dump() for r in self._history],
            question=None if self._question is None else asdict(self._question),
            pending=self._pending.dump() if self._pending is not None else None,
        )
        return _copy({**data, "sha256": fingerprint(data)})

    def save(self, path, *, replace=False):
        """Save the control state. Raw input logs stay outside checkpoints."""
        return write(path, self.dump(), replace=replace)

    @classmethod
    def load(cls, path, log):
        return cls.from_dict(read(path), log)

    @classmethod
    def from_dict(cls, doc, log):
        data = dict(doc)
        strict(data, "format initial config history question pending sha256".split())
        expected = data.pop("sha256")
        if (
            data["format"] != "blackout.lab/2"
            or expected != fingerprint(data)
            or data["initial"] != log.digest
        ):
            raise ValueError("Changed checkpoint or different source data")
        obj = cls(log, **data["config"])
        for row in data["history"]:
            strict(row, ("batch", "reply"))
            obj._record(Batch.from_dict(row["batch"], log.wires), row["reply"])
        if data["question"] is not None:
            obj._question = Question.from_dict(data["question"], log.wires)
        if data["pending"] is not None:
            obj._pending = Batch.from_dict(data["pending"], log.wires)
            obj._validate(obj._pending)
            if obj._question is None or obj._pending.query != obj._question.digest:
                raise ValueError("Wrong pending question")
        if expected != obj.dump()["sha256"]:
            raise ValueError("Replay differs")
        return obj
