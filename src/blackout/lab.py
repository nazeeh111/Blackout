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

from ._confidence import oscillation_price, payment
from ._io import fingerprint, read, real, strict, whole, write
from ._register import Register, moment_space
from .experiment import Batch, Evidence, Question, Return, coefficients, outward, score_bounds
from .hybrid import Hybrid, HybridBatch, HybridReturn
from .joint import JointBatch, JointDesign, JointReturn
from .parity import ParityLog
from .shadows import Shadows
from .strata import Allocation, Strata, StratifiedReturn
from .trial import Trial, TrialReturn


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


def _witness(result, region, h):
    obj = dict(
        coefficients=result.weights.tolist(),
        score=result.score.tolist(),
        bounds=list(result.bounds),
        price=result.price,
        states=result.states.tolist() if result.states is not None else None,
        inner=result.inner,
        iterations=result.steps,
    )
    space = region.space
    if isinstance(space, Register):
        # Split the operator bound. Each shift can be checked with a
        # separate small positivity test in the independent verifier.
        residual = h - result.score
        vectors = np.stack([residual, -residual]) - result.weights @ region.a
        shares = space.maxima(vectors)
        guard = math.hypot(*h) / len(space.blocks)
        for j, s in enumerate(space.slices):
            shares[:, j] += 2e-11 * (guard + abs(vectors[:, s]).sum(axis=1))
        obj["shares"] = shares.tolist()
    return obj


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
        anytime=False,
    ):
        if not isinstance(log, (Shadows, ParityLog)):
            raise TypeError("Use a Shadows or ParityLog archive")
        if type(anytime) is not bool:
            raise ValueError("Specify anytime as a boolean")
        self.anytime = anytime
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
        self._offers = {}
        self._offline = None
        self._history = []
        self._reservation = None
        self._pending = None
        self._question = None
        self._forecast = None
        self._cache = None

    @classmethod
    def empty(cls, wires, *, source, provenance="external-unverified", **options):
        shape = (0, whole(wires, "wires", 1, 65536))
        blank = np.empty(shape, dtype="i1")
        return cls(Shadows(blank, blank, source=source, run="empty", provenance=provenance), **options)

    def _install(self, plan):
        from .replay import ArchiveScores

        if self._history or self.pending is not None or self._offline is not None:
            raise ValueError("A lock precedes all acquisitions")
        self._offline = ArchiveScores(self.initial, self._config(), _copy(plan))
        self._cache = None

    @classmethod
    def replay(cls, log, *, pilot, select, **options):
        """Commit directions on a chronological pilot. The suffix must be unseen."""
        from .replay import replay

        return replay(cls, log, pilot, select, **options)

    def lock(self, *goals, shots):
        """Commit pilot directions before opening a separate fixed validation log."""
        from .replay import lock

        return lock(self, *goals, shots=shots)

    @property
    def readings(self):
        return () if self._offline is None else self._offline.readings

    @property
    def _fresh_alpha(self):
        return self.alpha if self._offline is None else self.alpha / 2

    @property
    def costs(self):
        calibration = self.initial.calibration_shots + sum(
            (r.calibration_paid if isinstance(r, StratifiedReturn) else r.batch.calibration_shots)
            for r in self._history
        )
        attempts = self.initial.n + sum(r.attempts for r in self._history)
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
            **(dict(queries=sum(len(r.jobs) for r in self._history)) if self.anytime else {}),
            rows_with_loss=initial_lost + sum(r.answer["lost"] for r in self._history),
        )

    @property
    def ledger(self):
        return self._ledger_at(len(self._history))

    def _ledger_at(self, k):
        whole(k, "acquisition prefix", 0, len(self._history))
        return fingerprint(
            dict(
                initial=self.initial.digest,
                alpha=self.alpha,
                tv=self.tv,
                history=[x.dump() for x in self._history[:k]],
                **(dict(lock=self._offline.proof["plan"]["token"]) if self._offline else {}),
                **(dict(anytime=True) if self.anytime else {}),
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
        return Evidence(self.initial, self._history, self.alpha, self.tv, self.readings)

    def _contract(self):
        return dict(
            archive_bias=self.initial.bias_bound,
            **(dict(lock=_copy(self._offline.proof)) if self._offline else {}),
            **(dict(anytime=True) if self.anytime else {}),
            tv=self.tv,
            origin=self.initial.provenance,
            archive_calibration=self.initial.calibration_shots,
            archive_lost=self.initial.rows_with_loss,
            batches=[
                _copy(r.contract(self.anytime))
                if isinstance(r, (TrialReturn, JointReturn, HybridReturn))
                else dict(
                    basis=list(r.batch.basis),
                    token=r.batch.token,
                    shots=r.attempts,
                    **(dict(queries=len(r.jobs), cap=r.batch.shots) if self.anytime else {}),
                    calibration=r.batch.calibration_shots,
                    lost=r.answer["lost"],
                    parity=r.batch.terms[0][0] if r.bits is None else None,
                )
                for r in self._history
            ],
        )

    def verify(self, document):
        """Check a certificate and reconcile its measurements with this study.

        A complete saved study can also check earlier prefixes. This never
        solves the optimization again or sends a job to a device.
        """
        from ._reconcile import verify

        return verify(self, document)

    def _view(self, q):
        key = (self.ledger, q.digest)
        if self._cache is None or self._cache[0] != key:
            space = moment_space(
                [w for w, _ in q.terms] + list(q.anchors), self.initial.wires, max_rank=self.max_rank
            )
            obj = coefficients(q, space)
            region, words, proof = self.evidence.region(space)
            answer = region.solve(obj, steps=self.steps)[0]
            # A precommitted affine bound survives solver error and later
            # changes in the optimal coefficients. Always recompute it from
            # the current constraints instead of trusting a stored decision.
            if obj.any():
                if self._offline or any(
                    isinstance(x, (TrialReturn, JointReturn, HybridReturn)) for x in self._history
                ):
                    from .replay import transfer

                    answer = transfer(answer, obj, region, proof)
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
                contract=self._contract(),
                constraints=proof,
                center=region.center.tolist() if region.center is not None else None,
                witness=_witness(answer, region, obj),
            )
            if isinstance(space, Register):
                details["blocks"] = [b.size for b in space.blocks]
                if space.spins:
                    details["spins"] = space.spins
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

    def random_access(self, **options):
        """Train two decoders and check when a classical bit suffices."""
        from .access import random_access

        return random_access(self, **options)

    def receiver(self, **options):
        """Calibrate independent one-bit predictions against all X/Z menu rules."""
        from .receiver import receiver

        return receiver(self, **options)

    def align(self, observable, *, empirical=False):
        """Fit sign reversals and bound the value of more general local rotations."""
        from .alignment import align

        return align(self, observable, empirical=empirical)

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
        The generated algebra is checked against matching logged shots.
        Above the rank cap, compatible independent groups keep their own
        algebra. Fresh scores can still constrain the entire register.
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

    def validation(
        self,
        result,
        *,
        gain,
        miss=0.1,
        early=4096,
        chunk=64,
        balanced=0,
        block=2048,
        allocation="information",
        seed=None,
    ):
        """Confirm a frozen update with a quick bound and a priced fallback."""
        from .validation import Validation

        return Validation(
            self,
            result,
            gain=gain,
            miss=miss,
            early=early,
            chunk=chunk,
            balanced=balanced,
            block=block,
            allocation=allocation,
            seed=seed,
        )

    def power(self, result, *, gain, miss=0.1, reuse=True):
        """Price a randomized Pauli test of gain above this comparison's margin."""
        from .power import power

        return power(self, result, gain=gain, miss=miss, reuse=reuse)

    def screen(self, result, *, gain, miss=0.1, omit=None):
        """Price a one-sided shortcut. Only its power assumes the smaller gain."""
        from .power import screen

        return screen(self, result, gain=gain, miss=miss, omit=omit)

    def stratify(self, result, *, gain, shots=None, block=2048, allocation="information"):
        """Price an anytime allocation across distinct Pauli terms."""
        from .strata import stratify

        return stratify(self, result, gain=gain, shots=shots, block=block, allocation=allocation)

    def readout(self, result, *, gain, miss=0.1, overhead=0.0, entangler=0.0, pairs=None):
        """Choose the cheaper affordable product or paired readout for a frozen gain."""
        from .readout import price

        return price(
            self, result, gain=gain, miss=miss, overhead=overhead, entangler=entangler, pairs=pairs
        )

    def joint(
        self,
        result,
        *,
        gain,
        miss=0.1,
        disagreement=None,
        pairs=None,
        sequential=False,
        adaptive=False,
        matched=False,
    ):
        """Price an entangling readout for two equal-weight commuting terms."""
        from .joint import joint

        return joint(
            self,
            result,
            gain=gain,
            miss=miss,
            disagreement=disagreement,
            pairs=pairs,
            sequential=sequential,
            adaptive=adaptive,
            matched=matched,
        )

    def envelope(self, result, *, shots=None):
        """Derive a sharp one-setting lower bound for a commuting gain."""
        from .envelope import envelope

        return envelope(self, result, shots=shots)

    def start(self, plan, *, seed=None):
        """Commit a test or a one-sided envelope. Save before submitting."""
        from .envelope import Envelope, start
        from .readout import Readout
        from .trial import assign

        if isinstance(plan, Hybrid):
            from .hybrid import assign as assign_mixed

            return assign_mixed(self, plan, seed)

        if isinstance(plan, Readout):
            self.verify(plan)
            if not plan.affordable:
                raise ValueError(f"No readout to reserve ({plan.status})")
            plan = plan.plan

        if isinstance(plan, JointDesign):
            from .joint import start as start_joint

            return start_joint(self, plan, seed)

        if isinstance(plan, (Envelope, Allocation)):
            if seed is not None:
                raise ValueError("This schedule has no randomized assignment")
            return start(self, plan)

        return assign(self, plan, seed=seed)

    def _commit_test(self, batch, plan, question):
        """Retain the verified price privately until the counts arrive."""
        self._validate(batch)
        self._reservation = _copy(plan.dump())
        self._pending = batch
        self._question = question
        self._forecast = None
        return batch

    def _require_assignment(self, expected):
        """Never create, rerandomize or return a different assignment on restart."""
        if self.pending is None:
            raise ValueError("Expected a pending measurement")
        if isinstance(expected, str):
            if self.pending.token != expected:
                raise ValueError("Different pending assignment token")
        else:
            report = self.verify(expected)
            if report.get("execution", report.get("hybrid_execution")) != "assigned":
                raise ValueError("The expected experiment is not the pending assignment")
        return self.pending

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
        # The evidence ledger is independent of the device menu and
        # chosen algebra. Bind these before inheriting an exclusion or
        # reserving a score with directions indexed in the wrong basis.
        limit = max(0, min(self.batch, self.costs["remaining"] - self.calibration_shots))
        allowed = None if self.allowed is None else [list(x) for x in self.allowed]
        if plan.limit != limit or plan.forecast.proof["allowed"] != allowed:
            raise ValueError("Reprice for this measurement menu and cap")
        here = self._view(plan.comparison.question)[0].proof
        bound = plan.comparison.proof
        if any(
            here.get(k) != bound.get(k) for k in ("words", "constraints", "blocks", "spins", "contract")
        ):
            raise ValueError("Reprice with this lab's retained observables")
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
        if shots is not None:
            return self._plan(result, shots)
        # Ranking candidates and committing the winner should not solve
        # the same optimization twice. Never share a mutable proof.
        key = (result.ledger, result.question.digest)
        if key in self._offers:
            saved = self._offers[key]
            return replace(saved, proof=_copy(saved.proof)) if saved else None
        offer = self._plan(result, None)
        if len(self._offers) >= 2:
            del self._offers[next(iter(self._offers))]
        self._offers[key] = replace(offer, proof=_copy(offer.proof)) if offer else None
        return offer

    def _plan(self, result, shots):
        current, region, h = self._view(result.question)
        if current.status != "unresolved" or not h.any():
            return None
        available = min(self.batch, self.costs["remaining"] - self.calibration_shots)
        if shots is not None:
            available = whole(shots, "shots", 1, available)
        if available < 1:
            return None
        price = payment(self._fresh_alpha, len(self._history) + 1)
        risk = oscillation_price(price / 2 if self.anytime else price, available, self.tv)
        space = region.space
        if risk >= 1.0:
            return None
        if isinstance(space, Register) and self.allowed is None:
            from ._product import design

            plan = design(
                region, h, risk, self.steps, np.asarray(current.proof["witness"]["coefficients"])
            )
            row, basis, best = plan.row, plan.basis, plan.option
            alternatives, lower, options = plan.alternatives, plan.floor, plan.options
        else:
            profiles = space.profiles(self.allowed)
            if not profiles:
                return None
            rows = region.solve(h, profiles=profiles, price=risk, steps=self.steps)
            best = min(range(len(rows)), key=lambda i: rows[i].outer)
            row, basis = rows[best], profiles[best].basis
            alternatives = [
                dict(
                    basis=list(b.basis),
                    inner=v.inner,
                    states=v.states.tolist() if v.states is not None else None,
                )
                for b, v in zip(profiles, rows, strict=True)
            ]
            options = len(rows)
            lower = min(v.inner for v in rows) if all(v.inner is not None for v in rows) else None
        # Skip a useless query when the certified width cannot contract.
        tolerance = 1.0e-10 * math.hypot(*h)
        fixed = 2 * current.question.approximation
        guard = 2.0e-9 * (
            math.hypot(*h) + abs(row.score).sum() + abs(row.weights).sum()
        ) + 4 * math.ulp(current.question.offset)
        if (
            row.price <= risk * tolerance
            or row.outer + fixed + guard >= current.upper - current.lower - tolerance
        ):
            return None
        terms = tuple((w, float(x)) for w, x in zip(space.words, row.score, strict=True) if x)
        ticket = Batch(
            self.initial.source,
            self.ledger,
            len(self._history) + 1,
            basis,
            available,
            self.calibration_shots,
            self.tv,
            price,
            terms,
            *score_bounds(terms, space.wires),
            current.question.digest,
            tuple(tuple(map(float, v)) for v in row.weights),
            (
                float(
                    row.bounds[0]
                    + current.question.offset
                    - current.question.approximation
                    - current.question.margin
                    - guard
                ),
                float(
                    row.bounds[1]
                    + current.question.offset
                    + current.question.approximation
                    - current.question.margin
                    + guard
                ),
            )
            if self.anytime
            else None,
        )
        if lower is not None:
            lower += fixed
        proof = dict(
            comparison=current.dump(),
            allowed=None if self.allowed is None else [list(x) for x in self.allowed],
            option=best,
            price=risk,
            numeric_guard=float(guard),
            witness=_witness(row, region, h),
            alternatives=alternatives,
        )
        return Forecast(
            ticket,
            current.upper - current.lower,
            float(row.outer + fixed + guard),
            lower,
            options,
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
        if isinstance(batch, HybridBatch):
            batch.validate(self)
            incompatible = False
        elif isinstance(batch, JointBatch):
            batch.require_assignment()
            incompatible = (
                batch.calibration_shots != self.calibration_shots
                or not self.anytime
                or self.allowed is not None
                or batch.wires != self.initial.wires
                or batch.sampling == "simulation"
                and self.initial.provenance != "simulation"
            )
        elif isinstance(batch, (Trial, Strata)):
            incompatible = (
                batch.calibration != self.calibration_shots
                or isinstance(batch, Strata)
                and not self.anytime
                or isinstance(batch, Trial)
                and batch.sampling == "simulation"
                and self.initial.provenance != "simulation"
                or self.allowed is not None
                and any(row not in self.allowed for row in batch.bases)
            )
        else:
            incompatible = (
                batch.calibration_shots != self.calibration_shots
                or (batch.stopping is not None) != self.anytime
                or self.allowed is not None
                and batch.basis not in self.allowed
            )
        if (
            batch.ledger != self.ledger
            or batch.source != self.initial.source
            or batch.round != len(self._history) + 1
            or batch.cost > self.costs["remaining"]
            or batch.shots > self.batch
            or batch.tv != self.tv
            or batch.alpha != payment(self._fresh_alpha, batch.round)
            or incompatible
        ):
            raise ValueError("Detached, incompatible or over-budget measurement")

    def _record(self, batch, reply):
        self._validate(batch)
        if isinstance(batch, HybridBatch):
            response = HybridReturn(batch, reply)
        elif isinstance(batch, JointBatch):
            response = JointReturn(batch, reply)
        elif isinstance(batch, Strata):
            response = StratifiedReturn(batch, reply)
        elif isinstance(batch, Trial):
            response = TrialReturn(batch, reply)
        else:
            response = Return(batch, reply)
        used = {name for r in self._history for name in r.jobs}
        used.update(k for k, _, _ in self.initial._origins)
        if not used.isdisjoint(response.jobs):
            raise ValueError("A job cannot be charged or used twice")
        self._history.append(response)
        self._offers.clear()
        self._reservation = None
        self._pending = None
        self._forecast = None
        self._cache = None

    def _preview(self, reply):
        """Temporary prefix view. The live study still owns the only ticket."""
        from copy import copy

        if (
            self._pending is None
            or isinstance(self._pending, (Trial, Strata, HybridBatch))
            or not self.anytime
        ):
            raise ValueError("Preview requires a pending sequential batch")
        trial = copy(self)
        trial._history = list(self._history)
        trial._offers = {}
        trial._record(self._pending, reply)
        return trial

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

    def _config(self):
        return dict(
            alpha=self.alpha,
            budget=self.budget,
            batch=self.batch,
            tv=self.tv,
            calibration_shots=self.calibration_shots,
            max_rank=self.max_rank,
            **(dict(anytime=True) if self.anytime else {}),
            steps=self.steps,
            allowed=None if self.allowed is None else [list(x) for x in self.allowed],
        )

    def dump(self):
        data = dict(
            format="blackout.lab/2",
            initial=self.initial.digest,
            config=self._config(),
            history=[r.dump() for r in self._history],
            **(dict(lock=self._offline.proof["plan"]) if self._offline else {}),
            question=None if self._question is None else asdict(self._question),
            pending=self._pending.dump() if self._pending is not None else None,
            **(dict(reservation=self._reservation) if self._reservation is not None else {}),
        )
        return _copy({**data, "sha256": fingerprint(data)})

    def save(self, path, *, replace=False):
        """Save the control state. Raw input logs stay outside checkpoints."""
        return write(path, self.dump(), replace=replace)

    @classmethod
    def load(cls, path, log, *, expected=None):
        """Reconcile a pending priced test before exposing its jobs.

        Pass expected=offer to match an independently retained price or
        expected=ticket.token to require the exact randomized assignment.
        """
        return cls.from_dict(read(path), log, expected=expected)

    @classmethod
    def from_dict(cls, doc, log, *, expected=None):
        data = dict(doc)
        strict(
            data,
            (
                "format initial config history question pending sha256"
                + (" lock" if "lock" in data else "")
                + (" reservation" if "reservation" in data else "")
            ).split(),
        )
        checksum = data.pop("sha256")
        if (
            data["format"] != "blackout.lab/2"
            or checksum != fingerprint(data)
            or data["initial"] != log.digest
        ):
            raise ValueError("Changed checkpoint or different source data")
        obj = cls(log, **data["config"])
        if "lock" in data:
            obj._install(data["lock"])

        def restore(batch):
            ticket = {
                "blackout.trial/1": Trial,
                "blackout.strata/1": Strata,
                "blackout.joint-batch/1": JointBatch,
                "blackout.hybrid-batch/1": HybridBatch,
            }.get(batch.get("format"), Batch)
            return ticket.from_dict(batch, log.wires)

        for row in data["history"]:
            strict(row, ("batch", "reply"))
            obj._record(restore(row["batch"]), row["reply"])
        if data["question"] is not None:
            obj._question = Question.from_dict(data["question"], log.wires)
        if data["pending"] is not None:
            obj._pending = restore(data["pending"])
            obj._validate(obj._pending)
            if obj._question is None or obj._pending.query != obj._question.digest:
                raise ValueError("Wrong pending question")
            if isinstance(obj._pending, HybridBatch):
                obj._pending.instrument.check_question(obj._question)
            if isinstance(obj._pending, JointBatch):
                obj._pending.check_question(obj._question)
        # These assignment types were added after 2.0. Ordinary 2.0
        # checkpoints have no quote and keep their original representation.
        formats = {
            HybridBatch: "blackout.hybrid/1",
            JointBatch: "blackout.joint/1",
            Trial: "blackout.power/1",
        }
        kind = formats.get(type(obj.pending))
        if kind:
            quote = data.get("reservation")
            if not isinstance(quote, dict) or quote.get("format") != kind:
                raise ValueError("Missing or incompatible pending reservation")
            obj._require_assignment(quote)
            obj._reservation = _copy(quote)
        if checksum != obj.dump()["sha256"]:
            raise ValueError("Replay differs")
        if expected is not None:
            obj._require_assignment(expected)
        return obj
