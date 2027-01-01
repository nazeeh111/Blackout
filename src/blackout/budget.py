"""Invert the common-score width criterion. Reuse a witness across shot counts."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from ._confidence import oscillation_price, payment
from ._io import real, whole, write


@dataclass(frozen=True)
class Budget:
    comparison: object
    target: float
    limit: int
    forecast: object | None
    excluded: int | None
    predecessor: dict | None
    searches: int

    @property
    def shots(self):
        if self.comparison.upper - self.comparison.lower <= self.target:
            return 0
        return self.forecast.batch.shots if self.forecast else None

    @property
    def total(self):
        return self.forecast.batch.cost if self.forecast is not None else self.shots

    @property
    def status(self):
        if self.shots == 0:
            return "satisfied"
        if self.forecast:
            if self.excluded == self.shots - 1:
                return "minimum"
            return "feasible"
        return "insufficient" if self.excluded == self.limit else "undetermined"

    def dump(self):
        return dict(
            format="blackout.budget/2",
            comparison=self.comparison.dump(),
            target=self.target,
            limit=self.limit,
            forecast=self.forecast.dump() if self.forecast else None,
            excluded=self.excluded,
            predecessor=self.predecessor,
            searches=self.searches,
            shots=self.shots,
            total=self.total,
            status=self.status,
        )

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)


def _cheaper(offer, target):
    """A fixed score and two witnesses give a feasible line in kappa."""
    if offer is None or offer.guaranteed_width > target:
        return None
    batch = offer.batch
    span = batch.maximum - batch.minimum
    base = offer.guaranteed_width - offer.proof["witness"]["price"]
    left, right = 1, batch.shots
    while left < right:
        mid = (left + right) // 2
        price = oscillation_price(batch.fixed_alpha, mid, batch.tv)
        if base + span * price <= target:
            right = mid
        else:
            left = mid + 1
    if left == batch.shots:
        return offer
    # Reducing n only relaxes each inner TV constraint, leaving every
    # old lower witness valid. The signal is unchanged.
    risk = oscillation_price(batch.fixed_alpha, left, batch.tv)
    proof = {**offer.proof, "price": risk, "witness": {**offer.proof["witness"], "price": span * risk}}
    return replace(
        offer, batch=replace(batch, shots=left), proof=proof, guaranteed_width=base + span * risk
    )


def _floor(offer):
    return dict(
        allowed=offer.proof["allowed"],
        alternatives=offer.proof["alternatives"],
        alpha=offer.batch.alpha,
        tv=offer.batch.tv,
    )


def minimum(lab, result, width, *, searches=12):
    """Bracket the fewest attempts for one planned common score.

    The result is numerically witnessed. An approximate optimizer cannot
    turn a missing proof into a claim of minimality or impossibility.
    """
    target = real(width, "width", 0.0)
    whole(searches, "searches", 1, 40)
    if result.ledger != lab.ledger:
        raise ValueError("Stale comparison")
    result = lab._view(result.question)[0]
    if result.status in ("conflict", "unchecked"):
        raise ValueError("Inconsistent or unchecked archive")
    limit = max(0, min(lab.batch, lab.costs["remaining"] - lab.calibration_shots))
    if result.upper - result.lower <= target:
        return Budget(result, target, limit, None, None, None, 0)
    if result.status != "unresolved":
        raise ValueError("This decision is already settled. No extra acquisition is scheduled.")
    allowance = 1.0e-7 * math.hypot(*(v for _, v in result.question.terms))
    excluded = None
    witness = None
    if (
        result.inner_width is not None
        and result.inner_width + 2 * result.question.approximation > target + allowance
    ):
        # The stored pair also rules out every n for which kappa saturates.
        excluded = 0
        if limit:
            p = payment(lab._fresh_alpha, lab.costs["acquisitions"] + 1)
            if lab.anytime:
                p /= 2
            while excluded < limit and oscillation_price(p, excluded + 1, lab.tv) >= 1.0:
                if 2 * lab.tv >= 1.0:
                    excluded = limit
                else:
                    cutoff = math.floor(2 * math.log(2 / p) / (1.0 - 2 * lab.tv) ** 2)
                    excluded = min(limit, max(excluded + 1, cutoff - 1))
        witness = {"no_information": True}
    best = None
    left = 1 if excluded is None else excluded + 1
    right = limit
    count = 0
    while left <= right and count < searches:
        n = limit if count == 0 else (right if best and count == 1 else (left + right) // 2)
        offer = lab.plan(result, shots=n)
        count += 1
        if offer is None:
            # A non-contracting numerical iterate proves nothing.
            left = n + 1
            continue
        choice = _cheaper(offer, target)
        if choice:
            if best is None or choice.batch.shots < best.batch.shots:
                best = choice
            right = min(right, choice.batch.shots - 1)
        else:
            if offer.lower_limit is not None and offer.lower_limit > target + allowance:
                if excluded is None or n > excluded:
                    excluded = n
                    witness = _floor(offer)
            left = n + 1
    plan = Budget(result, target, limit, best, excluded, witness, count)
    if excluded is not None:
        from .audit import UnverifiedExclusion, check

        try:
            check(plan.dump())
        except UnverifiedExclusion:
            # Preserve a feasible upper cost without certifying a lower
            # bound on the strength of a nearly feasible numerical pair.
            plan = replace(plan, excluded=None, predecessor=None)
    return plan
