"""Choose a fixed readout before seeing any of its outcomes."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from ._io import real, write
from .experiment import outward
from .joint import JointDesign
from .power import Power


def _ceiling(local):
    """Upper limit above the margin using only simultaneous parity information."""
    from .circuits import word_name
    from .joint import _combine

    q = local.comparison.question
    base = Fraction(q.offset) - Fraction(q.margin) + Fraction(q.approximation)
    bounds = {}
    for row in local.comparison.proof["constraints"]:
        if row["kind"] == "parity":
            k = row["word"]
            lo, hi = bounds.get(k, (-1, 1))
            bounds[k] = max(lo, row["lower"]), min(hi, row["upper"])
    delta = Fraction()
    for k, w in q.terms:
        a, b = bounds.get(k, (-1, 1))
        delta += Fraction(w) * Fraction(b if w > 0 else a)
    if len(q.terms) == 2:
        (_, x), (_, y) = q.terms
        if abs(x) == abs(y):
            try:
                code, phase, _ = _combine(q.terms, local.comparison.proof["wires"])
            except ValueError:
                pass
            else:
                lo, hi = bounds.get(word_name(code), (-1, 1))
                sign = phase if (x > 0) == (y > 0) else -phase
                delta = min(delta, abs(Fraction(x)) * (1 + Fraction(hi if sign > 0 else -lo)))
    return outward(base + delta, True)


@dataclass(frozen=True)
class Readout:
    """A product option and, if supported, a matched entangling option."""

    local: Power
    joint: JointDesign | None
    miss: float
    overhead: float
    entangler: float

    @property
    def ceiling(self):
        return _ceiling(self.local)

    @property
    def status(self):
        if self.ceiling < self.local.gain:
            return "below_target"
        if self.selected is not None:
            return "priced"
        return "over_budget" if self.local.test or self.joint else "unpriced"

    @property
    def selected(self):
        """Minimize the worst bill among the supplied affordable designs."""
        if self.ceiling < self.local.gain:
            return None
        local = self.local
        joint = self.joint
        if not joint or not joint.affordable:
            return "local" if local.affordable else None
        if not local.affordable:
            return "joint"
        jobs = min(local.shots, len(local.terms))
        extra = Fraction(self.entangler) * joint.shots * len(joint.batch.pairs)
        saving = local.cost_ceiling - joint.batch.cost + (jobs - 1) * Fraction(self.overhead)
        return "joint" if saving > extra else "local"

    @property
    def plan(self):
        chosen = self.selected
        return getattr(self, chosen) if chosen else None

    @property
    def affordable(self):
        return self.plan is not None

    @property
    def shots(self):
        return self.plan.shots if self.affordable else None

    def dump(self):
        return dict(
            format="blackout.readout/1",
            miss=self.miss,
            overhead=self.overhead,
            entangler=self.entangler,
            selected=self.selected,
            ceiling=self.ceiling,
            status=self.status,
            local=self.local.dump(),
            joint=self.joint.dump() if self.joint else None,
        )

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)


def price(lab, result, *, gain, miss=0.1, overhead=0.0, entangler=0.0, pairs=None):
    """Compare fixed-cap instruments under one error ceiling and billing model."""
    miss = real(miss, "miss", 1e-12, 0.5)
    overhead = real(overhead, "per-job overhead", 0, 1e12)
    entangler = real(entangler, "entangler surcharge", 0, 1e12)
    # Any data-dependent choice may spend the parity coverage allowance,
    # even if only some branches exploit a measured rate or prune terms.
    guard = lab.alpha / 4 if lab.costs["measurements"] else 0.0
    remaining = outward(Fraction(miss) - Fraction(guard), False)
    if remaining < 1e-12:
        raise ValueError("Miss allowance must cover archive failure (alpha / 4) and the new test")
    local = lab.power(result, gain=gain, miss=remaining)
    joint = None
    if lab.anytime and lab.allowed is None:
        joint = lab.joint(result, gain=gain, miss=remaining, matched=True, pairs=pairs)
    elif pairs is not None:
        raise ValueError("A pair layout requires anytime=True without a product-only menu")
    return Readout(local, joint, miss, overhead, entangler)
