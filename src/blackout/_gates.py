"""How many copies must use entangling readout under a hard copy cap?"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache

import numpy as np

from ._io import whole, write
from ._matched import _bands, _curve


@dataclass(frozen=True)
class GateBudget:
    design: object
    copies: int
    excluded: int | None
    multiplier: float
    bounds: tuple
    hybrid: object | None = None

    @property
    def floor(self):
        """Lower bound on required full readouts. None means too few copies."""
        if self.excluded == self.copies:
            return None
        return 0 if self.excluded is None else self.excluded + 1

    @property
    def sufficient(self):
        """Full readouts in an available design, counted within the copy cap."""
        if self.hybrid is not None:
            return self.hybrid.paired
        p = self.design
        if p.batch.tv == 0 and p.local_shots is not None and p.local_shots <= self.copies:
            return 0
        return p.shots if p.shots <= self.copies else None

    def refine(self, steps=8):
        """Search for a gate-saving feasible split. Only the upper end changes."""
        whole(steps, "refinement steps", 0, 24)
        if self.floor is None or self.sufficient == 0 or not self.design.matched:
            return self
        left = max(0, self.floor - 1)
        right = self.sufficient or self.copies
        best = self
        for _ in range(steps):
            if right - left < 2:
                break
            j = (left + right) // 2
            offer = self.design.mix(copies=self.copies, gates=j * len(self.design.batch.pairs))
            if offer is None:
                # Not a mathematical exclusion. Use this only as a search hint.
                left = j
            else:
                right = j
                best = replace(self, hybrid=offer)
        return best

    def classify(self, gates):
        """Answer for a cap on pairwise gates, excluding state preparation."""
        limit = whole(gates, "reserved two-site gates")
        width = len(self.design.batch.pairs)
        if self.floor is None or limit < width * self.floor:
            return "impossible"
        if self.sufficient is not None and limit >= width * self.sufficient:
            return "sufficient"
        return "open"

    def dump(self):
        mix = self.hybrid.dump() if self.hybrid else None
        if mix:
            del mix["design"]
        return dict(
            hybrid=mix,
            format="blackout.gates/1",
            design=self.design.dump(),
            copies=self.copies,
            excluded=self.excluded,
            multiplier=self.multiplier,
            bounds=list(self.bounds),
            floor=self.floor,
            sufficient=self.sufficient,
        )

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)


def _pairs(n, p, q):
    """Approximate masses and log likelihoods to propose a dual price."""
    if q == 1:
        # Other counts carry no positive alternative mass.
        return np.array([p**n]), np.ones(1), np.array([-n * math.log(p)])
    (i, x), (j, y) = _curve(n, p), _curve(n, q)
    a = min(i, j)
    b = max(i + len(x), j + len(y))
    base = np.zeros(b - a)
    alt = np.zeros(b - a)
    base[i - a : i - a + len(x)] = -np.diff(x, append=0.0)
    alt[j - a : j - a + len(y)] = -np.diff(y, append=0.0)
    score = np.arange(a, b) * math.log(q / p) + (n - np.arange(a, b)) * math.log((1 - q) / (1 - p))
    active = (base > 0) | (alt > 0)
    return base[active], alt[active], score[active]


def _value(n, j, delta, rate, tv, alpha):
    local, target, likelihood = _pairs(n - j, 0.5 + tv, 0.5 + delta / 2 - tv)
    left = np.cumsum(local[::-1])[::-1]
    right = np.cumsum(target[::-1])[::-1]
    null, signal = np.append(left, 0.0), np.append(right, 0.0)
    # For a fixed number of joint measurements, condition on the number
    # of disagreements and give the learner the top count in each band.
    step = max(1, math.ceil(math.sqrt(j * float(rate * (1 - rate))) / 8))
    bands = _bands(j, rate, step)
    p, q = 0.5 + tv / float(rate), min(1.0, 0.5 + (delta / 2 - tv) / float(rate))
    parts = []
    for _, k, w in bands:
        if w < 1.0e-14:
            continue
        u, v, values = _pairs(k, p, q)
        parts.append((u * w, v * w, values))
    a, b, lr = (np.concatenate(col) for col in zip(*parts, strict=True))
    # Null size is monotone in log price. This search is just a hint.
    small, big = -50.0, -math.log(alpha)
    for _ in range(35):
        z = (small + big) / 2
        index = np.searchsorted(likelihood, z - lr, side="right")
        if np.sum(a * null[index]) > alpha:
            small = z
        else:
            big = z
    price = math.exp(big)
    at = np.searchsorted(likelihood, big - lr, side="right")
    bound = float(np.sum(b * signal[at]) + price * (alpha - np.sum(a * null[at])))
    return bound, price, tuple(x[1] for x in bands)


@lru_cache(maxsize=128)
def _find(n, delta, rate, tv, alpha, miss):
    lower, upper = -1, n + 1
    best = (None, 0.0, ())
    while upper - lower > 1:
        j = (lower + upper) // 2
        bound, price, ends = _value(n, j, float(delta), rate, tv, alpha)
        if bound < 1 - miss - 1.0e-9:
            lower = j
            best = (j, price, ends)
        else:
            upper = j
    return best


def gate_budget(plan, copies):
    """Bound committed gate use across all classically adaptive mixtures."""
    from .audit import check

    whole(copies, "physical copy cap", 1, 10**6)
    check(plan.dump())
    q = plan.comparison.question
    if plan.comparison.costs["measurements"] or q.approximation or plan.condition == "measured":
        raise ValueError("Use a fresh, exact two-sign question without pilot measurements")
    delta = Fraction(plan.gain) / (2 * abs(Fraction(q.terms[0][1])))
    r = Fraction(plan.disagreement)
    if delta <= 4 * Fraction(plan.batch.tv) or float(delta) < 1e-6:
        raise ValueError("The target is outside the supported noise or search range")
    if plan.batch.tv == 0 and plan.local_shots is not None and plan.local_shots <= copies:
        return GateBudget(plan, copies, None, 0.0, ())
    proposal = _find(copies, delta, r, plan.batch.tv, plan.batch.alpha, plan.miss)
    result = GateBudget(plan, copies, *proposal)
    # The independent integer test decides if the floating search was useful.
    check(result.dump())
    return result
