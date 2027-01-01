"""Price a one-sided update test at a requested power.

Each copy measures one Pauli term sampled in proportion to the absolute
residual coefficients. In some experiments all possible detector settings
are less informative than a single coin. In those cases a matching pair
of physical states certifies the minimum number of copies, even against
adaptive measurement selection. See docs/power.md.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from fractions import Fraction as F

from ._binomial import Test, design
from ._confidence import payment
from ._io import real, write
from .circuits import locals_of, parse


@dataclass(frozen=True)
class Power:
    """A test specification. No randomness has been drawn yet."""

    comparison: object
    gain: float
    miss: float
    alpha: float
    allowed: tuple | None
    calibration: int
    cap: int
    terms: tuple
    bases: tuple
    test: Test | None
    witness: dict | None
    status: str

    @property
    def omitted(self):
        """Words priced at their worst physical signs in a conditional screen."""
        if self.status != "screen":
            return ()
        kept = dict(self.terms)
        return tuple(w for w, _ in self.comparison.question.terms if w not in kept)

    @property
    def shots(self):
        return self.test.shots if self.test else None

    @property
    def cost_ceiling(self):
        if self.test:
            return self.shots + self.calibration * min(self.shots, len(self.terms))
        return None

    @property
    def affordable(self):
        return bool(
            self.test
            and self.shots <= self.cap
            and self.cost_ceiling <= self.comparison.costs["remaining"]
        )

    def dump(self):
        from .lab import _copy

        return _copy(
            {
                **asdict(self),
                "format": "blackout.power/1",
                "comparison": self.comparison.dump(),
                "cost_ceiling": self.cost_ceiling,
                "affordable": self.affordable,
            }
        )

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)


def _setting(word, wires, allowed):
    sites = [(j, "XYZ".index(a)) for j, a in locals_of(parse(word, wires))]
    if allowed is None:
        out = [2] * wires
        for j, axis in sites:
            out[j] = axis
        return tuple(out)
    return next((row for row in allowed if all(row[j] == a for j, a in sites)), None)


def _candidates(lab, comparison, gain, miss, alpha, settings, reuse, screen):
    """Drop unseen terms only by paying their entire residual uncertainty.

    At a fixed mass the smallest interval widths are the cheapest terms
    to remove. Search prefixes, including every measurable term, and
    price the leading proposals with the actual binomial test.
    """
    q = comparison.question
    endpoints = dict.fromkeys((w for w, _ in q.terms), (-1.0, 1.0))
    for row in comparison.proof["constraints"]:
        if row["kind"] == "parity" and row["word"] in endpoints:
            w = row["word"]
            lo, hi = endpoints[w]
            endpoints[w] = max(lo, row["lower"]), min(hi, row["upper"])
    order = []
    for j, (w, x) in enumerate(q.terms):
        lo, hi = sorted(F(x) * F(v) for v in endpoints[w])
        width = (hi - lo) / abs(F(x))
        if screen is not None and w in screen:
            lo = hi = -abs(F(x))
        order.append(
            (settings[w] is not None and (screen is None or w not in screen), width, j, lo, hi)
        )
    order.sort()
    low = high = F(q.offset)
    shift = F(q.margin)
    mass = sum(abs(F(x)) for w, x in q.terms)
    error = F(q.approximation)
    tv = F(lab.tv)
    options = []
    for r, (seen, _, j, lo, hi) in enumerate(order):
        if seen and (reuse or r == 0 or (screen and r == len(screen))):
            a = (1 + (shift + error - low) / mass) / 2 + tv
            b = (1 + (shift + F(gain) - error - high) / mass) / 2 - tv
            if 0 <= a < b <= 1:
                distance = (math.sqrt(b) - math.sqrt(a)) ** 2 + (
                    math.sqrt(1 - a) - math.sqrt(1 - b)
                ) ** 2
                options.append((-distance, r, a, b))
        low += lo
        high += hi
        mass -= abs(F(q.terms[j][1]))
    if not options:
        return
    # Always include the unpruned option when available.
    for _, r, a, b in dict.fromkeys([options[0], *sorted(options)[:4]]):
        drop = {j for _, _, j, _, _ in order[:r]}
        terms = tuple(v for j, v in enumerate(q.terms) if j not in drop)
        if math.hypot(*(v for _, v in terms)) < 1e-250:
            continue
        result = design(a, b, alpha, miss)
        if result:
            yield terms, tuple(settings[w] for w, _ in terms), result


def _witness(plan, region, hidden):
    """Witness search is optional. Only the independent checker can promote a claim."""
    from .audit import check

    words = region.space.words
    candidates = []
    if hidden:
        center = region.center
        fixed = [[w, float(v)] for w, v in zip(words, center, strict=True) if v and w not in hidden]
        candidates.append(("blind", dict(vary=hidden, fixed=fixed)))
        if fixed:
            candidates.append(("blind", dict(vary=hidden, fixed=[])))
    if plan.terms:
        candidates.append(("minimum", dict(vary=[w for w, _ in plan.terms], fixed=[])))
    candidates.append(("blind", dict(vary=[w for w, _ in plan.comparison.question.terms], fixed=[])))
    for status, proof in candidates:
        trial = replace(plan, status=status, witness=proof)
        try:
            check(trial.dump())
        except (ValueError, ArithmeticError):
            continue
        return trial
    return plan


def power(lab, result, *, gain, miss=0.1, reuse=True, screen=None):
    """Size a fixed test against gain above the margin with miss probability <= miss."""
    if result.ledger != lab.ledger:
        raise ValueError("Refresh the comparison before pricing a test")
    c, region, _ = lab._view(result.question)
    if c.status != "unresolved" or not c.question.terms or region.center is None:
        raise ValueError("Choose an unresolved nonconstant comparison with a feasible archive")
    gain = real(gain, "gain", 0.0, 1e100)
    miss = real(miss, "miss probability", 1e-12, 0.5)
    if not gain:
        raise ValueError("A positive gain above the margin is required")
    if len(c.question.terms) > 1024:
        raise ValueError("Use up to 1024 nonconstant terms per test")
    alpha = payment(lab._fresh_alpha, c.costs["acquisitions"] + 1)
    if type(reuse) is not bool:
        raise ValueError("Specify reuse as a boolean")
    settings = {w: _setting(w, lab.initial.wires, lab.allowed) for w, _ in c.question.terms}
    plan = Power(
        c,
        gain,
        miss,
        alpha,
        lab.allowed,
        lab.calibration_shots,
        lab.batch,
        (),
        (),
        None,
        None,
        "unpriced",
    )
    if screen is not None and any(v is None and w not in screen for w, v in settings.items()):
        return None
    for terms, bases, test in _candidates(lab, c, gain, miss, alpha, settings, reuse, screen):
        candidate = replace(plan, terms=terms, bases=bases, test=test, status="sufficient")
        if plan.test is None or (not plan.affordable, plan.cost_ceiling) > (
            not candidate.affordable,
            candidate.cost_ceiling,
        ):
            plan = candidate
    if screen is not None:
        return replace(plan, status="screen") if plan.test else None
    return _witness(plan, region, [w for w, row in settings.items() if row is None])


def screen(lab, result, *, gain, miss=0.1, omit=None):
    """Seek a fast sufficient condition without assuming a favorable model.

    A screen always charges omitted terms at their full adverse sign. Its
    advertised power concerns this smaller gain, not every improving source.
    The pilot chooses the question only. It never supplies the test statistic.
    """
    if result.ledger != lab.ledger:
        raise ValueError("Refresh the comparison before choosing a screen")
    terms = dict(result.question.terms)
    if omit is None:
        evidence = lab.evidence
        candidates = []
        for w, x in terms.items():
            row = evidence.word(parse(w, lab.initial.wires))
            if (
                row["matches"]
                and not row["lost"]
                and row["signed"] == -math.copysign(row["matches"], x)
            ):
                candidates.append(w)
    else:
        candidates = [omit] if isinstance(omit, str) else list(omit)
        if len(set(candidates)) != len(candidates) or not set(candidates) <= set(terms):
            raise ValueError("Name distinct words of the proposed gain")
    if not candidates or len(candidates) == len(terms):
        return None
    return power(lab, result, gain=gain, miss=miss, reuse=False, screen=frozenset(candidates))
