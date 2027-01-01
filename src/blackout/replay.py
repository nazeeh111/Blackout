"""Price directions on a pilot, then use an untouched fixed-schedule archive.

All weights can be reconstructed from the committed terms and settings.
Outcomes determine the evidence, never the assignment of weight to a shot.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from ._io import fingerprint, read, real, strict, whole, write
from .experiment import Question
from .shadows import Shadows


def _prefix(log, n, contract):
    """Recover the pilot digest after append combines two metadata records."""
    strict(contract, ("calibration_shots", "bias_bound", "ordered"))
    whole(contract["calibration_shots"], "pilot calibration", 0, log.calibration_shots)
    real(contract["bias_bound"], "pilot bias", 0.0, log.bias_bound)
    if type(contract["ordered"]) is not bool or log.ordered and not contract["ordered"]:
        raise ValueError("Incompatible ordering of pilot and validation block")
    meta = log.metadata()
    meta.update(contract, rows=n, origins=log._origins_for(0, n))
    h = hashlib.sha256(fingerprint(meta).encode())
    h.update(log.bases[:n].tobytes())
    h.update(log.bits[:n].tobytes())
    return h.hexdigest()


def _query(lab, goal):
    from .lab import Comparison

    if isinstance(goal, Comparison):
        if goal.ledger != lab.ledger or goal.source != lab.initial.source:
            raise ValueError("Specify a direction from the pilot only")
        q = goal.question
    else:
        if hasattr(goal, "for_source"):
            goal = goal.for_source(lab.initial.source, lab.initial.wires)
        q = Question.make(goal, lab.initial.wires, (), 0.0)
    if not q.terms:
        raise ValueError("A constant needs no validation shots")
    return q.terms


@dataclass(frozen=True)
class Lock:
    """A fixed list of comparison directions, committed before the next block."""

    pilot: Shadows
    config: str
    trials: int
    targets: tuple

    def dump(self):
        names = dict.fromkeys(w for terms in self.targets for w, _ in terms)
        _, prior = _histogram(self.pilot, names, 0)
        data = dict(
            format="blackout.lock/1",
            source=self.pilot.source,
            wires=self.pilot.wires,
            alpha=json.loads(self.config)["alpha"],
            pilot=self.pilot.n,
            prefix=self.pilot.digest,
            settings=fingerprint(json.loads(self.config)),
            totals=fingerprint(prior),
            contract=dict(
                calibration_shots=self.pilot.calibration_shots,
                bias_bound=self.pilot.bias_bound,
                ordered=self.pilot.ordered,
            ),
            shots=self.trials,
            targets=[[list(t) for t in terms] for terms in self.targets],
        )
        return {**data, "token": fingerprint(data)}

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)

    @classmethod
    def load(cls, path, pilot):
        doc = read(path)
        obj = lock(pilot, *[dict(v) for v in doc["targets"]], shots=doc["shots"])
        if obj.dump() != doc:
            raise ValueError("Changed validation contract or different pilot")
        return obj

    def open(self, validation):
        """Use an entire independent, later block on the same source."""
        from .lab import Lab

        if not isinstance(validation, Shadows) or validation.n != self.trials:
            raise ValueError("Use the entire declared validation block")
        log = self.pilot.append(validation)
        result = Lab(log, **json.loads(self.config))
        result._install(self.dump())
        return result


def lock(lab, *goals, shots):
    if (
        not isinstance(lab.initial, Shadows)
        or lab.initial.schedule != "fixed"
        or lab.pending is not None
        or lab.costs["acquisitions"]
        or lab._offline is not None
    ):
        raise ValueError("Start with a fixed-schedule pilot and no existing requests or scores")
    whole(shots, "validation size", 1, 10**9)
    if not 1 <= len(goals) <= 64:
        raise ValueError("Lock one to 64 pilot directions together")
    targets = tuple(_query(lab, g) for g in goals)
    if any(math.hypot(*(v for _, v in terms)) < 1e-250 for terms in targets):
        raise ValueError("Rescale very small validation directions")
    if len({w for terms in targets for w, _ in terms}) > 2048:
        raise ValueError("A validation plan retains up to 2048 distinct Pauli words")
    return Lock(lab.initial, json.dumps(lab._config()), shots, targets)


def replay(cls, log, pilot, select, **options):
    """The selector receives only the pilot. Keep the holdout sealed."""
    if (
        not isinstance(log, Shadows)
        or log.schedule != "fixed"
        or not log.ordered
        or not log._chronological()
    ):
        raise ValueError("Split only an ordered, fixed-schedule log. Use lock for separate runs.")
    head, _ = log.split(pilot)
    lab = cls(head, **options)
    from .access import RandomAccess
    from .training import Training

    targets = select(lab)
    if isinstance(targets, RandomAccess):
        targets = targets.comparisons
    if isinstance(targets, Training):
        if targets.ledger != lab.ledger:
            raise ValueError("Use a proposal trained on this pilot")
        targets = targets.proposal
    if hasattr(targets, "comparison"):
        targets = targets.comparison
    if not isinstance(targets, (list, tuple)):
        targets = (targets,)
    plan = lock(lab, *targets, shots=log.n - pilot)
    result = cls(log, **options)
    result._install(plan.dump())
    return result


def _histogram(log, names, cut):
    """Only settings, erasure masks and requested parity signs enter the proof."""
    signs = np.zeros((log.n, (len(names) + 7) // 8), dtype=np.uint8)
    for j, name in enumerate(names):
        idx, values = log._sample(name)
        negative = idx[values < 0]
        signs[negative, j // 8] |= 1 << (j % 8)
    lost = np.packbits(log.bits < 0, axis=1, bitorder="little")
    settings = np.asarray(list(b"XYZ"), dtype=np.uint8)[log.bases]

    def bins(start, end):
        rows = Counter(
            (
                s.tobytes().decode("ascii"),
                format(int.from_bytes(er, "little"), "x"),
                format(int.from_bytes(bits, "little"), "x"),
            )
            for s, er, bits in zip(settings[start:end], lost[start:end], signs[start:end], strict=True)
        )
        return [[*k, v] for k, v in sorted(rows.items())]

    return bins(0, cut), bins(cut, log.n)


def _weights(mapping, demands):
    """Five deterministic row-balancing passes, followed by exact column scaling.

    mapping contains only scheduled exposure patterns and multiplicities.
    Clip each row factor away from zero so rare exposures remain usable.
    """
    masks = sorted(mapping)
    matches = {j: [] for j in demands}
    for m in masks:
        for j in m:
            matches[j].append(m)
    row = dict.fromkeys(masks, 1.0)
    for step in range(6):
        col = {j: w / math.fsum(mapping[m] * row[m] for m in matches[j]) for j, w in demands.items()}
        if step == 5:
            break
        # Clamp the reciprocal on near-zero loads. Zero numerical
        # weights still keep a positive divisor on every covered column.
        row = {m: min(1e6, 1.0 / max(1e-6, math.fsum(col[j] for j in m))) for m in masks}
        scale = max(row.values())
        row = {m: max(1e-6, v / scale) for m, v in row.items()}
    return row, col


def _cut(values, counts, delta):
    n = int(sum(counts))
    if not np.any(values):
        return 0.0
    rates = 2.0 ** np.arange(-7, 8)
    accounts = np.log1p(rates[:, None] * values) @ counts
    target = math.log(2 * len(rates) / delta) + 1e-10 * n + 1e-9
    a, b = 0.0, 2.0
    for _ in range(48):
        v = (a + b) / 2
        log_wealth = accounts - n * np.log1p(rates * v)
        if np.logaddexp.reduce(log_wealth) >= target:
            a = v
        else:
            b = v
    return max(0.0, a - 1e-12)


@dataclass(frozen=True)
class Reading:
    """A paid interval on the retained part of one pilot direction."""

    index: int
    terms: tuple
    missing: tuple
    interval: tuple[float, float]
    active: int


def _measure(i, terms, names, rows, delta, bias):
    from .circuits import locals_of, parse

    supports = {names[w]: tuple(locals_of(parse(w, len(rows[0][0])))) for w, _ in terms}
    seen = set()
    profiles = Counter()
    observations = []
    for basis, loss, negative, count in rows:
        mask = tuple(j for j, sites in supports.items() if all(basis[k] == a for k, a in sites))
        if not mask:
            continue
        erased = int(loss, 16)
        observed = tuple(j for j in mask if not any(erased >> k & 1 for k, _ in supports[j]))
        profiles[mask] += count
        observations.append((mask, observed, int(negative, 16), count))
        seen.update(mask)
    active = sum(profiles.values())
    kept = tuple((w, x) for w, x in terms if names[w] in seen)
    missing = tuple(w for w, x in terms if names[w] not in seen)
    if not kept:
        return Reading(i, (), missing, (0.0, 0.0), 0), [0.0, 0.0]
    if math.hypot(*(x for w, x in kept)) < 1e-250:
        raise ValueError("Rescale the retained part of this validation direction")
    norm = math.fsum(abs(x) for w, x in kept)
    positive = {names[w]: x > 0 for w, x in kept}
    row, col = _weights(profiles, {names[w]: abs(x) / norm for w, x in kept})
    data = np.empty((3, len(observations)))
    for k, (mask, observed, bits, count) in enumerate(observations):
        sums = [0.0, 0.0]
        for j in observed:
            hit = positive[j] != (bits >> j & 1)
            sums[0 if hit else 1] += col[j]
        data[:, k] = 2 * active * row[mask] * sums[0], 2 * active * row[mask] * sums[1], count
    a, b = (_cut(v, data[2], delta) for v in data[:2])
    interval = (norm * max(-1.0, a - 1 - bias), norm * min(1.0, 1 + bias - b))
    if interval[0] > interval[1]:
        raise ValueError("Contradictory validation evidence")
    return Reading(i, kept, missing, interval, active), [a, b]


class ArchiveScores:
    def __init__(self, log, config, plan):
        strict(
            plan,
            "format source wires alpha pilot prefix settings totals contract shots targets token".split(),
        )
        alpha = config["alpha"]
        cut = whole(plan["pilot"], "pilot size", 0, log.n - 1)
        if (
            not isinstance(log, Shadows)
            or log.schedule != "fixed"
            or not log._chronological()
            or plan["format"] != "blackout.lock/1"
            or plan["source"] != log.source
            or plan["settings"] != fingerprint(config)
            or plan["prefix"] != _prefix(log, cut, plan["contract"])
            or plan["alpha"] != alpha
            or plan["wires"] != log.wires
            or plan["shots"] != log.n - cut
            or plan["token"] != fingerprint({k: v for k, v in plan.items() if k != "token"})
        ):
            raise ValueError("Incompatible log or changed lock")
        targets = plan["targets"]
        if not 1 <= len(targets) <= 64:
            raise ValueError("Invalid number of locked directions")
        for terms in targets:
            q = Question.make(dict(terms), log.wires, (), 0.0)
            if math.hypot(*(v for _, v in q.terms)) < 1e-250 or [list(x) for x in q.terms] != terms:
                raise ValueError("Noncanonical pilot terms")
        names = dict.fromkeys(w for t in targets for w, _ in t)
        if len(names) > 2048:
            raise ValueError("Too many pilot terms")
        prior, rows = _histogram(log, names, cut)
        if plan["totals"] != fingerprint(prior):
            raise ValueError("Pilot totals differ from the locked archive")
        ids = {w: i for i, w in enumerate(names)}
        readings, bets = zip(
            *(
                _measure(i, terms, ids, rows, alpha / (4 * len(targets)), log.bias_bound)
                for i, terms in enumerate(targets)
            ),
            strict=True,
        )
        self.readings = readings
        self.proof = dict(plan=plan, prior=prior, rows=rows, cutoffs=list(bets))


def transfer(answer, h, region, proof):
    """Optimal single-score coefficient for the remaining interval box.

    For each signed endpoint, sort the breakpoints of a one-dimensional
    convex piecewise linear loss. Re-evaluate the resulting multipliers
    against the full physical support function before using them.
    """
    positions = [i for i, row in enumerate(proof) if row["kind"] in ("locked", "trial")]
    if not positions:
        return answer
    size = len(h)
    lo, hi = np.full(size, -1.0), np.ones(size)
    bottom, top = np.full(size, -1, dtype=int), np.full(size, -1, dtype=int)
    for r, row in enumerate(proof):
        if row["kind"] != "parity":
            continue
        j = int(region.a[r].argmax())
        if region.lo[r] > lo[j]:
            lo[j], bottom[j] = region.lo[r], r
        if region.hi[r] < hi[j]:
            hi[j], top[j] = region.hi[r], r
    center = (lo + hi) * 0.5
    radii = (hi - lo) * 0.5
    signs = np.stack([h, -h])
    best = np.array([answer.bounds[1], -answer.bounds[0]])
    weights = answer.weights.copy()
    scale = math.hypot(*h)
    for k in positions:
        coeff = region.a[k]
        active = coeff != 0
        widths = np.r_[region.rad[k], abs(coeff[active]) * radii[active]]
        threshold = (widths.sum() - region.mid[k] + coeff @ center) * 0.5
        proposal = np.zeros_like(weights)
        for j, objective in enumerate(signs):
            with np.errstate(over="ignore"):
                knots = np.r_[0.0, objective[active] / coeff[active]]
            order = np.argsort(knots)
            idx = np.searchsorted(np.cumsum(widths[order]), threshold)
            beta = knots[order[min(idx, len(order) - 1)]]
            if not math.isfinite(beta) or abs(beta) > 1e6 * scale:
                continue
            proposal[j, k] = beta
            residual = objective - beta * coeff
            rows = np.where(residual >= 0, top, bottom)
            available = rows >= 0
            proposal[j, rows[available]] = residual[available]
        levels = (
            scale * region._outer(signs[None] / scale, proposal[None] / scale, np.zeros((1, size)))[0]
        )
        better = levels < best
        weights[better] = proposal[better]
        best[better] = levels[better]
    return replace(answer, weights=weights, bounds=(-float(best[1]), float(best[0])))
