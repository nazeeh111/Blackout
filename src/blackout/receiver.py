"""Learn local detectors against every postprocessing of a binary X/Z menu.

One reference bit is observed only when scoring. Each sensor gets one local
measurement and must predict that bit. Sensor i's strongest recorded-axis
competitor has correlation max(|<Zr Xi>|, |<Zr Zi>|, |<Zr>|). Its choice
can vary with the unknown state. A single affine envelope covers them all.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
from pathlib import Path

from ._confidence import oscillation_price, payment
from ._io import real, whole, write
from .circuits import Circuit, parse, word_name
from .propagation import Change


def _box(evidence, name):
    entries = [v for _, v in evidence._moments(parse(name, evidence.log.wires))]
    lo = max(v["lower"] for v in entries)
    hi = min(v["upper"] for v in entries)
    if lo > hi:
        raise ValueError("Inconsistent reference archive")
    return lo, hi


def _train(points):
    """Maximize the worst corner gain on the unit circle.

    A maximum occurs at a stationary point of one active sinusoid or
    where two distinct pieces cross. No angular grid is used.
    """
    candidates = [(0.0, 1.0), (0.0, -1.0), (1.0, 0.0), (-1.0, 0.0)]
    for x, z, _ in points:
        if x or z:
            candidates.extend(((x, z), (-x, -z)))
    for a, b in itertools.combinations(points, 2):
        x, z, d = (u - v for u, v in zip(a, b, strict=True))
        r2 = x * x + z * z
        if not r2 or d * d > r2:
            continue
        k = math.sqrt(max(0.0, r2 - d * d))
        for t in (-k, k):
            candidates.append((x * d - z * t, z * d + x * t))

    def criterion(angle):
        a, b = math.sin(angle), math.cos(angle)
        gains = [a * x + b * z - d for x, z, d in points]
        return min(gains), math.fsum(gains)

    angle = max((math.atan2(x, z) for x, z in candidates), key=criterion)
    return angle, criterion(angle)[0]


def _vertices(box, d):
    """Vertices of the detector envelope and box, with harmless extra points."""
    x, z = box
    xs = {*x, 0.0, d, -d, *z, -z[0], -z[1]}
    zs = {*z, 0.0, d, -d, *x, -x[0], -x[1]}
    return [
        (a, b, max(abs(a), abs(b), d))
        for a, b in itertools.product(sorted(xs), sorted(zs))
        if x[0] <= a <= x[1] and z[0] <= b <= z[1]
    ]


def _slopes(lines):
    for (v, a), (w, b) in itertools.combinations(lines, 2):
        if abs(v - w) > 1e-14:
            q = (a - b) / (v - w)
            if abs(q) <= 2.000001:
                yield q


@dataclass(frozen=True)
class _Envelope:
    axis: int
    slope: float
    lower: float
    upper: float
    price: float

    @property
    def width(self):
        return self.upper - self.lower + self.price


def _coordinate(axis, lower, upper, risk):
    """Cheapest affine approximation using this one measurable coordinate."""
    low = {}
    high = {}
    for v in lower:
        x = v[axis]
        low[x] = min(low.get(x, math.inf), v[2])
    for v in upper:
        x = v[axis]
        high[x] = max(high.get(x, -math.inf), v[2])

    def envelope(q):
        a = min(y - q * x for x, y in low.items())
        b = max(y - q * x for x, y in high.items())
        return _Envelope(axis, q, a, b, 2 * risk * abs(q))

    slopes = itertools.chain([0.0], _slopes(low.items()), _slopes(high.items()))
    return min(map(envelope, slopes), key=lambda item: (item.width, abs(item.slope)))


def _choices(box, bias, angle, risk):
    lo, hi = bias
    d = max(abs(lo), abs(hi))
    corners = [(x, z, max(abs(x), abs(z), d)) for x, z in itertools.product(*box)]
    trained, best = _train(corners)
    if angle is None:
        angle = trained
    a, b = math.sin(angle), math.cos(angle)
    lower = [(x, z, a * x + b * z - t) for x, z, t in corners]
    upper = [(x, z, a * x + b * z - t) for x, z, t in _vertices(box, max(lo, -hi, 0.0))]
    base = _Envelope(2, 0.0, min(v[2] for v in lower), max(v[2] for v in upper), 0.0)
    options = tuple(_coordinate(axis, lower, upper, risk) for axis in range(2))
    return angle, best, (*options, base)


@dataclass(frozen=True)
class Receiver:
    """One frozen set of local rotations and its advantage over the whole menu."""

    reference: int
    sensors: tuple[int, ...]
    weights: tuple[float, ...]
    angles: tuple[float, ...]
    through: int
    archive: str
    training_floor: float
    best_floor: float
    comparison: object

    @property
    def accepted(self):
        return self.comparison.status == "better"

    @property
    def competitors(self):
        return 6 ** len(self.sensors)

    def circuit(self):
        """Only the sensor wires are present. Order follows self.sensors."""
        c = Circuit(len(self.sensors))
        for i, theta in enumerate(self.angles):
            c.ry(i, -theta)
        return c

    def refresh(self, lab):
        """Evaluate the same frozen envelope, with all new paid constraints."""
        if lab._ledger_at(self.through) != self.archive:
            raise ValueError("Receiver needs the same source and acquisition prefix")
        return replace(self, comparison=lab._view(self.comparison.question)[0])

    def dump(self):
        return dict(
            format="blackout.receiver/1",
            reference=self.reference,
            sensors=list(self.sensors),
            weights=list(self.weights),
            angles=list(self.angles),
            through=self.through,
            training_floor=self.training_floor,
            best_floor=self.best_floor,
            comparison=self.comparison.dump(),
            circuit=self.circuit().serialize(),
        )

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)

    def export(self, path):
        from .audit import check

        if not self.accepted:
            raise ValueError("No certified improvement over the recorded-axis receiver menu")
        check(self.dump())
        root = Path(path)
        root.mkdir(parents=True, exist_ok=False)
        self.save(root / "receiver.json")
        (root / "readout.qasm").write_text(self.circuit().qasm(), encoding="utf8")
        return root


def receiver(lab, *, reference=0, sensors=None, weights=None, angles=None, margin=0.0):
    """Learn a one-bit local predictor per sensor on a fixed source.

    The prediction is the measured bit. The reference outcome is a label
    used for scoring only. Supply angles to test a frozen architecture.
    """
    n = lab.initial.wires
    r = whole(reference, "reference", 0, n - 1)
    ids = (
        tuple(i for i in range(n) if i != r)
        if sensors is None
        else tuple(whole(i, "sensor", 0, n - 1) for i in sensors)
    )
    m = len(ids)
    if not m or r in ids or len(set(ids)) != m:
        raise ValueError("Choose distinct sensors separate from the reference")
    values = [1.0] * m if weights is None else [real(x, "weight", 1e-12, 1e12) for x in weights]
    total = math.fsum(values)
    weights = tuple(x / total for x in values)
    theta = [None] * m if angles is None else [real(x, "angle", -1e5, 1e5) for x in angles]
    if len(theta) != m or len(weights) != m:
        raise ValueError("Supply one angle and weight per sensor")
    margin = real(margin, "margin", 0.0, 1.0)
    t = lab.costs["acquisitions"]
    available = min(lab.batch, lab.costs["remaining"] - lab.calibration_shots)
    alpha = payment(lab._fresh_alpha, t + 1) / (2 if lab.anytime else 1)
    price = oscillation_price(alpha, available, lab.tv) if available > 0 else 1.0
    data = lab.evidence
    bias = _box(data, f"Z{r}")
    settings = []
    table = []
    best = []
    fitted = []
    scales = [w / 2 for w in weights]
    for i, q in zip(ids, theta, strict=True):
        names = tuple(word_name(parse(f"Z{r} {a}{i}", n)) for a in "XZ")
        settings.append(names)
        box = tuple(_box(data, name) for name in names)
        angle, value, choices = _choices(box, bias, q, price)
        fitted.append(angle)
        best.append(value)
        table.append(choices)

    def combine(items, field):
        return math.fsum(w * getattr(v, field) for w, v in zip(scales, items, strict=True))

    baseline = [row[-1] for row in table]
    floor = combine(baseline, "lower")
    optimum = math.fsum(w * x for w, x in zip(scales, best, strict=True))
    chosen = baseline
    if floor <= margin <= combine(baseline, "upper") and price < 1.0:
        if lab.allowed is None:
            chosen = [min(row, key=lambda x: (x.width, abs(x.slope))) for row in table]
        else:
            plans = [
                [row[(0, 2, 1)[basis[i]]] for row, i in zip(table, ids, strict=True)]
                for basis in lab.allowed
                if basis[r] == 2
            ]
            chosen = min([baseline, *plans], key=lambda x: combine(x, "width"))
    words = []
    slopes = []
    for names, scale, e in zip(settings, scales, chosen, strict=True):
        if e.slope:
            words.append(names[e.axis])
            slopes.append(scale * e.slope)
    lo = combine(chosen, "lower")
    hi = combine(chosen, "upper")
    change = Change((lo + hi) / 2, words, slopes, (hi - lo) / 2 + 1e-10)
    anchors = (f"Z{r}", *itertools.chain.from_iterable(settings))
    result = lab.compare(change, anchors=anchors, margin=margin)
    return Receiver(r, ids, weights, tuple(fitted), t, lab.ledger, floor, optimum, result)
