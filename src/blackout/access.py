"""Retask a bank of one-qubit decoders after the source goes offline.

The two reference bits are labels used for training and evaluation only.
A fresh query, independent of the labels, asks for one of them *after*
encoding. Each isolated decoder gets one qubit. Its classical rival gets
one bit, may redesign its encoder, and can use independent shared coins.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from ._io import real, whole, write
from .circuits import Circuit, parse, word_name
from .propagation import Change
from .receiver import _box


@dataclass(frozen=True)
class ClassicalCode:
    """Roles 0 and 1 refer to the two input labels, in their original order."""

    send: int
    parity: bool
    guess: int | None

    def encode(self, a, b):
        return (whole(a, "first bit", 0, 1), whole(b, "second bit", 0, 1))[self.send]

    def decode(self, bit, query, *, coin=None):
        payload = whole(bit, "message", 0, 1)
        if whole(query, "query", 0, 1) == self.send:
            return payload
        other = whole(coin, "independent fair coin", 0, 1) if self.guess is None else self.guess
        return other ^ payload if self.parity else other


@dataclass(frozen=True)
class AccessDecision:
    first: float
    status: str
    trained: tuple[float, float]
    classical: tuple[float, float]
    best_qubit_upper: float
    code: ClassicalCode

    @property
    def advantage(self):
        return self.trained[0] - self.classical[1], self.trained[1] - self.classical[0]


def _costs(first, signs):
    return tuple(
        p * (1 - d) * 0.5 for p, d in zip((first, 1 - first, min(first, 1 - first)), signs, strict=True)
    )


def _window(acc, signs):
    """Open range where an affine success beats all classical codewords."""
    x, y, d = signs
    a, b = acc
    m = a - b + 0.5 * (1 - max(x, d))
    n = b - a + 0.5 * (1 - max(y, d))
    if min(m, n) <= 0.0:
        return None
    lo = (1 - b) / m
    hi = 1 - (1 - a) / n
    return (lo, hi) if hi > lo else None


def _cap(q, largest):
    # R_A^2 + R_B^2 <= 1 + largest^2 also holds after averaging
    # over decoders. Use the *other* observed capability to bound any
    # future binary measurement, even one outside the training plane.
    radii = [max(0.0, 2 * r - 1) for r in q]
    limit = 1 + largest**2
    if math.fsum(x * x for x in radii) > limit + 1e-10:
        raise ValueError("Incompatible observations for the one-qubit resource model")
    return tuple(
        min(1.0, 0.5 + 0.5 * math.sqrt(max(0.0, limit - x * x + 1e-12))) for x in reversed(radii)
    )


def _angles(x, y, z):
    if not y:
        return math.atan2(x, z), 0.0
    return math.atan2(math.hypot(x, y), z), math.atan2(y, x)


def _estimate(evidence, names, boxes, empirical):
    axes = []
    for words, box in zip(names, boxes, strict=True):
        v = [min(max(0.0, a), b) for a, b in box]
        if empirical or not any(v):
            rows = [evidence.word(parse(w, evidence.log.wires)) for w in words]
            v = [row["signed"] / max(1, row["matches"]) for row in rows]
        axes.append(_angles(*v))
    return axes


def _polish(readings, names, boxes, weights, baseline):
    """Co-design the readout with a multiple of an earlier paid score.

    On a correlation box B and ||c||<=1, a minimizing vector for
    ||v||-c.v is clip(t*c,B), where t is the norm of that clipped vector.
    The scalar fixed point is bracketed by 0 and sqrt(3). For a nonzero
    solution its direction maximizes the worst residual (u-c).v over
    unit detectors u. A zero solution uses an explicit feasible fallback.
    """
    import numpy as np

    supported = set(itertools.chain.from_iterable(names))
    low, high = np.moveaxis(np.asarray(boxes), -1, 0)
    radii = np.array(weights)[:, None] / 2
    theta, phi = np.array(baseline).T
    fallback = np.stack(
        (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)), axis=-1
    )
    best = baseline
    level = float(np.minimum(radii * fallback * low, radii * fallback * high).sum())
    for record in readings:
        q = dict(record.terms)
        if not q or not supported.issuperset(q):
            continue
        score = np.array([[q.get(w, 0.0) for w in row] for row in names])
        a, b = record.interval
        if -b > a:
            score = -score
            a = -b
        norm = np.max(np.linalg.norm(score, axis=1) / radii[:, 0])
        if not math.isfinite(norm) or norm < 1e-90:
            continue
        # This is a finite search over the multiplier, not a convergence
        # claim. Include both endpoints and concentrate points near one.
        beta = np.cos(np.linspace(0.0, np.pi / 2, 33))[:, None, None] / norm
        beta[-1] = 0.0
        shift = beta * score / radii
        left = np.zeros(shift.shape[:-1] + (1,))
        right = np.full_like(left, 2.0)
        for _ in range(38):
            t = (left + right) / 2
            v = np.clip(shift * t, low, high)
            small = (v * v).sum(axis=-1, keepdims=True) > t * t
            left = np.where(small, t, left)
            right = np.where(small, right, t)
        size = np.linalg.norm(v, axis=-1, keepdims=True)
        # In a box containing zero a full-length shift is an attaining
        # response too, even though there is no preferred vector v.
        axis = np.where(np.linalg.norm(shift, axis=-1, keepdims=True) > 1 - 1e-12, shift, fallback)
        direction = np.divide(v, size, out=axis, where=size > 1e-9)
        direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
        diff = radii * direction - beta * score
        gain = a * beta[:, 0, 0] + np.minimum(diff * low, diff * high).sum(axis=(1, 2))
        winner = int(np.argmax(gain))
        if gain[winner] > level + 1e-12:
            best = [_angles(*vec) for vec in direction[winner]]
            level = float(gain[winner])
    return best


def _mix(t, a, b):
    return t * a + (1.0 - t) * b


@dataclass(frozen=True)
class RandomAccess:
    labels: tuple[int, int]
    sensors: tuple[int, ...]
    weights: tuple[float, ...]
    angles: tuple[tuple[float, ...], tuple[float, ...]]
    azimuths: tuple[tuple[float, ...], tuple[float, ...]]
    direct_caps: tuple[float, float]
    comparisons: tuple
    references: object
    bias: tuple

    @property
    def ledger(self):
        return self.references.ledger

    @property
    def _direct(self):
        lower = tuple(max(0.0, c.lower) for c in self.comparisons)
        upper = tuple(min(1.0, c.upper) for c in self.comparisons)
        if any(a > b for a, b in zip(lower, upper, strict=True)):
            raise ValueError("Inconsistent accuracy intervals")
        weak = tuple(max(0.0, lo, -hi) for lo, hi in self.bias)
        strong = tuple(min(1.0, max(abs(lo), abs(hi))) for lo, hi in self.bias)
        return lower, upper, weak, strong

    @property
    def certified_window(self):
        low, _, _, high = self._direct
        return _window(low, high)

    def _caps(self, low, high):
        complementary = _cap(low, max(high))
        return tuple(min(a, b) for a, b in zip(complementary, self.direct_caps, strict=True))

    @property
    def possible_window(self):
        low, _, weak, high = self._direct
        return _window(self._caps(low, high), weak)

    def decide(self, first=0.5):
        """first is the probability the new query asks for label zero."""
        t = real(first, "query probability", 0.0, 1.0)
        low, upper, weak, strong = self._direct
        achieved = (_mix(t, *low), _mix(t, *upper))
        costs = _costs(t, weak)
        j = min(range(3), key=costs.__getitem__)
        classical = (1 - costs[j], 1 - min(_costs(t, strong)))
        bound = _mix(t, *self._caps(low, strong))
        if achieved[0] > bound or achieved[0] > self._prepared(t) + 1e-10:
            raise ValueError("Incompatible detector and optimality bounds")
        achieved = achieved[0], min(achieved[1], bound)
        sent = (0 if t >= 0.5 else 1) if j == 2 else 1 - j
        guess = None if weak[j] == 0 else int(self.bias[j][1] < 0)
        code = ClassicalCode(sent, j == 2, guess)
        if achieved[0] > classical[1] + 1e-12:
            status = "qubit"
        elif bound < classical[0] - 1e-12 or t in (0, 1):
            status = "classical"
        else:
            status = "unresolved"
        return AccessDecision(t, status, achieved, classical, bound, code)

    def _prepared(self, t):
        # Maximum on these two directions even if the conditional states
        # are chosen adversarially for each pair of label signs.
        def axis(j, i):
            a, p = self.angles[j][i], self.azimuths[j][i]
            return math.sin(a) * math.cos(p), math.sin(a) * math.sin(p), math.cos(a)

        levels = []
        for sign in (1, -1):
            levels.append(
                math.fsum(
                    w
                    * math.hypot(
                        *(
                            t * x + sign * (1 - t) * y
                            for x, y in zip(axis(0, i), axis(1, i), strict=True)
                        )
                    )
                    for i, w in enumerate(self.weights)
                )
            )
        return max(0.5 + 0.25 * ((1 + c) * levels[0] + (1 - c) * levels[1]) for c in self.bias[2])

    def circuit(self, query):
        """One local readout per sensor. The label wires are physically absent."""
        model = Circuit(len(self.sensors))
        j = whole(query, "query", 0, 1)
        for i, (theta, phi) in enumerate(zip(self.angles[j], self.azimuths[j], strict=True)):
            if phi:
                model.rz(i, -phi)
            model.ry(i, -theta)
        return model

    def retest(self, lab):
        """Apply these frozen angles on a compatible log of the same source."""
        if (
            lab.initial.source != self.references.source
            or lab.initial.wires != self.references.proof["wires"]
        ):
            raise ValueError("Different source or register")
        return random_access(
            lab,
            labels=self.labels,
            sensors=self.sensors,
            weights=self.weights,
            angles=self.angles,
            azimuths=self.azimuths,
        )

    def refine(self, lab, *, preserve=(0.5,), steps=4):
        """Move toward the highest plug-in score while keeping specified decisions.

        The direction of each measured correlation vector maximizes its
        empirical score. Move each sensor along its arc toward that optimum.
        Recheck the whole calculation at each tested interpolation. No
        monotonicity of certification or held-out accuracy is assumed.
        """
        if lab.ledger != self.ledger:
            raise ValueError("Refresh the readouts on the current measurements first")
        steps = whole(steps, "refinement steps", 1, 64)
        goals = tuple(real(t, "query probability", 0.0, 1.0) for t in preserve)
        if not goals:
            raise ValueError("Specify which query probabilities must retain their decisions")
        required = {t: self.decide(t).status for t in goals}
        opts = dict(labels=self.labels, sensors=self.sensors, weights=self.weights)
        empirical = lab.random_access(**opts, method="empirical")

        def safe(model):
            return all(
                status == "unresolved" or model.decide(t).status == status
                for t, status in required.items()
            )

        if safe(empirical):
            return empirical

        def axis(model, j, i):
            t, p = model.angles[j][i], model.azimuths[j][i]
            return math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t)

        def mix(j, i, k):
            a, b = axis(self, j, i), axis(empirical, j, i)
            v = [(steps - k) * x + k * y for x, y in zip(a, b, strict=True)]
            return _angles(*(v if math.hypot(*v) > 1e-12 else b))

        for k in range(steps - 1, 0, -1):
            layer = [[mix(j, i, k) for i in range(len(self.sensors))] for j in range(2)]
            model = lab.random_access(
                **opts,
                angles=[[t for t, _ in row] for row in layer],
                azimuths=[[p for _, p in row] for row in layer],
            )
            if safe(model):
                return model
        return self

    def next_comparison(self, lab, first=0.5):
        """Prioritize guaranteed contraction of one weighted accuracy interval.

        A returned histogram can also support the other label. This ranking
        assigns no speculative credit for that spillover.
        """
        if lab.ledger != self.ledger:
            raise ValueError("Refresh the decoder before planning")
        decision = self.decide(first)
        if decision.status != "unresolved":
            return None
        if (
            lab.readings
            and not lab.costs["acquisitions"]
            and any(
                not lab.initial.coverage(w).matches
                for c in self.comparisons
                for w in c.question.anchors
            )
        ):
            # A sealed validation score already prices the planned
            # directions. A missing coordinate may change the optimum.
            new = _probe(
                lab, self.labels, self.sensors, self.weights, (decision.first, 1 - decision.first)
            )
            if new is not None:
                return new
        if decision.trained[1] <= decision.classical[0]:
            # The current angles cannot win even at the upper endpoint.
            # Learn about a different direction instead of refining them.
            return _probe(
                lab, self.labels, self.sensors, self.weights, (decision.first, 1 - decision.first)
            )
        best = 0.0
        choice = None
        for share, c in zip((decision.first, 1 - decision.first), self.comparisons, strict=True):
            if c.status != "unresolved":
                c = lab._view(replace(c.question, margin=(c.lower + c.upper) / 2))[0]
            forecast = lab.plan(c)
            if forecast:
                improvement = share * (forecast.current_width - forecast.guaranteed_width)
                if improvement > best:
                    choice, best = c, improvement
        if choice is not None or lab.costs["remaining"] <= lab.calibration_shots:
            return choice
        return _probe(
            lab, self.labels, self.sensors, self.weights, (decision.first, 1 - decision.first)
        )

    def dump(self, first=0.5):
        decision = asdict(self.decide(first))
        decision["classical"] = list(decision["classical"])
        decision["trained"] = list(decision["trained"])
        return dict(
            format="blackout.access/1",
            labels=list(self.labels),
            sensors=list(self.sensors),
            weights=list(self.weights),
            angles=[list(a) for a in self.angles],
            azimuths=[list(a) for a in self.azimuths],
            comparisons=[v.dump() for v in self.comparisons],
            references=self.references.dump(),
            decision=decision,
            certified=list(self.certified_window) if self.certified_window else None,
            possible=list(self.possible_window) if self.possible_window else None,
            circuits=[self.circuit(k).serialize() for k in range(2)],
        )

    def save(self, path, *, first=0.5, replace=False):
        return write(path, self.dump(first), replace=replace)

    def export(self, path, *, first=0.5):
        from .audit import check

        doc = self.dump(first)
        answer = check(doc)
        if answer["decision"] == "unresolved":
            raise ValueError("No resource choice is resolved at this query probability")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        write(path / "access.json", doc)
        if answer["decision"] == "qubit":
            for j in range(2):
                (path / f"query-{j}.qasm").write_text(self.circuit(j).qasm(), encoding="utf8")
        else:
            write(path / "classical.json", doc["decision"]["code"])
        return path


def _probe(lab, labels, sensors, weights, shares, *, axes="XYZ"):
    """Explore uncertain axes only after direct improvements stall.

    One separate, predictable linear question per proposed setting.
    Its forecast concerns the probe itself, not a future fitted policy.
    """
    evidence = lab.evidence
    n = lab.initial.wires
    rows = []
    for i, w in zip(sensors, weights, strict=True):
        entries = []
        for j, p in zip(labels, shares, strict=True):
            for axis in axes:
                a = "XYZ".index(axis)
                key = word_name(parse(f"Z{j} {axis}{i}", n))
                lo, hi = _box(evidence, key)
                entries.append((p * w * (hi - lo), key, j, a))
        rows.append(entries)

    def terms(basis):
        out = {}
        for i, row in zip(sensors, rows, strict=True):
            visible = [v for v in row if basis is None or basis[i] == v[3] and basis[v[2]] == 2]
            if visible:
                width, name, _, _ = max(visible, key=lambda v: v[0])
                if width:
                    out[name] = width
        return out

    query = max((terms(b) for b in (lab.allowed or (None,))), key=lambda d: math.fsum(d.values()))
    total = math.fsum(query.values())
    if not total:
        return None
    c = lab.compare({name: x / total for name, x in query.items()}, anchors=())
    if c.status in ("unchecked", "conflict"):
        return None
    if c.status != "unresolved":
        c = lab._view(replace(c.question, margin=(c.lower + c.upper) / 2))[0]
    return c if lab.plan(c) else None


def random_access(
    lab, *, labels=(0, 1), sensors=None, weights=None, angles=None, azimuths=None, method="auto"
):
    """Train two local readouts on the same fixed encoded ensemble."""
    if method not in ("auto", "empirical", "box"):
        raise ValueError("Use auto, empirical or box for the readout proposal")
    n = lab.initial.wires
    inputs = tuple(whole(k, "label", 0, n - 1) for k in labels)
    if len(inputs) != 2 or len(set(inputs)) != 2:
        raise ValueError("Use two distinct label wires")
    ids = (
        tuple(i for i in range(n) if i not in inputs)
        if sensors is None
        else tuple(whole(k, "sensor", 0, n - 1) for k in sensors)
    )
    m = len(ids)
    if not m or len(set(ids)) != m or set(ids) & set(inputs):
        raise ValueError("Sensors must be distinct and cannot access label wires")
    values = [1.0] * m if weights is None else [real(x, "weight", 0.0, 1e100) for x in weights]
    if len(values) != m or min(values) <= 0:
        raise ValueError("Supply one positive weight per sensor")
    mass = math.fsum(values)
    weights = tuple(v / mass for v in values)
    if not min(weights):
        raise ValueError("Relative weight underflows")
    if angles is not None and (len(angles) != 2 or any(len(row) != m for row in angles)):
        raise ValueError("Supply one row of angles per task, in sensor order")
    if azimuths is not None and (
        angles is None or len(azimuths) != 2 or any(len(row) != m for row in azimuths)
    ):
        raise ValueError("Azimuths require a matching array of polar angles")
    data = lab.evidence
    words = [f"Z{k}" for k in inputs]
    words.append(word_name(parse(" ".join(words), n)))
    bias = tuple(_box(data, w) for w in words)
    ref = lab.compare({words[0]: 1.0}, anchors=words[1:])
    choices, phases, caps = [], [], []
    correlations = []
    evidence = []
    for j, r in enumerate(inputs):
        names = [tuple(word_name(parse(f"Z{r} {a}{k}", n)) for a in "XYZ") for k in ids]
        boxes = [[_box(data, w) for w in row] for row in names]
        if angles is None:
            control = _estimate(data, names, boxes, method == "empirical")
            if method == "auto" and lab.readings:
                control = _polish(lab.readings, names, boxes, weights, control)
        else:
            control = [
                (
                    real(v, "angle", -1e5, 1e5),
                    0.0 if azimuths is None else real(azimuths[j][i], "azimuth", -1e5, 1e5),
                )
                for i, v in enumerate(angles[j])
            ]
        axes, twists = zip(*control, strict=True)
        terms = []
        ceilings = []
        for row, intervals, w, (angle, phi) in zip(names, boxes, weights, control, strict=True):
            unit = (math.sin(angle) * math.cos(phi), math.sin(angle) * math.sin(phi), math.cos(angle))
            terms.extend(zip(row, [0.5 * w * v for v in unit], strict=True))
            radius = math.hypot(*(max(map(abs, cell)) for cell in intervals))
            ceilings.append(w * min(1.0, max(radius, *map(abs, bias[j]))))
        caps.append(min(1.0, 0.5 + 0.5 * math.fsum(ceilings) + 1e-12))
        choices.append(tuple(axes))
        phases.append(tuple(twists))
        correlations.append(boxes)
        requirements, coefficients = zip(*terms, strict=True)
        c = lab.compare(
            Change(0.5, requirements, coefficients, 1e-10), anchors=requirements, margin=0.75
        )
        evidence.append(c)
    # Both label correlations must belong to ONE qubit ensemble.
    # For each sensor ||u+v|| <= 1+E[AB] and ||u-v|| <= 1-E[AB].
    lo, hi = bias[2]
    for left, right in zip(*correlations, strict=True):
        plus, minus = [], []
        for (a, b), (c, d) in zip(left, right, strict=True):
            plus.append(max(0.0, a + c, -b - d))
            minus.append(max(0.0, a - d, c - b))
        lo = max(lo, math.hypot(*plus) - 1.0)
        hi = min(hi, 1.0 - math.hypot(*minus))
    if lo > hi + 1e-12:
        raise ValueError("Inconsistent correlations across labels")
    if any(c.status in ("conflict", "unchecked") for c in [*evidence, ref]):
        raise ValueError("Check label, preparation and readout consistency before selecting a resource")
    return RandomAccess(
        inputs, ids, weights, tuple(choices), tuple(phases), tuple(caps), tuple(evidence), ref, bias
    )
