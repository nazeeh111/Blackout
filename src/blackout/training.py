"""Learn deployable circuits against incomplete quantum data.

The differentiable objective optimizes a bound on the change in energy over
every compatible state. Selection separately recomputes a nonsmoothed bound.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._io import fingerprint, label, read, real, strict, whole, write
from ._register import Register, Spin, moment_space
from .circuits import Circuit, parse, word_name
from .optimize import Optimizer
from .propagation import Change


def _terms(terms, wires):
    if isinstance(terms, str):
        terms = {terms: 1.0}
    if not isinstance(terms, dict) or not terms:
        raise ValueError("Supply a Pauli word or a nonempty dictionary of Hamiltonian coefficients")
    data = {}
    for w, d in terms.items():
        name = word_name(parse(w, wires))
        if name in data:
            raise ValueError("Repeated Pauli term")
        data[name] = real(d, "observable coefficient", -1.0e8, 1.0e8)
    return {w: v for w, v in data.items() if v}


def _weights(model, terms):
    return np.array([terms[w] for w in model.observables])


def _coef(model, values, weights):
    return np.bincount(
        model._source, weights=values * weights[model._output], minlength=len(model.words)
    )


def _requirement(circuit, terms, *, bound=False):
    if circuit.names:
        raise ValueError("Bind all circuit parameters before comparing architectures")
    model = circuit.compile(terms)
    coef = _coef(model, model._evaluate([])[0], _weights(model, terms))
    result = dict(zip(model.words, coef, strict=True))
    if bound:
        return result, model.roundoff(_weights(model, terms))
    return result


@dataclass(frozen=True)
class Update:
    """A source-bound pair of executable architectures and a common objective."""

    source: str
    reference: dict
    candidate: dict
    observables: dict

    @classmethod
    def between(cls, source, reference, candidate, observable):
        if (
            not isinstance(reference, Circuit)
            or not isinstance(candidate, Circuit)
            or reference.wires != candidate.wires
            or reference.names
            or candidate.names
        ):
            raise ValueError("Supply two fully bound circuits on the same wires")
        terms = _terms(observable, reference.wires)
        if not terms:
            raise ValueError("Use a nonzero objective")
        return cls(label(source), reference.serialize(), candidate.serialize(), terms)

    def for_source(self, source, wires):
        if (
            source != self.source
            or wires != self.reference["wires"]
            or wires != self.candidate["wires"]
        ):
            raise ValueError("Update and source do not match")
        from fractions import Fraction

        left, a = _requirement(Circuit.from_dict(self.reference), self.observables, bound=True)
        right, b = _requirement(Circuit.from_dict(self.candidate), self.observables, bound=True)
        words = sorted(left.keys() | right.keys())
        delta = [Fraction(float(left.get(w, 0.0))) - Fraction(float(right.get(w, 0.0))) for w in words]
        loss = math.fsum(float(abs(x - Fraction(float(x)))) for x in delta)
        return Change(0.0, words, list(map(float, delta)), math.fsum([a, b, loss]))

    def dump(self):
        data = dict(
            format="blackout.update/2",
            source=self.source,
            reference=self.reference,
            candidate=self.candidate,
            observables=self.observables,
        )
        return {**data, "sha256": fingerprint(data)}

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)

    @classmethod
    def load(cls, path):
        return cls.from_dict(read(path))

    @classmethod
    def from_dict(cls, data):
        strict(data, "format source reference candidate observables sha256".split())
        obj = cls.between(
            data["source"],
            Circuit.from_dict(data["reference"]),
            Circuit.from_dict(data["candidate"]),
            data["observables"],
        )
        if obj.dump() != data:
            raise ValueError("Update changed")
        return obj

    def select(self, lab, *, anchors=None, margin=0.0):
        comparison = lab.compare(self, anchors=anchors, margin=margin)
        return CircuitDecision(self, comparison)


@dataclass(frozen=True)
class CircuitDecision:
    update: Update
    comparison: object

    @property
    def accepted(self):
        return self.comparison.status == "better"

    @property
    def selected(self):
        return Circuit.from_dict(self.update.candidate if self.accepted else self.update.reference)

    def export(self, path):
        root = Path(path)
        root.mkdir(parents=True, exist_ok=False)
        write(root / "update.json", self.update.dump())
        self.comparison.save(root / "comparison.json")
        (root / "circuit.qasm").write_text(self.selected.qasm(measure=False), encoding="utf8")
        write(
            root / "selection.json",
            dict(
                selected="candidate" if self.accepted else "reference",
                source=self.update.source,
                ledger=self.comparison.ledger,
                observables=self.update.observables,
                preparation="Apply after delivery of the same source. Measure the stated observable separately.",
            ),
        )
        return root


class CertificateLoss:
    """Smooth, differentiable upper bound on new loss minus incumbent loss.

    The vector consists of gate parameters followed by one dual multiplier
    per archive constraint. There is no derivative through a QPU or eigensolver.
    The trace exponential gives a Gibbs expectation for the analytic VJP.
    """

    def __init__(
        self, lab, circuit, observable, initial, *, anchors=None, temperature=0.003, reference=None
    ):
        if circuit.wires != lab.initial.wires:
            raise ValueError("Circuit and source widths differ")
        self.source = lab.initial.source
        self.ledger = lab.ledger
        self.terms = _terms(observable, circuit.wires)
        if not self.terms:
            raise ValueError("Use a nonzero objective")
        self.model = circuit.compile(self.terms)
        self.theta = circuit.parameters(initial).copy()
        self.reference = (
            circuit.bound(initial) if reference is None else Circuit.from_dict(reference.serialize())
        )
        if self.reference.wires != circuit.wires:
            raise ValueError("Incumbent width differs")
        prior = _requirement(self.reference, self.terms)
        self.weights = _weights(self.model, self.terms)
        needed = tuple(dict.fromkeys([*self.model.words, *prior]))
        if anchors is None:
            anchors = lab.evidence.suggest([(w, 1.0) for w in needed if w != "I"], lab.max_rank)
        if isinstance(anchors, str):
            anchors = (anchors,)
        self.anchors = tuple(dict.fromkeys([*needed, *anchors]))
        space = moment_space(self.anchors, circuit.wires, max_rank=lab.max_rank)
        self.region = lab.evidence.region(space)[0]
        if self.region.center is None:
            raise ValueError(
                "Could not verify a compatible source. Check for drift or inconsistent data."
            )
        idx = {**{w: i for i, w in enumerate(space.words)}, "I": space.size}
        self.original = np.zeros(space.size + 1)
        for w, d in prior.items():
            self.original[idx[w]] = d
        self.lookup = np.array([idx[w] for w in self.model.words], dtype=int)
        self.temperature = real(temperature, "temperature", 1.0e-8, 1000.0)
        self.smoothing = self.temperature / (1 + len(self.region.mid))

    def _identity(self):
        return fingerprint(
            dict(
                ledger=self.ledger,
                model=self.model.circuit.serialize(),
                terms=self.terms,
                reference=self.reference.serialize(),
                anchors=self.anchors,
                temperature=self.temperature,
            )
        )

    def _vector(self, vector):
        v = np.asarray(vector, dtype=float)
        if v.shape != (self.model.nparam + len(self.region.mid),) or not np.all(np.isfinite(v)):
            raise ValueError("Wrong joint gate and certificate vector")
        return v

    def pack(self, angles=None):
        a = self.theta if angles is None else self.model.circuit.parameters(angles)
        return np.r_[a, np.zeros(len(self.region.mid))]

    def _gibbs(self, h):
        space = self.region.space
        if not h.size:
            return 0.0, h
        if not isinstance(space, Register):
            value, z = self._local_gibbs(space, h, self.temperature)
            return float(value), z
        # Bound the total smoothing penalty even on a wide register.
        tau = self.temperature / len(space.blocks)
        z = np.empty_like(h)
        values = []
        for block, _, idx in space.groups:
            level, z[idx] = self._local_gibbs(block, h[idx], tau)
            values.extend(level)
        return math.fsum(values), z

    @staticmethod
    def _local_gibbs(space, h, tau):
        if isinstance(space, Spin):
            norm = space.maximum(h)
            y = norm / tau
            slope = np.divide(np.tanh(y), norm, out=np.full_like(norm, 1 / tau), where=norm != 0)
            return tau * np.logaddexp(y, -y), h * slope[..., None]
        a = space.matrices(h)
        if space.pairs:
            eig, unitary = np.linalg.eigh(a)
        else:
            eig = a[..., 0]
        maximum = eig.max(axis=(-1, -2), keepdims=True)
        ex = np.exp((eig - maximum) / tau)
        total = ex.sum(axis=(-1, -2), keepdims=True)
        prob = ex / total
        state = (
            (unitary * prob[..., None, :]) @ unitary.swapaxes(-1, -2).conj()
            if space.pairs
            else prob[..., None]
        )
        z = space.coefficients(state * space.degree)
        return (maximum + tau * np.log(total))[..., 0, 0], z

    def value_and_grad(self, vector):
        v = self._vector(vector)
        model, r = self.model, self.region
        theta, w = v[: model.nparam], v[model.nparam :]
        path, trig = model._evaluate(theta)
        change = -self.original
        change[self.lookup] += _coef(model, path, self.weights)
        smooth, z = self._gibbs(change[:-1] - w @ r.a)
        abs_w = np.hypot(w, self.smoothing)
        value = change[-1] + smooth + w @ r.mid + abs_w @ r.rad
        grad_w = r.mid + (w / abs_w) * r.rad - r.a @ z
        moments = np.r_[z, 1.0][self.lookup]
        grad_angles = model._vjp(trig, moments[None], self.weights[None])
        return float(value), np.concatenate([grad_angles, grad_w])

    def torch(self):
        from .integrations import torch_loss

        return torch_loss(self)

    def nominal(self):
        # A feasible completion is only a proposal generator. All decisions
        # go through a worst-case re-evaluation on the original evidence.
        moments = np.r_[self.region.center, 1.0][self.lookup]
        return self.model.energy(moments, self.weights)

    def update(self, vector):
        candidate = self.model.circuit.bound(self._vector(vector)[: self.model.nparam])
        return Update.between(self.source, self.reference, candidate, self.terms)


@dataclass(frozen=True)
class Training:
    proposal: Update
    angles: tuple[float, ...]
    method: str
    evaluations: int
    failed_steps: int
    robust_loss: float
    ledger: str
    anchors: tuple[str, ...]

    def select(self, lab, *, margin=0.0):
        return self.proposal.select(lab, anchors=self.anchors, margin=margin)


def fit(
    lab,
    circuit,
    observable,
    initial,
    *,
    anchors=None,
    reference=None,
    steps=80,
    restarts=2,
    temperature=0.003,
    seed=17,
):
    """Optimize gate angles and a spectral witness against the same data."""
    loss = CertificateLoss(
        lab, circuit, observable, initial, anchors=anchors, reference=reference, temperature=temperature
    )
    model = loss.model
    if model.nparam == 0:
        raise ValueError("Name at least one gate angle or compare fixed circuits with Update.between")
    rng = np.random.default_rng(whole(seed, "seed"))
    starts = whole(restarts, "restarts", 1, 100)
    whole(steps, "steps", 1, 10000)
    objective = loss.nominal()
    nominal = []
    evaluations = rejected = 0
    for i in range(starts):
        point = loss.theta if i == 0 else loss.theta + rng.uniform(-math.pi, math.pi, len(loss.theta))
        result = Optimizer(objective, point).run(steps)
        evaluations += result.evaluations
        rejected += result.rejected
        nominal.append(result)
    best = min(nominal, key=lambda z: z.loss)
    trained = []
    for point in [best.angles, loss.theta]:
        record = Optimizer(loss, loss.pack(point)).run(steps)
        trained.append(record)
        evaluations += record.evaluations
        rejected += record.rejected
        if np.array_equal(best.angles, loss.theta):
            break
    chosen = min(trained, key=lambda z: z.loss)
    # If the optimized guarantee collapses to the incumbent, expose the
    # nominal rival for acquisition. No rival is deployed without a check.
    vector = chosen.angles
    method = "robust"
    upper = chosen.loss
    if chosen.loss >= 0:
        evaluations += 1
        point_loss = objective(vector[: model.nparam])
    if chosen.loss >= 0 and (
        np.linalg.norm(vector[: model.nparam] - loss.theta) < 1.0e-4 or best.loss < point_loss - 1.0e-7
    ):
        vector = loss.pack(best.angles)
        method = "nominal proposal"
        upper = loss.value_and_grad(vector)[0]
        evaluations += 1
    return Training(
        loss.update(vector),
        tuple(map(float, vector[: model.nparam])),
        method,
        evaluations,
        rejected,
        upper,
        loss.ledger,
        loss.anchors,
    )
