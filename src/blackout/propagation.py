"""Compile local Pauli paths once. Evaluation and reverse passes use flat arrays."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import cos, sin

import numpy as np

from ._io import whole
from .circuits import Circuit, clifford, locals_of, parse, product_i, word_name


class PathLimit(ValueError):
    """The exact expansion needs more paths. No terms were silently dropped."""


def _product(codes, wires):
    """Gather the product-state moments for a whole batch of probes."""
    points = np.asarray(wires, dtype=float)
    if points.ndim == 2:
        points = points[None]
    if (
        points.ndim != 3
        or points.shape[-1] != 3
        or not len(points)
        or not np.all(np.isfinite(points))
        or np.max(np.linalg.norm(points, axis=-1)) > 1 + 1e-9
    ):
        raise ValueError("Use Bloch triples inside the unit ball with shape (batch, wires, 3)")
    moments = np.ones((len(points), len(codes)))
    for k, word in enumerate(codes):
        for i, p in locals_of(word):
            moments[:, k] *= points[:, i, "XYZ".index(p)]
    return moments


def _compile_one(gates, q, nparam, limit, cut):
    branches = [(q, 1.0, ())]
    removed = []
    for gate, direction in gates:
        after = []
        for p, coeff, path in branches:
            if gate.name != "rot":
                sign, new = clifford(gate, p)
                candidates = ((new, coeff * sign, path),)
            else:
                expanded = product_i(gate.word, p)
                if expanded is None:
                    after.append((p, coeff, path))
                    continue
                factor, new = expanded
                if gate.index < 0:
                    candidates = (
                        (p, coeff * cos(gate.angle), path),
                        (new, direction * factor * coeff * sin(gate.angle), path),
                    )
                else:
                    candidates = (
                        (p, coeff, (*path, gate.index)),
                        (new, direction * factor * coeff, (*path, gate.index + nparam)),
                    )
            for dest, c, tape in candidates:
                if not c:
                    continue
                if cut and (dest[0] | dest[1]).bit_count() > cut:
                    # The rest of this branch is a unitary conjugate of
                    # a unit-norm Pauli. Pay its coefficient exactly once.
                    removed.append((None, abs(c), tape))
                else:
                    after.append((dest, c, tape))
        if len(after) + len(removed) > limit:
            raise PathLimit(f"Exceeded path budget of {limit}. Reduce locality or set a weight cutoff.")
        branches = after
    if len(branches) + len(removed) > limit:
        raise PathLimit("Exceeded path budget")
    return branches + removed


@dataclass(frozen=True)
class Change:
    """Positive values mean that the second loss is smaller."""

    offset: float
    words: tuple[str, ...]
    coefficients: np.ndarray
    approximation: float = 0.0

    def __post_init__(self):
        v = np.array(self.coefficients, dtype=float, copy=True)
        if v.ndim == 1:
            v = v[None, :]
        if (
            v.ndim != 2
            or v.shape[1] != len(self.words)
            or not len(v)
            or not np.all(np.isfinite(v))
            or not np.isfinite(self.offset)
            or self.approximation < 0
            or not np.isfinite(self.approximation)
        ):
            raise ValueError("Malformed objective difference")
        if len(set(self.words)) != len(self.words):
            raise ValueError("Combine duplicate words")
        v.flags.writeable = False
        object.__setattr__(self, "words", tuple(self.words))
        object.__setattr__(self, "coefficients", v)

    def dump(self):
        return dict(
            offset=float(self.offset),
            words=list(self.words),
            coefficients=self.coefficients.tolist(),
            approximation=float(self.approximation),
        )


class Compiled:
    """An exact or explicitly truncated circuit map on Pauli observables.

    direction='backward' computes U* P U. 'forward' computes U P U*.
    An output is a sum of path weights times source moments. Runtime and
    memory depend on the number of paths and factors, not state dimension.
    """

    def __init__(
        self, circuit, observables, *, direction="backward", max_paths=250000, max_weight=None
    ):
        if not isinstance(circuit, Circuit) or direction not in ("forward", "backward"):
            raise ValueError("Choose a circuit and forward or backward propagation")
        if isinstance(observables, str):
            observables = (observables,)
        self.circuit = Circuit.from_dict(circuit.serialize())
        self.observables = tuple(word_name(parse(o, circuit.wires)) for o in observables)
        if not self.observables or len(set(self.observables)) != len(self.observables):
            raise ValueError("Supply distinct observables")
        self.direction = direction
        limit = whole(max_paths, "max_paths", 1, 10000000)
        cut = 0 if max_weight is None else whole(max_weight, "max_weight", 1, circuit.wires)
        self.nparam = len(circuit.names)
        ordered = list(circuit.gates)
        if direction == "backward":
            ordered.reverse()
        sign = 1.0 if direction == "backward" else -1.0
        # Walk only gates in the past light cone of each query. A gate
        # touching no currently possible support commutes with every path.
        by_wire = defaultdict(list)
        for i, gate in enumerate(ordered):
            for w in gate.wires:
                by_wire[w].append(i)
        rows = []
        self.cone_gates = 0
        # Successors in the causal cone of a local query, in tape order.
        import heapq
        from bisect import bisect_right

        for out, word in enumerate(self.observables):
            p = parse(word, circuit.wires)
            active = []

            def advance(w, j, heap=active):
                seq = by_wire[w]
                k = bisect_right(seq, j)
                if k < len(seq):
                    heapq.heappush(heap, seq[k])

            for wire, _ in locals_of(p):
                advance(wire, -1)
            relevant = []
            prev = -1
            while active:
                j = heapq.heappop(active)
                if j == prev:
                    continue
                prev = j
                g = ordered[j]
                relevant.append((g, sign))
                for w in g.wires:
                    advance(w, j)
            self.cone_gates += len(relevant)
            branches = _compile_one(relevant, p, self.nparam, limit - len(rows), cut)
            rows.extend((out, *row) for row in branches)
        if not rows:
            raise ValueError("No paths remain")
        self.codes = tuple(sorted({p for _, p, _, _ in rows if p is not None}))
        self.words = tuple(map(word_name, self.codes))
        index = {word: k for k, word in enumerate(self.codes)}
        self._output = np.array([i for i, _, _, _ in rows], dtype=np.int64)
        self._source = np.array([index.get(p, -1) for _, p, _, _ in rows], dtype=np.int64)
        self._kept = self._source >= 0
        self._scale = np.array([c for _, _, c, _ in rows])
        # Bucket by path length. No (paths x parameters) Jacobian.
        lengths = defaultdict(list)
        for j, (_, _, _, f) in enumerate(rows):
            if f:
                lengths[len(f)].append(j)
        self._groups = [
            (np.array(group, dtype=np.int64), np.array([rows[j][-1] for j in group], dtype=np.int64))
            for group in lengths.values()
        ]
        self.paths = len(rows)
        self.removed = int((~self._kept).sum())

    def stats(self):
        return dict(
            wires=self.circuit.wires,
            parameters=self.nparam,
            gates=len(self.circuit.gates),
            outputs=len(self.observables),
            words=len(self.words),
            paths=self.paths,
            factors=sum(f.size for _, f in self._groups),
            cone_gates=self.cone_gates,
            dropped=self.removed,
            bytes=sum(a.nbytes for a in (self._scale, self._output, self._source, self._kept))
            + sum(i.nbytes + f.nbytes for i, f in self._groups),
        )

    def _evaluate(self, theta):
        p = self.circuit.parameters(theta)
        trig = np.concatenate((np.cos(p), np.sin(p)))
        value = self._scale.copy()
        for group, factors in self._groups:
            value[group] *= np.prod(trig[factors], axis=1)
        return value, trig

    def _reverse(self, trig, adjoint):
        d = self.nparam
        grad = np.zeros(2 * d)
        # Prefix and suffix products keep derivatives correct at zero.
        for group, factors in self._groups:
            v = trig[factors]
            left = np.ones_like(v)
            right = np.ones_like(v)
            left[:, 1:] = np.cumprod(v[:, :-1], axis=1)
            right[:, :-1] = np.cumprod(v[:, 1:][:, ::-1], axis=1)[:, ::-1]
            contrib = left * right * (adjoint[group] * self._scale[group])[:, None]
            grad += np.bincount(factors.ravel(), weights=contrib.ravel(), minlength=2 * d)
        return grad[d:] * trig[:d] - grad[:d] * trig[d:]

    def _moments(self, source):
        v = np.asarray(source, dtype=float)
        if v.ndim == 1:
            v = v[None, :]
        if v.ndim != 2 or not len(v) or v.shape[1] != len(self.words) or not np.all(np.isfinite(v)):
            raise ValueError("Source columns must follow compiled.words")
        return v

    def moments(self, product_states):
        states = np.asarray(product_states, dtype=float)
        if states.ndim not in (2, 3) or states.shape[-2] != self.circuit.wires:
            raise ValueError("Product input has wrong wire count")
        return _product(self.codes, states)

    def _forward(self, values, moments):
        keep = self._kept
        index = self._source[keep]
        w = values[keep]
        return np.array(
            [
                np.bincount(
                    self._output[keep], weights=source[index] * w, minlength=len(self.observables)
                )
                for source in moments
            ]
        )

    def predict(self, theta, moments):
        return self._forward(self._evaluate(theta)[0], self._moments(moments))

    def roundoff(self, weights):
        """Conservative float64 allowance before cancellation of a circuit.

        Per active path, charge trigonometry, products and the sum into a
        coefficient. Assumes normal IEEE arithmetic and absolute errors of
        a few ulps on the unit interval for sine/cosine. This is an
        engineering guard, not an interval-arithmetic implementation.
        """
        if (
            not self.removed
            and self.paths == len(self.words) == len(self.observables)
            and not self._groups
            and np.all(np.abs(self._scale) == 1.0)
        ):
            return 0.0
        mass = np.sum(np.abs(np.asarray(weights, dtype=float)), axis=0)
        by_output = np.bincount(self._output, minlength=len(self.observables))
        original = float(np.sum(mass * by_output))
        gamma = (8 * len(self.circuit.gates) + 2 * self.paths + 16) * np.finfo(float).eps
        return 2.0 * gamma * original

    def errors(self, theta):
        """Worst-case additive error per output from all truncated branches."""
        lost = ~self._kept
        v, _ = self._evaluate(theta)
        return np.bincount(self._output[lost], weights=np.abs(v[lost]), minlength=len(self.observables))

    def _vjp(self, trig, moments, cotangent):
        adj = np.zeros(self.paths)
        idx = self._kept
        for m, v in zip(moments, cotangent, strict=True):
            adj[idx] += m[self._source[idx]] * v[self._output[idx]]
        return self._reverse(trig, adj)

    def energy(self, moments, weights=None):
        """A linear combination of compiled expectations on fixed source states."""
        if hasattr(moments, "moments"):
            moments = moments.moments(self.words)
        return Objective(self, self._moments(moments), weights=weights)

    def match(self, inputs, targets, weights=None):
        """Fit one circuit to local observations of multiple product probes."""
        return Objective(self, self.moments(inputs), targets=targets, weights=weights)


class Objective:
    def __init__(self, compiled, moments, *, targets=None, weights=None):
        self.model = compiled
        self.moments = np.array(moments, dtype=float, copy=True)
        obs = compiled.observables
        shape = (len(moments), len(obs))
        if hasattr(targets, "moments"):
            targets = targets.moments(obs)
        if isinstance(targets, (tuple, list)) and targets and hasattr(targets[0], "moments"):
            targets = np.array([q.moments(obs) for q in targets])
        self.targets = (
            None if targets is None else np.asarray(targets, dtype=float).reshape(shape).copy()
        )
        if self.targets is not None and not np.all(np.isfinite(self.targets)):
            raise ValueError("Nonfinite targets")
        if weights is None:
            weights = np.full(shape, 1 / np.prod(shape))
        elif isinstance(weights, dict):
            weights = [weights[o] for o in obs]
        self.weights = np.broadcast_to(np.asarray(weights, dtype=float), shape).copy()
        if not np.all(np.isfinite(self.weights)):
            raise ValueError("Nonfinite weights")
        if self.targets is not None and np.any(self.weights < 0):
            raise ValueError("Loss weights must be nonnegative")

    def value_and_grad(self, theta):
        coef, trig = self.model._evaluate(theta)
        predictions = self.model._forward(coef, self.moments)
        if self.targets is not None:
            delta = predictions - self.targets
            loss = np.sum(0.5 * self.weights * delta**2)
            partial = self.weights * delta
        else:
            loss = np.sum(self.weights * predictions)
            partial = self.weights
        return float(loss), self.model._vjp(trig, self.moments, partial)

    def __call__(self, theta):
        return self.value_and_grad(theta)[0]

    def torch(self):
        from .integrations import torch_loss

        return torch_loss(self)

    def change(self, old, new):
        """Return a linear estimand for old loss minus new loss.

        For least squares the entire unknown target-square term cancels.
        The result can be measured on an independent archive from the
        same process. Bounds on path pruning assume physical true moments.
        """
        m = self.model
        a, b = m._evaluate(old)[0], m._evaluate(new)[0]
        ea, eb = m.errors(old), m.errors(new)
        if self.targets is not None:
            x, y = m._forward(a, self.moments), m._forward(b, self.moments)
            # True targets and exact predictions are inside [-1,1].
            error = np.sum(self.weights * (ea * (2 + ea / 2) + eb * (2 + eb / 2))) + 8 * m.roundoff(
                self.weights
            )
            return Change(
                float(np.sum(0.5 * self.weights * (x * x - y * y))),
                m.observables,
                self.weights * (y - x),
                float(error),
            )
        kept = m._kept
        result = np.array(
            [
                np.bincount(
                    m._source[kept], weights=(a - b)[kept] * w[m._output[kept]], minlength=len(m.words)
                )
                for w in self.weights
            ]
        )
        max_error = float(np.sum(np.abs(self.weights) * (ea + eb))) + 2 * m.roundoff(self.weights)
        return Change(0.0, m.words, result, max_error)
