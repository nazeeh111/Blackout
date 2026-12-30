"""Exact likelihood of arbitrary local Pauli records for RX/ZZ forests.

Trace each source copy with its own measurement effect. Reverse differentiation
of the tree contraction computes all field and interaction derivatives. This
uses the full joint bit strings, including features absent from the diagnostic
loss. It does not require a statevector or materialize a density matrix.
"""

from __future__ import annotations

import math

import numpy as np

from ._io import fingerprint, real, whole
from .dynamics import _check_inputs, _edges, ising
from .shadows import Shadows


def _elimination(n, edges):
    # Complete a disconnected forest with virtual zero-angle links to site
    # zero. Their pair factor is identically one. Never drop cycle edges.
    adjacency = [[] for _ in range(n)]
    for j, (a, b) in enumerate(edges):
        adjacency[a].append((b, j))
        adjacency[b].append((a, j))
    seen = set()
    order = []
    for root in range(n):
        if root in seen:
            continue
        if root:
            order.append((root, 0, None))
        todo = [(root, -1)]
        seen.add(root)
        while todo:
            a, parent = todo.pop()
            for b, j in adjacency[a]:
                if b == parent:
                    continue
                if b in seen:
                    raise ValueError(
                        "Exact likelihood requires a forest. Use the factor engine on graphs with cycles."
                    )
                seen.add(b)
                todo.append((b, a))
                order.append((b, a, j))
    return tuple(reversed(order))


def _responses(bases, bits, visibility):
    # Flatten the pair of ket/bra indices as (00,01,10,11). Return
    # E^T for each measurement outcome. A missing site contributes I.
    v = (1.0 - 2.0 * bits) * visibility
    lost = bits < 0
    v[lost] = 0.0
    a = v * (bases == 2)
    b = v * ((bases == 0) + 1j * (bases == 1))
    e = 0.5 * np.stack([1 + a, b, b.conj(), 1 - a], axis=-1)
    e[lost] *= 2.0
    return e


def _sites(probe, angles):
    x, y, z = probe.T
    c, s = np.cos(angles), np.sin(angles)
    u, t = c * y - s * z, c * z + s * y
    rho = 0.5 * np.stack([1 + t, x - 1j * u, x + 1j * u, 1 - t], axis=-1)
    derivative = 0.5 * np.stack([u, 1j * t, -1j * t, -u], axis=-1)
    return rho, derivative


_KET = np.array([1, 1, -1, -1])
_BRA = np.array([1, -1, 1, -1])
_PHASE = -0.5j * (np.outer(_KET, _KET) - np.outer(_BRA, _BRA))


def _propagate(x, matrix):
    return np.einsum("bi,ij->bj", x, matrix)


class TreeLikelihood:
    """Negative conditional log likelihood in nats per copy.

    One latent state per known product probe. Fixed symmetric independent
    readout error is optional. 'contamination' mixes in a uniform bit
    string per shot. Keep it positive for a finite loss at zero probability.
    Losses are rejected unless independent erasure is explicitly assumed.
    """

    def __init__(
        self,
        inputs,
        logs,
        *,
        edges=None,
        readout=0.0,
        contamination=1.0e-6,
        independent_erasure=False,
        chunk=2048,
    ):
        self.inputs = _check_inputs(inputs).copy()
        self.logs = tuple(logs)
        self.wires = n = self.inputs.shape[1]
        if len(self.logs) != len(self.inputs) or any(
            not isinstance(q, Shadows) or q.wires != n or not q.n for q in self.logs
        ):
            raise ValueError("Need a nonempty shot log per input with all wire labels")
        if any(self.logs[i].overlaps(q) for i in range(len(self.logs)) for q in self.logs[:i]):
            raise ValueError("Overlapping histories")
        if type(independent_erasure) is not bool or (
            not independent_erasure and any(q.rows_with_loss for q in self.logs)
        ):
            raise ValueError("A missing bit requires an explicit independent erasure model")
        error = np.broadcast_to(np.asarray(readout, dtype=float), (n,)).copy()
        if not np.isfinite(error).all() or np.any((error < 0.0) | (error > 0.5)):
            raise ValueError("Supply one symmetric readout error in [0,.5] per wire")
        self.visibility = 1.0 - 2.0 * error
        self.contamination = real(contamination, "contamination", 0.0, 0.999999)
        self.chunk = whole(chunk, "chunk", 1, 10**6)
        self.edges = _edges(n, edges)
        self.order = _elimination(n, self.edges)
        self.circuit = ising(n, self.edges)
        self.shots = sum(q.n for q in self.logs)

    def _identity(self):
        return fingerprint(
            dict(
                likelihood="forest-v1",
                edges=self.edges,
                probes=self.inputs.tolist(),
                contamination=self.contamination,
                visibility=self.visibility.tolist(),
                chunk=self.chunk,
                logs=[q.digest for q in self.logs],
            )
        )

    def _vector(self, values):
        return self.circuit.parameters(values)

    def stats(self):
        return dict(
            engine="tree-likelihood",
            wires=self.wires,
            edges=len(self.edges),
            parameters=len(self.circuit.names),
            chunk=self.chunk,
            shots=self.shots,
            readout=((1 - self.visibility) / 2).tolist(),
            contamination=self.contamination,
            marginalized_bits=sum(int((s.bits < 0).sum()) for s in self.logs),
        )

    def _contract(self, rho, derivative, matrices, bases, bits, *, reverse, per_shot=False):
        # Contiguous per-wire shot arrays, dimensions (wire,batch,4).
        responses = _responses(bases, bits, self.visibility).swapaxes(0, 1).copy()
        states = list(responses * rho[:, None, :])
        history = []
        logs = np.zeros(len(bits))
        for child, parent, j in self.order:
            factor = states[child]
            if j is None:
                message = np.sum(factor, axis=-1, keepdims=True)
            else:
                message = _propagate(factor, matrices[j])
            original = states[parent]
            combined = original * message
            # Scale factors cancel exactly between the payload and log
            # normalizer. They are constants for the reverse pass.
            scale = np.maximum(np.max(np.abs(combined), axis=-1), 1.0e-180)
            logs += np.log(scale)
            states[parent] = combined / scale[:, None]
            if reverse:
                history.append((original, message, scale[:, None]))
        trace = np.sum(states[0], axis=1)
        if np.max(np.abs(trace.imag)) > 1.0e-7 or np.min(trace.real) < -1.0e-7:
            raise ArithmeticError("Unstable contraction. Inspect highly improbable outcomes.")
        t = np.maximum(0.0, trace.real)
        with np.errstate(divide="ignore"):
            logs += np.log(t)
        weight = np.ones_like(t)
        if self.contamination:
            model = math.log1p(-self.contamination) + logs
            background = math.log(self.contamination) - math.log(2.0) * np.sum(bits >= 0, axis=1)
            logs = np.logaddexp(model, background)
            weight = np.exp(model - logs)
        if not reverse:
            return logs
        if not np.isfinite(logs).all():
            raise ValueError(
                "Zero probability data. Choose a physically justified readout or contamination model."
            )
        # Differentials are holomorphic contractions followed by a real
        # scalar. Do not insert a complex conjugate on these cotangents.
        adj = [None] * self.wires
        adj[0] = -np.divide(weight, t, out=np.zeros_like(weight), where=t > 0.0)[:, None] * np.ones(
            (1, 4)
        )
        gradient = np.zeros((self.wires + len(self.edges), len(bits)))
        for (child, parent, j), (original, message, scale) in zip(
            reversed(self.order), reversed(history), strict=True
        ):
            shared = adj[parent] / scale
            flow = shared * original
            adj[parent] = shared * message
            if j is None:
                adj[child] = np.sum(flow, axis=-1, keepdims=True) * np.ones((1, 4))
            else:
                dmessage = _propagate(states[child], matrices[j] * _PHASE)
                gradient[self.wires + j] = np.sum(flow * dmessage, axis=1).real
                adj[child] = _propagate(flow, matrices[j].T)
        for i, d in enumerate(adj):
            gradient[i] = np.sum(d * responses[i] * derivative[i], axis=1).real
        if per_shot:
            return -logs, gradient.T
        return -float(logs.sum()), gradient.sum(axis=1)

    def _groups(self, params):
        theta = self._vector(params)
        matrices = np.exp(theta[self.wires :, None, None] * _PHASE)
        for probe, log in zip(self.inputs, self.logs, strict=True):
            rho, derivative = _sites(probe, theta[: self.wires])
            for begin in range(0, log.n, self.chunk):
                idx = slice(begin, begin + self.chunk)
                yield rho, derivative, matrices, log.bases[idx], log.bits[idx]

    def log_probabilities(self, params):
        """In source order, one natural-log probability per actual row."""
        return np.concatenate([self._contract(*batch, reverse=False) for batch in self._groups(params)])

    def value_and_grad(self, params):
        gradient = np.zeros(len(self.circuit.names))
        total = 0.0
        for batch in self._groups(params):
            value, g = self._contract(*batch, reverse=True)
            total += value
            gradient += g
        return total / self.shots, gradient / self.shots

    def scores(self, params):
        """Stream negative log probabilities and per-shot gradients by chunk.

        The output Jacobian for the expectation parameters is never formed.
        The score vectors have qubit fields first, then edges.
        """
        for batch in self._groups(params):
            yield self._contract(*batch, reverse=True, per_shot=True)

    def refine(self, initial, *, ridge=0.01, trust=0.25, backtracks=4):
        """One regularized empirical Fisher step with an actual likelihood check.

        This targets small and medium models. It stores a dense empirical
        covariance but never stores the per-copy gradients for all shots.
        """
        from .optimize import Fit

        theta = self._vector(initial).copy()
        if len(theta) > 2048:
            raise ValueError(
                "Dense score correction is limited to 2048 parameters. Use the factor kernel."
            )
        ridge = real(ridge, "ridge", 1.0e-10, 1000.0)
        trust = real(trust, "trust", 1.0e-6, math.pi)
        backtracks = whole(backtracks, "backtracks", 0, 16)
        info = np.zeros((len(theta), len(theta)))
        score = np.zeros_like(theta)
        value = 0.0
        for losses, g in self.scores(theta):
            info += g.T @ g
            score += g.sum(axis=0)
            value += float(losses.sum())
        if not np.all(np.isfinite(info)):
            raise ArithmeticError("Unstable scores. Inspect contamination and readout.")
        info /= self.shots
        score /= self.shots
        value /= self.shots
        direction = -np.linalg.solve(info + ridge * np.eye(len(info)), score)
        direction /= max(1.0, np.max(np.abs(direction)) / trust)
        for j in range(backtracks + 1):
            candidate = theta + direction
            loss = -float(np.mean(self.log_probabilities(candidate)))
            if math.isfinite(loss) and loss < value:
                # A gradient norm always belongs to the selected vector.
                # Pay and report the last reverse pass explicitly.
                actual, grad = self.value_and_grad(candidate)
                return Fit(candidate, actual, float(np.linalg.norm(grad)), 1, j + 3, j, False)
            direction *= 0.5
        return Fit(theta, value, float(np.linalg.norm(score)), 0, backtracks + 2, backtracks + 1, False)

    def __call__(self, params):
        return self.value_and_grad(params)[0]

    def torch(self):
        from .integrations import torch_loss

        return torch_loss(self)
