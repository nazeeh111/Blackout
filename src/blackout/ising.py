"""Local RX/ZZ dynamics on arbitrary simple graphs without path expansion.

The supported outputs are X, Y, Z and directed XZ and YZ edge moments.
Use product trees to differentiate through vanishing factors without division.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._io import fingerprint, whole
from .circuits import parse, word_name
from .dynamics import _check_inputs, _edges, diagnostic_words, ising
from .propagation import Change
from .shadows import Unsupported


def _tree(f, v=None):
    """All one-factor omissions and, optionally, their tangents."""
    levels = []
    while f.shape[-1] > 1:
        levels.append((f, v))
        a, b = f[..., ::2], f[..., 1::2]
        if v is not None:
            v = v[..., ::2] * b + a * v[..., 1::2]
        f = a * b
    total = f[..., 0]
    tangent = None if v is None else v[..., 0]
    omit = np.ones_like(f)
    other = None if v is None else np.zeros_like(v)
    for f, v in reversed(levels):
        siblings = np.arange(f.shape[-1]) ^ 1
        before = np.repeat(omit, 2, axis=-1)
        if other is not None:
            other = np.repeat(other, 2, axis=-1) * f[..., siblings] + before * v[..., siblings]
        omit = before * f[..., siblings]
    return total, omit, tangent, other


@dataclass(frozen=True)
class _Group:
    sites: np.ndarray
    arcs: np.ndarray
    neighbors: np.ndarray
    valid: np.ndarray


class IsingKernel:
    """Exact one-step sparse-graph evaluator. Operates on product inputs."""

    def __init__(self, wires, edges=None):
        self.wires = whole(wires, "wires", 1, 65536)
        self.edges = _edges(wires, edges)
        self.circuit = ising(wires, self.edges)
        self.words = diagnostic_words(wires, self.edges)
        self.nparam = wires + len(self.edges)
        self._ids = {word: i for i, word in enumerate(self.words)}
        # Arc 2e uses X/Y on the first wire, 2e+1 on the second.
        adjacent = [[] for _ in range(wires)]
        for i, (a, b) in enumerate(self.edges):
            adjacent[a].append((2 * i, b))
            adjacent[b].append((2 * i + 1, a))
        by_size = {}
        for site, items in enumerate(adjacent):
            if items:
                width = 1 << (len(items) - 1).bit_length()
                by_size.setdefault(width, []).append(site)
        self.groups = []
        for width, nodes in by_size.items():
            arcs = np.full((len(nodes), width), 2 * len(self.edges), dtype=np.int64)
            neighbors = np.zeros_like(arcs)
            for i, k in enumerate(nodes):
                for j, (a, b) in enumerate(adjacent[k]):
                    arcs[i, j] = a
                    neighbors[i, j] = b
            self.groups.append(_Group(np.asarray(nodes), arcs, neighbors, arcs < 2 * len(self.edges)))

    def stats(self):
        return dict(
            wires=self.wires,
            parameters=self.nparam,
            edges=len(self.edges),
            outputs=len(self.words),
            engine="commuting-product",
            factor_slots=sum(g.arcs.size for g in self.groups),
            index_bytes=sum(
                a.nbytes for g in self.groups for a in (g.sites, g.arcs, g.valid, g.neighbors)
            ),
        )

    def _indices(self, words):
        if words is None:
            return np.arange(len(self.words))
        if isinstance(words, str):
            words = (words,)
        names = [word_name(parse(w, self.wires)) for w in words]
        if not names or len(names) != len(set(names)) or any(w not in self._ids for w in names):
            raise ValueError("Choose distinct local XYZ or directed XZ and YZ edge observables")
        return np.asarray([self._ids[w] for w in names])

    def _evaluate(self, params, inputs, target=None, weights=None):
        p = self.circuit.parameters(params)
        n = self.wires
        if inputs.shape[1] != n:
            raise ValueError("Probe width differs")
        x, y, z = np.moveaxis(inputs, 2, 0)
        c, s = np.cos(p[:n]), np.sin(p[:n])
        t = z * c + y * s
        r = x + 1j * (y * c - z * s)
        a = np.r_[np.cos(p[n:]), 1.0]
        b = np.r_[np.sin(p[n:]), 0.0]
        batch = len(inputs)
        single = r.copy()
        pairs = np.zeros((batch, 2 * len(self.edges)), dtype=complex)
        cache = []
        for group in self.groups:
            i, j, valid = group.sites, group.arcs, group.valid
            u = t[:, group.neighbors]
            cos, sin = a[j // 2], b[j // 2]
            f = cos + 1j * sin * u
            g = cos * u + 1j * sin
            product, omitted, _, _ = _tree(f)
            single[:, i] *= product
            pred = r[:, i, None] * g * omitted
            pairs[:, j[valid]] = pred[:, valid]
            if target is not None:
                cache.append((group, u, cos, sin, f, g))
        measured = np.concatenate(
            (
                np.stack([single.real, single.imag, t], axis=2).reshape(batch, 3 * n),
                np.stack([pairs.real, pairs.imag], axis=2).reshape(batch, -1),
            ),
            axis=1,
        )
        if target is None:
            return measured
        error = measured - target
        cot = weights * error
        value = 0.5 * np.sum(cot * error)
        dx, dy, dz = np.moveaxis(cot[:, : 3 * n].reshape(batch, n, 3), 2, 0)
        linear = dx - 1j * dy
        pair = np.zeros((batch, 2 * len(self.edges) + 1), dtype=complex)
        pair[:, :-1] = cot[:, 3 * n :: 2] - 1j * cot[:, 3 * n + 1 :: 2]
        gradient = np.zeros(self.nparam)
        dr = linear.copy()
        for group, u, cos, sin, f, g in cache:
            i, j, valid = group.sites, group.arcs, group.valid
            v = pair[:, j]
            product, omit, dprod, domit = _tree(f, v * g)
            dr[:, i] = linear[:, i] * product + dprod
            df = r[:, i, None] * (linear[:, i, None] * omit + domit)
            dg = r[:, i, None] * v * omit
            dt = (df * (1j * sin) + dg * cos).real
            edge = (df * (-sin + 1j * u * cos) + dg * (-u * sin + 1j * cos)).real
            gradient[n:] += np.bincount(
                j[valid] // 2, weights=edge.sum(axis=0)[valid], minlength=len(self.edges)
            )
            by_site = (dt * r.imag[:, group.neighbors]).sum(axis=0)
            gradient[:n] += np.bincount(group.neighbors[valid], weights=by_site[valid], minlength=n)
        gradient[:n] += np.sum((dr * (-1j * t)).real + dz * r.imag, axis=0)
        return float(value), gradient

    def predict(self, params, inputs, words=None):
        indices = self._indices(words)
        return self._evaluate(params, _check_inputs(inputs))[:, indices]

    def match(self, inputs, targets, *, words=None, weights=None):
        return IsingFit(self, inputs, targets, words, weights)


class IsingFit:
    def __init__(self, model, inputs, targets, words, weights):
        self.model = model
        self.x = _check_inputs(inputs).copy()
        self.indices = model._indices(words)
        self.words = tuple(model.words[i] for i in self.indices)
        shape = len(inputs), len(self.indices)
        if isinstance(targets, (tuple, list)) and len(targets) and hasattr(targets[0], "moments"):
            targets = np.array([t.moments(self.words) for t in targets])
        v = np.asarray(targets, dtype=float)
        if v.shape != shape or not np.all(np.isfinite(v)):
            raise ValueError("Use one target per probe and selected observable")
        weights = (
            np.full(shape, 1.0 / v.size)
            if weights is None
            else np.broadcast_to(np.asarray(weights, dtype=float), shape)
        )
        if not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("Supply nonnegative weights")
        self.targets = np.zeros((shape[0], len(model.words)))
        self.weights = np.zeros_like(self.targets)
        self.targets[:, self.indices] = v
        self.weights[:, self.indices] = weights

    def _identity(self):
        from hashlib import sha256

        def stamp(x):
            return sha256(np.asarray(x, dtype="<f8").tobytes()).hexdigest()

        return fingerprint(
            dict(
                engine="ising/2",
                wires=self.model.wires,
                edges=self.model.edges,
                words=self.words,
                x=stamp(self.x),
                targets=stamp(self.targets),
                weights=stamp(self.weights),
            )
        )

    def value_and_grad(self, params):
        return self.model._evaluate(params, self.x, self.targets, self.weights)

    def __call__(self, params):
        return self.value_and_grad(params)[0]

    def torch(self):
        from .integrations import torch_loss

        return torch_loss(self)

    def change(self, old, new):
        a, b = (self.model.predict(params, self.x, self.words) for params in (old, new))
        w = self.weights[:, self.indices]
        arithmetic = 64 * np.finfo(float).eps * self.model.nparam * float(w.sum())
        return Change(float(0.5 * np.sum(w * (a * a - b * b))), self.words, w * (b - a), arithmetic)


def measured_words(logs, edges):
    """Common usable diagnostics only. Empty matches and full erasures stay absent."""
    if not logs:
        raise ValueError("Need at least one archive")
    candidates = diagnostic_words(logs[0].wires, edges)
    common = tuple(
        w for w in candidates if all(q.coverage(w).matches > q.coverage(w).lost for q in logs)
    )
    if not common:
        raise Unsupported(candidates)
    return common
