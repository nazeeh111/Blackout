"""Bounds for two rival states and a precommitted measurement score.

The optimizer is a batched primal-dual hybrid gradient search. Every iterate
provides a valid outer bound from spectral endpoints. We separately check
inner witnesses, so a finite iteration limit affects tightness, not validity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._io import whole


@dataclass(frozen=True)
class Width:
    # For both signs supply the coefficients of a proof by operator domination.
    weights: np.ndarray
    score: np.ndarray
    bounds: tuple[float, float]
    price: float
    states: np.ndarray | None
    inner: float | None
    steps: int

    @property
    def outer(self):
        return self.bounds[1] - self.bounds[0] + self.price


class _Readout:
    """Apply the score prox to many candidate settings in one pass."""

    def __init__(self, profiles):
        self.profiles = profiles
        self.groups = []
        # Same number of accessible parities implies the same matrix
        # dimensions. The row permutation of outcomes can differ.
        sets = {}
        for i, p in enumerate(profiles):
            sets.setdefault(len(p.indices), []).append(i)
        for ids in sets.values():
            self.groups.append(
                (
                    np.array(ids)[:, None],
                    np.array([profiles[i].indices for i in ids]),
                    np.stack([profiles[i].characters for i in ids]),
                )
            )

    def prox(self, v, step):
        from ._algebra import _simplex

        out = np.zeros_like(v)
        for ids, idx, m in self.groups:
            x = v[ids, idx]
            y = (m @ x[..., None])[..., 0]
            t = step * m.shape[1]
            shrink = y - _simplex(y, t) + _simplex(-y, t)
            shrink[np.sum(abs(y), axis=-1) <= 2 * t] = 0.0
            out[ids, idx] = (shrink[:, None, :] @ m)[:, 0, :] / m.shape[1]
        return out

    def distance(self, z):
        out = np.zeros(len(z))
        for ids, idx, m in self.groups:
            v = (m @ z[ids, idx, None])[..., 0]
            out[ids[:, 0]] = 0.5 * np.mean(abs(v), axis=-1)
        return out

    def spans(self, q):
        out = np.zeros(len(q))
        for ids, idx, m in self.groups:
            v = (m @ q[ids, idx, None])[..., 0]
            out[ids[:, 0]] = np.ptp(v, axis=-1)
        return out


class Region:
    """A state constrained by lower <= A @ moments <= upper."""

    def __init__(self, space, a, lo, hi):
        self.space = space
        self.a = np.asarray(a, dtype=float).reshape(len(lo), space.size)
        self.lo = np.asarray(lo, dtype=float)
        self.hi = np.asarray(hi, dtype=float)
        self.mid = 0.5 * (self.lo + self.hi)
        self.rad = 0.5 * (self.hi - self.lo)
        if np.any(self.rad < 0) or not all(
            np.all(np.isfinite(x)) for x in (self.a, self.mid, self.rad)
        ):
            raise ValueError("Inconsistent or nonfinite region")
        # Upper bound the squared operator norm by absolute row/column sums.
        self.norm2 = (
            0.0 if not len(lo) else float(np.linalg.norm(self.a, 1) * np.linalg.norm(self.a, np.inf))
        )
        self.center = self._center()

    def _center(self):
        """Try to find a state strictly satisfying every recorded constraint.

        Failure only suppresses the optional inner bound. No estimated state
        is needed for a valid outer witness.
        """
        z = np.zeros(self.space.size)
        if not len(self.lo) or self.space.size == 0:
            return z
        if np.all(self.lo < 0) and np.all(self.hi > 0):
            return z
        lipschitz = max(self.norm2, 1.0)
        for fraction in (0.2, 0.001, 0.000001):
            pad = fraction * self.rad
            for _ in range(45):
                v = self.a @ z
                err = np.clip(v, self.lo + pad, self.hi - pad) - v
                if np.all(np.abs(v - self.mid) < self.rad - 1e-10):
                    return z
                z = self.space.project(z + (err @ self.a) / lipschitz) * (1 - 1e-10)
        return None

    def _inner(self, z, menu, price, h):
        """Contract candidate states toward a common feasible center."""
        diff = z[:, 0] - z[:, 1]
        mass = np.ones(len(z))
        if len(self.lo):
            v = z @ self.a.T
            if self.center is not None:
                center = self.a @ self.center
                distance = v - center
                limits = np.where(distance >= 0, self.hi - center, center - self.lo)
                mass = np.minimum(mass, np.min(limits / np.maximum(1e-16, abs(distance)), axis=(1, 2)))
            else:
                mass[np.any((v > self.hi) | (v < self.lo), axis=(1, 2))] = 0.0
        if menu.profiles:
            tv = menu.distance(diff)
            mass = np.minimum(mass, price / np.maximum(tv, 1e-16))
        mass *= 1.0 - 1e-10
        if self.center is None:
            mass = np.where(mass > 0.999999999, 1.0, 0.0)
            pair = z
        else:
            pair = self.center + mass[:, None, None] * (z - self.center)
        return np.where(mass > 0.0, mass * (diff @ h), -np.inf), pair

    def _outer(self, signs, w, q):
        residual = signs - w @ self.a
        residual[:, 0] -= q
        residual[:, 1] += q
        endpoints = self.space.maximum(residual)
        endpoints += w @ self.mid + abs(w) @ self.rad
        # Allow for ordinary double precision in the linear combination and
        # eigensolver. The independent audit checks its own residuals.
        endpoints += 1.0e-10 * (1 + abs(residual).sum(axis=-1) + abs(w).sum(axis=-1))
        return endpoints

    def solve(self, coef, *, profiles=(), price=0.0, steps=240, atol=5e-6):
        """Smallest worst-case width per basis, with explicit gaps."""
        iters = whole(steps, "iterations", 1, 100000)
        h = np.array(coef, dtype=float)
        if h.shape != (self.space.size,) or not np.isfinite(h).all() or not 0 <= price <= 1.0:
            raise ValueError("Bad query or price")
        if not h.any():
            return [Width(np.zeros((2, len(self.lo))), h, (0.0, 0.0), 0.0, None, 0.0, 0)] * max(
                1, len(profiles)
            )
        scale = np.hypot.reduce(h)
        h /= scale
        count = max(1, len(profiles))
        signs = np.broadcast_to(np.stack([h, -h]), (count, 2, len(h)))
        menu = _Readout(profiles)
        w = np.zeros((count, 2, len(self.mid)))
        q = np.zeros((count, len(h)))
        z = np.zeros_like(signs)
        w_bar, q_bar = w, q
        step = 0.98 / np.sqrt(max(1.0, self.norm2 + 2 * bool(profiles)))
        # A primal feasible pair gives a lower bound. An independent dual
        # direction for each endpoint gives the outer interval. To forecast
        # a batch, both endpoints must share the exact same score.
        best_levels = self._outer(signs, w, q)
        best_width = best_levels.sum(axis=1)
        best_w, best_q = w.copy(), q.copy()
        best_inner = np.full(count, -np.inf)
        best_z = np.zeros_like(z)
        for it in range(1, iters + 1):
            residual = signs - w_bar @ self.a
            residual[:, 0] -= q_bar
            residual[:, 1] += q_bar
            z = self.space.project(z + step * residual)
            v = w + step * (z @ self.a.T - self.mid)
            next_w = np.sign(v) * np.maximum(abs(v) - step * self.rad, 0.0)
            w_bar = 2 * next_w - w
            w = next_w
            if profiles:
                next_q = menu.prox(q + step * (z[:, 0] - z[:, 1]), step * price)
                q_bar = 2 * next_q - q
                q = next_q
            if it % 8 and it != iters:
                continue
            levels = self._outer(signs, w, q)
            widths = levels.sum(axis=1) + price * menu.spans(q)
            if profiles:
                improve = widths < best_width
                best_w[improve], best_q[improve] = w[improve], q[improve]
                best_levels[improve] = levels[improve]
                best_width[improve] = widths[improve]
            else:
                improve = levels < best_levels
                best_w[improve] = w[improve]
                best_levels[improve] = levels[improve]
                best_width = best_levels.sum(axis=1)
            inner, states = self._inner(z, menu, price, h)
            improve = inner > best_inner
            best_z[improve] = states[improve]
            best_inner[improve] = inner[improve]
            if np.any(best_width < best_inner - 2e-8):
                raise ArithmeticError("Physical witness exceeds the spectral bound")
            if np.all(best_width - best_inner < atol):
                break
        prices = menu.spans(best_q) * price
        out = []
        for i in range(count):
            ok = np.isfinite(best_inner[i]) and best_inner[i] >= 0
            upper, negative = map(float, best_levels[i] * scale)
            out.append(
                Width(
                    best_w[i] * scale,
                    best_q[i] * scale,
                    (-negative, upper),
                    float(prices[i] * scale),
                    best_z[i].copy() if ok else None,
                    float(best_inner[i] * scale) if ok else None,
                    it,
                )
            )
        return out
