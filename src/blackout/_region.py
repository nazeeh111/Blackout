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
            tables = p.groups if hasattr(p, "groups") else ((p.indices, p.characters),)
            for indices, matrix in tables:
                sets.setdefault(len(indices), []).append((i, indices, matrix))
        for rows in sets.values():
            ids, indices, matrices = zip(*rows, strict=True)
            self.groups.append((np.array(ids)[:, None], np.array(indices), np.stack(matrices)))

    def prox(self, v, step):
        from ._algebra import _simplex

        out = np.zeros_like(v)
        for ids, idx, m in self.groups:
            x = v[ids, idx]
            if idx.shape[1] == 1:
                # A single sign has span 2|q|, so the prox is just
                # soft thresholding. Avoid two probability-simplex sorts.
                out[ids, idx] = np.sign(x) * np.maximum(0.0, abs(x) - 2 * step)
                continue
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
            # The dual of the sum of local spans constrains every
            # marginal TV separately. There is no joint TV assertion.
            np.maximum.at(out, ids[:, 0], 0.5 * np.mean(abs(v), axis=-1))
        return out

    def spans(self, q):
        out = np.zeros(len(q))
        for ids, idx, m in self.groups:
            v = (m @ q[ids, idx, None])[..., 0]
            np.add.at(out, ids[:, 0], np.ptp(v, axis=-1))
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
        # Nearly pure states can approach the intersection too slowly.
        # Accelerate squared-distance-to-box minimization with projection.
        # Test the projected iterate itself, never the extrapolated point.
        previous = z
        pad = 1e-5 * self.rad
        for k in range(1, 241):
            y = z + (k - 1) / (k + 2) * (z - previous)
            v = self.a @ y
            err = np.clip(v, self.lo + pad, self.hi - pad) - v
            previous, z = z, self.space.project(y + (err @ self.a) / lipschitz) * (1 - 1e-10)
            if np.all(abs(self.a @ z - self.mid) < self.rad - 1e-10):
                return z
        return self._commuting_center(z)

    def _commuting_center(self, z):
        """For small commuting cones, seek a strict interior by a phase-I LP.

        Very small observation errors produce long, thin intersections.
        A barrier on the common slack avoids falsely treating slow alternating
        projections as evidence against those observations. Only the checked
        original inequalities can authorize a state.
        """
        space = self.space
        if getattr(space, "pairs", None) != 0 or space.size > 127 or not hasattr(space, "operators"):
            return None
        # The sector constraints are 1 + character dot z >= 0.
        matrix = np.vstack((self.a, -self.a, -space.operators.real.T))
        right = np.r_[self.hi, -self.lo, np.ones(space.sectors)]
        a = np.column_stack((matrix, np.ones(len(matrix))))
        y = np.r_[z, float((right - matrix @ z).min()) - 0.01]
        for stage in range(15):
            weight = 0.01 * (0.15**stage)
            for _ in range(12):
                slack = right - a @ y
                if np.min(right - matrix @ y[:-1]) > 2e-10:
                    return y[:-1]
                if np.min(slack) <= 0:
                    return None
                derivative = a / slack[:, None]
                grad = derivative.sum(axis=0)
                grad[-1] -= 1 / weight
                try:
                    step = np.linalg.solve(derivative.T @ derivative, -grad)
                except np.linalg.LinAlgError:
                    return None
                slope = float(step @ grad)
                if not np.isfinite(slope) or slope >= -1e-9:
                    break
                ratio = derivative @ step
                size = min(1.0, 0.98 / max(1e-16, float(ratio.max())))
                for _ in range(30):
                    change = -size * step[-1] / weight - np.log1p(-size * ratio).sum()
                    if change <= 0.1 * size * slope:
                        break
                    size *= 0.5
                else:
                    break
                y = y + size * step
        return None

    def _inner(self, z, menu, price, h):
        """Contract candidate states toward a common feasible center."""
        diff = z[:, 0] - z[:, 1]
        mass = np.ones(len(z))
        if self.lo.size:
            v = z @ self.a.swapaxes(-1, -2)
            if self.center is not None:
                center = (
                    self.a @ self.center if self.a.ndim == 2 else self.center @ self.a.swapaxes(-1, -2)
                )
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
        gain = diff @ h if h.ndim == 1 else np.sum(diff * h, axis=1)
        return np.where(mass > 0.0, mass * gain, -np.inf), pair

    def _outer(self, signs, w, q):
        residual = signs - w @ self.a
        residual[:, 0] -= q
        residual[:, 1] += q
        endpoints = self.space.maximum(residual)
        if self.a.ndim == 2:
            endpoints += w @ self.mid + abs(w) @ self.rad
        else:
            endpoints += np.sum(w * self.mid + abs(w) * self.rad, axis=-1)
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
        return self._saddle(h, scale, profiles, price, iters, atol)

    def _saddle(self, h, scales, profiles, price, iters, atol):
        count = max(1, len(profiles))
        scales = np.broadcast_to(scales, (count,))
        signs = np.broadcast_to(np.stack([h, -h], axis=-2), (count, 2, self.space.size))
        menu = _Readout(profiles)
        w = np.zeros((count, 2, self.mid.shape[-1]))
        q = np.zeros((count, self.space.size))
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
            v = w + step * (z @ self.a.swapaxes(-1, -2) - self.mid)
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
            scale = scales[i]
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


class ParallelRegions(Region):
    """Independent local optimization problems with the same operator basis.

    Keep every region's center, interval rows and objective separate.
    Padding adds vacuous zero rows. A shared step satisfies the most
    restrictive stability condition among the packed problems.
    """

    def __init__(self, regions, counts):
        self.space = regions[0].space
        self.sizes = [len(r.lo) for r in regions]
        self.counts = counts
        self.norm2 = max(r.norm2 for r in regions)
        self.center = np.repeat(np.stack([r.center for r in regions]), counts, axis=0)[:, None, :]
        n, k = sum(counts), max(self.sizes)
        self.a = np.zeros((n, k, self.space.size))
        self.lo = np.full((n, 1, k), -1.0)
        self.hi = np.ones_like(self.lo)
        offset = 0
        for r, size, reps in zip(regions, self.sizes, counts, strict=True):
            ids = slice(offset, offset + reps)
            self.a[ids, :size] = r.a
            self.lo[ids, 0, :size] = r.lo
            self.hi[ids, 0, :size] = r.hi
            offset += reps
        self.mid = (self.lo + self.hi) / 2
        self.rad = (self.hi - self.lo) / 2

    def solve_all(self, targets, profiles, risk, steps):
        from dataclasses import replace

        h = np.repeat(np.stack(targets), self.counts, axis=0)
        scales = np.hypot.reduce(h, axis=1)
        menu = [p for choices in profiles for p in choices]
        results = self._saddle(h / scales[:, None], scales, menu, risk, steps, 5e-6)
        pos = 0
        for width, num in zip(self.sizes, self.counts, strict=True):
            yield [replace(x, weights=x.weights[:, :width]) for x in results[pos : pos + num]]
            pos += num
