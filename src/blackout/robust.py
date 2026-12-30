"""Learn a local response directly in the supported part of a planar archive.

The projection is a small convex problem in at most four dimensions. The policy
and adverse point give lower and upper objective witnesses independently of the
numerical stopping test. See docs/transfer.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .evidence import RIDGES, Archive, Contrast
from .geometry import H0, H1, matrix4, spectral
from .policy import Policy


def _residual(x, s):
    """x minus its Euclidean projection on a centered, axis-aligned ellipsoid."""
    if float(np.linalg.norm(x / s)) <= 1.0:
        return x * 0.0
    sq = s * s
    hi = np.linalg.norm(x * s)
    lo = 0.0
    for _ in range(65):
        t = (hi + lo) * 0.5
        num = x * s / (t + sq)
        if num @ num > 1:
            lo = t
        else:
            hi = t
    return x * (hi / (hi + sq))


def _nearest(v, radii, uncertainty):
    """Alternate exact ellipsoid and box-coordinate minimizations."""
    perturb = np.zeros(len(uncertainty))
    projected = v.copy()
    # Group proportional columns outside this routine for extensive logs.
    for _ in range(80):
        y = _residual(projected, radii)
        if not len(perturb) or np.linalg.norm(y) < 1e-13:
            break
        norm = np.linalg.norm(y)
        d = y / norm
        support = d @ v - np.linalg.norm(d * radii) - np.abs(uncertainty @ d).sum()
        if norm - support <= 1e-9:
            break
        for j, direction in enumerate(uncertainty):
            sq = direction @ direction
            if sq <= 1e-24:
                continue
            move = min(1.0, max(-1.0, perturb[j] + y @ direction / sq)) - perturb[j]
            y -= move * direction
            projected -= move * direction
            perturb[j] += move
    y = _residual(projected, radii)
    return y, perturb, (projected - y) / radii


def _policy(d, weights):
    # For any unit-Frobenius 2x2 coefficient there is a pair of local
    # two-angle tables. Absorb row and column signs in the right frame.
    m = np.sign(np.array(weights, dtype=float))
    u = np.linalg.svd(d.reshape(2, 2), full_matrices=False)[0]
    right = m.T @ u.T @ d.reshape(2, 2)
    if not np.allclose(np.linalg.norm(right, axis=1), 1.0, atol=1e-9, rtol=0):
        raise ArithmeticError("Unrealizable CHSH coefficient")

    def angles(w):
        return [math.atan2(y, x) for x, y in w]

    return Policy.rotations(angles(u.T), angles(right))


@dataclass(frozen=True)
class RobustFit:
    policy: Policy
    ridge: float
    certified_gain: float
    relaxed_ceiling: float
    gap: float
    adverse_point: tuple[float, ...]
    bias_coordinates: tuple[float, ...]
    noise_coordinates: tuple[float, ...]


def supported_chsh(archive, task):
    """Fit CHSH with incomplete tomography, without extrapolating any score.

    The ceiling is for the best of the six *individual ellipsoid* lower
    objectives, also allowing the exact classical fallback. A small gap
    certifies robust optimization of that surrogate, not global system ID.
    """
    if archive.menu or not task.chsh or not archive.rank:
        raise ValueError("Need at least one measured planar direction and a balanced CHSH objective")
    g, b, inv, _, bias, loss, eig = archive._stats
    values, u = np.linalg.eigh(g)
    keep = values > max(1.0e-12, 1.0e-12 * values[-1])
    a = values[keep]
    u = u[:, keep]
    mean = (b @ u) / a
    uncertainty = (np.concatenate([bias, loss]) @ u) / a
    arms = []
    upper = 0.0
    for lam in RIDGES:
        beta = math.sqrt(
            sum(math.log1p(v / lam) for v in eig) + 2 * math.log(len(RIDGES) / archive.alpha)
        )
        radii = beta * np.sqrt(a + lam) / a
        point, delta, z = _nearest(mean, radii, uncertainty)
        norm = float(np.linalg.norm(point))
        upper = max(upper, (norm - 1) / 4)
        ray = point if norm > 1e-11 else mean
        if np.linalg.norm(ray) < 1e-11:
            ray = np.eye(len(mean))[0]
        direction = u @ ray / np.linalg.norm(ray)
        policy = _policy(direction, task.weights)
        bound = task.compare(archive, policy)
        if not bound.supported:
            raise ArithmeticError("Numerically unresolved support")
        arms.append((bound.lower, lam, policy, u @ point, delta, z))
    lower, lam, policy, adverse, delta, z = max(arms, key=lambda item: item[0])
    gain = max(0.0, lower)
    if gain > upper + 5e-8:
        raise ArithmeticError("Inconsistent robust certificate")
    return RobustFit(
        policy,
        lam,
        gain,
        upper,
        max(0.0, upper - gain),
        tuple(map(float, adverse)),
        tuple(map(float, delta)),
        tuple(map(float, z)),
    )


def _complete(t):
    a, b = np.linalg.norm(H0 @ t), np.linalg.norm(H1 @ t)
    if a + b > 2 + 1e-9:
        raise ValueError("Infeasible planar correlations")
    return dict(tensor=t.reshape(2, 2).tolist(), yy=float(0.5 * (b - a)))


def blind_spot(archive, change):
    """Find two physical, zero-marginal completions of a rank-deficient log.

    The two models have identical population probabilities at every logged
    product setting and may order two policies in opposite ways. A missing
    witness is inconclusive. There is no claim that either state is true.
    """
    if archive.menu or any(b.setting.mode != "product" for b in archive.blocks):
        raise ValueError("The two-state construction requires a planar product log")
    g, b, inv, *_ = archive._stats
    c = matrix4(change.coef)
    d = c - inv @ g @ c
    center = inv @ b
    if np.linalg.norm(d) < 1e-10 or spectral(center) > 1 - 1e-10:
        return None
    d /= np.linalg.norm(d)
    out = []
    states = []
    for sign in (-1, 1):
        lo, hi = 0.0, 4.0
        for _ in range(62):
            t = (lo + hi) / 2
            if spectral(center + sign * t * d) <= 1 - 1.0e-12:
                lo = t
            else:
                hi = t
        vector = center + sign * lo * d
        states.append(vector)
        out.append({**_complete(vector), "difference": float(change.offset + vector @ c)})
    distance = max(
        [
            0.0,
            *(
                abs(float((block.setting.rows() @ (states[0] - states[1]))[0]))
                for block in archive.blocks
            ),
        ]
    )
    if distance > 1.0e-8:
        return None
    return dict(
        models=out,
        maximum_observed_disagreement=distance,
        opposite=out[0]["difference"] + change.approximation
        < 0
        < out[1]["difference"] - change.approximation,
    )


def conflicts(archive: Archive, *, alpha=0.01):
    """Veto inconsistent blocks. This is a diagnostic, never a proof of stability.

    A block's length and setting must be decided before its outcomes. Bound
    each whole-block mean with alpha/(2 k(k+1)) for parity 1 or 2 of block k.
    """
    from ._io import real

    alpha = real(alpha, "alpha", 1.0e-12, 0.5)
    seen = {}
    for k, block in enumerate(archive.blocks, 1):
        n = block.setting.shots
        err = (
            math.sqrt(2 * math.log(4 * k * (k + 1) / alpha) / n) + block.lost / n + block.bias_bound
        ) / block.sensitivity
        rows = archive.rows(block.setting)
        means = block.signs @ block.counts / (n * block.sensitivity)
        for j, v in enumerate(means):
            key = (
                (block.setting.left, block.setting.right)
                if archive.menu
                else tuple(map(float, rows[j]))
            )
            low, high = seen.get(key, (-1.0, 1.0))
            lower = max(low, float(v) - err)
            upper = min(high, float(v) + err)
            if lower > upper:
                return dict(
                    reason="inconsistent repeated settings", block=k, parity=j, separation=lower - upper
                )
            seen[key] = (lower, upper)
    if archive.rank == 4 and not archive.menu:
        a, _, b = np.linalg.svd(archive.tensor())
        change = Contrast(0.0, tuple(np.outer(a[:, 0], b[0]).ravel()))
        bound = archive.assess(change)
        if bound.lower > 1.00000000001:
            return dict(reason="no planar contraction", separation=bound.lower - 1)
    return None
