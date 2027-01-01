"""Plan a single additive readout over a Cartesian menu without expanding it."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ._region import ParallelRegions, Region, Width
from ._register import signature
from .circuits import locals_of


@dataclass(frozen=True)
class Design:
    basis: tuple[int, ...]
    row: Width
    option: list[int]
    alternatives: list
    floor: float | None
    options: int


def _proposal(region, h, profiles, risk, steps, cache):
    """Repeated local problems are solved once. No averaging across blocks."""
    b = region.space
    key = (
        signature(b),
        tuple((p.indices, p.characters.tobytes()) for p in profiles),
        h.tobytes(),
        region.a.tobytes(),
        region.lo.tobytes(),
        region.hi.tobytes(),
    )
    if key not in cache:
        cache[key] = region.solve(h, profiles=profiles, price=risk, steps=steps)
    return cache[key]


def _library(region, h, profiles, local_rows, risk):
    """Certify all products of the local rival pairs at once.

    For coupled old scores, bound both signs of every archive row at the
    worst local choices independently. Contract toward a common feasible
    center until every possible assembled pair passes. A weak or zero
    lower bound is allowed when these scores matter.
    """
    blocks = region.space.slices
    center = region.center
    low = np.zeros((2, len(region.lo)))
    high = np.zeros_like(low)
    pairs = []
    t = 1.0
    for s, choices, rows in zip(blocks, profiles, local_rows, strict=True):
        z = np.stack([r.states if r.states is not None else np.stack([center[s]] * 2) for r in rows])
        delta = z - center[s]
        for p, d in zip(choices, delta, strict=True):
            v = p.characters @ ((d[0] - d[1])[list(p.indices)])
            distance = 0.5 * np.mean(abs(v))
            if distance > risk:
                t = min(t, risk / distance)
        values = delta @ region.a[:, s].T
        low += values.min(axis=0)
        high += values.max(axis=0)
        pairs.append(delta)
    if len(region.lo):
        f = region.a @ center
        t = min(
            t,
            float(np.min((region.hi - f) / np.maximum(high, 1e-300))),
            float(np.min((f - region.lo) / np.maximum(-low, 1e-300))),
        )
    t = max(0.0, t) * (1 - 1e-10)
    alternatives = []
    floors = []
    for s, choices, d in zip(blocks, profiles, pairs, strict=True):
        states = center[s] + t * d
        entries = []
        for p, z in zip(choices, states, strict=True):
            inner = float((z[0] - z[1]) @ h[s])
            entries.append(dict(visible=list(p.indices), states=z.tolist(), inner=inner))
        alternatives.append(entries)
        floors.append(min(e["inner"] for e in entries))
    return alternatives, math.fsum(floors)


def _combine(region, h, risk, profiles, proposals, local_indices, shared):
    """Assemble the independently chosen scores, then pay ONCE."""
    space = region.space
    score = np.zeros_like(h)
    weights = np.stack([shared, -shared])
    basis = [2] * space.wires
    options = []
    span = 0.0
    steps = 0
    for s, block, choices, rows, idx in zip(
        space.slices, space.blocks, profiles, proposals, local_indices, strict=True
    ):
        best = min(range(len(rows)), key=lambda j: rows[j].outer)
        p, row = choices[best], rows[best]
        options.append(best)
        # A default axis for an unused site in this profile must not
        # overwrite another group's choice on a shared wire.
        for i in p.indices:
            for wire, _ in locals_of(block.codes[i]):
                basis[wire] = p.basis[wire]
        score[s] = row.score
        weights[:, idx] = row.weights
        span += float(np.ptp(p.characters @ row.score[list(p.indices)]))
        steps = max(steps, row.steps)
    scale = math.hypot(*h)
    levels = (
        scale
        * region._outer(np.stack([h, -h])[None] / scale, weights[None] / scale, score[None] / scale)[0]
    )
    return (
        tuple(basis),
        options,
        Width(weights, score, (-float(levels[1]), float(levels[0])), risk * span, None, None, steps),
    )


def design(region, h, risk, steps, old_weights):
    """Use exact separability for local rows and feasible witnesses otherwise."""
    space = region.space
    profiles = [b.profiles() for b in space.blocks]
    count = np.count_nonzero(region.a, axis=1)
    local_indices = []
    regions = []
    shared = np.ones(len(region.lo), dtype=bool)
    for s, b in zip(space.slices, space.blocks, strict=True):
        idx = np.flatnonzero((np.count_nonzero(region.a[:, s], axis=1) == count) & (count > 0))
        local_indices.append(idx)
        shared[idx] = False
        regions.append(Region(b, region.a[idx, s], region.lo[idx], region.hi[idx]))
    cache = {}

    def propose(target):
        result = [None] * len(regions)
        for _, ids, _ in space.groups:
            parallel = []
            for i in ids:
                r = regions[i]
                local = target[space.slices[i]]
                if (
                    r.center is not None
                    and local.any()
                    and r.space.size <= 15
                    and len(profiles[i]) <= 8
                    and len(r.lo) <= 128
                ):
                    parallel.append(i)
                else:
                    result[i] = _proposal(r, local, profiles[i], risk, steps, cache)
            for start in range(0, len(parallel), 256):
                rows = parallel[start : start + 256]
                opts = [profiles[i] for i in rows]
                block = ParallelRegions([regions[i] for i in rows], list(map(len, opts)))
                values = [target[space.slices[i]] for i in rows]
                for i, answers in zip(rows, block.solve_all(values, opts, risk, steps), strict=True):
                    result[i] = answers
        return result

    proposals = propose(h)
    alternatives, floor = _library(region, h, profiles, proposals, risk)
    candidates = [_combine(region, h, risk, profiles, proposals, local_indices, np.zeros(len(shared)))]
    if shared.any():
        # Previous aggregate scores tie the marginals together. Optimize
        # both the original question and its residual after subtracting
        # the shared part of the previous two-sided witness.
        correction = 0.5 * (old_weights[0] - old_weights[1]) * shared
        if correction.any():
            residual = h - correction @ region.a
            other = _combine(region, h, risk, profiles, propose(residual), local_indices, correction)
            candidates.append(other)
        unique = dict((basis, option) for basis, option, _ in candidates)
        settings = [space.setting(basis) for basis in unique]
        rows = region.solve(h, profiles=settings, price=risk, steps=steps)
        candidates.extend((k, v, r) for (k, v), r in zip(unique.items(), rows, strict=True))
    basis, option, row = min(candidates, key=lambda item: item[-1].outer)
    return Design(basis, row, option, alternatives, floor, math.prod(map(len, profiles)))
