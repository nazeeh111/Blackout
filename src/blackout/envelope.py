"""Compile a commuting update into one directly measurable lower bound.

Condition on all parity signs a detector setting reveals. Under each
possible observation, minimize the gain over the remaining simultaneous
eigenstates. These minima are a sharp, observable lower bound. The
product basis need not measure all terms of the commuting objective.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ._algebra import PauliSpace
from ._confidence import payment
from ._io import whole, write
from .circuits import locals_of
from .experiment import Batch, score_bounds
from .shadows import Shadows


@dataclass(frozen=True)
class Envelope:
    """One approved measurement recipe and its operator inequality.

    estimated_growth is used only for ranking. An independent certificate
    verifies the bound for every sector without trusting this estimate.
    """

    comparison: object
    batch: Batch
    allowed: tuple | None
    estimated_growth: float
    options: int

    def dump(self):
        return dict(
            format="blackout.envelope/1",
            comparison=self.comparison.dump(),
            batch=self.batch.dump(),
            allowed=None if self.allowed is None else [list(row) for row in self.allowed],
        )

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)


def _fraction(payoffs, forecast):
    """Maximize one-dimensional expected log wealth under a working model."""
    if forecast @ payoffs <= 0:
        # No evidence that this setting helps. Leave room to explore.
        return 0.5, 0.0
    low, high = 0.0, 1.0 - 1e-7
    for _ in range(44):
        x = (low + high) / 2
        if forecast @ (payoffs / (1 + x * payoffs)) >= 0:
            low = x
        else:
            high = x
    stake = max(1e-10, low)
    return stake, max(0.0, float(forecast @ np.log1p(stake * payoffs)))


def _moments(evidence, space, profile, marginal):
    """Prefer one joint empirical law to separately pooled marginals.

    This is only a planning model. Actual confidence constraints still
    consume every assigned row including erasures.
    """
    codes = [space.codes[j] for j in profile.indices]
    sites = sorted({i for w in codes for i, _ in locals_of(w)})
    sums = np.zeros(len(codes))
    count = 0
    log = evidence.log
    if isinstance(log, Shadows):
        selected = np.ones(log.n, dtype=bool)
        for site in sites:
            selected &= (log.bases[:, site] == profile.basis[site]) & (log.bits[:, site] >= 0)
        if selected.any():
            idx = np.flatnonzero(selected)
            count += len(idx)
            for j, w in enumerate(codes):
                sign = np.ones(len(idx), dtype=np.int8)
                for i, _ in locals_of(w):
                    sign *= 1 - 2 * log.bits[idx, i]
                sums[j] += sign.sum()
    for record in evidence.returns:
        for group in getattr(record, "exposures", (record,)):
            if group.bits is None or any(
                (group.basis if hasattr(group, "basis") else record.batch.basis)[i] != profile.basis[i]
                for i in sites
            ):
                continue
            values = [group.parity(w) for w in codes]
            count += values[0].matches - values[0].lost
            sums += [x.signed for x in values]
    return sums / count if count else marginal[list(profile.indices)]


def _candidate(space, profile, h, objective, point, values, tv):
    idx = list(profile.indices)
    # Group logical sectors by visible signs, including the Pauli phases.
    visible = space.operators[idx].real.T
    signs, rows = np.unique(visible, axis=0, return_inverse=True)
    floor = np.full(len(signs), math.inf)
    np.minimum.at(floor, rows.reshape(-1), values)
    q = np.zeros_like(h)
    q[idx] = signs.T @ floor / len(signs)
    scale = float(abs(h).sum())
    q[abs(q) < scale * 1e-15] = 0
    terms = tuple((space.words[j], float(q[j])) for j in idx if q[j])
    if not terms:
        return
    a, b = score_bounds(terms, space.wires)
    delta = h - q
    guard = 2e-12 * (
        scale + abs(q).sum() + abs(objective.offset) + abs(objective.margin) + objective.approximation
    )
    shift = objective.offset - objective.margin
    low = float(shift - objective.approximation - space.maximum(-delta) - guard)
    high = float(shift + objective.approximation + space.maximum(delta) + guard)
    threshold = -(low + a) / (b - a) + tv
    if not 0.0 < threshold < 1.0:
        return
    # Empirical Fourier inversion can be negative or incomplete. Projection
    # here only affects planning. No forecast is used as observed evidence.
    pred = np.maximum(0.0, 1 + signs @ point)
    pred /= pred.sum()
    z = np.clip((signs @ q[idx] - a) / (b - a), 0.0, 1.0)
    stake, growth = _fraction(z / threshold - 1, pred)
    return growth, -threshold, terms, (a, b), (low, high), stake


def envelope(lab, result, *, shots=None):
    """Find a setting on which a one-sided test can prove an improvement."""
    if not lab.anytime:
        raise ValueError("Use anytime=True for an interruptible one-sided test")
    if result.ledger != lab.ledger:
        raise ValueError("Refresh the comparison before choosing an envelope")
    c, region, h = lab._view(result.question)
    if c.status != "unresolved" or not h.any():
        return None
    space = region.space
    if not isinstance(space, PauliSpace) or space.pairs:
        raise ValueError("Use one closed commuting algebra, or use lab.plan for general comparisons")
    cap = min(lab.batch, lab.costs["remaining"] - lab.calibration_shots)
    if shots is not None:
        cap = whole(shots, "test cap", 1, cap)
    if cap <= 0:
        return None
    evidence = lab.evidence
    point = []
    for code in space.codes:
        row = evidence.word(code)
        point.append(row["signed"] / max(1, row["matches"]))
    point = np.array(point)
    values = h @ space.operators.real
    choices = []
    for profile in space.profiles(lab.allowed):
        joint = _moments(evidence, space, profile, point)
        item = _candidate(space, profile, h, c.question, joint, values, lab.tv)
        if item is not None:
            choices.append((item, profile.basis))
    if not choices:
        return None
    (growth, _, terms, bounds, stopping, stake), basis = max(choices, key=lambda row: row[0][:2])
    index = c.costs["acquisitions"] + 1
    ticket = Batch(
        c.source,
        c.ledger,
        index,
        basis,
        cap,
        lab.calibration_shots,
        lab.tv,
        payment(lab._fresh_alpha, index),
        terms,
        *bounds,
        c.question.digest,
        ((0.0,) * len(region.lo),) * 2,
        stopping,
        stake,
    )
    return Envelope(c, ticket, lab.allowed, growth, len(choices))


def start(lab, offer):
    if lab.pending is not None:
        if lab.pending.token == offer.batch.token:
            return lab.pending
        raise ValueError("Finish the pending measurement first")
    if offer.comparison.ledger != lab.ledger:
        raise ValueError("Reprice on the current study")
    lab.verify(offer)
    lab._validate(offer.batch)
    lab._question = offer.comparison.question
    lab._pending = offer.batch
    lab._forecast = None
    return lab.pending
