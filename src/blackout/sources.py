"""Exact sampling of a product-input RX then ZZ chain with bond dimension two.

The simulator is opt-in. It never replaces missing measurements in an archive.
"""

from __future__ import annotations

import numpy as np

from ._io import real, whole
from .shadows import Shadows


def _input_state(x):
    if not np.all(np.isfinite(x)) or not np.allclose(np.linalg.norm(x, axis=1), 1.0, atol=2e-8, rtol=0):
        raise ValueError("The chain simulator needs pure input states")
    scale = np.sqrt(np.clip((1 + x[:, 2]) / 2, 0.0, 1.0))
    phase = np.angle(x[:, 0] + 1j * x[:, 1])
    return np.stack([scale, np.sqrt(np.clip((1 - x[:, 2]) / 2, 0.0, 1.0)) * np.exp(1j * phase)], axis=1)


def wavefunction(input_state):
    """For test fixtures only. Preserve PennyLane's order with wire 0 first."""
    if len(input_state) > 20:
        raise ValueError("Use a product representation at larger widths")
    v = np.array([1.0])
    for w in _input_state(np.asarray(input_state)):
        v = np.kron(v, w)
    return v


def simulate_chain(probe, theta, shots, *, seed, run=None, source="chain", schedule=None, readout=0.0):
    """Return actual sampled Pauli bits without allocating a statevector."""
    whole(shots, "shots", 1, 10**7)
    whole(seed, "seed")
    readout = real(readout, "readout", 0, 0.5)
    x = np.asarray(probe, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or not len(x):
        raise ValueError("Use one product input")
    n = len(x)
    params = np.asarray(theta, dtype=float)
    if params.shape != (2 * n - 1,) or not np.all(np.isfinite(params)):
        raise ValueError("Unexpected chain parameters")
    init = _input_state(x)
    w = init * np.cos(params[:n, None] / 2) - 1j * init[:, ::-1] * np.sin(params[:n, None] / 2)
    rng = np.random.default_rng(seed)
    if schedule is None:
        bases = rng.integers(0, 3, size=(shots, n), dtype=np.int8)
    else:
        spec = np.asarray(schedule)
        if (
            spec.ndim != 2
            or not len(spec)
            or spec.shape[1] != n
            or spec.dtype.kind not in "iu"
            or np.any((spec < 0) | (spec > 2))
        ):
            raise ValueError("Invalid setting schedule")
        bases = spec[np.arange(shots) % len(spec)].astype(np.int8)
    bits = np.empty((shots, n), dtype=np.int8)
    h = 2**-0.5
    # Bras for outcome zero or one in the X, Y and Z bases.
    bra = np.array([[[h, h], [h, -h]], [[h, -1j * h], [h, 1j * h]], [[1, 0], [0, 1]]], complex)
    front = np.broadcast_to(w[0], (shots, 2))
    for j in range(n):
        if j + 1 < n:
            phase = np.exp(-0.5j * params[n + j])
            transition = np.array([[phase, phase.conjugate()], [phase.conjugate(), phase]]) * w[j + 1]
        else:
            transition = np.ones((2, 1), complex)
        first = (front * bra[bases[:, j], 0]) @ transition
        p0 = np.sum(np.abs(first) ** 2, axis=1)
        if not np.all(np.isfinite(p0)) or p0.max() > 1 + 1e-8:
            raise ArithmeticError("Conditional probability")
        one = rng.random(shots) >= p0
        bits[:, j] = one
        if j + 1 < n:
            first[one] = (front[one] * bra[bases[one, j], 1]) @ transition
            norm = np.linalg.norm(first, axis=1)
            if np.any(norm == 0):
                raise ArithmeticError("Impossible measurement branch")
            front = first / norm[:, None]
    if readout:
        bits ^= (rng.random(bits.shape) < readout).astype(np.int8)
    return Shadows(
        bits,
        bases,
        source=source,
        run=run if run is not None else f"cpu-{seed}",
        provenance="simulation",
    )
