"""Derive small benchmark laws and gains independently from density matrices."""

import itertools
import unittest

import numpy as np

from benchmarks import decision, stratified

EYE = np.eye(2, dtype=complex)
XYZ = np.asarray([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
SETTINGS = tuple(itertools.product(range(3), repeat=3))


def product(m):
    # Histograms use wire 0 as the least significant bit.
    return np.kron(m[2], np.kron(m[1], m[0]))


def op(word):
    factors = [EYE, EYE, EYE]
    for token in word.split():
        factors[int(token[1:])] = XYZ["XYZ".index(token[0])]
    return product(factors)


def matrix(circuit):
    result = np.eye(8)
    for name, *args in circuit["ops"]:
        if name == "rot":
            word, angle = args
            m = np.cos(angle / 2) * np.eye(8) - 1j * np.sin(angle / 2) * op(word)
        else:
            m = op(name.upper() + str(args[0]))
        result = m @ result
    return result


def state(src):
    # Mix over the joint eigenspaces of the two large signed stabilizers.
    a, b, c = [v[0] for v in src.axes[:3]]
    p = src.sign[0] * np.kron(XYZ[a], XYZ[a])
    q = src.sign[1] * np.kron(XYZ[b], XYZ[b])
    z = src.sign[2] * np.kron(XYZ[c], XYZ[c])
    axis = sum(XYZ) if len(src.axes) == 5 else XYZ[src.axes[0][2]]
    rho = np.zeros((8, 8), dtype=complex)
    for u, v in itertools.product((1, -1), repeat=2):
        prob = np.prod([src._error if t < 0 else 1 - src._error for t in (u, v)])
        bell = (np.eye(4) + u * p) @ (np.eye(4) + v * q) / 4
        spin = (EYE + src._signal * np.trace(z @ bell) * axis) / 2
        rho += prob * np.kron(spin, bell)
    return rho


def projectors(axes):
    return [
        product([(EYE + (-1) ** (k >> j & 1) * XYZ[t]) / 2 for j, t in enumerate(axes)])
        for k in range(8)
    ]


class TestWorkloads(unittest.TestCase):
    def test_all_laws_and_all_gate_realizations(self):
        measurements = np.asarray([projectors(basis) for basis in SETTINGS])
        for cls, n in [(decision.Source, 36), (stratified.Source, 48)]:
            for index in range(n):
                src = cls(index)
                with self.subTest(seed=src.seed):
                    rho = state(src)
                    self.assertGreaterEqual(np.linalg.eigvalsh(rho).min(), -1e-12)
                    self.assertAlmostEqual(float(np.trace(rho).real), 1)
                    probs = np.einsum("skij,ji->sk", measurements, rho)
                    np.testing.assert_allclose(
                        [src.probabilities(b) for b in SETTINGS], probs, atol=5e-15, rtol=0
                    )
                    h = sum(x * op(w) for w, x in src.update.observables.items())
                    u = matrix(src.update.candidate)
                    v = matrix(src.update.reference)
                    delta = v.conj().T @ h @ v - u.conj().T @ h @ u
                    declared = sum(x * op(w) for w, x in zip(src.paulis, src.weights, strict=True))
                    np.testing.assert_allclose(declared, delta, atol=5e-15, rtol=0)
                    self.assertAlmostEqual(float(np.trace(rho @ delta).real), src.truth)

    def test_audit_scores_the_operator_in_every_measured_basis(self):
        # Compute each payoff from the diagonal of its matrix in that basis.
        # In particular, *all* three incompatible tiny terms include wire 2.
        for cls, n in [(decision.Source, 36), (stratified.Source, 48)]:
            for i in range(n):
                src = cls(i)
                rng = np.random.default_rng([src.seed, 2])
                gain = 0
                for word, val, b in zip(src.paulis, src.weights, src.axes, strict=True):
                    a = np.einsum("kij,ji->k", projectors(b), op(word)).real
                    counts = rng.multinomial(decision.AUDIT, src.probabilities(b))
                    gain += val * (counts @ a) / decision.AUDIT
                self.assertAlmostEqual(src.audit(), gain, msg=f"seed {src.seed}")
