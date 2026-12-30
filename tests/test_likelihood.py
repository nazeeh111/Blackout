import itertools
import unittest

import numpy as np

from blackout import Shadows
from blackout.dynamics import product_inputs
from blackout.likelihood import TreeLikelihood
from blackout.sources import wavefunction


def exact(inputs, theta, edges, basis):
    n = len(inputs)
    ket = wavefunction(inputs).reshape([2] * n)
    for j, x in enumerate(theta[:n]):
        ket = ket * np.cos(x / 2) - 1j * np.flip(ket, axis=j) * np.sin(x / 2)
    z = 1 - 2 * np.indices([2] * n)
    for x, (a, b) in zip(theta[n:], edges, strict=True):
        ket *= np.exp(-0.5j * x * z[a] * z[b])
    rotation = 1.0
    for k in basis:
        rot = [
            np.array([[1, 1], [1, -1]]) / np.sqrt(2),
            np.array([[1, -1j], [1, 1j]]) / np.sqrt(2),
            np.eye(2),
        ][k]
        rotation = np.kron(rotation, rot)
    return np.abs(rotation @ ket.ravel()) ** 2


class TestLikelihood(unittest.TestCase):
    def test_dense_normalization_and_gradients(self):
        rng = np.random.default_rng(1424)
        for n, edges in [
            (1, []),
            (3, [(0, 1), (0, 2)]),
            (4, [(0, 3), (1, 3), (1, 2)]),
            (5, [(0, 1), (1, 4), (2, 3)]),
        ]:
            x = product_inputs(n, 1)
            bits = np.array(list(itertools.product([0, 1], repeat=n)))
            basis = rng.integers(0, 3, size=n)
            log = Shadows(bits, np.broadcast_to(basis, bits.shape), source="s", run="e")
            theta = rng.uniform(-0.9, 1.0, size=n + len(edges))
            obj = TreeLikelihood(x, [log], edges=edges, chunk=6, contamination=0)
            predicted = np.exp(obj.log_probabilities(theta))
            self.assertAlmostEqual(sum(predicted), 1.0, places=12)
            np.testing.assert_allclose(predicted, exact(x[0], theta, edges, basis), atol=2.0e-14)
            value, g = obj.value_and_grad(theta)
            self.assertAlmostEqual(value, -np.log(predicted).mean(), places=11)
            numeric = [(obj(theta + d) - obj(theta - d)) / 2.0e-6 for d in 1.0e-6 * np.eye(len(g))]
            np.testing.assert_allclose(numeric, g, atol=1.0e-7)

    def test_readout_and_marginalization(self):
        x = product_inputs(2, 1)
        theta = [0.2, 0.7, 0.4]
        log = Shadows([[1, -1], [0, 1], [-1, -1]], [[0, 1]] * 3, source="s", run="b")
        with self.assertRaisesRegex(ValueError, "erasure"):
            TreeLikelihood(x, [log])
        loss = TreeLikelihood(
            x, [log], readout=[0.1, 0.25], contamination=0.02, independent_erasure=True
        )
        prob = exact(x[0], theta, [(0, 1)], [0, 1]).reshape(2, 2)
        noisy = (
            0.98 * (np.array([[0.9, 0.1], [0.1, 0.9]]) @ prob @ np.array([[0.75, 0.25], [0.25, 0.75]]))
            + 0.02 / 4
        )
        np.testing.assert_allclose(
            np.exp(loss.log_probabilities(theta)), [noisy[1].sum(), noisy[0, 1], 1.0], atol=1.0e-12
        )
        self.assertTrue(np.isfinite(loss.value_and_grad(theta)[1]).all())
        with self.assertRaisesRegex(ValueError, "forest"):
            TreeLikelihood(
                product_inputs(3, 1),
                [Shadows([[0] * 3], [[1] * 3], source="s", run="u")],
                edges=[(0, 1), (1, 2), (2, 0)],
            )

    def test_zero_probability_and_long_chain(self):
        n = 1024
        x = np.broadcast_to([0.0, 0.0, 1.0], (1, n, 3))
        logs = [Shadows(np.ones((2, n), dtype=int), np.zeros((2, n), dtype=int), source="s", run="t")]
        objective = TreeLikelihood(x, logs)
        value, gradient = objective.value_and_grad(np.zeros(2 * n - 1))
        self.assertAlmostEqual(value, n * np.log(2), places=8)
        self.assertTrue(np.isfinite(gradient).all())
        bad = [Shadows([[1]], [[2]], source="s", run="d")]
        obj = TreeLikelihood(x[:, :1], bad, contamination=0.01)
        self.assertAlmostEqual(obj([0.0]), -np.log(0.005))
