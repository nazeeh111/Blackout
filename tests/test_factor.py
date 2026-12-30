import tempfile
import unittest
from pathlib import Path

import numpy as np

from blackout import IsingKernel, Optimizer
from blackout.dynamics import learn, paired_bases, product_inputs
from blackout.propagation import PathLimit
from blackout.sources import simulate_chain


class TestProductKernel(unittest.TestCase):
    def test_predictions_and_gradients_match_all_paths(self):
        rng = np.random.default_rng(143)
        for n, edges in [
            (1, []),
            (3, [(0, 2)]),
            (6, [(i, j) for i in range(6) for j in range(i) if (i + j) % 3]),
            (7, [(0, j) for j in range(1, 7)]),
            (10, None),
        ]:
            k = IsingKernel(n, edges)
            model = k.circuit.compile(k.words)
            x = product_inputs(n, 3)
            y = rng.normal(size=(len(x), len(k.words)))
            u = model.match(x, y)
            v = k.match(x, y)
            for p in [np.zeros(k.nparam), np.full(k.nparam, np.pi / 2), rng.normal(size=k.nparam)]:
                ref = model.predict(p, model.moments(x))
                np.testing.assert_allclose(k.predict(p, x), ref, atol=2.0e-12)
                self.assertAlmostEqual(u(p), v(p), places=12)
                np.testing.assert_allclose(u.value_and_grad(p)[1], v.value_and_grad(p)[1], atol=2.0e-12)
            self.assertLessEqual(k.stats()["factor_slots"], 4 * len(k.edges))
            np.testing.assert_allclose(
                u.change(p, p * 0.5).coefficients, v.change(p, p * 0.5).coefficients, atol=1.0e-12
            )

    def test_star_zero_edges_and_checkpoint(self):
        n = 1024
        star = IsingKernel(n, [(0, i) for i in range(1, n)])
        with self.assertRaises(PathLimit):
            star.circuit.compile("X0", max_paths=200)
        x = np.broadcast_to([1.0, 0.0, 0.0], (1, n, 3))
        p = np.zeros(star.nparam)
        p[n : n + 2] = np.pi / 2
        f = star.match(x, [[1.0, 1.0, 0.0]], words=["X0", "X0 Z1", "X0 Z2"])
        self.assertTrue(np.all(np.isfinite(f.value_and_grad(p)[1])))
        with tempfile.TemporaryDirectory() as d:
            opt = Optimizer(f, p)
            path = opt.save(Path(d) / "opt")
            np.testing.assert_array_equal(Optimizer.load(path, f).x, p)

    def test_partial_paired_scan(self):
        n = 12
        x = product_inputs(n, 3, seed=58)
        target = np.random.default_rng(71).uniform(-0.5, 0.5, 2 * n - 1)
        bases = paired_bases(n)
        logs = [
            simulate_chain(q, target, 2400, seed=740 + i, schedule=bases, source=str(i))
            for i, q in enumerate(x)
        ]
        fit = learn(x, logs, engine="factor", observables="supported")
        self.assertEqual(len(bases), 3)
        self.assertEqual(fit.accounting["total"], 7200)
        self.assertLess(len(fit.terms), len(IsingKernel(n).words))
        self.assertTrue(all(s.coverage(w).matches for s in logs for w in fit.terms))
        held = product_inputs(n, 10, seed=121)
        kernel = IsingKernel(n)
        err = np.sqrt(
            np.mean((kernel.predict(target, held) - kernel.predict(fit.fit.angles, held)) ** 2)
        )
        self.assertLess(err, 0.065)
