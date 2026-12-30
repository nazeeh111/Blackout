from __future__ import annotations

import unittest

import numpy as np

from blackout.geometry import Designer, nuclear, spectral, spin


class TestDesign(unittest.TestCase):
    def test_no_prior(self):
        c = np.array([[0.7, 0.3], [-0.6, 0.9]])
        self.assertAlmostEqual(nuclear(c.ravel()), np.linalg.svd(c, compute_uv=False).sum())
        self.assertAlmostEqual(spectral(c.ravel()), np.linalg.svd(c, compute_uv=False)[0])
        for n in (2, 3, 4, 11, 38, 100000):
            ans = Designer(np.zeros((4, 4)), c).solve(n)
            self.assertAlmostEqual(ans.variance, nuclear(c.ravel()) ** 2 / n)
            self.assertEqual(sum(x.shots for x in ans.settings), n)
            self.assertLess(ans.residual_bound, 1e-10)
            self.assertLessEqual(len(ans.settings), 3)
            bell = Designer(np.zeros((4, 4)), c, mode="bell", yy=(0.0, 0.0)).solve(n)
            self.assertAlmostEqual(bell.variance, np.sum(c * c) / n)
            self.assertLess(bell.residual_bound, 1e-10)

    def test_random_designs(self):
        rng = np.random.default_rng(253)
        for d in range(6):
            for _ in range(30):
                x = rng.normal(size=(d, 4))
                g = x.T @ x * 10
                c = rng.normal(size=4)
                for mode in ("product", "bell"):
                    n = int(rng.integers(2, 300))
                    v = float(rng.uniform(0.25, 1))
                    opt = Designer(g, c, mode=mode, sensitivity=v, yy=(0.0, 0.0))
                    ans = opt.solve(n)
                    self.assertAlmostEqual(ans.variance, ans.dual_lower, places=9)
                    self.assertLess(ans.residual_bound, 1e-10)
                    after = g.copy()
                    for a in ans.settings:
                        z = a.rows()
                        after += a.shots * v**2 * z.T @ z
                    direct = c @ np.linalg.pinv(after) @ c
                    self.assertAlmostEqual(ans.variance, direct, places=8)

    def test_sparse_data(self):
        g = np.diag([100.0, 0, 0, 0])
        solver = Designer(g, [0.2, 0, 0, 0])
        self.assertEqual(solver.minimum(0.005).shots, 0)
        missing = Designer(g, [0, 0, 1, 0])
        with self.assertRaisesRegex(ValueError, "Unmeasured"):
            missing.solve(0)
        self.assertIsNone(missing.minimum(1e-8, limit=10))
        self.assertEqual(missing.minimum(1 / 40.01, limit=60).shots, 41)
        self.assertAlmostEqual(missing.solve(1).variance, 1)
        with self.assertRaisesRegex(ValueError, "One fixed"):
            Designer(np.zeros((4, 4)), np.eye(2)).solve(1)
        self.assertLess(np.linalg.norm(spin(0, 0) - [1, 0, 0, 0]), 1e-12)

    def test_unknown_yy_closes_the_joint_gap(self):
        rng = np.random.default_rng(41)
        for _ in range(45):
            a = rng.normal(size=(4, 4))
            g = a.T @ a * 80
            c = rng.normal(size=4)
            n = int(rng.integers(2, 2000))
            local = Designer(g, c).solve(n)
            joint = Designer(g, c, mode="bell").solve(n)
            informed = Designer(g, c, mode="bell", yy=(-0.23, 0.07)).solve(n)
            self.assertAlmostEqual(local.variance, joint.variance, places=10)
            self.assertAlmostEqual(informed.variance, informed.dual_lower, places=10)
            self.assertLessEqual(informed.variance, joint.variance + 1e-11)

    def test_advantage_and_predecessor(self):
        g = np.zeros((4, 4))
        c = np.eye(2).ravel()
        for lo, expected in [(-1, 4), (0, 2), (0.95, 0.1)]:
            solver = Designer(g, c, mode="bell", yy=(lo, 1))
            plan = solver.solve(101)
            self.assertAlmostEqual(plan.variance, expected / 101)
            self.assertAlmostEqual(plan.dual_lower, expected / 101)
            result = solver.minimum(expected / 100.5)
            self.assertEqual(result.shots, 101)
            doc = solver.certificate(result, target=expected / 100.5)
            self.assertGreater(doc["predecessor"]["dual_lower"], doc["target"])
