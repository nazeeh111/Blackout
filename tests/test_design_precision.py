import unittest

import numpy as np

from blackout import Designer
from blackout.verify import check


class TestBoundaries(unittest.TestCase):
    def test_small_missing_axis(self):
        empty = np.zeros((4, 4))
        for size in [1.0, 1e-10, 1e-30]:
            solver = Designer(empty, [size, 0, 0, size * 1e-13])
            with self.assertRaisesRegex(ValueError, "One fixed"):
                solver.solve(1)
            result = solver.minimum(size**2, limit=4)
            self.assertEqual(result.shots, 2)
            self.assertTrue(check(solver.certificate(result, target=size**2))["minimum_for_target"])
            allowed = Designer(empty, [size, 0, 0, 0])
            forged = allowed.certificate(allowed.solve(1), target=1.01 * size**2)
            forged["contrast"][3] = size * 1e-13
            with self.assertRaisesRegex(ValueError, "rank-two"):
                check(forged)
            forged = Designer(empty, [0] * 4).certificate(
                Designer(empty, [0] * 4).solve(0), target=size**2
            )
            forged["contrast"][0] = size
            with self.assertRaisesRegex(ValueError, "coverage"):
                check(forged)

    def test_weak_old_direction(self):
        g = np.diag([1e9, 1e-5, 0.0, 0.0])
        solver = Designer(g, [0.0, 0.001, 0.0, 0.0])
        result = solver.minimum(0.2, limit=3)
        self.assertEqual(result.shots, 0)
        self.assertAlmostEqual(result.variance, 0.1)
        self.assertTrue(check(solver.certificate(result, target=0.2))["minimum_for_target"])

    def test_yy_near_endpoint(self):
        solver = Designer(np.zeros((4, 4)), np.eye(2), mode="bell", yy=(1 - 2**-52, 1.0))
        result = solver.minimum(1.3e-16, limit=4)
        self.assertEqual(result.shots, 4)
        self.assertAlmostEqual(result.variance / 2**-53, 1, places=13)
        self.assertTrue(check(solver.certificate(result, target=1.3e-16))["minimum_for_target"])

    def test_large_null_component(self):
        solver = Designer(np.full((4, 4), 250000), [1, 0, 0, 0], sensitivity=0.01)
        result = solver.solve(3)
        checked = check(solver.certificate(result))
        self.assertLess(checked["implementation_residual"], 1e-9)
        self.assertLess(abs(checked["implementation_residual"] - result.residual_bound), 1e-12)
