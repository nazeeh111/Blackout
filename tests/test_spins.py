import math
import unittest
from copy import deepcopy

import numpy as np

from blackout import CertificateLoss, Circuit, Lab
from blackout.audit import check


class TestSpins(unittest.TestCase):
    def test_long_anticommuting_strings(self):
        n = 17
        terms = {
            " ".join([*[f"Z{k}" for k in range(i)], f"{v}{i}"]): 1.0 for i in range(n) for v in "XY"
        }
        lab = Lab.empty(n, source="chain", budget=1024)
        c = lab.compare(terms)
        self.assertEqual(c.rank, 2 * n)
        self.assertEqual(c.proof["spins"], [0])
        self.assertAlmostEqual(c.upper, math.sqrt(2 * n), places=7)
        check(c.dump())
        forecast = lab.plan(c)
        self.assertEqual(forecast.options, 2 * n)
        check(forecast.dump())

    def test_shared_center_and_certificate(self):
        n = 14
        lab = Lab.empty(n, source="central", budget=512, max_rank=2)
        terms = {f"Z0 {a}{i}": (j + 1) / (n - 1) for i in range(1, n) for j, a in enumerate("XYZ")}
        c = lab.compare(terms)
        self.assertEqual(c.rank, 2 * (n - 1) + 1)
        self.assertAlmostEqual(c.upper, math.sqrt(14), places=7)
        d = c.dump()
        check(d)
        bad = deepcopy(d)
        bad["proof"]["center"][:3] = [0.7, 0.7, 0.7]
        with self.assertRaisesRegex(ValueError, "spin"):
            check(bad)
        pulse = Circuit(n)
        for i in range(1, n):
            pulse.rx(i, "a").rz(i, "b")
        loss = CertificateLoss(lab, pulse, terms, [0.0, 0.25])
        v = loss.pack([0.25, 0.41])
        _, g = loss.value_and_grad(v)
        step = 1.0e-6 * np.array([1.0, -2.0])
        delta = loss.value_and_grad(v + step)[0] - loss.value_and_grad(v - step)[0]
        self.assertAlmostEqual(delta, 2 * g @ step, places=10)
