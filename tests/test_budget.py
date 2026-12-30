import math
import unittest
from copy import deepcopy

from blackout import Lab, Shadows
from blackout.audit import check


class TestWidth(unittest.TestCase):
    def test_exact_comparison(self):
        lab = Lab.empty(1, source="chip", batch=2048, budget=3000, calibration_shots=15)
        c = lab.compare({"X0": 1.0})
        q = lab.minimum(c, 0.35)
        self.assertEqual(q.status, "minimum")
        self.assertEqual(q.shots, math.ceil(8 * math.log(2 / 0.0125) / (0.35**2)))
        self.assertEqual(q.total, q.shots + 15)
        check(q.dump())
        changed = deepcopy(q.dump())
        changed["excluded"] += 1
        with self.assertRaises(ValueError):
            check(changed)
        b = lab.reserve(q)
        self.assertEqual(lab.reserve(q), b)
        d = lab.resume(b.reply({"0": b.shots // 2, "1": b.shots - b.shots // 2}, job="lab"))
        self.assertLessEqual(d.upper - d.lower, 0.35)
        self.assertEqual(d.costs["additional"], q.total)
        with self.assertRaises(ValueError):
            lab.reserve(q)
        zero = lab.minimum(d, 0.4)
        self.assertEqual(zero.status, "satisfied")
        self.assertEqual(check(zero.dump())["shots"], 0)

    def test_noise_floor(self):
        lab = Lab.empty(2, source="chip", batch=2048, budget=3000, tv=0.08)
        c = lab.compare({"X0 X1": 0.9})
        q = lab.minimum(c, 0.1)
        self.assertEqual(q.status, "insufficient")
        self.assertIsNone(q.forecast)
        self.assertIsNone(lab.ask())
        check(q.dump())
        with self.assertRaises(ValueError):
            lab.reserve(q)

    def test_nontrivial_indirect(self):
        log = Shadows.from_qiskit([{"00": 1000, "11": 1000}], [[2, 2]], source="device", run="r")
        lab = Lab(log, allowed=[(1, 1), (2, 2)], steps=120, budget=4096, batch=4096)
        c = lab.compare({"X0 X1": 1.0})
        q = lab.minimum(c, 0.35, searches=5)
        self.assertIn(q.status, ("minimum", "feasible"))
        check(q.dump())
        ticket = lab.reserve(q)
        self.assertEqual(ticket.basis, (1, 1))
        self.assertLess(ticket.shots, 2048)
