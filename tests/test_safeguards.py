"""Cross-source exclusions and fresh-campaign performance measurements."""

import unittest

import numpy as np

from blackout import CHSH, Archive, Block, Circuit, Lab, Policy, Setting, Simulator, Task, Trainer
from blackout.datasets import bell
from blackout.verify import check


class TestSafety(unittest.TestCase):
    def test_closed_form_weighted(self):
        rng = np.random.default_rng(73)
        for i in range(42):
            mat = rng.normal(size=(2, 2))
            mat /= 1.05 * np.linalg.norm(mat, ord=2)
            task = Task([[i + 2, i + 2], [13, -13]])
            plan = task._fit_planar(mat)
            d = task.compile(plan, Archive("source", "simulation"))
            v = d.offset + np.dot(d.coef, mat.ravel())
            s, t = np.linalg.svd(mat, compute_uv=False)
            a, b = sorted((i + 2, 13), reverse=True)
            self.assertAlmostEqual(v, 0.5 + np.hypot(a * s, b * t) / (2 * (a + b)), places=11)

    def test_archive_implies_missing_axis(self):
        lab = Lab(bell("fez-140-141-8dd900"), alpha=0.05 / 256)
        policy = lab.policies()
        self.assertFalse(policy.comparison.direct)
        self.assertEqual(policy.status, "accept")
        self.assertLess(policy.optimization_gap, 1.0e-5)
        report = check(policy.comparison.dump())
        self.assertEqual(report["decision"], "better")

    def test_read_only(self):
        backend = Simulator(0.9 * np.eye(2), yy=-0.9)
        t = Trainer(Archive("s", "simulation"), CHSH)
        self.assertEqual(t.run(backend).status, "unsupported")
        self.assertEqual(backend.calls, 0)
        with self.assertRaises(ValueError):
            t.archive.add(Block("other", "q", Setting(100, 0.0, 0.0), (100, 0)))

    def test_planar_threshold_negative(self):
        # Mixed source cannot beat the classical optimum.
        t = Trainer(Archive("benign", "simulation"), CHSH, budget=12000, batch=4096)
        result = t.run(Simulator(np.eye(2) * 0.1, yy=-0.1, seed=313))
        self.assertEqual(result.status, "classical")
        self.assertTrue(result.selected.local)
        self.assertEqual(check(t.dump())["decision"], "classical")

    def test_fixed_circuit_lacks_support(self):
        lab = Lab.empty(2, source="s")
        proposal = lab.fit(Circuit(2).ry(0, "p"), "Z0", [0.45], steps=1)
        self.assertFalse(proposal.select(lab).accepted)
        candidate = Policy.rotations([0.8, 1.1], [0.3, 0.7])
        self.assertEqual(lab.policies(candidate=candidate).status, "hold")
