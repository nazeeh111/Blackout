import itertools
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from blackout import Lab, Run, Shadows, verify_deployment
from blackout.receiver import _choices
from blackout.verify import check


def log(k, n=10):
    rng = np.random.default_rng(49)
    y = rng.integers(0, 2, (2 * k, 1))
    bits = np.c_[y, y ^ (rng.random((2 * k, n - 1)) < 0.18)]
    bases = np.full((2 * k, n), 2)
    bases[:k, 1:] = 0
    return Shadows(bits, bases, source="root", run=str(k), provenance="simulation")


class TestReceiver(unittest.TestCase):
    def test_exact_angles_and_approximation(self):
        rng = np.random.default_rng(771)
        grid = np.linspace(-np.pi, np.pi, 2001)
        for _ in range(16):
            box = np.sort(rng.uniform(-1, 1, (2, 2)), axis=1)
            bias = sorted(rng.uniform(-1, 1, 2))
            angle, best, options = _choices(box, bias, None, 0.12)
            brute = (
                np.stack(
                    [
                        np.sin(grid) * x + np.cos(grid) * z - max(abs(x), abs(z), *map(abs, bias))
                        for x, z in itertools.product(*box)
                    ]
                )
                .min(0)
                .max()
            )
            self.assertGreaterEqual(best + 1e-12, brute)
            self.assertLess(best - brute, 0.003)
            x, z, c = np.array([rng.uniform(a, b, 400) for a, b in [*box, bias]])
            actual = np.sin(angle) * x + np.cos(angle) * z - np.maximum.reduce([abs(x), abs(z), abs(c)])
            for e in options:
                target = actual - e.slope * (x, z, 0.0)[e.axis]
                self.assertGreaterEqual(target.min(), e.lower - 1e-12)
                self.assertLessEqual(target.max(), e.upper + 1e-12)

    def test_all_controllers_and_no_reference_leak(self):
        lab = Lab(log(1400), max_rank=2)
        fit = lab.receiver()
        self.assertEqual(fit.competitors, 6**9)
        self.assertTrue(fit.accepted)
        self.assertEqual(fit.circuit().wires, 9)
        self.assertGreater(fit.training_floor, 0)
        self.assertAlmostEqual(fit.training_floor, fit.best_floor)
        doc = fit.dump()
        self.assertEqual(check(doc)["decision"], "better")
        for change in ("angles", "receiver", "task", "mix", "floor"):
            bad = deepcopy(doc)
            if change == "angles":
                bad["angles"][1] += 1
                bad["circuit"]["ops"][1][2] -= 1
            if change == "receiver":
                bad["sensors"][1] = 0
            if change == "task":
                bad["weights"][0] = 0.9
            if change == "mix":
                bad["through"] = 1
            if change == "floor":
                bad["best_floor"] = 1.0
            with self.assertRaises(ValueError):
                check(bad)
        with tempfile.TemporaryDirectory() as root:
            path = fit.export(Path(root) / "readout")
            self.assertEqual(verify_deployment(path)["alternatives"], 6**9)

    def test_freeze_and_refit(self):
        data = log(100)
        lab = Lab(data, budget=1200, batch=1024, max_rank=2)
        run = Run.receiver(lab)
        fit = run.inspect()
        self.assertFalse(fit.accepted)
        check(fit.dump())
        stage = run.ask()
        self.assertIsNotNone(stage)
        check(lab.forecast.dump())
        outcomes = {"0" * 10: 420, "1" * 10: 420, "1" * 9 + "0": 92, "0" * 9 + "1": 92}
        renewed = run.resume(stage.reply(outcomes, job="test"))
        frozen = fit.refresh(lab)
        self.assertEqual(frozen.comparison.dump(), run.prior_comparison.dump())
        check(frozen.dump())
        check(renewed.dump())
        with self.assertRaises(ValueError):
            fit.refresh(Lab(log(150), max_rank=2))
