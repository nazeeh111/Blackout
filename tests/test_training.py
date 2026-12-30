import tempfile
import unittest
from pathlib import Path

import numpy as np

from blackout import CertificateLoss, Circuit, Lab, Optimizer, Shadows, Task, Update


def polar(wires=1):
    return Shadows.from_qiskit(
        [{"0" * wires: 9500, "1" * wires: 500}],
        [[2] * wires],
        source="probe",
        run="p1",
        provenance="simulation",
    )


class TestRobustTraining(unittest.TestCase):
    def test_gradient_gate_and_dual(self):
        rng = np.random.default_rng(864)
        for circuit, terms in [
            (Circuit(1).rx(0, "a").ry(0, "b").rx(0, "a"), {"Z0": 0.5, "X0": -0.7}),
            (Circuit(2).ry(0, "a").cx(0, 1).zz(0, 1, "b"), {"Z0": 0.6, "X0 Y1": -0.3}),
            (Circuit(2).rx(1, "a").ry(0, "b"), {"Z0 Z1": 0.61, "I": 0.4}),
        ]:
            log = polar(circuit.wires)
            lab = Lab(log)
            loss = CertificateLoss(lab, circuit, terms, [0.4, 0.1], temperature=0.03)
            v = rng.standard_normal(len(loss.pack()))
            value, g = loss.value_and_grad(v)
            eps = 1.0e-6
            grad = np.array(
                [
                    (loss.value_and_grad(v + d)[0] - loss.value_and_grad(v - d)[0]) / (2 * eps)
                    for d in eps * np.eye(len(v))
                ]
            )
            np.testing.assert_allclose(g, grad, atol=3e-7, rtol=1.0e-6)
            self.assertTrue(np.isfinite(value))
            with tempfile.TemporaryDirectory() as directory:
                o = Optimizer(loss, v)
                o.run(3)
                path = o.save(Path(directory) / "opt.json")
                other = Optimizer.load(path, loss)
                self.assertEqual(o.run(3).report(), other.run(3).report())

    def test_joint_learning_and_export(self):
        log = polar()
        lab = Lab(log)
        model = Circuit(1).ry(0, "t")
        fit = lab.fit(model, "Z0", [0.0])
        selection = fit.select(lab)
        self.assertTrue(selection.accepted)
        self.assertGreater(selection.comparison.lower, 1.65)
        self.assertLessEqual(selection.comparison.lower, 1.8)
        self.assertLess(fit.robust_loss, -1.65)
        self.assertLess(np.cos(fit.angles[0]), -0.99)
        self.assertEqual(lab.costs["additional"], 0)
        with tempfile.TemporaryDirectory() as directory:
            root = selection.export(Path(directory) / "out")
            self.assertIn("ry(", (root / "circuit.qasm").read_text())
            replay = Update.load(root / "update.json")
            self.assertEqual(replay.dump(), fit.proposal.dump())
            with self.assertRaises(ValueError):
                replay.select(Lab.empty(1, source="unrelated"))
            held = Lab.empty(1, source=log.source)
            guarded = replay.select(held)
            self.assertFalse(guarded.accepted)
            self.assertEqual(guarded.selected.serialize(), model.bound([0]).serialize())

    def test_architecture_and_task_switch(self):
        a, b = Circuit(2), Circuit(2).h(0).cx(0, 1)
        lab = Lab(polar(2))
        update = Update.between("probe", a, b, {"Z0": 1.0})
        candidate = update.select(lab)
        self.assertTrue(candidate.accepted)
        opposite = Update.between("probe", a, b, {"Z0": -1.0})
        declined = opposite.select(lab)
        self.assertFalse(declined.accepted)
        self.assertLess(declined.comparison.upper, 0.0)
        cancelled = Update.between("probe", a, Circuit(2).rz(0, 0.21), "Z0")
        check = cancelled.select(lab)
        self.assertFalse(check.accepted)
        self.assertEqual(check.comparison.lower, 0.0)
        self.assertEqual(check.comparison.upper, 0.0)

    def test_learn_nonadjacent_controllers(self):
        # The middle register wire is irrelevant. Only two axes were recorded.
        s = Shadows.from_qiskit(
            [{"000": 4910, "001": 90, "100": 90, "101": 4910}] * 2,
            [[0, 2, 0], [2, 1, 2]],
            source="pair",
            run="r",
            provenance="simulation",
        )
        lab = Lab(s)
        for task in [
            Task([[1, 1], [-1, 1]]),
            Task([[1, -1], [-1, -1]]),
            Task([[4, 4, 1], [4, -4, 0], [0, 0, 60]]),
        ]:
            result = lab.policies(task, pair=(2, 0))
            self.assertEqual(result.status, "accept")
            self.assertGreater(result.comparison.lower, 0.0)
            if task.chsh:
                self.assertLess(result.optimization_gap, 0.0002)
                self.assertGreaterEqual(
                    result.robust_ceiling + 1.0e-9, float(result.classical) + result.comparison.lower
                )
            with tempfile.TemporaryDirectory() as directory:
                root = result.export(Path(directory) / "deployment")
                self.assertTrue((root / "left.json").exists())
        self.assertEqual(lab.costs["additional"], 0)

    def test_when_classical_wins(self):
        s = Shadows.from_qiskit(
            [{"00": 1000, "10": 1000, "01": 1000, "11": 1000}] * 4,
            [[a, b] for a in [0, 2] for b in [0, 2]],
            source="pair",
            run="r",
            provenance="simulation",
        )
        action = Lab(s).policies()
        self.assertEqual(action.status, "classical")
        self.assertTrue(action.selected.local)
        self.assertEqual(action.robust_ceiling, 0.75)
