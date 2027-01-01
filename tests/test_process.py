"""Physical reconstruction, cross-prediction and implementation integrity."""

import copy
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from blackout import ChannelDecision, Parities, ParityLog, ProcessLog, Shadows, verify_deployment
from blackout.audit import check
from blackout.datasets import tomography
from blackout.process import _euler, _moments, _project, _rotation

PLUS = ("X0", "Y0", "Z0")
MINUS = ("X1", "Y1", "Z1")
X, Y, Z = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def probe_counts(m, labels, n=5000):
    result = {}
    for name in labels:
        vec = m[:, "XYZ".index(name[0])] * (1 - 2 * int(name[1]))
        result[name] = {}
        for axis, value in zip("XYZ", vec, strict=True):
            plus = round(n * (1 + float(value)) / 2)
            result[name][axis] = {"0": plus, "1": n - plus}
    return result


def axis_gate(p, t):
    return np.eye(2) * math.cos(t / 2) - 1j * p * math.sin(t / 2)


def matrix(a, b, c):
    u = axis_gate(Z, c) @ axis_gate(Y, b) @ axis_gate(Z, a)
    return np.array([[np.trace(p @ u @ q @ u.conj().T).real / 2 for q in (X, Y, Z)] for p in (X, Y, Z)])


def example(**options):
    m = 0.73 * matrix(0.91, 0.51, 1.3) + 0.27 * matrix(0.03, -0.87, 0.45)
    return ProcessLog.from_counts(probe_counts(m, PLUS + MINUS), source="one", **options)


class TestProcess(unittest.TestCase):
    def test_rotation_map_singularities_and_orientation(self):
        rng = np.random.default_rng(710)
        for row in [*np.eye(4), *rng.normal(size=(96, 4))]:
            q = row / np.linalg.norm(row)
            a = matrix(*_euler(q))
            np.testing.assert_allclose(a, _rotation(q), atol=1e-14)
            np.testing.assert_allclose(_moments(a), np.outer(q, q), atol=1e-14)
            np.testing.assert_allclose(matrix(*_euler(-q)), a, atol=1e-14)

    def test_projection_against_random_mixtures_including_nonphysical_input(self):
        rng = np.random.default_rng(221)
        for rank in range(1, 5):
            for a in [np.zeros((3, 3)), -np.eye(3), *rng.uniform(-1, 1, (4, 3, 3))]:
                best, parts = _project(a, "unital", rank)
                self.assertLessEqual(len(parts), rank)
                self.assertAlmostEqual(sum(v for v, _ in parts), 1.0)
                for _ in range(32):
                    q = rng.normal(size=(rank, 4))
                    r = sum(
                        weight * _rotation(v / np.linalg.norm(v))
                        for weight, v in zip(rng.dirichlet(np.ones(rank)), q, strict=True)
                    )
                    self.assertLessEqual(np.linalg.norm(a - best), np.linalg.norm(a - r) + 1e-12)

    def test_independent_numerical_proof_and_physical_predictions(self):
        log = example(calibration_shots=212)
        for family, rank in [("isotropic", 4), ("axial", 4), ("pauli", 4)] + [
            ("unital", i) for i in range(1, 5)
        ]:
            for robust in [False, True]:
                model = log.fit(labels=PLUS, rank=rank, family=family, robust=robust)
                decision = model.evaluate(MINUS)
                report = log.verify(decision)
                self.assertTrue(report["disjoint"])
                self.assertEqual(report["cost"], 90212)
                self.assertAlmostEqual(model.gap, report["fitting_gap"], places=10)
                if not robust:
                    self.assertLess(model.gap, 1e-8)
                m = sum(p * matrix(*a) for p, a in zip(model.weights, model.angles, strict=True))
                np.testing.assert_allclose(model.predict(np.eye(3)), m.T, atol=1e-12)
                self.assertEqual(model.sample(np.random.default_rng(1)).wires, 1)
                self.assertLessEqual(np.linalg.norm(model.matrix, ord=2), 1 + 1e-14)
        with self.assertRaises(ValueError):
            model.predict([1, 1, 1])
        with self.assertRaises(ValueError):
            model.evaluate(reference=np.ones(3))
        with self.assertRaises(ValueError):
            log.fit(rank=2, family="pauli")

    def test_paired_update_does_not_peek_or_change_price(self):
        log = example(predictive=True)
        m = log.response(PLUS)
        raw = probe_counts(m, PLUS)
        train = ProcessLog.from_counts(raw, source="two", predictive=True, calibration_shots=2)
        fit = train.fit(labels=PLUS, rank=2, robust=False)
        next_log = train.with_counts(probe_counts(m, MINUS), source="two", calibration_shots=8)
        rival = train.fit(family="isotropic")
        decision = fit.evaluate(MINUS, log=next_log, reference=rival)
        report = next_log.verify(decision)
        self.assertEqual(report["cost"], 90010)
        self.assertTrue(report["predictive"])
        self.assertEqual(report["decision"], "better")
        self.assertGreater(report["interval"][0], report["box"][0])
        self.assertAlmostEqual(decision.empirical, np.mean((rival.matrix - m) ** 2) - decision.mse)
        alternate = train.with_counts(probe_counts(-m, MINUS), source="two")
        flipped = fit.evaluate(MINUS, log=alternate, reference=rival)
        self.assertEqual(decision.fit.manifest(), flipped.fit.manifest())
        self.assertEqual(alternate.verify(flipped)["decision"], "worse")
        with self.assertRaises(ValueError):
            alternate.verify(decision)
        with self.assertRaises(ValueError):
            train.with_counts(raw, source="two")
        with self.assertRaises(ValueError):
            train.with_counts(probe_counts(m, MINUS), source="wrong")
        with self.assertRaises(ValueError):
            fit.evaluate(MINUS, log=log)

    def test_missing_mass_remains_uncertainty(self):
        raw = probe_counts(0.12 * np.eye(3), PLUS + MINUS)
        for k in MINUS:
            for a in "XYZ":
                raw[k][a] = {"lost": 5000}
        log = ProcessLog.from_counts(raw, source="incomplete", predictive=True)
        t = log.fit(labels=PLUS).evaluate(MINUS)
        self.assertFalse(log.verify(t)["predictive"])
        self.assertEqual(t.status, "unresolved")
        self.assertEqual(log.attempts(), 90000)
        self.assertFalse(log.verify(t.fit.evaluate())["disjoint"])
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            t.export(Path(folder) / "no")
        full = example(predictive=True, bias=2)
        self.assertEqual(full.fit(labels=PLUS, robust=False).evaluate(MINUS).status, "unresolved")
        with self.assertRaises(ValueError):
            log.fit(labels=("X0", "Z0"))
        with self.assertRaises(ValueError):
            log.fit(labels=(*PLUS, "X0"))

    def test_one_bit_conversions_and_repeated_jobs(self):
        logs = {}
        for i, label in enumerate(PLUS):
            logs[label] = Shadows.from_qiskit(
                [{"0": 11, "1": 3}] * 3,
                [[0], [1], [2]],
                source=label,
                run=f"trial-{i}",
                bias_bound=0.03 * i,
                calibration_shots=5,
            )
        log = ProcessLog.from_logs(logs, source="apparatus")
        self.assertEqual(log.attempts(), 126)
        self.assertEqual(log.bias, 0.06)
        self.assertEqual(log.calibration_shots, 15)
        np.testing.assert_allclose(log.response(), np.full((3, 3), 8 / 14))
        with self.assertRaises(ValueError):
            ProcessLog.from_logs({**logs, "Y1": logs["X0"]}, source="bad")
        logs["Z0"] = ParityLog("Z0", 1, tuple(Parities(a, a + "0", 4, 7, 3) for a in "XYZ"))
        log = ProcessLog.from_logs(logs, source="combined")
        np.testing.assert_allclose(log.response()[:, 2], [-3 / 14] * 3)
        logs["X0"] = Shadows(
            [[1], [0], [1]], [[0], [1], [2]], source="a", run="fake", schedule="adaptive"
        )
        with self.assertRaises(ValueError):
            ProcessLog.from_logs(logs, source="invalid")

    def test_reject_ambiguous_or_unpaid_inputs(self):
        for row in [
            None,
            {},
            {"X0": {"X": {"1": 1}}},
            {"Y0": dict.fromkeys("XYZ", {"2": 10})},
            {"X0": dict.fromkeys("XYZ", {"1": -4})},
            {"X0": dict.fromkeys("XYZ", {"0": True})},
        ]:
            with self.assertRaises(ValueError):
                ProcessLog.from_counts(row, source="wrong")
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "modified.csv"
            file.write_bytes(b"not the original")
            with self.assertRaisesRegex(ValueError, "unchanged"):
                tomography(file)

    def test_large_robust_dual_matches_balanced_analytic_solution(self):
        for n in (1024, 10**6, 10**8, 10**10, 10**12):
            counts = probe_counts(np.zeros((3, 3)), PLUS, n=n)
            for predictive in (True, False):
                with self.subTest(n=n, predictive=predictive):
                    log = ProcessLog.from_counts(counts, source="balanced", predictive=predictive)
                    model = log.fit(family="isotropic")
                    level = math.log((72 if predictive else 36) / log.alpha)
                    analytic = math.sqrt(-math.expm1(-2 * level / n))
                    self.assertAlmostEqual(model.dual[0][0], analytic, delta=1.1e-12)
                    self.assertAlmostEqual(model.optimum_upper, (1 - analytic) ** 2 / 3, delta=1.1e-10)
                    test = model.evaluate()
                    self.assertEqual(log.verify(test)["decision"], "better")
                    with tempfile.TemporaryDirectory() as folder:
                        path = test.save(Path(folder) / "decision.json")
                        self.assertEqual(ChannelDecision.load(path).dump(), test.dump())

    def test_zero_counts_extreme_counts_and_tampering(self):
        raw = probe_counts(np.diag([1.0, 0.0, 0.0]), PLUS + MINUS, n=10**12)
        log = ProcessLog.from_counts(raw, source="big", predictive=True)
        t = log.fit(labels=PLUS, robust=False).evaluate(MINUS)
        self.assertEqual(log.verify(t)["decision"], "better")
        self.assertLess(abs(t.lower - t.empirical), 0.0001)
        # A forecast that lands on the wrong face must not force a decision.
        doc = t.dump()
        for change in [
            lambda d: d["log"].update(predictive=False),
            lambda d: d.update(validation=list(PLUS)),
            lambda d: d.update(lower=t.empirical + 0.01),
            lambda d: d.update(optimum_upper=-1.0),
            lambda d: d.update(rank=1),
            lambda d: d["planes"][0].__setitem__(0, -1.0),
            lambda d: d["planes"][1][1].__setitem__(0, 0.0),
            lambda d: d["model"]["weights"].__setitem__(0, 1.5),
            lambda d: d["model"]["angles"][0].__setitem__(0, 1.0),
            lambda d: d["dual"][0].__setitem__(0, -1.0),
            lambda d: d["reference"][1].__setitem__(1, 0.3),
        ]:
            bad = copy.deepcopy(doc)
            change(bad)
            with self.assertRaises(ValueError):
                check(bad)

    def test_resume_and_verify_runnable_deployment(self):
        log = example(predictive=True)
        result = log.fit(labels=PLUS, robust=False, rank=2).evaluate(MINUS)
        with tempfile.TemporaryDirectory() as folder:
            root = result.export(Path(folder) / "two")
            report = verify_deployment(root, lab=log)
            self.assertEqual(report["checked_files"], 4)
            self.assertEqual(ChannelDecision.load(root / "process.json").dump(), result.dump())
            self.assertIn("rz(", (root / "branch-0.qasm").read_text())
            self.assertNotIn("measure", (root / "branch-0.qasm").read_text())
            for name in ["channel.json", "branch-0.qasm", "branch-1.qasm"]:
                p = root / name
                value = p.read_bytes()
                p.write_bytes(b"{}")
                with self.assertRaises(ValueError):
                    verify_deployment(root)
                p.write_bytes(value)
