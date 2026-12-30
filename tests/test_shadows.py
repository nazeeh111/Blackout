import tempfile
import unittest
from pathlib import Path

import numpy as np

from blackout import Circuit
from blackout.propagation import Change
from blackout.shadows import Shadows, Unsupported, batch_circuits, compare, request


class TestShadows(unittest.TestCase):
    def setUp(self):
        self.log = Shadows(
            [[0, 0], [1, 1], [1, 0], [-1, 0]],
            [[2, 2], [2, 2], [0, 1], [2, 2]],
            source="chip1",
            run="cal",
            calibration_shots=16,
            bias_bound=0.01,
        )

    def test_signed_and_missing(self):
        s = self.log
        self.assertEqual(s.cost, 20)
        self.assertEqual(s.coverage("Z0").lost, 1)
        self.assertEqual(s.coverage("Z1").lost, 0)
        self.assertEqual(s.coverage("Z0 Z1").matches, 3)
        self.assertEqual(s.coverage("Z0 Z1").mean, 2 / 3)
        self.assertEqual(s.coverage("X0 Y1").mean, -1)
        np.testing.assert_array_equal(s.moments(["Z0", "I", "X0", "Y1"]), [0, 1, -1, 1])
        self.assertEqual(s._query_count, 6)
        with self.assertRaises(Unsupported):
            s.moments(["Y0"])
        with self.assertRaises(Unsupported):
            Circuit(2).rx(0, "angle").compile("Z0").energy(s)
        with self.assertRaises(ValueError):
            Shadows([[1]], [[3]], source="a", run="r")

    def test_archive_reuse_and_split(self):
        a, b = self.log.split(2)
        self.assertFalse(a.overlaps(b))
        self.assertEqual(a.append(b).cost, self.log.cost)
        with self.assertRaises(ValueError):
            a.append(self.log)
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "record.npz"
            b.save(file)
            self.assertEqual(Shadows.load(file).digest, b.digest)
            self.assertTrue(Shadows.load(file).overlaps(self.log))
            with self.assertRaises(FileExistsError):
                b.save(file)

    def test_direct_change(self):
        s = self.log
        gain = Change(0.5, ("Z1 Z0", "X0 Y1", "Y0"), np.array([1, 3, 0]))
        result = compare(gain, s)
        self.assertAlmostEqual(result.estimate, 0.5 + 2 / 3 - 3)
        self.assertAlmostEqual(result.systematic, 1 / 3 + 0.04)
        self.assertAlmostEqual(compare(gain, s, method="frozen").estimate, result.estimate)
        called = Change(0, ("Y0", "I"), np.array([1.0, 0.0]))
        self.assertEqual(compare(called, s).status, "unsupported")
        batch = request(s, called, 64)
        self.assertEqual(sum(r["shots"] for r in batch), 64)
        self.assertTrue(all(r["basis"][0] == 1 for r in batch))
        self.assertIn("rx(", batch_circuits(batch)[0].qasm())
        with self.assertRaises(ValueError):
            compare(Change(0, ("Z1",), [[1.0], [1.0]]), [s, s], method="frozen")

    def test_sdk_counts(self):
        s = Shadows.from_qiskit([{"10": 21, "11": 9}], [[0, 2]], source="chip", run="a")
        np.testing.assert_allclose(s.moments(["X0", "Z1", "X0 Z1"]), [0.4, -1, -0.4])
        t = Shadows.from_pennylane((s.bits, s.bases), source="chip", run="a")
        np.testing.assert_equal(s.bits, t.bits)
        self.assertNotEqual(s.digest, t.digest)
        with self.assertRaisesRegex(ValueError, "aggregated"):
            s.split(5)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "hist.npz"
            s.save(path)
            loaded = Shadows.load(path)
            self.assertEqual(s.digest, loaded.digest)
            with self.assertRaisesRegex(ValueError, "aggregated"):
                loaded.split(5)
        np.testing.assert_allclose(s.moments(w for w in ["X0", "Z1"]), [0.4, -1.0])
        adaptive = Shadows(s.bits, s.bases, source="chip", run="a", schedule="adaptive")
        with self.assertRaisesRegex(ValueError, "adaptive"):
            compare(Change(0, ("X0",), [1]), adaptive)
        with self.assertRaisesRegex(ValueError, "independent"):
            adaptive.uniform_shadows("X0")
        with self.assertRaises(ValueError):
            Shadows.from_qiskit([{"00 1": 21}], [[0, 2]], source="chip", run="a")
