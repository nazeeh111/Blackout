import tempfile
import unittest
from pathlib import Path

from examples.classifier import run


class TestClassifier(unittest.TestCase):
    def test_analytical_discriminator(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "detector"
            result = run(destination=root)
            self.assertLessEqual(result["trained_accuracy"], result["best_known_state"] + 1.0e-10)
            self.assertAlmostEqual(
                result["trained_accuracy"], result["analytical_learned_axis"], places=6
            )
            self.assertEqual(result["selected"], "trained")
            self.assertGreater(result["independent_gain"]["lower"], 0)
            self.assertEqual(result["train_shots"] + result["audit_shots"], 16384)
            self.assertTrue((root / "classify.qasm").exists())
