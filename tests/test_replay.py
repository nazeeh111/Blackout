import tempfile
import unittest
from pathlib import Path

from blackout import Parities, ParityLog
from blackout.datasets import bell, bell_sessions, ibm_parities
from blackout.demo import decoder
from blackout.shadows import Unsupported
from examples.kolkata_projection import run


class TestArchiveAdapters(unittest.TestCase):
    def test_published_scalar(self):
        circuit, doc = run()
        self.assertEqual(circuit.wires, 2)
        self.assertEqual(doc["prefix_z_signed"], -874)
        self.assertEqual(doc["all_z_signed"], -24699)
        self.assertLess(doc["absolute_z_difference"], 0.003)
        self.assertEqual(doc["fresh_queries"], 0)

    def test_native_pauli(self):
        stored = 0
        for name, data in bell_sessions().items():
            log = bell(name, bases=data["bases"], repeats=range(5))
            stored += log.cost
            self.assertEqual(log.coverage("Z0 Z1").matches, 5 * 2048)
            self.assertEqual(log.coverage("Z1").matches, 0)
            with self.assertRaises(Unsupported):
                log.moments("Z0")
        self.assertEqual(stored, 315 * 2048)
        with self.assertRaises(ValueError):
            ParityLog("a", 2, (Parities("same", "X0", 10, 20), Parities("same", "X1", 30, 20)))
        with tempfile.TemporaryDirectory() as d:
            path = log.save(Path(d) / "log")
            self.assertEqual(ParityLog.load(path).digest, log.digest)

    def test_missing_yy_cancels(self):
        log = ibm_parities()
        self.assertEqual(log.coverage("Y0 Y1").matches, 0)
        fit, tests = decoder()
        self.assertTrue(tests[0].accepted)
        self.assertGreater(tests[0].comparison.lower, 0.08)
        self.assertTrue(tests[0].comparison.direct)
        self.assertNotEqual(fit.ledger, tests[0].comparison.ledger)
