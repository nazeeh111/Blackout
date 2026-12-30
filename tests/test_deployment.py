import json
import tempfile
import unittest
from pathlib import Path

from blackout import Circuit, Lab, Run, verify_deployment
from blackout._io import read
from blackout.datasets import bell, ibm_parities


class TestDeployment(unittest.TestCase):
    def test_controller_tampering(self):
        log = bell("fez-25-37-8dd900")
        with tempfile.TemporaryDirectory() as d:
            root = Run.policy(Lab(log)).export(Path(d) / "controllers")
            report = verify_deployment(root)
            self.assertEqual(report["selected"], "candidate")
            gates = root / "left-0.qasm"
            original = gates.read_text()
            gates.write_text(original + "x q[0];\n")
            with self.assertRaisesRegex(ValueError, "Gate"):
                verify_deployment(root)
            gates.write_text(original)
            plan = read(root / "right.json")
            plan[0]["sign"] *= -1
            (root / "right.json").write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "decoding"):
                verify_deployment(root)

    def test_circuit_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "circuit"
            run = Run.circuit(Lab(ibm_parities()), Circuit(2).ry(1, "a"), {"Z0 Z1": 1.0}, [0.0])
            run.export(root)
            report = verify_deployment(root)
            self.assertEqual(report["checked_files"], 4)
            p = read(root / "selection.json")
            p["observables"]["Z0 Z1"] = -1.0
            (root / "selection.json").write_text(json.dumps(p))
            with self.assertRaisesRegex(ValueError, "Loss"):
                verify_deployment(root)
