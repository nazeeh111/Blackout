import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from blackout import Lab
from blackout.audit import Algebra, check
from blackout.datasets import bell, bell_sessions
from blackout.verify import check as verify


class TestIndependentPauli(unittest.TestCase):
    def test_standalone_and_adversarial(self):
        lab = Lab.empty(2, source="s", budget=2000, batch=500, provenance="simulation", steps=100)
        result = lab.compare({"Z0 Z1": 1.0, "I": -0.6}, anchors=["Y0 Y1"])
        batch = lab.ask(result)
        forecast = lab.forecast.dump()
        self.assertEqual(verify(forecast)["options"], 3)
        out = lab.resume(batch.reply_parity(500, 0, job="job1"))
        self.assertEqual(check(out.dump())["decision"], "better")
        proof = out.dump()
        with tempfile.TemporaryDirectory() as tmp:
            path = out.save(Path(tmp) / "sample.json")
            script = Path(__file__).resolve().parents[1] / "src/blackout/audit.py"
            message = subprocess.check_output(
                [sys.executable, "-ISB", str(script), str(path)], text=True
            )
            self.assertEqual(json.loads(message)["decision"], "better")
        for base, keys, new in [
            (proof, ["status"], "worse"),
            (proof, ["upper"], 4.0),
            (proof, ["proof", "center", 0], -3.0),
            (proof, ["proof", "witness", "coefficients", 1, 0], -42),
            (proof, ["question", "terms", 0, 1], -1.0),
            (proof, ["missing"], ["Z0 Z1"]),
            (proof, ["proof", "constraints", 1, "signed"], 390),
            (proof, ["proof", "constraints", 0, "signed", 0], 300),
            (forecast, ["proof", "witness", "score", 0], 8.0),
            (forecast, ["proof", "alternatives", 0, "states", 0, 0], 42.0),
            (forecast, ["options"], 1),
            (forecast, ["batch", "basis", 0], 0),
            (forecast, ["proof", "price"], 0.99),
            (forecast, ["guaranteed_width"], 1.0e-9),
        ]:
            data = deepcopy(base)
            x = data
            for k in keys[:-1]:
                x = x[k]
            x[keys[-1]] = new
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                check(data)

    def test_tomography_implication(self):
        for key in list(bell_sessions())[:3]:
            lab = Lab(bell(key))
            policy = lab.policies()
            self.assertEqual(check(policy.comparison.dump())["decision"], "better")

    def test_incompatible_bases(self):
        rng = np.random.default_rng(231)
        for anchor in ([], ["Z0 Y1", "X0"], ["X0", "Z0", "Z1", "X1"]):
            s = Lab.empty(2, source="seed", budget=500, steps=90)
            r = s.compare(
                dict(zip(["Z0", "X0 X1", "Z0 X1"], rng.normal(size=3), strict=True)), anchors=anchor
            )
            ticket = s.ask(r)
            self.assertIsNotNone(ticket)
            check(r.dump())
            check(s.forecast.dump())
            counts = dict(
                zip(["00", "01", "10", "11"], rng.multinomial(500, [0.25] * 4).tolist(), strict=True)
            )
            out = s.resume(ticket.reply(counts, job="r"))
            check(out.dump())

    def test_reject_nonphysical(self):
        algebra = Algebra(["X0", "Y0", "Z0"], 1)
        algebra.positive(1.0, [0.25, 0.5, 0.5])
        with self.assertRaisesRegex(ValueError, "positivity"):
            algebra.positive(1.0, [0.75, -0.75, 0.7])
        bipartite = Algebra(["X0 X1", "Y0 Y1", "Z0 Z1"], 2)
        bipartite.positive(1.0, [-1.0, -1.0, -1.0])
        with self.assertRaisesRegex(ValueError, "positivity"):
            bipartite.positive(1.0, [1.0, 1.0, 1.0])
