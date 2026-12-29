import json
import unittest
from pathlib import Path
from random import Random

from blackout.capacity import capacity
from blackout.contrarian import design, expected, theoretical
from blackout.holdout import test_policy
from blackout.identify import identify
from blackout.pulses import evidence

BASE = Path(__file__).resolve().parents[1]


class TestIdentification(unittest.TestCase):
    def test_every_fully_observed_case(self):
        for seed in range(80):
            m, key = design(seed)
            item = identify(m)
            self.assertEqual(item["status"], "unique")
            self.assertEqual(item["first_fit"]["times"], key)
            self.assertAlmostEqual(
                float(expected(m, item["first_fit"]["policy"])), theoretical()["quantum"], places=10
            )
            dense, _ = design(seed, scale=6, fill=1)
            self.assertEqual(identify(dense)["status"], "contradiction")

    def test_ambiguous(self):
        m = [[0] * 9 for _ in range(9)]
        m[0][0] = 10000
        self.assertEqual(identify(m)["decision"], "abstain")
        self.assertEqual(identify(m)["status"], "ambiguous")

    def test_candidate_reproduces_signs_when_unique(self):
        for seed in range(350, 382):
            m, key = design(seed)
            signs = [[0 if v == 0 else 1 if v > 0 else -1 for v in r] for r in m]
            h = evidence(m, Random(seed + 650), 64)
            result = identify(h)
            if result["status"] == "unique":
                self.assertEqual(result["recovered_signs"], signs)

    def test_holdout(self):
        program = json.loads((BASE / "examples/program.json").read_text())
        h = json.loads((BASE / "examples/holdout.json").read_text())
        self.assertGreater(
            test_policy(program, h, total=25000, visibility=".97", price=".002", alpha=0.05 / 64)[
                "lower"
            ],
            0,
        )
        with self.assertRaises(ValueError):
            test_policy(program, h, total=25001)
        with self.assertRaises(ValueError):
            test_policy(program, h, total=25000, visibility="1.001")
        program["times"][0][0] ^= 1
        with self.assertRaises(ValueError):
            test_policy(program, h, total=25000)

    def test_capacity(self):
        t = json.loads((BASE / "data/llm-windows.json").read_text())
        out = capacity(t, witnesses=False)
        self.assertEqual(out["local_misses"], 26)
        self.assertLess(out["ideal_quantum_feasible_misses"], 20)
        self.assertAlmostEqual(out["available_net"], 0.25356, places=4)
        self.assertEqual(len(out["contexts"]), sum(1 for c in out["contexts"] if c["paired"] > 0))
        with self.assertRaises(ValueError):
            capacity(t, patch="unsafe")
