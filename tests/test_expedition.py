import itertools
import json
import unittest
from fractions import Fraction as F
from pathlib import Path

from blackout.expedition import ROUTES, STEPS, bellman

ROOT = Path(__file__).resolve().parents[1]


class TestExpedition(unittest.TestCase):
    def test_exhaustive_weather(self):
        r = json.loads((ROOT / "results/expedition.json").read_text())
        measured = {k: 0.0 for k in ("classical", "optimal", "fitted", "greedy")}
        prob = 0
        for weather in itertools.product(range(5), repeat=6):
            seq = (0,) + weather
            weight = 1
            for a, b in zip(seq, seq[1:]):
                weight *= r["routes"][a]["next"][b]
            prob += weight
            for label in measured:
                stock = 2
                for i, sky in enumerate(seq):
                    base, pair = r["reward"][i][sky]
                    if label == "classical":
                        use = False
                    elif label == "greedy":
                        use = bool(stock and pair > base)
                    else:
                        use = r["reference" if label == "optimal" else "policy"][i][stock][sky]
                    stock -= use
                    if stock < 0:
                        self.fail("overdraw")
                    measured[label] += weight * (pair if use else base)
        self.assertEqual(prob, 10**6)
        for name, value in measured.items():
            self.assertAlmostEqual(value / prob, r["values"][name], places=7)
        self.assertGreater(measured["optimal"], measured["greedy"])
        self.assertGreater(measured["fitted"], measured["classical"])

    def test_abstains_at_high_decay(self):
        d = [[[F(1), F(0)] for _ in ROUTES] for _ in range(STEPS)]
        actions, _, value = bellman(d, [r[-1] for r in ROUTES])
        self.assertEqual(value, 7)
        self.assertFalse(any(actions.values()))
