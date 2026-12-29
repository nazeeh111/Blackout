import json
import unittest
from fractions import Fraction as F
from math import sqrt
from pathlib import Path
from random import Random

from blackout.calibration import evaluate, train_wiring
from blackout.contrarian import design, expected, fit_counts, stop_probabilities
from blackout.game import classical, edge_list, mass
from blackout.pulses import (
    Rule,
    begin,
    exact_score,
    finish,
    fixed_ns,
    fly,
    fresh_ns,
    geometry,
    instrument,
    objective,
)
from blackout.timegraph import analyze, graph_bound, links_beaten, solve_clock, uniform

ROOT = Path(__file__).resolve().parents[1]


class TestClocks(unittest.TestCase):
    def test_graph(self):
        self.assertEqual(analyze(16)["fixed_links"], 99)
        self.assertEqual(graph_bound(uniform(16), 99), F(273, 320))
        self.assertEqual(graph_bound([[9, 3], [1, 1]], 1), F(55, 56))
        self.assertEqual(graph_bound(uniform(4), 999), 1)
        self.assertIsNone(links_beaten(3, F(3, 4)))
        for bad in [[[0]], [[1, 2]], [[0, -1], [1, 0]]]:
            with self.assertRaises(ValueError):
                graph_bound(bad)

        def q(k):
            return solve_clock(uniform(8), visibility=0.95, coherence=k)

        self.assertLess(q(2), q(250))

    def test_all_policy_derivatives(self):
        rng = Random(4)
        m = instrument(geometry())
        p = [rng.uniform(-1.5, 1.5) for _ in range(42)]

        def f():
            return objective(edge_list(m), mass(m), p, 0.894)

        g = f()[1]
        for i in range(len(g)):
            z = p[i]
            p[i] = z + 1e-5
            hi = f()[0]
            p[i] = z - 1e-5
            lo = f()[0]
            p[i] = z
            self.assertAlmostEqual((hi - lo) / 2e-5, g[i], delta=2e-9)

    def test_two_actions_only_one_measurement(self):
        for wait in (True, False):
            r = Rule(wait, -1, (1, -1), (0.25, 0.75, 1.1))
            self.assertEqual([begin(r)[0], finish(r, 1, 1)[0]].count("measure"), 1)
            self.assertEqual(begin(r), ("constant", -1) if wait else ("measure", 0.25))
            self.assertEqual(finish(r, 1, 1), ("measure", 1.1) if wait else ("constant", -1))

    def test_transcript_sampler(self):
        p = [
            Rule(True, 1, (1, -1), (0.5, 0.1, 0.2)),
            Rule(False, 1, (-1, 1), (1.1, 0.6, 0.3)),
            Rule(False, -1, (1, 1), (0.4, 0, 0)),
        ]
        rng = Random(3)
        for i, j in [(0, 1), (1, 2), (2, 4), (4, 2), (3, 7), (4, 8), (8, 8)]:
            m = [[int((a, b) == (i, j)) for b in range(9)] for a in range(9)]
            draws = [fly(p, p, i, j, rng) for _ in range(6500)]
            wins = sum(a[int(i % 3 != 0)] == b[int(j % 3 != 0)] for a, b in draws) / len(draws)
            self.assertAlmostEqual(wins, float(exact_score(m, (p, p))), delta=0.026)

    def test_counter_majority(self):
        for hard, easy in ((1, 2), (2, 3), (1, 5)):
            m, key = design(89, hard, easy)
            self.assertEqual(classical(m).rate, 1 - F(hard, 4 * (hard + easy)))
            cap = 1 - F(hard, 6 * (hard + easy))
            self.assertEqual(F(max(fixed_ns(m).values()), mass(m)), cap)
            self.assertEqual(F(fresh_ns(m), mass(m)), cap)
            policy = fit_counts(m)
            self.assertEqual(policy["times"], key)
            self.assertAlmostEqual(
                float(expected(m, policy["policy"])),
                1 - hard / (hard + easy) * (2 - sqrt(2)) / 4,
                places=9,
            )
            for s in (0, 1):
                self.assertEqual([int(p > F(1, 2)) for p in stop_probabilities(m, s)], key[s])

    def test_hardware_wiring(self):
        m, key = design()
        data = json.loads((ROOT / "data/zurich.json").read_text())
        wire = train_wiring(m, key)
        proj = evaluate(m, wire, data)
        self.assertAlmostEqual(proj["empirical_projection"], 0.90373622345, places=9)
        self.assertEqual(proj["setting_coefficients"], [96, -96, 96, 96])
        data["counts"] = [[30, 0, 0, 30]] * 4
        with self.assertRaises(ValueError):
            evaluate(m, wire, data)
