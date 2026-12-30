import math
import unittest

import numpy as np

from blackout import CHSH, Archive, Block, Contrast, Policy, Setting, Simulator, Trainer
from blackout.robust import blind_spot, conflicts, supported_chsh


class RobustTests(unittest.TestCase):
    def test_partial_observations(self):
        archive = Archive("q", "simulation").add(
            *(Block("q", str(a), Setting(8192, a, a), [7630, 562]) for a in (0.0, math.pi / 2))
        )
        self.assertEqual(archive.rank, 2)
        study = Trainer(archive, CHSH)
        self.assertEqual(study.inspect().status, "accept")
        self.assertTrue(study.inspect().bound.supported)
        self.assertAlmostEqual(
            study.inspect().bound.estimate, (math.sqrt(2) * (2 * 7630 / 8192 - 1) - 1) / 4
        )
        self.assertIsNone(study.ask())
        ans = supported_chsh(archive, CHSH)
        self.assertLess(ans.gap, 1e-8)
        with self.assertRaises(ValueError):
            archive.tensor()

    def test_unfamiliar_axes(self):
        rng = np.random.default_rng(712)
        for _ in range(23):
            phi = rng.random() * math.pi
            a = Archive("s", "simulation")
            for j in range(2):
                angle = phi + j * math.pi / 2
                n = int(rng.integers(3000, 26000))
                hits = int(rng.uniform(0.91, 0.966) * n)
                a = a.add(
                    Block(
                        "s", str(j), Setting(n, angle, angle + 0.4), [hits, n - hits], bias_bound=0.006
                    )
                )
            result = supported_chsh(a, CHSH)
            self.assertLess(result.gap, 2e-7)
            self.assertGreater(result.certified_gain, 0)
            self.assertEqual(Trainer(a, CHSH).inspect().status, "accept")
            self.assertTrue(CHSH.compare(a, result.policy).supported)

    def test_conflicts_veto_realistic_shift(self):
        b1 = Block("x", "first", Setting(2048, 0, 0), (1999, 49))
        b2 = Block("x", "second", Setting(2048, 0, 0), (27, 2021))
        log = Archive("x", "simulation", (b1, b2))
        self.assertIsNotNone(conflicts(log))
        self.assertEqual(Trainer(log, CHSH, budget=512).inspect().status, "conflict")
        self.assertIsNone(Trainer(log, CHSH, budget=512).ask())
        # A separate physical consistency failure, without repeated angles.
        impossible = Archive(
            "x",
            "simulation",
            tuple(
                Block("x", str(i), Setting(9000, i // 2 * math.pi / 2, i % 2 * math.pi / 2), (8950, 50))
                for i in range(4)
            ),
        )
        self.assertEqual(conflicts(impossible)["reason"], "no planar contraction")

    def test_two_indistinguishable_sources(self):
        a = Archive("x", "simulation", (Block("x", "first", Setting(2000, 0.0, 0.0), (1650, 350)),))
        p = Policy.rotations([0, math.pi / 2], [math.pi / 4, -math.pi / 4])
        c = CHSH.compile(p, a) - CHSH.compile(CHSH.classical()[1], a)
        self.assertFalse(a.assess(c).supported)
        w = blind_spot(a, c)
        self.assertTrue(w["opposite"])
        self.assertLess(w["maximum_observed_disagreement"], 1.0e-10)
        for item in w["models"]:
            Simulator(item["tensor"], yy=item["yy"])
            self.assertAlmostEqual(item["tensor"][0][0], 0.65)
        self.assertIsNone(blind_spot(a, Contrast(0.0, (1.0, 0.0, 0.0, 0.0))))
