import copy
import itertools
import json
import math
import unittest
from fractions import Fraction as F
from pathlib import Path
from random import Random

from blackout.algebra import bridge_rule, laplacian, negative_direction, positive_definite, quadratic
from blackout.discovery import breed
from blackout.game import classical, direct, distribution, joint_sample, matrix
from blackout.solver import certify, limits
from blackout.switch import predict, with_edge
from verify import psd, unique, verify

BASE = Path(__file__).resolve().parents[1]


class TestGame(unittest.TestCase):
    def test_exact_against_brute_force(self):
        rng = Random(97)
        for _ in range(40):
            a, b = rng.randint(1, 5), rng.randint(1, 5)
            m = [[rng.randint(-4, 4) for _ in range(b)] for _ in range(a)]
            m[0][0] = 1
            best = classical(m)
            self.assertEqual(
                best.won,
                max(
                    direct(m, candidate, r)
                    for candidate in itertools.product((-1, 1), repeat=a)
                    for r in itertools.product((-1, 1), repeat=b)
                ),
            )
            self.assertEqual(best.won, direct(m, best.left, best.right))

    def test_bad_world(self):
        for bad in [
            None,
            [],
            [[0]],
            [[1], []],
            [[True]],
            [[1.1]],
            [[2**40]],
            [[1] * 13],
            [[1], [1, 2]],
        ]:
            with self.assertRaises(ValueError):
                matrix(bad)

    def test_reference_games(self):
        c = certify([[1, 1], [1, -1]])
        low, bottom, top = limits(c)
        self.assertEqual(low, F(3, 4))
        self.assertLessEqual(float(bottom), (2 + math.sqrt(2)) / 4)
        self.assertGreaterEqual(float(top), (2 + math.sqrt(2)) / 4)
        self.assertLess(float(top - bottom), 1e-6)
        self.assertTrue(verify(c)["advantage"])
        for n in (2, 3, 4):
            m = [
                [1 if i == j else (-1 if j == 0 else 1) if j == (i + 1) % n else 0 for j in range(n)]
                for i in range(n)
            ]
            c, candidate, u = limits(certify(m))
            self.assertEqual(c, F(2 * n - 1, 2 * n))
            self.assertAlmostEqual(float(candidate), math.cos(math.pi / (4 * n)) ** 2, places=7)
            self.assertGreaterEqual(u, candidate)

    def test_random_numerics_cannot_decide_verdict(self):
        rng = Random(406)
        for _ in range(30):
            m = [[rng.randint(-10, 10) for _ in range(4)] for _ in range(3)]
            a = certify(m)
            b = certify(m, seed=430)
            self.assertEqual(a["advantage"], b["advantage"])
            for d in [a, b]:
                self.assertTrue(verify(d)["verified"])

    def test_matrix_energy(self):
        for m in [
            [[1, 1], [1, -1]],
            [[3, 3], [3, -1]],
            [[0, 1, 0], [-1, 0, 0]],
            [[3, 3, 1], [3, -2, 1]],
        ]:
            c = classical(m)
            candidate = laplacian(m, c.left, c.right)
            direc = negative_direction(candidate)
            self.assertEqual(direc is None, psd(candidate))
            if direc is not None:
                self.assertLess(quadratic(candidate, direc), 0)
        self.assertTrue(positive_definite([[5, 3, 4], [3, 12, 1], [4, 1, 10]]))
        self.assertFalse(positive_definite([[1, 1], [1, 1]]))
        self.assertTrue(psd([[1, 1], [1, 1]]))
        self.assertFalse(psd([[0, 1], [1, 0]]))

    def test_sign_switch(self):
        m = [[8, 4, 14], [-4, 4, 0], [14, 0, 4]]
        p = predict(m, 0, 0)
        self.assertEqual(p["closing_weights"], ["infinite", "8"])
        self.assertEqual(p["gaps"], [True, False])
        for w in (1, 7, 8, 9, 530):
            h = with_edge(m, 0, 0, -w)
            self.assertEqual(certify(h)["advantage"], w < 8)
            self.assertEqual(classical(h).rate, classical(with_edge(h, 0, 0, w)).rate)
        self.assertFalse(predict([[1, 1], [1, 1]], 0, 0)["neutral"])
        with self.assertRaises(ValueError):
            predict(m, -1, 1)

    def test_relocation(self):
        m = [[3, 0, 1], [3, 3, 0]]
        self.assertEqual(bridge_rule(m, 0, 1, 1)["conductance"], "1")
        self.assertEqual(bridge_rule(m, 1, 2, 1)["conductance"], "3/5")
        self.assertIsNone(bridge_rule(m, 1, 2, 2)["opens_gap"])

    def test_untrusted_proof(self):
        v = certify([[1, 1], [1, -1]])
        variants = []
        for field in ["axes", "classical", "dual", "matrix", "advantage", "fake", "strategies"]:
            c = copy.deepcopy(v)
            if field == "axes":
                c["axes"][0][0] += 1
            if field == "classical":
                c["classical"]["won"] = 4
            if field == "dual":
                c["dual"]["diagonal"][0] = -1
            if field == "matrix":
                c["matrix"][0][0] = 2
            if field == "advantage":
                c["advantage"] = False
            if field == "fake":
                c["private"] = 1
            if field == "strategies":
                c["classical"]["strategies"] = 4
            variants.append(c)
        for bad in variants:
            with self.assertRaises(ValueError):
                verify(bad)
        with self.assertRaises(ValueError):
            json.loads('{"a":1,"a":2}', object_pairs_hook=unique)

    def test_inference_has_uniform_marginals(self):
        for alpha, beta in itertools.product(range(31), repeat=2):
            p = distribution(math.cos(alpha - beta))
            self.assertEqual(p[0] + p[1], 0.5)
            self.assertEqual(p[0] + p[2], 0.5)
            self.assertAlmostEqual(sum(p), 1)
        rng = Random(4)
        pairs = [joint_sample(0.2, 1.3, rng) for _ in range(16000)]
        self.assertLess(abs(sum(a for a, b in pairs) / len(pairs)), 0.03)
        self.assertAlmostEqual(sum(a * b for a, b in pairs) / len(pairs), math.cos(1.1), delta=0.022)
        with self.assertRaises(ValueError):
            distribution(float("nan"))

    def test_evolution_replays(self):
        a, ab = breed(seed=88, batch=10, rounds=4)
        b, bb = breed(seed=88, batch=10, rounds=4)
        self.assertEqual((a, ab), (b, bb))
        self.assertLess(ab[0]["advantage"], ab[1]["advantage"])
        self.assertEqual(ab[0]["classical"]["won"], ab[1]["classical"]["won"])
        self.assertEqual(sorted(a["best_pp"]), a["best_pp"])

    def test_random_sign_gauge_leaves_bound(self):
        m = [[3, 5, 1], [5, -1, -9], [0, 2, -3]]
        c, candidate, u = limits(certify(m))
        for i in range(3):
            g = [[-w if r == i else w for w in row] for r, row in enumerate(m)]
            cc, ll, uu = limits(certify(g))
            self.assertEqual(c, cc)
            self.assertTrue(ll <= u and candidate <= uu)
