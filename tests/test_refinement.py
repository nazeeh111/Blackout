import unittest

import numpy as np

from blackout import TreeLikelihood
from blackout.dynamics import learn, product_inputs
from blackout.sources import simulate_chain


class TestFisherStep(unittest.TestCase):
    def test_fisher_and_binding(self):
        x = product_inputs(4, seed=349)
        rng = np.random.default_rng(288)
        theta = rng.normal(size=7) * 0.15
        logs = [simulate_chain(p, theta, 400, seed=40 + i) for i, p in enumerate(x)]
        f = TreeLikelihood(x, logs, chunk=73)
        start = theta + 0.09
        losses, g = zip(*f.scores(start), strict=True)
        scores = np.concatenate(g)
        self.assertEqual(scores.shape, (800, 7))
        a, b = f.value_and_grad(start)
        self.assertAlmostEqual(np.mean(np.concatenate(losses)), a)
        np.testing.assert_allclose(scores.mean(axis=0), b, atol=1.0e-12)
        out = f.refine(start)
        self.assertLess(out.loss, a)
        self.assertAlmostEqual(out.loss, f(out.angles))
        h = learn(x, logs, engine="refine")
        self.assertEqual(h.accounting["total"], 800)
        self.assertGreater(h.accounting["evaluations"], h.fit.evaluations)
        self.assertAlmostEqual(h.fit.loss, f(h.fit.angles))

    def test_bad_probe_regressions(self):
        from blackout.dynamics import local_prediction

        for seed in [324045, 578060, 582096]:
            probes = product_inputs(16, seed=seed)
            t = np.random.default_rng(seed + 1).uniform(-0.6, 0.6, 31)
            train = [
                simulate_chain(p, t, 4096, seed=seed + i + 2).split(3276)[0]
                for i, p in enumerate(probes)
            ]
            held = product_inputs(16, 20, seed=seed + 31)
            result = learn(probes, train, engine="weighted")
            self.assertEqual(result.accounting["starts"], 2)
            self.assertGreater(result.accounting["evaluations"], result.fit.evaluations)
            error = local_prediction(held, result.fit.angles) - local_prediction(held, t)
            self.assertLess(np.sqrt(np.mean(error**2)), 0.04)
