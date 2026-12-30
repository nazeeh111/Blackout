from __future__ import annotations

import math
import tempfile
import unittest
from itertools import combinations
from pathlib import Path

import numpy as np

from blackout.dynamics import (
    chain,
    diagnostic_words,
    from_states,
    initialize,
    ising,
    kolkata,
    learn,
    local_prediction,
    local_words,
    paired_bases,
    product_inputs,
    scan,
)
from blackout.shadows import Shadows, Unsupported
from blackout.sources import simulate_chain, wavefunction


def col(word, predictions, terms):
    from blackout.circuits import parse, word_name

    return predictions[:, terms.index(word_name(parse(word, 65536)))]


class TestLayer(unittest.TestCase):
    def test_unknown_graph_identity(self):
        # No instance parameters are sent to the identity calculation.
        rng = np.random.default_rng(120)
        x = product_inputs(7, 3)
        pairs = tuple(combinations(range(7), 2))
        edges = tuple(e for e in pairs if rng.uniform() < 0.33)
        p = rng.uniform(-1.1, 1.1, size=len(edges) + 7)
        words = diagnostic_words(7, pairs)
        m = ising(7, edges).compile(words, max_paths=100000)
        y = m.predict(p, m.moments(x))
        np.testing.assert_allclose(y[:, :21], local_prediction(x, p, edges).reshape(3, -1), atol=2e-13)
        for i, j in pairs:
            a = col(f"X{i}", y, words) + 1j * col(f"Y{i}", y, words)
            b = col(f"X{i} Z{j}", y, words) + 1j * col(f"Y{i} Z{j}", y, words)
            angles = np.angle((a + b) * np.conj(a - b)) * 0.5
            expected = p[7 + edges.index((i, j))] if (i, j) in edges else 0.0
            np.testing.assert_allclose(angles, expected, atol=3e-13)

    def test_bases_and_graph(self):
        for n in (3, 8, 13, 31):
            for edges in (chain(n), list(combinations(range(n), 2))):
                bases = paired_bases(n, edges)
                self.assertEqual(
                    len(bases), 3 if len(edges) == n - 1 else 1 + 2 * math.ceil(math.log2(n))
                )
                for i, j in edges:
                    self.assertTrue(
                        any(
                            all(any(x[a] == k and x[b] == 2 for x in bases) for k in (0, 1))
                            for a, b in ((i, j), (j, i))
                        )
                    )
        with self.assertRaises(ValueError):
            paired_bases(3, [(0, 2)], colors=[1, 0, 1])
        with self.assertRaises(ValueError):
            ising(4, [(1, 2), (2, 1)])

    def test_sixteen_probes_without_target(self):
        rng = np.random.default_rng(219)
        x = product_inputs(16, count=2, seed=878)
        theta = np.r_[rng.normal(0, 0.13, 16), np.repeat(0.2, 15)]
        logs = [simulate_chain(v, theta, 4096, seed=91 + j) for j, v in enumerate(x)]

        class InputOnly:
            training_states = [wavefunction(w) for w in x]
            shadow_meas = [s.bits for s in logs]
            shadow_bases = [s.bases for s in logs]

            @property
            def hamiltonian(self):
                raise AssertionError("leak")

        with self.assertRaises(ValueError):
            kolkata(InputOnly())
        probe, inputs = kolkata(InputOnly(), strict_archive=False)
        np.testing.assert_allclose(probe, x, atol=1e-12)
        result = learn(probe, inputs)
        self.assertEqual(result.accounting["total"], 8192)
        self.assertEqual(result.accounting["additional"], 0)
        new = product_inputs(16, 20, seed=451)
        target = local_prediction(new, theta)
        rmse = float(np.mean((local_prediction(new, result.fit.angles) - target) ** 2) ** 0.5)
        self.assertLess(rmse, 0.04)
        with tempfile.TemporaryDirectory() as d:
            folder = result.export(Path(d) / "result")
            self.assertEqual((folder / "model.qasm").read_text().count("cx "), 30)
        with self.assertRaises(ValueError):
            learn(x, [logs[0]] * 2)
        with self.assertRaises(ValueError):
            from_states([[2**-0.5, 0, 0, 2**-0.5]])

    def test_shot_sampling(self):
        x = product_inputs(5, 2, seed=101)
        theta = np.linspace(-0.9, 0.6, 9)
        s = simulate_chain(x[0], theta, 32000, seed=77)
        panel = diagnostic_words(5, chain(5))
        truth = ising(5).compile(panel)
        y = truth.predict(theta, truth.moments(x))[0]
        np.testing.assert_allclose(s.moments(panel), y, atol=0.063)
        self.assertGreater(max(abs(z.phase) for z in scan([s])), 0.5)
        with self.assertRaises(ValueError):
            initialize(x[0:1], [s])
        with self.assertRaises(Unsupported):
            scan([Shadows(s.bits, s.bases * 0 + 2, source="test", run="missing")])

    def test_sparse_measurements(self):
        x = product_inputs(6, 2)
        params = np.repeat(0.1, 11)
        bases = paired_bases(6)
        logs = [
            simulate_chain(v, params, 2000, seed=i, run=f"tr-{i}", schedule=bases)
            for i, v in enumerate(x)
        ]
        self.assertTrue(all(e.corroborating_views == 2 for e in scan(logs)))
        with self.assertRaises(Unsupported):
            learn(x, logs)
        subset = [k for k in diagnostic_words(6, chain(6)) if logs[0].coverage(k).matches]
        result = learn(x, logs, observables=subset)
        self.assertEqual(len(result.terms), 22)
        self.assertLess(result.fit.loss, 0.005)
        self.assertTrue(set(result.terms) <= set(diagnostic_words(6, chain(6))))
        self.assertEqual(len(local_words(6)), 18)


if __name__ == "__main__":
    unittest.main()
