import itertools
import unittest

import numpy as np

from blackout._algebra import PauliSpace, RankLimit
from blackout.circuits import locals_of, word_name

PAULI = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]),
}


def dense(p, n):
    terms = dict(locals_of(p))
    m = 1.0
    for i in range(n):
        m = np.kron(PAULI[terms.get(i, "I")], m)
    return m


class TestAlgebra(unittest.TestCase):
    def test_reduced_spectrum_and_projection(self):
        rng = np.random.default_rng(73)
        for _ in range(60):
            words = [
                word_name((int(a), int(b)))
                for a, b in rng.integers(0, 8, size=(int(rng.integers(1, 7)), 2))
                if a or b
            ]
            if not words:
                continue
            space = PauliSpace(words, 3)
            a = rng.normal(size=(2, space.size))
            h = np.einsum("ij,jab->iab", a, [dense(p, 3) for p in space.codes])
            expected = np.linalg.eigvalsh(h)
            actual = np.linalg.eigvalsh(space.matrices(a)).reshape(2, -1)
            np.testing.assert_allclose(
                expected, np.sort(np.repeat(actual, 8 // space.degree, axis=1)), atol=2e-12
            )
            np.testing.assert_allclose(space.maximum(a), expected[:, -1], atol=2e-12)
            x = space.project(a)
            self.assertTrue(np.all(space.maximum(-x) <= 1 + 2e-12))
            np.testing.assert_allclose(space.project(x), x, atol=2e-12)
            np.testing.assert_allclose(space.coefficients(space.matrices(a)), a, atol=2e-12)

    def test_profiles_against_brute_force(self):
        rng = np.random.default_rng(93)
        bases = tuple(itertools.product(range(3), repeat=4))
        for _ in range(20):
            space = PauliSpace(
                [word_name((int(a), int(b))) for a, b in rng.integers(0, 16, size=(5, 2))], 4
            )
            profiles = space.profiles()
            self.assertEqual({p.indices for p in profiles}, {p.indices for p in space.profiles(bases)})
            for p in profiles:
                m = p.characters
                np.testing.assert_allclose(m.T @ m, np.eye(len(m) - 1) * len(m))
                self.assertEqual(
                    tuple(
                        j
                        for j, w in enumerate(space.codes)
                        if all(p.basis[i] == "XYZ".index(x) for i, x in locals_of(w))
                    ),
                    p.indices,
                )
                for tau in (0.0, 0.12, 1, 10):
                    v = rng.normal(size=(5, m.shape[1]))
                    q = p.prox(v, tau)
                    # Characterization by the subgradient support identity.
                    np.testing.assert_allclose(
                        np.sum((v - q) * q, axis=-1), tau * np.ptp(q @ m.T, axis=-1), atol=1e-11
                    )
                    self.assertTrue(
                        np.all(np.sum(abs((v - q) @ m.T), axis=1) <= 2 * tau * len(m) + 1e-11)
                    )

    def test_width_independent(self):
        words = [" ".join(f"{a}{i}" for i in range(137)) for a in "XYZ"]
        space = PauliSpace(words, 137)
        self.assertEqual(space.rank, 2)
        self.assertEqual(space.pairs, 1)
        self.assertEqual(space.operators.size, 12)
        self.assertEqual(len(space.profiles()), 3)
        self.assertAlmostEqual(space.maximum([3.0, 4.0, 0.0]), 5.0)
        with self.assertRaises(RankLimit):
            PauliSpace([f"Z{i}" for i in range(11)], 11)
