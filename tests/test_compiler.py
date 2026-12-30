"""Dense, little-endian references are deliberately independent of the sparse compiler."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from blackout import Circuit
from blackout.circuits import parse
from blackout.optimize import Optimizer
from blackout.propagation import PathLimit

IDENTITY = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
H = (X + Z) / math.sqrt(2)


def on(wires, terms):
    a = np.eye(1)
    for i in reversed(range(wires)):
        a = np.kron(a, terms.get(i, IDENTITY))
    return a


def pauli(wires, word):
    return on(wires, {int(p[1:]): {"X": X, "Y": Y, "Z": Z}[p[0]] for p in word.split() if p != "I"})


def matrix(circuit):
    n = circuit.wires
    out = np.eye(2**n)
    for name, *args in circuit.serialize()["ops"]:
        if name == "rot":
            w, t = args
            op = math.cos(t / 2) * np.eye(2**n) - 1j * math.sin(t / 2) * pauli(n, w)
        elif name == "cx":
            i, j = args
            op = on(n, {i: np.diag([1, 0])}) + on(n, {i: np.diag([0, 1]), j: X})
        else:
            op = on(n, {args[0]: H})
        out = op @ out
    return out


class TestCompiler(unittest.TestCase):
    def test_cxs_and_rotations(self):
        rng = np.random.default_rng(731)
        words = ["I", "X0", "Y1", "Z2", "X0 Z1", "Y0 X2", "Y0 Z1 Y2", "Z0 X1 X2"]
        for k in range(20):
            c = Circuit(3)
            for _ in range(11):
                idx = int(rng.integers(5))
                if idx == 0:
                    c.h(int(rng.integers(3)))
                elif idx == 1:
                    c.cx(*map(int, rng.choice(3, 2, replace=False)))
                else:
                    c.rot(
                        words[int(rng.integers(1, len(words)))],
                        rng.choice(["u", "v", "t"]).item() if idx != 4 else float(rng.normal()),
                    )
            theta = rng.normal(size=len(c.names)) if k else np.zeros(len(c.names))
            out = matrix(c.bound(theta))
            dense = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
            rho = dense @ dense.conj().T
            rho /= np.trace(rho)
            for direction, u in (("backward", out), ("forward", out.conj().T)):
                t = c.compile(words, direction=direction)
                basis = np.array([float(np.trace(rho @ pauli(3, w)).real) for w in t.words])
                expected = [float(np.trace(rho @ u.conj().T @ pauli(3, w) @ u).real) for w in words]
                np.testing.assert_allclose(t.predict(theta, basis)[0], expected, atol=5.0e-14)
                energy = t.energy(basis, rng.normal(size=len(words)))
                value, grad = energy.value_and_grad(theta)
                for i, d in enumerate(np.eye(len(theta)) * 1e-6):
                    self.assertAlmostEqual(
                        grad[i], (energy(theta + d) - energy(theta - d)) / 2e-6, places=7
                    )
                goal = energy.change(theta, theta + 0.2)
                self.assertAlmostEqual(value - energy(theta + 0.2), float(goal.coefficients[0] @ basis))

    def test_gradient_at_zero_and_truncation(self):
        m = Circuit(3).rx(0, "a").zz(0, 1, "b").ry(1, "a").zz(1, 2, "c")
        x = np.zeros((4, 3, 3))
        x[:, :, 2] = 1.0
        exact = m.compile(["X0", "Y0", "X1", "Z2"])
        truncated = m.compile(exact.observables, max_weight=1)
        self.assertGreater(truncated.removed, 0)
        rng = np.random.default_rng(17)
        y = rng.uniform(-1.0, 1.0, (4, 4))
        fit = exact.match(x, y)
        approx = truncated.match(x, y)
        for theta in [np.zeros(3), rng.normal(size=3), np.ones(3) * math.pi / 2]:
            _, grad = fit.value_and_grad(theta)
            for i, d in enumerate(np.eye(3) * 1e-6):
                self.assertAlmostEqual(grad[i], (fit(theta + d) - fit(theta - d)) / 2e-6)
            delta = approx.change(theta, theta + 0.3)
            value = float(delta.offset + (delta.coefficients * y).sum())
            self.assertAlmostEqual(approx(theta) - approx(theta + 0.3), value)
            self.assertLessEqual(
                abs(value - (fit(theta) - fit(theta + 0.3))), delta.approximation + 1.0e-12
            )
        with self.assertRaises(PathLimit):
            m.compile(["X0", "Y0", "X1", "Z2"], max_paths=2)

    def test_512_wires_are_local(self):
        c = Circuit(512)
        for i in range(512):
            c.ry(i, "angle")
        for j in range(0, 512, 2):
            c.cx(j, j + 1)
        program = c.compile(["Z0", "Z511"])
        self.assertLessEqual(program.stats()["cone_gates"], 6)
        self.assertLessEqual(program.paths, 8)
        src = np.zeros((512, 3))
        src[:, 2] = 1.0
        z = math.cos(0.3)
        np.testing.assert_allclose(
            program.predict([0.3], program.moments(src)), [[z, z * z]], atol=1e-15
        )

    def test_optimizer_resume(self):
        m = Circuit(2).rx(0, "a").zz(0, 1, "b")
        states = np.array([[0, 0, 1], [1, 0, 0]])
        program = m.compile(["Z0", "Y0 Z1", "X0 Z1"])
        loss = program.match(states, [[0, 0, 0.97]])
        opt = Optimizer(loss, [0.4, 0.4])
        baseline = opt.run(2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.json"
            opt.save(path)
            replica = Optimizer.load(path, loss)
            self.assertEqual(replica.run(60).report(), opt.run(60).report())
            self.assertLess(replica.value, baseline.loss)
            with self.assertRaises(ValueError):
                Optimizer.load(path, program.match(states, [[0, 0, 0.96]]))
        self.assertEqual(Circuit.from_dict(m.serialize()).serialize(), m.serialize())

    def test_invalid(self):
        for text in ("X0 Z0", "Y01", "i", "I X2", "", "A0", "X6"):
            with self.assertRaises(ValueError):
                parse(text, 3)
        with self.assertRaises(ValueError):
            Circuit(2).rx(0, True)
        with self.assertRaises(ValueError):
            Circuit(2).rot("X1", "a + b")
        with self.assertRaises(ValueError):
            Circuit(2).cx(1, 1)
        with self.assertRaises(ValueError):
            Circuit(2).rx(1, "x").parameters({"wrong": 1.0})
        with self.assertRaises(ValueError):
            Circuit(2).rx(1, "x").qasm()
