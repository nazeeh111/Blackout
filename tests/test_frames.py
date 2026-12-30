import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from blackout import Archive, Block, Setting, Task
from blackout.frames import FrameFamily


def log(t, n=1000000):
    rows = []
    for i, v in enumerate(t.ravel()):
        plus = round(n * (1 + v) / 2)
        rows.append(
            Block(
                "lab",
                str(i),
                Setting(n, math.pi / 2 * (i // 2), math.pi / 2 * (i % 2)),
                (plus, n - plus),
            )
        )
    return Archive("lab", "simulation", rows)


class TestFrames(unittest.TestCase):
    def test_anisotropic_and_off_axis(self):
        t = np.array([[0.85, -0.34], [0.22, 0.79]])
        data = log(t)
        f = FrameFamily(data)
        for p in range(7, 13):
            task = Task([[p, p], [10, -10]])
            update = f.learn(task)
            self.assertTrue(update.accepted)
            values = []
            for b in [0, 1]:
                c = task.compile(update.select(b), data)
                values.append(c.offset + c.coef @ t.ravel())
            self.assertGreaterEqual(np.mean(values), update.lower)
            self.assertLessEqual(np.mean(values), update.upper)
            if p != 10:
                self.assertGreater(abs(values[0] - values[1]), 1.0e-4)
        with tempfile.TemporaryDirectory() as d:
            root = update.export(Path(d) / "pair")
            self.assertTrue((root / "frame-0/left-0.qasm").exists())
        with self.assertRaises(ValueError):
            f.learn(Task([[1, 2], [1, -1]]))

    def test_no_unmatched_controls(self):
        s = log(0.1 * np.eye(2), n=50)
        choice = FrameFamily(s, looks=4).learn(Task([[2, 2], [2, -2]]))
        self.assertFalse(choice.accepted)
        with self.assertRaises(ValueError):
            FrameFamily(Archive("lab", "simulation", s.blocks[:3]))

    def test_portfolio_reports_its_selected_policy(self):
        from blackout.frames import Portfolio

        task = Task([[15, 15], [10, -10]])
        for tensor in [np.diag([0.98, 0.80]), np.array([[0.65, -0.7], [0.7, 0.65]]), 0.35 * np.eye(2)]:
            a = log(tensor, 100000)
            option = Portfolio(a).learn(task)
            values = []
            for branch in option.branches:
                c = task.compile(branch, a)
                values.append(c.offset + np.dot(c.coef, tensor.ravel()))
            self.assertGreaterEqual(np.mean(values), option.lower - 1.0e-10)
            self.assertLessEqual(np.mean(values), option.upper + 1.0e-10)
