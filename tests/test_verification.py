import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from blackout import CHSH, Archive, Block, Designer, Setting, Simulator, Task, Trainer
from blackout.datasets import ibm
from blackout.verify import canonical, check

ROOT = Path(__file__).resolve().parents[1]


class TestVerification(unittest.TestCase):
    def test_random_design_proofs(self):
        rng = np.random.default_rng(1907)
        touched = set()
        for k in range(7):
            for i in range(7):
                x = rng.normal(size=(k, 4))
                g = x.T @ x * 100
                c = rng.normal(size=4)
                for mode in ("bell", "product"):
                    q = Designer(g, c, mode=mode, yy=(-0.23, 0.51), sensitivity=0.9)
                    plan = q.solve(i + 2)
                    doc = q.certificate(plan)
                    info = check(json.loads(json.dumps(doc)))
                    self.assertLess(info["ideal_gap"], 1.0e-9)
                    self.assertLess(info["implementation_residual"], 1.0e-9)
                    touched.add(info["used_psd_factor"])
        self.assertIn(False, touched)

    def test_directional_integer_bound(self):
        solver = Designer(np.zeros((4, 4)), np.eye(2))
        target = 4 / 80.5
        plan = solver.minimum(target, limit=500)
        doc = solver.certificate(plan, target=target)
        out = check(doc)
        self.assertTrue(out["minimum_for_target"])
        self.assertEqual(out["shots"], 81)
        for path, new in [
            (["design", "settings", 0, "left"], 0.23),
            (["design", "multipliers", 0, 0], -9.0),
            (["design", "shots"], 1),
            (["design", "yy"], [-1, 3]),
            (["contrast", 0], 1.2),
            (["design", "dual_lower"], 0.8),
            (["information", 0, 1], 4),
            (["factor", 1, 0], 0.1),
            (["predecessor", "sensitivity"], 0.4),
            (["target"], 0.0003),
        ]:
            bad = deepcopy(doc)
            sub = bad
            for key in path[:-1]:
                sub = sub[key]
            sub[path[-1]] = new
            with self.subTest(path=path), self.assertRaises(ValueError):
                check(bad)

    def test_adaptive_trace(self):
        rng = np.random.default_rng(341)
        for mode in ("bell", "product"):
            for j in range(6):
                v = float(rng.uniform(0.7, 0.98))
                run = Trainer(
                    Archive("source", "simulation"),
                    CHSH,
                    budget=1600,
                    batch=354,
                    calibration_shots=5,
                    mode=mode,
                    bias_bound=0.005,
                    sensitivity=0.94,
                )
                backend = Simulator(v * np.eye(2), yy=-v, seed=42 + j)
                while (req := run.ask()) is not None:
                    self.assertEqual(check(run.dump())["decision"], "measure")
                    run.resume(backend(req))
                self.assertEqual(check(run.dump())["total_shots"], backend.shots)
                self.assertLessEqual(backend.shots, 1600)

    def test_corruptions_after_rehash(self):
        run = Trainer(Archive("q", "simulation"), CHSH, budget=3000, batch=512)
        out = run.run(Simulator(0.88 * np.eye(2), yy=-0.88, seed=61))
        self.assertEqual(out.status, "accept")
        for keys, v in [
            (["history", 0, "blocks", 0, "counts"], [1, 2, 3, 4]),
            (["history", 1, "blocks", 0, "job"], "fake"),
            (["history", 0, "blocks", 0, "setting", "left"], 1.4),
            (["history", 1, "request"], "detached"),
            (["history", 0, "source"], "different"),
            (["decision", "bound", "direction", 0], 0.02),
            (["decision", "bound", "observed_se"], 0.3),
            (["decision", "bound", "lower"], 0.9),
            (["decision", "costs", "calibration"], 54),
            (["decision", "candidate", "left", 0, 0], 0.32),
            (["config", "approximation"], 0.03),
        ]:
            data = run.dump()
            x = data
            for k in keys[:-1]:
                x = x[k]
            x[keys[-1]] = v
            del data["sha256"]
            data["sha256"] = canonical(data)
            with self.subTest(path=keys), self.assertRaises(ValueError):
                check(data)

    def test_classical_gate(self):
        for model in ("planar", "menu"):
            for task in (CHSH, Task([[1, 1], [1, 1]])):
                a = Trainer(ibm("torino", model=model), task).dump()
                self.assertEqual(check(a)["decision"], "classical")
            a = Trainer(ibm("fez", model=model), CHSH).dump()
            self.assertEqual(check(a)["decision"], "accept")
            a["decision"]["status"] = "classical"
            del a["sha256"]
            a["sha256"] = canonical(a)
            with self.assertRaises(ValueError):
                check(a)

    def test_standalone(self):
        source = Archive(
            "test", "simulation", (Block("test", "run", Setting(10000, 0.0, 0.0), (9910, 90)),)
        )
        t = Trainer(source, CHSH, budget=0)
        with tempfile.TemporaryDirectory() as d:
            x = t.save(Path(d) / "study.json")
            out = subprocess.check_output(
                [sys.executable, "-ISB", str(ROOT / "src/blackout/verify.py"), str(x)], text=True
            )
            self.assertTrue(json.loads(out)["decision"] in ("hold", "unsupported"))
