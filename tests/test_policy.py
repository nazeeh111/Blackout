import io
import itertools
import json
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from blackout import CHSH, Action, Archive, Block, Contrast, Policy, Setting, Simulator, Task, Trainer
from blackout.datasets import counts_csv, ibm, zurich


def sample(seed=61):
    s = Trainer(Archive("test", "simulation"), CHSH, budget=4000, batch=512)
    sim = Simulator(np.eye(2) * 0.88, yy=-0.88, seed=seed)
    s.run(sim)
    return s


class TestPolicy(unittest.TestCase):
    def test_shared_randomness(self):
        rng = np.random.default_rng(431)
        for m, n in [(3, 4), (5, 2), (3, 3), (1, 1)]:
            for _ in range(15):
                x = rng.integers(-4, 5, (m, n))
                if not np.any(x):
                    continue
                t = Task(x.tolist())
                top = max(
                    np.sum(np.sign(x) * np.outer(bits[:m], bits[m:]) * np.abs(x))
                    for bits in itertools.product((-1, 1), repeat=m + n)
                )
                opt, p = t.classical()
                self.assertAlmostEqual(float(opt), 0.5 + top / (2 * t.mass))
                self.assertAlmostEqual(t.compile(p, Archive("test", "simulation")).offset, float(opt))
        with self.assertRaises(ValueError):
            Task([[True]])
        with self.assertRaises(ValueError):
            Task([[1], [1, 2]])

    def test_real_replay(self):
        for f in ["fez", "torino"]:
            a, b = ibm(f), ibm(f, "blocked_static")
            self.assertEqual(a.costs["total"] + b.costs["total"], 49152)
            t = Task([[4, 4, 1], [4, -4, 0], [0, 0, 60]])
            q = t.fit(a)
            direct = b.assess(t.compile(q, b))
            self.assertAlmostEqual(direct.estimate, 112883 / 118272 if f == "fez" else 73 / 77)
            self.assertEqual(q.local, f == "torino")
            self.assertEqual(CHSH.suffices(a), f == "torino")
            with self.assertRaises(ValueError):
                a.add(b.blocks[0])
        z = zurich()
        self.assertEqual(z.costs["total"], 1048576)
        p = CHSH.fit(z)
        self.assertAlmostEqual(z.assess(CHSH.compile(p, z)).estimate, 0.7593405586, places=8)

    def test_bound_reuse(self):
        trained = sample()
        a = trained.archive
        theta = CHSH.fit(a)
        val = CHSH.compile(theta, a)
        bound = a.assess(val - val)
        self.assertEqual((bound.sampling, bound.estimate, bound.observed_se), (0, 0, 0))
        score = a.assess(val)
        self.assertGreater(score.sampling, score.observed_se)
        self.assertTrue(score.lower < 0.5 + 0.88 / math.sqrt(8) < score.upper)
        t = Task([[4, 4, 1], [4, -4, 0], [0, 0, 60]])
        epoch = Trainer(a, t)
        self.assertEqual(epoch.costs["additional"], 0)
        self.assertEqual(epoch.archive.digest, trained.archive.digest)

    def test_direct_pairs_and_missing(self):
        s = Setting(10000, 0.0, 0.0)
        a = Archive(
            "unknown",
            "external-unverified",
            (Block("unknown", "r", s, [9200, 0, 0, 700], lost=100, sensitivity=0.9, bias_bound=0.04),),
        )
        e = a.assess(Contrast(0.0, [1.0, 0, 0, 0]))
        self.assertTrue(e.supported)
        self.assertAlmostEqual(e.missing, 0.01 / 0.9)
        self.assertAlmostEqual(e.systematic, 0.04 / 0.9)
        unsupported = a.assess(Contrast(0.0, [0.0, 1.0, 0.0, 0.0]))
        self.assertEqual(unsupported.verdict, "unsupported")
        self.assertIsNone(unsupported.estimate)
        with self.assertRaises(ValueError):
            CHSH.fit(a)
        # Neither policy can be scored but their shared unknown term cancels.
        t = Task([[1, 0], [0, 1]])
        p = Policy((Action(0.0), Action(1.0)), (Action(0.0), Action(1.0)))
        q = Policy((Action(0.0, -1), Action(1.0)), (Action(0.0), Action(1.0)))
        for candidate in (p, q):
            self.assertFalse(a.assess(t.compile(candidate, a)).supported)
        self.assertEqual(t.compare(a, p, q).verdict, "better")
        self.assertEqual(t.compare(a, p, q, approximation=1.0).verdict, "unresolved")
        with self.assertRaises(ValueError):
            a.add(a.blocks[0])
        with self.assertRaises(ValueError):
            Block("unknown", "r", s, [1, 1])
        with self.assertRaises(ValueError):
            Block("unknown", "r", s, [None, 1, 1, 0])

    def test_bounds_joint_covariance(self):
        a = Archive(
            "bell", "simulation", (Block("bell", "r", Setting(100, 0.0, 0.0, "bell"), [50, 0, 0, 50]),)
        )
        same = a.assess(Contrast(0, [1, 0, 0, 1]))
        opposite = a.assess(Contrast(0, [1, 0, 0, -1]))
        self.assertAlmostEqual(opposite.observed_se, 0.0)
        self.assertAlmostEqual(same.observed_se, 2 / math.sqrt(99))
        self.assertFalse(a.assess(Contrast(0, [0, 1, 0, 0])).supported)

    def test_archives(self):
        csv = "source,job,mode,left,right,shots,n00,n01,n10,n11,lost,sensitivity,bias_bound,calibration_shots\nchip,r1,product,0,0,500,150,101,99,150,0,1,0,20\n"
        a = counts_csv(io.StringIO(csv), source="chip")
        self.assertEqual(a.costs["total"], 520)
        with self.assertRaises(ValueError):
            counts_csv(io.StringIO(csv), source="other")
        with self.assertRaises(ValueError):
            counts_csv(io.StringIO(csv.replace("n11", "n01")), source="chip")
        with self.assertRaises(ValueError):
            ibm().feature(0.8, 1.0)
        with self.assertRaises(ValueError):
            ibm().add(Block(ibm().source, "external", Setting(1, 0, 0, "bell"), (0, 0, 1, 0)))
        with self.assertRaises(ValueError):
            Simulator(np.eye(2), yy=1)

    def test_acquire(self):
        s = Trainer(Archive("test", "simulation"), CHSH, budget=4000, batch=512, calibration_shots=48)
        sim = Simulator(np.eye(2) * 0.88, yy=-0.88, seed=61)
        req = s.ask()
        self.assertEqual(len(req.settings), 4)
        self.assertEqual(req, s.ask())
        receipt = sim(req)
        saved = deepcopy(receipt)
        for key, val in [
            ("lost", 1),
            ("source", "bad"),
            ("calibration_shots", 10),
            ("sensitivity", 0.82),
        ]:
            edited = deepcopy(saved)
            edited["blocks"][0][key] = val
            with self.assertRaises(ValueError):
                s.resume(edited)
            self.assertEqual(s.ask(), req)
        s.resume(receipt)
        with self.assertRaises(ValueError):
            s.resume(receipt)
        with tempfile.TemporaryDirectory() as name:
            file = Path(name) / "run.json"
            s.save(file)
            with self.assertRaises(FileExistsError):
                s.save(file)
            s = Trainer.load(file)
            result = s.run(sim, checkpoint=file)
            self.assertEqual(result.status, "accept")
            self.assertIsNone(s.ask())
            self.assertEqual(result.costs["total"], sim.shots)
            self.assertEqual(result.costs["calibration"], sim.index * 48)
            self.assertEqual(Trainer.load(file).dump(), s.dump())
            path = s.export(Path(name) / "cut")
            self.assertEqual(len(list(path.glob("*.qasm"))), 4)
            altered = json.loads(file.read_text())
            altered["decision"]["status"] = "classical"
            with self.assertRaises(ValueError):
                Trainer.from_dict(altered)
            with self.assertRaises(FileExistsError):
                s.export(path)

    def test_unspendable(self):
        s = Trainer(Archive("test", "simulation"), CHSH, budget=3)
        self.assertEqual(s.inspect().status, "unsupported")
        self.assertIsNone(s.ask())
        self.assertTrue(s.inspect().selected.local)
        t = Trainer(ibm(), CHSH, candidate=CHSH.classical()[1])
        self.assertEqual(t.inspect().status, "tie")
        p = Action(0.1, -1)
        self.assertEqual(p.respond(1, coin=-1), -1)
        with self.assertRaises(ValueError):
            p.respond(None)
        with self.assertRaises(ValueError):
            Action(None).respond(0)
        with self.assertRaises(ValueError):
            Action(0.1).respond(0, coin=0)
