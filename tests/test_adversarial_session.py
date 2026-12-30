import unittest

import numpy as np

from blackout import CHSH, Archive, Block, Policy, Setting, Simulator, Trainer
from blackout.datasets import ibm
from blackout.verify import canonical, check


def reseal(study):
    study["sha256"] = canonical({k: v for k, v in study.items() if k != "sha256"})
    return study


class TestAdversarialSession(unittest.TestCase):
    def test_missing_design(self):
        run = Trainer(Archive("a", "simulation"), CHSH, budget=1600)
        run.resume(Simulator(0.86 * np.eye(2), yy=-0.86, seed=14)(run.ask()))
        self.assertIsNotNone(run.inspect().certificate)
        study = run.dump()
        check(study)
        study["decision"]["certificate"] = None
        with self.assertRaisesRegex(ValueError, "certificate"):
            check(reseal(study))

    def test_source_conflict(self):
        a = Archive(
            "a",
            "simulation",
            [
                Block("a", "z1", Setting(90000, 0.0, 0.0), [90000, 0]),
                Block("a", "z2", Setting(90000, 0.0, 0.0), [0, 90000]),
            ],
        )
        d = Trainer(a, CHSH).dump()
        self.assertEqual(check(d)["decision"], "conflict")
        d["decision"]["status"] = "unsupported"
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            check(reseal(d))

    def test_classical_label_cannot_approve_a_spin_incumbent(self):
        d = Trainer(ibm("torino"), CHSH).dump()
        d["config"]["incumbent"] = d["decision"]["reference"] = Policy.rotations(
            [0.0, 0.0], [0.7853981633974483, 0.7853981633974483]
        ).dump()
        with self.assertRaisesRegex(ValueError, "incumbent"):
            check(reseal(d))
