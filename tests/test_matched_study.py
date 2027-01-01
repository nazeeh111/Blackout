"""Guard the paired-cohort aggregate accounting and provisional prices."""

import copy
import json
import unittest

from scripts import check_matched as checks


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((checks.ROOT / "results/matched.json").read_text())
        cls.prices = json.loads((checks.ROOT / "results/paired-replay.json").read_text())

    def test_false_savings_cannot_hide_in_averages(self):
        checks.summaries(self.data)
        for method, setting in [
            ("choice", dict(calls=1, calibration=16)),
            ("choice", dict(joint=1, measurements=2049, entanglers=1)),
            ("choice", dict(pilot_plus=0)),
            ("choice", dict(ceiling=1.0)),
            ("choice", dict(entanglers=0)),
            ("sequential", dict(calls=2, measurements=2048)),
            ("fixed", dict(measurements=124108)),
            ("fixed", dict(status="better", selected=False)),
        ]:
            trial = self.data["records"][0]
            with self.subTest(method=method, change=setting), self.assertRaises(ValueError):
                checks.bill({**trial["methods"][method], **setting}, method, trial["tv"])
        with self.assertRaises(ValueError):
            checks.summaries(dict(self.data, records=self.data["records"][:-1]))

    def test_replay_is_not_a_fresh_approval(self):
        checks.replay(self.prices)
        for k, v in [
            ("selected", "local"),
            ("tv", 0.0025),
            ("source", "unrelated"),
            ("calibration_added", 32),
            ("external_attempts", 0),
        ]:
            data = copy.deepcopy(self.prices)
            data["cases"][0][k] = v
            with self.subTest(field=k), self.assertRaises(ValueError):
                checks.replay(data)

    def test_audit_agreement_has_zero_noise_in_the_difference(self):
        data = copy.deepcopy(self.data)
        for record in data["records"]:
            record["methods"]["sequential"] = record["methods"]["choice"]
        result = checks.paired_audit(data)
        self.assertEqual(result["sequential"]["conditional_interval"], [0.0, 0.0])
        self.assertGreater(result["fixed"]["disagreements"], 0)

    def test_unbanded_check_against_outcome_enumeration(self):
        # Binomial recurrence in the standalone study check is distinct
        # from the integer certificates used by the deployed planner.
        import math

        for tv in (0.0, 0.0005):
            for r in (0.02, 0.1, 0.5):
                p = (0.01 - 2 * tv - (2 * tv + 1e-8)) / (r + 2 * tv + 1e-8)
                c = (r + 2 * tv + 1e-8) / (1 + 2 * tv + 1e-8)
                trial = (1 + p) / 2
                power = 0.0
                for k in range(1, 30):
                    budget = 0.0125 - 2.0**-38
                    mass = math.comb(29, k) * c**k * (1 - c) ** (29 - k)
                    for j in range(k, -1, -1):
                        weight = math.comb(k, j) * 0.5**k
                        prob = min(1.0, budget / weight)
                        power += mass * prob * math.comb(k, j) * trial**j * (1 - trial) ** (k - j)
                        budget -= weight * prob
                        if budget <= 0:
                            break
                self.assertAlmostEqual(checks.check_power(29, r, tv), power, places=12)
