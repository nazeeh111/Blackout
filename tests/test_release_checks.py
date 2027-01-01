"""Decision-changing edge cases from pre-release independent reviews."""

import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from blackout import Lab, Parities, ParityLog, Shadows
from blackout._confidence import oscillation_price, parity_interval
from blackout.audit import UnverifiedExclusion, check
from blackout.memory import MemorySource
from blackout.stream import Stream


class TestIndependentChecks(unittest.TestCase):
    def test_no_duplicate_physical_parity(self):
        lab = Lab.empty(2, source="test", budget=1000)
        batch = lab.ask(lab.compare({"Z0 Z1": 1.0}))
        doc = lab.resume(batch.reply({"00": 500, "01": 500}, job="one")).dump()
        check(doc)
        for alias in ("Z1 Z0", "Z0  Z1", "Z0 Z1 ", "Z0 Z1"):
            altered = deepcopy(doc)
            rows = altered["proof"]["constraints"]
            bogus = dict(rows[-1], word=alias, signed=220)
            bogus["lower"], bogus["upper"] = parity_interval(2, 2, 1000, 220, 0, 0.0, 0.05 / 4)
            rows.insert(len(rows) - 1, bogus)
            with self.assertRaises(ValueError):
                check(altered)

    def test_tv_slack_cannot_price_an_extra_shot(self):
        n = 127
        lab = Lab.empty(n, source="chain", budget=1500)
        q = lab.compare({f"Z{j} Z{j + 1}": 1 / (n - 1) for j in range(n - 1)})
        plan = lab.minimum(q, 0.35)
        self.assertEqual(check(plan.dump())["status"], "minimum")
        k = oscillation_price(0.0125, 331, 0.0)
        d = plan.dump()
        for items in d["predecessor"]["alternatives"]:
            t = k + 1.9e-8
            items[0].update(states=[[t], [-t]], inner=2 * t / (n - 1))
        d["target"] = 2 * k + 1.5e-8
        with self.assertRaises(UnverifiedExclusion):
            check(d)

    def test_tangent_rivals_cannot_certify_insufficiency(self):
        lab = Lab(ParityLog("fragile", 1, (Parities("all", "X0", 10**9, 0),)), budget=1)
        c = lab.compare({"Z0": 1.0}, anchors=("X0",))
        d = lab.minimum(c, 0.0006).dump()
        b = d["comparison"]
        w = b["proof"]["witness"]
        self.assertLess(2 * math.sqrt(1 - b["proof"]["constraints"][0]["lower"] ** 2), d["target"])
        w.update(coefficients=[[0.0], [0.0]], bounds=[-1.000001, 1.000001])
        b.update(lower=-1.000001, upper=1.000001, status="unresolved")
        x, z = b["proof"]["words"].index("X0"), b["proof"]["words"].index("Z0")
        center = [0.0] * 3
        center[x] = 1.0
        b["proof"]["center"] = center
        w["states"] = [[0.0] * 3 for _ in range(2)]
        for i, row in enumerate(w["states"]):
            row[x] = 1.0 - 5.4e-8
            row[z] = 0.000325 * (-1) ** i
        w["inner"] = b["inner_width"] = 0.00065
        d.update(predecessor={"no_information": True}, excluded=1, status="insufficient")
        with self.assertRaises(UnverifiedExclusion):
            check(d)

    def test_no_cross_model_or_cross_menu_reservation(self):
        q = {"Z0": 1.0, "Z1": 1.0}
        log = Shadows.from_qiskit([{"00": 1, "01": 1, "10": 1, "11": 1}], [[2, 2]], source="s", run="r")
        labs = [Lab(log, max_rank=k, budget=2000) for k in (1, 2)]
        for a, b in [labs, labs[::-1]]:
            plan = a.minimum(a.compare(q, anchors=()), 1.0)
            prior = b.dump()
            with self.assertRaisesRegex(ValueError, "Reprice"):
                b.reserve(plan)
            self.assertEqual(b.dump(), prior)
        a = Lab.empty(2, source="c", budget=2048, anytime=True, allowed=[(2, 0)])
        b = Lab.empty(2, source="c", budget=2048, anytime=True, allowed=[(2, 0), (2, 2)])
        p = a.minimum(a.compare(q, anchors=()), 2.5)
        other = b.minimum(b.compare(q, anchors=()), 2.5)
        self.assertGreater(p.shots, other.shots)
        with self.assertRaisesRegex(ValueError, "menu"):
            b.reserve(p)
        self.assertEqual(b.reserve(other).token, other.forecast.batch.token)

    def test_manual_closure_and_intact_pilot(self):
        lab = Lab(
            Shadows.from_qiskit([{"0": 100}], [[2]], source="one", run="pilot"),
            budget=4096,
            batch=4096,
            anytime=True,
        )
        t = lab.ask(lab.compare({"Z0": 1.0, "I": -0.85}))
        s = t.stream()
        s.resume(s.ask().reply({"0": 64}, job="a"))
        with tempfile.TemporaryDirectory() as tmp:
            path = s.save(Path(tmp) / "part.json")
            self.assertIsNotNone(Stream.load(path, t).ask())
            receipt = s.finish()
            self.assertEqual(receipt, s.finish())
            s.save(path, replace=True)
            closed = Stream.load(path, t)
            self.assertIsNone(closed.ask())
            self.assertEqual(closed.run(lambda _: self.fail("reopened a committed job")), receipt)
        result = lab.resume(receipt).dump()
        self.assertEqual(check(result)["decision"], "better")
        bad = deepcopy(result)
        bad["proof"]["contract"]["archive_lost"] = 100
        bad["costs"]["rows_with_loss"] = 100
        with self.assertRaisesRegex(ValueError, "intact"):
            check(bad)
        bad = deepcopy(result)
        bad["proof"]["contract"]["batches"][0]["parity"] = "Z0"
        with self.assertRaisesRegex(ValueError, "aggregate"):
            check(bad)

    def test_alignment_cannot_amplify_display_tolerance(self):
        bias = parity_interval(1, 1, 1000, 1000, 0, 0.0, 0.05 / 4)[0]
        log = ParityLog("s", 1, (Parities("job", "Z0", 1000, 0),), bias_bound=bias)
        d = Lab(log).align({"Z0": 1e8}, empirical=True).dump()
        self.assertEqual(check(d)["worst_gain"], 0.0)
        d["comparison"]["proof"]["constraints"][0]["lower"] = 5e-10
        d.update(optimum=0.10000000000000002, worst_gain=0.1)
        with self.assertRaisesRegex(ValueError, "endpoints"):
            check(d)

    def test_no_inconsistent_sensor_totals(self):
        def study(i):
            counts = {}
            for a in range(2):
                for b in range(2):
                    plus = 12500 + 1250 * (-1) ** i + 8125 * (-1) ** (a if i == 0 else b)
                    counts[f"0{b}{a}"] = plus
                    counts[f"1{b}{a}"] = 25000 - plus
            log = Shadows.from_qiskit([counts], [[2] * 3], source="s", run="shared")
            return Lab(log).random_access(angles=[[0.0], [0.0]]).dump()

        first, second = study(0), study(1)
        check(first)
        check(second)
        second["comparisons"][1]["ledger"] = first["references"]["ledger"]
        first["comparisons"][1] = second["comparisons"][1]
        with self.assertRaisesRegex(ValueError, "shared parity"):
            check(first)

    def test_frozen_tiny_weights(self):
        s = MemorySource(2)
        lab = Lab(s.archive(2048), max_rank=2)
        result = lab.random_access(weights=[1e100, 1e-100])
        fixed = result.retest(lab)
        self.assertEqual(result.weights, fixed.weights)
        check(fixed.dump())
