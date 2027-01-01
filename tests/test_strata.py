"""Heterogeneous conditional means, phase recovery and raw replay."""

import itertools
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from blackout import Lab, Validation
from blackout._io import fingerprint, write
from blackout.audit import check
from blackout.strata import Strata, _information, limits
from blackout.trial import Trial


def study(**kwargs):
    opts = dict(source="probe", budget=4000, batch=3000, anytime=True, provenance="simulation")
    lab = Lab.empty(1, **(opts | kwargs))
    return lab, lab.compare({"X0": 0.68, "Z0": -0.32})


class TestStratified(unittest.TestCase):
    def test_equal_kl_design_and_supporting_normal(self):
        p = np.array([0.99, 0.07, 0.72])
        w = np.array([0.52, 0.35, 0.13])
        a = 0.55
        ratios, v = _information(p, w, a)
        q = 0.5 * (1 + v)
        self.assertAlmostEqual(w @ q, a, places=9)
        losses = p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
        self.assertLess(np.ptp(losses), 1.0e-9)
        self.assertLess(np.ptp(ratios * (p - q) / (2 * q * (1 - q) * w)), 1.0e-8)
        rng = np.random.default_rng(339)
        for _ in range(100):
            r = rng.uniform(0.001, 0.999, 3)
            if w @ r <= a:
                d = p * np.log(p / r) + (1 - p) * np.log((1 - p) / (1 - r))
                self.assertGreaterEqual(d @ ratios, losses[0] - 1e-9)

    def test_conditional_product_even_with_biased_arm_assignment(self):
        # Enumerate all response histories for a whole two-arm block.
        # Each next sign probability can change within its TV allowance
        # as a function of the previous outcome.
        lab, q = study(tv=0.025)
        batch = lab.stratify(q, gain=0.3, shots=4, block=4).batch
        arms = [i for i, n in enumerate(batch.allocation) for _ in range(n)]
        signed = np.array([0.26, -0.39])
        target = np.array([0.68, 0.32]) @ signed
        for s, (center, t, pairs) in zip([1, -1], batch.factors, strict=True):
            total = 0.0
            for history in itertools.product((-1, 1), repeat=4):
                p = w = 1.0
                for j, (arm, v) in enumerate(zip(arms, history, strict=True)):
                    delta = 0.025 * (history[j - 1] if j else -1)
                    p *= 0.5 + 0.5 * v * (signed[arm] + 2 * delta)
                    w *= math.exp(pairs[arm][int(s * v > 0)])
                total += p * w
            self.assertLessEqual(total, (1 + t * (s * target + 2 * lab.tv - center)) ** 4 + 1e-12)

    def test_assignment_cost_recovery_and_later_reuse(self):
        lab, q = study(calibration_shots=5)
        offer = lab.stratify(q, gain=0.3, shots=1024, block=64)
        self.assertEqual(lab.verify(offer)["cost_ceiling"], 1184)
        t = lab.start(offer)
        self.assertEqual(t, Strata.from_dict(t.dump(), 1))
        with self.assertRaises(ValueError):
            t.reply([t.jobs()[0].reply({"0": t.allocation[0]}, job="partial")])
        seen = []

        def acquire(job):
            seen.append(job.token)
            if len(seen) == 2:
                raise InterruptedError
            self.assertIn("measure", job.qasm())
            return job.reply({str(int(job.basis[0] == 2)): job.shots}, job=job.token)

        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(InterruptedError):
                t.collect(acquire, directory=temp)
            lab = Lab.from_dict(lab.dump(), lab.initial)
            reply = lab.pending.collect(acquire, directory=temp)
            self.assertEqual(len(seen), 3)
            self.assertEqual(seen[1], seen[2])
            result = lab.resume(reply)
        self.assertEqual(lab.verify(result)["decision"], "better")
        self.assertEqual(lab.costs["queries"], 2)
        self.assertEqual(lab.costs["total"], 74)
        self.assertEqual(lab.costs["calibration"], 10)
        self.assertEqual(Lab.from_dict(lab.dump(), lab.initial).ledger, lab.ledger)
        for name in ("X0", "Z0", "Y0"):
            c = lab.compare({name: 1}, anchors=())
            lab.verify(c)
            self.assertEqual(c.direct, name != "Y0")
        self.assertEqual(lab.verify(offer)["history_through"], 0)

    def test_reject_unaccounted_jobs_beyond_the_stop(self):
        lab, q = study()
        ticket = lab.start(lab.stratify(q, gain=0.3, shots=1024, block=64))

        def receive(job):
            return job.reply({str(int(job.basis[0] == 2)): job.shots}, job=job.token)

        with tempfile.TemporaryDirectory() as tmp:
            reply = ticket.collect(receive, directory=tmp)
            self.assertEqual(len(reply["parts"]), 2)
            extra = ticket.jobs(1)[0]
            write(Path(tmp) / ticket.token / f"{extra.index}.json", receive(extra))
            with self.assertRaisesRegex(ValueError, "stopping point"):
                ticket.collect(lambda job: self.fail("unexpected hardware callback"), directory=tmp)

    def test_losses_never_pay_for_a_positive_or_negative_claim(self):
        lab, q = study(tv=0.01)
        offer = lab.stratify(q, gain=0.25, shots=384, block=64)
        t = lab.start(offer)
        reply = t.collect(lambda job: job.reply({}, lost=job.shots, job=job.token))
        c = lab.resume(reply)
        self.assertEqual(lab.costs["rows_with_loss"], t.shots)
        self.assertEqual(lab.verify(c)["decision"], "unresolved")
        self.assertTrue(c.lower <= -0.99 and c.upper >= 0.99 or c.lower < -0.7 and c.upper > 0.7)
        proof = c.dump()
        for key in ("floor", "cap", "calibration", "totals"):
            changed = deepcopy(proof)
            batch = changed["proof"]["contract"]["batches"][0]
            if key == "floor":
                batch["floor"][0] = 1.0
            elif key == "totals":
                batch["totals"][0][1] = 1
            else:
                batch[key] += 1
            with self.subTest(item=key), self.assertRaises(ValueError):
                check(changed)
        for key in ("allocation", "stakes", "stop", "bases"):
            changed = offer.dump()
            b = changed["batch"]
            if key == "allocation":
                b[key][0] = 0
            elif key == "bases":
                b[key][0] = [1]
            else:
                b[key][0] = -1.0
            b["token"] = fingerprint({k: v for k, v in b.items() if k != "token"})
            with self.subTest(item=key), self.assertRaises(ValueError):
                check(changed)

    def test_anytime_false_decision_bound_by_enumeration(self):
        lab, q = study()
        t = lab.stratify(q, gain=0.38, shots=16, block=4).batch
        # The ideal source has zero expectations for both words. Tail
        # crossings are counted once at their first complete block.
        a, b = t.allocation
        live = {(0, 0): 1.0}
        wrong = 0.0
        for blocks in range(1, 5):
            next_live = {}
            for (x, y), mass in live.items():
                for i, j in itertools.product(range(a + 1), range(b + 1)):
                    k = (x + 2 * i - a, y + 2 * j - b)
                    weight = mass * math.comb(a, i) * math.comb(b, j) / 16
                    if limits(t, blocks, [(0, k[0]), (0, k[1])])[0] > 0:
                        wrong += weight
                    else:
                        next_live[k] = next_live.get(k, 0) + weight
            live = next_live
        self.assertAlmostEqual(wrong + sum(live.values()), 1.0)
        self.assertLessEqual(wrong, t.alpha / 2)

    def test_neyman_selection_and_portable_validation_checkpoint(self):
        lab, q = study()
        for fn in (lab.stratify, lab.validation):
            with self.assertRaisesRegex(ValueError, "allocation"):
                fn(q, gain=0.3, allocation="tuned-later")
        for mode in ("information", "neyman"):
            lab, q = study()
            run = lab.validation(q, gain=0.3, balanced=200, block=100, allocation=mode, seed=307)
            if mode == "information":
                self.assertNotIn("allocation", run.dump())
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "study.json"
                run.save(path)
                again = Validation.load(path, lab.initial)
                self.assertEqual(again.allocation, mode)
                planned = run.ask()
                self.assertIsInstance(planned, Strata)
                self.assertEqual(planned.dump(), again.ask().dump())
                if mode == "neyman":
                    self.assertEqual(sorted(planned.allocation), [32, 68])
                again.save(path, replace=True)
                self.assertEqual(Validation.load(path, lab.initial).ask().token, planned.token)

    def test_two_stage_recovery_preserves_fixed_experiment(self):
        lab, q = study(budget=2000, batch=1500)
        run = lab.validation(q, gain=0.3, balanced=64, block=64, seed=201)
        self.assertIsInstance(run.ask(), Strata)
        calls = []

        def collect(job):
            calls.append(job.token)
            if len(calls) == 3:
                raise InterruptedError()
            return job.reply({"0": job.shots // 2, "1": job.shots - job.shots // 2}, job=job.token)

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "session.json"
            with self.assertRaises(InterruptedError):
                run.run(collect, checkpoint=path)
            run = Validation.load(path, lab.initial)
            self.assertIsInstance(run.ask(), Trial)
            answer = run.run(collect, checkpoint=path)
            self.assertEqual(calls[2], calls[3])
            self.assertEqual(run.lab.costs["acquisitions"], 2)
            self.assertEqual(Validation.load(path, lab.initial).inspect().dump(), answer.dump())
            run.lab.verify(answer)
            for doc in run.proofs:
                run.lab.verify(doc)
