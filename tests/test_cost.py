"""Independent checks of conditional mean-cost certificates and their scope."""

import math
import tempfile
import unittest
from copy import deepcopy

import numpy as np

from blackout import Change, IncompleteSchedule, Lab, Parities, ParityLog
from blackout._io import fingerprint
from blackout.audit import check


def pair(rate=None, **options):
    cfg = dict(budget=1000000, batch=1000000, anytime=True, **options)
    if rate is None:
        lab = Lab.empty(2, source="schedule", **cfg)
    else:
        n = 8192
        k = round(n * rate)
        lab = Lab(ParityLog("scheduled", 2, [Parities("YY", "Y0 Y1", k, n - k)]), **cfg)
    q = lab.compare({"X0 X1": 0.5, "Z0 Z1": -0.5}, anchors=())
    return lab, q


class TestCost(unittest.TestCase):
    def test_commitment_gate_crossover_and_archive_limit(self):
        lab, q = pair()
        plan = lab.joint(q, gain=0.01, adaptive=True)
        bid = plan.schedule(chunk=512, overhead=8, entangler=1, disagreement=0.01)
        report = lab.verify(bid)
        self.assertTrue(report["local_comparison"])
        self.assertEqual(report["signal"]["mean_copies_upper"], 2560)
        self.assertEqual(report["signal"]["mean_additional_cost_upper"], 5160)
        self.assertEqual(report["signal"]["fresh_local_mean_floor"], 72398)
        self.assertEqual(report["null"]["fresh_local_mean_floor"], 44156)
        self.assertTrue(report["signal"]["lower_cost_established"])
        self.assertTrue(report["null"]["lower_cost_established"])
        self.assertGreater(report["additional_worst_cost"], 620000)
        high = plan.schedule(entangler=1, disagreement=1)
        self.assertFalse(lab.verify(high)["signal"]["lower_cost_established"])
        archive, q = pair(0.01)
        learned = archive.joint(q, gain=0.01, adaptive=True)
        report = archive.verify(learned.schedule())
        self.assertEqual(report["prior_cost"], 8192)
        self.assertIsNone(report["signal"]["fresh_local_mean_floor"])
        self.assertIsNone(report["signal"]["lower_cost_established"])

    def test_one_reservation_and_no_double_billing(self):
        lab, q = pair(calibration_shots=12)
        plan = lab.joint(q, gain=0.1, adaptive=True)
        s = plan.schedule(chunk=32, entangler=0.5, overhead=3)
        with self.assertRaisesRegex(ValueError, "Start"):
            s.collect(plan.batch, lambda _: self.fail("no assignment"))
        issued = lab.start(plan)
        jobs = []

        def acquire(item):
            jobs.append(item)
            return item.reply({"10": item.shots}, job=item.token)

        doc = lab.resume(s.collect(issued, acquire))
        self.assertEqual(jobs[0].calibration_shots, 12)
        self.assertTrue(all(j.shots <= 32 for j in jobs))
        self.assertEqual(sum(j.cost for j in jobs), lab.costs["total"])
        lab.verify(doc)
        report = lab.verify(s)
        self.assertEqual(report["execution"], "completed")
        charge = report["signal"]
        self.assertEqual(
            charge["mean_additional_cost_upper"],
            12 + charge["mean_copies_upper"] * 1.5 + 3 * charge["mean_jobs_upper"],
        )

    def test_check_witness_without_tuning(self):
        lab, q = pair()
        plan = lab.joint(q, gain=0.01, adaptive=True)
        base = plan.schedule(disagreement=0.05, chunk=512).dump()
        for side in ("signal", "null"):
            self.assertIsNotNone(base[side])
            for change in ({"prefix": 0}, {"exponent": 0.001}, {"account": 100}, {"jobs": 1}):
                doc = deepcopy(base)
                doc[side].update(change)
                with self.assertRaises(ValueError):
                    check(doc)
        with self.assertRaises(ValueError):
            plan.schedule(disagreement=0.001)
        with self.assertRaises(ValueError):
            plan.schedule(overhead=-1)

    def test_duration_by_explicit_survival_sum(self):
        lab, q = pair(tv=0.001)
        plan = lab.joint(q, gain=0.05, adaptive=True)
        for rate in (0.05, 0.12, 0.7):
            bid = plan.schedule(disagreement=rate, chunk=64)
            stats = lab.verify(bid)
            for j, side in enumerate(("signal", "null")):
                line = getattr(bid, side)
                if line is None:
                    continue
                t, _, _, _, level = plan.batch._accounts[j][line.account]
                b = (0 if j else 0.05) - 0.002
                a = (-0.05 if j else 0) + 0.002
                m = rate + 0.001
                # Sum the actual finite sequence of upper bounds, not the
                # checker's geometric extension to infinitely many blocks.
                w = np.array([(m - b) / 2, 1 - m, (m + b) / 2])
                z = np.array([-1.0, 0.0, 1.0])
                moment = w @ (((1 + t * z) / (1 + t * a)) ** (-line.exponent))
                jobs = math.ceil(plan.shots / 64)
                expectation = sum(
                    min(1.0, (math.exp(1e-6) / level) ** line.exponent * moment ** (64 * k))
                    for k in range(jobs)
                )
                self.assertLessEqual(expectation, stats[side]["mean_jobs_upper"])

    def test_approximation_changes_harm_to_below_target(self):
        lab, _ = pair()
        change = Change(0, ("X0 X1", "Z0 Z1"), [0.5, -0.5], 0.05)
        offer = lab.joint(lab.compare(change), gain=0.2, adaptive=True)
        run = lab.start(offer).stream(chunk=200)
        job = run.ask()
        status = run.resume(job.reply({"00": 200}, job="bell"))
        self.assertGreater(status.upper, 0.05)
        self.assertEqual(status.status, "below_target")
        self.assertIsNone(run.ask())
        lab.verify(lab.resume(run.finish()))

    def test_manual_close_cannot_masquerade_as_scheduled_success(self):
        lab, q = pair()
        offer = lab.joint(q, gain=0.2, adaptive=True)
        ticket = lab.start(offer)
        purchase = offer.schedule(chunk=1)
        with tempfile.TemporaryDirectory() as root:
            reply = ticket.collect(
                lambda p: p.reply({"00": 1}, job=p.token), chunk=1, directory=root, stop=lambda _: True
            )
            with self.assertRaises(IncompleteSchedule) as raised:
                purchase.collect(
                    ticket, lambda _: self.fail("closed request issued twice"), directory=root
                )
            self.assertEqual(raised.exception.receipt, reply)
            lab.verify(lab.resume(raised.exception.receipt))
            audit = lab.verify(purchase)
            self.assertEqual(audit["execution"], "manual stop")
            self.assertEqual(audit["schedule_adherence"], "manual stop")
            self.assertFalse(audit["test_passed"])

    def test_unplanned_grouping_is_visible(self):
        lab, q = pair()
        plan = lab.joint(q, gain=0.2, adaptive=True)
        ticket = lab.start(plan)
        lab.resume(ticket.reply({"10": ticket.shots}, job="single"))
        check1 = lab.verify(plan.schedule(chunk=32))
        self.assertEqual(check1["schedule_adherence"], "different chunks")
        self.assertTrue(check1["full_return"])
        self.assertEqual(
            lab.verify(plan.schedule(chunk=ticket.shots))["schedule_adherence"], "followed"
        )

    def test_unrepresentable_or_changed_payment_fails_before_acquisition(self):
        lab, q = pair()
        offer = lab.joint(q, gain=0.2, adaptive=True)
        for payment in (5e-324, 0.00001):
            doc = offer.dump()
            ticket = doc["batch"]
            ticket["adaptive"]["guard"] = payment
            ticket["sha256"] = fingerprint({k: v for k, v in ticket.items() if k != "sha256"})
            with self.assertRaises(ValueError):
                check(doc)

    def test_terminal_rule_cannot_borrow_early_savings(self):
        lab, q = pair()
        plan = lab.joint(q, gain=0.03, disagreement=0.03)
        cost = plan.schedule(chunk=100, overhead=8)
        summary = lab.verify(cost)
        self.assertEqual(summary["signal"]["mean_additional_cost_upper"], 254 + 24)
        fake = cost.dump()
        fake["signal"] = dict(jobs=1, account=0, exponent=0.4, prefix=0)
        with self.assertRaisesRegex(ValueError, "full cost"):
            check(fake)
