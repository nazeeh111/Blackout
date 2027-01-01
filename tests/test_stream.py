import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from blackout import Lab
from blackout._betting import _lower
from blackout.audit import check
from blackout.experiment import Batch


def study(n=12, *, budget=5000, batch=1024, tv=0.0, calibration=7):
    lab = Lab.empty(
        n,
        source="stream-test",
        provenance="simulation",
        budget=budget,
        batch=batch,
        anytime=True,
        tv=tv,
        calibration_shots=calibration,
        max_rank=1,
    )
    question = lab.compare({**{f"Z{i}": 1 / n for i in range(n)}, "I": 0.03})
    return lab, question


def cancel(piece):
    n = len(piece.basis) // 2
    return piece.reply(
        {"01" * n: piece.shots // 2, "10" * n: piece.shots - piece.shots // 2}, job=piece.token
    )


class TestStream(unittest.TestCase):
    def test_measure_covariance_not_just_marginals(self):
        a, q = study()
        b, p = study()
        left = a.ask(q)
        right = b.ask(p)
        self.assertEqual(left, right)

        def common(piece):
            return piece.reply({"0" * 12: 32, "1" * 12: 32}, job=piece.token)

        good = a.resume(left.collect(cancel, chunk=64))
        bad = b.resume(right.collect(common, chunk=64))
        self.assertEqual(good.status, "better")
        self.assertEqual(bad.status, "unresolved")
        self.assertEqual(a.costs["queries"], 4)
        self.assertEqual(a.costs["total"], 263)
        self.assertEqual(b.costs["total"], 1031)
        self.assertLess(good.upper - good.lower, bad.upper - bad.lower)
        self.assertEqual(check(good.dump())["decision"], "better")
        check(bad.dump())
        # Identical parity totals would also be possible with common-mode
        # noise at this prefix. Substituting those patterns voids the bets.
        attack = good.dump()
        row = attack["proof"]["constraints"][0]
        row["patterns"] = [["0" * 12, 128], ["1" * 12, 128]]
        with self.assertRaisesRegex(ValueError, "sequential"):
            check(attack)

    def test_capped_full_coverage_and_price(self):
        lab, q = study(10, batch=1800, tv=0.007)
        plan = lab.minimum(q, 0.25)
        self.assertEqual(plan.status, "minimum")
        self.assertEqual(check(plan.dump())["shots"], plan.shots)
        batch = lab.reserve(plan)
        self.assertAlmostEqual(batch.fixed_alpha, batch.alpha / 2)
        self.assertEqual(Batch.from_dict(batch.dump(), 10), batch)
        report = lab.resume(
            batch.reply(
                {"0" * 10: batch.shots // 2, "1" * 10: batch.shots - batch.shots // 2}, job="full"
            )
        )
        self.assertLessEqual(report.upper - report.lower, 0.25)
        check(report.dump())
        early, q = study(10, batch=256, tv=0.02)
        b = early.ask(q)
        stream = b.stream(chunk=100)
        stream.resume(stream.ask().reply({}, job="all-lost", lost=100))
        result = early.resume(stream.finish())
        self.assertEqual(result.status, "unresolved")
        self.assertGreaterEqual(result.upper - result.lower, 2)
        self.assertEqual(early.costs["rows_with_loss"], 100)
        self.assertEqual(early.costs["total"], 107)
        check(result.dump())

    def test_crash_after_execution_does_not_double_charge(self):
        lab, q = study()
        ticket = lab.ask(q)
        jobs = {}
        calls = []

        def receive(piece):
            calls.append(piece.token)
            if piece.token not in jobs:
                jobs[piece.token] = cancel(piece)
                if len(jobs) == 2:
                    raise TimeoutError("disconnect")
            return jobs[piece.token]

        with tempfile.TemporaryDirectory() as root:
            path = lab.save(Path(root) / "lab.json")
            with self.assertRaises(TimeoutError):
                ticket.collect(receive, chunk=64, directory=root)
            lab = Lab.load(path, lab.initial)
            replay = lab.ask()
            with self.assertRaisesRegex(ValueError, "chunk"):
                replay.collect(receive, chunk=128, directory=root)
            reply = replay.collect(receive, directory=root)
            self.assertEqual(replay.collect(receive, directory=root), reply)
            self.assertEqual(len(calls), 5)
            self.assertEqual(calls[1], calls[2])
            self.assertEqual(len(jobs), 4)
            for mode in ("reorder", "duplicate", "omission", "swapped", "unpaid loss"):
                bad = deepcopy(reply)
                a = bad["parts"]
                if mode == "reorder":
                    a.reverse()
                elif mode == "duplicate":
                    a[2]["job"] = a[0]["job"]
                elif mode == "omission":
                    del a[0]
                elif mode == "swapped":
                    a[1]["source"] = "foreign"
                else:
                    bad["lost"] = 3
                with self.assertRaises(ValueError):
                    lab.resume(bad)
                self.assertEqual(lab.pending, ticket)
            good = lab.resume(reply)
            check(good.dump())
            self.assertEqual(lab.costs["total"], 263)
            other = Lab.from_dict(lab.dump(), lab.initial)
            self.assertEqual(other.inspect().dump(), good.dump())
            with self.assertRaisesRegex(ValueError, "twice"):
                next_ticket = other.ask(other.compare({"X0": 1.0}))
                other.resume(next_ticket.reply({"0" * 12: next_ticket.shots}, job=calls[0]))

    def test_precision_only_and_loss_model(self):
        lab, q = study(4, batch=1024)
        ticket = lab.ask(q)
        piece = ticket.stream(chunk=64, width=0.02)
        info = piece.resume(piece.ask().reply({"0000": 64}, job="a"))
        self.assertEqual(info.status, "better")
        self.assertIsNotNone(piece.ask())
        self.assertEqual(piece.ask().calibration_shots, 0)
        self.assertEqual(info.cost, 71)
        p = piece.ask()
        piece.resume(p.reply({"0000": 60}, lost=4, job="b"))
        result = lab.resume(piece.finish())
        self.assertEqual(result.costs["measurements"], 128)
        self.assertLess(result.lower, 1.03 - 2 * 4 / 128)
        check(result.dump())
        altered = result.dump()
        altered["proof"]["constraints"][0]["attempts"] = 1024
        with self.assertRaises(ValueError):
            check(altered)

    def test_fixed_mode_never_admits_prefix(self):
        lab = Lab.empty(1, source="f", budget=700)
        ticket = lab.ask(lab.compare({"Z0": 1}))
        self.assertNotIn("stopping", ticket.dump())
        self.assertNotIn("anytime", lab.dump()["config"])
        with self.assertRaisesRegex(ValueError, "anytime"):
            ticket.stream()
        with self.assertRaises(ValueError):
            ticket.reply({"1": 20}, job="truncated")
        other, q = study(1, batch=700)
        job = other.ask(q)
        ans = job.reply_parity(700, 0, job="p")
        check(other.resume(ans).dump())

    def test_cutoffs_optional_stopping_by_path_count(self):
        # Sum the exact Bernoulli masses hitting a one-sided test over
        # any prefix. The mixture has size at most 1/threshold.
        p = 0.4
        levels = np.array([0.0, 1.0])
        surviving = np.array([1.0])
        for n in range(1, 21):
            alive = np.convolve(surviving, [1 - p, p])
            for k in range(n + 1):
                times = np.array([n - k, k])
                if _lower(levels[times > 0], times[times > 0], 20.0) > p:
                    alive[k] = 0
            surviving = alive
        rejected = 1 - surviving.sum()
        self.assertGreater(rejected, 0.001)
        self.assertLessEqual(rejected, 0.05)
