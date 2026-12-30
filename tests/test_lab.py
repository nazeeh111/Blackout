import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from blackout._confidence import oscillation_price, parity_interval, score_interval
from blackout.lab import Lab
from blackout.propagation import Change
from blackout.shadows import Shadows


def zz(n=2000):
    return Shadows.from_qiskit(
        [{"00": n // 2, "11": n // 2}],
        [[2, 2]],
        run="reference",
        source="device",
        provenance="simulation",
    )


class TestLab(unittest.TestCase):
    def test_closure_or_no_point(self):
        lab = Lab(zz())
        result = lab.compare({"X0 X1": 1, "I": -0.5})
        self.assertEqual(result.status, "unresolved")
        self.assertFalse(result.direct)
        self.assertAlmostEqual(result.lower, -1.5, places=6)
        self.assertAlmostEqual(result.upper, 0.5, places=6)
        self.assertIsNone(lab.ask(result))
        second = Shadows.from_qiskit(
            [{"01": 1000, "10": 1000}], [[1, 1]], source="device", run="second", provenance="simulation"
        )
        log = zz().append(second)
        lab = Lab(log, budget=1000)
        result = lab.compare({"X0 X1": 1, "I": -0.5})
        self.assertEqual(result.status, "better")
        self.assertLessEqual(result.lower, 0.5)
        self.assertGreater(result.lower, 0.43)
        self.assertEqual(result.missing, ("X0 X1",))
        self.assertIsNone(lab.ask(result))
        self.assertEqual(lab.costs["total"], 4000)
        self.assertEqual(lab.compare({"X0 X1": 1, "I": -0.5}, anchors=[]).status, "unresolved")

    def test_indirect_experiment(self):
        # Direct XX is physically unavailable. ZZ + YY can still settle XX.
        lab = Lab(zz(), batch=512, budget=1000, calibration_shots=21, allowed=[(1, 1), (2, 2)])
        result = lab.compare(Change(-0.60, ("X0 X1",), [1]))
        offer = lab.plan(result)
        self.assertEqual(offer.batch.basis, (1, 1))
        self.assertIn("rx(", offer.batch.qasm())
        self.assertLess(offer.guaranteed_width, 0.4)
        self.assertIsNotNone(offer.gap)
        self.assertLess(offer.gap, 0.005)
        ticket = lab.ask(result)
        self.assertEqual(offer.batch, ticket)
        with self.assertRaisesRegex(ValueError, "pending"):
            lab.ask(lab.compare({"Z0 Z1": 1}))
        old = lab.dump()
        with tempfile.TemporaryDirectory() as tmp:
            path = lab.save(Path(tmp) / "lab.json")
            with self.assertRaisesRegex(ValueError, "different"):
                Lab.load(path, zz(1900))
            lab = Lab.load(path, zz())
            self.assertEqual(lab.ask(), ticket)
            with self.assertRaisesRegex(ValueError, "scheduled"):
                ticket.reply({"10": 500}, job="qpu")
            reply = ticket.reply({"01": 255, "10": 257}, job="cpu")
            for field, value in [
                ("counts", {"00": 513}),
                ("source", "x"),
                ("job", "reference"),
                ("token", "stale"),
                ("lost", 1),
            ]:
                bad = deepcopy(reply)
                bad[field] = value
                with self.assertRaises(ValueError):
                    lab.resume(bad)
                self.assertEqual(lab.dump(), old)
            new = lab.resume(reply)
            self.assertEqual(new.status, "better")
            self.assertLessEqual(new.upper - new.lower, offer.guaranteed_width + 1.0e-7)
            self.assertEqual(new.costs["total"], 2533)
            self.assertEqual(new.costs["acquisitions"], 1)
            self.assertFalse(new.direct)
            with self.assertRaises(ValueError):
                lab.resume(reply)
            lab.save(path, replace=True)
            lab = Lab.load(path, zz())
            self.assertEqual(lab.inspect().status, "better")
            result = lab.compare({"Y0 Y1": -1})
            self.assertEqual(result.status, "better")
            self.assertTrue(result.direct)
            self.assertIsNone(lab.ask(result))
            self.assertEqual(lab.costs["additional"], 533)

    def test_switch_and_refuse_conflict(self):
        labels = Shadows.from_qiskit(
            [{"00": 4000}, {"00": 4000}, {"00": 4000}],
            [[0, 0], [1, 1], [2, 2]],
            source="impossible",
            run="all",
        )
        lab = Lab(labels, budget=500)
        conflict = lab.compare({"X0 X1": 1}, anchors=["Z0 Z1"])
        self.assertEqual(conflict.status, "conflict")
        self.assertIsNone(lab.ask(conflict))
        self.assertEqual(lab.costs["additional"], 0)

    def test_empty_loss_tamper_and_automatic_resume(self):
        lab = Lab.empty(
            1, source="new", budget=202, batch=100, calibration_shots=1, provenance="simulation"
        )
        result = lab.compare({"Y0": 1})
        self.assertEqual(result.status, "unresolved")
        calls = []

        def acquire(job):
            calls.append(job.token)
            return job.reply(
                {} if len(calls) == 1 else {"0": 100},
                lost=100 if len(calls) == 1 else 0,
                job=f"job-{len(calls)}",
            )

        with tempfile.TemporaryDirectory() as d:
            checkpoint = Path(d) / "state"
            done = lab.run(result, acquire, checkpoint=checkpoint)
            self.assertEqual(done.status, "better")
            self.assertEqual(lab.costs["total"], 202)
            self.assertEqual(lab.costs["rows_with_loss"], 100)
            self.assertEqual(len(set(calls)), 2)
            restored = Lab.load(checkpoint, lab.initial)
            self.assertEqual(restored.inspect().status, "better")
            self.assertIsNone(restored.ask())
            with self.assertRaisesRegex(ValueError, "stale"):
                lab.ask(result)
            checkpoint.write_text(checkpoint.read_text().replace('"lost": 100', '"lost": 1'))
            with self.assertRaisesRegex(ValueError, "Changed"):
                Lab.load(checkpoint, lab.initial)

    def test_score_worst_case_bound_for_every_histogram(self):
        # Exact enumeration of all two-bin returns on a small forecast.
        lab = Lab.empty(1, source="s", budget=32, batch=32, steps=48)
        first = lab.compare({"X0": 1.3, "I": 0.35})
        plan = lab.plan(first)
        for ones in range(33):
            trial = Lab.empty(1, source="s", budget=32, batch=32, steps=48)
            ticket = trial.ask(first)
            answer = trial.resume(ticket.reply({"0": 32 - ones, "1": ones}, job="a"))
            self.assertLessEqual(answer.upper - answer.lower, plan.guaranteed_width + 1.0e-7)

    def test_noisy_sign_disagreement(self):
        for v, expected in [(0.0, "better"), (0.07, "unresolved")]:
            lab = Lab.empty(1, source="s", budget=4096, batch=4096, tv=v)
            first = lab.compare({"Y0": 1, "I": -0.9})
            ticket = lab.ask(first)
            r = lab.resume(ticket.reply({"0": 4096}, job="j"))
            self.assertEqual(r.status, expected)
            self.assertEqual(r.costs["total"], 4096)
        lab = Lab(zz(), budget=0)
        self.assertEqual(lab.compare(Change(1, (), [], 0.1)).status, "better")
        self.assertEqual(lab.compare(Change(0, ("X0 X1", "X1 X0"), [0.1, -0.1])).status, "unresolved")


class TestConfidence(unittest.TestCase):
    def test_score_radius(self):
        for n in [20, 99, 1024, 1000000]:
            for tv, lost in [(0.0, 0), (0.01, 4)]:
                for x in np.linspace(-0.7, 0.5, 27):
                    lo, hi = score_interval(x * (n - lost), n, lost, -0.7, 0.5, 0.01, tv)
                    self.assertLessEqual(lo, x + 1.0e-8)
                    self.assertGreaterEqual(hi, x - 1.0e-8)
                    self.assertLessEqual(hi - lo, 1.2 * oscillation_price(0.01, n, tv, lost) + 1.0e-10)

    def test_time_uniform_stopping(self):
        # Exact boundary crossing probability up to time 250. No Monte Carlo.
        for p in [0.01, 0.5, 0.9, 0.999]:
            mass = np.array([1.0])
            for n in range(1, 251):
                mass = np.convolve(mass, [1 - p, p])
                for k in np.flatnonzero(mass):
                    lo, hi = parity_interval(1, 1, n, 2 * int(k) - n, 0, 0.0, 0.2)
                    if not lo <= 2 * p - 1 <= hi:
                        mass[k] = 0
            self.assertLess(1 - mass.sum(), 0.2 / 6)
