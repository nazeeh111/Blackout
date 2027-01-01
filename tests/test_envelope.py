"""Exercise hidden signs, joint planning, one-sided evidence and durable fallback."""

import itertools
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from blackout import Circuit, Lab, Shadows, Update, Validation
from blackout._io import fingerprint
from blackout.audit import check
from blackout.trial import PowerJob, Trial


def setup(*, eta=0.01, flip=False, cal=0, axes=(0, 2, 1), q=2):
    x, z, y = axes
    plus = {"000": 3, "011": 3, "100": 9, "111": 9}
    minus = {s: 12 - k for s, k in plus.items()}
    log = Shadows.from_qiskit(
        [minus if flip else plus] * 2,
        [(x, x, q), (z, z, q)],
        source="probe",
        run="ab",
        provenance="simulation",
    )
    lab = Lab(log, anytime=True, budget=1_000_000, batch=1_000_000, calibration_shots=cal)
    model = Circuit(3)
    getattr(model, "xyz"[y])(0)
    getattr(model, "xyz"[(q + 1) % 3])(2)
    a, b, c = ["XYZ"[i] for i in axes]
    update = Update.between(
        "probe",
        Circuit(3),
        model,
        {f"{a}0 {a}1": 0.25, f"{b}0 {b}1": -0.25, f"{c}0 {c}1 {'XYZ'[q]}2": eta / 2},
    )
    return lab, update.select(lab, anchors=()).comparison


def matrix(terms):
    pauli = dict(
        I=np.eye(2), X=np.array([[0, 1], [1, 0]]), Y=np.array([[0, -1j], [1j, 0]]), Z=np.diag([1, -1])
    )
    result = np.zeros((8, 8), dtype=complex)
    for word, x in terms:
        labels = {int(w[1:]): w[0] for w in word.split()}
        p = 1
        for j in range(3):
            p = np.kron(pauli[labels.get(j, "I")], p)
        result += x * p
    return result


class TestEnvelope(unittest.TestCase):
    def test_all_axis_relabelings_and_exact_operator(self):
        for axes in itertools.permutations(range(3)):
            for q in range(3):
                with self.subTest(axes=axes, q=q):
                    lab, c = setup(eta=0.04, axes=axes, q=q)
                    offer = lab.envelope(c, shots=1024)
                    self.assertEqual(offer.batch.basis, (axes[0], axes[0], q))
                    self.assertGreater(offer.estimated_growth, 0.01)
                    self.assertEqual(check(offer.dump())["outcomes"], 4)
                    remaining = matrix(c.question.terms) - matrix(offer.batch.terms)
                    values = np.linalg.eigvalsh(remaining)
                    low, high = offer.batch.stopping
                    self.assertLessEqual(low, values.min())
                    self.assertGreaterEqual(high, values.max())
                    self.assertAlmostEqual(low, -0.5)

    def test_joint_pilot_consistency(self):
        # A third-wire marginal estimated from both settings cannot be
        # added to the matched joint counts from only one setting.
        log = Shadows.from_qiskit(
            [{"000": 14, "100": 10}, {"001": 20, "101": 4}], [(0, 0, 1), (1, 1, 1)], source="p", run="A"
        )
        study = Lab(log, anytime=True, budget=2048)
        c = study.compare({"X0 X1": -0.5, "Y0 Y1": -0.5, "Z0 Z1 Y2": 0.04}, anchors=())
        offer = study.envelope(c)
        self.assertEqual(offer.batch.basis, (1, 1, 1))
        self.assertGreater(offer.batch.stake, 0.99)
        self.assertGreater(offer.estimated_growth, 0.02)
        study.verify(offer)

    def test_charge_and_renew_after_interruption(self):
        lab, q = setup(cal=5)
        test = lab.validation(q, gain=0.005, seed=28)
        seen = []

        def acquire(job):
            seen.append(job.token)
            if len(seen) == 3:
                raise InterruptedError()
            self.assertEqual(job.basis, (0, 0, 2))
            self.assertEqual(job.shots, 64)
            return job.reply({"000": 8, "011": 8, "100": 24, "111": 24}, job=job.token)

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "test.json"
            with self.assertRaises(InterruptedError):
                test.run(acquire, checkpoint=path)
            test = Validation.load(path, lab.initial)
            self.assertIsNotNone(test.ask().stake)
            result = test.run(acquire, checkpoint=path)
            self.assertEqual(test.status, "better")
            self.assertEqual(test.lab.verify(result)["decision"], "better")
            self.assertEqual(len(seen), 15)
            self.assertEqual(len(set(seen)), 14)
            self.assertEqual(test.lab.costs["total"], 48 + 896 + 5)
            self.assertEqual(test.lab.costs["queries"], 14)
            self.assertEqual(test.lab.verify(test.proofs[0])["history_through"], 0)
            restored = Validation.load(path, lab.initial)
            replay = restored.run(lambda _: self.fail("no more jobs"), checkpoint=path)
            self.assertEqual(replay.dump(), result.dump())
            restored.lab.verify(replay)
            with self.assertRaises(ValueError):
                Validation.load(path, setup(flip=True)[0].initial)

    def test_one_sided_bet_includes_loss_and_tv(self):
        from dataclasses import replace

        from blackout.experiment import Return

        lab = Lab.empty(1, source="s", anytime=True, budget=25, batch=25, tv=0.2)
        q = lab.compare({"Z0": 1})
        e = lab.envelope(q)
        ticket = lab.start(replace(e, batch=replace(e.batch, stake=0.5)))
        for lost in (0, 1):
            data = ticket.reply({"0": 25 - lost}, lost=lost, job="only")
            record = Return(ticket, data)
            self.assertEqual(record.interval[0] > 0, not lost)
            self.assertEqual(record.interval[1], 1)
        lab.verify(lab.resume(data))

    def test_reverse_contract_cannot_move_after_selection(self):
        lab, q = setup(flip=True)
        v = lab.validation(q, gain=0.005, chunk=64)
        for name, value in (
            ("gain", 0.001),
            ("lab", Lab.empty(1, source="other")),
            ("chunk", 8),
            ("question", None),
            ("seed", 0),
            ("miss", 0.4),
        ):
            with self.subTest(name=name), self.assertRaises(AttributeError):
                setattr(v, name, value)
        self.assertEqual(v._reverse.margin, -0.005)

    def test_reverse_does_not_call_a_small_gain_harmful(self):
        lab, q = setup(flip=True)
        test = lab.validation(q, gain=0.005, seed=31)

        def acquire(job):
            self.assertEqual(job.basis, (2, 2, 2))
            return job.reply({"000": 24, "011": 24, "100": 8, "111": 8}, job=job.token)

        test.run(acquire)
        status, reason = test.decision()
        self.assertEqual(status, "below_target")
        lab.verify(reason)
        self.assertLess(lab.costs["additional"], 1500)

    def test_reject_forged_floor_and_bets(self):
        lab, c = setup()
        offer = lab.envelope(c, shots=2048)
        for defect in ("shift", "price", "sign"):
            doc = offer.dump()
            r = doc["batch"]
            if defect == "shift":
                r["stopping"][0] += 0.0001
            elif defect == "sign":
                r["terms"][-1][1] *= -1
            else:
                r["alpha"] *= 2
            r["token"] = fingerprint({k: v for k, v in r.items() if k != "token"})
            with self.subTest(defect=defect), self.assertRaises(ValueError):
                check(doc)
        ticket = lab.start(offer)
        self.assertEqual(ticket, lab.start(offer))
        done = lab.resume(ticket.reply({"000": 256, "011": 256, "100": 768, "111": 768}, job="r"))
        lab.verify(done)
        for side in (0, 1):
            forged = deepcopy(done.dump())
            row = next(v for v in forged["proof"]["constraints"] if v["kind"] == "score")
            row["bets"][side] = 1
            with self.assertRaises(ValueError):
                check(forged)

    def test_no_diagonal_shortcut_across_noncommuting_axes(self):
        lab = Lab.empty(1, source="s", budget=4000, anytime=True)
        c = lab.compare({"X0": 0.7, "Y0": 0.3})
        with self.assertRaisesRegex(ValueError, "commuting"):
            lab.envelope(c)
        self.assertIsInstance(lab.validation(c, gain=0.2).ask(), Trial)

    def test_terminal_validation_after_unsuccessful_shortcut(self):
        log = Shadows([[0]] * 6, [[2]] * 6, source="s", run="pilot", provenance="simulation")
        lab = Lab(log, anytime=True, budget=5000, batch=5000)
        c = lab.compare({"Z0": 1.0})
        case = lab.validation(c, gain=0.25, early=64, chunk=64, seed=333)
        calls = []

        def backend(job):
            calls.append(job.token)
            if isinstance(job, PowerJob):
                if len(calls) == 2:
                    raise InterruptedError()
                return job.reply(
                    {"0": job.shots * 3 // 4, "1": job.shots - job.shots * 3 // 4}, job=job.token
                )
            return job.reply({"0": 32, "1": 32}, job=job.token)

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "validation.json"
            with self.assertRaises(InterruptedError):
                case.run(backend, checkpoint=path)
            case = Validation.load(path, log)
            result = case.run(backend, checkpoint=path)
            self.assertEqual(len(calls), 3)
            self.assertEqual(calls[1], calls[2])
            self.assertEqual(case.status, "better")
            self.assertEqual(case.lab.verify(result)["history_through"], 2)
            self.assertEqual(len(case.proofs), 2)
            for doc in case.proofs:
                case.lab.verify(doc)
            self.assertIsNone(Validation.load(path, log).ask())

    def test_screen_has_conditional_power_only(self):
        lab, q = setup()
        price = lab.screen(q, gain=0.005)
        self.assertEqual(price.omitted, ("Z0 Z1",))
        self.assertEqual(price.shots, 3788)
        self.assertEqual(lab.verify(price)["power_for"], "worst omitted signs")
        forged = price.dump()
        forged["status"] = "sufficient"
        with self.assertRaises(ValueError):
            check(forged)
        with self.assertRaises(ValueError):
            lab.screen(q, gain=0.005, omit=["X0 X1", "X0 X1"])
        self.assertIsNone(lab.screen(q, gain=0.005, omit=[]))
