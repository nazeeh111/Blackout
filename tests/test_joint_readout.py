"""Independent quantum and classical checks of the two-string measurement."""

import itertools
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from blackout import Circuit, Lab, Shadows, Update, verify_deployment
from blackout._discord import COIN
from blackout._io import fingerprint
from blackout.audit import check
from blackout.joint import _readout
from blackout.stream import Stream


def study(*, n=2, **opts):
    config = dict(budget=500000, batch=500000, anytime=True, provenance="simulation")
    return Lab.empty(n, source="pair", **(config | opts))


def question(lab):
    return lab.compare({"X0 X1": 0.5, "Z0 Z1": -0.5}, anchors=())


def forged(doc):
    job = doc["batch"]
    job["sha256"] = fingerprint({k: v for k, v in job.items() if k != "sha256"})
    return doc


def dense_single(tag, site):
    gates = {
        "X": np.array([[0, 1], [1, 0]], complex),
        "Y": np.array([[0, -1j], [1j, 0]], complex),
        "Z": np.diag([1, -1]),
        "h": np.array([[1, 1], [1, -1]]) / np.sqrt(2),
    }
    return np.kron(gates[tag], np.eye(2)) if site else np.kron(np.eye(2), gates[tag])


def dense(ctrl):
    u = np.eye(4)
    for op, *args in ctrl.serialize()["ops"]:
        if op == "cx":
            i, j = args
            m = np.eye(4)[:, [k ^ (((k >> i) & 1) << j) for k in range(4)]]
        elif op == "rot":
            name, angle = args
            g = dense_single(name[0], int(name[1:]))
            m = np.cos(angle / 2) * np.eye(4) - 1j * np.sin(angle / 2) * g
        else:
            m = dense_single(op, args[0])
        u = m @ u
    return u


class TestJointReadout(unittest.TestCase):
    def test_all_local_frames_and_both_gate_directions(self):
        for (x, y), (a, b) in itertools.product(itertools.permutations("XYZ", 2), repeat=2):
            words = ((f"{x}0 {a}1", 0.5), (f"{y}0 {b}1", -0.5))
            for pair in [(0, 1), (1, 0)]:
                ctrl, columns = _readout(2, words, (pair,))
                u = dense(ctrl)
                for (left, right), bits in zip([(x, a), (y, b)], columns, strict=True):
                    self.assertEqual(len(bits), 1)
                    measured = u.conj().T @ dense_single("Z", bits[0]) @ u
                    intended = dense_single(left, 0) @ dense_single(right, 1)
                    np.testing.assert_allclose(measured, intended, atol=1e-14, rtol=0)

    def test_unassigned_design_checksum_is_not_a_reserved_job(self):
        lab = study()
        plan = lab.joint(question(lab), gain=0.1, matched=True)
        doc = plan.dump()["batch"]
        self.assertNotIn("token", doc)
        self.assertEqual(doc["sha256"], fingerprint({k: v for k, v in doc.items() if k != "sha256"}))
        ready = lab.start(plan, seed=118)
        self.assertIn("token", ready.dump())
        self.assertNotIn("sha256", ready.dump())
        self.assertNotEqual(doc["sha256"], ready.token)
        self.assertEqual(lab.verify(plan)["execution"], "assigned")

    def test_both_finite_hard_caps_and_information_bounds(self):
        lab = study()
        q = question(lab)
        for gain, local, joint in [(0.2, 307, 37), (0.03, 13786, 254), (0.01, 124109, 763)]:
            plan = lab.joint(q, gain=gain, disagreement=gain)
            report = lab.verify(plan)
            self.assertEqual(report["nominal_fresh_joint_minimum"], joint)
            self.assertEqual(report["nominal_fresh_local_minimum"], local)
            self.assertEqual(report["test"], "terminal")
            self.assertEqual(plan.shots, joint)
            self.assertEqual(plan.local_shots, local)
            info = report["nominal_fresh_information"]
            self.assertLess(info["local_expected_floor"], local)
            self.assertLess(info["joint_expected_floor"], joint)
            self.assertAlmostEqual(
                info["local_expected_floor"] / info["joint_expected_floor"], info["information_ratio"]
            )
        general = lab.joint(q, gain=0.01)
        self.assertGreater(general.shots, general.local_shots)
        self.assertEqual(general.condition, "unrestricted")
        self.assertAlmostEqual(lab.verify(general)["nominal_fresh_information"]["information_ratio"], 1)

    def test_direct_bernstein_and_lower_pair_enumeration(self):
        lab = study()
        plan = lab.joint(question(lab), gain=0.2, disagreement=0.2)
        n = plan.shots
        k = plan.batch.rule.critical
        tie = plan.batch.rule.tie / COIN

        # Direct binomial enumeration, independent of the audit formulas.
        def law(n, m, d):
            return np.array(
                [math.comb(n, j) * ((m + d) / 2) ** j * (1 - m) ** (n - j) for j in range(n + 1)]
            )

        def chance(v):
            return sum(v[k + 1 :]) + tie * v[k]

        self.assertGreaterEqual(chance(law(n, 0.2, 0.2)), 0.9)
        for z in np.linspace(0, 1, 301):
            self.assertLess(chance(law(n, z, 0)), plan.batch.alpha)
        best = 1
        for z in np.linspace(0.09, 0.21, 121):
            p, r = law(n - 1, z, 0), law(n - 1, 0.2, 0.2)
            # Greedily spend the level on the observations with highest
            # likelihood ratio, allowing arbitrary randomization.
            budget = plan.batch.alpha
            power = 0
            for j in np.argsort(-r / p):
                frac = min(budget / p[j], 1.0)
                power += r[j] * frac
                budget -= p[j] * frac
                if budget <= 0:
                    break
            best = min(best, power)
        self.assertLess(best, 0.9)
        self.assertGreater(best, 0.85)

    def test_training_checkpoint_measurement_and_offline_retask(self):
        lab = study(calibration_shots=9)
        update = Update.between("pair", Circuit(2), Circuit(2).h(0).h(1), {"X0 X1": 0.5})
        q = update.select(lab, anchors=()).comparison
        plan = lab.joint(q, gain=0.03, disagreement=0.03)
        batch = lab.start(plan, seed=11)
        self.assertEqual(batch.shots, 254)
        self.assertIn("cx q[0],q[1];", batch.qasm())
        self.assertEqual(lab.start(plan, seed=12).token, batch.token)
        with self.assertRaisesRegex(ValueError, "product basis"):
            _ = batch.basis
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "lab.json"
            lab.save(path)
            obj = Lab.load(path, lab.initial)
            self.assertEqual(obj.pending.token, batch.token)
            run = obj.pending.stream(chunk=100)
            for k in range(3):
                job = run.ask()
                self.assertEqual(job.qasm(), batch.qasm())
                run.resume(job.reply({"00": job.shots - 4, "10": 4}, job=job.token))
                if k == 0:
                    self.assertEqual(run.progress.status, "unresolved")
                    saved = Path(root) / "stream.json"
                    run.save(saved)
                    run = Stream.load(saved, obj.pending)
            result = obj.resume(run.finish())
            self.assertEqual(obj.verify(result)["decision"], "better")
            self.assertEqual(obj.costs["queries"], 3)
            self.assertEqual(obj.costs["additional"], 263)
            self.assertTrue(obj.verify(plan)["test_passed"])
            selection = update.select(obj, anchors=())
            target = selection.export(Path(root) / "deployed")
            self.assertEqual(verify_deployment(target, lab=obj)["selected"], "candidate")
            again = Lab.from_dict(obj.dump(), lab.initial)
            again.verify(result)
            for w, s in [("X0 X1", 254), ("Z0 Z1", 230), ("Y0 Y1", -230)]:
                observation = again.compare({w: 1}, anchors=())
                again.verify(observation)
                self.assertEqual(observation.proof["constraints"][0]["signed"], s)
            hidden = again.compare({"X0": 1}, anchors=())
            self.assertIn("X0", hidden.missing)
            again.verify(hidden)
            self.assertEqual(again.costs, obj.costs)

    def test_erasures_conflicting_signs_and_incomplete_evidence(self):
        for loss, minus, short in [(1, 0, False), (0, 1, False), (0, 0, True)]:
            lab = study()
            plan = lab.joint(question(lab), gain=0.2, disagreement=0.2)
            job = lab.start(plan, seed=1)
            run = job.stream(chunk=25 if short else 37)
            p = run.ask()
            counts = {"00": p.shots - loss - minus - 8, "10": 8, "01": minus}
            run.resume(p.reply(counts, job="observed", lost=loss))
            result = lab.resume(run.finish())
            self.assertFalse(lab.verify(plan)["test_passed"])
            self.assertEqual(lab.costs["measurements"], p.shots)
            lab.verify(result)
        lab = study(provenance="external-unverified")
        plan = lab.joint(question(lab), gain=0.2, disagreement=0.2)
        with self.assertRaisesRegex(ValueError, "simulation"):
            lab.start(plan, seed=100)
        self.assertIsNone(lab.pending)

    def test_measured_disagreement_and_noise_sensitivity(self):
        # XX times ZZ is -YY. A strongly negative YY reading is evidence
        # for agreement. There are no measurements of XX or ZZ in the log.
        log = Shadows.from_qiskit([{"01": 19800, "00": 200}], [[1, 1]], source="noisy", run="archive")
        lab = Lab(log, budget=30000, batch=20000, anytime=True)
        plan = lab.joint(question(lab), gain=0.01)
        self.assertEqual(plan.condition, "measured")
        self.assertGreater(plan.disagreement, 0.01)
        self.assertLess(plan.disagreement, 0.02)
        self.assertLess(plan.shots, plan.local_shots)
        lab.verify(plan)
        fake = plan.dump()
        fake["disagreement"] = 0.01
        with self.assertRaisesRegex(ValueError, "unmeasured"):
            check(fake)
        lab = study(tv=0.001)
        plan = lab.joint(question(lab), gain=0.01, disagreement=0.01)
        self.assertGreater(plan.shots, 763)
        lab.verify(plan)
        lab = study(tv=0.003)
        self.assertIsNone(lab.joint(question(lab), gain=0.01, disagreement=0.01))

    def test_sequential_prefix_and_wide_wire_matching(self):
        lab = study(n=129)
        a = "Y0 Z3 Z4 X7 Y8 Y127"
        b = "Z0 X4 X7 X8 X110 X127 Y128"
        q = lab.compare({a: -0.25, b: -0.25}, anchors=())
        plan = lab.joint(q, pairs=[(8, 127), (4, 0)], gain=0.05, disagreement=0.1, sequential=True)
        self.assertEqual(lab.verify(plan)["entanglers_per_copy"], 2)
        job = lab.start(plan)
        stream = job.stream(chunk=15)
        piece = stream.ask()
        left, right = job.columns
        mask = (1 << next(iter(set(left) - set(right)))) | (1 << next(iter(set(right) - set(left))))
        receipt = piece.reply({format(mask, "0129b"): piece.shots}, job="a")
        status = stream.resume(receipt)
        self.assertEqual(status.status, "better")
        self.assertIsNone(stream.ask())
        result = lab.resume(stream.finish())
        self.assertEqual(lab.verify(result)["decision"], "better")
        self.assertLess(lab.costs["total"], plan.shots)
        before = lab.ledger
        with self.assertRaises(ValueError):
            lab.start(plan)
        self.assertEqual(before, lab.ledger)

    def test_reject_unknown_menu_and_layout(self):
        lab = study(allowed=[[0, 0], [2, 2]])
        with self.assertRaisesRegex(ValueError, "menu"):
            lab.joint(question(lab), gain=0.2)
        lab = study()
        q = question(lab)
        for pairing in [[], [(0, 0)], [(1, 0), (0, 1)]]:
            with self.assertRaises(ValueError):
                lab.joint(q, gain=0.2, pairs=pairing)
        for row in [{"X0": 0.5, "Z1": -0.5}, {"X0 X1": 0.5, "Z0": -0.5}, {"X0 X1": 0.2, "Z0 Z1": 0.4}]:
            self.assertIsNone(lab.joint(lab.compare(row), gain=0.2))
        poor = study(budget=30)
        plan = poor.joint(question(poor), gain=0.2, disagreement=0.2)
        self.assertFalse(poor.verify(plan)["affordable"])
        with self.assertRaisesRegex(ValueError, "budget"):
            poor.start(plan)

    def test_rate_free_validation_handles_both_tails_and_losses(self):
        for positive in (True, False):
            lab = study()
            q = question(lab)
            offer = lab.joint(q, gain=0.01, adaptive=True)
            self.assertEqual(lab.verify(offer)["test"], "adaptive")
            self.assertEqual(offer.condition, "unrestricted")
            ticket = lab.start(offer)
            run = ticket.stream(chunk=1000)
            while part := run.ask():
                # 5% nonzero outcomes. A rare-only test sees negatives here.
                plus = 30 if positive else 25
                self.assertEqual(part.shots, 1000)
                run.resume(
                    part.reply({"00": 475, "11": 475, "10": plus, "01": 50 - plus}, job=part.token)
                )
            self.assertEqual(run.progress.status, "better" if positive else "below_target")
            self.assertLess(run.progress.attempts, offer.shots)
            result = lab.resume(run.finish())
            lab.verify(result)
            saved = Lab.from_dict(lab.dump(), lab.initial)
            self.assertEqual(saved.verify(offer)["test_passed"], positive)
            if not positive:
                self.assertLess(result.upper, 0.01)
            forged = result.dump()
            forged["proof"]["contract"]["batches"][0]["ceiling"] = -0.8
            with self.assertRaisesRegex(ValueError, "joint evidence"):
                check(forged)
            self.assertEqual(ticket.bounds([0, 0, 0, 0], 200, 200), (-1.0, 1.0))

    def test_adaptive_payment_cannot_be_spent_twice(self):
        lab = study()
        plan = lab.joint(question(lab), gain=0.1, adaptive=True)
        for key, num in [("target", 0.15), ("guard", 0.0125)]:
            doc = plan.dump()
            doc["batch"]["adaptive"][key] = num
            with self.assertRaises(ValueError):
                check(forged(doc))
        other = lab.joint(question(lab), gain=0.1, miss=0.001, adaptive=True)
        self.assertLess(other.batch.adaptive.guard, 0.001)
        lab.verify(other)

    def test_unassigned_quote_never_calls_a_backend_and_pending_intent_is_checked(self):
        for sequential in (True, False):
            lab = study(budget=0)
            plan = lab.joint(question(lab), gain=0.2, disagreement=0.2, sequential=sequential)
            with self.assertRaisesRegex(ValueError, "Start the joint test"):
                plan.batch.collect(lambda job: self.fail("unpaid acquisition"))
            ready = study()
            plan = ready.joint(question(ready), gain=0.2, disagreement=0.2, sequential=sequential)
            ready.start(plan)
            for field in ("terms", "threshold"):
                doc = ready.dump()
                job = doc["pending"]
                if field == "threshold":
                    job[field] = 1e-10
                else:
                    for term in job[field]:
                        term[1] = -term[1]
                job["token"] = fingerprint({k: v for k, v in job.items() if k != "token"})
                doc["sha256"] = fingerprint({k: v for k, v in doc.items() if k != "sha256"})
                with self.assertRaisesRegex(ValueError, "pending question"):
                    Lab.from_dict(doc, ready.initial)

    def test_price_is_rechecked_before_using_restored_joint_shots(self):
        lab = study()
        price = lab.joint(question(lab), gain=0.2, matched=True)
        ticket = lab.start(price, seed=1)
        doc = lab.dump()
        saved = doc["pending"]
        saved["shots"] += 1
        saved["token"] = fingerprint({k: v for k, v in saved.items() if k != "token"})
        doc["sha256"] = fingerprint({k: v for k, v in doc.items() if k != "sha256"})
        with self.assertRaisesRegex(ValueError, "expected experiment"):
            Lab.from_dict(doc, lab.initial)
        obj = Lab.from_dict(lab.dump(), lab.initial, expected=price)
        self.assertEqual(obj.pending.token, ticket.token)

    def test_long_sparse_prefix_has_no_fixed_mean_subtraction(self):
        from dataclasses import replace

        lab = study(alpha=0.03125014078159486)
        plan = lab.joint(question(lab), gain=0.2, disagreement=0.2, sequential=True)
        batch = replace(lab.start(plan), shots=10**7, stake=0.999999)
        value = batch.bounds([10**7 - 7, 7, 0, 0], 10**7, 0)[0]
        self.assertGreater(value, 0)
        self.assertLess(value, 1e-12)

    def test_grant_does_not_depend_on_signed_zero_or_wrong_axis(self):
        # This gain is for increasing even-parity probability, Z to X.
        zero = np.array([1, 0, 0, 0])
        plus = np.full(4, 0.5)
        op = (
            dense_single("X", 0) @ dense_single("X", 1) - dense_single("Z", 0) @ dense_single("Z", 1)
        ) / 2
        self.assertAlmostEqual((zero @ op @ zero).real, -0.5)
        self.assertAlmostEqual((plus @ op @ plus).real, 0.5)

    def test_reject_tampered_proof_even_with_new_hash(self):
        lab = study()
        plan = lab.joint(question(lab), gain=0.2, disagreement=0.2)

        def falsify(changer):
            doc = deepcopy(plan.dump())
            changer(doc)
            with self.assertRaises((ValueError, ArithmeticError)):
                check(forged(doc))

        falsify(lambda d: d["batch"]["circuit"]["ops"].pop())
        falsify(lambda d: d["batch"].update(columns=[[1], [0]]))
        falsify(lambda d: d["batch"]["rule"].update(left=1, right=2))
        falsify(lambda d: d["batch"]["rule"].update(tie=COIN))
        falsify(lambda d: d["batch"]["rule"].update(tie=1))
        falsify(lambda d: d["local"].update(shots=306))
        falsify(lambda d: d.update(predecessor=[4, 1 << 41]))
        job = lab.start(plan, seed=35)
        result = lab.resume(job.reply({"10": 8, "00": 29}, job="fake"))
        doc = result.dump()
        doc["proof"]["contract"]["batches"][0]["cells"] = [28, 9, 0, 0]
        with self.assertRaisesRegex(ValueError, "marginal"):
            check(doc)
