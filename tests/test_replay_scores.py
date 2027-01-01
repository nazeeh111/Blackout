"""An untouched measurement block can validate more than one direction."""

import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from blackout import Circuit, Lab, Shadows, Update
from blackout._io import fingerprint
from blackout.audit import check
from blackout.memory import MemorySource
from blackout.replay import Lock, _weights


class TestReplayScores(unittest.TestCase):
    def test_one_pilot_two_tasks_restart_and_unseen_angle(self):
        cpu = MemorySource(8)
        log = cpu.archive(1024)
        seen = []

        def choose(s):
            seen.append(s.initial.n)
            return s.random_access().comparisons

        lab = Lab.replay(log, pilot=256, select=choose, max_rank=2)
        self.assertEqual(seen, [256])
        self.assertEqual(lab.costs["total"], 1024)
        self.assertEqual(lab.costs["acquisitions"], 0)
        self.assertEqual(len(lab.readings), 2)
        model = lab.random_access()
        original = Lab(log, max_rank=2).random_access()
        self.assertGreater(model.decide().trained[0], original.decide().trained[0])
        self.assertLess(model.decide().trained[0], np.mean(cpu.performance(model)))
        self.assertEqual(check(model.dump())["decision"], model.decide().status)
        # A later model is chosen from the full archive. The old score
        # is retained along with a separately bounded residual.
        new = lab.random_access(angles=(np.array(model.angles) + 0.03).tolist())
        self.assertTrue(any(row["kind"] == "locked" for row in new.comparisons[0].proof["constraints"]))
        check(new.dump())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = lab.save(root / "lab.json")
            loaded = Lab.load(path, log)
            self.assertEqual(loaded.ledger, lab.ledger)
            self.assertEqual(loaded.random_access().dump(), model.dump())
            certificate = new.save(root / "proof.json")
            standalone = Path(__file__).resolve().parents[1] / "src/blackout/audit.py"
            report = subprocess.check_output(
                [sys.executable, "-ISB", str(standalone), str(certificate)], text=True
            )
            self.assertEqual(json.loads(report)["checked"], "random access")
            self.assertNotIn("rows", json.loads(path.read_text())["lock"])

    def test_irregular_coverage_and_source_mismatch(self):
        def balanced(n):
            return {f"{j:03b}": n // 8 + int(j < n % 8) for j in range(8)}

        log = Shadows.from_qiskit(
            [balanced(100)], [[0, 0, 0]], source="chip", run="a", calibration_shots=13
        )
        tail = Shadows.from_qiskit(
            [balanced(611), balanced(289)],
            [[2, 2, 2], [2, 0, 2]],
            source="chip",
            run="b",
            calibration_shots=21,
        )
        pilot = Lab(log, budget=2000)
        target = {"Z0": 0.4, "Z0 Z2": 0.7, "X0 Z2": 0.5}
        lock = pilot.lock(target, shots=tail.n)
        self.assertEqual(lock.dump()["shots"], 900)
        with tempfile.TemporaryDirectory() as temp:
            p = lock.save(Path(temp) / "commit.json")
            restored = Lock.load(p, pilot)
            lab = restored.open(tail)
            self.assertEqual(lab.readings[0].missing, ("X0 Z2",))
            self.assertEqual(lab.costs["total"], 1034)
            self.assertEqual(lab.costs["calibration"], 34)
            c = lab.compare(target, anchors=())
            self.assertIn("X0 Z2", c.missing)
            self.assertGreaterEqual(c.upper - c.lower, 1.0)
            check(c.dump())
            with self.assertRaises(ValueError):
                Lab.replay(tail, pilot=80, select=lambda p: target)
            with self.assertRaises(ValueError):
                lab.lock(target, shots=tail.n)
            with self.assertRaises(ValueError):
                Lock.load(p, Lab(tail))
        with self.assertRaises(ValueError):
            pilot.lock(target, shots=log.n).open(log)
        with self.assertRaises(ValueError):
            lock.open(log)
        with self.assertRaises(ValueError):
            lock.open(Shadows(tail.bits, tail.bases, source="other", run="q"))
        with self.assertRaises(ValueError):
            lock.open(Shadows(tail.bits, tail.bases, source="chip", run="q", schedule="adaptive"))

    def test_lock_binds_pilot_metadata_and_training_contract(self):
        def pilot(**metadata):
            values = dict(source="s", run="A", calibration_shots=2, bias_bound=0.02)
            return Shadows([[0], [-1], [1], [0]], [[2]] * 4, **(values | metadata))

        head = pilot()
        contract = Lab(head, anytime=True, budget=1024)
        locked = contract.lock({"Z0": 1.0}, shots=512)
        with tempfile.TemporaryDirectory() as tmp:
            path = locked.save(Path(tmp) / "plan.json")
            self.assertEqual(Lock.load(path, contract).dump(), locked.dump())
            for changed in (
                dict(run="B"),
                dict(calibration_shots=3),
                dict(bias_bound=0.0),
                dict(ordered=False),
                dict(provenance="simulation"),
            ):
                with self.subTest(change=changed), self.assertRaises(ValueError):
                    Lock.load(path, Lab(pilot(**changed), anytime=True, budget=1024))
            for changed in (
                dict(budget=2048),
                dict(tv=0.45),
                dict(allowed=[(2,)]),
                dict(anytime=False),
            ):
                with self.subTest(change=changed), self.assertRaises(ValueError):
                    Lock.load(path, Lab(head, **(dict(anytime=True, budget=1024) | changed)))

        # Appending can legitimately change all three merged metadata fields.
        tail = Shadows.from_qiskit(
            [{"0": 500, "1": 12}], [[2]], source="s", run="B", bias_bound=0.03, calibration_shots=8
        )
        lab = locked.open(tail)
        self.assertEqual(lab.costs["calibration"], 10)
        self.assertEqual(lab.costs["rows_with_loss"], 1)
        self.assertEqual(lab.initial.bias_bound, 0.03)
        check(lab.compare({"Z0": 1.0}).dump())
        self.assertEqual(Lab.from_dict(lab.dump(), lab.initial).ledger, lab.ledger)
        with self.assertRaises(ValueError):
            Lab(head.append(Shadows([[1]], [[2]], source="s", run="A")))

    def test_chronological_split_across_two_origins_and_zero_pilot(self):
        a = Shadows([[0]] * 120, [[2]] * 120, source="s", run="A")
        b = Shadows([[1]] * 300, [[2]] * 300, source="s", run="B")
        merged = a.append(b)
        lab = Lab.replay(merged, pilot=200, select=lambda _: {"Z0": 1})
        self.assertEqual(lab.readings[0].active, 220)
        self.assertEqual(Lab.from_dict(lab.dump(), merged).ledger, lab.ledger)
        zero = Lab.empty(1, source="s").lock({"Z0": 1}, shots=a.n).open(a)
        check(zero.compare({"Z0": 1}).dump())
        with self.assertRaises(ValueError):
            Lab(a).lock({"Z0": 1e-275}, shots=1000)

    def test_lost_correlated_and_adversarial(self):
        n = 2048
        bits = np.array([[0, 1], [1, 0]] * (n // 2))
        terms = {"Z0": 0.5, "Z1": 0.5, "Z0 Z1": 0.1}

        def held(x):
            log = Shadows(x, np.full((n, 2), 2), source="s", run="r")
            return Lab.replay(log, pilot=256, select=lambda _: terms)

        paired = held(bits)
        common = held(np.repeat(bits[:, :1], 2, axis=1))
        erased = held(np.full_like(bits, -1))
        a, b = paired.readings[0].interval
        x, y = common.readings[0].interval
        self.assertLess(b - a, (y - x) / 3)
        self.assertTrue(a <= -0.1 <= b)
        self.assertEqual(erased.readings[0].interval, (-1.1, 1.1))
        check(erased.compare(terms).dump())
        for lab in (paired, common):
            doc = lab.compare(terms).dump()
            check(doc)
            for defect in ("overspend", "terms", "force", "erase", "prior", "relation"):
                forged = deepcopy(doc)
                rec = forged["proof"]["contract"]["lock"]
                if defect == "overspend":
                    rec["rows"][0][3] += 1
                elif defect == "terms":
                    rec["plan"]["targets"][0][0][1] *= 2
                elif defect == "force":
                    rec["cutoffs"][0][0] = 2.0
                elif defect == "erase":
                    rec["rows"][0][1] = "3"
                elif defect == "prior":
                    rec["prior"][0][3] += 2
                else:
                    rec["rows"][0][2] = format(int(rec["rows"][0][2], 16) ^ 4, "x")
                with self.subTest(defect=defect), self.assertRaises(ValueError):
                    check(forged)

    def test_future_requests_retain_fixed_payment(self):
        n = 700
        # The source is |++0> in increasing wire order.
        bits = np.column_stack([np.arange(n) % 2, np.arange(n) // 2 % 2, np.zeros(n, dtype=int)])
        log = Shadows(bits, np.full((n, 3), 2), source="s", run="r")
        lab = Lab.replay(
            log, pilot=100, select=lambda p: {"Z2": 0.5}, budget=2000, batch=1600, anytime=True
        )
        before = lab.compare({"X0": 0.5, "X1": 0.5})
        plan = lab.minimum(before, 0.24)
        check(plan.dump())
        ticket = lab.reserve(plan)
        self.assertEqual(ticket.alpha, 0.05 / 8)
        answer = ticket.collect(lambda r: r.reply({"000": r.shots}, job=r.token))
        result = lab.resume(answer)
        check(result.dump())
        self.assertEqual(result.status, "better")
        self.assertEqual(Lab.from_dict(lab.dump(), log).ledger, lab.ledger)

    def test_reject_inconsistent_axes(self):
        log = Shadows(np.zeros((700, 3), dtype=int), np.full((700, 3), 2), source="s", run="r")
        lab = Lab.replay(log, pilot=100, select=lambda p: {"Z2": 0.5}, budget=2000, batch=1600)
        ticket = lab.ask(lab.compare({"X0": 0.5, "X1": 0.5}))
        result = lab.resume(ticket.reply({"000": ticket.shots}, job="impossible"))
        self.assertIn(result.status, ("unchecked", "conflict"))
        self.assertIsNone(lab.ask(result))

    def test_architecture_and_zero_support(self):
        n = 1024
        src = Shadows(
            np.zeros((n, 1), dtype=int), np.full((n, 1), 2), source="A", run="fixed", bias_bound=0.03
        )
        update = Update.between("A", Circuit(1), Circuit(1).x(0), "Z0")
        lab = Lab.replay(src, pilot=100, select=lambda _: [update, {"X0": 1.0}])
        self.assertTrue(update.select(lab).accepted)
        self.assertEqual(lab.readings[1].active, 0)
        self.assertEqual(lab.readings[1].missing, ("X0",))
        self.assertLess(lab.readings[0].interval[0], 1.95)
        check(lab.compare({"X0": 1.0}, anchors=()).dump())
        check(update.select(lab).comparison.dump())
        with self.assertRaises(ValueError):
            Lab.replay(src, pilot=100, select=lambda s: Lab(src).compare({"Z0": 1.0}))

    def test_late_data_cannot_select_the_earlier_holdout(self):
        log = Shadows([[0]] * 75, [[2]] * 75, source="s", run="r")
        early, late = log.split(25)
        self.assertTrue(early.append(late).ordered)
        plan = Lab(early).lock({"Z0": 1}, shots=late.n)
        good = plan.open(late)
        good.verify(good.compare({"Z0": 1}))
        with self.assertRaisesRegex(ValueError, "reverse"):
            late.append(early)
        with self.assertRaisesRegex(ValueError, "reverse"):
            Lab(late).lock({"Z0": 1}, shots=early.n).open(early)
        # Even a correctly hashed but misordered input cannot be restored.
        reversed_log = Shadows(log.bits, log.bases, source="s", run="r")
        reversed_log._origins = late._origins + early._origins
        with self.assertRaises(ValueError):
            Lab.replay(reversed_log, pilot=50, select=lambda _: {"Z0": 1})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reverse.npz"
            reversed_log.save(path)
            with self.assertRaises(ValueError):
                Shadows.load(path)

    def test_pilot_assignments_obey_joint_signs_even_with_recomputed_hashes(self):
        head = Shadows([[0, 0]], [[2, 2]], source="s", run="head")
        tail = Shadows([[0, 0]] * 64, [[0, 0]] * 64, source="s", run="tail")
        study = Lab(head).lock({"Z0": 1.0, "Z1": 1.0, "Z0 Z1": 1.0}, shots=64).open(tail)
        doc = study.compare({"X0": 1.0}, anchors=()).dump()
        check(doc)
        rec = doc["proof"]["contract"]["lock"]
        rec["prior"][0][2] = "4"
        plan = rec["plan"]
        plan["totals"] = fingerprint(rec["prior"])
        plan["token"] = fingerprint({k: v for k, v in plan.items() if k != "token"})
        with self.assertRaisesRegex(ValueError, "contradictory"):
            check(doc)

    def test_rescale_after_dropping_unseen_axes(self):
        pilot = Lab.empty(1, source="s")
        tail = Shadows([[0]] * 725 + [[-1]] * 275, [[2]] * 1000, source="s", run="tail")
        with self.assertRaisesRegex(ValueError, "retained"):
            pilot.lock({"X0": 1, "Z0": 1e-323}, shots=1000).open(tail)
        ordinary = pilot.lock({"X0": 1, "Z0": 1.0}, shots=1000).open(tail)
        q = ordinary.compare({"Z0": 1.0}, anchors=(), margin=0.47)
        self.assertEqual(q.status, "unresolved")
        bad = q.dump()
        plan = bad["proof"]["contract"]["lock"]["plan"]
        plan["targets"][0][1][1] = 1e-323
        plan["token"] = fingerprint({k: v for k, v in plan.items() if k != "token"})
        with self.assertRaisesRegex(ValueError, "retained"):
            check(bad)

    def test_retasked_proof_cannot_invent_settings_or_parities(self):
        pilot = Lab.empty(2, source="s")

        def claim(plan, setting, bits, word):
            tail = Shadows([bits] * 512, [setting] * 512, source="s", run="tail")
            result = plan.open(tail).compare({word: 1.0}, anchors=()).dump()
            check(result)
            return result

        for goals, word, basis, bits in (
            ([{"Z0": 1.0}], "X0", [2, 2], [0, 0]),
            ([{"Z0": 1.0}], "X0", [0, 2], [-1, 0]),
            ([{"X0 X1": 1.0}, {"X1": 1.0}], "X0", [0, 0], [1, 0]),
        ):
            plan = pilot.lock(*goals, shots=512)
            origin = claim(plan, [0, 0], [0, 0], word)
            changed = claim(plan, basis, bits, word)
            origin["proof"]["contract"]["lock"] = changed["proof"]["contract"]["lock"]
            with self.subTest(basis=basis, bits=bits), self.assertRaises(ValueError):
                check(origin)

    def test_balancing_conserves_every_column(self):
        rng = np.random.default_rng(13)
        for _ in range(10):
            design = {
                tuple(np.flatnonzero(row)): int(rng.integers(1, 140))
                for row in rng.integers(0, 2, (50, 8))
                if any(row)
            }
            demand = dict(enumerate(rng.dirichlet(np.ones(8))))
            rows, col = _weights(design, demand)
            for j in demand:
                mass = sum(rows[k] * mult * col[j] for k, mult in design.items() if j in k)
                self.assertAlmostEqual(mass, demand[j])
