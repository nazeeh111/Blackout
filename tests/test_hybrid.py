"""Independent finite tests of the two-resource frontier and executable mix."""

import itertools
import json
import math
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from blackout import Circuit, Lab, Parities, ParityLog, Update, verify_deployment
from blackout._io import fingerprint, write
from blackout.audit import _gate_power, check


def setup(delta=0.5, rate=0.8, *, width=2, **opts):
    config = dict(anytime=True, provenance="simulation", budget=200000, batch=200000)
    lab = Lab.empty(width, source="scarce", **(config | opts))
    old, new = Circuit(width), Circuit(width)
    for i in range(width):
        new.h(i)
    loss = {" ".join(f"Z{i}" for i in range(width)): -0.5}
    change = Update.between(lab.initial.source, old, new, loss)
    q = change.select(lab, anchors=()).comparison
    return lab, change, lab.joint(q, gain=delta, disagreement=rate, matched=True)


def binomial(n, p):
    return [math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(n + 1)]


def signs(k, p, alpha):
    # Conditional probability of passing with a fresh auxiliary uniform.
    # Veto zero positives as in the assigned hybrid detector.
    cash = alpha
    power = 0.0
    base, alt = binomial(k, 0.5), binomial(k, p)
    for j in range(k, 0, -1):
        amount = min(base[j], cash)
        power += alt[j] * amount / base[j]
        cash -= amount
    return power


def probability(bid, d, m, v):
    # Either favorable or adverse shift applies to both local and
    # joint laws. Evaluate all possible local, discordant and sign counts.
    t = bid.design.batch.rule.floor + 2 * bid.design.batch.tv
    local = binomial(bid.local, (1 + d + 2 * v) / 2)
    counts = binomial(bid.paired, (m + t) / (1 + t))
    success = (1 + (d + 2 * v - t) / (m + t)) / 2
    total = 0.0
    for i, w in enumerate(local):
        a = next(code / (1 << 36) for j, code in bid.levels if j >= i)
        for k, p in enumerate(counts):
            total += w * p * signs(k, success, a)
    return total


def likelihood_table(n, j, delta, rate, tv):
    # Give this competing experiment both sequences of sufficient signs.
    local = n - j
    null, alt = binomial(local, 0.5 + tv), binomial(local, 0.5 + delta / 2 - tv)
    for k, mass in enumerate(binomial(j, rate)):
        left = binomial(k, 0.5 + tv / rate)
        right = binomial(k, 0.5 + (delta / 2 - tv) / rate)
        for a, b in itertools.product(range(local + 1), range(k + 1)):
            yield mass * null[a] * left[b], mass * alt[a] * right[b]


def best(rows, risk=0.0125):
    power = 0.0
    for p, q in sorted(rows, key=lambda pair: pair[1] / pair[0], reverse=True):
        x = min(p, risk)
        power += x * q / p
        risk -= x
        if risk <= 0:
            break
    return power


class GateLimits(unittest.TestCase):
    def test_witness_is_upper_enclosure_of_direct_likelihood_sums(self):
        for d, r, v in [(0.5, 0.8, 0.0), (0.5, 0.8, 0.01), (0.5, 0.5, 0.0)]:
            for j in [0, 1, 5, 9]:
                atoms = list(likelihood_table(9, j, d, r, v))
                for t in (0.75, 1.0, 4.3):
                    ref = sum(max(0, q - t * p) for p, q in atoms)
                    cap = _gate_power(9, j, *map(Fraction, (r, d, v, t)), tuple(range(j + 1)))
                    self.assertAlmostEqual(float(cap), ref, places=12)

    def test_two_caps_and_no_pilot_assumption(self):
        lab, _, p = setup()
        too_small = p.gate_budget(copies=8)
        self.assertTrue(lab.verify(too_small)["copy_cap_impossible"])
        self.assertEqual(too_small.classify(1000), "impossible")
        usable = p.gate_budget(copies=40)
        evidence = lab.verify(usable)
        j = evidence["minimum_gates_lower"] - 1
        self.assertGreater(j, 1)
        self.assertLess(best(likelihood_table(40, j, 0.5, 0.8, 0.0)), 0.9)
        self.assertEqual(usable.classify(j), "impossible")
        self.assertEqual(usable.classify(usable.sufficient), "sufficient")
        self.assertEqual(p.gate_budget(copies=46).classify(0), "sufficient")
        old = Lab(ParityLog("s", 2, (Parities("p", "Y0 Y1", 500, 500),)), anytime=True)
        plan = old.joint(old.compare({"X0 X1": 0.5, "Z0 Z1": -0.5}), gain=0.2, matched=True)
        with self.assertRaisesRegex(ValueError, "fresh"):
            plan.gate_budget(copies=50)
        with self.assertRaisesRegex(ValueError, "fresh"):
            plan.mix(copies=100, gates=30)

    def test_refinement_is_only_a_feasible_endpoint(self):
        lab, _, p = setup(0.01, 0.05)
        first = p.gate_budget(copies=10000)
        self.assertEqual((first.floor, first.sufficient), (5918, 6164))
        refined = first.refine(3)
        self.assertEqual(first.floor, refined.floor)
        self.assertEqual(refined.classify(5917), "impossible")
        self.assertEqual(refined.classify(5918), "open")
        self.assertEqual(refined.classify(6000), "sufficient")
        self.assertIsNotNone(refined.hybrid)
        self.assertEqual(lab.verify(refined)["sufficient_gates"], refined.hybrid.gates)
        for edit in [
            lambda d: d.update(floor=10000),
            lambda d: d.update(sufficient=100),
            lambda d: d.update(multiplier=1000.0),
            lambda d: d["bounds"].pop(),
            lambda d: d["hybrid"].update(paired=10),
            lambda d: d["hybrid"].update(shots=10001),
        ]:
            forged = deepcopy(refined.dump())
            edit(forged)
            with self.assertRaises(ValueError):
                check(forged)

    def test_publication_requires_the_actual_endpoints_and_gain(self):
        from scripts import check_gates

        data = json.loads((check_gates.ROOT / "results/gates.json").read_text())
        for edit in (
            dict(hybrid=None, sufficient=6164),
            dict(excluded=None, multiplier=0, bounds=[], floor=0),
        ):
            weaker = deepcopy(data)
            row = weaker["grid"][2]
            row.update(edit)
            # It is a valid mathematical result, but no longer the published one.
            check(dict(row, design=weaker["design"]))
            with self.assertRaisesRegex(ValueError, "published gate frontier"):
                check_gates.verify(weaker)
        data["design"]["comparison"]["question"]["terms"][0][1] = 0.25
        with self.assertRaisesRegex(ValueError, "published gate frontier"):
            check_gates.verify(data)

    def test_local_endpoint_meets_literal_risks(self):
        from blackout.audit import _rule_bound

        _, _, p = setup(0.01, 0.05)
        rule = p.local
        self.assertEqual(rule.shots, 124109)
        n, k, t = rule.shots, rule.critical, rule.tie
        self.assertLessEqual(_rule_bound(n, Fraction(1, 2), k, t, True), Fraction(1, 80))
        self.assertGreater(_rule_bound(n, Fraction(1, 2), k, t + 1, False), Fraction(1, 80))
        self.assertGreaterEqual(_rule_bound(n, Fraction(101, 200), k, t, False), Fraction(9, 10))

    def test_copy_budget_becomes_pairwise_gate_budget(self):
        lab, _, p = setup(width=4)
        result = p.gate_budget(copies=40)
        report = lab.verify(result)
        self.assertEqual(report["gates_per_full_readout"], 2)
        self.assertEqual(report["minimum_gates_lower"], 2 * result.floor)
        self.assertEqual(result.classify(2 * result.floor - 1), "impossible")
        hybrid = p.mix(copies=50, gates=81)
        self.assertEqual(lab.verify(hybrid)["gates"], 80)
        self.assertEqual(hybrid.paired, 40)


class HybridJobs(unittest.TestCase):
    def test_every_count_under_both_hypotheses(self):
        for v in (0.0, 0.01):
            lab, _, p = setup(tv=v)
            z = p.mix(copies=65, gates=40)
            report = lab.verify(z)
            for rate in (0.02, 0.54, 1.0):
                self.assertLessEqual(probability(z, 0.0, rate, v), 0.0125 + 1e-10)
            for rate in (0.5, 0.7, 0.8):
                actual = probability(z, 0.5, rate, -v)
                self.assertGreaterEqual(actual, report["power_lower"] - 1e-9)
            self.assertGreaterEqual(report["power_lower"], 0.9)

    def test_unaffordable_and_unproved_mix(self):
        lab, _, p = setup(budget=57, calibration_shots=3)
        self.assertIsNone(p.mix(copies=36, gates=30))
        z = p.mix(copies=50, gates=40)
        self.assertEqual(z.cost_ceiling, 59)
        self.assertFalse(lab.verify(z)["affordable"])
        with self.assertRaises(ValueError):
            lab.start(z)
        for nonmix in (0, 50, 400):
            with self.assertRaises(ValueError):
                p.mix(copies=50, gates=nonmix)
        self.assertIsNone(lab.pending)

    def test_threshold_and_design_substitutions(self):
        _, _, p = setup()
        z = p.mix(copies=50, gates=40)
        for edit in [
            lambda d: d.update(gates=39),
            lambda d: d.update(cost_ceiling=1),
            lambda d: d["starts"].pop(0),
            lambda d: d.update(levels=[[10, 1 << 35]]),
            lambda d: d.update(levels=[[10, 1024]]),
            lambda d: d["levels"].reverse(),
            lambda d: d["design"].update(disagreement=0.75),
        ]:
            forged = z.dump()
            edit(forged)
            with self.assertRaises(ValueError):
                check(forged)

    def test_reject_a_mispriced_or_misfiled_checkpoint_before_dispatch(self):
        lab, _, p = setup()
        offer = p.mix(copies=50, gates=40)
        ticket = lab.start(offer, seed=1)
        second, _, q = setup()
        second.start(q.mix(copies=50, gates=41), seed=2)
        calls = []

        def restart(doc, expected=None):
            study = Lab.from_dict(doc, lab.initial, expected=expected)
            study.pending.collect(lambda job: calls.append(job.token))

        # Both studies are valid and have the same source and question.
        with self.assertRaisesRegex(ValueError, "expected experiment"):
            restart(second.dump(), offer)
        with self.assertRaisesRegex(ValueError, "token"):
            restart(second.dump(), ticket.token)
        # A changed allocation token and study checksum do not replace the quote.
        altered = replace(ticket, instrument=replace(ticket.instrument, shots=41))
        for change in ("counts", "missing", "different"):
            doc = lab.dump()
            if change == "counts":
                doc["pending"] = altered.dump()
            elif change == "missing":
                del doc["reservation"]
            else:
                doc["reservation"] = second.dump()["reservation"]
            doc["sha256"] = fingerprint({k: v for k, v in doc.items() if k != "sha256"})
            with self.subTest(change=change), self.assertRaises(ValueError):
                restart(doc)
        self.assertEqual(calls, [])
        for expected in (offer, offer.dump(), ticket.token):
            reopened = Lab.from_dict(lab.dump(), lab.initial, expected=expected)
            self.assertEqual(reopened.start(offer).token, ticket.token)
        lab._pending = altered
        with self.assertRaisesRegex(ValueError, "differs from its price"):
            lab.start(offer)

    def test_interrupted_count_return_reuse_and_export(self):
        lab, update, p = setup(0.01, 0.05, calibration_shots=12)
        bid = p.mix(copies=10000, gates=6000)
        b = lab.start(bid, seed=555)
        self.assertEqual(b.token, lab.start(bid, seed=777).token)
        self.assertEqual(sum(j.shots for j in b.jobs), 10000)
        self.assertEqual([j.index for j in b.jobs], [0, 1, 2])
        self.assertEqual([j.qasm().count("cx ") for j in b.jobs], [0, 0, 1])
        sent = []
        interrupt = True

        def acquire(job):
            if interrupt and job.index == 1:
                raise InterruptedError()
            self.assertNotIn(job.token, sent)
            sent.append(job.token)
            if job.index == 2:
                return job.reply({"00": 2850, "11": 2850, "10": 216, "01": 84}, job="joint")
            k = round(job.shots * (0.51 if job.index == 0 else 0.49))
            return job.reply({"00": k, "10": job.shots - k}, job=str(job.index))

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "lab.json"
            lab.save(path)
            with self.assertRaises(InterruptedError):
                b.collect(acquire, directory=folder)
            self.assertEqual(len(sent), 1)
            interrupt = False
            again = Lab.load(path, lab.initial, expected=bid)
            reply = again.pending.collect(acquire, directory=folder)
            self.assertEqual(len(sent), 3)
            duplicate = deepcopy(reply)
            duplicate["parts"][2]["job"] = "0"
            with self.assertRaises(ValueError):
                again.resume(duplicate)
            changed = deepcopy(reply)
            changed["parts"].reverse()
            with self.assertRaises(ValueError):
                again.resume(changed)
            result = again.resume(reply)
            self.assertEqual(again.verify(result)["decision"], "better")
            info = again.verify(bid)
            self.assertEqual(info["charged"], 10036)
            self.assertTrue(info["test_passed"])
            self.assertEqual(again.costs["queries"], 3)
            for w, n in [
                ("X0 X1", 6000 + b.allocation[0]),
                ("Z0 Z1", 6000 + b.allocation[1]),
                ("Y0 Y1", 6000),
            ]:
                measurement = again.compare({w: 1.0}, anchors=())
                again.verify(measurement)
                rows = measurement.proof["constraints"]
                self.assertEqual(next(x["matches"] for x in rows if x.get("word") == w), n)
            self.assertIn("Z0", again.compare({"Z0": 1.0}).missing)
            selected = update.select(again, anchors=())
            self.assertTrue(selected.accepted)
            dest = selected.export(folder / "approved")
            verify_deployment(dest, lab=again)
            self.assertNotIn("reservation", again.dump())
            with self.assertRaisesRegex(ValueError, "Expected a pending"):
                Lab.from_dict(again.dump(), lab.initial, expected=bid)
            completed = Lab.from_dict(again.dump(), lab.initial)
            self.assertEqual(completed.verify(bid)["execution"], "completed")
            for field in ("calibration", "shots", "queries", "lost", "floor"):
                doc = deepcopy(result.dump())
                block = doc["proof"]["contract"]["batches"][-1]
                block[field] = 0 if field != "lost" else 1
                with self.assertRaises(ValueError):
                    check(doc)

    def test_sparse_job_indices_are_not_a_receipt_gap(self):
        lab, _, p = setup()
        offer = p.mix(copies=44, gates=43)
        ticket = lab.start(offer, seed=2)
        self.assertEqual([job.index for job in ticket.jobs], [0, 2])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / ticket.token
            write(root / "assignment.json", ticket.dump())
            first, last = ticket.jobs
            early = first.reply({"00": first.shots}, job="local")
            write(root / "0.json", early)
            calls = []

            def measure(job):
                calls.append(job.index)
                return job.reply({"00": job.shots}, job="joint")

            result = ticket.collect(measure, directory=tmp)
            self.assertEqual(result, ticket.collect(measure, directory=tmp))
            self.assertEqual(calls, [last.index])
            self.assertEqual(result["parts"][0], early)

    def test_reject_lost_unfavorable_local_or_joint_job(self):
        for index in (0, 2):
            lab, _, p = setup()
            hybrid = p.mix(copies=50, gates=40)
            batch = lab.start(hybrid, seed=56)

            def acquire(job, where=index):
                n = job.shots
                key = "00" if job.index == 0 else "10"
                loss = int(job.index == where)
                return job.reply({key: n - loss} if n > loss else {}, job=job.token, lost=loss)

            lab.resume(batch.collect(acquire))
            self.assertFalse(lab.verify(hybrid)["test_passed"])
            self.assertEqual(lab.costs["rows_with_loss"], 1)
