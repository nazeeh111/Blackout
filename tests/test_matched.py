"""Check paired decisions with direct finite-sample laws and adversarial edits."""

from __future__ import annotations

import functools
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from fractions import Fraction
from io import StringIO
from pathlib import Path

import numpy as np

from blackout import Circuit, Lab, Parities, ParityLog, Update, verify_deployment
from blackout._io import fingerprint, read, write
from blackout._matched import COINS, SLACK, MatchedRule, _draw, passed
from blackout.audit import check
from blackout.cli import main


def current(*, hits=None, n=2048, **options):
    rows = (Parities("product", "Y0 Y1", hits, n - hits),) if hits is not None else ()
    log = ParityLog("paired", 2, rows, "simulation")
    lab = Lab(log, **(dict(budget=500000, batch=500000, anytime=True) | options))
    update = Update.between(log.source, Circuit(2), Circuit(2).h(0).h(1), {"Z0 Z1": -0.5})
    return lab, update.select(lab, anchors=()).comparison, update


def pmf(n, p):
    return [math.comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(n + 1)]


def matched(k, alpha):
    # Randomize with an exact discrete binomial tail, including K=0.
    price = alpha
    probs = pmf(k, 0.5)
    values = []
    for j in range(k, -1, -1):
        x = min(1.0, max(0.0, price / probs[j]))
        price -= probs[j] * x
        values.append(x)
    return values[::-1]


def chance(n, rate, mean, alpha):
    if rate == 0:
        return 0.0
    return sum(
        mass * sum(a * b for a, b in zip(matched(k, alpha), pmf(k, (1 + mean / rate) / 2), strict=True))
        for k, mass in enumerate(pmf(n, rate))
        if k
    )


def most_powerful(n, rate, positive, null, alpha):
    """Give the discriminator every eigenlabel. Exact NP by sorting all count pairs."""
    pairs = []
    for k, mass in enumerate(pmf(n, rate)):
        if not mass:
            continue
        ratio = pmf(k, (1 + positive / rate) / 2)
        base = pmf(k, (1 + null / rate) / 2)
        for p, q in zip(base, ratio, strict=True):
            pairs.append((q / p, mass * p, mass * q))
    result = 0
    for _, p, q in sorted(pairs, reverse=True):
        result += min(1.0, alpha / p) * q
        alpha -= p
        if alpha <= 0:
            break
    return result


def seal(data):
    batch = data["batch"]
    batch["sha256"] = fingerprint({k: v for k, v in batch.items() if k != "sha256"})
    return data


class MatchedPower(unittest.TestCase):
    def test_uniform_power_and_physical_exclusion_bruteforce(self):
        for tv in (0.0, 0.005, 0.02):
            lab, c, _ = current(tv=tv)
            plan = lab.joint(c, gain=0.42, disagreement=0.65, matched=True)
            checked = lab.verify(plan)
            self.assertEqual(checked["test"], "matched")
            f = plan.batch.rule.floor
            n = plan.shots
            j = plan.matched.excluded
            self.assertGreater(j, 0)
            self.assertLess(most_powerful(j, 0.65, 0.42 - 2 * tv, 2 * tv, 0.0125), 0.90)
            self.assertLessEqual(j, n - 1)
            # Null maximizes the measured gain by moving sign mass
            # towards approvals. The alternative moves it the other way.
            a = f + 2 * tv
            d = (0.42 - 2 * tv - a) / (1 + a)
            level = 0.0125 - float(SLACK)
            for r in np.linspace(0.0, 1.0, 10):
                self.assertLessEqual(chance(n, r, 0.0, level), 0.0125 + 1e-13)
            for r in np.linspace(0.42, 0.65, 12):
                m = (r + a) / (1 + a)
                self.assertGreater(chance(n, m, d, level), 0.9 + 1e-10)

    def test_size_monotonicity_and_unknown_disagreement(self):
        # Compare every adjacent ternary transition, including randomized atoms.
        for k in range(45):
            small, big = matched(k, 0.0125), matched(k + 1, 0.0125)
            for j, x in enumerate(small):
                self.assertGreaterEqual(x + 1e-12, big[j])
                self.assertLessEqual(x - 1e-12, big[j + 1])
        for p in (0.61, 0.75, 0.95):
            scores = [
                sum(w * t for w, t in zip(pmf(k, p), matched(k, 0.0125), strict=True))
                for k in range(45)
            ]
            self.assertTrue(all(b >= a - 1e-12 for a, b in zip(scores[:-1], scores[1:], strict=True)))
        lab, c, _ = current()
        rate_free = lab.joint(c, gain=0.01, matched=True)
        report = check(rate_free.dump())
        self.assertEqual(report["condition"], "unrestricted")
        self.assertEqual(report["nominal_fresh_joint_minimum"], 124109)
        self.assertEqual(report["nominal_fresh_local_minimum"], 124109)

    def test_sensitivity_across_price_and_exclusion(self):
        lab, c, _ = current()
        bill = lab.joint(c, gain=0.01, disagreement=0.05, matched=True)
        result = lab.verify(bill)
        self.assertLessEqual(bill.shots, 6200)
        self.assertGreaterEqual(result["nominal_fresh_joint_lower"], 6100)
        self.assertIsNone(result["nominal_fresh_joint_minimum"])
        self.assertEqual(lab.verify(bill.schedule(chunk=64))["signal"]["mean_copies_upper"], bill.shots)
        lab, c, _ = current(tv=0.0005)
        noisy = lab.joint(c, gain=0.01, disagreement=0.05, matched=True)
        res = lab.verify(noisy)
        self.assertNotIn("nominal_fresh_joint_lower", res)
        self.assertGreater(res["noisy_copy_lower"], 9500)
        self.assertLess(noisy.shots, 10000)
        lab, c, _ = current(tv=0.0025)
        self.assertIsNone(lab.joint(c, gain=0.01, matched=True))
        with self.assertRaises(ValueError):
            lab.joint(c, gain=0.2, matched=True, adaptive=True)

    def test_internal_randomization_does_not_invent_hits(self):
        for u in (0, 1, COINS // 2, COINS - 1):
            self.assertFalse(passed(0, 0, 12, u, 0.0125, MatchedRule(0.01), 0.0))
        for n in (1, 3, 9, 17):
            for p in (Fraction(1, 4), Fraction(1, 9), Fraction(2, 5)):
                masses = pmf(n, p)
                for u in (0, COINS // 20, COINS // 3, COINS // 2, COINS - 1):
                    k = _draw(n, p, u)
                    q = Fraction(u, COINS)
                    self.assertLessEqual(sum(masses[:k]), q + Fraction(1, 2**120))
                    self.assertGreaterEqual(sum(masses[: k + 1]), q - Fraction(1, 2**120))

    def test_optional_minimum_cannot_block_a_feasible_purchase(self):
        lab, c, _ = current()
        miss = 1 - 0.8
        self.assertEqual(64 * Fraction(0.0125), 1 - Fraction(miss))
        plan = lab.joint(c, gain=1.0, miss=miss, matched=True)
        self.assertIn(lab.verify(plan)["nominal_fresh_local_minimum"], (6, None))
        self.assertEqual(lab.start(plan, seed=1).shots, plan.shots)
        lab, c, _ = current()
        choice = lab.readout(c, gain=1.0, miss=miss)
        self.assertEqual(lab.verify(choice)["status"], "priced")
        self.assertEqual(lab.start(choice, seed=2).shots, choice.shots)

    def test_exact_edge_of_tie_cell_has_only_one_result(self):
        from dataclasses import replace

        from blackout.audit import _matched_outcome, _quantile

        lab, c, _ = current()
        plan = lab.joint(c, gain=0.2, disagreement=0.5, matched=True)
        edge = 461168601708521087
        for off in (-1, 0, 1):
            batch = replace(plan.batch, coin=edge + off, sampling="simulation")
            approved = passed(1, 0, batch.shots, batch.coin, batch.alpha, batch.rule, batch.tv)
            self.assertEqual(approved, off == -1)
            lo = batch.rule.floor
            _matched_outcome(batch.dump(), batch.shots, 1, 0, 0, lo if approved else -1)
            with self.assertRaises(ValueError):
                _matched_outcome(batch.dump(), batch.shots, 1, 0, 0, -1 if approved else lo)
        for k in range(1, 45):
            for p in (Fraction(1, 2), Fraction(1, 4)):
                for u in (COINS // 2, COINS // 4, 3 * COINS // 4):
                    self.assertEqual(_quantile(k, p, u), _draw(k, p, u))

    def test_high_count_rounding_budget(self):
        n = 10**6
        rounding = Fraction(4 * (n + 1) ** 2, 1 << 224)
        level = Fraction(1, 10**8) - SLACK
        atom = (level - rounding) / (n + 1)
        power_loss = rounding / atom + Fraction(1, COINS)
        self.assertLess(2 * (Fraction(n + 1, COINS) + rounding) + power_loss, SLACK)

    def test_history_dependent_adverse_drift_tree(self):
        # Compute the worst drift policy separately at EVERY possible
        # ternary history, then compare with one fixed extreme law.

        n = 7
        alpha = 0.0125
        v = 0.04
        a = 0.09
        for d, m, maximize in ((0.01, 0.24, True), (0.01, 0.017, True), (0.48, 0.62, False)):
            law = np.array([(m - d) / 2, 1 - m, (m + d) / 2])

            def distort(x, i, j):
                q = x.copy()
                mass = min(q[i], 1 - q[j], v)
                q[i] -= mass
                q[j] += mass
                return q

            corners = [law] + [distort(law, i, j) for i in range(3) for j in range(3) if i != j]
            # Include the TV vertex that drains a short source atom,
            # then moves the rest of its allowance from the other one.
            for i, j, k in ((0, 1, 2), (2, 1, 0)):
                q = distort(law, i, k)
                additional = max(0.0, min(v - law[i], q[j]))
                q[j] -= additional
                q[k] += additional
                corners.append(q)
            fixed = corners[-2 if maximize else -1]

            @functools.cache
            def worst(t, k, j, adaptive, options=tuple(corners), vertex=fixed, high=maximize):
                if t == n:
                    return matched(k, alpha)[j] if j else 0.0
                payoffs = np.array(
                    [
                        worst(t + 1, k + 1, j, adaptive),
                        worst(t + 1, k, j, adaptive),
                        worst(t + 1, k + 1, j + 1, adaptive),
                    ]
                )
                transformed = (payoffs + a * payoffs[0]) / (1 + a)
                if not adaptive:
                    return float(vertex @ transformed)
                return (max if high else min)(float(x @ transformed) for x in options)

            self.assertAlmostEqual(worst(0, 0, 0, True), worst(0, 0, 0, False), places=14)

    def test_upper_and_lower_witness_mutations(self):
        lab, c, _ = current()
        plan = lab.joint(c, gain=0.06, disagreement=0.3, matched=True)
        doc = plan.dump()
        check(doc)
        for edit in [
            lambda d: d.update(miss=0.001),
            lambda d: d["matched"].update(multiplier=1000.0),
            lambda d: d["matched"].update(excluded=plan.shots),
            lambda d: d["matched"]["bounds"].pop(),
            lambda d: d["matched"]["power"].clear(),
            lambda d: d["matched"]["power"][0].__setitem__(2, COINS),
            lambda d: d["batch"]["rule"].update(floor=0.0),
            lambda d: d["batch"].update(coin=1),
            lambda d: d["batch"].update(shots=1),
            lambda d: d.update(condition="measured"),
            lambda d: d.pop("matched"),
        ]:
            seen = deepcopy(doc)
            edit(seen)
            with self.assertRaises(ValueError):
                check(seal(seen))


class ReadoutTests(unittest.TestCase):
    def test_recovery_retask_and_reconciliation(self):
        lab, c, update = current(hits=58, calibration_shots=8)
        bid = lab.readout(c, gain=0.02, overhead=12, entangler=1.0)
        self.assertEqual(bid.selected, "joint")
        self.assertAlmostEqual(bid.local.miss, 0.0875)
        self.assertEqual(lab.verify(bid)["joint"]["condition"], "measured")
        ticket = lab.start(bid, seed=33)
        self.assertEqual(ticket, lab.start(bid, seed=55))
        self.assertGreater(ticket.coin, COINS)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            saved = root / "pending.json"
            lab.save(saved)
            restored = Lab.load(saved, lab.initial, expected=bid)
            self.assertEqual(restored.pending, ticket)
            n = ticket.shots
            # Both kinds of disagreement. Net gain in this sample is 0.03.
            a, b = round(0.032 * n), round(0.002 * n)
            outcome = ticket.reply(
                {"10": a, "01": b, "00": (n - a - b) // 2, "11": n - a - b - (n - a - b) // 2},
                job="one",
            )
            result = restored.resume(outcome)
            self.assertTrue(restored.verify(bid)["test_passed"])
            self.assertEqual(restored.verify(result)["decision"], "better")
            self.assertEqual(restored.costs["total"], 2048 + n + 8)
            self.assertEqual(restored.costs["queries"], 1)
            path = update.select(restored, anchors=()).export(root / "selection")
            self.assertEqual(verify_deployment(path, lab=restored)["selected"], "candidate")
            later = restored.compare({"Y0 Y1": -1.0})
            self.assertEqual(restored.verify(later)["decision"], "better")
            retry = Lab.from_dict(restored.dump(), lab.initial)
            self.assertEqual(retry.verify(bid)["execution"], "completed")
            with self.assertRaises(ValueError):
                current(hits=59, calibration_shots=8)[0].verify(bid)
            bad = result.dump()
            bad["proof"]["contract"]["batches"][-1]["floor"] = -1
            with self.assertRaises(ValueError):
                check(bad)

    def test_respect_instrument_gate_prices_bounds_and_budget(self):
        lab, c, _ = current(hits=79)
        forced = lab.readout(c, gain=0.02, entangler=100)
        self.assertIsNotNone(forced.joint)
        self.assertEqual(forced.selected, "local")
        trial = lab.start(forced, seed=65)

        def reply(job):
            bits = "00" if job.basis[0] == 0 else "01"
            return job.reply({bits: job.shots}, job=job.token)

        lab.resume(trial.collect(reply))
        self.assertTrue(lab.verify(forced)["test_passed"])
        for new in ({"budget": 100}, {"allowed": [[0, 0], [2, 2]]}, {"anytime": False}):
            lab, c, _ = current(hits=79, **new)
            option = lab.readout(c, gain=0.02)
            if "budget" in new:
                self.assertEqual(option.status, "over_budget")
                self.assertFalse(lab.verify(option)["affordable"])
                with self.assertRaises(ValueError):
                    lab.start(option)
            else:
                self.assertIsNone(option.joint)
                self.assertEqual(lab.verify(option)["selected"], "local")
        with self.assertRaisesRegex(ValueError, "archive failure"):
            lab.readout(c, gain=0.02, miss=0.01)

    def test_censoring_or_partial_jobs_cannot_pass(self):
        for lost, partial in [(1, False), (0, True)]:
            lab, c, _ = current()
            bid = lab.joint(c, gain=0.15, disagreement=0.2, matched=True)
            job = lab.start(bid, seed=30)
            if partial:
                stream = job.stream(chunk=job.shots - 1)
                part = stream.ask()
                stream.resume(part.reply({"10": part.shots}, job="part"))
                reply = stream.finish()
            else:
                reply = job.reply({"10": job.shots - lost}, lost=lost, job="loss")
            lab.resume(reply)
            self.assertFalse(lab.verify(bid)["test_passed"])

    def test_all_phases_and_both_signs_of_the_product(self):
        for a in (-0.5, 0.5):
            for b in (-0.5, 0.5):
                for plus in (0, 2048):
                    lab, _, _ = current(hits=plus)
                    question = lab.compare({"X0 X1": a, "Z0 Z1": b}, anchors=())
                    bid = lab.readout(question, gain=0.4)
                    check(bid.dump())
                    tiny = (a == b) == (plus == 2048)
                    self.assertEqual(bid.status == "below_target", tiny)
                    self.assertAlmostEqual(bid.ceiling, 0.006603886211441257 if tiny else 1.0)

    def test_arbitrary_objective_and_no_compatible_plan(self):
        from blackout import Change

        lab = Lab.empty(1, source="one", anytime=True, budget=10000, batch=10000)
        query = lab.compare(Change(0.3, ["X0", "Y0"], [0.2, 0.4], 0.01), margin=0.25)
        offer = lab.readout(query, gain=0.24)
        self.assertEqual(lab.verify(offer)["selected"], "local")
        self.assertAlmostEqual(offer.ceiling, 0.66)
        self.assertIsNone(offer.joint)
        blocked = Lab.empty(1, source="one", allowed=[(2,)], anytime=True, budget=10000, batch=10000)
        bid = blocked.readout(blocked.compare({"X0": 1.0}), gain=0.2)
        self.assertEqual(blocked.verify(bid)["status"], "unpriced")
        self.assertIsNone(bid.plan)

    def test_target_out_of_reach_costs_nothing(self):
        lab, c, _ = current(hits=0)
        plan = lab.readout(c, gain=0.02)
        self.assertEqual(lab.verify(plan)["status"], "below_target")
        self.assertLess(plan.ceiling, 0.02)
        self.assertIsNone(plan.selected)
        with self.assertRaisesRegex(ValueError, "below_target"):
            lab.start(plan)
        self.assertIsNone(lab.pending)
        self.assertEqual(lab.costs["additional"], 0)
        self.assertEqual(lab.costs["archive"], 2048)

    def test_reject_mispriced_offers_or_uncertainty(self):
        lab, c, _ = current(hits=58)
        doc = lab.readout(c, gain=0.02).dump()
        for mutation in [
            lambda d: d.update(entangler=2000.0),
            lambda d: d.update(ceiling=0.0),
            lambda d: d.update(miss=0.09),
            lambda d: d.update(selected="local"),
            lambda d: d["joint"].update(condition="assumed"),
            lambda d: d["joint"].update(gain=0.01),
        ]:
            corrupted = deepcopy(doc)
            mutation(corrupted)
            with self.assertRaises(ValueError):
                check(corrupted)

    def test_cli_purchase_from_measured_archive(self):
        lab, _, _ = current(hits=72)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            log = folder / "source.json"
            lab.initial.save(log)
            choice = folder / "choice"
            with redirect_stdout(StringIO()):
                main(
                    [
                        "price",
                        str(log),
                        "--gain",
                        '{"X0 X1":0.5,"Z0 Z1":-0.5}',
                        "--choose",
                        "--detect",
                        ".02",
                        "--overhead",
                        "8",
                        "--entangler",
                        ".5",
                        "--budget",
                        "50000",
                        "--batch",
                        "50000",
                        "--reserve",
                        "--out",
                        str(choice),
                    ]
                )
            plan = read(choice / "price.json")
            self.assertEqual(check(plan)["selected"], "joint")
            request = read(choice / "request.json")
            self.assertNotIn("coin", request)
            n = request["shots"]
            receipt = folder / "receipt.json"
            a, b = round(0.033 * n), round(0.003 * n)
            write(
                receipt,
                dict(
                    token=request["token"],
                    source=request["source"],
                    job="real-form",
                    counts={
                        "10": a,
                        "01": b,
                        "11": (n - a - b) // 2,
                        "00": n - a - b - (n - a - b) // 2,
                    },
                    lost=0,
                    qasm_sha256=request["qasm_sha256"],
                ),
            )
            target = folder / "returned"
            with redirect_stdout(StringIO()) as stream:
                main(["resume", str(log), str(choice), str(receipt), "--out", str(target)])
                main(
                    [
                        "verify",
                        "--log",
                        str(log),
                        "--from-study",
                        str(target),
                        str(choice / "price.json"),
                    ]
                )
            self.assertIn('"test_passed": true', stream.getvalue())
