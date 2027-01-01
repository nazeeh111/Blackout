"""Exact operating characteristics, blind controls and paid validation."""

import itertools
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch

import numpy as np

from blackout import Change, Circuit, Lab, Shadows, Update
from blackout._binomial import COINS, Mass, confidence, design
from blackout._io import fingerprint, write
from blackout.audit import _tail_box, _xor_range, check
from blackout.trial import Trial, _allocation


def pmf(n, p):
    """Slow exact rational reference, independent of both mode recurrences."""
    return [math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]


def optimal(n, a, b, size):
    costs, hits = pmf(n, a), pmf(n, b)
    answer = F(0)
    for p, q in zip(reversed(costs), reversed(hits), strict=True):
        if not p or p <= size:
            answer += q
            size -= p
        else:
            answer += q * size / p
            break
    return answer


def lab_for(allowed=None, **options):
    config = dict(
        source="probe",
        provenance="simulation",
        budget=10000,
        batch=10000,
        allowed=allowed,
        anytime=True,
    )
    return Lab.empty(1, **(config | options))


GOAL = {"X0": 0.4, "Z0": 0.6}


class TestBinomial(unittest.TestCase):
    def test_integer_enclosures_against_exact_polynomials(self):
        for p in (F(0), F(1), F(1, 3), F(1, 10**30), F(1, 2), F(999999, 1000000)):
            for n in (0, 1, 6, 17, 150):
                ref = pmf(n, p)
                law = Mass(n, p)
                for k in sorted({0, n, n // 2, n // 4}):
                    r = sum(ref[k + 1 :])
                    boxes = _tail_box(n, p, k)
                    for x, (a, b) in zip((r, ref[k]), boxes, strict=True):
                        self.assertTrue(a <= x <= b)
                    for ticks in (0, 1, COINS // 5, COINS):
                        tail = r + F(ticks, COINS) * ref[k]
                        self.assertLessEqual(law.tail(k, ticks, upper=False), tail)
                        self.assertGreaterEqual(law.tail(k, ticks), tail)

    def test_every_smaller_budget(self):
        a, b, level, miss = F(1, 3), F(3, 4), F(1, 40), F(1, 10)
        rule = design(a, b, level, miss)
        for n in range(rule.shots):
            self.assertLess(optimal(n, a, b, level), 1 - miss)
        for p, null in [(a, True), (b, False)]:
            law = pmf(rule.shots, p)
            chance = sum(law[rule.critical + 1 :]) + law[rule.critical] * F(rule.tie, COINS)
            self.assertTrue(chance <= level if null else chance >= 1 - miss)

    def test_fast_inverse_uses_the_same_integer_grid_even_on_bad_guesses(self):
        cases = [
            (1, 1, 0, 0.5),
            (37, 36, 1, 1e-18),
            (129, 1, COINS - 1, 1e-10),
            (237, 151, COINS // 3, 0.0125),
            (333, 333, COINS - 1, 0.001),
        ]
        for n, k, coin, a in cases:
            lo, hi = 0.0, 1.0
            for _ in range(48):
                mid = (lo + hi) / 2
                if Mass(n, mid).tail(k, coin + 1) <= F(a):
                    lo = mid
                else:
                    hi = mid
            self.assertEqual(confidence(n, k, coin, a), lo)
            with patch("blackout._binomial.NormalDist.inv_cdf", return_value=1000.0):
                self.assertEqual(confidence(n, k, coin, a), lo)
        with patch("blackout._binomial.Mass", wraps=Mass) as uses:
            f = confidence(124109, 62449, COINS // 3, 0.0125)
            self.assertLess(uses.call_count, 12)
        self.assertLessEqual(Mass(124109, f).tail(62449, COINS // 3 + 1), F(0.0125))
        self.assertGreater(Mass(124109, f + 2.0**-48).tail(62449, COINS // 3 + 1), F(0.0125))

    def test_exact_random_assignment_including_unresolved_prefix_cells(self):
        # Force ties, including two boundaries closer than a single 32-bit cell.
        class Draws:
            def __init__(self, words, suffixes):
                self.words = iter(words)
                self.suffixes = iter(suffixes)

            def randbytes(self, n):
                return b"".join(next(self.words).to_bytes(4, "little") for _ in range(n // 4))

            def randrange(self, total):
                x = next(self.suffixes)
                if not 0 <= x < total:
                    raise AssertionError("outside the refinement cell")
                return x

        grid = 1 << 32
        huge = 1 << 950
        for ends in [[1, 3, 7], [1, 2, huge, huge + 1], [huge, huge + 1, huge + 2, 2 * huge + 1]]:
            total = ends[-1]
            limits = {v * grid // total for v in ends}
            prefix = sorted(
                {0, grid - 1} | {k + d for k in limits for d in [-1, 0, 1] if 0 <= k + d < grid}
            )
            suffix = [0, 1, total // 2, total - 2, total - 1]
            suffix.extend((v * grid) % total for v in ends)
            pairs = list(itertools.product(prefix, suffix)) * 3
            words = [x for x, y in pairs]
            ties = [y for x, y in pairs if x in limits]
            rng = Draws(words, ties)
            expected = [0] * len(ends)
            for x, y in pairs:
                full = x * total + y
                expected[sum(cut * grid <= full for cut in ends)] += 1
            self.assertGreaterEqual(len(pairs), 64)
            self.assertEqual(_allocation(rng, ends, len(pairs)), tuple(expected))
            self.assertIsNone(next(rng.suffixes, None))
            self.assertIsNone(next(rng.words, None))
        # More than one vectorized block, two equally priced arms and a singleton.
        self.assertEqual(_allocation(random.Random(9), [1], 1000000), (1000000,))
        k = random.Random(7).getrandbits(1000000).bit_count()
        self.assertEqual(_allocation(random.Random(7), [3, 6], 1000000), (k, 1000000 - k))
        self.assertEqual(sum(_allocation(random.Random(11), [1, 4, 13], 32769)), 32769)

    def test_confidence_inversion_at_the_lattice_cutoff(self):
        rule = design(0.5, 0.6, 0.0125, 0.1)
        self.assertTrue(0 < rule.tie < COINS)
        for s, coin in [
            (rule.critical + 1, 0),
            (rule.critical - 1, 0),
            (rule.critical, COINS - 1),
            (rule.critical, 0),
        ]:
            low = confidence(rule.shots, s, coin, 0.0125)
            self.assertEqual(low > 0.5, s > rule.critical or (s == rule.critical and coin < rule.tie))
        self.assertEqual(confidence(300, 0, 0, 0.1), 0)


class TestPower(unittest.TestCase):
    def test_rounding_allowance_is_not_lost_during_aggregation(self):
        e = 2**54
        lab = Lab.empty(2, source="s", budget=200)
        change = Change(e, ["I", "Z0"], [-1, 8], e)
        c = lab.compare(change, margin=-1)
        self.assertGreaterEqual(F(c.question.approximation), F(e + 1))
        self.assertIsNone(lab.power(c, gain=2 * e + 8).shots)

    def test_parity_extension_matches_all_small_integer_couplings(self):
        for n in range(1, 5):
            table = {}
            for a, b, c in itertools.product(range(1 << n), repeat=3):
                key = (a.bit_count(), b.bit_count(), c.bit_count())
                table.setdefault(key, set()).add((a ^ b ^ c).bit_count())
            for key, observed in table.items():
                lo, hi = _xor_range(key, n)
                self.assertEqual(set(range(lo, hi + 1, 2)), observed)

    def test_cross_block_product_must_extend_visible_marginals(self):
        lab = Lab.empty(2, source="s", provenance="simulation", max_rank=1, budget=2048)
        q = lab.compare({"Z0 Z1": 1}, anchors=())
        t = lab.start(lab.power(q, gain=0.4), seed=26)
        lab.resume(t.collect(lambda j: j.reply({"00": j.shots}, job="ZZ")))
        claim = lab.compare({"Z0": 1, "Z1": 1}, anchors=()).dump()
        lab.verify(claim)
        payment = claim["proof"]["contract"]["batches"][0]
        payment["totals"][0][1] = -t.shots
        payment["floor"] = 0.0
        with self.assertRaisesRegex(ValueError, "across blocks"):
            check(claim)

    def test_full_bernoulli_dominance_and_blindness(self):
        for tv, expected in [(0, 307), (0.02, 853), (0.05, None)]:
            lab = lab_for(tv=tv)
            c = lab.compare(GOAL)
            p = lab.power(c, gain=0.2)
            self.assertEqual(p.shots, expected)
            self.assertEqual(lab.verify(p)["status"], "minimum" if expected else "blind")
            if not expected:
                with self.assertRaises(ValueError):
                    lab.start(p)
        lab = lab_for(allowed=[(2,)])
        plan = lab.power(lab.compare(GOAL), gain=0.2)
        self.assertEqual(plan.status, "blind")
        self.assertEqual(plan.witness["vary"], ["X0"])
        check(plan.dump())
        # Moving the detector into the missing basis invalidates this particular pair.
        changed = plan.dump()
        changed["allowed"].append([0])
        with self.assertRaises(ValueError):
            check(changed)

    def test_commuting_does_not_mean_one_product_setting(self):
        lab = Lab.empty(3, source="A", budget=600000, batch=600000)
        update = Update.between(
            "A", Circuit(3), Circuit(3).y(0).x(2), {"X0 X1": 0.25, "Z0 Z1": -0.25, "Y0 Y1 Z2": 0.005}
        )
        price = lab.power(update.select(lab, anchors=()).comparison, gain=0.005)
        self.assertEqual((price.status, price.shots), ("minimum", 506424))
        with tempfile.TemporaryDirectory() as root:
            filename = price.save(Path(root) / "power.json")
            checker = Path(__file__).resolve().parents[1] / "src/blackout/audit.py"
            report = subprocess.check_output(
                [sys.executable, "-ISB", str(checker), str(filename)], text=True
            )
            self.assertEqual(json.loads(report)["shots"], 506424)
        # Identical detector supports on independent wires can expose both
        # coordinates. The same lower-bound argument must then be refused.
        plain = Lab.empty(2, source="A")
        price = plain.power(plain.compare({"X0": 0.4, "X1": 0.6}), gain=0.2)
        self.assertEqual(price.status, "sufficient")
        forged = price.dump()
        forged.update(status="minimum", witness=dict(vary=["X0", "X1"], fixed=[]))
        with self.assertRaises(ValueError):
            check(forged)

    def test_omit_only_with_evidence(self):
        log = Shadows.from_qiskit(
            [{"00": 12000}], [[0, 0]], source="A", run="xx", provenance="simulation"
        )
        lab = Lab(log, budget=2000, batch=2000, allowed=[(2, 2)])
        query = lab.compare({"X0 X1": 0.9, "Z0 Z1": 0.1, "I": -0.9}, anchors=())
        offer = lab.power(query, gain=0.04)
        self.assertEqual(offer.terms, (("Z0 Z1", 0.1),))
        self.assertEqual(offer.status, "sufficient")
        check(offer.dump())
        received = lab.start(offer, seed=13)
        lab.resume(received.collect(lambda j: j.reply({"00": j.shots}, job="z")))
        self.assertEqual(lab.verify(lab.inspect())["decision"], "better")
        self.assertTrue(lab.verify(offer)["test_passed"])
        # No pilot, no permission to discard XX.
        empty = Lab.empty(2, source="A", allowed=[(2, 2)])
        unresolved = empty.compare({"X0 X1": 0.9, "Z0 Z1": 0.1, "I": -0.9}, anchors=())
        self.assertIsNone(empty.power(unresolved, gain=0.04).shots)

    def test_reject_counterfeit_price_or_measurement(self):
        lab = lab_for()
        price = lab.power(lab.compare(GOAL), gain=0.2)
        for key, change in (("shots", 306), ("critical", 0), ("tie", COINS - 1), ("prior", 400)):
            bad = price.dump()
            bad["test"][key] = change
            if key == "shots":
                bad["cost_ceiling"] = change
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(bad)
        for key in ("alpha", "terms", "bases", "witness", "cost_ceiling", "gain"):
            bad = price.dump()
            bad[key] = dict(
                alpha=0.25,
                terms=[["Z0", 0.6]],
                bases=[[1], [2]],
                witness=dict(vary=["X0"], fixed=[]),
                cost_ceiling=1,
                gain=0.0005,
            )[key]
            with self.subTest(field=key), self.assertRaises(ValueError):
                check(bad)
        real = lab_for(provenance="external-unverified")
        with self.assertRaises(ValueError):
            real.start(real.power(real.compare(GOAL), gain=0.2), seed=1)
        small = lab_for(budget=312, calibration_shots=3)
        large = small.power(small.compare(GOAL), gain=0.2)
        self.assertEqual(large.cost_ceiling, 313)
        self.assertFalse(large.affordable)
        with self.assertRaises(ValueError):
            small.start(large)

    def test_restored_cutoff_must_match_the_reserved_test(self):
        lab = lab_for()
        plan = lab.power(lab.compare(GOAL), gain=0.2)
        ticket = lab.start(plan, seed=42)
        doc = lab.dump()
        assigned = doc["pending"]
        assigned["critical"] -= 1
        assigned["token"] = fingerprint({k: v for k, v in assigned.items() if k != "token"})
        doc["sha256"] = fingerprint({k: v for k, v in doc.items() if k != "sha256"})
        with self.assertRaisesRegex(ValueError, "differs from the priced test"):
            Lab.from_dict(doc, lab.initial)
        match = Lab.from_dict(lab.dump(), lab.initial, expected=plan)
        self.assertEqual(match.pending.token, ticket.token)
        other = lab_for()
        other.start(plan, seed=43)
        with self.assertRaisesRegex(ValueError, "token"):
            Lab.from_dict(other.dump(), lab.initial, expected=ticket.token)

    def test_invalid_receipt_history_does_not_trigger_a_new_callback(self):
        lab = lab_for()
        trial = lab.start(lab.power(lab.compare(GOAL), gain=0.2), seed=43)
        first, last = trial.jobs
        calls = []

        def receive(job):
            calls.append(job.index)
            return job.reply({"0": job.shots}, job=job.token)

        for defect in ("orphan", "hole", "unexpected", "tampered"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / trial.token
                if defect != "orphan":
                    write(root / "assignment.json", trial.dump())
                if defect == "unexpected":
                    write(root / "1000.json", {})
                elif defect == "tampered":
                    write(root / f"{first.index}.json", last.reply({"0": last.shots}, job="wrong"))
                else:
                    write(root / f"{last.index}.json", last.reply({"0": last.shots}, job="arrived"))
                with self.assertRaises(ValueError):
                    trial.collect(receive, directory=tmp)
                self.assertEqual(calls, [])
                if defect == "orphan":
                    self.assertFalse((root / "assignment.json").exists())

    def test_interrupt_replay_and_reuse_with_erasures(self):
        for anytime in (True, False):
            lab = lab_for(calibration_shots=7, anytime=anytime)
            plan = lab.power(lab.compare(GOAL), gain=0.2)
            self.assertEqual(lab.verify(plan)["execution"], "not recorded")
            trial = lab.start(plan, seed=43)
            self.assertEqual(trial, lab.start(plan, seed=242))
            self.assertEqual(lab.verify(plan)["execution"], "assigned")
            self.assertEqual(Trial.from_dict(trial.dump(), 1), trial)
            called = []

            def receive(job, called=called):
                called.append(job.token)
                if len(called) == 2:
                    raise InterruptedError
                yes = int(job.shots * 0.68)
                self.assertIn("measure", job.qasm())
                return job.reply({"0": yes, "1": job.shots - yes - 2}, lost=2, job=job.token)

            with tempfile.TemporaryDirectory() as root:
                path = lab.save(Path(root) / "lab.json")
                with self.assertRaises(InterruptedError):
                    trial.collect(receive, directory=root)
                loaded = Lab.load(path, lab.initial)
                self.assertEqual(trial, loaded.pending)
                reply = loaded.pending.collect(receive, directory=root)
                self.assertEqual(called, [trial.jobs[i].token for i in (0, 1, 1)])
                self.assertEqual(trial.collect(receive, directory=root), reply)
                self.assertEqual(len(called), 3)
                for defect in ("short", "reorder", "reuse", "lost"):
                    wrong = deepcopy(reply)
                    if defect == "short":
                        wrong["parts"].pop()
                    elif defect == "reorder":
                        wrong["parts"].reverse()
                    elif defect == "reuse":
                        wrong["parts"][1]["job"] = wrong["parts"][0]["job"]
                    else:
                        wrong["lost"] += 1
                    with self.assertRaises(ValueError):
                        loaded.resume(wrong)
                    self.assertEqual(loaded.costs["total"], 0)
                decided = loaded.resume(reply)
            self.assertEqual(decided.status, "better")
            self.assertEqual(loaded.costs["total"], 321)
            self.assertEqual(loaded.costs["rows_with_loss"], 4)
            self.assertEqual(loaded.verify(plan)["charged"], 321)
            self.assertTrue(loaded.verify(plan)["test_passed"])
            self.assertTrue(loaded.verify(decided)["archive_matched"])
            restored = Lab.from_dict(loaded.dump(), loaded.initial)
            self.assertEqual(restored.ledger, loaded.ledger)
            self.assertEqual(restored.verify(plan)["execution"], "completed")
            for term in ("X0", "Y0", "Z0"):
                other = restored.compare({term: 1}, anchors=())
                self.assertEqual(other.direct, term != "Y0")
                restored.verify(other)
            for key in ("floor", "totals", "parts", "trial"):
                proof = decided.dump()
                batch = proof["proof"]["contract"]["batches"][0]
                if key == "floor":
                    batch["floor"] = 1
                elif key == "totals":
                    batch["totals"][0][1] += 2
                elif key == "parts":
                    proof["proof"]["constraints"][1]["parts"][0] -= 2
                else:
                    batch["trial"]["coin"] = 42
                with self.subTest(key=key), self.assertRaises(ValueError):
                    check(proof)
            with self.assertRaises(ValueError):
                loaded.start(plan)

    def test_reusing_a_locked_trial_in_an_ordinary_acquisition(self):
        log = Shadows(
            np.zeros((512, 2), dtype=int),
            np.full((512, 2), 2),
            source="src",
            run="aa",
            provenance="simulation",
        )
        lab = Lab.replay(
            log, pilot=128, select=lambda _: {"Z1": 1.0}, anytime=True, budget=2000, batch=1000
        )
        price = lab.power(lab.compare({"X0": 1}, anchors=()), gain=0.3)
        self.assertAlmostEqual(price.alpha, 0.00625)
        trial = lab.start(price, seed=41)
        c = lab.resume(trial.collect(lambda j: j.reply({}, lost=j.shots, job="lost")))
        self.assertFalse(lab.verify(price)["test_passed"])
        self.assertEqual(c.status, "unresolved")
        lab.verify(c)
        ticket = lab.ask(c)
        lab.verify(lab.forecast)
        x = lab.resume(ticket.reply({"00": 500, "01": 500}, job="later"))
        lab.verify(x)
        self.assertEqual(lab.costs["queries"], 2)
