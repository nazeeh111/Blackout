"""Failure probes for delayed-choice operation and no-signalling wirings."""

import copy
import io
import json
import math
import unittest
from fractions import Fraction
from itertools import product
from pathlib import Path
from random import Random

from blackout.receiver import PRECISION, design, evaluate, fit, fixed_cap, guess_mass, train
from blackout.trials import HEADER, audit, csv_rows
from blackout.wiring import constraint, layout, run, wing
from verify_memory import check_inputs

HERE = Path(__file__).resolve().parents[1] / "examples" / "memory"
SOURCE = json.loads((HERE / "calibration.json").read_text())
PLAN = json.loads((HERE / "plan.json").read_text())


class TestWiring(unittest.TestCase):
    def test_every_input_and_local_order(self):
        rng = Random(19)
        for k in [2, 3, 4]:
            for m in range(k * (k - 1) + 1):
                shape = layout(k, m)
                self.assertEqual(sum(n - int(n > i) for i, n in enumerate(shape)), m)
                for i, j, x, y in product(range(k), range(k), [0, 1], [0, 1]):
                    for order in ("clock", "left", "right", "random"):
                        a, b = run(shape, i, j, x, y, rng, order=order)
                        self.assertEqual(a ^ b, (x * y if j < shape[i] else 0))
        for bad in [True, -1, 241]:
            with self.assertRaises(ValueError):
                layout(16, bad)

    def test_no_input_before_call(self):
        queried = []
        pilot = wing(layout(5, 11), 2, lambda: queried.append(2) or 1)
        first = next(pilot)
        while first[0] < 2:
            self.assertFalse(queried)
            self.assertEqual(first[2][:2], (0, 0))
            first = pilot.send(0)
        self.assertEqual(queried, [2])
        self.assertEqual(first[2][:2], (1, 1))

    def test_first_endpoint_always_uniform(self):
        codes = list(product((0, 1), repeat=3))
        for a, b in product(codes, repeat=2):
            f = constraint(a, b)
            self.assertEqual(sorted([f ^ r for r in (0, 1)]), [0, 1])


class TestReceiver(unittest.TestCase):
    def test_ideal_and_no_visible_pairs(self):
        self.assertTrue(0.7569035 < fixed_cap(15) / PRECISION < 0.7569036)
        self.assertEqual(guess_mass([[3, 3], [1, 1]]), Fraction(1, 2))
        self.assertEqual(guess_mass([[0, 6, 1], [2, 0, 1], [2, 0, 0]]), Fraction(9, 12))
        data = copy.deepcopy(SOURCE)
        for row in data["slots"]:
            row["probes"] = [[2, 2, 0, 2], [1, 2, 1, 2], [1, 2, 1, 2], [2, 2, 0, 2]]
        a = train(fit(data), 8)
        self.assertEqual(len(a["late"]), 17)
        self.assertAlmostEqual(a["model_score"], 0.5 + math.sqrt(2) / 4)
        for row in data["slots"]:
            row["probes"] = [[1, 2, 1, 2]] * 4
        self.assertEqual(design(data)["decision"], "hold")

    def test_common_early_physics(self):
        d = copy.deepcopy(SOURCE)
        d["slots"] = d["slots"][:2]
        for slot, diag, off in zip(
            d["slots"], [[10, 10, 2, 10], [10, 10, 0, 10]], [[6, 10, 6, 10], [5, 10, 5, 10]]
        ):
            slot["probes"] = [diag, off, off, diag]
        fields = fit(d)
        self.assertAlmostEqual(fields[1]["offset"], 0.2)
        self.assertAlmostEqual(fields[1]["tensor"][0], 0.8)
        self.assertAlmostEqual(fields[2]["tensor"][0], 0.8)
        d["slots"][0]["probes"] = [[2, 2, 0, 2]] * 4
        self.assertAlmostEqual(fit(d)[1]["scale"], 0.5)
        self.assertAlmostEqual(evaluate(fit(SOURCE), PLAN["early"], PLAN["late"]), PLAN["model_score"])
        self.assertLess(PLAN["model_optimality_gap"], 0.000013)

    def test_no_late_slot_and_no_tampering(self):
        for change in [
            dict(deadline_ns=100),
            dict(slots=SOURCE["slots"] * 2),
            dict(slots=[{"slot": True, "probes": SOURCE["slots"][0]["probes"]}]),
        ]:
            with self.assertRaises(ValueError):
                fit({**SOURCE, **change})
        with self.assertRaises(ValueError):
            design({**SOURCE, "isolation_ns": 170})
        altered = copy.deepcopy(PLAN)
        altered["late"]["1"][0] += 0.002
        with self.assertRaises(ValueError):
            audit(SOURCE, altered, [])
        with self.assertRaises(ValueError):
            audit(SOURCE, {**PLAN, "bet_per_trillion": 1}, [])

    def test_chronological_fallback(self):
        plan = {**PLAN, "attempts": 3}
        rows = [
            (1, 1, 0, 1, 1, -1, 1, 71, 170),
            (2, 2, 1, 1, 0, 0, 0, -1, -1),
            (3, 4, 1, 1, 1, 0, -1, -1, 470),
        ]
        result = audit(SOURCE, plan, rows)
        self.assertEqual(result["late_outputs"], 1)
        self.assertEqual(result["unavailable"], 1)
        self.assertEqual(result["missing_detector_outputs"], 1)
        self.assertEqual(result["wins"], 2)
        self.assertIs(result["physical_evidence_verified"], False)
        for broken in [
            rows[1:],
            rows[:-1],
            [*rows, rows[-1]],
            [(1, 1, 0, 1, 1, -1, 1, 70, 99), *rows[1:]],
            [(1, 3, 0, 1, 1, 1, 1, 1, 320), *rows[1:]],
            [(1, 1, 0, 1, 0, -1, 1, 70, 170), *rows[1:]],
        ]:
            with self.assertRaises(ValueError):
                audit(SOURCE, plan, broken)

    def test_untrusted_schedule_flag(self):
        rows = ((i, 1, 0, 0, 1, 1, 1, 1, 101) for i in range(1, 513))
        audited = audit(SOURCE, {**PLAN, "attempts": 512}, rows)
        self.assertIsNotNone(audited["first_crossing"])
        self.assertEqual(audited["conditional_test"], "check-inputs")
        for bad in ["wrong", HEADER + "\n1,2,3,4\n", HEADER + "\n1,1,0,0,1,1,1,1,1.1"]:
            with self.assertRaises(ValueError):
                list(csv_rows(io.StringIO(bad)))

    def test_release_ledger_and_skewed_variant(self):
        with (HERE / "cpu.csv").open(newline="") as f:
            rows = list(csv_rows(f))
        report = audit(SOURCE, PLAN, rows, source="cpu-simulation")
        self.assertEqual(report["wins"], 6579)
        self.assertEqual(report["first_crossing"], 561)
        self.assertTrue(0.0221 < report["additive_tolerance"] < 0.0222)
        original = [r[1:4] for r in rows]
        fake = []
        for i, row in enumerate(rows):
            seq, j, x, y, h, a, b, ta, tb = row
            if i >= 500:
                pj, px, py = fake[-1][1:4]
                keep = original[i] == original[i - 1]
                slot = pj if keep else 2 if (pj, px, py) == (1, x, y) else 1
                if tb != -1:
                    tb += (slot - j) * PLAN["step_ns"]
                j = slot
            fake.append((seq, j, x, y, h, a, b, ta, tb))
        changed = audit(SOURCE, PLAN, fake, source="cpu-simulation")
        self.assertEqual(report["wins"], changed["wins"])
        self.assertEqual(report["recurring_inputs"], changed["recurring_inputs"])
        self.assertEqual(changed["conditional_test"], "check-inputs")
        check_inputs(original, PLAN["slots"], report)
        with self.assertRaisesRegex(ValueError, "input frequency"):
            check_inputs([r[1:4] for r in fake], PLAN["slots"], report)
