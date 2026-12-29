"""An independent search over all subsets and a check of the calendar model."""

from __future__ import annotations

import json
import unittest
from copy import deepcopy
from decimal import Decimal as Dec
from decimal import localcontext
from fractions import Fraction as F
from itertools import combinations
from math import factorial
from pathlib import Path
from random import Random

from blackout.windows import P, design, from_calibration, minimum_lookback
from verify_windows import check, check_fit

ROOT = Path(__file__).resolve().parents[1]


def example(file):
    return json.loads((ROOT / file).read_text())


def spec(rows):
    return {"format": "blackout.windows/1", "isolation_ps": 10**18, "windows": rows}


class Windows(unittest.TestCase):
    def test_variable_lengths_and_weights(self):
        random = Random(109489)
        with localcontext() as ctx:
            ctx.prec = 72
            bonus = (Dec(2).sqrt() - 1) * P / 4
            for n in range(1, 10):
                for trial in range(32):
                    rows = []
                    for i in range(n):
                        t = random.randrange(12)
                        q = random.randrange(700_000_000_000, 850_000_000_000)
                        rows.append([t, t + random.randrange(6), q, random.randrange(1, 50)])
                    doc = design(spec(rows))
                    keep = check(doc)["uniform_indices"]

                    def value(sub):
                        return (sum(x[2] for x in sub) - bonus) / len(sub)

                    opt = None
                    for k in range(1, n + 1):
                        for subset in combinations(rows, k):
                            if all(a[1] < b[0] or b[1] < a[0] for a, b in combinations(subset, 2)):
                                opt = max(opt or Dec(-P), value(subset))
                    self.assertEqual(opt, value([rows[i] for i in keep]))
                    total = sum(x[3] for x in rows)
                    peak = max(sum(w for a, b, _, w in rows if a <= t <= b) for t in range(17))
                    self.assertEqual(peak, doc["given"]["covered_weight"])
                    self.assertLessEqual(
                        (sum(x[2] * x[3] for x in rows) - peak * bonus) / total, opt + Dec("1e-50")
                    )

    def test_overlap_and_tiny_differences(self):
        # Equal endpoints overlap. If the last source can arrive only one
        # tick later, both fresh systems cannot act on the same question.
        q = 810_000_000_000
        for end, n in ((3, 1), (2, 2)):
            cert = design(spec([[0, end, q, 1], [3, 7, q, 1]]))
            self.assertEqual(len(check(cert)["uniform_indices"]), n)
            self.assertEqual(cert["given"]["covered_weight"], 3 - n)
        # A one-trillionth preference on otherwise indistinguishable rows.
        rows = [[0, 0, q, 10**9], [0, 0, q + 1, 1], [1, 1, q, 1]]
        self.assertEqual(check(design(spec(rows)))["uniform_indices"], [1, 2])
        long = [[i, i, 750_000_000_000 + i, 1] for i in range(128)]
        self.assertEqual(len(check(design(spec(long)))["uniform_indices"]), 128)
        self.assertFalse(design(spec([[0, 0, q, 1], [2, 3, q, 2]]))["given"]["peak_before_any_close"])

    def test_lookback(self):
        plan = example("examples/memory/plan.json")
        for n, k, t in [(6579, 3, 130), (6236, 1, 0), (8192, None, None)]:
            r = minimum_lookback(plan, n)
            self.assertEqual((r["required_overlap"], r["minimum_ns"]), (k, t))
        # A positive truncated exponential series suffices to check log(200).
        upper = F(5298317367, 10**9)
        self.assertGreater(sum(upper**i / factorial(i) for i in range(41)), 200)

    def test_receiver_and_slack(self):
        cal = example("examples/memory/calibration.json")
        for slack, expected in [(0, 8), (29999, 8), (30000, 5), (145000, 4), (850000, 1)]:
            fit = from_calibration(cal, slack)
            self.assertEqual(len(check_fit(fit, cal)["uniform_indices"]), expected)
        with self.assertRaises(ValueError):
            from_calibration(cal, 2_000_000)
        fit = from_calibration(cal, 40000)
        fit["receiver"][0]["axes"][1] += 0.25
        with self.assertRaises(ValueError):
            check_fit(fit, cal)

    def test_sub_trillionth_decision(self):
        for q, verdict in [(801776695296, "hold"), (801776695297, "model clears")]:
            chosen = check(design(spec([[0, 0, q, 1], [1, 1, q, 1]])))
            self.assertEqual(chosen["decision"], verdict)
            self.assertLessEqual(chosen["margin_lower"], 0)

    def test_reject_missing_or_replaced_run(self):
        cal = example("examples/memory/calibration.json")
        fit = from_calibration(cal)
        for alternate in (
            {k: v for k, v in cal.items() if k != "run"},
            {**cal, "run": "  "},
            {**cal, "unrecognized": 0},
        ):
            with self.assertRaises(ValueError):
                from_calibration(alternate)
            with self.assertRaises(ValueError):
                check_fit(fit, alternate)
        with self.assertRaises(ValueError):
            check_fit(fit, {**cal, "run": "unrelated"})

    def test_bad_certificates(self):
        cal = example("examples/memory/calibration.json")
        proof = from_calibration(cal)["proof"]
        for keys, value in [
            (["price_numerators", 0, 1], 0),
            (["price_numerators", 0, 0], 0),
            (["price_numerators", 0, 2], True),
            (["given", "peak_ps"], -2),
            (["given", "fresh_upper"], 750_000_000_000),
            (["optimized", "uniform_indices"], [0, 0]),
            (["optimized", "decision"], "hold"),
            (["spec", "windows", 0, 3], 4),
        ]:
            bad = deepcopy(proof)
            target = bad
            for key in keys[:-1]:
                target = target[key]
            target[keys[-1]] = value
            with self.assertRaises(ValueError):
                check(bad)
        for row in [[0, 1, True, 1], [3, 2, 0, 1], [0, 10**18, 0, 2], [1, 1, P, 1], [0, 5, 0, 0]]:
            with self.assertRaises(ValueError):
                design(spec([row]))
            with self.assertRaises(ValueError):
                check({**proof, "spec": spec([row])})
