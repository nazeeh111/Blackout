"""Regression and counterexample checks for the fitted instruments and clocks."""

from __future__ import annotations

import json
import unittest
from copy import deepcopy
from fractions import Fraction as F
from itertools import permutations, product
from pathlib import Path
from random import Random

from blackout.clock_design import design, stars
from blackout.instrument import compile_instrument, inspect, score
from blackout.noise import selective
from verify_design import check, series
from verify_noise import certify_file

ROOT = Path(__file__).resolve().parents[1]


class NoisyTests(unittest.TestCase):
    def test_selective_orbit(self):
        m = [[4, 4, 1], [4, -4, 0], [0, 0, 60]]
        r = selective(m, "9/10")
        classical, lower, upper = certify_file(r)
        self.assertEqual(classical, F(73, 77))
        self.assertLess(F(r["all_spin_upper"]), classical)
        self.assertGreater(lower, classical)
        self.assertLess(upper - lower, F(1, 10**6))
        self.assertEqual(r["selected"], [0, 1, 3, 4])
        close = selective(m, "0.79")
        self.assertEqual(close["decision"], "tie")
        certify_file(close)
        ideal = selective(m, 1)
        certify_file(ideal)
        self.assertEqual(len(ideal["selected"]), 6)

    def test_incomplete_noisy_proof(self):
        r = selective([[4, 4, 1], [4, -4, 0], [0, 0, 60]], "4/5")
        self.assertTrue(r["additional"])
        for field, bad in (
            ("selected", []),
            ("upper", r["local"]),
            ("visibility", "0"),
            ("additional", []),
            ("actions", [1] * 6),
            ("support_patterns", 0),
        ):
            with self.assertRaises(ValueError, msg=field):
                certify_file({**r, field: bad})

    def test_random_noisy_programs(self):
        rng = Random(509)
        for k in range(40):
            m = [[rng.randrange(-5, 8) for _ in range(1 + (k // 4) % 4)] for _ in range(1 + k % 4)]
            m[0][0] = 1
            c, lw, up = certify_file(selective(m, F(k, 39)))
            self.assertTrue(0 <= c <= lw <= up <= 1)
        with self.assertRaises(ValueError):
            selective([[1]], "1.01")
        with self.assertRaises(ValueError):
            selective([[1] * 7], 0)

    def test_measured_table(self):
        dataset = json.loads((ROOT / "results/instruments.json").read_text())
        m = [[4, 4, 1], [4, -4, 0], [0, 0, 60]]
        for dev in ("fez", "torino"):
            r = dataset["transfer"][dev]
            source = r["program"]["table"]
            a = compile_instrument(m, source)
            self.assertEqual(inspect(source)["local"], dev == "torino")
            self.assertEqual(score(m, r["evaluation"], a["controllers"]), F(r["fixed_plan_projection"]))
            self.assertEqual(a["decision"], "candidate" if dev == "fez" else "local")

    def test_all_binary_correlation_vertices(self):
        for bits in product((0, 1), repeat=4):
            model = inspect(
                dict(format="blackout.instrument/1", total=[1] * 4, same=list(bits), invert=False)
            )
            self.assertEqual(model["local"], sum(bits) % 2 == 0)
            self.assertEqual(model["best_score"], "3/4" if model["local"] else "1")
        with self.assertRaises(ValueError):
            inspect(dict(format="blackout.instrument/1", total=[1] * 4, same=[2] * 4, invert=False))


class DeadlineTests(unittest.TestCase):
    def test_hidden_clock_switch(self):
        for m in (1, 2, 3, 4):
            d = stars(m)
            y = series(d)
            self.assertEqual(F(y["optimal_units"]), F(m, m + 1))
            self.assertEqual(F(d["crossed"]["margin_units"]), 1 - F(1, m))
            self.assertEqual(F(d["aligned"]["margin_units"]), 0)

    def test_design_dual(self):
        spec = dict(rows=[1, 2, 3], columns=[1, 2, 3], bonus=[[1, 1, 0], [0, 1, 1], [1, 1, 1]])
        x = design(spec)
        s = check(x)
        scores = [
            sum(F(x["mass"][i][j]) for i, j in enumerate(order)) for order in permutations(range(3))
        ]
        self.assertEqual(F(s["protected_mass"]), max(scores) / 6)
        for key in ("mass", "adversary", "left_cover", "prices"):
            bad = deepcopy(x)
            if key in ("mass", "adversary"):
                bad[key][0][0] = "-1"
            else:
                bad[key][0] = "-500"
            with self.assertRaises(ValueError):
                check(bad)

    def test_forbidden_cells(self):
        spec = dict(rows=[1, 2], columns=[2, 1], bonus=[[None, 1], [1, None]])
        self.assertEqual(check(design(spec))["optimal_units"], "0")
        with self.assertRaises(ValueError):
            design({**spec, "columns": [1, 2]})
        with self.assertRaises(ValueError):
            design({**spec, "rows": [False, 3]})
        with self.assertRaises(ValueError):
            design({**spec, "bonus": [[1, 1], [1, 1.01]]})

    def test_long_price_and_shape(self):
        N = 10**35
        doc = design(
            {
                "rows": [3, 2],
                "columns": [2, 3],
                "bonus": [[f"1/{N + 1}", f"1/{N + 3}"], [None, f"1/{N + 7}"]],
            }
        )
        self.assertGreater(max(map(len, doc["prices"])), 200)
        check(doc)
        for bonus in ({"1": [0]}, ["1"], [["4e999999999"]]):
            bad = dict(rows=[1], columns=[1], bonus=bonus)
            with self.assertRaises(ValueError):
                design(bad)
            with self.assertRaises(ValueError):
                check({**doc, "spec": bad})

    def test_long_integer_transport(self):
        from blackout.clock_design import _text
        from verify_design import rational

        q = F(10**5649 + 17, 10**5581 + 37)
        self.assertEqual(q, rational(_text(q)))

    def test_bad_local_coordinates(self):
        from verify_instruments import statistics

        key = "torino_blocked_static"
        record = json.loads((ROOT / "results/instruments.json").read_text())["series"][key]
        data = json.loads((ROOT / "data/ibm.json").read_text())["series"][key]
        for mutation in ({"coordinates": ["3", "0", "0", "0"]}, {"l1": "3"}):
            with self.assertRaises(ValueError):
                statistics(data, {**record, "frame": {**record["frame"], **mutation}})
