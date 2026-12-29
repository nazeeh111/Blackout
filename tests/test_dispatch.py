import json
import unittest
from collections import Counter
from pathlib import Path
from random import Random

from blackout.dispatch import (
    DEFAULT_FABRIC,
    Device,
    alternatives,
    merge,
    replay,
    wait_cost,
    wait_plan,
)
from blackout.trace import prepare, read_custom, validate

ROOT = Path(__file__).resolve().parents[1]


class TestDispatch(unittest.TestCase):
    def setUp(self):
        self.data = prepare(read_custom(ROOT / "data/example.csv"))

    def test_history_boundaries(self):
        data = prepare([(0, 0, 1), (1, 0, 0), (10, 1, 2), (400000, 0, 1), (400001, 1, 1)], blocks=5)
        self.assertEqual(data["lag"], 3)
        self.assertEqual(data["blocks"][0], [[15, 2, 4, 1]])
        self.assertEqual(data["blocks"][3], [[6, 6, 6, 1]])
        self.assertEqual(data["blocks"][4], [[15, 2, 2, 1]])

    def test_sparse_aggregation_against_direct(self):
        rng = Random(107)
        for lag in (1, 2, 3, 4, 11):
            X = [(rng.randrange(2000000), rng.randrange(2), rng.randrange(3)) for _ in range(13)]
            data = prepare(X, frame_ms=50, delay_ms=lag * 50, span_ms=2000)
            cells = {}
            for time, i, x in sorted(X, key=lambda e: e[0]):
                cells.setdefault((time // 50000, i), x)
            expected = [Counter() for _ in range(7)]
            for t in range(40):
                a, b = [
                    cells.get((t, i), 3) * 2 + int((t - 1, i) in cells and (t, i) in cells)
                    for i in (0, 1)
                ]
                g = 4 * cells.get((t - lag, 0), 3) + cells.get((t - lag, 1), 3)
                expected[t * 7 // 40][g, a, b] += 1
            self.assertEqual([merge([b]) for b in data["blocks"]], expected)

    def test_wait(self):
        t = prepare(read_custom(ROOT / "data/example.csv"), delay_ms=1)
        r = replay(t, include_plan=True)
        self.assertTrue(r["can_wait"])
        self.assertEqual(r["policies"]["protocol"], "current-message")
        self.assertEqual(r["classical"]["misses"], 0)
        for _, m in alternatives(DEFAULT_FABRIC):
            self.assertEqual(wait_cost(merge(t["blocks"]), m, wait_plan(m)), 0)

    def test_guard_and_price(self):
        t = prepare(read_custom(ROOT / "data/example.csv"), delay_ms=102)
        r = replay(t, guard_blocks=1)
        self.assertTrue(r["late_update"])
        with self.assertRaises(ValueError):
            replay(t, guard_blocks=2)
        self.assertEqual(replay(self.data, Device(supply_hz=0))["hybrid"]["pairs"], 0)
        self.assertEqual(replay(self.data, Device(measure_us=4000))["hybrid"]["pairs"], 0)
        self.assertEqual(replay(self.data, Device(offer_price=2))["hybrid"]["offers"], 0)
        with self.assertRaises(ValueError):
            replay(self.data, Device(launch_us=4100))
        with self.assertRaises(ValueError):
            Device(visibility=float("nan"))

    def test_csv_validation(self):
        from io import StringIO

        from blackout.trace import parse_custom

        for bad in ["-1", "0.0007", "1e-5", "Infinity", "NaN", ""]:
            with self.assertRaises(ValueError):
                list(parse_custom(StringIO("time_ms,side,class\n" + bad + ",B,1\n")))
        self.assertEqual(
            list(parse_custom(StringIO("time_ms,side,class\n13.094,B,0\n"))), [(13094, 1, 0)]
        )

    def test_postselection_rejected(self):
        self.data["blocks"][0][0][3] -= 1
        with self.assertRaises(ValueError):
            validate(self.data)

    def test_blindness_to_test_outcomes(self):
        def data(s):
            result = []
            for t in range(700):
                for i in range(2):
                    c = (t // (3 if i else 1)) % 3
                    if t >= 500 and i:
                        c = (c + s) % 3
                    result.append((t * 100000, i, c))
            return prepare(result)

        a, b = (replay(data(s), include_plan=True) for s in (0, 1))
        self.assertEqual(a["policies"], b["policies"])
        self.assertEqual(a["classical"]["patch"], b["classical"]["patch"])
        self.assertNotEqual(a["test"]["paired"], 0)

    def test_published_selection(self):
        for file, base, edited in [("azure", 987, 100), ("llm", 55, 24)]:
            trace = json.loads((ROOT / f"data/{file}-windows.json").read_text())
            r = replay(trace)
            self.assertEqual(r["classical"]["misses"], edited)
            self.assertEqual(r["candidates"][0]["test"], base)
            self.assertEqual(r["classical"]["patch"], "2,3")
            self.assertEqual(r["hybrid"]["pairs"], 0)
