"""Causal checks for the two controllers with delayed classes."""

import copy
import unittest
from itertools import product
from math import exp
from random import Random

from blackout.dispatch import DEFAULT_FABRIC, Device
from blackout.online import Bank, Controller, online, route, timeline
from blackout.recency import anchor, intervals, recency
from blackout.trace import prepare


def population(n=140):
    return [(t * 100000 + i, i, (t // (1 if i else 3) + i) % 3) for t in range(n) for i in range(2)]


class LiveTests(unittest.TestCase):
    def test_feedback_early_duplicate_and_frozen_offer(self):
        frozen = [([1] * 6, [1] * 6)] * 16
        c = Controller(DEFAULT_FABRIC, frozen, 100, 3)
        snapshot = c.offer(1, 15)
        tape = [0.65, 0.3, 0.5, 0.4, 0.2, 0.8, 0.6, 0.1]
        draws = snapshot.draw(tape)
        costs = snapshot.losses(0, 0, -1)
        c.offer(2, 15)
        with self.assertRaises(ValueError):
            c.reveal(3, 1, 15, snapshot.keys, 0, 0)
        with self.assertRaises(ValueError):
            c.reveal(4, 1, 15, snapshot.keys[:-1], 0, 0)
        c.reveal(4, 1, 15, snapshot.keys, 0, 0)
        with self.assertRaises(ValueError):
            c.reveal(4, 1, 15, snapshot.keys, 0, 0)
        self.assertEqual(snapshot.draw(tape), draws)
        self.assertEqual(snapshot.losses(0, 0, -1), costs)
        self.assertLess(c.offer(4, 0).losses(0, 0, -1)[1], 0.5)
        self.assertIn(route(draws[0], 0, False), (-1, 1))
        with self.assertRaises(TypeError):
            route(draws[1], 0, True, remote_class=2)
        with self.assertRaises(ValueError):
            snapshot.draw([0] * 7)

    def test_factorization(self):
        state = Bank(3)
        options = list(product((1, -1), repeat=6))
        scores = [0] * 64
        rng = Random(89)
        for _ in range(41):
            x, y = rng.randrange(3), rng.randrange(3)
            s = rng.choice((1, -1))
            errors = [int(tab[x] * tab[3 + y] != s) for tab in options]
            weights = [exp(-0.5 * a) for a in scores]
            target = sum(n * p for n, p in zip(errors, weights)) / sum(weights)
            self.assertAlmostEqual(state.snapshot().loss(2 * x, 2 * y, s), target)
            state.update(2 * x, 2 * y, s)
            scores = [a + b for a, b in zip(scores, errors)]
            self.assertEqual(state.best(), min(scores))

    def test_hidden_current(self):
        t = population()
        paired = prepare(t, include_pairs=True)
        start = 100
        t[2 * start + 1] = t[2 * start + 1][:2] + (0,)
        other = prepare(t, include_pairs=True)
        old, new = [online(a, record=True) for a in (paired, other)]
        self.assertEqual(old["test_from"], start)
        self.assertEqual(old["patch"], new["patch"])
        for a, b in zip(old["events"][:3], new["events"][:3]):
            self.assertEqual(a["weights"], b["weights"])
            self.assertEqual(a["context"], b["context"])
        self.assertNotEqual(old["events"][3]["context"], new["events"][3]["context"])
        h, z = map(recency, (paired, other))
        for field in ("selection", "local_tables", "deployed_actions", "train_gate"):
            self.assertEqual(h[field], z[field])

    def test_delay_sparse_and_chronology(self):
        rng = Random(57)
        for lag in (1, 2, 3, 9):
            d = prepare(
                [e for e in population() if rng.random() < 0.8], delay_ms=lag * 100, include_pairs=True
            )
            timeline(d)
            rows = d["pairs"]
            observed = [h for a, b, h in intervals(d, 10, 106) for _ in range(a, b)]
            slow = []
            for t in range(10, 106):
                old = [e for e in rows if e[0] + lag <= t]
                slow.append(9 if not old else 3 * (old[-1][2] // 2) + old[-1][3] // 2)
            self.assertEqual(observed, slow)
            a = online(d)
            self.assertLessEqual(a["misses"], a["guarantee"] + 1e-8)
            tamper = copy.deepcopy(d)
            tamper["pairs"].pop(0)
            with self.assertRaises(ValueError):
                timeline(tamper)
            tamper = copy.deepcopy(d)
            tamper["pairs"][0][1] = (tamper["pairs"][0][1] + 1) % 16
            with self.assertRaises(ValueError):
                timeline(tamper)

    def test_all_pivot_crosses(self):
        p = anchor(DEFAULT_FABRIC, [([1] * 6, [1] * 6)])
        for i, j, x, y in product(range(3), repeat=4):
            if i == x or j == y:
                a, b = p[3 * x + y]
                self.assertEqual(a[2 * i] * b[2 * j], DEFAULT_FABRIC[i][j])

    def test_current_and_disabled_supply(self):
        d = prepare(population(), delay_ms=3, include_pairs=True)
        for f in [online, recency]:
            self.assertEqual(f(d)["protocol"], "current-message")
            self.assertEqual(f(d)["misses"], 0)
        d = prepare(population(), include_pairs=True)
        for device in (Device(supply_hz=0), Device(measure_us=4000), Device(offer_price=10)):
            r = recency(d, device)
            self.assertEqual(r["hybrid"]["pairs"], 0)
            self.assertEqual(r["hybrid"]["misses"], r["local"])

    def test_no_rounding_gain(self):
        cases = [(2, 2), (0, 0), (2, 2), (0, 2), (2, 2), (1, 0), (2, 2), (1, 2)]
        data = prepare(
            [(t * 100000, i, x) for t in range(112) for i, x in enumerate(cases[t % 8])],
            delay_ms=100,
            include_pairs=True,
        )
        device = Device(visibility=0.7071067811, readout=0, hold_us=0)
        r = recency(data, device, allow_patch=False)
        self.assertEqual(r["capacity"]["noisy_strategy"], 4)
        self.assertTrue(any(c["selective"] == "unresolved" for c in r["capacity"]["contexts"]))
        self.assertFalse(any(c["selective"] == "advantage" for c in r["capacity"]["contexts"]))

    def test_inconsistent_timeline_preserving_counts(self):
        from verify_lab import read

        for ds, a, b in [("llm", 2755, 2913), ("azure", 72000, 88033)]:
            d = read("data/" + ds + "-windows.json")
            d["pairs"] = read("data/" + ds + "-pairs.json")
            timeline(d)
            p, q = [r for r in d["pairs"] if r[0] in (a, b)]
            p[2:], q[2:] = q[2:], p[2:]
            with self.assertRaisesRegex(ValueError, "busy"):
                timeline(d)

    def test_false_evidence(self):
        from verify_lab import read
        from verify_noise import replay as audit

        d = read("results/recency.json")["llm_fixed"]
        data = read("data/llm-windows.json")
        timed = read("data/llm-pairs.json")
        for trial in (
            {"local_tables": []},
            {"availability": 0.3},
            {"fabric": []},
            {"device": {**d["device"], "price": 0}},
            {"train_gate": []},
            {"validation_gate": {**d["validation_gate"], "net": 2}},
        ):
            with self.assertRaises(ValueError):
                audit("llm", data, timed, {**d, **trial}, False)
        with self.assertRaises(ValueError):
            audit("llm", {**data, "delay_ms": 1}, timed, d, False)
