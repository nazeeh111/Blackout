"""Concrete counterexamples found during independent design review."""

import unittest
from copy import deepcopy
from dataclasses import replace

from blackout import Circuit, Lab, Parities, ParityLog, Shadows, Update
from blackout._confidence import parity_interval
from blackout.audit import check
from blackout.experiment import Batch


class TestRegression(unittest.TestCase):
    def test_identity_rounding_and_fallback(self):
        s = Shadows.from_qiskit([{"0": 750, "1": 250}], [[2]], source="s", run="r")
        lab = Lab(s)
        fit = lab.fit(Circuit(1).ry(0, "t"), "Z0", [2.8])
        self.assertGreater(fit.robust_loss, 0.23)
        self.assertFalse(fit.select(lab).accepted)
        c = Circuit(1)
        for _ in range(2):
            c.ry(0, 0.3).ry(0, -0.3)
        for scale, counts in [(1e8, {"0": 10000}), (1.0, {"0": 750, "1": 250})]:
            lab = Lab(Shadows.from_qiskit([counts], [[2]], source="s", run="r"))
            update = Update.between("s", Circuit(1), c, {"Z0": scale})
            d = update.select(lab)
            self.assertFalse(d.accepted)
            self.assertEqual(check(d.comparison.dump())["decision"], "unresolved")

    def test_exact_endpoint(self):
        lab = Lab.empty(1, source="s")
        for c in [1.0e-13, 1.0e-10, 1.0, 1.0e6]:
            self.assertEqual(check(lab.compare({"I": c}).dump())["decision"], "better")
            doc = lab.compare({"I": c}, margin=c).dump()
            check(doc)
            doc["lower"] += c * 1.0e-13
            doc["upper"] += c * 1.0e-13
            doc["status"] = "better"
            with self.assertRaises(ValueError):
                check(doc)
        doc = lab.compare({"I": 1.0e8, "Z0": 1.0e8}).dump()
        doc["proof"]["witness"]["bounds"][0] = -1.0e8 + 0.005
        doc["lower"] = 1.0e8 + doc["proof"]["witness"]["bounds"][0]
        doc["status"] = "better"
        with self.assertRaises(ValueError):
            check(doc)

    def test_range_tampering_and_tiny_valid_query(self):
        lab = Lab.empty(1, source="s", budget=500, batch=500, steps=4)
        ticket = lab.ask(lab.compare({"Z0": 1.0e-13}))
        q = abs(ticket.terms[0][1])
        for a, b in [(-1.0e-16, 1.0e-16), (0.009 * q, 0.011 * q)]:
            bad = replace(ticket, minimum=a, maximum=b)
            with self.assertRaises(ValueError):
                Batch.from_dict(bad.dump(), 1)
        forecast = lab.forecast
        check(forecast.dump())
        after = lab.resume(ticket.reply_parity(250, 250, job="r"))
        self.assertLessEqual(after.upper - after.lower, forecast.guaranteed_width)
        check(after.dump())

    def test_credit_and_bias(self):
        lab = Lab.empty(2, source="s", budget=10000, batch=10000, allowed=[(0, 2)], tv=0.1)
        t = lab.ask(lab.compare({"X0": 1.0}))
        lab.resume(t.reply({"00": 3000, "01": 3000, "10": 2000, "11": 2000}, job="q"))
        with self.assertRaises(AttributeError):
            lab.tv = 0.0
        d = lab.compare({"Z1": 1.0, "I": -0.01}, anchors=["X0"])
        self.assertEqual(d.status, "unresolved")
        check(d.dump())
        malformed = d.dump()
        malformed["proof"]["contract"]["tv"] = 0.0
        with self.assertRaises(ValueError):
            check(malformed)
        log = ParityLog("s", 2, (Parities("init", "Z0", 5 * 10**11, 5 * 10**11),))
        lab = Lab(log, budget=100, allowed=[(2, 2)])
        t = lab.ask(lab.compare({"Z1": 1}, anchors=["Z0"]))
        d = lab.resume(t.reply({"00": 100}, job="b"))
        check(d.dump())

    def test_joint_and_score_agree(self):
        lab = Lab.empty(2, source="s", budget=500, allowed=[(2, 2)])
        ticket = lab.ask(lab.compare({"Z0": 1.0, "Z1": 0.7, "Z0 Z1": 0.1}))
        lab.resume(ticket.reply({k: 125 for k in ("00", "01", "10", "11")}, job="r"))
        doc = lab.compare({"I": 0.01}, anchors=["Z0", "Z1"]).dump()
        check(doc)
        for update_both in [False, True]:
            tamper = deepcopy(doc)
            rows = tamper["proof"]["constraints"]
            first = rows[0]
            self.assertEqual(len(first["signed"]), 3)
            first["signed"][0] = 2
            if update_both:
                term = first["batch"]["terms"][0][0]
                r = next(s for s in rows if s.get("word") == term)
                r["signed"] = 2
                r["lower"], r["upper"] = parity_interval(2, len(term.split()), 500, 2, 0, 0.0, 0.05 / 4)
            with self.assertRaises(ValueError):
                check(tamper)

    def test_big_and_lost_counts(self):
        for n, c in [
            (1001, [9.0e5, 7.3e5, 1.3e5]),
            (10**9, [0.9109759624491242, 0.939268997363764, 0.5822275730589491]),
        ]:
            lab = Lab.empty(2, source="s", budget=n, batch=n, steps=48, allowed=[(2, 2)])
            t = lab.ask(lab.compare(dict(zip(["Z0", "Z1", "Z0 Z1"], c, strict=True)), anchors=[]))
            d = lab.resume(t.reply({"00": n}, job="a"))
            self.assertEqual(check(d.dump())["decision"], "better")
        lab = Lab.empty(1, source="s", budget=500)
        t = lab.ask(lab.compare({"Z0": 1.0}))
        d = lab.resume(t.reply({}, lost=500, job="a"))
        self.assertFalse(d.direct)
        self.assertEqual(check(d.dump())["decision"], "unresolved")
