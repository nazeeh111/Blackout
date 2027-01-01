import itertools
import tempfile
import unittest
from pathlib import Path

from blackout import Circuit, Lab, Parities, ParityLog, Shadows, verify_deployment
from blackout.forte import Forte, _histogram, forte
from blackout.verify import check


class TestAlignment(unittest.TestCase):
    def test_mixed_detector_axes_and_classical_decode(self):
        log = Shadows.from_qiskit(
            [{"0100": 750, "1011": 250}], [[0, 1, 2, 0]], source="mixed", run="initial"
        )
        lab = Lab(log, max_rank=1)
        terms = {"X0 Y1": 0.25, "Y1 Z2": -0.125, "Z2 X3": -0.75}
        fit = lab.align(terms)
        check(fit.dump())
        self.assertAlmostEqual(fit.worst_gain, fit.optimum)
        self.assertGreater(fit.optimum, 2.0)
        # A simultaneous reversal of all three edges can be achieved
        # despite their overlapping support.
        # Wire zero was left fixed. The expected logical output
        # is 0,1,1,1, so its three parity signs are -, +, +.
        self.assertEqual(fit.decode("0100"), "1110")
        self.assertEqual(fit.decode(fit.decode("0100")), "0100")
        decision = fit.select(lab)
        self.assertTrue(decision.accepted)
        self.assertIn("z q[", decision.selected.qasm())
        with tempfile.TemporaryDirectory() as root:
            path = decision.export(Path(root) / "cal")
            self.assertEqual(verify_deployment(path)["selected"], "candidate")
        for key, value in [("mask", "1111"), ("optimum", 20.0), ("circuit", Circuit(4).serialize())]:
            doc = fit.dump()
            doc[key] = value
            with self.assertRaises(ValueError):
                check(doc)

    def test_small_box_against_exhaustive_best_signs(self):
        rows = [
            Parities(f"p{i}", f"Z{i} Z{i + 1}", x, 1000 - x) for i, x in enumerate([999, 518, 200, 951])
        ]
        lab = Lab(ParityLog("test", 5, tuple(rows)), max_rank=1)
        terms = {r.word: w for r, w in zip(rows, [0.3, 0.15, -0.35, 0.2], strict=True)}
        fit = lab.align(terms)
        nominal = lab.align(terms, empirical=True)
        self.assertLess(nominal.worst_gain, fit.worst_gain)
        check(nominal.dump())
        box = {v["word"]: (v["lower"], v["upper"]) for v in fit.comparison.proof["constraints"]}
        best = max(
            min(
                sum(
                    c * (1 - signs[j] * signs[j + 1]) * m
                    for j, (c, m) in enumerate(zip(terms.values(), corner, strict=True))
                )
                for corner in itertools.product(*(box[k] for k in terms))
            )
            for signs in itertools.product([-1, 1], repeat=5)
        )
        self.assertAlmostEqual(best, fit.optimum)
        self.assertAlmostEqual(fit.worst_gain, best)
        with self.assertRaisesRegex(ValueError, "independent"):
            lab.align({"Z0": 1, "Z1": 1, "Z1 Z0": 1})
        with self.assertRaisesRegex(ValueError, "axis"):
            lab.align({"Z0 Y4": 1, "X4 Z1": 1})

    def test_exact_paulis(self):
        for a, b in itertools.product("XYZ", repeat=2):
            op = getattr(Circuit(1), a.lower())(0)
            self.assertEqual(Circuit.from_dict(op.serialize()).serialize(), op.serialize())
            m = op.compile([b + "0"])
            self.assertEqual(m.words, (b + "0",))
            self.assertEqual(float(m._evaluate([])[0][0]), 1 if a == b else -1)

    def test_histogram_adapter(self):
        hist = _histogram({"1": 0.4, "4": 0.6}, 3, 100)
        self.assertEqual(hist, (("001", 40), ("100", 60)))
        for bad in [{"1": 0.597, "2": 0.403}, {"9": 1}, {"1": 0.23}]:
            with self.assertRaises(ValueError):
                _histogram(bad, 3, 100)
        record = Forte(0, "test", "demo", 3, (hist,) * 2)
        self.assertEqual(record.log(0).coverage("Z0").signed, 20)
        self.assertEqual(record.balanced(seed=10).shape, (100, 2))
        with self.assertRaises(ValueError):
            forte(Path(__file__))
