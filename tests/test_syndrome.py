"""One compressed message must work before the query is known."""

import itertools
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from blackout import Decoder, SyndromeLog, verify_deployment
from blackout.audit import check
from blackout.datasets import phoenix


def perfect(*, axes="XYZ", n=1024, lost=0, tv=0):
    tables = {}
    for axis in axes:
        for label in (0, 1):
            counts = {}
            for s in range(4):
                low, high = s % 2, s // 2
                raw = label ^ {"X": low, "Y": low ^ high, "Z": high}[axis]
                counts[f"{raw}{s:02b}"] = n
            tables[axis + str(label)] = counts
    return SyndromeLog.from_counts(tables, source="synthetic", lost={k: lost for k in tables}, tv=tv)


class TestSyndrome(unittest.TestCase):
    def test_ideal_phase_boundary_without_assuming_the_code(self):
        log = perfect()
        for mix in [(1, 1, 1), (2, 1, 1), (2, 2, 1), (1, 8, 1), (1, 0, 0), (0, 1, 1)]:
            state = 0.5 + 0.5 * max(mix) / sum(mix)
            for mode, expected in [("frame", state), ("readout", max(0.75, state))]:
                model = log.fit(mode=mode, mix=mix)
                proof = log.challenge(model, against=mode, mix=mix)
                self.assertAlmostEqual(proof.best[0], expected)
                self.assertAlmostEqual(proof.accuracy[0], expected)
                self.assertEqual(log.verify(proof)["decision"], "unresolved")
                for axis in "XYZ":
                    for s in range(4):
                        self.assertEqual(model.encode(s % 2, s // 2), model.encoding[s])
                        for bit in (0, 1):
                            self.assertIn(model.decode(model.encoding[s], axis, bit), (0, 1))

    def test_window_matches_every_pointwise_frame_contest(self):
        log = perfect()
        d = log.fit()
        for j, axis in enumerate("XYZ"):
            a, b = log.window(d, axis=axis)
            self.assertLess(a, 1 / 3)
            self.assertGreater(b, 1 / 3)
            for t in np.linspace(0, 1, 31):
                weights = [(1 - float(t)) / 2] * 3
                weights[j] = float(t)
                actual = log.challenge(d, mix=weights)
                self.assertEqual(actual.status == "better", a < t < b)
        self.assertIsNone(log.window(d, bits=2))

    def test_transfer_from_only_x_and_z_to_unseen_y(self):
        train = perfect(axes="XZ")
        with self.assertRaisesRegex(ValueError, "both signs"):
            train.fit()
        learned = train.fit(mode="frame", bits=2, mix=(1, 0, 1))
        test = perfect()
        proof = test.challenge(learned, bits=1, against="readout", mix=(1, 1, 1))
        self.assertEqual(proof.status, "better")
        self.assertEqual(test.challenge(learned, mix=(0, 1, 0)).accuracy[0], 1)
        for s in range(4):
            low, high = s % 2, s // 2
            message = learned.encode(low, high)
            self.assertEqual(learned.decode(message, "Y", 0), low ^ high)
            self.assertEqual(learned.correction(message).wires, 1)
        with self.assertRaisesRegex(ValueError, "Different"):
            train.verify(proof)
        self.assertAlmostEqual(proof.accuracy[0], 1)

    def test_other_histograms_and_fair_resource_comparison(self):
        rng = np.random.default_rng(7)
        rows = {
            a + str(k): {f"{s:03b}": int(n) for s, n in enumerate(rng.integers(10, 900, 8))}
            for a, k in itertools.product("XYZ", (0, 1))
        }
        log = SyndromeLog.from_counts(rows, source="noisy", calibration_shots=15)
        for b, m in itertools.product(range(3), ("frame", "readout")):
            p = log.fit(bits=b, mode=m)
            self.assertLessEqual(p.bits, b)
            r = log.challenge(p, against=m, bits=b)
            self.assertAlmostEqual(r.accuracy[0], r.best[0])
            self.assertEqual(log.verify(r)["cost"], 15 + sum(sum(x.values()) for x in rows.values()))
            self.assertEqual(Decoder.from_dict(p.dump()), p)

    def test_no_postselection_no_impossible_frames(self):
        model = perfect().fit()
        with self.assertRaises(ValueError):
            model.correction(0)
        with self.assertRaises(ValueError):
            Decoder("frame", (0, 1, 1, 1), ((0, 0, 0), (1, 1, 1)))
        for log in (perfect(tv=0.05), perfect(lost=1024), perfect(n=12)):
            r = log.challenge(model)
            self.assertEqual(log.verify(r)["decision"], "unresolved")
            with self.assertRaises(ValueError):
                r.export("should-never-be-created")
        with self.assertRaises(ValueError):
            perfect().fit(mix=(0, 0, math.nan))

    def test_deployment_records_exact_mixture_and_both_budgets(self):
        log = SyndromeLog.from_counts(
            {"X0": {"000": 2500, "100": 2500}, "X1": {"001": 2500, "101": 2500}}, source="only-x"
        )
        d = log.fit(bits=1, mix=(1, 0, 0))
        proof = log.challenge(d, mix=(1, 0, 0), bits=0)
        with tempfile.TemporaryDirectory() as folder:
            path = proof.export(Path(folder) / "only-x")
            result = verify_deployment(path, lab=log)
            self.assertEqual(result["mix"], [1.0, 0.0, 0.0])
            self.assertEqual(result["candidate_bits"], 1)
            self.assertEqual(result["rival_bits"], 0)
            self.assertEqual(result["unused_axes"], ["Y", "Z"])
            self.assertEqual([p.name for p in path.glob("*.qasm")], ["read-X.qasm"])

    def test_job_order_is_part_of_the_transfer_benchmark(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from benchmarks.phoenix import evaluate

        swapped = [
            SimpleNamespace(source=s)
            for s in ("ibm_phoenix-dbkcg0t6p51s73cmc3vg", "ibm_phoenix-dbkcb6gnceqs73aljkfg")
        ]
        with (
            patch("benchmarks.phoenix.phoenix", side_effect=swapped),
            self.assertRaisesRegex(ValueError, "roles"),
        ):
            evaluate(Path("."))

    def test_independent_verifier_and_executable_selection(self):
        log = perfect()
        proof = log.challenge(log.fit(), bits=1, against="frame")
        self.assertEqual(log.verify(proof)["decision"], "better")
        for key, value in [("lower", 0.083), ("status", "worse"), ("bits", 2), ("against", "readout")]:
            doc = proof.dump()
            doc[key] = value
            with self.assertRaises(ValueError):
                check(doc)
        with tempfile.TemporaryDirectory() as directory:
            root = proof.export(Path(directory) / "policy")
            self.assertEqual(verify_deployment(root, lab=log)["selected"], "readout")
            path = root / "read-Y.qasm"
            path.write_text(path.read_text().replace("h q", "x q") + "\n")
            with self.assertRaises(ValueError):
                verify_deployment(root)
            with self.assertRaisesRegex(ValueError, "Phoenix"):
                phoenix(path)
