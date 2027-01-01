"""A resource choice must survive changes of labels, task and wire order."""

import itertools
import json
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from blackout import Lab, Run, verify_deployment
from blackout.access import _cap, _costs
from blackout.memory import MemorySource
from blackout.verify import check


def classical(probability, first):
    # Exhaust all 16 encoders and 16 two-query decoders. This does not
    # assume the nearest-codeword solution used by the library.
    codes = list(itertools.product((0, 1), repeat=4))
    inputs = list(itertools.product((0, 1), repeat=2))
    return max(
        sum(
            p * (first * (decoder[encoder[i]] == a) + (1 - first) * (decoder[2 + encoder[i]] == b))
            for i, ((a, b), p) in enumerate(zip(inputs, probability, strict=True))
        )
        for encoder in codes
        for decoder in codes
    )


def means(p):
    a, b, c, d = p
    return a + b - c - d, a - b + c - d, a - b - c + d


class TestAccess(unittest.TestCase):
    def test_classical_formula_exact_enumeration(self):
        rng = np.random.default_rng(440)
        for p in [
            [0.25] * 4,
            [0.5, 0.0, 0.0, 0.5],
            [0.0, 0.0, 1.0, 0.0],
            *rng.dirichlet(np.ones(4), size=16),
        ]:
            for t in (0, 0.12, 0.5, 0.7, 1):
                expected = classical(p, t)
                self.assertAlmostEqual(expected, 1 - min(_costs(t, list(map(abs, means(p))))))

    def test_opposite_task_radius_for_random_qubits(self):
        # Include biased inputs, arbitrary three-dimensional ensembles,
        # and the option of always guessing a constant.
        rng = np.random.default_rng(432)
        labels = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
        for _ in range(100):
            p = rng.dirichlet(np.ones(4))
            states = rng.normal(size=(4, 7, 3))
            states /= np.linalg.norm(states, axis=-1, keepdims=True)
            signal = np.einsum("si,s,sjk->ijk", labels, p, states)
            c = list(map(abs, means(p)))
            best = 0.5 + 0.5 * np.maximum(
                np.array(c[:2])[:, None], np.linalg.norm(signal, axis=-1)
            ).mean(1)
            self.assertTrue(np.all(best <= _cap(best, max(c))))
        with self.assertRaises(ValueError):
            _cap((0.99, 0.99), 0.1)

    def test_hold_a_bit_and_change_the_query(self):
        src = MemorySource(8, seed=500)
        lab = Lab(src.archive(12000), max_rank=2)
        fit = lab.random_access()
        self.assertEqual(fit.decide().status, "qubit")
        self.assertEqual(fit.decide(0.97).status, "classical")
        self.assertEqual(lab.costs["additional"], 0)
        self.assertLess(fit.certified_window[0], 0.5)
        self.assertLess(fit.possible_window[0], fit.certified_window[0])
        exact = src.performance(fit)
        for p in np.linspace(0, 1, 41):
            d = fit.decide(float(p))
            true = p * exact[0] + (1 - p) * exact[1]
            ceiling = classical(src.probabilities, p)
            self.assertLessEqual(d.trained[0], true)
            self.assertGreaterEqual(d.trained[1], true)
            self.assertLessEqual(d.classical[0], ceiling)
            self.assertGreaterEqual(d.classical[1], ceiling)
            if d.status == "qubit":
                self.assertGreater(true, ceiling)
            if d.status == "classical":
                self.assertLessEqual(0.5 + 0.5 / math.sqrt(2), ceiling)
        with tempfile.TemporaryDirectory() as root:
            path = fit.export(Path(root) / "balanced")
            qasm = (path / "query-1.qasm").read_text()
            self.assertIn("qreg q[8];", qasm)
            self.assertNotIn("cx ", qasm)
            self.assertEqual(verify_deployment(path)["selected"], "qubit")
            (path / "query-1.qasm").write_text(qasm + "x q[1];\n")
            with self.assertRaises(ValueError):
                verify_deployment(path)
            path = fit.export(Path(root) / "skew", first=0.97)
            self.assertFalse(list(path.glob("*.qasm")))
            self.assertEqual(verify_deployment(path)["selected"], "classical")
            self.assertEqual(json.loads((path / "classical.json").read_text())["send"], 0)
            (path / "classical.json").write_text("{}")
            with self.assertRaises(ValueError):
                verify_deployment(path)

    def test_offline_refinement_rechecks_every_requested_decision(self):
        src = MemorySource(8, seed=790100, visibility=0.995, imbalance=0.04, inversion=0.002)
        lab = Lab.replay(
            src.archive(),
            pilot=256,
            select=lambda head: head.random_access(method="empirical"),
            max_rank=2,
            anytime=True,
            budget=2048,
        )
        model = lab.random_access()
        before = lab.costs
        goals = (0.5, 0.03, 0.97)
        final = model.refine(lab, preserve=goals)
        self.assertEqual(final.angles, lab.random_access(method="empirical").angles)
        self.assertGreater(sum(src.performance(final)), sum(src.performance(model)))
        self.assertEqual(lab.costs, before)
        for t in goals:
            self.assertEqual(final.decide(t).status, model.decide(t).status)
            lab.verify(final.dump(t))
        with self.assertRaises(ValueError):
            model.refine(lab, preserve=[])
        with self.assertRaises(ValueError):
            model.refine(lab, steps=0)
        with self.assertRaisesRegex(ValueError, "Refresh"):
            model.refine(Lab(src.archive(1025)))

    def test_disallow_side_information_and_spliced_proofs(self):
        src = MemorySource(4, seed=92, phase=1.25)
        lab = Lab(src.archive(28000, axes="XYZ"), max_rank=2)
        fit = lab.random_access(sensors=[5, 3, 2], weights=[2, 3, 1])
        self.assertEqual(fit.decide().status, "qubit")
        self.assertIn("rz(", fit.circuit(0).qasm())
        self.assertLess(
            max(
                abs(a - b)
                for a, b in zip(src.performance(fit), src.performance(fit.retest(lab)), strict=True)
            ),
            1e-12,
        )
        for kw in (
            dict(labels=(0, 0)),
            dict(sensors=[1, 2]),
            dict(sensors=[2, 2]),
            dict(weights=[0.0]),
        ):
            with self.assertRaises(ValueError):
                lab.random_access(**kw)
        doc = fit.dump()
        check(doc)
        for path, value in [
            (["decision", "first"], 0.95),
            (["decision", "status"], "classical"),
            (["certified", 0], 0.0),
            (["possible", 0], 0.49),
            (["sensors", 2], 0),
            (["angles", 0, 2], 17.0),
            (["azimuths", 1, 0], 1.17),
            (["decision", "best_qubit_upper"], 0.65),
            (["comparisons", 1, "ledger"], "changed"),
            (["circuits", 0, "wires"], 5),
        ]:
            bad = deepcopy(doc)
            node = bad
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                check(bad)

    def test_biased_label_code_and_hidden_axis(self):
        biased = MemorySource(6, seed=90, probabilities=(0.53, 0.0, 0.0, 0.47))
        model = Lab(biased.archive(14000, axes="XYZ"), max_rank=2).random_access()
        answer = model.decide()
        self.assertGreater(answer.classical[0], 0.97)
        self.assertTrue(answer.code.parity)
        for bit in (0, 1):
            for query in (0, 1):
                self.assertEqual(answer.code.decode(answer.code.encode(bit, bit), query), bit)
        check(model.dump())
        cpu = MemorySource(seed=673, visibility=0.1)
        log = cpu.archive(2048)
        run = Run.random_access(Lab(log, budget=2048, batch=2048, max_rank=2))
        self.assertEqual(run.inspect().decide().status, "unresolved")
        ticket = run.ask()
        self.assertEqual(ticket.basis, (2, 2) + (1,) * 8)
        with tempfile.TemporaryDirectory() as root:
            path = run.save(Path(root) / "pending.json")
            run = Run.load(path, log)
            self.assertEqual(run.ask(), ticket)
            result = run.resume(cpu.acquire(ticket), checkpoint=path)
            self.assertEqual(result.decide().status, "classical")
            self.assertIsNone(result.possible_window)
            self.assertEqual(Run.load(path, log).inspect().dump(), result.dump())
            self.assertEqual(
                verify_deployment(run.export(Path(root) / "deploy"))["selected"], "classical"
            )
