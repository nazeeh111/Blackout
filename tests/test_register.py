"""Physical and numerical regressions for the local-sum engine."""

import itertools
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from blackout import CertificateLoss, Circuit, Lab, Run, Shadows, verify_deployment
from blackout._algebra import RankLimit
from blackout._register import Register, components, moment_space
from blackout.audit import check
from blackout.experiment import score_bounds


class TestRegister(unittest.TestCase):
    def test_geometry_and_no_illegal_split(self):
        names = ["Z1 X2", "Y4", "Z8", "X0 Y1", "I", "Z4 Z8"]
        self.assertEqual(components(names, 9), (("Z1 X2", "X0 Y1"), ("Y4", "Z8", "Z4 Z8")))
        space = moment_space(names, 9, max_rank=3)
        self.assertIsInstance(space, Register)
        self.assertEqual(space.rank, 5)
        full = moment_space(names, 9, max_rank=5)
        # Compare with the complete closure, including unretained cross terms.
        rng = np.random.default_rng(84)
        v = rng.normal(size=(16, space.size))
        embed = np.zeros((16, full.size))
        embed[:, [full.position[p] for p in space.codes]] = v
        np.testing.assert_allclose(space.maximum(v), full.maximum(embed), atol=1e-12)
        proj = space.project(v)
        np.testing.assert_allclose(space.project(proj), proj, atol=1e-12)
        with self.assertRaises(RankLimit):
            moment_space([*names, "X8 X1 X4"], 9, max_rank=3)
        with self.assertRaises(RankLimit):
            # The ring contains a binary dependency spanning every edge.
            Lab.empty(14, source="cycle").compare({f"Z{k} Z{(k + 1) % 14}": 1 for k in range(14)})

    def test_overlapping_tree_and_shared_probe(self):
        n = 24
        terms = {f"Z{k} Z{k + 1}": 1 / (n - 1) for k in range(n - 1)}
        lab = Lab.empty(n, source="chain", budget=400, anytime=True)
        q = lab.compare(terms)
        self.assertEqual(q.rank, n - 1)
        self.assertEqual(q.proof["blocks"], [1] * (n - 1))
        step = lab.ask(q)
        check(lab.forecast.dump())
        hist = step.collect(lambda p: p.reply({"01" * (n // 2): p.shots}, job=p.token))
        result = lab.resume(hist)
        self.assertEqual(result.status, "worse")
        check(result.dump())
        self.assertLess(result.costs["measurements"], 400)
        # Each noncommuting pair shares X0 with every other factor.
        star = Lab.empty(n, source="star", budget=500)
        h = {
            f"X0 {axis}{k}": (1 if k % 2 == i else 0.2) / (n - 1)
            for k in range(1, n)
            for i, axis in enumerate("YZ")
        }
        f = star.plan(star.compare(h))
        self.assertEqual(f.batch.basis, (0,) + tuple(1 + k % 2 for k in range(1, n)))
        self.assertEqual(f.options, 3 ** (n - 1))
        check(f.dump())

    def test_independent_audit_rejects_false_tensorization(self):
        from blackout.audit import Algebra

        # Three distinct but dependent signs cannot realize all eight outcomes.
        space = Algebra(["Z0", "Z1", "Z0 Z1"], 2 + 1, [1, 1, 1])
        with self.assertRaisesRegex(ValueError, "dependent"):
            space.verify_closure(space.words, 3)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            Algebra(["Z0 Z1", "X0 X1"], 2, [1, 1])

    def test_random_shared_wire_against_full_spectra(self):
        rng = np.random.default_rng(1521)
        for prefix in ("Z0", "X0", "Y0"):
            names = [f"{prefix} {axis}{k}" for k in range(1, 4) for axis in "XZ"]
            full = moment_space(names, 4, max_rank=6)
            split = moment_space(names, 4, max_rank=2)
            v = rng.normal(size=(25, split.size))
            wide = np.zeros((25, full.size))
            wide[:, [full.position[p] for p in split.codes]] = v
            np.testing.assert_allclose(split.maximum(v), full.maximum(wide), atol=2e-12)

    def test_score_range(self):
        # Three dependent parities on each pair. Flipping all three signs
        # within a pair is impossible.
        terms = tuple(
            (w, 1.0) for i in range(0, 40, 2) for w in [f"X{i}", f"X{i + 1}", f"X{i} X{i + 1}"]
        )
        self.assertEqual(score_bounds(terms, 40), (-20.0, 60.0))

    def test_global_shot_is_one_observation(self):
        n = 64
        lab = Lab.empty(n, source="common-flip", batch=1600, budget=2400, calibration_shots=13)
        q = lab.compare({f"Z{i}": 1 / n for i in range(n)})
        b = lab.minimum(q, 0.35)
        self.assertEqual((b.status, b.shots, b.total), ("minimum", 332, 345))
        self.assertEqual(check(b.dump())["shots"], 332)
        ticket = lab.reserve(b)
        lab = Lab.from_dict(lab.dump(), lab.initial)
        self.assertEqual(lab.ask(), ticket)
        with self.assertRaisesRegex(ValueError, "joint"):
            ticket.reply_parity(332, 0, job="inadequate")
        result = lab.resume(ticket.reply({"0" * n: 166, "1" * n: 166}, job="all-together"))
        check(result.dump())
        self.assertGreater(result.upper - result.lower, 0.34)
        self.assertLess(result.upper - result.lower, 0.35)
        self.assertEqual(result.costs["total"], 345)
        one = lab.compare({"Z5": 1})
        self.assertGreater(one.upper, result.upper)
        self.assertTrue(one.direct)
        # The old score is available on a different objective. Individual
        # intervals alone could not give this upper endpoint.
        other = lab.compare({f"Z{i}": (1 if i else 0.75) / n for i in range(n)})
        self.assertLess(other.upper, 0.19)
        check(other.dump())

    def test_many_bases_and_audit(self):
        n = 16
        lab = Lab.empty(n, source="independent-axes", budget=600, steps=100)
        q = lab.compare(
            {f"{a}{i}": (1 if i % 2 == j else 0.5) / n for i in range(n) for j, a in enumerate("XZ")}
        )
        f = lab.plan(q)
        self.assertEqual(f.options, 3**n)
        self.assertEqual(f.batch.basis, tuple([0, 2] * (n // 2)))
        doc = f.dump()
        check(doc)
        for path, value in [
            (["options"], 3**n - 1),
            (["proof", "alternatives", 1, 0, "visible"], []),
            (["proof", "alternatives", 5, 0, "states", 1, 0], 4.0),
            (["proof", "comparison", "proof", "blocks", 0], 4),
            (["proof", "witness", "shares", 0, 0], -2.0),
            (["proof", "witness", "shares", 1, 0], 2.0),
            (["proof", "comparison", "proof", "words", 0], "X1 Z0"),
        ]:
            bad = deepcopy(doc)
            item = bad
            for key in path[:-1]:
                item = item[key]
            item[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                check(bad)

    def test_device_rows_cannot_be_mixed(self):
        n = 4
        menu = [(0,) * n, (2,) * n, (1,) * n]
        query = {
            f"{a}{i}": (1.0 if i % 2 == j else 0.35) / n for i in range(n) for j, a in enumerate("XZ")
        }
        a = Lab.empty(n, source="q", budget=1024, max_rank=2, steps=160)
        f = a.plan(a.compare(query))
        b = Lab.empty(n, source="q", budget=1024, max_rank=2, allowed=menu, steps=160)
        g = b.plan(b.compare(query))
        self.assertNotIn(f.batch.basis, menu)
        self.assertIn(g.batch.basis, menu)
        self.assertLess(f.guaranteed_width, g.lower_limit)
        check(g.dump())
        # Brute force the small Cartesian menu via full row enumeration.
        d = Lab.empty(
            n,
            source="q",
            budget=1024,
            max_rank=2,
            steps=160,
            allowed=list(itertools.product(range(3), repeat=n)),
        )
        all_rows = d.plan(d.compare(query))
        self.assertEqual(all_rows.options, f.options)
        self.assertAlmostEqual(all_rows.guaranteed_width, f.guaranteed_width, places=4)
        check(all_rows.dump())

    def test_shared_calibration_and_missing_axis(self):
        n = 12
        init = Shadows.from_qiskit(
            [{"0" * n: 1500, "1" * n: 1500}],
            [[2] * n],
            source="array",
            run="old",
            provenance="simulation",
        )
        lab = Lab(
            init, batch=512, budget=1200, calibration_shots=7, tv=0.002, allowed=[(1,) * n, (2,) * n]
        )
        q = lab.compare({**{f"X{i} X{i + 1}": 2 / n for i in range(0, n, 2)}, "I": -0.60})
        ticket = lab.ask(q)
        self.assertEqual(ticket.basis, (1,) * n)
        check(lab.forecast.dump())
        after = lab.resume(
            ticket.reply({"01" * (n // 2): 253, "10" * (n // 2): 254}, lost=5, job="all-yy")
        )
        self.assertEqual(after.status, "better")
        self.assertFalse(after.direct)
        self.assertEqual(after.costs["total"], 3519)
        self.assertEqual(after.costs["rows_with_loss"], 5)
        check(after.dump())

    def test_wide_gradient_refit_and_deploy(self):
        n = 10
        lab = Lab.empty(n, source="row", batch=240, budget=240, provenance="simulation")
        model = Circuit(n)
        for i in range(n):
            model.ry(i, "shared").rz(i, f"x{i % 2}")
        h = {f"{a}{i}": v / n for i in range(n) for a, v in zip("ZX", (1, 0.25), strict=True)}
        angles = [0.0, 0.25, 0.25]
        loss = CertificateLoss(lab, model, h, angles, temperature=0.02)
        rng = np.random.default_rng(103)
        v = rng.normal(size=len(loss.pack()))
        delta = rng.normal(size=v.shape) * 1e-6
        self.assertAlmostEqual(
            loss.value_and_grad(v)[1] @ delta,
            (loss.value_and_grad(v + delta)[0] - loss.value_and_grad(v - delta)[0]) / 2,
            places=11,
        )
        with tempfile.TemporaryDirectory() as tmp:
            run = Run.circuit(lab, model, h, angles, steps=15)
            ticket = run.ask()
            self.assertEqual(ticket.shots, 240)
            path = run.save(Path(tmp) / "progress.json")
            run = Run.load(path, lab.initial)
            self.assertEqual(ticket, run.ask())
            check(run.inspect().comparison.dump())
            # Simulate a product state aligned with every requested axis.
            fit = run.resume(ticket.reply({"0" * n: 240}, job="source-A"), checkpoint=path)
            self.assertTrue(fit.accepted)
            self.assertTrue(math.isfinite(fit.comparison.upper))
            self.assertEqual(run.lab.costs["additional"], 240)
            root = run.export(Path(tmp) / "chosen")
            self.assertEqual(verify_deployment(root)["selected"], "candidate")
