import json
import math
import unittest
from copy import deepcopy
from pathlib import Path

from blackout.hardware import audit, export, plan, simulate, zurich
from blackout.sentry import compile_routes, respond
from blackout.solver import certify

ROOT = Path(__file__).resolve().parents[1]
C = certify([[1, 1], [1, -1]])


def advice(**p):
    defaults = dict(
        visibility=1, deadline_us=40, delay_us=200, measure_us=10, launch_us=20, herald=True, price=0
    )
    return compile_routes(C, **(defaults | p))


class TestInterfaces(unittest.TestCase):
    def test_precommit(self):
        for kw, mode in [
            ({}, "pair"),
            ({"herald": False}, "local"),
            ({"price": 0.11}, "local"),
            ({"delay_us": 20}, "message"),
            ({"deadline_us": 19}, "abstain"),
            ({"measure_us": 21}, "local"),
            ({"visibility": 0.7}, "local"),
        ]:
            d = advice(**kw)
            self.assertEqual(d["mode"], mode)
            self.assertEqual(d["resource_limit"], int(mode == "pair"))
        with self.assertRaises(ValueError):
            advice(herald=1)
        with self.assertRaises(ValueError):
            advice(visibility="1.1")
        with self.assertRaises(ValueError):
            advice(price=-1)

    def test_local_api(self):
        a, b = advice()["controllers"]
        self.assertEqual(set(respond(a, 0)), {"measure"})
        with self.assertRaises(ValueError):
            respond(b, 1, announced_row=0)
        with self.assertRaises(ValueError):
            respond(a, -1)
        a, b = advice(delay_us=5)["controllers"]
        for i in range(2):
            first = respond(a, i)
            for j in range(2):
                other = respond(b, j, announced_row=first["send"])
                self.assertEqual(first["burn"] * other["burn"], C["matrix"][i][j])
        with self.assertRaises(ValueError):
            respond(b, 1)

    def test_finite_sample(self):
        q = plan(C, 5000)
        sample = simulate(q, readout=0.025, visibility=0.97)
        s = audit(q, sample)
        self.assertAlmostEqual(s["score"], 0.5 + 0.97 * 0.95**2 / math.sqrt(8), delta=0.015)
        self.assertEqual(s["shots"], 20000)
        self.assertEqual(s["evidence"], "cpu-simulation")

    def test_circuit_files_in_distribution(self):
        from blackout.hardware import qasm

        folder = ROOT / "examples/polarity"
        template = json.loads((folder / "plan.json").read_text())
        observed = json.loads((folder / "cpu.json").read_text())
        self.assertEqual(audit(template, observed)["shots"], 14336)
        self.assertEqual(len(template["circuits"]), 7)
        for arm in template["circuits"]:
            body = (folder / (arm["id"] + ".qasm")).read_text()
            self.assertEqual(qasm(*arm["angles"]), body)
        with self.assertRaises(FileExistsError):
            export(template, folder)

    def test_shot_tamper(self):
        q = plan(C, 800)
        data = simulate(q)
        for field in ["negative", "missing", "extra", "wrong-order", "selected"]:
            a = deepcopy(data)
            if field == "negative":
                a["counts"]["n0-s0"] = [-1, 1, 400, 400]
            if field == "missing":
                a["counts"].pop("n1-s0")
            if field == "extra":
                a["counts"]["other"] = [0, 0, 0, 800]
            if field == "wrong-order":
                a["bit_order"] = "Nova Sol"
            if field == "selected":
                a["counts"]["n0-s0"][0] -= 1
            with self.assertRaises(ValueError):
                audit(q, a)
        q["circuits"][0]["angles"][0] += 0.1
        with self.assertRaises(ValueError):
            audit(q, data)

    def test_archive(self):
        raw = json.loads((ROOT / "data/zurich.json").read_text())
        a = zurich(raw)
        self.assertAlmostEqual(a["S"], 2.074724469075, places=10)
        self.assertEqual(a["shots"], 1048576)
        raw["counts"][0][0] -= 1
        with self.assertRaises(ValueError):
            zurich(raw)


class TestLiteralPrograms(unittest.TestCase):
    def test_local_rotations_readout_and_manifests(self):
        from verify_circuits import check, read

        folder = ROOT / "examples/polarity"
        witness = read(ROOT / "results/hot.witness.json")
        plan = read(folder / "plan.json")
        scripts = {p.stem: p.read_text() for p in folder.glob("*.qasm")}
        self.assertLess(check(witness, plan, scripts)["max_error"], 1e-14)
        name = "n0-s0"
        for old, new in [
            ("ry(-0.", "ry(0."),
            ("-> c[0]", "-> c[1]"),
            ("cx q[0],q[1]", "cx q[1],q[0]"),
            ("barrier q;", "barrier q; h q[0];"),
        ]:
            modified = dict(scripts)
            modified[name] = modified[name].replace(old, new, 1)
            self.assertNotEqual(modified[name], scripts[name])
            with self.assertRaises(ValueError):
                check(witness, plan, modified)
        with self.assertRaises(ValueError):
            check(witness, plan, {**scripts, "other": scripts[name]})
        changed = deepcopy(plan)
        changed["circuits"][1]["id"] = name
        with self.assertRaises(ValueError):
            check(witness, changed, scripts)
