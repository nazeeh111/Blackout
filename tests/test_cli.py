import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from blackout import Circuit
from blackout.cli import main


def run(*args):
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        main(list(map(str, args)))
    return json.loads(capture.getvalue())


class TestCLI(unittest.TestCase):
    def test_demo_load_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "demo"
            info = run("demo", "--json", "--out", folder)
            self.assertEqual(info["policy"], "accept")
            self.assertEqual(info["second_task"], "accept")
            self.assertEqual(info["submitted"], 0)
            self.assertEqual(info["total_fez"], 6144)
            self.assertEqual(info["classical_case"], "classical")
            deployment = folder / "controllers"
            self.assertEqual(len(list(deployment.glob("*.qasm"))), 4)
            audit = run(
                "verify", folder / "forecast.json", folder / "comparison.json", folder / "torino.json"
            )
            self.assertEqual(
                [r["checked"] for r in audit], ["forecast", "comparison", "sufficient classical policy"]
            )
            out = run(
                "resume",
                folder / "archive.json",
                folder / "pending.json",
                folder / "return.json",
                "--out",
                folder / "after",
            )
            self.assertEqual(out["status"], "better")
            self.assertEqual(out["costs"]["remaining"], 0)
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                run("demo", "--out", folder)
            self.assertTrue((folder / "archive.json").exists())

    def test_export_and_ask(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            log = dest / "log.json"
            sample = "fez-37-45-8dd900"
            self.assertIn(sample, run("sample"))
            run("sample", sample, "--out", log)
            stage = dest / "ask"
            out = run(
                "compare",
                log,
                "--gain",
                '{"X0 X1":-1, "I":-0.85}',
                "--budget",
                1024,
                "--allowed",
                "XX",
                "--out",
                stage,
            )
            self.assertEqual(out["basis"], "XX")
            req = json.loads((stage / "request.json").read_text())
            reply = dict(
                source=req["source"],
                token=req["token"],
                counts={"01": 511, "10": 512},
                lost=1,
                job="fixture",
            )
            response = dest / "return.json"
            response.write_text(json.dumps(reply))
            after = run("resume", log, stage, response, "--out", dest / "second")
            self.assertEqual(after["status"], "better")
            self.assertEqual(after["costs"]["rows_with_loss"], 1)
            p = run("policy", log, "--task", "[[1,1],[1,-1]]", "--out", dest / "pair")
            self.assertIn(p["policy"], ("accept", "hold"))
            c = dest / "circuit.json"
            c.write_text(json.dumps(Circuit(2).ry(1, "t").serialize()))
            result = run(
                "fit", log, c, "--loss", '{"Z0 Z1":-1}', "--initial", "[0.1]", "--out", dest / "trained"
            )
            self.assertIn(result["selected"], ("reference", "candidate"))
            self.assertTrue((dest / "trained/selection/circuit.qasm").exists())

    def test_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fit"
            report = run("learn", "--out", path)
            self.assertEqual(report["kind"], "simulation")
            self.assertEqual(report["fit_shots"] + report["audit_shots"], 8192)
            self.assertLess(report["new_input_local_rmse"], 0.04)
            self.assertEqual(report["additional_queries"], 0)
            self.assertTrue((path / "model.qasm").is_file())

    def test_shot_sizing(self):
        with tempfile.TemporaryDirectory() as d:
            stage = Path(d)
            log = stage / "log.json"
            from blackout import Lab

            Lab.empty(1, source="s").initial.save(log.with_suffix(".npz"))
            out = run(
                "compare",
                log.with_suffix(".npz"),
                "--gain",
                '{"Z0":1}',
                "--width",
                0.35,
                "--budget",
                1000,
                "--out",
                stage / "calc",
            )
            self.assertEqual(out["pricing"], "minimum")
            self.assertEqual(out["shots"], 332)
            self.assertEqual(run("verify", stage / "calc/budget.json")[0]["status"], "minimum")

    def test_cli_refits_and_exports_after_return(self):
        from blackout import Lab

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            log = root / "data.npz"
            Lab.empty(1, source="s", provenance="simulation").initial.save(log)
            circuit = root / "circuit.json"
            circuit.write_text(json.dumps(Circuit(1).ry(0, "angle").serialize()))
            before = run(
                "fit",
                log,
                circuit,
                "--loss",
                '{"Z0":1}',
                "--initial",
                "[0]",
                "--budget",
                512,
                "--batch",
                512,
                "--out",
                root / "initial",
            )
            self.assertEqual(before["basis"], "Z")
            self.assertEqual(before["selected"], "reference")
            record = json.loads((root / "initial/request.json").read_text())
            reply = dict(token=record["token"], source="s", counts={"0": 502, "1": 10}, job="job")
            path = root / "counts.json"
            path.write_text(json.dumps(reply))
            after = run("resume", log, root / "initial", path, "--out", root / "refit")
            self.assertEqual(after["selected"], "candidate")
            self.assertEqual(after["fits"], 2)
            self.assertEqual(after["costs"]["additional"], 512)
            self.assertTrue((root / "refit/selection/circuit.qasm").exists())
            self.assertTrue((root / "refit/returned-comparison.json").exists())
