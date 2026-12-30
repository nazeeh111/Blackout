import json
import tempfile
import unittest
from pathlib import Path

from blackout import Circuit, Lab, Run
from blackout.datasets import bell


class TestRun(unittest.TestCase):
    def test_policy_realign(self):
        log = bell("fez-37-45-8dd900")
        lab = Lab(log, budget=2048, batch=2048, alpha=0.05 / 256, allowed=[(0, 0), (1, 1), (2, 2)])
        run = Run.policy(lab)
        interim = run.inspect()
        self.assertEqual(interim.status, "hold")
        request = run.ask()
        self.assertEqual(request.basis, (0, 0))
        row = bell(log.source, bases="XX").rows[0]
        with tempfile.TemporaryDirectory() as d:
            path = run.save(Path(d) / "checkpoint.json")
            loaded = Run.load(path, log)
            self.assertEqual(loaded.ask().token, request.token)
            result = loaded.resume(
                request.reply_parity(row.plus, row.minus, job=row.job), checkpoint=path
            )
            self.assertEqual(result.status, "accept")
            self.assertIsNotNone(loaded.prior_comparison)
            self.assertNotEqual(result.candidate.dump(), interim.candidate.dump())
            self.assertEqual(len(loaded.dump()["fits"]), 2)
            self.assertEqual(Run.load(path, log).inspect().status, "accept")
            with self.assertRaises(ValueError):
                Run.load(path, bell("fez-25-37-8dd900"))
            self.assertIsNone(loaded.ask())
            loaded.export(Path(d) / "final")

    def test_resume_after_interruption(self):
        lab = Lab.empty(1, source="q", budget=1024, batch=512, provenance="simulation")
        run = Run.circuit(lab, Circuit(1).ry(0, "t"), "Z0", [0.0])
        calls = []

        def backend(ticket):
            calls.append(ticket.token)
            if len(calls) == 1:
                raise InterruptedError("Lost process before a result")
            return ticket.reply({"0": 502, "1": 10}, job="device")

        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "session.json"
            with self.assertRaises(InterruptedError):
                run.run(backend, checkpoint=f)
            resumed = Run.load(f, lab.initial)
            self.assertEqual(resumed.ask().basis, (2,))
            decision = resumed.run(backend, checkpoint=f)
            self.assertTrue(decision.accepted)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0], calls[1])
            self.assertEqual(resumed.lab.costs["additional"], 512)
            self.assertEqual(resumed.information["selected"], "candidate")
            self.assertIsNone(resumed.ask())
            record = json.loads(f.read_text())
            record["recipe"]["loss"] = "X0"
            f.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                Run.load(f, lab.initial)
