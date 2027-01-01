"""Numerically sound results can still come from the wrong experiment."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from blackout import Lab, Shadows, verify_deployment
from blackout.audit import check
from blackout.cli import main
from blackout.memory import MemorySource


class TestReconcile(unittest.TestCase):
    def test_sound_arithmetic_transplanted_between_archives(self):
        def study(bit):
            return Lab(Shadows([[bit]] * 300, [[2]] * 300, source="s", run="A"))

        a, b = study(0), study(1)
        proof = b.compare({"Z0": 1.0}).dump()
        self.assertEqual(b.verify(proof)["decision"], "worse")
        with self.assertRaises(ValueError):
            a.verify(proof)
        # Arithmetic checkers cannot authenticate a claimed ledger digest.
        proof["ledger"] = a.ledger
        self.assertEqual(check(proof)["decision"], "worse")
        with self.assertRaisesRegex(ValueError, "recorded parity"):
            a.verify(proof)

    def test_prefix_replay_and_restrictions(self):
        lab = Lab.empty(1, source="A", batch=1024, budget=1100, calibration_shots=3, anytime=True)
        q = lab.compare({"X0": 1.0})
        plan = lab.minimum(q, width=0.43)
        self.assertTrue(lab.verify(plan)["archive_matched"])
        ticket = lab.reserve(plan)
        forecast = lab.forecast.dump()
        result = lab.resume(
            ticket.collect(lambda job: job.reply({"0": job.shots}, job=job.token), chunk=64)
        )
        self.assertTrue(result.lower > 0)
        self.assertEqual(lab.verify(q)["history_through"], 0)
        self.assertEqual(lab.verify(forecast)["history_through"], 0)
        self.assertEqual(lab.verify(result)["history_through"], 1)
        self.assertEqual(lab.verify(plan)["history_through"], 0)
        # A prospective forecast may be true only for a wider device menu.
        other = Lab.empty(
            1, source="A", batch=1024, budget=1100, calibration_shots=3, allowed=[(0,)], anytime=True
        )
        with self.assertRaisesRegex(ValueError, "menu"):
            other.verify(forecast)
        with self.assertRaises(ValueError):
            other.verify(result)
        with self.assertRaisesRegex(ValueError, "cap"):
            Lab.empty(1, source="A", batch=1025, budget=1100, calibration_shots=3, anytime=True).verify(
                plan
            )

    def test_cli_matches_local_lock_and_both_exports_without_optimization(self):
        log = MemorySource().archive()
        lab = Lab.replay(
            log, pilot=256, select=lambda p: p.random_access(method="empirical"), max_rank=2
        )
        fit = lab.random_access()
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            orig = folder / "original.npz"
            log.save(orig)
            lab.save(folder / "study.json")
            fit.save(folder / "resource.json")
            quantum = fit.export(folder / "q")
            classical = fit.export(folder / "c", first=0.97)
            with patch("blackout._region.Region.solve", side_effect=AssertionError("reoptimized")):
                self.assertEqual(verify_deployment(quantum, lab=lab)["selected"], "qubit")
                self.assertEqual(verify_deployment(classical, lab=lab)["selected"], "classical")
                with redirect_stdout(StringIO()) as stdout:
                    main(
                        [
                            "verify",
                            "--log",
                            str(orig),
                            "--from-study",
                            str(folder),
                            str(quantum),
                            str(classical),
                            str(folder / "resource.json"),
                        ]
                    )
                reports = json.loads(stdout.getvalue())
            self.assertEqual(len(reports), 3)
            for report in reports:
                self.assertTrue(report["archive_matched"])
                self.assertFalse(report["hardware_authenticated"])
            with self.assertRaises(ValueError):
                verify_deployment(quantum, lab=Lab(log, max_rank=2))
