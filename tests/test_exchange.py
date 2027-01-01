"""Train on one machine, operate on another, account for every receipt."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from blackout import Circuit, Exchange, Job, Lab, Shadows, Update, Validation
from blackout.cli import main
from blackout.memory import MemorySource


def run(*args):
    with redirect_stdout(StringIO()) as f:
        main([str(v) for v in args])
    return json.loads(f.getvalue())


class TestExchange(unittest.TestCase):
    def test_cli_price_assemble_and_verify(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            path = base / "source.npz"
            Lab.empty(1, source="one").initial.save(path)
            q = run(
                "price",
                path,
                "--gain",
                '{"X0":0.4,"Z0":0.6}',
                "--detect",
                0.2,
                "--reserve",
                "--budget",
                600,
                "--out",
                base / "quote",
            )
            self.assertEqual(q["status"], "minimum")
            self.assertEqual(q["reserved"], 307)
            jobs = json.loads((base / "quote/jobs.json").read_text())
            replies = []
            for j in jobs:
                yes = round(0.7 * j["shots"])
                self.assertIn("measure", (base / "quote" / j["file"]).read_text())
                replies.append(
                    dict(
                        token=j["token"],
                        source=j["source"],
                        job=j["token"],
                        counts={"0": yes, "1": j["shots"] - yes},
                    )
                )
            (base / "reply.json").write_text(json.dumps(replies))
            summary = run("resume", path, base / "quote", base / "reply.json", "--out", base / "done")
            self.assertEqual(summary["status"], "better")
            record = run(
                "verify", base / "quote/price.json", "--log", path, "--from-study", base / "done"
            )
            self.assertTrue(record[0]["test_passed"])

    def test_joint_quote_sends_only_one_readout(self):
        import hashlib

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            log = root / "blank.npz"
            Lab.empty(2, source="run").initial.save(log)
            order = root / "order"
            price = run(
                "price",
                log,
                "--joint",
                "--gain",
                '{"X0 X1":0.5,"Z0 Z1":-0.5}',
                "--detect",
                0.2,
                "--disagreement",
                0.2,
                "--reserve",
                "--budget",
                64,
                "--out",
                order,
            )
            self.assertEqual(price["reserved"], 37)
            request = json.loads((order / "request.json").read_text())
            self.assertNotIn("coin", request)
            circuit = (order / request["file"]).read_bytes()
            self.assertIn(b"cx q", circuit)
            self.assertEqual(request["qasm_sha256"], hashlib.sha256(circuit).hexdigest())
            reply = {k: request[k] for k in ("source", "token", "qasm_sha256")}
            reply.update(counts={"00": 14, "10": 9, "11": 14}, job="device")
            path = root / "returned.json"
            path.write_text(json.dumps(reply))
            result = run("resume", log, order, path, "--out", root / "result")
            self.assertEqual(result["status"], "better")
            proof = run("verify", order / "price.json", "--log", log, "--from-study", root / "result")
            self.assertTrue(proof[0]["test_passed"])

    def test_cli_update_exchange_and_saved_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original = root / "source.npz"
            Lab.empty(1, source="source-5").initial.save(original)
            proposal = Update.between("source-5", Circuit(1), Circuit(1).x(0), "Z0")
            file = proposal.save(root / "candidate.json")
            d = root / "val"
            data = run(
                "validate",
                original,
                "--update",
                file,
                "--detect",
                0.5,
                "--early",
                0,
                "--budget",
                2000,
                "--out",
                d,
            )
            self.assertEqual(data["status"], "waiting")
            # An interrupted setup can leave only the checkpoint. It must
            # still know which of the two circuits to export at the end.
            proposal_file = d / "update.json"
            proposal_file.unlink()
            self.assertEqual(run("advance", original, d), data)
            self.assertEqual(Update.load(proposal_file), proposal)
            self.assertEqual(run("advance", original, d), data)
            job = Job.load(d / "requests" / (data["waiting"][0] + ".json"))
            self.assertEqual(job.source, "source-5")
            self.assertEqual(job.basis, (2,))
            self.assertEqual(job.circuit().qasm(), (d / "requests" / (job.token + ".qasm")).read_text())
            job.save_reply(d / "returns", job.counts({"0": job.shots}, job="j"))
            done = run("advance", original, d)
            self.assertEqual(done["selected"], "candidate")
            self.assertEqual(done["closed_costs"]["additional"], job.shots)
            self.assertEqual(run("advance", original, d), done)
            self.assertTrue(
                run("verify", d / "selection", "--log", original, "--from-study", d)[0][
                    "archive_matched"
                ]
            )

    def test_return_counts_partial_cost_and_conflict(self):
        lab = Lab.empty(2, source="q", anytime=True, budget=2000, calibration_shots=2)
        c = lab.compare({"X0": 0.5, "Z0": -0.5})
        test = lab.validation(c, gain=0.25, early=0, balanced=128, block=64)
        with tempfile.TemporaryDirectory() as root:
            exchange = Exchange(Path(root) / "first")
            first = exchange.advance(test)
            self.assertEqual(first["issued_attempts"], 68)
            self.assertEqual(first["closed_costs"]["total"], 0)
            a, b = [Job.load(exchange.requests / (k + ".json")) for k in first["waiting"]]
            self.assertEqual(Exchange(exchange.folder).resume(lab.initial), first)
            values = np.zeros((a.shots, 2), dtype=np.int8)
            values[:, 1] = 1
            if a.basis[0] == 2:
                values[:, 0] = 1
            reply = a.samples(values, job="cloud-1")
            self.assertEqual(set(reply["counts"]), {"11" if a.basis[0] == 2 else "10"})
            path = a.save_reply(exchange.returns, reply)
            self.assertEqual(exchange.resume(lab.initial)["waiting"], [b.token])
            bound = Validation.load(exchange.checkpoint, lab.initial)
            with self.assertRaisesRegex(ValueError, "exchange"):
                bound.run(lambda _: self.fail("already issued jobs were resubmitted"))
            with self.assertRaisesRegex(ValueError, "exchange"):
                bound.resume({})
            with self.assertRaisesRegex(ValueError, "exchange"):
                Exchange(Path(root) / "other").advance(bound)
            self.assertFalse((Path(root) / "other").exists())
            raw = path.read_bytes()
            path.write_text(json.dumps({**reply, "job": "cloud-2"}))
            with self.assertRaisesRegex(ValueError, "removed or changed"):
                exchange.resume(lab.initial)
            path.write_bytes(raw)
            b.save_reply(
                exchange.returns, b.counts({"11" if b.basis[0] == 2 else "10": b.shots}, job="cloud-3")
            )
            result = exchange.resume(lab.initial)
            self.assertEqual(result["status"], "better")
            self.assertEqual(result["received_attempts"], 68)
            self.assertEqual(result["closed_costs"]["total"], 68)
            self.assertEqual(result["jobs_received"], 2)
            self.assertFalse(result["waiting"])

    def test_mixed_manual_automatic_resume_cannot_drop_saved_jobs(self):
        lab = Lab.empty(1, source="abc", anytime=True, batch=2000, budget=2100)
        query = lab.compare({"X0": 0.5, "Z0": 0.5})
        test = lab.validation(query, gain=0.2, early=0, balanced=128, block=64)
        rows = []

        def broken(job):
            if len(rows) == 3:
                raise InterruptedError("paused in second block")
            rows.append(job.reply({}, lost=job.shots, job=job.token))
            return rows[-1]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "study.json"
            with self.assertRaises(InterruptedError):
                test.run(broken, checkpoint=path)
            restored = Validation.load(path, lab.initial)
            t = restored.ask()
            transfer = Exchange(Path(tmp) / "transfer")
            for obj in (test, restored):
                with self.assertRaisesRegex(ValueError, "saved receipts"):
                    transfer.advance(obj)
                self.assertFalse(transfer.folder.exists())
                with self.assertRaisesRegex(ValueError, "receipt directory"):
                    obj.save(Path(tmp) / "copy.json")
            with self.assertRaisesRegex(ValueError, "saved job"):
                restored.resume(t.reply(rows[:2]), checkpoint=path)
            last = t.jobs(1)[1]
            entire = [*rows, last.reply({}, lost=last.shots, job=last.token)]
            changed = [{**entire[0], "job": "other"}, *entire[1:]]
            with self.assertRaisesRegex(ValueError, "saved job"):
                restored.resume(t.reply(changed))
            self.assertEqual(restored.lab.costs["additional"], 0)
            self.assertEqual(restored.ask(), t)

            def recover(job):
                self.assertNotIn(job.token, {r["token"] for r in rows})
                return job.reply({"0": job.shots}, job=job.token)

            restored.run(recover, checkpoint=path)
            self.assertGreaterEqual(restored.lab.costs["total"], 128)
            self.assertEqual(restored.lab.costs["rows_with_loss"], sum(v["lost"] for v in rows))

    def test_atomic_publication_and_operator_binding(self):
        lab = Lab.empty(2, source="q", anytime=True, budget=2000)
        task = lab.validation(
            lab.compare({"X0": 0.5, "Z0": -0.5}), gain=0.25, early=0, balanced=128, block=64
        )
        with tempfile.TemporaryDirectory() as root:
            exchange = Exchange(Path(root) / "operator")
            import os

            original = os.link

            def crash(src, dest):
                if Path(dest).suffix == ".qasm":
                    raise InterruptedError("interrupted after staging the circuit")
                return original(src, dest)

            with patch("blackout._io.os.link", side_effect=crash), self.assertRaises(InterruptedError):
                exchange.advance(task)
            self.assertFalse(list(exchange.requests.glob("*.qasm")))
            expected = json.loads((exchange.folder / "receipts.json").read_text())["jobs"]
            issued = exchange.resume(lab.initial)
            self.assertEqual(issued["waiting"], sorted(expected))
            a, b = [exchange.requests / (k + ".json") for k in issued["waiting"]]
            job = Job.load(a)
            correct = a.with_suffix(".qasm").read_bytes()
            accidental = b.with_suffix(".qasm").read_bytes()
            self.assertNotEqual(correct, accidental)
            a.with_suffix(".qasm").write_bytes(accidental)
            with self.assertRaisesRegex(ValueError, "circuit differs"):
                Job.load(a)
            with self.assertRaisesRegex(ValueError, "circuit differs"):
                exchange.resume(lab.initial)
            a.with_suffix(".qasm").write_bytes(correct)
            wrong = job.counts({"00": job.shots}, job="cpu")
            wrong["qasm_sha256"] = Job.load(b).qasm_sha256
            with self.assertRaisesRegex(ValueError, "circuit digest"):
                job.save_reply(exchange.returns, wrong)
            self.assertEqual(issued, exchange.resume(lab.initial))

    def test_impossible_threshold_not_issued(self):
        lab = Lab.empty(1, source="probe", anytime=True, batch=64, budget=64, tv=0.02)
        c = lab.compare({"X0": 1.0})
        self.assertIsNone(lab.stratify(c, gain=1.02, block=64))

    def test_untouched_pilot_cli_and_retask(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "shadows.npz"
            MemorySource().archive().save(path)
            result = run("access", path, "--pilot", 256, "--out", root / "a")
            self.assertEqual(result["status"], "qubit")
            self.assertEqual(result["costs"]["additional"], 0)
            again = run(
                "access", path, "--first", ".97", "--from-study", root / "a", "--out", root / "b"
            )
            self.assertEqual(again["status"], "classical")
            self.assertEqual(again["costs"]["total"], 1024)
            self.assertEqual(Shadows.load(path).n, 1024)
