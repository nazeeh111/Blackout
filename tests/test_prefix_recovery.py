"""Small durable cursor, immutable receipts, and no duplicate physical job."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from blackout import Lab, Run
from blackout._io import read, write
from blackout.experiment import Return
from blackout.memory import MemorySource
from blackout.stream import Stream


def assigned():
    lab = Lab.empty(2, source="variance", anytime=True, batch=10000, budget=10000)
    q = lab.compare({"X0 X1": 0.5, "Z0 Z1": -0.5})
    job = lab.start(lab.joint(q, gain=0.1, disagreement=0.1, sequential=True))
    return lab, job


class TestPrefixRecovery(unittest.TestCase):
    def test_refit_training_resumes_after_provider_accepts_but_before_reply(self):
        src = MemorySource(3, seed=1028, phase=0.8)
        log = src.archive(128)
        lab = Lab(log, anytime=True, budget=384, batch=384, max_rank=2)
        run = Run.random_access(lab)
        physical = {}
        calls = []

        def acquire(piece):
            calls.append(piece.token)
            if piece.token not in physical:
                physical[piece.token] = src.acquire(piece)
                if len(physical) == 2:
                    raise InterruptedError("provider already accepted the job")
            return physical[piece.token]

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "run.json"
            with self.assertRaises(InterruptedError):
                run.collect(acquire, chunk=64, checkpoint=path)
            resumed = Run.load(path, log)
            result = resumed.collect(acquire, chunk=64, checkpoint=path)
            self.assertEqual(calls[1], calls[2])
            self.assertEqual(calls.count(calls[0]), 1)
            self.assertEqual(resumed.lab.costs["queries"], len(physical))
            self.assertEqual(
                resumed.lab.costs["additional"], sum(x["shots"] for x in physical.values())
            )
            self.assertLessEqual(resumed.lab.costs["additional"], 384)
            resumed.lab.verify(result)
            saved = Run.load(path, log)
            self.assertEqual(result.dump(), saved.inspect().dump())

    def test_crash_between_receipt_and_cursor(self):
        lab, job = assigned()
        with tempfile.TemporaryDirectory() as directory:
            calls = Counter()

            def collect(piece):
                calls[piece.token] += 1
                return piece.reply({"00": piece.shots}, job=piece.token)

            def cut(path, row, **opts):
                if row.get("count") == 2:
                    raise InterruptedError("power failure")
                return write(path, row, **opts)

            with patch("blackout.stream.write", side_effect=cut), self.assertRaises(InterruptedError):
                job.collect(collect, chunk=17, directory=directory)
            cursor = Path(directory) / (job.token + ".json")
            self.assertEqual(read(cursor)["count"], 1)
            saved = Stream.load(cursor, job)
            self.assertEqual(saved.progress.jobs, 2)
            result = job.collect(collect, chunk=17, directory=directory)
            self.assertEqual(max(calls.values()), 1)
            self.assertEqual(job.collect(collect, chunk=17, directory=directory), result)
            self.assertEqual(max(calls.values()), 1)
            self.assertTrue(read(cursor)["finished"])
            self.assertNotIn("parts", read(cursor))
            self.assertEqual(read(cursor)["count"], len(result["parts"]))
            lab.verify(lab.resume(result))
            tail = next(Path(str(cursor) + ".parts").glob("*.json"))
            tail.unlink()
            with self.assertRaisesRegex(ValueError, "Missing"):
                job.collect(collect, chunk=17, directory=directory)

    def test_recovery_and_step_work_do_not_rescan_every_accepted_prefix(self):
        _, job = assigned()
        run = job.stream(chunk=1)
        import blackout.stream

        original = blackout.stream.receipt
        for k in (16, 32, 64):
            visited = []

            def record(batch, parts, visited=visited):
                visited.append(len(parts))
                return original(batch, parts)

            with (
                patch("blackout.stream.receipt", side_effect=record),
                tempfile.TemporaryDirectory() as d,
            ):
                while run.progress is None or run.progress.jobs < k:
                    piece = run.ask()
                    run.resume(piece.reply({"00": 1}, job=piece.token))
                self.assertFalse(visited)
                path = run.save(Path(d) / "snapshot.json")
                copy = Stream.load(path, job)
                self.assertEqual(copy.progress, run.progress)
                self.assertLessEqual(sum(visited), 2 * k)
                self.assertEqual(copy.ask(), run.ask())

    def test_sign_accumulation_matches_full_return_with_64th_bit_and_loss(self):
        lab = Lab.empty(64, source="wide", anytime=True, batch=4096, budget=4096)
        q = lab.compare({"Z63": 0.5, "Z0": -0.5}, anchors=())
        ticket = lab.ask(q)
        stream = ticket.stream(chunk=257, width=0)
        while piece := stream.ask():
            n = piece.shots - 1
            row = {format(x | ((x % 2) << 63), "064b"): 1 for x in range(n)}
            stream.resume(piece.reply(row, lost=1, job=piece.token))
        complete = stream.finish()
        full = Return(ticket, complete)
        self.assertEqual(stream.progress.attempts, full.attempts)
        self.assertAlmostEqual(stream.progress.lower, full.interval[0] + ticket.stopping[0], places=13)
        self.assertAlmostEqual(stream.progress.upper, full.interval[1] + ticket.stopping[1], places=13)
        for code in ((0, 1), (0, 1 << 63), (0, 1 | (1 << 63))):
            expected = sum(n * (-1) ** ((key & code[1]).bit_count()) for key, n in full.bits)
            self.assertEqual(full.parity(code).signed, expected)
        lab.verify(lab.resume(complete))
