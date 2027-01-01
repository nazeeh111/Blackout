"""Interruptible collection of one precommitted, variance-sensitive score.

A lab issues one batch. The instrument can fulfil it with several jobs
on the same calibration. Each Portion has its own stable idempotency key.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ._betting import bounds, patterns
from ._io import fingerprint, label, read, real, strict, whole, write
from .experiment import Batch, _histogram
from .joint import JointBatch


@dataclass(frozen=True)
class Portion:
    """One physical job of a longer, precommitted measurement."""

    batch: Batch | JointBatch
    offset: int
    shots: int

    @property
    def basis(self):
        return self.batch.basis

    @property
    def source(self):
        return self.batch.source

    @property
    def calibration_shots(self):
        return self.batch.calibration_shots if self.offset == 0 else 0

    @property
    def cost(self):
        return self.shots + self.calibration_shots

    @property
    def token(self):
        return fingerprint([self.batch.token, self.offset, self.shots])

    def circuit(self):
        return self.batch.circuit()

    def qasm(self):
        return self.batch.qasm()

    def reply(self, counts, *, job, lost=0):
        return dict(
            token=self.token,
            source=self.source,
            shots=self.shots,
            job=label(job, "job"),
            lost=lost,
            counts=_histogram(counts, self.batch.wires, self.shots, lost),
        )


def receipt(batch, parts):
    """Validate a contiguous prefix, starting at shot zero."""
    if batch.stopping is None or not parts:
        raise ValueError("A stopped receipt needs a sequential batch and at least one return")
    n = 0
    jobs = set()
    counts = Counter()
    lost = 0
    rows = []
    for part in parts:
        strict(part, "token source shots job lost counts".split())
        k = whole(part["shots"], "portion size", 1, batch.shots - n)
        piece = Portion(batch, n, k)
        item = piece.reply(part["counts"], job=part["job"], lost=part["lost"])
        if part != item or item["job"] in jobs:
            raise ValueError("Reordered, duplicate or detached job")
        rows.append(item)
        jobs.add(item["job"])
        n += k
        lost += item["lost"]
        counts.update(item["counts"])
    return (
        dict(
            format="blackout.stream-return/1",
            token=batch.token,
            source=batch.source,
            lost=lost,
            parts=rows,
        ),
        dict(counts),
        n,
    )


@dataclass(frozen=True)
class Progress:
    """Signed distance to the decision margin for this frozen proposal."""

    lower: float
    upper: float
    attempts: int
    lost: int
    jobs: int
    cost: int
    target: float = 0.0

    @property
    def status(self):
        if self.upper < self.lower:
            return "conflict"
        if self.lower > 0:
            return "better"
        if self.upper < 0:
            return "worse"
        if self.upper < self.target:
            return "below_target"
        return "unresolved"


class _Journal:
    """One immutable file per received job and a small atomic cursor.

    The cursor may lag the files by exactly one when interrupted between
    the two writes. Recovery validates that last file before any callback.
    """

    kind = "blackout.stream-journal/1"

    def __init__(self, path, stream):
        self.path = Path(path)
        self.folder = Path(str(path) + ".parts")
        if self.folder.is_symlink() or self.path.is_symlink():
            raise ValueError("Use an unlinked stream checkpoint")
        self.head = dict(
            format=self.kind, token=stream._batch.token, chunk=stream._chunk, width=stream._width
        )
        self.tail = fingerprint(self.head)
        self.count = 0

    def _next(self):
        return self.folder / f"{self.count:010d}.json"

    def _advance(self, doc):
        self.tail = doc["sha256"]
        self.count += 1

    def cursor(self, finished):
        row = dict(**self.head, count=self.count, tail=self.tail, finished=finished)
        return dict(**row, sha256=fingerprint(row))

    def append(self, answer):
        row = dict(previous=self.tail, part=answer)
        doc = dict(**row, sha256=fingerprint(row))
        target = self._next()
        if target.exists():
            if target.is_symlink() or read(target) != doc:
                raise ValueError("Changed stream journal")
        else:
            write(target, doc)
        self._advance(doc)

    def seal(self, finished):
        doc = self.cursor(finished)
        write(self.path, doc, replace=self.path.exists())
        self._saved = doc

    def recover(self, doc, stream):
        count = whole(doc["count"], "received jobs", 0, stream._batch.shots)
        closed = doc["finished"]
        size = sum(1 for _ in self.folder.glob("*.json"))
        if type(closed) is not bool or size < count or size > count + int(not closed):
            raise ValueError("Missing or unexpected stream journal entry")
        for j in range(size + 1):
            if j == count and doc != self.cursor(closed):
                raise ValueError("Changed checkpoint for this instrument")
            if j == size:
                break
            path = self._next()
            if path.is_symlink() or not path.exists():
                raise ValueError("Missing stream portion")
            row = read(path)
            strict(row, ("previous", "part", "sha256"))
            if row["previous"] != self.tail or row["sha256"] != fingerprint(
                dict(previous=self.tail, part=row["part"])
            ):
                raise ValueError("Changed stream journal")
            stream.resume(row["part"])
            self._advance(row)
        if closed:
            if not count:
                raise ValueError("Closed empty stream")
            stream._closed = True
        self._saved = doc
        stream._recovered = self


class Stream:
    """Collect a physical prefix. Resume the lab with the final receipt.

    Progress is a stopping signal. Deployment always requires the lab's
    full physical and statistical comparison after the return.
    """

    def __init__(self, batch, *, chunk=64, width=None):
        if not isinstance(batch, (Batch, JointBatch)) or batch.stopping is None:
            raise ValueError("Enable anytime=True on the lab before requesting shots")
        if isinstance(batch, JointBatch):
            batch.require_assignment()
        self._batch = batch
        self._chunk = whole(chunk, "chunk", 1, 10**9)
        self._width = None if width is None else real(width, "target width", 0.0)
        self._parts = []
        self._jobs = set()
        self._cells = [0, 0, 0, 0]
        self._signs = Counter()
        self._closed = False
        self._progress = None
        self._recovered = None

    @property
    def progress(self):
        return self._progress

    def ask(self):
        if self._closed:
            return None
        info = self._progress
        if info is not None and (
            info.attempts == self._batch.shots
            or info.status == "conflict"
            or (
                info.status != "unresolved"
                if self._width is None
                else info.upper - info.lower <= self._width
            )
        ):
            return None
        off = info.attempts if info else 0
        return Portion(self._batch, off, min(self._chunk, self._batch.shots - off))

    def resume(self, reply):
        piece = self.ask()
        if piece is None or reply.get("token") != piece.token:
            raise ValueError("No matching pending portion")
        batch = self._batch
        strict(reply, "token source shots job lost counts".split())
        row = piece.reply(reply["counts"], job=reply["job"], lost=reply["lost"])
        if row != reply or row["job"] in self._jobs:
            raise ValueError("Changed, reordered or repeated portion")
        n = piece.offset + piece.shots
        lost = (self._progress.lost if self._progress else 0) + row["lost"]
        if isinstance(batch, JointBatch):
            cells = batch.cells(row["counts"])
            self._cells = [a + b for a, b in zip(self._cells, cells, strict=True)]
            lo, hi = batch.bounds(self._cells, n, lost)
        else:
            bits = tuple((int(k, 2), v) for k, v in row["counts"].items() if v)
            self._signs.update(dict(patterns(batch, bits, None)))
            (lo, hi), _ = bounds(batch, sorted(self._signs.items()), None, n, lost)
        self._parts.append(row)
        self._jobs.add(row["job"])
        lower, upper = batch.stopping
        self._progress = Progress(
            lower + lo,
            upper + hi,
            n,
            lost,
            len(self._parts),
            n + batch.calibration_shots,
            (
                batch.adaptive.target + batch.threshold
                if isinstance(batch, JointBatch) and batch.adaptive
                else 0.0
            ),
        )
        return self._progress

    def finish(self):
        """Return every completed portion, even after a manual stop."""
        response = receipt(self._batch, self._parts)[0]
        self._closed = True
        return response

    def dump(self):
        doc = dict(
            format="blackout.stream/1",
            token=self._batch.token,
            chunk=self._chunk,
            width=self._width,
            finished=self._closed,
            parts=receipt(self._batch, self._parts)[0]["parts"] if self._parts else [],
        )
        return {**doc, "sha256": fingerprint(doc)}

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)

    @classmethod
    def load(cls, path, batch):
        doc = read(path)
        if doc["format"] == _Journal.kind:
            obj = cls(batch, chunk=doc["chunk"], width=doc["width"])
            _Journal(path, obj).recover(doc, obj)
            return obj
        strict(doc, "format token chunk width parts finished sha256".split())
        if doc["token"] != batch.token or doc["sha256"] != fingerprint(
            {k: v for k, v in doc.items() if k != "sha256"}
        ):
            raise ValueError("Changed stream or wrong request")
        obj = cls(batch, chunk=doc["chunk"], width=doc["width"])
        for answer in doc["parts"]:
            obj.resume(answer)
        if doc["finished"]:
            obj.finish()
        if doc != obj.dump():
            raise ValueError("Stream replay differs")
        return obj

    def run(self, acquire, *, checkpoint=None, stop=None):
        """Use a token-idempotent instrument. Persist before and after each job."""
        journal = None
        if checkpoint is not None:
            target = Path(checkpoint)
            journal = _Journal(target, self)
            if target.exists():
                prior = read(target)
                if prior.get("format") == _Journal.kind:
                    recovered = self._recovered
                    if (
                        recovered is None
                        or recovered.path != target
                        or recovered.count != len(self._parts)
                    ):
                        raise FileExistsError("Load the existing stream before collecting more shots")
                    if prior != recovered._saved:
                        raise FileExistsError("The stream checkpoint changed. Reload it first.")
                    journal = recovered
                elif prior != self.dump():
                    raise FileExistsError("Load the existing stream before collecting more shots")
            for part in self._parts[journal.count :]:
                journal.append(part)
            if journal._next().exists():
                raise ValueError("Existing stream receipt requires recovery")
            journal.seal(self._closed)
            self._recovered = journal
        while (piece := self.ask()) is not None:
            # Re-evaluate a saved complete prefix BEFORE issuing another
            # job, even if a callback was interrupted on the previous run.
            if self._parts and stop is not None and stop(receipt(self._batch, self._parts)[0]):
                break
            self.resume(acquire(piece))
            if journal is not None:
                journal.append(self._parts[-1])
                journal.seal(False)
        result = self.finish()
        if journal is not None:
            journal.seal(True)
        return result


def collect(batch, acquire, *, chunk=64, width=None, directory=None, stop=None):
    """One checkpoint per batch. Safe to re-enter after an interruption."""
    path = None if directory is None else Path(directory) / (batch.token + ".json")
    obj = Stream(batch, chunk=chunk, width=width)
    if path is not None and path.exists():
        recovered = Stream.load(path, batch)
        if obj._chunk != recovered._chunk or obj._width != recovered._width:
            raise ValueError("Keep the original chunk size and stopping rule on resume")
        obj = recovered
    return obj.run(acquire, checkpoint=path, stop=stop)
