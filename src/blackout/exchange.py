"""A local file handoff to a measurement operator. Never connects to hardware."""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ._io import fingerprint, label, read, strict, whole, write, write_text
from .circuits import measurement
from .experiment import _histogram
from .strata import Strata
from .trial import Trial


@dataclass(frozen=True)
class Job:
    """The portable part of an acquisition. Contains no training outcomes."""

    token: str
    source: str
    basis: tuple[int, ...]
    shots: int
    calibration_shots: int

    def __post_init__(self):
        if (
            not isinstance(self.token, str)
            or len(self.token) != 64
            or set(self.token) - set("0123456789abcdef")
        ):
            raise ValueError("Invalid request identifier")
        label(self.source)
        whole(self.shots, "shots", 1, 10**9)
        whole(self.calibration_shots, "calibration attempts", 0, 10**9)
        if (
            not self.basis
            or type(self.basis) is not tuple
            or any(type(k) is not int or k not in (0, 1, 2) for k in self.basis)
        ):
            raise ValueError("Use a Pauli product setting in wire order")

    @classmethod
    def from_request(cls, request):
        return cls(
            request.token,
            request.source,
            tuple(request.basis),
            request.shots,
            request.calibration_shots,
        )

    def circuit(self):
        return measurement(self.basis)

    @property
    def cost(self):
        return self.shots + self.calibration_shots

    @property
    def qasm_sha256(self):
        return hashlib.sha256(self.circuit().qasm().encode("utf8")).hexdigest()

    def check_qasm(self, path):
        """Check transported bytes before loading them into any SDK."""
        path = Path(path)
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != self.qasm_sha256:
            raise ValueError("Measurement circuit differs from the assigned setting")

    def dump(self):
        data = dict(format="blackout.job/1", qasm_sha256=self.qasm_sha256, **asdict(self))
        data["basis"] = list(self.basis)
        return {**data, "sha256": fingerprint(data)}

    @classmethod
    def load(cls, path):
        job = cls.from_dict(read(path))
        circuit = Path(path).with_suffix(".qasm")
        if circuit.exists() or circuit.is_symlink():
            job.check_qasm(circuit)
        return job

    @classmethod
    def from_dict(cls, doc):
        job = cls(
            doc["token"], doc["source"], tuple(doc["basis"]), doc["shots"], doc["calibration_shots"]
        )
        if job.dump() != doc:
            raise ValueError("Changed measurement job")
        return job

    def counts(self, counts, *, job, lost=0):
        """Prepare a reply from a single histogram in descending wire order."""
        return dict(
            token=self.token,
            source=self.source,
            job=label(job, "instrument job ID"),
            qasm_sha256=self.qasm_sha256,
            lost=lost,
            counts=_histogram(counts, len(self.basis), self.shots, lost),
        )

    def samples(self, bits, *, job, lost=0):
        """Convert integer samples with columns in increasing wire order."""
        x = np.asarray(bits)
        if (
            x.shape != (self.shots - whole(lost, "lost", 0, self.shots), len(self.basis))
            or x.dtype.kind not in "ubi"
            or not np.all((x == 0) | (x == 1))
        ):
            raise ValueError("Supply one binary row per intact shot, wire zero in column zero")
        counts = Counter("".join(map(str, row[::-1])) for row in x.astype(np.int8))
        return self.counts(dict(counts), job=job, lost=lost)

    def save_reply(self, folder, reply):
        """Write one immutable count file for transport back to the trainer."""
        return write(Path(folder) / (self.token + ".json"), self.validate(reply))

    def validate(self, reply):
        strict(reply, "source token job counts lost qasm_sha256".split())
        expected = self.counts(reply["counts"], job=reply["job"], lost=reply["lost"])
        if reply != expected:
            raise ValueError("Wrong source, job token or circuit digest")
        return expected


def _immutable(path, doc):
    if path.is_symlink():
        raise ValueError("Use plain files for the exchange")
    if path.exists():
        if fingerprint(read(path)) != fingerprint(doc):
            raise ValueError(f"Different contents at {path.name}")
    else:
        write(path, doc)


class _Waiting(Exception):
    pass


class Exchange:
    """Send only the listed requests. Keep the study and receipts private."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.requests = self.folder / "requests"
        self.returns = self.folder / "returns"
        self.checkpoint = self.folder / "validation.json"
        self._index = self.folder / "receipts.json"
        self._jobs = {}
        self._answers = {}

    def _seal(self):
        doc = dict(
            jobs={k: v.dump() for k, v in self._jobs.items()},
            returns={k: fingerprint(row) for k, row in self._answers.items()},
        )
        write(self._index, doc, replace=self._index.exists())

    def _readback(self, known):
        """Check accepted job identities before publishing any new request."""
        index = read(self._index) if self._index.exists() else dict(jobs={}, returns={})
        strict(index, ("jobs", "returns"))
        self._jobs = {k: Job.from_dict(v) for k, v in index["jobs"].items()}
        self._answers = {}
        for pattern in ("*.json", "*.qasm"):
            if any(p.stem not in self._jobs for p in self.requests.glob(pattern)):
                raise ValueError("Unrecognized request file in exchange")
        for token, job in self._jobs.items():
            if job.token != token:
                raise ValueError("Changed job identifier")
            self._issue(job)
        seen = set(known)
        for path in self.returns.glob("*.json"):
            if path.stem not in self._jobs or path.is_symlink():
                raise ValueError("Unexpected return file")
            reply = self._jobs[path.stem].validate(read(path))
            if reply["job"] in seen:
                raise ValueError("Instrument job ID already used")
            seen.add(reply["job"])
            self._answers[path.stem] = reply
        for k, v in index["returns"].items():
            if k not in self._answers or fingerprint(self._answers[k]) != v:
                raise ValueError("A previous return was removed or changed")
        if len(self._answers) != len(index["returns"]):
            self._seal()

    def _issue(self, job):
        path = self.requests / job.token
        _immutable(path.with_suffix(".json"), job.dump())
        qasm = path.with_suffix(".qasm")
        if not qasm.exists() and not qasm.is_symlink():
            write_text(qasm, job.circuit().qasm())
        job.check_qasm(qasm)

    def _read(self, request):
        job = Job.from_request(request)
        if job.token not in self._answers:
            raise _Waiting(request)
        if job != self._jobs[job.token]:
            raise ValueError("The request does not match its saved assignment")
        row = self._answers[job.token]
        return request.reply(row["counts"], job=row["job"], lost=row["lost"])

    def _summary(self, status, task):
        waiting = [token for token in self._jobs if token not in self._answers]
        return dict(
            status=status,
            source=task.lab.initial.source,
            closed_costs=task.lab.costs,
            waiting=sorted(waiting),
            issued_attempts=sum(j.cost for j in self._jobs.values()),
            received_attempts=sum(self._jobs[t].cost for t in self._answers),
            jobs_issued=len(self._jobs),
            jobs_received=len(self._answers),
        )

    def advance(self, task):
        """Read receipts up to the next unfilled job or complete decision."""
        from .validation import Validation

        if not isinstance(task, Validation):
            raise TypeError("Supply a validation of one frozen comparison")
        if self.checkpoint.exists() and read(self.checkpoint) != task.dump():
            raise FileExistsError("Reload the existing validation before continuing")
        if not self.checkpoint.exists() and self.folder.exists() and any(self.folder.iterdir()):
            raise FileExistsError("Use a new exchange directory")
        if self.folder.is_symlink() or self.checkpoint.is_symlink() or self._index.is_symlink():
            raise ValueError("Use a private, unlinked folder")
        task._bind_exchange(self.checkpoint)
        for d in (self.requests, self.returns):
            if d.is_symlink():
                raise ValueError("Use plain exchange directories")
            d.mkdir(exist_ok=True, parents=True)
        # Previous jobs already paid by the underlying lab cannot be used
        # as new evidence even when the source identifier matches.
        known = {name for row in task.lab._history[: task.start] for name in row.jobs}
        known.update(name for name, _, _ in task.lab.initial._origins)
        self._readback(known)
        while (ticket := task.ask()) is not None:
            task.save(self.checkpoint, replace=self.checkpoint.exists())
            try:
                if isinstance(ticket, (Trial, Strata)):
                    result = ticket.collect(self._read)
                else:
                    result = ticket.collect(self._read, chunk=task.chunk)
            except _Waiting as wait:
                missing = wait.args[0]
                if isinstance(ticket, Trial):
                    todo = ticket.jobs
                elif isinstance(ticket, Strata):
                    todo = ticket.jobs(missing.index // len(ticket.terms))
                else:
                    todo = (missing,)
                for request in todo:
                    job = Job.from_request(request)
                    if self._jobs.setdefault(job.token, job) != job:
                        raise ValueError("Incompatible handoff") from wait
                # Save the identity before making an order visible. A retry
                # can finish the same files without authorizing new work.
                self._seal()
                for request in todo:
                    self._issue(self._jobs[request.token])
                return self._summary("waiting", task)
            task._accept(result, checkpoint=self.checkpoint)
        task.save(self.checkpoint, replace=self.checkpoint.exists())
        if set(self._answers) != set(self._jobs):
            raise ValueError("Unreconciled issued jobs remain")
        status, reason = task.decision()
        task.lab.verify(reason)
        _immutable(self.folder / "study.json", task.lab.dump())
        _immutable(self.folder / "decision.json", reason.dump())
        for j, doc in enumerate(task.proofs, 1):
            _immutable(self.folder / f"design-{j}.json", doc)
        return self._summary(status, task)

    def resume(self, log):
        from .validation import Validation

        return self.advance(Validation.load(self.checkpoint, log))
