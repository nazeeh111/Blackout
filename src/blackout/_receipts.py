"""Keep persisted device work authoritative across manual and automatic resumes."""

from __future__ import annotations

from pathlib import Path

from ._io import fingerprint, read, write
from .experiment import Batch
from .joint import JointBatch


class JobJournal:
    """Replay a serial assignment in scheduled order before asking for more work."""

    def __init__(self, ticket, directory):
        self.seen = set()
        self.saved = set()
        self.folder = None
        if directory is None:
            return
        folder = Path(directory) / ticket.token
        if folder.is_symlink():
            raise ValueError("Receipt directory cannot be a symbolic link")
        self.folder = folder
        self.saved = set(folder.glob("*.json"))
        if any(p.is_symlink() or not p.is_file() for p in self.saved):
            raise ValueError("Expected regular job receipt files")
        ref = folder / "assignment.json"
        if ref in self.saved:
            self.saved.remove(ref)
            if fingerprint(read(ref)) != fingerprint(ticket.dump()):
                raise ValueError("Saved allocation changed")
        elif self.saved:
            raise ValueError("Missing assignment for existing job receipts")
        else:
            write(ref, ticket.dump())

    def receive(self, job, acquire):
        path = self.folder / f"{job.index}.json" if self.folder else None
        restored = bool(self.saved)
        if restored:
            # Job indices can be sparse when an arm was assigned zero copies.
            if path not in self.saved:
                raise ValueError("Saved receipts are not a prefix of the assigned jobs")
            answer = job.validate(read(path))
            self.saved.remove(path)
        else:
            if path is not None and (path.exists() or path.is_symlink()):
                raise ValueError("Job receipts changed during collection")
            answer = job.validate(acquire(job))
        if answer["job"] in self.seen:
            raise ValueError("Duplicate job identifier")
        if path is not None and not restored:
            write(path, answer)
        self.seen.add(answer["job"])
        return answer

    def finish(self):
        if self.saved:
            raise ValueError("Saved receipts extend past the assigned jobs or stopping point")


def home(checkpoint):
    return None if checkpoint is None else Path(str(Path(checkpoint).absolute()) + ".jobs")


def bind(previous, checkpoint, ticket):
    new = home(checkpoint)
    if previous is None or new == previous:
        return new
    if new is None:
        return previous
    if ticket is not None and (
        (previous / ticket.token).exists() or (previous / (ticket.token + ".json")).exists()
    ):
        raise ValueError("Keep this request with its original receipt directory")
    return new


def reconcile(folder, ticket, answer):
    """A manual receipt must include the identical already delivered prefix."""
    if folder is None:
        return
    if isinstance(ticket, (Batch, JointBatch)):
        from .stream import Stream

        path = folder / (ticket.token + ".json")
        if not path.exists():
            return
        saved = Stream.load(path, ticket).dump()
        past = saved["parts"]
        new = answer.get("parts", [])
        if new[: len(past)] != past or saved["finished"] and new != past:
            raise ValueError("Manual return differs from saved stream receipts")
        return
    from .trial import Trial

    group = folder / ticket.token
    if not group.exists():
        return
    if read(group / "assignment.json") != ticket.dump():
        raise ValueError("Saved job allocation differs")
    parts = answer["parts"]
    if isinstance(ticket, Trial):
        given = {str(job.index): part for job, part in zip(ticket.jobs, parts, strict=True)}
    else:
        given = {str(i): part for i, part in enumerate(parts)}
    for path in group.glob("*.json"):
        if path.name == "assignment.json":
            continue
        if path.stem not in given or fingerprint(read(path)) != fingerprint(given[path.stem]):
            raise ValueError("Manual return omits or changes an already saved job")
