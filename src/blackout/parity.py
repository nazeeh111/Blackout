"""Archive support for data released as parity totals only.

Do not expand a parity table into fabricated single-qubit outcomes. A row
corresponds to one measured Pauli observable on one batch of source copies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import cached_property

from ._io import fingerprint, label, read, real, strict, whole, write
from .circuits import IDENTITY, parse, word_name
from .shadows import Coverage


@dataclass(frozen=True)
class Parities:
    """Counts of the +1 and -1 products, including explicit erasures."""

    job: str
    word: str
    plus: int
    minus: int
    lost: int = 0

    def __post_init__(self):
        label(self.job, "job")
        for n in (self.plus, self.minus, self.lost):
            whole(n)
        whole(self.shots, "attempts", 1)

    @property
    def shots(self):
        return self.plus + self.minus + self.lost


@dataclass(frozen=True)
class ParityLog:
    source: str
    wires: int
    rows: tuple[Parities, ...]
    provenance: str = "external-unverified"
    calibration_shots: int = 0
    bias_bound: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "rows", tuple(self.rows))
        label(self.source, "source")
        whole(self.wires, "wires", 1, 65536)
        if self.provenance not in ("archive", "external-unverified", "simulation"):
            raise ValueError("Specify provenance")
        jobs = set()
        for row in self.rows:
            if not isinstance(row, Parities) or row.job in jobs:
                raise ValueError("Use Parities with unique jobs")
            if parse(row.word, self.wires) == IDENTITY:
                raise ValueError("A parity measurement needs at least one wire")
            jobs.add(row.job)
        whole(self.calibration_shots, "calibration")
        whole(self.cost, "total shots")
        object.__setattr__(self, "bias_bound", real(self.bias_bound, "bias", 0.0, 2.0))

    @property
    def n(self):
        return sum(row.shots for row in self.rows)

    @property
    def rows_with_loss(self):
        return sum(row.lost for row in self.rows)

    @property
    def cost(self):
        return self.n + self.calibration_shots

    @property
    def _origins(self):
        return tuple((row.job, 0, row.shots) for row in self.rows)

    @cached_property
    def _stats(self):
        data = {}
        for row in self.rows:
            key = parse(row.word, self.wires)
            old = data.get(key, Coverage(0, 0, 0))
            data[key] = Coverage(
                old.matches + row.shots, old.lost + row.lost, old.signed + row.plus - row.minus
            )
        return data

    def coverage(self, word):
        code = parse(word, self.wires)
        if code == IDENTITY:
            return Coverage(self.n, 0, self.n)
        return self._stats.get(code, Coverage(0, 0, 0))

    def moments(self, words):
        import numpy as np

        from .shadows import Unsupported

        if isinstance(words, str):
            words = (words,)
        data = [(word_name(parse(w, self.wires)), self.coverage(w)) for w in words]
        missing = [w for w, c in data if not c.matches]
        if missing:
            raise Unsupported(missing)
        return np.array([c.mean for _, c in data])

    def dump(self):
        return {"format": "blackout.parities/2", **asdict(self)}

    @cached_property
    def digest(self):
        return fingerprint(self.dump())

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)

    @classmethod
    def load(cls, path):
        doc = read(path)
        strict(doc, {"format", *cls.__dataclass_fields__})
        if doc.pop("format") != "blackout.parities/2":
            raise ValueError("Unknown parity archive")
        doc["rows"] = tuple(
            Parities(**strict(row, Parities.__dataclass_fields__)) for row in doc["rows"]
        )
        return cls(**doc)
