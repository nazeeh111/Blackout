"""Learn a compressed Pauli correction from three-bit measurement records.

The sender sees two syndrome bits. Only the receiver knows the query axis.
The calibration label never enters either controller. See docs/phoenix.md.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ._io import fingerprint, label, real, strict, whole, write, write_text
from .circuits import Circuit, measurement

_AXES = "XYZ"
_FIELDS = tuple(a + str(x) for a in _AXES for x in (0, 1))
_PAULIS = ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0))
_TABLE = ((0, 1), (1, 0), (0, 0), (1, 1))


def _weights(mix):
    row = tuple(real(w, "task weight", 0, 1e50) for w in mix)
    if len(row) != 3 or max(row) == 0:
        raise ValueError("Use three nonnegative weights in X,Y,Z order")
    return tuple(v / math.fsum(row) for v in row)


def _partitions(bits):
    """Unlabelled partitions of four syndromes, once each."""
    limit = 1 << whole(bits, "message bits", 0, 2)
    for labels in itertools.product(range(limit), repeat=3):
        row = (0, *labels)
        if all(v <= 1 + max(row[:i]) for i, v in enumerate(row) if i):
            yield row


@dataclass(frozen=True)
class Decoder:
    """Four sender entries, then one triple of response codes per message."""

    mode: str
    encoding: tuple[int, ...]
    actions: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        if (
            self.mode not in ("frame", "readout")
            or not 1 <= len(self.actions) <= 4
            or len(self.encoding) != 4
        ):
            raise ValueError("Specify a frame or readout with one to four messages")
        if type(self.actions) is not tuple or type(self.encoding) is not tuple:
            raise ValueError("Supply immutable response and encoding tables")
        if set(whole(i, "message", 0, 3) for i in self.encoding) != set(range(len(self.actions))):
            raise ValueError("Use every assigned message")
        for row in self.actions:
            if (
                type(row) is not tuple
                or len(row) != 3
                or any(type(k) is not int or k not in range(4) for k in row)
                or self.mode == "frame"
                and row not in _PAULIS
            ):
                raise ValueError("Invalid correction rule for the selected decoder")

    @property
    def bits(self):
        return (len(self.actions) - 1).bit_length()

    def encode(self, low, high):
        """The sender never sees Bob's bit or axis."""
        return self.encoding[whole(low, "low bit", 0, 1) + 2 * whole(high, "high bit", 0, 1)]

    def decode(self, message, axis, observed):
        """After an uncorrected readout, map an outcome bit to a label bit."""
        if axis not in tuple(_AXES):
            raise ValueError("Use X, Y or Z")
        code = self.actions[whole(message, "message", 0, len(self.actions) - 1)][_AXES.index(axis)]
        return _TABLE[code][whole(observed, "outcome", 0, 1)]

    def correction(self, message):
        """Equivalent ideal gate if a reusable Pauli frame was requested."""
        if self.mode != "frame":
            raise ValueError("Readout rules need not define a channel on a qubit")
        triple = self.actions[whole(message, "message", 0, len(self.actions) - 1)]
        rule = _PAULIS.index(triple)
        gate = Circuit(1)
        return getattr(gate, "ixyz"[rule])(0) if rule else gate

    def dump(self):
        return dict(
            mode=self.mode, encoding=list(self.encoding), actions=[list(v) for v in self.actions]
        )

    @classmethod
    def from_dict(cls, doc):
        strict(doc, ("mode", "encoding", "actions"))
        return cls(doc["mode"], tuple(doc["encoding"]), tuple(tuple(a) for a in doc["actions"]))


@dataclass(frozen=True)
class Challenge:
    """On this log, how far ahead of every permitted alternative is the decoder?"""

    log: object
    decoder: Decoder
    mix: tuple
    against: str
    bits: int
    accuracy: tuple
    best: tuple
    lower: float
    upper: float

    @property
    def status(self):
        return "better" if self.lower > 0 else "worse" if self.upper < 0 else "unresolved"

    def dump(self):
        return dict(
            format="blackout.syndrome/1",
            log=self.log.dump(),
            decoder=self.decoder.dump(),
            mix=list(self.mix),
            against=self.against,
            bits=self.bits,
            status=self.status,
            accuracy=list(self.accuracy),
            best=list(self.best),
            lower=self.lower,
            upper=self.upper,
        )

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)

    def export(self, path):
        """Emit the requested axes and the software protocol."""
        if self.status != "better":
            raise ValueError("The available measurements do not resolve an improvement")
        self.log.verify(self)
        root = Path(path)
        root.mkdir(parents=True, exist_ok=False)
        self.save(root / "syndrome.json")
        write(root / "decoder.json", self.decoder.dump())
        for j, a in enumerate(_AXES):
            if self.mix[j]:
                write_text(root / f"read-{a}.qasm", measurement((j,)).qasm())
        return root


@dataclass(frozen=True)
class SyndromeLog:
    """Matched-axis calibration. Each setting has its own fixed source law.

    Each histogram key has three bits in order: outcome, high, low.
    Labels X0 and X1 denote the +1 and -1 eigenstates queried along X.
    """

    source: str
    counts: tuple
    lost: tuple
    alpha: float = 0.05
    tv: float = 0.0
    calibration_shots: int = 0

    def __post_init__(self):
        label(self.source)
        real(self.alpha, "failure allowance", 1e-12, 0.5)
        real(self.tv, "conditional TV", 0, 1)
        whole(self.calibration_shots, "calibration shots")
        if (
            type(self.counts) is not tuple
            or type(self.lost) is not tuple
            or len(self.counts) != 6
            or len(self.lost) != 6
        ):
            raise ValueError("Use one count row per calibration label")
        for row, missing in zip(self.counts, self.lost, strict=True):
            if type(row) is not tuple or len(row) != 8:
                raise ValueError("Expected eight histogram cells")
            whole(sum(whole(n) for n in row) + whole(missing))

    @classmethod
    def from_counts(cls, counts, *, source, lost=None, **options):
        lost = {} if lost is None else lost
        if (
            not isinstance(counts, dict)
            or not isinstance(lost, dict)
            or (set(counts) | set(lost)) - set(_FIELDS)
        ):
            raise ValueError("Use calibration labels X0, X1, Y0, Y1, Z0, Z1")
        rows = []
        for name in _FIELDS:
            h = counts.get(name, {})
            if type(h) is not dict or set(h) - {format(i, "03b") for i in range(8)}:
                raise ValueError("Expected one histogram in outcome, high, low order")
            rows.append(tuple(h.get(format(i, "03b"), 0) for i in range(8)))
        return cls(source, tuple(rows), tuple(lost.get(k, 0) for k in _FIELDS), **options)

    @property
    def attempts(self):
        return tuple(sum(r) + lost for r, lost in zip(self.counts, self.lost, strict=True))

    @property
    def cost(self):
        return sum(self.attempts) + self.calibration_shots

    def dump(self):
        return {**asdict(self), "counts": [list(row) for row in self.counts], "lost": list(self.lost)}

    def _scores(self, mix):
        """Per syndrome, query and response code. Erasures have no credit."""
        points = np.zeros((4, 3, 4))
        uncertainty = radius = 0.0
        for j, w in enumerate(mix):
            if not w:
                continue
            a, b = self.attempts[2 * j : 2 * j + 2]
            if not a or not b:
                raise ValueError(f"Measure both signs along {_AXES[j]} before using this task")
            radius += w * min(
                2.0, math.sqrt(0.5 * math.log(19683 / self.alpha) * (1 / a + 1 / b)) + 2 * self.tv
            )
            for truth, n in enumerate((a, b)):
                k = 2 * j + truth
                uncertainty += w * self.lost[k] / (2 * n)
                cells = np.asarray(self.counts[k]).reshape(2, 4)
                points[:, j, :] += w / (2 * n) * (cells.T @ (np.asarray(_TABLE).T == truth))
        return points, uncertainty, radius

    def _fit(self, mode, bits, scores):
        if mode not in ("frame", "readout"):
            raise ValueError("Choose frame or readout")
        choice = None
        high = -1.0
        for assignment in _partitions(bits):
            actions = []
            value = 0.0
            for message in range(max(assignment) + 1):
                table = scores[np.asarray(assignment) == message].sum(axis=0)
                if mode == "frame":
                    row = max(_PAULIS, key=lambda a: sum(table[j, v] for j, v in enumerate(a)))
                else:
                    row = tuple(map(int, np.argmax(table, axis=1)))
                value += sum(table[j, v] for j, v in enumerate(row))
                actions.append(row)
            if value > high + 1e-15:
                choice = Decoder(mode, assignment, tuple(actions))
                high = float(value)
        return choice, high

    def fit(self, *, bits=1, mode="readout", mix=(1, 1, 1)):
        """Optimize the encoder and decoder jointly for this task mix."""
        return self._fit(mode, bits, self._scores(_weights(mix))[0])[0]

    def window(self, decoder, *, axis="Z", bits=1):
        """Where does a fixed decoder beat all Pauli frames?

        Vary one axis probability, splitting the rest evenly. Return an
        open certified interval or None. Check boundaries with challenge().
        The same simultaneous event covers a task picked after this search.
        """
        if not isinstance(decoder, Decoder) or axis not in tuple(_AXES):
            raise ValueError("Supply a Decoder and choose X, Y or Z")
        cap = 1 << whole(bits, "message bits", 0, 2)
        i = _AXES.index(axis)
        endpoints = []
        for mix in (tuple(float(j != i) / 2 for j in range(3)), tuple(float(j == i) for j in range(3))):
            p, loss, radius = self._scores(mix)
            score = math.fsum(
                float(p[s, j, v])
                for s, m in enumerate(decoder.encoding)
                for j, v in enumerate(decoder.actions[m])
            )
            frames = np.array(
                [
                    [math.fsum(float(p[s, j, v]) for j, v in enumerate(row)) for row in _PAULIS]
                    for s in range(4)
                ]
            )
            endpoints.append((score - loss - radius - 1e-12, frames))
        left, right = 0.0, 1.0
        for choice in itertools.product(range(4), repeat=4):
            if len(set(choice)) > cap:
                continue
            a, b = (
                score - math.fsum(float(row[j, v]) for j, v in enumerate(choice))
                for score, row in endpoints
            )
            if max(a, b) <= 0:
                return None
            if a <= 0:
                left = max(left, -a / (b - a))
            if b <= 0:
                right = min(right, a / (a - b))
        return (left, right) if left < right else None

    def challenge(self, decoder, *, against="frame", bits=1, mix=(1, 1, 1)):
        if not isinstance(decoder, Decoder):
            raise TypeError("Supply a fixed Decoder")
        mix = _weights(mix)
        points, lost, radius = self._scores(mix)
        _, opt = self._fit(against, bits, points)
        value = float(
            math.fsum(
                float(points[s, j, v])
                for s, m in enumerate(decoder.encoding)
                for j, v in enumerate(decoder.actions[m])
            )
        )
        lower = max(-1.0, value - opt - lost - radius - 1e-12)
        upper = min(1.0, value - opt + lost + radius + 1e-12)
        return Challenge(
            self, decoder, mix, against, bits, (value, value + lost), (opt, opt + lost), lower, upper
        )

    def verify(self, report):
        from .audit import check

        doc = report if isinstance(report, dict) else report.dump()
        if fingerprint(doc["log"]) != fingerprint(self.dump()):
            raise ValueError("Different calibration archive")
        return {**check(doc), "archive_matched": True}


_ARCHIVES = {
    "8ca87069f1faeb755afed55cb9d7e5ef72d3952c30acca9a9eb161e260f85bdb": (
        "dbkcb6gnceqs73aljkfg",
        1024,
        "software_corrected_fidelity",
    ),
    "68ca224e6e06b88f4536882d77a1581e28f32a0582d4ffc4a100d893b274a802": (
        "dbkcg0t6p51s73cmc3vg",
        4096,
        "bobfirst_software_corrected_fidelity",
    ),
}


def phoenix(path, **options):
    """Read either pinned, uncorrected ibm_phoenix teleportation histogram file."""
    import hashlib

    path = Path(path)
    if path.stat().st_size > 10000:
        raise ValueError("Unexpected Phoenix file size")
    blob = path.read_bytes()
    key = hashlib.sha256(blob).hexdigest()
    if key not in _ARCHIVES:
        raise ValueError("Unknown Phoenix archive revision")
    import json

    doc = json.loads(blob)
    job, n, field = _ARCHIVES[key]
    if doc["backend"] != "ibm_phoenix" or doc["mode"] != "hardware" or doc["shots_per_state"] != n:
        raise ValueError("Expected archived hardware trials")
    states = {"|0>": "Z0", "|1>": "Z1", "|+>": "X0", "|->": "X1", "|+i>": "Y0", "|-i>": "Y1"}
    rows = {}
    for item in doc["rows"]:
        name = states[item["state"]]
        if name in rows or item["basis"] != name[0] or sum(item["counts"].values()) != n:
            raise ValueError("Unexpected calibration row")

        # Independently reproduce the original conventional correction.
        def correct(k, name=name):
            out, high, low = map(int, k)
            change = {"X": low, "Z": high, "Y": low ^ high}[name[0]]
            return out ^ change == int(name[1])

        hits = sum(v for k, v in item["counts"].items() if correct(k))
        if hits / n != item[field]:
            raise ValueError("The reported correction and bit order disagree")
        rows[name] = item["counts"]
    strict(rows, _FIELDS)
    return SyndromeLog.from_counts(rows, source="ibm_phoenix-" + job, **options)
