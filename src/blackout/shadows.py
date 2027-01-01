"""Local Pauli archives with explicit support and direct contrast checks.

Columns correspond to physical wires in increasing order. Input settings 0,1,2
mean X,Y,Z. An erased bit (-1) consumes a shot and is never postselected away.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from ._io import fingerprint, label, real, whole
from .circuits import locals_of, measurement, parse, word_name
from .propagation import Change


class Unsupported(ValueError):
    def __init__(self, words):
        self.words = tuple(dict.fromkeys(words))
        super().__init__(
            "No matching shots for " + ", ".join(self.words[:6]) + (" …" if len(self.words) > 6 else "")
        )


def _data(array, low, high):
    arr = np.asarray(array)
    if (
        arr.ndim != 2
        or arr.dtype.kind not in "iu"
        or not arr.shape[1]
        or (arr.size and (arr.min() < low or arr.max() > high))
    ):
        raise ValueError(f"Expected an integer matrix with positive width with values in {low}..{high}")
    copied = np.frombuffer(np.asarray(arr, dtype=np.int8, order="C").tobytes(), dtype=np.int8).reshape(
        arr.shape
    )
    return copied


def _targets(word, wires):
    return tuple((j, "XYZ".index(a)) for j, a in locals_of(parse(word, wires)))


@dataclass(frozen=True)
class Coverage:
    matches: int
    lost: int
    signed: int

    @property
    def mean(self):
        if not self.matches:
            raise Unsupported(["empty support"])
        return self.signed / self.matches


class Shadows:
    """Product Pauli settings and bits, with a fixed, exogenous schedule.

    Estimation conditions on the actual settings. Uniform sampling is not
    required. Setting-dependent response bias needs an explicit allowance.
    """

    def __setattr__(self, name, value):
        if not name.startswith("_") and name in self.__dict__:
            raise AttributeError("The archived data and their error contract are immutable")
        super().__setattr__(name, value)

    def __init__(
        self,
        bits,
        bases,
        *,
        source,
        run,
        provenance="external-unverified",
        calibration_shots=0,
        bias_bound=0.0,
        schedule="fixed",
        ordered=True,
    ):
        if schedule not in ("fixed", "adaptive") or type(ordered) is not bool:
            raise ValueError("Specify fixed or adaptive settings, and whether shot order is authentic")
        self.ordered = ordered
        self.schedule = schedule
        self.bits = _data(bits, -1, 1)
        self.bases = _data(bases, 0, 2)
        if self.bits.shape != self.bases.shape:
            raise ValueError("Bits and settings must have the same shape")
        self.n, self.wires = self.bits.shape
        self.source = label(source, "source")
        self.run = label(run, "run")
        if provenance not in ("simulation", "external-unverified", "archive"):
            raise ValueError("Source type")
        self.provenance = provenance
        self.calibration_shots = whole(calibration_shots, "calibration")
        self.bias_bound = real(bias_bound, "conditional parity bias", 0.0, 2.0)
        self._cache = {}
        self._origins = ((self.run, 0, self.n),) if self.n else ()
        self._query_count = 0

    @classmethod
    def from_pennylane(cls, shadow, **metadata):
        if hasattr(shadow, "bits") and hasattr(shadow, "recipes"):
            shadow = (shadow.bits, shadow.recipes)
        bits, bases = shadow
        return cls(bits, bases, **metadata)

    @classmethod
    def from_qiskit(cls, histograms, bases, **metadata):
        """Expand one histogram per fixed recipe. Order within a histogram is synthetic."""
        if len(histograms) != len(bases) or not len(bases):
            raise ValueError("Supply one count dictionary per setting")
        width = len(bases[0])
        chunks = []
        frames = []
        total = 0
        for data, row in zip(histograms, bases, strict=True):
            if not data or len(row) != width:
                raise ValueError("Invalid counts or basis")
            for key, count in data.items():
                if not isinstance(key, str) or len(key) != width or set(key) - set("01"):
                    raise ValueError("Expected a single Qiskit register in descending wire order")
                count = whole(count, "multiplicity")
                total += width * count
                if total > 200_000_000:
                    raise ValueError("Split archives above 200 million bit entries")
                if count:
                    chunks.append(np.tile([int(v) for v in reversed(key)], (count, 1)).astype(np.int8))
                    frames.append(np.tile(row, (count, 1)))
        if not chunks:
            raise ValueError("No shots supplied")
        return cls(np.concatenate(chunks), np.concatenate(frames), ordered=False, **metadata)

    @cached_property
    def digest(self):
        from hashlib import sha256

        h = sha256(fingerprint(self.metadata()).encode())
        h.update(self.bases.tobytes())
        h.update(self.bits.tobytes())
        return h.hexdigest()

    @cached_property
    def rows_with_loss(self):
        return int(np.any(self.bits < 0, axis=1).sum())

    @property
    def cost(self):
        return self.n + self.calibration_shots

    def metadata(self):
        return dict(
            source=self.source,
            run=self.run,
            provenance=self.provenance,
            calibration_shots=self.calibration_shots,
            bias_bound=self.bias_bound,
            schedule=self.schedule,
            ordered=self.ordered,
            origins=[list(x) for x in self._origins],
            width=self.wires,
            rows=self.n,
        )

    def _chronological(self):
        """The recorded intervals must not contradict a claimed time order."""
        last = {}
        for key, start, stop in self._origins:
            if start < last.get(key, 0):
                return False
            last[key] = stop
        return True

    def _origins_for(self, start, stop):
        """Preserve acquisition identities and offsets when projecting a row range."""
        intervals = []
        cursor = 0
        for key, x, y in self._origins:
            lo = max(0, start - cursor)
            hi = min(y - x, stop - cursor)
            if hi > lo:
                intervals.append((key, x + lo, x + hi))
            cursor += y - x
        return tuple(intervals)

    def split(self, at):
        """A chronological split, charging the original calibration only once."""
        if not self.ordered:
            raise ValueError(
                "No chronological split of aggregated histograms. Use separate acquisition runs."
            )
        whole(at, "split", 1, self.n - 1)

        def part(a, b, c):
            out = Shadows(
                self.bits[a:b],
                self.bases[a:b],
                source=self.source,
                run=self.run,
                provenance=self.provenance,
                calibration_shots=c,
                bias_bound=self.bias_bound,
                schedule=self.schedule,
            )
            out._origins = self._origins_for(a, b)
            return out

        return part(0, at, self.calibration_shots), part(at, self.n, 0)

    def overlaps(self, other):
        return any(
            p == q and max(a, c) < min(b, d) for p, a, b in self._origins for q, c, d in other._origins
        )

    def append(self, other):
        if (
            other.source != self.source
            or other.wires != self.wires
            or self.provenance != other.provenance
        ):
            raise ValueError("Use the same source, width and provenance")
        if self.overlaps(other):
            raise ValueError("Overlapping run IDs or shot intervals")
        out = Shadows(
            np.concatenate([self.bits, other.bits]),
            np.concatenate([self.bases, other.bases]),
            source=self.source,
            run=self.run,
            provenance=self.provenance,
            calibration_shots=self.calibration_shots + other.calibration_shots,
            bias_bound=max(self.bias_bound, other.bias_bound),
            ordered=self.ordered and other.ordered,
            schedule="fixed" if self.schedule == other.schedule == "fixed" else "adaptive",
        )
        out._origins = self._origins + other._origins
        if not out._chronological():
            raise ValueError("Known shot intervals cannot be appended in reverse order")
        return out

    def save(self, path):
        import json

        with Path(path).open("xb") as stream:
            np.savez_compressed(
                stream,
                bits=self.bits,
                bases=self.bases,
                description=json.dumps(self.metadata(), allow_nan=False),
                digest=self.digest,
            )

    @classmethod
    def load(cls, path):
        import json

        with np.load(path, allow_pickle=False) as log:
            if set(log.files) != {"bits", "bases", "description", "digest"}:
                raise ValueError("Unexpected archive")
            data = json.loads(str(log["description"]))
            orig = data.pop("origins")
            n, k = data.pop("rows"), data.pop("width")
            archive = cls(log["bits"], log["bases"], **data)
            intervals = []
            for key, start, stop in orig:
                whole(start)
                whole(stop, "end", start + 1)
                label(key)
                if any(o == key and max(a, start) < min(b, stop) for o, a, b in intervals):
                    raise ValueError("Duplicate shot range")
                intervals.append((key, start, stop))
            archive._origins = tuple(intervals)
            if (
                not archive._chronological()
                or archive.bits.shape != (n, k)
                or sum(b - a for _, a, b in intervals) != n
                or archive.digest != str(log["digest"])
            ):
                raise ValueError("Damaged shadow archive")
            return archive

    def _sample(self, word):
        """Return only matched indices. Never create a shots x all-words cube."""
        terms = _targets(word, self.wires)
        if not terms:
            return np.arange(self.n), np.ones(self.n, dtype=np.int8)
        i, p = terms[0]
        idx = np.flatnonzero(self.bases[:, i] == p)
        for i, p in terms[1:]:
            idx = idx[self.bases[idx, i] == p]
        sign = np.ones(len(idx), dtype=np.int8)
        for i, _ in terms:
            x = self.bits[idx, i]
            sign *= np.where(x < 0, 0, 1 - 2 * x).astype(np.int8)
        return idx, sign

    def coverage(self, word):
        q = word_name(parse(word, self.wires))
        if q == "I":
            return Coverage(self.n, 0, self.n)
        if q not in self._cache:
            idx, sign = self._sample(q)
            self._cache[q] = Coverage(len(idx), int(np.count_nonzero(sign == 0)), int(sign.sum()))
            self._query_count += 1
        return self._cache[q]

    def moments(self, words):
        if isinstance(words, str):
            words = [words]
        words = tuple(words)
        data = [self.coverage(w) for w in words]
        missing = [w for w, c in zip(words, data, strict=True) if not c.matches]
        if missing:
            raise Unsupported(missing)
        return np.array([c.mean for c in data])

    def uniform_shadows(self, words):
        """Inverse-channel estimator. Use only for uniform, independent Pauli draws."""
        if not self.n:
            raise Unsupported(["empty log"])
        if self.schedule != "fixed":
            raise ValueError("Uniform inverse-channel estimation needs an independent random schedule")
        if isinstance(words, str):
            words = [words]
        return np.array(
            [self.coverage(w).signed * 3.0 ** len(_targets(w, self.wires)) / self.n for w in words]
        )


@dataclass(frozen=True)
class Verdict:
    estimate: float | None
    lower: float | None
    upper: float | None
    sampling: float
    systematic: float
    approximation: float
    observed_se: float | None
    missing: tuple[str, ...]
    validity: str
    margin: float

    @property
    def status(self):
        if self.missing:
            return "unsupported"
        if self.lower > self.margin:
            return "better"
        if self.upper < self.margin:
            return "worse"
        return "unresolved"

    def dump(self):
        return {**asdict(self), "status": self.status}


def compare(change, logs, *, alpha=0.05, margin=0.0, method="reuse", family=1):
    """Certify a loss decrease without requesting cancelled measurements.

    'reuse' works uniformly over arbitrary coefficients and all Pauli
    words in the specified registers at fixed log lengths. 'frozen'
    compares a declared family on independent audit logs. The caller
    must freeze the changes before looking at any audit results.
    """
    if not isinstance(change, Change):
        raise TypeError("Expected a Change")
    if isinstance(logs, Shadows):
        logs = (logs,)
    if len(logs) != len(change.coefficients):
        raise ValueError("One source archive per row")
    alpha = real(alpha, "alpha", 1e-12, 0.5)
    target = real(margin, "margin")
    whole(family, "family", 1, 10**9)
    if any(q.schedule != "fixed" for q in logs):
        raise ValueError("Use Lab for adaptive acquisition. The fixed-log bound does not apply.")
    if method not in ("frozen", "reuse"):
        raise ValueError("Use frozen or reuse")
    if method == "frozen" and any(
        logs[i].overlaps(logs[j]) for i in range(len(logs)) for j in range(i)
    ):
        raise ValueError("Frozen comparison requires disjoint experiments")
    point = change.offset
    bias = 0.0
    variance_proxy = 0.0
    observed = 0.0
    component = 0.0
    missing = []
    for log, c in zip(logs, change.coefficients, strict=True):
        scores = np.zeros(log.n)
        envelope = np.zeros(log.n)
        # Prespend at each weight uniformly, then on every possible word
        # of that weight. This does not depend on the trained architecture.
        for w, d in zip(change.words, c, strict=True):
            if d == 0:
                continue
            size = len(_targets(w, log.wires))
            if not size:
                point += d
                continue
            idx, values = log._sample(w)
            n = len(idx)
            if not n:
                missing.append(f"{log.source}/{w}")
                continue
            scores[idx] += values * (d / n)
            envelope[idx] += abs(d) / n
            bias += abs(d) * (np.count_nonzero(values == 0) / n + log.bias_bound)
            if method == "reuse":
                log_union = (
                    math.log(2 * len(logs) * log.wires / alpha)
                    + math.log(math.comb(log.wires, size))
                    + size * math.log(3)
                )
                component += abs(d) * math.sqrt(2 * log_union / n)
        point += float(scores.sum())
        observed += float(np.sum((scores - scores.mean()) ** 2))
        variance_proxy += float(envelope @ envelope)
    if missing:
        return Verdict(
            None,
            None,
            None,
            0.0,
            float(bias),
            change.approximation,
            None,
            tuple(missing),
            method,
            target,
        )
    radius = (
        math.sqrt(2 * variance_proxy * math.log(2 * family / alpha))
        if method == "frozen"
        else component
    )
    width = radius + bias + change.approximation
    return Verdict(
        float(point),
        float(point - width),
        float(point + width),
        float(radius),
        float(bias),
        float(change.approximation),
        math.sqrt(observed),
        (),
        method,
        target,
    )


def _menu(words, wires):
    """Deterministic qubit-wise commuting covers, with complementary fill."""
    patterns = []
    for w in words:
        obs = np.full(wires, -1, dtype=np.int8)
        for i, p in _targets(w, wires):
            obs[i] = p
        patterns.append(obs)
    groups = []
    for p in sorted(patterns, key=lambda a: -int(np.sum(a >= 0))):
        match = False
        for q in groups:
            fixed = (p >= 0) & (q >= 0)
            if np.all(p[fixed] == q[fixed]):
                q[p >= 0] = p[p >= 0]
                match = True
                break
        if not match:
            groups.append(p.copy())
    return sorted(
        {tuple(int(x) for x in np.where(q < 0, fill, q)) for q in groups for fill in (0, 1, 2)}
    )


def request(log, change, shots, *, index=0):
    """Greedy variance reduction for a declared contrast on one source.

    This is a matched-count design proxy, not a general minimum-cost theorem.
    All per-word counts include prior observations. Zero terms never request a
    setting. A missing word takes priority until a matching shot exists.
    """
    n = whole(shots, "shots", 1, 10**6)
    i = whole(index, "source index", 0, len(change.coefficients) - 1)
    weights = {
        w: float(c) for w, c in zip(change.words, change.coefficients[i], strict=True) if c and w != "I"
    }
    if not weights:
        return []
    words = list(weights)
    raw = _menu(words, log.wires)
    coverage = np.array(
        [[all(b[j] == k for j, k in _targets(w, log.wires)) for w in words] for b in raw], dtype=float
    )
    counts = np.array([log.coverage(w).matches for w in words], dtype=float)
    d = np.square(list(weights.values()))
    allocation = np.zeros(len(raw), dtype=int)
    for _ in range(n):
        if np.min(counts) == 0:
            demand = (counts == 0) * (1 + d)
        else:
            demand = d / (counts * (counts + 1))
        j = int(np.argmax(coverage @ demand))
        counts += coverage[j]
        allocation[j] += 1
    return [dict(basis=list(b), shots=int(v)) for b, v in zip(raw, allocation, strict=True) if v]


def batch_circuits(batch):
    return [measurement(row["basis"]) for row in batch]
