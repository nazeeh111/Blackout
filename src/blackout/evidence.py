"""Evidence from compatible sources. One row is one block of identical settings."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from functools import cached_property

import numpy as np

from ._io import fingerprint, label, read, real, strict, whole, write
from .geometry import ID, Setting, matrix4, nuclear, spin

OUTCOMES = ("00", "01", "10", "11")
PARITY = np.array([[1.0, -1.0, -1.0, 1.0]])
JOINT = np.array([[1.0, 1.0, -1.0, -1.0], [1.0, -1.0, 1.0, -1.0]])
# A fixed grid is part of the confidence procedure. The union bound is
# paid here, not again at each look or each change of objective.
RIDGES = (0.25, 4.0, 64.0, 1024.0, 16384.0, 262144.0)
PROVENANCE = ("simulation", "archive", "external-unverified")


def _counts(counts):
    if isinstance(counts, dict):
        if set(counts) - set(OUTCOMES):
            raise ValueError("Expected two-bit strings, q1 before q0")
        counts = [counts.get(k, 0) for k in OUTCOMES]
    if not isinstance(counts, (tuple, list)) or len(counts) not in (2, 4):
        raise ValueError("Expected four bit counts or (equal, different)")
    return tuple(whole(v) for v in counts)


@dataclass(frozen=True)
class Block:
    """Counts include all valid replies. Charge missing replies separately.

    Two entries denote aggregated equal and different counts in product mode.
    In product mode the statistic is (-1)^(q1 xor q0). After a Bell
    analyser the two reported statistics are (-1)^q1 and (-1)^q0.
    """

    source: str
    job: str
    setting: Setting
    counts: tuple[int, ...]
    lost: int = 0
    sensitivity: float = 1.0
    bias_bound: float = 0.0
    calibration_shots: int = 0

    def __post_init__(self):
        label(self.source, "source")
        label(self.job, "job")
        if not isinstance(self.setting, Setting):
            raise ValueError("Expected a Setting")
        object.__setattr__(self, "counts", _counts(self.counts))
        if len(self.counts) == 2 and self.setting.mode != "product":
            raise ValueError("Bell analysis requires all four counts")
        whole(self.lost)
        whole(self.calibration_shots)
        if sum(self.counts) + self.lost != self.setting.shots:
            raise ValueError("Every scheduled shot must be counted or explicitly lost")
        object.__setattr__(self, "sensitivity", real(self.sensitivity, "sensitivity", 1e-6, 1))
        object.__setattr__(self, "bias_bound", real(self.bias_bound, "bias_bound", 0.0, 2.0))

    @classmethod
    def from_dict(cls, obj):
        strict(obj, cls.__dataclass_fields__)
        setting = strict(obj["setting"], Setting.__dataclass_fields__)
        return cls(**{**obj, "setting": Setting(**setting)})

    @property
    def signs(self):
        if len(self.counts) == 2:
            return np.array([[1.0, -1.0]])
        return PARITY if self.setting.mode == "product" else JOINT


@dataclass(frozen=True)
class Contrast:
    """A score difference is offset + dot(coef, source) up to an error budget."""

    offset: float
    coef: tuple[float, float, float, float]
    approximation: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "offset", real(self.offset, "offset"))
        object.__setattr__(self, "coef", tuple(map(float, matrix4(self.coef))))
        object.__setattr__(self, "approximation", real(self.approximation, "approximation", 0.0))

    def __sub__(self, other):
        if not isinstance(other, Contrast):
            return NotImplemented
        return Contrast(
            self.offset - other.offset,
            tuple(np.subtract(self.coef, other.coef)),
            self.approximation + other.approximation,
        )


@dataclass(frozen=True)
class Bound:
    """A decision interval, with separate sources of uncertainty."""

    supported: bool
    estimate: float | None
    lower: float
    upper: float
    sampling: float
    systematic: float
    missing: float
    approximation: float
    projection: float
    observed_se: float | None
    direction: tuple[float, ...]
    ridge: float
    target: float

    @property
    def verdict(self):
        if not self.supported:
            return "unsupported"
        if self.lower > self.target:
            return "better"
        if self.upper < self.target:
            return "worse"
        return "unresolved"

    def dump(self):
        return {**asdict(self), "verdict": self.verdict}


@dataclass(frozen=True)
class Archive:
    """Immutable measurement log for one source and a declared observation model.

    A menu is two left angles and two right angles. It supports only
    replay of those controls, with local output relabelling. Without a
    menu you explicitly assume calibrated planar spin measurements.
    """

    source: str
    provenance: str
    blocks: tuple[Block, ...] = ()
    menu: tuple[tuple[float, float], tuple[float, float]] | None = None
    alpha: float = 0.05

    def __post_init__(self):
        label(self.source, "source")
        if self.provenance not in PROVENANCE:
            raise ValueError("Specify provenance")
        object.__setattr__(self, "alpha", real(self.alpha, "alpha", 1e-12, 0.5))
        if self.menu is not None:
            if (
                not isinstance(self.menu, (list, tuple))
                or len(self.menu) != 2
                or any(not isinstance(s, (list, tuple)) or len(s) != 2 for s in self.menu)
            ):
                raise ValueError("A menu has two angles on either side")
            menu = tuple(tuple(real(t, "angle", -1e5, 1e5) for t in side) for side in self.menu)
            if any(abs(a - b) < 1e-9 for a, b in menu):
                raise ValueError("Choose distinct menu controls")
            object.__setattr__(self, "menu", menu)
        object.__setattr__(self, "blocks", tuple(self.blocks))
        jobs = set()
        attempts = 0
        for block in self.blocks:
            if not isinstance(block, Block) or block.source != self.source:
                raise ValueError("Mismatched source")
            if block.job in jobs:
                raise ValueError("A job cannot be counted twice")
            jobs.add(block.job)
            attempts += block.setting.shots + block.calibration_shots
            if self.menu is not None:
                self.rows(block.setting)
        whole(attempts, "total cost", 0, 10**12)

    def add(self, *blocks):
        return replace(self, blocks=self.blocks + tuple(blocks))

    def rows(self, setting):
        if self.menu is None:
            return setting.rows()
        if setting.mode != "product":
            raise ValueError("A logged menu cannot assume a joint analyser")
        return self.feature(setting.left, setting.right)[None, :]

    def feature(self, a, b):
        if self.menu is None:
            return spin(a, b)
        try:
            i = self.menu[0].index(a)
            j = self.menu[1].index(b)
        except ValueError as e:
            raise ValueError("The policy needs a setting outside this recorded menu") from e
        return ID[2 * i + j].copy()

    @property
    def costs(self):
        n = sum(b.setting.shots for b in self.blocks)
        c = sum(b.calibration_shots for b in self.blocks)
        return dict(
            measurements=n,
            calibration=c,
            total=n + c,
            lost=sum(b.lost for b in self.blocks),
            joint=sum(b.setting.shots for b in self.blocks if b.setting.mode == "bell"),
            blocks=len(self.blocks),
        )

    def dump(self):
        return {"format": "blackout.archive/2", **asdict(self)}

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)

    @classmethod
    def from_dict(cls, obj):
        strict(obj, {"format", *cls.__dataclass_fields__})
        if obj["format"] != "blackout.archive/2" or type(obj["blocks"]) not in (tuple, list):
            raise ValueError("Bad archive version or blocks")
        return cls(
            obj["source"],
            obj["provenance"],
            tuple(Block.from_dict(b) for b in obj["blocks"]),
            obj["menu"],
            obj["alpha"],
        )

    @classmethod
    def load(cls, path):
        return cls.from_dict(read(path))

    @cached_property
    def digest(self):
        return fingerprint(self.dump())

    @cached_property
    def _stats(self):
        g = np.zeros((4, 4))
        b = np.zeros(4)
        cov = np.zeros_like(g)
        bias = []
        loss = []
        for block in self.blocks:
            rows = self.rows(block.setting) * block.sensitivity
            n = block.setting.shots
            k = len(rows)
            data = block.signs
            sums = data @ block.counts
            # A joint measurement returns two possibly dependent parities.
            # Weight both by 1/2. Cauchy bounds the squared Hoeffding range.
            g += rows.T @ rows * (n / k)
            b += rows.T @ sums / k
            if n >= 2:
                centered = (data * np.array(block.counts)) @ data.T - np.outer(sums, sums) / n
                cov += rows.T @ centered @ rows * n / ((n - 1) * k * k)
            else:
                cov += rows.T @ rows / k
            if block.bias_bound:
                bias.extend(rows * (n * block.bias_bound / k))
            if block.lost:
                loss.extend(rows * (block.lost / k))
        eig, vec = np.linalg.eigh(g)
        active = eig > max(1.0e-12, 1.0e-12 * float(eig[-1]))
        inv = (vec[:, active] / eig[active]) @ vec[:, active].T
        return (
            g,
            b,
            inv,
            cov,
            np.asarray(bias).reshape(-1, 4),
            np.asarray(loss).reshape(-1, 4),
            np.maximum(eig, 0.0),
        )

    @property
    def information(self):
        return self._stats[0].copy()

    @property
    def rank(self):
        eig = self._stats[-1]
        return int(np.sum(eig > max(1.0e-12, 1.0e-12 * eig[-1])))

    def tensor(self):
        """A point estimate is available only when all four coordinates are supported."""
        if self.rank != 4:
            raise ValueError("Incomplete coverage. Request a spanning measurement batch first.")
        _, b, inv, *_ = self._stats
        return (inv @ b).reshape(2, 2)

    def _radius(self, u):
        g, _, _, _, _, _, eig = self._stats
        values = []
        for lam in RIDGES:
            sq = math.fsum(math.log1p(x / lam) for x in eig) + 2 * math.log(len(RIDGES) / self.alpha)
            values.append((math.sqrt(max(0.0, float(u @ (g + lam * ID) @ u)) * sq), lam))
        return min(values)

    def assess(self, change: Contrast, *, margin=0.0):
        """A simultaneous, time-uniform bound, also valid after training.

        Conditional on the experiment assumptions in docs/inference.md.
        Unlike a pair of marginal estimates this uses one witness, for
        exactly the difference. Only a supported difference can pass.
        """
        target = real(margin, "margin")
        if not isinstance(change, Contrast):
            raise TypeError("Expected a Contrast")
        g, b, inv, cov, bias, loss, _ = self._stats
        c = np.array(change.coef)
        u = inv @ c
        rem = c - g @ u
        projection = float(np.sum(np.abs(rem))) if self.menu else nuclear(rem)
        supported = projection <= 1e-9 * np.linalg.norm(c)
        sampling, lam = self._radius(u)
        systematic = float(np.abs(bias @ u).sum())
        missing = float(np.abs(loss @ u).sum())
        point = float(change.offset + u @ b)
        width = math.fsum((sampling, systematic, missing, projection, change.approximation))
        se = math.sqrt(max(0.0, float(u @ cov @ u)))
        return Bound(
            bool(supported),
            point if supported else None,
            point - width,
            point + width,
            sampling,
            systematic,
            missing,
            change.approximation,
            projection,
            se if supported else None,
            tuple(map(float, u)),
            lam,
            target,
        )

    def ellipsoid(self):
        """A conservative uniform bound on the Frobenius norm error."""
        if self.rank < 4:
            return math.inf
        g, b, inv, cov, bias, loss, eig = self._stats
        lam_radius = min(
            math.sqrt(
                (sum(math.log1p(float(x) / r) for x in eig) + 2 * math.log(len(RIDGES) / self.alpha))
                * (eig[0] + r)
            )
            / eig[0]
            for r in RIDGES
        )
        l1 = sum(float(np.linalg.norm(inv @ x)) for x in (*bias, *loss))
        return float(lam_radius + l1 + 2 * np.linalg.norm(ID - inv @ g, ord=2))

    def classical_sufficient(self):
        """A simultaneous sufficient condition for this whole measurement family."""
        if self.rank < 4:
            return False
        if self.menu is not None:
            # The eight sign facets of the two-setting full-correlation polytope.
            import itertools

            return all(
                self.assess(Contrast(0.0, s)).upper <= 2.0
                for s in itertools.product((-1, 1), repeat=4)
                if math.prod(s) < 0
            )
        # An explicit mixture of rank-one contractions implements any such
        # matrix with nuclear norm <= 1, for all planar angle pairs.
        return nuclear(self.tensor().ravel()) + math.sqrt(2) * self.ellipsoid() <= 1.0
