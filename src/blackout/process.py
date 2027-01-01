"""Learn a physically executable one-qubit map from matched Pauli probes.

For equal weight on the three preparation axes and three readout axes,
the squared-error difference is linear in nine signed means. A real
4 by 4 matrix of quaternion second moments represents a mixture of
rotations. Eigenvalue projection imposes a hard circuit-branch budget.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ._io import fingerprint, label, read, real, strict, whole, write, write_text
from .circuits import Circuit

AXES = "XYZ"
LABELS = tuple(a + str(b) for a in AXES for b in (0, 1))
FAMILIES = ("unital", "axial", "pauli", "isotropic")


def _moments(a):
    """Inverse rotation map, extended linearly on trace-one matrices."""
    q = np.empty((4, 4))
    q[0, 0] = 1 + np.trace(a)
    q[1:, 1:] = a + a.T + (1 - np.trace(a)) * np.eye(3)
    q[1:, 0] = q[0, 1:] = (a[2, 1] - a[1, 2], a[0, 2] - a[2, 0], a[1, 0] - a[0, 1])
    return q / 4


def _rotation(q):
    t, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - t * z), 2 * (x * z + t * y)],
            [2 * (x * y + t * z), 1 - 2 * (x * x + z * z), 2 * (y * z - t * x)],
            [2 * (x * z - t * y), 2 * (y * z + t * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _project(a, family, rank):
    """Closest transfer matrix under squared error, with explicit branches."""
    if family == "isotropic":
        a = np.eye(3) * (np.trace(a) / 3)
    elif family == "pauli":
        a = np.diag(np.diag(a))
    elif family == "axial":
        c = (a[0, 0] + a[1, 1]) / 2
        s = (a[1, 0] - a[0, 1]) / 2
        a = np.array([[c, -s, 0], [s, c, 0], [0, 0, a[2, 2]]])
    values, vectors = np.linalg.eigh(_moments(a))
    values = values[::-1][:rank]
    shift = np.max((np.cumsum(values) - 1) / np.arange(1, rank + 1))
    weights = np.maximum(values - shift, 0)
    weights /= weights.sum()
    parts = tuple(
        (float(p), v.copy()) for p, v in zip(weights, vectors.T[::-1][:rank], strict=True) if p > 0
    )
    result = sum(p * _rotation(v) for p, v in parts)
    return result, parts


def _euler(q):
    # w I - i (x X + y Y + z Z), in RZ, RY, RZ execution order.
    w, x, y, z = q
    left = math.atan2(-z, w)
    right = math.atan2(-x, y)
    angle = 2 * math.atan2(math.hypot(x, y), math.hypot(w, z))
    return -left - right, angle, right - left


def _gain(m, lo, hi, ref=None):
    if ref is None:
        ref = np.eye(3)
    delta = m - ref
    constant = float(np.sum(ref * ref - m * m))
    values = delta * lo, delta * hi
    return tuple((constant + 2 * float(f(*values).sum())) / 9 for f in (np.minimum, np.maximum))


def _support(y, n, f, d, alpha):
    """Lower support for d @ q on the log-evidence sublevel set.

    Bisection only chooses the tangent. The independently evaluated
    tangent, including its residual slope, is the actual certificate.
    """
    level = math.log(1 / alpha)
    if not np.any(d):
        return (0.0, [0.5] * 9)
    scale = float(np.max(np.abs(d) / n))
    shift = -math.log(2)

    def stats(q):
        r = n * (y * np.log(f / q) + (1 - y) * np.log((1 - f) / (1 - q)))
        h = shift + np.logaddexp(0, r)
        grad = n * (q - y) / (q * (1 - q)) * np.exp(-np.logaddexp(0, -r))
        return h, grad

    def evaluate(t):
        tau = t * scale
        left, r = np.full_like(y, 1e-11), np.full_like(y, 1 - 1e-11)
        for _ in range(44):
            q = (left + r) * 0.5
            _, g = stats(q)
            sign = d + tau * g > 0
            r = np.where(sign, q, r)
            left = np.where(sign, left, q)
        h, g = stats(q)
        residual = d + tau * g
        score = d @ q + tau * (h.sum() - level) + (np.minimum(residual, 0) - residual * q).sum()
        return score, h.sum() - level, (tau, q.tolist())

    a, b = 0.0, 1.0
    for _ in range(24):
        if evaluate(b)[1] <= 0:
            break
        b *= 2
    best = np.minimum(d, 0).sum(), (0.0, np.clip(y, 1e-11, 1 - 1e-11).tolist())
    for _ in range(36):
        t = (a + b) * 0.5
        score, violation, params = evaluate(t)
        if score > best[0]:
            best = score, params
        if violation > 0:
            a = t
        else:
            b = t
    return (float(best[1][0]), tuple(best[1][1]))


def _plane(witness, coefficients, forecasts, outcomes, alpha):
    """Re-evaluate the proposed bound without cancellation in large jobs."""
    from decimal import Decimal as D
    from decimal import localcontext

    with localcontext() as ctx:
        ctx.prec = 54
        rate, point = witness
        tau = D(rate)
        total = tau * (D(alpha) / 2).ln()
        for d, z, (a, b, lost), (good, bad, _) in zip(
            coefficients, point, forecasts, outcomes, strict=True
        ):
            at = D(z)
            c = D(float(d))
            p = D(2 * a + lost + 1) / D(2 * (a + b + lost + 1))
            relative = bad * (p / at).ln() + good * ((1 - p) / (1 - at)).ln()
            x = max(D(-180), min(relative, D(180))).exp()
            value = ((1 + x) / 2).ln() + max(D(0), relative - 180)
            slope = (D(good) / (1 - at) - D(bad) / at) * x / (1 + x)
            total += c * at + tau * value
            residual = c + tau * slope
            total += min(-residual * at, residual * (1 - at))
        return float(total)


def _predict(log, labels, m, ref, low, high):
    rows = dict(log.rows)
    if not log.predictive or len(rows) != 6 or set(labels) != {"X1", "Y1", "Z1"}:
        return low, high, ()
    train = [rows[a + "0"][j] for j in range(3) for a in AXES]
    test = [rows[a + "1"][j] for j in range(3) for a in AXES]
    if any(lost for _, _, lost in test):
        return low, high, ()
    y = np.array([b / (a + b) for a, b, _ in test])
    n = np.array([a + b for a, b, _ in test], dtype=float)
    f = np.array([(a + lost / 2 + 0.5) / (a + b + lost + 1) for a, b, lost in train])
    d = 4 * (m - ref).ravel() / 9
    base = float(np.sum(ref * ref - m * m) / 9 - 0.5 * d.sum())
    slack = float(log.bias * 0.5 * np.abs(d).sum())
    bounds = []
    witnesses = []
    for side in (1, -1):
        proposal = _support(y, n, f, side * d, log.alpha / 2)
        lower = _plane(proposal, side * d, train, test, log.alpha)
        bounds.append(side * base + lower - slack)
        witnesses.append(proposal)
    return max(low, bounds[0]), min(high, -bounds[1]), tuple(witnesses)


def _solve(center, lo, hi, family, rank, steps):
    """Primal models and feasible dual responses survive a failed search."""
    eye = np.eye(3)
    best = -math.inf
    upper = math.inf
    pos = center.copy()
    for i in range(steps):
        m, parts = _project(pos, family, rank)
        val = _gain(m, lo, hi)[0]
        bound = _gain(m, pos, pos)[0]
        if val > best:
            best, winner = val, parts
        if bound < upper:
            upper, witness = bound, pos.copy()
        if upper - best < 1e-11:
            break
        # Gradient of the maximized payoff when projection is unique,
        # otherwise one valid subgradient. Diminish at a rank bottleneck.
        rate = 1 if rank == 4 else 1 / math.sqrt(i + 1)
        pos = np.clip(pos - rate * (m - eye), lo, hi)
    return winner, witness, float(upper), i + 1


def _lower_sign(count, n, price):
    """Invert binary KL at high n without subtracting two nearby logarithms."""
    if not count:
        return 0.0
    if count == n:
        return max(0.0, math.exp(-price) - 8e-15)
    p = count / n
    a, b = 0.0, p
    for _ in range(64):
        z = (a + b) * 0.5
        delta = p - z
        # log1p preserves O(delta) accuracy when price is tiny. Switch
        # form far from p to avoid rounding delta / p up to one.
        left = math.log(p / z) if z < p * 0.5 else -math.log1p(-delta / p)
        kl = p * left - (1 - p) * math.log1p(delta / (1 - p))
        if kl > price:
            a = z
        else:
            b = z
    return max(0.0, a - 8e-15)


def _point(n, good, bad, bias, alpha):
    # Pay for every coordinate of all six possible inputs, even when
    # training on a subset. Lost signs are adverse to both endpoints.
    cost = math.log(36 / alpha) / n
    low = 2 * _lower_sign(good, n, cost) - 1 - bias
    high = 1 - 2 * _lower_sign(bad, n, cost) + bias
    return max(-1.0, low - 1e-12), min(1.0, high + 1e-12)


@dataclass(frozen=True)
class ProcessLog:
    """X0 is the positive X eigenstate, X1 the negative one, and so on.

    A measured row contains the X,Y,Z output histograms for one input.
    A histogram consists of plus, minus and lost counts in that order.
    """

    source: str
    rows: tuple
    alpha: float = 0.05
    bias: float = 0.0
    calibration_shots: int = 0
    predictive: bool = False

    def __post_init__(self):
        label(self.source)
        real(self.alpha, "alpha", 1e-12, 0.5)
        real(self.bias, "sign bias", 0.0, 2.0)
        whole(self.calibration_shots)
        if type(self.predictive) is not bool:
            raise ValueError("Set predictive only for a fixed, independent validation block")
        if type(self.rows) is not tuple or not 1 <= len(self.rows) <= 6:
            raise ValueError("Use a fixed set of Pauli preparations")
        names = set()
        for name, row in self.rows:
            if name not in LABELS or name in names or type(row) is not tuple or len(row) != 3:
                raise ValueError("Each preparation needs a single X, Y, Z readout table")
            names.add(name)
            for cell in row:
                if type(cell) is not tuple or len(cell) != 3:
                    raise ValueError("Expected plus, minus and lost counts")
                whole(sum(whole(v) for v in cell), "attempts", 1)

    @classmethod
    def from_counts(cls, counts, *, source, **options):
        if type(counts) is not dict or not set(counts) <= set(LABELS):
            raise ValueError("Use a dictionary indexed by Pauli preparations")
        records = []
        for name, row in sorted(counts.items()):
            strict(row, AXES)

            def cell(x):
                if type(x) is not dict or set(x) - {"0", "1", "lost"}:
                    raise ValueError("Use one-bit histogram keys 0, 1 and optional lost")
                return tuple(x.get(k, 0) for k in ("0", "1", "lost"))

            records.append((name, tuple(cell(row[a]) for a in AXES)))
        return cls(source, tuple(records), **options)

    @classmethod
    def from_logs(cls, logs, *, source, alpha=0.05, predictive=False):
        """Adapt one fixed, nonoverlapping one-qubit log per input label."""
        from .parity import ParityLog
        from .shadows import Shadows

        rows = {}
        jobs = set()
        bias = calibration = 0
        for name, data in logs.items():
            if not isinstance(data, (Shadows, ParityLog)) or data.wires != 1:
                raise ValueError("Use one one-qubit archive per input")
            if isinstance(data, Shadows) and data.schedule != "fixed":
                raise ValueError("Only fixed measurement schedules are supported")
            identifiers = {v[0] for v in data._origins}
            if not jobs.isdisjoint(identifiers):
                raise ValueError("Use distinct job identifiers for different probes")
            jobs.update(identifiers)
            bias = max(bias, data.bias_bound)
            calibration += data.calibration_shots
            rows[name] = {}
            for a in AXES:
                raw = data.coverage(a + "0")
                n = raw.matches - raw.lost
                rows[name][a] = {
                    "0": (n + raw.signed) // 2,
                    "1": (n - raw.signed) // 2,
                    "lost": raw.lost,
                }
        return cls.from_counts(
            rows,
            source=source,
            alpha=alpha,
            bias=bias,
            calibration_shots=calibration,
            predictive=predictive,
        )

    def with_counts(self, counts, *, source, calibration_shots=0):
        """Add complete, distinct preparations under the original design."""
        if source != self.source:
            raise ValueError("Process source changed")
        other = ProcessLog.from_counts(counts, source=source)
        return replace(
            self,
            rows=tuple(sorted(self.rows + other.rows)),
            calibration_shots=self.calibration_shots + whole(calibration_shots),
        )

    def _labels(self, labels):
        selected = tuple(name for name, _ in self.rows) if labels is None else tuple(labels)
        if len(set(selected)) != len(selected) or not set(selected) <= set(dict(self.rows)):
            raise ValueError("Use distinct recorded probe names")
        if {name[0] for name in selected} != set(AXES):
            raise ValueError("One preparation for each of X, Y and Z is required")
        return selected

    def attempts(self, labels=None):
        rows = dict(self.rows)
        return sum(sum(cell) for k in self._labels(labels) for cell in rows[k])

    def _response(self, labels):
        rows = dict(self.rows)
        tensor = []
        for axis in AXES:
            current = []
            for name in labels:
                if name[0] != axis:
                    continue
                sign = 1 if name[1] == "0" else -1
                out = []
                for good, bad, lost in rows[name]:
                    n = good + bad + lost
                    a, b = _point(n, good, bad, self.bias, self.alpha / (2 if self.predictive else 1))
                    mean = sign * (good - bad) / n
                    out.append((mean, min(sign * a, sign * b), max(sign * a, sign * b)))
                current.append(out)
            tensor.append(np.mean(current, axis=0))
        return np.array(tensor).T

    def response(self, labels=None):
        """Empirical signed Bloch response, with an erased sign centered at zero."""
        return self._response(self._labels(labels))[0].copy()

    def fit(self, *, labels=None, rank=4, family="unital", robust=True, steps=256):
        """Choose a mixture of at most rank one-qubit circuits."""
        names = self._labels(labels)
        rank = whole(rank, "maximum branches", 1, 4)
        if family not in FAMILIES or (family != "unital" and rank != 4):
            raise ValueError("Use unital for a branch constraint, or axial, pauli or isotropic alone")
        if type(robust) is not bool:
            raise ValueError("Specify a boolean robust flag")
        pos, lo, hi = self._response(names)
        if not robust:
            lo = hi = pos
        parts, z, value, used = _solve(pos, lo, hi, family, rank, whole(steps, "steps", 1, 10000))
        weights = tuple(p for p, _ in parts)
        angles = tuple(_euler(v) for _, v in parts)
        return ChannelFit(
            self,
            names,
            rank,
            family,
            robust,
            weights,
            angles,
            tuple(map(tuple, z.tolist())),
            value + 1e-10,
            used,
        )

    def dump(self):
        return dict(
            source=self.source,
            alpha=self.alpha,
            bias=self.bias,
            calibration_shots=self.calibration_shots,
            predictive=self.predictive,
            counts={name: [list(cell) for cell in row] for name, row in self.rows},
        )

    def verify(self, report):
        from .audit import check

        doc = report if isinstance(report, dict) else report.dump()
        if fingerprint(doc["log"]) != fingerprint(self.dump()):
            raise ValueError("Different process archive")
        return {**check(doc), "archive_matched": True}


@dataclass(frozen=True)
class ChannelFit:
    """Sample one branch for each fresh input. No measurements inside a branch."""

    log: ProcessLog
    labels: tuple
    rank: int
    family: str
    robust: bool
    weights: tuple
    angles: tuple
    dual: tuple
    optimum_upper: float
    iterations: int

    def circuit(self, index):
        a, b, c = self.angles[whole(index, "branch", 0, len(self.weights) - 1)]
        return Circuit(1).rz(0, a).ry(0, b).rz(0, c)

    def sample(self, rng):
        return self.circuit(int(rng.choice(len(self.weights), p=self.weights)))

    @property
    def matrix(self):
        def z(t):
            x, y = math.cos(t), math.sin(t)
            return np.array([[x, -y, 0], [y, x, 0], [0, 0, 1]])

        def y(t):
            x, s = math.cos(t), math.sin(t)
            return np.array([[x, 0, s], [0, 1, 0], [-s, 0, x]])

        return sum(
            w * (z(c) @ y(b) @ z(a)) for w, (a, b, c) in zip(self.weights, self.angles, strict=True)
        )

    def predict(self, bloch):
        x = np.asarray(bloch, dtype=float)
        if (
            x.shape[-1:] != (3,)
            or not np.isfinite(x).all()
            or np.any(np.linalg.norm(x, axis=-1) > 1 + 1e-12)
        ):
            raise ValueError("Use physical Bloch vectors in the last dimension")
        return x @ self.matrix.T

    def evaluate(self, labels=None, *, reference=None, log=None):
        """Bound squared-error gain over identity or a rival transfer matrix.

        With a later validation job pass the extended, same-source log.
        A numerical comparator need not be physically executable.
        """
        if log is not None and log is not self.log:
            if (
                not isinstance(log, ProcessLog)
                or log.source != self.log.source
                or log.alpha != self.log.alpha
                or log.bias != self.log.bias
                or log.predictive != self.log.predictive
                or log.calibration_shots < self.log.calibration_shots
                or not set(self.log.rows) <= set(log.rows)
            ):
                raise ValueError("Use an extension of the original process archive")
            return replace(self, log=log).evaluate(labels, reference=reference)
        selected = self.labels if labels is None else self.log._labels(labels)
        pos, lo, hi = self.log._response(selected)
        matrix = self.matrix
        if isinstance(reference, ChannelFit):
            reference = reference.matrix
        ref = np.eye(3) if reference is None else np.asarray(reference, dtype=float)
        if ref.shape != (3, 3) or not np.isfinite(ref).all() or np.max(np.abs(ref)) > 1 + 1e-10:
            raise ValueError("Use a real three by three reference with bounded coordinates")
        low, high = _gain(matrix, lo, hi, ref)
        left, right, planes = _predict(self.log, selected, matrix, ref, low, high)
        return ChannelDecision(
            self,
            selected,
            float(np.mean((pos - matrix) ** 2)),
            _gain(matrix, pos, pos, ref)[0],
            left - 1e-10,
            right + 1e-10,
            tuple(map(tuple, ref.tolist())),
            planes,
        )

    @property
    def gap(self):
        pos, lo, hi = self.log._response(self.labels)
        score = _gain(self.matrix, lo, hi)[0] if self.robust else _gain(self.matrix, pos, pos)[0]
        return max(0.0, self.optimum_upper - score)

    def manifest(self):
        return dict(
            weights=list(self.weights),
            angles=[list(t) for t in self.angles],
            circuits=[self.circuit(i).serialize() for i in range(len(self.weights))],
        )


@dataclass(frozen=True)
class ChannelDecision:
    fit: ChannelFit
    validation: tuple
    mse: float
    empirical: float
    lower: float
    upper: float
    reference: tuple
    planes: tuple

    @property
    def status(self):
        if self.lower > self.upper:
            return "conflict"
        return "better" if self.lower > 0 else "worse" if self.upper < 0 else "unresolved"

    def dump(self):
        f = self.fit
        return dict(
            format="blackout.process/1",
            log=f.log.dump(),
            train=list(f.labels),
            validation=list(self.validation),
            rank=f.rank,
            family=f.family,
            robust=f.robust,
            dual=[list(row) for row in f.dual],
            optimum_upper=f.optimum_upper,
            model=f.manifest(),
            reference=list(map(list, self.reference)),
            planes=[[t, list(q)] for t, q in self.planes],
            mse=self.mse,
            empirical=self.empirical,
            lower=self.lower,
            upper=self.upper,
            status=self.status,
        )

    def save(self, path, *, replace=False):
        return write(path, self.dump(), replace=replace)

    @classmethod
    def load(cls, path, *, log=None):
        """Recover the checked model and witness, optionally bound to your own data."""
        from .audit import check

        doc = read(path)
        result = check(doc) if log is None else log.verify(doc)
        if result["checked"] != "process":
            raise ValueError("Expected a channel decision")
        raw = doc["log"]
        if log is None:
            log = ProcessLog(
                raw["source"],
                tuple((name, tuple(map(tuple, row))) for name, row in sorted(raw["counts"].items())),
                raw["alpha"],
                raw["bias"],
                raw["calibration_shots"],
                raw["predictive"],
            )
        fit = ChannelFit(
            log,
            tuple(doc["train"]),
            doc["rank"],
            doc["family"],
            doc["robust"],
            tuple(doc["model"]["weights"]),
            tuple(map(tuple, doc["model"]["angles"])),
            tuple(map(tuple, doc["dual"])),
            doc["optimum_upper"],
            0,
        )
        restored = cls(
            fit,
            tuple(doc["validation"]),
            doc["mse"],
            doc["empirical"],
            doc["lower"],
            doc["upper"],
            tuple(map(tuple, doc["reference"])),
            tuple((t, tuple(q)) for t, q in doc["planes"]),
        )
        if fingerprint(doc) != fingerprint(restored.dump()):
            raise ValueError("Channel decision differs on reconstruction")
        return restored

    def export(self, path):
        if self.status != "better":
            raise ValueError("The improvement over the reference has not been established")
        self.fit.log.verify(self)
        root = Path(path)
        root.mkdir(parents=True, exist_ok=False)
        self.save(root / "process.json")
        write(root / "channel.json", self.fit.manifest())
        for j in range(len(self.fit.weights)):
            write_text(root / f"branch-{j}.qasm", self.fit.circuit(j).qasm(measure=False))
        return root
