"""Optimal extra planar spin settings for one fixed linear contrast.

The basis is (Z, X) on each qubit in row-major order. Only the 4x4 design
matrix grows with data, never a matrix indexed by old shots. See docs/design.md.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from ._information import Information
from ._io import real, whole

H0 = np.array([[1.0, 0, 0, 1.0], [0.0, -1.0, 1.0, 0.0]])
H1 = np.array([[1.0, 0, 0, -1.0], [0.0, 1.0, 1.0, 0.0]])
B0 = H0.T @ H0
B1 = H1.T @ H1
ID = np.eye(4)


def axis(theta):
    return np.array([math.cos(theta), math.sin(theta)])


def spin(a, b):
    return np.outer(axis(a), axis(b)).ravel()


def matrix4(value):
    a = np.asarray(value, dtype=float)
    if a.shape not in {(2, 2), (4,)} or not np.all(np.isfinite(a)) or np.max(np.abs(a)) > 1e8:
        raise ValueError("Use four finite coefficients in (ZZ, ZX, XZ, XX) order")
    return a.reshape(4)


def gram4(value):
    a = np.asarray(value, dtype=float)
    if (
        a.shape != (4, 4)
        or not np.all(np.isfinite(a))
        or np.max(np.abs(a)) > 1e14
        or not np.allclose(a, a.T, atol=1e-10, rtol=0)
        or np.linalg.eigvalsh(a).min() < -1e-10 * max(1, np.max(np.abs(a)))
    ):
        raise ValueError("Expected a symmetric positive semidefinite information matrix")
    return (a + a.T) * 0.5


def nuclear(c):
    return max(math.hypot(*v) for v in (H0 @ c, H1 @ c))


def spectral(c):
    return 0.5 * (math.hypot(*(H0 @ c)) + math.hypot(*(H1 @ c)))


def _frames(w):
    return np.array([math.atan2(v[1], v[0]) if np.any(v) else 0.0 for v in (H0 @ w, H1 @ w)])


def _angles(d):
    return float((d[1] + d[0]) / 2), float((d[1] - d[0]) / 2)


def _product_decompose(w, n):
    """At most three directions. Equal per-shot weight, even for an odd n."""
    center = _frames(w)
    mass = nuclear(w)
    if mass == 0:
        yield n, (0.0, 0.0)
        return
    lengths = np.array([np.linalg.norm(H0 @ w), np.linalg.norm(H1 @ w)]) / mass
    # One central atom and symmetric pairs. One coordinate is extremal.
    k = n % 2
    if k:
        yield 1, _angles(center)
    shift = np.arccos(np.clip((n * lengths - k) / (n - k), -1.0, 1.0))
    # Exactly clamp the saturated coordinate, even when roundoff perturbs it.
    shift[np.argmax(lengths)] = 0.0
    yield n // 2, _angles(center + shift)
    yield n // 2, _angles(center - shift)


@dataclass(frozen=True)
class Setting:
    shots: int
    left: float
    right: float
    mode: str = "product"

    def __post_init__(self):
        whole(self.shots, "shots", 1)
        real(self.left, "left", -1e5, 1e5)
        real(self.right, "right", -1e5, 1e5)
        if self.mode not in ("product", "bell"):
            raise ValueError("Unknown measurement mode")

    def rows(self):
        p = spin(self.left, self.right)
        if self.mode == "product":
            return p[None, :]
        return np.stack([p, spin(self.left + math.pi / 2, self.right + math.pi / 2)])


@dataclass(frozen=True)
class Design:
    """Primal strategy and dual lower bound. Quantities are in score units."""

    shots: int
    mode: str
    settings: tuple[Setting, ...]
    old_direction: tuple[float, ...]
    multipliers: tuple[tuple[float, ...], ...]
    sensitivity: float
    dual_lower: float
    variance: float
    residual_bound: float
    worst_yy: float
    yy: tuple[float, float]

    def dump(self):
        from json import dumps, loads

        return loads(dumps(asdict(self), allow_nan=False))


def _solve(g, c, m, lo=0.0, hi=1.0):
    """A one-dimensional concave maximization over the two norm faces."""

    def at(t):
        b = t * B0 + (1 - t) * B1
        # Solve in the 4D space, including singular archives.
        u = np.linalg.solve(m * ID + b @ g, b @ c)
        residual = c - g @ u
        derivative = residual @ (B0 - B1) @ residual
        return u, derivative

    u, derivative = at(lo)
    if derivative <= 0:
        return u, lo
    u, derivative = at(hi)
    if derivative >= 0:
        return u, hi
    left, right = lo, hi
    for _ in range(54):
        mid = (left + right) / 2
        u, derivative = at(mid)
        if derivative > 0:
            left = mid
        else:
            right = mid
    return u, mid


class Designer:
    """Resolve a difference, accounting for old information and new shot quality.

    The archive contains planar product settings with a fixed design. Bell
    mode optimizes against a supplied interval for pre-readout YY. Leave
    it at [-1,1] unless a separate physical argument narrows the interval.
    """

    def __init__(self, information, contrast, *, sensitivity=1.0, mode="product", yy=(-1.0, 1.0)):
        self.g = gram4(information)
        self.c = matrix4(contrast).copy()
        self.sensitivity = real(sensitivity, "sensitivity", 1e-6, 1)
        if mode not in ("product", "bell"):
            raise ValueError("Unknown design mode")
        self.mode = mode
        if not isinstance(yy, (tuple, list)) or len(yy) != 2:
            raise ValueError("Supply lower and upper YY correlations")
        a, b = (real(x, "YY", -1.0, 1.0) for x in yy)
        if a > b or (a == b and abs(a) == 1):
            raise ValueError("The interval needs an interior physical point")
        self.yy = (a, b)
        self._info = Information(self.g, self.c)
        self.g.flags.writeable = self.c.flags.writeable = False

    def solve(self, shots):
        n = whole(shots, "shots", 0, 10**9)
        s = self.sensitivity
        m = n * s * s
        c, g = self.c, self.g
        yy = sum(self.yy) * 0.5
        if n == 0:
            if self._info.solution is None:
                raise ValueError("Unmeasured contrast needs new settings")
            u = np.array(self._info.solution, dtype=float)
            if not np.all(np.isfinite(u)) or np.max(np.abs(u)) > 1e100:
                raise ArithmeticError("Cannot represent an archive-only witness safely")
        elif self.mode == "bell":
            lo, hi = self.yy
            # In the two commuting YY sectors the observable has two
            # different squared norms. The binary search finds a saddle.
            u, t = _solve(g, c, m, (1 - s * hi) * 0.5, (1 - s * lo) * 0.5)
            yy = max(lo, min(hi, (1 - 2 * t) / s))
        else:
            u, t = _solve(g, c, m)
        # The gate witness and checker must see the same residual, even
        # when large null-space coordinates nearly cancel in a dot product.
        old_exact, r_exact = self._info.decompose(u)
        r = np.array(r_exact, dtype=float)
        settings = []
        weights = []
        if n and self.mode == "bell":
            pair = _angles(_frames(r))
            setting = Setting(n, *pair, "bell")
            settings = [setting]
            weights = [tuple(float(x) for x in setting.rows() @ r / (n * s))]
        elif n:
            if n == 1:
                if self._info.det(r_exact):
                    raise ValueError(
                        "One fixed product setting cannot realize this relaxed optimum. Use two or more shots."
                    )
                atoms = [(1, _angles(_frames(r)))]
            else:
                atoms = list(_product_decompose(r, n))
            w = nuclear(r) / (n * s)
            for count, pair in atoms:
                setting = Setting(count, *pair)
                if settings and (setting.left, setting.right) == (
                    settings[-1].left,
                    settings[-1].right,
                ):
                    old = settings.pop()
                    settings.append(Setting(old.shots + count, *pair))
                else:
                    settings.append(setting)
                    weights.append((w,))
        residual = r.copy()
        old = float(old_exact)
        variance = old
        for row, weight in zip(settings, weights, strict=True):
            residual -= row.shots * s * (np.array(weight) @ row.rows())
            if row.mode == "bell":
                # Nonnegative sector squares remain accurate even when
                # near-perfect correlation cancels almost all the variance.
                a, b = weight
                variance += (
                    row.shots
                    * 0.5
                    * max((1 - s * y) * (a + b) ** 2 + (1 + s * y) * (a - b) ** 2 for y in self.yy)
                )
            else:
                variance += row.shots * weight[0] ** 2
        if self.mode == "bell" and n:
            w = r / m
            t = (1 - s * yy) * 0.5
            v = t * (B0 @ w) + (1 - t) * (B1 @ w)
            lower = float(2 * c @ v - float(self._info.decompose(v)[0]) - m * (w @ v))
        else:
            lower = float(2 * c @ u - old - m * spectral(u) ** 2)
        if (
            variance < -1e-11
            or lower > variance + 1e-8 * (1 + abs(variance))
            or nuclear(residual) > 1e-8 * math.hypot(*c)
        ):
            raise ArithmeticError("Ill-conditioned design. Rescale or collect a complete basis.")
        return Design(
            n,
            self.mode,
            tuple(settings),
            tuple(map(float, u)),
            tuple(weights),
            s,
            max(0.0, lower),
            max(0.0, variance),
            nuclear(residual),
            yy,
            self.yy,
        )

    def minimum(self, max_variance, *, limit=1_000_000):
        """Least batch in {0,2,3,...,limit} (Bell also permits 1), or None.

        A target is an explicit design requirement. No outcome is promised.
        The exact predecessor check is exposed by certificate().
        """
        budget = whole(limit, "limit", 2, 10**9)
        v = real(max_variance, "max_variance", 0)
        if self._info.old_risk is not None and self._info.old_risk <= v:
            return self.solve(0)

        def fits(n):
            plan = self.solve(n)
            upper = self._info.upper(plan.old_direction, n, self.sensitivity, self.mode, self.yy)
            return upper <= v

        if not fits(budget):
            return None
        lo = 2 if self.mode == "product" else 1
        hi = budget
        while lo < hi:
            mid = (lo + hi) // 2
            if fits(mid):
                hi = mid
            else:
                lo = mid + 1
        return self.solve(lo)

    def certificate(self, design, *, target=None):
        if self.solve(design.shots) != design:
            raise ValueError("The plan is not for this objective or archive")
        if target is not None:
            real(target, "target", 0)

        factor = self._info.factor
        previous = design.shots - 1
        if self.mode == "product" and previous == 1:
            previous = 0
        if previous < 0:
            lower = None
        elif previous == 0:
            # The verifier solves this small rational system independently.
            lower = {"archive_only": True}
        else:
            lower = self.solve(previous).dump()
        return dict(
            format="blackout.design/2",
            information=self.g.tolist(),
            factor=factor.tolist(),
            contrast=self.c.tolist(),
            design=design.dump(),
            predecessor=lower,
            target=target,
        )
