"""Local sign decisions for binary correlation objectives."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from itertools import product

import numpy as np

from ._io import real, strict, whole
from .evidence import Archive, Contrast


@dataclass(frozen=True)
class Action:
    """angle=None selects a constant. Otherwise apply the sign to a local reading."""

    angle: float | None
    sign: int = 1

    def __post_init__(self):
        if self.angle is not None:
            object.__setattr__(self, "angle", real(self.angle, "angle", -1e5, 1e5))
        if type(self.sign) is not int or self.sign not in (-1, 1):
            raise ValueError("A sign is +1 or -1")

    def respond(self, bit=None, *, coin=1):
        if self.angle is None:
            if bit is not None:
                raise ValueError("A constant consumes no detector reading")
            return self.sign
        whole(bit, "own result", 0, 1)
        if type(coin) is not int or coin not in (-1, 1):
            raise ValueError("Expected a shared sign")
        return self.sign * coin * (1 - 2 * bit)


@dataclass(frozen=True)
class Policy:
    """Two precommitted tables. Use a common independent random sign on spins.

    This makes a spin versus constant branch unbiased under arbitrary local
    marginals. The controllers each use only a local decision and local bit.
    """

    left: tuple[Action, ...]
    right: tuple[Action, ...]

    def __post_init__(self):
        for name in ("left", "right"):
            a = tuple(getattr(self, name))
            if not 1 <= len(a) <= 12 or not all(isinstance(x, Action) for x in a):
                raise ValueError("Invalid policy")
            object.__setattr__(self, name, a)

    @classmethod
    def rotations(cls, left, right):
        return cls(tuple(Action(t) for t in left), tuple(Action(t) for t in right))

    @property
    def local(self):
        return all(a.angle is None for a in self.left + self.right)

    def dump(self):
        return {
            k: [[a.angle, a.sign] for a in side]
            for k, side in (("left", self.left), ("right", self.right))
        }

    @classmethod
    def from_dict(cls, doc):
        strict(doc, ("left", "right"))

        def parse(items):
            if not isinstance(items, list) or any(
                not isinstance(a, list) or len(a) != 2 for a in items
            ):
                raise ValueError("Expected angle/sign arrays")
            return tuple(Action(angle, sign) for angle, sign in items)

        return cls(parse(doc["left"]), parse(doc["right"]))

    def controller(self, side):
        if side not in ("left", "right"):
            raise ValueError("Expected left or right")
        return getattr(self, side)


@dataclass(frozen=True)
class Task:
    """Signed integer weights. Positive means agree and negative means differ."""

    weights: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        m = self.weights
        if (
            not isinstance(m, (tuple, list))
            or not 1 <= len(m) <= 12
            or any(not isinstance(row, (tuple, list)) for row in m)
        ):
            raise ValueError("Expected 1..12 rows of integers")
        if not 1 <= len(m[0]) <= 12 or any(
            len(row) != len(m[0]) or any(type(x) is not int or abs(x) > 10**9 for x in row) for row in m
        ):
            raise ValueError("Expected rectangular weights of magnitude at most one billion")
        object.__setattr__(self, "weights", tuple(tuple(r) for r in m))
        if self.mass == 0:
            raise ValueError("Empty objective")

    @property
    def mass(self):
        return sum(abs(w) for row in self.weights for w in row)

    @property
    def shape(self):
        return len(self.weights), len(self.weights[0])

    def classical(self):
        """Exact shared-randomness optimum via the original Gray-code search."""
        m = self.weights
        n, k = self.shape
        if n > k:
            rev = Task(tuple(zip(*m, strict=True))).classical()
            return rev[0], Policy(rev[1].right, rev[1].left)
        a = [1] * n
        cols = list(map(sum, zip(*m, strict=True)))
        best = -1
        for step in range(1 << (n - 1)):
            if step:
                i = (step & -step).bit_length()
                a[i] *= -1
                for j, w in enumerate(m[i]):
                    cols[j] += 2 * a[i] * w
            score = sum(map(abs, cols))
            if score > best:
                best = score
                plan = Policy(
                    tuple(Action(None, v) for v in a),
                    tuple(Action(None, 1 if c >= 0 else -1) for c in cols),
                )
        return Fraction(self.mass + best, 2 * self.mass), plan

    def compile(self, policy: Policy, archive: Archive):
        """Return the actual linear requirement, not all pairwise inputs."""
        if self.shape != (len(policy.left), len(policy.right)):
            raise ValueError("Policy shape mismatch")
        constant = 0
        coef = np.zeros(4)
        for i, row in enumerate(self.weights):
            a = policy.left[i]
            for j, w in enumerate(row):
                b = policy.right[j]
                signed = w * a.sign * b.sign
                if not signed:
                    continue
                if a.angle is None and b.angle is None:
                    constant += signed
                elif a.angle is not None and b.angle is not None:
                    coef += signed * archive.feature(a.angle, b.angle)
        return Contrast((self.mass + constant) / (2 * self.mass), tuple(coef / (2 * self.mass)))

    def compare(self, archive, new, old=None, *, margin=0.0, approximation=0.0):
        """Direct comparison. Both policies use the very same source."""
        if old is None:
            old = self.classical()[1]
        change = self.compile(new, archive) - self.compile(old, archive)
        return archive.assess(Contrast(change.offset, change.coef, approximation), margin=margin)

    def fit(self, archive, *, restarts=8, steps=40, seed=42):
        """Use an exact menu optimizer or a continuous planar fit.

        Returns the best measurement candidate tried. Call compare() before
        deployment. A missing archive direction is never filled with zero.
        """
        t = archive.tensor()
        m = np.array(self.weights, dtype=float) / self.mass
        if archive.menu:
            return _menu(m, t, archive.menu)
        return self._fit_planar(t, restarts=restarts, steps=steps, seed=seed)

    def _fit_planar(self, t, *, restarts=8, steps=40, seed=42):
        m = np.array(self.weights, dtype=float) / self.mass
        if self.chsh:
            # For orthogonal left axes in the singular frame the two
            # best-response norms are equal. Their sum is 2||T||_F.
            left = np.linalg.svd(t, full_matrices=False)[0].T
            right = _unit(m.T @ left @ t)
            return Policy.rotations(_angle(left), _angle(right))
        if self.shape == (2, 2):
            (a, b), (c, d) = self.weights
            if a == b and c == -d and a > 0 and c > 0:
                # The sum and difference of the right axes are orthogonal.
                # Allocate the largest singular value to the heavier input.
                u, s, vt = np.linalg.svd(t)
                order = [0, 1] if a >= c else [1, 0]
                left = u.T[order]
                scales = np.array([a, c]) * s[order]
                axes = vt[order] * scales[:, None]
                right = _unit(np.array([[1.0, 1.0], [1.0, -1.0]]) @ axes)
                return Policy.rotations(_angle(left), _angle(right))
        return _alternating(
            m,
            t,
            self.classical()[1],
            whole(restarts, "restarts", 1, 500),
            whole(steps, "steps", 1, 5000),
            whole(seed, "seed"),
        )

    @property
    def chsh(self):
        v = [w for row in self.weights for w in row]
        return self.shape == (2, 2) and len(set(map(abs, v))) == 1 and math.prod(v) < 0

    def suffices(self, archive):
        """A proof of sufficiency, not an inference from a failed optimizer."""
        if self.classical()[0] == 1:
            return True
        if archive.rank < 4:
            return False
        if self.chsh and not archive.menu:
            return bool(np.linalg.norm(archive.tensor()) + archive.ellipsoid() <= 1.0)
        return archive.classical_sufficient()


def _unit(v):
    n = np.linalg.norm(v, axis=1)
    out = v.copy()
    out[n == 0] = [1.0, 0.0]
    return out / np.where(n == 0, 1.0, n)[:, None]


def _angle(v):
    return list(map(float, np.arctan2(v[:, 1], v[:, 0])))


def _menu(m, t, angles):
    # Six choices per input: constants and signs of the two available readings.
    # Enumerate only one side and solve the other exactly, as in v1.
    if len(m) > m.shape[1]:
        r = _menu(m.T, t.T, angles[::-1])
        return Policy(r.right, r.left)
    if len(m) > 6:
        raise ValueError("Exact menu fitting requires one side with at most six inputs")
    basis = np.zeros((3, 3))
    basis[0, 0] = 1.0
    basis[1:, 1:] = t
    vectors = np.concatenate((np.eye(3), -np.eye(3)))
    options = np.array(list(product(range(6), repeat=len(m))), dtype=int)
    ret = np.einsum("ij,bid,dt->bjt", m, vectors[options], basis, optimize=True)
    right = np.argmax(np.abs(ret), axis=-1)
    values = np.take_along_axis(ret, right[..., None], axis=-1)[..., 0]
    idx = np.argmax(np.abs(values).sum(axis=-1))
    a = [None, *angles[0]]
    b = [None, *angles[1]]
    return Policy(
        tuple(Action(a[k % 3], 1 if k < 3 else -1) for k in options[idx]),
        tuple(Action(b[i], 1 if z >= 0 else -1) for i, z in zip(right[idx], values[idx], strict=True)),
    )


def _alternating(m, t, classical, runs, steps, seed):
    # An extra coordinate encodes the deterministic branch. The local
    # extreme points are (+/-1,0,0) and (0,cos(angle),sin(angle)).
    transfer = np.zeros((3, 3))
    transfer[0, 0] = 1.0
    transfer[1:, 1:] = t

    def response(v, spin_only):
        use = (
            np.zeros(len(v), dtype=bool)
            if spin_only
            else np.abs(v[:, 0]) > np.linalg.norm(v[:, 1:], axis=1)
        )
        out = np.column_stack([np.zeros(len(v)), _unit(v[:, 1:])])
        out[use, 0] = np.sign(v[use, 0])
        out[use, 1:] = 0.0
        return out

    def decode(y):
        return tuple(Action(None, int(c)) if c else Action(math.atan2(q, p)) for c, p, q in y)

    # A strong constant subtask can hide a smaller nonlocal one. Seed each
    # pair of inputs with orthogonal spins, leaving the other local actions
    # at the exact classical optimum. A single batched response evaluates
    # every right subtask, avoiding a search over pairs of subsets.
    rng = np.random.default_rng(seed)
    from itertools import combinations

    y0 = np.zeros((len(m), 3))
    y0[:, 0] = [a.sign for a in classical.left]
    dirs = np.linalg.svd(t, full_matrices=False)[0].T
    seeds = [response(rng.standard_normal((len(m), 3)), k % 2 == 0) for k in range(runs)]
    for i, j in combinations(range(len(m)), 2):
        a = y0.copy()
        a[[i, j], 0] = 0.0
        a[[i, j], 1:] = dirs
        seeds.append(a)
    y = np.stack(seeds)
    spin_only = np.zeros(len(y), dtype=bool)
    spin_only[:runs:2] = True

    def choose(v):
        length = np.linalg.norm(v[..., 1:], axis=-1)
        use = (abs(v[..., 0]) > length) & ~spin_only[:, None]
        ans = np.zeros_like(v)
        ans[..., 1:] = v[..., 1:] / np.where(length, length, 1.0)[..., None]
        ans[..., 1] = np.where(length, ans[..., 1], 1.0)
        ans[use] = 0.0
        ans[..., 0] = np.where(use, np.sign(v[..., 0]), 0.0)
        return ans

    for _ in range(steps):
        z = choose(m.T @ y @ transfer)
        new = choose(m @ z @ transfer.T)
        diff = np.max(np.abs(new - y))
        y = new
        if diff < 1.0e-11:
            break
    values = np.sum((m @ z @ transfer.T) * y, axis=(1, 2))
    best = int(np.argmax(values))
    return Policy(decode(y[best]), decode(z[best]))


CHSH = Task(((1, 1), (1, -1)))
