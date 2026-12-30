"""Represent a small Pauli algebra exactly, even on a large physical register.

A list of r independent binary generators has 2**r products. Symplectic
elimination turns these into p logical X/Z pairs and r-2p central signs.
The resulting direct sum has only 2**r matrix entries. No physical state
vector, learned symmetry or purity assumption is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ._io import whole
from .circuits import IDENTITY, locals_of, parse, word_name


class RankLimit(ValueError):
    """Choose a smaller cone or use a direct matched-word interval."""


def _xor(a, b):
    return a[0] ^ b[0], a[1] ^ b[1]


def _phase(p, q):
    """P(p)P(q) = i^phase P(p xor q), using Y=iXZ."""
    a, b = p
    x, z = q
    return (
        (a & b).bit_count()
        + (x & z).bit_count()
        - ((a ^ x) & (b ^ z)).bit_count()
        + 2 * (b & x).bit_count()
    ) % 4


def _anti(a, b):
    return ((a[0] & b[1]).bit_count() ^ (a[1] & b[0]).bit_count()) & 1


def independent(words, wires):
    """A deterministic basis for the binary labels (no phase bits)."""
    pivots = {}
    for a, b in words:
        v = a | b << wires
        while v:
            i = v.bit_length() - 1
            if i not in pivots:
                pivots[i] = v
                yield (a, b)
                break
            v ^= pivots[i]


def _blocks(basis):
    left = list(basis)
    pairs = []
    center = []
    while left:
        a = left.pop(0)
        j = next((j for j, b in enumerate(left) if _anti(a, b)), None)
        if j is None:
            center.append(a)
            continue
        b = left.pop(j)
        pairs.append((a, b))
        for k, p in enumerate(left):
            v = _xor(p, a) if _anti(b, p) else p
            left[k] = _xor(v, b) if _anti(a, p) else v
    return pairs, center


def _images(pairs, center):
    # Physical Pauli -> reduced Pauli, classical mask and sign. Preserve
    # the relative phase even when several members are Y on a common wire.
    lookup = {IDENTITY: (IDENTITY, 0, 1)}
    generators = [(v, IDENTITY, 1 << j) for j, v in enumerate(center)]
    for j, (a, b) in enumerate(pairs):
        generators.extend(((a, (1 << j, 0), 0), (b, (0, 1 << j), 0)))
    for p, q, t in generators:
        for w, (v, u, sign) in tuple(lookup.items()):
            k = (_phase(v, q) - _phase(w, p)) % 4
            if k % 2:
                raise ArithmeticError("A commutator changed during elimination")
            lookup[_xor(w, p)] = (_xor(v, q), u ^ t, sign * (1 - k))
    del lookup[IDENTITY]
    return lookup


def _signs(n, mask):
    return np.array([1 - 2 * ((i & mask).bit_count() & 1) for i in range(n)], dtype=float)


def _simplex(x, total):
    """Euclidean projection of each row to nonnegative entries with given sum."""
    y = np.sort(x, axis=-1)[..., ::-1]
    threshold = np.max(
        (np.cumsum(y, axis=-1) - total) / np.arange(1, y.shape[-1] + 1), axis=-1, keepdims=True
    )
    return np.maximum(x - threshold, 0.0)


@dataclass(frozen=True)
class Profile:
    """One physical measurement and its complete visible parity subspace."""

    basis: tuple[int, ...]
    indices: tuple[int, ...]
    characters: np.ndarray

    def prox(self, coefs, step):
        """prox of step * (largest outcome score - smallest).

        The character columns are orthogonal, length sqrt(number of
        outcomes), and span all centered scores. The prox clips both
        tails. For overlapping thresholds the optimum is a constant.
        """
        m = self.characters
        v = coefs @ m.T
        t = step * len(m)
        shrink = v - _simplex(v, t) + _simplex(-v, t)
        flat = np.sum(np.abs(v), axis=-1) <= 2 * t
        return np.where(np.asarray(flat)[..., None], 0.0, shrink @ m / len(m))


class PauliSpace:
    def __init__(self, words, wires, *, max_rank=8):
        self.wires = whole(wires, "wires", 1, 65536)
        maximum = whole(max_rank, "max_rank", 1, 10)
        basis = []
        encoded = (parse(w, self.wires) for w in words)
        for w in independent(encoded, self.wires):
            basis.append(w)
            if len(basis) > maximum:
                raise RankLimit(
                    f"More than {maximum} independent Pauli labels. Reduce anchors or split the objective."
                )
        self.rank = len(basis)
        pairs, center = _blocks(basis)
        self.pairs = len(pairs)
        self.sectors = 1 << len(center)
        self.dim = 1 << self.pairs
        self.degree = self.dim * self.sectors
        self._images = _images(pairs, center)
        self.codes = tuple(self._images)
        self.words = tuple(map(word_name, self.codes))
        self.position = {p: j for j, p in enumerate(self.codes)}
        self.size = len(self.words)

    @cached_property
    def operators(self):
        # Coefficient to direct-sum components. Flatten only the last three
        # dimensions. Orthonormal for the normalized Hilbert-Schmidt product.
        out = np.zeros(
            (self.size, self.sectors, self.dim, self.dim), dtype=complex if self.pairs else float
        )
        for i, ((x, z), mask, sign) in enumerate(self._images.values()):
            column = np.arange(self.dim)
            phase = 1j ** ((x & z).bit_count() % 4) if self.pairs else 1
            out[i, :, column ^ x, column] = (
                sign * phase * _signs(self.dim, z)[:, None] * _signs(self.sectors, mask)
            )
        return out.reshape(self.size, -1)

    def matrices(self, v):
        v = np.asarray(v, dtype=float)
        return (v @ self.operators).reshape(*v.shape[:-1], self.sectors, self.dim, self.dim)

    def coefficients(self, blocks):
        v = np.asarray(blocks).reshape(*blocks.shape[:-3], -1)
        return (v @ self.operators.T.conj()).real / self.degree

    def maximum(self, v):
        blocks = self.matrices(v)
        if not self.pairs:
            return np.max(blocks[..., 0, 0], axis=-1)
        return np.linalg.eigvalsh(blocks)[..., -1].max(axis=-1)

    def project(self, v):
        """Nearest physical moment vector. The identity coefficient is one."""
        x = self.matrices(v)
        if self.pairs:
            eigen, unitary = np.linalg.eigh(x)
            f = _simplex(eigen.reshape(*x.shape[:-3], -1), self.degree).reshape(eigen.shape)
            y = (unitary * f[..., None, :]) @ unitary.swapaxes(-1, -2).conj()
        else:
            y = _simplex(x[..., 0, 0], self.degree)[..., None, None]
        return self.coefficients(y)

    def profile(self, indices, basis=None):
        inds = tuple(sorted(indices))
        encoded = [self.codes[i] for i in inds]
        if basis is None:
            basis = [2] * self.wires
            for p in encoded:
                for k, x in locals_of(p):
                    basis[k] = "XYZ".index(x)
        mask = {IDENTITY: 0}
        for j, q in enumerate(independent(encoded, self.wires)):
            for p, k in tuple(mask.items()):
                mask[_xor(p, q)] = k | 1 << j
        if len(mask) != len(inds) + 1:
            raise ValueError("The visible words must form a closed group")
        m = np.array([_signs(len(mask), mask[w]) for w in encoded]).T
        return Profile(tuple(basis), inds, m)

    def profiles(self, allowed=None, *, limit=512):
        """Distinct maximal visible subgroups over product X/Y/Z settings."""
        sets = {frozenset(range(self.size)): None}
        if allowed is not None:
            sets = {}
            for settings in allowed:
                row = tuple(settings)
                if len(row) != self.wires or any(type(x) is not int or x not in (0, 1, 2) for x in row):
                    raise ValueError("Expected one X=0, Y=1 or Z=2 per wire")
                visible = frozenset(
                    j
                    for j, p in enumerate(self.codes)
                    if all(row[i] == "XYZ".index(a) for i, a in locals_of(p))
                )
                if visible:
                    sets.setdefault(visible, row)
        else:
            # Only distinct on-wire constraints matter, even on a very long string.
            by_wire = {}
            for j, p in enumerate(self.codes):
                for i, axis in locals_of(p):
                    by_wire.setdefault(i, [set(), set(), set()])["XYZ".index(axis)].add(j)
            seen = set()
            for cols in by_wire.values():
                split = tuple(sorted(tuple(sorted(c)) for c in cols if c))
                if len(split) < 2 or split in seen:
                    continue
                seen.add(split)
                all_cols = set().union(*cols)
                next_sets = {v - (all_cols - c) for c in cols if c for v in sets}
                sets = {v: None for v in _maximal(next_sets)}
                if len(sets) > limit:
                    raise RankLimit("Many measurement bases. Supply the device's allowed settings.")
        kept = _maximal(sets)
        if len(kept) > limit:
            raise RankLimit("Too many visible profiles. Supply a smaller menu.")
        return tuple(self.profile(v, sets[v]) for v in kept)


def _maximal(sets):
    answer = []
    for x in sorted(sets, key=lambda v: (-len(v), tuple(sorted(v)))):
        if x and not any(x <= y for y in answer):
            answer.append(x)
    return answer
