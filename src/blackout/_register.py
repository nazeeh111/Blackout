"""Sums of small independent Pauli algebras, even on overlapping supports.

The state is arbitrary. Only the *coordinates* are local. Every collection
of physical local moments is jointly realizable by a product extension.
Archive rows, including scores paid for on earlier rounds, can couple all
the local moment vectors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._algebra import PauliSpace, RankLimit, _anti, _maximal, independent
from .circuits import locals_of, parse, word_name


def components(names, wires):
    """Connected components of the word/wire incidence hypergraph."""
    parents = {}
    groups = {}

    def root(j):
        while parents[j] != j:
            parents[j] = parents[parents[j]]
            j = parents[j]
        return j

    owners = []
    for name in names:
        sites = (i for i, _ in locals_of(parse(name, wires)))
        first = next(sites, None)
        if first is None:
            continue
        parents.setdefault(first, first)
        i = root(first)
        for j in sites:
            parents.setdefault(j, j)
            parents[root(j)] = i
        owners.append((name, first))
    for name, j in owners:
        groups.setdefault(root(j), []).append(name)
    return tuple(tuple(v) for v in groups.values())


def _independent_groups(names, wires, *, dependencies=True):
    """Finest partition respecting binary dependencies and axis conflicts.

    Keep the fundamental circuit of each dependent word together. Every
    original generator participating in elimination is tracked in a bit
    mask. On a wire with incompatible axes all incident words must also
    be kept together. On a single-axis wire, sharing is free.
    """
    parent = list(range(len(names)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    axes = {}
    pivots = {}
    for i, name in enumerate(names):
        p = parse(name, wires)
        for site, axis in locals_of(p):
            axes.setdefault(site, {}).setdefault(axis, []).append(i)
        if not dependencies:
            continue
        v = p[0] | (p[1] << wires)
        mask = 1 << i
        while v:
            j = v.bit_length() - 1
            if j not in pivots:
                pivots[j] = v, mask
                break
            other, bits = pivots[j]
            v ^= other
            mask ^= bits
        if not v:
            while mask:
                bit = mask & -mask
                parent[root(bit.bit_length() - 1)] = root(i)
                mask ^= bit
    for columns in axes.values():
        if len(columns) > 1:
            ids = [i for col in columns.values() for i in col]
            for i in ids[1:]:
                parent[root(i)] = root(ids[0])
    groups = {}
    for i, name in enumerate(names):
        groups.setdefault(root(i), []).append(name)
    return tuple(tuple(v) for v in groups.values())


def _fits(names, wires, maximum):
    generators = independent((parse(w, wires) for w in names), wires)
    return all(i < maximum for i, _ in enumerate(generators))


def split(names, wires, maximum):
    """Preserve the full joint algebra whenever it fits the rank cap."""
    if _fits(names, wires, maximum):
        return (tuple(names),)
    groups = []
    for support in components(names, wires):
        if _fits(support, wires, maximum):
            groups.append(support)
        else:
            groups.extend(_independent_groups(support, wires))
    return tuple(groups)


class Spin(PauliSpace):
    """Only pairwise anticommuting coordinates. Their moment body is a ball.

    For H = sum h_i P_i, H^2 = ||h||^2 I. Consequently, projections
    and support functions here require neither dense algebra closure
    nor eigenvalue calculations.
    """

    def __init__(self, codes, wires):
        self.wires = wires
        self.codes = codes
        self.size = len(codes)
        self.words = tuple(map(word_name, codes))
        self.position = {p: i for i, p in enumerate(codes)}
        self.rank = sum(1 for _ in independent(codes, wires))

    def maximum(self, v):
        return np.linalg.norm(v, axis=-1)

    def project(self, v):
        return v / np.maximum(1.0, np.linalg.norm(v, axis=-1, keepdims=True))

    def profiles(self, allowed=None, *, limit=512):
        if allowed is not None:
            return super().profiles(allowed, limit=limit)
        if self.size > limit:
            raise RankLimit("Too many spin directions. Supply a device menu.")
        return tuple(self.profile((i,)) for i in range(self.size))


def signature(b):
    if isinstance(b, Spin):
        return ("spin", b.size)
    return (b.pairs, b.rank, tuple(b._images.values()))


def _peel(factors):
    # A nonidentity product choosing at most one term from each group
    # cannot cancel if its first active group has a private wire.
    from collections import Counter

    supports = [tuple(frozenset(i for i, _ in locals_of(p)) for p in b.codes) for b in factors]
    used = [set().union(*part) for part in supports]
    count = Counter(i for active in used for i in active)
    left = set(range(len(used)))
    while left:
        ready = [j for j in left if all(any(count[i] == 1 for i in word) for word in supports[j])]
        if not ready:
            raise RankLimit("A shared parity relation prevents independent local factors")
        for j in ready:
            count.subtract(used[j])
            left.remove(j)


def _smaller(names, wires, max_rank):
    """Try Jordan factors when closing under *all* products is too large."""
    names = tuple(dict.fromkeys(word_name(parse(w, wires)) for w in names if w != "I"))
    parts = []
    for group in _independent_groups(names, wires, dependencies=False):
        ps = tuple(parse(w, wires) for w in group)
        if 2 <= len(ps) <= 1023 and all(_anti(p, q) for i, p in enumerate(ps) for q in ps[:i]):
            parts.append(Spin(ps, wires))
        else:
            parts.append(PauliSpace(group, wires, max_rank=max_rank))
    _peel(parts)
    return parts


def moment_space(names, wires, *, max_rank):
    names = tuple(names)
    if _fits(names, wires, max_rank):
        return PauliSpace(names, wires, max_rank=max_rank)
    blocks = []
    for group in split(names, wires, max_rank):
        if _fits(group, wires, max_rank):
            blocks.append(PauliSpace(group, wires, max_rank=max_rank))
        else:
            try:
                blocks.extend(_smaller(group, wires, max_rank))
            except RankLimit as exc:
                raise RankLimit(
                    f"An inseparable group exceeds {max_rank} independent labels. "
                    "Reduce its anchors or choose a more local change."
                ) from exc
    return Register(tuple(blocks))


@dataclass(frozen=True)
class Setting:
    basis: tuple[int, ...]
    # Each separate character table contributes to the SAME scalar score.
    groups: tuple


class Register:
    def __init__(self, blocks):
        self.blocks = blocks
        self.wires = blocks[0].wires
        self.codes = tuple(p for b in blocks for p in b.codes)
        self.rank = sum(1 for _ in independent(self.codes, self.wires))
        self.spins = [i for i, b in enumerate(blocks) if isinstance(b, Spin)]
        self.size = len(self.codes)
        self.words = tuple(w for b in blocks for w in b.words)
        self.position = {code: i for i, code in enumerate(self.codes)}
        stops = np.cumsum([0] + [b.size for b in blocks]).tolist()
        self.slices = tuple(slice(i, j) for i, j in zip(stops[:-1], stops[1:], strict=True))
        # Batch isomorphic matrix calculations. This does not identify
        # different parameters, evidence or outcomes on repeated motifs.
        grouped = {}
        for i, b in enumerate(blocks):
            key = signature(b)
            grouped.setdefault(key, []).append(i)
        self.groups = tuple(
            (blocks[ids[0]], np.array(ids), np.array([range(stops[i], stops[i + 1]) for i in ids]))
            for ids in grouped.values()
        )

    def maxima(self, v):
        x = np.asarray(v)
        out = np.empty((*x.shape[:-1], len(self.blocks)))
        for b, ids, idx in self.groups:
            out[..., ids] = b.maximum(x[..., idx])
        return out

    def maximum(self, v):
        return self.maxima(v).sum(axis=-1)

    def project(self, v):
        x = np.asarray(v, dtype=float)
        out = np.empty_like(x)
        for b, _, idx in self.groups:
            out[..., idx] = b.project(x[..., idx])
        return out

    def setting(self, basis):
        groups = []
        for b, s in zip(self.blocks, self.slices, strict=True):
            visible = tuple(
                j
                for j, p in enumerate(b.codes)
                if all(basis[i] == "XYZ".index(a) for i, a in locals_of(p))
            )
            if visible:
                p = b.profile(visible, basis)
                groups.append((tuple(i + s.start for i in visible), p.characters))
        return Setting(tuple(basis), tuple(groups))

    def profiles(self, allowed):
        """A device menu is a set of full rows, never a product of projections."""
        if allowed is None:
            raise ValueError("Use the factored planner for the unrestricted menu")
        seen = {}
        for basis in allowed:
            inds = frozenset(
                j
                for j, p in enumerate(self.codes)
                if all(basis[i] == "XYZ".index(a) for i, a in locals_of(p))
            )
            if inds:
                seen.setdefault(inds, tuple(basis))
        kept = _maximal(seen)
        if len(kept) > 512:
            raise RankLimit("Too many visible profiles. Supply a smaller menu.")
        return tuple(self.setting(seen[k]) for k in kept)
