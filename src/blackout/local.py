"""Learn two isolated local controllers from a Pauli log on a wider device."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ._algebra import PauliSpace
from ._io import whole, write
from .circuits import export_policy, parse
from .evidence import Archive
from .policy import CHSH, Policy, Task
from .propagation import Change
from .robust import _policy


def _contract(region, point):
    center = region.center
    if not len(region.lo):
        return point
    v = region.a @ center
    delta = region.a @ point - v
    dist = np.where(delta >= 0, region.hi - v, v - region.lo)
    mass = min(1.0, float(np.min(dist / np.maximum(abs(delta), 1.0e-15))))
    return center + 0.999999999 * max(0.0, mass) * (point - center)


def _adversary(region, indices, steps):
    """Find the compatible state with smallest planar Frobenius norm.

    Any returned feasible point bounds what any robust CHSH policy can
    guarantee. The realized candidate is checked by the generic bound.
    """
    z = best = region.center
    low = np.linalg.norm(z[indices])
    if not low:
        return best
    w = np.zeros(len(region.mid))
    d = np.zeros(4)
    step = 0.98 / math.sqrt(1.0 + region.norm2)
    for _ in range(steps):
        u = w @ region.a
        u[indices] += d
        new = region.space.project(z - step * u)
        extrapolate = 2 * new - z
        v = w + step * (region.a @ extrapolate - region.mid)
        w = np.sign(v) * np.maximum(abs(v) - step * region.rad, 0.0)
        d += step * extrapolate[indices]
        d /= max(1.0, np.linalg.norm(d))
        z = new
        feasible = _contract(region, z)
        value = np.linalg.norm(feasible[indices])
        if value < low:
            best = feasible
            low = value
        u = w @ region.a
        u[indices] += d
        dual = -float(region.space.maximum(-u)) - float(w @ region.mid + abs(w) @ region.rad)
        if abs(low - dual) < 1.0e-7:
            break
    return best


@dataclass(frozen=True)
class LocalFit:
    task: Task
    classical: Fraction
    incumbent: Policy
    candidate: Policy
    comparison: object
    status: str
    robust_ceiling: float | None
    adverse_moments: tuple[float, ...]
    pair: tuple[int, int]

    @property
    def selected(self):
        return self.candidate if self.status == "accept" else self.incumbent

    @property
    def optimization_gap(self):
        if self.robust_ceiling is None:
            return None
        return max(0.0, self.robust_ceiling - float(self.classical) - max(0.0, self.comparison.lower))

    def export(self, path):
        root = export_policy(self.selected, path, self.status, self.comparison.ledger)
        write(
            root / "training.json",
            dict(
                task=self.task.weights,
                source=self.comparison.source,
                source_wires=self.pair,
                reference=self.incumbent.dump(),
                candidate=self.candidate.dump(),
                classical=str(self.classical),
                robust_ceiling=self.robust_ceiling,
                adverse_moments=self.adverse_moments,
            ),
        )
        self.comparison.save(root / "comparison.json")
        return root


def policies(
    lab, task=CHSH, *, pair=(0, 1), anchors=(), candidate=None, incumbent=None, margin=0.0, seed=0
):
    """Train planar measurement tables from arbitrary Pauli settings.

    Assumes arbitrary calibrated spin directions on the two chosen wires.
    Use Trainer with a logged menu when those rotations are unavailable.
    """
    if not isinstance(task, Task):
        raise TypeError("Use a Task")
    if len(pair) != 2 or pair[0] == pair[1]:
        raise ValueError("A policy consumes two distinct source wires")
    wires = lab.initial.wires
    left, right = (whole(i, "wire", 0, wires - 1) for i in pair)
    words = tuple(f"{a}{left} {b}{right}" for a in "ZX" for b in "ZX")
    if isinstance(anchors, str):
        anchors = (anchors,)
    required = (*words, *anchors)
    space = PauliSpace(required, wires, max_rank=lab.max_rank)
    region, logged, _ = lab.evidence.region(space)
    if region.center is None:
        raise ValueError("Could not verify a compatible source. Check for drift or inconsistent data.")
    classical, baseline = task.classical()
    old = incumbent or baseline
    idx = np.array([space.position[parse(w, wires)] for w in words])
    automatic = candidate is None and incumbent is None
    worst = region.center
    ceiling = None
    if candidate is None and task.chsh:
        worst = _adversary(region, idx, lab.steps)
        vector = worst[idx]
        norm = float(np.linalg.norm(vector))
        if automatic:
            ceiling = 0.5 + max(1.0, norm) / 4
        if norm <= 1.0e-10:
            vector = region.center[idx]
        if np.linalg.norm(vector) <= 1.0e-10:
            vector = np.eye(2).ravel()
        candidate = _policy(vector / np.linalg.norm(vector), task.weights)
    elif candidate is None:
        candidate = task._fit_planar(worst[idx].reshape(2, 2), seed=seed)
    layout = Archive(lab.initial.source, lab.initial.provenance)
    delta = task.compile(candidate, layout) - task.compile(old, layout)
    comp = lab.compare(Change(delta.offset, words, delta.coef), anchors=required, margin=margin)
    # Every planar tensor with ||T||_* <= 1 has an explicit local model.
    # For the balanced four-cell task the Frobenius test is tight.
    norm_cap = math.hypot(*(max(abs(logged[i]["lower"]), abs(logged[i]["upper"])) for i in idx))
    sufficient = classical == 1 or norm_cap * (1.0 if task.chsh else math.sqrt(2.0)) <= 1.0
    if comp.status in ("unchecked", "conflict"):
        status = comp.status
    elif automatic and sufficient:
        status = "classical"
    elif comp.status == "better":
        status = "accept"
    elif comp.status == "worse" and not automatic:
        status = "reject"
    else:
        status = "hold"
    return LocalFit(
        task,
        classical,
        old,
        candidate,
        comp,
        status,
        ceiling,
        tuple(float(worst[space.position[parse(w, wires)]]) for w in comp.proof["words"]),
        (left, right),
    )
