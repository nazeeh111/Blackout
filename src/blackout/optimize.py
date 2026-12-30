"""Small-memory line-search optimizer with data-bound checkpoints."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ._io import fingerprint, read, real, whole, write


@dataclass(frozen=True)
class Fit:
    angles: np.ndarray
    loss: float
    gradient_norm: float
    steps: int
    evaluations: int
    rejected: int
    converged: bool

    def report(self):
        return dict(
            parameters=self.angles.tolist(),
            loss=self.loss,
            gradient_norm=self.gradient_norm,
            steps=self.steps,
            evaluations=self.evaluations,
            rejected=self.rejected,
            converged=self.converged,
        )


def _identity(problem):
    import hashlib

    if hasattr(problem, "_identity"):
        return problem._identity()
    m = problem.model

    def stamp(x):
        return (
            None
            if x is None
            else (x.shape, hashlib.sha256(np.asarray(x, dtype="<f8").tobytes()).hexdigest())
        )

    return fingerprint(
        dict(
            circuit=m.circuit.serialize(),
            obs=m.observables,
            direction=m.direction,
            scales=stamp(m._scale),
            outs=stamp(m._output),
            words=m.words,
            dropped=m.removed,
            inputs=stamp(problem.moments),
            targets=stamp(problem.targets),
            weights=stamp(problem.weights),
        )
    )


class Optimizer:
    """L-BFGS with bounded trial angles, backtracking and no hidden shots."""

    def __init__(self, problem, initial, *, memory=8, tolerance=1e-8):
        self.problem = problem
        self.x = (
            problem._vector(initial)
            if hasattr(problem, "_vector")
            else problem.model.circuit.parameters(initial)
        ).copy()
        self.memory = whole(memory, "history", 1, 64)
        self.tolerance = real(tolerance, "tolerance", 1e-14, 1.0)
        self.pairs = []
        self.value, self.grad = problem.value_and_grad(self.x)
        self.evaluations = 1
        self.steps = self.rejected = 0
        self.stalled = False

    def result(self):
        norm = float(np.linalg.norm(self.grad))
        return Fit(
            self.x.copy(),
            self.value,
            norm,
            self.steps,
            self.evaluations,
            self.rejected,
            norm <= self.tolerance,
        )

    def _direction(self):
        q = self.grad.copy()
        a = []
        for s, y in reversed(self.pairs):
            w = (s @ q) / (s @ y)
            q -= y * w
            a.append(w)
        if self.pairs:
            last_s, last_y = self.pairs[-1]
            q *= (last_s @ last_y) / (last_y @ last_y)
        else:
            q *= min(1000.0, 0.25 / max(1e-12, np.linalg.norm(q, ord=np.inf)))
        for (s, y), weight in zip(self.pairs, reversed(a), strict=True):
            q += s * (weight - (y @ q) / (s @ y))
        if q @ self.grad <= 0:
            q = self.grad
        return -q / max(1.0, np.linalg.norm(q, ord=np.inf) / 1.0)

    def step(self):
        if self.result().converged or self.stalled:
            return False
        direction = self._direction()
        step = 1.0
        for _ in range(24):
            p = self.x + step * direction
            value, g = self.problem.value_and_grad(p)
            self.evaluations += 1
            if math.isfinite(value) and value <= self.value + 1e-4 * step * (self.grad @ direction):
                s, y = p - self.x, g - self.grad
                if s @ y > max(1e-20, 1e-10 * np.linalg.norm(s) * np.linalg.norm(y)):
                    self.pairs.append((s, y))
                    self.pairs = self.pairs[-self.memory :]
                self.x, self.value, self.grad = p, value, g
                self.steps += 1
                return True
            self.rejected += 1
            step *= 0.5
        self.stalled = True
        return False

    def run(self, steps=100):
        for _ in range(whole(steps, "steps", 0, 1000000)):
            if not self.step():
                break
        return self.result()

    def save(self, path, *, replace=False):
        data = dict(
            format="blackout.opt/2",
            objective=_identity(self.problem),
            config=dict(memory=self.memory, tolerance=self.tolerance),
            pairs=[[s.tolist(), y.tolist()] for s, y in self.pairs],
            fit=self.result().report(),
            stalled=self.stalled,
        )
        return write(path, {**data, "sha256": fingerprint(data)}, replace=replace)

    @classmethod
    def load(cls, path, problem):
        data = read(path)
        checksum = data.pop("sha256")
        if (
            checksum != fingerprint(data)
            or data["format"] != "blackout.opt/2"
            or _identity(problem) != data["objective"]
        ):
            raise ValueError("Checkpoint or objective changed")
        fit = data["fit"]
        out = cls(problem, fit["parameters"], **data["config"])
        if abs(out.value - fit["loss"]) > 1e-11:
            raise ValueError("Objective no longer agrees")
        out.pairs = []
        if len(data["pairs"]) > out.memory:
            raise ValueError("Invalid history length")
        for a, b in data["pairs"]:
            s, y = np.array(a, dtype=float), np.array(b, dtype=float)
            if s.shape != out.x.shape or s.shape != y.shape or not np.isfinite(s @ y) or s @ y <= 0:
                raise ValueError("Invalid curvature pair")
            out.pairs.append((s, y))
        out.steps = whole(fit["steps"])
        out.evaluations = whole(fit["evaluations"])
        out.rejected = whole(fit["rejected"])
        if out.evaluations != out.steps + out.rejected + 1 or type(data["stalled"]) is not bool:
            raise ValueError("Invalid accounting")
        out.stalled = data["stalled"]
        return out
