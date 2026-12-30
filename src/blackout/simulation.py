"""Explicit local CPU experiments. No backend discovery and no implicit data acquisition."""

from __future__ import annotations

import numpy as np

from ._io import whole
from .geometry import matrix4
from .session import Request


def probabilities(setting, tensor, yy, sensitivity):
    """Bit order q1 q0, zero single-site means, given (ZZ,ZX,XZ,XX)."""
    zz = setting.rows() @ matrix4(tensor) * sensitivity
    if setting.mode == "product":
        a = zz[0]
        p = np.array([1 + a, 1 - a, 1 - a, 1 + a]) / 4
    else:
        a, b = zz
        z = -sensitivity * yy
        p = np.array([1 + a + b + z, 1 + a - b - z, 1 - a + b - z, 1 - a - b + z]) / 4
    if np.min(p) < -1.0e-10 or not np.all(np.isfinite(p)):
        raise ValueError("Unphysical distribution")
    return np.maximum(p, 0) / np.maximum(p, 0).sum()


class Simulator:
    """A source with zero local marginals and only planar and YY correlations."""

    def __init__(self, tensor, *, yy, seed=1):
        from ._io import real

        self.tensor = matrix4(tensor).copy()
        self.yy = real(yy, "yy", -1.0, 1.0)
        from .geometry import H0, H1

        if (
            np.linalg.norm(H0 @ self.tensor) > 1 - self.yy + 1e-10
            or np.linalg.norm(H1 @ self.tensor) > 1 + self.yy + 1e-10
        ):
            raise ValueError("These correlations have no physical realization in this model")
        self.seed = whole(seed, "seed")
        self.rng = np.random.default_rng(seed)
        self.index = 0
        self.calls = 0
        self.shots = 0
        self._saved = {}

    def __call__(self, request: Request):
        if request.token in self._saved:
            return self._saved[request.token]
        self.index += 1
        h = [
            self.rng.multinomial(
                s.shots, probabilities(s, self.tensor, self.yy, request.sensitivity)
            ).tolist()
            for s in request.settings
        ]
        self.calls += 1
        self.shots += request.shots + request.calibration_shots
        receipt = request.reply(h, job=f"cpu-{self.seed}-{self.index}-{request.token[:12]}")
        self._saved[request.token] = receipt
        return receipt
