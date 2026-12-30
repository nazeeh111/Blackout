"""An exact reduction for families of weighted two-input correlation tasks.

Use a shared fair bit to switch both planar reference frames by a quarter
turn. Only two averaged signed parities then affect this policy family.
This is an explicit fixed-schedule option. Use Trainer for adaptive settings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from ._confidence import _lower
from ._io import real, whole, write
from .circuits import export_policy
from .evidence import Archive
from .policy import Policy, Task


@dataclass(frozen=True)
class FrameChoice:
    """One branch per value of the independent, common frame bit."""

    branches: tuple[Policy, Policy]
    classical: float
    lower: float
    upper: float
    accepted: bool
    archive: str

    def select(self, frame):
        return self.branches[whole(frame, "shared frame bit", 0, 1)]

    def export(self, path):
        root = Path(path)
        root.mkdir(parents=True, exist_ok=False)
        for j, branch in enumerate(self.branches):
            export_policy(
                branch, root / f"frame-{j}", "accept" if self.accepted else "fallback", self.archive
            )
        write(
            root / "frames.json",
            dict(
                format="blackout.frames/2",
                archive=self.archive,
                draw="Before each pair of inputs, agree on one fresh independent fair bit. Both controllers use the corresponding frame.",
                lower=self.lower,
                upper=self.upper,
                classical=self.classical,
                accepted=self.accepted,
            ),
        )
        return root


class FrameFamily:
    """Fit many [[p,p],[q,-q]] tasks from two balanced pairs of controls.

    The settings must be fixed before outcomes. Pass the total number of
    scheduled analysis times, including the current one. Within those looks,
    the same bounds apply simultaneously to every task and learned angle.
    """

    def __init__(self, archive: Archive, *, looks=1):
        if not isinstance(archive, Archive) or archive.menu:
            raise ValueError("Calibrated planar directions are required")
        whole(looks, "preplanned looks", 1, 10**9)
        self.archive = archive
        self.looks = looks
        self.range = self._intervals()

    def _intervals(self):
        rows = [[], [], [], []]
        axes = (0.0, math.pi / 2)
        for block in self.archive.blocks:
            setting = block.setting
            if setting.mode != "product" or setting.left not in axes or setting.right not in axes:
                raise ValueError("Use fixed ZZ, ZX, XZ and XX settings only")
            rows[2 * axes.index(setting.left) + axes.index(setting.right)].append(block)
        pairs = []
        for a, b, sign in [(0, 3, 1), (2, 1, -1)]:
            signed = lost = exposure = bias = 0
            sensitivity = set()
            for j, d in [(a, 1), (b, sign)]:
                total = 0
                for r in rows[j]:
                    c = r.counts
                    prod = c[0] - c[1] if len(c) == 2 else c[0] + c[3] - c[1] - c[2]
                    signed += d * prod
                    sensitivity.add(r.sensitivity)
                    total += r.setting.shots
                    bias += r.setting.shots * r.bias_bound
                    lost += r.lost
                if not total or (j == b and total != exposure):
                    raise ValueError("Balance each complementary pair of controls at every look")
                exposure += total
            if len(sensitivity) != 1:
                raise ValueError("Use one known sensitivity per complementary pair")
            scale = sensitivity.pop()
            level = math.log(4 * self.looks / self.archive.alpha) / exposure
            plus = (exposure - lost + signed) / (2 * exposure)
            minus = (exposure - lost - signed) / (2 * exposure)
            lo = (2 * _lower(plus, level) - 1 - bias / exposure) / scale
            hi = (1 - 2 * _lower(minus, level) + bias / exposure) / scale
            pairs.append((max(-1.0, lo), min(1.0, hi)))
        if (
            any(a > b for a, b in pairs)
            or math.hypot(*(min(b, max(0.0, a)) for a, b in pairs)) > 1.0 + 1.0e-12
        ):
            raise ValueError("The observations conflict with a planar contraction")
        return tuple(pairs)

    def learn(self, task, *, margin=0.0):
        if not isinstance(task, Task) or task.shape != (2, 2):
            raise ValueError("Use [[p,p],[q,-q]]")
        (p, s), (q, v) = task.weights
        if p != s or q != -v or min(p, q) < 1:
            raise ValueError("Require positive integer p,q in [[p,p],[q,-q]]")
        price = real(margin, "margin", 0.0, 1.0)
        classical, ref = task.classical()
        c, s = (min(hi, max(0.0, lo)) for lo, hi in self.range)
        length = math.hypot(c, s)
        gain = math.hypot(p, q) / (2 * (p + q))
        floor = 0.5 + gain * length
        accepted = bool(floor > float(classical) + price + 1.0e-12)
        if accepted:
            z = math.atan2(-p * s + q * c, p * c + q * s)
            x = math.atan2(-p * s - q * c, p * c - q * s)
            branches = tuple(
                Policy.rotations([a, a + math.pi / 2], [a + z, a + x]) for a in (0.0, math.pi / 2)
            )
            right = (
                sum(max(lo * d, hi * d) for (lo, hi), d in zip(self.range, (c, s), strict=True))
                / length
            )
            high = 0.5 + gain * min(1.0, right) + 1.0e-12
            floor -= 1.0e-12
        else:
            branches = (ref, ref)
            high = floor = float(classical)
        return FrameChoice(branches, float(classical), floor, high, accepted, self.archive.digest)


class Portfolio:
    """One comparison for both rotationally symmetric and anisotropic sources.

    The hypotheses are fixed in advance. The frame and unrestricted angular
    certificates each get half of the family error budget. Select by the
    larger lower endpoint, always allowing the exact classical fallback.
    """

    def __init__(self, archive, *, looks=1):
        from dataclasses import replace

        if archive.alpha < 2.0e-12:
            raise ValueError("The two confidence procedures need alpha >= 2e-12")
        self.original = archive
        self.archive = replace(archive, alpha=archive.alpha / 2)
        self.family = FrameFamily(self.archive, looks=looks)
        from .robust import conflicts

        if conflicts(archive):
            raise ValueError("Source-conflict veto. Recalibrate before selecting a controller.")

    def learn(self, task, *, margin=0.0):
        from dataclasses import replace

        alternative = self.family.learn(task, margin=margin)
        angular = task.fit(self.archive)
        interval = task.compare(self.archive, angular, margin=margin)
        floor = float(task.classical()[0]) + interval.lower
        if interval.verdict == "better" and floor > alternative.lower + 1.0e-12:
            return FrameChoice(
                (angular, angular),
                alternative.classical,
                floor,
                alternative.classical + interval.upper,
                True,
                self.original.digest,
            )
        return replace(alternative, archive=self.original.digest)
