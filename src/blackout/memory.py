"""CPU example of retasking a fixed two-bit source. No hardware connection."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from ._io import fingerprint, real, whole, write
from .audit import check
from .lab import Lab
from .run import Run
from .shadows import Shadows


class MemorySource:
    """Two hidden classical labels with one conditional qubit per isolated sensor.

    The qubits are prepared directly given the labels. This model never
    copies a quantum input. A common random inversion can correlate the
    noise across every wire in a shot.
    """

    def __init__(
        self,
        sensors=8,
        *,
        seed=73,
        visibility=1.0,
        inversion=0.0,
        imbalance=0.0,
        phase=0.0,
        probabilities=(0.25, 0.25, 0.25, 0.25),
    ):
        m = whole(sensors, "sensors", 1, 4096)
        self.seed = whole(seed, "seed")
        self.wires = m + 2
        self.inversion = real(inversion, "inversion", 0.0, 1.0)
        self.probabilities = np.array(probabilities, dtype=float)
        if (
            self.probabilities.shape != (4,)
            or not np.all(self.probabilities >= 0)
            or abs(self.probabilities.sum() - 1) > 1e-12
        ):
            raise ValueError("Supply probabilities for 00, 01, 10 and 11")
        rng = np.random.default_rng([seed, 0])
        theta = rng.uniform(-np.pi, np.pi, m)
        phi = real(phase, "phase", 0.0, np.pi) * rng.uniform(-1.0, 1.0, m)
        mix = (1 + real(imbalance, "imbalance", -1.0, 1.0)) * np.pi / 4
        p = real(visibility, "visibility", 0.0, 1.0)
        self.labels = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        a, b = (1 - 2 * self.labels.T[:, :, None]) * np.array([np.cos(mix), np.sin(mix)])[:, None, None]
        x = p * (a * np.sin(theta) + b * np.cos(theta))
        z = p * (a * np.cos(theta) - b * np.sin(theta))
        self.vectors = np.stack([x * np.cos(phi), x * np.sin(phi), z], axis=-1)
        self.source = (
            "cpu-memory-"
            + fingerprint([seed, self.vectors.tolist(), self.inversion, self.probabilities.tolist()])[
                :16
            ]
        )

    def _draw(self, bases, rng):
        k, m = bases.shape
        codes = rng.choice(4, size=k, p=self.probabilities)
        shared = np.where(rng.random((k, 1)) < self.inversion, -1.0, 1.0)
        x = self.vectors[codes[:, None], np.arange(m - 2), bases[:, 2:]]
        signals = rng.random(x.shape) > (1 + shared * x) / 2
        references = np.where(bases[:, :2] == 2, self.labels[codes], rng.integers(0, 2, (k, 2)))
        return np.column_stack([references, signals]).astype("i1")

    def archive(self, shots=1024, *, axes="XZ"):
        k = whole(shots, "pilot shots", 1, 10**7)
        rng = np.random.default_rng([self.seed, 1])
        if not axes or set(axes) - set("XYZ") or len(axes) != len(set(axes)):
            raise ValueError("Supply a string of distinct Pauli axes")
        indices = rng.integers(0, len(axes), (k, self.wires), dtype=np.int8)
        bases = np.array(["XYZ".index(a) for a in axes], dtype=np.int8)[indices]
        bases[:, :2] = 2
        return Shadows(
            self._draw(bases, rng),
            bases,
            source=self.source,
            run=f"cpu-pilot-{k}",
            provenance="simulation",
        )

    def acquire(self, job):
        """Supply an idempotent histogram to a Batch or Portion."""
        if job.source != self.source or len(job.basis) != self.wires:
            raise ValueError("Wrong simulated memory")
        rng = np.random.default_rng([self.seed, 2, int(job.token, 16)])
        bases = np.broadcast_to(np.asarray(job.basis), (job.shots, self.wires))
        bits = self._draw(bases, rng)
        outcomes = Counter("".join(map(str, row[::-1])) for row in bits)
        return job.reply(dict(outcomes), job="cpu-return-" + job.token)

    def performance(self, fit):
        """Population scores for independent testing, never provided to training."""
        if fit.references.source != self.source or fit.labels != (0, 1):
            raise ValueError("Use the original memory labels")
        scores = []
        for j, angles in enumerate(fit.angles):
            vectors = self.vectors[:, np.asarray(fit.sensors) - 2]
            phases = fit.azimuths[j]
            plane = vectors[:, :, 0] * np.cos(phases) + vectors[:, :, 1] * np.sin(phases)
            z = plane * np.sin(angles) + vectors[:, :, 2] * np.cos(angles)
            signs = 1 - 2 * self.labels[:, j]
            corr = (signs * self.probabilities) @ z @ fit.weights
            scores.append(float(0.5 + 0.5 * (1 - 2 * self.inversion) * corr))
        return tuple(scores)


def demonstrate(directory, *, seed=73, sensors=8, shots=1024, budget=12288, pilot=None, phase=0.0):
    """Collect simulated counts, disconnect, then change query frequencies."""
    root = Path(directory)
    source = MemorySource(sensors=sensors, seed=seed, phase=phase)
    log = source.archive(shots)
    split = shots // 4 if pilot is None else whole(pilot, "pilot", 0, shots - 1)
    config = dict(anytime=True, max_rank=2, batch=2048, budget=budget)
    lab = (
        Lab.replay(log, pilot=split, select=lambda p: p.random_access(method="empirical"), **config)
        if split
        else Lab(log, **config)
    )
    run = Run.random_access(lab)
    initial = run.inspect()
    check(initial.dump())
    root.mkdir(parents=True, exist_ok=False)
    log.save(root / "source.npz")
    initial.save(root / "initial.json")

    def acquire(job):
        if job.offset == 0:
            lab.verify(lab.forecast)
            lab.forecast.save(root / f"forecast-{job.batch.round}.json")
        return source.acquire(job)

    final = run.collect(acquire, chunk=128, checkpoint=root / "training.json")
    run.lab.save(root / "study.json")
    summary = dict(
        source=log.source,
        provenance="simulation",
        pilot=split,
        fixed_validation=shots - split if split else 0,
        submitted=0,
        costs=lab.costs,
        initial=initial.decide().status,
        certified=final.certified_window,
        possible=final.possible_window,
        population_accuracy=source.performance(final),
    )
    for name, p in (("balanced", 0.5), ("skewed", 0.97)):
        doc = final.dump(p)
        check(doc)
        summary[name] = doc["decision"]
        if final.decide(p).status == "unresolved":
            final.save(root / (name + ".json"), first=p)
        else:
            final.export(root / name, first=p)
    write(root / "summary.json", summary)
    return summary
