"""Read the published IonQ Forte AQ benchmark, never its simulated columns.

The upstream file is not bundled. See docs/data.md for the pinned resource,
attribution and restrictions. Each compilation variant has its own histogram.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._io import label, whole
from .shadows import Shadows

REVISION = "3713aaa8104c33f288096dc45f12371ee54ccfa5"
SHA256 = "ebaa8563ed37a71e17c36bd72dcae6ab25bce65d8af0ff36f3d9f9f17d9c3474"


@dataclass(frozen=True)
class Forte:
    index: int
    circuit: str
    family: str
    wires: int
    variants: tuple[tuple[tuple[str, int], ...], ...]

    @property
    def source(self):
        return f"forte-{REVISION[:8]}-{self.index}-{self.circuit}"

    def log(self, variant):
        """One measured compilation, one setting. No chronology is known."""
        table = self.variants[whole(variant, "variant", 0, len(self.variants) - 1)]
        return Shadows.from_qiskit(
            [dict(table)],
            [[2] * self.wires],
            source=f"{self.source}-v{variant}",
            run="published-histogram",
            provenance="archive",
        )

    def balanced(self, *, seed):
        """Reconstruct randomized complete strata for retrospective experiments.

        Each row is one shot from every variant. Only whole rows can be
        used to study the equally weighted mean. The random permutation
        within each variant is artificial. It cannot recover time order.
        """
        rng = np.random.default_rng(whole(seed, "seed"))
        columns = []
        for hist in self.variants:
            values = np.array([int(k, 2) for k, _ in hist], dtype=np.uint32)
            counts = np.array([m for _, m in hist])
            columns.append(rng.permutation(np.repeat(values, counts)))
        return np.stack(columns, axis=1)


def _histogram(probabilities, wires, shots):
    pairs = []
    for key, p in probabilities.items():
        index = int(key)
        if not 0 <= index < 2**wires or str(index) != key:
            raise ValueError("Outcome outside detector register")
        count = round(p * shots)
        if not 0 <= count <= shots or abs(p * shots - count) > 1e-7:
            raise ValueError("Not a measured shot fraction")
        if count:
            pairs.append((format(index, f"0{wires}b"), count))
    if sum(c for _, c in pairs) != shots:
        raise ValueError("Measurement totals do not balance")
    return tuple(sorted(pairs))


def forte(path):
    """Return 258 distinct record identifiers from the pinned public file.

    Distinct identifiers do not imply statistically independent sources.
    Integers use their least-significant bit as wire zero in this adapter.
    """
    path = Path(path)
    if path.stat().st_size != 9754933:
        raise ValueError("Expected the original data_AQcircuits.json")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Forte archive hash mismatch")
    raw = json.loads(data)
    result = []
    for i in range(258):
        k = str(i)
        n = whole(raw["circuit_width"][k], "register", 1, 30)
        measured = raw["measured_variant_probabilities"][k]
        shots = raw["variant_num_shots"][k]
        if shots != [100] * 25:
            raise ValueError("Unexpected variant sizes")
        variants = tuple(_histogram(x, n, m) for x, m in zip(measured, shots, strict=True))
        result.append(
            Forte(i, label(raw["circuit_name"][k]), label(raw["circuit_type"][k]), n, variants)
        )
    return tuple(result)
