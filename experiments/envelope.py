"""Separate a classical wiring fix from what ideal quantum routing could achieve.

Use the same six local observation types and the same 16 delayed contexts.
Give the quantum controller arbitrary dimension, free pairs and knowledge of
the held-out distribution. Preserve unused cells and include all contexts.
"""

import json
from fractions import Fraction as F
from pathlib import Path

from blackout.dispatch import DEFAULT_FABRIC, alternatives, group, merge
from blackout.game import mass
from blackout.solver import certify, limits
from verify import verify


def envelope(data, mesh):
    claims = []
    for g, m in enumerate(group(data, mesh)[0]):
        if not mass(m):
            continue
        c = certify(m)
        verify(c)
        local, lo, hi = limits(c)
        claims.append((g, c, mass(m) * (1 - local), mass(m) * (1 - hi), mass(m) * (1 - lo)))
    return {
        "local_floor": sum(int(a) for _, _, a, _, _ in claims),
        "quantum_floor": str(sum(b for _, _, _, b, _ in claims)),
        "achievable_misses": float(sum(d for *_, d in claims)),
        "certificates": {g: c for g, c, *_ in claims},
    }


if __name__ == "__main__":
    t = json.loads(Path("data/azure-windows.json").read_text())
    selected = json.loads(Path("results/dispatch.json").read_text())
    n = selected["split"][-1]
    hold = merge(t["blocks"][-n:])
    choices = dict(alternatives(DEFAULT_FABRIC))
    orig = envelope(hold, DEFAULT_FABRIC)
    patch = envelope(hold, choices[selected["classical"]["patch"]])
    print("minimum possible misses on as-built and after patch", flush=True)
    for bound in (orig, patch):
        print(
            bound["local_floor"],
            float(F(bound["quantum_floor"])),
            bound["achievable_misses"],
            flush=True,
        )
    Path("results/envelope.json").write_text(
        json.dumps({"original": orig, "patched": patch}, indent=2) + "\n"
    )
