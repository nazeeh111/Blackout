"""Fixed controls on a second held-out source with different traffic classes."""

import json
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path

from blackout.dispatch import DEFAULT_FABRIC, Device, alternatives, merge, replay
from experiments.envelope import envelope


def main():
    t = json.loads(Path("data/llm-windows.json").read_text())
    held = merge(t["blocks"][-4:])
    d = Device()
    result = {}
    for label, device in (
        ("default", d),
        ("priced", replace(d, price=0.0002)),
        ("ideal", replace(d, visibility=1, readout=0, hold_us=0, measure_us=0, supply_hz=10)),
        ("weak", replace(d, visibility=0.75)),
    ):
        for patch in (True, False):
            r = replay(t, device, allow_patch=patch)
            key = label if patch else label + "_fixed"
            print(key, r["test"], r["classical"], r["hybrid"], r["verdict"], flush=True)
            result[key] = r
    for label in ("default", "default_fixed"):
        q = envelope(held, dict(alternatives(DEFAULT_FABRIC))[result[label]["classical"]["patch"]])
        print(
            "bound",
            label,
            q["local_floor"],
            float(F(q["quantum_floor"])),
            q["achievable_misses"],
            flush=True,
        )
        result[label]["envelope"] = q
    Path("results/inference.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
