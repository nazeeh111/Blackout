"""Common last-settled-class observation and exhaustive one-pair certificates."""

import json
from pathlib import Path

from blackout.dispatch import Device
from blackout.noise import selective
from blackout.recency import recency


def main():
    out = {}
    for ds in ("llm", "azure"):
        data = json.loads(Path("data/" + ds + "-windows.json").read_text())
        data["pairs"] = json.loads(Path("data/" + ds + "-pairs.json").read_text())
        for patch in [False, True]:
            key = ds + ("_swapped" if patch else "_fixed")
            dev = Device(price=0.0002, offer_price=0.0002)
            r = recency(data, dev, allow_patch=patch, proofs=True)
            out[key] = r
            c = r["capacity"]
            from fractions import Fraction as F

            print(
                key,
                r["patch"],
                r["policy"],
                r["local"],
                r["hybrid"],
                c["local"],
                float(F(c["ideal_floor"])),
                float(F(c["noisy_floor"])),
                c["max_net"],
                flush=True,
            )
    Path("results/recency.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")
    demo = selective([[4, 4, 1], [4, -4, 0], [0, 0, 60]], "9/10")
    Path("results/selective.json").write_text(json.dumps(demo, indent=2) + "\n")


if __name__ == "__main__":
    main()
