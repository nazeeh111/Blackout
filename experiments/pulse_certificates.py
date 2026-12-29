"""Supply upper certificates for each unrestricted complement used by the clock controls."""

import json
from pathlib import Path

from blackout.pulses import ALL, FIRST, GROUPS
from blackout.solver import certify
from blackout.timegraph import RULE


def main():
    m = json.loads(Path("results/pulses.json").read_text())["matrix"]
    out = {}
    for side, h in enumerate((m, list(zip(*m)))):
        for key, group in enumerate((*GROUPS, FIRST)):
            sub = [h[i] for i in sorted(ALL - group)]
            out[f"{side}.{key}"] = certify(sub)
    Path("results/pulse-duals.json").write_text(json.dumps(out, indent=2) + "\n")
    Path("results/clock.witness.json").write_text(json.dumps(certify(RULE), indent=2) + "\n")


if __name__ == "__main__":
    main()
