"""Validate all active setting pairs through gate application as well as closed form."""

import json
from pathlib import Path

from blackout.game import distribution
from blackout.hardware import audit, plan, simulate, statevector, zurich
from blackout.solver import dot


def main():
    root = Path("results")
    archive = zurich(json.loads(Path("data/zurich.json").read_text()))
    print(archive, flush=True)
    result = {"historic": archive, "local": []}
    for name in ("launch", "cold", "hot", "loop"):
        cert = json.loads((root / (name + ".witness.json")).read_text())
        p = plan(cert)
        n = len(p["matrix"])
        diff = max(
            abs(x - y)
            for c in p["circuits"]
            for i, j in [c["input"]]
            for x, y in zip(
                statevector(*c["angles"]), distribution(float(dot(p["axes"][i], p["axes"][n + j])))
            )
        )
        tests = []
        for v, e in ((1, 0), (0.97, 0.01), (0.80, 0.03), (0.0, 0.0)):
            shots = simulate(p, visibility=v, readout=e)
            stats = audit(p, shots)
            tests.append({"counts": shots, "report": stats})
        result["local"].append(
            {"name": name, "max_gate_error": diff, "shots_per_setting": p["shots"], "tests": tests}
        )
    (root / "hardware.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
