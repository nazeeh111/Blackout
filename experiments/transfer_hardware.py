"""Lock a local wiring on the ideal CHSH geometry. Then replay four historic averages."""

import json
from pathlib import Path

from blackout.calibration import evaluate, train_wiring


def main():
    scenarios = json.loads(Path("results/contrarian.json").read_text())
    results = {}
    for name in ["ideal", "dense"]:
        h = scenarios[name]
        w = train_wiring(h["matrix"], h["learned"]["times"])
        results[name] = {"wiring": w}
    raw = json.loads(Path("data/zurich.json").read_text())
    for name, item in results.items():
        row = scenarios[name]
        item["projection"] = evaluate(row["matrix"], item["wiring"], raw)
        print(name, row["classical"], item["projection"]["empirical_projection"])
    Path("results/transfer-hardware.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
