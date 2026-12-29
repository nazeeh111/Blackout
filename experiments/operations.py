"""Retest chronological separation, paying for unused reservations and storage."""

import json
from dataclasses import replace
from pathlib import Path

from blackout.dispatch import Device, replay


def main():
    results = {}
    for name, path in [
        ("functions", "data/azure-windows.json"),
        ("inference", "data/llm-windows.json"),
    ]:
        data = json.loads(Path(path).read_text())
        d = Device()
        results[name] = {}
        for key, device, guard, patch in [
            ("settled", d, 1, True),
            ("settled_fixed", d, 1, False),
            ("fees", replace(d, offer_price=0.0002), 0, False),
            ("long_hold", replace(d, hold_us=100_000), 0, False),
        ]:
            r = replay(data, device, allow_patch=patch, guard_blocks=guard)
            print(name, key, r["classical"], r["hybrid"], r["verdict"], flush=True)
            results[name][key] = {k: v for k, v in r.items() if k not in ("candidates", "trace")}
    Path("results/operations.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
