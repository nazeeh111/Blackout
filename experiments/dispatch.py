import json
from dataclasses import replace
from pathlib import Path

from blackout.dispatch import Device, replay


def run(trace):
    d = Device()
    conditions = {
        "default": (d, True),
        "fixed": (d, False),
        "ideal": (Device(visibility=1, readout=0, hold_us=0, supply_hz=10, measure_us=0), True),
        "fixed_ideal": (Device(visibility=1, readout=0, hold_us=0, supply_hz=10, measure_us=0), False),
        "priced": (replace(d, price=0.0002), True),
        "weak": (replace(d, visibility=0.75), True),
        "slow": (replace(d, measure_us=3501), True),
        "zero": (replace(d, supply_hz=0), True),
    }
    for label, (device, allow) in conditions.items():
        report = replay(trace, device, allow_patch=allow, include_plan=label == "default")
        print(
            label, report["test"], report["classical"], report["hybrid"], report["verdict"], flush=True
        )
        if label == "default":
            Path("results/dispatch.json").write_text(json.dumps(report, indent=2) + "\n")
        yield label, {k: v for k, v in report.items() if k not in ("policies", "candidates", "trace")}


if __name__ == "__main__":
    trace = json.loads(Path("data/azure-windows.json").read_text())
    Path("results/sensitivity.json").write_text(json.dumps(dict(run(trace)), indent=2) + "\n")
