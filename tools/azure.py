"""Build a compact, redistributable trace from the licensed original file."""

import argparse
import json
from pathlib import Path

from blackout.trace import DAY, azure, prepare


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("data/azure-windows.json"))
    args = p.parse_args()
    report = prepare(azure(args.input), blocks=14, span_ms=14 * DAY)
    report["source"] = (
        "Microsoft Azure Functions Invocation Trace 2021. Derived launch windows. CC BY 4.0."
    )
    print({k: v for k, v in report.items() if k != "blocks"})
    print("paired", sum(w for block in report["blocks"] for _, i, j, w in block if max(i, j) < 6))
    args.output.write_text(json.dumps(report, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
