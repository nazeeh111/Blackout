"""Build the reproducible chronological partner of each delayed replay."""

import argparse
import json
from pathlib import Path

from blackout.trace import DAY, azure, prepare

from .splitwise import build


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("functions", type=Path)
    p.add_argument("code", type=Path)
    p.add_argument("conversation", type=Path)
    args = p.parse_args()
    for name, source in [
        ("llm", lambda: build([args.code, args.conversation], include_pairs=True)),
        (
            "azure",
            lambda: prepare(azure(args.functions), blocks=14, span_ms=14 * DAY, include_pairs=True),
        ),
    ]:
        d = source()
        rows = d.pop("pairs")
        target = Path("data") / (name + "-windows.json")
        stored = json.loads(target.read_text())
        if json.loads(json.dumps(d)) != {k: stored[k] for k in d}:
            raise ValueError("The original replay would change. Check the source and parameters.")
        out = Path("data") / (name + "-pairs.json")
        text = json.dumps(rows, separators=(",", ":")) + "\n"
        if out.exists() and out.read_text() != text:
            raise ValueError("pair sequence differs, retain the original until reviewed")
        if not out.exists():
            out.write_text(text)
        print(name, len(rows), "simultaneous bookings", out, flush=True)


if __name__ == "__main__":
    main()
