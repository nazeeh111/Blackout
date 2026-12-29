"""Translate the two published Azure inference streams into launch windows."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from blackout.trace import prepare


def build(paths, **kw):
    data = []
    for side, path in enumerate(paths):
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = csv.reader(f)
            if next(rows) != ["TIMESTAMP", "ContextTokens", "GeneratedTokens"]:
                raise ValueError("wrong source")
            for ts, inputs, _ in rows:
                # Only time and pre-existing prompt length may be consulted.
                t = datetime.fromisoformat(ts) - datetime(2000, 1, 1)
                data.append(
                    ((t.days * 86400 + t.seconds) * 1000000 + t.microseconds, side, int(inputs))
                )
    frame = kw.get("frame_ms", 100)
    start = min(t for t, _, _ in data)
    end = max(t for t, _, _ in data)
    window = frame * 1000
    n = (end - start) // window + 1
    cut = start + ((n + 1) // 2) * window
    # Prefix tertiles, not quantiles of the complete distribution.
    thresholds = []
    for d in range(2):
        xs = sorted(x for t, s, x in data if s == d and t < cut)
        thresholds.append((xs[len(xs) // 3], xs[2 * len(xs) // 3]))
    events = ((t - start, s, int(x > thresholds[s][0]) + int(x > thresholds[s][1])) for t, s, x in data)
    result = prepare(events, blocks=14, **kw)
    result["source"] = (
        "Azure LLM inference trace 2023, Code and Conversation. Adapted counts. CC BY 4.0."
    )
    result["token_thresholds"] = thresholds
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("code", type=Path)
    p.add_argument("conversation", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("data/llm-windows.json"))
    a = p.parse_args()
    r = build([a.code, a.conversation])
    print({k: v for k, v in r.items() if k != "blocks"})
    a.output.write_text(json.dumps(r, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
