"""Run delay-aware online controls from released chronological paired rows."""

import json
from pathlib import Path

from blackout.online import online


def main():
    cases = {}
    for name in ("llm", "azure"):
        base = Path("data")
        trace = json.loads((base / (name + "-windows.json")).read_text())
        trace["pairs"] = json.loads((base / (name + "-pairs.json")).read_text())
        for label, enabled in [("fixed", False), ("swapped", True)]:
            r = online(trace, allow_patch=enabled)
            cases[name + "_" + label] = r
            print(
                name,
                label,
                "misses",
                r["frozen"],
                r["misses"],
                "cap",
                r["guarantee"],
                "best",
                min(v["loss"] for v in r["arms"].values()),
                flush=True,
            )
    Path("results/online.json").write_text(json.dumps(cases, indent=2) + "\n")


if __name__ == "__main__":
    main()
