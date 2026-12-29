"""Generate the released counterfactuals and out-of-search tests."""

import json
from pathlib import Path

from blackout.discovery import breed, test_rule
from blackout.solver import certify

out = Path("results")
out.mkdir(exist_ok=True)


def save(name, d):
    (out / name).write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    results, pair = breed(rounds=46, batch=140)
    print(results, flush=True)
    save("switch.json", results)
    for name, item in zip(("cold", "hot"), pair):
        save(name + ".witness.json", item)
    for name, m in [("launch", [[1, 1], [1, -1]]), ("loop", [[1, 1, 0], [0, 1, 1], [-1, 0, 1]])]:
        save(name + ".witness.json", certify(m))
    test = test_rule(count=320)
    print({k: v for k, v in test.items() if k != "cases"}, flush=True)
    save("heldout.json", test)
