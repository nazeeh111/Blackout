"""Write a compact, independently verifiable set of reference price calculations."""

import argparse
from pathlib import Path

from blackout import Lab
from blackout._io import write


def prices():
    for condition, options in (
        ("ideal", {}),
        ("tv", dict(tv=0.02)),
        ("noise", dict(tv=0.05)),
        ("restricted", dict(allowed=[(2,)])),
    ):
        lab = Lab.empty(1, source="one-qubit", budget=2000, batch=2000, **options)
        item = lab.power(lab.compare({"X0": 0.4, "Z0": 0.6}), gain=0.2)
        lab.verify(item)
        yield condition, item.dump()
    for eta in (0.01, 0.02, 0.04):
        # Only the first fixed rule is used. Its size is alpha / 4.
        lab = Lab.empty(3, source="three-qubit", alpha=0.1, batch=1_000_000, budget=1_000_000)
        reference = {"X0 X1": 0.5, "Z0 Z1": -0.5, "Y0 Y1 Z2": eta}
        item = lab.power(lab.compare(reference, anchors=()), gain=eta / 2)
        lab.verify(item)
        yield str(eta), item.dump()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    write(parser.parse_args().out, dict(prices()))
