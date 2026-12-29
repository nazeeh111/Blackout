"""Check JS-generated integer proofs in Python, independent of the trainer."""

import json
import os
import subprocess

from verify import require, unique, verify


def main():
    stream = subprocess.check_output([os.environ.get("NODE", "node"), "tools/exports.cjs"])
    r = json.loads(stream, object_pairs_hook=unique)
    n = r["contexts"]
    boundary = r["small"]
    huge = 0
    for i, cert in enumerate(r["proofs"]):
        result = verify(cert)
        if i >= boundary:
            require(result["advantage"], "missing gain on a boundary fixture")
        huge += int(any(abs(p) > 2**53 for a in cert["axes"] for p in a))
    require(
        n >= 16 and boundary - n == 96 and len(r["proofs"]) - boundary == 37 and huge > 0,
        "coverage changed",
    )
    print(
        f"Browser exports: {n} trace contexts, 96 edited worlds, 37 near thresholds, {huge} with large integers."
    )


if __name__ == "__main__":
    main()
