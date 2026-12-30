"""Run locally on a lawfully obtained numeric PennyLane HDF5 archive.

    python examples/kolkata.py learning-dynamics-incoherently.h5 --out results/kolkata

This reader opens the input states, settings and bits. The output reports
a separate test on the same two preparations. No target gates are read.
"""

import argparse
from pathlib import Path

from blackout.cli import main

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    main(["learn", "--kolkata", str(args.archive), "--out", str(args.out)])
