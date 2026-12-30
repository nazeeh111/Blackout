"""Verify four upstream Git blobs, exporting derived parity totals only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

REVISION = "9a9f0f62118006b32767882374d22331c58180e8"
PINS = {
    "bell_counts_ibm_fez_psi_minus.csv": (
        "8dd900a379b89fbd39a810cb5dc4a74775e98a6b",
        "ibm_fez",
        "psi_minus",
        4,
    ),
    "bell_counts_torino.csv": ("181797735009393b3875d494ad6e512e5518b999", "ibm_torino", "phi_plus", 5),
    "bell_counts_torino_old.csv": (
        "34ba8d01f3dc891f29977e7a0e5f6fbf2eca6243",
        "ibm_torino",
        "phi_plus",
        2,
    ),
    "psi_minus_bell_counts_torino_new.csv": (
        "92689d929d5714f2e1f27fae60afeb385e3ee79a",
        "ibm_torino",
        "psi_minus",
        5,
    ),
}


def derive(root):
    sources = []
    sessions = {}
    for name, (blob, backend, prep, expected) in PINS.items():
        raw = (root / name).read_bytes()
        actual = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if actual != blob:
            raise ValueError(f"Upstream file differs for {name}. Preserve CRLF.")
        records = list(csv.DictReader(raw.decode("utf8").splitlines()))
        groups = {}
        for row in records:
            pair = (int(row["q0"]), int(row["q1"]))
            if row["backend"] != backend or row["bell_state"] != prep or int(row["shots"]) != 2048:
                raise ValueError("Unexpected device, preparation label, or shots")
            basis = row["basis0"] + row["basis1"]
            j = int(row["repeat_id"])
            count = json.loads(row["counts_json"])
            if (
                len(basis) != 2
                or any(x not in "XYZ" for x in basis)
                or set(count) != {"00", "01", "10", "11"}
                or any(type(n) is not int or n < 0 for n in count.values())
                or sum(count.values()) != 2048
                or not 0 <= j < 5
            ):
                raise ValueError("Invalid measurement")
            group = groups.setdefault(pair, {}).setdefault(basis, [None] * 5)
            if group[j] is not None:
                raise ValueError("Duplicate record")
            group[j] = count["00"] + count["11"]
        if len(groups) != expected:
            raise ValueError("Unexpected number of sessions")
        for pair, values in groups.items():
            if not {"ZZ", "XX", "YY"} <= values.keys() or any(None in v for v in values.values()):
                raise ValueError("Incomplete source record")
            key = f"{backend[4:]}-{pair[0]}-{pair[1]}-{blob[:6]}"
            if key in sessions:
                raise ValueError("Source alias")
            sessions[key] = dict(file=name, device=backend, pair=pair, prepared=prep, equal=values)
        sources.append(
            dict(file=name, git_blob=blob, sha256=hashlib.sha256(raw).hexdigest(), blocks=len(records))
        )
    return dict(
        source="ramkrip/qubitbellchsh", revision=REVISION, shots=2048, files=sources, sessions=sessions
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("src/blackout/fixtures/bell.json"))
    args = parser.parse_args()
    summary = derive(args.folder)
    text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if args.output.exists():
        if args.output.read_text() != text:
            raise ValueError("Different derived file already exists")
    else:
        with args.output.open("x") as f:
            f.write(text)
    print(
        f"{len(summary['sessions'])} distinct sessions, {sum(f['blocks'] for f in summary['files'])} validated blocks"
    )
