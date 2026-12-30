"""Import original IBM QPU CSV shot records, checking the project commit and file layout.

No input directory is downloaded. Pass the four unmodified files named in
data/README.md. Only derived second moments and diagnostics are distributed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from math import pi
from pathlib import Path

COMMIT = "9a9f0f62118006b32767882374d22331c58180e8"
PINS = {
    "chsh_counts_ibm_fez_q01_roundrobin_qpu.csv": "66f08ffc73db656b1f66dfa415b7dace6c8f19a2",
    "chsh_counts_ibm_fez_q01_blocked_static_qpu.csv": "f8261218bf3cb80288e155eed4a547ad24a231ef",
    "chsh_counts_ibm_torino_q4041_roundrobin_qpu.csv": "febc4fbcd34e4a16983eafa4a5ccfb72dbc35058",
    "chsh_counts_ibm_torino_q4041_blocked_static_qpu.csv": "9af80c6ac54469d439d502d129ece1a0b1af8ef1",
}
ORDER = ("a0b0", "a0b1", "a1b0", "a1b1")


def read_counts(path, device, schedule):
    data = path.read_bytes()
    ident = hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()
    if PINS.get(path.name) != ident:
        raise ValueError("expected exact published bytes, check commit and preserve CRLF")
    raw = list(csv.DictReader(data.decode("utf8").splitlines()))
    if len(raw) != 24:
        raise ValueError("expected 24 setting blocks")
    result = [[None] * 4 for _ in range(6)]
    for index, row in enumerate(raw):
        rep = int(row["repeat_id"])
        c = ORDER.index(row["context"])
        a, b = divmod(c, 2)
        if (
            (4 * rep + c if schedule == "roundrobin" else 6 * c + rep) != index
            or row["backend"] != "ibm_" + device
            or [int(row["q0"]), int(row["q1"])] != ([0, 1] if device == "fez" else [40, 41])
        ):
            raise ValueError("setting, location or order mismatch")
        if (
            abs(float(row["theta_a"]) - a * pi / 2) > 1e-6
            or abs(float(row["theta_b"]) - (1 - 2 * b) * pi / 4) > 1e-6
        ):
            raise ValueError("unexpected measurement frame")
        actual = json.loads(row["counts_json"])
        if set(actual) != {"00", "01", "10", "11"} or any(
            type(v) is not int or v < 0 for v in actual.values()
        ):
            raise ValueError("unexpected outcomes")
        if sum(actual.values()) != int(row["shots"]) or int(row["shots"]) != 1024:
            raise ValueError("shot count does not reconcile")
        same = actual["00"] + actual["11"]
        if abs((2 * same - 1024) / 1024 - float(row["E"])) > 5.01e-7:
            raise ValueError("recorded correlation disagrees with counts")
        result[rep][c] = actual
    return result


def derive(folder):
    data = {
        "source": "ramkrip/qubitbellchsh",
        "revision": COMMIT,
        "settings": list(ORDER),
        "shots_per_setting_repeat": 1024,
        "series": {},
    }
    for device in ("fez", "torino"):
        pair = "q01" if device == "fez" else "q4041"
        for schedule in ("roundrobin", "blocked_static"):
            name = f"chsh_counts_ibm_{device}_{pair}_{schedule}_qpu.csv"
            raw = read_counts(folder / name, device, schedule)
            # Match counts suffice for this XOR task. We never guess a time
            # bin from the CSV timestamp of a block-scheduled experiment.
            equal = [[r["00"] + r["11"] for r in rep] for rep in raw]
            data["series"][device + "_" + schedule] = {
                "file": name,
                "git_blob": PINS[name],
                "sha256": hashlib.sha256((folder / name).read_bytes()).hexdigest(),
                "equal_by_repeat_and_setting": equal,
            }
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("src/blackout/fixtures/ibm.json"))
    args = p.parse_args()
    out = json.dumps(derive(args.folder), indent=2) + "\n"
    if args.output.exists() and out != args.output.read_text():
        raise ValueError("existing import differs, use a new output")
    if not args.output.exists():
        args.output.write_text(out)
    print("Checked 4 original files, 96 blocks and 98,304 outcomes.")
