#!/usr/bin/env python3
"""Check the literal offline OpenQASM exports against an exact game witness.

This recognizes only Blackout's fixed two-qubit program, without executing
includes or depending on a circuit SDK. Output order is Sol, then Nova.
"""

from __future__ import annotations

import argparse
import json
import re
from fractions import Fraction
from math import cos, isfinite, sin
from pathlib import Path

from verify import require, unique, verify

ROOT = Path(__file__).resolve().parent


def read(p):
    return json.loads(Path(p).read_text(), object_pairs_hook=unique)


def rotation(angle):
    c, s = cos(angle / 2), sin(angle / 2)
    return ((c, -s), (s, c))


def close(x, y, tol=1e-13):
    require(
        type(x) in (int, float) and isfinite(x) and abs(x - y) <= tol, "gate or probability mismatch"
    )


def parse(source):
    """Treat extra instructions, altered readout wiring and includes as failures."""
    commands = [s.strip() for s in source.split(";")]
    require(
        len(commands) == 12
        and commands[:7]
        == [
            "OPENQASM 2.0",
            'include "qelib1.inc"',
            "qreg q[2]",
            "creg c[2]",
            "h q[0]",
            "cx q[0],q[1]",
            "barrier q",
        ]
        and commands[9:] == ["measure q[0] -> c[0]", "measure q[1] -> c[1]", ""],
        "unexpected circuit",
    )
    angles = []
    for bit, text in enumerate(commands[7:9]):
        match = re.fullmatch(r"ry\((-?[0-3]\.[0-9]{17})\) q\[([01])\]", text)
        require(match and match.group(2) == str(bit), "expected one local Y rotation")
        angles.append(float(match.group(1)))
    return angles


def check(witness, plan, files):
    verify(witness)
    mat = witness["matrix"]
    axes = witness["axes"]
    shots = plan["shots"]
    require(
        plan["format"] == "blackout.plan/1" and type(shots) is int and 1 <= shots <= 10**8,
        "unknown plan or budget",
    )
    require(
        plan["bit_order"] == "Sol Nova" and plan["outcomes"] == ["00", "01", "10", "11"], "bit order"
    )
    for k in ("matrix", "axes"):
        require(json.dumps(witness[k]) == json.dumps(plan[k]), "wrong witness")
    expected = {f"n{i}-s{j}": (i, j) for i, row in enumerate(mat) for j, w in enumerate(row) if w}
    require(
        set(files) == set(expected)
        and len(plan["circuits"]) == len(expected)
        and type(plan["total_shots"]) is int
        and plan["total_shots"] == len(expected) * shots,
        "manifest",
    )
    angles = {}
    largest = 0
    for circuit in plan["circuits"]:
        label = circuit["id"]
        require(label in expected, "unknown or duplicate setting")
        i, j = expected.pop(label)
        require(
            circuit["input"] == [i, j]
            and all(type(x) is int for x in circuit["input"])
            and type(circuit["shots"]) is int
            and circuit["shots"] == shots,
            "wrong setting",
        )
        actual = parse(files[label])
        require(len(circuit["angles"]) == 2 and len(circuit["ideal_probabilities"]) == 4, "shape")
        a, b = axes[i], axes[len(mat) + j]
        for bit, index, axis in [(0, i, a), (1, j, b)]:
            radians = actual[bit]
            close(circuit["angles"][bit], -radians)
            # A setting's local command cannot depend on the remote input.
            require(angles.setdefault((bit, index), radians) == radians, "conditional command")
            close(cos(radians), axis[0] / axis[2])
            close(-sin(radians), axis[1] / axis[2])
        left, right = map(rotation, actual)
        corr = Fraction(a[0] * b[0] + a[1] * b[1], a[2] * b[2])
        for z, p in enumerate(circuit["ideal_probabilities"]):
            sol, nova = divmod(z, 2)
            # Two paths through |00> and |11> interfere before squaring.
            amplitude = sum(left[nova][k] * right[sol][k] for k in (0, 1))
            via_gates = amplitude**2 / 2
            born = float((1 + (-1) ** (sol + nova) * corr) / 4)
            close(via_gates, born)
            close(p, born)
            largest = max(largest, abs(via_gates - born))
    return dict(circuits=len(files), shots_per_setting=shots, max_error=largest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("witness", type=Path, nargs="?", default=ROOT / "results/hot.witness.json")
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT / "examples/polarity")
    args = parser.parse_args()
    programs = {p.stem: p.read_text() for p in args.folder.glob("*.qasm")}
    print(check(read(args.witness), read(args.folder / "plan.json"), programs))


if __name__ == "__main__":
    main()
