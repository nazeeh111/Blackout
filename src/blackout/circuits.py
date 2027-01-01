"""Small gate IR shared by compilation, execution and SDK adapters.

Physical qubit 0 is the first wire. Sparse words use e.g. 'Z0 X4'. The
QASM suffixes do not prepare a new state. Prepend the source preparation or
append the suffix to an existing circuit. Export makes no remote calls.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ._io import real, whole, write
from .geometry import Setting

Word = tuple[int, int]
IDENTITY = (0, 0)
AXIS = {"X": (1, 0), "Y": (1, 1), "Z": (0, 1)}


def parse(word, n):
    if not isinstance(word, str):
        raise ValueError("Use a sparse word such as X0 Z2")
    # Don't retain arbitrarily long inputs in a process-wide cache.
    if n <= 4096 and len(word) <= 256:
        return _short_word(word, n)
    return _parse(word, n)


@lru_cache(maxsize=4096)
def _short_word(word, n):
    return _parse(word, n)


def _parse(word, n):
    if word == "I":
        return IDENTITY
    if not word.strip():
        raise ValueError("Use I for identity")
    x = z = 0
    for token in word.split():
        if not re.fullmatch("[XYZ](0|[1-9][0-9]{0,5})", token):
            raise ValueError("Bad Pauli token: " + token[:40])
        i = int(token[1:])
        if i >= n or ((x | z) >> i) & 1:
            raise ValueError("Repeated or out-of-range wire")
        a, b = AXIS[token[0]]
        x |= a << i
        z |= b << i
    return x, z


def locals_of(p):
    x, z = p
    mask = x | z
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1, ("Y" if z & bit else "X") if x & bit else "Z"
        mask ^= bit


def word_name(p):
    return " ".join(k + str(i) for i, k in locals_of(p)) or "I"


def product_i(p, q):
    """None for commuting words, else return i P Q as a sign and Hermitian word."""
    x, z = p
    a, b = q
    if ((x & b).bit_count() + (z & a).bit_count()) % 2 == 0:
        return None
    u, v = x ^ a, z ^ b
    exponent = (
        1 + (x & z).bit_count() + (a & b).bit_count() - (u & v).bit_count() + 2 * (z & a).bit_count()
    )
    return (1.0 if exponent % 4 == 0 else -1.0), (u, v)


@dataclass(frozen=True)
class Gate:
    name: str
    wires: tuple[int, ...]
    word: Word = IDENTITY
    index: int = -1
    angle: float = 0.0


def clifford(g, p):
    x, z = p
    if g.name in ("x", "y", "z"):
        wire = g.wires[0]
        a, b = AXIS[g.name.upper()]
        odd = ((x >> wire) & b) ^ ((z >> wire) & a)
        return (-1.0 if odd else 1.0), (x, z)
    if g.name == "h":
        bit = 1 << g.wires[0]
        flip = (x ^ z) & bit
        return (-1.0 if (x & z & bit) else 1.0), (x ^ flip, z ^ flip)
    if g.name == "cx":
        i, j = g.wires
        a, b, c, d = (x >> i) & 1, (z >> i) & 1, (x >> j) & 1, (z >> j) & 1
        return (-1.0 if a and d and b == c else 1.0), (x ^ (a << j), z ^ (d << i))
    raise ValueError("Not a Clifford primitive")


def _number(v):
    # OpenQASM 2 requires the angle token to be a valid real literal.
    s = format(float(v), ".17g")
    if "e" in s:
        stem, e = s.split("e")
        return (stem if "." in stem else stem + ".0") + "e" + e
    return s if "." in s else s + ".0"


class Circuit:
    """An executable circuit with named, optionally tied rotation angles."""

    def __init__(self, wires):
        self.wires = whole(wires, "wires", 1, 65536)
        self._gates = []
        self._names = []
        self._indices = {}

    @property
    def names(self):
        return tuple(self._names)

    @property
    def gates(self):
        return tuple(self._gates)

    def _wire(self, i):
        return whole(i, "wire", 0, self.wires - 1)

    def rot(self, word, angle):
        p = parse(word, self.wires)
        if p == IDENTITY:
            raise ValueError("Cannot rotate the identity")
        idx = -1
        if isinstance(angle, str):
            if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9.\[\]-]{0,94}", angle):
                raise ValueError("Invalid parameter name")
            if angle not in self._indices:
                self._indices[angle] = len(self._names)
                self._names.append(angle)
            idx = self._indices[angle]
            angle = 0.0
        value = real(angle, "rotation", -1e5, 1e5)
        self._gates.append(Gate("rot", tuple(i for i, _ in locals_of(p)), p, idx, value))
        return self

    def rx(self, i, angle):
        return self.rot(f"X{self._wire(i)}", angle)

    def ry(self, i, angle):
        return self.rot(f"Y{self._wire(i)}", angle)

    def rz(self, i, angle):
        return self.rot(f"Z{self._wire(i)}", angle)

    def zz(self, i, j, angle):
        return self.rot(f"Z{self._wire(i)} Z{self._wire(j)}", angle)

    def x(self, i):
        self._gates.append(Gate("x", (self._wire(i),)))
        return self

    def y(self, i):
        self._gates.append(Gate("y", (self._wire(i),)))
        return self

    def z(self, i):
        self._gates.append(Gate("z", (self._wire(i),)))
        return self

    def h(self, i):
        self._gates.append(Gate("h", (self._wire(i),)))
        return self

    def cx(self, i, j):
        if i == j:
            raise ValueError("CX needs distinct wires")
        self._gates.append(Gate("cx", (self._wire(i), self._wire(j))))
        return self

    def cz(self, i, j):
        if i == j:
            raise ValueError("CZ needs distinct wires")
        self._wire(i)
        return self.h(j).cx(i, j).h(j)

    def parameters(self, values=None):
        if isinstance(values, dict):
            if set(values) != set(self._names):
                raise ValueError("Need exactly the named parameters")
            values = [values[k] for k in self._names]
        a = np.asarray([] if values is None else values, dtype=float)
        if a.shape != (len(self._names),) or not np.all(np.isfinite(a)) or np.any(np.abs(a) > 1e5):
            raise ValueError(f"Expected {len(self._names)} finite bounded parameters")
        return a

    def bound(self, values=None):
        theta = self.parameters(values)
        out = Circuit(self.wires)
        for g in self._gates:
            if g.index < 0:
                out._gates.append(g)
            else:
                out._gates.append(Gate("rot", g.wires, g.word, -1, float(theta[g.index])))
        return out

    def serialize(self):
        ops = []
        for g in self._gates:
            if g.name == "rot":
                ops.append(
                    ["rot", word_name(g.word), self._names[g.index] if g.index >= 0 else g.angle]
                )
            else:
                ops.append([g.name, *g.wires])
        return {"format": "blackout.circuit/2", "wires": self.wires, "ops": ops}

    @classmethod
    def from_dict(cls, obj):
        from ._io import strict

        strict(obj, ("format", "wires", "ops"))
        if (
            obj["format"] != "blackout.circuit/2"
            or not isinstance(obj["ops"], list)
            or len(obj["ops"]) > 100000
        ):
            raise ValueError("Invalid circuit")
        result = cls(obj["wires"])
        for op in obj["ops"]:
            if (
                not isinstance(op, list)
                or not op
                or op[0] not in ("rot", "cx", "h", "x", "y", "z")
                or len(op) != (3 if op[0] in ("rot", "cx") else 2)
            ):
                raise ValueError("Invalid instruction")
            getattr(result, op[0])(*op[1:])
        return result

    def _qasm_ops(self):
        for g in self._gates:
            if g.name in ("h", "cx", "x", "y", "z"):
                yield g.name + " " + ",".join(f"q[{i}]" for i in g.wires) + ";"
                continue
            angle = _number(g.angle)
            terms = list(locals_of(g.word))
            if len(terms) == 1:
                i, p = terms[0]
                yield f"r{p.lower()}({angle}) q[{i}];"
                continue
            # Rotate into Z, accumulate parity, rotate, then uncompute.
            for wire, k in terms:
                if k == "Y":
                    yield f"sdg q[{wire}];"
                if k != "Z":
                    yield f"h q[{wire}];"
            target = terms[-1][0]
            for wire, _ in terms[:-1]:
                yield f"cx q[{wire}],q[{target}];"
            yield f"rz({angle}) q[{target}];"
            for wire, _ in reversed(terms[:-1]):
                yield f"cx q[{wire}],q[{target}];"
            for wire, k in reversed(terms):
                if k != "Z":
                    yield f"h q[{wire}];"
                if k == "Y":
                    yield f"s q[{wire}];"

    def qasm(self, values=None, *, measure=True):
        ops = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{self.wires}];"]
        if measure:
            ops.append(f"creg c[{self.wires}];")
        ops.extend(self.bound(values)._qasm_ops())
        if measure:
            ops.append("measure q -> c;")
        return "\n".join(ops) + "\n"

    def qiskit(self, values=None, *, measure=False):
        from .integrations import to_qiskit

        return to_qiskit(self, values, measure=measure)

    def pennylane(self, values=None):
        from .integrations import apply_pennylane

        return apply_pennylane(self, values)

    def compile(self, observables, **options):
        from .propagation import Compiled

        return Compiled(self, observables, **options)


def analyser(setting: Setting):
    out = Circuit(2).ry(0, -setting.left).ry(1, -setting.right)
    if setting.mode == "bell":
        out.cx(0, 1).h(0)
    return out


def measurement(basis):
    """Measurement suffix, using X, Y, Z codes 0, 1, 2."""
    out = Circuit(len(basis))
    for i, k in enumerate(basis):
        if k in ("X", 0):
            out.ry(i, -math.pi / 2)
        elif k in ("Y", 1):
            out.rx(i, math.pi / 2)
        elif k not in ("Z", 2):
            raise ValueError("Unknown basis")
    return out


def export_policy(policy, path, status, digest):
    root = Path(path)
    root.mkdir(parents=True, exist_ok=False)
    summary = {
        "format": "blackout.deployment/2",
        "status": status,
        "evidence": digest,
        "requires_shared_sign": not policy.local,
        "wire_order": "q0 on each side",
        "preparation": "none, compose each suffix after local delivery",
        "decode": "constant if specified, else sign times shared fair sign times (-1)^bit",
    }
    for name in ("left", "right"):
        instructions = []
        for i, act in enumerate(policy.controller(name)):
            if act.angle is None:
                instructions.append({"constant": act.sign})
            else:
                file = f"{name}-{i}.qasm"
                (root / file).write_text(Circuit(1).ry(0, -act.angle).qasm(), encoding="utf-8")
                instructions.append(dict(file=file, sign=act.sign, angle=act.angle))
        write(root / (name + ".json"), instructions)
    write(root / "manifest.json", summary)
    return root
