"""Local, non-executing readers for archived measurement data.

The example records contain derived parity totals, not individual raw shots.
No network or device is accessed on loading any dataset.
"""

from __future__ import annotations

import csv
import json
import math
from importlib.resources import files

from ._io import label, whole
from .evidence import Archive, Block
from .geometry import Setting

# Nominal analyser frame in Pal et al.; the hardware CSV rounds to six
# decimal places. In menu mode the angles are just four control labels.
IBM_MENU = ((0.0, math.pi / 2), (math.pi / 4, -math.pi / 4))


def _asset(name):
    return json.loads(
        files("blackout").joinpath("fixtures/" + name + ".json").read_text(encoding="utf8")
    )


def ibm(device="fez", schedule="roundrobin", *, repeats=6, model="menu", bias_bound=0.0, alpha=0.05):
    """Pal et al. Replays use one fixed device and acquisition schedule.

    'menu' never invents a new detector. 'planar' is a conditional
    projection assuming a stable two-qubit state and calibrated spin axes.
    """
    if device not in ("fez", "torino") or schedule not in ("roundrobin", "blocked_static"):
        raise ValueError("Use fez or torino, roundrobin or blocked_static")
    whole(repeats, "repeats", 1, 6)
    if model not in ("menu", "planar"):
        raise ValueError("Expected menu or planar")
    record = _asset("ibm")
    data = record["series"][device + "_" + schedule]
    src = "ibm-" + device + "-" + schedule + "-" + data["git_blob"][:10]
    counts = data["equal_by_repeat_and_setting"]
    size = record["shots_per_setting_repeat"]
    seq = [(i, j) for i in range(repeats) for j in range(4)]
    if schedule == "blocked_static":
        seq.sort(key=lambda v: v[1])
    out = []
    for i, j in seq:
        plus = counts[i][j]
        a, b = divmod(j, 2)
        out.append(
            Block(
                src,
                f"rep-{i}-setting-{j}",
                Setting(size, IBM_MENU[0][a], IBM_MENU[1][b]),
                (plus, size - plus),
                bias_bound=bias_bound,
            )
        )
    return Archive(src, "archive", tuple(out), IBM_MENU if model == "menu" else None, alpha)


def zurich(alpha=0.05):
    """Sixteen published cell totals, no chronological trial information.

    Only a finite control menu is exposed. Angles are identifiers.
    """
    meta = _asset("zurich")
    name = "zurich-thesis-table-5.5"
    settings = ((0.0, 1.0), (0.0, 1.0))
    blocks = tuple(
        Block(name, f"setting-{j}", Setting(sum(row), float(j // 2), float(j % 2)), tuple(row))
        for j, row in enumerate(meta["counts"])
    )
    return Archive(name, "archive", blocks, settings, alpha)


def counts_csv(file, *, source, provenance="external-unverified", menu=None, alpha=0.05):
    """Read an open CSV stream. Require every per-block accounting field."""
    reader = csv.DictReader(file)
    fields = "source,job,mode,left,right,shots,n00,n01,n10,n11,lost,sensitivity,bias_bound,calibration_shots".split(
        ","
    )
    if reader.fieldnames != fields:
        raise ValueError("Expected CSV header " + ",".join(fields))
    blocks = []
    for i, r in enumerate(reader, 2):
        if None in r or None in r.values() or r["source"] != source:
            raise ValueError(f"Bad row or source at line {i}")
        blocks.append(
            Block(
                label(r["source"]),
                r["job"],
                Setting(int(r["shots"]), float(r["left"]), float(r["right"]), r["mode"]),
                tuple(int(r["n" + k]) for k in ("00", "01", "10", "11")),
                int(r["lost"]),
                float(r["sensitivity"]),
                float(r["bias_bound"]),
                int(r["calibration_shots"]),
            )
        )
    return Archive(source, provenance, tuple(blocks), menu, alpha)


def ibm_parities(device="fez", schedule="roundrobin", *, repeats=6, bias_bound=0.0):
    """Conditional Pauli interpretation of nominally orthogonal controls.

    The right frame turns by +pi/4. The negative-angle reading is minus
    X in that frame. Reverse its sign without changing the number of shots.
    Prepend RY(-pi/4) on wire 1 to frame-relative exported circuits. The
    log contains no single-site or YY measurements. For an analysis without
    this orthogonal calibration assumption use ibm(..., model="menu").
    """
    from .parity import Parities, ParityLog

    archive = ibm(device, schedule, repeats=repeats)
    rows = []
    for block in archive.blocks:
        a = IBM_MENU[0].index(block.setting.left)
        b = IBM_MENU[1].index(block.setting.right)
        plus, minus = block.counts if not b else reversed(block.counts)
        rows.append(Parities(block.job, "ZX"[a] + "0 " + "ZX"[b] + "1", plus, minus))
    return ParityLog(archive.source + "-nominal", 2, tuple(rows), "archive", bias_bound=bias_bound)


def bell_sessions():
    """List independent source identifiers, with device, qubit pair and basis labels."""
    return {
        key: dict(device=data["device"], pair=tuple(data["pair"]), bases=tuple(data["equal"]))
        for key, data in _asset("bell")["sessions"].items()
    }


def bell(session, *, bases=("ZZ", "YY"), repeats=(0,), bias_bound=0.0):
    """A parity-only Pauli log. Never infer single-site observations."""
    from .parity import Parities, ParityLog

    data = _asset("bell")
    example = data["sessions"].get(session)
    if example is None:
        raise ValueError("Unknown session. See bell_sessions().")
    if isinstance(bases, str):
        bases = (bases,)
    repeats = tuple(repeats)
    rows = []
    for key in bases:
        if key not in example["equal"]:
            raise ValueError(f"{key} was not measured for this session")
        a, b = key
        for j in repeats:
            whole(j, "repeat", 0, 4)
            plus = example["equal"][key][j]
            rows.append(Parities(f"{session}-{key}-{j}", f"{a}0 {b}1", plus, data["shots"] - plus))
    if not rows:
        raise ValueError("Select at least one reading")
    return ParityLog(session, 2, tuple(rows), "archive", bias_bound=bias_bound)
