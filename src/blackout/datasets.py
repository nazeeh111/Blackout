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
from .forte import forte as forte
from .geometry import Setting
from .syndrome import phoenix as phoenix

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


def phoenix_pair(path, *, bias_bound=0.0, calibration_shots=0):
    """Read only the nine published two-wire correlations. No synthetic bits."""
    import hashlib
    from pathlib import Path

    from .parity import Parities, ParityLog

    p = Path(path)
    if p.stat().st_size > 10000:
        raise ValueError("Unexpected pair summary size")
    data = p.read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "f11116250df54bfec8dde2e26564b134678c4976b6ee7041447d73fd38535c91"
    ):
        raise ValueError("Unknown Phoenix pair file")
    doc = json.loads(data)
    n = doc["shots_per_circuit"]
    if n != 4096 or doc["backend"] != "ibm_phoenix" or doc["mode"] != "hardware":
        raise ValueError("Expected full archived pair calibration")
    source = "ibm_phoenix-dbl92nl8mdtc73d5mqmg"
    rows = []
    for a in "XYZ":
        for b in "XYZ":
            k = n * (1 + doc["correlators"][a + b]) / 2
            if not k.is_integer():
                raise ValueError("Rounded summary cannot recover parity")
            rows.append(Parities(source + "-" + a + b, f"{a}0 {b}1", int(k), n - int(k)))
    return ParityLog(
        source,
        2,
        rows,
        provenance="archive",
        bias_bound=bias_bound,
        calibration_shots=calibration_shots,
    )


_TOMOGRAPHY = {
    "e78d636544cbe0c840b42c18debcf76d3b575fe4be9503d433b1695676635909": (
        "kingston",
        "dbh7rtpt9uhs73c9m0tg",
        "bloch_",
    ),
    "8112521b03fc1c5b0b808d7d169241eb480777f403fbf8810e439dea08a4f557": (
        "phoenix",
        "dbkcbo9kdqps73926160",
        "expect_",
    ),
}


def tomography(path, *, alpha=0.05, bias=0.0, predictive=False):
    """Taylor's two fixed-shot, live-correction teleportation tomography jobs.

    Match the original public bytes before converting signed averages to
    counts. For other experiments use ProcessLog.from_counts or from_logs.
    """
    import hashlib
    import io
    from pathlib import Path

    from .process import ProcessLog

    with Path(path).open("rb") as handle:
        raw = handle.read(1810)
    key = hashlib.sha256(raw).hexdigest()
    if key not in _TOMOGRAPHY:
        raise ValueError("Expected an unchanged Kingston CSV or Phoenix JSON tomography record")
    backend, job, prefix = _TOMOGRAPHY[key]
    labels = {"|0>": "Z0", "|1>": "Z1", "|+>": "X0", "|->": "X1", "|+i>": "Y0", "|-i>": "Y1"}
    tolerance = 0.000050001 if backend == "kingston" else 1e-12
    if backend == "kingston":
        rows = csv.DictReader(io.StringIO(raw.decode("ascii")))
    else:
        doc = json.loads(raw)
        if doc["shots_per_basis"] != 1024:
            raise ValueError("Unexpected shot count")
        rows = doc["rows"]
    counts = {}
    for row in rows:
        name = labels[row["state"]]
        if name in counts:
            raise ValueError("Repeated tomography input")
        counts[name] = {}
        for a in "XYZ":
            mean = float(row[prefix + a.lower()])
            k = round(512 * (1 + mean))
            if not 0 <= k <= 1024 or abs(k / 512 - 1 - mean) > tolerance:
                raise ValueError("Cannot reconstruct counts")
            counts[name][a] = {"0": k, "1": 1024 - k}
        if abs(counts[name][name[0]][name[1]] / 1024 - float(row["fidelity"])) > tolerance:
            raise ValueError("Inconsistent preparation fidelity")
    if len(counts) != 6:
        raise ValueError("Missing tomography inputs")
    return ProcessLog.from_counts(
        counts, source=f"ibm-{backend}-{job}", alpha=alpha, bias=bias, predictive=predictive
    )
