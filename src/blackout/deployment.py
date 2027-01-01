"""Reconstruct deployment metadata and executable suffixes before composition."""

from __future__ import annotations

from pathlib import Path

from ._io import fingerprint, read, strict
from .audit import check
from .circuits import Circuit
from .evidence import Archive
from .experiment import Question
from .policy import Policy, Task
from .propagation import Change
from .training import Update


def _same(x, y, why):
    if fingerprint(x) != fingerprint(y):
        raise ValueError(why)


def _expected(folder, name, files):
    path = folder / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 64_000_000:
        raise ValueError(f"Missing, linked or oversized deployment file {name}")
    files.add(name)
    return path


def _gates(folder, name, circuit, files, measure=True):
    actual = _expected(folder, name, files).read_text(encoding="utf8")
    if actual != circuit.qasm(measure=measure):
        raise ValueError(f"Gate mismatch in {name}")


def _question(proof, change, wires):
    q = proof["question"]
    expected = Question.make(change, wires, q["anchors"], q["margin"])
    # Controller compilation uses the same canonical trigonometric gate
    # semantics as the trainer. The interval is independently checked.
    _same(q, vars(expected), "The stored comparison belongs to another update")


def _circuit(root, proof, files):
    choice = read(_expected(root, "selection.json", files))
    strict(choice, "source selected ledger observables preparation".split())
    change = Update.load(_expected(root, "update.json", files))
    picked = "candidate" if proof["status"] == "better" else "reference"
    if (
        choice["selected"] != picked
        or choice["source"] != change.source
        or proof["source"] != change.source
        or choice["ledger"] != proof["ledger"]
    ):
        raise ValueError("Selection, source or evidence mismatch")
    _same(choice["observables"], change.observables, "Loss function changed")
    n = proof["proof"]["wires"]
    _question(proof, change.for_source(change.source, n), n)
    _gates(root, "circuit.qasm", Circuit.from_dict(getattr(change, picked)), files, measure=False)
    return dict(selected=picked, wires=n)


def _policy(root, proof, files):
    row = read(_expected(root, "training.json", files))
    strict(
        row,
        "task source source_wires reference candidate classical robust_ceiling adverse_moments".split(),
    )
    manifest = read(_expected(root, "manifest.json", files))
    strict(
        manifest, "format status evidence requires_shared_sign wire_order preparation decode".split()
    )
    if (
        manifest["format"] != "blackout.deployment/2"
        or manifest["evidence"] != proof["ledger"]
        or row["source"] != proof["source"]
    ):
        raise ValueError("Wrong deployment or source")
    task = Task(row["task"])
    if str(task.classical()[0]) != row["classical"]:
        raise ValueError("Wrong classical optimum")
    current = Policy.from_dict(row["reference"])
    rival = Policy.from_dict(row["candidate"])
    a, b = row["source_wires"]
    n = proof["proof"]["wires"]
    if not (type(a) is type(b) is int and 0 <= a < n and 0 <= b < n and a != b):
        raise ValueError("Invalid source pair")
    view = Archive(row["source"], "external-unverified")
    delta = task.compile(rival, view) - task.compile(current, view)
    words = tuple(f"{u}{a} {v}{b}" for u in "ZX" for v in "ZX")
    _question(proof, Change(delta.offset, words, delta.coef), n)
    accept = proof["status"] == "better"
    if (manifest["status"] == "accept") != accept:
        raise ValueError("Controller does not implement the checked decision")
    selected = rival if accept else current
    if manifest["requires_shared_sign"] is not (not selected.local):
        raise ValueError("Incorrect shared randomness requirement")
    for side in ("left", "right"):
        desired = []
        for j, act in enumerate(selected.controller(side)):
            if act.angle is None:
                desired.append(dict(constant=act.sign))
            else:
                path = f"{side}-{j}.qasm"
                desired.append(dict(file=path, angle=act.angle, sign=act.sign))
                _gates(root, path, Circuit(1).ry(0, -act.angle), files)
        _same(read(_expected(root, side + ".json", files)), desired, "Local decoding table changed")
    return dict(selected="candidate" if accept else "reference", wires=[a, b])


def verify_deployment(folder, *, lab=None):
    """Verify a Run, LocalFit or channel deployment, including QASM.

    This does not attest lab provenance or repeat the optimizer's search.
    It checks the proposed reference, the measured question, the decision
    and all emitted local decoding tables and gates against one another.
    """
    validate = check if lab is None else lab.verify
    root = Path(folder)
    files = set()
    if (root / "process.json").exists():
        doc = read(_expected(root, "process.json", files))
        report = validate(doc)
        if report.get("checked") != "process" or report["decision"] != "better":
            raise ValueError("Channel improvement is unresolved")
        _same(
            read(_expected(root, "channel.json", files)),
            doc["model"],
            "Channel probabilities or gates changed",
        )
        for j, circuit in enumerate(doc["model"]["circuits"]):
            _gates(root, f"branch-{j}.qasm", Circuit.from_dict(circuit), files, measure=False)
        if {p.name for p in root.iterdir() if not p.name.startswith(".")} != files:
            raise ValueError("Unexpected channel files")
        return dict(**report, selected=doc["family"], wires=1, checked_files=len(files))
    if (root / "syndrome.json").exists():
        from .circuits import measurement

        doc = read(_expected(root, "syndrome.json", files))
        report = validate(doc)
        if report.get("checked") != "syndrome" or report["decision"] != "better":
            raise ValueError("Syndrome decision is unresolved")
        _same(
            read(_expected(root, "decoder.json", files)), doc["decoder"], "Changed sender or receiver"
        )
        for j, a in enumerate("XYZ"):
            if doc["mix"][j]:
                _gates(root, f"read-{a}.qasm", measurement((j,)), files)
        if {p.name for p in root.iterdir() if not p.name.startswith(".")} != files:
            raise ValueError("Unexpected syndrome files")
        return dict(**report, selected=doc["decoder"]["mode"], checked_files=len(files))
    if (root / "access.json").exists():
        doc = read(_expected(root, "access.json", files))
        report = validate(doc)
        if report.get("checked") != "random access" or report["decision"] == "unresolved":
            raise ValueError("Resource choice is not resolved")
        if report["decision"] == "qubit":
            for j, circuit in enumerate(doc["circuits"]):
                _gates(root, f"query-{j}.qasm", Circuit.from_dict(circuit), files)
        else:
            _same(
                read(_expected(root, "classical.json", files)),
                doc["decision"]["code"],
                "Classical decoder differs",
            )
        if {item.name for item in root.iterdir() if not item.name.startswith(".")} != files:
            raise ValueError("Unexpected access files")
        return dict(**report, selected=report["decision"], checked_files=len(files))
    if (root / "receiver.json").exists():
        doc = read(_expected(root, "receiver.json", files))
        report = validate(doc)
        if report.get("checked") != "receiver" or report["decision"] != "better":
            raise ValueError("Receiver is not certified")
        _gates(root, "readout.qasm", Circuit.from_dict(doc["circuit"]), files)
        if {item.name for item in root.iterdir() if not item.name.startswith(".")} != files:
            raise ValueError("Unexpected receiver files")
        return dict(**report, selected="candidate", checked_files=len(files))
    proof = read(_expected(root, "comparison.json", files))
    report = validate(proof)
    if proof["format"] != "blackout.comparison/2":
        raise ValueError("Expected a Pauli comparison")
    answer = (_circuit if (root / "selection.json").exists() else _policy)(root, proof, files)
    extra = {item.name for item in root.iterdir() if not item.name.startswith(".")} - files
    if extra:
        raise ValueError("Unexpected deployment files")
    return dict(**report, **answer, checked_files=len(files))
