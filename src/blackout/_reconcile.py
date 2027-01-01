"""Match a checked claim to a researcher's private archive and job history."""

from __future__ import annotations

from copy import copy

from ._io import fingerprint, whole
from ._register import Register, moment_space
from .audit import check
from .experiment import Batch, Question


def _observed(rows):
    """Exclude floating endpoints already checked by the arithmetic verifier."""
    for item in rows:
        if item["kind"] == "parity":
            yield {k: v for k, v in item.items() if k not in ("lower", "upper")}
        elif item["kind"] == "score":
            yield {k: v for k, v in item.items() if k != "bets"}
        else:
            yield item


def _contract(record):
    if any("trial" in b or "joint" in b or "hybrid" in b for b in record["batches"]):
        record = {
            **record,
            "batches": [
                {k: v for k, v in batch.items() if k not in ("floor", "ceiling")}
                for batch in record["batches"]
            ],
        }
    if "lock" not in record:
        return record
    evidence = {k: v for k, v in record["lock"].items() if k != "cutoffs"}
    return {**record, "lock": evidence}


def _match(lab, doc):
    if (
        doc["ledger"] != lab.ledger
        or doc["source"] != lab.initial.source
        or doc["costs"] != lab.costs
        or doc["proof"]["alpha"] != lab.alpha
        or doc["proof"]["wires"] != lab.initial.wires
        or _contract(doc["proof"]["contract"]) != _contract(lab._contract())
    ):
        raise ValueError("The source, ledger, costs or measurement contract differ")
    q = Question.from_dict(doc["question"], lab.initial.wires)
    space = moment_space(
        [w for w, _ in q.terms] + list(q.anchors), lab.initial.wires, max_rank=lab.max_rank
    )
    shape = {}
    if isinstance(space, Register):
        shape["blocks"] = [b.size for b in space.blocks]
        if space.spins:
            shape["spins"] = space.spins
    proof = doc["proof"]
    if list(space.words) != proof["words"] or any(
        shape.get(k) != proof.get(k) for k in ("blocks", "spins")
    ):
        raise ValueError("Different retained observables")
    _, _, _, rows = lab.evidence.observations(space)
    if fingerprint(list(_observed(rows))) != fingerprint(list(_observed(proof["constraints"]))):
        raise ValueError("The recorded parity or score evidence differs from the archive")


def verify(lab, document):
    """Re-derive the observations, with no dependence on a fitted model or SVD."""
    doc = document if isinstance(document, dict) else document.dump()
    report = check(doc)
    if doc["format"] == "blackout.hybrid/1":
        from .hybrid import HybridBatch

        verified = verify(lab, doc["design"])
        out = dict(
            **report,
            archive_matched=True,
            history_through=verified["history_through"],
            execution="not recorded",
        )
        done = lab._history[0] if lab._history else None
        batch = done.batch if done else lab.pending
        if isinstance(batch, HybridBatch) and batch.design == fingerprint(doc):
            expected = dict(doc["design"]["batch"], shots=doc["paired"])
            expected["sha256"] = fingerprint({k: v for k, v in expected.items() if k != "sha256"})
            if (
                not doc["affordable"]
                or fingerprint(batch.instrument.dump()) != fingerprint(expected)
                or fingerprint(batch.levels) != fingerprint(doc["levels"])
                or batch.shots != doc["shots"]
            ):
                raise ValueError("Hybrid test differs from its price")
            out["execution"] = "assigned"
            if done:
                out.update(
                    execution="completed",
                    test_passed=done.interval[0] > 0,
                    attempts=done.attempts,
                    charged=batch.cost,
                    jobs=len(done.jobs),
                    lost=done.answer["lost"],
                )
        return out
    if doc["format"] == "blackout.gates/1":
        chosen = doc["design"] if doc["hybrid"] is None else dict(doc["hybrid"], design=doc["design"])
        verified = verify(lab, chosen)
        return dict(
            **report,
            archive_matched=True,
            history_through=verified["history_through"],
            **({"hybrid_execution": verified["execution"]} if doc["hybrid"] else {}),
        )
    if doc["format"] == "blackout.readout/1":
        options = {key: verify(lab, doc[key]) for key in ("local", "joint") if doc[key] is not None}
        active = options.get(report["selected"], {})
        return {
            **report,
            **options,
            "archive_matched": True,
            "history_through": options["local"]["history_through"],
            "execution": active.get("execution", "no reservation"),
            **({"test_passed": active["test_passed"]} if "test_passed" in active else {}),
        }
    scheduled = None
    if doc["format"] == "blackout.schedule/1":
        # Reconcile the underlying quote. The expected cost is prospective,
        # and does not attest a provider's actual grouping or billing.
        scheduled = doc["chunk"]
        doc = doc["design"]
    kind = doc["format"]
    offer = None
    if kind == "blackout.access/1":
        bases = [*doc["comparisons"], doc["references"]]
    elif kind == "blackout.forecast/2":
        bases = [doc["proof"]["comparison"]]
        offer = doc
    elif kind == "blackout.comparison/2":
        bases = [doc]
    else:
        bases = [doc["comparison"]]
        offer = doc.get("forecast")

    # A later ledger can reproduce an older certificate without leaking
    # later measurements into the computation.
    t = whole(bases[0]["costs"]["acquisitions"], "history prefix", 0, len(lab._history))
    view = copy(lab)
    view._history = lab._history[:t]
    for base in bases:
        _match(view, base)

    allowed = None if lab.allowed is None else [list(v) for v in lab.allowed]
    if kind in ("blackout.envelope/1", "blackout.allocation/1"):
        from .strata import Strata

        ticket = Strata if kind == "blackout.allocation/1" else Batch
        view._validate(ticket.from_dict(doc["batch"], lab.initial.wires))
        if doc["allowed"] != allowed:
            raise ValueError("Different menu for conditional readout")
    if kind == "blackout.joint/1":
        from .joint import JointBatch

        ticket = JointBatch.from_dict(doc["batch"], lab.initial.wires)
        if (
            lab.allowed is not None
            or ticket.calibration_shots != lab.calibration_shots
            or lab.batch != doc["cap"]
        ):
            raise ValueError("Different instrument restrictions for joint readout")
        if not lab.anytime:
            raise ValueError("Joint measurement requires an interruptible lab")
        answer = lab._history[t] if t < len(lab._history) else None
        actual = answer.batch if answer else lab.pending
        if isinstance(actual, JointBatch) and actual.proposed.token == ticket.token:
            report["execution"] = "assigned"
            if answer:
                stop = (
                    answer.interval[0] > ticket.threshold
                    or answer.interval[1] < -ticket.threshold
                    or (ticket.adaptive is not None and answer.interval[1] < ticket.adaptive.target)
                )
                full = answer.attempts == ticket.shots
                if scheduled is not None:
                    from ._cost import _adherence

                    report["schedule_adherence"] = _adherence(actual, answer.answer, scheduled)
                report.update(
                    execution="completed" if full or stop else "manual stop",
                    full_return=full,
                    early_stop=not full and stop,
                    attempts=answer.attempts,
                    jobs=len(answer.jobs),
                    lost=answer.answer["lost"],
                    test_passed=answer.interval[0] > ticket.threshold,
                )
        else:
            report["execution"] = "not recorded"

    if kind == "blackout.power/1":
        from .trial import Trial

        report["execution"] = "not recorded"
        completed = lab._history[t] if t < len(lab._history) else None
        batch = completed.batch if completed else lab.pending
        if isinstance(batch, Trial) and batch.design == fingerprint(doc):
            rule = doc["test"]
            if (
                not doc["affordable"]
                or batch.shots != rule["shots"]
                or batch.critical != rule["critical"]
                or batch.tie != rule["tie"]
                or batch.query != fingerprint(doc["comparison"]["question"])
                or batch.alpha != doc["alpha"]
                or fingerprint(batch.terms) != fingerprint(doc["terms"])
                or fingerprint(batch.bases) != fingerprint(doc["bases"])
            ):
                raise ValueError("The actual experiment differs from the priced test")
            report["execution"] = "assigned"
            if completed:
                report.update(
                    execution="completed",
                    hits=completed.hits,
                    lost=completed.answer["lost"],
                    jobs=len(completed.jobs),
                    charged=batch.cost,
                    test_passed=completed.passed,
                )
        if (doc["calibration"], doc["cap"], doc["allowed"]) != (
            lab.calibration_shots,
            lab.batch,
            allowed,
        ):
            raise ValueError("Different power contract")
    if kind == "blackout.budget/2":
        limit = max(0, min(lab.batch, view.costs["remaining"] - lab.calibration_shots))
        prior = doc["predecessor"] or {}
        if doc["limit"] != limit or prior.get("allowed", allowed) != allowed:
            raise ValueError("Different acquisition cap or predecessor menu")
    if offer:
        view._validate(Batch.from_dict(offer["batch"], lab.initial.wires))
        if offer["proof"]["allowed"] != allowed:
            raise ValueError("Forecast used a different device menu")
    return dict(**report, archive_matched=True, history_through=t)
