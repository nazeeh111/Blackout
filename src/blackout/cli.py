"""Small offline command-line surface. Never discovers or submits to a backend."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from ._io import read, write, write_text
from .circuits import Circuit
from .datasets import bell, bell_sessions
from .demo import format_replay, replay
from .lab import Lab
from .parity import ParityLog
from .policy import CHSH, Task
from .run import Run
from .shadows import Shadows
from .verify import check


def _json(s):
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Repeated JSON key")
        return dict(pairs)

    return json.loads(s, object_pairs_hook=unique)


def _document(source):
    if source.lstrip().startswith(("{", "[")):
        return _json(source)
    return read(source)


def load_log(file):
    if file.suffix == ".npz":
        return Shadows.load(file)
    return ParityLog.load(file)


def _stage(root, lab, c, width=None, training=None, *, finished=False):
    """Write a new stage while preserving every previous one."""
    access = training is not None and training.kind == "access"
    receiver = training is not None and training.kind == "receiver"
    if access:
        doc = c.dump(training.information["first"])
        check(doc)
    else:
        check(c.dump())
    root.mkdir(parents=True, exist_ok=False)
    if access:
        write(root / "resource.json", doc)
    else:
        c.save(root / "comparison.json")
        if receiver:
            check(training.inspect().dump())
            training.inspect().save(root / "receiver-proof.json")
    budget = None
    if training is not None:
        ticket = training.ask()
        budget = training.pricing
        if budget is not None:
            check(budget.dump())
            budget.save(root / "budget.json")
    elif width is not None and c.status == "unresolved":
        budget = lab.minimum(c, width)
        check(budget.dump())
        budget.save(root / "budget.json")
        ticket = lab.reserve(budget) if budget.forecast is not None else None
    else:
        ticket = None if finished else lab.ask(c)
    lab.save(root / "study.json")
    if access:
        summary = dict(
            source=lab.initial.source,
            status=doc["decision"]["status"],
            costs=lab.costs,
            certified=doc["certified"],
            possible=doc["possible"],
        )
    else:
        summary = dict(
            source=c.source, status=c.status, gain=[c.lower, c.upper], missing=c.missing, costs=c.costs
        )
    if budget is not None:
        summary.update(
            target_width=budget.target,
            pricing=budget.status,
            excluded_through=budget.excluded,
            planned_total=budget.total,
        )
    if ticket:
        check(lab.forecast.dump())
        lab.forecast.save(root / "forecast.json")
        write(root / "request.json", ticket.dump())
        (root / "measure.qasm").write_text(ticket.qasm(), encoding="utf8")
        summary.update(
            basis="".join("XYZ"[i] for i in ticket.basis),
            shots=ticket.shots,
            width_bound=lab.forecast.guaranteed_width,
            instructions="Apply measure.qasm after source preparation. Return one histogram with highest wire first.",
        )
    if training is not None:
        training.save(root / "training.json")
        if training.prior_comparison is not None:
            training.prior_comparison.save(root / "returned-comparison.json")
        if not (
            access and summary["status"] == "unresolved" or receiver and not training.inspect().accepted
        ):
            training.export(root / ("controllers" if training.kind == "policy" else "selection"))
        summary.update(training.information)
        summary.update(fits=len(training.dump()["fits"]))
    return summary


def _price(args, lab):
    """Quote first. Commit a randomized setting list only on explicit request."""
    q = lab.compare(_document(args.gain), anchors=args.anchor, margin=args.margin)
    lab.verify(q)
    if q.status != "unresolved":
        raise ValueError(f"Choose an unresolved comparison (found {q.status})")
    if args.choose:
        if (
            args.joint
            or args.adaptive
            or args.sequential
            or args.matched
            or args.disagreement is not None
        ):
            raise ValueError("Use --choose on its own for an archive-based choice")
        plan = lab.readout(
            q, gain=args.detect, miss=args.miss, overhead=args.overhead, entangler=args.entangler
        )
    elif args.overhead or args.entangler:
        raise ValueError("Use --choose with prices")
    elif args.joint:
        plan = lab.joint(
            q,
            gain=args.detect,
            miss=args.miss,
            disagreement=args.disagreement,
            sequential=args.sequential,
            adaptive=args.adaptive,
            matched=args.matched,
        )
        if plan is None:
            raise ValueError("No conditional joint price for this target, instrument and uncertainty")
    else:
        if args.disagreement is not None or args.sequential or args.adaptive or args.matched:
            raise ValueError("Use --joint to price a joint readout")
        plan = lab.power(q, gain=args.detect, miss=args.miss)
    summary = lab.verify(plan)
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    q.save(root / "comparison.json")
    plan.save(root / "price.json")
    if args.reserve and plan.affordable:
        trial = lab.start(plan)
        lab.save(root / "study.json")
        write(root / "assignment.json", trial.dump())
        if args.joint or (args.choose and plan.selected == "joint"):
            # Keep the tie-breaking coin and the hypothesis on the trainer.
            # Only the assigned physical circuit and job ID travel.
            body = trial.qasm()
            write_text(root / "measure.qasm", body)
            request = dict(
                token=trial.token,
                source=trial.source,
                shots=trial.shots,
                calibration_shots=trial.calibration_shots,
                file="measure.qasm",
                qasm_sha256=hashlib.sha256(body.encode()).hexdigest(),
            )
            write(root / "request.json", request)
            return dict(**lab.verify(plan), jobs=1, reserved=trial.cost)
        jobs = []
        for job in trial.jobs:
            name = f"measure-{job.index}.qasm"
            (root / name).write_text(job.qasm(), encoding="utf8")
            jobs.append(dict(**job.dump(), file=name))
        write(root / "jobs.json", jobs)
        summary = lab.verify(plan)
        summary.update(jobs=len(jobs), reserved=trial.cost)
    else:
        lab.save(root / "study.json")
    if not args.joint and not args.choose and plan.witness:
        summary["vary"] = plan.witness["vary"]
    return summary


def _handoff(args, log, lab=None):
    from .deployment import verify_deployment
    from .exchange import Exchange
    from .training import Update
    from .validation import Validation

    exchange = Exchange(args.folder if lab is None else args.out)
    proposal = exchange.folder / "update.json"
    if lab is None:
        task = Validation.load(exchange.checkpoint, log)
        update = Update.from_dict(task._proposal) if task._proposal is not None else None
        if proposal.exists() and (update is None or read(proposal) != update.dump()):
            raise ValueError("The circuit update differs from the validation checkpoint")
    else:
        update = Update.load(args.update) if args.update else None
        goal = update or _document(args.gain)
        q = lab.compare(goal, anchors=args.anchor or (), margin=args.margin)
        task = lab.validation(
            q,
            gain=args.detect,
            miss=args.miss,
            early=args.early,
            chunk=args.chunk,
            balanced=args.balanced,
            allocation=args.allocation,
            block=args.block,
        )
        exchange.folder.mkdir(parents=True, exist_ok=False)
        # The checkpoint alone must recover the executable proposal if
        # setup stops before any of the export files are published.
        if update:
            task._proposal = update.dump()
        task.save(exchange.checkpoint)
    if update:
        if not proposal.exists():
            update.save(proposal)
        original = task.question
        if (
            task.lab.compare(update, anchors=original.anchors, margin=original.margin).question
            != original
        ):
            raise ValueError("The proposed circuit no longer matches the frozen test")
    summary = exchange.advance(task)
    if summary["status"] != "waiting" and update:
        choice = update.select(task.lab, anchors=original.anchors, margin=original.margin)
        dest = exchange.folder / "selection"
        if not dest.exists():
            choice.export(dest)
        if read(dest / "update.json") != update.dump():
            raise ValueError("The exported circuit belongs to another update")
        summary["selected"] = verify_deployment(dest, lab=task.lab)["selected"]
    return summary


def _study(args):
    log = load_log(args.log)
    if args.action == "advance":
        return _handoff(args, log)
    if args.action == "resume":
        study = args.study
        if study.is_dir():
            study = study / ("training.json" if (study / "training.json").is_file() else "study.json")
        saved = read(study)
        run = None
        if saved.get("format") == "blackout.training/2":
            if args.width is not None:
                raise ValueError("The training run already has a precision contract")
            run = Run.load(study, log)
            lab = run.lab
        else:
            lab = Lab.from_dict(saved, log)
        from .joint import JointBatch

        joint = isinstance(lab.pending, JointBatch)
        answer = read(args.reply)
        if joint and isinstance(answer, dict) and "format" not in answer:
            expected = hashlib.sha256(lab.pending.qasm().encode()).hexdigest()
            if answer.pop("qasm_sha256", None) != expected:
                raise ValueError("Expected the SHA-256 of the joint circuit")
        if isinstance(answer, list):
            from .trial import Trial

            if not isinstance(lab.pending, Trial):
                raise ValueError("A list of job counts requires a reserved randomized assignment")
            answer = lab.pending.reply([{"lost": 0, **row} for row in answer])
        elif "format" not in answer:
            if set(answer) not in (
                {"counts", "job", "token", "source"},
                {"counts", "job", "token", "source", "lost"},
            ):
                raise ValueError("Expected counts, job, token, source and optional lost")
            pending = lab.ask()
            if not pending or answer["token"] != pending.token or answer["source"] != pending.source:
                raise ValueError("Stale return")
            answer = pending.reply(answer["counts"], job=answer["job"], lost=answer.get("lost", 0))
        if run is not None:
            new = run.resume(answer)
            return _stage(args.out, lab, new if run.kind == "access" else new.comparison, training=run)
        return _stage(args.out, lab, lab.resume(answer), args.width, finished=joint)
    if args.from_study:
        lab = Lab.load(
            args.from_study / "study.json" if args.from_study.is_dir() else args.from_study, log
        )
        if lab.dump()["pending"] is not None:
            raise ValueError("Return the pending job before starting a new question")
        if any(
            t is not None
            for t in (
                args.budget,
                args.batch,
                args.tv,
                args.alpha,
                args.calibration,
                args.allowed,
                args.anytime,
                args.max_rank,
                getattr(args, "pilot", None),
            )
        ):
            raise ValueError("Reuse the saved study's measurement and confidence configuration")
    else:
        menu = (
            None
            if args.allowed is None
            else [["XYZ".index(k) for k in setting] for setting in args.allowed]
        )
        config = dict(
            alpha=0.05 if args.alpha is None else args.alpha,
            budget=0 if args.budget is None else args.budget,
            batch=1024 if args.batch is None else args.batch,
            tv=0.0 if args.tv is None else args.tv,
            calibration_shots=0 if args.calibration is None else args.calibration,
            allowed=menu,
            anytime=bool(args.anytime)
            or args.action == "validate"
            or getattr(args, "joint", False)
            or getattr(args, "choose", False),
            max_rank=(2 if args.action in ("access", "receiver") else 8)
            if args.max_rank is None
            else args.max_rank,
        )
        if args.action == "access" and args.pilot is not None:
            lab = Lab.replay(
                log,
                pilot=args.pilot,
                select=lambda head: head.random_access(
                    labels=args.labels, sensors=args.sensors, method="empirical"
                ),
                **config,
            )
        else:
            lab = Lab(log, **config)
    if args.action == "validate":
        return _handoff(args, log, lab)
    if args.action == "price":
        return _price(args, lab)
    if args.action == "compare":
        c = lab.compare(_document(args.gain), anchors=args.anchor, margin=args.margin)
        return _stage(args.out, lab, c, args.width)
    if args.action == "access":
        training = Run.random_access(lab, labels=args.labels, sensors=args.sensors, first=args.first)
        return _stage(args.out, lab, training.inspect(), training=training)
    if args.action == "receiver":
        training = Run.receiver(lab, reference=args.reference, sensors=args.sensors, margin=args.margin)
    elif args.action == "policy":
        task = Task(_document(args.task)) if args.task else CHSH
        training = Run.policy(
            lab, task, pair=args.pair, margin=args.margin, anchors=args.anchor, width=args.width
        )
    else:
        training = Run.circuit(
            lab,
            Circuit.from_dict(read(args.circuit)),
            _document(args.loss),
            _json(args.initial),
            steps=args.steps,
            anchors=args.anchor,
            margin=args.margin,
            width=args.width,
        )
    return _stage(args.out, lab, training.inspect().comparison, training=training)


def _dynamics(args):
    import numpy as np

    from .dynamics import learn, load_kolkata, local_words, provenance

    if args.kolkata:
        x, logs = load_kolkata(args.kolkata)
        info = dict(kind="user-supplied Kolkata-format records", sha256=provenance(args.kolkata))
    else:
        from .dynamics import product_inputs
        from .sources import simulate_chain

        n = 16
        x = product_inputs(n, seed=args.seed)
        theta = np.random.default_rng(args.seed + 1).uniform(-0.6, 0.6, 2 * n - 1)
        logs = tuple(
            simulate_chain(q, theta, 4096, seed=args.seed + 2 + i, source=f"probe-{i}")
            for i, q in enumerate(x)
        )
        info = dict(kind="simulation", seed=args.seed)
    # A prefix fit and disjoint outcome checks on the same two preparations.
    train, audit = zip(*(log.split(log.n * 4 // 5) for log in logs), strict=True)
    model = learn(x, train, steps=args.steps, engine=args.engine)
    info["engine"] = args.engine
    obs = local_words(16)
    measured = np.stack([s.moments(obs) for s in audit])
    compiled = model.circuit.compile(obs)
    predicted = compiled.predict(model.fit.angles, compiled.moments(x))
    info.update(
        fit_shots=model.accounting["total"],
        audit_shots=sum(a.cost for a in audit),
        same_input_local_rmse=float(np.sqrt(np.mean((predicted - measured) ** 2))),
        additional_queries=0,
        steps=model.fit.steps,
    )
    if not args.kolkata:
        from .dynamics import local_prediction

        test = product_inputs(16, 20, seed=args.seed + 31)
        info["new_input_local_rmse"] = float(
            np.sqrt(
                np.mean((local_prediction(test, theta) - local_prediction(test, model.fit.angles)) ** 2)
            )
        )
    model.export(args.out)
    write(args.out / "evaluation.json", info)
    return info


def parser():
    top = argparse.ArgumentParser(
        prog="blackout",
        description="Reuse local quantum measurements and ask for one specific experiment. No QPU submission.",
    )
    from . import __version__

    top.add_argument("--version", action="version", version="blackout-qml " + __version__)
    commands = top.add_subparsers(dest="action", required=True)
    sample = commands.add_parser("sample", help="List or extract bundled parity records")
    sample.add_argument("session", nargs="?")
    sample.add_argument("--bases", nargs="+", default=["ZZ", "YY"])
    sample.add_argument("--repeats", type=int, nargs="+", default=[0])
    sample.add_argument("--out", type=Path)
    demo = commands.add_parser("demo", help="Replay one IBM Fez experiment, refit and change tasks")
    demo.add_argument(
        "--out",
        type=Path,
        help="Save checkpoints, verifier inputs and runnable circuits in a new directory",
    )
    demo.add_argument("--json", action="store_true")
    memory = commands.add_parser(
        "memory", help="Test a one-bit memory against learned qubit readouts on CPU"
    )
    memory.add_argument("--out", type=Path, required=True)
    memory.add_argument("--seed", type=int, default=73)
    memory.add_argument("--sensors", type=int, default=8)
    memory.add_argument("--shots", type=int, default=1024, help="Simulated archived attempts")
    memory.add_argument(
        "--pilot",
        type=int,
        help="Pilot length before locking readouts. Default one quarter. Set 0 to disable.",
    )
    memory.add_argument(
        "--phase", type=float, default=0.0, help="Simulated phase spread in radians, up to pi"
    )
    memory.add_argument("--budget", type=int, default=12288, help="Maximum extra simulated attempts")
    for name, description in [
        ("compare", "Bound a Pauli gain and request a batch if needed"),
        ("validate", "Start a portable measurement exchange for a fixed proposed update"),
        ("price", "Price a fixed-power test and check for an optimality or blindness witness"),
        ("policy", "Fit isolated local controllers on a pair of wires"),
        ("fit", "Train a circuit and its certificate jointly"),
        ("access", "Learn two local readouts and test the best one-bit code"),
        ("receiver", "Challenge all binary postprocessings of an X/Z menu"),
        ("resume", "Consume the matching counts and save the next stage"),
    ]:
        cmd = commands.add_parser(name, help=description, description=description)
        cmd.add_argument("log", type=Path, help="Shadows .npz or ParityLog .json")
        cmd.add_argument("--out", required=True, type=Path, help="New output directory")
        if name not in ("access", "receiver", "price", "validate"):
            cmd.add_argument(
                "--width",
                type=float,
                help="Target total gain interval width. Search for the smallest sufficient batch.",
            )
        if name == "resume":
            cmd.add_argument("study", type=Path, help="Prior stage directory or checkpoint")
            cmd.add_argument(
                "reply", type=Path, help="JSON with token, source, job, counts and optional lost"
            )
            continue
        if name in ("access", "receiver"):
            cmd.add_argument("--sensors", type=int, nargs="+", help="Sensor wires in deployment order")
            if name == "access":
                cmd.add_argument("--labels", type=int, nargs=2, default=[0, 1])
                cmd.add_argument(
                    "--pilot",
                    type=int,
                    help="Lock two readouts on this ordered prefix. The fixed suffix must be untouched.",
                )
                cmd.add_argument(
                    "--first", type=float, default=0.5, help="Probability of requesting the first bit"
                )
            else:
                cmd.add_argument("--reference", type=int, default=0)
        elif name == "validate":
            source = cmd.add_mutually_exclusive_group(required=True)
            source.add_argument("--gain", help="Pauli coefficients as JSON or path")
            source.add_argument(
                "--update", type=Path, help="A saved Update. Export the chosen circuit when complete."
            )
            cmd.add_argument(
                "--detect", type=float, required=True, help="Required gain above the margin"
            )
            cmd.add_argument(
                "--miss", type=float, default=0.1, help="Miss allowance for the terminal test"
            )
            cmd.add_argument(
                "--early", type=int, default=4096, help="First-stage measurement cap, zero to skip"
            )
            cmd.add_argument(
                "--balanced", type=int, default=0, help="Optional total cap for the stratified stage"
            )
            cmd.add_argument("--allocation", choices=("information", "neyman"), default="information")
            cmd.add_argument("--chunk", type=int, default=64, help="One-setting job size")
            cmd.add_argument("--block", type=int, default=2048, help="Complete stratified block size")
        elif name in ("compare", "price"):
            if name == "price":
                cmd.add_argument(
                    "--choose",
                    action="store_true",
                    help="Choose a fixed product or joint readout using archive evidence",
                )
                cmd.add_argument(
                    "--overhead",
                    type=float,
                    default=0.0,
                    help="Extra shot equivalents per job with --choose",
                )
                cmd.add_argument(
                    "--entangler",
                    type=float,
                    default=0.0,
                    help="Extra shot equivalents per two-qubit gate per copy with --choose",
                )
                cmd.add_argument(
                    "--joint",
                    action="store_true",
                    help="Price an entangling readout of two commuting parity terms",
                )
                cmd.add_argument(
                    "--disagreement",
                    type=float,
                    help="Power assumption for --joint. Default to measured evidence.",
                )
                cmd.add_argument(
                    "--matched",
                    action="store_true",
                    help="Test either direction of disagreement with one fixed joint job",
                )
                cmd.add_argument(
                    "--adaptive",
                    action="store_true",
                    help="Allow two-sided early stopping across disagreement rates",
                )
                cmd.add_argument(
                    "--sequential",
                    action="store_true",
                    help="Only consider a prefix-stoppable joint test",
                )
                cmd.add_argument(
                    "--detect", type=float, required=True, help="Required gain above the margin"
                )
                cmd.add_argument(
                    "--miss", type=float, default=0.1, help="Maximum miss probability at this gain"
                )
                cmd.add_argument(
                    "--reserve",
                    action="store_true",
                    help="Commit one allocation and write QASM for each labeled job",
                )
            cmd.add_argument(
                "--gain", required=True, help='JSON or path, e.g. \'{"X0 X1":1, "I":-0.7}\''
            )
        elif name == "policy":
            cmd.add_argument("--pair", type=int, nargs=2, default=[0, 1])
            cmd.add_argument("--task", help="Signed integer matrix as JSON or path (default CHSH)")
        else:
            cmd.add_argument("circuit", type=Path, help="Parameterized blackout.circuit/2 file")
            cmd.add_argument(
                "--initial", required=True, help="JSON angle vector or parameter dictionary"
            )
            cmd.add_argument("--loss", required=True, help="Pauli coefficients as JSON or path")
            cmd.add_argument("--steps", type=int, default=80)
        if name not in ("access", "receiver"):
            cmd.add_argument(
                "--anchor", action="append", help="Additional product to retain, may be repeated"
            )
        if name != "access":
            cmd.add_argument("--margin", type=float, default=0.0, help="Required improvement")
        cmd.add_argument(
            "--anytime",
            action="store_true",
            default=None,
            help="Permit interruptible collection by Batch.stream in Python",
        )
        cmd.add_argument("--max-rank", type=int, help="Maximum independent Pauli labels per factor")
        cmd.add_argument(
            "--from-study", type=Path, help="Continue a completed study.json using its original budget"
        )
        cmd.add_argument("--budget", type=int, help="Extra attempts including calibration (default 0)")
        cmd.add_argument("--batch", type=int, help="Maximum measured shots per request (default 1024)")
        cmd.add_argument("--calibration", type=int, help="Counted calibration attempts per request")
        cmd.add_argument(
            "--tv", type=float, help="Bound on fresh distribution error in total variation"
        )
        cmd.add_argument(
            "--alpha", type=float, help="Total failure probability for this study (default 0.05)"
        )
        cmd.add_argument(
            "--allowed", nargs="+", help="Permitted product settings, e.g. XX YY ZZ, wire 0 first"
        )
    advance = commands.add_parser(
        "advance", help="Check returned counts and publish the next local job files"
    )
    advance.add_argument("log", type=Path, help="Original Shadows or ParityLog file")
    advance.add_argument("folder", type=Path, help="Existing validation directory")
    learn = commands.add_parser(
        "learn", help="Fit 16-wire dynamics on CPU or from a local Kolkata file"
    )
    learn.add_argument("--kolkata", type=Path, help="Path to learning-dynamics-incoherently.h5")
    learn.add_argument(
        "--engine",
        choices=("auto", "paths", "factor", "weighted", "refine", "likelihood"),
        default="auto",
    )
    learn.add_argument("--seed", type=int, default=33)
    learn.add_argument("--steps", type=int, default=60)
    learn.add_argument("--out", required=True, type=Path)
    verify = commands.add_parser(
        "verify", help="Independently check a comparison, design, forecast or controller study"
    )
    verify.add_argument("documents", nargs="+", type=Path)
    verify.add_argument("--log", type=Path, help="Original archive to reconcile with --from-study")
    verify.add_argument(
        "--from-study", type=Path, help="Check measurements against this study and --log"
    )
    return top


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        if getattr(args, "out", None) and (args.out.exists() or args.out.is_symlink()):
            raise FileExistsError(f"Use a new output path. Already exists: {args.out}")
        if args.action == "sample":
            if args.session is None:
                if args.out:
                    raise ValueError("Specify a session to extract with --out")
                out = bell_sessions()
            else:
                log = bell(args.session, bases=args.bases, repeats=args.repeats)
                out = log.dump()
                if args.out:
                    log.save(args.out)
        elif args.action == "demo":
            out = replay(args.out)
            if not args.json:
                print(format_replay(out))
                return
        elif args.action == "memory":
            from .memory import demonstrate

            out = demonstrate(
                args.out,
                seed=args.seed,
                sensors=args.sensors,
                shots=args.shots,
                budget=args.budget,
                pilot=args.pilot,
                phase=args.phase,
            )
        elif args.action == "learn":
            out = _dynamics(args)
        elif args.action == "verify":
            from .deployment import verify_deployment

            if (args.log is None) != (args.from_study is None):
                raise ValueError("Supply both --log and --from-study to reconcile the recorded counts")
            lab = None
            if args.log:
                study = args.from_study
                study = study / "study.json" if study.is_dir() else study
                lab = Lab.load(study, load_log(args.log))
            validate = check if lab is None else lab.verify
            out = [
                verify_deployment(path, lab=lab) if path.is_dir() else validate(read(path))
                for path in args.documents
            ]
        else:
            out = _study(args)
        print(json.dumps(out, indent=2, allow_nan=False))
    except ImportError as exc:
        p.error(f"Install the corresponding integration extra. {exc}")
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        ArithmeticError,
        AttributeError,
        IndexError,
    ) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
