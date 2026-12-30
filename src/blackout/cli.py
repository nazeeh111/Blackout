"""Small offline command-line surface. Never discovers or submits to a backend."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ._io import read, write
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


def _stage(root, lab, c, width=None, training=None):
    """Write a new stage while preserving every previous one."""
    check(c.dump())
    root.mkdir(parents=True, exist_ok=False)
    c.save(root / "comparison.json")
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
        ticket = lab.ask(c)
    lab.save(root / "study.json")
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
        training.export(root / ("controllers" if training.kind == "policy" else "selection"))
        summary.update(training.information)
        summary.update(fits=len(training.dump()["fits"]))
    return summary


def _study(args):
    log = load_log(args.log)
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
        answer = read(args.reply)
        if "format" not in answer:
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
            return _stage(args.out, lab, new.comparison, training=run)
        return _stage(args.out, lab, lab.resume(answer), args.width)
    if args.from_study:
        lab = Lab.load(
            args.from_study / "study.json" if args.from_study.is_dir() else args.from_study, log
        )
        if lab.dump()["pending"] is not None:
            raise ValueError("Return the pending job before starting a new question")
        if any(
            t is not None
            for t in (args.budget, args.batch, args.tv, args.alpha, args.calibration, args.allowed)
        ):
            raise ValueError("Reuse the saved study's measurement and confidence configuration")
    else:
        menu = (
            None
            if args.allowed is None
            else [["XYZ".index(k) for k in setting] for setting in args.allowed]
        )
        lab = Lab(
            log,
            alpha=0.05 if args.alpha is None else args.alpha,
            budget=0 if args.budget is None else args.budget,
            batch=1024 if args.batch is None else args.batch,
            tv=0.0 if args.tv is None else args.tv,
            calibration_shots=0 if args.calibration is None else args.calibration,
            allowed=menu,
        )
    if args.action == "compare":
        c = lab.compare(_document(args.gain), anchors=args.anchor, margin=args.margin)
        return _stage(args.out, lab, c, args.width)
    if args.action == "policy":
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
    for name, description in [
        ("compare", "Bound a Pauli gain and request a batch if needed"),
        ("policy", "Fit isolated local controllers on a pair of wires"),
        ("fit", "Train a circuit and its certificate jointly"),
        ("resume", "Consume the matching counts and save the next stage"),
    ]:
        cmd = commands.add_parser(name, help=description, description=description)
        cmd.add_argument("log", type=Path, help="Shadows .npz or ParityLog .json")
        cmd.add_argument("--out", required=True, type=Path, help="New output directory")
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
        if name == "compare":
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
        cmd.add_argument(
            "--anchor", action="append", help="Additional product to retain, may be repeated"
        )
        cmd.add_argument("--margin", type=float, default=0.0, help="Required improvement")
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
        elif args.action == "learn":
            out = _dynamics(args)
        elif args.action == "verify":
            from .deployment import verify_deployment

            out = [
                verify_deployment(path) if path.is_dir() else check(read(path))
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
