"""Blackout command line. CPU only, JSON in and out, no implicit uploads."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .discovery import breed
from .dispatch import DEFAULT_FABRIC, Device, replay
from .game import matrix
from .hardware import audit, export, plan, simulate, zurich
from .pulses import axes, budget_summary, controls, fit, geometry, instrument
from .solver import certify, summary
from .switch import predict
from .timegraph import analyze
from .trace import prepare, read_custom


def unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate field")
    return result


def read(path):
    if str(path) == "-":
        return json.load(sys.stdin, object_pairs_hook=unique)
    p = Path(path)
    if p.stat().st_size > 20_000_000:
        raise ValueError("JSON limit is 20 MB")
    return json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=unique)


def world(path):
    data = read(path)
    return matrix(data.get("matrix") if isinstance(data, dict) else data)


def bounded(lo, hi):
    def parse(v):
        x = int(v)
        if not lo <= x <= hi:
            raise argparse.ArgumentTypeError(f"use an integer from {lo} to {hi}")
        return x

    return parse


def parser():
    p = argparse.ArgumentParser(prog="blackout", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    cmds = p.add_subparsers(dest="cmd", required=True)

    def command(k, desc, *pos):
        s = cmds.add_parser(k, help=desc)
        for v in pos:
            s.add_argument(v)
        s.add_argument("-o", "--output", type=Path, help="write JSON to a new file (default stdout)")
        return s

    c = command("solve", "train and certify a signed matrix", "world")
    c.add_argument("--summary", action="store_true")
    c.add_argument("--seed", type=int, default=13)
    r = command("predict", "analyze a one-cell reversal", "world")
    r.add_argument("--row", type=int, default=0)
    r.add_argument("--col", type=int, default=0)
    s = command("discover", "evolve a classical-neutral pair")
    s.add_argument("--rounds", type=bounded(1, 10000), default=46)
    s.add_argument("--batch", type=bounded(2, 10000), default=140)
    s.add_argument("--size", type=bounded(3, 6), default=3)
    s.add_argument("--seed", type=int, default=97)
    f = command("train", "learn one-pair timing and rotations from flight logs")
    f.add_argument("--geometry", help="JSON containing a,b,exposure or a physical search result")
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--episodes", type=bounded(32, 1000000), default=6000)
    choice = command("selective", "certify when to measure or use a constant on a noisy pair", "world")
    choice.add_argument("--visibility", default="0.923")
    w = command("windows", "audit and optimize overlapping receiver deadlines", "spec")
    w.add_argument(
        "--slack-ps",
        type=bounded(0, 10**18),
        default=0,
        help="add response time in picoseconds to a calibration input",
    )
    d = command("design", "optimize a clock with fixed marginals and forbidden cells", "spec")
    d = command("stars", "compare clock couplings with identical private deadline laws")
    d.add_argument("--leaves", type=bounded(1, 11), default=4)
    d.add_argument("--retention", default="1")
    d.add_argument("--visibility", default="1")
    ins = command("instrument", "audit a count table and optimize a one-use wiring", "table")
    ins.add_argument("--world", help="matrix to optimize with these two settings")
    a = command("clocks", "compare a stored pair with fixed temporal links")
    a.add_argument("--beats", type=bounded(2, 512), default=16)
    r = command(
        "memory", "learn a deadline law and local measurement tables from probe counts", "calibration"
    )
    r.add_argument("--attempts", type=bounded(1, 1_000_000), default=8192)
    r = command(
        "memory-audit",
        "audit every chronological trial against a fixed supply",
        "calibration",
        "plan",
        "ledger",
    )
    r.add_argument("--cpu", action="store_true", help="label a simulated ledger")
    for mode, desc in [
        ("online", "compare a streaming controller with delayed feedback"),
        ("history", "test both resources with the most recent settled class pair"),
        ("replay", "train and evaluate dispatch policies on CSV or a count file"),
    ]:
        r = command(mode, desc, "trace")
        r.add_argument("--frame-ms", type=int, default=100)
        r.add_argument("--delay-ms", type=int, default=230)
        r.add_argument("--deadline-ms", type=int, default=4)
        r.add_argument("--blocks", type=int, default=7)
        r.add_argument("--fixed", action="store_true", help="do not allow a wiring change")
        r.add_argument("--mesh", help="3 by 3 signed routing fabric, entries +1 or -1")
        if mode in ("online", "history"):
            r.add_argument("--pairs", help="chronological paired rows for a prepared JSON trace")
        if mode == "history":
            r.add_argument(
                "--proofs", action="store_true", help="include one-pair upper and lower certificates"
            )
            for key, value in asdict(Device(price=0.0002, offer_price=0.0002)).items():
                r.add_argument("--" + key.replace("_", "-"), type=float, default=value)
        if mode == "online":
            r.add_argument(
                "--detail", action="store_true", help="include per-event weights and expected losses"
            )
    r.add_argument(
        "--guard-blocks",
        type=int,
        default=0,
        help="drop trailing train and validation blocks before selection",
    )
    r.add_argument("--brief", action="store_true")
    r.add_argument(
        "--capacity",
        action="store_true",
        help="include hindsight bounds for the original and selected fabrics",
    )
    for name, value in asdict(Device()).items():
        r.add_argument("--" + name.replace("_", "-"), type=float, default=value)
    c = command("circuits", "export a rotation plan and OpenQASM 2 circuits", "witness", "folder")
    c.add_argument("--shots", type=bounded(1, 100000000), default=4096)
    c = command("sample", "run a four-amplitude CPU reference", "plan")
    c.add_argument("--seed", type=int, default=704)
    c.add_argument("--visibility", type=float, default=1.0)
    c.add_argument("--readout", type=float, default=0.0)
    s = command("advice", "compile separate local tables or abstain", "witness")
    for k in ("visibility", "price", "delay-us", "deadline-us", "measure-us", "launch-us"):
        s.add_argument("--" + k, required=True)
    s.add_argument(
        "--herald", action="store_true", help="affirm that both parties know the offer before inputs"
    )
    s = command("forecast", "learn when to spend a pair on a masked timing mission")
    s.add_argument("--seed", type=int, default=89)
    s.add_argument("--episodes", type=bounded(32, 1000000), default=6000)
    s.add_argument("--dense", action="store_true")
    command("identify", "test whether the forecast rules are identifiable from a signed log", "counts")
    h = command(
        "holdout", "test a frozen forecast program on independent logged questions", "program", "counts"
    )
    h.add_argument("--total", type=int, required=True)
    h.add_argument("--alpha", type=float, default=0.05)
    h.add_argument("--visibility", default="1")
    h.add_argument("--price", default="0")
    command("audit", "compare a complete count ledger with its plan", "plan", "counts")
    command("archive", "recompute the Zurich experiment's aggregate statistics", "counts")
    return p


def execute(a):
    if a.cmd == "selective":
        from .noise import selective

        return selective(world(a.world), a.visibility)
    if a.cmd == "windows":
        from .windows import design, from_calibration

        spec = read(a.spec)
        if isinstance(spec, dict) and spec.get("format") == "blackout.calibration/1":
            return from_calibration(spec, a.slack_ps)
        if a.slack_ps:
            raise ValueError("explicit windows specify their own endpoints")
        return design(spec)
    if a.cmd == "design":
        from .clock_design import design

        return design(read(a.spec))
    if a.cmd == "stars":
        from .clock_design import stars

        return stars(a.leaves, a.retention, a.visibility)
    if a.cmd == "instrument":
        from .instrument import compile_instrument, inspect

        data = read(a.table)
        return compile_instrument(world(a.world), data) if a.world else inspect(data)
    if a.cmd == "solve":
        witness = certify(world(a.world), a.seed)
        return summary(witness) if a.summary else witness
    if a.cmd == "predict":
        return predict(world(a.world), a.row, a.col)
    if a.cmd == "memory":
        from .receiver import design

        return design(read(a.calibration), a.attempts)
    if a.cmd == "memory-audit":
        from .trials import audit as check_ledger
        from .trials import csv_rows

        with open(a.ledger, "r", newline="", encoding="utf-8-sig") as stream:
            return check_ledger(
                read(a.calibration),
                read(a.plan),
                csv_rows(stream),
                source="cpu-simulation" if a.cpu else "external-unverified",
            )
    if a.cmd == "clocks":
        return analyze(a.beats)
    if a.cmd == "discover":
        d, pair = breed(a.seed, a.rounds, a.batch, a.size)
        return dict(search=d, cold=pair[0], hot=pair[1])
    if a.cmd == "train":
        spec = read(a.geometry) if a.geometry else geometry()
        m = instrument(spec.get("world", spec))
        if len(m) != 9 or len(m[0]) != 9:
            raise ValueError("the clock game uses nine coordinates per side")
        train, policy, curve = fit(m, a.seed, episodes=a.episodes)
        return dict(
            seed=a.seed,
            training=train,
            curve=curve,
            policy=list(map(axes, policy)),
            controls=controls(m),
            **budget_summary(m, policy),
        )
    if a.cmd in ("replay", "history", "online"):
        if a.trace.lower().endswith(".csv"):
            data = prepare(
                read_custom(a.trace),
                frame_ms=a.frame_ms,
                delay_ms=a.delay_ms,
                deadline_ms=a.deadline_ms,
                blocks=a.blocks,
                include_pairs=a.cmd in ("online", "history"),
            )
        else:
            if (a.frame_ms, a.delay_ms, a.deadline_ms, a.blocks) != (100, 230, 4, 7):
                raise ValueError(
                    "frame, delay, deadline and split are fixed in prepared JSON. Supply CSV to adjust."
                )
            data = read(a.trace)
        if a.cmd in ("online", "history"):
            from .online import online

            if a.pairs:
                if "pairs" in data:
                    raise ValueError("a chronological log was already supplied")
                data["pairs"] = read(a.pairs)
            if "pairs" not in data:
                raise ValueError("supply chronological --pairs or a raw CSV")
            if a.cmd == "history":
                from .recency import recency

                device = Device(**{k: getattr(a, k) for k in asdict(Device())})
                return recency(
                    data,
                    device,
                    world(a.mesh) if a.mesh else DEFAULT_FABRIC,
                    allow_patch=not a.fixed,
                    proofs=a.proofs,
                )
            return online(
                data,
                world(a.mesh) if a.mesh else DEFAULT_FABRIC,
                allow_patch=not a.fixed,
                record=a.detail,
            )
        d = Device(**{k: getattr(a, k) for k in asdict(Device())})
        r = replay(
            data,
            d,
            world(a.mesh) if a.mesh else DEFAULT_FABRIC,
            allow_patch=not a.fixed,
            include_plan=not a.brief,
            guard_blocks=a.guard_blocks,
        )
        if a.capacity:
            from .capacity import capacity

            selected = dict.fromkeys(["as built", r["classical"]["patch"], r["hybrid"]["patch"]])
            r["capacity"] = {
                label: capacity(
                    data,
                    d,
                    world(a.mesh) if a.mesh else DEFAULT_FABRIC,
                    patch=label,
                    witnesses=not a.brief,
                )
                for label in selected
            }
        if a.brief:
            r.pop("candidates")
        return r
    if a.cmd == "circuits":
        from verify import verify

        cert = read(a.witness)
        verify(cert)
        q = plan(cert, a.shots)
        export(q, a.folder)
        return dict(
            folder=a.folder, circuits=len(q["circuits"]), total_shots=q["total_shots"], submitted=False
        )
    if a.cmd == "sample":
        q = read(a.plan)
        from .hardware import validate_plan

        validate_plan(q)
        return simulate(q, a.seed, a.visibility, a.readout)
    if a.cmd == "advice":
        from .sentry import compile_routes

        return compile_routes(
            read(a.witness),
            visibility=a.visibility,
            price=a.price,
            delay_us=a.delay_us,
            deadline_us=a.deadline_us,
            measure_us=a.measure_us,
            launch_us=a.launch_us,
            herald=a.herald,
        )
    if a.cmd == "identify":
        from .identify import identify

        return identify(read(a.counts))
    if a.cmd == "holdout":
        from .holdout import test_policy

        return test_policy(
            read(a.program),
            read(a.counts),
            total=a.total,
            alpha=a.alpha,
            price=a.price,
            visibility=a.visibility,
        )
    if a.cmd == "forecast":
        from .contrarian import design, expected, learn_from_log
        from .game import classical
        from .pulses import fixed_ns, fresh_ns

        m, _ = design(a.seed, scale=6 if a.dense else 1, fill=int(a.dense))
        p = learn_from_log(m, a.episodes)
        c = classical(m)
        return dict(
            matrix=m,
            model=p,
            learned_expected=float(expected(m, p["policy"])),
            classical=float(c.rate),
            timing_upper=max(max(fixed_ns(m).values()), fresh_ns(m)) / c.weight,
        )
    if a.cmd == "audit":
        return audit(read(a.plan), read(a.counts))
    if a.cmd == "archive":
        return zurich(read(a.counts))
    raise ValueError("unknown command")


def main():
    a = parser().parse_args()
    try:
        if a.output and a.output.exists():
            raise FileExistsError(f"output exists: {a.output}")
        result = execute(a)
        body = json.dumps(result, allow_nan=False, indent=2)
        if a.output:
            with a.output.open("x", encoding="utf-8") as out:
                out.write(body + "\n")
        else:
            print(body)
    except (
        csv.Error,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        ArithmeticError,
        AttributeError,
        RecursionError,
        RuntimeError,
    ) as e:
        sys.exit("Blackout could not complete the operation. " + str(e))


if __name__ == "__main__":
    main()
