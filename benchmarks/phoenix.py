"""Evaluate classical feedback on archived hardware readouts, then price a separate job."""

from __future__ import annotations

import argparse
import resource
import sys
import time
from pathlib import Path

from blackout import Decoder, Lab, verify_deployment
from blackout._io import write
from blackout.datasets import phoenix, phoenix_pair


def evaluate(folder, export=None):
    train = phoenix(folder / "postselection_phoenix_results.json")
    test = phoenix(folder / "bobfirst_phoenix_results.json")
    if (train.source, test.source) != (
        "ibm_phoenix-dbkcb6gnceqs73aljkfg",
        "ibm_phoenix-dbkcg0t6p51s73cmc3vg",
    ):
        raise ValueError("Wrong roles for the two calibration jobs")
    if export:
        export.mkdir(parents=True, exist_ok=False)

    hand = Decoder("readout", (0, 1, 1, 1), ((0, 0, 0), (1, 1, 1)))
    lookup = Decoder("frame", (0, 1, 2, 3), ((0, 0, 0), (1, 1, 0), (0, 1, 1), (1, 0, 1)))
    records = []
    for name, mix in [("balanced", (1, 1, 1)), ("frequent_z", (1, 1, 8))]:
        # The training job is the only input to all fitting methods. The
        # other job gives the held-out performance and empirical oracles.
        for approach, decoder in [
            ("constant_message", train.fit(bits=0, mix=mix)),
            ("one_frame", train.fit(bits=1, mode="frame", mix=mix)),
            ("one_readout", train.fit(bits=1, mix=mix)),
            ("one_hand", hand),
            ("two_frame", train.fit(bits=2, mode="frame", mix=mix)),
            ("two_hand", lookup),
            ("two_readout", train.fit(bits=2, mix=mix)),
        ]:
            versus = test.challenge(decoder, bits=1, against="frame", mix=mix)
            test.verify(versus)
            direct = test.challenge(decoder, bits=1, against="readout", mix=mix)
            test.verify(direct)
            records.append(
                dict(
                    task=name,
                    mix=list(versus.mix),
                    rival_bits=versus.bits,
                    against=versus.against,
                    method=approach,
                    bits=decoder.bits,
                    policy=decoder.dump(),
                    accuracy=versus.accuracy[0],
                    oracle_frame=versus.best[0],
                    oracle_readout=direct.best[0],
                    gain_interval=[versus.lower, versus.upper],
                    decision=versus.status,
                )
            )
            if name == "balanced" and approach == "one_readout" and export:
                result = versus.export(export / "compressed")
                verify_deployment(result, lab=test)

    # Task-restricted transfer diagnostic on the same jobs. No additional
    # physical copies. The learner scores only X and Z. No Y values enter.
    learner = train.fit(mode="frame", bits=2, mix=(1, 0, 1))
    y = test.challenge(learner, bits=1, mix=(0, 1, 0))
    test.verify(y)
    return dict(
        training_source=train.source,
        test_source=test.source,
        training_shots=train.cost,
        audit_shots=test.cost,
        alpha=test.alpha,
        tests=records,
        protected_mix={axis: list(test.window(train.fit(), axis=axis)) for axis in "XYZ"},
        frame_from_xz=dict(
            training_shots=sum(train.attempts[i] for i in (0, 1, 4, 5)),
            test_shots=sum(test.attempts[2:4]),
            matches_textbook=learner == lookup,
            test_y=y.accuracy[0],
        ),
    )


def costs(folder, export=None):
    records = []
    for tv in (0.0, 0.0001, 0.0005, 0.001, 0.002, 0.0025):
        # Charge all nine settings once. Each row asks a counterfactual
        # question about fresh readout quality; it is not a fresh trial.
        log = phoenix_pair(folder / "bellpair_phoenix_results.json", bias_bound=2 * tv)
        lab = Lab(log, budget=1000000, batch=1000000, anytime=True, tv=tv)
        q = lab.compare({"X0 X1": 0.5, "Z0 Z1": -0.5})
        lab.verify(q)
        price = lab.joint(q, gain=0.01)
        if price:
            lab.verify(price)
        records.append(
            dict(
                tv=tv,
                interval=[q.lower, q.upper],
                decision=q.status,
                disagreement=None if price is None else price.disagreement,
                sufficient=None if price is None else price.shots,
            )
        )
        if export:
            bundle = export / f"scenario-{round(10000 * tv)}"
            bundle.mkdir()
            log.save(bundle / "pair.json")
            lab.save(bundle / "study.json")
            q.save(bundle / "comparison.json")
            if price:
                price.save(bundle / "quote.json")
        if export and tv == 0.0:
            log.save(export / "pair.json")
            lab.save(export / "study.json")
            if price:
                price.save(export / "quote.json")
    return dict(source=log.source, archive=log.cost, additional=0, quotes=records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, help="Pinned directory containing the three original JSON files")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--export", type=Path, help="Optional private artifacts containing measurement records"
    )
    p.add_argument("--profile", type=Path)
    args = p.parse_args()
    if any(f and f.exists() for f in (args.profile, args.export, args.out)):
        p.error("Use new output paths")
    start = time.process_time()
    transfer = evaluate(args.data, args.export)
    mid = time.process_time()
    pair = costs(args.data, args.export)
    elapsed = time.process_time()
    doc = dict(format="blackout.phoenix/1", teleportation=transfer, pair=pair)
    write(args.out, doc)
    if args.profile:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write(
            args.profile,
            dict(
                cpu_seconds=dict(teleportation=mid - start, pair=elapsed - mid),
                peak_bytes=peak * (1 if sys.platform == "darwin" else 1024),
            ),
        )
    for row in transfer["tests"]:
        print(row["task"], row["method"], f"{row['accuracy']:.3%}", row["decision"])
    print("Archive attempts", transfer["training_shots"] + transfer["audit_shots"] + pair["archive"])


if __name__ == "__main__":
    main()
