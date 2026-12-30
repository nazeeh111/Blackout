"""Freeze a fitted Bell decoder, transport its gates and audit on a separate schedule."""

import argparse
import json
from pathlib import Path

from blackout.demo import decoder


def run():
    results = []
    for device in ["fez", "torino"]:
        for bias in [0.0, 0.02]:
            trained, checks = decoder(device, bias_bound=bias)
            results.append(
                dict(
                    device=device,
                    bias=bias,
                    angles=trained.angles,
                    evaluations=trained.evaluations,
                    rejected=trained.failed_steps,
                    train_shots=24576,
                    audit_shots=24576,
                    comparisons=[
                        dict(
                            status=row.comparison.status,
                            lower=row.comparison.lower,
                            upper=row.comparison.upper,
                            source=row.comparison.source,
                            gain=row.update.for_source(row.update.source, 2).dump(),
                        )
                        for row in checks
                    ],
                )
            )
    return dict(
        kind="archived control projection",
        fresh_hardware_queries=0,
        calibration="unreported",
        references=["no adjustment in analyser frame", "ideal pi/4 alignment"],
        results=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    doc = run()
    if args.out:
        with args.out.open("x") as stream:
            json.dump(doc, stream, indent=2, allow_nan=False)
            stream.write("\n")
    for row in doc["results"]:
        print(
            row["device"],
            row["bias"],
            row["angles"],
            [(c["status"], c["lower"], c["upper"]) for c in row["comparisons"]],
        )
