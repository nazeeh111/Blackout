"""Reduce the simulator's full records to one numerical row per decision."""

import argparse
import csv
import json
from pathlib import Path


def table(src, dest):
    doc = json.loads(Path(src).read_text(encoding="utf8"))
    if doc["format"] != "blackout.access-study/2":
        raise ValueError("Use the second-cohort protocol")
    with Path(dest).open("x", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            "seed family sensors method training calls audit_hits first status lo hi cl cu ceiling trained qubit classical bit send parity guess wrong miscovered".split()
        )
        for row in doc["records"]:
            for method, item in sorted(row["methods"].items()):
                for choice in item["decisions"]:
                    code = choice["code"]

                    def compact(x):
                        return format(x, ".12g")

                    writer.writerow(
                        [
                            row["seed"],
                            row["family"],
                            row["sensors"],
                            method,
                            item["training"],
                            item["calls"],
                            item["audit_hits"],
                            choice["first"],
                            choice["status"],
                            *map(
                                compact,
                                [
                                    *choice["trained"],
                                    *choice["classical"],
                                    choice["best_qubit_upper"],
                                    choice["population"],
                                    choice["optimal_qubit"],
                                    choice["optimal_bit"],
                                    choice["bit"],
                                ],
                            ),
                            code["send"],
                            int(code["parity"]),
                            code["guess"],
                            int(choice["wrong"]),
                            int(choice["miscovered"]),
                        ]
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    table(args.records, args.out)
