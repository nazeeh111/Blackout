"""Learn a short random circuit and check it on separately simulated inputs."""

import argparse
from pathlib import Path

import numpy as np

from blackout import ChannelDecision, ProcessLog, verify_deployment

POSITIVE = ("X0", "Y0", "Z0")
NEGATIVE = ("X1", "Y1", "Z1")
SOURCE = "simulation-hidden-link"


def measure(labels, seed):
    """An independent source. Only count tables leave this function."""
    rng = np.random.default_rng(seed)
    # An unknown Z rotation followed by a probabilistic phase flip.
    theta, visibility = 0.53, 0.75
    c, s = visibility * np.cos(theta), visibility * np.sin(theta)
    m = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    counts = {}
    for name in labels:
        v = m[:, "XYZ".index(name[0])] * (1 - 2 * int(name[1]))
        row = {}
        for axis, mean in zip("XYZ", v, strict=True):
            k = int(rng.binomial(1024, (1 + mean) / 2))
            row[axis] = {"0": k, "1": 1024 - k}
        counts[name] = row
    return counts


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    log = ProcessLog.from_counts(measure(POSITIVE, 337), source=SOURCE, predictive=True)
    fit = log.fit(rank=2, robust=False)
    train = fit.evaluate()
    saved = train.save(out / "train.json")
    print("Simulation training attempts", log.attempts(), "training gap", fit.gap)
    restored = ChannelDecision.load(saved, log=log)
    complete = log.with_counts(measure(NEGATIVE, 1183), source=SOURCE)
    test = restored.fit.evaluate(NEGATIVE, log=complete)
    test.save(out / "validation.json")
    audit = complete.verify(test)
    print("Including validation", audit["cost"], "gain over identity", audit["interval"])
    if test.status != "better":
        raise ArithmeticError("The replacement was not established")
    folder = test.export(out / "replacement")
    print("Checked", verify_deployment(folder, lab=complete)["branches"], "branches")
    control = restored.fit.evaluate(NEGATIVE, log=complete, reference=log.response())
    control.save(out / "against-linear.json")
    print("Against classical prediction", complete.verify(control)["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
