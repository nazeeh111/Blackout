"""Acquire asynchronously on an explicit CPU source and verify the receipt."""

import numpy as np

from blackout import CHSH, Archive, Simulator, Trainer
from blackout.verify import check


def main():
    lab = Trainer(Archive("example", "simulation"), CHSH, budget=4096, batch=512)
    device = Simulator(0.88 * np.eye(2), yy=-0.88, seed=61)
    while request := lab.ask():
        print("Experiment", request.reason, request.shots)
        if lab.inspect().certificate:
            print("Variance bracket", check(lab.inspect().certificate))
        # On a lab queue, persist this token and store the external job
        # reference before invoking any potentially expensive operation.
        lab.resume(device(request))
    print(check(lab.dump()))
    print(lab.inspect().selected.dump())


if __name__ == "__main__":
    main()
