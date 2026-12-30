"""Optimize detector alignment despite a missing YY column.

Both controls and compiled circuits here use the recorded analyser frame.
See docs/data.md before composing a suffix on physical wires.
"""

from blackout import Circuit, Lab, Update
from blackout.datasets import ibm_parities


def main():
    data = ibm_parities("fez")
    lab = Lab(data)
    model = Circuit(2).ry(1, "angle").cx(0, 1).h(0)
    # Negative probability of 11 after decoding.
    loss = {"I": -0.25, "Z0": 0.25, "Z1": 0.25, "Z0 Z1": -0.25}
    fit = lab.fit(model, loss, [0.0], steps=160)
    print(fit.method, fit.angles)
    print("YY copies", data.coverage("Y0 Y1").matches)
    selected = fit.select(lab)
    print("Decoder change", selected.comparison.lower, selected.comparison.upper)
    print(selected.selected.qasm(measure=True))
    # Swap architectures without sharing fitted source estimates.
    alternative = Circuit(2).cx(0, 1).h(0)
    race = Update.between(data.source, selected.selected, alternative, loss)
    print("Try removing the alignment gate", lab.compare(race).status)


if __name__ == "__main__":
    main()
