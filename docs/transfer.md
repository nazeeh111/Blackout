# Which route applies to the data?

| Available evidence | First operation | Decision |
|---|---|---|
| Local X, Y or Z bases with per-wire bits | `Lab(Shadows(...))` | Test an update over compatible states |
| Only one signed product per setting | `Lab(ParityLog(...))` | Keep the single-site marginals unknown |
| Arbitrary calibrated planar settings or a two-control menu | `Trainer(archive, task)` | Compare against a classical or supplied incumbent |
| A balanced, fixed ZZ, ZX, XZ, XX schedule | `Portfolio(archive, looks=1)` | Fit a family of two-input tasks |
| Product probes followed by one unknown RX/ZZ layer | `dynamics.learn(inputs, logs)` | Export a model and evaluate on separate records |
| A fixed circuit family, local observable and compatible moments | `circuit.compile(words).energy(shadows)` | Train or differentiate offline |

A parity log need not be a complete shadow. A missing measurement is useful information about the limits of the experiment. If a register has never been observed in X, an X prediction can still be sharply bounded in a particular comparison by other physical constraints. The comparison marks every missing direct measurement.

## Match the source

A source identifier should capture the prepared state, device, physical wire map, measurement frame and validity window. Treat a new preparation, new routing or recalibration as a new source unless a predeclared error bound covers the change. A string alone cannot enforce this. Do not reuse a job under a different name. If the device executes a different basis, reconcile that run separately. An answer cannot be credited to the proposed measurement.

A supported change of architecture acts **after** the same quantum source. A trainable encoding before the source or a new physical process requires separate data. A frozen policy can be evaluated on a new source by explicitly compiling it against the new source's log. Never pool their counts under the earlier identifier.

## From one readout to two isolated controllers

```python
from blackout import Lab, Task
from blackout.datasets import bell

source = bell("fez-140-141-8dd900")
lab = Lab(source)
fit = lab.policies(pair=(0, 1))
print(fit.status, fit.comparison.lower, fit.comparison.missing)

different = Task([[4, 4, 1], [4, -4, 0], [0, 0, 60]])
fit_again = lab.policies(different)
print(fit_again.status, lab.costs)
```

Only an accepted policy replaces its reference. `fit.selected` always returns the deployable choice. A more general controller reference may already be quantum. Controller export writes one file per input that uses a measurement and separate JSON tables for both sides. No setting file prepares a new quantum source. Assign each local circuit to the corresponding delivered wire. Each agent reads its own signal, applies its own action and decodes its own bit with the agreed fresh shared sign. The score is computed later.

A source may fail to demonstrate a gain even if entanglement is present. `hold` does not prove a classical policy is optimal. `classical` requires a sufficient model-specific test. See [controller inference](inference.md).

## A concrete blind spot

```python
from blackout import Archive, Block, Setting, Contrast
from blackout.robust import blind_spot

log = Archive("example", "simulation", (
    Block("example", "zz", Setting(1000, 0., 0.), (750, 250)),
))
witness = blind_spot(log, Contrast(0., (0., 0., 0., 1.)))
print(witness["opposite"], witness["models"])
```

The models have identical probabilities at the logged product settings and can reverse the sign of the requested difference. The construction is a diagnostic for this model. Failure to construct a pair is inconclusive. It does not prove uniqueness.

## Further reading

- [The Pauli measurement contract and width theorem](lab.md)
- [Choosing local or joint experiments](design.md)
- [Estimating unknown dynamics](dynamics.md)
- [Connecting a lab and resuming a job](operations.md)
