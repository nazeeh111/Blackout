# Blackout

**Train quantum readouts while the processor is offline.** Change the task, fit a circuit to the same source, and find out whether the measurements you already paid for justify the update. If the evidence is inconclusive, Blackout can choose the next detector setting and show why a smaller batch may be insufficient.

[Try the lab](#five-minute-replay) · [Use your own data](docs/operations.md) · [Inspect results](docs/results.md) · [Check the mathematics](docs/lab.md) · [Original release](https://github.com/nazeeh111/Blackout/releases/tag/v1.0.0)

## Five-minute replay

Python 3.11+ and NumPy. No credentials, API keys or quantum hardware. Install in a fresh environment from a checkout.

~~~sh
git clone https://github.com/nazeeh111/Blackout.git
cd Blackout
python -m pip install .
blackout demo --out replay
blackout verify replay/forecast.json replay/comparison.json replay/torino.json
blackout verify replay/controllers replay/retasked
~~~

The demo uses real **archived** IBM measurements. The source is a pair of qubits on Fez. The goal is to learn two controllers that cannot communicate during a decision. They each receive one private input. Their classical limit on the first task is exactly 75%.

![Gain over the classical policy for the same Fez rival. The interval moves from −0.72 to +9.05 points before XX to +4.27 to +8.14 points after XX.](docs/demo.svg)

| At this point | What the lab decides |
|---|---|
| 4,096 existing YY and ZZ trials | Keep the classical controller. A rival's gain could be anywhere from −0.72 to +9.05 percentage points. |
| One new request | Choose XX among three available bases, save a checkpoint and consume 2,048 matching archived results. |
| Refit | The lower endpoint of the gain is now +4.30 percentage points under the measurement model. |
| Change the reward matrix | A different policy clears its own classical limit without another shot. |
| Try a separate Torino record | The recorded menu admits a classical explanation. Skip the quantum controller. |

Open `replay/measure.qasm` for the requested readout. The `controllers` and `retasked` directories contain local OpenQASM circuits and separate decoding tables. A measurement circuit runs **after** the corresponding source preparation. This replay never submits a job.

## The question that saves a measurement

A lab wants to compare two Bell decoders. Its archive never measured YY. Both absolute scores depend on YY, but its coefficient is identical in the two circuits. Blackout cancels that term before planning, learns a rotation, then tests its improvement over every remaining compatible source state.

~~~python
from blackout import Circuit, Lab
from blackout.datasets import ibm_parities

lab = Lab(ibm_parities("fez"))
decoder = Circuit(2).ry(1, "alignment").cx(0, 1).h(0)
loss = {"I": -0.25, "Z0": 0.25, "Z1": 0.25, "Z0 Z1": -0.25}

fit = lab.fit(decoder, loss, initial=[0.0])
choice = fit.select(lab)
print(fit.angles, choice.accepted, choice.comparison.lower)
choice.export("decoder")
~~~

The exported circuit uses the [recorded analyser frame](docs/data.md). Try a different architecture with `Update.between`. A positive result against an uncorrected readout does not imply an improvement over the known ideal angle. The [independent-schedule comparison](docs/results.md) tests both.

## What if the archive really is missing something?

~~~python
from blackout import Lab
from blackout.verify import check

lab = Lab.empty(1, source="probe-A", batch=2048, budget=3000,
                calibration_shots=15)
question = lab.compare({"X0": 1.0})
plan = lab.minimum(question, width=0.35)

print(check(plan.dump()))             # 332 measurements + 15 calibration
request = lab.reserve(plan)
lab.save("pending.json")
print(request.qasm())
~~~

To refit after each return, use [Run.circuit or Run.policy](docs/operations.md#resume-optimization-after-each-return). The plan includes a precommitted score to calculate from the returned bits. To challenge its size, Blackout searches for two physical states that still make different predictions under a smaller budget. The minimum applies to a [specific worst-case interval criterion](docs/lab.md). A real processor may return a tie. Save and reconcile the request token before submitting a job. [Return counts and resume](docs/operations.md).

## What has been demonstrated?

- **Sixteen archived source sessions.** Blackout selected 16,384 additional shots versus 65,536 for restarting and 32,768 for retaining YY and ZZ and always adding XX. With the original shots and held-out checks included, the comparison with restarting is 278,528 versus 327,680. Mean projected scores were 80.19% and 80.29%. A specialized analytic method matched the decisions. Historical calibration overhead is unknown.
- **Independent simulations.** On 24 new sixteen-wire trials, the mean prediction error on new inputs was 0.0206 for a single-site fit, 0.0169 for a weighted fit and 0.0140 after a likelihood correction on the same data. The correction used more CPU time. In a separate 96-campaign simulation with noisy evaluation and early stopping, reuse cost 32,122 attempts per campaign including the audit versus 154,530 for retraining. Both met the same accuracy target.
- **Limits.** All processor results are archived-data projections. The full Kolkata HDF5 archive was unavailable during development. There is a [local adapter](docs/data.md) and a one-wire consistency check on published summaries. No general hardware speedup or quantum computational advantage is claimed.

The core methods have [derivations](docs/design.md), [independent checkers](docs/verification.md), [benchmark code](benchmarks) and [per-trial records](results). The [research notes](docs/research.md) compare their scope with classical shadows, predictive surrogates, directional gradients and quantum backpropagation.

## Choose a workflow

| Need | Entry point |
|---|---|
| Change the task on a Pauli archive | [Offline training and retasking](examples/offline.py) |
| Connect PennyLane, Qiskit or PyTorch | [Adapters and installation](docs/operations.md) · [PyTorch training](examples/pytorch_training.py) |
| Optimize a circuit or classify an unknown input | [Decoder](examples/circuits.py) · [Classifier](examples/classifier.py) |
| Relearn local policies from nonstandard control labels | [Observation models](docs/transfer.md) · [Adaptive controller](examples/planar.py) |
| Fit a sixteen-qubit dynamics model | `blackout learn --engine refine --out chain-fit` · [Dynamics guide](docs/dynamics.md) |
| Decide whether joint readout pays for itself | [Product versus Bell designs](docs/design.md) |
| Independently reproduce the comparisons | [Results and commands](docs/results.md) |

All guarantees require compatible copies and declared measurement errors. The Pauli solver scales exponentially in the number of independent retained Pauli labels. The wide-circuit engines exploit locality or a specified commuting layer. See [inference assumptions](docs/inference.md) and [data provenance](docs/data.md) before applying either to a lab record.

## Project

The Python package is **blackout-qml**, imported as **blackout**. Install from this repository. The command `blackout --help` lists the offline workflows. [Contributing](CONTRIBUTING.md) · [MIT license](LICENSE) · [Data notices](NOTICE.md) · [Citation](CITATION.cff)

Blackout 2 is the training library. The original game, coordination experiments and downloads remain at [v1.0.0](https://github.com/nazeeh111/Blackout/tree/v1.0.0).
