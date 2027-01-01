# Blackout

**Keep training quantum readouts after the processor goes offline.** Bring a record of settings and outcomes. Change the objective, fit another circuit, and test the improvement against what the measurements actually establish. If two candidates are still too close to call, Blackout can price the missing evidence and produce the next measurement circuit.

[Use your data](docs/operations.md) · [See the experiments](docs/experiments.md) · [Verify a result](docs/verification.md) · [Read the proofs](docs/joint.md) · [Original game](https://github.com/nazeeh111/Blackout/releases/tag/v1.0.0)

## Five minutes on a CPU

Python 3.11+ and NumPy. Use a fresh environment. No processor account, credentials or cloud service.

~~~sh
git clone https://github.com/nazeeh111/Blackout.git
cd Blackout
python -m pip install .
blackout memory --out memory-lab
blackout verify --log memory-lab/source.npz --from-study memory-lab \
    memory-lab/balanced memory-lab/skewed
~~~

Two bits are encoded in a signal. Each receiver may keep only one qubit or one classical bit. The request for one of the two original bits arrives **after** encoding. Blackout learns two local measurement circuits and checks them against every one-bit classical code.

On the default simulated archive, the learned qubit readout wins for equally likely requests. Change the first request's probability to 97% and a classical bit suffices even against the best possible single-qubit detector for that source. Both decisions use the same 1,024 attempts. Inspect `balanced/query-0.qasm` and `skewed/classical.json` under `memory-lab`. [Change the noise, angles and task](docs/memory.md).

To work with recorded IBM Fez and Torino results instead, run `blackout demo --out replay`. It asks for one missing setting on Fez, consumes only the matching **archived** outcomes and retasks the trained pair without another measurement. The separate Torino record admits a classical explanation. [Inspect the replay](docs/results.md).

## Train on measurements you already have

~~~python
from blackout import Circuit, Lab, verify_deployment
from blackout.datasets import ibm_parities

lab = Lab(ibm_parities("fez"))
decoder = Circuit(2).ry(1, "alignment").cx(0, 1).h(0)
loss = {"I": -.25, "Z0": .25, "Z1": .25, "Z0 Z1": -.25}

fit = lab.fit(decoder, loss, initial=[0.0])
choice = fit.select(lab)
print(fit.angles, choice.accepted, choice.comparison.lower)
print(verify_deployment(choice.export("decoder"), lab=lab))
~~~

The archive never measured YY. Both absolute losses depend on it, but with the same coefficient. Compiling their **difference** cancels it. Blackout trains on the remaining information and checks the choice over compatible physical states. The [example's analyser frame and independent-schedule controls](docs/results.md) matter when interpreting the angle.

Use `Shadows.from_qiskit` or `Shadows.from_pennylane` for your own measurements. For a fixed source, `Lab(log)` supports questions chosen after inspection. With an [untouched validation block](docs/replay.md), `Lab.replay` can also preserve the covariance of entire learned scores. Changes to the preparation, undeclared drift or missing attempts can invalidate reuse. A missing observable never silently becomes zero.

## Choose the next experiment

Use a real archived IBM Fez histogram to compare two ways to measure a 1% change in parity success. Charge 16 calibration copies per setting, eight more per job and half a copy per use of the entangling gate.

~~~sh
blackout sample fez-37-45-8dd900 --bases YY --out pilot.json
blackout price pilot.json --choose --gain '{"X0 X1":0.5,"Z0 Z1":-0.5}' \
    --detect .01 --budget 250000 --batch 250000 --calibration 16 \
    --overhead 8 --entangler .5 --out quote
blackout verify --log pilot.json --from-study quote quote/price.json
~~~

The pilot suggests a joint readout could be cheaper. The example quotes **12,710 additional measurements** for one joint setting versus **129,432** for separate readouts, before calibration. The calculation assumes a stable source and ideal detectors. It submits nothing. Change the gate surcharge to 10 in a fresh output directory and the product route wins. [Inspect the price, noise sensitivity and mathematical limits](docs/matched.md).

In [272 simulations with a paid pilot](docs/experiments.md#choose-the-instrument-from-a-paid-pilot), the chooser used 43,675 attempts on average including calibration and audit. Fixed product readout used 144,695 and sequential product readout used 76,119. The chooser detected 124 of 128 improvements and made two false approvals. Sequential product readout was cheaper when every copy disagreed.

## What is an entangling measurement worth?

Two candidate detectors might disagree very rarely. Measuring them on separate copies hides which copies would have revealed the difference. Blackout can compile a joint readout and, in a specific family, prove how many copies **any** local strategy needs.

~~~sh
python examples/joint_update.py --out pair-lab
blackout verify --log pair-lab/source.npz --from-study pair-lab \
    pair-lab/one-percent.json pair-lab/scenario-5.json \
    pair-lab/selection pair-lab/another-task.json
python -ISB scripts/check_frontier.py
~~~

For a 1% parity gain with disagreement at most 1% under the alternative, the ideal fresh-copy minima are **124,109 local** and **763 joint** at 1.25% false approval and 90% power. A one-CNOT readout attains the joint limit. The [integer checker](scripts/check_frontier.py) uses independent witnesses and no package imports. The [proof](docs/joint.md) states the measurement, signal and memory assumptions.

That specialized test missed all eight simulated improvements when disagreement rose to 5%. A [paired test](docs/matched.md#how-close-to-the-best-possible-measurement) now handles both signs. At a 5% disagreement ceiling it needs 6,164 ideal copies. Even an arbitrary collective measurement needs at least 6,129. The example runs a separate **adaptive** test that receives no rate information. It checkpoints the request, collects batches, exports a circuit and reuses the same outcomes for a third observable.

**If the processor can supply 10,000 copies but only 6,000 CNOTs**, the [mixed readout](docs/gates.md) for that same 5% scenario can use 4,035 local measurements and 5,965 Bell measurements. It also rules out fewer than 5,918 reserved CNOTs for the specified class of adaptive strategies. The two endpoints have separate checks.

~~~sh
python examples/gate_budget.py --out gate-lab
blackout verify --log gate-lab/initial.npz --from-study gate-lab \
    gate-lab/budget.json gate-lab/offer.json gate-lab/selection
~~~

![At 1% disagreement the adaptive joint test averaged 6,120 attempts including audit against 73,520 local. At full disagreement the local test won, 63,744 versus 133,844.](docs/adaptive.svg)

The chart shows simulated attempts, including failures and an independent audit. A specialist given the true rate was cheaper in every group. See the [per-trial results and controls](docs/experiments.md). With [`plan.schedule`](docs/scheduling.md), enter your own job and entangling-gate costs. Check a bound on expected spending alongside the full reservation **before** submitting anything.

## Where it helps

| Laboratory need | Entry point |
|---|---|
| Compare a new architecture, compute gradients or train with PyTorch | [Offline training](examples/offline.py) · [PyTorch](examples/pytorch_training.py) · [SDK adapters](docs/operations.md#qiskit-pennylane-and-pytorch) |
| Hand an operator just the circuits and recover after interruption | [File exchange](docs/exchange.md) · [Streaming counts](docs/stream.md) |
| Test a small improvement hidden by larger terms | [Conditional measurements](docs/envelope.md) · [Stratified blocks](docs/strata.md) · [Worked example](examples/validation.py) |
| Check if the instrument can distinguish the candidates at all | [Power, minimum caps and blindness](docs/power.md) |
| Compress two detector bits to one message | [Learned feedback on IBM Phoenix recordings](docs/phoenix.md) |
| Learn a receiver or correct an output mask | [Measurement menus](docs/receivers.md) · [IonQ Forte replay](docs/experiments.md#what-survived-hardware-replay) |
| Replace a measured one-qubit device with a small circuit mixture | [IBM Kingston and Phoenix trials](docs/process.md) · [Runnable example](examples/process_fit.py) |
| Fit a sixteen-qubit dynamics model or work with long Pauli strings | [Dynamics](docs/dynamics.md) · [Wide registers](docs/scaling.md) |
| Challenge a claim independently | [Verification](docs/verification.md) · [Research context](docs/research.md) · [Data provenance](docs/data.md) |

The core is `blackout-qml`, imported as `blackout`. For optional integrations install `python -m pip install '.[pennylane,qiskit,torch,data]'`. A measurement suffix must follow the supplied source preparation. Blackout never submits jobs on its own.

**Evidence boundary.** All hardware results are replays or projections. The full IBM Kolkata file was unavailable here. The reported sixteen-qubit learning curves are simulations. We have no fresh QPU result, universal shot-reduction factor or general computational advantage claim. The [experiments](docs/experiments.md) include the cheaper alternatives and cases where classical processing suffices.

[Contribute](CONTRIBUTING.md) · [MIT license](LICENSE) · [Data terms](NOTICE.md) · [Cite](CITATION.cff) · [Blackout 2.0](https://github.com/nazeeh111/Blackout/tree/v2.0.0)
