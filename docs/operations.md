# Working with a lab

The runtime requires Python 3.11 or later and NumPy. The command and core library are local. They never search for credentials, submit jobs or replay failed hardware calls automatically. Use a user-supplied callback for automatic continuation.

## Five-minute run

~~~sh
blackout demo --out replay
blackout verify replay/forecast.json replay/comparison.json replay/torino.json
~~~

The command starts with YY and ZZ. It saves the proposal, reloads its checkpoint and consumes a matching pre-existing XX block. Open `replay/measure.qasm` to see what the basis request would run after state preparation. `replay/controllers` and `replay/retasked` contain independent controller deployments. These are projections from public records. The command does not physically execute either policy.

## Import measurements

The first column always addresses wire 0. Each Pauli setting is an integer, with 0 for X, 1 for Y, 2 for Z. A bit of 0 means positive eigenvalue and a bit of 1 means negative. A missing bit is −1. The strict API does not accept already postselected, normalized frequency estimates in place of integer counts.

~~~python
from blackout import Shadows, Parities, ParityLog

shots = Shadows(
    bits=[[0, 0], [1, 1], [0, -1]],
    bases=[[0, 0], [0, 0], [2, 2]],
    source="run-group-A", run="preparation-1",
    calibration_shots=32, bias_bound=0.02,
)
shots.save("probe.npz")
assert Shadows.load("probe.npz").digest == shots.digest
~~~

The archive uses numerical arrays, metadata and a content digest. Loading never enables pickle. `Shadows.load("probe.npz")` reads a log. `split(at)` works on genuine shot order. It carries origin intervals and charges calibration on one side. Splitting an expansion of aggregate histograms is prohibited because their within-batch order is synthetic. Supply independent measurement runs in that case. Use `schedule="adaptive"` if settings depended on previous outcomes. Then fixed-log confidence tests reject the archive. Use Lab instead.

For an observable-only log, provide one product total per batch. The following example contains no single-site information.

~~~python
from blackout import Lab, Parities, ParityLog

history = ParityLog(
    "pair-A", 2, (Parities("old-17", "Z0 Z1", 991, 9),)
)
lab = Lab(history, budget=2048, batch=1024, calibration_shots=16)
question = lab.compare({"X0 X1": 1, "I": -0.60})
print(question.status, question.missing)
~~~

In the following examples `I` is a known constant offset. A positive gain favors replacement. Queries may specify an improvement margin. Circuit losses use old minus new by convention.

## Ask once and resume

~~~python
ticket = lab.ask(question)
if ticket is not None:
    print(ticket.token, ticket.basis, ticket.shots)
    print(ticket.qasm())
    lab.save("pair-pending.json")
    lab.forecast.save("forecast.json")
~~~

`budget` counts additional attempts including calibration. `batch` caps the number of measured attempts in each request. `allowed=[(0,0),(1,1),(2,2)]` restricts the device menu. The configuration is fixed for the life of the lab. The default additional budget is zero. No request means the existing decision is sufficient, the available batch cannot improve the guaranteed width, or the remaining budget or coverage is insufficient. Always inspect the comparison status.

A request is a **measurement suffix**. Prepare the matching state first. Respect physical wire order. The exported OpenQASM declares its own register. Compose the corresponding circuit object or insert its operations on your prepared register. Running a suffix on freshly reset qubits measures a different source.

For an exact restart, record the original `ticket.token` in your submission journal. Use `Lab.load(path, history, expected=token)` to reject a different pending assignment, even for the same source. For a product, paired or mixed test you can instead use `expected=offer` with the price you approved. That checks the experiment but allows a different random draw for the same price. Use the token to distinguish those draws. The study retains the selected price privately while waiting for measurements and checks the assignment against it on load. Retain the source, journal and price separately.

Product, mixed and stratified collectors run jobs in order. On restart they first replay the saved assignment and every recorded job. A gap before a later receipt, a missing assignment or a receipt past a stopping point stops collection. Reconcile the original provider IDs before continuing. A process can still stop between submission and receipt, so the callback must deduplicate by job token. Use one writer per study.

A histogram has one binary key per observed bit string with the highest wire first. The requested basis vector lists wire 0 first. In a two-wire example, key `10` means wire 1 returned one and wire 0 returned zero.

~~~python
from blackout import Lab

restored = Lab.load("pair-pending.json", history)
ticket = restored.ask()               # same token, no submission
# Replace these illustrative counts with the actual matching histogram.
reply = ticket.reply({"00": 511, "11": 511}, lost=2, job="external-19")
updated = restored.resume(reply)
restored.save("after.json")
print(updated.status, updated.lower, updated.upper, updated.costs)
~~~

A one-term request also accepts `ticket.reply_parity(plus, minus, job=..., lost=...)`. This adds only that product. The source string, token, job identifier, scheduled attempts, calibration cost and erasures are checked. The exact basis and precommitted score are in the ticket. Hardware provenance is your responsibility. If a run failed after all attempts were scheduled, submit the full loss count. To repeat an interrupted submission, reconcile its token with the lab queue first. Never charge or ingest the same job twice.

For callback operation, `lab.run(question, acquire, checkpoint="study.json")` invokes only the supplied `acquire(ticket)`. It must persist the mapping from token to external job and return a previous receipt on retry. Blackout saves the pending token before calling it. A crash between physical acquisition and local receipt storage requires external reconciliation. Keep a single writer per checkpoint. The package cannot implement exactly-once behavior for an arbitrary remote backend.

## Resume optimization after each return

Use a Run when you want to train again on each new batch. It saves the training recipe, experiment ledger, pending score and fit history. The original circuit is the fixed reference. For a policy the exact classical strategy is the reference. A return evaluates the frozen proposal first and then refits on the updated evidence.

~~~python
from blackout import Lab, Run, Circuit

study = Lab.empty(1, source="probe-A", budget=1024, batch=512,
                  provenance="simulation")
model = Circuit(1).ry(0, "rotation")
training = Run.circuit(study, model, "Z0", initial=[0.0])
job = training.ask()
training.save("training.json")

# Simulated return for this example only. The lab normally stores this
# response in its external job journal and reconciles by job.token.
restored = Run.load("training.json", study.initial)
pending = restored.ask()
assert pending.token == job.token and pending.basis == (2,)
answer = pending.reply({"0": 502, "1": 10}, job="simulation-01")
selected = restored.resume(answer, checkpoint="training.json")
print(restored.prior_comparison.status, selected.accepted)
restored.export("readout")
~~~

On a flat initial objective, the circuit trainer can try up to eight single-angle half-turns on CPU to obtain a nontrivial rival. The local controller optimizer can propose actions without complete tomography. Neither exploratory step bypasses comparison. The optimization is local and may still miss a useful update. Every acceptance is conditional on the measurement contract.

Use `Run.policy(lab, task)` for the controller route. The method `training.run(acquire, checkpoint="...")` continues until acceptance, abstention or budget exhaustion. A predeclared backend must implement idempotence by token. Use a single writer and a fresh output path.

For commands `blackout policy` and `blackout fit`, the stage includes a training.json file in addition to the raw lab checkpoint. Passing the directory to `blackout resume` automatically refits and exports a new selection. It also stores the original proposal's updated comparison separately. To keep testing only the frozen pair, pass the raw study.json file explicitly.

## Find a size from a desired precision

~~~python
from blackout import Lab
from blackout.verify import check

study = Lab.empty(1, source="calibrated", batch=2048, budget=3000,
                  calibration_shots=15)
proposal = study.minimum(study.compare({"X0": 1.0}), width=0.35)
print(proposal.status, proposal.shots, proposal.total)
print(check(proposal.dump()))
if proposal.forecast is not None:
    request = study.reserve(proposal)
~~~

This example returns 332 measurement attempts plus 15 calibration attempts. The certificate is for one predeclared score with the [specified worst-case width](lab.md). The demonstration uses the Hoeffding width envelope, zero TV error, and no erasures. It does not prove that 332 is the fewest copies that any statistical method could use or that the true gain differs from zero.

- **satisfied** means the existing interval meets the target.
- **minimum** includes a feasible upper witness and a stricter-than-target lower witness at the preceding batch size for the specified criterion.
- **feasible** gives a valid proposal but leaves a gap in the lower search.
- **insufficient** means the lower witness rules out the whole current batch limit.
- **undetermined** means the numerical search lacked a decisive witness.

Preview without reserving using `lab.plan(question, shots=...)`. The optimizer handles one basis per round. Repeat after a return for multi-basis experiments. If a setting has different cost from another setting, run restricted menus separately and compare full costs. The current optimizer assumes a common setting price.

## Retask a saved experiment from the shell

~~~sh
blackout sample fez-37-45-8dd900 --out archive.json
blackout compare archive.json --gain '{"X0 X1": -1, "I": -0.85}' \
  --allowed XX YY ZZ --budget 2048 --batch 1024 --out first
~~~

Use the emitted token and source in your lab's JSON return. Supply `job`, `counts` and optional `lost`. All scheduled shots must reconcile. The following commands assume a valid returned file and a completed stage without a pending request.

~~~sh
blackout resume archive.json first actual-return.json --out second
blackout policy archive.json --from-study second/study.json \
  --task '[[4,4,1],[4,-4,0],[0,0,60]]' --out new-task
~~~

The example `sample` data are historical. Do not append new hardware observations under a historical label unless the same-source and error assumptions are actually justified. For a self-contained archived run use the built-in demo. Ask `blackout --help` and `blackout fit --help` for the complete option set.

## Qiskit, PennyLane and PyTorch

Install only the integration extras you need from the source root.

~~~sh
python -m pip install '.[qiskit,pennylane,torch,data]'
~~~

~~~python
from blackout import Shadows
from blackout.integrations import from_qiskit, from_pennylane

# Use one histogram per *fixed* recipe, with one classical register.
data = Shadows.from_qiskit(
    [{"00": 923, "11": 101}], [[0, 2]],
    source="pair-A", run="sampler-1",
)
# For a Qiskit primitive, pass the classical register's get_counts() result.
# For a PennyLane ClassicalShadow or a (bits, recipes) pair, use
# Shadows.from_pennylane(shadow, source="pair-A", run="capture-1").
~~~

`from_qiskit(qc)` accepts an unmeasured circuit and simple named parameters. `from_pennylane(tape, trainable={(0,0): "angle"})` maps the specified operation and parameter positions. Freeze the remaining scalar parameters. The gate set includes RX, RY, RZ, XX, YY, ZZ rotations, CX, CZ and H. Lower unsupported controls before import. Measurements, feedback, pulse schedules, arbitrary parameter expressions and noise channels are outside the compiler. Explicitly specify the final measured observable.

Use `circuit.qiskit(values, measure=True)` to obtain a circuit for local composition. Inside a PennyLane QNode call `circuit.pennylane(values)` to queue gates while preserving tensor-valued angles. `objective.torch()` returns a differentiable first-order scalar loss callable. It runs the gradient on CPU in float64 and converts it back to the tensor's device and precision. No remote circuit execution occurs in backward. Higher-order PyTorch gradients are unsupported.

See [the training example](../examples/classifier.py) and [optional integration tests](../tests/test_adapters.py) for end-to-end usage.

## Choose the right purchase

Start with `current = lab.compare(update)`. Check `current.status`. A positive certificate favors the candidate. If it is unresolved, the next question determines the API.

| Laboratory question | Call | What it provides |
|---|---|---|
| Is this task possible from an untouched block? | [`Lab.replay`](replay.md) | Freeze one or more directions on a pilot, then transfer their joint evidence to other models |
| Which single basis could most shrink the interval? | `lab.plan(current)` | A precommitted score and a prospective worst-case width bound |
| Is a smaller batch insufficient for this width? | `lab.minimum(current, width=.2)` | An upper price and an exclusion proof when available |
| Which fixed instrument is worth its price? | [`lab.readout(current, gain=.01, entangler=.5)`](matched.md) | Compare product and joint bills, use old measurements and decline when the target is unreachable |
| What sample cap gives power to detect a specific improvement? | [`lab.power(current, gain=.1)`](power.md) | A fixed test, sometimes an exact minimum or a pair of indistinguishable states |
| Can I stop when the gain is clear? | [`lab.validation(current, gain=.1, balanced=65536)`](envelope.md) | A short test when supported, optional [stratification](strata.md), then a priced fallback |
| Can two measurements expose the disagreement directly? | [`lab.joint(current, gain=.01, adaptive=True)`](joint.md) | An explicitly entangling readout and its conditional power limit |
| How many entangling gates are necessary? | [`plan.gate_budget(copies=10_000).refine()`](gates.md) | A lower limit, and a fixed mixed design when verified |
| How big should each submission be? | [`plan.schedule(overhead=8, entangler=1)`](scheduling.md) | A job size, conditional mean cost bounds and the full reservation |
| How do I decide when to use a classical bit? | [`lab.random_access()`](memory.md) | Two local readouts and a verified resource comparison |
| Can I hand off just the experiments? | [`blackout validate`](exchange.md) | A resumable folder of portable readout jobs |
| Can I reproduce a decision from private measurements? | `lab.verify(document)` | The arithmetic checks plus reconciliation against the archive and job receipts |

Enable `anytime=True` before starting a study for interruptible jobs. `Run.collect(acquire, chunk=128, checkpoint="training.json")` refits at complete prefixes. `acquire` receives one physical job and must be idempotent by token. For a validation of one frozen proposal, `test.run(acquire, checkpoint="validation.json")` accepts the same style of callback. Both interfaces keep adjacent job receipts. Keep the original checkpoint together with its `.jobs` directory across interruptions. After calling `load`, pass the same checkpoint path again when continuing automatically.

### A quote from the command line

~~~sh
blackout price probe.npz --gain '{"X0":0.4,"Z0":0.6}' \
   --detect .20 --miss .10 --budget 2000 --batch 2000 --out quote
blackout verify quote/price.json --log probe.npz --from-study quote
~~~

The two-wire probe in the import example provides only a few observations. On a different source the decision may already be resolved. `price` expects an unresolved comparison. Add `--reserve` with a **new** output path to commit the randomized allocation and write one QASM file per nonempty term. A returned list in `jobs.json` order must have one object per job with its token, source, job ID, count dictionary and optional lost count. Use `blackout resume probe.npz quote returns.json --out after-quote` on the actual reserved directory. For exchanges spanning several stops and files, use [the portable workflow](exchange.md).
