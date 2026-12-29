# From a saved proof to physical measurements

The project runs without a quantum account. No new quantum job was submitted. Published frequencies, exact rational predictions, finite simulator counts and externally supplied counts remain separate evidence types.

## A local dry run

~~~sh
python3 -B -m blackout circuits results/hot.witness.json trial --shots 4096
python3 -B verify_circuits.py results/hot.witness.json trial
python3 -B -m blackout sample trial/plan.json --visibility 0.97 --readout 0.01 -o trial/cpu.json
python3 -B -m blackout audit trial/plan.json trial/cpu.json
python3 -B -m blackout archive data/zurich.json
~~~

The exporter verifies the proof, then creates a **new** directory containing a per-setting [OpenQASM 2](https://arxiv.org/abs/1707.03429) circuit, a plan and a zeroed counts template. A shot consumes one freshly prepared pair. The launch game has four nonzero settings, the polarity game seven. The quoted number of shots is per setting. Read the printed total before allocating a processor budget. No network request is made.

The standalone [circuit checker](../verify_circuits.py) reads the literal exported gates. It recognizes only this two-qubit circuit form, verifies every local rotation against the witness, checks that a command stays fixed across remote inputs and sums both probability amplitudes before comparing the four probabilities. This verifies the mathematical program within numerical tolerances. It cannot verify compilation on a particular device.

Nova is qubit 0 and Sol qubit 1. Counts follow the string order **Sol Nova** with columns 00, 01, 10, 11, as in [Qiskit bit ordering](https://quantum.cloud.ibm.com/docs/en/guides/bit-ordering). Record each setting by the exact plan ID. The importer refuses negative, missing, duplicate, reordered-header and wrong-total records. A header cannot prove that the upstream wiring was correct. Confirm the convention with asymmetric calibration states before a physical job. Both halves and both outcomes must be counted.

The independent CPU reference applies Hadamard, controlled X and the two real Y rotations to four amplitudes. It checks every predicted setting probability against the rational axes. The sampler mixes the ideal state with uniform white noise, then applies independent readout flips. At visibility 0.97 and a 1% error on each read, effective contrast is about 93.16%, below the polarity witness's 94.55% threshold. This is an illustrative model, not device calibration.

An optional adapter in [tools/circuit_crosscheck.py](../tools/circuit_crosscheck.py) targets [Qiskit Statevector](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.quantum_info.Statevector) or [Cirq simulation](https://quantumai.google/cirq/simulate/simulation). It constructs the circuits from the plan on a local CPU. It requires the corresponding third-party package. This adapter was not validated in the release environment. The standard-library gate simulation was tested.

## How to record a physical experiment

1. Choose the witness, setting counts, noise controls, abort criteria and data exclusions before looking at results. Calibrate both bit orders. Include a separable-state control. Forecast the shot budget using the smallest advantage that would matter.
2. Import the QASM circuits on an approved processor. Check the compiled qubit mapping, timings, gate count, reset policy, measurement crosstalk and calibration window. Check every exported setting. Save the raw counts with backend identifier, time, provider job ID and the plan. A single chip tests preparation and rotation quality. Its controller knows both angles.
3. Populate the template with the unfiltered counts, actual job ID and backend name. Keep the source label `external-unverified`. Run the same audit command with that file. A self-reported job ID is not independent evidence. The descriptive 95% interval uses weighted Hoeffding bounds for independent shots. It is not a test robust to hardware memory or adversarial setting choice.
4. For the timing claim, replace the centralized entangler with a distributed source. Verify the herald precedes the inputs. Use separate setting generators with recorded latencies, enforced isolation and immutable local output deadlines. Include lost trials with a precommitted fallback. Test a sweep of storage times at both endpoints and log the rate of usable pairs including failures. Record chronological evidence for independent analysis.

The two-beat schedules also require a classical constant on unused coordinates. A batch of joint circuit results alone cannot test when an actor committed an earlier bit. Do not treat a sampler, a circuit emulator or the historic projection as evidence of a fresh, loophole-free timing experiment.

## Historic data

[Simon Storz's thesis](https://www.research-collection.ethz.ch/server/api/core/bitstreams/006af2cc-e045-4e0d-9e40-ec134158de21/content#page=136) reports 1,048,576 trials. Compute each conditional correlation as the difference between the numbers of matching and opposite outcomes divided by the row total. Add the 00, 10, 11 correlations and subtract 01. This gives 2.0747244691, consistent with the [Nature publication](https://www.nature.com/articles/s41586-023-05885-0). Giving all settings equal weight yields 75.93405586% wins. The 0.00321 maximum empirical variation of a marginal is a finite-sample diagnostic. It is neither an exact signalling channel nor proof of absence of one. The original authors' physical and statistical analysis is distinct from this reanalysis.

## A second check on real counts

We also recomputed response tables from 98,304 archived Fez and Torino outcomes. The [two-setting compiler](instruments.md) freezes one set of instructions on one schedule and checks it on a different schedule. Its score is a projection. To challenge a physical storage device with fresh decisions, use the [timing protocol](protocol.md).

## Spacing the calls

An apparent memory advantage can disappear when a faster competitor may answer anywhere in a response window. The [calendar stress test](windows.md) borrows two published Zurich timing figures to illustrate that problem. The test uses hypothetical calls and does not modify the conclusion of the original experiment.
