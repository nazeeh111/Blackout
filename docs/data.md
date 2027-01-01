# Measurement records and provenance

The installed examples work offline. Blackout includes small derived parity tables and a published aggregate count table. It does not bundle raw laboratory inputs, private job records or credentials. All trial counts are preserved, including data that did not lead to a useful quantum policy.

## Native Pauli records on IBM Fez and Torino

The four Bell-state CSVs and four rotated-control CSVs come from the [public repository by Pal, Karoliya, Sharma and Podila](https://github.com/ramkrip/qubitbellchsh/tree/9a9f0f62118006b32767882374d22331c58180e8) associated with [their study of preparation nonstationarity](https://arxiv.org/abs/2601.08290). Use that revision. Each [Pauli fixture](../src/blackout/fixtures/bell.json) and [control fixture](../src/blackout/fixtures/ibm.json) lists the exact upstream filenames, Git blob IDs, SHA-256 values and the transformation to equal-output counts. The importers recompute those IDs and compare the full derived structures. They never execute downloaded code.

From a source checkout with a locally available copy of the upstream data, use

~~~sh
python scripts/prepare_bell.py /path/to/qubitbellchsh
python scripts/prepare_ibm.py /path/to/qubitbellchsh
~~~

Keep original byte order and line endings. A different existing output is refused. The default targets are the installed fixtures. To review a new generation separately, supply `--output` with a fresh filename.

- **315 equal-axis and mixed-axis blocks** of 2,048 shots each, 645,120 shots in total. The four files identify 16 preparation sessions across two device names. Some physical pairs recur. Each session includes five repetitions of ZZ, YY and XX. One archive also has XZ, XY and YZ. The [cross-basis study](../benchmarks/protocol.md) uses only a declared subset. The session ID is a device and pair label plus a source file identifier. No state-preparation label is passed to the optimizer.
- **96 rotated-control blocks** of 1,024 shots each, 98,304 shots in total. Each device and schedule has four settings with six repetitions. The control labels identify distinct acquisition schedules. The finite-menu interpretation is the default. In the calibrated alternative, the left frame uses Z and X. The right frame has Z at $+\pi/4$ and X at $3\pi/4$. The recorded $-\pi/4$ reading is therefore **minus** that X. The adapter reverses this sign, leaving the shot count intact. The resulting decoder is in this frame. To compose it on physical wires first rotate wire 1 by $-\pi/4$ about Y.

An equal/different pair establishes a product mean. It contains no individual readout information. For instance the Fez and Torino decoder loss is minus the probability of output 11 after a local alignment followed by CX and H. Its expansion before readout contains YY, which these rotated-control tables lack. YY has the same coefficient under every alignment, so it cancels in a comparison. An absolute fidelity would still require more evidence.

### Limits on interpretation

The reported schedules are archival. A matching archived batch simulates a return from a laboratory queue. It does not establish that the device would behave the same way under the counterfactual order. The source paper itself concerns nonstationarity. Different sessions are never pooled to claim one stationary state. A frozen model may be transported to a disjoint schedule and scored under that schedule's own constraints. Repeated devices, uncertain drift, angle rounding, readout noise and unreported calibration overhead limit any economic inference. No separated-lab Bell experiment or fresh hardware execution is claimed.

## Zurich aggregate

The [sixteen cell totals](../src/blackout/fixtures/zurich.json) are credited to Simon Storz, *Non-local Physics with Superconducting Circuits*, [Table 5.5, page 125](https://www.research-collection.ethz.ch/server/api/core/bitstreams/006af2cc-e045-4e0d-9e40-ec134158de21/content#page=136), associated with [the published experiment](https://doi.org/10.1038/s41586-023-05885-0). They account for 1,048,576 trials. Blackout retains the four setting labels and four outcome counts per setting. No per-shot sequence is recoverable. The menu example is an in-sample analysis. Do not treat the summary as a new train/test split.

## Sixteen-qubit IBM Kolkata dynamics

The [paper by Jerbi et al.](https://arxiv.org/abs/2303.12834), the [PennyLane tutorial](https://www.pennylane.ai/demos/tutorial_learning_dynamics_incoherently) and the [pinned public dataset guide](https://github.com/XanaduAI/pennylane-datasets/blob/c9e2253ecf96b9f7751082c59fa9839e97dbf0a6/content/other/learning-dynamics-incoherently/using_this_dataset.md) define this case. The [dataset metadata](https://github.com/XanaduAI/pennylane-datasets/blob/c9e2253ecf96b9f7751082c59fa9839e97dbf0a6/content/other/learning-dynamics-incoherently/meta.json) identifies [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The original authors are Sofienne Jerbi, Joe Gibbs, Manuel S. Rudolph, Matthias C. Caro, Patrick J. Coles, Hsin-Yuan Huang and Zoe Holmes.

The numeric adapter only reads two input statevectors, the bases and the bits. It ignores Hamiltonian coefficients, fields, model gates and any pickled instructions. It expects 280,500 rows of 16 bits and 16 bases per probe. Wire 0 is first and uses PennyLane statevector order. The input must factor into pure one-qubit states. Unexpected shape or encoding is an error.

For a trusted local file, install the data extra and run

~~~sh
python -m pip install '.[data]'
blackout learn --kolkata /path/to/learning-dynamics-incoherently.h5 --engine weighted --out kolkata-fit
~~~

For a dataset already loaded with PennyLane, use

~~~python
from blackout.dynamics import kolkata, learn
inputs, logs = kolkata(dataset)
train, audit = zip(*(q.split(224400) for q in logs), strict=True)
model = learn(inputs, train, engine="weighted")
~~~

The reader validates the numerical schema. It does not authenticate the origin of a local file. The command records a content digest. A user-provided file stays local. Consume HDF5 only from trusted sources. The optional CI exercise constructs schema-compatible arrays to test integration. It cannot substitute for evaluating the original archive.

### Exactly what was evaluated here

The full archive was unavailable in the development environment. The reported sixteen-qubit learning curves are generated CPU experiments. No full Kolkata fit, reduction in physical Kolkata shots, or experimental process reconstruction is claimed.

A **separate published-summary check** uses the tutorial's first-probe, first-wire local shadow matrix after 10,000 samples. Converting the matrix to Bloch coordinates gives approximately $(-0.6216,-0.5448,-0.2622)$. The dataset guide gives an all-rows Z shadow estimate of $-0.26416043$. Under the uniform Pauli inverse-channel convention, multiplying by the number of shots and dividing by three recovers the signed Z totals. Display rounding allows a unique integer for each, $-874$ and $-24699$. If the two public summaries refer to the same file revision and order, the remaining 270,500 rows imply a Z estimate of $-0.2642329020$.

[The example](../examples/kolkata_projection.py) trains an executable two-wire purification of the first marginal with a single auxiliary qubit. The fitted Z differs from the implied remainder by about 0.00203. The held-out coordinate is reconstructed from public summaries. This is a consistency calculation, with no independence claim and no information about the remaining fifteen wires. The quoted summaries are transformed for the example, with their source terms retained. The exact sign totals matter because a naive subtraction of the two means would weight the observations incorrectly.

## IonQ Forte

The [upstream data repository](https://github.com/ionq-publications/forte_aq29_data/tree/3713aaa8104c33f288096dc45f12371ee54ccfa5) accompanies [Benchmarking a trapped-ion quantum computer with 30 qubits](https://arxiv.org/abs/2308.05071). Copyright IonQ Inc. The data are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Use the upstream file only where those terms permit it. The Blackout distribution includes an adapter and derived evaluation statistics. It contains no original Forte dataset.

Take the exact bytes of [results/data_AQcircuits.json](https://github.com/ionq-publications/forte_aq29_data/blob/3713aaa8104c33f288096dc45f12371ee54ccfa5/results/data_AQcircuits.json). The file is 9,754,933 bytes. Its Git blob ID is `cbbbfe37be88c817400025d3230a1d70df032183`. The SHA-256 digest is `ebaa8563ed37a71e17c36bd72dcae6ab25bce65d8af0ff36f3d9f9f17d9c3474`.

~~~python
from blackout import Lab
from blackout.datasets import forte

records = forte("/path/to/data_AQcircuits.json")
record = next(r for r in records if r.wires >= 10)
log = record.log(0)                  # one measured compilation variant
lab = Lab(log, max_rank=1)
energy = {f"Z{i} Z{i+1}": -1 for i in range(log.wires-1)}
alignment = lab.align(energy)
print(alignment.mask, alignment.optimum)
print(lab.verify(alignment))
~~~

The reader checks the file digest, 258 records, 25 compilations per record and 100 attempts per compilation. It reconstructs the integer histograms from `measured_variant_probabilities` and verifies every total. Simulated probabilities never supply measurements. Use wire zero for the least significant bit of the published outcome key. This is a scoring convention, with no assumption about physical adjacency.

The [readout study](../benchmarks/forte_protocol.md) uses all 159 records with at least ten outcome wires. It randomizes the order within each compilation and works on complete, equally weighted strata. This retrospective reconstruction assumes stability and exchangeability within strata. No chronological or drift evidence can be recovered from these aggregate histograms. The observed detector law already includes hardware imperfections. The only measured basis is computational. A reversible software mask can implement the relevant transformation exactly. These records cannot validate arbitrary rotations or establish a quantum advantage.

The [derived results](../results/forte.json) preserve indices, family, learned mask, signed held-out changes, costs and comparison intervals. They omit shot rows and outcome histograms. The original study and its authors do not endorse this reuse.

## IBM Phoenix

The third-party source is Mahara Taylor (2026), [Quantum Teleportation Benchmark](https://github.com/maharataylor92-source/quantum-teleportation-benchmark/tree/0807002a322c209688cd577f390adc8e39b1a6b9), [DOI 10.5281/zenodo.23809804](https://doi.org/10.5281/zenodo.23809804). The [repository terms](https://github.com/maharataylor92-source/quantum-teleportation-benchmark/blob/0807002a322c209688cd577f390adc8e39b1a6b9/README.md#license) identify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for the data. The author reports these jobs on `ibm_phoenix`. See [results sections 9 and 10](https://github.com/maharataylor92-source/quantum-teleportation-benchmark/blob/0807002a322c209688cd577f390adc8e39b1a6b9/RESULTS.md) for the acquisition notes. No hardware identity or execution was independently authenticated.

Use the exact bytes in the [pinned data folder](https://github.com/maharataylor92-source/quantum-teleportation-benchmark/tree/0807002a322c209688cd577f390adc8e39b1a6b9/data). Keep these files local.

| File | Reported job | Attempts | SHA-256 |
|---|---|---:|---|
| `postselection_phoenix_results.json` | `dbkcb6gnceqs73aljkfg` | 6,144 | `8ca87069f1faeb755afed55cb9d7e5ef72d3952c30acca9a9eb161e260f85bdb` |
| `bobfirst_phoenix_results.json` | `dbkcg0t6p51s73cmc3vg` | 24,576 | `68ca224e6e06b88f4536882d77a1581e28f32a0582d4ffc4a100d893b274a802` |
| `bellpair_phoenix_results.json` | `dbl92nl8mdtc73d5mqmg` | 36,864 | `f11116250df54bfec8dde2e26564b134678c4976b6ee7041447d73fd38535c91` |

~~~sh
python -m benchmarks.phoenix /path/to/data --out experiments-local/phoenix.json --export frame-study
blackout verify frame-study/compressed
blackout verify --log frame-study/pair.json --from-study frame-study frame-study/quote.json
~~~

### Teleportation feedback

The first two jobs, reported November 2, use six separately prepared eigenstates. The benchmark binds each acquisition to its designated role. Alice's two measured bits record a Bell analysis. Bob's output is read in the eigenstate's matched basis without the usual feed-forward correction. Each record supplies the complete three-bit histogram. The reader recovers the reported baseline using all attempts. For a Z query use Alice's high bit to flip Bob's answer. For X use her low bit. For Y use their XOR. The [feedback learner](phoenix.md) optimizes new communication and decoding tables on these measurements and scores them separately. This uses the recorded outcome law, including any readout errors. It cannot validate arbitrary off-axis coherent control or estimate a processor speedup.

### Independent pair calibration

The third job, reported November 3, is **a different experiment**. It stops after preparing a Bell pair on sites 80 and 81 and measures each of nine product Pauli settings on 4,096 copies. The [original script](https://github.com/maharataylor92-source/quantum-teleportation-benchmark/blob/0807002a322c209688cd577f390adc8e39b1a6b9/notebooks/bellpair_phoenix.py) reports sign averages. For each average $x$, the adapter requires $4096(1+x)/2$ to be an exact integer. It imports just those product counts. No per-site outcomes, chronological prefixes or decisions from the other two jobs enter the log.

For the [joint experiment](joint.md), the relevant difference is $(XX-ZZ)/2$ and the product sign is $-YY$. Use all nine settings and charge all 36,864 copies. The observed gain is unresolved. The following are hypothetical prices for **additional** complete copies to test a 0.01 gain at 1.25% size and 10% miss allowance. Each scenario assumes a common physical source, archive sign bias at most $2v$ and fresh readout error at most $v$ in total variation. No scenario certifies the device actually meets that allowance.

| Assumed error $v$ | Disagreement ceiling | Extra joint copies sufficient |
|---:|---:|---:|
| 0 | 1.708% | 4,043 |
| 0.01% | 1.718% | 4,468 |
| 0.05% | 1.758% | 6,887 |
| 0.10% | 1.808% | 13,215 |
| 0.20% | 1.908% | 135,686 |
| 0.25% | — | No quote |

These are sufficient caps from the one-sided planner. Other procedures could be cheaper. A missing quote does not prove impossibility. The fresh-start local limit cannot be applied to this informative archive. Hardware calibration charges are unknown. The [released records](../results/phoenix.json) contain policy tables, performance and prices derived from the reported measurements. The originals and private verification bundles remain separate. With `--export frame-study` the script writes each sensitivity case in `scenario-N`, where N is the error allowance in basis points. For example, verify the 0.20% scenario with

~~~sh
blackout verify --log frame-study/scenario-20/pair.json --from-study frame-study/scenario-20 \
    frame-study/scenario-20/quote.json frame-study/scenario-20/comparison.json
~~~

Scenario 25 has no quoted experiment and therefore only a comparison.

### Single-qubit output tomography

These are **two more jobs**, independent of the feedback and pair-calibration files. The same Taylor source and CC BY 4.0 terms apply. The [author's report](https://github.com/maharataylor92-source/quantum-teleportation-benchmark/blob/0807002a322c209688cd577f390adc8e39b1a6b9/RESULTS.md) identifies Kingston in section 3.2 and Phoenix in 9.2. Each file describes 18 output settings with live teleportation corrections. There are no available single-shot pairings across settings. Calibration overhead, temporal correlation and drift logs are unknown.

| Original file in `data/` | IBM job | Attempts | SHA-256 |
|---|---|---:|---|
| [hardware_tomography_results.csv](https://github.com/maharataylor92-source/quantum-teleportation-benchmark/blob/0807002a322c209688cd577f390adc8e39b1a6b9/data/hardware_tomography_results.csv) | `dbh7rtpt9uhs73c9m0tg` | 18,432 | `e78d636544cbe0c840b42c18debcf76d3b575fe4be9503d433b1695676635909` |
| [tomography_phoenix_results.json](https://github.com/maharataylor92-source/quantum-teleportation-benchmark/blob/0807002a322c209688cd577f390adc8e39b1a6b9/data/tomography_phoenix_results.json) | `dbkcbo9kdqps73926160` | 18,432 | `8112521b03fc1c5b0b808d7d169241eb480777f403fbf8810e439dea08a4f557` |

Use the original bytes, including CSV line endings. The adapter validates each source digest, maps the six prepared Pauli eigenstates and reconstructs bit-zero counts by rounding $512(1+x)$ for each reported mean $x$. The possible spacing is $1/512$ so a Kingston value rounded to four decimal places identifies at most one count. The Phoenix values identify counts directly. Each row must also reproduce the corresponding reported fidelity to the printed precision. See the [Phoenix acquisition script](https://github.com/maharataylor92-source/quantum-teleportation-benchmark/blob/0807002a322c209688cd577f390adc8e39b1a6b9/notebooks/tomography_phoenix.py).

From the checkout, point `DATA` at the local directory containing both original files. The export contains reconstructed counts. Keep it private.

~~~sh
python -m benchmarks.process "$DATA" --out experiments-local/process.json \
    --export experiments-local/models --profile experiments-local/process.cpu
python -ISB src/blackout/audit.py experiments-local/models/*/*.json
blackout verify experiments-local/models/kingston/unital-4-empirical \
    experiments-local/models/phoenix/unital-2-robust
~~~

See [the learning procedure and limitations](process.md) and the [protocol](../benchmarks/process_protocol.md). The executable models and both tests reuse the same records. Only aggregate numerical results ship.
