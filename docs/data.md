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
