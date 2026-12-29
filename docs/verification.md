# What a green check means

There are three different questions to ask of Blackout. Does a strategy obey its information limits? Is the claimed score attainable or bounded? Does the environment represent a real system? A passing verifier addresses a specified part of the first two. The third needs an experimenter.

## Replay the release

Use a clean checkout. Python 3.10+ and Node 22+ are sufficient for the core checks. No training, network account or quantum SDK is needed for them.

~~~sh
make test
make verify
make research
make verify
~~~

The research step rewrites the results and the bundled evidence from the supplied derived data. Use a disposable checkout if you have made changes. Seeded search may choose a different, equally good witness across platforms. Compare the bounds. The separate dense candidate generator and formal checker have [additional instructions](../CONTRIBUTING.md).

| Claim | Independent check | What remains outside it |
|---|---|---|
| Local optimum, feasible Bell axes and arbitrary-dimensional upper bound for each signed game | [verify.py](../verify.py) checks integer tables, unit vectors and a positive semidefinite certificate. Export a game in Workshop and run this file with its path. | The gap between upper and lower values when they differ |
| Calibration, snapshot routing, discovery and fixed controls | [verify_lab.py](../verify_lab.py) and [verify_extensions.py](../verify_extensions.py) | Choice of hypothesis, cost units and processing hardware |
| Learning and transfer | [verify_learning.py](../verify_learning.py) recomputes the evidence from saved records. | New tasks outside the training family |
| Fresh links and a stored pair | [verify_memory.py](../verify_memory.py) and the [Lean checks](../formal/README.md) | The operator reductions and the physical independence of arrival blocks |
| Changing the clock distribution | [verify_design.py](../verify_design.py) checks both feasible schedules and exact upper prices. | Whether the relaxed fresh bound is attainable on an arbitrary graph |
| Response windows | [verify_windows.py](../verify_windows.py) checks point prices against every interval and recalculates the score model for a supplied calibration. | The applicability of that calibration to future runs |
| Delayed routing | [verify_online.py](../verify_online.py) and [verify_noise.py](../verify_noise.py) rebuild delayed labels, local controls and the priced decision. | Independent arrival sampling, supply guarantees and general queue dynamics |
| Circuit export | [verify_circuits.py](../verify_circuits.py) checks each literal OpenQASM program and its measurement axes against the game certificate. | Transpilation, execution and hardware calibration |
| Processor transfer | [verify_instruments.py](../verify_instruments.py) checks the four-setting tables, shared-coin decompositions and compiler results. | Raw device behavior, isolation and generalization to a new run |

The checkers do not import the training implementation. Several share parsing, exact arithmetic or data-loading helpers. They are additional implementations in the same project. A replication using independently collected data and independently written software would be stronger.

## What review changed

Ten bounded development reviews used separate AI sessions with pinned inputs. This is internal quality control. No outside scientific review is implied.

- The small-game comparison includes arbitrary shared coins. Controls include a hand-designed policy, unreliable forecasts and a model that can be confidently wrong on an unfamiliar world.
- A snapshot is a narrow definition of memory. The broader delayed controller can beat the snapshot's ideal quantum ceiling. The published tables separate settled labels, hindsight, frozen rules and online adaptation.
- Arrival blocks must be fixed independently of both calls. Switching a link after learning a deadline changes the model. Unknown eligibility and selective loss can change the experimental benchmark. The [protocol](protocol.md) counts every scheduled trial.
- The timed proof separates ordinary quantum systems from hypothetical devices limited only by no-signalling. A finite cancellation check and its diagonal case supplement the analytic argument. [Proof status](memory.md).
- The clock verifier checks long exact prices and rejects malformed cost matrices. Schedule optimization proves a bound on a relaxation. The [star construction](false-dawn.md) also gives attaining strategies for two special schedules.
- The workload checker checks both stations' busy flags where reconstructible, timing, stored tables, training witnesses, price settings and held-out gates. Visibility is rounded in opposite directions for a feasible policy and an upper bound. A near-threshold example remains unresolved.
- A separate calendar review enumerated the disjoint subsets of all six saved schedules and checked all 8,193 possible win totals of the CPU test. It led to strict calibration metadata checks and an exact comparison for improvements below one trillionth.
- The processor checker recomputes local mixture coordinates and verifies the frozen compiler on a second schedule. The projection assumes the recorded response table can be reused. It is a model, even though its inputs are measured counts.

## How to challenge a result

Preserve the unmodified witness, input matrix, clock or workload settings, version and the smallest change that flips the conclusion. Use the [data instructions](../data/README.md) to reproduce derived inputs before comparing results. Report a counterexample with a synthetic or legally redistributable input. Keep private traces, credentials and unpublished hardware jobs local.

The simulator has a central scorer. Information restrictions are properties of the rules, local functions and proofs. No software test here establishes physical separation. See the [research map](research.md), [hardware requirements](hardware.md) and [integration contract](interfaces.md).
