# Blackout

**Two stranded pilots. One entangled pair. Draw the bridge that gets them home.**

[Download the offline game](https://github.com/nazeeh111/Blackout/raw/refs/tags/files-1.0.0/Blackout-offline.zip) · [Get the Mac app](https://github.com/nazeeh111/Blackout/raw/refs/tags/files-1.0.0/Blackout-macOS-arm64.zip) · [Read the illustrated field guide](https://github.com/nazeeh111/Blackout/raw/refs/tags/files-1.0.0/Blackout-Research.pdf) · [Check the evidence](docs/verification.md)

![Nova and Sol stand on opposite cliffs under an annular eclipse. The crossing is missing.](docs/crossing.png)

Nova sees one signal. Sol sees another. After launch their radios go dark. You can write their instructions, train a pair of controllers, or change the world until the best ordinary plan breaks.

Blackout is an offline game and a research toolkit for **deciding when entanglement is useful**. It can discover missions, export proofs, design a timing experiment and replay a workload against competing dispatchers. All training runs on a CPU. The game simulates the quantum probabilities. It never transmits your files.

## Make the first crossing

Unzip **Blackout-offline.zip** and open **Blackout.html** in a modern browser. No account, service or package installation is required. From a checkout open [web/index.html](web/index.html) locally. The optional Apple silicon app requires macOS 13 or later. It is signed locally without Apple Developer ID notarization. If macOS blocks the download, the HTML version has the same missions.

1. In **First light**, drag the blue beacon to the orange one or press **Connect**. Arc upward for a straight crossing. Change just the moon–moon route to require opposite burns.
2. Give each pilot an up or down burn for each possible signal. Find the route you lose. Fix it and watch where the failure goes.
3. Try one entangled pair per flight. Neither pilot can predict the other’s burn. Across many flights the best ordinary plan reaches **75%**. The ideal pair reaches **85.36%**. A lucky flight proves nothing. The [four-route argument](docs/theory.md) explains why the averages differ.

Open the flight log for **The last pair**, where the obvious time to spend a pair is wrong, and **[Night shift](docs/expedition.md)**, where two pairs must last seven flights. In **Workshop**, edit a world up to 6 × 6, evolve new ones, fly them and save their certificates.

## A quantum memory test you can try to break

Is it better to keep one qubit or receive perfect fresh pairs whenever you like? The answer changes when a call arrives at an unknown time.

In **Lab → False dawn**, rewire eight links without changing either pilot’s personal clock. Each player still sees exactly the same frequency of every deadline. In one world the best independent fresh supply scores **85.3553%**. In the other it scores **77.5888%**. The same stored pair retaining 80% of its contrast scores **78.2843%** in both. It goes from losing to winning. [Read the construction and proof](docs/false-dawn.md).

The benchmark allows arbitrarily many independently prepared systems of any finite size, assigned to fixed arrivals in advance. The receiver can keep classical records between arrivals. A source that routes a partner to the actual call, coherent relays, timing leaks or correlated arrivals change this comparison.

- **[Learn the experiment](docs/protocol.md)**. A calibration learner picked eight delays from 24 candidates and fitted local measurement angles. A separate CPU run won **6,579 of 8,192** attempts, or 80.31%, against a 76.2944% fresh-supply limit. Missing pairs, missing detector outputs and late replies all counted.
- **[Test overlapping calls](docs/windows.md)**. Twelve different deadlines can share one usable arrival instant. The planner chooses a distribution of calls for a fixed score model, writes an exact certificate and reports how much earlier quantum access would be required to explain a trial record under the model.
- **[Inspect the mathematics](docs/memory.md)**. The proof bounds how much one early decision can correlate with fresh systems at different times. [Lean checks](formal/README.md) cover scalar inequalities, the variance budget and a separate [hypothetical resource construction](docs/wiring.md). Operator reductions and physical assumptions remain written arguments.

## Three experiments worth challenging

| Experiment | What survived the check |
|---|---|
| [Evolve two worlds one edit apart](docs/theory.md#3-a-one-bit-edit-with-exactly-unchanged-classical-value) | Both classical optima are 48/52. One world provably ties. The other reaches 94.74672%. The sign test predicts when an edit matters. In a [denser pair](docs/all-signals.md) all 96 proper rectangular restrictions tie. |
| [Learn when to measure](docs/forecast.md) | A policy learned from 6,000 episodes scores 94.11% in expectation. The best ordinary plan reaches 90%. Even a stronger hypothetical resource at fixed measurement times is bounded by 93⅓%. A [transfer study](docs/learning.md) shows when the learner fails. |
| [Decide when to ignore the device](docs/noise.md) | At 90% contrast, measuring every input loses to ordinary instructions. Selective measurements score 95.57% against 94.81%. The [processor compiler](docs/instruments.md) also derives local instructions from four settings of measured counts. |

The local benchmark covers **all** response tables with shared randomness under the stated information rules. An explicit pair of local measurements proves an achievable score. An independent upper certificate bounds what remains possible. These are advantages in expected coordination scores. There is no claim of computational speedup, scientific priority or a new hardware run.

## Would you pay for a pair?

In **Dispatch**, load your own [CSV](data/example.csv) or replay real arrivals on a modeled reservation network. A batch has 4 ms to launch. A message takes 230 ms. Both stations can still use older messages. The tool compares policies, a one-connector routing change, noisy pairs, their supply rate and the cost of reserving them.

| Held-out misses in the snapshot replay | Original classical | Classical after selected swap |
|---|---:|---:|
| Azure Functions | 987 | **100** |
| Code and conversation inference | 55 | **24** |

Even perfect entanglement on the original Functions network cannot bring the snapshot model below 664.85 expected misses. But letting the ordinary team remember more delayed messages changes the problem. An online learner achieves 422.59 expected misses, and a simple rule protecting the last pair of classes achieves 382. On both workloads the selected recent-history controller with fees buys **zero pairs**.

The arrivals are real. The network, deadlines and misses are simulated. There is no demonstrated operational quantum gain. See the [routing assumptions](docs/routing.md), [delayed competitors and pricing](docs/online.md) and [source transformations](data/README.md).

## Reproduce a result

Use Python 3.10 or newer in the source directory. The core has no third-party dependencies.

~~~sh
python3 -B verify.py results/cold.witness.json results/hot.witness.json
python3 -m blackout discover --rounds 12 --batch 80
python3 -m blackout forecast --dense
python3 -m blackout windows examples/memory/calibration.json --slack-ps 40000 -o fitted.json
python3 -B verify_windows.py fitted.json examples/memory/calibration.json
python3 -m blackout online data/example.csv
~~~

[verify.py](verify.py) works on its own with a single game certificate. Run `make verify` to check the full numerical evidence. `make test` also needs Node 22+. `make research` regenerates results in place. The [build and replication guide](CONTRIBUTING.md) covers the optional command-line wheel, formal checks, app, field guide and full research run.

For agents, the [local interface](docs/interfaces.md) compiles a verified game into separate instructions or declines a request that cannot meet its deadline. The host owns resource budgets and real actions. For experimentalists, the [hardware guide](docs/hardware.md) covers circuit export, the 1,048,576 published Zurich trials and projections using 98,304 archived Fez and Torino shots. A central simulator cannot demonstrate physical isolation.

[Research map](docs/research.md) · [How to challenge a claim](docs/verification.md) · [Release files and checksums](https://github.com/nazeeh111/Blackout/releases/tag/v1.0.0) · [MIT license](LICENSE) · [Third-party notices](NOTICE.md) · [Data and CC BY 4.0 credits](data/README.md)
