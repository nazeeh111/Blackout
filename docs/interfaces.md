# Interface for agents and experimental schedulers

The package has no credentials, does not launch remote jobs and never applies a route. Each call consumes plain data and returns a proposed decision. A host must verify the game, enforce the timing and resource budget, and retain its own record of a real action.

## Single-round game

A minimal mission file is `{"matrix":[[1,1],[1,-1]]}`. The sign requires equal or opposite outputs. Absolute weights determine the joint distribution. A zero is an absent setting. Do not shift, merge or condition on the player's output when generating a mission.

~~~sh
python3 -m blackout solve mission.json -o proof.json
python3 verify.py proof.json
python3 -m blackout advice proof.json --visibility 0.97 --price 0.003 \
  --deadline-us 4000 --delay-us 230000 --launch-us 500 --measure-us 40 --herald
~~~

The optional `--herald` means a public pair reservation is known independently of current questions. Leave it off if that is uncertain. Times are microseconds. Price is a fraction of one win per use. The command verifies the supplied certificate before compiling instructions. Its unit of work is a single known game distribution, separate from the stream replay.

| Returned mode | What the host may simulate |
|---|---|
| abstain | The base response itself misses the deadline. No action is recommended. |
| message | A timely public message exists. A sends the row and emits +1. B responds from the received row and its own column. This changes the communication model. |
| local | Use a deterministic plan. This covers insufficient visibility, absent heralds, expensive pairs and slow measurement. |
| pair | The rational witness, under the specified symmetric contrast and cost, clears the exact classical score. Each side can request one local measurement. |

Once committed, distribute just the corresponding controller to each station. For a local or pair decision, an extra remote input is rejected. The unit vector triple represents a local observable in the Z–X plane. The host converts it to an angle with `atan2(y, x)`. Calling the function repeatedly does not reserve or consume real hardware.

~~~python
import json
from pathlib import Path
from blackout.sentry import compile_routes, respond

proof = json.loads(Path("results/hot.witness.json").read_text())
plan = compile_routes(
    proof, visibility=".97", price=".003", herald=True,
    launch_us=500, delay_us=230000, deadline_us=4000, measure_us=40
)
nova, sol = plan["controllers"]
instruction = respond(nova, cue=0)
print(plan["mode"], instruction)
~~~

Use the JSON controller response as data only. A remote or untrusted controller object is not a capability token. Bind a trusted copy to the exact mission and enforce one local read per half outside the learner. Verify the last committed state before retrying a real actuator. Avoid feeding clock time, a shared random seed correlated with inputs, a remote result or a current collision signal to the private policy.

## Witness file

`blackout.witness/1` contains the matrix, an explicit pair of local sign tables, integer weights won and available, a strategy count, rational measurement triples, a dual scaling integer and diagonal, and a Boolean advantage verdict. These certify mathematical comparisons given the matrix. They do not establish authenticity, calibration or observational independence.

One can submit the downloaded browser proof directly to `verify.py`. If a search returned a pair, extract its `cold` and `hot` values as individual files. The verifier is strict about extra metadata and duplicate keys. A proof with a nonzero gap need only exhibit an improvement. It need not solve the optimum exactly. Use the lower and upper values together.

## Unknown forecast worlds

~~~sh
python3 -m blackout identify examples/training.json
python3 -m blackout holdout examples/program.json examples/holdout.json --total 25000 \
  --alpha 0.00078125 --visibility 0.97 --price 0.002
~~~

The signed count tables are 9 by 9. The sign is inferred from the terminal team reward and the two scored actions. A count table with mixed desired signs for one cell is outside this contract. Record all trials, including failed actions. Training may return a diagnostic first consistent fit even when its decision is abstain. Never use that fit as a unique identification. Read [learning.md](learning.md) before assigning confidence to a new workload.

## Dispatch

`blackout replay TRACE --capacity` adds per-context ideal bounds and feasible noisy miss estimates for the original and selected fabrics. In a full report every populated context includes a witness. `--brief` suppresses the witness payloads and candidate list. A context's price threshold counts all windows with that public code, including idle ones. The total includes an optional independent fee on every subscribed offer. A signal revealing extra public history during the decision window makes the comparison incomplete. A timely current message yields a direct zero-collision rule.

No endpoint handles an API key, accesses a live broker or deploys a policy. Integrators should treat each decision as a model output requiring independent validation.

## Clocks and calibrated detectors

The [clock designer](false-dawn.md) reads a joint bonus table and the two required histograms. Its JSON output contains exact schedule masses and prices, verified by `verify_design.py`. The [calibration protocol](protocol.md) instead learns two early angles, two late angles per selected time and a randomized time distribution. A user should preserve the exact plan file and both setting streams when testing. The [instrument compiler](instruments.md) accepts four equal-outcome counts and a total for each setting, with a flag for the anticorrelated convention. It only exposes a one-use binary response per pilot.

## Streaming controllers

Use `blackout online TRACE.csv` for the classical learner. The output summarizes expected loss on fixed delayed announcements. Include `--detail` to save predictions and logs. `blackout history TRACE.csv --proofs` gives the last-settled-class comparison for one noisy pair and returns a certificate per context. The history defaults charge 0.0002 per offer and per use. The online controller has a 500 µs launch, no pair costs and no quantum resource. For source-provided window JSON add `--pairs data/azure-pairs.json` or the corresponding inference file.

The online host commits immutable public instructions. Run the same update function at both trusted locations. At each public tick, settle received historical labels in order with `Controller.reveal` before calling `Controller.offer`. Save each offer’s public key for the later update. Draw from the offer with an independent shared tape of eight uniform numbers per **public frame**. Each station uses only its own six signs in `blackout.online.route`. A label includes an earlier pair of classes and the busy flags, which both stations can reconstruct from past announcements. The program enforces ordering and a minimum lag. Synchronization, reliable transport, when the logger first knew a label, and independence of the tape require an external check. [Controller assumptions, reference algorithm and stress tests](online.md).

## A calendar with variable response allowances

Use `blackout windows PATH` on either a calibration file or an explicit [window table](windows.md). A calibration fit records one pair of sender axes and one pair of receiver axes for every eligible call. Indices in `optimized.uniform_indices` address the receiver list, starting at zero. Freeze this schedule before collecting trials. A host must not use predicted calibration scores as evidence of measured performance. The [verifier](../verify_windows.py) accepts an explicit proof on its own or a fitted record followed by the calibration path.
