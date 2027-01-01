# When the instrument is on another computer

The analysis machine keeps the archive, model, confidence calculation and checkpoint. The operator needs the requested measurement circuits, source identifier and shot counts. Blackout has no hosted service, account, queue or implicit provider connection.

## Start a handoff

For a working CPU example, produce an archive and a proposed three-qubit circuit change in a checkout.

~~~sh
python examples/validation.py --out decision-lab
blackout validate decision-lab/source.npz --update decision-lab/proposed.json \
    --detect 0.005 --batch 1000000 --budget 1000000 --balanced 131072 \
    --out exchange
~~~

Use a fresh folder. This example reuses only the original 48-shot pilot from that simulation. The second command starts a separate study. The cap is in attempts, including calibration. The default extra budget is zero. For a measured source, use your own archive and an update created on the same preparation. Instead of an update file you can give `--gain '{"X0":0.4,"Z0":0.6}'`. Positive gain favors the candidate. `--margin` is the minimum improvement for approval. `--detect` is the additional improvement the fixed test aims to detect. See the [error model and limits](power.md).

- A status of `waiting` lists the exact outstanding tokens. Only send the corresponding `requests/TOKEN.json` and `requests/TOKEN.qasm` files to your operator. Inspect the source identifier before sharing it. The directory includes records of older jobs. **Do not submit every file in the folder.**
- Before submission, compare the SHA-256 of the exact QASM bytes with `qasm_sha256` in the job JSON. A mismatch means the job and circuit do not belong together. Each QASM file is a readout. Prepare the matching source before its gates. The settings list wire 0 first, with 0, 1 and 2 denoting X, Y and Z. Count strings list the highest wire first.
- One measured block can have several jobs. Submit each listed job once. An operator without Blackout can return ordinary JSON. The exact token, source, digest of the QASM you checked, a unique instrument job ID, loss count and histogram are required. Write `returns/TOKEN.json`. The counts plus losses must match the order's `shots` exactly. The following is an illustration for 64 measured attempts on a three-wire job.

~~~json
{
  "token": "copy the full job token",
  "source": "copy the source identifier",
  "job": "instrument-run-1042",
  "qasm_sha256": "the lowercase 64-character digest of the readout file",
  "counts": {"000": 42, "011": 21},
  "lost": 1
}
~~~

- A run identifier must not overlap an archive acquisition or earlier job. Lost measurements still cost shots. If you cannot account for the whole issued job, reconcile with the instrument before advancing. Check the stored provider job ID before every retry. The token supports idempotency only if the operator enforces it.

## Advance

~~~sh
blackout advance decision-lab/source.npz exchange
~~~

This checks the archive digest and existing commitments. It publishes the next job files only when the current evidence permits it. It never calls a backend. A partially returned block stays pending. Repeating the command without more replies preserves outstanding tokens. The return history is checked against locally stored digests. Keep a single writer. If an earlier count file changes, the trainer refuses to advance.

`issued_attempts` totals all issued orders in this exchange, including declared calibration. `received_attempts` counts validated replies. Neither figure attests physical execution. `closed_costs` is the study ledger through the last completed acquisition, including any original archive. During an open block some returned attempts are still waiting to enter that ledger. The full outstanding request is reserved.

After completion, inspect `decision.json` and the `design-*.json` proofs. If you provided a circuit update, `selection` contains the reference or candidate as executable OpenQASM plus the evidence for the choice. Check the files against the original local archive using

~~~sh
blackout verify --log decision-lab/source.npz --from-study exchange \
    exchange/decision.json exchange/selection
~~~

For a retask, use `Lab.load("exchange/study.json", log)`. A result of `below_target` can certify that even the optimistic gain is below the requested target. A result of `unresolved` leaves the incumbent in place without establishing a preference. Investigate `conflict` or `unchecked` before using any selection. Neither a checksum nor the verifier attests the source, physical isolation, calibration or the absence of omitted external work.

## Operator API

Install the same version on the operator machine if convenient. No archive or model is necessary there.

~~~python
from blackout import Job

request = Job.load(request_json)
request.check_qasm(request_qasm)     # also checked if beside the JSON
suffix = request.circuit()            # or regenerate directly from the job
print(request.source, request.shots, request.basis)

# A Qiskit-style single-register counts dictionary.
reply = request.counts(histogram, job=provider_id, lost=0)
request.save_reply("returns", reply)
~~~

For a PennyLane sample matrix use `request.samples(bits, job=provider_id)`, with one column per wire in increasing order. For a one-wire vector use `bits.reshape(-1, 1)`. Missing attempts are represented by `lost`, outside the intact sample rows.

In Qiskit, append `suffix.qiskit()` to a prepared circuit on exactly the corresponding wires, then measure those wires into one register in order. In PennyLane, call `suffix.pennylane()` after the preparation in a QNode and return `qml.sample(wires=...)`. Check wire permutations after transpilation. An operator who changes the layout without remapping counts changes the objective.

For Python-only use, `Exchange(folder).advance(test)` starts or continues a [validation](envelope.md). `Exchange(folder).resume(log)` reloads the frozen test. Complete a pending callback acquisition with its original receipts before switching to an exchange. Once you have started an exchange, continue it in the same folder with `advance` or `resume` on the exchange itself. The CLI keeps the original update inside the validation checkpoint so an interruption cannot silently change a circuit job into a score-only job. Keep the whole directory private. All generated files are local and often contain sufficient information to reconstruct individual measurements.
