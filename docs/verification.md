# Verify a decision without trusting the optimizer

A certificate is a conditional mathematical argument about the stated experiment. Its checks do not authenticate a device, prove a controller applied the requested pulse, establish independence, or prevent a dishonest producer from inventing an entire log.

## Check without dependencies

Generate a replay with the installed package using `blackout demo --out replay`. From a source checkout run

~~~sh
python -ISB src/blackout/audit.py replay/comparison.json replay/forecast.json
python -ISB src/blackout/verify.py replay/torino.json
python -ISB scripts/check_replay.py results/replay.json
python -ISB scripts/check_results.py
~~~

Use `python scripts/interval.py replay/summary.json` to compare the README chart with the just-generated demo. The isolated Python flags ignore local import paths and site packages. Both standalone checkers use only the standard library. A verification failure yields a nonzero exit. The installed commands `blackout verify` and `blackout-verify` dispatch across supported document types. They also load the normal package.

| Document | Check | Limitation |
|---|---|---|
| Pauli comparison | Reconstruct the generated algebra, interval allocation, projected signed totals, accounting and spectral inequalities | The original historical shot rows are not embedded |
| Pauli forecast | Verify the precommitted score, outcome range, candidate basis, state pairs and available alternatives | The forecast assumes a complete return with the declared noise bounds |
| Batch size | Check a feasible width and, when supplied, a strict lower witness excluding all smaller integer batches | Only the stated common-score width criterion |
| Planar experiment design | Rational primal and dual comparisons, integer allocation, gate residuals, predecessor cost | Ideal estimator under the fixed-design model |
| Controller study | Recompute classical ceiling, the policy contrast, confidence contributions, receipts and costs | Does not certify global search or the quality of every decline |
| IBM table | Independent two-dimensional polygon calculation of attainable Bell correlations plus the paired arithmetic on held-out parities | Does not authenticate raw count acquisition or stability |
| Simulated tables | Check method-by-budget rows, error summaries and shot totals | Re-run the generator to check the simulation itself |

The loader for a control study also deterministically replays the training algorithm. Exact checkpoint digests can change across numerical platforms when singular vectors have multiple valid orientations. Use the original environment for strict controller replay. The verifier checks the resulting actions directly. Pauli checkpoints preserve the committed score without refitting a policy on load.

## Check the runnable files

After a replay, run `blackout verify replay/controllers replay/retasked`. For a fitted circuit supply the exported selection directory. The package reconstructs the proposed contrast from the candidate and reference, verifies the signed decision, then regenerates each OpenQASM suffix and local action table and compares the files. It rejects an unapproved replacement, a sign change, a swapped observable or an extra operation. Use a clean export directory. This final check uses the same circuit compiler, so a compiler defect shared by the generator and checker needs an independent SDK test.

## What the two implementations do differently

The Pauli trainer reduces the generated algebra to logical qubits and classical signs and uses a numerical eigensolver. Its checker uses left multiplication on the basis of the full algebra and complex Cholesky elimination. It multiplies physical words with a cyclic Pauli table. The trainer enumerates measurement profiles by refining local partitions. The checker independently enumerates maximal cliques of the compatibility graph. A Walsh transform recovers the sign histograms of matched fresh subgroups. It rejects negative or fractional outcome counts and disagreements with the retained scalar score. Aggregate-only returns cannot supply the other products in a subgroup.

The audit checks numerical witnesses. The implementation pads spectral endpoints at the work scale and charges floating-point error before circuit coefficients cancel. The checker permits a small tolerance for feasible states, uses a stricter positive-semidefinite test for outer decision inequalities, and recomputes decision endpoints with rational sums and outward conversion. Reported inner gaps below numerical tolerances should be read as unresolved at that precision. No general formal rounding proof for transcendental gates, compiler paths or floating-point eigenvalues is claimed. The standalone file treats the declared question as an input. It cannot establish that an arbitrary user supplied the correct Hamiltonian for a real-world decision. For a deployed update recompute the question from its stored circuits with `Update.load`.

The planner uses a second bound for planar angles. Its independent implementation checks the serialized 4 by 4 matrices with rational arithmetic. The trigonometric circuit residual is validated numerically. The checker reports whether a nearby positive semidefinite Gram factor replaced an indefinite rounded matrix. Only an explicit `minimum_for_target` result certifies an integer threshold. Details are in [design.md](design.md).

## Negative controls

The tests include counterexamples discovered during review. Two pairs of inverse rotations must never yield a positive certificate from a rounding remainder, at unit scale or at a factor of a hundred million. Altering the range of a tiny score, changing the noise declaration, substituting a mismatched return and faking an impossible joint parity sum are rejected. Other tests cover complete erasure, a billion copies described by aggregate counts, contradictory source records, singular precision matrices and sequential stopping.

Treat all files as local research records. JSON digests detect accidental changes and mismatched receipts. They are not identity attestations. Keep a separate instrument log, unique job IDs and access controls. When sharing a result, remove private source and job labels and confirm rights to the underlying measurements.
