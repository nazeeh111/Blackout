# Learn a one-bit feedback rule from hardware records

A Bell measurement produces two classical bits at Alice. Bob has a qubit and will eventually be asked for an X, Y or Z measurement. The wire between Alice and Bob can carry just **one bit**. Which bit should she send? How much accuracy is lost when the correction must work as a Pauli gate on the state?

Blackout learns the sender table and the receiver together. On one public IBM Phoenix record it discovered a simple rule for uniformly requested axes. **Send whether either of Alice's two bits is set. If the message is one, invert Bob's measured bit.** This inverts all three axes in one branch and needs no advance knowledge of the chosen axis. It does not isolate a timing benefit. No single Pauli gate can do that. It is a valid classical correction to a final measurement.

## What happened on a different hardware run?

Both recordings contain uncorrected three-bit outcomes for six known calibration states. The published circuits [measure Alice first](https://github.com/maharataylor92-source/quantum-teleportation-benchmark/blob/0807002a322c209688cd577f390adc8e39b1a6b9/notebooks/postselection_phoenix.py) in the training job and [Bob first](https://github.com/maharataylor92-source/quantum-teleportation-benchmark/blob/0807002a322c209688cd577f390adc8e39b1a6b9/notebooks/bobfirst_phoenix.py) in the audit job. We fit only on the first run. The test run never supplies training counts. The input label is available for scoring and absent from both controllers. Both sets of aggregate results were publicly visible during development. This is a retrospective transfer study.

| Available message and correction | Balanced XYZ | Z requested 80% of the time |
|---|---:|---:|
| No message, learned readout | 49.70% | 50.28% |
| One bit, learned Pauli frame | 65.04% | 87.41% |
| One bit, learned final answer | **73.04%** | 87.39% |
| One bit, hand rule above | 73.04% | 73.52% |
| Best one-bit Pauli frame fitted on the test counts | 66.21% | 87.58% |
| Best one-bit final answer fitted on the test counts | 73.25% | 87.63% |
| Both bits, learned or standard correction | 96.08% | 96.62% |

The one-bit learner beats the best in-sample one-bit Pauli frame by **6.83 percentage points** on balanced questions. A simultaneous 95% lower bound is **1.22 points** under the conditional model below. The simple hand rule exactly matches the learned balanced decoder. At the different workload, the learner sends the high bit and the advantage over Pauli frames is unresolved. Keeping the balanced rule there costs about 14 points.

A separate transfer check fits a full two-bit Pauli frame using only X and Z. It recovers the standard table. On the unseen Y task in the second run it scores **94.86%**. As a control, several unconstrained readout tables could tie on the measured axes while disagreeing on Y. Transfer here is a consequence of the frame restriction.

The evaluation costs 6,144 original calibration shots and 24,576 independent-job audit shots. Each shot appears once in the accounting even though many policies reuse it. The X/Z check uses subsets of those same shots. There is no postselection, repeated sampling of an aggregate to enlarge the data, online message, or new gate application. The two jobs are separate experiments. Their order, noise and calibration can differ.

## Run it

Use the two pinned calibration files from the [data guide](data.md#ibm-phoenix). The loader verifies both the byte digest and the original reported software correction for every state.

~~~python
from blackout import verify_deployment
from blackout.datasets import phoenix

training = phoenix("data/postselection_phoenix_results.json")
audit = phoenix("data/bobfirst_phoenix_results.json")

one_bit = training.fit(bits=1, mode="readout")
claim = audit.challenge(one_bit, bits=1, against="frame")
print(claim.status, claim.accuracy, claim.best, claim.lower, claim.upper)
print(audit.verify(claim))
print(audit.window(one_bit, axis="Z"))

if claim.status == "better":
    folder = claim.export("feedback")
    print(verify_deployment(folder, lab=audit))

# Deployment needs the two syndrome bits at the encoder, and only its
# output plus the chosen axis and uncorrected outcome at the receiver.
message = one_bit.encode(0, 1)
prediction = one_bit.decode(message, "Y", 0)

# New workload, same training source. No additional measurements.
frequent_z = training.fit(bits=1, mix=(1, 1, 8))
print(audit.challenge(frequent_z, bits=1, mix=(1, 1, 8)).status)
~~~

`mix` contains nonnegative X, Y and Z weights. Within each axis the two target signs are equally likely. The returned accuracy and best-rival pairs bracket **empirical** scores if erasures are possible. The *difference* interval includes statistical error. Pass `mode="frame"` for an ordinary Pauli correction. The ideal gate for a message is `decoder.correction(message)`. The exported files always implement **software** correction of an uncorrected measurement. Applying that gate as well would double-correct the state. Verification returns both bit budgets, the exact mixture and any axes outside that workload. Only the positive-weight axes get circuits. The guarantee concerns the weighted average. It need not hold on any single axis separately.

The window varies one axis probability and splits the rest equally. For the learned balanced decoder on the test job, the guaranteed Z range is about **27.05% to 36.57%**, excluding the endpoints. It comes from intersecting the linear inequalities against every one-bit frame. Outside the interval, check `challenge` for the specific workload. An inconclusive bound leaves the question open.

## Bring your own data

~~~python
from blackout import SyndromeLog

# Each value is a histogram from a fixed matched-axis calibration.
# Replace these illustrative ideal counts with real uncorrected results.
histograms = {}
for axis in "XYZ":
    for label in (0, 1):
        row = {}
        for syndrome in range(4):
            low, high = syndrome % 2, syndrome // 2
            flip = {"X": low, "Y": low ^ high, "Z": high}[axis]
            row[f"{label ^ flip}{high}{low}"] = 1024
        histograms[axis + str(label)] = row

log = SyndromeLog.from_counts(histograms, source="example", alpha=.05)
print(log.challenge(log.fit(bits=1), against="frame", bits=1).lower)
~~~

The six labels are `X0`, `X1`, `Y0`, `Y1`, `Z0` and `Z1`. Zero is the positive eigenstate. Each bit string is `outcome, high, low`. An axis can be absent only for a task giving it zero weight. Supply a mapping such as `lost={"Z1": 3}` to charge erasures, `calibration_shots=...` for auxiliary attempts and `tv=...` for a conditional total variation allowance per row. Fix the six sample sizes before viewing outcomes. Keep all rows and the original calibration conditions. Only the mixture of tasks may change.

The protocol needs a stable conditional law within each calibration label. Specifically, fix one reference distribution per label, possibly conditional on a fixed run environment. For each trial, **given the entire preceding history**, the law of the three bits before erasure must be within the declared total variation distance of its reference. Independent trials from the reference suffice. Stable single-shot marginals alone are insufficient. For example, one hidden coin could invert every outcome in a run. Treating those errors as independent would overstate precision. The published aggregates cannot verify this assumption, so the 95% result is conditional. At a TV allowance of roughly 0.00612 the balanced lower bound ceases to be positive.

The protocol evaluates the final classical answers for a specified convention. The hardware records alone cannot rule out hidden communication, establish spacelike isolation, measure a reduction in latency, or justify substituting arbitrary coherent operations. Bias can depend on the chosen axis. A decomposition into pre-existing physical states is unnecessary for the software comparison. For a stronger operational claim the protocol and information available at each time must also match the calibration experiment.

## Exact search and simultaneous guarantee

Four possible syndromes have just 15 set partitions. With $b$ bits keep partitions with at most $2^b$ classes. For a fixed partition, choose the best response for each message separately.

* A **frame** admits one of the four Pauli conjugations, the even-parity flip triples `000`, `011`, `101`, `110` in X, Y, Z order.
* A **readout** can keep, invert, output zero or output one for each query and measured bit. It includes all Boolean responses to that bit conditional on the message and axis. These choices appear in the saved table as codes 0 through 3.

Independent shared coins form mixtures and cannot improve the optimum. The [verifier](../src/blackout/audit.py) instead assigns Pauli operations directly to the four syndromes or enumerates every labelled encoder and chooses the most likely answer given each message, query and bit. It recalculates the comparison from the supplied counts. `SyndromeLog.verify` also reconciles those counts with the original log. Proofs include the calibration histograms. Treat the exported folder as private.

For a fixed axis and two arbitrary controllers, each of eight three-bit outcomes contributes $-1,0,1$ to the difference in accuracy on the positive label. The contribution changes sign on the negative label. There are at most $3^8$ such functions per axis, already including their negatives. Give each of three axes and each function equal error payment. If there are $n_0,n_1$ attempts for the two labels, a one-sided bounded-difference inequality for the two half-weighted means gives radius

$$R=\sqrt{\tfrac12(1/n_0+1/n_1)\log(3\cdot3^8/\alpha)}+2v.$$

Here $v$ is the conditional distribution-error allowance. The score lies in $[-1,1]$ and a lost outcome adds the full possible adverse contribution. Clip the radius at two. Weight and sum the radii over axes. The event covers every decoder comparison and every later query mix on this fixed log. Thus it also covers the maximum over any permitted rival class. Repeatedly enlarging the sample after checking this interval is outside the contract.

## A rule for an ideal teleportation link

With uniform Bell signs, the four Pauli flip triples each occur a quarter of the time. Let $p$ be the most requested axis probability. A one-bit partition into two pairs reveals exactly one correction sign, giving at best $(1+p)/2$. A singleton and a triple reveal all signs for one syndrome. For the remaining three, each sign is correct twice if the receiver inverts the singleton's prescription. This gives $3/4$. That inverted triple has odd parity. A frame must change at least one sign on the triple, costing at least a quarter of the least requested probability. Its best singleton score is therefore at most $(1+p)/2$ when the axis probabilities are sorted. Indeed for sorted probabilities $p\ge q\ge r$, $3/4-r/4\le(1+p)/2$ is equivalent to $q\le p$. An uninformative partition gives at most half.

The one-bit optima are $(1+p)/2$ for frames and $\max(3/4,(1+p)/2)$ for final readouts. The ideal preference changes at $p=1/2$. A noisy apparatus need not have that boundary. The operational distinction does not establish a computational speedup over classical algorithms. It is also different from [teleporting a quantum state through a constrained classical channel](https://arxiv.org/abs/1204.3840).

See the [evaluation script](../benchmarks/phoenix.py), [derived numbers](../results/phoenix.json) and [data terms](data.md#ibm-phoenix).

## Price a different readout from the same pair calibration

The [paired-sign chooser](matched.md) can price a test that tolerates both signs of disagreement. The following scenarios use the same 36,864-attempt pair record as the earlier prices. They are proposals for future measurements under an assumed common bound on conditional measurement errors. Treat the archive as having sign bias at most twice the displayed total variation value. Count 16 additional calibration attempts per new setting, 8 copy equivalents of overhead per job and 0.5 per entangler. The original calibration overhead is unknown.

| Total variation allowance | Disagreement upper limit | Extra product measurements | Extra paired measurements |
|---:|---:|---:|---:|
| 0 | 1.708% | 129,432 | 2,040 |
| 0.0005 | 1.758% | 202,237 | 3,611 |
| 0.001 | 1.808% | 359,534 | 7,098 |
| 0.002 | 1.908% | No quote | 74,933 |
| 0.0025 | — | No quote | No quote |

The measurement columns exclude future calibration and overhead. The first paired reservation including calibration is 2,056 copies. Charging the archive once brings the total to 38,920. The [price comparison](../results/paired-replay.json) includes the hypothetical surcharges separately. The chooser assigns part of the 10% miss allowance to uncertainty in the archive. It reports a 1% target above zero and 1.25% fresh-test false approval risk. A missing quote means this planner could not supply a bid under the error and search limits. At the last row an adverse error model can hide the entire difference even without a shot cap in the fresh problem. No measurement was submitted. There is no claim that the device meets any particular row.

~~~sh
python -m benchmarks.matched --phoenix "$DATA/bellpair_phoenix_results.json" \
    --out experiments-local/paired-replay.json --export experiments-local/paired-replay
python -ISB src/blackout/audit.py experiments-local/paired-replay/*/choice.json
blackout verify --log experiments-local/paired-replay/case-0/archive.json \
    --from-study experiments-local/paired-replay/case-0 experiments-local/paired-replay/case-0/choice.json
~~~

The [original experiment](data.md#independent-pair-calibration), this price grid and the one-bit feedback experiment have different roles. No feedback run supplied additional pair measurements.
