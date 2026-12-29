# What a late message is worth

Blackout simulates a reservation desk. It does not run an Azure service. Real arrivals drive a small network for which we can count all local strategies, including much better ones than we may learn. This distinction matters whenever a strong classical implementation beats the quantum option.

## The network

Two isolated dispatchers have one launch opportunity per frame. At a boundary each nonempty ingress requests a reservation for its pending batch. Its oldest request determines one of three classes. Each class offers two paths. The first dispatcher uses a row of a 3 × 3 mesh. The second uses a column. They contend at just one crossing. Each crossing offers two unit-capacity lanes, and its connectors determine which local choices collide.

A positive sign means equal route bits reserve distinct lanes. A negative sign means different bits reserve distinct lanes. If they collide one descriptor misses its deadline. Unpaired launches succeed. Missing an entire batch counts once. The model has a hard cutoff, no carryover, no packet service queue, and no resubmission. The default fabric has negative diagonal entries and positive off-diagonals. An operator may swap the two connectors at one of nine crossings or leave the network alone. Both teams get the same options. Removing this limit makes a perfect classical separation possible. Nothing in this exercise implies a benefit for unrestricted network design.

The routing abstraction represents pinned optical lanes, reservation locks or fixed time slots. To apply it, first check whether a real switching conflict has two interchangeable choices with this equal/opposite structure. If delay depends on a specific physical path within a parity, more timing or queue state is needed. This tool will not estimate such a system.

## Information at commitment

The two source adapters and credits are in [data](../data/README.md). We use a 100 ms accumulation window and a 4 ms deadline **from the launch boundary**. The message delay is 230 ms. A launch takes 500 µs. Thus a new message cannot help. Only frame boundaries emit class announcements. Earlier individual arrivals are never announced. Both sides can use the public pair of classes announced three frames ago, including nulls. Each also knows its own current class and whether it was busy in the previous frame. Neither sees the other's present class. The historical observation is indexed by a public code from 0 to 15. Six private types represent class times two busy states. There is also a silent type which never competes. A richer information set requires new bounds.

Delayed messages that arrive later in the deadline window can make an initial snapshot suboptimal. Custom configurations flag this case. If a current message arrives in time, the classical wait policy coordinates perfectly. A always emits +1 and announces its row. B emits the sign at that row and its current column. The report includes this rule and scores it over the test frames. The candidate table still describes blind alternatives. Delay is one way. Protocols with lock handshakes or local computation must increase the launch-time budget. We assume reliable shared history and pair heralding, including that an offer is publicly known before local arrivals. No device uses a click/no-click signal timed by the other pilot.

Training, validation and test use consecutive blocks. For each bundled input they use 7, 3 and 4 blocks respectively. The first corpus spans fourteen days. The second spans the elapsed source interval divided into fourteen equal windows up to frame rounding. At each boundary the previous traffic remains known with the same delay. No test return is used to fit or select a policy. The primary evaluation is offline. A classifier fitted to the entire validation interval could not be installed at its final boundary because the last remote observations would still be in flight. A separate settlement check drops one complete trailing block of training and validation before each cut. The test period and the splitwise class definitions remain fixed. This gives more than one message delay between a fit and its next use, but makes no assertion about physical installation time. For inference, the context cutoffs are fixed from the original prefix, so that check concerns policy fitting, not contemporaneous class discovery. For each physical fabric we try four precomputed classical controllers.

1. The class-only table has nine possible joint settings.
2. Local memory adds the previous busy bit.
3. A delayed table with the same private memory uses 64 pooled pseudo-observations per public context for smoothing.
4. A delayed table without smoothing fits each observed context separately. Unseen contexts take the training class-only policy.

All table fits are exact best responses over the finite local policies. Validation chooses the controller and patch with the fewest misses. A tie keeps the first one. These are strong *within the model*. The historical comparison below gives the hindsight optimum for a broader class of possible fitted mappings at this resolution. No claim covers full-history controllers, arrival timestamps as additional inputs, queueing policies, unrestricted reconfiguration or forecasting the particular public trace.

## A pair has to earn its cost

Within each delayed context we train one measurement angle per private type. Only use the pair if the training estimate beats the exact local solution after costs. Choose between this gate and no use at all on the validation period. The gating table is committed before the evaluation. It uses the delayed code at the launch boundary without consulting current traffic. Each offered, gated frame consumes one pair whether busy, unpaired or idle. The delivery offer, a reservation known to both controllers rather than an already stored state, is Bernoulli with probability equal to the smaller of one and the rate in pairs per second times the frame duration. These are expected counts. Fractional misses and fractional pairs are intentional. The policy cannot borrow tomorrow's supply, select successful measurements, or request a pair only on the basis of private traffic.

Contrast is initial visibility times the square of one minus twice the symmetric readout error, times exp(−storage time / coherence time). This is an isotropic phenomenological model. The default values 97%, 1%, 10 µs and 1,000 µs give 92.23185%. Extra readout time is 40 µs, so the pair stays available if its total time of 540 µs meets the 4 ms deadline. We do not represent that these parameters come from any one device. A price in equivalents of one missed launch is charged for every pair spent. Default supply is two pairs per second. Default monetary penalty is zero so that physical operating costs and the optional economic sensitivity can be inspected separately. The priced run uses 0.0002 missed launches per pair.

Storage and provisioning occupy a separate preparation path. The stated 10 µs starts at physical delivery just before readout. It does not start at the reservation announcement. An already stored pair held for the entire 100 ms frame would have contrast around $3.5\times10^{-44}$ under the default model. In that case the fitted gate stays off.

There are two separate fees. By default an unused offer is free. The optional offer fee charges every reserved slot of a subscribed stream even if the delayed code does not use it. Holding the Functions as-built default deployment fixed, its 8.52 expected saved launches, 9,526.6 consumed pairs and 691,200 offers imply a net saving of 6.61 if charged 0.0002 per use and a loss of 129.72 if charged 0.0002 per offer instead. Refitting at the latter fee turns the stream off. See [the operating sensitivity](../results/operations.json). An early herald independent of traffic with no added network wait is optimistic. These comparisons neither resolve distribution engineering nor certify a network as profitable. They help identify cases in which even ideal coordination cannot pay for itself.

## Measured inputs, modeled outcomes

| Last four blocks | Functions | Code + conversation |
|---|---:|---:|
| Source calls, full trace | 1,980,951 | 28,185 |
| Test frames | 3,456,000 | 10,038 |
| Test launch descriptors | 371,254 | 4,311 |
| Test frames with both dispatchers active | 12,351 | 237 |
| As-built, validation-selected classical misses | 987 | 55 |
| As-built, default hybrid expected misses | 978.48 | 54.14 |
| As-built, expected pairs consumed | 9,526.6 | 1,697.6 |
| As-built, hindsight best classical misses | 678 | 26 |
| As-built, ideal quantum lower bound on misses | 664.85 | 19.95 |
| Selected single swap, classical misses | 100 | 24 |
| Selected single swap, hybrid expected misses | 100 | 24 |
| Selected single swap, pairs consumed | 0 | 0 |

The last digit of each tabulated ideal lower bound is rounded down. The as-built hybrid's apparent gains are too small to beat the hindsight local controller. They depend on a validation choice which can vary with contrast. A trained policy can lose to its own lower-noise version or the reverse. In both corpora the selected swap was row 2, column 3 in one-based coordinates. There is no demonstrated operational quantum advantage here. The large result is a *classical* wiring intervention in an assumed fabric. Repeating the replay with a quantum budget of zero is a useful control.

### An upper certificate as a procurement test

Freeze a fabric and a test period. Group simultaneous launches by their delayed public state. Use the signed count of each joint private type as the game weight. Noncompeting frames have zero additional possible benefit. Compute one exact rational quantum upper bound per nonempty context, allowing arbitrarily many qubits and perfect operations. Multiply the complement of each upper bound by its paired count and add. This yields a lower bound on misses in the indicated observation model. It is valid even for a controller designed with hindsight knowledge of the frequency table, as long as it is not told the current remote class or extra history. Resources and random seeds must be independent of each current draw conditional on the public code. It does not allow a schedule memorizing the test trace.

On the Functions test set, the original fabric requires at least **664.850225 expected misses** even under those advantages. The selected classical patch misses **100**. On the patched fabric the lower bound is 84.9564. On the inference trace, an ideal one-pair policy fitted in hindsight to the original fabric can achieve 19.9557111 expected misses. This beats the validation-selected patched classical score of 24 under unequal knowledge of the test distribution. Giving both sides the same hindsight changes the comparison. The classical minimum on the selected patch is 15, better than the original quantum lower bound of 19.95571009. Another permitted patch reaches 14 classically. A hindsight quantum policy on the selected patch reaches 12.155647. These are distribution-specific capacity comparisons, separate from trained, noisy, prospective performance.

Even among the precomputed classical candidates, a different frozen controller would have missed 956 and 54 on the two original fabrics. Both beat the respective default trained hybrids on these test data, but lost validation. Dropping a full settlement block at both cuts still selects the same swap and 100 and 24 classical misses. The as-built fitted controllers then miss 845 and 60. These fluctuations are a warning against treating a small empirical difference as stable evidence.

Inspect [dispatch.json](../results/dispatch.json), [envelope.json](../results/envelope.json), [inference.json](../results/inference.json) and the [sensitivity runs](../results/sensitivity.json). Run `python3 -B verify_lab.py` to check the certificates against the aggregate tables. The aggregate format retains the sufficient statistics of these policies. A different lag, new local observations or a service queue requires the raw arrival trace.

## Your traffic

Use a UTF-8 CSV with header `time_ms,side,class` and rows such as `42.125,A,1`. Use A or B and class 0, 1 or 2. Use nonnegative numeric milliseconds and up to three decimal places. Origin is the first occupied frame aligned to the input clock, not the time of the first request. Ties use file order. Provide traffic from both sides in every chronological split. The [tiny fixture](../data/example.csv) exercises a predictable stream where delayed messages suffice. It is synthetic.

Run `python3 -m blackout replay your.csv --frame-ms 100 --delay-ms 230 --deadline-ms 4 --price 0.0002`. The browser works locally on files up to 12 MB. The CLI streams CSV input but retains the earliest call per side per occupied window in memory. An optional `--mesh` takes a three-by-three JSON matrix of +1 and −1. Add `--offer-price 0.0002` for a charge on every offered pair in a subscribed stream or `--guard-blocks 1` for the settlement sensitivity. Both implementations default to seven blocks for custom CSV. The CLI also accepts the supplied window JSON unchanged. The browser and Python use separate numerical optimizers. Slight deviations are expected for heuristic policies, while the exact classical cap and certificates must agree.

## When old announcements keep their value

The [online benchmark](online.md) reruns the same chronology with delayed learning. A controller using more history can beat the original snapshot's ideal quantum floor. The observation contracts are different. The recent-class test gives both sides exactly the same older message and checks all binary operations on one noisy pair.
