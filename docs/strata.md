# Repeated blocks for incompatible settings

A single detector can sometimes prove a gain quickly. It can also fail when a few unfavorable outcomes undo most of the evidence. A fixed test that randomizes among terms can spend many shots on variation introduced by the random choice itself. Stratification commits a **number of copies for each term** and inspects every complete block. It can measure a noncommuting objective one term at a time.

~~~python
from blackout import Lab

lab = Lab(log, anytime=True, batch=1_000_000, budget=1_000_000)
current = lab.compare(update, anchors=())
test = lab.validation(current, gain=.005, early=4096,
                      balanced=131072, block=2048, miss=.075)
comparison = test.run(acquire, checkpoint="validation.json")
print(test.status, lab.costs)
~~~

Choose `allocation="neyman"` on `lab.validation` or `lab.stratify` to split attempts using coefficient magnitude times the smoothed empirical standard deviation. The default `"information"` uses the likelihood design derived below. Both check the same kind of two-sided bound. The Neyman version had the slightly lower mean cost in the [48-source comparison](experiments.md#incompatible-terms-and-imperfect-checks).

`balanced` limits the additional stratified stage. The default is zero. `block` is the number of measured attempts in one complete cycle across settings. With a positive cap, [validation](envelope.md) can try a single-setting envelope, an allocation of repeated blocks, then a fixed test. It can skip one or both early stages. It preserves room for an unpruned terminal test if the current test is affordable and the next-round cost permits it. `miss` applies to the [fixed test](power.md). The two earlier stages use the ordinary simultaneous study allowance. A positive result always goes through the full comparison before deployment.

For direct control, use

~~~python
allocation = lab.stratify(current, gain=.005, shots=131072, block=2048)
if allocation:
    print(lab.verify(allocation))
    request = lab.start(allocation)
    lab.save("pending.json")
    print(request.allocation, request.blocks)
    for job in request.jobs(0):
        print(job.basis, job.shots, job.token)
    reply = request.collect(acquire, directory="jobs")
    result = lab.resume(reply)
    print(lab.verify(result))
~~~

Run the examples on independent or appropriately resumed studies. Each job is a labeled setting with a circuit and a required shot count. Count calibration per job in this stage. The callback supplies all outcomes or charges lost attempts, as in [the acquisition guide](operations.md). A manual caller can supply a flat list of job replies in block order with `request.reply(replies)`. Only complete blocks count as a finished return. If interrupted halfway through, finish or reconcile the outstanding jobs before using the result. Never retry with a more favorable subset. The lab keeps the parities from every job for later questions.

## How to combine different settings safely

Write the improvement as a constant $c$ plus a signed Pauli sum, with absolute approximation error at most $e$. Set $H=\sum_j |h_j|$, $w_j=|h_j|/H$ and $Y_j$ equal to the measured parity multiplied by the sign of $h_j$. The target is $S=\sum_j w_j E[Y_j]$ under the ideal source. The ideal improvement before approximation is $c+HS$.

Each block contains $n_j>0$ copies at setting $j$, with fractions $\pi_j=n_j/\sum n_j$. For each direction $s=+1,-1$ freeze a stake $t_s>0$ and centers $m_{sj}$. On a shot assigned to term $j$, multiply the corresponding account by

$$
F_{sj}=1+t_s\frac{w_j}{\pi_j}(sY_j-m_{sj}).
$$

Both possible factors must be positive. Charge a lost shot as $sY_j=-1$ in both accounts. Put $M_s=\sum w_jm_{sj}$. Conditional on the history, the expected factor on any assigned shot is at most its value with $sY_j$ replaced by $s E[Y_j]+2v$, where $v$ bounds total variation error. This upper bound is deterministic given the source and committed design. By iterating conditional expectation and then applying the arithmetic–geometric mean inequality, the expected product during a complete block of length $B$ is at most

$$
(1+t_s(sS+2v-M_s))^B.
$$

Thus the product divided by this bound is a nonnegative supermartingale **at block boundaries**. The within-block observations need not be identically distributed. The conditional response bound must hold even given previous outcomes within the block. It cannot be replaced by a retrospective bound on an average drift estimate.

With per-round payment $\delta$ and $N$ attempts through complete blocks, both inequalities

$$
sS \ge M_s-2v+\frac{\exp((\sum\log F_{sj}+\log(\delta/2))/N)-1}{t_s}
$$

hold simultaneously at all eligible stops except on an event of probability at most $\delta$. The right side is clipped to the physical range with numerical padding. The independent checker evaluates the log wealth at the recorded endpoints with rational factors and decimal logarithms. It checks block multiplicities, settings, lost measurements, the cost of every job and the sign totals shared with later questions. As with other proofs, use `lab.verify` to compare the projections with your actual private input.

## How the allocation is chosen

There is a useful exact calculation for an ideal planning model. Suppose an arm returns one binary sign with positive probability $p_j$ in $(0,1)$ and the null consists of all independent coin means $q$ with $\sum w_j q_j\le a<\sum w_jp_j$. Assume $0<a<1$. Minimize the maximum Bernoulli relative entropy across arms by lowering each $q_j$ from $p_j$ until every divergence equals the same number $z$ and $\sum w_jq_j=a$. Bisection suffices. Any smaller maximum leaves the weighted mean above $a$.

The slope of the divergence at that boundary, in sign coordinates, has magnitude

$$\lambda_j=\frac{p_j-q_j}{2q_j(1-q_j)}.$$

Choose $\pi_j$ proportional to $w_j/\lambda_j$. Convexity shows that $q$ minimizes $\sum\pi_j\,\mathrm{KL}(p_j\Vert q_j)$ under the null. Its value is $z$, which no other allocation can exceed because this same $q$ has divergence $z$ on every arm. Taking centers $2q_j-1$ and a common stake with $t w_j/\pi_j=\lambda_j$ recovers the likelihood ratio on each outcome.

This is a **continuous one-direction design for a hypothetical coin model**. The software uses smoothed pilot frequencies, shifts them toward the requested performance gap, solves both directions numerically, averages and rounds their allocations, then retunes the stakes. A detector can reveal more than its assigned parity. The ideal design calculation does not give a lower bound on every physical acquisition strategy. Changing the forecast or using a standard Neyman allocation can help. The validity of the block test is independent of the chosen forecast.

See the [fresh protocol](../benchmarks/strata_protocol.md) and [implementation](../src/blackout/strata.py).
