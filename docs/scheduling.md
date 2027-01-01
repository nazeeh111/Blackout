# Before booking the processor

A lab can know the worst-case reservation and still have no idea what it will pay on a typical run. A machine with slow job submission may favor large batches. On a different system the extra two-qubit gates could cost more than the copies saved. The joint planner prices both effects.

Start with [a pair of commuting parities](joint.md) that cannot be read together locally. One example is the gain in even-parity probability when replacing two Z detectors by two X detectors. Make **one** comparison and inspect the cost under different scenarios without changing the test.

~~~python
from blackout import Lab

lab = Lab.empty(2, source="pair", batch=500000, budget=500000, anytime=True)
q = lab.compare({"X0 X1": .5, "Z0 Z1": -.5})
plan = lab.joint(q, gain=.01, adaptive=True)
for rate in (.01, .05, .25, 1.):
    schedule = plan.schedule(disagreement=rate, overhead=8, entangler=1, chunk=512)
    result = lab.verify(schedule)
    print(rate, result["signal"], result["null"])
~~~

One attempted copy costs one unit. In this example each physical job costs eight extra units and each two-site gate on each copy costs one more. Use costs appropriate for your device. The numbers below are **conditional upper bounds on means**, rounded up. They exclude old archive charges and include any declared calibration, counted once at the base rate. This illustration declares zero calibration. The same adaptive test is used in every row.

| Assumed ceiling on disagreement | Expected extra cost at the target or better | Expected extra cost under the null |
|---:|---:|---:|
| 1% | ≤5,160 | ≤8,256 |
| 5% | ≤31,992 | ≤30,960 |
| 10% | ≤63,984 | ≤60,888 |
| 25% | ≤155,832 | ≤147,576 |
| 100% | ≤473,688 | ≤585,144 |

For comparison, starting without evidence, every qualifying local test costs at least **72,398** expected copies on a particular alternative and **44,156** on its paired null, even ignoring job overhead. In the first two rows, on those hard sources, the joint test's upper costs fall below both local floors. A negative flag means the bounds did not establish the result. With informative prior data or nonzero objective approximation, the schedule withholds that comparison. All hardware prices here are examples. A shorter expected run still has to fit the **full reservation** of 310,506 measurements plus calibration. With 512-copy jobs and the example prices, the worst bill is 625,868 units.

### Why the two disagreement inputs are different

* `lab.joint(..., disagreement=r)` makes a **power assumption** when designing the test. If that assumption fails, the test may miss real improvements. Omit it to use an archive-derived ceiling if available or the full physical range.
* `plan.schedule(disagreement=r)` asks for an **expected cost conditional on a scenario** within that design. The test's risk contract does not change. For both rows of the answer assume the actual disagreement is at most this value. If the scenario is wrong, only the conditional cost forecast loses its interpretation.

Omit `chunk` to search up to 80 candidate job sizes, minimizing the larger of the null and signal cost ceilings. Inspect the winning schedule. The verifier checks its upper bound without claiming the chunk is globally optimal.

~~~python
schedule = plan.schedule(overhead=8, entangler=1, disagreement=.05)
schedule.save("schedule.json")
print(schedule.chunk, lab.verify(schedule))

# After deciding to purchase this experiment, use a token-idempotent
# callback. Save the assigned test before sending the first job.
ticket = lab.start(plan)
lab.save("pending.json")
# result = lab.resume(schedule.collect(ticket, acquire, directory="jobs"))
~~~

The callback accepts a portion, measures `portion.circuit()` after the same source and returns `portion.reply(counts, job=provider_id)`. Keep the calibration valid through every job. See [recovery](stream.md). The `affordable` flag checks the cap and calibration in **attempts**. It does not enforce a cash limit. Prices are scenarios and can be changed between analyses. The saved schedule binds the displayed prices and chunk size. When verifying a completed study, `schedule_adherence` checks the actual grouping and stop against that scenario.

If a previously saved stream was closed manually before a decision, `schedule.collect` raises `blackout.IncompleteSchedule`. Its `receipt` holds the paid prefix. Use `lab.resume(error.receipt)` to book the evidence. The verifier identifies a manual stop. There is no permission to discard these shots or to reissue them.

Expected costs refer to the default decision stopping rule, complete returns, exactly one billed job per requested portion and no speculative parallel submissions. A shorter manual stop loses the power promise. A single full submission loses the early-cost promise. Verification of the design never attests provider billing.

## How the rate adapts

One stake tuned for a 1% disagreement rate can be ruined by a single adverse event. With `adaptive=True` the test also runs a fixed grid of sixteen positive stakes on the **same** four-cell histogram. Each stake is a separate account in the [prefix test](joint.md#more-general-alternatives-and-early-stopping). For approval, the primary account has allowance $\alpha/4$. The sixteen other accounts get $\alpha/64$ each. For the reverse sign, each of those sixteen gets $g/16$, with $g=\min(\alpha,\beta)/2$. Here $\alpha$ is the payment for the acquisition, $\beta$ the miss allowance. Take the strongest lower bound and strongest upper bound at each completed prefix. The union bound costs at most $\alpha$ across both signs and all times.

Approve a change when the lower endpoint exceeds its margin. A reverse bound below the requested target can end the test early without implying the change is harmful. In the power calculation give the primary terminal failure at most $\beta-g$. A premature upper crossing on a qualifying alternative costs at most $g$. This preserves the miss allowance for the one-sided test. A later consistency check can still prevent deployment. The 310,506 cap is sufficient for this rule and is larger than the optimal local fixed cap. Spending depends strongly on whether jobs can really stop.

## A verifiable bound on time to a decision

Consider the sign that would end the experiment under a given hypothesis. For the forward test, use the null and alternative boundaries from the [power derivation](joint.md). For the reverse test use the outcome $-Y$, threshold $a=-(\delta-e)+2v$ and lower mean $b=-e-2v$. In either case use the disagreement bound $c=\min(1,r+v)$. Here $e$ is the normalized approximation allowance and $v$ is the total variation allowance. The implementation also increases the threshold by $10^{-12}$ to leave room for rounding.

For a paid stake $\lambda$ with risk allowance $p$, define $F(y)=(1+\lambda y)/(1+\lambda a)$. For any positive $s$ let $L$ be the worst conditional inverse moment

$$L=\tfrac{c+b}2 F(1)^{-s}+\tfrac{c-b}2 F(-1)^{-s}+(1-c)F(0)^{-s}.$$

The maximum uses the smallest mean and largest disagreement because the inverse power is decreasing and convex. If the instrument starts another job after $j$ completed portions of size $B$, the accumulated wealth cannot have crossed this account's boundary there. Thus

$$\Pr(J>j)\le\min\{1,\exp[H]L^{jB}\},\quad H=s(\log(1/p)+10^{-6}).$$

This follows by conditional multiplication and Markov's inequality. Killing the inverse-moment product when another account stops the test can only decrease its expectation. The small log buffer is conservative. The last job may be short. All preceding jobs are full.

For $L<1$ and any nonnegative integer $k$, summing from zero and extending the tail gives

$$E[J]\le k+\frac{\exp(H)L^{kB}}{1-L^B}.$$

Also $J\le\lceil N/B\rceil$ and $E[T]\le\min(N,B E[J])$ for the reservation $N$, actual number of jobs $J$ and actual attempts $T$. The optimizer searches over accounts, exponents and $k$. The checker recomputes just the returned witness with 72-digit decimal arithmetic. A fixed terminal rule receives only its full bill. No normal approximation or simulated average enters this bound.

The [local information floor](joint.md#expected-cost-and-mixed-instruments) uses the two states with common disagreement $r$. Under the null exchange the roles in binary relative entropy. The per-copy information is then $-\log(1-\delta^2)/2$ and the required divergence is $\mathrm{kl}(\alpha,1-\beta)$. Both comparisons concern statistical tests which terminate and spend at most the specified error probabilities, including nonapprovals in the miss count. They do not lower-bound the cost on every state or after an informative prior. See [the independent trials](experiments.md) for where local measurements were cheaper.
