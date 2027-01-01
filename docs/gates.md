# When only some copies can go through entangling gates

Suppose you can prepare 10,000 copies but only afford 6,000 CNOTs in the measurement stage. Can you still verify a one-percentage-point improvement in parity success?

For the experiment below, **yes**. A purely local experiment needs at least 124,109 copies. A single Bell measurement on every copy can meet the risks in 6,164 copies, which would exceed the gate budget. Blackout combines two ordinary product settings with a shorter Bell job. A verified design uses **5,965 CNOTs**. No adaptive mixture in the stated class can succeed with fewer than **5,918**. The intermediate budgets are open.

This is a fresh experiment with two commuting Pauli signs that conflict locally. It tests a gain of at least 0.01 against every nonpositive gain. It requires at least 90% power **with complete returns when the disagreement probability is at most 5% on the alternative**. False approval is limited to 1.25% without that assumption. The published frontier assumes ideal measurements. The gate budget excludes source preparation. The copy cap excludes calibration. These are finite statistical bounds, not measured hardware costs.

## Run the design

~~~sh
python examples/gate_budget.py --out gate-lab
blackout verify --log gate-lab/initial.npz --from-study gate-lab \
    gate-lab/budget.json gate-lab/offer.json gate-lab/decision.json \
    gate-lab/selection gate-lab/retasked.json
python -ISB src/blackout/audit.py gate-lab/budget.json gate-lab/offer.json
python -ISB scripts/check_gates.py
~~~

The example starts from a circuit change, saves the random assignment before the first simulated job, reopens it, evaluates measured counts and exports the selected circuit. It also asks a new question about YY without requesting any further measurements.

~~~python
from blackout import Circuit, Lab, Update

lab = Lab.empty(2, source="link", anytime=True, budget=10_036,
                batch=10_000, calibration_shots=12)
swap = Update.between("link", Circuit(2), Circuit(2).h(0).h(1),
                      {"Z0 Z1": -.5})
current = swap.select(lab, anchors=()).comparison
pair = lab.joint(current, gain=.01, disagreement=.05, matched=True)
budget = pair.gate_budget(copies=10_000).refine(10)
print(lab.verify(budget))
print(budget.classify(6_000))
offer = budget.hybrid
if offer is not None and offer.affordable:
    ticket = lab.start(offer)
    lab.save("waiting.json")
    for job in ticket.jobs:
        print(job.index, job.shots, job.qasm())
~~~

Alternatively, `pair.mix(copies=10_000, gates=6_000)` attempts exactly that allocation, rounding the gate count down to whole joint readouts. It returns `None` if it cannot certify power. `refine` searches for cheaper allocations and changes only the feasible upper endpoint. It has no authority to rule out a budget. Only a verified lower witness does that.

A hybrid assignment has up to two ordinary jobs followed by a paired job. Use `job.circuit()` or `job.qasm()` for **each**. Do not send the assignment's private random numbers to a device. Use a persistent, token-idempotent callback after applying the specified source preparation. The operator returns `job.reply(counts, job=provider_id, lost=erasures)`. Keep calibration valid for each job and use an independent private generator. A fixed seed is accepted for simulated sources only.

~~~python
restored = Lab.load("waiting.json", lab.initial, expected=offer)
answer = restored.pending.collect(acquire, directory="jobs")
decision = restored.resume(answer)
restored.save("after.json")
print(restored.verify(offer))
print(restored.verify(decision))
swap.select(restored, anchors=()).export("approved")
~~~

Preserve the checkpoint and receipt directory together. Reloading checks the saved assignment against the embedded price before making any jobs available. Pass an independently retained offer as above to reject a different valid experiment on the same source. If two assignments used the same offer, require the exact assignment with `expected=ticket.token` from the submission journal. Checksums cannot authenticate a wholesale replacement of that journal and its inputs.

See [the operator contract](operations.md). The trial uses every scheduled copy. Missing signs veto approval by the mixed test. Individual local signs contribute to their own parity totals, and joint signs contribute to both parities and their product. Subsequent changes may use these totals. They cannot recover arbitrary other words or treat a joint outcome as independent product outcomes. The export contains the incumbent if a replacement is unverified. Separate consistency checks can prevent deployment even when a statistical test passes.

## Two resource limits

| Available measured copies | Required CNOTs, lower bound | CNOTs in a verified design | Product copies in that design |
|---:|---:|---:|---:|
| 6,000 | Insufficient copies | — | — |
| 6,164 | 6,117 | 6,164 | 0 |
| 10,000 | 5,918 | 5,965 | 4,035 |
| 20,000 | 5,397 | 5,445 | 14,555 |
| 50,000 | 3,846 | 3,885 | 46,115 |
| 100,000 | 1,255 | 1,277 | 98,723 |
| 124,109 | 0 | 0 | 124,109 |

See [the certificates](../results/gates.json) and [the generator](../benchmarks/gate_budget.py). The checker requires both published endpoints in each row and verifies their witnesses at the input precision and at the exact fractions 1/80 for size, 9/10 for power, 1/100 for gain and 1/20 for disagreement. It never infers an impossibility from an unsuccessful search. Reproducing a feasible count does not certify optimality unless both endpoints agree.

The gate planner uses a **fresh, exact** two-sign objective with no pilot evidence or approximation allowance. A prior with actual measurements changes the experiment. Use [the archive chooser](matched.md) for that case. `classify` concerns physical copy and gate limits only. Check the chosen test's `affordable` flag separately for the study's batch and calibration budget. A pure local endpoint uses the local randomized experiment in [the joint derivation](joint.md#the-local-minimum). The zero-gate endpoint is reported only when its ideal test and minimum are both checked.

## Why an adaptive gate schedule cannot evade the lower bound

Use the notation and [hard state pair](joint.md#the-local-minimum) for the comparison $D=(P-Q)/2$. Let $\delta$ be the normalized target and $r$ the disagreement ceiling. Compare $d=0$ and $d=\delta$ at common disagreement $r$. If conditional total variation error $v$ is allowed, include the case where the delivered copies are independently perturbed by trace distance $v$ towards each other. The delivered means are $d_0=2v$ and $d_1=\delta-2v$. Assume $4v<\delta$.

**Instrument class.** The policy may choose a different measurement before each copy using arbitrary prior classical results and private randomness. It may stop early. It has no quantum memory between copies or preshared entanglement. Each copy's gate allowance is committed before its outcomes. Allow arbitrary one-copy measurements at the full rate and the positive product effects specified in [the local proof](joint.md#the-local-minimum) at the cheap rate. In a gate implementation with free single-site operations and local detectors, $2h$ sites have incompatible axes. Fewer than $h$ pairwise gates leave at least one of those sites untouched by entanglers. With product ancillary resources and no other nonlocal primitive, the cheap class therefore covers these circuits. A matching of $h$ CNOTs realizes the full readout. Routing, crosstalk, native gate decompositions and other hardware costs can increase the physical price.

With at most $N$ copies and at most $J$ full readouts on every path, give the policy **all** the following data:

* $N-J$ independent local signs, each with mean $d_i$ under hypothesis $i$.
* $J$ independent complete joint labels, each reporting a disagreement with probability $r$ and a conditional positive sign with probability $(1+d_i/r)/2$.

These data dominate every strategy in the class. A local sign can simulate each cheap measurement on the hard pair. A full label can simulate any single-copy measurement because the states commute and the conditional degeneracies contain no further information. It can also simulate a local sign by replacing a zero with a fair sign. To follow an adaptive policy, consume local signs first for cheap requests, and consume full labels for the remaining requests. The bounds on total requests and full requests ensure this never runs out. This is a direct comparison of statistical experiments in the sense of [Blackwell](https://doi.org/10.1525/9780520411586-009).

Conditional on $K=k$ disagreements, the sufficient data are two independent counts. Write $B(n,p)$ for a binomial probability vector. The count law under hypothesis $i$ is

$$F_{i,k}=B(N-J,(1+d_i)/2)\otimes B(k,(1+d_i/r)/2).$$

For any $\lambda\ge0$ a size-$\alpha$ test has power at most

$$\lambda\alpha+E_{K\sim B(J,r)}\sum_x[F_{1,K}(x)-\lambda F_{0,K}(x)]_+.$$

The proof is pointwise subtraction of the multiplier times the null probability, as in [the paired limit](matched.md#rule-out-a-cheaper-collective-measurement). If the result is less than $1-\beta$, no policy with those caps can qualify. Every smaller $J$ is also excluded by the simulation. This yields a lower bound of $h(J+1)$ reserved pairwise gates. When $J=N$ is excluded the copy limit itself is impossible. The result does not cover entangling different copies together or reserving a small gate count only in expectation.

The verifier gives each band of $K$ values its most informative endpoint, the largest $k$. For each count of favorable paired signs it sorts the rounded local likelihood ratios and sums only the positive surplus, using integer weights. A rounded binomial law differs from its exact law in total variation by at most $(N+1)^2/2^{224}$ using the downward mode recurrence. Total variation of the product is bounded by the sum. The check adds $4(1+\lambda)(N+1)^2/2^{224}$ and rounds the band contributions up. The floating search is not evidence.

## How two weak experiments can jointly pass

Let $L=N-J$ be the number assigned to product settings. Independently choose fairly between $P$ and $-Q$ for each of these copies. Group the assignments into jobs. Count positive signs as $S$. Before acquisition, publish a nondecreasing table $s\mapsto\alpha_s$ of conditional paired test levels. This allocates more of the acceptance region to histories that already favor the candidate. It does not give every history a fresh error allowance.

Let $f>0$ be the small positive gain floor, $a=f+2v$ and $p_0=(1+a)/2$. A nonimproving proposal, or any $d\le f$, makes $S$ stochastically no larger than $B(L,p_0)$. To see this, condition on the setting counts and dominate each local sign by a sign with success rate at most its ideal rate plus $v$, clipped at one. Average the independent random assignments. The analogous lower law on an alternative is $B(L,p_1)$, $p_1=(1+\delta)/2-v$. These couplings allow conditional variation during acquisition. They require that the physical conditional bounds remain valid given the assignments and previous results.

The verifier checks $\sum_s B(L,p_0)_s\alpha_s\le\alpha$. After seeing $s$, perform the [paired test](matched.md#price-drift-and-approximation-explicitly) with this level and the same error ceiling. The conditional error bound and monotonicity give the full size guarantee. The table can be proposed by a Gaussian score without assuming Gaussian data.

Power requires complete outcomes. The detector's variation allowance applies to the measurement law before loss. At an independent loss probability of 0.0001 per copy, a test that vetoes any loss can pass at most about 36.8% of the time on 10,000 copies. No detector variation allowance recovers the missing outcomes.

For power let $b=(\delta-2v-a)/(1+a)$, $c=(r+a)/(1+a)$ and $U_k(t)$ denote the optimal fair-sign test's conditional power at level $t$ against positive probability $(1+b/c)/2$. The same dilution argument as for the paired test gives the bound

$$
\sum_s B(L,p_1)_s\ E_{K\sim B(J,c)} U_K(\alpha_s-2^{-38})
    - (1-b)^J - 2^{-38}.
$$

The extra debit $(1-b)^J$ covers the veto if no positive sign remains. It is needed because some conditional levels can exceed one half. Each transformed positive probability is at least $b$. The implemented levels use 36 binary fractional bits and lie between $2^{-26}$ and $1-2^{-26}$. The paired rounding argument applies at both ends by symmetry, using the smaller of the two tail probabilities. The checker debits another $2^{-96}$ in conditional size for the count table and rounds its power down. Both expectations use conservative band weights. Only a lower bound of at least $1-\beta$ yields a purchasable proposal. A larger assumed disagreement than the source actually has remains safe. A smaller one can invalidate the power claim.

## The leading cost for a family of weak signals

The finite checks also suggest a simple pricing rule. The following statement concerns the mathematical tests with arbitrarily fine randomization and unrestricted count precision. The shipped planner has finite search limits. Do not substitute this limit for a finite certificate.

Let the ideal normalized gain threshold $\delta$ tend to zero, possibly with varying $r$, such that $\delta/r\to0$. Let $0\le v<\delta/4$ and set $u=\delta-4v$. Hold $\alpha,\beta$ fixed in $(0,1/2)$. Write $\Phi$ for the standard normal distribution function, $z_p=\Phi^{-1}(p)$ and $C=(z_{1-\alpha}+z_{1-\beta})^2$. A cheap copy costs 1 and a full copy costs $c\ge1$, possibly varying. Ignore fixed overhead. Among the classically adaptive policies just defined with a **hard maximum bill**, the infimum bill for these risks satisfies

$$B_*=(1+o(1))\, C\,\min(1,cr)/u^2.$$

The leading price threshold for a joint copy is $1/r$ local copies. At that scale neither adaptive switching nor random mixtures can improve the leading minimax constant. This statement gives no rule at the one-sided boundary $r=\delta$ and no lower bound on the **average** price of early stopping.

**Achievability.** For any fixed $\varepsilon>0$, take $\lceil(C+\varepsilon)/u^2\rceil$ local measurements or $\lceil(C+\varepsilon)r/u^2\rceil$ paired measurements, whichever has lower nominal price. The rounding of the sample count is negligible in either arm. Use a positive floor $f=o(u)$ and a vanishing risk debit. Under the adverse local laws the standardized binomial shift tends to $\sqrt{C+\varepsilon}$ by the ordinary central limit theorem. For paired measurements $b/u\to1$ and $c_{\rm dis}/r\to1$ where $c_{\rm dis}=(r+a)/(1+a)$. The expected disagreement count diverges as $(C+\varepsilon)(r/u)^2$. Its ratio to its mean converges to one, and the conditional binomial shift $b\sqrt K/c_{\rm dis}$ tends in probability to $\sqrt{C+\varepsilon}$. The conditional tests therefore have limiting power $\Phi(\sqrt{C+\varepsilon}-z_{1-\alpha})>1-\beta$. The zero-positive veto costs a vanishing amount since $Jb\to\infty$.

**Converse.** Use the perturbed hard states above. For a budget $B$, expose the dominating sign or joint label at each step. Under the null the single-observation likelihood ratio is $1+X$ with conditional mean increment zero. For a cheap sign $s=\pm1$, $X=us/(1+2vs)$. For a nonzero full sign $s=\pm1$, $X=us/(r+2vs)$, and it is zero on agreement. The respective conditional second moments are

$$v_L=u^2/(1-4v^2),\qquad v_J=u^2 r/(r^2-4v^2).$$

The sum of these predictable variances is bounded on every transcript by $V=B\max(v_L,v_J/c)$. All increments are uniformly $o(1)$ because $\delta/r\to0$. Suppose along a subsequence the bill beats the stated constant by a fixed fraction. Pass to a further subsequence with $V\to V_0<C$.

Give the discriminator extra data. After stopping, use auxiliary independent fair signs under the null with likelihood ratios $1\pm t$ to fill any missing predictable variance up to exactly $V$. The remaining variance is known from the transcript. Split it equally among a deterministic number of such signs tending to infinity, so $t=o(1)$. Unused original steps can have zero increments. This defines a valid augmented experiment under both hypotheses, and forgetting the auxiliary signs restores the original one.

Under the null $\sum X$ tends to a centered Gaussian of variance $V_0$. For completeness, for fixed real $h$ multiply the factors $\exp(ihX+h^2 E_{\rm past}X^2/2)$. Each conditional expectation differs from one by at most a constant times the maximum increment magnitude times the conditional variance, by Taylor expansion. The partial products are bounded by $\exp(h^2 V/2)$. Telescoping expectations shows the full product has expectation tending to one. Exact total predictable variance now gives the Gaussian characteristic function. Also $\sum X^2-V\to0$ in mean square by orthogonality of the centered squares and the vanishing increment bound. Hence the log likelihood $\sum\log(1+X)$ converges under the null to $N(-V_0/2,V_0)$, since the sum of cubic remainders tends to zero in probability.

The likelihood ratios themselves have uniformly bounded second moments. Divide each squared factor by $1+E_{\rm past}X^2$ and multiply to obtain a mean-one martingale. The product of the denominators is at most $e^V$. Thus the positive-part dual passes to the limit at every fixed multiplier. At the lognormal upper $\alpha$ quantile the limiting power bound is $\Phi(\sqrt{V_0}-z_{1-\alpha})$, also valid at $V_0=0$ by taking multiplier one. It falls strictly below $1-\beta$. This proves the lower limit. Letting $\varepsilon$ decrease to zero finishes the argument.

All scope restrictions matter. In particular the source is freshly sampled and the rate ceiling is fixed for the alternative. The hard case may vary with the target. The argument does not transfer unchanged to a detector with different drift envelopes by setting, a cost bound that holds only with high probability, or a laboratory already holding informative data.
