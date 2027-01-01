# Decide which measurement to buy

A lab wants to replace two Z readouts with two X readouts. The outcome of interest is the probability of even parity. Both probabilities may be close to one half. A 1% difference then costs a lot to detect on separate copies. But a joint measurement can see the difference directly. If the two parities usually agree, the important data are the rare copies on which they disagree.

One local measurement can tell you whether paying for that entangling gate makes sense. Since $(XX)(ZZ)=-YY$, the disagreement probability equals $(1+\langle YY\rangle)/2$. An existing Y histogram can put an upper bound on it **before committing a joint job**. It can even establish that the requested effect is out of reach.

## From an archive to a price

~~~python
from blackout import Circuit, Lab, Parities, ParityLog, Update

# Illustrative pilot. 30 equal and 2,018 unequal pairs of Y outcomes.
log = ParityLog("link", 2, (Parities("pilot", "Y0 Y1", 30, 2018),),
                provenance="simulation")
lab = Lab(log, anytime=True, batch=200_000, budget=200_000,
          calibration_shots=12)
swap = Update.between("link", Circuit(2), Circuit(2).h(0).h(1),
                      {"Z0 Z1": -.5})
q = swap.select(lab, anchors=()).comparison
offer = lab.readout(q, gain=.01, overhead=20, entangler=.5)
print(offer.status, offer.selected, offer.shots)
print(lab.verify(offer)["priced_costs"])
offer.save("readout-price.json")
~~~

One unit is the price of one attempted copy. Each submission costs 20 extra units and each CNOT on each measured copy adds half a unit. The example chooses one joint job of 4,188 attempts at a maximum future bill of 6,314 units. The product option would cost up to 129,496 units. Both options use the same 2,048 pilot attempts. With 2 equal pairs instead of 30, the upper limit on disagreement falls below 1%. The result becomes `below_target` with no job. A positive effect smaller than the requested target could still exist.

The two bids use one fixed noise contract. Set `tv` on the lab to an upper bound valid for **both** detectors including any entangling gates. Compare separate prospective scenarios if their error bounds differ. The budget counts attempts including calibration. It does not enforce a cash limit. If two options are affordable, the lower worst-case bill wins, with ties going to product readout. A product option pays up to one job per measured term. The joint price includes every pair in the chosen matching. Specify `pairs=[(i,j), ...]` to prescribe directed CNOTs. Allow for routing cost in the estimate. The program does not infer device connectivity, queue time or price.

* `priced` gives `offer.plan`. The two designs remain available through `offer.local` and `offer.joint`. An absent joint bid can mean the objective has the wrong form, the implementation reached a numerical limit or the hardware menu excludes the required circuit. The comparison concerns supplied offers. No claim about every conceivable instrument follows.
* `over_budget` means an available bid exceeds the attempt cap. `unpriced` means neither route returned a verified price.
* `below_target` means the parity evidence already bounds the improvement below the specified gain. It gives no permission to deploy the candidate.

### Use the selected instrument

~~~python
if offer.affordable:
    assigned = lab.start(offer)
    lab.save("waiting.json")
    # The callback receives one assigned job and returns its full receipt.
    reply = (acquire(assigned) if offer.selected == "joint"
             else assigned.collect(acquire, directory="jobs"))
    result = lab.resume(reply)
    lab.save("after.json")
    print(lab.verify(offer), lab.verify(result))
    final = swap.select(lab, anchors=())
    if final.accepted:
        final.export("approved")
~~~

The callback must apply `job.circuit()` to the original source, measure `job.shots` copies and return `job.reply(counts, job=provider_id, lost=losses)`. The string key uses the highest bit first. Keep the assignment private and journal the mapping from `job.token` to the external submission. Reopen `Lab.load("waiting.json", log, expected=offer).pending` and reconcile that submission before any retry. See [recovery and noise](operations.md). The matched rule is fixed. A partial return or an erasure prevents approval by this test. All returned marginal parities remain in the study. The final physical consistency check can withhold deployment even when the test passes.

For a file handoff to a trusted lab operator using an existing `Shadows` or `ParityLog` archive, run

~~~sh
blackout price original.npz --choose --gain '{"X0 X1":0.5,"Z0 Z1":-0.5}' \
    --detect .01 --budget 200000 --batch 200000 --calibration 12 \
    --overhead 20 --entangler .5 --reserve --out quote
blackout verify --log original.npz --from-study quote quote/price.json
~~~

Read `selected`. For a joint job give the operator only `request.json` and `measure.qasm`. Use the [joint reply format](joint.md#try-the-decision). A product bid uses [the separate jobs](power.md#use-the-instrument-only-when-ready) in `jobs.json` and the local assignment. Keep the software's private randomization independent of the source and outcomes. Never redraw until a favorable assignment appears. To request only the paired-sign calculation use `blackout price ... --joint --matched` or `lab.joint(q, gain=.01, matched=True)`. Direct quotations use a conditional power contract, described below.

## Try two archived sources

The installed package includes derived counts for sixteen preparation sessions. For a completely offline price comparison, use one stored Y-setting histogram from each of two sessions.

~~~sh
blackout sample fez-37-45-8dd900 --bases YY --out fez-pilot.json
blackout sample torino-87-88-181797 --bases YY --out torino-pilot.json
for device in fez torino
do
  blackout price "$device-pilot.json" --choose --gain '{"X0 X1":0.5,"Z0 Z1":-0.5}' \
      --detect .01 --budget 250000 --batch 250000 --calibration 16 \
      --overhead 8 --entangler .5 --out "$device-quote"
  blackout verify --log "$device-pilot.json" --from-study "$device-quote" "$device-quote/price.json"
done
~~~

The first Y histogram has 135 equal outcomes out of 2,048. The second has 366. In the perfect-detector scenario their disagreement ceilings are respectively 9.83% and 22.55%. Blackout quotes 12,710 and 29,191 additional measured copies. These are cost projections. The original [hardware records](data.md#native-pauli-records-on-ibm-fez-and-torino) contain product measurements. They cannot reveal how the entangling readout would actually have performed. Device conditions can change and a historical source label cannot be assigned to a different preparation.

## How close to the best possible measurement?

The hypotheses concern an improvement in parity success of at least 0.01 versus no improvement. The false approval limit is 1.25% and the miss limit is 10%. In this table the disagreement ceiling $r$ is **given for the alternative**. Each price starts from scratch and excludes calibration and auditing. The fixed joint readout uses one CNOT per two-wire copy. All numerical limits follow from [checkable witnesses](../results/matched.json).

| Disagreement ceiling | Ideal collective floor | Ideal paired cap | Corrupted-copy floor | Paired cap with error |
|---:|---:|---:|---:|---:|
| 2% | 2,308 | 2,348 | 3,625 | 3,952 |
| 5% | 6,129 | 6,164 | 9,588 | 9,860 |
| 10% | 12,368 | 12,395 | 19,328 | 19,595 |
| 25% | 31,003 | 31,029 | 48,447 | 48,727 |
| 100% | 124,109 | 124,109 | 193,920 | 194,311 |

At 5% disagreement **35 copies** separate the ideal upper and lower limits. Even measuring all copies together cannot circumvent the floor. The [ideal local minimum](joint.md#the-local-minimum) is 124,109 in every row. Full disagreement removes this advantage. At exactly 1% disagreement the [special one-sided test](joint.md#the-joint-minimum-near-a-one-sided-alternative) is best of these designs, with an exact minimum of 763.

The last two columns use a hypothetical error bound of 0.0005. The floor allows adversarial preparation error of this trace distance on each independent copy. The paired cap tolerates conditional total variation error up to this value on each complete measured outcome. Preparation error of this size induces measurement error within the second model. These columns concern different scopes of error. A device's reported average gate infidelity cannot be substituted into this table.

## Why the matched test works

Let $P,Q$ denote commuting signed Pauli products with locally incompatible factors. Rescale gain above the margin to $D=(P-Q)/2$ as in [the joint model](joint.md#scope-and-notation). A joint outcome $Y$ is $+1,0,-1$. Write $d=E[Y]$ and $m=\Pr(Y\ne0)$. The full table has four sign pairs, including two types of zero. The three probabilities after combining zeroes are $(m+d)/2,1-m,(m-d)/2$.

### Keep both kinds of disagreement

First assume independent, identical noiseless draws. Given $K=k$ nonzero signs, the number of positive signs is binomial with parameters $k$ and $(1+d/m)/2$. Under $d\le0$ its success probability is at most one half. Use a one-sided randomized binomial test of size $\eta$ at one half. Equivalently, for $j$ positives, approve when the fair-binomial probability above $j$ plus an independent uniform multiple of the mass at $j$ is at most $\eta$. The theoretical test allows its size even at zero disagreements. The implementation vetoes an empty set and explicitly pays for the resulting power loss.

For a fixed count the test is most powerful at each success probability above one half by monotone likelihood ratio. Its approval probability increases with every change from minus to zero or zero to plus. To see this, couple consecutive fair-binomial counts by appending one fair coin. Appending a negative sign increases the upper-tail probability at the same positive count. Appending a positive sign decreases it at the shifted count. The randomized interpolation obeys the same ordering. Vetoing zero positive observations preserves monotonicity.

The unknown disagreement does **not** require a grid of unproved source models. At fixed $d>0$, increasing $m$ can be simulated by replacing some zeroes by independent fair signs. Conditional on the original $K$, the resulting rule still has size $\eta$ on fair signs and is symmetric in the original signs. It cannot have greater power than their most powerful conditional test. This argument concerns the theoretical test before the veto. Thus its worst power over $d\ge b,m\le c$ occurs at $(b,c)$. There the power is the binomial average over $K\sim\mathrm{Bin}(n,c)$ of conditional powers at $(1+b/c)/2$.

### Price drift and approximation explicitly

Let $\delta$ be the normalized target, $e$ the normalized approximation allowance and $v$ the conditional total variation bound. A true nonimprovement implies $d\le e$. Choose a small positive floor $f>e$. Under $d\le f$, each measured sign distribution is stochastically dominated by the same law obtained from the ideal distribution by moving up to $v$ probability from the lowest available outcomes to the highest. Its mean is at most $a=f+2v$. On a qualifying alternative $d\ge\delta-e$, the analogous lower law moves $v$ from positive to negative, leaving $m$ unchanged. Positive mass suffices because the planner requires $\delta-e-2v>a$. These conditional comparisons extend to the complete sequence by quantile coupling with independent uniforms.

Independently replace each sign, including zero, by $-1$ with probability $a/(1+a)$. This order-preserving transformation takes a mean $u$ to $(u-a)/(1+a)$. The upper null law now has nonpositive mean. The lower alternative law has mean and disagreement bounded by

$$b=(\delta-e-2v-a)/(1+a), \quad c=(r+a)/(1+a).$$

Here $b$ is a lower bound and $c$ an upper bound. The conditional sign calculation applies to the dominating independent laws. The actual device need only meet the conditional error contract. The power proof requires complete outcomes. The veto costs at most $\eta(1-b)^n$ since the chance of a nonzero sign is at least $b$. With at least one sign and none positive, the fair-binomial strict upper tail already exceeds the allowed size.

Only two independent binomial draws are needed to transform a histogram, one for original positives and one for original zeroes. A third uniform draw breaks ties. The instrument never needs these draws. The test assigns 192 private bits before acquisition, in three groups of 64. The ideal size is $\eta=\alpha-2^{-38}$, for this acquisition's allowance $\alpha$. For each integer quantile the lattice error in total variation is at most $(n+1)2^{-64}$, by summing the probability error across its atoms. The mode-centered recurrence in [the count library](../src/blackout/_binomial.py) rounds downward with total unnormalized error at most $(n+1)^2$ against a mode of $2^{224}$. The same small error bound applies when evaluating the randomized survival probability. Using the upper edge of a tie cell loses at most another $2^{-64}$ in power. Two quantiles, all mass rounding and the tie rule together cost less than $2^{-38}$ for the supported $n\le10^6$. The power checker debits this allowance as well as the veto. It independently brackets the two realized quantiles before checking a deployment.

To translate probability rounding into **power** error, set $h=4(n+1)^2/2^{224}$. This bounds the normalized mass error and the upward survival padding. Between sizes $\eta-h$ and $\eta$ the active fair-binomial cutoff is on the decreasing side, where the fair atom is at least $(\eta-h)/(k+1)$ because the inclusive tail is at least $\eta-h$. At fixed $k$ the randomized power curve is piecewise linear with slope bounded by the reciprocal of that atom. Thus the size perturbation costs at most $h(k+1)/(\eta-h)$ in conditional power. Even at $10^6$ attempts and $\alpha=10^{-8}$ this bound and the two quantile costs leave room within the stated rounding debit. If an enclosure straddles a quantile or tie, the checker recomputes the specified rounded integer law to determine a unique result.

### Rule out a cheaper collective measurement

Use [the hard pair of commuting states](joint.md#the-local-minimum) with $m=r$ common to both. For the ideal experiment choose gains $0,\delta$. With corruption, shift the gains to $2v,\delta-2v$ on the copies delivered to the measurement device. Each change costs trace distance $v$. Even a joint measurement on all copies can extract no more information than their common eigenbasis labels. The extra degeneracy and the split between the two types of zeros have identical conditional laws. At $4v\ge\delta$ both ideal sources can be moved to the same midpoint. No uniform test on these corrupted copies can distinguish them at the specified risks.

Let $p,q$ be the conditional positive probabilities under these two laws and $B_{k,p}(j)$ the binomial mass. For **any** nonnegative multiplier $\lambda$, every size-$\alpha$ test using $N$ copies has power at most

$$\lambda\alpha+ E_{K\sim\mathrm{Bin}(N,r)}
\sum_{j=0}^K [ B_{K,q}(j)-\lambda B_{K,p}(j) ]_+.$$

This follows by subtracting the multiplier times null rejection probability and upper bounding each positive contribution by its full mass. If the bound is below $1-\beta$, $N$ and every smaller cap fail. The argument gives the learner all eigenlabels, including access to the whole transcript. It holds even if the rule would have stopped early.

Both sums admit short certificates. Conditional power increases with $K$ by the option to ignore another sign. The positive-part sum also increases, since it is a maximized difference of expected payoffs. For an upper cap, group adjacent counts and lower-bound each band's conditional power using a feasible randomized threshold at the **smallest** count. For a collective floor, upper-bound each band's positive-part sum at the **largest** count using the monotone likelihood crossing. The [independent verifier](../src/blackout/audit.py) recomputes the band weights, tails and any surplus from a misplaced crossing with integer enclosures. The floating search only proposes witnesses. Unproved intermediate caps remain open.

### Account for learning the rate

The paired test controls false approval without any promised disagreement rate. A direct `lab.joint` quote gives power on the specified alternatives, conditional on the ceiling in that quote. When `lab.readout` has previous measurements it reserves one quarter of the study error budget for the existing simultaneous parity bounds and subtracts that amount from the miss allowance for **both** bids. The bound on $m$, the early impossibility check and product term omissions all use that same event. This supports an adaptive choice of objective and instrument before the new test. On the good archive event a qualifying target cannot be skipped as out of reach. Conditional on that history, the selected test pays the remaining miss allowance.

For one choice this bounds the joint probability of a qualifying gain and a miss, counting the archive error unconditionally. It does not guarantee conditional power after selecting an exceptionally favorable pilot, simultaneous power for repeated purchases, or approval when no design fits the budget. The power statement concerns the assigned test. The separate consistency check still applies before deployment.

Optimality at a fixed disagreement count does not settle the **unconditional** problem. [Exact tests for matched pairs](https://pubmed.ncbi.nlm.nih.gov/12665205/) and [Lloyd's unconditional tests](https://doi.org/10.1111/j.1541-0420.2007.00936.x) are relevant alternatives. A rule could move error allowance between disagreement counts if it can bound the resulting average for every null law. This is why Blackout reports a separate collective lower witness and leaves any remaining gap open.

The test builds on [McNemar's paired comparison](https://doi.org/10.1007/BF02295996), [sample sizing for correlated proportions](https://doi.org/10.1080/03610918008812161) and [Bell-diagonal state estimation](https://arxiv.org/abs/2503.11454). The contribution here is an executable measurement choice with matching or near-matching finite bounds under declared resource and error models. We make no claim that paired signs or randomized tests are new.
