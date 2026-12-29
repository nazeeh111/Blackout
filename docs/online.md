# Learning from old messages

**The history contract is a design variable.** The [snapshot benchmark](routing.md) gave the two dispatchers their own current class, a private previous-busy bit and the most recently delivered frame announcement. At 100 ms per frame and 230 ms one-way delay, this is the pair of classes three frames ago, including nulls. Keeping more already settled messages can buy much more than upgrading the hardware.

These experiments use the same real arrivals, modeled lanes, 4 ms launch deadline, 500 µs base launch and ten available wiring choices. The default online and history runs leave one whole block unused at each fit boundary. On the fourteen-block traces, fit on indices 0–5, validate on 7–8 and score on 10–13. Delayed announcements from the gaps may change the current public state. The inference trace still uses the original seven-block prefix for its class thresholds. The traces have been explored during development. This is a retrospective replay on chronological splits, not a prospective benchmark on unexamined data.

## Which comparison is appropriate?

| Test period | Functions, original | Functions, swap | Inference, original | Inference, swap |
|---|---:|---:|---:|---:|
| Frozen snapshot with settlement gaps | 845 | 100 | 60 | 24 |
| Same frozen table plus online learner | 422.59 | 101.72 | 62.93 | 25.83 |
| Protect the previous pair of classes | 382 | 147 | 59 | 41 |
| Validation-selected recent-class policy | 827 | 100 | 66 | 24 |
| Selected recent-class hybrid with fees | 827 | 100 | 66 | 24 |
| Recent-class classical hindsight | 285 | 94 | 22 | 15 |
| Recent-class ideal quantum floor | 282.1574 | 93.6527 | 18.7856 | 12.6095 |
| Recent-class noisy single-pair floor | 285 | 94 | 21.3722 | 15 |

All numbers are modeled late batch descriptors. The last two rows round down to four decimals. The selected swap is row 2, column 3 throughout. Each column fixes the topology. The last three rows optimize with knowledge of test frequencies. They assume the current remote type remains hidden. Hindsight never selects a deployed policy.

**The online learner uses a broader observation model.** There is no universal order between adaptive behavior and hindsight over a smaller set of permitted histories. The 422.59 expected misses on Functions are below even the original snapshot's ideal quantum floor of 664.85. This does not contradict the snapshot proof. The online learner can condition on a longer history and on time itself. The hand rule's 382 is an even stronger counterexample on that one topology, though it was not selected on validation. Giving the last settled pair of simultaneous classes to both the quantum and the ordinary teams reduces the corresponding hindsight limits to 282.1574 and 285.

The chosen switch still gives the larger improvement in this modeled fabric. These figures neither estimate actual Azure outages nor rule out a better general classical or quantum controller. In particular, they do not charge for physically changing the fabric. If a repair on the Functions trace cost more than its saved launches, its apparent benefit would disappear.

## 1. Use both dispatchers' old messages

Each station announces its class or absence at the launch boundary. Once both announcements have arrived for a frame they provide common knowledge of whether both stations requested service and which classes they used. Previous busy bits can be reconstructed from the preceding announcements. The two controllers assume synchronous launch clocks, a reliable known delay, precommitted rules and no remote input until delivery. They do not see the other station's current class or previous-busy bit.

**A hand rule.** Let $(u,v)$ be the classes in the most recent simultaneous frame already settled. Let $M$ be the three-by-three sign pattern of the fabric. On receiving classes $i$ and $j$ the two stations respectively emit

$$ A_i=M_{iv},\qquad B_j=M_{uj}M_{uv}. $$

Their product equals the required $M_{ij}$ whenever $i=u$ or $j=v$. If both change, it succeeds exactly when the four signs in the corresponding rectangle have positive product. The rule uses two small tables, needs no fitted probability model and keeps just one shared class pair. Before the first such event it uses the trained class-only plan. The recent-class experiment tests this rule alongside the four original controller families, now indexed by this new public observation.

**An adaptive alternative.** The [online controller](../blackout/online.py) starts the test period with one half of its probability on the settled snapshot plan selected on validation. The remaining half is divided equally among six families.

| Family | Mapping before a request |
|---|---|
| Class | One three-entry table per side |
| Private | One six-entry table per side, including its last busy bit |
| Delayed | Six entries per side for each of the 16 lagged class codes |
| Last pair | Six entries per side for each most recent settled simultaneous class pair, plus a start state |
| Subsecond phase | Six entries per side for each 100 ms band within a second |
| Hour | Six entries per side for each trace-relative hour |

The clock buckets use the index of the accumulation frame, starting at zero. The adaptive last-pair arm starts empty at the test cut and learns from settled test labels. The separate recent-class benchmark carries all older settled classes forward. The two rules intentionally have different initial conditions.

Within each family set an independent uniform prior over table pairs at every context. One global sign can be fixed without changing the product, leaving $2^{2k-1}$ tables per context for $k$ private inputs on a side. At each launch, draw a family and a joint table using pre-shared independent uniforms. The stations can reproduce the same choice from their synchronized public states. They need only execute the selected private lookup. No table has access to the other side's current observation.

When a label arrives, update the weight of every counterfactual policy by $\exp(-\eta\ell)$, where $\eta=1/2$ and the loss $\ell$ is 0 or 1. The label is the historical pair of types, sufficient to score every policy even when the actual deployment would have used a different table. This is full information with delay. Actions do not alter arrivals. Conditional on a left table, the right columns have independent binary posteriors. At most 32 left tables and six right tallies per context suffice.

A trace replay omits unpaired and idle launches only from this controller's update loop. They have zero loss for all policies, so the posterior is unchanged. In deployment, consume a fresh shared random tape indexed by **every public frame**, including empty ones. Never use a pair-only row number as a public clock. The [test suite](../tests/test_online.py) perturbs current private arrivals, checks the delay, exhausts small posteriors and tests the immutable instructions. This is a model-level contract. It does not secure a host against covert channels or a controller using other side information.

### A bound for delayed learning

Fix the exogenous sequence. Let $N$ count simultaneous launch events, $L$ be the loss of a fixed comparator in the same family, and $K$ the negative log prior probability of its choices at all visited contexts. Unvisited choices integrate to probability one. For the frozen comparator $K=\log2$. For an adaptive family's fixed assignment, $K=\log12+\sum(2k-1)\log2$. Let $D$ sum the numbers of earlier simultaneous labels still unavailable at each prediction. Then the cumulative expected misses of the mathematical mixture are at most

$$ \min\left(N,\min\left(L+K/\eta+\eta N/8,\frac{\eta L+K}{1-e^{-\eta}}\right)+\eta D/4\right). $$

For the instantaneous-update distribution, let $p$ be the conditional probability mass on losing tables for the next outcome. The normalizer multiplies by $1-p(1-e^{-\eta})$. Its logarithm is at most $-p(1-e^{-\eta})$, and also at most $-\eta p+\eta^2/8$ by the bounded-variable moment inequality. The final normalizer includes the comparator contribution $e^{-K-\eta L}$. Telescoping gives the two terms. In this comparison every forecaster uses the same recorded context computed from legally delayed information.

Inserting one missing update shifts the expectation of any loss in $[0,1]$ by at most $\eta/4$. Differentiate the expectation along the exponential tilt from 0 to $\eta$. Its derivative is a covariance, bounded in magnitude by $1/4$ by Cauchy–Schwarz and the range restriction. Insert the missing labels one at a time and sum over predictions. No independent-arrival hypothesis is required. This bound applies to the ideal probabilities. Implementations use double precision, with negligible sigmoid tails clipped at 40 log units. [The independent replay](../verify_online.py) evaluates the normalizers using hyperbolic cosines instead and checks the data, selections and totals. See [online learning under delayed feedback](https://sites.ualberta.ca/~szepesva/papers/DelayedOnlineLearning.pdf) and [adaptive hedging](https://arxiv.org/abs/1902.10433) for background.

## 2. Compare both resources with the same information

The [recent-class experiment](../blackout/recency.py) keeps only the most recent settled simultaneous class pair and the two private inputs used in the snapshot. The message used can be very old. The logical effect of a past simultaneous frame at time $s$ begins at $s+\lceil\text{delay}/\text{frame}\rceil$. Until the next such update, **every frame** belongs to the same state, including unpaired launches and idle time. A sparse interval sweep reconstructs exact exposure from the chronological list.

The chosen topology and base plan minimize validation losses among the five rules. A second candidate uses a reserved pair on public states in which training beats the best local table after use costs. It switches on this subscription only if validation improves net of both use and offer charges. The local and hybrid contenders share the base topology. A public reservation precedes either private request and is independent of it. One pair is charged on an active gate even if a wing ultimately answers with an ordinary constant. Either wing may independently ignore its qubit depending on its private type.

The published experiment and the history command default to two offers per second, base visibility 97%, bit error 1% on each measured response, a 10 µs hold against 1,000 µs coherence and 40 µs measurement overhead. Both use and offer prices are 0.0002 missed descriptors. The general Python Device constructor has zero fees by default. Pass Device(price=0.0002, offer_price=0.0002) to reproduce the priced study. Effective contrast is about 92.23185%. Train with contrast rounded down to billionths. For the hindsight lower bound on misses use an outward rounded upper contrast. Re-evaluate the chosen axes at the lower contrast to bound attainable performance. If only the optimistic endpoint suggests a gain, report unresolved. The [selective measurement proof](noise.md) covers all binary operations on one depolarized Bell pair, including constant outputs. It gives a stronger hardware test than scaling the one fitted strategy by visibility.

For a state with $n$ public frames and $w$ paired arrivals, let $C$ be the exact local success fraction on that conditional empirical law and $U$ the certified noisy upper bound. While subscribed, even a hindsight gate can save at most $\max(0,w(U-C)-n\times\text{use price})$ before offer charges at full supply. Add positive contributions, subtract the full-stream offer fee, floor at zero for abstention, then multiply by the availability probability. On both traces, on the original mesh and the selected swap, **that upper bound is zero**. This does not cover selective subscriptions sold only when demanded, non-isotropic noise, extra history or a different topology. See the [saved certificates](../results/recency.json).

## 3. Your trace

The two interfaces accept the [same CSV contract](routing.md#your-traffic). Prepared chronological data has a separate pair ledger. See the [input notes](../data/README.md). These commands need only the CPU.

~~~sh
python3 -m blackout online data/example.csv
python3 -m blackout online data/azure-windows.json --pairs data/azure-pairs.json --fixed
python3 -m blackout history data/llm-windows.json --pairs data/llm-pairs.json --proofs --price 0.0002 --offer-price 0.0002
python3 -B verify_online.py
python3 -B verify_noise.py
~~~

Use **Dispatch → Compare the learner** in the app for a local CSV. The downloadable summary excludes the raw input. Bundled summaries are precomputed, and the test suite independently replays both chronological streams in JavaScript. The extra history comparison shown for the bundled studies fixes its own fees, timings and scope. Use the Python command to vary those. A current message that fits before launch gives a direct perfect solution. If another historical message arrives after the snapshot but before the deadline, the tools flag that a stronger comparator is possible. No operational deployment claim follows from any of these results.
