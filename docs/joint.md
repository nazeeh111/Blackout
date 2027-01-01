# What is one entangling readout worth?

Consider replacing two local Z detectors by two X detectors. Score the parity of their answers. The gain, in units of the probability of even parity, is

$$D=(X_0X_1-Z_0Z_1)/2.$$

The two parity operators commute. Their single-wire factors do not. Measuring them on separate copies can destroy the very information a learner needs. Two individually noisy answers might **agree on 99% of the same copies**. The sign of the difference on the other 1% determines which detector to ship.

For a fixed submission that allows **both** kinds of disagreement, see [the matched readout](matched.md). It prices shots with a verified power calculation and can use a pilot to choose between detectors.

For a working simulation run `python examples/joint_update.py --out pair-lab` from a checkout. The example checks the narrow hypothesis below and **executes a different, rate-adaptive test**. If the disagreement rate is uncertain, read [adaptive stopping and expected cost](scheduling.md) before choosing a design.

## Try the decision

~~~python
from blackout import Lab

lab = Lab.empty(2, source="sensor", budget=200000, batch=200000,
                provenance="simulation", anytime=True)
question = lab.compare({"X0 X1": .5, "Z0 Z1": -.5})
quote = lab.joint(question, gain=.01, disagreement=.01)
print(lab.verify(quote))
quote.save("joint-price.json")
~~~

In this example, control the chance of approving a nonimprovement at 1.25%. Require at least 90% power for a gain of 0.01 or more **when disagreement is at most 0.01**. At that boundary every disagreement favors the update. The null includes *all* states of nonpositive gain. The two minimum hard caps from a fresh start are **124,109 local copies** and **763 joint copies**. These are finite statistical limits under the stated model. There is no hardware timing measurement here. Neither cap concerns arbitrary training problems.

~~~python
ticket = lab.start(quote, seed=31)       # chosen seeds only in simulation
lab.save("pending.json")
print(ticket.qasm())                    # append to the source preparation
# Illustrative full return in highest-bit-first histogram order.
answer = lab.resume(ticket.reply({"00": 375, "11": 375, "10": 13}, job="cpu-1"))
print(lab.verify(quote), lab.verify(answer))
print(lab.compare({"Y0 Y1": 1}))        # all three parities remain usable
~~~

Supply the **actual** return in a real study. Use `lab.start(quote)` and save before measuring. The test can draw a private tie-breaking coin. That randomness must be independent of the source, job outcomes and any decision to retain the result. Never redraw. The risks average over independent tie randomization. A fixed seed illustrates repeatable simulation only. The checker cannot certify how randomness was obtained. On restart use `Lab.load("pending.json", log, expected=quote).pending` with the original log. Run the returned `circuit()` or `qasm()` including entangling gates. A product basis cannot represent it. A device must support the declared layout. A restricted product menu blocks the request. The test result is a one-sided bound. Export an update only after checking its **full** comparison. A nonapproval alone says nothing about the opposite sign.

- Use `lab.joint(question, gain=...)` without an assumption to price the measured upper limit on disagreement from the product sign, or use 1 if it was never observed. `condition` reports `measured`, `unrestricted` or `assumed`. The measured option is conditional on the simultaneous archive bounds. Changing an assumed disagreement affects power. It cannot invalidate the bound on false approvals.
- Set `pairs=[(i,j), ...]` to use a particular directed matching of the conflicting sites. Each CNOT must actually be implementable. Transpilation can add cost.
- Ask for `sequential=True` to inspect prefixes with `ticket.collect(acquire, chunk=64, directory="jobs")`. The default also considers a fixed count test near the one-sided boundary. A prefix of that count test has no power guarantee. It cannot approve early.
- Use `adaptive=True` for a two-sided test across disagreement rates. It runs multiple stakes on one set of counts, can stop for lack of a practically useful gain, and has a larger cap. [Price its expected cost](scheduling.md) before committing.
- `None` means the method cannot supply a quote, for example when terms do not commute, their absolute weights differ, the margin is off center, the model cannot support the specified alternative or noise overwhelms the target. For other questions try [ordinary power](power.md) or [stratified blocks](strata.md).

For a complete command-line handoff of a full batch, use an original source archive and a new directory.

~~~sh
blackout price original.npz --joint --gain '{"X0 X1":0.5,"Z0 Z1":-0.5}' \
    --detect .01 --disagreement .01 --budget 2000 --batch 2000 --reserve --out quote
blackout resume original.npz quote counts.json --out returned
blackout verify --log original.npz --from-study returned quote/price.json returned/comparison.json
~~~

Only an affordable quote produces `request.json` and `measure.qasm`. The count file must include the token, source, unique job ID as `job`, histogram as `counts`, loss count as `lost` and `qasm_sha256` of the verified measurement file. Keep `assignment.json` and the study private. Run the same source preparation as in the archive. Use the Python API for interruptible collection. All commands run locally.

## Scope and notation

Let $P,Q$ be signed Pauli strings that commute and have at least two sites with distinct nonidentity local axes. Any two equal-magnitude terms can be written as $hD$ with $h>0$ and $D=(P-Q)/2$ by incorporating signs into $P,Q$. The constant offset must equal the comparison margin. Write $d=E[D]$ and

$$m=E[D^2]=\Pr(P\ne Q)=(1-E[PQ])/2.$$

The joint outcome $Y$ is $+1,-1,0$ with respective probabilities $(m+d)/2,(m-d)/2,1-m$. Let $\delta$ be the requested gain divided by $h$, $r$ the disagreement ceiling, $\alpha$ the current score payment and $\beta$ the allowed miss probability. Assume $0<\delta\le r\le1$. The **nominal fresh problem** has no other information, perfect measurements on fresh independent copies, and an exact objective. Its hypotheses are

$$H_0:d\le0,\qquad H_1:d\ge\delta,\ m\le r.$$

The checker labels the local and collective minima for this problem separately. They are not lower bounds after using a more informative archive. An upper guarantee for the actual test includes the declared errors. Let $e$ be the comparison's absolute approximation allowance divided by $h$. Let $v$ bound conditional total variation from the ideal distribution for this entire measurement, including entanglers. Then under the actual null $d\le e$ and on the targeted alternatives $d\ge\delta-e$. The conditional observed mean differs by at most $2v$. An erasure counts against approval. The power statements require complete outcomes. Keep the entire study, including unhelpful measurements. The [evidence contract](lab.md#scope-and-data-contract) and the usual archive failure payments still apply.

## The local minimum

The local class can adapt the measurement on a new copy to all previous classical information. It cannot preserve quantum information between copies. On each copy allow a general measurement whose positive effects are sums of **positive product effects** $E=\sum_\ell A_\ell\otimes B_\ell$, with $A_\ell,B_\ell\succeq0$ on the two sides of a cut containing an odd number of conflicting sites per side. Each product can even use a different such cut. This includes fully separable measurements, local operations with classical communication and any one-copy circuit leaving a conflicting site untouched by entangling gates, with ordinary final single-wire detectors and no pre-shared entanglement.

Use the physical states on $w$ wires

$$\rho_{d,r}=2^{-w}\left[I+d(P-Q)+(1-2r)PQ\right],\qquad 0\le d\le r.$$

The four sign pairs have equal degeneracy. Each equal pair has probability $(1-r)/2$, and the unequal pairs have probabilities $(r\pm d)/2$. Thus these states are positive and normalized. Compare $d=0$ to $d=\delta$ at the same $r$.

For a nonzero positive effect $E$ let $(a,b,c)$ be the three expectations of $P,Q,PQ$ in the trace-normalized effect. Then $|a|+|b|+|c|\le1$ for the local class above. Indeed on each side of the indicated cut the restrictions of $P,Q$ anticommute. Together with their product times $i$ they form a triple with a Euclidean unit ball of expectations, by squaring any real linear combination. On a product apply Cauchy-Schwarz to the two triples. Use convexity for mixtures. Consequently the probabilities

$$K(E\mid s)=2^{-w}\operatorname{tr}(E)\,[1+c(1-2r)+s(a-b)]$$

are nonnegative and sum to one over the measurement outcomes for each $s=\pm1$. A single sign of mean $d$ passed through this channel gives the exact measurement distribution. Simulate each adaptive measurement this way, conditioning on its history. A hard cap of $n$ local copies can reveal no more than $n$ such independent signs, even if it sometimes stops early.

Conversely, choose fairly between measuring $P$ and measuring $-Q$ on each copy. This produces a sign of mean $d$ for **every** source. A monotone randomized threshold on its positive count attains the required risks throughout both hypotheses if it does so at $0$ and $\delta$. The checker applies the [binomial dual](power.md) to exclude one fewer trial. The reported fresh local minimum requires both witnesses. A missing minimum means the bounded search returned no certificate.

## The joint minimum near a one-sided alternative

For each pair of conflicting sites rotate the two axes into X and Z, apply one CNOT and a Hadamard on its control, and measure Z. Two parity bits decode the local XX and ZZ. Compatible sites require only one rotation. The number of conflicting sites $k$ is even. This uses $k/2$ CNOTs in a single parallel layer without ancillas. With free local gates and pairwise entanglers, fewer gates leave at least one conflicting site untouched. The local lower example therefore applies to every protocol below this per-copy gate count. The checker conjugates the declared output parities through the serialized gates independently.

For a fixed cap $n$, approve only when there are **no negative outcomes** and the number of positives exceeds $j$, using a coin with probability $t$ at equality. For an ideal null with $d=0$ and unknown disagreement $z$ the size is

$$R(z)=\sum_{i=0}^n B_{n,i}(z) a_i,\qquad B_{n,i}(z)=\binom ni z^i(1-z)^{n-i},$$

where $a_i=0$ below $j$, $a_j=t2^{-j}$ and $a_i=2^{-i}$ above $j$. The forward differences have one sign change, from positive to negative, ignoring zeros. Since $R'=n\sum_i B_{n-1,i}(a_{i+1}-a_i)$, division by $(1-z)^{n-1}$ and the substitution $z/(1-z)$ give a single interior maximum by Descartes' rule. The checker brackets it with exact integer arithmetic. Coupling the $n$ disagreement coins bounds the variation of $R$ over the bracket by $n$ times its length.

A reported positive floor $f>e$ must satisfy

$$(1+f+2v)^n\sup_z R(z)\le\alpha.$$

To see why, take any $d\le f$ with fixed ideal disagreement $m$. The conditional probabilities of a plus and of a nonnegative result are bounded above by the corresponding sums of the two nonnegative weights $((m+f+2v)/2,1-m)$. Replacing the two branches by these weights can only increase the probability of approval, because a plus is always at least as good as a zero and a minus ends the test. Apply this argument recursively at every history. Substituting $z=(m+f+2v)/(1+f+2v)$ yields the bound. This handles bounded history-dependent detector errors. An incomplete return cannot pass.

For power, the observed plus probability is at least $\delta-e-v$ and the minus probability at most $(r-\delta+e)/2+v$. The test is increasing in the ordered outcomes. Use these two adverse values and the remaining probability for zero. The checker rounds outwards and sums the resulting tail exactly. When $r=\delta$ and $e=v=0$, the alternative count is exactly binomial with no negatives.

**Excluding every cheaper collective measurement.** For a proposed smaller cap $N=n-1$ choose the null $\rho_{0,z}$ and the alternative $\rho_{\delta,\delta}$. The null disagreement $z$ may differ from the alternative's. Both states commute. Even a joint measurement on all $N$ copies reduces to classical processing of their common eigenbasis labels. The conditional degeneracies carry no information. A negative sign has zero alternative likelihood. On the other strings likelihood is increasing in the positive count whenever $z\le2\delta/(1+\delta)$. Write $T_0,T_1$ for the two probabilities of no negatives and more than $j$ positives, $A_0,A_1$ for the analogous probabilities at equality. The likelihood-ratio dual gives

$$\mathrm{power}\le T_1+(\alpha-T_0) A_1/A_0.$$

If this rational quantity is below $1-\beta$, $N$ cannot suffice. Any cheaper rule can ignore the extra copies, so the exclusion covers all smaller caps too. The numerical search need only exhibit a valid threshold, peak bracket and lower witness. The standalone checker recomputes both sides. A successful upper bound without a predecessor witness is reported only as sufficient.

## More general alternatives and early stopping

With positive stake $0<\lambda<1$ multiply $1+\lambda Y$ on each shot, replacing losses by $Y=-1$. Divide each factor by $1+\lambda(d+2v)$. The resulting nonnegative supermartingale gives an anytime lower bound on $d$ by inversion at wealth $1/\alpha$. This bound requires no disagreement assumption. A bad forecast can make it slow.

For power put $a=e+2v$, $b=\delta-e-2v$, $c=\min(1,r+v)$, rounding the error outwards. For $s>0$, the worst conditional inverse moment of $F=(1+\lambda Y)/(1+\lambda a)$ is bounded by

$$L=\tfrac{c+b}{2}F(1)^{-s}+\tfrac{c-b}{2}F(-1)^{-s}+(1-c)F(0)^{-s}.$$

The bound increases with disagreement by convexity and decreases with the mean. The planner searches for $\lambda,s$ satisfying $L^n(e^{10^{-6}}/\alpha)^s\le\beta$. Multiplication over the history and Markov's inequality give the terminal power guarantee for this test. The small log buffer accommodates the conservative numerical cutoff. It is a test guarantee. The later feasibility check and any extra deployment rules can still withhold approval.

## Expected cost and mixed instruments

A hard maximum differs from an average. For the hard pair with common disagreement $r$, a local copy carries at most $I_L=I(1)$ nats of expected log likelihood, and a full joint readout carries $I_J=I(r)$, where

$$I(z)=\tfrac12[(z+\delta)\log(1+\delta/z)+(z-\delta)\log(1-\delta/z)].$$

Use $0\log0=0$. The local bound follows from the one-sign simulation. The joint bound follows from the complete eigenbasis labels. For independent copies with a choice of instrument made using past classical results, the chain rule through a stopping time and data processing at the final binary decision require

$$I_L E_1[N_L]+I_J E_1[N_J]\ge \mathrm{kl}(1-\beta,\alpha).$$

Here the expectations are at the hard alternative, and $\mathrm{kl}$ is binary relative entropy. For an unbounded stopping rule use the chain rule on truncated transcripts and take the limit, assuming termination under both sources. The returned information ratio is an ideal break-even guide for cost per copy **at that alternative**. It is not a measured speedup, a complete cost model or an upper bound on the cost of an arbitrary implementation. At $r=\delta$ the ratio grows as $2\log(2)/\delta$ for small gains. At $r=1$ the information ratio is one. Count compilation overhead, the actual measurement error and calibration before choosing the circuit.

The two-wire specialization is closely related to [Bell-diagonal estimation](https://arxiv.org/abs/2503.11454). Entangling measurements and simultaneous Pauli measurements are established techniques. The result here concerns the risk pair, gate restriction and signed update above. It makes no claim of priority or of a quantum speedup for unrestricted learning.
