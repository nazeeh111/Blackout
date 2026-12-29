# When does a crossing earn a pair?

This note proves statements within a specified mathematical model. The proof of the switch criterion combines known facts about XOR games, signed graph Laplacians and quadratic minimization. We offer the paired intervention, constructive test and clock comparisons for scrutiny. We do not claim priority. No theorem here asserts a computational speedup.

## 1. Playable contract

Two people write separate instruction manuals before the flight. Each sees one local signal, chooses one of two burns and cannot send a message. A positive bridge asks for matching burns. A negative bridge asks for opposite burns. Removing a bridge makes that joint signal impossible.

Let $M$ be a nonzero rectangular integer matrix. Write $W=\sum_{ij}|M_{ij}|$. The referee samples $(i,j)$ with probability $|M_{ij}|/W$ independently of the players' prior resources. The two outputs are $A,B\in\{-1,+1\}$. With $\beta=\sum M_{ij}\mathbb E[AB|i,j]$ the expected win rate is $(1+\beta/W)/2$. The score is an expectation over the specified distribution. A finite replay may exceed any expectation bound by chance.

Classical strategies can share arbitrary randomness and precompute arbitrarily much. Conditional on the shared and private random tapes we have $A=a_i,B=b_j$. Averaging cannot improve on a maximum. Thus

$$ C_\beta = \max_{a_i=\pm1}\sum_j |\sum_i M_{ij}a_i|. $$

An optimum response takes the sign of each inner sum. One implementation enumerates the smaller side using a Gray code. The standalone checker uses the Cartesian product of both sides for up to $2^{20}$ joint tables and separable best responses above that. This includes asymmetric plans and shared coins, even if trained centrally. The information boundary is essential. For the opening game a single current bit from Nova allows Sol to succeed every time.

## 2. Physically realizable lower bound and dimension-independent upper bound

A fresh pair $|\Phi^+\rangle=(|00\rangle+|11\rangle)/\sqrt 2$ is distributed before the questions. Measure $Z\cos\alpha_i+X\sin\alpha_i$ on one side and the analogous observable at $\gamma_j$ on the other. Measuring in the computational basis after $R_y(-\alpha)$ implements this observable. The two marginals are uniform and the correlation is $\cos(\alpha_i-\gamma_j)$. Specifically $P(s,t|i,j)=(1+st\cos(\alpha_i-\gamma_j))/4$. Summing over either result removes all remote settings. The simulator samples this law centrally. It does not implement a local hidden-variable protocol.

For an exact certificate replace each angle with a triple $(x,y,d)$ of integers, $d>0$, $x^2+y^2=d^2$. One can prepare the corresponding observable using $\operatorname{atan2}(y,x)$. The correlation is the dot product of the rational unit vectors. All score comparisons in the verifier use exact fractions. The rotation hardware may have calibration error.

Arbitrary two-outcome measurements give contractions. After purifying the shared state, applying each observable separately gives vectors with norms at most one, whose real inner products are the required correlations. Split complex coordinates into real and imaginary parts, then pad using private orthogonal axes to make the vectors unit. Call them $u_i,v_j$. For a dual diagonal $D$, if

$$ D-\begin{bmatrix}0&M\\ M^T&0\end{bmatrix}\succeq0, $$

then $2\beta\le \operatorname{tr}D$. The symbol means every real vector has nonnegative quadratic energy. Apply that inequality to each coordinate of the list of unit vectors and add. A rational diagonal is an upper certificate for any dimension. The optimizer rounds up and pads a proposed diagonal until exact leading minors certify positivity. A loose upper bound is reported honestly.

The geometric background is [Cirel’son, 1980](https://doi.org/10.1007/BF00417500). Classical equality for XOR games has been studied by [Ramanathan et al., 2014](https://arxiv.org/abs/1406.0995) and [Escolà et al.](https://arxiv.org/abs/1908.06669). The single-negative-edge conductance criterion for signed networks is classical graph theory, including [Zelazo and Bürger, 2014](https://arxiv.org/abs/1408.2187).

### A constructive alternative to training for a yes/no answer

Choose a best classical plan $(a,b)$ and multiply each entry by $a_i b_j$, obtaining $S$. Simultaneously changing the signs of the corresponding vectors preserves the score. Now the constant plan is optimal classically. Define $L$ by

$$ t^TLt=\sum_{ij}S_{ij}(t_i-t_{n+j})^2, $$

where $n$ is the row count. The difference between the classical bias and a vector strategy's bias in this frame is half the sum of these quadratic energies across coordinates.

* If $L\succeq0$, even an unrestricted quantum strategy can only tie.
* If $t^TLt<0$, set the measurement angles to $\epsilon t$ and restore the classical signs. The leading bias improvement is $-\epsilon^2 t^TLt/2>0$. A single pair of qubits and one plane therefore suffice to **witness some improvement** whenever any quantum advantage exists for this finite correlation game. There is no claim that this plane always attains the optimum.

The solver extracts a rational negative direction by completing squares. If numerical training misses the gain, use the rational unit vector $((1-z^2)/(1+z^2),2z/(1+z^2))$ with $z=\epsilon t$ and repeatedly halve $\epsilon$. Its first nonzero improvement has the same sign. This supplies an exact witness rather than a minimum floating-point gap.

If all negative edges in a given sign frame touch one vertex, an optimum can in fact be planar. Map each vector to a point on the upper semicircle at its angle from that vertex. All incident inner products stay fixed. By the triangle inequality for angular distance, every other pairwise distance can only decrease. Their weights are nonnegative. This argument is an existence result, so the implementation still checks an upper certificate when quoting a numerical interval.

## 3. A one-bit edit with exactly unchanged classical value

Fix one crossing $(p,q)$, delete it, and maximize the remaining bias subject to $a_pb_q=+1$ and separately $a_pb_q=-1$. Call the optima $B_+,B_-$. Put back a bridge of weight $w>0$ with either sign. Its two classical biases are

$$ \max(B_++w,B_- - w),\qquad \max(B_+-w,B_-+w). $$

They agree precisely when $B_+=B_-$. For instance, when $B_+>B_-$ both terms of the second maximum are strictly below the first. The denominator and every joint input probability are identical for the two worlds.

Assume the tie. For each sign, gauge the deleted graph by a matching constrained optimum. Let $L_s$ denote that signed Laplacian. Put $e=e_p-e_{n+q}$ and define

$$ K_s=\max(0,-\inf_{e^T t=1}t^T L_s t). $$

Allow $+\infty$ if the energy is unbounded below. The new Laplacian is $L_s+w ee^T$. For nonzero endpoint difference the criterion is exactly $w\ge K_s$ by scaling. A negative direction with zero difference makes the constrained infimum unbounded below by adding multiples of that direction. Thus **the quantum gap closes precisely at and above $K_s$**, including equality. This is a whole family prediction for all weights from two analyses of the backbone. If the thresholds differ, the interval between them is a switch with one open orientation.

Ground one terminal, set the other to 1 and eliminate all remaining vertices over the rationals. A negative free pivot, or a zero pivot coupled to a remaining variable or constant, gives an unbounded minimum. A zero row can be discarded. Finite positive pivots give the Schur complement. This deals with disconnected and singular backbones.

### A family found in the search

Take $b>2a>0$ and $w>0$.

$$ M_\pm=\begin{bmatrix}\pm w&a&b\\-a&a&0\\b&0&a\end{bmatrix}. $$

After deleting the edited edge, the two three-edge paths want opposite endpoint parities and each has weakest weight $a$. Either constrained optimum loses exactly $a$. The classical success rate is $1-a/(w+4a+2b)$.

With a positive direct crossing the unsatisfied uniform arm can concentrate a negative weight on one edge. Holding both endpoints at zero, choose inner voltages $1/2,1$ toward that edge. Its energy is $-a/2$. No finite bridge repairs it. With a negative crossing the aligned arm has conductance $a/3$. The other arm has signed series weights $b,-a,b$ with strictly positive free Hessian because $b>2a$. It contributes $1/(2/b-1/a)$. Therefore

$$ K_+=\infty,\qquad K_-=\frac{ab}{b-2a}-\frac{a}{3}. $$

For the released solution $(a,b,w)=(4,14,8)$ the negative orientation is **exactly** at the boundary. Both local scores are $48/52=12/13$. The positive orientation has an achievable 94.74672008% and a certified upper score below 94.746721%. The gap is 2.439 points or about 31.7% fewer failures under ideal play. A single pair loses its edge when uniform contrast falls below about 94.55% for the released angles. This is a sensitive switch.

A separate physical move is also supported. Start with a connected positive backbone and insert one vacant negative edge of weight $w$. The constant plan remains optimal precisely for $w$ no greater than the minimum endpoint cut. Within that range a pair helps precisely when $w$ exceeds effective conductance. The classical test follows by flipping one side of a cut. The quantum test is the unit-voltage minimum above. Opposite conclusions from moving a bridge require different endpoint conductances. These claims assume a vacant edge so that input masses do not cancel.

For a literal relocation, use the positive backbone with rows $(3,0,1)$ and $(3,3,0)$. Insert a negative edge of unit weight at zero-based coordinate $(0,1)$, or move it to $(1,2)$. The two conductances are 1 and $3/5$, with cuts 3 and 1. Both local scores are $10/11$. The first has a proven tie and the second achieves over 92.38%. See the [two certificates](../results/move.json) and [reproduction](../experiments/dense.py). Moving changes the joint input distribution here, whereas the sign reversal preserves it.

### Search and tests

The CPU search uses a deliberately feasible seed family, unrelated random matrices and signed integer mutations. It rewards an achievable score increase while rejecting changes in the local optimum. The 3 by 3 search did not start from an empty hypothesis space. Only the final certificates support the reported interval.

The first holdout used 320 seeded signed matrices with dimensions 2–6 by 2–7. Of 77 neutral reversals only one switched. The second test constructed 63 weighted cases on independent paths of different lengths, with probes near the predicted boundary and five exact equalities. It produced 34 switches. The tests target implementation errors, not statistical novelty. The [random holdout](../results/heldout.json) comes from [the seeded generator](../blackout/discovery.py). The [boundary tests](../results/boundary.json) come from [a separate generator](../experiments/boundary.py). The [dense extension](all-signals.md) probes how much is missed by all smaller rectangles. Earlier theoretical results above take priority over any claim of rediscovering them.

## 4. Why adaptive time matters

Suppose there are $k$ potential local beats. A referee chooses call times $(I,J)$ independently of the agents' resources. At each call the corresponding pilot first receives a fresh fair bit and must output immediately. Conditional on the call times and all prior shared and private resources, the bits are jointly independent and uniform. Neither bit is available to a local controller before its call. A seed containing their parity would violate this assumption even if the bits looked independent when conditioning only on the times. Use the opening four-input rule with one local relabelling. Agents may know their own schedule. They cannot defer an answer or communicate. The timing choice must not encode either bit.

**Fixed-link comparison.** Permit arbitrary shared classical randomness and any finite number of independent no-signalling boxes wired to fixed pairs of beats before the episode. Each endpoint must be queried at its assigned beat, including unused endpoints with a dummy input. The resource law can depend on the shared seed. Conditional on the seed, the individual boxes are independent. The only local memory between beats is classical. Local wirings at one beat are sequential, with the setting for each call a function of that party's earlier record. A no-signalling box means the local marginal of its answer is independent of the other question. This permits hypothetical resources more powerful than quantum mechanics. It does not permit a persistent shared device with memory.

**Claim.** If $\mu$ is the probability that the call times are directly connected by at least one such box, the success probability is at most $3/4+\mu/4$.

**Proof.** Fix the seed and an uncovered pair of times. First sample the two local histories strictly before their respective calls. For any box with just one end in this prefix, sample only its marginal, which never requires a later input. For boxes wholly in the prefix use their joint law. More explicitly, to accommodate crossed orders, sample the first wing's prefix in its local order from the fresh box marginals, then the second prefix in its own order, using conditional distributions for boxes whose first answers were sampled. Since the product of the two factors for each completed box is its joint law, this constructs the prefix distribution even if the two local orders differ. Neither fresh bit has been used. Conditional on that full prefix, the unqueried partners of those boxes have local conditional laws. All other incident boxes can be sampled by their marginals. No remaining box joins the two call instants. Thus conditional on the prefix, the two answers are functions of separate bits and local randomness. The four-input classical bound 3/4 applies. Credit covered pairs with perfect success and average. Randomizing a preallocation cannot improve the largest fixed coverage.

For uniform distinct times there are $k(k-1)$ ordered possibilities. Allow unlimited same-beat resources plus $m$ off-diagonal links. Coverage is at most $m/[k(k-1)]$. One stored Bell pair measured at the calls scores $(2+\sqrt2)/4$. It strictly beats the bound when

$$ m < (\sqrt2-1) k(k-1). $$

With 16 beats a rational one-pair strategy exceeds the upper bound $273/320$ for 99 fixed cross-time links by about 0.043 percentage points. This tiny last margin is an ideal mathematical comparison. The [boundary wiring](wiring.md) attains the bound for every budget on this uniform clock. Exactly 100 fixed off-diagonal links suffice to match or exceed the stored-pair score. These particular boxes exceed the power of quantum mechanics. With independent fixed **quantum** links and classical memory between local beats, even unlimited supply cannot exceed 75.6904% on the same clock. See the [quantum memory theorem](memory.md). A box that can wait to choose both its times is already an adaptive resource.

For a storage stress test, use equatorial measurements on the Bell state with the right azimuth negated. Independent phase damping until beats $i,j$ multiplies the relevant correlations by $\exp(-(i+j)/T)$. Independent zero-mean Gaussian angular noise with standard deviation $\sigma$ contributes $\exp(-\sigma^2)$. The experiment averages across time pairs and sweeps the memory time $T$ in beats. At sufficiently short lifetimes a classical plan is better. This timing experiment does not model entanglement generation on demand.

## 5. A learned two-beat mission

A temporal graph alone gives away when to act. In this experiment both actions are mandatory and the scoring times are hidden.

Each detector coordinate is either $3x$ for first output at preview $x\in\{0,1,2\}$, or $3x+1+z$ for a later output after echo $z\in\{0,1\}$. Give each side only its preview at first. The late indicator is delivered after committing the first action. If the first output was selected, provide an independent fair dummy echo. The selector is never included in a local observation. Coordinates can be correlated with each other but are independent of the pair, training seed and actor randomness. There is no per-step outcome feedback.

An optical design supplies two-dimensional integer field quadratures at each coordinate. For phases fixed within a trial, the intensity difference between sum and difference ports is proportional to the dot product of the two fields. Reversing the sign of one field swaps the preferred port. Multiply that dot product by a nonnegative exposure indexed by the previews. Its sign gives the requested parity and its magnitude sets the sampling probability up to normalization. This is a contrast-weighted game inspired by interference. The referee supplies the hidden distribution. The light fields are not themselves the quantum resource.

A deterministic classical policy has three first actions and six second responses per side. Previous local actions are already determined by the local history and seed. The bound includes $512^2=262,144$ pairs of manuals.

Each learned preview policy can use its half immediately, echoing the measured bit or its sign reversal later, or wait, sending a predetermined first bit and measuring after the echo. In training, soften both decisions and signs. Represent an action as a triple of expected coefficients on the identity, Z and X. Correlation on a Bell pair is their dot product. If $d$ is the wait probability, $h$ the first-bit mean when waiting, $u$ the early measurement axis, $e_z$ the echo multiplier mean and $v_z$ the late axis, the two records are

$$ (dh,(1-d)u),\quad (0,(1-d)e_z u+d v_z). $$

A central learner reconstructs signed frequencies from 6,000 exploratory flights. Scored indices and the team reward are reported **only after both burns**. For this known XOR reward class one action pair and one win bit determine the desired sign. This is model-based training with structural knowledge. Adam optimizes the smooth expected reward jointly over the two actor tables, angles, stopping probabilities and decoders. Four restarts compete on the training estimate. The final controller hardens the signs and times. It is evaluated analytically on the true weighted mission. It is neither a claim of model-free learning nor an execution on a QPU.

### Stronger timing controls

A set of coordinates on one wing is compatible if its replies can share a single underlying local record. Then against **all** opposing questions the corresponding rectangle is classical. Sample the shared record from its marginal, independent of the opposite question. Given this record, sample the other party's answer for each possible local input. The first party can form all its replies by local postprocessing of the record. This proves the rectangle bound.

* When the measurement time is fixed early, the three coordinates with any given preview form such a group. They use one early record before the echo arrives. When fixed late, all first outputs are already committed and are compatible. The choice of early or late here is fixed independently of the preview.
* With both clocks fixed, choose a compatible row group and column group. Charge the optimal local loss on the row strip and on the part of the column strip outside it, or reverse their order. Maximize guaranteed losses, counting no cell twice. This allows a one-use arbitrary no-signalling box with unrestricted output size.
* When just one quantum clock is fixed, use the classical loss on its strip and a dimension-independent XOR dual on the remainder. This relaxation can give the other wing even the full coordinate. Minimize over the valid cuts.
* If both parties can access fresh independent no-signalling resources at each beat and retain only classical records, fix one preview on one side and score against first replies on the opposite side. The first-beat record at that fixed preview can be sampled before the opposite input. The conditional late local law cannot depend on the remote late choice. Thus these rectangles are classical. Sum disjoint rectangles covering the first rows and then the remaining first columns, and try the opposite order.

The deployed policy measures immediately on previews 0 and 1 and waits on preview 2 on both wings. The clocks disagree on 67.39% of flights. It scores 85.27284% versus 75.40923% local, at most 84.03216% with fixed times even under the stronger resource, and at most 83.99091% with fresh same-beat resources. The best bound with one side fixed to one quantum measurement time is below 80.914%. These are upper bounds for the listed controls, not values for arbitrary memories. Losses and controls use every trial in the contract.

A pilot design failed to beat the strongest controls. The physical search mutated the amplitudes and exposures using a four-setting probe. The probe knows a useful grouping of the previews. Its score is a search heuristic, not evidence. New training runs and independent certificates support the final case. In the deployed run the formerly hidden timing is strongly cued by the fields. Transfer tests change the numerical fields without changing signal identities. The frozen table beat the exact local limit on 24/24 small, 24/24 medium and 1/24 large perturbations. These stress tests are not evidence of universal adaptation. The preview alone predicts both scoring times on 98.80% of these flights. A hand strategy of Z and X on the left with the two bisectors on the right, echoing the early result unchanged and using a fixed positive first bit if waiting, scores 85.3015%. This exceeds the designated learned policy by 0.029 points and matches all three transfer counts. Its early previews use settings 0 and 1. Preview 2 waits and uses the echo as the setting. The comparison gives evidence for adaptive timing, not a need for learning. [The last pair](forecast.md) reverses this cue and tests 32 relabelled settings. The long-horizon learning problem remains open.

## 6. Checks and limits

Run `python3 -B verify_lab.py` and inspect `verify.py`. Each can be read without the optimizer. The checks include physical unit vectors, matching certificates, replay tables, disjoint charging and the clock counts. The structural equations and timing assumptions still require human scrutiny. See [the research map](research.md) and [routing model](routing.md) for prior work and limitations.
