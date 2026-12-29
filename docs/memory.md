# How much is it worth to keep a qubit?

**A testable claim.** Nova must answer once now. Sol might be asked at any of 15 equally likely later instants. Give Nova every possible quantum resource in advance. Give Sol fresh, independently supplied quantum systems at every instant, in unlimited finite dimension, with a classical notebook for keeping earlier results. The best joint score in the game below is **75.6904%**, rounded. Give them one Bell pair instead, with Sol able to hold his half until the call, and ideal performance becomes **85.3553%**. That gap survives appreciable noise.

The clock is part of the resource. Buying more fresh independent pairs cannot realize this ideal stored-pair policy under the stated rules. This is a mathematical result of the project, offered for replication. We have no new hardware run or claim of priority. In particular the comparison requires a source assumption.

## 1. Contract

The referee independently of the initial systems and all seeds chooses call times $(I,J)$ from a known discrete law. Nova and Sol can each know their own time in advance. Neither gets the other's time beyond what that law implies. At their respective calls they first receive uniformly random bits $x,y$ and return signs $a,b$ before anything further happens locally. Conditional on times and all prior resources the bits are jointly independent and fair. They win if $ab=(-1)^{xy}$. Interchanging Nova's bit labels gives the identical game saved in the [clock witness](../results/clock.witness.json). Neither bit, action nor measurement result can be communicated. The referee can score later.

With $E_{xy}=\mathbb E[ab\mid x,y]$, define $S=E_{00}+E_{01}+E_{10}-E_{11}$. This is the usual CHSH expression. Its success probability is $1/2+S/8$. An ordinary table wins at most three of four equally likely cases. A stored pair measured along $Z,X$ on the left and $(Z+X)/\sqrt 2,(Z-X)/\sqrt 2$ on the right reaches $(2+\sqrt 2)/4$. The observations are random, even when the scores improve.

**Sol's fixed supply.** Conditional on any shared classical seed, there is a tensor product of bipartite states $\bigotimes_j\rho_{A_j B_j}$ independent of $(I,J)$. Sol obtains block $B_j$ only at instant $j$. Anything carried by Sol from earlier blocks to that instant is classical. He may adapt his measurements to all those records. A block may contain any finite number of systems. Nova can process all $A_j$ jointly at her call, even if their partners will be delivered later. Local ancillary systems and arbitrary pre-agreed classical randomization are free. The effective Nova measurement can depend on $I,x$ but must be the same across the possible values of $J$ conditional on $I$.

This includes independent entangled links assigned to fixed pairs of beats, even with classical adaptation and arbitrary within-beat quantum processing. It excludes entangling different arrival blocks on the way to Sol, quantum storage on Sol's side, a provider who routes a partner to the actual call, and shared information about the call time beyond the declared observations. If the blocks come from one device, their conditional independence requires justification. A violation could identify a bad source assumption.

## 2. Result

Let $d=(\sqrt2-1)/4$, the excess of ideal CHSH play over the classical score. Under Sol's fixed supply,

$$
 P(\mathrm{win})\ \le\ \tfrac34 + d\sum_i\max_j P(I=i,J=j).
 \tag{1}
$$

The multiplier of $d$ is the best probability of guessing Sol's deadline from Nova's. If both sides receive only fixed independent pairwise links with classical memory across beats, the swapped inequality also applies. Use the smaller of the two multipliers. With $k$ uniformly chosen distinct beats the multiplier is $1/(k-1)$. This two-sided upper bound is not claimed achievable in general.

**Sharp case.** Fix Nova's call. Pick Sol's uniformly from $m$ later slots. Sol receives half of one Bell pair at the earliest slot. If called then he uses the optimal axes. Otherwise he measures $Z$ immediately and saves that classical result for his eventual response, ignoring $y$. Nova uses $Z,X$ either way. The later score is $3/4$ because the $Z$ answers agree and the two terms involving $X$ cancel. This attains $3/4+d/m$ exactly. The same argument works for any law with a single Nova call whose most probable occupied slot is Sol's earliest. Sol need not be told his time in advance to implement the policy.

## 3. A variance inequality

Here is the quantitative step needed for the proof. Let $T_0,T_1$ be Hermitian contractions for Nova, acting on her part of any finite-dimensional bipartite state. Sol has arbitrary two-outcome measurements. In the reduced state of Nova define
$\operatorname{Var}(T)=\langle T^2\rangle-\langle T\rangle^2$.
The square is taken **after** forming the effective operator. The variance of the final recorded sign would not give the desired inequality.

$$
 S/2-1 \ \le\ (\sqrt2-1)\,
 \frac{\operatorname{Var}(T_0)+\operatorname{Var}(T_1)}2 .
 \tag{2}
$$

The constant is attained by a Bell pair. We give the details because using the usual maximum of $S$ on each slot separately loses all dependence on the deadline distribution.

### Reduction to qubits

A Hermitian contraction is a mixture of reflections by applying a common random threshold to its eigenvalues. Use this only on Sol's two operators, whose contributions to $S$ are linear. For two reflections, the product is unitary and either reflection exchanges its conjugate eigenvalues. Pair an orthonormal basis in each nonreal eigenspace with its images under the first reflection. Within the real eigenspaces the reflections commute. This splits Sol's space into common invariant blocks of dimension at most two.

Resolve the blocks and any mixed states into an ensemble of pure states. The average of the component variances is at most the original variance, by concavity. In a pure component compress Nova's operators to her Schmidt support. Their expectations and correlations are unchanged and their second moments can only decrease. It suffices to treat a pure two-qubit state. A one-dimensional block or product state obeys $S\le2$.

A two-dimensional contraction is a mixture of a traceless reflection $P_x=\mathbf n_x\cdot\boldsymbol\sigma$ with weight $\lambda_x$ and scalar constants $+1,-1$ with total weight $1-\lambda_x$. Indeed $T_x=s_x I+\lambda_x P_x$ with $|s_x|+\lambda_x\le1$. Couple these mixtures independently for the two settings. Whenever one setting is constant, Nova's two observables are compatible and $S\le2$. Also $\operatorname{Var}(T_x)=\lambda_x^2\operatorname{Var}(P_x)$. Consequently it is enough to bound the excess for the two traceless reflections by
$(\sqrt2-1)\sqrt{\operatorname{Var}(P_0)\operatorname{Var}(P_1)}$.
Multiplying by $\lambda_0\lambda_1$ and applying the arithmetic–geometric mean inequality then proves (2).

### Two reflections

In Schmidt form $\sqrt p|00\rangle+\sqrt{1-p}|11\rangle$ put $t=4p(1-p)$. The correlation matrix is $D=\operatorname{diag}(\sqrt t,-\sqrt t,1)$. Put $b_x=1-n_{xz}^2$, the squared transverse component of each unit direction. Direct evaluation gives

$$V_x=\operatorname{Var}(P_x)=t+(1-t)b_x.$$

A scalar Sol measurement cannot violate CHSH. Otherwise optimizing his two axes independently bounds $S/2$ by
$(\|D(\mathbf n_0+\mathbf n_1)\|+\|D(\mathbf n_0-\mathbf n_1)\|)/2$.
The normalized sum and difference are orthogonal. Cauchy–Schwarz bounds this by $\sqrt{1+t}$ using the largest two squared singular values. Parallel and antiparallel directions follow by continuity.

**Case A.** If $b_0+b_1\ge t/2$, then
$\sqrt{V_0 V_1}\ge t\sqrt{(3-t)/2}$.
For $0\le t\le1$,
$(1+\sqrt{1+t})\sqrt{(3-t)/2}\ge1+\sqrt2$.
Indeed this product is concave, since the two positive concave factors have opposite derivative signs. Its endpoint values are $\sqrt6$ and $1+\sqrt2$. Thus the excess is at most $t/(1+\sqrt{1+t})\le(\sqrt2-1)\sqrt{V_0V_1}$.

**Case B.** Otherwise flip directions individually to make both $z$ components nonnegative. This preserves the optimized bound by exchanging sums and differences. Let $\theta$ be their mutual angle and $w=\sin^2(\theta/2)$. Their polar angles $\alpha,\beta$ obey $\alpha+\beta<\pi/2$ since $b_0+b_1<1$. Then

$$2w\le 1-\cos(\alpha+\beta)\le1-\cos(\alpha+\beta)\cos(\alpha-\beta)=b_0+b_1,$$

so $w<t/4$. If $z$ is the squared axial component of the normalized sum direction, the difference direction has squared axial component at most $1-z$. The bound on $S/2$ is at most

$$ \sqrt{(1-w)(t+(1-t)z)}+\sqrt{w(1-(1-t)z)} . $$

Its maximum for $0\le z\le1$ occurs at $z=1$ since $w\le t/(1+t)$, as seen by differentiation. Subtracting one gives at most $-w/2+\sqrt{wt}\le3t/8$. This is at most $(\sqrt2-1)\sqrt{V_0V_1}$. This completes (2).

## 4. Spending that variance only once

Fix Nova's time and the classical seed. Purify every independent block, giving the purification to Nova. Write $|\psi\rangle=\bigotimes_j|\psi_j\rangle$ and let $A_x$ be her contraction for setting $x$. Local ancillas may be absorbed into her measurement. Define mutually orthogonal projections on the joint block space

$$
 D_j=I_{<j}\otimes (I-|\psi_j\rangle\langle\psi_j|)\otimes
 \bigotimes_{\ell>j}|\psi_\ell\rangle\langle\psi_\ell|.
$$

$D_j$ selects the part whose **last** departure from the initial product vector is at slot $j$. Hence $\sum_j\|D_j A_x\psi\|^2\le1$ for each $x$. The operators include identities on other systems throughout.

At a possible call $j$, all of Sol's prior classical records together are described by one measurement with positive effects $E_{jh}$ summing to identity on his earlier blocks. The measurement may depend on $j$ but cannot depend on $y$. Its outcome $h$ has probability $p_h$ independent of $x,y$. Discard zero-probability branches. For computing subsequent correlations it suffices to use the pure prefix
$|P_h\rangle=E_{jh}^{1/2}|\psi_{<j}\rangle/\sqrt{p_h}$.
Only the effect matters because Sol retains no earlier quantum system.

Compress $A_x$ by taking its partial matrix element on $|P_h\rangle$ and the unaltered future $|\psi_{>j}\rangle$. This gives a Hermitian contraction $T_{xh}$ on Nova's current factor. In this branch all correlations are those of $T_{xh}$ and Sol's current observables on $|\psi_j\rangle$. The conditional variance is the squared norm of the component of $T_{xh}\psi_j$ perpendicular to $\psi_j$. Projecting the prefix back onto $P_h$ cannot increase norm. Consequently

$$
 p_h\operatorname{Var}(T_{xh})
 \le \| D_j E_{jh}^{1/2} A_x\psi\|^2 .
$$

The prefix effects commute with $A_x$ because they act on Sol, and with $D_j$ because it acts trivially on the past. Summing over $h$ therefore bounds the averaged variance by $\|D_j A_x\psi\|^2$. This also works if Sol chooses different earlier measurements for each possible call time.

Apply (2) in each branch, average over $h$ and then over $j$ conditional on Nova's time. Replacing each probability by the largest one in the nonnegative variance bound and summing the orthogonal components gives
$P(\mathrm{win}\mid I=i)\le3/4+d\max_j P(J=j\mid I=i)$.
Averaging over Nova's times and the independent seed proves (1). The proof works for finite alphabets and dimensions with no fixed size limit. It also bounds limits of such behaviors by continuity.

## 5. Ways to break the comparison

- Tell Nova the actual time $J$ in advance. She chooses the matching half of her independent supply and recovers the ideal peak. A schedule trace known to the controller can have exactly this defect.
- Allow Sol to retain a qubit across deadlines. The prior record need no longer admit the classical-effect description above.
- Allow a switch to deliver the matching share on demand. Even with no earlier record, the supply assignment now depends on the call.
- Supply correlated arrival blocks with a joint quantum state. The initial factorization and the projection argument can fail.
- Reuse a single detector outcome to discard no-click trials or give a controller time to message the other. These change the scoring and information model.

This is a source-constrained coordination test. It does not certify a particular physical memory in isolation. Related work includes [Rosset, Buscemi and Liang on testing memory channels](https://arxiv.org/abs/1710.04710), [Santos and colleagues on two-point memory experiments](https://arxiv.org/abs/2601.14191), [Beyer and colleagues on multi-time memory](https://arxiv.org/abs/2611.17268) and [Gardiner and colleagues on asynchronous coordination](https://arxiv.org/abs/2602.08965). These are different experimental contracts. The [fixed no-signalling construction](wiring.md) explains why the quantum hypothesis in (1) matters.

## Extensions and verification

[False dawn](false-dawn.md) combines the two wings’ bounds into a maximum-weight matching certificate for any joint clock. It includes a family for which the limit is attained. The [laboratory protocol](protocol.md) defines a probe format, a calibration learner, and a chronological trial audit. [Lean checks](../formal/README.md) cover the scalar inequalities and final budget sum. The Hilbert-space reductions and source hypotheses are explicit parts of the written proof.
