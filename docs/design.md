# What should the instrument measure next?

Consider two policies for one two-qubit source. Say the second policy changes the expected score by $b+\langle C,T\rangle$. The four entries of $T$ are the mean products of local $(Z,X)$ measurements on each side, in order $ZZ,ZX,XZ,XX$. The brackets sum the four elementwise products. Compute $C$ by **subtracting the policies first**. A large shared contribution to their scores can then cost exactly zero shots.

This note gives a candidate result for fixed-design experiments. It is specific to a planar spin contrast. It combines classical optimal design, the two-dimensional nuclear norm and the unmeasured $YY$ correlation. The interesting question is when a laboratory needs a joint measurement apparatus at all. The [implementation](../src/blackout/geometry.py) returns an experiment and a lower bound for the stated design problem. The [standalone checker](../src/blackout/verify.py) recomputes them without solving the optimization.

## 1. Scope

The archive consists of independent copies, each measured locally along planar directions $a_i,b_i$ of unit length. Write $x_i=\operatorname{vec}(a_i b_i^T)$, in row-major order. The observed parity is a sign with mean $s_i x_i^T t$ where $t=\operatorname{vec}T$ and $s_i$ is a known sensitivity in $(0,1]$. The old observation model retains **parity only**. The same lower bound holds if both signs are available and their conditional law given parity has zero derivative along all planar perturbations at each reference state below. Ideal traceless spins with independent symmetric sign flips satisfy this stronger condition. The parity mean alone does not imply it for asymmetric detectors. The upper bound works for arbitrary states. The lower bound uses states with zero single-site means. The old settings and total counts are fixed before seeing outcomes. Their information matrix is

$$G=\sum_i s_i^2 x_i x_i^T.$$

Count each copy once. The new batch has $n$ copies and common sensitivity $s$. Its noise model for the joint comparison is global depolarization of each fresh copy, so every traceless observable including $YY$ is attenuated by $s$. Let $m=ns^2$ and $c=\operatorname{vec} C$. The old and new copies come from the same state. For the product comparison, detector settings are calibrated planar spins, with arbitrary angles allowed. For the joint comparison, arbitrary collective measurements on the fresh noisy copies are permitted. The old copies have already been destroyed.

**Objective.** Find the smallest possible worst-state variance of a uniformly unbiased estimator of this fixed contrast. This is a statement about a repeated experiment with this fixed old design. It does not assign that variance to an adaptively selected contrast computed from a lucky archive. Use the [adaptive confidence test](inference.md) to make decisions after fitting. A variance target also cannot force an experimental result to prefer a policy when the true gap is zero.

Background includes [Elfving's geometric theory](https://doi.org/10.1214/aoms/1177729449), [Sagnol on multiresponse design](https://www.sciencedirect.com/science/article/pii/S0378375810005318) and work on [locally entangled classical shadows](https://arxiv.org/abs/2305.10723). These tools address related questions. We make no priority claim.

## 2. Product measurements

For $n\ge2$ define $r=c-Gu$ and interpret four-vectors as two-by-two matrices when taking a matrix norm. Then the value is

$$
 V_{\mathrm{prod}}=\min_u u^TGu+\frac{\|r\|_*^2}{m}
 =\max_v 2c^Tv-v^TGv-m\|v\|_{\mathrm{op}}^2 .
$$

The nuclear norm $\|\cdot\|_*$ adds the two singular values. The operator norm takes the larger. The right side is also a lower bound for one new copy. The implementation's minimum product batch searches zero or at least two deterministic shots. A single deterministic product setting requires a residual of rank at most one. The explicit one-shot method checks this exactly on serialized inputs. It can decline a result that only becomes rank one in exact real arithmetic. For zero fresh copies the answer is $c^TG^+c$ if $c$ lies in the span, and otherwise an unbiased estimator is impossible near the completely mixed state. Here $G^+$ denotes the inverse on the supported directions.

**Lower bound for any locally unbiased estimator.** At the completely mixed state perturb the density matrix along the line

$$\rho_\epsilon=(I+\epsilon\sum_k v_k P_k)/4,$$

where $P=(ZZ,ZX,XZ,XX)$. Both signs of a sufficiently small perturbation are physical. The derivative of the estimand is $c^Tv$. The Fisher information of the old outcomes along the line equals $v^T G v$. At the reference state each old parity is fair. Its log-likelihood derivative is $s_i x_i^T v$ times its sign. In the full-pair extension the conditional score vanishes by assumption. At zero the maximum new information per shot is $s^2\|v\|_{\rm op}^2$. This follows by maximizing $(a^T v b)^2$ over the two unit axes. Conditioning on past outcomes and summing conditional scores gives the same upper bound for adaptive choices of new axes on separate copies. The score has zero mean. Expanding the nonnegative variance of the estimator minus this score gives the claimed dual lower bound. These arguments require local unbiasedness in all four directions. A shrinkage estimator can trade bias for lower mean-square error.

**Achievability.** Give old parity $i$ multiplier $s_i x_i^Tu$. The old part then has expectation $\langle Gu,t\rangle$ and variance at most $u^T G u$. It remains to estimate $r$. The next paragraph constructs $n$ unit product matrices with mean $r/\|r\|_*$. Give every fresh sign the same multiplier $\|r\|_* /(ns)$. Their contribution has variance at most $\|r\|_*^2/m$, with equality at the mixed state. For zero residual give every fresh sign weight zero.

### At most three detector settings, without rounding allocations

For a row-major vector $r=(a,b,c',d)$ define the two real planes

$$H_+r=(a+d,c'-b),\qquad H_-r=(a-d,c'+b).$$

The squared lengths are $\|r\|_F^2\pm2\det r$. Their maximum is $\|r\|_*^2$. On a unit product with local angles $\alpha,\beta$ the images are unit vectors of angles $\alpha-\beta$ and $\alpha+\beta$. Conversely **any** two unit directions in these two planes give such a product by taking the half sum and half difference.

Normalize $r$ by its nuclear norm. One projected length is one, the other lies in $[0,1]$. In each plane use the required mean direction as a center. For an even batch put half the angles at offsets $\pm\arccos L$ from that center, where $L$ is the desired mean length. For an odd batch first put one atom at the center, then use the same construction with length parameter $(nL-1)/(n-1)$. Negative cosines are allowed. Pair the corresponding angles across planes and invert the two phase equations. This realizes the desired mean exactly in real arithmetic using at most three distinct settings, even if $G$ is singular. For an angle with vanishing target vector the center is arbitrary.

## 3. What an entangling analyser buys

Let $y=\langle YY\rangle$ before the new noise. An independently justified interval $L\le y\le U$ is allowed. It must contain a point in $(-1,1)$. The default is the entire physical interval. Old planar measurements cannot generally provide this calibration. If you obtain it from extra shots, include their cost and failure probability.

Write $J(a,b,c',d)=(d,-c',-b,a)$ and $B_z=I-zJ$. For $n\ge1$ the joint optimum under the same fixed-design and unbiasedness assumptions is

$$
 V_{\mathrm{joint}}=
 \min_u\max_{y\in[L,U]}
 \left(u^T G u+\frac{r^T B_{s y}r}{m}\right).
$$

**Upper bound.** Use the same old multipliers. Measure the remaining observable $O_r=\sum r_kP_k$ on each new copy. The two local rotations from the two projected phase angles diagonalize $r$ in a pair of oriented frames. The rotated observable is a signed sum of $Z'Z'$ and $X'X'$. The terms commute. A controlled-X followed by a Hadamard on the control measures both parities in the Bell basis. Their product is $-YY$ because rotations about Y preserve Y. Thus

$$O_r^2=\|r\|_F^2 I-2\det(r)\,YY.$$

The variance after averaging and rescaling by $s$ is at most $r^T B_{sy}r/m$. Losing the covariance term produces the wrong answer on a noisy device. The new shots must be available together locally for this circuit. A Bell analyser cannot be substituted into an isolated two-party deployment.

**Lower bound even with collective fresh measurements.** Fix $|y|<1$ in the interval and use the full-rank reference state $\rho_y=(I+yYY)/4$. Perturb it in a planar direction $v=B_{sy}w$ as above, keeping $y$ fixed. At this reference every old planar parity is fair, with the same old Fisher matrix $G$. For one new copy the base state after noise is $\sigma=(I+sy\,YY)/4$. The derivative is $s O_v/4$. The operator $D=sO_w$ commutes with $\sigma$ and satisfies

$$\sigma D=sO_v/4,\qquad \operatorname{Tr}(\sigma D^2)=s^2 w^T B_{sy} w.$$

Indeed $YY O_w=-O_{Jw}$. For $n$ copies the derivative is the product state times the sum of the $n$ local $D$ operators. Cross terms vanish because each mean is zero. For a measurement effect $E$, Cauchy–Schwarz bounds the squared derivative of its probability by that probability times $\operatorname{Tr}(E D_{\mathrm{sum}}\sigma^{\otimes n}D_{\mathrm{sum}})$. Sum over all outcomes and condition on the old data if the experiment adapts. The total new Fisher information is bounded by $m w^TB_{sy} w$. Applying the same score-variance argument yields

$$
 2c^Tv-v^TGv-mw^TB_{sy}w .
$$

This expression is continuous up to the endpoints, so a limit of interior lower bounds suffices there. At the optimum for fixed $y$, take $w=r/m$. Stationarity gives $u=B_{sy}w=v$. The lower and upper expressions then coincide. No specific detector model beyond the stated independent depolarization is hidden in the collective upper limit on information.

### One scalar search solves both problems

For any $B=B_z$ at fixed $z$, solve

$$(m I+B G)u=B c.$$

This system is invertible since the nonzero eigenvalues of $BG$ are nonnegative and $m>0$. It implies $u=B r/m$ even when $G$ or $B$ is singular. It gives a minimizer for the fixed quadratic since $G(u-Br/m)=0$. The optimized value is concave in $z$, being a minimum of affine functions. Our selected minimizer is continuous. The derivative is $-2\det r/m$, by differentiating the value and using stationarity. Choose the maximizing endpoint or bisect to a zero. At that maximizing $z$ the fixed-$u$ affine function also attains its maximum there, by the same derivative sign. Thus the pair is a saddle point.

For product design use the whole artificial interval $-1\le z\le1$ regardless of sensitivity. Maximizing the quadratic over that interval gives $\|r\|_*^2$. The product dual is tight because $v=Br/m$ satisfies $\|v\|_{\rm op}\le\|r\|_*/m$ by the projected lengths, while $\langle v,r\rangle=\|r\|_*^2/m$. For joint design use $sL\le z\le sU$.

**Consequence.** At unit sensitivity with unknown $YY$, unrestricted collective measurement offers **no worst-case variance improvement** on this task. A different conclusion is possible with justified calibration. With no old data, $C=I_2$ and $s=1$, the product risk is $4/n$. Knowing $y=0$ gives $2/n$. Knowing $y\in[0.95,1]$ gives at most $0.1/n$. This last ratio is for the estimation phase only. A tilted prior, calibration effort, state drift and entangling-gate error can readily eliminate it. The result does not extend this no-improvement conclusion to arbitrary observables or biased estimation.

## 4. What the file proves

The design document contains $G,c$, sensitivity, settings, old direction, new weights and a predecessor design. The independent verifier reconstructs the norm expressions with rational arithmetic on the serialized numbers. It rounds the square root in the product dual upward. For a Gram matrix that lost positive semidefiniteness through floating point, it explicitly reports the nearby factored matrix used for this numerical comparison. In that case the exact rational comparison refers to that proxy. The trigonometric gate reconstruction is separately checked numerically, including the uncovered residual. The checker returns a positive minimum-batch result only when a feasible bound clears the specified target and the preceding permitted batch has a strict lower certificate. A rounded threshold may stay undecided. The planner searches using feasible upper bounds for its numerical directions. Only a strict predecessor certificate establishes minimality. For the zero-shot case it solves the serialized linear equations with rational arithmetic, including for singular and highly anisotropic archives.

The proof concerns an ideal estimator at a fixed experimental design. The online trainer also accepts missing shots, uncertainty in drift, prior Bell data and adaptive reuse. In these cases it uses the optimizer as a **planning proxy**. It recomputes the decision on actual counts with a separate bound. No external device, distributional contract or actual variance is authenticated by the file.
