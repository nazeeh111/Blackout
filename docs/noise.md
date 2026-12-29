# When only some signals deserve a measurement

The local action can be as important as the angle. Suppose the two pilots have a noisy pair. The optimizer that measures on every input can conclude that the pair loses. The team can sometimes do better by holding a fixed answer on a particular signal and measuring only on others.

Take

$$ M=\begin{bmatrix}4&4&1\\4&-4&0\\0&0&60\end{bmatrix}. $$

On the [usual signed rules](theory.md#1-playable-contract), a plan with shared coins wins at most $73/77$ or 94.8052%, rounded. At 90% contrast, even the best plan measuring a spin on every signal scores at most 92.2613%. Measure on the first two inputs only, giving a constant +1 on the last. This reaches **95.5729%**. These are expected scores. A common pair is reserved before the inputs. The agents send no message to agree when to use it. If just one wing measures, that route succeeds with probability one half.

## 1. Exact reduction for an imperfect pair

Fix the state $v|\Phi^+\rangle\langle\Phi^+|+(1-v)I/4$, $0\le v\le1$, with no additional entanglement. Include any local two-outcome operations, shared randomness independent of the inputs, fixed local ancillas, and arbitrary classical postprocessing. No filtering or discarded events. A single final binary output is a Hermitian contraction on the local qubit. The objective is linear in any one observable with the rest fixed. By spectral decomposition with a random eigenvalue threshold it suffices to consider reflections at every input. A two-by-two reflection is one of $+I,-I$ or a traceless spin measurement. This reduction need not hold for higher-dimensional input resources.

Let $R,T$ be the sets of measured inputs. Let $C(N)$ be the optimal unnormalized classical bias of a submatrix $N$. Let $Q_3(N)$ be the largest weighted sum of dot products of real three-dimensional unit vectors. Then

$$ B_v(M)=\max_{R,T}\big[C(M_{\bar R,\bar T})+v Q_3(M_{R,T})\big]. $$

Every mixed edge between a spin and a constant contributes zero because each reduced state is maximally mixed. Two spins see a dot product attenuated by $v$ after absorbing the Y-axis reflection on the right. The two remaining subproblems use disjoint observables and can be optimized independently. Conversely a choice of their solutions is a physical one-pair controller. The success probability is $(1+B_v/W)/2$ where $W$ sums all absolute input weights, **including** the mixed edges.

The empty measurement pattern recovers $C(M)$. A pattern with fewer than two measured inputs on one wing cannot improve. The single spin on that wing is compatible with all its constants, so its outcome may be sampled as a shared record before the opponent's question. The other wing can use conditional response distributions. This argument, or the formula above and a shared sign to cancel cross terms, gives a local model.

### A predictive rule for all contrasts

Each admissible pattern gives a line in $v$. Their upper envelope is convex and nondecreasing. A strictly better policy exists exactly above the smallest ratio

$$ \frac{C(M)-C(M_{\bar R,\bar T})}{Q_3(M_{R,T})} $$

over positive denominators. If the smallest ratio is at least one there is no strict improvement on the physical interval. The code evaluates the envelope at the requested contrast, with explicit bound intervals where the rank-constrained optimum has not been identified. It need not infer changes by sweeping a dense numerical grid.

For the connected family $M(a,b,K)$ replace the four heavy square magnitudes by $a>0$, the single connecting entry by $b>0$ and the last diagonal by $K>0$. The exact classical bias is $2a+b+K$. The square is a CHSH game. Measuring just that square gives $K+2\sqrt2 av$. Measuring everything can reach $v(K+b+2\sqrt2 a)$, since the third pair of axes can be chosen parallel to the first left axis. This is also an upper bound from the CHSH maximum and the two extra weights.

In fact these two lines and the classical baseline give the entire envelope. A strict improvement needs every vertex of the square among the measured settings. Otherwise the measured signed subgraph has no cycle and can already be satisfied classically. An independent common sign on that subgraph erases all cross terms and leaves the fixed subgraph alone. With the square measured, neither extra vertex measured gives the first line, and both measured give the second. Measuring exactly one extra vertex can score at most the all-spin line because the remaining deterministic subgraph has no edge. Thus the selective policy strictly wins on

$$ \frac{2a+b}{2\sqrt2 a}<v<\frac{K}{K+b}. $$

The interval must be nonempty. The example above uses $a=4,b=1,K=60$. The threshold for measuring the entire game tends to 1 as $K$ increases while the selective threshold stays at $9/(8\sqrt2)$. The **normalized** improvement shrinks with increasing $K$.

## 2. Verifiable computation

[The optimizer](../blackout/noise.py) enumerates subsets for at most six signals per side. For each subgame it can restrict the full game's dual diagonal to a principal submatrix. That submatrix remains positive semidefinite, giving an immediate upper bound for the measured part. Simple weight bounds and the exact classical bias of the unmeasured part often rule out a pattern without another optimization. Where necessary it calls the [two-sided solver](theory.md) on the smaller matrix. Its explicit axes are planar, while the dual upper bound allows arbitrary dimension. Either can be loose for $Q_3$. A possible gain with no strict witness is reported as unresolved.

[The independent checker](../verify_noise.py) recomputes the expected score of the chosen actions with fractions, validates the individual proofs and reconstructs every necessary upper test without trusting the optimizer's list of pruned patterns. It treats a signed integer as a constant and a rational unit-vector triple as a measurement. All-zero rows and columns have no effect. Raw physical errors need not equal the depolarizing model. The routing example accepts an effective visibility for independent symmetric errors on measured results and cost-free constants.

~~~sh
python3 -m blackout selective examples/quiet.json --visibility 9/10 -o measured.json
python3 verify_noise.py measured.json
python3 verify_noise.py
~~~

The last command also checks [recent-class routing](online.md). The background includes [Frank–Wolfe approaches to Bell correlations](https://arxiv.org/abs/2302.04721) and the December 2026 preprint [Exact Locality Bound for Two-Qubit Werner States](https://arxiv.org/abs/2612.41286). Those consider state-level questions. Blackout certifies the operational choice for one specified payoff distribution and a binary action. It needs no conjecture about the numerical Grothendieck constant.
