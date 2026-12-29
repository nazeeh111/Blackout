# The last pair

Suppose a weather report correctly predicts which of two decisions will count on 60% of trials. The crew has a single entangled pair. Should they spend it at the forecast deadline?

Here is a family in which **the best timing is the opposite of the forecast for every local signal**. The common decisions can be solved exactly with ordinary instructions. The rare ones require a correlation that ordinary instructions cannot deliver.

## Constructing the family

Keep the two-beat contract in [the theory note](theory.md#5-a-learned-two-beat-mission). Every agent gets a preview in a set of three, sends one bit, learns a binary echo and sends another bit. Both outputs are submitted, even though the referee secretly scores only one. Measurements can be made at different times on the two halves of one pair. No result is communicated. Each trial draws the hidden data independently of the agents and their shared resources.

Choose an informative fraction $0<p<1/2$. Independently permute each side's three preview labels and the two echo labels for the third preview. Select fixed local output sign changes. These are parameters of the mission. They stay fixed across plays. The agent learns a local table from rewards after flights.

- With probability $p$, select a pair of scoring times, first/first and late/late each with probability $1/6$, first/late and late/first each with probability $1/3$. At an early time the private fair setting bit is encoded by one of the first two preview types. At a late time the preview is type three and the bit is encoded by the later echo. In each time cell the two bits are independent fair coins. The sign rule is the four-input game with exactly one split, up to the local sign changes.
- Otherwise, independently draw an easy coordinate on each side. The first two preview types each have two late coordinates with mass $1/8$ apiece. The third preview has one early coordinate with mass $1/2$. These outcomes must simply match after undoing the sign changes.

Each preview has the same frequency in the two branches, $1/4,1/4,1/2$. No preview predicts whether the branch is informative. The first two preview types will be scored **late** with probability $1-p$. The third type will be scored **early** with the same probability. Even the echo can be made uninformative about branch membership by giving a fair dummy echo when the first output is scored.

## Exact solution

For the two first preview types, measure immediately with the corresponding setting and send an ordinary fixed response later. For the third, send an ordinary response now and use the echo to choose a measurement later. This plays the four-input game optimally on every informative branch and wins every easy event. The sign changes depend only on the local coordinate.

Classical success is exactly $1-p/4$. To bound either team we can tell them the branch and both scoring times, independently of the private setting bits in the informative branch. In each informative time cell the best classical score is $3/4$ and the best quantum score is $(2+\sqrt2)/4$. The latter follows by optimizing over unit vectors. For two left axes $u,v$, the bias divided by four is at most $(\|u+v\|+\|u-v\|)/4\le1/\sqrt2$ by the sum of their squared norms. Orthogonal axes achieve it. Ordinary signs can win three of four settings in all cells simultaneously. Thus

$$ Q = 1-p+p(2+\sqrt 2)/4. $$

A measurement scheduled at the majority time on every preview gives no advantage. At a first informative input the answer precedes its measurement. At a late informative input any earlier measurement used just one setting before the local bit arrived. That side has a compatible classical record. This logic applies to either side. Within a model of one irreversible query per wing, a wrong deterministic stopping choice on even one relevant preview prevents attainment of the optimum. It makes at least one input setting without incompatible measurements available to a two-setting subgame. Its two responses can be sampled jointly. Hence that subgame is classical.

Even one unrestricted no-signalling box at **preassigned** local times can improve only its matched cell. That cell has informative probability at most $p/3$. The other three remain classical. Allowing perfect success on the matched one gives the generous bound $1-p/6$. Fresh same-beat boxes have total matching probability $p/3$ and obey the same bound. Independent shared randomness cannot improve the bounds. They do not apply to a programmable resource that can choose when to answer. These assumptions are spelled out in the [clock model](theory.md#4-why-adaptive-time-matters).

For a symmetric visibility $V$, the explicit stored strategy wins $1-p+p(1/2+V/(2\sqrt2))$. It beats the stronger bound when $V>2\sqrt2/3$, independently of how rare the informative flights become. The absolute difference still shrinks linearly with $p$. This is a comparison of expected scores, not a sample complexity guarantee.

## What the machine learns

The CPU learner observes flights from a deliberately simple exploratory controller. After both burns, the log gives the selected coordinates, both scored actions and the binary outcome. In this known parity class that is enough to infer a signed empirical weight for each observed pair. No input from the other wing is available at execution.

The learner compares 64 possible pairs of stopping programs. The unmeasured actions are optimized by exact best response on their submatrix. The active measurements are trained by alternating local maximization of the signed rewards on the remaining two-sided submatrix. If only one selected action uses a measurement, the expected correlation is zero. Combining the terms gives an expected reward with no independence approximation. It is a discrete program search and a continuous variational fit. The two controller classes differ. After an early measurement, this learner sends a constant on the second beat. The [optical learner](theory.md#5-a-learned-two-beat-mission) must echo or invert the measured bit, so neither class contains the other.

| Study, $p=0.4$ | Classical | Fixed readout upper | Trained pair | At 97% contrast |
|---|---:|---:|---:|---:|
| Exact construction | 90.0000% | 93.3334% | 94.1116% | 93.6883% |
| All 81 coordinates present | 89.8103% | 93.2759% | 93.8115% | 93.3910% |

Upper limits are rounded up. For the second row we multiplied the original weights by six and replaced every zero by a seeded sign of unit magnitude. Its bounds use disjoint compatible rectangles, not the analytic formula. Both rows use 6,000 exploratory flights and seed 71. The algebraic optimum for the first row is 94.1421%. The experimenter selected the mission family and hypothesis class.

### Unfamiliar missions

Freeze the first row's trained controller and relabel the signals and signs using 32 new seeds. The frozen policy averages 52.81%. Refit on 64, 256, 1,024 and 4,096 independent-from-evaluation logged examples per mission. The counts clearing the preassigned-time bound are respectively 0, 28, 32 and 32 out of 32. These runs share logging seed 71 across missions and use nested prefixes across sizes. Independent seeds on the same 32 missions change the counts to 4, 29, 32 and 32. A [structural learner](learning.md) finds an ideal first fit in 30 of 32 independent 64-flight logs, but can justify a unique in-family solution for only 27. This shows rapid refitting inside a particular family, not zero-shot generalization beyond it.

There is a reason to include hand baselines. In our original optical design a simple four-setting strategy reaches 85.3015%, just above the designated trained policy's 85.2728%. Its previews also predict both deadlines correctly 98.80% of the time. The reversed-forecast family was developed after identifying these weaknesses. It still has a hand solution. Learning is useful here because the agents are not handed the hidden labelling.

### What the hardware data can tell us

The four published Zurich setting distributions can estimate the score of a restricted controller. Map each local measured coordinate to one of two settings and a local sign, fitting only to the ideal four-setting geometry. Use fixed local instructions for unmeasured coordinates. A shared fair coin flips both measurement outcomes together. This preserves each correlation and makes both marginals uniform. We use one empirical estimate per setting, never duplicating the number of hardware trials.

If $c_{0j}^2+c_{1j}^2\le1$ for each setting $j$, these symmetrized correlations have an explicit qubit realization. Take orthogonal Z and X on the left and a unit vector with the corresponding Z and X components on the right, completing its remaining component along Y. This is a sufficient test. The empirical table passes it.

For the ideal construction this projection gives $0.6+0.4(0.75934056)=90.3736\%$. That is above the 90% local score and below the fixed-time upper limit. This calculation reuses historic aggregates. It does not measure an asynchronous apparatus, prove that the required storage time is feasible or add a second Bell test. See [the original counts](../data/zurich.json), [computed wiring](../results/transfer-hardware.json) and [training results](../results/contrarian.json).
