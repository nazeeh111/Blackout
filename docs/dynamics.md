# Learn a local dynamics circuit from measured outputs

The input is a set of known product probes and the Pauli bases and bit outcomes observed **after** an unknown process. The output is an executable approximation to a single layer of local X rotations followed by commuting ZZ rotations on a supplied graph. There is no oracle for missing outcomes. The learned unitary is a model of the selected data. Agreement on two preparations cannot identify a general quantum channel.

## Start with a sixteen-wire CPU run

~~~sh
blackout learn --engine refine --out chain-fit
~~~

This generates two labeled training probes, a hidden chain, and 4,096 sampled Pauli records per probe. It keeps the last fifth of each log out of training. For this synthetic case it can also compare predictions on twenty previously unused product inputs with the known generating model. Results include local root-mean-square error (RMSE), the shot split and a circuit. The simulator samples sequentially using a bond dimension of two. Only the benchmark generator and final evaluation see the generating parameters.

Use the [Kolkata instructions](data.md) for the local HDF5 route. The two original probes support an outcome holdout but cannot supply an unseen-input validation of hardware dynamics. No command contacts a processor.

## Use a different graph

~~~python
from blackout.dynamics import learn, scan

# inputs has dimensions (probes, wires, XYZ).
# logs holds one Shadows object per probe.
edges = [(0, 2), (1, 2), (1, 3)]
diagnostics = scan(logs, edges)
fit = learn(inputs, logs, edges=edges, engine="weighted")
fit.export("new-model")
~~~

The example assumes four wires with distinct physical runs for each probe. Angles follow all RX gates by increasing wire index, then ZZ pairs in the supplied edge order. Endpoints within a pair are canonicalized. The exported model starts at the input, so apply it **after** preparing the new probe. Exports refuse to overwrite an existing directory.

| Engine | Objective | Where to use it |
|---|---|---|
| auto | Local half-squared error with competing starts | General CPU default. Switches from Pauli paths to products for wide or high-degree supported problems |
| paths | Local half-squared error | Other Pauli observables and cross-checks |
| factor | Same local loss via products | Arbitrary simple graphs with the supported moments |
| weighted | Precision-weighted local loss with competing starts | Inexpensive initial fit from counts |
| likelihood | Full negative log likelihood per copy | Forests with a specified readout model |
| refine | Weighted fit plus one checked empirical Fisher step | Forests where retaining higher correlations matters |

The default observable set contains X, Y and Z for every site, plus XZ and YZ in both orientations on every edge. A missing term is an error. Explicitly choose the supported subset with the option below when a measurement panel contains only one orientation. The model report counts omissions. This changes the fitted loss.

~~~python
fit = learn(inputs, logs, edges=edges, observables="supported", engine="factor")
~~~

A supplied starting vector bypasses the phase initializer. This can be useful if the probes do not span the local regression or if a required transverse reading is absent. Weak probe coverage and missing graph edges must remain limitations in the evaluation. Inconsistent or fully erased data should be investigated.

## Why the phase initializer works

Write $z_i$ for the longitudinal Bloch component after the RX layer, $t_i$ for the transverse component $x_i+i y_i$, and $\beta_{ij}$ for a ZZ angle. With product inputs the transverse output of site $i$ is

$$
 c_i=\langle X_i+iY_i\rangle
 =t_i\prod_{j\sim i}(\cos\beta_{ij}+i z_j\sin\beta_{ij}).
$$

Adding a measured $Z_j$ to this observable replaces the corresponding factor by $z_j\cos\beta_{ij}+i\sin\beta_{ij}$. Call that new expectation $w_{ij}$. For an absent edge use angle zero. If $u$ includes the initial transverse response and every other neighbor factor, then

$$
 c_i\pm w_{ij}=u(1\pm z_j)e^{\pm i\beta_{ij}},\qquad
 (c_i+w_{ij})\overline{(c_i-w_{ij})}
  =|u|^2(1-z_j^2)e^{2i\beta_{ij}}.
$$

The phase depends on **one** edge even when the other couplings are unknown. A view from either endpoint can work. A zero prefactor makes that view uninformative. A finite-sample estimate does not license declaring an interaction absent. Angles are initially identified modulo $\pi$. Aliasing and a wrong graph remain possible. The scan computes simultaneous error disks for fixed exogenous Pauli schedules, bounds the angles subtended by the disks, and flags an inconsistency if a second view excludes the selected arc. Its point estimate can combine several views. The reported arc is centered on the most informative individual view. The certificate is conditional on the single-layer model.

For local initialization, write $D_i$ for the product of the estimated neighbor factors. Compute $Y'_i|D_i|^2$ as the imaginary part of $c_i\overline{D_i}$. Combine that with measured $Z'_i|D_i|^2$ and the known input Y and Z components to estimate the X rotation by a complex cross product over probes. This avoids dividing by a vanishing coherence. When transverse readings are unavailable use the Z-only regression and check input rank. With automatic starts, weighted and automatic fits also try all-zero angles, selecting by training loss. Independent test probes do not participate.

### How many settings?

For each binary cut of the graph, measure X then Y on the selected side and Z on the other side. Add one global Z reference. This supplies a directed phase view for every crossing pair. If vertices receive different bit strings across each edge, all edges cross at least one cut. A proper coloring with $K$ colors therefore uses $1+2\lceil\log_2 K\rceil$ settings. Conversely, $b$ cuts give at most $2^b$ colors, so this cut count is optimal **within this specific construction** when a minimum coloring is supplied. The built-in greedy coloring need not be minimum. A bipartite chain uses three settings. This reduces distinct controls and can leave some probes weakly informative. It does not guarantee identical shot efficiency.

## Two ways to avoid the exponential state

### Local factors

For each site multiply its incoming factors in a balanced binary tree. A reverse traversal produces the products omitting any one neighbor. To differentiate all pair outputs at once, differentiate the product and every omission along the vector of edge cotangents times their replacement factors. This sums the required double omissions without enumerating $O(d^2)$ neighbor pairs or dividing by a nearly zero factor. Padding each degree to a power of two costs fewer than four slots per undirected edge in total. Arithmetic and working storage for these features scale linearly in the number of sites plus edges per probe. The implementation uses NumPy arrays grouped by padded degree. This applies to one commuting layer and the stated observables.

### Full outcomes

For a forest the probability of a complete Pauli bit string is a sum over four ket/bra labels at each node. A node contributes the rotated one-wire density entry and the transposed measurement effect. An edge contributes

$$
 \exp[-i\beta_{ij}(z_i z_j-\tilde z_i\tilde z_j)/2],
$$

where the signs in this formula label basis states. Eliminate leaves toward a root. Each message has four entries per shot. Normalize intermediate messages and accumulate their log scales. Reverse the same contractions to compute all field and interaction scores. Independent symmetric readout error is optional. Unreported bits can be marginalized with identity effects only under an explicitly selected, independent erasure assumption. The default rejects erasures for likelihood training. A small uniform contamination component defaults to $10^{-6}$ per shot to keep zero-probability data finite. This is a modeling choice. It does not establish a noise guarantee.

One gradient evaluation costs $O(S(N+E))$ operations with $S$ returns, $N$ sites and $E$ edges. The engine streams chunks and rejects loops. If $g_i$ is the per-copy gradient of negative log probability, the refinement step solves

$$
 \left(\lambda I+S^{-1}\sum_i g_i g_i^T\right)\delta=-S^{-1}\sum_i g_i.
$$

It limits the largest angle step, checks the actual log likelihood, and backtracks before retaining the previous point on failure. The empirical Fisher matrix includes cross-parameter terms. It is dense, limited to 2,048 parameters, and more expensive than one local gradient. A single accepted step does not assert convergence. For larger problems use factor mode or streamed first-order likelihood gradients.

## Evaluation boundaries

On fresh probes compare the predicted vector of all local X, Y, Z means. On reserved shots compare with the same summaries estimated from the held-out log, which includes measurement noise. These two errors are different metrics. A separate paired loss comparison cancels the unknown target-square terms. It uses the same independent audit records for the competing predictions. Read the [experiment report](results.md) for actual times, losses, and cases where a simpler model won.
