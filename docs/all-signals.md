# An advantage that disappears in every smaller world

A common screening strategy is to take two settings per pilot and test the small games first. The following example defeats that strategy. The claim concerns **the inherited payoff weights**. A Bell test that reweights the same outcomes is a different game.

## A machine-proposed witness

Let the top-left sign be the only edit.

$$M_\pm =
\begin{bmatrix}
\pm52&18&70\\
4&-10&2\\
4&-10&65
\end{bmatrix}.$$

The signal frequencies coincide on the two sides of the edit. All cells have nonzero mass. The local score is exactly $219/235$ in both cases. The minus world admits no quantum improvement in any dimension. The plus world has a rational one-pair score of at least 93.6898935% and an upper bound below 93.689894%. This is a gain of about half a percentage point. The fitted strategy needs more than 98.85% correlation contrast, assuming symmetric attenuation.

Select any nonempty subset of rows and any nonempty subset of columns. Keep the original entries of the resulting rectangle and condition the input distribution on that rectangle. The sets must be chosen before each play. There are $(2^3-1)^2-1=48$ proper rectangles. All 48 tie their respective local limits in each world, **including** the world with a strict global gain. Removing an arbitrary edge or renormalizing rows separately is not covered.

In the lab, choose **All signals**. Remove a signal, restore it and reverse the crossing. [Every one of the 98 witnesses](../results/dense.json) has a local plan, physical axes, an upper diagonal and an exact equality check for closed games. The standalone verifier reconstructs each restriction rather than trusting the list's length.

The search [starts from integers](../experiments/dense.cpp) with the first row and column signs standardized. It tests a sign reversal, uses necessary small-rectangle filters, and evolves the best eligible matrices by weight mutations. The search uses floating-point comparisons only to propose candidates. Its seed, six million initial proposals and 400 generations of 1,400 mutations are fixed in the file. [The rational audit](../experiments/dense.py) determines the conclusion. This is one counterexample to a screening heuristic, with no global optimality claim about the search.

## A family for all numbers of settings

There is also an explicit construction of full-support games on $n$ settings per pilot, for every $n\ge2$, whose advantage disappears in every proper rectangle. This family establishes the deletion property. The simultaneous one-sign switch above is an extra property of a particular pair.

Make the $2n$ edges of a cycle alternating between rows and columns heavy, each of magnitude one. Take the diagonal and cyclic superdiagonal. Give the last wraparound edge negative sign and all other edges positive sign. Fill every missing entry with a different positive weight in order $B^{-1},B^{-2},\ldots$ for $B=2n$.

**Full game.** An odd sign product forces at least one heavy edge to fail on every classical plan. Set measurement angles successively $0,\pi/(2n),2\pi/(2n),\ldots,(2n-1)\pi/(2n)$ as we go around the cycle starting after the negative edge. A Bell pair loses at most

$$2n\sin^2(\pi/(4n))+\frac{1}{2n-1} \le \frac{\pi^2}{8n}+\frac{1}{2n-1}<1$$

in unnormalized weight, even if all filler edges lose. The last bound decreases in $n$ and holds already at two. The heavy cycle uses the familiar chained Bell construction, related to [Braunstein and Caves](https://www-users.york.ac.uk/~sb54/papers/90/bcB90.pdf).

**Proper rectangle.** Removing any vertex breaks the heavy cycle into a forest. Take a maximum-weight spanning tree of the surviving complete bipartite graph by adding edges in descending weight without cycles. Every heavy edge enters the tree. Gauge the row and column signs so that all tree edges are positive. For any remaining edge $e$, its tree path contains only heavier edges. The squared difference of any two scalar endpoint values is at most the number of edges in that path times the sum of the squared differences along the path, by Cauchy–Schwarz. Paths have at most $2n-2$ edges.

Charge **all** off-tree edges as potentially negative. For a tree edge $f$, the sum of the weights of off-tree edges whose paths contain $f$ is at most $w_f/(B-1)$ by the geometric series. Thus their total quadratic loss is at most $(2n-2)/(B-1)$ times the positive tree energy. This is strictly less than one times the energy whenever that energy is positive. The signed Laplacian is positive semidefinite. By [the energy criterion](theory.md), no quantum advantage is possible on that rectangle.

Clearing denominators produces integers, which grow quickly. The construction favors a transparent argument over experimental practicality. [The CPU check](../experiments/dense_family.py) treats $n=2,3,4$ and verifies 8, 48 and 224 restrictions. For $n=4$ the full score goes from about 87.72% to at least 95.73%. The finite verifier caps arbitrary user inputs at twelve settings per side and weights of one billion.

### Reproduction

Run these from the project root.

~~~sh
python3 -B verify_extensions.py
python3 -B -m experiments.dense_family
mkdir -p .work
c++ -O3 -std=c++17 experiments/dense.cpp -o .work/search
.work/search > .work/candidates.txt
python3 -B -m experiments.dense .work/candidates.txt
~~~

The last two commands repeat the search. Small differences in numerical ranking across machines may select a different proposal. The saved proof can be checked without compiling anything.
