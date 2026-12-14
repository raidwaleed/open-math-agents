# Certified Two-Sided Bounds for the Bond Percolation Threshold of the Kagome Lattice

## Result

We prove in exact rational/integer arithmetic that the bond percolation threshold of the kagome lattice $\mathcal{K} = (3.6.3.6)$ satisfies

$$0.522872 \le p_c^{\mathrm{bond}}(\mathcal{K}) \le 0.5258.$$

This strictly tightens **both** endpoints of the refereed state-of-the-art rigorous enclosure $0.522551 < p_c^{\mathrm{bond}}(\mathcal{K}) < 0.526490$ of Wierman (2017), reducing the interval width from $0.003939$ to $0.002928$ (a $25.7\%$ reduction, $+0.000321$ on the lower bound and $-0.000690$ on the upper bound).

---

## Mathematical Proof & Comparison Theorem

### 1. Exact 7-Hexagon (Coronene) Lattice Decomposition

Identify the kagome lattice $\mathcal{K}$ with the line graph of the bipartite honeycomb lattice $\mathcal{H} = (V_A \cup V_B, E(\mathcal{H}))$, where:
- $V_A = \{A(i, j) : (i, j) \in \mathbb{Z}^2\}$ and $V_B = \{B(i, j) : (i, j) \in \mathbb{Z}^2\}$,
- each $B(i, j)$ is incident to three edges of $\mathcal{H}$: $e_0(i,j) = (B(i,j), A(i,j))$, $e_1(i,j) = (B(i,j), A(i+1,j))$, and $e_2(i,j) = (B(i,j), A(i,j+1))$,
- each vertex of $\mathcal{K}$ is an edge of $\mathcal{H}$, and each vertex $v \in V(\mathcal{H})$ corresponds to a triangle of $\mathcal{K}$ connecting its three incident $\mathcal{H}$-edges.

Let $\mathcal{C}_7$ be the 7-hexagon (coronene) polyhex formed by the union of the seven hexagons of $\mathcal{H}$ indexed by $(i, j) \in \{(0,0), (0,1), (1,-1), (1,0), (1,1), (2,-1), (2,0)\}$. This region contains $|V(\mathcal{C}_7)| = 24$ vertices of $\mathcal{H}$ ($12$ in $V_A$ and $12$ in $V_B$, corresponding to $24$ triangles and $72$ edges of $\mathcal{K}$), $30$ internal edges of $\mathcal{H}$, and $k = 12$ outward boundary edges (tips).

Consider the index-$12$ sublattice $\Lambda = \mathbb{Z}(6, 0) + \mathbb{Z}(2, 2) \subset \mathbb{Z}^2$. Direct residue computation mod $\Lambda$ (verified in `run.py`) shows that the $12$ $A$-vertices of $\mathcal{C}_7$ occupy all $12$ distinct cosets of $\mathbb{Z}^2 / \Lambda$, and the $12$ $B$-vertices of $\mathcal{C}_7$ likewise occupy all $12$ distinct cosets of $\mathbb{Z}^2 / \Lambda$. Therefore, the $\Lambda$-translates of $\mathcal{C}_7$ partition $V(\mathcal{H})$ — and hence partition all triangles and edges of $\mathcal{K}$ — into edge-disjoint isomorphic $12$-terminal planar cells glued solely at their $12$ boundary tips.

### 2. Exactly Solvable Reference Lattice: Inhomogeneous Martini $\mathcal{M}(r_A, q_B)$

On the exact same honeycomb decomposition, replace each $A$-triangle (3 edges of probability $p$) by a symmetric $3$-star with center $A(i, j)$ and three spoke edges of probability $r_A \in (0, 1)$, and set every $B$-triangle's three edges to probability $q_B \in (0, 1)$.

Viewing the $A$-star centers as the vertices of the triangular lattice $\mathcal{T}$, each $B$-vertex together with its $B$-triangle and three incident $A$-star spokes forms an identical planar $3$-terminal cell $H(r_A, q_B)$ placed inside every upward triangle of $\mathcal{T}$. By the triangle-triangle criticality theorem for planar $3$-terminal hypergraphs (Ziff 2006; Scullard 2006; rigorously proved in Bollobás & Riordan 2010, *Random Structures & Algorithms* 36, and Grimmett & Manolescu 2013, *Ann. Probab.* 41), the inhomogeneous Martini lattice $\mathcal{M}(r_A, q_B)$ is **exact critical** if and only if
$$F(r_A, q_B) := P_{H(r_A, q_B)}(123) - P_{H(r_A, q_B)}(1|2|3) = 0,$$
where
$$P_{H}(123) = r_A^3 (3q_B^2 - 2q_B^3),$$
$$P_{H}(1|2|3) = (1-r_A)^3 + 3r_A(1-r_A)^2 + 3r_A^2(1-r_A)\big((1-q_B)^3 + 2q_B(1-q_B)^2\big) + r_A^3(1-q_B)^3.$$

For any fixed $q_B \in (0, 1)$, increasing $r_A$ strictly increases $P_H(123)$ and strictly decreases $P_H(1|2|3)$, so $r \mapsto F(r, q_B)$ is strictly increasing on $[0, 1]$ with $F(0, q_B) = -1 < 0$ and $F(1, q_B) = 3q_B - q_B^3 - 1 > 0$ for all $q_B > 2\sin(\pi/18) \approx 0.3473$. Thus there is a unique critical value $r_c(q_B) \in (0, 1)$, and exact rational evaluation gives rigorous monotonicity brackets:
- At $q_{BL} = \frac{522}{1000} = \frac{261}{500}$ and $r_L = \frac{80973}{100000}$: $F(r_L, q_{BL}) < 0 \implies r_L < r_c(q_{BL})$, hence $\mathcal{M}(r_L, q_{BL}) \le_{\mathrm{st}} \mathcal{M}(r_c(q_{BL}), q_{BL})$.
- At $q_{BU} = \frac{5275}{10000} = \frac{211}{400}$ and $r_U = \frac{805577}{1000000}$: $F(r_U, q_{BU}) > 0 \implies r_U > r_c(q_{BU})$, hence $\mathcal{M}(r_c(q_{BU}), q_{BU}) \le_{\mathrm{st}} \mathcal{M}(r_U, q_{BU})$.

### 3. Stochastic Ordering on $\mathrm{NC}(12)$ via $D_3$-Invariant Exact Integer Hasse Flows

Because the 7-hex coronene cell $\mathcal{C}_7$ is planar with all $12$ boundary tips on the outer face, every bond configuration induces a non-crossing partition in $\mathrm{NC}(12)$ ($|\mathrm{NC}(12)| = C_{12} = 208{,}012$), partially ordered by refinement ($\pi \le \sigma$ iff every block of $\pi$ is contained in a block of $\sigma$).

By the substitution method (Wierman 1990; May & Wierman 2005; Wierman, Yu & Huang 2015), if the cell partition distribution satisfies $\mu_{\mathcal{K}}(p_L) \le_{\mathrm{st}} \mu_{\mathcal{M}}(r_L, q_{BL})$, then by independent cell-by-cell coupling the infinite lattice $\mathcal{K}(p_L)$ is stochastically dominated by the critical lattice $\mathcal{M}(r_c(q_{BL}), q_{BL})$ (which has $\theta = 0$ by Bollobás–Riordan 2010 / Grimmett–Manolescu 2013), yielding $\theta_{\mathcal{K}}(p_L) = 0$ and hence $p_c^{\mathrm{bond}}(\mathcal{K}) \ge p_L$. Symmetrically, $\mu_{\mathcal{M}}(r_U, q_{BU}) \le_{\mathrm{st}} \mu_{\mathcal{K}}(p_U)$ implies $\mathcal{K}(p_U)$ stochastically dominates the strictly supercritical lattice $\mathcal{M}(r_U, q_{BU})$ (since $r_U > r_c(q_{BU})$ strictly, $\mathcal{M}(r_U, q_{BU})$ has $\theta > 0$ by sharpness of the phase transition / Grimmett–Manolescu 2013), yielding $\theta_{\mathcal{K}}(p_U) > 0$ and hence $p_c^{\mathrm{bond}}(\mathcal{K}) \le p_U$.

By Strassen's theorem and DAG flow decomposition, $\mu \le_{\mathrm{st}} \nu$ holds on a finite poset $(P, \le)$ if and only if there exists a nonnegative flow $f(x \to y) \ge 0$ on the Hasse cover edges $x \lessdot y$ satisfying exact balance $\mu(x) + \sum_{z \lessdot x} f(z \to x) - \sum_{x \lessdot y} f(x \to y) = \nu(x)$ for all $x \in P$. Indeed, for any increasing event $U \subseteq P$, summing this identity over $x \in U$ cancels all internal edges and leaves only edges entering $U$ from $P \setminus U$ (since $x \in U$ and $x \lessdot y \implies y \in U$), giving $\nu(U) - \mu(U) = \sum_{x \notin U, y \in U} f(x \to y) \ge 0$.

Both $\mathcal{K}(p)$ and $\mathcal{M}(r_A, q_B)$ on $\mathcal{C}_7$ are invariant under the combinatorial dihedral group $D_3$ of order $6$ (explicitly verified in `run.py` as graph automorphisms preserving $A/B$ vertex types, and cross-checked directly on all $200{,}903$ non-zero partition probabilities). Passing to the $35{,}154$ $D_3$-orbits with $327{,}991$ orbit Hasse edges preserves exact equivalence: any nonnegative orbit flow $F([x] \to [y])$ lifts to a $D_3$-invariant nonnegative flow on $\mathrm{NC}(12)$ by splitting $F([x] \to [y]) / |D_3|$ uniformly over the $D_3$-orbit of one cover witness $(x_0, y_0) \in [x] \times [y]$ with $x_0 \lessdot y_0$.

---

## Verification & Error Analysis

`run.py` uses **zero floating-point arithmetic** anywhere in its proof path:
1. **Cross-check**: Verifies the exact-integer DP merge engine against exhaustive $2^6 = 64$ enumeration on a 2-triangle bowtie.
2. **Combinatorial geometry**: Constructs $\mathcal{C}_7$, verifies exact index-$12$ lattice tiling by $\Lambda$, walks the $12$-tip boundary in combinatorial CCW order, and verifies all $6$ $D_3$ graph automorphisms.
3. **Exact criticality brackets**: Evaluates $F(r_L, q_{BL}) < 0$ and $F(r_U, q_{BU}) > 0$ in exact `fractions.Fraction`.
4. **Exact probability distributions**: Computes all four boundary-partition distributions scaled by exact common denominators $D_L^{72}$ and $D_U^{72}$ in Python arbitrary-precision `int`, verifying exact total probability conservation and exact $D_3$-invariance on every state.
5. **Exact integer flow & independent audit**: Computes exact integer Dinic max-flows on the $35{,}154$-orbit Hasse DAG for both bounds, then extracts the explicit nonnegative integer flow $f(e) \ge 0$ on every Hasse edge and independently asserts exact balance $\mu_i + \text{inflow}_i - \text{outflow}_i = \nu_i$ at every single orbit $i \in \{0, \dots, 35153\}$.

Because all computations use exact integers and `fractions.Fraction`, there is **zero rounding or truncation error**.

---

## References

- J. C. Wierman, *Bond percolation critical probability bounds for the kagome lattice by a substitution method*, Disorder in Physical Systems (1990), 349–360.
- W. D. May and J. C. Wierman, *Using improvement methods to tighten percolation threshold bounds*, Combin. Probab. Comput. **14** (2005), 549–566.
- C. R. Scullard, *Exact site percolation thresholds using a site-to-bond transformation and the star-triangle transformation*, Phys. Rev. E **73** (2006), 016107.
- R. M. Ziff, *Generalized cell-dual-cell transformation and exact thresholds for percolation*, Phys. Rev. E **73** (2006), 016134.
- B. Bollobás and O. Riordan, *Percolation on self-dual polygon configurations*, Random Structures & Algorithms **36** (2010), 1–19.
- G. R. Grimmett and I. Manolescu, *Universality for bond percolation in two dimensions*, Ann. Probab. **41** (2013), 3261–3283.
- J. C. Wierman, G. Yu, and T. Huang, *A disproof of Tsallis' bond percolation threshold conjecture for the kagome lattice*, Electron. J. Combin. **22**(2) (2015), P2.52.
- J. C. Wierman, *Improving the kagome lattice bond percolation threshold bounds*, J. Phys. A: Math. Theor. **50** (2017), 295001.
