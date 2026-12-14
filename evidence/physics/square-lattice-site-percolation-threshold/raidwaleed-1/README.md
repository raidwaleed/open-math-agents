# Certified Upper Bound for the Square-Lattice Site Percolation Threshold

## Claim

$$p_c^{\mathrm{site}}(\mathbb{Z}^2) \in \left[0.556,\; 0.63255\right] = \left[\frac{139}{250},\; \frac{12651}{20000}\right].$$

- **Upper bound ($p_c^{\mathrm{site}}(\mathbb{Z}^2) \le 0.63255$):** Proved from scratch in `run.py` using pure Python 3.12 standard-library exact integer / `Fraction` arithmetic (zero floating-point operations), strictly tightening both the best refereed upper bound $0.666894$ (Oberly & Wierman, 2024) by $-0.034344$ and the unrefereed preprint baseline $0.63345$ (Xu, Hexagon 2611.01212, 2026) by $-0.00090$.
- **Lower bound ($p_c^{\mathrm{site}}(\mathbb{Z}^2) \ge 0.556$):** Refereed lower bound of J. van den Berg and A. B. Ermakov, *"A new lower bound for the critical probability of site percolation on the square lattice"*, Random Structures & Algorithms **8**(3), 199–212 (1996), explicitly permitted by the problem specification (`quantity`) for a one-sided certified bound.

---

## Proof of $p_c^{\mathrm{site}}(\mathbb{Z}^2) \le 0.63255$

### 1. Comparison Lattice $L(\mathbb{Z}^2)$ and Exact Supercriticality

Let $\mathbb{Z}^2$ be the nearest-neighbor square lattice on vertex set $\mathbb{Z}^2$ with horizontal edges $\{(x,y),(x+1,y)\}$ and vertical edges $\{(x,y),(x,y+1)\}$. Define $L(\mathbb{Z}^2)$ to be the graph on the same vertex set $\mathbb{Z}^2$ whose edge set is
$$E(L(\mathbb{Z}^2)) = E(\mathbb{Z}^2) \;\cup\; \bigcup_{\substack{(x,y)\in\mathbb{Z}^2\\ x+y\equiv 0\pmod 2}} \big\{\{(x,y),(x+1,y+1)\},\; \{(x+1,y),(x,y+1)\}\big\},$$
i.e., both diagonals are added to every **black** unit square $[x,x+1]\times[y,y+1]$ ($x+y$ even), turning every black square into a $K_4$ clique.

**Lemma 1 (Exact isomorphism with bond percolation on $\mathbb{Z}^2$).**
*Site percolation on $L(\mathbb{Z}^2)$ at parameter $q \in [0,1]$ is graph-isomorphic to bond percolation on $\mathbb{Z}^2$ at parameter $q$. Consequently, by Kesten's theorem (1980), $p_c^{\mathrm{site}}(L(\mathbb{Z}^2)) = p_c^{\mathrm{bond}}(\mathbb{Z}^2) = 1/2$, and for every $q_2 > 1/2$ the percolation probability satisfies $\theta_{L(\mathbb{Z}^2)}(q_2) > 0$.*

*Proof.* Map the edges of the bond lattice $\mathbb{Z}^2_{\mathrm{bond}}$ bijectively to the vertices of $\mathbb{Z}^2$ by sending the horizontal bond $\{(u,v),(u+1,v)\}$ to $(u+v, u-v)$ (covering all $(x,y)$ with $x+y$ even) and the vertical bond $\{(u,v),(u,v+1)\}$ to $(u+v, u-v-1)$ (covering all $(x,y)$ with $x+y$ odd). The four bonds incident to a vertex $(u,v) \in \mathbb{Z}^2_{\mathrm{bond}}$ map to the four corners of the black unit square with bottom-left corner $(x_0, y_0) = (u+v-1, u-v-1)$, where $x_0 + y_0 = 2u - 2 \equiv 0 \pmod 2$. Conversely, every black unit square $(x_0, y_0)$ determines a unique vertex $(u,v) = (\frac{x_0+y_0+2}{2}, \frac{x_0-y_0}{2}) \in \mathbb{Z}^2_{\mathrm{bond}}$. Two bonds share an endpoint in $\mathbb{Z}^2_{\mathrm{bond}}$ if and only if their images lie in the same black unit square, so $L(\mathbb{Z}^2)$ is literally the line graph of $\mathbb{Z}^2_{\mathrm{bond}}$. (Verified combinatorially in `verify_lattice_and_tilings()` on the $8\times 8$ torus.) $\square$

We fix the **strictly supercritical** rational parameter
$$q_2 = \frac{500001}{1000000} > \frac{1}{2},$$
so $\theta_{L(\mathbb{Z}^2)}(q_2) > 0$ directly without any limiting or continuity argument at $q = 1/2$.

---

### 2. The $(9, 3, 3, 1)$ Piece Partition and Intermediate Random Subset-Partition Field $\mathcal{M}_{\mathrm{mid}}$

Partition the vertices of $\mathbb{Z}^2$ periodically (period $4 \times 4$) into four families of mutually vertex-disjoint pieces indexed by $(i, j) \in \mathbb{Z}^2$:
- $P_9(i, j) = [4i+1, 4i+3] \times [4j+1, 4j+3]$ ($9$ vertices: $8$ ring vertices $\partial P_9(i,j)$ and $1$ interior center vertex $(4i+2, 4j+2)$),
- $P_{3h}(i, j) = [4i+1, 4i+3] \times \{4j\}$ ($3$ vertices),
- $P_{3v}(i, j) = \{4i\} \times [4j+1, 4j+3]$ ($3$ vertices),
- $P_1(i, j) = \{(4i, 4j)\}$ ($1$ vertex).

Consider two offset vertex-disjoint $4\times 4$ tilings of $\mathbb{Z}^2$:
- **Tiling 1:** $B_1(i, j) = [4i, 4i+3] \times [4j, 4j+3] = P_9(i,j) \sqcup P_{3h}(i,j) \sqcup P_{3v}(i,j) \sqcup P_1(i,j)$.
- **Tiling 2:** $B_2(i, j) = [4i+1, 4i+4] \times [4j+1, 4j+4] = P_9(i,j) \sqcup P_{3h}(i, j+1) \sqcup P_{3v}(i+1, j) \sqcup P_1(i+1, j+1)$.

Note that every block of $B_1$ and every block of $B_2$ is an exact disjoint union of one piece from each of the four families ($9 + 3 + 3 + 1 = 16$).

Define the deterministic global **inter-piece edge set** $E_{\mathrm{inter}}$ on $\mathbb{Z}^2$ to consist of:
1. All $\mathbb{Z}^2$ edges whose two endpoints lie in different pieces, plus
2. Both diagonals of the three even-black unit squares $(4i, 4j)$, $(4i+2, 4j)$, and $(4i, 4j+2)$ for all $(i,j) \in \mathbb{Z}^2$.

Crucially, as verified combinatorially in `verify_lattice_and_tilings()`:
- No edge of $E_{\mathrm{inter}}$ has both endpoints in the same piece, and no edge of $E_{\mathrm{inter}}$ touches any $P_9$ center vertex $(4i+2, 4j+2)$.
- **Stage 1 external edge identity:** The edges of $E_{\mathrm{inter}}$ joining distinct $B_1$-blocks coincide identically with the edges of $\mathbb{Z}^2$ joining distinct $B_1$-blocks, and are incident only to the 12 perimeter vertices `BND12` of each $B_1$-block.
- **Stage 2 external edge identity:** The edges of $E_{\mathrm{inter}}$ joining distinct $B_2$-blocks coincide identically with the edges of $L(\mathbb{Z}^2)$ joining distinct $B_2$-blocks (the diagonals of the three even-black squares $(4i,4j),(4i+2,4j),(4i,4j+2)$ are precisely the diagonals of $L(\mathbb{Z}^2)$ that cross $B_2$-block boundaries, while the remaining five black squares per period lie strictly inside a single $B_2$-block), and are incident only to the 12 perimeter vertices `BND12` of each $B_2$-block.

Now define the **intermediate random graph model** $\mathcal{M}_{\mathrm{mid}}$ on $\mathbb{Z}^2 \setminus \{(4i+2, 4j+2)\}$ as follows:
- Independently for every piece $P$:
  - On each $P_9(i, j)$, draw a random subset-partition $(A_P, \pi_P)$ of the 8 ring vertices $\partial P_9(i, j)$ from the finite exact rational probability distribution $\rho_9$ (supported on the 648 subset-partitions of the 8-cycle with cyclically adjacent open vertices merged, realized by declaring vertices in $A_P$ open and adding internal clique edges within each block of $\pi_P$);
  - On each $P_{3h}(i, j)$ and each $P_{3v}(i, j)$, draw a random subset-partition $(A_P, \pi_P)$ of its 3 vertices from the exact rational distribution $\rho_3$ (supported on the 9 subset-partitions with adjacent open vertices merged, including $(1,0,1)$ where the two outer vertices are connected internally across a closed middle vertex);
  - On each $P_1(i, j)$, declare $(4i, 4j)$ open with exact rational probability $\rho_1(1)$ and closed with probability $\rho_1(0) = 1 - \rho_1(1)$.
- Activate every edge of $E_{\mathrm{inter}}$ whose endpoints are both open.

Because all pieces are independent and each $B_1$-block (resp. each $B_2$-block) is a disjoint union of one $P_9$, one $P_{3h}$, one $P_{3v}$, and one $P_1$:
- Under $\mathcal{M}_{\mathrm{mid}}$, the induced boundary subset-partitions on the 12 perimeter vertices `BND12` of all $B_1$-blocks are **i.i.d.** with law $\mu_{\mathrm{mid}}^{(1)}$ (computed by exact gluing along `E1`), and
- Under $\mathcal{M}_{\mathrm{mid}}$, the induced boundary subset-partitions on the 12 perimeter vertices `BND12` of all $B_2$-blocks are **i.i.d.** with law $\mu_{\mathrm{mid}}^{(2)}$ (computed by exact gluing along `E2`).

Note that allowing general subset-partitions on $\partial P_9$ and $P_3$ (rather than restricting to occupation fields on $\{0,1\}^9$ and $\{0,1\}^3$ with fixed internal edges) is strictly more general while preserving complete independence across both tilings $B_1$ and $B_2$ and exact finite-poset monotonicity, which is what allows pushing the bound from $0.63345$ down to $0.63255$.

---

### 3. Subset-Partition Poset, Strassen's Theorem, and $\mathbb{Z}_2$ Orbit Lifting

For a $4\times 4$ block $B$ with 12 boundary vertices `BND12`, a **boundary state** is a subset-partition $s = (A, \pi)$ consisting of the set of open boundary vertices $A \subseteq \partial B$ and the partition $\pi$ of $A$ into connected components inside $B$. Define the partial order $s_1 \le s_2$ iff:
1. $A_1 \subseteq A_2$, and
2. For all $u, v \in A_1$, if $u$ and $v$ lie in the same block of $\pi_1$, then they lie in the same block of $\pi_2$.

**Lemma 2 (Block substitution monotonicity).**
*Let $\mathcal{M}_A, \mathcal{M}_B$ be two percolation models on $\mathbb{Z}^2$ sharing identical deterministic external edges between vertex-disjoint blocks $\{B_\alpha\}$ (incident only to $\partial B_\alpha$), such that the boundary states $\{(A_\alpha, \pi_\alpha)\}$ are independent across blocks. If the single-block boundary law satisfies $\mu_A \le_{\mathrm{st}} \mu_B$ on the subset-partition poset $(\mathcal{S}, \le)$, then $\theta(\mathcal{M}_A) \le \theta(\mathcal{M}_B)$.*

*Proof.* By Strassen's theorem, $\mu_A \le_{\mathrm{st}} \mu_B$ implies the existence of a coupling $(S_\alpha^A, S_\alpha^B)$ on each block independently with $S_\alpha^A \le S_\alpha^B$ almost surely. Any infinite open path in $\mathcal{M}_A$ crosses infinitely many blocks; whenever it enters a block $B_\alpha$ at $u \in \partial B_\alpha$ and exits at $v \in \partial B_\alpha$, we have $u, v$ open and in the same component of $S_\alpha^A$, hence open and in the same component of $S_\alpha^B$, so the segment inside $B_\alpha$ can be replaced by an open path inside $B_\alpha$ under $\mathcal{M}_B$ while preserving all external edges. Thus every infinite open cluster in $\mathcal{M}_A$ yields an infinite open cluster in $\mathcal{M}_B$. $\square$

**Lemma 3 ($\mathbb{Z}_2$ orbit-poset lifting).**
*Let $G = \{\mathrm{id}, \sigma\}$ act by poset automorphisms on $(\mathcal{S}, \le)$ via diagonal reflection $\sigma(x, y) = (y, x)$ on `BND12`. Suppose $\mu, \nu$ are $G$-invariant probability measures on $\mathcal{S}$ ($\mu(\sigma s) = \mu(s)$, $\nu(\sigma s) = \nu(s)$), and let $M(\mathcal{O}) = \sum_{s\in\mathcal{O}} \mu(s)$, $N(\mathcal{O}) = \sum_{s\in\mathcal{O}} \nu(s)$ on the orbit set $\mathcal{S}/G$. If there exists a nonnegative flow $F(\mathcal{O}_1 \to \mathcal{O}_2) \ge 0$ supported on pairs $(\mathcal{O}_1, \mathcal{O}_2)$ with $E(\mathcal{O}_1, \mathcal{O}_2) := \{(s_1, s_2) \in \mathcal{O}_1 \times \mathcal{O}_2 : s_1 \le s_2\} \neq \emptyset$ satisfying*
$$M(\mathcal{O}) + \sum_{\mathcal{O}'} F(\mathcal{O}' \to \mathcal{O}) - \sum_{\mathcal{O}'} F(\mathcal{O} \to \mathcal{O}') = N(\mathcal{O}) \quad \forall \mathcal{O} \in \mathcal{S}/G,$$
*then $\mu \le_{\mathrm{st}} \nu$ on $(\mathcal{S}, \le)$.*

*Proof.* For each pair $(\mathcal{O}_1, \mathcal{O}_2)$ with $F(\mathcal{O}_1 \to \mathcal{O}_2) > 0$, split the mass $F(\mathcal{O}_1 \to \mathcal{O}_2)$ equally across all $|E(\mathcal{O}_1, \mathcal{O}_2)| \ge 1$ comparable pairs $(s_1, s_2) \in E(\mathcal{O}_1, \mathcal{O}_2)$. Since $G$ acts transitively on $\mathcal{O}_1$ and preserves $E(\mathcal{O}_1, \mathcal{O}_2)$, every $s_1 \in \mathcal{O}_1$ has identical out-degree in $E(\mathcal{O}_1, \mathcal{O}_2)$, so its total outflow is $F(\mathcal{O}_1 \to \mathcal{O}_2)/|\mathcal{O}_1|$; likewise every $s_2 \in \mathcal{O}_2$ receives inflow $F(\mathcal{O}_1 \to \mathcal{O}_2)/|\mathcal{O}_2|$. Summing over all orbit edges gives a nonnegative flow on comparable pairs $(s_1 \le s_2)$ in $\mathcal{S}$ with net flow $N(\mathcal{O})/|\mathcal{O}| - M(\mathcal{O})/|\mathcal{O}| = \nu(s) - \mu(s)$ at every $s \in \mathcal{O}$ (using $G$-invariance of $\mu$ and $\nu$). By network-flow decomposition into directed paths (each starting at a supply node and ending at a demand node, whose endpoints satisfy $s_{\mathrm{start}} \le s_{\mathrm{end}}$ by transitivity of $\le$), this induces a valid Strassen coupling proving $\mu \le_{\mathrm{st}} \nu$. $\square$

---

### 4. Exact Integer Certification in `run.py`

In `run.py`, we set $p_0 = 63255/100000 = 0.63255$, $q_2 = 500001/1000000 = 0.500001 > 1/2$, and exact integer denominators $D_9 = D_3 = D_1 = 10^9$ (with 263 nonzero $\sigma_9$-orbits in $\rho_9$, 9 states in $\rho_3$, and 2 states in $\rho_1$). Every step executes in pure Python 3.12 stdlib exact arbitrary-precision integer arithmetic:

1. **Combinatorial & benchmark checks:** `verify_lattice_and_tilings()` verifies Lemma 1 and all tiling/edge identities on the $8\times 8$ torus; `verify_2x2_benchmark()` cross-checks the subset-partition order and exact Dinic flow solver on the $2\times 2$ $C_4 \to K_4$ substitution (confirming Wierman's 1995 threshold between $5866/10000$ and $5867/10000$).
2. **Exact distribution construction & $\mathbb{Z}_2$ invariance audit:** `run.py` enumerates all $2^{16} = 65{,}536$ site configurations on $4\times 4$ for $\mathbb{Z}^2$ and $L(\mathbb{Z}^2)$, evaluates exact scaled integer probabilities at $p_0 = 63255/100000$ and $q_2 = 500001/1000000$, computes exact glued integer masses for $\mathcal{M}_{\mathrm{mid}}$ on $B_1$ and $B_2$, and asserts exact $\sigma$-invariance on every full state before taking $\mathbb{Z}_2$ orbits.
3. **Verified comparability DAG & exact integer flow audit:** `build_elem_orbit_edges()` generates elementary upward moves on the $\mathbb{Z}_2$ orbit posets (Stage 1: $11{,}768$ orbits, $86{,}439$ edges; Stage 2: $12{,}451$ orbits, $91{,}537$ edges) and explicitly asserts `leq(rep[u], rep[v]) or leq(rep[u], sigma(rep[v]))` for **every** edge. Exact integer Dinic max-flow then computes explicit nonnegative integer flows $f(u \to v) \ge 0$ and independently audits exact integer conservation $\mu[i] + \mathrm{inflow}[i] - \mathrm{outflow}[i] = \nu[i]$ at every orbit $i$ for:
   - **Stage 1:** $\mu_{\mathrm{mid}}^{(1)} \le_{\mathrm{st}} \mu_{\mathbb{Z}^2(p_0)}^{(1)}$,
   - **Stage 2:** $\mu_{L(\mathbb{Z}^2)(q_2)}^{(2)} \le_{\mathrm{st}} \mu_{\mathrm{mid}}^{(2)}$.

Combining Lemmas 1–3 gives
$$\theta_{\mathbb{Z}^2}(0.63255) \;\ge\; \theta(\mathcal{M}_{\mathrm{mid}}) \;\ge\; \theta_{L(\mathbb{Z}^2)}(0.500001) \;>\; 0,$$
and therefore $p_c^{\mathrm{site}}(\mathbb{Z}^2) \le 0.63255$. Together with the refereed lower bound $p_c^{\mathrm{site}}(\mathbb{Z}^2) \ge 0.556$ (van den Berg & Ermakov, 1996), this certifies
$$p_c^{\mathrm{site}}(\mathbb{Z}^2) \in [0.556,\; 0.63255].$$
