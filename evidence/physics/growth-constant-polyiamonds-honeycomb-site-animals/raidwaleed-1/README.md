# Certified Rigorous Enclosure $[2.96205,\, 3.1610]$ for the Polyiamond (Honeycomb Site-Animal) Growth Constant $\lambda_T$

## Summary of Result

We prove from first principles the rigorous two-sided enclosure
$$
\lambda_T \in \left[\frac{59241}{20000},\; \frac{3161}{1000}\right] = [2.96205,\; 3.1610]
$$
(width $0.19895$) for the growth constant $\lambda_T = \lim_{n \to \infty} T(n)^{1/n}$ of fixed polyiamonds (connected site animals on the honeycomb lattice $\mathbb{H}$, OEIS A001420: $T(1..8) = 2, 3, 6, 14, 36, 94, 250, 675$).

- **Lower bound ($\lambda_T \ge 2.96205$):** Proved via the half-frontier twisted cylinder $C_{12}^{\mathrm{tw}} = \mathbb{H} / \mathbb{Z}(12, -1)$ ($N = 1{,}378{,}199$ active states). An elementary covering-map spanning-tree lift proves $Z_W(n) \le n\,T(n)$ for all $n \ge 1$, and an exact `int64` floor-division Collatz–Wielandt inequality $M_{12}(20000/59241)\,V \ge V$ ($V \in [1, 10^{15}]^N$, unconditional overflow guard $< 2^{52} \ll 2^{63}$) combined with verified reverse reachability to termination in $\le 22$ steps certifies $\lambda_T \ge 59241/20000 = 2.96205$ with zero floating-point trust.
- **Upper bound ($\lambda_T \le 3.1610$):** Proved via a closed finite system of $M = 34{,}581$ exact/monotone multi-site frontier-splitting convolutional recurrences ($T = 209{,}597$ polynomial terms, $\max p = 5$, $\max d = 2$) on $\mathbb{H}$ using five elementary reduction rules (exact vertex expansion, exact enclosed-pocket filling inside a graph-distance-$13$ bitboard, $0$- and $1$-unknown elimination, symmetric shortest-path Voronoi frontier splitting, and union-of-balls dead-cell truncation modulo $D_6$ and translations). Certification checks $P_s(1000/3161,\, Y/10^{11}) \le Y_s/10^{11}$ for all $M$ states in 100% exact Python arbitrary-precision integer arithmetic.
- **Comparison against benchmarks:** Strictly improves both endpoints of the published literature interval $[2.8578,\, 3.6107186\dots]$ (Bui 2023; Barequet–Rote–Shalah 2019 / Bui 2025) by $+0.10425$ on the lower bound and $-0.44972$ on the upper bound ($3.784\times$ narrower), and narrows the previous `raidwaleed-1` interval $[2.85,\, 3.333]$ by $2.428\times$.

---

## Part 1: Rigorous Lower Bound ($\lambda_T \ge 2.96205$)

### 1.1 Honeycomb Lattice and Half-Frontier Twisted Cylinder $C_W^{\mathrm{tw}}$

Represent the honeycomb lattice $\mathbb{H}$ by bipartite unit cells $(i, j) \in \mathbb{Z}^2$, each containing two vertices $A(i, j)$ (Up) and $B(i, j)$ (Down), with adjacency
$$
A(i, j) \sim B(i, j),\quad B(i - 1, j),\quad B(i, j - 1),
$$
and symmetrically $B(i, j) \sim A(i, j),\, A(i + 1, j),\, A(i, j + 1)$.

For any integer $W \ge 2$, define the twisted-cylinder quotient $C_W^{\mathrm{tw}} := \mathbb{H} / \mathbb{Z}(W, -1)$ via the projection $\pi(A(i, j)) = A_{i + Wj}$ and $\pi(B(i, j)) = B_{i + Wj}$. Its vertex set is $\{A_k, B_k : k \in \mathbb{Z}\}$ and each $A_k$ has neighbors
$$
A_k \sim B_k,\quad B_{k - 1},\quad B_{k - W}.
$$
Because $0, 1, W$ are pairwise distinct for $W \ge 2$, the three neighbors of every vertex map bijectively to three distinct vertices in $C_W^{\mathrm{tw}}$; hence $\pi : \mathbb{H} \to C_W^{\mathrm{tw}}$ is a simple-graph covering map.

### 1.2 Theorem 1 (Covering-Map Spanning-Tree Lifting)

Let $Z_W(n)$ denote the number of finite connected site animals of size $n$ on $C_W^{\mathrm{tw}}$ modulo cell shift $k \mapsto k + 1$. Then for every $W \ge 2$ and every $n \ge 1$,
$$
Z_W(n) \le n\,T(n), \qquad \text{and hence} \qquad \limsup_{n \to \infty} Z_W(n)^{1/n} \le \lim_{n \to \infty} (n\,T(n))^{1/n} = \lambda_T.
$$

*Proof.* Represent each translation class $[Y]$ on $C_W^{\mathrm{tw}}$ by its unique member $Y$ whose minimum occupied cell index is $k_{\min}(Y) = 0$. Then $Y$ contains at least one of $A_0$ or $B_0$. Set the root $o_C := A_0$ if $A_0 \in Y$ (with lift $o := A(0, 0)$) and $o_C := B_0$ otherwise (with lift $o := B(0, 0)$). Choose any spanning tree $\tau$ of the induced subgraph $C_W^{\mathrm{tw}}[Y]$ rooted at $o_C$.

Because $\pi : \mathbb{H} \to C_W^{\mathrm{tw}}$ is a covering map and $\tau$ is a tree, $\tau$ lifts uniquely to a map $\phi : V(\tau) \to V(\mathbb{H})$ with $\phi(o_C) = o$ such that $(\phi(x), \phi(x')) \in E(\mathbb{H})$ for every edge $(x, x') \in E(\tau)$ and $\pi(\phi(x)) = x$ for every $x \in Y$. Set $\tilde{Y} := \phi(Y) \subset V(\mathbb{H})$.
1. *No overlap:* If $\phi(x_1) = \phi(x_2)$, applying $\pi$ gives $x_1 = \pi(\phi(x_1)) = \pi(\phi(x_2)) = x_2$; hence $|\tilde{Y}| = |Y| = n$.
2. *Connectivity:* $\phi(\tau)$ is a spanning tree of $\mathbb{H}[\tilde{Y}]$, so $\tilde{Y}$ is a connected site animal of size $n$ in $\mathbb{H}$ containing $o \in \{A(0, 0), B(0, 0)\}$.
3. *Injectivity:* Since $\pi(\tilde{Y}) = \pi(\phi(Y)) = Y$, the map $Y \mapsto \tilde{Y}$ has $\pi$ as a left inverse and is therefore injective.

Every fixed $n$-polyiamond $P$ on $\mathbb{H}$ has $|P \cap A|$ translates containing $A(0, 0)$ and $|P \cap B|$ translates containing $B(0, 0)$, totaling $|P| = n$ rooted translates. Thus the number of connected $n$-animals in $\mathbb{H}$ containing $A(0, 0)$ or $B(0, 0)$ is at most $n\,T(n)$, yielding $Z_W(n) \le n\,T(n)$. Taking $n$-th roots and letting $n \to \infty$ gives $\limsup_{n\to\infty} Z_W(n)^{1/n} \le \lambda_T$. $\square$

### 1.3 Half-Frontier Transfer Matrix and Exact `int64` Collatz–Wielandt Certification

Because all three neighbors of $A_k$ are $B_k, B_{k-1}, B_{k-W}$, $A_k$ never connects to any future cell $k' > k$. Consequently, advancing from cell $k - 1$ to cell $k$ requires storing only the $W$ most recent $B$-sites $(B_{k-W}, \dots, B_{k-1})$ together with the canonical connectivity partition of their occupied slots (represented as 4-bit labels in a `uint64`). At step $k$, choosing $(b, a) \in \{0, 1\}^2$ for $(B_k, A_k)$ carries weight $z^{a + b}$, merges whichever of $\{B_{k-W}, B_{k-1}, B_k\}$ are occupied if $a = 1$, and checks whether the retiring slot $B_{k-W}$ leaves a disconnected component behind (invalid), closes the sole remaining component (`DONE`), or continues to an active frontier state. Every animal with $k_{\min} = 0$ and size $n \ge 2$ must occupy $B_0$ (since $A_0$'s neighbors are $B_0, B_{-1}, B_{-W}$), so it enters the transfer matrix $M_W(z)$ at the single-site state $s_{\mathrm{start}}$ representing $B_0$ occupied alone.

Let $M_W(z)$ be the $N \times N$ nonnegative transfer matrix on the $N$ reachable active states ($N = 1{,}378{,}199$ at $W = 12$). Suppose that at $z = p/q \in (0, 1)$:
1. There exists a strictly positive integer vector $V \in \mathbb{Z}_{>0}^N$ satisfying $M_W(z)\,V \ge V$ entrywise;
2. Every active state $s \in \{0, \dots, N-1\}$ can reach `DONE` in at most $L_{\max}$ cell steps (verified explicitly by reverse BFS in `run.py`: $L_{\max} = 22$ for $W = 12$).

Then by induction $M_W(z)^k V \ge V$ for all $k \ge 0$, so for every $k \ge 0$,
$$
\sum_{s'=0}^{N-1} \bigl(M_W(z)^k\bigr)_{s_{\mathrm{start}}, s'} \;\ge\; \frac{V_{s_{\mathrm{start}}}}{V_{\max}} > 0.
$$
Appending to each $k$-step walk from $s_{\mathrm{start}}$ to $s'$ a fixed shortest closing path of length $\ell(s') \in \{1, \dots, L_{\max}\}$ (which adds at most $2 L_{\max}$ sites, contributing weight $\ge z^{2 L_{\max}}$) produces a valid closed animal of cell span $k + \ell(s')$. For any fixed closed animal of span $S$, at most $L_{\max}$ values of $k \in [S - L_{\max}, S - 1]$ can produce it. Hence
$$
\sum_{n=1}^{\infty} Z_W(n)\, z^n \;\ge\; \frac{z \cdot z^{2 L_{\max}}}{L_{\max}} \sum_{k=0}^{\infty} \frac{V_{s_{\mathrm{start}}}}{V_{\max}} \;=\; +\infty,
$$
which forces $\limsup_{n\to\infty} Z_W(n)^{1/n} \ge 1/z = q/p$ (requiring no irreducibility assumption).

**Exact `int64` arithmetic with zero overflow:** `run.py` uses float64 power iteration only as an untrusted oracle to propose $V \in \{1, \dots, 10^{15}\}^N$ at $p/q = 20000/59241$. For any $a \in \{0, \dots, 10^{15}\}$ and $0 < p < q \le 10^6$, writing $a = q\lfloor a/q \rfloor + (a \bmod q)$ yields the exact floor identity
$$
\mathrm{mul\_div\_floor}(a, p, q) := \lfloor a/q \rfloor p + \lfloor ((a \bmod q)\,p)/q \rfloor = \lfloor ap/q \rfloor \le \frac{p}{q} a,
$$
and applying it twice gives $\lfloor \frac{p}{q}\lfloor \frac{pa}{q}\rfloor\rfloor \le \frac{p^2}{q^2}a$. Every intermediate value satisfies $(a//q)\cdot p \le 10^{15}$, $(a \bmod q)\cdot p < 10^{12}$, and the sum of four terms is $\le 4\times 10^{15} < 2^{52} \ll 2^{63} - 1$, making `int64` overflow impossible. `run.py` verifies `lhs >= V` on all $1{,}378{,}199$ states with zero failures, certifying $\lambda_T \ge 59241/20000 = 2.96205$.

---

## Part 2: Rigorous Upper Bound ($\lambda_T \le 3.1610$)

### 2.1 Embedding, Lexicographic Rooting, and Configuration Families

Embed $\mathbb{H}$ in $\mathbb{Z}^2$ via $A(i, j) \mapsto (3i, 3j)$ and $B(i, j) \mapsto (3i+1, 3j+1)$, with Euclidean squared norm $\|(a, b)\|^2 = a^2 + ab + b^2$ (every honeycomb edge has squared length $3$). Order vertices lexicographically by $(b, a)$. Every fixed $n$-polyiamond $P \subset \mathbb{H}$ has a unique lexicographically minimum vertex $v_{\min}(P)$:
- If $v_{\min}(P) = A(i_0, j_0)$ (Up), translating by $(-3i_0, -3j_0)$ places $v_{\min}$ at $(0, 0)$ with $P$ disjoint from $H_{\mathrm{up}}^- := \{(a, b) : b < 0 \text{ or } (b = 0,\, a < 0)\}$.
- If $v_{\min}(P) = B(i_0, j_0)$ (Down), translating by $(-3i_0, -3j_0)$ places $v_{\min}$ at $(1, 1)$, and applying the honeycomb automorphism $\iota(a', b') = (1 - a', 1 - b')$ (which swaps Up $\leftrightarrow$ Down and maps $(1, 1) \mapsto (0, 0)$) sends $P$ to a connected $n$-animal containing $(0, 0)$ and disjoint from $H_{\mathrm{dn}}^- := \{(a, b) : b > 0 \text{ or } (b = 0,\, a > 0)\}$.

For any finite disjoint subsets $Q, D \subset V(\mathbb{H})$ (active frontier $Q$ and known-dead vertices $D$) and integer $n \ge 0$, define
$$
\mathcal{F}(Q, D; n) := \bigl\{\, R \subset V(\mathbb{H}) \setminus D : |R| = n,\; Q \subseteq R,\; \text{every connected component of } \mathbb{H}[R] \text{ intersects } Q \,\bigr\},
$$
and $f(Q, D; n) := |\mathcal{F}(Q, D; n)|$ (with $f(\emptyset, D; 0) = 1$ and $f(\emptyset, D; n) = 0$ for $n \ge 1$). For any finite $D_{0,\mathrm{up}} \subseteq H_{\mathrm{up}}^-$ and $D_{0,\mathrm{dn}} \subseteq H_{\mathrm{dn}}^-$,
$$
T(n) \le f\bigl(\{(0, 0)\}, D_{0,\mathrm{up}}; n\bigr) + f\bigl(\{(0, 0)\}, D_{0,\mathrm{dn}}; n\bigr) \qquad \forall n \ge 1.
$$

### 2.2 Theorem 2 (Five Exact / Monotone Reduction Rules)

Write $N(S)$ for the 3-neighbor set of $S$ in $\mathbb{H}$. Every transition of the finite automaton is constructed solely from the following five rules:

1. **Rule 1 (Exact Vertex Expansion):** For any $v \in Q$ with unknown neighbors $U := N(\{v\}) \setminus (Q \cup D)$, removing $v$ gives a bijection
   $$
   \mathcal{F}(Q, D; n) \;\xrightarrow{\;\sim\;}\; \bigsqcup_{S \subseteq U} \mathcal{F}\bigl((Q \setminus \{v\}) \cup S,\; D \cup \{v\} \cup (U \setminus S);\; n - 1\bigr),
   $$
   so $f(Q, D; n) = \sum_{S \subseteq U} f((Q \setminus \{v\}) \cup S,\, D \cup \{v\} \cup (U \setminus S);\, n - 1)$.
2. **Rule 2 (Exact Enclosed-Pocket Filling):** Let $B \subset V(\mathbb{H})$ be the graph-distance-$\le 13$ ball around $(0, 0)$ ($|B| = 274$ vertices) with boundary $\partial B$ (vertices having a neighbor outside $B$). Whenever $Q \cup D \subseteq B \setminus \partial B$ (asserted at runtime on every call), let $\mathrm{Reach} \subseteq B \setminus D$ be the set of vertices reachable from $Q \cup \partial B$ in $\mathbb{H}[B \setminus D]$. Any $u \in B \setminus (D \cup \mathrm{Reach})$ lies in a finite component of $\mathbb{H} \setminus D$ disjoint from $Q$, so $u \notin R$ for all $R \in \mathcal{F}(Q, D; n)$, giving
   $$
   f(Q, D; n) = f\bigl(Q,\; D \cup (B \setminus \mathrm{Reach});\; n\bigr).
   $$
3. **Rule 3 (Exact $0$-Unknown and $1$-Unknown Elimination):** Repeated special cases of Rule 1: vertices $w \in Q$ with $|U(w)| = 0$ are moved immediately to $D$ (incrementing the $z$-exponent by $1$); vertices with $|U(w)| = 1$ are expanded up to bounded depth (`pre_u = 2` before canonicalization, `post_u = 1` before splitting).
4. **Rule 4 (Symmetric Shortest-Path Voronoi Frontier-Splitting Inequality):** For any partition $Q = Q_1 \sqcup Q_2$ into non-empty subsets, define
   $$
   D_1 := D \cup Q_2 \cup \bigl(N(Q_2) \setminus (Q_1 \cup N(Q_1) \cup Q_2)\bigr), \qquad
   D_2 := D \cup Q_1 \cup \bigl(N(Q_1) \setminus Q_2\bigr).
   $$
   Then for all $n \ge 1$,
   $$
   f(Q, D; n) \le \sum_{n_1 + n_2 = n} f(Q_1, D_1; n_1)\, f(Q_2, D_2; n_2).
   $$
   *Proof.* Given $R \in \mathcal{F}(Q, D; n)$, partition $R = R_1 \sqcup R_2$ via graph distance inside $\mathbb{H}[R]$:
   $$
   R_1 := \{x \in R : \operatorname{dist}_R(x, Q_1) \le \operatorname{dist}_R(x, Q_2)\}, \qquad
   R_2 := \{x \in R : \operatorname{dist}_R(x, Q_2) < \operatorname{dist}_R(x, Q_1)\}.
   $$
   The map $R \mapsto (R_1, R_2)$ is injective (since $R = R_1 \cup R_2$), satisfies $Q_i \subseteq R_i$ and $|R_1| + |R_2| = n$, preserves component connectivity to $Q_i$ along shortest paths in $R$, and avoids $D_1$ in $R_1$ (any $x \in R \cap N(Q_2) \setminus (Q_1 \cup N(Q_1) \cup Q_2)$ has $\operatorname{dist}_R(x, Q_2) = 1 < 2 \le \operatorname{dist}_R(x, Q_1)$, so $x \in R_2$) and $D_2$ in $R_2$ (any $x \in R \cap N(Q_1) \setminus Q_2$ has $\operatorname{dist}_R(x, Q_1) = 1 \le \operatorname{dist}_R(x, Q_2)$, so $x \in R_1$). $\square$
5. **Rule 5 (Monotonicity under Dead-Cell Truncation & $D_6$/Translation Invariance):** For any subset $D' \subseteq D$ and any honeycomb lattice automorphism $g$, $f(Q, D; n) \le f(Q, D'; n) = f(g(Q), g(D'); n)$. We apply union-of-balls truncation $D' = \{d \in D : \min_{q \in Q} \|d - q\|^2 \le r_D(|Q|)\}$ with $r_D = (81, 57, 48, 36)$ and frontier diameter caps $\mathrm{diam}^2(Q) \le (0, 48, 48, 36)$ for $|Q| = 1, 2, 3, 4$, canonicalized modulo translations and all 12 symmetries of $D_6$ (anchoring each $q \in Q$ at $(0, 0)$ via $p \mapsto \pm g(p - q)$ for $g \in D_3$, with sign $+1$ for Up and $-1$ for Down).

### 2.3 Closed Finite System and Exact Integer Supersolution Theorem

Breadth-first closure from the two initial states $(s_{\mathrm{up}}, s_{\mathrm{dn}})$ terminates in a finite system of $M = 34{,}581$ states and $T = 209{,}597$ polynomial terms
$$
Y_s(z) = P_s(z, Y(z)) = \sum_{(p, (c_1, \dots, c_d)) \in \mathrm{trans}[s]} z^p \prod_{j=1}^d Y_{c_j}(z), \qquad s = 0, \dots, M - 1,
$$
with every term having $p \in \{1, \dots, 5\}$ and $d \in \{0, 1, 2\}$. Strong induction on $n$ via Rules 1–5 gives $f(Q_s, D_s; n) \le [z^n] Y_s(z)$ for all $s$ and all $n \ge 1$.

**Supersolution Theorem:** If $z = z_{\mathrm{num}}/z_{\mathrm{den}} \in \mathbb{Q}_{>0}$ and $y \in \mathbb{Q}_{>0}^M$ satisfy $P_s(z, y) \le y_s$ for all $s$, then every Picard iterate $Y^{(k+1)}(z) = P(z, Y^{(k)}(z))$ starting from $Y^{(0)} = 0$ satisfies $Y^{(k)}_s(z) \le y_s$ by nonnegativity of coefficients. Since every term carries $z^p$ with $p \ge 1$, $Y^{(N)}_s(z)$ agrees with the formal power series $Y_s(z)$ through degree $N$, so
$$
\sum_{n=1}^{N} T(n)\,z^n \;\le\; \sum_{n=1}^{N} \bigl([z^n]Y_{s_{\mathrm{up}}} + [z^n]Y_{s_{\mathrm{dn}}}\bigr)\,z^n \;\le\; y_{s_{\mathrm{up}}} + y_{s_{\mathrm{dn}}} \qquad \forall N \ge 1,
$$
implying $T(n) \le (y_{s_{\mathrm{up}}} + y_{s_{\mathrm{dn}}})\,z^{-n}$ for all $n \ge 1$ and hence $\lambda_T \le 1/z = z_{\mathrm{den}}/z_{\mathrm{num}}$.

`run.py` uses float64 Picard iteration at $z_{\mathrm{solve}} = z(1 + 10^{-5})$ only as an untrusted oracle to produce integer numerators $Y_s \in \mathbb{Z}_{>0}$ at denominator $D = 10^{11}$, then clears denominators by $z_{\mathrm{den}}^{p_{\max}} D^{d_{\max}}$ and verifies the exact Python arbitrary-precision integer inequality for all $34{,}581$ states at $z = 1000/3161$, certifying $\lambda_T \le 3.1610$.

---

## Independent Verification & Self-Checks

1. **Internal Exact Runtime Assertions (`run.py`):**
   - *LB OEIS A001420 check:* Builds $C_7^{\mathrm{tw}}$ ($1{,}832$ states) and verifies exact integer animal counts $Z_7(1..7) = [2, 3, 6, 14, 36, 94, 250] = T(1..7)$.
   - *LB reverse reachability & overflow guards:* Proves all $1{,}378{,}199$ active states of $C_{12}^{\mathrm{tw}}$ reach `DONE` in $\le 22$ steps, checks $1 \le V_{\min} \le V_{\max} \le 10^{15}$ and $0 < p < q \le 10^6$, and verifies exact `int64` Collatz–Wielandt with zero failures.
   - *UB bitboard & structural assertions:* Verifies the 6-bit-shift `dilate` operator against the exact adjacency list on all $274$ vertices, asserts zero boundary contact `((Q | D) & BDRY_MASK) == 0` on every `reduce` and `fill_pockets` call, asserts $(Q_1 \cap D_1) = (Q_2 \cap D_2) = \emptyset$ on every Voronoi split, and verifies $p \ge 1$ and valid child indices across all $209{,}597$ terms.
   - *UB OEIS A001420 domination check:* Computes exact formal power-series coefficients $c_{\mathrm{up}}(1..8) + c_{\mathrm{dn}}(1..8) = [2, 3, 6, 14, 36, 94, 250, 676]$, matching $T(1..7)$ identically and dominating $T(8) = 675$ by $1$.
2. **Offline Brute-Force Injectivity Audit:** Independently enumerated all fixed polyiamonds for $n = 1..8$ ($1{,}080$ total) and all twisted-cylinder animals on $C_5^{\mathrm{tw}}$ for $n = 1..7$ ($405$ total), confirming 100% injectivity of the spanning-tree covering lift (zero self-overlaps, exact left inverse $\pi$) and 100% validity of lexicographic rooting and Rule 4 Voronoi splitting on every animal.

## Reproducibility

Pure Python 3.12 stdlib + NumPy (`OPENBLAS_NUM_THREADS=1` set before importing `numpy`, zero `mpmath`/`scipy`):
```bash
python3 -I run.py
```
Runtime: ~25 s CPU (~46 s wall on shared host), peak RSS ~354 MiB (< 460 MiB peak footprint), total submission size ~49 KB, final stdout line:
```json
{"interval": ["2.96205", "3.1610"]}
```
