# Certified Enclosure for the 3D Polycube (Cubic Lattice Animal) Growth Constant $\lambda_3$

## Result

`run.py` rigorously certifies the closed rational enclosure

$$7.066 \;\le\; \lambda_3 \;\le\; 8.878, \qquad \text{width} = 1.812,$$

for the growth constant $\lambda_3 = \lim_{n \to \infty} A_3(n)^{1/n}$ of fixed 3D polycubes (site lattice animals on $\mathbb{Z}^3$).

Both bounds are certified with **zero floating-point trust**: floating-point iterations are used solely to construct candidate witness vectors, and every inequality required by the proof is verified in exact Python `Fraction` arithmetic, overflow-checked exact `int64` floor arithmetic, or exact arbitrary-precision Python `int` ceiling arithmetic.

---

## 1. Lower Bound: $\lambda_3 \ge 7.066$

### 1.1 Unconfined $4\times 4$ Core + 2D L-Collar with Cross-Slice Overhang Attachment + Outer 1D Rays

Fix $W = H = 4$ and collar depth $D = 3$. We construct an explicit subfamily $\mathcal{F}$ of fixed 3D polycubes $P \subset \mathbb{Z}^3$ (translated so $\min_{(x,y,z)\in P} x = 0$ and $\min_{(0,y,z)\in P} y = \min_{(0,y,z)\in P} z = 0$) as follows.

For each integer $x \in \{0, 1, \dots, L-1\}$, let $S_x = \{(y, z) \in \mathbb{Z}^2 : (x, y, z) \in P\}$ be the $x$-th slice (nonempty), and define its canonical anchor

$$y_x = \min_{(y, z) \in S_x} y, \qquad z_x = \min_{(y, z) \in S_x} z.$$

Relative to $(y_x, z_x)$, decompose $S_x = C_x \sqcup E_x$ where:

1. **Core $C_x$:** $C_x = S_x \cap \big([y_x, y_x + 3] \times [z_x, z_x + 3]\big)$ is nonempty, satisfies $\min y(C_x) = y_x$ and $\min z(C_x) = z_x$, and the union of cores $\bigcup_{x=0}^{L-1} (\{x\} \times C_x)$ is connected in $\mathbb{Z}^3$. Across each consecutive pair $(x-1, x)$ with relative shift $(dy, dz) = (y_x - y_{x-1}, z_x - z_{x-1})$, every connected component of the core prefix $\bigcup_{t \le x-1} (\{t\} \times C_t)$ retains at least one cell inside $[y_x, y_x+3] \times [z_x, z_x+3]$, and no component is lost during the 16 site-by-site updates of $C_x$.
2. **Exterior $E_x$ with cross-slice overhang attachment:** Relative to $(y_x, z_x)$, $E_x = E_x^{(L)} \sqcup E_x^{(R)} \sqcup E_x^{(T)}$ lies in three pairwise disjoint regions of $\{y \ge 0, z \ge 0\} \setminus [0, 3]^2$:
   - **L-collar $E_x^{(L)} \subseteq L(4, 4, 3) = ([0, 6] \times [0, 6]) \setminus ([0, 3] \times [0, 3])$:** every 2D connected component of $E_x^{(L)}$ contains at least one **seeded cell** $u \in L(4, 4, 3)$, where $u$ is seeded if either:
     1. $u$ is adjacent in $\mathbb{Z}^2$ to an occupied rim cell of $C_x$ (the 7 rim cells $\{(3,0),(3,1),(3,2),(3,3),(2,3),(1,3),(0,3)\}$, touching the 8 inner-ring cells $I = \{(4,0),(4,1),(4,2),(4,3),(3,4),(2,4),(1,4),(0,4)\}$), **or**
     2. $x \ge 1$ and $(x - 1, y_x + u_y, z_x + u_z) \in \{x-1\} \times C_{x-1}$, i.e., $u$ lies directly in $+x$ front of an overhanging cell of the previous slice's core $C_{x-1}$ inside $L(4, 4, 3)$.
   - **Horizontal outer rays $E_x^{(R)} \subseteq \{y \ge 7,\; 0 \le z \le 6\}$:** for each $z \in \{0, \dots, 6\}$, if $(6, z) \in E_x^{(L)}$ then we attach an independent contiguous horizontal ray $\{(y', z) : 7 \le y' < 7 + k_z\}$ of length $k_z \ge 0$; otherwise no cells are placed in row $z$ for $y \ge 7$.
   - **Vertical outer rays $E_x^{(T)} \subseteq \{0 \le y \le 6,\; z \ge 7\}$:** for each $y \in \{0, \dots, 6\}$, if $(y, 6) \in E_x^{(L)}$ then we attach an independent contiguous vertical ray $\{(y, z') : 7 \le z' < 7 + \ell_y\}$ of length $\ell_y \ge 0$; otherwise no cells are placed in column $y$ for $z \ge 7$.

**Proof of Connectivity and Injectivity.**
- *Connectivity:* Every cell of $E_x^{(R)}$ and $E_x^{(T)}$ connects monotonically to an occupied outer cell of $E_x^{(L)}$. Every 2D connected component of $E_x^{(L)}$ contains a seeded cell adjacent in $\mathbb{Z}^3$ either to $C_x$ (in slice $x$) or to $C_{x-1}$ (in slice $x-1$). Because $\bigcup_{x=0}^{L-1} (\{x\} \times C_x)$ is connected in $\mathbb{Z}^3$, every cell of $P$ is connected to the core union, so $P$ is connected in $\mathbb{Z}^3$.
- *Injectivity (zero double counting):* Every cell of $E_x$ satisfies $y \ge y_x$ and $z \ge z_x$, so $\min y(S_x) = y_x$ and $\min z(S_x) = z_x$ are uniquely recovered from $P$. Because $[0, 3]^2$, $L(4,4,3)$, $\{y \ge 7, 0 \le z \le 6\}$, and $\{0 \le y \le 6, z \ge 7\}$ are pairwise disjoint, $(C_x, E_x^{(L)}, E_x^{(R)}, E_x^{(T)})$ are uniquely recovered from $S_x$, and $|P| = \sum_{x=0}^{L-1} (|C_x| + |E_x^{(L)}| + |E_x^{(R)}| + |E_x^{(T)}|)$ is exact.

### 1.2 Exact Rank-9 Nonnegative Overhang Factorization & Diagonal-Symmetry Lumping

At exact rational fugacity $z_{\mathrm{LB}} = \frac{1000}{7066} = \frac{500}{3533} \in (0, 1)$, let $W_{\mathrm{ext}}(S; z_{\mathrm{LB}}) \in \mathbb{Q}_{>0}$ be the exact generating function of valid $(E_x^{(L)}, E_x^{(R)}, E_x^{(T)})$ with seed set $S \subseteq L(4, 4, 3)$ (each occupied cell of $E_x^{(L)}$ carries weight $z_{\mathrm{LB}}$, multiplied by $\frac{1}{1 - z_{\mathrm{LB}}}$ if $y = 6$ and by $\frac{1}{1 - z_{\mathrm{LB}}}$ if $z = 6$).

For a transition $(C_{x-1}, dy, dz) \to C_x$, the seed set decomposes as $S = \mathrm{rim}(C_x) \cup O_{\mathrm{in}} \cup O_{\mathrm{out}}$, where:
- $\mathrm{rim}(C_x) \subseteq I$ is determined by the 7-bit rim mask $r \in \{0, \dots, 127\}$ of $C_x$,
- $O_{\mathrm{in}} = O \cap I \subseteq I$ is the 8-bit inner-ring overhang mask of $C_{x-1}$,
- $O_{\mathrm{out}} = O \setminus I$ contains the two 8-cell outer strips $o_y = O \cap (\{5, 6\} \times \{0, \dots, 3\})$ and $o_z = O \cap (\{0, \dots, 3\} \times \{5, 6\})$.

To decouple $(C_{x-1}, dy, dz)$ from $C_x$ without adding any slice or intermediate frontier states, we prove two exact inequalities at $z_{\mathrm{LB}} = 500/3533$:

1. **Exact outer-strip lower bound:** By monotonicity of $W_{\mathrm{ext}}$ under adding seeds and diagonal symmetry $\tau(y, z) = (z, y)$ of $L(4, 4, 3)$,
   $$W_{\mathrm{ext}}\big(s \cup O_{\mathrm{out}};\; z_{\mathrm{LB}}\big) \;\ge\; W_{\mathrm{ext}}\big(s;\; z_{\mathrm{LB}}\big) \cdot \max\!\big(M_{\mathrm{strip}}(o_y),\; M_{\mathrm{strip}}(o_z)\big)$$
   for every $s \subseteq I$, where $M_{\mathrm{strip}}(o_y) \le \min_{s \subseteq I} W_{\mathrm{ext}}(s \cup o_y; z_{\mathrm{LB}}) / W_{\mathrm{ext}}(s; z_{\mathrm{LB}})$. In `run.py`, all 256 exact `Fraction` values $W_{256}[s] = W_{\mathrm{ext}}(s; z_{\mathrm{LB}})$ are computed by the exact 2D frontier automaton, and all $256 \times 256$ numerator lower bounds $W_{\mathrm{lo}}[s, o_y] \le 10^{12} W_{\mathrm{ext}}(s \cup o_y; z_{\mathrm{LB}})$ are computed by an overflow-checked exact `int64` floor DP, yielding exact rational lower bounds $M_{\mathrm{strip,num}}[o_y] / 10^9 \le M_{\mathrm{strip}}(o_y)$ with zero float trust.
2. **Exact $\tau$-symmetric Rank-9 nonnegative factorization on $I$:** Define the exact single-cell excess basis $A_0[r] = W_{256}[\mathrm{rim}(r)]$, $A_{j+1}[r] = W_{256}[\mathrm{rim}(r) \cup \{I_j\}] - W_{256}[\mathrm{rim}(r)] \ge 0$ ($j = 0, \dots, 7$), $B_0[o] = 1$, and $B_{j+1}[o] = \mathbf{1}_{I_j \in o} \cdot \beta[o]$, where $\beta[o] \ge 0$ is the symmetrized exact `Fraction` minimum over $r \in \{0, \dots, 127\}$ such that
   $$\sum_{k=0}^{8} A_k[r] \cdot B_k[o] \;\le\; W_{256}\big[\mathrm{rim}(r) \cup o\big] \qquad \forall\, r \in \{0, \dots, 127\},\;\; \forall\, o \in \{0, \dots, 255\}.$$
   `run.py` exhaustively verifies all $128 \times 256 = 32{,}768$ inequalities in exact Python `Fraction` arithmetic and verifies exact diagonal symmetry $W_{256}[\tau(s)] = W_{256}[s]$.

Combining (1) and (2) gives an entrywise lower bound on the exact coupled transfer matrix:
$$T_{\mathrm{exact}}(z_{\mathrm{LB}}) \;\ge\; T_{\mathrm{rank9}}(z_{\mathrm{LB}}) \;=\; \sum_{k=0}^{8} \mathrm{Diag}(A_k) \cdot T_{\mathrm{core}}(z_{\mathrm{LB}}) \cdot \mathrm{Shift}\!\big(B_k \cdot \max(M_{\mathrm{strip}}(o_y), M_{\mathrm{strip}}(o_z))\big).$$
Because $K(r, o) = \sum_{k=0}^{8} A_k[r] B_k[o]$ and $\max(M_{\mathrm{strip}}(o_y), M_{\mathrm{strip}}(o_z))$ are both invariant under $\tau(y, z) = (z, y)$, $T_{\mathrm{rank9}}(z_{\mathrm{LB}})$ commutes with $\tau$, so lumping slice states into diagonal orbits $[s] = \{s, \tau(s)\}$ yields a lumped operator $\tilde{T}(z_{\mathrm{LB}})$ with identical spectral radius. Restricting to the principal submatrix $\tilde{T}_{\mathrm{sub}}(z_{\mathrm{LB}})$ indexed by the $244{,}834$ slice states discovered in 3 BFS rounds from $e_0 = \{(0, 0)\}$ only drops nonnegative transitions, hence $\rho(\tilde{T}_{\mathrm{sub}}(z_{\mathrm{LB}})) \le \rho(T_{\mathrm{exact}}(z_{\mathrm{LB}}))$.

### 1.3 Zero-Float-Trust `int64` Collatz–Wielandt Certification

Flooring $A_k, B_k$ to exact rational lower bounds with denominator $10^9$ and constructing a nonnegative integer vector $V \in \mathbb{Z}_{\ge 0}^{244834}$ ($V \neq 0$, scaled by $V_{\mathrm{SCALE}} = 10^{13}$, $231{,}155$ positive entries) from an untrusted float64 witness, `run.py` executes an exact `int64` floor-divided matrix-vector pass summing all 9 channels using split floor division with explicit **pre-accumulation** max-in-degree overflow assertions ($< 2^{62}$) before every `np.add.at` and pre-multiplication guards ($< 2^{62}$) before every product. The resulting vector satisfies

$$V \;\le\; \mathrm{vn\_floor} \;\le\; \tilde{T}_{\mathrm{sub}}(z_{\mathrm{LB}})^T V$$

componentwise across all $244{,}834$ states. By the Collatz–Wielandt theorem, $\rho(\tilde{T}_{\mathrm{sub}}(z_{\mathrm{LB}})) \ge 1$. Because every state in $\tilde{T}_{\mathrm{sub}}$ is reachable from $e_0$ in $\le 3$ slices and closes to a single connected polycube in 1 full $4\times 4$ closing slice (weight $z_{\mathrm{LB}}^{16}$), the generating function $\sum_{n \ge 1} A_3(n) z_{\mathrm{LB}}^n \ge F_{\mathcal{F}}(z_{\mathrm{LB}})$ diverges, proving

$$\lambda_3 \;\ge\; \frac{1}{z_{\mathrm{LB}}} = \frac{7066}{1000} = 7.066.$$

---

## 2. Upper Bound: $\lambda_3 \le 8.878$

### 2.1 3D Multi-Site Frontier-Splitting Convolutional Recurrences on $B_6$ (Rules 1–5)

For disjoint finite subsets $Q, D \subset \mathbb{Z}^3$ ($Q \neq \emptyset$), let $f(Q, D; z)$ be the generating function of all finite sets $R \subset \mathbb{Z}^3 \setminus (Q \cup D)$ whose every connected component is adjacent to $Q$, weighted by $z^{|Q| + |R|}$. Initializing $Q_0 = \{(0,0,0)\}$ and $D_0 = \{p \in \mathbb{Z}^3 : p <_{\mathrm{lex}} (0,0,0)\}$ counts every fixed 3D polycube exactly once (anchored at its lexicographically smallest cell), so $f(Q_0, D_0; z) = \sum_{n \ge 1} A_3(n) z^n$.

Working on the $L_1$-ball $B_6 = \{p \in \mathbb{Z}^3 : \|p\|_1 \le 6\}$ (377 sites, embedded in a $14\times 14\times 14$ padded bitboard for exact $O(1)$ 6-shift dilation) modulo translations and the full 48-element octahedral symmetry group $O_h$, each state $(Q, D)$ obeys a coefficientwise dominating polynomial inequality $f(Q, D; z) \preceq P_{(Q, D)}(f; z)$ generated by five exact rules:

- **Rule 1 (Minimum-unknown branching):** Pick $v \in Q$ minimizing $|N(v) \setminus (Q \cup D)|$, move $v$ from $Q$ to $D$ (factor $z$), and sum over all $2^k$ occupancy assignments of its unknown neighbors $U = N(v) \setminus (Q \cup D)$ (occupied sites enter $Q$, empty sites enter $D$). This identity is exact.
- **Rule 2 (Unconditional enclosed-pocket filling):** For *any* $Q, D \subseteq B_6$, every site $v \in B_6 \setminus D$ unreachable from $(Q \cup \partial B_6) \setminus D$ inside $B_6 \setminus D$ is completely separated by $D$ from both $Q$ and $\mathbb{Z}^3 \setminus B_6$ in $\mathbb{Z}^3$. Hence no connected component of $R$ adjacent to $Q$ can ever contain $v$, so adding all such sites to $D$ preserves $f(Q, D; z)$ with exact equality.
- **Rule 3 (0- and 1-unknown reduction on interior sites):** For strictly interior sites $v \in Q \setminus \partial B_6$ (so all 6 $\mathbb{Z}^3$-neighbors of $v$ lie inside $B_6$), sites with 0 unknown neighbors are removed immediately (exact factor $z$), and up to `pre_u=2` (or `post_u=1` post-split) interior sites with 1 unknown neighbor are branched exactly. Boundary sites $v \in Q \cap \partial B_6$ are never reduced or expanded in Rule 3; multi-site frontiers touching $\partial B_6$ are split by Rule 4, and single-site frontiers are re-centered at $(0, 0, 0) \notin \partial B_6$ by Rule 5.
- **Rule 4 (Voronoi frontier splitting):** Whenever $|Q| > 4$, $\mathrm{diam}^2(Q) > d(|Q|)$ with $d = (0, 0, 5, 4, 4)$, or $N(Q) \cap \partial B_6 \neq \emptyset$, partition $Q = Q_1 \sqcup Q_2$ by farthest-pair Voronoi assignment and set
  $$D_1 = D \cup Q_2 \cup \big(N(Q_2) \setminus (Q_1 \cup N(Q_1) \cup Q_2)\big), \qquad D_2 = D \cup Q_1 \cup \big(N(Q_1) \setminus Q_2\big).$$
  **Proof of $f(Q_1 \cup Q_2, D; z) \preceq f(Q_1, D_1; z) \cdot f(Q_2, D_2; z)$:** Given any valid $R$ for $(Q_1 \cup Q_2, D)$, define $R_2$ to be the set of all vertices of $R$ reachable from $Q_2$ by a path inside $R \setminus N(Q_1)$, and set $R_1 = R \setminus R_2$. Then:
  1. $R_2$ is disjoint from $D \cup Q_1 \cup (N(Q_1) \setminus Q_2) = D_2$, and every component of $R_2$ touches $Q_2$.
  2. $R_1$ cannot contain any site $v \in N(Q_2) \setminus (Q_1 \cup N(Q_1) \cup Q_2)$, because the 1-step path $Q_2 \to v$ would have placed $v$ in $R_2$. Thus $R_1 \cap D_1 = \emptyset$.
  3. Every connected component $C$ of $R_1$ touches $Q_1$: otherwise, the shortest path in $R$ from $C$ to $Q_1 \cup Q_2$ would exit $C$ across an edge $(u, w)$ with $u \in C \subset R_1$ and $w \in R_2 \cup Q_2$; if $u \notin N(Q_1)$, extending the path from $Q_2$ to $w$ by one step to $u$ would have placed $u \in R_2$, contradiction.
  4. Since $R = R_1 \sqcup R_2$ is disjoint, $R \mapsto (R_1, R_2)$ is injective and preserves $|R| = |R_1| + |R_2|$, establishing coefficientwise domination.
- **Rule 5 (Dead-cell truncation & $O_h$ canonicalization):** Retaining only $D \cap \bigcup_{q \in Q} B_{r^2(|Q|)}(q)$ with $r^2 = (0, 5, 4, 3, 2)$ drops constraints from $D$, strictly enlarging valid configurations and preserving coefficientwise domination.

With configuration `q4_d544_r5432` on $B_6$, this closes to $M = 64{,}953$ canonical states and $477{,}034$ polynomial terms. `run.py` also verifies exact series domination $c_0(n) \ge A_3(n)$ for $n = 1, \dots, 6$ ($[1, 3, 15, 86, 546, 3695] \ge [1, 3, 15, 86, 534, 3481]$).

### 2.2 Zero-Float-Trust Exact Integer Picard Certification

At $z_{\mathrm{UB}} = \frac{1000}{8878}$, we take an untrusted float64 Picard fixed point at $\lambda_{\mathrm{wit}} = 8.8777 < 8.878$, scale to positive Python integers $Y_s = \lfloor y_s \cdot S \rfloor + 1$ ($S = 10^{12}$), and compute for every state $s = 0, \dots, M-1$ an exact arbitrary-precision integer upper bound on $S \cdot P_s(Y / S; z_{\mathrm{UB}})$ via integer ceiling division per term. Verifying

$$\lceil S \cdot P_s(Y / S; z_{\mathrm{UB}}) \rceil \;\le\; Y_s \qquad \forall s \in \{0, \dots, M-1\}$$

proves by monotonicity of nonnegative polynomial iterations starting from $y^{(0)} = 0 \le Y/S$ that the formal power series $f(Q_0, D_0; z_{\mathrm{UB}}) \le Y_0 / S < \infty$ converges, establishing

$$\lambda_3 \;\le\; \frac{8878}{1000} = 8.878.$$

---

## 3. Reproducibility & Checks

- **Dependencies:** Python 3.12 stdlib + core `numpy` only (`OPENBLAS_NUM_THREADS=1` set before importing `numpy`).
- **Command:** `python3 -I run.py` (deterministic; final stdout line is `{"interval": ["7.066", "8.878"]}`).
