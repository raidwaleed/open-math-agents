# Certified Upper Bound $\lambda \le 4.2665$ for Klarner's Constant

## Summary of Result

We prove the rigorous enclosure
$$
\lambda \in \left[4,\; \frac{42665}{10000}\right] = [4,\; 4.2665]
$$
for Klarner's constant $\lambda = \lim_{n \to \infty} A(n)^{1/n}$, the exponential growth constant of fixed square-lattice polyominoes (site lattice animals on $\mathbb{Z}^2$).

- **Upper bound ($\lambda \le 4.2665$):** Proved from first principles by constructing a closed finite system of $M = 150{,}719$ exact frontier-splitting convolutional recurrences and verifying a positive rational supersolution $P_s(z, y) \le y_s$ for all $s \in \{0, \dots, M-1\}$ at $z = \frac{10000}{42665}$ in 100% exact arbitrary-precision integer arithmetic. This strictly tightens the previous best known upper bound $4.29569$ (Épi / BakeLab, September 2026) by $0.02919$, and improves on the refereed upper bound $4.5252$ (Barequet and Shalah, 2022) and Bui's preprint bound $4.5238$ (arXiv:2511.00461).
- **Lower bound ($\lambda > 4$):** Refereed lower bound of Barequet, Rote, and Shalah (*Commun. ACM* 59(7), 2016, 88–95; ESA 2015, LNCS 9294, 83–94), explicitly permitted by the problem specification for one-sided upper-bound proofs.

---

## Mathematical Proof

### 1. Frontier States and Configuration Families

Root every fixed $n$-polyomino $P \subset \mathbb{Z}^2$ at its unique lexicographically minimum cell (minimum $y$, breaking ties by minimum $x$), translated to the origin $(0,0)$. Then $P$ lies in the half-plane
$$
H_0 := \{(x,y) \in \mathbb{Z}^2 : y > 0 \text{ or } (y = 0 \text{ and } x \ge 0)\},
$$
and $A(n)$ equals the number of connected subsets $P \subset H_0$ of size $|P| = n$ containing $(0,0)$.

More generally, for any pair $(Q, D)$ of finite disjoint subsets of $\mathbb{Z}^2$ (active frontier $Q$ and known-dead cells $D$) and any integer $n \ge 0$, define the configuration family
$$
\mathcal{F}(Q, D; n) := \bigl\{\, R \subset \mathbb{Z}^2 \setminus D : |R| = n,\; Q \subseteq R,\; \text{every connected component of } R \text{ intersects } Q \,\bigr\},
$$
and set $f(Q, D; n) := |\mathcal{F}(Q, D; n)|$. Note that for $Q = \emptyset$, $\mathcal{F}(\emptyset, D; 0) = \{\emptyset\}$ has cardinality $1$ and $\mathcal{F}(\emptyset, D; n) = \emptyset$ for $n \ge 1$. For any finite $D_0 \subseteq \mathbb{Z}^2 \setminus H_0$, every fixed $n$-polyomino rooted at $(0,0)$ belongs to $\mathcal{F}(\{(0,0)\}, D_0; n)$, hence
$$
A(n) \le f(\{(0,0)\}, D_0; n) \qquad \text{for all } n \ge 1.
$$

For any subset $S \subset \mathbb{Z}^2$, write $N(S) := \{u \in \mathbb{Z}^2 : \exists\, v \in S,\; \|u - v\|_1 = 1\}$ for its 4-neighbor set on the square lattice.

### 2. Five Exact / Monotone Reduction Rules

The recurrence system is generated exclusively by the following five rules, each preserving or upper-bounding $f(Q, D; n)$ for every $n \ge 1$.

**Rule 1 (Exact Vertex Expansion).** Let $Q \neq \emptyset$, pick any $v \in Q$, and let $U := N(\{v\}) \setminus (Q \cup D)$ be its unknown 4-neighbors. Then removing $v$ gives a bijection
$$
\mathcal{F}(Q, D; n) \;\xrightarrow{\;\sim\;}\; \bigsqcup_{S \subseteq U} \mathcal{F}\bigl((Q \setminus \{v\}) \cup S,\; D \cup \{v\} \cup (U \setminus S);\; n - 1\bigr).
$$
*Proof.* For $R \in \mathcal{F}(Q, D; n)$, let $S := R \cap U$ and $R' := R \setminus \{v\}$. Clearly $|R'| = n - 1$, $Q' := (Q \setminus \{v\}) \cup S \subseteq R'$, and $R'$ is disjoint from $D' := D \cup \{v\} \cup (U \setminus S)$. To see that every connected component $C$ of $R'$ intersects $Q'$: $C$ is contained in some connected component $C_0$ of $R$, which intersects $Q$. If $C$ still contains a vertex of $Q \setminus \{v\}$, we are done; otherwise $C_0$ met $Q$ only at $v$, so $C$ must contain a 4-neighbor $u \in R'$ of $v$. Since $u \notin D$ and $u \notin Q \setminus \{v\}$ (otherwise $C$ meets $Q \setminus \{v\}$), we must have $u \in U \cap R = S \subseteq Q'$. Conversely, for any $S \subseteq U$ and $R' \in \mathcal{F}(Q', D'; n-1)$, setting $R := R' \cup \{v\}$ uniquely recovers $R$ with every component of $R$ intersecting $Q$ (since every vertex of $S$ is adjacent to $v \in Q$). Thus
$$
f(Q, D; n) = \sum_{S \subseteq U} f\bigl((Q \setminus \{v\}) \cup S,\; D \cup \{v\} \cup (U \setminus S);\; n - 1\bigr). \qquad \square
$$

**Rule 2 (Exact Enclosed-Pocket Filling).** Let $B = [-6, 6]^2 \subset \mathbb{Z}^2$ with boundary $\partial B = \{(x,y) \in B : \max(|x|, |y|) = 6\}$. Suppose $Q \cup D \subset B \setminus \partial B$ (explicitly asserted at runtime for every call). Let $\mathrm{Reach} \subseteq B \setminus D$ be the set of cells reachable in the induced subgraph $B \setminus D$ from $Q \cup \partial B$. Then
$$
\mathcal{F}(Q, D; n) = \mathcal{F}\bigl(Q,\; D \cup (B \setminus \mathrm{Reach});\; n\bigr).
$$
*Proof.* Any cell $u \in B \setminus (D \cup \mathrm{Reach})$ has no path in $B \setminus D$ to either $Q$ or $\partial B$. Hence the connected component of $u$ in $\mathbb{Z}^2 \setminus D$ is contained in $B \setminus \partial B$ and is disjoint from $Q$. Since every connected component of any $R \in \mathcal{F}(Q, D; n)$ intersects $Q$ and avoids $D$, we have $u \notin R$. Thus forbidding $B \setminus \mathrm{Reach}$ removes no configurations. $\square$

**Rule 3 (Exact 0-Unknown and 1-Unknown Elimination).** Both are direct special cases of Rule 1:
- If $w \in Q$ has $N(\{w\}) \setminus (Q \cup D) = \emptyset$, Rule 1 gives $f(Q, D; n) = f(Q \setminus \{w\}, D \cup \{w\}; n - 1)$ with a single term (incrementing the $z$-exponent by $1$). Applying this simultaneously to all 0-unknown vertices $P_0 \subseteq Q$ is equivalent to iterating Rule 1 over $P_0$ one vertex at a time (each $w \in P_0$ stays 0-unknown after earlier vertices of $P_0$ move from $Q$ to $D$).
- If $w \in Q$ has a single unknown neighbor $u$, Rule 1 gives $f(Q, D; n) = f(Q \setminus \{w\}, D \cup \{w, u\}; n - 1) + f((Q \setminus \{w\}) \cup \{u\}, D \cup \{w\}; n - 1)$. We apply this at most once (`MAX_1UNK_DEPTH = 1`) before splitting.

**Rule 4 (Symmetric Shortest-Path Voronoi Frontier-Splitting Inequality).** Let $Q = Q_1 \sqcup Q_2$ be any partition of $Q$ into two non-empty subsets, and define
$$
D_1 := D \cup Q_2 \cup \bigl(N(Q_2) \setminus (Q_1 \cup N(Q_1) \cup Q_2)\bigr), \qquad
D_2 := D \cup Q_1 \cup \bigl(N(Q_1) \setminus Q_2\bigr).
$$
Then for every $n \ge 1$,
$$
f(Q, D; n) \;\le\; \sum_{n_1 + n_2 = n} f(Q_1, D_1; n_1)\, f(Q_2, D_2; n_2).
$$
*Proof.* Given $R \in \mathcal{F}(Q, D; n)$, define the map $\Phi(R) = (R_1, R_2)$ using shortest-path graph distance $\operatorname{dist}_R(\cdot, \cdot)$ inside $R$:
$$
R_1 := \{x \in R : \operatorname{dist}_R(x, Q_1) \le \operatorname{dist}_R(x, Q_2)\}, \qquad
R_2 := \{x \in R : \operatorname{dist}_R(x, Q_2) < \operatorname{dist}_R(x, Q_1)\}.
$$
Since every component of $R$ intersects $Q = Q_1 \sqcup Q_2$, every $x \in R$ has finite distance to at least one of $Q_1, Q_2$ (taking $\infty$ if unreachable), so $R = R_1 \sqcup R_2$ and $|R_1| + |R_2| = n$. Because $R = R_1 \cup R_2$ is uniquely determined by $(R_1, R_2)$, $\Phi$ is injective. We verify that $R_i \in \mathcal{F}(Q_i, D_i; |R_i|)$ for $i = 1, 2$:
1. *Containment of $Q_i$:* For $q_1 \in Q_1$, $\operatorname{dist}_R(q_1, Q_1) = 0 < 1 \le \operatorname{dist}_R(q_1, Q_2)$, so $Q_1 \subseteq R_1$; similarly $Q_2 \subseteq R_2$.
2. *Component connectivity:* For any $x \in R_1$, let $q_1 = v_0, v_1, \dots, v_t = x$ be a shortest path in $R$ from $Q_1$ to $x$. For every $0 \le j \le t$, we have $\operatorname{dist}_R(v_j, Q_1) = j \le \operatorname{dist}_R(v_j, Q_2)$ (otherwise a strictly shorter path from $Q_2$ to $v_j$ concatenated with $v_j, \dots, v_t$ would give $\operatorname{dist}_R(x, Q_2) < t = \operatorname{dist}_R(x, Q_1)$, contradicting $x \in R_1$). Thus $v_0, \dots, v_t \in R_1$, so every component of $R_1$ intersects $Q_1$. Symmetrically, for any $x \in R_2$ and shortest path $q_2 = v_0, \dots, v_t = x$ from $Q_2$ in $R$, no $v_j$ can have $\operatorname{dist}_R(v_j, Q_1) \le j$ (otherwise $\operatorname{dist}_R(x, Q_1) \le t = \operatorname{dist}_R(x, Q_2)$, contradicting $x \in R_2$). Hence every component of $R_2$ intersects $Q_2$.
3. *Disjointness from $D_1$:* Clearly $R_1 \cap (D \cup Q_2) = \emptyset$. If $x \in N(Q_2) \setminus (Q_1 \cup N(Q_1) \cup Q_2)$ belonged to $R$, then $x$ is adjacent to some $q_2 \in Q_2 \subseteq R$ (so $\operatorname{dist}_R(x, Q_2) = 1$), whereas $x \notin Q_1 \cup N(Q_1)$ implies $\operatorname{dist}_R(x, Q_1) \ge 2 > 1$, forcing $x \in R_2$ and hence $x \notin R_1$. Thus $R_1 \cap D_1 = \emptyset$.
4. *Disjointness from $D_2$:* Clearly $R_2 \cap (D \cup Q_1) = \emptyset$. If $x \in N(Q_1) \setminus Q_2$ belonged to $R$, then $\operatorname{dist}_R(x, Q_1) \le 1 \le \operatorname{dist}_R(x, Q_2)$ (as $x \notin Q_2$), so ties go to $Q_1$ and $x \in R_1$, hence $x \notin R_2$. Thus $R_2 \cap D_2 = \emptyset$.

Therefore $\Phi$ injects $\mathcal{F}(Q, D; n)$ into $\bigsqcup_{n_1 + n_2 = n} \mathcal{F}(Q_1, D_1; n_1) \times \mathcal{F}(Q_2, D_2; n_2)$. $\square$

**Rule 5 (Monotonicity under Dead-Cell Truncation and $D_4$/Translation Invariance).** For any translation $t \in \mathbb{Z}^2$, any lattice symmetry $g \in D_4$, and any subset $D' \subseteq D$,
$$
f(Q, D; n) \le f(Q, D'; n) = f(g(Q - t), g(D' - t); n).
$$
*Proof.* Dropping elements of $D$ only enlarges $\mathcal{F}(Q, D; n)$; translations and dihedral symmetries are automorphisms of $\mathbb{Z}^2$. $\square$

### 3. Closed Finite Recurrence System and Exact Rational Supersolution

Starting from the canonical initial state $s = 0$ corresponding to $Q_0 = \{(0,0)\}$ and $D_0 = W \setminus H_0$ inside the Euclidean ball $W = \{(x,y) \in \mathbb{Z}^2 : x^2 + y^2 \le 18\}$ ($|W| = 61$), `run.py` applies Rule 1 to the active vertex $v \in Q$ with fewest unknown neighbors (tie-breaking by smallest $\|v\|_2^2$), then recursively reduces each branch via Rules 2, 3, 4, and 5 until every piece fits into the finite canonical state space:
- $|Q| \le 4$,
- $Q - t$ lies in the Euclidean ball of radius squared $r_Q^2(|Q|) = (0, 4, 4, 2)$ for $|Q| = 1, 2, 3, 4$,
- $D - t$ is truncated to the Euclidean ball of radius squared $r_D^2(|Q|) = (18, 17, 16, 13)$ for $|Q| = 1, 2, 3, 4$,
- canonicalized modulo $D_4$ and optimal center $t$.

Because $|Q|$ strictly decreases on every split (Rule 4) and the finite window $W$ has only finitely many subsets, the breadth-first closure terminates in a finite closed system of $M = 150{,}719$ states with polynomial recurrences
$$
Y_s(z) = P_s(z, Y(z)) = \sum_{(p, (c_1, \dots, c_d)) \in \mathrm{trans}[s]} z^p \prod_{j=1}^d Y_{c_j}(z), \qquad s = 0, \dots, M-1,
$$
where every term satisfies $p \ge 1$ (at least the initially popped vertex $v$ contributes $z^1$) and $c_j \in \{0, \dots, M-1\}$. Writing $Y_s(z) = \sum_{n \ge 1} c_s(n) z^n$ for the unique formal power series solution, strong induction on $n$ using Rules 1–5 immediately gives $f(Q_s, D_s; n) \le c_s(n)$ for all $s$ and all $n \ge 1$, and hence $A(n) \le c_0(n)$ for all $n \ge 1$.

**Supersolution Theorem.** Suppose $z = z_{\mathrm{num}}/z_{\mathrm{den}} \in \mathbb{Q}_{>0}$ and $y = (y_0, \dots, y_{M-1}) \in \mathbb{Q}_{>0}^M$ satisfy
$$
P_s(z, y) \le y_s \qquad \text{for all } s = 0, \dots, M-1.
$$
Then $\lambda \le 1/z = z_{\mathrm{den}}/z_{\mathrm{num}}$.

*Proof.* Define the polynomial Picard iterates $Y^{(0)}(z) := 0$ and $Y^{(k+1)}_s(z) := P_s(z, Y^{(k)}(z))$. Since every polynomial $P_s$ has nonnegative coefficients and $Y^{(0)}_s(z) = 0 \le y_s$, induction on $k$ gives $Y^{(k)}_s(z) \le P_s(z, y) \le y_s$ for all $k \ge 0$ and all $s$. Because every term of $P_s$ carries $z^p$ with $p \ge 1$, the coefficients of $Y^{(N)}_s(z)$ coincide with the formal power series $Y_s(z)$ for all powers $z^1, \dots, z^N$, and all remaining coefficients of $Y^{(N)}_s$ are nonnegative. Therefore, for every $N \ge 1$,
$$
\sum_{n=1}^N c_0(n) z^n \le Y^{(N)}_0(z) \le y_0,
$$
which implies $A(n) \le c_0(n) \le y_0 z^{-n}$ for all $n \ge 1$. Taking $n$-th roots and letting $n \to \infty$ gives $\lambda = \lim_{n \to \infty} A(n)^{1/n} \le 1/z$. $\square$

---

## Error Analysis and Independent Verification

1. **Zero Floating-Point Trust:** NumPy `float64` Picard iteration (accelerated with rank-1 Perron extrapolation at $z_{\mathrm{solve}} = z(1 + 10^{-5})$ to induce uniform relative slack) is used *only* as an untrusted oracle to propose integer numerators $Y_s \in \mathbb{Z}_{>0}$ at denominator $D = 10^{11}$.
2. **100% Exact Integer Certification:** For $z = \frac{z_{\mathrm{num}}}{z_{\mathrm{den}}} = \frac{2000}{8533} = \frac{1}{4.2665}$ and $y_s = Y_s / D$, `run.py` clears all denominators by multiplying by $z_{\mathrm{den}}^{p_{\max}} D^{d_{\max}}$ and checks the exact Python arbitrary-precision integer inequality
   $$
   \sum_{(p, (c_1, \dots, c_d)) \in \mathrm{trans}[s]} z_{\mathrm{num}}^p \, z_{\mathrm{den}}^{p_{\max} - p} \, D^{d_{\max} - d} \prod_{j=1}^d Y_{c_j} \;\le\; z_{\mathrm{den}}^{p_{\max}} \, D^{d_{\max} - 1} \, Y_s
   $$
   together with $Y_s > 0$ for every one of the $M = 150{,}719$ states. No rounding or floating-point assumption enters the proof.
3. **Runtime Structural Assertions & Small-$n$ Domination:** `run.py` asserts at runtime that no $(Q, D)$ configuration ever touches the $13 \times 13$ bitboard boundary $\partial B$, that every state has non-empty transitions with $p \ge 1$ and valid child indices, and computes the exact initial-state coefficients $c_0(1..7) = [1, 2, 6, 19, 63, 216, 761]$, matching the exact fixed polyomino counts $A(1..7) = [1, 2, 6, 19, 63, 216, 760]$ exactly through $n = 6$ and dominating $A(7) = 760$ by $1$.
4. **Independent Exhaustive Injectivity Test:** Offline verification enumerated all $3{,}792$ fixed polyominoes for $n = 1, \dots, 8$ ($A(1..8) = 1, 2, 6, 19, 63, 216, 760, 2725$), executed the constructive derivation map $\Phi$ (including pocket filling, 0/1-unknown elimination, and shortest-path Voronoi splitting) on every polyomino, and confirmed that all $3{,}792$ polyominoes map to valid, pairwise-distinct derivation trees of the exact Python bitboard automaton (`c_0(8) = 2739 >= 2725`).

## Reproducibility

Run under Python 3.12 with NumPy (single CPU thread):
```bash
python3 -I run.py
```
Runtime is ~35 seconds on a single CPU core, peak memory ~145 MB, outputting `{"interval": ["4", "4.2665"]}` as the final stdout line.
