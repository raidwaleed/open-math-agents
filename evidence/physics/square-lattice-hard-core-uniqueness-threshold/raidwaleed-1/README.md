# Certified Enclosure for the Hard-Core Uniqueness Threshold on $\mathbb{Z}^2$

## Result

We prove the certified enclosure

$$\lambda_u \in [2.538,\; 5.237776],$$

strictly tightening the upper end of the previous proved baseline $[2.538,\; 5.3506]$ (Blanca–Chen–Galvin–Randall–Tetali 2019, arXiv:1611.01115) by $0.112824$. The lower endpoint $2.538$ is the proved uniqueness bound of Sinclair–Srivastava–Štefankovič–Yin (2017), as permitted for one-sided improvements in the problem specification.

---

## Theorem (Peierls Long-Contour Reduction to the Oriented L-Lattice)

Let $\mathcal{E} = \{(x,y)\in\mathbb{Z}^2 : x+y \text{ even}\}$ and $\mathcal{O} = \{(x,y)\in\mathbb{Z}^2 : x+y \text{ odd}\}$ be the even and odd sublattices of $\mathbb{Z}^2$. Let the **oriented L-lattice** be the directed graph on dual vertices $(x+\tfrac{1}{2}, y+\tfrac{1}{2}) \in (\mathbb{Z}^2)^*$ where:
- if $x+y$ is even, the two outgoing edges point East and West (and North/South enter),
- if $x+y$ is odd, the two outgoing edges point North and South (and East/West enter).

Every directed walk on the L-lattice alternates horizontal and vertical steps (turning $90^\circ$ left or right at every vertex, out-degree $2$). Let $\mu_L := \lim_{n\to\infty} c_n^{1/n}$ be the connective constant of vertex-self-avoiding directed walks on the L-lattice, where $c_n$ is the number of $n$-step vertex-self-avoiding L-lattice walks starting from a fixed dual vertex.

**Theorem.** *For every $\lambda > \mu_L^4 - 1$, the hard-core model on $\mathbb{Z}^2$ at activity $\lambda$ has at least two distinct infinite-volume Gibbs measures ($|\mathcal{G}(\lambda)| \ge 2$). Consequently,*
$$\lambda_u \le \mu_L^4 - 1.$$

### Complete Proof

Let $\lambda > B^4 - 1$, where $c_n \le C \cdot B^n$ for all $n \ge 1$ (so $\theta := B / (1+\lambda)^{1/4} < 1$).

For any independent set $I \subset \mathbb{Z}^2$, partition $\mathbb{Z}^2$ into two complementary defect sets:
$$D_{\mathrm{even}}(I) := (I \cap \mathcal{O}) \cup (\mathcal{E} \setminus I), \qquad D_{\mathrm{odd}}(I) := (I \cap \mathcal{E}) \cup (\mathcal{O} \setminus I), \qquad D_{\mathrm{even}}(I) \sqcup D_{\mathrm{odd}}(I) = \mathbb{Z}^2.$$

Consider the finite box $\Lambda_n = [-n, n]^2$ with two boundary conditions on $\partial \Lambda_n$:
- **Even boundary condition** $\mu_{\Lambda_n, \mathrm{even}}$: pin $v \in \partial\Lambda_n \cap \mathcal{E}$ occupied and $v \in \partial\Lambda_n \cap \mathcal{O}$ unoccupied (so $\partial \Lambda_n \subseteq D_{\mathrm{odd}}(I)$).
- **Odd boundary condition** $\mu_{\Lambda_n, \mathrm{odd}}$: pin $v \in \partial\Lambda_n \cap \mathcal{O}$ occupied and $v \in \partial\Lambda_n \cap \mathcal{E}$ unoccupied (so $\partial \Lambda_n \subseteq D_{\mathrm{even}}(I)$).

**Step 1 (Boundary parity and simple L-lattice contours).**
Suppose $U \subset \Lambda_n \setminus \partial\Lambda_n$ is a finite nonempty set such that both $U$ and $\mathbb{Z}^2 \setminus U$ are $4$-connected, and every primal edge $\{u, w\}$ crossing the dual boundary $\gamma := \partial U$ (with $u \in U$, $w \notin U$) satisfies $u \in D_{\mathrm{even}}(I)$ and $w \in D_{\mathrm{odd}}(I)$.
- If $u \in \mathcal{O}$ and $w \in \mathcal{E}$, then $u \in I \cap \mathcal{O}$ and $w \in I \cap \mathcal{E}$ would be adjacent occupied vertices, impossible in an independent set.
- Therefore every crossing edge has $u \in \mathcal{E} \setminus I$ (unoccupied even, inside $U$) and $w \in \mathcal{O} \setminus I$ (unoccupied odd, outside $U$).
- Orienting $\gamma$ with $U$ on its left and $\mathbb{Z}^2 \setminus U$ on its right makes $\gamma$ a directed subgraph of the oriented L-lattice.
- Because both $U$ and $\mathbb{Z}^2 \setminus U$ are $4$-connected, no dual vertex $v^*$ can have degree $4$ in $\gamma$ (if two diagonally opposite squares around $v^*$ were in $U$ and the other two in $\mathbb{Z}^2 \setminus U$, a $4$-connected path in $U$ plus the diagonal through $v^*$ would form a Jordan curve separating the other two squares, contradicting $4$-connectivity of $\mathbb{Z}^2 \setminus U$). Hence every vertex of $\gamma$ has degree $2$, so $\gamma$ is a single **vertex-self-avoiding** closed directed cycle on the L-lattice, with $h(\gamma) = v(\gamma) = |\gamma|/2$ and $|\gamma| \in 4\mathbb{Z}_{>0}$.

**Step 2 (Exact Peierls shift bound).**
For any fixed simple L-lattice cycle $\gamma$ with interior $U = \mathrm{int}(\gamma) \subset \Lambda_n \setminus \partial\Lambda_n$, define
$$S(\gamma) := \{u \in U : u - e_1 \notin U\}, \qquad e_1 = (1, 0).$$
Every $u \in S(\gamma)$ lies immediately to the East of a South-going vertical edge of $\gamma$, so $|S(\gamma)| = v(\gamma)/2 = |\gamma|/4$ and $S(\gamma) \subseteq \mathcal{E}$. For any $I$ realizing $\gamma$ (meaning every crossing edge has $u \in \mathcal{E} \setminus I$ inside and $w \in \mathcal{O} \setminus I$ outside) and any subset $A \subseteq S(\gamma)$, define
$$\Psi_\gamma(I, A) := \bigl(I \setminus U\bigr) \cup \bigl((I \cap U) + e_1\bigr) \cup A.$$
We verify that $\Psi_\gamma(I, A)$ is a valid independent set agreeing with the boundary condition on $\partial\Lambda_n$:
1. For any $v \in I \cap U$, $v$ cannot be immediately inside $\gamma$ (all such vertices are unoccupied), so $v + e_1 \in U$. Any neighbor $z \notin U$ of $v + e_1$ is immediately outside $\gamma$, hence $z \notin I$.
2. For any $u \in S(\gamma)$: $u - e_1 \notin U$ is immediately outside $\gamma$ (unoccupied); $u + e_1$ is either outside $\gamma$ (unoccupied) or in $U$ and unoccupied in $(I \cap U)+e_1$ because $u \notin I$; for $w = u \pm e_2$, either $w \notin U$ (unoccupied) or $w - e_1 \in U$ is adjacent to $u - e_1 \notin U$ and hence immediately inside $\gamma$ (so $w - e_1 \notin I$, leaving $w$ unoccupied after shifting). Moreover, $S(\gamma) \subseteq \mathcal{E}$ is an independent set.
3. Injectivity: for every $u \in S(\gamma)$, $u - e_1 \notin U$, so $((I \cap U) + e_1) \cap S(\gamma) = \emptyset$. Thus $A = \Psi_\gamma(I, A) \cap S(\gamma)$ and $I$ are uniquely recovered from $\Psi_\gamma(I, A)$.

Summing over all $A \subseteq S(\gamma)$ increases the weight of $I$ by $\sum_{A \subseteq S(\gamma)} \lambda^{|A|} = (1 + \lambda)^{|S(\gamma)|} = (1 + \lambda)^{|\gamma|/4}$, giving
$$\mu_{\Lambda_n, \mathrm{even}}(\gamma \text{ occurs}) \le (1 + \lambda)^{-|\gamma|/4}.$$
By exact sublattice symmetry ($\mathcal{E} \leftrightarrow \mathcal{O}$ via translation by $e_1$), the identical bound holds for contours of $D_{\mathrm{odd}}(I)$ under $\mu_{\Lambda_n, \mathrm{odd}}$.

**Step 3 (Long-contour distinguishing local event).**
For integers $1 \le L_0 < R < n$, let $Q_{L_0} = [-L_0, L_0]^2$ and define the local event (depending only on $I \cap \Lambda_R$)
$$\mathcal{C}_{L_0, R} := \bigl\{\text{there exists a } 4\text{-connected path in } D_{\mathrm{odd}}(I) \text{ from } Q_{L_0} \text{ to } \partial\Lambda_R\bigr\}.$$
- **Under $\mu_{\Lambda_n, \mathrm{even}}$:** If $\mathcal{C}_{L_0, R}$ fails, then $\mathcal{C}_{L_0, n}$ fails, so the maximal $4$-connected component $W$ of $D_{\mathrm{odd}}(I)$ containing $\partial\Lambda_n$ is disjoint from $Q_{L_0}$. Let $U_0$ be the $4$-connected component of $\Lambda_n \setminus W$ containing the $4$-connected box $Q_{L_0}$. Every neighbor outside $U_0$ lies in $W \subseteq D_{\mathrm{odd}}(I)$, every boundary vertex inside $U_0$ lies in $D_{\mathrm{even}}(I)$, and $\mathbb{Z}^2 \setminus U_0$ is $4$-connected (as $W$ is $4$-connected and reaches $\partial\Lambda_n$). By Steps 1–2, $\gamma = \partial U_0$ is a simple L-lattice cycle surrounding $Q_{L_0}$, so $|\gamma| \ge 8 L_0$, and $\gamma$ crosses the positive $x$-axis at some $(x+\tfrac{1}{2}, 0)$ with $L_0 \le x \le |\gamma|/2$ (at most $|\gamma|$ starting edges). Hence
  $$\mu_{\Lambda_n, \mathrm{even}}(\mathcal{C}_{L_0, R}^c) \le \sum_{L \ge 8 L_0} L \cdot C \cdot B^L (1+\lambda)^{-L/4} = C \sum_{L \ge 8 L_0} L \theta^L.$$
  Choose $L_0$ large enough that this tail sum is $< 1/4$; then $\mu_{\Lambda_n, \mathrm{even}}(\mathcal{C}_{L_0, R}) > 3/4$ for all $n > R > L_0$.
- **Under $\mu_{\Lambda_n, \mathrm{odd}}$:** If $\mathcal{C}_{L_0, R}$ occurs, the $4$-connected component $K$ of $D_{\mathrm{odd}}(I)$ containing the path meets both $Q_{L_0}$ and $\partial\Lambda_R$ (and avoids $\partial\Lambda_n \subseteq D_{\mathrm{even}}(I)$). Letting $U = \mathrm{Fill}(K)$ (the union of $K$ and all finite $4$-connected components of $\mathbb{Z}^2 \setminus K$), both $U$ and $\mathbb{Z}^2 \setminus U$ are $4$-connected, so by Steps 1–2 $\gamma = \partial U$ is a simple L-lattice cycle of length $|\gamma| \ge 2(R - L_0)$ whose interior contains a vertex $a \in Q_{L_0}$. Marching East from $a$ to the first exit of $U$ locates a starting edge of $\gamma$ among at most $(2L_0 + 1)(2L_0 + |\gamma|)$ dual edges. Hence
  $$\mu_{\Lambda_n, \mathrm{odd}}(\mathcal{C}_{L_0, R}) \le C \sum_{L \ge 2(R - L_0)} (2L_0 + 1)(2L_0 + L)\,\theta^L.$$
  Fix $R > L_0$ large enough that this tail sum is $< 1/4$.

Then for every $n > R$, $\mu_{\Lambda_n, \mathrm{even}}(\mathcal{C}_{L_0, R}) > 3/4$ while $\mu_{\Lambda_n, \mathrm{odd}}(\mathcal{C}_{L_0, R}) < 1/4$. Any subsequential weak limits $\mu_{\mathrm{even}}, \mu_{\mathrm{odd}} \in \mathcal{G}(\lambda)$ therefore satisfy $\mu_{\mathrm{even}}(\mathcal{C}_{L_0, R}) \ge 3/4 > 1/4 \ge \mu_{\mathrm{odd}}(\mathcal{C}_{L_0, R})$, proving $|\mathcal{G}(\lambda)| \ge 2$. $\square$

---

## Finite-Memory Automaton and Exact Integer Certification

Every $M$-step vertex-SAW on the L-lattice starting from a fixed directed edge is uniquely encoded by its $(M-1)$-bit sequence of Left/Right turns. Quotienting by the exact reflection symmetry $\mathrm{L} \leftrightarrow \mathrm{R}$ (fixing the first turn to be $\mathrm{L}$) halves the state space and commutes with the transition matrix $A$ of the $M$-memory loop-avoiding automaton (which forbids all cycles of length $\le M+1$).

At $M = 35$ (forbidding all cycles of length $\le 36$), `run.py`:
1. Verifies the automaton construction against brute-force L-lattice vertex-SAW counts at $M = 7, 11$ (exact agreement up to $L = M + 4$, upper bound thereafter).
2. Enumerates all $n = 5{,}914{,}635$ canonical $35$-step L-lattice SAWs and builds the exact transition indices `c0`, `c1` (at most $2$ outgoing edges per state).
3. Computes an approximate dominant eigenvector in float64, rounds it to a strictly positive `int64` vector $v \ge 1$ at scale $10^9$, and runs monotone integer repair so that with $P = 15{,}803{,}651$, $Q = 10{,}000{,}000$ ($B = P/Q = 1.5803651$):
   $$v_i \ge 1 \quad \text{and} \quad (v_{c_0[i]} + v_{c_1[i]}) \cdot Q \le P \cdot v_i \qquad \text{for every } i \in \{0, \dots, n-1\},$$
   verified in **100% exact `int64` arithmetic** with explicit overflow guards (`max(v) < 2^62 / max(2Q, P)`).
4. By induction on $r \ge 0$, $A^r v \le B^r v$, so $c_{M+r} \le 4 (\mathbf{1}^T v) B^r = C \cdot B^{M+r}$ for all $r \ge 0$, certifying $\mu_L \le B$.
5. Evaluates $B^4 - 1$ in exact `fractions.Fraction` arithmetic and rounds upward via exact integer ceiling to 6 decimal places:
   $$\lambda_u \le B^4 - 1 = \frac{15803651^4}{10^{28}} - 1 \approx 5.23777523 < 5.237776.$$

## References

- A. Blanca, Y. Chen, D. Galvin, D. Randall, and P. Tetali, *Phase coexistence for the hard-core model on $\mathbb{Z}^2$*, Combin. Probab. Comput. 28 (2019), 1–22 (arXiv:1611.01115).
- R. Kotecký and D. Randall, *Phase coexistence for the hard-core model*, 2001 (as developed in Blanca et al. 2019).
- A. Sinclair, P. Srivastava, D. Štefankovič, and Y. Yin, *Spatial mixing and the connective constant: Optimal bounds*, Probab. Theory Relat. Fields 168 (2017), 153–197.
