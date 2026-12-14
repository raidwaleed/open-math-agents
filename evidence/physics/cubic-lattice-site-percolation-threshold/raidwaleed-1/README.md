# Certified Enclosure for the Site Percolation Threshold of the Simple Cubic Lattice

## Claimed Enclosure
$$p_c^{\mathrm{site}}(\mathbb{Z}^3) \in \left[0.2596,\ \frac{1}{2}\right]$$
This strictly improves the published rigorous lower bound $p_c^{\mathrm{site}}(\mathbb{Z}^3) > 0.2522$ (Georgakopoulos and Panagiotis, *Combin. Probab. Comput.* 32, 2023) by $+0.0074$. The upper endpoint $1/2$ is the classical theorem of Campanino and Russo (*Ann. Probab.* 13, 1985).

## Mathematical Proof of the Lower Bound

Fix $p \in (0, 1)$ and let $\mathbb{P}_p$ be the product Bernoulli($p$) site percolation measure on $\mathbb{Z}^3$. Equip $\mathbb{Z}^3$ with the standard translation-invariant lexicographic total order $\prec$:
$$(x_1, y_1, z_1) \prec (x_2, y_2, z_2) \iff (x_1 < x_2) \lor (x_1 = x_2 \land y_1 < y_2) \lor (x_1 = x_2 \land y_1 = y_2 \land z_1 < z_2).$$

### Step 1: Reduction to Lexicographically-First Shortest Open Paths
Suppose the origin $0 \in \mathbb{Z}^3$ lies in an infinite open cluster $C_0$. Because $\mathbb{Z}^3$ is locally finite, for every integer $n \ge 1$ there exists a vertex $u_n \in C_0$ whose graph distance from $0$ within $C_0$ equals $n$. Among all shortest open paths of length $n$ from $0$ to $u_n$, let $\gamma = (v_0, v_1, \dots, v_n)$ (with $v_0 = 0$) be the lexicographically smallest one.

Any such lexicographically-first shortest open path $\gamma$ must satisfy:
1. **Openness:** All $n+1$ vertices $v_0, v_1, \dots, v_n$ are open.
2. **Global Neighbor-Avoiding (Induced Path) Property:** For all $0 \le i < j \le n$ with $j - i \ge 2$, $\|v_j - v_i\|_1 \ge 2$. Indeed, if $v_i = v_j$ or $v_i \sim v_j$, then $(v_0, \dots, v_i, v_j, \dots, v_n)$ would be a strictly shorter open path from $0$ to $u_n$.
3. **Injective Forced-Closed Site Family:** For each index $k \in \{1, \dots, n-1\}$, define the candidate site
   $$w_k := v_k - e_1, \qquad e_1 = (1, 0, 0).$$
   - **Injectivity:** Because all $v_0, \dots, v_n$ are distinct, the sites $w_1, \dots, w_{n-1}$ are pairwise distinct.
   - **Disjointness from $\gamma$:** Since $\|w_k - v_k\|_1 = 1$ and $\gamma$ is globally neighbor-avoiding ($\|v_j - v_k\|_1 \ge 2$ for all $|j - k| \ge 2$), $w_k \in \{v_0, \dots, v_n\}$ if and only if $w_k \in \{v_{k-1}, v_{k+1}\}$.
   - **Forced Closure:** Fix window parameters $L = 8$ and $k_{\mathrm{idx}} = 4$. For any $k$ with $k_{\mathrm{idx}} \le k \le n - (L + 1 - k_{\mathrm{idx}})$, set $c_k(\gamma) = 1$ if $w_k \notin \{v_{k-1}, v_{k+1}\}$ and there exists $j$ in the local window $[k - k_{\mathrm{idx}},\, k + (L + 1 - k_{\mathrm{idx}})]$ with $|j - k| \ge 2$ and $\|w_k - v_j\|_1 = 1$; otherwise set $c_k(\gamma) = 0$.
     Whenever $c_k(\gamma) = 1$, the site $w_k$ **must be closed**:
     - If $|j - k| \ge 3$, then $(v_0, \dots, v_{\min(j,k)}, w_k, v_{\max(j,k)}, \dots, v_n)$ would be an open path of length $n - |j-k| + 2 \le n - 1 < n$ if $w_k$ were open, contradicting shortest length.
     - If $|j - k| = 2$, say $j = k - 2$ (or $j = k + 2$), then $w_k$ and $v_{(j+k)/2}$ are opposite corners of a unit square containing $v_k$ and $v_j$. Because $v_k - w_k = e_1$ and $w_k \notin \{v_{k-1}, v_{k+1}\}$, we have $v_j - w_k \in \{\pm e_2, \pm e_3\}$ and hence $v_{(j+k)/2} - w_k = (+1, \pm 1, 0)$ or $(+1, 0, \pm 1)$, which has strictly positive first coordinate. Thus $w_k \prec v_{(j+k)/2}$ **always** holds. If $w_k$ were open, replacing $v_{(j+k)/2}$ by $w_k$ would produce an open path of length $n$ from $0$ to $u_n$ that is lexicographically strictly smaller than $\gamma$, a contradiction.

Because $\{v_0, \dots, v_n\}$ and $\{w_k : c_k(\gamma) = 1\}$ are pairwise disjoint sets of distinct vertices in $\mathbb{Z}^3$, independence of site states gives
$$\mathbb{P}_p(\gamma \text{ is a lex-first shortest open path}) \le p^{n+1} \prod_{k = k_{\mathrm{idx}}}^{n - (L + 1 - k_{\mathrm{idx}})} (1 - p)^{c_k(\gamma)}.$$

### Step 2: Finite-Memory Automaton and Exact Collatz-Wielandt Bound
Let $\mathcal{W}_n$ be the superset of all length-$n$ walks satisfying the local $L$-step neighbor-avoiding condition $\|v_j - v_i\|_1 \ge 2$ for $2 \le j - i \le L+1$. The 8 cube symmetries fixing $+e_1$ (permuting/negating the $y, z$ axes) preserve the NAW condition, the candidate site $w_k = v_k - e_1$, and the forced-closure indicator $c_k(\gamma)$.

Let $S$ be the complete set of all equivalence classes of length-$L$ NAWs under these 8 symmetries ($|S| = 20,309$ for $L = 8$; enumerated exhaustively by symmetry-broken DFS). Define the non-negative $|S| \times |S|$ transfer matrix $M(p)$ whose entries sum the step weight $p(1-p)^{c}$ over all valid NAW extensions of a representative of state $u \in S$ to state $v \in S$. Then for every $n > L$,
$$\theta(p) \le \sum_{\gamma \in \mathcal{W}_n} p^{n+1} \prod_{k = k_{\mathrm{idx}}}^{n - (L + 1 - k_{\mathrm{idx}})} (1 - p)^{c_k(\gamma)} \le C_L \cdot \mathbf{1}^T M(p)^{n - L} \mathbf{1}$$
for a finite constant $C_L$ depending only on $L$.

By the Collatz-Wielandt / Perron-Frobenius bound, if there exists a strictly positive integer vector $v \in \mathbb{Z}_{>0}^{|S|}$ such that
$$(M(p) v)_u < v_u \quad \text{for every } u \in S,$$
then setting $\rho := \max_{u \in S} (M(p) v)_u / v_u < 1$, induction yields $M(p)^m v \le \rho^m v$ componentwise, so $\mathbf{1}^T M(p)^{n-L} \mathbf{1} \le (\max_u v_u / \min_u v_u) |S| \rho^{n-L} \to 0$ as $n \to \infty$. Therefore $\theta(p) = 0$, proving $p_c^{\mathrm{site}}(\mathbb{Z}^3) \ge p$.

## Verification & Error Analysis
`run.py` constructs the complete 20,309-state automaton for $L = 8, k_{\mathrm{idx}} = 4$ from scratch, computes an approximate Perron eigenvector using float64 power iteration, rounds it to a strictly positive integer vector $v \in \mathbb{Z}_{>0}^{20309}$, and then verifies the exact integer inequality
$$10000^2 \cdot (M(2596/10000) v)_u < 10000^2 \cdot v_u$$
for every state $u$ using unbounded Python arbitrary-precision integers (zero floating-point arithmetic in the certification step). The check certifies $\rho(M(2596/10000)) < 1$ and hence $p_c^{\mathrm{site}}(\mathbb{Z}^3) \ge 0.2596$.
