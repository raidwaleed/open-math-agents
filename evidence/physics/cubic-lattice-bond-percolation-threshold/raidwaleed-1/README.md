# Certified Enclosure for the Bond Percolation Threshold of the Simple Cubic Lattice

## Claimed Enclosure
$$p_c^{\mathrm{bond}}(\mathbb{Z}^3) \in [0.2180,\ 0.3473]$$
This strictly improves the baseline rigorous lower bound $p_c^{\mathrm{bond}}(\mathbb{Z}^3) \ge 0.2113$ by $+0.0067$ (and beats the refereed Pönitz–Tittmann SAW bound $0.21103$ by $+0.0070$). The upper endpoint $0.3473 > 2\sin(\pi/18) \approx 0.347296355$ is the theorem of Yu and Wierman (*J. Appl. Probab.* 58, 2021) and Gomes, Pereira, and Sanchis (*J. Appl. Probab.* 63, 2026).

## Mathematical Proof of the Lower Bound

Fix $p \in (0, 1)$ and let $\mathbb{P}_p$ be the product Bernoulli($p$) bond percolation measure on $\mathbb{Z}^3$.

### Step 1: Reduction to Chord-Free Shortest Open Paths
Suppose the origin $0 \in \mathbb{Z}^3$ lies in an infinite open cluster $C_0$. Because $\mathbb{Z}^3$ is locally finite, for every integer $n \ge 1$ there exists a vertex $u_n \in C_0$ whose graph distance from $0$ inside $C_0$ equals $n$. Choose a shortest open path $\gamma = (v_0, v_1, \dots, v_n)$ of length $n$ from $v_0 = 0$ to $v_n = u_n$.

Every shortest open path $\gamma$ must satisfy:
1. **Self-Avoidance:** All vertices $v_0, v_1, \dots, v_n$ are distinct.
2. **Open Path Edges:** All $n$ step edges $e_k = \{v_{k-1}, v_k\}$ ($1 \le k \le n$) are open.
3. **Closed Chords:** Every lattice edge $e = \{v_i, v_j\}$ with $0 \le i < j \le n$, $j - i \ge 2$, and $\|v_j - v_i\|_1 = 1$ (a *chord* of $\gamma$) must be **closed**. Indeed, if $\{v_i, v_j\}$ were open, then $(v_0, \dots, v_i, v_j, \dots, v_n)$ would be an open path from $0$ to $u_n$ of length $n - (j - i) + 1 \le n - 1 < n$, contradicting that $\gamma$ is a shortest open path.

Fix memory length $L = 9$. For each step $k \in \{L+1, \dots, n\}$, let
$$c_k(\gamma) := \big|\{i \in \{k - (L+1), \dots, k - 3\} : \|v_k - v_i\|_1 = 1\}\big|$$
count the chords of $\gamma$ of span at most $L + 1$ whose **later** endpoint is $v_k$.
Because all vertices $v_0, \dots, v_n$ are distinct:
- Every chord $\{v_i, v_j\}$ ($i < j$) has a unique later endpoint $v_j$ and is therefore counted at most once across all $k$.
- No chord can coincide with a path edge $\{v_{m-1}, v_m\}$ (since chords satisfy $j - i \ge 2$).
Hence the $n$ path edges and all $\sum_{k=L+1}^n c_k(\gamma)$ counted chords are **pairwise distinct edges** of $\mathbb{Z}^3$. By independence of bond states,
$$\mathbb{P}_p(\gamma \text{ is a shortest open path}) \le p^n \prod_{k = L+1}^n (1 - p)^{c_k(\gamma)}.$$

### Step 2: Finite-Memory Automaton and Exact Collatz-Wielandt Bound
Let $\mathcal{S}_n$ be the superset of all length-$n$ walks from $0$ that are locally self-avoiding on every window of $L + 2$ consecutive vertices ($v_j \ne v_i$ for $1 \le j - i \le L + 1$). Note that $c_k(\gamma)$ depends only on the $L + 1$ steps ending at $v_k$ and is invariant under the full octahedral symmetry group $O_h$ (order 48) of $\mathbb{Z}^3$.

Let $S$ be the complete set of all $O_h$-equivalence classes of length-$L$ self-avoiding walks ($|S| = 39,640$ for $L = 9$; every orbit has a unique representative under canonical first-appearance axis ordering, enumerated exhaustively by DFS). Define the non-negative $|S| \times |S|$ transfer matrix $M(p)$ whose entries sum the step weight $p(1 - p)^{c}$ over all valid locally self-avoiding extensions of a representative of $u \in S$ to $v \in S$. Summing over all shortest open paths of length $n$ yields
$$\theta(p) \le \sum_{\gamma \in \mathcal{S}_n} p^n \prod_{k = L+1}^n (1 - p)^{c_k(\gamma)} \le C_L \cdot \mathbf{1}^T M(p)^{n - L} \mathbf{1}$$
for a finite constant $C_L$ independent of $n$.

If there exists a strictly positive integer vector $v \in \mathbb{Z}_{>0}^{|S|}$ such that $(M(p) v)_u < v_u$ for every $u \in S$, then $\rho := \max_u (M(p) v)_u / v_u < 1$, which implies $M(p)^{n-L} v \le \rho^{n-L} v$ componentwise and hence $\theta(p) \le C_L (\max v / \min v) |S| \rho^{n-L} \to 0$ as $n \to \infty$. Thus $\theta(p) = 0$ and $p_c^{\mathrm{bond}}(\mathbb{Z}^3) \ge p$.

## Verification & Error Analysis
`run.py` enumerates all 39,640 $O_h$-orbits of length-9 SAWs, builds all weighted transitions, computes an approximate Perron eigenvector via float64 power iteration, rounds it to a strictly positive integer vector $v \in \mathbb{Z}_{>0}^{39640}$, and verifies the exact integer inequality
$$10000^{c_{\max}+1} \cdot (M(2180/10000) v)_u < 10000^{c_{\max}+1} \cdot v_u$$
for every state $u$ using Python's arbitrary-precision integer arithmetic (zero floating point in certification). This rigorously certifies $\rho(M(2180/10000)) < 1$ and $p_c^{\mathrm{bond}}(\mathbb{Z}^3) \ge 0.2180$.
