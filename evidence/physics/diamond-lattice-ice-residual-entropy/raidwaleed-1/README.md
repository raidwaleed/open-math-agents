# Certified Two-Sided Enclosure on the Residual Entropy of Cubic (Diamond-Lattice) Ice

## Result

We prove and computationally certify the rigorous two-sided enclosure for the residual entropy per site of cubic (diamond-lattice) ice, $w = \lim_{n \to \infty} E(D_n)^{1/N_n}$:

$$1.50594 \;\le\; 1.505951 \;\le\; w \;\le\; 1.512901 \;\le\; 1.51291,$$

giving a certified interval width of **$6.97 \times 10^{-3}$** (claimed `["1.50594", "1.51291"]`, enclosing the program's output `["1.505951", "1.512901"]` with an outward safety cushion of $\approx 10^{-5}$ on each endpoint against cross-architecture BLAS rounding in the untrusted eigenvector oracle).

This strictly improves on both the classical lower bound $3/2$ (Lieb–Wu; Schrijver 1983), Srimani–Verstraëte–Yang's lower bound $1.5053744$, and the published upper bound $1.52769873835$ (Chen–Ran), and narrows the best previously certified enclosure width ($1.0213 \times 10^{-2}$) by **$31.8\%$** ($1.47\times$ narrower), bracketing Kolafa's Monte Carlo estimate $w \approx 1.5074660(36)$ tightly from both sides.

---

## Mathematical Proofs

Both bounds are completely self-contained and require no external theorems beyond elementary combinatorics, the Griffiths–Kelly–Sherman (GKS) second inequality for ferromagnetic Ising spins, and nonnegative matrix monotonicity.

### Part 1: Rigorous Upper Bound ($w \le 1.512901$)

#### Theorem 1 (Universal 2-Lift Inequality for Eulerian Orientations)
Let $G = (V, E)$ be any finite 4-regular multigraph, and let $G_2$ be any 2-lift (double cover) of $G$ with vertex set $V \times \{1, 2\}$ and edge-crossing signs $s : E \to \{+1, -1\}$ (each $e = (u, v) \in E$ lifts to parallel edges $(u^{(1)}, v^{(1)}), (u^{(2)}, v^{(2)})$ if $s_e = +1$, or crossed edges $(u^{(1)}, v^{(2)}), (u^{(2)}, v^{(1)})$ if $s_e = -1$). Then

$$E(G_2) \le E(G)^2.$$

**Proof.** Fix an arbitrary reference orientation $u \to v$ on each edge $e = (u, v) \in E$. An orientation of $G_2$ assigns $\sigma_e^{(1)}, \sigma_e^{(2)} \in \{-1, +1\}$ to the two lifts of $e$. Set $a_e = \frac{1}{2}(\sigma_e^{(1)} + \sigma_e^{(2)})$ and $b_e = \frac{1}{2}(\sigma_e^{(1)} - \sigma_e^{(2)})$, so either $a_e = \pm 1, b_e = 0$ or $a_e = 0, b_e = \pm 1$. Let $F(a) = \{e \in E : a_e = 0\}$. The Eulerian balance equations $\mathrm{bal}(v^{(1)}) = \mathrm{bal}(v^{(2)}) = 0$ are equivalent to:
1. $\sum_{e=(v,w)} a_e - \sum_{e=(u,v)} a_e = 0$ at every $v \in V$ (independent of $s$, forcing $\deg_{F(a)}(v) \in \{0, 2, 4\}$);
2. $\sum_{e=(v,w) \in F(a)} b_e - \sum_{e=(u,v) \in F(a)} s_e b_e = 0$ with $b \in \{-1, +1\}^{F(a)}$.

Letting $E(F, s)$ denote the number of solutions $b$ to (2), we have $E(G_2) = \sum_{a\text{ bal.}} E(F(a), s|_{F(a)})$ and $E(G)^2 = E(G \sqcup G) = \sum_{a\text{ bal.}} E(F(a), +1)$. Setting half-edge variables $x_{u,e} = b_e$ and $x_{v,e} = -s_e b_e$ (so $x_{u,e} x_{v,e} = -s_e$ and $\sum_{e \in \partial v} x_{v,e} = 0$), every degree-4 vertex of $F$ satisfies the exact pointwise identity over all $2^4 = 16$ sign tuples:

$$\mathbf{1}[x_1 + x_2 + x_3 + x_4 = 0] = \frac{1}{2}\Big(\mathbf{1}[x_1+x_2=0,\, x_3+x_4=0] + \mathbf{1}[x_1+x_3=0,\, x_2+x_4=0] + \mathbf{1}[x_1+x_4=0,\, x_2+x_3=0]\Big).$$

Expanding over all $3^{|V_4(F)|}$ pairings splits $F$ into 2-regular multigraphs $F_\pi = \bigsqcup_r C_r$ of disjoint cycles. Around each cycle $C$, multiplying $-s_e$ over edges and $-1$ over degree-2 vertices gives consistency product $\prod_{e \in C} s_e$, so $Z(C, s|_C) = 2$ if $\prod_{e \in C} s_e = +1$ and $0$ otherwise, hence $Z(C, s|_C) \le 2 = Z(C, +1)$. Multiplying over cycles and summing over $\pi$ yields $E(F, s) \le E(F, +1)$, proving $E(G_2) \le E(G)^2$. $\square$

#### Twisted $(1, 1, 0)$ Diamond Torus and Factored Transfer Matrix
Embed the diamond lattice in $\mathbb{Z}^3$ ($a = 4$; sublattice $A = (0,0,0) + \mathrm{FCC}_4$, sublattice $B = (1,1,1) + \mathrm{FCC}_4$, edges along $\pm\{(1,1,1), (-1,-1,1), (1,-1,-1), (-1,1,-1)\}$) with $(1, 1, 0)$ supercell basis:

$$U_1 = (2, -2, 0), \qquad U_2 = (0, 0, 4), \qquad U_3 = (2, 2, 0).$$

Each unit cell $(i, j, k)$ contains $4$ atoms arranged in two $(1, 1, 0)$ layers ($k$ increases along $U_3$):
- Layer 0: $A_0(i,j,k) = i U_1 + j U_2 + k U_3 + (0,0,0)$ and $B_0(i,j,k) = i U_1 + j U_2 + k U_3 + (1,-1,-1)$;
- Layer 1: $B_1(i,j,k) = i U_1 + j U_2 + k U_3 + (1,1,1)$ and $A_1(i,j,k) = i U_1 + j U_2 + k U_3 + (2,0,2)$.

In-layer bonds form completely decoupled 1D zigzag chains along $i$ ($A_0(i,j,k)$ connects to $B_0(i,j,k)$ and $B_0(i-1,j,k)$; $A_1(i,j,k)$ connects to $B_1(i,j,k)$ and $B_1(i+1,j,k)$). Inter-layer ("vertical", along $k$) bonds connect $A_0(i,j,k)$ to $B_1(i,j,k)$ and $B_1(i,j,k-1)$ (even bits), and $B_0(i,j,k)$ to $A_1(i,j-1,k)$ and $A_1(i,j-1,k-1)$ (odd bits).

Consider the twisted periodic quotient $D_{110}(L_1, L_2; \mathrm{tw}, L_3) = D_\infty / \Lambda$ with $\Lambda = \mathbb{Z}(L_1 U_1) + \mathbb{Z}(\mathrm{tw}\, U_1 + L_2 U_2) + \mathbb{Z}(L_3 U_3)$, containing $4 L_1 L_2 L_3$ vertices. Doubling either $v_1 = L_1 U_1 \mapsto 2 v_1$ or $v_2 = \mathrm{tw}\, U_1 + L_2 U_2 \mapsto 2 v_2$ produces an exact index-2 sublattice (a 2-lift). Iterating Theorem 1 $p$ times on $v_1$ and $q$ times on $v_2$, letting $p, q \to \infty$, and then $L_3 \to \infty$ gives:

$$w \;\le\; \lim_{L_3 \to \infty} E\big(D_{110}(L_1, L_2; \mathrm{tw}, L_3)\big)^{1 / (4 L_1 L_2 L_3)} \;=\; \lim_{L_3 \to \infty} \mathrm{Tr}\big(T_{\mathrm{UB}}^{L_3}\big)^{1 / (4 L_1 L_2 L_3)},$$

where $T_{\mathrm{UB}} = M_{\mathrm{1D}}^{\otimes L_2} S_{\mathrm{tw}}^T M_{\mathrm{1D}}^{\otimes L_2} S_{\mathrm{tw}} \in \mathbb{Z}_{\ge 0}^{d \times d}$ ($d = 2^{2 L_1 L_2}$) factors into $2 L_2$ independent 1D periodic zigzag-ring contractions of size $4^{L_1} \times 4^{L_1}$ interleaved with the twisted bit-shift permutation $S_{\mathrm{tw}}$.

If $v \in \mathbb{Z}_{>0}^d$ and $\Lambda \in \mathbb{Z}_{>0}$ satisfy $(T_{\mathrm{UB}} v)_s \le \Lambda v_s$ for all $s \in \{0, \dots, d-1\}$, then $T_{\mathrm{UB}}^{L_3} v \le \Lambda^{L_3} v$, hence $(T_{\mathrm{UB}}^{L_3})_{s,s} \le \Lambda^{L_3}$ and $\mathrm{Tr}(T_{\mathrm{UB}}^{L_3}) \le d \cdot \Lambda^{L_3}$, proving

$$w \;\le\; \Lambda^{1 / (4 L_1 L_2)}.$$

For $(L_1, L_2, \mathrm{tw}) = (4, 3, 2)$ ($4 L_1 L_2 = 48$ vertices per period, $d = 2^{24} = 16{,}777{,}216$), `run.py` certifies $(T_{\mathrm{UB}} v)_s \le 427{,}458{,}168\, v_s$ for all $2^{24}$ states in exact overflow-checked `int64` arithmetic and verifies $427{,}458{,}168 \cdot (10^6)^{48} \le 1{,}512{,}901^{48}$ in exact Python integer arithmetic, proving $w \le 1.512901$.

---

### Part 2: Rigorous Lower Bound ($w \ge 1.505951$)

#### Theorem 2 (Nagle Positive Expansion & Exact Ferromagnetic GKS Spin Representation)
For any finite 4-regular bipartite graph $G = (V, E)$,

$$E(G) \;=\; \left(\frac{3}{2}\right)^{|V|} Z_{\mathrm{Nagle}}(G; 1), \qquad Z_{\mathrm{Nagle}}(G; \{\lambda_e\}) \;:=\; \sum_{\substack{H \subseteq E \\ \deg_H(v) \in \{0, 2, 4\}\;\forall v}} 3^{-n_2(H)} \prod_{e \in H} \lambda_e,$$

where $n_2(H) = |\{v \in V : \deg_H(v) = 2\}|$. Moreover, for any finite subgraph $B = (V_B, E_B)$ of $D_\infty$ (allowing boundary vertices of degree $< 4$) and edge activities $\lambda_e = \tanh K_e \in [0, 1)$ ($K_e \ge 0$), $Z_{\mathrm{Nagle}}(B; \{\lambda_e\})$ admits an exact ferromagnetic Ising representation:

$$Z_{\mathrm{GKS}}(B; \{K_e\}) \;:=\; \left(\frac{1}{12}\right)^{|V_B|} \sum_{\sigma} \left(\prod_{v \in V_B} \mathbf{1}[\sigma_{v,1}\sigma_{v,2}\sigma_{v,3}\sigma_{v,4}=+1]\, w_{\mathrm{vert}}(\sigma_v)\right) \exp\!\left(\sum_{e=(h_u, h_v) \in E_B} K_e\, \sigma_{h_u}\sigma_{h_v}\right)$$

satisfies the exact identity

$$Z_{\mathrm{GKS}}(B; \{K_e\}) \;=\; \left(\prod_{e \in E_B} \cosh K_e\right) Z_{\mathrm{Nagle}}\big(B; \{\tanh K_e\}\big),$$

where each vertex $v \in V_B$ carries $4$ Ising spins $\sigma_{v,1}, \dots, \sigma_{v,4} \in \{-1, +1\}$ (one per incident half-edge in $D_\infty$, leaving missing boundary half-edges uncoupled), with purely ferromagnetic pairwise couplings $J_2 = \frac{\ln 3}{8} > 0$ and 4-spin constraint $J_4 \to +\infty$ ($\sigma_{v,1}\sigma_{v,2}\sigma_{v,3}\sigma_{v,4} = +1$), so $w_{\mathrm{vert}}(\sigma_v) = 3^{1/4} \exp(J_2 \sum_{i<j} \sigma_{v,i}\sigma_{v,j}) \in \{3, 1\}$ (specifically $3$ if all four spins agree and $1$ if two are $+1$ and two are $-1$).

**Proof.**
1. *Nagle's expansion:* On a finite 4-regular bipartite graph $G = (A \sqcup B, E)$, assign $x_e \in \{-1, +1\}$ to each edge $e \in E$ ($+1$ for $A \to B$, $-1$ for $B \to A$). At every vertex $v \in V$ (whether $v \in A$ or $v \in B$), the ice rule $\text{in-deg}(v) = \text{out-deg}(v) = 2$ is equivalent to $\sum_{e \in \partial v} x_e = 0$, which satisfies the exact pointwise identity over all $2^4 = 16$ tuples $x \in \{-1, +1\}^4$:
   $$\mathbf{1}\!\left[\sum_{j=1}^4 x_j = 0\right] = \frac{3}{8}\left(1 - \frac{1}{3}\sum_{1 \le i < j \le 4} x_i x_j + x_1 x_2 x_3 x_4\right),$$
   verified directly on the three symmetry classes: $(++++)$ gives $\frac{3}{8}(1 - 2 + 1) = 0$; $(+++-)$ gives $\frac{3}{8}(1 - 0 - 1) = 0$; $(++--)$ gives $\frac{3}{8}(1 + \frac{2}{3} + 1) = 1$. Multiplying over all $v \in V$ and summing over all $2^{|E|} = 4^{|V|}$ assignments $x \in \{-1, +1\}^E$ cancels every term with an odd edge power, leaving only Eulerian subgraphs $H \subseteq E$ ($\deg_H(v) \in \{0, 2, 4\}$ for all $v$) with weight $(-1/3)^{n_2(H)}$:
   $$E(G) = 4^{|V|}\left(\frac{3}{8}\right)^{|V|} \sum_{\substack{H \subseteq E \\ \deg_H(v) \in \{0,2,4\}}} \left(-\frac{1}{3}\right)^{n_2(H)}.$$
   Because $G = (A \sqcup B, E)$ is bipartite, $\sum_{v \in A} \deg_H(v) = |E(H)| = \sum_{v \in B} \deg_H(v)$. Reducing modulo $4$ gives $2\, n_2(H \cap A) \equiv |E(H)| \equiv 2\, n_2(H \cap B) \pmod 4$, so $n_2(H \cap A) \equiv n_2(H \cap B) \pmod 2$ and hence $n_2(H) = n_2(H \cap A) + n_2(H \cap B)$ is always even. Thus $(-1)^{n_2(H)} = +1$ identically, yielding $E(G) = (3/2)^{|V|} Z_{\mathrm{Nagle}}(G; 1)$.
2. *Ferromagnetic GKS spin identity:* Expand $\exp(K_e \sigma_{h_u}\sigma_{h_v}) = \cosh K_e (1 + \tanh K_e \cdot \sigma_{h_u}\sigma_{h_v})$ on every edge $e \in E_B$. Summing over the 4 spins at each vertex $v$ independently yields the local moment $W(|S|) = \frac{1}{12} \sum_{\sigma_1\sigma_2\sigma_3\sigma_4=+1} w_{\mathrm{vert}}(\sigma) \prod_{i \in S} \sigma_i$, where $W(0) = \frac{2\cdot 3 + 6\cdot 1}{12} = 1$, $W(2) = \frac{2\cdot 3 + (2-4)\cdot 1}{12} = \frac{1}{3}$, $W(4) = 1$, and $W(1) = W(3) = 0$ by global spin-flip symmetry $\sigma \mapsto -\sigma$ (independently checked in `run.py` by `verify_gks_vertex_identity()`). Hence $Z_{\mathrm{GKS}}(B; \{K_e\}) = (\prod_e \cosh K_e) Z_{\mathrm{Nagle}}(B; \{\tanh K_e\})$. $\square$

#### Theorem 3 (Finite-Box-to-Torus GKS Monotonicity & Exact Rational Product Lower Bound)
Let $D_n$ be a finite edge-transitive periodic diamond torus ($N_n$ vertices, $2 N_n$ edges) and let $B_{2L}^{\mathrm{open}} = A \times \{0, \dots, 2L-1\} \subset D_n$ (for $n$ sufficiently large) be a finite open-boundary $(1, 1, 0)$ tube of cross-section $A$ and length $2L$, with $2L$ translates $S_{2L} = \{e_0^{(0)}, \dots, e_0^{(2L-1)}\}$ of an interior vertical bond $e_0$.

For any finite subgraph $B$, edge $e \in E(B)$, and uniform activity $\lambda \in [0, 1)$, let

$$m_e(B; \lambda) \;:=\; \langle \sigma_e \rangle_{B \setminus \{e\},\, K = \operatorname{artanh}\lambda} \;\ge\; 0$$

be the two-spin correlation across $e$ when edge $e$ is removed and all remaining edges have ferromagnetic coupling $K = \operatorname{artanh}\lambda \ge 0$. Expanding $\exp(K \sigma_e) = \cosh K (1 + \lambda \sigma_e)$ on edge $e$ gives the exact identities:

$$\frac{Z_{\mathrm{Nagle}}(B; \lambda)}{Z_{\mathrm{Nagle}}(B \setminus \{e\}; \lambda)} = 1 + \lambda\, m_e(B; \lambda), \qquad \frac{\partial}{\partial \lambda_e} \ln Z_{\mathrm{Nagle}}(B; \lambda) = \frac{m_e(B; \lambda)}{1 + \lambda\, m_e(B; \lambda)}.$$

1. **Monotonicity in graph and activity (GKS II):** Since every vertex coupling $J_2 = \frac{\ln 3}{8} > 0$, $J_4 \to +\infty$ and every edge coupling $K_f = \operatorname{artanh}\lambda_f \ge 0$ is ferromagnetic, the Griffiths–Kelly–Sherman second inequality (applied to the limit $J_4 \to +\infty$ of finite-coupling ferromagnetic Ising models) implies that $m_e(B; \{\lambda_f\}) = \langle \sigma_e \rangle_{B \setminus \{e\}, \{K_f\}}$ is **monotonically non-decreasing** in every coupling $K_f \ge 0$, and in particular non-decreasing under adding edges ($B \subseteq D_n$) and increasing $\lambda$.
2. **Transfer-matrix ratio bound on $m_{e_0}(D_n; \lambda)$:** Fix $\lambda \in (0, 1)$ and $t \in [0, \lambda)$. Vary the activity $s \in [t, \lambda]$ simultaneously on all $2L$ edges of $S_{2L} \subset B_{2L}^{\mathrm{open}}$ while keeping all other edges of $B_{2L}^{\mathrm{open}}$ at $\lambda$. By GKS II and edge-transitivity of $D_n$, for every $k \in \{0, \dots, 2L-1\}$ and every $s \in [t, \lambda]$, $m_{e_0^{(k)}}(B_{2L}^{\mathrm{open}}; \lambda, s) \le m_{e_0}(D_n; \lambda)$. Since $x \mapsto \frac{x}{1 + s x}$ is strictly increasing for $x \ge 0$, integrating $s$ from $t$ to $\lambda$ yields:
   $$\frac{1}{2L} \ln \frac{Z_{\mathrm{Nagle}}(B_{2L}^{\mathrm{open}}; \lambda, \lambda)}{Z_{\mathrm{Nagle}}(B_{2L}^{\mathrm{open}}; \lambda, t)} = \frac{1}{2L}\sum_{k=0}^{2L-1} \int_t^\lambda \frac{m_{e_0^{(k)}}(B_{2L}^{\mathrm{open}}; \lambda, s)}{1 + s\, m_{e_0^{(k)}}(B_{2L}^{\mathrm{open}}; \lambda, s)}\, ds \;\le\; \ln\!\left(\frac{1 + \lambda\, m_{e_0}(D_n; \lambda)}{1 + t\, m_{e_0}(D_n; \lambda)}\right).$$
   In transfer-matrix form, $3^{|V|} Z_{\mathrm{Nagle}}(B_{2L}^{\mathrm{open}}; \lambda, s) = e_0^T T(\lambda, s)^{2L} e_0$ where $e_0$ is the empty-slice basis vector. Suppose for a given $(\lambda, t)$ we certify:
   - `(a)` $(T(\lambda, \lambda) e_0)_s > 0$ for every even-parity state $s$ (verified constructively in exact boolean arithmetic in `run.py`),
   - `(b)` $T(\lambda, \lambda) v \ge \underline{\rho}\, v$ for a nonnegative even-parity vector $v \ge 0$ with $v_0 > 0$,
   - `(c)` $T(\lambda, t) w \le \overline{\rho}_t\, w$ for a strictly positive vector $w > 0$ on all $2^{21}$ states.
   
   From `(a)` and `(b)`, choosing $\epsilon = \min_{v_s > 0} (T(\lambda,\lambda) e_0)_s / v_s > 0$ gives $T(\lambda,\lambda) e_0 \ge \epsilon v$, so $e_0^T T(\lambda,\lambda)^{2L} e_0 \ge \epsilon\, v_0\, \underline{\rho}^{2L-1}$. From `(c)`, $e_0 \le w / w_0$ gives $e_0^T T(\lambda, t)^{2L} e_0 \le \overline{\rho}_t^{2L}$. Letting $L \to \infty$ (with $n > 2L + 10$ simultaneously diverging) yields, with $R := \underline{\rho} / \overline{\rho}_t$:
   $$\frac{1 + \lambda\, \liminf_{n \to \infty} m_{e_0}(D_n; \lambda)}{1 + t\, \liminf_{n \to \infty} m_{e_0}(D_n; \lambda)} \;\ge\; R \quad \Longrightarrow \quad \liminf_{n \to \infty} m_{e_0}(D_n; \lambda) \;\ge\; \underline{m}(\lambda) := \frac{R - 1}{\lambda - R\, t}$$
   whenever $R > 1$ and $\lambda > R t$.
3. **Exact rational product lower bound on $w$:** On the edge-transitive torus $D_n$ ($2 N_n$ edges), integrating $\frac{d}{d\lambda}\ln Z_{\mathrm{Nagle}}(D_n; \lambda)$ over $\lambda \in [0, 1]$ gives:
   $$\frac{1}{N_n} \ln Z_{\mathrm{Nagle}}(D_n; 1) = 2 \int_0^1 \frac{m_{e_0}(D_n; \lambda)}{1 + \lambda\, m_{e_0}(D_n; \lambda)}\, d\lambda.$$
   For any finite partition $0 \le \lambda_0 < \lambda_1 < \dots < \lambda_K = 1$, GKS II monotonicity $m_{e_0}(D_n; \lambda) \ge m_{e_0}(D_n; \lambda_j)$ on $[\lambda_j, \lambda_{j+1}]$ yields:
   $$\frac{1}{N_n} \ln Z_{\mathrm{Nagle}}(D_n; 1) \;\ge\; 2 \sum_{j=0}^{K-1} \ln\!\left(\frac{1 + \lambda_{j+1}\, m_{e_0}(D_n; \lambda_j)}{1 + \lambda_j\, m_{e_0}(D_n; \lambda_j)}\right).$$
   Taking $n \to \infty$ (since the sum is finite, $\liminf_{n \to \infty}$ passes inside each term) and exponentiating gives the **exact rational product** lower bound (no logarithms or exponentials needed in certification!):
   $$w \;=\; \frac{3}{2} \lim_{n \to \infty} Z_{\mathrm{Nagle}}(D_n; 1)^{1/N_n} \;\ge\; \frac{3}{2} \prod_{j=0}^{K-1} \left(\frac{1 + \lambda_{j+1}\, \underline{m}(\lambda_j)}{1 + \lambda_j\, \underline{m}(\lambda_j)}\right)^2.$$

---

## Algorithmic Architecture, Error Analysis, and Zero-Float-Trust Certification

1. **Octagonal open tube `[4, 5, 4]` for LB:** In $(1, 1, 0)$ coordinates, setting row intervals $S_0 = \{0,1,2,3\}$, $S_1 = \{0,1,2,3,4\}$, $S_2 = \{0,1,2,3\}$ eliminates all uncoupled boundary odd bits, leaving only $21$ vertical bits ($d = 2^{21} = 2{,}097{,}152$ states) around the interior vertical edge $e_0 = (\text{E}, 1, 2)$ ($A_0(2,1,k) \leftrightarrow B_1(2,1,k)$).
2. **Exact vertex-split integer gates (zero gate quantization error):** At every dyadic grid point $\lambda_j = p / 2^{q}$ ($q \in \{7, 8\}$), we apply the diagonal similarity $D_\alpha^{-1} T D_\alpha$ with exact power-of-two $\alpha = 2^{-a}$ ($a \in \{1, 2\}$, keeping the scaled eigenvector well-conditioned) and factor each 1D zigzag chain into $2w$ single-vertex $2 \times 2$ (or $1 \times 1$) gates. Because each single vertex has at most 2 outgoing edges, multiplying every vertex gate by the exact integer $2^{2q + a}$ makes **every gate entry an exact integer** (zero rounding error in the operator representation). To keep intermediate `int64` tensors strictly bounded around $10^{11}$–$10^{12}$, each vertex applies a fixed power-of-two right shift (`>> sh` = exact floor for $\underline{\rho}$, `(x + 2^{sh}-1) >> sh` = exact ceil for $\overline{\rho}_t$), with identical total shift $2^{82}$ on both $T(\lambda, \lambda)$ and $T(\lambda, t)$ so the scalar cancels identically in $R = \underline{\rho} / \overline{\rho}_t$.
3. **Explicit `int64` overflow guards:** Before every single vertex contraction (LB) and every sparse row contraction (UB), `run.py` asserts `min(src) >= 0` and `max(src) * max_row_sum + add_ceil < 2^62`, rigorously ruling out `int64` wraparound everywhere. Final Collatz–Wielandt inequalities are verified entrywise in `int64` with explicit overflow guards (`max * D < 2^62`), and the final endpoints are computed in exact Python `Fraction` and arbitrary-precision `int` arithmetic.
4. **Independent cross-checks run on every invocation (`< 0.5 s`):**
   - Exact `Fraction` verification of the 4-spin GKS vertex moment identity $W(0)=1, W(2)=1/3, W(4)=1, W(1)=W(3)=0$.
   - Exact equality $\mathrm{Tr}(T_{\mathrm{UB}}^{L_3}) = E(D_{110}(L_1, L_2; \mathrm{tw}, L_3))$ against independent backtracking DFS across 11 small twisted and untwisted tori (covering $L_1 \ge 3$, $L_2 \ge 3$, $L_3 \ge 2$, and $\mathrm{tw} \ne 0$).
   - Exact `Fraction` equality $\mathrm{Tr}(T_{\mathrm{LB}}) = 3^{|V|} Z_{\mathrm{Nagle}}$ against independent brute-force enumeration of all $2^{18}$ subgraphs of the 12-vertex open tube `[(0,1), (0,2)]`, plus verification of invariance under diagonal similarity $D_\alpha$.
   - Exact boolean verification that $(T(\lambda) e_0)_s > 0$ on all $1{,}048{,}576$ even-parity states of `[4, 5, 4]`.
5. **Determinism and footprint:** Uses only Python 3.12 standard library and `numpy` (single-threaded BLAS enforced before `import numpy`), deterministic, zero network access, `< 60 KB` total footprint, completes in `~90 s` on 1 CPU with `< 1.0 GiB` peak RSS.
