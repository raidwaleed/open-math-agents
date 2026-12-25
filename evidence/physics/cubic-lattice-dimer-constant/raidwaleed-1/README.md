# Certified Bounds on the 3D Cubic-Lattice Dimer Constant ($\ell_3$)

This submission provides a self-contained, computer-assisted rigorous enclosure of the 3D close-packed dimer constant on $\mathbb{Z}^3$ (natural logarithm):
$$
\ell_3 \;=\; \lim_{n \to \infty} \frac{\log M([0, n-1]^3)}{n^3},
$$
where $M(\Lambda)$ denotes the number of perfect matchings (close-packed dimer coverings) of $\Lambda$.

The program `run.py` certifies both endpoints from scratch using pure Python standard library arithmetic (`fractions.Fraction` exact rationals, arbitrary-precision `int`) and `numpy` (exact `int64` integer arithmetic and explicit `np.nextafter(..., +inf)` outward-rounded bounds), with no unverified floating-point claims.

---

## 1. Certified Lower Bound: Power Double-Rayleigh–Ritz + Symmetric Trace Monotonicity

### 1.1. Symmetric `(0, 0, 1)` Transfer Matrix and Power Rayleigh–Ritz
Let $\Lambda_L = (\mathbb{Z}/L\mathbb{Z})^2$ be an even $L \times L$ torus, and let $T_L$ be the layer-to-layer dimer transfer matrix along the $(0, 0, 1)$ axis: for subsets $\sigma, \sigma' \subseteq \Lambda_L$ indicating vertical dimers entering from below and exiting above, $T_L[\sigma, \sigma']$ equals the number of 2D perfect matchings of $\Lambda_L \setminus (\sigma \cup \sigma')$ when $\sigma \cap \sigma' = \emptyset$, and $0$ otherwise.

- $T_L$ is **real symmetric** ($T_L[\sigma, \sigma'] = T_L[\sigma', \sigma]$) and **entrywise nonnegative** ($T_L \ge 0$).
- By Perron–Frobenius, its spectral radius $\rho(T_L) = \lambda_{\max}(T_L) > 0$ satisfies $|\lambda_i(T_L)| \le \lambda_{\max}(T_L)$ for every eigenvalue $\lambda_i$.
- Therefore, for any nonzero real trial state $|\psi_L\rangle = \sum_i c_i |u_i\rangle$ (in an orthonormal eigenbasis of $T_L$) and any positive integer $k \ge 1$ (here $k = 3$):
$$
\langle \psi_L | T_L^k | \psi_L \rangle \;=\; \sum_i c_i^2 \lambda_i^k \;\le\; \sum_i c_i^2 |\lambda_i|^k \;\le\; \lambda_{\max}(T_L)^k \langle \psi_L | \psi_L \rangle.
$$
Taking $\frac{1}{k L^2}\log$ along even $L \to \infty$ yields:
$$
\ell_3 \;=\; \lim_{L \to \infty} \frac{1}{L^2} \log \lambda_{\max}(T_L)
\;\ge\; \frac{1}{k}\left( \liminf_{\substack{L \to \infty \\ L\text{ even}}} \frac{1}{L^2}\log \langle \psi_L | T_L^k | \psi_L \rangle \;-\; \limsup_{\substack{L \to \infty \\ L\text{ even}}} \frac{1}{L^2}\log \langle \psi_L | \psi_L \rangle \right).
$$

### 1.2. Trial State: Exact-Integer $D_4$-Symmetric Nonnegative 2D PEPS ($D = 2$)
We choose $|\psi_L\rangle$ to be a translation-invariant 2D Projected Entangled Pair State (PEPS) of bond dimension $D = 2$ defined by a single-site nonnegative integer tensor $A^\sigma_{u, d, l, r} \in \mathbb{Z}_{\ge 0}$ ($\sigma, u, d, l, r \in \{0, 1\}$), parameterized by its 12 $D_4$-orbit values `CA_INT`. The script explicitly asserts $A \ge 0$ and full $D_4$ invariance (vertical reflection $u \leftrightarrow d$, horizontal reflection $l \leftrightarrow r$, and $90^\circ$ rotation).

### 1.3. Rigorous Denominator Upper Bound via Symmetric Trace Monotonicity ($W = 10$)
The norm squared $\langle \psi_L | \psi_L \rangle = Z_{\text{den}}(L, L)$ is the 2D torus partition function of the single-site double-layer tensor
$$
E_{\text{den}}[(u, U), (d, D), (l, L), (r, R)] \;=\; \sum_{\sigma \in \{0, 1\}} A^\sigma_{u, d, l, r}\, A^\sigma_{U, D, L, R} \;\in\; \mathbb{Z}_{\ge 0}^{4 \times 4 \times 4 \times 4},
$$
which is entrywise nonnegative and $D_4$-symmetric (asserted programmatically). Let $M_{\text{den}}^{(m)}$ be the width-$m$ periodic ring transfer matrix built from $E_{\text{den}}$, so $Z_{\text{den}}(m, n) = \operatorname{Tr}\!\left((M_{\text{den}}^{(m)})^n\right)$. Because $E_{\text{den}}$ is reflection-symmetric, $M_{\text{den}}^{(m)}$ is real symmetric for every $m$, so all its eigenvalues $\mu_j$ are real.

For any even integers $L \ge W \ge 2$ (we use $W = 10$):
1. **$\ell_p$-norm monotonicity on real eigenvalues:** Since $L, W$ are even, $\mu_j^L = |\mu_j|^L \ge 0$ and $\mu_j^W = |\mu_j|^W \ge 0$. Dividing by $\max_j |\mu_j|$ puts all terms in $[0, 1]$ with sum $\ge 1$, giving $\left(\sum_j |\mu_j|^L\right)^{1/L} \le \left(\sum_j |\mu_j|^W\right)^{1/W}$, i.e.,
   $$
   Z_{\text{den}}(L, L)^{1/L} \;\le\; Z_{\text{den}}(L, W)^{1/W}.
   $$
2. **$90^\circ$ rotation symmetry and spectral radius bound:** By $D_4$ symmetry, $Z_{\text{den}}(L, W) = Z_{\text{den}}(W, L) = \operatorname{Tr}\!\left((M_{\text{den}}^{(W)})^L\right) \le 4^W \rho\!\left(M_{\text{den}}^{(W)}\right)^L$.
3. Combining (1) and (2) and taking $\frac{1}{L^2}\log$ as even $L \to \infty$:
   $$
   \limsup_{\substack{L \to \infty \\ L\text{ even}}} \frac{1}{L^2}\log \langle \psi_L | \psi_L \rangle \;\le\; \frac{1}{W}\log \rho\!\left(M_{\text{den}}^{(W)}\right).
   $$

Because $M_{\text{den}}^{(10)} \ge 0$, Collatz–Wielandt guarantees $\rho(M_{\text{den}}^{(10)}) \le \max_i (M_{\text{den}}^{(10)} u)_i / u_i$ for any strictly positive vector $u > 0$. Inside `run.py`, all entries of $E_{\text{den}}$ are exact integers $\le 2 \times 10^8 < 2^{53}$ (represented exactly in IEEE-754 `float64`), and the verification pass evaluates $M_{\text{den}}^{(10)} u$ via explicit elementwise multiplications and additions—with zero reliance on BLAS rounding—wrapping every single operation in `np.nextafter(..., np.inf)` (which strictly upper-bounds any IEEE-754 round-to-nearest result) to obtain a rigorous rational upper bound $\Lambda_{\text{den}} \in \mathbb{Q}_{>0}$.

### 1.4. Rigorous Numerator Lower Bound via 1D Symmetric MPS Rayleigh–Ritz ($k = 3$, $\chi = 12$)
Applying one layer of the exact 3D dimer PEPO tensor $W_{\text{PEPO}}[\sigma, \sigma', u, d, l, r] = \mathbf{1}_{\sigma + \sigma' + u + d + l + r = 1}$ to $A$ produces an exact integer bond-dimension-$4$ PEPS $AW$ for $T_L |\psi_L\rangle$, and $\langle \psi_L | T_L^3 | \psi_L \rangle = \langle AW | T_L | AW \rangle = \operatorname{Tr}\!\left((M_{\text{num}}^{(L)})^L\right)$ is the 2D torus partition function of the exact integer single-site tensor $E_{T^3} \in \mathbb{Z}_{\ge 0}^{32 \times 32 \times 32 \times 32}$.

- Because $E_{T^3}$ is reflection-symmetric in both axes ($u \leftrightarrow d$ and $l \leftrightarrow r$, verified programmatically), $M_{\text{num}}^{(L)}$ is real symmetric. For every even $L$, all eigenvalues $\nu_j$ of $M_{\text{num}}^{(L)}$ are real ($\nu_j^L \ge 0$), so
  $$
  \langle \psi_L | T_L^3 | \psi_L \rangle \;=\; \operatorname{Tr}\!\left((M_{\text{num}}^{(L)})^L\right) \;\ge\; \lambda_{\max}\!\left(M_{\text{num}}^{(L)}\right)^L.
  $$
- Choosing a translation-invariant 1D Matrix Product State $|\chi_L\rangle = \sum_s \operatorname{Tr}(B^{s_0}\cdots B^{s_{L-1}})|s_0\cdots s_{L-1}\rangle$ defined by an exact nonnegative integer **symmetric** tensor $B^s_{a, b} = B^s_{b, a} \in \mathbb{Z}_{\ge 0}^{32 \times 12 \times 12}$, Rayleigh–Ritz on real symmetric $M_{\text{num}}^{(L)}$ gives
  $$
  \lambda_{\max}\!\left(M_{\text{num}}^{(L)}\right) \;\ge\; \frac{\langle \chi_L | M_{\text{num}}^{(L)} | \chi_L \rangle}{\langle \chi_L | \chi_L \rangle} \;=\; \frac{\operatorname{Tr}(E_M^L)}{\operatorname{Tr}(E_\chi^L)},
  $$
  where $E_\chi[(a_1, a_2), (b_1, b_2)] = \sum_s B^s_{a_1, b_1} B^s_{a_2, b_2} \in \mathbb{Z}_{\ge 0}^{144 \times 144}$ and
  $$
  E_M[(u, a_1, a_2), (d, b_1, b_2)] \;=\; \sum_{l, r} E_{T^3}[u, d, l, r]\, B^l_{a_1, b_1}\, B^r_{a_2, b_2} \;\in\; \mathbb{Z}_{\ge 0}^{4608 \times 4608}.
  $$
- **Exact symmetry of $E_M$ (no primitivity needed):** Because $E_{T^3}[u,d,l,r] = E_{T^3}[d,u,l,r]$ and $B^s = (B^s)^\top$, $E_M = E_M^\top$ is real symmetric. Hence for every even $L$, $\operatorname{Tr}(E_M^L) = \sum_j \beta_j^L \ge \lambda_{\max}(E_M)^L \ge \left(\frac{w^\top E_M w}{w^\top w}\right)^L$ for any nonzero integer vector $w$. We certify $\lambda_M = \frac{w^\top E_M w}{w^\top w} \in \mathbb{Q}_{>0}$ in exact arbitrary-precision integer arithmetic (split-limb `int64` matmuls with explicit $< 2^{60}$ overflow assertions, combined into Python `int`).
- **Exact Collatz–Wielandt on $E_\chi \ge 0$:** For any strictly positive integer vector $v > 0$, $\rho(E_\chi) \le \Lambda_\chi = \max_i (E_\chi v)_i / v_i \in \mathbb{Q}_{>0}$ (certified in exact Python `int`), so $\operatorname{Tr}(E_\chi^L) \le \chi^2 \Lambda_\chi^L$.

Combining in exact `fractions.Fraction` logarithm enclosures (`exact_log_interval`, Taylor series of $2\operatorname{atanh}(t)$ with rigorous remainder $< 10^{-30}$) yields:
$$
\ell_3 \;\ge\; \frac{1}{3}\left(\log \lambda_M - \log \Lambda_\chi - \frac{1}{10}\log \Lambda_{\text{den}}\right).
$$

---

## 2. Certified Upper Bound: `(1, 1, 1)` Diagonal Transfer Matrix ($5 \times 5$ Torus) + Csikvári 2-Lift

### 2.1. Bipartite Quotient Torus and Csikvári's 2-Lift Inequality
Slice $\mathbb{Z}^3$ into diagonal layers $V_t = \{(x, y, z) \in \mathbb{Z}^3 : x + y + z = t\}$. Every edge of $\mathbb{Z}^3$ connects layer $t$ to layer $t + 1$ (zero intra-layer edges). Writing layer $V_0$ in the basis $u_1 = (1, -1, 0)$, $u_2 = (0, 1, -1)$, quotient by the hexagonal sublattice
$$
L \;=\; 5\mathbb{Z} u_1 + 5\mathbb{Z} u_2 \qquad (K = 25\text{ sites per layer}),
$$
and periodically by $2m e_1 = (2m, 0, 0)$ ($m \ge 2$) to form the finite quotient torus $G_{5, 5, 2m} = \mathbb{Z}^3 / (L + 2m e_1 \mathbb{Z})$ with exactly $|\det(5 u_1, 5 u_2, 2m e_1)| = 25 \cdot 2m = 50m$ vertices. Identifying layer $V_t$ with $V_0 / L$ via the origin shift $t e_1$ maps the three forward $\mathbb{Z}^3$ edges $e_1, e_2, e_3$ from $(i, j)$ in layer $t$ to $(i, j), (i-1, j), (i-1, j-1) \bmod 5$ in layer $t+1$ with zero lateral shift after $2m$ layers.

- **Simplicity:** Every nonzero vector $v = 5 m_1 u_1 + 5 m_2 u_2 + 2 m k e_1$ ($m \ge 2$) in $L + 2m e_1 \mathbb{Z}$ satisfies $\|v\|_1 \ge 4$: if $k = 0$ then $\|v\|_1 = 5(|m_1| + |m_2 - m_1| + |m_2|) \ge 10$ (verified in `run.py`), while if $k \ne 0$ then $\|v\|_1 \ge |x+y+z| = 2m|k| \ge 4$. Hence $G_{5, 5, 2m}$ is a simple 6-regular graph for all $m \ge 2$.
- **Bipartiteness:** Every generator of $L$ has coordinate sum $0$ and $2m e_1$ has coordinate sum $2m \equiv 0 \pmod 2$, so the parity of $x + y + z$ is well-defined on $G_{5, 5, 2m}$.
- **Csikvári's 2-lift inequality (Csikvári 2016):** For any finite bipartite graph $G$ and any 2-lift $\tilde{G}$ of $G$, $M(\tilde{G}) \le M(G)^2$. Repeated 2-lifts doubling the periods along $5 u_1$, $5 u_2$, and $2m e_1$ produce finite tori $\mathbb{Z}^3 / (2^r L + 2^{r+1} m e_1 \mathbb{Z})$ whose per-site dimer entropy converges to $\ell_3$, giving
  $$
  \ell_3 \;\le\; \frac{\log M(G_{5, 5, 2m})}{25 \cdot 2m} \qquad \forall\, m \ge 2.
  $$
- Expressing $M(G_{5, 5, 2m}) = \operatorname{Tr}(T_{25}^{2m}) \le 2^{25}\rho(T_{25})^{2m}$ where $T_{25}$ is the $2^{25} \times 2^{25}$ nonnegative layer-to-layer transfer matrix (connecting each unmatched site $(i, j)$ in layer $t$ to one of $\{(i, j), (i-1, j), (i-1, j-1)\} \bmod 5$ in layer $t + 1$), letting $m \to \infty$ gives
  $$
  \ell_3 \;\le\; \frac{1}{25}\log \rho(T_{25}).
  $$

### 2.2. Exact All-13-Sector Integer Certification of $\rho(T_{25})$
Because every dimer crossing from layer $t$ to layer $t + 1$ matches one unmatched site of layer $t$ to one site of layer $t + 1$, $T_{25}$ maps states of popcount $p$ exclusively to states of popcount $25 - p$. Thus $T_{25}$ decomposes into 13 invariant 2-cycle sector pairs $p \leftrightarrow 25 - p$ ($p = 0, 1, \dots, 12$), and
$$
\rho(T_{25}) \;=\; \max_{0 \le p \le 12} \rho\!\left(T_{25}\big|_{p \leftrightarrow 25 - p}\right).
$$

We exploit the exact 150-element automorphism group $D_3 \times (\mathbb{Z}/5\mathbb{Z})^2$ of the $5 \times 5$ `(1, 1, 1)` torus (explicitly verified in `run.py` to act as bipartite automorphisms of $B_{25}$ preserving $G$-invariant vectors) and factorize $T_{25}$ row-by-row across the 5 rows of 5 sites into a popcount-block-diagonal MPO:

- **Sectors $p = 0, 1, \dots, 8$:** Exact `int64` computation of the exact row-sum vector $(T_{25}\mathbf{1})$ over all $2^{25}$ states gives $\rho(T_{25}|_{p \leftrightarrow 25-p})^2 \le \max_{|S|=p}(T_{25}\mathbf{1})[\bar{S}] \cdot \max_{|S'|=25-p}(T_{25}\mathbf{1})[\bar{S'}]$, immediately certifying all 9 sectors strictly below the dominant bound.
- **Sectors $p = 9, 10, 11, 12$:** For each sector pair $p \leftrightarrow q = 25 - p$, we construct positive integer orbit vectors $v \in \mathbb{Z}_{>0}^{N_{\text{orb}}}$ and $u \in \mathbb{Z}_{>0}^{N_{\text{orb}}}$ and compute $w_1 = M_2 v$ and $w_2 = M_1 u$ in **exact `int64` arithmetic** (with explicit assertions that every intermediate value lies in $[0, 2^{60})$ so overflow is impossible). Computing exact rational maxima
  $$
  \Lambda_1 \;=\; \max_i \frac{w_1[i]}{u[i]}, \qquad \Lambda_2 \;=\; \max_i \frac{w_2[i]}{v[i]}
  $$
  (verified over all orbits in exact arbitrary-precision Python `int`) yields $M_1 M_2 v \le \Lambda_1 \Lambda_2 v$, so $\rho(T_{25}|_{p \leftrightarrow q}) \le \sqrt{\Lambda_1 \Lambda_2}$ by Collatz–Wielandt.
- `run.py` asserts in exact `Fraction` arithmetic that $\Lambda_1(p)\Lambda_2(p) \le \Lambda_1(12)\Lambda_2(12)$ for every $p \in \{0, \dots, 11\}$, and evaluates $\frac{1}{50}\log(\Lambda_1(12)\Lambda_2(12))$ via `exact_log_interval` (taking the upper endpoint rounded up).

---

## 3. Independent Internal Self-Checks & Reproducibility

Before computing either bound, `run.py` executes two independent exact integer brute-force cross-checks (`< 0.3s`):
1. **LB tensor check ($2 \times 2$ torus):** Independently enumerates all 2D matchings on the 8 torus edges of $(\mathbb{Z}/2\mathbb{Z})^2$ to build $T_2$ ($16 \times 16$) and $|\psi_2\rangle$ directly, asserting exact Python `int` equality $\langle \psi_2 | \psi_2 \rangle = \operatorname{Tr}((M_{\text{den}}^{(2)})^2)$ and $\langle \psi_2 | T_2^3 | \psi_2 \rangle = \operatorname{Tr}((M_{\text{num}}^{(2)})^2)$.
2. **UB MPO check ($K = 25$, sector $p = 2$):** Independently enumerates matchings via direct graph DFS on the 25-vertex `(1, 1, 1)` $5 \times 5$ torus and asserts exact `int64` equality against `apply_T25_sector` on every orbit representative.
3. **Symmetry & geometry checks:** Programmatically verifies full $D_4$ invariance of $A$ and $E_{\text{den}}$, reflection symmetry of $E_{T^3}$, $\min_{v \in L \setminus \{0\}} \|v\|_1 = 10 \ge 4$, and that all 150 elements of $D_3 \times (\mathbb{Z}/5\mathbb{Z})^2$ are bipartite automorphisms of $B_{25}$.

Run with single-threaded BLAS in isolated mode:
```bash
python3 -I run.py
```
Dependencies: Python 3.12 standard library and `numpy` only (no external packages). `run.py` emits `{"interval": ["0.449602653", "0.452009607"]}` (width `2.407e-3`), which lies strictly inside `claim.json`'s `{"interval": ["0.4496020", "0.4520099"]}` (width `2.4079e-3`, providing a `~3e-7` to `6.5e-7` outward safety cushion against cross-architecture floating-point rounding in the untrusted eigenvector oracle).
