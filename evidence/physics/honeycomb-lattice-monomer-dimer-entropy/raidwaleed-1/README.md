# Certified 144-Digit Enclosure of the Honeycomb Monomer-Dimer Entropy

## Result

We prove rigorously that the per-site monomer-dimer entropy $h_{\mathrm{hc}} = \lim_{m,n\to\infty} \frac{\ln M(m,n)}{mn}$ of the brick-wall honeycomb lattice $H(m,n)$ (with monomer and dimer activities both equal to $1$, natural logarithm, empty matching included) satisfies:

$$
h_{\mathrm{hc}} \in \bigl[\,0.5817003663795695659623630759134246122742584843313226795462524310316519268206187853839241445819578104190359178389201736498985236665325566430041762,\;
0.5817003663795695659623630759134246122742584843313226795462524310316519268206187853839241445819578104190359178389201736498985236665325566430041776\,\bigr].
$$

- **Claimed interval width (`claim.json`):** $1.400000 \times 10^{-144}$ (145 decimal digits; includes $> 1.4 \times 10^{-145}$ outward cross-architecture cushion on both ends around the certified `run.py` interval of width $1.0888 \times 10^{-144}$).
- **Tighter than official literature baseline** (Abért–Csikvári–Hubai 2015, $[0.58170036482,\; 0.58170036794]$, width $3.12 \times 10^{-9}$) by **$2.23 \times 10^{135}\times$**.
- **Tighter than prior best open PR** (`#377388`, width $1.00 \times 10^{-142}$) by **$71.4\times$** (and $7.86 \times 10^{11}\times$ tighter than our prior $\chi = 464$ version).
- **Zero precomputed data:** `run.py` is completely self-contained (`77,423` B), generates its own bond-dimension $\chi = 640$ fixed-point MPS matrices on the fly, and certifies both bounds from scratch with zero trust in floating-point approximations or `libm`.

---

## 1. Brick-Wall Convention and Symmetric Row Transfer Matrix $A_K$

Following the problem specification, $H(m,n)$ has vertices $\{1,\dots,m\}\times\{1,\dots,n\}$, horizontal edges $(i,j)\text{--}(i,j+1)$ for $1\le j<n$, and vertical edges $(i,j)\text{--}(i+1,j)$ for $1\le i<m$ whenever $i+j$ is even. Startup verification (`verify_conventions()`) checks exact brute-force matching counts $M(1,2)=2$, $M(2,3)=18$, $M(2,5)=148$, and $M(4,4)=2679$.

### Single-Row MPO Representation

Partition $H(2p, 2K)$ (with either open or periodic boundary conditions) into single horizontal rows of $2K$ vertices each, separated by cuts across the $K$ vertical edges between consecutive rows. Each vertical edge state $x_r \in \{0,1\}$ ($r=0,\dots,K-1$) indicates whether the $r$-th vertical bond is occupied by a dimer ($1$) or empty ($0$).

Across one horizontal unit cell of two vertices, the horizontal dimer occupancy between cells is carried by a $2$-dimensional bond matrix:
$$
K_0 = \begin{pmatrix} 1 & 1 \\ 1 & 0 \end{pmatrix}, \qquad
K_1 = \begin{pmatrix} 1 & 0 \\ 0 & 0 \end{pmatrix}.
$$
Across a single row ($2K$ vertices, $K$ two-vertex cells), a cell's bottom vertical bond $a \in \{0,1\}$ and top vertical bond $b \in \{0,1\}$ have the $2\times 2$ MPO transfer tensor $W_{a,b} = K_a K_b$:
$$
W_{0,0} = \begin{pmatrix} 2 & 1 \\ 1 & 1 \end{pmatrix}, \quad
W_{0,1} = \begin{pmatrix} 1 & 0 \\ 1 & 0 \end{pmatrix}, \quad
W_{1,0} = \begin{pmatrix} 1 & 1 \\ 0 & 0 \end{pmatrix}, \quad
W_{1,1} = \begin{pmatrix} 1 & 0 \\ 0 & 0 \end{pmatrix}.
$$
Define the $2^K \times 2^K$ raw transfer matrices
$$
T_K(a, b) = \operatorname{Tr}\!\left(\prod_{r=0}^{K-1} W_{a_r, b_r}\right), \qquad
T_K^{\mathrm{open}}(a, b) = e_0^T \left(\prod_{r=0}^{K-1} W_{a_r, b_r}\right) e_0.
$$
Because $K_a^T = K_a$ gives $W_{a,b}^T = W_{b,a}$, reversing the horizontal order via the involution $\pi_K(x_0, x_1, \dots, x_{K-1}) = (x_0, x_{K-1}, \dots, x_1)$ (periodic) and $\pi_K^{\mathrm{open}}(x_0,\dots,x_{K-1}) = (x_{K-1},\dots,x_0)$ (open) yields **strictly positive, real symmetric** single-row transfer matrices:
$$
A_K(a, b) = T_K(\pi_K(a), b) = A_K(b, a) \ge 1, \qquad
A_K^{\mathrm{open}}(a, b) = T_K^{\mathrm{open}}(\pi_K^{\mathrm{open}}(a), b) = A_K^{\mathrm{open}}(b, a) \ge 1.
$$
Since $\pi_K^2 = I$ and $A_K^2 = T_K^T T_K$ (the two-row transfer matrix across $4K$ vertices; likewise $(A_K^{\mathrm{open}})^2 = (T_K^{\mathrm{open}})^T T_K^{\mathrm{open}}$), for every integer $p \ge 1$:
- **Periodic torus $T_{2p, 2K}$:** $M(T_{2p, 2K}) = \operatorname{Tr}(A_K^{2p})$.
- **Open brick-wall $H(2p, 2K)$:** $M(H(2p, 2K)) = e_\emptyset^T (A_K^{\mathrm{open}})^{2p} e_\emptyset$.

Both identities (and the MPS trace identities below) are verified exactly against brute-force graph matching counts in `verify_conventions()` for $K = 2, 3$.

---

## 2. Exact $D$-Symmetric MPS Ansatz and Reduced Transfer Operators

Given a diagonal sign matrix $D = \operatorname{diag}(D_0, \dots, D_{\chi-1})$ with $D_i \in \{+1, -1\}$ and $D_0 = +1$, let $B_0, B_1 \in \mathbb{Q}^{\chi\times\chi}$ be exact dyadic-rational matrices satisfying the **exact $D$-symmetry**
$$
B_a^T = D B_a D \qquad (a \in \{0, 1\}),
$$
which `certify_entropy()` checks bit-for-bit on every integer limb. Define the periodic and open MPS trial vectors $v_K, v_K^{\mathrm{open}} \in \mathbb{R}^{2^K}$ by
$$
v_K(x) = \operatorname{Tr}\!\left(B_{x_0} B_{x_1} \cdots B_{x_{K-1}}\right), \qquad
v_K^{\mathrm{open}}(x) = \bigl(B_{x_0} B_{x_1} \cdots B_{x_{K-1}}\bigr)_{0,0}.
$$
Because $B_a^T = D B_a D$, reversing the product gives
$$
(B_{x_{K-1}} \cdots B_{x_0})^T = D (B_{x_0} \cdots B_{x_{K-1}}) D.
$$
Consequently, $\operatorname{Tr}(B_{\pi_K(x)_0} \cdots B_{\pi_K(x)_{K-1}}) = \operatorname{Tr}(B_{x_0} \cdots B_{x_{K-1}})$ and $(B_{x_{K-1}}\cdots B_{x_0})_{0,0} = (B_{x_0}\cdots B_{x_{K-1}})_{0,0}$ (since $D_0 = +1$). Thus $v_K$ and $v_K^{\mathrm{open}}$ are invariant under $\pi_K$ and $\pi_K^{\mathrm{open}}$, yielding the exact operator trace identities for all $K \ge 1$:
$$
\|v_K\|_2^2 = \operatorname{Tr}(E_0^K), \qquad
v_K^T A_K v_K = \operatorname{Tr}(E_1^K), \qquad
\|A_K v_K\|_2^2 = \operatorname{Tr}(E_2^K),
$$
and for the open strip:
$$
\|v_K^{\mathrm{open}}\|_2^2 = (e_0 \otimes e_0)^T E_0^K (e_0 \otimes e_0), \qquad
(v_K^{\mathrm{open}})^T A_K^{\mathrm{open}} v_K^{\mathrm{open}} = (e_0 \otimes e_0 \otimes e_0)^T E_1^K (e_0 \otimes e_0 \otimes e_0),
$$
where the three reduced transfer operators are:
$$
E_0 = \sum_{a \in \{0,1\}} B_a \otimes B_a, \qquad
E_1 = \sum_{a,b \in \{0,1\}} W_{a,b} \otimes B_a \otimes B_b, \qquad
E_2 = \sum_{a,c \in \{0,1\}} M^{(2)}_{a,c} \otimes B_a \otimes B_c,
$$
with $M^{(2)}_{a,c} = \sum_{b \in \{0,1\}} W_{a,b} \otimes W_{c,b} \in \mathbb{Z}^{4\times 4}$.

### Exact Biorthogonal Left Eigenvectors and Half-Step Inner Products

Because $B_a^T = D B_a D$ and $W_{a,b}^T = W_{b,a}$, the transposes $E_0^T, E_1^T, E_2^T$ are explicitly similar to $E_0, E_1, E_2$ via involutive/positive intertwiners:
1. **$E_0$:** $(D \otimes D) E_0 (D \otimes D) = E_0^T$. Given any symmetric approximate right eigenmatrix $R_0 = R_0^T \in \mathbb{R}^{\chi\times\chi}$ (asserted bit-for-bit in `certify_entropy()`), setting $L_0 = D R_0 D$ yields $\|E_0^T(L_0) - \hat\theta_0 L_0\|_F = \|E_0(R_0) - \hat\theta_0 R_0\|_F$ identically, and
   $$
   \langle L_0, E_0(R_0) \rangle = \sum_{a \in \{0,1\}} \operatorname{Tr}\!\bigl((D M_a D) M_a\bigr), \qquad M_a = B_a R_0.
   $$
2. **$E_1$:** Defining the transpose-swap involution $\mathcal{T}_1(R_1)[s] = D R_1[s]^T D$ ($s \in \{0,1\}$), we have $E_1^T \circ \mathcal{T}_1 = \mathcal{T}_1 \circ E_1$ identically for all $R_1$. Hence $L_1 = \mathcal{T}_1(R_1)$ satisfies $\|E_1^T(L_1) - \hat\theta_1 L_1\|_F = \|E_1(R_1) - \hat\theta_1 R_1\|_F$ identically, and
   $$
   \langle L_1, E_1(R_1) \rangle = \sum_{k \in \{0,1\}} \operatorname{Tr}\!\bigl((D Z_k D) Z_k\bigr), \qquad
   Z_0 = (R_1[0] + R_1[1]) B_0^T + R_1[0] B_1^T,\; Z_1 = R_1[0] B_0^T.
   $$
3. **$E_2$:** Defining $S_2 = K_0 \otimes K_0 + K_1 \otimes K_1 \in \mathbb{Z}^{4\times 4}$ (acting on the $2\times 2$ auxiliary index $(i,j)$), we have $M^{(2)}_{a,c} = (K_a \otimes K_c) S_2$ with $K_a^T = K_a$ and $S_2^T = S_2$, hence the exact intertwiner identity $(M^{(2)}_{a,c})^T S_2 = S_2 (K_a \otimes K_c) S_2 = S_2 M^{(2)}_{a,c}$. Setting $L_2 = D (S_2 R_2) D$ therefore yields $E_2^T(L_2) = D S_2 (E_2(R_2)) D$ identically. Since $\|S_2\|_2 \le \|S_2\|_F = \sqrt{12} < 4$, we obtain the exact bound $\|E_2^T(L_2) - \hat\theta_2 L_2\|_2 \le 4 \|E_2(R_2) - \hat\theta_2 R_2\|_2$. Moreover, for any candidate $R_2$ satisfying $\Phi$-symmetry $R_2[i, j]^T = R_2[j, i]$ ($R_2[0,0]^T = R_2[0,0]$, $R_2[1,1]^T = R_2[1,1]$, $R_2[0,1]^T = R_2[1,0]$, all asserted bit-for-bit in `certify_entropy()`), $P = S_2 R_2$ satisfies $P_{i,j}^T = P_{j,i}$, yielding the exact half-step inner product
   $$
   \langle L_2, E_2(R_2) \rangle = \sum_{i,j \in \{0,1\}} \operatorname{Tr}\!\bigl((D Q_{j,i} D) Q_{i,j}\bigr),
   $$
   where $Q_{i,0} = (P_{i,0} + P_{i,1}) B_0^T + P_{i,0} B_1^T$ and $Q_{i,1} = P_{i,0} B_0^T$. All three intertwiner and half-step inner-product identities are also verified in exact integer arithmetic at startup in `verify_conventions()`.

All three half-step inner products compute the exact numerator $\langle L_j, E_j(R_j)\rangle$ in full $31$-limb exact integer arithmetic (`int64` accumulations with explicit range/integrality assertions, then exact Python `int`) using only half-step products ($2L-1$ limbs).

---

## 3. Theorems Certified by `run.py`

### Theorem 1 (Lower Bound via Open-Strip Supermultiplicativity, $K \to \infty$)

Deleting the seam edges between $r$ copies of $H(2p, 2K)$ placed side-by-side gives $M(H(2p, 2K))^r \le M(H(2p, 2rK))$ for every $p, K, r \ge 1$. Taking $\frac{1}{4prK}\ln(\cdot)$ as $p \to \infty$ (where $\frac{1}{2p}\ln(e_\emptyset^T (A_K^{\mathrm{open}})^{2p} e_\emptyset) \to \ln\rho(A_K^{\mathrm{open}})$ since $A_K^{\mathrm{open}}$ is strictly positive symmetric) and $r \to \infty$ proves:
$$
\frac{\ln\rho(A_K^{\mathrm{open}})}{2K} \le h_{\mathrm{hc}} \qquad \text{for every finite } K \ge 1.
$$
By the Rayleigh–Ritz theorem on real symmetric $A_K^{\mathrm{open}}$ with trial vector $v_K^{\mathrm{open}}$,
$$
\rho(A_K^{\mathrm{open}}) \ge \frac{(v_K^{\mathrm{open}})^T A_K^{\mathrm{open}} v_K^{\mathrm{open}}}{\|v_K^{\mathrm{open}}\|_2^2}
= \frac{(e_0 \otimes e_0 \otimes e_0)^T E_1^K (e_0 \otimes e_0 \otimes e_0)}{(e_0 \otimes e_0)^T E_0^K (e_0 \otimes e_0)}.
$$
We certify (Theorem 3 below) that $E_0$ and $E_1$ each have a simple dominant real eigenvalue $\theta_j \in [\theta_j^{\mathrm{lo}}, \theta_j^{\mathrm{hi}}]$ strictly separated from the rest of the spectrum ($|\lambda_i| \le \rho_j < \theta_j^{\mathrm{lo}}$), and that the dominant rank-$1$ spectral projections satisfy $|(R_0)_{0,0}| > \max(U_0, V_0)$ and $|(R_1[0])_{0,0}| > \max(U_1, V_1)$. Because $D_0 = +1$ gives $(L_0)_{0,0} = (R_0)_{0,0}$ and $(L_1[0])_{0,0} = (R_1[0])_{0,0}$, both left and right true overlaps have the same nonzero sign, while $\langle l_j, r_j \rangle \ge \operatorname{den}_j - V_j U_j > 0$. Thus the dominant coefficients $(e_0^T r_j)(l_j^T e_0) / (l_j^T r_j)$ are strictly positive for $j = 0, 1$, so taking $K \to \infty$ yields with **zero finite-size error**:
$$
h_{\mathrm{hc}} \ge \frac{1}{2}\ln\!\left(\frac{\theta_1^{\mathrm{lo}}}{\theta_0^{\mathrm{hi}}}\right).
$$

### Theorem 2 (Upper Bound via Bipartite 2-Lift + Temple's Inequality at $K = 640$)

By the bipartite 2-lift inequality for monomer-dimer matching polynomials (Ruozzi 2012; Csikvári 2016), any $r$-fold covering $G'$ of a bipartite graph $G$ satisfies $M(G') \le M(G)^r$. Applying this to the honeycomb torus $T_{2p, 2K}$ (of which $H(2rp, 2sK)$ is a subgraph of an $(rs)$-fold covering) and letting $r, s \to \infty$ and then $p \to \infty$ gives:
$$
h_{\mathrm{hc}} \le \frac{\ln \rho(A_K)}{2K} \qquad \text{for every } K \ge 1.
$$
Set $k_0 = 10$, $r = 2^6 = 64$, $K = r k_0 = 640$, and $2m = 20$.
1. **Exact $A_{10}$ spectral gap (`certify_2lift_gap_A10()`):**
   - $A_{10} \in \mathbb{Z}_{>0}^{1024 \times 1024}$ is constructed in exact `int64` arithmetic and verified symmetric.
   - Exact arbitrary-precision integer Collatz–Wielandt (`apply_Ak_int`) proves $r_{\min} \le \rho(A_{10}) \le r_{\max}$.
   - For the rank-$1$ deflation $B = A_{10} - \lambda_f \hat{u}\hat{u}^T$, Higham (2002) Theorems 3.13 & 10.3 (Cholesky factorization of $\tau^2 I - \mathrm{fl}(B^2)$ with explicit backward rounding bounds) and Weyl's singular-value interlacing theorem ($\sigma_2(A_{10}) \le \|B\|_2$) certify $|\lambda_i(A_{10})| \le \frac{1}{4}\rho(A_{10})$ for all $i \ge 2$.
   - Hence $\operatorname{Tr}(A_{10}^{20}) \le r_{\max}^{20}\bigl(1 + 1023\cdot 4^{-20}\bigr)$.
2. **2-Lift spectral gap for $A_{640}$:**
   Since $T_{20, 1280}$ is a $64$-fold ($2^6$-iterated 2-lift) covering of $T_{20, 20}$,
   $$
   \mu_{640}^{20} + \lambda_2(A_{640})^{20} \le \lambda_1(A_{640})^{20} + \lambda_2(A_{640})^{20} \le \operatorname{Tr}(A_{640}^{20}) = M(T_{20, 1280}) \le M(T_{20, 20})^{64} = \operatorname{Tr}(A_{10}^{20})^{64},
   $$
   where $\mu_{640} = v_{640}^T A_{640} v_{640} / \|v_{640}\|_2^2 = \operatorname{Tr}(E_1^{640}) / \operatorname{Tr}(E_0^{640}) \le \lambda_1(A_{640})$. `certify_entropy()` verifies in exact rational arithmetic that $\operatorname{Tr}(A_{10}^{20})^{64} / (\mu_{640}^{\mathrm{lo}})^{20} - 1 \le (0.45)^{20}$, which proves
   $$
   |\lambda_2(A_{640})| \le 0.45\,\mu_{640} < \mu_{640}.
   $$
3. **Temple's inequality on symmetric $A_{640}$:**
   With $\nu_{640} = \|A_{640} v_{640}\|_2^2 / \|v_{640}\|_2^2 = \operatorname{Tr}(E_2^{640}) / \operatorname{Tr}(E_0^{640})$, the operator inequality $(A_{640} - \lambda_1 I)(A_{640} - \lambda_2 I) \succeq 0$ gives
   $$
   \frac{\lambda_1(A_{640})}{\mu_{640}} \le 1 + \frac{\nu_{640}/\mu_{640}^2 - 1}{1 - 0.45}.
   $$
   Bounding the subleading trace tails $\eta_j = (d_j - 1)(\rho_j / \theta_j^{\mathrm{lo}})^{640} < 10^{-160}$ ($d_j = 2^j \chi^2$), defining $\delta^{\mathrm{hi}} = \frac{\theta_2^{\mathrm{hi}}\theta_0^{\mathrm{hi}}}{(\theta_1^{\mathrm{lo}})^2} - 1$, and using $(1 + \delta^{\mathrm{hi}})^K \le 1 + K\delta^{\mathrm{hi}} + (K\delta^{\mathrm{hi}})^2$ (exact for $0 < K\delta^{\mathrm{hi}} < \frac{1}{2}$) and $\ln(1+x) \le x$, we obtain the exact rational upper bound:
   $$
   h_{\mathrm{hc}} \le \frac{1}{2}\ln\!\left(\frac{\theta_1^{\mathrm{hi}}}{\theta_0^{\mathrm{lo}}}\right)
   + \frac{\eta_1 + 2\eta_0}{2K}
   + \frac{K\delta^{\mathrm{hi}} + (K\delta^{\mathrm{hi}})^2 + 6(\eta_0 + \eta_1 + \eta_2)}{2K(1 - 0.45)}.
   $$

### Theorem 3 (Zero-Float-Trust Spectral Certification of $E_0, E_1, E_2$)

Rather than forming any $\chi^2 \times \chi^2$ matrix ($409{,}600 \times 409{,}600$ at $\chi = 640$), we certify the dominant simple eigenvalue $\theta_j$, spectral gap $\rho_j = \frac{1}{2}\mu_{1,j}$, and deflated resolvent bounds for $E_0, E_1, E_2$ directly from the $\chi\times\chi$ matrices $B_0, B_1$:

1. **4-Block Schur-Complement + Rouché Certification (`certify_spectral_gap_and_resolvent()`):**
   Partition $B_a = \begin{pmatrix} b_a & u_a^T \\ D_{1:} u_a & C_a \end{pmatrix}$ ($b_a \in \mathbb{Q}$, $\|u_a\|_2 \le u_a^{\mathrm{hi}}$ via exact `math.isqrt`, $\|C_a\|_2 \le c_a^{\mathrm{hi}}$ via Higham Thm 3.13 & 10.3 on $B_a[1:, 1:]$). In the block decomposition $\mathbb{R}^{m_j} \otimes \bigl(\mathbb{R} \oplus \mathbb{R}^{\chi-1}\bigr)^{\otimes 2}$ ($m_j = 2^j$), $E_j$ splits into a tiny $m_j\times m_j$ leading block $E_{j,00}$ ($1\times 1, 2\times 2, 4\times 4$), off-diagonal couplings, and a trailing block $E_{j,11}$ bounded via the exact $3\times 3$ block-norm majorant $N_{11}$.
   Applying an exact rational similarity transform $S_{00}$ (inverted with exact Gauss–Jordan in `Fraction` and verified $S_{00}^{-1} S_{00} = I$ identically, with condition number $\kappa_S$ certified by Higham Thm 10.3) isolates the leading scalar $\mu_{1,j}$ with coupling norms $r_{\mathrm{nrm}}, c_{\mathrm{nrm}}$ and trailing norm $\alpha_j < \rho_j = \frac{1}{2}\mu_{1,j}$. By Rouché's theorem on the Schur complement $z - \mu_{1,j} - r^T(z I - E_{22})^{-1} c$ along $|z| = \rho_j$:
   - $E_j$ has **exactly one** (simple, real) eigenvalue $\theta_j$ in $|z| > \rho_j$, satisfying $|\theta_j - \mu_{1,j}| \le \delta_j = \frac{r_{\mathrm{nrm}} c_{\mathrm{nrm}}}{\rho_j - \alpha_j}$, and all other $d_j - 1$ eigenvalues lie in $|z| \le \rho_j$.
   - Writing the exact transformed eigenvectors as $(1, w_R)^T$ and $(1, w_L)^T / (1 + w_L^T w_R)$ with $\|w_R\|_2 \le w_R^{\mathrm{hi}} = c_{\mathrm{nrm}}/(\mu_{1,j}-\delta_j-\alpha_j)$, $\|w_L\|_2 \le w_L^{\mathrm{hi}} = r_{\mathrm{nrm}}/(\mu_{1,j}-\delta_j-\alpha_j)$, and $w_R^{\mathrm{hi}} w_L^{\mathrm{hi}} < \frac{1}{2}$, exact Sherman–Morrison inversion on $\operatorname{Ran}(Q_j)$ ($Q_j = I - r_j l_j^T$) proves rigorous upper bounds $c_{R,j}, c_{L,j}$ on $\|(E_j - \theta_j I)|_{\operatorname{Ran}(Q_j)}^{-1}\|_2$ and $q_{\mathrm{proj},j}$ on $\|Q_j\|_2$.

2. **Non-Asymptotic Quadratic Biorthogonal Enclosure (`certify_entropy()`):**
   Given $L = 16$-limb ($W = 20$, $300$ fractional bits $\approx 90.3$ decimal digits) integer arrays $B_0, B_1, R_0, R_1, R_2$:
   - All exact inner products $\hat\theta_j = \langle L_j, E_j(R_j)\rangle / \langle L_j, R_j\rangle$ are evaluated in $100\%$ exact integer arithmetic (`int64` limb products with verified $\chi \cdot 2^{38} < 2^{52}$ and limb-bound assertions, assembled in exact Python `int`).
   - Exact upper bounds $e_{R,j} \ge \|E_j(R_j) - \hat\theta_j R_j\|_2$ and $e_{L,j} \ge \|E_j^T(L_j) - \hat\theta_j L_j\|_2$ are certified in `int64` arithmetic with explicit rigorous truncation accounting for the dropped tail beyond $300$ fractional bits (`hi = L + 2` guard limbs).
   - Writing $R_j = \alpha r_j + u_j$ ($u_j = Q_j R_j$) and $L_j = \beta l_j + v_j$ ($v_j = Q_j^T L_j$), Neumann perturbation from $\theta_j$ to $\hat\theta_j$ ($\Delta_0 = |\hat\theta_j - \mu_{1,j}| + \delta_j$) gives $\|u_j\|_2 \le U_j = \frac{c_{R,j} q_{\mathrm{proj},j} e_{R,j}}{1 - c_{R,j}\Delta_0}$ and $\|v_j\|_2 \le V_j = \frac{c_{L,j} q_{\mathrm{proj},j} e_{L,j}}{1 - c_{L,j}\Delta_0}$.
   - From $0 = L_j^T (E_j R_j - \hat\theta_j R_j) = (\theta_j - \hat\theta_j)\alpha\beta + v_j^T (E_j R_j - \hat\theta_j R_j)$ and $|\alpha\beta| \ge \langle L_j, R_j\rangle - V_j U_j > 0$, we obtain the exact non-asymptotic quadratic enclosure:
     $$
     |\theta_j - \hat\theta_j| \le \frac{V_j e_{R,j}}{\langle L_j, R_j\rangle - V_j U_j} \approx 10^{-155} \text{--} 10^{-166}.
     $$

3. **Zero-`libm` Logarithm (`exact_ln_bounds()`):**
   $\ln(r)$ is enclosed to width $< 10^{-190}$ purely in Python integer arithmetic via argument reduction $r = 2^e m$ ($m \in [\frac{3}{4}, \frac{3}{2}]$, $|x| = |\frac{m-1}{m+1}| \le \frac{1}{5}$) and $660$-bit directed-rounded $\operatorname{artanh}(x)$ power series with exact geometric remainder bound. Final decimal endpoints are rounded strictly outward in `Fraction` arithmetic (`outward_decimal_bounds()`).

---

## 4. Candidate Generation (Uncertified Solver)

`solve_mps_candidates(chi_final=640, L_final=16)` generates the $D$-symmetric matrices $B_0, B_1$ and approximate eigenvectors $R_0, R_1, R_2$ entirely from scratch using progressive $60^\circ$ single-corner CTMRG ($\chi = 2 \to 4 \to \dots \to 160 \to 320 \to 640$, $10$ steps at $L = 14, L_{\mathrm{sub}} = 8$ followed by $4$ polish steps at $L = 16, L_{\mathrm{sub}} = 9$) in balanced $20$-bit signed multi-limb arithmetic (`W = 20, TOP = 0, L = 16`, bit-exact in `float64` BLAS `dgemm` since $16 \cdot 1280 \cdot (2^{19})^2 = 2^{52.32} < 2^{53}$), multi-stage deflated symmetric diagonalization (`step_dec = 1e-6`, chunked in-place deflation resolving eigenvalues cleanly down to $10^{-25}$), exact Newton $\pm$-sign block-diagonalization and Newton–Schulz $M^{-1/2}$ symmetrization, and low-RAM sequential $8$-shift Chebyshev-accelerated power iteration on the subleading spectrum $[0, 0.0985]$ (exploiting $\Phi$-symmetry $R_2[0,1] = R_2[1,0]^T$). None of the solver's floating-point steps are trusted: every output is independently certified from scratch by Section 3 (`certify_entropy()`).

---

## 5. Verification, Determinism, and Resource Metrics

- **Dependencies:** Python 3.12 standard library + `numpy` only (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1` set before `import numpy`).
- **Determinism:** Byte-for-byte identical output verified across consecutive isolated `.venv-verify/bin/python -IB run.py` runs.
- **Runtime (single CPU):** `~191–220s` user CPU / `~269s` wall time (projected `~290–340s` on `linux/amd64` GitHub CI, comfortably below the $600\text{s}$ timeout).
- **Peak Memory:** `1,404.8 MiB` (`1.37 GiB`) max RSS (`1.49 GiB` peak footprint on macOS; safely below the $2\text{ GiB}$ Linux container cap).
- **Bundle Size:** `run.py` `77,423` B, `README.md` `21,407` B, `claim.json` `317` B (total `99,147` B, zero `__pycache__/`).

## References

1. M. Abért, P. Csikvári, and T. Hubai, *Matching measure, Benjamini–Schramm convergence and the monomer-dimer free energy*, J. Stat. Phys. **161** (2015), 16–34 (`arXiv:1405.6740`).
2. P. Csikvári, *Lower matching conjecture, and a new proof of Schrijver's and Gurvits's theorems*, J. Eur. Math. Soc. **19** (2017), 1811–1835 (`arXiv:1406.0766`); N. Ruozzi, *The Bethe Partition Function of Log-Supermodular Graphical Models*, NeurIPS 2012.
3. S. Friedland and U. N. Peled, *Theory of computation of multidimensional entropy with an application to the monomer-dimer problem*, Adv. Appl. Math. **34** (2005), 486–522.
4. N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002 (Theorems 3.1, 3.13, and 10.3).
