# Certified Bounds on the Ground-State Energy per Site of the Spin-1/2 Pyrochlore Heisenberg Antiferromagnet

## Summary

`run.py` certifies the thermodynamic-limit ground-state energy per site $e_0$ of the spin-1/2 nearest-neighbor Heisenberg antiferromagnet ($J = 1$) on the 3D pyrochlore lattice $\mathcal{P}$,

$$H_\Lambda = \sum_{\langle i,j \rangle \subset \Lambda} \vec{S}_i \cdot \vec{S}_j, \qquad e_0 = \lim_{\Lambda \uparrow \mathcal{P}} \frac{E_0(\Lambda)}{|\Lambda|},$$

to lie in the exact rational interval

$$e_0 \in \left[-\frac{5253421}{10000000},\; -\frac{2418733}{5000000}\right] = [-0.5253421,\; -0.4837466] \subset [-0.52535,\; -0.48374],$$

with claimed width $0.04161$ (`run.py` certified width $0.0415955$). Both endpoints strictly improve the problem specification's proved baseline $[-0.5415476,\; -0.46713]$ (width $0.0744176$, reduced by $1.79\times$):
- **Lower bound:** $-0.52535 > -0.5415476$ (gain $+0.01620$ over best prior checker-accepted lower bound, $+0.02448$ over Kránitz–Penc $-0.549832$).
- **Upper bound:** $-0.48374 < -0.46713$ (improvement $-0.01661$ below the bare hard-hexagon bound $-(2+\sqrt{13})/12 \approx -0.46713$).

Every floating-point contraction, matrix product, basis projection, unitary normalization, left-canonical polar deviation, CPTP fixed-point drift, finite-size boundary correction, and 4th-order circuit remainder is bounded explicitly and folded outward into exact `fractions.Fraction` endpoints.

---

## 1. Pyrochlore Lattice & Symmetry Verification

We represent the pyrochlore lattice $\mathcal{P} \subset \mathbb{Z}^3$ as the FCC Bravais lattice
$$\mathcal{L}_{\mathrm{FCC}} = \{(x,y,z) \in 4\mathbb{Z}^3 : x + y + z \equiv 0 \pmod{8}\}$$
(primitive cell volume $128$) decorated with the 4-site up-tetrahedron basis
$$B = \{(0,0,0),\; (0,2,2),\; (2,0,2),\; (2,2,0)\}.$$
Two sites $p, q \in \mathcal{P}$ are nearest neighbors iff $\|p - q\|_2^2 = 8$; every site has exactly $6$ nearest neighbors ($3$ in its up-tetrahedron and $3$ in its down-tetrahedron), giving $3$ bonds per site.

`verify_fd3m()` explicitly verifies on a generating set of sites that:
1. For each sublattice $s \in \{0,1,2,3\}$, the site-transitivity map $p \mapsto \operatorname{diag}(m_s)(p - B_s)$ with $m_0=(1,1,1)$, $m_1=(1,-1,-1)$, $m_2=(-1,1,-1)$, $m_3=(-1,-1,1)$ maps $\mathcal{P}$ bijectively onto $\mathcal{P}$ with $B_s \mapsto (0,0,0)$.
2. The exact point-group stabilizer of $(0,0,0)$ in $Fd\bar{3}m$ is the 12-element group $D_{3d} = \{p \mapsto \pm P_\pi p : \pi \in S_3\}$ (`D3D_OPS`, order $12 = 48/4$).
3. The 24-element tetrahedral group $T_d$ (`TD_OPS`, order $24$) acting about $(1,1,1)$ via $p \mapsto (1,1,1) + \operatorname{diag}(s_x, s_y, s_z) P_\pi (p - (1,1,1))$ with $s_x s_y s_z = +1$ maps $\mathcal{P}$ onto $\mathcal{P}$ and stabilizes the central up-tetrahedron $T_0 = B$.

---

## 2. Rigorous Lower Bound: Shell-3 `HyperStar112` Pauli-SOS + Commutator Certificate

### 2.1 Operator Inequalities in the Thermodynamic Limit

For any $L \ge 12$, consider the periodic pyrochlore torus $\Lambda_L$ of $4 L^3$ sites. Because boundary interactions along a van Hove sequence contribute $O(L^2)/L^3 \to 0$, $\lim_{L\to\infty} E_0^{\mathrm{PBC}}(\Lambda_L)/|\Lambda_L| = e_0$. Let $\rho_L$ be the ground state of $H_{\Lambda_L}$ averaged over all $4 L^3$ lattice translations, the space group $Fd\bar{3}m$, and global $SO(3)$ spin rotations. Since every symmetry commutes with $H_{\Lambda_L}$, $\rho_L$ is a convex combination of ground states satisfying $H_{\Lambda_L} \rho_L = \rho_L H_{\Lambda_L} = E_0^{\mathrm{PBC}}(\Lambda_L)\rho_L$ and $H_{\Lambda_L} - E_0^{\mathrm{PBC}}(\Lambda_L) \succeq 0$.

1. **Energy per site:** Under $Fd\bar{3}m \times SO(3)$, all $3$ nearest-neighbor bonds per site and all $3$ Pauli components $\sigma_i^a \sigma_j^a$ ($a \in \{x,y,z\}$) belong to a single orbit $\alpha_{\mathrm{nn}}$, so
   $$\frac{E_0^{\mathrm{PBC}}(\Lambda_L)}{|\Lambda_L|} = 3 \cdot \frac{1}{4} \cdot 3 \cdot \operatorname{Tr}(\rho_L \sigma_0^z \sigma_1^z) = \frac{9}{4}\, x_{\mathrm{nn}}, \qquad x_\alpha := \operatorname{Tr}(\rho_L P_\alpha) \in [-1, 1].$$
2. **$SO(3)$ spin selection rules:** Global $\pi$-rotations $R_x(\pi), R_y(\pi), R_z(\pi) \in SO(3)$ force $\operatorname{Tr}(\rho_L P) = 0$ whenever any of the counts $(c_x, c_y, c_z)$ of $X, Y, Z$ in a Pauli string $P$ is odd. When $(c_x, c_y, c_z)$ are all even, the $\pi$-rotations around $(1,1,0)/\sqrt{2}$ and $(1,0,1)/\sqrt{2}$ in $SO(3)$ generate all $6$ permutations of $\{X, Y, Z\}$ with sign $+1$. Thus `make_canon_orb()` maps every even-$(c_x,c_y,c_z)$ Pauli string to its exact $Fd\bar{3}m \times SO(3)$ orbit representative using `MS_SUB` and the exact 12-element $D_{3d}$ stabilizer.
3. **Pauli-SOS and ground-state commutator positivity:** For any finite local operator basis $\{O_r\}_{r=1}^m$ supported strictly inside $\Lambda_L$ (diameter $\le 6$ hops) and any real symmetric PSD matrix $S \succeq 0$:
   - **SOS blocks (`J0`, `J1`):**
     $$\operatorname{Tr}\!\left(\rho_L \sum_{r,c} S_{rc}\, O_r^\dagger O_c\right) \ge 0.$$
   - **Ground-state commutator block (`CJ0`):** Because $H_{\Lambda_L} - E_0^{\mathrm{PBC}}(\Lambda_L) \succeq 0$ and $[H_{\Lambda_L}, O_c] = [H_\infty, O_c]$ for $L \ge 12$, the matrix $M_{rc} = \operatorname{Tr}(\rho_L O_r^\dagger [H_\infty, O_c]) = \operatorname{Tr}(\rho_L O_r^\dagger (H_{\Lambda_L} - E_0^{\mathrm{PBC}}(\Lambda_L)) O_c)$ is Hermitian PSD. Hence for real symmetric $S \succeq 0$,
     $$\operatorname{Tr}\!\left(\rho_L \operatorname{Herm}\!\Big(\sum_{r,c} S_{rc}\, O_r^\dagger [H_\infty, O_c]\Big)\right) = \operatorname{Re}\operatorname{Tr}(S M) = \operatorname{Tr}(S M) \ge 0.$$
     In the Hermitian Pauli basis $\{P\}$, $\operatorname{Herm}(z P) = \operatorname{Re}(z) P$, so taking the real part of each Pauli coefficient yields an exact Hermitian operator valid for every quantum state $\rho_L$.

### 2.2 Cluster Basis, $T_d$ Factorization & Zero-Float-Trust Guards

We take the 112-site Shell-3 neighborhood `HyperStar112` around $T_0 = B$ ($41$ complete tetrahedra, $44$ complete hexagons) and construct three active operator blocks:
- `J0` (spin-scalar SOS: $I$, nearest-neighbor singlet pairs $\vec{\sigma}_i\cdot\vec{\sigma}_j/\sqrt{3}$, triangle scalar chiralities, and 4-body tetrahedron singlet products),
- `J1` (spin-vector SOS: $\sigma_i^z$, bond vector chiralities, and 3-body triangle $\sigma_i^z (\vec{\sigma}_j\cdot\vec{\sigma}_k)/\sqrt{3}$),
- `CJ0` (spin-scalar commutator block on nearest-neighbor pairs $\vec{\sigma}_i\cdot\vec{\sigma}_j/\sqrt{3}$).

The embedded `LB_B85` payload ($43{,}795$ B base85, `fp24` byte-plane LZMA) stores low-rank factors $L_{B,\rho} \in \mathbb{R}^{m_{B,\rho} \times r_{B,\rho}}$ ($169$ total columns across the $5$ real irreps $A_1, A_2, E, T_1, T_2$ of $T_d$). For each block $B$ and irrep $\rho$, `run.py` deterministically constructs $Q_{B,\rho}$ by column-order double Gram–Schmidt on the irrep projector $\Pi_{B,\rho}$, forms $M_{B,\rho} = Q_{B,\rho} L_{B,\rho}$, and defines the **exact** mathematical $T_d$-invariant PSD matrix
$$S_{B,\mathrm{exact}} := \frac{1}{24} \sum_{g \in T_d} \sum_\rho \big(P_B(g) M_{B,\rho}\big)\big(P_B(g) M_{B,\rho}\big)^T \succeq 0.$$
Note that $S_{B,\mathrm{exact}} \succeq 0$ holds identically regardless of any floating-point error in $Q_{B,\rho}$. Expanding $W + K = c_0 I + \sum_{\alpha \neq I} d_\alpha \bar{P}_\alpha$ gives
$$\frac{E_0^{\mathrm{PBC}}(\Lambda_L)}{|\Lambda_L|} = \frac{9}{4} x_{\mathrm{nn}} \ge -c_0 - \left|\frac{9}{4} - d_{\mathrm{nn}}\right| - \sum_{\alpha \notin \{I, \mathrm{nn}\}} |d_\alpha| = -c_0 - \|r_d\|_1.$$

**Explicit Higham (2002) FP rounding guards (`eps_lb`):**
1. **Matrix assembly error (`eps_S_l1`):** Using $A_{\mathrm{abs}} = \sum_\rho |M_{B,\rho}||M_{B,\rho}|^T$ and $\gamma_n = n u / (1 - n u)$ ($u = 2^{-53}$), every entry of $\widehat{S}_B - S_{B,\mathrm{exact}}$ is bounded by $\gamma_{r_{\mathrm{tot}}+32} S_{B,\mathrm{abs}, rc}$, plus $16 u |\widehat{S}_{B, rc}|$ for float64 representation of $1/\sqrt{2}, 1/\sqrt{3}, 1/\sqrt{6}$; multiplied by the exact operator $\ell_1$-norms $\|O_r\|_1 \|R_c\|_1$ and summed over all orbits.
2. **Threshold drop bound (`eps_drop`):** Every skipped entry with $|\mathrm{sc}| < 10^{-13}$ or $|\mathrm{vr}| < 10^{-14}$ has its exact $\ell_1$ upper bound explicitly added to `eps_drop`.
3. **Summation error (`eps_sum`):** Per-orbit absolute sums `abs_acc[k]` and term counts `cnt_acc[k]` yield $\sum_k \gamma_{\mathrm{cnt}[k]+8}\,\mathrm{abs\_acc}[k]$, and the total FP guard `(eps_S_l1 + eps_drop + eps_sum)` is multiplied by $(1 + 10^{-7})$ to cover its own float64 accumulation.

Verified result: $-c_0 = -0.52518852$, $\|r_d\|_1 = 1.535 \times 10^{-4}$, $\varepsilon_{\mathrm{LB}} = 1.780 \times 10^{-11}$, giving
$$e_0 \ge -0.52534203 \ge -\frac{5253421}{10000000} > -0.52535.$$

---

## 3. Rigorous Upper Bound: 48-Site Hard-Hexagon 1-Cell Period-24 MPS + 2-Layer Givens Circuit

### 3.1 Exact 48-Site Tiling, 144-Bond Partition & $C_2$ Tube Isometry

`build_ub_geometry()` proves directly from exact integer 3D coordinates that the lattice matrix
$$U = \begin{pmatrix} 8 & 0 & 8 \\ 8 & 0 & -8 \\ 8 & 12 & 4 \end{pmatrix}$$
has rows in $\mathcal{L}_{\mathrm{FCC}}$ and $|\det(U)| = 1536 = 12 \times 128$, so each unit cell contains $12 \times 4 = 48$ pyrochlore sites partitioned into $8$ intact 6-spin hexagons $H_0, \dots, H_7$ (all $48$ sites verified in $\mathcal{P}$ and pairwise distinct modulo $U$). Every site has exactly $6$ nearest neighbors ($d^2 = 8$), and `build_ub_geometry()` asserts that all $144$ undirected nearest-neighbor bonds per cell partition with zero overlap into:
- **$48$ intra-hexagon bonds:** the $6$ ring bonds $H_6$ on each of $H_0, \dots, H_7$, and
- **$96$ inter-hexagon bonds:** exactly $24$ undirected edge-to-edge links, each forming a complete $K_{2,2}$ tetrahedron coupling $\vec{S}_{e_1} \cdot \vec{S}_{e_2} = (\vec{S}_{k_1} + \vec{S}_{k_1+1}) \cdot (\vec{S}_{k_2} + \vec{S}_{k_2+1})$ between two opposite edges of a tetrahedron.

The $8$ hexagons split into two orthogonal families of 1D tubes:
- **$A$-tubes** along $U_0$, indexed by $(n_2, n_3)$, containing $\{H_0, H_5, H_4, H_6\}$ ($24$ spins per cell).
- **$B$-tubes** along $U_1$, indexed by $(n_1, n_3)$, containing $\{H_1, H_2, H_3, H_7\}$ ($24$ spins per cell).

The $C_2$ isometry $T_{C_2}(p) = \operatorname{diag}(-1,-1,1)\,p + (22, 14, 0)$ satisfies $T_{C_2}(U_0) = -U_1$, $T_{C_2}(U_1) = -U_0$, preserves $\mathcal{P}$ and all nearest-neighbor distances, and maps $A$-tube $(n_2=0, n_3=0)$ bijectively onto $B$-tube $(n_1=0, n_3=0)$.

### 3.2 Variational State & Exact 2-Layer Circuit Evaluation

1. **1-Cell Period-24 Left-Canonical $U(1)$ MPS (`UB_B85`, $112{,}665$ B base85):** `decode_mps()` decodes the `int8` ($q_{\max} = 75$, $\chi = 128$, max charge block $42$) period-24 MPS tensors $A_0, \dots, A_{23}$ and applies two QR/polar left-canonicalization sweeps. Every verification check is performed completely **SVD- and `eigvalsh`-free** using exact vectorized Dekker–Veltkamp double-double arithmetic (`dd_matmul`, `u_dd = 2^{-102}`):
   - **Left-canonicality:** For all 24 sites and all charge blocks $q_R$, $G_q = \sum_s M_s^T M_s - I$ is evaluated in double-double and bounded via Frobenius norm $\|G_q\|_2 \le \|G_q\|_F(1 + 10^{-7}) + 32(\mathrm{max\_blk}+2)u_{\mathrm{dd}}\sum_s \|M_s\|_F^2$, certifying $\mathrm{max\_lc} = 7.23 \times 10^{-15}$.
   - **Positive-definite normalized fixed point $R_0$:** Power iteration constructs symmetric $R_0 = \bigoplus_q R_q$ (`m == m.T` asserted). Its trace $\operatorname{Tr}(R_0)$ is summed in exact `Fraction` (`err_tr_R < 1e-13`). Strict positivity is certified without `eigvalsh` via float64 Cholesky $L_q = \operatorname{chol}(R_q - 10^{-12} I)$ followed by double-double residual $E_q = (R_q - 10^{-12} I) - L_q L_q^T$; Weyl's inequality gives $\lambda_{\min}(R_q) \ge 10^{-12} - \|E_q\|_F - \varepsilon_{\mathrm{dd}} > 8 \times 10^{-13} > 0$.
   - **Exact 1-cell CPTP fixed-point residual:** One full 24-site pass of $\mathcal{T}_R(R_0) - R_0$ is evaluated in double-double (`dd_matmul`), and its trace norm is bounded `eigvalsh`-free via $\sum_q \sqrt{d_q}\,\|\mathcal{T}_R(R_0)_q - R_{0,q}\|_F(1+10^{-7}) + \varepsilon_{\mathrm{TR,dd}}$ ($\varepsilon_{\mathrm{TR,dd}} \sim 10^{-23}$), divided by exact $\operatorname{Tr}(R_0)$, certifying $\mathrm{fp\_tr} = 9.09 \times 10^{-15}$. Each $B$-tube carries the exact $T_{C_2}$-rotated copy of the $A$-tube state.
2. **2-Layer Rank-5 Givens Circuit ($U_2 U_1$):** Let $|\psi_6^{(0)}\rangle$ be the exact ground state of a single 6-spin hexagon $H_6$, and let $|w_1\rangle$ be the normalized top-5 singular-value projection (orthogonalized against $|w_0\rangle = |\psi_6^{(0)}\rangle \otimes |\psi_6^{(0)}\rangle$, with $\langle w_0 | H_{2\text{-hex}} | w_1 \rangle < 0$) of the 2-hexagon coupled ground state. For each edge-paired pair of hexagons, define the exact real orthogonal Givens gate
   $$U(\theta) = \exp\!\big(\theta(|w_1\rangle\langle w_0| - |w_0\rangle\langle w_1|)\big) = I + (\cos\theta - 1)(|w_0\rangle\langle w_0| + |w_1\rangle\langle w_1|) + \sin\theta(|w_1\rangle\langle w_0| - |w_0\rangle\langle w_1|).$$
   We apply two disjoint perfect-matching layers across all $A \leftrightarrow B$ pairs:
   - Layer 1 ($U_1$, $\theta_1 = 0.095$): matching $M_{AB1}$ ($4$ links per cell, strictly within each $n_3 = \text{const}$ slice, $\Delta n_3 = 0$).
   - Layer 2 ($U_2$, $\theta_2 = 0.140$): matching $M_{AB2}$ ($4$ links per cell, strictly between adjacent $n_3$ slices, $\Delta n_3 = \pm 1$).
3. **100% Real-Arithmetic Evaluation of All 8 Hexagons and All 24 Links:** Using the three real spin matrices $(S^x, -i S^y, S^z)$ with signs $(+1, -1, +1)$, every matrix in the entire UB calculation is strictly real. Because $U_1$ acts strictly within each $n_3$-slice, $|\Phi_1\rangle = U_1 |\Phi\rangle = \bigotimes_{n_3} |\Phi_1^{(n_3)}\rangle$ factors **identically** across $n_3$.
   - The $8$ local hexagons and the $8$ links in $M_{AB1} \cup M_{AB2}$ have disjoint backward light cones and are evaluated **exactly** via `g_schrod`, `g_heis`, and `g_eval2`.
   - For each of the remaining $16$ links $(h_1, h_2)$ (all verified to satisfy $n_3(h_1) = n_3(h_2)$ with $M_{AB2}$ partners $b_1, b_2$ in slices $n_3 \neq n_3(h_1)$ and $M_{AB1}$ partners $a_1, a_2$ on the opposite tube family), pulling $S_{e_1}^a \otimes S_{e_2}^a$ back through $U_2$ using $U_{2,i}^\dagger(S_i \otimes I_{b_i})U_{2,i} = O_i^{(2)} \otimes I_{b_i} + D_i^{(2)}$ (with $\operatorname{Tr}_{b_i}(\rho_{1,b_i} D_i^{(2)}) = 0$ and exact rank-$\le 36$ decomposition $D_i^{(2)} = \sum_\alpha X_{i,\alpha} \otimes Y_{i,\alpha}$ on the exact 6-dimensional $B$-subspace $V_b$) yields exact slice-factorized decomposition $T_A + T_B$:
     - $T_A = E_{\mathrm{main}} + E_{z0}$ is evaluated **100% exactly** (zero remainder!).
     - $T_B = \sum_{\alpha,\beta} (C_{0,\alpha\beta} + \Delta_{0,\alpha\beta})(C_{1,\alpha\beta} + \Delta_{1,\alpha\beta}) = E_{z1} + R_1 + R_2 + R_{\mathrm{cross}}$, where $E_{z1} = \sum C_0 C_1$ is evaluated **100% exactly**, and the three 4th-order remainders $R_1, R_2, R_{\mathrm{cross}}$ are bounded rigorously using the SVD of $C_1$, $C_0$, and $D_i^{(2)}$ together with $|\langle \Phi | P_1 P_2 | \Phi \rangle| \le \|P_1\|_2 \|P_2\|_2$ and the exact $6 \times 6$ QR/SVD operator-norm bound `g_fast_P_bound` ($\|U^\dagger(M \otimes I)U - \mathcal{E}^*(M)\otimes I\|_2 \le \|U^\dagger(M \otimes I)U - M \otimes I\|_2 + \|M - \mathcal{E}^*(M)\|_2$ for arbitrary real $M$, with a $1 + 10^{-9}$ FP multiplier).

### 3.3 Non-Asymptotic Finite-Box, Polar-Factor, CPTP Fixed-Point & FP Error Budget

To avoid any uncertified $L \to \infty$ spectral-gap assumption on the MPS transfer matrix, we construct an exact normalized mixed state on a finite $M \times M \times M$ van Hove box $\Lambda_M$ ($48 M^3$ sites) and tile $\mathcal{P}$ with disjoint copies of $\Lambda_M$:
1. **Exact polar-factor left-canonicalization:** For each bond $i \in \{0,\dots,23\}$, define the exact mathematical isometry $\bar{V}_i = V_i (V_i^T V_i)^{-1/2}$, which satisfies $\bar{V}_i^T \bar{V}_i = I$ identically and $\|\bar{V}_i - V_i\|_2 \le \delta_V = \mathrm{max\_lc} / (1 - \mathrm{max\_lc})$. On each $M$-cell tube, the mixed state $\rho_{\mathrm{tube}}^{(M)}$ with left boundary $I$ and right boundary $\bar{R}_0$ ($\operatorname{Tr}(\bar{R}_0) = 1$, $\bar{R}_0 \succ 0$) satisfies $\operatorname{Tr}(\rho_{\mathrm{tube}}^{(M)}) = 1$ **identically** for every finite $M$.
2. **Exact 1-cell CPTP fixed-point drift:** Since $\bar{\mathcal{T}}_R$ is CPTP (a trace-norm contraction), $\|\bar{\mathcal{T}}_R^k(\bar{R}_0) - \bar{R}_0\|_1 \le M\,\delta_{\mathrm{step}}$ for every $k \le M$, where $\delta_{\mathrm{step}} = \mathrm{fp\_tr} + 48\,\delta_V$ already incorporates the full double-double trace-norm rounding bound $\varepsilon_{\mathrm{TR,dd}}$ inside $\mathrm{fp\_tr}$.
3. **Disjoint $M \times M \times M$ box tiling:** Every unit cell in $\{3,\dots,M-4\}^3$ has its entire 2-layer backward light cone strictly inside $\Lambda_M$, touching at most $8$ tubes (drift error $\le 2.25 \times 8 M \delta_{\mathrm{step}} = 18 M \delta_{\mathrm{step}}$ per site). The remaining $\le 18 M^2$ border cells and inter-box boundary bonds differ from bulk energy density by at most $4.5$ per site, contributing $\le 81/M$. Choosing $M = \lceil\sqrt{81/(18\,\delta_{\mathrm{step}})}\rceil$ gives $\varepsilon_{\mathrm{box}} = (81/M + 18 M \delta_{\mathrm{step}})(1 + 10^{-7}) = 4.558 \times 10^{-5}$.
4. **Unitary, trace-normalization & contraction FP guards:** Unitary orthonormalization, subspace projection, and exact trace-normalization residual $\varepsilon_U = 288(\mathrm{err}_w + \mathrm{max\_vb\_err}) + 4.5\,\mathrm{err\_tr\_R}$ and Higham contraction guard $\varepsilon_{\mathrm{fp}} = \frac{80}{48} \cdot 36 \cdot 64 \cdot 128 \cdot \gamma_{64\cdot\mathrm{max\_blk}} = 1.467 \times 10^{-7}$.

Verified result: $E_{\mathrm{tot}} = -0.48379694$, $\mathrm{rem}_{4\mathrm{th}} = 4.552 \times 10^{-6}$, $\varepsilon_{\mathrm{box}} = 4.558 \times 10^{-5}$, $\varepsilon_{\mathrm{fp}} = 1.467 \times 10^{-7}$, giving
$$e_0 \le -0.48374666 \le -\frac{2418733}{5000000} < -0.48374.$$

---

## 4. Verification & Reproducibility

- **Dependencies:** Pure Python 3.12 standard library + `numpy` (`OPENBLAS_NUM_THREADS=1` and related single-thread env vars set before `import numpy`).
- **File sizes:** `run.py` = `199,473` B (`<= 200,000` B), `claim.json` = `39` B, `README.md` = `18,961` B (total `218,473` B `<= 1,000,000` B).
- **Runtime & memory:** ~`46.5` s user CPU on 1 thread, ~`170` MiB max RSS (`< 200` MiB peak footprint), deterministic output.
- **Command:** `python3 -IB run.py` prints diagnostics and ends with exact JSON `{"interval": ["-5253421/10000000", "-2418733/5000000"]}` strictly contained in `claim.json` `{"interval": ["-0.52535", "-0.48374"]}`.
