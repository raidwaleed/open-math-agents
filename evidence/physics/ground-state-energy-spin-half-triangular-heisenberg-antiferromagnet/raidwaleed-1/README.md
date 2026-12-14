# Certified Enclosure for the Spin-1/2 Triangular-Lattice Heisenberg Antiferromagnet

**Claimed interval:** `["-3/4", "-0.53037"]` (i.e., $-0.75 \le e_0 \le -0.53037$).

This strictly improves the problem's upper-bound progress threshold ($b \le -0.53$) and improves upon the best explicit variational state reported in the problem specification ($e_0 \le -0.51804$) by $0.01233$.

## 1. Model and Lower Bound

Let $\Lambda_L = (\mathbb{Z}/L\mathbb{Z})^2$ be the periodic $L \times L$ triangular lattice with nearest-neighbor bond vectors $(1, 0)$, $(0, 1)$, and $(1, -1)$ ($3L^2$ bonds), and
$$H_L = \sum_{\langle i, j \rangle} \mathbf{S}_i \cdot \mathbf{S}_j, \qquad \mathbf{S}_i = \tfrac{1}{2}\boldsymbol{\sigma}_i, \qquad e_0 = \lim_{L \to \infty} \frac{E_0(L)}{L^2}.$$

**Lower bound ($e_0 \ge -3/4$).** Every up-triangle $T = \{(x,y), (x+1,y), (x,y+1)\}$ contains one bond in each of the three lattice directions, so $H_L = \sum_{x,y} H_{T(x,y)}$. Since $H_T = \frac{1}{2}(\mathbf{S}_T^2 - \frac{9}{4})$ has minimum eigenvalue $-\frac{3}{4}$ (at $S_T = 1/2$), we immediately obtain $e_0 \ge -3/4$.

## 2. Variational Upper Bound Construction

### 2.1 Periodic Tiling and Repeated-Bulk MPS
Tile $\mathbb{Z}^2$ periodically by disjoint rectangular open strips $C_{p,q} = \{pL, \dots, (p+1)L-1\} \times \{qW, \dots, (q+1)W-1\}$ with width $W = 6$, length $L = 3 M = 450$ ($M = 150$), and $N = W L = 2700$ sites per strip. For any $P \times Q$ torus of strips ($P, Q \ge 2$), the lattice has $P Q N$ sites and $3 P Q N$ bonds.

Each strip $C_{p,q}$ carries an identical real normalized Matrix Product State $|\Psi\rangle$ of bond dimension $\chi = 48$, constructed by repeating an explicit 18-site (3-column) real dyadic (`int16 * 2^-11`) bulk unit cell $M = 150$ times and capping the left/right boundaries with an explicit real vector `v_cap`. (The bulk cell was obtained from $120^\circ$-field boundary DMRG on a $6 \times 12$ strip, left-canonicalized, and gauge-aligned across adjacent 3-column cells.) Because every MPS matrix is real, $|\Psi\rangle$ is real in the computational $S^z$ basis, so every 1-site expectation $\langle S_i^y \rangle = 0$ and every 2-site mixed-$y$ correlation $\langle S_i^x S_j^y \rangle = \langle S_i^z S_j^y \rangle = 0$ vanishes identically.

### 2.2 Depth-1 Exact Rational Orthogonal Seam Circuit
Form the product state $|\Phi_0\rangle = \bigotimes_{p,q} |\Psi\rangle_{p,q}$ across all strips on the $P \times Q$ torus, and apply a depth-1 unitary circuit
$$U = \bigotimes_{p, q} \bigotimes_{c=0}^{L-1} U_{c \bmod 3}\!\big((pL + c,\; (q+1)W - 1),\; (pL + c,\; (q+1)W)\big),$$
where each $U_s \in SO(4, \mathbb{Q})$ ($s \in \{0, 1, 2\}$) is an **exact rational orthogonal $4\times 4$ matrix** constructed via the Cayley transform
$$U_s = (I_4 - K_s)(I_4 + K_s)^{-1}, \qquad K_s^T = -K_s \in \mathbb{Q}^{4\times 4},$$
and verified in exact `fractions.Fraction` arithmetic to satisfy $U_s^T U_s = I_4$.

Because $W = 6 \ge 2$, the top row ($r = 5$) and bottom row ($r = 0$) of every strip are disjoint, and every interior site ($1 \le r \le 4$) belongs to no gate. Thus all 2-qubit gates in $U$ act on **pairwise-disjoint** qubit pairs across the entire torus. By translation invariance, the variational upper bound is
$$e_0 \le \frac{1}{N} \langle \Phi_0 | U^\dagger H_{\text{cell}} U | \Phi_0 \rangle,$$
where $H_{\text{cell}}$ accounts for every one of the $3N = 8100$ bonds per cluster without double counting.

### 2.3 Exact Partition of All $3N = 8100$ Bonds per Cluster
Every bond associated with cluster $C_{p,q}$ falls into one of five disjoint classes (checked explicitly by `assert n_counted + 12 == 3 * N_SITES`):

1. **Pure interior intra-strip bonds** ($r_u, r_v \in \{1, 2, 3, 4\}$): untouched by $U$, contributing $\langle \mathbf{S}_u \cdot \mathbf{S}_v \rangle_\Psi$.
2. **1-gate edge-to-interior intra-strip bonds** (one endpoint on row $0$ or $5$, the other in $\{1, \dots, 4\}$): tracing out the partner qubit on the independent adjacent strip yields an exact rational $3 \times 10$ bilinear form in the 1-site Bloch vector $[1, \langle S_p^x \rangle, \langle S_p^z \rangle]$ of the partner and the 10 real 2-site RDM coordinates of $(u, v)$.
3. **2-gate horizontal edge intra-strip bonds** ($(c, 0)-(c+1, 0)$ and $(c, 5)-(c+1, 5)$ for $0 \le c \le L-2$): both endpoints belong to adjacent gates $(c, c+1)$ whose partners lie on the independent adjacent strip; tracing gives an exact rational $10 \times 10$ bilinear form in the 2-site RDMs $\rho^{\text{top}}_{c, c+1}$ and $\rho^{\text{bot}}_{c, c+1}$.
4. **Inter-strip bonds within the same cluster column $p$**:
   - $L$ vertical bonds $(c, 5)_{p,q} - (c, 0)_{p,q+1}$ ($0 \le c < L$): internal to gate $c$, giving an exact rational $3 \times 3$ bilinear form in the 1-site vectors of $(c, 5)$ and $(c, 0)$.
   - $L - 1$ diagonal bonds $(c, 5)_{p,q} - (c-1, 0)_{p,q+1}$ ($1 \le c < L$): connecting adjacent gates $c-1$ and $c$, giving an exact rational $10 \times 10$ bilinear form in $\rho^{\text{top}}_{c-1, c}$ and $\rho^{\text{bot}}_{c-1, c}$.
5. **12 vertical inter-cluster cut bonds** between $C_{p,q}$ and $C_{p+1, q}$ ($6$ horizontal bonds $(L-1, r)-(0, r)$, $5$ intra-row diagonal bonds $(L-1, r)-(0, r-1)$ for $r=1..5$, and $1$ corner diagonal inter-strip bond $(0, 5)_{p+1,q}-(L-1, 0)_{p,q+1}$): since $\mathbf{S}_i \cdot \mathbf{S}_j \preceq +\frac{1}{4} I$ as an exact operator inequality on $(\mathbb{C}^2)^{\otimes 2}$, each of the 12 cut bonds contributes at most $+\frac{1}{4}$ in any normalized quantum state $U|\Phi_0\rangle$, for a rigorous upper bound of $+3$.

Total bond count: $(16L - 11) + L + (L - 1) + 12 = 18L = 3N$.

## 3. Rigorous Error Control and Self-Tests

1. **MPS contraction error bounds:** Every 1-site and 2-site unnormalized expectation and the norm squared $Z = \langle \Psi | \Psi \rangle$ are enclosed using Cauchy–Schwarz spectral-norm propagation on left environments ($\|\mathcal{E}_k(X)\|_2 \le c_k \|X\|_2$) and exact dual trace-norm propagation on right environments ($\|\mathcal{E}_k^*(Y)\|_1 \le c_k \|Y\|_1$), with Higham (2002) Eq. (3.12) Frobenius GEMM rounding bounds, exact power-of-two rescaling (`ldexp`), and Hölder's inequality for final contractions. The transfer operator norms $c_k \ge \|M_{k,0}^T M_{k,0} + M_{k,1}^T M_{k,1}\|_2$ are rigorously certified via eigendecomposition residual bounds ($\|Q^T Q - I\|_F \le e_Q < 1$ and $\|Q^T G Q - \mathrm{diag}(w)\|_F \le e_D$).
2. **Exact rational gate bilinear bounds:** All $3\times 3$, $3\times 10$, and $10\times 10$ gate matrices $Q$ are constructed in exact `Fraction` arithmetic directly from $U_s$, and every bilinear evaluation $x^T Q y$ includes full interval-propagation and float64-rounding error bounds.
3. **Built-in exact rational self-tests:** On every execution, `run.py` first verifies:
   - Exact orthogonality $U_s^T U_s = I_4$ in `Fraction` arithmetic for $s = 0, 1, 2$.
   - Exact `Fraction(0)` agreement between all 8 bilinear gate formulas (`Q_vert`, 4 modes of `Q_1g`, and `top`/`bot`/`diag` of `Q_2g`) and a brute-force 8-qubit (256-dim) exact `Fraction` statevector contraction $\langle \Psi^{\otimes 2} | U^\dagger H U | \Psi^{\otimes 2} \rangle$.
   - Exact inclusion of all 1-site and 2-site `Fraction` expectations of a 4-site test MPS within the Higham spectral/trace-norm enclosures.

## 4. Verification

Executed under `.venv-verify` (Python 3.12 `-I`, stdlib + `numpy` only, 1 CPU):
- `Z_lo = 7.993873e-01`, `Z_err / Z_hat = 7.631e-07`
- Certified cluster energy $\le -1432.0077235$ (total numerical error $\le 1.37 \times 10^{-2}$, cut-bond upper bound $+3$)
- Certified $e_0 \le -1432.0077235 / 2700 = -0.53037323 \le -0.53037$.
