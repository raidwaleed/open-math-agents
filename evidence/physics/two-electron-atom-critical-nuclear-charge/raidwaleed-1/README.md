# Certified Two-Sided Enclosure of the Critical Nuclear Charge $Z_c$ for Two-Electron Atoms

## Result

We rigorously certify the critical nuclear charge
$$Z_c = \inf\big\{Z > 0 : \inf\sigma(H_Z) < -Z^2/2\big\}$$
of the nonrelativistic infinite-nuclear-mass two-electron Hamiltonian
$$H_Z = -\frac{1}{2}(\Delta_1 + \Delta_2) - \frac{Z}{r_1} - \frac{Z}{r_2} + \frac{1}{r_{12}} \quad \text{on } L^2(\mathbb{R}^6)$$
to lie in the exact rational interval
$$Z_c \in \big[0.91102822407725571151828115535864,\; 0.91102822407725571151828117666713\big],$$
with certified width **$2.130849 \times 10^{-26}$** (25 matching exact decimal digits on both endpoints):
- **$22.16\times$ narrower** than prior best open PR `#438590` (`[0.91102822407725571151828070464112474088620575, 0.91102822407725571151828117678074768649050605]`, width $4.721396 \times 10^{-25}$), strictly tightening **both** endpoints (raising the lower bound by $+4.507175 \times 10^{-25}$ and lowering the upper bound by $-1.136177 \times 10^{-28}$).
- **$59.13\times$ narrower** than our prior `swarm-3` submission (`[0.911028224077255711518279916888, 0.911028224077255711518281176868]`, width $1.259980 \times 10^{-24}$).
- **$5{,}905.5\times$ narrower** than the merged reference enclosure `#290594` (`[0.911028224077255711518155364954, 0.911028224077255711518281202486]`, width $1.25837532 \times 10^{-22}$), strictly tightening both endpoints ($+1.257904 \times 10^{-22}$ lower, $-2.581887 \times 10^{-26}$ upper).

The standalone verifier [`run.py`](run.py) uses **pure Python 3.12 standard library only** (`base64`, `fractions`, `json`, `lzma`, `math`) and performs **zero floating-point arithmetic** anywhere in the certification path, guaranteeing bit-for-bit identical output across all architectures.

---

## 1. Mathematical Proof of the Single-Vector Two-Sided Spectral Bound

### 1.1 Unitary Dilation and Equivalence $Z_c = 1 / \lambda_c$

For $Z > 0$, define the unitary dilation $(U_Z \phi)(\mathbf{r}_1, \mathbf{r}_2) = Z^3 \phi(Z \mathbf{r}_1, Z \mathbf{r}_2)$ on $L^2(\mathbb{R}^6)$. Setting $\lambda = 1/Z > 0$:
$$U_Z^{-1}\!\left(H_Z + \frac{Z^2}{2}\right)\! U_Z = Z^2(A + \lambda V),$$
where
$$A = -\frac{1}{2}(\Delta_1 + \Delta_2) - \frac{1}{r_1} - \frac{1}{r_2} + \frac{1}{2}, \qquad V = \frac{1}{r_{12}} > 0.$$
By the HVZ theorem, $\sigma_{\mathrm{ess}}(A + \lambda V) = [0, \infty)$ for every $\lambda \ge 0$. The function $e(\lambda) = \inf\sigma(A + \lambda V)$ is concave and non-decreasing on $[0, \infty)$, satisfies $e(1) < 0$ (existence of the $\mathrm{H}^-$ bound state; Bethe 1929, Hill 1977), and satisfies $e(\lambda) = 0$ for all $\lambda \ge 2$ by Lieb's excess-charge bound $A + 2V \succeq 0$ (Lieb, *Phys. Rev. A* **29**, 3018, 1984). Hence there is a unique critical coupling $\lambda_c \in (1, 2]$ such that $e(\lambda) < 0$ for $\lambda < \lambda_c$ and $e(\lambda) = 0$ for $\lambda \ge \lambda_c$, with
$$Z_c = \frac{1}{\lambda_c}.$$

### 1.2 Weighted-Temple / Lehmann–Maehly Operator $B$ on $\mathcal{H}_V$

Let $\mathcal{H}_V = L^2(\mathbb{R}^6, r_{12}^{-1}\, d\mathbf{r}_1 d\mathbf{r}_2)$ be the weighted Hilbert space with inner product $\langle f, g \rangle_V = \int_{\mathbb{R}^6} \overline{f}\, g\, r_{12}^{-1}\, dx$. Consider the symmetric operator
$$B_0 f = r_{12}(A + V) f \qquad \text{on } C_c^\infty(\mathbb{R}^6) \subset \mathcal{H}_V.$$
For every $f \in C_c^\infty(\mathbb{R}^6)$, Lieb's inequality $A + 2V \succeq 0$ gives
$$\langle f, B_0 f \rangle_V = \langle f, (A + V) f \rangle_{L^2} = \langle f, (A + 2V) f \rangle_{L^2} - \langle f, V f \rangle_{L^2} \ge -\|f\|_V^2.$$
Thus $B_0$ is bounded below by $-1$ on $\mathcal{H}_V$ and admits a unique self-adjoint Friedrichs extension $B$ on $\mathcal{H}_V$, whose form domain $\mathcal{Q}(B)$ is the completion of $C_c^\infty(\mathbb{R}^6)$ inside $\mathcal{H}_V$ with respect to the form norm $\|f\|_Q^2 = \langle f, (A + 2V) f \rangle_{L^2} + \|f\|_V^2$, with closed quadratic form $q_B(f, f) = \langle f, (A+V) f \rangle_{L^2}$. By Hardy's inequality ($\|f\|_V \lesssim \|f\|_{H^1}$), $H^1(\mathbb{R}^6) \subset \mathcal{Q}(B)$, and $C_c^\infty(\mathbb{R}^6)$ is a common form core for both $B$ on $\mathcal{H}_V$ and $A + \lambda V$ on $L^2(\mathbb{R}^6)$.

By Hill's theorem (Hill, *J. Math. Phys.* **18**, 2316, 1977; *Phys. Rev. Lett.* **38**, 643, 1977), $\mathrm{H}^-$ ($\lambda = 1$) possesses **no excited bound states** below the continuum threshold $-1/2$: the negative spectral subspace of $A + V$ has dimension exactly $1$. By the min-max principle on the common form core $C_c^\infty(\mathbb{R}^6)$ applied to the Rayleigh quotient
$$\frac{q_B(f, f)}{\|f\|_V^2} = \frac{\langle f, (A + V) f \rangle_{L^2}}{\langle f, V f \rangle_{L^2}} = \frac{\langle f, (A + \lambda V) f \rangle_{L^2}}{\langle f, V f \rangle_{L^2}} + (1 - \lambda),$$
the Friedrichs extension $B$ has:
1. A unique simple negative eigenvalue
   $$\mu_0(B) = \inf_{f \in \mathcal{Q}(B) \setminus \{0\}} \frac{\langle f, (A + V) f \rangle_{L^2}}{\langle f, V f \rangle_{L^2}} = 1 - \lambda_c < 0,$$
   since $\inf\{\langle f, (A + \lambda V)f\rangle / \langle f, Vf\rangle\} < 0$ if and only if $\lambda < \lambda_c$;
2. Remainder of the spectrum strictly nonnegative:
   $$\sigma(B) \setminus \{\mu_0(B)\} \subset [0, \infty) \quad \text{(i.e., } \mu_1(B) \ge 0\text{)}.$$

### 1.3 Domain Membership $\psi \in \operatorname{Dom}(B)$

Our trial function $\psi$ is a finite linear combination of $S$-wave exponential-polynomial blocks in perimetric coordinates $(u_1, u_2, u_3) \in (0, \infty)^3$:
$$u_1 = r_2 + r_{12} - r_1, \quad u_2 = r_1 + r_{12} - r_2, \quad u_3 = r_1 + r_2 - r_{12},$$
$$r_1 = \frac{u_2 + u_3}{2}, \quad r_2 = \frac{u_1 + u_3}{2}, \quad r_{12} = \frac{u_1 + u_2}{2},$$
of the form
$$\psi(u_1, u_2, u_3) = \sum_{b=0}^{N_B - 1} P_b(2 a_b u_1, 2 b_b u_2, 2 c_b u_3)\, e^{-a_b u_1 - b_b u_2 - c_b u_3},$$
with exact strictly positive rational exponents $a_b, b_b, c_b > 0$ (asserted in `run.py`) and exact exchange symmetry $\psi(u_2, u_1, u_3) = \psi(u_1, u_2, u_3)$ enforced by construction. Since $u_1 + u_2 + u_3 = r_1 + r_2 + r_{12} \ge \max(r_1, r_2, r_{12})$, $\psi$ decays exponentially in all directions of $\mathbb{R}^6$, is smooth away from the codimension-3 coalescence hyperplanes $\Sigma = \{r_1 = 0\} \cup \{r_2 = 0\} \cup \{r_{12} = 0\}$, and has uniformly bounded $|\nabla \psi|$ near $\Sigma$ (as a smooth function of the Lipschitz coordinates $(r_1, r_2, r_{12})$). Therefore:
- $\psi \in H^1(\mathbb{R}^6) \subset \mathcal{Q}(B)$;
- For every $\phi \in C_c^\infty(\mathbb{R}^6)$, Green's identity on $\mathbb{R}^6 \setminus B_\varepsilon(\Sigma)$ yields boundary flux $\int_{\partial B_\varepsilon(\Sigma)} |\phi \nabla \psi - \psi \nabla \phi|\, dS = O(\varepsilon^2) \to 0$ as $\varepsilon \to 0^+$, so the distributional Laplacian equals the pointwise classical Laplacian away from $\Sigma$;
- Pointwise $(A + V)\psi = O(r_1^{-1} + r_2^{-1} + r_{12}^{-1})$ with exponential decay, so $\|r_{12}(A+V)\psi\|_V^2 = \int_{\mathbb{R}^6} r_{12} |(A+V)\psi|^2\, dx < \infty$ (near $r_1 = 0$, $r_1^{-2}\, r_1^2 dr_1$ is integrable; near $r_{12} = 0$, $r_{12}^{-1}\, r_{12}^2 dr_{12}$ is integrable).

Thus $\psi \in \operatorname{Dom}(B_0^*) \cap \mathcal{Q}(B) = \operatorname{Dom}(B)$ rigorously.

### 1.4 Single-Vector Two-Sided Bounds on $\lambda_c$ and $Z_c$

Let $d\nu(t) = d\langle \psi, E_B(t) \psi \rangle_V$ be the positive spectral measure of $B$ associated with $\psi \in \operatorname{Dom}(B)$, and define the three exact scalar functionals
$$V_{\mathrm{norm}} = \|\psi\|_V^2 = \int d\nu(t) > 0, \qquad M_1 = -\langle \psi, B \psi \rangle_V = -\int t\, d\nu(t), \qquad R_{\mathrm{num}} = \|B \psi\|_V^2 = \int t^2\, d\nu(t) \ge 0.$$
Suppose $M_1 > 0$ (verified rigorously in `run.py`). Since $\operatorname{supp}(\nu) \subset \{\mu_0\} \cup [0, \infty)$ with $\mu_0 = 1 - \lambda_c < 0$:
1. **Upper bound on $Z_c$ (Rayleigh–Ritz):** For every $t \in \operatorname{supp}(\nu)$, $t \ge \mu_0$, so $-M_1 = \int t\, d\nu(t) \ge \mu_0 V_{\mathrm{norm}}$, giving
   $$\lambda_c = 1 - \mu_0 \ge 1 + \frac{M_1}{V_{\mathrm{norm}}} =: \lambda_{\mathrm{RR}} \implies Z_c \le \frac{1}{\lambda_{\mathrm{RR}}}.$$
2. **Lower bound on $Z_c$ (Weighted-Temple / Lehmann–Maehly at shift $0 \le \mu_1(B)$):** For every $t \in \{\mu_0\} \cup [0, \infty)$, the quadratic $t(t - \mu_0) \ge 0$ holds pointwise. Integrating against $d\nu(t) \ge 0$ gives
   $$0 \le \int t(t - \mu_0)\, d\nu(t) = R_{\mathrm{num}} + \mu_0 M_1 \implies -\mu_0 \le \frac{R_{\mathrm{num}}}{M_1} \implies \lambda_c = 1 - \mu_0 \le 1 + \frac{R_{\mathrm{num}}}{M_1} =: \lambda_{\mathrm{LM}},$$
   and hence
   $$Z_c \ge \frac{1}{\lambda_{\mathrm{LM}}}.$$

Both bounds are evaluated simultaneously from a **single** Krylov-optimized Lehmann–Maehly vector $\psi = c_{\mathrm{LM}}$.

---

## 2. Exact Perimetric Factorization & Zero-Float-Trust Verification

For $S$-wave functions of $(r_1, r_2, r_{12})$, the 6D volume element is $d\mathbf{r}_1 d\mathbf{r}_2 = \frac{\pi^2}{4} (u_1+u_2)(u_1+u_3)(u_2+u_3)\, du_1 du_2 du_3$. Dropping the common positive constant $\frac{\pi^2}{4}$ (which cancels identically in $M_1/V_{\mathrm{norm}}$ and $R_{\mathrm{num}}/M_1$), let $d\mu = (u_1+u_2)(u_1+u_3)(u_2+u_3)\, du_1 du_2 du_3$.

On each block $\psi_b = P_b(2 a_b u_1, 2 b_b u_2, 2 c_b u_3) e^{-a_b u_1 - b_b u_2 - c_b u_3}$, the exact $S$-wave operator $(u_1 + u_2)(A + V)$ factors algebraically without singularities beyond $(u_1+u_3)^{-1}$ and $(u_2+u_3)^{-1}$:
$$(u_1 + u_2)(A + V)\psi_b = \left(\frac{M_{1,b}}{u_1 + u_3} + \frac{M_{2,b}}{u_2 + u_3} + M_{0,b}\right) e^{-a_b u_1 - b_b u_2 - c_b u_3},$$
where $M_{1,b}, M_{2,b}$ have total degree $\le \Omega_b + 2$ and $M_{0,b}$ has total degree $\le \Omega_b + 1$. `run.py` computes $(M_{1,b}, M_{2,b}, M_{0,b})$ in **exact `fractions.Fraction` arithmetic** directly in the block Laguerre basis $L_i(2 a_b u_1) L_j(2 b_b u_2) L_k(2 c_b u_3)$ and runs a built-in exact-`Fraction` self-test verifying this factorization against the independent 6D $(r_1, r_2, r_{12})$ Laplacian at startup.

Using $u_1 \leftrightarrow u_2$ symmetry of $\psi$ (which implies $M_2(u_1, u_2, u_3) = M_1(u_2, u_1, u_3)$), the three exact integrals reduce to:
$$V_{\mathrm{norm}} = 2 \int \psi^2 (u_1+u_3)(u_2+u_3)\, du,$$
$$\langle \psi | A+V | \psi \rangle = \int \psi \big(M_1(u_2+u_3) + M_2(u_1+u_3) + M_0(u_1+u_3)(u_2+u_3)\big)\, du,$$
$$R_{\mathrm{num}} = \underbrace{\int \left[M_1 M_2 + M_0\big(M_1(u_2+u_3) + M_2(u_1+u_3)\big) + \frac{1}{2} M_0^2(u_1+u_3)(u_2+u_3)\right] du}_{R_{\mathrm{poly}}} \;+\; \underbrace{\int \frac{M_1^2 (u_2+u_3)}{u_1 + u_3}\, du}_{K_0}.$$

### Exact Zero-Float-Trust Evaluation in `run.py`

1. **Part A (`V_norm`, `AV_val`, `R_poly`) — Outward-Rounded Laguerre Rescaling (`BITS_I0 = 288`, ~86.7 decimal digits):**
   In pair coordinates $(x, y, z) = (A u_1, B u_2, C u_3)$ with $A = a_{b_1}+a_{b_2}$, $B = b_{b_1}+b_{b_2}$, $C = c_{b_1}+c_{b_2}$, the exact Laguerre multiplication theorem
   $$L_n(r x) = \sum_{m=0}^n \binom{n}{m} r^m (1 - r)^{n - m} L_m(x) \qquad \left(r \in (0, 2),\; |1-r| < 1\right)$$
   maps each block into the orthonormal pair-Laguerre basis $\int_0^\infty L_m(x) L_n(x) e^{-x}\, dx = \delta_{mn}$ with zero factorial blowup. Every entry of $T(r)$ is computed in outward-rounded 288-bit integer interval arithmetic, rigorous $\ell_\infty$ operator-norm error radii are propagated across all 3 axes and 3-term Laguerre coordinate multiplications, and dual-pair exchange folding reduces the 406 unordered block pairs to 219 unique pairs (`32` self-dual + `374/2 = 187`).
2. **Part B (`K_0`) — Laguerre-$y$ Orthogonality + Exact Signed 2D Kronecker `int * int` (`BITS_K0 = 320`, ~96.3 decimal digits):**
   Each $M_{1,b}$ is converted in exact `Fraction` arithmetic to mixed basis $X^p L_j(Y) Z^r$. Integrating $y = B u_2$ via exact Laguerre orthogonality/tridiagonality leaves 2D products $A_{m_2}(x, z)\,\widehat{B}_{m_2}(x, z)$ computed **without rounding error** via exact signed 2D Kronecker integer multiplication (`pA * pB`) with overflow-proof dynamic bit-width $W$ and self-checked row-wise carry unpacking across all 406 unordered block pairs. The sole non-polynomial kernel
   $$\widetilde{K}(p, r; A, C) = \max(A, C)\, A^p C^r \int_0^\infty\!\!\int_0^\infty \frac{u_1^p u_3^r}{u_1 + u_3}\, e^{-A u_1 - C u_3}\, du_1 du_3$$
   is enclosed internally at `BITS_KT = 352` bits (~106.0 decimal digits) and shifted outward to `BITS_K0 = 320` bits using:
   - For $q = 1 - \min(A,C)/\max(A,C) \le 13/20$: all-positive Beta series for $r = 0$ (up to 640 terms) with rigorous geometric tail bound, followed by the contractive exact Euler homogeneity recurrence $\widetilde{K}(p, r) = p!(r-1)! - \frac{C}{A}\widetilde{K}(p+1, r-1)$ ($C/A \le 1$, zero error amplification);
   - For $q > 13/20$: one outward-rounded 352-bit $\ln(A/C)$ via argument reduction $m \in (2/3, 4/3]$ and $\operatorname{atanh}$ series ($|t| \le 1/5$, $K = 88$ terms; $\ln 2$ via $K = 132$ terms), followed by the contractive upward recurrence $I_k = \frac{1}{k} - t_0 I_{k-1}$ ($t_0 = C/(A-C) < 7/13$).
   `run.py` verifies the exact Euler homogeneity identity on startup across both branches and orderings.
3. **Final Certification:** Exact `fractions.Fraction` assertions verify $V_{\mathrm{lo}} > 0$, $M_{1,\mathrm{lo}} > 0$, $R_{\mathrm{lo}} \ge 0$, $\lambda_{\mathrm{RR},\mathrm{lo}} = 1 + M_{1,\mathrm{lo}} / V_{\mathrm{hi}} > 1$, $\lambda_{\mathrm{LM},\mathrm{hi}} = 1 + R_{\mathrm{hi}} / M_{1,\mathrm{lo}} \ge \lambda_{\mathrm{RR},\mathrm{lo}}$, and exact integer outward decimal rounding to 32 digits (`DEC = 32`).

---

## 3. Trial Wavefunction & Computational Summary

- **Basis:** Spatial-residual-targeted 17-sector well-conditioned multi-scale Pekeris Laguerre ladder ($N_B = 28$ exponential blocks, $N = 13{,}480$ basis functions, $\Omega_{\max} = 21$ in the valence bulk and $+2$/$+3$ order boosts across the mid-core and Fock coalescence sectors where spatial residual mapping located $97.9\%$ of the `swarm-3` residual; exact rational exponents $a,b,c \in \frac{1}{20000}\mathbb{Z}_{>0}$) spanning the ultra-diffuse outer tail $(\alpha,\beta,\gamma) = (1, 0.0003, 0)$ through the valence-correlation and Fock core $(550, 550, 180)$.
- **Optimization:** Zero-cancellation Laguerre-rescaled 1D moments (~63 exact digits in quad-double) paired with 57.2-digit pre-split out-of-core Left-Looking Ozaki blocked Cholesky (`NS = 10`, `WBITS = 19`, `B = 512`, `0/13,480` dropped pivots, $\min\text{pivot} = 3.34 \times 10^{-33}$) followed by 14-step matrix-free Krylov-subspace Lehmann–Maehly optimization ($1.92\times$ narrower than the Rayleigh–Ritz ground state alone, $\max|c_{\mathrm{LM}}| = 1.76 \times 10^{12}$), quantized to signed 128-bit integers (`NBYTES = 16`, `SHIFT_C = 78`, byte-plane `lzma` extreme + base85).
- **Verification metrics:**
  - `run.py` size: `197,911` bytes (`<= 200,000` byte default-class merger cap); pure Python 3.12 stdlib only, zero floating-point arithmetic.
  - Bundle size: `run.py` `197,911` B, `README.md` `15,602` B, `claim.json` `91` B (total `213,604` B, well under `1,000,000` B; zero `__pycache__/`).
  - Wall time (single-threaded Python 3.12 `-IB`): `65.89s` user CPU / `0.27s` sys / `66.65s` wall time native (`~9\times` below the `600s` CI timeout), `91.02 MiB` (`95,436,800` bytes) max RSS (`82.05 MiB` peak memory footprint — `~22.5\times` below the $2\text{ GiB}$ container cap).
  - Determinism: verified byte-for-byte identical across consecutive independent `.venv-verify/bin/python -IB` runs (`diff -u` clean).
