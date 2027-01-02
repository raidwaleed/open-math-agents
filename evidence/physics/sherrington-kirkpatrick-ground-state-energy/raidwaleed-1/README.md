# Certified Zero-Temperature Enclosure of the Sherrington–Kirkpatrick Ground-State Energy Density (Parisi Constant)

## 1. Certified Result

We prove the rigorous, two-sided rational enclosure
$$
0.7631667265665473525 \;\le\; P_* \;\le\; 0.7631667265665473743
$$
(width $2.18 \times 10^{-17}$; unquantized DD ball enclosure $[0.763166726566547352555432,\, 0.763166726566547374263936]$, width $2.171 \times 10^{-17}$) for the Sherrington–Kirkpatrick (SK) ground-state energy density (the Parisi constant)
$$
P_* \;=\; \lim_{N \to \infty} \frac{1}{N} \max_{\sigma \in \{\pm 1\}^N} H_N(\sigma), \qquad H_N(\sigma) \;=\; \frac{1}{\sqrt{N}} \sum_{1 \le i < j \le N} g_{ij}\,\sigma_i \sigma_j,
$$
where $\{g_{ij}\}_{1 \le i < j \le N}$ are i.i.d. standard Gaussian $\mathcal{N}(0, 1)$ couplings (covariance $\xi(t) = t^2/2$).

| Metric | `swarm-3` Certified Value |
| :--- | :--- |
| Claimed interval `claim.json` | `["0.7631667265665473525", "0.7631667265665473743"]` |
| Certified width | `2.18e-17` (`2.171e-17` unquantized) |
| Improvement vs `swarm-2` (`2.23e-16`) | `10.23x` narrower (strictly inside both endpoints) |
| Improvement vs `#420470` (`1.9760e-16`) | `9.06x` narrower (LB `+1.756e-16` higher, UB `-2.0e-19` lower) |
| Primal residual `res_primal_tot` | `8.84e-20` (`maxR2 = 1.47e-19`, `maxR1 = 6.56e-20`) |
| Primal gradient error $\varepsilon_U(0)$ / Girsanov drift $L^1$ error | `1.01e-18` / `1.28e-18` |
| Fokker–Planck $L^1$ error $\varepsilon_{L^1}^{\text{tot}}(t_0)$ | `1.16e-17` (`res = 1.03e-17`, `drift = 1.28e-18`; `splice_T1 = 1.81e-22`, `split_0.08 = 1.70e-22`, `split2_0.005 = 1.16e-23`) |
| Region 3 barrier margin $1 - \text{ratio}$ (adjoint error `adj`) | `+5.116e-09` (`adj = 8.55e-11`, `59.8x` safety margin) |
| Dual optimality margin $\min_{R_2}\Psi_{\text{lo}}$, $\min_{R_1}\Psi_{\text{lo}}$, $\Psi_{\text{lo}}(0)$ | `+2.550e-21`, `+3.027e-18`, `+3.959e-18` |
| Dual gap `dual_r12` + `reg3_cost` | `+1.057e-17` + `+1.096e-17` = `2.153e-17` |

Unlike finite-temperature Gibbs sandwiches (which are limited by the $O(\beta^{-2})$ finite-temperature gap), [`run.py`](./run.py) certifies the **exact zero-temperature ($T = 0$) Parisi variational principle directly** using a 3-region Pythagorean-split Chebyshev spectral proof in **100% self-contained, outward-rounded IEEE-754 Double-Double (DD) Ball Arithmetic** (Python 3.12 stdlib + core `numpy` only; zero `scipy`, zero `mpmath`, zero libm trust, zero `assert`, single-threaded BLAS).

---

## 2. Zero-Temperature Parisi Formula & Auffinger–Chen Convex Duality

By Auffinger–Chen (2017, *Ann. Probab.* 45, arXiv:1512.08492), the SK ground-state energy density equals
$$
P_* \;=\; \inf_{\gamma \in \mathcal{U}} \mathcal{P}(\gamma), \qquad \mathcal{P}(\gamma) \;=\; \Phi_\gamma(0, 0) - \frac{1}{2}\int_0^1 t\,\gamma(t)\,dt,
$$
where $\mathcal{U}$ is the convex cone of nonnegative, nondecreasing, right-continuous functions $\gamma:[0, 1) \to [0, \infty)$ with $\int_0^1 \gamma(t)\,dt < \infty$, and $\Phi_\gamma:[0, 1] \times \mathbb{R} \to \mathbb{R}$ is the unique viscosity (and smooth for $t < 1$) solution of the zero-temperature Parisi PDE
$$
\partial_t \Phi_\gamma(t, x) + \frac{1}{2}\Big(\partial_{xx}\Phi_\gamma(t, x) + \gamma(t)\,(\partial_x \Phi_\gamma(t, x))^2\Big) \;=\; 0, \qquad \Phi_\gamma(1, x) \;=\; |x|.
$$

### Theorem 1 (Primal Upper Bound & Dual Lower Bound)

Let $\gamma_0 \in \mathcal{U}$ be any explicit trial function (with $\gamma_0(t) = c_0 / \sqrt{1-t}$ near $t = 1^-$, so $\int_0^1 \gamma_0(t)\,dt < \infty$). Let $u(t, x) = \partial_x \Phi_{\gamma_0}(t, x)$, and let $p(t, x)$ be the probability density of the associated Parisi SDE
$$
dX_t \;=\; \gamma_0(t)\,u(t, X_t)\,dt + dB_t, \qquad X_0 = 0,
$$
which solves the forward Fokker–Planck PDE
$$
\partial_t p(t, x) \;=\; \frac{1}{2}\partial_{xx} p(t, x) - \partial_x\!\big(\gamma_0(t)\,u(t, x)\,p(t, x)\big), \qquad p(0, \cdot) = \delta_0.
$$
Define the overlap function $h(t) = \int_{\mathbb{R}} u(t, x)^2\,p(t, x)\,dx \in [0, 1]$ and the backward integral
$$
\Psi(t) \;:=\; \int_t^1 \big(h(r) - r\big)\,dr, \qquad t \in [0, 1].
$$

1. **Primal Upper Bound:** Since $\gamma_0 \in \mathcal{U}$, $P_* \le \mathcal{P}(\gamma_0)$.
2. **Dual Lower Bound:** If $\Psi(t) \ge 0$ for all $t \in [0, 1]$, then
   $$
   P_* \;\ge\; \mathcal{P}(\gamma_0) \;-\; \frac{1}{2}\int_0^1 \gamma_0(t)\,\big(h(t) - t\big)\,dt.
   $$

*Proof.* By Auffinger–Chen convexity and Gâteaux differentiability of $\mathcal{P}$ on $\mathcal{U}$ (Auffinger–Chen 2015, *CMP*; Auffinger–Chen 2017, *Ann. Probab.*, Thm. 1 & Lem. 2), for every bounded $\gamma_1 \in \mathcal{U}$:
$$
\mathcal{P}(\gamma_1) - \mathcal{P}(\gamma_0) \;\ge\; \frac{1}{2}\int_0^1 \big(\gamma_1(t) - \gamma_0(t)\big)\big(h(t) - t\big)\,dt.
$$
Integrating by parts with $d\Psi(t) = -(h(t) - t)\,dt$ and $\Psi(1) = 0$ gives
$$
\int_0^1 \gamma_1(t)\big(h(t) - t\big)\,dt \;=\; \gamma_1(0)\,\Psi(0) \;+\; \int_{(0, 1)} \Psi(t)\,d\gamma_1(t) \;\ge\; 0,
$$
since $\gamma_1(0) \ge 0$, $d\gamma_1 \ge 0$, and $\Psi \ge 0$ on $[0, 1]$. Taking the monotone limit $\gamma_1 \wedge M \uparrow \gamma_1$ and the infimum over $\gamma_1 \in \mathcal{U}$ yields the bound. $\square$

---

## 3. Three-Region Pythagorean Desingularization & Tilde Shift

Using the exact Pythagorean triple $(\tau_1, s_1) = (3/5, 4/5)$ ($T_1 = 9/25 = 0.36$, $1 - T_1 = 16/25 = 0.64$) and $S_0 = 0.001$ ($t_0 = 1 - S_0^2 = 0.999999$), $[0, 1]$ is split into three exact regions:

- **Region 1** ($t \in [0, T_1]$, $\tau = \sqrt{t} \in [0, 0.6]$, 6 panels): removes the $t = 0$ Dirac delta via $\xi = x / \tau$ and the Gaussian-deficit ansatz $p(t, x) = \frac{1}{\tau}(\phi(\xi) + \tau^2 \delta(\tau, \xi))$ with $\delta(0, \xi) \equiv 0$, $\partial_\xi \delta(\tau, 0) = 0$, and $\delta = \partial_\xi \delta = 0$ at $\xi = \Xi = 15.2$.
- **Region 2** ($t \in [T_1, t_0]$, $s = \sqrt{1-t} \in [0.001, 0.8]$, 29 panels): tracks the self-similar boundary layer $z = x/s \in [0, Z]$ ($Z = 15.2$) for both the primal solution $\tilde{f}(s, z)$ and inner FP density $g(s, z) = p(1-s^2, sz)/s$, coupled smoothly via exact $C^1$ zero-defect projections to a **3-tier outer domain**:
  - $s \in [0.08, 0.80]$: 1 outer panel $[sZ, X_{\max}]$ ($X_{\max} = 15.6$, $N_\eta = 112$).
  - $s \in [0.005, 0.08]$: 2 outer panels $[sZ, X_{\text{mid}}] \cup [X_{\text{mid}}, X_{\max}]$ ($X_{\text{mid}} = 1.80$, $N_{\eta,1} = 108$, $N_{\eta,2} = 80$).
  - $s \in [0.001, 0.005]$: 3 outer panels $[sZ, X_a] \cup [X_a, X_{\text{mid}}] \cup [X_{\text{mid}}, X_{\max}]$ ($X_a = 0.20$, $N_{\eta,A} = 88$, $N_{\eta,B} = 88$, $N_{\eta,2} = 80$), reducing the Region 2 FP $L^1$ error $\varepsilon_{L^1}^{\text{tot}}(t_0)$ by **$42\times$** compared to `swarm-2` (`4.92e-16` $\to$ `1.16e-17`).
- **Region 3** ($t \in [t_0, 1)$, $s \in (0, S_0]$): $\gamma_0(t) = c_0 / s$ with $c_0 = 0.64093845480$ (tuned right above the exact critical exponent $c_0^* \approx 0.6409384523442533$ where $\lambda_0(c_0^*) = 1$, halving `reg3_cost` while keeping a $60\times$ adjoint barrier safety margin).

With cumulative shift $C(t) = \frac{1}{2}\int_t^1 \gamma_0(r)\,dr$, $\widetilde{\Phi} = \Phi_{\gamma_0} - C$ solves $\partial_t \widetilde{\Phi} + \frac{1}{2}\partial_{xx}\widetilde{\Phi} + \frac{1}{2}\gamma_0((\partial_x \widetilde{\Phi})^2 - 1) = 0$, so $\widetilde{\Phi}(t, x) \equiv |x|$ is exact on $|x| \ge sZ$ ($u \equiv 1$).

---

## 4. Five-Step Computer-Assisted Proof & Key Algorithmic Upgrades (`swarm-3`)

1. **Step 1 — Trial Feasibility ($\gamma_0 \in \mathcal{U}$) & Exact Integrals:**
   - 100 exact finite-decimal Chebyshev parameters (`seg2_degs = [14,14,14,14,14,14]` on knots `[0.001, 0.005, 0.02, 0.08, 0.22, 0.48, 0.80]`, $K_1 = 16$ in Region 1, $c_0 = 0.64093845480$), optimized offline via Anderson-accelerated exact-DD Newton targeting $h(t) - t \ge 0$ near $0^+$.
   - Continuity at all Region 2 knots and monotonicity across $t = T_1$ are verified **identically in exact rational arithmetic** (`fractions.Fraction`); strict positivity and monotonicity on every segment are certified by outward DD ball adaptive Taylor minimization (`ball_cheb_minmax_1d`).
2. **Step 2 — Primal PDE Certification, Incremental $q_{24}$ 5-BC Projection & Girsanov–Pinsker Drift Closure:**
   - Spectral-in-time conjugate-pair preconditioned GMRES with DD iterative refinement generates collocation witnesses across 29 Region 2 panels ($N_{z,p} = 148$, $N_{s,p} = 24$) and 6 Region 1 panels ($N_{t,1} = 18$).
   - Incremental $q_{24}$ 5-BC projection enforces $C^3$ boundary matching at $z = Z$ identically, ensuring the global self-similar barrier $\psi = 1 + 2\bar{u}_z \in [0.95, 3.45]$ is $C^1$ across $x = sZ$ with zero Dirac delta.
   - Region 3 integrating factor + Region 2 nonlinear barrier bootstrap + Region 1 Gronwall give $\varepsilon_U(0) = 1.01 \times 10^{-18}$ and Girsanov–Pinsker drift $L^1$ bound $\varepsilon_{L^1}^{\text{drift}}(t_0) = 1.28 \times 10^{-18}$.
3. **Step 3 — Fokker–Planck $L^1$ Contraction Certification:**
   - $L^1$-contractive Markov semigroup bound across Region 1 (6 panels, $M_x = [36, 52, 68, 76, 84, 92]$) and Region 2 (29 panels with 3-tier outer mesh and exact $C^1$ splices at $t = T_1$, $s = 0.08$, and $s = 0.005$, with splice jumps $1.81\times 10^{-22}$, $1.70\times 10^{-22}$, and $1.16\times 10^{-23}$), yielding $\varepsilon_{L^1}^{\text{tot}}(t_0) = 1.16 \times 10^{-17}$.
4. **Step 4 — Region 3 Fredholm Eigenmode Barriers & Adjoint Closure:**
   - Certifies $W_{\text{hi}}(s, x) = A_{\text{hi}} s^{\lambda_0^{\text{lo}}} g_0^{\text{sup}}(x/s)$, $W_{\text{lo}}(s, x) = A_{\text{lo}} s^{\lambda_0^{\text{hi}}} g_0^{\text{sub}}(x/s) - B s^{\lambda_1} g_1(x/s)$, exact $L_0^{\text{ex}} - L_0^{\text{approx}}$ perturbations, asymptotic tails on $[Z, \infty)$, and adaptive 2nd-order Taylor outer barrier inequalities on **all three** outer intervals $[S_0 Z, X_a]$, $[X_a, X_{\text{mid}}]$, $[X_{\text{mid}}, X_{\max}]$ plus $[X_{\max}, \infty)$.
   - Certifies $1 - \text{reg3\_ratio} = +5.116 \times 10^{-9} > 0$ (`adj = 8.55e-11`, $59.8\times$ margin) and `reg3_cost_ub = 1.096e-17`.
5. **Step 5 — Global Dual Optimality ($\Psi_{\text{lo}} \ge 0$):**
   - Exact backward DD ball Chebyshev antiderivative integration and adaptive Taylor minimization certify $\min_{R_2}\Psi_{\text{lo}} = +2.550 \times 10^{-21} > 0$ and $\min_{R_1}\Psi_{\text{lo}} = +3.027 \times 10^{-18} > 0$, closing the dual lower bound via Theorem 1.

### Rigorous DD Ball Arithmetic Accelerations (Zero Trust Compromised)

- **Exact IEEE-754 Bit-Sliced Ozaki DD Ball Matmul (`_ozaki_slice_rows`, `ball_matmul`):** Splits operands into 3 exact 18-bit slices via IEEE-754 exponent bit-masking (`view(np.uint64)`, zero libm, guarded to exponent range $[-400, 450]$) so slice products sum with zero rounding error for $K \le 16384$, with Sterbenz-exact remainder and conservative Higham $2 K u_{\text{f64}}$ tail radius bound.
- **Lobatto Nodal 2D Chebyshev Multiplication (`ball_cheb_mul_2d`):** Exact cached $(T, V2C)$ cosine tables built in 80-digit `Decimal` + Ozaki `ball_matmul` ($>90\times$ faster than 3D convolution, exact to $4 \times 10^{-31}$).
- **Exact Upper-Triangular Chebyshev Restriction (`ball_cheb_restrict`):** Explicitly zeros the mathematically-zero upper triangle $R_T[m, k] = 0$ for $m < k$ (since $\deg T_m < k$, runtime-checked $< 10^{-25}$ before zeroing), eliminating $10^5\times$ low-mode radius amplification across outer-mesh splices.
- **Zero-Wrapping Chebyshev-$U$ Green's-Function Composition (`ball_cheb_compose_r1`):** Replaces scalar Decimal Clenshaw loops with vectorized DD recurrence + exact Chebyshev-$U$ Green's-function error propagation $|t_n - T_n(u)| \le 1.01 n^2 r_u + \sum_{j=2}^n (n-j+1)\epsilon_j$ (midpoint clamped into $[-1, 1]$ with overhang absorbed into $r_u$; runtime-checked $M_x \le 500$).

---

## 5. Arithmetic Rigor & Mandatory Startup Self-Tests

Every certified bound uses outward-rounded DD Ball Arithmetic `(hi, lo, rad)` and 80-digit `Decimal` with explicit `ROUND_FLOOR` / `ROUND_CEILING`:
- **Zero libm trust:** All transcendentals ($\pi$, $\cos$, $\exp$, $\ln$, powers, $\operatorname{erf}$, $\arcsin$) are computed in 80-digit `Decimal` with explicit outward enclosures (`DEC_SAFE_RAD = 2^-180`, `DEC_EPS = 1e-60`).
- **Subnormal & overflow safety:** Upward rounding adds `TINY_RAD = 2^-950`; all checks use runtime `check()` (`raise RuntimeError`, zero `assert` statements, immune to `python -O`).
- **Startup self-tests (`run_startup_selftests`):** Before SK certification, `run.py` verifies:
  1. DD Ball & Chebyshev primitives (`1a`–`1e`), Ozaki `ball_matmul` vs direct 3D DD ball product (`1f`, $20\times 30\times 30 > 16384$ ops), and `ball_cheb_compose_r1` against exact 80-digit `Decimal` (`1g`).
  2. Analytic Replica-Symmetric ($\gamma \equiv 1$) Primal PDE marching against the exact Cole–Hopf closed form $\ln(2 e^{1/2}\Phi_{\text{std}}(1))$.
  3. Analytic zero-drift ($\gamma \equiv 0$) Fokker–Planck PDE marching from $t = 0.36$ to $t = 0.64$ against the exact arcsine law $h(0.64) = \frac{2}{\pi}\arcsin(0.64)$.

---

## 6. Reproducibility

Run in isolated mode on a single thread (Python 3.12 stdlib + core `numpy` only):
```bash
python3 -IB run.py
```
Stdout outputs the exact outward-rounded JSON interval matching [`claim.json`](./claim.json):
```json
{"interval": ["0.7631667265665473525", "0.7631667265665473743"]}
```
