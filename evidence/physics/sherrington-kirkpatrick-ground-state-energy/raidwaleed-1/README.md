# Certified Zero-Temperature Enclosure of the Sherrington–Kirkpatrick Ground-State Energy Density (Parisi Constant)

## 1. Certified Result

We prove the rigorous, two-sided rational enclosure
$$
0.763166726566547152 \;\le\; P_* \;\le\; 0.763166726566547375
$$
(width $2.23 \times 10^{-16}$; unquantized DD ball enclosure $[0.763166726566547152250338,\, 0.763166726566547374248597]$, width $2.220 \times 10^{-16}$) for the Sherrington–Kirkpatrick (SK) ground-state energy density (the Parisi constant)
$$
P_* \;=\; \lim_{N \to \infty} \frac{1}{N} \max_{\sigma \in \{\pm 1\}^N} H_N(\sigma), \qquad H_N(\sigma) \;=\; \frac{1}{\sqrt{N}} \sum_{1 \le i < j \le N} g_{ij}\,\sigma_i \sigma_j,
$$
where $\{g_{ij}\}_{1 \le i < j \le N}$ are i.i.d. standard Gaussian $\mathcal{N}(0, 1)$ couplings (covariance $\xi(t) = t^2/2$).

| Metric | Certified Value |
| :--- | :--- |
| Claimed interval `claim.json` | `["0.763166726566547152", "0.763166726566547375"]` |
| Certified width | `2.23e-16` (`2.220e-16` unquantized) |
| Primal residual `res_primal_tot` | `7.32e-20` (`maxR2 = 6.87e-19`, `maxR1 = 1.09e-19`) |
| Primal gradient error $\varepsilon_U(0)$ / Girsanov drift $L^1$ error | `9.60e-18` / `1.55e-17` |
| Fokker–Planck $L^1$ error $\varepsilon_{L^1}^{\text{tot}}(t_0)$ | `4.92e-16` (`res = 4.76e-16`, `drift = 1.55e-17`; `splice_T1 = 1.81e-22`, `split_0.08 = 2.11e-20`) |
| Region 3 barrier margin $1 - \text{ratio}$ (adjoint error `adj`) | `+4.159e-08` (`adj = 3.63e-09`, `11.5x` safety margin) |
| Dual optimality margin $\min_{R_2}\Psi_{\text{lo}}$, $\min_{R_1}\Psi_{\text{lo}}$, $\Psi_{\text{lo}}(0)$ | `+2.077e-20`, `+1.140e-16`, `+1.671e-16` |
| Dual gap `dual_r12` + `reg3_cost` | `+2.014e-16` + `+2.047e-17` = `2.219e-16` |
| Verification runtime (`physics-sandbox-amd64` Docker, 1 CPU, 2 GiB) | `401.0s` wall (`399.0s` internal), peak `923.3 MiB`, `ExitCode=0`, `OOMKilled=false` |

Unlike finite-temperature Gibbs sandwiches (which are fundamentally limited by the $O(\beta^{-2})$ finite-temperature gap), [`run.py`](./run.py) certifies the **exact zero-temperature ($T = 0$) Parisi variational principle directly** using a 3-region Pythagorean-split Chebyshev spectral proof in **100% self-contained, outward-rounded IEEE-754 Double-Double (DD) Ball Arithmetic** (Python 3.12 stdlib + core `numpy` only; zero `scipy`, zero `mpmath`, zero libm trust, zero `assert`).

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

Let $\gamma_0 \in \mathcal{U}$ be any explicit trial function (in our proof, $\gamma_0(t) = c_0 / \sqrt{1-t}$ near $t = 1^-$, so $\int_0^1 \gamma_0(t)\,dt < \infty$). Let $u(t, x) = \partial_x \Phi_{\gamma_0}(t, x)$, and let $p(t, x)$ be the probability density of the associated Parisi SDE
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

*Proof.* By Auffinger–Chen convexity and Gâteaux differentiability of $\mathcal{P}$ on $\mathcal{U}$ (Auffinger–Chen 2015, *CMP*; Auffinger–Chen 2017, *Ann. Probab.*, Thm. 1 & Lem. 2), for every $\gamma_1 \in \mathcal{U}$ with $\gamma_1 \in L^\infty[0, 1)$ (and by monotone approximation $\gamma_1 \wedge M \uparrow \gamma_1$ for general $\gamma_1 \in \mathcal{U}$, since $\mathcal{P}(\gamma_1 \wedge M) \to \mathcal{P}(\gamma_1)$):
$$
\mathcal{P}(\gamma_1) - \mathcal{P}(\gamma_0) \;\ge\; \frac{1}{2}\int_0^1 \big(\gamma_1(t) - \gamma_0(t)\big)\big(h(t) - t\big)\,dt.
$$
For any bounded nondecreasing right-continuous $\gamma_1 \in \mathcal{U}$, integrate by parts with $d\Psi(t) = -(h(t) - t)\,dt$ and $\Psi(1) = 0$:
$$
\int_0^1 \gamma_1(t)\big(h(t) - t\big)\,dt \;=\; \gamma_1(0)\,\Psi(0) \;+\; \int_{(0, 1)} \Psi(t)\,d\gamma_1(t) \;\ge\; 0,
$$
because $\gamma_1(0) \ge 0$, $d\gamma_1 \ge 0$, and $\Psi(t) \ge 0$ everywhere on $[0, 1]$. Therefore
$$
\mathcal{P}(\gamma_1) \;\ge\; \mathcal{P}(\gamma_0) - \frac{1}{2}\int_0^1 \gamma_0(t)\big(h(t) - t\big)\,dt
$$
for every bounded $\gamma_1 \in \mathcal{U}$, and hence for all $\gamma_1 \in \mathcal{U}$ by truncation $\gamma_1 \wedge M$. Taking the infimum over $\gamma_1 \in \mathcal{U}$ gives the claim. $\square$

---

## 3. Three-Region Pythagorean Desingularization & Tilde Shift

At $T = 0$, the exact Parisi minimizer satisfies $\gamma_*(t) \sim c_* / \sqrt{1-t}$ as $t \to 1^-$ ($c_* \approx 0.6409384560$), while $p(t, x)$ starts from a Dirac delta $\delta_0(x)$ at $t = 0$. To resolve **both** endpoints with spectral accuracy and exact rational domain boundaries, we use the exact Pythagorean triple $(\tau_1, s_1) = (3/5, 4/5)$ so that $T_1 = \tau_1^2 = 9/25 = 0.36$ and $1 - T_1 = s_1^2 = 16/25 = 0.64$, together with $S_0 = 0.001$ ($t_0 = 1 - S_0^2 = 0.999999$), splitting $[0, 1]$ into three exact regions:

- **Region 1** ($t \in [0, T_1]$, $\tau = \sqrt{t} \in [0, 0.6]$): removes the $t = 0$ Dirac delta via $\xi = x / \tau$ and the Gaussian-deficit ansatz
  $$
  p(t, x) \;=\; \frac{1}{\tau}\Big(\phi(\xi) + \tau^2 \delta(\tau, \xi)\Big), \qquad \phi(\xi) = \frac{1}{\sqrt{2\pi}}e^{-\xi^2/2},
  $$
  with $\delta(0, \xi) \equiv 0$, $\partial_\xi \delta(\tau, 0) = 0$, and $\delta(\tau, \xi) = \partial_\xi \delta(\tau, \xi) = 0$ at $\xi = \Xi = 15.2$.
- **Region 2** ($t \in [T_1, t_0]$, $s = \sqrt{1-t} \in [S_0, S_1] = [0.001, 0.8]$): tracks the self-similar boundary layer $z = x/s \in [0, Z]$ ($Z = 15.2$) for both the primal solution and the inner FP density $g(s, z) = p(1-s^2, sz)/s$, coupled smoothly to an outer domain $[sZ, X_{\max}]$ ($X_{\max} = 15.6$), split into two outer panels $[sZ, X_{\text{mid}}] \cup [X_{\text{mid}}, X_{\max}]$ ($X_{\text{mid}} = 1.35$) on $s \in [0.001, 0.08]$ to resolve the power-law tail near $s = S_0$.
- **Region 3** ($t \in [t_0, 1)$, $s \in (0, S_0]$): $\gamma_0(t) = c_0 / s$ with $c_0 = 0.6409384560$. Here the primal solution is **strictly self-similar** $\widetilde{\Phi}(1-s^2, sz) = s\,\tilde{f}_0(z)$, and $p(t, x)$ is enclosed globally by exact Fredholm eigenmode super- and sub-solutions.

### Exact Tilde-Shifted Primal PDE

Define the cumulative shift $C(t) = \frac{1}{2}\int_t^1 \gamma_0(r)\,dr$ and set $\widetilde{\Phi}(t, x) = \Phi_{\gamma_0}(t, x) - C(t)$. Then $\widetilde{\Phi}$ solves
$$
\partial_t \widetilde{\Phi} + \frac{1}{2}\partial_{xx}\widetilde{\Phi} + \frac{1}{2}\gamma_0(t)\big((\partial_x \widetilde{\Phi})^2 - 1\big) \;=\; 0, \qquad \widetilde{\Phi}(1, x) = |x|,
$$
so the constant function $|x|$ is an **exact** solution on the outer domain $|x| \ge s Z$ (with $u = \partial_x \widetilde{\Phi} \equiv 1$ and zero outer PDE residual!). In self-similar coordinates $\tilde{f}(s, z) = \widetilde{\Phi}(1-s^2, sz)/s$ and $\tilde{g}(s) = s\,\gamma_0(1-s^2)$, this becomes
$$
s\,\partial_s \tilde{f} - \partial_{zz}\tilde{f} - \tilde{g}(s)\,(\partial_z \tilde{f})^2 - z\,\partial_z \tilde{f} + \tilde{f} + \tilde{g}(s) \;=\; 0,
$$
reducing in Region 3 ($\tilde{g} \equiv c_0$) to the exact 1D ODE $-\tilde{f}_0'' - c_0 (\tilde{f}_0')^2 - z\tilde{f}_0' + \tilde{f}_0 + c_0 = 0$.

---

## 4. Five-Step Computer-Assisted Proof Architecture

### Step 1: Trial Function Feasibility ($\gamma_0 \in \mathcal{U}$) & Exact Integrals

Our explicit trial order parameter $\gamma_0$ is specified by exact finite decimal Chebyshev coefficients:
- Region 3 ($s \in (0, 0.001]$): $\tilde{g}(s) \equiv c_0 = 0.6409384560 > 0$ ($\gamma_0(1-s^2) = c_0/s$ is strictly increasing in $t = 1-s^2$).
- Region 2 ($s \in [0.001, 0.8]$): 6-segment piecewise Chebyshev polynomial $\tilde{g}(s)$ on knots $[0.001, 0.005, 0.02, 0.08, 0.22, 0.48, 0.80]$ with degrees $[11, 12, 12, 12, 12, 12]$. Continuity at all 6 Region 2 knots is verified **identically in exact rational arithmetic** (`fractions.Fraction`). On every segment, outward-rounded DD ball adaptive Taylor minimization (`ball_cheb_minmax_1d`) certifies $\tilde{g}(s) > 0$ and $s\tilde{g}'(s) - \tilde{g}(s) < 0$ (equivalent to $\frac{d}{dt}\gamma_0(t) > 0$).
- Region 1 ($t \in [0, 0.36]$): $\gamma_0(t) = t\,q_1(t)$ with degree-14 Chebyshev $q_1(t)$ (`b0` rounded down at 80 digits so $S_1 T_1 \sum b_k \le \tilde{g}(S_1)$ holds **identically in $\mathbb{Q}$**, guaranteeing monotonicity across $t = T_1$ with zero gap!), and DD ball minimization certifies $\gamma_0'(t) > 0$ on $[0, T_1]$.
- Both $C(0) = \frac{1}{2}\int_0^1 \gamma_0(t)\,dt$ and $\text{Pen}(\gamma_0) = \frac{1}{2}\int_0^1 t\,\gamma_0(t)\,dt$ are integrated exactly in DD Ball Arithmetic.

### Step 2: Primal PDE Certification, Incremental $q_{24}$ 5-BC Projection & Girsanov–Pinsker Drift Closure

We generate high-accuracy Chebyshev collocation witnesses backward in time (from $s = 0$ across 22 panels in Region 2 and 6 panels in Region 1) via spectral-in-time conjugate-pair preconditioned GMRES with DD iterative refinement (purely an untrusted witness generator; every mathematical guarantee comes strictly from the subsequent outward-rounded DD Ball projection and residual evaluation) and project each panel polynomial onto the exact boundary-condition subspace in DD Ball Arithmetic:
- **Exact 5-BC $C^3$ Projection in Region 2 (Incremental $q_{24}$ Trick):** On each Region 2 panel we enforce $\tilde{f}_z(s, 0) = 0$, $\tilde{f}(s, Z) = Z$, $\tilde{f}_z(s, Z) = 1$, $\tilde{f}_{zz}(s, Z) = 0$, and $\tilde{f}_{zzz}(s, Z) = 0$ identically, plus exact $C^0$ continuity to the previous panel $\tilde{f}_{\text{prev}}$. Writing $\tilde{f} = \tilde{f}_{\text{prev}} + D$ where $D$ is constructed solely from the zero-radius collocation center (so $\tilde{f}_{\text{prev}}$ is never differentiated, eliminating exponential radius feedback across panels) and enforcing the 5th BC via the localized polynomial $q_{24}(u) = \frac{1}{6}\big(\frac{1+u}{2}\big)^{24}(u-1)^3$ (which satisfies $q_{24}'(-1) = q_{24}(1) = q_{24}'(1) = q_{24}''(1) = 0$, $q_{24}'''(1) = 1$, and $\|q_{24}\|_\infty \approx 1.4 \times 10^{-4}$) reduces the certified PDE residual by $> 200\times$ while guaranteeing that the global barrier $\psi = 1 + 2\bar{u}_z$ is **$C^1$ across $x = sZ$ with zero Dirac delta**.
- **Comparison Principle for $\Phi_{\gamma_0}$:** Evaluating the exact 2D Chebyshev residual $R_p$ via its certified $\ell^1$ coefficient norm gives the global supremum bound $|\Phi_{\gamma_0}(0, 0) - \bar{\Phi}(0, 0)| \le \text{res}_{\text{primal,tot}}$, certifying the upper bound
  $$
  P_* \;\le\; \mathcal{P}(\gamma_0) \;\le\; \bar{P}_0^{\text{hi}} + \text{res}_{\text{primal,tot}}.
  $$
- **Exact Gradient Error $\varepsilon_U(t) \ge \|u(t, \cdot) - \bar{u}(t, \cdot)\|_\infty$:**
  1. *Region 3 ($s \in (0, S_0]$):* Let $e_f = \tilde{f}_0^{\text{ex}} - \bar{f}_0$ and $e_u = u_0^{\text{ex}} - \bar{u}_0$. Since $-e_f'' - [c_0(u_0^{\text{ex}} + \bar{u}_0) + z]e_f' + e_f = -R_0$, the maximum principle gives $\|e_f\|_\infty \le \max(r_0, \text{tail}_{u_0}) =: e_{f,0}$. Differentiating gives $-e_u' - a(z)e_u = q(z)$ with $a(z) = c_0(u_0^{\text{ex}} + \bar{u}_0) + z \ge z \ge 0$ (we certify $\bar{u}_0 \ge 0$ on $[0, Z]$), $|q| \le |e_f| + |R_0| \le 2 e_{f,0}$, and $e_u(0) = 0$. The integrating factor yields
     $$
     |e_u(z)| \;\le\; 2 e_{f,0} \int_0^z e^{-(z-y)^2/2}\,dy \;\le\; \sqrt{2\pi}\,e_{f,0} \;<\; 2.51\,e_{f,0} \quad \forall z \in [0, Z],
     $$
     while on $[Z, \infty)$, $0 \le 1 - u_0^{\text{ex}}(z) \le e^{-Z^2/2} / \int_0^\infty e^{-2c_0 y - y^2/2}\,dy =: \text{tail}_{u_0}$.
  2. *Region 2 ($s \in [S_0, S_1]$):* The error $e = u - \bar{u}$ satisfies $e_t + \frac{1}{2}e_{xx} + \gamma_0 \bar{u} e_x + \gamma_0 \bar{u}_x e + \gamma_0 e e_x = -R_x$. Applying the global $C^1$ self-similar barrier $\psi(t, x) = 1 + 2 s \bar{u}_x(t, x) = 1 + 2\bar{u}_z(s, z)$ (certifying $0.95 \le \psi \le 3.45$ and $\tilde{g} < 0.99$ on every panel), the linear drift-stretching term $\gamma_0 \bar{u}_x \psi$ is dominated by the self-similar damping term $-\frac{1}{s^2}\bar{u}_z$, giving a closed nonlinear bootstrap (under certified cap $E_{\text{bar}} < E_{\text{cap}} = 10^{-8}$) that propagates $E_{\text{bar}}$ from $s = S_0$ to $s = S_1$ with virtually zero growth ($\varepsilon_U \le 3.45 E_{\text{bar}} \sim 10^{-17}$!).
  3. *Region 1 ($t \in [0, T_1]$):* Standard parabolic Gronwall propagation with certified $\max |\bar{u}_x|$ and $\max \gamma_0$.
- **Exact Girsanov–Pinsker Drift-Perturbation $L^1$ Closure:** Let $\tilde{p}$ be the exact Fokker–Planck solution driven by the certified approximate drift $\gamma_0 \bar{u}$, and $p_{\text{true}}$ be the true density driven by $\gamma_0 u$. By Girsanov's theorem, the Data Processing Inequality for KL divergence, and Pinsker's inequality,
  $$
  \|p_{\text{true}}(t) - \tilde{p}(t)\|_{L^1(\mathbb{R})} \;\le\; \sqrt{2\,D_{\mathrm{KL}}\!\left(\mathbb{P}_{\text{true}}^{[0,t]} \,\|\, \mathbb{P}_{\bar{u}}^{[0,t]}\right)} \;=\; \sqrt{\int_0^t \gamma_0(r)^2\,\mathbb{E}\!\left[(u(r, X_r) - \bar{u}(r, X_r))^2\right]dr} \;\le\; \sqrt{\int_0^t \gamma_0(r)^2\,\varepsilon_U(r)^2\,dr}.
  $$
  This closes the exact primal-to-FP coupling rigorously with zero derivative-of-$\tilde{p}$ blowup!

### Step 3: Fokker–Planck $L^1$ Contraction Certification

Because the linear Fokker–Planck operator $\mathcal{L}_{\bar{u}} = \partial_t - \frac{1}{2}\partial_{xx} + \partial_x(\gamma_0 \bar{u}\,\cdot)$ generates an $L^1$-contractive Markov semigroup on $\mathbb{R}$, any $C^1$-in-$x$, piecewise-$C^1$-in-$t$ approximate density $\bar{p}$ (with exact $C^1$ flux continuity across domain interfaces $x = sZ$, $x = X_{\text{mid}}$, and zero Dirichlet/Neumann conditions at $x = X_{\max}$) satisfies
$$
\|\tilde{p}(t) - \bar{p}(t)\|_{L^1(\mathbb{R})} \;\le\; \sum_{\text{splices } t_k \le t} \|\bar{p}(t_k^+) - \bar{p}(t_k^-)\|_{L^1} \;+\; \int_0^t \|\mathcal{L}_{\bar{u}}[\bar{p}](r, \cdot)\|_{L^1(\mathbb{R})}\,dr.
$$
- **Region 1** ($6$ panels in $\tau \in [0, 0.6]$): $\bar{\phi}$ approximates $\phi(\xi)$ on $[0, \Xi]$ with certified Dawson error $\delta_\phi, \delta_{\phi'}$; $u(\tau^2, \tau\xi)$ is composed exactly in 2D Chebyshev DD Ball Arithmetic (`ball_cheb_compose_r1`) with certified truncation tail; exact $L^1$ residual includes the tail $\xi > \Xi$.
- **Exact Splices:** The transition from Region 1 to Region 2 at $t = T_1 = 0.36$ and from 1-panel outer to 2-panel outer at $s = 0.08$ are enclosed rigorously in $L^1$ DD Ball Arithmetic (splice jumps $\sim 10^{-23}$ and $\sim 10^{-20}$).
- **Overlap Quadrature:** On every panel, $\bar{h}(t)$ is computed **algebraically exactly** via the cached DD ball Chebyshev Gram matrix `ball_cheb_inner_axis1`, and $|h(t) - \bar{h}(t)| \le \varepsilon_h$ combines $\varepsilon_{L^1}^{\text{tot}} = \varepsilon_{L^1}^{\text{res}} + \varepsilon_{L^1}^{\text{drift}}$ with the certified $|u^2 - \bar{u}^2|$ error.

### Step 4: Region 3 Singular Barrier Closure ($s \in (0, S_0]$)

In Region 3, for any profile $g(z)$ and exponent $\lambda$, $\mathcal{L}_{\text{FP}}[s^\lambda g(x/s)] = \frac{1}{2} s^{\lambda - 2}(L_0^{\text{ex}} - \lambda)[g](z)$, where
$$
L_0^{\text{ex}}[g] \;=\; -g'' + (2c_0 u_0^{\text{ex}}(z) + z)g' + 2c_0 (u_0^{\text{ex}})'(z) g.
$$
We construct and rigorously certify three $C^1$-matched global barriers (Chebyshev polynomial on $[0, Z]$, exact asymptotic expansion in $w = z + 2c_0$ on $[Z, \infty)$):
1. **Supersolution** $W_{\text{hi}}(s, x) = A_{\text{hi}} s^{\lambda_0^{\text{lo}}} g_0^{\text{sup}}(x/s)$ ($\lambda_0^{\text{lo}} > 1$): we certify $g_0^{\text{sup}} > 0$, $(L_0^{\text{ex}} - \lambda_0^{\text{lo}}) g_0^{\text{sup}} > 0$ on $[0, Z]$ (including exact $L_0^{\text{ex}} - L_0^{\text{approx}}$ perturbation) and on $[Z, \infty)$ (exact asymptotic tail sign proof), and $W_{\text{hi}}(S_0, x) \ge \bar{p}(t_0, x)$ for all $x \ge 0$ (DD ball minimization on $[0, S_0 Z]$; adaptive 2nd-order Taylor with exact triangle-inequality $M_2$ bounds on $[S_0 Z, X_{\text{mid}}]$ and $[X_{\text{mid}}, X_{\max}]$; trivially $W_{\text{hi}} > 0 = \bar{p}$ on $[X_{\max}, \infty)$).
2. **Subsolution** $W_{\text{lo}}(s, x) = A_{\text{lo}} s^{\lambda_0^{\text{hi}}} g_0^{\text{sub}}(x/s) - B s^{\lambda_1} g_1(x/s)$ ($\lambda_0^{\text{hi}} < 2$, $3 < \lambda_1 < 4$): we certify $\mathcal{L}_{\text{FP}}[W_{\text{lo}}] \le 0$ everywhere on $(0, S_0] \times [0, \infty)$ and $W_{\text{lo}}(S_0, x) \le \bar{p}(t_0, x)$ for all $x \ge 0$ (including $W_{\text{lo}}(S_0, x) \le 0$ on $[X_{\max}, \infty)$).
3. **Adjoint Supersolution for $L^1$ Initial Error:** Using the exact integrating factor $\mu(z) = \exp\!\big(-\int_0^z (2c_0 u_0^{\text{ex}}(y) + y)\,dy\big)$, the test function $\varphi_0(z) = \mu(z) g_0^{\text{sup}}(z)$ satisfies $\mathcal{L}_{\text{FP}}^*[s^{-(\lambda_0^{\text{lo}} + 1)} \varphi_0(x/s)] \le 0$ and $\varphi_0(z) \ge K_0^{-1} (1 - u_0^{\text{ex}}(z)^2)$, bounding the effect of the initial $L^1$ FP error $\varepsilon_{L^1}^{\text{tot}}(t_0)$ on $1 - h(t)$ by `err_adj_coeff` $\cdot s^2$.
4. **Closure:** Since $\text{reg3\_ratio} = A_{\text{hi}} S_0^{\lambda_0^{\text{lo}} - 1} J_0^{\text{sup,hi}} + \text{err\_adj\_coeff} \le 1$, we certify $1 - h(t) \le \text{reg3\_ratio} \cdot s^2 \le 1 - t$ (i.e. $h(t) \ge t$) for **all** $t \in [t_0, 1)$, giving $\Psi(t_0) \ge (1 - \text{reg3\_ratio}) S_0^4 / 2 > 0$ and a rigorous upper bound `reg3_cost_ub` on $\frac{1}{2}\int_{t_0}^1 \gamma_0(t)(h(t)-t)\,dt$.

### Step 5: Global Dual Optimality ($\Psi_{\text{lo}}(t) \ge 0$) & Outward DD Ball Arithmetic

Starting from $\Psi_{\text{lo}}(t_0) > 0$, we integrate $h_{\text{lo}}(r) - r$ backward in exact DD Ball Chebyshev arithmetic (`ball_cheb_antideriv_1d`) across all 22 panels of Region 2 and all 6 panels of Region 1, certifying $\min_{t \in [0, 1]} \Psi_{\text{lo}}(t) > 0$ via adaptive 2nd-order Taylor minimization (`ball_cheb_minmax_1d`). By Theorem 1,
$$
P_* \;\ge\; \bar{P}_0^{\text{lo}} - \text{res}_{\text{primal,tot}} - \text{dual}_{R12}^{\text{ub}} - \text{reg3\_cost}^{\text{ub}}.
$$

---

## 5. Arithmetic Rigor & Mandatory Startup Self-Tests

Every certified bound in [`run.py`](./run.py) is computed using outward-rounded IEEE-754 Double-Double Ball Arithmetic (`(hi, lo, rad)` representing $[hi + lo - rad,\, hi + lo + rad]$) and 80-digit `decimal.Decimal` with explicit `ROUND_FLOOR` / `ROUND_CEILING`:
- **Zero libm trust:** All transcendental values ($\pi$, $\cos$, $\exp$, $\ln$, powers) are computed in 80-digit `Decimal` with explicit outward enclosures (`DEC_SAFE_RAD = 2^-180`, `DEC_EPS = 1e-60`).
- **Subnormal & overflow safety:** Every upward rounding step (`up_add`, `up_mul`, `ball_pow2_scale`, Chebyshev multiplication) adds `TINY_RAD = 2^-950` safely above float64 subnormals, and every scalar/norm extraction verifies `isfinite` via runtime `check()` (zero `assert` statements; fully immune to `python -O`).
- **Startup self-tests:** Before running the SK certification, `run.py` executes 3 independent self-tests:
  1. DD Ball & Chebyshev algebraic identities (`ball_mul`, `ball_add`, antiderivative/derivative/restriction) against 80-digit `Decimal`.
  2. Analytic Replica-Symmetric ($\gamma \equiv 1$) Primal PDE marching verified against the exact Cole–Hopf closed form $\ln(2 e^{1/2}\Phi_{\text{std}}(1))$.
  3. Analytic zero-drift ($\gamma \equiv 0$) Fokker–Planck PDE marching from $t = 0.36$ to $t = 0.64$ verified against the exact arcsine law $h(0.64) = \frac{2}{\pi}\arcsin(0.64)$.

---

## 6. Reproducibility

Run in isolated mode on a single thread (Python 3.12 stdlib + `numpy` only):
```bash
python3 -I run.py
```
Stdout outputs the exact outward-rounded JSON interval matching [`claim.json`](./claim.json):
```json
{"interval": ["0.763166726566547152", "0.763166726566547375"]}
```
