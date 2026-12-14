# Certified Global Stability of 2D Plane Couette Flow for All $Re \in (0, 213]$

## 1. Main Theorem & Result

Let $\Omega = \mathbb{T}_L \times (-1/2, 1/2)$ with exact streamwise period $L = 1659/1000$ ($k_0 = 2\pi / L$). Consider the 2D incompressible Navier–Stokes perturbation equations around laminar plane Couette flow $U(y) = (y, 0)$ with no-slip walls at $y = \pm 1/2$ and no imposed mean pressure gradient:
$$\partial_t u + y\,\partial_x u + (u_2, 0) + (u\cdot\nabla)u = -\nabla p + \frac{1}{Re}\Delta u, \qquad \nabla\cdot u = 0, \qquad u|_{y=\pm 1/2} = 0,$$
with $u, p$ both $L$-periodic in $x$.

**Theorem.** For **every** Reynolds number $Re \in (0, 213]$ and every initial datum $u_{\rm in} \in H$, the unique global Leray–Hopf weak solution $u(t)$ satisfies $\|u(t)\|_{L^2(\Omega)} \to 0$ exponentially as $t \to \infty$. Consequently,
$$Re_G\!\left(\frac{1659}{1000}\right) \ge 213, \qquad \kappa\!\left(\frac{1659}{1000}\right) = \frac{1}{Re_G(1659/1000)} \in \left[0,\, \frac{1}{213}\right].$$

This strictly beats the prior best rigorous computer-assisted bound $R_* = 988195325247479364697/(5\times 10^{18}) \approx 197.6390650$ (Zhang, Nov 2026) by **more than $+15.36$ Reynolds numbers** and surpasses Zhang's estimated $\sim 208$ barrier for purely energy-weighted quartic functionals by introducing a smooth rank-1 Stokes-mode quadratic modification $c_0 |a_0|^2$.

---

## 2. Reduction to Two Endpoints via Exact Rescaling

### 2.1 Parabolic Regularization of Leray–Hopf Solutions
By classical 2D Navier–Stokes global well-posedness (Ladyzhenskaya 1969; Temam 1977; Constantin–Foias 1988), for every $u_{\rm in} \in H$ the unique Leray–Hopf weak solution satisfies $u \in C^\infty(\Omega \times (0, \infty))$ for all $t > 0$. Fixing any $t_0 > 0$, $u(t)$ is smooth for $t \ge t_0$, satisfies all spatial integrations by parts classically, and obeys the differential Lyapunov identity $\frac{d}{dt} V(u(t)) = \dot{V}(u(t))$.

### 2.2 Fourier–Streamfunction Representation
Averaging $\nabla\cdot u = \partial_x u_1 + \partial_y u_2 = 0$ over $x \in \mathbb{T}_L$ gives $\partial_y \bar{u}_2 = 0$, and $u_2|_{y=\pm 1/2} = 0$ forces $\bar{u}_2 \equiv 0$. Thus every $u \in H \cap H^2(\Omega)$ has the unique orthogonal decomposition
$$u(x, y) = (\bar{u}(y), 0) + \sum_{k=1}^\infty u_k(x, y), \qquad u_k(x, y) = 2\operatorname{Re}\!\left[e^{i k k_0 x}\bigl(\hat{\psi}_k'(y),\, -i k k_0 \hat{\psi}_k(y)\bigr)\right],$$
where $\bar{u} \in H_0^1(-1/2, 1/2)$ and $\hat{\psi}_k \in H_0^2(-1/2, 1/2)$ ($\hat{\psi}_k(\pm 1/2) = \hat{\psi}_k'(\pm 1/2) = 0$) for every $k \ge 1$. Define the normalized kinetic energy and enstrophy/dissipation:
$$E(u) := \frac{1}{2L}\int_\Omega |u|^2\,dx\,dy = E_0 + \sum_{k=1}^\infty E_k, \qquad D(u) := \frac{1}{L}\int_\Omega |\nabla u|^2\,dx\,dy = D_0 + \sum_{k=1}^\infty D_k,$$
where
$$E_0 = \frac{1}{2}\|\bar{u}\|_2^2, \quad D_0 = \|\bar{u}'\|_2^2, \quad E_k = \|\hat{\psi}_k'\|_2^2 + \kappa_k^2 \|\hat{\psi}_k\|_2^2, \quad D_k = 2\|\Delta_k \hat{\psi}_k\|_2^2,$$
with $\kappa_k := k k_0$ and $\Delta_k := \partial_{yy} - \kappa_k^2$. (Here $\|\cdot\|_2$ and $\langle\cdot,\cdot\rangle$ denote the standard $L^2(-1/2, 1/2)$ norm and inner product, linear in the second argument.)

### 2.3 Two-Regime Decomposition for All $Re \in (0, R]$ ($R = 213$)
1. **Regime I ($Re \in (0, R_0]$, $R_0 = 177$):** Classical Orr energy stability. For $V_E(u) = E(u)$,
   $$\dot{E}(u) = -\frac{1}{Re} D(u) - \frac{1}{L}\int_\Omega u_1 u_2\,dx\,dy \le -\left(\frac{1}{Re} - \frac{1}{R_0}\right) D(u) - \left[\frac{1}{R_0} D(u) + \frac{1}{L}\int_\Omega u_1 u_2\,dx\,dy\right].$$
   **Lemma 1** certifies $\frac{1}{R_0} D_k + \int_{-1/2}^{1/2} \overline{u_{k,1} u_{k,2}}\,dy \ge 10^{-4}\frac{1}{R_0} D_k$ for all $k \ge 1$ (exact banded Legendre + $y$-tail for $k=1,2,3$; analytic bound for $k \ge 4$). Hence $\dot{E} \le -10^{-4} R_0^{-1} D(u) \le -2\pi^2 10^{-4} R_0^{-1} E(u)$ for every $Re \in (0, 177]$.

2. **Regime II ($Re \in [R_0, R] = [177, 213]$):** Exact affine rescaling. Given any $Re \in [R_0, R]$, set $\lambda := Re/R \in [R_0/R, 1]$, $\nu := 1/R = 1/213$, and rescale
   $$\tilde{u}(x, y, \tilde{t}) := \lambda\, u(x, y, \lambda\tilde{t}), \qquad \tilde{p}(x, y, \tilde{t}) := \lambda^2\, p(x, y, \lambda\tilde{t}).$$
   Then $\tilde{u}$ obeys the rescaled Navier–Stokes equation with fixed viscosity $\nu = 1/R$ and shear factor $\lambda$:
   $$\partial_{\tilde{t}} \tilde{u} + \lambda\bigl(y\,\partial_x \tilde{u} + (\tilde{u}_2, 0)\bigr) + (\tilde{u}\cdot\nabla)\tilde{u} = -\nabla\tilde{p} + \nu\Delta\tilde{u}.$$
   Since any polynomial functional $V(\tilde{u})$ has time derivative $\dot{V}(\tilde{u}; \lambda)$ **affine in $\lambda$**, proving
   $$\dot{V}(\tilde{u}; \lambda) \le -\varepsilon\,\nu\,D(\tilde{u}) \qquad \forall \tilde{u} \in H\cap H^2(\Omega)$$
   at just the two endpoints $\lambda = 1$ and $\lambda = R_0/R = 177/213$ implies the identical bound for **every** $\lambda \in [R_0/R, 1]$ by convexity.

---

## 3. The Rank-1 Quartic Lyapunov Functional

We define the 3-parameter functional
$$V(u) := E(u) + c_0 |a_0|^2 + d_2\,\langle\phi_m, \bar{u}\rangle\,E(u) + c_4\,E(u)^2$$
with exact rational parameters
$$c_0 = -\frac{1}{2}, \qquad d_2 = \frac{544}{100}, \qquad c_4 = 62, \qquad \text{(auxiliary split } \beta_1 = \frac{46}{100}\text{)},$$
where:
- **Mean-flow profile:** $\phi_m(y) = \sqrt{105/2}\,y(1 - 4y^2) \in H_0^1(-1/2, 1/2)$ is an exact odd cubic polynomial satisfying $\|\phi_m\|_2 = 1$, $\phi_m'(y) = \sqrt{105/2}(1 - 12y^2)$ (even), $\|\phi_m'\|_2^2 = 42$, and $\|\phi_m'\|_\infty = 2\sqrt{105/2}$.
- **Explicit degree-8 Stokes-like mode $\phi_0$:** In the orthonormal Legendre antiderivative basis $\{\psi_n\}_{n\ge 2}$ of $H_0^2(-1/2, 1/2)$ (defined by $\psi_n''(y) = e_n(y) := \sqrt{2n+1}\,P_n(2y)$ and $\psi_n(\pm 1/2) = \psi_n'(\pm 1/2) = 0$), let
  $$\tilde{\phi}_0(y) = \frac{42874}{10000}\psi_2(y) - \frac{5599}{10000}\psi_4(y) + \frac{359}{10000}\psi_6(y), \qquad \phi_0(y) := \frac{\tilde{\phi}_0(y)}{\|\tilde{\phi}_0\|_{E_1}},$$
  normalized to $\|\phi_0\|_{E_1}^2 = \|\phi_0'\|_2^2 + k_0^2\|\phi_0\|_2^2 = 1$. Since $\psi_2, \psi_4, \psi_6$ are even polynomials of degree $\le 8$, $\phi_0$ is a real even degree-8 polynomial in $H_0^2(-1/2, 1/2)$.
- **Mode-1 projection:** $a_0 := \langle \phi_0, -\Delta_1 \hat{\psi}_1\rangle = \int_{-1/2}^{1/2} (\phi_0' \hat{\psi}_1' + k_0^2 \phi_0 \hat{\psi}_1)\,dy \in \mathbb{C}$. By Cauchy–Schwarz, $|a_0| \le \|\phi_0\|_{E_1}\|\hat{\psi}_1\|_{E_1} = \sqrt{E_1}$.

### 3.1 Coercivity and Global Exponential Decay
Let $s := \langle \phi_m, \bar{u}\rangle$. Since $\|\phi_m\|_2 = 1$, $|s| \le \|\bar{u}\|_2 = \sqrt{2 E_0}$. Because $d_2^2 = 29.5936 < 124 = 2 c_4$, letting $\theta_V := d_2^2/(2 c_4) < 1$ gives
$$\theta_V E_0 + d_2 s E + c_4 E^2 \ge \theta_V E_0 - d_2\sqrt{2 E_0}\,E + c_4 E^2 = \left(\sqrt{\theta_V E_0} - \sqrt{c_4}\,E\right)^2 \ge 0.$$
Since $1 + c_0 = 1/2 < 1 - \theta_V$ and $|a_0|^2 \le E_1$, we have exact global coercivity and upper polynomial growth:
$$\frac{1}{2} E(u) \le V(u) \le 2 E(u) + 2 c_4 E(u)^2.$$
If $\dot{V}(\tilde{u}; \lambda) \le -\varepsilon\,\nu\,D(\tilde{u})$ with $\varepsilon = 2^{-8}$, then $V(\tilde{u}(\tilde{t})) \le V(\tilde{u}(\tilde{t}_0))$ gives $E(\tilde{u}(\tilde{t})) \le 2 V(\tilde{u}(\tilde{t}_0)) =: M_0$ for all $\tilde{t} \ge \tilde{t}_0$. Combined with Dirichlet Poincaré $D(\tilde{u}) \ge 2\pi^2 E(\tilde{u})$ on $\Omega$,
$$\frac{d}{d\tilde{t}} V(\tilde{u}) \le -\frac{2\pi^2 \varepsilon\,\nu}{2 + 2 c_4 M_0}\,V(\tilde{u}) \qquad \forall \tilde{t} \ge \tilde{t}_0,$$
so Grönwall's inequality gives exponential decay $V(\tilde{u}(\tilde{t})) \to 0$, hence $\|u(t)\|_{L^2(\Omega)} \to 0$ exponentially as $t \to \infty$.

---

## 4. Exact Decomposition of $\dot{V}(u; \lambda)$ (Non-Overlapping Ledger)

Using $\dot{E} = -\nu D_0 + \sum_{k\ge 1} \dot{E}_k^{\rm lin}$ (where $\dot{E}_k^{\rm lin} := -\nu D_k - \lambda \int_{-1/2}^{1/2} \overline{u_{k,1} u_{k,2}}\,dy$) and the $x$-averaged streamwise equation $\partial_t \bar{u} = \nu \bar{u}'' - \partial_y\sum_{k\ge 1} \overline{u_{k,1} u_{k,2}}$, integrating by parts against $\phi_m \in H_0^1$ gives
$$\langle \phi_m, \partial_t \bar{u}\rangle = -\nu\langle \phi_m', \bar{u}'\rangle + \sum_{k=1}^\infty \langle \phi_m', \overline{u_{k,1} u_{k,2}}\rangle.$$
Define for each $k \ge 1$ the quadratic form $H_{2,k}(u_k) := 2 c_4 \dot{E}_k^{\rm lin} + d_2 \langle \phi_m', \overline{u_{k,1} u_{k,2}}\rangle$. Then $\dot{V}(u; \lambda)$ decomposes **identically** into disjoint pieces:
$$\dot{V} = \mathcal{T}_{0a} + \mathcal{T}_{0b} + \mathcal{T}_C + \mathcal{T}_1 + \sum_{k\ge 2} \mathcal{T}_k + E_1 \sum_{k\ge 1} H_{2,k} + E_{\ge 2}\sum_{k\ge 1} H_{2,k} + \mathcal{N}_{01} + \sum_{k\ge 1} \mathcal{N}_{k,k+1},$$
where:
1. **Pure $k=0$ ($\mathcal{T}_{0a}$):**
   $$\mathcal{T}_{0a} = -\nu D_0 - \nu d_2 s D_0 - 2 c_4 \nu E_0 D_0 - \nu d_2 E_0 \langle \phi_m', \bar{u}'\rangle.$$
   Split $\bar{u} = \bar{u}_{\rm even} + \bar{u}_{\rm odd}$ (orthogonal in $L^2$ and $H_0^1$), with $a := \|\bar{u}_{\rm even}'\|_2$, $b := \|\bar{u}_{\rm odd}'\|_2$, $D_0 = a^2 + b^2$. By Dirichlet Poincaré on $(-1/2, 1/2)$ (noting $\bar{u}_{\rm odd}(0) = 0$), $\|\bar{u}_{\rm even}\|_2 \le a/\pi$ and $\|\bar{u}_{\rm odd}\|_2 \le b/(2\pi)$, so $\|\bar{u}\|_2 \le \pi^{-1}\sqrt{a^2 + b^2/4}$. Since $\phi_m'$ is even with $\|\phi_m'\|_2 = \sqrt{42}$, $|\langle \phi_m', \bar{u}'\rangle| = |\langle \phi_m', \bar{u}_{\rm odd}'\rangle| \le \sqrt{42}\,b$. By the exact sum-of-squares identity
   $$(a^2 + b^2)^2 - 3 b^2\left(a^2 + \frac{b^2}{4}\right) = \left(a^2 - \frac{b^2}{2}\right)^2 \ge 0 \implies \frac{b\sqrt{a^2 + b^2/4}}{a^2 + b^2} \le \frac{1}{\sqrt{3}},$$
   we obtain
   $$|s D_0 + E_0\langle \phi_m', \bar{u}'\rangle| \le \left(1 + \frac{\sqrt{42}}{2\pi\sqrt{3}}\right)\|\bar{u}\|_2 D_0 = \sqrt{2}\left(1 + \frac{\sqrt{14}}{2\pi}\right)\sqrt{E_0}\,D_0.$$
   Completing the square in $\sqrt{E_0}$ against $2 c_4 E_0 D_0$ yields
   $$\mathcal{T}_{0a} \le -\eta_0 \nu D_0, \qquad \eta_0 := 1 - \frac{d_2^2\left(1 + \frac{\sqrt{14}}{2\pi}\right)^2}{4 c_4} \approx 0.6962.$$
   Reserving $\varepsilon \nu D_0$ ($\varepsilon = 2^{-8}$) for strict decay leaves $\eta_{0,\rm use} := \eta_0 - \varepsilon$ exclusively for $\mathcal{N}_{01}$.

2. **Cross $E_1 \times D_0$ ($\mathcal{T}_{0b}$):** Split $-2 c_4 \nu E_1 D_0$ into $\beta_1$ and $(1 - \beta_1)$ fractions. Completing the square on the $\beta_1$ fraction against $-\nu d_2 E_1\langle \phi_m', \bar{u}'\rangle \le \nu d_2\sqrt{42}\,E_1\sqrt{D_0}$ gives
   $$\mathcal{T}_{0b} \le \frac{42 d_2^2}{8 c_4 \beta_1}\,\nu E_1 - 2 c_4(1 - \beta_1)\,\nu E_1 D_0.$$
   The first term is absorbed into the $k=1$ block $\mathcal{T}_1$; the second term is reserved exclusively for $\mathcal{N}_{01}$.

3. **Group C ($E_{\ge 2} \times D_0$, $\mathcal{T}_C$):** Completing the square on $-2 c_4 \nu E_k D_0 - \nu d_2 E_k \langle \phi_m', \bar{u}'\rangle$ for each $k \ge 2$ gives
   $$\mathcal{T}_C \le \sum_{k=2}^\infty \frac{42 d_2^2}{8 c_4}\,\nu E_k,$$
   each term absorbed into its respective mode-$k$ block $\mathcal{T}_k$.

4. **Quartic Dissipation $H_{2,k}$:** For every $k \ge 1$, we certify $-H_{2,k}(u_k) \ge e_{2,k}\,\nu D_k > 0$ (exact infinite-dimensional Legendre Cholesky for $k = 1..5$; universal analytic bound $e_{2,6} > 20$ for all $k \ge 6$). Hence:
   - $E_{\ge 2}\sum_{k\ge 1} H_{2,k} \le 0$ is dropped (unused non-positive slack).
   - $E_0 H_{2,k}$ is used exclusively inside the mode-$k$ $2\times 2$ Schur complement below.
   - $E_1 H_{2,1} \le -e_{2,1}\,\nu E_1 D_1$ is used exclusively in $\mathcal{N}_{01}$.
   - $E_1 H_{2,k+1} \le -e_{2,k+1}\,\nu E_1 D_{k+1}$ ($k \ge 1$) is used exclusively in the staggered pairing $\mathcal{N}_{k,k+1}$.

5. **Mode-$k$ Quadratic + Cubic + $E_0 H_{2,k}$ Blocks ($\mathcal{T}_1$ and $\mathcal{T}_k$, $k \ge 2$):**
   Using $E_0 \ge s^2/2$ and $-H_{2,k} \succ 0$, maximizing the quadratic in $s \in \mathbb{R}$ gives
   $$d_2 s \dot{E}_k^{\rm lin} + E_0 H_{2,k} \le d_2 s \dot{E}_k^{\rm lin} + \frac{s^2}{2} H_{2,k} \le \frac{d_2^2 (\dot{E}_k^{\rm lin})^2}{2(-H_{2,k})} \le \frac{d_2^2}{2}\,\langle c_k, E_k^{\rm neg} (H_{2,k}^{\rm neg})^{-1} E_k^{\rm neg} c_k\rangle,$$
   where $-\dot{E}_k^{\rm lin} = \langle c_k, E_k^{\rm neg} c_k\rangle$ and $-H_{2,k} = \langle c_k, H_{2,k}^{\rm neg} c_k\rangle$. By the Schur complement equivalence, $-c_k^H A_k c_k + \frac{d_2^2}{2} c_k^H E_k^{\rm neg} (H_{2,k}^{\rm neg})^{-1} E_k^{\rm neg} c_k \le 0$ holds if and only if the $2\times 2$ block operator
   $$\begin{pmatrix} A_k & \frac{d_2}{2} E_k^{\rm neg} \\ \frac{d_2}{2} E_k^{\rm neg} & \frac{1}{2} H_{2,k}^{\rm neg} \end{pmatrix} \succ 0$$
   on $H_0^2(-1/2, 1/2) \times H_0^2(-1/2, 1/2)$, where:
   - For $k \ge 2$: $A_k = E_k^{\rm neg} - \frac{42 d_2^2}{8 c_4}\nu M_{E,k} - \eta_k (2\nu M_{D,k})$ (reserving $\varepsilon \nu D_k$ for decay and $\eta_k - \varepsilon$ for $\mathcal{N}_{k,k+1}$).
   - For $k = 1$: $A_1 = E_1^{\rm neg} - P_{\rm lin} - \frac{42 d_2^2}{8 c_4 \beta_1}\nu M_{E,1} - (\theta_{12} + \varepsilon)(2\nu M_{D,1}) - d_{1,\perp}(2\nu Q_\perp^T M_{D,1} Q_\perp)$, where $P_{\rm lin}$ is the exact linear contribution of $c_0 \frac{d}{dt}|a_0|^2$, $\theta_{12}$ covers $\mathcal{N}_{1,2}$, $d_{1,\perp}$ covers $\mathcal{N}_{01}$, and $Q_\perp c_1 := c_1 - (v_{\phi_0}^T M_{E,1} c_1) v_{\phi_0}$ projects onto the $E_1$-orthogonal complement $u_{1,\perp}$ of $\phi_0$.

6. **Nonlinear $(0 \times 1)$ Coupling ($\mathcal{N}_{01}$):**
   Testing the $k=1$ vorticity equation against $\phi_0(y)$ and integrating by parts gives
   $$a_{0,{\rm nl}}^{(0\times 1)} = i k_0 \int_{-1/2}^{1/2} \Bigl[\bar{u}' \phi_0' \hat{\psi}_1 - \bar{u}(\phi_0' \hat{\psi}_1' + k_0^2 \phi_0 \hat{\psi}_1)\Bigr]\,dy.$$
   Writing $\hat{\psi}_1 = a_0 \phi_0 + \hat{\psi}_{1,\perp}$, the diagonal term $a_0 \phi_0$ produces $i k_0 a_0 \times (\text{real integral})$, so
   $$\operatorname{Re}\bigl(\overline{a_0}\,a_{0,{\rm nl}}^{(0\times 1)}(a_0 \phi_0)\bigr) \equiv 0 \qquad \text{identically!}$$
   Thus $\mathcal{N}_{01}$ acts **only** on $\hat{\psi}_{1,\perp}$, satisfying $|\mathcal{N}_{01}| \le |c_0| C_{01,\perp} |a_0| \sqrt{D_0 D_{1,\perp}} \le |c_0| C_{01,\perp}\sqrt{E_1 D_0 D_{1,\perp}}$. We certify $D_{1,\perp} \le \alpha_\perp D_1$ ($\alpha_\perp = 1001/1000$) on all of $H_0^2(-1/2, 1/2)$ via interval Cholesky, so AM-GM on our two disjoint budgets yields
   $$\eta_{0,\rm use}\nu D_0 + \frac{e_{2,1}}{\alpha_\perp}\nu E_1 D_{1,\perp} + 2 c_4(1-\beta_1)\nu E_1 D_0 + d_{1,\perp}\nu D_{1,\perp} \ge 2\nu\left(\sqrt{\frac{\eta_{0,\rm use} e_{2,1}}{\alpha_\perp}} + \sqrt{2 c_4(1-\beta_1) d_{1,\perp}}\right)\sqrt{E_1 D_0 D_{1,\perp}},$$
   certified strictly $> |c_0| C_{01,\perp}\sqrt{E_1 D_0 D_{1,\perp}}$.

7. **Staggered Nonlinear $(k \times (k+1))$ Couplings ($\mathcal{N}_{k,k+1}$, $k \ge 1$):**
   For $a_0 = |a_0| e^{i\theta}$, setting $U_{0,\theta}(x,y) = 2\operatorname{Re}[e^{i(k_0 x + \theta)}(\phi_0', -i k_0 \phi_0)]$ yields the exact strain-tensor identity
   $$\mathcal{N}_{k,k+1} = 2 c_0 |a_0| \cdot \frac{1}{L}\int_\Omega u_k^T S(U_{0,\theta}) u_{k+1}\,dx\,dy, \qquad \|S(U_{0,\theta})\|_{\rm op} \le \sigma_\infty := \sup_{|y|\le 1/2}\max\bigl(2 k_0|\phi_0'(y)|,\, |\phi_0''(y) + k_0^2 \phi_0(y)|\bigr).$$
   Certifying $|\mathcal{N}_{k,k+1}| \le |c_0| b_{k,k+1}\sqrt{E_1 D_k D_{k+1}}$ (exact banded Legendre + $y$-tail for $k = 1..5$; universal strain bound $b_{k,k+1} \le 2\sigma_\infty/\sqrt{(\pi^2 + \kappa_k^2)(\pi^2 + \kappa_{k+1}^2)}$ for $k \ge 6$), each pair $(k, k+1)$ is absorbed disjointly by $\eta_{k,\rm use}\nu D_k + e_{2,k+1}\nu E_1 D_{k+1} \ge 2\nu\sqrt{\eta_{k,\rm use} e_{2,k+1}}\sqrt{E_1 D_k D_{k+1}}$ (with $\theta_{12}$ in place of $\eta_{1,\rm use}$ for $k=1$).

---

## 5. Exact Banded Legendre Basis & Infinite-Dimensional Tail Proofs

Expand $\hat{\psi}''(y) = \sum_{n=2}^\infty c_n e_n(y)$ where $e_n(y) = \sqrt{2n+1}\,P_n(2y)$ is orthonormal on $L^2(-1/2, 1/2)$. Exact Legendre identities give the tridiagonal antiderivative operators $B_1$ ($\hat{\psi}'$) and pentadiagonal $B_0$ ($\hat{\psi}$), with $c_0 = c_1 = 0$ enforcing $\hat{\psi}(\pm 1/2) = \hat{\psi}'(\pm 1/2) = 0$ identically (zero quadrature!).

### 5.1 Real-Symmetry Unitary Transform
Under the unitary diagonal scaling $U = \operatorname{diag}(1, i, 1, i, \dots)$ (multiplying odd-index modes $n = 3, 5, \dots$ by $i$), every Hermitian Gram matrix ($M_{00}, M_{11}, M_{22}, i S_{10}, i W_{10,\rm skew}$) becomes **100% real symmetric**, and every skew-Hermitian advection term ($-i Y_{11}, -i Y_{00}$) becomes **real skew-symmetric**. Every operator has exact half-bandwidth $\le 5$ (and $\phi_0$ only involves $n \in \{2,4,6\}$, so $P_{\rm lin}$ and $I - Q_\perp^T M_{D,1} Q_\perp$ vanish identically for $n \ge 12$).

### 5.2 Exact Infinite $y$-Tail Bounds ($n \ge M$)
For any tail function $\hat{\psi}_R'' = \sum_{n=M}^\infty c_n e_n$, Cauchy–Schwarz on the 2-term Legendre antiderivative formula yields
$$\|\hat{\psi}_R'\|_2^2 \le \sum_{n=M}^\infty \frac{|c_n|^2}{(2n-1)(2n+3)} \le \frac{\|\hat{\psi}_R''\|_2^2}{(2M-1)^2}, \qquad \|\hat{\psi}_R\|_2^2 \le \frac{\|\hat{\psi}_R''\|_2^2}{(2M-1)^2(2M-3)^2}.$$
1. **Single-block operators ($M_{\rm tail} = 30$, $N_{\rm fin} = 28$):** Since the cross-block $B_{SR}$ has bandwidth $\le 5$ (only touching tail modes $n = 30..34$) and $Q_{RR}(c_R) \ge \mu_{\rm tail}\|c_R\|_2^2$ ($\mu_{\rm tail} > 0$), certifying the $(N_{\rm fin}+5)\times(N_{\rm fin}+5)$ block matrix $\begin{pmatrix} M_{SS} & B_{SR} \\ B_{SR}^T & \mu_{\rm tail} I_5 \end{pmatrix} \succ 0$ via interval Cholesky certifies $Q > 0$ on all of $H_0^2(-1/2, 1/2)$.
2. **$2\times 2$ Schur blocks:** On the tail $(c_R, d_R)$, letting $X = \|\Delta_k u_R\|_2 \ge \|c_R\|_2 = x$ and $Y = \|\Delta_k v_R\|_2 \ge \|d_R\|_2 = y$, the decoupled completion of squares (for $\theta = 0.8$, $\alpha = 10$)
   $$a_{\rm diag} X^2 - 2 b_{\rm diag} X Y + c_{\rm diag} Y^2 \ge \left(a_{\rm diag} - \frac{b_{\rm diag}^2}{\theta c_{\rm diag}}\right) x^2 + (1-\theta) c_{\rm diag} y^2$$
   followed by subtracting $\text{pert}_a x^2 + 2\,\text{pert}_b x y + \text{pert}_c y^2$ gives $Q_{RR}(c_R, d_R) \ge \mu_a \|c_R\|_2^2 + \mu_c \|d_R\|_2^2$ ($\mu_a, \mu_c > 0$). Certifying the $(2 N_{\rm fin} + 10)\times(2 N_{\rm fin} + 10)$ block matrix with bottom-right block $\operatorname{diag}(\mu_a I_5, \mu_c I_5)$ proves $Q > 0$ on all of $H_0^2 \times H_0^2$.
3. **Nonlinear $y$-tails:** For $C_{01,\perp}$ ($N_{\rm nl} = 38$, $M_{0,\rm nl} = 52$), the mean-flow tail $m \ge 53$ is **identically orthogonal** to $\hat{\psi}_{1,S}$ (max degree $49 < 52$), and the $\hat{\psi}_{1,R}$ ($n \ge 40$) tail is bounded by exact IBP + $\rho_0(40) = 1/6083$. For $b_{k,k+1}$ ($k=1..5$), splitting $u_k = u_k^{(1)} (n \le 29) + u_k^{(2)} (30 \le n \le 43) + u_k^{(3)} (n \ge 44)$ makes $\langle u_k^{(1)}, S(U_{0,\theta}) u_{k+1}^{(3)}\rangle \equiv 0$ identically (max degree $39 < 42$), leaving exact $84\times 84$ Cholesky on $n \le 43$ plus tiny Frobenius strain tail on $(2,3),(3,2),(3,3)$.
4. **Universal $k \ge 4$ / $k \ge 6$ analytic bound:** For any $\hat{\psi} \in H_0^2(-1/2, 1/2)$ and $\kappa > \pi$, Dirichlet Poincaré gives $\|\hat{\psi}'\|_2 \le (\pi^2 + 2\kappa^2)^{-1/2}\|\Delta_\kappa\hat{\psi}\|_2$ and $\|\hat{\psi}\|_2 \le (\pi^2 + \kappa^2)^{-1}\|\Delta_\kappa\hat{\psi}\|_2$, yielding
   $$\kappa|\langle W\hat{\psi}', \hat{\psi}\rangle| \le \|W\|_\infty\,\frac{\kappa}{(\pi^2 + \kappa^2)\sqrt{\pi^2 + 2\kappa^2}}\,\|\Delta_\kappa\hat{\psi}\|_2^2,$$
   strictly decreasing for all $\kappa > \pi$.

---

## 6. Numerical Rigor & Reproduction

`run.py` uses **only** Python 3.12 standard library (`decimal`, `fractions`, `math`, `json`) and core `numpy`:
- $\pi$ is certified via Machin's formula in 65-digit directed-rounding `Decimal`; all algebraic square roots use `math.isqrt` at $10^{40}$ precision; scalar square roots `iv_sqrt_scalar` are verified purely by IEEE-754 multiplication (`lo^2 <= a_lo <= a_hi <= hi^2`). Zero uncertified `libm` calls.
- Matrix products use outward-rounded Rump/Higham midpoint-radius bounds with $\gamma_{K+1} = (K+1)u / (1 - (K+1)u)$ ($u = 2^{-53}$) and subnormal safety pad $K\cdot 2^{-1020}$.
- All 31 positive-definiteness conditions are certified via direct outward-rounded interval Cholesky (`min_piv >= 4.787e-4` across all 31 matrices).

Run:
```bash
python3 -I run.py
```
Runtime is **~1.3 seconds** on 1 CPU (< 60 MB RAM), printing `{"interval": ["0", "1/213"]}` as its final line.
