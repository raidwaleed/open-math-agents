# Rigorous Computer-Assisted Upper Bound on the Hausdorff Dimension of the Classical Lorenz Attractor

## 1. Certified Result

For the classical Lorenz system
$$\dot{x} = \sigma(y - x), \qquad \dot{y} = x(\rho - z) - y, \qquad \dot{z} = xy - \beta z$$
at $\sigma = 10$, $\rho = 28$, $\beta = 8/3$, let $\Lambda = \overline{W^u(0)}$ be the classical Lorenz attractor (Tucker 2002). This submission certifies the rigorous enclosure
$$\dim_H(\Lambda) \in [2,\; 2.087910],$$
where the exact rational upper bound $2.087910 = 208791/100000$ is certified by `run.py` (raw bound $2.08790953 \le 2.087910$, printed as `{"interval": ["2", "2.087910"]}`), improving upon Leonov's exact global Lyapunov-dimension bound $d_L = 3 - \frac{2(\sigma + 1 + \beta)}{\sigma + 1 + \sqrt{(\sigma - 1)^2 + 4\sigma\rho}} \approx 2.401315$ by more than $0.3134$ (within $0.0252$ of Viswanath's numerical value $2.0627160$).

- **Lower bound $2$**: By Tucker (2002) the classical Lorenz attractor is a geometric Lorenz attractor, and by Moreira–Pacifico–Romaña (*Bull. AMS* 57, 2020) every geometric Lorenz attractor satisfies $\dim_H(\Lambda) > 2$ (as stated in the problem specification).
- **Upper bound $U_{\text{cert}}$**: Proved from first principles by `run.py` together with the analytical reduction below, using only Python 3.12 stdlib and core `numpy`, with outward-rounded IEEE-754 binary64 interval arithmetic and zero `libm` calls for transcendental functions.

---

## 2. Poincaré Section, Coordinates, and Trapping Strip $N$

We use Tucker's Poincaré section $\Sigma = \{z = 27\}$ with exact dyadic rotated coordinates
$$u = \frac{x + y}{2}, \qquad s = \frac{x - y}{2}, \qquad x = u + s, \qquad y = u - s.$$
Because $(u, s) \mapsto (x, y)$ is an orthogonal transformation scaled by $\sqrt{2}$, the Jacobian determinant of the first-return map $R : N \setminus \Gamma \to \Sigma$ is identical in $(u, s)$ and $(x, y)$ coordinates: $\det DR_{(u,s)} = \det DR_{(x,y)}$.

The Lorenz ODE is equivariant under the exact symmetry $S(x, y, z) = (-x, -y, z)$, which acts on $\Sigma$ as $(u, s) \mapsto (-u, -s)$. We define a symmetric two-sheet trapping region $N = N_R \cup N_L \subset \Sigma$ with $N_L = -N_R$, where
$$N_R = \bigl\{(u, s) \in \Sigma : u \in [u_{\min}, u_{\max}],\; |s - c_R(u)| \le w_0\bigr\},$$
with $u_{\min} = -6.87$, $u_{\max} = 7.51$, $w_0 = 0.012$, and explicit degree-8 polynomial centerline $c_R(u)$ (hard-coded as exact binary64 constants in `C_POLY`).

Stage `[0]` of `run.py` evaluates $c_R$ and $c_R'$ on $2000$ subintervals covering $[u_{\min}, u_{\max}]$ using the Mean Value Theorem centered form and certifies:
1. **Strict disjointness of $N_R$ and $N_L$**: $c_R(u) \ge 0.3028 > w_0 + 0.25$ for all $u \in [u_{\min}, u_{\max}]$, so $N_R \subset \{s > 0.29\}$ and $N_L \subset \{s < -0.29\}$ are strictly disjoint.
2. **Centerline slope bound**: $|c_R'(u)| \le 0.5505 < \alpha_u := 0.75$ everywhere on $[u_{\min}, u_{\max}]$.
3. **Cone parameters**: We define the unstable cone $\mathcal{C}^u$ and stable cone $\mathcal{C}^s$ in $(u, s)$ coordinates by
   $$\mathcal{C}^u = \{(\delta u, \delta s) : |\delta s| \le \alpha_u |\delta u|\}, \qquad \mathcal{C}^s = \{(\delta u, \delta s) : |\delta u| \le \beta_s |\delta s|\},$$
   with $\alpha_u = 0.75$, $\beta_s = 0.72$, so $\alpha_u \beta_s = 0.54 < 1$. Any $\mathcal{C}^s$-curve inside $N_R$ (or $N_L$) has vertical $s$-span at most $\frac{2 w_0}{1 - \alpha_u \beta_s}$ and horizontal $u$-excursion at most
   $$\delta_u = \frac{2 w_0 \beta_s}{1 - \alpha_u \beta_s} \le 0.03757.$$

We also use the slanted coordinate $\tilde{u} = u - k_\Gamma s$ with $k_\Gamma = 0.468333$ and $\tilde{u}_\Gamma = 0.0149292$, which aligns closely with the stable manifold intersection $\Gamma = W^s_{\text{loc}}(0) \cap N$.

---

## 3. Interval Arithmetic and 2-Form QR-Lohner Integrator

### 3.1 Rigorous Arithmetic
Every floating-point operation in `run.py` is enclosed outward using IEEE-754 `np.nextafter` (`rd_dn`, `rd_up`). Transcendental functions are never delegated to uncertified `libm` routines:
- `iv_sqrt` uses `np.sqrt` followed by explicit outward-rounded square verification `lo^2 <= a_lo` and `hi^2 >= a_hi`.
- `iv_exp_scalar` and `iv_exp_vec` use exact power-of-two argument halving to $|y| \le 1/4$, degree-16 Taylor series with certified Lagrange remainder $1.3 |y|^{17}/17!$, and repeated interval squaring.
- `iv_log_scalar` uses exact IEEE bit decomposition `math.frexp` (checked via `math.ldexp(m, e) == x`), scaling $m \in [3/4, 3/2]$, and the degree-39 $\operatorname{artanh}$ series $\log m = 2 \sum_{k=0}^{19} \frac{t^{2k+1}}{2k+1}$ ($t = \frac{m-1}{m+1}$) with certified geometric tail bound $\frac{2 |t|^{41}}{41(1 - t^2)}$.

### 3.2 Exact Exterior-Square (2-Form) Variational Propagation
For any solution $X(t)$ of $\dot{X} = F(X)$ and any tangent vector $v(t)$ solving $\dot{v} = DF(X(t))\,v$, define the 2-form (cross product)
$$w(t) = v(t) \times F(X(t)).$$
Using $\nabla \cdot F = \operatorname{tr} DF = -(\sigma + 1 + \beta) = -\frac{41}{3}$, the 2-form satisfies the exact linear ODE
$$\dot{w} = \bigl((\operatorname{tr} DF) I - DF(X)^T\bigr) w = \Bigl(-\frac{41}{3} I - DF(X)^T\Bigr) w,$$
and over any finite time step $h$ satisfies the exact algebraic identity
$$w(t + h) = \operatorname{cof}\bigl(D\Phi_h(X(t))\bigr)\, w(t),$$
where $\operatorname{cof}(A) = (\det A) A^{-T}$ is the classical cofactor matrix of $A \in \mathbb{R}^{3\times 3}$.

This formulation has two decisive advantages over propagating $D\Phi_t$ directly:
1. **Zero flow-direction cancellation at section crossings**: At any transverse section $\{z = z_*\}$ with $F_z \ne 0$, the projected Poincaré derivative $v_{\text{hit}} = D\Phi_\tau v - \frac{(D\Phi_\tau v)_z}{F_z} F$ satisfies $(v_{\text{hit}})_z = 0$ and
   $$w(\tau) = v_{\text{hit}} \times F = \bigl((v_{\text{hit}})_y F_z,\; -(v_{\text{hit}})_x F_z,\; (v_{\text{hit}})_x F_y - (v_{\text{hit}})_y F_x\bigr),$$
   so
   $$(v_{\text{hit}})_x = -\frac{w_y(\tau)}{F_z}, \qquad (v_{\text{hit}})_y = +\frac{w_x(\tau)}{F_z},$$
   and in $(u, s)$ coordinates:
   $$\delta u_{\text{hit}} = \frac{w_x(\tau) - w_y(\tau)}{2 F_z}, \qquad \delta s_{\text{hit}} = -\frac{w_x(\tau) + w_y(\tau)}{2 F_z},$$
   with **no subtraction of large flow-aligned components**.
2. **Exact Liouville determinant**: By Liouville's theorem for constant divergence $-\frac{41}{3}$,
   $$|\det DR(p)| = \frac{|F_z(p)|}{|F_z(R(p))|} e^{-\frac{41}{3}\tau(p)}.$$

`run.py` integrates ODE trajectories and 2-form frames via an Order-8/9 vectorized QR-Lohner Taylor method (`lohner_step_2form`), computing exact interval Taylor coefficients up to order $p+1$, verifying Picard–Lindelöf rough enclosures (`rough_enclosure`, `rough_enclosure_var`), and propagating both spatial parallelotopes $m + Q r$ and 2-form parallelotopes $Q_w W_c$ with interval matrix inversion (`mat3_inv_point`). Crossing windows use a 4th-order Taylor variational step (`m_cross_taylor4`).

---

## 4. Local Saddle Analysis and Global Return-Map Verification

### 4.1 Local Ważewski Isolating Block $B_0$ (`[1]`)
Near the origin, we use exact linear eigen-coordinates $X = P u$ where
$$P = \begin{pmatrix} 1 & 0 & 1 \\ a_1 & 0 & a_3 \\ 0 & 1 & 0 \end{pmatrix}, \qquad \lambda_{1,3} = \frac{-11 \pm \sqrt{1201}}{2}, \qquad \lambda_2 = -\frac{8}{3}, \qquad a_i = 1 + \frac{\lambda_i}{10}, \qquad c = \frac{10}{\sqrt{1201}},$$
giving the exact Lorenz ODE
$$\dot{u}_1 = \lambda_1 u_1 - c u_2 (u_1 + u_3), \qquad \dot{u}_2 = \lambda_2 u_2 + (u_1 + u_3)(a_1 u_1 + a_3 u_3), \qquad \dot{u}_3 = \lambda_3 u_3 + c u_2 (u_1 + u_3).$$
On the box $B_0 = [-r_1, r_1] \times [-r_{2,\text{neg}}, r_2] \times [-r_3, r_3]$ with $(r_1, r_2, r_{2,\text{neg}}, r_3) = (0.65, 2.0, 0.12, 0.08)$, Stage `[1]` certifies:
1. **Ważewski isolating block**: Strictly inward flow on $u_2 = r_2$, $u_2 = -r_{2,\text{neg}}$, and $|u_3| = r_3$; strictly outward flow on $|u_1| = r_1$.
2. **Maximal forward-invariant set $W^s_{\text{loc}}(0)$ and maximal invariant set $\{0\}$**:
   - On $\{|u_1| > \varepsilon_s |u_3|\} \cap B_0$ ($\varepsilon_s = 0.08$), $\frac{d}{dt}|u_1| > 0$ at a uniform exponential rate, so every orbit exits through $|u_1| = r_1$.
   - On $\{|u_1| \le \varepsilon_s |u_3|\} \cap B_0$, the quadratic Lyapunov function $V(u_2, u_3) = u_2^2 + u_3^2$ satisfies $\dot{V} < 0$ away from $u_2 = u_3 = 0$; hence every forward-invariant trajectory in $B_0$ converges to $0$ (and the maximal invariant set in $B_0$ is $\{0\}$).
   - Moreover, for $k_{s,ws} = 0.025$, the ratio $r = |u_1|/|u_3|$ satisfies $\dot{r} \ge c_0 > 0$ uniformly on $[k_{s,ws}, \varepsilon_s]$, so every trajectory with $|u_1| > k_{s,ws}|u_3|$ reaches $|u_1| > \varepsilon_s|u_3|$ in finite time and exits $B_0$. Hence $W^s_{\text{loc}}(0) \cap B_0 \subset \{|u_1| \le u_{1,ws,\max}\}$, $u_{1,ws,\max} = k_{s,ws} r_3 \le 0.00201$.
3. **Local unstable manifold $W^u_{\text{loc}}(0)$**: The quadratic funnel $\{0 \le u_2 \le k_2 u_1^2,\; |u_3| \le k_3 u_1^2\}$ ($k_2 = 0.095, k_3 = 0.02$) is positively invariant in $B_0$ and encloses $W^u_{\text{loc}}(0)^+$ at exit $u_1 = +r_1$.
4. **Difference cone and passage time**: By the Mean Value Theorem, the difference $\Delta u = u(t) - u^*(t)$ of any two trajectories in $B_0$ preserves the cone $\{|\Delta u_2|, |\Delta u_3| \le k_d |\Delta u_1|\}$ ($k_d = 0.25$) with $|\Delta u_1(t)| \le |\Delta u_1(0)| e^{\mu_{\max} t}$. Comparing any trajectory entering $\Sigma_{\text{in}} = \{u_2 = r_2, |u_1| \le \delta_1 = 0.16, |u_3| \le r_3\}$ against the Ważewski point $p^*(0) \in W^s_{\text{loc}}(0)$ with the same $(u_2(0), u_3(0))$ yields a rigorous minimum transit time $T_{\min} \ge 0.1100$, together with explicit Grönwall exit enclosures $u_2(T) \in [u_{2,\text{lo}}, u_{2,\text{hi}}]$, $|u_3(T)| \le u_{3,\text{hi}}$ on $\Sigma_{\text{out}}^\pm = \{u_1 = \pm r_1\}$.
5. **Exact 2-form cone contraction inside $B_0$**: In eigen-coordinates, $\tilde{w}_u = P^T w_X$ satisfies $\dot{\tilde{w}}_u = B(u)\tilde{w}_u$ with $B(u) = (\operatorname{tr} DG)I - DG(u)^T$. Its diagonal entries satisfy $B_{33} \approx +9.16 \gg B_{22} \approx -11.00 > B_{11} \approx -25.49$, giving spectral gaps `gap_u, gap_s > 12.0`! Thus the forward 2-form cone $\max(|\tilde{w}_1|, |\tilde{w}_2|) \le R |\tilde{w}_3|$ contracts from $R_{\text{init}} = 0.25$ at $\Sigma_{\text{in}}$ to $R_{\text{exit}} \le 0.0611$ at $\Sigma_{\text{out}}^\pm$, the backward cone $|\tilde{w}_3| \le S \max(|\tilde{w}_1|, |\tilde{w}_2|)$ contracts from $S_{\text{init}} = 2.0$ at $\Sigma_{\text{out}}^\pm$ to $S_{\text{entry}} \le 0.3446$ at $\Sigma_{\text{in}}$, and $|\tilde{w}_3|$ expands by at least `w3_gain_lo`. At exit, $w_X = (P^{-1})^T \tilde{w}_u$ cancels the factor $\det P$ identically.

### 4.2 Complete Coverage of $N = N_R \cup N_L$ (`[2]`–`[6]`)
By Lorenz symmetry $S$, verifying $G_R$ (both sides of $\Gamma \cap N_R$) together with $N_R^+$ and $N_L^+$ covers the entire strip $N = N_R \cup N_L$ with zero gaps:
- **Stage `[2]` (First hit of $W^u(0)^+$)**: Integrates the local unstable manifold enclosure from $u_1 = r_1$ to its first downward hit $p_0^+ \in \Sigma$, verifying $p_0^+ \in \operatorname{int}(N_R)$ with $\mathcal{C}^s$-margin $\delta_u$ and $|s - c_R(u)| \le 0.00097 < w_0$.
- **Stage `[3]` (Entry bridge $G_R \to \Sigma_{\text{in}}$)**: Covers $G_R = \{(u, s) \in N_R : |\tilde{u} - \tilde{u}_\Gamma| \le d_{\text{br}}\}$ ($d_{\text{br}} = 4 \times 10^{-5}$). Coverage of the $s$-range $[s_{gc} - s_{\text{half}}, s_{gc} + s_{\text{half}}]$ follows from strict monotonicity of $g(s) = s - c_R(\tilde{u} + k_\Gamma s)$ ($g'(s) \ge 1 - k_\Gamma \cdot 0.5505 > 0.74 > 0$) plus the verified boundary check $c_R - w_0 > s_{gc} - s_{\text{half}}$ and $c_R + w_0 < s_{gc} + s_{\text{half}}$. The left/right boundaries $\tilde{u} = \tilde{u}_\Gamma \mp d_{\text{br}}$ are proved to hit $\Sigma_{\text{in}}$ in $u_1 < -u_{1,ws,\max}$ and $u_1 > +u_{1,ws,\max}$ respectively, proving $\Gamma \cap N_R \subset \operatorname{int}(G_R)$. All of $G_R$ lands inside $\Sigma_{\text{in}}$ with $|u_1| \le 0.1276 \le \delta_1$, $|u_3| \le 0.0610 \le r_3$, mapping $\mathcal{C}^u$ into $R \le 0.0888 < R_{\text{init}}$ and mapping the complement of $\mathcal{C}^s$ outside the backward cone $S_{\text{entry}}$.
- **Stage `[4]` (Exit bridge $\Sigma_{\text{out}}^+ \to N_R$)**: Integrates the exit window from $B_0$ to $\Sigma$, certifying landing strictly inside $\operatorname{int}(N_R)$ with $\mathcal{C}^s$-margin, $\mathcal{C}^u$ invariance (`slope_Cu <= 0.6707 < 0.75`), $\mathcal{C}^s$ backward invariance, and $\kappa_{\text{local}} \le 3.806 \times 10^{-13}$. By symmetry $S$, $\Sigma_{\text{out}}^-$ lands inside $\operatorname{int}(N_L)$ with identical bounds.
- **Stage `[5A]`–`[5B]` (2-stage intermediate section $\{x = 1.0\}$)**: For $d = \tilde{u} - \tilde{u}_{\Gamma,\text{sheet}} \in [4 \times 10^{-5}, 0.14]$ on $N_R^+$ and $N_L^+$, trajectories are split at $\{x = 1.0\}$ with a kernel-aligned 2-form basis `E_mid`, certifying strict landing in $\operatorname{int}(N_R)$ (with $\mathcal{C}^s$-margin), cone invariance, and $\kappa_0 \le 4.2645 \times 10^{-7}$ across all of $G \cup \text{Stage A}$.
- **Stage `[6]` (Direct outer integration)**: For $d \ge 0.14$ up to explicitly verified upper endpoints `ut_end` covering all of $N_R^+$ (428 boxes) and $N_L^+$ (537 boxes), `run.py` certifies strict forward invariance $R(N \setminus \Gamma) \subset \operatorname{int}(N)$ with $\mathcal{C}^s$-margin $\delta_u$, forward invariance of $\mathcal{C}^u$, backward invariance of $\mathcal{C}^s$, and per-box contraction factors $\kappa(p)$.

---

## 5. Mathematical Proof of the Hausdorff Dimension Bound

### 5.1 Compact Positively-Invariant Trapping Set $K$ Containing $\Lambda$
Let $\gamma_0^\pm = \Phi_{[0, t_0^\pm]}(W^u_{\text{loc}}(0)^\pm)$ denote the compact flow arcs from $0$ along the two branches of $W^u(0)$ up to their first downward hits $p_0^\pm \in \operatorname{int}(N)$, and define
$$K := \{0\} \cup \gamma_0^+ \cup \gamma_0^- \cup \bigcup_{p \in N \setminus \Gamma} \Phi_{[0, \tau(p)]}(p) \cup \bigcup_{p \in N \cap \Gamma} \Phi_{[0, \infty)}(p).$$

- **Positive invariance ($\Phi_t(K) \subset K$ for all $t \ge 0$)**: For any $p \in N \setminus \Gamma$, $\Phi_{\tau(p)}(p) = R(p) \in \operatorname{int}(N)$, and for $p_0^\pm \in \operatorname{int}(N)$ the forward orbit continues inside $N$; orbits starting on $N \cap \Gamma$ converge to $0 \in K$. Hence $\Phi_t(K) \subset K$ for all $t \ge 0$.
- **Compactness of $K$**: Every orbit in $K$ stays inside the union of the compact entry/exit/outer tubes and the compact isolating block $B_0$, so $K$ is bounded. To show $K$ is closed, let $q_k \in K$ converge to $q \in \mathbb{R}^3$. The only non-trivial case is $q_k = \Phi_{t_k}(p_k)$ with $p_k \in N \setminus \Gamma$, $t_k \in [0, \tau(p_k)]$, and $p_k \to p \in N \cap \Gamma$ (otherwise $p \in N \setminus \Gamma$, where $\tau$ is continuous, so $q \in \Phi_{[0,\tau(p)]}(p) \subset K$).
  - If $t_k$ stays bounded, a subsequence $t_k \to t_* \ge 0$ gives $q = \Phi_{t_*}(p) \in \Phi_{[0,\infty)}(p) \subset K$.
  - If $\tau(p_k) - t_k$ stays bounded, let $s_k = \tau(p_k) - t_k \to s_* \ge 0$; since $p_k$ enters $B_0$ near $W^s_{\text{loc}}(0)$ and exits through $\Sigma_{\text{out}}^\pm$ accumulating on $W^u_{\text{loc}}(0)^\pm \cap \Sigma_{\text{out}}^\pm$, we have $R(p_k) \to p_0^\pm$ and $q = \Phi_{-s_*}(p_0^\pm) \in \gamma_0^\pm \subset K$.
  - If both $t_k \to \infty$ and $\tau(p_k) - t_k \to \infty$, then for every $T > 0$ and large $k$, $\Phi_{[-T, T]}(q_k) \subset B_0$, so $\Phi_{\mathbb{R}}(q) \subset B_0$. Because Stage `[1]` proves that the maximal invariant set in $B_0$ is $\{0\}$, we obtain $q = 0 \in K$.
  Thus $K$ is compact.
- **Containment of $\Lambda$**: Since $\gamma_0^\pm \subset K$ and $K$ is positively invariant, $W^u(0) = \bigcup_{t \ge 0} \Phi_t(\gamma_0^+ \cup \gamma_0^-) \subset K$. Since $K$ is compact, $\Lambda = \overline{W^u(0)} \subset K$. Moreover, $\Phi_t(\Lambda) = \Lambda$ for all $t \ge 0$, so
  $$\Lambda \subset K_\infty := \bigcap_{t \ge 0} \Phi_t(K).$$

### 5.2 Reduction from $\Lambda$ to the Section Attractor $\Lambda_\Sigma$
Let $N_0 = N$ and recursively $N_{n} = \{p \in N \setminus \Gamma : R(p) \in N_{n-1}\}$, and set
$$\Lambda_\Sigma := \bigcap_{n=1}^\infty R^n(N_n) \subset N.$$
For any point $q \in K_\infty$:
- If $q \in W^u(0) \cup W^s(0)$, we set it aside.
- Otherwise, since $q \in K_\infty$ has a full backward orbit in $K$ that never converges to $0$ (otherwise $q \in W^u(0)$) and a full forward orbit that never converges to $0$ (otherwise $q \in W^s(0)$), its backward orbit must cross $\Sigma$ infinitely many times inside $N \setminus \Gamma$. Taking the last crossing $p \in N \setminus \Gamma$ before $q$ gives $q = \Phi_t(p)$ with $t \in [0, \tau(p)]$ and $p \in R^n(N_n)$ for every $n \ge 1$, i.e., $p \in \Lambda_\Sigma$.

Hence
$$\Lambda \subset K_\infty \subset W^u(0) \cup W^s(0) \cup \bigcup_{k=1}^\infty \Phi\bigl([0, k] \times \Lambda_\Sigma\bigr).$$
Now:
- $W^u(0)$ is an immersed 1-manifold, so $\dim_H(W^u(0)) = 1$.
- $W^s(0)$ is a smooth immersed 2-manifold (union of backward iterates of the smooth 2D local stable manifold $W^s_{\text{loc}}(0)$), so $\dim_H(W^s(0)) = 2$.
- For each integer $k \ge 1$, the flow map $\Phi : [0, k] \times N \to \mathbb{R}^3$ is $C^1$ on the compact set $[0, k] \times N$, hence Lipschitz. By Falconer's product inequality (since $\overline{\dim}_B([0, k]) = 1$),
  $$\dim_H\bigl(\Phi([0, k] \times \Lambda_\Sigma)\bigr) \le \dim_H\bigl([0, k] \times \Lambda_\Sigma\bigr) \le \dim_H(\Lambda_\Sigma) + \overline{\dim}_B([0, k]) = 1 + \dim_H(\Lambda_\Sigma).$$
By countable stability of Hausdorff dimension,
$$\dim_H(\Lambda) \le \max\bigl(2,\; 1 + \dim_H(\Lambda_\Sigma)\bigr).$$

### 5.3 Stable-Cone Contraction Bound $\kappa(p)$
Let $DR(p) = \begin{pmatrix} a & b \\ c & d \end{pmatrix}$ in $(u, s)$ coordinates at $p \in N \setminus \Gamma$. Suppose a tangent vector $v_0 = (\delta u_0, \delta s_0)$ maps to $v_1 = (\delta u_1, \delta s_1) = DR(p) v_0 \in \mathcal{C}^s$, i.e., $|\delta u_1| \le \beta_s |\delta s_1|$. Eliminating $\delta u_0$ from $\delta u_1 = a \delta u_0 + b \delta s_0$ and $\delta s_1 = c \delta u_0 + d \delta s_0$ yields
$$(\det DR(p))\, \delta s_0 = (a d - b c)\,\delta s_0 = a\,\delta s_1 - c\,\delta u_1.$$
Since Stage `[6]` verifies $a > 0$ and $a - \beta_s |c| > 0$, the triangle inequality gives
$$|\det DR(p)|\, |\delta s_0| \ge (a - \beta_s |c|)\, |\delta s_1| \implies |\delta s_1| \le \kappa(p)\, |\delta s_0|, \qquad \kappa(p) := \frac{|\det DR(p)|}{a - \beta_s |c|}.$$
The same identity holds on $G \cup \text{Stage A}$: for any $v_0 = (\delta u_0, \delta s_0)$ with $v_1 = DR(p) v_0 \in \mathcal{C}^s$, writing $e_1 = (1, 0) \in \mathcal{C}^u$ and $DR(p) e_1 = (a, c) \in \mathcal{C}^u$ (so $|c| \le \alpha_u^{\text{loc}} a$), we have
$$a - \beta_s |c| \ge a (1 - \beta_s \alpha_u^{\text{loc}}),$$
where $a = |\delta u(DR(p) e_1)|$ is lower-bounded directly via the 2-form product through $B_0$ (`[4]`) and $\{x = 1.0\}$ (`[5B]`).

### 5.4 Vertical-Slice Induction and Disjoint 2-Step Tip Pairing
Split $N \setminus \Gamma$ into its four connected components $N_R^+, N_R^-, N_L^+, N_L^-$ (corresponding to the two sheets $\sigma_0 \in \{R, L\}$ and the two sides $\omega_1 \in \{+, -\}$ of $\Gamma$, where $R(N^+) \subset \operatorname{int}(N_R)$ and $R(N^-) \subset \operatorname{int}(N_L)$). For each $n \ge 1$ and each itinerary $(\sigma_0, \omega_1, \dots, \omega_n) \in \{R, L\} \times \{+, -\}^n$, define the cylinder
$$N_{\sigma_0, \omega} := \{p \in N_{\sigma_0} : R^{j-1}(p) \in N^{\omega_j} \text{ for } 1 \le j \le n\}, \qquad S_{\sigma_0, \omega} := R^n(N_{\sigma_0, \omega}).$$
There are at most $2^{n+1}$ non-empty strips $S_{\sigma_0, \omega}$, and $\Lambda_\Sigma \subset \bigcup_{\sigma_0, \omega} S_{\sigma_0, \omega}$.

Let $E_{\mathcal{F}} := \{(u, s) \in \Lambda_\Sigma : u \in \bigcup_{k=0}^\infty \{u(R^k(p_0^+)), u(R^k(p_0^-))\}\}$, a countable union of vertical line segments, which satisfies $\dim_H(E_{\mathcal{F}}) \le 1$. Fix any $u_* \notin \{u(R^k(p_0^\pm)) : k \ge 0\}$ and any non-empty vertical slice $\gamma_n = \{u = u_*\} \cap S_{\sigma_0, \omega}$.

1. **Connected $\mathcal{C}^s$-preimages**: Since $\Lambda_\Sigma \subset R^{n+1}(N_{n+1}) \subset R(N \setminus \Gamma)$, restricting the initial domain to $N_0' := R(N \setminus \Gamma) \subset \operatorname{int}(N)$ (which already has horizontal margin $\delta_u$ from $u = u_{\min}, u_{\max}$) ensures that at every step $j = 0, 1, \dots, n$, the $\mathcal{C}^s$-pullbacks stay strictly away from the vertical sides $u = u_{\min}, u_{\max}$. Because $\partial_{\text{top/bot}} N$ are $\mathcal{C}^u$-curves (since $|c_R'| < \alpha_u$), $\mathcal{C}^u$ is forward-invariant, $\mathcal{C}^s$ is backward-invariant, and $R(N \setminus \Gamma)$ stays strictly inside $\operatorname{int}(N)$ with horizontal margin $\delta_u$ exceeding the maximum $u$-excursion of any $\mathcal{C}^s$-curve across $N$, the preimage of any connected $\mathcal{C}^s$-curve in $N_{\sigma_k}$ (that misses the singular boundary endpoints $R^k(p_0^\pm)$) under the diffeomorphism $R|_{N^{\omega_k}}$ is a connected $\mathcal{C}^s$-curve in $N^{\omega_k}$. Inductively, the sequence of curves $\gamma_j := R^{-(n-j)}(\gamma_n) \subset N^{\omega_{j+1}}$ ($j = 0, 1, \dots, n-1$) consists of connected $\mathcal{C}^s$-curves in $N$.
2. **Vertical height contraction**: Since $\gamma_0 \subset N_{\sigma_0}$ is a $\mathcal{C}^s$-curve bounded between $s = c_{\sigma_0}(u) \pm w_0$, its vertical $s$-span satisfies $H(\gamma_0) \le H_0 := \frac{2 w_0}{1 - \alpha_u \beta_s}$. For each $0 \le j \le n-1$, integrating $|\delta s_{j+1}| \le K_j |\delta s_j|$ along the connected curve $\gamma_j$ (where $K_j := \sup_{p \in \gamma_j} \kappa(p)$) gives
   $$H(\gamma_n) \le H_0 \prod_{j=0}^{n-1} K_j.$$
3. **Disjoint 2-step tip-zone pairing**: Define the tip zone
   $$T := \{(u, s) \in N_L^+ : u \ge u_{\text{tip}}\} \cup \{(u, s) \in N_R^- : u \le -u_{\text{tip}}\}, \qquad u_{\text{tip}} = 2.80,$$
   and $u_{\text{tip,pad}} = u_{\text{tip}} - \delta_u \approx 2.7624$. Stage `[6]`–`[7]` certifies:
   - Any $\mathcal{C}^s$-curve $\gamma_j$ that does **not** intersect $T$ lies strictly in $N \setminus T$, so $K_j \le \kappa_1$.
   - Any $\mathcal{C}^s$-curve $\gamma_j$ that **does** intersect $T$ has $|u(p)| \ge u_{\text{tip,pad}}$ for every $p \in \gamma_j$, so $K_j \le \kappa_2$.
   - Every outer box ($d \ge 0.14$) on $N_R^+$ and $N_L^+$ has image in $u > -u_{\text{tip,pad}}$ (on $N_R$), so by symmetry **no** point of $N \setminus (G \cup \text{Stage A})$ maps into $|u| \ge u_{\text{tip,pad}}$ on $N_L^+ \cup N_R^-$. Therefore, whenever $j \ge 1$ and $\gamma_j \cap T \ne \emptyset$, the entire preimage curve $\gamma_{j-1}$ must lie in $G \cup \text{Stage A}$, which yields:
     1. $K_{j-1} \le \kappa_0$, and
     2. $\gamma_{j-1} \cap T = \emptyset$ (explicitly verified via $\max_{G \cup \text{Stage A}} |u| < u_{\text{tip,pad}}$).
   - Hence the index pairs $\{j-1, j\}$ over all $j \in \{1, \dots, n-1\}$ with $\gamma_j \cap T \ne \emptyset$ are **pairwise disjoint**! Each pair contributes $K_{j-1} K_j \le \kappa_0 \kappa_2 \le 9.5531 \times 10^{-10} < 1.4170 \times 10^{-7} \le \kappa_1^2$ (strictly verified in `[7]`, with $\kappa_0 \le 4.2645 \times 10^{-7}$, $\kappa_1 \le 3.7643 \times 10^{-4}$, $\kappa_2 \le 2.2402 \times 10^{-3}$), every unpaired index $j \ge 1$ has $K_j \le \kappa_1$, and $j = 0$ contributes at most $\kappa_2 = (\kappa_2/\kappa_1)\kappa_1$. Multiplying gives
     $$H(\gamma_n) \le H_0 \frac{\kappa_2}{\kappa_1} \kappa_1^n \qquad \text{for every } n \ge 1, \text{ every } (\sigma_0, \omega), \text{ and every } u_* \notin E_{\mathcal{F}}.$$

4. **Explicit covering and Hausdorff dimension bound**: Because the upper and lower envelopes of each strip $S_{\sigma_0, \omega}$ are $\mathcal{C}^u$-curves (slope $\le \alpha_u$), slicing $[u_{\min}, u_{\max}]$ into $\lceil (u_{\max} - u_{\min}) / \varepsilon_n \rceil$ columns of width $\varepsilon_n = H_0 (\kappa_2/\kappa_1) \kappa_1^n$ covers $S_{\sigma_0, \omega} \setminus E_{\mathcal{F}}$ by $O(\kappa_1^{-n})$ axis-aligned rectangles of width $\varepsilon_n$ and height $\le (1 + \alpha_u) \varepsilon_n$, hence diameter $\le C \kappa_1^n$. Summing over all $\le 2^{n+1}$ strips gives, for any $s > 1 + \frac{\log 2}{\log(1/\kappa_1)}$,
   $$\mathcal{H}^s_{C \kappa_1^n}(\Lambda_\Sigma \setminus E_{\mathcal{F}}) \le C' 2^{n+1} \kappa_1^{-n} (C \kappa_1^n)^s = C'' \bigl(2 \kappa_1^{s-1}\bigr)^n \xrightarrow{n \to \infty} 0.$$
   Therefore $\dim_H(\Lambda_\Sigma) = \max\bigl(\dim_H(E_{\mathcal{F}}),\; \dim_H(\Lambda_\Sigma \setminus E_{\mathcal{F}})\bigr) \le 1 + \frac{\log 2}{\log(1/\kappa_1)}$, and hence
   $$\dim_H(\Lambda) \le 2 + \frac{\log 2}{\log(1/\kappa_1)}.$$

---

## 6. Verification & Reproducibility

Run in an isolated Python 3.12 environment (stdlib + core `numpy` only):
```bash
python3 -I run.py
```
All intermediate assertions (strip disjointness, Ważewski block $B_0$, local unstable manifold hit, $G_R$ entry/exit bridges, $\{x = 1.0\}$ intermediate section, outer boxes on $N_R^+$ and $N_L^+$, cone invariance, disjoint tip-zone pairing, and exact `Fraction` rounding) are checked at runtime, finishing in under 2 minutes on 1 CPU.
