# Rigorous Computer-Assisted Enclosure of the Largest SRB Lyapunov Exponent of the Classical Lorenz Attractor

## 1. Certified Result

For the classical Lorenz system
$$\dot{x} = \sigma(y - x), \qquad \dot{y} = x(\rho - z) - y, \qquad \dot{z} = xy - \beta z$$
at $\sigma = 10$, $\rho = 28$, $\beta = 8/3$, let $\mathcal{A} = \overline{W^u(0)}$ be the classical Lorenz attractor (Tucker 2002) and let $\mu$ be its unique physical (SRB) invariant probability measure. By Oseledets' multiplicative ergodic theorem, the largest Lyapunov exponent
$$\lambda_1 = \lim_{t \to \infty} \frac{1}{t} \log \|D\Phi_t(p)\|$$
is constant for $\mu$-almost every $p \in \mathcal{A}$ (and Lebesgue-almost every point in the basin of attraction).

This submission certifies the rigorous two-sided rational enclosure
$$\lambda_1 \in [0.8720,\; 0.9640] \qquad (\text{width } 0.0920 \le 0.1),$$
computed from first principles by the self-contained script `run.py`, which proves the tighter interval
$$\lambda_1 \in [0.87304,\; 0.96287] \qquad (\text{width } 0.08983),$$
centered around the fine Ulam estimate $\lambda_0 \approx 0.905632$ (matching the classical numerical value $\lambda_1 \approx 0.90566$). The claimed interval `[0.8720, 0.9640]` outward-pads `run.py`'s output by $\ge 1.04 \times 10^{-3}$ on each side so that the certified containment holds robustly across IEEE-754 binary64 platforms (e.g., macOS arm64 and Linux x86_64).

- **Zero external computer-algebra or arbitrary-precision libraries**: `run.py` (`196,884` bytes) uses only Python 3.12 stdlib (`fractions`, `json`, `math.{ceil,floor,frexp,ldexp}`, `os` for single-thread BLAS defaults, `time`) and core `numpy`, with strict SIMD outward-rounded binary64 interval arithmetic (`|x|\cdot 2^{-51} + 2^{-1000} \ge 2\,\mathrm{ulp}(x)`) and zero reliance on uncertified `libm` transcendental functions (`exp`, `log`, `sqrt` are rigorously enclosed and/or verified by squaring).
- **Runtime & memory**: $\approx 230\text{ s}$ on 1 CPU natively ($\approx 500\text{ s}$ even under Rosetta `linux/amd64` emulation in the exact `python:3.12-slim` + `numpy==2.2.6` CI Docker sandbox with `--cpus 1 --memory 2g --memory-swap 2g`, peaking at $1.17\text{ GiB} \ll 2\text{ GiB}$ RAM via scoped/chunked Stage `[7B]`–`[8]` evaluation).

---

## 2. Reduction from the 3D Lorenz Flow to the 1D Projected Return Map

### 2.1 Poincaré Section, Symmetry Quotient, and Thin Trapping Strip $N_{\text{thin}}$
We work on Tucker's Poincaré section $\Sigma = \{z = 27\}$ in exact dyadic rotated coordinates
$$u = \frac{x + y}{2}, \qquad s = \frac{x - y}{2}, \qquad x = u + s, \qquad y = u - s.$$
The Lorenz vector field $F$ is equivariant under the exact involution $S(x, y, z) = (-x, -y, z)$, which acts on $\Sigma$ as $S(u, s) = (-u, -s)$. We construct a symmetric thin two-sheet trapping region $N_{\text{thin}} = N_R^{\text{thin}} \cup N_L^{\text{thin}} \subset \Sigma$ with $N_L^{\text{thin}} = S(N_R^{\text{thin}})$ and
$$N_R^{\text{thin}} = \bigl\{(u, s) \in \Sigma : u \in [u_{\min}, u_{\max}],\; |s - c_{\text{mid}}(u)| \le w_1\bigr\},$$
where $u_{\min} = -6.80$, $u_{\max} = 7.40$, $w_1 = 0.00085$, and $c_{\text{mid}}(u)$ is an explicit degree-12 polynomial (`C_MID_POLY`) approximating the attractor's upper sheet on $\Sigma$. Stage `[0]` verifies $c_{\text{mid}}(u) \ge 0.3368 > w_1 + 0.25$ (strict disjointness of $N_R^{\text{thin}}$ and $N_L^{\text{thin}}$), $|c_{\text{mid}}'(u)| \le 0.5368 < \alpha_u = 0.75$, and $|c_{\text{mid}}''(u)| \le 0.2906 < K_2 = 0.95$.

Let $\Gamma = W^s_{\text{loc}}(0) \cap N_{\text{thin}}$ be the discontinuity curve of the first-return map $R : N_{\text{thin}} \setminus \Gamma \to \Sigma$ (with return time $\tau(p) > 0$ at the first downward crossing of $\Sigma$, $F_z < 0$). Because $R \circ S = S \circ R$, quotienting by the involution $S$ identifies $N_L^{\text{thin}}$ with $N_R^{\text{thin}}$ and yields the **folded return map**
$$\tilde{R} : N_R^{\text{thin}} \setminus \Gamma_R \to \operatorname{int}(N_R^{\text{thin}}), \qquad \tilde{R}(p) = \begin{cases} R(p) & \text{if } p \in N_R^+, \\ S(R(p)) = R(S(p)) & \text{if } p \in N_R^-, \end{cases}$$
where $\Gamma_R = \Gamma \cap N_R^{\text{thin}}$ separates $N_R^{\text{thin}}$ into $N_R^+$ (mapping directly into $\operatorname{int}(N_R^{\text{thin}})$) and $N_R^-$ (whose $S$-image is $N_L^+$, which maps directly into $\operatorname{int}(N_R^{\text{thin}})$). Thus verifying $R$ on $N_R^+ \cup N_L^+$ together with the entry/exit bridge across $\Gamma_R$ certifies $\tilde{R}$ on all of $N_R^{\text{thin}} \setminus \Gamma_R$.

### 2.2 Suspension, SRB Measure, and Kac–Abramov Formula
By Tucker (2002), Luzzatto–Melbourne–Paccaut (*Comm. Math. Phys.* 260, 2005), and Araújo–Pacifico–Pujals–Viana (*Ann. of Math.* 169, 2009), the classical Lorenz attractor $\mathcal{A}$ is a singular-hyperbolic (geometric Lorenz) attractor carrying a unique SRB probability measure $\mu$. Since Stages `[0]`–`[6]` independently certify that $N_{\text{thin}}$ is a positively invariant trapping strip containing $p_0^\pm = W^u_{\text{loc}}(0)^\pm \cap \Sigma$ in its interior, with uniform expansion and strong stable contraction transverse to $\Gamma$, the attractor intersection $\mathcal{A} \cap \Sigma$ is contained in $N_{\text{thin}}$ and $\mu$ is the normalized suspension of the unique SRB probability measure $\nu$ of $R$ on $N_{\text{thin}}$ (equivalently, by $S$-symmetry, the folded SRB probability measure $\tilde{\nu}$ of $\tilde{R}$ on $N_R^{\text{thin}}$) with integrable return time $\tau$:
$$\int_{\mathcal{A}} \varphi\,d\mu = \frac{1}{\int_{N_R^{\text{thin}}} \tau\,d\tilde{\nu}} \int_{N_R^{\text{thin}}} \left(\int_0^{\tau(p)} \varphi(\Phi_t(p))\,dt\right) d\tilde{\nu}(p).$$
Because the flow is singular-hyperbolic on $\mathcal{A}$, the tangent bundle over $\mathcal{A} \setminus \{0\}$ splits continuously into $E^{ss} \oplus E^{cu}$ with $E^{cu} = \mathbb{R} F \oplus E^u$, where $E^{ss}$ is uniformly contracting ($\lambda_3 < 0$), the flow direction $\mathbb{R} F$ has zero exponent ($\lambda_2 = 0$), and the 1D unstable direction $E^u$ carries the unique positive exponent $\lambda_1 > 0$. On the compact section $N_R^{\text{thin}}$, $F_z$ is uniformly bounded away from $0$ and $E^u(p)$ lies inside the uniformly transverse thin unstable cone on $\Sigma$, so the projection $P_\Sigma(v) = v - \frac{v_z}{F_z} F$ satisfies $0 < c_1 \le \|P_\Sigma|_{E^u}\| \le c_2 < \infty$ uniformly on $\mathcal{A} \cap N_R^{\text{thin}}$. Hence along any orbit $p_n = \tilde{R}^n(p)$ with total elapsed time $T_n(p) = \sum_{k=0}^{n-1} \tau(p_k)$,
$$\bigl|\log\|D\Phi_{T_n}(p)|_{E^u}\| - \log\|D\tilde{R}^n(p)|_{E^u}\|\bigr| \le \log(c_2 / c_1) = O(1).$$
Dividing by $T_n(p)$ and applying Birkhoff's ergodic theorem to the ergodic SRB measure $\tilde{\nu}$ yields the exact Kac–Abramov identity
$$\lambda_1 = \frac{\int_{N_R^{\text{thin}}} \log\|D\tilde{R}(p)|_{E^u}\|\,d\tilde{\nu}(p)}{\int_{N_R^{\text{thin}}} \tau(p)\,d\tilde{\nu}(p)}.$$

### 2.3 Smooth Projection $\pi$, Invariant $C^2$ Unstable Curve Class $\mathcal{G}(K_2)$, and Bounded Cohomology
To project the 2D folded return map $\tilde{R}$ onto a 1D interval with minimal fiber distortion, we define a smooth coordinate projection $\pi : N_R^{\text{thin}} \to I_q := [u_{\min}, u_{\max}]$ by
$$\pi(u, s) := u - k_t(u)\bigl(s - c_{\text{mid}}(u)\bigr),$$
where $k_t(u)$ is an explicit degree-13 polynomial (`KT_COEFS_14`) approximating the local stable-foliation slope $\frac{du}{ds}|_{\mathcal{F}^s}$ along the centerline $s = c_{\text{mid}}(u)$, normalized so that $k_t(U_\Gamma) = k_\Gamma / (1 - k_\Gamma c_{\text{mid}}'(U_\Gamma))$ matches the slanted stable-manifold direction at $U_\Gamma = 0.9351554157240494$.

Define the class $\mathcal{G}(K_2)$ of $C^2$ unstable curves $\gamma = \{(u, s_\gamma(u))\} \subset N_R^{\text{thin}}$ satisfying:
$$|s_\gamma(u) - c_{\text{mid}}(u)| \le w_1 = 0.00085, \qquad |s_\gamma'(u) - c_{\text{mid}}'(u)| \le \alpha_{\text{thin}} = 0.0062, \qquad |s_\gamma''(u)| \le K_2 = 0.95.$$
Stages `[1]`–`[7A-cone]` rigorously prove that $\mathcal{G}(K_2)$ is **strictly forward-invariant** under $\tilde{R}$: the image $\tilde{R}(\gamma \setminus \Gamma_R)$ of every curve $\gamma \in \mathcal{G}(K_2)$ consists of two curves in $\mathcal{G}(K_2)$ lying strictly inside $\operatorname{int}(N_R^{\text{thin}})$.

For any $\gamma \in \mathcal{G}(K_2)$, Stage `[0]` verifies that $\frac{d(\pi|_\gamma)}{du} = 1 - k_t'(u)(s_\gamma - c_{\text{mid}}) - k_t(u)(s_\gamma' - c_{\text{mid}}')$ lies in $[a_{\text{coh,lo}}, a_{\text{coh,hi}}] \subset (0.99, 1.01)$, so $\pi|_\gamma : \gamma \to I_q$ is a $C^2$ diffeomorphism onto its image with inverse $q \mapsto \gamma_q$. Define the **leaf-induced 1D return map**
$$f_\gamma(q) := \pi\bigl(\tilde{R}(\gamma_q)\bigr), \qquad f_\gamma'(q) = \frac{d(\pi \circ \tilde{R})}{du}\Big|_{\gamma_q} \cdot \left(\frac{d(\pi|_\gamma)}{du}\Big|_{\gamma_q}\right)^{-1}.$$
For every $p \in \mathcal{A} \cap N_R^{\text{thin}}$, the unstable direction $E^u(p)$ is tangent to the local unstable leaf $\gamma(p) \in \mathcal{G}(K_2)$ through $p$. Writing $v^u(p)$ for a unit vector in $E^u(p)$, the chain rule gives
$$|f_{\gamma(p)}'(\pi(p))| = \frac{|d\pi(\tilde{R}(p))\, D\tilde{R}(p)\, v^u(p)|}{|d\pi(p)\, v^u(p)|} = \|D\tilde{R}(p)|_{E^u}\| \cdot \frac{|d\pi(\tilde{R}(p))\, v^u(\tilde{R}(p))|}{|d\pi(p)\, v^u(p)|}.$$
Setting $\psi(p) := \log |d\pi(p)\, v^u(p)|$, we have $|\psi(p)| \le C < \infty$ uniformly on $\mathcal{A} \cap N_R^{\text{thin}}$, so the coboundary $\psi \circ \tilde{R} - \psi$ integrates to $0$ under the $\tilde{R}$-invariant probability measure $\tilde{\nu}$:
$$\int_{N_R^{\text{thin}}} \log\|D\tilde{R}(p)|_{E^u}\|\,d\tilde{\nu}(p) = \int_{N_R^{\text{thin}}} \log|f_{\gamma(p)}'(\pi(p))|\,d\tilde{\nu}(p).$$
(Inside the tiny singular bridge $G_R$, where `run.py` bounds the $u$-derivative directly via the Ważewski box $B_0$ rather than dividing by $d\pi/du$, `run.py` explicitly pads $\log|f_\gamma'|$ by $\pm \log(a_{\text{coh,hi}}/a_{\text{coh,lo}})$ in Stage `[7B]`/`[8]`.)

### 2.4 Rokhlin Disintegration and Weighted Transfer-Operator Reduction
By Pesin–Sinai / Araújo–Pacifico–Pujals–Viana, the SRB measure $\tilde{\nu}$ disintegrates along the invariant unstable lamination $\mathcal{F}^u \subset \mathcal{G}(K_2)$ into conditional probability measures $\tilde{\nu}_\gamma$ that are absolutely continuous with respect to leaf arc length (and hence with respect to $dq$ via $\pi|_\gamma$), with leaf densities $\rho_\gamma \in BV(I_q)$. Therefore the projected measure $\nu_q := \pi_* \tilde{\nu}$ has an $L^1$ density $\rho_q$ on $I_q$, and invariance $\tilde{R}_* \tilde{\nu} = \tilde{\nu}$ yields the exact disintegration identity
$$\rho_q = \int \mathcal{L}_\gamma(\rho_\gamma)\,d\hat{\nu}(\gamma), \qquad \text{where } \rho_q = \int \rho_\gamma\,d\hat{\nu}(\gamma),$$
and $\mathcal{L}_\gamma$ is the Perron–Frobenius transfer operator of the 1D branch map $f_\gamma$. Passing to a smooth monotone weighted coordinate $\xi = \Psi(q)$ ($\Psi'(q) = w(q) > 0$, $I_\xi = [0, |\Psi(I_q)|]$) transforms densities via $\rho_\xi(\xi) = \rho_q(q)/w(q)$ and transfer operators via $\mathcal{L}_{\gamma,\xi} g = \mathcal{L}_\gamma(g \circ \Psi) / w \circ \Psi^{-1}$.

Crucially, because $\tilde{R}(N_R^{\text{thin}} \setminus \Gamma_R)$ stays strictly inside the interior of $N_R^{\text{thin}}$, every pushforward $\mathcal{L}_{\gamma,\xi}(\rho_{\gamma,\xi})$ (and hence $\rho_\xi$ itself) vanishes on a neighborhood of the endpoints $\{0, |I_\xi|\}$, so $\rho_\xi \in BV_0(I_\xi)$ and $\|\rho_\xi\|_\infty \le \frac{1}{2}\operatorname{Var}_{I_\xi}(\rho_\xi)$. Let $\mathcal{L}_{0,\xi}$ denote the 1D transfer operator of the **centerline map** $f_0(q) := \pi(\tilde{R}(q, c_{\text{mid}}(q)))$ in $\xi$-coordinates. If:
1. Every $\mathcal{L}_{\gamma,\xi}$ ($\gamma \in \mathcal{G}(K_2)$) satisfies the **uniform Lasota–Yorke inequality** $\operatorname{Var}_{I_\xi}(\mathcal{L}_{\gamma,\xi} g) \le \alpha \operatorname{Var}_{I_\xi}(g) + B \|g\|_{L^1}$ with $\alpha < 1$, and
2. Every $\mathcal{L}_{\gamma,\xi}$ is uniformly close to $\mathcal{L}_{0,\xi}$ on $BV_0(I_\xi)$ in the sense that
   $$\|(\mathcal{L}_{\gamma,\xi} - \mathcal{L}_{0,\xi}) g\|_{L^1(I_\xi)} \le \delta_{2D,1}(g) \qquad (\forall \gamma \in \mathcal{G}(K_2)),$$
then integrating over $\gamma$ against $\hat{\nu}$ immediately yields:
- $\operatorname{Var}_{I_\xi}(\rho_\xi) \le C_{BV,\xi} := \frac{B}{1 - \alpha}$ (and $\|\rho_\xi\|_\infty \le \frac{1}{2} C_{BV,\xi}$),
- $\|\mathcal{L}_{0,\xi} \rho_\xi - \rho_\xi\|_{L^1(I_\xi)} \le \int \|(\mathcal{L}_{0,\xi} - \mathcal{L}_{\gamma,\xi})\rho_{\gamma,\xi}\|_{L^1}\,d\hat{\nu}(\gamma)$,
which directly feeds into the rigorous $L^1$ stability bound between $\rho_\xi$ and the explicit fine Ulam density $\rho_1$ of $\mathcal{L}_{0,\xi}$.

---

## 3. Interval Arithmetic and 2nd-Variational 2-Form QR-Lohner Integrators

### 3.1 Outward-Rounded Arithmetic & Zero-`libm` Transcendentals
Every arithmetic operation is enclosed strictly outward using SIMD-friendly bounds `rd_up(x) = x + (|x| * 2^-51 + 2^-1000)` and `rd_dn(x) = x - (|x| * 2^-51 + 2^-1000)` (since $|x|\cdot 2^{-51} + 2^{-1000} \ge 2\,\mathrm{ulp}(x)$ for all finite IEEE-754 binary64 values $|x| \le 10^{300}$, this strictly encloses `np.nextafter` while eliminating scalar `libm` calls in hot loops). All transcendental functions are self-contained and verified:
- `iv_sqrt`: computes binary64 `np.sqrt`, widens outward via `rd_dn`/`rd_up`, and explicitly asserts `rd_up(lo * lo) <= a_lo` and `rd_dn(hi * hi) >= a_hi`.
- `iv_exp_scalar` / `iv_exp_vec`: halves the argument by exact powers of $2$ until $|y| \le 1/4$, evaluates the Taylor series (degree 16 scalar, degree 12 vectorized) with certified Lagrange remainder ($1.3 |y|^{17}/17!$ scalar, $1.3\cdot (1/4)^{13}/13!$ vectorized), and squares repeatedly in interval arithmetic.
- `iv_log_scalar` / `iv_log_vec`: decomposes $x = m \cdot 2^e$ via `math.frexp` (scalar, checked via `math.ldexp(m, e) == x`) or `np.frexp` (vectorized, checked via `np.ldexp(m, e) == x`), shifts $m \in [3/4, 3/2]$, and sums the $\operatorname{artanh}$ series $\log m = 2\sum_{k=0}^{K-1} \frac{t^{2k+1}}{2k+1}$ ($t = \frac{m-1}{m+1}$; $K = 20$ scalar, $K = 10$ vectorized) with certified geometric tail $\frac{2|t|^{2K+1}}{(2K+1)(1-t^2)}$, plus a precomputed 65-bit interval enclosure of $\log 2$.

### 3.2 First- and Second-Variational 2-Form ODEs and Exact Shift Invariance
For a trajectory $X(t)$ solving $\dot{X} = F(X)$ with constant divergence $\nabla \cdot F = -\frac{41}{3}$, the 1st-variational tangent vector $v(t)$ satisfies $\dot{v} = DF(X) v$, and the exterior 2-form $w(t) = v(t) \times F(X(t))$ satisfies
$$\dot{w} = B(X)\,w, \qquad B(X) := -\frac{41}{3} I - DF(X)^T, \qquad w(t+h) = \operatorname{cof}(D\Phi_h(X(t)))\,w(t).$$
At any transverse section $\{z = z_*\}$ ($F_z \ne 0$), the projected Poincaré derivative satisfies
$$\delta u_{\text{hit}} = \frac{w_x(\tau) - w_y(\tau)}{2 F_z}, \qquad \delta s_{\text{hit}} = -\frac{w_x(\tau) + w_y(\tau)}{2 F_z},$$
eliminating flow-direction cancellation completely.

To certify $C^2$ curvature invariance ($|s''| < K_2$), Lasota–Yorke distortion ($|h_w'|$), and fiber-derivative Lipschitz bounds ($\partial^2 f / \partial q \partial \delta$), `run.py` also propagates the **2nd-variational 2-form** $\tilde{w}(t) := \frac{d}{d\eta} w(t) = a(t) \times F(X(t)) + v(t) \times DF(X(t)) v(t)$ along a parameterized curve $X_0(\eta)$ with tangent $v_0$ and acceleration $a_0$:
$$\dot{\tilde{w}} = B(X)\,\tilde{w} + dB(v)\,w, \qquad \tilde{w}(t+h) = \operatorname{cof}(D\Phi_h)\,\tilde{w}(t) + \tilde{w}_{\text{part}}(t+h),$$
where $dB(v)$ is linear in $v$ (since $F$ is quadratic!). To eliminate blowup from the hitting-time derivative $\delta\tau$, we exploit the exact flow-shift invariance: shifting $v_0 \mapsto v_0 + \alpha F_0$ and $\tilde{w}_0 \mapsto \tilde{w}_0 + \alpha B(X_0) w_0$ with a pre-estimated scalar $\alpha \approx -\delta\tau$ (`est_dtau_xv`) leaves the projected Poincaré 2nd derivative invariant while shrinking $|\delta\tau_{\text{rem}}|$ by two orders of magnitude. At the crossing $\{z = z_*\}$, the image curve curvature in $(u, s)$ satisfies the exact cofactor identity
$$s_{\text{hit}}''(u_{\text{hit}}) = -\frac{\bigl(w(\tau) \times \tilde{w}_{\text{tot}}(\tau)\bigr)_z}{2 F_z^2 \, (\delta u_{\text{hit}})^3},$$
computed using the cofactor product $\operatorname{cof}(C Q_w)(w_c \times \tilde{w}_c)$ to avoid cancellation between $w$ and $\tilde{w}$. Both `integrate_to_z_down` and `integrate_to_x_up` run vectorized QR-Lohner Taylor steps with Picard–Lindelöf rough enclosures (`rough_enclosure_state`, `rough_enclosure_var`, `solve_lin_enc`), using state Taylor order $8/9$ and split variational Taylor order ($o_v = 3$ for zero-width centerline integration, $o_v = 5$ for order-8 box stages, and $o_v = 6$ for order-9 peak refinement).

---

## 4. Local Saddle Box $B_0$ and 5-Partial Surface PDE (`[0]`–`[4]`)

### 4.1 Local Ważewski Box $B_0$ (`[1]`)
In exact linear eigen-coordinates $X = P u$ around the origin with $\lambda_{1,3} = \frac{-11 \pm \sqrt{1201}}{2}$, $\lambda_2 = -\frac{8}{3}$, $a_i = 1 + \frac{\lambda_i}{10}$, $c = \frac{10}{\sqrt{1201}}$, we choose the compact isolating block
$$B_0 = [-r_1, r_1] \times [-r_{2,\text{neg}}, r_2] \times [-r_3, r_3], \qquad (r_1, r_2, r_{2,\text{neg}}, r_3) = (0.35, 1.2, 0.12, 0.007),$$
with entry window $\Sigma_{\text{in}} = \{u_2 = r_2, |u_1| \le \delta_1 = 0.0135, |u_3| \le r_3\}$. Stage `[1]` certifies:
1. **Ważewski isolation & local manifolds**: Strictly inward flow on $u_2 = r_2, -r_{2,\text{neg}}$ and $|u_3| = r_3$; strictly outward flow on $|u_1| = r_1$; maximal invariant set $\{0\}$; $W^s_{\text{loc}}(0) \cap B_0 \subset \{|u_1| \le k_{s,ws} r_3\}$ ($k_{s,ws} = 0.014$); quadratic funnel $0 \le u_2 \le 0.095 u_1^2$, $|u_3| \le 0.02 u_1^2$ enclosing $W^u_{\text{loc}}(0)^+$.
2. **Minimum transit time & 2-form contraction**: Difference cone $|\Delta u_2|, |\Delta u_3| \le 0.25 |\Delta u_1|$ yields $T_{\min} \ge 0.2643$, Grönwall exit enclosures on $\Sigma_{\text{out}}^\pm = \{u_1 = \pm r_1\}$, forward 2-form cone contraction $R_{\text{init}} = 0.25 \to R_{\text{exit}} \le 0.0191$, backward contraction $S_{\text{init}} = 2.0 \to S_{\text{entry}} \le 0.0488$, and 2nd-variational monotonicity ratio `mono_B0 >= 1.977` (refined to `>= 2.077` after entry bridge `[3]`).
3. **5-Partial Surface PDE for $C^2$ Curvature Across the Saddle**: Any flow-invariant 2D surface swept by an unstable curve $\gamma \in \mathcal{G}(K_2)$ entering $\Sigma_{\text{in}}$ is represented locally inside $B_0$ as a graph $u_3 = \Phi(u_1, u_2)$ solving $G_3 = G_1 \Phi_{u_1} + G_2 \Phi_{u_2}$. Differentiating once and twice yields a closed 5-variable quasilinear PDE system along flow characteristics for the five partials $(p, q, r, s, t) = (\Phi_{u_1}, \Phi_{u_2}, \Phi_{u_1 u_1}, \Phi_{u_1 u_2}, \Phi_{u_2 u_2})$, all five of which are strongly damped by the large eigenvalue gap $-\lambda_3 \approx 22.83$ (minimum damping rate `PDE_rt >= 16.73`). Integrating this Grönwall barrier in two half-steps over $[0, T_{\min}]$ certifies the exit slope $q_{\text{ex}} \le 0.0191$ and exit curvature $\kappa_{\text{ex}} = |t_{\text{ex}}| \le 0.0073$ on $\Sigma_{\text{out}}^+$.

### 4.2 First Hit of $W^u(0)^+$ and Entry/Exit Bridges (`[2]`–`[4]`)
- **Stage `[2]`**: Integrates $W^u_{\text{loc}}(0)^+$ from $u_1 = 0.01$ to its first downward hit $p_0^+ \in \Sigma$, proving $p_0^+ \in \operatorname{int}(N_R^{\text{thin}})$ with $q(p_0^+) \in [-6.78483, -6.78483]$ and $|s - c_{\text{mid}}(u)| \le 0.00005 < w_1$.
- **Stage `[3]` (Entry bridge $G_R$)**: Covers the singular strip $G_R = \{(u, s) \in N_R^{\text{thin}} : |\tilde{u} - \tilde{u}_\Gamma| \le d_{\text{br}}\}$ with $d_{\text{br}} = 3 \times 10^{-7}$ ($\tilde{u} = u - k_\Gamma s$). Proves the left/right edges hit $\Sigma_{\text{in}}$ strictly outside $|u_1| \le u_{1,ws,\max}$ (so $\Gamma_R \subset \operatorname{int}(G_R)$), all of $G_R$ lands in $|u_1| \le 0.00728 \le \delta_1$, $|u_3| \le r_3$, and maps $\mathcal{G}(K_2)$ into $R \le R_{\text{init}}$ with entry slope/curvature bounds feeding the 5-partial PDE.
- **Stage `[4]` (Exit bridge $\Sigma_{\text{out}}^+ \to N_R^{\text{thin}}$)**: Integrates $\Sigma_{\text{out}}^+$ back to $\Sigma$, certifying landing strictly inside $\operatorname{int}(N_R^{\text{thin}})$ (`dev <= 0.00005 < w1`), thin-cone invariance (`sl <= 0.00456 < 0.0062`), curvature invariance (`curv <= 0.8530 < 0.95`), strong expansion (`df_GR >= 73405.5`), weighted Lasota–Yorke monotonicity (`gr_mono >= 5.5 > 2.0`), and exact analytic logarithmic upper bounds on $G_R$ (accounting for $|u - u_\Gamma| \ge |\tilde{u} - \tilde{u}_\Gamma| / (1 - k_\Gamma \inf_{\mathcal{G}} s')$):
  $$\tau(p) \le 0.850 + 0.0880 \log(1/d), \qquad \log|f_\gamma'(q)| \le -0.076 + \log(a_{\text{coh,hi}}/a_{\text{coh,lo}}) + 0.8238 \log(1/d).$$

---

## 5. Global Return-Map Coverage and Uniform Lasota–Yorke Inequality (`[5]`–`[6]`)

### 5.1 Weighted Coordinate $\xi = \Psi(q)$
To obtain a contraction factor $\alpha < 1$ in the Lasota–Yorke inequality on $BV_0(I_\xi)$ (balancing expansion near $\Gamma$ against the weaker expansion near the outer tips of $N_R^+$ and $N_L^+$), we use the smooth positive weight
$$w(q) = \exp\bigl(c_1 q + c_2 q^2 + c_3 q^3\bigr), \qquad (c_1, c_2, c_3) = (0.135, -0.027, -0.0015),$$
and integrate $\Psi(q) = \int_{u_{\min}}^q w(t)\,dt$ rigorously via Simpson's rule with exact 4th-derivative remainder $\frac{h^5}{2880}\|w^{(4)}\|_\infty$ on $n_{\text{seg}} = 12{,}000$ segments (`CertifiedPsi`), yielding $|I_\xi| \in [10.3362770, 10.3362770]$ and an $O(1)$-per-point certified inverse `psi_inv_fast` using precomputed segment weight bounds.

In $\xi$-coordinates, the local contraction weight of a branch $f_{\gamma,\xi} = \Psi \circ f_\gamma \circ \Psi^{-1}$ is
$$h_w(q) := \frac{1}{|f_{\gamma,\xi}'(\xi)|} = \frac{w(q)}{w(f_\gamma(q))\,|f_\gamma'(q)|}.$$

### 5.2 Two-Stage Intermediate Section $\{x = 1.0\}$ (`[5A]`–`[5B]`) and Direct Outer Boxes (`[6]`)
- **Stage `[5P]`**: Integrates $9{,}996$ zero-width centerline points per side (`N_R+`, `N_L+`) to obtain clean, regularly spaced high-precision centerline knots (`max f0 rad = 9.788e-7`).
- **Stage `[5A]`–`[5B]`**: For $d = \tilde{u} - \tilde{u}_{\Gamma,\text{sheet}} \in [d_{\text{br}}, d_{\text{mid}}]$ ($d_{\text{mid}} = 0.18$), trajectories pass close to the origin and are split at the transverse section $\{x = 1.0\}$ (`integrate_to_x_up`, $z \in [0.4444, 9.9413]$), then integrated from $\{x = 1.0\}$ to $\Sigma$ (`n_zb = 480` $z$-bins). This certifies strict landing in $\operatorname{int}(N_R^{\text{thin}})$ (`devB <= 0.00030 < w1`), $C^2$ curvature invariance (`curvB <= 0.6554 < K2`), strict concavity ($d^2 u / d\tilde{u}^2 < 0$), and strict monotonicity of $h_w(\xi)$ (`mono_chk > 0`, `hw_AB <= 0.2847`) across the entire Stage A+B region.
- **Stage `[6]`**: Directly integrates outer boxes covering $d \ge d_{\text{mid}}$ across $N_R^+$ ($1{,}540$ boxes) and $N_L^+$ ($2{,}070$ boxes), with two targeted peak-refinement passes on far-zone bins where $h_w$ or $|dh_w/d\xi|$ approaches the global maximum. Together with the near-$\Gamma$ monotonicity zone ($d \le d_1$, where $h_w$ increases monotonically from $0$ at $\Gamma$ so its boundary jump is absorbed into $2 h_{w,\text{near}}$ and the variation integral telescopes to $h_{w,\text{near}} / |\xi_{\text{near}}|$), Stage `[6-LY]` certifies the **uniform Lasota–Yorke inequality** for **every** $\gamma \in \mathcal{G}(K_2)$:
  $$\operatorname{Var}_{I_\xi}(\mathcal{L}_{\gamma,\xi} g) \le \alpha\,\operatorname{Var}_{I_\xi}(g) + B\,\|g\|_{L^1(I_\xi)},$$
  with $\alpha = 0.9186$, $B = \max(B_{\text{out}}, B_{\text{near}}) = \max(1.4900, 1.3069) = 1.4900$, and hence
  $$C_{BV,\xi} = \frac{B}{1 - \alpha} \le 18.3016, \qquad \|\rho_\xi\|_\infty \le \frac{1}{2} C_{BV,\xi} \le 9.1508.$$

---

## 6. Certified Transfer-Operator Stability and $L^1$ Density Error (`[7]`)

### 6.1 Thin-Cone Invariance and Fiber-Knot MVT (`[7A-fib]`, `[7A-cone]`, `[7A-ctr]`)
- **Thin-cone invariance (`[7A-cone]`)**: Evaluates zero-$q$-width fiber knots across Stage A+B (using `resBc` for $d \le 2.4 \times 10^{-5}$ and fiber knots for $d \ge 2.0 \times 10^{-5}$) and outer boxes, interpolating between adjacent knots via certified curvature bounds + fiber-shift padding $\eta_{\text{sl}}$, certifying $|s_{\text{hit}}'(u_{\text{hit}}) - c_{\text{mid}}'(u_{\text{hit}})| \le 0.00553 < \alpha_{\text{thin}} = 0.0062$ everywhere on $N_R^{\text{thin}} \setminus \Gamma_R$.
- **Zero-$q$-width Fiber-Knot MVT (`[7A-fib]`)**: To bound the 2D-to-1D image displacement $\varepsilon_{\text{img},\xi}(q) := \sup_{\gamma \in \mathcal{G}(K_2)} |f_{\gamma,\xi}(\xi) - f_{0,\xi}(\xi)|$ and Jacobian ratio $\varepsilon_{\text{jac}}(q) := \sup_{\gamma \in \mathcal{G}(K_2)} \bigl|\frac{f_{\gamma,\xi}'(\xi)}{f_{0,\xi}'(\xi)} - 1\bigr|$ without box-width interval wrapping, `run.py` integrates the fiber derivative $\partial_\delta (\pi \circ \tilde{R})$ along $4{,}800$ zero-$q$-width fibers (subdivided into `ns = 3/5` half-strips where needed) and extends across each bin via the Mean Value Theorem using the certified mixed 2nd derivative $\partial^2 (\pi \circ \tilde{R}) / \partial q \partial \delta$.
- **Dedicated centerline 2nd-variational pass (`[7A-ctr]`)**: Tightens $f_0'(q)$ and $f_0''(q)$ along the centerline ($s = c_{\text{mid}}(u)$, $\alpha_{\text{thin}} = 0$) with exact signed projection curvature `p2_sig`, then equips the clean `[5P]` centerline knots with quadratic-interpolated segments and exact error envelopes $(\delta_l, \delta_r, c_2, r_2)$.

### 6.2 Coarse-Fine Sparse Mixing Bound (`[7A]`)
To prove exponential $L^1$ contraction of $\mathcal{L}_{0,\xi}$ on zero-mean $BV$ functions without dense matrix operations, we build an exact preimage-based sparse Ulam matrix $P_{\text{med}}$ of size $M_{\text{med}} = 42{,}000$ (row degree $R_{\max} = 4$) using `certified_preimages` (Newton + interval quadratic bracketing — zero linearity approximation!), with rigorous per-column $L^1$ error vector $e_{\text{col}}$ (`med = 8.75e-5`). Grouping the image support into $M_c = 3{,}200$ coarse basis vectors, we cast $P_{\text{med}}$ to `float32` (`w_row32`, absorbing exact `|w_row32 - w_row|` cast errors into `e_col` and asserting `e_col32 >= e_col`) and iterate $W \mapsto P_{\text{med},32} W$ in blocks of 64 for up to 34 steps with inductive Higham `float32` error tracking (`ecW = (e_col32 @ W) / (1 - gam_Mm32) + 1e-30`, `rnd_err = gam_R32 * (1 + err_blk + ecW) + 1e-30`) and `float64` final $L^1$ distance evaluation `d_blk`. This certifies
$$\|\mathcal{L}_{0,\xi}^{n} h\|_{L^1(I_\xi)} \le \theta_{n} \|h\|_{L^1(I_\xi)} + K_{n} \operatorname{Var}_{I_\xi}(h) \quad \forall h \in BV_0(I_\xi), \int h = 0,$$
with $\theta_{32} \le 0.1380 < 1$ (and $\theta_{34} \le 0.1259$).

### 6.3 Fine $M_1 = 6{,}000{,}000$ Ulam Density & Weighted-Variation Perturbation Lemma (`[7B]`–`[7C]`)
We construct the fine sparse Ulam matrix $P_1$ of size $M_1 = 6{,}000{,}000$ from the quadratic-interpolated centerline map $\hat{f}_0$, iterate to obtain the explicit nonnegative density $\rho_1 = v_1 / \Delta\xi_1$ (`max(rho1) = 0.15100`, `Var(rho1) = 0.31192`), and verify the residual $\|P_1 v_1 - v_1\|_1 \le 2.66 \times 10^{-9}$ directly without `cumsum` rounding accumulation (`matvec_P1_certified_residual`).

The one-step transfer-operator error splits into two certified pieces:
1. **Fine 1D discretization error $\delta_{\text{fine},1} = \|(P_1 - \mathcal{L}_{0,\xi})\rho_1\|_{L^1}$**:
   - Ulam projection error $\frac{1}{2} \Delta\xi_1 \operatorname{Var}(\mathcal{L}_{0,\xi}\rho_1)$,
   - Exact bin-by-bin **Weighted-Variation Perturbation Lemma** for value perturbation $|\hat{f}_0 - f_0| \le \varepsilon_{\text{val}}(\xi)$: by Fubini's theorem, for any piecewise-smooth map shift $|g_1 - g_2| \le \varepsilon(\xi)$ on a branch,
     $$\int |g_1(x) - g_2(x)|\,|\varphi'(x)|\,dx$$
     bounds the transport difference, yielding the bin-by-bin jump sum $\sum_k \varepsilon_{\text{val},k} h_{w,k} |\Delta \rho_{1,k}|$ plus the derivative-of-$h_w$ term (`B_out` on far bins, 4-band monotone telescoping on near bins), giving `eps_val = 1.34e-6`,
   - Exact Peano derivative kernel bound $|e'(x_0 + t h)| \le \frac{\delta_l + \delta_r}{h} + r_2 h (\frac{1}{2} - t(1-t)) + \frac{1}{2}|c_2|\Delta\xi_1$ on single-segment bins and exact full-slice reduction across all spanned segments $j_0 \dots j_1$ on multi-segment straddling bins, giving `eps_der = 4.04e-5`,
   - Singular-bin cutoff (`gr_fine = 4.14e-6` across 8 bins) and residual `2.66e-9`, totaling $\delta_{\text{fine},1} \le 4.74 \times 10^{-5}$.
2. **2D-to-1D leaf-bundle perturbation $\delta_{2D,1}$**:
   For any $\gamma \in \mathcal{G}(K_2)$ and any $g \in BV_0(I_\xi)$ with $\operatorname{Var}(g) \le C_{BV,\xi}$, the Weighted-Variation Perturbation Lemma gives
   $$\|(\mathcal{L}_{\gamma,\xi} - \mathcal{L}_{0,\xi}) g\|_{L^1} \le \Bigl(M_{\varepsilon h} + \tfrac{1}{2} V_{\varepsilon h}\Bigr) C_{BV,\xi} + \text{end\_jump}_{G_R} + \int_{I_\xi \setminus G_R} \varepsilon_{\text{jac}}(\xi)\,|g(\xi)|\,d\xi + 2\nu(G_R).$$
   Splitting $\varepsilon_{\text{jac}} \le \min(\varepsilon_{\text{jac}}, M_{\text{jac}}) + (\varepsilon_{\text{jac}} - M_{\text{jac}})_+$ ($M_{\text{jac}} = 2.5 \times 10^{-4}$), bounding the near-$\Gamma$ excess integral on atomic disjoint sub-intervals of Stage A+B boxes covering $[\xi_{k_{n0}}, \xi_{k_{n1}}] \setminus G_R$ (avoiding coarse-bin smearing near $\Gamma$ while verifying zero gaps!), replacing $\int \min(\varepsilon_{\text{jac}}, M_{\text{jac}}) \rho_\xi$ by $\int \min(\varepsilon_{\text{jac}}, M_{\text{jac}}) \rho_1 + \frac{1}{2} M_{\text{jac}} \|\rho_\xi - \rho_1\|_{L^1}$, and telescoping over $N = k_0 + n$ steps ($k_0 = 43$, $n = 32$) via the coarse-fine contraction $\theta_{32} = 0.1380$ gives
   $$e_{L^1} := \|\rho_\xi - \rho_1\|_{L^1(I_\xi)} \le \frac{K_{\text{cf}}\,\alpha^{k_0}(C_{BV,\xi} + \operatorname{Var}(\rho_1)) + N \delta_{\text{fine},1} + N \delta_{2D,1}^{\text{base}}}{1 - \theta_{32} - \frac{1}{2} N M_{\text{jac}}} \le 0.01221$$
   (with denominator $0.8527 > 0$).

### 6.4 Tight Observable Enclosures ($\phi$ and $\tau$) on All $M_1 = 6{,}000{,}000$ Bins
On every fine bin outside $G_R$, `run.py` initializes $[\tau_{\text{lo}}, \tau_{\text{hi}}]$ and $[\phi_{\text{lo}}, \phi_{\text{hi}}]$ from the Stage A+B and outer box covers, sharpens them by MVT from the $4{,}800$ fiber knots (`L_tau`, `L_phi`), and sharpens $[\phi_{\text{lo}}, \phi_{\text{hi}}]$ further by intersecting with the exact `ye1`-slope derivative enclosure
$$|f_0'(q)| = \frac{w(q)}{w(f_0(q))}\,|f_{0,\xi}'(\xi)| \in \frac{w(q)}{w(f_0(q))}\cdot \frac{|\Delta \hat{f}_0 / \Delta\xi_1|}{1 \mp \varepsilon_{\text{der,rel}}},$$
padded by $\pm \frac{\varepsilon_{\text{jac}}}{1 - \varepsilon_{\text{jac}}}$ to cover all leaves $\gamma \in \mathcal{G}(K_2)$. This reduces the average bin widths to $\mathbb{E}_{v_1}[\phi_{\text{hi}} - \phi_{\text{lo}}] = 0.00011$ and $\mathbb{E}_{v_1}[\tau_{\text{hi}} - \tau_{\text{lo}}] = 0.00016$.

---

## 7. Independent Clipped-Excess Integration and Exact Rational Certification (`[8]`)

Set $\lambda_0 := \frac{\langle v_1, \phi_m \rangle}{\langle v_1, \tau_m \rangle} \approx 0.905632$ and define the shifted observable
$$\psi(p) := \log|f_{\gamma(p)}'(\pi(p))| - \lambda_0\,\tau(p),$$
so that $\lambda_1 - \lambda_0 = \frac{\int \psi\,d\tilde{\nu}}{\int \tau\,d\tilde{\nu}}$. Since $\psi(p)$ and $\tau(p)$ diverge logarithmically as $p \to \Gamma_R$, we clip from above at a threshold $M$:
$$\psi(p) = \min(\psi(p), M) + (\psi(p) - M)_+.$$
- The clipped part $\psi_M := \min(\psi, M)$ is bounded in $[p_{\min}, M]$, so shifting by the midpoint gives half-oscillation $h_{\text{osc}}(M) = \frac{1}{2}(M - p_{\min})$ and
  $$\left|\int \psi_M\,d\tilde{\nu} - \int \psi_M\,d\nu_1\right| \le h_{\text{osc}}(M)\,e_{L^1}.$$
- The nonnegative excess $(\psi - M)_+$ is bounded below by $0$ (giving a tighter lower bound at small $M_{\text{lo}}$!) and bounded above using the certified $L^\infty$ density bound $\|\rho_q\|_\infty \le \rho_{q,\infty} := \|\rho_\xi\|_\infty \cdot \max w$, summing bin-by-bin outside $G_R$ and integrating the analytic logarithmic bound $\int_{-d_{\text{br}}}^{d_{\text{br}}} \bigl((C - M)_+ + A\log(1/|d|)\bigr)\,dd = 2 d_{\text{br}}\bigl((C - M)_+ + A(1 + \log(1/d_{\text{br}}))\bigr)$ across $G_R$.

The exact same independent lower/upper clipping over $M_\tau \in \{1.4, 1.6, 1.8, 2.25\}$ certifies the mean return time
$$\int_{N_R^{\text{thin}}} \tau\,d\tilde{\nu} \in [T_{\text{lo}}, T_{\text{hi}}] = [0.74577,\; 0.75793].$$
Because $l_{\text{lo}}(M) \le \lambda_1 \le l_{\text{hi}}(M)$ holds **independently for every choice of $M$**, we may take the intersection over a finite grid of thresholds:
$$\lambda_1 \in \Bigl[\max_{M} l_{\text{lo}}(M),\; \min_{M'} l_{\text{hi}}(M')\Bigr].$$
The optimal thresholds are $M_{\text{lo}} = 2.5$ (minimizing $h_{\text{osc}} e_{L^1}$ while discarding the nonnegative excess) and $M_{\text{hi}} = 5.25$ (balancing $h_{\text{osc}} e_{L^1}$ against the analytic excess tail), yielding
$$\lambda_1 \in [0.87304,\; 0.96287] \subset [0.8720,\; 0.9640],$$
verified against exact `fractions.Fraction` inequalities (`Fraction(lo_str) <= Fraction(l_lo)` and `Fraction(hi_str) >= Fraction(l_hi)`).

---

## 8. Summary of Certified Constants & Reproduction

| Stage | Quantity | Certified Bound |
|---|---|---|
| `[0]` | Centerline / strip $N_{\text{thin}}$ | $c_{\text{mid}} \ge 0.3368$, $\|c_{\text{mid}}'\| \le 0.5368$, $\|c_{\text{mid}}''\| \le 0.2906$, $\|I_\xi\| \in [10.3362770, 10.3362770]$ |
| `[1]`–`[4]` | Ważewski box $B_0$ & $G_R$ bridge ($d_{\text{br}} = 3\times 10^{-7}$) | $T_{\min} \ge 0.2643$, $\kappa_{\text{ex}} \le 0.0073$, `dev <= 0.00005`, `sl <= 0.00456`, `curv <= 0.8530 < 0.95`, $f'|_{G_R} \ge 73{,}405.5$ |
| `[5A]`–`[5B]` | Stage A+B ($d \in [3\times 10^{-7}, 0.18]$) | `devB <= 0.00030`, `curvB <= 0.6554`, $h_w \le 0.2847$, $\eta_{\text{sl}} \le 5.33 \times 10^{-7}$ |
| `[6-LY]` | Uniform Lasota–Yorke on $BV_0(I_\xi)$ | $\alpha = 0.9186$, $B = 1.4900$, $C_{BV,\xi} \le 18.3016$ |
| `[7A-cone]` | Thin-cone invariance across $N_R^{\text{thin}} \setminus \Gamma_R$ | `outer <= 0.00503`, `StageAB <= 0.00553 < 0.0062` |
| `[7A]` | Coarse-fine mixing ($M_c = 3{,}200$, $M_{\text{med}} = 42{,}000$) | $n = 32$: $\theta_{32} \le 0.1380$ ($n = 34$: $\theta_{34} \le 0.1259$) |
| `[7B]`–`[7C]` | Fine Ulam ($M_1 = 6{,}000{,}000$) & $L^1$ stability | `res <= 2.66e-9`, $\delta_{\text{fine},1} \le 4.74\times 10^{-5}$, $e_{L^1} \le 0.01221$ |
| `[8]` | Mean return time & SRB Lyapunov exponent | $\int \tau\,d\tilde{\nu} \in [0.74577, 0.75793]$, $\lambda_1 \in [0.87304, 0.96287] \subset [0.8720, 0.9640]$ |

### Reproducing the Verification
Run in an isolated Python 3.12 environment (stdlib + core `numpy` only):
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -I run.py
```
Every intermediate assertion is checked at runtime, finishing in $\approx 4$ minutes on 1 CPU and printing `{"interval": ["0.87304", "0.96287"]}` on the final line.
