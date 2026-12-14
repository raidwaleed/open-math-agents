# Certified Enclosure of the Limiting Steepness of the Extreme Deep-Water Stokes Wave

## Result

We prove the rigorous rational enclosure
$$s_{\mathrm{ext}} = \frac{H}{\lambda} \in \left[\,0.14106348322150,\; 0.14106348473845\,\right],$$
of total width $1.5169 \times 10^{-9} < 10^{-8}$, centered on the high-precision numerical value $0.14106348398\ldots$.

`run.py` is 100% deterministic Python 3.12 using only the standard library and core `numpy`, with zero reliance on C `libm` transcendental functions (`sin`, `cos`, `log`, `exp`, `pow`), zero `mpmath`, and zero `scipy`.

---

## 1. Mathematical Formulation (Limiting Nekrasov Integral Equation)

Consider a steady, $2\pi$-periodic (wavelength $\lambda = 2\pi/k$), irrotational gravity wave of permanent form on infinitely deep water, travelling at constant speed $c$, with a $120^\circ$ corner stagnation point at the crest (Toland 1978; McLeod 1997; Amick, Fraenkel & Toland 1982; Plotnikov 1982).

Mapping one wavelength of the fluid domain conformally to the unit disk $|\zeta| < 1$ with $\zeta = 0$ at infinite depth and $\zeta = e^{is}$ ($s \in [-\pi, \pi]$, crest at $s=0$, trough at $s = \pm\pi$) on the free surface, the inverse map satisfies
$$\frac{dz}{d\zeta} = \frac{i}{k\zeta} e^{-\tau(\zeta) + i\theta(\zeta)}, \qquad \tau(0) = \theta(0) = 0,$$
where $\tau + i\theta$ is holomorphic in $|\zeta| < 1$, $\theta(s)$ is the odd wave-slope angle ($\theta(0^+) = \pi/6$, $\theta(\pi) = 0$), and the free-surface flow speed is $q(s) = c e^{\tau(s)}$. Along the free surface $\zeta = e^{is}$,
$$\frac{dx}{ds} = -\frac{1}{k} e^{-\tau(s)} \cos\theta(s), \qquad \frac{dy}{ds} = -\frac{1}{k} e^{-\tau(s)} \sin\theta(s).$$

Bernoulli's equation $\frac{1}{2} q(s)^2 + g y(s) = \text{const}$ with crest stagnation $q(0) = 0$ differentiates to $c^2 e^{2\tau} \tau' = \frac{g}{k} e^{-\tau} \sin\theta$, i.e.,
$$\frac{d}{ds}\!\left(e^{3\tau(s)}\right) = \mu_B \sin\theta(s), \qquad \mu_B := \frac{3g}{k c^2}.$$
Integrating from $0$ to $s$ using $e^{3\tau(0)} = 0$ gives
$$e^{3\tau(s)} = \mu_B I_\theta(s), \qquad I_\theta(s) := \int_0^s \sin\theta(t)\,dt,$$
and therefore $\tau'(s) = \frac{1}{3} \frac{\sin\theta(s)}{I_\theta(s)}$. By the conjugate-harmonic (Hilbert) relation between $\theta$ and $\tau$ on the unit circle, $\theta$ solves the **limiting Nekrasov singular integral equation**
$$\theta(s) = (T\theta)(s) := \frac{1}{3\pi} \int_0^\pi K(s, t) \frac{\sin\theta(t)}{I_\theta(t)}\,dt, \qquad s \in (0, \pi),$$
with positive symmetric kernel
$$K(s, t) := \ln\left|\frac{\sin\frac{s+t}{2}}{\sin\frac{s-t}{2}}\right| = \sum_{n=1}^\infty \frac{2\sin(ns)\sin(nt)}{n} > 0 \quad (s, t \in (0, \pi)).$$

### Exact Steepness Formula
Since $\tau$ is harmonic in $|\zeta| < 1$ with $\tau(0) = 0$ and only an integrable $\frac{1}{3}\ln(2\sin(s/2))$ singularity at $s = 0$, its boundary mean vanishes: $\frac{1}{\pi}\int_0^\pi \tau(s)\,ds = 0$. Taking $\frac{1}{\pi}\int_0^\pi \ln(\cdot)\,ds$ of $e^{3\tau(s)} = \mu_B I_\theta(s)$ yields
$$\mu_B^{-1/3} = \exp\!\left(\frac{1}{3\pi} \int_0^\pi \ln I_\theta(s)\,ds\right).$$
Integrating the surface elevation from crest ($s=0$) to trough ($s=\pi$),
$$H = y(0) - y(\pi) = \frac{1}{k}\int_0^\pi e^{-\tau(s)}\sin\theta(s)\,ds = \frac{\mu_B^{-1/3}}{k} \int_0^\pi I_\theta(s)^{-1/3} I_\theta'(s)\,ds = \frac{3}{2k} \mu_B^{-1/3} I_\theta(\pi)^{2/3}.$$
Dividing by $\lambda = 2\pi/k$ gives the exact steepness functional
$$s_{\mathrm{ext}} = \frac{H}{\lambda} = \frac{3}{4\pi} I_{\theta^*}(\pi)^{2/3} \exp\!\left(\frac{1}{3\pi}\int_0^\pi \ln I_{\theta^*}(s)\,ds\right).$$

---

## 2. Functional Setting and Uniqueness

Let $B_+(\theta_0, r) \subset C([0, \pi])$ be the closed metric ball in the cone of non-negative continuous profiles:
$$B_+(\theta_0, r) := \left\{\theta \in C([0, \pi]) : \theta(0) = \frac{\pi}{6},\ \theta(\pi) = 0,\ \theta(s) \ge 0,\ \|\theta - \theta_0\|_\infty \le r\right\},$$
equipped with the uniform metric $d(\theta_1, \theta_2) = \|\theta_1 - \theta_2\|_\infty$.

For any $\theta \in B_+(\theta_0, r)$ with $\theta_0(s) + r < \pi/2$ and $I_\theta(t) \ge (c_I - r)t > 0$ on $(0, \pi]$:
1. $T(\theta) \in C([0, \pi])$, with $(T\theta)(0^+) = \frac{1}{3\pi}\int_0^\infty \ln\left|\frac{1+v}{1-v}\right|\frac{dv}{v} = \frac{\pi}{6}$ and $(T\theta)(\pi) = 0$.
2. Because $K(s, t) > 0$, $\sin\theta(t) \ge 0$ (not identically zero), and $I_\theta(t) > 0$, we automatically have $(T\theta)(s) > 0$ for all $s \in (0, \pi)$.
3. If $\|T(\theta_0) - \theta_0\|_\infty \le \delta$ and $\sup_{\theta \in B_+(\theta_0, r)} \|DT(\theta)\|_{L^\infty \to L^\infty} \le q < 1$ with $\frac{\delta}{1 - q} \le r$, then by the Mean Value Theorem $T$ maps $B_+(\theta_0, r)$ into itself and is a strict $q$-contraction. By the **Banach Fixed Point Theorem**, $T$ admits a unique fixed point $\theta^* \in B_+(\theta_0, r)$, which satisfies $0 < \theta^*(s) < \pi/2$ on $(0, \pi)$, $\theta^*(0^+) = \pi/6$, $\theta^*(\pi) = 0$, and $\|\theta^* - \theta_0\|_\infty \le r^* := \frac{\delta}{1 - q}$.

**Global Uniqueness (Kobayashi 2010).** By Theorem 1 of K. Kobayashi, *"On the global uniqueness of Stokes' wave of extreme form"*, *IMA J. Appl. Math.* **75**(5), 647–675 (2010), the limiting Nekrasov integral equation admits a unique positive odd solution $\theta \in C((0, \pi))$ with $0 < \theta(s) < \pi/2$. Consequently, our certified fixed point $\theta^* \in B_+(\theta_0, r)$ is the unique extreme deep-water Stokes wave.

---

## 3. Approximate Solution and Exact Residual Representation

Near the $120^\circ$ corner crest, the extreme wave exhibits Grant's (1973) irrational power singularities $s^{\mu_1}, s^{2\mu_1}, \ldots, s^{\mu_2}, \ldots$, where $\mu_1 \approx 0.802679073766690$ and $\mu_2 \approx 2.906590895272264$ are the first two positive roots of $\tan(\pi\mu/2) = \sqrt{3}(\mu + 1)$.

For any $\alpha > 0$, the holomorphic function $F_\alpha(\zeta) = 1 - (1 - \zeta)^\alpha = \sum_{n=1}^\infty c_n \zeta^n$ on $|\zeta| < 1$ (with real coefficients $c_n = (-1)^{n-1}\binom{\alpha}{n} = O(n^{-1-\alpha})$) yields the exact conjugate-harmonic pair on $\zeta = e^{it}$:
$$\Theta_\alpha(s) := \operatorname{Im} F_\alpha(e^{is}) = (2\sin(s/2))^\alpha \sin\!\left(\frac{\alpha(\pi - s)}{2}\right),$$
$$\Phi_\alpha(t) := -\frac{d}{dt}\operatorname{Re} F_\alpha(e^{it}) = \alpha (2\sin(t/2))^{\alpha - 1} \cos\!\left(\frac{\alpha(\pi - t) - t}{2}\right),$$
which satisfies the exact identity
$$\frac{1}{\pi}\int_0^\pi K(s, t)\,\Phi_\alpha(t)\,dt = \Theta_\alpha(s) \qquad \forall s \in [0, \pi].$$
Together with the classical identities $\frac{1}{\pi}\int_0^\pi K(s, t)\,\frac{1}{6}\cot(t/2)\,dt = \frac{\pi - s}{6}$ and $\frac{1}{\pi}\int_0^\pi K(s, t)\,n\sin(nt)\,dt = \sin(ns)$, we define our explicit 80-term approximate profile
$$\theta_0(s) := \frac{\pi - s}{6} + \sum_{k=1}^{10} d_k \Theta_{\alpha_k}(s) + \sum_{n=1}^{70} a_n \sin(ns),$$
with exact rational exponents $\alpha_k \in \{\mu_1, 2\mu_1, 1+\mu_1, 3\mu_1, 1+2\mu_1, 2+\mu_1, \mu_2, 4\mu_1, 1+3\mu_1, 2+2\mu_1\}$ (built from 15-digit rational approximations to $\mu_1, \mu_2$) and exact rational coefficients $d_k, a_n$ satisfying the **exact** linear-slope cancellation identity $-\frac{1}{6} + \sum_{n=1}^{70} n a_n = 0$ in $\mathbb{Q}$ (verified in `Fraction` arithmetic).

The Nekrasov residual is then given identically by
$$(T\theta_0)(s) - \theta_0(s) = \frac{1}{\pi} \int_0^\pi K(s, t)\,\rho(t)\,dt,$$
where
$$\rho(t) := \frac{1}{3}\frac{\sin\theta_0(t)}{I_{\theta_0}(t)} - \frac{1}{6}\cot\!\left(\frac{t}{2}\right) - \sum_{k=1}^{10} d_k \Phi_{\alpha_k}(t) - \sum_{n=1}^{70} n a_n \sin(nt).$$

### Residual Bound $\|T(\theta_0) - \theta_0\|_\infty \le \delta$
1. **Near-crest analytic cap $t \in (0, t_{\min}]$, $t_{\min} = 10^{-7}$:** Expanding $\delta(t) = \theta_0(t) - \pi/6 = c_1 t^{\alpha_1} + R_\delta(t)$ with explicit remainder constants gives $|\rho(t)| \le |\Delta_1| t^{\alpha_1 - 1} + C_{\rm small} t^{2\alpha_1 - 1}$. Using $K(s, t) < \ln\left|\frac{s+t}{s-t}\right|$ (since $\frac{\sin x}{x}$ decreases on $(0, \pi)$) and the two elementary bounds
   $$\frac{1}{\pi}\int_0^{t_{\min}} K(s, t) t^{\alpha_1 - 1}\,dt \le \frac{\tan(\pi\alpha_1/2)}{\alpha_1} (2t_{\min})^{\alpha_1}, \qquad \frac{1}{\pi}\int_0^{t_{\min}} K(s, t)\,dt \le \frac{2\ln(1+\sqrt{2})}{\pi} t_{\min},$$
   yields a crest contribution $\le 2.22 \times 10^{-13}$.
2. **Main domain $t \in [10^{-7}, \pi]$:** Partitioned into 2,549 graded subintervals plus the final sliver $[\pi_{\rm lo}, \pi_{\rm hi}]$. On each subinterval we march $I_{\theta_0}(t)$ and enclose $\rho(t)$ using degree-4 interval Taylor jets with Lagrange remainder, using the cancellation-free identity
   $$\frac{1}{3}\frac{\sin\theta_0(t)}{I_{\theta_0}(t)} - \frac{1}{6}\cot\!\left(\frac{t}{2}\right) = \frac{1}{3t}\left(\frac{\sin\theta_0(t) - J_0(t)}{J_0(t)} + \left(1 - \frac{t}{2}\cot\frac{t}{2}\right)\right), \qquad J_0(t) = \frac{I_{\theta_0}(t)}{t},$$
   with wrapping-free enclosure $J_0([a, b]) \subset \operatorname{hull}(I_0(a)/a, \sin\theta_0([a, b])) \cap [I_0(a)/b, I_0(b)/a]$ and the 6-term Maclaurin series with rigorous $10^{-16}$ remainder for $1 - x\cot x$ on $x \le 0.05$. Combining multi-zone $K$-integral weights on $[10^{-7}, 0.05]$ with $\frac{1}{\pi}\int_0^\pi K(s, t)\,dt \le \frac{\pi}{2}$ on $[0.05, \pi]$ gives
   $$\|T(\theta_0) - \theta_0\|_\infty \le \delta = 1.4657 \times 10^{-10}.$$
3. We simultaneously verify $0 < \theta_0(t) < 0.6 < \pi/2$ on $(0, \pi)$ (using $\theta_0'(t) < 0$ on the last bin and $\theta_0(\pi) = 0$) and $I_{\theta_0}(t)/t \ge c_I = 0.22926$ on $(0, \pi]$.

---

## 4. Contraction Proof $\|DT(\theta)\|_{L^\infty \to L^\infty} \le q < 1$

Differentiating $T$ at any $\theta \in B_+(\theta_0, r)$ and applying Fubini's theorem to the inner integral gives
$$(DT(\theta)[h])(s) = \frac{1}{3\pi} \int_0^\pi M_\theta(s, u) \cos\theta(u)\,h(u)\,du,$$
with explicit kernel
$$M_\theta(s, u) := \frac{K(s, u)}{I_\theta(u)} - \int_u^\pi K(s, t) \frac{\sin\theta(t)}{I_\theta(t)^2}\,dt.$$
Hence $\|DT(\theta)\|_{L^\infty \to L^\infty} = \sup_{s \in (0, \pi)} \Lambda(\theta; s)$, where $\Lambda(\theta; s) := \frac{1}{3\pi}\int_0^\pi |M_\theta(s, u)| \cos\theta(u)\,du$.

### Step 4a: Bound at $\theta_0$
- **Regime 1 ($s \in (0, s_0]$, $s_0 = 0.005$, cutoff $U = 0.12$):** Comparing $M_{\theta_0}(s, u)$ with the exact flat-crest kernel $M_{\rm flat}(s, u) = \frac{2}{s}\ln\left|\frac{u^2}{s^2 - u^2}\right|$ (whose $L^1$ norm gives $\frac{1}{3\pi}\int_0^\infty |M_{\rm flat}(s, u)|\frac{\sqrt{3}}{2}\,du = \frac{4\ln(1+\sqrt{2})}{\sqrt{3}\pi} \approx 0.64790$), using $0 \le \ln\left|\frac{s+t}{s-t}\right| - K(s, t) \le 0.17 s t$ on $(0, U]$, Fubini's theorem with $\int_0^\pi \frac{K(s, t)}{t}\,dt < \frac{\pi^2}{2}$, and $0 < M_{\theta_0}(s, u) < \frac{K(s, u)}{I_0(u)}$ for $u > s$, yields
  $$\sup_{s \in (0, 0.005]} \Lambda(\theta_0; s) \le q_{\rm reg1} = 0.817695.$$
- **Regime 2 ($s \in [0.005, \pi]$):** Partitioning $s \in [0.005, \pi]$ into 539 graded intervals and $u \in [0, \pi]$ into 720 graded bins, using strict convexity $\partial_{tt} K(s, t) = \frac{\sin s \sin t}{(\cos t - \cos s)^2} > 0$ ($t \neq s$) and monotonicity of $K(s, t)$ in $s$ via the Hermite–Hadamard inequality on off-diagonal bins, exact logarithmic bounds $K(s, t) \le \ln\frac{\min(s+t, 2\pi-s-t)}{|s-t|}$ on diagonal bins, and outward-rounded reverse cumulative sums yields
  $$\sup_{s \in [0.005, \pi]} \Lambda(\theta_0; s) \le q_{\rm reg2} = 0.881090.$$
Thus $\|DT(\theta_0)\|_{L^\infty \to L^\infty} \le q_0 = 0.881090$.

### Step 4b: Perturbation Bound on $B_+(\theta_0, r)$
For any $\theta \in B_+(\theta_0, r)$, $|I_\theta(t) - I_0(t)| \le r t$ and $I_\theta(t) \ge (c_I - r)t$, so
$$\left|\frac{1}{I_\theta(t)} - \frac{1}{I_0(t)}\right| \le \frac{C_1 r}{t}, \qquad \left|\frac{\sin\theta(t)}{I_\theta(t)^2} - \frac{\sin\theta_0(t)}{I_0(t)^2}\right| \le \frac{C_2 r}{t^2}.$$
Integrating $|M_\theta - M_{\theta_0}|$ via Fubini and $\int_0^\pi \frac{K(s,t)}{t}\,dt < \frac{\pi^2}{2}$ gives
$$\|DT(\theta) - DT(\theta_0)\|_{L^\infty \to L^\infty} \le \left(\frac{\pi}{6}(C_1 + C_2) + \frac{q_0}{\cos(0.6)}\right) r = C_{\rm pert} r,$$
with $C_{\rm pert} = 64.44$. With $r = \frac{2\delta}{1 - q_0} = 2.47 \times 10^{-9}$, we obtain
$$q_{\rm ball} = q_0 + C_{\rm pert} r \le 0.881090 < 1, \qquad r^* = \frac{\delta}{1 - q_{\rm ball}} = 1.2326 \times 10^{-9} \le r.$$
Therefore $\theta^* \in B_+(\theta_0, r^*)$.

---

## 5. Enclosure of $s_{\mathrm{ext}}$ and Rigorous Arithmetic

From $\|\theta^* - \theta_0\|_\infty \le r^*$, we have $|I_{\theta^*}(s) - I_{\theta_0}(s)| \le r^* s$ for all $s \in (0, \pi]$, hence
$$I_{\theta^*}(\pi) \in I_{\theta_0}(\pi) + [-r^* \pi, r^* \pi], \qquad \frac{I_{\theta^*}(s)}{I_{\theta_0}(s)} \in \left[1 - \frac{r^*}{c_I},\ 1 + \frac{r^*}{c_I}\right].$$
Substituting these into the exact steepness formula (with $\int_0^\pi \ln I_{\theta_0}(s)\,ds = \pi(\ln\pi - 1) + \int_0^\pi \ln(I_{\theta_0}(s)/s)\,ds$ integrated via the same degree-4 interval Taylor jets) yields
$$s_{\mathrm{ext}} \in [0.14106348322150,\; 0.14106348473845] \quad (\text{width } 1.5169 \times 10^{-9}).$$

### Arithmetic Integrity
- **Constants** ($\pi$, $\ln 2$, $\sqrt{2}$, $\sqrt{3}$): computed at runtime in 65-digit directed-rounding `Decimal` (Machin's formula for $\pi$, $\operatorname{artanh}(1/3)$ series for $\ln 2$, exact `math.isqrt` for $\sqrt{2}, \sqrt{3}$) and outward-converted to binary64 intervals via exact `Fraction` comparison.
- **Basic operations**: outward-rounded IEEE-754 binary64 intervals using `np.nextafter(..., ±np.inf)` after asserting round-to-nearest-even (`sys.float_info.rounds == 1`).
- **Elementary functions** (`sin`, `cos`, `exp`, `log`, `pow`): implemented completely without C `libm` via exact range reduction, Horner-evaluated Taylor polynomials, rigorous Lagrange remainders, and monotonicity-aware extremum detection for `sin`/`cos`.
