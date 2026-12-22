# Certified 141-Digit Enclosure of the Limiting Deep-Water Stokes Wave Steepness

This submission proves a rigorous, self-contained, libm-free certified rational enclosure of the extreme (limiting) deep-water Stokes wave steepness $s_{\mathrm{ext}} = H / \lambda$:

$$
s_{\mathrm{ext}} \in \bigl[\,
0.1410634839799360820938227493507086120446731666998310847320453159026337942788969593432843609813161758754329402076912879362561969223844432998726688,\;
0.1410634839799360820938227493507086120446731666998310847320453159026337942788969593432843609813161758754329402076912879362561969223844432998738353\,\bigr]
$$

with certified width **$1.1665 \times 10^{-141}$** (141 matching decimal digits).

## Mathematical Proof Architecture

Every inequality in `run.py` is verified from scratch using outward-rounded interval arithmetic (`mpmath.iv` at 190 decimal digits of precision, exact arbitrary-precision `fractions.Fraction`, exact $B$-bit integer ball arithmetic with rigorous float64 outward error envelopes, and libm-free float64 interval arithmetic for the contraction operator norm). No external data files, floating-point heuristics, or unverified root-finders are used.

### 1. Limiting Nekrasov Integral Operator & Global Uniqueness
Let $\theta^*(t)$ on $[0, \pi]$ be the wave inclination angle of the limiting deep-water Stokes wave of extreme form (with the $120^\circ$ Stokes corner $\theta^*(0) = \pi/6$ and trough $\theta^*(\pi) = 0$). It is a fixed point $\theta^* = T(\theta^*)$ of the limiting Nekrasov operator:

$$
(T\theta)(s) = \frac{1}{3\pi} \int_0^\pi K(s,t)\,\frac{\sin\theta(t)}{I_\theta(t)}\,dt,
\qquad
I_\theta(t) = \int_0^t \sin\theta(u)\,du,
\qquad
K(s,t) = \ln\left|\frac{\sin\bigl(\tfrac{s+t}{2}\bigr)}{\sin\bigl(\tfrac{s-t}{2}\bigr)}\right|.
$$

By Kobayashi (2010), the limiting deep-water Stokes wave is globally unique in the positive cone $\{\theta \in C([0,\pi]) : \theta > 0 \text{ on } (0,\pi),\; \theta(0) = \pi/6,\; \theta(\pi) = 0\}$. Given a certified approximate profile $\theta_0 \in C([0,\pi])$ satisfying $0 < \theta_0(t) < 0.65$ on $(0,\pi)$, $\theta_0(0) = \pi/6$, and $\theta_0(\pi) = 0$, the closed positive ball

$$
B_+(\theta_0, r_f) = \bigl\{\theta \in C([0,\pi]) : \|\theta - \theta_0\|_\infty \le r_f,\; \theta(t) \ge 0 \text{ on } [0,\pi]\bigr\}
$$

is a nonempty complete metric space. Because $K(s,t) \ge 0$ and $\sin\theta(t) \ge 0$ (not identically zero since $\theta_0(0) = \pi/6 \gg r_f$) for every $\theta \in B_+(\theta_0, r_f)$, $T$ automatically maps $B_+(\theta_0, r_f)$ into nonnegative functions. Once we verify the residual bound $\|T(\theta_0) - \theta_0\|_\infty \le \delta$ and uniform contraction $\|DT(\theta)\|_{\infty \to \infty} \le q_{\mathrm{ball}} < 1$ on $B_+(\theta_0, r_f)$ with $\delta / (1 - q_{\mathrm{ball}}) \le r_f$, Banach's Fixed Point Theorem yields a unique fixed point $\theta^* \in B_+(\theta_0, r_f)$ (strictly positive on $(0,\pi)$), which by Kobayashi (2010) is the unique limiting Stokes wave, with certified uniform error

$$
\|\theta^* - \theta_0\|_\infty \le r_* = \frac{\delta}{1 - q_{\mathrm{ball}}}.
$$

### 2. Exact Dyadic Conjugate-Harmonic Profile $\theta_0(t)$
The embedded certificate defines an exact dyadic rational conjugate-harmonic profile:

$$
\theta_0(t) = \frac{\pi}{6} - \frac{t}{6}
+ \sum_{k=1}^{404} g_k \bigl(2\sin\tfrac{t}{2}\bigr)^{\alpha_k}\sin\!\Bigl(\alpha_k\frac{\pi - t}{2}\Bigr)
+ \sum_{j=1}^{1000} c_j \frac{r_j \sin t}{\delta_j^2 + 4 r_j \sin^2(t/2)}
+ \sum_{n=1}^{460} a_n \sin(nt),
$$

where:
- **IVT-certified Grant roots:** The first $R = 7$ positive roots $\mu_1 < \dots < \mu_7$ of $\sin(\frac{\pi}{2}\mu) = \sqrt{3}(\mu + 1)\cos(\frac{\pi}{2}\mu)$ are strictly enclosed via verified Intermediate Value Theorem sign changes in `mpmath.iv`. The $K = 404$ Grant exponents are all combinations $\alpha_k = \sum_{r=1}^7 m_r \mu_r + n \le 13$ ($\sum m_r \ge 1$).
- **Exact dyadic poles and slope cancellation:** Each pole offset $\delta_j = r_j - 1 \in [10^{-14.5}, 10^{0.1}]$ is an exact 20-bit dyadic rational; $c_j$ is stored with exact pre-scaling $2^{\mathrm{sh}_j}$ ($\mathrm{sh}_j = \max(0, -2 e_{2,j} - 38)$) so every pole denominator stays $\ge 0.25$ in $B_{\mathrm{work}} = 585$-bit integer ball arithmetic. The first sine coefficient $a_1$ is recomputed in exact `fractions.Fraction` arithmetic so that $\theta_0'(0) = 0$ holds identically in $\mathbb{Q}$.
- **Exact Hilbert transform:** Because every term in $\theta_0$ has a closed-form harmonic conjugate $\phi_0(t) = \frac{1}{\pi}\mathrm{p.v.}\!\int_0^\pi \theta_0'(u) \cot\frac{u-t}{2}\,du$, the Nekrasov residual satisfies the exact representation

$$
(T\theta_0)(s) - \theta_0(s) = \frac{1}{\pi}\int_0^\pi K(s,t)\,\rho_0(t)\,dt,
\qquad
\rho_0(t) = \frac{1}{3t}\!\left(\frac{\sin\theta_0(t) - J_0(t)}{J_0(t)} + 1 - \frac{t}{2}\cot\frac{t}{2}\right) - \phi_0(t),
$$

with $J_0(t) = I_0(t)/t$.

### 3. Near-Crest Analytic Cap on $(0, t_{\min}]$
For $x_{\max} = 36.0$ ($t_{\min} = 4\arctan(e^{-36}) \approx 9.278 \times 10^{-16}$), `verify_crest_cap` performs exact generalized power series arithmetic in `mpmath.iv` over all $418$ exponents $\sum m_r \mu_r + n \le 13$ with rigorous remainder propagation. Using exact Bernoulli numbers (in `Fraction`) for $1 - \frac{t}{2}\cot\frac{t}{2}$, verified pole geometric tails, and the exact kernel weight bounds $\frac{1}{\pi}\int_0^{t_{\min}} K(s,t) t^{\alpha - 1}\,dt \le 0.562\,t_{\min}^\alpha$ ($\alpha \ge 1$) and $\le 3.0\,t_{\min}^\alpha$ ($\alpha < 1$), it certifies:
- $\delta_{\mathrm{crest}} \le 5.550 \times 10^{-149}$,
- tight interval enclosures of $I_0(t_{\min})$ and $\int_0^{t_{\min}} \ln(I_0(t)/t)\,dt$, and
- $0 < \theta_0(t) < 0.65$ and $I_0(t)/t \ge c_{I,\mathrm{crest}}$ on $(0, t_{\min}]$.

### 4. Main Domain $[t_{\min}, \pi]$ via Two-Ellipse Bootstrap Bernstein–Chebyshev Panels
Under the conformal crest-resolving coordinate $x = -\ln\tan(t/4) \in [0, 36]$, both $\theta_0$ and $\phi_0$ are holomorphic on the uniform horizontal strip $|\operatorname{Im} x| < \pi/2$. The interval $[0, 36]$ is partitioned into 36 Chebyshev panels ($12{,}265$ total nodes). On every panel:
1. **Libm-free outer-ellipse bounds:** `bound_theta_phi_on_ellipse_iv` rigorously bounds $|\theta_0|$ and $|\phi_0|$ on $E_{\rho_2}$ purely in real `mpmath.iv` via elementary triangle and Law-of-Cosines identities (zero complex interval arithmetic).
2. **Exact $B$-bit integer ball node evaluation:** `eval_theta_phi_iv` evaluates all $404$ Grant terms (parent-tree factored), $1000$ poles (pre-scaled integer arithmetic with vectorized outward float64 error envelopes), and $460$ sines (Clenshaw recurrence with certified impulse-response error envelope) at every Chebyshev node.
3. **Two-Ellipse Bootstrap:** Truncated-degree Bernstein bootstrapping from $E_{\rho_2} \to E_{\rho_1} \to E_{\rho_0}$ rigorously certifies $\operatorname{Re}(I_0(t(z))/t(z)) \ge J_{\mathrm{lo}} > 0.02$ on $E_{\rho_0}$, bounds $M_{\rho_0}$ and $M_{\ln J_0}$, and encloses $\|\rho_0\|_{L^\infty}$ (via Chebyshev $\ell^1$ + Bernstein truncation tail) and $\int \ln(I_0/t)\,dt$ (via Clenshaw–Curtis + Bernstein tail).
4. **Positivity & monotonicity:** Certifies $0 < \theta_0(t) < 0.65$ on every sub-bin (including strict monotonicity $\theta_0'(u) < -10^{-4}$ on the trough panel reaching $\theta_0(\pi) = 0$), yielding $\delta_{\mathrm{small}} \le 3.627 \times 10^{-143}$, $\rho_{\mathrm{main}} \le 3.383 \times 10^{-143}$, and total residual $\delta \le 8.9410 \times 10^{-143}$.

### 5. Direct Libm-Free Contraction Proof & Steepness Propagation
Downcasting the verified panel enclosures to outward-rounded IEEE-754 float64 bins, `verify_contraction_direct` bounds $\|DT(\theta_0)\|_{\infty \to \infty}$ across Regime 1 ($s \in (0, 0.005]$) and Regime 2 ($s \in [0.005, \pi]$) using libm-free polynomial-plus-remainder float64 interval `sin` and `log`:
- $q_0 \le 0.905671$ (Regime 1: $0.905671$, Regime 2: $0.896680$),
- perturbation over $B_+(\theta_0, r_f)$ gives $q_{\mathrm{ball}} \le 0.905671 < 1$,
- Banach fixed-point radius $r_* = \delta / (1 - q_{\mathrm{ball}}) \le 9.4786 \times 10^{-142}$.

Finally, $r_*$ is propagated in `mpmath.iv` into the exact Nekrasov steepness identity (Formula B):

$$
s_{\mathrm{ext}} = \frac{3}{4\pi}\,I_{\theta^*}(\pi)^{2/3} \exp\!\left(\frac{1}{3\pi}\int_0^\pi \ln I_{\theta^*}(t)\,dt\right),
$$

and outwardly rounded to 145 decimal digits to produce the certified interval in `claim.json`.

## Reproducibility
Run directly with standard Python 3.12 (`numpy`, `mpmath`):

```bash
python3 -I run.py
```

Verified inside the exact CI sandbox (`physics-sandbox-amd64`, `--cpus 1 --memory 2g --network none --read-only`), exiting with status `0` well within the 600 s limit and reproducing the exact interval in `claim.json`.
