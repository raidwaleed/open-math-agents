# Certified Enclosure of the Sherrington–Kirkpatrick Ground-State Energy Density (Parisi Constant)

## 1. Certified Result

We prove the rigorous, two-sided rational enclosure
$$
0.762422 \;\le\; P_* \;\le\; 0.763174
$$
for the Sherrington–Kirkpatrick (SK) ground-state energy density (the Parisi constant)
$$
P_* \;=\; \lim_{N \to \infty} \frac{1}{N} \mathbb{E}\!\left[\max_{\sigma \in \{\pm 1\}^N} H_N(\sigma)\right], \qquad H_N(\sigma) \;=\; \frac{1}{\sqrt{N}} \sum_{1 \le i < j \le N} g_{ij}\,\sigma_i \sigma_j,
$$
where $\{g_{ij}\}_{1 \le i < j \le N}$ are i.i.d. standard Gaussian $\mathcal{N}(0, 1)$ random variables (covariance function $\xi(t) = t^2/2$).

| Quantity | Certified Bound | Details |
| :--- | :--- | :--- |
| $F(10)/10$ | $\le 0.763409529$ | 10-step rational measure $\mu_1$, $M=2000$ |
| $F(20)/20$ | $\in [0.762915814,\; 0.763201404]$ | $\varepsilon$-shifted 10-step measure $\mu_0$ ($\varepsilon = 3.2 \times 10^{-4}$), $M=2200$, $3\times$ fine last step |
| $F(50)/50$ | $\le 0.763173837$ | 14-step rational measure $\mu_3$, $M=2500$ |
| Raw exact $P_*$ | $\in [0.762422099,\; 0.763173837]$ | Two-temperature sandwich $(F(20) - F(10))/10 \le P_* \le F(50)/50$ |
| **Claimed interval** | **`["0.762422", "0.763174"]`** | **Width $= 0.000752 < 10^{-3}$** (known value $P_* \approx 0.7631667265$) |

The verification script [`run.py`](./run.py) uses only Python 3.12 stdlib and core `numpy`, contains **zero libm trust** (every transcendental call is replaced by a self-contained outward-rounded binary64 interval routine verified from exact 60-digit `Decimal` constants), passes all startup algebraic and analytical self-tests, and runs in ~64s user CPU time (~215 MB peak RSS) on a single thread.

---

## 2. Two-Temperature Gibbs Sandwich (Lemma 1)

Define the finite-temperature free energy density at inverse temperature $\beta > 0$:
$$
F_N(\beta) \;=\; \frac{1}{N} \mathbb{E}\ln Z_N(\beta), \qquad Z_N(\beta) \;=\; \sum_{\sigma \in \{\pm 1\}^N} e^{\beta H_N(\sigma)}, \qquad F(\beta) \;=\; \lim_{N \to \infty} F_N(\beta).
$$

**Lemma 1 (Two-Temperature Gibbs Sandwich).** *For every $0 < \beta_1 < \beta_2$ and every $\beta_3 > 0$,*
$$
\frac{F(\beta_2) - F(\beta_1)}{\beta_2 - \beta_1} \;\le\; P_* \;\le\; \frac{F(\beta_3)}{\beta_3}.
$$

*Proof.* For every finite $N$ and realization of $g$:
1. **Upper bound:** Since every term in $Z_N(\beta_3)$ is strictly positive,
   $$
   e^{\beta_3 \max_\sigma H_N(\sigma)} \;\le\; \sum_{\sigma \in \{\pm 1\}^N} e^{\beta_3 H_N(\sigma)} \;=\; Z_N(\beta_3).
   $$
   Taking $\frac{1}{N\beta_3}\mathbb{E}\ln(\cdot)$ and letting $N \to \infty$ gives $P_* \le F(\beta_3)/\beta_3$.
2. **Lower bound:** Differentiating $F_N(\beta)$ gives
   $$
   F_N'(\beta) \;=\; \frac{1}{N} \mathbb{E}\!\left[\frac{\sum_\sigma H_N(\sigma)\,e^{\beta H_N(\sigma)}}{Z_N(\beta)}\right] \;\le\; \frac{1}{N} \mathbb{E}\!\left[\max_\sigma H_N(\sigma)\right].
   $$
   Integrating over $\beta \in [\beta_1, \beta_2]$ yields
   $$
   \frac{F_N(\beta_2) - F_N(\beta_1)}{\beta_2 - \beta_1} \;=\; \frac{1}{\beta_2 - \beta_1} \int_{\beta_1}^{\beta_2} F_N'(\beta)\,d\beta \;\le\; \frac{1}{N}\mathbb{E}\!\left[\max_\sigma H_N(\sigma)\right].
   $$
   Letting $N \to \infty$ gives $(F(\beta_2) - F(\beta_1))/(\beta_2 - \beta_1) \le P_*$. $\square$

**Why finite temperature?** A direct zero-temperature Auffinger–Chen lower bound from any bounded step functional order parameter $\gamma_0 \in L^\infty[0, 1)$ is impossible: at $T=0$, $\Psi(1, y) = |y|$ has a Dirac-delta second derivative at $0$, forcing $1 - h(s) \asymp \sqrt{1-s} \gg 1-s$ as $s \to 1^-$ and $\inf_{\gamma_1} \int_0^1 (\gamma_1 - \gamma_0)(h - s)\,ds = -\infty$. At finite $\beta$, $\Psi(1, y) = \beta^{-1}\ln(2\cosh(\beta y))$ is smooth with $\partial_{yy}\Psi(1, y) \le \beta$, and the asymptotic expansion $F(\beta) = \beta P_* + C/\beta^2 + O(\beta^{-3})$ ($C \approx 0.225$) makes the two-temperature gap at $(\beta_1, \beta_2) = (10, 20)$ only $\approx 1.69 \times 10^{-4}$ while keeping the error amplification factor $\beta_2 / (\beta_2 - \beta_1) = 2$ minimal. At $\beta_3 = 50$, the upper-bound gap $F(50)/50 - P_*$ is only $\approx 7 \times 10^{-6}$.

---

## 3. Finite-Temperature Parisi Formula & Auffinger–Chen Lower Bound (Theorem 2)

By the Guerra–Talagrand theorem (Guerra 2003; Talagrand 2006), for $\beta > 0$ and the covariance $\xi(t) = t^2/2$:
$$
F(\beta) \;=\; \inf_{\mu \in \mathcal{M}([0, 1])} \mathcal{P}_\beta(\mu),
$$
where $\mathcal{M}([0, 1])$ is the set of Borel probability measures on $[0, 1]$ with cumulative distribution function $\alpha_\mu(t) = \mu([0, t]) \in [0, 1]$. Rescaling $\Psi(t, y) = \beta^{-1}\Phi(t, \beta y)$ and $\gamma(t) = \beta \alpha_\mu(t) \in [0, \beta]$, the Parisi PDE becomes
$$
\partial_t \Psi(t, y) + \frac{1}{2}\!\left(\partial_{yy}\Psi(t, y) + \gamma(t)\,(\partial_y \Psi(t, y))^2\right) \;=\; 0, \qquad \Psi(1, y) \;=\; \frac{1}{\beta}\ln(2\cosh(\beta y)),
$$
and the rescaled Parisi functional is
$$
\frac{\mathcal{P}_\beta(\mu)}{\beta} \;=\; \Psi_\gamma(0, 0) \;-\; \frac{1}{2}\int_0^1 t\,\gamma(t)\,dt.
$$
As a sanity check at the annealed measure $\mu = \delta_0$ ($\gamma \equiv \beta$), $e^{\beta \Psi(t, y)}$ satisfies the backward heat equation with terminal condition $2\cosh(\beta y)$, so $\Psi(t, y) = \beta^{-1}\ln(2\cosh(\beta y)) + \frac{\beta}{2}(1 - t)$ and $\mathcal{P}_\beta(\delta_0)/\beta = \beta^{-1}\ln 2 + \frac{\beta}{2} - \frac{\beta}{4} = \beta^{-1}\ln 2 + \frac{\beta}{4}$, matching $\lim_{N\to\infty}(\beta N)^{-1}\ln\mathbb{E}[Z_N(\beta)]$ since $\mathrm{Var}(H_N(\sigma)) = \frac{1}{N}\binom{N}{2} \sim \frac{N}{2}$.

### Exact Closed-Form Terminal Reduction on $[q_k, 1]$

Choose any step function $\gamma_0:[0, 1] \to [0, \beta]$ supported on $[0, q_k]$ ($0 = q_0 < q_1 < \dots < q_k < 1$):
$$
\gamma_0(t) \;=\; m_j \quad\text{on } [q_j, q_{j+1}) \quad (0 < m_0 \le m_1 \le \dots \le m_{k-1} \le \beta), \qquad \gamma_0(t) \;=\; \beta \quad\text{on } [q_k, 1].
$$
On $[q_k, 1]$, since $\gamma_0 \equiv \beta$ and $e^{\beta \Psi(1, y)} = 2\cosh(\beta y)$ solves the heat equation explicitly:
$$
\Psi(t, y) \;=\; \frac{1}{\beta}\ln(2\cosh(\beta y)) + \frac{\beta}{2}(1 - t) \qquad \forall\, t \in [q_k, 1],\; y \in \mathbb{R}.
$$
Let $\widehat{\Psi}(t, y) = \Psi(t, y) - \frac{\beta}{2}(1 - q_k)$ on $[0, q_k]$. Subtracting a constant preserves the PDE on $[0, q_k]$ and resets the terminal condition at $t = q_k$ to $\widehat{\Psi}(q_k, y) = \beta^{-1}\ln(2\cosh(\beta y))$. Substituting into $\mathcal{P}_\beta(\mu_0)/\beta$:
$$
\frac{\mathcal{P}_\beta(\mu_0)}{\beta} \;=\; \widehat{\Psi}(0, 0) + \frac{\beta}{2}(1 - q_k) - \frac{1}{4}\sum_{j=0}^{k-1} m_j(q_{j+1}^2 - q_j^2) - \frac{\beta}{4}(1 - q_k^2) \;=\; \widehat{\Psi}(0, 0) - \frac{1}{4}\sum_{j=0}^{k-1} m_j(q_{j+1}^2 - q_j^2) + \frac{\beta}{4}(1 - q_k)^2.
$$
This matches `_exact_parisi_const` in `run.py` identically.

### Auffinger–Chen Convexity & Gateaux Derivative Lower Bound

**Theorem 2 (Auffinger–Chen, CMP 2015, Thm. 1 & Lem. 2).** *The functional $\mu \mapsto \mathcal{P}_\beta(\mu)$ is convex on $\mathcal{M}([0, 1])$, and for any $\mu_0, \mu_1 \in \mathcal{M}([0, 1])$ with rescaled CDFs $\gamma_0, \gamma_1:[0, 1] \to [0, \beta]$,*
$$
\frac{\mathcal{P}_\beta(\mu_1) - \mathcal{P}_\beta(\mu_0)}{\beta} \;\ge\; \frac{1}{2} \int_0^1 \big(\gamma_1(s) - \gamma_0(s)\big)\big(h(s) - s\big)\,ds,
$$
*where $h(s) = \mathbb{E}\!\left[(\partial_y \Psi(s, Y_s))^2\right]$ and $(Y_s)_{s \in [0, 1]}$ is the Parisi SDE*
$$
dY_s \;=\; \gamma_0(s)\,\partial_y\Psi(s, Y_s)\,ds + dB_s, \qquad Y_0 = 0.
$$

*Proof of the global lower bound.* Every $\gamma_1$ is a nondecreasing function from $[0, 1]$ into $[0, \beta]$, i.e., a probability mixture of step functions $\beta \mathbf{1}_{[t, 1]}(s)$ for $t \in [0, 1]$ (with $\gamma_1 \equiv 0$ corresponding to $t = 1^+$). Since the functional $\gamma_1 \mapsto \int_0^1 (\gamma_1(s) - \gamma_0(s))(h(s) - s)\,ds$ is linear in $\gamma_1$, its infimum over all nondecreasing $\gamma_1:[0, 1] \to [0, \beta]$ is attained on the extreme points $\gamma_1 = \beta \mathbf{1}_{[t, 1]}$ ($t \in [0, 1]$). Evaluating at $\gamma_1 = \beta \mathbf{1}_{[t, 1]}$ defines
$$
\Phi(t) \;:=\; \int_0^1 \big(\beta \mathbf{1}_{[t, 1]}(s) - \gamma_0(s)\big)\big(h(s) - s\big)\,ds.
$$
Using $\gamma_0(s) = \beta$ on $[q_k, 1]$, the $[q_k, 1]$ integrand vanishes identically whenever $t \le q_k$:
$$
\Phi(t) \;=\; \begin{cases}
\displaystyle \int_t^{q_k} (\beta - \gamma_0(s))(h(s) - s)\,ds \;-\; \int_0^t \gamma_0(s)(h(s) - s)\,ds, & t \in [0, q_k], \\[10pt]
\displaystyle -\beta \int_{q_k}^t (h(s) - s)\,ds \;-\; \int_0^{q_k} \gamma_0(s)(h(s) - s)\,ds, & t \in [q_k, 1].
\end{cases}
$$
Taking the infimum over $\mu_1 \in \mathcal{M}([0, 1])$ yields
$$
\frac{F(\beta)}{\beta} \;\ge\; \frac{\mathcal{P}_\beta(\mu_0)}{\beta} \;+\; \frac{1}{2} \min_{t \in [0, 1]} \Phi(t). \qquad \square
$$

**The $\varepsilon$-shift sensitivity reduction.** At the exact Parisi minimizer $\mu_*$, $h(s) - s = 0$ on $[0, q_k]$ and $h(s) - s \le 0$ on $[q_k, 1]$, so $\Phi(t) \equiv 0$ on $[0, q_k]$. If we certify $h(s)$ to error $\pm \delta$, then near $t = 0$ the first integral $\int_0^{q_k} (\beta - \gamma_0(s))(h(s) - s)\,ds$ suffers an error penalty of $\delta \int_0^{q_k} (\beta - \gamma_0(s))\,ds \approx 19\delta$, which amplifies by $\beta/2 \approx 10$. Instead, we choose our explicit rational trial measure $\mu_0$ at $\beta_2 = 20$ shifted so that $h(s) - s \approx +\varepsilon = +3.2 \times 10^{-4} > 0$ across $[0, q_k]$. Then $\Phi(t)$ decreases smoothly from $t=0$ to $t=q_k$: the positive integral $\int_t^{q_k}(\beta - \gamma_0)(h - s)\,ds$ easily absorbs numerical error bars, pushing $\min_{t \in [0, 1]} \Phi(t)$ to $t \approx q_k$, where the numerical error sensitivity is only $\frac{1}{2}\int_0^{q_k} \gamma_0(s)\,ds \approx 0.45$ — a **22-fold reduction in sensitivity**, at a negligible quadratic cost in $\mathcal{P}_\beta(\mu_0)$!

---

## 4. Structural & Derivative Bounds on the Parisi PDE (Lemma 3)

On any interval $[t_a, t_b]$ of length $\Delta t = t_b - t_a > 0$ where $\gamma_0 \equiv m > 0$ is constant, the Cole–Hopf transformation yields the exact backward step
$$
\Psi(t_a, y) \;=\; \frac{1}{m} \ln \mathbb{E}\!\left[e^{m\Psi(t_b, y + Z)}\right], \qquad Z \sim \mathcal{N}(0, \Delta t).
$$
For any bounded measurable $f:\mathbb{R} \to \mathbb{R}$, define the Gibbs-tilted transition operator
$$
(P_{t_a \to t_b} f)(y) \;:=\; \mathbb{E}_{\mathbb{Q}_y}[f(y + Z)] \;=\; \frac{\mathbb{E}\!\left[f(y + Z)\,e^{m\Psi(t_b, y + Z)}\right]}{\mathbb{E}\!\left[e^{m\Psi(t_b, y + Z)}\right]},
$$
which is the exact Markov transition semigroup of the Parisi SDE $Y_s$ over $[t_a, t_b]$ (since the Girsanov martingale $e^{m\Psi(s, y + B_s - B_{t_a}) - m\Psi(t_a, y)}$ generates the exact drift $m\,\partial_y\Psi(s, Y_s)$).

**Lemma 3 (Structural & Derivative Bounds).** *At $t = q_k$, $\widehat{\Psi}(q_k, y) = \beta^{-1}\ln(2\cosh(\beta y))$ is even, smooth, convex, 1-Lipschitz, satisfies $\partial_y \widehat{\Psi}(q_k, y) = \tanh(\beta y) \in [-1, 1]$, $0 \le \partial_{yy}\widehat{\Psi}(q_k, y) = \beta\operatorname{sech}^2(\beta y) \le \beta$, and $|\partial_{yyy}\widehat{\Psi}(q_k, y)| = 2\beta^2|\operatorname{sech}^2(\beta y)\tanh(\beta y)| \le \frac{4}{3\sqrt{3}}\beta^2$. Moreover, for every backward step $[t_a, t_b]$ with constant $m > 0$:*

1. **Evenness, convexity, 1-Lipschitzness:** $\widehat{\Psi}(t_a, \cdot)$ is even, smooth, convex, and 1-Lipschitz, with $\partial_y\widehat{\Psi}(t_a, y) = (P_{t_a \to t_b} \partial_y\widehat{\Psi}(t_b, \cdot))(y) \in [-1, 1]$ (odd, nondecreasing in $y$, nonnegative for $y \ge 0$).
2. **Exact asymptotic slope-1 lower bound:** For all $t \in [0, q_k]$ and $y \in \mathbb{R}$,
   $$
   \widehat{\Psi}(t, y) \;\ge\; |y| + C_{\mathrm{asym}}(t), \qquad C_{\mathrm{asym}}(t) \;:=\; \frac{1}{2}\int_t^{q_k} \gamma_0(s)\,ds.
   $$
3. **Second-derivative bound ($M_2$):** If $0 \le \partial_{yy}\widehat{\Psi}(t_b, \cdot) \le M_{2,\mathrm{next}}$, then for all $y \in \mathbb{R}$,
   $$
   0 \;\le\; \partial_{yy}\widehat{\Psi}(t_a, y) \;\le\; \min\!\left(M_{2,\mathrm{next}} + m,\;\; \frac{m + \sqrt{m^2 + 4/\Delta t}}{2}\right) \;=:\; M_2(t_a).
   $$
4. **Universal smoothing bounds:** For any bounded $f:\mathbb{R} \to [a, b]$ with oscillation $\operatorname{osc}(f) = b - a$,
   $$
   \big|(P_{t_a \to t_b} f)'(y)\big| \;\le\; \frac{\operatorname{osc}(f)\,\sqrt{1 + m\,\Delta t\,M_2(t_a)}}{2\sqrt{\Delta t}}, \qquad \big|(P_{t_a \to t_b} f)''(y)\big| \;\le\; \operatorname{osc}(f)\!\left(\frac{1}{\Delta t} + m\,M_2(t_a)\right).
   $$
5. **Shift-derivative bounds:**
   - For $v = \partial_y\widehat{\Psi}(t_b, \cdot)$ with $|\partial_y v| \le M_{2,\mathrm{next}}$ and $|\partial_{yy} v| \le M_{3,\mathrm{next}}$,
     $$
     |\partial_{yyy}\widehat{\Psi}(t_a, y)| \;=\; |(P_{t_a \to t_b} v)''(y)| \;\le\; \min\!\left(2\!\left(\frac{1}{\Delta t} + m M_2(t_a)\right),\;\; M_{3,\mathrm{next}} + \frac{3}{2} m M_{2,\mathrm{next}} + 2 m^2\right).
     $$
   - For any $C^2$ function $f:\mathbb{R} \to [0, 1]$ with $|f'| \le L_f$ and $|f''| \le C_f$,
     $$
     |(P_{t_a \to t_b} f)'(y)| \;\le\; L_f + \frac{1}{2} m, \qquad |(P_{t_a \to t_b} f)''(y)| \;\le\; C_f + 2m L_f + \frac{1}{4} m M_{2,\mathrm{next}} + m^2.
     $$

*Proof.*
- *(1)* Standard properties of log-Laplace transforms of Gaussian convolutions (Hölder's inequality for convexity, differentiation under the integral for $\partial_y \widehat{\Psi} = \mathbb{E}_{\mathbb{Q}_y}[V]$ where $V = \partial_y\widehat{\Psi}(t_b, y + Z) \in [-1, 1]$).
- *(2)* At $t = q_k$, $\widehat{\Psi}(q_k, u) = |u| + \beta^{-1}\ln(1 + e^{-2\beta|u|}) \ge |u|$. Inductively, if $\widehat{\Psi}(t_b, u) \ge |u| + C_b$, then
  $$
  \mathbb{E}[e^{m\widehat{\Psi}(t_b, y + Z)}] \;\ge\; e^{m C_b}\max\!\big(\mathbb{E}[e^{m(y+Z)}],\,\mathbb{E}[e^{-m(y+Z)}]\big) \;=\; e^{m(C_b + |y| + \frac{1}{2} m \Delta t)},
  $$
  and taking $m^{-1}\ln$ gives $\widehat{\Psi}(t_a, y) \ge |y| + C_b + \frac{1}{2}m\Delta t$.
- *(3) & (4)* Write the tilted density of $U = y + Z$ as $q_y(u) \propto \exp(m\widehat{\Psi}(t_b, u) - \frac{(u-y)^2}{2\Delta t})$ and set $S = (U - y)/\Delta t$. Differentiating $\mathbb{E}_{\mathbb{Q}_y}[f(U)]$ with respect to $y$ gives $(P_{t_a\to t_b} f)'(y) = \operatorname{Cov}_{\mathbb{Q}_y}(f(U), S)$ and, differentiating once more,
  $$
  (P_{t_a\to t_b} f)''(y) \;=\; \mathbb{E}_{\mathbb{Q}_y}\!\left[(f(U) - \bar{f})(S - \bar{S})^2\right].
  $$
  Applying $\partial_y$ to $\partial_y\widehat{\Psi}(t_a, y) = \frac{1}{m}\mathbb{E}_{\mathbb{Q}_y}[S]$ yields the exact identity
  $$
  \partial_{yy}\widehat{\Psi}(t_a, y) \;=\; \frac{1}{m}\!\left(\operatorname{Var}_{\mathbb{Q}_y}(S) - \frac{1}{\Delta t}\right) \;\Longleftrightarrow\; \operatorname{Var}_{\mathbb{Q}_y}(S) \;=\; \frac{1}{\Delta t} + m\,\partial_{yy}\widehat{\Psi}(t_a, y).
  $$
  Hence by Cauchy–Schwarz and Popoviciu's inequality ($\operatorname{Var}(f) \le \operatorname{osc}(f)^2/4$):
  $$
  |(P_{t_a\to t_b} f)'(y)| \;\le\; \frac{\operatorname{osc}(f)}{2}\sqrt{\operatorname{Var}_{\mathbb{Q}_y}(S)}, \qquad |(P_{t_a\to t_b} f)''(y)| \;\le\; \operatorname{osc}(f)\,\operatorname{Var}_{\mathbb{Q}_y}(S),
  $$
  proving *(4)*. Setting $f = V \in [-1, 1]$ ($\operatorname{Var}(V) \le 1$) gives $x := \partial_{yy}\widehat{\Psi}(t_a, y) = \operatorname{Cov}(V, S) \le \sqrt{\frac{1}{\Delta t} + m x}$, so $x^2 - mx - 1/\Delta t \le 0$ and $x \le \frac{1}{2}(m + \sqrt{m^2 + 4/\Delta t})$. Differentiating with fixed $Z$ instead gives $\partial_{yy}\widehat{\Psi}(t_a, y) = \mathbb{E}_{\mathbb{Q}_y}[\partial_{yy}\widehat{\Psi}(t_b, y+Z)] + m\operatorname{Var}_{\mathbb{Q}_y}(V) \le M_{2,\mathrm{next}} + m$, proving *(3)*.
- *(5)* Differentiating $y \mapsto \mathbb{E}_{\mathbb{Q}_y}[f(y+Z)]$ directly with $Z$ fixed yields
  $$
  (P_{t_a\to t_b} f)'(y) \;=\; \mathbb{E}_{\mathbb{Q}_y}[f'] + m\operatorname{Cov}_{\mathbb{Q}_y}(f, V),
  $$
  $$
  (P_{t_a\to t_b} f)''(y) \;=\; \mathbb{E}_{\mathbb{Q}_y}[f''] + 2m\operatorname{Cov}_{\mathbb{Q}_y}(f', V) + m\operatorname{Cov}_{\mathbb{Q}_y}(f, W) + m^2 \mathbb{E}_{\mathbb{Q}_y}\!\left[(f - \bar{f})(V - \bar{V})^2\right],
  $$
  where $W = \partial_{yy}\widehat{\Psi}(t_b, y + Z) \in [0, M_{2,\mathrm{next}}]$. Applying Popoviciu's bound $|\operatorname{Cov}(A, B)| \le \frac{1}{4}\operatorname{osc}(A)\operatorname{osc}(B)$ and $\operatorname{Var}(V) \le 1$ to $f = V$ ($\operatorname{osc}(V) \le 2$, $\operatorname{osc}(W) \le M_{2,\mathrm{next}}$, $|V - \bar{V}| \le 2$) and to $f \in [0, 1]$ ($\operatorname{osc}(f) \le 1$, $\operatorname{osc}(f') \le 2L_f$, $|f - \bar{f}| \le 1$) yields both inequalities in *(5)*. $\square$

For $g_k(y) = \tanh^2(\beta y)$ on $[q_k, 1]$, writing $t = \tanh(\beta y) \in (-1, 1)$ gives $|g_k'(y)| = 2\beta |t(1-t^2)| \le \frac{4}{3\sqrt{3}}\beta$ and $|g_k''(y)| = 2\beta^2 |(1-t^2)(1-3t^2)| \le 2\beta^2$.

---

## 5. Piecewise-Linear Cole–Hopf Enclosures & Exact 1D Hat Weights (Lemma 4)

Fix a uniform grid $y_j = j h$ ($j \in \{-N, \dots, N\}$, $Y = Nh = 7$, $h = 1/M$). Let $\phi_j$ be the standard continuous piecewise-linear hat function centered at $y_j$ (with half-hats on $[Y - h, Y]$ and $[-Y, -Y + h]$ for $j = \pm N$), and let $\Pi_1 g(u) = \sum_{j=-N}^N g(y_j)\phi_j(u)$ be the piecewise-linear interpolant of $g$ on $[-Y, Y]$.

**Lemma 4 (Cole–Hopf Spatial & Quadrature Bounds).** *Let $g_*(u) = e^{m\widehat{\Psi}(t_b, u)}$, $g_\Delta(z) = (2\pi\Delta t)^{-1/2} e^{-z^2/(2\Delta t)}$, and $D(y_i) = \int_{\mathbb{R}} g_*(u)\,g_\Delta(u - y_i)\,du$.*

1. **Two-sided linear interpolation enclosure:** On every grid cell $[y_j, y_{j+1}] \subset [-Y, Y]$,
   $$
   e^{-\frac{1}{8} m h^2 (M_{2,\mathrm{next}} + m)}\,\Pi_1 g_*(u) \;\le\; g_*(u) \;\le\; \Pi_1 g_*(u), \qquad \text{so}\quad 0 \;\le\; \frac{\Pi_1 g_*(u) - g_*(u)}{g_*(u)} \;\le\; e^{\frac{1}{8}m h^2(M_{2,\mathrm{next}} + m)} - 1 \;=:\; \rho_g.
   $$
2. **Exact 1D hat-Gaussian weights:** Define $w_{\Delta t}(d) = \int_{-h}^h (1 - |x|/h)\,g_\Delta(dh + x)\,dx = w^+(d) + w^-(d)$ where $w^\pm(d)$ integrate over $[0, h]$ and $[-h, 0]$ (with $w^{\mathrm{left}}_{\Delta t}(d) = w^-(d)$ for the boundary half-hat $\phi_N$). Evaluating each half-interval with 3-point Gauss–Legendre quadrature has exact Peano error bounded by
   $$
   |E_{\mathrm{half}}| \;\le\; \frac{r^6}{2{,}016{,}000}\!\left(\frac{15}{\sqrt{2\pi}}\,r + \frac{48}{\pi}\right), \qquad r \;:=\; \frac{h}{\sqrt{\Delta t}}.
   $$
3. **Convolution bandwidth truncation:** Retaining full interior hats for $|j - i| < W$ and the interior half-hat weight $w^-(W) = \int_{-h}^0 (1 + x/h)\,g_\Delta(Wh + x)\,dx = \int_0^h (1 - x/h)\,g_\Delta(-Wh + x)\,dx$ at the truncation endpoints $|j - i| = W$ (and $w^-(N \pm i)$ at $j = \pm N$) gives the exact integral $\int_{J_i} \Pi_1(f)(u)\,g_\Delta(u - y_i)\,du$ over $J_i = [y_{\max(-N, i-W)}, y_{\min(N, i+W)}]$ with indicator mask $\Phi_{\mathrm{in}} = \mathbf{1}_{J_i}$ and zero straddling cells. The omitted interior mass $I_{\mathrm{miss}}(y_i)$ is supported on $|u - y_i| \ge Wh$ (hence certainly on $|u - y_i| \ge (W - 1)h$), and satisfies
   $$
   0 \;\le\; \frac{I_{\mathrm{miss}}(y_i)}{D(y_i)} \;\le\; 2 e^{\frac{1}{2}m^2\Delta t}\,\Phi\!\left(-\frac{(W-1)h - m\Delta t}{\sqrt{\Delta t}}\right) \;\le\; \varepsilon_W.
   $$
4. **Outer tail $|u| \ge Y$ bounds:** Writing $D_{\mathrm{out}}(y_i) = \int_{|u| \ge Y} g_*(u)\,g_\Delta(u - y_i)\,du = D_+ + D_-$,
   $$
   e^{m(y_i + C_{\mathrm{asym}}(t_b)) + \frac{1}{2}m^2\Delta t}\,\Phi\!\left(\frac{y_i - Y + m\Delta t}{\sqrt{\Delta t}}\right) \;\le\; D_{\mathrm{out}}(y_i) \;\le\; e^{m\widehat{\Psi}(t_b, Y) + \frac{1}{2}m^2\Delta t}\!\left[e^{m(y_i - Y)}\Phi\!\left(\frac{y_i - Y + m\Delta t}{\sqrt{\Delta t}}\right) + e^{m(-y_i - Y)}\Phi\!\left(\frac{-y_i - Y + m\Delta t}{\sqrt{\Delta t}}\right)\right].
   $$
5. **Monotone tail probability upper bound:** Let $\tau(y_i) = (D_{\mathrm{out}} + I_{\mathrm{miss}})/D$ and $\tau_{\mathrm{neg}}(y_i) = (D_- + I_{\mathrm{miss}})/D$. Then
   $$
   \tau(y_i) \;\le\; \min\!\left(1,\; \frac{D_{\mathrm{out,hi}} + \varepsilon_W D_{\mathrm{hi}}}{I_{\mathrm{trunc,lo}} + D_{\mathrm{out,hi}}}\right) \;=:\; \tau_{\mathrm{ub}}(y_i), \qquad \tau_{\mathrm{neg}}(y_i) \;\le\; \min\!\left(1,\; \frac{D_{-,\mathrm{hi}} + \varepsilon_W D_{\mathrm{hi}}}{D_{\mathrm{lo}}}\right) \;=:\; \tau_{\mathrm{neg,ub}}(y_i).
   $$

*Proof.*
- *(1)* Convexity of $\widehat{\Psi}$ implies convexity of $g_* = e^{m\widehat{\Psi}}$, hence $g_* \le \Pi_1 g_*$. For the lower bound, write $u = (1-\theta)y_j + \theta y_{j+1}$ and let $\bar{\Psi}(u) = (1-\theta)\widehat{\Psi}(y_j) + \theta\widehat{\Psi}(y_{j+1})$. Linear interpolation error gives $0 \le \bar{\Psi}(u) - \widehat{\Psi}(u) \le \frac{1}{8} h^2 M_{2,\mathrm{next}}$. Applying Hoeffding's lemma to the Bernoulli variable $X \in \{\widehat{\Psi}(y_j), \widehat{\Psi}(y_{j+1})\}$ (range $|\widehat{\Psi}(y_{j+1}) - \widehat{\Psi}(y_j)| \le h$ by 1-Lipschitzness) gives $\Pi_1 g_*(u) = \mathbb{E}[e^{mX}] \le e^{m\bar{\Psi}(u) + \frac{1}{8}m^2 h^2} \le e^{\frac{1}{8}m h^2(M_{2,\mathrm{next}} + m)} g_*(u)$.
- *(2)* On a half-interval of length $h$, $F(x) = \phi(x) g_\Delta(dh + x)$ has linear $\phi$ ($|\phi| \le 1$, $|\phi'| = 1/h$, $\phi'' = 0$), so $F^{(6)} = \phi g_\Delta^{(6)} + 6\phi' g_\Delta^{(5)}$. By Fourier inversion $g_\Delta(x) = \frac{1}{2\pi}\int_{\mathbb{R}} e^{i\omega x - \frac{1}{2}\Delta t\,\omega^2}\,d\omega$, $|g_\Delta^{(6)}| \le \frac{15}{\sqrt{2\pi}\,\Delta t^{7/2}}$ and $|g_\Delta^{(5)}| \le \frac{8}{\pi\,\Delta t^3}$. Multiplying by the 3-point Gauss–Legendre Peano constant $\frac{h^7 (3!)^4}{7\,(6!)^3} = \frac{h^7}{2{,}016{,}000}$ gives the stated bound.
- *(3)* By 1-Lipschitzness, $\widehat{\Psi}(u) \le \widehat{\Psi}(y_i) + |u - y_i|$, while convexity and Jensen's inequality give $D(y_i) = \mathbb{E}[e^{m\widehat{\Psi}(y_i + Z)}] \ge e^{m\widehat{\Psi}(y_i)}$. Hence $I_{\mathrm{miss}}(y_i)/D(y_i) \le \int_{|z| \ge (W-1)h} e^{m|z|} g_\Delta(z)\,dz = 2 e^{\frac{1}{2}m^2\Delta t}\Phi(-\frac{(W-1)h - m\Delta t}{\sqrt{\Delta t}})$, bounded above via Mills' ratio $\Phi(-z) \le \varphi(z)/z$ for $z > 0$. Consequently $D \le I_{\mathrm{trunc}} + D_{\mathrm{out}} + \varepsilon_W D \implies D \le (1 - \varepsilon_W)^{-1}(I_{\mathrm{trunc,hi}} + D_{\mathrm{out,hi}}) =: D_{\mathrm{hi}}$.
- *(4)* Follows immediately from completing the square using $\widehat{\Psi}(u) \le \widehat{\Psi}(Y) + |u| - Y$ (1-Lipschitzness) for the upper bound and Lemma 3(2) ($\widehat{\Psi}(u) \ge u + C_{\mathrm{asym}}(t_b)$ on $u \ge Y$) for the lower bound.
- *(5)* Writing $a = I_{\mathrm{trunc,lo}}$, $c = \varepsilon_W D_{\mathrm{hi}}$, and $O = D_{\mathrm{out}} \in [0, D_{\mathrm{out,hi}}]$: if $c \le a$, $O \mapsto (O + c)/(a + O) = 1 - (a - c)/(a + O)$ is nondecreasing on $O \ge 0$, so $(O + I_{\mathrm{miss}})/(I_{\mathrm{trunc}} + I_{\mathrm{miss}} + O) \le (O + c)/(a + O) \le (D_{\mathrm{out,hi}} + c)/(a + D_{\mathrm{out,hi}})$; if $c > a$, the fraction exceeds $1$ and the $\min(1, \cdot)$ cap is trivially valid. $\square$

---

## 6. Backward $\partial_y \widehat{\Psi}$ Enclosure (Lemma 5)

Let $v(u) = \partial_y \widehat{\Psi}(t_b, u) \in [-1, 1]$ (odd, nondecreasing, $|v'| \le M_{2,\mathrm{next}}$, $|v''| \le M_{3,\mathrm{next}}$), and let $\tilde{\Psi}$ be the midpoint approximation of $\widehat{\Psi}(t_b, \cdot)$ on the grid with $|\tilde{\Psi}(y_j) - \widehat{\Psi}(t_b, y_j)| \le \varepsilon_\Psi$ (certified via $\varepsilon_\Psi = \max_j \max(\operatorname{sub\_up}(\psi_{\mathrm{hi},j}, \tilde{\Psi}_j), \operatorname{sub\_up}(\tilde{\Psi}_j, \psi_{\mathrm{lo},j}))$), $\tilde{g}(y_j) = e^{m\tilde{\Psi}(y_j)}$. Denote the exact truncated interval $J_i = [y_{\max(-N, i-W)}, y_{\min(N, i+W)}]$, indicator mask $\Phi_{\mathrm{in}}(u) = \mathbf{1}_{J_i}(u)$ (realized by full hat weights $w_{\Delta t}(|j-i|)$ for $|j-i| < W$ and interior half-hat weights $w^-(W)$ at $|j-i| = W$, $w^-(N\pm i)$ at $j = \pm N$), and $d\mu_i(u) = \Phi_{\mathrm{in}}(u)\,g_\Delta(u - y_i)\,du$.

**Lemma 5 (Backward Derivative Enclosure).** *For every grid node $y_i \ge 0$:*
1. *Let $\alpha_i := \frac{\int_{-Y}^Y v g_*\,d\mu_i}{\int_{-Y}^Y g_*\,d\mu_i}$ and $\hat{r}_i := \frac{\int_{-Y}^Y \Pi_1(v \tilde{g})\,d\mu_i}{\int_{-Y}^Y \Pi_1(\tilde{g})\,d\mu_i}$. Then $\alpha_i \in [0, 1]$ and*
   $$
   |\alpha_i - \hat{r}_i| \;\le\; \frac{1}{8} h^2 M_{3,\mathrm{next}} + \frac{1}{4} h M_{2,\mathrm{next}}(e^{mh} - 1) + 2\rho_g + m\varepsilon_\Psi \;=:\; \eta_{\mathrm{int}}.
   $$
2. *If $[\alpha_{\mathrm{lo}}, \alpha_{\mathrm{hi}}] \subseteq [0, 1]$ encloses $\alpha_i$ and $d_{\mathrm{lo}}[N] \le v(Y)$, then*
   $$
   \max\!\Big(0,\; \alpha_{\mathrm{lo}} - \tau_{\mathrm{ub}}(y_i)\max(0, \alpha_{\mathrm{lo}} - d_{\mathrm{lo}}[N]) - 2\tau_{\mathrm{neg,ub}}(y_i)\Big) \;\le\; v(t_a, y_i) \;\le\; \min\!\Big(1,\; \alpha_{\mathrm{hi}} + \tau_{\mathrm{ub}}(y_i)(1 - \alpha_{\mathrm{hi}}) + 2\tau_{\mathrm{neg,ub}}(y_i)\Big).
   $$

*Proof.*
- *(1)* For $u \in [0, Y]$ and $y_i \ge 0$, $|k - i| \le k + i$ implies $\Phi_{\mathrm{in}}(u) \ge \Phi_{\mathrm{in}}(-u)$ and $g_\Delta(u - y_i) \ge g_\Delta(u + y_i)$, so oddness of $v$ and evenness of $g_*$ give $\int_{-Y}^Y v g_*\,d\mu_i \ge 0$, hence $\alpha_i \in [0, 1]$. For the discretization error, split into:
  - *Exact $g_*$ interpolation error:* On $[y_j, y_{j+1}]$ with $u = (1-\theta)y_j + \theta y_{j+1}$,
    $$
    \Pi_1(v g_*)(u) - v(u)\Pi_1(g_*)(u) \;=\; g_*(u)\big[\Pi_1 v(u) - v(u)\big] + (1-\theta)(v(y_j) - v(u))(g_*(y_j) - g_*(u)) + \theta(v(y_{j+1}) - v(u))(g_*(y_{j+1}) - g_*(u)).
    $$
    Here $|\Pi_1 v(u) - v(u)| \le \frac{1}{8}h^2 M_{3,\mathrm{next}}$, $|v(y_j) - v(u)| \le M_{2,\mathrm{next}}\theta h$, $|v(y_{j+1}) - v(u)| \le M_{2,\mathrm{next}}(1-\theta)h$, and by 1-Lipschitzness of $\widehat{\Psi}$, $|g_*(y_j) - g_*(u)| \le g_*(u)(e^{m\theta h} - 1)$ and $|g_*(y_{j+1}) - g_*(u)| \le g_*(u)(e^{m(1-\theta)h} - 1)$. By convexity of $f(\theta) = e^{m\theta h} - 1$ ($f(0) = 0$), $f(\theta) + f(1-\theta) \le e^{mh} - 1$, so the cross terms sum to at most $\theta(1-\theta) h M_{2,\mathrm{next}}(e^{mh} - 1) g_*(u) \le \frac{1}{4} h M_{2,\mathrm{next}}(e^{mh} - 1) g_*(u)$. Furthermore,
    $$
    \left|\frac{\int (v - \alpha_i)(\Pi_1 g_* - g_*)\,d\mu_i}{\int \Pi_1 g_*\,d\mu_i}\right| \;\le\; 2\rho_g \frac{\int g_*\,d\mu_i}{\int \Pi_1 g_*\,d\mu_i} \;\le\; 2\rho_g.
    $$
  - *Midpoint tilt error:* Writing $\tilde{g}(y_j) = e^{\delta_j} g_*(y_j)$ with $|\delta_j| \le m\varepsilon_\Psi$, the function $F(t) = \mathbb{E}_{p^{(t)}}[v]$ with $p_j^{(t)} \propto w_j e^{t\delta_j} g_*(y_j)$ satisfies $|F'(t)| = |\operatorname{Cov}_{p^{(t)}}(v, \delta)| \le \frac{\operatorname{osc}(v)}{2}\cdot \frac{2 m\varepsilon_\Psi}{2} = m\varepsilon_\Psi$ (and $\frac{1}{2}m\varepsilon_\Psi$ when applied to a function $f \in [0, 1]$ with $\operatorname{osc}(f) = 1$).
- *(2)* Decompose $v(t_a, y_i) = (1 - w_+ - \tau_{\mathrm{neg}})\alpha_i + w_+ v_+ + \tau_{\mathrm{neg}} v_{\mathrm{rem}}$, where $w_+ = D_+/D \le \tau_{\mathrm{ub}}$, $\tau_{\mathrm{neg}} = (D_- + I_{\mathrm{miss}})/D \le \tau_{\mathrm{neg,ub}}$, $v_+ \in [d_{\mathrm{lo}}[N], 1]$ (by monotonicity of $v$ on $[Y, \infty)$), and $v_{\mathrm{rem}} \in [-1, 1]$. Thus
  $$
  v(t_a, y_i) \;\ge\; \alpha_i - w_+\max(0, \alpha_i - d_{\mathrm{lo}}[N]) - 2\tau_{\mathrm{neg}}, \qquad v(t_a, y_i) \;\le\; \alpha_i + w_+(1 - \alpha_i) + 2\tau_{\mathrm{neg}},
  $$
  and both right-hand sides are nondecreasing in $\alpha_i$, yielding *(2)*. $\square$

On the final segment $[q_{k-1}, q_k]$ (where $M_{3,\mathrm{next}} = \frac{4}{3\sqrt{3}}\beta^2 \approx 308$ is largest), `run.py` computes the backward step on a $3\times$ finer grid ($h_{\mathrm{fine}} = h/3$, `fine_mult=3`) and restricts to the coarse grid nodes, cutting the $\frac{1}{8} h^2 M_3$ term by $9\times$.

---

## 7. Exact Stochastic Transpose Forward Propagation & Telescoping (Lemma 6)

For each transition step $t_r \to t_{r+1}$ with constant $m_r > 0$, define the $(N+1)\times(N+1)$ folded discrete transition matrix $A^{(r)}$ on nonnegative grid nodes $\{y_0, \dots, y_N\}$ by
$$
A^{(r)}_{i, j} \;=\; \frac{W^{(r)}_{i, j}\,e^{m_r \tilde{\Psi}(t_{r+1}, y_j)}}{\sum_{l=0}^N W^{(r)}_{i, l}\,e^{m_r \tilde{\Psi}(t_{r+1}, y_l)}},
$$
where $\tilde{w}_{\Delta t}(d) := w_{\Delta t}(d)$ for $0 \le d < W$, $\tilde{w}_{\Delta t}(W) := w^-(W) = w^{\mathrm{left}}_{\Delta t}(W)$, and $\tilde{w}_{\Delta t}(d) := 0$ for $d > W$, so $W^{(r)}_{i, 0} = \tilde{w}_{\Delta t}(i)$, $W^{(r)}_{i, j} = \tilde{w}_{\Delta t}(|i - j|) + \tilde{w}_{\Delta t}(i + j)$ for $1 \le j < N$, and $W^{(r)}_{i, N} = w^{\mathrm{left}}_{\Delta t}(N - i)\mathbf{1}_{N-i \le W} + w^{\mathrm{left}}_{\Delta t}(N + i)\mathbf{1}_{N+i \le W}$. By construction, $A^{(r)}$ is **strictly row-stochastic** ($\sum_j A^{(r)}_{i, j} = 1$, $A^{(r)}_{i, j} \ge 0$) and matches the exact integral $\int_{J_i} \Pi_1(f\tilde{g})\,g_\Delta(u - y_i)\,du$ with zero straddling cells. Propagating $p^{(0)} = e_0$ forward via the **exact matrix transpose**
$$
(p^{(r+1)})^T \;=\; (p^{(r)})^T A^{(r)}
$$
(computed in local log-shifted chunks in `cert_forward_p_step` and verified for mass conservation $1 \in [\sum p^{(r)}_{\mathrm{lo}}, \sum p^{(r)}_{\mathrm{hi}}]$ at every breakpoint) gives a probability vector $p^{(r)}$ at every breakpoint $q_r$.

**Lemma 6 (Exact Algebraic Telescoping Identity).** *Fix any time $s \in (q_j, q_{j+1}]$ and any even $C^2$ test function $g:\mathbb{R} \to [0, 1]$ (specifically $g(y) = (\partial_y \widehat{\Psi}(s, y))^2$). Define the exact backward expectations $u^{(j+1)} = g$, $u^{(j)} = P_{q_j \to s} g$, and $u^{(r)} = P_{q_r \to q_{r+1}} u^{(r+1)}$ for $r = j - 1, \dots, 0$, so that $h(s) = u^{(0)}(0)$. If for each $r$ we have the pointwise one-step defect bound*
$$
\big|(P_{r} u^{(r+1)})(y_i) - (A^{(r)} u^{(r+1)})_i\big| \;\le\; \delta^{(r)}_i \qquad (0 \le i \le N),
$$
*then with $p_s^T := (p^{(j)})^T A^{(q_j \to s)}$,*
$$
\big|h(s) - p_s^T g\big| \;\le\; \sum_{r=0}^{j-1} (p^{(r)})^T \delta^{(r)} \;+\; (p^{(j)})^T \delta^{(q_j \to s)},
$$
*where for any step $r$ and function $f:\mathbb{R} \to [0, 1]$ with $|f'| \le L_f$, $|f''| \le C_f$,*
$$
\delta^{(r)}_i \;=\; \tau_{\mathrm{ub}}^{(r)}(y_i) + \frac{1}{8} h^2 C_f + \frac{1}{4} h(e^{m_r h} - 1) L_f + 2\rho_g^{(r)} + \frac{1}{2} m_r \varepsilon_\Psi^{(r+1)}.
$$

*Proof.* Telescoping $u^{(0)}(0) - p_s^T g = (p^{(0)})^T u^{(0)} - (p_s)^T u^{(j+1)}$ using $(p^{(r+1)})^T = (p^{(r)})^T A^{(r)}$ gives
$$
u^{(0)}(0) - p_s^T g \;=\; \sum_{r=0}^{j-1} (p^{(r)})^T \big(u^{(r)} - A^{(r)} u^{(r+1)}\big) \;+\; (p^{(j)})^T \big(u^{(j)} - A^{(q_j \to s)} g\big).
$$
Taking absolute values and using $p^{(r)} \ge 0$ gives the telescoping inequality. The one-step defect $\delta^{(r)}_i$ follows from the exact same proof as Lemma 5(1) applied to $f \in [0, 1]$ ($\operatorname{osc}(f) \le 1$, so the tilt covariance term has factor $\frac{1}{2}m_r \varepsilon_\Psi^{(r+1)}$ and the outer tail difference $|f_{\mathrm{out}} - \alpha| \le 1$ gives $+\tau_{\mathrm{ub}}^{(r)}(y_i)$). $\square$

**Key design features:**
- Every subgrid point $s \in (q_j, q_{j+1})$ uses a **direct single-step jump** $A^{(q_j \to s)}$ from the breakpoint distribution $p^{(j)}$ (never chaining tiny substeps), and for $j \ge 1$ bounds $L_{u^{(j)}}, C_{u^{(j)}}$ by the minimum of the universal smoothing bound and the shift-derivative bound (Lemma 3(4–5)), avoiding $1/\Delta t$ blowup as $s \to q_j^+$.
- On the terminal interval $[q_k, 1]$, since $\Psi(s, y) = \widehat{\Psi}(q_k, y) + \frac{\beta}{2}(1 - s)$ differs from $\widehat{\Psi}(q_k, y)$ only by an additive constant (which cancels in $A^{(q_k \to s)}$) and $\partial_y \Psi(s, y) = \tanh(\beta y)$, we apply Lemma 6 directly from $p^{(k)}$ to $n_{\mathrm{tail}} = 4$ subgrid nodes in $(q_k, 1]$ with $m = \beta$ and $g_k(y) = \tanh^2(\beta y)$.

---

## 8. Itô Log-Monotonicity Quadrature on Continuous $t \in [0, 1]$ (Lemma 7)

To bound the integrals $\int_{s_r}^{s_{r+1}} (h(s) - s)\,ds$ and the continuous minimum $\min_{t \in [0, 1]} \Phi(t)$ with zero discretization error, we use the exact Itô calculus of $h(s) = \mathbb{E}[(\partial_y\Psi(s, Y_s))^2]$.

**Lemma 7 (Itô Log-Monotonicity & Continuous Envelope Quadrature).**
1. *The derivative $h'(s) = \mathbb{E}[(\partial_{yy}\Psi(s, Y_s))^2] \ge 0$ is continuous on all of $[0, 1]$ (including across the jump discontinuities $q_j$ of $\gamma_0$).*
2. *On every open interval $(q_j, q_{j+1})$ where $\gamma_0 \equiv m_j$,*
   $$
   h''(s) \;=\; \mathbb{E}\!\left[(\partial_{yyy}\Psi(s, Y_s))^2\right] - 2 m_j \mathbb{E}\!\left[(\partial_{yy}\Psi(s, Y_s))^3\right] \;\ge\; -2 m_j M_2(s)\,h'(s).
   $$
   *Consequently, on any subinterval $[s_r, s_{r+1}] \subset [q_j, q_{j+1}]$ with $\kappa := 2 m_j (M_2(s_{r+1}) + m_j)$ (which upper-bounds $2 m_j M_2(s)$ on $[s_r, s_{r+1}]$ by Lemma 3(3)), the function $s \mapsto e^{\kappa s} h'(s)$ is nondecreasing.*
3. *Writing $\Delta s = s_{r+1} - s_r$, this yields the exact endpoint slope bounds*
   $$
   h'(s_{r+1}) \;\ge\; \frac{\kappa}{e^{\kappa\Delta s} - 1}\big(h(s_{r+1}) - h(s_r)\big), \qquad h'(s_r) \;\le\; \frac{\kappa e^{\kappa\Delta s}}{e^{\kappa\Delta s} - 1}\big(h(s_{r+1}) - h(s_r)\big),
   $$
   *and hence uniform derivative bounds $L_r \le h'(s) \le H_r$ across $[s_r, s_{r+1}]$ using adjacent subintervals (including across breakpoints $q_j$ by continuity of $h'$):*
   $$
   L_r \;=\; e^{-\kappa_r \Delta s_r}\,h'_{\mathrm{lo}}(s_r), \qquad H_r \;=\; e^{\kappa_r \Delta s_r}\,h'_{\mathrm{hi}}(s_{r+1}).
   $$
4. *On $[s_r, s_{r+1}]$, $h(s_r + u)$ lies inside the parallelogram $\max(h_a + L_r u,\, h_b - H_r(\Delta s - u)) \le h(s_r + u) \le \min(h_a + H_r u,\, h_b - L_r(\Delta s - u))$, giving exact two-sided integral bounds (`_envelope_integral_bounds`). Moreover, since $\Phi(t) = \Phi(s_r) - \beta \int_{s_r}^t (h(s) - s)\,ds$ for all $t \in [s_r, s_{r+1}]$ (the $\gamma_0(s)$ terms cancel identically),*
   $$
   \min_{t \in [s_r, s_{r+1}]} \Phi(t) \;\ge\; \Phi(s_r) - \beta \max_{t \in [s_r, s_{r+1}]} \int_{s_r}^t (h(s) - s)\,ds,
   $$
   *where the inner maximum is upper-bounded by integrating both linear upper envelopes of $h(s) - s$ to closed-form quadratics (`_max_int_h_minus_s_over_subinterval`).*

*Proof.* Differentiating the Parisi PDE in $y$ gives $\mathcal{A}_s v = 0$ for $v = \partial_y\Psi$, where $\mathcal{A}_s = \partial_s + \gamma_0 v\,\partial_y + \frac{1}{2}\partial_{yy}$ is the generator of $Y_s$. Hence $v(s, Y_s)$ is a martingale with $dv(s, Y_s) = \partial_{yy}\Psi(s, Y_s)\,dB_s$, so Itô's isometry yields $h'(s) = \mathbb{E}[(\partial_{yy}\Psi(s, Y_s))^2] \ge 0$, which is continuous in $s \in [0, 1]$ since $\partial_{yy}\Psi(s, y)$ is jointly continuous and bounded by $\beta$ on $[0, 1] \times \mathbb{R}$. Differentiating once more on $(q_j, q_{j+1})$ gives $\mathcal{A}_s w = -m_j w^2$ for $w = \partial_{yy}\Psi$, so Itô's formula gives $\mathcal{A}_s(w^2) = 2w\mathcal{A}_s w + (\partial_y w)^2 = (\partial_{yyy}\Psi)^2 - 2m_j w^3 \ge -2m_j M_2(s) w^2$. Taking expectation proves *(2)*. Integrating $e^{\kappa(s - s_r)} h'(s) \le e^{\kappa\Delta s} h'(s_{r+1})$ and $e^{\kappa(s - s_r)} h'(s) \ge h'(s_r)$ over $[s_r, s_{r+1}]$ proves *(3)*. The parallelogram integral bounds and quadratic maximum bounds in *(4)* follow by elementary integration of piecewise-linear envelopes. $\square$

---

## 9. Libm-Free Outward-Rounded Arithmetic & Runtime Verification

Every numerical computation in `run.py` is 100% deterministic and **independent of platform `libm`**:

1. **Exact 60-digit `Decimal` constants:** $\pi$ (Machin's formula), $\ln 2$ (atanh series at $1/3$), $\sqrt{2\pi}$, $\sqrt{3/5}$, and $4/(3\sqrt{3})$ are computed to 60 digits with explicit series-tail bounds and converted outward to binary64 via `math.nextafter`. All rational inputs ($q_j, m_j, h, \Delta q_j, \beta$) are stored as exact `fractions.Fraction` objects and converted outward to binary64 intervals.
2. **Libm-free `iv_exp_point`:** Uses a Cody–Waite split $\ln 2 = c_1 + c_2$ with 32-bit exact dyadic $c_1$ (so $k c_1$ is exact in binary64 for all $|k| \le 2000$), shifting $k = \lfloor (x - 10^{-12})/\ln 2 \rfloor$ so $r = x - k\ln 2 \in [0, 0.70]$ (asserted at runtime). Evaluates the degree-15 Taylor polynomial via Horner's method on strictly positive normal floats; by Higham's Theorem 3.1, the 30-operation forward relative error is $\le \gamma_{30} < 3.4 \times 10^{-15} < 10^{-14}$, and the degree-15 Taylor tail is $\le \frac{0.70^{16}}{16!(1 - 0.70/17)} < 1.7 \times 10^{-16} < 10^{-15}$. Exact `np.ldexp` scales by $2^k$ (with explicit `nextafter` outward rounding for subnormals $k < -1020$).
3. **Libm-free `iv_log_point`:** Exact `np.frexp` reduction to $m \in [1/\sqrt{2}, \sqrt{2}]$, followed by outward-rounded odd $\operatorname{atanh}$ series $2t\sum_{j=0}^8 t^{2j}/(2j+1)$ on $|t| \le 0.172$ (tail $< 3.2 \times 10^{-16} < 5 \times 10^{-16}$).
4. **Algebraically verified `iv_sqrt_scalar`:** Adjusts endpoints via `nextafter` until $\mathrm{fl}_{\uparrow}(s_{\mathrm{lo}}^2) \le x_{\mathrm{lo}}$ and $\mathrm{fl}_{\downarrow}(s_{\mathrm{hi}}^2) \ge x_{\mathrm{hi}}$.
5. **Libm-free `iv_Phi_normal`:** Mills' ratio bounds $\frac{z\varphi(z)}{z^2+1} \le \Phi(-z) \le \frac{\varphi(z)}{z}$ for $|z| > 8$; 14-panel composite 3-point Gauss–Legendre on $[0, |z|]$ for $|z| \le 8$, with total Peano error $\le 14 \cdot \frac{(8/14)^7}{2{,}016{,}000} \cdot \frac{15}{\sqrt{2\pi}} < 8.3 \times 10^{-7} < 10^{-6}$.
6. **Nonnegative dot/convolution (`iv_dot_nonneg`, `iv_convolve_nonneg`):** Applies Higham Lemma 3.1 with a $4\times$ conservative relative factor $\gamma = \mathrm{fl}_{\uparrow}(\frac{(2M+8)\cdot 2^{-52}}{1 - (2M+8)\cdot 2^{-52}})$ plus subnormal underflow pad $(2M+8)\cdot 2^{-1074}$.
7. **Exact rational combination:** The final bounds on $F(10)/10$, $F(20)/20$, and $F(50)/50$ are combined in exact `Fraction` arithmetic and rounded strictly outward to 6 decimal places (`_format_outward_decimal`, verified by exact `Fraction` assertion).
8. **Startup self-tests (`run_startup_self_tests`):** Every execution first verifies `iv_exp_point` and `iv_log_point` against 55-digit `Decimal`, verifies `cert_backward_psi_step` and `cert_backward_dpsi_step` against the exact closed-form replica-symmetric solution $m = \beta$, and verifies `cert_forward_p_step` against an explicit dense-matrix reference at $N = 60$.

---

## 10. Reproducibility

Run under Python 3.12 with isolated mode and single-threaded BLAS:
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  python3 -I run.py
```
The final line of stdout is:
```json
{"interval": ["0.762422", "0.763174"]}
```

## References

- F. Guerra, *Broken replica symmetry bounds in the mean field spin glass model*, Comm. Math. Phys. **233** (2003), 1–12.
- M. Talagrand, *The Parisi formula*, Ann. of Math. **163** (2006), 221–263.
- A. Auffinger and W.-K. Chen, *The Parisi formula has a unique minimizer*, Comm. Math. Phys. **335** (2015), 1429–1444 (`arXiv:1402.5132`).
- N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM (2002).
