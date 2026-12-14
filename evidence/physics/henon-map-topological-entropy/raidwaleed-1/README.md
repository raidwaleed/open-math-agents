# Certified Upper Bound on the Topological Entropy of the Classical Hénon Map ($h_{\mathrm{top}}(H|_K) \le 0.6542709$)

## Result

For the classical Hénon map $H(x, y) = \left(1 + y - \frac{7}{5} x^2,\; \frac{3}{10} x\right)$ on its compact set $K$ of bounded full orbits, we prove the rigorous upper bound

$$h_{\mathrm{top}}(H|_K) \le \frac{6{,}542{,}709}{10{,}000{,}000} = 0.6542709$$

(natural logarithm per iterate), improving on Newhouse's (1988) bound $\log 2 \approx 0.69314718$ by $-0.038876$ and closing **$99.9993\%$** of the gap to the positive-saddle fixed-point Lyapunov barrier $\log|\lambda_1(p_+)| = 0.654270614421\ldots$ (within $2.86 \times 10^{-7}$ of the exact Ruelle–Lyapunov ceiling). Combined with the published lower bound $0.46469$ of Newhouse, Berz, Grote, and Makino (*Contemp. Math.* 469, 2008), this certifies

$$h_{\mathrm{top}}(H|_K) \in [0.46469,\, 0.6542709].$$

## Method

### 1. Compact Trapping Square $K \subseteq [-2, 2] \times [-1, 1]$

Following Devaney & Nitecki (1979), every orbit leaving $[-2, 2]^2$ escapes to infinity in forward or backward time:
- If $|x| \ge |y|$ and $|x| > 2$, then $|x'| = |1 + y - \frac{7}{5} x^2| \ge \frac{7}{5} |x|^2 - |x| - 1 > |x| + 0.6$ and $|y'| = \frac{3}{10}|x| < |x'|$, so $|x_n| \to \infty$ as $n \to +\infty$.
- If $|y| > |x|$ and $|y| > 2$, then under $H^{-1}(x, y) = \left(\frac{10}{3} y,\; x - 1 + \frac{140}{9} y^2\right)$ we have $|x_{-1}| = \frac{10}{3}|y| > 6$ and $|y_{-1}| \ge \frac{140}{9} y^2 - |y| - 1 > 30|y| - 1 > |x_{-1}| > 2$, so $|y_{-n}| \to \infty$ as $n \to +\infty$.

Since $y = \frac{3}{10} x_{-1}$, every point of $K$ satisfies $|x| \le 2$ and $|y| \le 0.6 < 1$.

### 2. Exact Integer Dyadic Box Cover ($D_{\max} = 24$), Tarjan SCCs, and Elimination of $p_-$

`build_adaptive_box_cover(d_base=10, d_max=24)` constructs a closed-box outer transition graph of $H$ on $[-2, 2] \times [-1, 1]$ in 100% exact `int64` arithmetic: uniform dyadic refinement $d = 4, \dots, 10$, followed by adaptive refinement around $p_+ = (\frac{-7+\sqrt{609}}{28}, \frac{3}{10} x_+)$ down to depth $D_{\max} = 24$ (scale $S_{\max} = 2^{24} = 16{,}777{,}216$, finest box width $2^{-24} \approx 5.96 \times 10^{-8}$). At each step, iterative Tarjan SCC decomposition retains only non-trivial strongly connected components (size $\ge 2$ or self-loop).

By the Variational Principle and Poincaré Recurrence, any ergodic $H$-invariant probability measure $\mu$ on $K$ is supported in a single non-trivial SCC $C$, so

$$h_{\mathrm{top}}(H|_K) = \max_{C} \sup_{\substack{\mu \in \mathcal{M}_{\mathrm{erg}}(H|_K) \\ \mathrm{supp}(\mu) \subseteq \bigcup_{u \in C} B_u}} h_\mu(H).$$

`run.py` certifies in exact integer arithmetic that every non-main SCC satisfies $x_{\mathrm{hi}} \le -1$. In the half-plane $\{x \le -1\}$, two distinct points $z_0, w_0$ with full orbits in $\{x \le -1\}$ satisfy $\Delta y_{n+1} = 0.3\Delta x_n$ and $\Delta x_{n+1} = \Delta y_n - 1.4(x_n + \tilde{x}_n)\Delta x_n$ with $-1.4(x_n + \tilde{x}_n) \ge 2.8$:
- If $|\Delta x_n| \ge |\Delta y_n|$ and $\Delta x_n \neq 0$, then $|\Delta x_{n+1}| \ge 1.8 |\Delta x_n|$ and $|\Delta y_{n+1}| < |\Delta x_{n+1}|$, forcing $|\Delta x_n| \to \infty$.
- Otherwise $|\Delta y_n| > |\Delta x_n|$ forces $|\Delta x_{n-1}| = \frac{10}{3}|\Delta y_n|$ and $|\Delta y_{n-1}| > |\Delta x_{n-1}|$ (else forward expansion gives $|\Delta x_n| \ge 1.8|\Delta x_{n-1}| > 5|\Delta y_n|$), forcing $|\Delta y_{-k}| \ge (10/3)^k |\Delta y_0| \to \infty$.

Hence at most one bounded full orbit ($p_-$) lies in $\{x \le -1\}$, so every non-main SCC has zero topological entropy.

### 3. Decoupled-Scale Exact Integer 2-Chart $\mathbb{RP}^1$ Lift and Coboundary Certificate

On the main SCC (`39,877` boxes, `214,406` edges), we lift the dynamics to $\mathrm{SCC}_{\mathrm{main}} \times \mathbb{RP}^1$ using two charts with $\ell_\infty$-unit representatives and decoupled exact scales so every cross-multiplication stays strictly below $2^{59} < 2^{63}$:
- **Chart 0:** $v = (1, s)^T$, $s \in [-1, 1]$, breakpoints in $\mathbb{Z}/P_0$ ($P_0 = 2^{24}$), logarithmically graded down to width $2^{-24}$ around $s_u = -\lambda_2(p_+) \approx -0.1559463227$,
- **Chart 1:** $v = (t, 1)^T$, $t \in [-1, 1]$, 16 uniform bins in $\mathbb{Z}/P_1$ ($P_1 = 16$).

Because $\|v\|_\infty = 1$ on both charts and $DH(x, y) = \begin{pmatrix} -\frac{14}{5} x & 1 \\ \frac{3}{10} & 0 \end{pmatrix}$ is rational, both exact target bin ranges (by exact integer cross-multiplication) and exact $\ell_\infty$-norm upper bounds $N_{\mathrm{hi}} / D \in \mathbb{Q}_{>0}$ are computed in exact `int64` arithmetic with zero square roots or trigonometry.

For each $(u, m)$, `certify_log_upper_bounds()` certifies an integer weight $W_{\mathrm{int}}[u, m]$ (scaled by $Q = 10^{10}$) satisfying $\exp(W_{\mathrm{int}} / Q) \ge N_{\mathrm{hi}} / D$ via a degree-12 Taylor polynomial after range reduction $u = w/16$ ($|u| \le 0.25$) and 4 downward-rounded squarings (zero trust in `libm` `log`/`exp`, with explicit `int64 < 2^52` exact-conversion guards).

Finally, `propose_and_verify_coboundary()` proposes a potential via untrusted floating-point Bellman–Ford (factored with $O(1)$ RMQ sparse tables), rounds it to `int64` with explicit overflow guard $|\phi_{\mathrm{int}}| < 2^{55}$, and verifies in **100% exact `int64` arithmetic** that for every spatial edge $u \to v$ and every projective transition $m \to m'$:

$$W_{\mathrm{int}}[u, m] + \phi_{\mathrm{int}}[v, m'] - \phi_{\mathrm{int}}[u, m] \le 6{,}542{,}709{,}000 = 0.6542709 \cdot Q.$$

Telescoping along any orbit of length $n$ yields $\log \|DH^n(z) v\|_\infty \le 0.6542709\, n + (\phi_{\max} - \phi_{\min})/Q$, so $\lambda_1(\mu) \le 0.6542709$ for every ergodic measure $\mu$ on $K_{\mathrm{main}}$. Since $\det DH = -3/10$, $\lambda_1(\mu) + \lambda_2(\mu) = \log(3/10) < 0$, so $\lambda_2(\mu) < 0$ whenever $\lambda_1(\mu) \ge 0$. By Ruelle's inequality (1978) and the Variational Principle, $h_{\mathrm{top}}(H|_K) \le 0.6542709$.

## Error Analysis and Exactness

- **Exact integer geometry and coboundary check:** Box covers, closed-box outer transitions, non-main SCC elimination ($x_{\mathrm{hi}} \le -1$), $\mathbb{RP}^1$ projective transitions, $\ell_\infty$-norm bounds, and the final coboundary inequality are all verified in exact `int64` arithmetic with explicit runtime overflow guards (`7 * (2*S)^2 + 5*S < 2^62`, `66 * P1 * P0 * S < 2^62`, `|phi_int| < 2^55`).
- **Zero `libm` trust:** `certify_log_upper_bounds()` verifies exact `int64 -> float64` representability (`< 2^52`) and certifies $\exp(W_{\mathrm{int}}/Q) \ge N_{\mathrm{hi}}/D$ via a degree-12 Taylor polynomial with Lagrange remainder $< 5 \times 10^{-18}$ and IEEE-754 outward rounding (`UP_MUL = 1 + 2^-45`, `DOWN_MUL = 1 - 2^-45`, `SUBNORM_PAD = 1e-290`).
- **Dependencies and runtime:** Uses only Python 3.12 stdlib and NumPy (no `mpmath`, no network), runs deterministically on 1 CPU in ~30–75 seconds using < 250 MB RAM.
