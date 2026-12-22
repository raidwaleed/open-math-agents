# Certified Converse-KAM Upper Bound for the Chirikov–Taylor Standard Map ($K^* \le 0.971640$)

## Result

We prove rigorously that the Chirikov–Taylor standard map

$$T_K(\theta, p) = (\theta + p' \bmod 2\pi,\; p'), \qquad p' = p + K\sin\theta$$

has **no rotational invariant circle (RIC)** for any parameter $K \in [0.971640,\, 63/64]$. Combined with MacKay and Percival (1985) (no RIC for $K \ge 63/64 = 0.984375$) and Figueras, Haro, and Luque (2017) (existence of the golden-mean RIC up to $K = 0.9716$), this certifies

$$K^* \in [0.9716,\, 0.971640].$$

This narrows the rigorous enclosure width of $K^*$ to $4.0 \times 10^{-5}$ — a **$319.4\times$ reduction** relative to $[0.9716,\, 63/64]$, a **$10\times$ reduction** relative to $[0.9716,\, 0.9720]$, and closes **$99.964\%$** of the gap from $63/64$ to Greene's conjectured threshold $K_G \approx 0.9716354$ (reaching within $4.6 \times 10^{-6}$ of $K_G$).

## Method: Sheared Birkhoff Cone-Crossing with Double-Double TM6/TM5, Single Shared Degree-4 Polynomial Frame, Exact $\phi$-Renormalization, and Concave-Quadratic Upper Bounding

### 1. Symmetry Reduction and Division-Free Cone-Crossing

1. **Vertical $2\pi$-periodicity and inversion symmetry:** $T_K(\theta, p + 2\pi) = T_K(\theta, p) + (0, 2\pi)$ and $I(\theta, p) = (-\theta, -p)$ commutes with $T_K$. Hence $T_K$ has an RIC iff an RIC passes through $(\pi, p_0)$ for some $p_0 \in [0, \pi]$.
2. **Time-reversal symmetry:** $R(\theta, p) = (-\theta, p + K\sin\theta)$ satisfies $R \circ T_K = T_K^{-1} \circ R$, $R^2 = \mathrm{id}$, and fixes every point $(\pi, p_0)$. Since $DR(\pi, p_0)$ maps slope $m$ to $K - m$, if any RIC passes through $(\pi, p_0)$, then either it or its $R$-image has a right/left secant limit slope $m_0^* \le K/2$ at $(\pi, p_0)$.
3. **Division-free forward criterion:** Initializing $v_0 = (\delta\theta_0, \delta p_0)^T = (1, K/2)^T$ and iterating
   $$\delta p_{k+1} = \delta p_k + K\cos(\theta_k)\,\delta\theta_k, \qquad \delta\theta_{k+1} = \delta\theta_k + \delta p_{k+1},$$
   if $\delta\theta_k \le 0$ for some $k \ge 1$, then at the least index $m \le k$ with $\delta\theta_m \le 0$ we have $m^*_{m-1} \le \delta p_{m-1}/\delta\theta_{m-1} \le -(1 + K\cos\theta_{m-1})$, contradicting Birkhoff's theorem. Thus no RIC passes through $(\pi, p_0)$.

### 2. Exact Dyadic Parameter Shear and Rational Domain Coverage

Near $K = 0.971640$, the golden-cantorus cone-crossing peak on $\theta = \pi$ drifts linearly with $K$ at slope $dp/dK \approx 0.120603$. Introducing the exact IEEE-754 binary64 dyadic shear

$$p = \tilde{p} + c_0 (K - K_{\mathrm{ref}}), \qquad c_0 = \frac{2023383}{2^{24}} = 0.12060302495956421, \qquad K_{\mathrm{ref}} = 0.971640,$$

tracks the golden ridge within $5 \times 10^{-13}$ over $[0.9716400, 0.9716415]$ and within $2.5 \times 10^{-11}$ over $[0.971640, 0.971655]$. Exact `fractions.Fraction` checks at startup verify that $[k_{\mathrm{start}}, 63/64] \times [\tilde{p}_{\min}, \tilde{p}_{\max}]$ covers $[0.971640, 63/64] \times [0, \pi]$ (using outward `nextafter` endpoints and certified $\pi_{\mathrm{hi}}$) and that the disjoint union of all Stage-1, Stage-2, and Stage-3 boxes has exact rational total area identically equal to $(k_{\mathrm{end}} - k_{\mathrm{start}})(\tilde{p}_{\max} - \tilde{p}_{\min})$.

### 3. Single Shared Degree-4 Polynomial Frame (Shared-PF4) + Exact $\phi$-Renormalization

At $K = 0.971640$, cone-crossing along the golden cantorus requires up to $k \approx 142{,}000$ iterates. To prevent both constant-frame wrapping feedback and parallel drift of the polynomial frame over $1.4 \times 10^5$ steps, Stage 3 encloses both the orbit remainder and the tangent remainder in a **single shared degree-4 polynomial-dependent frame** (since both remainders evolve under the identical linearized Jacobian $J_k(\epsilon)$ starting from $(1, 0)^T$):

$$R_k(\epsilon) \in v_k(\epsilon)\,[-r_{1,k}, r_{1,k}] + q_k^\perp\,[-r_{2,k}, r_{2,k}], \qquad v_k(\epsilon) = q_k + \sum_{1 \le |\alpha| \le 4} s_{\alpha,k}\,\epsilon^\alpha,$$

where $q_k^\perp = (-q_{2,k}, q_{1,k}) \perp q_k$:

1. **Degree-4 frame propagation:** Under $J_k(\epsilon) = \begin{pmatrix} 1 + c(\epsilon) & 1 \\ c(\epsilon) & 1 \end{pmatrix}$ with $c(\epsilon) = K(\epsilon)\cos(\theta_0 + P(\epsilon))$ expanded to degree 5, the dominant expanding column $J_k(\epsilon) v_k(\epsilon) = L_k v_{k+1}(\epsilon) + \text{err}_{\ge 5}(\epsilon)$ is propagated analytically through degree 4, suppressing transverse leakage into $r_2$ to $O(d^5 r_1)$.
2. **Exact $\phi$-renormalization:** Whenever the parallel frame component $\sigma_1 \ge \sup_\epsilon |q_k \cdot s_k(\epsilon)|$ exceeds $0.08$, writing $q_k \cdot s_k = \phi(\epsilon)$ and $q_k^\perp \cdot s_k = \psi(\epsilon)$ yields the exact identity
   $$v_k(\epsilon) = (1 + \phi(\epsilon))\bigl(q_k + \tilde\psi(\epsilon)\,q_k^\perp\bigr) + \bigl(\psi(\epsilon) - (1+\phi(\epsilon))\tilde\psi(\epsilon)\bigr) q_k^\perp + (1 - \|q_k\|_2^2)\,s_k(\epsilon),$$
   where $\tilde\psi$ is the degree-4 truncated quotient $\psi / (1 + \phi)$. Absorbing $1 + \|\phi\|_1 + q_{\mathrm{err}}$ into $r_1$ (and $vr_1$) and the exact degree $\ge 5$ remainder + $q_{\mathrm{err}}$ into $r_2$ (and $vr_2$) resets $\sigma_1 \to 0$ cleanly while preserving rigorous inclusion.
3. **Exact concave-quadratic & even-monomial upper bound on $\delta\theta_k$:** On boxes where $\delta\theta_{0,h} < -r_{\delta\theta}$, the degree-5 Taylor model $\delta\theta_k(x, y)$ over $[-1, 1]^2$ is upper-bounded without over-approximating negative curvature along the golden ridge:
   - Negative even-even degree-4 monomials ($x^4, x^2y^2, y^4$) contribute $\max(0, c_\alpha)$ instead of $|c_\alpha|$.
   - For $b x + a x^2$ with $a < 0$ (and identically for $y$), we use the exact concave maximum $\min(|b|,\, b^2/(-4a))$ (or $|b| + a$ when $|b| \ge -2a$), outward-rounded to $+\infty$.
4. **Unified C-contiguous continuous-refill stream:** Stage 1 (`f64` TM1 + QR, outer cylinder), Stage 2 (`f64` TM2 + QR, $K \ge 0.9722$ and shoulders), and Stage 3 (DD0-TM6 orbit / TM5 tangent + Shared-PF4 in a continuous slot-refill stream with C-contiguous compaction and targeted pass-0 refinement around the primary and secondary resonances) certify all 106,214 boxes across $[0.971640, 63/64]$ in a single deterministic 1-CPU pass.

## Error Analysis and Rigor

- **Exact $\pi$ and zero-`libm` double-double trig:** `build_pi_and_trig_table()` computes $\pi$ to $160$ bits via Machin's formula in pure integer arithmetic (`pi_hi_rat = (pi_int + 2048) / 2^160` provably upper-bounds $\pi$), verifies double-double $\pi$ and $2\pi$ accuracy ($< 2^{-102}$), constructs an $N = 8192$ double-double $(\sin, \cos)$ table via a 160-bit fixed-point rotation recurrence, verifies quarter-turn and eighth-turn closure against direct Taylor series, verifies unitarity $|\sin^2 + \cos^2 - 1| < 10^{-27}$ across all $8{,}193$ entries, and checks `trig_center_dd` ($< 10^{-26}$) and `trig_center_f64` ($< 10^{-13}$) against 35-term exact rational Taylor series at startup. Every call runtime-verifies $|r_h| \le 4.2 \times 10^{-4}$ and $|r_l| \le 10^{-19}$.
- **Startup polynomial-power verification:** `_verify_tm6_powers_startup()` checks all unrolled degree-6 polynomial power formulas ($P^2 \dots P^6$) against direct exact Cauchy monomial convolution to $< 10^{-15}$ before certification begins.
- **Cancellation-free IEEE-754 outward rounding:** Every rounding bound sums absolute values of operands (including explicit dot-product cancellation padding and dropped low-order DD parts), multiplies positive upper bounds by `UP_MUL = 1 + 2^-45` plus `SUBNORM_PAD = 1e-290`, uses runtime `check()` (never `assert`, safe under `python -O`), verifies finiteness and `denom > 0.5`, `s_lo > 0.5`, `L > 0` before accepting any kill, and rescales tangent vectors strictly by exact powers of two (`2^-20`).
- **Reproducibility:** Uses only Python 3.12 stdlib + core NumPy (`OPENBLAS_NUM_THREADS=1` etc. set before importing `numpy`, zero `mpmath`, zero `libm` trig, zero `__pycache__/`). Verified in the exact CI `physics-sandbox-amd64` Docker container (`--cpus 1 --memory 2g --network none --read-only`, `timeout 600 python -I run.py`): exit `0`, wall time `~400s`, peak RSS `~68 MiB`.
