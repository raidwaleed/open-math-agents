# Certified Converse-KAM Upper Bound for the Chirikov–Taylor Standard Map ($K^* \le 0.971650$)

## Result

We prove rigorously that the Chirikov–Taylor standard map

$$T_K(\theta, p) = (\theta + p' \bmod 2\pi,\; p'), \qquad p' = p + K\sin\theta$$

has **no rotational invariant circle (RIC)** for any parameter $K \in [0.971650,\, 63/64]$. Combined with MacKay and Percival (1985) (no RIC for $K \ge 63/64 = 0.984375$) and Figueras, Haro, and Luque (2017) (existence of the golden-mean RIC up to $K = 0.9716$), this certifies

$$K^* \in [0.9716,\, 0.971650].$$

This narrows the rigorous enclosure width of $K^*$ to $5 \times 10^{-5}$ — a **$255.5\times$ reduction** relative to $[0.9716,\, 63/64]$, an **$8\times$ reduction** relative to $[0.9716,\, 0.9720]$, and closes **$99.89\%$** of the gap from $63/64$ to Greene's conjectured threshold $K_G \approx 0.9716354$ (reaching within $1.46 \times 10^{-5}$ of $K_G$, and strictly settling the yes/no question $K^* \le 0.9718$ with a factor-of-$4$ margin).

## Method: Sheared Birkhoff Cone-Crossing with Double-Double TM5/TM4 and Degree-2 Polynomial-Frame Remainder Enclosure

### 1. Symmetry Reduction and Division-Free Cone-Crossing

1. **Vertical $2\pi$-periodicity and inversion symmetry:** $T_K(\theta, p + 2\pi) = T_K(\theta, p) + (0, 2\pi)$ and $I(\theta, p) = (-\theta, -p)$ commutes with $T_K$. Hence $T_K$ has an RIC iff an RIC passes through $(\pi, p_0)$ for some $p_0 \in [0, \pi]$.
2. **Time-reversal symmetry:** $R(\theta, p) = (-\theta, p + K\sin\theta)$ satisfies $R \circ T_K = T_K^{-1} \circ R$, $R^2 = \mathrm{id}$, and fixes every point $(\pi, p_0)$. Since $DR(\pi, p_0)$ maps slope $m$ to $K - m$, if any RIC passes through $(\pi, p_0)$, then either it or its $R$-image has a right/left secant limit slope $m_0^* \le K/2$ at $(\pi, p_0)$.
3. **Division-free forward criterion:** Initializing $v_0 = (\delta\theta_0, \delta p_0)^T = (1, K/2)^T$ and iterating
   $$\delta p_{k+1} = \delta p_k + K\cos(\theta_k)\,\delta\theta_k, \qquad \delta\theta_{k+1} = \delta\theta_k + \delta p_{k+1},$$
   if $\delta\theta_k \le 0$ for some $k \ge 1$, then at the least index $m \le k$ with $\delta\theta_m \le 0$ we have $m^*_{m-1} \le \delta p_{m-1}/\delta\theta_{m-1} \le -(1 + K\cos\theta_{m-1})$, contradicting Birkhoff's theorem. Thus no RIC passes through $(\pi, p_0)$.

### 2. Exact Dyadic Parameter Shear

Near $K = 0.971650$, the golden-cantorus cone-crossing peak on $\theta = \pi$ drifts linearly with $K$ at slope $dp/dK \approx 0.120604$. Introducing the exact IEEE-754 binary64 dyadic shear

$$p = \tilde{p} + c_0 (K - K_{\mathrm{ref}}), \qquad c_0 = \frac{2023400}{2^{24}} = 0.12060403823852539, \qquad K_{\mathrm{ref}} = 0.971650,$$

keeps the golden ridge within $[-2.1 \times 10^{-10}, +1.7 \times 10^{-10}]$ of $\tilde{p}_c \approx 2.545188762387113$ across $[0.971650, 0.971695]$. Exact `fractions.Fraction` checks verify that $[k_{\mathrm{start}}, 63/64] \times [\tilde{p}_{\min}, \tilde{p}_{\max}]$ covers $[0.971650, 63/64] \times [0, \pi]$ and that the disjoint union of all Stage-1, Stage-2, and Stage-3 boxes has exact rational total area equal to $(k_{\mathrm{end}} - k_{\mathrm{start}})(\tilde{p}_{\max} - \tilde{p}_{\min})$.

### 3. Degree-2 Polynomial-Frame Remainder Enclosure (Eliminating Wrapping Feedback)

At $K = 0.971650$, cone-crossing along the golden ridge requires up to $k \approx 40{,}300$ iterates. Standard Taylor models with a constant Lohner QR remainder frame $Q_k[-r_1, r_1] \times [-r_2, r_2]$ suffer from an exponential feedback loop: the $\epsilon$-dependent linearization error $(K(\epsilon)\cos(\theta_0 + P(\epsilon)) - k_0\cos\theta_0) R_\theta = O(d_1 r_1)$ is injected into the contracting component $r_2$, creating a spurious Lyapunov growth rate $\sim \sqrt{d_1}$ per step that forces exponentially tiny boxes regardless of Taylor degree.

To eliminate this feedback, Stage 3 encloses both the orbit remainder and the tangent remainder in a **degree-2 polynomial-dependent frame**:

$$R_k(\epsilon) \in v_k(\epsilon)\,[-r_{1,k}, r_{1,k}] + q_k^\perp\,[-r_{2,k}, r_{2,k}], \qquad v_k(\epsilon) = q_k + \sum_{1 \le |\alpha| \le 2} s_{\alpha,k}\,\epsilon^\alpha,$$

where $q_k^\perp = (-q_{2,k}, q_{1,k}) \perp q_k$. Under $J_k(\epsilon) = \begin{pmatrix} 1 + c(\epsilon) & 1 \\ c(\epsilon) & 1 \end{pmatrix}$ with $c(\epsilon) = K(\epsilon)\cos(\theta_0 + P(\epsilon))$ expanded to degree 2 in $\epsilon$:

1. The dominant expanding column $J_k(\epsilon) v_k(\epsilon) = L_k v_{k+1}(\epsilon) + \text{err}_{\ge 3}(\epsilon)$ is propagated analytically through degree 2, reducing transverse leakage into $r_2$ from $O(d_1 r_1)$ to $O((d_1 \|s_2\| + d_2 \|s\| + d_3) r_1)$ — a $\sim 10^5\times$ reduction.
2. Any residual vector $\Delta$ is decomposed rigorously in $\{v_{k+1}(\epsilon), q_{k+1}^\perp\}$ via exact inner products: with $s_0 = \|q_{k+1}\|_2^2 \ge \mathrm{sv}_{\mathrm{lo}}$, $\sigma_1 \ge \sup_\epsilon |q_{k+1}\cdot s_{k+1}(\epsilon)|$, $\sigma_2 \ge \sup_\epsilon |q_{k+1}^\perp\cdot s_{k+1}(\epsilon)|$, and $\mathrm{denom} = s_0 - \sigma_1 > 0.5$ (runtime-verified at every step), $\Delta = \alpha v_{k+1}(\epsilon) + \beta q_{k+1}^\perp$ satisfies
   $$|\alpha| \le \frac{|q_{k+1}\cdot\Delta|}{\mathrm{denom}}, \qquad |\beta| \le \frac{|q_{k+1}^\perp\cdot\Delta| + |\alpha|\sigma_2}{\mathrm{sv}_{\mathrm{lo}}}.$$

Combined with double-double centers $(\theta_0, p_0, \delta\theta_0, \delta p_0)$ and vectorized float64 degree-5 (orbit) / degree-4 (tangent) Taylor models, this permits boxes $\sim 100\times$ larger in area than constant-frame TM4 and certifies $[0.971650, 63/64]$ in a single-CPU run of ~4.5 minutes.

## Error Analysis and Rigor

- **Exact $\pi$ and zero-`libm` double-double trig:** `build_pi_and_trig_table()` certifies $\pi_{\mathrm{lo}} < \pi < \pi_{\mathrm{hi}}$ to $< 10^{-40}$ via Machin's formula in `fractions.Fraction`, constructs a 32,768-entry double-double $(\sin, \cos)$ table via a 130-bit fixed-point orthogonal rotation recurrence, checks quarter-turn closure ($< 2^{-112}$) and table unitarity $\sin^2 + \cos^2 = 1$ ($< 10^{-29}$) across all 32,769 entries, and verifies `trig_center_dd` and `trig_center_f64` against 45-term rational Taylor series at startup. Every call runtime-verifies $|r_h| \le 1.2\times 10^{-4}$ and $|r_l| \le 10^{-19}$ (proving $|\text{err}_{\mathrm{DD}}| < 10^{-27}$ and $|\text{err}_{\mathrm{f64}}| < 2\times 10^{-15}$).
- **Cancellation-free IEEE-754 outward rounding:** Every rounding bound sums absolute values of operands (including explicit dot-product cancellation padding and dropped low-order DD terms `|kc0l|`, `|s0l|`, `|c0l|`, `|k0l|`), multiplies positive upper bounds by `UP_MUL = 1 + 2^-45` plus `SUBNORM_PAD = 1e-290`, uses `check()` (never `assert`, safe under `python -O`), checks finiteness and `denom > 0.5`, `sv_lo > 0.5`, `L > 0` before accepting any kill, and uses exact power-of-2 tangent rescaling (`2^-20`).
- **Exact domain coverage:** Verified in `fractions.Fraction` at startup that all partitions are strictly ordered, contiguous, and have total rational area identically equal to $(k_{\mathrm{end}} - k_{\mathrm{start}})(\tilde{p}_{\max} - \tilde{p}_{\min})$.
- **Reproducibility:** Uses only Python 3.12 stdlib + core NumPy (~75 KB script, zero `mpmath`, zero `libm` trig, deterministic on 1 CPU in ~4.5 minutes).
