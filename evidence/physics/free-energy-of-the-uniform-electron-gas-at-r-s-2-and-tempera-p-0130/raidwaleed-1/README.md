# Certified Two-Sided Enclosure of the Free Energy of the 3D Uniform Electron Gas at $r_s = 2$, $\theta = 1$

## Claim

Let $f$ be the thermodynamic-limit free energy per electron (in Hartree atomic units) of the 3D spin-unpolarised uniform electron gas at Wigner–Seitz radius $r_s = 2$ and reduced temperature $\theta = k_B T / E_F = 1$:
$$n = \frac{3}{4\pi r_s^3} = \frac{3}{32\pi}, \qquad k_F = (3\pi^2 n)^{1/3}, \qquad k_B T = E_F = \frac{k_F^2}{2}, \qquad \beta = \frac{1}{k_B T}, \qquad \lambda_T = \sqrt{2\pi\beta}.$$

We prove rigorously in the thermodynamic limit ($N, V \to \infty$, $N/V = n$, $N/2$ electrons of each spin):
$$f \in \bigl[-0.9136877,\; -0.6221354\bigr] \quad \text{Hartree}$$
(interval width $0.2915523$ Hartree).

Both endpoints are proved analytically in the thermodynamic limit and evaluated by `run.py` using purely deterministic, outward-rounded interval arithmetic (`mpmath.iv` at 40 decimal digits plus IEEE-754 float64 directed rounding via `nextafter`, Higham summation/matmul rounding factors, verified range-reduced Taylor polynomials for `exp`/`log`, and squaring/cubing certificates for `sqrt`/`cbrt`). No Monte Carlo sampling, no uncertified quadrature, and no unverified `libm` transcendental calls enter the proof.

---

## 1. Proof of the Lower Bound ($f \ge -0.9136877$)

Fix $N$ even ($N/2$ spin-$\uparrow$ and $N/2$ spin-$\downarrow$ electrons) in a periodic cubic torus $\Lambda = (\mathbb{R} / L_{\mathrm{box}}\mathbb{Z})^3$ of volume $V = L_{\mathrm{box}}^3$, with $L_{\mathrm{box}} = M L$ for an integer $M \in \mathbb{N}$ and fixed cell side $L = 39/10$ ($v = L^3$), taking $M \to \infty$ with $N = 2 \lfloor n V / 2 \rfloor$ so $N/V \to n$ and $L_{\mathrm{box}} > \max(4R, 2L)$ for smearing radius $R = 29/10$.

### Step 1.1: Golden–Thompson inequality on the antisymmetric canonical sector
The Hamiltonian $H_N = T_N + V_N$ acts on $\mathcal{H}_{N/2, N/2} = \bigwedge^{N/2} L^2(\Lambda) \otimes \bigwedge^{N/2} L^2(\Lambda)$, where $T_N = -\frac{1}{2}\sum_{i=1}^N \Delta_i \ge 0$ and $V_N$ is the periodic neutral Ewald potential, which is bounded below by $-N C(R)$ (Step 1.2). Since the antisymmetrization projector $P_-$ commutes with both $T_N$ and $V_N$, the Golden–Thompson inequality holds on $\mathcal{H}_{N/2, N/2}$:
$$Z_N(\beta) = \operatorname{Tr}_{\mathcal{H}_{N/2, N/2}}\!\bigl(e^{-\beta(T_N + V_N)}\bigr) \le \operatorname{Tr}_{\mathcal{H}_{N/2, N/2}}\!\bigl(e^{-\beta T_N} e^{-\beta V_N}\bigr).$$
In position representation, the integral kernel of $e^{-\beta T_1}$ on $\Lambda$ is the periodic heat kernel
$$G_{\beta, L_{\mathrm{box}}}(x) = \sum_{m \in \mathbb{Z}^3} G_\beta(x + m L_{\mathrm{box}}), \qquad G_\beta(x) = \lambda_T^{-3} e^{-|x|^2 / (2\beta)},$$
whose Fourier coefficients on $\frac{2\pi}{L_{\mathrm{box}}}\mathbb{Z}^3$ are $e^{-\beta |k|^2/2} > 0$. Hence for every configuration $R = (r_1^\uparrow, \dots, r_{N/2}^\uparrow, r_1^\downarrow, \dots, r_{N/2}^\downarrow) \in \Lambda^N$, the Gram matrices $G^\uparrow_{ij} = G_{\beta, L_{\mathrm{box}}}(r_i^\uparrow - r_j^\uparrow)$ and $G^\downarrow_{ij} = G_{\beta, L_{\mathrm{box}}}(r_i^\downarrow - r_j^\downarrow)$ are real symmetric positive semidefinite, and
$$Z_N(\beta) \le \frac{1}{(N/2)!^2} \int_{\Lambda^N} \det(G^\uparrow)\det(G^\downarrow)\,e^{-\beta V_N(R)}\,dR.$$

### Step 1.2: Exact Onsager–Ewald uniform-ball smearing identity
Let $W_\Lambda(r) = \frac{1}{V}\sum_{k \ne 0} \frac{4\pi}{|k|^2} e^{i k \cdot r}$ be the periodic zero-mean Ewald Coulomb kernel on $\Lambda$, which decomposes locally near $0$ as $W_\Lambda(r) = \frac{1}{|r|} + w_{\mathrm{reg}}(r)$ with $\Delta w_{\mathrm{reg}}(r) = \frac{4\pi}{V}$ identically on $\Lambda$ (from $-\Delta W_\Lambda = 4\pi(\delta_0 - V^{-1})$). The Ewald energy of $N$ electrons with uniform neutralizing background $n_N = N/V$ is
$$V_N(R) = \frac{1}{2}\sum_{i \ne j} W_\Lambda(r_i - r_j) + \frac{N}{2} w_{\mathrm{reg}}(0).$$
Let $\mu_R(x) = \frac{3}{4\pi R^3}\mathbf{1}_{|x| < R}$ be the uniform probability distribution on the ball of radius $R$ (embedded in $\Lambda$ once $2R < L_{\mathrm{box}}$), and set $\rho_{\mathrm{sm}}(x) = \sum_{i=1}^N \mu_R(x - r_i) - n_N$. Because $\widehat{W}_\Lambda(k) = \frac{4\pi}{|k|^2} > 0$ for all $k \ne 0$ and $\int_\Lambda W_\Lambda = 0$,
$$0 \le \frac{1}{2}\iint_{\Lambda^2} \rho_{\mathrm{sm}}(x) W_\Lambda(x - y) \rho_{\mathrm{sm}}(y)\,dx\,dy = \frac{1}{2}\sum_{i,j=1}^N \phi_R(r_i - r_j), \qquad \phi_R := W_\Lambda * \mu_R * \mu_R.$$
Since $\Delta w_{\mathrm{reg}} = \frac{4\pi}{V}$ is constant, the Poisson mean-value identity on a ball of radius $R$ ($\mathbb{E}_{X \sim \mu_R}[|X|^2] = \frac{3}{5}R^2$) gives $(w_{\mathrm{reg}} * \mu_R * \mu_R)(r) = w_{\mathrm{reg}}(r) + \frac{4\pi R^2}{5V}$ identically. For the singular part $\frac{1}{|r|}$, Newton's shell theorem yields the exact closed-form radial convolution $\bigl(\frac{1}{|\cdot|} * \mu_R * \mu_R\bigr)(r) = \frac{1}{r}$ for $r \ge 2R$, and for $u = r/(2R) \in [0, 1]$:
$$\left(\frac{1}{|\cdot|} * \mu_R * \mu_R\right)(r) = \frac{1}{R}\left(\frac{6}{5} - 2 u^2 + \frac{3}{2} u^3 - \frac{1}{5} u^5\right),$$
in particular $\frac{6}{5R}$ at $r = 0$. Define the short-range residual pair potential
$$g_R(r) := \frac{1}{r} - \left(\frac{1}{|\cdot|} * \mu_R * \mu_R\right)(r) = \begin{cases} \dfrac{1}{r} - \dfrac{1}{R}\!\left(\dfrac{6}{5} - 2u^2 + \dfrac{3}{2}u^3 - \dfrac{1}{5}u^5\right), & 0 < r < 2R,\\[6pt] 0, & r \ge 2R. \end{cases}$$
Differentiating on $(0, 2R)$ gives
$$g_R'(r) = -\frac{1}{4 R^2 u^2}(1 - u)^3\bigl(1 + 3u + 6u^2 + 2u^3\bigr) < 0,$$
so $g_R$ is strictly positive and strictly decreasing on $(0, 2R)$ and vanishes continuously at $r = 2R$. Subtracting $\frac{1}{2}\langle \rho_{\mathrm{sm}}, W_\Lambda \rho_{\mathrm{sm}} \rangle \ge 0$ from $V_N(R)$ yields the exact identity (with zero finite-size error for every $L_{\mathrm{box}} > 4R$):
$$V_N(R) \ge \frac{1}{2}\sum_{i \ne j} g_R(|r_i - r_j|_{\mathrm{per}}) - \frac{N(N-1)}{2}\frac{4\pi R^2}{5V} - \frac{N}{2}\left(\frac{6}{5R} + \frac{4\pi R^2}{5V}\right) = \sum_{1 \le i < j \le N} g_R(|r_i - r_j|_{\mathrm{per}}) - N C_N(R),$$
where $C_N(R) = \frac{3}{5R} + \frac{2\pi n_N R^2}{5} \to C(R) := \frac{3}{5R} + \frac{3 R^2}{10 r_s^3}$ as $N/V \to n$.

### Step 1.3: Random-shift disjoint-cube tiling, Jensen, Fischer, and grand-canonical bound
Since $g_R \ge 0$, discarding pairs with $|r_i - r_j|_{\mathrm{per}, \infty} \ge L$ only decreases the pair repulsion. For a uniformly random shift $a \in [0, L)^3$, partition $\Lambda$ into $M^3$ disjoint cubes $B_\alpha(a) = (a + L \alpha + [0, L)^3) \bmod L_{\mathrm{box}}$ ($\alpha \in \{0, \dots, M-1\}^3$). Any pair $(r_i, r_j)$ with $|r_i - r_j|_{\mathrm{per},\infty} < L$ falls inside the same cube $B_\alpha(a)$ with exact probability
$$w_L(r_i - r_j) := \prod_{d=1}^3 \left(1 - \frac{|(r_i - r_j)_{\mathrm{per}, d}|}{L}\right) > 0.$$
Setting $h(r) := g_R(|r|_{\mathrm{per}}) / w_L(r)$ for $|r|_{\mathrm{per},\infty} < L$, we obtain the exact identity
$$\sum_{i < j} g_R(|r_i - r_j|_{\mathrm{per}})\,\mathbf{1}_{|r_i - r_j|_{\mathrm{per},\infty} < L} = \mathbb{E}_{a \in [0, L)^3}\!\left[\sum_{\alpha} \sum_{\substack{i < j \\ r_i, r_j \in B_\alpha(a)}} h(r_i - r_j)\right].$$
Applying Jensen's inequality to the convex function $t \mapsto e^{-\beta t}$, Fischer's inequality $\det(G^\sigma) \le \prod_\alpha \det(G^\sigma|_{B_\alpha(a)})$ to the PSD Gram matrices, Fubini's theorem, and translation invariance on $\Lambda$ (which eliminates $\mathbb{E}_a$ by fixing $a = 0$), then summing over cell occupancies $(p_\alpha, q_\alpha)$ with $\sum_\alpha p_\alpha = \sum_\alpha q_\alpha = N/2$ yields
$$e^{-\beta N C_N(R)} Z_N(\beta) \le \bigl(G_{\beta, L_{\mathrm{box}}}(0)\bigr)^N \sum_{\substack{\sum p_\alpha = N/2 \\ \sum q_\alpha = N/2}} \prod_{\alpha=1}^{M^3} \frac{v^{p_\alpha + q_\alpha}}{p_\alpha!\,q_\alpha!} Q_{p_\alpha, q_\alpha}^{(L_{\mathrm{box}})},$$
where $B = [0, L)^3$, $K^{(L_{\mathrm{box}})}_{ij} = G_{\beta, L_{\mathrm{box}}}(r_i - r_j) / G_{\beta, L_{\mathrm{box}}}(0)$, and
$$Q_{p, q}^{(L_{\mathrm{box}})} := \frac{1}{v^{p+q}} \int_{B^{p+q}} \det\!\bigl(K^{(L_{\mathrm{box}})\,\uparrow}\bigr)\det\!\bigl(K^{(L_{\mathrm{box}})\,\downarrow}\bigr) \exp\!\left(-\beta \sum_{1 \le a < b \le p+q} h(r_a - r_b)\right) dR \in [0, 1].$$
Multiplying and dividing by $x^N$ for any fugacity $x > 0$ and dropping the global occupancy constraints (all terms are nonnegative) gives the grand-canonical upper bound
$$e^{-\beta N C_N(R)} Z_N(\beta) \le \left(\frac{v G_{\beta, L_{\mathrm{box}}}(0)}{x}\right)^N \left(\Xi_B^{(L_{\mathrm{box}})}(x)\right)^{M^3}, \qquad \Xi_B^{(L_{\mathrm{box}})}(x) := \sum_{p, q \ge 0} \frac{x^{p+q}}{p!\,q!} Q_{p, q}^{(L_{\mathrm{box}})}.$$
As $M \to \infty$ ($L_{\mathrm{box}} = M L \to \infty$), $G_{\beta, L_{\mathrm{box}}}(0) \to \lambda_T^{-3}$ and $K^{(L_{\mathrm{box}})}(r) \to e^{-|r|^2 / (2\beta)}$ uniformly on $B - B$, so $Q_{p,q}^{(L_{\mathrm{box}})} \to Q_{p,q}^{(\infty)}$ for every $(p, q)$. Since $0 \le Q_{p,q}^{(L_{\mathrm{box}})} \le 1$ and $\sum_{p,q} \frac{x^{p+q}}{p!q!} = e^{2x} < \infty$, dominated convergence yields $\Xi_B^{(L_{\mathrm{box}})}(x) \to \Xi_B^{(\infty)}(x)$. Taking $-\frac{T}{N}\ln(\cdot)$ and passing to the thermodynamic limit ($M^3 / N \to 1/(n v)$) proves:
$$f \ge -C(R) + T \ln\!\left(\frac{x \lambda_T^3}{v}\right) - \frac{T}{n v} \ln \Xi_B^{(\infty)}(x).$$

### Step 1.4: Rigorous upper bounds on all cluster integrals $Q_{p,q}^{(\infty)}$
Let $F(r) := 1 - e^{-|r|^2/\beta} \in [0, 1]$ and $K_{ij} = e^{-|r_i - r_j|^2/(2\beta)}$ ($K_{ii} = 1$). By Hadamard/Fischer inequalities on the PSD matrix $K$:
- $p = 2$: $\det(K_{2\times 2}) = F(r_1 - r_2)$.
- $p = 3$: $\det(K_{3\times 3}) \le F(r_i - r_j)$ for each of the 3 pairs, so $\det(K_{3\times 3}) \le (F_{12} F_{13} F_{23})^{1/3}$.
- $p = 4$: $\det(K_{4\times 4}) \le F(r_i - r_j) F(r_k - r_l)$ for each of the 3 perfect matchings, so $\det(K_{4\times 4}) \le \prod_{1\le i<j\le 4} F_{ij}^{1/3}$.
- $p \ge 5$: $\det(K) \le 1$.

Now rescale $B$ to $[0, 1]^3$ and bound every $Q_{p,q}^{(\infty)}$ from above:
1. **$m = 2$ ($Q_{1,1}, Q_{2,0}$):** Integrating out the center of mass gives the exact relative-coordinate density $8\prod_{d=1}^3(1 - u_d)$ on $u \in [0, 1]^3$. Partitioning $[0, 1]^3$ into $K_2^3 = 128^3$ uniform dyadic cubes $[a_1, b_1]\times[a_2, b_2]\times[a_3, b_3]$, on each cube $|r| \le r_{\mathrm{hi}} = L\sqrt{b_1^2+b_2^2+b_3^2}$, $w_L \le w_{\mathrm{hi}} = \prod_d (1 - a_d)$, $h \ge g_R(r_{\mathrm{hi}})/w_{\mathrm{hi}}$, and $F \le 1 - e^{-r_{\mathrm{hi}}^2/\beta}$, while $\int_{[a, b]} (1 - u)\,du = (b - a)(1 - \frac{a+b}{2})$ is exact.
2. **$m = 3$ ($Q_{2,1}, Q_{3,0}$):** Partition $[0, 1]^3$ into $M_3 = K_3^3 = 16^3$ uniform sub-cubes $\{C_a\}$. On each triple $(C_a, C_b, C_c)$, two applications of Cauchy–Schwarz yield
   $$\mathbb{E}_{X\in C_a, Y\in C_b, Z\in C_c}[f_{12}(X,Y)f_{13}(X,Z)f_{23}(Y,Z)] \le \|f_{12}\|_{L^2(C_a\times C_b)} \|f_{13}\|_{L^2(C_a\times C_c)} \|f_{23}\|_{L^2(C_b\times C_c)}.$$
   Each block $L^2$ norm depends only on the integer offset $|c_a - c_b|$ and is bounded from above via the exact relative-coordinate triangular density $\prod_{d=1}^3(1 - |t_d|)$ on $t \in [-1, 1]^3$ subdivided into $(2 \cdot 8)^3$ bins. Summing over $(a, b, c)$ reduces to $\operatorname{Tr}(B A^2)/M_3^3$ evaluated with Higham-certified `matmul_up` and `sum_up`.
3. **$m = 4$ ($Q_{2,2}, Q_{3,1}, Q_{4,0}$):** Partition $[0, 1]^3$ into $M_4 = K_4^3 = 12^3$ sub-cubes $\{C_a\}$. Four successive applications of 3-way Hölder ($\frac{1}{3} + \frac{1}{3} + \frac{1}{3} = 1$ in $W, Z, Y, X$) yield, for any 6 nonnegative edge functions on $C_a \times C_b \times C_c \times C_d$,
   $$\mathbb{E}_{X,Y,Z,W}\!\left[\prod_{1\le i<j\le 4} f_{ij}\right] \le \prod_{1\le i<j\le 4} \|f_{ij}\|_{L^3}.$$
   Summing over $(a, b, c, d)$ is contracted exactly using the cube symmetry orbits of $a$ (exact by $B_3$ invariance of the offset table) and Higham-certified `matmul_up` / `sum_up`.
4. **$m = 5$:** In $K_5$ (10 edges), each edge belongs to 3 of the 5 induced $K_4$ subgraphs (6 edges each). By convexity of $e^{-\beta t}$ (Jensen's inequality),
   $$Q_{p,q}^{(\infty)} \le Q_5^{\mathrm{cl}}(\beta) \le Q_4^{\mathrm{cl}}\!\left(\tfrac{5}{3}\beta\right),$$
   bounded by the $L^3$ block contraction on $K_{4m}^3 = 10^3$ sub-cubes.
5. **$m = 6, 7$:** Averaging over all partitions of $K_m$ into two vertex-disjoint triangles (6 edges out of $\binom{6}{2}=15$ for $m=6$, ratio $5/2$; 6 edges out of $\binom{7}{2}=21$ for $m=7$, ratio $7/2$), Jensen's inequality plus independence of disjoint vertex sets gives
   $$Q_6^{\mathrm{cl}}(\beta) \le Q_3^{\mathrm{cl}}\!\left(\tfrac{5}{2}\beta\right)^2, \qquad Q_7^{\mathrm{cl}}(\beta) \le Q_3^{\mathrm{cl}}\!\left(\tfrac{7}{2}\beta\right)^2,$$
   bounded on $K_{3m}^3 = 12^3$ sub-cubes.
6. **$8 \le m \le 23$:** Averaging over all $\lfloor m/2 \rfloor$-edge matchings of $K_m$ yields $Q_m^{\mathrm{cl}}(\beta) \le Q_2^{\mathrm{cl}}((m-1)\beta)^{m/2}$ (even $m$) and $Q_m^{\mathrm{cl}}(\beta) \le Q_2^{\mathrm{cl}}(m\beta)^{(m-1)/2}$ (odd $m$), evaluated on the fine $128^3$ grid.
7. **Infinite tail ($m \ge 24$):** Since $Q_{p,q}^{(\infty)} \le 1$ and $2x = 4.2 < 24$,
   $$\sum_{m=24}^\infty \frac{(2x)^m}{m!} Q_m^{\mathrm{cl}}(\beta) \le \frac{(2x)^{24}}{24!\,\bigl(1 - \frac{2x}{25}\bigr)}.$$

Evaluating at exact rational parameters $R = 29/10$, $L = 39/10$, $x = 21/10$ certifies $f \ge -0.91368762 > -0.9136877$.

---

## 2. Proof of the Upper Bound ($f \le -0.6221354$)

### Step 2.1: Explicit strictly monotone rational dispersion
Define for $k \ge 0$ ($s = k^2$):
$$\Delta(k) := \frac{\frac{2}{5} + \frac{1}{50} k^2}{1 + \frac{69}{100} k^2 + \frac{17}{100} k^4}, \qquad \varepsilon(k) := \frac{k^2}{2} - \Delta(k).$$
Direct differentiation in $s = k^2 \ge 0$ gives
$$\frac{d\Delta}{ds} = -\frac{\frac{128}{500} + \frac{68}{500} s + \frac{17}{5000} s^2}{\bigl(1 + \frac{69}{100} s + \frac{17}{100} s^2\bigr)^2} < 0, \qquad \frac{d\varepsilon}{ds} = \frac{1}{2} - \frac{d\Delta}{ds} > \frac{1}{2} > 0.$$
Hence $\Delta(k)$ is strictly decreasing with $0 < \Delta(k) \le \frac{2}{5}$, $\varepsilon(k)$ is strictly increasing with $\frac{k^2}{2} - \frac{2}{5} \le \varepsilon(k) < \frac{k^2}{2}$, and the Fermi–Dirac occupation $f_\mu(k) := \bigl(1 + e^{\beta(\varepsilon(k) - \mu)}\bigr)^{-1}$ is strictly decreasing in $k$ and strictly increasing in $\mu$.

### Step 2.2: Canonical-projected Gibbs–Bogoliubov variational bound and thermodynamic limit
On the periodic box $\Lambda = [0, L_{\mathrm{box}})^3$ with $N = 2 M_e$ electrons ($N/V = n$) and reciprocal lattice $\Gamma_\Lambda = \frac{2\pi}{L_{\mathrm{box}}}\mathbb{Z}^3$, let $\rho_{\mathrm{GC}} = \Xi_{\mathrm{GC}}^{-1} \exp\!\bigl(-\beta\sum_{\sigma, k \in \Gamma_\Lambda} (\varepsilon(|k|) - \mu_L) a_{k,\sigma}^\dagger a_{k,\sigma}\bigr)$ on Fock space $\mathcal{F}$, where $\mu_L$ is chosen uniquely so that $\sum_{k \in \Gamma_\Lambda} f_{\mu_L}(|k|) = M_e$. Define the canonical trial density matrix on $\mathcal{H}_{N/2, N/2}$ by
$$\rho_{\mathrm{can}} := \frac{P_{N/2, N/2} \rho_{\mathrm{GC}} P_{N/2, N/2}}{p_L}, \qquad p_L := \operatorname{Tr}_{\mathcal{F}}(P_{N/2, N/2}\rho_{\mathrm{GC}}) = \bigl(\mathbb{P}(S_L = M_e)\bigr)^2,$$
where $S_L = \sum_{k \in \Gamma_\Lambda} X_k$ is a sum of independent $\mathrm{Bernoulli}(f_{\mu_L}(|k|))$ variables with integer mean $\mathbb{E}[S_L] = M_e$ and variance $\sigma_L^2 = \sum_k f_{\mu_L}(|k|)(1 - f_{\mu_L}(|k|)) = \Theta(V)$.

By the Gibbs–Bogoliubov variational principle on $\mathcal{H}_{N/2, N/2}$,
$$F_N \le \operatorname{Tr}(\rho_{\mathrm{can}} H_N) + T \operatorname{Tr}(\rho_{\mathrm{can}} \ln \rho_{\mathrm{can}}) = \operatorname{Tr}(\rho_{\mathrm{can}} H_N) + T \operatorname{Tr}(\rho_{\mathrm{can}} \ln \rho_{\mathrm{GC}}) - T \ln p_L.$$
By Darroch's theorem (1964), a sum of independent Bernoulli variables whose mean $M_e$ is an integer attains its mode at $M_e$; Chebyshev's inequality therefore gives $\frac{3}{4} \le \mathbb{P}(|S_L - M_e| \le 2\sigma_L) \le (4\sigma_L + 1)\mathbb{P}(S_L = M_e)$, so $-\frac{T}{N}\ln p_L \le \frac{2T}{N}\ln\bigl(\frac{4(4\sigma_L+1)}{3}\bigr) = O(\frac{\ln N}{N}) \to 0$.

In the plane-wave basis, $\rho_{\mathrm{can}}$ is diagonal and translation-invariant with exact neutrality ($\sum_{k,\sigma} n_{k,\sigma} = N$), so the direct Hartree energy cancels the uniform background identically, leaving the Madelung self-energy $-\frac{\xi_{\mathrm{Mad}}}{2 L_{\mathrm{box}}} = O(L_{\mathrm{box}}^{-1}) \to 0$ per electron plus the negative exchange energy. As $L_{\mathrm{box}} \to \infty$, $\mu_L \to \mu^*$ (the unique solution of $\frac{1}{\pi^2}\int_0^\infty k^2 f_{\mu^*}(k)\,dk = n$), and the conditioned Bernoulli probabilities satisfy $\frac{\mathbb{P}(S_L - X_k = M_e - 1)}{\mathbb{P}(S_L = M_e)} = 1 + O(V^{-1})$ and $\frac{\mathbb{P}(S_L - X_k - X_q = M_e - 2)}{\mathbb{P}(S_L = M_e)} = 1 + O(V^{-1})$ uniformly in $k \ne q$ by the Local Limit Theorem. Passing to the thermodynamic limit $L_{\mathrm{box}} \to \infty$ (and integrating the angular exchange kernel $\int_{-1}^1 (k_1^2 + k_2^2 - 2k_1 k_2 \eta)^{-1} d\eta = \frac{1}{k_1 k_2}\ln\bigl|\frac{k_1+k_2}{k_1-k_2}\bigr|$) yields:
$$f \le f_{\mathrm{kin}} + f_{\mathrm{ent}} + f_{\mathrm{ex}},$$
where, using the exact pointwise identity $T[f\ln f + (1-f)\ln(1-f)] = (\mu^* - \varepsilon)f - T\ln(1 + e^{-\beta(\varepsilon - \mu^*)})$ and $\frac{1}{\pi^2}\int_0^\infty k^2 f_{\mu^*}(k)\,dk = n$,
$$f_{\mathrm{kin}} + f_{\mathrm{ent}} = \Phi(\mu^*) + \frac{1}{\pi^2 n}\int_0^\infty k^2 \Delta(k) f_{\mu^*}(k)\,dk, \qquad \Phi(\mu) := \mu - \frac{T}{\pi^2 n}\int_0^\infty k^2 \ln\!\bigl(1 + e^{-\beta(\varepsilon(k) - \mu)}\bigr)\,dk,$$
$$f_{\mathrm{ex}} = -\frac{1}{2\pi^3 n} \int_0^\infty \int_0^\infty k_1 k_2 f_{\mu^*}(k_1) f_{\mu^*}(k_2) \ln\left|\frac{k_1 + k_2}{k_1 - k_2}\right| dk_1\,dk_2.$$

### Step 2.3: Certified numerical evaluation
1. **Chemical potential enclosure:** On $[0, K_{\max}]$ with $K_{\max} = 8$ and $N_1 = 262144$ dyadic bins ($\Delta k = 2^{-15}$), monotonicity of $f_\mu(k)$ bounds $\int_{k_i}^{k_{i+1}} k^2 f_\mu(k)\,dk \in [f_\mu(k_{i+1}), f_\mu(k_i)] \cdot \frac{k_{i+1}^3 - k_i^3}{3}$. On $[K_{\max}, \infty)$, using $\varepsilon(k) \ge \frac{k^2}{2} - \frac{2}{5}$ and $(k/K_{\max})^2 \le e^{\frac{2}{K_{\max}}(k - K_{\max})}$, $\frac{k^2}{2} \ge \frac{K_{\max}^2}{2} + K_{\max}(k - K_{\max})$, the tail satisfies
   $$\int_{K_{\max}}^\infty k^2 f_\mu(k)\,dk \le \frac{K_{\max}^2 \exp\!\bigl(-\beta(K_{\max}^2/2 - 2/5 - \mu)\bigr)}{\beta K_{\max} - 2/K_{\max}}.$$
   Evaluating at the two rational points $\mu_{\mathrm{lo}} = -20231/100000$ and $\mu_{\mathrm{hi}} = -20225/100000$ certifies $n(\mu_{\mathrm{lo}}) < n < n(\mu_{\mathrm{hi}})$, proving $\mu^* \in [\mu_{\mathrm{lo}}, \mu_{\mathrm{hi}}]$ by the Intermediate Value Theorem.
2. **Concave Legendre bound on $f_{\mathrm{kin}} + f_{\mathrm{ent}}$:** Since $\Phi'(\mu) = 1 - n(\mu)/n$ and $\Phi''(\mu) = -n'(\mu)/n < 0$, $\Phi$ is strictly concave, so its tangent at $\mu_{\mathrm{lo}}$ lies above $\Phi(\mu^*)$:
   $$\Phi(\mu^*) \le \Phi(\mu_{\mathrm{lo}}) + \left(1 - \frac{n(\mu_{\mathrm{lo}})}{n}\right)(\mu_{\mathrm{hi}} - \mu_{\mathrm{lo}}).$$
   Since the positive factor $\ln(1 + e^{-\beta(\varepsilon(k) - \mu_{\mathrm{lo}})})$ is strictly decreasing in $k$, on each bin $[k_i, k_{i+1}]$ we integrate $k^2$ analytically as $(k_{i+1}^3 - k_i^3)/3$ to obtain $\int_{k_i}^{k_{i+1}} k^2 \ln(1 + e^{-\beta(\varepsilon(k) - \mu_{\mathrm{lo}})}) \,dk \ge \frac{k_{i+1}^3 - k_i^3}{3}\ln(1 + e^{-\beta(\varepsilon(k_{i+1}) - \mu_{\mathrm{lo}})})$; dropping the nonnegative tail on $[K_{\max}, \infty)$ then rigorously bounds $\Phi(\mu_{\mathrm{lo}})$ from above. Likewise, since the positive factor $\Delta(k) f_{\mu^*}(k) \le \Delta(k) f_{\mu_{\mathrm{hi}}}(k)$ is strictly decreasing in $k$ with $\Delta(k) \le 2/5$, integrating $k^2$ analytically on each bin gives $\int_{k_i}^{k_{i+1}} k^2 \Delta(k) f_{\mu^*}(k)\,dk \le \frac{k_{i+1}^3 - k_i^3}{3}\Delta(k_i) f_{\mu_{\mathrm{hi}}}(k_i)$, and adding the exact tail on $[K_{\max}, \infty)$ certifies the $\Delta$-term from above.
3. **Exact antiderivative bound on $f_{\mathrm{ex}}$:** Define on $[0, \infty)^2$:
   $$H(u, v) := -\frac{(u^2 - v^2)^2}{8}\ln\left|\frac{u + v}{u - v}\right| + \frac{u v (u^2 + v^2)}{4}$$
   (with the logarithmic term continuously extended to $0$ on $u = v$). Direct differentiation gives $\partial_u H(u, v) = -\frac{u(u^2 - v^2)}{2}\ln\bigl|\frac{u+v}{u-v}\bigr| + u^2 v$, which is continuous across $u = v$, and $\partial_v \partial_u H(u, v) = u v \ln\bigl|\frac{u+v}{u-v}\bigr|$ for $u \ne v$. Hence for every rectangle $[u_0, u_1]\times[v_0, v_1] \subset [0, \infty)^2$ (including diagonal squares straddling $u = v$),
   $$\int_{u_0}^{u_1}\int_{v_0}^{v_1} u v \ln\left|\frac{u+v}{u-v}\right| dv\,du = H(u_1, v_1) - H(u_1, v_0) - H(u_0, v_1) + H(u_0, v_0) > 0.$$
   Restricting to $[0, 5]^2$ (dropping nonnegative $[0, \infty)^2 \setminus [0, 5]^2$) with $N_{\mathrm{ex}} = 4096$ uniform dyadic bins ($h_{\mathrm{ex}} = 5/4096$), homogeneity $H(h i, h j) = h^4 H(i, j)$ lets us compute exact integer polynomials ($2\cdot 4096^4 = 2^{49} < 2^{53}$, exact in IEEE-754 float64) combined with `mpmath.iv` tables of $\ln(m)$ ($1 \le m \le 2 N_{\mathrm{ex}}$) to certify each cell weight $W_{i,j}^{\mathrm{lo}} \le W_{i,j}$ and factor out $f_{\mu_{\mathrm{lo}}}((i+1)h) f_{\mu_{\mathrm{lo}}}((j+1)h) \le f_{\mu^*}(k_1) f_{\mu^*}(k_2)$ cleanly with zero log-singularity loss.

Evaluating in `run.py` certifies $f \le -0.62213549 < -0.6221354$.

---

## 3. Verification and Arithmetic Rigor

- **Zero uncertified `libm` transcendentals:** Every array `exp` uses exact power-of-2 range reduction (`rint` + `ldexp`) with a degree-13 outward-rounded Taylor polynomial (remainder $< 2.52 \times 10^{-16} < 5 \times 10^{-16}$); every array `log` uses `frexp` with $|t| \le 0.18$ and a degree-19 outward-rounded series (remainder $< 2.3 \times 10^{-17} < 5 \times 10^{-17}$); `np.sqrt` and `np.cbrt` are used solely as initial guesses certified by explicit `assert` checks on squaring (`up(s0*s0) <= x0`, `dn_nn(s1*s1) >= x1`) and cubing (`dn_nn(dn_nn(c*c)*c) >= x`).
- **Directed rounding & Higham error bounds:** Every float64 operation is rounded outward via `nextafter`; every nonnegative sum and matrix multiplication applies Higham's order-independent rounding factors $(1 \pm 2 n \cdot 2^{-52})$ and $(1 + 4 M \cdot 2^{-52})$; all final expressions and decimal rationalizations are certified in `mpmath.iv` (`dps = 40`).
- **Reproduce:**
  ```bash
  python3 -I run.py
  ```
  The last line prints `{"interval": ["-0.9136877", "-0.6221354"]}`.
