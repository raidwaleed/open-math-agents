# Certified Upper Bound on the 2D Planar XY BKT Temperature ($T_c \le 3125/2792$)

## Result
This submission certifies the rigorous rational enclosure
$$0 \le T_c \le \frac{3125}{2792} \approx 1.119269341\ldots \qquad \left(\beta_c \ge \frac{2792}{3125} = 0.89344\right)$$
for the Berezinskii–Kosterlitz–Thouless temperature $T_c = 1/\beta_c$ of the classical nearest-neighbor XY (plane rotator) model on $\mathbb{Z}^2$ with unit coupling $H = -\sum_{\langle x,y\rangle}\sigma_x\cdot\sigma_y$ and free boundary conditions.

- Strictly improves the classical Aizenman–Simon (1980) upper bound $1/\ln(1+\sqrt{2}) \approx 1.13459$ by $0.01532$, breaking below $1.120$ (and strictly tightening the single-layer wired-$X$ half-pinning bound $2500/2227 \approx 1.12259$ by $0.00332$).
- Completely self-contained, relying only on classical published correlation inequalities (Ginibre 1970, GKS 1967, FKG 1971 / Holley 1974, Lebowitz 1974, Onsager / Kasteleyn / Simon–Lieb for the subcritical 2D square-lattice Ising model).
- `run.py` uses **only the Python standard library** (`fractions`, `json`) plus core `numpy` (`int64`/`object`) exact outward-rounded fixed-point integer arithmetic — **zero floating-point operations**, zero `libm` calls, overflow-guarded, deterministic.

---

## Mathematical Proof

Fix $\beta = 2792/3125 = 0.89344$ and let $\Omega_M \subset \mathbb{Z}^2$ be a finite box of odd sites $O_M$ together with all their even neighbors $E_M$ (so every odd site $v \in O_M$ has degree $4$ in $\Omega_M$, and $\Omega_M \uparrow \mathbb{Z}^2$ exhausts $\mathbb{Z}^2$ with free boundary conditions).

### Step 1: Checkerboard Half-Pinning (Ginibre 1970)
Adding the ferromagnetic crystal field $+h\sum_{u\in E_M}\cos(4\phi_u)$ ($h \ge 0$) to $-\beta\sum_{\langle u,v\rangle}\cos(\phi_u-\phi_v)$ is nondecreasing for all two-point correlations $\langle \cos(\phi_0-\phi_x)\rangle_{\Omega_M, h}$ by Ginibre's (1970) inequality. Letting $h \to +\infty$ and rotating all spins by $\pi/4$ pins every even site $u \in E_M$ to the four diagonals $\sigma_u = \frac{1}{\sqrt{2}}(a_u, b_u)$ with independent uniform signs $a_u, b_u \in \{\pm 1\}$, leaving odd sites $v \in O_M$ continuous on $S^1$. For any $x \in E_M$, by $a \leftrightarrow b$ symmetry,
$$\langle \sigma_0 \cdot \sigma_x \rangle_{\mathrm{XY}, \Omega_M} \le \langle a_0 a_x \rangle_{\mathrm{hp}, \Omega_M}.$$

### Step 2: Quadrant-Folding Decomposition into Two Coupled Ising Layers
Writing $\cos\phi_v = s_v \cos\alpha_v$ and $\sin\phi_v = t_v \sin\alpha_v$ with independent uniform $\alpha_v \in [0, \pi/2]$ and $s_v, t_v \in \{\pm 1\}$, and setting $X_v = \frac{\beta}{\sqrt{2}}\cos\alpha_v \ge 0$ and $Y_v = \frac{\beta}{\sqrt{2}}\sin\alpha_v \ge 0$, the half-pinned Hamiltonian decouples conditioned on $\alpha = (\alpha_v)_{v\in O_M}$ into two ferromagnetic Ising models on $\Omega_M$:
$$H_{\mathrm{hp}} = \sum_{v \in O_M} X_v s_v \sum_{u \sim v} a_u + \sum_{v \in O_M} Y_v t_v \sum_{u \sim v} b_u.$$
Integrating out $(a, s)$ and $(b, t)$ gives the marginal density on $[0, \pi/2]^{O_M}$:
$$d\mu(\alpha) \propto Z_M(X)\, Z_M(Y)\prod_{v \in O_M} \frac{d\alpha_v}{\pi/2}, \qquad \langle a_0 a_x \rangle_{\mathrm{hp}, \Omega_M} = \mathbb{E}_\mu\!\left[\langle a_0 a_x \rangle_{M, X}\right].$$
By GKS-II, $\partial_{\alpha_v}\partial_{\alpha_{v'}}\ln Z_M(X) \ge 0$ and $\partial_{\alpha_v}\partial_{\alpha_{v'}}\ln Z_M(Y) \ge 0$ for all $v \neq v'$, so $\mu$ is log-supermodular (satisfies FKG), and $f(\alpha) := \langle a_0 a_x \rangle_{M, X}$ is coordinatewise decreasing in $\alpha$.

### Step 3: Monotone Lexicographic Elimination via a Two-Sided Coupled Two-Layer Patch
Identify $O_M$ with a subset of $\mathbb{Z}^2$ so each odd site $v = (i, j)$ has four even neighbors $(i,j), (i+1,j), (i,j+1), (i+1,j+1) \in E_M$. Fix the two-sided $X$-patch and half-plane $Y$-patch with $W_L = 6$, $W_R = 6$, $W_{\mathrm{pad}} = 5$, $H = 4$:
$$P_X = \{(i, j) : -W_L \le i \le W_R + W_{\mathrm{pad}},\, -H \le j \le H\},$$
$$P_Y = \{(i, j) : 1 \le i \le W_R,\, -H \le j \le H\} \cup \{(0, j) : 1 \le j \le H\} \subset P_X \cap H_+,$$
where $H_+ = \{(i, j) : i > 0 \text{ or } (i=0, j>0)\}$. Define the interior set $O_M^{\mathrm{int}} := \{v \in O_M : v + P_X \subset O_M\}$.

We eliminate the $Y$-stars of interior sites $v_1 < v_2 < \dots < v_n \in O_M^{\mathrm{int}}$ one by one in lexicographic order. At step $k$, let $U_k \subset O_M$ be the set of remaining un-eliminated $Y$-sites (which contains $v_k + P_Y$), and let $\nu_k$ be the current FKG measure with density proportional to
$$Z_M(X) \cdot Z_{U_k \setminus \{v_k\}}(Y) \cdot \cosh^4(Y_{v_k}) \cdot \prod_{j < k} \cosh^4(Y_{v_j})(1 + D q_{v_j}), \qquad q_v := \tanh^2(Y_v).$$
The exact ratio for re-inserting star $v_k$ into the $Y$-layer is
$$R_k(\alpha) = \frac{Z_{U_k}(Y)}{\cosh^4(Y_{v_k}) Z_{U_k \setminus \{v_k\}}(Y)} = 1 + q_{v_k} S_2(v_k) + q_{v_k}^2 S_4(v_k),$$
where $S_2(v_k) = \sum_{1 \le r < s \le 4} \langle b_{u_r} b_{u_s} \rangle_{Y, U_k \setminus \{v_k\}} \ge G(Y_{v_k + P_Y})$ by GKS-II, with $G(Y_{P_Y}) = \langle b_{\mathrm{NE}} b_{\mathrm{SE}} + b_{\mathrm{NE}} b_{\mathrm{NW}} + b_{\mathrm{SE}} b_{\mathrm{NW}} \rangle_{Y, P_Y}$ increasing in $\alpha_{v_k + P_Y}$.

**Two-sided coupled two-layer stochastic lower bound (Holley's theorem):**
Conditioned on $\alpha_{(v_k + P_X)^c}$, compare $\nu_k(d\alpha_{v_k + P_X} \mid \alpha_{(v_k + P_X)^c})$ against the finite coupled two-layer patch measure on $[0, \pi/2]^{P_X}$:
$$d\mu^{\min}(\alpha_{P_X}) \propto Z_{P_X}^{\mathrm{wired}}(X_{P_X}) \cdot Z_{P_Y}^{\mathrm{free}}(Y_{P_Y}) \cdot \prod_{w \in P_X \setminus P_Y} \cosh^4(Y_w) \, \prod_{w \in P_X} \frac{d\alpha_w}{\pi/2},$$
where $Z_{P_X}^{\mathrm{wired}}(X_{P_X})$ fixes all even $a$-spins on the outer boundary of $P_X$ (i.e. touching any odd site outside $P_X$) to $+1$, while **summing freely over all interior $a$-spins of $P_X$** (including all four corners of $v_k$ and the entire interior of $P_Y$).

For every site $w \in P_X$, check the partial derivative $\partial_{\alpha_w} \ln \bigl(d\nu_k(\cdot \mid \alpha_{(v_k + P_X)^c}) / d\mu^{\min}\bigr)$:
1. **$X$-layer term:** Since $\frac{dX_w}{d\alpha_w} \le 0$ and sending $X_{w'} \to +\infty$ for all $w' \notin v_k + P_X$ wires the outer boundary of $v_k + P_X$ to $+1$ and only increases $\sum_{u \sim w}\langle s_w a_u \rangle_X$ by GKS-II, we have $\frac{dX_w}{d\alpha_w}\bigl(\sum_{u\sim w}\langle s_w a_u\rangle_{M, X} - \sum_{u\sim w}\langle s_w a_u\rangle_{P_X^{\mathrm{wired}}, X_{P_X}}\bigr) \ge 0$.
2. **$Y$-layer term:** Since $\frac{dY_w}{d\alpha_w} \ge 0$:
   - For $w \in P_Y$: $v_k + P_Y \subset U_k \setminus \{v_k\}$, so $\sum_{u\sim w}\langle t_w b_u\rangle_{U_k\setminus\{v_k\}, Y} \ge \sum_{u\sim w}\langle t_w b_u\rangle_{P_Y^{\mathrm{free}}, Y_{P_Y}}$ by GKS-II.
   - For $w \in P_X \setminus P_Y$: in $\nu_k$, site $v_k + w$ either equals $v_k$ (exact weight $\cosh^4(Y_w)$), or was previously eliminated (weight $\cosh^4(Y_w)(1 + D q_w)$ with $\frac{d}{dY_w}\ln(1 + D q_w) \ge 0$ for $D \ge 0$), or is an un-eliminated boundary site in $U_k \setminus \{v_k\}$ (where $\sum_{u\sim w}\langle t_w b_u\rangle_Y \ge 4\tanh(Y_w) = \frac{d}{dY_w}\ln\cosh^4(Y_w)$ by GKS-II). In all three cases, the $Y$-log-derivative in $\nu_k$ is $\ge \frac{d}{dY_w}\ln\cosh^4(Y_w)$.

Thus the log-density ratio is coordinatewise increasing on $[0, \pi/2]^{P_X}$. By Holley's (1974) theorem, $\nu_k(d\alpha_{v_k + P_X} \mid \alpha_{(v_k + P_X)^c}) \succeq_{\mathrm{stoch}} \mu^{\min}$, so for every $\alpha_{(v_k + P_X)^c}$,
$$\mathbb{E}_{\nu_k}[S_2(v_k) \mid \alpha_{(v_k + P_X)^c}] \ge \mathbb{E}_{\mu^{\min}}[G(Y_{P_Y})] =: D_1.$$

Crucially, in $\mathbb{E}_{\mu^{\min}}[G(Y_{P_Y})] = \mathbb{E}_{\mu^{\min}}[N_{P_Y}(Y_{P_Y}) / Z_{P_Y}^{\mathrm{free}}(Y_{P_Y})]$, the factor $Z_{P_Y}^{\mathrm{free}}(Y_{P_Y})$ cancels identically! Pulling the independent $\alpha_w$-integrals inside the spin sums over interior $a$ and free $b$ yields an exact finite coupled two-layer spin expectation with plaquette weights:
- On $w \in P_Y$: $W(A_w, B_w) = \int_0^{\pi/2}\cosh(A_w X)\cosh(B_w Y)\frac{d\alpha}{\pi/2} = I_0\!\left(\beta\sqrt{\frac{A_w^2 + B_w^2}{2}}\right)$ for $A_w, B_w \in \{0, 2, 4\}$.
- On $w \in P_X \setminus P_Y$: $W_0(A_w) = \int_0^{\pi/2}\cosh(A_w X)\cosh^4(Y)\frac{d\alpha}{\pi/2} = \frac{1}{8}\bigl(3 W(A_w, 0) + 4 W(A_w, 2) + W(A_w, 4)\bigr)$.

Fixing any rational $D \le D_1$, the FKG covariance expansion
$$\mathbb{E}_{\nu_k}[f(1+D q_{v_k})]\mathbb{E}_{\nu_k}[R_k] - \mathbb{E}_{\nu_k}[f R_k]\mathbb{E}_{\nu_k}[1+D q_{v_k}] = -\mathrm{Cov}_{\nu_k}(f, q_{v_k}(S_2 - D)) - \mathrm{Cov}_{\nu_k}(f, q_{v_k}^2 S_4) - D(\mathbb{E}_{\nu_k}[q_{v_k}])^2\mathrm{Cov}_{\tilde\nu_k}(f, S_2 + q_{v_k} S_4) \ge 0$$
shows that replacing $R_k$ by $1 + D q_{v_k}$ only increases $\mathbb{E}[f]$. After eliminating all $v \in O_M^{\mathrm{int}}$, replacing the boundary factor $Z_{O_M \setminus O_M^{\mathrm{int}}}(Y)$ by $\prod \cosh^4(Y_v)$ (by FKG) and sending boundary $X_v \to +\infty$ (by GKS-II + FKG) produces wired/$+$ boundary conditions on $O_M^{\mathrm{int}}$.

### Step 4: Exact Single-Star Integration and Two-Copy Lebowitz Star Replacement
Integrating out each independent $\alpha_v$ ($v \in O_M^{\mathrm{int}}$) yields a single-layer model on $O_M^{\mathrm{int}}$ with interior star weights $w_1(a) = 1 + m_2 S_2(a) + m_4 S_4(a)$, where $m_2 = N_2/Z$ and $m_4 = N_4/Z$ are exact linear combinations of $I_0(\beta\sqrt{2(m^2+n^2)})$ ($m, n \in \{0,1,2\}$).

Comparing $w_1(a)$ star by star against a constant Ising star $w_2(a) = 1 + b S_2(a) + b^2 S_4(a)$ ($b = \tanh^2 K$) via two independent copies $(a, a')$ with disagreement set $D_{\mathrm{dis}} = \{i : a_i a'_i = -1\}$:
- $|D_{\mathrm{dis}} \cap \{1,2,3,4\}| \in \{0, 4\}$: $w_2(a)w_1(a') - w_1(a)w_2(a') \equiv 0$.
- $|D_{\mathrm{dis}} \cap \{1,2,3,4\}| = 2$: contribution is $\ge 0$ by GKS-II whenever $(b - m_2) + (b m_4 - b^2 m_2) \ge 0$.
- $|D_{\mathrm{dis}} \cap \{1,2,3,4\}| \in \{1, 3\}$: by Lebowitz's (1974) 4-point inequality on $D_{\mathrm{dis}}^c$, $\mathbb{E}_{D_{\mathrm{dis}}^c}[a_x a_2 a_3 a_4] \le \mathbb{E}_{D_{\mathrm{dis}}^c}[a_x(a_2+a_3+a_4)]$, so the contribution is $\ge 0$ whenever $m_4 \ge b^2$ and $m_2(1 - b) + m_4 \le b$.

### Step 5: Subcritical 2D Square-Lattice Ising Exponential Decay
With $b = 1715728/10000000$, exact rational arithmetic checks $(3 - b)^2 > 8$, so $b = \tanh^2 K < 3 - 2\sqrt{2} = (\sqrt{2}-1)^2$, i.e. $K < K_c = \frac{1}{2}\ln(1+\sqrt{2})$. Taking $M \to \infty$, the subcritical 2D Ising model has a unique Gibbs measure and exponential decay $\langle a_0 a_x \rangle_{\mathbb{Z}^2, K} \le C e^{-c|x|}$ for all $x \in E$. For odd $x \in O$, Lieb's (1980) / Rivasseau's (1980) inequality on $\Lambda = \{x\}$ gives $\langle \sigma_0 \cdot \sigma_x \rangle_\beta \le \frac{\beta}{2}\sum_{u\sim x}\langle \sigma_0 \cdot \sigma_u \rangle_\beta$ with all $u \sim x$ in $E$. Thus $\beta \le \beta_c$ and $T_c = 1/\beta_c \le 3125/2792$.

---

## Verification & Error Analysis (`run.py`)
1. **Bessel series enclosures (`i0_sqrt_u_enclosure`):** Evaluates $I_0(\sqrt{u}) = \sum_{k=0}^{26} \frac{(u/4)^k}{(k!)^2}$ in exact `Fraction` arithmetic with rigorous geometric tail $t_{26}\frac{r}{1-r}$ ($r = \frac{u/4}{27^2} < 1$).
2. **Two-sided coupled transfer matrix (`compute_coupled_d1_lower`):**
   - Pure-$a$ propagation on the left ($W_L = 6$ columns) and right padding ($W_{\mathrm{pad}} = 5$ columns) uses $2^8 = 256$ $a$-states; coupled $(a, b)$ propagation on $P_Y$ ($W_R = 6$ columns plus column $0$) uses $2^8 \times 2^{10} = 262{,}144$ states via contiguous plaquette-by-plaquette factorization in exact outward-rounded `int64` fixed-point arithmetic (`SCALE = 10^8`, floor on lower bounds, ceil on upper bounds).
   - Common integer rescaling after every plaquette step keeps all intermediate entries $< 2 \cdot 10^8$ (with explicit runtime overflow guards `mx_in * max_w < 2^61` and `mx < 2^58`) and cancels identically in `num / z`.
   - Final contraction uses exact arbitrary-precision Python `int` (`dtype=object`), certifying $D_1 \ge D \approx 0.447221$ (interval width $\approx 4.4 \times 10^{-5}$).
3. **Star domination (`verify_star_domination`):** Computes exact `Fraction` enclosures for $Z, N_2, N_4, m_2, m_4$, verifying $(3 - b)^2 > 8$, $m_4^{\mathrm{lo}} \ge b^2$, $m_2^{\mathrm{hi}}(1 - b) + m_4^{\mathrm{hi}} \le b$ (margin $> 2.3 \times 10^{-6}$), and $(b - m_2^{\mathrm{hi}}) + (b m_4^{\mathrm{lo}} - b^2 m_2^{\mathrm{hi}}) \ge 0$.
