# Certified Upper Bound on the 2D Planar XY BKT Temperature ($T_c \le 2500/2227$)

## Result
This submission certifies the rigorous enclosure
$$0 \le T_c \le \frac{2500}{2227} \approx 1.122586439\ldots \qquad \left(\beta_c \ge \frac{2227}{2500} = 0.8908\right)$$
for the Berezinskii–Kosterlitz–Thouless temperature $T_c = 1/\beta_c$ of the classical nearest-neighbor XY (plane rotator) model on $\mathbb{Z}^2$ with unit coupling $H = -\sum_{\langle x,y\rangle}\sigma_x\cdot\sigma_y$ and free boundary conditions.

- Strictly improves the classical Aizenman–Simon (1980) upper bound $1/\ln(1+\sqrt{2}) \approx 1.13459$ by $0.01201$.
- Completely self-contained, relying only on classical published correlation inequalities (Ginibre 1970, GKS 1967, FKG 1971 / Holley 1974, Lebowitz 1974, Onsager / Kasteleyn / Simon–Lieb for the subcritical 2D square-lattice Ising model), with zero reliance on unrefereed preprints.
- `run.py` uses **only the Python standard library** (`fractions`, `json`), zero floating-point arithmetic, zero `libm` calls, and completes in under 1 second on a single core.

---

## Mathematical Proof

Fix $\beta = 2227/2500$ and let $\Omega_M \subset \mathbb{Z}^2$ be a finite box of odd sites $O_M$ together with all their even neighbors $E_M$ (so every odd site $v \in O_M$ has degree exactly 4 in $\Omega_M$, and $\Omega_M \uparrow \mathbb{Z}^2$ exhausts $\mathbb{Z}^2$ with free boundary conditions).

### Step 1: Checkerboard Half-Pinning (Ginibre 1970)
By global $O(2)$ rotation invariance, adding the ferromagnetic crystal field $+h\sum_{u\in E_M}\cos(4\phi_u)$ ($h \ge 0$) to $-\beta\sum_{\langle u,v\rangle}\cos(\phi_u-\phi_v)$ is nondecreasing for all two-point correlations $\langle \cos(\phi_0-\phi_x)\rangle_{\Omega_M, h}$ by Ginibre's (1970) inequality. Taking $h \to +\infty$ and rotating all spins by $\pi/4$ pins every even site $u \in E_M$ to the four diagonals $\sigma_u = \frac{1}{\sqrt{2}}(a_u, b_u)$ with independent uniform signs $a_u, b_u \in \{\pm 1\}$, while leaving every odd site $v \in O_M$ continuous on $S^1$. For any $x \in E_M$, by $a \leftrightarrow b$ symmetry,
$$\langle \sigma_0 \cdot \sigma_x \rangle_{\mathrm{XY}, \Omega_M} \le \langle a_0 a_x \rangle_{\mathrm{hp}, \Omega_M}.$$

### Step 2: Quadrant-Folding Decomposition into Two Coupled Ising Layers
For each odd site $v \in O_M$, write $\cos\phi_v = s_v \cos\alpha_v$ and $\sin\phi_v = t_v \sin\alpha_v$ with independent uniform $\alpha_v \in [0, \pi/2]$ and $s_v, t_v \in \{\pm 1\}$. Setting $X_v = \frac{\beta}{\sqrt{2}}\cos\alpha_v \ge 0$ and $Y_v = \frac{\beta}{\sqrt{2}}\sin\alpha_v \ge 0$, the half-pinned Hamiltonian decouples conditioned on $\alpha = (\alpha_v)_{v\in O_M}$ into two independent ferromagnetic Ising models on $\Omega_M$:
$$H_{\mathrm{hp}} = \sum_{v \in O_M} X_v s_v \sum_{u \sim v} a_u + \sum_{v \in O_M} Y_v t_v \sum_{u \sim v} b_u.$$
Integrating out $(a, s)$ and $(b, t)$ yields the marginal density on $[0, \pi/2]^{O_M}$:
$$d\mu(\alpha) \propto Z_M(X) \, Z_M(Y) \prod_{v \in O_M} \frac{d\alpha_v}{\pi/2}, \qquad \langle a_0 a_x \rangle_{\mathrm{hp}, \Omega_M} = \mathbb{E}_\mu\!\left[\langle a_0 a_x \rangle_{M, X}\right].$$
By GKS-II, for $v \neq v'$, $\partial_{\alpha_v}\partial_{\alpha_{v'}}\ln Z_M(X) = (\frac{dX_v}{d\alpha_v})(\frac{dX_{v'}}{d\alpha_{v'}})\sum_{u\sim v, u'\sim v'}\mathrm{Cov}_{M,X}(s_v a_u, s_{v'} a_{u'}) \ge 0$, and similarly $\partial_{\alpha_v}\partial_{\alpha_{v'}}\ln Z_M(Y) \ge 0$. Thus $\mu$ is log-supermodular (satisfies FKG), and $f(\alpha) := \langle a_0 a_x \rangle_{M, X}$ is decreasing in every $\alpha_v$.

### Step 3: Monotone Lexicographic Elimination of the $Y$-Layer with Coupled-Patch Tilt
Identify $O_M$ with a subset of $\mathbb{Z}^2$ so each odd site $v = (i, j)$ has four even neighbors $(i,j), (i+1,j), (i,j+1), (i+1,j+1) \in E_M$. Fix the finite half-plane patch
$$P = \{(i, j) : 1 \le i \le W,\, -H \le j \le H\} \cup \{(0, j) : 1 \le j \le H\} \subset H_+ := \{(i, j) : i > 0 \text{ or } (i=0, j>0)\}$$
with $W = 5, H = 4$, and define the interior set $O_M^{\mathrm{int}} := \{v \in O_M : v + P \subset O_M\}$.

We eliminate the $Y$-layer interactions of the interior sites $v_1 < v_2 < \dots < v_n \in O_M^{\mathrm{int}}$ one by one in lexicographic order. At step $k$, let $U_k \subset O_M$ be the set of remaining un-eliminated $Y$-sites (which contains $v_k + P$), and let $\nu_k$ be the current FKG measure with $Y$-weight $Z_{U_k \setminus \{v_k\}}(Y) \cdot \cosh^4(Y_{v_k}) \cdot \prod_{j<k}\cosh^4(Y_{v_j})(1 + D q_{v_j})$, where $q_v := \tanh^2(Y_v)$. The exact ratio for re-inserting star $v_k$ into the $Y$-layer is
$$R_k(\alpha) = \frac{Z_{U_k}(Y)}{\cosh^4(Y_{v_k}) Z_{U_k \setminus \{v_k\}}(Y)} = 1 + q_{v_k} S_2(v_k) + q_{v_k}^2 S_4(v_k),$$
where $S_2(v_k) = \sum_{1 \le r < s \le 4} \langle b_{u_r} b_{u_s} \rangle_{Y, U_k\setminus\{v_k\}}$ and $S_4(v_k) = \langle b_{u_1} b_{u_2} b_{u_3} b_{u_4} \rangle_{Y, U_k\setminus\{v_k\}}$ are nonnegative and increasing in $\alpha_{U_k\setminus\{v_k\}}$ by GKS-I and GKS-II.

By GKS-II, keeping only the $Y$-stars in the patch $v_k + P \subset U_k \setminus \{v_k\}$ gives $S_2(v_k) \ge G(Y_{v_k+P})$, where $G(Y_P) = \langle b_{\mathrm{NE}} b_{\mathrm{SE}} + b_{\mathrm{NE}} b_{\mathrm{NW}} + b_{\mathrm{SE}} b_{\mathrm{NW}} \rangle_{Y, P}$ is increasing in $\alpha_{v_k+P}$. Conditioned on $\alpha_{(v_k+P)^c}$, the joint law of $\alpha_{v_k+P}$ under $\nu_k$ has density proportional to $Z_M(X) Z_{U_k\setminus\{v_k\}}(Y)$. Since $\sum_{u\sim w}\langle s_w a_u\rangle_X \le 4\tanh(4X_w)$ pointwise and $\sum_{u\sim w}\langle t_w b_u\rangle_{Y, U_k\setminus\{v_k\}} \ge \sum_{u\sim w}\langle t_w b_u\rangle_{Y, v_k+P}$ by GKS-II, the log-density ratio with respect to the coupled patch measure
$$d\mu_P^{\min}(\alpha_P) \propto Z_P(Y_P) \prod_{w \in P} \cosh(4 X_w) \, \frac{d\alpha_w}{\pi/2}$$
is coordinatewise increasing in $\alpha_P$. By Holley's theorem, $\nu_k(d\alpha_{v_k+P} \mid \alpha_{(v_k+P)^c}) \succeq_{\mathrm{stoch}} \mu_P^{\min}$, so for every $\alpha_{(v_k+P)^c}$,
$$\mathbb{E}_{\nu_k}[S_2(v_k) \mid \alpha_{(v_k+P)^c}] \ge \mathbb{E}_{\mu_P^{\min}}[G(Y_P)] =: D_1.$$

Crucially, in $\mathbb{E}_{\mu_P^{\min}}[G(Y_P)] = \mathbb{E}_{\mu_P^{\min}}[N_P(Y_P)/Z_P(Y_P)]$, the partition function $Z_P(Y_P)$ cancels identically! Pulling the $\alpha_w$-integrals inside the sum over $b \in \{\pm 1\}^{E_P}$ yields an exact single-layer finite-patch expectation with plaquette weights
$$\widetilde{W}(B) = \int_0^{\pi/2} \cosh(4 X(\alpha)) \cosh(B Y(\alpha)) \frac{d\alpha}{\pi/2} = I_0\!\left(\beta \sqrt{\frac{16 + B^2}{2}}\right) \qquad (B \in \{0, 2, 4\}).$$

Now fix any rational $D \le D_1$. Letting $A$ denote the coordinates outside $U_k\setminus\{v_k\}$ and $B$ those in $U_k\setminus\{v_k\}$, FKG on $\nu_k(dB\mid A)$ gives $\mathbb{E}[f S_2 \mid A] \le \mathbb{E}[f \mid A] \mathbb{E}[S_2 \mid A]$, and since $h(A) := \mathbb{E}[S_2 \mid A] - D \ge 0$ is increasing in $A$, FKG on $\nu_k$ yields $\mathrm{Cov}_{\nu_k}(f, q_{v_k}(S_2 - D)) \le 0$. Expanding the cross-multiplied difference between weights $R_k$ and $1 + D q_{v_k}$ gives
$$\mathbb{E}_{\nu_k}[f(1+D q_{v_k})]\mathbb{E}_{\nu_k}[R_k] - \mathbb{E}_{\nu_k}[f R_k]\mathbb{E}_{\nu_k}[1+D q_{v_k}]$$
$$= -\mathrm{Cov}_{\nu_k}(f, q_{v_k}(S_2 - D)) - \mathrm{Cov}_{\nu_k}(f, q_{v_k}^2 S_4) - D (\mathbb{E}_{\nu_k}[q_{v_k}])^2 \mathrm{Cov}_{\tilde\nu_k}(f, S_2 + q_{v_k} S_4) \ge 0,$$
where $d\tilde\nu_k \propto q_{v_k} d\nu_k$ is also FKG. Hence replacing $R_k$ by $1 + D q_{v_k}$ only increases $\mathbb{E}[f]$.

After all interior sites $v \in O_M^{\mathrm{int}}$ are eliminated, we replace the remaining boundary $Y$-factor $Z_{O_M \setminus O_M^{\mathrm{int}}}(Y)$ by $\prod_{v \in O_M \setminus O_M^{\mathrm{int}}} \cosh^4(Y_v)$ (valid by FKG since the ratio is increasing in $\alpha$). Next, sending the boundary $X$-couplings $X_v \to +\infty$ for $v \in O_M \setminus O_M^{\mathrm{int}}$ only increases $\langle a_0 a_x\rangle$ (by GKS-II for fixed $\alpha$ plus FKG over $\alpha$), producing wired (equivalently $+$) boundary conditions on $O_M^{\mathrm{int}}$.

### Step 4: Exact Single-Star Integration and Two-Copy Lebowitz Replacement
Integrating out each independent $\alpha_v$ ($v \in O_M^{\mathrm{int}}$) gives a single-layer model on $O_M^{\mathrm{int}}$ (with wired/$+$BC) whose interior star weights are $w_1(a) = 1 + m_2 S_2(a) + m_4 S_4(a)$ with
$$m_2 = \frac{N_2}{Z}, \qquad m_4 = \frac{N_4}{Z},$$
where $Z, N_2, N_4$ are exact finite linear combinations of $\int_0^{\pi/2}\cosh(2m X)\cosh(2n Y)\frac{d\alpha}{\pi/2} = I_0(\beta\sqrt{2(m^2+n^2)})$ for $m, n \in \{0, 1, 2\}$.

Replacing each interior star $w_1(a)$ one by one with a constant Ising star $w_2(a) = 1 + b S_2(a) + b^2 S_4(a)$ ($b = \tanh^2 K$) and introducing two independent copies $(a, a')$ with agreement variables $t_i = a_i a'_i \in \{\pm 1\}$ and disagreement set $D_{\mathrm{dis}} = \{i : t_i = -1\}$:
- If $|D_{\mathrm{dis}} \cap \{1,2,3,4\}| \in \{0, 4\}$, $w_2(a)w_1(a') - w_1(a)w_2(a') \equiv 0$.
- If $|D_{\mathrm{dis}} \cap \{1,2,3,4\}| = 2$, the identity $S_4(a)(S_2(a)-S_2(a')) \equiv S_2(a)-S_2(a')$ yields $w_2(a)w_1(a') - w_1(a)w_2(a') = [(b - m_2) + (b m_4 - b^2 m_2)](S_2(a) - S_2(a'))$, whose contribution is $\ge 0$ by GKS-II when $(b - m_2) + (b m_4 - b^2 m_2) \ge 0$.
- If $|D_{\mathrm{dis}} \cap \{1,2,3,4\}| \in \{1, 3\}$ (say $t_1 = -1, t_2=t_3=t_4=+1$), letting $P = a_1(a_2+a_3+a_4)$ and $Q = a_2 a_3 + a_2 a_4 + a_3 a_4$, the identity $Q S_4 \equiv P$ yields
  $$w_2(a)w_1(a') - w_1(a)w_2(a') \equiv 2 C_P P - 2 C_4 S_4, \quad C_P = (b - m_2) - (b m_4 - b^2 m_2), \quad C_4 = m_4 - b^2.$$
  Conditioned on $D_{\mathrm{dis}}$, $D_{\mathrm{dis}}$ and $D_{\mathrm{dis}}^c$ are independent ferromagnetic Ising models, and by Lebowitz's (1974) 4-point inequality on $D_{\mathrm{dis}}^c$, $\mathbb{E}_{D_{\mathrm{dis}}^c}[a_x a_2 a_3 a_4] \le \mathbb{E}_{D_{\mathrm{dis}}^c}[a_x(a_2+a_3+a_4)]$, so $\mathbb{E}[(f(a)-f(a')) S_4 \mid D_{\mathrm{dis}}] \le \mathbb{E}[(f(a)-f(a')) P \mid D_{\mathrm{dis}}]$. Thus the contribution is $\ge 0$ whenever $C_4 \ge 0$ and $C_P \ge C_4 \iff (1+b)(b - m_2(1-b) - m_4) \ge 0 \iff m_2(1-b) + m_4 \le b$.

### Step 5: Subcritical 2D Ising Exponential Decay
With $b = 17157/100000$, exact rational arithmetic verifies $(3 - b)^2 > 8$, hence $b = \tanh^2 K < 3 - 2\sqrt{2} = (\sqrt{2}-1)^2$, i.e. $K < K_c = \frac{1}{2}\ln(1+\sqrt{2})$. Taking $M \to \infty$, the subcritical 2D square-lattice Ising model has a unique Gibbs measure and exponential decay of two-point correlations, giving $\langle \sigma_0 \cdot \sigma_x \rangle_\beta \le \langle a_0 a_x \rangle_{\mathbb{Z}^2, K} \le C e^{-c|x|}$ for all $x \in E$. For odd $x \in O$, Lieb's (1980) / Rivasseau's (1980) inequality on $\Lambda = \{x\}$ gives $\langle \sigma_0 \cdot \sigma_x \rangle_\beta \le \frac{\beta}{2}\sum_{u \sim x}\langle \sigma_0 \cdot \sigma_u \rangle_\beta$ with all $u \sim x$ in $E$. Therefore $\beta \le \beta_c$ and $T_c = 1/\beta_c \le 2500/2227$.

---

## Verification & Error Analysis (`run.py`)
1. **Bessel series enclosures (`i0_sqrt_u_enclosure`):** Evaluates $I_0(\sqrt{u}) = \sum_{k=0}^{24} \frac{(u/4)^k}{(k!)^2}$ in exact `Fraction` arithmetic and adds the rigorous geometric tail upper bound $t_{24}\frac{r}{1-r}$ with $r = \frac{u/4}{25^2} < 1$.
2. **Half-plane patch transfer matrix (`compute_halfplane_d1_lower`):** Computes $D_1$ on the $W=5, H=4$ patch ($L = 10$, $2^{10} = 1024$ states) using plaquette-by-plaquette factorization in exact outward-rounded integer fixed-point interval arithmetic (`SCALE = 10^12`, floor on lower bounds, ceil on upper bounds). No floating-point operations are performed anywhere. Outputs a certified rational lower bound $D \le D_1$ ($D \approx 0.3657620080$, interval width $< 10^{-10}$).
3. **Star domination (`verify_star_domination`):** Computes exact `Fraction` enclosures for $Z, N_2, N_4, m_2, m_4$ using $D$, verifies $(3 - b)^2 > 8$, $m_4^{\mathrm{lo}} \ge b^2$, $m_2^{\mathrm{hi}}(1 - b) + m_4^{\mathrm{hi}} \le b$ (margin $> 1.3 \times 10^{-5}$), and $(b - m_2^{\mathrm{hi}}) + (b m_4^{\mathrm{lo}} - b^2 m_2^{\mathrm{hi}}) \ge 0$.
