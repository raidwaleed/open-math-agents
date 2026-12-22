# Rigorous Packing Density Upper Bound for Congruent Regular Tetrahedra in $\mathbb{R}^3$

## Certified Result

This submission certifies the exact rational enclosure for the supremum packing density $\phi_T$ of non-overlapping congruent regular tetrahedra in $\mathbb{R}^3$:

$$\frac{4000}{4671} \;\le\; \phi_T \;\le\; \frac{249999998773}{250000000000} \;=\; 1 - 4.908 \times 10^{-9}.$$

- **Lower bound:** $\frac{4000}{4671} \approx 0.856347677157$ is the explicit periodic dimer-packing construction of Chen, Engel, and Glotzer (2010), *Discrete & Computational Geometry* **44**, 253–265.
- **Upper bound:** $1 - 4.908 \times 10^{-9}$ holds for **all** packings of congruent regular tetrahedra in $\mathbb{R}^3$ (arbitrary rotations and translations, with no lattice, periodic, face-to-face, or shared-edge assumptions). This improves on Gravel, Elser, and Kallus (2011) ($1 - 2.6 \times 10^{-25}$) by more than $1.8 \times 10^{16}\times$ and on the prior certified benchmark ($1 - 6.55 \times 10^{-15}$) by roughly $7.5 \times 10^{5}\times$.

---

## Self-Contained Mathematical Proof Outline

Fix a packing $\mathcal{P}$ of congruent unit-edge regular tetrahedra in $\mathbb{R}^3$. Each tetrahedron $T \in \mathcal{P}$ has volume $V(T) = \sqrt{2}/12$, altitude $h_T = \sqrt{2/3}$, dihedral angle $\theta_d = \arccos(1/3)$, dihedral solid-angle fraction $a_0 = \theta_d/(2\pi) \approx 0.19591328$, and vertex solid-angle fraction $v_0 = (3\theta_d - \pi)/(4\pi) \approx 0.04386992$. Define $\phi_{\max} = \pi - \theta_d/2$ and $s_* = 1/\sin\theta_d = 3/(2\sqrt{2}) \approx 1.060660$.

### Step 1. Exact Vertex Exclusion & Usable Edge Length

Trim every edge of every tetrahedron $T \in \mathcal{P}$ by $s = \frac{4}{25} = 0.16$ at both ends, leaving $6(1 - 2s) = 4.08$ of trimmed edge length per tetrahedron. Every trimmed edge point $p \in E_{\mathrm{trim}}(T)$ lies at distance at least $\rho = s\sqrt{2/3} \approx 0.130639$ from the two faces of $T$ not containing that edge. Two trimmed edges of the same tetrahedron are separated by at least $s = 0.16$ (for edges sharing a vertex, $\sqrt{t_1^2 + t_2^2 - t_1 t_2} \ge s$; for opposite skew edges, $1/\sqrt{2} > s$).

Set the vertex-exclusion radius $D = \frac{104}{2500} = 0.0416$. Because $2D = 0.0832 < s = 0.16$, at most one trimmed edge of any tetrahedron $T \ne T'$ can intersect $B(v', D)$ for a vertex $v'$ of $T'$, and no trimmed edge of $T'$ itself enters $B(v', D)$. Define $R_v = \rho - D \approx 0.089039 \in (D, h_T)$. If a trimmed edge of $T \ne T'$ enters $B(v', D)$ at closest point $q$ with $\delta = \|q - v'\| < D$:
1. Its removed chord length inside $B(v', D)$ is at most $2\sqrt{D^2 - \delta^2}$.
2. By the triangle inequality, $B(v', R_v) \subset B(q, \rho)$, so $T \cap B(v', R_v)$ is an unclipped dihedral wedge whose normalized area on $\partial B(v', R_v)$ is at least $\sigma_W(\delta/R_v, 0)$ (using monotonicity of $\sigma_W(s, \phi)$ in $\phi \ge 0$ and of $\sigma_W(s, 0)$ in $s \ge 0$).
3. Since $R_v < h_T$, $T'$ occupies exact fraction $v_0$ on $\partial B(v', R_v)$.

By disjointness on $\partial B(v', R_v)$, the total trimmed edge length removed by $B(v', D)$ is at most
$$C_v = (1 - v_0) \max_{\delta \in [0, D]} \frac{2\sqrt{D^2 - \delta^2}}{\sigma_W(\delta / R_v, 0)}.$$
Excluding $\bigcup_{v'} B(v', D)$ leaves usable edge set $E_{\mathrm{usable}}$ with certified length per tetrahedron (modulo $O(R^2)$ boundary terms in $[-R, R]^3$ that vanish as $R \to \infty$):
$$L \;\ge\; 6(1 - 2s) - 4 C_v \;\ge\; 1.958515 \;>\; 0.$$

### Step 2. Exact No-3-Face Clean Ball Lemma & Cap-Purity Shell

For any $p \in E_{\mathrm{usable}}(T_0)$, every vertex $v$ of every $T_i \in \mathcal{P}$ satisfies $\|p - v\| \ge D$. Set $R_{\mathrm{clean}} = \frac{\sqrt{2}}{3} D \approx 0.019610$.

**Lemma (No-3-Face Clean Ball).** *No tetrahedron $T_i \ne T_0$ can have three faces intersecting $B(p, R_{\mathrm{clean}})$.*

*Proof.* Any three faces of $T_i$ meet at a vertex $v$ with outward unit normals $n_1, n_2, n_3$ ($n_a \cdot n_b = -1/3$ for $a \ne b$). The Gram matrix $G = \frac{4}{3}I - \frac{1}{3}\mathbf{1}\mathbf{1}^T$ has inverse $G^{-1} = \frac{3}{4}(I + \mathbf{1}\mathbf{1}^T) > 0$. Setting $x_j = (p - v)\cdot n_j$, we have $\|p - v\|^2 = \frac{3}{4}\big(x_1^2 + x_2^2 + x_3^2 + (x_1 + x_2 + x_3)^2\big)$. Suppose $|x_j| < r := R_{\mathrm{clean}}$ for $j = 1, 2, 3$:
- If all $x_j \ge 0$, then $c = G^{-1}x \ge 0$, so $(p - v)\cdot(y - v) = \sum c_a (y - v)\cdot n_a \le 0$ for all $y \in T_i$; hence $\operatorname{dist}(p, T_i) = \|p - v\| \ge D > r$, contradicting $B(p, r) \cap T_i \ne \emptyset$.
- If all $x_j < 0$, then $\|p - v\|^2 < \frac{3}{4}(12 r^2) = 9 r^2$, so $\|p - v\| < 3 R_{\mathrm{clean}} < \sqrt{2/3} = h_T$ (explicitly asserted in `run.py`). Thus $p$ lies strictly inside all four half-spaces of $T_i$, contradicting $p \in T_0$ and $\operatorname{int}(T_i) \cap T_0 = \emptyset$.
- Otherwise $\min x_j \le 0 \le \max x_j$. Maximizing the convex quadratic $Q(x) = x_1^2 + x_2^2 + x_3^2 + (x_1+x_2+x_3)^2$ over vertices of $[-r, r]^3$ with mixed signs gives $Q(x) \le 6r^2$, whence $\|p - v\|^2 \le \frac{9}{2} r^2 = D^2$, contradicting $|x_j| < r$. $\square$

**Lemma (Foot-on-Segment & Cap Purity at $s_* = 3/(2\sqrt{2})$).** *For any radius $R \le R_{\mathrm{clean}}$ and any $T_i \ne T_0$ intersecting $B(p, R)$:*
1. If the infinite line of an edge $e$ of $T_i$ has distance $z_{\mathrm{line}} < s_* R$ from $p$, its perpendicular foot $q_0$ lies strictly on the finite segment $e$. Otherwise $p$ is separated from $T_i$ by the plane through an endpoint vertex $v$ perpendicular to $e$ (since all edge angles at $v$ are $60^\circ < 90^\circ$), forcing distance $t < R$ to that plane and $\|p - v\|^2 = z_{\mathrm{line}}^2 + t^2 < (s_*^2 + 1) R^2 \le \frac{17}{36} D^2 < D^2$, contradiction.
2. Consequently, inside $B(p, R)$, every $T_i \ne T_0$ with edge distance $z_i < s_* R$ intersects $B(p, R)$ in an exact unclipped dihedral wedge $W(z_i, \phi_i)$ ($\phi_i \in [0, \phi_{\max}]$ because $p \notin \operatorname{int}(T_i)$).
3. Conversely, every $T_i \ne T_0$ with all edge distances $\ge s_* R$ has $d_1 = z_i \sin a_1 \ge s_* R \sin\theta_d = R$ whenever $a_1 \in (\pi/2, \pi - \theta_d]$ (and its first plane moves away from $p$ when $a_1 \le \pi/2$), so at most one face enters $B(p, R)$: **$T_i \cap B(p, R)$ is a pure spherical cap** (eliminating outside-edge two-face wedges with $1 \le z_i/R < s_*$).

### Step 3. Exact Dihedral Wedge Integrals, Monotonicity & Lipschitz Envelopes

In a ball $B(0, 1)$ with edge at distance $s = z/r \ge 0$ and bisector angle $\phi \in [0, \phi_{\max}]$ (face angles $a_{1,2} = \phi \mp \theta_d/2$):
- For $s < 1$, integrating polar cross-sections gives exact normalized sphere area $\sigma_W(s, \phi) = \frac{1}{4\pi}\int_{a_1}^{a_2} g_s(\alpha)\,d\alpha$ and ball volume $W(s, \phi) = \frac{3}{4\pi}\int_{a_1}^{a_2} h_W(s, \alpha)\,d\alpha$, where $q = \sqrt{1-s^2}$, $t = s\cos\alpha$, $u = s\sin\alpha$, $R^2 = 1 - u^2$, $\beta = \arccos(t/R)$:
  $$g_s(\alpha) = 2q - 2t\beta, \qquad h_W(s, \alpha) = \frac{2}{3}q^3 - t(R^2\beta - qt).$$
  Both integrands are even and strictly increasing on $[0, \pi]$, so $\sigma_W, W$ are strictly increasing in $\phi$, with exact global bounds (valid for all $s \ge 0$, including $s \ge 1$):
  $$0 \;\le\; \partial_\phi \sigma_W(s, \phi) \;\le\; \frac{s}{2}, \qquad 0 \;\le\; \partial_\phi W(s, \phi) \;\le\; \frac{3}{4} s.$$
  Exact closed-form second derivatives yield rigorous panel-wise bounds
  $$|g_s''(\alpha)| \le \frac{4q^3 u^2}{R^4} + |t|(2\beta + 1), \qquad |h_W''(s,\alpha)| \le \Big(6|t|\beta + 4q + \frac{2s^2 q}{R^2}\Big)u^2 + |t|\big((1+2s^2)\beta + 3sq\big),$$
  giving certified trapezoidal enclosures on $N_A = 1024$ even panels (cross-checked at 28 points against an independent directed-rounding monotone Riemann integrator).
- For $s \ge 1$, both $\sigma_W(s, \phi)$ and $W(s, \phi)$ have exact elementary closed forms (single cap or difference of nested caps).
- **Archimedes Hat-Box One-Sided $z$-Lipschitz Bounds:** Shifting the wedge edge by $+dz$ moves face 1 outward at normal speed $\sin a_1$ and face 2 inward at speed $\sin a_2 \ge 0$. A plane sweeps at most $\frac{1}{2u}$ normalized area on $S(0, u)$ and at most $\frac{3}{4}r^2$ normalized volume in $B(0, r)$ per unit normal motion. Thus with $L_u(\phi) = \frac{1}{2}\max(0, \sin a_1)$ and $L_d(\phi) = \frac{1}{2}(\max(0, -\sin a_1) + \sin a_2)$,
  $$-\frac{L_d}{u} \le \partial_z \sigma_W(z/u, \phi) \le \frac{L_u}{u}, \qquad -\frac{3}{2}r^2 L_d \le \partial_z\big[r^3 W(z/r, \phi)\big] \le \frac{3}{2}r^2 L_u,$$
  uniformly across $z = u$ and $z = r$ with no singularity at $s = 1$.

### Step 4. Three-Scale Joint Outer-Sphere Disjunction

Order the edge distances $0 \le z_1 \le z_2 \le z_3 \le z_4 \le z_5$ of non-reference tetrahedra from $p$. Set $B_5 = 0.16$, $B_4 = 0.28$, $c_5 = 0.54$, and
$$R_5 = \frac{c_5}{s_*} R_{\mathrm{clean}}, \qquad c_4 = B_5 \frac{c_5}{s_*}, \qquad R_4 = \frac{c_4}{s_*} R_{\mathrm{clean}}, \qquad c_3 = B_4 \frac{c_4}{s_*}, \qquad R_3 = \frac{c_3}{s_*} R_{\mathrm{clean}}.$$
Directed-rounding interval arithmetic verifies
$$3\,\sigma_W(c_3, 0) + \sigma_W(c_4, 0) + \sigma_W(c_5, 0) \;>\; 1 - a_0.$$
Hence on $\partial B(p, R_{\mathrm{clean}})$, it is impossible for $z_3 < c_3 R_{\mathrm{clean}}$, $z_4 < c_4 R_{\mathrm{clean}}$, and $z_5 < c_5 R_{\mathrm{clean}}$ to hold simultaneously. Therefore $E_{\mathrm{usable}} = E_5 \sqcup E_4 \sqcup E_3$ partitions into three scales:
- **Scale 5 ($E_5$, radius $R_5$):** $z_5 \ge s_* R_5$ (all $i \ge 5$ are pure caps) and $z_4 \le B_5 R_5$ ($n_w = 4$ wedges in $[0, 0.16] \times [0, \phi_{\max}]$). Certified by 126 sparse Ball+Dirac certificates on a $2 \times 3$ box grid (evaluated over $360 \times 720$ fine cells) with exact rational (`fractions.Fraction`) cap-convexity knot verification, proving $v(R_5) \ge v_5 \ge 0.0009954$.
- **Scale 4 ($E_4$, radius $R_4$):** $z_4 \ge s_* R_4$ (all $i \ge 4$ are pure caps) and $z_3 \le B_4 R_4$ ($n_w = 3$ wedges in $[0, 0.28] \times [0, \phi_{\max}]$). Certified by 56 sparse Ball+Dirac certificates with exact rational knot verification, proving $v(R_4) \ge v_4 \ge 0.0031298$.
- **Scale 3 ($E_3$, radius $R_3$):** $z_3 \ge s_* R_3$ (all $i \ge 3$ are pure caps, while the $k - 1 \in \{0, 1, 2\}$ wedges with $z_i < s_* R_3$ lie in $[0, s_*] \times [0, \phi_{\max}]$). Certified by exact adaptive interval branch-and-bound over 25 concentric sub-balls using the sub-ball cap limit $s_{\max}(r) = \min\!\big(\frac{1}{2}, \min_{u \le r}[\frac{u}{r}\mathrm{rem}(u) + \frac{1-u/r}{2}]\big)$ and piecewise-concave minimization of $S - \Psi_{\mathrm{cap}}(S, s_{\max})$, proving $v(R_3) \ge v_3 \ge 0.0050003$.

### Step 5. Weighted Multi-Scale Fubini Harmonic Sum

For any void point $x \in \mathbb{R}^3 \setminus \bigcup \mathcal{P}$ and $j \in \{5, 4, 3\}$, if a tetrahedron $T$ has a trimmed edge point $p \in B(x, R_j)$, then $B(p, \rho) \subset B(x, \rho + R_j)$ contains volume $a_0 \frac{4}{3}\pi \rho^3$ of $T$. Volume comparison bounds the number of such tetrahedra by
$$M_j = \left\lfloor \frac{1}{a_0}\left(1 + \frac{R_j}{\rho}\right)^3 \right\rfloor \implies (M_5, M_4, M_3) = (6, 5, 5).$$
Since $2 R_5 < s$ (explicitly asserted), each tetrahedron contributes at most one trimmed edge segment of length $\le 2 R_j$ to $B(x, R_j)$, so $\mathcal{H}^1(E_j \cap B(x, R_j)) \le 2 R_j M_j$. Weighting $p \in E_j$ by $w_j = \big(\frac{4}{3}\pi R_j^3 v_j\big)^{-1}$ and applying Fubini's theorem over $[-R, R]^3$ as $R \to \infty$ gives the global void-to-solid ratio:
$$\gamma \;\ge\; \frac{2\pi L}{3 V(T)} \left(\frac{M_5}{R_5^2 v_5} + \frac{M_4}{R_4^2 v_4} + \frac{M_3}{R_3^2 v_3}\right)^{-1} \;\ge\; 4.908807 \times 10^{-9},$$
and therefore
$$\phi_T \;\le\; \frac{1}{1 + \gamma} \;\le\; \frac{249999998773}{250000000000}.$$

---

## Numerical Rigor & Verification Details

- **Dependencies:** Pure Python 3.12 standard library (`fractions`, `math`, `json`, `itertools`, `os`) + single-threaded `numpy` (`OPENBLAS_NUM_THREADS=1`). Zero third-party solvers (`scipy`, `mpmath`) are imported.
- **Exact & Outward-Rounded Arithmetic:** All geometric constants ($\pi$, $\sqrt{2}$, $\sqrt{2/3}$, $\theta_d = \arccos(1/3)$, $a_0$, $v_0$, $V(T)$, $\phi_{\max}$, $s_*$) are certified first in exact `fractions.Fraction` arithmetic (Machin's formula, exact `math.isqrt` squaring check, alternating Taylor series for $\cos$, bisected $\arccos(1/3)$) and converted to outward-rounded `Iv` float64 intervals via `math.nextafter`. All cap-convexity knot inequalities are checked in exact `Fraction` arithmetic. All trapezoidal enclosures add conservative `F64_PAD = 1e-8` cushions (>1000× worst-case binary64 rounding error) on top of the exact analytical 2nd-derivative remainder bounds, and are cross-checked at 28 points against an independent directed-rounding monotone Riemann integrator.
- **Reproducibility:**
  ```bash
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I run.py
  ```
  Runs in ~8 seconds CPU time and ~180 MB peak RSS on a single core, printing the exact certified JSON interval `{"interval": ["4000/4671", "249999998773/250000000000"]}` on its final line.
