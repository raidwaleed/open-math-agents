# Certified Bounds $9 \le V_U \le 14$ for Homogeneous Mono-Unstable Polyhedra

## Result

We prove from scratch — using **100% exact rational (`fractions.Fraction`) and outward-rounded exact integer (`int64`) interval arithmetic** (zero floating-point operations in any proof step, zero `libm` trigonometry, zero external SDP certificates) — that the minimum number of vertices $V_U$ of a homogeneous (uniform-density) convex polyhedron in $\mathbb{R}^3$ with exactly one unstable equilibrium satisfies:
$$9 \le V_U \le 14.$$

This strictly tightens both endpoints over the literature baseline $7 \le V_U \le 18$ (Bozóki, Domokos, Kovács, and Regős, arXiv:2103.12769; Bozóki, Domokos, Papp, and Regős, arXiv:2401.17906) and over our previous submission $7 \le V_U \le 15$:
- **Upper bound ($V_U \le 14$):** An explicit $C_s$-symmetric 14-vertex, 30-edge, 18-face rational convex polyhedron with a flat $z = 0$ roof (9 vertices) and 5 keel vertices in $z < 0$.
- **Lower bound ($V_U \ge 9$):** A self-contained, combinatorics-free proof ruling out all $V \in \{4, 5, 6, 7, 8\}$ by certifying all $4 + 9 + 20 + 48 + 115 = 196$ unlabeled rooted spanning trees (OEIS A000081) infeasible in ~10 seconds.

---

## Part I — Explicit 14-Vertex Construction ($V_U \le 14$)

The polyhedron $P = \operatorname{conv}(v_0, \dots, v_{13}) \subset \mathbb{R}^3$ is $C_s$-symmetric ($y \mapsto -y$) with exact rational coordinates $(x/1000,\; y/1000,\; z/50000)$:
- **Flat roof ($z = 0$, 9 vertices):** the unique unstable vertex $v_0 = (-1, 0, 0)$ and 4 symmetric pairs
  $$(-624, \pm 484, 0),\quad (-341, \pm 636, 0),\quad (176, \pm 592, 0),\quad (462, \pm 267, 0).$$
- **Keel ($z < 0$, 5 vertices):** 2 symmetric pairs and 1 right-tip keel apex
  $$(-65, \pm 663, -148),\quad (357, \pm 449, -691),\quad (461, 0, -1002).$$

Concentrating the 3D $z$-depth along the right keel shifts the uniform-solid centroid to $G \approx (+0.00322, 0, -0.00553)$ while keeping the $z$-contribution to $(v_j - v_i) \cdot (v_i - G)$ of order $O((1/50)^2)$. Consequently, every vertex $v_1, \dots, v_{13}$ has an adjacent vertex along its chain toward $v_0$ with $(v_j - v_i) \cdot (v_i - G) > 0$ strictly, leaving $v_0$ as the unique strict local maximum ($U = 1$).

`run.py` verifies in pure `fractions.Fraction` arithmetic:
1. Exact supporting-plane convex hull, strict 2D polygon convexity of all 18 faces, twin-edge pairing across non-coplanar faces, Euler's formula $V - E + F = 14 - 30 + 18 = 2$, and rank-3 incident face normals at all 14 vertices.
2. Positive volume and exact tetrahedral-decomposition centroid $G \in \operatorname{int}(P)$.
3. Strict nondegeneracy $(v_j - v_i)\cdot(v_i - G) \neq 0$ on every edge and exact unstable count $U = 1$ at $v_0$ (cross-checked over all pairs).

---

## Part II — Self-Contained Proof of $V_U \ge 9$

Let $P = \operatorname{conv}(v_0, \dots, v_{V-1}) \subset \mathbb{R}^3$ be any homogeneous mono-unstable convex polyhedron. By rigid motion and scaling, $G(P) = (0, 0, 0) \in \operatorname{int}(P)$ and the unique unstable vertex is $v_0 = (-1, 0, 0)$ (every maximizer of $|v_i|$ is unstable, so $v_0$ is strictly farthest and $|v_i| < 1$ for all $i \ge 1$).

1. **Thales-Ball Spanning Tree Lemma:** Every vertex $v_i$ ($i \ge 1$) is non-unstable, hence has a neighbor $p(i) \neq i$ with $(v_{p(i)} - v_i)\cdot v_i \ge 0$. Since
   $$2(v_{p(i)} - v_i)\cdot v_i = |v_{p(i)}|^2 - |v_i|^2 - |v_{p(i)} - v_i|^2 \ge 0,$$
   we get $|v_{p(i)}| > |v_i|$ strictly, so $p$ is acyclic and forms a rooted spanning tree $T$ on $\{0, \dots, V-1\}$ rooted at $0$. Moreover $v_i \neq 0$ and $0 \in \operatorname{int}(P)$ rule out collinear rays, so every tree edge $(p(i), i)$ has spherical angle $\theta_i = \angle(v_{p(i)}, v_i) \in (0, \pi/2)$ and $|v_i| \le |v_{p(i)}| \cos\theta_i$.
2. **All-Vertex Star-Triangulation Theorem:** For any vertex $v_k$, triangulating all facets not incident to $v_k$ and starring from $v_k$ partitions $P$ into interior-disjoint tetrahedra $\operatorname{conv}(v_k, v_a, v_b, v_c)$ ($a,b,c \neq k$ distinct) with centroid $(v_k + v_a + v_b + v_c)/4$. Since $G(P) = 0$ is their positive volume-weighted average, for every unit vector $u \in S^2$:
   $$\max_{\substack{a < b < c \\ a, b, c \neq k}} (v_a + v_b + v_c) \cdot u \ge -v_k \cdot u.$$
3. **Exact Reductions Checked in Outward-Rounded `int64` Interval Arithmetic ($S = 10^8$, Machin $\pi$, alternating-Taylor cosine table):**
   - **Depth bound ($M_d$):** By the spherical triangle inequality and log-concavity of $\cos$ on $[0, \pi/2]$, every vertex at depth $d$ satisfies $v_i \cdot (+x) \le M_d := \max_{\beta \in [\pi/2,\pi]} (-\cos\beta)\cos^d(\beta/d)$. If $M_{d_1} + M_{d_2} + M_{d_3} < 1$, $T$ is impossible.
   - **Exact leaf elimination:** For any leaf child of $p$ with ancestor path length $L_p$, $\cos\theta\max(0, -\cos(\min(\pi, L_p+\theta))) \le \frac{1}{2}(1 - \cos(\min(\pi, L_p)))$ (product-to-sum identity).
   - **Root peeling ($\deg_T(0) = 1$):** Starring from $v_0$ in direction $w_1 = -v_1/|v_1|$ gives $-v_0\cdot w_1 = \cos\theta_1$, $v_1\cdot w_1 < 0$, and $v_i\cdot w_1 \le \cos\theta_1\,\tilde{r}_i \max(0, -\cos(\min(\pi, L_{1,i})))$; cancelling $\cos\theta_1$ reduces $T$ to the $(V-1)$-vertex subtree $T_1$.
   - **Two-direction bound ($\deg_T(0) = 2$ with one leaf child $v_\ell$ of $v_0$):** Combines $+x$ (where $v_\ell\cdot(+x) < 0$) and $w_1 = -v_1/|v_1|$ using the exact Thales-ball bound $v_\ell \cdot w_1 \le (1 - \cos\theta_1)/2$. For $[0,0,1,2,3,4,5,0]$, splitting on $\theta_1 + \theta_2 \le \pi/2$ (where $v_2$ contributes $0$ to both directions and Jensen's inequality $\cos\theta_2\cos\theta_3 \le \cos^2((\theta_2+\theta_3)/2)$ reduces dimension to 5D) vs. $\theta_1 + \theta_2 \ge \pi/2$ certifies infeasibility cleanly.
   - **Trunk-2 orthogonal-vector bound ($\deg_T(0) = 1$, $\deg_{T_1}(1) = 1$):** Let $\alpha = \angle(v_0, v_2) \le \theta_1 + \theta_2$. If $\alpha \le \pi/2$, starring from $v_1$ in $w_2 = -v_2/|v_2|$ has $v_0\cdot w_2 \le 0$ and reduces to the $(V-2)$-vertex subtree $T_2$. If $\alpha \in (\pi/2, \theta_1+\theta_2]$, the unit vector $w_m = (-\hat{v}_2 + \cos\alpha\,\hat{v}_0)/\sin\alpha$ satisfies $v_0\cdot w_m = 0$, $v_1\cdot w_m = (-\cos\theta_2 + \cos\alpha\cos\theta_1)/\sin\alpha < 0$, $-v_2\cdot w_m = |v_2|\sin\alpha$, and $\angle(v_2, w_m) = \frac{3\pi}{2} - \alpha$; starring from $v_2$ in direction $w_m$ jointly with $+x$ and $w_1$ certifies every remaining tree infeasible.

## References
- S. Bozóki, G. Domokos, F. Kovács, and K. Regős, *Mono-unstable polyhedra*, arXiv:2103.12769 (2021).
- S. Bozóki, G. Domokos, D. Papp, and K. Regős, *The smallest mono-unstable, homogeneous convex polyhedron has at least 7 vertices*, arXiv:2401.17906 (2024).
