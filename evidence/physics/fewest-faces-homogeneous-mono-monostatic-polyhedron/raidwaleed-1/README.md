# Certified Upper Bound $F^* \le 20{,}157$ for a Homogeneous Mono-Monostatic Convex Polyhedron

## Claim

$$6 \le F^* \le 20{,}157 \qquad \text{(}\texttt{\{"interval": ["6", "20157"]\}}\text{)}$$

- **Lower bound ($F^* \ge 6$):** Known from the problem statement and [arXiv:2401.17906](https://arxiv.org/abs/2401.17906) (every homogeneous mono-unstable polyhedron has at least $7$ vertices, and no homogeneous tetrahedron is monostable, forcing at least $6$ faces).
- **Upper bound ($F^* \le 20{,}157$):** Certified in this submission by an explicit, compact, strictly simple rational convex polyhedron $P \subset \mathbb{R}^3$ with:
  - **$F = 20{,}157$ faces**, **$V = 40{,}310$ rational vertices**, **$E = 60{,}465$ edges** ($F - E + V = 2$);
  - **$S = 1$ stable face**, **$U = 1$ unstable vertex**, **$H = 0$ saddle edges** ($S - H + U = 2$);
  - **Strict nondegeneracy** in all three senses of the specification (face projections, edge-line endpoint projections, and vertex normal-cone boundaries).

This improves the first explicit published upper bound $F^* \le 56{,}946$ ([arXiv:2609.07827](https://arxiv.org/abs/2609.07827)) by **$36{,}789$ faces** (a **$2.83\times$ reduction**).

---

## 1. Construction Summary

1. **Higher-Slope Smooth $C_2$-Symmetric Gömböc:** Starting from Sloan's exact zero-centroid radial ansatz $r(\mathbf{u})^4 = 1 + g(\mathbf{u})$ on $S^2$ (for which $\mathbf{G}\cdot \operatorname{Vol} = \frac{1}{4}\int_{S^2} g(\mathbf{u})\mathbf{u}\,d\Omega$, so adding $C_2$-symmetric spherical harmonics of degrees $l = 2, 3, 4, 5$ preserves $\mathbf{G} = \mathbf{0}$ identically at all amplitudes), we optimized $17$ harmonic weights via trust-region cutting-plane `L-BFGS-B` subject to global strict convexity $\nabla^2_{S^2}(1/r) + (1/r)I_2 \succeq 0.05\,I_2$. This increased the minimum normalized radial slope $\min_{\mathbf{u}\in S^2}\frac{|\nabla_{S^2} r|/r}{\sin\theta}$ from Sloan's $0.001421$ to $0.004584$ ($3.22\times$ larger), drastically reducing the discretization density needed to eliminate spurious equilibria.
2. **Adaptive Circumscribed Dual Polyhedron:** We constructed $P = \{\mathbf{x} \in \mathbb{R}^3 : \mathbf{a}_i \cdot \mathbf{x} \le Q\}$ ($Q = 10^{11}$) using tangent half-spaces $\mathbf{a}_i \in \mathbb{Z}^3$ to the smooth Gömböc:
   - One flat South Pole base cut $\mathbf{a}_{s_0} = (0, 0, -104{,}368{,}363{,}510)$ (depth $\varepsilon_S = 1.5\times 10^{-3}$), producing a single stable face with large stability margin;
   - Elliptical level-set rings matched to the anisotropic principal curvatures $(k_0, k_1) \approx (0.752, 0.00493)$ around the North Pole, terminating in a 3-face cap that forms the unique unstable vertex;
   - Slope-adaptive Fibonacci sampling and alternating defect-driven refinement balancing $G_z \approx -5.85\times 10^{-5}$.
3. **Compact Deterministic Certificate Encoding:** To keep `run.py` strictly self-contained and below the $200\text{ KB}$ file cap (`164.7 KB`), the dual triangulation ($V = 40{,}310$ oriented triangles) and quantized 2D tangent directions ($Q_u = 10^8$) are compressed with Rossignac's Edgebreaker traversal and Touma–Gotsman parallelogram prediction (`lzma` + `base85`). Inside `run.py`, the exact integer half-space normals $\mathbf{a}_i \in \mathbb{Z}^3$ are reconstructed via libm-free Horner Taylor polynomials and Newton root iterations (verified bit-identically against `EXPECTED_A_SHA256`; minimum distance of every unrounded $Q a_{i,c}$ to a half-integer is $1.526 \times 10^{-5}$). **Crucially, none of the floating-point generation code is trusted by the proof:** once the exact integer array $\mathbf{a}_i \in \mathbb{Z}^3$ is materialized, the entire convexity, centroid, equilibrium, and nondegeneracy verification executes exclusively in exact arbitrary-precision Python `int` arithmetic.

---

## 2. Rigorous Mathematical Verification in `run.py`

All verification steps in `verify_polyhedron_exact(a_list, tris, Q)` use **zero floating-point arithmetic**, **zero external linear algebra / hull libraries**, and **zero `libm` calls**.

### Step 1: Exact $O(F)$ Combinatorial & Global Convexity Proof (Pure Python `int`)

Given exact integers $Q = 10^{11} > 0$, $\mathbf{a}_0, \dots, \mathbf{a}_{F-1} \in \mathbb{Z}^3$, and $V = 2F - 4$ oriented dual triangles $T_v = (i_v, j_v, k_v)$:

1. **Exact Rational Vertices (Cramer's Rule):** For every $v \in \{0, \dots, V-1\}$, verify $i_v, j_v, k_v$ are pairwise distinct in $\{0, \dots, F-1\}$ and
   $$D_v = \det(\mathbf{a}_{i_v}, \mathbf{a}_{j_v}, \mathbf{a}_{k_v}) > 0.$$
   Setting $\mathbf{N}_v = (\mathbf{a}_{j_v} \times \mathbf{a}_{k_v}) + (\mathbf{a}_{k_v} \times \mathbf{a}_{i_v}) + (\mathbf{a}_{i_v} \times \mathbf{a}_{j_v}) \in \mathbb{Z}^3$, the unique intersection of the three boundary planes $\mathbf{a}_{i_v}\cdot \mathbf{x} = \mathbf{a}_{j_v}\cdot \mathbf{x} = \mathbf{a}_{k_v}\cdot \mathbf{x} = Q$ is the exact rational point $\mathbf{v}_v = \frac{Q}{D_v}\mathbf{N}_v \in \mathbb{Q}^3$.
2. **Closed Connected Orientable 2-Sphere ($\mathcal{K} \cong S^2$):**
   - Every directed edge $(p, q)$ of a triangle appears once, and its reverse $(q, p)$ appears once ($2E = 3V$).
   - The dual triangle graph is connected (BFS visits all $V$ triangles).
   - Every dual vertex $f \in \{0, \dots, F-1\}$ has degree $\ge 3$ and a single closed cyclic link of incident triangles (no pinched vertices, so $|\mathcal{K}|$ is a closed orientable 2-manifold).
   - $F - E + V = 2$, hence $|\mathcal{K}| \cong S^2$.
3. **Global Star-Shaped Embedding ($\pi \circ \Phi : |\mathcal{K}| \xrightarrow{\sim} S^2$):**
   - On triangle interiors, $D_v > 0$ implies the radial projection $\pi(\mathbf{x}) = \mathbf{x}/\|\mathbf{x}\|$ is orientation-preserving and nonsingular.
   - Across every shared edge $(p, q)$ between $(p, q, r)$ and $(q, p, l)$, $\det(\mathbf{a}_p, \mathbf{a}_q, \mathbf{a}_r) > 0$ and $\det(\mathbf{a}_p, \mathbf{a}_q, \mathbf{a}_l) = -\det(\mathbf{a}_q, \mathbf{a}_p, \mathbf{a}_l) < 0$, so $\mathbf{a}_r$ and $\mathbf{a}_l$ lie on strictly opposite sides of $\operatorname{span}(\mathbf{a}_p, \mathbf{a}_q)$.
   - Around every dual vertex $\mathbf{a}_f$, choosing an exact integer orthogonal tangent basis $(\mathbf{u}_f, \mathbf{w}_f = \mathbf{a}_f \times \mathbf{u}_f)$ gives 2D projections $(X_t, Y_t) = (\mathbf{u}_f\cdot\mathbf{a}_{q_t}, \mathbf{w}_f\cdot\mathbf{a}_{q_t})$ with strictly positive cross products $X_t Y_{t+1} - Y_t X_{t+1} = \|\mathbf{u}_f\|^2 \det(\mathbf{a}_f, \mathbf{a}_{q_t}, \mathbf{a}_{q_{t+1}}) > 0$, so each angular step lies strictly in $(0, \pi)$. Counting half-plane transitions verifies exact winding number $= 1$ at every $f \in \{0, \dots, F-1\}$.
   - Thus $\pi \circ \Phi : |\mathcal{K}| \to S^2$ is a local homeomorphism between compact connected 2-spheres. Since $S^2$ is simply connected, it is a global homeomorphism, so $\Phi(|\mathcal{K}|)$ bounds a compact star-shaped polyhedral body $K^\circ$ containing $\mathbf{0}$ in its interior.
4. **Local-to-Global Strict Convexity & Polar Duality:**
   - Across every adjacent pair $T_v = (p, q, r)$ and $T_w = (q, p, l)$, we verify the exact integer strict inequality
     $$\mathbf{a}_l \cdot \mathbf{N}_v < D_v \iff \mathbf{a}_l \cdot (\mathbf{v}_v / Q) < 1.$$
   - Hence every dihedral edge of $\partial K^\circ$ is strictly convex. By the Tietze–Nakajima / Van Heijenoort local-to-global convexity theorem, $K^\circ = \operatorname{conv}(\mathbf{a}_0, \dots, \mathbf{a}_{F-1})$ is strictly convex with exactly $F$ vertices $\mathbf{a}_i$ and $V = 2F - 4$ non-coplanar triangular facets $T_v$.
   - By polarity ($Q > 0$), $P = \{\mathbf{x} \in \mathbb{R}^3 : \mathbf{a}_i \cdot \mathbf{x} \le Q\;\forall i\}$ is a compact, strictly simple convex 3-polytope containing $\mathbf{0} \in \operatorname{int}(P)$, with exact rational vertices $\mathbf{v}_v = \frac{Q}{D_v}\mathbf{N}_v$, exact edges $[\mathbf{v}_v, \mathbf{v}_w]$, and exact convex polygonal facets $F_f$ in cyclic vertex order `face_cycles[f]`.

### Step 2: 128-Bit Outward-Rounded Dyadic Centroid Enclosure

Every rational vertex coordinate is enclosed in a $2^{-128}$-scaled integer interval $[v_{\text{lo}}, v_{\text{hi}}]$ via exact floor/ceiling integer division (`//` and `-((-n)//d)`). All interval multiplications (`_iv_mul`) and positive-denominator divisions (`_iv_div_pos`) round strictly outward using exact bit shifts (`>> 128` and `-((-x) >> 128)`).

Triangulating each convex polygonal facet $F_f$ from its first vertex yields $4F - 12 = 80{,}616$ disjoint origin-apex tetrahedra $(\mathbf{0}, \mathbf{p}_0, \mathbf{p}_t, \mathbf{p}_{t+1})$. We assert strictly positive lower volume bound $w_{\text{lo}} > 0$ on every single tetrahedron, sum $6\operatorname{Vol}(P)$ and $24\operatorname{Vol}(P)\mathbf{G} = \sum w_{f,t}(\mathbf{p}_0 + \mathbf{p}_t + \mathbf{p}_{t+1})$, and divide outward to obtain a certified box $\mathbf{G} \in [\mathbf{G}_{\text{lo}}, \mathbf{G}_{\text{hi}}]$ of maximum coordinate width $4.10 \times 10^{-35}$.

### Step 3: Exact 128-Bit Equilibrium & Nondegeneracy Proof

First we verify $Q - \mathbf{a}_i \cdot \mathbf{G} > 0$ strictly over $[\mathbf{G}_{\text{lo}}, \mathbf{G}_{\text{hi}}]$ for all $F$ faces, proving $\mathbf{G} \in \operatorname{int}(P)$. Then for every primal edge $e = (v, w) = F_i \cap F_j$:

1. **Faces (Linear Exact Form, Zero Division):** The orthogonal projection $PG_i = \mathbf{G} + \frac{Q - \mathbf{a}_i \cdot \mathbf{G}}{|\mathbf{a}_i|^2}\mathbf{a}_i$ satisfies
   $$|\mathbf{a}_i|^2(\mathbf{a}_j \cdot PG_i - Q) = \mathbf{c}_{ij} \cdot \mathbf{G} - K_{ij}, \qquad \mathbf{c}_{ij} = |\mathbf{a}_i|^2\mathbf{a}_j - (\mathbf{a}_i\cdot\mathbf{a}_j)\mathbf{a}_i \in \mathbb{Z}^3,\quad K_{ij} = Q(|\mathbf{a}_i|^2 - \mathbf{a}_i\cdot\mathbf{a}_j)\in\mathbb{Z}.$$
   Because $F_i$ is a convex polygon bounded by its adjacent half-spaces $j \sim i$:
   - On the unique stable face $s_0$, $\text{hi}(\mathbf{c}_{s_0 j}\cdot\mathbf{G} - K_{s_0 j}) < 0$ for every $j \sim s_0$ ($PG_{s_0} \in \operatorname{int}(F_{s_0})$).
   - On every other face $i \ne s_0$, $\exists j \sim i$ with $\text{lo}(\mathbf{c}_{ij}\cdot\mathbf{G} - K_{ij}) > 0$ ($PG_i \notin F_i$, hence $PG_i \notin \partial F_i$).
2. **Vertices:** Because $P$ is convex and simple, $T_P(\mathbf{v}_v) = \operatorname{cone}\{\mathbf{v}_w - \mathbf{v}_v : w \sim v\}$ and $N_P(\mathbf{v}_v) = T_P(\mathbf{v}_v)^\circ$. Evaluating $d_{v\to w} = (\mathbf{v}_w - \mathbf{v}_v)\cdot(\mathbf{v}_v - \mathbf{G})$ in 128-bit interval arithmetic:
   - On the unique unstable vertex $u_0$, $\text{hi}(d_{u_0\to w}) < 0$ for all 3 neighbors $w \sim u_0$ ($\mathbf{v}_{u_0} - \mathbf{G} \in \operatorname{int}(N_P(u_0))$).
   - On every other vertex $v \ne u_0$, $\exists w \sim v$ with $\text{lo}(d_{v\to w}) > 0$ ($\mathbf{v}_v - \mathbf{G} \notin N_P(v)$, hence $\mathbf{v}_v - \mathbf{G} \notin \partial N_P(v)$).
3. **Edges & Edge Nondegeneracy:** For the foot $\mathbf{p}_e = \mathbf{v}_v + t(\mathbf{v}_w - \mathbf{v}_v)$ of $\mathbf{G}$ onto the line of $e = F_i \cap F_j$:
   - $t > 0 \iff d_{v\to w} < 0$ and $t < 1 \iff d_{w\to v} < 0$. We verify both $0 \notin [d_{v\to w}]$ and $0 \notin [d_{w\to v}]$ strictly for all $E = 60{,}465$ edges, proving $\mathbf{p}_e \notin \{\mathbf{v}_v, \mathbf{v}_w\}$ (edge relative-boundary nondegeneracy).
   - Since $\mathbf{a}_i\cdot\mathbf{p}_e = \mathbf{a}_j\cdot\mathbf{p}_e = Q$, writing $\mathbf{p}_e - \mathbf{G} = c_i \mathbf{a}_i + c_j \mathbf{a}_j$ gives $(|\mathbf{a}_i\times\mathbf{a}_j|^2) c_i = -(\mathbf{c}_{ji}\cdot\mathbf{G} - K_{ji})$ and $(|\mathbf{a}_i\times\mathbf{a}_j|^2) c_j = -(\mathbf{c}_{ij}\cdot\mathbf{G} - K_{ij})$.
   - For every edge $e$, we verify at least one of $\text{lo}(d_{v\to w}) > 0$ ($t < 0$), $\text{lo}(d_{w\to v}) > 0$ ($t > 1$), $\text{lo}(\mathbf{c}_{ji}\cdot\mathbf{G} - K_{ji}) > 0$ ($c_i < 0$), or $\text{lo}(\mathbf{c}_{ij}\cdot\mathbf{G} - K_{ij}) > 0$ ($c_j < 0$), certifying $H = 0$ and zero boundary equilibria on every open edge.

---

## 3. Running & Verification

```bash
python3 -I run.py
```

- **Dependencies:** Python 3.12 standard library + core `numpy` only (no `scipy`, no `mpmath`).
- **Runtime:** ~5 seconds on 1 CPU core.
- **Self-test:** `run_self_test()` independently validates `verify_polyhedron_exact` on a regular tetrahedron ($F=4, V=4, E=6, S=4, U=4, H=6, \mathbf{G}=\mathbf{0}$) before verifying the $20{,}157$-face polyhedron.
- **Final output line:** `{"interval": ["6", "20157"]}`.
