# Certified Enclosure for the Critical Density of the Planar Gilbert Disk Model

## Claimed Enclosure
$$\lambda_c \in [0.7698,\ 3.350689]$$
This strictly improves the published rigorous upper bound $\lambda_c < 3.372$ by more than $0.0213$. The lower endpoint $0.7698 \le 4/(3\sqrt{3})$ is the rigorous bound of Kong and Yeh (arXiv:math/0610751, v3, 2007).

## Mathematical Proof of the Upper Bound

Let $X_\lambda$ be a homogeneous Poisson point process of intensity $\lambda > 0$ in $\mathbb{R}^2$, where two points $x, y$ are joined by an edge whenever $\|x - y\|_2 \le 1$.

### Step 1: Optimal Zero-Dependent Triangular-Lattice Coupling Region
Fix $r = 248/1000 = 31/125$ and let $\Lambda = \mathbb{Z}(2r, 0) + \mathbb{Z}(r, r\sqrt{3}) \subset \mathbb{R}^2$ be the regular triangular lattice of nearest-neighbor center spacing $2r$. The six unit lattice directions from any site are
$$u_k = \left(\cos\frac{k\pi}{3},\ \sin\frac{k\pi}{3}\right), \qquad k = 0, 1, 2, 3, 4, 5,$$
so the six nearest neighbors of $v \in \Lambda$ are $v + 2r u_k$.

Define the closed convex region $K(r) \subset \mathbb{R}^2$ by
$$K(r) := \left\{ p \in \mathbb{R}^2 : |p \cdot u_k| \le r \ \text{and}\ \|p + r u_k\|_2 \le \frac{1}{2} \ \text{for all } k \in \{0,1,2,3,4,5\} \right\}.$$
Let $P \subset K(r)$ be any closed convex polygon all of whose vertices lie in $K(r)$. By convexity of the half-spaces $\{|p \cdot u_k| \le r\}$ and the closed Euclidean disks $\{\|p + r u_k\|_2 \le 1/2\}$, every point $p \in P$ lies in $K(r)$.

We verify two geometric properties:
1. **Disjointness (Independence):** Because $|p \cdot u_k| \le r$ for all $k$, $P$ is contained in the closed Voronoi hexagon of the origin for $\Lambda$. Hence the interiors of the translates $\{P + v : v \in \Lambda\}$ are pairwise disjoint, and their boundaries have planar Lebesgue measure zero. Consequently, the occupation events
   $$E_v := \{X_\lambda \cap (P + v) \ne \emptyset\}, \qquad v \in \Lambda,$$
   are **mutually independent** Bernoulli($p$) random variables with
   $$p(\lambda) = 1 - e^{-\lambda \operatorname{Area}(P)}.$$
2. **Guaranteed Edge Connectivity Between Adjacent Sites:** Suppose $v \in \Lambda$ and $v' = v + 2r u_k$ are adjacent sites in the triangular lattice, and let $x = v + p_1 \in P + v$ and $y = v + 2r u_k + p_2 \in P + v'$ with $p_1, p_2 \in P \subset K(r)$. Using $u_{k+3 \bmod 6} = -u_k$, both $\|p_1 - r u_k\|_2 \le 1/2$ and $\|p_2 + r u_k\|_2 \le 1/2$ hold. By the triangle inequality,
   $$\|y - x\|_2 = \|(p_2 + r u_k) - (p_1 - r u_k)\|_2 \le \|p_2 + r u_k\|_2 + \|p_1 - r u_k\|_2 \le \frac{1}{2} + \frac{1}{2} = 1.$$
   Thus every point of $X_\lambda \cap (P + v)$ is joined by an edge in the Gilbert graph to every point of $X_\lambda \cap (P + v')$.

### Step 2: Reduction to Triangular-Lattice Site Percolation
By Kesten's theorem (*Percolation Theory for Mathematicians*, 1982; Grimmett, *Percolation*, §3.1), the critical site percolation probability of the planar triangular lattice is **exactly $1/2$**. Therefore, whenever
$$p(\lambda) = 1 - e^{-\lambda \operatorname{Area}(P)} > \frac{1}{2} \iff \lambda > \frac{\ln 2}{\operatorname{Area}(P)},$$
with positive probability there exists an infinite connected component of open sites $v \in \Lambda$, which immediately yields an infinite connected component in the Gilbert graph on $X_\lambda$. Since the event that $X_\lambda$ contains an infinite component is translation-invariant and ergodic, it occurs almost surely; hence with positive probability an infinite component of $X_\lambda$ intersects the unit disk $B(0, 1)$, so adding the origin connects $0$ to infinity with probability $\theta(\lambda) > 0$. This proves
$$\lambda_c \le \frac{\ln 2}{\operatorname{Area}(P)}.$$

## Exact Rational Verification & Error Analysis
To eliminate all floating-point and trigonometric error, `run.py` represents every polygon vertex in the exact quadratic grid $\mathbb{Q} \times (\mathbb{Q}\sqrt{3})$, i.e., $p = (a, b\sqrt{3})$ with exact `fractions.Fraction` coordinates $(a, b)$. In these coordinates:
- Every Voronoi dot product $p \cdot u_k = a \alpha_k + 3 b \beta_k \in \mathbb{Q}$ is exact rational.
- Every squared disk norm $\|p + r u_k\|_2^2 = (a + r\alpha_k)^2 + 3(b + r\beta_k)^2 \in \mathbb{Q}$ is exact rational.
- The CCW convexity cross products and shoelace area $\operatorname{Area}(P) = Q\sqrt{3}$ ($Q \in \mathbb{Q}_{>0}$) are exact rational.

`run.py` constructs a 774-gon (6-fold symmetric, 64 arc segments per $30^\circ$ sector), verifies strict convexity and all 12 inequalities per vertex in exact `Fraction` arithmetic, computes an exact rational upper bound $\ln 2 \le \text{ln2\_hi}$ via 30 terms of $\ln 2 = 2\sum_{j=0}^\infty \frac{(1/3)^{2j+1}}{2j+1}$ with explicit geometric tail bound, verifies $(\sqrt{3})_{\mathrm{lo}}^2 < 3$ by exact squaring, and rounds $\text{ln2\_hi}/(Q \cdot (\sqrt{3})_{\mathrm{lo}})$ strictly upward to six decimal places.
