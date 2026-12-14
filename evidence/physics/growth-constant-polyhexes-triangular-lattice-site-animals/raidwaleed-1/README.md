# Certified Upper Bound on the Growth Constant of Polyhexes ($\lambda_H \le 5.669$)

## Result

We prove the rigorous upper bound

$$\lambda_H = \lim_{n \to \infty} H(n)^{1/n} \le 5.669 = \frac{5669}{1000},$$

strictly tightening the previously best proved upper bound $\lambda_H \le 5.9047$ of Vöge and Guttmann (*Theoret. Comput. Sci.* 307 (2003) 433–453) by more than $0.235$. Combined with the refereed lower bound $4.80 \le 4.8049 \le \lambda_H$ from the same paper, this certifies the rigorous enclosure

$$\lambda_H \in [4.80,\, 5.669].$$

## Mathematical Proof

### 1. Canonical BFS Spanning-Tree Traversal of Fixed Polyhexes

Represent the triangular lattice $\mathbb{T}$ by $\mathbb{Z}^2$ with basis $e_1 = (1, 0)$ and $e_2 = (1/2, \sqrt{3}/2)$, so that the squared Euclidean norm is $\|(x, y)\|^2 = x^2 + xy + y^2$. The six unit steps in counter-clockwise order are
$$d_0 = (1,0),\quad d_1 = (0,1),\quad d_2 = (-1,1),\quad d_3 = (-1,0),\quad d_4 = (0,-1),\quad d_5 = (1,-1),$$
with $60^\circ$ counter-clockwise rotation $R(x, y) = (-y, x + y)$ and reflection across $d_0$ given by $\rho(x, y) = (x + y, -y)$. Both $R$ and $\rho$ are lattice isometries preserving $\|\cdot\|^2$. Let $N[p] = \{p\} \cup \{p + d_i : 0 \le i < 6\}$ denote the closed neighborhood of $p$.

Order $\mathbb{Z}^2$ lexicographically by $(y, x)$. Every fixed polyhex $P$ of size $n$ has a unique translation whose lexicographically smallest site is $v_1 = (0, 0)$, so every $u \in P$ satisfies $u \ge (0, 0)$.

Fix two finite symmetric relative windows:
$$W_A = \{p \in \mathbb{Z}^2 : \|p\|^2 \le 16\} \quad (61\text{ sites}), \qquad W_F = \{p \in \mathbb{Z}^2 : \|p\|^2 \le 4\} \quad (19\text{ sites}).$$
Both windows are invariant under $\rho$. Fix the canonical front-neighbor inspection order $\mathrm{FRONT} = (d_0, d_5, d_1) = ((1,0), (1,-1), (0,1))$ (Straight, Right, Left).

We run a deterministic breadth-first search (FIFO queue $Q$) on $P$ maintaining a set $D \subseteq \mathbb{Z}^2$ of **decided** sites and attaching to each queued vertex $v \in P$ a local lattice isometry $B_v$ (mapping $(0,0) \mapsto v$ and $d_0$ to the incoming edge direction $\mathrm{dir}(v)$) together with a local state $(A_v, F_v) \subseteq W_A \times W_F$:

1. **Initialization.** Set $D = \{u \in \mathbb{Z}^2 : u < (0,0)\} \cup \{(0,0)\}$. Push $(v_1, B_{v_1}, A_{v_1}, F_{v_1})$ to $Q$, where $v_1 = (0,0)$, $B_{v_1} = R$ (virtual incoming direction $d_1 = (0,1)$), $A_{v_1} = \{(0,0), (-1,0), (-1,1), (0,-1)\}$, and $F_{v_1} = \emptyset$. Note that $B_{v_1}(A_{v_1}) = \{(0,0), (0,-1), (-1,0), (1,-1)\} \subseteq D$.
2. **Pop and Canonicalize.** Pop $(v, B_v, A_v, F_v)$ from the front of $Q$. Compare $(A_v, F_v)$ with $(\rho(A_v), \rho(F_v))$ under the fixed integer bitmask order; let $g \in \{\mathrm{id}, \rho\}$ be the first element minimizing $(g(A_v), g(F_v))$. Set $B'_v = B_v \circ g^{-1}$ and canonical state $\sigma(v) = (A'_v, F'_v) = (g(A_v), g(F_v))$. Because $\rho(d_0) = d_0$, $B'_v$ still maps $d_0$ to $\mathrm{dir}(v)$.
3. **Expand.** Let $U(A'_v) = (d \in \mathrm{FRONT} : d \notin A'_v)$ in the fixed order of $\mathrm{FRONT}$. Inspect $u_d = v + B'_v(d)$ for each $d \in U(A'_v)$ in order: if $u_d \notin D$, add $u_d$ to $D$; if in addition $u_d \in P$, record $d$ in the ordered child list $C(v) = (c_0, \dots, c_{m-1}) \subseteq U(A'_v)$ and push child $u_{c_j}$ to the back of $Q$ with frame $B_{u_{c_j}} = B'_v \circ R_{\mathrm{idx}(c_j)}$ (mapping $d_0$ to $u_{c_j} - v$) and local state $(A_{u_{c_j}}, F_{u_{c_j}})$ computed below.

### 2. Completeness and Local-Context Invariants

We maintain two invariants whenever $(v, B_v, A_v, F_v)$ is popped from $Q$:

- **(I1)** $v + B_v(A_v) \subseteq D(v)$ (every site in $A_v$ is already decided when $v$ is popped).
- **(I2)** Every site in $v + B_v(F_v)$ belongs to $P$ and was pushed to $Q$ **strictly before** $v$ was popped.

**Completeness of the three front neighbors.** At the root $v_1 = (0,0)$, the three non-front neighbors are $(-1,0)$, $(0,-1)$, and $(1,-1)$, all of which lie in $D(v_1)$. For any non-root vertex $v$ discovered from parent $p$ along $\mathrm{dir}(v) = v - p$, the three non-front neighbors of $v$ are $p$ and the two common neighbors of $p$ and $v$, all lying in $N[p]$. Since $p$ was popped before $v$ and all of $N[p]$ was in $D$ upon completion of $p$'s pop, every neighbor of $v$ outside $D(v)$ must be one of the three front neighbors in $\mathrm{FRONT}$ (and by (I1), must lie in $U(A'_v)$). Thus every vertex of the connected set $P$ is discovered and $T(P)$ is a spanning tree of $P$.

**Invariant preservation for child $c_j \in C(v)$.** When $c_j$ is later popped:
1. $A'_v \subseteq D(v) \subseteq D(c_j)$ (since $D$ is monotone).
2. $N[v] \subseteq D(c_j)$ (all six neighbors of $v$ are in $D$ once $v$ finishes popping).
3. $N[w] \subseteq D(c_j)$ for every $w \in F'_v$: by (I2), $w \in P$ was pushed strictly before $v$ was popped, while $c_j$ is pushed during $v$'s pop; by FIFO order, $w$ is popped strictly before $c_j$.
4. $N[c_i] \subseteq D(c_j)$ for every earlier sibling $i < j$: $c_i$ is pushed before $c_j$, so by FIFO order $c_i$ is popped strictly before $c_j$.
5. Every later sibling $c_i$ ($i > j$) belongs to $P$ and is pushed during $v$'s pop, which occurs strictly before $c_j$ is popped (since $c_j$ is only popped in a strictly later loop iteration).

Re-centering at $c_j$, rotating by $R^{-\mathrm{idx}(c_j)}$ so the incoming edge becomes $d_0$, and intersecting with $W_A$ and $W_F$ respectively (which only discards sites) yields $(A_{c_j}, F_{c_j})$ satisfying (I1) and (I2), and its canonical representative $\sigma(c_j)$ depends solely on $\sigma(v)$, $C(v)$, and $j$.

### 3. Injection and Exact Integer Supersolution Theorem

**Injection.** Let $T(P)$ be the rooted tree in which each node $v$ is labeled by its ordered child subset $C(v) \subseteq U(\sigma(v))$. Replaying the FIFO queue from the fixed root $(v_1, B_{v_1}, A_{v_1}, F_{v_1})$, at each popped node $(v, B_v, A_v, F_v)$ the canonicalizing element $g \in \{\mathrm{id}, \rho\}$ (and hence $B'_v$ and $\sigma(v)$) is uniquely determined; the label $C(v)$ then uniquely determines the global $\mathbb{Z}^2$-coordinates, frame $B_{u_{c_j}}$, and local state $(A_{u_{c_j}}, F_{u_{c_j}})$ of every child. Hence $P \mapsto T(P)$ is injective from fixed $n$-polyhexes into $n$-vertex trees generated from state $s_0 = 0$.

The reachable state space has $M = 45{,}703$ canonical states. Let $c_s(n)$ be the number of $n$-vertex trees generated from state $s$, and let $G_s(z) = \sum_{n \ge 1} c_s(n) z^n$. Then
$$G_s(z) = z \cdot P_s(G_0(z), \dots, G_{M-1}(z)), \qquad P_s(y) = \sum_{C \subseteq U(s)} \prod_{c \in C} y_{\mathrm{child}(s, C, c)}.$$

**Theorem (Supersolution Bound).** If $z \in \mathbb{Q}_{>0}$ and $y \in \mathbb{Q}_{>0}^M$ satisfy $z \cdot P_s(y) \le y_s$ for every $s \in \{0, \dots, M-1\}$, then by induction on height $k \ge 0$ the $k$-th Picard iterate $G_s^{(k)}(z)$ (starting from $G_s^{(0)} = 0$) satisfies $G_s^{(k)}(z) \le y_s$ for all $k, s$. Since $P_s$ has non-negative coefficients and every $n$-vertex tree has height $\le n$,
$$H(n) z^n \le c_0(n) z^n \le G_0^{(n)}(z) \le y_0 \qquad \forall n \ge 1,$$
whence $\lambda_H = \lim_{n \to \infty} H(n)^{1/n} \le 1/z$.

## Error Analysis and Certification

- **Zero floating-point trust:** Floating-point Picard iteration is used solely as an untrusted oracle to produce positive integers $Y_s \in \mathbb{Z}_{>0}$ with $y_s = Y_s / D$, $D = 10^8$. The proof relies exclusively on `verify_exact_supersolution`, which checks in exact arbitrary-precision Python integer arithmetic at $z = 1000/5669$:
  $$1000 \cdot \sum_{\mathrm{prod}} D^{3 - \deg(\mathrm{prod})} \prod_{c \in \mathrm{prod}} Y_c \le 5669 \cdot D^2 \cdot Y_s \qquad \forall s \in \{0, \dots, 45{,}702\}.$$
  Dividing both sides by $5669 \cdot D^3 > 0$ yields the exact rational inequality $z \cdot P_s(y) \le y_s$ with zero rounding error.
- **Independent sanity check:** `run.py` verifies exact tree counts $c_0(1..6) \ge H(1..6) = (1, 3, 11, 44, 186, 814)$ (OEIS A001207).
- **Determinism and footprint:** Uses Python 3.12 standard library only, deterministic, no network, $< 200\text{ KB}$ file size, completes in $< 30\text{ s}$ on 1 CPU with $< 200\text{ MB}$ RAM.
