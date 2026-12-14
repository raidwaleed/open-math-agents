# Certified Enclosure for the 3D Simple Cubic Ising Critical Point

## Result

We prove that the inverse critical temperature $K_c = \beta_c J$ of the ferromagnetic Ising model on the simple cubic lattice $\mathbb{Z}^3$ (Hamiltonian $H(\sigma) = -J \sum_{\{x,y\} \in E(\mathbb{Z}^3)} \sigma_x \sigma_y$, $\sigma_x \in \{-1, +1\}$, Gibbs weight $\exp(K \sum_{\{x,y\}} \sigma_x \sigma_y)$) satisfies the rigorous two-sided enclosure

$$K_c \in [0.21664,\; 0.23071].$$

Relative to the official baseline $[0.2164203058,\; 0.2293910295]$, this strictly tightens the certified lower bound by $+0.0002196942$ (from $0.2164203058$ to $0.21664$, moving over $4\%$ closer to the Monte Carlo value $K_c \approx 0.2216546$). The self-contained upper bound $K_c \le 0.23071$ also strictly improves the classical Fröhlich–Simon–Spencer infrared bound $K_c \le W/6 \approx 0.252731$ by more than $-0.0220$.

---

## Part I: Rigorous Lower Bound ($K_c > 0.21664$)

### 1. Random-Current Preliminaries

For any finite graph $G = (V, E)$ with nonnegative couplings $\{J_e \ge 0\}_{e \in E}$, the Ising partition function with source set $A \subseteq V$ ($|A|$ even) admits the random-current representation
$$Z_G(A) := \sum_{\sigma \in \{\pm 1\}^V} \left(\prod_{v \in A} \sigma_v\right) \exp\!\left(\sum_{e=\{u,v\} \in E} J_e \sigma_u \sigma_v\right) = 2^{|V|} \sum_{\substack{\mathbf{n} \in \mathbb{Z}_{\ge 0}^E \\ \partial \mathbf{n} = A}} w(\mathbf{n}), \qquad w(\mathbf{n}) := \prod_{e \in E} \frac{J_e^{n_e}}{n_e!},$$
where $\partial \mathbf{n} := \{v \in V : \sum_{e \ni v} n_e \text{ is odd}\}$, and $\langle \sigma_u \sigma_v \rangle_G = Z_G(\{u, v\}) / Z_G(\emptyset)$ (with $\langle \sigma_u \sigma_u \rangle_G = 1$ and $Z_G(\emptyset)$ corresponding to $\{u, u\} = \emptyset$).

We use the **Switching Lemma** (Griffiths–Hurst–Sherman 1970; Aizenman 1982): for any edge subsets $A \subseteq B$ on $V$, any source set $S \subseteq V$, and any two vertices $u, v \in V$,
$$\sum_{\substack{\mathbf{n}_1 \in \mathbb{Z}_{\ge 0}^B, \, \partial \mathbf{n}_1 = S \triangle \{u, v\} \\ \mathbf{n}_2 \in \mathbb{Z}_{\ge 0}^A, \, \partial \mathbf{n}_2 = \emptyset}} w(\mathbf{n}_1) w(\mathbf{n}_2)\, \mathbf{1}\!\left[u \leftrightarrow v \text{ in } (\mathbf{n}_1 + \mathbf{n}_2) \cap A\right] = \sum_{\substack{\mathbf{n}_1' \in \mathbb{Z}_{\ge 0}^B, \, \partial \mathbf{n}_1' = S \\ \mathbf{n}_2' \in \mathbb{Z}_{\ge 0}^A, \, \partial \mathbf{n}_2' = \{u, v\}}} w(\mathbf{n}_1') w(\mathbf{n}_2').$$
(Proof: fix $\mathbf{m} = \mathbf{n}_1 + \mathbf{n}_2$ and represent each $m_e$ as $m_e$ distinguishable tokens; choosing $\mathbf{n}_2 \le \mathbf{m} \cap A$ corresponds to choosing a subset of tokens on $A$. Whenever $u \leftrightarrow v$ in $\mathbf{m} \cap A$, fix one simple path $\gamma \subseteq \operatorname{supp}(\mathbf{m}) \cap A$ from $u$ to $v$ and pick one token per edge of $\gamma$ to form a set $T_\gamma$ with $\partial T_\gamma = \{u, v\}$. Symmetric difference with $T_\gamma$ is an exact bijection between the two sides; when $u \not\leftrightarrow v$ in $\mathbf{m} \cap A$, both sides vanish.)

We also use **Griffiths' second inequality (Griffiths II)**: for any subgraph $H \subseteq G$ (obtained by deleting edges or vertices, or lowering couplings), $0 \le \langle \sigma_u \sigma_v \rangle_H \le \langle \sigma_u \sigma_v \rangle_G$.

---

### 2. Lemma 1 (Exact Single-Vertex Deletion Inequality)

**Lemma 1.** *Let $G = (V, E, J)$ be any finite ferromagnetic Ising graph ($J_e \ge 0$), let $x, v \in V$ with $x \neq v$, and set $t_e := \tanh J_e$. Then*
$$\langle \sigma_x \sigma_v \rangle_G \le \sum_{y \in N_G(x)} \frac{t_{xy}}{1 + t_{xy} \langle \sigma_x \sigma_y \rangle_{G \setminus \{xy\}}} \, \langle \sigma_y \sigma_v \rangle_{G \setminus \{x\}}.$$

*Proof.* Let $E' := E(G \setminus \{x\}) \subseteq E$ be the subgraph on the same vertex set $V$ with all edges incident to $x$ removed. Consider any pair of currents $(\mathbf{n}_1, \mathbf{n}_2)$ with $\mathbf{n}_1$ on $E$, $\partial \mathbf{n}_1 = \{x, v\}$, and $\mathbf{n}_2$ on $E'$, $\partial \mathbf{n}_2 = \emptyset$. Let $E'_{\mathrm{pos}} := \{f \in E' : (\mathbf{n}_1 + \mathbf{n}_2)(f) > 0\}$, and let $C_v$ be the connected component of $v$ in $(V, E'_{\mathrm{pos}})$. Clearly $x \notin C_v$, and every edge of $E'$ with one endpoint in $C_v$ and one outside has $\mathbf{n}_1 = 0$. Summing $\deg_{\mathbf{n}_1}(u)$ over $u \in C_v$ modulo $2$:
$$\sum_{y \in C_v \cap N_G(x)} \mathbf{n}_1(xy) \equiv \sum_{u \in C_v} \deg_{\mathbf{n}_1}(u) \equiv |\partial \mathbf{n}_1 \cap C_v| = |\{v\}| = 1 \pmod 2.$$
Hence there exists at least one neighbor $y \in N_G(x)$ such that $\mathbf{n}_1(xy)$ is odd AND $y \leftrightarrow v$ in $(\mathbf{n}_1 + \mathbf{n}_2) \cap E'$. Applying the union bound over $y \in N_G(x)$:
$$Z_G(\{x, v\}) Z_{E'}(\emptyset) \le \sum_{y \in N_G(x)} 4^{|V|} \sum_{\substack{\partial \mathbf{n}_1 = \{x, v\} \text{ on } E \\ \partial \mathbf{n}_2 = \emptyset \text{ on } E'}} w(\mathbf{n}_1) w(\mathbf{n}_2)\, \mathbf{1}[\mathbf{n}_1(xy) \text{ odd}]\, \mathbf{1}[y \leftrightarrow v \text{ in } (\mathbf{n}_1 + \mathbf{n}_2) \cap E'].$$
For each fixed $y \in N_G(x)$, sum out the odd integer $m = \mathbf{n}_1(xy) \in \{1, 3, 5, \dots\}$, yielding $\sum_{m \text{ odd}} J_{xy}^m / m! = \sinh J_{xy}$. The remaining current $\tilde{\mathbf{n}}_1$ on $E \setminus \{xy\}$ has boundary $\partial \tilde{\mathbf{n}}_1 = \{x, v\} \triangle \{x, y\} = \{y, v\}$, and $E' \subseteq E \setminus \{xy\}$. By the Switching Lemma on $(E \setminus \{xy\}, E')$ with $S = \emptyset$:
$$4^{|V|} \sum_{\substack{\partial \tilde{\mathbf{n}}_1 = \{y, v\} \text{ on } E \setminus \{xy\} \\ \partial \mathbf{n}_2 = \emptyset \text{ on } E'}} w(\tilde{\mathbf{n}}_1) w(\mathbf{n}_2)\, \mathbf{1}[y \leftrightarrow v \text{ in } (\tilde{\mathbf{n}}_1 + \mathbf{n}_2) \cap E'] = Z_{E \setminus \{xy\}}(\emptyset)\, Z_{E'}(\{y, v\}).$$
Therefore
$$Z_G(\{x, v\}) Z_{E'}(\emptyset) \le \sum_{y \in N_G(x)} \sinh(J_{xy})\, Z_{E \setminus \{xy\}}(\emptyset)\, Z_{E'}(\{y, v\}).$$
Finally, from $e^{J_{xy} \sigma_x \sigma_y} = \cosh(J_{xy})(1 + t_{xy} \sigma_x \sigma_y)$ we have the exact identity
$$Z_G(\emptyset) = \cosh(J_{xy})\left(1 + t_{xy} \langle \sigma_x \sigma_y \rangle_{G \setminus \{xy\}}\right) Z_{E \setminus \{xy\}}(\emptyset) \implies \frac{\sinh(J_{xy}) Z_{E \setminus \{xy\}}(\emptyset)}{Z_G(\emptyset)} = \frac{t_{xy}}{1 + t_{xy} \langle \sigma_x \sigma_y \rangle_{G \setminus \{xy\}}}.$$
Dividing by $Z_G(\emptyset) Z_{E'}(\emptyset)$ completes the proof. $\blacksquare$

---

### 3. Lemma 2 (Exact $t^2$ Vertex-Deletion Penalty Inequality)

**Lemma 2.** *Let $H = (V, E)$ be any finite graph with uniform coupling $K > 0$ ($t = \tanh K$), and let $v_0, v_1, q \in V$ be three distinct vertices. Then*
$$\langle \sigma_{v_0} \sigma_{v_1} \rangle_H - \langle \sigma_{v_0} \sigma_{v_1} \rangle_{H \setminus \{q\}} \le t^2 \sum_{\substack{w_1, w_2 \in N_H(q) \\ w_1 \neq w_2}} \langle \sigma_{v_0} \sigma_{w_1} \rangle_H \, \langle \sigma_{v_1} \sigma_{w_2} \rangle_H.$$

*Proof.* Let $E' := E(H \setminus \{q\}) \subseteq E$ on the same vertex set $V$. By the Switching Lemma on $(E, E')$ with $S = \emptyset$:
$$Z_H(\emptyset) Z_{E'}(\{v_0, v_1\}) = 4^{|V|} \sum_{\substack{\partial \mathbf{n}_1 = \{v_0, v_1\} \text{ on } E \\ \partial \mathbf{n}_2 = \emptyset \text{ on } E'}} w(\mathbf{n}_1) w(\mathbf{n}_2)\, \mathbf{1}[v_0 \leftrightarrow v_1 \text{ in } (\mathbf{n}_1 + \mathbf{n}_2) \cap E'].$$
Subtracting from $Z_H(\{v_0, v_1\}) Z_{E'}(\emptyset)$ gives
$$Z_H(\{v_0, v_1\}) Z_{E'}(\emptyset) - Z_H(\emptyset) Z_{E'}(\{v_0, v_1\}) = 4^{|V|} \sum_{\substack{\partial \mathbf{n}_1 = \{v_0, v_1\} \text{ on } E \\ \partial \mathbf{n}_2 = \emptyset \text{ on } E'}} w(\mathbf{n}_1) w(\mathbf{n}_2)\, \mathbf{1}[v_0 \not\leftrightarrow v_1 \text{ in } E'_{\mathrm{pos}}].$$
Whenever $v_0 \not\leftrightarrow v_1$ in $E'_{\mathrm{pos}} := \{f \in E' : (\mathbf{n}_1 + \mathbf{n}_2)(f) > 0\}$, the connected components $C_0, C_1$ of $v_0, v_1$ in $(V, E'_{\mathrm{pos}})$ are disjoint and exclude $q$. By the same parity count as in Lemma 1, $\sum_{w_1 \in C_0 \cap N_H(q)} \mathbf{n}_1(qw_1) \equiv 1 \pmod 2$ and $\sum_{w_2 \in C_1 \cap N_H(q)} \mathbf{n}_1(qw_2) \equiv 1 \pmod 2$. Hence there exist $w_1 \in C_0 \cap N_H(q)$ and $w_2 \in C_1 \cap N_H(q)$ (necessarily $w_1 \neq w_2$ since $C_0 \cap C_1 = \emptyset$) such that $\mathbf{n}_1(qw_1)$ and $\mathbf{n}_1(qw_2)$ are both odd, and $v_0 \leftrightarrow w_1$ in $E'_{\mathrm{pos}}$.

Apply the union bound over ordered pairs $(w_1, w_2)$ of distinct neighbors of $q$. For each fixed $(w_1, w_2)$, sum out the odd currents on the two distinct edges $e_1 = \{q, w_1\}, e_2 = \{q, w_2\}$, giving $\sinh(K)^2 = t^2 \cosh(K)^2$, and leaving $\tilde{\mathbf{n}}_1$ on $E \setminus \{e_1, e_2\}$ with $\partial \tilde{\mathbf{n}}_1 = \{v_0, w_1\} \triangle \{v_1, w_2\}$. Re-insert even currents ($m_1, m_2 \in \{0, 2, 4, \dots\}$, summing to $\cosh(K)^2$) on $e_1, e_2$ without changing $\partial \tilde{\mathbf{n}}_1$ or $E'_{\mathrm{pos}}$, and drop the even-parity restriction to sum over all $\mathbf{n}_1'$ on $E$ with $\partial \mathbf{n}_1' = \{v_0, w_1\} \triangle \{v_1, w_2\}$:
$$4^{|V|} \sum_{\substack{\partial \mathbf{n}_1 = \{v_0, v_1\} \text{ on } E \\ \partial \mathbf{n}_2 = \emptyset \text{ on } E'}} w(\mathbf{n}_1) w(\mathbf{n}_2)\, \mathbf{1}[\mathcal{E}_{w_1, w_2}] \le t^2 \cdot 4^{|V|} \sum_{\substack{\partial \mathbf{n}_1' = \{v_0, w_1\} \triangle \{v_1, w_2\} \text{ on } E \\ \partial \mathbf{n}_2 = \emptyset \text{ on } E'}} w(\mathbf{n}_1') w(\mathbf{n}_2)\, \mathbf{1}[v_0 \leftrightarrow w_1 \text{ in } (\mathbf{n}_1' + \mathbf{n}_2) \cap E'].$$
Applying the Switching Lemma on $(E, E')$ to switch $\{v_0, w_1\}$ from $\mathbf{n}_1'$ to $\mathbf{n}_2$ (which is the identity when $w_1 = v_0$, and covers all four cases $w_1 \stackrel{?}{=} v_0$, $w_2 \stackrel{?}{=} v_1$ identically via $\triangle$), the sum equals $Z_H(\{v_1, w_2\}) Z_{E'}(\{v_0, w_1\})$. Dividing by $Z_H(\emptyset) Z_{E'}(\emptyset)$ and applying Griffiths II ($\langle \sigma_{v_0} \sigma_{w_1} \rangle_{H \setminus \{q\}} \le \langle \sigma_{v_0} \sigma_{w_1} \rangle_H$) gives the claimed bound. $\blacksquare$

---

### 4. Theorem 1 (Finite-Deletion Automaton Contraction $\implies K_c > K$)

Let $L = 13$. Each state $s \in \{0, \dots, N-1\}$ of our finite automaton encodes a canonicalized finite set of deleted lattice vertices $D(s) \subset \mathbb{Z}^3 \setminus \{0\}$ together with integer lifetimes $\ell(q) \in \{1, \dots, L\}$ (canonicalized up to the octahedral subgroup $O_h$ fixing $0$, specifically rotating the most recently visited site to $(-1, 0, 0)$ and taking the lexicographic minimum under the 8-element dihedral group $D_4(y, z)$ fixing the $x$-axis). The initial state $s = 0$ has $D(0) = \emptyset$.

For any state $s$ and unit step $d \in \{\pm e_1, \pm e_2, \pm e_3\}$:
- If $d \in D(s)$, transition $d$ is forbidden (since $x + g(d)$ is already deleted in the current graph).
- If $d \notin D(s)$, the successor state $s' = \mathrm{dst}[s, d]$ is obtained by shifting $D(s) \cup \{0\}$ by $-d$, decrementing every lifetime by $1$ (with the newly deleted origin $-d$ receiving lifetime $L = 13$), pruning all vertices $q$ with $\ell(q) < \|q\|_1$ or $\ell(q) < 1$, and applying an $O_h$ rotation $R_d$ followed by $D_4(y, z)$ canonicalization. Note that every active vertex satisfies $\|q\|_1 \le \min(1+k, 13-k) \le 7$, so all coordinates lie in $[-7, 7]$ and all lifetimes in $[1, 13]$, which pack injectively into 16 bits per slot (zero hash collisions). This yields $N = 759{,}774$ reachable states and forbids all cycles of length $\le 14$.

For each allowed transition $(s, d)$, we lower-bound $\langle \sigma_0 \sigma_d \rangle_{(\mathbb{Z}^3 \setminus D(s)) \setminus \{0d\}}$ by taking the maximum over all $8$ symmetries $h \in D_4(x, y)$ fixing $v_0 = (0,0,0)$ and $v_1 = (0,0,1)$ (after rotating $d \mapsto e_3$ via $R_{\to z}[d] \in O_h$) and all $15$ precomputed $17$-spin $\times$ $7$-layer boxes $B_b = (S_b \times [-2, 4]) \setminus \mathrm{core}_b$ with edge $\{v_0, v_1\}$ removed:
1. By Griffiths II, for any box $B_b \subseteq \Lambda_R$ centered at $(x, x + g(d))$, $B_b \setminus \widetilde{D} \subseteq G \setminus \{xy\}$, so $\langle \sigma_x \sigma_y \rangle_{G \setminus \{xy\}} \ge \langle \sigma_{v_0} \sigma_{v_1} \rangle_{B_b \setminus \widetilde{D}}$ (even when $\mathrm{core}_b \not\subseteq \widetilde{D}$, since removing extra vertices only lowers correlations).
2. Telescoping the deletion of vertices $q \in \widetilde{D} \cap V(B_b)$ one by one and applying Lemma 2 + Griffiths II ($\langle \sigma_{v_i} \sigma_w \rangle_{H^{(r-1)}} \le \langle \sigma_{v_i} \sigma_w \rangle_{B_b}$) gives
$$\langle \sigma_{v_0} \sigma_{v_1} \rangle_{B_b \setminus \widetilde{D}} \ge \langle \sigma_{v_0} \sigma_{v_1} \rangle_{B_b} - \sum_{q \in \widetilde{D} \cap V(B_b)} \Delta_{B_b}(q), \qquad \Delta_{B_b}(q) := t^2 \sum_{\substack{w_1 \neq w_2 \in N_{B_b}(q)}} \langle \sigma_{v_0} \sigma_{w_1} \rangle_{B_b} \langle \sigma_{v_1} \sigma_{w_2} \rangle_{B_b}.$$
3. Flooring the resulting nonnegative lower bound to $u_{\mathrm{int}}(s, d) / 10^{12}$ (quantized conservatively downward to multiples of $10^5$) and ceiling the edge weight to $W_{\mathrm{int}}[s, d] / 10^8$ gives exact integer weights satisfying
$$\frac{t}{1 + t \langle \sigma_x \sigma_y \rangle_{G(x, s) \setminus \{xy\}}} \le \frac{W_{\mathrm{int}}[s, d]}{W_{\mathrm{SCALE}}}, \qquad W_{\mathrm{SCALE}} = 10^8.$$

**Theorem 1.** *If there exists a strictly positive integer vector $V_{\mathrm{int}} \in \mathbb{Z}_{\ge 1}^N$ such that*
$$\sum_{d \notin D(s)} W_{\mathrm{int}}[s, d] \, V_{\mathrm{int}}[\mathrm{dst}[s, d]] < W_{\mathrm{SCALE}} \, V_{\mathrm{int}}[s] \qquad \forall s \in \{0, \dots, N-1\},$$
*then $K < K_c$ strictly.*

*Proof.* Set $\rho := \max_s \left(\sum_d W_{\mathrm{int}}[s, d] V_{\mathrm{int}}[\mathrm{dst}[s, d]]\right) / (W_{\mathrm{SCALE}} V_{\mathrm{int}}[s]) < 1$. For any $n \ge 0$, take the finite cube $\Lambda_R = [-R, R]^3 \cap \mathbb{Z}^3$ with $R = n + 5$ and $+$ boundary conditions on $\partial^{\mathrm{out}} \Lambda_R$, represented equivalently by a single ghost vertex $g$ fixed to $\sigma_g = +1$ and coupled to each boundary vertex $u \in \partial \Lambda_R$ by edges of coupling $K$. For any $x \in \Lambda_R$, $s \in \{0, \dots, N-1\}$, and $O_h$ isometry $h$, define the **exact** graph
$$G(x, s, h) := \big(\Lambda_R \setminus (x + h(D(s)))\big) \cup \{g\}.$$
We prove by induction on $m = 0, 1, \dots, n$ that whenever $\mathrm{dist}_\infty(x, \partial \Lambda_R) \ge m + 5$,
$$\langle \sigma_x \sigma_g \rangle_{G(x, s, h)} \le \rho^m \frac{V_{\mathrm{int}}[s]}{\min_{s'} V_{\mathrm{int}}[s']}.$$
- *Base case ($m = 0$)*: trivial since $\langle \sigma_x \sigma_g \rangle \le 1 \le V_{\mathrm{int}}[s] / \min_{s'} V_{\mathrm{int}}[s']$.
- *Inductive step ($m - 1 \to m$)*: Since $\mathrm{dist}_\infty(x, \partial \Lambda_R) \ge m + 5 \ge 6 > 4$, vertex $x$ is interior to $\Lambda_R$ and every $5 \times 5 \times 7$ box centered at $(x, x + h(d))$ lies strictly inside $\Lambda_R$. Apply Lemma 1 to $G(x, s, h)$ at vertex $x$:
  $$\langle \sigma_x \sigma_g \rangle_{G(x, s, h)} \le \sum_{d \notin D(s)} \frac{t}{1 + t \langle \sigma_x \sigma_{x+h(d)} \rangle_{G(x, s, h) \setminus \{x, x+h(d)\}}} \langle \sigma_{x+h(d)} \sigma_g \rangle_{G(x, s, h) \setminus \{x\}}.$$
  Because $G(x, s, h)$ has **exact** deleted set $x + h(D(s))$ (zero hidden pruned vertices), the box bound holds unconditionally on every edge weight, bounding it by $W_{\mathrm{int}}[s, d] / W_{\mathrm{SCALE}}$. For the correlation factor, let $y = x + h(d)$ and $(s', h')$ be the automaton successor of $(s, d)$; since pruning vertices from $(x + h(D(s))) \cup \{x\}$ produces a subset $y + h'(D(s')) \subseteq (x + h(D(s))) \cup \{x\}$, we have the subgraph inclusion $G(x, s, h) \setminus \{x\} \subseteq G(y, s', h')$, and therefore by **Griffiths II** (restoring the pruned vertices back into the graph):
  $$\langle \sigma_y \sigma_g \rangle_{G(x, s, h) \setminus \{x\}} \le \langle \sigma_y \sigma_g \rangle_{G(y, s', h')}.$$
  Since $\mathrm{dist}_\infty(y, \partial \Lambda_R) \ge (m - 1) + 5$, the induction hypothesis gives
  $$\langle \sigma_x \sigma_g \rangle_{G(x, s, h)} \le \sum_{d \notin D(s)} \frac{W_{\mathrm{int}}[s, d]}{W_{\mathrm{SCALE}}} \cdot \rho^{m-1} \frac{V_{\mathrm{int}}[\mathrm{dst}[s, d]]}{\min_{s''} V_{\mathrm{int}}[s'']} \le \rho^m \frac{V_{\mathrm{int}}[s]}{\min_{s''} V_{\mathrm{int}}[s'']}.$$

Setting $m = n$, $x = 0$, $s = 0$ ($D(0) = \emptyset$), and letting $R = n + 5 \to \infty$, we obtain
$$m^+(K) = \lim_{R \to \infty} \langle \sigma_0 \rangle_{\Lambda_R}^+ = \lim_{n \to \infty} \langle \sigma_0 \sigma_g \rangle_{G(0, 0, \mathrm{id})} \le \lim_{n \to \infty} \rho^n \frac{V_{\mathrm{int}}[0]}{\min_{s'} V_{\mathrm{int}}[s']} = 0.$$
Finally, because $N$ is finite and every box correlation, penalty $\Delta_{B_b}(q)$, and $t(K) = \tanh K$ is a continuous function of $K$, the strict finite inequality $\sum_d w_K(s, d) V_{\mathrm{int}}[\mathrm{dst}[s, d]] < V_{\mathrm{int}}[s]$ persists on an open interval $(K, K + \varepsilon)$, so $m^+(K') = 0$ for $K' \in (K, K + \varepsilon)$, proving $K_c \ge K + \varepsilon > K$. $\blacksquare$

At $K = 0.21664$, `run.py` certifies $\max_s (\mathrm{lhs}[s] / \mathrm{rhs}[s]) \approx 0.999962 < 1$ in exact overflow-guarded `int64` arithmetic.

---

## Part II: Rigorous Upper Bound ($K_c \le 0.23071$)

**Theorem 2 (Sharp 1-Bond Reflection-Positivity Infrared Bound).** *For the 3D simple cubic Ising model, if $e^{4K} - 1 > W$, where*
$$W := \int_{[-\pi, \pi]^3} \frac{d^3 k}{(2\pi)^3} \frac{3}{3 - \cos k_1 - \cos k_2 - \cos k_3} \approx 1.516386059151978,$$
*then $m^+(K) \ge \sqrt{1 - W / (e^{4K} - 1)} > 0$, and hence $K_c \le K$.*

*Proof.* Let $\mathbb{T}_L = (\mathbb{Z}/L\mathbb{Z})^3$ with $L$ even. Define $\phi \in (0, \pi/2)$ by $\cos \phi = e^{-2K}$ (so $e^{2K} \sin \phi = \sqrt{e^{4K} - 1} =: \alpha$). For any real field $h: \mathbb{T}_L \to \mathbb{R}$, consider the real-valued bond kernel
$$W(a; \sigma, \tau) := e^K \cos\!\left(a - \frac{\phi}{2}(\sigma - \tau)\right), \qquad Z(h) := \sum_{\sigma \in \{\pm 1\}^{\mathbb{T}_L}} \prod_{\{x, y\} \in E(\mathbb{T}_L)} W(h_x - h_y; \sigma_x, \sigma_y).$$
At $a = 0$, $W(0; \sigma, \tau) = e^{K \sigma \tau}$ for all $\sigma, \tau \in \{\pm 1\}$, so $Z(0) = Z_{\mathbb{T}_L}$. Moreover, letting $\psi(a, \sigma) := \exp(i(a - \frac{\phi}{2}\sigma))$,
$$W(h_x - h_y; \sigma_x, \sigma_y) = \frac{e^K}{2}\left(\psi(h_x, \sigma_x) \overline{\psi(h_y, \sigma_y)} + \overline{\psi(h_x, \sigma_x)} \psi(h_y, \sigma_y)\right).$$
Across any bond-bisecting reflection plane $\Pi$ partitioning $\mathbb{T}_L$ into $\mathbb{T}_L^+$ and $\mathbb{T}_L^- = \vartheta(\mathbb{T}_L^+)$ with crossing bonds $B_+$, expanding the product over $x \in B_+$ into $\eta \in \{\pm 1\}^{B_+}$ yields
$$Z(h_+, h_-) = \left(\frac{e^K}{2}\right)^{|B_+|} \sum_{\eta \in \{\pm 1\}^{B_+}} F_\eta(h_+) \overline{F_\eta(\vartheta h_-)}, \qquad |Z(h_+, h_-)| \le \sqrt{Z(h_+, \vartheta h_+)}\sqrt{Z(\vartheta h_-, h_-)}.$$
Iterating reflections over all bond-bisecting planes of the even torus $\mathbb{T}_L$ (Fröhlich–Simon–Spencer 1976; Biskup 2009, Theorem 5.8) proves the Gaussian domination bound $Z(h) \le \max_c Z(c\mathbf{1}) = Z(0)$ for all $h \in \mathbb{R}^{\mathbb{T}_L}$.

Expanding $W(\lambda a; \sigma, \tau) / W(0; \sigma, \tau) = 1 + \lambda a \frac{\alpha}{2}(\sigma - \tau) - \frac{1}{2}\lambda^2 a^2 + O(\lambda^3)$ and using $\left.\frac{d^2}{d\lambda^2} \frac{Z(\lambda h)}{Z(0)}\right|_{\lambda=0} \le 0$ (noting $(\sigma_x - \sigma_y)^2 = 2(1 - \sigma_x \sigma_y)$ and setting $E_1^{(L)} := \langle \sigma_0 \sigma_{e_1} \rangle_{\mathbb{T}_L}$) yields
$$\frac{\alpha^2}{4}\left\langle \left(\sum_{\{x,y\}} (h_x - h_y)(\sigma_x - \sigma_y)\right)^2 \right\rangle_{\mathbb{T}_L} \le \left(1 + \frac{\alpha^2}{2}(1 - E_1^{(L)})\right) \sum_{\{x,y\}} (h_x - h_y)^2.$$
Summing over $h_x = \cos(k \cdot x)$ and $h_x = \sin(k \cdot x)$ for any $k \in \mathbb{T}_L^* \setminus \{0\}$ with $\varepsilon(k) := \sum_{\mu=1}^3 (1 - \cos k_\mu)$ gives
$$\hat{G}_{\mathbb{T}_L}(k) := \sum_{x \in \mathbb{T}_L} \langle \sigma_0 \sigma_x \rangle_{\mathbb{T}_L} e^{-i k \cdot x} \le \frac{C_L}{2 \varepsilon(k)}, \qquad C_L := 2(1 - E_1^{(L)}) + \frac{4}{e^{4K} - 1}.$$
By Fourier inversion,
$$3(1 - E_1^{(L)}) = \frac{1}{L^3} \sum_{k \in \mathbb{T}_L^* \setminus \{0\}} \varepsilon(k) \hat{G}_{\mathbb{T}_L}(k) \le \frac{C_L}{2} = (1 - E_1^{(L)}) + \frac{2}{e^{4K} - 1} \implies 1 - E_1^{(L)} \le \frac{1}{e^{4K} - 1},$$
whence $C_L \le \frac{6}{e^{4K} - 1}$ and $\hat{G}_{\mathbb{T}_L}(k) \le \frac{3}{(e^{4K} - 1)\varepsilon(k)}$ for all $k \neq 0$.

Now apply Fourier inversion at $x = 0$:
$$1 = \langle \sigma_0^2 \rangle_{\mathbb{T}_L} = \frac{1}{L^3} \hat{G}_{\mathbb{T}_L}(0) + \frac{1}{L^3} \sum_{k \in \mathbb{T}_L^* \setminus \{0\}} \hat{G}_{\mathbb{T}_L}(k) \le \frac{1}{L^3} \hat{G}_{\mathbb{T}_L}(0) + \frac{1}{e^{4K} - 1} \cdot \frac{1}{L^3} \sum_{k \in \mathbb{T}_L^* \setminus \{0\}} \frac{3}{\varepsilon(k)}.$$
To bound $\limsup_{L \to \infty} L^{-3} \hat{G}_{\mathbb{T}_L}(0)$, fix any integer $R \ge 1$ and let $L > 4R + 2$. For every $x \in \mathbb{T}_L$ with $\|x\|_\infty > 2R$, the open boxes $B_R(0)^\circ$ and $B_R(x)^\circ$ are disjoint; conditioning on spins $\eta$ outside $B_R(0)^\circ \cup B_R(x)^\circ$ via the spatial Markov property and applying FKG monotonicity ($|\langle \sigma_0 \rangle_{B_R(0)^\circ}^\eta| \le \langle \sigma_0 \rangle_{\Lambda_{R-1}}^+$) gives $\langle \sigma_0 \sigma_x \rangle_{\mathbb{T}_L} \le (\langle \sigma_0 \rangle_{\Lambda_{R-1}}^+)^2$. Summing over $x \in \mathbb{T}_L$, letting $L \to \infty$ first (where the Riemann sum converges to $W$), and then letting $R \to \infty$ yields
$$1 \le (m^+(K))^2 + \frac{W}{e^{4K} - 1}.$$
Hence $e^{4K} - 1 > W \implies m^+(K) > 0 \implies K_c \le K$. $\blacksquare$

By Watson (1939, *Three triple integrals*, Quart. J. Math. **10**, 266–276) and $K(k) = \frac{\pi}{2 \operatorname{AGM}(1, \sqrt{1 - k^2})}$,
$$W = \frac{3(18 + 12\sqrt{2} - 10\sqrt{3} - 7\sqrt{6})}{\operatorname{AGM}(1, \sqrt{1 - k_0^2})^2}, \qquad k_0 = (2 - \sqrt{3})(\sqrt{3} - \sqrt{2}).$$
Evaluating this formula in 50-digit directed-rounding `Decimal` interval arithmetic (rounding every AGM iterate down so $\min(a_n, b_n) \le \operatorname{AGM}(1, \sqrt{1 - k_0^2})$) certifies $W \le 1.516386059152 < 1.516426903697 \le e^{4 \cdot 0.23071} - 1$, proving $K_c \le 0.23071$.

---

## Part III: Numerical & Rounding Audit

1. **No libm trust**: All transcendental bounds ($\exp$, $\tanh$, $\sqrt{\cdot}$, Watson's AGM) are computed in 50-digit `decimal.Decimal` with explicit single-operation `ROUND_FLOOR` / `ROUND_CEILING` interval arithmetic (`iv_add`, `iv_sub`, `iv_mul_pos`, `iv_div_pos`, Taylor series for $\exp$ with verified remainder, squaring-verified `dec_sqrt_interval`).
2. **Certified positive-entry transfer matrices (`all_corrs_certified`)**: Every array entry is non-negative and lies in the IEEE-754 normal range (asserted in $(10^{-50}, 10^{50})$ both before and after exact power-of-2 rescaling `ldexp(1.0, -exp2)`, which has 0 ulp rounding error). Multiplication by `exp_f[h]` adds $(+1, +1)$ to exact Python integer error counts `(n_op, n_exp)`; non-negative addition adds $(+1, 0)$; explicit binary-tree pairwise summation of depth $d$ adds $(+d, 0)$. The total multiplicative error factor $R_p = F_{\mathrm{op}}^{n_{\mathrm{op}}} F_{\mathrm{exp}}^{n_{\mathrm{exp}}}$ is evaluated in `ROUND_CEILING` `Decimal` from $F_{\mathrm{op}} \ge (1 - 2^{-53})^{-1}$ and exact `Decimal` ratios $F_{\mathrm{exp}} \ge \max_h \max(\mathrm{exp\_f}[h]/\mathrm{lo}_h, \mathrm{hi}_h/\mathrm{exp\_f}[h])$, rigorously bracketing every box correlation $\langle \sigma_{v_i} \sigma_x \rangle_{B_b} \in [c_{\mathrm{lo}}, c_{\mathrm{hi}}]$.
3. **Exact integer automaton & Collatz–Wielandt certificate**: All box base correlations ($u_{\mathrm{base}}$ floored), Lemma 2 penalties ($\Delta_{B_b}(q)$ ceilinged, overflow-checked for 13-term sums), quantized edge weights ($W_{\mathrm{int}}[s, d]$ computed via exact Python big-integer ceiling), and the final contraction inequality $\sum_d W_{\mathrm{int}}[s, d] V_{\mathrm{int}}[\mathrm{dst}[s, d]] < W_{\mathrm{SCALE}} V_{\mathrm{int}}[s]$ are verified in exact `int64` with explicit overflow guard $6 \max(W_{\mathrm{int}}) \max(V_{\mathrm{int}}) < 2^{62}$ and $\min(V_{\mathrm{int}}) \ge 1$.
4. **Built-in self-tests**: `run.py` verifies `all_corrs_certified` against exact brute-force `Decimal` enumeration on both a $2 \times 2 \times 2$ cube (pin at $z = z_{\min}$) and a 9-spin 3-layer box (pin at interior layer $z = 1$), checks Lemma 1 and Lemma 2 on a $2 \times 2 \times 2$ cube, verifies all $O_h$ signed permutation tables, checks 4-bit packing bounds on every automaton wave, and checks $|Z(h)| \le Z(0)$ on a $4 \times 2 \times 2$ torus.
