# Certified Bounds for the 3D Simple Cubic Lattice SAW Connective Constant ($\mu_3$)

## Certified Result

$$\mu_3 \;\in\; \left[\,\frac{4{,}635{,}707}{1{,}000{,}000},\;\frac{4{,}738{,}631}{1{,}000{,}000}\,\right] \;=\; [4.635707,\; 4.738631]$$

- **Interval width:** $w = 0.102924$.
- **Comparison against published literature baseline** (`[4.57214, 4.7387]`, width $0.16656$): strictly improves **both** endpoints ($+0.063567$ on the lower bound, $-0.000069$ on the upper bound; **$1.618\times$ narrower**).
- **Zero-float-trust certification:** NumPy `float64` is used solely as an untrusted oracle to propose approximate rational Schur row vectors $h_0 = H / Q_H$ and positive Collatz–Wielandt eigenvectors $v_{\mathrm{UB}}, v_q$. Every single mathematical inequality in the proof is verified in **exact integer arithmetic** (arbitrary-precision Python `int` and overflow-guarded 2-limb `int64` NumPy) with explicit runtime assertions.

---

## Mathematical Proof Overview

Let $c_n$ be the number of $n$-step self-avoiding walks (SAWs) on $\mathbb{Z}^3$ starting at the origin $0 \in \mathbb{Z}^3$, and let $\mu_3 = \lim_{n \to \infty} c_n^{1/n}$ be the connective constant.

### 1. Exact $O_h$-Canonical Pönitz–Tittmann Automaton ($\mathcal{A}$, $L = 14$)

Fix memory parameter $L = 14$. Along any $n$-step SAW $\eta = (\eta_0, \dots, \eta_n)$ with $\eta_0 = 0$, define at step $j \in \{0, \dots, n\}$ the set of remembered relative past vertices
$$V_j(\eta) \;=\; \bigl\{\, (v_a, a) : 1 \le a \le \min(j, L-1),\; v_a = \eta_{j-a} - \eta_j,\; a + \|v_a\|_1 \le L \,\bigr\}.$$

**Theorem 1 (Exact Closure & Contiguous-Prefix Invariant).**
1. *Exact closure:* If a past vertex $\eta_{j-a}$ fails $a + \|\eta_{j-a} - \eta_j\|_1 \le L$ at step $j$, then by the triangle inequality $\|\eta_{j-a} - \eta_{j+1}\|_1 \ge \|\eta_{j-a} - \eta_j\|_1 - 1$, so $(a+1) + \|\eta_{j-a} - \eta_{j+1}\|_1 \ge a + \|\eta_{j-a} - \eta_j\|_1 > L$ at every future step. Hence $V_{j+1}(\eta)$ is deterministically computed from $V_j(\eta)$ and the next step $d_{j+1} = \eta_{j+1} - \eta_j$.
2. *Contiguous prefix:* Define $f(a) = (L - a) - \|\eta_{j-a} - \eta_j\|_1$. Because $\eta_{j-a-1} - \eta_{j-a}$ is a unit lattice step, $f(a+1) - f(a) \in \{-2, 0\}$. Thus $f(a)$ is monotonically non-increasing in $a$, so the surviving vertices in $V_j(\eta)$ always form a contiguous prefix of ages $a = 1, 2, \dots, m$ ($m \le L - 1 = 13$).
3. *Unique $O(m)$ $O_h$-canonicalization:* For every $j \ge 1$, the age-$1$ vertex is $v_1 = -e_{d_j}$. Mapping $v_1 \mapsto (-1, 0, 0)$ fixes axis $0$ and its sign. Because surviving vertices form a contiguous walk prefix, at the first age $a \ge 2$ where either perpendicular coordinate is nonzero, **exactly one** of the two perpendicular coordinates is nonzero (asserted across every transition at runtime); mapping that nonzero coordinate to axis $1$ with positive sign and the first nonzero third-axis coordinate to positive sign yields a unique $O_h$-canonical representative $\phi(V_j(\eta))$ in $O(m)$ time.
4. *Injective embedding:* Every $n$-step SAW $\eta$ maps injectively to a valid length-$n$ directed walk $s_0 \xrightarrow{d_1} s_1 \xrightarrow{d_2} \cdots \xrightarrow{d_n} s_n$ in the canonicalized automaton $\mathcal{A}$ starting at the empty state $s_0 = 0$ ($N = 759{,}774$ states). In particular, if $M_0$ is the $N \times N$ unweighted adjacency matrix of $\mathcal{A}$, then
$$c_n \;\le\; (M_0^n \mathbf{1})_0 \qquad \forall\, n \ge 0,$$
with equality for all $n \le 14$ (verified internally against all 15 exact 3D SAW counts $c_0, \dots, c_{14}$ up to $c_{14} = 4{,}468{,}911{,}678$, OEIS A001412).

---

### 2. Certified Upper Bound ($\mu_3 \le 4.738631$)

Let $v_{\mathrm{UB}} \in \mathbb{Z}_{>0}^N$ be a strictly positive integer vector (proposed by float64 power iteration on $M_0$ and quantized with $\min_u v_{\mathrm{UB}}[u] \ge 1$). Exact overflow-guarded `int64` arithmetic verifies:
$$\mathrm{HI\_DEN} \cdot \sum_{d \text{ valid at } u} v_{\mathrm{UB}}[\mathrm{adj}(u, d)] \;\le\; \mathrm{HI\_NUM} \cdot v_{\mathrm{UB}}[u] \qquad \forall\, u \in \{0, \dots, N-1\},$$
where $\mathrm{HI\_NUM} = 4{,}738{,}631$ and $\mathrm{HI\_DEN} = 1{,}000{,}000$. By induction on $n \ge 0$, $(M_0^n v_{\mathrm{UB}})_0 \le (\mathrm{HI\_NUM}/\mathrm{HI\_DEN})^n v_{\mathrm{UB}}[0]$, and hence
$$c_n \;\le\; (M_0^n \mathbf{1})_0 \;\le\; \frac{v_{\mathrm{UB}}[0]}{\min_w v_{\mathrm{UB}}[w]} \left(\frac{\mathrm{HI\_NUM}}{\mathrm{HI\_DEN}}\right)^n \quad\Longrightarrow\quad \mu_3 \;\le\; \frac{4{,}738{,}631}{1{,}000{,}000} = 4.738631.$$
No irreducibility or Perron–Frobenius assumption is needed (dead-end states satisfy $0 \le \mathrm{HI\_NUM} \cdot v_{\mathrm{UB}}[u]$ trivially).

---

### 3. Certified 3D SRW & NBW Green's Functions ($G(y)$ and $F(x; 1/5)$)

Let $f_n(u) = e^{-u} I_n(u) = \frac{1}{\pi}\int_0^\pi e^{-u(1-\cos\theta)}\cos(n\theta)\,d\theta \ge 0$. The 3D simple random walk Green's function is
$$G(y_1, y_2, y_3) \;=\; 3 \int_0^\infty f_{y_1}(u)\, f_{y_2}(u)\, f_{y_3}(u)\,du.$$
All distinct sorted triples $(y_1 \ge y_2 \ge y_3 \ge 0)$ with $y_1 + y_2 + y_3 \le 16$ are certified in pure-integer fixed-point interval arithmetic at scale $S_G = 10^{20}$:
1. **Pointwise evaluations $f_n(u)$:** Positive-term Taylor series for $e^u$ and $I_n(u)$ at rational nodes $u = p/q$ with exact geometric tail bounds once the term ratio drops below $1/2$.
2. **Two-segment composite Boole's rule on $[0, 12]$ and $[12, 80]$:**
   Differentiating the integral representation gives $|f_n^{(k)}(u)| \le \frac{1}{\pi}\int_0^\pi (1-\cos\theta)^k e^{-u(1-\cos\theta)}\,d\theta$.
   - Globally ($u \ge 0$): $|f_n^{(k)}(u)| \le \binom{2k}{k} / 2^k$.
   - For $u \ge u_{\min} > 0$ and $k \ge 1$: since $e^{y-1} \ge y$ for all $y \ge 0$ and $e > 2$, $t^k e^{-ut} \le (k/(eu))^k \le (k/(2u_{\min}))^k$.
   Applying the multinomial Leibniz rule gives exact rational bounds $C_6(0) = 53{,}439/16$ on $[0, 12]$ ($M_1 = 300$ panels, $h_1 = 0.01$) and $C_6(12)$ on $[12, 80]$ ($M_2 = 340$ panels, $h_2 = 0.05$), bounding the Boole quadrature error on each segment by $\frac{8M}{315} h^7 C_6(u_{\min})$.
3. **Analytic tail on $[80, \infty)$:** Using $f_n(u) = \frac{2}{\pi}\int_0^1 e^{-2us^2} T_n(1-2s^2)(1-s^2)^{-1/2}\,ds$, expanding $(1-s^2)^{-1/2}$ to order $R = 10$ via the exact binomial series on $[0, 1/2]$ with explicit exponential remainder bounds on $[1/2, 1]$ and $[1/2, \infty)$, and Machin's identity for $\pi$.
4. **NBW Green's function $F_{a,b}(x; 1/5)$:** By Sherman–Morrison on the $6 \times 6$ Fourier NBW operator at $w = 1/5$,
$$F_{a,b}(x; 1/5) = \frac{25}{24}\delta_{x,0}\delta_{a,b} - \frac{5}{24}\delta_{x,e_b}\delta_{a,\bar{b}} + \frac{1}{144}\Big(25 G(x - e_b) - 5 G(x) - 5 G(x - e_b + e_a) + G(x + e_a)\Big).$$
All intervals are cross-checked internally against the discrete Laplacian ($G(0) - G(e_1) = 1$ and $\Delta G(e_1) = 0$) and the 1-step NBW recurrence ($5 F_{a,b}(0) - \sum_{c \neq \bar{a}} F_{c,b}(-e_c) = 5\delta_{a,b}$ for all $a,b \in \{0,\dots,5\}$), then reduced outward-conservatively to exact midpoint/radius `int64` tables at scale $S_F = 10^{12}$ split into 2-limb base $B = 2^{20}$ representations.

---

### 4. Certified Taboo Schur Complements via the Uniform Inverse-Norm Theorem

For any finite taboo vertex set $A \subset \mathbb{Z}^3 \setminus \{0\}$ of size $k = |A|$, let $\tilde{A} = A \times \{0,\dots,5\}$ and let $M_{AA} \in \mathbb{R}^{6k \times 6k}$ be the principal submatrix of the unrestricted NBW Green's operator $\mathcal{F} = (I - P_{\mathrm{NBW}})^{-1}$ at $w = 1/5$ indexed by $\tilde{A}$. The taboo NBW loop sum at the origin with incoming step $e_0 = (+1, 0, 0)$ (index $0$) and outgoing step $e_{d_{\mathrm{out}}}$ is given by the exact block Schur complement
$$L(A, d_{\mathrm{out}}) \;=\; (M_{00})_{0,:} u_{d_{\mathrm{out}}} \;-\; r^T M_{AA}^{-1} v_{d_{\mathrm{out}}},$$
where $r^T = (M_{0A})_{0,:}$, $v_{d_{\mathrm{out}}} = M_{A0} u_{d_{\mathrm{out}}}$, and $(u_{d_{\mathrm{out}}})_b = \mathbf{1}_{\{b \neq \bar{d}_{\mathrm{out}}\}}$.

**Theorem 2 (Uniform Inverse-Norm Bound $\|(M_{AA})^{-1}\|_\infty < 2$).**
Let $P_{\mathrm{NBW}}$ be the stochastic transition operator of the 3D non-backtracking random walk at $w = 1/5$ on $\Omega = \mathbb{Z}^3 \times \{0,\dots,5\}$. Because $P_{\mathrm{NBW}}$ is irreducible and transient, the first-return substochastic matrix $\tilde{P}_{\tilde{A}}$ on the finite set $\tilde{A}$ (with $(\tilde{P}_{\tilde{A}})_{u,w} = \mathbb{P}_u(\tau^+_{\tilde{A}} < \infty,\, X_{\tau^+_{\tilde{A}}} = w) \ge 0$) satisfies $\sum_{w \in \tilde{A}} (\tilde{P}_{\tilde{A}})_{u,w} = \mathbb{P}_u(\tau^+_{\tilde{A}} < \infty) < 1$ for every $u \in \tilde{A}$. Decomposing visits to $\tilde{A}$ by successive returns gives
$$M_{AA} \;=\; \sum_{m=0}^\infty (\tilde{P}_{\tilde{A}})^m \;=\; (I - \tilde{P}_{\tilde{A}})^{-1} \quad\Longrightarrow\quad M_{AA}^{-1} \;=\; I - \tilde{P}_{\tilde{A}}.$$
Hence $M_{AA}$ is invertible for every finite set $A \subset \mathbb{Z}^3$, and
$$\|M_{AA}^{-1}\|_\infty \;=\; \max_{u \in \tilde{A}} \left(1 - (\tilde{P}_{\tilde{A}})_{u,u} + \sum_{w \neq u} (\tilde{P}_{\tilde{A}})_{u,w}\right) \;\le\; 1 + \|\tilde{P}_{\tilde{A}}\|_\infty \;<\; 2.$$

Consequently, for **any** approximate rational row vector $h_0 = H / Q_H \in \mathbb{Q}^{6k}$ with row residual $\delta^T = r^T - h_0^T M_{AA}$, the identity $r^T M_{AA}^{-1} v = h_0^T v + \delta^T M_{AA}^{-1} v$ yields
$$|\delta^T M_{AA}^{-1} v| \;\le\; \|\delta\|_1 \|M_{AA}^{-1}\|_\infty \|v\|_\infty \;\le\; 2 \|\delta\|_1 \|v\|_\infty,$$
and therefore the rigorous upper bound
$$L(A, d_{\mathrm{out}}) \;\le\; (M_{00})_{0,:} u_{d_{\mathrm{out}}} - h_0^T v_{d_{\mathrm{out}}} + 2 \|\delta\|_1 \|v_{d_{\mathrm{out}}}\|_\infty.$$
For every unique canonical age-$\le 11$ taboo prefix $A(s)$ occurring in $\mathcal{A}$ ($250{,}551$ unique sets), `run.py` proposes $H$ in `float64` and certifies $L_{\mathrm{hi}}(A, d_{\mathrm{out}})$ in exact overflow-guarded 2-limb `int64` interval arithmetic (cross-checked bit-for-bit against independent arbitrary-precision Python `int` arithmetic on every size class $k = 1, \dots, 11$).

---

### 5. Certified Lower Bound via the Hölder Loop-Erasure Theorem ($\mu_3 \ge 4.635707$)

**Theorem 3 (Hölder Loop-Erasure Lower Bound).**
For any $z \in (0, 1/5)$, chronological last-exit loop erasure bijectively decomposes every finite NBW starting at $0$ into a SAW $\eta = (\eta_0, \dots, \eta_n)$ and a tuple of non-backtracking loops $(\gamma_0, \dots, \gamma_n)$, where for each $1 \le j \le n-1$, $\gamma_j$ starts and ends at $\eta_j$ with incoming step $e_j = \eta_j - \eta_{j-1}$, last step $\neq -e_{j+1}$, and avoids $\{\eta_0, \dots, \eta_{j-1}\}$. Hence
$$1 + \frac{6z}{1 - 5z} \;=\; \sum_{n=0}^\infty z^n \sum_{|\eta|=n} \prod_{j=0}^n W_j(\eta; z).$$
Let $C_0 = \sup_{\eta} W_0(\eta; 1/5) < \infty$ and $C_{\mathrm{end}} = \sum_{b=0}^5 F_{0,b}(0; 1/5) < \infty$. For every $1 \le j \le n-1$, monotonicity in $z \le 1/5$ and in shrinking the taboo set $\{\eta_0 - \eta_j, \dots, \eta_{j-1} - \eta_j\}$ to the canonical age-$\le 11$ prefix $A(s_j)$ (with $O_h$-invariance mapping $e_j \mapsto +x$) gives $W_j(\eta; z) \le L_{\mathrm{hi}}(s_j, d_{j+1})$.

Fix integer $q = 12$ and let $M_q$ be the weighted transition matrix of $\mathcal{A}$ whose edge $s_0 \to s_1$ has weight $1$ and whose edges $s_j \xrightarrow{d_{j+1}} s_{j+1}$ ($j \ge 1$) have exact integer-certified upper weights $W_{\mathrm{hi}}(s_j, d_{j+1}) \ge L_{\mathrm{hi}}(s_j, d_{j+1})^q$. Applying Hölder's inequality with exponents $p = \frac{q}{q-1}$ and $q$ to the inner sum over all $c_n$ SAWs of length $n \ge 1$:
$$\sum_{|\eta|=n} \prod_{j=0}^n W_j(\eta; z) \;\le\; C_0 C_{\mathrm{end}} \, c_n^{1 - 1/q} \left(\sum_{|\eta|=n} \prod_{j=1}^{n-1} L_{\mathrm{hi}}(s_j, d_{j+1})^q\right)^{1/q} \;\le\; C_0 C_{\mathrm{end}} \, c_n^{1 - 1/q} \big((M_q^n \mathbf{1})_0\big)^{1/q}.$$
If $v_q \in \mathbb{Z}_{>0}^N$ satisfies exact Collatz–Wielandt $(M_q v_q)_u \le \Lambda_q v_q[u]$ for all $u$, then $(M_q^n \mathbf{1})_0 \le \frac{v_q[0]}{\min_w v_q[w]} \Lambda_q^n$, so
$$1 + \frac{6z}{1 - 5z} \;\le\; C_0 + C' \sum_{n=1}^\infty z^n \, c_n^{1 - 1/q} \, \Lambda_q^{n/q}.$$
Since the LHS diverges as $z \uparrow 1/5^-$, Cauchy–Hadamard forces the RHS radius of convergence to be $\le 1/5$, i.e.,
$$\mu_3^{1 - 1/q} \, \Lambda_q^{1/q} \;\ge\; 5 \quad\Longleftrightarrow\quad \mu_3^{q-1} \cdot \Lambda_q \;\ge\; 5^q.$$

In `run.py`, exact overflow-guarded `int64` binary exponentiation certifies $W_{\mathrm{hi}}(A, d) \ge \lceil S_W L_{\mathrm{hi}}(A, d)^{12} \rceil$ at scale $S_W = 10^8$, exact `int64` Collatz–Wielandt certifies $(M_{12} v_q)_u \le (\mathrm{lam\_int}/S_W) v_q[u]$ across all $759{,}774$ states, and exact Python arbitrary-precision integer arithmetic verifies
$$\mathrm{LO\_NUM}^{11} \cdot \mathrm{lam\_int} \;\le\; 5^{12} \cdot \mathrm{LO\_DEN}^{11} \cdot S_W,$$
proving $\mu_3 \ge \mathrm{LO\_NUM}/\mathrm{LO\_DEN} = 4{,}635{,}707 / 1{,}000{,}000 = 4.635707$.

---

## Reproducibility & Resource Profile

- **Command:** `python3 -IB run.py` (Python 3.12, standard library + `numpy`, single-thread BLAS env vars set before `import numpy`).
- **Output (last stdout line):** `{"interval": ["4.635707", "4.738631"]}`
- **Determinism:** 100% deterministic; repeated runs produce byte-identical stdout.
- **Native performance (Apple Silicon, 1 thread):** ~30–35 s user CPU (~40 s wall), ~650 MiB peak RSS.
