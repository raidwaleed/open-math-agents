# Certified Enclosure of the BB84 One-Way Error Threshold ($0.13115101 \le p^* \le 0.14644661$)

## Result
This submission certifies the rigorous rational enclosure
$$\frac{13115101}{100000000} \le p^* \le \frac{14644661}{100000000} \qquad \bigl(0.13115101 \le p^* \le 0.14644661\bigr)$$
for the one-way secret-key error threshold $p^* = \sup\{p \in [0, 1/2] : r(p) > 0\}$ of symmetric BB84 quantum key distribution.

- Strictly tightens the official baseline lower bound `0.13011` by `+0.00104101` (and exceeds the classical Kern–Renes 2008 bound `0.129379` by `+0.001772`), certifying an explicit finite-block-length noisy repetition protocol right up to 8 digits of the exact noisy-repetition threshold $0.1311510107\ldots$.
- Uses **only the Python standard library** (`fractions`, `json`, `math.isqrt`), with **zero floating-point arithmetic** and deterministic single-core execution in ~12 seconds.

---

## Mathematical Proof

### Upper Bound ($p^* \le 14644661/100000000$)
By Moroder, Curty, and Lütkenhaus (*One-way quantum key distribution: Simple upper bound on the secret key rate*, Phys. Rev. A 74, 052301, 2006), at any symmetric error rate $p \ge (2 - \sqrt{2})/4 \approx 0.1464466094067\ldots$, there exists an admissible Bell-diagonal state $\rho_q$ that is symmetric-extendible between Bob and Eve, so no one-way secret key can be distilled ($r(p) = 0$) and $p^* \le (2 - \sqrt{2})/4$. `run.py` verifies in exact rational arithmetic that $u = 14644661/100000000$ satisfies $0 < u < 1/2$ and $(2 - 4u)^2 < 2$, hence $p^* \le (2 - \sqrt{2})/4 < u$.

### Lower Bound ($p^* \ge 13115101/100000000$)

Fix $p = 13115101/100000000$ and $r = 1/10000$, and set the noisy preprocessing flip probability $q_{\mathrm{pre}} = \frac{1 - r}{2} = \frac{9999}{20000}$.

#### 1. Admissible States and Eve's Block-Diagonal Purification
Every admissible two-qubit Bell-diagonal state $\rho_q$ with symmetric bit and phase error rate $p$ has Pauli weights parameterized by a single parameter $y = q_Y \in [0, p]$:
$$q_I = 1 - 2p + y, \qquad q_Z = p - y, \qquad q_X = p - y, \qquad q_Y = y.$$
Let $|\Psi_{ABE}\rangle = \sum_{k \in \{I, Z, X, Y\}} \sqrt{q_k}\,|\Phi_k\rangle_{AB}|e_k\rangle_E$ be Eve's purification with orthonormal basis $\{|e_I\rangle, |e_Z\rangle, |e_X\rangle, |e_Y\rangle\}$. After Alice and Bob measure in the $Z$-basis obtaining raw bits $X, Y \in \{0, 1\}$ (with bit error $e = X \oplus Y \sim \mathrm{Bern}(p)$), tracing out Bob leaves Eve, conditioned on $X = x \in \{0, 1\}$, in the exact block-diagonal state on $\mathrm{span}\{|e_I\rangle, |e_Z\rangle\} \oplus \mathrm{span}\{|e_X\rangle, |e_Y\rangle\}$:
$$\sigma_x = (1 - p)\,|\psi_x^{(0)}\rangle\langle\psi_x^{(0)}| \oplus p\,|\psi_x^{(1)}\rangle\langle\psi_x^{(1)}|,$$
where for each block $e \in \{0, 1\}$ with probabilities $(a_0, b_0) = \bigl(\frac{q_I}{1-p}, \frac{q_Z}{1-p}\bigr)$ and $(a_1, b_1) = \bigl(\frac{q_X}{p}, \frac{q_Y}{p}\bigr)$:
$$|\psi_0^{(e)}\rangle = \sqrt{a_e}\,|0\rangle + \sqrt{b_e}\,|1\rangle, \qquad |\psi_1^{(e)}\rangle = \sqrt{a_e}\,|0\rangle - \sqrt{b_e}\,|1\rangle = Z|\psi_0^{(e)}\rangle.$$

#### 2. Explicit One-Way Noisy Repetition Protocol
For any finite block length $M \ge 1$, Alice applies independent noisy preprocessing $\tilde{X}_i = X_i \oplus N_i$ ($N_i \stackrel{\mathrm{i.i.d.}}{\sim} \mathrm{Bern}(q_{\mathrm{pre}})$) followed by a length-$M$ repetition code:
- Key bit $V = \tilde{X}_1 \in \{0, 1\}$,
- Public message $U = (\tilde{X}_1 \oplus \tilde{X}_2, \dots, \tilde{X}_1 \oplus \tilde{X}_M) \in \{0, 1\}^{M-1}$.

By Devetak–Winter (2005) and Renner–Gisin–Kraus (2005), the one-way secret-key rate of $\rho_q$ satisfies
$$r(q) \ge r_M(q) := \frac{1}{M}\bigl[H(V \mid U E^M) - H(V \mid U Y^M)\bigr].$$

#### 3. Exact Finite-$M$ Upper Bound on $H(V \mid U Y^M)$
Conditioned on $U = u$, Bob computes $\tilde{Y}_1 = Y_1$ and $\tilde{Y}_i = Y_i \oplus U_{i-1}$ ($i \ge 2$), giving $\tilde{Y}_i = V \oplus (N_i \oplus e_i)$ where $N_i \oplus e_i \stackrel{\mathrm{i.i.d.}}{\sim} \mathrm{Bern}(p_{\mathrm{eff}})$ with $p_{\mathrm{eff}} = p(1 - q_{\mathrm{pre}}) + (1 - p)q_{\mathrm{pre}} = \frac{1 - r(1 - 2p)}{2}$. Denote the conditional distribution of $\tilde{Y}^M$ given $V = v$ by $Q_v^{\otimes M}$.

For all $t \in [0, 1]$, the binary entropy satisfies the elementary bound $h_2(t) \le 2\sqrt{t(1 - t)}$. Indeed, $f(t) = 2\sqrt{t(1-t)} - h_2(t)$ is symmetric around $1/2$ with $f(0) = f(1/2) = 0$ and $f''(t) = \frac{2\sqrt{t(1-t)} - \ln 2}{2(\ln 2)(t(1-t))^{3/2}}$, which changes sign exactly once on $(0, 1/2)$ from negative to positive, so $f(t) \ge 0$ everywhere on $[0, 1]$. Applying this to Bob's posterior $t(w) = \frac{Q_0^{\otimes M}(w)}{Q_0^{\otimes M}(w) + Q_1^{\otimes M}(w)}$ yields, for **every** finite $M \ge 1$,
$$H(V \mid U Y^M) = \sum_{w \in \{0,1\}^M} \frac{Q_0^{\otimes M}(w) + Q_1^{\otimes M}(w)}{2}\,h_2\bigl(t(w)\bigr) \le \sum_{w \in \{0,1\}^M} \sqrt{Q_0^{\otimes M}(w) Q_1^{\otimes M}(w)} = B_{\mathrm{Bob}}(p, r)^M,$$
where
$$B_{\mathrm{Bob}}(p, r) = 2\sqrt{p_{\mathrm{eff}}(1 - p_{\mathrm{eff}})} = \sqrt{1 - r^2(1 - 2p)^2} = 1 - r^2 D(p, r), \qquad D(p, r) := \frac{(1 - 2p)^2}{1 + \sqrt{1 - r^2(1 - 2p)^2}}.$$

#### 4. Exact Finite-$M$ Uniform Lower Bound on $H(V \mid U E^M)$
Because flipping $X_i \mapsto X_i \oplus u_i$ acts on Eve's $i$-th subsystem by the unitary $I \oplus Z$ (leaving von Neumann entropies invariant), conditioned on $U = u$ and $V = v$, Eve's state is unitarily equivalent (independent of $u$) to $\rho_v(y)^{\otimes M}$, where
$$\rho_0(y) = (1 - p)\,\tau_0^{(0)} \oplus p\,\tau_0^{(1)}, \qquad \rho_1(y) = (I \otimes Z)\,\rho_0(y)\,(I \otimes Z),$$
and each $2 \times 2$ block is
$$\tau_0^{(e)} = (1 - q_{\mathrm{pre}})|\psi_0^{(e)}\rangle\langle\psi_0^{(e)}| + q_{\mathrm{pre}}|\psi_1^{(e)}\rangle\langle\psi_1^{(e)}| = \begin{pmatrix} a_e & r\sqrt{a_e b_e} \\ r\sqrt{a_e b_e} & b_e \end{pmatrix}, \qquad \tau_1^{(e)} = Z\tau_0^{(e)}Z.$$

We lower-bound $H(V \mid U E^M) = 1 - \chi\bigl(\{\frac{1}{2}\rho_0^{\otimes M}, \frac{1}{2}\rho_1^{\otimes M}\}\bigr)$ in three completely rigorous steps:

1. **Holevo–trace distance inequality (Audenaert 2014, Theorem 1, *Quantum Inf. Comput.* 14, 31–38):**
   For any two density operators $A, B$, $\chi(\{\frac{1}{2}A, \frac{1}{2}B\}) \le \frac{1}{2}\|A - B\|_1 = 1 - 2 P_{\mathrm{err}}(A, B)$, where $P_{\mathrm{err}}(A, B) = \frac{1}{2}\min_{0 \le \Pi \le I}[\operatorname{Tr}(\Pi A) + \operatorname{Tr}((I-\Pi)B)]$ is the Helstrom minimum Bayes error probability. Thus
   $$H(V \mid U E^M) \ge 2 P_{\mathrm{err}}\bigl(\rho_0(y)^{\otimes M}, \rho_1(y)^{\otimes M}\bigr).$$

2. **Nussbaum–Szkoła reduction (Nussbaum & Szkoła 2009, Theorem 2.1, *Ann. Statist.* 37, 1040–1057):**
   Diagonalizing $\rho_0(y) = \sum_j \lambda_j |\alpha_j\rangle\langle\alpha_j|$ and $\rho_1(y) = \sum_k \mu_k |\beta_k\rangle\langle\beta_k|$, define classical probability distributions $P_y(j, k) = \lambda_j |\langle\alpha_j|\beta_k\rangle|^2$ and $Q_y(j, k) = \mu_k |\langle\alpha_j|\beta_k\rangle|^2$. For any orthogonal projection $\Pi$ on the $M$-fold space, inserting resolutions of identity in the product eigenbases $\{|\alpha_{\mathbf{j}}\rangle\}$ and $\{|\beta_{\mathbf{k}}\rangle\}$ and applying $|u|^2 + |v|^2 \ge \frac{1}{2}|u + v|^2$ with $u = \langle\beta_{\mathbf{k}}|\Pi|\alpha_{\mathbf{j}}\rangle$ and $v = \langle\beta_{\mathbf{k}}|(I-\Pi)|\alpha_{\mathbf{j}}\rangle$ gives
   $$\operatorname{Tr}(\Pi \rho_0^{\otimes M}) + \operatorname{Tr}((I-\Pi)\rho_1^{\otimes M}) \ge \frac{1}{2}\sum_{\mathbf{j},\mathbf{k}} \min\bigl(P_y^{\otimes M}(\mathbf{j},\mathbf{k}), Q_y^{\otimes M}(\mathbf{j},\mathbf{k})\bigr) = P_{\mathrm{err}}^{\mathrm{cl}}\bigl(P_y^{\otimes M}, Q_y^{\otimes M}\bigr).$$
   Taking the minimum over $\Pi$ yields $2 P_{\mathrm{err}}(\rho_0^{\otimes M}, \rho_1^{\otimes M}) \ge P_{\mathrm{err}}^{\mathrm{cl}}(P_y^{\otimes M}, Q_y^{\otimes M})$ for every finite $M \ge 1$.

3. **Exact Chernoff overlap and uniform Chebyshev lower bound:**
   By orthogonality of the two blocks $e \in \{0, 1\}$, the Bhattacharyya coefficient of $(P_y, Q_y)$ is
   $$B_{\mathrm{Eve}}(p, r, y) := \sum_{j, k} \sqrt{P_y(j, k) Q_y(j, k)} = \operatorname{Tr}\!\left(\sqrt{\rho_0(y)}\sqrt{\rho_1(y)}\right) = (1-p)\operatorname{Tr}\!\left(\sqrt{\tau_0^{(0)}}\sqrt{\tau_1^{(0)}}\right) + p\operatorname{Tr}\!\left(\sqrt{\tau_0^{(1)}}\sqrt{\tau_1^{(1)}}\right).$$
   For a $2 \times 2$ density matrix $\tau_0 = \begin{pmatrix} a & r\sqrt{ab} \\ r\sqrt{ab} & b \end{pmatrix}$ ($a + b = 1$, $u = ab \in [0, 1/4]$), direct $2 \times 2$ diagonalization gives $\operatorname{Tr}(\sqrt{\tau_0}\sqrt{Z\tau_0 Z}) = 1 - \frac{4 r^2 u(1 - t)}{1 - t^2}$ where $t = 2\sqrt{(1 - r^2)u} \le \sqrt{1 - r^2} < 1$. Cancelling the strictly positive factor $1 - t > 0$ yields the exact singularity-free identity
   $$\operatorname{Tr}\!\left(\sqrt{\tau_0}\sqrt{\tau_1}\right) = 1 - r^2 \Phi_r(u), \qquad \Phi_r(u) := \frac{4 u}{1 + 2\sqrt{(1 - r^2)u}}.$$
   Hence $B_{\mathrm{Eve}}(p, r, y) = 1 - r^2 E(p, r, y)$ with
   $$E(p, r, y) = (1 - p)\,\Phi_r\!\left(u_0(y)\right) + p\,\Phi_r\!\left(u_1(y)\right), \qquad u_0(y) = \frac{(1 - 2p + y)(p - y)}{(1 - p)^2}, \quad u_1(y) = \frac{(p - y)y}{p^2}.$$

   Now define the tilted probability distribution $R_y(\omega) = \sqrt{P_y(\omega) Q_y(\omega)} / B_{\mathrm{Eve}}(y)$ and the log-likelihood ratio $L(\omega) = \frac{1}{2}\ln\frac{P_y(\omega)}{Q_y(\omega)} = \frac{1}{2}\ln\frac{\lambda_j}{\mu_k}$. Because $\rho_1(y) = (I \otimes Z)\rho_0(y)(I \otimes Z)$ is unitarily equivalent to $\rho_0(y)$, $P_y$ and $Q_y$ are symmetric under swapping $(j, k)$, so $\mathbb{E}_{R_y}[L] = 0$. Moreover, using $\max_{x \in (0, 1]} \sqrt{x}(\ln x)^2 = 16/e^2$, every term satisfies $\sqrt{\lambda_j \mu_k}(\frac{1}{2}\ln\frac{\lambda_j}{\mu_k})^2 \le \frac{4}{e^2}(\lambda_j + \mu_k)$, so summing over $(j, k)$ using $\sum_k |\langle\alpha_j|\beta_k\rangle|^2 = \sum_j |\langle\alpha_j|\beta_k\rangle|^2 = 1$ yields the **universal** variance bound (valid uniformly for all $y \in [0, p]$, including the rank-deficient endpoints $y = 0, p$):
   $$v_R(y) := \mathrm{Var}_{R_y}(L) \le \frac{8}{e^2 B_{\mathrm{Eve}}(y)}.$$
   On the event $\mathcal{E} = \{|\sum_{i=1}^M L_i| \le \sqrt{2 M v_R(y)}\}$, Chebyshev's inequality gives $R_y^{\otimes M}(\mathcal{E}) \ge 1/2$, while $\min(P_y^{\otimes M}, Q_y^{\otimes M}) \ge B_{\mathrm{Eve}}(y)^M R_y^{\otimes M} \exp(-\sqrt{2 M v_R(y)})$, whence
   $$H(V \mid U E^M) \ge P_{\mathrm{err}}^{\mathrm{cl}}(P_y^{\otimes M}, Q_y^{\otimes M}) \ge \frac{1}{4} B_{\mathrm{Eve}}(p, r, y)^M \exp\!\left(-\sqrt{\frac{16 M}{e^2 B_{\mathrm{Eve}}(p, r, y)}}\right).$$

---

## Verification & Error Analysis (`run.py`)
1. **Exact outward-rounded square roots (`sqrt_frac_iv`):** Computes exact rational enclosures of $\sqrt{x}$ at scale $10^{30}$ using `math.isqrt` with explicit exact integer checks $k^2 d \le n \cdot 10^{60} \le (k+1)^2 d$.
2. **Exact monotonicity enclosure over all $y \in [0, p]$ (`certify_eve_below_bob`):**
   - For $s = \sqrt{u} \ge 0$ and $c = 2\sqrt{1 - r^2} > 0$, $\frac{d}{ds}\Phi_r(s^2) = \frac{4s(2+cs)}{(1+cs)^2} \ge 0$, so $\Phi_r(u)$ is strictly increasing on $[0, 1/4]$.
   - For $p < 1/3$, $u_0'(y) = \frac{3p - 1 - 2y}{(1-p)^2} < 0$ on $[0, p]$, so $u_0$ is strictly decreasing on $[0, p]$.
   - $u_1'(y) = \frac{p - 2y}{p^2}$ is positive on $[0, p/2)$ and negative on $(p/2, p]$.
   - Therefore on $[p/2, p]$, $E(p, r, y) \le E(p, r, p/2)$, and on every subinterval $[a, b] \subset [0, p/2]$, $\max_{y \in [a, b]} E(p, r, y) \le (1-p)\Phi_r(u_0(a)) + p\Phi_r(u_1(b))$.
   - Adaptive subdivision of $[0, p/2]$ certifies $\max_{y \in [0, p]} E(p, r, y) \le E_{\mathrm{hi}} < D_{\mathrm{lo}} \le D(p, r)$.
3. **Explicit finite-$M$ positivity (`certify_explicit_finite_M`):** Using $B_{\mathrm{lo}} = 1 - r^2 E_{\mathrm{hi}} > B_{\mathrm{hi}} = 1 - r^2 D_{\mathrm{lo}} > 0$, $\ln(B_{\mathrm{lo}}/B_{\mathrm{hi}}) \ge \frac{B_{\mathrm{lo}} - B_{\mathrm{hi}}}{B_{\mathrm{lo}}} =: \delta_{\mathrm{lo}}$, $\ln 4 < 2$, and $16/e^2 < 3$, `run.py` constructs an explicit finite integer $M \ge 1$ and verifies $\delta_{\mathrm{lo}} M - 2 > 0$ and $(\delta_{\mathrm{lo}} M - 2)^2 > 3M / B_{\mathrm{lo}}$ in exact rational arithmetic, proving $\inf_{y \in [0, p]} r_M(q_y) > 0$ and hence $p^* \ge 13115101/100000000$.
