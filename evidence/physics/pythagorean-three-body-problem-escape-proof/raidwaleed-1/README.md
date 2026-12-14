# Computer-Assisted Proof of Escape and Global Absence of Collisions in Burrau's Pythagorean Three-Body Problem

## Claim

We prove $\chi = 1$ (certified interval `["1", "1"]`): for the planar Newtonian three-body problem ($G = 1$) with masses $m_1 = 3, m_2 = 4, m_3 = 5$, initial positions $q_1(0) = (1, 3)$, $q_2(0) = (-2, -1)$, $q_3(0) = (1, -1)$, and zero initial velocities:

1. The unique solution $(q_1(t), q_2(t), q_3(t))$ is **collision-free for all $t \ge 0$**.
2. The separation between the lightest body and the center of mass of the heavy pair diverges:
   $$\rho(t) := \left|q_1(t) - \frac{4 q_2(t) + 5 q_3(t)}{9}\right| \to +\infty \quad \text{as } t \to +\infty.$$
3. The heavy binary separation $|q_2(t) - q_3(t)|$ remains uniformly bounded above (and strictly bounded away from $0$) for all $t \ge 0$.

The proof combines:
- **Part A (`[0, T]`):** A rigorous validated ODE integration in Levi-Civita regularized Jacobi coordinates from exact initial data at $t = 0$ past the chaotic interplay (including the close $4$–$5$ approach of $\approx 4.19 \times 10^{-4}$ near $t \approx 15.83$) to a certified time $T \approx 63$, proving absence of collisions on every step's a priori enclosure.
- **Part B (`[T, \infty)`):** A self-contained, elementary **Escape and Non-Collision Theorem** verified at $t = T$ in exact 128-bit outward-rounded dyadic integer interval arithmetic.

---

## 1. Exact Reduction: Jacobi Coordinates and Levi-Civita Regularization

The total mass is $M = m_1 + m_2 + m_3 = 12$. At $t = 0$:
$$\sum_{i=1}^3 m_i q_i(0) = (0, 0), \qquad \sum_{i=1}^3 m_i \dot q_i(0) = (0, 0), \qquad E = -\frac{12}{5} - \frac{15}{4} - \frac{20}{3} = -\frac{769}{60}.$$
By conservation of total momentum, the center of mass remains fixed at the origin for all $t$ on the maximal collision-free interval.

For any permutation $(a, b, c)$ of $(1, 2, 3)$, let $M_{ab} = m_a + m_b$, $\mu_{ab} = m_a m_b / M_{ab}$, and $\mu_c = m_c M_{ab} / M$. Define Jacobi coordinates $(r, R) \in \mathbb{R}^2 \times \mathbb{R}^2$ and velocities $v = \dot r, V = \dot R$:
$$r = q_b - q_a, \qquad R = q_c - \frac{m_a q_a + m_b q_b}{M_{ab}} = \frac{M}{M_{ab}} q_c.$$
The inverse relation is exact and linear:
$$q_c = \frac{M_{ab}}{M} R, \qquad q_a = -\frac{m_c}{M} R - \frac{m_b}{M_{ab}} r, \qquad q_b = -\frac{m_c}{M} R + \frac{m_a}{M_{ab}} r,$$
so the other two pairwise vectors are $r_{ac} := q_c - q_a = R + \frac{m_b}{M_{ab}} r$ and $r_{bc} := q_c - q_b = R - \frac{m_a}{M_{ab}} r$.
Newton's equations become:
$$\ddot r = -\frac{M_{ab}}{|r|^3} r + a_{\mathrm{pert}}(r, R), \qquad a_{\mathrm{pert}}(r, R) := m_c\left(\frac{r_{bc}}{|r_{bc}|^3} - \frac{r_{ac}}{|r_{ac}|^3}\right),$$
$$\ddot R = -\frac{M}{M_{ab}}\left(\frac{m_a r_{ac}}{|r_{ac}|^3} + \frac{m_b r_{bc}}{|r_{bc}|^3}\right),$$
with conserved total energy
$$H = \mu_{ab}\left(\frac{1}{2}|v|^2 - \frac{M_{ab}}{|r|}\right) + \frac{1}{2}\mu_c |V|^2 - \frac{m_a m_c}{|r_{ac}|} - \frac{m_b m_c}{|r_{bc}|} = E.$$

### Levi-Civita Regularization of Pair $(a, b)$

Identifying $\mathbb{R}^2 \cong \mathbb{C}$, introduce the Levi-Civita variable $u = (u_1, u_2) \in \mathbb{C}$ and fictitious time $s$ via:
$$r = u^2 = (u_1^2 - u_2^2,\; 2 u_1 u_2), \qquad \frac{dt}{ds} = |r| = |u|^2 = u_1^2 + u_2^2.$$
Denoting $' = \frac{d}{ds}$ and $w = u'$, we have $r' = 2 u w$, $v = \dot r = \frac{2 w}{\bar u} = \frac{2 w u}{|u|^2}$, $w = \frac{1}{2}\bar u v$, and $|v|^2 = \frac{4|w|^2}{|u|^2}$.
Define the smooth energy-reduced specific binary energy
$$\tilde h(u, R, V) := \frac{1}{\mu_{ab}}\left(E - \frac{1}{2}\mu_c |V|^2 + \frac{m_a m_c}{|r_{ac}|} + \frac{m_b m_c}{|r_{bc}|}\right),$$
and consider the autonomous 8-dimensional ODE in $y = (u, w, R, V) \in \mathbb{R}^8$:
$$u' = w, \qquad w' = \frac{1}{2}\tilde h(u, R, V)\, u + \frac{1}{2}|u|^2 \bar u \, a_{\mathrm{pert}}(u^2, R), \qquad R' = |u|^2 V, \qquad V' = |u|^2 \ddot R(u^2, R).$$

**Proposition 1 (Exact Equivalence on the Energy Surface).**
Along any solution $y(s) = (u(s), w(s), R(s), V(s))$ of the regularized 8D ODE on the domain $\{|r_{ac}| > 0, |r_{bc}| > 0\}$, the quantity
$$g(s) := 2\mu_{ab}|w|^2 - m_a m_b - \mu_{ab}|u|^2 \tilde h(u, R, V)$$
satisfies $g'(s) \equiv 0$. Consequently, if $g(s_0) = 0$ and $|u(s)|^2 > 0$ on $[s_0, s_1]$, then $t(s) = t_0 + \int_{s_0}^s |u(\sigma)|^2\,d\sigma$ is a strictly increasing $C^\infty$ diffeomorphism onto $[t_0, t_1]$, and $(r(t), v(t), R(t), V(t))$ with $r = u^2$, $v = 2w/\bar u$ is the unique collision-free solution of Newton's three-body equations with zero center of mass and energy $E$.

*Proof.* Differentiating $g$:
$$g' = 4\mu_{ab}\operatorname{Re}(\bar w w') - 2\mu_{ab}\operatorname{Re}(\bar u w)\tilde h - \mu_{ab}|u|^2 \tilde h'.$$
Substituting $w'$ gives $4\mu_{ab}\operatorname{Re}(\bar w w') = 2\mu_{ab}\tilde h \operatorname{Re}(\bar u w) + 2\mu_{ab}|u|^2\operatorname{Re}(\bar w \bar u\, a_{\mathrm{pert}})$. Since $r' = 2 u w$, we have $2\operatorname{Re}(\bar w \bar u\, a_{\mathrm{pert}}) = \langle r', a_{\mathrm{pert}}\rangle$. Meanwhile, writing $U_{\mathrm{pert}} = -\frac{m_a m_c}{|r_{ac}|} - \frac{m_b m_c}{|r_{bc}|}$ (so $\nabla_r U_{\mathrm{pert}} = -\mu_{ab} a_{\mathrm{pert}}$ and $\nabla_R U_{\mathrm{pert}} = -\mu_c \ddot R$):
$$-\mu_{ab}\tilde h' = \frac{d}{ds}\left(\frac{1}{2}\mu_c |V|^2 + U_{\mathrm{pert}}\right) = \mu_c\langle V, |u|^2 \ddot R\rangle + \langle -\mu_c \ddot R, |u|^2 V\rangle + \langle -\mu_{ab} a_{\mathrm{pert}}, r'\rangle = -\mu_{ab}\langle r', a_{\mathrm{pert}}\rangle.$$
Multiplying by $|u|^2$ cancels the remaining term identically, so $g' \equiv 0$. When $g = 0$ and $|u| > 0$, dividing by $\mu_{ab}|u|^2$ yields $\frac{1}{2}|v|^2 - \frac{M_{ab}}{|r|} = \tilde h$, i.e., $H = E$ and
$$w' = \frac{|w|^2 - \frac{1}{2}M_{ab}}{|u|^2} u + \frac{1}{2}|u|^2\bar u\, a_{\mathrm{pert}} = \frac{1}{2}\bar w v + \frac{1}{2}|u|^2 \bar u\left(-\frac{M_{ab} r}{|r|^3} + a_{\mathrm{pert}}\right) = \frac{d}{ds}\left(\frac{1}{2}\bar u v\right),$$
so $\ddot r = -\frac{M_{ab} r}{|r|^3} + a_{\mathrm{pert}}$ and $\ddot R = V'/|u|^2$ hold identically. $\square$

At $t = 0$ with pair $(a, b) = (2, 3)$ (0-indexed `(1, 2)`), $r(0) = (3, 0)$, $R(0) = (4/3, 4)$, $v(0) = V(0) = (0, 0)$, lifting to $u(0) = (\sqrt{3}, 0)$, $w(0) = (0, 0)$ satisfies $g(0) = 0$ exactly.

### Pair Switching

Whenever another pair $(a', b')$ becomes closer than $(a, b)$, `run.py` switches charts at the end of a step via $\Psi = \psi_3 \circ \psi_2 \circ \psi_1$, where:
- $\psi_1: (u, w, R, V) \mapsto (u^2, 2wu/|u|^2, R, V)$ (smooth whenever $|u|^2 > 0$),
- $\psi_2$: exact rational $4 \times 4$ Jacobi basis change applied identically to positions and velocities,
- $\psi_3: (r_{\mathrm{new}}, v_{\mathrm{new}}, R_{\mathrm{new}}, V_{\mathrm{new}}) \mapsto (u_{\mathrm{new}}, \frac{1}{2}\bar u_{\mathrm{new}} v_{\mathrm{new}}, R_{\mathrm{new}}, V_{\mathrm{new}})$ using a smooth branch of $\sqrt{r_{\mathrm{new}}}$ chosen away from the branch cut ($u_1 = \sqrt{(|r|+r_1)/2}, u_2 = r_2/(2u_1)$ when $r_1 \ge 0$, or $u_2 = \pm\sqrt{(|r|-r_1)/2}, u_1 = r_2/(2u_2)$ when $r_1 < 0$).

Strict positivity of the denominator in `iv_div` over the entire box $X_{\mathrm{box}}$ guarantees $\Psi$ is $C^\infty$ on $X_{\mathrm{box}}$, so the Mean Value Theorem $\Psi(m + A r) \subseteq \Psi(m) + (D\Psi(X_{\mathrm{box}}) A) r$ holds rigorously.

---

## 2. Rigorous Validated Integration on $[0, T]$

### Arithmetic Layers

1. **Exact 128-bit dyadic integer interval arithmetic (`B = 128`):** Every interval `(lo, hi)` represents $[\mathrm{lo}\cdot 2^{-128}, \mathrm{hi}\cdot 2^{-128}]$ with exact Python `int` endpoints. All operations (`+`, `-`, `*`, `^2`, `/`, `sqrt` via `math.isqrt`, rational conversion) round strictly outward using exact floor/ceiling integer division and bit shifts (`>> B` for floor, `(x + MASK) >> B` for ceiling). Conversions to/from binary64 floats (`_dyadic_to_float_down/up`, `_float_to_dyadic_lo/hi`) are exact bit-level shifts via `math.frexp`/`math.ldexp`.
2. **Rounding-mode-independent binary64 midpoint-radius intervals:** Used for a priori boxes, Lagrange remainders, and the flow Jacobian $D\Phi_h(X_{\mathrm{box}}) A_n$. Under **any** IEEE-754 binary64 rounding mode (RN, RU, RD, RZ), unit roundoff $u = 2^{-52}$ and underflow unit $\eta_0 = 2^{-1074}$ satisfy $|\operatorname{fl}(a \circ b) - (a \circ b)| \le u |\operatorname{fl}(a \circ b)| + \eta_0$ for $\circ \in \{+, -, \times, /, \sqrt{\cdot}\}$. Using $\phi = 2^{-50} = 4u$, $\mathrm{UP} = 1 + 2^{-44} = 1 + 256u$, and $\eta = 2^{-1000} \gg \eta_0$, every scalar operation and dot product of length $m \le 25$ (where $(1+u)^m - 1 < 25.01u \ll 4mu$) rigorously encloses the exact real result, with explicit `isfinite` assertions on all outputs.

### Single Validated Step (Lohner QR + Flow-Map Variational Taylor)

At step $n$, the true state satisfies $y^*(s_n) \in X_n := m_n + A_n r_n \subseteq X_{\mathrm{box}}$ with exact dyadic midpoint $m_n \in \mathbb{R}^8$, exact dyadic invertible matrix $A_n \in \mathbb{R}^{8 \times 8}$, and 128-bit interval vector $r_n$. Given an exact dyadic step size $h = k_h \cdot 2^{-24} > 0$:

1. **A priori state enclosure & collision exclusion:** Find a compact box $B \subset \mathbb{R}^8$ such that $|u|^2 > 0$, $|r_{ac}|^2 > 0$, $|r_{bc}|^2 > 0$ on $B$ and
   $$X_{\mathrm{box}} + [0, h] \cdot F(B) \subseteq \operatorname{int}(B).$$
   By Picard–Lindelöf uniqueness and a standard maximal-interval contradiction (if $y(s)$ approached $\partial B$ at $\tau \le h$, then $y(\tau) = y_0 + \int_0^\tau F(y(\sigma))\,d\sigma \in X_{\mathrm{box}} + [0, h] F(B) \subseteq \operatorname{int}(B)$), every solution starting in $X_{\mathrm{box}}$ exists on $[0, h]$, stays in $B$, and is collision-free on $[0, h]$.
2. **Midpoint flow enclosure:** Compute the degree-$N$ ($N = 22$) Taylor polynomial $T_N(m_n; h)$ in exact 128-bit dyadic intervals and the Lagrange remainder $Z := y^{[N+1]}(B) h^{N+1}$ (converted rigorously to 128-bit intervals). By Taylor's theorem, $\Phi_h(m_n) \in T_N(m_n; h) + Z$.
3. **Variational a priori enclosure & flow Jacobian:** For any $y_0 \in X_{\mathrm{box}}$, $Y(s) := D_{y_0}\Phi_s(y_0) A_n$ solves $Y'(s) = DF(y(s; y_0)) Y(s)$, $Y(0) = A_n$. Verify a compact interval matrix $B_Y$ such that
   $$A_n + [0, h] \cdot DF(B) \cdot B_Y \subseteq \operatorname{int}(B_Y),$$
   which proves $Y(s) \in B_Y$ for all $s \in [0, h]$. Applying Taylor's theorem at degree $K = 6$ to the combined ODE $(y, Y)$ yields the rigorous enclosure
   $$D\Phi_h(y_0) A_n \in M_A := \sum_{k=0}^K Y^{[k]}(X_{\mathrm{box}}, A_n) h^k + Y^{[K+1]}(B, B_Y) h^{K+1} \qquad \forall y_0 \in X_{\mathrm{box}}.$$
4. **Mean-Value Lohner QR update:** Set $m_{n+1} = \operatorname{mid}(T_N(m_n; h) + Z)$ and $z = (T_N(m_n; h) + Z) - m_{n+1}$. Apply Modified Gram-Schmidt in exact 128-bit integers to the columns of $\operatorname{mid}(M_A)$ (ordered by decreasing $\|\mathrm{col}_j\| \cdot \operatorname{rad}(r_{n,j})$) to obtain a near-orthogonal exact dyadic matrix $A_{n+1}$. Compute the exact integer bound $\gamma \ge \|I - A_{n+1}^T A_{n+1}\|_\infty$ and verify $\gamma < 1/2$; by the Neumann series $A_{n+1}^{-1} = (I - (I - A_{n+1}^T A_{n+1}))^{-1} A_{n+1}^T$,
   $$\|A_{n+1}^{-1} - A_{n+1}^T\|_\infty \le \frac{\gamma}{1 - \gamma} \|A_{n+1}^T\|_\infty,$$
   giving an exact pure-integer enclosure of $A_{n+1}^{-1}$. Finally, by the Mean Value Theorem on $\Phi_h$, for every $y = m_n + A_n v \in X_n$,
   $$\Phi_h(y) \in m_{n+1} + A_{n+1} r_{n+1}, \qquad r_{n+1} := A_{n+1}^{-1} z + (A_{n+1}^{-1} M_A) r_n.$$
5. **Rigorous physical time tracking:** On each step, $\frac{dt}{ds} = |u(s)|^2 \in [u_{2n,\mathrm{lo}}, u_{2n,\mathrm{hi}}]$ on $B$ with $u_{2n,\mathrm{lo}} > 0$, proving $t(s)$ increases strictly monotonically with $t(s_{n+1}) - t(s_n) \in [u_{2n,\mathrm{lo}} h, u_{2n,\mathrm{hi}} h]$.

---

## 3. Escape and Global Non-Collision Theorem for $t \ge T$

Work in Jacobi coordinates for pair $(2, 3)$ ($m_2 = 4, m_3 = 5, M_{23} = 9, \mu_{23} = 20/9$) and body $1$ ($m_1 = 3, M = 12, \mu_1 = 9/4$):
$$r = q_3 - q_2, \quad v = \dot r, \quad R = q_1 - \frac{4 q_2 + 5 q_3}{9} = \frac{4}{3} q_1, \quad V = \dot R, \quad \rho = |R|, \quad \dot\rho = \frac{R \cdot V}{\rho}.$$
Here $r_{21} := q_1 - q_2 = R + \frac{5}{9} r$ and $r_{31} := q_1 - q_3 = R - \frac{4}{9} r$. Let the binary energy and angular momentum be
$$h_{23}(t) := \frac{10}{9}|v(t)|^2 - \frac{20}{|r(t)|}, \qquad L_{23}(t) := \frac{20}{9}(r(t) \times v(t)) = \frac{40}{9}(u_1 w_2 - u_2 w_1).$$

**Theorem (Permanent Escape and Global Absence of Collisions for $t \ge T$).**
Suppose the exact solution $(q_1, q_2, q_3)$ with zero center of mass and exact energy $E = -769/60$ exists without collision on $[0, T]$, and there exists $r_{\max} > 0$ such that at $t = T$:
1. $|r(T)| < r_{\max}$,
2. $u_0 := \rho(T) - \frac{5}{9} r_{\max} > 0$,
3. $\dot\rho(T) > 0$,
4. $v_{\min}^2 := \dot\rho(T)^2 - \frac{24}{u_0} > 0$ (set $v_{\min} := \sqrt{v_{\min}^2} > 0$),
5. $c := -E + \frac{9}{8} v_{\min}^2 - \frac{27}{u_0} > 0$ and $\frac{20}{c} < r_{\max}$,
6. $\Delta L := \frac{20 r_{\max}^2}{v_{\min}}\left(\frac{1}{2 u_0^2} + \frac{\frac{5}{9} r_{\max}}{3 u_0^3}\right) < |L_{23}(T)|$.

Then the solution extends uniquely without collisions to all $t \in [T, \infty)$, and for every $t \ge T$:
- $\rho(t) \ge \rho(T) + v_{\min}(t - T) \to +\infty$,
- $|r(t)| \le \frac{20}{c} < r_{\max}$,
- $|r(t)| \ge \frac{9(|L_{23}(T)| - \Delta L)^2}{800} > 0$,
- $|q_1(t) - q_2(t)| \ge u_0 > 0$ and $|q_1(t) - q_3(t)| \ge u_0 > 0$.

*Proof.* Let $[T, t_{\max})$ ($T < t_{\max} \le \infty$) be the maximal interval of smooth collision-free existence past $T$, and define
$$t^* := \sup\Big\{t \in [T, t_{\max}) : |r(s)| < r_{\max},\; \rho(s) > \tfrac{5}{9} r_{\max},\; \dot\rho(s) > 0 \;\;\forall s \in [T, t]\Big\}.$$
By (1)–(3) and continuity, $t^* > T$. Fix any $s \in [T, t^*)$. On $[T, s]$:
- **Triangle inequalities:** $|r_{21}| \ge \rho - \frac{5}{9}|r| > \rho - \frac{5}{9} r_{\max} > 0$ and $|r_{31}| \ge \rho - \frac{4}{9}|r| > \rho - \frac{5}{9} r_{\max} > 0$.
- **Radial velocity lower bound:** Differentiating $\rho^2 = |R|^2$ gives $\ddot\rho = \frac{|V|^2 - \dot\rho^2}{\rho} + \frac{R\cdot\ddot R}{\rho} \ge -|\ddot R|$ (by Cauchy–Schwarz). Since $\ddot R = -\frac{4}{3}\left(\frac{4 r_{21}}{|r_{21}|^3} + \frac{5 r_{31}}{|r_{31}|^3}\right)$,
  $$|\ddot R| \le \frac{4}{3}\left(\frac{4}{(\rho - \frac{5}{9}r_{\max})^2} + \frac{5}{(\rho - \frac{5}{9}r_{\max})^2}\right) = \frac{12}{(\rho - \frac{5}{9}r_{\max})^2}.$$
  Since $\dot\rho > 0$ on $[T, s]$,
  $$\frac{d}{d\tau}\left(\frac{1}{2}\dot\rho(\tau)^2 - \frac{12}{\rho(\tau) - \frac{5}{9}r_{\max}}\right) = \dot\rho(\tau)\left(\ddot\rho(\tau) + \frac{12}{(\rho(\tau) - \frac{5}{9}r_{\max})^2}\right) \ge 0.$$
  Integrating over $[T, s]$ yields $\dot\rho(s)^2 \ge \dot\rho(T)^2 - \frac{24}{u_0} + \frac{24}{\rho(s) - \frac{5}{9}r_{\max}} > v_{\min}^2$, hence $\dot\rho(s) > v_{\min} > 0$ and $\rho(s) \ge \rho(T) + v_{\min}(s - T) \ge \rho(T)$, so $\rho(s) - \frac{5}{9}r_{\max} \ge u_0$.
- **Binary upper bound via exact energy conservation:** Using $H = E$ and $|V(s)|^2 \ge \dot\rho(s)^2 > v_{\min}^2$,
  $$h_{23}(s) = E - \frac{9}{8}|V(s)|^2 + \frac{12}{|r_{21}(s)|} + \frac{15}{|r_{31}(s)|} < E - \frac{9}{8} v_{\min}^2 + \frac{27}{u_0} = -c < 0.$$
  Since $\frac{10}{9}|v(s)|^2 \ge 0$, $-\frac{20}{|r(s)|} \le h_{23}(s) < -c$, hence $|r(s)| < \frac{20}{c} < r_{\max}$.
- **Binary angular momentum and pericenter lower bound:** Since $r \times r = 0$ and $r_{21} - r_{31} = r$,
  $$\dot L_{23} = \frac{20}{9}(r \times \ddot r) = \frac{20}{3}(r \times R)\left(\frac{1}{|r_{31}|^3} - \frac{1}{|r_{21}|^3}\right).$$
  By the reverse triangle inequality, $\big||r_{21}| - |r_{31}|\big| \le |r| \le r_{\max}$, and $|r_{21}|, |r_{31}| \ge u := \rho - \frac{5}{9}r_{\max}$, so
  $$\left|\frac{1}{|r_{31}|^3} - \frac{1}{|r_{21}|^3}\right| = \big||r_{21}| - |r_{31}|\big|\left(\frac{1}{|r_{21}||r_{31}|^3} + \frac{1}{|r_{21}|^2|r_{31}|^2} + \frac{1}{|r_{21}|^3|r_{31}|}\right) \le \frac{3 r_{\max}}{u^4}.$$
  Hence $|\dot L_{23}(\tau)| \le 20 r_{\max}^2 \frac{\rho(\tau)}{u(\tau)^4} \le \frac{20 r_{\max}^2}{v_{\min}}\frac{(u(\tau) + \frac{5}{9}r_{\max})\,\dot u(\tau)}{u(\tau)^4}$. Integrating from $T$ to $s$ gives
  $$|L_{23}(s) - L_{23}(T)| \le \frac{20 r_{\max}^2}{v_{\min}}\int_{u_0}^{u(s)}\left(\frac{1}{u^3} + \frac{\frac{5}{9}r_{\max}}{u^4}\right)du < \Delta L,$$
  so $|L_{23}(s)| > L_{\min} := |L_{23}(T)| - \Delta L > 0$. Finally, since $h_{23}(s) < 0$, Cauchy–Schwarz yields
  $$L_{\min}^2 < L_{23}(s)^2 \le \mu_{23}^2 |r(s)|^2 |v(s)|^2 = 2\mu_{23}|r(s)|^2\left(h_{23}(s) + \frac{20}{|r(s)|}\right) < 40\mu_{23}|r(s)| = \frac{800}{9}|r(s)|,$$
  so $|r(s)| > r_{\min} := \frac{9 L_{\min}^2}{800} > 0$.

Now suppose $t^* < \infty$. If $t^* < t_{\max}$, taking $s \to (t^*)^-$ in the uniform strict bounds $|r(s)| < 20/c < r_{\max}$, $\rho(s) \ge \rho(T) > \frac{5}{9}r_{\max}$, $\dot\rho(s) > v_{\min} > 0$ contradicts the definition of $t^*$ by continuity. If $t^* = t_{\max} < \infty$, then on $[T, t_{\max})$ all pairwise distances are uniformly bounded below ($\ge \min(r_{\min}, u_0) > 0$), total kinetic energy is uniformly bounded above by energy conservation, and positions remain bounded on the finite interval $[T, t_{\max})$; thus the orbit stays in a compact subset of the collision-free phase space, contradicting maximality of $t_{\max}$. Hence $t^* = t_{\max} = +\infty$. $\square$

---

## 4. Verification Summary

Run with `.venv-verify/bin/python -I run.py` (single-threaded, Python 3.12 + NumPy):
- Integrates rigorously from $t = 0$ to $T \approx 63$ through all 26 pair switches and the $4$–$5$ close approach near $t \approx 15.83$, verifying strictly positive pairwise distance lower bounds on every step's a priori enclosure.
- Confirms exact total energy $E = -769/60$ lies inside the final certified energy enclosure $H(T)$.
- Verifies all six inequalities (1)–(6) of the Escape and Non-Collision Theorem in exact 128-bit dyadic integer interval arithmetic with $r_{\max} = 7/5$, certifying `{"interval": ["1", "1"]}`.
