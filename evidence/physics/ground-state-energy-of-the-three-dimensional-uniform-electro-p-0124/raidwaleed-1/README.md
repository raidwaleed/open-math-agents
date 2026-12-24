# Certified Two-Sided Enclosure for the 3D Spin-Unpolarised Uniform Electron Gas at $r_s = 1$

## Claimed Enclosure

Let $\varepsilon = \lim_{N,V \to \infty} E_0(N, V) / N$ be the thermodynamic-limit ground-state energy per electron (in Hartree atomic units) of the three-dimensional spin-unpolarised uniform electron gas (jellium) at Wigner–Seitz radius $r_s = 1$, i.e. fixed density $n = N / V = \frac{3}{4\pi}$ in the sector $N_\uparrow = N_\downarrow = N / 2$.

We prove the two-sided certified enclosure
$$\frac{2451790}{10000000} \;\le\; \varepsilon \;\le\; \frac{6467853}{10000000} \qquad\bigl([0.2451790,\; 0.6467853]\text{ Hartree}\bigr),$$
strictly tightening **both** endpoints of the elementary baseline $[0.2049,\; 0.6468]$:
- **Lower bound:** $+0.0402790\text{ Ha}$ above the classical Lieb–Narnhofer + free-kinetic baseline $0.2049$ (using a self-contained quantum commutator + kinetic-excitation proof).
- **Upper bound:** $-0.0000147\text{ Ha}$ below $0.6468$ (exact certified evaluation of the plane-wave Hartree–Fock determinant $\varepsilon_{\mathrm{HF}} = 0.646785272422\ldots\text{ Ha}$).
- **Total width:** $0.4016063\text{ Ha}$ vs. baseline $0.4419\text{ Ha}$ ($9.12\%$ narrower).

All numerical computations in [`run.py`](run.py) use **pure Python 3.12 standard library only** (zero floating-point arithmetic, zero `numpy`, zero `mpmath`): every real constant, elementary function ($\pi, \sqrt{\cdot}, \sqrt[3]{\cdot}, \exp, \sin, \cos, \mathrm{erf}$), integral, and 2D domain cell is enclosed via exact scaled-integer outward-rounded interval arithmetic with scale $S = 10^{24}$.

---

## 1. Setup and Notation

In a periodic cubic box $\Lambda_L = [0, L]^3$ of volume $V = L^3$ with $N = 2M$ electrons ($N_\uparrow = N_\downarrow = M$, density $n = N/V = 3/(4\pi)$), the jellium Hamiltonian in Hartree atomic units is
$$H_N = T_N + V_N, \qquad T_N = -\frac{1}{2}\sum_{i=1}^N \nabla_i^2, \qquad V_N = \sum_{1 \le i < j \le N} W_{\mathrm{Ew}}(x_i - x_j) + \frac{N}{2}\xi_{\mathrm{M}}(L),$$
where $W_{\mathrm{Ew}}(x)$ is the periodic Ewald potential on $\Lambda_L$ satisfying $-\Delta W_{\mathrm{Ew}}(x) = 4\pi(\delta(x) - V^{-1})$ with zero mean ($\hat{W}_{\mathrm{Ew}}(0) = 0$ and $\hat{W}_{\mathrm{Ew}}(k) = 4\pi/k^2$ for $k \in \frac{2\pi}{L}\mathbb{Z}^3 \setminus \{0\}$), and $\xi_{\mathrm{M}}(L) = \lim_{r \to 0}(W_{\mathrm{Ew}}(r) - |r|^{-1}) = O(L^{-1})$ is the Madelung self-interaction constant.

In the thermodynamic limit at $r_s = 1$:
$$n = \frac{3}{4\pi}, \qquad k_F = (3\pi^2 n)^{1/3} = \left(\frac{9\pi}{4}\right)^{1/3}, \qquad t_0 = \frac{3}{10} k_F^2, \qquad e_x = -\frac{3}{4\pi} k_F.$$

---

## 2. Proof of the Upper Bound ($\varepsilon \le 6467853/10000000$)

For any radius parameter $R_{\mathrm{int}} \in \mathbb{N}$, let $P_-(R_{\mathrm{int}}) = \{ m \in \mathbb{Z}^3 : |m| \le R_{\mathrm{int}} \}$ and set $M = |P_-(R_{\mathrm{int}})|$, $N = 2M$, and $L = (4\pi N / 3)^{1/3}$, so that $n = N/L^3 = 3/(4\pi)$ ($r_s = 1$) **identically** at every finite $N$. Let $|\Phi_{\mathrm{HF}}\rangle$ be the normalized Slater determinant occupying the plane-wave orbitals $V^{-1/2} e^{i k \cdot x}$ with $k = \frac{2\pi}{L} m$ ($m \in P_-$) for both spin $\uparrow$ and spin $\downarrow$. Clearly $|\Phi_{\mathrm{HF}}\rangle$ lies in the exact $(N_\uparrow = N_\downarrow = N/2)$ sector.

By the variational principle and exact Wick evaluation of the plane-wave determinant (the direct Hartree term cancels the uniform neutralizing background identically):
$$\frac{E_0(N, V)}{N} \le \frac{\langle \Phi_{\mathrm{HF}} | H_N | \Phi_{\mathrm{HF}} \rangle}{N} = \frac{2}{N} \sum_{k \in P_-} \frac{k^2}{2} - \frac{1}{NV} \sum_{\substack{k, p \in P_- \\ k \neq p}} \frac{4\pi}{|k - p|^2} + \frac{1}{2}\xi_{\mathrm{M}}(L).$$
As $R_{\mathrm{int}} \to \infty$ (hence $L, N \to \infty$ with $2\pi R_{\mathrm{int}}/L \to k_F$):
- The kinetic sum is a Riemann sum converging to $\frac{2}{n} \int_{|k| \le k_F} \frac{d^3k}{(2\pi)^3} \frac{k^2}{2} = \frac{3}{10} k_F^2 = t_0$.
- Since $\xi_{\mathrm{M}}(L) = O(L^{-1}) \to 0$ and the singularity $|k - p|^{-2}$ is integrable in 3D, the exchange sum converges to
  $$-\frac{1}{n} \iint_{|k|, |p| \le k_F} \frac{d^3k}{(2\pi)^3} \frac{d^3p}{(2\pi)^3} \frac{4\pi}{|k - p|^2} = -\frac{3}{4\pi} k_F = e_x.$$
Hence $\varepsilon \le \varepsilon_{\mathrm{HF}} = t_0 + e_x$. Exact scaled-integer interval arithmetic in `run.py` certifies
$$\varepsilon_{\mathrm{HF}} \in [0.646785272422,\; 0.646785272423] \subset \left(-\infty,\; \frac{6467853}{10000000}\right].$$

---

## 3. Proof of the Lower Bound ($\varepsilon \ge 2451790/10000000$)

### Step 3.1: Translation and Spin-Flip Averaging
Let $\Psi_N$ be a ground state of $H_N$ in the $(N_\uparrow = N_\downarrow = N/2)$ sector. Because $H_N$ commutes with simultaneous translations $U_a \Psi(x_1,\dots,x_N) = \Psi(x_1 - a, \dots, x_N - a)$ ($a \in \Lambda_L$) and with global spin flip $S$, the averaged density matrix
$$\Gamma_N = \frac{1}{2V} \int_{\Lambda_L} \left( U_a |\Psi_N\rangle\langle\Psi_N| U_a^\dagger + S U_a |\Psi_N\rangle\langle\Psi_N| U_a^\dagger S^\dagger \right) da$$
satisfies $\mathrm{Tr}(\Gamma_N H_N) = E_0(N, V)$, is translation-invariant and spin-symmetric, and has a 1-RDM diagonal in the plane-wave basis:
$$\mathrm{Tr}(\Gamma_N c_{k,\sigma}^\dagger c_{k',\sigma'}) = \delta_{k,k'}\delta_{\sigma,\sigma'} n(k), \qquad 0 \le n(k) \le 1, \qquad \frac{2}{V}\sum_k n(k) = n.$$

### Step 3.2: Exact Finite-Box Periodic Lieb–Narnhofer Electrostatic Decomposition
Fix any smearing radius $R > 0$ and take $L > 4R$. Let $\rho_R(x) = \frac{3}{4\pi R^3} \mathbf{1}_{|x| \le R}$ (periodized on $\Lambda_L$), with Fourier coefficients $\hat{\rho}_R(k) = \varphi(|k|R)$ where
$$\varphi(x) = \frac{3(\sin x - x \cos x)}{x^3} = \frac{3}{2} \int_0^1 (1 - u^2) \cos(x u)\, du, \qquad \varphi(0) = 1.$$
Define the smeared periodic potential $f_R = \rho_R * \rho_R * W_{\mathrm{Ew}}$ on $\Lambda_L$, and the free-space short-range remainder
$$h_R^{\mathrm{free}}(r) = \frac{1}{|r|} - \left(\rho_R * \rho_R * \frac{1}{|\cdot|}\right)(r) \quad (r \in \mathbb{R}^3).$$
By Newton's shell theorem, $h_R^{\mathrm{free}}(r) \ge 0$ everywhere and $h_R^{\mathrm{free}}(r) = 0$ identically for $|r| \ge 2R$. Since $2R < L/2$, $h_R^{\mathrm{free}}$ embeds as a periodic function on $\Lambda_L$ satisfying the exact Poisson equation $-\Delta h_R^{\mathrm{free}} = 4\pi(\delta - \rho_R * \rho_R)$, which is identical to the Poisson equation $-\Delta(W_{\mathrm{Ew}} - f_R) = 4\pi(\delta - V^{-1}) - 4\pi(\rho_R * \rho_R - V^{-1}) = 4\pi(\delta - \rho_R * \rho_R)$. Therefore $(W_{\mathrm{Ew}} - f_R) - h_R^{\mathrm{free}}$ is a periodic harmonic function on $\Lambda_L$, hence a constant $C_L$. Integrating over $\Lambda_L$ (where $\int (W_{\mathrm{Ew}} - f_R) = 0$ and $\int h_R^{\mathrm{free}} = \hat{h}_R^{\mathrm{free}}(0) = \frac{4\pi R^2}{5}$) yields $C_L = -\frac{4\pi R^2}{5V}$, i.e.,
$$W_{\mathrm{Ew}}(x) = f_R(x) + h_R^{\mathrm{free}}(x) - \frac{4\pi R^2}{5V} \qquad \forall x \in \Lambda_L \setminus \{0\}.$$
Taking $x \to 0$ and using $(\rho_R * \rho_R * |\cdot|^{-1})(0) = \frac{6}{5R}$ gives $f_R(0) - \xi_{\mathrm{M}}(L) = \frac{6}{5R} + \frac{4\pi R^2}{5V}$. Substituting into $V_N$ and noting that the $O(1/V)$ terms cancel **identically**:
$$V_N = \frac{1}{2V} \sum_{k \neq 0} \frac{4\pi}{k^2} |\hat{\rho}_R(k)|^2 \rho_k^\dagger \rho_k + \sum_{1 \le i < j \le N} h_R^{\mathrm{free}}(x_i - x_j) - N\left(\frac{3}{5R} + \frac{2\pi n R^2}{5}\right),$$
where $\rho_k = \sum_{j=1}^N e^{-i k \cdot x_j}$. Dropping the nonnegative short-range sum $\sum_{i<j} h_R^{\mathrm{free}} \ge 0$ and substituting $2\pi n / 5 = 3/10$ (at $r_s = 1$) gives, for **every** finite $N, V$ with $L > 4R$:
$$\frac{\mathrm{Tr}(\Gamma_N V_N)}{N} \;\ge\; -\left(\frac{3}{5R} + \frac{3 R^2}{10}\right) + \frac{1}{2NV} \sum_{k \neq 0} \frac{4\pi}{k^2} |\hat{\rho}_R(k)|^2 \mathrm{Tr}(\Gamma_N \rho_k^\dagger \rho_k). \tag{1}$$
(Setting $R = 1$ and dropping the nonnegative Fourier sum recovers the classical Lieb–Narnhofer bound $-9/10$.)

### Step 3.3: Monotone Right-Endpoint Gaussian Resolution
For every $k \neq 0$, the function $t \mapsto e^{-t k^2}$ is strictly decreasing on $[0, \infty)$. Hence for any finite grid $0 = t_0 < t_1 < \dots < t_M$,
$$\frac{4\pi}{k^2} = \int_0^\infty 4\pi e^{-t k^2}\, dt \;\ge\; \sum_{j=1}^M 4\pi (t_j - t_{j-1}) e^{-t_j k^2}. \tag{2}$$
For each fixed $t > 0$, define the smooth periodic kernel $P_{R,t}(x) = (\rho_R * G_t^{\mathrm{per}})(x)$ where $G_t^{\mathrm{per}}(x) = \frac{1}{V}\sum_k e^{ik\cdot x} e^{-t k^2/2} > 0$. Then $P_{R,t}(x) > 0$ everywhere, $\int_{\Lambda_L} P_{R,t}(x)\,dx = 1$, and $\hat{P}_{R,t}(k) = \hat{\rho}_R(k) e^{-t k^2/2}$. Setting $P_z(x) = P_{R,t}(x - z)$ and applying Parseval in $z \in \Lambda_L$:
$$\frac{1}{V^2} \sum_{k \neq 0} |\hat{\rho}_R(k)|^2 e^{-t k^2} \mathrm{Tr}(\Gamma_N \rho_k^\dagger \rho_k) = \frac{1}{V} \int_{\Lambda_L} \mathrm{Tr}\!\left(\Gamma_N (d\Gamma(P_z) - n)^2\right) dz. \tag{3}$$

### Step 3.4: Translation-Invariant Commutator Positivity
Choose $P_- \subset \frac{2\pi}{L}\mathbb{Z}^3$ to be a set of $N/2$ lowest-energy momentum modes (so $|P_-| = N/2$ exactly at every finite $N$, and $P_- \to \{|k| \le k_F\}$ as $L \to \infty$), and $P_+ = (\frac{2\pi}{L}\mathbb{Z}^3) \setminus P_-$. Let $\gamma_0$ be the projection onto $P_-$ (for both spins); then $\mathrm{Tr}(P_z \gamma_0) = \frac{N}{V} \int P_z = n$ identically.

Decompose the Hermitian operator $M = d\Gamma(P_z) - n = R_P + D_P + D_P^\dagger$, where:
- $R_P = d\Gamma(P_{++}) + d\Gamma(P_{--}) - n$ is block-diagonal with respect to $P_\pm$,
- $D_P = d\Gamma(P_{+-}) = \sum_{p \in P_+, k \in P_-, \sigma} (P_z)_{pk} c_{p,\sigma}^\dagger c_{k,\sigma}$,
- $D_P^\dagger = d\Gamma(P_{-+})$.

Let $A = R_P + D_P$ (so $M = A + D_P^\dagger = A^\dagger + D_P$). For any $\delta > 0$, let $Z = A + (1+\delta) D_P^\dagger$. Expanding the exact algebraic identity $(1+\delta) M^2 - Z^\dagger Z = \delta A^\dagger A - \delta(1+\delta) D_P D_P^\dagger$ and dropping $Z^\dagger Z \ge 0$ gives
$$M^2 \;\ge\; \frac{\delta}{1+\delta} A^\dagger A - \delta D_P D_P^\dagger.$$
Moreover, $A^\dagger A = A A^\dagger + [A^\dagger, A] \ge [D_P^\dagger, D_P] + [R_P, D_P] + [D_P^\dagger, R_P]$. Taking $\mathrm{Tr}(\Gamma_N \,\cdot\,)$:

1. **Exact vanishing of the cross commutator:** Since $[R_P, D_P] = d\Gamma([P_{++} + P_{--}, P_{+-}])$ is a strictly off-diagonal 1-body operator mapping $P_-$ to $P_+$ (every term $c_{p,\sigma}^\dagger c_{k,\sigma}$ has $p \neq k$), translation invariance of $\Gamma_N$ gives
   $$\mathrm{Tr}(\Gamma_N [R_P, D_P]) = 0, \qquad \mathrm{Tr}(\Gamma_N [D_P^\dagger, R_P]) = 0.$$
2. **Exact 1-body evaluation of $[D_P^\dagger, D_P]$:** Since $[D_P^\dagger, D_P] = d\Gamma([P_{-+}, P_{+-}])$ is a 1-body operator,
   $$\mathrm{Tr}(\Gamma_N [D_P^\dagger, D_P]) = \frac{2}{V^2} \sum_{k \in P_-,\, p \in P_+} |\hat{P}_{R,t}(p - k)|^2 \bigl(1 - (1 - n(k)) - n(p)\bigr).$$
   Let $f = \frac{2}{N} \sum_{p \in P_+} n(p) = \frac{2}{N} \sum_{k \in P_-} (1 - n(k)) \in [0, 1]$ be the excitation fraction. Passing to the thermodynamic limit $L \to \infty$ (with fixed finite $M$ in (2)):
   - $\frac{2}{V^2} \sum_{k \in P_-, p \in P_+} |\hat{P}_{R,t}(p-k)|^2 \to C_{R,t} = n \int \frac{d^3q}{(2\pi)^3} e^{-t q^2} \varphi(q R)^2 S_{\mathrm{HF}}(q)$, where $S_{\mathrm{HF}}(q) = \frac{3}{4}\frac{q}{k_F} - \frac{1}{16}\left(\frac{q}{k_F}\right)^3$ for $q \le 2k_F$ and $1$ for $q > 2k_F$.
   - Writing $F_{R,t}(r) = \int_{|k| \le k_F} \frac{d^3k}{(2\pi)^3} e^{-t|k-r|^2} \varphi(|k-r|R)^2$ and $L_2^2(R,t) = \int \frac{d^3q}{(2\pi)^3} e^{-t q^2} \varphi(q R)^2$, we have $w_{\mathrm{in}}(r) = L_2^2(R,t) - F_{R,t}(r)$ for $r \le k_F$ and $w_{\mathrm{out}}(r) = F_{R,t}(r)$ for $r \ge k_F$. Hence
     $$\liminf_{L \to \infty} \mathrm{Tr}(\Gamma_N [D_P^\dagger, D_P]) \;\ge\; C_{R,t} - f n \left( \sup_{r \in [0, k_F]} w_{\mathrm{in}}(r) + \sup_{r \in [k_F, \infty)} w_{\mathrm{out}}(r) \right) =: A_{R,t}(f). \tag{4}$$
3. **1-sided 2-shell Fermi-ball bound on $\mathrm{Tr}(\Gamma_N D_P D_P^\dagger)$:**
   Introduce the Hilbert–Schmidt seminorm $\| X \|_{\Gamma_N} = \sqrt{\mathrm{Tr}(\Gamma_N X^\dagger X)}$, and write the field operators $\varphi_{-,\sigma}(x) = V^{-1/2}\sum_{k \in P_-} e^{ik\cdot x} c_{k,\sigma}$ and $\varphi_{+,\sigma}(x) = V^{-1/2}\sum_{p \in P_+} e^{ip\cdot x} c_{p,\sigma}$, so that
   $$D_P^\dagger = \sum_{\sigma \in \{\uparrow,\downarrow\}} \int_{\Lambda_L} P_z(x)\, \varphi_{-,\sigma}^\dagger(x) \varphi_{+,\sigma}(x)\, dx.$$
   Choose any shell volume parameter $v_1 > 0$ and partition $P_+ = S_1 \cup S_2$, where $S_1 = \{ p \in P_+ : |p| \le k_1 \}$ has relative volume $2|S_1|/N \to v_1$ (i.e. $k_1 = k_F (1 + v_1)^{1/3}$) and $S_2 = P_+ \setminus S_1$. Let $f_1 = \frac{2}{N}\sum_{p \in S_1} n(p) \in [0, v_1]$ and $f_2 = \frac{2}{N}\sum_{p \in S_2} n(p)$, so $f_1 + f_2 = f$. Split $D_P^\dagger = D_{P,1}^\dagger + D_{P,2}^\dagger$ accordingly:
   - **On $S_1$:** Since $P_-$ and $S_1$ are disjoint, $\varphi_{-,\sigma}^\dagger(x)$ and $\varphi_{1,\sigma}(x)$ anticommute identically: $\varphi_{-,\sigma}^\dagger(x)\varphi_{1,\sigma}(x) = -\varphi_{1,\sigma}(x)\varphi_{-,\sigma}^\dagger(x)$. Because $\{\varphi_{1,\sigma}(x), \varphi_{1,\sigma}^\dagger(x)\} = |S_1|/V \to v_1 n/2$, we have $\|\varphi_{1,\sigma}(x)\|_{\mathrm{op}} = \sqrt{|S_1|/V}$, while by translation invariance $\|\varphi_{-,\sigma}^\dagger(x)\|_{\Gamma_N}^2 = \frac{1}{V}\sum_{k \in P_-}(1 - n(k)) = f n / 2$. By Minkowski's inequality and $\int P_z(x)\,dx = 1$:
     $$\| D_{P,1}^\dagger \|_{\Gamma_N} \;\le\; 2 \sqrt{\frac{v_1 n}{2}} \sqrt{\frac{f n}{2}} = n \sqrt{v_1 f} \qquad (\text{as } L \to \infty).$$
     (Alternatively, without anticommuting, $\|\varphi_{-,\sigma}^\dagger(x)\|_{\mathrm{op}} = \sqrt{n/2}$ gives $\|D_P^\dagger\|_{\Gamma_N} \le n\sqrt{f}$.)
   - **On $S_2$:** Using $\|\varphi_{-,\sigma}^\dagger(x)\|_{\mathrm{op}} = \sqrt{n/2}$ and $\|\varphi_{2,\sigma}(x)\|_{\Gamma_N}^2 = f_2 n / 2$:
     $$\| D_{P,2}^\dagger \|_{\Gamma_N} \;\le\; 2 \sqrt{\frac{n}{2}} \sqrt{\frac{f_2 n}{2}} = n \sqrt{f_2}.$$
   Therefore $\limsup_{L\to\infty} \mathrm{Tr}(\Gamma_N D_P D_P^\dagger) \le (s \, n)^2 =: B$, where $s = \min(\sqrt{f},\; \sqrt{v_1 f} + \sqrt{f_2})$.

Optimizing $\frac{\delta}{1+\delta} A - \delta B$ over $\delta \ge 0$ (achieved at $1+\delta = \sqrt{A/B}$ when $A > B > 0$) yields
$$\liminf_{L \to \infty} \frac{1}{V} \int_{\Lambda_L} \mathrm{Tr}(\Gamma_N M^2)\, dz \;\ge\; \bigl(\sqrt{\max(A_{R,t}(f), 0)} - \sqrt{B}\bigr)_+^2. \tag{5}$$

### Step 3.5: Exact Kinetic-Energy Excess Constraints
By the rearrangement inequality on $0 \le n(k) \le 1$, any momentum distribution with excitation fraction $f = f_1 + f_2$ ($0 \le f_1 \le v_1$) has kinetic energy excess $t_{\mathrm{ex}} = \frac{\mathrm{Tr}(\Gamma_N T_N)}{N} - t_0$ satisfying:
1. Total minimum excess:
   $$t_{\mathrm{ex}} \;\ge\; t_{\mathrm{ex}}^{\min}(f) := t_0 \left( (1 + f)^{5/3} + (1 - f)^{5/3} - 2 \right),$$
   which is strictly increasing on $f \in [0, 1]$.
2. Two-shell excess (holes placed in the outermost shell of $B_{k_F}$, $f_1$ particles in $[k_F, k_F(1+f_1)^{1/3}]$, and $f_2$ particles in $[k_1, k_F(1+v_1+f_2)^{1/3}]$):
   $$t_{\mathrm{ex}} \;\ge\; g(f_2; f, v_1) := t_h(f) + t_p(0, f - f_2) + t_p(v_1, f_2),$$
   where $t_h(f) = \frac{k_F^2}{2} f - t_0(1 - (1-f)^{5/3})$ and $t_p(v_0, \Delta) = t_0((1+v_0+\Delta)^{5/3} - (1+v_0)^{5/3}) - \frac{k_F^2}{2}\Delta$.
   On any rectangle $(f, t_{\mathrm{ex}}) \in [f_a, f_b] \times [t_a, t_b]$, we have $g(f_2; f, v_1) \ge t_h(f_a) + t_p(0, \max(0, f_a - f_2)) + t_p(v_1, f_2) =: g_{\mathrm{lb}}(f_2)$. Because $g_{\mathrm{lb}}(f_2)$ is strictly increasing on $f_2 \in [\max(0, f_a - v_1), f_b]$, any $f_2^* \in [\max(0, f_a - v_1), f_b]$ with $g_{\mathrm{lb}}(f_2^*) > t_b$ is a certified upper bound $f_2 \le f_2^*$ valid on the entire box.

### Step 3.6: Exact Closed-Form and Compact-Interval Certification in `run.py`
Every integral appearing in (4) is evaluated with **zero infinite-tail truncation** and **zero floating-point operations**:
- **Closed form of $L_2^2(R, t)$:** Passing to position space via the compact ball autocorrelation $(\rho_R * \rho_R)(r) = \frac{3}{4\pi R^3}(1 - \frac{3r}{4R} + \frac{r^3}{16 R^3})\mathbf{1}_{r \le 2R}$ yields the exact identity (with $a = R/\sqrt{t}$):
  $$L_2^2(R, t) = \frac{3}{R^3 \pi^{3/2}} \left[ \frac{\sqrt{\pi}}{4}\mathrm{erf}(a) - \frac{3}{4a} + \frac{1}{2a^3} + e^{-a^2}\!\left(\frac{1}{4a} - \frac{1}{2a^3}\right) \right],$$
  evaluated via exact alternating series for $a < 1/2$ and exact alternating $\mathrm{erf}$ ($a \le 5$) / Mills-ratio bracketing ($a > 5$).
- **$C_{R, t}$ on the compact interval $[0, 2k_F]$:** Since $S_{\mathrm{HF}}(q) = 1$ for $q \ge 2k_F$,
  $$C_{R, t} = n \left( L_2^2(R, t) - \int_0^{2k_F} \frac{q^2 dq}{2\pi^2} e^{-t q^2} \varphi(q R)^2 (1 - S_{\mathrm{HF}}(q)) \right).$$
  On each $q$-bin, $\varphi(x)$ is enclosed via its exact midpoint value plus the global Lipschitz bound $|\varphi'(x)| = \left|-\frac{3}{2}\int_0^1 u(1-u^2)\sin(xu)\,du\right| \le \frac{3}{8}$.
- **Global bounds on $w_{\mathrm{in}}$ and $w_{\mathrm{out}}$:** Expressing $F_{R,t}(r) = \int_0^\infty \frac{q^2 dq}{2\pi^2} e^{-t q^2} \varphi(q R)^2 \phi(r, q)$ where $\phi(r, q) \in [0, 1]$ is the exact spherical-cap fraction of $\partial B_q(r)$ inside $B_{k_F}$:
  - For $r \in [0, k_F]$, $\phi(r, q)$ is nonincreasing in $q$ and unimodal in $r$ (minimum at endpoints), giving an exact certified lower bound on $\inf_{r \in [0, k_F]} F_{R,t}(r)$ over $r$-bins covering $[0, k_F]$.
  - For $r \in [k_F, 4k_F]$, $\phi(r, q) \le \min\!\left(\frac{1}{2}(1 - \sqrt{1 - (k_F/r)^2}),\; \frac{k_F^2 - (r-q)^2}{4rq}\right)_+$ gives an exact certified upper bound over $(r, q)$-bins.
  - For all $r \ge 4k_F$, every $k \in B_{k_F}$ has $|k - r| \ge 3k_F$, and using $|\varphi(x)|^2 \le 9(1+x^2)/x^6$ gives the analytical upper bound $F_{R,t}(r) \le \frac{n}{2} e^{-9 t k_F^2} \frac{9(1 + (3k_F R)^2)}{(3k_F R)^6}$.
- **Global minimization over all $(f, t_{\mathrm{ex}})$:**
  1. For $t_{\mathrm{ex}} \ge t_{\mathrm{cut}} = 43/1000$, Lieb–Narnhofer ($R = 1$) immediately gives $\varepsilon \ge t_0 + 43/1000 - 9/10 > 0.24795 > 0.2451790$.
  2. `run.py` certifies $t_{\mathrm{ex}}^{\min}(19/100) > 43/1000$, so every state with $t_{\mathrm{ex}} \le 43/1000$ has $f \le 19/100$.
  3. An adaptive best-first 2D branch-and-bound over $[0, 19/100] \times [t_{\mathrm{ex}}^{\min}(f), 43/1000]$ (using 6 exact rational radii $R \in \{\frac{19}{25}, \frac{21}{25}, \frac{9}{10}, \frac{93}{100}, \frac{24}{25}, 1\}$ and $M = 110$ exact rational $t_j$ points) exhaustively certifies $\varepsilon \ge 0.2451790019\ldots > \frac{2451790}{10000000}$ across all 982 evaluated cells (472 adaptive splits).

---

## 4. Verification & Reproducibility

Run with Python 3.12 (stdlib only, no third-party dependencies):
```bash
python3 -I run.py
```
Expected runtime: ~26 seconds on 1 CPU core, < 50 MB RAM, deterministic output ending with:
```json
{"interval": ["2451790/10000000", "6467853/10000000"]}
```
