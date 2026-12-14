# Certified Exclusion of Attracting Periodic Orbits up to Period 33 for the Classical Hénon Map

## Result

For the classical Hénon map

$$H(x, y) = \left(1 + y - \frac{7}{5} x^2,\; \frac{3}{10} x\right)$$

and Hénon's trapping quadrilateral $Q = \operatorname{conv}\{(-1.33, 0.42), (1.32, 0.133), (1.245, -0.14), (-1.06, -0.5)\}$, we prove rigorously that **$Q$ contains no attracting periodic orbit (sink) of least period $p \le 33$**, certifying

$$\theta = \frac{1}{p^*} \in \left[0,\; \frac{1}{34}\right].$$

This improves on the published rigorous bounds $p \le 28$ (Galias & Tucker 2015) and $p \le 30$ (Galias 2001), as well as the unrefereed period-31 claim (2026), and exceeds the problem's progress target ($N \ge 32$).

## Method

### 1. Scalar Recurrence and Bounding Box of $Q$

By convexity of $Q$, every point $(x, y) \in Q$ satisfies $x \in [-133/100,\, 132/100]$ (verified for all four vertices in exact `fractions.Fraction` arithmetic). Since $H(Q) \subset Q$, any periodic orbit $\{z_0, \dots, z_{p-1}\} \subset Q$ with $z_k = (x_k, y_k)$ satisfies $y_k = \frac{3}{10} x_{k-1}$ and the cyclic scalar recurrence

$$x_{k+1} = 1 + \frac{3}{10} x_{k-1} - \frac{7}{5} x_k^2 \qquad (k \in \mathbb{Z}/p\mathbb{Z}), \qquad x_k \in \left[-\frac{133}{100},\, \frac{132}{100}\right].$$

We certify the stronger statement that **no** periodic solution in $[-133/100, 132/100]^p$ of period $p \le 33$ is a sink.

### 2. Divisibility Reduction to $p \in \{17, \dots, 33\}$

If $z \in Q$ is an attracting periodic orbit of least period $d \in \{1, \dots, 33\}$, then $\rho(DH^d(z)) < 1$. Setting $m = \lfloor 33 / d \rfloor \ge 1$ and $p = m d$, we have $p \in \{17, \dots, 33\}$ (verified exhaustively for all $d = 1, \dots, 33$ in `run.py`), $H^p(z) = z$, and $\rho(DH^p(z)) = \rho(DH^d(z))^m < 1$. Therefore, excluding sinks among **all** fixed points of $H^p$ (both primitive and non-primitive!) for every $p \in \{17, \dots, 33\}$ rigorously excludes all sinks of least period $1 \le d \le 33$.

### 3. Schur–Cohn Trace Criterion

For any fixed point $z_0$ of $H^p$, the Jacobian is

$$DH^p(z_0) = \prod_{k=0}^{p-1} \begin{pmatrix} -\frac{14}{5} x_k & 1 \\ \frac{3}{10} & 0 \end{pmatrix}, \qquad D := \det DH^p(z_0) = \left(-\frac{3}{10}\right)^p \in (-1, 1).$$

Its characteristic polynomial is $\lambda^2 - T\lambda + D = 0$ with $T = \operatorname{tr}(DH^p(z_0))$. If both eigenvalues satisfy $|\lambda_1|, |\lambda_2| < 1$, then $(1 - \lambda_1)(1 - \lambda_2) = 1 - T + D > 0$ and $(1 + \lambda_1)(1 + \lambda_2) = 1 + T + D > 0$ (both when $\lambda_1, \lambda_2 \in \mathbb{R}$ and when $\lambda_2 = \bar{\lambda}_1 \in \mathbb{C}$), hence $|T| < 1 + D$. Contrapositively, certifying

$$|\operatorname{tr}(DH^p(z_0))| > 1 + \left(-\frac{3}{10}\right)^p$$

rigorously proves $\rho(DH^p(z_0)) \ge 1$, so the orbit is **not a sink**.

### 4. Sign-Word Necklace Completeness, $L = 17$ Automaton, and Cyclic Interval Contraction

Assign each coordinate $x_k$ its sign $s_k \in \{-1, +1\}$ (with $x_k \in [0, X_{\max}]$ for $s_k = +1$ and $x_k \in [X_{\min}, 0]$ for $s_k = -1$, so $x_k = 0$ is covered by both signs). Since both the cyclic recurrence and $\operatorname{tr}(DH^p)$ are invariant under cyclic shifts, every orbit can be rotated so that its binary sign word is a **binary necklace** (lexicographically minimal among all $p$ rotations; **including non-primitive necklaces**, since $\{x \le 0, x \ge 0\}$ is not assumed to be a generating partition).

1. **`build_L_automaton(17)`:** Constructs the complete set of allowed length-17 sign words by iteratively applying three outward-rounded interval projections of the Hénon recurrence:
   - forward: $x_{k+1} = 1 + b x_{k-1} - a x_k^2$,
   - backward: $x_{k-1} = (x_{k+1} + a x_k^2 - 1)/b$,
   - inverse square root: $x_k = s_k \sqrt{(1 + b x_{k-1} - x_{k+1})/a}$.
   Every allowed length-17 word retains an outward-rounded enclosure `[mid_lo, mid_hi]` for its center coordinate $x_8$.
2. **`gen_all_necklaces()`:** Uses the Fredricksen–Kessler–Maiorana (FKM) algorithm pruned by the prefix/window tables of the $L = 17$ automaton to emit **every** binary necklace (primitive and non-primitive) of length $p$ whose every cyclic length-17 window is allowed. `verify_fkm_against_bruteforce()` independently verifies exact equality against brute-force $2^p$ enumeration for all $p = 1, \dots, 12$ on every run.
3. **`certify_no_sink_period()`:** Initializes each coordinate $x_k$ from the $L = 17$ window centered at $k$, applies outward-rounded cyclic interval contraction (inverse square root + forward projection), and tests the interval Schur–Cohn trace criterion on narrow boxes (`max_width < 0.08`). Any surviving box is bisected along its widest coordinate at the exact floating-point midpoint (zero gaps between children) until the stack empties.

## Error Analysis and Exactness

- **Exact rational constants:** `A_LO < 7/5 < A_HI`, `B_LO < 3/10 < B_HI`, `TWO_A_LO < 14/5 < TWO_A_HI`, `INV_A_LO < 5/7 < INV_A_HI`, `INV_B_LO < 10/3 < INV_B_HI`, `X_MIN_Q <= -133/100`, `X_MAX_Q >= 132/100`, and `thresh_hi >= 1 + (-3/10)^p` are all asserted in exact `fractions.Fraction` arithmetic.
- **Zero `libm` trust:** `iv_sqrt_verified(rlo, rhi)` computes candidate bounds `slo, shi` and verifies at runtime that `slo^2 * (1 + 2^-50) + 1e-290 <= max(0, rlo)` (for `slo > 0`) and `shi^2 * (1 - 2^-50) - 1e-290 >= max(0, rhi)`, certifying $0 \le s_{\mathrm{lo}} \le \sqrt{a} \le \sqrt{b} \le s_{\mathrm{hi}}$ purely from IEEE-754 multiplication.
- **Outward IEEE-754 rounding:** Every elementary and compound operation is padded outward by `EPS16 = 16 * 2^-53` times the sum of absolute values of its inputs/terms (preventing cancellation-induced under-padding) plus `SUBNORM = 1e-290` against underflow/subnormals. Strict `np.isfinite` checks are enforced before every emptiness prune and every trace certification.
- **Self-contained and compact:** `run.py` is ~12 KB with zero embedded precomputed data, uses only Python 3.12 stdlib + NumPy, runs deterministically on 1 CPU in ~2.5–3 minutes using < 150 MB RAM.
