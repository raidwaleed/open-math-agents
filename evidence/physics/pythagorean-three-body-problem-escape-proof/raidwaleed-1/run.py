#!/usr/bin/env python3
"""Computer-assisted proof of permanent escape and global absence of collisions
for Burrau's Pythagorean three-body problem (m1=3, m2=4, m3=5, G=1, zero initial
velocities, q1(0)=(1,3), q2(0)=(-2,-1), q3(0)=(1,-1)).

Proves chi = 1 (interval ["1", "1"]) by:
1. Rigorous validated integration from exact t = 0 to T > 63 using:
   - Jacobi coordinates (exact center-of-mass reduction to 8D phase space),
   - Levi-Civita regularization (r = u^2, dt = |u|^2 ds) with dynamic pair
     switching via exact mean-value coordinate maps,
   - Exact 128-bit outward-rounded dyadic integer interval arithmetic for
     degree-22 midpoint Taylor polynomials, Lohner QR parallelepiped frames,
     rigorous Neumann inverse enclosures, pair switches, and the final escape
     criterion,
   - Rounding-mode-independent IEEE-754 binary64 midpoint-radius intervals for
     a priori box enclosures (Proving existence + strictly positive pairwise
     distances on every step), Lagrange remainders, and degree-6 flow-map
     variational Taylor enclosures with verified variational a priori boxes.
2. Verification at t = T (in exact 128-bit dyadic interval arithmetic) of a
   self-contained Escape and Non-Collision Theorem (proved in README.md) that
   certifies for all t >= T:
   - |q1(t) - (4 q2(t) + 5 q3(t))/9| >= rho(T) + v_min * (t - T) -> +infinity,
   - |q2(t) - q3(t)| <= 20 / c < r_max,
   - |q2(t) - q3(t)| >= 9 L_min^2 / 800 > 0, and |q1 - q2|, |q1 - q3| >= u0 > 0.
"""
import json
import math
from fractions import Fraction
import numpy as np

# Problem constants (exact integers)
MASSES = (3, 4, 5)
M_TOT = 12

# High-precision dyadic fixed-point precision: intervals [lo * 2^-B, hi * 2^-B]
B = 128
ONE = 1 << B
MASK = ONE - 1

# Rounding-mode-independent IEEE-754 binary64 error-bound constants:
# Under ANY IEEE-754 rounding mode (RN, RU, RD, RZ), unit roundoff u = 2^-52
# and underflow unit eta0 = 2^-1074 satisfy |fl(a op b) - (a op b)| <= u|r| + eta0.
PHI = 2.0 ** -50        # 4 * u
UP = 1.0 + 2.0 ** -44   # 1 + 256 * u (beats <= 60 sequential ops on radii)
ETA = 2.0 ** -1000      # >> 2^-1074


# ============================================================================
# Part 1: Exact B-bit dyadic integer interval arithmetic (zero float trust)
# ============================================================================

def iv_from_rat(p: int, q: int):
    """Exact outward enclosure of rational p/q (q > 0) in B-bit dyadic ints."""
    return ((p << B) // q, ((p << B) + q - 1) // q)


def iv_from_int(n: int):
    v = n << B
    return (v, v)


def iv_add(x, y):
    return (x[0] + y[0], x[1] + y[1])


def iv_sub(x, y):
    return (x[0] - y[1], x[1] - y[0])


def iv_neg(x):
    return (-x[1], -x[0])


def iv_scale_int(x, k: int):
    if k >= 0:
        return (x[0] * k, x[1] * k)
    return (x[1] * k, x[0] * k)


def iv_div_pos_int(x, q: int):
    return (x[0] // q, (x[1] + q - 1) // q)


def _mul_raw(x, y):
    """Exact unshifted product bounds of two B-bit dyadic intervals (scale 2^(2B))."""
    a, b = x
    c, d = y
    if a >= 0:
        if c >= 0:
            return (a * c, b * d)
        if d <= 0:
            return (b * c, a * d)
        return (b * c, b * d)
    if b <= 0:
        if c >= 0:
            return (a * d, b * c)
        if d <= 0:
            return (b * d, a * c)
        return (a * d, a * c)
    if c >= 0:
        return (a * d, b * d)
    if d <= 0:
        return (b * c, a * c)
    return (min(a * d, b * c), max(a * c, b * d))


def iv_mul(x, y):
    p0, p1 = _mul_raw(x, y)
    return (p0 >> B, (p1 + MASK) >> B)


def iv_sq(x):
    a, b = x
    if a >= 0:
        return ((a * a) >> B, (b * b + MASK) >> B)
    if b <= 0:
        return ((b * b) >> B, (a * a + MASK) >> B)
    m = -a if -a > b else b
    return (0, (m * m + MASK) >> B)


def iv_div(x, y):
    a, b = x
    c, d = y
    if d < 0:
        a, b, c, d = -b, -a, -d, -c
    if c <= 0:
        raise ValueError("Interval division by interval containing 0")
    aB = a << B
    bB = b << B
    if a >= 0:
        return (aB // d, (bB + c - 1) // c)
    if b <= 0:
        return (aB // c, (bB + d - 1) // d)
    return (aB // c, (bB + c - 1) // c)


def iv_sqrt(x):
    a, b = x
    if a < 0:
        raise ValueError("Interval sqrt of negative interval")
    lo = math.isqrt(a << B)
    bB = b << B
    s = math.isqrt(bB)
    hi = s if s * s == bB else s + 1
    return (lo, hi)


def iv_mid(x):
    return (x[0] + x[1]) >> 1


def iv_abs_max(x):
    return max(-x[0], x[1])


def _dyadic_to_float_down(n: int) -> float:
    """Exact bit-level downward conversion of n * 2^-B to IEEE-754 float64."""
    if n == 0:
        return 0.0
    neg = n < 0
    m = -n if neg else n
    bl = m.bit_length()
    if bl <= 53:
        f = math.ldexp(float(m), -B)
        return -f if neg else f
    shift = bl - 53
    top = m >> shift
    rem = m & ((1 << shift) - 1)
    if neg and rem != 0:
        top += 1
    f = math.ldexp(float(top), shift - B)
    return -f if neg else f


def _dyadic_to_float_up(n: int) -> float:
    return -_dyadic_to_float_down(-n)


def _float_to_dyadic_lo(x: float) -> int:
    """Exact floor(x * 2^B) for any finite binary64 float x."""
    if x == 0.0:
        return 0
    m, e = math.frexp(x)
    mi = int(math.ldexp(m, 53))
    shift = e - 53 + B
    if shift >= 0:
        return mi << shift
    return mi >> (-shift)


def _float_to_dyadic_hi(x: float) -> int:
    """Exact ceil(x * 2^B) for any finite binary64 float x."""
    if x == 0.0:
        return 0
    m, e = math.frexp(x)
    mi = int(math.ldexp(m, 53))
    shift = e - 53 + B
    if shift >= 0:
        return mi << shift
    s = -shift
    return (mi + ((1 << s) - 1)) >> s


def float_to_dyadic_iv(lo_f: float, hi_f: float):
    if not (math.isfinite(lo_f) and math.isfinite(hi_f) and lo_f <= hi_f):
        raise ValueError(f"Invalid float interval [{lo_f}, {hi_f}]")
    return (_float_to_dyadic_lo(lo_f), _float_to_dyadic_hi(hi_f))


# Exact total energy E = -769 / 60
E_IV = iv_from_rat(-769, 60)


def jacobi_params(pair):
    a, b = pair
    c = 3 - a - b
    ma, mb, mc = MASSES[a], MASSES[b], MASSES[c]
    Mab = ma + mb
    return a, b, c, ma, mb, mc, Mab


# ============================================================================
# Part 2: Exact B-bit interval Taylor arithmetic for midpoint T_N(m; h)
# ============================================================================

def poly_mul_iv(A, B_p, k):
    lo = 0
    hi = 0
    for j in range(k + 1):
        p0, p1 = _mul_raw(A[j], B_p[k - j])
        lo += p0
        hi += p1
    return (lo >> B, (hi + MASK) >> B)


def poly_sq_iv(A, k):
    lo = 0
    hi = 0
    half = (k + 1) // 2
    for j in range(half):
        p0, p1 = _mul_raw(A[j], A[k - j])
        lo += p0
        hi += p1
    lo <<= 1
    hi <<= 1
    if k % 2 == 0:
        a, b = A[half]
        if a >= 0:
            lo += a * a
            hi += b * b
        elif b <= 0:
            lo += b * b
            hi += a * a
        else:
            m = -a if -a > b else b
            hi += m * m
    return (lo >> B, (hi + MASK) >> B)


def poly_pow_step_iv(S, P, k, alpha_sign):
    """Degree-k Taylor coefficient of S^(-1/2) (alpha_sign=-1) or S^(-3/2) (+1)."""
    if k == 0:
        inv_r = iv_div((ONE, ONE), iv_sqrt(S[0]))
        return inv_r if alpha_sign < 0 else iv_div(inv_r, S[0])
    lo = 0
    hi = 0
    two_k = 2 * k
    for j in range(1, k + 1):
        coef = two_k + alpha_sign * j
        p0, p1 = _mul_raw(S[j], P[k - j])
        lo += coef * p0
        hi += coef * p1
    n_lo = -hi
    n_hi = -lo
    d_lo = two_k * S[0][0]
    d_hi = two_k * S[0][1]
    if d_lo <= 0:
        raise ValueError("S[0] <= 0 in poly_pow_step_iv")
    r_lo = (n_lo // d_hi) if n_lo >= 0 else (n_lo // d_lo)
    r_hi = ((n_hi + d_lo - 1) // d_lo) if n_hi >= 0 else ((n_hi + d_hi - 1) // d_hi)
    return (r_lo, r_hi)


def taylor_lc_iv(state_iv, pair, order):
    """Compute exact B-bit dyadic interval Taylor series of Levi-Civita ODE + dt."""
    a, b, c, ma, mb, mc, Mab = jacobi_params(pair)
    inv_2muab_num, inv_2muab_den = Mab, 2 * ma * mb
    half_muc_num, half_muc_den = mc * Mab, 2 * M_TOT

    Z0 = (0, 0)
    u1 = [Z0] * (order + 1); u2 = [Z0] * (order + 1)
    w1 = [Z0] * (order + 1); w2 = [Z0] * (order + 1)
    R1 = [Z0] * (order + 1); R2 = [Z0] * (order + 1)
    V1 = [Z0] * (order + 1); V2 = [Z0] * (order + 1)
    dt_c = [Z0] * (order + 1)
    u1[0], u2[0], w1[0], w2[0], R1[0], R2[0], V1[0], V2[0] = state_iv

    r1 = [Z0] * order; r2 = [Z0] * order; u2n = [Z0] * order
    rac1 = [Z0] * order; rac2 = [Z0] * order
    rbc1 = [Z0] * order; rbc2 = [Z0] * order
    Sac = [Z0] * order; Sbc = [Z0] * order
    Pac = [Z0] * order; Pbc = [Z0] * order
    Qac = [Z0] * order; Qbc = [Z0] * order
    V2n = [Z0] * order; h_half = [Z0] * order
    ap1 = [Z0] * order; ap2 = [Z0] * order
    ddR1 = [Z0] * order; ddR2 = [Z0] * order
    z1 = [Z0] * order; z2 = [Z0] * order

    for k in range(order):
        u1sq = poly_sq_iv(u1, k)
        u2sq = poly_sq_iv(u2, k)
        r1[k] = iv_sub(u1sq, u2sq)
        r2[k] = iv_scale_int(poly_mul_iv(u1, u2, k), 2)
        u2n[k] = iv_add(u1sq, u2sq)

        rac1[k] = iv_add(R1[k], iv_div_pos_int(iv_scale_int(r1[k], mb), Mab))
        rac2[k] = iv_add(R2[k], iv_div_pos_int(iv_scale_int(r2[k], mb), Mab))
        rbc1[k] = iv_sub(R1[k], iv_div_pos_int(iv_scale_int(r1[k], ma), Mab))
        rbc2[k] = iv_sub(R2[k], iv_div_pos_int(iv_scale_int(r2[k], ma), Mab))

        Sac[k] = iv_add(poly_sq_iv(rac1, k), poly_sq_iv(rac2, k))
        Sbc[k] = iv_add(poly_sq_iv(rbc1, k), poly_sq_iv(rbc2, k))
        Pac[k] = poly_pow_step_iv(Sac, Pac, k, -1)
        Pbc[k] = poly_pow_step_iv(Sbc, Pbc, k, -1)
        Qac[k] = poly_pow_step_iv(Sac, Qac, k, +1)
        Qbc[k] = poly_pow_step_iv(Sbc, Qbc, k, +1)

        V2n[k] = iv_add(poly_sq_iv(V1, k), poly_sq_iv(V2, k))
        term_v = iv_div_pos_int(iv_scale_int(V2n[k], half_muc_num), half_muc_den)
        num = iv_sub(E_IV if k == 0 else Z0, term_v)
        num = iv_add(num, iv_scale_int(Pac[k], ma * mc))
        num = iv_add(num, iv_scale_int(Pbc[k], mb * mc))
        h_half[k] = iv_div_pos_int(iv_scale_int(num, inv_2muab_num), inv_2muab_den)

        fac1 = poly_mul_iv(rac1, Qac, k); fac2 = poly_mul_iv(rac2, Qac, k)
        fbc1 = poly_mul_iv(rbc1, Qbc, k); fbc2 = poly_mul_iv(rbc2, Qbc, k)

        ap1[k] = iv_scale_int(iv_sub(fbc1, fac1), mc)
        ap2[k] = iv_scale_int(iv_sub(fbc2, fac2), mc)
        ddR1[k] = iv_neg(iv_div_pos_int(iv_scale_int(iv_add(iv_scale_int(fac1, ma), iv_scale_int(fbc1, mb)), M_TOT), Mab))
        ddR2[k] = iv_neg(iv_div_pos_int(iv_scale_int(iv_add(iv_scale_int(fac2, ma), iv_scale_int(fbc2, mb)), M_TOT), Mab))

        z1[k] = poly_mul_iv(u2n, u1, k)
        z2[k] = iv_neg(poly_mul_iv(u2n, u2, k))

        kp1 = k + 1
        u1[kp1] = iv_div_pos_int(w1[k], kp1)
        u2[kp1] = iv_div_pos_int(w2[k], kp1)

        t1 = iv_div_pos_int(iv_sub(poly_mul_iv(z1, ap1, k), poly_mul_iv(z2, ap2, k)), 2)
        t2 = iv_div_pos_int(iv_add(poly_mul_iv(z1, ap2, k), poly_mul_iv(z2, ap1, k)), 2)
        w1[kp1] = iv_div_pos_int(iv_add(poly_mul_iv(h_half, u1, k), t1), kp1)
        w2[kp1] = iv_div_pos_int(iv_add(poly_mul_iv(h_half, u2, k), t2), kp1)

        R1[kp1] = iv_div_pos_int(poly_mul_iv(u2n, V1, k), kp1)
        R2[kp1] = iv_div_pos_int(poly_mul_iv(u2n, V2, k), kp1)
        V1[kp1] = iv_div_pos_int(poly_mul_iv(u2n, ddR1, k), kp1)
        V2[kp1] = iv_div_pos_int(poly_mul_iv(u2n, ddR2, k), kp1)
        dt_c[kp1] = iv_div_pos_int(u2n[k], kp1)

    return (u1, u2, w1, w2, R1, R2, V1, V2, dt_c)


def eval_poly_iv(coeffs, h_iv):
    acc = coeffs[-1]
    for k in range(len(coeffs) - 2, -1, -1):
        acc = iv_add(iv_mul(acc, h_iv), coeffs[k])
    return acc


# ============================================================================
# Part 3: Rounding-mode-independent float64 midpoint-radius interval arithmetic
# ============================================================================

def mr_from_lohi(lo: float, hi: float):
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError(f"Invalid bounds [{lo}, {hi}]")
    m = 0.5 * (lo + hi)
    r = (0.5 * (hi - lo) + abs(m) * PHI) * UP + ETA
    return (m, r)


def mr_to_lohi(x):
    m, r = x
    d = r * UP + (abs(m) * PHI + ETA)
    return (m - d, m + d)


def mr_rat(p: int, q: int):
    m = p / q
    return (m, abs(m) * PHI + ETA)


def mr_add(a, b):
    m = a[0] + b[0]
    return (m, (a[1] + b[1] + abs(m) * PHI) * UP + ETA)


def mr_sub(a, b):
    m = a[0] - b[0]
    return (m, (a[1] + b[1] + abs(m) * PHI) * UP + ETA)


def mr_neg(a):
    return (-a[0], a[1])


def mr_scale(a, c: float):
    m = a[0] * c
    return (m, (abs(c) * a[1] + abs(m) * PHI) * UP + ETA)


def mr_mul(a, b):
    m1, r1 = a
    m2, r2 = b
    m = m1 * m2
    return (m, (abs(m1) * r2 + r1 * (abs(m2) + r2) + abs(m) * PHI) * UP + ETA)


def mr_sq(a):
    m1, r1 = a
    m = m1 * m1
    return (m, (r1 * (2.0 * abs(m1) + r1) + m * PHI) * UP + ETA)


def mr_inv(a):
    lo, hi = mr_to_lohi(a)
    if lo <= 0.0 <= hi:
        raise ValueError("mr_inv contains 0")
    r0 = 1.0 / hi
    r1 = 1.0 / lo
    return mr_from_lohi(r0 - (abs(r0) * PHI + ETA), r1 + (abs(r1) * PHI + ETA))


def mr_div(a, b):
    return mr_mul(a, mr_inv(b))


def mr_sqrt(a):
    lo, hi = mr_to_lohi(a)
    if lo < 0.0:
        raise ValueError("mr_sqrt negative")
    s0 = math.sqrt(lo)
    s1 = math.sqrt(hi)
    return mr_from_lohi(max(0.0, s0 - (s0 * PHI + ETA)), s1 + (s1 * PHI + ETA))


E_MR = mr_rat(-769, 60)


def eval_F_py(box_lo, box_hi, pair):
    """Evaluate LC vector field F(B) and pairwise distance lower bounds on box B."""
    a, b, c, ma, mb, mc, Mab = jacobi_params(pair)
    u1, u2, w1, w2, R1, R2, V1, V2 = [mr_from_lohi(box_lo[i], box_hi[i]) for i in range(8)]

    fb = mr_rat(mb, Mab); fa = mr_rat(ma, Mab)
    inv_2muab = mr_rat(Mab, 2 * ma * mb)
    half_muc = mr_rat(mc * Mab, 2 * M_TOT)
    M_over_Mab = mr_rat(M_TOT, Mab)

    u1sq = mr_sq(u1); u2sq = mr_sq(u2)
    r1 = mr_sub(u1sq, u2sq)
    r2 = mr_scale(mr_mul(u1, u2), 2.0)
    u2n = mr_add(u1sq, u2sq)

    rac1 = mr_add(R1, mr_mul(fb, r1)); rac2 = mr_add(R2, mr_mul(fb, r2))
    rbc1 = mr_sub(R1, mr_mul(fa, r1)); rbc2 = mr_sub(R2, mr_mul(fa, r2))

    Sac = mr_add(mr_sq(rac1), mr_sq(rac2))
    Sbc = mr_add(mr_sq(rbc1), mr_sq(rbc2))
    u2n_lo, u2n_hi = mr_to_lohi(u2n)
    Sac_lo = mr_to_lohi(Sac)[0]
    Sbc_lo = mr_to_lohi(Sbc)[0]
    if Sac_lo <= 0.0 or Sbc_lo <= 0.0:
        return None, u2n_lo, u2n_hi, Sac_lo, Sbc_lo

    Pac = mr_inv(mr_sqrt(Sac)); Pbc = mr_inv(mr_sqrt(Sbc))
    Qac = mr_div(Pac, Sac); Qbc = mr_div(Pbc, Sbc)

    V2n = mr_add(mr_sq(V1), mr_sq(V2))
    num = mr_sub(E_MR, mr_mul(half_muc, V2n))
    num = mr_add(num, mr_scale(Pac, float(ma * mc)))
    num = mr_add(num, mr_scale(Pbc, float(mb * mc)))
    h_half = mr_mul(inv_2muab, num)

    fac1 = mr_mul(rac1, Qac); fac2 = mr_mul(rac2, Qac)
    fbc1 = mr_mul(rbc1, Qbc); fbc2 = mr_mul(rbc2, Qbc)

    ap1 = mr_scale(mr_sub(fbc1, fac1), float(mc))
    ap2 = mr_scale(mr_sub(fbc2, fac2), float(mc))
    ddR1 = mr_neg(mr_mul(M_over_Mab, mr_add(mr_scale(fac1, float(ma)), mr_scale(fbc1, float(mb)))))
    ddR2 = mr_neg(mr_mul(M_over_Mab, mr_add(mr_scale(fac2, float(ma)), mr_scale(fbc2, float(mb)))))

    z1 = mr_mul(u2n, u1); z2 = mr_neg(mr_mul(u2n, u2))
    wp1 = mr_add(mr_mul(h_half, u1), mr_scale(mr_sub(mr_mul(z1, ap1), mr_mul(z2, ap2)), 0.5))
    wp2 = mr_add(mr_mul(h_half, u2), mr_scale(mr_add(mr_mul(z1, ap2), mr_mul(z2, ap1)), 0.5))

    Rp1 = mr_mul(u2n, V1); Rp2 = mr_mul(u2n, V2)
    Vp1 = mr_mul(u2n, ddR1); Vp2 = mr_mul(u2n, ddR2)

    lohi = [mr_to_lohi(v) for v in (w1, w2, wp1, wp2, Rp1, Rp2, Vp1, Vp2)]
    return ([v[0] for v in lohi], [v[1] for v in lohi]), u2n_lo, u2n_hi, Sac_lo, Sbc_lo


def find_apriori_box_py(xbox_lo, xbox_hi, h_hi, pair):
    """Find compact box B with X_box + [0, h_hi]*F(B) subset int(B) and no collisions on B."""
    f0, _, _, _, _ = eval_F_py(xbox_lo, xbox_hi, pair)
    if f0 is None:
        return None
    f0_lo, f0_hi = f0
    b_lo = [0.0] * 8; b_hi = [0.0] * 8
    for i in range(8):
        p_lo = min(0.0, h_hi * f0_lo[i])
        p_hi = max(0.0, h_hi * f0_hi[i])
        l = xbox_lo[i] + p_lo; h = xbox_hi[i] + p_hi
        w = max(h - l, 1e-12)
        b_lo[i] = l - 0.15 * w; b_hi[i] = h + 0.15 * w

    for _ in range(12):
        fb, u2n_lo, u2n_hi, Sac_lo, Sbc_lo = eval_F_py(b_lo, b_hi, pair)
        if fb is None:
            return None
        fb_lo, fb_hi = fb
        lhs_lo = [0.0] * 8; lhs_hi = [0.0] * 8
        ok = True
        for i in range(8):
            if fb_lo[i] < 0.0:
                t = h_hi * fb_lo[i]; p_lo = t - (abs(t) * PHI + ETA)
            else:
                p_lo = 0.0
            if fb_hi[i] > 0.0:
                t = h_hi * fb_hi[i]; p_hi = t + (abs(t) * PHI + ETA)
            else:
                p_hi = 0.0
            s_lo = xbox_lo[i] + p_lo; s_hi = xbox_hi[i] + p_hi
            lhs_lo[i] = s_lo - (abs(s_lo) * PHI + ETA)
            lhs_hi[i] = s_hi + (abs(s_hi) * PHI + ETA)
            if not (lhs_lo[i] > b_lo[i] and lhs_hi[i] < b_hi[i]):
                ok = False
        if ok:
            if u2n_lo > 0.0 and Sac_lo > 0.0 and Sbc_lo > 0.0:
                if all(math.isfinite(v) for v in b_lo) and all(math.isfinite(v) for v in b_hi):
                    return (b_lo, b_hi, u2n_lo, u2n_hi, Sac_lo, Sbc_lo)
            return None
        for i in range(8):
            w = max(lhs_hi[i] - lhs_lo[i], 1e-12)
            b_lo[i] = min(b_lo[i], lhs_lo[i]) - 0.1 * w
            b_hi[i] = max(b_hi[i], lhs_hi[i]) + 0.1 * w
    return None


def taylor_remainder_py(b_lo, b_hi, pair, rem_order):
    """Degree-rem_order Taylor coefficients of (y, t) on a priori box B."""
    a, b, c, ma, mb, mc, Mab = jacobi_params(pair)
    fb = mr_rat(mb, Mab); fa = mr_rat(ma, Mab)
    inv_2muab = mr_rat(Mab, 2 * ma * mb)
    half_muc = mr_rat(mc * Mab, 2 * M_TOT)
    M_over_Mab = mr_rat(M_TOT, Mab)

    Z = (0.0, 0.0)
    y = [[Z] * (rem_order + 1) for _ in range(8)]
    for i in range(8):
        y[i][0] = mr_from_lohi(b_lo[i], b_hi[i])

    def pmul(A, Bp, k):
        sm = 0.0; sr = 0.0; sa = 0.0
        for j in range(k + 1):
            am, ar = A[j]; bm, br = Bp[k - j]
            sm += am * bm
            ab_a = abs(am); ab_b = abs(bm)
            sa += ab_a * ab_b
            sr += ab_a * br + ar * (ab_b + br)
        m = k + 1
        return (sm, (sr + (m * PHI) * sa) * UP + (m * ETA))

    def psq(A, k):
        sm = 0.0; sr = 0.0; sa = 0.0
        half = (k + 1) // 2
        for j in range(half):
            am, ar = A[j]; bm, br = A[k - j]
            sm += am * bm
            ab_a = abs(am); ab_b = abs(bm)
            sa += ab_a * ab_b
            sr += ab_a * br + ar * (ab_b + br)
        sm *= 2.0; sa *= 2.0; sr *= 2.0
        if k % 2 == 0:
            am, ar = A[half]
            sm += am * am
            ab_a = abs(am)
            sa += ab_a * ab_a
            sr += ar * (2.0 * ab_a + ar)
        m = k + 1
        return (sm, (sr + (m * PHI) * sa) * UP + (m * ETA))

    def pow_step(S, P, k, sign_a, inv_S0):
        if k == 0:
            p0 = mr_inv(mr_sqrt(S[0]))
            return p0 if sign_a < 0 else mr_mul(p0, inv_S0)
        sm = 0.0; sr = 0.0; sa = 0.0
        two_k = 2 * k
        for j in range(1, k + 1):
            w = float(two_k + sign_a * j)
            am, ar = S[j]; bm, br = P[k - j]
            sm += w * am * bm
            ab_a = abs(am); ab_b = abs(bm)
            sa += w * ab_a * ab_b
            sr += w * (ab_a * br + ar * (ab_b + br))
        m = k + 2  # accounts for 2 multiplications + k additions
        acc = (-sm, (sr + (m * PHI) * sa) * UP + (m * ETA))
        return mr_mul(acc, mr_mul(inv_S0, mr_rat(1, two_k)))

    r1 = [Z] * rem_order; r2 = [Z] * rem_order; u2n = [Z] * rem_order
    rac1 = [Z] * rem_order; rac2 = [Z] * rem_order
    rbc1 = [Z] * rem_order; rbc2 = [Z] * rem_order
    Sac = [Z] * rem_order; Sbc = [Z] * rem_order
    Pac = [Z] * rem_order; Pbc = [Z] * rem_order
    Qac = [Z] * rem_order; Qbc = [Z] * rem_order
    V2n = [Z] * rem_order; h_half = [Z] * rem_order
    ap1 = [Z] * rem_order; ap2 = [Z] * rem_order
    ddR1 = [Z] * rem_order; ddR2 = [Z] * rem_order
    z1 = [Z] * rem_order; z2 = [Z] * rem_order
    inv_Sac0 = None; inv_Sbc0 = None

    for k in range(rem_order):
        u1sq = psq(y[0], k); u2sq = psq(y[1], k)
        r1[k] = mr_sub(u1sq, u2sq)
        r2[k] = mr_scale(pmul(y[0], y[1], k), 2.0)
        u2n[k] = mr_add(u1sq, u2sq)

        rac1[k] = mr_add(y[4][k], mr_mul(fb, r1[k]))
        rac2[k] = mr_add(y[5][k], mr_mul(fb, r2[k]))
        rbc1[k] = mr_sub(y[4][k], mr_mul(fa, r1[k]))
        rbc2[k] = mr_sub(y[5][k], mr_mul(fa, r2[k]))

        Sac[k] = mr_add(psq(rac1, k), psq(rac2, k))
        Sbc[k] = mr_add(psq(rbc1, k), psq(rbc2, k))
        if k == 0:
            inv_Sac0 = mr_inv(Sac[0]); inv_Sbc0 = mr_inv(Sbc[0])
        Pac[k] = pow_step(Sac, Pac, k, -1, inv_Sac0)
        Pbc[k] = pow_step(Sbc, Pbc, k, -1, inv_Sbc0)
        Qac[k] = pow_step(Sac, Qac, k, +1, inv_Sac0)
        Qbc[k] = pow_step(Sbc, Qbc, k, +1, inv_Sbc0)

        V2n[k] = mr_add(psq(y[6], k), psq(y[7], k))
        num = mr_sub(E_MR if k == 0 else Z, mr_mul(half_muc, V2n[k]))
        num = mr_add(num, mr_scale(Pac[k], float(ma * mc)))
        num = mr_add(num, mr_scale(Pbc[k], float(mb * mc)))
        h_half[k] = mr_mul(inv_2muab, num)

        fac1 = pmul(rac1, Qac, k); fac2 = pmul(rac2, Qac, k)
        fbc1 = pmul(rbc1, Qbc, k); fbc2 = pmul(rbc2, Qbc, k)
        ap1[k] = mr_scale(mr_sub(fbc1, fac1), float(mc))
        ap2[k] = mr_scale(mr_sub(fbc2, fac2), float(mc))
        ddR1[k] = mr_neg(mr_mul(M_over_Mab, mr_add(mr_scale(fac1, float(ma)), mr_scale(fbc1, float(mb)))))
        ddR2[k] = mr_neg(mr_mul(M_over_Mab, mr_add(mr_scale(fac2, float(ma)), mr_scale(fbc2, float(mb)))))
        z1[k] = pmul(u2n, y[0], k)
        z2[k] = mr_neg(pmul(u2n, y[1], k))

        inv_kp1 = mr_rat(1, k + 1)
        y[0][k + 1] = mr_mul(y[2][k], inv_kp1)
        y[1][k + 1] = mr_mul(y[3][k], inv_kp1)
        wp1 = mr_add(pmul(h_half, y[0], k), mr_scale(mr_sub(pmul(z1, ap1, k), pmul(z2, ap2, k)), 0.5))
        wp2 = mr_add(pmul(h_half, y[1], k), mr_scale(mr_add(pmul(z1, ap2, k), pmul(z2, ap1, k)), 0.5))
        y[2][k + 1] = mr_mul(wp1, inv_kp1)
        y[3][k + 1] = mr_mul(wp2, inv_kp1)
        y[4][k + 1] = mr_mul(pmul(u2n, y[6], k), inv_kp1)
        y[5][k + 1] = mr_mul(pmul(u2n, y[7], k), inv_kp1)
        y[6][k + 1] = mr_mul(pmul(u2n, ddR1, k), inv_kp1)
        y[7][k + 1] = mr_mul(pmul(u2n, ddR2, k), inv_kp1)

    dt_rem = mr_mul(u2n[rem_order - 1], mr_rat(1, rem_order))
    return [y[i][rem_order] for i in range(8)], dt_rem


# ============================================================================
# Part 4: Flow-map variational Taylor enclosure DPhi_h(X_box) * A_n
# ============================================================================

def v_add(a, b):
    m = a[0] + b[0]
    return (m, (a[1] + b[1] + np.abs(m) * PHI) * UP + ETA)


def v_sub(a, b):
    m = a[0] - b[0]
    return (m, (a[1] + b[1] + np.abs(m) * PHI) * UP + ETA)


def v_neg(a):
    return (-a[0], a[1])


def v_scale(a, c: float):
    m = a[0] * c
    return (m, (abs(c) * a[1] + np.abs(m) * PHI) * UP + ETA)


def v_mul_s(s, v):
    sm, sr = s
    vm, vr = v
    m = sm * vm
    return (m, (abs(sm) * vr + sr * (np.abs(vm) + vr) + np.abs(m) * PHI) * UP + ETA)


def taylor_var_coeffs_mr(box_lo, box_hi, Y0_m, Y0_r, pair, order):
    """Variational Taylor coefficients Y^[0..order] for y'=F(y), Y'=DF(y) Y."""
    a, b, c, ma, mb, mc, Mab = jacobi_params(pair)
    fb = mr_rat(mb, Mab); fa = mr_rat(ma, Mab)
    inv_2muab = mr_rat(Mab, 2 * ma * mb)
    half_muc = mr_rat(mc * Mab, 2 * M_TOT)
    M_over_Mab = mr_rat(M_TOT, Mab)

    Z = (0.0, 0.0)
    y = [[Z] * (order + 1) for _ in range(8)]
    ym_arr = [np.zeros(order + 1) for _ in range(8)]
    yr_arr = [np.zeros(order + 1) for _ in range(8)]
    dy = [(np.zeros((order + 1, 8)), np.zeros((order + 1, 8))) for _ in range(8)]
    for i in range(8):
        xm, xr = mr_from_lohi(box_lo[i], box_hi[i])
        y[i][0] = (xm, xr)
        ym_arr[i][0] = xm; yr_arr[i][0] = xr
        dy[i][0][0, :] = Y0_m[i, :]
        dy[i][1][0, :] = Y0_r[i, :]

    def mk_aux():
        return ([Z] * order, np.zeros(order), np.zeros(order))

    def mk8():
        return (np.zeros((order, 8)), np.zeros((order, 8)))

    def s_aux(aux, k, val):
        aux[0][k] = val; aux[1][k] = val[0]; aux[2][k] = val[1]

    def s8(arr, k, val):
        arr[0][k, :] = val[0]; arr[1][k, :] = val[1]

    def g8(arr, k):
        return (arr[0][k], arr[1][k])

    def pmul1(A_lst, Bp_lst, k):
        sm = 0.0; sr = 0.0; sa = 0.0
        for j in range(k + 1):
            am, ar = A_lst[j]; bm, br = Bp_lst[k - j]
            sm += am * bm
            ab_a = abs(am); ab_b = abs(bm)
            sa += ab_a * ab_b
            sr += ab_a * br + ar * (ab_b + br)
        m = k + 1
        return (sm, (sr + (m * PHI) * sa) * UP + (m * ETA))

    def psq1(A_lst, k):
        sm = 0.0; sr = 0.0; sa = 0.0
        half = (k + 1) // 2
        for j in range(half):
            am, ar = A_lst[j]; bm, br = A_lst[k - j]
            sm += am * bm
            ab_a = abs(am); ab_b = abs(bm)
            sa += ab_a * ab_b
            sr += ab_a * br + ar * (ab_b + br)
        sm *= 2.0; sa *= 2.0; sr *= 2.0
        if k % 2 == 0:
            am, ar = A_lst[half]
            sm += am * am
            ab_a = abs(am)
            sa += ab_a * ab_a
            sr += ar * (2.0 * ab_a + ar)
        m = k + 1
        return (sm, (sr + (m * PHI) * sa) * UP + (m * ETA))

    def pmul8(Am, Ar, dA, Bm, Br, dB, k):
        bm = Bm[k::-1]; br = Br[k::-1]
        dam = dA[0][:k + 1]; dar = dA[1][:k + 1]
        am = Am[:k + 1]; ar = Ar[:k + 1]
        dbm = dB[0][k::-1]; dbr = dB[1][k::-1]
        mid = (bm @ dam) + (am @ dbm)
        ab_b = np.abs(bm); ab_da = np.abs(dam)
        ab_a = np.abs(am); ab_db = np.abs(dbm)
        m = k + 1
        g = m * PHI
        rad = (ab_b @ dar + br @ (ab_da + dar)
               + ab_a @ dbr + ar @ (ab_db + dbr)
               + g * (ab_b @ ab_da + ab_a @ ab_db)
               + np.abs(mid) * PHI) * UP + (2 * m * ETA)
        return (mid, rad)

    def psq8(Am, Ar, dA, k):
        am = Am[k::-1]; ar = Ar[k::-1]
        dam = dA[0][:k + 1]; dar = dA[1][:k + 1]
        mid = 2.0 * (am @ dam)
        ab_a = np.abs(am); ab_da = np.abs(dam)
        m = k + 1
        rad = (2.0 * (ab_a @ dar + ar @ (ab_da + dar) + (m * PHI) * (ab_a @ ab_da))
               + np.abs(mid) * PHI) * UP + (2 * m * ETA)
        return (mid, rad)

    r1, r2, u2n = mk_aux(), mk_aux(), mk_aux()
    dr1, dr2, du2n = mk8(), mk8(), mk8()
    rac1, rac2, rbc1, rbc2 = mk_aux(), mk_aux(), mk_aux(), mk_aux()
    drac1, drac2, drbc1, drbc2 = mk8(), mk8(), mk8(), mk8()
    Sac, Sbc, Pac, Pbc, Qac, Qbc = mk_aux(), mk_aux(), mk_aux(), mk_aux(), mk_aux(), mk_aux()
    dSac, dSbc, dPac, dPbc, dQac, dQbc = mk8(), mk8(), mk8(), mk8(), mk8(), mk8()
    V2n, h_half = mk_aux(), mk_aux()
    dV2n, dh_half = mk8(), mk8()
    ap1, ap2, ddR1, ddR2, z1, z2 = mk_aux(), mk_aux(), mk_aux(), mk_aux(), mk_aux(), mk_aux()
    dap1, dap2, dddR1, dddR2, dz1, dz2 = mk8(), mk8(), mk8(), mk8(), mk8(), mk8()

    ks_arr = np.arange(1, order + 1, dtype=np.float64)
    inv_Sac0 = None; inv_Sbc0 = None

    def pow_pair(S, dS, P, dP, k, sign_a, inv_S0):
        if k == 0:
            s0 = S[0][0]
            ds0 = g8(dS, 0)
            p0 = mr_inv(mr_sqrt(s0))
            q0 = mr_mul(p0, inv_S0)
            if sign_a < 0:
                return p0, v_mul_s(mr_scale(q0, -0.5), ds0)
            return q0, v_mul_s(mr_scale(mr_mul(q0, inv_S0), -1.5), ds0)
        sm = 0.0; sr = 0.0; sa = 0.0
        two_k = 2 * k
        for j in range(1, k + 1):
            w = float(two_k + sign_a * j)
            am, ar = S[0][j]; bm, br = P[0][k - j]
            sm += w * am * bm
            ab_a = abs(am); ab_b = abs(bm)
            sa += w * ab_a * ab_b
            sr += w * (ab_a * br + ar * (ab_b + br))
        m = k + 2
        fac = mr_mul(inv_S0, mr_rat(1, two_k))
        pk = mr_mul((-sm, (sr + (m * PHI) * sa) * UP + (m * ETA)), fac)

        # Explicitly outward-round multiplication by w_vec
        w_vec = two_k + sign_a * ks_arr[:k]
        sm_s = S[1][1:k + 1] * w_vec
        sr_s = (S[2][1:k + 1] * w_vec + np.abs(sm_s) * PHI) * UP + ETA
        pm_s = P[1][k - 1::-1] * w_vec
        pr_s = (P[2][k - 1::-1] * w_vec + np.abs(pm_s) * PHI) * UP + ETA
        dsm = dS[0][1:k + 1]; dsr = dS[1][1:k + 1]
        dpm = dP[0][k - 1::-1]; dpr = dP[1][k - 1::-1]
        ab_p = np.abs(pm_s); ab_ds = np.abs(dsm)
        ab_s = np.abs(sm_s); ab_dp = np.abs(dpm)
        sum_m = (pm_s @ dsm) + (sm_s @ dpm)
        g = m * PHI
        sum_r = (ab_p @ dsr + pr_s @ (ab_ds + dsr)
                 + ab_s @ dpr + sr_s @ (ab_dp + dpr)
                 + g * (ab_p @ ab_ds + ab_s @ ab_dp)
                 + np.abs(sum_m) * PHI) * UP + (2 * m * ETA)
        lead = v_mul_s(mr_scale(pk, float(two_k)), g8(dS, 0))
        dpk = v_mul_s(fac, v_neg(v_add(lead, (sum_m, sum_r))))
        return pk, dpk

    for k in range(order):
        u1sq = psq1(y[0], k); du1sq = psq8(ym_arr[0], yr_arr[0], dy[0], k)
        u2sq = psq1(y[1], k); du2sq = psq8(ym_arr[1], yr_arr[1], dy[1], k)
        s_aux(r1, k, mr_sub(u1sq, u2sq)); s8(dr1, k, v_sub(du1sq, du2sq))
        s_aux(r2, k, mr_scale(pmul1(y[0], y[1], k), 2.0))
        s8(dr2, k, v_scale(pmul8(ym_arr[0], yr_arr[0], dy[0], ym_arr[1], yr_arr[1], dy[1], k), 2.0))
        s_aux(u2n, k, mr_add(u1sq, u2sq)); s8(du2n, k, v_add(du1sq, du2sq))

        s_aux(rac1, k, mr_add(y[4][k], mr_mul(fb, r1[0][k])))
        s8(drac1, k, v_add(g8(dy[4], k), v_mul_s(fb, g8(dr1, k))))
        s_aux(rac2, k, mr_add(y[5][k], mr_mul(fb, r2[0][k])))
        s8(drac2, k, v_add(g8(dy[5], k), v_mul_s(fb, g8(dr2, k))))
        s_aux(rbc1, k, mr_sub(y[4][k], mr_mul(fa, r1[0][k])))
        s8(drbc1, k, v_sub(g8(dy[4], k), v_mul_s(fa, g8(dr1, k))))
        s_aux(rbc2, k, mr_sub(y[5][k], mr_mul(fa, r2[0][k])))
        s8(drbc2, k, v_sub(g8(dy[5], k), v_mul_s(fa, g8(dr2, k))))

        s_aux(Sac, k, mr_add(psq1(rac1[0], k), psq1(rac2[0], k)))
        s8(dSac, k, v_add(psq8(rac1[1], rac1[2], drac1, k), psq8(rac2[1], rac2[2], drac2, k)))
        s_aux(Sbc, k, mr_add(psq1(rbc1[0], k), psq1(rbc2[0], k)))
        s8(dSbc, k, v_add(psq8(rbc1[1], rbc1[2], drbc1, k), psq8(rbc2[1], rbc2[2], drbc2, k)))

        if k == 0:
            inv_Sac0 = mr_inv(Sac[0][0]); inv_Sbc0 = mr_inv(Sbc[0][0])
        pa, dpa = pow_pair(Sac, dSac, Pac, dPac, k, -1, inv_Sac0)
        pb, dpb = pow_pair(Sbc, dSbc, Pbc, dPbc, k, -1, inv_Sbc0)
        qa, dqa = pow_pair(Sac, dSac, Qac, dQac, k, +1, inv_Sac0)
        qb, dqb = pow_pair(Sbc, dSbc, Qbc, dQbc, k, +1, inv_Sbc0)
        s_aux(Pac, k, pa); s8(dPac, k, dpa)
        s_aux(Pbc, k, pb); s8(dPbc, k, dpb)
        s_aux(Qac, k, qa); s8(dQac, k, dqa)
        s_aux(Qbc, k, qb); s8(dQbc, k, dqb)

        s_aux(V2n, k, mr_add(psq1(y[6], k), psq1(y[7], k)))
        s8(dV2n, k, v_add(psq8(ym_arr[6], yr_arr[6], dy[6], k), psq8(ym_arr[7], yr_arr[7], dy[7], k)))

        num = mr_sub(E_MR if k == 0 else Z, mr_mul(half_muc, V2n[0][k]))
        num = mr_add(num, mr_scale(pa, float(ma * mc)))
        num = mr_add(num, mr_scale(pb, float(mb * mc)))
        s_aux(h_half, k, mr_mul(inv_2muab, num))

        dnum = v_neg(v_mul_s(half_muc, g8(dV2n, k)))
        dnum = v_add(dnum, v_scale(dpa, float(ma * mc)))
        dnum = v_add(dnum, v_scale(dpb, float(mb * mc)))
        s8(dh_half, k, v_mul_s(inv_2muab, dnum))

        fac1 = pmul1(rac1[0], Qac[0], k); dfac1 = pmul8(rac1[1], rac1[2], drac1, Qac[1], Qac[2], dQac, k)
        fac2 = pmul1(rac2[0], Qac[0], k); dfac2 = pmul8(rac2[1], rac2[2], drac2, Qac[1], Qac[2], dQac, k)
        fbc1 = pmul1(rbc1[0], Qbc[0], k); dfbc1 = pmul8(rbc1[1], rbc1[2], drbc1, Qbc[1], Qbc[2], dQbc, k)
        fbc2 = pmul1(rbc2[0], Qbc[0], k); dfbc2 = pmul8(rbc2[1], rbc2[2], drbc2, Qbc[1], Qbc[2], dQbc, k)

        s_aux(ap1, k, mr_scale(mr_sub(fbc1, fac1), float(mc)))
        s8(dap1, k, v_scale(v_sub(dfbc1, dfac1), float(mc)))
        s_aux(ap2, k, mr_scale(mr_sub(fbc2, fac2), float(mc)))
        s8(dap2, k, v_scale(v_sub(dfbc2, dfac2), float(mc)))

        s_aux(ddR1, k, mr_neg(mr_mul(M_over_Mab, mr_add(mr_scale(fac1, float(ma)), mr_scale(fbc1, float(mb))))))
        s8(dddR1, k, v_neg(v_mul_s(M_over_Mab, v_add(v_scale(dfac1, float(ma)), v_scale(dfbc1, float(mb))))))
        s_aux(ddR2, k, mr_neg(mr_mul(M_over_Mab, mr_add(mr_scale(fac2, float(ma)), mr_scale(fbc2, float(mb))))))
        s8(dddR2, k, v_neg(v_mul_s(M_over_Mab, v_add(v_scale(dfac2, float(ma)), v_scale(dfbc2, float(mb))))))

        s_aux(z1, k, pmul1(u2n[0], y[0], k))
        s8(dz1, k, pmul8(u2n[1], u2n[2], du2n, ym_arr[0], yr_arr[0], dy[0], k))
        s_aux(z2, k, mr_neg(pmul1(u2n[0], y[1], k)))
        s8(dz2, k, v_neg(pmul8(u2n[1], u2n[2], du2n, ym_arr[1], yr_arr[1], dy[1], k)))

        inv_kp1 = mr_rat(1, k + 1)

        def set_y(idx, sval, vval):
            y[idx][k + 1] = sval
            ym_arr[idx][k + 1] = sval[0]
            yr_arr[idx][k + 1] = sval[1]
            s8(dy[idx], k + 1, vval)

        set_y(0, mr_mul(y[2][k], inv_kp1), v_mul_s(inv_kp1, g8(dy[2], k)))
        set_y(1, mr_mul(y[3][k], inv_kp1), v_mul_s(inv_kp1, g8(dy[3], k)))

        wp1 = mr_add(pmul1(h_half[0], y[0], k), mr_scale(mr_sub(pmul1(z1[0], ap1[0], k), pmul1(z2[0], ap2[0], k)), 0.5))
        dwp1 = v_add(pmul8(h_half[1], h_half[2], dh_half, ym_arr[0], yr_arr[0], dy[0], k),
                     v_scale(v_sub(pmul8(z1[1], z1[2], dz1, ap1[1], ap1[2], dap1, k),
                                   pmul8(z2[1], z2[2], dz2, ap2[1], ap2[2], dap2, k)), 0.5))
        wp2 = mr_add(pmul1(h_half[0], y[1], k), mr_scale(mr_add(pmul1(z1[0], ap2[0], k), pmul1(z2[0], ap1[0], k)), 0.5))
        dwp2 = v_add(pmul8(h_half[1], h_half[2], dh_half, ym_arr[1], yr_arr[1], dy[1], k),
                     v_scale(v_add(pmul8(z1[1], z1[2], dz1, ap2[1], ap2[2], dap2, k),
                                   pmul8(z2[1], z2[2], dz2, ap1[1], ap1[2], dap1, k)), 0.5))
        set_y(2, mr_mul(wp1, inv_kp1), v_mul_s(inv_kp1, dwp1))
        set_y(3, mr_mul(wp2, inv_kp1), v_mul_s(inv_kp1, dwp2))

        set_y(4, mr_mul(pmul1(u2n[0], y[6], k), inv_kp1),
              v_mul_s(inv_kp1, pmul8(u2n[1], u2n[2], du2n, ym_arr[6], yr_arr[6], dy[6], k)))
        set_y(5, mr_mul(pmul1(u2n[0], y[7], k), inv_kp1),
              v_mul_s(inv_kp1, pmul8(u2n[1], u2n[2], du2n, ym_arr[7], yr_arr[7], dy[7], k)))
        set_y(6, mr_mul(pmul1(u2n[0], ddR1[0], k), inv_kp1),
              v_mul_s(inv_kp1, pmul8(u2n[1], u2n[2], du2n, ddR1[1], ddR1[2], dddR1, k)))
        set_y(7, mr_mul(pmul1(u2n[0], ddR2[0], k), inv_kp1),
              v_mul_s(inv_kp1, pmul8(u2n[1], u2n[2], du2n, ddR2[1], ddR2[2], dddR2, k)))

    return dy


def mat_mul_mr(Am, Ar, Bm, Br):
    mid = Am @ Bm
    ab_a = np.abs(Am); ab_b = np.abs(Bm)
    rad = (ab_a @ Br + Ar @ (ab_b + Br) + (8.0 * PHI) * (ab_a @ ab_b) + np.abs(mid) * PHI) * UP + (16.0 * ETA)
    return mid, rad


def find_apriori_var_mr(b_lo, b_hi, A_m, A_r, h_f, pair):
    """Verify compact 8x8 box B_Y with A + [0, h]*DF(B)*B_Y subset int(B_Y)."""
    dy1 = taylor_var_coeffs_mr(b_lo, b_hi, np.eye(8), np.zeros((8, 8)), pair, order=1)
    Jm = np.array([dy1[i][0][1] for i in range(8)])
    Jr = np.array([dy1[i][1][1] for i in range(8)])

    hm, hr = mr_from_lohi(0.0, h_f)
    JAm, JAr = mat_mul_mr(Jm, Jr, A_m, A_r)
    hJAm = hm * JAm
    hJAr = (abs(hm) * JAr + hr * (np.abs(JAm) + JAr) + np.abs(hJAm) * PHI) * UP + ETA
    BY_m = A_m + hJAm
    BY_r = ((A_r + hJAr + np.abs(BY_m) * PHI) * UP + ETA) * 1.25 + 1e-12

    for _ in range(12):
        JBm, JBr = mat_mul_mr(Jm, Jr, BY_m, BY_r)
        hJBm = hm * JBm
        hJBr = (abs(hm) * JBr + hr * (np.abs(JBm) + JBr) + np.abs(hJBm) * PHI) * UP + ETA
        lm = A_m + hJBm
        lr = (A_r + hJBr + np.abs(lm) * PHI) * UP + ETA
        diff = np.abs(lm - BY_m)
        need = (diff + lr) * UP + (np.abs(lm) + np.abs(BY_m)) * PHI + 4.0 * ETA
        if (np.all(BY_r > 0.0) and np.all(need < BY_r * (1.0 - 4.0 * PHI))
                and np.all(np.isfinite(BY_m)) and np.all(np.isfinite(BY_r))):
            return BY_m, BY_r
        BY_m = lm
        BY_r = np.maximum(BY_r, lr) * 1.3 + 1e-12
    return None


def enclose_flow_jac_mr(xbox_lo, xbox_hi, b_lo, b_hi, A_m, A_r, h_f, pair, jac_order):
    """Rigorous enclosure of DPhi_h(X_box) * A_n via degree-K variational Taylor + K+1 remainder."""
    ap_var = find_apriori_var_mr(b_lo, b_hi, A_m, A_r, h_f, pair)
    if ap_var is None:
        return None
    BY_m, BY_r = ap_var

    dy_K = taylor_var_coeffs_mr(xbox_lo, xbox_hi, A_m, A_r, pair, order=jac_order)
    h_mr = (h_f, 0.0)
    M_m = np.zeros((8, 8)); M_r = np.zeros((8, 8))
    for i in range(8):
        acc = (dy_K[i][0][jac_order].copy(), dy_K[i][1][jac_order].copy())
        for k in range(jac_order - 1, -1, -1):
            acc = v_add(v_mul_s(h_mr, acc), (dy_K[i][0][k], dy_K[i][1][k]))
        M_m[i, :] = acc[0]; M_r[i, :] = acc[1]

    dy_rem = taylor_var_coeffs_mr(b_lo, b_hi, BY_m, BY_r, pair, order=jac_order + 1)
    hp = (1.0, 0.0)
    for _ in range(jac_order + 1):
        hp = mr_mul(hp, h_mr)
    R_m = np.array([dy_rem[i][0][jac_order + 1] for i in range(8)])
    R_r = np.array([dy_rem[i][1][jac_order + 1] for i in range(8)])
    hm, hr = hp
    Rh_m = hm * R_m
    Rh_r = (abs(hm) * R_r + hr * (np.abs(R_m) + R_r) + np.abs(Rh_m) * PHI) * UP + ETA
    tot_m = M_m + Rh_m
    tot_r = (M_r + Rh_r + np.abs(tot_m) * PHI) * UP + ETA
    if not (np.all(np.isfinite(tot_m)) and np.all(np.isfinite(tot_r))):
        return None
    return tot_m, tot_r


# ============================================================================
# Part 5: Exact dyadic Lohner QR, pair switching, energy check & escape cert
# ============================================================================

def mgs_dyadic(C_flt):
    """Modified Gram-Schmidt in exact B-bit integers producing near-orthogonal Q."""
    cols = [[_float_to_dyadic_lo(float(C_flt[i, j])) for i in range(8)] for j in range(8)]
    Q = []
    for j in range(8):
        v = cols[j][:]
        for _ in range(2):
            for u in Q:
                dot = sum(v[i] * u[i] for i in range(8)) >> B
                for i in range(8):
                    v[i] -= (dot * u[i]) >> B
        n2 = sum(v[i] * v[i] for i in range(8))
        n = math.isqrt(n2)
        if n == 0:
            raise ValueError("Singular matrix in MGS")
        Q.append([(v[i] << B) // n for i in range(8)])
    return [[Q[j][i] for j in range(8)] for i in range(8)]


def enclose_inv_orth_dyadic(Q):
    """Exact pure-integer Neumann-series enclosure of Q^-1 for near-orthogonal Q."""
    max_row_sum = 0; max_qt_row = 0
    for i in range(8):
        rs = 0; qrs = 0
        for j in range(8):
            s = sum(Q[k][i] * Q[k][j] for k in range(8))
            target = (1 << (2 * B)) if i == j else 0
            rs += (abs(target - s) + MASK) >> B
            qrs += abs(Q[j][i])
        if rs > max_row_sum:
            max_row_sum = rs
        if qrs > max_qt_row:
            max_qt_row = qrs
    if max_row_sum >= (ONE >> 1):
        raise ValueError(f"Q not sufficiently orthogonal: gamma={max_row_sum / ONE}")
    denom = ONE - max_row_sum
    err = (max_row_sum * max_qt_row + denom - 1) // denom
    return [[(Q[j][i] - err, Q[j][i] + err) for j in range(8)] for i in range(8)]


def mat_vec_iv(M_iv, v_iv):
    out = []
    for i in range(8):
        lo = 0; hi = 0
        row = M_iv[i]
        for j in range(8):
            p0, p1 = _mul_raw(row[j], v_iv[j])
            lo += p0; hi += p1
        out.append((lo >> B, (hi + MASK) >> B))
    return out


def mat_mul_iv(A_iv, B_iv):
    out = []
    for i in range(8):
        row = []
        Ai = A_iv[i]
        for j in range(8):
            lo = 0; hi = 0
            for k in range(8):
                p0, p1 = _mul_raw(Ai[k], B_iv[k][j])
                lo += p0; hi += p1
            row.append((lo >> B, (hi + MASK) >> B))
        out.append(row)
    return out


def exact_mat_to_iv(A):
    return [[(A[i][j], A[i][j]) for j in range(8)] for i in range(8)]


def exact_mat_to_mr(A):
    Am = np.zeros((8, 8)); Ar = np.zeros((8, 8))
    for i in range(8):
        for j in range(8):
            m, r = mr_from_lohi(_dyadic_to_float_down(A[i][j]), _dyadic_to_float_up(A[i][j]))
            Am[i, j] = m; Ar[i, j] = r
    return Am, Ar


def box_of_par(m, A, r):
    Ar = mat_vec_iv(exact_mat_to_iv(A), r)
    return [(m[i] + Ar[i][0], m[i] + Ar[i][1]) for i in range(8)]


def jacobi_linear_map_iv(pair_old, pair_new):
    a, b, c, ma, mb, mc, Mab = jacobi_params(pair_old)
    alpha = [Fraction(0)] * 3; beta = [Fraction(0)] * 3
    alpha[c], beta[c] = Fraction(0), Fraction(Mab, M_TOT)
    alpha[a], beta[a] = Fraction(-mb, Mab), Fraction(-mc, M_TOT)
    alpha[b], beta[b] = Fraction(ma, Mab), Fraction(-mc, M_TOT)
    a2, b2, c2, ma2, mb2, mc2, Mab2 = jacobi_params(pair_new)
    c00 = alpha[b2] - alpha[a2]; c01 = beta[b2] - beta[a2]
    c10 = Fraction(M_TOT, Mab2) * alpha[c2]; c11 = Fraction(M_TOT, Mab2) * beta[c2]
    f2iv = lambda f: iv_from_rat(f.numerator, f.denominator)
    return [[f2iv(c00), f2iv(c01)], [f2iv(c10), f2iv(c11)]]


def switch_pair_rigorous(m, A, r, pair_old, pair_new):
    """Exact mean-value form pair switching Psi(m + A*r) subset m_new + A_new*r_new."""
    xbox = box_of_par(m, A, r)
    L = jacobi_linear_map_iv(pair_old, pair_new)
    c00, c01 = L[0]; c10, c11 = L[1]

    def eval_psi(x_iv, branch_hint=None):
        u1, u2, w1, w2, R1, R2, V1, V2 = x_iv
        r1 = iv_sub(iv_sq(u1), iv_sq(u2))
        r2 = iv_scale_int(iv_mul(u1, u2), 2)
        u2n = iv_add(iv_sq(u1), iv_sq(u2))
        v1 = iv_div(iv_scale_int(iv_sub(iv_mul(w1, u1), iv_mul(w2, u2)), 2), u2n)
        v2 = iv_div(iv_scale_int(iv_add(iv_mul(w1, u2), iv_mul(w2, u1)), 2), u2n)

        rn1 = iv_add(iv_mul(c00, r1), iv_mul(c01, R1))
        rn2 = iv_add(iv_mul(c00, r2), iv_mul(c01, R2))
        vn1 = iv_add(iv_mul(c00, v1), iv_mul(c01, V1))
        vn2 = iv_add(iv_mul(c00, v2), iv_mul(c01, V2))
        Rn1 = iv_add(iv_mul(c10, r1), iv_mul(c11, R1))
        Rn2 = iv_add(iv_mul(c10, r2), iv_mul(c11, R2))
        Vn1 = iv_add(iv_mul(c10, v1), iv_mul(c11, V1))
        Vn2 = iv_add(iv_mul(c10, v2), iv_mul(c11, V2))

        rn_norm = iv_sqrt(iv_add(iv_sq(rn1), iv_sq(rn2)))
        branch = (0 if iv_mid(rn1) >= 0 else (1 if iv_mid(rn2) >= 0 else -1)) if branch_hint is None else branch_hint
        if branch == 0:
            u1n = iv_sqrt(iv_div_pos_int(iv_add(rn_norm, rn1), 2))
            u2n_v = iv_div(rn2, iv_scale_int(u1n, 2))
        else:
            u2_pos = iv_sqrt(iv_div_pos_int(iv_sub(rn_norm, rn1), 2))
            u2n_v = u2_pos if branch > 0 else iv_neg(u2_pos)
            u1n = iv_div(rn2, iv_scale_int(u2n_v, 2))
        w1n = iv_div_pos_int(iv_add(iv_mul(u1n, vn1), iv_mul(u2n_v, vn2)), 2)
        w2n = iv_div_pos_int(iv_sub(iv_mul(u1n, vn2), iv_mul(u2n_v, vn1)), 2)
        return [u1n, u2n_v, w1n, w2n, Rn1, Rn2, Vn1, Vn2], (v1, v2, vn1, vn2, u1n, u2n_v), branch

    def eval_Dpsi(x_iv, branch):
        u1, u2, w1, w2, R1, R2, V1, V2 = x_iv
        _, (v1, v2, vn1, vn2, u1n, u2n_v), _ = eval_psi(x_iv, branch)
        u2n = iv_add(iv_sq(u1), iv_sq(u2))
        Z = (0, 0); I1 = (ONE, ONE)
        D1 = [[Z] * 8 for _ in range(8)]
        D1[0][0] = iv_scale_int(u1, 2); D1[0][1] = iv_scale_int(u2, -2)
        D1[1][0] = iv_scale_int(u2, 2); D1[1][1] = iv_scale_int(u1, 2)
        c1 = iv_neg(iv_div(iv_sub(iv_mul(v1, u1), iv_mul(v2, u2)), u2n))
        c2 = iv_neg(iv_div(iv_add(iv_mul(v1, u2), iv_mul(v2, u1)), u2n))
        D1[2][0] = c1; D1[2][1] = c2
        D1[3][0] = c2; D1[3][1] = iv_neg(c1)
        s2 = iv_div((2 * ONE, 2 * ONE), u2n)
        D1[2][2] = iv_mul(s2, u1); D1[2][3] = iv_neg(iv_mul(s2, u2))
        D1[3][2] = iv_mul(s2, u2); D1[3][3] = iv_mul(s2, u1)
        for i in range(4, 8):
            D1[i][i] = I1

        D2 = [[Z] * 8 for _ in range(8)]
        for k in range(4):
            D2[k][k] = c00; D2[k][k + 4] = c01
            D2[k + 4][k] = c10; D2[k + 4][k + 4] = c11

        un2 = iv_add(iv_sq(u1n), iv_sq(u2n_v))
        inv2un2 = iv_div((ONE, ONE), iv_scale_int(un2, 2))
        inv4un2 = iv_div((ONE, ONE), iv_scale_int(un2, 4))
        D3 = [[Z] * 8 for _ in range(8)]
        D3[0][0] = iv_mul(inv2un2, u1n); D3[0][1] = iv_mul(inv2un2, u2n_v)
        D3[1][0] = iv_neg(iv_mul(inv2un2, u2n_v)); D3[1][1] = iv_mul(inv2un2, u1n)
        d1 = iv_mul(inv4un2, iv_sub(iv_mul(vn1, u1n), iv_mul(vn2, u2n_v)))
        d2 = iv_mul(inv4un2, iv_add(iv_mul(vn1, u2n_v), iv_mul(vn2, u1n)))
        D3[2][0] = d1; D3[2][1] = d2
        D3[3][0] = d2; D3[3][1] = iv_neg(d1)
        D3[2][2] = iv_div_pos_int(u1n, 2); D3[2][3] = iv_div_pos_int(u2n_v, 2)
        D3[3][2] = iv_div_pos_int(iv_neg(u2n_v), 2); D3[3][3] = iv_div_pos_int(u1n, 2)
        for i in range(4, 8):
            D3[i][i] = I1
        return mat_mul_iv(D3, mat_mul_iv(D2, D1))

    m_iv = [(m[i], m[i]) for i in range(8)]
    psi_m, _, branch = eval_psi(m_iv)
    Dpsi_box = eval_Dpsi(xbox, branch)
    MA_iv = mat_mul_iv(Dpsi_box, exact_mat_to_iv(A))

    MA_mid = np.array([[iv_mid(MA_iv[i][j]) / ONE for j in range(8)] for i in range(8)])
    r_rad = np.array([max(iv_abs_max(r[j]) / ONE, 1e-40) for j in range(8)])
    perm = np.argsort(-(np.linalg.norm(MA_mid, axis=0) * r_rad))
    A_new = mgs_dyadic(MA_mid[:, perm])
    A_new_inv = enclose_inv_orth_dyadic(A_new)

    m_new = [iv_mid(psi_m[i]) for i in range(8)]
    z_sw = [(psi_m[i][0] - m_new[i], psi_m[i][1] - m_new[i]) for i in range(8)]
    D_iv = mat_mul_iv(A_new_inv, MA_iv)
    r_new = [iv_add(a_i, b_i) for a_i, b_i in zip(mat_vec_iv(A_new_inv, z_sw), mat_vec_iv(D_iv, r))]
    return m_new, A_new, r_new


def phys_pos_from_lc_iv(x_iv, pair):
    u1, u2, _, _, R1, R2, _, _ = x_iv
    a, b, c, ma, mb, mc, Mab = jacobi_params(pair)
    r1 = iv_sub(iv_sq(u1), iv_sq(u2))
    r2 = iv_scale_int(iv_mul(u1, u2), 2)
    q = [None, None, None]
    q[c] = (iv_div_pos_int(iv_scale_int(R1, Mab), M_TOT), iv_div_pos_int(iv_scale_int(R2, Mab), M_TOT))
    cab1 = iv_div_pos_int(iv_scale_int(R1, -mc), M_TOT)
    cab2 = iv_div_pos_int(iv_scale_int(R2, -mc), M_TOT)
    q[a] = (iv_sub(cab1, iv_div_pos_int(iv_scale_int(r1, mb), Mab)),
            iv_sub(cab2, iv_div_pos_int(iv_scale_int(r2, mb), Mab)))
    q[b] = (iv_add(cab1, iv_div_pos_int(iv_scale_int(r1, ma), Mab)),
            iv_add(cab2, iv_div_pos_int(iv_scale_int(r2, ma), Mab)))
    return q


def energy_lc_iv(x_iv, pair):
    """Rigorous exact B-bit interval enclosure of total energy H(x) in LC coordinates."""
    u1, u2, w1, w2, R1, R2, V1, V2 = x_iv
    a, b, c, ma, mb, mc, Mab = jacobi_params(pair)
    r1 = iv_sub(iv_sq(u1), iv_sq(u2))
    r2 = iv_scale_int(iv_mul(u1, u2), 2)
    u2n = iv_add(iv_sq(u1), iv_sq(u2))
    w2n = iv_add(iv_sq(w1), iv_sq(w2))
    V2n = iv_add(iv_sq(V1), iv_sq(V2))
    rac1 = iv_add(R1, iv_div_pos_int(iv_scale_int(r1, mb), Mab))
    rac2 = iv_add(R2, iv_div_pos_int(iv_scale_int(r2, mb), Mab))
    rbc1 = iv_sub(R1, iv_div_pos_int(iv_scale_int(r1, ma), Mab))
    rbc2 = iv_sub(R2, iv_div_pos_int(iv_scale_int(r2, ma), Mab))
    dac = iv_sqrt(iv_add(iv_sq(rac1), iv_sq(rac2)))
    dbc = iv_sqrt(iv_add(iv_sq(rbc1), iv_sq(rbc2)))
    # H = (2 mu_ab |w|^2 - ma*mb) / |u|^2 + (1/2) mu_c |V|^2 - ma*mc/dac - mb*mc/dbc
    h_bin = iv_div(iv_sub(iv_div_pos_int(iv_scale_int(w2n, 2 * ma * mb), Mab), iv_from_int(ma * mb)), u2n)
    T_R = iv_div_pos_int(iv_scale_int(V2n, mc * Mab), 2 * M_TOT)
    U_ac = iv_div(iv_from_int(ma * mc), dac)
    U_bc = iv_div(iv_from_int(mb * mc), dbc)
    return iv_sub(iv_sub(iv_add(h_bin, T_R), U_ac), U_bc)


def check_escape_iv(x_iv, pair, r_max_rat=(7, 5)):
    """Verify all 6 hypotheses of the Escape & Non-Collision Theorem in exact B-bit intervals."""
    if pair != (1, 2):
        return False, {}
    u1, u2, w1, w2, R1, R2, V1, V2 = x_iv
    r_max = iv_from_rat(r_max_rat[0], r_max_rat[1])
    r_norm = iv_add(iv_sq(u1), iv_sq(u2))
    rho = iv_sqrt(iv_add(iv_sq(R1), iv_sq(R2)))
    drho = iv_div(iv_add(iv_mul(R1, V1), iv_mul(R2, V2)), rho)
    # L23 = mu23 * (r x v) = (20/9) * 2 * (u1*w2 - u2*w1) = (40/9) * (u1*w2 - u2*w1)
    L23 = iv_div_pos_int(iv_scale_int(iv_sub(iv_mul(u1, w2), iv_mul(u2, w1)), 40), 9)

    ok1 = r_norm[1] < r_max[0]
    alpha_rmax = iv_div_pos_int(iv_scale_int(r_max, 5), 9)
    u0 = iv_sub(rho, alpha_rmax)
    ok2 = u0[0] > 0
    ok3 = drho[0] > 0
    if not (ok1 and ok2 and ok3):
        return False, {}
    vmin2 = iv_sub(iv_sq(drho), iv_div(iv_from_int(24), u0))
    ok4 = vmin2[0] > 0
    if not ok4:
        return False, {}
    vmin = iv_sqrt(vmin2)
    c_val = iv_sub(iv_add(iv_neg(E_IV), iv_div_pos_int(iv_scale_int(vmin2, 9), 8)),
                   iv_div(iv_from_int(27), u0))
    r_bound = iv_div(iv_from_int(20), c_val) if c_val[0] > 0 else (ONE << 20, ONE << 20)
    ok5 = c_val[0] > 0 and r_bound[1] < r_max[0]
    u0_2 = iv_sq(u0)
    u0_3 = iv_mul(u0_2, u0)
    bracket = iv_add(iv_div((ONE, ONE), iv_scale_int(u0_2, 2)),
                     iv_div(alpha_rmax, iv_scale_int(u0_3, 3)))
    dL = iv_mul(iv_div(iv_scale_int(iv_sq(r_max), 20), vmin), bracket)
    abs_L23_lo = L23[0] if L23[0] > 0 else (-L23[1] if L23[1] < 0 else 0)
    ok6 = dL[1] < abs_L23_lo
    L_min_lo = abs_L23_lo - dL[1]
    r_min_lo = (iv_div_pos_int(iv_scale_int(iv_sq((L_min_lo, L_min_lo)), 9), 800)[0] / ONE) if L_min_lo > 0 else 0.0
    info = {
        "r_max": r_max_rat[0] / r_max_rat[1],
        "r_hi": r_norm[1] / ONE,
        "rho_lo": rho[0] / ONE,
        "u0_lo": u0[0] / ONE,
        "drho_lo": drho[0] / ONE,
        "vmin_lo": vmin[0] / ONE,
        "c_lo": c_val[0] / ONE,
        "r_bound_hi": r_bound[1] / ONE,
        "abs_L23_lo": abs_L23_lo / ONE,
        "dL_hi": dL[1] / ONE,
        "L_min_lo": L_min_lo / ONE,
        "r_min_lo": r_min_lo,
    }
    return (ok1 and ok2 and ok3 and ok4 and ok5 and ok6), info


def main():
    # Exact initial data at t = 0 in Jacobi + Levi-Civita coordinates for pair (1, 2) (masses 4, 5):
    # q1=(1,3), q2=(-2,-1), q3=(1,-1), v1=v2=v3=(0,0)
    # r = q3 - q2 = (3, 0) => u = (sqrt(3), 0), w = (0, 0)
    # R = q1 - (4 q2 + 5 q3)/9 = (4/3, 4), V = (0, 0)
    pair = (1, 2)
    init_iv = [iv_sqrt(iv_from_int(3)), (0, 0), (0, 0), (0, 0),
               iv_from_rat(4, 3), iv_from_int(4), (0, 0), (0, 0)]

    # Sanity-check exact initial energy containment
    H0 = energy_lc_iv(init_iv, pair)
    assert H0[0] <= E_IV[1] and E_IV[0] <= H0[1], "Initial energy mismatch"

    m = [iv_mid(x) for x in init_iv]
    A = [[ONE if i == j else 0 for j in range(8)] for i in range(8)]
    r = [(init_iv[i][0] - m[i], init_iv[i][1] - m[i]) for i in range(8)]
    t_rig = (0, 0)  # Rigorous enclosure of physical time T via dt/ds = |u|^2 in [u2n_lo, u2n_hi]
    t_mid = (0, 0)  # Midpoint physical time estimate (for progress logging only)

    order = 22
    jac_order = 6
    steps = 0
    switches = 0
    min_d_global = [math.inf, math.inf, math.inf]  # lower bounds on d12, d13, d23 across [0, T]
    pairs_list = [(0, 1), (0, 2), (1, 2)]
    next_rep = 10.0

    while t_mid[0] / ONE < 70.0:
        m_iv = [(m[i], m[i]) for i in range(8)]
        coeffs = taylor_lc_iv(m_iv, pair, order)

        # Heuristic initial step-size guess (always rigorously validated below)
        max_last = max(iv_abs_max(c[order]) for c in coeffs[:8])
        max_prev = max(iv_abs_max(c[order - 1]) for c in coeffs[:8])
        h1 = 2.0 ** ((-80.0 - (math.log2(max_last) - B)) / order) if max_last > 0 else 0.1
        h2 = 2.0 ** ((-80.0 - (math.log2(max_prev) - B)) / (order - 1)) if max_prev > 0 else 0.1
        h_f = min(h1, h2, 0.25) * 0.78

        xbox = box_of_par(m, A, r)
        xbox_lo = [_dyadic_to_float_down(x[0]) for x in xbox]
        xbox_hi = [_dyadic_to_float_up(x[1]) for x in xbox]
        A_m, A_r = exact_mat_to_mr(A)

        while True:
            h_int = max(1, int(h_f * (1 << 24)))
            h_dyad = h_int << (B - 24)
            h_f_exact = h_int / (1 << 24)  # exact in binary64 (24 <= 53)
            ap = find_apriori_box_py(xbox_lo, xbox_hi, h_f_exact, pair)
            if ap is None:
                h_f *= 0.5
                continue
            b_lo, b_hi, u2n_lo, u2n_hi, Sac_lo, Sbc_lo = ap
            rem_mr, _ = taylor_remainder_py(b_lo, b_hi, pair, order + 1)
            hp = (1.0, 0.0)
            for _ in range(order + 1):
                hp = mr_mul(hp, (h_f_exact, 0.0))
            rem_scaled = [mr_to_lohi(mr_mul(rem_mr[i], hp)) for i in range(8)]
            if not all(math.isfinite(lo) and math.isfinite(hi) for lo, hi in rem_scaled):
                h_f *= 0.6
                continue
            max_rem = max(max(abs(lo), abs(hi)) for lo, hi in rem_scaled)
            if max_rem > 1e-21:
                factor = min(0.85, (1e-23 / max_rem) ** (1.0 / (order + 1)))
                h_f *= max(0.3, factor)
                continue

            jac_res = enclose_flow_jac_mr(xbox_lo, xbox_hi, b_lo, b_hi, A_m, A_r, h_f_exact, pair, jac_order)
            if jac_res is None:
                h_f *= 0.6
                continue
            MA_m, MA_r = jac_res
            if float(np.max(MA_r)) > 1e-3:
                h_f *= 0.6
                continue
            break

        # Record certified pairwise distance lower bounds on this step's a priori box B
        a, b = pair
        c = 3 - a - b
        # Pair (a, b) has distance |r| = |u|^2 >= u2n_lo > 0
        # Pair (a, c) has distance sqrt(Sac) >= sqrt(Sac_lo) > 0
        # Pair (b, c) has distance sqrt(Sbc) >= sqrt(Sbc_lo) > 0
        idx_ab = pairs_list.index((min(a, b), max(a, b)))
        idx_ac = pairs_list.index((min(a, c), max(a, c)))
        idx_bc = pairs_list.index((min(b, c), max(b, c)))
        min_d_global[idx_ab] = min(min_d_global[idx_ab], u2n_lo)
        min_d_global[idx_ac] = min(min_d_global[idx_ac], math.sqrt(Sac_lo))
        min_d_global[idx_bc] = min(min_d_global[idx_bc], math.sqrt(Sbc_lo))

        # Midpoint Taylor polynomial + Lagrange remainder in exact B-bit dyadic intervals
        h_iv = (h_dyad, h_dyad)
        Tm = [eval_poly_iv(coeffs[i], h_iv) for i in range(8)]
        Z_iv = [float_to_dyadic_iv(lo, hi) for lo, hi in rem_scaled]
        TmZ = [iv_add(Tm[i], Z_iv[i]) for i in range(8)]

        # Convert flow Jacobian enclosure M*A to exact B-bit dyadic interval matrix
        MA_d = MA_r * UP + (np.abs(MA_m) * PHI + ETA)
        MA_lo = MA_m - MA_d
        MA_hi = MA_m + MA_d
        if not (np.all(np.isfinite(MA_lo)) and np.all(np.isfinite(MA_hi))):
            raise RuntimeError("Non-finite Jacobian enclosure")
        MA_iv = [[float_to_dyadic_iv(float(MA_lo[i, j]), float(MA_hi[i, j])) for j in range(8)] for i in range(8)]

        # Lohner QR re-orthogonalization in exact B-bit integers
        r_rad = np.array([max(iv_abs_max(r[j]) / ONE, 1e-40) for j in range(8)])
        perm = np.argsort(-(np.linalg.norm(MA_m, axis=0) * r_rad))
        A_new = mgs_dyadic(MA_m[:, perm])
        A_new_inv = enclose_inv_orth_dyadic(A_new)

        m_new = [iv_mid(TmZ[i]) for i in range(8)]
        z_iv = [(TmZ[i][0] - m_new[i], TmZ[i][1] - m_new[i]) for i in range(8)]
        D_iv = mat_mul_iv(A_new_inv, MA_iv)
        r_new = [iv_add(a_i, b_i) for a_i, b_i in zip(mat_vec_iv(A_new_inv, z_iv), mat_vec_iv(D_iv, r))]

        # Rigorous physical time enclosure: dt/ds = |u(s)|^2 in [u2n_lo, u2n_hi] on B
        dt_rig_iv = iv_mul(float_to_dyadic_iv(u2n_lo, u2n_hi), h_iv)
        t_rig = iv_add(t_rig, dt_rig_iv)
        t_mid = iv_add(t_mid, eval_poly_iv(coeffs[8], h_iv))

        m, A, r = m_new, A_new, r_new
        steps += 1

        # Dynamic pair switching when another pair becomes significantly closer
        q = phys_pos_from_lc_iv([(m[i], m[i]) for i in range(8)], pair)
        dists = [math.hypot(iv_mid(iv_sub(q[j][0], q[i][0])) / ONE,
                            iv_mid(iv_sub(q[j][1], q[i][1])) / ONE) for (i, j) in pairs_list]
        cur_idx = pairs_list.index(pair)
        best_idx = min(range(3), key=lambda k: dists[k])
        if best_idx != cur_idx and dists[best_idx] < 0.7 * dists[cur_idx]:
            new_pair = pairs_list[best_idx]
            m, A, r = switch_pair_rigorous(m, A, r, pair, new_pair)
            pair = new_pair
            switches += 1

        tf = t_mid[0] / ONE
        if tf >= next_rep:
            xbox_now = box_of_par(m, A, r)
            max_w = max((x[1] - x[0]) / ONE for x in xbox_now)
            print(f"t~{tf:6.2f} (rigorous T in [{t_rig[0]/ONE:.3f}, {t_rig[1]/ONE:.3f}])  steps={steps:4d}  sw={switches:2d}  max_width={max_w:.3e}")
            next_rep += 10.0

        # Certify permanent escape & global non-collision once well into ejection (T_mid >= 63)
        if tf >= 63.0 and pair == (1, 2):
            xbox_now = box_of_par(m, A, r)
            ok, info = check_escape_iv(xbox_now, pair, r_max_rat=(7, 5))
            if ok:
                # Independent energy consistency check at final state
                H_final = energy_lc_iv(xbox_now, pair)
                assert H_final[0] <= E_IV[1] and E_IV[0] <= H_final[1], "Final energy consistency failed"
                assert all(d > 0.0 for d in min_d_global), "Non-positive distance lower bound"
                max_w = max((x[1] - x[0]) / ONE for x in xbox_now)
                print(f"CERTIFIED ESCAPE AND NO COLLISIONS at T ~ {tf:.6f} (rigorous T in [{t_rig[0]/ONE:.4f}, {t_rig[1]/ONE:.4f}])")
                print(f"Validated steps: {steps}, pair switches: {switches}, final max state width: {max_w:.3e}")
                print(f"Certified global min distances on [0, T]: d12>={min_d_global[0]:.3e}, d13>={min_d_global[1]:.3e}, d23>={min_d_global[2]:.3e}")
                print(f"Final energy enclosure H(T) in [{H_final[0]/ONE:.12f}, {H_final[1]/ONE:.12f}] (exact E = -769/60 = {-769/60:.12f})")
                print(f"Escape theorem bounds (r_max = 7/5 = {info['r_max']:.2f}):")
                print(f"  (1) |r(T)| <= {info['r_hi']:.6f} < {info['r_max']:.2f}")
                print(f"  (2) u0 = rho(T) - (5/9)r_max >= {info['u0_lo']:.6f} > 0  (rho(T) >= {info['rho_lo']:.6f})")
                print(f"  (3) drho(T) >= {info['drho_lo']:.6f} > 0")
                print(f"  (4) v_min >= {info['vmin_lo']:.6f} > 0")
                print(f"  (5) c >= {info['c_lo']:.6f} > 0,  20/c <= {info['r_bound_hi']:.6f} < {info['r_max']:.2f}")
                print(f"  (6) Delta_L <= {info['dL_hi']:.6f} < {info['abs_L23_lo']:.6f} <= |L23(T)|  =>  |L23(t)| >= {info['L_min_lo']:.6f},  |r(t)| >= {info['r_min_lo']:.6e} > 0")
                print(json.dumps({"interval": ["1", "1"]}))
                return

    raise RuntimeError("Failed to certify escape within time horizon")


if __name__ == "__main__":
    main()
