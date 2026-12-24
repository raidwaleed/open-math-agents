#!/usr/bin/env python3
"""
Certified two-sided enclosure for the ground-state energy per electron of the
3D spin-unpolarised uniform electron gas (jellium) at r_s = 1, in Hartree.

Pure Python 3.12 stdlib, 100% deterministic, zero floating-point arithmetic:
every real quantity is enclosed in an exact scaled-integer outward-rounded
interval [lo, hi] representing [lo / SCALE, hi / SCALE] with SCALE = 10**24.

Upper bound:
  Exact variational energy of the closed-shell plane-wave Hartree-Fock Slater
  determinant in the thermodynamic limit:
      e_HF = (3/10) k_F^2 - (3/(4 pi)) k_F,   k_F = (9 pi / 4)^(1/3).

Lower bound:
  1. Translation and spin-flip averaging of the periodic ground state Gamma_N.
  2. Exact finite-box periodic Lieb-Narnhofer decomposition for uniform ball
     smearing rho_R (L > 4R):
       V_N / N >= -(3/(5R) + 3 R^2 / 10)
                  + (1/(2 N V)) sum_{k != 0} (4 pi / k^2) |rho_hat_R(k)|^2 <rho_k^dag rho_k>.
  3. Exact monotone right-endpoint Riemann lower bound for the Gaussian
     resolution 4 pi / k^2 = int_0^infty 4 pi exp(-t k^2) dt:
       4 pi / k^2 >= sum_{j=1}^M 4 pi (t_j - t_{j-1}) exp(-t_j k^2).
  4. Translation-invariant 1-body commutator positivity for each smoothed ball
     kernel P_{R, t_j} = rho_R * G_{t_j} (M = R_P + D_P + D_P^dag):
       <M^2> >= (delta/(1+delta)) <[D_P^dag, D_P]> - delta * Tr(Gamma_N D_P D_P^dag),
     where Tr(Gamma_N [R_P, D_P]) = 0 identically by momentum conservation.
  5. Exact 1-sided 2-shell Fermi-ball kinetic-excitation bound over the entire
     domain 0 <= f <= 1, t_ex >= t_ex^min(f), certified exhaustively by
     adaptive 2D interval subdivision.
"""
import json
import math
from fractions import Fraction

SCALE = 10**24
ONE = (SCALE, SCALE)
ZERO = (0, 0)


# ==============================================================================
# 1. Exact scaled-integer outward-rounded interval arithmetic (SCALE = 10**24)
# ==============================================================================

def iv_from_int(k):
    v = k * SCALE
    return (v, v)


def iv_from_frac(num, den):
    if den < 0:
        num, den = -num, -den
    p = num * SCALE
    return (p // den, -((-p) // den))


def iv_add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def iv_sub(a, b):
    return (a[0] - b[1], a[1] - b[0])


def iv_neg(a):
    return (-a[1], -a[0])


def iv_mul_int(a, k):
    if k >= 0:
        return (a[0] * k, a[1] * k)
    return (a[1] * k, a[0] * k)


def iv_div_int(a, k):
    if k < 0:
        a = (-a[1], -a[0])
        k = -k
    return (a[0] // k, -((-a[1]) // k))


def iv_mul(a, b):
    p00 = a[0] * b[0]
    p01 = a[0] * b[1]
    p10 = a[1] * b[0]
    p11 = a[1] * b[1]
    return (min(p00, p01, p10, p11) // SCALE, -((-max(p00, p01, p10, p11)) // SCALE))


def iv_sq(a):
    if a[0] >= 0:
        return ((a[0] * a[0]) // SCALE, -((-(a[1] * a[1])) // SCALE))
    if a[1] <= 0:
        return ((a[1] * a[1]) // SCALE, -((-(a[0] * a[0])) // SCALE))
    m = max(-a[0], a[1])
    return (0, -((-(m * m)) // SCALE))


def iv_div(a, b):
    assert b[0] > 0 or b[1] < 0, f"Division by interval containing zero: {b}"
    if b[1] < 0:
        a = (-a[1], -a[0])
        b = (-b[1], -b[0])
    lo = (a[0] * SCALE) // b[1] if a[0] >= 0 else (a[0] * SCALE) // b[0]
    hi = -((-(a[1] * SCALE)) // b[0]) if a[1] >= 0 else -((-(a[1] * SCALE)) // b[1])
    return (lo, hi)


def iv_sqrt(a):
    assert a[0] >= 0, f"sqrt of negative interval: {a}"
    lo = math.isqrt(a[0] * SCALE)
    x = a[1] * SCALE
    hi = math.isqrt(x)
    if hi * hi < x:
        hi += 1
    return (lo, hi)


def _icbrt_floor(n):
    assert n >= 0
    if n == 0:
        return 0
    x = 1 << ((n.bit_length() + 2) // 3)
    while True:
        nx = (2 * x + n // (x * x)) // 3
        if nx >= x:
            break
        x = nx
    while (x + 1) ** 3 <= n:
        x += 1
    while x ** 3 > n:
        x -= 1
    return x


def iv_cbrt(a):
    assert a[0] >= 0, f"cbrt of negative interval: {a}"
    s2 = SCALE * SCALE
    lo = _icbrt_floor(a[0] * s2)
    x = a[1] * s2
    hi = _icbrt_floor(x)
    if hi ** 3 < x:
        hi += 1
    return (lo, hi)


def iv_pow53(a):
    c = iv_cbrt(a)
    return iv_mul(a, iv_sq(c))


def iv_intersect(a, b):
    lo = max(a[0], b[0])
    hi = min(a[1], b[1])
    assert lo <= hi, f"Empty intersection: {a} cap {b}"
    return (lo, hi)


def fmt_dec(x_int, digits=10):
    """Format scaled integer x_int / SCALE as exact decimal string without floats."""
    sign = "-" if x_int < 0 else ""
    ax = -x_int if x_int < 0 else x_int
    q, r = divmod(ax, SCALE)
    frac_str = str(r).zfill(24)[:digits]
    return f"{sign}{q}.{frac_str}"


# ==============================================================================
# 2. Outward-verified transcendental constants and functions
# ==============================================================================

def compute_pi_iv():
    """Machin's formula pi = 16*atan(1/5) - 4*atan(1/239) with exact alternating bounds."""
    def atan_recip(m):
        EXTRA = 10**14
        W = SCALE * EXTRA
        m2 = m * m
        s_lo = 0
        s_hi = 0
        den = m
        k = 0
        while True:
            d = den * (2 * k + 1)
            q_lo = W // d
            q_hi = -((-W) // d)
            if k % 2 == 0:
                s_lo += q_lo
                s_hi += q_hi
            else:
                s_lo -= q_hi
                s_hi -= q_lo
                if q_lo == 0:
                    s_hi += 1
                    break
            den *= m2
            k += 1
        return (s_lo // EXTRA, -((-s_hi) // EXTRA))

    return iv_sub(iv_mul_int(atan_recip(5), 16), iv_mul_int(atan_recip(239), 4))


PI_IV = compute_pi_iv()
PI_HALF_IV = iv_div_int(PI_IV, 2)
SQRT_PI_IV = iv_sqrt(PI_IV)
PI_SQ_IV = iv_sq(PI_IV)
PI_32_IV = iv_mul(PI_IV, SQRT_PI_IV)


def _exp_neg_scalar(x_int):
    """Exact interval [lo, hi] for exp(-x_int / SCALE) with x_int >= 0."""
    if x_int == 0:
        return ONE
    k = 0
    while (x_int << 2) > (SCALE << k):
        k += 1
    u_lo = x_int >> k
    u_hi = (x_int + (1 << k) - 1) >> k

    EXTRA = 10**8
    W = SCALE * EXTRA

    def exp_neg_small_lo(v):
        s = W
        t_lo = W
        t_hi = W
        m = 1
        while True:
            t_lo = (t_lo * v) // (SCALE * m)
            t_hi = -((-(t_hi * v)) // (SCALE * m))
            if m % 2 == 1:
                s -= t_hi
                if t_hi <= 1:
                    break
            else:
                s += t_lo
            m += 1
        return max(0, s // EXTRA)

    def exp_neg_small_hi(v):
        s = W
        t_lo = W
        t_hi = W
        m = 1
        while True:
            t_lo = (t_lo * v) // (SCALE * m)
            t_hi = -((-(t_hi * v)) // (SCALE * m))
            if m % 2 == 1:
                s -= t_lo
            else:
                s += t_hi
                if t_hi <= 1:
                    break
            m += 1
        return -((-s) // EXTRA)

    iv = (exp_neg_small_lo(u_hi), exp_neg_small_hi(u_lo))
    for _ in range(k):
        iv = iv_sq(iv)
    return iv


def iv_exp_neg(a):
    assert a[0] >= 0
    return (_exp_neg_scalar(a[1])[0], _exp_neg_scalar(a[0])[1])


def _sin_cos_small_iv(u):
    """Exact intervals (sin(u), cos(u)) for |u| <= 1.6."""
    assert abs(u[0]) <= 2 * SCALE and abs(u[1]) <= 2 * SCALE
    u_mid = (u[0] + u[1]) // 2
    rad = (u[1] - u[0] + 1) // 2

    EXTRA = 10**8
    W = SCALE * EXTRA

    def sc_scalar(v):
        sgn = 1
        if v < 0:
            v = -v
            sgn = -1
        c_lo = W
        c_hi = W
        t_lo = W
        t_hi = W
        k = 1
        while True:
            d = (2 * k - 1) * (2 * k)
            t_lo = (t_lo * v) // SCALE
            t_lo = (t_lo * v) // (SCALE * d)
            t_hi = -((-(t_hi * v)) // SCALE)
            t_hi = -((-(t_hi * v)) // (SCALE * d))
            if k % 2 == 1:
                c_lo -= t_hi
                c_hi -= t_lo
                if t_hi <= 1 and k >= 3:
                    c_hi += 1
                    break
            else:
                c_lo += t_lo
                c_hi += t_hi
                if t_hi <= 1 and k >= 3:
                    c_lo -= 1
                    break
            k += 1

        s_lo = v * EXTRA
        s_hi = v * EXTRA
        t_lo = s_lo
        t_hi = s_hi
        k = 1
        while True:
            d = (2 * k) * (2 * k + 1)
            t_lo = (t_lo * v) // SCALE
            t_lo = (t_lo * v) // (SCALE * d)
            t_hi = -((-(t_hi * v)) // SCALE)
            t_hi = -((-(t_hi * v)) // (SCALE * d))
            if k % 2 == 1:
                s_lo -= t_hi
                s_hi -= t_lo
                if t_hi <= 1 and k >= 3:
                    s_hi += 1
                    break
            else:
                s_lo += t_lo
                s_hi += t_hi
                if t_hi <= 1 and k >= 3:
                    s_lo -= 1
                    break
            k += 1
        sv = (s_lo // EXTRA, -((-s_hi) // EXTRA))
        cv = (c_lo // EXTRA, -((-c_hi) // EXTRA))
        if sgn < 0:
            sv = (-sv[1], -sv[0])
        return sv, cv

    sv, cv = sc_scalar(u_mid)
    sv = (max(-SCALE, sv[0] - rad), min(SCALE, sv[1] + rad))
    cv = (max(-SCALE, cv[0] - rad), min(SCALE, cv[1] + rad))
    return sv, cv


def iv_sin_cos(x):
    x_mid = (x[0] + x[1]) // 2
    pi_half_mid = (PI_HALF_IV[0] + PI_HALF_IV[1]) // 2
    q = (x_mid + pi_half_mid // 2) // pi_half_mid
    rem = iv_sub(x, iv_mul_int(PI_HALF_IV, q))
    sv, cv = _sin_cos_small_iv(rem)
    r = q % 4
    if r == 0:
        return sv, cv
    if r == 1:
        return cv, iv_neg(sv)
    if r == 2:
        return iv_neg(sv), iv_neg(cv)
    return iv_neg(cv), sv


def iv_erf_scalar(a_int):
    if a_int == 0:
        return ZERO
    if a_int > 5 * SCALE:
        a_iv = (a_int, a_int)
        a2 = iv_sq(a_iv)
        ea2 = iv_exp_neg(a2)
        den = iv_mul(SQRT_PI_IV, a_iv)
        erfc_hi = iv_div(ea2, den)[1]
        factor = iv_sub(ONE, iv_div(ONE, iv_mul_int(a2, 2)))
        erfc_lo = iv_mul(iv_div(ea2, den), factor)[0]
        return (max(0, SCALE - erfc_hi), min(SCALE, SCALE - erfc_lo))
    EXTRA = 10**18
    s_lo = a_int * EXTRA
    s_hi = a_int * EXTRA
    p_lo = a_int * EXTRA
    p_hi = a_int * EXTRA
    m = 1
    while True:
        p_lo = (p_lo * a_int) // SCALE
        p_lo = (p_lo * a_int) // (SCALE * m)
        p_hi = -((-(p_hi * a_int)) // SCALE)
        p_hi = -((-(p_hi * a_int)) // (SCALE * m))
        d = 2 * m + 1
        t_lo = p_lo // d
        t_hi = -((-p_hi) // d)
        if m % 2 == 1:
            s_lo -= t_hi
            s_hi -= t_lo
            if t_hi <= 1 and m >= 35:
                s_hi += 1
                break
        else:
            s_lo += t_lo
            s_hi += t_hi
            if t_hi <= 1 and m >= 35:
                s_lo -= 1
                break
        m += 1
    s_iv = (s_lo // EXTRA, -((-s_hi) // EXTRA))
    res = iv_div(iv_mul_int(s_iv, 2), SQRT_PI_IV)
    return (max(0, res[0]), min(SCALE, res[1]))


def iv_erf(a):
    assert a[0] >= 0
    return (iv_erf_scalar(a[0])[0], iv_erf_scalar(a[1])[1])


# ==============================================================================
# 3. Exact UEG constants at r_s = 1
# ==============================================================================

N_IV = iv_div(iv_from_int(3), iv_mul_int(PI_IV, 4))
KF3_IV = iv_div(iv_mul_int(PI_IV, 9), iv_from_int(4))
KF_IV = iv_cbrt(KF3_IV)
KF2_IV = iv_sq(KF_IV)
T0_IV = iv_div_int(iv_mul_int(KF2_IV, 3), 10)
EX_IV = iv_neg(iv_div(iv_mul_int(KF_IV, 3), iv_mul_int(PI_IV, 4)))
EHF_IV = iv_add(T0_IV, EX_IV)
EF_IV = iv_div_int(KF2_IV, 2)
TWO_PI_OVER_N_IV = iv_div(iv_mul_int(PI_IV, 2), N_IV)


# ==============================================================================
# 4. Exact ball form-factor, L2^2(R, t), C_{R, t}, and W_in + W_out certification
# ==============================================================================

def iv_phi_scalar(x_iv):
    if x_iv[1] <= SCALE:
        x2 = iv_sq(x_iv)
        s = ONE
        pow_x2 = ONE
        fact = 6
        for m in range(1, 10):
            pow_x2 = iv_mul(pow_x2, x2)
            fact *= (2 * m + 2) * (2 * m + 3)
            term = iv_div_int(iv_mul_int(pow_x2, 3 * (2 * m + 2)), fact)
            s = iv_sub(s, term) if (m % 2 == 1) else iv_add(s, term)
        rem = iv_from_frac(1, 10**20)
        return iv_intersect((s[0], s[1] + rem[1]), (-SCALE, SCALE))
    sv, cv = iv_sin_cos(x_iv)
    num = iv_mul_int(iv_sub(sv, iv_mul(x_iv, cv)), 3)
    x3 = iv_mul(iv_sq(x_iv), x_iv)
    return iv_intersect(iv_div(num, x3), (-SCALE, SCALE))


def iv_phi_on_bin(xa, xb):
    xm = (xa + xb) // 2
    half_w = (xb - xa + 1) // 2
    val = iv_phi_scalar((xm, xm))
    lip = (3 * half_w + 7) // 8
    return iv_intersect((val[0] - lip, val[1] + lip), (-SCALE, SCALE))


def iv_S_HF_pt(q_int):
    two_kF_hi = 2 * KF_IV[1]
    if q_int >= two_kF_hi:
        return ONE
    x = iv_div((q_int, q_int), KF_IV)
    if x[0] >= 2 * SCALE:
        return ONE
    x3 = iv_mul(iv_sq(x), x)
    val = iv_sub(iv_div_int(iv_mul_int(x, 3), 4), iv_div_int(x3, 16))
    return iv_intersect(val, (0, SCALE))


def iv_L2_sq(R_iv, t_iv):
    a = iv_div(R_iv, iv_sqrt(t_iv))
    R3 = iv_mul(iv_sq(R_iv), R_iv)
    pref = iv_div(iv_from_int(3), iv_mul(R3, PI_32_IV))
    if a[1] < SCALE // 2:
        a2 = iv_sq(a)
        a3 = iv_mul(a2, a)
        s = ZERO
        p = ONE
        for m in range(24):
            if m > 0:
                p = iv_div_int(iv_mul(p, a2), m)
            denom = 4 * (2 * m + 3) * (m + 2) * (m + 3)
            term = iv_div_int(iv_mul_int(p, 3), denom)
            s = iv_add(s, term) if (m % 2 == 0) else iv_sub(s, term)
        return iv_mul(pref, iv_mul(a3, (s[0], s[1] + 1)))
    a2 = iv_sq(a)
    a3 = iv_mul(a2, a)
    ea2 = iv_exp_neg(a2)
    t1 = iv_mul(iv_div_int(SQRT_PI_IV, 4), iv_erf(a))
    t2 = iv_div(iv_from_int(3), iv_mul_int(a, 4))
    t3 = iv_div(ONE, iv_mul_int(a3, 2))
    t4 = iv_mul(ea2, iv_sub(iv_div(ONE, iv_mul_int(a, 4)), t3))
    val = iv_add(iv_add(iv_sub(t1, t2), t3), t4)
    return iv_mul(pref, val)


def precompute_R_data(R_frac, t_grid, nq_base=400, nr_in=50, nr_out=72):
    """
    For a single exact rational radius R and exact rational grid 0 = t_0 < t_1 < ... < t_M,
    certify for every j = 1..M:
      - dt_j = t_j - t_{j-1}
      - C_lo[j] <= C_{R, t_j}
      - W_hi[j] >= sup_{r <= k_F} w_in(r; R, t_j) + sup_{r >= k_F} w_out(r; R, t_j)
    """
    R_iv = iv_from_frac(R_frac.numerator, R_frac.denominator)
    ln_frac = -(Fraction(3, 5) / R_frac + Fraction(3, 10) * R_frac * R_frac)
    ln_lo = iv_from_frac(ln_frac.numerator, ln_frac.denominator)[0]

    kF_lo, kF_hi = KF_IV
    kF_lo_sq = kF_lo * kF_lo
    kF_hi_sq = kF_hi * kF_hi
    two_kF_hi = 2 * kF_hi
    five_kF_hi = 5 * kF_hi

    dq1 = (two_kF_hi + nq_base - 1) // nq_base
    nq1 = nq_base
    q_end1 = nq1 * dq1
    nq2 = nq_base // 2
    dq2 = (five_kF_hi - q_end1 + nq2 - 1) // nq2
    q_edges = [i * dq1 for i in range(nq1 + 1)] + [q_end1 + i * dq2 for i in range(1, nq2 + 1)]
    nb = len(q_edges) - 1

    two_pi2 = iv_mul_int(PI_SQ_IV, 2)

    base_lo = [0] * nb
    base_hi = [0] * nb
    q2_lo = [0] * nb
    q2_hi = [0] * nb
    one_minus_S_hi = [0] * nq1

    for i in range(nb):
        qa = q_edges[i]
        qb = q_edges[i + 1]
        q2_lo[i] = (qa * qa) // SCALE
        q2_hi[i] = -((-(qb * qb)) // SCALE)
        xa = iv_mul((qa, qa), R_iv)[0]
        xb = iv_mul((qb, qb), R_iv)[1]
        ph2 = iv_sq(iv_phi_on_bin(xa, xb))
        q3_diff = qb**3 - qa**3
        int_q2 = (q3_diff // (3 * SCALE * SCALE), -((-q3_diff) // (3 * SCALE * SCALE)))
        d3q_bin = iv_div(int_q2, two_pi2)
        b_iv = iv_mul(d3q_bin, ph2)
        base_lo[i] = b_iv[0]
        base_hi[i] = b_iv[1]
        if i < nq1:
            one_minus_S_hi[i] = SCALE - iv_S_HF_pt(qa)[0]

    def phi_geom_lo_pt(r_int, q_int):
        if q_int + r_int <= kF_lo:
            return SCALE
        if r_int == 0:
            return SCALE if q_int <= kF_lo else 0
        if q_int == 0:
            return SCALE if r_int <= kF_lo else 0
        diff = abs(r_int - q_int)
        if diff >= kF_lo:
            return 0
        num = kF_lo_sq - diff * diff
        return min(SCALE, max(0, (num * SCALE) // (4 * r_int * q_int)))

    dr_in = (kF_lo + nr_in - 1) // nr_in
    in_rows = []
    for j in range(nr_in):
        ra = j * dr_in
        rb = min(kF_lo, (j + 1) * dr_in)
        row = []
        for i in range(nq1):
            qb = q_edges[i + 1]
            pmin = min(phi_geom_lo_pt(ra, qb), phi_geom_lo_pt(rb, qb))
            if pmin > 0:
                row.append((i, pmin))
        in_rows.append(row)
    last_row = []
    for i in range(nq1):
        qb = q_edges[i + 1]
        dmax = max(abs(kF_lo - qb), abs(kF_hi - qb))
        if dmax < kF_lo:
            num = kF_lo_sq - dmax * dmax
            pmin = min(SCALE, max(0, (num * SCALE) // (4 * kF_hi * qb)))
            if pmin > 0:
                last_row.append((i, pmin))
    in_rows.append(last_row)

    r_max_out = 4 * kF_hi
    dr_out = (r_max_out - kF_lo + nr_out - 1) // nr_out
    out_rows = []
    for j in range(nr_out):
        ra = kF_lo + j * dr_out
        rb = min(r_max_out, kF_lo + (j + 1) * dr_out)
        if ra > kF_hi:
            rat2 = -((-(kF_hi_sq * SCALE)) // (ra * ra))
            one_m = max(0, SCALE - rat2)
            sq_lo = math.isqrt(one_m * SCALE)
            cap = -((-(SCALE - sq_lo)) // 2)
        else:
            cap = SCALE // 2
        row = []
        for i in range(nb):
            qa = q_edges[i]
            qb = q_edges[i + 1]
            if qb <= ra - kF_hi or qa >= rb + kF_hi:
                continue
            d = 0
            if ra > qb:
                d = ra - qb
            elif qa > rb:
                d = qa - rb
            if d >= kF_hi:
                continue
            if qa == 0:
                pmax = cap
            else:
                num = kF_hi_sq - d * d
                pmax = min(cap, -((-(num * SCALE)) // (4 * ra * qa)))
            if pmax > 0:
                row.append((i, pmax))
        out_rows.append(row)

    q_tail_iv = iv_mul_int((kF_lo, kF_lo), 3)
    q_tail_sq_iv = iv_sq(q_tail_iv)
    x_tail_iv = iv_mul(q_tail_iv, R_iv)
    x2 = iv_sq(x_tail_iv)
    x6 = iv_mul(iv_mul(x2, x2), x2)
    phi2_tail_hi = iv_div(iv_mul_int(iv_add(ONE, x2), 9), x6)[1]
    half_n_hi = iv_div_int(N_IV, 2)[1]

    dts = []
    C_los = []
    W_his = []
    M = len(t_grid) - 1
    for idx in range(1, M + 1):
        t_frac = t_grid[idx]
        dt_frac = t_frac - t_grid[idx - 1]
        t_iv = iv_from_frac(t_frac.numerator, t_frac.denominator)
        dt_lo = iv_from_frac(dt_frac.numerator, dt_frac.denominator)[0]

        L2_iv = iv_L2_sq(R_iv, t_iv)
        w_lo = [0] * nb
        w_hi = [0] * nb
        exc_hi = 0
        t_lo_int, t_hi_int = t_iv
        for i in range(nb):
            arg_lo = (t_lo_int * q2_lo[i]) // SCALE
            arg_hi = -((-(t_hi_int * q2_hi[i])) // SCALE)
            e_lo = _exp_neg_scalar(arg_hi)[0]
            e_hi = _exp_neg_scalar(arg_lo)[1]
            wl = (base_lo[i] * e_lo) // SCALE
            wh = -((-(base_hi[i] * e_hi)) // SCALE)
            w_lo[i] = wl
            w_hi[i] = wh
            if i < nq1:
                exc_hi += -((-(wh * one_minus_S_hi[i])) // SCALE)

        C_lo = (N_IV[0] * max(0, L2_iv[0] - exc_hi)) // SCALE

        F_in_lo = None
        for row in in_rows:
            s_lo = 0
            for i, pmin in row:
                s_lo += (w_lo[i] * pmin) // SCALE
            if F_in_lo is None or s_lo < F_in_lo:
                F_in_lo = s_lo

        F_out_hi = 0
        for row in out_rows:
            s_hi = 0
            for i, pmax in row:
                s_hi += -((-(w_hi[i] * pmax)) // SCALE)
            if s_hi > F_out_hi:
                F_out_hi = s_hi

        exp_tail_hi = iv_exp_neg(iv_mul(t_iv, q_tail_sq_iv))[1]
        h_tail_hi = -((-(exp_tail_hi * phi2_tail_hi)) // SCALE)
        F_tail_hi = -((-(half_n_hi * h_tail_hi)) // SCALE)
        if F_tail_hi > F_out_hi:
            F_out_hi = F_tail_hi

        W_hi = max(0, L2_iv[1] - F_in_lo) + F_out_hi
        dts.append(dt_lo)
        C_los.append(C_lo)
        W_his.append(W_hi)

    return (R_frac, ln_lo, dts, C_los, W_his)


# ==============================================================================
# 5. Exact 1-sided 2-shell kinetic-excitation inequalities
# ==============================================================================

def t_holes_min_iv(f_iv):
    if f_iv[1] == 0:
        return ZERO
    one_m_f = iv_sub(ONE, f_iv)
    p53 = iv_pow53(one_m_f)
    return iv_sub(iv_mul(EF_IV, f_iv), iv_mul(T0_IV, iv_sub(ONE, p53)))


def t_p_min_from_iv(v0_iv, df_iv):
    if df_iv[1] == 0:
        return ZERO
    a = iv_add(ONE, v0_iv)
    b = iv_add(a, df_iv)
    diff = iv_sub(iv_pow53(b), iv_pow53(a))
    return iv_sub(iv_mul(T0_IV, diff), iv_mul(EF_IV, df_iv))


def t_ex_min_iv(f_iv):
    return iv_mul(T0_IV, iv_sub(iv_add(iv_pow53(iv_add(ONE, f_iv)), iv_pow53(iv_sub(ONE, f_iv))), iv_from_int(2)))


def certified_s_hi(fa_iv, fb_iv, tb_iv, v1_list):
    """
    Certified upper bound on s = ||D_P^dag|| / (n ||P||_1) valid for ALL
    f in [fa, fb] and t_ex <= tb, using the 1-sided 2-shell split of P_+.
    """
    best_s_hi = iv_sqrt(fb_iv)[1]
    th_fa_lo = t_holes_min_iv(fa_iv)[0]

    for v1_iv in v1_list:
        lo_f2 = max(0, fa_iv[0] - v1_iv[0])
        hi_f2 = fb_iv[1]

        def g_lb_lo(f2_int):
            f2_iv = (f2_int, f2_int)
            f1_lo = max(0, fa_iv[0] - f2_int)
            tp1_lo = t_p_min_from_iv(ZERO, (f1_lo, f1_lo))[0]
            tp2_lo = t_p_min_from_iv(v1_iv, f2_iv)[0]
            return th_fa_lo + tp1_lo + tp2_lo

        if g_lb_lo(hi_f2) <= tb_iv[1]:
            f2_cert = hi_f2
        else:
            a_bs = lo_f2
            b_bs = hi_f2
            for _ in range(38):
                mid = (a_bs + b_bs) // 2
                if g_lb_lo(mid) > tb_iv[1]:
                    b_bs = mid
                else:
                    a_bs = mid
            assert g_lb_lo(b_bs) > tb_iv[1]
            f2_cert = b_bs

        s_cand_hi = iv_sqrt(iv_mul(v1_iv, fb_iv))[1] + iv_sqrt((f2_cert, f2_cert))[1]
        if s_cand_hi < best_s_hi:
            best_s_hi = s_cand_hi
    return best_s_hi


def eval_V_lb_on_box(R_data_list, fb_int, s_hi_int):
    best_v_lo = -((9 * SCALE) // 10)
    n_hi = N_IV[1]
    sn_hi = -((-(s_hi_int * n_hi)) // SCALE)
    B_hi = -((-(sn_hi * sn_hi)) // SCALE)
    sqB_hi = sn_hi
    fn_hi = -((-(fb_int * n_hi)) // SCALE)
    pref_lo = TWO_PI_OVER_N_IV[0]

    for (_, ln_lo, dts, C_los, W_his) in R_data_list:
        acc_lo = 0
        for j in range(len(dts)):
            sub_hi = -((-(fn_hi * W_his[j])) // SCALE)
            A_lo = C_los[j] - sub_hi
            if A_lo > B_hi:
                sqA_lo = math.isqrt(A_lo * SCALE)
                if sqA_lo > sqB_hi:
                    diff = sqA_lo - sqB_hi
                    M2_lo = (diff * diff) // SCALE
                    acc_lo += (dts[j] * M2_lo) // SCALE
        J_lo = (pref_lo * acc_lo) // SCALE
        v_lo = ln_lo + J_lo
        if v_lo > best_v_lo:
            best_v_lo = v_lo
    return best_v_lo


def main():
    ub_int = EHF_IV[1]

    # Exact rational right-endpoint t-grid (M = 110 points):
    # Dense on [0, 0.35], coarser on [0.35, 1.80]
    t_grid = [Fraction(0)]
    for k in range(1, 31):
        t_grid.append(Fraction(k * k, 45000))  # 0 .. 0.02
    for k in range(1, 61):
        t_grid.append(Fraction(2, 100) + Fraction(k * k, 12000))  # 0.02 .. 0.32
    for k in range(1, 21):
        t_grid.append(Fraction(32, 100) + Fraction(k * k, 270))  # 0.32 .. ~1.80
    for i in range(len(t_grid) - 1):
        assert t_grid[i] < t_grid[i + 1]

    R_list = [
        Fraction(19, 25),
        Fraction(21, 25),
        Fraction(9, 10),
        Fraction(93, 100),
        Fraction(24, 25),
        Fraction(1, 1),
    ]
    R_data_list = [precompute_R_data(R_f, t_grid, nq_base=400, nr_in=50, nr_out=72) for R_f in R_list]

    v1_fracs = [
        Fraction(1, 20), Fraction(2, 25), Fraction(3, 25), Fraction(4, 25),
        Fraction(11, 50), Fraction(3, 10), Fraction(21, 50), Fraction(3, 5), Fraction(9, 10),
    ]
    v1_list = [iv_from_frac(v.numerator, v.denominator) for v in v1_fracs]

    # Cutoff t_cut = 43/1000 = 0.043:
    t_cut_frac = Fraction(43, 1000)
    t_cut_iv = iv_from_frac(t_cut_frac.numerator, t_cut_frac.denominator)
    E_above_tcut_lo = T0_IV[0] + t_cut_iv[0] - (9 * SCALE) // 10

    f_max_frac = Fraction(19, 100)
    f_max_iv = iv_from_frac(f_max_frac.numerator, f_max_frac.denominator)
    assert t_ex_min_iv(f_max_iv)[0] > t_cut_iv[1], "f_max does not exceed t_cut!"

    # Adaptive 2D branch-and-bound over {(f, t_ex) : 0 <= f <= 0.19, t_ex^min(f) <= t_ex <= 0.043}:
    # Maintain a stack of boxes (fa_int, fb_int, ta_int, tb_int, depth).
    # First seed with 38 coarse columns of width 0.005 in f!
    # Target: refine any box whose certified lower bound is below our current best worst-case
    # threshold until box widths are <= 0.0005 in f and <= 0.0002 in t_ex!
    stack = []
    for i in range(38):
        fa_iv = iv_from_frac(i * 5, 1000)
        fb_iv = iv_from_frac((i + 1) * 5, 1000)
        tex_min_lo = t_ex_min_iv(fa_iv)[0]
        if tex_min_lo >= t_cut_iv[1]:
            continue
        stack.append((fa_iv[0], fb_iv[1], tex_min_lo, t_cut_iv[1]))

    # We want to certify the LARGEST global lower bound:
    # Use a simple best-first priority queue (refine the box with the SMALLEST e_lo)!
    import heapq
    heap = []
    boxes_eval = 0

    def eval_box(fa, fb, ta, tb):
        nonlocal boxes_eval
        boxes_eval += 1
        # Enforce t_ex >= t_ex^min(fa):
        t_min_lo = t_ex_min_iv((fa, fa))[0]
        if t_min_lo > ta:
            ta = t_min_lo
        if ta >= tb:
            return None  # empty / infeasible!
        # Lieb-Narnhofer floor:
        ln_lo = T0_IV[0] + ta - (9 * SCALE) // 10
        s_hi = certified_s_hi((fa, fa), (fb, fb), (tb, tb), v1_list)
        v_lo = eval_V_lb_on_box(R_data_list, fb, s_hi)
        e_lo = max(ln_lo, T0_IV[0] + ta + v_lo)
        return (e_lo, fa, fb, ta, tb)

    for (fa, fb, ta, tb) in stack:
        item = eval_box(fa, fb, ta, tb)
        if item is not None:
            heapq.heappush(heap, item)

    # Refine the minimum-e_lo box up to 900 splits (or until widths are tiny)
    min_df = SCALE // 4000   # 0.00025
    min_dt = SCALE // 20000  # 0.00005
    max_splits = 900
    splits = 0
    while splits < max_splits and heap:
        e_lo, fa, fb, ta, tb = heap[0]
        if e_lo >= E_above_tcut_lo:
            break
        df = fb - fa
        dt = tb - ta
        if df <= min_df and dt <= min_dt:
            break
        heapq.heappop(heap)
        splits += 1
        # Split along whichever dimension is proportionally wider (df/0.005 vs dt/0.001)
        if df > min_df and (dt <= min_dt or df >= 5 * dt):
            fm = (fa + fb) // 2
            c1 = eval_box(fa, fm, ta, tb)
            c2 = eval_box(fm, fb, ta, tb)
        else:
            tm = (ta + tb) // 2
            c1 = eval_box(fa, fb, ta, tm)
            c2 = eval_box(fa, fb, tm, tb)
        if c1 is not None:
            heapq.heappush(heap, c1)
        if c2 is not None:
            heapq.heappush(heap, c2)

    global_lb = min(E_above_tcut_lo, heap[0][0]) if heap else E_above_tcut_lo
    worst_box = heap[0] if heap else None

    # Round outward to clean exact rational strings (7 decimal places)
    D = 10**7
    lo_num = (global_lb * D) // SCALE
    hi_num = -((-(ub_int * D)) // SCALE)
    assert Fraction(lo_num, D) <= Fraction(global_lb, SCALE)
    assert Fraction(ub_int, SCALE) <= Fraction(hi_num, D)
    assert Fraction(lo_num, D) > Fraction(2049, 10000)
    assert Fraction(hi_num, D) < Fraction(6468, 10000)

    lo_str = f"{lo_num}/{D}"
    hi_str = f"{hi_num}/{D}"
    print(f"Certified 3D unpolarised UEG at r_s = 1 (pure exact-integer interval arithmetic, {boxes_eval} cells, {splits} adaptive splits):")
    print(f"  k_F  in [{fmt_dec(KF_IV[0], 12)}, {fmt_dec(KF_IV[1], 12)}]")
    print(f"  t_0  in [{fmt_dec(T0_IV[0], 12)}, {fmt_dec(T0_IV[1], 12)}]")
    print(f"  e_HF in [{fmt_dec(EHF_IV[0], 12)}, {fmt_dec(EHF_IV[1], 12)}]")
    print(f"  E_LB >= {fmt_dec(global_lb, 10)}  (t_cut floor = {fmt_dec(E_above_tcut_lo, 10)})")
    if worst_box is not None:
        _, wfa, wfb, wta, wtb = worst_box
        print(f"  Active bottleneck cell: f in [{fmt_dec(wfa, 6)}, {fmt_dec(wfb, 6)}], t_ex in [{fmt_dec(wta, 6)}, {fmt_dec(wtb, 6)}]")
    print(f"  Enclosure: [{lo_str}, {hi_str}]")
    print(json.dumps({"interval": [lo_str, hi_str]}))


if __name__ == "__main__":
    main()
