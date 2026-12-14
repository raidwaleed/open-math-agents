#!/usr/bin/env python3
"""Rigorous certified enclosure of the limiting steepness s_ext = H / lambda
of the extreme (120-degree corner) deep-water Stokes wave.

Proof summary:
  1. Limiting Nekrasov integral equation:
       theta(s) = (T theta)(s) := (1 / (3 pi)) int_0^pi K(s, t) * sin(theta(t)) / I_theta(t) dt,
     where I_theta(t) = int_0^t sin(theta(u)) du and K(s, t) = ln|sin((s+t)/2) / sin((s-t)/2)|.
  2. Explicit 80-term analytic approximation theta_0(s):
       theta_0(s) = (pi - s)/6 + sum_{k=1}^{10} d_k Theta_{alpha_k}(s) + sum_{n=1}^{70} a_n sin(n s),
     with exact rational exponents alpha_k and rational coefficients satisfying -1/6 + sum n a_n = 0.
     By the exact conjugate-harmonic identity K[Phi_alpha] = Theta_alpha,
       (T theta_0)(s) - theta_0(s) = (1/pi) int_0^pi K(s, t) rho(t) dt,
     enclosing ||T(theta_0) - theta_0||_inf <= delta using libm-free interval arithmetic + degree-4 Taylor jets.
  3. Contraction proof on B_+ = {theta in C([0, pi]) : theta(0)=pi/6, theta(pi)=0, theta >= 0, ||theta - theta_0||_inf <= r}:
     Prove ||DT(theta)||_{L^inf -> L^inf} <= q < 1 on B_+ by combining:
       - Analytic near-crest scaling bound on s in (0, s_0],
       - Vectorized Hermite-Hadamard interval bound on s in [s_0, pi],
       - Perturbation bound ||DT(theta) - DT(theta_0)||_inf <= C_pert * r.
     Verify delta / (1 - q) <= r and 0 < theta_0(s) < pi/2 on (0, pi).
     By the Banach Fixed Point Theorem and Kobayashi (2010) global uniqueness,
     the unique extreme Stokes wave theta* lies in B_+.
  4. Enclose s_ext = (3 / (4 pi)) * I_{theta*}(pi)^(2/3) * exp((1 / (3 pi)) int_0^pi ln I_{theta*}(s) ds).
"""
import decimal
from decimal import Decimal, localcontext
from fractions import Fraction
import json
import math
import sys
import numpy as np

# Verify IEEE-754 binary64 round-to-nearest-even
assert sys.float_info.radix == 2
assert sys.float_info.mant_dig == 53
assert sys.float_info.rounds == 1

# ============================================================================
# 1. Exact Mathematical Constants via Directed-Rounding Decimal (60 digits)
# ============================================================================

def _dec_arctan_inv(q_int, prec=65):
    """Rigorous [lo, hi] Decimal enclosure of arctan(1 / q_int) via alternating Taylor series."""
    q2 = q_int * q_int
    with localcontext() as ctx:
        ctx.prec = prec
        # Sum k = 0..K where K is odd so partial sum S_{K-1} > val > S_K
        # Term k: (-1)^k / ((2k+1) * q^(2k+1))
        lo = Decimal(0)
        hi = Decimal(0)
        q_pow = Decimal(q_int)
        # Need 1 / q^(2K+1) < 10^(-60)
        K = 0
        while True:
            ctx.rounding = decimal.ROUND_FLOOR
            t_dn = Decimal(1) / (Decimal(2 * K + 1) * q_pow)
            ctx.rounding = decimal.ROUND_CEILING
            t_up = Decimal(1) / (Decimal(2 * K + 1) * q_pow)
            if K % 2 == 0:
                ctx.rounding = decimal.ROUND_FLOOR
                lo += t_dn
                ctx.rounding = decimal.ROUND_CEILING
                hi += t_up
            else:
                ctx.rounding = decimal.ROUND_FLOOR
                lo -= t_up
                ctx.rounding = decimal.ROUND_CEILING
                hi -= t_dn
            if t_up < Decimal("1e-58"):
                # Remainder has sign of next term (-1)^(K+1) and magnitude < next term
                q_next = q_pow * q2
                ctx.rounding = decimal.ROUND_CEILING
                rem = Decimal(1) / (Decimal(2 * (K + 1) + 1) * q_next)
                if (K + 1) % 2 == 0:
                    hi += rem
                else:
                    ctx.rounding = decimal.ROUND_FLOOR
                    lo -= rem
                break
            q_pow *= q2
            K += 1
    assert lo <= hi
    return lo, hi

def _compute_exact_constants():
    """Compute rigorous binary64 intervals for pi, pi/2, 2*pi, ln(2), sqrt(2), sqrt(3)."""
    prec = 65
    a5_lo, a5_hi = _dec_arctan_inv(5, prec)
    a239_lo, a239_hi = _dec_arctan_inv(239, prec)
    with localcontext() as ctx:
        ctx.prec = prec
        ctx.rounding = decimal.ROUND_FLOOR
        pi_lo = Decimal(16) * a5_lo - Decimal(4) * a239_hi
        ctx.rounding = decimal.ROUND_CEILING
        pi_hi = Decimal(16) * a5_hi - Decimal(4) * a239_lo

        # ln(2) = 2 * sum_{k=0}^K 1 / ((2k+1) * 3^(2k+1))
        ln2_lo = Decimal(0)
        ln2_hi = Decimal(0)
        p3 = Decimal(3)
        K = 0
        while True:
            ctx.rounding = decimal.ROUND_FLOOR
            ln2_lo += Decimal(2) / (Decimal(2 * K + 1) * p3)
            ctx.rounding = decimal.ROUND_CEILING
            t_up = Decimal(2) / (Decimal(2 * K + 1) * p3)
            ln2_hi += t_up
            if t_up < Decimal("1e-58"):
                # Tail <= t_up * (1/9) / (1 - 1/9) = t_up / 8
                ctx.rounding = decimal.ROUND_CEILING
                ln2_hi += t_up / Decimal(8)
                break
            p3 *= 9
            K += 1

    # sqrt(2), sqrt(3) via exact integer sqrt at scale 10^55
    scale = 10 ** 55
    s2 = math.isqrt(2 * scale * scale)
    s3 = math.isqrt(3 * scale * scale)
    return {
        "pi": (Fraction(pi_lo), Fraction(pi_hi)),
        "ln2": (Fraction(ln2_lo), Fraction(ln2_hi)),
        "sqrt2": (Fraction(s2, scale), Fraction(s2 + 1, scale)),
        "sqrt3": (Fraction(s3, scale), Fraction(s3 + 1, scale)),
    }

def frac_to_iv(f_lo, f_hi=None):
    """Exact conversion of rational interval [f_lo, f_hi] to binary64 interval (lo, hi)."""
    if f_hi is None:
        f_hi = f_lo
    lo = float(f_lo)
    while Fraction(lo) > f_lo:
        lo = math.nextafter(lo, -math.inf)
    hi = float(f_hi)
    while Fraction(hi) < f_hi:
        hi = math.nextafter(hi, math.inf)
    assert lo <= hi and math.isfinite(lo) and math.isfinite(hi)
    return (np.float64(lo), np.float64(hi))

EXACT_C = _compute_exact_constants()
PI_IV = frac_to_iv(*EXACT_C["pi"])
HALF_PI_IV = frac_to_iv(EXACT_C["pi"][0] / 2, EXACT_C["pi"][1] / 2)
TWO_PI_IV = frac_to_iv(EXACT_C["pi"][0] * 2, EXACT_C["pi"][1] * 2)
PI_SIX_IV = frac_to_iv(EXACT_C["pi"][0] / 6, EXACT_C["pi"][1] / 6)
LN2_IV = frac_to_iv(*EXACT_C["ln2"])
SQRT2_IV = frac_to_iv(*EXACT_C["sqrt2"])
SQRT3_IV = frac_to_iv(*EXACT_C["sqrt3"])
SQRT3_HALF_IV = frac_to_iv(EXACT_C["sqrt3"][0] / 2, EXACT_C["sqrt3"][1] / 2)

# Precompute reciprocal factorials 1/k! as exact binary64 intervals
INV_FACT_IV = [frac_to_iv(Fraction(1, math.factorial(k))) for k in range(25)]
INV_ODD_IV = [frac_to_iv(Fraction(1, 2 * k + 1)) for k in range(15)]

# ============================================================================
# 2. Vectorized Outward-Rounded IEEE-754 Binary64 Interval Arithmetic (Libm-Free)
# ============================================================================

def dn(x):
    return np.nextafter(x, -np.inf)

def up(x):
    return np.nextafter(x, np.inf)

def iv_const(v):
    a = np.asarray(v, dtype=np.float64)
    return (a, a)

def iv_add(a, b):
    return (dn(a[0] + b[0]), up(a[1] + b[1]))

def iv_sub(a, b):
    return (dn(a[0] - b[1]), up(a[1] - b[0]))

def iv_neg(a):
    return (-a[1], -a[0])

def iv_mul(a, b):
    p1 = a[0] * b[0]
    p2 = a[0] * b[1]
    p3 = a[1] * b[0]
    p4 = a[1] * b[1]
    lo = dn(np.minimum(np.minimum(p1, p2), np.minimum(p3, p4)))
    hi = up(np.maximum(np.maximum(p1, p2), np.maximum(p3, p4)))
    return (lo, hi)

def iv_scale(a, c_lo, c_hi=None):
    if c_hi is None:
        c_hi = c_lo
    return iv_mul(a, (c_lo, c_hi))

def iv_sqr(a):
    p0 = a[0] * a[0]
    p1 = a[1] * a[1]
    hi = up(np.maximum(p0, p1))
    lo = np.where((a[0] <= 0.0) & (a[1] >= 0.0), 0.0, dn(np.minimum(p0, p1)))
    return (lo, hi)

def iv_div(a, b):
    if np.any((b[0] <= 0.0) & (b[1] >= 0.0)):
        raise ValueError("Interval division by zero")
    p1 = a[0] / b[0]
    p2 = a[0] / b[1]
    p3 = a[1] / b[0]
    p4 = a[1] / b[1]
    lo = dn(np.minimum(np.minimum(p1, p2), np.minimum(p3, p4)))
    hi = up(np.maximum(np.maximum(p1, p2), np.maximum(p3, p4)))
    return (lo, hi)

def iv_abs(a):
    lo = np.where((a[0] <= 0.0) & (a[1] >= 0.0), 0.0, np.minimum(np.abs(a[0]), np.abs(a[1])))
    hi = np.maximum(np.abs(a[0]), np.abs(a[1]))
    return (lo, hi)

def iv_sqrt(a):
    if np.any(a[0] < 0.0):
        raise ValueError("Interval sqrt of negative")
    lo = np.maximum(0.0, dn(np.sqrt(a[0])))
    hi = up(np.sqrt(a[1]))
    # Self-verify without trusting libm sqrt!
    while np.any(up(lo * lo) > a[0]):
        lo = np.where(up(lo * lo) > a[0], np.maximum(0.0, dn(lo)), lo)
    while np.any(dn(hi * hi) < a[1]):
        hi = np.where(dn(hi * hi) < a[1], up(hi), hi)
    return (lo, hi)

def _exp_pt(x):
    """Rigorous interval enclosure of exp(x) for exact binary64 array x (libm-free)."""
    x = np.asarray(x, dtype=np.float64)
    k = np.rint(x / LN2_IV[0])
    # r = x - k * LN2
    k_iv = (k, k)
    r = iv_sub((x, x), iv_mul(k_iv, LN2_IV))
    r_max = np.maximum(np.abs(r[0]), np.abs(r[1]))
    assert np.all(r_max <= 0.40), f"exp range reduction failed: max|r|={np.max(r_max)}"
    # Horner for sum_{m=0}^{16} r^m / m!
    acc = INV_FACT_IV[16]
    for m in range(15, -1, -1):
        acc = iv_add(iv_mul(acc, r), INV_FACT_IV[m])
    # Remainder: e^0.4 < 1.5, so |rem| <= 1.5 * r_max^17 / 17!
    # r_max <= 0.4 => 1.5 * 0.4^17 / 17! < 1e-21, bound strictly using r_max
    rm = (r_max, r_max)
    rp = rm
    for _ in range(16):
        rp = iv_mul(rp, rm)
    rem_hi = iv_mul(iv_mul((1.5, 1.5), rp), INV_FACT_IV[17])[1]
    res = (dn(acc[0] - rem_hi), up(acc[1] + rem_hi))
    # Multiply by exact 2^k via ldexp (exact for normal floats!)
    ki = k.astype(np.int64)
    lo = np.ldexp(res[0], ki)
    hi = np.ldexp(res[1], ki)
    assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(lo > 1e-250) and np.all(hi < 1e250)
    return (lo, hi)

def iv_exp(a):
    lo = _exp_pt(a[0])[0]
    hi = _exp_pt(a[1])[1]
    return (lo, hi)

def _log_pt(x):
    """Rigorous interval enclosure of ln(x) for exact binary64 array x > 0 (libm-free)."""
    x = np.asarray(x, dtype=np.float64)
    assert np.all(x > 0.0) and np.all(np.isfinite(x))
    m, e = np.frexp(x)  # exact: x = m * 2^e, m in [0.5, 1)
    shift = m < 0.7071067811865475
    m = np.where(shift, 2.0 * m, m)
    e = np.where(shift, e - 1, e)
    m_iv = (m, m)
    u = iv_div(iv_sub(m_iv, (1.0, 1.0)), iv_add(m_iv, (1.0, 1.0)))
    u_max = np.maximum(np.abs(u[0]), np.abs(u[1]))
    assert np.all(u_max <= 0.18), f"log range reduction failed: max|u|={np.max(u_max)}"
    u2 = iv_sqr(u)
    # 2 * u * sum_{j=0}^{10} u^(2j) / (2j+1)
    acc = INV_ODD_IV[10]
    for j in range(9, -1, -1):
        acc = iv_add(iv_mul(acc, u2), INV_ODD_IV[j])
    acc = iv_mul(iv_mul((2.0, 2.0), u), acc)
    # Remainder: |R| <= 2 * u_max^23 / (23 * (1 - u_max^2)) <= 2 * 0.18^23 / (23 * 0.96) < 7e-19
    rem_hi = 1e-18
    # Verify 2 * u_max^23 / (23 * (1 - 0.18^2)) < 1e-18 rigorously:
    # 0.18^23 = 7.45e-18, * 2 / (23 * 0.9676) = 6.7e-19 < 1e-18!
    acc = (dn(acc[0] - rem_hi), up(acc[1] + rem_hi))
    e_f = e.astype(np.float64)
    return iv_add(acc, iv_mul((e_f, e_f), LN2_IV))

def iv_log(a):
    if np.any(a[0] <= 0.0):
        raise ValueError("Interval log of non-positive")
    return (_log_pt(a[0])[0], _log_pt(a[1])[1])

def iv_pow(a, alpha_iv):
    """a^alpha = exp(alpha * log(a)) for a > 0."""
    return iv_exp(iv_mul(alpha_iv, iv_log(a)))

def _sincos_pt(x):
    """Rigorous interval enclosures of (sin(x), cos(x)) for exact binary64 array x (libm-free)."""
    x = np.asarray(x, dtype=np.float64)
    q = np.rint(x / HALF_PI_IV[0])
    r = iv_sub((x, x), iv_mul((q, q), HALF_PI_IV))
    r_max = np.maximum(np.abs(r[0]), np.abs(r[1]))
    assert np.all(r_max <= 0.85), f"trig range reduction failed: max|r|={np.max(r_max)}"
    r2 = iv_sqr(r)
    # sin(r) = r * sum_{m=0}^9 (-1)^m r^(2m) / (2m+1)! , rem <= 0.85^21 / 21! < 7e-22 < 1e-20
    s_acc = INV_FACT_IV[19]
    s_acc = iv_neg(s_acc)  # m=9 is odd -> negative
    for m in range(8, -1, -1):
        term = INV_FACT_IV[2 * m + 1] if (m % 2 == 0) else iv_neg(INV_FACT_IV[2 * m + 1])
        s_acc = iv_add(iv_mul(s_acc, r2), term)
    s_acc = iv_mul(r, s_acc)
    # cos(r) = sum_{m=0}^9 (-1)^m r^(2m) / (2m)! , rem <= 0.85^20 / 20! < 2e-20 < 1e-19
    c_acc = iv_neg(INV_FACT_IV[18])  # m=9 is odd -> negative
    for m in range(8, -1, -1):
        term = INV_FACT_IV[2 * m] if (m % 2 == 0) else iv_neg(INV_FACT_IV[2 * m])
        c_acc = iv_add(iv_mul(c_acc, r2), term)
    s_r = (np.maximum(-1.0, dn(s_acc[0] - 1e-19)), np.minimum(1.0, up(s_acc[1] + 1e-19)))
    c_r = (np.maximum(-1.0, dn(c_acc[0] - 1e-19)), np.minimum(1.0, up(c_acc[1] + 1e-19)))
    qm = (q.astype(np.int64)) % 4
    s_lo = np.where(qm == 0, s_r[0], np.where(qm == 1, c_r[0], np.where(qm == 2, -s_r[1], -c_r[1])))
    s_hi = np.where(qm == 0, s_r[1], np.where(qm == 1, c_r[1], np.where(qm == 2, -s_r[0], -c_r[0])))
    c_lo = np.where(qm == 0, c_r[0], np.where(qm == 1, -s_r[1], np.where(qm == 2, -c_r[1], s_r[0])))
    c_hi = np.where(qm == 0, c_r[1], np.where(qm == 1, -s_r[0], np.where(qm == 2, -c_r[0], s_r[1])))
    return (s_lo, s_hi), (c_lo, c_hi)

def _has_grid_point(lo, hi, offset_iv, step_iv):
    """Conservative check: True if [lo, hi] MAY contain offset + k * step for some integer k."""
    # k = (x - offset) / step
    k_lo_iv = iv_div(iv_sub((lo, lo), offset_iv), step_iv)[0]
    k_hi_iv = iv_div(iv_sub((hi, hi), offset_iv), step_iv)[1]
    return np.ceil(k_lo_iv) <= np.floor(k_hi_iv)

def iv_sincos(a):
    """Sharp monotonicity-aware interval enclosures of (sin(a), cos(a))."""
    s0, c0 = _sincos_pt(a[0])
    s1, c1 = _sincos_pt(a[1])
    s_lo = np.minimum(s0[0], s1[0])
    s_hi = np.maximum(s0[1], s1[1])
    c_lo = np.minimum(c0[0], c1[0])
    c_hi = np.maximum(c0[1], c1[1])
    # sin max at pi/2 + 2pi k, min at -pi/2 + 2pi k
    s_hi = np.where(_has_grid_point(a[0], a[1], HALF_PI_IV, TWO_PI_IV), 1.0, s_hi)
    s_lo = np.where(_has_grid_point(a[0], a[1], iv_neg(HALF_PI_IV), TWO_PI_IV), -1.0, s_lo)
    # cos max at 0 + 2pi k, min at pi + 2pi k
    c_hi = np.where(_has_grid_point(a[0], a[1], (0.0, 0.0), TWO_PI_IV), 1.0, c_hi)
    c_lo = np.where(_has_grid_point(a[0], a[1], PI_IV, TWO_PI_IV), -1.0, c_lo)
    return (s_lo, s_hi), (c_lo, c_hi)

def iv_sin(a):
    return iv_sincos(a)[0]

def iv_cos(a):
    return iv_sincos(a)[1]

# ============================================================================
# 3. Degree-4 Interval Taylor-Jet Arithmetic (coefficients f_k = f^(k)/k!, k=0..4)
# ============================================================================

def j_const(c_iv, shape):
    z = (np.zeros(shape, dtype=np.float64), np.zeros(shape, dtype=np.float64))
    c0 = (np.broadcast_to(c_iv[0], shape).copy(), np.broadcast_to(c_iv[1], shape).copy())
    return [c0, z, z, z, z]

def j_var(x_iv):
    shape = np.shape(x_iv[0])
    o = (np.ones(shape, dtype=np.float64), np.ones(shape, dtype=np.float64))
    z = (np.zeros(shape, dtype=np.float64), np.zeros(shape, dtype=np.float64))
    return [x_iv, o, z, z, z]

def j_add(a, b):
    return [iv_add(a[k], b[k]) for k in range(5)]

def j_sub(a, b):
    return [iv_sub(a[k], b[k]) for k in range(5)]

def j_scale(a, c_iv):
    return [iv_mul(a[k], c_iv) for k in range(5)]

def j_mul(a, b):
    out = []
    for k in range(5):
        s = iv_mul(a[0], b[k])
        for j in range(1, k + 1):
            s = iv_add(s, iv_mul(a[j], b[k - j]))
        out.append(s)
    return out

def j_div(a, b):
    out = [None] * 5
    out[0] = iv_div(a[0], b[0])
    for k in range(1, 5):
        num = a[k]
        for j in range(1, k + 1):
            num = iv_sub(num, iv_mul(b[j], out[k - j]))
        out[k] = iv_div(num, b[0])
    return out

def j_sincos(a):
    s0, c0 = iv_sincos(a[0])
    s = [s0, None, None, None, None]
    c = [c0, None, None, None, None]
    for k in range(1, 5):
        acc_s = iv_mul(a[1], c[k - 1])
        acc_c = iv_mul(a[1], s[k - 1])
        for j in range(2, k + 1):
            jf = (float(j), float(j))
            acc_s = iv_add(acc_s, iv_mul(iv_mul(jf, a[j]), c[k - j]))
            acc_c = iv_add(acc_c, iv_mul(iv_mul(jf, a[j]), s[k - j]))
        inv_k = frac_to_iv(Fraction(1, k))
        s[k] = iv_mul(acc_s, inv_k)
        c[k] = iv_neg(iv_mul(acc_c, inv_k))
    return s, c

def j_pow(a, alpha_iv):
    p = [iv_pow(a[0], alpha_iv), None, None, None, None]
    for k in range(1, 5):
        acc = None
        for j in range(1, k + 1):
            # coeff = alpha * j - (k - j)
            coeff = iv_sub(iv_mul(alpha_iv, (float(j), float(j))), (float(k - j), float(k - j)))
            term = iv_mul(iv_mul(coeff, a[j]), p[k - j])
            acc = term if acc is None else iv_add(acc, term)
        p[k] = iv_div(acc, iv_mul((float(k), float(k)), a[0]))
    return p

def j_log(a):
    l = [iv_log(a[0]), None, None, None, None]
    for k in range(1, 5):
        acc = iv_mul((float(k), float(k)), a[k])
        for j in range(1, k):
            acc = iv_sub(acc, iv_mul(iv_mul((float(k - j), float(k - j)), a[j]), l[k - j]))
        l[k] = iv_div(acc, iv_mul((float(k), float(k)), a[0]))
    return l

# ============================================================================
# 4. Embedded Exact Rational Certificate for theta_0(s)
# ============================================================================

MU1_STR = '0.802679073766690'
MU2_STR = '2.906590895272264'
ALPHA_EXPRS = [[1, 0, 0], [2, 0, 0], [1, 0, 1], [3, 0, 0], [2, 0, 1], [1, 0, 2], [0, 1, 0], [4, 0, 0], [3, 0, 1], [2, 0, 2]]
D_STRS = ['-0.224469135347943', '0.010560050685007', '-0.090087840969988', '0.001312278286680', '0.009034222360110', '-0.077016539816795', '0.083736179501351', '0.070974108730660', '-0.046436997524793', '0.002805461370177']
A1_NUM = 112853025380387
A1_DEN = 750000000000000
A_REST_STRS = ['0.079161205979497', '-0.043525030134178', '-0.002629492696607', '-0.000160404692415', '-0.000026015507187', '-0.000006433664075', '-0.000002037932000', '-0.000000761991453', '-0.000000321195974', '-0.000000148299556', '-0.000000073560478', '-0.000000038665712', '-0.000000021320526', '-0.000000012238555', '-0.000000007269933', '-0.000000004447730', '-0.000000002791819', '-0.000000001792290', '-0.000000001173713', '-0.000000000782327', '-0.000000000529751', '-0.000000000363840', '-0.000000000253102', '-0.000000000178114', '-0.000000000126662', '-0.000000000090935', '-0.000000000065854', '-0.000000000048069', '-0.000000000035341', '-0.000000000026155', '-0.000000000019474', '-0.000000000014579', '-0.000000000010969', '-0.000000000008290', '-0.000000000006292', '-0.000000000004792', '-0.000000000003663', '-0.000000000002808', '-0.000000000002158', '-0.000000000001662', '-0.000000000001283', '-0.000000000000991', '-0.000000000000767', '-0.000000000000594', '-0.000000000000461', '-0.000000000000357', '-0.000000000000277', '-0.000000000000214', '-0.000000000000166', '-0.000000000000128', '-0.000000000000099', '-0.000000000000076', '-0.000000000000058', '-0.000000000000044', '-0.000000000000034', '-0.000000000000025', '-0.000000000000019', '-0.000000000000014', '-0.000000000000010', '-0.000000000000008', '-0.000000000000005', '-0.000000000000004', '-0.000000000000003', '-0.000000000000002', '-0.000000000000001', '-0.000000000000000', '-0.000000000000000', '0.000000000000000', '0.000000000000000']

MU1_F = Fraction(MU1_STR)
MU2_F = Fraction(MU2_STR)
ALPHA_FS = [a * MU1_F + b * MU2_F + c for (a, b, c) in ALPHA_EXPRS]
ALPHA_IVS = [frac_to_iv(f) for f in ALPHA_FS]
ALPHA_M1_IVS = [frac_to_iv(f - 1) for f in ALPHA_FS]
D_FS = [Fraction(s) for s in D_STRS]
D_IVS = [frac_to_iv(f) for f in D_FS]
A_FS = [Fraction(A1_NUM, A1_DEN)] + [Fraction(s) for s in A_REST_STRS]
A_IVS = [frac_to_iv(f) for f in A_FS]
N_SIN = len(A_FS)

# Verify exact linear slope cancellation: -1/6 + sum_{n=1}^{N_SIN} n * a_n == 0 in Q!
assert sum((n + 1) * A_FS[n] for n in range(N_SIN)) == Fraction(1, 6), "Exact linear slope constraint failed!"

# ============================================================================
# 5. Evaluate Jets of theta_0(t) and basis Phi sum
# ============================================================================

def eval_theta0_and_phi_jets(t_iv):
    """Evaluate degree-4 Taylor jets of theta_0(t) and S_phi(t) = sum d_k Phi_{alpha_k}(t) + sum n a_n sin(nt)."""
    shape = np.shape(t_iv[0])
    tj = j_var(t_iv)
    half = (0.5, 0.5)
    t_half = j_scale(tj, half)
    sin_th, cos_th = j_sincos(t_half)
    two_sin = j_scale(sin_th, (2.0, 2.0))

    # pi - t
    pi_minus_t = j_sub(j_const(PI_IV, shape), tj)
    # Base (pi - t) / 6
    inv6 = frac_to_iv(Fraction(1, 6))
    th_j = j_scale(pi_minus_t, inv6)
    ph_j = j_const((0.0, 0.0), shape)

    # Singular terms
    for k in range(len(ALPHA_IVS)):
        a_iv = ALPHA_IVS[k]
        am1_iv = ALPHA_M1_IVS[k]
        d_iv = D_IVS[k]
        # Theta_a(t) = (2 sin(t/2))^a * sin(a*(pi-t)/2)
        p_a = j_pow(two_sin, a_iv)
        arg_th = j_scale(pi_minus_t, iv_mul(a_iv, half))
        s_arg, _ = j_sincos(arg_th)
        th_j = j_add(th_j, j_scale(j_mul(p_a, s_arg), d_iv))
        # Phi_a(t) = a * (2 sin(t/2))^(a-1) * cos((a*(pi-t) - t)/2)
        p_am1 = j_pow(two_sin, am1_iv)
        arg_ph = j_sub(arg_th, t_half)
        _, c_arg = j_sincos(arg_ph)
        ph_j = j_add(ph_j, j_scale(j_mul(p_am1, c_arg), iv_mul(d_iv, a_iv)))

    # Sine terms: sum a_n sin(n t) and sum n a_n sin(n t)
    # Use direct evaluation for exactness and tight width
    for n in range(1, N_SIN + 1):
        nf = (float(n), float(n))
        nt_j = j_scale(tj, nf)
        sn_j, _ = j_sincos(nt_j)
        a_iv = A_IVS[n - 1]
        th_j = j_add(th_j, j_scale(sn_j, a_iv))
        ph_j = j_add(ph_j, j_scale(sn_j, iv_mul(nf, a_iv)))

    return th_j, ph_j, sin_th, cos_th

# ============================================================================
# 6. Near-Crest Analytic Bound on (0, t_min]
# ============================================================================

def near_crest_bounds(t_min_f):
    """Rigorous analytic bounds on (0, t_min]:
    Returns:
      I_tmin_iv: interval enclosure of I_{theta_0}(t_min)
      crest_res_hi: upper bound on sup_s (1/pi) int_0^{t_min} K(s, t) |rho(t)| dt
      theta0_tmin_lo, theta0_tmin_hi: bounds on theta_0(t) for t in [0, t_min]
    """
    t_iv = frac_to_iv(t_min_f)
    a1 = ALPHA_IVS[0]
    d1 = D_IVS[0]
    a1_pi_half = iv_mul(a1, HALF_PI_IV)
    s_a1, c_a1 = iv_sincos(a1_pi_half)
    c1 = iv_mul(d1, s_a1)
    c1_abs = iv_abs(c1)[1]
    d1_abs = iv_abs(d1)[1]

    # C_R such that |R_delta(t)| <= C_R * t^(2*a1) on (0, t_min]
    # Piece 1: |d1| * (a1/2 + a1/24 * t_min) * t_min^(1 - a1)
    one_m_a1 = iv_sub((1.0, 1.0), a1)
    t_1ma1 = iv_pow(t_iv, one_m_a1)
    p1 = iv_mul(
        (d1_abs, d1_abs),
        iv_mul(iv_add(iv_mul(a1, (0.5, 0.5)), iv_mul(iv_mul(a1, frac_to_iv(Fraction(1, 24))), t_iv)), t_1ma1),
    )[1]

    # Piece 2: sum_{k>=2} |d_k| * t_min^(a_k - 2*a1)
    two_a1 = iv_mul((2.0, 2.0), a1)
    p2 = 0.0
    for k in range(1, len(ALPHA_IVS)):
        diff_a = iv_sub(ALPHA_IVS[k], two_a1)
        assert diff_a[0] >= -1e-15
        if diff_a[1] <= 0.0:
            pw = (1.0, 1.0)
        else:
            pw = iv_pow(t_iv, (max(0.0, float(diff_a[0])), float(diff_a[1])))
        p2 = up(p2 + iv_mul(iv_abs(D_IVS[k]), pw)[1])

    # Piece 3: (1/6 * sum n^3 |a_n|) * t_min^(3 - 2*a1)
    sum_n3a = sum(((n + 1) ** 3) * abs(A_FS[n]) for n in range(N_SIN))
    c3_iv = frac_to_iv(sum_n3a / 6)
    t_3m2a1 = iv_pow(t_iv, iv_sub((3.0, 3.0), two_a1))
    p3 = iv_mul(c3_iv, t_3m2a1)[1]

    C_R = up(up(p1 + p2) + p3)
    t_a1 = iv_pow(t_iv, a1)
    t_2a1 = iv_pow(t_iv, two_a1)
    C_delta = up(c1_abs + iv_mul((C_R, C_R), t_a1)[1])

    # theta_0(t) in pi/6 + [-C_delta * t_min^a1, +C_delta * t_min^a1]
    d_max = iv_mul((C_delta, C_delta), t_a1)[1]
    th_lo = dn(PI_SIX_IV[0] - d_max)
    th_hi = up(PI_SIX_IV[1] + d_max)
    assert th_lo > 0.5 and th_hi < 0.55

    # f(t) = (sqrt(3)/2) c1 t^a1 + R_f(t), |R_f(t)| <= C_f * t^(2*a1)
    C_f = up(
        up(iv_mul(SQRT3_HALF_IV, (C_R, C_R))[1] + up(0.25 * up(C_delta * C_delta)))
        + iv_mul(iv_mul(frac_to_iv(EXACT_C["sqrt3"][0] / 12, EXACT_C["sqrt3"][1] / 12), iv_mul((C_delta, C_delta), iv_mul((C_delta, C_delta), (C_delta, C_delta)))), t_a1)[1]
    )

    # J_f(t) = (sqrt(3)/(2*(a1+1))) c1 t^a1 + R_Jf(t), |R_Jf(t)| <= C_f / (2*a1+1) * t^(2*a1)
    a1_p1 = iv_add(a1, (1.0, 1.0))
    two_a1_p1 = iv_add(two_a1, (1.0, 1.0))
    C_Jf_rem = iv_div((C_f, C_f), two_a1_p1)[1]
    lead_Jf = iv_div(iv_mul(SQRT3_HALF_IV, c1), a1_p1)
    C_J = up(iv_abs(lead_Jf)[1] + iv_mul((C_Jf_rem, C_Jf_rem), t_a1)[1])
    J_min = dn(0.5 - iv_mul((C_J, C_J), t_a1)[1])
    assert J_min > 0.45

    # Exact enclosure of I(t_min) = t_min * (1/2 + lead_Jf * t_min^a1 + [-C_Jf_rem, C_Jf_rem] * t_min^(2*a1))
    Jf_tmin_lead = iv_mul(lead_Jf, t_a1)
    Jf_tmin_rem = iv_mul((C_Jf_rem, C_Jf_rem), t_2a1)[1]
    Jf_tmin = (dn(Jf_tmin_lead[0] - Jf_tmin_rem), up(Jf_tmin_lead[1] + Jf_tmin_rem))
    I_tmin_iv = iv_mul(t_iv, iv_add((0.5, 0.5), Jf_tmin))

    # Bound |rho(t)| <= Delta1_abs * t^(a1-1) + C_small * t^(2*a1-1) on (0, t_min]
    # Delta1 = d1 * a1 * (sin(a1*pi/2) / (sqrt(3)*(a1+1)) - cos(a1*pi/2))
    term_s = iv_div(s_a1, iv_mul(SQRT3_IV, a1_p1))
    Delta1 = iv_mul(iv_mul(d1, a1), iv_sub(term_s, c_a1))
    Delta1_abs = iv_abs(Delta1)[1]

    # First remainder from 2*(R_f - R_Jf)/(3*t)
    c_r1 = iv_mul(frac_to_iv(Fraction(2, 3)), iv_add((C_f, C_f), (C_Jf_rem, C_Jf_rem)))[1]
    # Second remainder from 2*J_f*(f - J_f)/(3*t*J)
    f_m_Jf_lead = iv_mul(iv_mul(SQRT3_HALF_IV, iv_div(a1, a1_p1)), (c1_abs, c1_abs))[1]
    f_m_Jf_coef = up(f_m_Jf_lead + iv_mul(iv_add((C_f, C_f), (C_Jf_rem, C_Jf_rem)), t_a1)[1])
    c_r2 = iv_div(iv_mul((2.0, 2.0), iv_mul((C_J, C_J), (f_m_Jf_coef, f_m_Jf_coef))), iv_mul((3.0, 3.0), (J_min, J_min)))[1]
    # Remainder from d1 * Phi_a1(t) vs d1 * a1 * cos(a1*pi/2) * t^(a1-1):
    # <= |d1| * a1 * ((a1+1)/2 + t_min/20 + (a1+1)/40 * t_min^2) * t^a1
    # Write t^a1 = t^(1 - a1) * t^(2*a1 - 1) <= t_min^(1 - a1) * t^(2*a1 - 1)
    phi1_fac = iv_add(
        iv_mul(a1_p1, (0.5, 0.5)),
        iv_add(iv_mul(t_iv, frac_to_iv(Fraction(1, 20))), iv_mul(iv_mul(a1_p1, frac_to_iv(Fraction(1, 40))), iv_sqr(t_iv))),
    )
    c_phi1 = iv_mul(iv_mul(iv_mul((d1_abs, d1_abs), a1), phi1_fac), t_1ma1)[1]
    # Remainder from (1 - (t/2)cot(t/2)) / (3t) <= t / 24 <= (1/24) * t_min^(2 - 2*a1) * t^(2*a1 - 1)
    t_2m2a1 = iv_pow(t_iv, iv_sub((2.0, 2.0), two_a1))
    c_cot = iv_mul(frac_to_iv(Fraction(1, 24)), t_2m2a1)[1]
    # Remainder from sum_{k>=2} |d_k| * a_k * t^(a_k - 1) <= (...) * t^(2*a1 - 1)
    c_phik = 0.0
    for k in range(1, len(ALPHA_IVS)):
        diff_a = iv_sub(ALPHA_IVS[k], two_a1)
        pw = (1.0, 1.0) if diff_a[1] <= 0.0 else iv_pow(t_iv, (max(0.0, float(diff_a[0])), float(diff_a[1])))
        c_phik = up(c_phik + iv_mul(iv_mul(iv_abs(D_IVS[k]), ALPHA_IVS[k]), pw)[1])
    # Remainder from sum n^2 |a_n| * t <= (...) * t_min^(2 - 2*a1) * t^(2*a1 - 1)
    sum_n2a = sum(((n + 1) ** 2) * abs(A_FS[n]) for n in range(N_SIN))
    c_sin = iv_mul(frac_to_iv(sum_n2a), t_2m2a1)[1]

    C_small = up(up(up(c_r1 + c_r2) + up(c_phi1 + c_cot)) + up(c_phik + c_sin))

    # Integrate against (1/pi) K(s, t) over (0, t_min]:
    # Lemma 1: (1/pi) int_0^{t_min} K(s, t) t^(a1-1) dt <= (tan(pi*a1/2)/a1) * (2*t_min)^a1
    tan_over_a1 = iv_div(iv_div(s_a1, c_a1), a1)
    two_tmin_a1 = iv_pow(iv_mul((2.0, 2.0), t_iv), a1)
    part1 = iv_mul((Delta1_abs, Delta1_abs), iv_mul(tan_over_a1, two_tmin_a1))[1]

    # Lemma 2: (1/pi) int_0^{t_min} K(s, t) dt <= (2*ln(1+sqrt(2))/pi) * t_min
    ln_1ps2 = iv_log(iv_add((1.0, 1.0), SQRT2_IV))
    k_const = iv_div(iv_mul((2.0, 2.0), ln_1ps2), PI_IV)
    t_2a1_m1 = iv_pow(t_iv, iv_sub(two_a1, (1.0, 1.0)))
    part2 = iv_mul(iv_mul((C_small, C_small), t_2a1_m1), iv_mul(k_const, t_iv))[1]

    crest_res_hi = up(part1 + part2)
    return I_tmin_iv, crest_res_hi, th_lo, th_hi, k_const[1]

# ============================================================================
# 7. Main Domain [t_min, pi]: March I_0(t), Enclose |rho(t)|, Enclose int ln(I_0(t)/t) dt
# ============================================================================

def build_main_mesh(t_min_f):
    """Build strictly increasing binary64 partition of [t_min, pi_lo]."""
    t_min = float(t_min_f)
    g1 = np.geomspace(t_min, 1e-4, 450, endpoint=False)
    g2 = np.geomspace(1e-4, 0.01, 450, endpoint=False)
    g3 = np.geomspace(0.01, 0.25, 450, endpoint=False)
    g4 = np.linspace(0.25, float(PI_IV[0]), 1200, endpoint=True)
    nodes = np.concatenate([g1, g2, g3, g4])
    nodes[0] = t_min
    nodes[-1] = float(PI_IV[0])
    assert np.all(np.diff(nodes) > 0.0)
    return nodes

def eval_jet_range(pt_j, iv_j, H_iv):
    """Given point jet (c0, c1, c2, c3) at midpoint m and interval jet R4 on [a, b] with half-width H,
    enclose f(m + delta) for all delta in [-H, H]:
      c0 + c1*[-H, H] + c2*[0, H^2] + c3*[-H^3, H^3] + R4*[0, H^4]."""
    H = H_iv[1]
    H2 = up(H * H)
    H3 = up(H2 * H)
    H4 = up(H2 * H2)
    r = pt_j[0]
    r = iv_add(r, iv_mul(pt_j[1], (-H, H)))
    r = iv_add(r, iv_mul(pt_j[2], (0.0, H2)))
    r = iv_add(r, iv_mul(pt_j[3], (-H3, H3)))
    r = iv_add(r, iv_mul(iv_j[4], (0.0, H4)))
    return r

def verify_residual_and_integrals():
    t_min_f = Fraction(1, 10 ** 7)  # 1e-7
    I_tmin_iv, crest_res_hi, th_crest_lo, th_crest_hi, k_small_const = near_crest_bounds(t_min_f)
    nodes = build_main_mesh(t_min_f)
    a = nodes[:-1]
    b = nodes[1:]
    M = len(a)

    # Exact midpoint and half-width intervals:
    # m_iv = [(a+b)/2], H_iv = [(b-a)/2]
    # Actually pick exact float midpoint m_pt = 0.5*(a+b) and compute H_hi = max(b - m_pt, m_pt - a) outward!
    m_pt = 0.5 * (a + b)
    H_lo = dn(np.minimum(b - m_pt, m_pt - a))
    H_hi = up(np.maximum(b - m_pt, m_pt - a))
    H_iv = (H_lo, H_hi)
    # Also exact (b - a)/2 for symmetric integral around m_pt? Wait: if m_pt is not exact midpoint by 0.5 ULP,
    # integrate from (a - m_pt) to (b - m_pt)!
    dl_iv = iv_sub((a, a), (m_pt, m_pt))  # negative
    dr_iv = iv_sub((b, b), (m_pt, m_pt))  # positive

    # Evaluate jets of theta_0, S_phi, sin(t/2), cos(t/2) at midpoint m_pt AND on interval [a, b]
    th_pt, ph_pt, sth_pt, cth_pt = eval_theta0_and_phi_jets((m_pt, m_pt))
    th_iv, ph_iv, sth_iv, cth_iv = eval_theta0_and_phi_jets((a, b))

    # Also evaluate sin(theta_0) and cos(theta_0) jets at m_pt and [a, b]
    sin_th_pt, cos_th_pt = j_sincos(th_pt)
    sin_th_iv, cos_th_iv = j_sincos(th_iv)

    # Verify 0 < theta_0(t) < 0.6 < pi/2 on [t_min, pi):
    # On bins 0..M-2, th_range[0] > 0 directly. On final bin [a[-1], pi_lo] and sliver [pi_lo, pi_hi],
    # verify theta_0'(t) < 0 strictly, which with exact theta_0(pi) = 0 proves theta_0(t) > 0 on [a[-1], pi)!
    th_range = eval_jet_range(th_pt, th_iv, H_iv)
    assert np.all(th_range[0][:-1] > 0.0), f"theta_0 not positive: min={np.min(th_range[0][:-1])}"
    assert np.all(th_range[1] < 0.6), f"theta_0 >= 0.6: max={np.max(th_range[1])}"
    sliv_t_iv = (np.array([float(PI_IV[0])]), np.array([float(PI_IV[1])]))
    sliv_th_iv, sliv_ph_iv, sliv_sth_iv, sliv_cth_iv = eval_theta0_and_phi_jets(sliv_t_iv)
    sliv_sin_iv, sliv_cos_iv = j_sincos(sliv_th_iv)
    assert float(th_iv[1][1][-1]) < 0.0 and float(sliv_th_iv[1][1][0]) < 0.0, "theta_0 not strictly decreasing at pi"
    assert float(sliv_th_iv[0][1][0]) < 0.6

    # Integrate sin(theta_0) on each subinterval [a_k, b_k] using exact Taylor polynomial around m_pt:
    # int_{dl}^{dr} (s0 + s1 d + s2 d^2 + s3 d^3 + S4 d^4) dd
    # = sum_{j=0}^3 s_j * (dr^(j+1) - dl^(j+1)) / (j+1) + S4 * (dr^5 - dl^5) / 5
    def int_from_jet(pt_j, iv_j, d_lo_iv, d_hi_iv):
        # Powers of d_lo and d_hi
        pl = [d_lo_iv]
        pr = [d_hi_iv]
        for _ in range(4):
            pl.append(iv_mul(pl[-1], d_lo_iv))
            pr.append(iv_mul(pr[-1], d_hi_iv))
        acc = iv_mul(pt_j[0], iv_sub(pr[0], pl[0]))
        for j in range(1, 4):
            inv_jp1 = frac_to_iv(Fraction(1, j + 1))
            acc = iv_add(acc, iv_mul(pt_j[j], iv_mul(iv_sub(pr[j], pl[j]), inv_jp1)))
        inv5 = frac_to_iv(Fraction(1, 5))
        # Careful: since d^4 >= 0 on [dl, dr], int_{dl}^{dr} S4 * d^4 dd is enclosed by S4 * (dr^5 - dl^5)/5!
        acc = iv_add(acc, iv_mul(iv_j[4], iv_mul(iv_sub(pr[4], pl[4]), inv5)))
        return acc

    dI_sub = int_from_jet(sin_th_pt, sin_th_iv, dl_iv, dr_iv)
    # Also int_{dl}^{0} sin(theta_0) dd to get I_0(m_pt) from I_0(a)
    zero_iv = (np.zeros(M, dtype=np.float64), np.zeros(M, dtype=np.float64))
    dI_left = int_from_jet(sin_th_pt, sin_th_iv, dl_iv, zero_iv)

    # Cumulative sum for I_0(a_k) with outward rounding!
    I_a_lo = np.empty(M, dtype=np.float64)
    I_a_hi = np.empty(M, dtype=np.float64)
    cur_lo = float(I_tmin_iv[0])
    cur_hi = float(I_tmin_iv[1])
    for k in range(M):
        I_a_lo[k] = cur_lo
        I_a_hi[k] = cur_hi
        cur_lo = math.nextafter(cur_lo + float(dI_sub[0][k]), -math.inf)
        cur_hi = math.nextafter(cur_hi + float(dI_sub[1][k]), math.inf)
    I_pilo_iv = (np.float64(cur_lo), np.float64(cur_hi))

    # Add tiny last sliver [pi_lo, pi] (width <= pi_hi - pi_lo) using rigorous sliv_sin_iv[0][1]
    sliver_w = up(float(PI_IV[1]) - float(PI_IV[0]))
    sliv_sin_hi = max(0.0, float(sliv_sin_iv[0][1][0]))
    I_pi_iv = (I_pilo_iv[0], up(I_pilo_iv[1] + up(sliv_sin_hi * sliver_w)))

    # Build degree-4 jets of I_0(t) at m_pt and on [a, b]
    I_m_iv = iv_add((I_a_lo, I_a_hi), dI_left)
    I_b_iv = iv_add((I_a_lo, I_a_hi), dI_sub)
    I_range_iv = (I_a_lo, I_b_iv[1])  # since sin(theta_0) > 0, I_0 is strictly increasing on [a, b]!

    inv2 = (0.5, 0.5)
    inv3 = frac_to_iv(Fraction(1, 3))
    inv4 = (0.25, 0.25)
    I_pt_j = [I_m_iv, sin_th_pt[0], iv_mul(sin_th_pt[1], inv2), iv_mul(sin_th_pt[2], inv3), iv_mul(sin_th_pt[3], inv4)]
    I_iv_j = [I_range_iv, sin_th_iv[0], iv_mul(sin_th_iv[1], inv2), iv_mul(sin_th_iv[2], inv3), iv_mul(sin_th_iv[3], inv4)]

    # Compute c_I = inf_{t in (0, pi]} I_0(t) / t
    # On [t_min, pi_lo]: I_0(t)/t >= I_0(a_k) / b_k; on (0, t_min]: >= 0.45
    c_I_arr = dn(I_a_lo / b)
    c_I = float(min(0.45, float(np.min(c_I_arr)), dn(float(I_pilo_iv[0]) / float(PI_IV[1]))))
    assert c_I > 0.22

    # Compute jets of rho(t) = (1/3)*sin(theta_0)/I_0 - (1/6)*cot(t/2) - S_phi
    # Cancellation-free form:
    #   (1/3)*sin(th)/I_0 - (1/6)*cot(t/2) = (1/(3*t)) * [ (sin(th) - J_0)/J_0 + (1 - (t/2)*cot(t/2)) ],
    # where J_0(t) = I_0(t)/t!
    # For t <= 0.1 (x = t/2 <= 0.05), evaluate 1 - x*cot(x) = sum_{m=1}^6 c_m x^(2m) + R(x)
    # where |R^(k)(x)/k!| <= 1e-16 for k=0..4 on |x| <= 0.05 (since 2.01 * binom(14,4) * (0.05/pi)^14 / 0.05^4 < 1e-16)!
    t_pt_j = j_var((m_pt, m_pt))
    t_iv_j = j_var((a, b))
    J_pt_j = j_div(I_pt_j, t_pt_j)
    # Wrapping-free enclosure of J_0(t) = I_0(t)/t on [a, b]:
    # By MVT, I_0(t) = I_0(a) + (t - a) * sin(theta_0(xi)) for xi in [a, t] subset [a, b],
    # so J_0(t) = (a/t)*(I_0(a)/a) + (1 - a/t)*sin(theta_0(xi)) lies in hull(I_0(a)/a, sin(theta_0)([a, b]))!
    Ja_lo = dn(I_a_lo / a)
    Ja_hi = up(I_a_hi / a)
    hull_lo = np.minimum(Ja_lo, sin_th_iv[0][0])
    hull_hi = np.maximum(Ja_hi, sin_th_iv[0][1])
    box_lo = dn(I_a_lo / b)
    box_hi = up(I_b_iv[1] / a)
    J0_iv = (np.maximum(hull_lo, box_lo), np.minimum(hull_hi, box_hi))
    assert np.all(J0_iv[0] <= J0_iv[1]) and np.all(J0_iv[0] > 0.0)
    J_iv_j = [J0_iv, None, None, None, None]
    for _k in range(1, 5):
        J_iv_j[_k] = iv_div(iv_sub(I_iv_j[_k], J_iv_j[_k - 1]), t_iv_j[0])
    frac_pt = j_div(j_sub(sin_th_pt, J_pt_j), J_pt_j)
    frac_iv = j_div(j_sub(sin_th_iv, J_iv_j), J_iv_j)

    # 1 - x*cot(x) via Maclaurin series on b <= 0.1, direct on b > 0.1
    def one_minus_xcotx_jet(tj_in, st_j, ct_j, use_series):
        # Series: x = t/2, x2 = x^2
        xj = j_scale(tj_in, (0.5, 0.5))
        x2 = j_mul(xj, xj)
        # Coefficients of x^(2m) for m=1..6: 1/3, 1/45, 2/945, 1/4725, 2/93555, 1382/638512875
        cs = [
            frac_to_iv(Fraction(1, 3)),
            frac_to_iv(Fraction(1, 45)),
            frac_to_iv(Fraction(2, 945)),
            frac_to_iv(Fraction(1, 4725)),
            frac_to_iv(Fraction(2, 93555)),
            frac_to_iv(Fraction(1382, 638512875)),
        ]
        # Horner in x2
        ser = j_const(cs[5], np.shape(tj_in[0][0]))
        for idx in range(4, -1, -1):
            ser = j_add(j_mul(ser, x2), j_const(cs[idx], np.shape(tj_in[0][0])))
        ser = j_mul(ser, x2)
        # Add rigorous remainder [-1e-16, 1e-16] to every jet component k=0..4
        rem = (-1e-16, 1e-16)
        ser = [iv_add(ser[k], rem) for k in range(5)]

        # Direct: 1 - (t/2)*cos(t/2)/sin(t/2) (only used where b > 0.1, safe away from 0!)
        # Guard st_j[0] where use_series is True
        st_safe = list(st_j)
        st_safe[0] = (np.where(use_series, 0.5, st_j[0][0]), np.where(use_series, 0.5, st_j[0][1]))
        direct = j_sub(j_const((1.0, 1.0), np.shape(tj_in[0][0])), j_div(j_mul(xj, ct_j), st_safe))
        return [(np.where(use_series, ser[k][0], direct[k][0]), np.where(use_series, ser[k][1], direct[k][1])) for k in range(5)]

    use_ser = b <= 0.1
    omc_pt = one_minus_xcotx_jet(t_pt_j, sth_pt, cth_pt, use_ser)
    omc_iv = one_minus_xcotx_jet(t_iv_j, sth_iv, cth_iv, use_ser)

    three_t_pt = j_scale(t_pt_j, (3.0, 3.0))
    three_t_iv = j_scale(t_iv_j, (3.0, 3.0))
    comb_pt = j_div(j_add(frac_pt, omc_pt), three_t_pt)
    comb_iv = j_div(j_add(frac_iv, omc_iv), three_t_iv)

    rho_pt = j_sub(comb_pt, ph_pt)
    rho_iv = j_sub(comb_iv, ph_iv)

    rho_range = eval_jet_range(rho_pt, rho_iv, H_iv)
    rho_abs_hi = np.maximum(np.abs(rho_range[0]), np.abs(rho_range[1]))

    # Multi-zone K-integral split on [t_min, pi_lo]:
    # On each zone [z_prev, z_cur], (1/pi) int_{z_prev}^{z_cur} K(s, t) dt <= (1/pi) int_0^{z_cur} K(s, t) dt <= k_small_const * z_cur!
    zone_caps = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 5e-2]
    prev_mask = np.zeros(M, dtype=bool)
    res_zones = 0.0
    for zc in zone_caps:
        mz = (~prev_mask) & (b <= zc * 1.0001)
        if np.any(mz):
            rz_hi = float(np.max(rho_abs_hi[mz]))
            res_zones = up(res_zones + up(rz_hi * up(k_small_const * up(zc * 1.0001))))
            prev_mask |= mz
    m_main = ~prev_mask
    rho_main_hi = float(np.max(rho_abs_hi[m_main]))
    rho_small_hi = float(np.max(rho_abs_hi[b <= 1.0001e-4]))

    # Rigorous direct interval evaluation of rho(t) on the sliver [pi_lo, pi_hi] (zero heuristic):
    sliv_I_iv = (np.array([float(I_pilo_iv[0])]), np.array([float(I_pi_iv[1])]))
    sliv_term1 = iv_mul(inv3, iv_div(sliv_sin_iv[0], sliv_I_iv))
    sliv_cot = iv_mul(frac_to_iv(Fraction(1, 6)), iv_div(sliv_cth_iv[0], sliv_sth_iv[0]))
    sliv_rho = iv_sub(iv_sub(sliv_term1, sliv_cot), sliv_ph_iv[0])
    rho_sliver_hi = float(max(abs(sliv_rho[0][0]), abs(sliv_rho[1][0])))

    res_main = up(rho_main_hi * float(HALF_PI_IV[1]))
    res_sliver = up(rho_sliver_hi * up(k_small_const * sliver_w))
    delta = up(up(crest_res_hi + res_zones) + up(res_main + res_sliver))

    # Enclose int_0^pi ln(I_0(t) / t) dt:
    # 1. On [0, t_min]: I_0(t)/t in [0.5 - 0.01, 0.5 + 0.01]? Let's use exact J_f bound from near_crest!
    #    Actually on [0, t_min], theta_0(t) in [th_crest_lo, th_crest_hi], so sin(theta_0(t)) in iv_sin((th_crest_lo, th_crest_hi)),
    #    hence I_0(t)/t in iv_sin((th_crest_lo, th_crest_hi))!
    J_crest_iv = iv_sin((np.float64(th_crest_lo), np.float64(th_crest_hi)))
    int_lnJ_crest = iv_mul(frac_to_iv(t_min_f), iv_log(J_crest_iv))

    # 2. On [t_min, pi_lo]: compute jet of ln(I_0(t)/t) = ln(I_0(t)) - ln(t) and integrate!
    ln_I_pt = j_log(I_pt_j)
    ln_I_iv = j_log(I_iv_j)
    ln_t_pt = j_log(t_pt_j)
    ln_t_iv = j_log(t_iv_j)
    lnJ_pt = j_sub(ln_I_pt, ln_t_pt)
    lnJ_iv = j_sub(ln_I_iv, ln_t_iv)
    d_lnJ = int_from_jet(lnJ_pt, lnJ_iv, dl_iv, dr_iv)

    acc_lo = float(int_lnJ_crest[0])
    acc_hi = float(int_lnJ_crest[1])
    for k in range(M):
        acc_lo = math.nextafter(acc_lo + float(d_lnJ[0][k]), -math.inf)
        acc_hi = math.nextafter(acc_hi + float(d_lnJ[1][k]), math.inf)

    # 3. Sliver [pi_lo, pi]: I_0(t)/t in [I_pilo_lo / pi_hi, I_pi_hi / pi_lo]
    J_sliver = iv_div((I_pilo_iv[0], I_pi_iv[1]), PI_IV)
    lnJ_sliver = iv_log(J_sliver)
    sliver_contrib = iv_mul((0.0, sliver_w), lnJ_sliver)
    int_lnJ_iv = (dn(acc_lo + float(sliver_contrib[0])), up(acc_hi + float(sliver_contrib[1])))

    # int_0^pi ln(I_0(t)) dt = pi * (ln(pi) - 1) + int_0^pi ln(I_0(t)/t) dt
    int_lnI_iv = iv_add(iv_mul(PI_IV, iv_sub(iv_log(PI_IV), (1.0, 1.0))), int_lnJ_iv)

    return {
        "delta": delta,
        "crest_res_hi": crest_res_hi,
        "rho_small_hi": rho_small_hi,
        "rho_main_hi": rho_main_hi,
        "c_I": c_I,
        "I_pi_iv": I_pi_iv,
        "int_lnI_iv": int_lnI_iv,
        "nodes": nodes,
        "I_a_lo": I_a_lo,
        "I_b_hi": I_b_iv[1],
        "th_lo": th_range[0],
        "th_hi": th_range[1],
        "sin_lo": eval_jet_range(sin_th_pt, sin_th_iv, H_iv)[0],
        "sin_hi": eval_jet_range(sin_th_pt, sin_th_iv, H_iv)[1],
        "cos_hi": eval_jet_range(cos_th_pt, cos_th_iv, H_iv)[1],
        "th_crest_lo": th_crest_lo,
        "th_crest_hi": th_crest_hi,
        "sin_max": float(max(float(iv_sin((np.float64(th_crest_lo), np.float64(th_crest_hi)))[1]), float(np.max(eval_jet_range(sin_th_pt, sin_th_iv, H_iv)[1])), sliv_sin_hi)),
    }

# ============================================================================
# 8. Rigorous Contraction Proof: ||DT(theta_0)||_{L^inf -> L^inf} <= q_0 < 1
# ============================================================================

def verify_contraction(info):
    """Rigorous proof that sup_{s in (0, pi)} Lambda(theta_0; s) <= q_0 < 1
    using libm-free interval arithmetic in Regimes 1 and 2."""
    c_I = info["c_I"]
    nodes = info["nodes"]
    a_fine = nodes[:-1]
    b_fine = nodes[1:]

    # Helper: given coarse bin [u_lo, u_hi] subset [1e-7, pi_lo], get rigorous enclosures
    # of theta_0, sin(theta_0), cos(theta_0), I_0 on [u_lo, u_hi] from the fine mesh!
    def coarse_bounds(u_edges):
        Nu = len(u_edges) - 1
        I_lo = np.empty(Nu, dtype=np.float64)
        I_hi = np.empty(Nu, dtype=np.float64)
        w_lo = np.empty(Nu, dtype=np.float64)
        w_hi = np.empty(Nu, dtype=np.float64)
        c_hi = np.empty(Nu, dtype=np.float64)
        sin_hi_out = np.empty(Nu, dtype=np.float64)
        for j in range(1, Nu):
            ua, ub = u_edges[j], u_edges[j + 1]
            # Find all fine bins intersecting [ua, ub]
            mask = (b_fine > ua) & (a_fine < ub)
            assert np.any(mask), f"No fine bins overlap [{ua}, {ub}]"
            Il = float(np.min(info["I_a_lo"][mask]))
            Ih = float(np.max(info["I_b_hi"][mask]))
            sl = max(0.0, float(np.min(info["sin_lo"][mask])))
            sh = float(np.max(info["sin_hi"][mask]))
            ch = min(1.0, float(np.max(info["cos_hi"][mask])))
            # If ub > pi_lo (final bin reaches pi_hi), include sliver [pi_lo, pi]:
            if ub > float(PI_IV[0]):
                Ih = max(Ih, float(info["I_pi_iv"][1]))
                sl = 0.0
                ch = 1.0
            I_lo[j], I_hi[j] = Il, Ih
            w_lo[j] = dn(sl / up(Ih * Ih))
            w_hi[j] = up(sh / dn(Il * Il))
            c_hi[j] = ch
            sin_hi_out[j] = sh
        return I_lo, I_hi, w_lo, w_hi, c_hi, sin_hi_out

    # --- Regime 1: s in (0, s0] with s0 = 0.005, U = 0.12 ---
    s0 = 0.005
    U = 0.12
    # Bound eps1 = sup_{(0, U]} |t/I_0(t) - 2|, eps2 = sup_{(0, U]} |t^2 sin(theta_0)/I_0(t)^2 - 2|, cos_max on [0, U]
    # On (0, 1e-7]: theta_0 in [th_crest_lo, th_crest_hi] -> sin in [s_cl, s_ch], I/t in [s_cl, s_ch]
    s_c = iv_sin((np.float64(info["th_crest_lo"]), np.float64(info["th_crest_hi"])))
    t_over_I_c = iv_div((1.0, 1.0), s_c)
    eps1 = float(iv_abs(iv_sub(t_over_I_c, (2.0, 2.0)))[1])
    w_t2_c = iv_div(s_c, iv_sqr(s_c))
    eps2 = float(iv_abs(iv_sub(w_t2_c, (2.0, 2.0)))[1])
    cos_max_U = float(iv_cos((np.float64(info["th_crest_lo"]), np.float64(info["th_crest_hi"])))[1])

    mask_U = a_fine < U
    # On each fine bin [a_k, b_k] intersecting [1e-7, U]:
    # I_0(t)/t in [I_a_lo/b_k, I_b_hi/a_k] -> better: since t/I_0(t) has [a_k/I_b_hi, b_k/I_a_lo]
    t_o_I_lo = dn(a_fine[mask_U] / info["I_b_hi"][mask_U])
    t_o_I_hi = up(b_fine[mask_U] / info["I_a_lo"][mask_U])
    eps1 = max(eps1, float(np.max(np.maximum(np.abs(dn(t_o_I_lo - 2.0)), np.abs(up(t_o_I_hi - 2.0))))))
    # t^2 sin(th) / I^2 in [a^2 * sin_lo / I_b_hi^2, b^2 * sin_hi / I_a_lo^2]
    wt2_lo = dn(dn(a_fine[mask_U] * a_fine[mask_U]) * np.maximum(0.0, info["sin_lo"][mask_U]) / up(info["I_b_hi"][mask_U] * info["I_b_hi"][mask_U]))
    wt2_hi = up(up(b_fine[mask_U] * b_fine[mask_U]) * info["sin_hi"][mask_U] / dn(info["I_a_lo"][mask_U] * info["I_a_lo"][mask_U]))
    eps2 = max(eps2, float(np.max(np.maximum(np.abs(dn(wt2_lo - 2.0)), np.abs(up(wt2_hi - 2.0))))))
    cos_max_U = max(cos_max_U, float(np.max(info["cos_hi"][mask_U])))

    # Flat-crest constant L_flat = 4 ln(1 + sqrt(2)) / (sqrt(3) * pi)
    ln_1ps2 = iv_log(iv_add((1.0, 1.0), SQRT2_IV))
    L_flat_hi = iv_div(iv_mul((4.0, 4.0), ln_1ps2), iv_mul(SQRT3_IV, PI_IV))[1]
    flat_part = iv_mul((L_flat_hi, L_flat_hi), iv_div((cos_max_U, cos_max_U), SQRT3_HALF_IV))[1]

    # Term a: (cos_max_U / (3*pi)) * 0.68 * s0 * U  (since (s+t)/2 <= 0.065 < 0.2 => 1/x - cot(x) <= 0.34*x)
    three_pi = iv_mul((3.0, 3.0), PI_IV)
    cos_over_3pi = iv_div((cos_max_U, cos_max_U), three_pi)[1]
    term_a = up(cos_over_3pi * up(0.68 * up(s0 * U)))

    # Term b: (cos_max_U / (3*pi)) * (eps1 + eps2) * (pi^2 / 2)
    pi2_half = iv_mul(iv_sqr(PI_IV), (0.5, 0.5))
    term_b = iv_mul((cos_over_3pi, cos_over_3pi), iv_mul((up(eps1 + eps2), up(eps1 + eps2)), pi2_half))[1]

    # Ratio r = s0 / U
    r_iv = iv_div((s0, s0), (U, U))
    one_m_r2 = iv_sub((1.0, 1.0), iv_sqr(r_iv))
    r_fac = iv_div(r_iv, one_m_r2)[1]
    c_I_iv = (c_I, c_I)
    # Term c: (cos_max_U / (3*pi)) * (2 + 1/(2*c_I^2)) * r / (1 - r^2)
    c_coeff = iv_add((2.0, 2.0), iv_div((info["sin_max"], info["sin_max"]), iv_sqr(c_I_iv)))[1]
    term_c = up(cos_over_3pi * up(c_coeff * r_fac))

    # Tail u in [U, pi]: (1 / (3*pi*c_I)) * 2 * r / (1 - r^2)
    tail_r1 = iv_div(iv_mul((2.0, 2.0), (r_fac, r_fac)), iv_mul(three_pi, c_I_iv))[1]

    q_reg1 = up(up(up(flat_part + term_a) + up(term_b + term_c)) + tail_r1)

    # --- Regime 2: s in [s0, pi] via vectorized libm-free Hermite-Hadamard intervals ---
    # Switch geometric -> linear at 0.85 so there is no step-size jump!
    u_edges = np.concatenate((
        [0.0],
        np.geomspace(1e-4, 0.85, 500, endpoint=False),
        np.linspace(0.85, float(PI_IV[1]), 220),
    ))
    u_edges[-1] = float(PI_IV[1])
    Nu = len(u_edges) - 1
    s_edges = np.concatenate((
        np.geomspace(s0, 0.85, 340, endpoint=False),
        np.linspace(0.85, float(PI_IV[1]), 200),
    ))
    s_edges[-1] = float(PI_IV[1])
    Ns = len(s_edges) - 1

    I_lo, I_hi, w_lo, w_hi, c_hi, _ = coarse_bounds(u_edges)

    # Libm-free K(s, t) enclosure for point arrays (s, t) with s != t
    def K_iv_pt(s_arr, t_arr):
        # K(s, t) = ln(sin((s+t)/2) / sin(|s-t|/2)); safe for s+t >= 2*pi_lo (set to 0 at t=pi)
        sp_arg = iv_mul((0.5, 0.5), iv_add((s_arr, s_arr), (t_arr, t_arr)))
        sm_arg = iv_mul((0.5, 0.5), iv_abs(iv_sub((s_arr, s_arr), (t_arr, t_arr))))
        # Clamp sp_arg <= PI_IV[1] (only occurs on last edge where t = pi_hi)
        # Wait: at t = pi, K(s, pi) = 0 identically! So handle t >= PI_IV[0] explicitly!
        at_pi = (t_arr >= float(PI_IV[0])) | (s_arr >= float(PI_IV[0]))
        sp_safe = (np.where(at_pi, 1.0, sp_arg[0]), np.where(at_pi, 1.0, np.minimum(sp_arg[1], float(PI_IV[0]))))
        sm_safe = (np.where(at_pi, 0.5, np.maximum(sm_arg[0], 1e-15)), np.where(at_pi, 0.5, np.maximum(sm_arg[1], 1e-15)))
        sin_p = iv_sin(sp_safe)
        sin_m = iv_sin(sm_safe)
        # Ensure positive before log
        sin_p = (np.maximum(sin_p[0], 1e-300), np.maximum(sin_p[1], 1e-300))
        sin_m = (np.maximum(sin_m[0], 1e-300), np.maximum(sin_m[1], 1e-300))
        val = iv_log(iv_div(sin_p, sin_m))
        lo = np.where(at_pi, 0.0, np.maximum(0.0, val[0]))
        hi = np.where(at_pi, 0.0, np.maximum(0.0, val[1]))
        return (lo, hi)

    def F_log_iv(s_arr, t_arr):
        """Enclose (s+t) ln(s+t) + (s-t) ln|s-t|."""
        p = iv_add((s_arr, s_arr), (t_arr, t_arr))
        diff = iv_sub((s_arr, s_arr), (t_arr, t_arr))
        m = iv_abs(diff)
        # Guard m == 0
        m_zero = m[0] <= 0.0
        m_safe = (np.where(m_zero, 1.0, m[0]), np.where(m_zero, 1.0, m[1]))
        t1 = iv_mul(p, iv_log(p))
        t2_raw = iv_mul(diff, iv_log(m_safe))
        t2 = (np.where(m_zero, 0.0, t2_raw[0]), np.where(m_zero, 0.0, t2_raw[1]))
        return iv_add(t1, t2)

    a = u_edges[1:-1]
    b = u_edges[2:]
    m = 0.5 * (a + b)
    du_iv = iv_sub((b, b), (a, a))
    # On the last bin b[-1] = PI_IV[1] > pi, clamp du_lo[-1] <= pi - a[-1] using PI_IV[0]!
    du_iv = (du_iv[0].copy(), du_iv[1].copy())
    du_iv[0][-1] = dn(float(PI_IV[0]) - a[-1])

    sa_all = s_edges[:-1][:, None]
    sb_all = s_edges[1:][:, None]
    a_row = a[None, :]
    b_row = b[None, :]
    m_row = m[None, :]
    du_lo = du_iv[0][None, :]
    du_hi = du_iv[1][None, :]

    far_right = a_row > sb_all + 1e-12
    far_left = b_row < sa_all - 1e-12
    near_diag = (~far_right) & (~far_left)

    # Safe placeholder indices for masked calls
    sa_r = np.where(far_right, sa_all, 0.1)
    sb_r = np.where(far_right, sb_all, 0.1)
    a_r = np.where(far_right, a_row, 1.0)
    b_r = np.where(far_right, b_row, 1.1)
    m_r = np.where(far_right, m_row, 1.05)

    sa_l = np.where(far_left, sa_all, 1.0)
    sb_l = np.where(far_left, sb_all, 1.0)
    a_l = np.where(far_left, a_row, 0.1)
    b_l = np.where(far_left, b_row, 0.2)
    m_l = np.where(far_left, m_row, 0.15)

    # Far right: t > s => K inc in s, convex in t
    # Hermite-Hadamard: du * K(sa, m) <= int_a^b K(s, t) dt <= min(0.5*du*(K(sb, a)+K(sb, b)), F_log(sb, b)-F_log(sb, a))
    # Note: for last bin b = pi_hi > pi, K(sa, m) has m < pi_lo so exact!
    Q_lo_r = dn(du_lo * K_iv_pt(sa_r, m_r)[0])
    trap_r = up(0.5 * up(du_hi * up(K_iv_pt(sb_r, a_r)[1] + K_iv_pt(sb_r, b_r)[1])))
    flog_r = iv_sub(F_log_iv(sb_r, b_r), F_log_iv(sb_r, a_r))[1]
    Q_hi_r = np.minimum(trap_r, flog_r)

    # Far left: t < s => K dec in s, convex in t
    Q_lo_l = dn(du_lo * K_iv_pt(sb_l, m_l)[0])
    trap_l = up(0.5 * up(du_hi * up(K_iv_pt(sa_l, a_l)[1] + K_iv_pt(sa_l, b_l)[1])))
    flog_l = iv_sub(F_log_iv(sa_l, b_l), F_log_iv(sa_l, a_l))[1]
    Q_hi_l = np.minimum(trap_l, flog_l)

    # Near diagonal:
    # K(s, t) <= ln(min(s+t, 2*pi-s-t) / |s-t|) => int_a^b K <= du * ln(S_cap) + du * (1 - ln(du/2))
    S_cap_hi = np.minimum(up(sb_all + b_row), up(float(TWO_PI_IV[1]) - dn(sa_all + a_row)))
    S_cap_hi = np.maximum(S_cap_hi, 1e-15)
    ln_Scap = iv_log((S_cap_hi, S_cap_hi))[1]
    ln_half_du = iv_log(iv_mul((0.5, 0.5), (du_lo, du_hi)))[0]
    Q_hi_d = up(du_hi * up(ln_Scap + up(1.0 - ln_half_du)))

    # Lower bound on near_diag: K(s, t) >= ln(2*sin_min / D_max) where sin_min = min(sin((sa+a)/2), sin((sb+b)/2))
    # Only apply when sb+b < 2*pi_lo (strictly away from pi)
    sp1 = iv_mul((0.5, 0.5), iv_add((sa_all, sa_all), (a_row, a_row)))
    sp2 = iv_mul((0.5, 0.5), iv_add((sb_all, sb_all), (b_row, b_row)))
    ok_d = (sb_all + b_row) < dn(float(TWO_PI_IV[0]) - 1e-6)
    sp1_s = (np.where(ok_d, sp1[0], 0.5), np.where(ok_d, sp1[1], 0.5))
    sp2_s = (np.where(ok_d, sp2[0], 0.5), np.where(ok_d, sp2[1], 0.5))
    sin_min_lo = np.minimum(iv_sin(sp1_s)[0], iv_sin(sp2_s)[0])
    D_max_hi = np.maximum(up(sb_all - a_row), up(b_row - sa_all))
    D_max_hi = np.maximum(D_max_hi, 1e-15)
    ratio_lo = dn(dn(2.0 * sin_min_lo) / D_max_hi)
    ratio_safe = np.where(ok_d & (ratio_lo > 1.0), ratio_lo, 1.0)
    Q_lo_d = np.where(ok_d & (ratio_lo > 1.0), dn(du_lo * iv_log((ratio_safe, ratio_safe))[0]), 0.0)

    Q_lo = np.where(far_right, Q_lo_r, np.where(far_left, Q_lo_l, Q_lo_d))
    Q_hi = np.where(far_right, Q_hi_r, np.where(far_left, Q_hi_l, Q_hi_d))
    Q_lo = np.maximum(0.0, Q_lo)

    # Reverse cumsum for R_lo, R_hi with outward rounding!
    prod_lo = dn(Q_lo * w_lo[1:][None, :])
    prod_hi = up(Q_hi * w_hi[1:][None, :])
    R_lo = np.zeros((Ns, Nu), dtype=np.float64)
    R_hi = np.zeros((Ns, Nu), dtype=np.float64)
    # Outward-rounded reverse accumulation (exact loop over Nu-1 columns, vectorized over Ns rows!)
    acc_r_lo = np.zeros(Ns, dtype=np.float64)
    acc_r_hi = np.zeros(Ns, dtype=np.float64)
    for k in range(Nu - 2, -1, -1):
        acc_r_lo = dn(acc_r_lo + prod_lo[:, k])
        acc_r_hi = up(acc_r_hi + prod_hi[:, k])
        R_lo[:, k] = acc_r_lo
        R_hi[:, k] = acc_r_hi

    # Triangle-inequality bound (valid on EVERY bin)
    tri_bound = up(c_hi[1:][None, :] * up(up(Q_hi / I_lo[1:][None, :]) + up(du_hi * R_hi[:, :-1])))

    # Off-diagonal interval bounds
    K_min_r = K_iv_pt(sa_r, b_r)[0]
    K_max_r = K_iv_pt(sb_r, a_r)[1]
    M_lo_r = dn(dn(K_min_r / I_hi[1:][None, :]) - R_hi[:, :-1])
    M_hi_r = up(up(K_max_r / I_lo[1:][None, :]) - R_lo[:, 1:])
    iv_r = up(du_hi * up(c_hi[1:][None, :] * np.maximum(np.abs(M_lo_r), np.abs(M_hi_r))))

    K_min_l = K_iv_pt(sb_l, a_l)[0]
    K_max_l = K_iv_pt(sa_l, b_l)[1]
    M_lo_l = dn(dn(K_min_l / I_hi[1:][None, :]) - R_hi[:, :-1])
    M_hi_l = up(up(K_max_l / I_lo[1:][None, :]) - R_lo[:, 1:])
    iv_l = up(du_hi * up(c_hi[1:][None, :] * np.maximum(np.abs(M_lo_l), np.abs(M_hi_l))))

    bin_bound = np.where(far_right, np.minimum(tri_bound, iv_r),
                np.where(far_left,  np.minimum(tri_bound, iv_l), tri_bound))

    # Sum across bins with outward rounding!
    sum_bins = np.zeros(Ns, dtype=np.float64)
    for k in range(Nu - 1):
        sum_bins = up(sum_bins + bin_bound[:, k])

    # Bin 0: u in [0, u1], u1 = 1e-4 << s0 = 0.005
    u1 = u_edges[1]
    sa_1d = s_edges[:-1]
    u1_over_sa = up(u1 / sa_1d)
    denom_b0 = dn(sa_1d * dn(1.0 - up(u1_over_sa * u1_over_sa)))
    k_over_u = up(2.0 / denom_b0)
    bin0 = up(u1 * up(up(up(k_over_u / c_I) + R_hi[:, 0]) + up(up(info["sin_max"] / dn(c_I * c_I)) * k_over_u)))

    lam = up(up(sum_bins + bin0) / float(three_pi[0]))
    q_reg2 = float(np.max(lam))
    q_0 = max(q_reg1, q_reg2)
    return q_0, q_reg1, q_reg2

# ============================================================================
# 9. Main Certification Pipeline
# ============================================================================

def main():
    info = verify_residual_and_integrals()
    delta = info["delta"]
    c_I = info["c_I"]
    q_0, q_reg1, q_reg2 = verify_contraction(info)

    # Set ball radius r = 2 * delta / (1 - q_0), verify perturbation bound on B_+(theta_0, r)
    assert q_0 < 0.95, f"q_0 too large: {q_0}"
    r = up(up(2.0 * delta) / dn(1.0 - q_0))
    assert r < 1e-8 and r < dn(0.5 * c_I)

    # Perturbation bound ||DT(theta) - DT(theta_0)||_inf <= C_pert * r on B_+(theta_0, r):
    #   C1 = 1 / (c_I * (c_I - r))
    #   C2 = 1 / (c_I - r)^2 + 0.5 / (c_I * (c_I - r)) * (1/(c_I - r) + 1/c_I)
    #   ||DT(theta) - DT(theta_0)||_inf <= (pi/6)*(C1 + C2)*r + r * q_0 / cos(0.6)
    c_Imr = dn(c_I - r)
    C1 = up(1.0 / dn(c_I * c_Imr))
    C2_a = up(1.0 / dn(c_Imr * c_Imr))
    C2_b = up(up(info["sin_max"] / dn(c_I * c_Imr)) * up(up(1.0 / c_Imr) + up(1.0 / c_I)))
    C2 = up(C2_a + C2_b)
    # Note: int_0^pi |M_{theta_0}(s, u)| du / (3 pi) <= q_0 / cos_min, where theta_0 <= 0.6 => cos >= cos(0.6) >= 0.8
    cos06_lo = float(iv_cos((np.float64(0.6), np.float64(0.6)))[0])
    C_pert = up(up(float(PI_SIX_IV[1]) * up(C1 + C2)) + up(q_0 / cos06_lo))
    q_ball = up(q_0 + up(C_pert * r))
    assert q_ball < 1.0, f"Contraction failed: q_ball = {q_ball}"

    # Verify Banach fixed-point condition: delta / (1 - q_ball) <= r
    r_star = up(delta / dn(1.0 - q_ball))
    assert r_star <= r, f"Self-map failed: r_star={r_star} > r={r}"
    # Verify theta* <= theta_0 + r_star < 0.65 < pi/2
    assert up(0.6 + r_star) < 1.5

    # Propagate ||theta* - theta_0||_inf <= r_star into Formula B for s_ext:
    #   s_ext = (3 / (4 pi)) * I_{theta*}(pi)^(2/3) * exp((1 / (3 pi)) int_0^pi ln I_{theta*}(s) ds)
    # Since |I_{theta*}(s) - I_0(s)| <= r_star * s:
    #   I_{theta*}(pi) in I_0(pi) + [-r_star * pi_hi, +r_star * pi_hi]
    #   I_{theta*}(s) / I_0(s) in [1 - r_star / c_I, 1 + r_star / c_I]
    r_pi = up(r_star * float(PI_IV[1]))
    I_pi_star = (dn(float(info["I_pi_iv"][0]) - r_pi), up(float(info["I_pi_iv"][1]) + r_pi))

    rel_r = up(r_star / c_I)
    ln_ratio_lo = float(iv_log((np.float64(dn(1.0 - rel_r)), np.float64(dn(1.0 - rel_r))))[0])
    ln_ratio_hi = float(iv_log((np.float64(up(1.0 + rel_r)), np.float64(up(1.0 + rel_r))))[1])

    # (1 / (3 pi)) * int_0^pi ln I_{theta*}(s) ds in (1 / (3 pi)) * int_lnI_iv + (1/3) * [ln_ratio_lo, ln_ratio_hi]
    inv3 = frac_to_iv(Fraction(1, 3))
    exp_arg = iv_add(
        iv_div(info["int_lnI_iv"], iv_mul((3.0, 3.0), PI_IV)),
        iv_mul(inv3, (np.float64(ln_ratio_lo), np.float64(ln_ratio_hi))),
    )
    two_thirds = frac_to_iv(Fraction(2, 3))
    pref = iv_div((3.0, 3.0), iv_mul((4.0, 4.0), PI_IV))
    s_ext_iv = iv_mul(pref, iv_mul(iv_pow(I_pi_star, two_thirds), iv_exp(exp_arg)))

    lo_f = Fraction(float(s_ext_iv[0]))
    hi_f = Fraction(float(s_ext_iv[1]))
    assert lo_f < hi_f
    # Format clean 14-digit decimal outer enclosure!
    scale = 10 ** 14
    lo_int = (lo_f.numerator * scale) // lo_f.denominator
    hi_int = (hi_f.numerator * scale + hi_f.denominator - 1) // hi_f.denominator
    assert Fraction(lo_int, scale) <= lo_f and hi_f <= Fraction(hi_int, scale)
    lo_str = f"{lo_int // scale}.{lo_int % scale:014d}"
    hi_str = f"{hi_int // scale}.{hi_int % scale:014d}"
    width = float(Fraction(hi_int - lo_int, scale))

    print(f"Residual delta        <= {delta:.4e} (crest={info['crest_res_hi']:.3e}, small={info['rho_small_hi']:.3e}, main={info['rho_main_hi']:.3e})")
    print(f"Contraction q_0       <= {q_0:.6f} (Regime 1: {q_reg1:.6f}, Regime 2: {q_reg2:.6f})")
    print(f"Ball contraction q    <= {q_ball:.6f} (C_pert={C_pert:.2f}, r_star={r_star:.4e})")
    print(f"Certified width        = {width:.4e}")
    print(json.dumps({"interval": [lo_str, hi_str]}))

if __name__ == "__main__":
    main()
