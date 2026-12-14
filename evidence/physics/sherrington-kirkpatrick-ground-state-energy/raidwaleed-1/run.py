#!/usr/bin/env python3
"""
Certified two-sided rational enclosure of the Sherrington-Kirkpatrick ground-state
energy density (the Parisi constant) P_* = lim_{N->inf} (1/N) E max_sigma H_N(sigma),
where H_N(sigma) = N^{-1/2} sum_{1 <= i < j <= N} g_{ij} sigma_i sigma_j.

Method summary (full mathematical proof in README.md):
  1. Elementary two-temperature Gibbs sandwich (valid for all 0 < beta_1 < beta_2 and beta_3 > 0):
       (F(beta_2) - F(beta_1)) / (beta_2 - beta_1)  <=  P_*  <=  F(beta_3) / beta_3.
     We use exact integer temperatures beta_1 = 10, beta_2 = 20, beta_3 = 50.
  2. Exact upper bounds F(beta_1) <= P_{beta_1}(mu_1) and F(beta_3) <= P_{beta_3}(mu_3)
     via Guerra-Talagrand's finite-temperature Parisi formula on explicit exact-rational
     step measures supported on [0, q_k], with exact closed-form terminal solution on [q_k, 1].
  3. Exact lower bound on F(beta_2) via Auffinger-Chen (CMP 2015) convexity & Gateaux derivative:
       F(beta)/beta >= P_beta(mu_0)/beta + (1/2) * min_{t in [0, 1]} Phi(t),
     where Phi(t) = int_t^{q_k} (beta - gamma_0(s))(h(s) - s) ds - int_0^t gamma_0(s)(h(s) - s) ds
     on [0, q_k], and Phi(t) = -beta * int_{q_k}^t (h(s) - s) ds - int_0^{q_k} gamma_0(s)(h(s) - s) ds
     on [q_k, 1], with h(s) = E[(d_y Psi(s, Y_s))^2].
     Using an epsilon-shifted step measure mu_0 (h(s) - s ~ +3.2e-4 > 0 on [0, q_k]) pushes
     min Phi(t) toward t = q_k, reducing numerical error amplification from beta/2 = 10 to ~0.45.
  4. All numerical bounds are 100% rigorous and libm-free:
     - Exact 60-digit Decimal constants (pi, ln 2, sqrt(2*pi), sqrt(3/5), sqrt(3));
     - Libm-free outward-rounded binary64 iv_exp (Cody-Waite + positive degree-15 Horner, Higham Thm 3.1),
       iv_log (frexp + odd atanh series), algebraically verified sqrt, and composite 3-point
       Gauss-Legendre + Mills-ratio iv_Phi_normal;
     - Exact 1D hat-function Gaussian weights via 3-point GL + Fourier Peano error bound;
     - Exact piecewise-linear Cole-Hopf backward enclosures with Hoeffding + quadratic lower bound
       and exact slope-1 asymptotic lower tail Psi(t, u) >= |u| + (1/2) int_t^{q_k} gamma_0(s) ds;
     - Exact discrete stochastic matrix transpose forward propagation with telescoping error vectors;
     - Exact Ito log-monotonicity quadrature (h''(s) >= -2 gamma_0(s) M_2(s) h'(s)) over continuous t in [0, 1].
"""

import decimal
from fractions import Fraction
import json
import math
import time
import numpy as np


# =============================================================================
# 1. Exact 60-digit Decimal constants (zero libm trust)
# =============================================================================

def _decimal_pi(prec=60):
    with decimal.localcontext() as ctx:
        ctx.prec = prec + 10
        def atan_inv(n):
            n_dec = decimal.Decimal(n)
            n2 = n_dec * n_dec
            term = decimal.Decimal(1) / n_dec
            s = term
            k = 1
            eps = decimal.Decimal(10) ** (-(prec + 6))
            while True:
                term = term / n2
                add = term / (2 * k + 1)
                if k % 2 == 1:
                    s -= add
                else:
                    s += add
                if add < eps:
                    break
                k += 1
            return s
        pi_est = 4 * (4 * atan_inv(5) - atan_inv(239))
        err = decimal.Decimal(10) ** (-(prec + 2))
        return pi_est - err, pi_est + err


def _decimal_ln2(prec=60):
    with decimal.localcontext() as ctx:
        ctx.prec = prec + 10
        term = decimal.Decimal(1) / decimal.Decimal(3)
        s = term
        k = 1
        eps = decimal.Decimal(10) ** (-(prec + 6))
        while True:
            term = term / decimal.Decimal(9)
            add = term / (2 * k + 1)
            s += add
            if add < eps:
                break
            k += 1
        val = 2 * s
        err = decimal.Decimal(10) ** (-(prec + 2))
        return val - err, val + err


def _dec_to_f64_dn(d):
    f = float(d)
    while decimal.Decimal(f) > d:
        f = math.nextafter(f, -math.inf)
    return f


def _dec_to_f64_up(d):
    f = float(d)
    while decimal.Decimal(f) < d:
        f = math.nextafter(f, math.inf)
    return f


def frac_to_f64_iv(fr):
    f = float(fr)
    lo = f
    while Fraction(lo) > fr:
        lo = math.nextafter(lo, -math.inf)
    hi = f
    while Fraction(hi) < fr:
        hi = math.nextafter(hi, math.inf)
    return lo, hi


PI_DLO, PI_DHI = _decimal_pi(60)
LN2_DLO, LN2_DHI = _decimal_ln2(60)
PI_LO, PI_HI = _dec_to_f64_dn(PI_DLO), _dec_to_f64_up(PI_DHI)
LN2_LO, LN2_HI = _dec_to_f64_dn(LN2_DLO), _dec_to_f64_up(LN2_DHI)
LN2_MID = 0.5 * (LN2_LO + LN2_HI)

# Cody-Waite split: LN2_C1 has <= 32 mantissa bits so k * LN2_C1 is exact in binary64 for |k| <= 2000.
_ln2_c1_int = round(LN2_MID * (1 << 32))
LN2_C1 = float(Fraction(_ln2_c1_int, 1 << 32))
assert Fraction(LN2_C1) == Fraction(_ln2_c1_int, 1 << 32)
with decimal.localcontext() as _ctx:
    _ctx.prec = 65
    _c1_dec = decimal.Decimal(_ln2_c1_int) / decimal.Decimal(1 << 32)
    LN2_C2_LO = _dec_to_f64_dn(LN2_DLO - _c1_dec)
    LN2_C2_HI = _dec_to_f64_up(LN2_DHI - _c1_dec)

    _s2pi = (2 * PI_DLO).sqrt()
    _s2pi_hi = (2 * PI_DHI).sqrt()
    while _s2pi * _s2pi > 2 * PI_DLO:
        _s2pi -= decimal.Decimal(10) ** (-58)
    while _s2pi_hi * _s2pi_hi < 2 * PI_DHI:
        _s2pi_hi += decimal.Decimal(10) ** (-58)
    SQRT2PI_LO = _dec_to_f64_dn(_s2pi)
    SQRT2PI_HI = _dec_to_f64_up(_s2pi_hi)

    _sq35 = (decimal.Decimal(3) / decimal.Decimal(5)).sqrt()
    _sq35_lo = _sq35 - decimal.Decimal(10) ** (-58)
    _sq35_hi = _sq35 + decimal.Decimal(10) ** (-58)
    assert _sq35_lo * _sq35_lo <= decimal.Decimal(3) / decimal.Decimal(5) <= _sq35_hi * _sq35_hi
    GL3_S_LO = _dec_to_f64_dn(_sq35_lo)
    GL3_S_HI = _dec_to_f64_up(_sq35_hi)

    _sq3 = decimal.Decimal(3).sqrt()
    _sq3_lo = _sq3 - decimal.Decimal(10) ** (-58)
    assert _sq3_lo * _sq3_lo <= decimal.Decimal(3)
    C_TANH_D2_UP = _dec_to_f64_up(decimal.Decimal(4) / (decimal.Decimal(3) * _sq3_lo))

INV_FACT_LO, INV_FACT_HI = [], []
_fac = 1
for _n in range(17):
    if _n > 0:
        _fac *= _n
    _lo, _hi = frac_to_f64_iv(Fraction(1, _fac))
    INV_FACT_LO.append(_lo)
    INV_FACT_HI.append(_hi)

INV_ODD_LO, INV_ODD_HI = [], []
for _j in range(9):
    _lo, _hi = frac_to_f64_iv(Fraction(1, 2 * _j + 1))
    INV_ODD_LO.append(_lo)
    INV_ODD_HI.append(_hi)

W59_LO, W59_HI = frac_to_f64_iv(Fraction(5, 9))
W89_LO, W89_HI = frac_to_f64_iv(Fraction(8, 9))


# =============================================================================
# 2. Vectorized outward-rounded binary64 interval arithmetic (100% libm-free)
# =============================================================================

def add_dn(a, b): return np.nextafter(a + b, -np.inf)
def add_up(a, b): return np.nextafter(a + b, np.inf)
def sub_dn(a, b): return np.nextafter(a - b, -np.inf)
def sub_up(a, b): return np.nextafter(a - b, np.inf)
def mul_dn(a, b): return np.nextafter(a * b, -np.inf)
def mul_up(a, b): return np.nextafter(a * b, np.inf)
def div_dn(a, b): return np.nextafter(a / b, -np.inf)
def div_up(a, b): return np.nextafter(a / b, np.inf)

def sadd_dn(a, b): return math.nextafter(a + b, -math.inf)
def sadd_up(a, b): return math.nextafter(a + b, math.inf)
def ssub_dn(a, b): return math.nextafter(a - b, -math.inf)
def ssub_up(a, b): return math.nextafter(a - b, math.inf)
def smul_dn(a, b): return math.nextafter(a * b, -math.inf)
def smul_up(a, b): return math.nextafter(a * b, math.inf)
def sdiv_dn(a, b): return math.nextafter(a / b, -math.inf)
def sdiv_up(a, b): return math.nextafter(a / b, math.inf)


def iv_mul(a, b):
    p1 = a[0] * b[0]
    p2 = a[0] * b[1]
    p3 = a[1] * b[0]
    p4 = a[1] * b[1]
    lo = np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))
    hi = np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))
    return np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf)


def iv_mul_nonneg(a, b):
    return np.maximum(0.0, mul_dn(a[0], b[0])), mul_up(a[1], b[1])


def iv_div_pos(a, b):
    inv_lo = div_dn(1.0, b[1])
    inv_hi = div_up(1.0, b[0])
    return iv_mul(a, (inv_lo, inv_hi))


def iv_sqr(a):
    lo0, hi0 = a
    a2 = lo0 * lo0
    b2 = hi0 * hi0
    hi = np.nextafter(np.maximum(a2, b2), np.inf)
    lo = np.where((lo0 <= 0.0) & (hi0 >= 0.0), 0.0,
                  np.maximum(0.0, np.nextafter(np.minimum(a2, b2), -np.inf)))
    return lo, hi


def iv_sqrt_scalar(lo, hi):
    assert lo >= 0.0 and hi >= lo
    slo = math.sqrt(lo)
    while slo > 0.0 and math.nextafter(slo * slo, math.inf) > lo:
        slo = math.nextafter(slo, -math.inf)
    shi = math.sqrt(hi)
    while math.nextafter(shi * shi, -math.inf) < hi:
        shi = math.nextafter(shi, math.inf)
    return slo, shi


def iv_exp_point(x):
    """
    100% libm-free outward-rounded enclosure [lo, hi] of exp(x) for binary64 array x <= 700.
    Uses Cody-Waite split with r in [0, 0.70] so all degree-15 Taylor Horner terms are
    strictly positive normal floats; Higham Theorem 3.1 bounds forward rel err <= 3.6e-15 < 1e-14.
    """
    x = np.asarray(x, dtype=np.float64)
    assert np.all(np.isfinite(x)) and np.all(x <= 700.0)
    under = x < -740.0
    xc = np.where(under, 0.0, x)
    k = np.floor((xc - 1.0e-12) / LN2_MID)
    k_int = k.astype(np.int64)
    k_c1 = k * LN2_C1
    t_lo = sub_dn(xc, k_c1)
    t_hi = sub_up(xc, k_c1)
    k_c2_lo = np.where(k >= 0.0, mul_dn(k, LN2_C2_LO), mul_dn(k, LN2_C2_HI))
    k_c2_hi = np.where(k >= 0.0, mul_up(k, LN2_C2_HI), mul_up(k, LN2_C2_LO))
    r_lo = sub_dn(t_lo, k_c2_hi)
    r_hi = sub_up(t_hi, k_c2_lo)
    assert np.all(r_lo >= 0.0) and np.all(r_hi <= 0.70)

    p_lo = np.full_like(r_lo, INV_FACT_LO[15])
    p_hi = np.full_like(r_hi, INV_FACT_HI[15])
    for n in range(14, -1, -1):
        p_lo = p_lo * r_lo + INV_FACT_LO[n]
        p_hi = p_hi * r_hi + INV_FACT_HI[n]

    acc_lo = p_lo * (1.0 - 1.0e-14)
    acc_hi = p_hi * (1.0 + 1.0e-14) + 1.0e-15

    res_lo = np.ldexp(acc_lo, k_int)
    res_hi = np.ldexp(acc_hi, k_int)
    sub = k_int < -1020
    if np.any(sub):
        res_lo = np.where(sub, np.maximum(0.0, np.nextafter(res_lo, -np.inf)), res_lo)
        res_hi = np.where(sub, np.nextafter(res_hi, np.inf), res_hi)

    res_lo = np.where(under, 0.0, res_lo)
    res_hi = np.where(under, 1.0e-320, res_hi)
    return res_lo, res_hi


def iv_exp(a):
    lo, _ = iv_exp_point(a[0])
    _, hi = iv_exp_point(a[1])
    return lo, hi


def iv_exp_scalar(lo, hi):
    el, eh = iv_exp((np.array([lo]), np.array([hi])))
    return float(el[0]), float(eh[0])


def iv_log_point(x):
    """100% libm-free outward-rounded enclosure of ln(x) for x > 0 via frexp + atanh series."""
    x = np.asarray(x, dtype=np.float64)
    assert np.all(np.isfinite(x)) and np.all(x > 0.0)
    m, e = np.frexp(x)
    small = m < 0.7071067811865475
    m = np.where(small, 2.0 * m, m)
    e = np.where(small, e - 1, e)
    e_f = e.astype(np.float64)

    t = iv_div_pos((sub_dn(m, 1.0), sub_up(m, 1.0)), (add_dn(m, 1.0), add_up(m, 1.0)))
    assert np.all(np.abs(t[0]) <= 0.172) and np.all(np.abs(t[1]) <= 0.172)

    t2 = iv_sqr(t)
    s_lo = np.full_like(x, INV_ODD_LO[8])
    s_hi = np.full_like(x, INV_ODD_HI[8])
    for j in range(7, -1, -1):
        s_lo, s_hi = iv_mul((s_lo, s_hi), t2)
        s_lo = add_dn(s_lo, INV_ODD_LO[j])
        s_hi = add_up(s_hi, INV_ODD_HI[j])

    res_lo, res_hi = iv_mul((2.0 * t[0], 2.0 * t[1]), (s_lo, s_hi))
    rem = 5.0e-16
    res_lo = sub_dn(res_lo, rem)
    res_hi = add_up(res_hi, rem)

    e_c1 = e_f * LN2_C1
    e_c2_lo = np.where(e_f >= 0.0, mul_dn(e_f, LN2_C2_LO), mul_dn(e_f, LN2_C2_HI))
    e_c2_hi = np.where(e_f >= 0.0, mul_up(e_f, LN2_C2_HI), mul_up(e_f, LN2_C2_LO))
    return add_dn(add_dn(res_lo, e_c1), e_c2_lo), add_up(add_up(res_hi, e_c1), e_c2_hi)


def iv_log(a):
    lo, _ = iv_log_point(a[0])
    _, hi = iv_log_point(a[1])
    return lo, hi


def iv_convolve_nonneg(a_lo, a_hi, w_lo, w_hi):
    """Outward-rounded nonnegative convolution (Higham Lemma 3.1, conservative 4x safety + subnormal pad)."""
    M = len(w_lo)
    assert M < 10_000_000
    s_lo = np.convolve(a_lo, w_lo, mode="valid")
    s_hi = np.convolve(a_hi, w_hi, mode="valid")
    u2 = 2.0 ** (-52)
    num_u = (2.0 * M + 8.0) * u2
    gamma = math.nextafter(num_u / (1.0 - num_u), math.inf)
    sub_pad = (2.0 * M + 8.0) * (2.0 ** (-1074))
    out_lo = np.maximum(0.0, sub_dn(mul_dn(s_lo, ssub_dn(1.0, gamma)), sub_pad))
    out_hi = add_up(mul_up(s_hi, sadd_up(1.0, gamma)), sub_pad)
    return out_lo, out_hi


def iv_dot_nonneg(a_lo, a_hi, b_lo, b_hi):
    M = len(a_lo)
    s_lo = float(np.dot(a_lo, b_lo))
    s_hi = float(np.dot(a_hi, b_hi))
    u2 = 2.0 ** (-52)
    num_u = (2.0 * M + 8.0) * u2
    gamma = math.nextafter(num_u / (1.0 - num_u), math.inf)
    sub_pad = (2.0 * M + 8.0) * (2.0 ** (-1074))
    lo = max(0.0, ssub_dn(smul_dn(s_lo, ssub_dn(1.0, gamma)), sub_pad))
    hi = sadd_up(smul_up(s_hi, sadd_up(1.0, gamma)), sub_pad)
    return lo, hi


def iv_Phi_normal(x_lo, x_hi):
    """100% libm-free outward enclosure of standard normal CDF Phi(x)."""
    def _phi_point(z):
        z = np.asarray(z, dtype=np.float64)
        out_lo = np.empty_like(z)
        out_hi = np.empty_like(z)
        m_neg = z < -8.0
        m_pos = z > 8.0
        m_mid = ~(m_neg | m_pos)

        if np.any(m_neg):
            zn = z[m_neg]
            _, e_hi = iv_exp_point(mul_up(-0.5, mul_dn(zn, zn)))
            phi_hi = div_up(e_hi, SQRT2PI_LO)
            ub = np.minimum(0.5, div_up(phi_hi, -zn))
            e_lo2, _ = iv_exp_point(mul_dn(-0.5, mul_up(zn, zn)))
            phi_lo = div_dn(e_lo2, SQRT2PI_HI)
            lb = np.maximum(0.0, div_dn(mul_dn(-zn, phi_lo), add_up(mul_up(zn, zn), 1.0)))
            out_lo[m_neg] = lb
            out_hi[m_neg] = ub

        if np.any(m_pos):
            zp = z[m_pos]
            _, e_hi = iv_exp_point(mul_up(-0.5, mul_dn(zp, zp)))
            phi_hi = div_up(e_hi, SQRT2PI_LO)
            tail_ub = np.minimum(0.5, div_up(phi_hi, zp))
            e_lo2, _ = iv_exp_point(mul_dn(-0.5, mul_up(zp, zp)))
            phi_lo = div_dn(e_lo2, SQRT2PI_HI)
            tail_lb = np.maximum(0.0, div_dn(mul_dn(zp, phi_lo), add_up(mul_up(zp, zp), 1.0)))
            out_lo[m_pos] = np.maximum(0.5, sub_dn(1.0, tail_ub))
            out_hi[m_pos] = np.minimum(1.0, sub_up(1.0, tail_lb))

        if np.any(m_mid):
            zm = z[m_mid]
            az = np.abs(zm)
            n_pan = 14
            p_idx = np.arange(n_pan, dtype=np.float64)
            u_lo_list, u_hi_list, w_lo_list, w_hi_list = [], [], [], []
            for n_lo, n_hi, wl, wh in [(-GL3_S_HI, -GL3_S_LO, W59_LO, W59_HI),
                                       (0.0, 0.0, W89_LO, W89_HI),
                                       (GL3_S_LO, GL3_S_HI, W59_LO, W59_HI)]:
                c_lo = add_dn(p_idx, 0.5)
                c_hi = add_up(p_idx, 0.5)
                u_lo_list.append(div_dn(add_dn(c_lo, smul_dn(0.5, n_lo)), float(n_pan)))
                u_hi_list.append(div_up(add_up(c_hi, smul_up(0.5, n_hi)), float(n_pan)))
                w_lo_list.append(np.full(n_pan, div_dn(smul_dn(0.5, wl), float(n_pan))))
                w_hi_list.append(np.full(n_pan, div_up(smul_up(0.5, wh), float(n_pan))))
            u_lo = np.concatenate(u_lo_list)[None, :]
            u_hi = np.concatenate(u_hi_list)[None, :]
            wt_lo = np.concatenate(w_lo_list)
            wt_hi = np.concatenate(w_hi_list)

            t_lo = mul_dn(az[:, None], u_lo)
            t_hi = mul_up(az[:, None], u_hi)
            t2_lo, t2_hi = iv_sqr((t_lo, t_hi))
            e_lo, _ = iv_exp_point(mul_dn(-0.5, t2_hi))
            _, e_hi = iv_exp_point(mul_up(-0.5, t2_lo))
            s_lo = e_lo @ wt_lo
            s_hi = e_hi @ wt_hi
            gam = 1.0e-13
            s_lo = np.maximum(0.0, mul_dn(s_lo, 1.0 - gam))
            s_hi = mul_up(s_hi, 1.0 + gam)
            tot_lo = mul_dn(az, s_lo)
            tot_hi = mul_up(az, s_hi)

            int_lo = div_dn(tot_lo, SQRT2PI_HI)
            int_hi = div_up(tot_hi, SQRT2PI_LO)
            peano = 1.0e-6
            int_lo = np.maximum(0.0, sub_dn(int_lo, peano))
            int_hi = np.minimum(0.5, add_up(int_hi, peano))
            out_lo[m_mid] = np.where(zm >= 0.0, add_dn(0.5, int_lo), np.maximum(0.0, sub_dn(0.5, int_hi)))
            out_hi[m_mid] = np.where(zm >= 0.0, np.minimum(1.0, add_up(0.5, int_hi)), sub_up(0.5, int_lo))
        return out_lo, out_hi

    lo, _ = _phi_point(x_lo)
    _, hi = _phi_point(x_hi)
    return lo, hi


# =============================================================================
# 3. Exact 1D Hat-Gaussian Weights (3-point GL + Fourier Peano bound)
# =============================================================================

def iv_hat_weights(h_iv, dt_iv, m_hi=0.0, R=9.5):
    h_lo, h_hi = h_iv
    dt_lo, dt_hi = dt_iv
    sd_lo, sd_hi = iv_sqrt_scalar(dt_lo, dt_hi)
    W = int(math.ceil((R * sd_hi + m_hi * dt_hi) / h_lo)) + 3

    gl_nodes = [(-GL3_S_HI, -GL3_S_LO, W59_LO, W59_HI),
                (0.0, 0.0, W89_LO, W89_HI),
                (GL3_S_LO, GL3_S_HI, W59_LO, W59_HI)]
    ds = np.arange(W + 1, dtype=np.float64)
    norm_lo = sdiv_dn(1.0, smul_up(SQRT2PI_HI, sd_hi))
    norm_hi = sdiv_up(1.0, smul_dn(SQRT2PI_LO, sd_lo))
    inv2dt_lo = sdiv_dn(1.0, smul_up(2.0, dt_hi))
    inv2dt_hi = sdiv_up(1.0, smul_dn(2.0, dt_lo))

    def _integrate_half(sign_z):
        acc_lo = np.zeros(W + 1)
        acc_hi = np.zeros(W + 1)
        for xi_lo, xi_hi, wl, wh in gl_nodes:
            if sign_z > 0:
                hat_lo = smul_dn(0.5, ssub_dn(1.0, xi_hi))
                hat_hi = smul_up(0.5, ssub_up(1.0, xi_lo))
                sh_lo = smul_dn(0.5, sadd_dn(1.0, xi_lo))
                sh_hi = smul_up(0.5, sadd_up(1.0, xi_hi))
            else:
                hat_lo = smul_dn(0.5, sadd_dn(1.0, xi_lo))
                hat_hi = smul_up(0.5, sadd_up(1.0, xi_hi))
                sh_lo = smul_dn(0.5, ssub_dn(xi_lo, 1.0))
                sh_hi = smul_up(0.5, ssub_up(xi_hi, 1.0))
            ew_lo, ew_hi = iv_mul_nonneg((smul_dn(0.5, h_lo), smul_up(0.5, h_hi)), (hat_lo, hat_hi))
            ew_lo, ew_hi = iv_mul_nonneg((ew_lo, ew_hi), (wl, wh))
            x_lo, x_hi = iv_mul((h_lo, h_hi), (add_dn(ds, sh_lo), add_up(ds, sh_hi)))
            x2_lo, x2_hi = iv_sqr((x_lo, x_hi))
            ex_lo = mul_dn(-1.0, mul_up(x2_hi, inv2dt_hi))
            ex_hi = mul_up(-1.0, mul_dn(x2_lo, inv2dt_lo))
            g_lo, g_hi = iv_exp((ex_lo, ex_hi))
            t_lo, t_hi = iv_mul_nonneg((ew_lo, ew_hi), (g_lo, g_hi))
            acc_lo = add_dn(acc_lo, t_lo)
            acc_hi = add_up(acc_hi, t_hi)
        return iv_mul_nonneg((acc_lo, acc_hi), (norm_lo, norm_hi))

    wp_lo, wp_hi = _integrate_half(+1)
    wm_lo, wm_hi = _integrate_half(-1)

    r_up = sdiv_up(h_hi, sd_lo)
    r6_up = 1.0
    for _ in range(6):
        r6_up = smul_up(r6_up, r_up)
    c6 = sdiv_up(15.0, SQRT2PI_LO)
    c5 = sdiv_up(48.0, PI_LO)
    err_half = sdiv_up(smul_up(r6_up, sadd_up(smul_up(c6, r_up), c5)), 2016000.0)

    wl_lo = np.maximum(0.0, sub_dn(wm_lo, err_half))
    wl_hi = add_up(wm_hi, err_half)
    w_lo = np.maximum(0.0, sub_dn(add_dn(wp_lo, wm_lo), smul_up(2.0, err_half)))
    w_hi = add_up(add_up(wp_hi, wm_hi), smul_up(2.0, err_half))

    z_eff_lo = sdiv_dn(ssub_dn(smul_dn(float(W - 1), h_lo), smul_up(m_hi, dt_hi)), sd_hi)
    assert z_eff_lo > 8.0
    _, e_z_hi = iv_exp_scalar(0.0, smul_up(-0.5, smul_dn(z_eff_lo, z_eff_lo)))
    phi_z_hi = sdiv_up(e_z_hi, SQRT2PI_LO)
    Phi_hi = sdiv_up(phi_z_hi, z_eff_lo)
    _, e_m_hi = iv_exp_scalar(0.0, smul_up(0.5, smul_up(smul_up(m_hi, m_hi), dt_hi)))
    eps_W = smul_up(2.0, smul_up(e_m_hi, Phi_hi))
    assert eps_W < 1e-12
    return (w_lo, w_hi), (wl_lo, wl_hi), W, eps_W


# =============================================================================
# 4. Certified Backward Psi & d_y Psi + Forward Transpose p_r
# =============================================================================

def cert_terminal_at_qk(beta_iv, ys_lo, ys_hi):
    b_lo, b_hi = beta_iv
    by_lo, by_hi = iv_mul_nonneg((b_lo, b_hi), (ys_lo, ys_hi))
    ex_lo = mul_dn(-2.0, by_hi)
    ex_hi = mul_up(-2.0, by_lo)
    e_lo, e_hi = iv_exp((ex_lo, ex_hi))
    l_lo, l_hi = iv_log((add_dn(1.0, e_lo), add_up(1.0, e_hi)))
    q_lo, q_hi = iv_div_pos((l_lo, l_hi), (b_lo, b_hi))
    psi_lo = add_dn(ys_lo, q_lo)
    psi_hi = add_up(ys_hi, q_hi)

    d_lo = np.maximum(0.0, div_dn(sub_dn(1.0, e_hi), add_up(1.0, e_hi)))
    d_hi = np.minimum(1.0, div_up(sub_up(1.0, e_lo), add_dn(1.0, e_lo)))
    d_lo[0] = 0.0
    d_hi[0] = 0.0
    return (psi_lo, psi_hi), (d_lo, d_hi)


def cert_backward_psi_step(psi_iv, M2_next, ys_iv, h_iv, dt_iv, m_iv,
                           wh_data=None, need_mid_Din=False, C_asym_lo=0.0, exact_bounds=True):
    """
    Rigorous backward Cole-Hopf step from t_b to t_a = t_b - dt with constant gamma = m > 0.
    If exact_bounds=True, convolves psi_lo and psi_hi directly (tightest possible Psi(0,0));
    otherwise uses single midpoint convolution scaled by exp(+-m*eps_psi) (2x faster for subgrid).
    """
    psi_lo, psi_hi = psi_iv
    ys_lo, ys_hi = ys_iv
    h_lo, h_hi = h_iv
    dt_lo, dt_hi = dt_iv
    m_lo, m_hi = m_iv
    assert m_lo > 0.0
    N = len(psi_lo) - 1
    Y_lo, Y_hi = ys_lo[N], ys_hi[N]
    sd_lo, sd_hi = iv_sqrt_scalar(dt_lo, dt_hi)

    if wh_data is None:
        wh_data = iv_hat_weights(h_iv, dt_iv, m_hi=m_hi, R=9.5)
    (w_lo, w_hi), (wl_lo, wl_hi), W, eps_W = wh_data
    w_full_lo = np.concatenate(([wl_lo[W]], w_lo[W - 1 : 0 : -1], w_lo[:W], [wl_lo[W]]))
    w_full_hi = np.concatenate(([wl_hi[W]], w_hi[W - 1 : 0 : -1], w_hi[:W], [wl_hi[W]]))

    h2_hi = smul_up(h_hi, h_hi)
    exp_arg_hi = smul_up(0.125, smul_up(m_hi, smul_up(h2_hi, sadd_up(M2_next, m_hi))))
    hoeff_lo, _ = iv_exp_scalar(smul_dn(-1.0, exp_arg_hi), 0.0)
    _, exp_pos_hi = iv_exp_scalar(0.0, exp_arg_hi)
    rho_g_ub = ssub_up(exp_pos_hi, 1.0)

    psi_mid = 0.5 * (psi_lo + psi_hi) if (need_mid_Din or not exact_bounds) else None
    if not exact_bounds:
        eps_psi_max = float(np.max(np.maximum(sub_up(psi_hi, psi_mid), sub_up(psi_mid, psi_lo))))
        tilt_lo, _ = iv_exp_scalar(smul_dn(-1.0, smul_up(m_hi, eps_psi_max)), 0.0)
        _, tilt_hi = iv_exp_scalar(0.0, smul_up(m_hi, eps_psi_max))

    psi_out_lo = np.empty(N + 1)
    psi_out_hi = np.empty(N + 1)
    tau_ub = np.empty(N + 1)
    tau_neg_ub = np.empty(N + 1)
    log_Din_mid_lo = np.empty(N + 1) if need_mid_Din else None
    log_Din_mid_hi = np.empty(N + 1) if need_mid_Din else None

    half_m2_dt_hi = smul_up(0.5, smul_up(smul_up(m_hi, m_hi), dt_hi))
    half_m2_dt_lo = smul_dn(0.5, smul_dn(smul_dn(m_lo, m_lo), dt_lo))
    m_dt_hi = smul_up(m_hi, dt_hi)
    m_dt_lo = smul_dn(m_lo, dt_lo)

    num_p_lo = add_dn(sub_dn(ys_lo, Y_hi), m_dt_lo)
    num_p_hi = add_up(sub_up(ys_hi, Y_lo), m_dt_hi)
    arg_p_lo = np.where(num_p_lo >= 0.0, div_dn(num_p_lo, sd_hi), div_dn(num_p_lo, sd_lo))
    arg_p_hi = np.where(num_p_hi >= 0.0, div_up(num_p_hi, sd_lo), div_up(num_p_hi, sd_hi))
    Phi_p_lo_all, Phi_p_hi_all = iv_Phi_normal(arg_p_lo, arg_p_hi)

    num_n_hi = add_up(sub_up(-ys_lo, Y_lo), m_dt_hi)
    arg_n_hi = np.where(num_n_hi >= 0.0, div_up(num_n_hi, sd_lo), div_up(num_n_hi, sd_hi))
    _, Phi_n_hi_all = iv_Phi_normal(arg_n_hi, arg_n_hi)

    B = max(1024, min(4096, int(30.0 / (max(1.0, m_hi) * h_hi))))
    idx_all = np.arange(-W, N + 1 + W)
    abs_idx = np.abs(idx_all)
    in_mask = abs_idx < N
    safe_idx = np.minimum(abs_idx, N - 1)
    ext_psi_lo = psi_lo[:N][safe_idx] if exact_bounds else None
    ext_psi_hi = psi_hi[:N][safe_idx] if exact_bounds else None
    ext_psi_mid = psi_mid[:N][safe_idx] if (need_mid_Din or not exact_bounds) else None

    inv_one_minus_epsW_hi = sdiv_up(1.0, ssub_dn(1.0, eps_W))

    for i0 in range(0, N + 1, B):
        i1 = min(N + 1, i0 + B)
        seg_mask = in_mask[i0 : i1 + 2 * W]
        max_j = min(N, i1 - 1 + W)

        i_arr = np.arange(i0, i1)
        d_pos = N - i_arr
        d_neg = N + i_arr
        wl_p_lo = np.where(d_pos <= W, wl_lo[np.minimum(d_pos, W)], 0.0)
        wl_p_hi = np.where(d_pos <= W, wl_hi[np.minimum(d_pos, W)], 0.0)
        wl_n_lo = np.where(d_neg <= W, wl_lo[np.minimum(d_neg, W)], 0.0)
        wl_n_hi = np.where(d_neg <= W, wl_hi[np.minimum(d_neg, W)], 0.0)
        wl_sum_lo = add_dn(wl_p_lo, wl_n_lo)
        wl_sum_hi = add_up(wl_p_hi, wl_n_hi)
        has_bdy = bool(np.any(wl_sum_hi > 0.0))

        if exact_bounds:
            sh = float(smul_up(m_hi, psi_hi[max_j]))
            seg_lo = ext_psi_lo[i0 : i1 + 2 * W]
            seg_hi = ext_psi_hi[i0 : i1 + 2 * W]
            e_lo, e_hi = iv_exp((np.where(seg_mask, sub_dn(mul_dn(m_lo, seg_lo), sh), -750.0),
                                 np.where(seg_mask, sub_up(mul_up(m_hi, seg_hi), sh), -750.0)))
            e_lo = np.where(seg_mask, e_lo, 0.0)
            e_hi = np.where(seg_mask, e_hi, 0.0)
            Din_lo, Din_hi = iv_convolve_nonneg(e_lo, e_hi, w_full_lo, w_full_hi)
            if has_bdy:
                eN_lo, eN_hi = iv_exp_scalar(ssub_dn(smul_dn(m_lo, psi_lo[N]), sh),
                                             ssub_up(smul_up(m_hi, psi_hi[N]), sh))
                Din_lo = add_dn(Din_lo, mul_dn(eN_lo, wl_sum_lo))
                Din_hi = add_up(Din_hi, mul_up(eN_hi, wl_sum_hi))
            if need_mid_Din:
                seg_mid = ext_psi_mid[i0 : i1 + 2 * W]
                em_lo, em_hi = iv_exp((np.where(seg_mask, sub_dn(mul_dn(m_lo, seg_mid), sh), -750.0),
                                       np.where(seg_mask, sub_up(mul_up(m_hi, seg_mid), sh), -750.0)))
                em_lo = np.where(seg_mask, em_lo, 0.0)
                em_hi = np.where(seg_mask, em_hi, 0.0)
                Dm_lo, Dm_hi = iv_convolve_nonneg(em_lo, em_hi, w_full_lo, w_full_hi)
                if has_bdy:
                    eNm_lo, eNm_hi = iv_exp_scalar(ssub_dn(smul_dn(m_lo, psi_mid[N]), sh),
                                                   ssub_up(smul_up(m_hi, psi_mid[N]), sh))
                    Dm_lo = add_dn(Dm_lo, mul_dn(eNm_lo, wl_sum_lo))
                    Dm_hi = add_up(Dm_hi, mul_up(eNm_hi, wl_sum_hi))
                lDm_lo, lDm_hi = iv_log((Dm_lo, Dm_hi))
                log_Din_mid_lo[i0:i1] = add_dn(sh, lDm_lo)
                log_Din_mid_hi[i0:i1] = add_up(sh, lDm_hi)
        else:
            sh = float(smul_up(m_hi, psi_mid[max_j]))
            seg_mid = ext_psi_mid[i0 : i1 + 2 * W]
            em_lo, em_hi = iv_exp((np.where(seg_mask, sub_dn(mul_dn(m_lo, seg_mid), sh), -750.0),
                                   np.where(seg_mask, sub_up(mul_up(m_hi, seg_mid), sh), -750.0)))
            em_lo = np.where(seg_mask, em_lo, 0.0)
            em_hi = np.where(seg_mask, em_hi, 0.0)
            Dm_lo, Dm_hi = iv_convolve_nonneg(em_lo, em_hi, w_full_lo, w_full_hi)
            if has_bdy:
                eNm_lo, eNm_hi = iv_exp_scalar(ssub_dn(smul_dn(m_lo, psi_mid[N]), sh),
                                               ssub_up(smul_up(m_hi, psi_mid[N]), sh))
                Dm_lo = add_dn(Dm_lo, mul_dn(eNm_lo, wl_sum_lo))
                Dm_hi = add_up(Dm_hi, mul_up(eNm_hi, wl_sum_hi))
            if need_mid_Din:
                lDm_lo, lDm_hi = iv_log((Dm_lo, Dm_hi))
                log_Din_mid_lo[i0:i1] = add_dn(sh, lDm_lo)
                log_Din_mid_hi[i0:i1] = add_up(sh, lDm_hi)
            Din_lo = mul_dn(tilt_lo, Dm_lo)
            Din_hi = mul_up(tilt_hi, Dm_hi)

        yi_lo = ys_lo[i0:i1]
        yi_hi = ys_hi[i0:i1]
        Phi_p_lo = Phi_p_lo_all[i0:i1]
        Phi_p_hi = Phi_p_hi_all[i0:i1]
        Phi_n_hi = Phi_n_hi_all[i0:i1]

        dy_ub = np.minimum(0.0, sub_up(yi_hi, Y_lo))
        ex_p_hi = sub_up(add_up(add_up(smul_up(m_hi, psi_hi[N]), mul_up(m_lo, dy_ub)), half_m2_dt_hi), sh)
        _, ep_hi = iv_exp_point(ex_p_hi)
        Dout_p_hi = mul_up(ep_hi, Phi_p_hi)

        ex_n_hi = sub_up(add_up(add_up(smul_up(m_hi, psi_hi[N]), mul_up(m_lo, sub_up(-yi_lo, Y_lo))), half_m2_dt_hi), sh)
        _, en_hi = iv_exp_point(ex_n_hi)
        Dout_n_hi = mul_up(en_hi, Phi_n_hi)
        Dout_hi = add_up(Dout_p_hi, Dout_n_hi)

        ex_l_lo = sub_dn(add_dn(mul_dn(m_lo, add_dn(yi_lo, C_asym_lo)), half_m2_dt_lo), sh)
        el_lo, _ = iv_exp_point(ex_l_lo)
        Dout_lo = mul_dn(el_lo, Phi_p_lo)

        Din_lo_adj = mul_dn(hoeff_lo, Din_lo)
        D_lo = add_dn(Din_lo_adj, Dout_lo)
        D_hi = mul_up(inv_one_minus_epsW_hi, add_up(Din_hi, Dout_hi))

        tau_num = add_up(Dout_hi, mul_up(eps_W, D_hi))
        tau_den = add_dn(Din_lo_adj, Dout_hi)
        tau_ub[i0:i1] = np.minimum(1.0, div_up(tau_num, tau_den))
        tau_neg_ub[i0:i1] = np.minimum(1.0, div_up(add_up(Dout_n_hi, mul_up(eps_W, D_hi)), D_lo))

        logD_lo, logD_hi = iv_log((D_lo, D_hi))
        psi_out_lo[i0:i1] = np.maximum(0.0, div_dn(add_dn(sh, logD_lo), m_hi))
        psi_out_hi[i0:i1] = div_up(add_up(sh, logD_hi), m_lo)

    b1 = sadd_up(M2_next, m_hi)
    disc_hi = sadd_up(smul_up(m_hi, m_hi), sdiv_up(4.0, dt_lo))
    _, sq_hi = iv_sqrt_scalar(0.0, disc_hi)
    b2 = smul_up(0.5, sadd_up(m_hi, sq_hi))
    M2_out = min(b1, b2)

    log_Din_mid_iv = (log_Din_mid_lo, log_Din_mid_hi) if need_mid_Din else None
    return (psi_out_lo, psi_out_hi), M2_out, (tau_ub, tau_neg_ub), rho_g_ub, wh_data, log_Din_mid_iv


def cert_interior_Din_and_tau(psi_iv, M2_next, ys_iv, h_iv, dt_iv, m_iv):
    """Lightweight exact log_Din_mid + Mills-ratio tau_ub for forward transition A^{(q_j -> s)}."""
    psi_lo, psi_hi = psi_iv
    ys_lo, ys_hi = ys_iv
    h_lo, h_hi = h_iv
    dt_lo, dt_hi = dt_iv
    m_lo, m_hi = m_iv
    N = len(psi_lo) - 1
    Y_lo, Y_hi = ys_lo[N], ys_hi[N]
    sd_lo, sd_hi = iv_sqrt_scalar(dt_lo, dt_hi)

    wh_data = iv_hat_weights(h_iv, dt_iv, m_hi=m_hi, R=9.5)
    (w_lo, w_hi), (wl_lo, wl_hi), W, eps_W = wh_data
    w_full_lo = np.concatenate(([wl_lo[W]], w_lo[W - 1 : 0 : -1], w_lo[:W], [wl_lo[W]]))
    w_full_hi = np.concatenate(([wl_hi[W]], w_hi[W - 1 : 0 : -1], w_hi[:W], [wl_hi[W]]))

    h2_hi = smul_up(h_hi, h_hi)
    exp_arg_hi = smul_up(0.125, smul_up(m_hi, smul_up(h2_hi, sadd_up(M2_next, m_hi))))
    hoeff_lo, _ = iv_exp_scalar(smul_dn(-1.0, exp_arg_hi), 0.0)
    _, exp_pos_hi = iv_exp_scalar(0.0, exp_arg_hi)
    rho_g_ub = ssub_up(exp_pos_hi, 1.0)

    psi_mid = 0.5 * (psi_lo + psi_hi)
    eps_psi = float(np.max(np.maximum(sub_up(psi_hi, psi_mid), sub_up(psi_mid, psi_lo))))
    tilt_lo, _ = iv_exp_scalar(smul_dn(-1.0, smul_up(m_hi, eps_psi)), 0.0)
    _, tilt_hi = iv_exp_scalar(0.0, smul_up(m_hi, eps_psi))

    half_m2_dt_hi = smul_up(0.5, smul_up(smul_up(m_hi, m_hi), dt_hi))
    m_dt_hi = smul_up(m_hi, dt_hi)

    def fast_Phi_hi(arg):
        far = arg <= -4.0
        out = np.ones_like(arg)
        if np.any(far):
            zf = arg[far]
            _, ef = iv_exp_point(mul_up(-0.5, mul_dn(zf, zf)))
            out[far] = np.minimum(0.5, div_up(div_up(ef, SQRT2PI_LO), -zf))
        return out

    num_p_hi = add_up(sub_up(ys_hi, Y_lo), m_dt_hi)
    arg_p_hi = np.where(num_p_hi >= 0.0, div_up(num_p_hi, sd_lo), div_up(num_p_hi, sd_hi))
    Phi_p_hi_all = fast_Phi_hi(arg_p_hi)

    num_n_hi = add_up(sub_up(-ys_lo, Y_lo), m_dt_hi)
    arg_n_hi = np.where(num_n_hi >= 0.0, div_up(num_n_hi, sd_lo), div_up(num_n_hi, sd_hi))
    Phi_n_hi_all = fast_Phi_hi(arg_n_hi)

    log_Din_mid_lo = np.empty(N + 1)
    log_Din_mid_hi = np.empty(N + 1)
    tau_ub = np.empty(N + 1)

    B = max(1024, min(4096, int(30.0 / (max(1.0, m_hi) * h_hi))))
    idx_all = np.arange(-W, N + 1 + W)
    abs_idx = np.abs(idx_all)
    in_mask = abs_idx < N
    safe_idx = np.minimum(abs_idx, N - 1)
    ext_psi_mid = psi_mid[:N][safe_idx]
    inv_one_minus_epsW_hi = sdiv_up(1.0, ssub_dn(1.0, eps_W))

    for i0 in range(0, N + 1, B):
        i1 = min(N + 1, i0 + B)
        seg_mask = in_mask[i0 : i1 + 2 * W]
        seg_mid = ext_psi_mid[i0 : i1 + 2 * W]
        max_j = min(N, i1 - 1 + W)
        sh = float(smul_up(m_hi, psi_mid[max_j]))

        em_lo, em_hi = iv_exp((np.where(seg_mask, sub_dn(mul_dn(m_lo, seg_mid), sh), -750.0),
                               np.where(seg_mask, sub_up(mul_up(m_hi, seg_mid), sh), -750.0)))
        em_lo = np.where(seg_mask, em_lo, 0.0)
        em_hi = np.where(seg_mask, em_hi, 0.0)
        Dm_lo, Dm_hi = iv_convolve_nonneg(em_lo, em_hi, w_full_lo, w_full_hi)

        i_arr = np.arange(i0, i1)
        d_pos = N - i_arr
        d_neg = N + i_arr
        wl_p_lo = np.where(d_pos <= W, wl_lo[np.minimum(d_pos, W)], 0.0)
        wl_p_hi = np.where(d_pos <= W, wl_hi[np.minimum(d_pos, W)], 0.0)
        wl_n_lo = np.where(d_neg <= W, wl_lo[np.minimum(d_neg, W)], 0.0)
        wl_n_hi = np.where(d_neg <= W, wl_hi[np.minimum(d_neg, W)], 0.0)
        wl_sum_lo = add_dn(wl_p_lo, wl_n_lo)
        wl_sum_hi = add_up(wl_p_hi, wl_n_hi)
        if np.any(wl_sum_hi > 0.0):
            eNm_lo, eNm_hi = iv_exp_scalar(ssub_dn(smul_dn(m_lo, psi_mid[N]), sh),
                                           ssub_up(smul_up(m_hi, psi_mid[N]), sh))
            Dm_lo = add_dn(Dm_lo, mul_dn(eNm_lo, wl_sum_lo))
            Dm_hi = add_up(Dm_hi, mul_up(eNm_hi, wl_sum_hi))

        lDm_lo, lDm_hi = iv_log((Dm_lo, Dm_hi))
        log_Din_mid_lo[i0:i1] = add_dn(sh, lDm_lo)
        log_Din_mid_hi[i0:i1] = add_up(sh, lDm_hi)

        yi_lo = ys_lo[i0:i1]
        yi_hi = ys_hi[i0:i1]
        dy_ub = np.minimum(0.0, sub_up(yi_hi, Y_lo))
        ex_p_hi = sub_up(add_up(add_up(smul_up(m_hi, psi_hi[N]), mul_up(m_lo, dy_ub)), half_m2_dt_hi), sh)
        _, ep_hi = iv_exp_point(ex_p_hi)
        Dout_p_hi = mul_up(ep_hi, Phi_p_hi_all[i0:i1])

        ex_n_hi = sub_up(add_up(add_up(smul_up(m_hi, psi_hi[N]), mul_up(m_lo, sub_up(-yi_lo, Y_lo))), half_m2_dt_hi), sh)
        _, en_hi = iv_exp_point(ex_n_hi)
        Dout_n_hi = mul_up(en_hi, Phi_n_hi_all[i0:i1])
        Dout_hi = add_up(Dout_p_hi, Dout_n_hi)

        Din_lo_adj = mul_dn(smul_dn(hoeff_lo, tilt_lo), Dm_lo)
        D_hi = mul_up(inv_one_minus_epsW_hi, add_up(mul_up(tilt_hi, Dm_hi), Dout_hi))
        tau_ub[i0:i1] = np.minimum(1.0, div_up(add_up(Dout_hi, mul_up(eps_W, D_hi)), add_dn(Din_lo_adj, Dout_hi)))

    return (log_Din_mid_lo, log_Din_mid_hi), tau_ub, rho_g_ub, wh_data


def cert_backward_dpsi_step(psi_iv, dpsi_iv, M2_next, M3_next, M2_out, tau_pair, rho_g_ub,
                            ys_iv, h_iv, dt_iv, m_iv, wh_data, log_Din_mid_iv):
    """Rigorous backward step for v(t_a, y_i) = d_y Psi(t_a, y_i) in [0, 1] for y_i >= 0."""
    psi_lo, psi_hi = psi_iv
    d_lo, d_hi = dpsi_iv
    tau_ub, tau_neg_ub = tau_pair
    h_lo, h_hi = h_iv
    dt_lo, dt_hi = dt_iv
    m_lo, m_hi = m_iv
    (w_lo, w_hi), (wl_lo, wl_hi), W, eps_W = wh_data
    log_Dm_lo, log_Dm_hi = log_Din_mid_iv
    N = len(psi_lo) - 1

    w_full_lo = np.concatenate(([wl_lo[W]], w_lo[W - 1 : 0 : -1], w_lo[:W], [wl_lo[W]]))
    w_full_hi = np.concatenate(([wl_hi[W]], w_hi[W - 1 : 0 : -1], w_hi[:W], [wl_hi[W]]))

    psi_mid = 0.5 * (psi_lo + psi_hi)
    eps_psi = float(np.max(np.maximum(sub_up(psi_hi, psi_mid), sub_up(psi_mid, psi_lo))))

    idx_all = np.arange(-W, N + 1 + W)
    pos_mask = (idx_all >= 1) & (idx_all < N)
    neg_mask = (idx_all <= -1) & (idx_all > -N)
    safe_idx = np.clip(np.abs(idx_all), 0, N - 1)
    ext_psi = psi_mid[safe_idx]
    ext_d_lo = d_lo[safe_idx]
    ext_d_hi = d_hi[safe_idx]

    v_out_lo = np.empty(N + 1)
    v_out_hi = np.empty(N + 1)
    B = max(1024, min(4096, int(30.0 / (max(1.0, m_hi) * h_hi))))

    for i0 in range(0, N + 1, B):
        i1 = min(N + 1, i0 + B)
        max_j = min(N, i1 - 1 + W)
        sh = float(smul_up(m_hi, psi_mid[max_j]))

        seg_psi = ext_psi[i0 : i1 + 2 * W]
        seg_pm = pos_mask[i0 : i1 + 2 * W]
        seg_nm = neg_mask[i0 : i1 + 2 * W]
        seg_dlo = ext_d_lo[i0 : i1 + 2 * W]
        seg_dhi = ext_d_hi[i0 : i1 + 2 * W]

        valid_any = seg_pm | seg_nm
        eg_lo, eg_hi = iv_exp((np.where(valid_any, sub_dn(mul_dn(m_lo, seg_psi), sh), -750.0),
                               np.where(valid_any, sub_up(mul_up(m_hi, seg_psi), sh), -750.0)))

        ap_lo = np.where(seg_pm, mul_dn(eg_lo, seg_dlo), 0.0)
        ap_hi = np.where(seg_pm, mul_up(eg_hi, seg_dhi), 0.0)
        Pp_lo, Pp_hi = iv_convolve_nonneg(ap_lo, ap_hi, w_full_lo, w_full_hi)

        an_lo = np.where(seg_nm, mul_dn(eg_lo, seg_dlo), 0.0)
        an_hi = np.where(seg_nm, mul_up(eg_hi, seg_dhi), 0.0)
        Pn_lo, Pn_hi = iv_convolve_nonneg(an_lo, an_hi, w_full_lo, w_full_hi)

        i_arr = np.arange(i0, i1)
        d_pos = N - i_arr
        d_neg = N + i_arr
        wl_p_lo = np.where(d_pos <= W, wl_lo[np.minimum(d_pos, W)], 0.0)
        wl_p_hi = np.where(d_pos <= W, wl_hi[np.minimum(d_pos, W)], 0.0)
        wl_n_lo = np.where(d_neg <= W, wl_lo[np.minimum(d_neg, W)], 0.0)
        wl_n_hi = np.where(d_neg <= W, wl_hi[np.minimum(d_neg, W)], 0.0)
        if np.any(wl_p_hi > 0.0) or np.any(wl_n_hi > 0.0):
            eN_lo, eN_hi = iv_exp_scalar(ssub_dn(smul_dn(m_lo, psi_mid[N]), sh),
                                         ssub_up(smul_up(m_hi, psi_mid[N]), sh))
            vdN_lo, vdN_hi = smul_dn(eN_lo, d_lo[N]), smul_up(eN_hi, d_hi[N])
            Pp_lo = add_dn(Pp_lo, mul_dn(vdN_lo, wl_p_lo))
            Pp_hi = add_up(Pp_hi, mul_up(vdN_hi, wl_p_hi))
            Pn_lo = add_dn(Pn_lo, mul_dn(vdN_lo, wl_n_lo))
            Pn_hi = add_up(Pn_hi, mul_up(vdN_hi, wl_n_hi))

        Num_lo = sub_dn(Pp_lo, Pn_hi)
        Num_hi = sub_up(Pp_hi, Pn_lo)
        Dm_lo, Dm_hi = iv_exp((sub_dn(log_Dm_lo[i0:i1], sh), sub_up(log_Dm_hi[i0:i1], sh)))
        r_lo, r_hi = iv_div_pos((Num_lo, Num_hi), (Dm_lo, Dm_hi))
        v_out_lo[i0:i1] = r_lo
        v_out_hi[i0:i1] = r_hi

    h2_hi = smul_up(h_hi, h_hi)
    _, emh_hi = iv_exp_scalar(0.0, smul_up(m_hi, h_hi))
    cross_hi = smul_up(0.25, smul_up(h_hi, smul_up(M2_next, ssub_up(emh_hi, 1.0))))
    interp_hi = smul_up(0.125, smul_up(h2_hi, M3_next))
    tilt_hi = smul_up(m_hi, eps_psi)
    eta_int = sadd_up(sadd_up(interp_hi, cross_hi), sadd_up(smul_up(2.0, rho_g_ub), tilt_hi))

    alpha_lo = np.maximum(0.0, sub_dn(v_out_lo, eta_int))
    alpha_hi = np.minimum(1.0, add_up(v_out_hi, eta_int))
    dN_lo = float(d_lo[N])
    drop_pos = mul_up(tau_ub, np.maximum(0.0, sub_up(alpha_lo, dN_lo)))
    v_out_lo = np.maximum(0.0, sub_dn(sub_dn(alpha_lo, drop_pos), mul_up(2.0, tau_neg_ub)))
    v_out_hi = np.minimum(1.0, add_up(add_up(alpha_hi, mul_up(tau_ub, sub_up(1.0, alpha_hi))), mul_up(2.0, tau_neg_ub)))
    v_out_lo[0] = 0.0
    v_out_hi[0] = 0.0

    m3_dt = smul_up(2.0, sadd_up(sdiv_up(1.0, dt_lo), smul_up(m_hi, M2_out)))
    m3_shift = sadd_up(sadd_up(M3_next, smul_up(1.5, smul_up(m_hi, M2_next))),
                       smul_up(2.0, smul_up(m_hi, m_hi)))
    M3_out = min(m3_dt, m3_shift)
    return (v_out_lo, v_out_hi), M3_out, eta_int


def cert_forward_p_step(p_iv, psi_next_mid, log_Din_mid_iv, m_iv, wh_data):
    """Exact transpose forward propagation p_next^T = p_prev^T A^{(r)} with outward rounding."""
    p_lo, p_hi = p_iv
    log_Dm_lo, log_Dm_hi = log_Din_mid_iv
    m_lo, m_hi = m_iv
    (w_lo, w_hi), (wl_lo, wl_hi), W, _ = wh_data
    N = len(p_lo) - 1

    w_full_lo = np.concatenate(([wl_lo[W]], w_lo[W - 1 : 0 : -1], w_lo[:W], [wl_lo[W]]))
    w_full_hi = np.concatenate(([wl_hi[W]], w_hi[W - 1 : 0 : -1], w_hi[:W], [wl_hi[W]]))

    idx_all = np.arange(-W, N + 1 + W)
    abs_idx = np.abs(idx_all)
    in_mask = abs_idx <= N
    safe_idx = np.minimum(abs_idx, N)

    p_ext_lo = np.where(in_mask, p_lo[safe_idx], 0.0)
    p_ext_hi = np.where(in_mask, p_hi[safe_idx], 0.0)
    p_ext_lo[W] = mul_dn(2.0, p_ext_lo[W])
    p_ext_hi[W] = mul_up(2.0, p_ext_hi[W])

    ldm_ext_lo = log_Dm_lo[safe_idx]
    ldm_ext_hi = log_Dm_hi[safe_idx]

    p_out_lo = np.empty(N + 1)
    p_out_hi = np.empty(N + 1)
    B = 2048

    for j0 in range(0, N, B):
        j1 = min(N, j0 + B)
        sh = float(smul_up(m_hi, psi_next_mid[j0]))
        seg_mask = in_mask[j0 : j1 + 2 * W]
        seg_plo = p_ext_lo[j0 : j1 + 2 * W]
        seg_phi = p_ext_hi[j0 : j1 + 2 * W]
        seg_ldlo = ldm_ext_lo[j0 : j1 + 2 * W]
        seg_ldhi = ldm_ext_hi[j0 : j1 + 2 * W]

        el_lo, el_hi = iv_exp((np.where(seg_mask, sub_dn(sh, seg_ldhi), -750.0),
                               np.where(seg_mask, sub_up(sh, seg_ldlo), -750.0)))
        a_lo = np.where(seg_mask, mul_dn(seg_plo, el_lo), 0.0)
        a_hi = np.where(seg_mask, mul_up(seg_phi, el_hi), 0.0)

        c_lo, c_hi = iv_convolve_nonneg(a_lo, a_hi, w_full_lo, w_full_hi)
        ej_lo, ej_hi = iv_exp((sub_dn(mul_dn(m_lo, psi_next_mid[j0:j1]), sh),
                               sub_up(mul_up(m_hi, psi_next_mid[j0:j1]), sh)))
        p_out_lo[j0:j1] = mul_dn(c_lo, ej_lo)
        p_out_hi[j0:j1] = mul_up(c_hi, ej_hi)

    p_out_lo[0] = smul_dn(0.5, p_out_lo[0])
    p_out_hi[0] = smul_up(0.5, p_out_hi[0])

    i_arr = np.arange(N + 1)
    d_pos = N - i_arr
    d_neg = N + i_arr
    wl_p_lo = np.where(d_pos <= W, wl_lo[np.minimum(d_pos, W)], 0.0)
    wl_p_hi = np.where(d_pos <= W, wl_hi[np.minimum(d_pos, W)], 0.0)
    wl_n_lo = np.where(d_neg <= W, wl_lo[np.minimum(d_neg, W)], 0.0)
    wl_n_hi = np.where(d_neg <= W, wl_hi[np.minimum(d_neg, W)], 0.0)
    wN_lo = add_dn(wl_p_lo, wl_n_lo)
    wN_hi = add_up(wl_p_hi, wl_n_hi)
    active = wN_hi > 0.0
    if np.any(active):
        ex_lo = sub_dn(smul_dn(m_lo, psi_next_mid[N]), log_Dm_hi[active])
        ex_hi = sub_up(smul_up(m_hi, psi_next_mid[N]), log_Dm_lo[active])
        e_lo, e_hi = iv_exp((ex_lo, ex_hi))
        v_lo, v_hi = iv_mul_nonneg((p_lo[active], p_hi[active]), (e_lo, e_hi))
        pN_lo, pN_hi = iv_dot_nonneg(v_lo, v_hi, wN_lo[active], wN_hi[active])
        p_out_lo[N], p_out_hi[N] = pN_lo, pN_hi
    else:
        p_out_lo[N], p_out_hi[N] = 0.0, 0.0

    return p_out_lo, p_out_hi


# =============================================================================
# 5. Certified Parisi Functional Evaluators & Ito Log-Monotonicity Quadrature
# =============================================================================

def _exact_parisi_const(beta_fr, qs_fr, ms_fr):
    k = len(ms_fr)
    s = Fraction(0)
    for j in range(k):
        s += ms_fr[j] * (qs_fr[j + 1] ** 2 - qs_fr[j] ** 2)
    qk = qs_fr[-1]
    return -Fraction(1, 4) * s + Fraction(1, 4) * beta_fr * (1 - qk) ** 2


def cert_eval_F_upper(beta_fr, qs_fr, ms_fr, M_grid=2000, Y_int=7):
    beta_iv = frac_to_f64_iv(beta_fr)
    h_iv = frac_to_f64_iv(Fraction(1, M_grid))
    N = Y_int * M_grid
    idx = np.arange(N + 1, dtype=np.float64)
    ys_iv = (mul_dn(idx, h_iv[0]), mul_up(idx, h_iv[1]))

    psi_iv, _ = cert_terminal_at_qk(beta_iv, ys_iv[0], ys_iv[1])
    M2 = beta_iv[1]
    k = len(ms_fr)
    C_asym = Fraction(0)
    for j in range(k - 1, -1, -1):
        dt_iv = frac_to_f64_iv(qs_fr[j + 1] - qs_fr[j])
        m_iv = frac_to_f64_iv(ms_fr[j])
        c_lo, _ = frac_to_f64_iv(C_asym)
        psi_iv, M2, _, _, _, _ = cert_backward_psi_step(
            psi_iv, M2, ys_iv, h_iv, dt_iv, m_iv, need_mid_Din=False, C_asym_lo=c_lo, exact_bounds=True)
        C_asym += Fraction(1, 2) * ms_fr[j] * (qs_fr[j + 1] - qs_fr[j])

    C_int = _exact_parisi_const(beta_fr, qs_fr, ms_fr)
    return Fraction(float(psi_iv[0][0])) + C_int, Fraction(float(psi_iv[1][0])) + C_int


def _envelope_integral_bounds(ha_lo, ha_hi, hb_lo, hb_hi, ds_lo, ds_hi, L_lo, H_hi):
    assert 0.0 <= L_lo
    base_up = ssub_up(smul_up(hb_hi, ds_hi), smul_dn(0.5, smul_dn(L_lo, smul_dn(ds_lo, ds_lo))))
    base_lo = sadd_dn(smul_dn(ha_lo, ds_lo), smul_dn(0.5, smul_dn(L_lo, smul_dn(ds_lo, ds_lo))))
    int_hi = base_up
    int_lo = base_lo

    if math.isfinite(H_hi) and H_hi > L_lo:
        dH_hi = ssub_up(H_hi, L_lo)
        dH_lo = ssub_dn(H_hi, L_lo)
        if dH_lo > 0.0:
            num_tau_lo = ssub_dn(ssub_dn(hb_hi, ha_hi), smul_up(L_lo, ds_hi))
            num_tau_hi = ssub_up(ssub_up(hb_hi, ha_hi), smul_dn(L_lo, ds_lo))
            if num_tau_hi <= 0.0:
                alt_up = sadd_up(smul_up(ha_hi, ds_hi), smul_up(0.5, smul_up(H_hi, smul_up(ds_hi, ds_hi))))
                int_hi = min(int_hi, alt_up)
            elif num_tau_lo > 0.0:
                tau_lo = sdiv_dn(num_tau_lo, dH_hi)
                tau_hi = sdiv_up(num_tau_hi, dH_lo)
                if tau_hi <= ds_lo:
                    tri_lo = smul_dn(0.5, smul_dn(dH_lo, smul_dn(tau_lo, tau_lo)))
                    int_hi = min(int_hi, ssub_up(base_up, tri_lo))

            num_tp_lo = ssub_dn(ssub_dn(hb_lo, ha_lo), smul_up(L_lo, ds_hi))
            num_tp_hi = ssub_up(ssub_up(hb_lo, ha_lo), smul_dn(L_lo, ds_lo))
            if num_tp_lo >= smul_up(dH_hi, ds_hi):
                alt_lo = ssub_dn(smul_dn(hb_lo, ds_lo), smul_up(0.5, smul_up(H_hi, smul_up(ds_hi, ds_hi))))
                int_lo = max(int_lo, alt_lo)
            elif num_tp_lo > 0.0:
                tp_lo = sdiv_dn(num_tp_lo, dH_hi)
                tp_hi = sdiv_up(num_tp_hi, dH_lo)
                if tp_hi <= ds_lo:
                    tri_lo = smul_dn(0.5, smul_dn(dH_lo, smul_dn(tp_lo, tp_lo)))
                    int_lo = max(int_lo, sadd_dn(base_lo, tri_lo))

    int_lo = max(int_lo, smul_dn(ha_lo, ds_lo))
    int_hi = min(int_hi, smul_up(hb_hi, ds_hi))
    assert int_lo <= int_hi
    return int_lo, int_hi


def _max_int_h_minus_s_over_subinterval(sa_iv, sb_iv, ha_hi, hb_hi, L_lo, H_hi=math.inf):
    sa_lo, sa_hi = sa_iv
    sb_lo, sb_hi = sb_iv
    ds_lo = ssub_dn(sb_lo, sa_hi)
    ds_hi = ssub_up(sb_hi, sa_lo)

    def _max_linear(c0_hi, c1_hi):
        q_ds = smul_up(c0_hi, ds_hi) if c0_hi >= 0.0 else smul_up(c0_hi, ds_lo)
        if c1_hi >= 0.0:
            q_ds = sadd_up(q_ds, smul_up(0.5, smul_up(c1_hi, smul_up(ds_hi, ds_hi))))
        else:
            q_ds = sadd_up(q_ds, smul_up(0.5, smul_up(c1_hi, smul_dn(ds_lo, ds_lo))))
        best = max(0.0, q_ds)
        if c1_hi < 0.0 and c0_hi > 0.0:
            best = max(best, sdiv_up(smul_up(c0_hi, c0_hi), smul_dn(-2.0, c1_hi)))
        return best

    c0_r = ssub_up(ssub_up(hb_hi, smul_dn(L_lo, ds_lo)), sa_lo)
    c1_r = ssub_up(L_lo, 1.0)
    ans = _max_linear(c0_r, c1_r)

    if math.isfinite(H_hi):
        c0_l = ssub_up(ha_hi, sa_lo)
        c1_l = ssub_up(H_hi, 1.0)
        ans = min(ans, _max_linear(c0_l, c1_l))
    return ans


def cert_eval_F_two_sided(beta_fr, qs_fr, ms_fr, M_grid=2200, Y_int=7, n_sub_list=None, n_tail=4, fine_mult=3):
    t0 = time.perf_counter()
    beta_iv = frac_to_f64_iv(beta_fr)
    b_lo, b_hi = beta_iv
    h_iv = frac_to_f64_iv(Fraction(1, M_grid))
    h_lo, h_hi = h_iv
    h2_hi = smul_up(h_hi, h_hi)
    N = Y_int * M_grid
    idx = np.arange(N + 1, dtype=np.float64)
    ys_iv = (mul_dn(idx, h_lo), mul_up(idx, h_hi))
    k = len(ms_fr)
    assert n_sub_list is not None and len(n_sub_list) == k

    # A. Backward pass at breakpoints (exact_bounds=True for razor-sharp Psi(0,0))
    psi_bp = [None] * (k + 1)
    dpsi_bp = [None] * (k + 1)
    M2_bp = [0.0] * (k + 1)
    M3_bp = [0.0] * (k + 1)
    tau_bp = [None] * k
    rho_g_bp = [0.0] * k
    wh_bp = [None] * k
    log_Dm_bp = [None] * k
    psi_mid_bp = [None] * (k + 1)
    eps_psi_bp = [0.0] * (k + 1)
    m_ivs = [frac_to_f64_iv(m) for m in ms_fr]
    dq_ivs = [frac_to_f64_iv(qs_fr[j + 1] - qs_fr[j]) for j in range(k)]

    psi_bp[k], dpsi_bp[k] = cert_terminal_at_qk(beta_iv, ys_iv[0], ys_iv[1])
    M2_bp[k] = b_hi
    M3_bp[k] = smul_up(C_TANH_D2_UP, smul_up(b_hi, b_hi))
    psi_mid_bp[k] = 0.5 * (psi_bp[k][0] + psi_bp[k][1])
    eps_psi_bp[k] = float(np.max(np.maximum(sub_up(psi_bp[k][1], psi_mid_bp[k]), sub_up(psi_mid_bp[k], psi_bp[k][0]))))

    M_fine = M_grid * fine_mult
    h_fine_iv = frac_to_f64_iv(Fraction(1, M_fine))
    N_fine = Y_int * M_fine
    idx_f = np.arange(N_fine + 1, dtype=np.float64)
    ys_fine_iv = (mul_dn(idx_f, h_fine_iv[0]), mul_up(idx_f, h_fine_iv[1]))
    psi_k_fine, dpsi_k_fine = cert_terminal_at_qk(beta_iv, ys_fine_iv[0], ys_fine_iv[1])

    C_asym_bp = [Fraction(0)] * (k + 1)
    for j in range(k - 1, -1, -1):
        c_lo, _ = frac_to_f64_iv(C_asym_bp[j + 1])
        psi_bp[j], M2_bp[j], tau_pair, rho_g_bp[j], wh_bp[j], log_Dm_bp[j] = cert_backward_psi_step(
            psi_bp[j + 1], M2_bp[j + 1], ys_iv, h_iv, dq_ivs[j], m_ivs[j],
            need_mid_Din=True, C_asym_lo=c_lo, exact_bounds=True)
        tau_bp[j] = tau_pair[0]
        psi_mid_bp[j] = 0.5 * (psi_bp[j][0] + psi_bp[j][1])
        eps_psi_bp[j] = float(np.max(np.maximum(sub_up(psi_bp[j][1], psi_mid_bp[j]), sub_up(psi_mid_bp[j], psi_bp[j][0]))))

        if j == k - 1:
            _, M2_f, tau_pf, rho_gf, wh_f, log_Dm_f = cert_backward_psi_step(
                psi_k_fine, M2_bp[k], ys_fine_iv, h_fine_iv, dq_ivs[j], m_ivs[j],
                need_mid_Din=True, C_asym_lo=c_lo, exact_bounds=False)
            dpsi_f, M3_bp[j], _ = cert_backward_dpsi_step(
                psi_k_fine, dpsi_k_fine, M2_bp[k], M3_bp[k], M2_f, tau_pf, rho_gf,
                ys_fine_iv, h_fine_iv, dq_ivs[j], m_ivs[j], wh_f, log_Dm_f)
            dpsi_bp[j] = (dpsi_f[0][::fine_mult].copy(), dpsi_f[1][::fine_mult].copy())
        else:
            dpsi_bp[j], M3_bp[j], _ = cert_backward_dpsi_step(
                psi_bp[j + 1], dpsi_bp[j + 1], M2_bp[j + 1], M3_bp[j + 1], M2_bp[j],
                tau_pair, rho_g_bp[j], ys_iv, h_iv, dq_ivs[j], m_ivs[j], wh_bp[j], log_Dm_bp[j])
        C_asym_bp[j] = C_asym_bp[j + 1] + Fraction(1, 2) * ms_fr[j] * (qs_fr[j + 1] - qs_fr[j])

    C_int = _exact_parisi_const(beta_fr, qs_fr, ms_fr)
    P_lo_fr = Fraction(float(psi_bp[0][0][0])) + C_int
    P_hi_fr = Fraction(float(psi_bp[0][1][0])) + C_int

    # B. Forward pass at breakpoints + telescoping error vectors
    p_bp = [None] * (k + 1)
    p0 = np.zeros(N + 1); p0[0] = 1.0
    p_bp[0] = (p0, p0)
    p_mass_hi = [1.0] * (k + 1)
    tail_dot_bp = [0.0] * k

    for r in range(k):
        _, tail_dot_bp[r] = iv_dot_nonneg(p_bp[r][0], p_bp[r][1], tau_bp[r], tau_bp[r])
        p_bp[r + 1] = cert_forward_p_step(p_bp[r], psi_mid_bp[r + 1], log_Dm_bp[r], m_ivs[r], wh_bp[r])
        m_lo, m_hi = iv_dot_nonneg(p_bp[r + 1][0], p_bp[r + 1][1], np.ones(N + 1), np.ones(N + 1))
        assert m_lo <= 1.0 <= m_hi, f"Mass conservation failed at r={r+1}: [{m_lo}, {m_hi}]"
        p_mass_hi[r + 1] = m_hi

    def one_step_err(r, L_f, C_f):
        m_hi = m_ivs[r][1]
        _, emh_hi = iv_exp_scalar(0.0, smul_up(m_hi, h_hi))
        rho_f = sadd_up(smul_up(0.125, smul_up(h2_hi, C_f)),
                        smul_up(0.25, smul_up(h_hi, smul_up(ssub_up(emh_hi, 1.0), L_f))))
        eta_int = sadd_up(sadd_up(rho_f, smul_up(2.0, rho_g_bp[r])),
                          smul_up(0.5, smul_up(m_hi, eps_psi_bp[r + 1])))
        return sadd_up(tail_dot_bp[r], smul_up(p_mass_hi[r], eta_int))

    L_bp = [0.0] * k
    C_bp = [0.0] * k
    for q in range(k):
        dq_lo, dq_hi = dq_ivs[q]
        m_hi = m_ivs[q][1]
        _, sq_num = iv_sqrt_scalar(0.0, sadd_up(1.0, smul_up(m_hi, smul_up(dq_hi, M2_bp[q]))))
        sd_lo, _ = iv_sqrt_scalar(dq_lo, dq_hi)
        L_bp[q] = sdiv_up(sq_num, smul_dn(2.0, sd_lo))
        C_bp[q] = sadd_up(sdiv_up(1.0, dq_lo), smul_up(m_hi, M2_bp[q]))

    err_bp_full = [0.0] * k
    for r in range(k - 1):
        err_bp_full[r] = one_step_err(r, L_bp[r + 1], C_bp[r + 1])

    pref_err_full = [0.0] * (k + 1)
    for r in range(k - 1):
        pref_err_full[r + 1] = sadd_up(pref_err_full[r], err_bp_full[r])

    # C. Subgrid h(s) evaluation
    ts_seg, h_lo_seg, h_hi_seg, M2_seg = [], [], [], []

    def eval_h_at_bp(j_bp):
        d_lo, d_hi = dpsi_bp[j_bp]
        raw_lo, raw_hi = iv_dot_nonneg(p_bp[j_bp][0], p_bp[j_bp][1], mul_dn(d_lo, d_lo), mul_up(d_hi, d_hi))
        Lg = smul_up(2.0, M2_bp[j_bp])
        Cg = sadd_up(smul_up(2.0, smul_up(M2_bp[j_bp], M2_bp[j_bp])), smul_up(2.0, M3_bp[j_bp]))
        tot_e = sadd_up(pref_err_full[j_bp - 1], one_step_err(j_bp - 1, Lg, Cg))
        return max(0.0, ssub_dn(raw_lo, tot_e)), min(1.0, sadd_up(raw_hi, tot_e))

    h_bp_lo = [0.0] * (k + 1)
    h_bp_hi = [0.0] * (k + 1)
    for j_bp in range(1, k + 1):
        h_bp_lo[j_bp], h_bp_hi[j_bp] = eval_h_at_bp(j_bp)

    for j in range(k):
        ns = n_sub_list[j]
        dq_fr = qs_fr[j + 1] - qs_fr[j]
        ts_j = [qs_fr[j] + dq_fr * Fraction(r, ns) for r in range(ns + 1)]
        hlo_j = [0.0] * (ns + 1)
        hhi_j = [0.0] * (ns + 1)
        m2_j = [0.0] * (ns + 1)
        hlo_j[0], hhi_j[0] = h_bp_lo[j], h_bp_hi[j]
        hlo_j[ns], hhi_j[ns] = h_bp_lo[j + 1], h_bp_hi[j + 1]
        m2_j[0], m2_j[ns] = M2_bp[j], M2_bp[j + 1]

        m_iv = m_ivs[j]
        m_hi = m_iv[1]
        _, emh_hi = iv_exp_scalar(0.0, smul_up(m_hi, h_hi))
        c_jp1_lo, _ = frac_to_f64_iv(C_asym_bp[j + 1])

        for r in range(1, ns):
            s_fr = ts_j[r]
            df_iv = frac_to_f64_iv(s_fr - qs_fr[j])
            db_iv = frac_to_f64_iv(qs_fr[j + 1] - s_fr)

            if j == k - 1:
                psi_sf, M2_s, tau_pbf, rho_gbf, wh_bf, log_Dmbf = cert_backward_psi_step(
                    psi_k_fine, M2_bp[k], ys_fine_iv, h_fine_iv, db_iv, m_iv,
                    need_mid_Din=True, C_asym_lo=c_jp1_lo, exact_bounds=False)
                dpsi_sf, M3_s, _ = cert_backward_dpsi_step(
                    psi_k_fine, dpsi_k_fine, M2_bp[k], M3_bp[k], M2_s, tau_pbf, rho_gbf,
                    ys_fine_iv, h_fine_iv, db_iv, m_iv, wh_bf, log_Dmbf)
                psi_s = (psi_sf[0][::fine_mult].copy(), psi_sf[1][::fine_mult].copy())
                dpsi_s = (dpsi_sf[0][::fine_mult].copy(), dpsi_sf[1][::fine_mult].copy())
            else:
                psi_s, M2_s, tau_pb, rho_gb, wh_b, log_Dmb = cert_backward_psi_step(
                    psi_bp[j + 1], M2_bp[j + 1], ys_iv, h_iv, db_iv, m_iv,
                    need_mid_Din=True, C_asym_lo=c_jp1_lo, exact_bounds=False)
                dpsi_s, M3_s, _ = cert_backward_dpsi_step(
                    psi_bp[j + 1], dpsi_bp[j + 1], M2_bp[j + 1], M3_bp[j + 1], M2_s,
                    tau_pb, rho_gb, ys_iv, h_iv, db_iv, m_iv, wh_b, log_Dmb)
            m2_j[r] = M2_s

            psi_s_mid = 0.5 * (psi_s[0] + psi_s[1])
            eps_psi_s = float(np.max(np.maximum(sub_up(psi_s[1], psi_s_mid), sub_up(psi_s_mid, psi_s[0]))))

            log_Dmf, tau_f, rho_gf, wh_f = cert_interior_Din_and_tau(psi_s, M2_s, ys_iv, h_iv, df_iv, m_iv)
            p_s = cert_forward_p_step(p_bp[j], psi_s_mid, log_Dmf, m_iv, wh_f)
            raw_lo, raw_hi = iv_dot_nonneg(p_s[0], p_s[1], mul_dn(dpsi_s[0], dpsi_s[0]), mul_up(dpsi_s[1], dpsi_s[1]))

            Lg_s = smul_up(2.0, M2_s)
            Cg_s = sadd_up(smul_up(2.0, smul_up(M2_s, M2_s)), smul_up(2.0, M3_s))
            _, tail_dot_f = iv_dot_nonneg(p_bp[j][0], p_bp[j][1], tau_f, tau_f)
            rho_ff = sadd_up(smul_up(0.125, smul_up(h2_hi, Cg_s)),
                             smul_up(0.25, smul_up(h_hi, smul_up(ssub_up(emh_hi, 1.0), Lg_s))))
            eta_f = sadd_up(sadd_up(rho_ff, smul_up(2.0, rho_gf)), smul_up(0.5, smul_up(m_hi, eps_psi_s)))
            e_tot = sadd_up(tail_dot_f, smul_up(p_mass_hi[j], eta_f))

            if j >= 1:
                df_lo, df_hi = df_iv
                sd_f_lo, _ = iv_sqrt_scalar(df_lo, df_hi)
                _, sq_num = iv_sqrt_scalar(0.0, sadd_up(1.0, smul_up(m_hi, smul_up(df_hi, M2_bp[j]))))
                L_uj = min(sdiv_up(sq_num, smul_dn(2.0, sd_f_lo)), sadd_up(Lg_s, smul_up(0.5, m_hi)))
                C_uj = min(sadd_up(sdiv_up(1.0, df_lo), smul_up(m_hi, M2_bp[j])),
                           sadd_up(sadd_up(Cg_s, smul_up(2.0, smul_up(m_hi, Lg_s))),
                                   sadd_up(smul_up(0.25, smul_up(m_hi, M2_s)), smul_up(m_hi, m_hi))))
                e_tot = sadd_up(e_tot, one_step_err(j - 1, L_uj, C_uj))
            if j >= 2:
                e_tot = sadd_up(e_tot, pref_err_full[j - 1])

            hlo_j[r] = max(0.0, ssub_dn(raw_lo, e_tot))
            hhi_j[r] = min(1.0, sadd_up(raw_hi, e_tot))

        ts_seg.append(ts_j)
        h_lo_seg.append(hlo_j)
        h_hi_seg.append(hhi_j)
        M2_seg.append(m2_j)

    # D. Exact Ito log-monotonicity quadrature on [0, q_k]
    hp_r_arr, hp_l_arr, ekd_n_arr, ekd_p_arr, ds_iv_arr = [], [], [], [], []
    for j in range(k):
        ns = n_sub_list[j]
        m_hi = m_ivs[j][1]
        ds_fr = (qs_fr[j + 1] - qs_fr[j]) / ns
        ds_lo, ds_hi = frac_to_f64_iv(ds_fr)
        ds_iv_arr.append((ds_lo, ds_hi))
        hpr, hpl, en, ep = [], [], [], []
        for r in range(ns):
            M2_sub_ub = sadd_up(M2_seg[j][r + 1], m_hi)
            kappa_hi = smul_up(2.0, smul_up(m_hi, M2_sub_ub))
            kd_hi = smul_up(kappa_hi, ds_hi)
            ekd_neg_lo, _ = iv_exp_scalar(smul_dn(-1.0, kd_hi), 0.0)
            _, ekd_pos_hi = iv_exp_scalar(0.0, kd_hi)
            if kd_hi > 1e-12:
                ekd_pos_lo, ekd_pos_hi = iv_exp_scalar(kd_hi, kd_hi)
                hpr.append(sdiv_dn(sdiv_dn(kd_hi, ssub_up(ekd_pos_hi, 1.0)), ds_hi))
                hpl.append(sdiv_up(sdiv_up(smul_up(ekd_pos_hi, kd_hi), ssub_dn(ekd_pos_lo, 1.0)), ds_lo))
            else:
                hpr.append(sdiv_dn(ekd_neg_lo, ds_hi))
                hpl.append(sdiv_up(ekd_pos_hi, ds_lo))
            en.append(ekd_neg_lo)
            ep.append(ekd_pos_hi)
        hp_r_arr.append(hpr)
        hp_l_arr.append(hpl)
        ekd_n_arr.append(en)
        ekd_p_arr.append(ep)

    sub_I_lo, sub_I_hi, sub_drop, sub_m_iv = [], [], [], []
    for j in range(k):
        ns = n_sub_list[j]
        ds_lo, ds_hi = ds_iv_arr[j]
        for r in range(ns):
            if r >= 1:
                dh_prev_lo = max(0.0, ssub_dn(h_lo_seg[j][r], h_hi_seg[j][r - 1]))
                hp_sr_lo = smul_dn(hp_r_arr[j][r - 1], dh_prev_lo)
            elif j >= 1:
                pns = n_sub_list[j - 1]
                dh_prev_lo = max(0.0, ssub_dn(h_lo_seg[j - 1][pns], h_hi_seg[j - 1][pns - 1]))
                hp_sr_lo = smul_dn(hp_r_arr[j - 1][pns - 1], dh_prev_lo)
            else:
                hp_sr_lo = 0.0
            L_lo = max(0.0, smul_dn(ekd_n_arr[j][r], hp_sr_lo))

            if r + 2 <= ns:
                dh_next_hi = max(0.0, ssub_up(h_hi_seg[j][r + 2], h_lo_seg[j][r + 1]))
                H_hi = smul_up(ekd_p_arr[j][r], smul_up(hp_l_arr[j][r + 1], dh_next_hi))
            elif j + 1 < k:
                dh_next_hi = max(0.0, ssub_up(h_hi_seg[j + 1][1], h_lo_seg[j + 1][0]))
                H_hi = smul_up(ekd_p_arr[j][r], smul_up(hp_l_arr[j + 1][0], dh_next_hi))
            else:
                H_hi = math.inf

            ih_lo, ih_hi = _envelope_integral_bounds(
                h_lo_seg[j][r], h_hi_seg[j][r], h_lo_seg[j][r + 1], h_hi_seg[j][r + 1],
                ds_lo, ds_hi, L_lo, H_hi)
            is_lo, is_hi = frac_to_f64_iv(Fraction(1, 2) * (ts_seg[j][r + 1] ** 2 - ts_seg[j][r] ** 2))
            sub_I_lo.append(ssub_dn(ih_lo, is_hi))
            sub_I_hi.append(ssub_up(ih_hi, is_lo))
            sa_iv = frac_to_f64_iv(ts_seg[j][r])
            sb_iv = frac_to_f64_iv(ts_seg[j][r + 1])
            sub_drop.append(_max_int_h_minus_s_over_subinterval(sa_iv, sb_iv, h_hi_seg[j][r], h_hi_seg[j][r + 1], L_lo, H_hi))
            sub_m_iv.append(m_ivs[j])

    M_tot = len(sub_I_lo)
    pref_mI_hi = [0.0] * (M_tot + 1)
    for l in range(M_tot):
        m_lo, m_hi = sub_m_iv[l]
        term_hi = smul_up(m_hi, sub_I_hi[l]) if sub_I_hi[l] >= 0.0 else smul_up(m_lo, sub_I_hi[l])
        pref_mI_hi[l + 1] = sadd_up(pref_mI_hi[l], term_hi)

    suff_bmI_lo = [0.0] * (M_tot + 1)
    for l in range(M_tot - 1, -1, -1):
        m_lo, m_hi = sub_m_iv[l]
        bm_lo = max(0.0, ssub_dn(b_lo, m_hi))
        bm_hi = max(0.0, ssub_up(b_hi, m_lo))
        term_lo = smul_dn(bm_lo, sub_I_lo[l]) if sub_I_lo[l] >= 0.0 else smul_dn(bm_hi, sub_I_lo[l])
        suff_bmI_lo[l] = sadd_dn(suff_bmI_lo[l + 1], term_lo)

    min_Phi_inner_lo = math.inf
    for idx_t in range(M_tot + 1):
        phi_t_lo = ssub_dn(suff_bmI_lo[idx_t], pref_mI_hi[idx_t])
        min_Phi_inner_lo = min(min_Phi_inner_lo, phi_t_lo)
        if idx_t < M_tot:
            min_Phi_inner_lo = min(min_Phi_inner_lo, ssub_dn(phi_t_lo, smul_up(b_hi, sub_drop[idx_t])))

    # E. Rigorous tail bound on t in [q_k, 1]
    qk_fr = qs_fr[-1]
    dq_tail_fr = (1 - qk_fr) / n_tail
    h_tail_hi = [0.0] * (n_tail + 1)
    h_tail_hi[0] = h_bp_hi[k]
    g_k_lo = mul_dn(dpsi_bp[k][0], dpsi_bp[k][0])
    g_k_hi = mul_up(dpsi_bp[k][1], dpsi_bp[k][1])
    Lg_k = smul_up(C_TANH_D2_UP, b_hi)
    Cg_k = smul_up(2.0, smul_up(b_hi, b_hi))
    _, ebh_hi = iv_exp_scalar(0.0, smul_up(b_hi, h_hi))

    for r in range(1, n_tail + 1):
        delta_iv = frac_to_f64_iv(dq_tail_fr * r)
        log_Dmtf, tau_tf, rho_gtf, wh_tf = cert_interior_Din_and_tau(psi_bp[k], b_hi, ys_iv, h_iv, delta_iv, beta_iv)
        p_t = cert_forward_p_step(p_bp[k], psi_mid_bp[k], log_Dmtf, beta_iv, wh_tf)
        _, raw_hi = iv_dot_nonneg(p_t[0], p_t[1], g_k_lo, g_k_hi)

        _, tail_dot_tf = iv_dot_nonneg(p_bp[k][0], p_bp[k][1], tau_tf, tau_tf)
        rho_ftf = sadd_up(smul_up(0.125, smul_up(h2_hi, Cg_k)),
                          smul_up(0.25, smul_up(h_hi, smul_up(ssub_up(ebh_hi, 1.0), Lg_k))))
        eta_tf = sadd_up(sadd_up(rho_ftf, smul_up(2.0, rho_gtf)), smul_up(0.5, smul_up(b_hi, eps_psi_bp[k])))
        e_tf = sadd_up(tail_dot_tf, smul_up(p_mass_hi[k], eta_tf))

        L_uk = sadd_up(Lg_k, smul_up(0.5, b_hi))
        C_uk = sadd_up(sadd_up(Cg_k, smul_up(2.0, smul_up(b_hi, Lg_k))), smul_up(1.25, smul_up(b_hi, b_hi)))
        e_tot_t = sadd_up(sadd_up(e_tf, one_step_err(k - 1, L_uk, C_uk)), pref_err_full[k - 1])
        h_tail_hi[r] = min(1.0, sadd_up(raw_hi, e_tot_t))

    cum_tail_hi = 0.0
    max_tail_int_hi = 0.0
    for r in range(n_tail):
        sa_fr = qk_fr + dq_tail_fr * r
        sb_fr = qk_fr + dq_tail_fr * (r + 1)
        drop_r = _max_int_h_minus_s_over_subinterval(
            frac_to_f64_iv(sa_fr), frac_to_f64_iv(sb_fr), h_tail_hi[r], h_tail_hi[r + 1], 0.0)
        max_tail_int_hi = max(max_tail_int_hi, sadd_up(cum_tail_hi, drop_r))
        _, ds_hi = frac_to_f64_iv(dq_tail_fr)
        is_lo, _ = frac_to_f64_iv(Fraction(1, 2) * (sb_fr ** 2 - sa_fr ** 2))
        cum_tail_hi = sadd_up(cum_tail_hi, ssub_up(smul_up(h_tail_hi[r + 1], ds_hi), is_lo))
        max_tail_int_hi = max(max_tail_int_hi, cum_tail_hi)

    min_Phi_tail_lo = ssub_dn(-pref_mI_hi[M_tot], smul_up(b_hi, max_tail_int_hi))
    min_Phi_lo = min(min_Phi_inner_lo, min_Phi_tail_lo)
    F_lb_over_beta_fr = P_lo_fr + Fraction(1, 2) * Fraction(min_Phi_lo)

    elapsed = time.perf_counter() - t0
    print(f"F(20)/20 certified in [{float(F_lb_over_beta_fr):.9f}, {float(P_hi_fr):.9f}] "
          f"(elapsed={elapsed:.1f}s, minPhi_in={min_Phi_inner_lo:.3e}, minPhi_tail={min_Phi_tail_lo:.3e}, "
          f"pref_mI={pref_mI_hi[M_tot]:.3e}, max_tail_int={max_tail_int_hi:.3e})", flush=True)
    return F_lb_over_beta_fr, P_hi_fr


# =============================================================================
# 6. Runtime Self-Tests (Primitives + Exact Analytic RS + Dense Transpose)
# =============================================================================

def run_startup_self_tests():
    with decimal.localcontext() as ctx:
        ctx.prec = 55
        test_xs = np.array([-50.0, -10.5, -1.0, 0.0, 0.34, 1.0, 50.0, 200.0, 500.0])
        elo, ehi = iv_exp_point(test_xs)
        for x, lo, hi in zip(test_xs, elo, ehi):
            ex = decimal.Decimal(x).exp()
            assert decimal.Decimal(lo) <= ex <= decimal.Decimal(hi)

        test_ls = np.array([1e-50, 0.5, 0.707, 1.0, 1.414, 10.0, 1e100])
        llo, lhi = iv_log_point(test_ls)
        for x, lo, hi in zip(test_ls, llo, lhi):
            lx = decimal.Decimal(x).ln()
            assert decimal.Decimal(lo) <= lx <= decimal.Decimal(hi)

    # Exact RS closed-form test: m = beta => Psi(0, 0) = ln(2)/beta + 0.5*beta*dt, dPsi = tanh(beta*y)
    beta_iv = frac_to_f64_iv(Fraction(10, 1))
    h_iv = frac_to_f64_iv(Fraction(1, 200))
    N = 7 * 200
    ys_iv = (mul_dn(np.arange(N + 1, dtype=np.float64), h_iv[0]),
             mul_up(np.arange(N + 1, dtype=np.float64), h_iv[1]))
    psi_k, dpsi_k = cert_terminal_at_qk(beta_iv, ys_iv[0], ys_iv[1])
    dt_iv = frac_to_f64_iv(Fraction(1, 20))
    psi_0, M2_0, tau_p, rho_g, wh, log_Dm = cert_backward_psi_step(
        psi_k, 10.0, ys_iv, h_iv, dt_iv, beta_iv, need_mid_Din=True, C_asym_lo=0.0, exact_bounds=True)
    exact_0 = float(LN2_DLO) / 10.0 + 0.25
    assert psi_0[0][0] <= exact_0 <= psi_0[1][0]
    dpsi_0, _, _ = cert_backward_dpsi_step(
        psi_k, dpsi_k, 10.0, smul_up(C_TANH_D2_UP, 100.0), M2_0, tau_p, rho_g, ys_iv, h_iv, dt_iv, beta_iv, wh, log_Dm)
    for idx in [0, 10, 40, 200]:
        ex_d = math.tanh(10.0 * idx / 200.0)
        assert dpsi_0[0][idx] <= ex_d <= dpsi_0[1][idx]

    # Exact dense-matrix transpose & mass conservation test at N = 60
    N_s = 60
    h_s = frac_to_f64_iv(Fraction(1, 20))
    ys_s = (mul_dn(np.arange(N_s + 1, dtype=np.float64), h_s[0]),
            mul_up(np.arange(N_s + 1, dtype=np.float64), h_s[1]))
    m_s = frac_to_f64_iv(Fraction(2, 1))
    dt_s = frac_to_f64_iv(Fraction(1, 10))
    psi_ks, _ = cert_terminal_at_qk(frac_to_f64_iv(Fraction(5, 1)), ys_s[0], ys_s[1])
    _, _, _, _, wh_s, log_Dm_s = cert_backward_psi_step(
        psi_ks, 5.0, ys_s, h_s, dt_s, m_s, need_mid_Din=True, C_asym_lo=0.0, exact_bounds=True)
    (w_lo, w_hi), (wl_lo, wl_hi), W_s, _ = wh_s
    w_m = 0.5 * (w_lo + w_hi); wl_m = 0.5 * (wl_lo + wl_hi)
    psi_km = 0.5 * (psi_ks[0] + psi_ks[1])
    def eff_w(d):
        if d > W_s:
            return 0.0
        return wl_m[W_s] if d == W_s else w_m[d]
    A = np.zeros((N_s + 1, N_s + 1))
    for i in range(N_s + 1):
        for j in range(N_s + 1):
            if j == 0:
                wij = eff_w(i)
            elif j < N_s:
                wij = eff_w(abs(i - j)) + eff_w(i + j)
            else:
                wij = (wl_m[N_s - i] if N_s - i <= W_s else 0.0) + (wl_m[N_s + i] if N_s + i <= W_s else 0.0)
            A[i, j] = wij * math.exp(2.0 * psi_km[j])
        A[i, :] /= np.sum(A[i, :])
    p_init = np.zeros(N_s + 1); p_init[0] = 0.4; p_init[5] = 0.35; p_init[N_s] = 0.25
    p_ref = p_init @ A
    p_lo, p_hi = cert_forward_p_step((p_init, p_init), psi_km, log_Dm_s, m_s, wh_s)
    assert np.all(p_lo <= p_ref) and np.all(p_ref <= p_hi)


# =============================================================================
# 7. Exact Rational Step Measures & Main Certification Driver
# =============================================================================

# beta_1 = 10 (k = 10, upper bound on F(10))
QS_B10 = [Fraction(s) for s in [
    "0", "0.231402", "0.386484", "0.481706", "0.596612", "0.689619",
    "0.764054", "0.824243", "0.887813", "0.945533", "0.982441",
]]
MS_B10 = [Fraction(s) for s in [
    "0.160509", "0.422424", "0.546275", "0.708928", "0.892628",
    "1.085312", "1.298026", "1.586885", "2.166428", "3.444362",
]]

# beta_2 = 20 (k = 10, eps = 3.2e-4 shifted measure for two-sided F(20) lower bound)
QS_B20 = [Fraction(s) for s in [
    "0", "0.160226", "0.287684", "0.412404", "0.536071", "0.651298",
    "0.754501", "0.843491", "0.91701", "0.968832", "0.994513",
]]
MS_B20 = [Fraction(s) for s in [
    "0.134799", "0.291071", "0.447131", "0.612496", "0.797039",
    "1.020776", "1.318683", "1.781533", "2.677949", "5.002709",
]]

# beta_3 = 50 (k = 14, sharp upper bound on P_* <= F(50)/50)
QS_B50 = [Fraction(s) for s in [
    "0", "0.069377", "0.130438", "0.184343", "0.234693", "0.320053", "0.415506",
    "0.513273", "0.612729", "0.707671", "0.794467", "0.873287", "0.939099", "0.981637", "0.998765",
]]
MS_B50 = [Fraction(s) for s in [
    "0.046659", "0.135265", "0.210267", "0.265507", "0.351788", "0.470053", "0.596011",
    "0.743665", "0.922065", "1.149254", "1.471658", "2.033246", "3.249355", "7.03691",
]]


def _verify_measure(beta_fr, qs, ms):
    assert len(qs) == len(ms) + 1
    assert qs[0] == 0 and qs[-1] < 1
    for i in range(len(ms)):
        assert qs[i] < qs[i + 1]
    assert 0 < ms[0]
    for i in range(len(ms) - 1):
        assert ms[i] <= ms[i + 1]
    assert ms[-1] <= beta_fr


def _format_outward_decimal(lo_fr, hi_fr, digits=6):
    scale = 10 ** digits
    lo_int = (lo_fr.numerator * scale) // lo_fr.denominator
    hi_int = -((-hi_fr.numerator * scale) // hi_fr.denominator)
    lo_str = f"{lo_int // scale}.{lo_int % scale:0{digits}d}"
    hi_str = f"{hi_int // scale}.{hi_int % scale:0{digits}d}"
    assert Fraction(lo_str) <= lo_fr < hi_fr <= Fraction(hi_str)
    return lo_str, hi_str


def main():
    t_total = time.perf_counter()
    run_startup_self_tests()
    _verify_measure(Fraction(10), QS_B10, MS_B10)
    _verify_measure(Fraction(20), QS_B20, MS_B20)
    _verify_measure(Fraction(50), QS_B50, MS_B50)
    print(f"Startup self-tests PASSED ({time.perf_counter() - t_total:.2f}s).", flush=True)

    # 1. Certified upper bound F(10)/10 <= F10_hi
    _, F10_hi = cert_eval_F_upper(Fraction(10), QS_B10, MS_B10, M_grid=2000, Y_int=7)
    print(f"F(10)/10 <= {float(F10_hi):.9f} ({time.perf_counter() - t_total:.1f}s)", flush=True)

    # 2. Certified upper bound P_* <= F(50)/50 <= F50_hi
    _, F50_hi = cert_eval_F_upper(Fraction(50), QS_B50, MS_B50, M_grid=2500, Y_int=7)
    print(f"F(50)/50 <= {float(F50_hi):.9f} ({time.perf_counter() - t_total:.1f}s)", flush=True)

    # 3. Certified two-sided enclosure of F(20)/20 via Auffinger-Chen convexity
    n_sub_b20 = [8, 10, 12, 14, 14, 16, 16, 16, 18, 18]
    F20_lo, _ = cert_eval_F_two_sided(
        Fraction(20), QS_B20, MS_B20, M_grid=2200, Y_int=7, n_sub_list=n_sub_b20, n_tail=4, fine_mult=3)

    # 4. Exact rational two-temperature lower bound: P_* >= (20 * (F(20)/20) - 10 * (F(10)/10)) / (20 - 10)
    P_lo_fr = (Fraction(20) * F20_lo - Fraction(10) * F10_hi) / Fraction(10)
    P_hi_fr = F50_hi
    assert P_lo_fr < P_hi_fr

    lo_str, hi_str = _format_outward_decimal(P_lo_fr, P_hi_fr, digits=6)
    width = float(Fraction(hi_str) - Fraction(lo_str))
    print(f"Raw exact P_* in [{float(P_lo_fr):.9f}, {float(P_hi_fr):.9f}], "
          f"rounded [{lo_str}, {hi_str}] (width={width:.6f}, total={time.perf_counter()-t_total:.1f}s)", flush=True)
    print(json.dumps({"interval": [lo_str, hi_str]}))


if __name__ == "__main__":
    main()
