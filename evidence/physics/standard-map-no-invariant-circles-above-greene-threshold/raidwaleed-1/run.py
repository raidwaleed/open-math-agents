#!/usr/bin/env python3
"""
Certified converse-KAM upper bound on K* for the Chirikov-Taylor standard map:
  T_K(theta, p) = (theta + p' mod 2*pi, p'),   p' = p + K * sin(theta).

Result:
  Certifies that T_K has NO rotational invariant circle (RIC) for ANY
  K in [0.971650, 63/64]. Combined with MacKay & Percival (1985) (no RIC for
  K >= 63/64 = 0.984375) and Figueras, Haro & Luque (2017) (existence of the
  golden-mean RIC up to K = 0.9716), this proves:
    K* in [0.9716, 0.971650].

Method:
  1. Symmetry reduction to theta = pi, p in [0, pi]:
     By vertical 2*pi-periodicity in p and inversion symmetry I(theta, p) = (-theta, -p),
     T_K has an RIC iff an RIC passes through (pi, p_0) for some p_0 in [0, pi].
  2. Division-free time-reversal Birkhoff cone-crossing criterion:
     Under R(theta, p) = (-theta, p + K*sin(theta)), R o T_K = T_K^{-1} o R,
     R(pi, p_0) = (pi, p_0), and DR(pi, p_0) maps slope m to K - m. Thus if an RIC
     passes through (pi, p_0), either it or its R-image has a secant limit slope
     m_0 <= K/2 at (pi, p_0). Iterating v_0 = (1, K/2)^T under DT_K yields
     v_k = (delta_theta_k, delta_p_k)^T; if delta_theta_k <= 0 for some k >= 1,
     the Birkhoff cone is crossed and no RIC can pass through (pi, p_0).
  3. Exact binary64 dyadic golden-cantorus shear:
       p = p_tilde + c_0 * (K - k_ref),  c_0 = 2023400 / 2^24 = 0.12060403823852539,
     tracking the golden-mean cantorus ridge within +-2e-10 across [0.971650, 0.971695].
  4. Self-certified Machin-formula pi and 32768-entry pre-split double-double
     sin/cos lookup table built via 130-bit fixed-point orthogonal rotation
     recurrence (zero libm trig, zero mpmath, runtime-checked unitarity and accuracy).
  5. Three-stage certified enclosure with exact Fraction total-area conservation:
     - Stage 1 (outer strips): f64 TM1 + 2D Lohner QR remainders.
     - Stage 2 (K >= 0.9722 and golden shoulders): f64 TM2-BFS + 2D Lohner QR.
     - Stage 3 (golden core [k_start, 0.9722] x [pt_c - 2e-5, pt_c + 2e-5]):
       double-double center + float64 TM5 (orbit, 20 coeffs) / TM4 (tangent, 14 coeffs)
       with Degree-2 Polynomial-Frame Remainder Enclosure:
         R_k(eps) in (q_k + s_1*e_1 + s_2*e_2 + s_3*e_1^2 + s_4*e_1*e_2 + s_5*e_2^2)*[-r_1, r_1]
                     + q_k^perp * [-r_2, r_2],
       which eliminates O(d_1*r_1) and O(d_1^2*r_1) transverse wrapping injection
       into r_2 over > 40,000 iterates.

Output:
  Prints {"interval": ["0.9716", "0.971650"]} on the last line of stdout.
"""

from fractions import Fraction
import json
import math
import sys
import time
import numpy as np


def check(cond, msg):
    """Runtime-enforced invariant check (cannot be stripped by python -O)."""
    if not cond:
        raise RuntimeError(f"Certification check failed: {msg}")


# IEEE-754 binary64 unit roundoff u = 2^-53
U_ROUNDOFF = 2.0**-53
# Outward-rounding multipliers (Higham gamma_24 < 2^-48 << 2^-45)
UP_MUL = 1.0 + 2.0**-45
DOWN_MUL = 1.0 - 2.0**-47
SUBNORM_PAD = 1e-290
SPLIT = 134217729.0  # 2**27 + 1 (exact Dekker split constant)

INV6_FL = 1.0 / 6.0
INV24_FL = 1.0 / 24.0
INV120_FL = 1.0 / 120.0
INV6_UP = float(np.nextafter(1.0 / 6.0, np.inf))
INV24_UP = float(np.nextafter(1.0 / 24.0, np.inf))
INV120_UP = float(np.nextafter(1.0 / 120.0, np.inf))
INV720_UP = float(np.nextafter(1.0 / 720.0, np.inf))
check(Fraction(INV6_UP) > Fraction(1, 6), "INV6_UP")
check(Fraction(INV24_UP) > Fraction(1, 24), "INV24_UP")
check(Fraction(INV120_UP) > Fraction(1, 120), "INV120_UP")
check(Fraction(INV720_UP) > Fraction(1, 720), "INV720_UP")

# Exact binary64 dyadic shear slope c_0 = 2023400 / 2^24 = 0.12060403823852539
C_SHEAR_NUM = 2023400
C_SHEAR_DEN = 1 << 24
C_SHEAR = C_SHEAR_NUM / C_SHEAR_DEN
check(Fraction(C_SHEAR) == Fraction(C_SHEAR_NUM, C_SHEAR_DEN), "C_SHEAR exact dyadic")


def split_val(a):
    c = SPLIT * a
    ah = c - (c - a)
    return ah, a - ah


def two_sum(a, b):
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def two_prod_ps(a, ah, al, b, bh, bl):
    p = a * b
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def dd_add(ah, al, bh, bl):
    sh, sl = two_sum(ah, bh)
    return two_sum(sh, sl + (al + bl))


def dd_sub(ah, al, bh, bl):
    sh, sl = two_sum(ah, -bh)
    return two_sum(sh, sl + (al - bl))


def dd_mul_ps(a, ah, al, a_lo, b, bh, bl, b_lo):
    p, pe = two_prod_ps(a, ah, al, b, bh, bl)
    return two_sum(p, pe + (a * b_lo + a_lo * b))


def build_pi_and_trig_table():
    """
    Certify pi in exact fractions.Fraction via Machin's formula (width < 1e-40)
    and construct a 32768-entry double-double sin/cos lookup table using a
    130-bit fixed-point orthogonal rotation recurrence (zero libm trig).
    """
    def atan_bounds(inv_x, pairs):
        x = Fraction(1, inv_x)
        x2 = x * x
        term = x
        s = Fraction(0)
        for j in range(2 * pairs):
            s = s + term / (2 * j + 1) if j % 2 == 0 else s - term / (2 * j + 1)
            term *= x2
        lo = s
        hi = s + term / (4 * pairs + 1)
        check(lo < hi, "atan_bounds")
        return lo, hi

    a5_lo, a5_hi = atan_bounds(5, 28)
    a239_lo, a239_hi = atan_bounds(239, 10)
    pi_lo_rat = 4 * (4 * a5_lo - a239_hi)
    pi_hi_rat = 4 * (4 * a5_hi - a239_lo)
    check(pi_lo_rat < pi_hi_rat, "pi bracket order")
    check(pi_hi_rat - pi_lo_rat < Fraction(1, 10**40), "pi bracket width")

    def to_dd_checked(r_lo, r_hi, err_pow):
        hi = float(r_lo)
        lo = float(r_lo - Fraction(hi))
        err = max(abs(Fraction(hi) + Fraction(lo) - r_lo),
                  abs(Fraction(hi) + Fraction(lo) - r_hi))
        check(err < Fraction(1, 2**err_pow), f"to_dd_checked 2^-{err_pow}")
        return hi, lo

    pi_hi, pi_lo = to_dd_checked(pi_lo_rat, pi_hi_rat, 103)
    tpi_hi, tpi_lo = to_dd_checked(pi_lo_rat * 2, pi_hi_rat * 2, 102)
    check(max(abs(Fraction(pi_hi) - pi_lo_rat), abs(Fraction(pi_hi) - pi_hi_rat)) < Fraction(1, 2**51), "pi_hi")
    check(max(abs(Fraction(tpi_hi) - 2 * pi_lo_rat), abs(Fraction(tpi_hi) - 2 * pi_hi_rat)) < Fraction(1, 2**50), "tpi_hi")

    SHIFT = 130
    ONE = 1 << SHIFT
    N = 32768
    NQ = N // 4
    h_lo_r = pi_lo_rat / (N // 2)
    h_hi_r = pi_hi_rat / (N // 2)
    h_int = int((h_lo_r * ONE).numerator // (h_lo_r * ONE).denominator)
    check(abs(Fraction(h_int, ONE) - h_lo_r) < Fraction(1, 2**128), "h_int lo")
    check(abs(Fraction(h_int, ONE) - h_hi_r) < Fraction(1, 2**128), "h_int hi")

    def fp_mul(a, b):
        return (a * b) >> SHIFT

    h2 = fp_mul(h_int, h_int)
    sh = h_int; term = h_int
    for j in range(1, 6):
        term = fp_mul(term, h2) // ((2 * j) * (2 * j + 1))
        sh = sh - term if (j % 2 == 1) else sh + term
    ch = ONE; term = ONE
    for j in range(1, 6):
        term = fp_mul(term, h2) // ((2 * j - 1) * (2 * j))
        ch = ch - term if (j % 2 == 1) else ch + term

    s_q = [0] * (NQ + 1); c_q = [0] * (NQ + 1)
    s_q[0] = 0; c_q[0] = ONE
    sk, ck = 0, ONE
    for k in range(1, NQ + 1):
        sk, ck = fp_mul(sk, ch) + fp_mul(ck, sh), fp_mul(ck, ch) - fp_mul(sk, sh)
        s_q[k] = sk; c_q[k] = ck
    check(abs(s_q[NQ] - ONE) < (1 << (SHIFT - 112)), "s_q[NQ] closure")
    check(abs(c_q[NQ]) < (1 << (SHIFT - 112)), "c_q[NQ] closure")

    inv_one = 2.0**-SHIFT
    ah_arr = np.empty(N + 1); al_arr = np.empty(N + 1)
    sh_arr = np.empty(N + 1); sl_arr = np.empty(N + 1)
    ch_arr = np.empty(N + 1); cl_arr = np.empty(N + 1)

    def int_to_dd(val_int):
        hi = float(val_int) * inv_one
        hi_num, hi_den = hi.as_integer_ratio()
        rem_int = val_int - (hi_num << SHIFT) // hi_den
        lo = float(rem_int) * inv_one
        return hi, lo

    for k in range(N + 1):
        ah_arr[k], al_arr[k] = int_to_dd(k * h_int)
        quad = (k // NQ) & 3; rem = k % NQ
        if quad == 0: sv, cv = s_q[rem], c_q[rem]
        elif quad == 1: sv, cv = c_q[rem], -s_q[rem]
        elif quad == 2: sv, cv = -s_q[rem], -c_q[rem]
        else: sv, cv = -c_q[rem], s_q[rem]
        sh_arr[k], sl_arr[k] = int_to_dd(sv)
        ch_arr[k], cl_arr[k] = int_to_dd(cv)

    # Verify table unitarity sin^2 + cos^2 == 1 to < 1e-29 across all 32769 entries
    s2h, s2l = dd_mul_ps(sh_arr, *split_val(sh_arr), sl_arr, sh_arr, *split_val(sh_arr), sl_arr)
    c2h, c2l = dd_mul_ps(ch_arr, *split_val(ch_arr), cl_arr, ch_arr, *split_val(ch_arr), cl_arr)
    u_h, u_l = dd_add(s2h, s2l, c2h, c2l)
    check(bool(np.all(np.abs((u_h - 1.0) + u_l) < 1e-29)), "trig table unitarity")

    sh_hi, sh_lo = split_val(sh_arr)
    ch_hi, ch_lo = split_val(ch_arr)
    inv_h = float(Fraction(N) / (2 * pi_lo_rat))
    return (pi_lo_rat, pi_hi_rat, pi_hi, pi_lo, tpi_hi, tpi_lo, inv_h,
            ah_arr, al_arr, sh_arr, sl_arr, ch_arr, cl_arr,
            sh_hi, sh_lo, ch_hi, ch_lo)


(PI_LO_RAT, PI_HI_RAT, PI_HI, PI_LO, TPI_HI, TPI_LO, INV_H,
 TAB_AH, TAB_AL, TAB_SH, TAB_SL, TAB_CH, TAB_CL,
 TAB_SH_H, TAB_SH_L, TAB_CH_H, TAB_CH_L) = build_pi_and_trig_table()

TRIG_F64_ERR = 2e-15
# Rigorous DD trig bound on |rh| <= 1.2e-4, |rl| <= 1e-19:
#   table err < 2e-31, |rh^2 * rl|/2 < 7.2e-28, Lagrange r^7/7! < 7e-32,
#   Horner & DD sum rounding < 5e-29 -> total < 1e-27.
TRIG_DD_ERR = 1e-27


def trig_center_f64(t0):
    idx = np.rint(t0 * INV_H).astype(np.int64)
    if np.any((idx < 0) | (idx > 32768)):
        raise RuntimeError("trig_center_f64 index out of certified range.")
    r = t0 - TAB_AH[idx]
    if np.any(np.abs(r) > 0.00012):
        raise RuntimeError("trig_center_f64 reduced angle out of certified range.")
    r2 = r * r
    sr = r * (1.0 - INV6_FL * r2)
    omc = 0.5 * r2
    sah = TAB_SH[idx]; cah = TAB_CH[idx]
    return sah + (cah * sr - sah * omc), cah - (sah * sr + cah * omc)


def trig_center_dd(th, tl):
    idx = np.rint(th * INV_H).astype(np.int64)
    if np.any((idx < 0) | (idx > 32768)):
        raise RuntimeError("trig_center_dd index out of certified range.")
    ah = TAB_AH[idx]; al = TAB_AL[idx]
    sah = TAB_SH[idx]; sal = TAB_SL[idx]
    cah = TAB_CH[idx]; cal = TAB_CL[idx]
    sah_h = TAB_SH_H[idx]; sah_l = TAB_SH_L[idx]
    cah_h = TAB_CH_H[idx]; cah_l = TAB_CH_L[idx]

    rh, rl = dd_sub(th, tl, ah, al)
    if np.any((np.abs(rh) > 0.00012) | (np.abs(rl) > 1e-19)):
        raise RuntimeError("trig_center_dd reduced angle out of certified range.")

    rh_h, rh_l = split_val(rh)
    r2h, r2l = two_prod_ps(rh, rh_h, rh_l, rh, rh_h, rh_l)
    r2l = r2l + 2.0 * rh * rl

    sr_h = rh
    sr_l = rl + rh * r2h * (-INV6_FL + r2h * INV120_FL)
    omc_h = 0.5 * r2h
    omc_l = 0.5 * r2l + r2h * r2h * (-INV24_FL + r2h * (1.0 / 720.0))
    omc_hh, omc_hl = split_val(omc_h)

    t1h, t1l = two_prod_ps(cah, cah_h, cah_l, sr_h, rh_h, rh_l); t1l = t1l + cah * sr_l + cal * sr_h
    t2h, t2l = two_prod_ps(sah, sah_h, sah_l, omc_h, omc_hh, omc_hl); t2l = t2l + sah * omc_l + sal * omc_h
    ds_h, ds_l = dd_sub(t1h, t1l, t2h, t2l)
    sh, sl = dd_add(sah, sal, ds_h, ds_l)

    t3h, t3l = two_prod_ps(sah, sah_h, sah_l, sr_h, rh_h, rh_l); t3l = t3l + sah * sr_l + sal * sr_h
    t4h, t4l = two_prod_ps(cah, cah_h, cah_l, omc_h, omc_hh, omc_hl); t4l = t4l + cah * omc_l + cal * omc_h
    dc_h, dc_l = dd_add(t3h, t3l, t4h, t4l)
    ch, cl = dd_sub(cah, cal, dc_h, dc_l)
    return sh, sl, ch, cl


def verify_trig_startup():
    pts = np.array([0.0, 9.5e-5, 0.3, 1.2, 2.5, PI_HI, 4.7, 6.283])
    sh_, sl_, ch_, cl_ = trig_center_dd(pts, np.zeros_like(pts))
    s64, c64 = trig_center_f64(pts)
    for i, x in enumerate(pts):
        xr = Fraction(float(x))
        s_r = Fraction(0); c_r = Fraction(0)
        po = xr; pe = Fraction(1); x2 = xr * xr
        for j in range(45):
            sg = 1 if j % 2 == 0 else -1
            s_r += sg * po / math.factorial(2 * j + 1)
            c_r += sg * pe / math.factorial(2 * j)
            po *= x2; pe *= x2
        es_dd = abs(Fraction(float(sh_[i])) + Fraction(float(sl_[i])) - s_r)
        ec_dd = abs(Fraction(float(ch_[i])) + Fraction(float(cl_[i])) - c_r)
        es_64 = abs(Fraction(float(s64[i])) - s_r)
        ec_64 = abs(Fraction(float(c64[i])) - c_r)
        check(es_dd < Fraction(1, 10**27) and ec_dd < Fraction(1, 10**27), f"trig_dd verify idx={i}")
        check(es_64 < Fraction(2, 10**15) and ec_64 < Fraction(2, 10**15), f"trig_f64 verify idx={i}")


def exact_rect_area(kl, kh, pl, ph):
    """Exact rational sum of rectangle areas for zero-gap coverage verification."""
    area = Fraction(0)
    for a, b, c, d in zip(kl.tolist(), kh.tolist(), pl.tolist(), ph.tolist()):
        check(b > a and d > c, "non-degenerate box")
        area += (Fraction(b) - Fraction(a)) * (Fraction(d) - Fraction(c))
    return area


def certify_tm1_region(k_min_fl, k_max_fl, pt_lo_fl, pt_hi_fl, k_ref, c0=C_SHEAR, init_k=4, init_p=1024, max_iter=500):
    t_start = time.time()
    k_edges = np.linspace(k_min_fl, k_max_fl, init_k + 1); k_edges[0], k_edges[-1] = k_min_fl, k_max_fl
    p_edges = np.linspace(pt_lo_fl, pt_hi_fl, init_p + 1); p_edges[0], p_edges[-1] = pt_lo_fl, pt_hi_fl
    check(bool(np.all(k_edges[1:] > k_edges[:-1])) and bool(np.all(p_edges[1:] > p_edges[:-1])), "TM1 edges")

    stack = [(np.repeat(k_edges[:-1], init_p), np.repeat(k_edges[1:], init_p),
              np.tile(p_edges[:-1], init_k), np.tile(p_edges[1:], init_k), 0)]
    total_boxes = 0; max_depth = 0; max_k_used = 0

    while stack:
        kl, kh, pl, ph, depth = stack.pop()
        n = len(kl)
        if n == 0: continue
        if depth > max_depth: max_depth = depth
        total_boxes += n
        k0 = 0.5*(kl + kh); dk = np.nextafter(np.maximum(k0 - kl, kh - k0), np.inf)
        pt0 = 0.5*(pl + ph); dpt = np.nextafter(np.maximum(pt0 - pl, ph - pt0), np.inf)
        p0 = pt0 + c0*(k0 - k_ref); pk = c0*dk; pp = dpt.copy()
        t0 = np.full(n, PI_HI); tk = np.zeros(n); tp = np.zeros(n)
        q1 = np.ones(n); q2 = np.zeros(n); r1 = np.full(n, 2.0**-50)
        r2 = 8.0*U_ROUNDOFF*(np.abs(pt0)+abs(c0)*(np.abs(k0)+abs(k_ref)+dk)) + 2.0**-50
        vt0 = np.ones(n); vtk = np.zeros(n); vtp = np.zeros(n)
        vp0 = 0.5*k0; vpk = 0.5*dk; vpp = np.zeros(n)
        vq1 = np.ones(n); vq2 = np.zeros(n); vr1 = np.full(n, 2.0**-52); vr2 = np.full(n, 2.0**-52)
        max_tk = np.zeros(n); max_tp = np.zeros(n); cur_idx = np.arange(n); undec = []

        for step in range(max_iter):
            s0, c0_t = trig_center_f64(t0)
            tr = (np.abs(q1)*r1 + np.abs(q2)*r2)*UP_MUL + SUBNORM_PAD
            rad_t = (np.abs(tk)+np.abs(tp)+tr)*UP_MUL + SUBNORM_PAD
            q_sc = (TRIG_F64_ERR*(1.0+rad_t) + 0.5*rad_t*rad_t)*UP_MUL + SUBNORM_PAD
            kc0 = k0*c0_t; ks0 = k0*s0; kck = c0_t*dk - ks0*tk; kcp = -ks0*tp
            kc_fl_err = 16.0*U_ROUNDOFF*(np.abs(kc0)+np.abs(c0_t)*dk+np.abs(ks0)*(np.abs(tk)+np.abs(tp))) + SUBNORM_PAD
            kcr = (np.abs(ks0)*tr + np.abs(k0)*q_sc + dk*(np.abs(s0)*rad_t + q_sc) + kc_fl_err)*UP_MUL + SUBNORM_PAD
            vtr = (np.abs(vq1)*vr1 + np.abs(vq2)*vr2)*UP_MUL + SUBNORM_PAD
            rad_vt = (np.abs(vtk)+np.abs(vtp)+vtr)*UP_MUL + SUBNORM_PAD
            rad_kc = (np.abs(kck)+np.abs(kcp)+kcr)*UP_MUL + SUBNORM_PAD
            vp0_n = vp0+kc0*vt0; vpk_n = vpk+kc0*vtk+vt0*kck; vpp_n = vpp+kc0*vtp+vt0*kcp
            vt0_n = vt0+vp0_n; vtk_n = vtk+vpk_n; vtp_n = vtp+vpp_n
            vp_fl_err = 16.0*U_ROUNDOFF*(np.abs(vp0)+np.abs(kc0*vt0)+np.abs(vpk)+np.abs(kc0*vtk)+np.abs(vt0*kck)+np.abs(vpp)+np.abs(kc0*vtp)+np.abs(vt0*kcp)) + SUBNORM_PAD
            vt_fl_err = 4.0*U_ROUNDOFF*(np.abs(vt0)+np.abs(vp0_n)+np.abs(vtk)+np.abs(vpk_n)+np.abs(vtp)+np.abs(vpp_n)) + SUBNORM_PAD
            q_vp = (np.abs(vt0)*kcr + rad_kc*rad_vt + vp_fl_err)*UP_MUL + SUBNORM_PAD
            q_vt = vt_fl_err*UP_MUL + SUBNORM_PAD
            one_p_kc = 1.0+kc0
            u1x=(one_p_kc*vq1+vq2)*vr1; u1y=(kc0*vq1+vq2)*vr1; u2x=(-one_p_kc*vq2+vq1)*vr2; u2y=(-kc0*vq2+vq1)*vr2
            dt_v_err=24.0*U_ROUNDOFF*(np.abs(one_p_kc)+1.0)*(vr1+vr2)+SUBNORM_PAD
            dot_v_err=4.0*U_ROUNDOFF*(np.abs(u1x)+np.abs(u1y)+np.abs(u2x)+np.abs(u2y))+SUBNORM_PAD
            n1_sq=u1x*u1x+u1y*u1y; n2_sq=u2x*u2x+u2y*u2y; use1=(n1_sq>=n2_sq)&(n1_sq>0.0); use2=(~use1)&(n2_sq>0.0)
            ux=np.where(use1,u1x,np.where(use2,u2x,one_p_kc)); uy=np.where(use1,u1y,np.where(use2,u2y,kc0))
            inv_n=1.0/np.sqrt(ux*ux+uy*uy); nq1=ux*inv_n; nq2=uy*inv_n; sv_lo=(nq1*nq1+nq2*nq2)*DOWN_MUL; nq_l1=np.abs(nq1)+np.abs(nq2)
            vr1=((np.abs(nq1*u1x+nq2*u1y)+np.abs(nq1*u2x+nq2*u2y)+np.abs(nq1+nq2)*q_vp+np.abs(nq1)*q_vt+nq_l1*(dt_v_err+dot_v_err))/sv_lo)*UP_MUL+SUBNORM_PAD
            vr2=((np.abs(-nq2*u1x+nq1*u1y)+np.abs(-nq2*u2x+nq1*u2y)+np.abs(-nq2+nq1)*q_vp+np.abs(nq2)*q_vt+nq_l1*(dt_v_err+dot_v_err))/sv_lo)*UP_MUL+SUBNORM_PAD
            vq1,vq2=nq1,nq2; vt0,vtk,vtp=vt0_n,vtk_n,vtp_n; vp0,vpk,vpp=vp0_n,vpk_n,vpp_n
            vtr_n=(np.abs(vq1)*vr1+np.abs(vq2)*vr2)*UP_MUL+SUBNORM_PAD; rad_vt_n=(np.abs(vtk)+np.abs(vtp)+vtr_n)*UP_MUL+SUBNORM_PAD
            vt_hi=np.nextafter(vt0+rad_vt_n, np.inf)
            bad_v=(~np.isfinite(vt_hi))|(~np.isfinite(sv_lo))|(sv_lo<=0.5)
            killed=(~bad_v)&(vt_hi<=0.0); indet=(~killed)&(bad_v|(rad_t>0.25)|(vtr_n>1e6))
            if bool(np.any(killed)) and (step+1)>max_k_used: max_k_used=step+1
            if bool(np.any(indet)): undec.append((cur_idx[indet], max_tk[indet], max_tp[indet]))
            if bool(np.any(killed)) or bool(np.any(indet)):
                keep=(~killed)&(~indet)
                if not np.any(keep): break
                cur_idx=cur_idx[keep]; k0,dk=k0[keep],dk[keep]; p0,pk,pp=p0[keep],pk[keep],pp[keep]; t0,tk,tp=t0[keep],tk[keep],tp[keep]
                q1,q2,r1,r2=q1[keep],q2[keep],r1[keep],r2[keep]; vt0,vtk,vtp=vt0[keep],vtk[keep],vtp[keep]; vp0,vpk,vpp=vp0[keep],vpk[keep],vpp[keep]
                vq1,vq2,vr1,vr2=vq1[keep],vq2[keep],vr1[keep],vr2[keep]; s0,c0_t,kc0=s0[keep],c0_t[keep],kc0[keep]
                rad_t,q_sc=rad_t[keep],q_sc[keep]; max_tk,max_tp=max_tk[keep],max_tp[keep]
            big=np.maximum(np.abs(vt0),np.abs(vp0))>1e6
            if np.any(big):
                inv_s=np.where(big,2.0**-20,1.0); vt0*=inv_s;vtk*=inv_s;vtp*=inv_s;vp0*=inv_s;vpk*=inv_s;vpp*=inv_s;vr1*=inv_s;vr2*=inv_s
            p0_n=p0+k0*s0; pk_n=pk+s0*dk+kc0*tk; pp_n=pp+kc0*tp
            t0_raw=t0+p0_n; tk_n=tk+pk_n; tp_n=tp+pp_n
            q_wrap=np.floor(t0_raw/TPI_HI); t0_n=t0_raw-q_wrap*TPI_HI
            neg_w=t0_n<0.0
            if np.any(neg_w): t0_n=np.where(neg_w, t0_n+TPI_HI, t0_n)
            pos_w=t0_n>TPI_HI
            if np.any(pos_w): t0_n=np.where(pos_w, t0_n-TPI_HI, t0_n)
            p_fl_err=16.0*U_ROUNDOFF*(np.abs(p0)+np.abs(k0*s0)+np.abs(pk)+np.abs(s0*dk)+np.abs(kc0*tk)+np.abs(pp)+np.abs(kc0*tp))+SUBNORM_PAD
            t_fl_err=4.0*U_ROUNDOFF*(np.abs(t0)+np.abs(p0_n)+np.abs(tk)+np.abs(pk_n)+np.abs(tp)+np.abs(pp_n)+np.abs(t0_raw))+(np.abs(q_wrap)+2.0)*2.0**-48+SUBNORM_PAD
            q_p=(np.abs(k0)*q_sc+dk*(np.abs(c0_t)*rad_t+q_sc)+p_fl_err)*UP_MUL+SUBNORM_PAD; q_t=t_fl_err*UP_MUL+SUBNORM_PAD
            one_p_kc=1.0+kc0; w1x=(one_p_kc*q1+q2)*r1; w1y=(kc0*q1+q2)*r1; w2x=(-one_p_kc*q2+q1)*r2; w2y=(-kc0*q2+q1)*r2
            dt_o_err=24.0*U_ROUNDOFF*(np.abs(one_p_kc)+1.0)*(r1+r2)+SUBNORM_PAD; dot_o_err=4.0*U_ROUNDOFF*(np.abs(w1x)+np.abs(w1y)+np.abs(w2x)+np.abs(w2y))+SUBNORM_PAD
            m1_sq=w1x*w1x+w1y*w1y; m2_sq=w2x*w2x+w2y*w2y; u1=(m1_sq>=m2_sq)&(m1_sq>0.0); u2=(~u1)&(m2_sq>0.0)
            wx=np.where(u1,w1x,np.where(u2,w2x,one_p_kc)); wy=np.where(u1,w1y,np.where(u2,w2y,kc0))
            inv_m=1.0/np.sqrt(wx*wx+wy*wy); mq1=wx*inv_m; mq2=wy*inv_m; so_lo=(mq1*mq1+mq2*mq2)*DOWN_MUL
            if np.any(~np.isfinite(so_lo)) or np.any(so_lo<=0.5): undec.append((cur_idx, max_tk, max_tp)); break
            mq_l1=np.abs(mq1)+np.abs(mq2)
            r1=((np.abs(mq1*w1x+mq2*w1y)+np.abs(mq1*w2x+mq2*w2y)+np.abs(mq1+mq2)*q_p+np.abs(mq1)*q_t+mq_l1*(dt_o_err+dot_o_err))/so_lo)*UP_MUL+SUBNORM_PAD
            r2=((np.abs(-mq2*w1x+mq1*w1y)+np.abs(-mq2*w2x+mq1*w2y)+np.abs(-mq2+mq1)*q_p+np.abs(mq2)*q_t+mq_l1*(dt_o_err+dot_o_err))/so_lo)*UP_MUL+SUBNORM_PAD
            q1,q2=mq1,mq2; p0,pk,pp=p0_n,pk_n,pp_n; t0,tk,tp=t0_n,tk_n,tp_n
            max_tk=np.maximum(max_tk, np.abs(tk)); max_tp=np.maximum(max_tp, np.abs(tp))
        else:
            undec.append((cur_idx, max_tk, max_tp))

        if not undec: continue
        rem=np.concatenate([x[0] for x in undec]); sk=np.concatenate([x[1] for x in undec]); sp=np.concatenate([x[2] for x in undec])
        rkl,rkh,rpl,rph=kl[rem],kh[rem],pl[rem],ph[rem]
        split_k=np.where((sk==0.0)&(sp==0.0), (rkh-rkl)>=(rph-rpl), sk>=sp)
        c_kl,c_kh,c_pl,c_ph=[],[],[],[]
        if np.any(split_k):
            km=0.5*(rkl[split_k]+rkh[split_k])
            if np.any((km<=rkl[split_k])|(km>=rkh[split_k])): raise RuntimeError("K underflow")
            c_kl.extend([rkl[split_k],km]); c_kh.extend([km,rkh[split_k]]); c_pl.extend([rpl[split_k],rpl[split_k]]); c_ph.extend([rph[split_k],rph[split_k]])
        if np.any(~split_k):
            pm=0.5*(rpl[~split_k]+rph[~split_k])
            if np.any((pm<=rpl[~split_k])|(pm>=rph[~split_k])): raise RuntimeError("p underflow")
            c_kl.extend([rkl[~split_k],rkl[~split_k]]); c_kh.extend([rkh[~split_k],rkh[~split_k]]); c_pl.extend([rpl[~split_k],pm]); c_ph.extend([pm,rph[~split_k]])
        nkl,nkh,npl,nph=np.concatenate(c_kl),np.concatenate(c_kh),np.concatenate(c_pl),np.concatenate(c_ph)
        for i in range(0, len(nkl), 32768):
            stack.append((nkl[i:i+32768], nkh[i:i+32768], npl[i:i+32768], nph[i:i+32768], depth+1))

    print(f"Stage-1 TM1 pt=[{pt_lo_fl:.4f}, {pt_hi_fl:.4f}]: boxes={total_boxes}, max_d={max_depth}, max_k={max_k_used}, time={time.time()-t_start:.2f}s", file=sys.stderr, flush=True)
    return total_boxes


def certify_f64_tm2_bfs(kl_in, kh_in, pl_in, ph_in, k_ref, c0=C_SHEAR, max_iter=2500, batch_size=16384, label="TM2"):
    t_start = time.time()
    cur_kl, cur_kh, cur_pl, cur_ph = kl_in, kh_in, pl_in, ph_in
    total_boxes = 0; max_k_used = 0; depth = 0

    while len(cur_kl) > 0:
        n_lvl = len(cur_kl); total_boxes += n_lvl
        next_kl, next_kh, next_pl, next_ph = [], [], [], []
        for b0 in range(0, n_lvl, batch_size):
            kl=cur_kl[b0:b0+batch_size]; kh=cur_kh[b0:b0+batch_size]; pl=cur_pl[b0:b0+batch_size]; ph=cur_ph[b0:b0+batch_size]
            n = len(kl)
            k0=0.5*(kl+kh); dk=np.nextafter(np.maximum(k0-kl, kh-k0), np.inf)
            pt0=0.5*(pl+ph); dpt=np.nextafter(np.maximum(pt0-pl, ph-pt0), np.inf)
            p0=pt0+c0*(k0-k_ref); p1=c0*dk; p2=dpt.copy(); p3=np.zeros(n); p4=np.zeros(n); p5=np.zeros(n)
            t0=np.full(n, PI_HI); t1=np.zeros(n); t2=np.zeros(n); t3=np.zeros(n); t4=np.zeros(n); t5=np.zeros(n)
            q1=np.ones(n); q2=np.zeros(n); r1=np.full(n, 2.0**-50)
            r2=8.0*U_ROUNDOFF*(np.abs(pt0)+abs(c0)*(np.abs(k0)+abs(k_ref)+dk))+2.0**-50
            vt0=np.ones(n); vt1=np.zeros(n); vt2=np.zeros(n); vt3=np.zeros(n); vt4=np.zeros(n); vt5=np.zeros(n)
            vp0=0.5*k0; vp1=0.5*dk; vp2=np.zeros(n); vp3=np.zeros(n); vp4=np.zeros(n); vp5=np.zeros(n)
            vq1=np.ones(n); vq2=np.zeros(n); vr1=np.full(n, 2.0**-52); vr2=np.full(n, 2.0**-52)
            max_sk=np.zeros(n); max_sp=np.zeros(n); cur_idx=np.arange(n); undec=[]

            for step in range(max_iter):
                s0, c0_t = trig_center_f64(t0)
                tr=(np.abs(q1)*r1+np.abs(q2)*r2)*UP_MUL+SUBNORM_PAD
                d_lin=(np.abs(t1)+np.abs(t2))*UP_MUL; d_quad=(np.abs(t3)+np.abs(t4)+np.abs(t5))*UP_MUL
                rad_t=(d_lin+d_quad+tr)*UP_MUL+SUBNORM_PAD
                dq_tr=d_quad+tr; d2_rem=(2.0*d_lin*dq_tr+dq_tr*dq_tr)*UP_MUL+SUBNORM_PAD
                rt2=rad_t*rad_t; rem_trig=(TRIG_F64_ERR*(1.0+rad_t+0.5*rt2)+INV6_UP*rt2*rad_t)*UP_MUL+SUBNORM_PAD
                t1t1=t1*t1; t1t2=t1*t2; t2t2=t2*t2
                ct1=-s0*t1; ct2=-s0*t2; ct3=-s0*t3-0.5*c0_t*t1t1; ct4=-s0*t4-c0_t*t1t2; ct5=-s0*t5-0.5*c0_t*t2t2
                poly_scale=1.0+d_lin+d_quad+d_lin*d_lin
                cos_rem=(np.abs(s0)*tr+0.5*np.abs(c0_t)*d2_rem+rem_trig+16.0*U_ROUNDOFF*poly_scale+SUBNORM_PAD)*UP_MUL+SUBNORM_PAD
                kc0=k0*c0_t; kc1=k0*ct1+dk*c0_t; kc2=k0*ct2; kc3=k0*ct3+dk*ct1; kc4=k0*ct4+dk*ct2; kc5=k0*ct5
                kc_ho=dk*(np.abs(ct3)+np.abs(ct4)+np.abs(ct5))
                kc_rem=(kc_ho+(k0+dk)*cos_rem+16.0*U_ROUNDOFF*(k0+dk)*poly_scale+SUBNORM_PAD)*UP_MUL+SUBNORM_PAD
                pr0=kc0*vt0; pr1=kc0*vt1+kc1*vt0; pr2=kc0*vt2+kc2*vt0
                pr3=kc0*vt3+kc1*vt1+kc3*vt0; pr4=kc0*vt4+kc1*vt2+kc2*vt1+kc4*vt0; pr5=kc0*vt5+kc2*vt2+kc5*vt0
                kcL=np.abs(kc1)+np.abs(kc2); kcQ=np.abs(kc3)+np.abs(kc4)+np.abs(kc5)
                vtL=np.abs(vt1)+np.abs(vt2); vtQ=np.abs(vt3)+np.abs(vt4)+np.abs(vt5)
                prod_ho=(kcL*vtQ+kcQ*vtL+kcQ*vtQ)*UP_MUL
                vtr=(np.abs(vq1)*vr1+np.abs(vq2)*vr2)*UP_MUL+SUBNORM_PAD
                vt_tot=(np.abs(vt0)+vtL+vtQ)*UP_MUL+SUBNORM_PAD; kc_tot_d=(kcL+kcQ+kc_rem)*UP_MUL+SUBNORM_PAD
                vp0_n=vp0+pr0; vp1_n=vp1+pr1; vp2_n=vp2+pr2; vp3_n=vp3+pr3; vp4_n=vp4+pr4; vp5_n=vp5+pr5
                vt0_n=vt0+vp0_n; vt1_n=vt1+vp1_n; vt2_n=vt2+vp2_n; vt3_n=vt3+vp3_n; vt4_n=vt4+vp4_n; vt5_n=vt5+vp5_n
                vp_fl=32.0*U_ROUNDOFF*(np.abs(vp0)+np.abs(vp1)+np.abs(vp2)+np.abs(vp3)+np.abs(vp4)+np.abs(vp5)+(np.abs(kc0)+kcL+kcQ)*vt_tot)+SUBNORM_PAD
                vt_fl=8.0*U_ROUNDOFF*(vt_tot+np.abs(vp0_n)+np.abs(vp1_n)+np.abs(vp2_n)+np.abs(vp3_n)+np.abs(vp4_n)+np.abs(vp5_n))+SUBNORM_PAD
                q_vp=(prod_ho+kc_tot_d*vtr+kc_rem*vt_tot+vp_fl)*UP_MUL+SUBNORM_PAD; q_vt=vt_fl*UP_MUL+SUBNORM_PAD
                one_p_kc=1.0+kc0; u1x=(one_p_kc*vq1+vq2)*vr1; u1y=(kc0*vq1+vq2)*vr1; u2x=(-one_p_kc*vq2+vq1)*vr2; u2y=(-kc0*vq2+vq1)*vr2
                dt_v_err=24.0*U_ROUNDOFF*(np.abs(one_p_kc)+1.0)*(vr1+vr2)+SUBNORM_PAD; dot_v_err=4.0*U_ROUNDOFF*(np.abs(u1x)+np.abs(u1y)+np.abs(u2x)+np.abs(u2y))+SUBNORM_PAD
                n1_sq=u1x*u1x+u1y*u1y; n2_sq=u2x*u2x+u2y*u2y; use1=(n1_sq>=n2_sq)&(n1_sq>0.0); use2=(~use1)&(n2_sq>0.0)
                ux=np.where(use1,u1x,np.where(use2,u2x,one_p_kc)); uy=np.where(use1,u1y,np.where(use2,u2y,kc0))
                inv_n=1.0/np.sqrt(ux*ux+uy*uy); nq1=ux*inv_n; nq2=uy*inv_n; sv_lo=(nq1*nq1+nq2*nq2)*DOWN_MUL; nq_l1=np.abs(nq1)+np.abs(nq2)
                vr1=((np.abs(nq1*u1x+nq2*u1y)+np.abs(nq1*u2x+nq2*u2y)+np.abs(nq1+nq2)*q_vp+np.abs(nq1)*q_vt+nq_l1*(dt_v_err+dot_v_err))/sv_lo)*UP_MUL+SUBNORM_PAD
                vr2=((np.abs(-nq2*u1x+nq1*u1y)+np.abs(-nq2*u2x+nq1*u2y)+np.abs(-nq2+nq1)*q_vp+np.abs(nq2)*q_vt+nq_l1*(dt_v_err+dot_v_err))/sv_lo)*UP_MUL+SUBNORM_PAD
                vq1,vq2=nq1,nq2; vt0,vt1,vt2,vt3,vt4,vt5=vt0_n,vt1_n,vt2_n,vt3_n,vt4_n,vt5_n; vp0,vp1,vp2,vp3,vp4,vp5=vp0_n,vp1_n,vp2_n,vp3_n,vp4_n,vp5_n
                vtr_n=(np.abs(vq1)*vr1+np.abs(vq2)*vr2)*UP_MUL+SUBNORM_PAD; rad_vt_n=(np.abs(vt1)+np.abs(vt2)+np.abs(vt3)+np.abs(vt4)+np.abs(vt5)+vtr_n)*UP_MUL+SUBNORM_PAD
                vt_hi=np.nextafter(vt0+rad_vt_n, np.inf)
                bad_v=(~np.isfinite(vt_hi))|(~np.isfinite(sv_lo))|(sv_lo<=0.5)
                killed=(~bad_v)&(vt_hi<=0.0); indet=(~killed)&(bad_v|(rad_t>0.25)|(vtr_n>1e6))
                if bool(np.any(killed)) and (step+1)>max_k_used: max_k_used=step+1
                if bool(np.any(indet)): undec.append((cur_idx[indet], max_sk[indet], max_sp[indet]))
                if bool(np.any(killed)) or bool(np.any(indet)):
                    keep=(~killed)&(~indet)
                    if not np.any(keep): break
                    cur_idx=cur_idx[keep]; k0,dk=k0[keep],dk[keep]
                    p0,p1,p2,p3,p4,p5=p0[keep],p1[keep],p2[keep],p3[keep],p4[keep],p5[keep]
                    t0,t1,t2,t3,t4,t5=t0[keep],t1[keep],t2[keep],t3[keep],t4[keep],t5[keep]; t1t1,t1t2,t2t2=t1t1[keep],t1t2[keep],t2t2[keep]
                    q1,q2,r1,r2=q1[keep],q2[keep],r1[keep],r2[keep]; vt0,vt1,vt2,vt3,vt4,vt5=vt0[keep],vt1[keep],vt2[keep],vt3[keep],vt4[keep],vt5[keep]
                    vp0,vp1,vp2,vp3,vp4,vp5=vp0[keep],vp1[keep],vp2[keep],vp3[keep],vp4[keep],vp5[keep]; vq1,vq2,vr1,vr2=vq1[keep],vq2[keep],vr1[keep],vr2[keep]
                    s0,c0_t,kc0=s0[keep],c0_t[keep],kc0[keep]; tr,poly_scale,d2_rem,rem_trig=tr[keep],poly_scale[keep],d2_rem[keep],rem_trig[keep]
                    max_sk,max_sp=max_sk[keep],max_sp[keep]
                big=np.maximum(np.abs(vt0),np.abs(vp0))>1e6
                if np.any(big):
                    inv_s=np.where(big,2.0**-20,1.0)
                    vt0*=inv_s;vt1*=inv_s;vt2*=inv_s;vt3*=inv_s;vt4*=inv_s;vt5*=inv_s;vp0*=inv_s;vp1*=inv_s;vp2*=inv_s;vp3*=inv_s;vp4*=inv_s;vp5*=inv_s;vr1*=inv_s;vr2*=inv_s
                st1=c0_t*t1; st2=c0_t*t2; st3=c0_t*t3-0.5*s0*t1t1; st4=c0_t*t4-s0*t1t2; st5=c0_t*t5-0.5*s0*t2t2
                sin_rem_nl=(0.5*np.abs(s0)*d2_rem+rem_trig+16.0*U_ROUNDOFF*poly_scale+SUBNORM_PAD)*UP_MUL+SUBNORM_PAD
                ks0=k0*s0; ks1=k0*st1+dk*s0; ks2=k0*st2; ks3=k0*st3+dk*st1; ks4=k0*st4+dk*st2; ks5=k0*st5
                ks_ho=dk*(np.abs(st3)+np.abs(st4)+np.abs(st5))
                p0_n=p0+ks0; p1_n=p1+ks1; p2_n=p2+ks2; p3_n=p3+ks3; p4_n=p4+ks4; p5_n=p5+ks5
                t0_raw=t0+p0_n; t1_n=t1+p1_n; t2_n=t2+p2_n; t3_n=t3+p3_n; t4_n=t4+p4_n; t5_n=t5+p5_n
                q_wrap=np.floor(t0_raw/TPI_HI); t0_n=t0_raw-q_wrap*TPI_HI
                neg_w=t0_n<0.0
                if np.any(neg_w): t0_n=np.where(neg_w, t0_n+TPI_HI, t0_n)
                pos_w=t0_n>TPI_HI
                if np.any(pos_w): t0_n=np.where(pos_w, t0_n-TPI_HI, t0_n)
                p_fl=32.0*U_ROUNDOFF*(np.abs(p0)+np.abs(p1)+np.abs(p2)+np.abs(p3)+np.abs(p4)+np.abs(p5)+(k0+dk)*poly_scale)+SUBNORM_PAD
                t_fl=8.0*U_ROUNDOFF*(np.abs(t0)+np.abs(t1)+np.abs(t2)+np.abs(t3)+np.abs(t4)+np.abs(t5)+np.abs(p0_n)+np.abs(p1_n)+np.abs(p2_n)+np.abs(p3_n)+np.abs(p4_n)+np.abs(p5_n)+np.abs(t0_raw))+(np.abs(q_wrap)+2.0)*2.0**-48+SUBNORM_PAD
                q_p=(ks_ho+dk*np.abs(c0_t)*tr+(k0+dk)*sin_rem_nl+p_fl)*UP_MUL+SUBNORM_PAD; q_t=t_fl*UP_MUL+SUBNORM_PAD
                one_p_kc=1.0+kc0; w1x=(one_p_kc*q1+q2)*r1; w1y=(kc0*q1+q2)*r1; w2x=(-one_p_kc*q2+q1)*r2; w2y=(-kc0*q2+q1)*r2
                dt_o_err=24.0*U_ROUNDOFF*(np.abs(one_p_kc)+1.0)*(r1+r2)+SUBNORM_PAD; dot_o_err=4.0*U_ROUNDOFF*(np.abs(w1x)+np.abs(w1y)+np.abs(w2x)+np.abs(w2y))+SUBNORM_PAD
                m1_sq=w1x*w1x+w1y*w1y; m2_sq=w2x*w2x+w2y*w2y; u1=(m1_sq>=m2_sq)&(m1_sq>0.0); u2=(~u1)&(m2_sq>0.0)
                wx=np.where(u1,w1x,np.where(u2,w2x,one_p_kc)); wy=np.where(u1,w1y,np.where(u2,w2y,kc0))
                inv_m=1.0/np.sqrt(wx*wx+wy*wy); mq1=wx*inv_m; mq2=wy*inv_m; so_lo=(mq1*mq1+mq2*mq2)*DOWN_MUL
                if np.any(~np.isfinite(so_lo)) or np.any(so_lo<=0.5): undec.append((cur_idx, max_sk, max_sp)); break
                mq_l1=np.abs(mq1)+np.abs(mq2)
                r1=((np.abs(mq1*w1x+mq2*w1y)+np.abs(mq1*w2x+mq2*w2y)+np.abs(mq1+mq2)*q_p+np.abs(mq1)*q_t+mq_l1*(dt_o_err+dot_o_err))/so_lo)*UP_MUL+SUBNORM_PAD
                r2=((np.abs(-mq2*w1x+mq1*w1y)+np.abs(-mq2*w2x+mq1*w2y)+np.abs(-mq2+mq1)*q_p+np.abs(mq2)*q_t+mq_l1*(dt_o_err+dot_o_err))/so_lo)*UP_MUL+SUBNORM_PAD
                q1,q2=mq1,mq2; p0,p1,p2,p3,p4,p5=p0_n,p1_n,p2_n,p3_n,p4_n,p5_n; t0,t1,t2,t3,t4,t5=t0_n,t1_n,t2_n,t3_n,t4_n,t5_n
                max_sk=np.maximum(max_sk, np.abs(t1)+np.abs(t3)+0.5*np.abs(t4)); max_sp=np.maximum(max_sp, np.abs(t2)+np.abs(t5)+0.5*np.abs(t4))
            else:
                undec.append((cur_idx, max_sk, max_sp))

            if undec:
                rem=np.concatenate([x[0] for x in undec]); sk=np.concatenate([x[1] for x in undec]); sp=np.concatenate([x[2] for x in undec])
                rkl,rkh,rpl,rph=kl[rem],kh[rem],pl[rem],ph[rem]
                split_k=np.where((sk==0.0)&(sp==0.0), (rkh-rkl)>=(rph-rpl), sk>=sp)
                if np.any(split_k):
                    km=0.5*(rkl[split_k]+rkh[split_k])
                    if np.any((km<=rkl[split_k])|(km>=rkh[split_k])): raise RuntimeError("K underflow")
                    next_kl.extend([rkl[split_k],km]); next_kh.extend([km,rkh[split_k]]); next_pl.extend([rpl[split_k],rpl[split_k]]); next_ph.extend([rph[split_k],rph[split_k]])
                if np.any(~split_k):
                    pm=0.5*(rpl[~split_k]+rph[~split_k])
                    if np.any((pm<=rpl[~split_k])|(pm>=rph[~split_k])): raise RuntimeError("p underflow")
                    next_kl.extend([rkl[~split_k],rkl[~split_k]]); next_kh.extend([rkh[~split_k],rkh[~split_k]]); next_pl.extend([rpl[~split_k],pm]); next_ph.extend([pm,rph[~split_k]])

        if next_kl:
            cur_kl=np.concatenate(next_kl); cur_kh=np.concatenate(next_kh); cur_pl=np.concatenate(next_pl); cur_ph=np.concatenate(next_ph); depth+=1
        else:
            break
    print(f"Stage-2 {label}: boxes={total_boxes}, max_d={depth}, max_k={max_k_used}, time={time.time()-t_start:.2f}s", file=sys.stderr, flush=True)
    return total_boxes


def certify_dd0_tm5_pf2_mega(kl_in, kh_in, pl_in, ph_in, k_ref, c0=C_SHEAR, max_iter=46000, batch_size=2400):
    """
    Stage-3 core engine:
      - Centers (t0, p0, vt0, vp0) in double-double (DD).
      - Orbit polynomial in float64 TM5 (20 coeffs, deg 1..5).
      - Tangent polynomial in float64 TM4 (14 coeffs, deg 1..4).
      - Degree-2 Polynomial-Frame Remainder Enclosure for both orbit and tangent.
    """
    t_start = time.time()
    c0_h = float(c0)
    U = U_ROUNDOFF; UP = UP_MUL; DN = DOWN_MUL; SUB = SUBNORM_PAD
    tpi_hh, tpi_hl = split_val(TPI_HI)
    tpi_lh, tpi_ll = split_val(TPI_LO)
    prev_err = np.seterr(over="ignore", invalid="ignore")
    try:
        return _certify_dd0_tm5_pf2_loop(
            kl_in, kh_in, pl_in, ph_in, k_ref, c0_h, max_iter, batch_size,
            t_start, U, UP, DN, SUB, tpi_hh, tpi_hl, tpi_lh, tpi_ll,
        )
    finally:
        np.seterr(**prev_err)


def _certify_dd0_tm5_pf2_loop(
    kl_in, kh_in, pl_in, ph_in, k_ref, c0_h, max_iter, batch_size,
    t_start, U, UP, DN, SUB, tpi_hh, tpi_hl, tpi_lh, tpi_ll,
):
    cur_kl, cur_kh, cur_pl, cur_ph = kl_in, kh_in, pl_in, ph_in
    total_boxes = 0; max_k_used = 0; depth = 0

    while len(cur_kl) > 0:
        n_lvl = len(cur_kl); total_boxes += n_lvl
        next_kl, next_kh, next_pl, next_ph = [], [], [], []
        t_lvl = time.time()

        n_batches = max(1, (n_lvl + batch_size - 1) // batch_size)
        bs = (n_lvl + n_batches - 1) // n_batches
        for b0 in range(0, n_lvl, bs):
            kl = cur_kl[b0:b0+bs]; kh = cur_kh[b0:b0+bs]
            pl = cur_pl[b0:b0+bs]; ph = cur_ph[b0:b0+bs]
            n = len(kl)

            # Exact DD center and outward-rounded half-width for K and pt
            skh, skl = two_sum(kl, kh); k0h, k0l = 0.5*skh, 0.5*skl
            d1h, d1l = dd_sub(kh, np.zeros(n), k0h, k0l); d2h, d2l = dd_sub(k0h, k0l, kl, np.zeros(n))
            dk = np.nextafter(np.maximum(np.abs(d1h)+np.abs(d1l), np.abs(d2h)+np.abs(d2l))*UP, np.inf)
            sph, spl = two_sum(pl, ph); pt0h, pt0l = 0.5*sph, 0.5*spl
            dp1h, dp1l = dd_sub(ph, np.zeros(n), pt0h, pt0l); dp2h, dp2l = dd_sub(pt0h, pt0l, pl, np.zeros(n))
            dpt = np.nextafter(np.maximum(np.abs(dp1h)+np.abs(dp1l), np.abs(dp2h)+np.abs(dp2l))*UP, np.inf)

            k0_hh, k0_hl = split_val(k0h)
            c0_arr = np.full(n, c0_h); c0_hh_s, c0_hl_s = split_val(c0_arr)
            dkr_h, dkr_l = dd_sub(k0h, k0l, np.full(n, k_ref), np.zeros(n))
            dkr_hh, dkr_hl = split_val(dkr_h)
            sh_h, sh_l = dd_mul_ps(c0_arr, c0_hh_s, c0_hl_s, np.zeros(n), dkr_h, dkr_hh, dkr_hl, dkr_l)
            p0h, p0l = dd_add(pt0h, pt0l, sh_h, sh_l)

            p_hi = np.zeros((20, n), dtype=np.float64)
            p_hi[0] = c0_h * dk; p_hi[1] = dpt
            t0h = np.full(n, PI_HI); t0l = np.full(n, PI_LO)
            t_hi = np.zeros((20, n), dtype=np.float64)
            q1 = np.ones(n); q2 = np.zeros(n)
            osx = np.zeros((5, n), dtype=np.float64); osy = np.zeros((5, n), dtype=np.float64)
            r1 = np.full(n, 2.0**-100)  # encloses |pi - (PI_HI + PI_LO)| < 2^-103
            r2 = (2.0 * U * abs(c0_h) * dk + 1e-29) * UP + SUB

            vt0h = np.ones(n); vt0l = np.zeros(n); vt_hi = np.zeros((14, n), dtype=np.float64)
            vp0h = 0.5*k0h; vp0l = 0.5*k0l; vp_hi = np.zeros((14, n), dtype=np.float64); vp_hi[0] = 0.5*dk
            vq1 = np.ones(n); vq2 = np.zeros(n)
            vsx = np.zeros((5, n), dtype=np.float64); vsy = np.zeros((5, n), dtype=np.float64)
            vr1 = np.full(n, 1e-29); vr2 = np.full(n, 1e-29)

            max_sk = np.zeros(n); max_sp = np.zeros(n); cur_idx = np.arange(n); undec = []
            alive = np.ones(n, dtype=bool); n_dead = 0
            q = np.empty((18, n), dtype=np.float64)
            c = np.empty((15, n), dtype=np.float64)
            f = np.empty((11, n), dtype=np.float64)
            g = np.empty((6, n), dtype=np.float64)

            for step in range(max_iter):
                m = len(cur_idx)
                s0h, s0l, c0h, c0l = trig_center_dd(t0h, t0l)
                s0 = s0h; c0_t = c0h

                os_x_all = np.abs(osx).sum(axis=0)
                tr = ((np.abs(q1) + os_x_all)*r1 + np.abs(q2)*r2)*UP + SUB
                abs_t = np.abs(t_hi)
                d1 = abs_t[0:2].sum(axis=0)*UP
                d2 = abs_t[2:5].sum(axis=0)*UP
                d3 = abs_t[5:9].sum(axis=0)*UP
                d4 = abs_t[9:14].sum(axis=0)*UP
                d5 = abs_t[14:20].sum(axis=0)*UP
                d_poly = (d1 + d2 + d3 + d4 + d5)*UP + SUB
                rad_t = (d_poly + tr)*UP + SUB

                # Exact polynomial-only remainders for P^2..P^5 beyond degree 5
                c2_2 = d1*d1; c2_3 = 2.0*d1*d2; c2_4 = 2.0*d1*d3 + d2*d2; c2_5 = 2.0*(d1*d4 + d2*d3)
                ov2 = (2.0*d1*d5 + 2.0*d2*(d4+d5) + d3*(d3+2.0*(d4+d5)) + (d4+d5)*(d4+d5))*UP + SUB
                c3_3 = c2_2*d1; c3_4 = c2_2*d2 + c2_3*d1; c3_5 = c2_2*d3 + c2_3*d2 + c2_4*d1
                ov3 = (c2_2*(d4+d5) + c2_3*(d3+d4+d5) + c2_4*(d2+d3+d4+d5) + c2_5*d_poly + ov2*d_poly)*UP + SUB
                c4_4 = c3_3*d1; c4_5 = c3_3*d2 + c3_4*d1
                ov4 = (c3_3*(d3+d4+d5) + c3_4*(d2+d3+d4+d5) + c3_5*d_poly + ov3*d_poly)*UP + SUB
                ov5 = (c4_4*(d2+d3+d4+d5) + c4_5*d_poly + ov4*d_poly)*UP + SUB

                dp2 = d_poly*d_poly; dp3 = dp2*d_poly
                rem_trig_p = (TRIG_DD_ERR*(1.0 + d_poly + 0.5*dp2 + INV6_UP*dp3 + INV24_UP*dp2*dp2 + INV120_UP*dp3*dp2)
                              + INV720_UP*dp3*dp3)*UP + SUB

                t1 = t_hi[0]; t2 = t_hi[1]; t3 = t_hi[2]; t4 = t_hi[3]; t5 = t_hi[4]
                t1t1 = t1*t1; t1t2 = t1*t2; t2t2 = t2*t2
                q[0] = t1t1; q[1] = 2.0*t1t2; q[2] = t2t2
                q[3:6] = (2.0*t1)*t_hi[2:5]; q[6] = 0.0; q[4:7] += (2.0*t2)*t_hi[2:5]
                q[7:11] = (2.0*t1)*t_hi[5:9]; q[11] = 0.0; q[8:12] += (2.0*t2)*t_hi[5:9]
                p2sq0 = t3*t3; p2sq1 = 2.0*t3*t4; p2sq2 = 2.0*t3*t5 + t4*t4; p2sq3 = 2.0*t4*t5; p2sq4 = t5*t5
                q[7] += p2sq0; q[8] += p2sq1; q[9] += p2sq2; q[10] += p2sq3; q[11] += p2sq4
                q[12:17] = (2.0*t1)*t_hi[9:14]; q[17] = 0.0; q[13:18] += (2.0*t2)*t_hi[9:14]
                q[12:16] += (2.0*t3)*t_hi[5:9]; q[13:17] += (2.0*t4)*t_hi[5:9]; q[14:18] += (2.0*t5)*t_hi[5:9]

                c[0] = t1t1*t1; c[1] = 3.0*t1t1*t2; c[2] = 3.0*t1*t2t2; c[3] = t2t2*t2
                c[4:7] = (3.0*q[0])*t_hi[2:5]; c[7] = 0.0; c[8] = 0.0
                c[5:8] += (3.0*q[1])*t_hi[2:5]; c[6:9] += (3.0*q[2])*t_hi[2:5]
                c[9:13] = (3.0*q[0])*t_hi[5:9]; c[13] = 0.0; c[14] = 0.0
                c[10:14] += (3.0*q[1])*t_hi[5:9]; c[11:15] += (3.0*q[2])*t_hi[5:9]
                t1_3 = 3.0*t1; t2_3 = 3.0*t2
                c[9] += t1_3*p2sq0; c[10] += t1_3*p2sq1 + t2_3*p2sq0; c[11] += t1_3*p2sq2 + t2_3*p2sq1
                c[12] += t1_3*p2sq3 + t2_3*p2sq2; c[13] += t1_3*p2sq4 + t2_3*p2sq3; c[14] += t2_3*p2sq4

                f[0] = t1t1*t1t1; f[1] = 4.0*t1t1*t1t2; f[2] = 6.0*t1t1*t2t2; f[3] = 4.0*t1t2*t2t2; f[4] = t2t2*t2t2
                f[5:8] = (4.0*c[0])*t_hi[2:5]; f[8] = 0.0; f[9] = 0.0; f[10] = 0.0
                f[6:9] += (4.0*c[1])*t_hi[2:5]; f[7:10] += (4.0*c[2])*t_hi[2:5]; f[8:11] += (4.0*c[3])*t_hi[2:5]

                g[0] = f[0]*t1; g[1] = 5.0*c[0]*t1*t2; g[2] = 10.0*t1t1*t1*t2t2
                g[3] = 10.0*t1t1*t2*t2t2; g[4] = 5.0*t1*t2t2*t2t2; g[5] = f[4]*t2

                s0_hh, s0_hl = split_val(s0h); c0_hh, c0_hl = split_val(c0h)

                # cos(t0 + P) truncated to TM4 (14 coeffs)
                ct_hi = (-s0)*t_hi[0:14]
                ct_hi[2:14] -= (0.5*c0_t)*q[0:12]
                ct_hi[5:14] += (INV6_FL*s0)*c[0:9]
                ct_hi[9:14] += (INV24_FL*c0_t)*f[0:5]

                abs_s0 = np.abs(s0); abs_c0 = np.abs(c0_t)
                sin_xi_bnd = np.minimum(1.0, abs_s0 + rad_t + TRIG_DD_ERR)
                cos_d5 = (abs_s0*d5 + 0.5*abs_c0*(c2_5 + ov2) + INV6_UP*abs_s0*(c3_5 + ov3)
                          + INV24_UP*abs_c0*(c4_5 + ov4) + INV120_UP*abs_s0*(c4_4*d1 + ov5))
                poly_hi_s = d2 + d3 + d4 + d5 + c2_2 + c2_3 + c2_4 + c2_5 + c3_3 + c3_4 + c3_5 + c4_4 + c4_5 + c4_4*d1
                poly_d = d1 + poly_hi_s
                cos_poly_err = (cos_d5 + rem_trig_p + 96.0*U*poly_d + 1e-29)*UP + SUB
                cos_rem = (sin_xi_bnd*tr + cos_poly_err)*UP + SUB

                kc0h, kc0l = dd_mul_ps(k0h, k0_hh, k0_hl, k0l, c0h, c0_hh, c0_hl, c0l); kc0 = kc0h
                kc_hi = k0h*ct_hi
                kc_hi[0] += dk*c0_t; kc_hi[2:4] += dk*ct_hi[0:2]; kc_hi[5:8] += dk*ct_hi[2:5]; kc_hi[9:13] += dk*ct_hi[5:9]
                kc_ho = dk*np.abs(ct_hi[9:14]).sum(axis=0)
                kc_fl = 96.0*U*((k0h + dk)*poly_d + dk) + 1e-29
                kc_rem = (kc_ho + (k0h+dk)*cos_rem + kc_fl)*UP + SUB

                abs_kc = np.abs(kc_hi)
                kc1s = abs_kc[0:2].sum(axis=0); kc2s = abs_kc[2:5].sum(axis=0)
                kc3s = abs_kc[5:9].sum(axis=0); kc4s = abs_kc[9:14].sum(axis=0)
                dc_rem_o = (np.abs(kc0l) + kc3s + kc4s + kc_ho + (k0h+dk)*cos_poly_err + kc_fl)*UP + SUB
                dc_rem_v = (dc_rem_o + (k0h+dk)*sin_xi_bnd*tr)*UP + SUB

                # Tangent TM4 product
                kc0_hh, kc0_hl = split_val(kc0h); vt0_hh, vt0_hl = split_val(vt0h)
                pr0h, pr0l = dd_mul_ps(kc0h, kc0_hh, kc0_hl, kc0l, vt0h, vt0_hh, vt0_hl, vt0l); vt0 = vt0h
                pr_hi = kc0*vt_hi + kc_hi*vt0
                pr_hi[2:4] += kc_hi[0]*vt_hi[0:2]; pr_hi[3:5] += kc_hi[1]*vt_hi[0:2]
                pr_hi[5:8] += kc_hi[0]*vt_hi[2:5]; pr_hi[6:9] += kc_hi[1]*vt_hi[2:5]
                pr_hi[5:8] += vt_hi[0]*kc_hi[2:5]; pr_hi[6:9] += vt_hi[1]*kc_hi[2:5]
                pr_hi[9:13] += kc_hi[0]*vt_hi[5:9]; pr_hi[10:14] += kc_hi[1]*vt_hi[5:9]
                pr_hi[9:13] += vt_hi[0]*kc_hi[5:9]; pr_hi[10:14] += vt_hi[1]*kc_hi[5:9]
                pr_hi[9:12] += kc_hi[2]*vt_hi[2:5]; pr_hi[10:13] += kc_hi[3]*vt_hi[2:5]; pr_hi[11:14] += kc_hi[4]*vt_hi[2:5]
                abs_vt = np.abs(vt_hi)
                vt1s = abs_vt[0:2].sum(axis=0); vt2s = abs_vt[2:5].sum(axis=0)
                vt3s = abs_vt[5:9].sum(axis=0); vt4s = abs_vt[9:14].sum(axis=0)
                prod_ho = (kc1s*vt4s + kc2s*(vt3s+vt4s) + kc3s*(vt2s+vt3s+vt4s) + kc4s*(vt1s+vt2s+vt3s+vt4s))*UP
                vt_poly_s = vt1s+vt2s+vt3s+vt4s; kc_poly_s = kc1s+kc2s+kc3s+kc4s
                vt_tot = (np.abs(vt0h)+np.abs(vt0l)+vt_poly_s)*UP + SUB

                vp_poly_s = np.abs(vp_hi).sum(axis=0)
                vp0h_n, vp0l_n = dd_add(vp0h, vp0l, pr0h, pr0l); vp_hi_n = vp_hi + pr_hi
                vt0h_n, vt0l_n = dd_add(vt0h, vt0l, vp0h_n, vp0l_n); vt_hi_n = vt_hi + vp_hi_n
                vpn_poly_s = np.abs(vp_hi_n).sum(axis=0)
                vp_fl = 96.0*U*(vp_poly_s + np.abs(kc0)*vt_poly_s + kc_poly_s*vt_tot) + 1e-29*(np.abs(vp0h)+np.abs(vt0h)+1.0)
                vt_fl = 32.0*U*(vt_poly_s + vpn_poly_s) + 1e-29*(np.abs(vt0h)+np.abs(vp0h_n)+1.0)

                abs_vsx = np.abs(vsx); vs1_x = abs_vsx[0:2].sum(axis=0); vs2_x = abs_vsx[2:5].sum(axis=0)
                vs_x_all = vs1_x + vs2_x
                v_quad_err = (((kc1s*vs2_x + kc2s*vs_x_all) + dc_rem_v*(np.abs(vq1)+vs_x_all))*vr1
                              + (kc1s+kc2s+dc_rem_v)*np.abs(vq2)*vr2)*UP + SUB
                q_vp = (prod_ho + kc_rem*vt_tot + v_quad_err + vp_fl)*UP + SUB
                q_vt = vt_fl*UP + SUB

                # Degree-2 Polynomial-Frame update for tangent remainder
                one_p_kc = 1.0 + kc0
                w0x = one_p_kc*vq1 + vq2; w0y = kc0*vq1 + vq2
                wsx = one_p_kc*vsx + vsy; wsy = kc0*vsx + vsy
                wsx[0] += kc_hi[0]*vq1; wsy[0] += kc_hi[0]*vq1
                wsx[1] += kc_hi[1]*vq1; wsy[1] += kc_hi[1]*vq1
                dk_v0 = kc_hi[0]*vsx[0] + kc_hi[2]*vq1
                dk_v1 = kc_hi[0]*vsx[1] + kc_hi[1]*vsx[0] + kc_hi[3]*vq1
                dk_v2 = kc_hi[1]*vsx[1] + kc_hi[4]*vq1
                wsx[2] += dk_v0; wsy[2] += dk_v0
                wsx[3] += dk_v1; wsy[3] += dk_v1
                wsx[4] += dk_v2; wsy[4] += dk_v2

                u2x = (-one_p_kc*vq2 + vq1)*vr2; u2y = (-kc0*vq2 + vq1)*vr2
                L_v = np.sqrt(w0x*w0x + w0y*w0y)
                inv_Lv = np.where(L_v > 0.0, 1.0 / np.where(L_v > 0.0, L_v, 1.0), 0.0)
                nq1 = w0x*inv_Lv; nq2 = w0y*inv_Lv
                nvsx = wsx*inv_Lv; nvsy = wsy*inv_Lv
                sv_lo = (nq1*nq1 + nq2*nq2)*DN
                vs_l1 = abs_vsx.sum(axis=0) + np.abs(vsy).sum(axis=0)
                f_v_err = (48.0*U*((np.abs(one_p_kc)+1.0)*(1.0 + vs_l1) + (kc1s+kc2s)*(1.0+vs_x_all))*vr1
                           + 24.0*U*(np.abs(one_p_kc)+1.0)*vr2 + SUB)*UP
                nq_l1 = np.abs(nq1) + np.abs(nq2)
                s_dot_v = 4.0*U*nq_l1*(np.abs(nvsx).sum(axis=0) + np.abs(nvsy).sum(axis=0)) + SUB
                sig1_v = (np.abs(nq1*nvsx + nq2*nvsy).sum(axis=0) + s_dot_v)*UP + SUB
                sig2_v = (np.abs(-nq2*nvsx + nq1*nvsy).sum(axis=0) + s_dot_v)*UP + SUB
                denom_v = (sv_lo - sig1_v)*DN
                u2_dot_v = 4.0*U*nq_l1*(np.abs(u2x) + np.abs(u2y)) + SUB
                safe_dv = np.where(denom_v > 0.5, denom_v, 1.0)
                safe_sv = np.where(sv_lo > 0.5, sv_lo, 1.0)
                d_par_v = (np.abs(nq1*u2x + nq2*u2y) + np.abs(nq1+nq2)*q_vp + np.abs(nq1)*q_vt + nq_l1*f_v_err + u2_dot_v)*UP + SUB
                d_prp_v = (np.abs(-nq2*u2x + nq1*u2y) + np.abs(-nq2+nq1)*q_vp + np.abs(nq2)*q_vt + nq_l1*f_v_err + u2_dot_v)*UP + SUB
                alpha_v = (d_par_v / safe_dv)*UP + SUB
                vr1 = (L_v*vr1 + alpha_v)*UP + SUB
                vr2 = ((d_prp_v + alpha_v*sig2_v) / safe_sv)*UP + SUB
                vq1, vq2, vsx, vsy = nq1, nq2, nvsx, nvsy
                vt0h, vt0l, vt_hi = vt0h_n, vt0l_n, vt_hi_n; vp0h, vp0l, vp_hi = vp0h_n, vp0l_n, vp_hi_n

                vtr_n = ((np.abs(vq1) + np.abs(vsx).sum(axis=0))*vr1 + np.abs(vq2)*vr2)*UP + SUB
                rad_vt_n = (np.abs(vt0l) + np.abs(vt_hi).sum(axis=0) + vtr_n)*UP + SUB
                vt_hi_bnd = np.nextafter(vt0h + rad_vt_n, np.inf)
                bad_v = (~np.isfinite(vt_hi_bnd)) | (~np.isfinite(denom_v)) | (~np.isfinite(sv_lo)) | (denom_v <= 0.5) | (sv_lo <= 0.5) | (~np.isfinite(L_v)) | (L_v <= 0.0)
                killed = alive & (~bad_v) & (vt_hi_bnd <= 0.0)
                indet = alive & (~killed) & (bad_v | (rad_t > 0.05) | (vtr_n > 1e4))

                any_kill = bool(np.any(killed)); any_indet = bool(np.any(indet))
                if any_kill and (step + 1) > max_k_used: max_k_used = step + 1
                if any_indet: undec.append((cur_idx[indet], max_sk[indet], max_sp[indet]))
                if any_kill or any_indet:
                    dead_now = killed | indet
                    alive[dead_now] = False
                    n_dead += int(np.count_nonzero(dead_now))
                    if n_dead >= m:
                        break
                    if n_dead >= max(16, m >> 3):
                        keep = alive
                        cur_idx = cur_idx[keep]
                        k0h, k0l, k0_hh, k0_hl, dk = k0h[keep], k0l[keep], k0_hh[keep], k0_hl[keep], dk[keep]
                        p0h, p0l, t0h, t0l = p0h[keep], p0l[keep], t0h[keep], t0l[keep]
                        p_hi, t_hi = p_hi[:, keep], t_hi[:, keep]
                        q, c, f, g = q[:, keep], c[:, keep], f[:, keep], g[:, keep]
                        q1, q2, osx, osy, r1, r2 = q1[keep], q2[keep], osx[:, keep], osy[:, keep], r1[keep], r2[keep]
                        vt0h, vt0l, vp0h, vp0l = vt0h[keep], vt0l[keep], vp0h[keep], vp0l[keep]
                        vt_hi, vp_hi = vt_hi[:, keep], vp_hi[:, keep]
                        vq1, vq2, vsx, vsy, vr1, vr2 = vq1[keep], vq2[keep], vsx[:, keep], vsy[:, keep], vr1[keep], vr2[keep]
                        s0h, s0l, s0_hh, s0_hl, c0h, c0l, c0_hh, c0_hl, s0, c0_t, kc0 = (
                            s0h[keep], s0l[keep], s0_hh[keep], s0_hl[keep],
                            c0h[keep], c0l[keep], c0_hh[keep], c0_hl[keep], s0[keep], c0_t[keep], kc0[keep],
                        )
                        kc_hi = kc_hi[:, keep]
                        abs_s0, abs_c0, tr, d1, poly_hi_s, ov2, ov3, ov4, ov5, rem_trig_p, dc_rem_o, kc1s, kc2s, one_p_kc = (
                            abs_s0[keep], abs_c0[keep], tr[keep], d1[keep], poly_hi_s[keep],
                            ov2[keep], ov3[keep], ov4[keep], ov5[keep], rem_trig_p[keep],
                            dc_rem_o[keep], kc1s[keep], kc2s[keep], one_p_kc[keep],
                        )
                        max_sk, max_sp = max_sk[keep], max_sp[keep]
                        alive = np.ones(len(cur_idx), dtype=bool); n_dead = 0
                    else:
                        t0h[dead_now] = PI_HI; t0l[dead_now] = PI_LO; p0h[dead_now] = 0.0; p0l[dead_now] = 0.0
                        t_hi[:, dead_now] = 0.0; p_hi[:, dead_now] = 0.0
                        q1[dead_now] = 1.0; q2[dead_now] = 0.0; osx[:, dead_now] = 0.0; osy[:, dead_now] = 0.0
                        r1[dead_now] = 0.0; r2[dead_now] = 0.0
                        vt0h[dead_now] = 0.0; vt0l[dead_now] = 0.0; vp0h[dead_now] = 0.0; vp0l[dead_now] = 0.0
                        vt_hi[:, dead_now] = 0.0; vp_hi[:, dead_now] = 0.0
                        vq1[dead_now] = 1.0; vq2[dead_now] = 0.0; vsx[:, dead_now] = 0.0; vsy[:, dead_now] = 0.0
                        vr1[dead_now] = 0.0; vr2[dead_now] = 0.0
                        s0h[dead_now] = 0.0; s0l[dead_now] = 0.0; s0[dead_now] = 0.0; s0_hh[dead_now] = 0.0; s0_hl[dead_now] = 0.0
                        tr[dead_now] = 0.0; q[:, dead_now] = 0.0; c[:, dead_now] = 0.0; f[:, dead_now] = 0.0; g[:, dead_now] = 0.0
                        d1[dead_now] = 0.0; poly_hi_s[dead_now] = 0.0; ov2[dead_now] = 0.0; ov3[dead_now] = 0.0; ov4[dead_now] = 0.0; ov5[dead_now] = 0.0
                        rem_trig_p[dead_now] = 0.0; dc_rem_o[dead_now] = 0.0; kc1s[dead_now] = 0.0; kc2s[dead_now] = 0.0
                        kc_hi[:, dead_now] = 0.0

                big = np.maximum(np.abs(vt0h), np.abs(vp0h)) > 1e6
                if np.any(big):
                    inv_s = np.where(big, 2.0**-20, 1.0)
                    vt0h *= inv_s; vt0l *= inv_s; vp0h *= inv_s; vp0l *= inv_s
                    vt_hi *= inv_s; vp_hi *= inv_s; vr1 *= inv_s; vr2 *= inv_s

                # Orbit sin(t0 + P) TM5 (20 coeffs in float64)
                st_hi = c0_t * t_hi
                st_hi[2:] -= (0.5*s0) * q
                st_hi[5:] -= (INV6_FL*c0_t) * c
                st_hi[9:] += (INV24_FL*s0) * f
                st_hi[14:] += (INV120_FL*c0_t) * g
                sin_rem_poly = (0.5*abs_s0*ov2 + INV6_UP*abs_c0*ov3 + INV24_UP*abs_s0*ov4 + INV120_UP*abs_c0*ov5
                                + rem_trig_p + 0.5*tr*tr + 4.0*U*d1 + 96.0*U*poly_hi_s + 1e-29)*UP + SUB

                ks0h, ks0l = dd_mul_ps(k0h, k0_hh, k0_hl, k0l, s0h, s0_hh, s0_hl, s0l)
                ks_hi = k0h * st_hi
                ks_hi[0] += dk*s0; ks_hi[2:4] += dk*st_hi[0:2]; ks_hi[5:8] += dk*st_hi[2:5]
                ks_hi[9:13] += dk*st_hi[5:9]; ks_hi[14:19] += dk*st_hi[9:14]
                ks_ho = dk * np.abs(st_hi[14:20]).sum(axis=0)

                abs_p = np.abs(p_hi); p1_s = abs_p[0:2].sum(axis=0); p_hi_s = abs_p[2:].sum(axis=0)
                t_hi_s = np.abs(t_hi[2:]).sum(axis=0)
                p0h_n, p0l_n = dd_add(p0h, p0l, ks0h, ks0l); p_hi_n = p_hi + ks_hi
                t0_raw_h, t0_raw_l = dd_add(t0h, t0l, p0h_n, p0l_n); t_hi_n = t_hi + p_hi_n

                if np.all((t0_raw_h >= 0.0) & (t0_raw_h < 2.0*TPI_HI)):
                    wrap1 = t0_raw_h >= TPI_HI
                    if np.any(wrap1):
                        t0h_n, t0l_n = dd_sub(t0_raw_h, t0_raw_l, np.where(wrap1, TPI_HI, 0.0), np.where(wrap1, TPI_LO, 0.0))
                    else:
                        t0h_n, t0l_n = t0_raw_h, t0_raw_l
                    qw_abs = 1.0
                else:
                    q_wrap = np.floor(t0_raw_h / TPI_HI)
                    qw_h, qw_l = split_val(q_wrap)
                    wh1, wl1 = two_prod_ps(q_wrap, qw_h, qw_l, TPI_HI, tpi_hh, tpi_hl)
                    wh2, wl2 = two_prod_ps(q_wrap, qw_h, qw_l, TPI_LO, tpi_lh, tpi_ll)
                    sub_h, sub_l = dd_add(wh1, wl1, wh2, wl2)
                    t0h_n, t0l_n = dd_sub(t0_raw_h, t0_raw_l, sub_h, sub_l)
                    qw_abs = np.abs(q_wrap)
                neg_w = t0h_n < 0.0
                if np.any(neg_w): t0h_n, t0l_n = dd_add(t0h_n, t0l_n, np.where(neg_w, TPI_HI, 0.0), np.where(neg_w, TPI_LO, 0.0))
                pos_w = t0h_n > TPI_HI
                if np.any(pos_w): t0h_n, t0l_n = dd_sub(t0h_n, t0l_n, np.where(pos_w, TPI_HI, 0.0), np.where(pos_w, TPI_LO, 0.0))

                abs_pn = np.abs(p_hi_n); pn1_s = abs_pn[0:2].sum(axis=0); pn_hi_s = abs_pn[2:].sum(axis=0)
                p_fl = 8.0*U*(p1_s + (k0h+dk)*d1 + dk) + 96.0*U*(p_hi_s + (k0h+dk)*poly_hi_s) + 1e-29
                t_fl = 4.0*U*(d1 + pn1_s) + 32.0*U*(t_hi_s + pn_hi_s) + (qw_abs + 2.0)*1e-29

                abs_osx = np.abs(osx); os1_x = abs_osx[0:2].sum(axis=0); os2_x = abs_osx[2:5].sum(axis=0)
                os_x_tot = os1_x + os2_x
                o_quad_err = (((kc1s*os2_x + kc2s*os_x_tot) + dc_rem_o*(np.abs(q1)+os_x_tot))*r1
                              + (kc1s+kc2s+dc_rem_o)*np.abs(q2)*r2)*UP + SUB
                q_p = (ks_ho + (k0h+dk)*sin_rem_poly + o_quad_err + p_fl)*UP + SUB
                q_t = t_fl*UP + SUB

                # Degree-2 Polynomial-Frame update for orbit remainder
                ow0x = one_p_kc*q1 + q2; ow0y = kc0*q1 + q2
                owsx = one_p_kc*osx + osy; owsy = kc0*osx + osy
                owsx[0] += kc_hi[0]*q1; owsy[0] += kc_hi[0]*q1
                owsx[1] += kc_hi[1]*q1; owsy[1] += kc_hi[1]*q1
                dk_o0 = kc_hi[0]*osx[0] + kc_hi[2]*q1
                dk_o1 = kc_hi[0]*osx[1] + kc_hi[1]*osx[0] + kc_hi[3]*q1
                dk_o2 = kc_hi[1]*osx[1] + kc_hi[4]*q1
                owsx[2] += dk_o0; owsy[2] += dk_o0
                owsx[3] += dk_o1; owsy[3] += dk_o1
                owsx[4] += dk_o2; owsy[4] += dk_o2

                ou2x = (-one_p_kc*q2 + q1)*r2; ou2y = (-kc0*q2 + q1)*r2
                L_o = np.sqrt(ow0x*ow0x + ow0y*ow0y)
                inv_Lo = np.where(L_o > 0.0, 1.0 / np.where(L_o > 0.0, L_o, 1.0), 0.0)
                mq1 = ow0x*inv_Lo; mq2 = ow0y*inv_Lo
                nosx = owsx*inv_Lo; nosy = owsy*inv_Lo
                so_lo = (mq1*mq1 + mq2*mq2)*DN
                os_l1 = abs_osx.sum(axis=0) + np.abs(osy).sum(axis=0)
                f_o_err = (48.0*U*((np.abs(one_p_kc)+1.0)*(1.0 + os_l1) + (kc1s+kc2s)*(1.0+os_x_tot))*r1
                           + 24.0*U*(np.abs(one_p_kc)+1.0)*r2 + SUB)*UP
                mq_l1 = np.abs(mq1) + np.abs(mq2)
                s_dot_o = 4.0*U*mq_l1*(np.abs(nosx).sum(axis=0) + np.abs(nosy).sum(axis=0)) + SUB
                sig1_o = (np.abs(mq1*nosx + mq2*nosy).sum(axis=0) + s_dot_o)*UP + SUB
                sig2_o = (np.abs(-mq2*nosx + mq1*nosy).sum(axis=0) + s_dot_o)*UP + SUB
                denom_o = (so_lo - sig1_o)*DN
                bad_o = alive & ((~np.isfinite(denom_o)) | (~np.isfinite(so_lo)) | (denom_o <= 0.5) | (so_lo <= 0.5) | (~np.isfinite(L_o)) | (L_o <= 0.0))
                if bool(np.any(bad_o)):
                    undec.append((cur_idx[bad_o], max_sk[bad_o], max_sp[bad_o]))
                    alive[bad_o] = False
                    n_dead += int(np.count_nonzero(bad_o))
                    if n_dead >= m:
                        break
                    mq1 = np.where(bad_o, 1.0, mq1); mq2 = np.where(bad_o, 0.0, mq2)
                    nosx[:, bad_o] = 0.0; nosy[:, bad_o] = 0.0
                    denom_o = np.where(bad_o, 1.0, denom_o); so_lo = np.where(bad_o, 1.0, so_lo)
                    t0h_n = np.where(bad_o, PI_HI, t0h_n); t0l_n = np.where(bad_o, PI_LO, t0l_n)
                    p0h_n = np.where(bad_o, 0.0, p0h_n); p0l_n = np.where(bad_o, 0.0, p0l_n)
                    t_hi_n[:, bad_o] = 0.0; p_hi_n[:, bad_o] = 0.0
                    r1 = np.where(bad_o, 0.0, r1); r2 = np.where(bad_o, 0.0, r2)
                    vt0h = np.where(bad_o, 0.0, vt0h); vt0l = np.where(bad_o, 0.0, vt0l)
                    vp0h = np.where(bad_o, 0.0, vp0h); vp0l = np.where(bad_o, 0.0, vp0l)
                    vt_hi[:, bad_o] = 0.0; vp_hi[:, bad_o] = 0.0
                    vr1 = np.where(bad_o, 0.0, vr1); vr2 = np.where(bad_o, 0.0, vr2)

                u2_dot_o = 4.0*U*mq_l1*(np.abs(ou2x) + np.abs(ou2y)) + SUB
                d_par_o = (np.abs(mq1*ou2x + mq2*ou2y) + np.abs(mq1+mq2)*q_p + np.abs(mq1)*q_t + mq_l1*f_o_err + u2_dot_o)*UP + SUB
                d_prp_o = (np.abs(-mq2*ou2x + mq1*ou2y) + np.abs(-mq2+mq1)*q_p + np.abs(mq2)*q_t + mq_l1*f_o_err + u2_dot_o)*UP + SUB
                alpha_o = (d_par_o / denom_o)*UP + SUB
                r1 = (L_o*r1 + alpha_o)*UP + SUB
                r2 = ((d_prp_o + alpha_o*sig2_o) / so_lo)*UP + SUB
                q1, q2, osx, osy = mq1, mq2, nosx, nosy
                p0h, p0l, p_hi = p0h_n, p0l_n, p_hi_n
                t0h, t0l, t_hi = t0h_n, t0l_n, t_hi_n
                abs_t_n = np.abs(t_hi_n)
                max_sk = np.maximum(max_sk, abs_t_n[0] + abs_t_n[2] + abs_t_n[5] + abs_t_n[9])
                max_sp = np.maximum(max_sp, abs_t_n[1] + abs_t_n[4] + abs_t_n[8] + abs_t_n[13])
            else:
                if np.any(alive):
                    undec.append((cur_idx[alive], max_sk[alive], max_sp[alive]))

            if undec:
                rem = np.concatenate([x[0] for x in undec])
                sk = np.concatenate([x[1] for x in undec]); sp = np.concatenate([x[2] for x in undec])
                rkl, rkh, rpl, rph = kl[rem], kh[rem], pl[rem], ph[rem]
                # Adaptive 2x2 split when both K and p sensitivities are comparable (cuts recursion depth in half)
                both = (sk > 0.0) & (sp > 0.0) & (sk >= 0.3 * sp) & (sp >= 0.3 * sk)
                only_k = (~both) & np.where((sk == 0.0) & (sp == 0.0), (rkh - rkl) >= (rph - rpl), sk >= sp)
                only_p = (~both) & (~only_k)
                if np.any(both):
                    km = 0.5*(rkl[both] + rkh[both]); pm = 0.5*(rpl[both] + rph[both])
                    if np.any((km <= rkl[both]) | (km >= rkh[both])): raise RuntimeError("K underflow")
                    if np.any((pm <= rpl[both]) | (pm >= rph[both])): raise RuntimeError("p underflow")
                    bkl, bkh, bpl, bph = rkl[both], rkh[both], rpl[both], rph[both]
                    next_kl.extend([bkl, km, bkl, km]); next_kh.extend([km, bkh, km, bkh])
                    next_pl.extend([bpl, bpl, pm, pm]); next_ph.extend([pm, pm, bph, bph])
                if np.any(only_k):
                    km = 0.5*(rkl[only_k] + rkh[only_k])
                    if np.any((km <= rkl[only_k]) | (km >= rkh[only_k])): raise RuntimeError("K underflow")
                    next_kl.extend([rkl[only_k], km]); next_kh.extend([km, rkh[only_k]])
                    next_pl.extend([rpl[only_k], rpl[only_k]]); next_ph.extend([rph[only_k], rph[only_k]])
                if np.any(only_p):
                    pm = 0.5*(rpl[only_p] + rph[only_p])
                    if np.any((pm <= rpl[only_p]) | (pm >= rph[only_p])): raise RuntimeError("p underflow")
                    next_kl.extend([rkl[only_p], rkl[only_p]]); next_kh.extend([rkh[only_p], rkh[only_p]])
                    next_pl.extend([rpl[only_p], pm]); next_ph.extend([pm, rph[only_p]])

        n_next = sum(len(x) for x in next_kl)
        print(f"Stage-3 PF2-TM5 depth={depth:2d}: in={n_lvl:6d} -> split={n_next:6d}, max_k={max_k_used:5d}, dt={time.time()-t_lvl:.2f}s", file=sys.stderr, flush=True)
        if next_kl:
            cur_kl = np.concatenate(next_kl); cur_kh = np.concatenate(next_kh)
            cur_pl = np.concatenate(next_pl); cur_ph = np.concatenate(next_ph); depth += 1
        else:
            break
    print(f"Stage-3 PF2-TM5 DONE: boxes={total_boxes}, max_d={depth}, max_k={max_k_used}, time={time.time()-t_start:.2f}s", file=sys.stderr, flush=True)
    return total_boxes


def build_graded_p_edges(p_lo, p_hi, pc, min_hw, core_n, ratio=2.0, bins_per_shell=20):
    c_lo = max(p_lo, pc - min_hw)
    c_hi = min(p_hi, pc + min_hw)
    edges_l = []
    cur = c_lo; hw = min_hw
    while cur > p_lo:
        nxt = max(p_lo, pc - hw * ratio)
        n_b = max(3, int(math.ceil(bins_per_shell * (cur - nxt) / (hw * (ratio - 1.0)))))
        edges_l.append(np.linspace(nxt, cur, n_b + 1)[:-1])
        cur = nxt; hw *= ratio
    edges_l.reverse()
    core = np.linspace(c_lo, c_hi, core_n + 1) if c_hi > c_lo else np.array([c_lo])
    edges_r = []
    cur = c_hi; hw = min_hw
    while cur < p_hi:
        nxt = min(p_hi, pc + hw * ratio)
        n_b = max(3, int(math.ceil(bins_per_shell * (nxt - cur) / (hw * (ratio - 1.0)))))
        edges_r.append(np.linspace(cur, nxt, n_b + 1)[1:])
        cur = nxt; hw *= ratio
    all_e = np.concatenate(edges_l + [core] + edges_r)
    all_e[0] = p_lo; all_e[-1] = p_hi
    check(bool(np.all(all_e[1:] > all_e[:-1])), "graded_p_edges strict increase")
    return all_e


def build_one_sided_edges(p_lo, p_hi, anchor, d0, ratio=2.0, bins_per_shell=20):
    edges = []
    if anchor == p_hi:
        cur = p_hi; dist = d0
        while cur > p_lo:
            nxt = max(p_lo, p_hi - (dist * ratio - d0))
            n_b = max(3, int(math.ceil(bins_per_shell * (cur - nxt) / (dist * (ratio - 1.0)))))
            edges.append(np.linspace(nxt, cur, n_b + 1)[:-1])
            cur = nxt; dist *= ratio
        edges.reverse()
        all_e = np.concatenate(edges + [np.array([p_hi])])
    else:
        cur = p_lo; dist = d0
        edges.append(np.array([p_lo]))
        while cur < p_hi:
            nxt = min(p_hi, p_lo + (dist * ratio - d0))
            n_b = max(3, int(math.ceil(bins_per_shell * (nxt - cur) / (dist * (ratio - 1.0)))))
            edges.append(np.linspace(cur, nxt, n_b + 1)[1:])
            cur = nxt; dist *= ratio
        all_e = np.concatenate(edges)
    all_e[0] = p_lo; all_e[-1] = p_hi
    check(bool(np.all(all_e[1:] > all_e[:-1])), "one_sided_edges strict increase")
    return all_e


def main():
    t_all = time.time()
    verify_trig_startup()

    lower_str = "0.9716"
    upper_str = "0.971650"
    target_lo = Fraction(upper_str)
    target_hi = Fraction(63, 64)

    k_start = float(np.nextafter(float(target_lo), -np.inf))
    k_end = float(target_hi)
    check(Fraction(k_start) <= target_lo, "k_start <= target_lo")
    check(Fraction(k_end) == target_hi, "k_end == 63/64")

    k_ref = 0.971650
    pt_min_rat = -Fraction(C_SHEAR_NUM, C_SHEAR_DEN) * (Fraction(k_end) - Fraction(k_ref))
    pt_min = float(np.nextafter(float(pt_min_rat), -np.inf))
    pt_max_rat = PI_HI_RAT - Fraction(C_SHEAR_NUM, C_SHEAR_DEN) * (Fraction(k_start) - Fraction(k_ref))
    pt_max = float(np.nextafter(float(pt_max_rat), np.inf))
    check(Fraction(pt_min) <= pt_min_rat, "pt_min covers p=0")
    check(Fraction(pt_max) >= pt_max_rat, "pt_max covers p=pi")

    pt_g_lo = 2.544
    pt_g_hi = 2.547
    pt_c = 2.545188762387113  # golden-cantorus peak at k_ref = 0.971650
    core_lo = pt_c - 2e-5
    core_hi = pt_c + 2e-5
    k_mid = 0.9722
    k_inner = 0.971695
    k_drift = 0.971850
    s0_lo, s0_hi = pt_c - 3.6e-10, pt_c + 3.2e-10
    s1_lo, s1_hi = pt_c - 1.5e-9,  pt_c + 1.5e-9
    s2_lo, s2_hi = pt_c - 2.5e-8,  pt_c + 2.0e-8
    s3_lo, s3_hi = pt_c - 5.0e-7,  pt_c + 5.0e-7
    check(pt_min < pt_g_lo < core_lo < s3_lo < s2_lo < s1_lo < s0_lo < pt_c < s0_hi < s1_hi < s2_hi < s3_hi < core_hi < pt_g_hi < pt_max, "pt order")
    check(k_start < k_inner < k_drift < k_mid < k_end, "K order")

    # Build all Stage-2 and Stage-3 initial partitions first and verify exact Fraction total-area conservation
    hi_splits = [
        (k_mid,  0.9725, 3, 5e-8, 24, 14),
        (0.9725, 0.9730, 2, 2e-7, 20, 12),
        (0.9730, 0.9740, 2, 1e-6, 16, 12),
        (0.9740, 0.9760, 1, 5e-6, 16, 10),
        (0.9760, 0.9800, 1, 3e-5, 16, 10),
        (0.9800, k_end,  1, 1e-4, 32, 10),
    ]
    check(hi_splits[0][0] == k_mid and hi_splits[-1][1] == k_end, "hi_splits endpoints")
    for i in range(len(hi_splits) - 1):
        check(hi_splits[i][1] == hi_splits[i + 1][0], "hi_splits contiguous")
    h_kl, h_kh, h_pl, h_ph = [], [], [], []
    for ka, kb, nk, mhw, cn, bps in hi_splits:
        ke = np.linspace(ka, kb, nk + 1); ke[0], ke[-1] = ka, kb
        pe = build_graded_p_edges(pt_g_lo, pt_g_hi, pt_c + 1e-7, mhw, cn, ratio=3.0, bins_per_shell=bps)
        m = len(pe) - 1
        h_kl.append(np.repeat(ke[:-1], m)); h_kh.append(np.repeat(ke[1:], m))
        h_pl.append(np.tile(pe[:-1], nk)); h_ph.append(np.tile(pe[1:], nk))
    h_kl, h_kh, h_pl, h_ph = np.concatenate(h_kl), np.concatenate(h_kh), np.concatenate(h_pl), np.concatenate(h_ph)

    pe_l = build_one_sided_edges(pt_g_lo, core_lo, core_lo, 2e-5, ratio=3.0, bins_per_shell=14)
    pe_r = build_one_sided_edges(core_hi, pt_g_hi, core_hi, 2e-5, ratio=3.0, bins_per_shell=14)
    sh_kl, sh_kh, sh_pl, sh_ph = [], [], [], []
    for ka, kb in [(k_start, 0.9718), (0.9718, k_mid)]:
        for pe in (pe_l, pe_r):
            m = len(pe) - 1
            sh_kl.append(np.full(m, ka)); sh_kh.append(np.full(m, kb))
            sh_pl.append(pe[:-1]); sh_ph.append(pe[1:])
    sh_kl, sh_kh, sh_pl, sh_ph = np.concatenate(sh_kl), np.concatenate(sh_kh), np.concatenate(sh_pl), np.concatenate(sh_ph)

    a_kl, a_kh, a_pl, a_ph = [], [], [], []
    b_kl, b_kh, b_pl, b_ph = [], [], [], []
    counts = {}

    def add_a(tag, kl_a, kh_a, pl_a, ph_a):
        a_kl.append(kl_a); a_kh.append(kh_a); a_pl.append(pl_a); a_ph.append(ph_a)
        counts[tag] = counts.get(tag, 0) + len(kl_a)

    def add_b(tag, kl_a, kh_a, pl_a, ph_a):
        b_kl.append(kl_a); b_kh.append(kh_a); b_pl.append(pl_a); b_ph.append(ph_a)
        counts[tag] = counts.get(tag, 0) + len(kl_a)

    # Shell 4: [k_start, k_mid] x ([core_lo, s3_lo] U [s3_hi, core_hi])
    pe_4l = build_one_sided_edges(core_lo, s3_lo, s3_lo, 5.0e-7, ratio=2.5, bins_per_shell=14)
    pe_4r = build_one_sided_edges(s3_hi, core_hi, s3_hi, 5.0e-7, ratio=2.5, bins_per_shell=14)
    ke_4 = np.concatenate([np.linspace(k_start, k_drift, 4)[:-1], np.linspace(k_drift, k_mid, 4)])
    ke_4[0], ke_4[-1] = k_start, k_mid
    for pe in (pe_4l, pe_4r):
        m = len(pe) - 1; nk = len(ke_4) - 1
        add_a("shell4", np.repeat(ke_4[:-1], m), np.repeat(ke_4[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk))

    # Drift band: [k_drift, k_mid] x [s3_lo, s3_hi]
    drift_bands = [
        (k_drift,  0.971920, 3, -5.0e-9,  3.0e-8, 12, 8),
        (0.971920, 0.972040, 3, +2.0e-8,  3.5e-8, 12, 8),
        (0.972040, 0.972140, 2, -1.0e-8,  4.0e-8, 10, 8),
        (0.972140, k_mid,    2, -9.0e-8,  7.0e-8, 10, 8),
    ]
    check(drift_bands[0][0] == k_drift and drift_bands[-1][1] == k_mid, "drift endpoints")
    for i in range(len(drift_bands) - 1): check(drift_bands[i][1] == drift_bands[i+1][0], "drift contig")
    for ka, kb, nk, poff, mhw, cn, bps in drift_bands:
        ke = np.linspace(ka, kb, nk + 1); ke[0], ke[-1] = ka, kb
        pe = build_graded_p_edges(s3_lo, s3_hi, pt_c + poff, mhw, cn, ratio=2.6, bins_per_shell=bps)
        m = len(pe) - 1
        add_a("drift", np.repeat(ke[:-1], m), np.repeat(ke[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk))

    # Shell 3: [k_start, k_drift] x ([s3_lo, s2_lo] U [s2_hi, s3_hi])
    pe_3l = build_one_sided_edges(s3_lo, s2_lo, s2_lo, 2.5e-8, ratio=2.4, bins_per_shell=14)
    pe_3r = build_one_sided_edges(s2_hi, s3_hi, s2_hi, 2.0e-8, ratio=2.4, bins_per_shell=14)
    ke_3 = np.concatenate([np.linspace(k_start, k_inner, 6)[:-1], np.linspace(k_inner, k_drift, 5)])
    ke_3[0], ke_3[-1] = k_start, k_drift
    for pe in (pe_3l, pe_3r):
        m = len(pe) - 1; nk = len(ke_3) - 1
        add_a("shell3", np.repeat(ke_3[:-1], m), np.repeat(ke_3[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk))

    # Upper-inner: [k_inner, k_drift] x [s2_lo, s2_hi]
    upper_in = [
        (k_inner,  0.971715, 4, -5.0e-10, 1.2e-9,  12, 9),
        (0.971715, 0.971745, 4, -1.5e-9,  1.8e-9,  12, 9),
        (0.971745, 0.971795, 4, +2.0e-9,  2.5e-9,  12, 9),
        (0.971795, k_drift,  4, -6.0e-9,  8.0e-9,  12, 9),
    ]
    check(upper_in[0][0] == k_inner and upper_in[-1][1] == k_drift, "upper_in endpoints")
    for i in range(len(upper_in) - 1): check(upper_in[i][1] == upper_in[i+1][0], "upper_in contig")
    for ka, kb, nk, poff, mhw, cn, bps in upper_in:
        ke = np.linspace(ka, kb, nk + 1); ke[0], ke[-1] = ka, kb
        pe = build_graded_p_edges(s2_lo, s2_hi, pt_c + poff, mhw, cn, ratio=2.5, bins_per_shell=bps)
        m = len(pe) - 1
        add_a("upper-in", np.repeat(ke[:-1], m), np.repeat(ke[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk))

    # Shell 2: [k_start, k_inner] x ([s2_lo, s1_lo] U [s1_hi, s2_hi])
    s2_bands = [(k_start, 0.971665, 7, 17), (0.971665, k_inner, 5, 13)]
    check(s2_bands[0][0] == k_start and s2_bands[0][1] == s2_bands[1][0] and s2_bands[1][1] == k_inner, "s2_bands contig")
    for ka, kb, nk, bps in reversed(s2_bands):
        ke = np.linspace(ka, kb, nk + 1); ke[0], ke[-1] = ka, kb
        pe_2l = build_one_sided_edges(s2_lo, s1_lo, s1_lo, 1.5e-9, ratio=2.4, bins_per_shell=bps)
        pe_2r = build_one_sided_edges(s1_hi, s2_hi, s1_hi, 1.5e-9, ratio=2.4, bins_per_shell=bps)
        for pe in (pe_2l, pe_2r):
            m = len(pe) - 1
            add_b("shell2", np.repeat(ke[:-1], m), np.repeat(ke[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk))

    # Shell 1: [k_start, k_inner] x ([s1_lo, s0_lo] U [s0_hi, s1_hi])
    s1_bands = [(k_start, 0.971660, 7, 16), (0.971660, 0.971675, 5, 13), (0.971675, k_inner, 4, 10)]
    check(s1_bands[0][0] == k_start and s1_bands[-1][1] == k_inner, "s1_bands endpoints")
    for i in range(len(s1_bands) - 1): check(s1_bands[i][1] == s1_bands[i+1][0], "s1_bands contig")
    for ka, kb, nk, bps in reversed(s1_bands):
        ke = np.linspace(ka, kb, nk + 1); ke[0], ke[-1] = ka, kb
        pe_1l = build_one_sided_edges(s1_lo, s0_lo, s0_lo, 3.6e-10, ratio=2.3, bins_per_shell=bps)
        pe_1r = build_one_sided_edges(s0_hi, s1_hi, s0_hi, 3.2e-10, ratio=2.3, bins_per_shell=bps)
        for pe in (pe_1l, pe_1r):
            m = len(pe) - 1
            add_b("shell1", np.repeat(ke[:-1], m), np.repeat(ke[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk))

    # Shell 0 (peak needle): [k_start, k_inner] x [s0_lo, s0_hi]
    ult_bands = [
        (k_start,  0.9716525, 7, +2.0e-11, 5.0e-11, 14, 11),
        (0.9716525, 0.9716550, 5, +4.0e-11, 5.0e-11, 12, 10),
        (0.9716550, 0.9716580, 4, +3.0e-11, 5.5e-11, 10,  9),
        (0.9716580, 0.9716620, 4, -1.0e-11, 7.0e-11, 10,  9),
        (0.9716620, 0.9716680, 5, -1.2e-10, 1.0e-10, 10,  9),
        (0.9716680, 0.9716780, 5, -1.4e-10, 1.3e-10, 10,  9),
        (0.9716780, k_inner,   5, +8.0e-11, 1.4e-10, 10,  9),
    ]
    check(ult_bands[0][0] == k_start and ult_bands[-1][1] == k_inner, "ult_bands endpoints")
    for i in range(len(ult_bands) - 1): check(ult_bands[i][1] == ult_bands[i+1][0], "ult_bands contig")
    for ka, kb, nk, poff, mhw, cn, bps in reversed(ult_bands):
        ke = np.linspace(ka, kb, nk + 1); ke[0], ke[-1] = ka, kb
        pe = build_graded_p_edges(s0_lo, s0_hi, pt_c + poff, mhw, cn, ratio=2.3, bins_per_shell=bps)
        m = len(pe) - 1
        add_b("shell0", np.repeat(ke[:-1], m), np.repeat(ke[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk))

    akl, akh, apl, aph = np.concatenate(a_kl), np.concatenate(a_kh), np.concatenate(a_pl), np.concatenate(a_ph)
    bkl, bkh, bpl, bph = np.concatenate(b_kl), np.concatenate(b_kh), np.concatenate(b_pl), np.concatenate(b_ph)

    # Exact rational total-area conservation check across all disjoint Stage 1+2+3 regions
    area_s1 = (Fraction(k_end) - Fraction(k_start)) * ((Fraction(pt_g_lo) - Fraction(pt_min)) + (Fraction(pt_max) - Fraction(pt_g_hi)))
    area_s2 = exact_rect_area(h_kl, h_kh, h_pl, h_ph) + exact_rect_area(sh_kl, sh_kh, sh_pl, sh_ph)
    area_s3 = exact_rect_area(akl, akh, apl, aph) + exact_rect_area(bkl, bkh, bpl, bph)
    area_full = (Fraction(k_end) - Fraction(k_start)) * (Fraction(pt_max) - Fraction(pt_min))
    check(area_s1 + area_s2 + area_s3 == area_full, "exact total area conservation")

    total = 0
    total += certify_tm1_region(k_start, k_end, pt_min, pt_g_lo, k_ref, init_k=4, init_p=1024, max_iter=500)
    total += certify_tm1_region(k_start, k_end, pt_g_hi, pt_max, k_ref, init_k=4, init_p=512, max_iter=500)
    total += certify_f64_tm2_bfs(h_kl, h_kh, h_pl, h_ph, k_ref, max_iter=2500, label="TM2-hiK")
    total += certify_f64_tm2_bfs(sh_kl, sh_kh, sh_pl, sh_ph, k_ref, max_iter=2500, label="TM2-shoulders")
    print(f"Stage-3A mid={len(akl)}, Stage-3B core={len(bkl)} ({counts})", file=sys.stderr, flush=True)
    total += certify_dd0_tm5_pf2_mega(akl, akh, apl, aph, k_ref, max_iter=16000, batch_size=2400)
    total += certify_dd0_tm5_pf2_mega(bkl, bkh, bpl, bph, k_ref, max_iter=46000, batch_size=2400)

    print(f"TOTAL CERTIFIED over [{upper_str}, 63/64]: boxes={total}, elapsed={time.time()-t_all:.2f}s", file=sys.stderr, flush=True)
    print(json.dumps({"interval": [lower_str, upper_str]}))


if __name__ == "__main__":
    main()
