#!/usr/bin/env python3
"""
Certified converse-KAM proof for the Chirikov-Taylor standard map:
    T_K(theta, p) = (theta + p' mod 2*pi, p'),   p' = p + K * sin(theta).
Proves no rotational invariant circles exist for all K >= 0.971640 (combining
this certified proof on [0.971640, 63/64] with MacKay-Percival (1985) on
K >= 63/64).

Architecture:
  Stage 1: f64 TM1 + QR outer cylinder cover (|pt - pt_c| > 1.5e-3, max_k <= 500)
  Stage 2: f64 TM2 + QR intermediate cover (K >= 0.9722 or |pt - pt_c| > 2e-5, max_k <= 2500)
  Stage 3: Unified Continuous-Refill Stream Engine using DD0-TM6 (orbit, 27 coeffs)
           + TM5 (tangent, 20 coeffs) + Single Shared PF4 (14 rows)
           + exact degree-4 phi-renormalization + exact concave-quadratic vt bound.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import json
import sys
import time
from collections import deque
from fractions import Fraction
import numpy as np


def check(cond, msg):
    if not cond:
        raise RuntimeError(f"Certification check failed: {msg}")


U_ROUNDOFF = 2.0**-53
UP_MUL = 1.0 + 2.0**-45
DOWN_MUL = 1.0 - 2.0**-47
SUBNORM_PAD = 1e-290
SPLIT = 134217729.0  # 2**27 + 1 (exact Dekker split constant)

INV6_FL = 1.0 / 6.0
INV24_FL = 1.0 / 24.0
INV120_FL = 1.0 / 120.0
INV720_FL = 1.0 / 720.0
INV6_UP = float(np.nextafter(INV6_FL, np.inf))
INV24_UP = float(np.nextafter(INV24_FL, np.inf))
INV120_UP = float(np.nextafter(INV120_FL, np.inf))
INV720_UP = float(np.nextafter(INV720_FL, np.inf))
INV5040_UP = float(np.nextafter(1.0 / 5040.0, np.inf))

# Exact dyadic shear tracking the golden cantorus ridge across [0.971640, 0.9722]:
#   p = pt + C_SHEAR * (K - k_ref)
C_SHEAR_NUM = 2023383
C_SHEAR_DEN = 1 << 24
C_SHEAR = C_SHEAR_NUM / C_SHEAR_DEN


def split_val(a):
    t = SPLIT * a
    hi = t - (t - a)
    return hi, a - hi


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
    ph, pl = two_prod_ps(a, ah, al, b, bh, bl)
    return two_sum(ph, pl + a * b_lo + a_lo * b)


def build_pi_and_trig_table():
    """Build exact Machin pi and N=8192 trig table in pure integer arithmetic (zero libm)."""
    S = 1 << 160

    def atan_inv_int(m, scale):
        term = scale // m
        total = term
        k = 1
        m2 = m * m
        while term > 0:
            term //= m2
            if term == 0:
                break
            d = 2 * k + 1
            if k & 1:
                total -= term // d
            else:
                total += term // d
            k += 1
        return total

    pi_int = 16 * atan_inv_int(5, S) - 4 * atan_inv_int(239, S)
    pi_hi_rat = Fraction(pi_int + 2048, S)
    tpi_int = 2 * pi_int

    def int_to_dd(val, scale):
        hi = float(Fraction(val, scale))
        hi_f = Fraction(hi)
        rem = Fraction(val, scale) - hi_f
        lo = float(rem)
        return hi, lo

    pi_hi, pi_lo = int_to_dd(pi_int, S)
    tpi_hi, tpi_lo = int_to_dd(tpi_int, S)

    def sin_cos_int(x_int, scale):
        s_sum = x_int
        c_sum = scale
        t_c = scale
        t_s = x_int
        k = 1
        while True:
            t_c = (t_c * x_int) // scale
            t_c = (t_c * x_int) // scale
            t_c //= (2 * k - 1) * (2 * k)
            t_s = (t_s * x_int) // scale
            t_s = (t_s * x_int) // scale
            t_s //= (2 * k) * (2 * k + 1)
            if t_c == 0 and t_s == 0:
                break
            if k & 1:
                c_sum -= t_c
                s_sum -= t_s
            else:
                c_sum += t_c
                s_sum += t_s
            k += 1
        return s_sum, c_sum

    N = 8192
    h_int = tpi_int // N
    s_h, c_h = sin_cos_int(h_int, S)
    s_cur = np.empty(N + 1, dtype=object)
    c_cur = np.empty(N + 1, dtype=object)
    s_cur[0] = 0
    c_cur[0] = S
    qN = N // 4
    sh_i = s_h
    ch_i = c_h
    for j in range(1, qN):
        sv = (s_cur[j - 1] * ch_i + c_cur[j - 1] * sh_i + (S >> 1)) // S
        cv = (c_cur[j - 1] * ch_i - s_cur[j - 1] * sh_i + (S >> 1)) // S
        s_cur[j] = sv
        c_cur[j] = cv
    s_cur[qN] = S
    c_cur[qN] = 0
    for j in range(1, qN):
        s_cur[qN + j] = c_cur[j]
        c_cur[qN + j] = -s_cur[j]
    s_cur[2 * qN] = 0
    c_cur[2 * qN] = -S
    for j in range(1, 2 * qN):
        s_cur[2 * qN + j] = -s_cur[j]
        c_cur[2 * qN + j] = -c_cur[j]
    s_cur[N] = 0
    c_cur[N] = S

    for idx_chk in (qN, qN // 2):
        s_dir, c_dir = sin_cos_int(idx_chk * h_int, S)
        check(abs(s_cur[idx_chk] - s_dir) < (1 << 40), "trig table sin accuracy")
        check(abs(c_cur[idx_chk] - c_dir) < (1 << 40), "trig table cos accuracy")
    check(abs((Fraction(pi_hi) + Fraction(pi_lo)) - Fraction(pi_int, S)) < Fraction(1, 1 << 103), "pi DD accuracy")
    check(abs((Fraction(tpi_hi) + Fraction(tpi_lo)) - Fraction(tpi_int, S)) < Fraction(1, 1 << 102), "2pi DD accuracy")

    S_f = float(S)
    inv_S = 1.0 / S_f
    S2 = 1 << 53
    shift_hi = 160 - 53

    tab_ah = np.empty(N + 1, dtype=np.float64)
    tab_al = np.empty(N + 1, dtype=np.float64)
    tab_sh = np.empty(N + 1, dtype=np.float64)
    tab_sl = np.empty(N + 1, dtype=np.float64)
    tab_ch = np.empty(N + 1, dtype=np.float64)
    tab_cl = np.empty(N + 1, dtype=np.float64)

    for j in range(N + 1):
        aj = j * h_int
        ah = float(aj) * inv_S
        ah_int = int(Fraction(ah) * S)
        al = float(aj - ah_int) * inv_S
        tab_ah[j] = ah
        tab_al[j] = al

        sj = s_cur[j]
        sh = float(sj >> shift_hi) / float(S2)
        sh_int = int(Fraction(sh) * S)
        sl = float((sj - sh_int) >> (shift_hi - 54)) / float(1 << 107)
        tab_sh[j] = sh
        tab_sl[j] = sl

        cj = c_cur[j]
        ch = float(cj >> shift_hi) / float(S2)
        ch_int = int(Fraction(ch) * S)
        cl = float((cj - ch_int) >> (shift_hi - 54)) / float(1 << 107)
        tab_ch[j] = ch
        tab_cl[j] = cl

    tab_sh_h, tab_sh_l = split_val(tab_sh)
    tab_ch_h, tab_ch_l = split_val(tab_ch)
    s2h, s2l = dd_mul_ps(tab_sh, tab_sh_h, tab_sh_l, tab_sl, tab_sh, tab_sh_h, tab_sh_l, tab_sl)
    c2h, c2l = dd_mul_ps(tab_ch, tab_ch_h, tab_ch_l, tab_cl, tab_ch, tab_ch_h, tab_ch_l, tab_cl)
    u_h, u_l = dd_add(s2h, s2l, c2h, c2l)
    e_h, e_l = dd_sub(u_h, u_l, np.ones(N + 1), np.zeros(N + 1))
    check(float(np.max(np.abs(e_h) + np.abs(e_l))) < 1e-27, "trig table unitarity across all 8193 entries")
    inv_h = float(N) / tpi_hi
    return (
        pi_hi_rat, pi_hi, pi_lo, tpi_hi, tpi_lo, inv_h,
        tab_ah, tab_al, tab_sh, tab_sl, tab_ch, tab_cl,
        tab_sh_h, tab_sh_l, tab_ch_h, tab_ch_l,
    )


(
    PI_HI_RAT, PI_HI, PI_LO, TPI_HI, TPI_LO, INV_H,
    TAB_AH, TAB_AL, TAB_SH, TAB_SL, TAB_CH, TAB_CL,
    TAB_SH_H, TAB_SH_L, TAB_CH_H, TAB_CH_L,
) = build_pi_and_trig_table()

TRIG_DD_ERR = 1e-26
TRIG_F64_ERR = 1e-13


def trig_center_f64(t0):
    idx = np.rint(t0 * INV_H).astype(np.int64)
    if np.any((idx < 0) | (idx > 8192)):
        raise RuntimeError("trig_center_f64 index out of certified range.")
    r = t0 - TAB_AH[idx]
    if np.any(np.abs(r) > 0.00042):
        raise RuntimeError("trig_center_f64 reduced angle out of certified range.")
    r2 = r * r
    sr = r * (1.0 - INV6_FL * r2)
    omc = 0.5 * r2
    sah = TAB_SH[idx]; cah = TAB_CH[idx]
    return sah + (cah * sr - sah * omc), cah - (sah * sr + cah * omc)


def trig_center_dd(th, tl):
    idx = np.rint(th * INV_H).astype(np.int64)
    if np.any((idx < 0) | (idx > 8192)):
        raise RuntimeError("trig_center_dd index out of certified range.")
    ah = TAB_AH[idx]; al = TAB_AL[idx]
    sah = TAB_SH[idx]; sal = TAB_SL[idx]
    cah = TAB_CH[idx]; cal = TAB_CL[idx]
    sah_h = TAB_SH_H[idx]; sah_l = TAB_SH_L[idx]
    cah_h = TAB_CH_H[idx]; cah_l = TAB_CH_L[idx]

    rh, rl = dd_sub(th, tl, ah, al)
    if np.any((np.abs(rh) > 0.00042) | (np.abs(rl) > 1e-19)):
        raise RuntimeError("trig_center_dd reduced angle out of certified range.")

    rh_h, rh_l = split_val(rh)
    r2h, r2l = two_prod_ps(rh, rh_h, rh_l, rh, rh_h, rh_l)
    r2l = r2l + 2.0 * rh * rl

    sr_h = rh
    sr_l = rl + rh * r2h * (-INV6_FL + r2h * INV120_FL)
    omc_h = 0.5 * r2h
    omc_l = 0.5 * r2l + r2h * r2h * (-INV24_FL + r2h * INV720_FL)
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
        xf = Fraction(float(x))
        s_ref = xf; c_ref = Fraction(1); term = Fraction(1); x2 = xf * xf
        for k in range(1, 35):
            term = -term * x2 / ((2 * k - 1) * (2 * k))
            c_ref += term
            s_ref += term * xf / (2 * k + 1)
        check(abs((Fraction(float(sh_[i])) + Fraction(float(sl_[i]))) - s_ref) < Fraction(1, 10**26), f"DD sin pt {i}")
        check(abs((Fraction(float(ch_[i])) + Fraction(float(cl_[i]))) - c_ref) < Fraction(1, 10**26), f"DD cos pt {i}")
        check(abs(Fraction(float(s64[i])) - s_ref) < Fraction(1, 10**13), f"f64 sin pt {i}")
        check(abs(Fraction(float(c64[i])) - c_ref) < Fraction(1, 10**13), f"f64 cos pt {i}")


def exact_rect_area(kl, kh, pl, ph):
    total = Fraction(0)
    for a, b, c, d in zip(kl.tolist(), kh.tolist(), pl.tolist(), ph.tolist()):
        check(b > a and d > c, "non-empty positive box")
        total += (Fraction(b) - Fraction(a)) * (Fraction(d) - Fraction(c))
    return total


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


def _init_pf4_boxes(kl, kh, pl, ph, k_ref, c0_h, U, UP, SUB):
    """Initialize DD center + TM6/TM5 + Shared PF4 state for a batch of n boxes."""
    n = len(kl)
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

    p_hi = np.zeros((27, n)); p_hi[0] = c0_h*dk; p_hi[1] = dpt
    t0h = np.full(n, PI_HI); t0l = np.full(n, PI_LO); t_hi = np.zeros((27, n))
    q1 = np.ones(n); q2 = np.zeros(n)
    sx = np.zeros((14, n)); sy = np.zeros((14, n))
    r1 = np.full(n, 2.0**-100); r2 = (2.0*U*abs(c0_h)*dk + 1e-29)*UP + SUB

    vt0h = np.ones(n); vt0l = np.zeros(n); vt_hi = np.zeros((20, n))
    vp0h = 0.5*k0h; vp0l = 0.5*k0l; vp_hi = np.zeros((20, n)); vp_hi[0] = 0.5*dk
    vr1 = np.full(n, 1e-29); vr2 = np.full(n, 1e-29)
    return (k0h, k0l, k0_hh, k0_hl, dk, p0h, p0l, p_hi, t0h, t0l, t_hi,
            q1, q2, sx, sy, r1, r2, vt0h, vt0l, vt_hi, vp0h, vp0l, vp_hi, vr1, vr2)


def _compute_tm6_powers(t_hi, q, c, f, g, h):
    """Exact unrolled powers P^2..P^6 up to deg 6 for P = t_hi[0:27] (zero extra allocations)."""
    t1 = t_hi[0]; t2 = t_hi[1]; t3 = t_hi[2]; t4 = t_hi[3]; t5 = t_hi[4]
    t1_2 = 2.0*t1; t2_2 = 2.0*t2; t3_2 = 2.0*t3; t4_2 = 2.0*t4; t5_2 = 2.0*t5

    # q = P^2 (deg 2..6, indices 0..24 corresponding to global 2..26)
    # deg 2 [0:3]
    q[0] = t1*t1; q[1] = t1_2*t2; q[2] = t2*t2
    # deg 3 [3:7] = 2*P1*P2
    q[3:6] = t1_2*t_hi[2:5]; q[6] = 0.0; q[4:7] += t2_2*t_hi[2:5]
    # deg 4 [7:12] = 2*P1*P3 + P2*P2
    q[7:11] = t1_2*t_hi[5:9]; q[11] = 0.0; q[8:12] += t2_2*t_hi[5:9]
    q[7] += t3*t3; q[8] += t3_2*t4; q[9] += t3_2*t5 + t4*t4; q[10] += t4_2*t5; q[11] += t5*t5
    # deg 5 [12:18] = 2*P1*P4 + 2*P2*P3
    q[12:17] = t1_2*t_hi[9:14]; q[17] = 0.0; q[13:18] += t2_2*t_hi[9:14]
    q[12:16] += t3_2*t_hi[5:9]; q[13:17] += t4_2*t_hi[5:9]; q[14:18] += t5_2*t_hi[5:9]
    # deg 6 [18:25] = 2*P1*P5 + 2*P2*P4 + P3*P3
    q[18:24] = t1_2*t_hi[14:20]; q[24] = 0.0; q[19:25] += t2_2*t_hi[14:20]
    q[18:23] += t3_2*t_hi[9:14]; q[19:24] += t4_2*t_hi[9:14]; q[20:25] += t5_2*t_hi[9:14]
    t6 = t_hi[5]; t7 = t_hi[6]; t8 = t_hi[7]; t9 = t_hi[8]
    q[18] += t6*t6; q[19] += 2.0*t6*t7; q[20] += 2.0*t6*t8 + t7*t7
    q[21] += 2.0*(t6*t9 + t7*t8); q[22] += 2.0*t7*t9 + t8*t8; q[23] += 2.0*t8*t9; q[24] += t9*t9

    # c = P^3 = P * q (deg 3..6, indices 0..21 corresponding to global 5..26)
    # deg 3 [0:4] = P1*q2
    c[0:3] = t1*q[0:3]; c[3] = 0.0; c[1:4] += t2*q[0:3]
    # deg 4 [4:9] = P1*q3 + P2*q2
    c[4:8] = t1*q[3:7]; c[8] = 0.0; c[5:9] += t2*q[3:7]
    c[4:7] += t3*q[0:3]; c[5:8] += t4*q[0:3]; c[6:9] += t5*q[0:3]
    # deg 5 [9:15] = P1*q4 + P2*q3 + P3*q2
    c[9:14] = t1*q[7:12]; c[14] = 0.0; c[10:15] += t2*q[7:12]
    c[9:13] += t3*q[3:7]; c[10:14] += t4*q[3:7]; c[11:15] += t5*q[3:7]
    c[9:13] += q[0]*t_hi[5:9]; c[10:14] += q[1]*t_hi[5:9]; c[11:15] += q[2]*t_hi[5:9]
    # deg 6 [15:22] = P1*q5 + P2*q4 + P3*q3 + P4*q2
    c[15:21] = t1*q[12:18]; c[21] = 0.0; c[16:22] += t2*q[12:18]
    c[15:20] += t3*q[7:12]; c[16:21] += t4*q[7:12]; c[17:22] += t5*q[7:12]
    c[15:19] += q[3]*t_hi[5:9]; c[16:20] += q[4]*t_hi[5:9]; c[17:21] += q[5]*t_hi[5:9]; c[18:22] += q[6]*t_hi[5:9]
    c[15:20] += q[0]*t_hi[9:14]; c[16:21] += q[1]*t_hi[9:14]; c[17:22] += q[2]*t_hi[9:14]

    # f = P^4 = q * q (deg 4..6, indices 0..17 corresponding to global 9..26)
    q0 = q[0]; q1_ = q[1]; q2_ = q[2]; q0_2 = 2.0*q0; q1_2 = 2.0*q1_; q2_2 = 2.0*q2_
    # deg 4 [0:5] = q2*q2
    f[0] = q0*q0; f[1] = q0_2*q1_; f[2] = q0_2*q2_ + q1_*q1_; f[3] = q1_2*q2_; f[4] = q2_*q2_
    # deg 5 [5:11] = 2*q2*q3
    f[5:9] = q0_2*q[3:7]; f[9] = 0.0; f[10] = 0.0; f[6:10] += q1_2*q[3:7]; f[7:11] += q2_2*q[3:7]
    # deg 6 [11:18] = 2*q2*q4 + q3*q3
    f[11:16] = q0_2*q[7:12]; f[16] = 0.0; f[17] = 0.0; f[12:17] += q1_2*q[7:12]; f[13:18] += q2_2*q[7:12]
    q3_ = q[3]; q4_ = q[4]; q5_ = q[5]; q6_ = q[6]
    f[11] += q3_*q3_; f[12] += 2.0*q3_*q4_; f[13] += 2.0*q3_*q5_ + q4_*q4_
    f[14] += 2.0*(q3_*q6_ + q4_*q5_); f[15] += 2.0*q4_*q6_ + q5_*q5_; f[16] += 2.0*q5_*q6_; f[17] += q6_*q6_

    # g = P^5 = P * f (deg 5..6, indices 0..12 corresponding to global 14..26)
    # deg 5 [0:6] = P1*f4
    g[0:5] = t1*f[0:5]; g[5] = 0.0; g[1:6] += t2*f[0:5]
    # deg 6 [6:13] = P1*f5 + P2*f4
    g[6:12] = t1*f[5:11]; g[12] = 0.0; g[7:13] += t2*f[5:11]
    g[6:11] += t3*f[0:5]; g[7:12] += t4*f[0:5]; g[8:13] += t5*f[0:5]

    # h = P^6 = q2 * f4 (deg 6, indices 0..6 corresponding to global 20..26)
    h[0:5] = q0*f[0:5]; h[5] = 0.0; h[6] = 0.0; h[1:6] += q1_*f[0:5]; h[2:7] += q2_*f[0:5]


def _verify_tm6_powers_startup():
    """Verify exact unrolled TM6 powers against direct polynomial evaluation at test points."""
    t_hi = (((np.arange(27 * 4).reshape(27, 4) * 17 + 5) % 23) - 11.0) * 0.005
    q = np.empty((25, 4)); c = np.empty((22, 4)); f = np.empty((18, 4)); g = np.empty((13, 4)); h = np.empty((7, 4))
    _compute_tm6_powers(t_hi, q, c, f, g, h)
    # Compare against exact Cauchy convolution on monomials (x, y)
    monos = []
    for d in range(1, 7):
        for b in range(d + 1):
            monos.append((d - b, b))
    idx_map = {m: i for i, m in enumerate(monos)}
    def mul_ref(A, offA, B, offB, dmin, dmax):
        out = np.zeros((sum(d + 1 for d in range(dmin, dmax + 1)), 4))
        offO = sum(d + 1 for d in range(1, dmin))
        for i in range(A.shape[0]):
            ax, ay = monos[i + offA]
            for j in range(B.shape[0]):
                bx, by = monos[j + offB]
                if ax + ay + bx + by <= dmax:
                    out[idx_map[(ax + bx, ay + by)] - offO] += A[i] * B[j]
        return out
    q_ref = mul_ref(t_hi, 0, t_hi, 0, 2, 6)
    c_ref = mul_ref(t_hi, 0, q_ref, 2, 3, 6)
    f_ref = mul_ref(q_ref, 2, q_ref, 2, 4, 6)
    g_ref = mul_ref(t_hi, 0, f_ref, 9, 5, 6)
    h_ref = mul_ref(q_ref, 2, f_ref, 9, 6, 6)
    check(float(np.max(np.abs(q - q_ref))) < 1e-15, "TM6 q accuracy")
    check(float(np.max(np.abs(c - c_ref))) < 1e-15, "TM6 c accuracy")
    check(float(np.max(np.abs(f - f_ref))) < 1e-15, "TM6 f accuracy")
    check(float(np.max(np.abs(g - g_ref))) < 1e-15, "TM6 g accuracy")
    check(float(np.max(np.abs(h - h_ref))) < 1e-15, "TM6 h accuracy")


def certify_dd0_tm6_pf4_stream(kl_in, kh_in, pl_in, ph_in, k_ref, max_iter_arr, tag_arr=None, slot_size=2048):
    """
    Unified Continuous Slot-Refill Stage-3 Engine:
      - DD0-TM6 (27 orbit) + TM5 (20 tangent) + Single Shared PF4 (14 rows)
      - Exact degree-4 phi-renormalization + exact concave-quadratic vt upper bound
      - Unrolled degree-sliced polynomial products (zero function-call overhead)
    """
    t_start = time.time()
    U, UP, DN, SUB = U_ROUNDOFF, UP_MUL, DOWN_MUL, SUBNORM_PAD
    c0_h = C_SHEAR
    tpi_hh, tpi_hl = split_val(TPI_HI); tpi_lh, tpi_ll = split_val(TPI_LO)

    if tag_arr is None:
        tag_arr = np.zeros(len(kl_in), dtype=np.int64)
    queue = deque(zip(kl_in.tolist(), kh_in.tolist(), pl_in.tolist(), ph_in.tolist(), max_iter_arr.tolist(), tag_arr.tolist()))
    total_started = 0
    total_killed = 0
    total_split = 0
    max_k_used = 0
    total_box_steps = 0
    n_iter_loops = 0
    tag_bsteps = {}
    tag_splits = {}
    tag_kills = {}

    def pop_batch(count):
        k = min(count, len(queue))
        bkl = np.empty(k); bkh = np.empty(k); bpl = np.empty(k); bph = np.empty(k)
        bmi = np.empty(k, dtype=np.int64); btg = np.empty(k, dtype=np.int64)
        for i in range(k):
            a, b, c, d, mi, tg = queue.popleft()
            bkl[i] = a; bkh[i] = b; bpl[i] = c; bph[i] = d; bmi[i] = mi; btg[i] = tg
        return bkl, bkh, bpl, bph, bmi, btg

    prev = np.seterr(over="ignore", invalid="ignore")
    try:
        s_kl, s_kh, s_pl, s_ph, s_mi, s_tg = pop_batch(slot_size)
        n = len(s_kl); total_started += n
        (k0h, k0l, k0_hh, k0_hl, dk, p0h, p0l, p_hi, t0h, t0l, t_hi,
         q1, q2, sx, sy, r1, r2, vt0h, vt0l, vt_hi, vp0h, vp0l, vp_hi, vr1, vr2) = _init_pf4_boxes(
            s_kl, s_kh, s_pl, s_ph, k_ref, c0_h, U, UP, SUB
        )
        age = np.zeros(n, dtype=np.int64)
        max_sk = np.zeros(n); max_sp = np.zeros(n)
        alive = np.ones(n, dtype=bool); n_dead = 0
        q = np.empty((25, n)); c = np.empty((22, n)); f = np.empty((18, n)); g = np.empty((13, n)); h = np.empty((7, n))

        while n > 0:
            n_iter_loops += 1
            total_box_steps += (n - n_dead)

            s0h, s0l, c0h, c0l = trig_center_dd(t0h, t0l)
            s0 = s0h; c0_t = c0h

            abs_sx = np.abs(sx)
            s1_x = abs_sx[0] + abs_sx[1]
            s2_x = abs_sx[2:5].sum(axis=0)
            s3_x = abs_sx[5:9].sum(axis=0)
            s4_x = abs_sx[9:14].sum(axis=0)
            s_x_tot = s1_x + s2_x + s3_x + s4_x
            tr = ((np.abs(q1) + s_x_tot)*r1 + np.abs(q2)*r2)*UP + SUB

            abs_t = np.abs(t_hi)
            d1 = (abs_t[0] + abs_t[1])*UP
            d2 = abs_t[2:5].sum(axis=0)*UP
            d3 = abs_t[5:9].sum(axis=0)*UP
            d4 = abs_t[9:14].sum(axis=0)*UP
            d5 = abs_t[14:20].sum(axis=0)*UP
            d6 = abs_t[20:27].sum(axis=0)*UP
            d56 = d5 + d6; d456 = d4 + d56; d3456 = d3 + d456; d23456 = d2 + d3456
            d_poly = (d1 + d23456)*UP + SUB
            rad_t = (d_poly + tr)*UP + SUB

            c2_2 = d1*d1; c2_3 = 2.0*d1*d2; c2_4 = 2.0*d1*d3 + d2*d2
            c2_5 = 2.0*(d1*d4 + d2*d3); c2_6 = 2.0*(d1*d5 + d2*d4) + d3*d3
            ov2 = (2.0*d1*d6 + 2.0*d2*d56 + 2.0*d3*d456 + d456*d456)*UP + SUB
            c3_3 = c2_2*d1; c3_4 = c2_2*d2 + c2_3*d1; c3_5 = c2_2*d3 + c2_3*d2 + c2_4*d1
            c3_6 = c2_2*d4 + c2_3*d3 + c2_4*d2 + c2_5*d1
            ov3 = (c2_2*d56 + c2_3*d456 + c2_4*d3456 + c2_5*d23456 + (c2_6+ov2)*d_poly)*UP + SUB
            c4_4 = c3_3*d1; c4_5 = c3_3*d2 + c3_4*d1; c4_6 = c3_3*d3 + c3_4*d2 + c3_5*d1
            ov4 = (c3_3*d456 + c3_4*d3456 + c3_5*d23456 + (c3_6+ov3)*d_poly)*UP + SUB
            c5_5 = c4_4*d1; c5_6 = c4_4*d2 + c4_5*d1
            ov5 = (c4_4*d3456 + c4_5*d23456 + (c4_6+ov4)*d_poly)*UP + SUB
            c6_6 = c5_5*d1
            ov6 = (c5_5*d23456 + (c5_6+ov5)*d_poly)*UP + SUB

            dp2 = d_poly*d_poly; dp3 = dp2*d_poly; dp4 = dp2*dp2
            rem_trig_p = (TRIG_DD_ERR*(1.0 + d_poly + 0.5*dp2 + INV6_UP*dp3 + INV24_UP*dp4 + INV120_UP*dp3*dp2 + INV720_UP*dp3*dp3)
                          + INV5040_UP*dp4*dp3)*UP + SUB

            _compute_tm6_powers(t_hi, q, c, f, g, h)

            s0_hh, s0_hl = split_val(s0h); c0_hh, c0_hl = split_val(c0h)
            ct_hi = (-s0)*t_hi[0:20]
            ct_hi[2:20]  -= (0.5*c0_t)*q[0:18]
            ct_hi[5:20]  += (INV6_FL*s0)*c[0:15]
            ct_hi[9:20]  += (INV24_FL*c0_t)*f[0:11]
            ct_hi[14:20] -= (INV120_FL*s0)*g[0:6]

            abs_s0 = np.abs(s0); abs_c0 = np.abs(c0_t)
            sin_xi_bnd = np.minimum(1.0, abs_s0 + rad_t + TRIG_DD_ERR)
            cos_d6 = (abs_s0*d6 + 0.5*abs_c0*(c2_6+ov2) + INV6_UP*abs_s0*(c3_6+ov3) + INV24_UP*abs_c0*(c4_6+ov4)
                      + INV120_UP*abs_s0*(c5_6+ov5) + INV720_UP*abs_c0*(c6_6+ov6))
            poly_hi_s = d23456 + c2_2+c2_3+c2_4+c2_5+c2_6 + c3_3+c3_4+c3_5+c3_6 + c4_4+c4_5+c4_6 + c5_5+c5_6 + c6_6
            poly_d = d1 + poly_hi_s
            cos_poly_err = (cos_d6 + rem_trig_p + 128.0*U*poly_d + 1e-29)*UP + SUB
            cos_rem = (sin_xi_bnd*tr + cos_poly_err)*UP + SUB

            kc0h, kc0l = dd_mul_ps(k0h, k0_hh, k0_hl, k0l, c0h, c0_hh, c0_hl, c0l); kc0 = kc0h
            kc_hi = k0h*ct_hi
            kc_hi[0] += dk*c0_t; kc_hi[2:4] += dk*ct_hi[0:2]; kc_hi[5:8] += dk*ct_hi[2:5]
            kc_hi[9:13] += dk*ct_hi[5:9]; kc_hi[14:19] += dk*ct_hi[9:14]
            kc_ho = dk*np.abs(ct_hi[14:20]).sum(axis=0)
            kc_fl = 128.0*U*((k0h+dk)*poly_d + dk) + 1e-29
            kc_rem = (kc_ho + (k0h+dk)*cos_rem + kc_fl)*UP + SUB

            abs_kc = np.abs(kc_hi)
            kc1s = abs_kc[0]+abs_kc[1]; kc2s = abs_kc[2:5].sum(axis=0); kc3s = abs_kc[5:9].sum(axis=0)
            kc4s = abs_kc[9:14].sum(axis=0); kc5s = abs_kc[14:20].sum(axis=0)
            dc_rem_o = (np.abs(kc0l) + kc5s + kc_ho + (k0h+dk)*cos_poly_err + kc_fl)*UP + SUB
            dc_rem_v = (dc_rem_o + (k0h+dk)*sin_xi_bnd*tr)*UP + SUB

            # Unrolled TM5 tangent product pr_hi = (kc0 + kc_hi) * (vt0 + vt_hi) up to deg 5
            kc0_hh, kc0_hl = split_val(kc0h); vt0_hh, vt0_hl = split_val(vt0h)
            pr0h, pr0l = dd_mul_ps(kc0h, kc0_hh, kc0_hl, kc0l, vt0h, vt0_hh, vt0_hl, vt0l); vt0 = vt0h
            pr_hi = kc0*vt_hi + kc_hi*vt0
            k0_c = kc_hi[0]; k1_c = kc_hi[1]; v0_c = vt_hi[0]; v1_c = vt_hi[1]
            # deg 2: (1,1)
            pr_hi[2:4] += k0_c*vt_hi[0:2]; pr_hi[3:5] += k1_c*vt_hi[0:2]
            # deg 3: (1,2) + (2,1)
            pr_hi[5:8] += k0_c*vt_hi[2:5]; pr_hi[6:9] += k1_c*vt_hi[2:5]
            pr_hi[5:8] += v0_c*kc_hi[2:5]; pr_hi[6:9] += v1_c*kc_hi[2:5]
            # deg 4: (1,3) + (3,1) + (2,2)
            pr_hi[9:13] += k0_c*vt_hi[5:9]; pr_hi[10:14] += k1_c*vt_hi[5:9]
            pr_hi[9:13] += v0_c*kc_hi[5:9]; pr_hi[10:14] += v1_c*kc_hi[5:9]
            pr_hi[9:12] += kc_hi[2]*vt_hi[2:5]; pr_hi[10:13] += kc_hi[3]*vt_hi[2:5]; pr_hi[11:14] += kc_hi[4]*vt_hi[2:5]
            # deg 5: (1,4) + (4,1) + (2,3) + (3,2)
            pr_hi[14:19] += k0_c*vt_hi[9:14]; pr_hi[15:20] += k1_c*vt_hi[9:14]
            pr_hi[14:19] += v0_c*kc_hi[9:14]; pr_hi[15:20] += v1_c*kc_hi[9:14]
            pr_hi[14:18] += kc_hi[2]*vt_hi[5:9]; pr_hi[15:19] += kc_hi[3]*vt_hi[5:9]; pr_hi[16:20] += kc_hi[4]*vt_hi[5:9]
            pr_hi[14:18] += vt_hi[2]*kc_hi[5:9]; pr_hi[15:19] += vt_hi[3]*kc_hi[5:9]; pr_hi[16:20] += vt_hi[4]*kc_hi[5:9]

            abs_vt = np.abs(vt_hi)
            vt1s = abs_vt[0]+abs_vt[1]; vt2s = abs_vt[2:5].sum(axis=0); vt3s = abs_vt[5:9].sum(axis=0)
            vt4s = abs_vt[9:14].sum(axis=0); vt5s = abs_vt[14:20].sum(axis=0)
            prod_ho = (kc1s*vt5s + kc2s*(vt4s+vt5s) + kc3s*(vt3s+vt4s+vt5s) + kc4s*(vt2s+vt3s+vt4s+vt5s) + kc5s*(vt1s+vt2s+vt3s+vt4s+vt5s))*UP
            vt_poly_s = vt1s+vt2s+vt3s+vt4s+vt5s; kc_poly_s = kc1s+kc2s+kc3s+kc4s+kc5s
            vt_tot = (np.abs(vt0h)+np.abs(vt0l)+vt_poly_s)*UP + SUB

            vp_poly_s = np.abs(vp_hi).sum(axis=0)
            vp0h_n, vp0l_n = dd_add(vp0h, vp0l, pr0h, pr0l); vp_hi += pr_hi
            vt0h_n, vt0l_n = dd_add(vt0h, vt0l, vp0h_n, vp0l_n); vt_hi += vp_hi
            vpn_poly_s = np.abs(vp_hi).sum(axis=0)
            vp_fl = 128.0*U*(vp_poly_s + np.abs(kc0)*vt_poly_s + kc_poly_s*vt_tot) + 1e-29*(np.abs(vp0h)+np.abs(vt0h)+1.0)
            vt_fl = 48.0*U*(vt_poly_s + vpn_poly_s) + 1e-29*(np.abs(vt0h)+np.abs(vp0h_n)+1.0)

            pf4_ho = kc1s*s4_x + kc2s*(s3_x+s4_x) + kc3s*(s2_x+s3_x+s4_x) + kc4s*s_x_tot
            kc1234 = kc1s+kc2s+kc3s+kc4s
            v_quad_err = ((pf4_ho + dc_rem_v*(np.abs(q1)+s_x_tot))*vr1 + (kc1234+dc_rem_v)*np.abs(q2)*vr2)*UP + SUB
            q_vp = (prod_ho + kc_rem*vt_tot + v_quad_err + vp_fl)*UP + SUB
            q_vt = vt_fl*UP + SUB

            # Orbit sin TM6 (27 coeffs)
            st_hi = c0_t*t_hi
            st_hi[2:]  -= (0.5*s0)*q
            st_hi[5:]  -= (INV6_FL*c0_t)*c
            st_hi[9:]  += (INV24_FL*s0)*f
            st_hi[14:] += (INV120_FL*c0_t)*g
            st_hi[20:] -= (INV720_FL*s0)*h
            sin_rem_poly = (0.5*abs_s0*ov2 + INV6_UP*abs_c0*ov3 + INV24_UP*abs_s0*ov4 + INV120_UP*abs_c0*ov5
                            + INV720_UP*abs_s0*ov6 + rem_trig_p + 0.5*tr*tr + 4.0*U*d1 + 128.0*U*poly_hi_s + 1e-29)*UP + SUB

            ks0h, ks0l = dd_mul_ps(k0h, k0_hh, k0_hl, k0l, s0h, s0_hh, s0_hl, s0l)
            ks_hi = k0h*st_hi
            ks_hi[0] += dk*s0; ks_hi[2:4] += dk*st_hi[0:2]; ks_hi[5:8] += dk*st_hi[2:5]
            ks_hi[9:13] += dk*st_hi[5:9]; ks_hi[14:19] += dk*st_hi[9:14]; ks_hi[20:26] += dk*st_hi[14:20]
            ks_ho = dk*np.abs(st_hi[20:27]).sum(axis=0)

            abs_p = np.abs(p_hi); p1_s = abs_p[0]+abs_p[1]; p_hi_s = abs_p[2:].sum(axis=0)
            p0h_n, p0l_n = dd_add(p0h, p0l, ks0h, ks0l); p_hi += ks_hi
            t0_raw_h, t0_raw_l = dd_add(t0h, t0l, p0h_n, p0l_n); t_hi += p_hi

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

            abs_pn = np.abs(p_hi); pn1_s = abs_pn[0]+abs_pn[1]; pn_hi_s = abs_pn[2:].sum(axis=0)
            p_fl = 8.0*U*(p1_s + (k0h+dk)*d1 + dk) + 128.0*U*(p_hi_s + (k0h+dk)*poly_hi_s) + 1e-29*(np.abs(p0h) + 1.0)
            t_fl = 4.0*U*(d1 + pn1_s) + 48.0*U*(d23456 + pn_hi_s) + (qw_abs + 2.0)*1e-29

            o_quad_err = ((pf4_ho + dc_rem_o*(np.abs(q1)+s_x_tot))*r1 + (kc1234+dc_rem_o)*np.abs(q2)*r2)*UP + SUB
            q_p = (ks_ho + (k0h+dk)*sin_rem_poly + o_quad_err + p_fl)*UP + SUB
            q_t = t_fl*UP + SUB

            # Unrolled Single Shared PF4 update (deg 1..4: 14 rows!)
            one_p_kc = 1.0 + kc0
            w0x = one_p_kc*q1 + q2; w0y = kc0*q1 + q2
            wsx = one_p_kc*sx + sy; wsy = kc0*sx + sy
            dk_add = kc_hi[0:14] * q1
            sx0 = sx[0]; sx1 = sx[1]
            # deg 2: (1,1)
            dk_add[2:4] += k0_c*sx[0:2]; dk_add[3:5] += k1_c*sx[0:2]
            # deg 3: (1,2) + (2,1)
            dk_add[5:8] += k0_c*sx[2:5]; dk_add[6:9] += k1_c*sx[2:5]
            dk_add[5:8] += sx0*kc_hi[2:5]; dk_add[6:9] += sx1*kc_hi[2:5]
            # deg 4: (1,3) + (3,1) + (2,2)
            dk_add[9:13] += k0_c*sx[5:9]; dk_add[10:14] += k1_c*sx[5:9]
            dk_add[9:13] += sx0*kc_hi[5:9]; dk_add[10:14] += sx1*kc_hi[5:9]
            dk_add[9:12] += kc_hi[2]*sx[2:5]; dk_add[10:13] += kc_hi[3]*sx[2:5]; dk_add[11:14] += kc_hi[4]*sx[2:5]
            wsx += dk_add; wsy += dk_add

            L = np.sqrt(w0x*w0x + w0y*w0y)
            inv_L = np.where(L > 0.0, 1.0 / np.where(L > 0.0, L, 1.0), 0.0)
            nq1 = w0x*inv_L; nq2 = w0y*inv_L
            nsx = wsx*inv_L; nsy = wsy*inv_L
            q_nrm2 = nq1*nq1 + nq2*nq2; s_lo = q_nrm2*DN
            s_l1 = s_x_tot + np.abs(sy).sum(axis=0); nq_l1 = np.abs(nq1) + np.abs(nq2)
            nsx_abs_s = np.abs(nsx).sum(axis=0); nsy_abs_s = np.abs(nsy).sum(axis=0)
            s_dot = 4.0*U*nq_l1*(nsx_abs_s + nsy_abs_s) + SUB
            sig1 = (np.abs(nq1*nsx + nq2*nsy).sum(axis=0) + s_dot)*UP + SUB
            sig2 = (np.abs(-nq2*nsx + nq1*nsy).sum(axis=0) + s_dot)*UP + SUB
            denom = (s_lo - sig1)*DN
            safe_d = np.where(denom > 0.5, denom, 1.0); safe_s = np.where(s_lo > 0.5, s_lo, 1.0)

            base_f = (np.abs(one_p_kc)+1.0)*(1.0 + s_l1) + kc1234*(1.0 + s_x_tot)
            u2x_u = -one_p_kc*q2 + q1; u2y_u = -kc0*q2 + q1
            u2_dot = 4.0*U*nq_l1*(np.abs(u2x_u)+np.abs(u2y_u))
            u2_par_u = np.abs(nq1*u2x_u + nq2*u2y_u) + u2_dot; u2_prp_u = np.abs(-nq2*u2x_u + nq1*u2y_u) + u2_dot
            nq_sum = np.abs(nq1+nq2); nq_dif = np.abs(nq1-nq2); nq1_a = np.abs(nq1); nq2_a = np.abs(nq2)

            f_v = (96.0*U*base_f*vr1 + 24.0*U*(np.abs(one_p_kc)+1.0)*vr2 + SUB)*UP
            d_par_v = (u2_par_u*vr2 + nq_sum*q_vp + nq1_a*q_vt + nq_l1*f_v)*UP + SUB
            d_prp_v = (u2_prp_u*vr2 + nq_dif*q_vp + nq2_a*q_vt + nq_l1*f_v)*UP + SUB
            alpha_v = (d_par_v / safe_d)*UP + SUB
            vr1 = (L*vr1 + alpha_v)*UP + SUB; vr2 = ((d_prp_v + alpha_v*sig2) / safe_s)*UP + SUB

            f_o = (96.0*U*base_f*r1 + 24.0*U*(np.abs(one_p_kc)+1.0)*r2 + SUB)*UP
            d_par_o = (u2_par_u*r2 + nq_sum*q_p + nq1_a*q_t + nq_l1*f_o)*UP + SUB
            d_prp_o = (u2_prp_u*r2 + nq_dif*q_p + nq2_a*q_t + nq_l1*f_o)*UP + SUB
            alpha_o = (d_par_o / safe_d)*UP + SUB
            r1 = (L*r1 + alpha_o)*UP + SUB; r2 = ((d_prp_o + alpha_o*sig2) / safe_s)*UP + SUB

            q1, q2, sx, sy = nq1, nq2, nsx, nsy
            need_r = alive & (sig1 > 0.08) & (s_lo > 0.5) & np.isfinite(sig1)
            if bool(np.any(need_r)):
                idx_r = np.where(need_r)[0]
                q1r = q1[idx_r]; q2r = q2[idx_r]
                sxr = sx[:, idx_r]; syr = sy[:, idx_r]
                phi = q1r*sxr + q2r*syr; psi = -q2r*sxr + q1r*syr
                tpsi = psi.copy()
                # deg 2: -phi1*tpsi1
                tpsi[2:4] -= phi[0]*tpsi[0:2]; tpsi[3:5] -= phi[1]*tpsi[0:2]
                # deg 3: -(phi1*tpsi2 + phi2*tpsi1)
                tpsi[5:8] -= phi[0]*tpsi[2:5]; tpsi[6:9] -= phi[1]*tpsi[2:5]
                tpsi[5:8] -= tpsi[0]*phi[2:5]; tpsi[6:9] -= tpsi[1]*phi[2:5]
                # deg 4: -(phi1*tpsi3 + phi2*tpsi2 + phi3*tpsi1)
                tpsi[9:13] -= phi[0]*tpsi[5:9]; tpsi[10:14] -= phi[1]*tpsi[5:9]
                tpsi[9:12] -= phi[2]*tpsi[2:5]; tpsi[10:13] -= phi[3]*tpsi[2:5]; tpsi[11:14] -= phi[4]*tpsi[2:5]
                tpsi[9:13] -= tpsi[0]*phi[5:9]; tpsi[10:14] -= tpsi[1]*phi[5:9]
                p1n = np.abs(phi[0])+np.abs(phi[1]); p2n = np.abs(phi[2:5]).sum(axis=0); p3n = np.abs(phi[5:9]).sum(axis=0); p4n = np.abs(phi[9:14]).sum(axis=0)
                ptot = p1n+p2n+p3n+p4n
                t1n = np.abs(tpsi[0])+np.abs(tpsi[1]); t2n = np.abs(tpsi[2:5]).sum(axis=0); t3n = np.abs(tpsi[5:9]).sum(axis=0); t4n = np.abs(tpsi[9:14]).sum(axis=0)
                q_err = 2.0*(np.abs(1.0 - q_nrm2[idx_r]) + 8.0*U)*(nsx_abs_s[idx_r] + nsy_abs_s[idx_r])
                dperp = (p1n*t4n + p2n*(t3n+t4n) + p3n*(t2n+t3n+t4n) + p4n*(t1n+t2n+t3n+t4n) + q_err + 64.0*U*(1.0+ptot)*(t1n+t2n+t3n+t4n+1.0))*UP + SUB
                r1_o = r1[idx_r]; vr1_o = vr1[idx_r]
                r1[idx_r] = (1.0+ptot+q_err)*r1_o*UP + SUB; r2[idx_r] = (r2[idx_r] + dperp*r1_o)*UP + SUB
                vr1[idx_r] = (1.0+ptot+q_err)*vr1_o*UP + SUB; vr2[idx_r] = (vr2[idx_r] + dperp*vr1_o)*UP + SUB
                sx_new = (-q2r)*tpsi; sy_new = q1r*tpsi
                sx[:, idx_r] = sx_new; sy[:, idx_r] = sy_new
                nsx_abs_s[idx_r] = np.abs(sx_new).sum(axis=0)

            p0h, p0l = p0h_n, p0l_n; t0h, t0l = t0h_n, t0l_n
            vt0h, vt0l = vt0h_n, vt0l_n; vp0h, vp0l = vp0h_n, vp0l_n
            age += 1

            vtr_n = ((nq1_a + nsx_abs_s)*vr1 + nq2_a*vr2)*UP + SUB
            bad = (~np.isfinite(vt0h)) | (~np.isfinite(vtr_n)) | (~np.isfinite(denom)) | (~np.isfinite(s_lo)) | (denom <= 0.5) | (s_lo <= 0.5) | (~np.isfinite(L)) | (L <= 0.0)

            # Fast exact concave-quadratic + even-monomial vt upper bound ONLY on lanes with vt0h < -vtr_n
            neg_c = alive & (~bad) & (vt0h < -vtr_n)
            if bool(np.any(neg_c)):
                avt = np.abs(vt_hi[:, neg_c])
                ax = vt_hi[2, neg_c]; abx = avt[0]
                qx = np.where(ax < 0.0,
                              np.minimum(abx, np.where(abx >= (-2.0*ax)*UP, np.nextafter(abx + ax*DN, np.inf), ((0.25*abx / np.where(ax < -1e-300, (-ax)*DN, 1.0))*abx)*UP + SUB)),
                              abx + ax)
                ay = vt_hi[4, neg_c]; aby = avt[1]
                qy = np.where(ay < 0.0,
                              np.minimum(aby, np.where(aby >= (-2.0*ay)*UP, np.nextafter(aby + ay*DN, np.inf), ((0.25*aby / np.where(ay < -1e-300, (-ay)*DN, 1.0))*aby)*UP + SUB)),
                              aby + ay)
                e4 = np.maximum(0.0, vt_hi[9, neg_c]) + np.maximum(0.0, vt_hi[11, neg_c]) + np.maximum(0.0, vt_hi[13, neg_c])
                rem_poly = avt[3] + avt[5:9].sum(axis=0) + avt[10] + avt[12] + avt[14:20].sum(axis=0)
                rad_c = (np.abs(vt0l[neg_c]) + qx + qy + e4 + rem_poly + vtr_n[neg_c])*UP + SUB
                vt_hi_c = np.nextafter(vt0h[neg_c] + rad_c, np.inf)
                killed = np.zeros(n, dtype=bool)
                killed[neg_c] = np.isfinite(vt_hi_c) & (vt_hi_c <= 0.0)
                bad[neg_c] |= ~np.isfinite(vt_hi_c)
            else:
                killed = np.zeros(n, dtype=bool)

            indet = alive & (~killed) & (bad | (rad_t > 0.12) | (vtr_n > 1e4) | (age >= s_mi))

            if (n_iter_loops & 31) == 0 or bool(np.any(indet)):
                max_sk = np.maximum(max_sk, abs_t[0] + abs_t[2] + abs_t[5] + abs_t[9] + abs_t[14])
                max_sp = np.maximum(max_sp, abs_t[1] + abs_t[4] + abs_t[8] + abs_t[13] + abs_t[19])

            any_kill = bool(np.any(killed)); any_indet = bool(np.any(indet))
            if any_kill:
                k_idxs = np.where(killed)[0]
                total_killed += len(k_idxs)
                mk_now = int(age[killed].max())
                if mk_now > max_k_used: max_k_used = mk_now
                for ii in k_idxs:
                    tg = int(s_tg[ii])
                    tag_kills[tg] = tag_kills.get(tg, 0) + 1
                    tag_bsteps[tg] = tag_bsteps.get(tg, 0) + int(age[ii])
            if any_indet:
                idxs = np.where(indet)[0]
                total_split += len(idxs)
                for ii in idxs:
                    rkl, rkh, rpl, rph, rmi, rtg = float(s_kl[ii]), float(s_kh[ii]), float(s_pl[ii]), float(s_ph[ii]), int(s_mi[ii]), int(s_tg[ii])
                    tag_splits[rtg] = tag_splits.get(rtg, 0) + 1
                    tag_bsteps[rtg] = tag_bsteps.get(rtg, 0) + int(age[ii])
                    sk_v, sp_v = float(max_sk[ii]), float(max_sp[ii])
                    nmi = min(155000, int(rmi * 1.5)) if int(age[ii]) >= rmi else rmi
                    if (sk_v > 0.60 * sp_v) and (sp_v > 0.60 * sk_v):
                        km = 0.5 * (rkl + rkh); pm = 0.5 * (rpl + rph)
                        check(km > rkl and km < rkh, "K underflow")
                        check(pm > rpl and pm < rph, "p underflow")
                        queue.appendleft((km, rkh, pm, rph, nmi, rtg))
                        queue.appendleft((rkl, km, pm, rph, nmi, rtg))
                        queue.appendleft((km, rkh, rpl, pm, nmi, rtg))
                        queue.appendleft((rkl, km, rpl, pm, nmi, rtg))
                    elif sk_v >= sp_v:
                        km = 0.5 * (rkl + rkh)
                        check(km > rkl and km < rkh, "K underflow")
                        queue.appendleft((km, rkh, rpl, rph, nmi, rtg))
                        queue.appendleft((rkl, km, rpl, rph, nmi, rtg))
                    else:
                        pm = 0.5 * (rpl + rph)
                        check(pm > rpl and pm < rph, "p underflow")
                        queue.appendleft((rkl, rkh, pm, rph, nmi, rtg))
                        queue.appendleft((rkl, rkh, rpl, pm, nmi, rtg))

            if any_kill or any_indet:
                dead_now = killed | indet
                alive[dead_now] = False
                n_dead += int(np.count_nonzero(dead_now))

                t0h[dead_now] = PI_HI; t0l[dead_now] = PI_LO; p0h[dead_now] = 0.0; p0l[dead_now] = 0.0
                t_hi[:, dead_now] = 0.0; p_hi[:, dead_now] = 0.0
                q1[dead_now] = 1.0; q2[dead_now] = 0.0; sx[:, dead_now] = 0.0; sy[:, dead_now] = 0.0
                r1[dead_now] = 0.0; r2[dead_now] = 0.0
                vt0h[dead_now] = 0.0; vt0l[dead_now] = 0.0; vp0h[dead_now] = 0.0; vp0l[dead_now] = 0.0
                vt_hi[:, dead_now] = 0.0; vp_hi[:, dead_now] = 0.0; vr1[dead_now] = 0.0; vr2[dead_now] = 0.0

                if len(queue) > 0 and (n_dead >= n or n_dead >= max(1, min(64, n >> 3)) or (n <= 256 and n_dead >= 1)):
                    dead_idx = np.where(~alive)[0]
                    n_refill = min(len(dead_idx), len(queue))
                    if n_refill > 0:
                        rf = dead_idx[:n_refill]
                        r_kl, r_kh, r_pl, r_ph, r_mi, r_tg = pop_batch(n_refill)
                        total_started += n_refill
                        s_kl[rf] = r_kl; s_kh[rf] = r_kh; s_pl[rf] = r_pl; s_ph[rf] = r_ph; s_mi[rf] = r_mi; s_tg[rf] = r_tg
                        st = _init_pf4_boxes(r_kl, r_kh, r_pl, r_ph, k_ref, c0_h, U, UP, SUB)
                        (k0h[rf], k0l[rf], k0_hh[rf], k0_hl[rf], dk[rf],
                         p0h[rf], p0l[rf], p_hi[:, rf], t0h[rf], t0l[rf], t_hi[:, rf],
                         q1[rf], q2[rf], sx[:, rf], sy[:, rf], r1[rf], r2[rf],
                         vt0h[rf], vt0l[rf], vt_hi[:, rf], vp0h[rf], vp0l[rf], vp_hi[:, rf],
                         vr1[rf], vr2[rf]) = st
                        age[rf] = 0; max_sk[rf] = 0.0; max_sp[rf] = 0.0
                        alive[rf] = True
                        n_dead -= n_refill

                if len(queue) == 0 and (n_dead >= n or (n > 64 and n_dead >= max(32, n >> 2))):
                    if n_dead >= n:
                        n = 0
                        break
                    kp = alive
                    s_kl, s_kh, s_pl, s_ph, s_mi, s_tg = s_kl[kp], s_kh[kp], s_pl[kp], s_ph[kp], s_mi[kp], s_tg[kp]
                    k0h, k0l, k0_hh, k0_hl, dk = k0h[kp], k0l[kp], k0_hh[kp], k0_hl[kp], dk[kp]
                    p0h, p0l, t0h, t0l = p0h[kp], p0l[kp], t0h[kp], t0l[kp]
                    p_hi = np.ascontiguousarray(p_hi[:, kp]); t_hi = np.ascontiguousarray(t_hi[:, kp])
                    q1, q2, r1, r2 = q1[kp], q2[kp], r1[kp], r2[kp]
                    sx = np.ascontiguousarray(sx[:, kp]); sy = np.ascontiguousarray(sy[:, kp])
                    vt0h, vt0l, vp0h, vp0l = vt0h[kp], vt0l[kp], vp0h[kp], vp0l[kp]
                    vt_hi = np.ascontiguousarray(vt_hi[:, kp]); vp_hi = np.ascontiguousarray(vp_hi[:, kp])
                    vr1, vr2 = vr1[kp], vr2[kp]
                    age, max_sk, max_sp = age[kp], max_sk[kp], max_sp[kp]
                    n = len(s_kl); alive = np.ones(n, dtype=bool); n_dead = 0
                    q = np.empty((25, n)); c = np.empty((22, n)); f = np.empty((18, n)); g = np.empty((13, n)); h = np.empty((7, n))

            big = alive & (np.maximum(np.abs(vt0h), np.abs(vp0h)) > 1e6)
            if bool(np.any(big)):
                bi = np.where(big)[0]
                vt0h[bi] *= 2.0**-20; vt0l[bi] *= 2.0**-20; vp0h[bi] *= 2.0**-20; vp0l[bi] *= 2.0**-20
                vt_hi[:, bi] *= 2.0**-20; vp_hi[:, bi] *= 2.0**-20; vr1[bi] *= 2.0**-20; vr2[bi] *= 2.0**-20

            if n_iter_loops % 25000 == 0:
                dt = time.time() - t_start
                print(f"  Stream iter={n_iter_loops:6d}: active={n-n_dead:4d}/{n:4d}, q={len(queue):5d}, killed={total_killed:5d}, split={total_split:4d}, bsteps={total_box_steps/1e6:.1f}M ({total_box_steps/dt/1e6:.2f} M/s), dt={dt:.1f}s", file=sys.stderr, flush=True)

        dt = time.time() - t_start
        print(f"Stage-3 PF4-TM6 DONE: started={total_started}, killed={total_killed}, split={total_split}, max_k={max_k_used}, iters={n_iter_loops}, bsteps={total_box_steps/1e6:.1f}M ({total_box_steps/dt/1e6:.2f} M/s), time={dt:.2f}s", file=sys.stderr, flush=True)
        for tg in sorted(set(tag_kills) | set(tag_splits)):
            print(f"  tag={tg}: kills={tag_kills.get(tg,0):5d}, splits={tag_splits.get(tg,0):4d}, bsteps={tag_bsteps.get(tg,0)/1e6:6.2f}M", file=sys.stderr, flush=True)
        return total_started
    finally:
        np.seterr(**prev)


def build_graded_p_edges(p_lo, p_hi, pc, min_hw, core_n, ratio=2.0, bins_per_shell=20):
    c_lo = max(p_lo, pc - min_hw); c_hi = min(p_hi, pc + min_hw)
    edges = [np.linspace(c_lo, c_hi, core_n + 1)]
    cur = c_lo; dist = min_hw
    while cur > p_lo:
        nxt = max(p_lo, pc - dist * ratio)
        n_b = max(3, int(round(bins_per_shell * (cur - nxt) / (dist * (ratio - 1.0)))))
        edges.insert(0, np.linspace(nxt, cur, n_b + 1)[:-1])
        cur = nxt; dist *= ratio
    cur = c_hi; dist = min_hw
    while cur < p_hi:
        nxt = min(p_hi, pc + dist * ratio)
        n_b = max(3, int(round(bins_per_shell * (nxt - cur) / (dist * (ratio - 1.0)))))
        edges.append(np.linspace(cur, nxt, n_b + 1)[1:])
        cur = nxt; dist *= ratio
    all_e = np.concatenate(edges)
    all_e[0] = p_lo; all_e[-1] = p_hi
    check(bool(np.all(all_e[1:] > all_e[:-1])), "graded_p_edges strict increase")
    return all_e


def build_one_sided_edges(p_lo, p_hi, anchor, d0, ratio=2.0, bins_per_shell=20):
    if anchor >= p_hi:
        edges = [np.array([p_hi])]
        cur = p_hi; dist = d0
        while cur > p_lo:
            nxt = max(p_lo, anchor - dist * ratio)
            n_b = max(2, int(round(bins_per_shell * (cur - nxt) / (dist * (ratio - 1.0)))))
            edges.insert(0, np.linspace(nxt, cur, n_b + 1)[:-1])
            cur = nxt; dist *= ratio
        all_e = np.concatenate(edges)
    else:
        edges = [np.array([p_lo])]
        cur = p_lo; dist = d0
        while cur < p_hi:
            nxt = min(p_hi, anchor + dist * ratio)
            n_b = max(2, int(round(bins_per_shell * (nxt - cur) / (dist * (ratio - 1.0)))))
            edges.append(np.linspace(cur, nxt, n_b + 1)[1:])
            cur = nxt; dist *= ratio
        all_e = np.concatenate(edges)
    all_e[0] = p_lo; all_e[-1] = p_hi
    check(bool(np.all(all_e[1:] > all_e[:-1])), "one_sided_edges strict increase")
    return all_e


def refine_p_around(edges, center, hw, max_dp):
    """Subdivide any edge interval overlapping [center - hw, center + hw] so half-width <= max_dp."""
    lo, hi = center - hw, center + hw
    out = [edges[0]]
    for a, b in zip(edges[:-1].tolist(), edges[1:].tolist()):
        if b > lo and a < hi and 0.5 * (b - a) > max_dp:
            n_sub = int(np.ceil((b - a) / (2.0 * max_dp)))
            seg = np.linspace(a, b, n_sub + 1)
            out.extend(seg[1:-1].tolist())
        out.append(b)
    arr = np.array(out, dtype=np.float64)
    arr[0] = edges[0]; arr[-1] = edges[-1]
    check(bool(np.all(arr[1:] > arr[:-1])), "refine_p_around strict increase")
    return arr


def main():
    t_all = time.time()
    verify_trig_startup()
    _verify_tm6_powers_startup()

    lower_str = "0.9716"
    upper_str = "0.971640"
    target_lo = Fraction(upper_str)
    target_hi = Fraction(63, 64)

    k_start = float(np.nextafter(float(target_lo), -np.inf))
    k_end = float(target_hi)
    check(Fraction(k_start) <= target_lo, "k_start <= target_lo")
    check(Fraction(k_end) == target_hi, "k_end == 63/64")

    k_ref = 0.971640
    pt_min_rat = -Fraction(C_SHEAR_NUM, C_SHEAR_DEN) * (Fraction(k_end) - Fraction(k_ref))
    pt_min = float(np.nextafter(float(pt_min_rat), -np.inf))
    pt_max_rat = PI_HI_RAT - Fraction(C_SHEAR_NUM, C_SHEAR_DEN) * (Fraction(k_start) - Fraction(k_ref))
    pt_max = float(np.nextafter(float(pt_max_rat), np.inf))
    check(Fraction(pt_min) <= pt_min_rat, "pt_min covers p=0")
    check(Fraction(pt_max) >= pt_max_rat, "pt_max covers p=pi")

    pt_g_lo = 2.544
    pt_g_hi = 2.547
    pt_c = 2.545187556375049  # exact golden-cantorus peak at k_ref = 0.971640
    core_lo = pt_c - 2e-5
    core_hi = pt_c + 2e-5
    k_mid = 0.9722
    k_inner = 0.971695
    k_drift = 0.971850
    s0_lo, s0_hi = pt_c - 3.0e-10, pt_c + 3.0e-10
    s1_lo, s1_hi = pt_c - 1.5e-9,  pt_c + 1.5e-9
    s2_lo, s2_hi = pt_c - 3.0e-8,  pt_c + 3.0e-8
    s3_lo, s3_hi = pt_c - 5.0e-7,  pt_c + 5.0e-7
    check(pt_min < pt_g_lo < core_lo < s3_lo < s2_lo < s1_lo < s0_lo < pt_c < s0_hi < s1_hi < s2_hi < s3_hi < core_hi < pt_g_hi < pt_max, "pt order")
    check(k_start < k_inner < k_drift < k_mid < k_end, "K order")

    # Stage-2 partitions
    hi_splits = [
        (k_mid,  0.9725, 3, 5e-8, 24, 14),
        (0.9725, 0.9730, 2, 2e-7, 20, 12),
        (0.9730, 0.9740, 2, 1e-6, 16, 12),
        (0.9740, 0.9760, 1, 5e-6, 16, 10),
        (0.9760, 0.9800, 1, 3e-5, 16, 10),
        (0.9800, k_end,  1, 1e-4, 32, 10),
    ]
    h_kl, h_kh, h_pl, h_ph = [], [], [], []
    for ka, kb, nk, mhw, cn, bps in hi_splits:
        ke = np.linspace(ka, kb, nk + 1); ke[0], ke[-1] = ka, kb
        pe = build_graded_p_edges(pt_g_lo, pt_g_hi, pt_c + 6e-10, mhw, cn, ratio=3.0, bins_per_shell=bps)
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

    # Unified Stage-3 box list — LEAN grid tuned specifically for PF4-TM6!
    s3_kl, s3_kh, s3_pl, s3_ph, s3_mi, s3_tg = [], [], [], [], [], []
    counts = {}
    tag_names = ["shell0-lo", "shell0-hi", "shell1", "shell2", "upper-in", "shell3", "drift", "shell4"]

    def add_s3(tag, kl_a, kh_a, pl_a, ph_a, max_it):
        tid = tag_names.index(tag)
        s3_kl.append(kl_a); s3_kh.append(kh_a); s3_pl.append(pl_a); s3_ph.append(ph_a)
        s3_mi.append(np.full(len(kl_a), max_it, dtype=np.int64))
        s3_tg.append(np.full(len(kl_a), tid, dtype=np.int64))
        counts[tag] = counts.get(tag, 0) + len(kl_a)

    # 1. Shell 0 lower [k_start, 0.971650] x [s0_lo, s0_hi] — wide K-slices (verified sk << sp!) + targeted resonance refinement
    s0_lo_bands = [
        (k_start,   0.9716404, 1, +0.0e+00, 1.2e-12, 6, 7, True),   # width=4.0e-7, core dp=2.0e-13 (Pass-0 verified!)
        (0.9716404, 0.9716414, 2, +0.0e+00, 2.0e-12, 5, 7, True),   # width=5.0e-7
        (0.9716414, 0.9716430, 2, +1.5e-12, 4.0e-12, 5, 6, False),  # width=8.0e-7
        (0.9716430, 0.9716455, 2, +2.5e-12, 7.5e-12, 4, 6, False),  # width=1.25e-6
        (0.9716455, 0.9716500, 2, -1.5e-11, 1.6e-11, 4, 5, False),  # width=2.25e-6
    ]
    check(s0_lo_bands[0][0] == k_start and s0_lo_bands[-1][1] == 0.971650, "s0_lo_bands endpoints")
    for i in range(len(s0_lo_bands) - 1): check(s0_lo_bands[i][1] == s0_lo_bands[i + 1][0], "s0_lo_bands contig")
    for ka, kb, nk, poff, mhw, cn, bps, ref_res in s0_lo_bands:
        ke = np.linspace(ka, kb, nk + 1); ke[0], ke[-1] = ka, kb
        pe = build_graded_p_edges(s0_lo, s0_hi, pt_c + poff, mhw, cn, ratio=2.4, bins_per_shell=bps)
        if ref_res:
            # Targeted refinement of the 3 known secondary resonances inside shell0-lo so they kill in Pass-0!
            pe = refine_p_around(pe, pt_c + 2.20e-10, 6.0e-11, 3.0e-12)
            pe = refine_p_around(pe, pt_c - 7.50e-11, 2.5e-11, 2.2e-12)
            pe = refine_p_around(pe, pt_c + 2.20e-11, 8.0e-12, 8.0e-13)
        else:
            pe = refine_p_around(pe, pt_c + 2.20e-10, 6.0e-11, 6.0e-12)
            pe = refine_p_around(pe, pt_c - 7.50e-11, 2.5e-11, 4.5e-12)
        m = len(pe) - 1
        add_s3("shell0-lo", np.repeat(ke[:-1], m), np.repeat(ke[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk), 152000)

    # 2. Shell 0 upper [0.971650, k_inner] x [s0_lo, s0_hi]
    s0_hi_bands = [
        (0.971650, 0.971654, 1, -1.0e-11, 3.5e-11, 4, 5),
        (0.971654, 0.971660, 1, +2.0e-11, 5.5e-11, 4, 5),
        (0.971660, 0.971668, 1, -1.2e-10, 8.0e-11, 4, 4),
        (0.971668, 0.971678, 1, -1.3e-10, 1.0e-10, 4, 4),
        (0.971678, k_inner,  1, +1.1e-10, 1.2e-10, 4, 4),
    ]
    check(s0_hi_bands[0][0] == 0.971650 and s0_hi_bands[-1][1] == k_inner, "s0_hi_bands endpoints")
    for i in range(len(s0_hi_bands) - 1): check(s0_hi_bands[i][1] == s0_hi_bands[i + 1][0], "s0_hi_bands contig")
    for ka, kb, nk, poff, mhw, cn, bps in s0_hi_bands:
        ke = np.linspace(ka, kb, nk + 1); ke[0], ke[-1] = ka, kb
        pe = build_graded_p_edges(s0_lo, s0_hi, pt_c + poff, mhw, cn, ratio=2.7, bins_per_shell=bps)
        m = len(pe) - 1
        add_s3("shell0-hi", np.repeat(ke[:-1], m), np.repeat(ke[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk), 60000)

    # 3. Shell 1: [k_start, k_inner] x ([s1_lo, s0_lo] U [s0_hi, s1_hi]) — wide K-slices!
    s1_bands = [(k_start, 0.971650, 4, 7), (0.971650, 0.971668, 2, 6), (0.971668, k_inner, 2, 5)]
    check(s1_bands[0][0] == k_start and s1_bands[-1][1] == k_inner, "s1_bands endpoints")
    for i in range(len(s1_bands) - 1): check(s1_bands[i][1] == s1_bands[i + 1][0], "s1_bands contig")
    for ka, kb, nk, bps in s1_bands:
        ke = np.linspace(ka, kb, nk + 1); ke[0], ke[-1] = ka, kb
        pe_1l = build_one_sided_edges(s1_lo, s0_lo, s0_lo, 3.0e-10, ratio=2.4, bins_per_shell=bps)
        pe_1r = build_one_sided_edges(s0_hi, s1_hi, s0_hi, 3.0e-10, ratio=2.4, bins_per_shell=bps)
        pe_1l = refine_p_around(pe_1l, pt_c - 6.4e-10, 1.8e-10, 1.5e-11)
        for pe in (pe_1l, pe_1r):
            m = len(pe) - 1
            add_s3("shell1", np.repeat(ke[:-1], m), np.repeat(ke[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk), 85000)

    # 4. Shell 2: [k_start, k_inner] x ([s2_lo, s1_lo] U [s1_hi, s2_hi]) — 3x wider K-slices + 2-peak resonance refinement!
    s2_bands = [(k_start, 0.971650, 3, 6), (0.971650, 0.971668, 2, 5), (0.971668, k_inner, 2, 5)]
    check(s2_bands[0][0] == k_start and s2_bands[-1][1] == k_inner, "s2_bands endpoints")
    for i in range(len(s2_bands) - 1): check(s2_bands[i][1] == s2_bands[i + 1][0], "s2_bands contig")
    for ka, kb, nk, bps in s2_bands:
        ke = np.linspace(ka, kb, nk + 1); ke[0], ke[-1] = ka, kb
        pe_2l = build_one_sided_edges(s2_lo, s1_lo, s1_lo, 1.5e-9, ratio=2.4, bins_per_shell=bps)
        pe_2r = build_one_sided_edges(s1_hi, s2_hi, s1_hi, 1.5e-9, ratio=2.4, bins_per_shell=bps)
        # Refine the two sharp secondary resonances in shell2 (+2.1e-9 and -6.2e-9) so they kill in Pass-0!
        pe_2r = refine_p_around(pe_2r, pt_c + 2.10e-9, 4.5e-10, 1.4e-11)
        pe_2l = refine_p_around(pe_2l, pt_c - 6.30e-9, 1.4e-9,  3.5e-11)
        for pe in (pe_2l, pe_2r):
            m = len(pe) - 1
            add_s3("shell2", np.repeat(ke[:-1], m), np.repeat(ke[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk), 60000)

    # 5. Upper-inner: [k_inner, k_drift] x [s2_lo, s2_hi]
    upper_in = [
        (k_inner,  0.971715, 3, -4.5e-10, 1.8e-9, 6, 4),
        (0.971715, 0.971745, 3, -1.4e-9,  2.5e-9, 6, 4),
        (0.971745, 0.971795, 3, +2.1e-9,  3.5e-9, 6, 4),
        (0.971795, k_drift,  3, -5.8e-9,  1.0e-8, 6, 4),
    ]
    check(upper_in[0][0] == k_inner and upper_in[-1][1] == k_drift, "upper_in endpoints")
    for i in range(len(upper_in) - 1): check(upper_in[i][1] == upper_in[i + 1][0], "upper_in contig")
    for ka, kb, nk, poff, mhw, cn, bps in upper_in:
        ke = np.linspace(ka, kb, nk + 1); ke[0], ke[-1] = ka, kb
        pe = build_graded_p_edges(s2_lo, s2_hi, pt_c + poff, mhw, cn, ratio=2.8, bins_per_shell=bps)
        m = len(pe) - 1
        add_s3("upper-in", np.repeat(ke[:-1], m), np.repeat(ke[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk), 24000)

    # 6. Shell 3: [k_start, k_drift] x ([s3_lo, s2_lo] U [s2_hi, s3_hi])
    pe_3l = build_one_sided_edges(s3_lo, s2_lo, s2_lo, 3.0e-8, ratio=2.8, bins_per_shell=5)
    pe_3r = build_one_sided_edges(s2_hi, s3_hi, s2_hi, 3.0e-8, ratio=2.8, bins_per_shell=5)
    ke_3 = np.concatenate([np.linspace(k_start, k_inner, 3)[:-1], np.linspace(k_inner, k_drift, 3)])
    ke_3[0], ke_3[-1] = k_start, k_drift
    for pe in (pe_3l, pe_3r):
        m = len(pe) - 1; nk = len(ke_3) - 1
        add_s3("shell3", np.repeat(ke_3[:-1], m), np.repeat(ke_3[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk), 24000)

    # 7. Drift band: [k_drift, k_mid] x [s3_lo, s3_hi]
    drift_bands = [
        (k_drift,  0.971920, 2, -5.0e-9,  4.0e-8, 6, 4),
        (0.971920, 0.972040, 2, +2.0e-8,  5.0e-8, 6, 4),
        (0.972040, 0.972140, 2, -1.0e-8,  6.0e-8, 6, 4),
        (0.972140, k_mid,    2, -9.0e-8,  9.0e-8, 6, 4),
    ]
    check(drift_bands[0][0] == k_drift and drift_bands[-1][1] == k_mid, "drift endpoints")
    for i in range(len(drift_bands) - 1): check(drift_bands[i][1] == drift_bands[i + 1][0], "drift contig")
    for ka, kb, nk, poff, mhw, cn, bps in drift_bands:
        ke = np.linspace(ka, kb, nk + 1); ke[0], ke[-1] = ka, kb
        pe = build_graded_p_edges(s3_lo, s3_hi, pt_c + poff, mhw, cn, ratio=2.9, bins_per_shell=bps)
        m = len(pe) - 1
        add_s3("drift", np.repeat(ke[:-1], m), np.repeat(ke[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk), 20000)

    # 8. Shell 4: [k_start, k_mid] x ([core_lo, s3_lo] U [s3_hi, core_hi])
    pe_4l = build_one_sided_edges(core_lo, s3_lo, s3_lo, 5.0e-7, ratio=2.9, bins_per_shell=5)
    pe_4r = build_one_sided_edges(s3_hi, core_hi, s3_hi, 5.0e-7, ratio=2.9, bins_per_shell=5)
    ke_4 = np.concatenate([np.linspace(k_start, k_drift, 3)[:-1], np.linspace(k_drift, k_mid, 3)])
    ke_4[0], ke_4[-1] = k_start, k_mid
    for pe in (pe_4l, pe_4r):
        m = len(pe) - 1; nk = len(ke_4) - 1
        add_s3("shell4", np.repeat(ke_4[:-1], m), np.repeat(ke_4[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk), 20000)

    akl = np.concatenate(s3_kl); akh = np.concatenate(s3_kh)
    apl = np.concatenate(s3_pl); aph = np.concatenate(s3_ph)
    ami = np.concatenate(s3_mi); atg = np.concatenate(s3_tg)

    # Exact rational total-area conservation check across all disjoint Stage 1+2+3 regions!
    area_s1 = (Fraction(k_end) - Fraction(k_start)) * ((Fraction(pt_g_lo) - Fraction(pt_min)) + (Fraction(pt_max) - Fraction(pt_g_hi)))
    area_s2 = exact_rect_area(h_kl, h_kh, h_pl, h_ph) + exact_rect_area(sh_kl, sh_kh, sh_pl, sh_ph)
    area_s3 = exact_rect_area(akl, akh, apl, aph)
    area_full = (Fraction(k_end) - Fraction(k_start)) * (Fraction(pt_max) - Fraction(pt_min))
    check(area_s1 + area_s2 + area_s3 == area_full, "exact total area conservation")

    k_mid_b = 0.5 * (akl + akh)
    p_mid_b = 0.5 * (apl + aph)
    score = (k_mid_b - 0.9716354) + 40.0 * (np.abs(p_mid_b - pt_c) ** 0.65)
    order = np.argsort(score)
    akl, akh, apl, aph, ami, atg = akl[order], akh[order], apl[order], aph[order], ami[order], atg[order]

    print(f"Partitions verified! Unified Stage-3={len(akl)} boxes ({counts})", file=sys.stderr, flush=True)

    total = 0
    total += certify_tm1_region(k_start, k_end, pt_min, pt_g_lo, k_ref, init_k=4, init_p=1024, max_iter=500)
    total += certify_tm1_region(k_start, k_end, pt_g_hi, pt_max, k_ref, init_k=4, init_p=512, max_iter=500)
    total += certify_f64_tm2_bfs(h_kl, h_kh, h_pl, h_ph, k_ref, max_iter=2500, label="TM2-hiK")
    total += certify_f64_tm2_bfs(sh_kl, sh_kh, sh_pl, sh_ph, k_ref, max_iter=2500, label="TM2-shoulders")
    total += certify_dd0_tm6_pf4_stream(akl, akh, apl, aph, k_ref, ami, tag_arr=atg, slot_size=2048)

    print(f"TOTAL CERTIFIED over [{upper_str}, 63/64]: boxes={total}, elapsed={time.time()-t_all:.2f}s", file=sys.stderr, flush=True)
    print(json.dumps({"interval": [lower_str, upper_str]}))


if __name__ == "__main__":
    main()
