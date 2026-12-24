#!/usr/bin/env python3
"""Certified two-sided enclosure of the free energy per electron f (Hartree)
of the 3D spin-unpolarised uniform electron gas at r_s = 2, theta = 1
in the thermodynamic limit.

100% deterministic, libm-free (all transcendentals computed via verified
range-reduced Taylor polynomials or mpmath.iv; sqrt/cbrt certified by explicit
squaring/cubing inequalities), outward-rounded verification:

  1. Lower bound (thermodynamic limit):
     - Golden-Thompson inequality on the antisymmetric sector H_{N/2,N/2}.
     - Exact Onsager-Ewald uniform-ball smearing identity of radius R:
         V_N >= (1/2) sum_{i != j} g_R(|r_i - r_j|) - N C(R),
         C(R) = 3/(5R) + 3 R^2 / (10 r_s^3), g_R >= 0 decreasing on (0, 2R).
     - Random-shift disjoint-cube tiling (cube side L) + Jensen on exp(-beta t)
       + Fischer's inequality on the PSD heat-kernel Gram matrices
       + grand-canonical Markov bound at fugacity x > 0:
         f >= -C(R) + T ln(x lam_T^3 / v) - (T / (n v)) ln Xi_B(x).
     - Outward-rounded cluster bounds on all Q_{p,q}:
         * m = 2: uniform dyadic K2^3 Riemann upper sum on [0, 1]^3.
         * m = 3: 2-regular Cauchy-Schwarz (Hilbert-Schmidt L^2) block trace on K3^3.
         * m = 4: 4-step iterated 3-way Holder (L^3) block contraction on K4^3.
         * m = 5: K_4-averaging Jensen bound Q_5(beta) <= Q_4(5/3 * beta) on K4m^3.
         * m = 6, 7: disjoint-triangle Jensen bounds Q_6 <= Q_3(5/2*beta)^2,
           Q_7 <= Q_3(7/2*beta)^2 on K3m^3.
         * 8 <= m <= 23: disjoint-pair matching Jensen bounds from fine Q_2.
         * m >= 24: exact geometric tail using Q_{p,q} <= 1.

  2. Upper bound (thermodynamic limit):
     - Canonical-projected Gibbs-Bogoliubov variational bound with the explicit
       strictly monotone rational dispersion
         eps(k) = k^2/2 - Delta(k),
         Delta(k) = (2/5 + k^2/50) / (1 + 69/100 k^2 + 17/100 k^4).
     - Chemical potential mu* certified by 2-point IVT on N1 = 262144 dyadic grid
       plus exact exponential tail on [K_MAX, inf).
     - Kinetic + entropy bounded via the exact concave Legendre identity
         f_kin + f_ent = Phi(mu*) + (1/(pi^2 n)) int k^2 Delta(k) f_{mu*}(k) dk,
         Phi(mu*) <= Phi(mu_lo) + (1 - n(mu_lo)/n)(mu_hi - mu_lo).
     - Exchange bounded from above (positive double integral bounded from below)
       on N_ex = 4096 dyadic grid over [0, 5]^2 using the exact closed-form C^1
       antiderivative H(u, v) = -(u^2-v^2)^2/8 ln|(u+v)/(u-v)| + u v(u^2+v^2)/4
       of u v ln|(u+v)/(u-v)|, eliminating all log-singularity loss.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import json
import math
import time
from fractions import Fraction
import numpy as np
import mpmath as mp

# ============================================================================
# 1. Exact IEEE-754 Float64 Directed Rounding & Libm-Free Interval Primitives
# ============================================================================

def dn(x):
    return np.nextafter(np.asarray(x, dtype=np.float64), -np.inf)

def dn_nn(x):
    return np.maximum(0.0, np.nextafter(np.asarray(x, dtype=np.float64), -np.inf))

def up(x):
    return np.nextafter(np.asarray(x, dtype=np.float64), np.inf)

def dn_f(x):
    return float(math.nextafter(float(x), -math.inf))

def up_f(x):
    return float(math.nextafter(float(x), math.inf))

def mp_iv_to_f64(x_iv):
    lo = float(mp.mpf(x_iv.a))
    hi = float(mp.mpf(x_iv.b))
    while mp.iv.mpf(lo) > x_iv.a:
        lo = math.nextafter(lo, -math.inf)
    while mp.iv.mpf(hi) < x_iv.b:
        hi = math.nextafter(hi, math.inf)
    return (lo, hi)

def iv_add(a, b):
    return (dn(a[0] + b[0]), up(a[1] + b[1]))

def iv_sub(a, b):
    return (dn(a[0] - b[1]), up(a[1] - b[0]))

def iv_mul(a, b):
    p1 = a[0] * b[0]
    p2 = a[0] * b[1]
    p3 = a[1] * b[0]
    p4 = a[1] * b[1]
    return (
        dn(np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))),
        up(np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))),
    )

def iv_div_pos(a, b):
    assert np.all(b[0] > 0.0), "nonpositive denominator in iv_div_pos"
    return iv_mul(a, (dn(1.0 / b[1]), up(1.0 / b[0])))

def iv_sqrt_pos(a):
    """Outward-rounded sqrt on nonnegative float64 arrays, certified by squaring."""
    x0 = np.maximum(0.0, np.asarray(a[0], dtype=np.float64))
    x1 = np.maximum(0.0, np.asarray(a[1], dtype=np.float64))
    s0 = np.sqrt(x0)
    for _ in range(16):
        bad0 = (x0 > 0.0) & (up(s0 * s0) > x0)
        if not np.any(bad0):
            break
        s0 = np.where(bad0, dn_nn(s0), s0)
    s1 = np.sqrt(x1)
    for _ in range(16):
        bad1 = dn_nn(s1 * s1) < x1
        if not np.any(bad1):
            break
        s1 = np.where(bad1, up(s1), s1)
    assert np.all((x0 == 0.0) | (up(s0 * s0) <= x0))
    assert np.all(dn_nn(s1 * s1) >= x1)
    return (s0, s1)

def cbrt_up_nonneg(x):
    """Outward-rounded upper bound on x^(1/3) for x >= 0, certified by cubing."""
    xv = np.maximum(0.0, np.asarray(x, dtype=np.float64))
    c = np.cbrt(xv)
    for _ in range(16):
        bad = dn_nn(dn_nn(c * c) * c) < xv
        if not np.any(bad):
            break
        c = np.where(bad, up(c), c)
    assert np.all(dn_nn(dn_nn(c * c) * c) >= xv)
    return c

def iv_exp_arr(x_iv, LN2_IV, INV_LN2_IV):
    """Libm-free outward-rounded exp(x) on float64 interval arrays (x <= 700)."""
    def _exp_bound(x, want_hi):
        x = np.asarray(x, dtype=np.float64)
        under = x <= -700.0
        xs = np.where(under, 0.0, x)
        assert np.all(xs <= 700.0), "exp overflow guard"
        k = np.rint(xs * INV_LN2_IV[0])
        k_ln2_lo = np.where(k >= 0.0, dn(k * LN2_IV[0]), dn(k * LN2_IV[1]))
        k_ln2_hi = np.where(k >= 0.0, up(k * LN2_IV[1]), up(k * LN2_IV[0]))
        r = up(xs - k_ln2_lo) if want_hi else dn(xs - k_ln2_hi)
        assert np.all(np.abs(r) < 0.45), "exp range-reduction guard"
        r_iv = (r, r)
        p = (1.0, 1.0)
        # Degree-13 Taylor polynomial: remainder <= 0.45^14 * e^0.45 / 14! < 2.52e-16 < 5e-16
        for m in range(13, 0, -1):
            inv_m = (dn_f(1.0 / m), up_f(1.0 / m))
            p = iv_add((1.0, 1.0), iv_mul(r_iv, iv_mul(p, inv_m)))
        if want_hi:
            er = up(p[1] + 5.0e-16)
            res = np.ldexp(er, k.astype(np.int32))
            return np.where(under, 1.0e-300, up(res + 1.0e-305))
        er = np.maximum(0.0, dn(p[0] - 5.0e-16))
        res = np.ldexp(er, k.astype(np.int32))
        return np.where(under, 0.0, dn_nn(res))
    return (_exp_bound(x_iv[0], False), _exp_bound(x_iv[1], True))

def iv_exp_neg_hi(x_lo, LN2_IV, INV_LN2_IV):
    """Libm-free rigorous upper bound on exp(-x) for x >= x_lo >= 0."""
    x = np.maximum(0.0, np.asarray(x_lo, dtype=np.float64))
    return np.minimum(1.0, iv_exp_arr((-x, -x), LN2_IV, INV_LN2_IV)[1])

def iv_exp_neg_lo(x_hi, LN2_IV, INV_LN2_IV):
    """Libm-free rigorous lower bound on exp(-x) for 0 <= x <= x_hi."""
    x = np.maximum(0.0, np.asarray(x_hi, dtype=np.float64))
    return iv_exp_arr((-x, -x), LN2_IV, INV_LN2_IV)[0]

def iv_log_arr(x_iv, LN2_IV):
    """Libm-free outward-rounded ln(x) on positive float64 interval arrays."""
    def _log_bound(x, want_hi):
        x = np.asarray(x, dtype=np.float64)
        assert np.all(x > 0.0), "nonpositive input in iv_log_arr"
        m, e = np.frexp(x)
        shift = m < 0.7071067811865475
        m = np.where(shift, m * 2.0, m)
        e = np.where(shift, e - 1, e).astype(np.float64)
        t_iv = iv_div_pos((dn(m - 1.0), up(m - 1.0)), (dn(m + 1.0), up(m + 1.0)))
        assert np.all(np.abs(t_iv[0]) <= 0.18) and np.all(np.abs(t_iv[1]) <= 0.18)
        t2_iv = iv_mul(t_iv, t_iv)
        # ln(m) = 2 t sum_{j=0}^9 t^{2j}/(2j+1); remainder <= 2*0.18^21 / (21*(1-0.18^2)) < 2.3e-17 < 5e-17
        p = (dn_f(1.0 / 19.0), up_f(1.0 / 19.0))
        for j in range(8, -1, -1):
            c = (dn_f(1.0 / (2 * j + 1)), up_f(1.0 / (2 * j + 1)))
            p = iv_add(c, iv_mul(t2_iv, p))
        lnm = iv_mul(iv_mul((2.0, 2.0), t_iv), p)
        lnm = (dn(lnm[0] - 5.0e-17), up(lnm[1] + 5.0e-17))
        e_ln2 = (
            np.where(e >= 0.0, dn(e * LN2_IV[0]), dn(e * LN2_IV[1])),
            np.where(e >= 0.0, up(e * LN2_IV[1]), up(e * LN2_IV[0])),
        )
        res = iv_add(lnm, e_ln2)
        return res[1] if want_hi else res[0]
    return (_log_bound(x_iv[0], False), _log_bound(x_iv[1], True))

def sum_up(arr):
    """Higham-certified upper bound on sum of nonnegative float64 array."""
    a = np.asarray(arr, dtype=np.float64).ravel()
    if a.size == 0:
        return 0.0
    assert np.all(a >= 0.0)
    s = float(np.sum(a))
    fac = up_f(1.0 + up_f(2.0 * a.size * (2.0 ** -52)))
    return up_f(up_f(s * fac) + 1.0e-300)

def sum_dn(arr):
    """Higham-certified lower bound on sum of nonnegative float64 array."""
    a = np.asarray(arr, dtype=np.float64).ravel()
    if a.size == 0:
        return 0.0
    assert np.all(a >= 0.0)
    s = float(np.sum(a))
    fac = dn_f(1.0 - up_f(2.0 * a.size * (2.0 ** -52)))
    assert fac > 0.0
    return max(0.0, dn_f(dn_f(s * fac) - 1.0e-300))

def sum_up_axis1(mat):
    """Higham-certified rowwise upper bound on nonnegative 2D float64 array."""
    assert mat.ndim == 2 and np.all(mat >= 0.0)
    s = np.sum(mat, axis=1)
    fac = up_f(1.0 + up_f(2.0 * mat.shape[1] * (2.0 ** -52)))
    return up(up(s * fac) + 1.0e-300)

def matmul_up(A, B):
    """Higham-certified elementwise upper bound on A @ B for nonnegative matrices."""
    assert A.ndim == 2 and B.ndim == 2 and A.shape[1] == B.shape[0]
    M = A.shape[1]
    assert np.all(A >= 0.0) and np.all(B >= 0.0)
    C = A @ B
    fac = up_f(1.0 + up_f(4.0 * M * (2.0 ** -52)))
    return up(up(C * fac) + 1.0e-290)

# ============================================================================
# 2. Rigorous Lower Bound: Golden-Thompson + Onsager + Shifted-Cube + Finner
# ============================================================================

def g_ball_lo_arr(r_hi, R_iv):
    """Rigorous lower bound on g_R(r) for 0 < r <= r_hi (g_R strictly decreasing on (0, 2R))."""
    R_lo, R_hi = R_iv
    twoR_lo = dn_f(2.0 * R_lo)
    active = r_hi < twoR_lo
    rh = np.where(active, np.maximum(r_hi, 1.0e-15), 1.0)
    u_lo = dn_nn(rh / up_f(2.0 * R_hi))
    u_hi = np.minimum(1.0, up(rh / twoR_lo))
    u2_lo = dn_nn(u_lo * u_lo)
    u2_hi = up(u_hi * u_hi)
    u3_hi = up(u2_hi * u_hi)
    u5_lo = dn_nn(dn_nn(u2_lo * u2_lo) * u_lo)
    pos_hi = up(up_f(6.0 / 5.0) + up(1.5 * u3_hi))
    neg_lo = dn_nn(dn_nn(2.0 * u2_lo) + dn_nn(dn_f(1.0 / 5.0) * u5_lo))
    phi_hi = up(up(pos_hi - neg_lo) / R_lo)
    inv_r_lo = dn_nn(1.0 / rh)
    g_lo = np.maximum(0.0, dn(inv_r_lo - phi_hi))
    return np.where(active, g_lo, 0.0)

def compute_lower_bound():
    t0 = time.time()
    mp.iv.dps = 40
    rs_iv = mp.iv.mpf(2)
    n_iv = mp.iv.mpf(3) / (4 * mp.iv.pi * rs_iv ** 3)
    kF_iv = (3 * (mp.iv.pi ** 2) * n_iv) ** (mp.iv.mpf(1) / 3)
    T_iv = (kF_iv ** 2) / 2
    beta_iv = mp.iv.mpf(1) / T_iv
    lam3_iv = (2 * mp.iv.pi * beta_iv) ** (mp.iv.mpf(3) / 2)

    LN2_IV = mp_iv_to_f64(mp.iv.log(2))
    INV_LN2_IV = mp_iv_to_f64(mp.iv.mpf(1) / mp.iv.log(2))
    beta_f = mp_iv_to_f64(beta_iv)

    # Exact rational smearing radius R, tiling cube side L, fugacity x
    R_fr = Fraction(29, 10)
    L_fr = Fraction(39, 10)
    x_fr = Fraction(21, 10)
    K2 = 128
    K3 = 16
    K4 = 12
    K4m = 10
    K3m = 12

    R_iv = mp.iv.mpf(R_fr.numerator) / mp.iv.mpf(R_fr.denominator)
    L_iv = mp.iv.mpf(L_fr.numerator) / mp.iv.mpf(L_fr.denominator)
    x_iv = mp.iv.mpf(x_fr.numerator) / mp.iv.mpf(x_fr.denominator)
    R_f = mp_iv_to_f64(R_iv)
    L_f = mp_iv_to_f64(L_iv)
    v_iv = L_iv ** 3
    C_R_iv = mp.iv.mpf(3) / (5 * R_iv) + (3 * (R_iv ** 2)) / (10 * (rs_iv ** 3))

    # --- 1. Fine uniform dyadic K2^3 grid on [0, 1]^3 for Q_2(mult * beta) ---
    edges2 = np.arange(K2 + 1, dtype=np.float64) / K2
    assert np.all(edges2 * K2 == np.arange(K2 + 1, dtype=np.float64))
    a2 = edges2[:-1]
    b2 = edges2[1:]
    w1d_hi = up(up(b2 - a2) * up(1.0 - dn(0.5 * dn(a2 + b2))))
    W2_hi = up(up(w1d_hi[:, None, None] * w1d_hi[None, :, None]) * w1d_hi[None, None, :])
    B1, B2, B3 = np.meshgrid(b2, b2, b2, indexing="ij")
    A1, A2, A3 = np.meshgrid(a2, a2, a2, indexing="ij")
    r2_hi = up(L_f[1] * iv_sqrt_pos((0.0, up(up(up(B1 * B1) + up(B2 * B2)) + up(B3 * B3))))[1])
    w2_hi = up(up(up(1.0 - A1) * up(1.0 - A2)) * up(1.0 - A3))
    h2_lo = dn_nn(g_ball_lo_arr(r2_hi, R_f) / w2_hi)
    F2_hi = np.minimum(1.0, up(1.0 - iv_exp_neg_lo(up(up(r2_hi * r2_hi) / beta_f[0]), LN2_IV, INV_LN2_IV)))

    def Q2_ub(mult_fr):
        bp_lo = mp_iv_to_f64(beta_iv * mp.iv.mpf(mult_fr.numerator) / mp.iv.mpf(mult_fr.denominator))[0]
        e_hi = iv_exp_neg_hi(dn_nn(bp_lo * h2_lo), LN2_IV, INV_LN2_IV)
        q11 = min(1.0, up_f(8.0 * sum_up(up(W2_hi * e_hi))))
        q20 = min(1.0, up_f(8.0 * sum_up(up(W2_hi * up(F2_hi * e_hi)))))
        return q11, q20

    # --- 2. Finner L^p block-integral matrices on K^3 uniform sub-cubes ---
    def build_Lp_blocks(K, p_int, mult_fr, f_pows, sub):
        need_F = any(fp != 0 for fp in f_pows)
        bp_lo = mp_iv_to_f64(beta_iv * mp.iv.mpf(mult_fr.numerator) / mp.iv.mpf(mult_fr.denominator))[0]
        p_bp_lo = dn_f(p_int * bp_lo)
        h_lo = dn_f(1.0 / K)
        h_hi = up_f(1.0 / K)
        M = K ** 3
        j_arr = np.arange(-sub, sub, dtype=np.float64)
        t_lo = dn(j_arr / sub)
        t_hi = up((j_arr + 1.0) / sub)
        t_lo[0] = -1.0
        t_hi[-1] = 1.0
        abs_mid_lo = np.where(j_arr >= 0, dn(0.5 * dn(t_lo + t_hi)), dn(0.5 * dn((-t_hi) + (-t_lo))))
        wt_1d = up(up(t_hi - t_lo) * up(1.0 - abs_mid_lo))
        W3 = up(up(wt_1d[:, None, None] * wt_1d[None, :, None]) * wt_1d[None, None, :])
        T1_lo, T2_lo, T3_lo = np.meshgrid(t_lo, t_lo, t_lo, indexing="ij")
        T1_hi, T2_hi, T3_hi = np.meshgrid(t_hi, t_hi, t_hi, indexing="ij")

        def bounds_u(d_int, Tlo, Thi):
            a = dn(d_int + Tlo)
            b = up(d_int + Thi)
            u_lo_t = np.where((a <= 0.0) & (b >= 0.0), 0.0, np.minimum(np.abs(a), np.abs(b)))
            u_hi_t = np.maximum(np.abs(a), np.abs(b))
            ul = dn_nn(u_lo_t * h_lo)
            uh = np.minimum(1.0, up(u_hi_t * h_hi))
            return np.minimum(ul, 1.0 - 1.0e-12), uh

        tabs = {fp: np.zeros((K, K, K), dtype=np.float64) for fp in f_pows}
        inv_p_mp = mp.iv.mpf(1) / mp.iv.mpf(p_int)
        for d1 in range(K):
            u1l, u1h = bounds_u(d1, T1_lo, T1_hi)
            for d2 in range(d1, K):
                u2l, u2h = bounds_u(d2, T2_lo, T2_hi)
                for d3 in range(d2, K):
                    u3l, u3h = bounds_u(d3, T3_lo, T3_hi)
                    rh2 = up(up(up(u1h * u1h) + up(u2h * u2h)) + up(u3h * u3h))
                    rh = up(L_f[1] * iv_sqrt_pos((0.0, rh2))[1])
                    wh = up(up(up(1.0 - u1l) * up(1.0 - u2l)) * up(1.0 - u3l))
                    h_lo_v = dn_nn(g_ball_lo_arr(rh, R_f) / wh)
                    ep = iv_exp_neg_hi(dn_nn(p_bp_lo * h_lo_v), LN2_IV, INV_LN2_IV)
                    if need_F:
                        Fh = np.minimum(1.0, up(1.0 - iv_exp_neg_lo(up(up(rh * rh) / beta_f[0]), LN2_IV, INV_LN2_IV)))
                    for fp_tag in f_pows:
                        if fp_tag == 0:
                            s_hi = sum_up(up(W3 * ep))
                        elif fp_tag == 1:
                            Fp = Fh
                            for _ in range(p_int - 1):
                                Fp = up(Fp * Fh)
                            s_hi = sum_up(up(W3 * up(Fp * ep)))
                        elif fp_tag == "1/3":
                            if p_int == 3:
                                Fp = Fh
                            elif p_int == 2:
                                Fp = np.minimum(1.0, cbrt_up_nonneg(up(Fh * Fh)))
                            else:
                                raise ValueError(p_int)
                            s_hi = sum_up(up(W3 * up(Fp * ep)))
                        else:
                            raise ValueError(fp_tag)
                        val = min(1.0, mp_iv_to_f64(mp.iv.mpf(s_hi) ** inv_p_mp)[1])
                        for a, b, c in ((d1, d2, d3), (d1, d3, d2), (d2, d1, d3),
                                        (d2, d3, d1), (d3, d1, d2), (d3, d2, d1)):
                            tabs[fp_tag][a, b, c] = val

        coords = np.array([(i, j, k) for i in range(K) for j in range(K) for k in range(K)], dtype=np.int32)
        da = np.abs(coords[:, None, :] - coords[None, :, :])
        mats = {fp: tabs[fp][da[:, :, 0], da[:, :, 1], da[:, :, 2]] for fp in f_pows}
        orbits = {}
        for idx in range(M):
            c = coords[idx]
            key = tuple(sorted(int(min(c[d], K - 1 - c[d])) for d in range(3)))
            orbits.setdefault(key, []).append(idx)
        orb_reps = [(idxs[0], len(idxs)) for idxs in orbits.values()]
        return M, mats, orb_reps

    # m = 2
    Q11, Q20 = Q2_ub(Fraction(1, 1))

    # m = 3 (K3 = 16, sub = 8)
    M3, m3, _ = build_Lp_blocks(K3, 2, Fraction(1, 1), (0, 1, "1/3"), sub=8)
    A2 = m3[0]
    A2_sq = matmul_up(A2, A2)
    M3_3_lo = mp.iv.mpf(M3) ** 3
    q21_f = mp_iv_to_f64(mp.iv.mpf(sum_up(up(m3[1] * A2_sq))) / M3_3_lo)[1]
    Af3 = m3["1/3"]
    Af3_sq = matmul_up(Af3, Af3)
    q30_f = mp_iv_to_f64(mp.iv.mpf(sum_up(up(Af3 * Af3_sq))) / M3_3_lo)[1]

    # m = 4 (K4 = 12, sub = 8)
    M4, m4, orb4 = build_Lp_blocks(K4, 3, Fraction(1, 1), (0, 1, "1/3"), sub=8)
    A3 = m4[0]
    AF3 = m4[1]
    Af34 = m4["1/3"]
    s22 = 0.0
    s31 = 0.0
    s40 = 0.0
    for a, mult in orb4:
        ea = A3[a]
        fea = AF3[a]
        fa3 = Af34[a]
        U = up(A3 * ea[None, :])
        V22 = up(matmul_up(U, AF3) * U)
        s22 = up_f(s22 + up_f(mult * sum_up(up(fea * sum_up_axis1(V22)))))
        Ub = up(Af34 * ea[None, :])
        V31 = up(matmul_up(Ub, Af34) * Ub)
        s31 = up_f(s31 + up_f(mult * sum_up(up(ea * sum_up_axis1(V31)))))
        U40 = up(Af34 * fa3[None, :])
        V40 = up(matmul_up(U40, Af34) * U40)
        s40 = up_f(s40 + up_f(mult * sum_up(up(fa3 * sum_up_axis1(V40)))))
    M4_4_lo = mp.iv.mpf(M4) ** 4
    q22_f = mp_iv_to_f64(mp.iv.mpf(s22) / M4_4_lo)[1]
    q31_f = mp_iv_to_f64(mp.iv.mpf(s31) / M4_4_lo)[1]
    q40_f = mp_iv_to_f64(mp.iv.mpf(s40) / M4_4_lo)[1]

    # m = 5 via K_4-averaging Jensen: Q_5(beta) <= Q_4(5/3 * beta) on K4m = 10
    M4m, m4m, orb4m = build_Lp_blocks(K4m, 3, Fraction(5, 3), (0,), sub=6)
    A3m = m4m[0]
    s4_5 = 0.0
    for a, mult in orb4m:
        ea = A3m[a]
        U = up(A3m * ea[None, :])
        V = up(matmul_up(U, A3m) * U)
        s4_5 = up_f(s4_5 + up_f(mult * sum_up(up(ea * sum_up_axis1(V)))))
    q5_ub = mp.iv.mpf(mp_iv_to_f64(mp.iv.mpf(s4_5) / (mp.iv.mpf(M4m) ** 4))[1]).b

    # m = 6, 7 via disjoint-triangle Jensen on K3m = 12
    def Q3_mult(mult_fr):
        Mc, mc, _ = build_Lp_blocks(K3m, 2, mult_fr, (0,), sub=4)
        Am = mc[0]
        Am2 = matmul_up(Am, Am)
        return mp_iv_to_f64(mp.iv.mpf(sum_up(up(Am * Am2))) / (mp.iv.mpf(Mc) ** 3))[1]

    q6_ub = (mp.iv.mpf(Q3_mult(Fraction(5, 2))) ** 2).b
    q7_ub = (mp.iv.mpf(Q3_mult(Fraction(7, 2))) ** 2).b

    # m = 8 .. M_MAX - 1 via disjoint-pair matching Jensen on fine Q_2
    M_MAX = 24
    assert float(mp.mpf((2 * x_iv).b)) < M_MAX
    Qm_ub = {5: q5_ub, 6: q6_ub, 7: q7_ub}
    for m in range(8, M_MAX):
        if m % 2 == 0:
            Qm_ub[m] = (mp.iv.mpf(Q2_ub(Fraction(m - 1, 1))[0]) ** (m // 2)).b
        else:
            Qm_ub[m] = (mp.iv.mpf(Q2_ub(Fraction(m, 1))[0]) ** ((m - 1) // 2)).b

    Xi_hi = mp.iv.mpf(1) + 2 * x_iv
    Xi_hi += (mp.iv.mpf(Q20) + mp.iv.mpf(Q11)) * (x_iv ** 2)
    Xi_hi += (mp.iv.mpf(q30_f) / 3 + mp.iv.mpf(q21_f)) * (x_iv ** 3)
    Xi_hi += (mp.iv.mpf(q40_f) / 12 + mp.iv.mpf(q31_f) / 3 + mp.iv.mpf(q22_f) / 4) * (x_iv ** 4)
    for m in range(5, M_MAX):
        Xi_hi += ((2 * x_iv) ** m / mp.iv.mpf(math.factorial(m))) * Qm_ub[m]
    two_x = (2 * x_iv).b
    tail_hi = ((two_x ** M_MAX) / mp.iv.mpf(math.factorial(M_MAX)) / (1 - two_x / (M_MAX + 1))).b
    Xi_hi = (Xi_hi + tail_hi).b

    lb_iv = -C_R_iv + T_iv * mp.iv.log(x_iv * lam3_iv / v_iv) - (T_iv / (n_iv * v_iv)) * mp.iv.log(Xi_hi)
    dt = time.time() - t0
    print(f"# [LB] dt={dt:.2f}s LB>={float(mp.mpf(lb_iv.a)):.8f} "
          f"(Q11={Q11:.5f} Q20={Q20:.5f} q21={q21_f:.5f} q30={q30_f:.5f} "
          f"q22={q22_f:.5f} q31={q31_f:.5f} q40={q40_f:.5f} q5={float(mp.mpf(q5_ub)):.5f})")
    return lb_iv.a

# ============================================================================
# 3. Rigorous Upper Bound: Canonical-Projected Thermal Hartree-Fock
# ============================================================================

def compute_upper_bound():
    t0 = time.time()
    mp.iv.dps = 40
    rs_iv = mp.iv.mpf(2)
    n_iv = mp.iv.mpf(3) / (4 * mp.iv.pi * rs_iv ** 3)
    kF_iv = (3 * (mp.iv.pi ** 2) * n_iv) ** (mp.iv.mpf(1) / 3)
    T_iv = (kF_iv ** 2) / 2
    beta_iv = mp.iv.mpf(1) / T_iv

    LN2_IV = mp_iv_to_f64(mp.iv.log(2))
    INV_LN2_IV = mp_iv_to_f64(mp.iv.mpf(1) / mp.iv.log(2))
    beta_f = mp_iv_to_f64(beta_iv)

    # Exact rational dispersion: eps(k) = k^2/2 - Delta(k),
    # Delta(k) = (2/5 + k^2/50) / (1 + 69/100 k^2 + 17/100 k^4)
    c0_mp = mp.iv.mpf(2) / 5
    c0_f = mp_iv_to_f64(c0_mp)
    c1_f = mp_iv_to_f64(mp.iv.mpf(1) / 50)
    d1_f = mp_iv_to_f64(mp.iv.mpf(69) / 100)
    d2_f = mp_iv_to_f64(mp.iv.mpf(17) / 100)

    def delta_and_eps_f_iv(k_arr):
        s = iv_mul((k_arr, k_arr), (k_arr, k_arr))
        num = iv_add(c0_f, iv_mul(c1_f, s))
        den = iv_add((1.0, 1.0), iv_add(iv_mul(d1_f, s), iv_mul(d2_f, iv_mul(s, s))))
        delta = iv_div_pos(num, den)
        eps = iv_sub(iv_mul((0.5, 0.5), s), delta)
        return delta, eps

    def f_occ_f_iv(eps_iv_arr, mu_f_iv):
        arg = iv_mul(beta_f, iv_sub(eps_iv_arr, mu_f_iv))
        ex = iv_exp_arr(arg, LN2_IV, INV_LN2_IV)
        f_lo, f_hi = iv_div_pos((1.0, 1.0), iv_add(ex, (1.0, 1.0)))
        return (np.maximum(0.0, f_lo), np.minimum(1.0, f_hi))

    # Fine dyadic 1D grid: K_MAX = 8, N1 = 262144 (dk = 2^-15 exact dyadic)
    K_MAX_val = 8.0
    N1 = 262144
    ks = np.arange(N1 + 1, dtype=np.float64) * (K_MAX_val / N1)
    assert np.all(ks * N1 == np.arange(N1 + 1, dtype=np.float64) * K_MAX_val)
    delta_k, eps_k = delta_and_eps_f_iv(ks)

    k0 = ks[:-1]
    k1 = ks[1:]
    k0_2 = iv_mul((k0, k0), (k0, k0))
    k1_2 = iv_mul((k1, k1), (k1, k1))
    k0_3 = iv_mul(k0_2, (k0, k0))
    k1_3 = iv_mul(k1_2, (k1, k1))
    vol3 = iv_div_pos(iv_sub(k1_3, k0_3), (3.0, 3.0))
    vol3 = (np.maximum(0.0, vol3[0]), vol3[1])

    K_MAX_mp = mp.iv.mpf(8)
    inv_pi2_mp = mp.iv.mpf(1) / (mp.iv.pi ** 2)

    def density_iv(mu_mp):
        mu_f = mp_iv_to_f64(mu_mp)
        fv = f_occ_f_iv(eps_k, mu_f)
        lo_s = sum_dn(dn_nn(vol3[0] * fv[0][1:]))
        hi_s = sum_up(up(vol3[1] * fv[1][:-1]))
        rate = (beta_iv * K_MAX_mp - mp.iv.mpf(2) / K_MAX_mp).a
        assert rate > 0
        tail_hi = ((K_MAX_mp ** 2) * mp.iv.exp(-beta_iv * (K_MAX_mp ** 2 / 2 - c0_mp - mu_mp)) / rate).b
        return mp.iv.mpf([(inv_pi2_mp * mp.iv.mpf(lo_s)).a, (inv_pi2_mp * (mp.iv.mpf(hi_s) + tail_hi)).b])

    # Certified 2-point IVT bracket for exact chemical potential mu*
    mu_lo = mp.iv.mpf(-20231) / 100000
    mu_hi = mp.iv.mpf(-20225) / 100000
    d_lo = density_iv(mu_lo)
    d_hi = density_iv(mu_hi)
    assert d_lo.b < n_iv.a and d_hi.a > n_iv.b, "IVT bracket failed for mu*"

    # 1. Exact concave Legendre upper bound on f_kin + f_ent:
    #    f_kin + f_ent = Phi(mu*) + (1/(pi^2 n)) int k^2 Delta(k) f_{mu*}(k) dk
    #    Phi(mu*) <= Phi(mu_lo) + (1 - n(mu_lo)/n) * (mu_hi - mu_lo)
    mu_lo_f = mp_iv_to_f64(mu_lo)
    arg_neg_lo = iv_mul(beta_f, iv_sub(mu_lo_f, eps_k))
    ex_neg_lo = iv_exp_arr(arg_neg_lo, LN2_IV, INV_LN2_IV)
    one_p = (dn(1.0 + ex_neg_lo[0]), up(1.0 + ex_neg_lo[1]))
    ln1p_general = np.maximum(0.0, iv_log_arr(one_p, LN2_IV)[0])
    ln1p_small = dn_nn(ex_neg_lo[0] - up(0.5 * up(ex_neg_lo[0] * ex_neg_lo[0])))
    ln1p_lo = np.maximum(ln1p_general, np.where(ex_neg_lo[0] < 0.1, ln1p_small, 0.0))
    phi_int_lo = sum_dn(dn_nn(vol3[0] * ln1p_lo[1:]))
    Phi_mu_lo_ub = (mu_lo - T_iv * mp.iv.mpf(phi_int_lo) / ((mp.iv.pi ** 2) * n_iv)).b
    slope_ub = (mp.iv.mpf(1) - mp.iv.mpf(d_lo.a) / n_iv).b
    assert slope_ub > 0
    Phi_ub = (Phi_mu_lo_ub + slope_ub * (mu_hi - mu_lo)).b

    # Monotone Delta(k) * f_{mu*}(k) upper bound + exact tail on [K_MAX, inf)
    fv_hi = f_occ_f_iv(eps_k, mp_iv_to_f64(mu_hi))[1]
    del_s_hi = sum_up(up(vol3[1] * up(delta_k[1][:-1] * fv_hi[:-1])))
    rate2 = (beta_iv * K_MAX_mp - mp.iv.mpf(2) / K_MAX_mp).a
    del_tail = (c0_mp * (K_MAX_mp ** 2) * mp.iv.exp(-beta_iv * (K_MAX_mp ** 2 / 2 - c0_mp - mu_hi)) / rate2).b
    delta_ub = ((mp.iv.mpf(del_s_hi) + del_tail) / ((mp.iv.pi ** 2) * n_iv)).b
    kin_ent_ub = (Phi_ub + delta_ub).b

    # 2. Exchange upper bound via exact C^1 antiderivative H(a, b) on N_ex = 4096 over [0, 5]^2
    #    h_ex = 5/4096 exact dyadic; 2 * 4096^4 = 2^49 < 2^53 so integer polynomials are exact float64!
    K_EX_val = 5.0
    N_ex = 4096
    h_ex = K_EX_val / N_ex
    assert h_ex * N_ex == K_EX_val
    ke = np.arange(N_ex + 1, dtype=np.float64) * h_ex
    fe_lo = f_occ_f_iv(delta_and_eps_f_iv(ke)[1], mu_lo_f)[0]

    log_lo = np.zeros(2 * N_ex + 1, dtype=np.float64)
    log_hi = np.zeros(2 * N_ex + 1, dtype=np.float64)
    for m in range(1, 2 * N_ex + 1):
        lo_m, hi_m = mp_iv_to_f64(mp.iv.log(mp.iv.mpf(m)))
        log_lo[m] = lo_m
        log_hi[m] = hi_m

    h4_lo = dn_nn(dn_nn(h_ex * h_ex) * dn_nn(h_ex * h_ex))

    def H_row_prefix(a_int, max_b):
        b_int = np.arange(max_b + 1, dtype=np.int64)
        b = b_int.astype(np.float64)
        a = float(a_int)
        a2 = a * a
        b2 = b * b
        apb = a_int + b_int
        amb = np.abs(a_int - b_int)
        c_log = ((a2 - b2) ** 2) * 0.125
        poly = (a * b * (a2 + b2)) * 0.25
        lratio_lo = np.where(amb > 0, dn(log_lo[apb] - log_hi[amb]), 0.0)
        lratio_hi = np.where(amb > 0, up(log_hi[apb] - log_lo[amb]), 0.0)
        return dn(poly - up(c_log * lratio_hi)), up(poly - dn(c_log * lratio_lo))

    H_prev_lo, H_prev_hi = H_row_prefix(0, 1)
    row_sums = np.zeros(N_ex, dtype=np.float64)
    for i in range(N_ex):
        H_cur_lo, H_cur_hi = H_row_prefix(i + 1, i + 1)
        if i == 0:
            Hp_lo = np.array([H_prev_lo[0], H_cur_lo[0]], dtype=np.float64)
            Hp_hi = np.array([H_prev_hi[0], H_cur_hi[0]], dtype=np.float64)
        else:
            Hp_lo = np.append(H_prev_lo, H_cur_lo[i])
            Hp_hi = np.append(H_prev_hi, H_cur_hi[i])
        W_row_lo = np.maximum(0.0, dn(dn(H_cur_lo[1:] + Hp_lo[:-1]) - up(H_cur_hi[:-1] + Hp_hi[1:])))
        sym_w = np.full(i + 1, 2.0, dtype=np.float64)
        sym_w[i] = 1.0
        prod_row = dn_nn(dn_nn(fe_lo[i + 1] * fe_lo[1:i + 2]) * dn_nn(sym_w * W_row_lo))
        row_sums[i] = sum_dn(dn_nn(prod_row * h4_lo))
        H_prev_lo, H_prev_hi = H_cur_lo, H_cur_hi

    ex_int_lo = sum_dn(row_sums)
    ex_ub = (-mp.iv.mpf(ex_int_lo) / (2 * (mp.iv.pi ** 3) * n_iv)).b
    ub_total = (kin_ent_ub + ex_ub).b
    dt = time.time() - t0
    print(f"# [UB] dt={dt:.2f}s UB<={float(mp.mpf(ub_total)):.8f} "
          f"(kin+ent<={float(mp.mpf(kin_ent_ub)):.7f} ex<={float(mp.mpf(ex_ub)):.7f})")
    return ub_total

# ============================================================================
# 4. Outward-Rounded Exact Rational Formatting & Main Entry Point
# ============================================================================

def outward_decimal_bounds(lb_mp, ub_mp, decimals=7):
    scale = 10 ** decimals
    lo_int = int(mp.floor(mp.mpf(lb_mp) * scale))
    hi_int = int(mp.ceil(mp.mpf(ub_mp) * scale))
    while mp.iv.mpf(lo_int) / scale > lb_mp:
        lo_int -= 1
    while mp.iv.mpf(hi_int) / scale < ub_mp:
        hi_int += 1
    assert mp.iv.mpf(lo_int) / scale <= lb_mp
    assert mp.iv.mpf(hi_int) / scale >= ub_mp
    assert lo_int < hi_int

    def fmt_int(n_int):
        sign = "-" if n_int < 0 else ""
        a = abs(n_int)
        return f"{sign}{a // scale}.{a % scale:0{decimals}d}"

    lo_s = fmt_int(lo_int)
    hi_s = fmt_int(hi_int)
    assert Fraction(lo_s) == Fraction(lo_int, scale)
    assert Fraction(hi_s) == Fraction(hi_int, scale)
    return lo_s, hi_s

def main():
    t0 = time.time()
    ub_mp = compute_upper_bound()
    lb_mp = compute_lower_bound()
    lo_s, hi_s = outward_decimal_bounds(lb_mp, ub_mp, decimals=7)
    print(f"# [TOTAL] dt={time.time() - t0:.2f}s interval=[{lo_s}, {hi_s}] width={float(Fraction(hi_s) - Fraction(lo_s)):.7f}")
    print(json.dumps({"interval": [lo_s, hi_s]}))

if __name__ == "__main__":
    main()
