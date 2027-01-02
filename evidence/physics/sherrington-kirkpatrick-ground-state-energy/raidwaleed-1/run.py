#!/usr/bin/env python3
"""
Certified Zero-Temperature Two-Sided Enclosure of the Sherrington-Kirkpatrick
Ground-State Energy Density (Parisi Constant P_*).

100% self-contained pure Python 3.12 stdlib + NumPy implementation using:
  - Outward-rounded IEEE-754 Double-Double (DD) Ball Arithmetic (zero libm trust),
    accelerated via exact IEEE-754 bit-sliced Ozaki matrix multiplication, Lobatto
    nodal 2D Chebyshev multiplication, upper-triangular restriction, and exact
    Chebyshev-U Green's-function zero-wrapping 2D composition
  - 3-region Pythagorean split (TAU1=3/5, S1=4/5, T1=9/25; S0=0.001)
  - Global C^3 5-BC Primal PDE certification (Dawson integrating-factor bound in
    Region 3, global C^1 self-similar barrier psi = 1 + 2*u_z bootstrap in Region 2,
    parabolic Gronwall in Region 1, and Girsanov-Pinsker L^1 drift closure)
  - Exact L^1 Fokker-Planck contraction with 3-tier outer domain
    ([s*Z, 0.20] U [0.20, 1.80] U [1.80, 15.6]) & exact C^1 zero-defect splices
  - Region 3 Fredholm eigenmode barriers (g0_sup, g0_sub, g1) + adjoint supersolution
  - Exact Auffinger-Chen dual optimality certificate Psi_lo(t) >= 0 on [0, 1]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
import fractions
import json
import math
import sys
import time
import numpy as np

# =============================================================================
# 1. Exact IEEE-754 Double-Double & DD Ball Arithmetic (100% libm-free!)
# =============================================================================
U_F64 = 2.0 ** -53          # 1.1102230246251565e-16
ONE_P = 1.0 + 2.0 ** -51    # strictly > 1 + 2*U_F64
TINY_RAD = 2.0 ** -950      # safely above float64 subnormal range (~1.16e-286)
DEC_SAFE_RAD = 2.0 ** -180  # ~6.52e-55: >> 80-digit Decimal rounding (~1e-78), << DD prec (~1e-32)
SPLIT = 134217729.0         # 2^27 + 1 (exact Veltkamp split constant)

def up_add(x, y):
    return (x + y) * ONE_P + TINY_RAD

def up_mul(x, y):
    return (x * y) * ONE_P + TINY_RAD

def two_sum(a, b):
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e

def two_prod(a, b):
    ca = SPLIT * a
    ah = ca - (ca - a)
    al = a - ah
    cb = SPLIT * b
    bh = cb - (cb - b)
    bl = b - bh
    p = a * b
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e

def dd_add(ah, al, bh, bl):
    sh, se = two_sum(ah, bh)
    th, te = two_sum(al, bl)
    vh, ve = two_sum(sh, se + th)
    return two_sum(vh, te + ve)

def dd_sub(ah, al, bh, bl):
    return dd_add(ah, al, -bh, -bl)

def dd_mul(ah, al, bh, bl):
    ph, pe = two_prod(ah, bh)
    s = ((pe + ah * bl) + al * bh) + al * bl
    return two_sum(ph, s)

def dd_div(ah, al, bh, bl):
    q1 = ah / bh
    ph, pl = dd_mul(q1, np.zeros_like(q1), bh, bl)
    rh, rl = dd_sub(ah, al, ph, pl)
    q2 = (rh + rl) / bh
    sh, sl = two_sum(q1, q2)
    ph2, pl2 = dd_mul(sh, sl, bh, bl)
    rh2, rl2 = dd_sub(ah, al, ph2, pl2)
    q3 = (rh2 + rl2) / bh
    return dd_add(sh, sl, q3, np.zeros_like(q3))

def dd_matvec(Ah, Al, xh, xl):
    Ph, Pl = dd_mul(Ah, Al, xh[None, :], xl[None, :])
    while Ph.shape[1] > 1:
        m = Ph.shape[1]; half = m // 2
        nh, nl = dd_add(Ph[:, :half], Pl[:, :half], Ph[:, half:2*half], Pl[:, half:2*half])
        if m % 2 == 1:
            nh = np.concatenate([nh, Ph[:, -1:]], axis=1)
            nl = np.concatenate([nl, Pl[:, -1:]], axis=1)
        Ph, Pl = nh, nl
    return Ph[:, 0], Pl[:, 0]

def dd_matmul_2d(Ah, Al, Bh, Bl):
    Ph, Pl = dd_mul(Ah[:, :, None], Al[:, :, None], Bh[None, :, :], Bl[None, :, :])
    while Ph.shape[1] > 1:
        m = Ph.shape[1]; half = m // 2
        nh, nl = dd_add(Ph[:, :half, :], Pl[:, :half, :], Ph[:, half:2*half, :], Pl[:, half:2*half, :])
        if m % 2 == 1:
            nh = np.concatenate([nh, Ph[:, -1:, :]], axis=1)
            nl = np.concatenate([nl, Pl[:, -1:, :]], axis=1)
        Ph, Pl = nh, nl
    return Ph[:, 0, :], Pl[:, 0, :]

def check(cond, msg=""):
    if not cond:
        raise RuntimeError(msg or "Certification check failed")

def dd_from_decimal(d, extra_rad=0.0):
    with localcontext() as ctx:
        ctx.prec = 90
        d = Decimal(d)
        hi = float(d)
        rem1 = d - Decimal(hi)
        lo = float(rem1)
        rem2 = abs(rem1 - Decimal(lo))
        rad = up_add(float(rem2) * ONE_P + TINY_RAD, extra_rad)
        check(math.isfinite(hi) and math.isfinite(lo) and math.isfinite(rad) and rad >= 0.0, "Non-finite dd_from_decimal")
        check(Decimal(hi) + Decimal(lo) - Decimal(rad) <= d, "dd_from_decimal lo failed")
        check(d <= Decimal(hi) + Decimal(lo) + Decimal(rad), "dd_from_decimal hi failed")
    return hi, lo, rad

def dd_to_decimal_iv(hi, lo, rad):
    fh, fl, fr = float(hi), float(lo), float(rad)
    check(math.isfinite(fh) and math.isfinite(fl) and math.isfinite(fr) and fr >= 0.0, "Non-finite dd_to_decimal_iv")
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.rounding = ROUND_FLOOR
        d_lo = Decimal(fh) + Decimal(fl) - Decimal(fr)
        ctx.rounding = ROUND_CEILING
        d_hi = Decimal(fh) + Decimal(fl) + Decimal(fr)
    return d_lo, d_hi

def ball_zero(shape):
    return np.zeros(shape), np.zeros(shape), np.zeros(shape)

def ball_exact(ah, al=None):
    if al is None:
        al = np.zeros_like(ah) if isinstance(ah, np.ndarray) else 0.0
    ar = np.zeros_like(ah) if isinstance(ah, np.ndarray) else 0.0
    return ah, al, ar

def ball_add(a, b):
    ah, al, ar = a
    bh, bl, br = b
    sh, se = two_sum(ah, bh)
    th, te = two_sum(al, bl)
    c = se + th
    vh, ve = two_sum(sh, c)
    w = te + ve
    zh, zl = two_sum(vh, w)
    err = up_mul(U_F64, up_add(np.abs(c), np.abs(w)))
    zr = up_add(up_add(ar, br), err)
    return zh, zl, zr

def ball_neg(a):
    return -a[0], -a[1], a[2]

def ball_sub(a, b):
    return ball_add(a, ball_neg(b))

def ball_mul(a, b):
    ah, al, ar = a
    bh, bl, br = b
    ph, pe = two_prod(ah, bh)
    t1 = ah * bl
    t2 = al * bh
    t3 = al * bl
    s1 = t1 + t2
    s2 = pe + s1
    s3 = s2 + t3
    zh, zl = two_sum(ph, s3)
    err_sum = up_add(
        up_add(up_add(np.abs(t1), np.abs(t2)), np.abs(t3)),
        up_add(up_add(np.abs(s1), np.abs(s2)), np.abs(s3))
    )
    round_err = up_mul(U_F64, err_sum)
    abs_a = up_add(np.abs(ah), np.abs(al))
    abs_b = up_add(np.abs(bh), np.abs(bl))
    prop_err = up_add(up_add(up_mul(abs_a, br), up_mul(abs_b, ar)), up_mul(ar, br))
    zr = up_add(prop_err, round_err)
    return zh, zl, zr

def ball_pow2_scale(a, p):
    """Exact scaling by 2^p (guards subnormal underflow when p < 0 with + TINY_RAD)."""
    s = 2.0 ** p
    r = a[2] * s + (TINY_RAD if p < 0 else 0.0)
    return a[0] * s, a[1] * s, r

def ball_sum_axis(a, axis=-1):
    ah, al, ar = a
    ah = np.moveaxis(ah, axis, 0)
    al = np.moveaxis(al, axis, 0)
    ar = np.moveaxis(ar, axis, 0)
    while ah.shape[0] > 1:
        m = ah.shape[0]; half = m // 2
        nh, nl, nr = ball_add(
            (ah[:half], al[:half], ar[:half]),
            (ah[half:2*half], al[half:2*half], ar[half:2*half])
        )
        if m % 2 == 1:
            nh = np.concatenate([nh, ah[-1:]], axis=0)
            nl = np.concatenate([nl, al[-1:]], axis=0)
            nr = np.concatenate([nr, ar[-1:]], axis=0)
        ah, al, ar = nh, nl, nr
    return ah[0], al[0], ar[0]

def ball_abs_ub(a):
    ah, al, ar = a
    return up_add(up_add(np.abs(ah), np.abs(al)), ar)

def up_sum_all(arr):
    """Certified float64 upper bound on sum of nonnegative array elements."""
    v = np.asarray(arr, dtype=np.float64).ravel()
    if v.size == 0:
        return 0.0
    while v.size > 1:
        m = v.size; h = m // 2
        nv = up_add(v[:h], v[h:2*h])
        if m % 2 == 1:
            nv = np.concatenate([nv, v[-1:]])
        v = nv
    return float(v[0])

def _ozaki_slice_rows(M, n_slices=3, bits=18):
    """Exact bit-slice along axis 1 using pure IEEE-754 bit operations (ZERO libm!)."""
    rem = np.ascontiguousarray(M, dtype=np.float64).copy()
    slices = []
    shift_exp = 52 - bits
    for _ in range(n_slices):
        row_max = np.max(np.abs(rem), axis=1, keepdims=True)
        ubits = row_max.view(np.uint64)
        exp_biased = ((ubits >> np.uint64(52)) & np.uint64(0x7FF)).astype(np.int64)
        valid = (exp_biased >= (1022 - 400)) & (exp_biased <= (1022 + 450))
        tau_exp = np.where(valid, exp_biased + shift_exp + 1, 0).astype(np.uint64)
        tau_bits = np.where(valid, (tau_exp << np.uint64(52)) | np.uint64(1 << 51), np.uint64(0))
        tau = tau_bits.view(np.float64)
        s = np.where(valid, (rem + tau) - tau, 0.0)
        slices.append(s)
        rem = rem - s
    return slices, rem

def ball_matmul(A, B):
    """Certified 100% outward-rounded DD Ball matmul A (m,k) @ B (k,n) via Ozaki exact slicing."""
    Ah, Al, Ar = A
    Bh, Bl, Br = B
    m, k = Ah.shape
    k2, n = Bh.shape
    check(k == k2 and k <= 16384, f"ball_matmul shape/k error: {(m, k)} x {(k2, n)}")
    check(bool(np.all(np.isfinite(Ah)) and np.all(np.isfinite(Al)) and np.all(np.isfinite(Ar))
               and np.all(np.isfinite(Bh)) and np.all(np.isfinite(Bl)) and np.all(np.isfinite(Br))),
          "Non-finite input to ball_matmul")
    if k == 0 or m == 0 or n == 0:
        return ball_zero((m, n))
    # Small matmuls: direct 3D exact path has lower overhead
    if m * k * n <= 16384:
        prod = ball_mul(
            (Ah[:, :, None], Al[:, :, None], Ar[:, :, None]),
            (Bh[None, :, :], Bl[None, :, :], Br[None, :, :])
        )
        return ball_sum_axis(prod, axis=1)
    As, Arem = _ozaki_slice_rows(Ah, 3, 18)
    Bs_T, Brem_T = _ozaki_slice_rows(Bh.T, 3, 18)
    Bs = [np.ascontiguousarray(s.T) for s in Bs_T]
    Brem = np.ascontiguousarray(Brem_T.T)
    zh = np.zeros((m, n)); zl = np.zeros((m, n)); zr = np.zeros((m, n))
    z0 = np.zeros((m, n))
    for p in range(3):
        Ap = As[p]
        if not np.any(Ap): continue
        for q in range(3):
            Bq = Bs[q]
            if not np.any(Bq): continue
            zh, zl, zr = ball_add((zh, zl, zr), (Ap @ Bq, z0, z0))
    gamma_k = up_mul(2.0 * float(k), U_F64)
    mul_ub = 1.0 + 2.0 * gamma_k
    abs_Ah = np.abs(Ah); abs_Bh = np.abs(Bh)
    abs_Al = np.abs(Al); abs_Bl = np.abs(Bl)
    abs_Arem = np.abs(Arem); abs_Brem = np.abs(Brem)
    k_tiny = float(k) * TINY_RAD
    def add_f64(X, Y, absX, absY):
        nonlocal zh, zl, zr
        if not (np.any(X) and np.any(Y)): return
        P = X @ Y
        errP = up_mul(gamma_k, up_mul(mul_ub, absX @ absY) + k_tiny) + k_tiny
        zh, zl, zr = ball_add((zh, zl, zr), (P, z0, errP))
    for p in range(3):
        if np.any(As[p]) and np.any(Brem): add_f64(As[p], Brem, np.abs(As[p]), abs_Brem)
    for q in range(3):
        if np.any(Arem) and np.any(Bs[q]): add_f64(Arem, Bs[q], abs_Arem, np.abs(Bs[q]))
    add_f64(Arem, Brem, abs_Arem, abs_Brem)
    add_f64(Ah, Bl, abs_Ah, abs_Bl)
    add_f64(Al, Bh, abs_Al, abs_Bh)
    add_f64(Al, Bl, abs_Al, abs_Bl)
    has_Ar = bool(np.any(Ar)); has_Br = bool(np.any(Br))
    if has_Ar or has_Br:
        abs_A = up_add(abs_Ah, abs_Al); abs_B = up_add(abs_Bh, abs_Bl)
        prop = np.zeros((m, n))
        if has_Br: prop = up_add(prop, up_mul(mul_ub, abs_A @ Br) + k_tiny)
        if has_Ar: prop = up_add(prop, up_mul(mul_ub, Ar @ abs_B) + k_tiny)
        if has_Ar and has_Br: prop = up_add(prop, up_mul(mul_ub, Ar @ Br) + k_tiny)
        zr = up_add(zr, prop)
    return zh, zl, zr

# =============================================================================
# 2. Exact Decimal pi, cos, exp, ln (libm-free, 65 digits)
# =============================================================================
def dec_pi(prec=65):
    with localcontext() as ctx:
        ctx.prec = prec + 12
        def atan_inv(n):
            inv_n2 = Decimal(1) / Decimal(n * n)
            term = Decimal(1) / Decimal(n)
            s = term; k = 1
            while True:
                term = -term * inv_n2
                add = term / (2 * k + 1)
                s_new = s + add
                if s_new == s: break
                s = s_new; k += 1
            return s
        p = 4 * (4 * atan_inv(5) - atan_inv(239))
    with localcontext() as ctx:
        ctx.prec = prec
        return +p

def dec_cos(x, prec=65):
    with localcontext() as ctx:
        ctx.prec = prec + 12
        x = Decimal(x); x2 = x * x
        term = Decimal(1); s = term; k = 1
        while True:
            term = -term * x2 / Decimal((2 * k - 1) * (2 * k))
            s_new = s + term
            if s_new == s: break
            s = s_new; k += 1
    with localcontext() as ctx:
        ctx.prec = prec
        return +s

PI_DEC = dec_pi(80)

# =============================================================================
# 3. Exact DD Ball Chebyshev Coefficient Operations (1D & 2D)
# =============================================================================
def ball_cheb_pad(C, shape):
    ch, cl, cr = C
    nh = np.zeros(shape); nl = np.zeros(shape); nr = np.zeros(shape)
    sl = tuple(slice(0, s) for s in ch.shape)
    nh[sl] = ch; nl[sl] = cl; nr[sl] = cr
    return nh, nl, nr

def ball_cheb_add(A, B):
    sa, sb = A[0].shape, B[0].shape
    if sa == sb:
        return ball_add(A, B)
    sh = tuple(max(x, y) for x, y in zip(sa, sb))
    return ball_add(ball_cheb_pad(A, sh), ball_cheb_pad(B, sh))

def ball_cheb_sub(A, B):
    return ball_cheb_add(A, ball_neg(B))

def ball_cheb_l1_norm(C):
    check(bool(np.all(np.isfinite(C[0])) and np.all(np.isfinite(C[1])) and np.all(np.isfinite(C[2]))), "Non-finite ball in l1_norm")
    return up_sum_all(ball_abs_ub(C))

def ball_cheb_enclosure_1d(C):
    """Certified (Decimal_lo, Decimal_hi) bounds on sum_{k=0}^N c_k T_k(u) for all u in [-1, 1]."""
    c0_lo, c0_hi = dd_to_decimal_iv(C[0][0], C[1][0], C[2][0])
    tail = up_sum_all(ball_abs_ub((C[0][1:], C[1][1:], C[2][1:])))
    with localcontext() as ctx:
        ctx.prec = 80
        td = Decimal(tail)
        ctx.rounding = ROUND_FLOOR
        lo = c0_lo - td
        ctx.rounding = ROUND_CEILING
        hi = c0_hi + td
    return lo, hi

def ball_cheb_eval_end(C, side, axis=-1):
    """Exact evaluation at u = +1 (side=+1) or u = -1 (side=-1) along axis."""
    ch, cl, cr = C
    if side == -1:
        n = ch.shape[axis]
        sgn = np.where((np.arange(n) % 2) == 1, -1.0, 1.0)
        sh = [1] * ch.ndim; sh[axis] = n; sgn = sgn.reshape(sh)
        ch = ch * sgn; cl = cl * sgn
    return ball_sum_axis((ch, cl, cr), axis=axis)

def ball_cheb_diff_1d(C, sc_ball, axis=-1):
    """
    Exact Chebyshev differentiation along axis, scaled by sc_ball = 2/(b-a).
    Input length N+1 -> output length max(N, 1).
    """
    ch = np.moveaxis(C[0], axis, 0)
    cl = np.moveaxis(C[1], axis, 0)
    cr = np.moveaxis(C[2], axis, 0)
    L = ch.shape[0]
    if L <= 1:
        out_sh = (1,) + ch.shape[1:]
        return tuple(np.moveaxis(x, 0, axis) for x in ball_zero(out_sh))
    N = L - 1
    dh = np.zeros((N,) + ch.shape[1:])
    dl = np.zeros_like(dh)
    dr = np.zeros_like(dh)
    # Backward recurrence: d[k-1] = d[k+1] + 2*k*c[k] for k = N..2; d[0] = 0.5*d[2] + c[1]
    for k in range(N, 0, -1):
        # 2*k*c[k] is exact for k < 2^51 if k is power of 2, else use ball_mul with exact integer 2*k!
        if k == 1:
            term = (ch[1], cl[1], cr[1])
            if N >= 3:
                half_d2 = ball_pow2_scale((dh[2], dl[2], dr[2]), -1)
                dh[0], dl[0], dr[0] = ball_add(half_d2, term)
            else:
                dh[0], dl[0], dr[0] = term
        else:
            # 2*k is exact float64 (N < 1000)
            term = ball_mul((float(2 * k), 0.0, 0.0), (ch[k], cl[k], cr[k]))
            if k + 1 < N:
                dh[k-1], dl[k-1], dr[k-1] = ball_add((dh[k+1], dl[k+1], dr[k+1]), term)
            else:
                dh[k-1], dl[k-1], dr[k-1] = term
    dh, dl, dr = ball_mul((dh, dl, dr), sc_ball)
    return np.moveaxis(dh, 0, axis), np.moveaxis(dl, 0, axis), np.moveaxis(dr, 0, axis)

def ball_cheb_defint_1d(C, hlf_ball, axis=-1):
    """Exact definite integral int_a^b f(x) dx = hlf * sum_{k even} (2/(1-k^2)) c_k."""
    ch = np.moveaxis(C[0], axis, 0)
    cl = np.moveaxis(C[1], axis, 0)
    cr = np.moveaxis(C[2], axis, 0)
    L = ch.shape[0]
    evens = list(range(0, L, 2))
    wh = np.zeros(len(evens)); wl = np.zeros(len(evens)); wr = np.zeros(len(evens))
    with localcontext() as ctx:
        ctx.prec = 80
        for idx, k in enumerate(evens):
            wh[idx], wl[idx], wr[idx] = dd_from_decimal(Decimal(2) / Decimal(1 - k * k), extra_rad=DEC_SAFE_RAD)
    sh = [len(evens)] + [1] * (ch.ndim - 1)
    terms = ball_mul((ch[evens], cl[evens], cr[evens]), (wh.reshape(sh), wl.reshape(sh), wr.reshape(sh)))
    tot = ball_sum_axis(terms, axis=0)
    return ball_mul(tot, hlf_ball)

def ball_cheb_antideriv_1d(C, hlf_ball, from_right=True):
    """
    Exact 1D Chebyshev antiderivative on [a, b]:
      if from_right=True:  returns coeffs of int_x^b f(r) dr  (vanishes at u=+1)
      if from_right=False: returns coeffs of int_a^x f(r) dr  (vanishes at u=-1)
    Input length L = N+1 -> output length L+1 = N+2.
    """
    ch, cl, cr = C
    L = ch.shape[0]
    Fh = np.zeros(L + 1); Fl = np.zeros(L + 1); Fr = np.zeros(L + 1)
    # First compute F(u) = int f(u) du with F_0 = 0
    if L >= 3:
        Fh[1], Fl[1], Fr[1] = ball_sub((ch[0], cl[0], cr[0]), ball_pow2_scale((ch[2], cl[2], cr[2]), -1))
    else:
        Fh[1], Fl[1], Fr[1] = ch[0], cl[0], cr[0]
    with localcontext() as ctx:
        ctx.prec = 80
        for m in range(2, L + 1):
            inv2m = dd_from_decimal(Decimal(1) / Decimal(2 * m), extra_rad=DEC_SAFE_RAD)
            cm1 = (ch[m-1], cl[m-1], cr[m-1])
            if m + 1 < L:
                diff = ball_sub(cm1, (ch[m+1], cl[m+1], cr[m+1]))
            else:
                diff = cm1
            Fh[m], Fl[m], Fr[m] = ball_mul(diff, inv2m)
    if from_right:
        # int_u^1 f = F(1) - F(u) -> negate F[1:] and set F[0] = sum_{m>=1} F[m]
        f1 = ball_sum_axis((Fh[1:], Fl[1:], Fr[1:]), axis=0)
        Fh[0], Fl[0], Fr[0] = f1
        Fh[1:] = -Fh[1:]; Fl[1:] = -Fl[1:]
    else:
        # int_{-1}^u f = F(u) - F(-1) -> set F[0] = -sum_{m>=1} (-1)^m F[m]
        fm1 = ball_cheb_eval_end((Fh, Fl, Fr), -1, axis=0)
        Fh[0], Fl[0], Fr[0] = ball_neg(fm1)
    return ball_mul((Fh, Fl, Fr), hlf_ball)

def ball_cheb_mul_T1(C, axis=-1):
    """Exact multiplication by T_1(u) = u along axis. Length L -> L+1."""
    ch = np.moveaxis(C[0], axis, 0)
    cl = np.moveaxis(C[1], axis, 0)
    cr = np.moveaxis(C[2], axis, 0)
    L = ch.shape[0]
    out_sh = (L + 1,) + ch.shape[1:]
    oh, ol, orr = ball_zero(out_sh)
    if L == 1:
        oh[1], ol[1], orr[1] = ch[0], cl[0], cr[0]
    else:
        # k = 0: 0.5 * c[1]
        oh[0], ol[0], orr[0] = ball_pow2_scale((ch[1], cl[1], cr[1]), -1)
        # k = 1: c[0] + (0.5*c[2] if L > 2 else 0)
        if L > 2:
            oh[1], ol[1], orr[1] = ball_add((ch[0], cl[0], cr[0]), ball_pow2_scale((ch[2], cl[2], cr[2]), -1))
        else:
            oh[1], ol[1], orr[1] = ch[0], cl[0], cr[0]
        # k = 2..L-2: 0.5*(c[k-1] + c[k+1])
        if L > 3:
            s_mid = ball_add((ch[1:L-2], cl[1:L-2], cr[1:L-2]), (ch[3:L], cl[3:L], cr[3:L]))
            oh[2:L-1], ol[2:L-1], orr[2:L-1] = ball_pow2_scale(s_mid, -1)
        # k = L-1 (if L >= 3): 0.5*c[L-2]
        if L >= 3:
            oh[L-1], ol[L-1], orr[L-1] = ball_pow2_scale((ch[L-2], cl[L-2], cr[L-2]), -1)
        # k = L: 0.5*c[L-1]
        oh[L], ol[L], orr[L] = ball_pow2_scale((ch[L-1], cl[L-1], cr[L-1]), -1)
    return np.moveaxis(oh, 0, axis), np.moveaxis(ol, 0, axis), np.moveaxis(orr, 0, axis)

def ball_cheb_mul_linear(C, a0_ball, a1_ball, axis=-1):
    """Exact multiplication by a0 + a1*T_1(u) along axis."""
    t0 = ball_mul(C, a0_ball)
    t1 = ball_mul(ball_cheb_mul_T1(C, axis=axis), a1_ball)
    return ball_cheb_add(t0, t1)

def ball_cheb_mul_1d(a, b):
    """Exact certified 1D Chebyshev multiplication along the last axis."""
    M = a[0].shape[-1]; N = b[0].shape[-1]; L = M + N - 1
    ah, al, ar = a; bh, bl, br = b
    Ph, Pl, Pr = ball_mul(
        (0.5 * ah[..., :, None], 0.5 * al[..., :, None], 0.5 * ar[..., :, None] + TINY_RAD),
        (bh[..., None, :], bl[..., None, :], br[..., None, :])
    )
    batch_shape = np.broadcast_shapes(ah.shape[:-1], bh.shape[:-1])
    eh, el, er = ball_zero(batch_shape + (L,))
    for i in range(M):
        pi = (Ph[..., i, :], Pl[..., i, :], Pr[..., i, :])
        sh, sl, sr = ball_add((eh[..., i:i+N], el[..., i:i+N], er[..., i:i+N]), pi)
        eh[..., i:i+N], el[..., i:i+N], er[..., i:i+N] = sh, sl, sr
        j_split = min(i + 1, N)
        k0 = i - j_split + 1; k1 = i + 1
        p_rev = (pi[0][..., :j_split][..., ::-1], pi[1][..., :j_split][..., ::-1], pi[2][..., :j_split][..., ::-1])
        sh, sl, sr = ball_add((eh[..., k0:k1], el[..., k0:k1], er[..., k0:k1]), p_rev)
        eh[..., k0:k1], el[..., k0:k1], er[..., k0:k1] = sh, sl, sr
        if j_split < N:
            m_rem = N - j_split
            p_rem = (pi[0][..., j_split:], pi[1][..., j_split:], pi[2][..., j_split:])
            sh, sl, sr = ball_add((eh[..., 1:1+m_rem], el[..., 1:1+m_rem], er[..., 1:1+m_rem]), p_rem)
            eh[..., 1:1+m_rem], el[..., 1:1+m_rem], er[..., 1:1+m_rem] = sh, sl, sr
    return eh, el, er

def ball_cheb_mul_1d_axis0(g_1d, C_2d):
    """Exact multiplication of 2D Chebyshev C_2d (Ms, Mz) by 1D g_1d (Kg,) along axis 0."""
    Ct = (C_2d[0].T, C_2d[1].T, C_2d[2].T)
    gt = (g_1d[0][None, :], g_1d[1][None, :], g_1d[2][None, :])
    Pt = ball_cheb_mul_1d(gt, Ct)
    return Pt[0].T, Pt[1].T, Pt[2].T

_T_NODAL_CACHE = {}
def _get_nodal_ops(deg_in, deg_out):
    """Cached exact DD ball evaluation matrix T (deg_out+1, deg_in+1) at Lobatto(deg_out) nodes, and V2C."""
    y_dec, V2C_b = _unit_v2c_ball(deg_out)
    key = (deg_in, deg_out)
    T_b = _T_NODAL_CACHE.get(key)
    if T_b is None:
        # T_k(-cos(j*pi/N)) = (-1)^k cos(j*k*pi/N) — exact lookup from cached cos table!
        cos_h, cos_l, cos_r = _UNIT_COS_CACHE[deg_out]
        j_idx = np.arange(deg_out + 1)[:, None]
        k_idx = np.arange(deg_in + 1)[None, :]
        idx = (j_idx * k_idx) % (2 * deg_out)
        sgn = np.where((k_idx % 2) == 1, -1.0, 1.0)
        Th = cos_h[idx] * sgn
        Tl = cos_l[idx] * sgn
        Tr = cos_r[idx].copy()
        T_b = (Th, Tl, Tr)
        _T_NODAL_CACHE[key] = T_b
    return T_b, V2C_b

def ball_cheb_mul_2d(A, B):
    """Exact certified 2D Chebyshev multiplication via Lobatto nodal Ozaki DD Ball matmul."""
    Ms, Mz = A[0].shape; Ns, Nz = B[0].shape
    Ls = Ms + Ns - 1; Lz = Mz + Nz - 1
    if Ls * Lz <= 128:
        if Ms > Ns:
            A, B = B, A
            Ms, Mz = A[0].shape; Ns, Nz = B[0].shape
        Eh, El, Er = ball_zero((Ls, Lz))
        for i in range(Ms):
            ai = (0.5 * A[0][i:i+1, :], 0.5 * A[1][i:i+1, :], 0.5 * A[2][i:i+1, :] + TINY_RAD)
            P = ball_cheb_mul_1d(ai, B)
            sh, sl, sr = ball_add((Eh[i:i+Ns], El[i:i+Ns], Er[i:i+Ns]), P)
            Eh[i:i+Ns], El[i:i+Ns], Er[i:i+Ns] = sh, sl, sr
            j_split = min(i + 1, Ns)
            k0 = i - j_split + 1; k1 = i + 1
            p_rev = (P[0][:j_split][::-1], P[1][:j_split][::-1], P[2][:j_split][::-1])
            sh, sl, sr = ball_add((Eh[k0:k1], El[k0:k1], Er[k0:k1]), p_rev)
            Eh[k0:k1], El[k0:k1], Er[k0:k1] = sh, sl, sr
            if j_split < Ns:
                m_rem = Ns - j_split
                p_rem = (P[0][j_split:], P[1][j_split:], P[2][j_split:])
                sh, sl, sr = ball_add((Eh[1:1+m_rem], El[1:1+m_rem], Er[1:1+m_rem]), p_rem)
                Eh[1:1+m_rem], El[1:1+m_rem], Er[1:1+m_rem] = sh, sl, sr
        return Eh, El, Er
    Ts_A, V2C_s = _get_nodal_ops(Ms - 1, Ls - 1)
    Ts_B, _     = _get_nodal_ops(Ns - 1, Ls - 1)
    Tz_A, V2C_z = _get_nodal_ops(Mz - 1, Lz - 1)
    Tz_B, _     = _get_nodal_ops(Nz - 1, Lz - 1)
    Tz_AT = (Tz_A[0].T, Tz_A[1].T, Tz_A[2].T)
    Tz_BT = (Tz_B[0].T, Tz_B[1].T, Tz_B[2].T)
    V2C_zT = (V2C_z[0].T, V2C_z[1].T, V2C_z[2].T)
    Aval = ball_matmul(ball_matmul(Ts_A, A), Tz_AT)
    Bval = ball_matmul(ball_matmul(Ts_B, B), Tz_BT)
    Cval = ball_mul(Aval, Bval)
    return ball_matmul(ball_matmul(V2C_s, Cval), V2C_zT)

_GRAM_W_CACHE = {}
def _cheb_gram_W_ball(Mz, Nz):
    """Exact DD ball Gram matrix W[j, q] = int_{-1}^1 T_j(u) T_q(u) du (cached!)."""
    key = (Mz, Nz)
    if key in _GRAM_W_CACHE:
        return _GRAM_W_CACHE[key]
    Wh = np.zeros((Mz, Nz)); Wl = np.zeros((Mz, Nz)); Wr = np.zeros((Mz, Nz))
    Dec = Decimal
    with localcontext() as ctx:
        ctx.prec = 80
        one = Dec(1)
        # Precompute 1 / (1 - m^2) for even m up to Mz + Nz
        inv_tab = {}
        for m in range(0, Mz + Nz, 2):
            inv_tab[m] = one / Dec(1 - m * m)
        for j in range(Mz):
            for q in range(j % 2, Nz, 2):
                val = inv_tab[j + q] + inv_tab[abs(j - q)]
                Wh[j, q], Wl[j, q], Wr[j, q] = dd_from_decimal(val, extra_rad=DEC_SAFE_RAD)
    _GRAM_W_CACHE[key] = (Wh, Wl, Wr)
    return _GRAM_W_CACHE[key]

def ball_cheb_inner_axis1(A, B, hlf_ball):
    """
    Exact certified 1D Chebyshev coefficients along axis 0 of:
      int_a^b A(u_s, x) * B(u_s, x) dx = hlf * int_{-1}^1 A(u_s, u) B(u_s, u) du!
    Algebraically identical to ball_cheb_defint_1d(ball_cheb_mul_2d(A, B), hlf_ball, axis=1),
    but 100x faster via exact Gram matrix W!
    """
    Ms, Mz = A[0].shape; Ns, Nz = B[0].shape
    W = _cheb_gram_W_ball(Mz, Nz)
    # C = A @ W -> (Ms, Nz); P = C @ B.T -> (Ms, Ns)
    C = ball_matmul(A, W)
    BT = (B[0].T, B[1].T, B[2].T)
    P = ball_matmul(C, BT)
    Ph, Pl, Pr = ball_pow2_scale(P, -1)
    L = Ms + Ns - 1
    eh, el, er = ball_zero((L,))
    for i in range(Ms):
        pi = (Ph[i, :], Pl[i, :], Pr[i, :])
        eh[i:i+Ns], el[i:i+Ns], er[i:i+Ns] = ball_add((eh[i:i+Ns], el[i:i+Ns], er[i:i+Ns]), pi)
        j_split = min(i + 1, Ns)
        k0 = i - j_split + 1; k1 = i + 1
        p_rev = (pi[0][:j_split][::-1], pi[1][:j_split][::-1], pi[2][:j_split][::-1])
        eh[k0:k1], el[k0:k1], er[k0:k1] = ball_add((eh[k0:k1], el[k0:k1], er[k0:k1]), p_rev)
        if j_split < Ns:
            m_rem = Ns - j_split
            p_rem = (pi[0][j_split:], pi[1][j_split:], pi[2][j_split:])
            eh[1:1+m_rem], el[1:1+m_rem], er[1:1+m_rem] = ball_add((eh[1:1+m_rem], el[1:1+m_rem], er[1:1+m_rem]), p_rem)
    return ball_mul((eh, el, er), hlf_ball)

_V2C_BALL_CACHE = {}
_UNIT_COS_CACHE = {}
def _unit_v2c_ball(N):
    if N in _V2C_BALL_CACHE:
        return _V2C_BALL_CACHE[N]
    with localcontext() as ctx:
        ctx.prec = 80
        half = N // 2
        c_half = [dec_cos(PI_DEC * Decimal(r) / Decimal(N), 80) for r in range(half + 1)]
        cos_t = [Decimal(0)] * (2 * N)
        for r in range(2 * N):
            rr = r % (2 * N)
            if rr <= half: cos_t[r] = c_half[rr]
            elif rr <= N: cos_t[r] = -c_half[N - rr]
            elif rr <= N + half: cos_t[r] = -c_half[rr - N]
            else: cos_t[r] = c_half[2 * N - rr]
        y_dec = [-cos_t[k] for k in range(N + 1)]
        cos_h = np.zeros(2 * N); cos_l = np.zeros(2 * N); cos_r = np.zeros(2 * N)
        for r in range(2 * N):
            cos_h[r], cos_l[r], cos_r[r] = dd_from_decimal(cos_t[r], extra_rad=DEC_SAFE_RAD)
        _UNIT_COS_CACHE[N] = (cos_h, cos_l, cos_r)
        two_N_b = dd_from_decimal(Decimal(2) / Decimal(N), extra_rad=DEC_SAFE_RAD)
    m_idx = np.arange(N + 1)[:, None]
    k_idx = np.arange(N + 1)[None, :]
    idx = (m_idx * k_idx) % (2 * N)
    sgn = np.where((m_idx % 2) == 1, -1.0, 1.0)
    wm = np.ones((N + 1, 1)); wm[0, 0] = 0.5; wm[N, 0] = 0.5
    wk = np.ones((1, N + 1)); wk[0, 0] = 0.5; wk[0, N] = 0.5
    w_exact = wm * wk * sgn  # exact powers of 2 (+-1, +-0.5, +-0.25)!
    V_raw = (cos_h[idx] * w_exact, cos_l[idx] * w_exact, cos_r[idx] * np.abs(w_exact) + TINY_RAD)
    V2C_b = ball_mul(V_raw, two_N_b)
    _V2C_BALL_CACHE[N] = (y_dec, V2C_b)
    return _V2C_BALL_CACHE[N]

def _eval_T_basis_ball(u_dec_list, deg):
    """Exact DD ball matrix T[i, k] = T_k(u_i) via 80-digit Decimal scalar recurrence (ZERO wrapping, outward!)."""
    n = len(u_dec_list)
    Th = np.zeros((n, deg + 1)); Tl = np.zeros((n, deg + 1)); Tr = np.zeros((n, deg + 1))
    Dec = Decimal
    # Rigorous rounding enclosure: 80-digit Decimal error on u (~1e-77) amplified by |T_k'(u)| <= k^2 <= 1e6
    # is <= 1e-71 << DEC_SAFE_RAD = 2^-180 (~6.52e-55), added to every entry!
    with localcontext() as ctx:
        ctx.prec = 80
        one = Dec(1)
        for i, u in enumerate(u_dec_list):
            t0 = one; t1 = u
            Th[i, 0] = 1.0
            if deg >= 1:
                h = float(t1); r1 = t1 - Dec(h); l = float(r1); r2 = abs(r1 - Dec(l))
                Th[i, 1] = h; Tl[i, 1] = l; Tr[i, 1] = up_add(float(r2) * ONE_P + TINY_RAD, DEC_SAFE_RAD)
            for k in range(2, deg + 1):
                t2 = 2 * u * t1 - t0
                h = float(t2); r1 = t2 - Dec(h); l = float(r1); r2 = abs(r1 - Dec(l))
                Th[i, k] = h; Tl[i, k] = l; Tr[i, k] = up_add(float(r2) * ONE_P + TINY_RAD, DEC_SAFE_RAD)
                t0, t1 = t1, t2
    return Th, Tl, Tr

_RESTRICT_MAT_CACHE = {}
def ball_cheb_restrict(C, u_a_dec, u_b_dec, axis=-1):
    """
    ZERO-WRAPPING exact Chebyshev restriction from u in [-1, 1] to [u_a_dec, u_b_dec]!
    Requires exact Decimal (80-digit) endpoints so no DD radius is silently dropped.
    Caches the exact DD ball restriction matrix R_T = T_eval_b.T @ V2C_b.T by (N, u_a, u_b)!
    """
    check(isinstance(u_a_dec, Decimal) and isinstance(u_b_dec, Decimal), "ball_cheb_restrict requires Decimal")
    ch = np.moveaxis(C[0], axis, -1)
    cl = np.moveaxis(C[1], axis, -1)
    cr = np.moveaxis(C[2], axis, -1)
    N = ch.shape[-1] - 1
    if N == 0:
        return C
    orig_batch = ch.shape[:-1]
    C_2d = (ch.reshape(-1, N + 1), cl.reshape(-1, N + 1), cr.reshape(-1, N + 1))
    key = (N, str(u_a_dec), str(u_b_dec))
    R_T = _RESTRICT_MAT_CACHE.get(key)
    if R_T is None:
        y_dec, V2C_b = _unit_v2c_ball(N)
        with localcontext() as ctx:
            ctx.prec = 80
            mid = (u_a_dec + u_b_dec) / 2; hlf = (u_b_dec - u_a_dec) / 2
            u_nodes = [mid + hlf * y for y in y_dec]
        T_eval_b = _eval_T_basis_ball(u_nodes, N)
        T_T = (T_eval_b[0].T, T_eval_b[1].T, T_eval_b[2].T)
        V_T = (V2C_b[0].T, V2C_b[1].T, V2C_b[2].T)
        R_T_raw = ball_matmul(T_T, V_T)
        # Exact mathematical identity: restricting deg-m T_m to [u_a, u_b] has deg <= m,
        # so R_T[m, k] == 0 identically for all m < k (prevents low-mode radius smearing!).
        upper = np.triu(np.ones((N + 1, N + 1), dtype=bool), k=1)
        check(float(np.max(np.abs(R_T_raw[0][upper] + R_T_raw[1][upper]))) < 1e-25, "ball_cheb_restrict upper triangle nonzero")
        R_T = (np.where(upper, 0.0, R_T_raw[0]),
               np.where(upper, 0.0, R_T_raw[1]),
               np.where(upper, 0.0, R_T_raw[2]))
        _RESTRICT_MAT_CACHE[key] = R_T
    res_2d = ball_matmul(C_2d, R_T)
    sh = orig_batch + (N + 1,)
    res = (res_2d[0].reshape(sh), res_2d[1].reshape(sh), res_2d[2].reshape(sh))
    return np.moveaxis(res[0], -1, axis), np.moveaxis(res[1], -1, axis), np.moveaxis(res[2], -1, axis)

def ball_cheb_minmax_1d(C, n_sub=32, certify_sign=None, max_depth=8):
    """
    ZERO-WRAPPING certified (Decimal_min_lo, Decimal_max_hi) of 1D Chebyshev poly on [-1, 1]
    using exact 2nd-order Taylor enclosure at subinterval midpoints, with optional adaptive
    bisection whenever certify_sign is +1 (certify >= 0) or -1 (certify <= 0)!
    """
    N = C[0].shape[0] - 1
    if N == 0:
        return dd_to_decimal_iv(C[0][0], C[1][0], C[2][0])
    d1 = ball_cheb_diff_1d(C, ball_exact(1.0), axis=0)
    d2 = ball_cheb_diff_1d(d1, ball_exact(1.0), axis=0)
    M2 = Decimal(ball_cheb_l1_norm(d2))
    C_col = (C[0][:, None], C[1][:, None], C[2][:, None])
    d1_col = (d1[0][:, None], d1[1][:, None], d1[2][:, None])

    def eval_intervals(iv_list):
        mids = [(a + b) / 2 for a, b in iv_list]
        T_b = _eval_T_basis_ball(mids, N)
        p_vals = ball_matmul(T_b, C_col)
        d1_T = (T_b[0][:, :d1[0].shape[0]], T_b[1][:, :d1[0].shape[0]], T_b[2][:, :d1[0].shape[0]])
        dp_vals = ball_matmul(d1_T, d1_col)
        out = []
        with localcontext() as ctx:
            ctx.prec = 80
            for j, (a, b) in enumerate(iv_list):
                h_d = (b - a) / 2
                pm_lo, pm_hi = dd_to_decimal_iv(p_vals[0][j, 0], p_vals[1][j, 0], p_vals[2][j, 0])
                dp_ub = Decimal(float(ball_abs_ub((dp_vals[0][j, 0], dp_vals[1][j, 0], dp_vals[2][j, 0]))))
                ctx.rounding = ROUND_CEILING
                margin = h_d * dp_ub + Decimal("0.5") * h_d * h_d * M2
                hi_j = pm_hi + margin
                ctx.rounding = ROUND_FLOOR
                lo_j = pm_lo - margin
                out.append((a, b, lo_j, hi_j))
        return out

    check(n_sub > 0 and (n_sub & (n_sub - 1)) == 0, f"n_sub={n_sub} must be a power of 2 for exact dyadic Decimal endpoints!")
    with localcontext() as ctx:
        ctx.prec = 80
        ivs = [(Decimal(-1) + Decimal(2 * j) / Decimal(n_sub),
                Decimal(-1) + Decimal(2 * (j + 1)) / Decimal(n_sub))
               for j in range(n_sub)]
    res = eval_intervals(ivs)
    if certify_sign is not None:
        for _ in range(max_depth):
            refine = []
            kept = []
            for a, b, lo_j, hi_j in res:
                need = (certify_sign > 0 and lo_j < 0 and hi_j > 0) or (certify_sign < 0 and hi_j > 0 and lo_j < 0)
                if need:
                    mid = (a + b) / 2
                    refine.append((a, mid)); refine.append((mid, b))
                else:
                    kept.append((a, b, lo_j, hi_j))
            if not refine:
                break
            res = kept + eval_intervals(refine)
    lo_all = min(x[2] for x in res)
    hi_all = max(x[3] for x in res)
    return lo_all, hi_all

def ball_cheb_compose_r1(C_ut_ux, ut_of_utau_dec, a00_d, a10_d, a01_d, a11_d):
    """
    ZERO-WRAPPING exact 2D Chebyshev composition of C_ut_ux (Nt+1, Mx+1) at:
      u_t(u_tau) = ut0 + ut1*u_tau + ut2*(2*u_tau^2 - 1)  (deg 2 in u_tau)
      u_x(u_tau, u_xi) = a00 + a10*u_tau + a01*u_xi + a11*u_tau*u_xi  (deg (1,1))
    Exact polynomial degree is (2*Nt + Mx, Mx). Vectorized DD Ball evaluation on the
    (Dt+1) x (Dx+1) Lobatto grid + exact 2D DCT V2C_t @ V @ V2C_x.T!
    """
    Nt = C_ut_ux[0].shape[0] - 1
    Mx = C_ut_ux[0].shape[1] - 1
    check(Mx <= 500, f"compose_r1 Mx={Mx} exceeds 1.01*k^2 derivative bound range")
    Dt = 2 * Nt + Mx
    Dx = Mx
    y_tau, V2C_t = _unit_v2c_ball(Dt)
    y_xi, V2C_x = _unit_v2c_ball(Dx)
    with localcontext() as ctx:
        ctx.prec = 80
        ut0, ut1, ut2 = ut_of_utau_dec
        ut_nodes = [ut0 + ut1 * yt + ut2 * (2 * yt * yt - 1) for yt in y_tau]
    # Step 1: Evaluate along axis 0 at ut_nodes -> shape (Dt+1, Mx+1)
    Tt_b = _eval_T_basis_ball(ut_nodes, Nt)  # (Dt+1, Nt+1)
    A_b = ball_matmul(Tt_b, C_ut_ux)         # (Dt+1, Mx+1)
    # Step 2: Vectorized DD Ball Clenshaw evaluation of sum_{k=0}^Mx A[i,k]*T_k(ux[i,j])!
    # Build exact DD ball grid ux[i, j] = a00 + a10*yt[i] + (a01 + a11*yt[i])*yx[j]
    yt_h = np.empty(Dt + 1); yt_l = np.empty(Dt + 1); yt_r = np.empty(Dt + 1)
    for i, yt in enumerate(y_tau):
        yt_h[i], yt_l[i], yt_r[i] = dd_from_decimal(yt, extra_rad=DEC_SAFE_RAD)
    yx_h = np.empty(Dx + 1); yx_l = np.empty(Dx + 1); yx_r = np.empty(Dx + 1)
    for j, yx in enumerate(y_xi):
        yx_h[j], yx_l[j], yx_r[j] = dd_from_decimal(yx, extra_rad=DEC_SAFE_RAD)
    yt_col = (yt_h[:, None], yt_l[:, None], yt_r[:, None])
    yx_row = (yx_h[None, :], yx_l[None, :], yx_r[None, :])
    a00_b = dec_ball_safe(a00_d); a10_b = dec_ball_safe(a10_d)
    a01_b = dec_ball_safe(a01_d); a11_b = dec_ball_safe(a11_d)
    c0_b = ball_add(a00_b, ball_mul(a10_b, yt_col))
    c1_b = ball_add(a01_b, ball_mul(a11_b, yt_col))
    ux_b = ball_add(c0_b, ball_mul(c1_b, yx_row))  # shape (Dt+1, Dx+1)
    # Clamp exact midpoint u0 into [-1, 1] (absorbing tiny boundary overhang <= 1e-25 into r_u)
    # so |U_m(u0)| <= m+1 holds strictly! For |u| <= 1 + 1e-20 and k <= 500, |T_k'(v)| <= 1.01 * k^2!
    u0_h, u0_l, r_u = ux_b
    abs_h = np.abs(u0_h)
    signed_l = np.where(u0_h >= 0.0, u0_l, -u0_l)
    over = np.where(abs_h > 1.0, up_add(abs_h - 1.0, np.abs(u0_l)),
           np.where((abs_h == 1.0) & (signed_l > 0.0), signed_l, 0.0))
    check(bool(np.all(over <= 1e-18) and np.all(r_u <= 1e-18)), f"compose_r1 ux out of [-1,1]: max over={float(np.max(over))}, r_u={float(np.max(r_u))}")
    clamped = (over > 0.0)
    if np.any(clamped):
        u0_h = np.where(clamped, np.sign(u0_h), u0_h)
        u0_l = np.where(clamped, 0.0, u0_l)
        r_u = up_add(r_u, over)
    # Vectorized ZERO-WRAPPING Chebyshev evaluation via exact Green's function bound:
    #   t_{k+1} = mid(2*u0*t_k - t_{k-1}), local defect |delta_{k+1}| <= eps_{k+1},
    #   |t_n - T_n(u)| <= 1.01 * n^2 * r_u + sum_{j=2}^n (n - j + 1) * eps_j!
    # Accumulate s_eps = sum_{j=2}^n eps_j and w_eps = sum_{j=2}^n (n - j + 1) * eps_j in O(1) per step!
    sh = (Dt + 1, Dx + 1)
    z0 = np.zeros(sh)
    two_u0 = (2.0 * u0_h, 2.0 * u0_l, z0)
    t0_h = np.ones(sh); t0_l = np.zeros(sh)
    t1_h = u0_h.copy(); t1_l = u0_l.copy()
    # k = 0 term: A[:, 0] * 1
    V_b = (np.broadcast_to(A_b[0][:, 0:1], sh).copy(),
           np.broadcast_to(A_b[1][:, 0:1], sh).copy(),
           np.broadcast_to(A_b[2][:, 0:1], sh).copy())
    if Mx >= 1:
        a1 = (A_b[0][:, 1:2], A_b[1][:, 1:2], A_b[2][:, 1:2])
        V_b = ball_add(V_b, ball_mul(a1, (t1_h, t1_l, r_u)))
    s_eps = np.zeros(sh)  # sum_{j=2}^n eps_j
    w_eps = np.zeros(sh)  # sum_{j=2}^n (n - j + 1) * eps_j
    for k in range(2, Mx + 1):
        # Local step with ZERO input radii -> local defect eps_k = rad(2*u0*t1 - t0) ~ 1e-31
        t2_h, t2_l, eps_k = ball_sub(ball_mul(two_u0, (t1_h, t1_l, z0)), (t0_h, t0_l, z0))
        s_eps = up_add(s_eps, eps_k)
        w_eps = up_add(w_eps, s_eps)
        rk = up_add(up_mul(1.01 * float(k * k), r_u), w_eps)
        ak = (A_b[0][:, k:k+1], A_b[1][:, k:k+1], A_b[2][:, k:k+1])
        V_b = ball_add(V_b, ball_mul(ak, (t2_h, t2_l, rk)))
        t0_h, t0_l = t1_h, t1_l
        t1_h, t1_l = t2_h, t2_l
    # Step 3: Exact 2D DCT V2C_t @ V @ V2C_x.T!
    tmp = ball_matmul(V2C_t, V_b)
    V2C_x_T = (V2C_x[0].T, V2C_x[1].T, V2C_x[2].T)
    return ball_matmul(tmp, V2C_x_T)

# =============================================================================
# 4. Exact Subspace Boundary-Condition Projectors (CAP zero-defect trick!)
# =============================================================================
_Q24_CACHE = None
def _get_q24_ball():
    """Exact DD ball Chebyshev coeffs of q_24(u) = (1/6)*((1+u)/2)^24*(u-1)^3:
    satisfies q'(-1)=q(+1)=q'(+1)=q''(+1)=0 and q'''(+1)=1 identically, with ||q||_inf ~ 1.4e-4!"""
    global _Q24_CACHE
    if _Q24_CACHE is not None:
        return _Q24_CACHE
    q = (np.array([1.0]), np.array([0.0]), np.array([0.0]))
    for _ in range(3):
        q = ball_cheb_mul_linear(q, (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), axis=0)
    for _ in range(24):
        q = ball_cheb_mul_linear(q, (0.5, 0.0, 0.0), (0.5, 0.0, 0.0), axis=0)
    with localcontext() as ctx:
        ctx.prec = 80
        inv6 = dd_from_decimal(Decimal(1) / Decimal(6), extra_rad=DEC_SAFE_RAD)
    _Q24_CACHE = ball_mul(q, inv6)
    return _Q24_CACHE

def project_primal_bc_1d(C_free, Z_ball):
    """
    4-BC exact projection + localized q_24(u) 5th BC (f'''(+1)=0):
      f'(-1) = 0, f(+1) = Z, f'(+1) = Z/2, f''(+1) = 0, f'''(+1) = 0 identically!
    """
    ch, cl, cr = C_free[0].copy(), C_free[1].copy(), C_free[2].copy()
    ch[:4] = 0.0; cl[:4] = 0.0; cr[:4] = 0.0
    C0 = (ch, cl, cr)
    d1 = ball_cheb_diff_1d(C0, ball_exact(1.0), axis=0)
    d2 = ball_cheb_diff_1d(d1, ball_exact(1.0), axis=0)
    e0 = ball_neg(ball_cheb_eval_end(d1, -1, axis=0))
    e1 = ball_sub(Z_ball, ball_cheb_eval_end(C0, +1, axis=0))
    e2 = ball_sub(ball_pow2_scale(Z_ball, -1), ball_cheb_eval_end(d1, +1, axis=0))
    e3 = ball_neg(ball_cheb_eval_end(d2, +1, axis=0))
    a2 = ball_pow2_scale(ball_sub(e2, e0), -3)
    with localcontext() as ctx:
        ctx.prec = 80
        inv24 = dd_from_decimal(Decimal(1) / Decimal(24), extra_rad=DEC_SAFE_RAD)
    a3 = ball_mul(ball_sub(e3, ball_pow2_scale(a2, 2)), inv24)
    a1 = ball_sub(ball_sub(e2, ball_pow2_scale(a2, 2)), ball_mul((9.0, 0.0, 0.0), a3))
    a0 = ball_sub(ball_sub(ball_sub(e1, a1), a2), a3)
    for m, am in enumerate((a0, a1, a2, a3)):
        ch[m], cl[m], cr[m] = am
    ft4 = (ch, cl, cr)
    d3_p1 = ball_cheb_eval_end(ball_cheb_diff_1d(ball_cheb_diff_1d(ball_cheb_diff_1d(ft4, ball_exact(1.0), 0), ball_exact(1.0), 0), ball_exact(1.0), 0), +1, 0)
    q24 = _get_q24_ball()
    return ball_cheb_sub(ft4, ball_mul(d3_p1, q24))

def project_primal_bc_2d(C_in, prev_1d, prev_side, Z_ball):
    """
    2D 5-BC exact projection using incremental D = ft - prev_1d + localized q_24(u):
      1) Build D_raw from C_in ONLY (D_raw(prev_side, .) == 0, ZERO prev_1d -> ZERO radius feedback!)
      2) Enforce all 5 homogeneous z-BCs on D (f'(-1)=f(+1)=f'(+1)=f''(+1)=f'''(+1)=0) via 4-BC + q_24!
      3) Return ft5 = prev_1d + D5 (continuity at u_s = prev_side and all 5 BCs hold IDENTICALLY,
         radius grows only linearly ~ 1e-26 across all panels, and PDE residual drops 200x!)
    """
    ch, cl, cr = C_in[0].copy(), C_in[1].copy(), C_in[2].copy()
    ch[0, :] = 0.0; cl[0, :] = 0.0; cr[0, :] = 0.0
    ch[:, :4] = 0.0; cl[:, :4] = 0.0; cr[:, :4] = 0.0
    ev = ball_cheb_eval_end((ch[:, 4:], cl[:, 4:], cr[:, 4:]), prev_side, axis=0)
    ch[0, 4:], cl[0, 4:], cr[0, 4:] = ball_neg(ev)
    C0 = (ch, cl, cr)
    d1 = ball_cheb_diff_1d(C0, ball_exact(1.0), axis=1)
    d2 = ball_cheb_diff_1d(d1, ball_exact(1.0), axis=1)
    e0 = ball_neg(ball_cheb_eval_end(d1, -1, axis=1))
    e1 = ball_neg(ball_cheb_eval_end(C0, +1, axis=1))
    e2 = ball_neg(ball_cheb_eval_end(d1, +1, axis=1))
    e3 = ball_neg(ball_cheb_eval_end(d2, +1, axis=1))
    a2 = ball_pow2_scale(ball_sub(e2, e0), -3)
    with localcontext() as ctx:
        ctx.prec = 80
        inv24 = dd_from_decimal(Decimal(1) / Decimal(24), extra_rad=DEC_SAFE_RAD)
    a3 = ball_mul(ball_sub(e3, ball_pow2_scale(a2, 2)), inv24)
    a1 = ball_sub(ball_sub(e2, ball_pow2_scale(a2, 2)), ball_mul((9.0, 0.0, 0.0), a3))
    a0 = ball_sub(ball_sub(ball_sub(e1, a1), a2), a3)
    for m, am in enumerate((a0, a1, a2, a3)):
        ch[:, m], cl[:, m], cr[:, m] = am
    D4 = (ch, cl, cr)
    d3_p1 = ball_cheb_eval_end(ball_cheb_diff_1d(ball_cheb_diff_1d(ball_cheb_diff_1d(D4, ball_exact(1.0), 1), ball_exact(1.0), 1), ball_exact(1.0), 1), +1, 1)
    q24 = _get_q24_ball()
    corr = ball_mul((d3_p1[0][:, None], d3_p1[1][:, None], d3_p1[2][:, None]), (q24[0][None, :], q24[1][None, :], q24[2][None, :]))
    D5 = ball_cheb_sub(D4, corr)
    fh, fl, fr = D5[0].copy(), D5[1].copy(), D5[2].copy()
    fh[0, :], fl[0, :], fr[0, :] = ball_add((fh[0, :], fl[0, :], fr[0, :]), prev_1d)
    return fh, fl, fr

def project_primal_bc_2d_4bc(C_in, prev_1d, prev_side, Z_ball):
    """4-BC C^2 Primal projector (for Region 1 where f'''(X1)=0 is not needed)."""
    ch, cl, cr = C_in[0].copy(), C_in[1].copy(), C_in[2].copy()
    ch[0, 4:] = 0.0; cl[0, 4:] = 0.0; cr[0, 4:] = 0.0
    ev = ball_cheb_eval_end((ch[:, 4:], cl[:, 4:], cr[:, 4:]), prev_side, axis=0)
    ch[0, 4:], cl[0, 4:], cr[0, 4:] = ball_sub((prev_1d[0][4:], prev_1d[1][4:], prev_1d[2][4:]), ev)
    ch[:, :4] = 0.0; cl[:, :4] = 0.0; cr[:, :4] = 0.0
    C0 = (ch, cl, cr)
    d1 = ball_cheb_diff_1d(C0, ball_exact(1.0), axis=1)
    d2 = ball_cheb_diff_1d(d1, ball_exact(1.0), axis=1)
    Ms = ch.shape[0]; Z_vec = ball_zero((Ms,))
    Z_vec[0][0], Z_vec[1][0], Z_vec[2][0] = Z_ball
    e0 = ball_neg(ball_cheb_eval_end(d1, -1, axis=1))
    e1 = ball_sub(Z_vec, ball_cheb_eval_end(C0, +1, axis=1))
    e2 = ball_sub(ball_pow2_scale(Z_vec, -1), ball_cheb_eval_end(d1, +1, axis=1))
    e3 = ball_neg(ball_cheb_eval_end(d2, +1, axis=1))
    a2 = ball_pow2_scale(ball_sub(e2, e0), -3)
    with localcontext() as ctx:
        ctx.prec = 80
        inv24 = dd_from_decimal(Decimal(1) / Decimal(24), extra_rad=DEC_SAFE_RAD)
    a3 = ball_mul(ball_sub(e3, ball_pow2_scale(a2, 2)), inv24)
    a1 = ball_sub(ball_sub(e2, ball_pow2_scale(a2, 2)), ball_mul((9.0, 0.0, 0.0), a3))
    a0 = ball_sub(ball_sub(ball_sub(e1, a1), a2), a3)
    for m, am in enumerate((a0, a1, a2, a3)):
        ch[:, m], cl[:, m], cr[:, m] = am
    return ch, cl, cr

def project_delta_bc_2d(C_in, prev_1d):
    """
    Region 1 delta(tau, xi): exact continuity at u_tau = -1 to prev_1d (which already satisfies BCs),
    and exact 3 BCs: d_u(-1)=0, val(+1)=0, d_u(+1)=0 identically for all tau!
    """
    ch, cl, cr = C_in[0].copy(), C_in[1].copy(), C_in[2].copy()
    ch[0, 3:] = 0.0; cl[0, 3:] = 0.0; cr[0, 3:] = 0.0
    ev = ball_cheb_eval_end((ch[:, 3:], cl[:, 3:], cr[:, 3:]), -1, axis=0)
    ch[0, 3:], cl[0, 3:], cr[0, 3:] = ball_sub((prev_1d[0][3:], prev_1d[1][3:], prev_1d[2][3:]), ev)
    ch[:, :3] = 0.0; cl[:, :3] = 0.0; cr[:, :3] = 0.0
    C0 = (ch, cl, cr)
    d1 = ball_cheb_diff_1d(C0, ball_exact(1.0), axis=1)
    e0 = ball_neg(ball_cheb_eval_end(d1, -1, axis=1))
    e1 = ball_neg(ball_cheb_eval_end(C0, +1, axis=1))
    e2 = ball_neg(ball_cheb_eval_end(d1, +1, axis=1))
    # a2 = (e2 - e0) / 8, a1 = e2 - 4*a2, a0 = e1 - a1 - a2
    a2 = ball_pow2_scale(ball_sub(e2, e0), -3)
    a1 = ball_sub(e2, ball_pow2_scale(a2, 2))
    a0 = ball_sub(ball_sub(e1, a1), a2)
    for m, am in enumerate((a0, a1, a2)):
        ch[:, m], cl[:, m], cr[:, m] = am
    return ch, cl, cr

def project_fp_in_bc_2d(C_in, prev_1d):
    """
    Region 2 inner g(s, z): exact continuity at u_s = +1 to prev_1d (which satisfies g_u(-1)=0),
    and exact symmetry g_u(s, -1) = 0 identically via (u-1)^2 = 1.5*T0 - 2*T1 + 0.5*T2!
    """
    ch, cl, cr = C_in[0].copy(), C_in[1].copy(), C_in[2].copy()
    # Fix row 0 for ALL k so C(+1, u) == prev_1d(u) identically
    ch[0, :] = 0.0; cl[0, :] = 0.0; cr[0, :] = 0.0
    ev = ball_cheb_eval_end((ch, cl, cr), +1, axis=0)
    ch[0, :], cl[0, :], cr[0, :] = ball_sub(prev_1d, ev)
    # Now add beta(s) * (1.5*T0 - 2*T1 + 0.5*T2) where beta = +0.25 * g_u(s, -1)
    # Note: d/du(1.5*T0 - 2*T1 + 0.5*T2) at u=-1 is -2 + 0.5*(-4) = -4, so +0.25*g_u(-1) cancels g_u(-1)!
    # And since prev_1d has g_u(-1) = 0, beta(+1) = 0 identically -> continuity at u_s = +1 preserved!
    d1 = ball_cheb_diff_1d((ch, cl, cr), ball_exact(1.0), axis=1)
    beta = ball_pow2_scale(ball_cheb_eval_end(d1, -1, axis=1), -2)
    ch[:, 0], cl[:, 0], cr[:, 0] = ball_add((ch[:, 0], cl[:, 0], cr[:, 0]), ball_mul((1.5, 0.0, 0.0), beta))
    ch[:, 1], cl[:, 1], cr[:, 1] = ball_sub((ch[:, 1], cl[:, 1], cr[:, 1]), ball_pow2_scale(beta, 1))
    ch[:, 2], cl[:, 2], cr[:, 2] = ball_add((ch[:, 2], cl[:, 2], cr[:, 2]), ball_pow2_scale(beta, -1))
    return ch, cl, cr

def project_fp_out_bc_2d(C_in_pad, prev_1d, target_val_m1, target_du_m1):
    """
    Region 2 outer p_out(s, eta), already padded to Ms = Ns + 2 rows in s:
      1) exact continuity at u_s = +1 to prev_1d (on modes k >= 4)
      2) exact 4 BCs at u_eta = -1, +1 identically for all u_s:
         p(-1) = target_val_m1(s), p_u(-1) = target_du_m1(s), p(+1) = 0, p_u(+1) = 0!
      (Automatically preserves continuity at u_s = +1 if prev_1d satisfies those BCs at s_b!)
    """
    ch, cl, cr = C_in_pad[0].copy(), C_in_pad[1].copy(), C_in_pad[2].copy()
    ch[0, 4:] = 0.0; cl[0, 4:] = 0.0; cr[0, 4:] = 0.0
    ev = ball_cheb_eval_end((ch[:, 4:], cl[:, 4:], cr[:, 4:]), +1, axis=0)
    ch[0, 4:], cl[0, 4:], cr[0, 4:] = ball_sub((prev_1d[0][4:], prev_1d[1][4:], prev_1d[2][4:]), ev)
    ch[:, :4] = 0.0; cl[:, :4] = 0.0; cr[:, :4] = 0.0
    C0 = (ch, cl, cr)
    d1 = ball_cheb_diff_1d(C0, ball_exact(1.0), axis=1)
    e0 = ball_sub(target_val_m1, ball_cheb_eval_end(C0, -1, axis=1))
    e1 = ball_sub(target_du_m1, ball_cheb_eval_end(d1, -1, axis=1))
    e2 = ball_neg(ball_cheb_eval_end(C0, +1, axis=1))
    e3 = ball_neg(ball_cheb_eval_end(d1, +1, axis=1))
    # Exact power-of-2 inverse:
    #   a2 = (e3 - e1) / 8
    #   a0 = (e2 + e0) / 2 - a2
    #   a3 = ((e3 + e1) - (e2 - e0)) / 16
    #   a1 = (e2 - e0) / 2 - a3
    a2 = ball_pow2_scale(ball_sub(e3, e1), -3)
    a0 = ball_sub(ball_pow2_scale(ball_add(e2, e0), -1), a2)
    e2m0 = ball_sub(e2, e0)
    a3 = ball_pow2_scale(ball_sub(ball_add(e3, e1), e2m0), -4)
    a1 = ball_sub(ball_pow2_scale(e2m0, -1), a3)
    for m, am in enumerate((a0, a1, a2, a3)):
        ch[:, m], cl[:, m], cr[:, m] = am
    return ch, cl, cr

# =============================================================================
# 5. Exact 80-Digit Cached DD Chebyshev Grids & Boundary Projectors
# =============================================================================
_UNIT_CACHE = {}
def unit_cheb_ops_dd(N):
    if N in _UNIT_CACHE:
        return _UNIT_CACHE[N]
    with localcontext() as ctx:
        ctx.prec = 80
        half = N // 2
        c_half = [dec_cos(PI_DEC * Decimal(r) / Decimal(N), 80) for r in range(half + 1)]
        cos_t = [Decimal(0)] * (2 * N)
        for r in range(2 * N):
            rr = r % (2 * N)
            if rr <= half: cos_t[r] = c_half[rr]
            elif rr <= N: cos_t[r] = -c_half[N - rr]
            elif rr <= N + half: cos_t[r] = -c_half[rr - N]
            else: cos_t[r] = c_half[2 * N - rr]
        y_dec = [-cos_t[k] for k in range(N + 1)]
        yh = np.zeros(N + 1); yl = np.zeros(N + 1)
        for k in range(N + 1):
            yh[k], yl[k], _ = dd_from_decimal(y_dec[k])
        c_vec = np.ones(N + 1); c_vec[0] = 2.0; c_vec[-1] = 2.0
        c_vec *= ((-1.0) ** np.arange(N + 1))
        dyh, dyl = dd_sub(yh[:, None], yl[:, None], yh[None, :], yl[None, :])
        eye = np.eye(N + 1)
        D1yh, D1yl = dd_div(
            c_vec[:, None] / c_vec[None, :], np.zeros((N + 1, N + 1)),
            np.where(eye > 0, 1.0, dyh), np.where(eye > 0, 0.0, dyl),
        )
        D1yh = np.where(eye > 0, 0.0, D1yh); D1yl = np.where(eye > 0, 0.0, D1yl)
        rh, rl = D1yh.copy(), D1yl.copy()
        while rh.shape[1] > 1:
            m = rh.shape[1]; h2 = m // 2
            nh, nl = dd_add(rh[:, :h2], rl[:, :h2], rh[:, h2:2*h2], rl[:, h2:2*h2])
            if m % 2 == 1:
                nh = np.concatenate([nh, rh[:, -1:]], axis=1)
                nl = np.concatenate([nl, rl[:, -1:]], axis=1)
            rh, rl = nh, nl
        np.fill_diagonal(D1yh, -rh[:, 0]); np.fill_diagonal(D1yl, -rl[:, 0])
        D2yh = np.zeros((N + 1, N + 1)); D2yl = np.zeros((N + 1, N + 1))
        for i0 in range(0, N + 1, 24):
            i1 = min(N + 1, i0 + 24)
            D2yh[i0:i1, :], D2yl[i0:i1, :] = dd_matmul_2d(D1yh[i0:i1, :], D1yl[i0:i1, :], D1yh, D1yl)
        V2Ch = np.zeros((N + 1, N + 1)); V2Cl = np.zeros((N + 1, N + 1))
        two_N = Decimal(2) / Decimal(N)
        for k in range(N + 1):
            wk = Decimal("0.5") if (k == 0 or k == N) else Decimal(1)
            for m in range(N + 1):
                val = cos_t[(m * k) % (2 * N)]
                if m % 2 == 1: val = -val
                wm = Decimal("0.5") if (m == 0 or m == N) else Decimal(1)
                V2Ch[m, k], V2Cl[m, k], _ = dd_from_decimal(two_N * wm * wk * val)
    _UNIT_CACHE[N] = (y_dec, (yh, yl), (D1yh, D1yl), (D2yh, D2yl), (V2Ch, V2Cl))
    return _UNIT_CACHE[N]

def cheb_ops_on(N, a_dec, b_dec):
    y_dec, (yh, yl), (D1yh, D1yl), (D2yh, D2yl), V2C = unit_cheb_ops_dd(N)
    with localcontext() as ctx:
        ctx.prec = 80
        mid = (a_dec + b_dec) / 2; hlf = (b_dec - a_dec) / 2
        sc = Decimal(2) / (b_dec - a_dec); sc2 = sc * sc
        xh = np.zeros(N + 1); xl = np.zeros(N + 1); x_dec = []
        for k in range(N + 1):
            dk = a_dec if k == 0 else (b_dec if k == N else mid + hlf * y_dec[k])
            x_dec.append(dk); xh[k], xl[k], _ = dd_from_decimal(dk)
        sch, scl, _ = dd_from_decimal(sc); sc2h, sc2l, _ = dd_from_decimal(sc2)
    return x_dec, (xh, xl), dd_mul(D1yh, D1yl, sch, scl), dd_mul(D2yh, D2yl, sc2h, sc2l), V2C

def project_eig_bc_1d(C_free, gZ_ball, gpZ_u_ball):
    """Enforce g'(-1)=0, g(+1)=gZ, g'(+1)=gpZ_u identically in DD Ball Arithmetic."""
    ch, cl, cr = C_free[0].copy(), C_free[1].copy(), C_free[2].copy()
    ch[:3] = 0.0; cl[:3] = 0.0; cr[:3] = 0.0
    C0 = (ch, cl, cr)
    d1 = ball_cheb_diff_1d(C0, ball_exact(1.0), axis=0)
    e0 = ball_neg(ball_cheb_eval_end(d1, -1, axis=0))
    e1 = ball_sub(gZ_ball, ball_cheb_eval_end(C0, +1, axis=0))
    e2 = ball_sub(gpZ_u_ball, ball_cheb_eval_end(d1, +1, axis=0))
    a2 = ball_pow2_scale(ball_sub(e2, e0), -3)
    a1 = ball_sub(e2, ball_pow2_scale(a2, 2))
    a0 = ball_sub(ball_sub(e1, a1), a2)
    for m, am in enumerate((a0, a1, a2)):
        ch[m], cl[m], cr[m] = am
    return ch, cl, cr

def eval_cheb_1d_ball_at_nodes(C_b, u_dec_list):
    """Evaluate 1D Chebyshev ball poly center at exact Decimal nodes -> DD arrays (vh, vl)."""
    ch, cl, _ = C_b
    n = len(u_dec_list); K = len(ch) - 1
    vh = np.zeros(n); vl = np.zeros(n)
    with localcontext() as ctx:
        ctx.prec = 80
        c_dec = [Decimal(float(ch[k])) + Decimal(float(cl[k])) for k in range(K + 1)]
        for i, u in enumerate(u_dec_list):
            T0 = Decimal(1); T1 = u
            tot = c_dec[0] + (c_dec[1] * T1 if K >= 1 else 0)
            for k in range(2, K + 1):
                T2 = 2 * u * T1 - T0
                tot += c_dec[k] * T2
                T0, T1 = T1, T2
            vh[i], vl[i], _ = dd_from_decimal(tot)
    return vh, vl

# =============================================================================
# 6. Step 1: Exact Rational/Ball Feasibility of Trial Function gamma_0 in U
# =============================================================================
def build_and_certify_gamma0_c2(c0_dec, S0, S1, TAU1, seg2_edges, seg2_degs, K1, p_free_dec):
    """Unpacks exact piecewise-Chebyshev gamma_0, certifies gamma_0 in U rigorously."""
    T1 = TAU1 * TAU1
    Frac = fractions.Fraction
    with localcontext() as ctx:
        ctx.prec = 80
        idx = 0
        seg2_cheb_dec = []
        g_cur = c0_dec
        g_cur_q = Frac(c0_dec)
        for K in seg2_degs:
            ck = list(p_free_dec[idx : idx + K]); idx += K
            # Exact rational continuity at every Region 2 knot!
            ck_q = [Frac(x) for x in ck]
            a0_q = g_cur_q - sum((Frac(-1) if k % 2 == 1 else Frac(1)) * ck_q[k - 1] for k in range(1, K + 1))
            a0 = g_cur - sum((Decimal(-1) if k % 2 == 1 else Decimal(1)) * ck[k - 1] for k in range(1, K + 1))
            check(Frac(a0) == a0_q, "Exact decimal sum mismatch in Region 2 knot continuity")
            c_full = [a0] + ck
            seg2_cheb_dec.append(c_full)
            g_cur = sum(c_full, Decimal(0))
            g_cur_q = a0_q + sum(ck_q, Frac(0))
            check(Frac(g_cur) == g_cur_q, "Exact decimal endpoint mismatch in Region 2")
        b_rest = list(p_free_dec[idx : idx + K1]); idx += K1
        check(idx == len(p_free_dec), "Parameter length mismatch")
        # Round b0 DOWN at 80 digits so S1 * T1 * sum(b_dec) <= g_cur holds IDENTICALLY in Q!
        # Since gamma_0(T1-) = T1 * sum(b_dec) <= g_cur / S1 = gamma_0(T1+), gamma_0 is strictly in U!
        ctx.rounding = ROUND_FLOOR
        b0 = (g_cur / S1) / T1 - sum(b_rest, Decimal(0))
        b_dec = [b0] + b_rest
        lhs_q = Frac(S1) * Frac(T1) * sum((Frac(x) for x in b_dec), Frac(0))
        check(lhs_q <= g_cur_q, f"Monotonicity at T1 failed in Q: {lhs_q} > {g_cur_q}")
        check(g_cur_q - lhs_q < Frac(1, 10**70), "T1 jump too large")

    seg2_balls = []
    check(c0_dec > 0, "c0 must be positive")
    for j, (ea, eb) in enumerate(zip(seg2_edges[:-1], seg2_edges[1:])):
        coeffs = seg2_cheb_dec[j]; n = len(coeffs)
        ch = np.zeros(n); cl = np.zeros(n); cr = np.zeros(n)
        for k, d in enumerate(coeffs):
            ch[k], cl[k], cr[k] = dd_from_decimal(d)
        G_b = (ch, cl, cr)
        glo, _ = ball_cheb_minmax_1d(G_b, n_sub=16, certify_sign=+1)
        check(glo > 0, f"Seg {j} gtilde <= 0: {glo}")
        with localcontext() as ctx:
            ctx.prec = 80
            mid_b = dec_ball_safe((ea + eb) / 2); hlf_b = dec_ball_safe((eb - ea) / 2)
            sc_b = dec_ball_safe(Decimal(2) / (eb - ea))
        dG = ball_cheb_diff_1d(G_b, sc_b, axis=0)
        Q_b = ball_cheb_sub(ball_cheb_mul_linear(dG, mid_b, hlf_b, axis=0), G_b)
        _, qhi = ball_cheb_minmax_1d(Q_b, n_sub=16, certify_sign=-1)
        check(qhi < 0, f"Seg {j} not monotone: {qhi}")
        seg2_balls.append((ea, eb, G_b))

    q1h = np.zeros(K1 + 1); q1l = np.zeros(K1 + 1); q1r = np.zeros(K1 + 1)
    for k, d in enumerate(b_dec):
        q1h[k], q1l[k], q1r[k] = dd_from_decimal(d)
    q1_ball = (q1h, q1l, q1r)
    with localcontext() as ctx:
        ctx.prec = 80; h1_b = dec_ball_safe(T1 / 2); sc1_b = dec_ball_safe(Decimal(2) / T1)
    gam1_ball = ball_cheb_mul_linear(q1_ball, h1_b, h1_b, axis=0)
    dgam1_ball = ball_cheb_diff_1d(gam1_ball, sc1_b, axis=0)
    dg1_lo, _ = ball_cheb_minmax_1d(dgam1_ball, n_sub=16, certify_sign=+1)
    check(dg1_lo > 0, f"Region 1 not monotone: {dg1_lo}")

    c0_b = dd_from_decimal(c0_dec)
    check(ball_abs_ub(ball_sub(ball_cheb_eval_end(seg2_balls[0][2], -1, axis=0), c0_b)) < 1e-26, "s0 continuity failed")
    for j in range(len(seg2_balls) - 1):
        check(ball_abs_ub(ball_sub(ball_cheb_eval_end(seg2_balls[j][2], +1, axis=0),
                                   ball_cheb_eval_end(seg2_balls[j+1][2], -1, axis=0))) < 1e-26, f"R2 knot {j} continuity failed")
    check(ball_abs_ub(ball_sub(ball_cheb_eval_end(seg2_balls[-1][2], +1, axis=0),
                               ball_mul(dec_ball_safe(S1), ball_cheb_eval_end(gam1_ball, +1, axis=0)))) < 1e-26, "T1 continuity failed")

    with localcontext() as ctx:
        ctx.prec = 80
        pen_b = dec_ball_safe(c0_dec * (S0 - (S0 ** 3) / Decimal(3)))
        c0int_b = dec_ball_safe(c0_dec * S0)
    for ea, eb, G_b in seg2_balls:
        with localcontext() as ctx:
            ctx.prec = 80; mid_b = dec_ball_safe((ea + eb) / 2); hlf_b = dec_ball_safe((eb - ea) / 2)
        int_G = ball_cheb_defint_1d(G_b, hlf_b, axis=0)
        c0int_b = ball_add(c0int_b, int_G)
        s2G = ball_cheb_mul_linear(ball_cheb_mul_linear(G_b, mid_b, hlf_b, axis=0), mid_b, hlf_b, axis=0)
        pen_b = ball_add(pen_b, ball_sub(int_G, ball_cheb_defint_1d(s2G, hlf_b, axis=0)))
    int_gam1 = ball_cheb_defint_1d(gam1_ball, h1_b, axis=0)
    c0int_b = ball_add(c0int_b, ball_pow2_scale(int_gam1, -1))
    tgam1 = ball_cheb_mul_linear(gam1_ball, h1_b, h1_b, axis=0)
    pen_b = ball_add(pen_b, ball_pow2_scale(ball_cheb_defint_1d(tgam1, h1_b, axis=0), -1))

    return {
        "c0_dec": c0_dec, "c0_ball": c0_b, "S0": S0, "S1": S1, "TAU1": TAU1, "T1": T1,
        "seg2_balls": seg2_balls, "q1_ball": q1_ball, "gam1_ball": gam1_ball,
        "pen_ball": pen_b, "C0_ball": c0int_b,
    }

def restrict_gtilde(gam_info, pa, pb):
    for ea, eb, G_b in gam_info["seg2_balls"]:
        if pa >= ea and pb <= eb:
            with localcontext() as ctx:
                ctx.prec = 80
                ua = (2 * pa - (ea + eb)) / (eb - ea); ub = (2 * pb - (ea + eb)) / (eb - ea)
            return ball_cheb_restrict(G_b, ua, ub, axis=0)
    raise ValueError(f"Panel [{pa},{pb}] crosses segment edge")
# =============================================================================
# Hardened Outward-Rounded Decimal Helpers (prec=80, explicit safe margins!)
# =============================================================================
DEC_EPS = Decimal("1e-60")  # >> 80-digit Decimal rounding (~1e-77), << DD/cert scale (~1e-32)

def dec_ball_safe(d):
    """DD ball enclosing an 80-digit Decimal (including non-exact rationals/transcendentals)."""
    return dd_from_decimal(d, extra_rad=DEC_SAFE_RAD)

def ball_from_dec_iv(lo_dec, hi_dec):
    """Certified DD ball enclosing the exact real interval [lo_dec, hi_dec]."""
    check(hi_dec >= lo_dec, f"Invalid interval [{lo_dec}, {hi_dec}]")
    with localcontext() as ctx:
        ctx.prec = 80
        mid = (lo_dec + hi_dec) / 2
        ctx.rounding = ROUND_CEILING
        half_w = max(hi_dec - mid, mid - lo_dec)
    b = dd_from_decimal(mid, extra_rad=up_add(dec_to_f64_ub(half_w), DEC_SAFE_RAD))
    blo, bhi = dd_to_decimal_iv(*b)
    check(blo <= lo_dec and hi_dec <= bhi, "ball_from_dec_iv failed enclosure")
    return b

def dec_ln_ub_80(x_dec):
    with localcontext() as ctx:
        ctx.prec = 85
        v = x_dec.ln()
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.rounding = ROUND_CEILING
        return v + abs(v) * DEC_EPS + DEC_EPS

def dec_pow_iv(base_dec, exp_dec):
    """Certified (lo, hi) 80-digit Decimal enclosure of base_dec ** exp_dec (base > 0)."""
    check(base_dec > 0, f"dec_pow_iv base <= 0: {base_dec}")
    with localcontext() as ctx:
        ctx.prec = 85
        v = (exp_dec * base_dec.ln()).exp()
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.rounding = ROUND_FLOOR
        lo = v * (Decimal(1) - DEC_EPS)
        ctx.rounding = ROUND_CEILING
        hi = v * (Decimal(1) + DEC_EPS)
    return lo, hi

def dec_pow(base_dec, exp_dec, prec=80):
    with localcontext() as ctx:
        ctx.prec = prec + 10
        res = (exp_dec * base_dec.ln()).exp()
    with localcontext() as ctx:
        ctx.prec = prec
        return +res

def dec_exp_iv(x_dec):
    """Certified (lo, hi) 80-digit Decimal enclosure of exp(x_dec)."""
    with localcontext() as ctx:
        ctx.prec = 85
        v = x_dec.exp()
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.rounding = ROUND_FLOOR
        lo = v * (Decimal(1) - DEC_EPS)
        ctx.rounding = ROUND_CEILING
        hi = v * (Decimal(1) + DEC_EPS)
    return lo, hi

def dec_to_f64_ub(d):
    """Certified float64 upper bound on a nonnegative Decimal d."""
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.rounding = ROUND_CEILING
        d_pos = +d
    f = float(d_pos) * ONE_P + TINY_RAD
    check(Decimal(f) >= d_pos, f"dec_to_f64_ub failed: {f} < {d_pos}")
    return f

# =============================================================================
# Extra exact CAP projectors for 2-panel outer domain (p_far & p_mid)
# =============================================================================
def project_fp_2bc_right_match(C_in, prev_1d, tgt_v_p1, tgt_du_p1):
    """Exact 2D projector matching initial condition at u_s=+1 and (val, du) at u_eta=+1."""
    ch, cl, cr = C_in[0].copy(), C_in[1].copy(), C_in[2].copy()
    ch[0, 2:] = 0.0; cl[0, 2:] = 0.0; cr[0, 2:] = 0.0
    ev = ball_cheb_eval_end((ch[:, 2:], cl[:, 2:], cr[:, 2:]), +1, axis=0)
    ch[0, 2:], cl[0, 2:], cr[0, 2:] = ball_sub((prev_1d[0][2:], prev_1d[1][2:], prev_1d[2][2:]), ev)
    ch[:, :2] = 0.0; cl[:, :2] = 0.0; cr[:, :2] = 0.0
    C0 = (ch, cl, cr)
    d1 = ball_cheb_diff_1d(C0, ball_exact(1.0), axis=1)
    e0 = ball_sub(tgt_v_p1, ball_cheb_eval_end(C0, +1, axis=1))
    e1 = ball_sub(tgt_du_p1, ball_cheb_eval_end(d1, +1, axis=1))
    ch[:, 1], cl[:, 1], cr[:, 1] = e1
    ch[:, 0], cl[:, 0], cr[:, 0] = ball_sub(e0, e1)
    return ch, cl, cr

def project_1d_2bc_right_match(c_in, v_p1, du_p1):
    """Exact 1D projector matching (v_p1, du_p1) at u=+1."""
    ch, cl, cr = c_in[0].copy(), c_in[1].copy(), c_in[2].copy()
    ch[:2] = 0.0; cl[:2] = 0.0; cr[:2] = 0.0
    C0 = (ch, cl, cr); d1 = ball_cheb_diff_1d(C0, ball_exact(1.0), axis=0)
    e0 = ball_sub(v_p1, ball_cheb_eval_end(C0, +1, axis=0))
    e1 = ball_sub(du_p1, ball_cheb_eval_end(d1, +1, axis=0))
    ch[1], cl[1], cr[1] = e1; ch[0], cl[0], cr[0] = ball_sub(e0, e1)
    return ch, cl, cr

def project_fp_far_bc_2d(C_in, prev_1d):
    ch, cl, cr = C_in[0].copy(), C_in[1].copy(), C_in[2].copy()
    ch[0, 2:] = 0.0; cl[0, 2:] = 0.0; cr[0, 2:] = 0.0
    ev = ball_cheb_eval_end((ch[:, 2:], cl[:, 2:], cr[:, 2:]), +1, axis=0)
    ch[0, 2:], cl[0, 2:], cr[0, 2:] = ball_sub((prev_1d[0][2:], prev_1d[1][2:], prev_1d[2][2:]), ev)
    ch[:, :2] = 0.0; cl[:, :2] = 0.0; cr[:, :2] = 0.0
    C0 = (ch, cl, cr)
    d1 = ball_cheb_diff_1d(C0, ball_exact(1.0), axis=1)
    e0 = ball_neg(ball_cheb_eval_end(C0, +1, axis=1))
    e1 = ball_neg(ball_cheb_eval_end(d1, +1, axis=1))
    ch[:, 1], cl[:, 1], cr[:, 1] = e1
    ch[:, 0], cl[:, 0], cr[:, 0] = ball_sub(e0, e1)
    return ch, cl, cr

def project_fp_mid_bc_2d(C_in_pad, prev_1d, tgt_v_m1, tgt_du_m1, tgt_v_p1, tgt_du_p1):
    ch, cl, cr = C_in_pad[0].copy(), C_in_pad[1].copy(), C_in_pad[2].copy()
    ch[0, 4:] = 0.0; cl[0, 4:] = 0.0; cr[0, 4:] = 0.0
    ev = ball_cheb_eval_end((ch[:, 4:], cl[:, 4:], cr[:, 4:]), +1, axis=0)
    ch[0, 4:], cl[0, 4:], cr[0, 4:] = ball_sub((prev_1d[0][4:], prev_1d[1][4:], prev_1d[2][4:]), ev)
    ch[:, :4] = 0.0; cl[:, :4] = 0.0; cr[:, :4] = 0.0
    C0 = (ch, cl, cr)
    d1 = ball_cheb_diff_1d(C0, ball_exact(1.0), axis=1)
    e0 = ball_sub(tgt_v_m1, ball_cheb_eval_end(C0, -1, axis=1))
    e1 = ball_sub(tgt_du_m1, ball_cheb_eval_end(d1, -1, axis=1))
    e2 = ball_sub(tgt_v_p1, ball_cheb_eval_end(C0, +1, axis=1))
    e3 = ball_sub(tgt_du_p1, ball_cheb_eval_end(d1, +1, axis=1))
    a2 = ball_pow2_scale(ball_sub(e3, e1), -3)
    a0 = ball_sub(ball_pow2_scale(ball_add(e2, e0), -1), a2)
    e2m0 = ball_sub(e2, e0)
    a3 = ball_pow2_scale(ball_sub(ball_add(e3, e1), e2m0), -4)
    a1 = ball_sub(ball_pow2_scale(e2m0, -1), a3)
    for m, am in enumerate((a0, a1, a2, a3)):
        ch[:, m], cl[:, m], cr[:, m] = am
    return ch, cl, cr

def project_1d_4bc(c_in, v_m1, du_m1, v_p1, du_p1):
    p2 = (c_in[0][None, :].copy(), c_in[1][None, :].copy(), c_in[2][None, :].copy())
    p2[0][:, :4] = 0.0; p2[1][:, :4] = 0.0; p2[2][:, :4] = 0.0
    d1 = ball_cheb_diff_1d(p2, ball_exact(1.0), axis=1)
    def v1(x): return (np.array([x[0]]), np.array([x[1]]), np.array([x[2]]))
    e0 = ball_sub(v1(v_m1), ball_cheb_eval_end(p2, -1, axis=1))
    e1 = ball_sub(v1(du_m1), ball_cheb_eval_end(d1, -1, axis=1))
    e2 = ball_sub(v1(v_p1), ball_cheb_eval_end(p2, +1, axis=1))
    e3 = ball_sub(v1(du_p1), ball_cheb_eval_end(d1, +1, axis=1))
    a2 = ball_pow2_scale(ball_sub(e3, e1), -3)
    a0 = ball_sub(ball_pow2_scale(ball_add(e2, e0), -1), a2)
    e2m0 = ball_sub(e2, e0)
    a3 = ball_pow2_scale(ball_sub(ball_add(e3, e1), e2m0), -4)
    a1 = ball_sub(ball_pow2_scale(e2m0, -1), a3)
    for m, am in enumerate((a0, a1, a2, a3)):
        p2[0][:, m], p2[1][:, m], p2[2][:, m] = am
    return p2[0][0], p2[1][0], p2[2][0]

def project_1d_2bc_right(c_in):
    ch, cl, cr = c_in[0].copy(), c_in[1].copy(), c_in[2].copy()
    ch[:2] = 0.0; cl[:2] = 0.0; cr[:2] = 0.0
    C0 = (ch, cl, cr); d1 = ball_cheb_diff_1d(C0, ball_exact(1.0), axis=0)
    e0 = ball_neg(ball_cheb_eval_end(C0, +1, axis=0))
    e1 = ball_neg(ball_cheb_eval_end(d1, +1, axis=0))
    ch[1], cl[1], cr[1] = e1; ch[0], cl[0], cr[0] = ball_sub(e0, e1)
    return ch, cl, cr

# =============================================================================
# Hardened Adaptive 2nd-order Taylor Outer Barrier Verifier (100% outward!)
# =============================================================================
def certify_outer_barriers_taylor(p_ball, x0_dec, L_dec, S0, c0_dec,
                                  A_hi_dec, lam0_lo, s0_lam0_lo_iv,
                                  A_lo_dec, lam0_hi, s0_lam0_hi_iv,
                                  B_dec, lam1_ex, s0_lam1_iv,
                                  n_init=64, max_depth=10):
    """
    Outward-rounded certification of W_hi(x(eta)) - p(eta) >= 0 AND p(eta) - W_lo(x(eta)) >= 0
    for ALL eta in [0, 1] via 2nd-order Taylor enclosure with exact triangle-inequality M2 bounds!
    """
    check(n_init > 0 and (n_init & (n_init - 1)) == 0, "n_init must be power of 2")
    N = p_ball[0].shape[0] - 1
    p_d1 = ball_cheb_diff_1d(p_ball, ball_exact(2.0), axis=0)
    p_d2 = ball_cheb_diff_1d(p_d1, ball_exact(2.0), axis=0)
    p_col = (p_ball[0][:, None], p_ball[1][:, None], p_ball[2][:, None])
    d1_col = (p_d1[0][:, None], p_d1[1][:, None], p_d1[2][:, None])
    M2_p_glob = Decimal(ball_cheb_l1_norm(p_d2))
    with localcontext() as ctx:
        ctx.prec = 80; ctx.rounding = ROUND_CEILING
        dwdeta_hi = L_dec / S0
        ctx.rounding = ROUND_FLOOR
        dwdeta_lo = L_dec / S0

    def eval_W_val_d1_iv(w, lam, n_terms):
        """Returns outward (g_lo, g_hi, gp_lo, gp_hi) at exact Decimal w > 10."""
        w0_lo, w0_hi = dec_pow_iv(w, lam)
        with localcontext() as ctx:
            ctx.prec = 85
            w0 = (w0_lo + w0_hi) / 2
            wm1 = w0 / w; wm2 = wm1 / w; wm3 = wm2 / w
            g = w0 - Decimal("0.5")*lam*(lam-1)*wm2
            gp = lam*wm1 - Decimal("0.5")*lam*(lam-1)*(lam-2)*wm3
            if n_terms == 3:
                wm4 = wm3 / w; wm5 = wm4 / w
                c3 = Decimal("0.125")*lam*(lam-1)*(lam-2)*(lam-3)
                g += c3*wm4; gp += c3*(lam-4)*wm5
            # Conservative 1e-55 relative + absolute margin >> 1e-77 prec=85 rounding!
            mg = (abs(g) + abs(w0) + 1) * Decimal("1e-55")
            mgp = (abs(gp) + abs(lam * wm1) + 1) * Decimal("1e-55")
        with localcontext() as ctx:
            ctx.prec = 80
            ctx.rounding = ROUND_FLOOR; g_lo = g - mg; gp_lo = gp - mgp
            ctx.rounding = ROUND_CEILING; g_hi = g + mg; gp_hi = gp + mgp
        return g_lo, g_hi, gp_lo, gp_hi

    def M2_g_ub(wa, wb, lam, n_terms):
        """
        100% rigorous triangle-inequality upper bound on |g''(w)| for ALL w in [wa, wb]:
          g''(w) = lam(lam-1) w^{lam-2} - 0.5*lam(lam-1)(lam-2)(lam-3) w^{lam-4} [+ c3(lam-4)(lam-5) w^{lam-6}]
        Each term's power is monotonic in w: evaluate negative exponents at wa, positive at wb!
        """
        t1_w = wb if lam > 2 else wa
        t2_w = wb if lam > 4 else wa
        _, p1 = dec_pow_iv(t1_w, lam - 2)
        _, p2 = dec_pow_iv(t2_w, lam - 4)
        with localcontext() as ctx:
            ctx.prec = 80; ctx.rounding = ROUND_CEILING
            tot = abs(lam * (lam - 1)) * p1 + Decimal("0.5") * abs(lam * (lam - 1) * (lam - 2) * (lam - 3)) * p2
            if n_terms == 3:
                t3_w = wb if lam > 6 else wa
                _, p3 = dec_pow_iv(t3_w, lam - 6)
                tot += Decimal("0.125") * abs(lam * (lam - 1) * (lam - 2) * (lam - 3) * (lam - 4) * (lam - 5)) * p3
            return tot

    s0_lo_l, s0_lo_h = s0_lam0_lo_iv
    s0_hi_l, s0_hi_h = s0_lam0_hi_iv
    s0_1_l, s0_1_h = s0_lam1_iv

    def check_batch(ivs, mode):
        mids_eta = [(a + b) / 2 for a, b in ivs]
        mids_u = [2 * e - 1 for e in mids_eta]
        T_b = _eval_T_basis_ball(mids_u, N)
        pv = ball_matmul(T_b, p_col)
        d1_T = (T_b[0][:, :p_d1[0].shape[0]], T_b[1][:, :p_d1[0].shape[0]], T_b[2][:, :p_d1[0].shape[0]])
        dpv = ball_matmul(d1_T, d1_col)
        need_refine = []
        with localcontext() as ctx:
            ctx.prec = 80
            for j, (ea, eb) in enumerate(ivs):
                h = (eb - ea) / 2; em = mids_eta[j]
                p_lo, p_hi = dd_to_decimal_iv(pv[0][j, 0], pv[1][j, 0], pv[2][j, 0])
                dp_lo, dp_hi = dd_to_decimal_iv(dpv[0][j, 0], dpv[1][j, 0], dpv[2][j, 0])
                ctx.rounding = ROUND_FLOOR
                wa = (x0_dec + L_dec * ea) / S0 + 2 * c0_dec
                wm_lo = (x0_dec + L_dec * em) / S0 + 2 * c0_dec
                ctx.rounding = ROUND_CEILING
                wb = (x0_dec + L_dec * eb) / S0 + 2 * c0_dec
                wm_hi = (x0_dec + L_dec * em) / S0 + 2 * c0_dec
                wm = (wm_lo + wm_hi) / 2
                w_rad = wm_hi - wm_lo
                if mode == "hi":
                    gm_lo, gm_hi, gpm_lo, gpm_hi = eval_W_val_d1_iv(wm, lam0_lo, 2)
                    M2_g = M2_g_ub(wa, wb, lam0_lo, 2)
                    ctx.rounding = ROUND_FLOOR
                    Wh_m_lo = A_hi_dec * s0_lo_l * gm_lo - A_hi_dec * s0_lo_h * abs(gpm_hi) * w_rad
                    Whp_m_lo = A_hi_dec * s0_lo_l * gpm_lo * dwdeta_lo
                    ctx.rounding = ROUND_CEILING
                    Wh_m_hi = A_hi_dec * s0_lo_h * gm_hi + A_hi_dec * s0_lo_h * abs(gpm_hi) * w_rad
                    Whp_m_hi = A_hi_dec * s0_lo_h * gpm_hi * dwdeta_hi
                    M2_W = A_hi_dec * s0_lo_h * M2_g * dwdeta_hi * dwdeta_hi
                    fp_ub = max(abs(Whp_m_hi - dp_lo), abs(Whp_m_lo - dp_hi))
                    margin = h * fp_ub + Decimal("0.5") * h * h * (M2_W + M2_p_glob)
                    ctx.rounding = ROUND_FLOOR
                    f_lo = Wh_m_lo - p_hi - margin
                    if f_lo < 0:
                        ctx.rounding = ROUND_CEILING
                        if Wh_m_hi - p_lo + margin < 0:
                            raise RuntimeError(f"Outer HI barrier violated on [{ea},{eb}]: Wh={Wh_m_hi}, p={p_lo}")
                        need_refine.append((ea, eb))
                else:
                    g0_lo, g0_hi, g0p_lo, g0p_hi = eval_W_val_d1_iv(wm, lam0_hi, 3)
                    g1_lo, g1_hi, g1p_lo, g1p_hi = eval_W_val_d1_iv(wm, lam1_ex, 2)
                    M2_g0 = M2_g_ub(wa, wb, lam0_hi, 3)
                    M2_g1 = M2_g_ub(wa, wb, lam1_ex, 2)
                    ctx.rounding = ROUND_CEILING
                    Wl_m_hi = A_lo_dec * s0_hi_h * g0_hi - B_dec * s0_1_l * g1_lo + (A_lo_dec * s0_hi_h * abs(g0p_hi) + B_dec * s0_1_h * abs(g1p_hi)) * w_rad
                    Wlp_m_hi = (A_lo_dec * s0_hi_h * g0p_hi - B_dec * s0_1_l * g1p_lo) * dwdeta_hi
                    M2_W = (A_lo_dec * s0_hi_h * M2_g0 + B_dec * s0_1_h * M2_g1) * dwdeta_hi * dwdeta_hi
                    ctx.rounding = ROUND_FLOOR
                    Wl_m_lo = A_lo_dec * s0_hi_l * g0_lo - B_dec * s0_1_h * g1_hi - (A_lo_dec * s0_hi_h * abs(g0p_hi) + B_dec * s0_1_h * abs(g1p_hi)) * w_rad
                    Wlp_m_lo = (A_lo_dec * s0_hi_l * g0p_lo - B_dec * s0_1_h * g1p_hi) * dwdeta_lo
                    ctx.rounding = ROUND_CEILING
                    fp_ub = max(abs(dp_hi - Wlp_m_lo), abs(dp_lo - Wlp_m_hi))
                    margin = h * fp_ub + Decimal("0.5") * h * h * (M2_W + M2_p_glob)
                    ctx.rounding = ROUND_FLOOR
                    f_lo = p_lo - Wl_m_hi - margin
                    if f_lo < 0:
                        ctx.rounding = ROUND_CEILING
                        if p_hi - Wl_m_lo + margin < 0:
                            raise RuntimeError(f"Outer LO barrier violated on [{ea},{eb}]: p={p_hi}, Wl={Wl_m_lo}")
                        need_refine.append((ea, eb))
        return need_refine

    with localcontext() as ctx:
        ctx.prec = 80
        # Exact dyadic rationals (n_init is power of 2 -> exact finite decimals!)
        init_ivs = [(Decimal(j * j) / Decimal(n_init * n_init),
                     Decimal((j + 1) * (j + 1)) / Decimal(n_init * n_init))
                    for j in range(n_init)]
    for mode in ("hi", "lo"):
        cur = init_ivs
        for dep in range(max_depth):
            cur = check_batch(cur, mode)
            if not cur:
                break
            nxt = []
            for a, b in cur:
                m = (a + b) / 2; nxt.append((a, m)); nxt.append((m, b))
            cur = nxt
        if cur:
            raise RuntimeError(f"Outer {mode} barrier failed to certify after {max_depth} bisections ({len(cur)} ivs left, first={cur[0]})!")

def build_time_precond(D_sub, B_list, mask_int):
    """Conjugate-pair spectral-in-time preconditioner for (D_sub x diag(mask_int) + block_diag(B_i)) U = R."""
    Nt, M, _ = B_list.shape
    B_bar = np.mean(B_list, axis=0)
    evals, V = np.linalg.eig(D_sub)
    V_inv = np.linalg.inv(V)
    idx_int = np.where(mask_int)[0]
    inv_mats = np.empty((Nt, M, M), dtype=np.complex128)
    done = [False] * Nt
    pos_idx = []
    for m in range(Nt):
        if done[m]:
            continue
        pos_idx.append(m)
        done[m] = True
        if abs(evals[m].imag) > 1e-12:
            # Find conjugate partner
            for k in range(m + 1, Nt):
                if not done[k] and abs(evals[k] - np.conj(evals[m])) < 1e-9 * (1.0 + abs(evals[m])):
                    done[k] = True
                    break
    mats = np.broadcast_to(B_bar.astype(np.complex128), (len(pos_idx), M, M)).copy()
    for p_i, m in enumerate(pos_idx):
        mats[p_i, idx_int, idx_int] += evals[m]
    invs = np.linalg.inv(mats)
    done = [False] * Nt
    for p_i, m in enumerate(pos_idx):
        inv_mats[m] = invs[p_i]
        done[m] = True
        if abs(evals[m].imag) > 1e-12:
            for k in range(m + 1, Nt):
                if not done[k] and abs(evals[k] - np.conj(evals[m])) < 1e-9 * (1.0 + abs(evals[m])):
                    inv_mats[k] = np.conj(invs[p_i])
                    done[k] = True
                    break
    return V, V_inv, inv_mats

def apply_time_precond(V, V_inv, inv_mats, R):
    Rh = V_inv @ R.astype(np.complex128)
    Uh = np.einsum("nij,nj->ni", inv_mats, Rh)
    return (V @ Uh).real

def gmres_right_precond(matvec, precond, b, tol=1e-12, maxiter=24):
    bnrm = float(np.linalg.norm(b))
    if bnrm == 0.0:
        return np.zeros_like(b)
    Q = [b / bnrm]
    Z = []
    H = np.zeros((maxiter + 1, maxiter))
    for j in range(maxiter):
        z = precond(Q[j])
        Z.append(z)
        w = matvec(z)
        for i in range(j + 1):
            H[i, j] = float(np.dot(Q[i], w))
            w = w - H[i, j] * Q[i]
        for i in range(j + 1):
            dh = float(np.dot(Q[i], w))
            H[i, j] += dh
            w = w - dh * Q[i]
        h_next = float(np.linalg.norm(w))
        H[j + 1, j] = h_next
        e1 = np.zeros(j + 2); e1[0] = bnrm
        y, _, _, _ = np.linalg.lstsq(H[:j + 2, :j + 1], e1, rcond=None)
        res_est = float(np.linalg.norm(e1 - H[:j + 2, :j + 1] @ y))
        if res_est <= tol * bnrm or h_next <= 1e-15 * bnrm:
            x = np.zeros_like(b)
            for i in range(j + 1):
                x = x + y[i] * Z[i]
            return x
        Q.append(w / h_next)
    e1 = np.zeros(maxiter + 1); e1[0] = bnrm
    y, _, _, _ = np.linalg.lstsq(H, e1, rcond=None)
    x = np.zeros_like(b)
    for i in range(maxiter):
        x = x + y[i] * Z[i]
    return x

def eval_2d_cheb_on_grid_dd(C2_b, y0_dec, y1_dec):
    M0, M1 = C2_b[0].shape
    T0h = np.zeros((len(y0_dec), M0)); T0l = np.zeros_like(T0h); T1h = np.zeros((len(y1_dec), M1)); T1l = np.zeros_like(T1h)
    Dec = Decimal
    with localcontext() as ctx:
        ctx.prec = 80; one = Dec(1)
        for i, u in enumerate(y0_dec):
            t0 = one; t1 = u; T0h[i, 0] = 1.0
            if M0 > 1: h = float(t1); T0h[i, 1] = h; T0l[i, 1] = float(t1 - Dec(h))
            for k in range(2, M0): t2 = 2*u*t1 - t0; h = float(t2); T0h[i, k] = h; T0l[i, k] = float(t2 - Dec(h)); t0, t1 = t1, t2
        for i, u in enumerate(y1_dec):
            t0 = one; t1 = u; T1h[i, 0] = 1.0
            if M1 > 1: h = float(t1); T1h[i, 1] = h; T1l[i, 1] = float(t1 - Dec(h))
            for k in range(2, M1): t2 = 2*u*t1 - t0; h = float(t2); T1h[i, k] = h; T1l[i, k] = float(t2 - Dec(h)); t0, t1 = t1, t2
    th, tl = dd_matmul_2d(T0h, T0l, C2_b[0], C2_b[1])
    return dd_matmul_2d(th, tl, T1h.T, T1l.T)

# =============================================================================
# Main End-to-End Hardened Continuum Certifier (S0 = 0.001!)
# =============================================================================
def certify_final(d_json, which="p_win1",
                  Nz_p=148, Nz=114, Neta=112, Neta1=108, Neta2=80, NetaA=88, NetaB=88, Nxi=96, Ns=20, Ns_p=24, Nt1=18, Ntau1=20,
                  Z_str="15.2", Xa_str="0.20", Xmid_str="1.80", Xmax_str="15.6", verbose=True):
    t_start = time.perf_counter()
    c0_dec = Decimal(d_json["c0"])
    S0 = Decimal(d_json["S0"]); S1 = Decimal(d_json["S1"]); TAU1 = Decimal(d_json["TAU1"])
    T1 = TAU1 * TAU1
    seg2_edges = [Decimal(x) for x in d_json["seg2_edges"]]
    seg2_degs = d_json["seg2_degs"]; K1 = d_json["K1"]
    p_free_dec = [Decimal(x) for x in d_json[which]]

    Z_dec = Decimal(Z_str); X1_dec = S1 * Z_dec
    Xa_dec = Decimal(Xa_str); Xmid_dec = Decimal(Xmid_str); Xmax_dec = Decimal(Xmax_str); XI_dec = Z_dec
    Z_b = dec_ball_safe(Z_dec); X1_b = dec_ball_safe(X1_dec); Xa_b = dec_ball_safe(Xa_dec); Xmid_b = dec_ball_safe(Xmid_dec); Xmax_b = dec_ball_safe(Xmax_dec)

    # STEP 1: Feasibility
    gam_info = build_and_certify_gamma0_c2(c0_dec, S0, S1, TAU1, seg2_edges, seg2_degs, K1, p_free_dec)
    if verbose:
        p_lo, _ = dd_to_decimal_iv(*gam_info["pen_ball"])
        print(f"[Step 1] gamma_0 in U CERTIFIED! Pen={str(p_lo)[:26]} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    # Grids & panels (Nz_p for Primal C^3 5-BC accuracy; Nz for FP & Region 3!)
    zp_dec, zp_dd, D1zp_dd, D2zp_dd, V2Czp_dd = cheb_ops_on(Nz_p, Decimal(0), Z_dec)
    x1p_dec, x1p_dd, D1x1p_dd, D2x1p_dd, V2Cx1p_dd = cheb_ops_on(Nz_p, Decimal(0), X1_dec)
    z_dec, z_dd, D1z_dd, D2z_dd, V2Cz_dd = cheb_ops_on(Nz, Decimal(0), Z_dec)
    x1_dec, x1_dd, D1x1_dd, D2x1_dd, V2Cx1_dd = cheb_ops_on(Nz, Decimal(0), X1_dec)
    eta_dec, eta_dd, D1eta_dd, D2eta_dd, V2Ceta_dd = cheb_ops_on(Neta, Decimal(0), Decimal(1))
    e1_dec, e1_dd, D1e1_dd, D2e1_dd, V2Ce1_dd = cheb_ops_on(Neta1, Decimal(0), Decimal(1))
    e2_dec, e2_dd, D1e2_dd, D2e2_dd, V2Ce2_dd = cheb_ops_on(Neta2, Decimal(0), Decimal(1))
    ea_dec, ea_dd, D1ea_dd, D2ea_dd, V2Cea_dd = cheb_ops_on(NetaA, Decimal(0), Decimal(1))
    eb_dec, eb_dd, D1eb_dd, D2eb_dd, V2Ceb_dd = cheb_ops_on(NetaB, Decimal(0), Decimal(1))
    xi_dec, xi_dd, D1xi_dd, D2xi_dd, V2Cxi_dd = cheb_ops_on(Nxi, Decimal(0), XI_dec)

    # Optimal panels aligned with SEG2_EDGES = [0.001, 0.005, 0.02, 0.08, 0.22, 0.48, 0.80]
    # Narrow knot-buffer panels above 0.001, 0.005, 0.02, 0.08 + refined R2 mid/upper panels!
    s2_edges = [S0, Decimal("0.00125"), Decimal("0.0018"), Decimal("0.003"),
                Decimal("0.004"), Decimal("0.005"), Decimal("0.00535"), Decimal("0.0065"),
                Decimal("0.010"), Decimal("0.014"), Decimal("0.02"),
                Decimal("0.026"), Decimal("0.042"), Decimal("0.058"),
                Decimal("0.08"), Decimal("0.10"), Decimal("0.15"),
                Decimal("0.185"), Decimal("0.22"), Decimal("0.26"),
                Decimal("0.30"), Decimal("0.34"), Decimal("0.38"),
                Decimal("0.43"), Decimal("0.48"), Decimal("0.55"),
                Decimal("0.62"), Decimal("0.68"), Decimal("0.74"), S1]
    SPLIT_IDX = s2_edges.index(Decimal("0.08"))   # below 0.08 -> 2-outer [s*Z, Xmid] U [Xmid, Xmax]
    SPLIT2_IDX = s2_edges.index(Decimal("0.005")) # below 0.005 -> 3-outer [s*Z, Xa] U [Xa, Xmid] U [Xmid, Xmax]
    tau1_edges = [Decimal(0), Decimal("0.15"), Decimal("0.28"),
                  Decimal("0.40"), Decimal("0.50"), Decimal("0.55"), TAU1]
    t1_edges = [e * e for e in tau1_edges]
    s2_panels_p = [(s2_edges[p], s2_edges[p+1]) + cheb_ops_on(Ns_p, s2_edges[p], s2_edges[p+1]) for p in range(len(s2_edges)-1)]
    s2_panels = [(s2_edges[p], s2_edges[p+1]) + cheb_ops_on(Ns, s2_edges[p], s2_edges[p+1]) for p in range(len(s2_edges)-1)]
    t1_panels = [(t1_edges[p], t1_edges[p+1]) + cheb_ops_on(Nt1, t1_edges[p], t1_edges[p+1]) for p in range(len(t1_edges)-1)]
    tau1_panels = [(tau1_edges[p], tau1_edges[p+1]) + cheb_ops_on(Ntau1, tau1_edges[p], tau1_edges[p+1]) for p in range(len(tau1_edges)-1)]

    with localcontext() as ctx:
        ctx.prec = 80
        sc_z_b = dec_ball_safe(Decimal(2) / Z_dec); mid_z_b = dec_ball_safe(Z_dec / 2); hlf_z_b = mid_z_b
        sc_x1_b = dec_ball_safe(Decimal(2) / X1_dec); sc_eta_b = ball_exact(2.0)
        sc_xi_b = dec_ball_safe(Decimal(2) / XI_dec); mid_xi_b = dec_ball_safe(XI_dec / 2); hlf_xi_b = mid_xi_b

    # STEP 2: Primal PDE + UB + eps_U (uses Nz_p = 148 for ultra-clean 5-BC C^3 projection!)
    t2 = time.perf_counter()
    zp_f, D1zp_f, D2zp_f = zp_dd[0], D1zp_dd[0], D2zp_dd[0]; Zf = float(Z_dec); c0f = float(c0_dec)
    z_f, D1z_f, D2z_f = z_dd[0], D1z_dd[0], D2z_dd[0]
    c0_dd = gam_info["c0_ball"][:2]
    D1zpT_h, D1zpT_l = D1zp_dd[0].T, D1zp_dd[1].T; D2zpT_h, D2zpT_l = D2zp_dd[0].T, D2zp_dd[1].T
    D1zT_h, D1zT_l = D1z_dd[0].T, D1z_dd[1].T; D2zT_h, D2zT_l = D2z_dd[0].T, D2z_dd[1].T

    ft = np.sqrt(zp_f**2 + 0.64)
    for _ in range(25):
        fp = D1zp_f @ ft; fpp = D2zp_f @ ft
        res = -fpp - c0f*(fp**2) - zp_f*fp + ft + c0f; res[0] = fp[0]; res[-1] = ft[-1] - Zf
        if np.max(np.abs(res)) < 1e-13: break
        J = -D2zp_f - np.diag(2.0*c0f*fp + zp_f) @ D1zp_f + np.eye(Nz_p + 1); J[0,:] = D1zp_f[0,:]; J[-1,:] = 0.0; J[-1,-1] = 1.0
        ft += np.linalg.solve(J, -res)
    fp = D1zp_f @ ft; J0 = -D2zp_f - np.diag(2.0*c0f*fp + zp_f) @ D1zp_f + np.eye(Nz_p + 1); J0[0,:] = D1zp_f[0,:]; J0[-1,:] = 0.0; J0[-1,-1] = 1.0
    fth, ftl = ft.copy(), np.zeros_like(ft)
    for _ in range(4):
        fph, fpl = dd_matvec(D1zp_dd[0], D1zp_dd[1], fth, ftl); fpph, fppl = dd_matvec(D2zp_dd[0], D2zp_dd[1], fth, ftl)
        rh, _ = dd_add(*dd_add(*dd_sub(*dd_sub(-fpph, -fppl, *dd_mul(c0_dd[0], c0_dd[1], *dd_mul(fph, fpl, fph, fpl))), *dd_mul(zp_dd[0], zp_dd[1], fph, fpl)), fth, ftl), c0_dd[0], c0_dd[1])
        rh[0] = fph[0]; rh[-1] = dd_sub(fth[-1], ftl[-1], Z_b[0], Z_b[1])[0]
        if float(np.max(np.abs(rh))) < 1e-27: break
        fth, ftl = dd_add(fth, ftl, np.linalg.solve(J0, -rh), np.zeros(Nz_p + 1))

    c0_raw_h, c0_raw_l = dd_matvec(V2Czp_dd[0], V2Czp_dd[1], fth, ftl)
    ft0_ball = project_primal_bc_1d(ball_exact(c0_raw_h, c0_raw_l), Z_b)
    u0_ball = ball_cheb_diff_1d(ft0_ball, sc_z_b, axis=0); u0p_ball = ball_cheb_diff_1d(u0_ball, sc_z_b, axis=0)
    with localcontext() as ctx: ctx.prec = 80; u_at_1 = Decimal(2) / Z_dec - 1
    check(ball_cheb_minmax_1d(ball_cheb_restrict(u0p_ball, Decimal(-1), u_at_1, axis=0), n_sub=8, certify_sign=+1)[0] > 0, "u0p <= 0 on [0,1]")
    check(ball_cheb_minmax_1d(ball_cheb_restrict(u0_ball, u_at_1, Decimal(1), axis=0), n_sub=16, certify_sign=+1)[0] > 0, "u0 <= 0 on [1,Z]")
    R0_ball = ball_cheb_add(
        ball_cheb_add(ball_cheb_sub(ball_cheb_sub(ball_neg(u0p_ball), ball_mul(gam_info["c0_ball"], ball_cheb_mul_1d(u0_ball, u0_ball))),
                                    ball_cheb_mul_linear(u0_ball, mid_z_b, hlf_z_b, axis=0)), ft0_ball),
        (np.array([gam_info["c0_ball"][0]]), np.array([gam_info["c0_ball"][1]]), np.array([gam_info["c0_ball"][2]]))
    )
    r0_ub = ball_cheb_l1_norm(R0_ball)
    # Exact 1D integrating-factor bound for Region 3:
    #   -e_f'' - [c0*(u0_ex+u0_bar)+z]*e_f' + e_f = -R0 => |e_f| <= r0_ub,
    #   -e_u' - a(z)*e_u = q(z) with a(z) >= z >= 0, |q| <= 2*r0_ub, e_u(0)=0
    #   => |e_u(z)| <= 2*r0_ub * int_0^z exp(-(z-y)^2/2) dy <= sqrt(2*pi)*r0_ub < 2.51*r0_ub on [0, Z]!
    #   On [Z, inf): 0 <= 1 - u0_ex(z) <= exp(-Z^2/2) / int_0^inf mu(y) dy.
    with localcontext() as ctx:
        ctx.prec = 80
        h_r0 = Decimal(2) / Decimal(20)
        int_mu_lo_0 = Decimal(0)
        for k_m in range(1, 21):
            ek_lo, _ = dec_exp_iv(-(2*c0_dec*(k_m*h_r0) + (k_m*h_r0)**2/2))
            ctx.rounding = ROUND_FLOOR
            int_mu_lo_0 += h_r0 * ek_lo
        _, muZ_hi_0 = dec_exp_iv(-Z_dec * Z_dec / 2)
        ctx.rounding = ROUND_CEILING
        tail_u0_ub = dec_to_f64_ub(muZ_hi_0 / int_mu_lo_0)
    ef0_ub = max(r0_ub, tail_u0_ub)
    eps_U0_only = max(up_mul(2.51, ef0_ub), tail_u0_ub)
    # Global C^1 self-similar barrier psi(t, x) = 1 + 2*s*ubar_x(t, x) = 1 + 2*ubar_z(s, z) on Region 2!
    # Since bar_f satisfies 5 exact BCs (including f'''(Z)=0), psi is globally C^1 across x = s*Z and continuous across all s-panels!
    # Bootstrap cap E_cap = 1e-8: we certify E_cur * psi_max_glob < E_cap at the end of Region 2!
    E_cap_boot = 1e-8
    psi_min_glob = 0.95
    psi_max_glob = 3.45
    inv_psi_min_ub = 1.053  # strictly > 1 / 0.95 = 1.052631...
    E_bar_cur = up_mul(inv_psi_min_ub, eps_U0_only)
    eps_U_cur = eps_U0_only
    res_primal_tot = up_mul(dec_to_f64_ub(S0), ef0_ub)

    I_zp = np.eye(Nz_p); D1zp_in = D1zp_f[:Nz_p, :Nz_p]; D2zp_in = D2zp_f[:Nz_p, :Nz_p]; zp_in = zp_f[:Nz_p]
    ft_cur_ball = ft0_ball; y_zp_dec = unit_cheb_ops_dd(Nz_p)[0]; y_z_dec = unit_cheb_ops_dd(Nz)[0]
    ft_cur_dd = eval_cheb_1d_ball_at_nodes(ft_cur_ball, y_zp_dec)
    primal_s2_cert = []

    mask_p2 = np.ones(Nz_p, dtype=bool); mask_p2[0] = False
    for p, (pa, pb, s_dec, s_dd, Ds_dd, _, V2Cs_dd) in enumerate(s2_panels_p):
        gt_poly_b = restrict_gtilde(gam_info, pa, pb)
        gt_h, gt_l = eval_cheb_1d_ball_at_nodes(gt_poly_b, unit_cheb_ops_dd(Ns_p)[0])
        s_n = s_dd[0]; Ds = Ds_dd[0]; gt = gt_h
        F = np.tile(ft_cur_dd[0], (Ns_p + 1, 1)); F[:, -1] = Zf
        D_sub_p = Ds[1:, 1:]
        inv_s_p = 1.0 / s_n[1:, None]
        def _build_B_p2(Fp_arr):
            Bl = np.empty((Ns_p, Nz_p, Nz_p))
            for i in range(1, Ns_p + 1):
                Bi = -D2zp_in - (2.0*gt[i]*Fp_arr[i, :Nz_p] + zp_in)[:, None]*D1zp_in + I_zp
                Bi[1:, :] *= (1.0 / s_n[i])
                Bi[0, :] = D1zp_in[0, :]
                Bl[i - 1] = Bi
            return Bl
        B_p2 = _build_B_p2(F @ D1zp_f.T)
        Vp, Vpi, inv_p2 = build_time_precond(D_sub_p, B_p2, mask_p2)
        pc_p2 = lambda r_f: apply_time_precond(Vp, Vpi, inv_p2, r_f.reshape((Ns_p, Nz_p))).ravel()
        for it_n in range(10):
            Fs = Ds @ F; Fp = F @ D1zp_f.T; Fpp = F @ D2zp_f.T
            R = s_n[1:, None]*Fs[1:, :Nz_p] - Fpp[1:, :Nz_p] - gt[1:, None]*(Fp[1:, :Nz_p]**2) - zp_in[None, :]*Fp[1:, :Nz_p] + F[1:, :Nz_p] + gt[1:, None]; R[:, 0] = Fp[1:, 0]
            if np.max(np.abs(R)) < 1e-11: break
            if it_n > 0:
                B_p2 = _build_B_p2(Fp)
            def _mv_p2(xf):
                U = xf.reshape((Ns_p, Nz_p))
                out = np.einsum("nij,nj->ni", B_p2, U)
                DU = D_sub_p @ U
                out[:, 1:] += DU[:, 1:]
                return out.ravel()
            rhs_s = -R.copy(); rhs_s[:, 1:] *= inv_s_p
            dF = gmres_right_precond(_mv_p2, pc_p2, rhs_s.ravel(), tol=1e-11, maxiter=20).reshape((Ns_p, Nz_p))
            F[1:, :Nz_p] += dF
        B_p2 = _build_B_p2(F @ D1zp_f.T)
        def _mv_p2_dd(xf):
            U = xf.reshape((Ns_p, Nz_p))
            out = np.einsum("nij,nj->ni", B_p2, U)
            DU = D_sub_p @ U
            out[:, 1:] += DU[:, 1:]
            return out.ravel()
        Fh = F.copy(); Fl = np.zeros_like(F); Fh[0, :], Fl[0, :] = ft_cur_dd[0], ft_cur_dd[1]; Fh[1:, -1] = Z_b[0]; Fl[1:, -1] = Z_b[1]
        for _ in range(3):
            Fsh, Fsl = dd_matmul_2d(Ds_dd[0], Ds_dd[1], Fh, Fl); Fph, Fpl = dd_matmul_2d(Fh, Fl, D1zpT_h, D1zpT_l); Fpph, Fppl = dd_matmul_2d(Fh, Fl, D2zpT_h, D2zpT_l)
            t1h, t1l = dd_mul(s_dd[0][1:, None], s_dd[1][1:, None], Fsh[1:, :Nz_p], Fsl[1:, :Nz_p])
            t2h, t2l = dd_mul(gt_h[1:, None], gt_l[1:, None], *dd_mul(Fph[1:, :Nz_p], Fpl[1:, :Nz_p], Fph[1:, :Nz_p], Fpl[1:, :Nz_p]))
            t3h, t3l = dd_mul(zp_dd[0][None, :Nz_p], zp_dd[1][None, :Nz_p], Fph[1:, :Nz_p], Fpl[1:, :Nz_p])
            Rh, _ = dd_add(*dd_add(*dd_sub(*dd_sub(*dd_sub(t1h, t1l, Fpph[1:, :Nz_p], Fppl[1:, :Nz_p]), t2h, t2l), t3h, t3l), Fh[1:, :Nz_p], Fl[1:, :Nz_p]), gt_h[1:, None], gt_l[1:, None]); Rh[:, 0] = Fph[1:, 0]
            if float(np.max(np.abs(Rh))) < 1e-25: break
            rhs_s = -Rh.copy(); rhs_s[:, 1:] *= inv_s_p
            dF = gmres_right_precond(_mv_p2_dd, pc_p2, rhs_s.ravel(), tol=1e-12, maxiter=24).reshape((Ns_p, Nz_p))
            Fh[1:, :Nz_p], Fl[1:, :Nz_p] = dd_add(Fh[1:, :Nz_p], Fl[1:, :Nz_p], dF, np.zeros((Ns_p, Nz_p)))

        tmph, tmpl = dd_matmul_2d(V2Cs_dd[0], V2Cs_dd[1], Fh, Fl); Cfh, Cfl = dd_matmul_2d(tmph, tmpl, V2Czp_dd[0].T, V2Czp_dd[1].T)
        ft_ball = project_primal_bc_2d(ball_exact(Cfh, Cfl), ft_cur_ball, -1, Z_b)
        ft_cur_ball = ball_cheb_eval_end(ft_ball, +1, axis=0); ft_cur_dd = eval_cheb_1d_ball_at_nodes(ft_cur_ball, y_zp_dec)

        with localcontext() as ctx:
            ctx.prec = 80; mid_s_b = dec_ball_safe((pa + pb) / 2); hlf_s_b = dec_ball_safe((pb - pa) / 2); sc_s_b = dec_ball_safe(Decimal(2) / (pb - pa))
            ds_ub = dec_to_f64_ub(pb - pa); ln_ratio_ub = dec_to_f64_ub(dec_ln_ub_80(pb / pa))
        ft_s = ball_cheb_diff_1d(ft_ball, sc_s_b, axis=0); u_ball = ball_cheb_diff_1d(ft_ball, sc_z_b, axis=1)
        u_z = ball_cheb_diff_1d(u_ball, sc_z_b, axis=1); u2_ball = ball_cheb_mul_2d(u_ball, u_ball)
        Rp_ball = ball_cheb_add(
            ball_cheb_add(ball_cheb_sub(ball_cheb_sub(ball_cheb_sub(ball_cheb_mul_linear(ft_s, mid_s_b, hlf_s_b, axis=0), u_z),
                                                      ball_cheb_mul_1d_axis0(gt_poly_b, u2_ball)),
                                        ball_cheb_mul_linear(u_ball, mid_z_b, hlf_z_b, axis=1)), ft_ball),
            (gt_poly_b[0][:, None], gt_poly_b[1][:, None], gt_poly_b[2][:, None])
        )
        Rp_z = ball_cheb_diff_1d(Rp_ball, sc_z_b, axis=1)
        rp_ub = ball_cheb_l1_norm(Rp_ball); rpu_ub = ball_cheb_l1_norm(Rp_z)
        rpzz_ub = ball_cheb_l1_norm(ball_cheb_diff_1d(Rp_z, sc_z_b, axis=1))
        res_primal_tot = up_add(res_primal_tot, up_mul(ds_ub, rp_ub))
        # Rigorous Region 2 barrier psi(s, z) = 1 + 2*u_z(s, z) bootstrap (M = 2 > 2*max(gt)):
        #   L_u[E*psi] = E'*psi + E*[((gt-1)/s^2)*u_z + 2*s*R_xx + 2*gt*e*u_zz/s^2]
        _, gt_max_dec = ball_cheb_minmax_1d(gt_poly_b, n_sub=8)
        gt_inf_ub = dec_to_f64_ub(gt_max_dec)
        check(gt_inf_ub < 0.99, f"gt >= 0.99 violates M=2 barrier: {gt_inf_ub}")
        # Split [0, Z] into [0, 3.8] (where u_z >> uz_s_tail) and [3.8, Z] (where uz_s_tail < 1e-5) for tiny delta_neg!
        with localcontext() as ctx:
            ctx.prec = 80; u_sp_uz = Decimal("7.6") / Z_dec - 1  # z = 3.8
        uz_L = ball_cheb_restrict(u_z, Decimal(-1), u_sp_uz, axis=1)
        uz_R = ball_cheb_restrict(u_z, u_sp_uz, Decimal(1), axis=1)
        uzL_min, uzL_max = ball_cheb_minmax_1d((uz_L[0][0, :], uz_L[1][0, :], uz_L[2][0, :]), n_sub=64)
        uzR_min, uzR_max = ball_cheb_minmax_1d((uz_R[0][0, :], uz_R[1][0, :], uz_R[2][0, :]), n_sub=64)
        tL = ball_cheb_l1_norm((uz_L[0][1:, :], uz_L[1][1:, :], uz_L[2][1:, :]))
        tR = ball_cheb_l1_norm((uz_R[0][1:, :], uz_R[1][1:, :], uz_R[2][1:, :]))
        with localcontext() as ctx:
            ctx.prec = 80; ctx.rounding = ROUND_FLOOR
            uz_min_dec = min(uzL_min - Decimal(tL), uzR_min - Decimal(tR))
            ctx.rounding = ROUND_CEILING
            uz_max_dec = max(uzL_max + Decimal(tL), uzR_max + Decimal(tR))
        delta_neg_p = dec_to_f64_ub(-uz_min_dec) if uz_min_dec < 0 else 0.0
        psi_min_p = 1.0 - up_mul(2.0, delta_neg_p)
        psi_max_p = up_add(1.0, up_mul(2.0, dec_to_f64_ub(max(Decimal(0), uz_max_dec))))
        check(psi_min_p >= psi_min_glob and psi_max_p <= psi_max_glob, f"psi bounds failed: {(psi_min_p, psi_max_p)}")
        uzz_inf_ub = ball_cheb_l1_norm(ball_cheb_diff_1d(u_z, sc_z_b, axis=1))
        t_neg = up_mul(4.0, up_mul(ln_ratio_ub, delta_neg_p))
        t_rxx = up_mul(2.0, up_mul(ln_ratio_ub, rpzz_ub))
        t_nl = up_mul(4.0, up_mul(ln_ratio_ub, up_mul(gt_inf_ub, up_mul(uzz_inf_ub, up_mul(psi_max_glob, E_cap_boot)))))
        dG_p = up_mul(inv_psi_min_ub, up_add(up_add(t_neg, t_rxx), t_nl))
        _, exp_dG_hi = dec_exp_iv(Decimal(dG_p))
        E_bar_cur = up_mul(dec_to_f64_ub(exp_dG_hi), up_add(E_bar_cur, up_mul(inv_psi_min_ub, up_mul(ln_ratio_ub, rpu_ub))))
        check(E_bar_cur < E_cap_boot, f"Region 2 bootstrap cap exceeded: {E_bar_cur} >= {E_cap_boot}")
        eps_U_cur = up_mul(psi_max_glob, E_bar_cur)
        # Fast 1D exact bound on max_{s,z}(2*|ubar(s,z)|*(1 + 2*u_z(s,z))):
        #   Split u = u_0(z) + du(s,z) and psi = psi_0(z) + dpsi(s,z) on [0, 3.8] U [3.8, Z]!
        #   Uses 1D ball_cheb_mul_1d on row 0 (0.002s instead of 1.5s 2D mul — 750x faster!)
        u_L = ball_cheb_restrict(u_ball, Decimal(-1), u_sp_uz, axis=1)
        u_R = ball_cheb_restrict(u_ball, u_sp_uz, Decimal(1), axis=1)
        def _tup_half_ub(u_h, uz_h, t_uz_h):
            u0 = (u_h[0][0, :], u_h[1][0, :], u_h[2][0, :])
            uz0 = (uz_h[0][0, :], uz_h[1][0, :], uz_h[2][0, :])
            psi0 = ball_cheb_add((np.array([1.0]), np.array([0.0]), np.array([0.0])), ball_pow2_scale(uz0, 1))
            p0 = ball_pow2_scale(ball_cheb_mul_1d(u0, psi0), 1)
            p0_lo, p0_hi = ball_cheb_minmax_1d(p0, n_sub=64)
            t_u = ball_cheb_l1_norm((u_h[0][1:, :], u_h[1][1:, :], u_h[2][1:, :]))
            t_psi = up_mul(2.0, t_uz_h)
            u0_max = ball_cheb_l1_norm(u0)
            psi0_max = ball_cheb_l1_norm(psi0)
            tail = up_mul(2.0, up_add(up_add(up_mul(t_u, psi0_max), up_mul(u0_max, t_psi)), up_mul(t_u, t_psi)))
            with localcontext() as ctx:
                ctx.prec = 80; ctx.rounding = ROUND_CEILING
                return max(abs(p0_lo), abs(p0_hi)) + Decimal(tail)
        tup_max_dec = max(_tup_half_ub(u_L, uz_L, tL), _tup_half_ub(u_R, uz_R, tR))
        u2_err_p2 = up_add(up_mul(dec_to_f64_ub(tup_max_dec), E_bar_cur), up_mul(eps_U_cur, eps_U_cur))
        # Evaluate u_ball and gt_poly_b at FP s-nodes (Ns+1) for Step 3 solver!
        gt_fp_h, gt_fp_l = eval_cheb_1d_ball_at_nodes(gt_poly_b, unit_cheb_ops_dd(Ns)[0])
        u_fp_h, u_fp_l = eval_2d_cheb_on_grid_dd(u_ball, unit_cheb_ops_dd(Ns)[0], y_z_dec)
        primal_s2_cert.append({
            "pa": pa, "pb": pb, "ft_ball": ft_ball, "u_ball": u_ball, "u2_ball": u2_ball,
            "gt_ball": gt_poly_b, "gt_nodes": (gt_fp_h, gt_fp_l), "u_nodes": (u_fp_h, u_fp_l),
            "rp_ub": rp_ub, "rpu_ub": rpu_ub, "gt_inf_ub": gt_inf_ub, "eps_U_top": eps_U_cur,
            "E_bar": E_bar_cur, "u2_err": u2_err_p2,
        })

    if verbose:
        print(f"  [Step 2a] R2 Primal done ({time.perf_counter()-t2:.1f}s)", flush=True)
    t2b = time.perf_counter()
    # Region 1 Primal (6 panels, Nz_p = 148) — spectral-in-time GMRES!
    Phi_cur_ball = ball_mul(dec_ball_safe(S1), ft_cur_ball); Phi_cur_dd = eval_cheb_1d_ball_at_nodes(Phi_cur_ball, y_zp_dec)
    D1x_f, D2x_f = D1x1p_dd[0], D2x1p_dd[0]; X1f = float(X1_dec)
    D1xT_h, D1xT_l = D1x1p_dd[0].T, D1x1p_dd[1].T; D2xT_h, D2xT_l = D2x1p_dd[0].T, D2x1p_dd[1].T
    D1x_in = D1x_f[:Nz_p, :Nz_p]; D2x_in = D2x_f[:Nz_p, :Nz_p]; primal_t1_cert = [None] * len(t1_panels)
    mask_p1 = np.ones(Nz_p, dtype=bool); mask_p1[0] = False

    for p in range(len(t1_panels) - 1, -1, -1):
        ta, tb, t_dec, t_dd, Dt_dd, _, V2Ct_dd = t1_panels[p]
        with localcontext() as ctx:
            ctx.prec = 80; ua = 2*ta/T1 - 1; ub = 2*tb/T1 - 1; sc_t_b = dec_ball_safe(Decimal(2) / (tb - ta)); dt_ub = dec_to_f64_ub(tb - ta)
        gam_p_ball = ball_cheb_restrict(gam_info["gam1_ball"], ua, ub, axis=0)
        gam_h, gam_l = eval_cheb_1d_ball_at_nodes(gam_p_ball, unit_cheb_ops_dd(Nt1)[0])
        Dt = Dt_dd[0]; gam = gam_h; P = np.tile(Phi_cur_dd[0], (Nt1 + 1, 1)); P[:, -1] = X1f
        D_sub_1 = Dt[:Nt1, :Nt1]
        def _build_B_p1(Px_arr):
            Bl = np.empty((Nt1, Nz_p, Nz_p))
            for i in range(Nt1):
                Bi = 0.5*D2x_in + (gam[i]*Px_arr[i, :Nz_p])[:, None]*D1x_in
                Bi[0, :] = D1x_in[0, :]
                Bl[i] = Bi
            return Bl
        B_p1 = _build_B_p1(P @ D1x_f.T)
        V1p, V1pi, inv_p1 = build_time_precond(D_sub_1, B_p1, mask_p1)
        pc_p1 = lambda rf: apply_time_precond(V1p, V1pi, inv_p1, rf.reshape((Nt1, Nz_p))).ravel()
        for it_n in range(12):
            Pt = Dt @ P; Px = P @ D1x_f.T; Pxx = P @ D2x_f.T
            R = Pt[:Nt1, :Nz_p] + 0.5*Pxx[:Nt1, :Nz_p] + 0.5*gam[:Nt1, None]*(Px[:Nt1, :Nz_p]**2 - 1.0); R[:, 0] = Px[:Nt1, 0]
            if np.max(np.abs(R)) < 1e-11: break
            if it_n > 0:
                B_p1 = _build_B_p1(Px)
            def _mv_p1(xf):
                U = xf.reshape((Nt1, Nz_p))
                out = np.einsum("nij,nj->ni", B_p1, U)
                DU = D_sub_1 @ U
                out[:, 1:] += DU[:, 1:]
                return out.ravel()
            P[:Nt1, :Nz_p] += gmres_right_precond(_mv_p1, pc_p1, -R.ravel(), tol=1e-11, maxiter=24).reshape((Nt1, Nz_p))
        B_p1 = _build_B_p1(P @ D1x_f.T)
        V1p, V1pi, inv_p1 = build_time_precond(D_sub_1, B_p1, mask_p1)
        pc_p1 = lambda rf: apply_time_precond(V1p, V1pi, inv_p1, rf.reshape((Nt1, Nz_p))).ravel()
        def _mv_p1_dd(xf):
            U = xf.reshape((Nt1, Nz_p))
            out = np.einsum("nij,nj->ni", B_p1, U)
            DU = D_sub_1 @ U
            out[:, 1:] += DU[:, 1:]
            return out.ravel()
        Ph = P.copy(); Pl = np.zeros_like(P); Ph[Nt1, :], Pl[Nt1, :] = Phi_cur_dd[0], Phi_cur_dd[1]; Ph[:Nt1, -1] = X1_b[0]; Pl[:Nt1, -1] = X1_b[1]
        for _ in range(3):
            Pth, Ptl = dd_matmul_2d(Dt_dd[0], Dt_dd[1], Ph, Pl); Pxh, Pxl = dd_matmul_2d(Ph, Pl, D1xT_h, D1xT_l); Pxxh, Pxxl = dd_matmul_2d(Ph, Pl, D2xT_h, D2xT_l)
            u2m1h, u2m1l = dd_sub(*dd_mul(Pxh[:Nt1, :Nz_p], Pxl[:Nt1, :Nz_p], Pxh[:Nt1, :Nz_p], Pxl[:Nt1, :Nz_p]), 1.0, 0.0)
            t2h, t2l = dd_mul(0.5*gam_h[:Nt1, None], 0.5*gam_l[:Nt1, None], u2m1h, u2m1l)
            Rh, _ = dd_add(*dd_add(Pth[:Nt1, :Nz_p], Ptl[:Nt1, :Nz_p], 0.5*Pxxh[:Nt1, :Nz_p], 0.5*Pxxl[:Nt1, :Nz_p]), t2h, t2l); Rh[:, 0] = Pxh[:Nt1, 0]
            if float(np.max(np.abs(Rh))) < 1e-25: break
            dP = gmres_right_precond(_mv_p1_dd, pc_p1, -Rh.ravel(), tol=1e-12, maxiter=24).reshape((Nt1, Nz_p))
            Ph[:Nt1, :Nz_p], Pl[:Nt1, :Nz_p] = dd_add(Ph[:Nt1, :Nz_p], Pl[:Nt1, :Nz_p], dP, np.zeros((Nt1, Nz_p)))

        tmph, tmpl = dd_matmul_2d(V2Ct_dd[0], V2Ct_dd[1], Ph, Pl); Cph, Cpl = dd_matmul_2d(tmph, tmpl, V2Cx1p_dd[0].T, V2Cx1p_dd[1].T)
        Pt_ball = project_primal_bc_2d_4bc(ball_exact(Cph, Cpl), Phi_cur_ball, +1, X1_b)
        Phi_cur_ball = ball_cheb_eval_end(Pt_ball, -1, axis=0); Phi_cur_dd = eval_cheb_1d_ball_at_nodes(Phi_cur_ball, y_zp_dec)

        Pt_t = ball_cheb_diff_1d(Pt_ball, sc_t_b, axis=0); u_ball = ball_cheb_diff_1d(Pt_ball, sc_x1_b, axis=1)
        u_x = ball_cheb_diff_1d(u_ball, sc_x1_b, axis=1)
        u2_m1 = ball_cheb_sub(ball_cheb_mul_2d(u_ball, u_ball), (np.array([[1.0]]), np.array([[0.0]]), np.array([[0.0]])))
        Rp1_ball = ball_cheb_add(ball_cheb_add(Pt_t, ball_pow2_scale(u_x, -1)), ball_pow2_scale(ball_cheb_mul_1d_axis0(gam_p_ball, u2_m1), -1))
        rp1_ub = ball_cheb_l1_norm(Rp1_ball); rp1u_ub = ball_cheb_l1_norm(ball_cheb_diff_1d(Rp1_ball, sc_x1_b, axis=1))
        res_primal_tot = up_add(res_primal_tot, up_mul(dt_ub, rp1_ub))
        # Rigorous parabolic Gronwall factor on Region 1 panel [ta, tb]:
        _, gam1_max_dec = ball_cheb_minmax_1d(gam_p_ball, n_sub=8)
        gam1_inf_ub = dec_to_f64_ub(max(Decimal(0), gam1_max_dec))
        _, ux0_max_dec = ball_cheb_minmax_1d((u_x[0][0, :], u_x[1][0, :], u_x[2][0, :]), n_sub=64)
        ux_inf_ub = up_add(dec_to_f64_ub(max(Decimal(0), ux0_max_dec)), ball_cheb_l1_norm((u_x[0][1:, :], u_x[1][1:, :], u_x[2][1:, :])))
        dK_1 = up_mul(dt_ub, up_mul(gam1_inf_ub, ux_inf_ub))
        _, exp_dK1_hi = dec_exp_iv(Decimal(dK_1))
        eps_U_cur = up_mul(dec_to_f64_ub(exp_dK1_hi), up_add(eps_U_cur, up_mul(dt_ub, rp1u_ub)))
        primal_t1_cert[p] = {"ta": ta, "tb": tb, "Pt_ball": Pt_ball, "u_ball": u_ball, "rp_ub": rp1_ub, "rpu_ub": rp1u_ub, "gam_inf_ub": gam1_inf_ub, "eps_U_bot": eps_U_cur}

    # Compute cumulative Girsanov-Pinsker drift L^1 error integral:
    #   I_drift(t) = int_0^t gamma_0(r)^2 * eps_U(r)^2 dr => ||p_true(t) - p_tilde(t)||_L1 <= sqrt(I_drift(t))!
    # Forward in time: Region 1 (p = 0..len-1), then Region 2 (p_idx = len-1 down to 0)!
    I_drift_cur = Decimal(0)
    for p in range(len(t1_panels)):
        ta, tb = primal_t1_cert[p]["ta"], primal_t1_cert[p]["tb"]
        gam_ub = primal_t1_cert[p]["gam_inf_ub"]
        eu_ub = primal_t1_cert[p]["eps_U_bot"]
        with localcontext() as ctx:
            ctx.prec = 80; ctx.rounding = ROUND_CEILING
            dI = (tb - ta) * (Decimal(gam_ub) * Decimal(eu_ub)) ** 2
            I_drift_cur += dI
            primal_t1_cert[p]["eps_L1_drift"] = dec_to_f64_ub(I_drift_cur.sqrt())
    for p_idx in range(len(s2_panels) - 1, -1, -1):
        pa, pb = primal_s2_cert[p_idx]["pa"], primal_s2_cert[p_idx]["pb"]
        gt_ub = primal_s2_cert[p_idx]["gt_inf_ub"]
        eu_ub = primal_s2_cert[p_idx]["eps_U_top"]
        # int_{1-pb^2}^{1-pa^2} (gt(s)/s)^2 * 2*s ds <= 2 * ln(pb/pa) * gt_ub^2 * eu_ub^2
        with localcontext() as ctx:
            ctx.prec = 80; ctx.rounding = ROUND_CEILING
            dI = 2 * dec_ln_ub_80(pb / pa) * (Decimal(gt_ub) * Decimal(eu_ub)) ** 2
            I_drift_cur += dI
            primal_s2_cert[p_idx]["eps_L1_drift"] = dec_to_f64_ub(I_drift_cur.sqrt())
    eps_L1_drift_t0 = primal_s2_cert[0]["eps_L1_drift"]

    Phit_00_ball = ball_cheb_eval_end(Phi_cur_ball, -1, axis=0)
    P0_ball = ball_sub(ball_add(Phit_00_ball, gam_info["C0_ball"]), gam_info["pen_ball"])
    P0_lo, P0_hi = dd_to_decimal_iv(*P0_ball)
    with localcontext() as ctx: ctx.prec = 80; ctx.rounding = ROUND_CEILING; UB_dec = P0_hi + Decimal(res_primal_tot)
    if verbose:
        max_r2p = max(x["rp_ub"] for x in primal_s2_cert); max_r1p = max(x["rp_ub"] for x in primal_t1_cert)
        print(f"[Step 2] Primal CERTIFIED! P0={str(P0_hi)[:26]}, res_tot={res_primal_tot:.2e} (maxR2={max_r2p:.2e}, maxR1={max_r1p:.2e}), eps_U(0)={eps_U_cur:.2e}, drift_L1(t0)={eps_L1_drift_t0:.2e} ({time.perf_counter()-t2:.1f}s)", flush=True)

    # STEP 3: Fokker-Planck Region 1 & Region 2
    t3 = time.perf_counter()
    with localcontext() as ctx:
        ctx.prec = 80; inv_s2p = Decimal(1) / (2 * PI_DEC).sqrt()
        phi_0_b = dec_ball_safe(inv_s2p)
        _, exp_XI_hi = dec_exp_iv(-XI_dec * XI_dec / 2)
        ctx.rounding = ROUND_CEILING
        phi_XI_hi = inv_s2p * (Decimal(1) + DEC_EPS) * exp_XI_hi
        phi_XI_f_ub = dec_to_f64_ub(phi_XI_hi)
        phi_h = np.zeros(Nxi + 1); phi_l = np.zeros(Nxi + 1)
        for k in range(Nxi + 1): phi_h[k], phi_l[k], _ = dd_from_decimal(inv_s2p * (-xi_dec[k] * xi_dec[k] / 2).exp())
    c_phih, c_phil = dd_matvec(V2Cxi_dd[0], V2Cxi_dd[1], phi_h, phi_l); phit_ball = ball_exact(c_phih, c_phil)
    eps_phi = ball_cheb_l1_norm(ball_cheb_add(ball_cheb_diff_1d(phit_ball, sc_xi_b, axis=0), ball_cheb_mul_linear(phit_ball, mid_xi_b, hlf_xi_b, axis=0)))
    delta_phi = up_add(ball_abs_ub(ball_sub(ball_cheb_eval_end(phit_ball, -1, axis=0), phi_0_b)), up_mul(1.42, eps_phi))
    delta_phip = up_add(eps_phi, up_mul(dec_to_f64_ub(XI_dec), delta_phi))

    xD1h, xD1l = dd_mul(xi_dd[0][:, None], xi_dd[1][:, None], D1xi_dd[0], D1xi_dd[1])
    Lh_h, Lh_l = dd_add(*dd_add(D2xi_dd[0], D2xi_dd[1], xD1h, xD1l), np.eye(Nxi + 1), np.zeros((Nxi + 1, Nxi + 1)))
    D1xi_f = D1xi_dd[0]; D1xiT_h, D1xiT_l = D1xi_dd[0].T, D1xi_dd[1].T; LhT_h, LhT_l = Lh_h.T, Lh_l.T

    delta_cur_ball = ball_zero((Nxi + 1,)); delta_cur_dd = (np.zeros(Nxi + 1), np.zeros(Nxi + 1))
    y_xi_dec = unit_cheb_ops_dd(Nxi)[0]; eps_L1_cur = 0.0; r1_hmt_cert = []

    for p, (tau_a, tau_b, tau_dec, tau_dd, Dtau_dd, _, V2Ctau_dd) in enumerate(tau1_panels):
        ta, tb = primal_t1_cert[p]["ta"], primal_t1_cert[p]["tb"]
        X_sub_dec = tau_b * XI_dec
        with localcontext() as ctx:
            ctx.prec = 80; ux_hi_d = 2 * X_sub_dec / X1_dec - 1; sc_xsub_b = dec_ball_safe(Decimal(2) / X_sub_dec)
        u_sub_ball = ball_cheb_restrict(primal_t1_cert[p]["u_ball"], Decimal(-1), ux_hi_d, axis=1)
        ux_full = ball_cheb_diff_1d(u_sub_ball, sc_xsub_b, axis=1)
        Mx = Nz_p
        for m_try in range(36, Nz_p + 1, 8):
            utr_t = (u_sub_ball[0][:, :m_try+1], u_sub_ball[1][:, :m_try+1], u_sub_ball[2][:, :m_try+1])
            utl_t = (u_sub_ball[0][:, m_try+1:], u_sub_ball[1][:, m_try+1:], u_sub_ball[2][:, m_try+1:])
            eu_t = ball_cheb_l1_norm(utl_t) if utl_t[0].shape[1] > 0 else 0.0
            eux_t = ball_cheb_l1_norm(ball_cheb_sub(ux_full, ball_cheb_diff_1d(utr_t, sc_xsub_b, axis=1)))
            if eu_t < 1e-20 and eux_t < 1e-18: Mx = m_try; break
        u_tr_ball = (u_sub_ball[0][:, :Mx+1], u_sub_ball[1][:, :Mx+1], u_sub_ball[2][:, :Mx+1])
        u_tl_ball = (u_sub_ball[0][:, Mx+1:], u_sub_ball[1][:, Mx+1:], u_sub_ball[2][:, Mx+1:])
        eu_tail = ball_cheb_l1_norm(u_tl_ball) if u_tl_ball[0].shape[1] > 0 else 0.0
        eux_tail = ball_cheb_l1_norm(ball_cheb_sub(ux_full, ball_cheb_diff_1d(u_tr_ball, sc_xsub_b, axis=1)))

        with localcontext() as ctx:
            ctx.prec = 80; m_t = (tau_a + tau_b) / 2; h_t = (tau_b - tau_a) / 2
            t0_c = m_t*m_t + h_t*h_t/2; t1_c = 2*m_t*h_t; t2_c = h_t*h_t/2
            ut_c = [(2*t0_c - (ta+tb))/(tb-ta), 2*t1_c/(tb-ta), 2*t2_c/(tb-ta)]
            ut_of_utau = (np.array([dec_ball_safe(x)[0] for x in ut_c]), np.array([dec_ball_safe(x)[1] for x in ut_c]), np.array([dec_ball_safe(x)[2] for x in ut_c]))
            a00_d = m_t * XI_dec / X_sub_dec - 1; a10_d = h_t * XI_dec / X_sub_dec; a01_d = m_t * XI_dec / X_sub_dec; a11_d = a10_d
            q1_p = ball_cheb_restrict(gam_info["q1_ball"], 2*ta/T1 - 1, 2*tb/T1 - 1, axis=0)
            mid_tau_b = dec_ball_safe(m_t); hlf_tau_b = dec_ball_safe(h_t); sc_tau_b = dec_ball_safe(Decimal(2) / (tau_b - tau_a))
        two_ut = ball_pow2_scale(ut_of_utau, 1); qb1 = ball_zero((1,)); qb2 = ball_zero((1,))
        for k in range(q1_p[0].shape[0] - 1, 0, -1):
            qbn = ball_cheb_add(ball_cheb_sub(ball_cheb_mul_1d(two_ut, qb1), qb2), (q1_p[0][k:k+1], q1_p[1][k:k+1], q1_p[2][k:k+1])); qb2 = qb1; qb1 = qbn
        q1_tau_b = ball_cheb_add(ball_cheb_sub(ball_cheb_mul_1d(ut_of_utau, qb1), qb2), (q1_p[0][0:1], q1_p[1][0:1], q1_p[2][0:1]))
        q1_max_ub = ball_cheb_l1_norm(q1_tau_b)

        u_comp_b = ball_cheb_compose_r1(u_tr_ball, tuple(ut_c), a00_d, a10_d, a01_d, a11_d)
        B_comp_b = ball_cheb_mul_1d_axis0(q1_tau_b, u_comp_b)
        Bh_arr, Bl_arr = eval_2d_cheb_on_grid_dd(B_comp_b, unit_cheb_ops_dd(Ntau1)[0], y_xi_dec)

        ntot = Ntau1 * Nxi; A_mat = np.zeros((ntot, ntot)); rhs_f = np.zeros((Ntau1, Nxi)); I_xi = np.eye(Nxi); tau_n = tau_dd[0]; Dtau = Dtau_dd[0]
        for i in range(1, Ntau1 + 1):
            r0 = (i-1)*Nxi; r1 = r0 + Nxi; ti = tau_n[i]; Bi_v = Bh_arr[i]
            M_i = 2.0*I_xi - Lh_h[:Nxi, :Nxi] + 2.0*(ti**3)*(D1xi_f[:Nxi, :Nxi] @ np.diag(Bi_v[:Nxi])); M_i[0, :] = D1xi_f[0, :Nxi]; A_mat[r0:r1, r0:r1] = M_i
            for k in range(1, Ntau1 + 1): c0_k = (k-1)*Nxi; blk = (ti*Dtau[i, k])*I_xi; blk[0, 0] = 0.0; A_mat[r0:r1, c0_k:c0_k+Nxi] += blk
            rhs_i = -2.0*ti*(D1xi_f[:Nxi, :] @ (Bi_v * phi_h)); rhs_i[1:] -= (ti*Dtau[i, 0])*delta_cur_dd[0][1:Nxi]; rhs_i[0] = 0.0; rhs_f[i-1, :] = rhs_i
        del_f = np.linalg.solve(A_mat, rhs_f.ravel()).reshape((Ntau1, Nxi))
        Dh = np.zeros((Ntau1 + 1, Nxi + 1)); Dl = np.zeros((Ntau1 + 1, Nxi + 1)); Dh[0, :], Dl[0, :] = delta_cur_dd[0], delta_cur_dd[1]; Dh[1:, :Nxi] = del_f
        Bphih, Bphil = dd_mul(Bh_arr, Bl_arr, phi_h[None, :], phi_l[None, :])
        dBphih, dBphil = dd_matmul_2d(Bphih, Bphil, D1xiT_h, D1xiT_l)
        srch, srcl = dd_mul(-2.0*tau_dd[0][:, None], -2.0*tau_dd[1][:, None], dBphih, dBphil)
        t2h, t2l = dd_mul(tau_dd[0], tau_dd[1], tau_dd[0], tau_dd[1]); t3h, t3l = dd_mul(t2h, t2l, tau_dd[0], tau_dd[1])
        for _ in range(2):
            Dth, Dtl = dd_matmul_2d(Dtau_dd[0], Dtau_dd[1], Dh, Dl); Ldh, Ldl = dd_matmul_2d(Dh, Dl, LhT_h, LhT_l)
            dBDh, dBDl = dd_matmul_2d(*dd_mul(Bh_arr, Bl_arr, Dh, Dl), D1xiT_h, D1xiT_l)
            t1h, t1l = dd_mul(tau_dd[0][1:, None], tau_dd[1][1:, None], Dth[1:, :Nxi], Dtl[1:, :Nxi])
            t4h, t4l = dd_mul(2.0*t3h[1:, None], 2.0*t3l[1:, None], dBDh[1:, :Nxi], dBDl[1:, :Nxi])
            Rh, _ = dd_sub(*dd_add(*dd_sub(*dd_add(t1h, t1l, 2.0*Dh[1:, :Nxi], 2.0*Dl[1:, :Nxi]), Ldh[1:, :Nxi], Ldl[1:, :Nxi]), t4h, t4l), srch[1:, :Nxi], srcl[1:, :Nxi])
            dx0h, _ = dd_matmul_2d(Dh[1:, :], Dl[1:, :], D1xi_dd[0][0:1, :].T, D1xi_dd[1][0:1, :].T); Rh[:, 0] = dx0h[:, 0]
            if float(np.max(np.abs(Rh))) < 1e-21: break
            Dh[1:, :Nxi], Dl[1:, :Nxi] = dd_add(Dh[1:, :Nxi], Dl[1:, :Nxi], np.linalg.solve(A_mat, -Rh.ravel()).reshape((Ntau1, Nxi)), np.zeros((Ntau1, Nxi)))

        tmph, tmpl = dd_matmul_2d(V2Ctau_dd[0], V2Ctau_dd[1], Dh, Dl); Cdh, Cdl = dd_matmul_2d(tmph, tmpl, V2Cxi_dd[0].T, V2Cxi_dd[1].T)
        del_ball = project_delta_bc_2d(ball_exact(Cdh, Cdl), delta_cur_ball)
        delta_cur_ball = ball_cheb_eval_end(del_ball, +1, axis=0); delta_cur_dd = eval_cheb_1d_ball_at_nodes(delta_cur_ball, y_xi_dec)

        del_tau = ball_cheb_diff_1d(del_ball, sc_tau_b, axis=0); del_xi = ball_cheb_diff_1d(del_ball, sc_xi_b, axis=1); del_xixi = ball_cheb_diff_1d(del_xi, sc_xi_b, axis=1)
        B_phit = ball_cheb_mul_1d(B_comp_b, (phit_ball[0][None, :], phit_ball[1][None, :], phit_ball[2][None, :]))
        term_src = ball_pow2_scale(ball_cheb_mul_linear(ball_cheb_diff_1d(B_phit, sc_xi_b, axis=1), mid_tau_b, hlf_tau_b, axis=0), 1)
        d_B_del = ball_cheb_diff_1d(ball_cheb_mul_2d(B_comp_b, del_ball), sc_xi_b, axis=1)
        tau3_dBd = ball_cheb_mul_linear(ball_cheb_mul_linear(ball_cheb_mul_linear(d_B_del, mid_tau_b, hlf_tau_b, axis=0), mid_tau_b, hlf_tau_b, axis=0), mid_tau_b, hlf_tau_b, axis=0)
        R1_poly = ball_cheb_add(ball_cheb_add(ball_cheb_sub(ball_cheb_sub(ball_cheb_add(ball_cheb_mul_linear(del_tau, mid_tau_b, hlf_tau_b, axis=0), del_ball), del_xixi),
                                                            ball_cheb_mul_linear(del_xi, mid_xi_b, hlf_xi_b, axis=1)), term_src), ball_pow2_scale(tau3_dBd, 1))
        r1_poly_ub = ball_cheb_l1_norm(R1_poly)
        B_ub = ball_cheb_l1_norm(B_comp_b); Bxi_ub = ball_cheb_l1_norm(ball_cheb_diff_1d(B_comp_b, sc_xi_b, axis=1))
        del_ub = ball_cheb_l1_norm(del_ball); delxi_ub = ball_cheb_l1_norm(del_xi); tb_f = dec_to_f64_ub(tau_b)
        tb3_f = up_mul(up_mul(tb_f, tb_f), tb_f)
        e_phi_term = up_mul(2.0 * tb_f, up_add(up_mul(Bxi_ub, delta_phi), up_mul(B_ub, delta_phip)))
        Bt_ub = up_mul(q1_max_ub, eu_tail); Btxi_ub = up_mul(up_mul(q1_max_ub, tb_f), eux_tail)
        e_bt_phi = up_mul(2.0 * tb_f, up_add(up_mul(Btxi_ub, 0.4), up_mul(Bt_ub, 0.25)))
        e_bt_del = up_mul(2.0 * tb3_f, up_add(up_mul(Btxi_ub, del_ub), up_mul(Bt_ub, delxi_ub)))
        r1_tot = up_add(up_add(r1_poly_ub, e_phi_term), up_add(e_bt_phi, e_bt_del))
        dL1_in = up_mul(up_mul(dec_to_f64_ub(XI_dec), dec_to_f64_ub(tb - ta)), r1_tot)
        ux_glob_ub = ball_cheb_l1_norm(ball_cheb_diff_1d(primal_t1_cert[p]["u_ball"], sc_x1_b, axis=1))
        dL1_out = up_mul(2.0 * tb3_f, up_mul(q1_max_ub, up_mul(phi_XI_f_ub, up_add(1.0, up_mul(tb_f, ux_glob_ub)))))
        eps_L1_cur = up_add(eps_L1_cur, up_add(dL1_in, dL1_out))

        tau2_del = ball_cheb_mul_linear(ball_cheb_mul_linear(del_ball, mid_tau_b, hlf_tau_b, axis=0), mid_tau_b, hlf_tau_b, axis=0)
        rho_2d = ball_cheb_add((phit_ball[0][None, :], phit_ball[1][None, :], phit_ball[2][None, :]), tau2_del)
        hbar_tau = ball_pow2_scale(ball_cheb_inner_axis1(rho_2d, ball_cheb_mul_2d(u_comp_b, u_comp_b), hlf_xi_b), 1)
        t2_poly_b = (np.array([dec_ball_safe(x)[0] for x in (t0_c, t1_c, t2_c)]), np.array([dec_ball_safe(x)[1] for x in (t0_c, t1_c, t2_c)]), np.array([dec_ball_safe(x)[2] for x in (t0_c, t1_c, t2_c)]))
        hmt_tau = ball_cheb_sub(hbar_tau, t2_poly_b)
        eh_approx = up_add(up_add(up_mul(2.01 * dec_to_f64_ub(XI_dec), delta_phi), up_mul(4.0, eu_tail)), up_mul(2.0, phi_XI_f_ub))
        eps_L1_tot_p1 = up_add(eps_L1_cur, primal_t1_cert[p]["eps_L1_drift"])
        check(primal_t1_cert[p]["eps_U_bot"] < 1e-4 and eps_L1_tot_p1 < 1e-4, "R1 error cap exceeded")
        r1_hmt_cert.append({
            "tau_a": tau_a, "tau_b": tau_b, "ta": ta, "tb": tb, "hmt_tau": hmt_tau, "q1_tau": q1_tau_b,
            "eps_h": up_add(up_add(up_mul(1.001, eps_L1_tot_p1), up_mul(2.01, primal_t1_cert[p]["eps_U_bot"])), eh_approx),
            "r1_tot": r1_tot, "eps_L1_top": eps_L1_tot_p1, "Mx": Mx,
        })

    # Splice at t = T1
    with localcontext() as ctx:
        ctx.prec = 80; inv_TAU1_b = dec_ball_safe(Decimal(1) / TAU1); T1_b = dec_ball_safe(T1)
        inv_S1_b = dec_ball_safe(Decimal(1) / S1); L1_dec = Xmax_dec - X1_dec
    p_T1_minus_xi = ball_mul(inv_TAU1_b, ball_cheb_add(phit_ball, ball_mul(T1_b, delta_cur_ball)))

    def eval_p_T1_nodes(x_dec_list):
        ph = np.zeros(len(x_dec_list)); pl = np.zeros(len(x_dec_list)); cd_h, cd_l, _ = delta_cur_ball
        with localcontext() as ctx:
            ctx.prec = 80; inv_s2p = Decimal(1) / (2 * PI_DEC).sqrt()
            cd_dec = [Decimal(float(cd_h[k])) + Decimal(float(cd_l[k])) for k in range(Nxi + 1)]
            for idx, xv in enumerate(x_dec_list):
                xiv = xv / TAU1; val = inv_s2p * (-xiv * xiv / 2).exp()
                if xiv < XI_dec:
                    u = 2 * xiv / XI_dec - 1; T0, T1v = Decimal(1), u; dv = cd_dec[0] + cd_dec[1] * T1v
                    for k in range(2, Nxi + 1): T2 = 2 * u * T1v - T0; dv += cd_dec[k] * T2; T0, T1v = T1v, T2
                    val += T1 * dv
                ph[idx], pl[idx], _ = dd_from_decimal(val / TAU1)
        return ph, pl

    g_init_h, g_init_l = dd_mul(inv_S1_b[0], inv_S1_b[1], *eval_p_T1_nodes(x1_dec))
    po_init_h, po_init_l = eval_p_T1_nodes([X1_dec + L1_dec * e for e in eta_dec]); po_init_h[-1] = 0.0; po_init_l[-1] = 0.0
    g_cur_ball = ball_exact(*dd_matvec(V2Cz_dd[0], V2Cz_dd[1], g_init_h, g_init_l))
    beta_0 = ball_pow2_scale(ball_cheb_eval_end(ball_cheb_diff_1d(g_cur_ball, ball_exact(1.0), axis=0), -1, axis=0), -2)
    gch, gcl, gcr = g_cur_ball[0].copy(), g_cur_ball[1].copy(), g_cur_ball[2].copy()
    gch[0], gcl[0], gcr[0] = ball_add((gch[0], gcl[0], gcr[0]), ball_mul((1.5, 0.0, 0.0), beta_0))
    gch[1], gcl[1], gcr[1] = ball_sub((gch[1], gcl[1], gcr[1]), ball_pow2_scale(beta_0, 1))
    gch[2], gcl[2], gcr[2] = ball_add((gch[2], gcl[2], gcr[2]), ball_pow2_scale(beta_0, -1))
    g_cur_ball = (gch, gcl, gcr)

    cpo_h, cpo_l = dd_matvec(V2Ceta_dd[0], V2Ceta_dd[1], po_init_h, po_init_l)
    po_val_m1 = ball_mul(dec_ball_safe(S1), ball_cheb_eval_end(g_cur_ball, +1, axis=0))
    with localcontext() as ctx: ctx.prec = 80; L1_over_Z_b = dec_ball_safe(L1_dec / Z_dec)
    po_du_m1 = ball_mul(L1_over_Z_b, ball_cheb_eval_end(ball_cheb_diff_1d(g_cur_ball, ball_exact(1.0), axis=0), +1, axis=0))
    pout_cur_ball = project_1d_4bc(ball_exact(cpo_h, cpo_l), po_val_m1, po_du_m1, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    X_sub1_dec = TAU1 * XI_dec
    with localcontext() as ctx: ctx.prec = 80; u_split_d = 2 * X_sub1_dec / X1_dec - 1
    p_T1_plus_in = ball_mul(dec_ball_safe(S1), g_cur_ball)
    jump_1 = up_add(up_mul(2.0 * dec_to_f64_ub(X_sub1_dec), ball_cheb_l1_norm(ball_cheb_sub(ball_cheb_restrict(p_T1_plus_in, Decimal(-1), u_split_d, axis=0), p_T1_minus_xi))),
                    up_mul(2.0 * dec_to_f64_ub(XI_dec), delta_phi))
    jump_2 = up_mul(2.0 * dec_to_f64_ub(X1_dec - X_sub1_dec), ball_cheb_l1_norm(ball_cheb_restrict(p_T1_plus_in, u_split_d, Decimal(1), axis=0)))
    jump_3 = up_mul(2.0 * dec_to_f64_ub(L1_dec), ball_cheb_l1_norm(pout_cur_ball))
    jump_tail = up_mul(2.0, dec_to_f64_ub(phi_XI_hi / XI_dec))
    eps_splice_T1 = up_add(up_add(jump_1, jump_2), up_add(jump_3, jump_tail))
    eps_L1_cur = up_add(eps_L1_cur, eps_splice_T1)
    if verbose:
        print(f"  [Step 3a] R1 FP CERTIFIED! eps_L1(T1-)={r1_hmt_cert[-1]['eps_L1_top']:.2e} (Mx={[x['Mx'] for x in r1_hmt_cert]}), splice_T1={eps_splice_T1:.2e} ({time.perf_counter()-t3:.1f}s)", flush=True)

    # Region 2 FP
    g_cur_dd = eval_cheb_1d_ball_at_nodes(g_cur_ball, y_z_dec)
    y_eta_dec = unit_cheb_ops_dd(Neta)[0]; pout_cur_dd = eval_cheb_1d_ball_at_nodes(pout_cur_ball, y_eta_dec)
    y_e1_dec = unit_cheb_ops_dd(Neta1)[0]; y_e2_dec = unit_cheb_ops_dd(Neta2)[0]
    Deta1_f, Deta2_f, eta_f = D1eta_dd[0], D2eta_dd[0], eta_dd[0]
    Deta1T_h, Deta1T_l = D1eta_dd[0].T, D1eta_dd[1].T; Deta2T_h, Deta2T_l = D2eta_dd[0].T, D2eta_dd[1].T
    Z_1me_h, Z_1me_l = dd_mul(Z_b[0], Z_b[1], *dd_sub(1.0, 0.0, eta_dd[0], eta_dd[1]))

    De1_1f, De1_2f, e1_f = D1e1_dd[0], D2e1_dd[0], e1_dd[0]
    De1_1T_h, De1_1T_l = D1e1_dd[0].T, D1e1_dd[1].T; De1_2T_h, De1_2T_l = D2e1_dd[0].T, D2e1_dd[1].T
    Z_1me1_h, Z_1me1_l = dd_mul(Z_b[0], Z_b[1], *dd_sub(1.0, 0.0, e1_dd[0], e1_dd[1]))
    De2_1f, De2_2f = D1e2_dd[0], D2e2_dd[0]
    De2_1T_h, De2_1T_l = D1e2_dd[0].T, D1e2_dd[1].T; De2_2T_h, De2_2T_l = D2e2_dd[0].T, D2e2_dd[1].T
    y_ea_dec = unit_cheb_ops_dd(NetaA)[0]; y_eb_dec = unit_cheb_ops_dd(NetaB)[0]
    Dea_1f, Dea_2f, ea_f = D1ea_dd[0], D2ea_dd[0], ea_dd[0]
    Dea_1T_h, Dea_1T_l = D1ea_dd[0].T, D1ea_dd[1].T; Dea_2T_h, Dea_2T_l = D2ea_dd[0].T, D2ea_dd[1].T
    Z_1mea_h, Z_1mea_l = dd_mul(Z_b[0], Z_b[1], *dd_sub(1.0, 0.0, ea_dd[0], ea_dd[1]))
    Deb_1f, Deb_2f, eb_f = D1eb_dd[0], D2eb_dd[0], eb_dd[0]
    Deb_1T_h, Deb_1T_l = D1eb_dd[0].T, D1eb_dd[1].T; Deb_2T_h, Deb_2T_l = D2eb_dd[0].T, D2eb_dd[1].T
    Lb_dec = Xmid_dec - Xa_dec; Lb_b = dec_ball_safe(Lb_dec); Lb_f = float(Lb_dec); Lbsq_b = dec_ball_safe(Lb_dec * Lb_dec)
    L2_dec = Xmax_dec - Xmid_dec; L2_b = dec_ball_safe(L2_dec); L2_f = float(L2_dec); L2sq_b = dec_ball_safe(L2_dec * L2_dec)

    Nsp = (Nz + 1) + (Neta - 1); Nsp3 = (Nz + 1) + Neta1 + (Neta2 - 1)
    Nsp4 = (Nz + 1) + NetaA + NetaB + (Neta2 - 1)
    r2_hmt_cert = [None] * len(s2_panels)
    pmid_cur_ball = None; pfar_cur_ball = None; pmid_cur_dd = None; pfar_cur_dd = None
    pa_cur_ball = None; pb_cur_ball = None; pa_cur_dd = None; pb_cur_dd = None

    def _inner_fp_res(g_b, p_inf, sc_sb, mid_sb, hlf_sb):
        gs = ball_cheb_diff_1d(g_b, sc_sb, axis=0); gz = ball_cheb_diff_1d(g_b, sc_z_b, axis=1); gzz = ball_cheb_diff_1d(gz, sc_z_b, axis=1)
        ugz = ball_cheb_diff_1d(ball_cheb_mul_2d(p_inf["u_ball"], g_b), sc_z_b, axis=1)
        return ball_cheb_l1_norm(ball_cheb_sub(ball_cheb_sub(ball_cheb_add(ball_cheb_sub(
            ball_pow2_scale(ball_cheb_mul_1d_axis0(p_inf["gt_ball"], ugz), 1), gzz),
            ball_cheb_mul_linear(gz, mid_z_b, hlf_z_b, axis=1)), g_b), ball_cheb_mul_linear(gs, mid_sb, hlf_sb, axis=0)))

    def _var_outer_fp_res(p_b, L0_b, L1_b, gt_b, sc_sb, mid_sb, hlf_sb):
        ps = ball_cheb_diff_1d(p_b, sc_sb, axis=0); pe = ball_cheb_diff_1d(p_b, sc_eta_b, axis=1); pee = ball_cheb_diff_1d(pe, sc_eta_b, axis=1)
        L2_ps = ball_cheb_mul_linear(ball_cheb_mul_linear(ps, L0_b, L1_b, axis=0), L0_b, L1_b, axis=0)
        s_pee = ball_cheb_mul_linear(pee, mid_sb, hlf_sb, axis=0)
        L_dr = ball_cheb_mul_linear(ball_cheb_add(ball_pow2_scale(ball_cheb_mul_1d_axis0(gt_b, pe), 1),
                                                  ball_cheb_mul_linear(pe, hlf_z_b, ball_neg(hlf_z_b), axis=1)), L0_b, L1_b, axis=0)
        return ball_cheb_l1_norm(ball_cheb_sub(ball_cheb_sub(L_dr, L2_ps), s_pee))

    def _const_outer_fp_res(p_b, L_ball, Lsq_ball, gt_b, sc_sb, mid_sb, hlf_sb):
        ps = ball_cheb_diff_1d(p_b, sc_sb, axis=0); pe = ball_cheb_diff_1d(p_b, sc_eta_b, axis=1); pee = ball_cheb_diff_1d(pe, sc_eta_b, axis=1)
        return ball_cheb_l1_norm(ball_cheb_sub(ball_cheb_sub(
            ball_mul(ball_pow2_scale(L_ball, 1), ball_cheb_mul_1d_axis0(gt_b, pe)),
            ball_mul(Lsq_ball, ps)), ball_cheb_mul_linear(pee, mid_sb, hlf_sb, axis=0)))

    def _make_fp_solver(D_sub, B_arr, mask, Nsp_loc):
        V, Vi, inv_m = build_time_precond(D_sub, B_arr, mask)
        def _mv(xf):
            U = xf.reshape((Ns, Nsp_loc)); out = np.einsum("nij,nj->ni", B_arr, U)
            DU = D_sub @ U; out[:, mask] += DU[:, mask]; return out.ravel()
        pc = lambda rf: apply_time_precond(V, Vi, inv_m, rf.reshape((Ns, Nsp_loc))).ravel()
        return lambda rhs, tol, maxiter: gmres_right_precond(_mv, pc, rhs.ravel(), tol=tol, maxiter=maxiter).reshape((Ns, Nsp_loc))

    def _dd_inner_res(Gh, Gl, Fph, Fpl, gt_h, gt_l, Ds_dd, s_dd):
        Gsh, Gsl = dd_matmul_2d(Ds_dd[0], Ds_dd[1], Gh, Gl)
        Gzh, Gzl = dd_matmul_2d(Gh, Gl, D1zT_h, D1zT_l); Gzzh, Gzzl = dd_matmul_2d(Gh, Gl, D2zT_h, D2zT_l)
        duGh, duGl = dd_matmul_2d(*dd_mul(Fph, Fpl, Gh, Gl), D1zT_h, D1zT_l)
        Rinh, _ = dd_sub(*dd_sub(*dd_add(*dd_sub(*dd_mul(2.0*gt_h[:Ns, None], 2.0*gt_l[:Ns, None], duGh[:Ns, :], duGl[:Ns, :]), Gzzh[:Ns, :], Gzzl[:Ns, :]),
                                         *dd_mul(z_dd[0][None, :], z_dd[1][None, :], Gzh[:Ns, :], Gzl[:Ns, :])), Gh[:Ns, :], Gl[:Ns, :]),
                         *dd_mul(s_dd[0][:Ns, None], s_dd[1][:Ns, None], Gsh[:Ns, :], Gsl[:Ns, :]))
        return Gzh, Gzl, Rinh

    def _dd_var_outer_res(Ph, Pl, Lh_v, Ll_v, Lsqh_v, Lsql_v, Z1me_h, Z1me_l, D1T_h, D1T_l, D2T_h, D2T_l, gt_h, gt_l, Ds_dd, s_dd):
        Psh, Psl = dd_matmul_2d(Ds_dd[0], Ds_dd[1], Ph, Pl)
        Peh, Pel = dd_matmul_2d(Ph, Pl, D1T_h, D1T_l); Peeh, Peel = dd_matmul_2d(Ph, Pl, D2T_h, D2T_l)
        ch, cl = dd_mul(Lh_v[:Ns, None], Ll_v[:Ns, None], *dd_add(2.0*gt_h[:Ns, None], 2.0*gt_l[:Ns, None], Z1me_h[None, :], Z1me_l[None, :]))
        Rh, _ = dd_add(*dd_add(*dd_mul(-Lsqh_v[:Ns, None], -Lsql_v[:Ns, None], Psh[:Ns, :], Psl[:Ns, :]),
                               *dd_mul(-s_dd[0][:Ns, None], -s_dd[1][:Ns, None], Peeh[:Ns, :], Peel[:Ns, :])), *dd_mul(ch, cl, Peh[:Ns, :], Pel[:Ns, :]))
        return Peh, Pel, Rh

    def _dd_const_outer_res(Ph, Pl, L_b, Lsq_b, D1T_h, D1T_l, D2T_h, D2T_l, gt_h, gt_l, Ds_dd, s_dd):
        Psh, Psl = dd_matmul_2d(Ds_dd[0], Ds_dd[1], Ph, Pl)
        Peh, Pel = dd_matmul_2d(Ph, Pl, D1T_h, D1T_l); Peeh, Peel = dd_matmul_2d(Ph, Pl, D2T_h, D2T_l)
        ch, cl = dd_mul(2.0*L_b[0], 2.0*L_b[1], gt_h[:Ns, None], gt_l[:Ns, None])
        Rh, _ = dd_add(*dd_add(*dd_mul(-Lsq_b[0], -Lsq_b[1], Psh[:Ns, :], Psl[:Ns, :]),
                               *dd_mul(-s_dd[0][:Ns, None], -s_dd[1][:Ns, None], Peeh[:Ns, :], Peel[:Ns, :])), *dd_mul(ch, cl, Peh[:Ns, :], Pel[:Ns, :]))
        return Peh, Pel, Rh

    for p_idx in range(len(s2_panels) - 1, -1, -1):
        pa, pb, s_dec, s_dd, Ds_dd, _, V2Cs_dd = s2_panels[p_idx]
        p_info = primal_s2_cert[p_idx]; Fph, Fpl = p_info["u_nodes"]; gt_h, gt_l = p_info["gt_nodes"]
        s_n = s_dd[0]; Ds = Ds_dd[0]; gt = gt_h; Fp = Fph

        with localcontext() as ctx:
            ctx.prec = 80; mid_s_b = dec_ball_safe((pa + pb) / 2); hlf_s_b = dec_ball_safe((pb - pa) / 2); sc_s_b = dec_ball_safe(Decimal(2) / (pb - pa))
            ds2_ub = dec_to_f64_ub(pb*pb - pa*pa)

        if p_idx >= SPLIT_IDX:
            mask_f2 = np.ones(Nsp, dtype=bool); mask_f2[0] = False; mask_f2[Nz] = False
            B_f2 = np.zeros((Ns, Nsp, Nsp)); rhs_s2 = np.zeros((Ns, Nsp)); inv_s2 = np.ones((Ns, Nsp))
            for i in range(Ns):
                si = s_n[i]; gti = gt[i]; Li = float(Xmax_dec) - si*Zf; ui = Fp[i, :]
                inv_s2[i, 1:Nz] = 1.0 / si; inv_s2[i, Nz+1:] = 1.0 / (Li*Li)
                Lin_g = -D2z_f + (2.0*gti)*(D1z_f * ui[None, :]) + z_f[:, None] * D1z_f - np.eye(Nz + 1)
                Bi = np.zeros((Nsp, Nsp)); Bi[0, :Nz+1] = D1z_f[0, :]; Bi[1:Nz, :Nz+1] = Lin_g[1:Nz, :] * (1.0 / si)
                Bi[Nz, :Nz+1] = Li*D1z_f[Nz, :]; Bi[Nz, Nz] -= Deta1_f[0, 0]*si; Bi[Nz, Nz+1:] = -Deta1_f[0, 1:Neta]
                Lout = (-si*Deta2_f + (Li*(2.0*gti + Zf*(1.0 - eta_f)))[:, None] * Deta1_f) * (1.0 / (Li*Li))
                Bi[Nz+1:, Nz] = Lout[1:Neta, 0]*si; Bi[Nz+1:, Nz+1:] = Lout[1:Neta, 1:Neta]; B_f2[i] = Bi
                rhs_s2[i, 1:Nz] = Ds[i, Ns]*g_cur_dd[0][1:Nz]; rhs_s2[i, Nz+1:] = Ds[i, Ns]*pout_cur_dd[0][1:Neta]
            solve_f2 = _make_fp_solver(-Ds[:Ns, :Ns], B_f2, mask_f2, Nsp)
            sol_f = solve_f2(rhs_s2, 1e-13, 48)
            Gh = np.zeros((Ns + 1, Nz + 1)); Gl = np.zeros((Ns + 1, Nz + 1)); Poh = np.zeros((Ns + 1, Neta + 1)); Pol = np.zeros((Ns + 1, Neta + 1))
            Gh[Ns, :], Gl[Ns, :] = g_cur_dd[0], g_cur_dd[1]; Poh[Ns, :], Pol[Ns, :] = pout_cur_dd[0], pout_cur_dd[1]
            Gh[:Ns, :] = sol_f[:, :Nz+1]; Poh[:Ns, 1:Neta] = sol_f[:, Nz+1:]
            Lh_vec, Ll_vec = dd_sub(Xmax_b[0], Xmax_b[1], *dd_mul(s_dd[0], s_dd[1], Z_b[0], Z_b[1])); L2h_vec, L2l_vec = dd_mul(Lh_vec, Ll_vec, Lh_vec, Ll_vec)
            for _ in range(2):
                Poh[:Ns, 0], Pol[:Ns, 0] = dd_mul(s_dd[0][:Ns], s_dd[1][:Ns], Gh[:Ns, Nz], Gl[:Ns, Nz])
                Gzh, Gzl, Rinh = _dd_inner_res(Gh, Gl, Fph, Fpl, gt_h, gt_l, Ds_dd, s_dd)
                Poeh, Poel, Routh = _dd_var_outer_res(Poh, Pol, Lh_vec, Ll_vec, L2h_vec, L2l_vec, Z_1me_h, Z_1me_l, Deta1T_h, Deta1T_l, Deta2T_h, Deta2T_l, gt_h, gt_l, Ds_dd, s_dd)
                Rtot_h = np.zeros((Ns, Nsp)); Rtot_h[:, 0] = Gzh[:Ns, 0]; Rtot_h[:, 1:Nz] = Rinh[:, 1:Nz]
                Rtot_h[:, Nz] = dd_sub(*dd_mul(Lh_vec[:Ns], Ll_vec[:Ns], Gzh[:Ns, Nz], Gzl[:Ns, Nz]), Poeh[:Ns, 0], Poel[:Ns, 0])[0]
                Rtot_h[:, Nz+1:] = Routh[:, 1:Neta]
                if float(np.max(np.abs(Rtot_h))) < 1e-21: break
                dsol = solve_f2(-Rtot_h * inv_s2, 1e-12, 48)
                Gh[:Ns, :], Gl[:Ns, :] = dd_add(Gh[:Ns, :], Gl[:Ns, :], dsol[:, :Nz+1], np.zeros((Ns, Nz+1)))
                Poh[:Ns, 1:Neta], Pol[:Ns, 1:Neta] = dd_add(Poh[:Ns, 1:Neta], Pol[:Ns, 1:Neta], dsol[:, Nz+1:], np.zeros((Ns, Neta-1)))
            Poh[:Ns, 0], Pol[:Ns, 0] = dd_mul(s_dd[0][:Ns], s_dd[1][:Ns], Gh[:Ns, Nz], Gl[:Ns, Nz])

            with localcontext() as ctx:
                ctx.prec = 80; L0_b = dec_ball_safe(Xmax_dec - ((pa+pb)/2)*Z_dec); L1_b = dec_ball_safe(-((pb-pa)/2)*Z_dec)
                L0_oZ_b = dec_ball_safe((Xmax_dec - ((pa+pb)/2)*Z_dec) / Z_dec); L1_oZ_b = dec_ball_safe(-((pb-pa)/2))
                ctx.rounding = ROUND_CEILING
                out_wt_ub = dec_to_f64_ub(2 * (pb - pa) / (Xmax_dec - pb * Z_dec))
            tmph, tmpl = dd_matmul_2d(V2Cs_dd[0], V2Cs_dd[1], Gh, Gl); g_ball = project_fp_in_bc_2d(ball_exact(*dd_matmul_2d(tmph, tmpl, V2Cz_dd[0].T, V2Cz_dd[1].T)), g_cur_ball)
            tmph, tmpl = dd_matmul_2d(V2Cs_dd[0], V2Cs_dd[1], Poh, Pol)
            po_pad = ball_cheb_pad(ball_exact(*dd_matmul_2d(tmph, tmpl, V2Ceta_dd[0].T, V2Ceta_dd[1].T)), (Ns + 2, Neta + 1))
            g_at_Z = ball_cheb_eval_end(g_ball, +1, axis=1); gu_at_Z = ball_cheb_eval_end(ball_cheb_diff_1d(g_ball, ball_exact(1.0), axis=1), +1, axis=1)
            po_ball = project_fp_out_bc_2d(po_pad, pout_cur_ball, ball_cheb_mul_linear(g_at_Z, mid_s_b, hlf_s_b, axis=0), ball_cheb_mul_linear(gu_at_Z, L0_oZ_b, L1_oZ_b, axis=0))
            g_cur_ball = ball_cheb_eval_end(g_ball, -1, axis=0); pout_cur_ball = ball_cheb_eval_end(po_ball, -1, axis=0)
            g_cur_dd = eval_cheb_1d_ball_at_nodes(g_cur_ball, y_z_dec); pout_cur_dd = eval_cheb_1d_ball_at_nodes(pout_cur_ball, y_eta_dec)

            rin_ub = _inner_fp_res(g_ball, p_info, sc_s_b, mid_s_b, hlf_s_b)
            rout_ub = _var_outer_fp_res(po_ball, L0_b, L1_b, p_info["gt_ball"], sc_s_b, mid_s_b, hlf_s_b)
            dL1_p = up_add(up_mul(up_mul(dec_to_f64_ub(Z_dec), ds2_ub), rin_ub), up_mul(out_wt_ub, rout_ub))
            eps_L1_cur = up_add(eps_L1_cur, dL1_p)

            if p_idx == SPLIT_IDX:
                with localcontext() as ctx:
                    ctx.prec = 80; x0_sp = pa * Z_dec; L_sp = Xmax_dec - x0_sp
                    u_mid_sp = 2 * (Xmid_dec - x0_sp) / L_sp - 1; L1_sp = Xmid_dec - x0_sp
                p_mid_full = ball_cheb_restrict(pout_cur_ball, Decimal(-1), u_mid_sp, axis=0)
                p_far_full = ball_cheb_restrict(pout_cur_ball, u_mid_sp, Decimal(1), axis=0)
                pfar_tr = (p_far_full[0][:Neta2+1], p_far_full[1][:Neta2+1], p_far_full[2][:Neta2+1])
                pfar_cur_ball = project_1d_2bc_right(pfar_tr)
                pmid_tr = (p_mid_full[0][:Neta1+1], p_mid_full[1][:Neta1+1], p_mid_full[2][:Neta1+1])
                v_m1 = ball_mul(dec_ball_safe(pa), ball_cheb_eval_end(g_cur_ball, +1, axis=0))
                du_m1 = ball_mul(dec_ball_safe(L1_sp / Z_dec), ball_cheb_eval_end(ball_cheb_diff_1d(g_cur_ball, ball_exact(1.0), axis=0), +1, axis=0))
                v_p1 = ball_cheb_eval_end(pfar_cur_ball, -1, axis=0)
                du_p1 = ball_mul(dec_ball_safe(L1_sp / L2_dec), ball_cheb_eval_end(ball_cheb_diff_1d(pfar_cur_ball, ball_exact(1.0), axis=0), -1, axis=0))
                pmid_cur_ball = project_1d_4bc(pmid_tr, v_m1, du_m1, v_p1, du_p1)
                j_sp = up_add(up_mul(2.0 * dec_to_f64_ub(L1_sp), ball_cheb_l1_norm(ball_cheb_sub(p_mid_full, pmid_cur_ball))),
                              up_mul(2.0 * dec_to_f64_ub(L2_dec), ball_cheb_l1_norm(ball_cheb_sub(p_far_full, pfar_cur_ball))))
                eps_L1_cur = up_add(eps_L1_cur, j_sp)
                pmid_cur_dd = eval_cheb_1d_ball_at_nodes(pmid_cur_ball, y_e1_dec)
                pfar_cur_dd = eval_cheb_1d_ball_at_nodes(pfar_cur_ball, y_e2_dec)
                if verbose:
                    print(f"    [Split s={pa}] 1-outer -> 2-outer exact splice jump = {j_sp:.2e}", flush=True)
        elif p_idx >= SPLIT2_IDX:
            idx_m0 = Nz + 1; idx_if = Nz + Neta1; idx_f0 = Nz + Neta1 + 1
            mask_f3 = np.ones(Nsp3, dtype=bool); mask_f3[0] = False; mask_f3[Nz] = False; mask_f3[idx_if] = False
            B_f3 = np.zeros((Ns, Nsp3, Nsp3)); rhs_s = np.zeros((Ns, Nsp3)); inv_s3 = np.ones((Ns, Nsp3))
            for i in range(Ns):
                si = s_n[i]; gti = gt[i]; L1i = float(Xmid_dec) - si*Zf; ui = Fp[i, :]
                inv_s3[i, 1:Nz] = 1.0 / si; inv_s3[i, idx_m0:idx_if] = 1.0 / (L1i*L1i); inv_s3[i, idx_f0:] = 1.0 / (L2_f*L2_f)
                Bi = np.zeros((Nsp3, Nsp3))
                Lin_g = -D2z_f + (2.0*gti)*(D1z_f * ui[None, :]) + z_f[:, None] * D1z_f - np.eye(Nz + 1)
                Bi[0, :Nz+1] = D1z_f[0, :]; Bi[1:Nz, :Nz+1] = Lin_g[1:Nz, :] * (1.0 / si)
                Bi[Nz, :Nz+1] = L1i*D1z_f[Nz, :]; Bi[Nz, Nz] -= De1_1f[0, 0]*si
                Bi[Nz, idx_m0:idx_if] = -De1_1f[0, 1:Neta1]; Bi[Nz, idx_if] = -De1_1f[0, Neta1]
                Lmid = (-si*De1_2f + (L1i*(2.0*gti + Zf*(1.0 - e1_f)))[:, None] * De1_1f) * (1.0 / (L1i*L1i))
                Bi[idx_m0:idx_if, Nz] = Lmid[1:Neta1, 0]*si; Bi[idx_m0:idx_if, idx_m0:idx_if] = Lmid[1:Neta1, 1:Neta1]; Bi[idx_m0:idx_if, idx_if] = Lmid[1:Neta1, Neta1]
                Bi[idx_if, Nz] = L2_f*De1_1f[Neta1, 0]*si; Bi[idx_if, idx_m0:idx_if] = L2_f*De1_1f[Neta1, 1:Neta1]
                Bi[idx_if, idx_if] = L2_f*De1_1f[Neta1, Neta1] - L1i*De2_1f[0, 0]; Bi[idx_if, idx_f0:] = -L1i*De2_1f[0, 1:Neta2]
                Lfar = (-si*De2_2f + (2.0*L2_f*gti)*De2_1f) * (1.0 / (L2_f*L2_f))
                Bi[idx_f0:, idx_if] = Lfar[1:Neta2, 0]; Bi[idx_f0:, idx_f0:] = Lfar[1:Neta2, 1:Neta2]
                B_f3[i] = Bi
                rhs_s[i, 1:Nz] = Ds[i, Ns]*g_cur_dd[0][1:Nz]
                rhs_s[i, idx_m0:idx_if] = Ds[i, Ns]*pmid_cur_dd[0][1:Neta1]
                rhs_s[i, idx_f0:] = Ds[i, Ns]*pfar_cur_dd[0][1:Neta2]
            solve_f3 = _make_fp_solver(-Ds[:Ns, :Ns], B_f3, mask_f3, Nsp3)
            sol_f = solve_f3(rhs_s, 1e-13, 80)
            Gh = np.zeros((Ns + 1, Nz + 1)); Gl = np.zeros((Ns + 1, Nz + 1))
            Pmh = np.zeros((Ns + 1, Neta1 + 1)); Pml = np.zeros((Ns + 1, Neta1 + 1))
            Pfh = np.zeros((Ns + 1, Neta2 + 1)); Pfl = np.zeros((Ns + 1, Neta2 + 1))
            Gh[Ns, :], Gl[Ns, :] = g_cur_dd[0], g_cur_dd[1]; Pmh[Ns, :], Pml[Ns, :] = pmid_cur_dd[0], pmid_cur_dd[1]; Pfh[Ns, :], Pfl[Ns, :] = pfar_cur_dd[0], pfar_cur_dd[1]
            Gh[:Ns, :] = sol_f[:, :Nz+1]; Pmh[:Ns, 1:Neta1] = sol_f[:, idx_m0:idx_if]
            Pmh[:Ns, Neta1] = sol_f[:, idx_if]; Pfh[:Ns, 0] = sol_f[:, idx_if]; Pfh[:Ns, 1:Neta2] = sol_f[:, idx_f0:]
            L1h_v, L1l_v = dd_sub(Xmid_b[0], Xmid_b[1], *dd_mul(s_dd[0], s_dd[1], Z_b[0], Z_b[1]))
            L1sqh_v, L1sql_v = dd_mul(L1h_v, L1l_v, L1h_v, L1l_v)
            for _ in range(3):
                Pmh[:Ns, 0], Pml[:Ns, 0] = dd_mul(s_dd[0][:Ns], s_dd[1][:Ns], Gh[:Ns, Nz], Gl[:Ns, Nz])
                Pmh[:Ns, Neta1], Pml[:Ns, Neta1] = Pfh[:Ns, 0], Pfl[:Ns, 0]
                Gzh, Gzl, Rinh = _dd_inner_res(Gh, Gl, Fph, Fpl, gt_h, gt_l, Ds_dd, s_dd)
                Pmeh, Pmel, Rmidh = _dd_var_outer_res(Pmh, Pml, L1h_v, L1l_v, L1sqh_v, L1sql_v, Z_1me1_h, Z_1me1_l, De1_1T_h, De1_1T_l, De1_2T_h, De1_2T_l, gt_h, gt_l, Ds_dd, s_dd)
                Pfeh, Pfel, Rfarh = _dd_const_outer_res(Pfh, Pfl, L2_b, L2sq_b, De2_1T_h, De2_1T_l, De2_2T_h, De2_2T_l, gt_h, gt_l, Ds_dd, s_dd)
                Rtot_h = np.zeros((Ns, Nsp3))
                Rtot_h[:, 0] = Gzh[:Ns, 0]; Rtot_h[:, 1:Nz] = Rinh[:, 1:Nz]
                Rtot_h[:, Nz] = dd_sub(*dd_mul(L1h_v[:Ns], L1l_v[:Ns], Gzh[:Ns, Nz], Gzl[:Ns, Nz]), Pmeh[:Ns, 0], Pmel[:Ns, 0])[0]
                Rtot_h[:, idx_m0:idx_if] = Rmidh[:, 1:Neta1]
                Rtot_h[:, idx_if] = dd_sub(*dd_mul(L2_b[0], L2_b[1], Pmeh[:Ns, Neta1], Pmel[:Ns, Neta1]), *dd_mul(L1h_v[:Ns], L1l_v[:Ns], Pfeh[:Ns, 0], Pfel[:Ns, 0]))[0]
                Rtot_h[:, idx_f0:] = Rfarh[:, 1:Neta2]
                if float(np.max(np.abs(Rtot_h))) < 1e-23: break
                dsol = solve_f3(-Rtot_h * inv_s3, 1e-12, 80)
                Gh[:Ns, :], Gl[:Ns, :] = dd_add(Gh[:Ns, :], Gl[:Ns, :], dsol[:, :Nz+1], np.zeros((Ns, Nz+1)))
                Pmh[:Ns, 1:Neta1], Pml[:Ns, 1:Neta1] = dd_add(Pmh[:Ns, 1:Neta1], Pml[:Ns, 1:Neta1], dsol[:, idx_m0:idx_if], np.zeros((Ns, Neta1-1)))
                Pfh[:Ns, 0], Pfl[:Ns, 0] = dd_add(Pfh[:Ns, 0], Pfl[:Ns, 0], dsol[:, idx_if], np.zeros(Ns))
                Pfh[:Ns, 1:Neta2], Pfl[:Ns, 1:Neta2] = dd_add(Pfh[:Ns, 1:Neta2], Pfl[:Ns, 1:Neta2], dsol[:, idx_f0:], np.zeros((Ns, Neta2-1)))
            Pmh[:Ns, 0], Pml[:Ns, 0] = dd_mul(s_dd[0][:Ns], s_dd[1][:Ns], Gh[:Ns, Nz], Gl[:Ns, Nz])
            Pmh[:Ns, Neta1], Pml[:Ns, Neta1] = Pfh[:Ns, 0], Pfl[:Ns, 0]

            with localcontext() as ctx:
                ctx.prec = 80; L1_0b = dec_ball_safe(Xmid_dec - ((pa+pb)/2)*Z_dec); L1_1b = dec_ball_safe(-((pb-pa)/2)*Z_dec)
                L1_0oZ = dec_ball_safe((Xmid_dec - ((pa+pb)/2)*Z_dec) / Z_dec); L1_1oZ = dec_ball_safe(-((pb-pa)/2))
                L1_0oL2 = dec_ball_safe((Xmid_dec - ((pa+pb)/2)*Z_dec) / L2_dec); L1_1oL2 = dec_ball_safe(-((pb-pa)/2)*Z_dec / L2_dec)
                ctx.rounding = ROUND_CEILING
                mid_wt_ub = dec_to_f64_ub(2 * (pb - pa) / (Xmid_dec - pb * Z_dec))
                far_wt_ub = dec_to_f64_ub(2 * (pb - pa) / L2_dec)
            tmph, tmpl = dd_matmul_2d(V2Cs_dd[0], V2Cs_dd[1], Gh, Gl); g_ball = project_fp_in_bc_2d(ball_exact(*dd_matmul_2d(tmph, tmpl, V2Cz_dd[0].T, V2Cz_dd[1].T)), g_cur_ball)
            tmph, tmpl = dd_matmul_2d(V2Cs_dd[0], V2Cs_dd[1], Pfh, Pfl); pfar_ball = project_fp_far_bc_2d(ball_exact(*dd_matmul_2d(tmph, tmpl, V2Ce2_dd[0].T, V2Ce2_dd[1].T)), pfar_cur_ball)
            tmph, tmpl = dd_matmul_2d(V2Cs_dd[0], V2Cs_dd[1], Pmh, Pml); pm_pad = ball_cheb_pad(ball_exact(*dd_matmul_2d(tmph, tmpl, V2Ce1_dd[0].T, V2Ce1_dd[1].T)), (Ns + 2, Neta1 + 1))
            g_at_Z = ball_cheb_eval_end(g_ball, +1, axis=1); gu_at_Z = ball_cheb_eval_end(ball_cheb_diff_1d(g_ball, ball_exact(1.0), axis=1), +1, axis=1)
            pf_at_0 = ball_cheb_pad(ball_cheb_eval_end(pfar_ball, -1, axis=1), (Ns + 2,))
            pfu_at_0 = ball_cheb_eval_end(ball_cheb_diff_1d(pfar_ball, ball_exact(1.0), axis=1), -1, axis=1)
            pmid_ball = project_fp_mid_bc_2d(pm_pad, pmid_cur_ball,
                                             ball_cheb_mul_linear(g_at_Z, mid_s_b, hlf_s_b, axis=0),
                                             ball_cheb_mul_linear(gu_at_Z, L1_0oZ, L1_1oZ, axis=0),
                                             pf_at_0,
                                             ball_cheb_mul_linear(pfu_at_0, L1_0oL2, L1_1oL2, axis=0))
            g_cur_ball = ball_cheb_eval_end(g_ball, -1, axis=0); pmid_cur_ball = ball_cheb_eval_end(pmid_ball, -1, axis=0); pfar_cur_ball = ball_cheb_eval_end(pfar_ball, -1, axis=0)
            g_cur_dd = eval_cheb_1d_ball_at_nodes(g_cur_ball, y_z_dec); pmid_cur_dd = eval_cheb_1d_ball_at_nodes(pmid_cur_ball, y_e1_dec); pfar_cur_dd = eval_cheb_1d_ball_at_nodes(pfar_cur_ball, y_e2_dec)

            rin_ub = _inner_fp_res(g_ball, p_info, sc_s_b, mid_s_b, hlf_s_b)
            rmid_ub = _var_outer_fp_res(pmid_ball, L1_0b, L1_1b, p_info["gt_ball"], sc_s_b, mid_s_b, hlf_s_b)
            rfar_ub = _const_outer_fp_res(pfar_ball, L2_b, L2sq_b, p_info["gt_ball"], sc_s_b, mid_s_b, hlf_s_b)
            rout_ub = max(rmid_ub, rfar_ub)
            dL1_p = up_add(up_mul(up_mul(dec_to_f64_ub(Z_dec), ds2_ub), rin_ub),
                           up_add(up_mul(mid_wt_ub, rmid_ub), up_mul(far_wt_ub, rfar_ub)))
            eps_L1_cur = up_add(eps_L1_cur, dL1_p)

            if p_idx == SPLIT2_IDX:
                with localcontext() as ctx:
                    ctx.prec = 80; x0_sp2 = pa * Z_dec; L1_sp2 = Xmid_dec - x0_sp2
                    u_a_sp2 = 2 * (Xa_dec - x0_sp2) / L1_sp2 - 1; La_sp2 = Xa_dec - x0_sp2
                pa_full = ball_cheb_restrict(pmid_cur_ball, Decimal(-1), u_a_sp2, axis=0)
                pb_full = ball_cheb_restrict(pmid_cur_ball, u_a_sp2, Decimal(1), axis=0)
                pb_tr = ball_exact(pb_full[0][:NetaB+1], pb_full[1][:NetaB+1])
                v_bc = ball_cheb_eval_end(pfar_cur_ball, -1, axis=0)
                du_bc = ball_mul(dec_ball_safe(Lb_dec / L2_dec), ball_cheb_eval_end(ball_cheb_diff_1d(pfar_cur_ball, ball_exact(1.0), axis=0), -1, axis=0))
                pb_cur_ball = project_1d_2bc_right_match(pb_tr, v_bc, du_bc)
                pa_tr = ball_exact(pa_full[0][:NetaA+1], pa_full[1][:NetaA+1])
                v_m1 = ball_mul(dec_ball_safe(pa), ball_cheb_eval_end(g_cur_ball, +1, axis=0))
                du_m1 = ball_mul(dec_ball_safe(La_sp2 / Z_dec), ball_cheb_eval_end(ball_cheb_diff_1d(g_cur_ball, ball_exact(1.0), axis=0), +1, axis=0))
                v_ab = ball_cheb_eval_end(pb_cur_ball, -1, axis=0)
                du_ab = ball_mul(dec_ball_safe(La_sp2 / Lb_dec), ball_cheb_eval_end(ball_cheb_diff_1d(pb_cur_ball, ball_exact(1.0), axis=0), -1, axis=0))
                pa_cur_ball = project_1d_4bc(pa_tr, v_m1, du_m1, v_ab, du_ab)
                j_sp2 = up_add(up_mul(2.0 * dec_to_f64_ub(La_sp2), ball_cheb_l1_norm(ball_cheb_sub(pa_full, pa_cur_ball))),
                               up_mul(2.0 * dec_to_f64_ub(Lb_dec), ball_cheb_l1_norm(ball_cheb_sub(pb_full, pb_cur_ball))))
                eps_L1_cur = up_add(eps_L1_cur, j_sp2)
                pa_cur_dd = eval_cheb_1d_ball_at_nodes(pa_cur_ball, y_ea_dec)
                pb_cur_dd = eval_cheb_1d_ball_at_nodes(pb_cur_ball, y_eb_dec)
                if verbose:
                    print(f"    [Split2 s={pa}] 2-outer -> 3-outer exact splice jump = {j_sp2:.2e}", flush=True)
        else:
            # 3-panel outer domain: [s*Z, Xa] U [Xa, Xmid] U [Xmid, Xmax]
            idx_a0 = Nz + 1; idx_ab = Nz + NetaA
            idx_b0 = idx_ab + 1; idx_bc = idx_ab + NetaB
            idx_c0 = idx_bc + 1
            mask_f4 = np.ones(Nsp4, dtype=bool)
            mask_f4[0] = False; mask_f4[Nz] = False; mask_f4[idx_ab] = False; mask_f4[idx_bc] = False
            B_f4 = np.zeros((Ns, Nsp4, Nsp4)); rhs_s4 = np.zeros((Ns, Nsp4)); inv_s4 = np.ones((Ns, Nsp4))
            for i in range(Ns):
                si = s_n[i]; gti = gt[i]; Lai = float(Xa_dec) - si*Zf; ui = Fp[i, :]
                inv_s4[i, 1:Nz] = 1.0 / si; inv_s4[i, idx_a0:idx_ab] = 1.0 / (Lai*Lai)
                inv_s4[i, idx_b0:idx_bc] = 1.0 / (Lb_f*Lb_f); inv_s4[i, idx_c0:] = 1.0 / (L2_f*L2_f)
                Bi = np.zeros((Nsp4, Nsp4))
                Lin_g = -D2z_f + (2.0*gti)*(D1z_f * ui[None, :]) + z_f[:, None] * D1z_f - np.eye(Nz + 1)
                Bi[0, :Nz+1] = D1z_f[0, :]; Bi[1:Nz, :Nz+1] = Lin_g[1:Nz, :] * (1.0 / si)
                Bi[Nz, :Nz+1] = Lai*D1z_f[Nz, :]; Bi[Nz, Nz] -= Dea_1f[0, 0]*si
                Bi[Nz, idx_a0:idx_ab] = -Dea_1f[0, 1:NetaA]; Bi[Nz, idx_ab] = -Dea_1f[0, NetaA]
                La_op = (-si*Dea_2f + (Lai*(2.0*gti + Zf*(1.0 - ea_f)))[:, None] * Dea_1f) * (1.0 / (Lai*Lai))
                Bi[idx_a0:idx_ab, Nz] = La_op[1:NetaA, 0]*si; Bi[idx_a0:idx_ab, idx_a0:idx_ab] = La_op[1:NetaA, 1:NetaA]; Bi[idx_a0:idx_ab, idx_ab] = La_op[1:NetaA, NetaA]
                Bi[idx_ab, Nz] = Lb_f*Dea_1f[NetaA, 0]*si; Bi[idx_ab, idx_a0:idx_ab] = Lb_f*Dea_1f[NetaA, 1:NetaA]
                Bi[idx_ab, idx_ab] = Lb_f*Dea_1f[NetaA, NetaA] - Lai*Deb_1f[0, 0]
                Bi[idx_ab, idx_b0:idx_bc] = -Lai*Deb_1f[0, 1:NetaB]; Bi[idx_ab, idx_bc] = -Lai*Deb_1f[0, NetaB]
                Lb_op = (-si*Deb_2f + (2.0*Lb_f*gti)*Deb_1f) * (1.0 / (Lb_f*Lb_f))
                Bi[idx_b0:idx_bc, idx_ab] = Lb_op[1:NetaB, 0]; Bi[idx_b0:idx_bc, idx_b0:idx_bc] = Lb_op[1:NetaB, 1:NetaB]; Bi[idx_b0:idx_bc, idx_bc] = Lb_op[1:NetaB, NetaB]
                Bi[idx_bc, idx_ab] = L2_f*Deb_1f[NetaB, 0]; Bi[idx_bc, idx_b0:idx_bc] = L2_f*Deb_1f[NetaB, 1:NetaB]
                Bi[idx_bc, idx_bc] = L2_f*Deb_1f[NetaB, NetaB] - Lb_f*De2_1f[0, 0]; Bi[idx_bc, idx_c0:] = -Lb_f*De2_1f[0, 1:Neta2]
                Lc_op = (-si*De2_2f + (2.0*L2_f*gti)*De2_1f) * (1.0 / (L2_f*L2_f))
                Bi[idx_c0:, idx_bc] = Lc_op[1:Neta2, 0]; Bi[idx_c0:, idx_c0:] = Lc_op[1:Neta2, 1:Neta2]
                B_f4[i] = Bi
                rhs_s4[i, 1:Nz] = Ds[i, Ns]*g_cur_dd[0][1:Nz]
                rhs_s4[i, idx_a0:idx_ab] = Ds[i, Ns]*pa_cur_dd[0][1:NetaA]
                rhs_s4[i, idx_b0:idx_bc] = Ds[i, Ns]*pb_cur_dd[0][1:NetaB]
                rhs_s4[i, idx_c0:] = Ds[i, Ns]*pfar_cur_dd[0][1:Neta2]
            solve_f4 = _make_fp_solver(-Ds[:Ns, :Ns], B_f4, mask_f4, Nsp4)
            sol_f = solve_f4(rhs_s4, 1e-13, 64)
            Gh = np.zeros((Ns + 1, Nz + 1)); Gl = np.zeros((Ns + 1, Nz + 1))
            Pah = np.zeros((Ns + 1, NetaA + 1)); Pal = np.zeros((Ns + 1, NetaA + 1))
            Pbh = np.zeros((Ns + 1, NetaB + 1)); Pbl = np.zeros((Ns + 1, NetaB + 1))
            Pfh = np.zeros((Ns + 1, Neta2 + 1)); Pfl = np.zeros((Ns + 1, Neta2 + 1))
            Gh[Ns, :], Gl[Ns, :] = g_cur_dd[0], g_cur_dd[1]; Pah[Ns, :], Pal[Ns, :] = pa_cur_dd[0], pa_cur_dd[1]
            Pbh[Ns, :], Pbl[Ns, :] = pb_cur_dd[0], pb_cur_dd[1]; Pfh[Ns, :], Pfl[Ns, :] = pfar_cur_dd[0], pfar_cur_dd[1]
            Gh[:Ns, :] = sol_f[:, :Nz+1]; Pah[:Ns, 1:NetaA] = sol_f[:, idx_a0:idx_ab]
            Pah[:Ns, NetaA] = sol_f[:, idx_ab]; Pbh[:Ns, 0] = sol_f[:, idx_ab]; Pbh[:Ns, 1:NetaB] = sol_f[:, idx_b0:idx_bc]
            Pbh[:Ns, NetaB] = sol_f[:, idx_bc]; Pfh[:Ns, 0] = sol_f[:, idx_bc]; Pfh[:Ns, 1:Neta2] = sol_f[:, idx_c0:]
            Lah_v, Lal_v = dd_sub(Xa_b[0], Xa_b[1], *dd_mul(s_dd[0], s_dd[1], Z_b[0], Z_b[1]))
            Lasqh_v, Lasql_v = dd_mul(Lah_v, Lal_v, Lah_v, Lal_v)
            for _ in range(3):
                Pah[:Ns, 0], Pal[:Ns, 0] = dd_mul(s_dd[0][:Ns], s_dd[1][:Ns], Gh[:Ns, Nz], Gl[:Ns, Nz])
                Pah[:Ns, NetaA], Pal[:Ns, NetaA] = Pbh[:Ns, 0], Pbl[:Ns, 0]
                Pbh[:Ns, NetaB], Pbl[:Ns, NetaB] = Pfh[:Ns, 0], Pfl[:Ns, 0]
                Gzh, Gzl, Rinh = _dd_inner_res(Gh, Gl, Fph, Fpl, gt_h, gt_l, Ds_dd, s_dd)
                Paeh, Pael, Rah = _dd_var_outer_res(Pah, Pal, Lah_v, Lal_v, Lasqh_v, Lasql_v, Z_1mea_h, Z_1mea_l, Dea_1T_h, Dea_1T_l, Dea_2T_h, Dea_2T_l, gt_h, gt_l, Ds_dd, s_dd)
                Pbeh, Pbel, Rbh = _dd_const_outer_res(Pbh, Pbl, Lb_b, Lbsq_b, Deb_1T_h, Deb_1T_l, Deb_2T_h, Deb_2T_l, gt_h, gt_l, Ds_dd, s_dd)
                Pfeh, Pfel, Rfarh = _dd_const_outer_res(Pfh, Pfl, L2_b, L2sq_b, De2_1T_h, De2_1T_l, De2_2T_h, De2_2T_l, gt_h, gt_l, Ds_dd, s_dd)
                Rtot_h = np.zeros((Ns, Nsp4))
                Rtot_h[:, 0] = Gzh[:Ns, 0]; Rtot_h[:, 1:Nz] = Rinh[:, 1:Nz]
                Rtot_h[:, Nz] = dd_sub(*dd_mul(Lah_v[:Ns], Lal_v[:Ns], Gzh[:Ns, Nz], Gzl[:Ns, Nz]), Paeh[:Ns, 0], Pael[:Ns, 0])[0]
                Rtot_h[:, idx_a0:idx_ab] = Rah[:, 1:NetaA]
                Rtot_h[:, idx_ab] = dd_sub(*dd_mul(Lb_b[0], Lb_b[1], Paeh[:Ns, NetaA], Pael[:Ns, NetaA]), *dd_mul(Lah_v[:Ns], Lal_v[:Ns], Pbeh[:Ns, 0], Pbel[:Ns, 0]))[0]
                Rtot_h[:, idx_b0:idx_bc] = Rbh[:, 1:NetaB]
                Rtot_h[:, idx_bc] = dd_sub(*dd_mul(L2_b[0], L2_b[1], Pbeh[:Ns, NetaB], Pbel[:Ns, NetaB]), *dd_mul(Lb_b[0], Lb_b[1], Pfeh[:Ns, 0], Pfel[:Ns, 0]))[0]
                Rtot_h[:, idx_c0:] = Rfarh[:, 1:Neta2]
                if float(np.max(np.abs(Rtot_h))) < 1e-24: break
                dsol = solve_f4(-Rtot_h * inv_s4, 1e-12, 64)
                Gh[:Ns, :], Gl[:Ns, :] = dd_add(Gh[:Ns, :], Gl[:Ns, :], dsol[:, :Nz+1], np.zeros((Ns, Nz+1)))
                Pah[:Ns, 1:NetaA], Pal[:Ns, 1:NetaA] = dd_add(Pah[:Ns, 1:NetaA], Pal[:Ns, 1:NetaA], dsol[:, idx_a0:idx_ab], np.zeros((Ns, NetaA-1)))
                Pbh[:Ns, 0], Pbl[:Ns, 0] = dd_add(Pbh[:Ns, 0], Pbl[:Ns, 0], dsol[:, idx_ab], np.zeros(Ns))
                Pbh[:Ns, 1:NetaB], Pbl[:Ns, 1:NetaB] = dd_add(Pbh[:Ns, 1:NetaB], Pbl[:Ns, 1:NetaB], dsol[:, idx_b0:idx_bc], np.zeros((Ns, NetaB-1)))
                Pfh[:Ns, 0], Pfl[:Ns, 0] = dd_add(Pfh[:Ns, 0], Pfl[:Ns, 0], dsol[:, idx_bc], np.zeros(Ns))
                Pfh[:Ns, 1:Neta2], Pfl[:Ns, 1:Neta2] = dd_add(Pfh[:Ns, 1:Neta2], Pfl[:Ns, 1:Neta2], dsol[:, idx_c0:], np.zeros((Ns, Neta2-1)))
            Pah[:Ns, 0], Pal[:Ns, 0] = dd_mul(s_dd[0][:Ns], s_dd[1][:Ns], Gh[:Ns, Nz], Gl[:Ns, Nz])
            Pah[:Ns, NetaA], Pal[:Ns, NetaA] = Pbh[:Ns, 0], Pbl[:Ns, 0]
            Pbh[:Ns, NetaB], Pbl[:Ns, NetaB] = Pfh[:Ns, 0], Pfl[:Ns, 0]

            with localcontext() as ctx:
                ctx.prec = 80; La_0b = dec_ball_safe(Xa_dec - ((pa+pb)/2)*Z_dec); La_1b = dec_ball_safe(-((pb-pa)/2)*Z_dec)
                La_0oZ = dec_ball_safe((Xa_dec - ((pa+pb)/2)*Z_dec) / Z_dec); La_1oZ = dec_ball_safe(-((pb-pa)/2))
                La_0oLb = dec_ball_safe((Xa_dec - ((pa+pb)/2)*Z_dec) / Lb_dec); La_1oLb = dec_ball_safe(-((pb-pa)/2)*Z_dec / Lb_dec)
                Lb_oL2 = dec_ball_safe(Lb_dec / L2_dec)
                ctx.rounding = ROUND_CEILING
                a_wt_ub = dec_to_f64_ub(2 * (pb - pa) / (Xa_dec - pb * Z_dec))
                b_wt_ub = dec_to_f64_ub(2 * (pb - pa) / Lb_dec)
                far_wt_ub = dec_to_f64_ub(2 * (pb - pa) / L2_dec)
            tmph, tmpl = dd_matmul_2d(V2Cs_dd[0], V2Cs_dd[1], Gh, Gl); g_ball = project_fp_in_bc_2d(ball_exact(*dd_matmul_2d(tmph, tmpl, V2Cz_dd[0].T, V2Cz_dd[1].T)), g_cur_ball)
            tmph, tmpl = dd_matmul_2d(V2Cs_dd[0], V2Cs_dd[1], Pfh, Pfl); pfar_ball = project_fp_far_bc_2d(ball_exact(*dd_matmul_2d(tmph, tmpl, V2Ce2_dd[0].T, V2Ce2_dd[1].T)), pfar_cur_ball)
            pf_at_0_b = ball_cheb_eval_end(pfar_ball, -1, axis=1)
            pfu_at_0_b = ball_cheb_eval_end(ball_cheb_diff_1d(pfar_ball, ball_exact(1.0), axis=1), -1, axis=1)
            tmph, tmpl = dd_matmul_2d(V2Cs_dd[0], V2Cs_dd[1], Pbh, Pbl)
            pb_ball = project_fp_2bc_right_match(ball_exact(*dd_matmul_2d(tmph, tmpl, V2Ceb_dd[0].T, V2Ceb_dd[1].T)), pb_cur_ball,
                                                 pf_at_0_b, ball_mul(Lb_oL2, pfu_at_0_b))
            tmph, tmpl = dd_matmul_2d(V2Cs_dd[0], V2Cs_dd[1], Pah, Pal)
            pa_pad = ball_cheb_pad(ball_exact(*dd_matmul_2d(tmph, tmpl, V2Cea_dd[0].T, V2Cea_dd[1].T)), (Ns + 2, NetaA + 1))
            g_at_Z = ball_cheb_eval_end(g_ball, +1, axis=1); gu_at_Z = ball_cheb_eval_end(ball_cheb_diff_1d(g_ball, ball_exact(1.0), axis=1), +1, axis=1)
            pb_at_0 = ball_cheb_pad(ball_cheb_eval_end(pb_ball, -1, axis=1), (Ns + 2,))
            pbu_at_0 = ball_cheb_eval_end(ball_cheb_diff_1d(pb_ball, ball_exact(1.0), axis=1), -1, axis=1)
            pa_ball = project_fp_mid_bc_2d(pa_pad, pa_cur_ball,
                                           ball_cheb_mul_linear(g_at_Z, mid_s_b, hlf_s_b, axis=0),
                                           ball_cheb_mul_linear(gu_at_Z, La_0oZ, La_1oZ, axis=0),
                                           pb_at_0,
                                           ball_cheb_mul_linear(pbu_at_0, La_0oLb, La_1oLb, axis=0))
            g_cur_ball = ball_cheb_eval_end(g_ball, -1, axis=0); pa_cur_ball = ball_cheb_eval_end(pa_ball, -1, axis=0)
            pb_cur_ball = ball_cheb_eval_end(pb_ball, -1, axis=0); pfar_cur_ball = ball_cheb_eval_end(pfar_ball, -1, axis=0)
            g_cur_dd = eval_cheb_1d_ball_at_nodes(g_cur_ball, y_z_dec); pa_cur_dd = eval_cheb_1d_ball_at_nodes(pa_cur_ball, y_ea_dec)
            pb_cur_dd = eval_cheb_1d_ball_at_nodes(pb_cur_ball, y_eb_dec); pfar_cur_dd = eval_cheb_1d_ball_at_nodes(pfar_cur_ball, y_e2_dec)

            rin_ub = _inner_fp_res(g_ball, p_info, sc_s_b, mid_s_b, hlf_s_b)
            ra_ub = _var_outer_fp_res(pa_ball, La_0b, La_1b, p_info["gt_ball"], sc_s_b, mid_s_b, hlf_s_b)
            rb_ub = _const_outer_fp_res(pb_ball, Lb_b, Lbsq_b, p_info["gt_ball"], sc_s_b, mid_s_b, hlf_s_b)
            rfar_ub = _const_outer_fp_res(pfar_ball, L2_b, L2sq_b, p_info["gt_ball"], sc_s_b, mid_s_b, hlf_s_b)
            rout_ub = max(ra_ub, rb_ub, rfar_ub)
            dL1_p = up_add(up_mul(up_mul(dec_to_f64_ub(Z_dec), ds2_ub), rin_ub),
                           up_add(up_add(up_mul(a_wt_ub, ra_ub), up_mul(b_wt_ub, rb_ub)), up_mul(far_wt_ub, rfar_ub)))
            eps_L1_cur = up_add(eps_L1_cur, dL1_p)

        one_m_u2 = ball_cheb_sub((np.array([[1.0]]), np.array([[0.0]]), np.array([[0.0]])), p_info["u2_ball"])
        Qp_ball = ball_cheb_sub((np.array([1.0]), np.array([0.0]), np.array([0.0])),
                                ball_pow2_scale(ball_cheb_inner_axis1(g_ball, one_m_u2, hlf_z_b), 1))
        eps_L1_tot_p2 = up_add(eps_L1_cur, p_info["eps_L1_drift"])
        check(p_info["eps_U_top"] < 1e-4 and eps_L1_tot_p2 < 1e-4, "R2 error cap exceeded")
        r2_hmt_cert[p_idx] = {
            "pa": pa, "pb": pb, "Qp_ball": Qp_ball, "gt_ball": p_info["gt_ball"],
            "rin_ub": rin_ub, "rout_ub": rout_ub, "dL1": dL1_p, "eps_L1_bot": eps_L1_tot_p2,
            "eps_h": up_add(up_mul(1.001, eps_L1_tot_p2), p_info["u2_err"]),
        }

    eps_L1_t0 = up_add(eps_L1_cur, eps_L1_drift_t0)
    if verbose:
        print(f"[Step 3] R2 FP CERTIFIED! eps_L1_tot(t0)={eps_L1_t0:.2e} (res={eps_L1_cur:.2e}, drift={eps_L1_drift_t0:.2e}), max(Rin)={max(x['rin_ub'] for x in r2_hmt_cert):.2e}, max(Rout)={max(x['rout_ub'] for x in r2_hmt_cert):.2e} ({time.perf_counter()-t3:.1f}s)", flush=True)

    # STEP 4: Region 3 Eigenmodes, Exact L0_exact vs L0_approx, [Z, inf) Tails, & Barriers
    t4 = time.perf_counter()
    u0_nodes = eval_cheb_1d_ball_at_nodes(u0_ball, y_z_dec); u0p_nodes = eval_cheb_1d_ball_at_nodes(u0p_ball, y_z_dec)
    a_f = 2.0*c0f*u0_nodes[0] + z_f; b_f = 2.0*c0f*u0p_nodes[0]; L0_f = -D2z_f + np.diag(a_f) @ D1z_f + np.diag(b_f)
    a_dd = dd_add(*dd_mul(2.0*c0_dd[0], 2.0*c0_dd[1], u0_nodes[0], u0_nodes[1]), z_dd[0], z_dd[1])
    b_dd = dd_mul(2.0*c0_dd[0], 2.0*c0_dd[1], u0p_nodes[0], u0p_nodes[1])
    wZ_dec = Z_dec + 2 * c0_dec; wZ_f = float(wZ_dec)

    def solve_eig_dd(mode_idx, lam_init, n_tail_terms):
        lam = lam_init
        for _ in range(10):
            A_ev = L0_f.copy(); A_ev[0, :] = D1z_f[0, :]
            gt = wZ_f**lam - 0.5*lam*(lam-1.0)*(wZ_f**(lam-2.0)); gp = lam*(wZ_f**(lam-1.0)) - 0.5*lam*(lam-1.0)*(lam-2.0)*(wZ_f**(lam-3.0))
            if n_tail_terms == 3:
                gt += 0.125*lam*(lam-1.0)*(lam-2.0)*(lam-3.0)*(wZ_f**(lam-4.0)); gp += 0.125*lam*(lam-1.0)*(lam-2.0)*(lam-3.0)*(lam-4.0)*(wZ_f**(lam-5.0))
            A_ev[-1, :] = D1z_f[-1, :]; A_ev[-1, -1] -= gp / gt
            M_bc = np.array([[A_ev[0, 0], A_ev[0, -1]], [A_ev[-1, 0], A_ev[-1, -1]]])
            C_bc = -np.linalg.solve(M_bc, np.vstack([A_ev[0, 1:Nz], A_ev[-1, 1:Nz]]))
            evals, evecs = np.linalg.eig(A_ev[1:Nz, 1:Nz] + A_ev[1:Nz, [0, Nz]] @ C_bc)
            mask = np.abs(evals.imag) < 1e-7; order = np.argsort(evals[mask].real); lam = float(evals[mask][order[mode_idx]].real)
            gv = np.zeros(Nz + 1); gv[1:Nz] = evecs[:, mask][:, order[mode_idx]].real; gv[[0, Nz]] = C_bc @ gv[1:Nz]
            if gv[-1] < 0: gv = -gv
            gv *= gt / gv[-1]
        lam_dec = Decimal(f"{lam:.17e}"); gh, gl = gv.copy(), np.zeros_like(gv)
        def tv_d(ld):
            with localcontext() as ctx:
                ctx.prec = 80; w0 = dec_pow(wZ_dec, ld); wm1 = w0/wZ_dec; wm2 = wm1/wZ_dec; wm3 = wm2/wZ_dec
                gt_d = w0 - Decimal("0.5")*ld*(ld-1)*wm2; gp_d = ld*wm1 - Decimal("0.5")*ld*(ld-1)*(ld-2)*wm3
                if n_tail_terms == 3:
                    wm4 = wm3/wZ_dec; wm5 = wm4/wZ_dec
                    gt_d += Decimal("0.125")*ld*(ld-1)*(ld-2)*(ld-3)*wm4; gp_d += Decimal("0.125")*ld*(ld-1)*(ld-2)*(ld-3)*(ld-4)*wm5
                return gt_d, gp_d
        for _ in range(5):
            gt_d, gp_d = tv_d(lam_dec); lam_dd = dd_from_decimal(lam_dec)[:2]; gt_dd = dd_from_decimal(gt_d)[:2]; gp_dd = dd_from_decimal(gp_d)[:2]
            g1h, g1l = dd_matvec(D1z_dd[0], D1z_dd[1], gh, gl); g2h, g2l = dd_matvec(D2z_dd[0], D2z_dd[1], gh, gl)
            Lgh, Lgl = dd_add(*dd_add(-g2h, -g2l, *dd_mul(a_dd[0], a_dd[1], g1h, g1l)), *dd_mul(b_dd[0], b_dd[1], gh, gl))
            rh, _ = dd_sub(Lgh, Lgl, *dd_mul(lam_dd[0], lam_dd[1], gh, gl))
            Rv = np.zeros(Nz + 2); Rv[0] = g1h[0]; Rv[1:Nz] = rh[1:Nz]; Rv[Nz] = dd_sub(gh[-1], gl[-1], gt_dd[0], gt_dd[1])[0]; Rv[Nz+1] = dd_sub(g1h[-1], g1l[-1], gp_dd[0], gp_dd[1])[0]
            if np.max(np.abs(Rv)) < 1e-26: break
            gt2, gp2 = tv_d(lam_dec + Decimal("1e-7"))
            J_ev = np.zeros((Nz + 2, Nz + 2)); J_ev[0, :Nz+1] = D1z_f[0, :]; J_ev[1:Nz, :Nz+1] = L0_f[1:Nz, :] - float(lam_dec)*np.eye(Nz + 1)[1:Nz, :]; J_ev[1:Nz, Nz+1] = -gh[1:Nz]
            J_ev[Nz, Nz] = 1.0; J_ev[Nz, Nz+1] = -float((gt2 - gt_d)/Decimal("1e-7"))
            J_ev[Nz+1, :Nz+1] = D1z_f[-1, :]; J_ev[Nz+1, Nz+1] = -float((gp2 - gp_d)/Decimal("1e-7"))
            st = np.linalg.solve(J_ev, -Rv); gh, gl = dd_add(gh, gl, st[:Nz+1], np.zeros(Nz + 1))
            with localcontext() as ctx: ctx.prec = 80; lam_dec += Decimal(f"{st[Nz+1]:.17e}")
        return lam_dec, (gh, gl)

    lam0_sup_ex, _ = solve_eig_dd(0, 1.0, 2); lam0_sub_ex, _ = solve_eig_dd(0, 1.0, 3); lam1_ex, g1_dd = solve_eig_dd(1, 3.66462, 2)
    with localcontext() as ctx:
        ctx.prec = 80; d_off = (lam0_sup_ex - Decimal(1)) / Decimal(5)
        lam0_lo = lam0_sup_ex - d_off; lam0_hi = lam0_sub_ex + d_off
        check(lam0_lo > Decimal(1) and lam0_hi < Decimal(2) and Decimal(3) < lam1_ex < Decimal(4), "Eigenvalue brackets invalid")

    def solve_fredholm_dd(lam_dec, n_tail_terms):
        with localcontext() as ctx:
            ctx.prec = 80; w0 = dec_pow(wZ_dec, lam_dec); wm1 = w0/wZ_dec; wm2 = wm1/wZ_dec; wm3 = wm2/wZ_dec
            gt_d = w0 - Decimal("0.5")*lam_dec*(lam_dec-1)*wm2; gp_d = lam_dec*wm1 - Decimal("0.5")*lam_dec*(lam_dec-1)*(lam_dec-2)*wm3
            if n_tail_terms == 3:
                wm4 = wm3/wZ_dec; wm5 = wm4/wZ_dec
                gt_d += Decimal("0.125")*lam_dec*(lam_dec-1)*(lam_dec-2)*(lam_dec-3)*wm4; gp_d += Decimal("0.125")*lam_dec*(lam_dec-1)*(lam_dec-2)*(lam_dec-3)*(lam_dec-4)*wm5
            gZ_b = dec_ball_safe(gt_d); gpZ_u_b = dec_ball_safe(gp_d * (Z_dec / 2))
        lam_dd = dd_from_decimal(lam_dec)[:2]; gt_dd = dd_from_decimal(gt_d)[:2]; gp_dd = dd_from_decimal(gp_d)[:2]
        M = np.zeros((Nz + 2, Nz + 2)); M[0, :Nz+1] = D1z_f[0, :]; M[1:Nz, :Nz+1] = L0_f[1:Nz, :] - float(lam_dec)*np.eye(Nz + 1)[1:Nz, :]
        M[1:Nz, Nz+1] = -1.0; M[Nz, Nz] = 1.0; M[Nz+1, :Nz+1] = D1z_f[-1, :]
        rhs = np.zeros(Nz + 2); rhs[Nz] = float(gt_d); rhs[Nz+1] = float(gp_d)
        sol = np.linalg.solve(M, rhs); gh, gl = sol[:Nz+1].copy(), np.zeros(Nz + 1); ah, al = float(sol[Nz+1]), 0.0
        for _ in range(2):
            g1h, g1l = dd_matvec(D1z_dd[0], D1z_dd[1], gh, gl); g2h, g2l = dd_matvec(D2z_dd[0], D2z_dd[1], gh, gl)
            Lgh, Lgl = dd_add(*dd_add(-g2h, -g2l, *dd_mul(a_dd[0], a_dd[1], g1h, g1l)), *dd_mul(b_dd[0], b_dd[1], gh, gl))
            rh, _ = dd_sub(*dd_sub(Lgh, Lgl, *dd_mul(lam_dd[0], lam_dd[1], gh, gl)), ah, al)
            Rv = np.zeros(Nz + 2); Rv[0] = g1h[0]; Rv[1:Nz] = rh[1:Nz]; Rv[Nz] = dd_sub(gh[-1], gl[-1], gt_dd[0], gt_dd[1])[0]; Rv[Nz+1] = dd_sub(g1h[-1], g1l[-1], gp_dd[0], gp_dd[1])[0]
            if np.max(np.abs(Rv)) < 1e-26: break
            st = np.linalg.solve(M, -Rv); gh, gl = dd_add(gh, gl, st[:Nz+1], np.zeros(Nz + 1)); ah, al = dd_add(ah, al, float(st[Nz+1]), 0.0)
        return project_eig_bc_1d(ball_exact(*dd_matvec(V2Cz_dd[0], V2Cz_dd[1], gh, gl)), gZ_b, gpZ_u_b)

    g0_sup_b = solve_fredholm_dd(lam0_lo, 2); g0_sub_b = solve_fredholm_dd(lam0_hi, 3)
    with localcontext() as ctx:
        ctx.prec = 80; w0 = dec_pow(wZ_dec, lam1_ex); wm1 = w0/wZ_dec; wm2 = wm1/wZ_dec; wm3 = wm2/wZ_dec
        g1Z_b = dec_ball_safe(w0 - Decimal("0.5")*lam1_ex*(lam1_ex-1)*wm2)
        g1pZ_u_b = dec_ball_safe((lam1_ex*wm1 - Decimal("0.5")*lam1_ex*(lam1_ex-1)*(lam1_ex-2)*wm3) * (Z_dec / 2))
    g1_b = project_eig_bc_1d(ball_exact(*dd_matvec(V2Cz_dd[0], V2Cz_dd[1], g1_dd[0], g1_dd[1])), g1Z_b, g1pZ_u_b)

    two_c0_u0_pz = ball_cheb_add(ball_pow2_scale(ball_mul(gam_info["c0_ball"], u0_ball), 1),
                                 (np.array([mid_z_b[0], hlf_z_b[0]]), np.array([mid_z_b[1], hlf_z_b[1]]), np.array([mid_z_b[2], hlf_z_b[2]])))
    two_c0_u0p = ball_pow2_scale(ball_mul(gam_info["c0_ball"], u0p_ball), 1)
    def L0_m_lam(g_b, ld):
        g1 = ball_cheb_diff_1d(g_b, sc_z_b, axis=0); g2 = ball_cheb_diff_1d(g1, sc_z_b, axis=0)
        return ball_cheb_sub(ball_cheb_add(ball_cheb_add(ball_neg(g2), ball_cheb_mul_1d(two_c0_u0_pz, g1)), ball_cheb_mul_1d(two_c0_u0p, g_b)), ball_mul(dec_ball_safe(ld), g_b))

    g0_sup_min, _ = ball_cheb_minmax_1d(g0_sup_b, n_sub=16, certify_sign=+1); check(g0_sup_min > 0, "g0_sup_min <= 0")
    g0_sub_min, _ = ball_cheb_minmax_1d(g0_sub_b, n_sub=16, certify_sign=+1); check(g0_sub_min > 0, "g0_sub_min <= 0")
    res_sup_min, _ = ball_cheb_minmax_1d(L0_m_lam(g0_sup_b, lam0_lo), n_sub=32, certify_sign=+1); check(res_sup_min > 0, "res_sup_min <= 0")
    _, res_sub_max = ball_cheb_minmax_1d(L0_m_lam(g0_sub_b, lam0_hi), n_sub=32, certify_sign=-1); check(res_sub_max < 0, "res_sub_max >= 0")
    r1_eig_ub = ball_cheb_l1_norm(L0_m_lam(g1_b, lam1_ex))

    # Rigorous L0_exact vs L0_approx perturbation bound on [0, Z]!
    # |u0_ex - u0_bar| <= eps_U0_only, |ft0_ex - ft0_bar| <= r0_ub,
    # |u0p_ex - u0p_bar| <= r0_ub + (2*c0 + Z)*eps_U0_only + r0_ub
    u0_max_ub = ball_cheb_l1_norm(u0_ball)
    u0p_err_ub = up_add(up_add(ef0_ub, r0_ub), up_mul(up_add(up_mul(dec_to_f64_ub(c0_dec), up_add(1.0, u0_max_ub)), dec_to_f64_ub(Z_dec)), eps_U0_only))
    two_c0_ub = dec_to_f64_ub(2 * c0_dec)
    def L0_diff_ub(g_b):
        g_norm = ball_cheb_l1_norm(g_b)
        gp_norm = ball_cheb_l1_norm(ball_cheb_diff_1d(g_b, sc_z_b, axis=0))
        return up_mul(two_c0_ub, up_add(up_mul(eps_U0_only, gp_norm), up_mul(u0p_err_ub, g_norm)))
    diff_sup = L0_diff_ub(g0_sup_b); diff_sub = L0_diff_ub(g0_sub_b); diff_g1 = L0_diff_ub(g1_b)
    with localcontext() as ctx:
        ctx.prec = 80; ctx.rounding = ROUND_FLOOR
        res_sup_exact_min = res_sup_min - Decimal(diff_sup)
        ctx.rounding = ROUND_CEILING
        res_sub_exact_max = res_sub_max + Decimal(diff_sub)
    check(res_sup_exact_min > 0, f"L0_exact sup failed: {res_sup_exact_min}")
    check(res_sub_exact_max < 0, f"L0_exact sub failed: {res_sub_exact_max}")
    r1_eig_exact_ub = up_add(r1_eig_ub, diff_g1)

    # Hardened outward-rounded adjoint supersolution constants (K0, max_phi0, int_mu_lo, [Z,inf) tails!)
    with localcontext() as ctx:
        ctx.prec = 80
        mu1_lo, _ = dec_exp_iv(-(2*c0_dec + Decimal("0.5")))
        h_r = Decimal(2) / Decimal(20)
        int_mu_lo = Decimal(0)
        for k in range(1, 21):
            ek_lo, _ = dec_exp_iv(-(2*c0_dec*(k*h_r) + (k*h_r)**2/2))
            ctx.rounding = ROUND_FLOOR
            int_mu_lo += h_r * ek_lo
        max_phi0_ub = Decimal(0)
        for j in range(32):
            za = Z_dec * Decimal(j) / Decimal(32); zb = Z_dec * Decimal(j + 1) / Decimal(32)
            _, ghi_j = ball_cheb_enclosure_1d(ball_cheb_restrict(g0_sup_b, 2*za/Z_dec - 1, 2*zb/Z_dec - 1, axis=0))
            _, eza_hi = dec_exp_iv(-za * za / 2)
            ctx.rounding = ROUND_CEILING
            v_j = ghi_j * eza_hi
            if v_j > max_phi0_ub: max_phi0_ub = v_j
        # Also include [Z, inf) max of phi0(z) <= w^lam0_lo * exp(-z^2/2) (decreasing for z >= Z > 3 -> max at Z!)
        _, wZ_lam0_hi = dec_pow_iv(wZ_dec, lam0_lo); _, muZ_hi = dec_exp_iv(-Z_dec * Z_dec / 2)
        ctx.rounding = ROUND_CEILING
        if wZ_lam0_hi * muZ_hi > max_phi0_ub: max_phi0_ub = wZ_lam0_hi * muZ_hi
        K0_ub = max(Decimal(1) / (mu1_lo * g0_sup_min), Decimal(2) / (g0_sup_min * int_mu_lo))
        K0_phi0_ub = dec_to_f64_ub(K0_ub * max_phi0_ub)

        # Certify [Z, inf) asymptotic tail signs for g0_sup, g0_sub, AND g1 (exact u0(z) = 1 - delta_u, delta_u <= muZ_hi / int_mu_lo)!
        check(Decimal(1) < lam0_lo < lam0_hi < Decimal(2) and Decimal(3) < lam1_ex < Decimal(4), "Exponent range check failed")
        duZ_ub = muZ_hi / int_mu_lo
        wZ_l0m4_lo, _ = dec_pow_iv(wZ_dec, lam0_lo - 4); _, wZ_l0m1_hi = dec_pow_iv(wZ_dec, lam0_lo - 1)
        ctx.rounding = ROUND_FLOOR
        asym_sup_Z = Decimal("0.5")*lam0_lo*(lam0_lo-1)*(2-lam0_lo)*(3-lam0_lo)*wZ_l0m4_lo
        ctx.rounding = ROUND_CEILING
        gp_sup_Z_ub = lam0_lo * wZ_l0m1_hi + Decimal("0.5") * lam0_lo * (lam0_lo - 1) * (2 - lam0_lo) * wZ_l0m1_hi / (wZ_dec * wZ_dec)
        pert_sup_Z = 2 * c0_dec * duZ_ub * gp_sup_Z_ub
        check(asym_sup_Z > pert_sup_Z, f"[Z,inf) g0_sup tail failed: {asym_sup_Z} <= {pert_sup_Z}")

        wZ_lh6_lo, _ = dec_pow_iv(wZ_dec, lam0_hi - 6); _, wZ_lh0_hi = dec_pow_iv(wZ_dec, lam0_hi)
        ctx.rounding = ROUND_FLOOR
        asym_sub_Z = Decimal("0.125")*lam0_hi*(lam0_hi-1)*(2-lam0_hi)*(3-lam0_hi)*(4-lam0_hi)*(5-lam0_hi)*wZ_lh6_lo
        ctx.rounding = ROUND_CEILING
        gp_sub_Z_ub = lam0_hi * wZ_lh0_hi / wZ_dec + Decimal("0.5") * lam0_hi * (lam0_hi - 1) * (2 - lam0_hi) * wZ_lh0_hi / (wZ_dec * wZ_dec * wZ_dec)
        pert_sub_Z = 2 * c0_dec * duZ_ub * (wZ_lh0_hi + gp_sub_Z_ub)
        check(asym_sub_Z > pert_sub_Z, f"[Z,inf) g0_sub tail failed: {asym_sub_Z} <= {pert_sub_Z}")

        wZ_l1m4_lo, _ = dec_pow_iv(wZ_dec, lam1_ex - 4); _, wZ_l1m1_hi = dec_pow_iv(wZ_dec, lam1_ex - 1)
        ctx.rounding = ROUND_FLOOR
        asym_g1_Z = Decimal("0.5")*lam1_ex*(lam1_ex-1)*(lam1_ex-2)*(lam1_ex-3)*wZ_l1m4_lo
        ctx.rounding = ROUND_CEILING
        pert_g1_Z = 2 * c0_dec * duZ_ub * lam1_ex * wZ_l1m1_hi
        check(asym_g1_Z > pert_g1_Z, f"[Z,inf) g1 tail failed: {asym_g1_Z} <= {pert_g1_Z}")

    one_m_u02 = ball_cheb_sub((np.array([1.0]), np.array([0.0]), np.array([0.0])), ball_cheb_mul_1d(u0_ball, u0_ball))
    J0_sup_b = ball_pow2_scale(ball_cheb_defint_1d(ball_cheb_mul_1d(g0_sup_b, one_m_u02), hlf_z_b, axis=0), 1)
    J0_sub_b = ball_pow2_scale(ball_cheb_defint_1d(ball_cheb_mul_1d(g0_sub_b, one_m_u02), hlf_z_b, axis=0), 1)
    J1_b = ball_pow2_scale(ball_cheb_defint_1d(ball_cheb_mul_1d(g1_b, one_m_u02), hlf_z_b, axis=0), 1)
    g0_sup_int_ub = ball_abs_ub(ball_cheb_defint_1d(g0_sup_b, hlf_z_b, axis=0))
    g0_sub_int_ub = ball_abs_ub(ball_cheb_defint_1d(g0_sub_b, hlf_z_b, axis=0))
    g1_int_ub = up_mul(dec_to_f64_ub(Z_dec), ball_cheb_l1_norm(g1_b))
    with localcontext() as ctx:
        ctx.prec = 80; _, wZ_lh_hi = dec_pow_iv(wZ_dec, lam0_hi); _, wZ_l1_hi = dec_pow_iv(wZ_dec, lam1_ex)
        ctx.rounding = ROUND_CEILING
        j0_tail_err = dec_to_f64_ub(4 * wZ_lh_hi * muZ_hi / (int_mu_lo * Z_dec * Z_dec))
        j1_tail_err = dec_to_f64_ub(4 * wZ_l1_hi * (1 + Decimal(2) / (Z_dec * Z_dec)) * muZ_hi / (int_mu_lo * Z_dec * Z_dec))
    j0_sup_err = up_add(up_mul(4.0 * eps_U0_only, g0_sup_int_ub), j0_tail_err)
    j0_sub_err = up_add(up_mul(4.0 * eps_U0_only, g0_sub_int_ub), j0_tail_err)
    j1_err = up_add(up_mul(4.0 * eps_U0_only, g1_int_ub), j1_tail_err)
    _, J0_sup_hi = dd_to_decimal_iv(*J0_sup_b); J0_sub_lo, _ = dd_to_decimal_iv(*J0_sub_b); _, J1_hi = dd_to_decimal_iv(*J1_b)
    with localcontext() as ctx:
        ctx.prec = 80; ctx.rounding = ROUND_CEILING; J0_sup_hi += Decimal(j0_sup_err); J1_hi += Decimal(j1_err)
        ctx.rounding = ROUND_FLOOR; J0_sub_lo -= Decimal(j0_sub_err)
    check(J1_hi < 0, f"J1_hi >= 0: {J1_hi}")

    s0_lam0_lo_iv = dec_pow_iv(S0, lam0_lo); s0_lam0_hi_iv = dec_pow_iv(S0, lam0_hi); s0_lam1_iv = dec_pow_iv(S0, lam1_ex)
    s0_lam0_lo = s0_lam0_lo_iv[0]; s0_lam0_hi = s0_lam0_hi_iv[1]; s0_lam1 = s0_lam1_iv[0]
    g0_sup_z = eval_cheb_1d_ball_at_nodes(g0_sup_b, y_z_dec)[0]
    g0_sub_z = eval_cheb_1d_ball_at_nodes(g0_sub_b, y_z_dec)[0]
    g1_z = eval_cheb_1d_ball_at_nodes(g1_b, y_z_dec)[0]
    p_in_z = float(S0) * g_cur_dd[0]
    La_s0_dec = Xa_dec - S0 * Z_dec
    x_a_f = float(S0*Z_dec) + float(La_s0_dec)*ea_f
    x_b_f = float(Xa_dec) + float(Lb_dec)*eb_f
    x_far_f = float(Xmid_dec) + float(L2_dec)*e2_dd[0]
    w_all = np.concatenate([x_a_f, x_b_f, x_far_f]) / float(S0) + 2.0*c0f
    p_all = np.concatenate([pa_cur_dd[0], pb_cur_dd[0], pfar_cur_dd[0]])
    g0_sup_out_f = w_all**float(lam0_lo) - 0.5*float(lam0_lo)*(float(lam0_lo)-1.0)*(w_all**(float(lam0_lo)-2.0))
    g0_sub_out_f = w_all**float(lam0_hi) - 0.5*float(lam0_hi)*(float(lam0_hi)-1.0)*(w_all**(float(lam0_hi)-2.0)) + 0.125*float(lam0_hi)*(float(lam0_hi)-1.0)*(float(lam0_hi)-2.0)*(float(lam0_hi)-3.0)*(w_all**(float(lam0_hi)-4.0))
    g1_out_f = w_all**float(lam1_ex) - 0.5*float(lam1_ex)*(float(lam1_ex)-1.0)*(w_all**(float(lam1_ex)-2.0))

    A_hi_f = max(float(np.max(p_in_z / (float(s0_lam0_lo)*g0_sup_z))), float(np.max(p_all / (float(s0_lam0_lo)*g0_sup_out_f)))) * (1.0 + 1e-9)
    best_Alo = -1e9; best_B = 0.5
    for B_try in [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0]:
        al = min(float(np.min((p_in_z + B_try*float(s0_lam1)*g1_z) / (float(s0_lam0_hi)*g0_sub_z))),
                 float(np.min((p_all + B_try*float(s0_lam1)*g1_out_f) / (float(s0_lam0_hi)*g0_sub_out_f))))
        if al > best_Alo: best_Alo = al; best_B = B_try
    A_lo_f = best_Alo * (1.0 - 1e-8)
    with localcontext() as ctx:
        ctx.prec = 80; A_hi_dec = Decimal(f"{A_hi_f:.17e}"); A_lo_dec = Decimal(f"{A_lo_f:.17e}"); B_dec = Decimal(f"{best_B:.6f}")
        _, s0_diff_hi = dec_pow_iv(S0, lam1_ex - lam0_hi)
        ctx.rounding = ROUND_CEILING
        lhs_sub = B_dec * s0_diff_hi * Decimal(r1_eig_exact_ub)
        ctx.rounding = ROUND_FLOOR
        rhs_sub = A_lo_dec * (-res_sub_exact_max)
        check(lhs_sub < rhs_sub, f"Subsolution ODE check failed: {lhs_sub} >= {rhs_sub}")

    # Inner [0, S0*Z] certification using full interval balls (100% outward regardless of sign of g1!)
    s0_lam0_lo_b = ball_from_dec_iv(*s0_lam0_lo_iv)
    s0_lam0_hi_b = ball_from_dec_iv(*s0_lam0_hi_iv)
    s0_lam1_b = ball_from_dec_iv(*s0_lam1_iv)
    W_hi_in = ball_mul(ball_mul(dec_ball_safe(A_hi_dec), s0_lam0_lo_b), g0_sup_b); p_in_b = ball_mul(dec_ball_safe(S0), g_cur_ball)
    check(ball_cheb_minmax_1d(ball_cheb_sub(W_hi_in, p_in_b), n_sub=32, certify_sign=+1, max_depth=10)[0] >= 0, "Inner W_hi barrier failed")
    W_lo_in = ball_cheb_sub(ball_mul(ball_mul(dec_ball_safe(A_lo_dec), s0_lam0_hi_b), g0_sub_b), ball_mul(ball_mul(dec_ball_safe(B_dec), s0_lam1_b), g1_b))
    check(ball_cheb_minmax_1d(ball_cheb_sub(p_in_b, W_lo_in), n_sub=32, certify_sign=+1, max_depth=10)[0] >= 0, "Inner W_lo barrier failed")
    # Outer [S0*Z, Xa], [Xa, Xmid], and [Xmid, Xmax] certification via hardened 2nd-order Taylor!
    certify_outer_barriers_taylor(pa_cur_ball, S0 * Z_dec, La_s0_dec, S0, c0_dec,
                                  A_hi_dec, lam0_lo, s0_lam0_lo_iv, A_lo_dec, lam0_hi, s0_lam0_hi_iv, B_dec, lam1_ex, s0_lam1_iv)
    certify_outer_barriers_taylor(pb_cur_ball, Xa_dec, Lb_dec, S0, c0_dec,
                                  A_hi_dec, lam0_lo, s0_lam0_lo_iv, A_lo_dec, lam0_hi, s0_lam0_hi_iv, B_dec, lam1_ex, s0_lam1_iv)
    certify_outer_barriers_taylor(pfar_cur_ball, Xmid_dec, L2_dec, S0, c0_dec,
                                  A_hi_dec, lam0_lo, s0_lam0_lo_iv, A_lo_dec, lam0_hi, s0_lam0_hi_iv, B_dec, lam1_ex, s0_lam1_iv)
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.rounding = ROUND_FLOOR; wmax_lo = Xmax_dec / S0 + 2 * c0_dec
        ctx.rounding = ROUND_CEILING; wmax_hi = Xmax_dec / S0 + 2 * c0_dec
        check(wmax_lo > Decimal(100), "wmax_lo <= 100")
        _, p_lo_hi = dec_pow_iv(S0 * wmax_hi, lam0_hi)
        p_1_lo, _ = dec_pow_iv(S0 * wmax_lo, lam1_ex)
        ctx.rounding = ROUND_CEILING; lhs_tail = A_lo_dec * p_lo_hi
        ctx.rounding = ROUND_FLOOR; rhs_tail = Decimal("0.99") * B_dec * p_1_lo
        check(lhs_tail < rhs_tail, f"[Xmax,inf) W_lo <= 0 failed: {lhs_tail} >= {rhs_tail}")

        _, s0_l0m1_hi = dec_pow_iv(S0, lam0_lo - 1)
        s0_lhp2_lo, _ = dec_pow_iv(S0, lam0_hi + 2)
        ctx.rounding = ROUND_CEILING
        err_adj_coeff = Decimal(K0_phi0_ub) * Decimal(eps_L1_t0) / (S0 * S0)
        reg3_ratio = A_hi_dec * s0_l0m1_hi * J0_sup_hi + err_adj_coeff
        check(reg3_ratio <= Decimal(1), f"Region 3 h>=t failed! ratio={reg3_ratio} (adj={err_adj_coeff})")
        ctx.rounding = ROUND_FLOOR
        Psi_lo_cur = (Decimal(1) - reg3_ratio) * (S0 ** 4) / Decimal(2)
        term_sub_lo = A_lo_dec * J0_sub_lo * s0_lhp2_lo / (lam0_hi + 2)
        ctx.rounding = ROUND_CEILING
        reg3_cost_ub = c0_dec * ((S0 ** 3) / Decimal(3) - term_sub_lo
                                 + Decimal(K0_phi0_ub) * Decimal(eps_L1_t0) * S0 / (lam0_lo + 2))
    if verbose:
        print(f"[Step 4] Region 3 CERTIFIED! 1-ratio={float(1-reg3_ratio):+.3e} (adj={float(err_adj_coeff):.2e}), reg3_cost={float(reg3_cost_ub):.3e} ({time.perf_counter()-t4:.1f}s)", flush=True)

    # STEP 5: Certify Psi_lo(t) >= 0 everywhere & Dual LB!
    dual_int_ub_ball = (0.0, 0.0, 0.0); psi_min_r2 = Decimal("1e9")
    for p_idx in range(len(s2_panels)):
        info = r2_hmt_cert[p_idx]; pa, pb = info["pa"], info["pb"]
        with localcontext() as ctx: ctx.prec = 80; mid_s_b = dec_ball_safe((pa + pb) / 2); hlf_s_b = dec_ball_safe((pb - pa) / 2)
        s2Q = ball_cheb_mul_linear(ball_cheb_mul_linear(info["Qp_ball"], mid_s_b, hlf_s_b, axis=0), mid_s_b, hlf_s_b, axis=0)
        s3Q = ball_cheb_mul_linear(s2Q, mid_s_b, hlf_s_b, axis=0)
        s_eps = ball_cheb_mul_linear((np.array([info["eps_h"]]), np.array([0.0]), np.array([0.0])), mid_s_b, hlf_s_b, axis=0)
        dPsi_poly = ball_cheb_antideriv_1d(ball_pow2_scale(ball_cheb_sub(s3Q, s_eps), 1), hlf_s_b, from_right=False)
        psi_c_b = dec_ball_safe(Psi_lo_cur)
        Psi_poly = ball_cheb_add(dPsi_poly, (np.array([psi_c_b[0]]), np.array([psi_c_b[1]]), np.array([psi_c_b[2]])))
        psi_lo_p, _ = ball_cheb_minmax_1d(Psi_poly, n_sub=16, certify_sign=+1)
        if psi_lo_p < psi_min_r2: psi_min_r2 = psi_lo_p
        Psi_lo_cur, _ = dd_to_decimal_iv(*ball_cheb_eval_end(Psi_poly, +1, axis=0))
        int_p = ball_cheb_defint_1d(ball_cheb_add(ball_cheb_mul_1d(info["gt_ball"], s2Q), ball_mul(info["gt_ball"], (info["eps_h"], 0.0, 0.0))), hlf_s_b, axis=0)
        dual_int_ub_ball = ball_add(dual_int_ub_ball, int_p)

    psi_min_r1 = Decimal("1e9")
    for p in range(len(r1_hmt_cert) - 1, -1, -1):
        info = r1_hmt_cert[p]; tau_a, tau_b = info["tau_a"], info["tau_b"]
        with localcontext() as ctx: ctx.prec = 80; mid_tau_b = dec_ball_safe((tau_a + tau_b) / 2); hlf_tau_b = dec_ball_safe((tau_b - tau_a) / 2)
        hmt_m_eps = ball_cheb_sub(info["hmt_tau"], (np.array([info["eps_h"]]), np.array([0.0]), np.array([0.0])))
        dPsi1 = ball_cheb_antideriv_1d(ball_pow2_scale(ball_cheb_mul_linear(hmt_m_eps, mid_tau_b, hlf_tau_b, axis=0), 1), hlf_tau_b, from_right=True)
        psi_c_b = dec_ball_safe(Psi_lo_cur)
        Psi1_poly = ball_cheb_add(dPsi1, (np.array([psi_c_b[0]]), np.array([psi_c_b[1]]), np.array([psi_c_b[2]])))
        psi_lo_1, _ = ball_cheb_minmax_1d(Psi1_poly, n_sub=16, certify_sign=+1)
        if psi_lo_1 < psi_min_r1: psi_min_r1 = psi_lo_1
        Psi_lo_cur, _ = dd_to_decimal_iv(*ball_cheb_eval_end(Psi1_poly, -1, axis=0))
        hmt_p_eps = ball_cheb_add(info["hmt_tau"], (np.array([info["eps_h"]]), np.array([0.0]), np.array([0.0])))
        q_hmt = ball_cheb_mul_1d(info["q1_tau"], hmt_p_eps)
        t3_q_hmt = ball_cheb_mul_linear(ball_cheb_mul_linear(ball_cheb_mul_linear(q_hmt, mid_tau_b, hlf_tau_b, axis=0), mid_tau_b, hlf_tau_b, axis=0), mid_tau_b, hlf_tau_b, axis=0)
        dual_int_ub_ball = ball_add(dual_int_ub_ball, ball_cheb_defint_1d(t3_q_hmt, hlf_tau_b, axis=0))

    _, dual_r12_ub = dd_to_decimal_iv(*dual_int_ub_ball)
    with localcontext() as ctx:
        ctx.prec = 80; ctx.rounding = ROUND_FLOOR
        LB_dec = P0_lo - Decimal(res_primal_tot) - dual_r12_ub - reg3_cost_ub
    width_f = float(UB_dec - LB_dec)
    if verbose:
        print(f"[Step 5] Psi_min: R2={float(psi_min_r2):+.3e}, R1={float(psi_min_r1):+.3e}, Psi(0)={float(Psi_lo_cur):+.3e}", flush=True)
        print(f"         dual_r12={float(dual_r12_ub):+.3e}, reg3_cost={float(reg3_cost_ub):+.3e}, res_primal={res_primal_tot:.2e}", flush=True)
        print(f"  >>> CERTIFIED INTERVAL: [{str(LB_dec)[:26]}, {str(UB_dec)[:26]}] (width = {width_f:.3e}, total = {time.perf_counter()-t_start:.1f}s)", flush=True)
    check(psi_min_r2 >= 0 and psi_min_r1 >= 0, f"Psi_lo < 0! R2={psi_min_r2}, R1={psi_min_r1}")
    return LB_dec, UB_dec

# =============================================================================
# 8. Mandatory Startup Self-Tests (Algebraic + RS Primal + Zero-Drift FP)
# =============================================================================
def dec_erf(x, prec=80):
    with localcontext() as ctx:
        ctx.prec = prec + 35
        x = Decimal(x); x2 = x * x
        term = x; s = x; k = 1
        while True:
            term = -term * x2 / Decimal(k)
            add = term / Decimal(2 * k + 1)
            s_new = s + add
            if s_new == s and k > 2 * float(x2) + 5: break
            s = s_new; k += 1
        res = 2 * s / PI_DEC.sqrt()
    with localcontext() as ctx:
        ctx.prec = prec; return +res

def dec_arcsin(x, prec=80):
    with localcontext() as ctx:
        ctx.prec = prec + 12
        x = Decimal(x); x2 = x * x
        term = x; s = x; k = 1
        while True:
            term = term * x2 * Decimal((2*k - 1) * (2*k - 1)) / Decimal((2*k) * (2*k + 1))
            s_new = s + term
            if s_new == s: break
            s = s_new; k += 1
    with localcontext() as ctx:
        ctx.prec = prec; return +s

def run_startup_selftests(verbose=False):
    t0 = time.perf_counter()
    # 1) DD Ball & Chebyshev primitives vs 80-digit Decimal
    with localcontext() as ctx:
        ctx.prec = 80
        a_d = PI_DEC / Decimal(7); b_d = Decimal(1) / Decimal(13)
        ba = dec_ball_safe(a_d); bb = dec_ball_safe(b_d)
        lo_p, hi_p = dd_to_decimal_iv(*ball_mul(ba, bb))
        check(lo_p <= a_d * b_d <= hi_p and (hi_p - lo_p) < Decimal("1e-29"), "Self-test 1a mul failed")
        lo_s, hi_s = dd_to_decimal_iv(*ball_add(ba, bb))
        check(lo_s <= a_d + b_d <= hi_s and (hi_s - lo_s) < Decimal("1e-29"), "Self-test 1b add failed")
    # Antideriv / diff / restrict identity
    c_test = (np.array([0.7, -0.3, 0.15, -0.04, 0.01, -0.002]), np.zeros(6), np.zeros(6))
    hlf_b = dec_ball_safe(Decimal("1.25")); sc_b = dec_ball_safe(Decimal("0.8"))
    F_r = ball_cheb_antideriv_1d(c_test, hlf_b, from_right=True)
    check(ball_cheb_l1_norm(ball_cheb_sub(ball_neg(ball_cheb_diff_1d(F_r, sc_b, axis=0)), c_test)) < 1e-27, "Self-test 1c antideriv failed")
    check(ball_abs_ub(ball_sub(ball_cheb_eval_end(F_r, -1, axis=0), ball_cheb_defint_1d(c_test, hlf_b, axis=0))) < 1e-28, "Self-test 1d defint failed")
    sub_c = ball_cheb_restrict(c_test, Decimal("-0.5"), Decimal("0.5"), axis=0)
    check(ball_abs_ub(ball_sub(ball_cheb_eval_end(sub_c, +1, axis=0),
                               ball_cheb_eval_end(ball_cheb_restrict(c_test, Decimal("0.5"), Decimal("1.0"), axis=0), -1, axis=0))) < 1e-27, "Self-test 1e restrict failed")
    # 1f) Ozaki ball_matmul (> 16384 ops) vs direct 3D DD ball product + Lobatto 2D Chebyshev mul check
    ii = np.arange(20)[:, None]; kk = np.arange(30)[None, :]; jj = np.arange(30)[None, :]
    Am_h = np.cos(0.37 * ii + 0.21 * kk) * (0.85 ** kk); Am_l = np.sin(0.19 * ii + kk) * 1e-17 * (0.85 ** kk); Am_r = np.full((20, 30), 1e-30)
    Bm_h = np.sin(0.41 * kk.T - 0.13 * jj); Bm_l = np.cos(0.29 * kk.T + jj) * 1e-17; Bm_r = np.full((30, 30), 1e-30)
    C_oz = ball_matmul((Am_h, Am_l, Am_r), (Bm_h, Bm_l, Bm_r))
    C_dir = ball_sum_axis(ball_mul((Am_h[:, :, None], Am_l[:, :, None], Am_r[:, :, None]),
                                   (Bm_h[None, :, :], Bm_l[None, :, :], Bm_r[None, :, :])), axis=1)
    d_oz = ball_sub(C_oz, C_dir)
    check(float(np.max(np.abs(d_oz[0] + d_oz[1]))) < 1e-29 and float(np.max(C_oz[2])) < 1e-26, "Self-test 1f Ozaki matmul failed")
    # 1g) Green's-function ball_cheb_compose_r1 vs exact Decimal evaluation at u_tau=0, u_xi=0 (dyadic exact coeffs)
    C2_t = (np.array([[0.5, -0.25, 0.0625], [0.125, 0.0625, -0.03125]]), np.zeros((2, 3)), np.zeros((2, 3)))
    comp_b = ball_cheb_compose_r1(C2_t, (Decimal("0.1"), Decimal("0.3"), Decimal("0.05")),
                                  Decimal("-0.2"), Decimal("0.15"), Decimal("0.4"), Decimal("0.1"))
    # At u_tau=0, u_xi=0: u_t = 0.1 - 0.05 = 0.05, u_x = -0.2 -> T0(0.05)=1, T1(0.05)=0.05; T0(-0.2)=1, T1(-0.2)=-0.2, T2(-0.2)=-0.92
    with localcontext() as ctx:
        ctx.prec = 80
        ex_v = (Decimal("0.5") - Decimal("0.25") * Decimal("-0.2") + Decimal("0.0625") * Decimal("-0.92")
                + Decimal("0.05") * (Decimal("0.125") + Decimal("0.0625") * Decimal("-0.2") - Decimal("0.03125") * Decimal("-0.92")))
    T0_0 = _eval_T_basis_ball([Decimal(0)], comp_b[0].shape[0] - 1)
    T1_0 = _eval_T_basis_ball([Decimal(0)], comp_b[0].shape[1] - 1)
    got_v = ball_matmul(ball_matmul(T0_0, comp_b), (T1_0[0].T, T1_0[1].T, T1_0[2].T))
    glo_c, ghi_c = dd_to_decimal_iv(got_v[0][0, 0], got_v[1][0, 0], got_v[2][0, 0])
    check(glo_c <= ex_v <= ghi_c and (ghi_c - glo_c) < Decimal("1e-26"), "Self-test 1g compose_r1 failed")

    # 2) Analytic RS constant gamma === 1 Primal PDE test:
    #    Phi_t + 0.5*Phi_xx + 0.5*Phi_x^2 = 0, Phi(1, x) = |x|
    #    Exact: Phi(0, 0) = ln(2 * exp(1/2) * Phi_std(1)), where Phi_std(1) = 0.5*(1 + erf(1/sqrt(2)))!
    #    Solve tilde-shifted Phit = Phi - 0.5*(1-t) on [0, 1] x [0, X1] with 2 panels in s = sqrt(1-t) or t!
    #    Use s = sqrt(1-t) on [0, 1]: ft(s, z) = Phit(1-s^2, s*z)/s satisfies:
    #      s*ft_s - ft_zz - s*(ft_z)^2 - z*ft_z + ft + s = 0, ft(0, z) = f_free(z) = z*erf(z/sqrt(2)) + sqrt(2/pi)*exp(-z^2/2)!
    Nz = 64; Ns = 14; Z_dec = Decimal("10.0"); Z_b = dec_ball_safe(Z_dec); Zf = float(Z_dec)
    z_dec, z_dd, D1z_dd, D2z_dd, V2Cz_dd = cheb_ops_on(Nz, Decimal(0), Z_dec)
    y_z_dec = unit_cheb_ops_dd(Nz)[0]
    with localcontext() as ctx:
        ctx.prec = 80; sc_z_b = dec_ball_safe(Decimal(2) / Z_dec)
        mid_z_b = dec_ball_safe(Z_dec / 2); hlf_z_b = mid_z_b
        s2 = Decimal(2).sqrt(); s2pi = (2 * PI_DEC).sqrt()
        Phi_rs_exact = (2 * (Decimal("0.5").exp()) * Decimal("0.5") * (1 + dec_erf(1 / s2))).ln()
        f0h = np.zeros(Nz + 1); f0l = np.zeros(Nz + 1)
        for k, zv in enumerate(z_dec):
            val = zv * dec_erf(zv / s2) + (Decimal(2) / PI_DEC).sqrt() * (-zv * zv / 2).exp()
            f0h[k], f0l[k], _ = dd_from_decimal(val)
    ft0_b = project_primal_bc_1d(ball_exact(*dd_matvec(V2Cz_dd[0], V2Cz_dd[1], f0h, f0l)), Z_b)
    # Check s=0 residual: -ft0'' - z*ft0' + ft0 = 0
    u0_b = ball_cheb_diff_1d(ft0_b, sc_z_b, axis=0); u0p_b = ball_cheb_diff_1d(u0_b, sc_z_b, axis=0)
    r0_rs = ball_cheb_l1_norm(ball_cheb_add(ball_cheb_sub(ball_neg(u0p_b), ball_cheb_mul_linear(u0_b, mid_z_b, hlf_z_b, axis=0)), ft0_b))
    check(r0_rs < 1e-13, f"Self-test 2a r0_rs={r0_rs}")
    # March s in [0, 0.5, 1.0] with gt(s) = s (so gamma === 1):
    D1z_f, D2z_f, z_f = D1z_dd[0], D2z_dd[0], z_dd[0]; I_z = np.eye(Nz)
    D1z_in, D2z_in, z_in = D1z_f[:Nz, :Nz], D2z_f[:Nz, :Nz], z_f[:Nz]
    D1zT_h, D1zT_l = D1z_dd[0].T, D1z_dd[1].T; D2zT_h, D2zT_l = D2z_dd[0].T, D2z_dd[1].T
    ft_cur_b = ft0_b; ft_cur_dd = eval_cheb_1d_ball_at_nodes(ft_cur_b, y_z_dec)
    res_rs = r0_rs
    for pa, pb in [(Decimal(0), Decimal("0.5")), (Decimal("0.5"), Decimal(1))]:
        s_dec, s_dd, Ds_dd, _, V2Cs_dd = cheb_ops_on(Ns, pa, pb)
        s_n, Ds = s_dd[0], Ds_dd[0]; gt = s_n; gt_h, gt_l = s_dd[0], s_dd[1]
        F = np.tile(ft_cur_dd[0], (Ns + 1, 1)); F[:, -1] = Zf; ntot = Ns * Nz
        for _ in range(10):
            Fs = Ds @ F; Fp = F @ D1z_f.T; Fpp = F @ D2z_f.T
            R = s_n[1:, None]*Fs[1:, :Nz] - Fpp[1:, :Nz] - gt[1:, None]*(Fp[1:, :Nz]**2) - z_in[None, :]*Fp[1:, :Nz] + F[1:, :Nz] + gt[1:, None]; R[:, 0] = Fp[1:, 0]
            if np.max(np.abs(R)) < 1e-12: break
            J = np.zeros((ntot, ntot))
            for i in range(1, Ns + 1):
                r0 = (i-1)*Nz; r1 = r0 + Nz; Bi = -D2z_in - (2.0*gt[i]*Fp[i, :Nz] + z_in)[:, None]*D1z_in + I_z; Bi[0, :] = D1z_in[0, :]; J[r0:r1, r0:r1] = Bi
                for k in range(1, Ns + 1): c0_k = (k-1)*Nz; blk = (s_n[i]*Ds[i, k])*I_z; blk[0, 0] = 0.0; J[r0:r1, c0_k:c0_k+Nz] += blk
            F[1:, :Nz] += np.linalg.solve(J, -R.ravel()).reshape((Ns, Nz))
        tmph, tmpl = dd_matmul_2d(V2Cs_dd[0], V2Cs_dd[1], F, np.zeros_like(F))
        ft_b = project_primal_bc_2d(ball_exact(*dd_matmul_2d(tmph, tmpl, V2Cz_dd[0].T, V2Cz_dd[1].T)), ft_cur_b, -1, Z_b)
        ft_cur_b = ball_cheb_eval_end(ft_b, +1, axis=0); ft_cur_dd = eval_cheb_1d_ball_at_nodes(ft_cur_b, y_z_dec)
        with localcontext() as ctx:
            ctx.prec = 80; mid_s_b = dec_ball_safe((pa+pb)/2); hlf_s_b = dec_ball_safe((pb-pa)/2); sc_s_b = dec_ball_safe(Decimal(2)/(pb-pa))
        gt_b = (np.array([mid_s_b[0], hlf_s_b[0]]), np.array([mid_s_b[1], hlf_s_b[1]]), np.array([mid_s_b[2], hlf_s_b[2]]))
        ft_s = ball_cheb_diff_1d(ft_b, sc_s_b, axis=0); u_b = ball_cheb_diff_1d(ft_b, sc_z_b, axis=1)
        u_z = ball_cheb_diff_1d(u_b, sc_z_b, axis=1); u2_b = ball_cheb_mul_2d(u_b, u_b)
        Rp = ball_cheb_add(ball_cheb_add(ball_cheb_sub(ball_cheb_sub(ball_cheb_sub(ball_cheb_mul_linear(ft_s, mid_s_b, hlf_s_b, axis=0), u_z),
                                                                     ball_cheb_mul_linear(u2_b, mid_s_b, hlf_s_b, axis=0)),
                                                       ball_cheb_mul_linear(u_b, mid_z_b, hlf_z_b, axis=1)), ft_b),
                           (gt_b[0][:, None], gt_b[1][:, None], gt_b[2][:, None]))
        res_rs = up_add(res_rs, up_mul(dec_to_f64_ub(pb - pa), ball_cheb_l1_norm(Rp)))
    Phi_rs_got_lo, Phi_rs_got_hi = dd_to_decimal_iv(*ball_add(ball_cheb_eval_end(ft_cur_b, -1, axis=0), (0.5, 0.0, 0.0)))
    err_rs = max(abs(Phi_rs_got_lo - Phi_rs_exact), abs(Phi_rs_got_hi - Phi_rs_exact))
    check(err_rs <= Decimal(res_rs) and res_rs < 1e-6, f"Self-test 2b RS failed: {(err_rs, res_rs)}")

    # 3) Analytic zero-drift (gamma === 0) Fokker-Planck PDE marching test:
    #    March p_t = 0.5*p_xx from t=0.36 (s=0.80) to t=0.64 (s=0.60) in self-similar var g(s, z) = p(1-s^2, s*z)/s:
    #      -s*g_s - g + z*g_z - g_zz = 0 on [0.60, 0.80] x [0, Z], and check h(0.64) == (2/pi)*arcsin(0.64)!
    s_hi_d = Decimal("0.80"); s_lo_d = Decimal("0.60")
    t_hi_d = Decimal(1) - s_lo_d * s_lo_d  # 0.64
    t_lo_d = Decimal(1) - s_hi_d * s_hi_d  # 0.36
    with localcontext() as ctx:
        ctx.prec = 80; h_exact = (Decimal(2) / PI_DEC) * dec_arcsin(t_hi_d)
        g_init_h = np.zeros(Nz + 1); g_init_l = np.zeros(Nz + 1)
        for k, zv in enumerate(z_dec):
            xv = s_hi_d * zv
            pv = (-xv * xv / (2 * t_lo_d)).exp() / (2 * PI_DEC * t_lo_d).sqrt()
            g_init_h[k], g_init_l[k], _ = dd_from_decimal(pv / s_hi_d)
    g_init_b = ball_exact(*dd_matvec(V2Cz_dd[0], V2Cz_dd[1], g_init_h, g_init_l))
    Ns_fp = 12
    _, s_dd_fp, Ds_dd_fp, _, V2Cs_fp = cheb_ops_on(Ns_fp, s_lo_d, s_hi_d)
    s_n_fp, Ds_fp = s_dd_fp[0], Ds_dd_fp[0]
    ntot_fp = Ns_fp * Nz; A_fp = np.zeros((ntot_fp, ntot_fp)); rhs_fp = np.zeros((Ns_fp, Nz))
    Lin0 = -D2z_f + np.diag(z_f) @ D1z_f - np.eye(Nz + 1)
    for i in range(Ns_fp):
        r0 = i * Nz; r1 = r0 + Nz; si = s_n_fp[i]
        Bi = Lin0[:Nz, :Nz].copy(); Bi[0, :] = D1z_f[0, :Nz]
        A_fp[r0:r1, r0:r1] = Bi
        for k in range(Ns_fp):
            c0_k = k * Nz; idx = np.arange(1, Nz); A_fp[r0 + idx, c0_k + idx] += (-si * Ds_fp[i, k])
        rhs_fp[i, 1:Nz] = (si * Ds_fp[i, Ns_fp]) * g_init_h[1:Nz]
    sol_fp = np.linalg.solve(A_fp, rhs_fp.ravel()).reshape((Ns_fp, Nz))
    G_fp = np.zeros((Ns_fp + 1, Nz + 1)); G_fp[Ns_fp, :] = g_init_h; G_fp[:Ns_fp, :Nz] = sol_fp
    tmph, tmpl = dd_matmul_2d(V2Cs_fp[0], V2Cs_fp[1], G_fp, np.zeros_like(G_fp))
    g_fp_b = project_fp_in_bc_2d(ball_exact(*dd_matmul_2d(tmph, tmpl, V2Cz_dd[0].T, V2Cz_dd[1].T)), g_init_b)
    with localcontext() as ctx:
        ctx.prec = 80; mid_sf = dec_ball_safe((s_lo_d + s_hi_d)/2); hlf_sf = dec_ball_safe((s_hi_d - s_lo_d)/2)
        sc_sf = dec_ball_safe(Decimal(2)/(s_hi_d - s_lo_d))
    gf_s = ball_cheb_diff_1d(g_fp_b, sc_sf, axis=0); gf_z = ball_cheb_diff_1d(g_fp_b, sc_z_b, axis=1)
    gf_zz = ball_cheb_diff_1d(gf_z, sc_z_b, axis=1)
    R_fp0 = ball_cheb_sub(ball_cheb_sub(ball_cheb_sub(ball_cheb_mul_linear(gf_z, mid_z_b, hlf_z_b, axis=1), gf_zz), g_fp_b),
                          ball_cheb_mul_linear(gf_s, mid_sf, hlf_sf, axis=0))
    eps_fp0 = up_mul(dec_to_f64_ub(Z_dec * (s_hi_d*s_hi_d - s_lo_d*s_lo_d)), ball_cheb_l1_norm(R_fp0))
    g_end_b = ball_cheb_eval_end(g_fp_b, -1, axis=0)
    one_m_u02 = ball_cheb_sub((np.array([1.0]), np.array([0.0]), np.array([0.0])), ball_cheb_mul_1d(u0_b, u0_b))
    h_got_b = ball_sub((1.0, 0.0, 0.0), ball_mul(dec_ball_safe(2 * s_lo_d * s_lo_d), ball_cheb_defint_1d(ball_cheb_mul_1d(g_end_b, one_m_u02), hlf_z_b, axis=0)))
    h_lo, h_hi = dd_to_decimal_iv(*h_got_b)
    err_fp0 = max(abs(h_lo - h_exact), abs(h_hi - h_exact))
    check(err_fp0 <= Decimal(eps_fp0) and eps_fp0 < 1e-5, f"Self-test 3 FP0 failed: {(err_fp0, eps_fp0)}")

    if verbose:
        print(f"[Self-tests 1-3 PASSED] RS err={float(err_rs):.2e} <= res={res_rs:.2e}; FP0 err={float(err_fp0):.2e} <= eps={eps_fp0:.2e} ({time.perf_counter()-t0:.2f}s)", flush=True)

# =============================================================================
# 9. Embedded Exact Decimal Trial Parameters
# =============================================================================
TRIAL_DATA = {
  "c0": "0.64093845480", "S0": "0.001", "S1": "0.80", "TAU1": "0.60",
  "seg2_edges": ["0.001", "0.005", "0.02", "0.08", "0.22", "0.48", "0.80"],
  "seg2_degs": [14, 14, 14, 14, 14, 14], "K1": 16,
  "p_free": [
    "-4.5705029281814271015923363040784049E-7", "-8.537794287680189012763785393703175E-8",
    "-1.8669141752607655141718019790444468E-8", "1.1974156066884285349961667712059156E-8",
    "-7.375991858394665042676725132567861E-9", "2.202919925221857244317292937554485E-9",
    "3.1781679351429238037342042743021029E-9", "-7.067753209354757173027290259522697E-9",
    "9.483312134417709236952208622279900E-9", "-9.671438464138972981822812531142810E-9",
    "8.338124112182454841275183100000000E-9", "-6.1507280595193162836711878E-9",
    "3.3502322480130460362683931E-9", "-1.7010485054289027699350818E-9",
    "-0.000012357798133909121261457491584565087", "-0.0000025272179450875667150684491638490630",
    "-1.0689016880484890917083538992422954E-7", "4.990295806152496264857132242357834E-9",
    "-5.036454827959130827054276945488774E-10", "6.18369119607687559450036524112921E-11",
    "-2.4685976255047527966877925829543E-12", "-6.4424834394573045035526934418179E-12",
    "6.9733013577982956896412076364605E-12", "-6.5449992560029044002340767419047E-12",
    "4.8015481518158476664003772235716E-12", "-4.3999498313186038794081198297832E-12",
    "2.0623287290252144711437294E-12", "-2.0417605785896585371841948E-12",
    "-0.00034959770183238737422000668110378995", "-0.000071613981209860414119101978716088575",
    "-0.0000030754407339546857106862183230846677", "1.3435371355953044798212535970091952E-7",
    "-1.4850278906215766535164732891316986E-8", "2.0490205307408387915698568021790445E-9",
    "-3.4366735120550694149181327256707518E-10", "6.471463835057418428086471669292763E-11",
    "-1.316984729276731176137800703602320E-11", "2.816114104315786996694494261468890E-12",
    "-5.9235596626904171027334048558935E-13", "1.15408463166526284395773398596132E-13",
    "-7.617357208134449361766757E-15", "-6.408956969384883125254785E-15",
    "-0.0038604076656293507098592679873280939", "-0.00063598517814811286713173285308362205",
    "-0.000024703014585993713445174164660019583", "2.2109549672592318522140079643312581E-7",
    "-7.3641615537836926713665002641420756E-8", "5.5990955719959002350523014706194214E-9",
    "-7.5212442206364898400204945738283776E-10", "1.0298195658992936806741223297124402E-10",
    "-1.5743828436875435788875754526736509E-11", "2.5691408086793285999937613209874685E-12",
    "-4.2458397949116666853538120731280532E-13", "8.994854516568180314734340921000000E-14",
    "-8.39660515318745109552050967E-15", "9.50237743639740657868351837E-15",
    "-0.025916900533245305847023766005900025", "-0.0038796820747987883700995245067126838",
    "-0.00023253855977023874655313538093690422", "-0.000013391693095785926817444029255327301",
    "-0.0000011216627778572057563791515614791363", "-5.0757389811509350824252673080080161E-8",
    "-5.2048601267595641082884139695712374E-9", "-1.1966392889579944089921073437387333E-10",
    "-2.8451306706393289187615920155054622E-11", "1.1278044223047289635102096129580164E-12",
    "-2.2862710906479354429135280598709436E-13", "7.9380193360445360314716551718933049E-14",
    "1.35857222334199163072576542470E-14", "2.22040146105599573947006619383E-14",
    "-0.10422081816327851077372604531418334", "-0.015780288536417967179442866682241880",
    "-0.0017047553771896923110808937595294276", "-0.00018683571178301912529965702320429856",
    "-0.000019017076306138194389159267926369237", "-0.0000016304386693267276703575815103720699",
    "-8.6069483661925682470773736383858697E-8", "7.9486457865158708940230388325197443E-9",
    "3.8525948412049882928221115670392115E-9", "9.1461734630311850893714079196323681E-10",
    "1.7866610998266142664241305075115155E-10", "3.1857763009765117828023281055868094E-11",
    "5.1808968822301956501305537261123E-12", "8.400850858952524640312281712441E-13",
    "-0.036860631600234351190871190932610098", "0.0021272721585505685570449028625420526",
    "0.0034218918972478400525204629846290887", "-0.00063298209210983624465549008016458607",
    "0.00013729451947017033226912624305048763", "-0.000021997188823996345935991483734010395",
    "0.0000036707745615425753738730540273250171", "-5.3367283939442492291536737266019017E-7",
    "7.3742704449505436882169056874283463E-8", "-7.7748759548480954272348007388310318E-9",
    "2.0825878181835234434601538643858537E-10", "2.4789954339292627343381378023662328E-10",
    "-1.1074693967810403327278977494762495E-10", "3.2895428730673342137080998933194910E-11",
    "-7.99620360343046499306178888132E-12", "7.3586369368906553623961773357E-13"
  ]
}

def main():
    verbose = ("--verbose" in sys.argv)
    run_startup_selftests(verbose=verbose)
    LB_dec, UB_dec = certify_final(TRIAL_DATA, which="p_free", verbose=verbose)
    q = Decimal("1e-19")
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.rounding = ROUND_FLOOR
        lo_out = LB_dec.quantize(q)
        ctx.rounding = ROUND_CEILING
        hi_out = UB_dec.quantize(q)
    check(lo_out <= LB_dec and UB_dec <= hi_out and lo_out < hi_out, "Outward decimal quantization check failed")
    print(json.dumps({"interval": [f"{lo_out:.19f}", f"{hi_out:.19f}"]}), flush=True)

if __name__ == "__main__":
    main()
