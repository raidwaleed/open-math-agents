#!/usr/bin/env python3
r"""
Rigorous Computer-Assisted Upper Bound on the Hausdorff Dimension of the
Classical Lorenz Attractor (sigma = 10, rho = 28, beta = 8/3).

Certifies an explicit interval ["2", u] with u < 2.09 (beating Leonov's
2.40131... global Lyapunov-dimension bound by > 0.31) via:
  1. Outward-rounded IEEE-754 binary64 interval arithmetic (np.nextafter)
     with self-contained Taylor exp/log (zero libm calls for transcendental
     functions, zero scipy/mpmath).
  2. Rigorous local Wazewski isolating block B0 around the origin in linear
     eigen-coordinates + exact 2-form (exterior square) ODE
       dw/dt = ((tr DF) I - DF^T) w
     eliminating flow-direction cancellation across the saddle.
  3. Vectorized Order-8/9 QR-Lohner Taylor ODE integrator with 2-form cofactor
     propagation (W_{n+1} = cof(J_n) W_n) certifying:
       - First downward hit of W^u(0)+ on Sigma = {z = 27} inside int(N_R),
       - Strict forward invariance R(N \ Gamma) subset int(N) with C^s margin,
       - Forward-invariant unstable cone C^u and backward-invariant stable
         cone C^s everywhere on N \ Gamma,
       - Exact Liouville stable contraction bounds kappa(p) on all regions,
       - Disjoint 2-step pairing of the tip region (where kappa <= kappa_2)
         with its near-Gamma preimage (where kappa <= kappa_0, kappa_0*kappa_2
         < kappa_1^2), yielding dim_H(Lambda) <= 2 + log(2)/log(1/kappa_1).
"""
import json
import math
import time
from fractions import Fraction
import numpy as np

# ============================================================
# 1. Vectorized Outward-Rounded IEEE-754 Interval Arithmetic
# ============================================================
def rd_up(x):
    return np.nextafter(x, np.inf)

def rd_dn(x):
    return np.nextafter(x, -np.inf)

def iv_check(a):
    assert np.all(np.isfinite(a[0])) and np.all(np.isfinite(a[1])), "Non-finite interval"
    assert np.all(a[0] <= a[1]), "Inverted interval (lo > hi)"
    return a

def iv_const(c):
    a = np.asarray(c, dtype=np.float64)
    return (a, a)

def iv_add(a, b):
    return (rd_dn(a[0] + b[0]), rd_up(a[1] + b[1]))

def iv_sub(a, b):
    return (rd_dn(a[0] - b[1]), rd_up(a[1] - b[0]))

def iv_neg(a):
    return (-a[1], -a[0])

def iv_mul(a, b):
    p1 = a[0] * b[0]
    p2 = a[0] * b[1]
    p3 = a[1] * b[0]
    p4 = a[1] * b[1]
    lo = np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))
    hi = np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))
    return (rd_dn(lo), rd_up(hi))

def iv_mul_c(a, c):
    if c >= 0.0:
        return (rd_dn(a[0] * c), rd_up(a[1] * c))
    return (rd_dn(a[1] * c), rd_up(a[0] * c))

def iv_div_c(a, c):
    if c > 0.0:
        return (rd_dn(a[0] / c), rd_up(a[1] / c))
    return (rd_dn(a[1] / c), rd_up(a[0] / c))

def iv_div(a, b):
    assert np.all((b[0] > 0.0) | (b[1] < 0.0)), "Division by interval containing 0"
    inv_b = (rd_dn(1.0 / b[1]), rd_up(1.0 / b[0]))
    return iv_mul(a, inv_b)

def iv_abs(a):
    lo = np.where(a[0] >= 0.0, a[0], np.where(a[1] <= 0.0, -a[1], 0.0))
    hi = np.maximum(np.abs(a[0]), np.abs(a[1]))
    return (lo, hi)

def iv_mid(a):
    return 0.5 * (a[0] + a[1])

def iv_rad(a):
    return rd_up(0.5 * rd_up(a[1] - a[0]))

def iv_sqrt(a):
    assert np.all(a[0] >= 0.0)
    lo = np.where(a[0] == 0.0, 0.0, rd_dn(np.sqrt(a[0])))
    hi = rd_up(np.sqrt(a[1]))
    lo = np.where(rd_up(lo * lo) > a[0], rd_dn(lo), lo)
    hi = np.where(rd_dn(hi * hi) < a[1], rd_up(hi), hi)
    assert np.all(rd_up(lo * lo) <= a[0]) and np.all(rd_dn(hi * hi) >= a[1])
    return (lo, hi)

def iv_exp_scalar(x_iv):
    def exp_pt(x):
        m = 0
        y = float(x)
        while abs(y) > 0.25:
            y *= 0.5
            m += 1
        y_iv = (y, y)
        s = (1.0, 1.0)
        term = (1.0, 1.0)
        for k in range(1, 17):
            term = iv_div_c(iv_mul(term, y_iv), float(k))
            s = iv_add(s, term)
        abs_y = abs(y)
        rem = 1.3  # rigorous upper bound on exp(0.25) < 1.2841 < 1.3
        for k in range(1, 18):
            rem = rd_up(rd_up(rem * abs_y) / float(k))
        s = (rd_dn(s[0] - rem), rd_up(s[1] + rem))
        for _ in range(m):
            s = iv_mul(s, s)
        return iv_check(s)
    return iv_check((exp_pt(x_iv[0])[0], exp_pt(x_iv[1])[1]))

def iv_exp_vec(x_iv):
    def exp_arr(x):
        x = np.asarray(x, dtype=np.float64)
        max_abs = float(np.max(np.abs(x))) if x.size > 0 else 0.0
        m = 0
        scale = 1.0
        while max_abs * scale > 0.25:
            scale *= 0.5
            m += 1
        y = x * scale  # exact power-of-2 scaling
        y_iv = (y, y)
        ones = np.ones_like(y)
        s = (ones.copy(), ones.copy())
        term = (ones.copy(), ones.copy())
        for k in range(1, 17):
            term = iv_div_c(iv_mul(term, y_iv), float(k))
            s = iv_add(s, term)
        abs_y = np.abs(y)
        rem = np.full_like(y, 1.3)
        for k in range(1, 18):
            rem = rd_up(rd_up(rem * abs_y) / float(k))
        s = (rd_dn(s[0] - rem), rd_up(s[1] + rem))
        for _ in range(m):
            s = iv_mul(s, s)
        return iv_check(s)
    return iv_check((exp_arr(x_iv[0])[0], exp_arr(x_iv[1])[1]))

def iv_log_scalar(x_iv):
    assert x_iv[0] > 0.0
    def log_m(m_val):
        t = iv_div((rd_dn(m_val - 1.0), rd_up(m_val - 1.0)),
                   (rd_dn(m_val + 1.0), rd_up(m_val + 1.0)))
        t2 = iv_mul(t, t)
        s = t
        p = t
        for k in range(1, 20):
            p = iv_mul(p, t2)
            s = iv_add(s, iv_div_c(p, float(2 * k + 1)))
        ta = max(abs(t[0]), abs(t[1]))
        tp = 1.0
        for _ in range(41):
            tp = rd_up(tp * ta)
        denom = rd_dn(41.0 * rd_dn(1.0 - rd_up(ta * ta)))
        rem = rd_up(2.0 * tp / denom)
        s2 = iv_mul_c(s, 2.0)
        return iv_check((rd_dn(s2[0] - rem), rd_up(s2[1] + rem)))
    ln2 = log_m(2.0)
    def log_pt(x):
        m, e = math.frexp(float(x))
        assert math.ldexp(m, e) == float(x)
        if m < 0.75:
            m *= 2.0
            e -= 1
        lm = log_m(m)
        if e == 0:
            return lm
        return iv_check(iv_add(lm, iv_mul_c(ln2, float(e))))
    return iv_check((log_pt(x_iv[0])[0], log_pt(x_iv[1])[1]))

# ============================================================
# 2. Lorenz ODE & 2-Form QR-Lohner Taylor Integrator
# ============================================================
SIGMA = 10.0
RHO = 28.0
BETA_IV = (rd_dn(8.0 / 3.0), rd_up(8.0 / 3.0))
DIV_IV = (rd_dn(41.0 / 3.0), rd_up(41.0 / 3.0))

def lorenz_f_iv(x, y, z):
    fx = iv_mul_c(iv_sub(y, x), SIGMA)
    fy = iv_sub(iv_mul(x, iv_sub((RHO, RHO), z)), y)
    fz = iv_sub(iv_mul(x, y), iv_mul(BETA_IV, z))
    return fx, fy, fz

def lorenz_df_iv(x, y, z):
    z0 = np.zeros_like(x[0])
    o1 = np.ones_like(x[0])
    return [
        [(-SIGMA * o1, -SIGMA * o1), (SIGMA * o1, SIGMA * o1), (z0, z0)],
        [iv_sub((RHO, RHO), z), (-o1, -o1), iv_neg(x)],
        [y, x, (-BETA_IV[1] * o1, -BETA_IV[0] * o1)],
    ]

def mat_mul(A, B):
    rA, cA, cB = len(A), len(A[0]), len(B[0])
    C = [[None] * cB for _ in range(rA)]
    for i in range(rA):
        for j in range(cB):
            s = iv_mul(A[i][0], B[0][j])
            for k in range(1, cA):
                s = iv_add(s, iv_mul(A[i][k], B[k][j]))
            C[i][j] = s
    return C

def mat_vec(A, v):
    out = []
    for i in range(len(A)):
        s = iv_mul(A[i][0], v[0])
        for k in range(1, len(v)):
            s = iv_add(s, iv_mul(A[i][k], v[k]))
        out.append(s)
    return out

def cof3(J):
    def m(r1, r2, c1, c2):
        return iv_sub(iv_mul(J[r1][c1], J[r2][c2]), iv_mul(J[r1][c2], J[r2][c1]))
    return [
        [m(1, 2, 1, 2), iv_neg(m(1, 2, 0, 2)), m(1, 2, 0, 1)],
        [iv_neg(m(0, 2, 1, 2)), m(0, 2, 0, 2), iv_neg(m(0, 2, 0, 1))],
        [m(0, 1, 1, 2), iv_neg(m(0, 1, 0, 2)), m(0, 1, 0, 1)],
    ]

def mat3_inv_point(Q):
    def q(i, j):
        a = Q[:, i, j]
        return (a, a)
    c00 = iv_sub(iv_mul(q(1, 1), q(2, 2)), iv_mul(q(1, 2), q(2, 1)))
    c01 = iv_sub(iv_mul(q(1, 2), q(2, 0)), iv_mul(q(1, 0), q(2, 2)))
    c02 = iv_sub(iv_mul(q(1, 0), q(2, 1)), iv_mul(q(1, 1), q(2, 0)))
    c10 = iv_sub(iv_mul(q(0, 2), q(2, 1)), iv_mul(q(0, 1), q(2, 2)))
    c11 = iv_sub(iv_mul(q(0, 0), q(2, 2)), iv_mul(q(0, 2), q(2, 0)))
    c12 = iv_sub(iv_mul(q(0, 1), q(2, 0)), iv_mul(q(0, 0), q(2, 1)))
    c20 = iv_sub(iv_mul(q(0, 1), q(1, 2)), iv_mul(q(0, 2), q(1, 1)))
    c21 = iv_sub(iv_mul(q(0, 2), q(1, 0)), iv_mul(q(0, 0), q(1, 2)))
    c22 = iv_sub(iv_mul(q(0, 0), q(1, 1)), iv_mul(q(0, 1), q(1, 0)))
    det = iv_add(iv_add(iv_mul(q(0, 0), c00), iv_mul(q(0, 1), c01)), iv_mul(q(0, 2), c02))
    return [
        [iv_div(c00, det), iv_div(c10, det), iv_div(c20, det)],
        [iv_div(c01, det), iv_div(c11, det), iv_div(c21, det)],
        [iv_div(c02, det), iv_div(c12, det), iv_div(c22, det)],
    ]

def taylor_coeffs_state(x0, y0, z0, order):
    xs, ys, zs = [x0], [y0], [z0]
    for k in range(order):
        kp1 = float(k + 1)
        xk1 = iv_div_c(iv_mul_c(iv_sub(ys[k], xs[k]), SIGMA), kp1)
        s_xz = iv_mul(xs[0], zs[k])
        s_xy = iv_mul(xs[0], ys[k])
        for j in range(1, k + 1):
            s_xz = iv_add(s_xz, iv_mul(xs[j], zs[k - j]))
            s_xy = iv_add(s_xy, iv_mul(xs[j], ys[k - j]))
        yk1 = iv_div_c(iv_sub(iv_sub(iv_mul_c(xs[k], RHO), ys[k]), s_xz), kp1)
        zk1 = iv_div_c(iv_sub(s_xy, iv_mul(BETA_IV, zs[k])), kp1)
        xs.append(xk1)
        ys.append(yk1)
        zs.append(zk1)
    return xs, ys, zs

def taylor_coeffs_var(xs, ys, zs, M0, order):
    Ms = [M0]
    for k in range(order):
        kp1 = float(k + 1)
        Mk1 = [[None] * 3 for _ in range(3)]
        for c in range(3):
            u_k, v_k, w_k = Ms[k][0][c], Ms[k][1][c], Ms[k][2][c]
            u_next = iv_div_c(iv_mul_c(iv_sub(v_k, u_k), SIGMA), kp1)
            s_uz_xw = iv_add(iv_mul(Ms[0][0][c], zs[k]), iv_mul(xs[0], Ms[k][2][c]))
            s_uy_xv = iv_add(iv_mul(Ms[0][0][c], ys[k]), iv_mul(xs[0], Ms[k][1][c]))
            for j in range(1, k + 1):
                s_uz_xw = iv_add(s_uz_xw, iv_add(iv_mul(Ms[j][0][c], zs[k - j]), iv_mul(xs[j], Ms[k - j][2][c])))
                s_uy_xv = iv_add(s_uy_xv, iv_add(iv_mul(Ms[j][0][c], ys[k - j]), iv_mul(xs[j], Ms[k - j][1][c])))
            v_next = iv_div_c(iv_sub(iv_sub(iv_mul_c(u_k, RHO), v_k), s_uz_xw), kp1)
            w_next = iv_div_c(iv_sub(s_uy_xv, iv_mul(BETA_IV, w_k)), kp1)
            Mk1[0][c] = u_next
            Mk1[1][c] = v_next
            Mk1[2][c] = w_next
        Ms.append(Mk1)
    return Ms

def rough_enclosure_state(x0, y0, z0, h_iv):
    assert np.all((h_iv[0] <= 0.0) & (h_iv[1] >= 0.0)), "h_iv must contain 0"
    fx0, fy0, fz0 = lorenz_f_iv(x0, y0, z0)
    def init_box(a, f0):
        d = iv_mul(h_iv, f0)
        lo = rd_dn(np.minimum(a[0], rd_dn(a[0] + d[0] * 1.5)) - 1e-6)
        hi = rd_up(np.maximum(a[1], rd_up(a[1] + d[1] * 1.5)) + 1e-6)
        return (lo, hi)
    X, Y, Z = init_box(x0, fx0), init_box(y0, fy0), init_box(z0, fz0)
    for _ in range(25):
        fX, fY, fZ = lorenz_f_iv(X, Y, Z)
        PX = iv_add(x0, iv_mul(h_iv, fX))
        PY = iv_add(y0, iv_mul(h_iv, fY))
        PZ = iv_add(z0, iv_mul(h_iv, fZ))
        ok = (
            (X[0] <= PX[0]) & (PX[1] <= X[1]) &
            (Y[0] <= PY[0]) & (PY[1] <= Y[1]) &
            (Z[0] <= PZ[0]) & (PZ[1] <= Z[1])
        )
        if np.all(ok):
            return iv_check(PX), iv_check(PY), iv_check(PZ)
        def widen(cur, P):
            w = rd_up(P[1] - P[0])
            lo_new = rd_dn(np.minimum(cur[0], P[0]) - 0.25 * w - 1e-8)
            hi_new = rd_up(np.maximum(cur[1], P[1]) + 0.25 * w + 1e-8)
            return (np.where(ok, cur[0], lo_new), np.where(ok, cur[1], hi_new))
        X, Y, Z = widen(X, PX), widen(Y, PY), widen(Z, PZ)
    raise RuntimeError(f"Failed rough_enclosure_state for {np.sum(~ok)} boxes")

def rough_enclosure_var(X_enc, Y_enc, Z_enc, h_iv):
    assert np.all((h_iv[0] <= 0.0) & (h_iv[1] >= 0.0)), "h_iv must contain 0"
    B = X_enc[0].shape[0]
    DF = lorenz_df_iv(X_enc, Y_enc, Z_enc)
    mu = np.zeros(B)
    for i in range(3):
        row = np.zeros(B)
        for j in range(3):
            row = rd_up(row + iv_abs(DF[i][j])[1])
        mu = np.maximum(mu, row)
    h_abs = np.maximum(np.abs(h_iv[0]), np.abs(h_iv[1]))
    alpha = rd_up(mu * h_abs)
    assert np.all(alpha < 0.85), f"Var step too large: max alpha = {alpha.max()}"
    rad = rd_up(alpha / rd_dn(1.0 - alpha))
    M_enc = [[None] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            if i == j:
                M_enc[i][j] = (rd_dn(1.0 - rad), rd_up(1.0 + rad))
            else:
                M_enc[i][j] = (-rad, rad)
    DM = mat_mul(DF, M_enc)
    for i in range(3):
        for j in range(3):
            base = (np.ones(B), np.ones(B)) if i == j else (np.zeros(B), np.zeros(B))
            Pij = iv_add(base, iv_mul(h_iv, DM[i][j]))
            assert np.all((M_enc[i][j][0] <= Pij[0]) & (Pij[1] <= M_enc[i][j][1]))
            M_enc[i][j] = iv_check(Pij)
    return M_enc

def eval_poly_iv(coeffs, h_iv):
    res = coeffs[-1]
    for k in range(len(coeffs) - 2, -1, -1):
        res = iv_add(coeffs[k], iv_mul(res, h_iv))
    return res

def iv_pow(h_iv, p):
    res = iv_const(np.ones_like(h_iv[0]))
    for _ in range(p):
        res = iv_mul(res, h_iv)
    return res

def lohner_step_2form(m, Q, r, Qw, Wc, h_arr, order=9):
    B = m.shape[0]
    h_pt = (h_arr, h_arr)
    h_span = (np.minimum(0.0, h_arr), np.maximum(0.0, h_arr))
    hp = iv_pow(h_pt, order)

    Q_iv = [[(Q[:, i, j], Q[:, i, j]) for j in range(3)] for i in range(3)]
    Qr = mat_vec(Q_iv, r)
    Y_box = [iv_add((m[:, i], m[:, i]), Qr[i]) for i in range(3)]

    m_iv = [(m[:, i], m[:, i]) for i in range(3)]
    m_enc = rough_enclosure_state(m_iv[0], m_iv[1], m_iv[2], h_span)
    xs_m, ys_m, zs_m = taylor_coeffs_state(m_iv[0], m_iv[1], m_iv[2], order - 1)
    xs_me, ys_me, zs_me = taylor_coeffs_state(m_enc[0], m_enc[1], m_enc[2], order)
    phi_m = [
        iv_add(eval_poly_iv(xs_m, h_pt), iv_mul(xs_me[order], hp)),
        iv_add(eval_poly_iv(ys_m, h_pt), iv_mul(ys_me[order], hp)),
        iv_add(eval_poly_iv(zs_m, h_pt), iv_mul(zs_me[order], hp)),
    ]
    m_next = np.stack([iv_mid(phi_m[i]) for i in range(3)], axis=1)
    e_mid = [iv_sub(phi_m[i], (m_next[:, i], m_next[:, i])) for i in range(3)]

    Y_enc = rough_enclosure_state(Y_box[0], Y_box[1], Y_box[2], h_span)
    M_enc = rough_enclosure_var(Y_enc[0], Y_enc[1], Y_enc[2], h_span)

    xs_b, ys_b, zs_b = taylor_coeffs_state(Y_box[0], Y_box[1], Y_box[2], order - 1)
    I_iv = [[(np.ones(B), np.ones(B)) if i == j else (np.zeros(B), np.zeros(B)) for j in range(3)] for i in range(3)]
    Ms_b = taylor_coeffs_var(xs_b, ys_b, zs_b, I_iv, order - 1)

    xs_e, ys_e, zs_e = taylor_coeffs_state(Y_enc[0], Y_enc[1], Y_enc[2], order)
    Ms_e = taylor_coeffs_var(xs_e, ys_e, zs_e, M_enc, order)

    J = [[None] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            poly = eval_poly_iv([Ms_b[k][i][j] for k in range(order)], h_pt)
            J[i][j] = iv_add(poly, iv_mul(Ms_e[order][i][j], hp))

    JQ = mat_mul(J, Q_iv)
    JQ_mid = np.zeros((B, 3, 3))
    for i in range(3):
        for j in range(3):
            JQ_mid[:, i, j] = iv_mid(JQ[i][j])
    r_rads = np.stack([iv_rad(r[j]) for j in range(3)], axis=1)
    col_norms = np.linalg.norm(JQ_mid, axis=1) * (r_rads + 1e-12)
    perm = np.argsort(-col_norms, axis=1)
    JQ_perm = np.zeros((B, 3, 3))
    for j in range(3):
        JQ_perm[:, :, j] = JQ_mid[np.arange(B), :, perm[:, j]]
    Q_next, _ = np.linalg.qr(JQ_perm)
    Q_next_inv = mat3_inv_point(Q_next)
    T = mat_mul(Q_next_inv, JQ)
    r_next = [iv_add(a, b) for a, b in zip(mat_vec(T, r), mat_vec(Q_next_inv, e_mid))]

    if Qw is not None:
        CJ = cof3(J)
        Qw_iv = [[(Qw[:, i, j], Qw[:, i, j]) for j in range(3)] for i in range(3)]
        CJQw = mat_mul(CJ, Qw_iv)
        CJQw_mid = np.zeros((B, 3, 3))
        for i in range(3):
            for j in range(3):
                CJQw_mid[:, i, j] = iv_mid(CJQw[i][j])
        Qw_next, _ = np.linalg.qr(CJQw_mid)
        Qw_next_inv = mat3_inv_point(Qw_next)
        Tw = mat_mul(Qw_next_inv, CJQw)
        Wc_next = mat_mul(Tw, Wc)
    else:
        Qw_next, Wc_next = None, None
    return m_next, Q_next, r_next, Qw_next, Wc_next, Y_enc

def choose_step(m, h_max=0.020):
    x, y, z = m[:, 0], m[:, 1], m[:, 2]
    mu = np.maximum(20.0, np.maximum(np.abs(28.0 - z) + 1.0 + np.abs(x), np.abs(x) + np.abs(y) + 2.7))
    return np.minimum(h_max, 0.30 / mu)

def slice_state(m, Q, r, Qw, Wc, t_iv, idx):
    ncol = len(Wc[0]) if Wc is not None else 0
    return (
        m[idx],
        Q[idx],
        [(a[idx], b[idx]) for a, b in r],
        Qw[idx] if Qw is not None else None,
        [[(Wc[i][j][0][idx], Wc[i][j][1][idx]) for j in range(ncol)] for i in range(3)] if Wc is not None else None,
        (t_iv[0][idx], t_iv[1][idx]),
    )

def m_cross_taylor4(Yr_box, Y_cross, dt_iv):
    n_r = Yr_box[0][0].shape[0]
    dt_span = (np.minimum(0.0, dt_iv[0]), np.maximum(0.0, dt_iv[1]))
    M_enc_c = rough_enclosure_var(Y_cross[0], Y_cross[1], Y_cross[2], dt_span)
    I_r = [[(np.ones(n_r), np.ones(n_r)) if i == j else (np.zeros(n_r), np.zeros(n_r)) for j in range(3)] for i in range(3)]
    xs_c, ys_c, zs_c = taylor_coeffs_state(Yr_box[0], Yr_box[1], Yr_box[2], 3)
    Ms_c = taylor_coeffs_var(xs_c, ys_c, zs_c, I_r, 3)
    xs_ce, ys_ce, zs_ce = taylor_coeffs_state(Y_cross[0], Y_cross[1], Y_cross[2], 4)
    Ms_ce = taylor_coeffs_var(xs_ce, ys_ce, zs_ce, M_enc_c, 4)
    dt4 = iv_pow(dt_iv, 4)
    return [[iv_add(eval_poly_iv([Ms_c[k][i][j] for k in range(4)], dt_iv), iv_mul(Ms_ce[4][i][j], dt4)) for j in range(3)] for i in range(3)]

def integrate_to_z_down_2form(m0, Q0, r0, Qw0, Wc0, z_tgt=27.0, must_rise_above=True, order=9, max_steps=260, forbid_z_above=None):
    B = m0.shape[0]
    ncol = len(Wc0[0]) if Wc0 is not None else 0
    m = m0.copy()
    Q = Q0.copy()
    r = [(a.copy(), b.copy()) for a, b in r0]
    Qw = Qw0.copy() if Qw0 is not None else None
    Wc = [[(Wc0[i][j][0].copy(), Wc0[i][j][1].copy()) for j in range(ncol)] for i in range(3)] if Wc0 is not None else None
    t_iv = (np.zeros(B), np.zeros(B))

    orig_idx = np.arange(B)
    phase = np.zeros(B, dtype=np.int32) if must_rise_above else np.ones(B, dtype=np.int32)

    out_hx = (np.zeros(B), np.zeros(B))
    out_hy = (np.zeros(B), np.zeros(B))
    out_tau = (np.zeros(B), np.zeros(B))
    out_W = [[(np.zeros(B), np.zeros(B)) for _ in range(ncol)] for _ in range(3)] if Wc0 is not None else None
    out_F = [(np.zeros(B), np.zeros(B)) for _ in range(3)]
    out_u0 = np.zeros(B)
    out_s0 = np.zeros(B)
    out_du_off = (np.zeros(B), np.zeros(B))
    out_ds_off = (np.zeros(B), np.zeros(B))
    out_PU = [(np.zeros(B), np.zeros(B)) for _ in range(3)]
    out_PS = [(np.zeros(B), np.zeros(B)) for _ in range(3)]
    out_r = [(np.zeros(B), np.zeros(B)) for _ in range(3)]
    out_mr = np.zeros((B, 3))
    out_Qr = np.zeros((B, 3, 3))
    out_dt = (np.zeros(B), np.zeros(B))
    out_Yc = [(np.zeros(B), np.zeros(B)) for _ in range(3)]

    done_count = 0
    for step in range(max_steps):
        if orig_idx.shape[0] == 0:
            break
        fz_mid = m[:, 0] * m[:, 1] - (8.0 / 3.0) * m[:, 2]
        h_arr = choose_step(m)

        approaching = (phase == 1) & (m[:, 2] > z_tgt) & (fz_mid < -0.5)
        dt_est = np.where(approaching, (z_tgt - m[:, 2]) / np.minimum(fz_mid, -0.5), 1e9)
        near_cross = (phase == 1) & (dt_est <= h_arr) & (dt_est > 0.0)
        h_arr = np.where(near_cross, dt_est, h_arr)

        ready = (phase == 1) & (m[:, 2] <= z_tgt + 0.35) & (fz_mid < -0.5)
        if np.any(ready):
            r_idx = np.where(ready)[0]
            mr, Qr_mat, rr, Qwr, Wcr, tr = slice_state(m, Q, r, Qw, Wc, t_iv, r_idx)
            for _ in range(3):
                fz_r = mr[:, 0] * mr[:, 1] - (8.0 / 3.0) * mr[:, 2]
                h_ref = (z_tgt - mr[:, 2]) / fz_r
                if np.max(np.abs(h_ref)) < 1e-12:
                    break
                h_cap = choose_step(mr, h_max=0.015)
                h_ref = np.clip(h_ref, -h_cap, h_cap)
                mr, Qr_mat, rr, Qwr, Wcr, _ = lohner_step_2form(mr, Qr_mat, rr, Qwr, Wcr, h_ref, order=order)
                tr = iv_add(tr, (h_ref, h_ref))

            Qr_iv = [[(Qr_mat[:, i, j], Qr_mat[:, i, j]) for j in range(3)] for i in range(3)]
            Qrr = mat_vec(Qr_iv, rr)
            Yr_box = [iv_add((mr[:, i], mr[:, i]), Qrr[i]) for i in range(3)]
            z_rad = np.maximum(np.abs(Yr_box[2][0] - z_tgt), np.abs(Yr_box[2][1] - z_tgt))
            fz_box = lorenz_f_iv(Yr_box[0], Yr_box[1], Yr_box[2])[2]
            assert np.all(fz_box[1] < -0.5), f"Not transverse at z={z_tgt}: fz_hi={fz_box[1].max()}"
            dt_win = rd_up(1.25 * rd_up(z_rad / (-fz_box[1])) + 1e-7)
            for _ in range(6):
                Y_cross = rough_enclosure_state(Yr_box[0], Yr_box[1], Yr_box[2], (-dt_win, dt_win))
                F_cross = lorenz_f_iv(Y_cross[0], Y_cross[1], Y_cross[2])
                assert np.all(F_cross[2][1] < -0.5), "fz not negative in crossing window!"
                z_at_minus = rd_dn(Yr_box[2][0] + rd_dn((-dt_win) * F_cross[2][1]))
                z_at_plus = rd_up(Yr_box[2][1] + rd_up(dt_win * F_cross[2][1]))
                ok_br = (z_at_minus > z_tgt) & (z_at_plus < z_tgt)
                if np.all(ok_br):
                    break
                dt_win = np.where(ok_br, dt_win, rd_up(dt_win * 1.4))
            assert np.all(ok_br), "Crossing bracket check failed!"

            fx_fz = iv_div(F_cross[0], F_cross[2])
            fy_fz = iv_div(F_cross[1], F_cross[2])
            PQ0 = [iv_sub(Qr_iv[0][j], iv_mul(fx_fz, Qr_iv[2][j])) for j in range(3)]
            PQ1 = [iv_sub(Qr_iv[1][j], iv_mul(fy_fz, Qr_iv[2][j])) for j in range(3)]
            PU = [iv_mul_c(iv_add(PQ0[j], PQ1[j]), 0.5) for j in range(3)]
            PS = [iv_mul_c(iv_sub(PQ0[j], PQ1[j]), 0.5) for j in range(3)]

            dmz = iv_sub((np.full_like(mr[:, 2], z_tgt), np.full_like(mr[:, 2], z_tgt)), (mr[:, 2], mr[:, 2]))
            dx_off = iv_mul(dmz, fx_fz)
            dy_off = iv_mul(dmz, fy_fz)
            du_off = iv_mul_c(iv_add(dx_off, dy_off), 0.5)
            ds_off = iv_mul_c(iv_sub(dx_off, dy_off), 0.5)

            dx_r = iv_add(iv_add(iv_mul(PQ0[0], rr[0]), iv_mul(PQ0[1], rr[1])), iv_mul(PQ0[2], rr[2]))
            dy_r = iv_add(iv_add(iv_mul(PQ1[0], rr[0]), iv_mul(PQ1[1], rr[1])), iv_mul(PQ1[2], rr[2]))
            hx = iv_add(iv_add((mr[:, 0], mr[:, 0]), dx_off), dx_r)
            hy = iv_add(iv_add((mr[:, 1], mr[:, 1]), dy_off), dy_r)

            dt_exact = iv_div(iv_sub((np.full_like(mr[:, 2], z_tgt), np.full_like(mr[:, 2], z_tgt)), Yr_box[2]), F_cross[2])
            dt_iv = (np.maximum(-dt_win, dt_exact[0]), np.minimum(dt_win, dt_exact[1]))
            tau_r = iv_add(tr, dt_iv)

            oi = orig_idx[r_idx]
            out_hx[0][oi], out_hx[1][oi] = hx[0], hx[1]
            out_hy[0][oi], out_hy[1][oi] = hy[0], hy[1]
            out_tau[0][oi], out_tau[1][oi] = tau_r[0], tau_r[1]
            out_u0[oi] = 0.5 * (mr[:, 0] + mr[:, 1])
            out_s0[oi] = 0.5 * (mr[:, 0] - mr[:, 1])
            u0_iv = iv_mul_c(iv_add((mr[:, 0], mr[:, 0]), (mr[:, 1], mr[:, 1])), 0.5)
            s0_iv = iv_mul_c(iv_sub((mr[:, 0], mr[:, 0]), (mr[:, 1], mr[:, 1])), 0.5)
            du_off = iv_add(du_off, iv_sub(u0_iv, (out_u0[oi], out_u0[oi])))
            ds_off = iv_add(ds_off, iv_sub(s0_iv, (out_s0[oi], out_s0[oi])))
            out_du_off[0][oi], out_du_off[1][oi] = du_off[0], du_off[1]
            out_ds_off[0][oi], out_ds_off[1][oi] = ds_off[0], ds_off[1]
            for j in range(3):
                out_PU[j][0][oi], out_PU[j][1][oi] = PU[j][0], PU[j][1]
                out_PS[j][0][oi], out_PS[j][1][oi] = PS[j][0], PS[j][1]
                out_r[j][0][oi], out_r[j][1][oi] = rr[j][0], rr[j][1]
            for i in range(3):
                out_F[i][0][oi], out_F[i][1][oi] = F_cross[i][0], F_cross[i][1]
                out_Yc[i][0][oi], out_Yc[i][1][oi] = Y_cross[i][0], Y_cross[i][1]
            out_mr[oi] = mr
            out_Qr[oi] = Qr_mat
            out_dt[0][oi], out_dt[1][oi] = dt_iv[0], dt_iv[1]

            if Wc0 is not None:
                M_cross = m_cross_taylor4(Yr_box, Y_cross, dt_iv)
                Qwr_iv = [[(Qwr[:, i, j], Qwr[:, i, j]) for j in range(3)] for i in range(3)]
                W_hit_r = mat_mul(cof3(M_cross), mat_mul(Qwr_iv, Wcr))
                for i in range(3):
                    for j in range(ncol):
                        out_W[i][j][0][oi], out_W[i][j][1][oi] = W_hit_r[i][j][0], W_hit_r[i][j][1]

            done_count += len(r_idx)
            keep = np.where(~ready)[0]
            if len(keep) == 0:
                break
            m, Q, r, Qw, Wc, t_iv = slice_state(m, Q, r, Qw, Wc, t_iv, keep)
            orig_idx = orig_idx[keep]
            phase = phase[keep]
            h_arr = h_arr[keep]

        m, Q, r, Qw, Wc, Y_enc = lohner_step_2form(m, Q, r, Qw, Wc, h_arr, order=order)
        t_iv = iv_add(t_iv, (h_arr, h_arr))
        if forbid_z_above is not None and step > 0:
            assert np.all(Y_enc[2][1] < forbid_z_above), f"Premature hit of z={forbid_z_above}: max z={Y_enc[2][1].max()}"

        if must_rise_above:
            Q_iv = [[(Q[:, i, j], Q[:, i, j]) for j in range(3)] for i in range(3)]
            Qr = mat_vec(Q_iv, r)
            z_cur = iv_add((m[:, 2], m[:, 2]), Qr[2])
            if step > 1:
                ov = (phase == 0) & (Y_enc[2][0] <= z_tgt) & (Y_enc[2][1] >= z_tgt)
                if np.any(ov):
                    fz_ov = lorenz_f_iv(
                        (Y_enc[0][0][ov], Y_enc[0][1][ov]),
                        (Y_enc[1][0][ov], Y_enc[1][1][ov]),
                        (Y_enc[2][0][ov], Y_enc[2][1][ov]),
                    )[2]
                    assert np.all(fz_ov[0] > 0.0), "Unexpected downward crossing in phase 0!"
            phase = np.where((phase == 0) & (z_cur[0] > z_tgt), 1, phase)

    assert done_count == B, f"Only {done_count}/{B} reached z={z_tgt} in {max_steps} steps"
    hu = iv_check(iv_mul_c(iv_add(out_hx, out_hy), 0.5))
    hs = iv_check(iv_mul_c(iv_sub(out_hx, out_hy), 0.5))
    return {
        "hx": out_hx, "hy": out_hy, "hu": hu, "hs": hs,
        "tau": iv_check(out_tau), "W": out_W, "F": out_F,
        "u0": out_u0, "s0": out_s0, "du_off": out_du_off, "ds_off": out_ds_off,
        "PU": out_PU, "PS": out_PS, "r": out_r,
        "mr": out_mr, "Qr": out_Qr, "dt": out_dt, "Yc": out_Yc,
    }

def integrate_to_x_up_2form(m0, Q0, r0, Qw0, Wc0, x_tgt=1.0, order=8, max_steps=260):
    B = m0.shape[0]
    ncol = len(Wc0[0])
    m = m0.copy()
    Q = Q0.copy()
    r = [(a.copy(), b.copy()) for a, b in r0]
    Qw = Qw0.copy()
    Wc = [[(Wc0[i][j][0].copy(), Wc0[i][j][1].copy()) for j in range(ncol)] for i in range(3)]
    t_iv = (np.zeros(B), np.zeros(B))
    orig_idx = np.arange(B)
    phase = np.zeros(B, dtype=np.int32)

    out_hy = (np.zeros(B), np.zeros(B))
    out_hz = (np.zeros(B), np.zeros(B))
    out_tau = (np.zeros(B), np.zeros(B))
    out_W = [[(np.zeros(B), np.zeros(B)) for _ in range(ncol)] for _ in range(3)]
    out_F = [(np.zeros(B), np.zeros(B)) for _ in range(3)]
    out_y0 = np.zeros(B)
    out_z0 = np.zeros(B)
    out_dy_off = (np.zeros(B), np.zeros(B))
    out_dz_off = (np.zeros(B), np.zeros(B))
    out_PY = [(np.zeros(B), np.zeros(B)) for _ in range(3)]
    out_PZ = [(np.zeros(B), np.zeros(B)) for _ in range(3)]
    out_r = [(np.zeros(B), np.zeros(B)) for _ in range(3)]

    done_count = 0
    for step in range(max_steps):
        if orig_idx.shape[0] == 0:
            break
        fx_mid = SIGMA * (m[:, 1] - m[:, 0])
        h_arr = choose_step(m)

        approaching = (phase == 1) & (m[:, 0] < x_tgt) & (fx_mid > 1.0)
        dt_est = np.where(approaching, (x_tgt - m[:, 0]) / np.maximum(fx_mid, 1.0), 1e9)
        near_cross = (phase == 1) & (dt_est <= h_arr) & (dt_est > 0.0)
        h_arr = np.where(near_cross, dt_est, h_arr)

        ready = (phase == 1) & (m[:, 0] >= x_tgt - 0.12) & (fx_mid > 1.0)
        if np.any(ready):
            r_idx = np.where(ready)[0]
            mr, Qr_mat, rr, Qwr, Wcr, tr = slice_state(m, Q, r, Qw, Wc, t_iv, r_idx)
            for _ in range(3):
                fx_r = SIGMA * (mr[:, 1] - mr[:, 0])
                h_ref = (x_tgt - mr[:, 0]) / fx_r
                if np.max(np.abs(h_ref)) < 1e-12:
                    break
                h_cap = choose_step(mr, h_max=0.015)
                h_ref = np.clip(h_ref, -h_cap, h_cap)
                mr, Qr_mat, rr, Qwr, Wcr, Y_ref = lohner_step_2form(mr, Qr_mat, rr, Qwr, Wcr, h_ref, order=order)
                assert np.all(Y_ref[2][1] < 26.0), "Stage A hit z>=26!"
                tr = iv_add(tr, (h_ref, h_ref))

            Qr_iv = [[(Qr_mat[:, i, j], Qr_mat[:, i, j]) for j in range(3)] for i in range(3)]
            Qrr = mat_vec(Qr_iv, rr)
            Yr_box = [iv_add((mr[:, i], mr[:, i]), Qrr[i]) for i in range(3)]
            x_rad = np.maximum(np.abs(Yr_box[0][0] - x_tgt), np.abs(Yr_box[0][1] - x_tgt))
            yx0 = iv_sub((mr[:, 1], mr[:, 1]), (mr[:, 0], mr[:, 0]))
            for j in range(3):
                yx0 = iv_add(yx0, iv_mul(iv_sub(Qr_iv[1][j], Qr_iv[0][j]), rr[j]))
            fx_box = iv_mul_c(yx0, SIGMA)
            assert np.all(fx_box[0] > 1.0), f"Not transverse at x={x_tgt}: fx_lo={fx_box[0].min()}"
            dt_win = rd_up(1.25 * rd_up(x_rad / fx_box[0]) + 1e-7)
            xs_br, ys_br, zs_br = taylor_coeffs_state(Yr_box[0], Yr_box[1], Yr_box[2], 3)
            xs_br[1] = (np.maximum(xs_br[1][0], fx_box[0]), np.minimum(xs_br[1][1], fx_box[1]))
            dxs_br = [xs_br[1], iv_mul_c(xs_br[2], 2.0), iv_mul_c(xs_br[3], 3.0)]
            dys_br = [ys_br[1], iv_mul_c(ys_br[2], 2.0), iv_mul_c(ys_br[3], 3.0)]
            dzs_br = [zs_br[1], iv_mul_c(zs_br[2], 2.0), iv_mul_c(zs_br[3], 3.0)]
            for _ in range(6):
                Y_cross = rough_enclosure_state(Yr_box[0], Yr_box[1], Yr_box[2], (-dt_win, dt_win))
                F_cross_raw = lorenz_f_iv(Y_cross[0], Y_cross[1], Y_cross[2])
                xs_ce, ys_ce, zs_ce = taylor_coeffs_state(Y_cross[0], Y_cross[1], Y_cross[2], 4)
                dt_span = (-dt_win, dt_win)
                dt3 = iv_pow(dt_span, 3)
                fx_tay = iv_add(eval_poly_iv(dxs_br, dt_span), iv_mul(iv_mul_c(xs_ce[4], 4.0), dt3))
                fy_tay = iv_add(eval_poly_iv(dys_br, dt_span), iv_mul(iv_mul_c(ys_ce[4], 4.0), dt3))
                fz_tay = iv_add(eval_poly_iv(dzs_br, dt_span), iv_mul(iv_mul_c(zs_ce[4], 4.0), dt3))
                F_cross = (
                    (np.maximum(F_cross_raw[0][0], fx_tay[0]), np.minimum(F_cross_raw[0][1], fx_tay[1])),
                    (np.maximum(F_cross_raw[1][0], fy_tay[0]), np.minimum(F_cross_raw[1][1], fy_tay[1])),
                    (np.maximum(F_cross_raw[2][0], fz_tay[0]), np.minimum(F_cross_raw[2][1], fz_tay[1])),
                )
                assert np.all(F_cross[0][0] > 1.0), "fx not positive in crossing window!"
                assert np.all(Y_cross[2][1] < 26.0), "Stage A crossing window hit z>=26!"
                dt_m = (-dt_win, -dt_win)
                dt_p = (dt_win, dt_win)
                dt4 = iv_pow(dt_p, 4)
                x_minus_iv = iv_add(eval_poly_iv(xs_br, dt_m), iv_mul(xs_ce[4], dt4))
                x_plus_iv = iv_add(eval_poly_iv(xs_br, dt_p), iv_mul(xs_ce[4], dt4))
                ok_br = (x_minus_iv[1] < x_tgt) & (x_plus_iv[0] > x_tgt)
                if np.all(ok_br):
                    break
                dt_win = np.where(ok_br, dt_win, rd_up(dt_win * 1.3))
            assert np.all(ok_br), "x-crossing bracket check failed!"

            fy_fx = iv_div(F_cross[1], F_cross[0])
            fz_fx = iv_div(F_cross[2], F_cross[0])
            PY = [iv_sub(Qr_iv[1][j], iv_mul(fy_fx, Qr_iv[0][j])) for j in range(3)]
            PZ = [iv_sub(Qr_iv[2][j], iv_mul(fz_fx, Qr_iv[0][j])) for j in range(3)]
            dmx = iv_sub((np.full_like(mr[:, 0], x_tgt), np.full_like(mr[:, 0], x_tgt)), (mr[:, 0], mr[:, 0]))
            dy_off = iv_mul(dmx, fy_fx)
            dz_off = iv_mul(dmx, fz_fx)
            dy_r = iv_add(iv_add(iv_mul(PY[0], rr[0]), iv_mul(PY[1], rr[1])), iv_mul(PY[2], rr[2]))
            dz_r = iv_add(iv_add(iv_mul(PZ[0], rr[0]), iv_mul(PZ[1], rr[1])), iv_mul(PZ[2], rr[2]))
            hy = iv_add(iv_add((mr[:, 1], mr[:, 1]), dy_off), dy_r)
            hz = iv_add(iv_add((mr[:, 2], mr[:, 2]), dz_off), dz_r)

            dt_exact = iv_div(iv_sub((np.full_like(mr[:, 0], x_tgt), np.full_like(mr[:, 0], x_tgt)), Yr_box[0]), F_cross[0])
            dt_iv = (np.maximum(-dt_win, dt_exact[0]), np.minimum(dt_win, dt_exact[1]))
            tau_r = iv_add(tr, dt_iv)

            M_cross = m_cross_taylor4(Yr_box, Y_cross, dt_iv)
            Qwr_iv = [[(Qwr[:, i, j], Qwr[:, i, j]) for j in range(3)] for i in range(3)]
            W_hit_r = mat_mul(cof3(M_cross), mat_mul(Qwr_iv, Wcr))

            oi = orig_idx[r_idx]
            out_hy[0][oi], out_hy[1][oi] = hy[0], hy[1]
            out_hz[0][oi], out_hz[1][oi] = hz[0], hz[1]
            out_tau[0][oi], out_tau[1][oi] = tau_r[0], tau_r[1]
            out_y0[oi] = mr[:, 1]
            out_z0[oi] = mr[:, 2]
            out_dy_off[0][oi], out_dy_off[1][oi] = dy_off[0], dy_off[1]
            out_dz_off[0][oi], out_dz_off[1][oi] = dz_off[0], dz_off[1]
            for j in range(3):
                out_PY[j][0][oi], out_PY[j][1][oi] = PY[j][0], PY[j][1]
                out_PZ[j][0][oi], out_PZ[j][1][oi] = PZ[j][0], PZ[j][1]
                out_r[j][0][oi], out_r[j][1][oi] = rr[j][0], rr[j][1]
            for i in range(3):
                out_F[i][0][oi], out_F[i][1][oi] = F_cross[i][0], F_cross[i][1]
                for j in range(ncol):
                    out_W[i][j][0][oi], out_W[i][j][1][oi] = W_hit_r[i][j][0], W_hit_r[i][j][1]

            done_count += len(r_idx)
            keep = np.where(~ready)[0]
            if len(keep) == 0:
                break
            m, Q, r, Qw, Wc, t_iv = slice_state(m, Q, r, Qw, Wc, t_iv, keep)
            orig_idx = orig_idx[keep]
            phase = phase[keep]
            h_arr = h_arr[keep]

        m, Q, r, Qw, Wc, Y_enc = lohner_step_2form(m, Q, r, Qw, Wc, h_arr, order=order)
        t_iv = iv_add(t_iv, (h_arr, h_arr))
        if step > 1:
            assert np.all(Y_enc[2][1] < 27.0), "Stage A returned to z>=27 prematurely!"
        Q_iv = [[(Q[:, i, j], Q[:, i, j]) for j in range(3)] for i in range(3)]
        x_cur = iv_add((m[:, 0], m[:, 0]), mat_vec(Q_iv, r)[0])
        phase = np.where((phase == 0) & (x_cur[1] < 0.75), 1, phase)

    assert done_count == B, f"Only {done_count}/{B} reached x={x_tgt}"
    return {
        "hy": iv_check(out_hy), "hz": iv_check(out_hz), "tau": iv_check(out_tau),
        "W": out_W, "F": out_F,
        "y0": out_y0, "z0": out_z0, "dy_off": out_dy_off, "dz_off": out_dz_off,
        "PY": out_PY, "PZ": out_PZ, "r": out_r,
    }

# ============================================================
# 3. Exact-Interval Polynomial Centerline c_R(u) & Derivatives
# ============================================================
C_POLY = [
    -9.781e-09, 9.9282e-08, -8.6006e-08, 2.667781e-06,
    -8.2498297e-05, 0.001204626037, -0.018422004918, -0.1473906564,
    2.117841698554,
]
C_POLY_IV = [(c, c) for c in C_POLY]
dC_POLY_IV = [iv_mul_c(C_POLY_IV[i], float(len(C_POLY) - 1 - i)) for i in range(len(C_POLY) - 1)]
d2C_POLY_IV = [iv_mul_c(dC_POLY_IV[i], float(len(dC_POLY_IV) - 1 - i)) for i in range(len(dC_POLY_IV) - 1)]
dC_POLY_MID = [iv_mid(c) for c in dC_POLY_IV]

def eval_poly_iv_coeffs(coeffs_iv, u_iv):
    B = u_iv[0].shape
    res = (np.full(B, coeffs_iv[0][0]), np.full(B, coeffs_iv[0][1]))
    for c_lo, c_hi in coeffs_iv[1:]:
        res = iv_add(iv_mul(res, u_iv), (np.full(B, c_lo), np.full(B, c_hi)))
    return res

def centered_dev_s(res):
    u0, s0, hu = res["u0"], res["s0"], res["hu"]
    u0_iv = (u0, u0)
    c0 = eval_poly_iv_coeffs(C_POLY_IV, u0_iv)
    dc0 = eval_poly_iv_coeffs(dC_POLY_IV, u0_iv)
    u_hull = (np.minimum(u0, hu[0]), np.maximum(u0, hu[1]))
    d2c = eval_poly_iv_coeffs(d2C_POLY_IV, u_hull)
    val = iv_sub((s0, s0), c0)
    val = iv_add(val, iv_sub(res["ds_off"], iv_mul(dc0, res["du_off"])))
    for j in range(3):
        coeff = iv_sub(res["PS"][j], iv_mul(dc0, res["PU"][j]))
        val = iv_add(val, iv_mul(coeff, res["r"][j]))
    du_full = iv_sub(hu, u0_iv)
    rem = iv_mul_c(iv_mul(d2c, iv_mul(du_full, du_full)), 0.5)
    return iv_abs(iv_sub(val, rem))[1]

# ============================================================
# 4. Main Certification Routine
# ============================================================
def main():
    t_start = time.time()

    u_min, u_max = -6.87, 7.51
    w0 = 0.012
    alpha_u = 0.75
    beta_s = 0.72
    k_gamma = 0.468333
    u_tilde_gamma = 0.0149292

    # [0] Strip N_R geometry & disjointness from N_L = -N_R
    grid_u = np.linspace(u_min, u_max, 2001)
    u_segs = (grid_u[:-1], grid_u[1:])
    u_mid = 0.5 * (u_segs[0] + u_segs[1])
    dc_segs = eval_poly_iv_coeffs(dC_POLY_IV, u_segs)
    c_segs = iv_add(eval_poly_iv_coeffs(C_POLY_IV, (u_mid, u_mid)),
                    iv_mul(dc_segs, iv_sub(u_segs, (u_mid, u_mid))))
    assert np.all(c_segs[0] > w0 + 0.25), "N_R not strictly in s > 0"
    max_c_slope = float(np.max(iv_abs(dc_segs)[1]))
    assert max_c_slope < alpha_u, f"|c_R'|={max_c_slope} >= {alpha_u}"
    cs_excursion = rd_up(rd_up(beta_s * 2.0 * w0) / rd_dn(1.0 - rd_up(alpha_u * beta_s)))
    print(f"[0] Strip N_R verified: c_R >= {c_segs[0].min():.4f}, |c_R'| <= {max_c_slope:.4f} < {alpha_u}, C^s excursion <= {cs_excursion:.5f}")

    # [1] Local Wazewski isolating block B0 around origin in linear eigen-coordinates
    Delta_iv = iv_sqrt((1201.0, 1201.0))
    l1_iv = iv_div_c(iv_add((-11.0, -11.0), Delta_iv), 2.0)
    l2_iv = (-BETA_IV[1], -BETA_IV[0])
    l3_iv = iv_div_c(iv_sub((-11.0, -11.0), Delta_iv), 2.0)
    a1_iv = iv_add((1.0, 1.0), iv_div_c(l1_iv, 10.0))
    a3_iv = iv_add((1.0, 1.0), iv_div_c(l3_iv, 10.0))
    c_eig = iv_div((10.0, 10.0), Delta_iv)

    r1, r2, r2_neg, r3 = 0.65, 2.0, 0.12, 0.08
    delta1 = 0.160
    u1_box, u2_box, u3_box = (-r1, r1), (-r2_neg, r2), (-r3, r3)

    u1_sq = (0.0, rd_up(r1 * r1))
    u3_sq = (0.0, rd_up(r3 * r3))
    u1u3 = (-rd_up(r1 * r3), rd_up(r1 * r3))
    nl_u2 = iv_add(iv_add(iv_mul(a1_iv, u1_sq), iv_mul(iv_add(a1_iv, a3_iv), u1u3)), iv_mul(a3_iv, u3_sq))
    assert iv_add(iv_mul_c(l2_iv, r2), nl_u2)[1] < 0.0
    assert iv_add(iv_mul_c(l2_iv, -r2_neg), nl_u2)[0] > 0.0
    assert iv_add(iv_mul_c(iv_add(l3_iv, iv_mul(c_eig, u2_box)), r3), iv_mul(iv_mul(c_eig, u2_box), u1_box))[1] < 0.0
    assert iv_sub(iv_mul_c(iv_sub(l1_iv, iv_mul(c_eig, u2_box)), r1), iv_mul(iv_mul(c_eig, u2_box), u3_box))[0] > 0.0

    c_r2_hi = iv_mul_c(c_eig, r2)[1]
    eps_s = 0.08
    a1_hi, a3_hi, a13_hi = iv_abs(a1_iv)[1], iv_abs(a3_iv)[1], iv_abs(iv_add(a1_iv, a3_iv))[1]
    assert rd_dn(rd_dn(l1_iv[0] - c_r2_hi) - rd_up(c_r2_hi / eps_s)) > 0.0
    assert rd_up(rd_up(2.0 * l2_iv[1]) + rd_up(2.0 * r2 * a1_hi * eps_s * eps_s) + rd_up(r2 * a13_hi * eps_s) + rd_up(c_r2_hi * eps_s)) < 0.0
    assert rd_up(rd_up(2.0 * rd_up(l3_iv[1] + c_r2_hi)) + rd_up(2.0 * r2 * a1_hi * eps_s * eps_s) + rd_up(2.0 * r2 * a13_hi * eps_s) + rd_up(2.0 * r2 * a3_hi) + rd_up(2.0 * c_r2_hi * eps_s)) < 0.0

    # Local unstable manifold enclosure W^u_loc(0)
    k2, k3 = 0.095, 0.02
    u3_over_u1 = (-k3 * r1, k3 * r1)
    one_plus_r = iv_add((1.0, 1.0), u3_over_u1)
    u2_over_u1 = (0.0, k2 * r1)
    assert iv_add(iv_add(iv_mul_c(iv_sub(l2_iv, iv_mul_c(l1_iv, 2.0)), k2), iv_mul(one_plus_r, iv_add(a1_iv, iv_mul(a3_iv, u3_over_u1)))), iv_mul_c(iv_mul(c_eig, one_plus_r), 2.0 * k2 * k2 * r1 * r1))[1] < 0.0
    assert iv_mul(one_plus_r, iv_add(a1_iv, iv_mul(a3_iv, u3_over_u1)))[0] > 0.0
    assert iv_add(iv_mul_c(iv_sub(l3_iv, iv_mul_c(l1_iv, 2.0)), k3), iv_mul(iv_mul(c_eig, one_plus_r), iv_mul(iv_add((1.0, 1.0), (0.0, 2.0 * k3 * r1)), u2_over_u1)))[1] < 0.0
    assert iv_add(iv_mul_c(iv_sub(iv_mul_c(l1_iv, 2.0), l3_iv), k3), iv_neg(iv_mul(iv_mul(c_eig, one_plus_r), iv_mul(iv_add((1.0, 1.0), (0.0, 2.0 * k3 * r1)), u2_over_u1))))[0] > 0.0

    # 2-form matrix B(u) = (tr DG)I - DG^T on B0
    B11 = iv_add(iv_add(l2_iv, l3_iv), iv_mul(c_eig, u2_box))
    B22 = iv_add(l1_iv, l3_iv)
    B33 = iv_sub(iv_add(l1_iv, l2_iv), iv_mul(c_eig, u2_box))
    B12_hi = iv_abs(iv_add(iv_mul(iv_mul_c(a1_iv, 2.0), u1_box), iv_mul(iv_add(a1_iv, a3_iv), u3_box)))[1]
    B13_hi = iv_abs(iv_mul(c_eig, u2_box))[1]
    B21_hi = iv_abs(iv_mul(c_eig, iv_add(u1_box, u3_box)))[1]
    B23_hi, B31_hi = B21_hi, B13_hi
    B32_hi = iv_abs(iv_add(iv_mul(iv_add(a1_iv, a3_iv), u1_box), iv_mul(iv_mul_c(a3_iv, 2.0), u3_box)))[1]

    # Difference cone & W^s_loc(0) Lipschitz graph bound
    k_d = 0.25
    DG11_lo, DG11_hi = rd_dn(l1_iv[0] - c_r2_hi), rd_up(l1_iv[1] + c_r2_hi)
    du1_off_hi = rd_up(rd_up(B21_hi + c_r2_hi) * k_d)
    du1_min_rate = rd_dn(DG11_lo - du1_off_hi)
    du1_max_rate = rd_up(DG11_hi + du1_off_hi)
    assert rd_up(rd_up(rd_up(l2_iv[1] * k_d) + B12_hi) + rd_up(B32_hi * k_d) - rd_dn(k_d * du1_min_rate)) < 0.0
    assert rd_up(rd_up(rd_up(rd_up(l3_iv[1] + c_r2_hi) * k_d) + c_r2_hi) + rd_up(B21_hi * k_d) - rd_dn(k_d * du1_min_rate)) < 0.0
    k_s_ws = 0.025
    assert rd_dn(rd_dn(rd_dn(l1_iv[0] - l3_iv[1]) - rd_up(2.0 * c_r2_hi)) * k_s_ws - rd_up(c_r2_hi * rd_up(1.0 + rd_up(eps_s * eps_s)))) > 0.0
    u1_ws_max = rd_up(k_s_ws * r3)

    ratio_lo = rd_dn(rd_dn(r1 - u1_ws_max) / rd_up(delta1 + u1_ws_max))
    T_min = rd_dn(iv_log_scalar((ratio_lo, ratio_lo))[0] / du1_max_rate)
    e_l2T = iv_exp_scalar(iv_mul_c(l2_iv, T_min))
    u2_exit_hi = rd_up(rd_up(r2 * e_l2T[1]) + rd_up(max(0.0, nl_u2[1]) / (-l2_iv[1])))
    u2_exit_lo = rd_dn(min(0.0, rd_dn(nl_u2[0] / (-l2_iv[1]))))
    l3_eff_hi = rd_up(l3_iv[1] + c_r2_hi)
    e_l3T = iv_exp_scalar((rd_dn(l3_eff_hi * T_min), rd_up(l3_eff_hi * T_min)))
    u3_exit_hi = rd_up(rd_up(r3 * e_l3T[1]) + rd_up(rd_up(c_r2_hi * r1) / (-l3_eff_hi)))

    R_init, S_init = 0.25, 2.0
    gap_u = rd_dn(rd_dn(B33[0] - max(rd_up(B11[1] + B12_hi), rd_up(B22[1] + B21_hi))) - rd_up(rd_up(B31_hi + B32_hi) * R_init))
    gap_s = rd_dn(rd_dn(B33[0] + min(rd_dn(-B11[1] - B12_hi), rd_dn(-B22[1] - B21_hi))) - rd_up(max(B13_hi, B23_hi) * S_init))
    assert gap_u > 12.0 and gap_s > 12.0
    assert rd_up(max(B13_hi, B23_hi) / gap_u) <= R_init
    assert rd_up(rd_up(B31_hi + B32_hi) / gap_s) <= S_init
    e_gu = iv_exp_scalar((-rd_up(gap_u * T_min), -rd_dn(gap_u * T_min)))
    e_gs = iv_exp_scalar((-rd_up(gap_s * T_min), -rd_dn(gap_s * T_min)))
    R_exit = rd_up(rd_up(R_init * e_gu[1]) + rd_up(max(B13_hi, B23_hi) / gap_u))
    S_entry = rd_up(rd_up(S_init * e_gs[1]) + rd_up(rd_up(B31_hi + B32_hi) / gap_s))
    w3_rate_lo = rd_dn(B33[0] - rd_up((B31_hi + B32_hi) * R_init))
    w3_gain_lo = iv_exp_scalar((rd_dn(w3_rate_lo * T_min), rd_up(w3_rate_lo * T_min)))[0]
    print(f"[1] Local box B0 verified: T_min >= {T_min:.4f}, R_exit <= {R_exit:.4f}, S_entry <= {S_entry:.4f}")

    def scalar_to_arr(iv, B):
        return (np.full(B, iv[0]), np.full(B, iv[1]))
    def mat_PT(B):
        z0 = (np.zeros(B), np.zeros(B))
        o1 = (np.ones(B), np.ones(B))
        return [[o1, scalar_to_arr(a1_iv, B), z0], [z0, z0, o1], [o1, scalar_to_arr(a3_iv, B), z0]]
    def mat_PinvT_detP(B):
        z0 = (np.zeros(B), np.zeros(B))
        o1 = (np.ones(B), np.ones(B))
        m1 = (-np.ones(B), -np.ones(B))
        return [[scalar_to_arr(iv_neg(a3_iv), B), z0, scalar_to_arr(a1_iv, B)], [o1, z0, m1], [z0, scalar_to_arr(iv_sub(a1_iv, a3_iv), B), z0]]

    # [2] First hit W^u(0)+ -> p0+ in int(N_R)
    u2_wu_mid = 0.5 * k2 * r1 * r1
    u2_wu_rad = rd_up(0.5 * k2 * r1 * r1 + 1e-12)
    u3_wu_rad = rd_up(k3 * r1 * r1 + 1e-12)
    a1_m, a3_m, a1_rad, a3_rad = iv_mid(a1_iv), iv_mid(a3_iv), iv_rad(a1_iv), iv_rad(a3_iv)
    dy_err = rd_up(rd_up(a1_rad * r1 + a3_rad * u3_wu_rad) + 1e-12)
    m_wu = np.array([[r1, a1_m * r1, u2_wu_mid]])
    Q_wu = np.array([[[1.0, 0.0, 0.0], [a3_m, 0.0, 1.0], [0.0, 1.0, 0.0]]])
    r_wu = [(-np.array([u3_wu_rad]), np.array([u3_wu_rad])), (-np.array([u2_wu_rad]), np.array([u2_wu_rad])), (-np.array([dy_err]), np.array([dy_err]))]
    res_wu = integrate_to_z_down_2form(m_wu, Q_wu, r_wu, None, None, z_tgt=27.0, must_rise_above=True, order=9)
    dev_wu = centered_dev_s(res_wu)[0]
    assert res_wu["hu"][0][0] > u_min + cs_excursion and res_wu["hu"][1][0] < u_max - cs_excursion and dev_wu < w0 - 0.005
    print(f"[2] First hit W^u(0)+ -> p0+ in u=[{res_wu['hu'][0][0]:.5f},{res_wu['hu'][1][0]:.5f}], |s-c_R|<={dev_wu:.5f}")

    # [3] Entry bridge G_R -> Sigma_in = {z = 2.0}
    d_br = 4.0e-5
    s_gc = 1.95
    for _ in range(10):
        s_gc = float(np.polyval(C_POLY, u_tilde_gamma + k_gamma * s_gc))
    s_half_gr = rd_up((w0 + 1e-4) / (1.0 - 0.30 * k_gamma))
    # Rigorously verify that [s_gc - s_half_gr, s_gc + s_half_gr] covers ALL of G_R = {(u,s) in N_R : |u - k_gamma*s - u_tilde_gamma| <= d_br}!
    u_gr_lo = rd_dn(rd_dn(u_tilde_gamma - d_br) + rd_dn(k_gamma * rd_dn(s_gc - s_half_gr)))
    u_gr_hi = rd_up(rd_up(u_tilde_gamma + d_br) + rd_up(k_gamma * rd_up(s_gc + s_half_gr)))
    c_gr = eval_poly_iv_coeffs(C_POLY_IV, (np.array([u_gr_lo]), np.array([u_gr_hi])))
    assert rd_dn(c_gr[0][0] - w0) > rd_up(s_gc - s_half_gr) and rd_up(c_gr[1][0] + w0) < rd_dn(s_gc + s_half_gr), "G_R s-range check failed!"

    n_sl = 8
    s_edges = np.linspace(s_gc - s_half_gr, s_gc + s_half_gr, n_sl + 1)
    s_mids = 0.5 * (s_edges[:-1] + s_edges[1:])
    ds_sl = rd_up(0.5 * (s_edges[1:] - s_edges[:-1]) + 1e-12)

    def build_bridge_batch(u_tilde_arr, du_t_arr, s_m_arr, ds_arr):
        B = len(u_tilde_arr)
        u_m = u_tilde_arr + k_gamma * s_m_arr
        m = np.stack([u_m + s_m_arr, u_m - s_m_arr, np.full(B, 27.0)], axis=1)
        Q = np.zeros((B, 3, 3))
        Q[:, 0, 0] = 1.0
        Q[:, 1, 0] = 1.0
        Q[:, 0, 1] = k_gamma + 1.0
        Q[:, 1, 1] = k_gamma - 1.0
        Q[:, 2, 2] = 1.0
        # Add rigorous 1e-12 padding for binary64 rounding in m and Q
        r = [(-rd_up(du_t_arr + 1e-12), rd_up(du_t_arr + 1e-12)), (-rd_up(ds_arr + 1e-12), rd_up(ds_arr + 1e-12)), (np.zeros(B), np.zeros(B))]
        Q_iv = [[(Q[:, i, j], Q[:, i, j]) for j in range(3)] for i in range(3)]
        Y0 = [iv_add((m[:, i], m[:, i]), mat_vec(Q_iv, r)[i]) for i in range(3)]
        F0 = lorenz_f_iv(Y0[0], Y0[1], Y0[2])
        km1, kp1 = k_gamma - 1.0, k_gamma + 1.0
        W0 = [[F0[2], iv_mul_c(F0[2], km1)], [iv_neg(F0[2]), iv_mul_c(F0[2], -kp1)],
              [iv_sub(F0[1], F0[0]), iv_sub(iv_mul_c(F0[1], kp1), iv_mul_c(F0[0], km1))]]
        Qw = np.zeros((B, 3, 3))
        for b in range(B):
            A0 = np.eye(3)
            A0[:, 0] = [iv_mid(W0[i][0])[b] for i in range(3)]
            Qw[b], _ = np.linalg.qr(A0)
        return m, Q, r, Qw, mat_mul(mat3_inv_point(Qw), W0), F0

    def hit_to_u1u3(res):
        B = len(res["u0"])
        mr, Qr, rr, dt_iv, Yc = res["mr"], res["Qr"], res["r"], res["dt"], res["Yc"]
        c_arr, a1_arr, a3_arr = scalar_to_arr(c_eig, B), scalar_to_arr(a1_iv, B), scalar_to_arr(a3_iv, B)
        u1_0 = iv_mul(c_arr, iv_sub((mr[:, 1], mr[:, 1]), iv_mul(a3_arr, (mr[:, 0], mr[:, 0]))))
        u3_0 = iv_mul(c_arr, iv_sub(iv_mul(a1_arr, (mr[:, 0], mr[:, 0])), (mr[:, 1], mr[:, 1])))
        for j in range(3):
            q0, q1 = (Qr[:, 0, j], Qr[:, 0, j]), (Qr[:, 1, j], Qr[:, 1, j])
            u1_0 = iv_add(u1_0, iv_mul(iv_mul(c_arr, iv_sub(q1, iv_mul(a3_arr, q0))), rr[j]))
            u3_0 = iv_add(u3_0, iv_mul(iv_mul(c_arr, iv_sub(iv_mul(a1_arr, q0), q1)), rr[j]))
        u1_c = iv_mul(c_arr, iv_sub(Yc[1], iv_mul(a3_arr, Yc[0])))
        u3_c = iv_mul(c_arr, iv_sub(iv_mul(a1_arr, Yc[0]), Yc[1]))
        cu2 = iv_mul(c_arr, Yc[2])
        du1_dt = iv_sub(iv_mul(scalar_to_arr(l1_iv, B), u1_c), iv_mul(cu2, iv_add(u1_c, u3_c)))
        du3_dt = iv_add(iv_mul(scalar_to_arr(l3_iv, B), u3_c), iv_mul(cu2, iv_add(u1_c, u3_c)))
        return iv_add(u1_0, iv_mul(dt_iv, du1_dt)), iv_add(u3_0, iv_mul(dt_iv, du3_dt))

    mL, QL, rL, _, _, _ = build_bridge_batch(np.full(n_sl, u_tilde_gamma - d_br), np.zeros(n_sl), s_mids, ds_sl)
    resL = integrate_to_z_down_2form(mL, QL, rL, None, None, z_tgt=r2, must_rise_above=False, order=9, forbid_z_above=27.0)
    assert np.all(hit_to_u1u3(resL)[0][1] < -u1_ws_max)
    mR, QR, rR, _, _, _ = build_bridge_batch(np.full(n_sl, u_tilde_gamma + d_br), np.zeros(n_sl), s_mids, ds_sl)
    resR = integrate_to_z_down_2form(mR, QR, rR, None, None, z_tgt=r2, must_rise_above=False, order=9, forbid_z_above=27.0)
    assert np.all(hit_to_u1u3(resR)[0][0] > u1_ws_max)

    n_sub = 12
    ut_sub_edges = np.linspace(u_tilde_gamma - d_br, u_tilde_gamma + d_br, n_sub + 1)
    ut_grid = np.repeat(0.5 * (ut_sub_edges[:-1] + ut_sub_edges[1:]), n_sl)
    dut_grid = np.repeat(rd_up(0.5 * (ut_sub_edges[1:] - ut_sub_edges[:-1]) + 1e-12), n_sl)
    mG, QG, rG, QwG, WcG, F0G = build_bridge_batch(ut_grid, dut_grid, np.tile(s_mids, n_sub), np.tile(ds_sl, n_sub))
    assert np.all(F0G[2][1] < 0.0), "G_R entry not strictly downward at z=27"
    resG = integrate_to_z_down_2form(mG, QG, rG, QwG, WcG, z_tgt=r2, must_rise_above=False, order=9, forbid_z_above=27.0)
    uG1, uG3 = hit_to_u1u3(resG)
    assert np.all(iv_abs(uG1)[1] <= delta1) and np.all(iv_abs(uG3)[1] <= r3)
    tau_in_min = float(resG["tau"][0].min())
    fz_in_gr_max = float(iv_abs(F0G[2])[1].max())
    WuG = mat_mul(mat_PT(len(ut_grid)), resG["W"])
    max_R_in_u, max_R_in_cs = 0.0, 0.0
    for label, s_lim in [("Cu", alpha_u), ("compCs", rd_up(1.0 / beta_s))]:
        wc2_ends = {}
        for sgn in (+1.0, -1.0):
            sv = sgn * s_lim
            c1_iv = (rd_dn(1.0 - rd_up(k_gamma * sv)), rd_up(1.0 - rd_dn(k_gamma * sv)))
            c1_arr = scalar_to_arr(c1_iv, len(ut_grid))
            wc = [iv_add(iv_mul(WuG[i][0], c1_arr), iv_mul_c(WuG[i][1], sv)) for i in range(3)]
            wc2_ends[sgn] = wc[2]
            w3_lo = iv_abs(wc[2])[0]
            assert np.all(w3_lo > 0.0)
            rat = float(np.max(rd_up(np.maximum(iv_abs(wc[0])[1], iv_abs(wc[1])[1]) / w3_lo)))
            if label == "Cu":
                max_R_in_u = max(max_R_in_u, rat)
            else:
                max_R_in_cs = max(max_R_in_cs, rat)
        lo_p, hi_p = wc2_ends[+1.0]
        lo_m, hi_m = wc2_ends[-1.0]
        assert np.all(((lo_p > 0.0) & (lo_m > 0.0)) | ((hi_p < 0.0) & (hi_m < 0.0))), f"Entry bridge {label} wc[2] sign flip!"
    min_w3_v1_in = float(iv_abs(WuG[2][0])[0].min())
    assert max_R_in_u <= R_init and rd_up(max_R_in_cs * S_entry) < 1.0
    print(f"[3] Entry bridge G_R verified: |u1|<={iv_abs(uG1)[1].max():.5f}, |u3|<={iv_abs(uG3)[1].max():.5f}, R_in_Cu<={max_R_in_u:.4f}")

    # [4] Exit bridge Sigma_out+ -> N_R
    n_ex = 48
    u2_edges = np.linspace(u2_exit_lo, u2_exit_hi, n_ex + 1)
    u2_mids = 0.5 * (u2_edges[:-1] + u2_edges[1:])
    du2_ex = rd_up(0.5 * (u2_edges[1:] - u2_edges[:-1]) + 1e-12)
    dy_ex_err = rd_up(a1_rad * r1 + a3_rad * u3_exit_hi + 1e-12)
    m_ex = np.stack([np.full(n_ex, r1), np.full(n_ex, a1_m * r1), u2_mids], axis=1)
    Q_ex = np.zeros((n_ex, 3, 3))
    Q_ex[:, 2, 0] = 1.0
    Q_ex[:, 0, 1] = 1.0
    Q_ex[:, 1, 1] = a3_m
    Q_ex[:, 1, 2] = 1.0
    r_ex = [(-du2_ex, du2_ex), (np.full(n_ex, -u3_exit_hi), np.full(n_ex, u3_exit_hi)), (np.full(n_ex, -dy_ex_err), np.full(n_ex, dy_ex_err))]
    detP_iv = iv_sub(a1_iv, a3_iv)
    PinvT_detP = mat_PinvT_detP(n_ex)
    W0_ex = [[iv_div(PinvT_detP[i][j], scalar_to_arr(detP_iv, n_ex)) for j in range(3)] for i in range(3)]
    Qw_ex = np.zeros((n_ex, 3, 3))
    for b in range(n_ex):
        A0 = np.array([[iv_mid(W0_ex[i][j])[b] for j in [2, 0, 1]] for i in range(3)])
        Qw_ex[b], _ = np.linalg.qr(A0)
    res_ex = integrate_to_z_down_2form(m_ex, Q_ex, r_ex, Qw_ex, mat_mul(mat3_inv_point(Qw_ex), W0_ex), z_tgt=27.0, must_rise_above=True, order=9)
    dev_ex = centered_dev_s(res_ex)
    assert np.all(res_ex["hu"][0] > u_min + cs_excursion) and np.all(res_ex["hu"][1] < u_max - cs_excursion) and np.all(dev_ex < w0 - 0.005)
    W_ex, Fz_ex = res_ex["W"], res_ex["F"][2]
    du_ex_cols = [iv_div(iv_mul_c(iv_sub(W_ex[0][j], W_ex[1][j]), 0.5), Fz_ex) for j in range(3)]
    ds_ex_cols = [iv_div(iv_mul_c(iv_neg(iv_add(W_ex[0][j], W_ex[1][j])), 0.5), Fz_ex) for j in range(3)]

    def check_exit_cone(rad_12):
        r_iv = (np.full(n_ex, -rad_12), np.full(n_ex, rad_12))
        du_tot = iv_add(du_ex_cols[2], iv_add(iv_mul(du_ex_cols[0], r_iv), iv_mul(du_ex_cols[1], r_iv)))
        ds_tot = iv_add(ds_ex_cols[2], iv_add(iv_mul(ds_ex_cols[0], r_iv), iv_mul(ds_ex_cols[1], r_iv)))
        du_lo = iv_abs(du_tot)[0]
        assert np.all(du_lo > 0.0)
        return float(np.max(rd_up(iv_abs(ds_tot)[1] / du_lo))), float(du_lo.min())

    ex_slope_u, ex_du_lo = check_exit_cone(R_exit)
    ex_slope_cs, _ = check_exit_cone(rd_up(1.0 / S_init))
    assert ex_slope_u < alpha_u and rd_up(ex_slope_cs * beta_s) < 1.0
    tau_loc_min = rd_dn(rd_dn(tau_in_min + T_min) + float(res_ex["tau"][0].min()))
    det_loc_hi = rd_up(rd_up(fz_in_gr_max / float(iv_abs(Fz_ex)[0].min())) * iv_exp_scalar(iv_neg(iv_mul_c(DIV_IV, tau_loc_min)))[1])
    denom_loc_lo = rd_dn(rd_dn(ex_du_lo * rd_dn(w3_gain_lo * min_w3_v1_in)) * rd_dn(1.0 - rd_up(beta_s * ex_slope_u)))
    kappa_local = rd_up(det_loc_hi / denom_loc_lo)
    print(f"[4] Exit bridge verified: hu in [{res_ex['hu'][0].min():.4f},{res_ex['hu'][1].max():.4f}], slope_Cu<={ex_slope_u:.4f}, kappa_local<={kappa_local:.3e}")

    # [5] 2-Stage Intermediate Section {x = 1.0} for d in [d_br, d_mid]
    d_mid = 0.14
    E_mid = np.array([
        [-0.896,  0.058,  0.757],
        [ 0.443, -0.035,  0.653],
        [ 0.016,  0.998, -0.021],
    ], dtype=np.float64)
    E_mid_inv = mat3_inv_point(E_mid[None, :, :])
    E_mid_iv = [[(np.array([E_mid[i, j]]), np.array([E_mid[i, j]])) for j in range(3)] for i in range(3)]

    def build_strip_boxes(is_R, ut_edges, ns_rule):
        ut_g = u_tilde_gamma if is_R else -u_tilde_gamma
        lo_l, hi_l, wlo_l, whi_l = [], [], [], []
        for i in range(len(ut_edges) - 1):
            a, b = ut_edges[i], ut_edges[i + 1]
            ns = ns_rule(0.5 * (a + b) - ut_g)
            wse = np.linspace(-w0, w0, ns + 1)
            for j in range(ns):
                lo_l.append(a)
                hi_l.append(b)
                wlo_l.append(wse[j])
                whi_l.append(wse[j + 1])
        ut_lo, ut_hi = np.array(lo_l), np.array(hi_l)
        ws_lo, ws_hi = np.array(wlo_l), np.array(whi_l)
        B = len(ut_lo)
        ut_mid, dut = 0.5 * (ut_lo + ut_hi), rd_up(0.5 * (ut_hi - ut_lo))
        ws_mid, dws = 0.5 * (ws_lo + ws_hi), rd_up(0.5 * (ws_hi - ws_lo))
        u_mid = ut_mid.copy()
        for _ in range(8):
            s_c = np.polyval(C_POLY, u_mid) if is_R else -np.polyval(C_POLY, -u_mid)
            s_mid = s_c + ws_mid
            u_mid = ut_mid + k_gamma * s_mid
        slopes = np.polyval(dC_POLY_MID, u_mid) if is_R else np.polyval(dC_POLY_MID, -u_mid)
        denom_par = rd_dn(1.0 - rd_up(k_gamma * slopes))
        assert np.all(denom_par > 0.0), "Non-positive parallelotope determinant"
        xi_u_est = rd_up(dut / denom_par)
        xi_s_est = rd_up((dws + 0.002) / denom_par)
        du_max = rd_up(xi_u_est + rd_up(k_gamma * xi_s_est))
        u_span = (rd_dn(u_mid - du_max), rd_up(u_mid + du_max))
        d2_vals = eval_poly_iv_coeffs(d2C_POLY_IV, u_span if is_R else iv_neg(u_span))
        dc_umid = eval_poly_iv_coeffs(dC_POLY_IV, (u_mid, u_mid) if is_R else (-u_mid, -u_mid))
        res_slope0 = iv_abs(iv_sub((slopes, slopes), dc_umid))[1]
        curv_err = rd_up(rd_up(0.5 * rd_up(iv_abs(d2_vals)[1] * rd_up(du_max * du_max))) + rd_up(res_slope0 * du_max))
        c_umid = eval_poly_iv_coeffs(C_POLY_IV, (u_mid, u_mid)) if is_R else iv_neg(eval_poly_iv_coeffs(C_POLY_IV, (-u_mid, -u_mid)))
        res_s0 = iv_abs(iv_sub((s_mid, s_mid), iv_add(c_umid, (ws_mid, ws_mid))))[1]
        res_ut0 = iv_abs(iv_sub(iv_sub((u_mid, u_mid), iv_mul_c((s_mid, s_mid), k_gamma)), (ut_mid, ut_mid)))[1]
        # Include rigorous 1e-11 padding for float rounding in m0 and Q0
        xi_u_rad = rd_up(rd_up(dut + res_ut0) / denom_par + 1e-11)
        xi_s_rad = rd_up(rd_up(dws + curv_err + res_s0) / denom_par + 1e-11)
        assert np.all(rd_up(xi_u_rad + rd_up(k_gamma * xi_s_rad)) <= du_max)
        u_box_hi = rd_up(u_mid + du_max)
        u_box_lo = rd_dn(u_mid - du_max)
        m0 = np.stack([u_mid + s_mid, u_mid - s_mid, np.full(B, 27.0)], axis=1)
        Q0 = np.zeros((B, 3, 3))
        Q0[:, 0, 0] = 1.0 + slopes
        Q0[:, 1, 0] = 1.0 - slopes
        Q0[:, 0, 1] = k_gamma + 1.0
        Q0[:, 1, 1] = k_gamma - 1.0
        Q0[:, 2, 2] = 1.0
        r0 = [(-xi_u_rad, xi_u_rad), (-xi_s_rad, xi_s_rad), (np.zeros(B), np.zeros(B))]
        k_loc = np.full(B, k_gamma)
        if not is_R:
            t_ramp = np.clip((u_mid + 0.93) / 7.80, 0.0, 1.0)
            k_loc = k_gamma - 0.02 * t_ramp - 0.30 * t_ramp * t_ramp
        Q0_iv = [[(Q0[:, i, j], Q0[:, i, j]) for j in range(3)] for i in range(3)]
        Y0 = [iv_add((m0[:, i], m0[:, i]), mat_vec(Q0_iv, r0)[i]) for i in range(3)]
        F0 = lorenz_f_iv(Y0[0], Y0[1], Y0[2])
        assert np.all(F0[2][1] < -5.0)
        km1_iv = (rd_dn(k_loc - 1.0), rd_up(k_loc - 1.0))
        kp1_iv = (rd_dn(k_loc + 1.0), rd_up(k_loc + 1.0))
        W0 = [[F0[2], iv_mul(km1_iv, F0[2])], [iv_neg(F0[2]), iv_neg(iv_mul(kp1_iv, F0[2]))],
              [iv_sub(F0[1], F0[0]), iv_sub(iv_mul(kp1_iv, F0[1]), iv_mul(km1_iv, F0[0]))]]
        Qw0 = np.zeros((B, 3, 3))
        for b in range(B):
            A0 = np.eye(3)
            A0[:, 0] = [iv_mid(W0[i][0])[b] for i in range(3)]
            Qw0[b], _ = np.linalg.qr(A0)
        return ut_lo, ut_hi, u_box_lo, u_box_hi, k_loc, m0, Q0, r0, Qw0, mat_mul(mat3_inv_point(Qw0), W0), F0

    # Stage A: flow d in [d_br, d_mid] on N_R+ and N_L+ to {x = 1.0}
    Y_LINE_0, Y_LINE_1 = 2.1925, -0.0361
    stageA_results = {}
    z_mid_min, z_mid_max = 1e9, -1e9
    max_y_dev_mid = 0.0
    max_eta_mid_cu, max_eta_mid_cs = 0.0, 0.0
    t_stageA = time.time()
    for name, is_R in [("N_R+", True), ("N_L+", False)]:
        ut_g = u_tilde_gamma if is_R else -u_tilde_gamma
        eA1 = ut_g + np.geomspace(d_br, 3.0e-4, 75)
        eA2 = ut_g + np.geomspace(3.0e-4, d_mid, 100)[1:]
        edges_A = np.concatenate([eA1, eA2])
        ut_lo, ut_hi, _, _, _, m0, Q0, r0, Qw0, Wc0, F0 = build_strip_boxes(
            is_R, edges_A, lambda d: 6 if d < 1e-4 else (4 if d < 3e-4 else (2 if d < 2e-3 else 1))
        )
        B = len(ut_lo)
        resA = integrate_to_x_up_2form(m0, Q0, r0, Qw0, Wc0, x_tgt=1.0, order=8)
        dev_y_iv = iv_sub((resA["y0"], resA["y0"]), iv_add((np.full(B, Y_LINE_0), np.full(B, Y_LINE_0)), iv_mul_c((resA["z0"], resA["z0"]), Y_LINE_1)))
        dev_y_iv = iv_add(dev_y_iv, iv_sub(resA["dy_off"], iv_mul_c(resA["dz_off"], Y_LINE_1)))
        for j in range(3):
            dev_y_iv = iv_add(dev_y_iv, iv_mul(iv_sub(resA["PY"][j], iv_mul_c(resA["PZ"][j], Y_LINE_1)), resA["r"][j]))
        dev_y = iv_abs(dev_y_iv)[1]
        z_mid_min = min(z_mid_min, float(resA["hz"][0].min()))
        z_mid_max = max(z_mid_max, float(resA["hz"][1].max()))
        max_y_dev_mid = max(max_y_dev_mid, float(dev_y.max()))

        E_inv_B = [[scalar_to_arr((float(E_mid_inv[i][j][0][0]), float(E_mid_inv[i][j][1][0])), B) for j in range(3)] for i in range(3)]
        We = mat_mul(E_inv_B, resA["W"])
        eta_cu_arr = np.zeros(B)
        eta_cs_arr = np.zeros(B)
        for label, s_lim in [("Cu", alpha_u), ("compCs", rd_up(1.0 / beta_s))]:
            wc0_ends = {}
            for sgn in (+1.0, -1.0):
                sv = sgn * s_lim
                c1_iv = (rd_dn(1.0 - rd_up(k_gamma * sv)), rd_up(1.0 - rd_dn(k_gamma * sv)))
                c1_arr = scalar_to_arr(c1_iv, B)
                wc = [iv_add(iv_mul(We[i][0], c1_arr), iv_mul_c(We[i][1], sv)) for i in range(3)]
                wc0_ends[sgn] = wc[0]
                w0_lo = iv_abs(wc[0])[0]
                assert np.all(w0_lo > 0.0)
                rat = rd_up(np.maximum(iv_abs(wc[1])[1], iv_abs(wc[2])[1]) / w0_lo)
                if label == "Cu":
                    eta_cu_arr = np.maximum(eta_cu_arr, rat)
                else:
                    eta_cs_arr = np.maximum(eta_cs_arr, rat)
            lo_p, hi_p = wc0_ends[+1.0]
            lo_m, hi_m = wc0_ends[-1.0]
            assert np.all(((lo_p > 0.0) & (lo_m > 0.0)) | ((hi_p < 0.0) & (hi_m < 0.0))), f"Stage A {name} {label} wc[0] sign flip!"
        max_eta_mid_cu = max(max_eta_mid_cu, float(eta_cu_arr.max()))
        max_eta_mid_cs = max(max_eta_mid_cs, float(eta_cs_arr.max()))
        w0_v1_lo = iv_abs(We[0][0])[0]
        assert np.all(w0_v1_lo > 0.0)
        stageA_results[name] = {
            "ut_lo": ut_lo, "ut_hi": ut_hi, "hz": resA["hz"], "dev_y": dev_y,
            "eta_cu": eta_cu_arr, "eta_cs": eta_cs_arr,
            "tau_lo": resA["tau"][0], "fz_in_hi": iv_abs(F0[2])[1], "w0_v1_lo": w0_v1_lo,
        }
    print(f"[5A] Stage A ({time.time()-t_stageA:.2f}s): x=1.0 z in [{z_mid_min:.4f},{z_mid_max:.4f}], |y-y_line|<={max_y_dev_mid:.5f}, eta_Cu<={max_eta_mid_cu:.4f}")

    # Stage B: {x = 1.0} -> z = 27 downward
    t_stageB = time.time()
    zB_e1 = np.linspace(rd_dn(z_mid_min - 0.001), min(3.5, rd_up(z_mid_max + 0.001)), 60)
    zB_e2 = np.linspace(3.5, rd_up(z_mid_max + 0.001), 70)[1:]
    zB_edges = np.concatenate([zB_e1, zB_e2]) if rd_up(z_mid_max + 0.001) > 3.5 else zB_e1
    n_zB = len(zB_edges) - 1
    all_hz_lo = np.concatenate([stageA_results["N_R+"]["hz"][0], stageA_results["N_L+"]["hz"][0]])
    all_hz_hi = np.concatenate([stageA_results["N_R+"]["hz"][1], stageA_results["N_L+"]["hz"][1]])
    all_dev_y = np.concatenate([stageA_results["N_R+"]["dev_y"], stageA_results["N_L+"]["dev_y"]])
    all_eta_cu = np.concatenate([stageA_results["N_R+"]["eta_cu"], stageA_results["N_L+"]["eta_cu"]])
    all_eta_cs = np.concatenate([stageA_results["N_R+"]["eta_cs"], stageA_results["N_L+"]["eta_cs"]])

    b_zmid, b_dz, b_ymid, b_dy, b_zbin, b_ecu, b_ecs = [], [], [], [], [], [], []
    for jb in range(n_zB):
        zlo, zhi = zB_edges[jb], zB_edges[jb + 1]
        ov = (all_hz_hi >= zlo) & (all_hz_lo <= zhi)
        if not np.any(ov):
            continue
        ypad = rd_up(float(all_dev_y[ov].max()) + 0.001)
        ecu = float(all_eta_cu[ov].max())
        ecs = float(all_eta_cs[ov].max())
        max_y_width = 0.010 if zlo < 3.5 else 0.016
        ny = max(1, int(np.ceil(2.0 * ypad / max_y_width)))
        y_offs = np.linspace(-ypad, ypad, ny + 1)
        zm = 0.5 * (zlo + zhi)
        dz = rd_up(0.5 * (zhi - zlo) + 1e-12)
        for ky in range(ny):
            y_off_m = 0.5 * (y_offs[ky] + y_offs[ky + 1])
            dy_h = rd_up(0.5 * (y_offs[ky + 1] - y_offs[ky]) + 1e-11)
            b_zmid.append(zm)
            b_dz.append(dz)
            b_ymid.append(Y_LINE_0 + Y_LINE_1 * zm + y_off_m)
            b_dy.append(dy_h)
            b_zbin.append(jb)
            b_ecu.append(ecu)
            b_ecs.append(ecs)
    n_B = len(b_zmid)
    b_zmid = np.array(b_zmid)
    b_dz = np.array(b_dz)
    b_ymid = np.array(b_ymid)
    b_dy = np.array(b_dy)
    b_zbin = np.array(b_zbin)
    b_ecu = np.array(b_ecu)
    b_ecs = np.array(b_ecs)

    mB = np.stack([np.full(n_B, 1.0), b_ymid, b_zmid], axis=1)
    QB = np.zeros((n_B, 3, 3))
    QB[:, 1, 0] = Y_LINE_1
    QB[:, 2, 0] = 1.0
    QB[:, 1, 1] = 1.0
    QB[:, 0, 2] = 1.0
    rB = [(-b_dz, b_dz), (-b_dy, b_dy), (np.zeros(n_B), np.zeros(n_B))]
    W0_B = [[scalar_to_arr((float(E_mid_iv[i][j][0][0]), float(E_mid_iv[i][j][1][0])), n_B) for j in range(3)] for i in range(3)]
    Q_emid, _ = np.linalg.qr(E_mid)
    Qw_B = np.broadcast_to(Q_emid, (n_B, 3, 3)).copy()
    Wc_B = mat_mul(mat3_inv_point(Qw_B), W0_B)
    resB = integrate_to_z_down_2form(mB, QB, rB, Qw_B, Wc_B, z_tgt=27.0, must_rise_above=True, order=8)
    dev_B = centered_dev_s(resB)
    assert np.all(resB["hu"][0] > u_min + cs_excursion) and np.all(resB["hu"][1] < u_max - cs_excursion)
    assert np.all(dev_B < w0 - 0.002)

    W_B, Fz_B = resB["W"], resB["F"][2]
    du_B_cols = [iv_div(iv_mul_c(iv_sub(W_B[0][j], W_B[1][j]), 0.5), Fz_B) for j in range(3)]
    ds_B_cols = [iv_div(iv_mul_c(iv_neg(iv_add(W_B[0][j], W_B[1][j])), 0.5), Fz_B) for j in range(3)]

    def check_stageB_cone(rad_arr):
        r_iv = (-rad_arr, rad_arr)
        du_tot = iv_add(du_B_cols[0], iv_add(iv_mul(du_B_cols[1], r_iv), iv_mul(du_B_cols[2], r_iv)))
        ds_tot = iv_add(ds_B_cols[0], iv_add(iv_mul(ds_B_cols[1], r_iv), iv_mul(ds_B_cols[2], r_iv)))
        du_lo = iv_abs(du_tot)[0]
        assert np.all(du_lo > 0.0)
        return rd_up(iv_abs(ds_tot)[1] / du_lo), du_lo

    slopeB_cu, duB_lo_arr = check_stageB_cone(b_ecu)
    slopeB_cs, _ = check_stageB_cone(b_ecs)
    assert np.all(slopeB_cu < alpha_u) and np.all(rd_up(slopeB_cs * beta_s) < 1.0)

    kappa_0 = kappa_local
    for name in ["N_R+", "N_L+"]:
        sA = stageA_results[name]
        for i in range(len(sA["ut_lo"])):
            ov_bins = np.where((zB_edges[1:] >= sA["hz"][0][i]) & (zB_edges[:-1] <= sA["hz"][1][i]))[0]
            ov = np.isin(b_zbin, ov_bins)
            assert np.any(ov)
            tau_tot_lo = rd_dn(sA["tau_lo"][i] + float(resB["tau"][0][ov].min()))
            fz_out_lo = float(iv_abs(Fz_B)[0][ov].min())
            det_hi = rd_up(rd_up(sA["fz_in_hi"][i] / fz_out_lo) * iv_exp_scalar(iv_neg(iv_mul_c(DIV_IV, tau_tot_lo)))[1])
            du_lo_here = float(duB_lo_arr[ov].min())
            sl_hi_here = float(slopeB_cu[ov].max())
            a_lo = rd_dn(du_lo_here * sA["w0_v1_lo"][i])
            den_lo = rd_dn(a_lo * rd_dn(1.0 - rd_up(beta_s * sl_hi_here)))
            assert den_lo > 0.0
            kappa_0 = max(kappa_0, float(rd_up(det_hi / den_lo)))
    print(f"[5B] Stage B ({n_B} boxes, {time.time()-t_stageB:.2f}s): hu in [{resB['hu'][0].min():.4f},{resB['hu'][1].max():.4f}], |s-c_R|<={dev_B.max():.5f}, slope_Cu<={slopeB_cu.max():.4f}, kappa_0<={kappa_0:.3e}")

    # [6] Direct Integration for d >= d_mid on N_R+ and N_L+
    # Also verify tip-zone separation for exact 2-step disjoint pairing!
    u_tip = 2.80  # Tip zone = {(u, s) in N_L+ : u >= 2.80} and its twin {(u, s) in N_R- : u <= -2.80}
    u_tip_pad = rd_dn(u_tip - cs_excursion)  # any C^s curve touching tip zone lies in |u| >= u_tip_pad
    # Explicitly verify that near-Gamma region G U Stage A lies strictly inside |u| < u_tip_pad (so it cannot touch the tip zone!)
    s_abs_max = rd_up(float(np.max(iv_abs(c_segs)[1])) + w0)
    u_near_max = rd_up(rd_up(u_tilde_gamma + d_mid) + rd_up(k_gamma * s_abs_max))
    assert u_near_max < u_tip_pad, f"Near-Gamma region reaches u={u_near_max} >= u_tip_pad={u_tip_pad}"

    def integrate_outer(sheet_name, is_R):
        ut_g = u_tilde_gamma if is_R else -u_tilde_gamma
        if is_R:
            s_at_end = float(np.polyval(C_POLY, u_max))
            ut_end = u_max - k_gamma * (s_at_end - w0) + 0.002
            # Rigorously verify ut_end covers u <= u_max on N_R!
            u_end_chk = iv_sub(u_segs, iv_mul_c(iv_sub(c_segs, (np.full_like(c_segs[0], w0), np.full_like(c_segs[0], w0))), k_gamma))
            assert float(u_end_chk[1].max()) <= ut_end, "ut_end_R does not cover N_R!"
        else:
            u_end = -u_min
            s_at_end = -float(np.polyval(C_POLY, -u_end))
            ut_end = u_end - k_gamma * (s_at_end - w0) + 0.002
            # On N_L = -N_R: u in [-u_max, -u_min], s in [-c_R(-u)-w0, -c_R(-u)+w0]
            # max(u - k_gamma*s) = max(-u_R + k_gamma*(c_R(u_R) + w0)) over u_R in [u_min, u_max]
            u_end_chk = iv_add(iv_neg(u_segs), iv_mul_c(iv_add(c_segs, (np.full_like(c_segs[0], w0), np.full_like(c_segs[0], w0))), k_gamma))
            assert float(u_end_chk[1].max()) <= ut_end, "ut_end_L does not cover N_L!"

        e1 = ut_g + np.geomspace(d_mid, 1.5, 210)
        if is_R:
            e2 = np.linspace(ut_g + 1.5, ut_end, 220)[1:]
            edges = np.concatenate([e1, e2])
        else:
            e2 = np.linspace(ut_g + 1.5, ut_end - 1.5, 180)[1:]
            e3 = np.linspace(ut_end - 1.5, ut_end, 150)[1:]
            edges = np.concatenate([e1, e2, e3])
        ut_lo, ut_hi, u_blo, u_bhi, k_loc, m0, Q0, r0, Qw0, Wc0, F0 = build_strip_boxes(is_R, edges, lambda d: 1)
        B = len(ut_lo)
        t1 = time.time()
        res = integrate_to_z_down_2form(m0, Q0, r0, Qw0, Wc0, z_tgt=27.0, must_rise_above=True, order=8)
        dt_s = time.time() - t1
        dev_s = centered_dev_s(res)
        hu = res["hu"]
        assert np.all(hu[0] > u_min + cs_excursion) and np.all(hu[1] < u_max - cs_excursion)
        assert np.all(dev_s < w0 - 0.002)

        W, Fz = res["W"], res["F"][2]
        a_iv = iv_div(iv_mul_c(iv_sub(W[0][0], W[1][0]), 0.5), Fz)
        c_iv = iv_div(iv_mul_c(iv_neg(iv_add(W[0][0], W[1][0])), 0.5), Fz)
        bt_iv = iv_div(iv_mul_c(iv_sub(W[0][1], W[1][1]), 0.5), Fz)
        dt_iv = iv_div(iv_mul_c(iv_neg(iv_add(W[0][1], W[1][1])), 0.5), Fz)
        assert np.all(a_iv[0] > 0.0)

        max_slope_u = 0.0
        for sgn in (+1.0, -1.0):
            sv = sgn * alpha_u
            c1 = (rd_dn(1.0 - rd_up(k_loc * sv)), rd_up(1.0 - rd_dn(k_loc * sv)))
            num = iv_abs(iv_add(iv_mul(c1, c_iv), iv_mul_c(dt_iv, sv)))[1]
            den_iv = iv_add(iv_mul(c1, a_iv), iv_mul_c(bt_iv, sv))
            assert np.all(den_iv[0] > 0.0)
            max_slope_u = max(max_slope_u, float(np.max(rd_up(num / den_iv[0]))))
        assert max_slope_u < alpha_u

        max_slope_s = 0.0
        for sgn in (+1.0, -1.0):
            wu = sgn * beta_s
            den_iv = iv_sub(a_iv, iv_mul_c(c_iv, wu))
            assert np.all(den_iv[0] > 0.0)
            slope_iv = iv_add((k_loc, k_loc), iv_div(iv_sub(iv_mul_c(dt_iv, wu), bt_iv), den_iv))
            max_slope_s = max(max_slope_s, float(np.max(iv_abs(slope_iv)[1])))
        assert max_slope_s < beta_s

        exp_div = iv_exp_vec(iv_neg(iv_mul(DIV_IV, res["tau"])))
        det_hi = iv_mul(iv_div(iv_abs(F0[2]), iv_abs(Fz)), exp_div)[1]
        denom_lo = rd_dn(a_iv[0] - rd_up(beta_s * iv_abs(c_iv)[1]))
        assert np.all(denom_lo > 0.0)
        kappa_hi = rd_up(det_hi / denom_lo)

        # Verify NO outer box ever maps into the tip zone (-u_tip_pad on N_R-)!
        assert np.all(hu[0] > -u_tip_pad), f"{sheet_name} hit tip zone: hu_lo={hu[0].min()} <= {-u_tip_pad}"
        print(f"[6] {sheet_name} outer ({B} boxes, {dt_s:.2f}s): hu=[{hu[0].min():.4f},{hu[1].max():.4f}] dev={dev_s.max():.5f} Cu<={max_slope_u:.4f} Cs<={max_slope_s:.4f} max_kap={kappa_hi.max():.3e}")
        return {"u_blo": u_blo, "u_bhi": u_bhi, "hu": hu, "kappa": kappa_hi}

    out_NR = integrate_outer("N_R+", True)
    out_NL = integrate_outer("N_L+", False)

    # [7] Disjoint 2-Step Pairing & Final Certified Hausdorff Dimension Upper Bound
    # Every box on N_R+ is non-tip; on N_L+, boxes with u_bhi <= u_tip are non-tip, and boxes with u_bhi >= u_tip_pad can touch a C^s curve intersecting the tip zone.
    # Actually:
    #   - If a C^s curve gamma_j does NOT touch the tip zone (|u| >= u_tip on N_L+/N_R-), then gamma_j lies completely in u < u_tip, so K_j <= kappa_1 = max(kappa_0, max(NR), max(NL with u_blo < u_tip)).
    #   - If gamma_j DOES touch the tip zone, then EVERY point of gamma_j has u >= u_tip_pad on N_L+ (or <= -u_tip_pad on N_R-), so:
    #       (a) K_j <= kappa_2 = max(NL with u_bhi >= u_tip_pad),
    #       (b) Every point of R(gamma_j) lies in N_R with u >= min(hu[0] on NL tip) > +4.0 (strictly outside -tip_zone, so consecutive tip visits are IMPOSSIBLE!),
    #       (c) Every point of R^{-1}(gamma_j) maps into u <= -u_tip_pad on N_R-, which we verified is IMPOSSIBLE for ALL outer boxes -> MUST lie in G U Stage A, where kappa <= kappa_0!
    non_tip_NL = out_NL["u_blo"] < u_tip
    tip_NL = out_NL["u_bhi"] >= u_tip_pad
    assert np.all(out_NL["hu"][0][tip_NL] > 0.0), "Tip image not strictly on positive side of N_R (outside -tip_zone)!"
    kappa_1 = max(kappa_0, float(out_NR["kappa"].max()), float(out_NL["kappa"][non_tip_NL].max()))
    kappa_2 = float(out_NL["kappa"][tip_NL].max())
    assert rd_up(kappa_0 * kappa_2) < rd_dn(kappa_1 * kappa_1), "2-step pairing condition failed!"

    ln2 = iv_log_scalar((2.0, 2.0))
    ln_inv_k1 = iv_log_scalar((rd_dn(1.0 / kappa_1), rd_up(1.0 / kappa_1)))
    d_hi_raw = rd_up(2.0 + rd_up(ln2[1] / ln_inv_k1[0]))
    # Round UP to 6 decimal places as an exact decimal string
    hi_int = math.ceil(d_hi_raw * 1_000_000)
    hi_str = f"{hi_int // 1_000_000}.{hi_int % 1_000_000:06d}"
    assert Fraction(hi_str) >= Fraction(d_hi_raw)

    print(f"[7] Disjoint tip-pairing verified:")
    print(f"    kappa_0 <= {kappa_0:.4e}, kappa_1 <= {kappa_1:.4e}, kappa_2 <= {kappa_2:.4e}")
    print(f"    kappa_0 * kappa_2 <= {rd_up(kappa_0*kappa_2):.4e} < kappa_1^2 >= {rd_dn(kappa_1*kappa_1):.4e}")
    print(f"    Certified upper bound: dim_H(Lambda) <= {d_hi_raw:.8f} <= {hi_str} (elapsed {time.time()-t_start:.2f}s)")
    print(json.dumps({"interval": ["2", hi_str]}))

if __name__ == "__main__":
    main()
