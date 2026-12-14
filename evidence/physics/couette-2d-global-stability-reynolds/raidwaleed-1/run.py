#!/usr/bin/env python3
"""Rigorous computer-assisted proof of global stability of 2D plane Couette flow
at streamwise period L = 1659/1000 for ALL Reynolds numbers Re in (0, 213],
certifying kappa(1659/1000) = 1 / Re_G(1659/1000) in [0, 1/213].

Method:
  1. Classical Orr energy stability for all Re in (0, 177] (Lemma 1):
     banded Legendre antiderivative basis + infinite y-tail Schur block for k = 1, 2, 3,
     and universal analytic Reynolds-stress bound for all k >= 4.
  2. Rescaled 3-parameter rank-1 quartic Lyapunov functional for all Re in [177, 213]:
       V(u) = E(u) + c0 |a0|^2 + d2 <phi_m, u_bar> E(u) + c4 E(u)^2,
     with exact rational parameters c0 = -1/2, d2 = 544/100, c4 = 62 (split beta1 = 46/100),
     exact odd cubic mean-flow profile phi_m(y) = sqrt(105/2) * y * (1 - 4 y^2), and
     explicit degree-8 clamped even polynomial phi_0 in H_0^2(-1/2, 1/2) (unit E_1-norm).
     Rescaling tilde(u)(x, y, tilde(t)) = lam * u(x, y, lam * tilde(t)) with lam = Re/213 in [177/213, 1]
     makes dot(V)(tilde(u); lam) affine in lam, so certifying dot(V) <= -(1/256) * nu * D(tilde(u))
     at the two endpoints lam = 1 and lam = 177/213 proves global exponential decay for ALL Re in [177, 213].
  3. All operators are built algebraically in the orthonormal Legendre antiderivative basis of
     H_0^2(-1/2, 1/2) (zero quadrature), transformed to real symmetric matrices via the unitary
     parity scaling U = diag(1, i, 1, i, ...), and certified on the full infinite-dimensional
     Hilbert space via exact banded y-tail Schur complements, analytic k >= 6 bounds,
     libm-free outward-rounded IEEE-754 binary64 interval arithmetic, and direct interval Cholesky.
"""
import decimal
from decimal import Decimal, localcontext
from fractions import Fraction
import json
import math
import sys
import numpy as np

assert sys.float_info.radix == 2
assert sys.float_info.mant_dig == 53
assert sys.float_info.rounds == 1

# ============================================================================
# 1. Exact Constants (65-digit Directed-Rounding Decimal -> Binary64 Intervals)
# ============================================================================

def _dec_arctan_inv(q_int, prec=65):
    q2 = q_int * q_int
    with localcontext() as ctx:
        ctx.prec = prec
        lo = Decimal(0)
        hi = Decimal(0)
        q_pow = Decimal(q_int)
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


def _compute_pi():
    a5_lo, a5_hi = _dec_arctan_inv(5, 65)
    a239_lo, a239_hi = _dec_arctan_inv(239, 65)
    with localcontext() as ctx:
        ctx.prec = 65
        ctx.rounding = decimal.ROUND_FLOOR
        pi_lo = Decimal(16) * a5_lo - Decimal(4) * a239_hi
        ctx.rounding = decimal.ROUND_CEILING
        pi_hi = Decimal(16) * a5_hi - Decimal(4) * a239_lo
    return Fraction(pi_lo), Fraction(pi_hi)


def frac_to_iv(f_lo, f_hi=None):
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


def isqrt_frac_iv(num_int, den_int=1):
    """Exact binary64 interval enclosure of sqrt(num_int / den_int) via math.isqrt."""
    assert num_int >= 0 and den_int > 0
    scale = 10 ** 40
    r = math.isqrt(num_int * den_int * scale * scale)
    return frac_to_iv(Fraction(r, den_int * scale), Fraction(r + 1, den_int * scale))


PI_F = _compute_pi()
PI_IV = frac_to_iv(*PI_F)
L_F = Fraction(1659, 1000)
K0_F = (2 * PI_F[0] / L_F, 2 * PI_F[1] / L_F)
K0_IV = frac_to_iv(*K0_F)
SQRT2_IV = isqrt_frac_iv(2)
SQRT14_IV = isqrt_frac_iv(14)
PHI_M_SCALE_IV = isqrt_frac_iv(105, 2)  # sqrt(105/2)
EPS_DECAY = 1.0 / 256.0                 # exact dyadic 2^-8 reserved for strict decay

# ============================================================================
# 2. Outward-Rounded IEEE-754 Binary64 Interval Arithmetic (Scalar & Array)
# ============================================================================

def dn(x):
    return np.nextafter(x, -np.inf)


def up(x):
    return np.nextafter(x, np.inf)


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
    return (
        dn(np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))),
        up(np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))),
    )


def iv_div(a, b):
    if np.any((b[0] <= 0.0) & (b[1] >= 0.0)):
        raise ValueError("Interval division by zero")
    p1 = a[0] / b[0]
    p2 = a[0] / b[1]
    p3 = a[1] / b[0]
    p4 = a[1] / b[1]
    return (
        dn(np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))),
        up(np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))),
    )


def iv_sqrt_scalar(a):
    """Outward-rounded sqrt certified purely by IEEE-754 multiplication (lo^2 <= a_lo <= a_hi <= hi^2)."""
    a0, a1 = float(a[0]), float(a[1])
    assert a0 >= 0.0 and a0 <= a1 and math.isfinite(a1)
    lo = math.nextafter(math.sqrt(a0), -math.inf) if a0 > 0.0 else 0.0
    hi = math.nextafter(math.sqrt(a1), math.inf) if a1 > 0.0 else 0.0
    while lo > 0.0 and math.nextafter(lo * lo, math.inf) > a0:
        lo = math.nextafter(lo, -math.inf)
    while math.nextafter(hi * hi, -math.inf) < a1:
        hi = math.nextafter(hi, math.inf)
    assert lo >= 0.0 and lo <= hi and math.isfinite(hi)
    return (np.float64(lo), np.float64(hi))


def iv_mat_add(A, B):
    return (dn(A[0] + B[0]), up(A[1] + B[1]))


def iv_mat_sub(A, B):
    return (dn(A[0] - B[1]), up(A[1] - B[0]))


def iv_mat_scale(A, c_iv):
    return iv_mul(A, c_iv)


def iv_mat_T(A):
    return (A[0].T.copy(), A[1].T.copy())


def iv_matmul(A, B):
    """Outward-rounded interval matrix product A @ B via midpoint-radius split (Rump/Higham).
    Uses gamma_{K+1} = (K+1)*u / (1 - (K+1)*u) + subnormal pad K * 2^-1020, valid for any
    IEEE-754 summation order or FMA-accelerated BLAS GEMM."""
    K = A[0].shape[1]
    assert B[0].shape[0] == K and K <= 500
    mA = 0.5 * (A[0] + A[1])
    rA = up(np.maximum(A[1] - mA, mA - A[0]))
    mB = 0.5 * (B[0] + B[1])
    rB = up(np.maximum(B[1] - mB, mB - B[0]))
    abs_mA = np.abs(mA)
    abs_mB = np.abs(mB)
    u = float(2.0 ** -53)
    gamma_K = up(((K + 1) * u) / dn(1.0 - up((K + 1) * u)))
    pad = float(K) * (2.0 ** -1020)

    def abs_mm_up(X, Y):
        raw = X @ Y
        return up(up(raw / dn(1.0 - gamma_K)) + pad)

    C_mid = mA @ mB
    rnd_err = up(up(gamma_K * abs_mm_up(abs_mA, abs_mB)) + pad)
    rad1 = abs_mm_up(abs_mA, rB)
    rad2 = abs_mm_up(rA, up(abs_mB + rB))
    tot_rad = up(up(rad1 + rad2) + rnd_err)
    lo = dn(C_mid - tot_rad)
    hi = up(C_mid + tot_rad)
    assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(lo <= hi)
    return (lo, hi)


def iv_sym_block(A, B, C):
    """Assemble symmetric 2x2 block interval matrix [[A, B], [B^T, C]]."""
    Bt = iv_mat_T(B)
    lo = np.block([[A[0], B[0]], [Bt[0], C[0]]])
    hi = np.block([[A[1], B[1]], [Bt[1], C[1]]])
    return (lo, hi)


def certify_spd(H_iv, label=""):
    """Certify that EVERY real symmetric matrix H in [H_lo, H_hi] is strictly positive definite
    via direct outward-rounded interval Cholesky (Sylvester's criterion)."""
    H_lo, H_hi = H_iv
    m = H_lo.shape[0]
    assert H_lo.shape == (m, m) and H_hi.shape == (m, m)
    H_lo = np.maximum(H_lo, H_lo.T)
    H_hi = np.minimum(H_hi, H_hi.T)
    assert np.all(H_lo <= H_hi), f"Empty symmetric interval in {label}"

    L_lo = np.zeros((m, m), dtype=np.float64)
    L_hi = np.zeros((m, m), dtype=np.float64)
    min_piv = math.inf
    for j in range(m):
        s_lo = 0.0
        s_hi = 0.0
        for k in range(j):
            lk0, lk1 = L_lo[j, k], L_hi[j, k]
            p0, p1 = lk0 * lk0, lk1 * lk1
            sq_hi = math.nextafter(max(p0, p1), math.inf)
            sq_lo = 0.0 if (lk0 <= 0.0 <= lk1) else max(0.0, math.nextafter(min(p0, p1), -math.inf))
            s_lo = math.nextafter(s_lo + sq_lo, -math.inf)
            s_hi = math.nextafter(s_hi + sq_hi, math.inf)
        d_lo = math.nextafter(float(H_lo[j, j]) - s_hi, -math.inf)
        d_hi = math.nextafter(float(H_hi[j, j]) - s_lo, math.inf)
        if not (d_lo > 0.0 and math.isfinite(d_hi)):
            raise AssertionError(f"Interval Cholesky FAILED for {label} at pivot j={j}: d=[{d_lo}, {d_hi}]")
        if d_lo < min_piv:
            min_piv = d_lo
        ljj_lo, ljj_hi = iv_sqrt_scalar((d_lo, d_hi))
        L_lo[j, j] = ljj_lo
        L_hi[j, j] = ljj_hi
        for i in range(j + 1, m):
            t_lo = 0.0
            t_hi = 0.0
            for k in range(j):
                a0, a1 = L_lo[i, k], L_hi[i, k]
                b0, b1 = L_lo[j, k], L_hi[j, k]
                q1, q2, q3, q4 = a0 * b0, a0 * b1, a1 * b0, a1 * b1
                t_lo = math.nextafter(t_lo + math.nextafter(min(q1, q2, q3, q4), -math.inf), -math.inf)
                t_hi = math.nextafter(t_hi + math.nextafter(max(q1, q2, q3, q4), math.inf), math.inf)
            num_lo = math.nextafter(float(H_lo[i, j]) - t_hi, -math.inf)
            num_hi = math.nextafter(float(H_hi[i, j]) - t_lo, math.inf)
            r1, r2 = num_lo / ljj_lo, num_lo / ljj_hi
            r3, r4 = num_hi / ljj_lo, num_hi / ljj_hi
            L_lo[i, j] = math.nextafter(min(r1, r2, r3, r4), -math.inf)
            L_hi[i, j] = math.nextafter(max(r1, r2, r3, r4), math.inf)
    return min_piv

# ============================================================================
# 3. Exact Banded Orthonormal Legendre Antiderivative Operators (Zero Quadrature)
# ============================================================================

def build_legendre_operators(N_tot):
    """Build exact interval operators for basis n = 2..N_tot+1 (N_tot modes)
    mapping to orthonormal Legendre modes e_0..e_{N_tot+3} (K_leg = N_tot + 4):
      B2 (psi''), B1 (psi'), B0 (psi), Y_op (mult by y), W_phimp (mult by sqrt(105/2)*(1-12y^2))."""
    K_leg = N_tot + 4
    B2_lo = np.zeros((K_leg, N_tot))
    B2_hi = np.zeros((K_leg, N_tot))
    B1_lo = np.zeros((K_leg, N_tot))
    B1_hi = np.zeros((K_leg, N_tot))
    B0_lo = np.zeros((K_leg, N_tot))
    B0_hi = np.zeros((K_leg, N_tot))

    for col in range(N_tot):
        n = col + 2
        B2_lo[n, col] = 1.0
        B2_hi[n, col] = 1.0
        c_p1 = iv_div((1.0, 1.0), iv_mul((2.0, 2.0), isqrt_frac_iv((2 * n + 1) * (2 * n + 3))))
        c_m1 = iv_neg(iv_div((1.0, 1.0), iv_mul((2.0, 2.0), isqrt_frac_iv((2 * n + 1) * (2 * n - 1)))))
        B1_lo[n + 1, col], B1_hi[n + 1, col] = c_p1
        B1_lo[n - 1, col], B1_hi[n - 1, col] = c_m1

        c_p2 = iv_div(
            (1.0, 1.0),
            iv_mul((float(4 * (2 * n + 3)), float(4 * (2 * n + 3))), isqrt_frac_iv((2 * n + 1) * (2 * n + 5))),
        )
        c_0 = frac_to_iv(Fraction(-1, 2 * (2 * n - 1) * (2 * n + 3)))
        c_m2 = iv_div(
            (1.0, 1.0),
            iv_mul((float(4 * (2 * n - 1)), float(4 * (2 * n - 1))), isqrt_frac_iv((2 * n + 1) * (2 * n - 3))),
        )
        B0_lo[n + 2, col], B0_hi[n + 2, col] = c_p2
        B0_lo[n, col], B0_hi[n, col] = c_0
        B0_lo[n - 2, col], B0_hi[n - 2, col] = c_m2

    Kb = K_leg + 2
    Yb_lo = np.zeros((Kb, Kb))
    Yb_hi = np.zeros((Kb, Kb))
    for m in range(Kb - 1):
        val = iv_div(frac_to_iv(Fraction(m + 1, 2)), isqrt_frac_iv((2 * m + 1) * (2 * m + 3)))
        Yb_lo[m, m + 1], Yb_hi[m, m + 1] = val
        Yb_lo[m + 1, m], Yb_hi[m + 1, m] = val

    Y_op = (Yb_lo[:K_leg, :K_leg].copy(), Yb_hi[:K_leg, :K_leg].copy())
    Y2_big = iv_matmul((Yb_lo, Yb_hi), (Yb_lo, Yb_hi))
    Y2_op = (Y2_big[0][:K_leg, :K_leg].copy(), Y2_big[1][:K_leg, :K_leg].copy())
    I_leg = (np.eye(K_leg), np.eye(K_leg))
    W_phimp = iv_mat_scale(iv_mat_sub(I_leg, iv_mat_scale(Y2_op, (12.0, 12.0))), PHI_M_SCALE_IV)
    return (B0_lo, B0_hi), (B1_lo, B1_hi), (B2_lo, B2_hi), Y_op, W_phimp


def build_real_gram_matrices(N_tot):
    """Build exact real Gram matrices under unitary parity transform U = diag(1, i, 1, i, ...).
    All Hermitian operators become 100% real symmetric; all skew-Hermitian become real skew-symmetric."""
    B0, B1, B2, Y_op, W_phimp = build_legendre_operators(N_tot)
    M00 = iv_matmul(iv_mat_T(B0), B0)
    M11 = iv_matmul(iv_mat_T(B1), B1)
    M22 = (np.eye(N_tot), np.eye(N_tot))

    S10 = iv_matmul(iv_mat_T(B1), B0)
    Y11 = iv_matmul(iv_mat_T(B1), iv_matmul(Y_op, B1))
    Y00 = iv_matmul(iv_mat_T(B0), iv_matmul(Y_op, B0))
    W10 = iv_matmul(iv_mat_T(B1), iv_matmul(W_phimp, B0))
    W10_skew = iv_mat_scale(iv_mat_sub(W10, iv_mat_T(W10)), (0.5, 0.5))

    sgn_even_odd = np.array([1.0 if (c % 2 == 0) else -1.0 for c in range(N_tot)])
    fac_iS = (-sgn_even_odd)[:, None] * np.ones((1, N_tot))
    fac_miA = (sgn_even_odd)[:, None] * np.ones((1, N_tot))

    def mul_sign_mat(M, fac):
        lo = np.where(fac > 0, M[0], -M[1])
        hi = np.where(fac > 0, M[1], -M[0])
        return (lo, hi)

    return {
        "B0": B0, "B1": B1, "B2": B2,
        "M00": M00, "M11": M11, "M22": M22,
        "iS10": mul_sign_mat(S10, fac_iS),       # real symmetric
        "iW10": mul_sign_mat(W10_skew, fac_iS),  # real symmetric
        "miY11": mul_sign_mat(Y11, fac_miA),     # real skew-symmetric
        "miY00": mul_sign_mat(Y00, fac_miA),     # real skew-symmetric
    }

# ============================================================================
# 4. Exact Infinite-Dimensional Banded Tail Reduction Helpers
# ============================================================================

def slice_block(M, r0, r1, c0, c1):
    return (M[0][r0:r1, c0:c1].copy(), M[1][r0:r1, c0:c1].copy())


def certify_inf_single(M_full, N_fin, mu_tail_lo, label=""):
    """Certify Q(c) > 0 on all of l^2 for a bandwidth <= 5 operator with tail lower bound
    Q_RR(c_R) >= mu_tail_lo * ||c_R||_2^2 (mu_tail_lo > 0) via (N_fin + 5)x(N_fin + 5) Cholesky."""
    assert mu_tail_lo > 0.0, f"mu_tail_lo <= 0 for {label}: {mu_tail_lo}"
    M_SS = slice_block(M_full, 0, N_fin, 0, N_fin)
    B_cr = slice_block(M_full, 0, N_fin, N_fin, N_fin + 5)
    I5 = (mu_tail_lo * np.eye(5), mu_tail_lo * np.eye(5))
    return certify_spd(iv_sym_block(M_SS, B_cr, I5), label=label)


def certify_inf_2x2(A_full, B_full, C_full, N_fin, a_diag, b_diag, c_diag,
                    pert_a, pert_b, pert_c, theta=0.8, alpha=10.0, label=""):
    """Certify infinite-dimensional 2x2 block operator [[A, B], [B^T, C]] > 0 on H_0^2 x H_0^2.
    For X = ||Delta_k u_R|| >= ||c_R|| = x and Y = ||Delta_k v_R|| >= ||d_R|| = y:
      a_diag X^2 - 2 b_diag X Y + c_diag Y^2
        >= (a_diag - b_diag^2 / (theta c_diag)) X^2 + (1 - theta) c_diag Y^2
        >= a_tilde x^2 + c_tilde y^2   (whenever a_tilde > 0, c_tilde > 0).
    Subtracting pert_a x^2 + 2 pert_b x y + pert_c y^2 via 2 pert_b x y <= (pert_b/alpha) x^2 + (alpha pert_b) y^2
    yields Q_RR(c_R, d_R) >= mu_a ||c_R||^2 + mu_c ||d_R||^2, certified by (2*N_fin + 10)x(2*N_fin + 10) Cholesky."""
    assert a_diag > 0.0 and c_diag > 0.0 and 0.0 < theta < 1.0 and alpha > 0.0
    th_c_lo = dn(theta * c_diag)
    b2_hi = up(b_diag * b_diag)
    a_tilde_lo = dn(a_diag - up(b2_hi / th_c_lo))
    c_tilde_lo = dn(dn(1.0 - theta) * c_diag)
    mu_a_lo = dn(dn(a_tilde_lo - pert_a) - up(pert_b / alpha))
    mu_c_lo = dn(dn(c_tilde_lo - pert_c) - up(alpha * pert_b))
    assert mu_a_lo > 0.0 and mu_c_lo > 0.0, (
        f"2x2 decoupled tail not PD for {label}: mu_a={mu_a_lo:.3e}, mu_c={mu_c_lo:.3e}"
    )

    A_SS = slice_block(A_full, 0, N_fin, 0, N_fin)
    B_SS = slice_block(B_full, 0, N_fin, 0, N_fin)
    C_SS = slice_block(C_full, 0, N_fin, 0, N_fin)
    Core = iv_sym_block(A_SS, B_SS, C_SS)

    A_SR = slice_block(A_full, 0, N_fin, N_fin, N_fin + 5)
    B_SR = slice_block(B_full, 0, N_fin, N_fin, N_fin + 5)
    Bt_SR = slice_block(iv_mat_T(B_full), 0, N_fin, N_fin, N_fin + 5)
    C_SR = slice_block(C_full, 0, N_fin, N_fin, N_fin + 5)
    Cross_lo = np.block([[A_SR[0], B_SR[0]], [Bt_SR[0], C_SR[0]]])
    Cross_hi = np.block([[A_SR[1], B_SR[1]], [Bt_SR[1], C_SR[1]]])
    D10 = np.diag([mu_a_lo] * 5 + [mu_c_lo] * 5)
    return certify_spd(iv_sym_block(Core, (Cross_lo, Cross_hi), (D10, D10)), label=label)

# ============================================================================
# 5. Explicit Degree-8 Mode phi_0(y) and Infinite-Dimensional Nonlinear Bounds
# ============================================================================

def build_phi0_and_nonlinear_bounds(G, N_fin):
    """Construct explicit degree-8 clamped even polynomial phi_0(y) (unit E_1-norm),
    certify sup-norm bounds on phi_0, phi_0', phi_0'', and the strain tensor norm sig_inf,
    and certify exact infinite-dimensional upper bounds on C01_perp and b_{k, k+1} (k = 1..5)."""
    N_tot = N_fin + 5
    raw_v = [Fraction(42874, 10000), Fraction(0), Fraction(-5599, 10000), Fraction(0), Fraction(359, 10000)]
    v_raw_lo = np.zeros((N_tot, 1))
    v_raw_hi = np.zeros((N_tot, 1))
    for i, f in enumerate(raw_v):
        v_raw_lo[i, 0], v_raw_hi[i, 0] = frac_to_iv(f)
    v_raw = (v_raw_lo, v_raw_hi)

    k0_2 = iv_mul(K0_IV, K0_IV)
    k0_4 = iv_mul(k0_2, k0_2)
    M_E1 = iv_mat_add(G["M11"], iv_mat_scale(G["M00"], k0_2))
    norm2_iv = iv_matmul(iv_mat_T(v_raw), iv_matmul(M_E1, v_raw))
    norm_iv = iv_sqrt_scalar((norm2_iv[0][0, 0], norm2_iv[1][0, 0]))
    v_phi0 = iv_mat_scale(v_raw, iv_div((1.0, 1.0), norm_iv))

    leg_p0 = iv_matmul(G["B0"], v_phi0)  # nonzero only at indices 0..8
    leg_p1 = iv_matmul(G["B1"], v_phi0)  # nonzero only at indices 0..7
    leg_p2 = iv_matmul(G["B2"], v_phi0)  # nonzero only at indices 0..6

    # Rigorous sup-norm bounds on [-1/2, 1/2] via exact dyadic 512-subinterval partition of x = 2y in [-1, 1]
    M_grid = 512
    xs = np.linspace(-1.0, 1.0, M_grid + 1)
    assert xs[0] == -1.0 and xs[-1] == 1.0 and np.all(xs[:-1] < xs[1:])
    x_iv = (xs[:-1], xs[1:])
    P_iv = [(np.ones(M_grid), np.ones(M_grid)), x_iv]
    for m in range(1, 8):
        t1 = iv_mul(iv_mul((float(2 * m + 1), float(2 * m + 1)), x_iv), P_iv[m])
        t2 = iv_mul((float(m), float(m)), P_iv[m - 1])
        P_iv.append(iv_div(iv_sub(t1, t2), (float(m + 1), float(m + 1))))
    E_iv = [iv_mul(isqrt_frac_iv(2 * m + 1), P_iv[m]) for m in range(9)]

    def eval_leg_poly(leg_vec, deg_max):
        acc = (np.zeros(M_grid), np.zeros(M_grid))
        for m in range(deg_max + 1):
            c_iv = (leg_vec[0][m, 0], leg_vec[1][m, 0])
            if c_iv[0] != 0.0 or c_iv[1] != 0.0:
                acc = iv_add(acc, iv_mul(c_iv, E_iv[m]))
        return acc

    p0_y = eval_leg_poly(leg_p0, 8)
    p1_y = eval_leg_poly(leg_p1, 7)
    p2_y = eval_leg_poly(leg_p2, 6)
    p0_inf = float(np.max(np.maximum(np.abs(p0_y[0]), np.abs(p0_y[1]))))
    p1_inf = float(np.max(np.maximum(np.abs(p1_y[0]), np.abs(p1_y[1]))))
    p2_inf = float(np.max(np.maximum(np.abs(p2_y[0]), np.abs(p2_y[1]))))

    # Strain tensor operator norm of U_{0,theta}(x,y) = 2 Re(e^{i(k0 x + th)} (phi_0', -i k0 phi_0)):
    # ||S(U_{0,th})||_op = sqrt((2 k0 phi_0')^2 sin^2 + (phi_0'' + k0^2 phi_0)^2 cos^2) <= max(|2 k0 phi_0'|, |phi_0'' + k0^2 phi_0|).
    A_y = iv_mul(iv_mul((2.0, 2.0), K0_IV), p1_y)
    B_y = iv_add(p2_y, iv_mul(k0_2, p0_y))
    sig_inf = float(max(
        np.max(np.maximum(np.abs(A_y[0]), np.abs(A_y[1]))),
        np.max(np.maximum(np.abs(B_y[0]), np.abs(B_y[1]))),
    ))

    # Build exact multiplication matrices by P_0(2y)..P_8(2y) up to size Ky = 64
    N_nl = 38          # n = 2..39 (M_nl = 40)
    M_nl = N_nl + 2
    M0_nl = N_nl + 14  # m = 1..52 for u_bar' => u_bar_R (m >= 53) has min deg 52 > 49 = max deg(phi_0 psi_{1,S})!
    K_nl = N_nl + 4    # 42
    K0_leg = M0_nl + 2 # 54
    Ky = M0_nl + 12    # 64

    Yb_lo = np.zeros((Ky, Ky))
    Yb_hi = np.zeros((Ky, Ky))
    for m in range(Ky - 1):
        val = iv_div(frac_to_iv(Fraction(m + 1, 2)), isqrt_frac_iv((2 * m + 1) * (2 * m + 3)))
        Yb_lo[m, m + 1], Yb_hi[m, m + 1] = val
        Yb_lo[m + 1, m], Yb_hi[m + 1, m] = val
    Xb = iv_mat_scale((Yb_lo, Yb_hi), (2.0, 2.0))
    Pm_mat = [(np.eye(Ky), np.eye(Ky)), Xb]
    for m in range(1, 8):
        t1 = iv_mat_scale(iv_matmul(Xb, Pm_mat[m]), (float(2 * m + 1), float(2 * m + 1)))
        t2 = iv_mat_scale(Pm_mat[m - 1], (float(m), float(m)))
        Pm_mat.append(iv_mat_scale(iv_mat_sub(t1, t2), frac_to_iv(Fraction(1, m + 1))))

    def build_mult_rect(leg_vec, deg_max, rows, cols):
        acc = (np.zeros((Ky, Ky)), np.zeros((Ky, Ky)))
        for m in range(deg_max + 1):
            c_iv = iv_mul((leg_vec[0][m, 0], leg_vec[1][m, 0]), isqrt_frac_iv(2 * m + 1))
            if c_iv[0] != 0.0 or c_iv[1] != 0.0:
                acc = iv_mat_add(acc, iv_mat_scale(Pm_mat[m], c_iv))
        return slice_block(acc, 0, rows, 0, cols)

    # --- 1) Infinite-dimensional upper bound on C01_perp ---
    B0_nl, B1_nl, _, _, _ = build_legendre_operators(N_nl)
    Mp0_01 = build_mult_rect(leg_p0, 8, K0_leg, K_nl)
    Mp1_01 = build_mult_rect(leg_p1, 7, K0_leg, K_nl)

    U0i_lo = np.zeros((K0_leg, M0_nl))
    U0i_hi = np.zeros((K0_leg, M0_nl))
    U0d_lo = np.zeros((K0_leg, M0_nl))
    U0d_hi = np.zeros((K0_leg, M0_nl))
    for col in range(M0_nl):
        m = col + 1
        U0d_lo[m, col] = 1.0
        U0d_hi[m, col] = 1.0
        cp = iv_div((1.0, 1.0), iv_mul((2.0, 2.0), isqrt_frac_iv((2 * m + 1) * (2 * m + 3))))
        cm = iv_neg(iv_div((1.0, 1.0), iv_mul((2.0, 2.0), isqrt_frac_iv((2 * m + 1) * (2 * m - 1)))))
        U0i_lo[m + 1, col], U0i_hi[m + 1, col] = cp
        U0i_lo[m - 1, col], U0i_hi[m - 1, col] = cm
    U0i = (U0i_lo, U0i_hi)
    U0d = (U0d_lo, U0d_hi)

    term_a = iv_mat_add(iv_matmul(Mp1_01, B1_nl), iv_mat_scale(iv_matmul(Mp0_01, B0_nl), k0_2))
    C01_mat = iv_mat_scale(
        iv_mat_sub(iv_matmul(iv_mat_T(U0d), iv_matmul(Mp1_01, B0_nl)), iv_matmul(iv_mat_T(U0i), term_a)),
        K0_IV,
    )

    M00_nl = iv_matmul(iv_mat_T(B0_nl), B0_nl)
    M11_nl = iv_matmul(iv_mat_T(B1_nl), B1_nl)
    M22_nl = (np.eye(N_nl), np.eye(N_nl))
    M_E1_nl = iv_mat_add(M11_nl, iv_mat_scale(M00_nl, k0_2))
    M_D1_nl = iv_mat_add(iv_mat_add(M22_nl, iv_mat_scale(M11_nl, iv_mul((2.0, 2.0), k0_2))), iv_mat_scale(M00_nl, k0_4))

    v_p0_nl = (np.zeros((N_nl, 1)), np.zeros((N_nl, 1)))
    v_p0_nl[0][:5, 0] = v_phi0[0][:5, 0]
    v_p0_nl[1][:5, 0] = v_phi0[1][:5, 0]
    u_con = iv_matmul(M_E1_nl, v_p0_nl)
    u_con_mat = iv_matmul(u_con, iv_mat_T(u_con))
    CtC_01 = iv_matmul(iv_mat_T(C01_mat), C01_mat)

    # Exact Lagrange-multiplier SPD certificate on {u_con^T c = 0}:
    # C01_SS^2 * M_D1_nl + 500 * u_con u_con^T - 2 * C01^T C01 > 0 => 2 ||C01 c||^2 <= C01_SS^2 (c^T M_D1 c)
    C01_SS = 0.0745
    chk_01 = iv_mat_sub(
        iv_mat_add(
            iv_mat_scale(M_D1_nl, (dn(C01_SS * C01_SS), dn(C01_SS * C01_SS))),
            iv_mat_scale(u_con_mat, (500.0, 500.0)),
        ),
        iv_mat_scale(CtC_01, (2.0, 2.0)),
    )
    certify_spd(chk_01, label="C01_SS")

    # Infinite y-tail bound on (all u_bar, u_{1,perp,R}) for n >= M_nl = 40
    rho0_nl = frac_to_iv(Fraction(1, (2 * M_nl - 1) * (2 * M_nl - 3)))
    C01_tail_iv = iv_mul(
        iv_mul(SQRT2_IV, K0_IV),
        iv_mul(
            iv_add(
                iv_mul((2.0, 2.0), (p1_inf, p1_inf)),
                iv_div(iv_add((p2_inf, p2_inf), iv_mul(k0_2, (p0_inf, p0_inf))), PI_IV),
            ),
            rho0_nl,
        ),
    )
    cross_d1 = iv_add(
        iv_mul(iv_mul((2.0, 2.0), k0_2), frac_to_iv(Fraction(1, (2 * M_nl - 3) * (2 * M_nl - 1)))),
        iv_mul(k0_4, frac_to_iv(Fraction(1, (2 * M_nl - 9) * (2 * M_nl - 11) * (2 * M_nl - 1) * (2 * M_nl - 3)))),
    )
    fac_S = float(iv_sqrt_scalar((1.0, up(1.0 + float(cross_d1[1]))))[1])
    C01_bound = float(up(up(fac_S * C01_SS) + float(C01_tail_iv[1])))

    # --- 2) Infinite-dimensional upper bounds on b_{k, k+1} for k = 1..5 ---
    # Split u_k = u_k^{(1)} (n=2..29) + u_k^{(2)} (n=30..43) + u_k^{(3)} (n>=44).
    # deg(S(phi_0) u^{(1)}) <= 39 < 42 <= min deg(u^{(3)}) => <u^{(1)}, S(phi_0) u^{(3)}> == 0 identically!
    N_ext = 42  # n = 2..43, M_ext = 44
    M_ext = N_ext + 2
    B0_e, B1_e, B2_e, _, _ = build_legendre_operators(N_ext)
    K_e = N_ext + 4
    Mp0_e = build_mult_rect(leg_p0, 8, K_e, K_e)
    Mp1_e = build_mult_rect(leg_p1, 7, K_e, K_e)
    M00_e = iv_matmul(iv_mat_T(B0_e), B0_e)
    M11_e = iv_matmul(iv_mat_T(B1_e), B1_e)
    M22_e = (np.eye(N_ext), np.eye(N_ext))

    b_SS_targets = {1: 0.0238, 2: 0.0290, 3: 0.0222, 4: 0.0165, 5: 0.0125}
    b_bounds = {}
    for k in range(1, 6):
        ka = iv_mul((float(k), float(k)), K0_IV)
        kb = iv_mul((float(k + 1), float(k + 1)), K0_IV)
        ka2 = iv_mul(ka, ka)
        kb2 = iv_mul(kb, kb)
        ka4 = iv_mul(ka2, ka2)
        kb4 = iv_mul(kb2, kb2)
        MDa = iv_mat_add(iv_mat_add(M22_e, iv_mat_scale(M11_e, iv_mul((2.0, 2.0), ka2))), iv_mat_scale(M00_e, ka4))
        MDb = iv_mat_add(iv_mat_add(M22_e, iv_mat_scale(M11_e, iv_mul((2.0, 2.0), kb2))), iv_mat_scale(M00_e, kb4))

        oma = iv_mat_sub(iv_mat_scale(B0_e, ka2), B2_e)
        omb = iv_mat_sub(iv_mat_scale(B0_e, kb2), B2_e)
        rhs1 = iv_mat_add(iv_matmul(Mp0_e, B1_e), iv_mat_scale(iv_matmul(Mp1_e, B0_e), (float(k + 1), float(k + 1))))
        lhs2 = iv_mat_sub(iv_mat_scale(iv_matmul(Mp1_e, B0_e), (float(k), float(k))), iv_matmul(Mp0_e, B1_e))
        Ck = iv_mat_scale(iv_mat_sub(iv_matmul(iv_mat_T(lhs2), omb), iv_matmul(iv_mat_T(oma), rhs1)), K0_IV)

        b_ss = b_SS_targets[k]
        chk_k = iv_sym_block(iv_mat_scale(MDa, (b_ss, b_ss)), Ck, iv_mat_scale(MDb, (b_ss, b_ss)))
        certify_spd(chk_k, label=f"b_SS[{k}]")

        def cross_fac(k2_iv, k4_iv):
            cr = iv_add(
                iv_mul(iv_mul((2.0, 2.0), k2_iv), frac_to_iv(Fraction(1, (2 * M_ext - 3) * (2 * M_ext - 1)))),
                iv_mul(k4_iv, frac_to_iv(Fraction(1, (2 * M_ext - 9) * (2 * M_ext - 11) * (2 * M_ext - 1) * (2 * M_ext - 3)))),
            )
            return float(iv_sqrt_scalar((1.0, up(1.0 + float(cr[1]))))[1])

        fac_a = cross_fac(ka2, ka4)
        fac_b = cross_fac(kb2, kb4)

        def r_bound(M_b, k2_iv):
            v = iv_add(
                frac_to_iv(Fraction(1, (2 * M_b - 1) ** 2)),
                iv_mul(k2_iv, frac_to_iv(Fraction(1, ((2 * M_b - 1) * (2 * M_b - 3)) ** 2))),
            )
            return float(iv_sqrt_scalar(v)[1])

        r2a, r3a = r_bound(30, ka2), r_bound(44, ka2)
        r2b, r3b = r_bound(30, kb2), r_bound(44, kb2)
        p1_hi = float(up(r2a * r3b))
        p2_hi = float(up(r3a * r2b))
        p3_hi = float(up(r3a * r3b))
        frob2 = float(up(up(up(p1_hi * p1_hi) + up(p2_hi * p2_hi)) + up(p3_hi * p3_hi)))
        frob = float(iv_sqrt_scalar((0.0, frob2))[1])
        b_tail = float(up(up(2.0 * sig_inf) * frob))
        b_bounds[k] = float(up(up(up(fac_a * fac_b) * b_ss) + b_tail))

    return {
        "v_phi0": v_phi0,
        "sig_inf": sig_inf,
        "C01_bound": C01_bound,
        "b_bounds": b_bounds,
    }

# ============================================================================
# 6. Full Infinite-Dimensional Certification for ALL Re in (0, 213]
# ============================================================================

def certify_classical_energy(G, N_fin, R0_F):
    """Lemma 1: Certify Re_E(1659/1000) > R0 = 177 (global stability for all Re in (0, 177])."""
    nu0 = frac_to_iv(Fraction(1) / R0_F)
    M_tail = N_fin + 2
    rho1_rho0 = frac_to_iv(Fraction(1, ((2 * M_tail - 1) ** 2) * (2 * M_tail - 3)))
    eps_nu = iv_mul(nu0, frac_to_iv(Fraction(1, 10000)))

    for k in (1, 2, 3):
        kk = iv_mul((float(k), float(k)), K0_IV)
        kk2 = iv_mul(kk, kk)
        kk4 = iv_mul(kk2, kk2)
        MD = iv_mat_add(iv_mat_add(G["M22"], iv_mat_scale(G["M11"], iv_mul((2.0, 2.0), kk2))), iv_mat_scale(G["M00"], kk4))
        Porr = iv_mat_scale(G["iS10"], kk)
        Q_full = iv_mat_sub(iv_mat_scale(MD, iv_sub(nu0, eps_nu)), Porr)
        mu_lo = float(iv_sub(iv_sub(nu0, eps_nu), iv_mul(kk, rho1_rho0))[0])
        certify_inf_single(Q_full, N_fin, mu_lo, label=f"Orr_R0_k={k}")

    # Analytic universal bound for ALL k >= 4: k4 / ((pi^2 + k4^2) * sqrt(pi^2 + 2*k4^2)) < nu0
    k4 = iv_mul((4.0, 4.0), K0_IV)
    k4_2 = iv_mul(k4, k4)
    pi2 = iv_mul(PI_IV, PI_IV)
    denom = iv_mul(iv_add(pi2, k4_2), iv_sqrt_scalar(iv_add(pi2, iv_mul((2.0, 2.0), k4_2))))
    orr_k4_hi = float(iv_div(k4, denom)[1])
    assert orr_k4_hi < float(nu0[0]), f"Analytic k>=4 Orr failed: {orr_k4_hi} >= {nu0[0]}"


def certify_quartic_endpoint(G, nl, N_fin, R_F, lam_F, c0_F, d2_F, c4_F, beta1_F, tag=""):
    """Certify dot(V)(tilde(u); lam) <= -EPS_DECAY * nu * D(tilde(u)) on ALL of H at rescaled (R, lam)."""
    nu = frac_to_iv(Fraction(1) / R_F)
    lam = frac_to_iv(lam_F)
    c0 = frac_to_iv(c0_F)
    abs_c0_iv = frac_to_iv(abs(c0_F))
    d2 = frac_to_iv(d2_F)
    c4 = frac_to_iv(c4_F)
    beta1 = frac_to_iv(beta1_F)
    M_tail = N_fin + 2
    rho1_sq = frac_to_iv(Fraction(1, (2 * M_tail - 1) ** 2))
    rho0_sq = frac_to_iv(Fraction(1, ((2 * M_tail - 1) * (2 * M_tail - 3)) ** 2))
    rho1_rho0 = frac_to_iv(Fraction(1, ((2 * M_tail - 1) ** 2) * (2 * M_tail - 3)))

    # 0. Exact rational coercivity of V(u): V(u) >= min(1 - d2^2/(2 c4), 1 + c0) E(u) = (1/2) E(u)
    assert c0_F > -1 and d2_F * d2_F < 2 * c4_F

    # 1. Pure k = 0 (Part 0a): exact sum-of-squares bound eta_0 = 1 - (d2*(1 + sqrt(14)/(2*pi)))^2 / (4*c4)
    eff_b0 = iv_mul(d2, iv_add((1.0, 1.0), iv_div(SQRT14_IV, iv_mul((2.0, 2.0), PI_IV))))
    eta_0_lo = float(iv_sub((1.0, 1.0), iv_div(iv_mul(eff_b0, eff_b0), iv_mul((4.0, 4.0), c4)))[0])
    eta_0_use = float(dn(eta_0_lo - EPS_DECAY))
    assert eta_0_use > 0.5, f"eta_0_use too small: {eta_0_use}"

    phimp_inf = iv_mul(iv_mul((2.0, 2.0), d2), PHI_M_SCALE_IV)
    phimp_L2_sq = iv_mul((42.0, 42.0), iv_mul(d2, d2))

    # 2. Certify quartic dissipation -H2_k >= e2_cert[k] * (2 * nu * MD_k) for k = 1..5
    MD_k, ME_k, Porr_k, H2_k, e2_cert = {}, {}, {}, {}, {}
    for k in range(1, 6):
        kk = iv_mul((float(k), float(k)), K0_IV)
        kk2 = iv_mul(kk, kk)
        kk4 = iv_mul(kk2, kk2)
        MD = iv_mat_add(iv_mat_add(G["M22"], iv_mat_scale(G["M11"], iv_mul((2.0, 2.0), kk2))), iv_mat_scale(G["M00"], kk4))
        ME = iv_mat_add(G["M11"], iv_mat_scale(G["M00"], kk2))
        Porr = iv_mat_scale(G["iS10"], kk)
        Pphim = iv_mat_scale(G["iW10"], kk)
        neg_H2 = iv_mat_scale(
            iv_mat_add(
                iv_mat_scale(iv_mat_sub(iv_mat_scale(MD, nu), iv_mat_scale(Porr, lam)), iv_mul((2.0, 2.0), c4)),
                iv_mat_scale(Pphim, d2),
            ),
            (2.0, 2.0),
        )
        MD_k[k], ME_k[k], Porr_k[k], H2_k[k] = MD, ME, Porr, neg_H2

        # Untrusted midpoint estimate to choose certified target e2_c (95% of approximate minimum eigenvalue)
        nH2_mid = 0.5 * (neg_H2[0][:N_fin, :N_fin] + neg_H2[1][:N_fin, :N_fin])
        MD_mid = 0.5 * (MD[0][:N_fin, :N_fin] + MD[1][:N_fin, :N_fin])
        Linv = np.linalg.inv(np.linalg.cholesky(MD_mid))
        min_ev = float(np.min(np.linalg.eigvalsh(Linv @ nH2_mid @ Linv.T)) / (2.0 * float(nu[1])))
        e2_c = float(dn(0.95 * min_ev))
        assert e2_c > 1.0, f"e2_c[{k}] too small: {e2_c}"

        Q_h2 = iv_mat_sub(neg_H2, iv_mat_scale(MD, iv_mul((2.0, 2.0), iv_mul((e2_c, e2_c), nu))))
        a_h2 = iv_mul((2.0, 2.0), iv_mul(nu, iv_sub(iv_mul((2.0, 2.0), c4), (e2_c, e2_c))))
        W_h2 = iv_add(iv_mul(iv_mul((4.0, 4.0), c4), lam), iv_mul((2.0, 2.0), phimp_inf))
        mu_h2 = float(iv_sub(a_h2, iv_mul(iv_mul(W_h2, kk), rho1_rho0))[0])
        certify_inf_single(Q_h2, N_fin, mu_h2, label=f"{tag}_H2_k={k}")
        e2_cert[k] = e2_c

    # 3. Universal analytic bounds for ALL k >= 6
    k6 = iv_mul((6.0, 6.0), K0_IV)
    k6_2 = iv_mul(k6, k6)
    k7 = iv_mul((7.0, 7.0), K0_IV)
    k7_2 = iv_mul(k7, k7)
    pi2 = iv_mul(PI_IV, PI_IV)
    C_orr6 = iv_div(k6, iv_mul(iv_add(pi2, k6_2), iv_sqrt_scalar(iv_add(pi2, iv_mul((2.0, 2.0), k6_2)))))
    e2_6_lo = float(iv_sub(
        iv_mul((2.0, 2.0), c4),
        iv_div(iv_mul(iv_add(iv_mul(iv_mul((2.0, 2.0), c4), lam), phimp_inf), C_orr6), nu),
    )[0])
    assert e2_6_lo > 20.0, f"e2_6_lo too small: {e2_6_lo}"

    orr_ratio6 = iv_div(iv_mul(lam, C_orr6), nu)
    d2_6_lo = float(iv_sub((1.0, 1.0), orr_ratio6)[0])
    d2_6_hi = float(iv_add((1.0, 1.0), orr_ratio6)[1])
    schur_6_hi = float(iv_div(
        iv_mul(iv_mul((0.5, 0.5), iv_mul(d2, d2)), iv_mul((d2_6_hi, d2_6_hi), (d2_6_hi, d2_6_hi))),
        (e2_6_lo, e2_6_lo),
    )[1])
    grpc_6_hi = float(iv_div(phimp_L2_sq, iv_mul(iv_mul((16.0, 16.0), c4), iv_add(pi2, k6_2)))[1])
    eta_6_lo = float(dn(dn(d2_6_lo - schur_6_hi) - grpc_6_hi))
    eta_6_use = float(dn(eta_6_lo - EPS_DECAY))
    assert eta_6_use > 0.2, f"eta_6_use too small: {eta_6_use}"

    b_k6_hi = float(iv_div(
        iv_mul((2.0, 2.0), (nl["sig_inf"], nl["sig_inf"])),
        iv_sqrt_scalar(iv_mul(iv_add(pi2, k6_2), iv_add(pi2, k7_2))),
    )[1])
    nl_k6 = float(iv_mul(abs_c0_iv, (b_k6_hi, b_k6_hi))[1])
    bud_k6 = float(iv_mul(
        iv_mul((2.0, 2.0), nu),
        iv_sqrt_scalar(iv_mul((eta_6_use, eta_6_use), (e2_6_lo, e2_6_lo))),
    )[0])
    assert nl_k6 < bud_k6, f"{tag} k>=6 pairing failed: {nl_k6} >= {bud_k6}"

    # 4. Certify k = 2, 3, 4, 5 via exact infinite-dimensional 2x2 Schur LMI
    eta_k_cert = {}
    for k in range(2, 6):
        kk = iv_mul((float(k), float(k)), K0_IV)
        kk2 = iv_mul(kk, kk)
        neg_Ek_dot = iv_mat_scale(iv_mat_sub(iv_mat_scale(MD_k[k], nu), iv_mat_scale(Porr_k[k], lam)), (2.0, 2.0))
        cost_c_mat = iv_mat_scale(ME_k[k], iv_div(iv_mul(phimp_L2_sq, nu), iv_mul((8.0, 8.0), c4)))
        A_raw = iv_mat_sub(neg_Ek_dot, cost_c_mat)

        # Untrusted midpoint Schur estimate to pick certified target eta_c (90% of achievable)
        A_m = 0.5 * (A_raw[0][:N_fin, :N_fin] + A_raw[1][:N_fin, :N_fin])
        E_m = 0.5 * (neg_Ek_dot[0][:N_fin, :N_fin] + neg_Ek_dot[1][:N_fin, :N_fin])
        H_m = 0.5 * (H2_k[k][0][:N_fin, :N_fin] + H2_k[k][1][:N_fin, :N_fin])
        S_m = A_m - 0.5 * (float(d2_F) ** 2) * (E_m @ np.linalg.solve(H_m, E_m))
        MD_m = 0.5 * (MD_k[k][0][:N_fin, :N_fin] + MD_k[k][1][:N_fin, :N_fin])
        Linv = np.linalg.inv(np.linalg.cholesky(MD_m))
        ev_est = float(np.min(np.linalg.eigvalsh(Linv @ S_m @ Linv.T)) / (2.0 * float(nu[1])))
        eta_c = float(dn(0.90 * ev_est))
        assert eta_c > 0.02, f"{tag} eta_c[{k}] too small: {eta_c}"

        A_k = iv_mat_sub(A_raw, iv_mat_scale(MD_k[k], iv_mul((2.0, 2.0), iv_mul((eta_c, eta_c), nu))))
        B_k = iv_mat_scale(neg_Ek_dot, iv_mul((0.5, 0.5), d2))
        C_k = iv_mat_scale(H2_k[k], (0.5, 0.5))

        a_diag = float(iv_mul((2.0, 2.0), iv_mul(nu, iv_sub((1.0, 1.0), (eta_c, eta_c))))[0])
        b_diag = float(iv_mul(d2, nu)[1])
        c_diag = float(iv_mul((2.0, 2.0), iv_mul(c4, nu))[0])
        c_me_fac = iv_mul(iv_div(iv_mul(phimp_L2_sq, nu), iv_mul((8.0, 8.0), c4)), iv_add(rho1_sq, iv_mul(kk2, rho0_sq)))
        pert_a = float(iv_add(iv_mul(iv_mul((2.0, 2.0), lam), iv_mul(kk, rho1_rho0)), c_me_fac)[1])
        pert_b = float(iv_mul(d2, iv_mul(lam, iv_mul(kk, rho1_rho0)))[1])
        W_c = iv_add(iv_mul(iv_mul((2.0, 2.0), c4), lam), phimp_inf)
        pert_c = float(iv_mul(W_c, iv_mul(kk, rho1_rho0))[1])
        certify_inf_2x2(A_k, B_k, C_k, N_fin, a_diag, b_diag, c_diag, pert_a, pert_b, pert_c, label=f"{tag}_Schur2x2_k={k}")
        eta_k_cert[k] = eta_c

    # Check staggered pairings k = 2x3, 3x4, 4x5, 5x6
    e2_cert[6] = e2_6_lo
    for k in range(2, 6):
        nl_k = float(iv_mul(abs_c0_iv, (nl["b_bounds"][k], nl["b_bounds"][k]))[1])
        eta_use = float(dn(eta_k_cert[k] - EPS_DECAY))
        assert eta_use > 0.0
        bud_k = float(iv_mul(
            iv_mul((2.0, 2.0), nu),
            iv_sqrt_scalar(iv_mul((eta_use, eta_use), (e2_cert[k + 1], e2_cert[k + 1]))),
        )[0])
        assert nl_k < bud_k, f"{tag} k={k}x{k+1} pairing failed: {nl_k} >= {bud_k}"

    # 5. Certify k = 1: (1x2) pairing, (0x1) pairing, D_{1,perp} <= 1.001*D_1, and 2x2 Schur LMI
    nl_12 = float(iv_mul(abs_c0_iv, (nl["b_bounds"][1], nl["b_bounds"][1]))[1])
    nl_12_sq = iv_mul((nl_12, nl_12), (nl_12, nl_12))
    th12 = float(iv_div(
        iv_mul(nl_12_sq, (1.01, 1.01)),
        iv_mul(iv_mul((4.0, 4.0), iv_mul(nu, nu)), (e2_cert[2], e2_cert[2])),
    )[1])
    # Explicitly verify (k=1 x k=2) AM-GM inequality with th12
    bud_12 = float(iv_mul(
        iv_mul((2.0, 2.0), nu),
        iv_sqrt_scalar(iv_mul((th12, th12), (e2_cert[2], e2_cert[2]))),
    )[0])
    assert nl_12 < bud_12, f"{tag} k=1x2 pairing failed: {nl_12} >= {bud_12}"

    k0_2 = iv_mul(K0_IV, K0_IV)
    L0_real = iv_mat_scale(iv_mat_add(iv_mat_add(G["miY11"], iv_mat_scale(G["miY00"], k0_2)), G["iS10"]), K0_IV)
    A_lin_T = iv_mat_add(iv_mat_scale(MD_k[1], iv_neg(nu)), iv_mat_scale(iv_mat_T(L0_real), lam))
    v_phi0 = nl["v_phi0"]
    u_E = iv_matmul(ME_k[1], v_phi0)
    u_L = iv_matmul(A_lin_T, v_phi0)
    P_lin = iv_mat_scale(iv_mat_add(iv_matmul(u_E, iv_mat_T(u_L)), iv_matmul(u_L, iv_mat_T(u_E))), c0)
    neg_E1_dot = iv_mat_scale(iv_mat_sub(iv_mat_scale(MD_k[1], nu), iv_mat_scale(Porr_k[1], lam)), (2.0, 2.0))
    neg_A0 = iv_mat_sub(neg_E1_dot, P_lin)

    N_tot = N_fin + 5
    Q_perp = iv_mat_sub((np.eye(N_tot), np.eye(N_tot)), iv_matmul(v_phi0, iv_mat_T(u_E)))
    MD1_perp = iv_matmul(iv_mat_T(Q_perp), iv_matmul(MD_k[1], Q_perp))

    # Certify D_{1,perp} <= alpha_perp * D_1 on ALL of H_0^2(-1/2, 1/2)
    alpha_perp_iv = frac_to_iv(Fraction(1001, 1000))
    Q_aperp = iv_mat_sub(iv_mat_scale(MD_k[1], alpha_perp_iv), MD1_perp)
    certify_inf_single(Q_aperp, N_fin, float(iv_sub(alpha_perp_iv, (1.0, 1.0))[0]), label=f"{tag}_alpha_perp")

    cost_0b_mat = iv_mat_scale(ME_k[1], iv_div(iv_mul(phimp_L2_sq, nu), iv_mul(iv_mul((8.0, 8.0), c4), beta1)))
    th12_eps = float(up(th12 + EPS_DECAY))
    A1_base = iv_mat_sub(
        iv_mat_sub(neg_A0, cost_0b_mat),
        iv_mat_scale(MD_k[1], iv_mul((2.0, 2.0), iv_mul((th12_eps, th12_eps), nu))),
    )

    nl_01 = float(iv_mul(abs_c0_iv, (nl["C01_bound"], nl["C01_bound"]))[1])
    e2_1_eff = iv_div((e2_cert[1], e2_cert[1]), alpha_perp_iv)
    bud_01_a = float(iv_mul(iv_mul((2.0, 2.0), nu), iv_sqrt_scalar(iv_mul((eta_0_use, eta_0_use), e2_1_eff)))[0])
    rem_01 = max(0.0, float(up(nl_01 - bud_01_a)))
    if rem_01 == 0.0:
        d1_perp = 0.01
    else:
        one_m_b1 = iv_sub((1.0, 1.0), beta1)
        rem_01_sq = iv_mul((rem_01, rem_01), (rem_01, rem_01))
        d1_perp = float(iv_div(
            iv_mul(rem_01_sq, (1.10, 1.10)),
            iv_mul(iv_mul((8.0, 8.0), iv_mul(nu, nu)), iv_mul(c4, one_m_b1)),
        )[1])
    bud_01_b = float(iv_mul(
        iv_mul((2.0, 2.0), nu),
        iv_sqrt_scalar(iv_mul(iv_mul((2.0, 2.0), iv_mul(c4, iv_sub((1.0, 1.0), beta1))), (d1_perp, d1_perp))),
    )[0])
    assert nl_01 < float(dn(bud_01_a + bud_01_b)), f"{tag} 01 check failed: {nl_01} >= {bud_01_a + bud_01_b}"

    A_1 = iv_mat_sub(A1_base, iv_mat_scale(MD1_perp, iv_mul((2.0, 2.0), iv_mul((d1_perp, d1_perp), nu))))
    B_1 = iv_mat_scale(neg_E1_dot, iv_mul((0.5, 0.5), d2))
    C_1 = iv_mat_scale(H2_k[1], (0.5, 0.5))

    tot_res1 = float(up(th12_eps + d1_perp))
    a_diag1 = float(iv_mul((2.0, 2.0), iv_mul(nu, iv_sub((1.0, 1.0), (tot_res1, tot_res1))))[0])
    b_diag1 = float(iv_mul(d2, nu)[1])
    c_diag1 = float(iv_mul((2.0, 2.0), iv_mul(c4, nu))[0])
    c0b_fac = iv_mul(
        iv_div(iv_mul(phimp_L2_sq, nu), iv_mul(iv_mul((8.0, 8.0), c4), beta1)),
        iv_add(rho1_sq, iv_mul(k0_2, rho0_sq)),
    )
    pert_a1 = float(iv_add(iv_mul(iv_mul((2.0, 2.0), lam), iv_mul(K0_IV, rho1_rho0)), c0b_fac)[1])
    pert_b1 = float(iv_mul(d2, iv_mul(lam, iv_mul(K0_IV, rho1_rho0)))[1])
    W_c1 = iv_add(iv_mul(iv_mul((2.0, 2.0), c4), lam), phimp_inf)
    pert_c1 = float(iv_mul(W_c1, iv_mul(K0_IV, rho1_rho0))[1])
    certify_inf_2x2(A_1, B_1, C_1, N_fin, a_diag1, b_diag1, c_diag1, pert_a1, pert_b1, pert_c1, label=f"{tag}_Schur2x2_k=1")

    return {
        "eta_0": eta_0_lo, "th12": th12, "d1_perp": d1_perp,
        "nl_01": nl_01, "bud_01": float(dn(bud_01_a + bud_01_b)),
        "e2_1": e2_cert[1], "e2_2": e2_cert[2], "eta_2": eta_k_cert[2], "eta_6": eta_6_lo,
    }


def main():
    N_fin = 28  # n = 2..29 (M_tail = 30), +5 buffer modes -> N_tot = 33
    G = build_real_gram_matrices(N_fin + 5)

    # Lemma 1: Classical energy stability for all Re in (0, 177]
    R0_F = Fraction(177, 1)
    certify_classical_energy(G, N_fin, R0_F)

    # Nonlinear bounds for explicit degree-8 mode phi_0
    nl = build_phi0_and_nonlinear_bounds(G, N_fin)

    # Theorem: Rank-1 quartic Lyapunov global stability for all Re in [177, 213]
    R_F = Fraction(213, 1)
    c0_F = Fraction(-1, 2)
    d2_F = Fraction(544, 100)
    c4_F = Fraction(62, 1)
    beta1_F = Fraction(46, 100)

    r1 = certify_quartic_endpoint(G, nl, N_fin, R_F, Fraction(1, 1), c0_F, d2_F, c4_F, beta1_F, tag="lam=1")
    r0 = certify_quartic_endpoint(G, nl, N_fin, R_F, R0_F / R_F, c0_F, d2_F, c4_F, beta1_F, tag="lam=177/213")

    print(f"Certified classical energy stability for all Re in (0, {R0_F}]")
    print(f"Nonlinear bounds (deg-8 poly phi_0): C01_perp <= {nl['C01_bound']:.6f}, sig_inf <= {nl['sig_inf']:.4f}, "
          f"b_1..5 <= {[round(nl['b_bounds'][k], 5) for k in range(1, 6)]}")
    print(f"Certified lam=1:       eta0={r1['eta_0']:.4f}, th12={r1['th12']:.5f}, d1p={r1['d1_perp']:.4f}, "
          f"01:{r1['nl_01']:.5f}<{r1['bud_01']:.5f}, e2_1={r1['e2_1']:.2f}, eta2={r1['eta_2']:.4f}, eta6={r1['eta_6']:.4f}")
    print(f"Certified lam=177/213: eta0={r0['eta_0']:.4f}, th12={r0['th12']:.5f}, d1p={r0['d1_perp']:.4f}, "
          f"01:{r0['nl_01']:.5f}<{r0['bud_01']:.5f}, e2_1={r0['e2_1']:.2f}, eta2={r0['eta_2']:.4f}, eta6={r0['eta_6']:.4f}")
    print(f"ALL 31 INFINITE-DIMENSIONAL INTERVAL CHOLESKY & TAIL CHECKS PASSED FOR ALL Re IN (0, {R_F}]!")
    print(json.dumps({"interval": ["0", f"1/{R_F}"]}))


if __name__ == "__main__":
    main()
