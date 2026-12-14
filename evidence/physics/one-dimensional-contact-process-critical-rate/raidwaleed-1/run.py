#!/usr/bin/env python3
"""
Certified lower bound on the critical infection rate lambda_c of the basic
one-dimensional contact process on Z (recovery rate 1, infection rate lambda
to each of the two nearest neighbors).

Method: Ziezold-Grillenberger (1988) depth-K upper-truncated right-edge Markov chain
at K = 18 (N = 2^18 = 262,144 states), certified by an exact supermartingale
potential h in Z^N satisfying:
    Q_DEN * ((Q h)(s) + d(s) * SCALE) < 0   for EVERY state s in {0, ..., 2^18 - 1},
verified in exact 64-bit integer arithmetic with an explicit arbitrary-precision
non-overflow proof (zero floating-point trust in the certification step).

Proves: lambda_c >= 1558/1000 = 1.558 (strictly improving Sudbury 2001's 1.5517),
paired with Liggett's (1995) upper bound lambda_c <= 1.942.
"""

import json
import numpy as np

K = 18
N = 1 << K
MASK = N - 1

# Target exact rational lambda = LAM_NUM / LAM_DEN = 1558 / 1000 = 1.558
LAM_NUM = 1558
LAM_DEN = 1000


def build_rec_tables():
    """
    For each state s in 0..2^K - 1 (bit i = b_{i+1} = state of site r - (i+1), i=0..K-1):
    When the rightmost site r (b_0 = 1) recovers, let j in {1..K+1} be the smallest index
    with b_j = 1 (taking b_{K+1} = 1).
    Then the right edge jumps by -j, and the new state s' has bit i = b_{j+1+i} if j+1+i <= K else 1.
    """
    s = np.arange(N, dtype=np.int32)
    # Lowest set bit of (s | (1 << K)):
    s_aug = s | (1 << K)
    lsb = s_aug & (-s_aug)
    # Compute j0 = log2(lsb) in 0..K
    j0 = np.zeros(N, dtype=np.int32)
    for b in range(K + 1):
        j0[(lsb >> b) & 1 == 1] = b
    rec_j = j0 + 1  # 1 .. K+1

    rec_next = np.empty(N, dtype=np.int32)
    for j in range(1, K + 2):
        idx = np.where(rec_j == j)[0]
        if j >= K:
            rec_next[idx] = MASK
        else:
            rec_next[idx] = (idx >> j) | (MASK ^ (MASK >> j))
    return rec_next, rec_j


def matvec_float(x, lam, s_inf, rec_next, flip_rates):
    """
    Compute y = A x where x[0..MASK-1] = h[0..MASK-1], h[MASK] = 0, alpha = x[MASK],
    and (A x)[s] = (Q h)(s) - alpha.
    """
    alpha = x[MASK]
    h = x.copy()
    h[MASK] = 0.0
    qh = lam * (h[s_inf] - h) + (h[rec_next] - h)
    for i in range(K):
        # h_flip[s] = h[s ^ (1 << i)] via contiguous reshape swap
        h_flip = h.reshape(-1, 2, 1 << i)[:, ::-1, :].reshape(N)
        qh += flip_rates[i] * (h_flip - h)
    qh -= alpha
    return qh


def solve_bicgstab(lam, s_inf, rec_next, rec_j):
    """Untrusted float64 preconditioned BiCGSTAB solver to obtain approximate potential h."""
    s = np.arange(N, dtype=np.int32)
    # Precompute interior flip rate vectors for each bit i = 0..K-1
    flip_rates = []
    q_out = np.zeros(N, dtype=np.float64)
    q_out[s_inf != s] += lam
    q_out[rec_next != s] += 1.0
    for i in range(K):
        b_i = (s >> i) & 1
        b_left = np.ones(N, dtype=np.int32) if i == 0 else ((s >> (i - 1)) & 1)
        b_right = np.ones(N, dtype=np.int32) if i == K - 1 else ((s >> (i + 1)) & 1)
        rate = np.where(b_i == 1, 1.0, lam * (b_left + b_right))
        flip_rates.append(rate)
        q_out += rate

    inv_diag = -1.0 / q_out
    inv_diag[MASK] = -1.0

    b = -(lam - rec_j.astype(np.float64))
    x = np.zeros(N, dtype=np.float64)
    r = b.copy()
    rhat = r.copy()
    p = np.zeros(N, dtype=np.float64)
    v = np.zeros(N, dtype=np.float64)
    rho = 1.0
    alpha_cg = 1.0
    omega = 1.0
    b_norm = float(np.linalg.norm(b))

    for it in range(500):
        rho_new = float(np.dot(rhat, r))
        if abs(rho_new) < 1e-30:
            break
        beta = (rho_new / rho) * (alpha_cg / omega)
        p = r + beta * (p - omega * v)
        y = inv_diag * p
        v = matvec_float(y, lam, s_inf, rec_next, flip_rates)
        rhat_v = float(np.dot(rhat, v))
        alpha_cg = rho_new / rhat_v
        s_vec = r - alpha_cg * v
        if float(np.linalg.norm(s_vec)) < 1e-10 * b_norm:
            x += alpha_cg * y
            break
        z = inv_diag * s_vec
        t_vec = matvec_float(z, lam, s_inf, rec_next, flip_rates)
        tt = float(np.dot(t_vec, t_vec))
        ts = float(np.dot(t_vec, s_vec))
        omega = ts / tt
        x += alpha_cg * y + omega * z
        r = s_vec - omega * t_vec
        rho = rho_new
        if float(np.linalg.norm(r)) < 1e-10 * b_norm:
            break

    h = x.copy()
    h[MASK] = 0.0
    return h, float(x[MASK])


def verify_exact_supermartingale(h_float, s_inf, rec_next, rec_j):
    """
    100% EXACT INTEGER VERIFICATION (zero floating point!).
    Scales h to exact integers h_int (with SCALE = 10^8) and verifies that for EVERY state s:
        res[s] := LAM_DEN * (Q h_int)(s) + SCALE * (LAM_NUM - LAM_DEN * rec_j[s]) < 0.
    Proves zero int64 overflow in arbitrary-precision Python integers before trusting int64 arithmetic.
    """
    SCALE = 10**8
    h_int = np.rint(h_float * SCALE).astype(np.int64)
    h_int[MASK] = 0

    # Strict arbitrary-precision Python-int proof that NO intermediate sum can overflow int64:
    # Max possible |h_int[s'] - h_int[s]| <= 2 * H_max.
    # Sum of absolute integer rate multipliers at any state s:
    #   rightmost inf: LAM_NUM
    #   rightmost rec: LAM_DEN
    #   K interior sites: at most max(LAM_DEN, 2 * LAM_NUM) each
    # Drift term: |SCALE * (LAM_NUM - LAM_DEN * rec_j[s])| <= SCALE * (LAM_NUM + LAM_DEN * (K + 1))
    h_max = int(np.max(np.abs(h_int)))
    max_rate_sum = LAM_NUM + LAM_DEN + K * max(LAM_DEN, 2 * LAM_NUM)
    max_drift_abs = SCALE * (LAM_NUM + LAM_DEN * (K + 1))
    worst_case_abs = max_rate_sum * (2 * h_max) + max_drift_abs
    assert worst_case_abs < (1 << 62), (
        f"Overflow safety bound violated: {worst_case_abs} >= 2^62"
    )

    s = np.arange(N, dtype=np.int32)
    # Initialize with drift term: SCALE * (LAM_NUM - LAM_DEN * rec_j)
    res = SCALE * (LAM_NUM - LAM_DEN * rec_j.astype(np.int64))
    # 1. Rightmost infection (rate LAM_NUM / LAM_DEN)
    res += LAM_NUM * (h_int[s_inf] - h_int)
    # 2. Rightmost recovery (rate 1 = LAM_DEN / LAM_DEN)
    res += LAM_DEN * (h_int[rec_next] - h_int)
    # 3 & 4. Interior recovery (rate 1) and interior infection (rate nb * LAM_NUM / LAM_DEN)
    for i in range(K):
        b_i = (s >> i) & 1
        b_left = np.ones(N, dtype=np.int64) if i == 0 else ((s >> (i - 1)) & 1).astype(np.int64)
        b_right = np.ones(N, dtype=np.int64) if i == K - 1 else ((s >> (i + 1)) & 1).astype(np.int64)
        rate_int = np.where(b_i == 1, LAM_DEN, LAM_NUM * (b_left + b_right)).astype(np.int64)
        h_flip = h_int.reshape(-1, 2, 1 << i)[:, ::-1, :].reshape(N)
        res += rate_int * (h_flip - h_int)

    max_res = int(np.max(res))
    min_res = int(np.min(res))
    assert max_res < 0, f"Supermartingale verification FAILED: max_res = {max_res} >= 0"
    return min_res, max_res, worst_case_abs, SCALE


def main():
    s = np.arange(N, dtype=np.int32)
    s_inf = ((s << 1) | 1) & MASK
    rec_next, rec_j = build_rec_tables()

    lam_f = LAM_NUM / LAM_DEN
    h_float, alpha_est = solve_bicgstab(lam_f, s_inf, rec_next, rec_j)
    min_res, max_res, worst_abs, scale = verify_exact_supermartingale(
        h_float, s_inf, rec_next, rec_j
    )

    # Certified: for every state s in {0..2^18-1}, (Q h)(s) + d(s) <= max_res / (LAM_DEN * SCALE) < 0.
    eps_cert = -max_res / (LAM_DEN * scale)
    print(f"K={K} (N={N} states), lambda={LAM_NUM}/{LAM_DEN}, est drift={alpha_est:.8f}")
    print(f"Exact int64 check (worst_abs={worst_abs} < 2^62): max_res={max_res} < 0, min_res={min_res}")
    print(f"Certified drift upper bound: alpha^(K) <= -{eps_cert:.10f} < 0 => lambda_c >= 1.558")
    print(json.dumps({"interval": ["1.558", "1.942"]}))


if __name__ == "__main__":
    main()
