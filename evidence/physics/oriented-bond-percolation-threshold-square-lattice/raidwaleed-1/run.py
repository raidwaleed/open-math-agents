#!/usr/bin/env python3
"""
Certified lower bound on the critical probability p_c of two-dimensional
oriented bond percolation on the square lattice Z^2.

Method: Depth-K True-Wall upper-truncated right-edge Markov chain at K = 16
(N = 2^16 = 65,536 states) with exact O(K * 2^(K+2)) factored transition operator.
At p = 51/80 = 0.6375 (strictly above Couronne 2023's 0.636893), we construct
an exact integer supermartingale potential h in Z^N and verify in 100% exact
unbounded Python integer arithmetic (zero floating point) that:
    (P h)(s) - h(s) + d(s) < 0   for EVERY state s in {0, ..., 2^16 - 1}.
Combined with Liggett's (1995) upper bound p_c <= 2/3, this certifies
p_c in [0.6375, 2/3].
"""

import json
import numpy as np

K = 16
N = 1 << K
MASK = N - 1
N4 = 1 << (K + 2)
HI_BIT = 1 << (K + 1)

# Exact rational p = 51 / 80 = 0.6375
# Common denominator per bit step: DEN = 80^2 = 6400
#   p  = 51/80 = 4080/6400,  1 - p  = 29/80 = 2320/6400
#   p2 = 2p - p^2 = 5559/6400,  1 - p2 = (1 - p)^2 = 841/6400
P_NUM = 51
P_DEN = 80
DEN = P_DEN * P_DEN                    # 6400
Q1_NUM = P_NUM * P_DEN                 # 4080
Q1_COMP = (P_DEN - P_NUM) * P_DEN      # 2320
Q2_NUM = 2 * P_NUM * P_DEN - P_NUM * P_NUM  # 5559
Q2_COMP = (P_DEN - P_NUM) ** 2         # 841

assert Q1_NUM + Q1_COMP == DEN
assert Q2_NUM + Q2_COMP == DEN


def precompute_stage2_tables():
    """
    For every c in 1..2^(K+2)-1 (representing bits c_0 .. c_{K+1}):
    jstar = lowest set bit of c in {0 .. K+1}.
    - If jstar == 0: need = 0, lo = (c >> 1) & MASK, drift = +1.
    - If jstar >= 1: need = jstar - 1 in {0 .. K}, lo = c >> (jstar + 1), drift = 1 - 2*jstar.
    Returns grouping indices by `need` for fast vectorized Stage 2.
    """
    c = np.arange(1, N4, dtype=np.int32)
    lsb = c & (-c)
    jstar = np.zeros(N4 - 1, dtype=np.int32)
    for b in range(K + 2):
        jstar[(lsb >> b) & 1 == 1] = b
    dr = 1 - 2 * jstar
    need = np.where(jstar == 0, 0, jstar - 1)
    lo = np.where(jstar == 0, (c >> 1) & MASK, c >> (jstar + 1))

    # Group indices c (1..N4-1) by need in 0..K
    groups = []
    for nd in range(K + 1):
        idx = np.where(need == nd)[0]
        groups.append((idx + 1, lo[idx], dr[idx]))
    return groups


def apply_P_float(h, groups, include_drift=True):
    """
    Vectorized float64 computation of (P h)(s) + (d(s) if include_drift else 0).
    """
    p = P_NUM / P_DEN
    q = 1.0 - p
    p2 = Q2_NUM / DEN
    q2 = 1.0 - p2

    # Stage 2 backward: E_h[need][lo] for need = 0..K
    E_h = [h]
    for nd in range(1, K + 1):
        prev = E_h[-1]
        half = 1 << (K - nd)
        E_h.append(q2 * prev[:half] + p2 * prev[half:])

    f = np.empty(N4, dtype=np.float64)
    # Case B: c == 0
    drift0 = (-(2.0 * K + 3.0) - 2.0 * q2 / p2) if include_drift else 0.0
    f[0] = E_h[K][0] + drift0
    # Case A: c != 0
    for nd in range(K + 1):
        c_idx, lo_idx, dr_vals = groups[nd]
        if include_drift:
            f[c_idx] = E_h[nd][lo_idx] + dr_vals
        else:
            f[c_idx] = E_h[nd][lo_idx]

    # Stage 1 backward:
    # Step j = K + 1: integrate out c_{K+1} at bit K+1
    cur = f
    v0 = cur[:HI_BIT]
    v1 = cur[HI_BIT:]
    nxt = np.empty(N4, dtype=np.float64)
    nxt[:HI_BIT] = q * v0 + p * v1       # b_K = 0 -> prob p
    nxt[HI_BIT:] = q2 * v0 + p2 * v1     # b_K = 1 -> prob p2
    cur = nxt

    # Steps j = K down to 1:
    # `cur` is indexed by (bit K+1 = b_j, bits j+1..K = b_{j+1}..b_K, bit j = c_j, bits 0..j-1 = c_0..c_{j-1})
    # Reshape as (2 [b_j], 1<<(K-j) [b_{j+1}..b_K], 2 [c_j], 1<<j [c_0..c_{j-1}])
    # Output `nxt` is indexed by (bit K+1 = b_{j-1}, bits j+1..K = b_{j+1}..b_K, bit j = b_j, bits 0..j-1 = c_0..c_{j-1})
    # Reshape as (2 [b_{j-1}], 1<<(K-j), 2 [b_j], 1<<j)
    for j in range(K, 0, -1):
        n_hi = 1 << (K - j)
        n_lo = 1 << j
        view = cur.reshape(2, n_hi, 2, n_lo)
        out = np.empty((2, n_hi, 2, n_lo), dtype=np.float64)
        # b_j = 0: u0 = view[0, :, 0, :], u1 = view[0, :, 1, :]
        u0_0 = view[0, :, 0, :]
        u1_0 = view[0, :, 1, :]
        out[0, :, 0, :] = u0_0                 # b_{j-1}=0, b_j=0 -> q=0
        out[1, :, 0, :] = q * u0_0 + p * u1_0  # b_{j-1}=1, b_j=0 -> q=p
        # b_j = 1: u0 = view[1, :, 0, :], u1 = view[1, :, 1, :]
        u0_1 = view[1, :, 0, :]
        u1_1 = view[1, :, 1, :]
        out[0, :, 1, :] = q * u0_1 + p * u1_1   # b_{j-1}=0, b_j=1 -> q=p
        out[1, :, 1, :] = q2 * u0_1 + p2 * u1_1 # b_{j-1}=1, b_j=1 -> q=p2
        cur = out.reshape(N4)

    # Step j = 0: read b_0 = 1 (top half cur[HI_BIT:]), integrate out c_0 (bit 0)
    top = cur[HI_BIT:].reshape(N, 2)
    return q * top[:, 0] + p * top[:, 1]


def solve_potential_float(groups):
    """
    Solve (P - I) h - alpha * 1 = -d with h[MASK] = 0 via BiCGSTAB in float64.
    State vector x has x[0..MASK-1] = h[0..MASK-1], x[MASK] = alpha.
    """
    # Compute drift vector d = apply_P_float(0, groups, include_drift=True)
    d = apply_P_float(np.zeros(N, dtype=np.float64), groups, include_drift=True)
    b = -d

    def matvec(x):
        alpha = x[MASK]
        h = x.copy()
        h[MASK] = 0.0
        return apply_P_float(h, groups, include_drift=False) - h - alpha

    x = np.zeros(N, dtype=np.float64)
    r = b.copy()
    rhat = r.copy()
    p_vec = np.zeros(N, dtype=np.float64)
    v_vec = np.zeros(N, dtype=np.float64)
    rho = 1.0
    alpha_cg = 1.0
    omega = 1.0
    b_norm = float(np.linalg.norm(b))

    for it in range(250):
        rho_new = float(np.dot(rhat, r))
        if abs(rho_new) < 1e-30:
            break
        beta = (rho_new / rho) * (alpha_cg / omega)
        p_vec = r + beta * (p_vec - omega * v_vec)
        v_vec = matvec(p_vec)
        rhat_v = float(np.dot(rhat, v_vec))
        alpha_cg = rho_new / rhat_v
        s_vec = r - alpha_cg * v_vec
        if float(np.linalg.norm(s_vec)) < 1e-10 * b_norm:
            x += alpha_cg * p_vec
            break
        t_vec = matvec(s_vec)
        tt = float(np.dot(t_vec, t_vec))
        ts = float(np.dot(t_vec, s_vec))
        omega = ts / tt
        x += alpha_cg * p_vec + omega * s_vec
        r = s_vec - omega * t_vec
        rho = rho_new
        if float(np.linalg.norm(r)) < 1e-10 * b_norm:
            break

    h = x.copy()
    h[MASK] = 0.0
    return h, float(x[MASK])


def verify_exact_integer(h_float, groups):
    """
    100% EXACT UNBOUNDED PYTHON INTEGER VERIFICATION (zero floating point!).
    Scales h to exact integers h_int (SCALE = 10^8).
    Tracks exact scaled numerators with exact common denominator:
      Stage 2 produces exact numerators over DEN^K * Q2_NUM (with h scaled by SCALE, so
      total denominator relative to h_int/SCALE is SCALE * Q2_NUM * DEN^K).
      Stage 1 executes K+2 bit-steps, each multiplying denominator by DEN (total factor DEN^(K+2)).
      Thus final common denominator is D_TOT = SCALE * Q2_NUM * DEN^(2K + 2).
    Verifies: for EVERY state s in 0..2^K-1,
      (exact numerator of (P h + d))(s) < (Q2_NUM * DEN^(2K + 2)) * h_int[s].
    """
    SCALE = 10**8
    h_int = np.array([int(round(float(val) * SCALE)) for val in h_float], dtype=object)
    h_int[MASK] = 0

    # Stage 2 in exact Python ints:
    # E_h[nd] has denominator DEN^nd relative to h_int (which has denominator SCALE).
    E_h = [h_int]
    for nd in range(1, K + 1):
        prev = E_h[-1]
        half = 1 << (K - nd)
        E_h.append(Q2_COMP * prev[:half] + Q2_NUM * prev[half:])

    # Align all Stage 2 values to common denominator SCALE * Q2_NUM * DEN^K:
    # - E_h[nd] needs multiplier Q2_NUM * DEN^(K - nd)
    # - integer drift `dr` needs multiplier SCALE * Q2_NUM * DEN^K
    # - Case B (c == 0) drift is -(2K + 3) - 2*Q2_COMP / Q2_NUM
    #   = (-(2K + 3)*Q2_NUM - 2*Q2_COMP) / Q2_NUM -> numerator over SCALE*Q2_NUM*DEN^K is
    #     SCALE * (-(2K + 3)*Q2_NUM - 2*Q2_COMP) * (DEN**K)
    den_K = DEN ** K
    stage2_den_h = Q2_NUM * den_K
    stage2_den_dr = SCALE * stage2_den_h

    f = np.empty(N4, dtype=object)
    drift0_num = SCALE * (-(2 * K + 3) * Q2_NUM - 2 * Q2_COMP) * den_K
    f[0] = Q2_NUM * E_h[K][0] + drift0_num

    for nd in range(K + 1):
        c_idx, lo_idx, dr_vals = groups[nd]
        mult = Q2_NUM * (DEN ** (K - nd))
        dr_obj = np.array([int(v) * stage2_den_dr for v in dr_vals], dtype=object)
        f[c_idx] = mult * E_h[nd][lo_idx] + dr_obj

    # Stage 1 backward in exact Python ints (each step multiplies common denominator by DEN):
    # Step j = K + 1
    cur = f
    v0 = cur[:HI_BIT]
    v1 = cur[HI_BIT:]
    nxt = np.empty(N4, dtype=object)
    nxt[:HI_BIT] = Q1_COMP * v0 + Q1_NUM * v1
    nxt[HI_BIT:] = Q2_COMP * v0 + Q2_NUM * v1
    cur = nxt

    # Steps j = K down to 1
    for j in range(K, 0, -1):
        n_hi = 1 << (K - j)
        n_lo = 1 << j
        view = cur.reshape(2, n_hi, 2, n_lo)
        out = np.empty((2, n_hi, 2, n_lo), dtype=object)
        u0_0 = view[0, :, 0, :]
        u1_0 = view[0, :, 1, :]
        out[0, :, 0, :] = DEN * u0_0
        out[1, :, 0, :] = Q1_COMP * u0_0 + Q1_NUM * u1_0
        u0_1 = view[1, :, 0, :]
        u1_1 = view[1, :, 1, :]
        out[0, :, 1, :] = Q1_COMP * u0_1 + Q1_NUM * u1_1
        out[1, :, 1, :] = Q2_COMP * u0_1 + Q2_NUM * u1_1
        cur = out.reshape(N4)

    # Step j = 0: b_0 = 1
    top = cur[HI_BIT:].reshape(N, 2)
    ph_plus_d_num = Q1_COMP * top[:, 0] + Q1_NUM * top[:, 1]

    # Exact total denominator factor on h_int is Q2_NUM * DEN^(2K + 2)
    h_den_mult = Q2_NUM * (DEN ** (2 * K + 2))
    total_den = SCALE * h_den_mult

    # Check (P h + d - h)(s) < 0 for EVERY state s in 0..N-1 in exact Python ints!
    res = ph_plus_d_num - h_den_mult * h_int
    max_res = max(res)
    min_res = min(res)
    assert max_res < 0, f"Exact integer verification FAILED: max_res = {max_res} >= 0"
    return min_res, max_res, total_den


def main():
    groups = precompute_stage2_tables()
    h_float, alpha_est = solve_potential_float(groups)
    min_res, max_res, total_den = verify_exact_integer(h_float, groups)

    # Certified: alpha^(K)(51/80) <= max_res / total_den < 0 => p_c >= 51/80 = 0.6375
    eps_cert = float(-max_res) / float(total_den)
    print(f"OBP TrueWall K={K} (N={N} states), p={P_NUM}/{P_DEN}=0.6375, est drift={alpha_est:.8f}")
    print(f"Exact unbounded Python-int check PASSED: max_res < 0 (certified drift <= -{eps_cert:.10f})")
    print(json.dumps({"interval": ["0.6375", "2/3"]}))


if __name__ == "__main__":
    main()
