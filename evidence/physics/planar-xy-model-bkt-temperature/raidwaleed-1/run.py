#!/usr/bin/env python3
"""Certified upper bound on the BKT temperature T_c = 1/beta_c of the 2D XY model.

Certifies:
  0 <= T_c <= 3125/2792 (~ 1.11926934), i.e., beta_c >= 2792/3125 = 0.89344,
strictly improving both the classical Aizenman-Simon (1980) bound 1/ln(1+sqrt(2))
(~ 1.13459) by 0.01532 and the single-layer wired-X half-pinning bound 2500/2227
(~ 1.12259) by 0.00332 (breaking below 1.120).

Uses ONLY Python's standard library (fractions, json) and core NumPy int64/object
exact outward-rounded integer fixed-point interval arithmetic — zero floating-point
arithmetic anywhere, deterministic, overflow-guarded.

Proof overview (see README.md for full derivation and error analysis):
1. Half-pinning (Ginibre 1970) + Quadrant folding into two coupled ferromagnetic
   Ising layers (a-layer with star couplings X_v = (beta/sqrt(2))*cos(alpha_v),
   b-layer with star couplings Y_v = (beta/sqrt(2))*sin(alpha_v)).
2. Monotone lexicographic elimination of the Y-layer using a TWO-SIDED COUPLED
   TWO-LAYER PATCH MEASURE mu_min on P_X = [-W_L..W_R+W_pad_R] x [-H..H] (with
   Y-patch P_Y = {(i,j) in [0..W_R] x [-H..H] : i > 0 or (i == 0 and j > 0)}):
   Unlike single-layer bounds that wire all X-spins to +1 inside the patch,
   keeping the exact coupled (a, b) Boltzmann weights W(A, B) = I_0(beta*sqrt((A^2+B^2)/2))
   on P_Y and pure-a weights W_0(A) on P_X \ P_Y (wiring a-spins to +1 only on the
   outer boundary of P_X) strictly satisfies Holley's condition everywhere on P_X
   by GKS-II, cancels Z_{P_Y}^free(Y_{P_Y}) identically in E_{mu_min}[G(Y_{P_Y})],
   and raises the certified tilt from D ~ 0.366 to D >= 0.44722.
3. Exact single-star Bessel integration and two-copy Lebowitz (1974) + GKS-II
   star replacement by a subcritical 2D square-lattice Ising model with
   b = tanh^2(K) = 1715728/10000000 < 3 - 2*sqrt(2).
4. Subcritical 2D Ising exponential decay implies exponential decay of
   <sigma_0 . sigma_x>_beta, hence beta <= beta_c and T_c <= 3125/2792.
"""

from fractions import Fraction
import json
import numpy as np

# Exact rational parameters
BETA = Fraction(2792, 3125)          # 0.89344; certifies T_c <= 3125/2792 ~ 1.11926934
B_ISING = Fraction(1715728, 10000000)  # 0.1715728 < 3 - 2*sqrt(2) ~ 0.1715728753

# Two-sided coupled two-layer patch dimensions:
# P_X = [-W_L .. W_R + W_PAD_R] x [-H .. H]
# P_Y = {(i, j) : 1 <= i <= W_R, -H <= j <= H} U {(0, j) : 1 <= j <= H}
W_L = 6
W_R = 6
W_PAD_R = 5
H_PATCH = 4

# Fixed-point integer scale for exact outward-rounded int64 transfer-matrix arithmetic
SCALE = 10**8
BESSEL_TERMS = 26


def i0_sqrt_u_enclosure(u: Fraction, n_terms: int = BESSEL_TERMS):
    """Exact rational enclosure [lo, hi] for I_0(sqrt(u)) = sum_{k>=0} (u/4)^k / (k!)^2."""
    if u == 0:
        return Fraction(1, 1), Fraction(1, 1)
    x = u / 4
    term = Fraction(1, 1)
    total = term
    for k in range(1, n_terms + 1):
        term = term * x / (k * k)
        total += term
    r = x / ((n_terms + 1) * (n_terms + 1))
    assert r < 1, "Bessel tail ratio must be < 1"
    tail = term * r / (1 - r)
    return total, total + tail


def frac_to_int_iv(lo: Fraction, hi: Fraction, scale: int = SCALE):
    """Outward-rounded non-negative int interval [a, b] such that a/scale <= lo <= hi <= b/scale."""
    assert lo >= 0 and hi >= lo
    a = (lo.numerator * scale) // lo.denominator
    b = -((-hi.numerator * scale) // hi.denominator)
    return int(a), int(b)


def compute_coupled_d1_lower(
    beta: Fraction, w_l: int, w_r: int, w_pad_r: int, h_patch: int
) -> Fraction:
    """Compute a rigorous rational lower bound D <= D_1 = E_{mu_min}[G(Y_{P_Y})]."""
    h_s = 2 * h_patch + 2
    n_af = 2 * h_patch
    n_a = 1 << n_af
    n_b = 1 << h_s

    # 1. Exact rational enclosures for W_ab(A, B) = I_0(beta*sqrt((A^2+B^2)/2))
    #    and W_0(A) = (3*W(A,0) + 4*W(A,2) + W(A,4)) / 8.
    w_ab_f = {}
    for a_mag in (0, 2, 4):
        for b_mag in (0, 2, 4):
            u = beta * beta * Fraction(a_mag * a_mag + b_mag * b_mag, 2)
            w_ab_f[(a_mag, b_mag)] = i0_sqrt_u_enclosure(u)

    w_0_f = {}
    for a_mag in (0, 2, 4):
        l0, h0 = w_ab_f[(a_mag, 0)]
        l2, h2 = w_ab_f[(a_mag, 2)]
        l4, h4 = w_ab_f[(a_mag, 4)]
        w_0_f[a_mag] = ((3 * l0 + 4 * l2 + l4) / 8, (3 * h0 + 4 * h2 + h4) / 8)

    w_ab_lo = np.zeros((3, 3), dtype=np.int64)
    w_ab_hi = np.zeros((3, 3), dtype=np.int64)
    w_0_lo = np.zeros(3, dtype=np.int64)
    w_0_hi = np.zeros(3, dtype=np.int64)
    for ia, a_mag in enumerate((0, 2, 4)):
        w_0_lo[ia], w_0_hi[ia] = frac_to_int_iv(*w_0_f[a_mag])
        for ib, b_mag in enumerate((0, 2, 4)):
            w_ab_lo[ia, ib], w_ab_hi[ia, ib] = frac_to_int_iv(*w_ab_f[(a_mag, b_mag)])

    max_w = int(max(np.max(w_ab_hi), np.max(w_0_hi)))
    assert max_w > 0

    a_idx = np.arange(n_a, dtype=np.int64)
    b_idx = np.arange(n_b, dtype=np.int64)

    def apply_pure_a_col(vlo, vhi):
        """Exact outward-rounded int64 plaquette-by-plaquette transfer in pure a-layer."""
        cur_lo = np.zeros((n_a, 2), dtype=np.int64)
        cur_hi = np.zeros((n_a, 2), dtype=np.int64)
        cur_lo[:, 1] = vlo
        cur_hi[:, 1] = vhi
        for y in range(1, h_s):
            mx_in = int(np.max(cur_hi))
            assert mx_in * max_w < (1 << 61), "int64 overflow guard triggered in pure-a"
            nxt_lo = np.zeros((n_a, 2), dtype=np.int64)
            nxt_hi = np.zeros((n_a, 2), dtype=np.int64)
            if y <= h_s - 2:
                bit = 1 << (y - 1)
                ay_old = (a_idx >> (y - 1)) & 1
                a_clr = a_idx & ~bit
                na_choices = (0, 1)
            else:
                ay_old = np.ones(n_a, dtype=np.int64)
                a_clr = a_idx
                na_choices = (1,)
            aym1_new = ((a_idx >> (y - 2)) & 1) if y >= 2 else np.ones(n_a, dtype=np.int64)
            for oa in (0, 1):
                s_oa = 2 * oa - 1
                slo = cur_lo[:, oa]
                shi = cur_hi[:, oa]
                if not np.any(shi):
                    continue
                for na in na_choices:
                    s_na = 2 * na - 1
                    ia = np.abs(s_oa + (2 * ay_old - 1) + (2 * aym1_new - 1) + s_na) >> 1
                    mlo = (slo * w_0_lo[ia]) // SCALE
                    mhi = (shi * w_0_hi[ia] + SCALE - 1) // SCALE
                    if y <= h_s - 2:
                        dst = a_clr | (na << (y - 1))
                        for oya in (0, 1):
                            m = ay_old == oya
                            nxt_lo[dst[m], oya] += mlo[m]
                            nxt_hi[dst[m], oya] += mhi[m]
                    else:
                        nxt_lo[:, 1] += mlo
                        nxt_hi[:, 1] += mhi
            mx = int(np.max(nxt_hi))
            assert mx < (1 << 58)
            sh = mx // SCALE
            if sh > 1:
                nxt_lo = nxt_lo // sh
                nxt_hi = (nxt_hi + sh - 1) // sh
            cur_lo, cur_hi = nxt_lo, nxt_hi
        out_lo, out_hi = cur_lo[:, 1], cur_hi[:, 1]
        assert int(np.min(out_lo)) >= 0 and int(np.max(out_hi)) < (1 << 58)
        return out_lo, out_hi

    # 2. Propagate pure a-layer on left (x = -w_l .. 0) and right padding (x = w_r+1+w_pad_r .. w_r+1)
    va_l_lo = np.zeros(n_a, dtype=np.int64)
    va_l_lo[n_a - 1] = SCALE  # wired +1 outer boundary at x = -w_l
    va_l_hi = va_l_lo.copy()
    for _ in range(w_l):
        va_l_lo, va_l_hi = apply_pure_a_col(va_l_lo, va_l_hi)

    va_r_lo = np.zeros(n_a, dtype=np.int64)
    va_r_lo[n_a - 1] = SCALE  # wired +1 outer boundary at x = w_r + 1 + w_pad_r
    va_r_hi = va_r_lo.copy()
    for _ in range(w_pad_r):
        va_r_lo, va_r_hi = apply_pure_a_col(va_r_lo, va_r_hi)

    # 3. Coupled (a, b) plaquette-by-plaquette column transfer (exact outward-rounded int64)
    def apply_coupled_col_iv(vlo_list, vhi_list, col_type: str):
        n_vecs = len(vlo_list)
        curs_lo = []
        curs_hi = []
        b0_old = b_idx & 1
        b_base = b_idx & ~1
        for vlo, vhi in zip(vlo_list, vhi_list):
            clo = np.zeros((n_a, 2, n_b, 2), dtype=np.int64)
            chi = np.zeros((n_a, 2, n_b, 2), dtype=np.int64)
            for b0_new in (0, 1):
                dst_b = b_base | b0_new
                clo[:, 1, dst_b, b0_old] = vlo
                chi[:, 1, dst_b, b0_old] = vhi
            curs_lo.append(clo)
            curs_hi.append(chi)

        for y in range(1, h_s):
            mx_in = max(int(np.max(ch)) for ch in curs_hi)
            assert mx_in * max_w < (1 << 61), "int64 overflow guard triggered in coupled col"

            p_y = y - 1
            in_py = (col_type == "all_Y") or (col_type == "col0" and p_y >= h_patch + 1)

            b_hi = n_b >> (y + 1)
            b_lo = 1 << (y - 1)
            if y <= h_s - 2:
                a_hi = n_a >> y
                if y >= 2:
                    a_lo = 1 << (y - 2)
                    a_shape = (a_hi, 2, 2, a_lo)
                else:
                    a_shape = (a_hi, 2, 1, 1)
                na_choices = (0, 1)
            else:
                a_lo = 1 << (y - 2)
                a_shape = (1, 1, 2, a_lo)
                na_choices = (1,)

            nxts_lo = [np.zeros((n_a, 2, n_b, 2), dtype=np.int64) for _ in range(n_vecs)]
            nxts_hi = [np.zeros((n_a, 2, n_b, 2), dtype=np.int64) for _ in range(n_vecs)]

            ay_old_range = (0, 1) if y <= h_s - 2 else (0,)
            aym1_range = (0, 1) if y >= 2 else (0,)

            for k_v in range(n_vecs):
                c_lo_v = curs_lo[k_v].reshape(a_shape + (2, b_hi, 2, 2, b_lo, 2))
                c_hi_v = curs_hi[k_v].reshape(a_shape + (2, b_hi, 2, 2, b_lo, 2))
                n_lo_v = nxts_lo[k_v].reshape(a_shape + (2, b_hi, 2, 2, b_lo, 2))
                n_hi_v = nxts_hi[k_v].reshape(a_shape + (2, b_hi, 2, 2, b_lo, 2))

                for oa in (0, 1):
                    s_oa = 2 * oa - 1
                    for ay_i in ay_old_range:
                        s_ay = (2 * ay_i - 1) if y <= h_s - 2 else 1
                        dst_oa = ay_i if y <= h_s - 2 else 1
                        for aym1_i in aym1_range:
                            s_aym1 = (2 * aym1_i - 1) if y >= 2 else 1
                            for ob in (0, 1):
                                s_ob = 2 * ob - 1
                                for by_i in (0, 1):
                                    s_by = 2 * by_i - 1
                                    for bym1_i in (0, 1):
                                        s_bym1 = 2 * bym1_i - 1
                                        blk_lo = c_lo_v[:, ay_i, aym1_i, :, oa, :, by_i, bym1_i, :, ob]
                                        blk_hi = c_hi_v[:, ay_i, aym1_i, :, oa, :, by_i, bym1_i, :, ob]
                                        if not np.any(blk_hi):
                                            continue
                                        for na in na_choices:
                                            s_na = 2 * na - 1
                                            dst_ay = na if y <= h_s - 2 else 0
                                            ia = abs(s_oa + s_ay + s_aym1 + s_na) >> 1
                                            for nb in (0, 1):
                                                s_nb = 2 * nb - 1
                                                if in_py:
                                                    ib = abs(s_ob + s_by + s_bym1 + s_nb) >> 1
                                                    wlo = int(w_ab_lo[ia, ib])
                                                    whi = int(w_ab_hi[ia, ib])
                                                else:
                                                    wlo = int(w_0_lo[ia])
                                                    whi = int(w_0_hi[ia])
                                                n_lo_v[:, dst_ay, aym1_i, :, dst_oa, :, nb, bym1_i, :, by_i] += (
                                                    blk_lo * wlo
                                                ) // SCALE
                                                n_hi_v[:, dst_ay, aym1_i, :, dst_oa, :, nb, bym1_i, :, by_i] += (
                                                    blk_hi * whi + SCALE - 1
                                                ) // SCALE

            # Common rescaling across all vectors in list preserves ratio invariance identically.
            mx = max(int(np.max(nh)) for nh in nxts_hi)
            assert mx < (1 << 58), "int64 post-step overflow guard triggered"
            sh = mx // SCALE
            if sh > 1:
                nxts_lo = [nl // sh for nl in nxts_lo]
                nxts_hi = [(nh + sh - 1) // sh for nh in nxts_hi]
            curs_lo, curs_hi = nxts_lo, nxts_hi

        outs_lo = [c[:, 1, :, 0] + c[:, 1, :, 1] for c in curs_lo]
        outs_hi = [c[:, 1, :, 0] + c[:, 1, :, 1] for c in curs_hi]
        for ol, oh in zip(outs_lo, outs_hi):
            assert int(np.min(ol)) >= 0 and int(np.max(oh)) < (1 << 58)
        return outs_lo, outs_hi

    # Propagate right side across coupled columns x = w_r down to 1
    vec_r_lo = np.broadcast_to(va_r_lo[:, None], (n_a, n_b)).copy()
    vec_r_hi = np.broadcast_to(va_r_hi[:, None], (n_a, n_b)).copy()
    for _ in range(w_r):
        [vec_r_lo], [vec_r_hi] = apply_coupled_col_iv([vec_r_lo], [vec_r_hi], "all_Y")

    # Propagate column 0 (x = 0 -> x = 1), splitting b_NW = b_{(0, 1)} into +1 and -1 branches
    # with synchronized common rescaling across both branches.
    bit_nw = 1 << (h_patch + 1)
    mask_p = ((b_idx & bit_nw) != 0).astype(np.int64)
    mask_m = 1 - mask_p
    p0_lo = va_l_lo[:, None] * mask_p[None, :]
    p0_hi = va_l_hi[:, None] * mask_p[None, :]
    m0_lo = va_l_lo[:, None] * mask_m[None, :]
    m0_hi = va_l_hi[:, None] * mask_m[None, :]

    [cp_lo, cm_lo], [cp_hi, cm_hi] = apply_coupled_col_iv(
        [p0_lo, m0_lo], [p0_hi, m0_hi], "col0"
    )

    # 4. Exact arbitrary-precision Python int contraction for Z and numerator of D_1
    c1_lo = cp_lo.astype(object) + cm_lo.astype(object)
    c1_hi = cp_hi.astype(object) + cm_hi.astype(object)
    vr_lo = vec_r_lo.astype(object)
    vr_hi = vec_r_hi.astype(object)

    z_lo = int(np.sum(c1_lo * vr_lo))
    z_hi = int(np.sum(c1_hi * vr_hi))

    s_se = np.where((b_idx & (1 << h_patch)) != 0, 1, -1)
    s_ne = np.where((b_idx & (1 << (h_patch + 1))) != 0, 1, -1)

    # Term 1: b_NE * b_SE
    prod_ns = s_ne * s_se
    pos1 = prod_ns == 1
    neg1 = prod_ns == -1
    num_lo = int(np.sum((c1_lo * vr_lo)[:, pos1])) - int(np.sum((c1_hi * vr_hi)[:, neg1]))
    num_hi = int(np.sum((c1_hi * vr_hi)[:, pos1])) - int(np.sum((c1_lo * vr_lo)[:, neg1]))

    # Terms 2 & 3: b_NW * (b_NE + b_SE)
    nw_lo = cp_lo.astype(object) - cm_hi.astype(object)
    nw_hi = cp_hi.astype(object) - cm_lo.astype(object)
    coeff = s_ne + s_se  # in {-2, 0, +2}
    for b_i in range(n_b):
        c = int(coeff[b_i])
        if c == 0:
            continue
        nl = nw_lo[:, b_i]
        nh = nw_hi[:, b_i]
        vl = vr_lo[:, b_i]
        vh = vr_hi[:, b_i]
        p_lo = np.where(nl >= 0, nl * vl, nl * vh)
        p_hi = np.where(nh >= 0, nh * vh, nh * vl)
        if c > 0:
            num_lo += c * int(np.sum(p_lo))
            num_hi += c * int(np.sum(p_hi))
        else:
            num_lo += c * int(np.sum(p_hi))
            num_hi += c * int(np.sum(p_lo))

    assert z_lo > 0 and z_hi >= z_lo
    assert num_lo > 0 and num_hi >= num_lo
    return Fraction(num_lo, z_hi)


def verify_star_domination(beta: Fraction, d_tilt: Fraction, b_ising: Fraction) -> None:
    """Verify b_ising < 3 - 2*sqrt(2) and all two-copy Lebowitz star-replacement inequalities."""
    # 1. Strict subcriticality of the dominating 2D square-lattice Ising model:
    #    0 < b_ising < (sqrt(2) - 1)^2 = 3 - 2*sqrt(2)  <=>  b_ising < 3 and (3 - b_ising)^2 > 8.
    assert Fraction(0) < b_ising < Fraction(3)
    assert (3 - b_ising) * (3 - b_ising) > 8, "b_ising is not strictly subcritical"

    # 2. Exact rational enclosures for I_0(beta * sqrt(2*(m^2 + n^2))).
    j_iv = {}
    for m in (0, 1, 2):
        for n in (0, 1, 2):
            u = 2 * beta * beta * (m * m + n * n)
            j_iv[(m, n)] = i0_sqrt_u_enclosure(u)

    # 8 * cosh^4(Y) * (1 + D * tanh^2(Y)) = (3 - D) + 4*cosh(2Y) + (1 + D)*cosh(4Y).
    c_y = ((0, 3 - d_tilt), (1, Fraction(4)), (2, 1 + d_tilt))

    def eval_iv(c_x):
        lo = Fraction(0)
        hi = Fraction(0)
        for m, cx in c_x:
            for n, cy in c_y:
                coef = cx * cy
                jlo, jhi = j_iv[(m, n)]
                if coef >= 0:
                    lo += coef * jlo
                    hi += coef * jhi
                else:
                    lo += coef * jhi
                    hi += coef * jlo
        return lo, hi

    z_lo, z_hi = eval_iv(((0, 3), (1, 4), (2, 1)))
    n2_lo, n2_hi = eval_iv(((0, -1), (2, 1)))
    n4_lo, n4_hi = eval_iv(((0, 3), (1, -4), (2, 1)))
    assert z_lo > 0 and n2_lo > 0 and n4_lo > 0

    m2_lo, m2_hi = n2_lo / z_hi, n2_hi / z_lo
    m4_lo, m4_hi = n4_lo / z_hi, n4_hi / z_lo

    # 3. Verify two-copy star-replacement conditions for both |D_dis cap star| = 1 and = 2:
    #    - |D_dis cap star| = 1: C_4 = m4 - b^2 >= 0 and C_P >= C_4 <=> m2*(1 - b) + m4 <= b.
    #    - |D_dis cap star| = 2: (b - m2) + (b*m4 - b^2*m2) >= 0.
    assert m4_lo >= b_ising * b_ising, "Expected m4 >= b^2"
    assert m2_hi * (1 - b_ising) + m4_hi <= b_ising, "Star domination m2*(1-b) + m4 <= b failed"
    assert (b_ising - m2_hi) + (b_ising * m4_lo - b_ising * b_ising * m2_hi) >= 0, (
        "Agreement-set |D_dis cap star|=2 positivity failed"
    )


def main() -> None:
    d_lower = compute_coupled_d1_lower(BETA, W_L, W_R, W_PAD_R, H_PATCH)
    verify_star_domination(BETA, d_lower, B_ISING)
    tc_upper = Fraction(1, 1) / BETA
    result = {"interval": ["0", f"{tc_upper.numerator}/{tc_upper.denominator}"]}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
