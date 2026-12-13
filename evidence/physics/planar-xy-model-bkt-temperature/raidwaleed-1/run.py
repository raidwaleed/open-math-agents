#!/usr/bin/env python3
"""Certified upper bound on the BKT temperature T_c = 1/beta_c of the 2D XY model.

Certifies T_c <= 2500/2227 (beta_c >= 2227/2500 = 0.8908) using only Python's
standard library (exact Fraction and exact outward-rounded integer fixed-point
interval arithmetic — zero floating-point arithmetic, zero external libraries).

Proof overview (see README.md for full derivation):
1. Half-pinning (Ginibre 1970): Pin even sites E of Z^2 to the 4 diagonals
   sigma_u = (a_u, b_u)/sqrt(2), leaving odd sites O continuous. Quadrant-fold
   each odd angle phi_v into (alpha_v in [0, pi/2], s_v, t_v in {+-1}), splitting
   the system into two coupled ferromagnetic Ising layers with star couplings
   X_v = (beta/sqrt(2))*cos(alpha_v), Y_v = (beta/sqrt(2))*sin(alpha_v).
2. Monotone lexicographic elimination of the Y-layer (FKG + Holley + GKS-II):
   Eliminating interior odd sites in lexicographic order, every interior site v
   has a finite un-eliminated half-plane patch v + P subset H_+. Conditioning on
   alpha_{(v+P)^c}, the joint law of alpha_{v+P} stochastically dominates
   mu_P^min(alpha_P) proportional to Z_P(Y_P) * prod_{w in P} cosh(4*X_w).
   In E_{mu_P^min}[G(Y_P)], the partition function Z_P(Y_P) cancels identically,
   yielding an exact finite-patch single-layer correlation D_1 with plaquette
   weights W~(B) = I_0(beta * sqrt((16 + B^2)/2)) for B in {0, 2, 4}.
   Every interior odd site receives a rigorous tilt (1 + D * tanh^2(Y_v)) with
   rational D <= D_1, after which all odd angles integrate out independently via
   exact closed-form Bessel identities.
3. Exact two-copy star replacement (Lebowitz 1974 + GKS-II):
   Every interior star weight 1 + m_2 S_2 + m_4 S_4 is dominated by a constant
   Ising star 1 + b S_2 + b^2 S_4 with b = tanh^2(K) < (sqrt(2) - 1)^2 = 3 - 2*sqrt(2)
   whenever m_2*(1 - b) + m_4 <= b, m_4 >= b^2, and (b - m_2) + (b*m_4 - b^2*m_2) >= 0.
4. Subcritical 2D square-lattice Ising exponential decay (K < K_c = ln(1+sqrt(2))/2)
   implies exponential decay of <sigma_0 . sigma_x>_beta, hence beta <= beta_c and
   T_c <= 1/beta = 2500/2227.
"""

from fractions import Fraction
import json

# Exact rational parameters
BETA = Fraction(2227, 2500)       # 0.8908; certifies T_c <= 2500/2227 ~ 1.12258644
B_ISING = Fraction(17157, 100000) # 0.17157 < (sqrt(2) - 1)^2 = 3 - 2*sqrt(2) ~ 0.17157288

# Half-plane patch P subset H_+ dimensions:
# P = {(i, j) : 1 <= i <= W, -H <= j <= H} U {(0, j) : 1 <= j <= H}
PATCH_W = 5
PATCH_H = 4

# Fixed-point integer scale for exact outward-rounded transfer-matrix arithmetic
SCALE = 10**12
BESSEL_TERMS = 24


def i0_sqrt_u_enclosure(u: Fraction, n_terms: int = BESSEL_TERMS):
    """Return exact rational enclosure (lo, hi) for I_0(sqrt(u)) = sum_{k>=0} (u/4)^k / (k!)^2."""
    if u == 0:
        return Fraction(1, 1), Fraction(1, 1)
    x = u / 4
    term = Fraction(1, 1)
    total = term
    for k in range(1, n_terms + 1):
        term = term * x / (k * k)
        total += term
    # For m >= 1, the (n_terms + m)-th term is <= term * r^m where r = x / (n_terms + 1)^2 < 1.
    r = x / ((n_terms + 1) * (n_terms + 1))
    assert r < 1, "Bessel tail ratio must be < 1"
    tail = term * r / (1 - r)
    return total, total + tail


def frac_to_int_iv(lo: Fraction, hi: Fraction, scale: int = SCALE):
    """Convert non-negative rational interval [lo, hi] to outward-rounded int interval [a, b] / scale."""
    assert lo >= 0 and hi >= lo
    a = (lo.numerator * scale) // lo.denominator
    b = -((-hi.numerator * scale) // hi.denominator)
    return a, b


def apply_col_plaquettes(vec_lo, vec_hi, height, active_plaquettes, w_lo, w_hi, rescale=True):
    """Apply one column of plaquette weights using exact plaquette-by-plaquette factorization.

    All entries in vec_lo, vec_hi, w_lo, w_hi are non-negative integers scaled by SCALE.
    Every multiplication uses floor for lower bounds and ceil for upper bounds.
    """
    n_states = 1 << height
    cur_lo = [0] * (2 * n_states)
    cur_hi = [0] * (2 * n_states)

    # Step y = 0: introduce new spin t_0 at bit 0, move old spin s_0 to bit `height`.
    for idx in range(n_states):
        s0 = idx & 1
        base = (idx & ~1) | (s0 << height)
        vlo = vec_lo[idx]
        vhi = vec_hi[idx]
        cur_lo[base] = vlo
        cur_hi[base] = vhi
        cur_lo[base | 1] = vlo
        cur_hi[base | 1] = vhi

    # Steps y = 1 .. height - 1: introduce t_y, multiply by plaquette (y - 1) if active, sum out s_{y - 1}.
    bit_h = 1 << height
    for y in range(1, height):
        nxt_lo = [0] * (2 * n_states)
        nxt_hi = [0] * (2 * n_states)
        active = (y - 1) in active_plaquettes
        bit_y = 1 << y
        bit_ym1 = 1 << (y - 1)
        mask_clear = ~(bit_y | bit_h)
        for state in range(2 * n_states):
            vlo = cur_lo[state]
            vhi = cur_hi[state]
            if vhi == 0:
                continue
            sym1 = 1 if (state & bit_h) else -1
            sy = 1 if (state & bit_y) else -1
            tym1 = 1 if (state & bit_ym1) else -1
            base = (state & mask_clear) | ((1 if sy == 1 else 0) << height)
            if active:
                for ty_bit, ty in ((0, -1), (1, 1)):
                    mag = abs(sym1 + sy + tym1 + ty)
                    mlo = (vlo * w_lo[mag]) // SCALE
                    mhi = (vhi * w_hi[mag] + SCALE - 1) // SCALE
                    dst = base | (ty_bit << y)
                    nxt_lo[dst] += mlo
                    nxt_hi[dst] += mhi
            else:
                nxt_lo[base] += vlo
                nxt_hi[base] += vhi
                nxt_lo[base | bit_y] += vlo
                nxt_hi[base | bit_y] += vhi
        cur_lo, cur_hi = nxt_lo, nxt_hi

    # Sum out final old spin s_{height - 1} at bit `height`.
    out_lo = [cur_lo[i] + cur_lo[i | n_states] for i in range(n_states)]
    out_hi = [cur_hi[i] + cur_hi[i | n_states] for i in range(n_states)]

    if rescale:
        mx = max(out_hi)
        shift = mx // SCALE
        if shift > 1:
            out_lo = [v // shift for v in out_lo]
            out_hi = [(v + shift - 1) // shift for v in out_hi]
    return out_lo, out_hi


def compute_halfplane_d1_lower(beta: Fraction, patch_w: int, patch_h: int) -> Fraction:
    """Compute a rigorous rational lower bound D <= D_1 = E_{mu_P^min}[G(Y_P)]."""
    w_lo, w_hi = {}, {}
    for b_abs in (0, 2, 4):
        u = beta * beta * (16 + b_abs * b_abs) / 2
        lo, hi = i0_sqrt_u_enclosure(u)
        w_lo[b_abs], w_hi[b_abs] = frac_to_int_iv(lo, hi)

    height = 2 * patch_h + 2
    n_states = 1 << height
    all_plaq = set(range(height - 1))
    col0_plaq = set(range(patch_h + 1, height - 1))

    # Propagate right-to-left across columns i = patch_w down to i = 1.
    vec_lo = [SCALE] * n_states
    vec_hi = [SCALE] * n_states
    for _ in range(patch_w):
        vec_lo, vec_hi = apply_col_plaquettes(
            vec_lo, vec_hi, height, all_plaq, w_lo, w_hi, rescale=True
        )

    # Column i = 0: split s_NW = b_{(0, 1)} into +1 and -1 branches without independent rescaling.
    bit_nw = 1 << (patch_h + 1)
    p_init = [SCALE if (i & bit_nw) else 0 for i in range(n_states)]
    m_init = [0 if (i & bit_nw) else SCALE for i in range(n_states)]
    col0_p_lo, col0_p_hi = apply_col_plaquettes(
        p_init, p_init, height, col0_plaq, w_lo, w_hi, rescale=False
    )
    col0_m_lo, col0_m_hi = apply_col_plaquettes(
        m_init, m_init, height, col0_plaq, w_lo, w_hi, rescale=False
    )

    bit_se = 1 << patch_h
    bit_ne = 1 << (patch_h + 1)
    z_lo = z_hi = 0
    num_lo = num_hi = 0

    for s1 in range(n_states):
        vlo = vec_lo[s1]
        vhi = vec_hi[s1]
        c1_lo = col0_p_lo[s1] + col0_m_lo[s1]
        c1_hi = col0_p_hi[s1] + col0_m_hi[s1]
        z_lo += c1_lo * vlo
        z_hi += c1_hi * vhi

        s_se = 1 if (s1 & bit_se) else -1
        s_ne = 1 if (s1 & bit_ne) else -1

        # Term 1: b_NE * b_SE
        if s_ne * s_se == 1:
            num_lo += c1_lo * vlo
            num_hi += c1_hi * vhi
        else:
            num_lo -= c1_hi * vhi
            num_hi -= c1_lo * vlo

        # Terms 2 & 3: b_NW * (b_NE + b_SE)
        nw_lo = col0_p_lo[s1] - col0_m_hi[s1]
        nw_hi = col0_p_hi[s1] - col0_m_lo[s1]
        coeff = s_ne + s_se  # in {-2, 0, +2}
        if coeff > 0:
            p_lo_v = nw_lo * (vlo if nw_lo >= 0 else vhi)
            p_hi_v = nw_hi * (vhi if nw_hi >= 0 else vlo)
            num_lo += coeff * p_lo_v
            num_hi += coeff * p_hi_v
        elif coeff < 0:
            p_lo_v = nw_lo * (vlo if nw_lo >= 0 else vhi)
            p_hi_v = nw_hi * (vhi if nw_hi >= 0 else vlo)
            num_lo += coeff * p_hi_v
            num_hi += coeff * p_lo_v

    assert z_lo > 0 and z_hi >= z_lo
    assert num_lo > 0 and num_hi >= num_lo
    return Fraction(num_lo, z_hi)


def verify_star_domination(beta: Fraction, d_tilt: Fraction, b_ising: Fraction) -> None:
    """Verify b_ising < 3 - 2*sqrt(2) and all two-copy star-replacement inequalities."""
    # 1. Verify 0 < b_ising < (sqrt(2) - 1)^2 = 3 - 2*sqrt(2) in exact rational arithmetic.
    assert 0 < b_ising < 3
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

    # 3. Verify star-replacement conditions for both |D cap {1,2,3,4}| = 1 and = 2:
    #    - For |D cap star| = 1: C_4 = m4 - b^2 >= 0 and C_P >= C_4 <=> m2*(1 - b) + m4 <= b.
    #    - For |D cap star| = 2: (b - m2) + (b*m4 - b^2*m2) >= 0.
    assert m4_lo >= b_ising * b_ising, "Expected m4 >= b^2"
    assert m2_hi * (1 - b_ising) + m4_hi <= b_ising, "Star domination m2*(1-b) + m4 <= b failed"
    assert (b_ising - m2_hi) + (b_ising * m4_lo - b_ising * b_ising * m2_hi) >= 0, (
        "Agreement-set |D cap star|=2 positivity failed"
    )


def main() -> None:
    d_lower = compute_halfplane_d1_lower(BETA, PATCH_W, PATCH_H)
    verify_star_domination(BETA, d_lower, B_ISING)
    tc_upper = Fraction(1, 1) / BETA
    result = {"interval": ["0", f"{tc_upper.numerator}/{tc_upper.denominator}"]}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
