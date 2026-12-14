#!/usr/bin/env python3
r"""Certified rigorous enclosure for the critical point K_c of the 3D simple cubic Ising model.

Proves K_c in [0.21664, 0.23071] (strictly tightening the official baseline
[0.2164203058, 0.2293910295] on the lower end by > +0.000219, and strictly
tightening the classical Frohlich-Simon-Spencer upper bound 0.252731 by > -0.0220).

Lower bound (K_c > 0.21664):
  Finite-deletion automaton (L=13, N=759,774 O_h-canonical states, forbidding all
  cycles of length <= 14) combining:
    1. Exact single-vertex deletion inequality (random-current switching lemma):
         <s_0 s_v>_G <= sum_{y ~ 0} [t / (1 + t <s_0 s_y>_{G \ {0y}})] <s_y s_v>_{G \ {0}}.
    2. Exact t^2 vertex-deletion penalty inequality (random-current switching lemma
       + Griffiths-II monotonicity):
         <s_0 s_1>_H - <s_0 s_1>_{H \ {q}} <= t^2 sum_{w1 != w2 in N_H(q)} <s_0 s_w1>_H <s_1 s_w2>_H.
    3. 15 exact 17-spin x 7-layer local subgraph correlation tables computed via
       certified positive-entry transfer matrices (exact power-of-2 rescaling,
       explicit binary-tree pairwise summation, exact integer (n_op, n_exp) error
       count tracking evaluated in directed-rounding Decimal arithmetic).
    4. Exact overflow-guarded int64 Collatz-Wielandt / Perron-Frobenius contraction
       certificate: sum_d W_int[s, d] * V_int[dst[s, d]] < SCALE * V_int[s] for all s.

Upper bound (K_c <= 0.23071):
  Sharp 1-bond reflection-positivity infrared bound using the real-valued
  reflection-positive bond kernel W(a)_{s,t} = e^K cos(a - (phi/2)(s - t)) with
  cos(phi) = e^{-2K}, yielding G_hat(k) <= [2(1 - E_1) + 4/(e^{4K}-1)] / (2 eps(k)),
  self-consistent energy bound 1 - E_1 <= 1/(e^{4K}-1), and hence
  1 <= m^+(K)^2 + W / (e^{4K} - 1), certified via Watson's (1939) exact AGM formula
  in directed-rounding Decimal interval arithmetic.
"""

import json
import math
import time
from decimal import Decimal, localcontext, ROUND_FLOOR, ROUND_CEILING
import numpy as np

# ==============================================================================
# Part 0: Exact directed-rounding Decimal interval primitives (stdlib only)
# ==============================================================================

PREC = 50


def dec_add(a, b, mode):
    with localcontext() as ctx:
        ctx.prec = PREC
        ctx.rounding = mode
        return a + b


def dec_sub(a, b, mode):
    with localcontext() as ctx:
        ctx.prec = PREC
        ctx.rounding = mode
        return a - b


def dec_mul(a, b, mode):
    with localcontext() as ctx:
        ctx.prec = PREC
        ctx.rounding = mode
        return a * b


def dec_div(a, b, mode):
    with localcontext() as ctx:
        ctx.prec = PREC
        ctx.rounding = mode
        return a / b


def iv_add(a, b):
    return (dec_add(a[0], b[0], ROUND_FLOOR), dec_add(a[1], b[1], ROUND_CEILING))


def iv_sub(a, b):
    return (dec_sub(a[0], b[1], ROUND_FLOOR), dec_sub(a[1], b[0], ROUND_CEILING))


def iv_mul_pos(a, b):
    assert a[0] >= 0 and b[0] >= 0
    return (dec_mul(a[0], b[0], ROUND_FLOOR), dec_mul(a[1], b[1], ROUND_CEILING))


def iv_div_pos(a, b):
    assert a[0] >= 0 and b[0] > 0
    return (dec_div(a[0], b[1], ROUND_FLOOR), dec_div(a[1], b[0], ROUND_CEILING))


def dec_pow_ceil(base, exp_int):
    """Certified upper bound on base**exp_int for base >= 1 and integer exp_int >= 0."""
    assert base >= 1 and exp_int >= 0
    res = Decimal(1)
    b = base
    n = exp_int
    while n > 0:
        if n & 1:
            res = dec_mul(res, b, ROUND_CEILING)
        n >>= 1
        if n > 0:
            b = dec_mul(b, b, ROUND_CEILING)
    return res


def dec_sqrt_interval(x_dec):
    """Certified [lo, hi] enclosure of sqrt(x_dec) for x_dec > 0, verified by squaring."""
    assert x_dec > 0
    with localcontext() as ctx:
        ctx.prec = PREC
        ctx.rounding = ROUND_FLOOR
        lo = x_dec.sqrt()
        while dec_mul(lo, lo, ROUND_CEILING) > x_dec:
            lo = dec_sub(lo, Decimal(10) ** (-(PREC - 2)), ROUND_FLOOR)
        ctx.rounding = ROUND_CEILING
        hi = x_dec.sqrt()
        while dec_mul(hi, hi, ROUND_FLOOR) < x_dec:
            hi = dec_add(hi, Decimal(10) ** (-(PREC - 2)), ROUND_CEILING)
    assert lo > 0 and dec_mul(lo, lo, ROUND_CEILING) <= x_dec <= dec_mul(hi, hi, ROUND_FLOOR)
    return (lo, hi)


def dec_exp_interval(x_dec):
    """Certified [lo, hi] enclosure of exp(x_dec) via Taylor series + exact tail."""
    if x_dec < 0:
        p = dec_exp_interval(-x_dec)
        return iv_div_pos((Decimal(1), Decimal(1)), p)
    if x_dec > Decimal(1):
        # Exact halving in base 10 when x_dec has < PREC-1 digits
        half = x_dec / Decimal(2)
        assert half + half == x_dec, "Non-exact halving in dec_exp_interval"
        h = dec_exp_interval(half)
        return iv_mul_pos(h, h)
    # 0 <= x_dec <= 1: sum_{k=0}^{39} x^k / k! with tail <= 2 * term_39 * x / 40
    s_lo = Decimal(0)
    s_hi = Decimal(0)
    term_lo = Decimal(1)
    term_hi = Decimal(1)
    N_TERMS = 40
    for k in range(N_TERMS):
        s_lo = dec_add(s_lo, term_lo, ROUND_FLOOR)
        s_hi = dec_add(s_hi, term_hi, ROUND_CEILING)
        if k < N_TERMS - 1:
            term_lo = dec_div(dec_mul(term_lo, x_dec, ROUND_FLOOR), Decimal(k + 1), ROUND_FLOOR)
            term_hi = dec_div(dec_mul(term_hi, x_dec, ROUND_CEILING), Decimal(k + 1), ROUND_CEILING)
    # Remainder: sum_{m>=40} x^m/m! <= (x^40/40!) / (1 - x/41) < 2 * (term_39 * x / 40)
    rem_num = dec_mul(dec_mul(Decimal(2), term_hi, ROUND_CEILING), x_dec, ROUND_CEILING)
    rem = dec_div(rem_num, Decimal(N_TERMS), ROUND_CEILING)
    s_hi = dec_add(s_hi, rem, ROUND_CEILING)
    return (s_lo, s_hi)


def dec_tanh_interval(x_dec):
    """Certified [lo, hi] enclosure of tanh(x_dec) = (e^{2x}-1)/(e^{2x}+1) for x_dec > 0."""
    assert x_dec > 0
    e2 = dec_exp_interval(Decimal(2) * x_dec)
    num = iv_sub(e2, (Decimal(1), Decimal(1)))
    den = iv_add(e2, (Decimal(1), Decimal(1)))
    return iv_div_pos(num, den)


# Exact Decimal upper bound on 1 / (1 - 2^{-53}) for IEEE-754 float64 round-to-nearest-even
# For any normal float64 operation on non-negative operands, fl / exact in [1/F_OP_DEC, F_OP_DEC].
U_MACH_DEC = Decimal(1) / (Decimal(2) ** 53)
F_OP_DEC = dec_div(Decimal(1), dec_sub(Decimal(1), U_MACH_DEC, ROUND_FLOOR), ROUND_CEILING)


# ==============================================================================
# Part 1: Certified positive-entry transfer matrix for local subgraph correlations
# ==============================================================================

def pairwise_sum_pos(arr):
    """Explicit binary-tree pairwise sum of non-negative 1D float64 array."""
    a = arr
    depth = 0
    while a.size > 1:
        if a.size & 1:
            a = np.concatenate((a[:-1:2] + a[1::2], a[-1:]))
        else:
            a = a[0::2] + a[1::2]
        depth += 1
    return float(a[0]), depth


def make_exp_table(K_dec):
    """Certified float64 values and exact Decimal multiplicative error factor F_exp_dec >= 1."""
    e1 = dec_exp_interval(K_dec)
    em1 = dec_exp_interval(-K_dec)
    e2 = dec_exp_interval(Decimal(2) * K_dec)
    em2 = dec_exp_interval(Decimal(-2) * K_dec)
    exact = {
        -2: em2,
        -1: em1,
        0: (Decimal(1), Decimal(1)),
        1: e1,
        2: e2,
    }
    exp_f = {}
    F_exp_dec = Decimal(1)
    for h, (lo, hi) in exact.items():
        val = float((lo + hi) / Decimal(2))
        exp_f[h] = val
        v_dec = Decimal.from_float(val)
        assert v_dec > 0 and lo > 0
        r1 = dec_div(v_dec, lo, ROUND_CEILING)
        r2 = dec_div(hi, v_dec, ROUND_CEILING)
        if r1 > F_exp_dec:
            F_exp_dec = r1
        if r2 > F_exp_dec:
            F_exp_dec = r2
    return exp_f, F_exp_dec


def all_corrs_certified(S_xy, z_min, z_max, exp_f, F_exp_dec, pin_site, skip_edge, del_set):
    """Compute certified [lo, hi] enclosures of <sigma_{pin_site} sigma_x> for all x in box.

    Uses site-by-site forward-backward transfer matrix on non-negative IEEE-754 normal
    float64s with exact power-of-2 rescaling and explicit binary-tree pairwise summation.
    Every non-zero entry satisfies fl / exact in [1/R, R] where
      R = F_OP_DEC**n_op * F_exp_dec**n_exp,
    tracked with exact Python integers (n_op, n_exp) and evaluated in ROUND_CEILING Decimal.
    """
    M = len(S_xy)
    Lz = z_max - z_min + 1
    nsites = M * Lz
    nstates = 1 << M
    xy_to_pos = {xy: i for i, xy in enumerate(S_xy)}
    pin_idx = (pin_site[2] - z_min) * M + xy_to_pos[(pin_site[0], pin_site[1])]

    def has_edge(a, b):
        if a in del_set or b in del_set:
            return False
        if (a == skip_edge[0] and b == skip_edge[1]) or (a == skip_edge[1] and b == skip_edge[0]):
            return False
        return True

    sites = [(x, y, z) for z in range(z_min, z_max + 1) for (x, y) in S_xy]
    prev_nbrs = []
    for pos, (x, y) in enumerate(S_xy):
        nbs = []
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb = (x + dx, y + dy)
            if nb in xy_to_pos and xy_to_pos[nb] < pos:
                nbs.append((xy_to_pos[nb], nb))
        prev_nbrs.append(nbs)

    eK = exp_f[1]
    emK = exp_f[-1]
    tab_p = np.array([exp_f[-2], exp_f[-1], 1.0, exp_f[1], exp_f[2]], dtype=np.float64)
    tab_m = np.array([exp_f[2], exp_f[1], 1.0, exp_f[-1], exp_f[-2]], dtype=np.float64)

    # Precompute 1D spin vectors along inner axis of length (1 << pos) for each nb_pos < pos
    spin_inner = {}
    for pos in range(M):
        n_lo = 1 << pos
        ar = np.arange(n_lo, dtype=np.int32)
        for nb_pos, _ in prev_nbrs[pos]:
            spin_inner[(pos, nb_pos)] = np.where((ar & (1 << nb_pos)) != 0, np.int8(1), np.int8(-1))

    # Forward pass
    fwd = [None] * nsites
    op_fwd = [0] * nsites
    exp_fwd = [0] * nsites
    Z = np.zeros(nstates, dtype=np.float64)
    Z[0] = 1.0
    n_op_Z = 0
    n_exp_Z = 0

    for idx, (x, y, z) in enumerate(sites):
        pos = idx % M
        n_lo = 1 << pos
        Zv = Z.reshape(-1, 2, n_lo)
        z0 = Zv[:, 0, :]
        z1 = Zv[:, 1, :]

        act = [nb_pos for nb_pos, (nx, ny) in prev_nbrs[pos] if has_edge((x, y, z), (nx, ny, z))]
        has_xy = len(act) > 0
        if has_xy:
            h1d = np.zeros(n_lo, dtype=np.int8)
            for nb_pos in act:
                h1d += spin_inner[(pos, nb_pos)]
            wp = tab_p[h1d + 2]
            wm = tab_m[h1d + 2]

        has_z = (z > z_min) and has_edge((x, y, z), (x, y, z - 1))
        if z == z_min:
            zm = z0
            zp = z0
            op_mid, exp_mid = n_op_Z, n_exp_Z
        elif has_z:
            zm = z0 * eK + z1 * emK
            zp = z0 * emK + z1 * eK
            # 1 mul by exp_f (+1 op, +1 exp) then 1 non-negative add (+1 op)
            op_mid, exp_mid = n_op_Z + 2, n_exp_Z + 1
        else:
            zm = z0 + z1
            zp = zm
            op_mid, exp_mid = n_op_Z + 1, n_exp_Z

        Z_new = np.empty_like(Z)
        Znv = Z_new.reshape(-1, 2, n_lo)
        if idx == pin_idx:
            Znv[:, 0, :] = 0.0
            Znv[:, 1, :] = zp * wp if has_xy else zp
        else:
            Znv[:, 0, :] = zm * wm if has_xy else zm
            Znv[:, 1, :] = zp * wp if has_xy else zp
        op_new = op_mid + (1 if has_xy else 0)
        exp_new = exp_mid + (1 if has_xy else 0)

        # Normal-range assertion BEFORE exact power-of-2 rescaling
        nz = Z_new[Z_new > 0.0]
        if not (nz.size > 0 and float(np.min(nz)) > 1e-50 and float(np.max(nz)) < 1e50):
            raise RuntimeError("Pre-scale normal-range assertion failed in forward pass")
        mx = float(np.max(Z_new))
        exp2 = int(math.floor(math.log2(mx)))
        assert -100 < exp2 < 100
        Z_new *= math.ldexp(1.0, -exp2)
        nz2 = Z_new[Z_new > 0.0]
        if not (nz2.size > 0 and float(np.min(nz2)) > 1e-50 and float(np.max(nz2)) < 1e50):
            raise RuntimeError("Post-scale normal-range assertion failed in forward pass")

        fwd[idx] = Z_new
        op_fwd[idx] = op_new
        exp_fwd[idx] = exp_new
        Z = Z_new
        n_op_Z = op_new
        n_exp_Z = exp_new

    # Backward pass
    B = np.ones(nstates, dtype=np.float64)
    n_op_B = 0
    n_exp_B = 0
    corrs_lo = {}
    corrs_hi = {}

    for idx in range(nsites - 1, -1, -1):
        x, y, z = sites[idx]
        pos = idx % M
        n_lo = 1 << pos
        Fv = fwd[idx].reshape(-1, 2, n_lo)
        Bv = B.reshape(-1, 2, n_lo)

        prod0 = (Fv[:, 0, :] * Bv[:, 0, :]).ravel()
        prod1 = (Fv[:, 1, :] * Bv[:, 1, :]).ravel()
        p0, d0 = pairwise_sum_pos(prod0)
        p1, d1 = pairwise_sum_pos(prod1)
        assert (p0 == 0.0) == (idx == pin_idx), f"Unexpected p0==0 at idx={idx}"

        if idx == pin_idx:
            corrs_lo[(x, y, z)] = Decimal(1)
            corrs_hi[(x, y, z)] = Decimal(1)
        else:
            # Exact integer error counts on p0, p1:
            # Fv*Bv adds +1 op; binary-tree pairwise sum of depth d adds +d ops.
            n_op_p = op_fwd[idx] + n_op_B + 1 + max(d0, d1)
            n_exp_p = exp_fwd[idx] + n_exp_B
            R_p = dec_mul(dec_pow_ceil(F_OP_DEC, n_op_p), dec_pow_ceil(F_exp_dec, n_exp_p), ROUND_CEILING)
            R2 = dec_mul(R_p, R_p, ROUND_CEILING)

            p0_d = Decimal.from_float(p0)
            p1_d = Decimal.from_float(p1)
            assert p0_d > 0 and p1_d > 0
            # Exact ratio r = p0_ex / p1_ex in [p0_d / (p1_d * R2), (p0_d * R2) / p1_d]
            r_hi = dec_div(dec_mul(p0_d, R2, ROUND_CEILING), p1_d, ROUND_CEILING)
            r_lo = dec_div(p0_d, dec_mul(p1_d, R2, ROUND_CEILING), ROUND_FLOOR)

            # corr = (1 - r) / (1 + r) is strictly decreasing in r >= 0
            if r_hi >= Decimal(1):
                c_lo = Decimal(0)
            else:
                num_lo = dec_sub(Decimal(1), r_hi, ROUND_FLOOR)
                den_hi = dec_add(Decimal(1), r_hi, ROUND_CEILING)
                c_lo = dec_div(num_lo, den_hi, ROUND_FLOOR)
                if c_lo < 0:
                    c_lo = Decimal(0)

            num_hi = dec_sub(Decimal(1), r_lo, ROUND_CEILING)
            den_lo = dec_add(Decimal(1), r_lo, ROUND_FLOOR)
            c_hi = dec_div(num_hi, den_lo, ROUND_CEILING)
            if c_hi > Decimal(1):
                c_hi = Decimal(1)
            assert Decimal(0) <= c_lo <= c_hi <= Decimal(1)
            corrs_lo[(x, y, z)] = c_lo
            corrs_hi[(x, y, z)] = c_hi

        # Propagate B backward (exact transpose of forward step)
        b0 = Bv[:, 0, :]
        b1 = Bv[:, 1, :]
        act = [nb_pos for nb_pos, (nx, ny) in prev_nbrs[pos] if has_edge((x, y, z), (nx, ny, z))]
        has_xy = len(act) > 0
        if has_xy:
            h1d = np.zeros(n_lo, dtype=np.int8)
            for nb_pos in act:
                h1d += spin_inner[(pos, nb_pos)]
            wp = tab_p[h1d + 2]
            wm = tab_m[h1d + 2]
            bm = 0.0 if idx == pin_idx else b0 * wm
            bp = b1 * wp
            op_mid, exp_mid = n_op_B + 1, n_exp_B + 1
        else:
            bm = 0.0 if idx == pin_idx else b0
            bp = b1
            op_mid, exp_mid = n_op_B, n_exp_B

        has_z = (z > z_min) and has_edge((x, y, z), (x, y, z - 1))
        B_new = np.empty_like(B)
        Bnv = B_new.reshape(-1, 2, n_lo)
        if z == z_min:
            Bnv[:, 0, :] = bp if idx == pin_idx else (bm + bp)
            Bnv[:, 1, :] = 0.0
            op_new = op_mid + (0 if idx == pin_idx else 1)
            exp_new = exp_mid
        elif has_z:
            if idx == pin_idx:
                Bnv[:, 0, :] = bp * emK
                Bnv[:, 1, :] = bp * eK
                op_new, exp_new = op_mid + 1, exp_mid + 1
            else:
                Bnv[:, 0, :] = bm * eK + bp * emK
                Bnv[:, 1, :] = bm * emK + bp * eK
                op_new, exp_new = op_mid + 2, exp_mid + 1
        else:
            s_both = bp if idx == pin_idx else (bm + bp)
            Bnv[:, 0, :] = s_both
            Bnv[:, 1, :] = s_both
            op_new = op_mid + (0 if idx == pin_idx else 1)
            exp_new = exp_mid

        nz = B_new[B_new > 0.0]
        if not (nz.size > 0 and float(np.min(nz)) > 1e-50 and float(np.max(nz)) < 1e50):
            raise RuntimeError("Pre-scale normal-range assertion failed in backward pass")
        mx = float(np.max(B_new))
        exp2 = int(math.floor(math.log2(mx)))
        assert -100 < exp2 < 100
        B_new *= math.ldexp(1.0, -exp2)
        nz2 = B_new[B_new > 0.0]
        if not (nz2.size > 0 and float(np.min(nz2)) > 1e-50 and float(np.max(nz2)) < 1e50):
            raise RuntimeError("Post-scale normal-range assertion failed in backward pass")
        B = B_new
        n_op_B = op_new
        n_exp_B = exp_new

    return corrs_lo, corrs_hi


# ==============================================================================
# Part 2: Brute-force small-graph verification of transfer matrix & inequalities
# ==============================================================================

def brute_force_corrs(verts, edges, K_dec):
    """Exact-count Decimal brute-force Ising 2-point correlations on a small graph."""
    n = len(verts)
    m = len(edges)
    eK_lo, eK_hi = dec_exp_interval(K_dec)
    eK_mid = (eK_lo + eK_hi) / Decimal(2)
    emK_mid = Decimal(1) / eK_mid
    # Count exact integer multiplicities per energy level e_sum in [-m, m] (zero cancellation noise)
    z_cnt = {}
    num_cnt = [[{} for _ in range(n)] for _ in range(n)]
    for st in range(1 << n):
        sp = [1 if (st >> i) & 1 else -1 for i in range(n)]
        e_sum = 0
        for u, v in edges:
            e_sum += sp[u] * sp[v]
        z_cnt[e_sum] = z_cnt.get(e_sum, 0) + 1
        for i in range(n):
            si = sp[i]
            for j in range(i, n):
                d = num_cnt[i][j]
                d[e_sum] = d.get(e_sum, 0) + si * sp[j]
    with localcontext() as ctx:
        ctx.prec = PREC
        pow_w = {e: (eK_mid ** e if e >= 0 else emK_mid ** (-e)) for e in z_cnt}
        Z = sum(Decimal(c) * pow_w[e] for e, c in z_cnt.items())
        C = [[Decimal(0)] * n for _ in range(n)]
        for i in range(n):
            for j in range(i, n):
                s = sum(Decimal(c) * pow_w[e] for e, c in num_cnt[i][j].items() if c != 0)
                C[i][j] = C[j][i] = s / Z
    return C


def run_self_tests(K_dec, exp_f, F_exp_dec, t_hi):
    """Verify transfer matrix vs exact brute force (z_min and interior pin), plus Lemmas 1 & 2."""
    # Test 1a: 2x2x2 cube with pin at z=z_min=0, skipped edge, deleted vertex
    S2x2 = [(0, 0), (1, 0), (0, 1), (1, 1)]
    del_set = {(1, 1, 0)}
    skip_edge = ((0, 0, 0), (0, 0, 1))
    c_lo, c_hi = all_corrs_certified(S2x2, 0, 1, exp_f, F_exp_dec, (0, 0, 0), skip_edge, del_set)
    verts = [(x, y, z) for z in range(2) for (x, y) in S2x2]
    vidx = {v: i for i, v in enumerate(verts)}
    edges = []
    for i, a in enumerate(verts):
        for j in range(i + 1, len(verts)):
            b = verts[j]
            if abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2]) == 1:
                if a in del_set or b in del_set:
                    continue
                if (a == skip_edge[0] and b == skip_edge[1]) or (a == skip_edge[1] and b == skip_edge[0]):
                    continue
                edges.append((i, j))
    C_bf = brute_force_corrs(verts, edges, K_dec)
    for v in verts:
        val_bf = C_bf[vidx[(0, 0, 0)]][vidx[v]]
        assert c_lo[v] <= val_bf <= c_hi[v], f"TM mismatch at {v}: {val_bf} not in [{c_lo[v]}, {c_hi[v]}]"

    # Test 1b: 3-site L-shape x 3 layers (9 spins) with pin in interior layer z=1!
    SL3 = [(0, 0), (1, 0), (0, 1)]
    del_set2 = {(1, 0, 0)}
    skip_edge2 = ((0, 0, 1), (0, 0, 2))
    c2_lo, c2_hi = all_corrs_certified(SL3, 0, 2, exp_f, F_exp_dec, (0, 0, 1), skip_edge2, del_set2)
    verts2 = [(x, y, z) for z in range(3) for (x, y) in SL3]
    vidx2 = {v: i for i, v in enumerate(verts2)}
    edges2 = []
    for i, a in enumerate(verts2):
        for j in range(i + 1, len(verts2)):
            b = verts2[j]
            if abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2]) == 1:
                if a in del_set2 or b in del_set2:
                    continue
                if (a == skip_edge2[0] and b == skip_edge2[1]) or (a == skip_edge2[1] and b == skip_edge2[0]):
                    continue
                edges2.append((i, j))
    C_bf2 = brute_force_corrs(verts2, edges2, K_dec)
    for v in verts2:
        val_bf = C_bf2[vidx2[(0, 0, 1)]][vidx2[v]]
        assert c2_lo[v] <= val_bf <= c2_hi[v], f"Interior-pin TM mismatch at {v}"

    # Test 2: Lemma 1 & Lemma 2 on full 2x2x2 cube (non-tree with six 4-cycles)
    all_edges = []
    for i, a in enumerate(verts):
        for j in range(i + 1, len(verts)):
            b = verts[j]
            if abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2]) == 1:
                all_edges.append((i, j))
    C_full = brute_force_corrs(verts, all_edges, K_dec)
    edges_no0 = [(a, b) for (a, b) in all_edges if a != 0 and b != 0]
    C_no0 = brute_force_corrs(verts, edges_no0, K_dec)
    rhs_lem1 = Decimal(0)
    for a, b in all_edges:
        if a == 0 or b == 0:
            y = b if a == 0 else a
            edges_noe = [e for e in all_edges if e != (a, b)]
            C_noe = brute_force_corrs(verts, edges_noe, K_dec)
            rhs_lem1 += (t_hi / (Decimal(1) + t_hi * C_noe[0][y])) * C_no0[y][7]
    assert C_full[0][7] <= rhs_lem1, "Lemma 1 check failed"

    # Lemma 2: deleting q=3 on cube for correlation (0, 7)
    edges_noq = [(a, b) for (a, b) in all_edges if a != 3 and b != 3]
    C_noq = brute_force_corrs(verts, edges_noq, K_dec)
    nbrs_q = [b if a == 3 else a for (a, b) in all_edges if a == 3 or b == 3]
    pen = Decimal(0)
    for w1 in nbrs_q:
        for w2 in nbrs_q:
            if w1 != w2:
                pen += t_hi * t_hi * C_full[0][w1] * C_full[7][w2]
    assert C_full[0][7] - C_noq[0][7] <= pen, "Lemma 2 check failed"


# ==============================================================================
# Part 3: Build 15 certified 17-spin x 7-layer boxes & integer delta tables
# ==============================================================================

DX = np.array([1, -1, 0, 0, 0, 0], dtype=np.int8)
DY = np.array([0, 0, 1, -1, 0, 0], dtype=np.int8)
DZ = np.array([0, 0, 0, 0, 1, -1], dtype=np.int8)
DIRS_TUP = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]

# Fixed integer scale for u and delta (10^12 -> exact int64, max u ~ 0.08 -> 8*10^10 << 2^62)
U_SCALE = 10 ** 12


def build_certified_boxes(K_dec, exp_f, F_exp_dec, t2_hi):
    S13 = [(x, y) for y in range(-2, 3) for x in range(-2, 3) if abs(x) + abs(y) <= 2]
    S17_str = S13 + [(2, 1), (2, -1), (-2, 1), (-2, -1)]
    S17_trn = S13 + [(2, 1), (2, -1), (1, 2), (1, -2)]

    cores = [
        {(0, 0, -1)},
        {(0, 0, -1), (-1, 0, -1)},
        {(-1, 0, 0)},
        {(-1, 0, 0), (-1, 1, 0)},
        {(-1, 0, 0), (-1, 0, -1)},
        {(-1, 0, 0), (-1, 0, 1)},
        {(-1, 0, 0), (0, 0, -1)},
        {(-1, 0, 0), (0, -1, 0)},
        {(-1, 0, 0), (0, -1, 0), (-1, 0, 1)},
        {(-1, 0, 0), (0, -1, 0), (0, 0, -1)},
        {(-1, 0, 0), (-1, 0, 1), (0, 0, -1)},
        {(-1, 0, 0), (0, -1, 1)},
        {(-1, 0, 0), (1, 0, 0)},
        {(-1, 0, 0), (-1, 1, 0), (-1, 1, 1)},
        {(-1, 0, 0), (0, -1, 0), (-1, -1, 0)},
    ]

    v0 = (0, 0, 0)
    v1 = (0, 0, 1)
    nB = len(cores)
    # Flat lookup grid for (x+3, y+3, z+3) in 7 x 7 x 9 = 441 (+1 dummy slot 441 for out-of-box = 0)
    u_base_int = np.zeros(nB, dtype=np.int64)
    delta_flat = np.zeros((nB, 442), dtype=np.int64)

    for bi, del_set in enumerate(cores):
        S_use = S17_trn if (-1, 0, 0) in del_set else S17_str
        c0_lo, c0_hi = all_corrs_certified(S_use, -2, 4, exp_f, F_exp_dec, v0, (v0, v1), del_set)
        c1_lo, c1_hi = all_corrs_certified(S_use, -2, 4, exp_f, F_exp_dec, v1, (v0, v1), del_set)
        u_base_int[bi] = int(dec_mul(c0_lo[v1], Decimal(U_SCALE), ROUND_FLOOR).to_integral_value(rounding=ROUND_FLOOR))

        verts = {(x, y, z) for z in range(-2, 5) for (x, y) in S_use if (x, y, z) not in del_set}
        for q in verts:
            fidx = (q[0] + 3) * 63 + (q[1] + 3) * 9 + (q[2] + 3)
            if q == v0 or q == v1:
                delta_flat[bi, fidx] = 10 * U_SCALE
                continue
            nbrs = [(q[0] + dx, q[1] + dy, q[2] + dz) for dx, dy, dz in DIRS_TUP
                    if (q[0] + dx, q[1] + dy, q[2] + dz) in verts]
            pen = Decimal(0)
            for i in range(len(nbrs)):
                for j in range(len(nbrs)):
                    if i != j:
                        term = dec_mul(c0_hi[nbrs[i]], c1_hi[nbrs[j]], ROUND_CEILING)
                        pen = dec_add(pen, term, ROUND_CEILING)
            pen_hi = dec_mul(t2_hi, pen, ROUND_CEILING)
            delta_flat[bi, fidx] = int(dec_mul(pen_hi, Decimal(U_SCALE), ROUND_CEILING).to_integral_value(rounding=ROUND_CEILING))
    return u_base_int, delta_flat


# ==============================================================================
# Part 4: Vectorized L=13 finite-deletion automaton & exact int64 certification
# ==============================================================================

L_MEM = 13
ROT_P = np.array([[0, 1, 2], [0, 1, 2], [1, 0, 2], [1, 0, 2], [2, 1, 0], [2, 1, 0]], dtype=np.int8)
ROT_S = np.array([[1, 1, 1], [-1, 1, 1], [1, -1, 1], [-1, 1, 1], [1, 1, -1], [-1, 1, 1]], dtype=np.int8)
D4_YZ = [(0, 1, 1), (0, 1, -1), (0, -1, 1), (0, -1, -1),
         (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)]

# Fixed signed permutations mapping direction d -> (0, 0, +1) (for evaluating boxes along e = ((0,0,0),(0,0,1)))
R_TO_Z_P = np.array([[2, 1, 0], [2, 1, 0], [0, 2, 1], [0, 2, 1], [0, 1, 2], [0, 1, 2]], dtype=np.int8)
R_TO_Z_S = np.array([[-1, 1, 1], [1, 1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1], [1, -1, -1]], dtype=np.int8)
D4_XY = [(0, 1, 1), (0, 1, -1), (0, -1, 1), (0, -1, -1),
         (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)]


def verify_symmetries():
    """Verify all rotation/reflection tables are exact O_h signed permutations of Z^3."""
    for d in range(6):
        assert sorted(ROT_P[d].tolist()) == [0, 1, 2]
        assert all(abs(int(s)) == 1 for s in ROT_S[d])
        assert sorted(R_TO_Z_P[d].tolist()) == [0, 1, 2]
        assert all(abs(int(s)) == 1 for s in R_TO_Z_S[d])
        v = np.array([DX[d], DY[d], DZ[d]])
        assert tuple(ROT_S[d] * v[ROT_P[d]]) == (1, 0, 0)
        assert tuple(R_TO_Z_S[d] * v[R_TO_Z_P[d]]) == (0, 0, 1)
    for sw, s1, s2 in D4_YZ:
        assert sw in (0, 1) and abs(s1) == 1 and abs(s2) == 1
    for sw, s1, s2 in D4_XY:
        assert sw in (0, 1) and abs(s1) == 1 and abs(s2) == 1


def canonicalize_batch(coords, lives):
    M = coords.shape[0]
    y = coords[:, 1:, 1].astype(np.int16)
    z = coords[:, 1:, 2].astype(np.int16)
    act = lives[:, 1:] > 0
    shifts = (np.arange(6, dtype=np.uint64) * 8)[::-1]
    best_hi = np.full(M, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    best_lo = np.full(M, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    best_y = np.empty_like(coords[:, 1:, 1])
    best_z = np.empty_like(coords[:, 1:, 2])
    for sw, sy, sz in D4_YZ:
        ty = (z if sw else y) * sy
        tz = (y if sw else z) * sz
        b = np.where(act, ((ty + 7) << 4) | (tz + 7), 0).astype(np.uint64)
        hi = np.sum(b[:, :6] << shifts, axis=1, dtype=np.uint64)
        lo = np.sum(b[:, 6:] << shifts, axis=1, dtype=np.uint64)
        better = (hi < best_hi) | ((hi == best_hi) & (lo < best_lo))
        if np.any(better):
            best_hi = np.where(better, hi, best_hi)
            best_lo = np.where(better, lo, best_lo)
            best_y[better] = ty[better].astype(np.int8)
            best_z[better] = tz[better].astype(np.int8)
    out_c = coords.copy()
    out_c[:, 1:, 1] = np.where(act, best_y, 0)
    out_c[:, 1:, 2] = np.where(act, best_z, 0)
    return out_c


def pack_states_bytes(coords, lives):
    act = lives > 0
    u = np.where(
        act,
        (lives.astype(np.uint16) << 12)
        | ((coords[:, :, 0].astype(np.int16) + 7).astype(np.uint16) << 8)
        | ((coords[:, :, 1].astype(np.int16) + 7).astype(np.uint16) << 4)
        | (coords[:, :, 2].astype(np.int16) + 7).astype(np.uint16),
        np.uint16(0),
    )
    return np.ascontiguousarray(u).view(np.dtype((np.void, 2 * L_MEM))).ravel()


def compute_best_u_batch(c_sub, l_sub, d, u_base_int, delta_flat):
    """For a batch of M states taking step d, compute certified integer lower bound u_int >= 0.

    Rotates D(s) by R_TO_Z[d] so d -> (0,0,1), then maximizes over all 8 D4 symmetries
    and all 15 precomputed boxes: u_base_int[b] - sum_{q in D} delta_flat[b, q].
    All arithmetic is exact int64.
    """
    M = c_sub.shape[0]
    act = l_sub > 0  # (M, 13)
    rot = c_sub[:, :, R_TO_Z_P[d]] * R_TO_Z_S[d]  # (M, 13, 3)
    rx = rot[:, :, 0].astype(np.int32)
    ry = rot[:, :, 1].astype(np.int32)
    rz = rot[:, :, 2].astype(np.int32) + 3
    z_ok = act & (rz >= 0) & (rz < 9)

    best_u = np.zeros(M, dtype=np.int64)
    nB = u_base_int.size
    for sw, sx, sy in D4_XY:
        qx = (ry if sw else rx) * sx + 3
        qy = (rx if sw else ry) * sy + 3
        inb = z_ok & (qx >= 0) & (qx < 7) & (qy >= 0) & (qy < 7)
        fidx = np.where(inb, qx * 63 + qy * 9 + rz, 441)
        for bi in range(nB):
            pen = np.sum(delta_flat[bi][fidx], axis=1, dtype=np.int64)
            u_cand = u_base_int[bi] - pen
            np.maximum(best_u, u_cand, out=best_u)
    return best_u


def certify_lower_bound(K_str):
    t0 = time.time()
    K_dec = Decimal(K_str)
    exp_f, F_exp_dec = make_exp_table(K_dec)
    t_lo, t_hi = dec_tanh_interval(K_dec)
    t2_hi = dec_mul(t_hi, t_hi, ROUND_CEILING)

    verify_symmetries()
    run_self_tests(K_dec, exp_f, F_exp_dec, t_hi)

    # Build 15 certified boxes
    u_base_int, delta_flat = build_certified_boxes(K_dec, exp_f, F_exp_dec, t2_hi)
    # Verify int64 overflow impossibility for 13-term penalty sum
    assert 13 * int(np.max(delta_flat)) < (1 << 60), "delta_flat sum overflow guard"
    t1 = time.time()
    print(f"[lower] Built 15 certified 17-spin boxes at K={K_str} in {t1 - t0:.1f}s "
          f"(u_str>={u_base_int[0]/U_SCALE:.6f}, u_trn>={u_base_int[2]/U_SCALE:.6f})")

    # Build full L=13 finite-deletion automaton & exact scaled integer edge weights W_all:
    # Edge weight upper bound: w(u) = t_hi / (1 + t_lo * u_int / U_SCALE)
    # Using exact rational brackets t_lo >= T_LO_NUM / T_DEN, t_hi <= T_HI_NUM / T_DEN
    # and conservative downward quantization uq * U_STEP <= u_int:
    #   W_int = ceil(W_SCALE * T_HI_NUM * U_SCALE / (T_DEN * U_SCALE + T_LO_NUM * (uq * U_STEP))).
    W_SCALE = 10 ** 8
    T_DEN = 10 ** 15
    T_LO_NUM = int(dec_mul(t_lo, Decimal(T_DEN), ROUND_FLOOR).to_integral_value(rounding=ROUND_FLOOR))
    T_HI_NUM = int(dec_mul(t_hi, Decimal(T_DEN), ROUND_CEILING).to_integral_value(rounding=ROUND_CEILING))
    U_STEP = 10 ** 5
    W_LUT_CACHE = {}

    def u_int_to_W_int(u_arr):
        uq = u_arr // U_STEP
        uniq_q, inv = np.unique(uq, return_inverse=True)
        w_uniq = np.empty(uniq_q.size, dtype=np.int64)
        num = W_SCALE * T_HI_NUM * U_SCALE
        base_den = T_DEN * U_SCALE
        for k, qv in enumerate(uniq_q.tolist()):
            val = W_LUT_CACHE.get(qv)
            if val is None:
                den = base_den + T_LO_NUM * (qv * U_STEP)
                val = (num + den - 1) // den
                W_LUT_CACHE[qv] = val
            w_uniq[k] = val
        return w_uniq[inv]

    frontier_c = np.zeros((1, L_MEM, 3), dtype=np.int8)
    frontier_l = np.zeros((1, L_MEM), dtype=np.int8)
    seen = {pack_states_bytes(frontier_c, frontier_l)[0].tobytes(): 0}
    total_states = 1

    dst_chunks = []
    w_chunks = []
    CHUNK_MAX = 65536

    while frontier_c.shape[0] > 0:
        B = frontier_c.shape[0]
        dst_wave = np.zeros((B, 6), dtype=np.int32)
        w_wave = np.zeros((B, 6), dtype=np.int64)
        new_c_list = []
        new_l_list = []

        for d in range(6):
            act = frontier_l > 0
            hit = act & (frontier_c[:, :, 0] == DX[d]) & (frontier_c[:, :, 1] == DY[d]) & (frontier_c[:, :, 2] == DZ[d])
            ok = ~np.any(hit, axis=1)
            idx_ok = np.nonzero(ok)[0]
            if idx_ok.size == 0:
                continue

            for start in range(0, idx_ok.size, CHUNK_MAX):
                sub_idx = idx_ok[start:start + CHUNK_MAX]
                c_sub = frontier_c[sub_idx]
                l_sub = frontier_l[sub_idx]
                M = sub_idx.size

                # 1. Exact integer lower bound u_int for this transition batch
                u_arr = compute_best_u_batch(c_sub, l_sub, d, u_base_int, delta_flat)
                w_wave[sub_idx, d] = u_int_to_W_int(u_arr)

                # 2. Next state: shift by -d, decrement life, prune nl < dist or nl < 1, add -d with life L
                nx = c_sub[:, :, 0] - DX[d]
                ny = c_sub[:, :, 1] - DY[d]
                nz = c_sub[:, :, 2] - DZ[d]
                nl = l_sub - 1
                dist = np.abs(nx) + np.abs(ny) + np.abs(nz)
                keep = (l_sub > 0) & (nl >= dist) & (nl >= 1)

                shifted = np.stack((nx, ny, nz), axis=2)
                rot = shifted[:, :, ROT_P[d]] * ROT_S[d]

                pos = np.cumsum(keep, axis=1)
                out_c = np.zeros((M, L_MEM, 3), dtype=np.int8)
                out_l = np.zeros((M, L_MEM), dtype=np.int8)
                out_c[:, 0, 0] = -1
                out_l[:, 0] = L_MEM
                rows_k, cols_k = np.nonzero(keep)
                tgt_cols = pos[rows_k, cols_k]
                out_c[rows_k, tgt_cols] = rot[rows_k, cols_k]
                out_l[rows_k, tgt_cols] = nl[rows_k, cols_k]

                canon_c = canonicalize_batch(out_c, out_l)
                # Verify 4-bit coordinate & life packing bounds (guaranteeing strict injectivity)
                assert int(np.min(canon_c)) >= -7 and int(np.max(canon_c)) <= 7
                assert int(np.min(out_l)) >= 0 and int(np.max(out_l)) <= L_MEM

                keys = pack_states_bytes(canon_c, out_l)
                ukeys, first_idx, inv_idx = np.unique(keys, return_index=True, return_inverse=True)
                uid_map = np.empty(ukeys.size, dtype=np.int32)
                new_mask = np.zeros(ukeys.size, dtype=bool)
                for j in range(ukeys.size):
                    kb = ukeys[j].tobytes()
                    sid = seen.get(kb)
                    if sid is None:
                        sid = total_states
                        seen[kb] = sid
                        total_states += 1
                        new_mask[j] = True
                    uid_map[j] = sid
                dst_wave[sub_idx, d] = uid_map[inv_idx]
                if np.any(new_mask):
                    sel = first_idx[new_mask]
                    new_c_list.append(canon_c[sel])
                    new_l_list.append(out_l[sel])

        dst_chunks.append(dst_wave)
        w_chunks.append(w_wave)
        if new_c_list:
            frontier_c = np.concatenate(new_c_list, axis=0)
            frontier_l = np.concatenate(new_l_list, axis=0)
        else:
            frontier_c = np.zeros((0, L_MEM, 3), dtype=np.int8)
            frontier_l = np.zeros((0, L_MEM), dtype=np.int8)

    del seen
    dst_all = np.concatenate(dst_chunks, axis=0)
    W_all = np.concatenate(w_chunks, axis=0)
    del dst_chunks, w_chunks
    N = total_states
    t2 = time.time()
    print(f"[lower] Built L={L_MEM} automaton (N={N} states) in {t2 - t1:.1f}s")

    # Untrusted float64 power iteration to find a positive Perron-Frobenius candidate vector v
    W_flt = W_all.astype(np.float64) * (1.0 / W_SCALE)
    v = np.ones(N, dtype=np.float64)
    for it in range(250):
        vn = np.sum(W_flt * v[dst_all], axis=1)
        v_safe = np.maximum(vn, 1e-12)
        ratios = vn / v
        rmax = float(np.max(ratios))
        rmin_live = float(np.min(ratios[vn > 0]))
        v = v_safe / v_safe[0]
        if rmax < 0.999999 and (rmax - rmin_live) < 1e-7:
            break
    print(f"[lower] Float candidate after {it + 1} iters: max ratio = {rmax:.9f}")

    # Convert to strictly positive int64 certificate V_int (scale max to ~2*10^8, min >= 1)
    V_SCALE = 2.0e8 / float(np.max(v))
    V_int = np.maximum(np.rint(v * V_SCALE).astype(np.int64), 1)

    # Overflow guard: verify max possible sum in int64 < 2^62
    max_W = int(np.max(W_all))
    max_V = int(np.max(V_int))
    assert 6 * max_W * max_V < (1 << 62), "int64 overflow guard triggered"
    assert int(np.min(V_int)) >= 1, "non-positive V_int"

    # EXACT int64 verification: sum_d W_all[s, d] * V_int[dst_all[s, d]] < W_SCALE * V_int[s] for ALL s
    lhs = np.sum(W_all * V_int[dst_all], axis=1, dtype=np.int64)
    rhs = np.int64(W_SCALE) * V_int
    margin = rhs - lhs
    min_margin = int(np.min(margin))
    max_ratio_exact = float(np.max(lhs / rhs))
    assert min_margin > 0, f"Contraction failed! min_margin={min_margin}, max_ratio={max_ratio_exact}"
    print(f"[lower] EXACT int64 contraction CERTIFIED at K={K_str}! "
          f"min(rhs-lhs)={min_margin}, max(lhs/rhs)={max_ratio_exact:.9f}, total={time.time()-t0:.1f}s")
    return K_str


# ==============================================================================
# Part 5: Certified upper bound K_c <= 0.23071 via Sharp 1-Bond RP + Watson AGM
# ==============================================================================

def certify_upper_bound(K_hi_str):
    """Certify e^{4*K_hi} - 1 > W via Watson (1939) exact AGM formula in Decimal."""
    # Sanity self-test: verify |Z(h)| <= Z(0) for the RP bond kernel on a 4x2x2 torus
    K_test = 0.22
    eK_t = math.exp(K_test)
    phi_t = math.acos(math.exp(-2.0 * K_test))
    Lx, Ly, Lz = 4, 2, 2
    N_t = Lx * Ly * Lz
    def tidx(x, y, z): return (z % Lz) * Lx * Ly + (y % Ly) * Lx + (x % Lx)
    edges_t = []
    for z in range(Lz):
        for y in range(Ly):
            for x in range(Lx):
                u = tidx(x, y, z)
                edges_t.append((u, tidx(x + 1, y, z)))
                edges_t.append((u, tidx(x, y + 1, z)))
                edges_t.append((u, tidx(x, y, z + 1)))
    st_arr = np.arange(1 << N_t, dtype=np.int32)
    sp = np.array([((st_arr >> i) & 1) * 2 - 1 for i in range(N_t)], dtype=np.float64)
    H0 = np.zeros(1 << N_t, dtype=np.float64)
    for u, v in edges_t:
        H0 += K_test * sp[u] * sp[v]
    Z0 = float(np.sum(np.exp(H0)))
    h_vec = np.array([0.31 * math.sin(1.7 * i + 0.4) for i in range(N_t)])
    prod = np.ones(1 << N_t, dtype=np.float64)
    for u, v in edges_t:
        prod *= eK_t * np.cos((h_vec[u] - h_vec[v]) - 0.5 * phi_t * (sp[u] - sp[v]))
    Zh = float(np.sum(prod))
    assert abs(Zh) <= Z0 * (1.0 + 1e-12), f"RP check failed: |Zh|={abs(Zh)} > Z0={Z0}"

    # Certify W = 3*(18 + 12*sqrt(2) - 10*sqrt(3) - 7*sqrt(6)) / AGM(1, sqrt(1 - k0^2))^2
    # where k0 = (2 - sqrt(3))*(sqrt(3) - sqrt(2)) (Watson 1939, Quart. J. Math. 10, 266-276)
    s2 = dec_sqrt_interval(Decimal(2))
    s3 = dec_sqrt_interval(Decimal(3))
    s6 = dec_sqrt_interval(Decimal(6))

    # k0 = (2 - sqrt(3))*(sqrt(3) - sqrt(2)) > 0
    f1 = iv_sub((Decimal(2), Decimal(2)), s3)
    f2 = iv_sub(s3, s2)
    k0 = iv_mul_pos(f1, f2)
    k0sq = iv_mul_pos(k0, k0)
    b0sq = iv_sub((Decimal(1), Decimal(1)), k0sq)
    b0_lo, _ = dec_sqrt_interval(b0sq[0])
    assert b0_lo > 0

    # Monotonicity of AGM: rounding a_n, b_n DOWN at each step gives
    #   min(a_n, b_n) <= AGM(a_n, b_n) <= AGM(1, b0_lo) <= AGM(1, sqrt(1 - k0^2)).
    a_lo, b_lo = Decimal(1), b0_lo
    for _ in range(12):
        a_next = dec_div(dec_add(a_lo, b_lo, ROUND_FLOOR), Decimal(2), ROUND_FLOOR)
        ab_lo = dec_mul(a_lo, b_lo, ROUND_FLOOR)
        b_next, _ = dec_sqrt_interval(ab_lo)
        a_lo, b_lo = a_next, b_next
    agm_lo = a_lo if a_lo < b_lo else b_lo
    assert agm_lo > 0

    # Numerator 3*(18 + 12*sqrt(2) - 10*sqrt(3) - 7*sqrt(6)) via pure interval ops
    t1 = iv_add((Decimal(18), Decimal(18)), iv_mul_pos((Decimal(12), Decimal(12)), s2))
    t2 = iv_add(iv_mul_pos((Decimal(10), Decimal(10)), s3), iv_mul_pos((Decimal(7), Decimal(7)), s6))
    diff = iv_sub(t1, t2)
    num = iv_mul_pos((Decimal(3), Decimal(3)), diff)
    den_lo = dec_mul(agm_lo, agm_lo, ROUND_FLOOR)
    W_hi = dec_div(num[1], den_lo, ROUND_CEILING)

    e4K_lo, _ = dec_exp_interval(Decimal(4) * Decimal(K_hi_str))
    lhs_lo = dec_sub(e4K_lo, Decimal(1), ROUND_FLOOR)
    assert lhs_lo > W_hi, f"Upper bound failed: e^(4K)-1 >= {lhs_lo} not > W <= {W_hi}"
    print(f"[upper] Sharp RP bound CERTIFIED at K={K_hi_str}: "
          f"e^(4K)-1 >= {lhs_lo:.12f} > W <= {W_hi:.12f}")
    return K_hi_str


def main():
    lo_str = certify_lower_bound("0.21664")
    hi_str = certify_upper_bound("0.23071")
    print(json.dumps({"interval": [lo_str, hi_str]}))


if __name__ == "__main__":
    main()
