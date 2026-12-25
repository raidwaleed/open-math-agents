#!/usr/bin/env python3
"""
Certified rigorous bounds for the 3D simple cubic lattice SAW connective constant mu_3.

Method (100% zero-float-trust exact integer certification):
1. Exact O_h-canonical Ponitz-Tittmann finite-memory automaton A (L = 14, N = 759,774 states)
   forbidding all cycles of length <= 14. Every n-step SAW maps injectively to a length-n
   walk in A from the empty root state s_0 = 0, verified against all exact 3D SAW counts
   c_0..c_14 (up to c_14 = 4,468,911,678).
2. Certified Upper Bound (mu_3 <= HI):
   Untrusted float64 power iteration proposes a strictly positive integer vector v_UB in Z_{>0}^N;
   exact overflow-guarded int64 Collatz-Wielandt verifies
       HI_DEN * (M_0 v_UB)_u <= HI_NUM * v_UB[u]   for all u in {0, ..., N-1},
   proving c_n <= (v_UB[0]/min(v_UB)) * (HI_NUM/HI_DEN)^n and hence mu_3 <= HI_NUM/HI_DEN.
3. Certified 3D SRW & NBW Green's Functions (G(y) and F(x; 1/5)):
   All required G(y) = 3 * int_0^inf f_{y1}(u) f_{y2}(u) f_{y3}(u) du (f_n(u) = e^{-u} I_n(u))
   are certified in pure-integer fixed-point interval arithmetic (scale S = 10^20):
   - Two-segment composite Boole's rule on [0, 12] and [12, 80] using exact elementary
     derivative bounds |f_n^(k)(u)| <= min(C(2k,k)/2^k, (k/(2u))^k) and positive-term
     Taylor series for e^u and I_n(u) with geometric tail bounds.
   - Analytic closed-form Chebyshev-binomial tail on [80, inf) (order R = 10).
   - Sherman-Morrison gives exact rational entries of F_{a,b}(x; 1/5) (denominator 144),
     cross-checked against discrete Laplacian and 1-step NBW Green's recurrences.
4. Certified Taboo NBW Schur Complements via Uniform Inverse-Norm Theorem ||M_{AA}^{-1}||_inf < 2:
   Since M_{AA} is a principal submatrix of the transient stochastic NBW Green's operator
   (I - P_NBW)^{-1} at w = 1/5, first-return decomposition gives M_{AA}^{-1} = I - P_tilde_A
   where P_tilde_A >= 0 is strictly substochastic (row sums < 1), so M_{AA} is automatically
   invertible with ||M_{AA}^{-1}||_inf < 2 uniformly for every finite A subset Z^3.
   For every unique age-<=11 canonical taboo set A(s) (250,551 sets), untrusted float64 solves
   propose rational row vectors h_0 = H / Q, and exact 2-limb split-chunk int64 arithmetic
   certifies L(A, d_out) <= L_hi(A, d_out) via
       L(A, d_out) <= (M_{00})_{0,:} u_{d_out} - h_0^T v + 2 ||r^T - h_0^T M_{AA}||_1 ||v||_inf.
5. Certified Lower Bound via Holder Loop-Erasure Theorem (mu_3 >= LO):
   By last-exit loop erasure of NBWs at z in (0, 1/5),
       1 + 6z/(1-5z) <= C_0 + C' * sum_{n>=1} z^n sum_{|eta|=n} prod_{j=1}^{n-1} L_hi(s_j, d_{j+1}).
   Applying Holder's inequality with integer q = 12 (1/p + 1/q = 1) bounds the inner sum by
   c_n^{1-1/q} * (M_q^n 1)_0^{1/q}. Exact int64 Collatz-Wielandt verifies M_q v_q <= Lambda_q v_q
   for strictly positive v_q in Z_{>0}^N, forcing mu_3^{1-1/q} Lambda_q^{1/q} >= 5 as z -> 1/5^-,
   and exact Python integer arithmetic verifies LO_NUM^{q-1} * Lambda_q <= 5^q * LO_DEN^{q-1}.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from fractions import Fraction
import json
import math
import numpy as np

# Fixed-point scales
S_G = 10**20      # Pure-Python integer interval scale for G(y) and F(x)
S_F = 10**12      # int64 midpoint/radius scale for Schur complement certification
S_RATIO = S_G // S_F  # 10^8
Q_H = 10**9       # Integer denominator for untrusted Schur row vector h_0 = H / Q_H
LIMB_BITS = 20
LIMB_BASE = 1 << LIMB_BITS  # 2^20 = 1,048,576
S_W = 10**8       # int64 scale for L_hi^q and Lambda_q

# Automaton & Holder parameters
PT_L = 14
MAX_AGE_A = 11
HOLDER_Q = 12

# Claimed rigorous interval [LO, HI]
LO_NUM = 4635707
LO_DEN = 1000000
LO_STR = "4.635707"

HI_NUM = 4738631
HI_DEN = 1000000
HI_STR = "4.738631"

DIRS_TUP = (
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
)
DIRS_NP = np.array(DIRS_TUP, dtype=np.int8)

# Exact 3D simple cubic lattice SAW counts c_0 .. c_14 (OEIS A001412)
EXACT_C_3D = (
    1,
    6,
    30,
    150,
    726,
    3534,
    16926,
    81390,
    387966,
    1853886,
    8809878,
    41934150,
    198842742,
    943974510,
    4468911678,
)


# ---------------------------------------------------------------------------
# Part 1: Pure-integer fixed-point interval arithmetic & certified G(y)
# ---------------------------------------------------------------------------

def isqrt_floor(n: int) -> int:
    return math.isqrt(n)


def isqrt_ceil(n: int) -> int:
    r = math.isqrt(n)
    return r if r * r == n else r + 1


def iv_add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def iv_mul(a, b):
    p0 = a[0] * b[0]
    p1 = a[0] * b[1]
    p2 = a[1] * b[0]
    p3 = a[1] * b[1]
    return (min(p0, p1, p2, p3) // S_G, -((-max(p0, p1, p2, p3)) // S_G))


def iv_div_pos(a, b):
    assert b[0] > 0
    if a[0] >= 0:
        return ((a[0] * S_G) // b[1], -((-(a[1] * S_G)) // b[0]))
    if a[1] <= 0:
        return ((a[0] * S_G) // b[0], -((-(a[1] * S_G)) // b[1]))
    return ((a[0] * S_G) // b[0], -((-(a[1] * S_G)) // b[0]))


def iv_from_frac(f: Fraction):
    num = f.numerator * S_G
    den = f.denominator
    return (num // den, -((-num) // den))


def iv_sqrt(a):
    assert a[0] >= 0
    return (isqrt_floor(a[0] * S_G), isqrt_ceil(a[1] * S_G))


def cert_atan_inv(m: int):
    """Exact enclosure of atan(1/m) via alternating Taylor series (30 terms)."""
    s = Fraction(0)
    pow_m = m
    for k in range(30):
        term = Fraction(1, (2 * k + 1) * pow_m)
        s = s + term if (k % 2 == 0) else s - term
        pow_m *= m * m
    next_t = Fraction(1, 61 * pow_m)
    return (iv_from_frac(s)[0], iv_from_frac(s + next_t)[1])


def cert_pi():
    """Machin's identity: pi = 16*atan(1/5) - 4*atan(1/239)."""
    a5 = cert_atan_inv(5)
    a239 = cert_atan_inv(239)
    return (16 * a5[0] - 4 * a239[1], 16 * a5[1] - 4 * a239[0])


def eval_fn_all(u_num: int, u_den: int, max_n: int):
    """
    Certify f_n(u) = e^{-u} I_n(u) for n = 0..max_n at rational u = u_num / u_den >= 0,
    using positive-term Taylor series for e^u and I_n(u) with geometric tail bounds.
    """
    if u_num == 0:
        return [(S_G, S_G)] + [(0, 0)] * max_n

    e_lo = S_G
    e_hi = S_G
    t_lo = S_G
    t_hi = S_G
    j = 1
    while True:
        d = j * u_den
        t_lo = (t_lo * u_num) // d
        t_hi = -((-(t_hi * u_num)) // d)
        e_lo += t_lo
        e_hi += t_hi
        j += 1
        if 2 * u_num < j * u_den and t_hi <= 1:
            e_hi += t_hi
            break

    res = []
    b_lo, b_hi = S_G, S_G
    u2_den = 2 * u_den
    u2_sq_num = u_num * u_num
    u2_sq_den = 4 * u_den * u_den
    for n in range(max_n + 1):
        if n > 0:
            d = n * u2_den
            b_lo = (b_lo * u_num) // d
            b_hi = -((-(b_hi * u_num)) // d)
        s_lo, s_hi = b_lo, b_hi
        tk_lo, tk_hi = b_lo, b_hi
        k = 1
        while True:
            d = k * (n + k) * u2_sq_den
            tk_lo = (tk_lo * u2_sq_num) // d
            tk_hi = -((-(tk_hi * u2_sq_num)) // d)
            s_lo += tk_lo
            s_hi += tk_hi
            k += 1
            if 2 * u2_sq_num < k * (n + k) * u2_sq_den and tk_hi <= 1:
                s_hi += tk_hi
                break
        iv = iv_div_pos((s_lo, s_hi), (e_lo, e_hi))
        assert iv[0] >= 0
        res.append(iv)
    return res


def build_chebyshev_P(max_n: int):
    P = [[1], [1, -2]]
    for n in range(2, max_n + 1):
        prev = P[n - 1]
        prev2 = P[n - 2]
        cur = [0] * (n + 1)
        for k, c in enumerate(prev):
            cur[k] += 2 * c
            cur[k + 1] -= 4 * c
        for k, c in enumerate(prev2):
            cur[k] -= c
        P.append(cur)
    return P


def odd_double_fact(k: int) -> int:
    r = 1
    for i in range(1, 2 * k, 2):
        r *= i
    return r


def build_tail_polys(max_n: int, U: int, R: int = 10):
    """
    For u >= U >= 2R + 1, certify
        f_n(u) = (2*pi*u)^{-1/2} * (sum_{k=0}^{n+R-1} c_{n,k} u^{-k} + delta_n(u))
    with |delta_n(u)| <= err_n * u^{-R}.
    """
    assert U >= 2 * R + 1
    P = build_chebyshev_P(max_n)
    Q = [Fraction(math.comb(2 * r, r), 4**r) for r in range(R)]

    e_half_lo = Fraction(0)
    term = Fraction(1)
    for j in range(1, U + 30):
        e_half_lo += term
        term = term * Fraction(U, 2 * j)
    exp_neg_U2_hi = Fraction(1) / e_half_lo

    sqrt2pi_hi = Fraction(3)
    sqrtU_hi = Fraction(isqrt_ceil(U))
    uR_half_exp_hi = (Fraction(U) ** R) * sqrtU_hi * exp_neg_U2_hi
    binom_rem_coeff = (
        Fraction(4, 3)
        * Fraction(math.comb(2 * R, R), 4**R)
        * Fraction(odd_double_fact(R), 4**R)
    )

    polys = []
    for n in range(max_n + 1):
        deg = n + R - 1
        PQ = [Fraction(0)] * (deg + 1)
        for i, ci in enumerate(P[n]):
            for j, qj in enumerate(Q):
                PQ[i + j] += ci * qj
        c = [PQ[k] * Fraction(odd_double_fact(k), 4**k) for k in range(deg + 1)]
        err_c = Fraction(2, 3) * sqrt2pi_hi * uR_half_exp_hi
        b_sum = Fraction(0)
        for k, pk in enumerate(PQ):
            if pk == 0:
                continue
            inner = Fraction(0)
            for j in range(k + 1):
                inner += Fraction(
                    math.comb(k, j) * math.factorial(j),
                    (4 ** (k - j)) * ((2 * U) ** j),
                )
            b_sum += abs(pk) * inner
        err_b = b_sum * (Fraction(U) ** R) * exp_neg_U2_hi
        polys.append((c, binom_rem_coeff + err_b + err_c))
    return polys


def compute_C6_bound(u_min: int) -> Fraction:
    """
    Exact upper bound on |(f_a f_b f_c)^(6)(u)| for all u >= u_min >= 0.
    Uses f_n^(k)(u) = (1/pi) int_0^pi (-(1-cos t))^k e^{-u(1-cos t)} cos(nt) dt:
      - Global bound (all u >= 0): |f_n^(k)(u)| <= comb(2k, k) / 2^k.
      - Decay bound (u >= u_min > 0, k >= 1): since e^{y-1} >= y for y >= 0,
        t^k e^{-ut} <= (k / (e u))^k <= (k / (2 u_min))^k (using e > 2).
    """
    B = []
    for k in range(7):
        glob = Fraction(math.comb(2 * k, k), 2**k)
        if k >= 1 and u_min > 0:
            dec = Fraction(k, 2 * u_min) ** k
            B.append(min(glob, dec))
        else:
            B.append(glob)
    tot = Fraction(0)
    for i in range(7):
        for j in range(7 - i):
            l = 6 - i - j
            mult = math.factorial(6) // (
                math.factorial(i) * math.factorial(j) * math.factorial(l)
            )
            tot += mult * B[i] * B[j] * B[l]
    return tot


def cert_G_all(points, U1: int = 12, M1: int = 300, U2: int = 80, M2: int = 340, R: int = 10):
    """
    Certify G(x1, x2, x3) = 3 * int_0^inf f_{x1}(u) f_{x2}(u) f_{x3}(u) du
    for all sorted nonnegative integer triples in `points` using two-segment Boole's rule
    on [0, U1] and [U1, U2] plus analytic Chebyshev-binomial tail on [U2, inf).
    """
    max_n = max(max(p) for p in points)
    pi_iv = cert_pi()
    twopi_iv = (2 * pi_iv[0], 2 * pi_iv[1])
    twopi32_iv = iv_mul(twopi_iv, iv_sqrt(twopi_iv))
    sqrtU2_iv = iv_sqrt((U2 * S_G, U2 * S_G))
    denom_tail_iv = iv_mul(twopi32_iv, sqrtU2_iv)

    # 1. Analytic tail on [U2, inf)
    polys = build_tail_polys(max_n, U2, R=R)
    tail_iv = {}
    for p in points:
        c1, e1 = polys[p[0]]
        c2, e2 = polys[p[1]]
        c3, e3 = polys[p[2]]
        M_1 = sum(abs(v) / (Fraction(U2) ** k) for k, v in enumerate(c1))
        M_2 = sum(abs(v) / (Fraction(U2) ** k) for k, v in enumerate(c2))
        M_3 = sum(abs(v) / (Fraction(U2) ** k) for k, v in enumerate(c3))
        E1 = e1 / (Fraction(U2) ** R)
        E2 = e2 / (Fraction(U2) ** R)
        err_prod_coeff = (
            e1 * M_2 * M_3
            + (M_1 + E1) * e2 * M_3
            + (M_1 + E1) * (M_2 + E2) * e3
        )
        c12 = [Fraction(0)] * (len(c1) + len(c2) - 1)
        for i, a in enumerate(c1):
            for j, b in enumerate(c2):
                c12[i + j] += a * b
        c123 = [Fraction(0)] * (len(c12) + len(c3) - 1)
        for i, a in enumerate(c12):
            for j, b in enumerate(c3):
                c123[i + j] += a * b
        main_frac = Fraction(0)
        powU = Fraction(1)
        for m_idx, cm in enumerate(c123):
            main_frac += cm / (powU * Fraction(2 * m_idx + 1, 2))
            powU *= U2
        err_frac = err_prod_coeff / ((Fraction(U2) ** R) * Fraction(2 * R + 1, 2))
        fl = iv_from_frac(3 * (main_frac - err_frac))[0]
        fh = iv_from_frac(3 * (main_frac + err_frac))[1]
        tail_iv[p] = iv_div_pos((fl, fh), denom_tail_iv)

    # 2. Composite Boole's rule on [0, U1] (M1 panels, h1 = U1/(4*M1))
    #    and [U1, U2] (M2 panels, h2 = (U2-U1)/(4*M2)).
    #    Single-panel Boole error on [a, a+4h]: -(8/945) * h^7 * g^(6)(xi).
    #    Multiplying by factor 3 and M panels gives err <= (8*M/315) * h^7 * C6(u_min).
    def boole_segment(u_start: int, u_end: int, M_pan: int):
        span = u_end - u_start
        h = Fraction(span, 4 * M_pan)
        C6 = compute_C6_bound(u_start)
        err_hi = iv_from_frac(Fraction(8 * M_pan, 315) * (h**7) * C6)[1]
        w_iv = iv_from_frac(Fraction(2, 15) * h)  # 3 * (2h / 45) = 2h / 15
        nodes = 4 * M_pan + 1
        grid = [eval_fn_all(u_start * 4 * M_pan + i * span, 4 * M_pan, max_n) for i in range(nodes)]
        wts = [7 if (i == 0 or i == 4 * M_pan) else (14 if (i & 3) == 0 else (12 if (i & 3) == 2 else 32)) for i in range(nodes)]
        seg_out = {}
        for p in points:
            x1, x2, x3 = p
            acc_lo = 0
            acc_hi = 0
            for i in range(nodes):
                wt = wts[i]
                g = grid[i]
                a0, a1 = g[x1]
                b0, b1 = g[x2]
                c0, c1 = g[x3]
                ab0 = (a0 * b0) // S_G
                ab1 = -((-(a1 * b1)) // S_G)
                v0 = (ab0 * c0) // S_G
                v1 = -((-(ab1 * c1)) // S_G)
                acc_lo += wt * v0
                acc_hi += wt * v1
            fin = iv_mul(w_iv, (acc_lo, acc_hi))
            seg_out[p] = (fin[0] - err_hi, fin[1] + err_hi)
        return seg_out

    seg1 = boole_segment(0, U1, M1)
    seg2 = boole_segment(U1, U2, M2)
    out = {}
    for p in points:
        out[p] = iv_add(iv_add(seg1[p], seg2[p]), tail_iv[p])
    return out


def sym_key(x: int, y: int, z: int):
    a, b, c = abs(x), abs(y), abs(z)
    if a < b:
        a, b = b, a
    if b < c:
        b, c = c, b
    if a < b:
        a, b = b, a
    return (a, b, c)


def build_certified_F_tables(max_coord: int = 14):
    """
    Certify all required G(y) and assemble the NBW Green's function table F(dx, dy, dz)
    at w = 1/5 (exact rational formula with denominator 144) as:
      - F_flt: float64 midpoint table (untrusted oracle only)
      - F_hi, F_lo: 2-limb exact int64 representation of integer midpoint F_mid = F_hi*B + F_lo at scale S_F
      - F_rad: exact int64 conservative radius at scale S_F such that
            (F_mid - F_rad) / S_F <= F(dx, dy, dz) <= (F_mid + F_rad) / S_F.
    """
    # Collect all sorted triples (a >= b >= c >= 0) needed for |dx|,|dy|,|dz| <= max_coord
    # with shifts +-e_a, +-e_b in Sherman-Morrison formula -> |coord| <= max_coord + 2, L1 <= 2*max_coord + 2.
    # For PT L=14, every vertex has L1 <= 7, so differences have L1 <= 14, and shifted G arguments have L1 <= 16.
    G_keys = sorted(
        {
            (a, b, c)
            for a in range(max_coord + 3)
            for b in range(a + 1)
            for c in range(b + 1)
            if a + b + c <= max_coord + 2
        }
    )
    G_iv = cert_G_all(G_keys, U1=12, M1=300, U2=80, M2=340, R=10)

    # Self-check discrete Laplacian at (0,0,0) and (1,0,0):
    # G(0,0,0) - G(1,0,0) = 1;  6*G(1,0,0) - G(0,0,0) - G(2,0,0) - 4*G(1,1,0) = 0
    g0 = G_iv[(0, 0, 0)]
    g1 = G_iv[(1, 0, 0)]
    assert g0[0] - g1[1] <= S_G <= g0[1] - g1[0], "Laplacian check at 0 failed"
    g200 = G_iv[(2, 0, 0)]
    g110 = G_iv[(1, 1, 0)]
    assert (
        6 * g1[0] - g0[1] - g200[1] - 4 * g110[1]
        <= 0
        <= 6 * g1[1] - g0[0] - g200[0] - 4 * g110[0]
    ), "Laplacian check at (1,0,0) failed"

    OFF = max_coord
    SZ = 2 * OFF + 1
    F_flt = np.zeros((SZ, SZ, SZ, 6, 6), dtype=np.float64)
    F_mid = np.zeros((SZ, SZ, SZ, 6, 6), dtype=np.int64)
    F_rad = np.zeros((SZ, SZ, SZ, 6, 6), dtype=np.int64)

    # Also keep exact S_G intervals at 0 and +-e_c for 1-step NBW Green's equation self-check
    F_check_iv = {}
    for dx in range(-max_coord, max_coord + 1):
        adx = abs(dx)
        for dy in range(-max_coord, max_coord + 1):
            ady = abs(dy)
            if adx + ady > max_coord:
                continue
            rem = max_coord - adx - ady
            for dz in range(-rem, rem + 1):
                is_chk = (adx + ady + abs(dz)) <= 1
                if is_chk:
                    lo_chk = [[0] * 6 for _ in range(6)]
                    hi_chk = [[0] * 6 for _ in range(6)]
                ix, iy, iz = dx + OFF, dy + OFF, dz + OFF
                for a in range(6):
                    ax, ay, az = DIRS_TUP[a]
                    for b in range(6):
                        bx, by, bz = DIRS_TUP[b]
                        num_lo = 0
                        num_hi = 0
                        if a == b and dx == 0 and dy == 0 and dz == 0:
                            num_lo += 150 * S_G
                            num_hi += 150 * S_G
                        if a == (b ^ 1) and dx == bx and dy == by and dz == bz:
                            num_lo -= 30 * S_G
                            num_hi -= 30 * S_G
                        k1 = G_iv[sym_key(dx - bx, dy - by, dz - bz)]
                        k2 = G_iv[sym_key(dx, dy, dz)]
                        k3 = G_iv[sym_key(dx - bx + ax, dy - by + ay, dz - bz + az)]
                        k4 = G_iv[sym_key(dx + ax, dy + ay, dz + az)]
                        num_lo += 25 * k1[0] - 5 * k2[1] - 5 * k3[1] + k4[0]
                        num_hi += 25 * k1[1] - 5 * k2[0] - 5 * k3[0] + k4[1]
                        lo_S = num_lo // 144
                        hi_S = -((-num_hi) // 144)
                        if is_chk:
                            lo_chk[a][b] = lo_S
                            hi_chk[a][b] = hi_S
                        # Outward-rounded reduction to scale S_F = 10^12
                        lo_SF = lo_S // S_RATIO
                        hi_SF = -((-hi_S) // S_RATIO)
                        mid_SF = (lo_SF + hi_SF) // 2
                        rad_SF = hi_SF - mid_SF
                        assert mid_SF - rad_SF <= lo_SF and mid_SF + rad_SF >= hi_SF
                        F_mid[ix, iy, iz, a, b] = mid_SF
                        F_rad[ix, iy, iz, a, b] = rad_SF
                        F_flt[ix, iy, iz, a, b] = mid_SF / float(S_F)
                if is_chk:
                    F_check_iv[(dx, dy, dz)] = (lo_chk, hi_chk)

    # Self-check 1-step NBW Green's equation at x = (0,0,0):
    # 5 * F_{a,b}(0) - sum_{c != a^1} F_{c,b}(-e_c) = 5 * delta_{a,b}
    lo00, hi00 = F_check_iv[(0, 0, 0)]
    for a in range(6):
        for b in range(6):
            r_lo = 5 * lo00[a][b] - (5 * S_G if a == b else 0)
            r_hi = 5 * hi00[a][b] - (5 * S_G if a == b else 0)
            for c in range(6):
                if c == (a ^ 1):
                    continue
                loc, hic = F_check_iv[DIRS_TUP[c ^ 1]]
                r_lo -= hic[c][b]
                r_hi -= loc[c][b]
            assert r_lo <= 0 <= r_hi, f"NBW recurrence check failed at ({a},{b})"

    # Split F_mid into exact 2-limb int64 representation: F_mid = F_hi * LIMB_BASE + F_lo
    F_hi = F_mid // LIMB_BASE
    F_lo = F_mid - F_hi * LIMB_BASE
    assert np.array_equal(F_hi * LIMB_BASE + F_lo, F_mid)
    assert int(np.max(np.abs(F_hi))) < (1 << 22)
    assert int(np.min(F_lo)) >= 0 and int(np.max(F_lo)) < LIMB_BASE
    return F_flt, F_hi, F_lo, F_rad, OFF


# ---------------------------------------------------------------------------
# Part 2: Exact O_h-canonical Ponitz-Tittmann L = 14 automaton
# ---------------------------------------------------------------------------

def build_pt_automaton(L: int):
    """
    Build the complete O_h-canonical Ponitz-Tittmann finite-memory automaton of memory L.
    Surviving past vertices at step j are v_a = eta_{j-a} - eta_j (age a in 1..L-1) with
    a + ||v_a||_1 <= L. Since (L - a) - ||v_a||_1 changes by 0 or -2 as a increments by 1,
    surviving vertices always form a contiguous prefix of ages 1..m.
    """
    S = L - 1
    r_slot = np.arange(S, 0, -1, dtype=np.int8)

    def pack(X, Y, Z, act):
        codes = (
            ((X.astype(np.uint16) + 8) << 8)
            | ((Y.astype(np.uint16) + 8) << 4)
            | (Z.astype(np.uint16) + 8)
        )
        return np.where(act, codes, np.uint16(0))

    def unpack(codes):
        act = codes != 0
        X = np.where(act, ((codes >> 8) & 15).astype(np.int8) - 8, np.int8(0))
        Y = np.where(act, ((codes >> 4) & 15).astype(np.int8) - 8, np.int8(0))
        Z = np.where(act, (codes & 15).astype(np.int8) - 8, np.int8(0))
        return X, Y, Z, act

    def canon_batch(X, Y, Z, act, d):
        M = X.shape[0]
        ax0 = d >> 1
        sgn0 = np.int8(1 if (d & 1) == 0 else -1)
        if ax0 == 0:
            C0, C1, C2 = X * sgn0, Y, Z
        elif ax0 == 1:
            C0, C1, C2 = Y * sgn0, X, Z
        else:
            C0, C1, C2 = Z * sgn0, X, Y

        nz12 = act & ((C1 != 0) | (C2 != 0))
        has12 = np.any(nz12, axis=1)
        idx12 = np.argmax(nz12, axis=1)
        rows = np.arange(M)
        v1 = C1[rows, idx12]
        v2 = C2[rows, idx12]
        # Contiguous-prefix invariant: at first off-axis slot, exactly one of (v1, v2) is nonzero
        assert np.all((~has12) | (v1 == 0) | (v2 == 0))
        swap12 = has12 & (v1 == 0)
        N1 = np.where(swap12[:, None], C2, C1)
        N2 = np.where(swap12[:, None], C1, C2)
        nv1 = N1[rows, idx12]
        flip1 = has12 & (nv1 < 0)
        N1 = np.where(flip1[:, None], -N1, N1)

        nz2 = act & (N2 != 0)
        has2 = np.any(nz2, axis=1)
        idx2 = np.argmax(nz2, axis=1)
        nv2 = N2[rows, idx2]
        flip2 = has2 & (nv2 < 0)
        N2 = np.where(flip2[:, None], -N2, N2)
        return pack(C0, N1, N2, act)

    row_dtype = np.dtype((np.void, S * 2))
    init_code = np.zeros((1, S), dtype=np.uint16)
    sorted_keys = init_code.view(row_dtype).ravel().copy()
    sorted_ids = np.array([0], dtype=np.int32)
    frontier_codes = init_code.copy()
    state_chunks = [init_code.copy()]
    adj_chunks = []
    n_total = 1

    while frontier_codes.shape[0] > 0:
        M = frontier_codes.shape[0]
        X, Y, Z, act = unpack(frontier_codes)
        wave_adj = np.full((M, 6), -1, dtype=np.int32)
        cand_list = []
        cand_meta = []
        for d in range(6):
            dx, dy, dz = int(DIRS_NP[d, 0]), int(DIRS_NP[d, 1]), int(DIRS_NP[d, 2])
            valid = ~np.any(act & (X == dx) & (Y == dy) & (Z == dz), axis=1)
            if not np.any(valid):
                continue
            Xv, Yv, Zv, av = X[valid], Y[valid], Z[valid], act[valid]
            Mv = Xv.shape[0]
            nX = np.empty((Mv, S), dtype=np.int8)
            nY = np.empty((Mv, S), dtype=np.int8)
            nZ = np.empty((Mv, S), dtype=np.int8)
            nA = np.empty((Mv, S), dtype=np.bool_)
            nX[:, 0] = -dx
            nY[:, 0] = -dy
            nZ[:, 0] = -dz
            nA[:, 0] = True
            sx = Xv[:, :-1] - dx
            sy = Yv[:, :-1] - dy
            sz = Zv[:, :-1] - dz
            d1 = np.abs(sx) + np.abs(sy) + np.abs(sz)
            nA[:, 1:] = av[:, :-1] & (d1 <= r_slot[1:])
            nX[:, 1:] = np.where(nA[:, 1:], sx, np.int8(0))
            nY[:, 1:] = np.where(nA[:, 1:], sy, np.int8(0))
            nZ[:, 1:] = np.where(nA[:, 1:], sz, np.int8(0))
            cand_list.append(canon_batch(nX, nY, nZ, nA, d))
            cand_meta.append((d, valid))

        all_cand = np.concatenate(cand_list, axis=0)
        cand_keys = all_cand.view(row_dtype).ravel()
        pos = np.searchsorted(sorted_keys, cand_keys)
        in_b = pos < sorted_keys.shape[0]
        exists = np.zeros(cand_keys.shape[0], dtype=np.bool_)
        exists[in_b] = sorted_keys[pos[in_b]] == cand_keys[in_b]
        cand_ids = np.empty(cand_keys.shape[0], dtype=np.int32)
        cand_ids[exists] = sorted_ids[pos[exists]]

        new_mask = ~exists
        if np.any(new_mask):
            uniq_new, inv_idx = np.unique(cand_keys[new_mask], return_inverse=True)
            n_new = uniq_new.shape[0]
            new_ids = np.arange(n_total, n_total + n_new, dtype=np.int32)
            cand_ids[new_mask] = new_ids[inv_idx]
            n_total += n_new
            merged_keys = np.concatenate([sorted_keys, uniq_new])
            merged_ids = np.concatenate([sorted_ids, new_ids])
            order = np.argsort(merged_keys)
            sorted_keys = merged_keys[order]
            sorted_ids = merged_ids[order]
            next_frontier = uniq_new.view(np.uint16).reshape(n_new, S)
            state_chunks.append(next_frontier.copy())
        else:
            next_frontier = np.empty((0, S), dtype=np.uint16)

        off = 0
        for d, valid in cand_meta:
            cnt = int(np.sum(valid))
            wave_adj[valid, d] = cand_ids[off : off + cnt]
            off += cnt
        adj_chunks.append(wave_adj)
        frontier_codes = next_frontier

    codes = np.concatenate(state_chunks, axis=0)
    adj = np.concatenate(adj_chunks, axis=0)
    return codes, adj


def verify_automaton_invariants(codes: np.ndarray, adj: np.ndarray):
    """
    Verify key structural invariants of the Ponitz-Tittmann L = 14 automaton:
    1. Root state 0 is empty and has degree 6 (all leading to state 1).
    2. Every non-root state u >= 1 has slot 0 equal to (-1, 0, 0) (so incoming dir is +x = 0).
    3. Exact walk counts (M_0^n 1)_0 match OEIS A001412 c_0..c_14 exactly.
    """
    N = codes.shape[0]
    assert N == 759774, f"Unexpected PT L=14 state count: {N}"
    assert np.all(codes[0] == 0)
    assert np.all(adj[0] == 1)

    # Packed code for (-1, 0, 0) is ((-1+8)<<8) | (8<<4) | 8 = (7<<8) | (8<<4) | 8 = 0x788
    code_neg_x = np.uint16((7 << 8) | (8 << 4) | 8)
    assert np.all(codes[1:, 0] == code_neg_x), "Slot 0 is not (-1, 0, 0) for all non-root states"

    # Exact small-n walk count check: (M_0^n 1)_0 == c_n for n = 0..14
    valid_mask = adj >= 0
    adj_safe = np.where(valid_mask, adj, 0)
    cnt = np.ones(N, dtype=np.int64)
    assert int(cnt[0]) == EXACT_C_3D[0]
    for n in range(1, PT_L + 1):
        cnt = np.sum(np.where(valid_mask, cnt[adj_safe], np.int64(0)), axis=1)
        assert int(cnt[0]) == EXACT_C_3D[n], f"c_{n} mismatch: {cnt[0]} != {EXACT_C_3D[n]}"


# ---------------------------------------------------------------------------
# Part 3: Certified Upper Bound via exact int64 Collatz-Wielandt
# ---------------------------------------------------------------------------

def certify_upper_bound(adj: np.ndarray):
    N = adj.shape[0]
    valid_mask = adj >= 0
    adj_safe = np.where(valid_mask, adj, 0)

    # Untrusted float64 power iteration to propose positive eigenvector v
    v = np.ones(N, dtype=np.float64)
    for _ in range(50):
        nv = np.sum(np.where(valid_mask, v[adj_safe], 0.0), axis=1)
        mx = float(np.max(nv))
        v = np.maximum(nv / mx, 1e-30)

    # Quantize to strictly positive int64 vector and certify exact inequality:
    # HI_DEN * (M_0 v_int)_u <= HI_NUM * v_int[u]  for ALL u in {0, ..., N-1}.
    v_scale = 10**9
    v_int = np.maximum(np.int64(1), np.rint(v * v_scale).astype(np.int64))
    max_v = int(np.max(v_int))
    assert int(np.min(v_int)) >= 1
    assert 6 * max_v * HI_DEN < (1 << 62), "int64 overflow guard (UB LHS)"
    assert max_v * HI_NUM < (1 << 62), "int64 overflow guard (UB RHS)"

    nv_int = np.sum(np.where(valid_mask, v_int[adj_safe], np.int64(0)), axis=1)
    assert np.all(HI_DEN * nv_int <= HI_NUM * v_int), "UB Collatz-Wielandt check failed"
    return v


# ---------------------------------------------------------------------------
# Part 4: Certified Schur Complements (||M_{AA}^{-1}||_inf < 2) & Holder LB
# ---------------------------------------------------------------------------

def cmul_ceil_int64(a: np.ndarray, b: np.ndarray, scale: int) -> np.ndarray:
    """Exact overflow-guarded ceiling multiplication ceil((a * b) / scale) in int64."""
    assert int(np.min(a)) >= 0 and int(np.min(b)) >= 0
    max_a = int(np.max(a))
    max_b = int(np.max(b))
    assert max_a * max_b + scale < (1 << 62), f"int64 overflow in cmul: {max_a} * {max_b}"
    return (a * b + (scale - 1)) // scale


def certify_lower_bound(
    codes: np.ndarray,
    adj: np.ndarray,
    v_init: np.ndarray,
    F_flt,
    F_hi,
    F_lo,
    F_rad,
    OFF: int,
):
    N = codes.shape[0]
    # Extract age <= MAX_AGE_A prefix (already O_h-canonicalized with slot 0 = (-1, 0, 0))
    prefix = np.ascontiguousarray(codes[:, :MAX_AGE_A])
    row_dt = np.dtype((np.void, MAX_AGE_A * 2))
    uniq_raw, state_A = np.unique(prefix.view(row_dt).ravel(), return_inverse=True)
    NA = uniq_raw.shape[0]
    uniq_codes = uniq_raw.view(np.uint16).reshape(NA, MAX_AGE_A)

    # Confirm root state 0 maps to empty prefix (k == 0)
    assert np.all(uniq_codes[state_A[0]] == 0)

    FLIP = np.array([1, 0, 3, 2, 5, 4], dtype=np.int64)

    # Upper bound on (M_{00})_{0,:} u_{d_out} at scale S_F
    F0_row_mid = F_hi[OFF, OFF, OFF, 0, :] * LIMB_BASE + F_lo[OFF, OFF, OFF, 0, :]
    F0_row_rad = F_rad[OFF, OFF, OFF, 0, :]
    F0_row_hi = F0_row_mid + F0_row_rad
    s0_hi = np.sum(F0_row_hi) - F0_row_hi[FLIP]  # shape (6,) at scale S_F

    act = uniq_codes != 0
    ks = np.sum(act, axis=1)
    # Initialize L_hi at scale S_F: empty taboo set (state 0) gets edge weight 1.0 (= S_F)
    A_L_hi_SF = np.full((NA, 6), S_F, dtype=np.int64)

    CHUNK = 1024
    for k in range(1, MAX_AGE_A + 1):
        idxs = np.nonzero(ks == k)[0]
        if idxs.shape[0] == 0:
            continue
        c_sub = uniq_codes[idxs, :k]
        # Contiguous-prefix property guarantees all k slots 0..k-1 are active & distinct & nonzero
        assert np.all(c_sub != 0)
        code_zero = np.uint16((8 << 8) | (8 << 4) | 8)
        assert np.all(c_sub != code_zero), "Origin (0,0,0) found in taboo set A"
        X = ((c_sub >> 8) & 15).astype(np.int32) - 8
        Y = ((c_sub >> 4) & 15).astype(np.int32) - 8
        Z = (c_sub & 15).astype(np.int32) - 8

        n_k = idxs.shape[0]
        for st in range(0, n_k, CHUNK):
            en = min(st + CHUNK, n_k)
            bs = en - st
            xk, yk, zk = X[st:en], Y[st:en], Z[st:en]

            # Pairwise differences: dx[n, i, j] = x[n, j] - x[n, i] + OFF
            dx = xk[:, None, :] - xk[:, :, None] + OFF
            dy = yk[:, None, :] - yk[:, :, None] + OFF
            dz = zk[:, None, :] - zk[:, :, None] + OFF
            # Verify all vertices within each taboo set are pairwise distinct (i != j => diff != 0)
            same_pt = (dx == OFF) & (dy == OFF) & (dz == OFF)
            assert int(np.sum(same_pt)) == bs * k, "Duplicate vertex in taboo set A"

            # 1. Untrusted float64 batched linear solve for h_0^T M_{AA} = r^T
            M_flt = F_flt[dx, dy, dz].transpose(0, 1, 3, 2, 4).reshape(bs, 6 * k, 6 * k)
            r_flt = F_flt[xk + OFF, yk + OFF, zk + OFF, 0, :].reshape(bs, 6 * k)
            h0_flt = np.linalg.solve(M_flt.transpose(0, 2, 1), r_flt[:, :, None])[:, :, 0]
            H = np.rint(h0_flt * Q_H).astype(np.int64)  # (bs, 6*k)

            # 2. 100% zero-float-trust exact 2-limb int64 certification using ||M_{AA}^{-1}||_inf < 2
            absH = np.abs(H)
            max_absH = int(np.max(absH))
            assert max_absH < (1 << 31), f"H overflow guard: {max_absH}"

            M_hi = F_hi[dx, dy, dz].transpose(0, 1, 3, 2, 4).reshape(bs, 6 * k, 6 * k)
            M_lo = F_lo[dx, dy, dz].transpose(0, 1, 3, 2, 4).reshape(bs, 6 * k, 6 * k)
            M_rd = F_rad[dx, dy, dz].transpose(0, 1, 3, 2, 4).reshape(bs, 6 * k, 6 * k)

            r_hi = F_hi[xk + OFF, yk + OFF, zk + OFF, 0, :].reshape(bs, 6 * k)
            r_lo = F_lo[xk + OFF, yk + OFF, zk + OFF, 0, :].reshape(bs, 6 * k)
            r_rd = F_rad[xk + OFF, yk + OFF, zk + OFF, 0, :].reshape(bs, 6 * k)

            # Exact overflow guard for matvec: (6*k) * max_absH * 2^22 < 2^62
            assert 6 * k * max_absH * (1 << 22) < (1 << 62)

            p_hi = (H[:, None, :] @ M_hi)[:, 0, :]
            p_lo = (H[:, None, :] @ M_lo)[:, 0, :]
            diff_lo = Q_H * r_lo - p_lo
            carry = diff_lo // LIMB_BASE
            rem_lo = diff_lo - carry * LIMB_BASE
            diff_hi = Q_H * r_hi - p_hi + carry
            assert int(np.max(np.abs(diff_hi))) < (1 << 40), "Residual limb overflow guard"
            # Exact integer value of Q_H * r_mid - H^T M_mid (at scale Q_H * S_F)
            res_mid = diff_hi * LIMB_BASE + rem_lo

            res_rad = Q_H * r_rd + (absH[:, None, :] @ M_rd)[:, 0, :]
            delta_l1 = np.sum(np.abs(res_mid) + res_rad, axis=1)  # (bs,) at scale Q_H * S_F

            # Build V = M_{A0} u_mat: V[..., d_out] = sum_b M_{A0}[..., b] - M_{A0}[..., d_out^1]
            mx = -xk + OFF
            my = -yk + OFF
            mz = -zk + OFF
            fh = F_hi[mx, my, mz]
            fl = F_lo[mx, my, mz]
            fr = F_rad[mx, my, mz]
            V_hi = (np.sum(fh, axis=-1, keepdims=True) - fh[..., FLIP]).reshape(bs, 6 * k, 6)
            V_lo = (np.sum(fl, axis=-1, keepdims=True) - fl[..., FLIP]).reshape(bs, 6 * k, 6)
            V_rd = (np.sum(fr, axis=-1, keepdims=True) - fr[..., FLIP]).reshape(bs, 6 * k, 6)

            V_abs_hi = np.abs(V_hi * LIMB_BASE + V_lo) + V_rd  # at scale S_F
            v_inf = np.max(V_abs_hi, axis=1)  # (bs, 6) at scale S_F

            # Exact split-limb dot product H^T V_mid (at scale Q_H * S_F), floored to scale S_F
            # Guard: 6 * k * max_absH * (6 * 2^22) < 2^62
            assert 6 * k * max_absH * (6 << 22) < (1 << 62)
            hv_hi = (H[:, None, :] @ V_hi)[:, 0, :]
            hv_lo = (H[:, None, :] @ V_lo)[:, 0, :]
            q1 = hv_hi // Q_H
            r1 = hv_hi - q1 * Q_H
            hv_rem = r1 * LIMB_BASE + hv_lo
            hv_floor_SF = q1 * LIMB_BASE + (hv_rem // Q_H)

            hv_rad_num = (absH[:, None, :] @ V_rd)[:, 0, :]
            hv_rad_ceil_SF = (hv_rad_num + (Q_H - 1)) // Q_H

            # Rigorous upper bound on 2 * (delta_l1 / (Q_H * S_F)) * (v_inf / S_F) at scale S_F
            delta_SF = (delta_l1 + (Q_H - 1)) // Q_H
            v_inf_6 = (v_inf + (10**6 - 1)) // 10**6
            assert int(np.max(delta_SF)) * int(np.max(v_inf_6)) * 2 + 10**6 < (1 << 62)
            err_SF = (2 * delta_SF[:, None] * v_inf_6 + (10**6 - 1)) // 10**6

            L_hi_SF = s0_hi[None, :] - hv_floor_SF + hv_rad_ceil_SF + err_SF
            assert int(np.min(L_hi_SF)) > 0, "Non-positive L_hi_SF detected"
            A_L_hi_SF[idxs[st:en]] = L_hi_SF

            # Independent Python arbitrary-precision int spot-check on first element of each k
            if st == 0:
                H0 = [int(z) for z in H[0]]
                M0 = [[int(M_hi[0, i, j]) * LIMB_BASE + int(M_lo[0, i, j]) for j in range(6 * k)] for i in range(6 * k)]
                R0 = [[int(M_rd[0, i, j]) for j in range(6 * k)] for i in range(6 * k)]
                r0_m = [int(r_hi[0, j]) * LIMB_BASE + int(r_lo[0, j]) for j in range(6 * k)]
                r0_r = [int(r_rd[0, j]) for j in range(6 * k)]
                d_l1_py = 0
                for j in range(6 * k):
                    dot = sum(H0[i] * M0[i][j] for i in range(6 * k))
                    rad = Q_H * r0_r[j] + sum(abs(H0[i]) * R0[i][j] for i in range(6 * k))
                    d_l1_py += abs(Q_H * r0_m[j] - dot) + rad
                assert d_l1_py == int(delta_l1[0]), f"2-limb delta_l1 mismatch at k={k}"
                for d_out in range(6):
                    v_col = [int(V_hi[0, i, d_out]) * LIMB_BASE + int(V_lo[0, i, d_out]) for i in range(6 * k)]
                    v_rad = [int(V_rd[0, i, d_out]) for i in range(6 * k)]
                    hv_exact = sum(H0[i] * v_col[i] for i in range(6 * k))
                    assert hv_exact // Q_H == int(hv_floor_SF[0, d_out]), f"2-limb hv mismatch at k={k}"
                    hv_r = sum(abs(H0[i]) * v_rad[i] for i in range(6 * k))
                    v_inf_py = max(abs(v_col[i]) + v_rad[i] for i in range(6 * k))
                    # Exact rational bound (no 10^6 coarsening) must be <= vectorized L_hi_SF
                    exact_err = (2 * d_l1_py * v_inf_py + Q_H * S_F - 1) // (Q_H * S_F)
                    exact_L_hi = int(s0_hi[d_out]) - (hv_exact // Q_H) + ((hv_r + Q_H - 1) // Q_H) + exact_err
                    assert exact_L_hi <= int(L_hi_SF[0, d_out]), f"Vectorized bound not conservative at k={k}"

    # Compute exact int64 upper bound W_hi(A, d) >= ceil(S_W * (L_hi_SF / S_F)^q) for q = 12
    step_div = S_F // S_W  # 10^4
    x1 = (A_L_hi_SF + (step_div - 1)) // step_div  # at scale S_W = 10^8
    assert HOLDER_Q == 12
    x2 = cmul_ceil_int64(x1, x1, S_W)
    x4 = cmul_ceil_int64(x2, x2, S_W)
    x8 = cmul_ceil_int64(x4, x4, S_W)
    W_hi_int = cmul_ceil_int64(x8, x4, S_W)  # shape (NA, 6) at scale S_W

    # Untrusted float64 power iteration on M_q (warm-started from v_init)
    valid_mask = adj >= 0
    adj_safe = np.where(valid_mask, adj, 0)
    W_edge_flt = np.where(valid_mask, W_hi_int[state_A] / float(S_W), 0.0)
    v = v_init.copy()
    for _ in range(70):
        nv = np.sum(W_edge_flt * v[adj_safe], axis=1)
        mx = float(np.max(nv))
        v = np.maximum(nv / mx, 1e-30)
    del W_edge_flt

    # Quantize to strictly positive int64 eigenvector v_q in [1, 10^8]
    v_scale = 10**8
    v_q = np.maximum(np.int64(1), np.rint(v * v_scale).astype(np.int64))
    max_vq = int(np.max(v_q))
    max_W = int(np.max(W_hi_int))
    assert int(np.min(v_q)) >= 1
    assert 6 * max_W * max_vq < (1 << 62), "int64 overflow guard (M_q v_q)"

    # Exact int64 matrix-vector product (M_q v_q)_u (at scale S_W)
    nv_q = np.zeros(N, dtype=np.int64)
    for d in range(6):
        m_d = valid_mask[:, d]
        w_d = W_hi_int[state_A[m_d], d]
        nv_q[m_d] += w_d * v_q[adj[m_d, d]]

    # Exact ceiling of max_u (nv_q[u] / v_q[u]) at scale S_W -> Lambda_q = lam_int / S_W
    # Compute exact ceil(nv_q / v_q) via integer division, then verify nv_q <= lam_int * v_q!
    lam_int = int(np.max((nv_q + v_q - 1) // v_q))
    assert lam_int * max_vq < (1 << 62), "int64 overflow guard (lam_int * v_q)"
    assert np.all(nv_q <= lam_int * v_q), "M_q Collatz-Wielandt check failed"

    # Final exact arbitrary-precision Python integer Holder inequality check:
    # mu_3^{q-1} * (lam_int / S_W) >= 5^q  and  LO_NUM^{q-1} * lam_int <= 5^q * LO_DEN^{q-1} * S_W
    # ==>  mu_3 >= LO_NUM / LO_DEN.
    lhs = (LO_NUM ** (HOLDER_Q - 1)) * lam_int
    rhs = (5**HOLDER_Q) * (LO_DEN ** (HOLDER_Q - 1)) * S_W
    assert lhs <= rhs, f"Final Holder LB check failed: lhs={lhs} > rhs={rhs}"


def main():
    F_flt, F_hi, F_lo, F_rad, OFF = build_certified_F_tables(max_coord=PT_L)
    codes, adj = build_pt_automaton(PT_L)
    verify_automaton_invariants(codes, adj)
    v_ub = certify_upper_bound(adj)
    certify_lower_bound(codes, adj, v_ub, F_flt, F_hi, F_lo, F_rad, OFF)
    print(json.dumps({"interval": [LO_STR, HI_STR]}))


if __name__ == "__main__":
    main()
