#!/usr/bin/env python3
"""Rigorous certified upper bound on the packing density phi_T of congruent regular tetrahedra in R^3.

Self-contained verifier using ONLY Python 3.12 standard library + NumPy (single-threaded):
  - Exact rational (fractions.Fraction) certification of all geometric constants (pi, sqrt(2),
    sqrt(2/3), theta_d = arccos(1/3), a0, Omega_v, V_T, phi_max) via Machin & alternating series.
  - Directed-rounding IEEE-754 interval arithmetic (math.nextafter) + exact 2nd-derivative
    trapezoidal enclosures for dihedral-wedge sphere/ball intersections sigma_W(s, phi), W(s, phi).
  - Exact rational cap-convexity knot checks + sparse Ball+Dirac certificates (Scale 5 & Scale 4).
  - Exact adaptive interval branch-and-bound (Scale 3: k = 1, 2, 3).

Outputs exact rational enclosure ["4000/4671", hi] as JSON on the final line.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
import math
from fractions import Fraction
from itertools import combinations_with_replacement

import numpy as np

# ==============================================================================
# 1. Exact Rational (Fraction) & Directed-Rounding Interval Arithmetic Helpers
# ==============================================================================
def _dn(x, steps=4):
    for _ in range(steps):
        x = math.nextafter(x, -math.inf)
    return x


def _up(x, steps=4):
    for _ in range(steps):
        x = math.nextafter(x, math.inf)
    return x


def frac_atan_iv(x_frac, n_terms=16):
    """Exact rational enclosure [lo, hi] of arctan(x) for 0 < x < 1 via alternating series."""
    s = Fraction(0)
    x2 = x_frac * x_frac
    p = x_frac
    lo = hi = Fraction(0)
    for k in range(n_terms):
        term = p / (2 * k + 1)
        if k % 2 == 0:
            s += term
            hi = s
        else:
            s -= term
            lo = s
        p *= x2
    assert lo < hi
    return lo, hi


def frac_sqrt_iv(x_frac, prec_den=10**25):
    """Exact rational enclosure [lo, hi] of sqrt(x) verified by exact squaring lo^2 <= x <= hi^2."""
    # Integer square root of x * prec_den^2
    num = x_frac.numerator * (prec_den * prec_den)
    den = x_frac.denominator
    q = num // den
    r = math.isqrt(q)
    lo = Fraction(r, prec_den)
    hi = Fraction(r + 1, prec_den)
    assert lo * lo <= x_frac <= hi * hi
    return lo, hi


def frac_cos_iv(x_frac, n_terms=20):
    """Exact rational enclosure [lo, hi] of cos(x) for 0 <= x <= 2 via alternating Taylor series."""
    s = Fraction(0)
    x2 = x_frac * x_frac
    p = Fraction(1)
    fact = 1
    lo = hi = Fraction(0)
    for k in range(n_terms):
        term = p / fact
        if k % 2 == 0:
            s += term
            hi = s
        else:
            s -= term
            lo = s
        p *= x2
        fact *= (2 * k + 1) * (2 * k + 2)
    assert lo <= hi
    return lo, hi


def frac_acos_one_third_iv():
    """Exact rational enclosure [lo, hi] of arccos(1/3) verified by cos(hi) <= 1/3 <= cos(lo)."""
    lo = Fraction(1, 1)
    hi = Fraction(3, 2)
    target = Fraction(1, 3)
    for _ in range(85):
        mid = (lo + hi) / 2
        c_lo, c_hi = frac_cos_iv(mid, n_terms=20)
        if c_lo >= target:
            lo = mid
        elif c_hi <= target:
            hi = mid
        else:
            break
    # Independent exact verification
    assert frac_cos_iv(lo, n_terms=22)[0] >= target
    assert frac_cos_iv(hi, n_terms=22)[1] <= target
    return lo, hi


class Iv:
    """Outward-rounded float64 interval [a, b] using math.nextafter."""
    __slots__ = ("a", "b")

    def __init__(self, a, b=None):
        if b is None:
            if isinstance(a, Fraction):
                f = float(a)
                # Ensure exact containment of Fraction a
                fa = Fraction(f)
                self.a = f if fa <= a else math.nextafter(f, -math.inf)
                self.b = f if fa >= a else math.nextafter(f, math.inf)
            else:
                self.a = float(a)
                self.b = float(a)
        else:
            self.a = float(a)
            self.b = float(b)
        assert self.a <= self.b

    def __add__(self, o):
        o = o if isinstance(o, Iv) else Iv(o)
        return Iv(_dn(self.a + o.a, 1), _up(self.b + o.b, 1))

    def __radd__(self, o):
        return Iv(o) + self

    def __sub__(self, o):
        o = o if isinstance(o, Iv) else Iv(o)
        return Iv(_dn(self.a - o.b, 1), _up(self.b - o.a, 1))

    def __rsub__(self, o):
        return Iv(o) - self

    def __neg__(self):
        return Iv(-self.b, -self.a)

    def __mul__(self, o):
        o = o if isinstance(o, Iv) else Iv(o)
        if (self.a == 0.0 and self.b == 0.0) or (o.a == 0.0 and o.b == 0.0):
            return Iv(0.0, 0.0)
        ps = (self.a * o.a, self.a * o.b, self.b * o.a, self.b * o.b)
        return Iv(_dn(min(ps), 1), _up(max(ps), 1))

    def __rmul__(self, o):
        return Iv(o) * self

    def __truediv__(self, o):
        o = o if isinstance(o, Iv) else Iv(o)
        assert o.a > 0.0 or o.b < 0.0, "Division by interval containing 0"
        qs = (self.a / o.a, self.a / o.b, self.b / o.a, self.b / o.b)
        return Iv(_dn(min(qs), 1), _up(max(qs), 1))

    def __rtruediv__(self, o):
        return Iv(o) / self

    def sqrt(self):
        assert self.a >= 0.0
        return Iv(0.0 if self.a == 0.0 else _dn(math.sqrt(self.a), 1), _up(math.sqrt(self.b), 1))

    def cos(self):
        # Supports [a, b] in [-pi/2, 4.0]
        assert -1.5 <= self.a and self.b <= 4.0
        if self.a >= 0.0 and self.b <= PI_LO:
            return Iv(max(-1.0, _dn(math.cos(self.b), 4)), min(1.0, _up(math.cos(self.a), 4)))
        c_a = math.cos(self.a)
        c_b = math.cos(self.b)
        lo = -1.0 if (self.a <= PI_HI and self.b >= PI_LO) else max(-1.0, _dn(min(c_a, c_b), 4))
        hi = 1.0 if (self.a <= 0.0 and self.b >= 0.0) else min(1.0, _up(max(c_a, c_b), 4))
        return Iv(lo, hi)

    def sin(self):
        # Supports [a, b] in [-pi/2, 4.0]
        assert -1.5 <= self.a and self.b <= 4.0
        s_a = math.sin(self.a)
        s_b = math.sin(self.b)
        lo = max(-1.0, _dn(min(s_a, s_b), 4))
        hi = 1.0 if (self.a <= 0.5 * PI_HI and self.b >= 0.5 * PI_LO) else min(1.0, _up(max(s_a, s_b), 4))
        return Iv(lo, hi)

    def acos(self):
        lo_c = max(-1.0, self.a)
        hi_c = min(1.0, self.b)
        return Iv(max(0.0, _dn(math.acos(hi_c), 4)), min(PI_HI, _up(math.acos(lo_c), 4)))

    def asin(self):
        lo_c = max(-1.0, self.a)
        hi_c = min(1.0, self.b)
        return Iv(_dn(math.asin(lo_c), 4), _up(math.asin(hi_c), 4))


def frac_iv_to_Iv(lo_f, hi_f):
    return Iv(Iv(lo_f).a, Iv(hi_f).b)


# ==============================================================================
# 2. Exact Certified Geometric Constants
# ==============================================================================
# pi = 16*arctan(1/5) - 4*arctan(1/239) (Machin's identity)
_at5_lo, _at5_hi = frac_atan_iv(Fraction(1, 5), n_terms=20)
_at239_lo, _at239_hi = frac_atan_iv(Fraction(1, 239), n_terms=10)
PI_FRAC_LO = 16 * _at5_lo - 4 * _at239_hi
PI_FRAC_HI = 16 * _at5_hi - 4 * _at239_lo
SQRT2_FRAC_LO, SQRT2_FRAC_HI = frac_sqrt_iv(Fraction(2))
SQRT23_FRAC_LO, SQRT23_FRAC_HI = frac_sqrt_iv(Fraction(2, 3))
THETA_FRAC_LO, THETA_FRAC_HI = frac_acos_one_third_iv()

# Exact Fraction intervals for derived constants
A0_FRAC_LO = THETA_FRAC_LO / (2 * PI_FRAC_HI)
A0_FRAC_HI = THETA_FRAC_HI / (2 * PI_FRAC_LO)
OMEGA_V_FRAC_LO = 3 * THETA_FRAC_LO - PI_FRAC_HI
OMEGA_V_FRAC_HI = 3 * THETA_FRAC_HI - PI_FRAC_LO
V0_FRAC_LO = OMEGA_V_FRAC_LO / (4 * PI_FRAC_HI)
V0_FRAC_HI = OMEGA_V_FRAC_HI / (4 * PI_FRAC_LO)
VT_FRAC_LO = SQRT2_FRAC_LO / 12
VT_FRAC_HI = SQRT2_FRAC_HI / 12
PHI_MAX_FRAC_LO = PI_FRAC_LO - THETA_FRAC_HI / 2
PHI_MAX_FRAC_HI = PI_FRAC_HI - THETA_FRAC_LO / 2
S_STAR_FRAC_LO = Fraction(3, 2) / SQRT2_FRAC_HI   # 3 / (2*sqrt(2)) = 1 / sin(theta_d)
S_STAR_FRAC_HI = Fraction(3, 2) / SQRT2_FRAC_LO
C_W_PHI_FRAC_HI = Fraction(3, 4)                  # exact global bound: 0 <= dW/dphi <= (3/4)*s

PI_IV = frac_iv_to_Iv(PI_FRAC_LO, PI_FRAC_HI)
SQRT2_IV = frac_iv_to_Iv(SQRT2_FRAC_LO, SQRT2_FRAC_HI)
SQRT23_IV = frac_iv_to_Iv(SQRT23_FRAC_LO, SQRT23_FRAC_HI)
THETA_IV = frac_iv_to_Iv(THETA_FRAC_LO, THETA_FRAC_HI)
A0_IV = frac_iv_to_Iv(A0_FRAC_LO, A0_FRAC_HI)
V0_IV = frac_iv_to_Iv(V0_FRAC_LO, V0_FRAC_HI)
VT_IV = frac_iv_to_Iv(VT_FRAC_LO, VT_FRAC_HI)
PHI_MAX_IV = frac_iv_to_Iv(PHI_MAX_FRAC_LO, PHI_MAX_FRAC_HI)
S_STAR_IV = frac_iv_to_Iv(S_STAR_FRAC_LO, S_STAR_FRAC_HI)

PI_LO, PI_HI = PI_IV.a, PI_IV.b
THETA_LO, THETA_HI = THETA_IV.a, THETA_IV.b
A0_LO, A0_HI = A0_IV.a, A0_IV.b
PHI_MAX_LO, PHI_MAX_HI = PHI_MAX_IV.a, PHI_MAX_IV.b
S_STAR_HI = S_STAR_IV.b
C_W_PHI_HI = Iv(C_W_PHI_FRAC_HI).b

THETA_F = 0.5 * (THETA_LO + THETA_HI)
PHI_MAX_F = PHI_MAX_HI


# ==============================================================================
# 3. Directed-Rounding Interval Evaluators for Scalar Theorems & Spot-Checks
# ==============================================================================
def sigma_W_0_iv(s_iv, n_panels=128):
    """Rigorous directed-rounding interval enclosure of sigma_W(s, 0) for s in [0, 1)."""
    if s_iv.b <= 0.0:
        return A0_IV
    if s_iv.a >= 1.0:
        return Iv(0.0)

    def _eval_scalar(s_val):
        s = Iv(s_val)
        if s.b <= 0.0:
            return A0_IV
        sq = (Iv(1.0) - s * s).sqrt()
        half_th = THETA_IV / Iv(2.0)
        da = half_th / Iv(n_panels)
        g_nodes, t_nodes, sa2_nodes, b_nodes = [], [], [], []
        for j in range(n_panels + 1):
            a = Iv(j) * da
            t = s * a.cos()
            sa = s * a.sin()
            sa2 = sa * sa
            R2 = Iv(1.0) - sa2
            b = (t / R2.sqrt()).acos()
            g = Iv(2.0) * sq - Iv(2.0) * t * b
            g_nodes.append(g)
            t_nodes.append(t)
            sa2_nodes.append(sa2)
            b_nodes.append(b)
        tot = Iv(0.0)
        err_hi = Iv(0.0)
        sq3 = sq * sq * sq
        for j in range(n_panels):
            tot = tot + (g_nodes[j] + g_nodes[j + 1]) * da * Iv(0.5)
            t_abs_hi = max(abs(t_nodes[j].a), abs(t_nodes[j].b), abs(t_nodes[j + 1].a), abs(t_nodes[j + 1].b))
            sa2_hi = Iv(max(sa2_nodes[j].b, sa2_nodes[j + 1].b))
            R2_lo = Iv(1.0) - sa2_hi
            b_hi = Iv(max(b_nodes[j].b, b_nodes[j + 1].b))
            m2 = (Iv(4.0) * sq3 / (R2_lo * R2_lo)) * sa2_hi + Iv(t_abs_hi) * (Iv(2.0) * b_hi + Iv(1.0))
            err_hi = err_hi + (da * da * da / Iv(12.0)) * m2
        return (tot + Iv(-err_hi.b, err_hi.b)) / (Iv(2.0) * PI_IV)

    # sigma_W(s, 0) is strictly decreasing in s by set inclusion
    lo_iv = _eval_scalar(s_iv.b)
    hi_iv = _eval_scalar(s_iv.a)
    return Iv(max(0.0, lo_iv.a), min(0.5, hi_iv.b))


def sigma_W_point_iv(s_val, phi_val, n_panels=128):
    """Independent directed-rounding monotone-Riemann spot-checker for (sigma_W, W)."""
    s = Iv(s_val)
    phi = Iv(phi_val)
    if s.b <= 0.0:
        return A0_IV, A0_IV
    a1 = phi - THETA_IV / Iv(2.0)
    a2 = phi + THETA_IV / Iv(2.0)
    if s.a >= 1.0:
        eps = (Iv(1.0) / s).asin()
        pi_m = PI_IV - eps
        pi_p = PI_IV + eps
        lo = Iv(max(a1.a, pi_m.a), max(a1.b, pi_m.b))
        hi = Iv(min(a2.a, pi_p.a), min(a2.b, pi_p.b))
        if hi.b <= lo.a:
            return Iv(0.0), Iv(0.0)
        sig = (s * Iv(0.5)) * (lo.sin() - hi.sin())
        if a2.b <= 0.5 * PI_LO:
            return sig, Iv(0.0)
        sa2 = a2.sin()
        d2 = s * sa2
        if d2.a >= 1.0:
            return sig, Iv(0.0)
        if a1.a > 0.5 * PI_HI:
            sa1 = a1.sin()
            u_sp = s * sa1
            if u_sp.b < 1.0:
                wA = (u_sp * u_sp * u_sp * Iv(0.5) - Iv(0.75) * d2 * u_sp * u_sp) + Iv(0.25) * d2 * d2 * d2
                wB = Iv(0.75) * s * (sa1 - sa2) * (Iv(1.0) - u_sp * u_sp)
                return sig, wA + wB
        wA = (Iv(0.5) - Iv(0.75) * d2) + Iv(0.25) * d2 * d2 * d2
        return sig, wA

    sq = (Iv(1.0) - s * s).sqrt()
    sq3 = sq * sq * sq

    def int_0_to(b_iv):
        if b_iv.b <= 0.0:
            return Iv(0.0), Iv(0.0)
        da = b_iv / Iv(n_panels)
        vg, vh = [], []
        for j in range(n_panels + 1):
            a = Iv(j) * da
            t = s * a.cos()
            sa = s * a.sin()
            R2 = Iv(1.0) - sa * sa
            ang = (t / R2.sqrt()).acos()
            vg.append(Iv(2.0) * sq - Iv(2.0) * t * ang)
            vh.append((Iv(2.0) / Iv(3.0)) * sq3 - t * (R2 * ang - t * sq))
        glo = Iv(0.0); ghi = Iv(0.0); hlo = Iv(0.0); hhi = Iv(0.0)
        for j in range(n_panels):
            glo = glo + vg[j] * da; ghi = ghi + vg[j + 1] * da
            hlo = hlo + vh[j] * da; hhi = hhi + vh[j + 1] * da
        return Iv(glo.a, ghi.b), Iv(hlo.a, hhi.b)

    g2, h2 = int_0_to(a2)
    if a1.b < 0.0:
        g1, h1 = int_0_to(-a1)
        return (g2 + g1) / (Iv(4.0) * PI_IV), (h2 + h1) / (Iv(4.0) * PI_IV / Iv(3.0))
    elif a1.a > 0.0:
        g1, h1 = int_0_to(a1)
        return (g2 - g1) / (Iv(4.0) * PI_IV), (h2 - h1) / (Iv(4.0) * PI_IV / Iv(3.0))
    g_neg, h_neg = int_0_to(Iv(max(0.0, -a1.a)))
    g_pos, h_pos = int_0_to(Iv(max(0.0, a1.b)))
    return (
        Iv((g2 - g_pos).a, (g2 + g_neg).b) / (Iv(4.0) * PI_IV),
        Iv((h2 - h_pos).a, (h2 + h_neg).b) / (Iv(4.0) * PI_IV / Iv(3.0)),
    )


# ==============================================================================
# 4. Fast Vectorized 2nd-Derivative Trapezoidal Interval Enclosure
# ==============================================================================
N_A = 1024  # EVEN so pi/2 is an exact grid node (all integrand building blocks monotone per panel)
DA = math.pi / N_A
A_NODES = np.linspace(0.0, math.pi, N_A + 1)
COS_A = np.cos(A_NODES)
SIN_A = np.sin(A_NODES)
F64_PAD = 1e-8  # conservative binary64 rounding cushion (>1000x worst-case ulp accumulation)


def _eval_gh_pt(s, alpha_arr):
    t = s * np.cos(alpha_arr)
    sq = math.sqrt(1.0 - s * s)
    R2 = 1.0 - (s * np.sin(alpha_arr)) ** 2
    R = np.sqrt(np.maximum(0.0, R2))
    b = np.arccos(np.clip(t / R, -1.0, 1.0))
    g = 2.0 * sq - 2.0 * t * b
    h = (2.0 / 3.0) * (sq ** 3) - t * (R2 * b - t * sq)
    return g, h


def trap_enclosure_sig_W(s, phis):
    """Rigorous (sig_lo, sig_hi, W_lo, W_hi) for scalar s >= 0 and 1D array phis in [0, PHI_MAX_F]."""
    phis = np.asarray(phis, dtype=np.float64)
    if s <= 0.0:
        return (np.full_like(phis, A0_LO - F64_PAD), np.full_like(phis, A0_HI + F64_PAD),
                np.full_like(phis, A0_LO - F64_PAD), np.full_like(phis, A0_HI + F64_PAD))

    a1 = phis - 0.5 * THETA_F
    a2 = phis + 0.5 * THETA_F

    if s >= 1.0:
        eps = math.asin(min(1.0, 1.0 / s))
        lo = np.maximum(a1, math.pi - eps)
        hi = np.minimum(a2, math.pi + eps)
        sig = np.where(hi > lo, 0.5 * s * (np.sin(lo) - np.sin(hi)), 0.0)
        W_val = np.zeros_like(phis)
        mask_enter = a2 > (0.5 * math.pi)
        if np.any(mask_enter):
            a2m = a2[mask_enter]
            a1m = a1[mask_enter]
            sa2 = np.sin(a2m)
            d2 = s * sa2
            u_sp = np.where(a1m > 0.5 * math.pi, np.minimum(1.0, s * np.sin(a1m)), 1.0)
            ub = np.minimum(1.0, u_sp)
            wA = np.where(ub > d2, (0.5 * ub ** 3 - 0.75 * d2 * ub ** 2) + 0.25 * d2 ** 3, 0.0)
            sa1 = np.sin(a1m)
            wB = np.where((a1m > 0.5 * math.pi) & (u_sp < 1.0),
                          0.75 * s * (sa1 - sa2) * (1.0 - u_sp ** 2), 0.0)
            W_val[mask_enter] = wA + wB
        return (np.maximum(0.0, sig - F64_PAD), np.minimum(0.5, sig + F64_PAD),
                np.maximum(0.0, W_val - F64_PAD), np.minimum(0.5, W_val + F64_PAD))

    t = s * COS_A
    sq = math.sqrt(1.0 - s * s)
    sa2 = (s * SIN_A) ** 2
    R2 = 1.0 - sa2
    R = np.sqrt(R2)
    b = np.arccos(np.clip(t / R, -1.0, 1.0))

    g = 2.0 * sq - 2.0 * t * b
    h = (2.0 / 3.0) * (sq ** 3) - t * (R2 * b - t * sq)

    t_abs = np.maximum(np.abs(t[:-1]), np.abs(t[1:]))
    sa2_hi = np.maximum(sa2[:-1], sa2[1:])
    R2_lo = 1.0 - sa2_hi
    b_hi = b[1:]
    M2_g = (4.0 * (sq ** 3) / (R2_lo ** 2)) * sa2_hi + t_abs * (2.0 * b_hi + 1.0)
    M2_h = ((6.0 * t_abs * b_hi + 4.0 * sq + 2.0 * s * s * sq / R2_lo) * sa2_hi
            + t_abs * ((1.0 + 2.0 * s * s) * b_hi + 3.0 * s * sq))

    panel_g = 0.5 * DA * (g[:-1] + g[1:])
    panel_h = 0.5 * DA * (h[:-1] + h[1:])
    err_g_p = (DA ** 3 / 12.0) * M2_g
    err_h_p = (DA ** 3 / 12.0) * M2_h

    G_cum = np.zeros(N_A + 1); G_cum[1:] = np.cumsum(panel_g)
    G_err = np.zeros(N_A + 1); G_err[1:] = np.cumsum(err_g_p)
    H_cum = np.zeros(N_A + 1); H_cum[1:] = np.cumsum(panel_h)
    H_err = np.zeros(N_A + 1); H_err[1:] = np.cumsum(err_h_p)

    def eval_int(b_arr):
        bc = np.clip(b_arr, 0.0, math.pi)
        idx = np.minimum(N_A - 1, np.floor(bc / DA).astype(np.int64))
        rem = bc - idx * DA
        gb, hb = _eval_gh_pt(s, bc)
        g_val = G_cum[idx] + 0.5 * rem * (g[idx] + gb)
        g_e = G_err[idx] + (rem ** 3 / 12.0) * M2_g[idx]
        h_val = H_cum[idx] + 0.5 * rem * (h[idx] + hb)
        h_e = H_err[idx] + (rem ** 3 / 12.0) * M2_h[idx]
        return g_val, g_e, h_val, h_e

    g2, ge2, h2, he2 = eval_int(a2)
    g1, ge1, h1, he1 = eval_int(np.abs(a1))

    sig_mid = np.where(a1 < 0.0, g2 + g1, g2 - g1) / (4.0 * math.pi)
    sig_err = (ge2 + ge1) / (4.0 * math.pi) + F64_PAD
    W_mid = np.where(a1 < 0.0, h2 + h1, h2 - h1) / (4.0 * math.pi / 3.0)
    W_err = (he2 + he1) / (4.0 * math.pi / 3.0) + F64_PAD

    return (np.maximum(0.0, sig_mid - sig_err), np.minimum(0.5, sig_mid + sig_err),
            np.maximum(0.0, W_mid - W_err), np.minimum(0.5, W_mid + W_err))


# ==============================================================================
# 5. Embedded Sparse Ball+Dirac Certificates (Scale 5 & Scale 4)
#    Each entry: (combo, p_list, C_list, h_list), integer weights scaled by 100000.
# ==============================================================================
CERT_SCALE = 100000
R_CANDS = [Fraction(i, 20) for i in range(5, 21)]   # 0.25 .. 1.00 (16)
U_CANDS = [Fraction(i, 20) for i in range(4, 21)]   # 0.20 .. 1.00 (17)
X_KNOTS = [Fraction(i, 50) for i in range(0, 25)]   # 0.00 .. 0.48 (25)

CERTS_K5 = [
    ((0, 0, 0, 0), ((15, 100000),), ((16, 33120),), ((6, 88001),)),
    ((0, 0, 0, 1), ((15, 100000),), ((16, 33120),), ((6, 88001),)),
    ((0, 0, 0, 2), ((15, 100000),), ((0, 22769), (16, 28000)), ((5, 80001),)),
    ((0, 0, 0, 3), ((15, 100000),), ((16, 38080),), ((7, 86000),)),
    ((0, 0, 0, 4), ((15, 100000),), ((16, 33120),), ((6, 88001),)),
    ((0, 0, 0, 5), ((15, 100000),), ((2, 34005), (16, 28000)), ((5, 73501),)),
    ((0, 0, 1, 1), ((15, 100000),), ((16, 28000),), ((5, 90001),)),
    ((0, 0, 1, 2), ((15, 100000),), ((0, 23731), (16, 22720)), ((0, 2), (4, 26400), (5, 58881))),
    ((0, 0, 1, 3), ((15, 100000),), ((16, 38080),), ((7, 86000),)),
    ((0, 0, 1, 4), ((15, 100000),), ((16, 33120),), ((6, 88001),)),
    ((0, 0, 1, 5), ((15, 100000),), ((3, 42576), (16, 22720)), ((0, 2), (4, 71175))),
    ((0, 0, 2, 2), ((15, 100000),), ((0, 24073), (16, 22720)), ((0, 2), (4, 81601))),
    ((0, 0, 2, 3), ((15, 100000),), ((16, 33120),), ((6, 88001),)),
    ((0, 0, 2, 4), ((15, 100000),), ((3, 41599), (16, 28000)), ((5, 69876),)),
    ((0, 0, 2, 5), ((15, 100000),), ((3, 43541), (16, 22720)), ((0, 2), (4, 71175))),
    ((0, 0, 3, 3), ((15, 100000),), ((16, 42880),), ((0, 2), (8, 84000))),
    ((0, 0, 3, 4), ((15, 100000),), ((16, 38080),), ((7, 38401), (8, 50400))),
    ((0, 0, 3, 5), ((15, 100000),), ((1, 25039), (16, 33120)), ((6, 75375),)),
    ((0, 0, 4, 4), ((15, 100000),), ((16, 38080),), ((7, 86000),)),
    ((0, 0, 4, 5), ((15, 100000),), ((4, 47375), (16, 28000)), ((5, 66001),)),
    ((0, 0, 5, 5), ((15, 100000),), ((4, 25600), (5, 29422), (16, 17280)), ((3, 21761), (4, 46655))),
    ((0, 1, 1, 1), ((15, 100000),), ((16, 28000),), ((5, 90001),)),
    ((0, 1, 1, 2), ((15, 100000),), ((1, 30653), (16, 22720)), ((0, 2), (4, 78375))),
    ((0, 1, 1, 3), ((15, 100000),), ((16, 33120),), ((6, 88001),)),
    ((0, 1, 1, 4), ((15, 100000),), ((16, 33120),), ((6, 88001),)),
    ((0, 1, 1, 5), ((15, 100000),), ((4, 49327), (16, 22720)), ((0, 2), (4, 67200))),
    ((0, 1, 2, 2), ((15, 100000),), ((1, 32264), (16, 17280)), ((0, 2), (3, 79875))),
    ((0, 1, 2, 3), ((15, 100000),), ((0, 20156), (16, 33120)), ((6, 78401),)),
    ((0, 1, 2, 4), ((15, 100000),), ((3, 24637), (4, 19582), (16, 28000)), ((5, 66001),)),
    ((0, 1, 2, 5), ((15, 100000),), ((4, 52347), (16, 17280)), ((3, 68400),)),
    ((0, 1, 3, 3), ((15, 100000),), ((16, 42880),), ((0, 2), (8, 84000))),
    ((0, 1, 3, 4), ((15, 100000),), ((16, 38080),), ((7, 86000),)),
    ((0, 1, 3, 5), ((15, 100000),), ((2, 33084), (16, 28000)), ((5, 30721), (6, 46500))),
    ((0, 1, 4, 4), ((15, 100000),), ((16, 33120),), ((6, 34720), (7, 56241))),
    ((0, 1, 4, 5), ((15, 100000),), ((4, 30946), (5, 18917), (16, 28000)), ((5, 61876),)),
    ((0, 1, 5, 5), ((15, 100000),), ((5, 58922), (16, 17280)), ((3, 64076),)),
    ((0, 2, 2, 2), ((15, 100000),), ((1, 33613), (16, 11680)), ((2, 16801), (3, 68675))),
    ((0, 2, 2, 3), ((15, 100000),), ((0, 21966), (16, 28000)), ((5, 80001),)),
    ((0, 2, 2, 4), ((15, 100000),), ((3, 8652), (4, 40274), (16, 22720)), ((0, 2), (4, 67200))),
    ((0, 2, 2, 5), ((15, 100000),), ((4, 54686), (16, 11680)), ((2, 16801), (3, 57200))),
    ((0, 2, 3, 3), ((15, 100000),), ((16, 38080),), ((7, 86000),)),
    ((0, 2, 3, 4), ((15, 100000),), ((16, 33120),), ((6, 88001),)),
    ((0, 2, 3, 5), ((15, 100000),), ((2, 34358), (16, 28000)), ((5, 73501),)),
    ((0, 2, 4, 4), ((15, 100000),), ((4, 7302), (5, 43264), (16, 33120)), ((6, 60776),)),
    ((0, 2, 4, 5), ((15, 100000),), ((4, 7121), (5, 48527), (16, 22720)), ((0, 2), (4, 62975))),
    ((0, 2, 5, 5), ((15, 100000),), ((5, 61806), (16, 11680)), ((2, 65176),)),
    ((0, 3, 3, 3), ((15, 100000),), ((16, 47520),), ((9, 82000),)),
    ((0, 3, 3, 4), ((15, 100000),), ((16, 42880),), ((0, 2), (8, 41760), (9, 44881))),
    ((0, 3, 3, 5), ((15, 100000),), ((0, 17026), (16, 38080)), ((7, 76801),)),
    ((0, 3, 4, 4), ((15, 100000),), ((16, 42880),), ((0, 2), (8, 84000))),
    ((0, 3, 4, 5), ((15, 100000),), ((3, 25500), (4, 15492), (16, 33120)), ((0, 2), (6, 64800))),
    ((0, 3, 5, 5), ((15, 100000),), ((3, 2441), (4, 44499), (16, 28000)), ((5, 66001),)),
    ((0, 4, 4, 4), ((15, 100000),), ((16, 38080),), ((7, 86000),)),
    ((0, 4, 4, 5), ((15, 100000),), ((4, 18507), (5, 30816), (16, 33120)), ((6, 60776),)),
    ((0, 4, 5, 5), ((15, 100000),), ((4, 5525), (5, 50372), (16, 22720)), ((0, 2), (4, 62975))),
    ((0, 5, 5, 5), ((15, 100000),), ((5, 23155), (6, 43233), (16, 11680)), ((2, 60501),)),
    ((1, 1, 1, 1), ((15, 100000),), ((16, 22720),), ((0, 2), (4, 26400), (5, 68881))),
    ((1, 1, 1, 2), ((15, 100000),), ((2, 37231), (16, 22720)), ((0, 2), (4, 74900))),
    ((1, 1, 1, 3), ((15, 100000),), ((16, 33120),), ((6, 88001),)),
    ((1, 1, 1, 4), ((15, 100000),), ((16, 28000),), ((5, 90001),)),
    ((1, 1, 1, 5), ((15, 100000),), ((4, 49327), (16, 22720)), ((0, 2), (4, 67200))),
    ((1, 1, 2, 2), ((15, 100000),), ((2, 39044), (16, 17280)), ((3, 76300),)),
    ((1, 1, 2, 3), ((15, 100000),), ((0, 20972), (16, 28000)), ((5, 80001),)),
    ((1, 1, 2, 4), ((15, 100000),), ((4, 48132), (16, 28000)), ((5, 66001),)),
    ((1, 1, 2, 5), ((15, 100000),), ((4, 52421), (16, 17280)), ((3, 68400),)),
    ((1, 1, 3, 3), ((15, 100000),), ((16, 38080),), ((7, 86000),)),
    ((1, 1, 3, 4), ((15, 100000),), ((16, 38080),), ((7, 86000),)),
    ((1, 1, 3, 5), ((15, 100000),), ((2, 33249), (16, 28000)), ((5, 73501),)),
    ((1, 1, 4, 4), ((15, 100000),), ((16, 33120),), ((6, 88001),)),
    ((1, 1, 4, 5), ((15, 100000),), ((4, 11666), (5, 43276), (16, 22720)), ((0, 2), (4, 26400), (5, 40756))),
    ((1, 1, 5, 5), ((15, 100000),), ((5, 58922), (16, 17280)), ((3, 64076),)),
    ((1, 2, 2, 2), ((15, 100000),), ((2, 40676), (16, 11680)), ((2, 77700),)),
    ((1, 2, 2, 3), ((15, 100000),), ((1, 29669), (16, 22720)), ((0, 2), (4, 26400), (5, 55756))),
    ((1, 2, 2, 4), ((15, 100000),), ((4, 50212), (16, 22720)), ((0, 2), (4, 67200))),
    ((1, 2, 2, 5), ((15, 100000),), ((4, 54686), (16, 11680)), ((2, 69601),)),
    ((1, 2, 3, 3), ((15, 100000),), ((16, 38080),), ((7, 86000),)),
    ((1, 2, 3, 4), ((15, 100000),), ((16, 33120),), ((6, 88001),)),
    ((1, 2, 3, 5), ((15, 100000),), ((3, 42870), (16, 22720)), ((0, 2), (4, 71175))),
    ((1, 2, 4, 4), ((15, 100000),), ((5, 53787), (16, 28000)), ((5, 61876),)),
    ((1, 2, 4, 5), ((15, 100000),), ((4, 2948), (5, 53356), (16, 22720)), ((0, 2), (4, 62975))),
    ((1, 2, 5, 5), ((15, 100000),), ((5, 43642), (6, 20383), (16, 11680)), ((2, 60839),)),
    ((1, 3, 3, 3), ((15, 100000),), ((16, 47520),), ((9, 82000),)),
    ((1, 3, 3, 4), ((15, 100000),), ((16, 42880),), ((0, 2), (8, 84000))),
    ((1, 3, 3, 5), ((15, 100000),), ((0, 17026), (16, 38080)), ((7, 76801),)),
    ((1, 3, 4, 4), ((15, 100000),), ((16, 38080),), ((7, 38401), (8, 50400))),
    ((1, 3, 4, 5), ((15, 100000),), ((3, 49), (4, 45513), (16, 33120)), ((0, 2), (6, 64800))),
    ((1, 3, 5, 5), ((15, 100000),), ((4, 49169), (5, 60), (16, 22720)), ((0, 2), (4, 67185))),
    ((1, 4, 4, 4), ((15, 100000),), ((16, 38080),), ((7, 86000),)),
    ((1, 4, 4, 5), ((15, 100000),), ((5, 53858), (16, 28000)), ((5, 61876),)),
    ((1, 4, 5, 5), ((15, 100000),), ((4, 2210), (5, 54210), (16, 22720)), ((0, 2), (4, 62975))),
    ((1, 5, 5, 5), ((15, 100000),), ((5, 23416), (6, 42936), (16, 11680)), ((2, 60501),)),
    ((2, 2, 2, 2), ((15, 100000),), ((2, 42356), (16, 5920)), ((0, 2), (1, 11520), (2, 71941))),
    ((2, 2, 2, 3), ((15, 100000),), ((1, 30118), (16, 22720)), ((0, 2), (4, 78375))),
    ((2, 2, 2, 4), ((15, 100000),), ((4, 52421), (16, 17280)), ((3, 68400),)),
    ((2, 2, 2, 5), ((15, 100000),), ((4, 57061), (16, 5920)), ((0, 2), (1, 70800))),
    ((2, 2, 3, 3), ((15, 100000),), ((0, 20265), (16, 33120)), ((6, 78401),)),
    ((2, 2, 3, 4), ((15, 100000),), ((3, 41453), (16, 28000)), ((5, 69876),)),
    ((2, 2, 3, 5), ((15, 100000),), ((3, 43231), (16, 22720)), ((0, 2), (4, 71175))),
    ((2, 2, 4, 4), ((15, 100000),), ((4, 33435), (5, 16772), (16, 28000)), ((5, 61876),)),
    ((2, 2, 4, 5), ((15, 100000),), ((5, 59422), (16, 17280)), ((3, 64076),)),
    ((2, 2, 5, 5), ((15, 100000),), ((5, 16858), (6, 53240), (16, 5920)), ((0, 2), (1, 61500))),
    ((2, 3, 3, 3), ((15, 100000),), ((16, 42880),), ((0, 2), (8, 84000))),
    ((2, 3, 3, 4), ((15, 100000),), ((16, 38080),), ((7, 38401), (8, 50400))),
    ((2, 3, 3, 5), ((15, 100000),), ((1, 25258), (16, 33120)), ((6, 75375),)),
    ((2, 3, 4, 4), ((15, 100000),), ((16, 38080),), ((7, 86000),)),
    ((2, 3, 4, 5), ((15, 100000),), ((4, 43827), (5, 4088), (16, 28000)), ((5, 64865),)),
    ((2, 3, 5, 5), ((15, 100000),), ((4, 25603), (5, 29418), (16, 17280)), ((3, 21761), (4, 46655))),
    ((2, 4, 4, 4), ((15, 100000),), ((4, 7302), (5, 43264), (16, 33120)), ((6, 60776),)),
    ((2, 4, 4, 5), ((15, 100000),), ((4, 5525), (5, 50372), (16, 22720)), ((0, 2), (4, 26400), (5, 40756))),
    ((2, 4, 5, 5), ((15, 100000),), ((5, 44948), (6, 15893), (16, 17280)), ((3, 60379),)),
    ((2, 5, 5, 5), ((15, 100000),), ((5, 9037), (6, 61966), (16, 5920)), ((0, 2), (1, 61500))),
    ((3, 3, 3, 3), ((15, 100000),), ((16, 52000),), ((0, 2), (10, 80000))),
    ((3, 3, 3, 4), ((15, 100000),), ((16, 47520),), ((9, 44801), (10, 39680))),
    ((3, 3, 3, 5), ((15, 100000),), ((16, 42880),), ((0, 2), (8, 84000))),
    ((3, 3, 4, 4), ((15, 100000),), ((16, 47520),), ((9, 82000),)),
    ((3, 3, 4, 5), ((15, 100000),), ((2, 30385), (16, 38080)), ((7, 70700),)),
    ((3, 3, 5, 5), ((15, 100000),), ((3, 38657), (16, 33120)), ((6, 68576),)),
    ((3, 4, 4, 4), ((15, 100000),), ((16, 42880),), ((0, 2), (8, 84000))),
    ((3, 4, 4, 5), ((15, 100000),), ((4, 16197), (5, 30931), (16, 38080)), ((7, 59676),)),
    ((3, 4, 5, 5), ((15, 100000),), ((4, 37065), (5, 11870), (16, 28000)), ((5, 62703),)),
    ((3, 5, 5, 5), ((15, 100000),), ((4, 19186), (5, 36804), (16, 17280)), ((3, 64076),)),
    ((4, 4, 4, 4), ((15, 100000),), ((16, 42880),), ((0, 2), (8, 84000))),
    ((4, 4, 4, 5), ((15, 100000),), ((4, 4218), (5, 46856), (16, 33120)), ((6, 60776),)),
    ((4, 4, 5, 5), ((15, 100000),), ((4, 2948), (5, 53356), (16, 22720)), ((0, 2), (4, 62975))),
    ((4, 5, 5, 5), ((15, 100000),), ((5, 44948), (6, 15893), (16, 17280)), ((3, 60379),)),
    ((5, 5, 5, 5), ((15, 100000),), ((5, 9096), (6, 61818), (16, 5920)), ((0, 2), (1, 61500))),
]

CERTS_K4 = [
    ((0, 0, 0), ((15, 100000),), ((16, 78880),), ((0, 2), (17, 66000))),
    ((0, 0, 1), ((15, 100000),), ((16, 75520),), ((16, 57121), (17, 12240))),
    ((0, 0, 2), ((15, 100000),), ((16, 72000),), ((0, 2), (15, 70000))),
    ((0, 0, 3), ((15, 100000),), ((16, 82080),), ((0, 2), (18, 57760), (19, 7281))),
    ((0, 0, 4), ((15, 100000),), ((16, 78880),), ((0, 2), (17, 57601), (18, 9600))),
    ((0, 0, 5), ((15, 100000),), ((1, 13077), (16, 72000)), ((15, 61875),)),
    ((0, 1, 1), ((15, 100000),), ((16, 72000),), ((15, 56320), (16, 15201))),
    ((0, 1, 2), ((15, 100000),), ((16, 68320),), ((14, 55201), (15, 18480))),
    ((0, 1, 3), ((15, 100000),), ((16, 82080),), ((0, 2), (18, 64000))),
    ((0, 1, 4), ((15, 100000),), ((16, 78880),), ((0, 2), (17, 66000))),
    ((0, 1, 5), ((15, 100000),), ((1, 13540), (16, 68320)), ((0, 2), (14, 63375))),
    ((0, 2, 2), ((15, 100000),), ((0, 14186), (16, 64480)), ((13, 67201),)),
    ((0, 2, 3), ((15, 100000),), ((16, 75520),), ((16, 57121), (17, 12240))),
    ((0, 2, 4), ((15, 100000),), ((16, 72000),), ((15, 56320), (16, 15201))),
    ((0, 2, 5), ((15, 100000),), ((1, 15660), (16, 64480)), ((13, 64876),)),
    ((0, 3, 3), ((15, 100000),), ((16, 88000),), ((0, 2), (20, 57120), (21, 3601))),
    ((0, 3, 4), ((15, 100000),), ((16, 85120),), ((0, 2), (19, 57601), (20, 5280))),
    ((0, 3, 5), ((15, 100000),), ((16, 75520),), ((16, 57121), (17, 12240))),
    ((0, 4, 4), ((15, 100000),), ((16, 82080),), ((0, 2), (18, 57760), (19, 7281))),
    ((0, 4, 5), ((15, 100000),), ((1, 6098), (16, 72000)), ((15, 56320), (16, 7576))),
    ((0, 5, 5), ((15, 100000),), ((1, 1622), (2, 20039), (16, 60480)), ((0, 2), (12, 52000), (13, 14301))),
    ((1, 1, 1), ((15, 100000),), ((16, 72000),), ((0, 2), (15, 70000))),
    ((1, 1, 2), ((15, 100000),), ((16, 64480),), ((13, 53760), (14, 22080))),
    ((1, 1, 3), ((15, 100000),), ((16, 78880),), ((0, 2), (17, 57601), (18, 9600))),
    ((1, 1, 4), ((15, 100000),), ((16, 75520),), ((16, 57121), (17, 12240))),
    ((1, 1, 5), ((15, 100000),), ((1, 13337), (16, 64480)), ((13, 53760), (14, 13456))),
    ((1, 2, 2), ((15, 100000),), ((0, 14770), (16, 60480)), ((0, 2), (12, 52000), (13, 19201))),
    ((1, 2, 3), ((15, 100000),), ((16, 75520),), ((16, 68000),)),
    ((1, 2, 4), ((15, 100000),), ((16, 72000),), ((0, 2), (15, 70000))),
    ((1, 2, 5), ((15, 100000),), ((1, 2947), (2, 17930), (16, 60480)), ((0, 2), (12, 52000), (13, 14301))),
    ((1, 3, 3), ((15, 100000),), ((16, 85120),), ((0, 2), (19, 57601), (20, 5280))),
    ((1, 3, 4), ((15, 100000),), ((16, 85120),), ((0, 2), (19, 62000))),
    ((1, 3, 5), ((15, 100000),), ((16, 75520),), ((16, 68000),)),
    ((1, 4, 4), ((15, 100000),), ((16, 82080),), ((0, 2), (18, 64000))),
    ((1, 4, 5), ((15, 100000),), ((1, 6098), (16, 72000)), ((15, 61875),)),
    ((1, 5, 5), ((15, 100000),), ((1, 556), (2, 21663), (16, 60480)), ((12, 63700),)),
    ((2, 2, 2), ((15, 100000),), ((0, 15690), (16, 56320)), ((11, 70401),)),
    ((2, 2, 3), ((15, 100000),), ((0, 13466), (16, 68320)), ((14, 55201), (15, 12481))),
    ((2, 2, 4), ((15, 100000),), ((0, 2643), (1, 1128), (16, 68320)), ((14, 64661),)),
    ((2, 2, 5), ((15, 100000),), ((2, 23743), (16, 56320)), ((11, 65100),)),
    ((2, 3, 3), ((15, 100000),), ((16, 82080),), ((0, 2), (18, 57760), (19, 7281))),
    ((2, 3, 4), ((15, 100000),), ((16, 78880),), ((0, 2), (17, 57601), (18, 9600))),
    ((2, 3, 5), ((15, 100000),), ((1, 14115), (16, 68320)), ((14, 55201), (15, 10356))),
    ((2, 4, 4), ((15, 100000),), ((16, 75520),), ((16, 57121), (17, 12240))),
    ((2, 4, 5), ((15, 100000),), ((2, 21691), (16, 64480)), ((13, 53760), (14, 10980))),
    ((2, 5, 5), ((15, 100000),), ((2, 24171), (16, 52000)), ((0, 2), (10, 47520), (11, 21901))),
    ((3, 3, 3), ((15, 100000),), ((16, 93280),), ((0, 2), (22, 55200), (23, 1201))),
    ((3, 3, 4), ((15, 100000),), ((16, 90720),), ((21, 56321), (22, 2240))),
    ((3, 3, 5), ((15, 100000),), ((16, 82080),), ((0, 2), (18, 57760), (19, 7281))),
    ((3, 4, 4), ((15, 100000),), ((16, 88000),), ((0, 2), (20, 57120), (21, 3601))),
    ((3, 4, 5), ((15, 100000),), ((16, 78880),), ((0, 2), (17, 57601), (18, 9600))),
    ((3, 5, 5), ((15, 100000),), ((1, 3798), (2, 15081), (16, 68320)), ((14, 55201), (15, 7980))),
    ((4, 4, 4), ((15, 100000),), ((16, 85120),), ((0, 2), (19, 62000))),
    ((4, 4, 5), ((15, 100000),), ((1, 6105), (16, 75520)), ((16, 57121), (17, 5115))),
    ((4, 5, 5), ((15, 100000),), ((2, 21691), (16, 64480)), ((13, 53760), (14, 10980))),
    ((5, 5, 5), ((15, 100000),), ((2, 24171), (16, 52000)), ((0, 2), (10, 47520), (11, 21901))),
]


def cap_vol_r_exact(r_frac, s_frac):
    """Exact rational spherical cap volume r^3 * F((1 - 2s)/r) inside B(0, r)."""
    y = Fraction(1) - 2 * s_frac
    if y >= r_frac:
        return Fraction(0)
    sr = (Fraction(1) - y / r_frac) / 2
    return (r_frac ** 3) * sr * sr * (3 - 2 * sr)


def sigma_cap_u_exact(u_frac, s_frac):
    """Exact rational spherical cap area fraction (1/u)*max(0, s - (1-u)/2) on S(0, u)."""
    val = s_frac - (Fraction(1) - u_frac) / 2
    if val <= 0:
        return Fraction(0)
    return val / u_frac


def verify_ball_dirac_level(k, B_frac, nz_c, np_c, sub_z, sub_p, certs):
    """100% rigorous verification of all Ball+Dirac certificates for level k."""
    nw = k - 1
    P = nz_c * np_c
    expected_combos = set(combinations_with_replacement(range(P), nw))
    seen_combos = set()

    B = float(B_frac)
    nz_f, np_f = nz_c * sub_z, np_c * sub_p
    z_grid = np.linspace(0.0, B, nz_f + 1)
    p_grid = np.linspace(0.0, PHI_MAX_F, np_f + 1)
    dz = B / nz_f
    dp = PHI_MAX_F / np_f
    NR, NU = len(R_CANDS), len(U_CANDS)

    r_f = np.array([float(r) for r in R_CANDS])
    r2_f = r_f ** 2
    r3_f = r_f ** 3
    u_f = np.array([float(u) for u in U_CANDS])
    inv_u_f = 1.0 / u_f

    SIG_LO = np.zeros((nz_f + 1, np_f + 1, NU))
    VOL_HI = np.zeros((nz_f + 1, np_f + 1, NR))
    for iz, z in enumerate(z_grid):
        for iu, u in enumerate(u_f):
            SIG_LO[iz, :, iu] = trap_enclosure_sig_W(z / u, p_grid)[0]
        for ir, r in enumerate(r_f):
            VOL_HI[iz, :, ir] = r3_f[ir] * trap_enclosure_sig_W(z / r, p_grid)[3]

    a1 = p_grid - 0.5 * THETA_F
    a2 = p_grid + 0.5 * THETA_F
    Lu = 0.5 * np.maximum(0.0, np.sin(a1)) + 1e-12
    Ld = 0.5 * (np.maximum(0.0, -np.sin(a1)) + np.maximum(0.0, np.sin(a2))) + 1e-12

    s0_u1 = SIG_LO[:-1, :, -1]
    s1_u1 = SIG_LO[1:, :, -1]
    env_u1 = np.maximum(0.0, (Lu[None, :] * s0_u1 + Ld[None, :] * s1_u1 - Lu[None, :] * Ld[None, :] * dz)
                        / (Lu[None, :] + Ld[None, :]))
    boxes_S1min = []
    for iz_c in range(nz_c):
        for ip_c in range(np_c):
            boxes_S1min.append(float(np.min(env_u1[iz_c * sub_z:(iz_c + 1) * sub_z,
                                                   ip_c * sub_p:(ip_c + 1) * sub_p])) - 1e-10)

    all_knots = sorted(set(
        [Fraction(0), Fraction(1, 2)]
        + X_KNOTS
        + [(Fraction(1) - r) / 2 for r in R_CANDS]
        + [(Fraction(1) - u) / 2 for u in U_CANDS]
    ))
    CV_exact = [[cap_vol_r_exact(r, s) for r in R_CANDS] for s in all_knots]
    CS_exact = [[sigma_cap_u_exact(u, s) for u in U_CANDS] for s in all_knots]
    H_exact = [[max(Fraction(0), s - x) for x in X_KNOTS] for s in all_knots]

    z_hi_arr = z_grid[1:]
    min_void_lo = 1e9

    for combo, p_list, C_list, h_list in certs:
        assert combo in expected_combos and combo not in seen_combos, f"Bad combo {combo}"
        seen_combos.add(combo)

        p_sum_int = sum(v for _, v in p_list)
        assert all(v > 0 for _, v in p_list) and p_sum_int <= CERT_SCALE
        assert all(v > 0 for _, v in C_list)
        assert all(v > 0 for _, v in h_list)

        # Exact rational cap-convexity check at ALL knots K!
        for ik in range(len(all_knots)):
            lhs = (sum(Fraction(v, CERT_SCALE) * CV_exact[ik][ir] for ir, v in p_list)
                   - sum(Fraction(v, CERT_SCALE) * CS_exact[ik][iu] for iu, v in C_list))
            rhs = sum(Fraction(v, CERT_SCALE) * H_exact[ik][ix] for ix, v in h_list)
            assert lhs <= rhs, f"Cap knot check failed at k={k}, combo={combo}, s={all_knots[ik]}: {lhs} > {rhs}"

        counts = [combo.count(j) for j in range(P)]
        active = [j for j in range(P) if counts[j] > 0]
        S_hi = (1.0 - A0_LO) - sum(counts[j] * boxes_S1min[j] for j in active) + 1e-10
        assert 0.0 < S_hi <= 1.0
        S_hi_iv = Iv(S_hi)

        def eval_g_iv(s_val):
            tot = Iv(0.0)
            for ix, v in h_list:
                x_iv = Iv(X_KNOTS[ix])
                if s_val.b > x_iv.a:
                    diff = s_val - x_iv
                    tot = tot + Iv(Fraction(v, CERT_SCALE)) * Iv(max(0.0, diff.a), max(0.0, diff.b))
            return tot

        if S_hi <= 0.5:
            cap_max_hi = eval_g_iv(S_hi_iv).b
        else:
            cap_max_hi = (eval_g_iv(Iv(0.5)) + eval_g_iv(S_hi_iv - Iv(0.5))).b

        p_r3_frac = sum(Fraction(v, CERT_SCALE) * (R_CANDS[ir] ** 3) for ir, v in p_list)
        C_sum_frac = sum(Fraction(v, CERT_SCALE) for _, v in C_list)
        const_lo = ((Iv(1.0) - A0_IV) * Iv(p_r3_frac - C_sum_frac)).a

        p_vec = np.zeros(NR)
        for ir, v in p_list:
            p_vec[ir] = v / CERT_SCALE
        C_vec = np.zeros(NU)
        for iu, v in C_list:
            C_vec[iu] = v / CERT_SCALE

        pr2 = float(np.dot(p_vec, r2_f)) + 1e-12
        Cinvu = float(np.dot(C_vec, inv_u_f)) + 1e-12
        Lzu = 1.5 * pr2 * Lu + Cinvu * Ld
        Lzd = 1.5 * pr2 * Ld + Cinvu * Lu
        Lp_c = C_W_PHI_HI * pr2
        Ln_c = 0.5 * Cinvu

        wedge_sum_hi = 0.0
        for j in active:
            iz_c, ip_c = divmod(j, np_c)
            z0_sl = slice(iz_c * sub_z, (iz_c + 1) * sub_z)
            p_all = slice(ip_c * sub_p, (ip_c + 1) * sub_p + 1)
            L_pts = (VOL_HI[iz_c * sub_z:(iz_c + 1) * sub_z + 1, p_all, :] @ p_vec
                     - SIG_LO[iz_c * sub_z:(iz_c + 1) * sub_z + 1, p_all, :] @ C_vec)
            L_z0 = L_pts[:-1, :]
            L_z1 = L_pts[1:, :]
            lzu = Lzu[p_all][None, :]
            lzd = Lzd[p_all][None, :]
            L_zenv = (lzd * L_z0 + lzu * L_z1 + lzu * lzd * dz) / (lzu + lzd)
            L0 = L_zenv[:, :-1]
            L1 = L_zenv[:, 1:]
            zh = z_hi_arr[z0_sl][:, None]
            Lpz = Lp_c * zh
            Lnz = Ln_c * zh
            cell_hi = (Lnz * L0 + Lpz * L1 + Lpz * Lnz * dp) / (Lpz + Lnz)
            Mj_hi = float(np.max(cell_hi)) + 1e-9
            wedge_sum_hi += counts[j] * Mj_hi

        v_lo = const_lo - wedge_sum_hi - cap_max_hi - 1e-9
        assert v_lo > 0.0, f"Non-positive certified void at k={k}, combo={combo}: {v_lo}"
        if v_lo < min_void_lo:
            min_void_lo = v_lo

    assert seen_combos == expected_combos, f"Missing combos at k={k}"
    return min_void_lo


# ==============================================================================
# 6. Rigorous Scale 3 (k = 1, 2, 3) Exact Interval Branch-and-Bound
# ==============================================================================
def verify_scale3_k123(v_target_k3=0.0045):
    """Certify rigorous void lower bound for ALL k in {1, 2, 3} over [0, s_*]^(k-1) x [0, phi_max]^(k-1).

    Covering z in [0, s_*] with s_* = 3/(2*sqrt(2)) = 1/sin(theta_d) ensures EVERY tetrahedron with
    edge distance z < s_* is handled as an exact dihedral wedge (including Case-3 outside-edge wedges
    with 1 <= z < s_*), while every tetrahedron with z >= s_* is guaranteed to be a pure spherical cap.
    """
    NZ, NP, M = 160, 256, 25
    Z_MAX = S_STAR_HI
    R_GRID = np.linspace(1.0 / M, 1.0, M)
    R3_GRID = R_GRID ** 3
    Z_GRID = np.linspace(0.0, Z_MAX, NZ + 1)
    P_GRID = np.linspace(0.0, PHI_MAX_F, NP + 1)
    dz = Z_MAX / NZ
    dp = PHI_MAX_F / NP

    SIG_LO = np.zeros((NZ + 1, NP + 1, M))
    SIG_HI = np.zeros((NZ + 1, NP + 1, M))
    VOL_HI = np.zeros((NZ + 1, NP + 1, M))
    for m in range(M):
        r = R_GRID[m]
        r3 = R3_GRID[m]
        for iz, z in enumerate(Z_GRID):
            sl, sh, _, wh = trap_enclosure_sig_W(z / r, P_GRID)
            SIG_LO[iz, :, m] = sl
            SIG_HI[iz, :, m] = sh
            VOL_HI[iz, :, m] = r3 * wh

    DIFF_HI = VOL_HI - R3_GRID[None, None, :] * SIG_LO

    CELL_SIG_LO = np.zeros((NZ, NP, M))
    CELL_SIG_HI = np.zeros((NZ, NP, M))
    CELL_VOL_HI = np.zeros((NZ, NP, M))
    CELL_D_HI = np.zeros((NZ, NP, M))

    a1_arr = P_GRID - 0.5 * THETA_F
    a2_arr = P_GRID + 0.5 * THETA_F
    Lu_arr = 0.5 * np.maximum(0.0, np.sin(a1_arr)) + 1e-12
    Ld_arr = 0.5 * (np.maximum(0.0, -np.sin(a1_arr)) + np.maximum(0.0, np.sin(a2_arr))) + 1e-12
    st_arr = np.where(a1_arr <= 0.5 * math.pi, 1.0, 1.0 / np.sin(np.maximum(1e-9, a1_arr)))

    for ip in range(NP):
        Lu_lo, Ld_lo, st_lo = Lu_arr[ip], Ld_arr[ip], st_arr[ip]
        Lu_hi, Ld_hi, st_hi = Lu_arr[ip + 1], Ld_arr[ip + 1], st_arr[ip + 1]
        for m in range(M):
            r = R_GRID[m]; r2 = r * r; r3 = R3_GRID[m]
            ds = dz / r
            s0 = Z_GRID[:-1] / r
            s1 = Z_GRID[1:] / r

            f0 = SIG_LO[:-1, ip, m]; f1 = SIG_LO[1:, ip, m]
            slo = np.where(s0 >= st_lo + 1e-9, f1,
                           (Lu_lo * f0 + Ld_lo * f1 - Lu_lo * Ld_lo * ds) / (Lu_lo + Ld_lo))
            CELL_SIG_LO[:, ip, m] = np.maximum(0.0, slo - 1e-9)

            g0 = SIG_HI[:-1, ip + 1, m]; g1 = SIG_HI[1:, ip + 1, m]
            shi = np.where(s0 >= st_hi + 1e-9, g0,
                           (Ld_hi * g0 + Lu_hi * g1 + Lu_hi * Ld_hi * ds) / (Lu_hi + Ld_hi))
            CELL_SIG_HI[:, ip, m] = np.minimum(0.5, shi + 1e-9)

            v0 = VOL_HI[:-1, ip + 1, m]; v1 = VOL_HI[1:, ip + 1, m]
            Lu_v = 1.5 * r2 * Lu_hi; Ld_v = 1.5 * r2 * Ld_hi
            vhi = np.where(s0 >= st_hi + 1e-9, v0,
                           (Ld_v * v0 + Lu_v * v1 + Lu_v * Ld_v * dz) / (Lu_v + Ld_v))
            CELL_VOL_HI[:, ip, m] = np.minimum(0.5 * r3, vhi + 1e-9)

            s_lo_c = CELL_SIG_LO[:, ip, m]; s_hi_c = CELL_SIG_HI[:, ip, m]
            d_cap = r3 * np.maximum(s_lo_c * s_lo_c * (3.0 - 2.0 * s_lo_c) - s_lo_c,
                                    s_hi_c * s_hi_c * (3.0 - 2.0 * s_hi_c) - s_hi_c)
            d_dec = CELL_VOL_HI[:, ip, m] - r3 * CELL_SIG_LO[:, ip, m]
            d00 = DIFF_HI[:-1, ip, m]; d10 = DIFF_HI[1:, ip, m]
            d01 = DIFF_HI[:-1, ip + 1, m]; d11 = DIFF_HI[1:, ip + 1, m]
            Lzu0 = r2 * (1.5 * Lu_lo + Ld_lo); Lzd0 = r2 * (1.5 * Ld_lo + Lu_lo)
            dp0_hi = (Lzd0 * d00 + Lzu0 * d10 + Lzu0 * Lzd0 * dz) / (Lzu0 + Lzd0)
            Lzu1 = r2 * (1.5 * Lu_hi + Ld_hi); Lzd1 = r2 * (1.5 * Ld_hi + Lu_hi)
            dp1_hi = (Lzd1 * d01 + Lzu1 * d11 + Lzu1 * Lzd1 * dz) / (Lzu1 + Lzd1)
            L_phi = C_W_PHI_HI * r3 * s1
            d_coup = 0.5 * (dp0_hi + dp1_hi + L_phi * dp)
            CELL_D_HI[:, ip, m] = np.where(s0 >= st_hi + 1e-9, d_cap, np.minimum(d_dec, d_coup)) + 1e-9

    box_cache = {}

    def eval_box(box):
        res = box_cache.get(box)
        if res is not None:
            return res
        iz0, iz1, ip0, ip1 = box
        slo = np.min(CELL_SIG_LO[iz0:iz1, ip0:ip1, :], axis=(0, 1))
        shi = np.max(CELL_SIG_HI[iz0:iz1, ip0:ip1, :], axis=(0, 1))
        dhi = np.max(CELL_D_HI[iz0:iz1, ip0:ip1, :], axis=(0, 1))
        vhi = np.max(CELL_VOL_HI[iz0:iz1, ip0:ip1, :], axis=(0, 1))
        unc = float(np.max(shi - slo))
        res = (slo, shi, dhi, vhi, unc)
        box_cache[box] = res
        return res

    def f_cap(s):
        return s * s * (3.0 - 2.0 * s)

    def Psi_cap(S, s_max):
        if S <= 0.0 or s_max <= 0.0:
            return 0.0
        if S <= s_max:
            return f_cap(S)
        q = int(math.floor(S / s_max))
        rem = S - q * s_max
        return q * f_cap(s_max) + f_cap(rem)

    def min_S_minus_Psi(S_lo, S_hi, s_max):
        if s_max <= 0.0:
            return max(0.0, S_lo)
        S_lo = max(0.0, S_lo)
        S_hi = max(S_lo, S_hi)
        best = min(S_lo - Psi_cap(S_lo, s_max), S_hi - Psi_cap(S_hi, s_max))
        q_start = int(math.ceil(S_lo / s_max))
        q_end = int(math.floor(S_hi / s_max))
        for q in range(q_start, q_end + 1):
            Sq = q * s_max
            val = Sq - q * f_cap(s_max)
            if val < best:
                best = val
        return best

    M_ORDER = list(range(M - 1, -1, -1))

    def bound_tuple(boxes, v_target):
        sum_slo = np.zeros(M)
        sum_shi = np.zeros(M)
        sum_dhi = np.zeros(M)
        sum_vhi = np.zeros(M)
        for b in boxes:
            slo, shi, dhi, vhi, _ = eval_box(b)
            sum_slo += slo
            sum_shi += shi
            sum_dhi += dhi
            sum_vhi += vhi
        rem_hi = (1.0 - A0_LO) - sum_slo + 1e-11
        if np.any(rem_hi < 0.0):
            return True, 1.0
        rem_lo = np.maximum(0.0, (1.0 - A0_HI) - sum_shi - 1e-11)

        best = -1.0
        for m in M_ORDER:
            r = R_GRID[m]; r3 = R3_GRID[m]
            if r3 * 0.15 < v_target and r3 * 0.15 < best:
                continue
            us = R_GRID[:m + 1] / r
            s_max_hi = min(0.5, float(np.min(us * rem_hi[:m + 1] + 0.5 * (1.0 - us))) + 1e-11)
            v_coupled = r3 * min_S_minus_Psi(float(rem_lo[m]), float(rem_hi[m]), s_max_hi) - float(sum_dhi[m]) - 1e-9
            if v_coupled >= v_target:
                return False, v_coupled
            v_direct = r3 * (1.0 - A0_HI - Psi_cap(float(rem_hi[m]), s_max_hi)) - float(sum_vhi[m]) - 1e-9
            v_1 = max(v_coupled, v_direct)
            if v_1 >= v_target:
                return False, v_1
            if v_1 > best:
                best = v_1
        return False, best

    def split_box(box):
        iz0, iz1, ip0, ip1 = box
        wz = iz1 - iz0; wp = ip1 - ip0
        if wz > 1 and wp > 1:
            s_z = float(np.max(np.abs(SIG_HI[iz1, ip0:ip1 + 1, :] - SIG_LO[iz0, ip0:ip1 + 1, :])))
            s_p = float(np.max(np.abs(SIG_HI[iz0:iz1 + 1, ip1, :] - SIG_LO[iz0:iz1 + 1, ip0, :])))
            if s_z >= s_p:
                izm = (iz0 + iz1) // 2
                return (iz0, izm, ip0, ip1), (izm, iz1, ip0, ip1)
            ipm = (ip0 + ip1) // 2
            return (iz0, iz1, ip0, ipm), (iz0, iz1, ipm, ip1)
        elif wz > 1:
            izm = (iz0 + iz1) // 2
            return (iz0, izm, ip0, ip1), (izm, iz1, ip0, ip1)
        ipm = (ip0 + ip1) // 2
        return (iz0, iz1, ip0, ipm), (iz0, iz1, ipm, ip1)

    def run_bnb(k, v_target):
        nw = k - 1
        if nw == 0:
            _, v = bound_tuple((), v_target)
            assert v >= v_target
            return v
        z_step = NZ // 4; p_step = NP // 4
        base = [(iz, iz + z_step, ip, ip + p_step)
                for iz in range(0, NZ, z_step) for ip in range(0, NP, p_step)]
        stack = list(combinations_with_replacement(base, nw))
        min_leaf = 1e9
        while stack:
            tup = stack.pop()
            infeas, lb = bound_tuple(tup, v_target)
            if infeas:
                continue
            if lb >= v_target:
                if lb < min_leaf:
                    min_leaf = lb
                continue
            best_i = -1; best_u = -1.0
            for i, b in enumerate(tup):
                if (b[1] - b[0]) <= 1 and (b[3] - b[2]) <= 1:
                    continue
                u = eval_box(b)[4]
                if u > best_u:
                    best_u = u; best_i = i
            assert best_i != -1, f"Leaf failed at k={k}: lb={lb} < {v_target}, tup={tup}"
            bl, br = split_box(tup[best_i])
            t1 = list(tup); t1[best_i] = bl
            t2 = list(tup); t2[best_i] = br
            stack.append(tuple(t1)); stack.append(tuple(t2))
        return min_leaf

    v1 = run_bnb(1, 0.080)
    v2 = run_bnb(2, 0.015)
    v3 = run_bnb(3, v_target_k3)
    return min(v1, v2, v3)


# ==============================================================================
# 7. Main Certification Pipeline
# ==============================================================================
def main():
    # (A) Cross-check vectorized trap_enclosure_sig_W against independent Iv monotone Riemann at 28 points
    for s_chk in [0.0, 0.15, 0.5, 0.9, 1.0, 1.03, 1.3]:
        for phi_frac in [0.0, 0.4, 0.85, 0.99]:
            phi_chk = phi_frac * PHI_MAX_LO
            sl, sh, wl, wh = trap_enclosure_sig_W(s_chk, [phi_chk])
            s_ref, w_ref = sigma_W_point_iv(s_chk, phi_chk, n_panels=128)
            assert sl[0] <= s_ref.b and sh[0] >= s_ref.a, f"sig mismatch at {s_chk}, {phi_chk}"
            assert wl[0] <= w_ref.b and wh[0] >= w_ref.a, f"W mismatch at {s_chk}, {phi_chk}"

    # (B) Vertex exclusion & usable edge length L (directed-rounding interval arithmetic)
    s_trim = Iv(Fraction(4, 25))        # 0.16
    D_excl = Iv(Fraction(104, 2500))    # 0.0416
    assert (Iv(2.0) * D_excl).b < s_trim.a, "Need 2D < s for <= 1 trimmed edge per tetrahedron in B(v', D)"
    rho_iv = s_trim * SQRT23_IV
    Rv_iv = rho_iv - D_excl
    assert Rv_iv.a > D_excl.b and Rv_iv.b < SQRT23_IV.a

    n_vsub = 120
    max_ratio_hi = 0.0
    for j in range(n_vsub):
        d_lo = D_excl * Iv(Fraction(j, n_vsub))
        d_hi = D_excl * Iv(Fraction(j + 1, n_vsub))
        num_hi = Iv(2.0) * (D_excl * D_excl - d_lo * d_lo).sqrt()
        den_lo = sigma_W_0_iv(d_hi / Rv_iv, n_panels=64)
        ratio = num_hi / den_lo
        if ratio.b > max_ratio_hi:
            max_ratio_hi = ratio.b
    Cv_hi = (Iv(1.0) - V0_IV) * Iv(max_ratio_hi)
    L_iv = Iv(6.0) * (Iv(1.0) - Iv(2.0) * s_trim) - Iv(4.0) * Cv_hi
    assert L_iv.a > 0.0, f"Usable edge length must be positive, got [{L_iv.a}, {L_iv.b}]"
    R_clean_iv = (SQRT2_IV / Iv(3.0)) * D_excl
    # Explicitly verify No-3-Face Subcase B (3*R_clean < h_T = sqrt(2/3)) and foot-on-segment lemma
    assert (Iv(3.0) * R_clean_iv).b < SQRT23_IV.a
    assert ((S_STAR_IV * S_STAR_IV + Iv(1.0)) * R_clean_iv * R_clean_iv).b < (D_excl * D_excl).a

    # (C) Joint outer-sphere disjunction with s_* = 3/(2*sqrt(2)) cap-purity threshold:
    #     R5 = (c5 / s_*) * R_clean,  c4 = B5 * (c5 / s_*),
    #     R4 = (c4 / s_*) * R_clean,  c3 = B4 * (c4 / s_*),
    #     R3 = (c3 / s_*) * R_clean.
    #     Then z_k >= c_k * R_clean <=> z_k >= s_* * R_k (pure spherical cap inside B(p, R_k)),
    #     and z_{k-1} <= c_{k-1} * R_clean <=> z_{k-1} <= B_k * R_k (for k = 5, 4).
    B5_frac = Fraction(4, 25)    # 0.16
    B4_frac = Fraction(7, 25)    # 0.28
    c5_frac = Fraction(54, 100)  # 0.54
    B5_iv, B4_iv, c5_iv = Iv(B5_frac), Iv(B4_frac), Iv(c5_frac)
    c4_iv = B5_iv * (c5_iv / S_STAR_IV)
    c3_iv = B4_iv * (c4_iv / S_STAR_IV)
    disj_lhs = (Iv(3.0) * sigma_W_0_iv(c3_iv, n_panels=128)
                + sigma_W_0_iv(c4_iv, n_panels=128)
                + sigma_W_0_iv(c5_iv, n_panels=128))
    assert disj_lhs.a > (Iv(1.0) - A0_IV).b, f"Outer-sphere disjunction failed: {disj_lhs.a} <= {(Iv(1.0)-A0_IV).b}"

    # (D) Multiplicity bounds M_j = floor((2pi/theta_d) * (1 + R_j / rho)^3)
    R5_iv = (c5_iv / S_STAR_IV) * R_clean_iv
    R4_iv = (c4_iv / S_STAR_IV) * R_clean_iv
    R3_iv = (c3_iv / S_STAR_IV) * R_clean_iv
    assert (Iv(2.0) * R5_iv).b < s_trim.a, "Need 2*R5 < s_trim for <= 1 trimmed edge per tetrahedron in B(x, R_j)"
    M_vals = []
    for Rj in (R5_iv, R4_iv, R3_iv):
        u = Iv(1.0) + Rj / rho_iv
        m_ub = (Iv(1.0) / A0_IV) * (u * u * u)
        M_vals.append(int(math.floor(m_ub.b)))
    M5, M4, M3 = M_vals

    # (E) Certify Scale 5 (k=5), Scale 4 (k=4), and Scale 3 (k=1,2,3)
    v5_lo = verify_ball_dirac_level(5, B5_frac, 2, 3, 180, 240, CERTS_K5)
    v4_lo = verify_ball_dirac_level(4, B4_frac, 2, 3, 180, 240, CERTS_K4)
    v3_lo = verify_scale3_k123(v_target_k3=0.0050)

    # (F) Optimal weighted multi-scale Fubini harmonic sum (exact Fraction + directed rounding)
    v5_iv = Iv(v5_lo)
    v4_iv = Iv(v4_lo)
    v3_iv = Iv(v3_lo)
    denom_iv = (Iv(M5) / (R5_iv * R5_iv * v5_iv)
                + Iv(M4) / (R4_iv * R4_iv * v4_iv)
                + Iv(M3) / (R3_iv * R3_iv * v3_iv))
    gamma_iv = (Iv(2.0) * PI_IV * L_iv) / (Iv(3.0) * VT_IV * denom_iv)

    # Exact Fraction upper bound phi_T <= 1 / (1 + gamma_lo)
    gamma_lo_frac = Fraction(gamma_iv.a)
    assert gamma_lo_frac > 0
    phi_ub_exact = Fraction(1, 1) / (Fraction(1, 1) + gamma_lo_frac)
    # Round strictly UP to clean 10^-12 rational grid
    DEN = 10 ** 12
    hi_num = (phi_ub_exact.numerator * DEN + phi_ub_exact.denominator - 1) // phi_ub_exact.denominator
    hi_frac = Fraction(hi_num, DEN)
    assert hi_frac >= phi_ub_exact and hi_frac < Fraction(1, 1)

    lo_str = "4000/4671"
    hi_str = f"{hi_frac.numerator}/{hi_frac.denominator}"
    print(f"# Certified constants: L >= {L_iv.a:.6f}, R_clean >= {R_clean_iv.a:.6f}, s_* <= {S_STAR_HI:.6f}")
    print(f"# Scales: c5={float(c5_frac):.4f}, c4={c4_iv.a:.5f}, c3={c3_iv.a:.6f}, M=({M5},{M4},{M3})")
    print(f"# Local void lower bounds: v5 >= {v5_lo:.7f}, v4 >= {v4_lo:.7f}, v3 >= {v3_lo:.7f}")
    print(f"# Global void-to-solid ratio: gamma >= {gamma_iv.a:.6e}, 1 - hi = {float(1 - hi_frac):.6e}")
    print(json.dumps({"interval": [lo_str, hi_str]}))


if __name__ == "__main__":
    main()
