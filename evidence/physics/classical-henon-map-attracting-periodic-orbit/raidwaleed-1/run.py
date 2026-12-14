#!/usr/bin/env python3
"""
Rigorous computer-assisted exclusion of attracting periodic orbits (sinks) of
period <= 33 for the classical Henon map H(x, y) = (1 + y - (7/5)*x^2, (3/10)*x)
in Henon's trapping quadrilateral Q.

Result:
  Certifies that NO periodic orbit of least period p <= 33 in Q is attracting,
  proving theta = 1/p* in [0, 1/34].

Method:
  1. Bounding box of Q: Henon's closed convex quadrilateral Q has vertices
     (-1.33, 0.42), (1.32, 0.133), (1.245, -0.14), (-1.06, -0.5), so every
     (x, y) in Q satisfies x in [-133/100, 132/100]. Any periodic orbit of
     period p in Q satisfies the cyclic scalar recurrence
       x_{k+1} = 1 + (3/10)*x_{k-1} - (7/5)*x_k^2   (k mod p)
     with all x_k in [-133/100, 132/100].
  2. Divisibility reduction: Every d in {1, ..., 33} divides some p in
     {17, ..., 33} (namely p = floor(33/d)*d). If z in Q is a sink of least
     period d (spectral radius rho(DH^d(z)) < 1), then z is also a fixed point
     of H^p with rho(DH^p(z)) = rho(DH^d(z))^(p/d) < 1. Thus excluding sinks
     among ALL fixed points of H^p (primitive and non-primitive) for every
     p in {17, ..., 33} rigorously excludes all sinks of least period <= 33.
  3. Sign-word necklace completeness and L=18 interval automaton:
     Every solution (x_0, ..., x_{p-1}) has a sign pattern s_k in {-1, +1}
     (with 0 covered by both signs), which up to cyclic shift is a binary
     necklace of length p (primitive or non-primitive). We build the complete
     set of allowed length-18 sign words via outward-rounded interval
     contraction of the open recurrence (including forward, backward, and
     inverse square-root projections), generate ALL binary necklaces of length
     p whose every cyclic length-18 window is allowed via the FKM algorithm
     (independently cross-checked against brute-force enumeration for p=1..12),
     and initialize coordinate enclosures from the L=18 table.
  4. Cyclic interval contraction + branch-and-bound + Schur-Cohn trace test:
     Since det(DH^p) = (-3/10)^p in (-1, 1), a periodic orbit of period p is
     a sink only if |tr(DH^p)| < 1 + (-3/10)^p. For each necklace, we iterate
     outward-rounded cyclic interval contraction (inverse sqrt + forward map)
     and bisect any surviving box until every sub-box is either certified empty
     or certified to satisfy |tr(DH^p)| > 1 + (-3/10)^p.
  5. Zero libm trust: All square roots are verified at runtime via outward-
     rounded squaring (s_lo^2 <= a and s_hi^2 >= b). All IEEE-754 operations
     use explicit relative outward rounding with subnormal padding and strict
     finiteness assertions before any pruning.

Output:
  Prints {"interval": ["0", "1/34"]} on the last line of stdout.
"""

from fractions import Fraction
import json
import sys
import time
import numpy as np


# Exact IEEE-754 binary64 outward-rounding constants (u = 2^-53)
U = 2.0**-53
EPS16 = 16.0 * U
UP_SQ = 1.0 + 2.0**-50
DN_SQ = 1.0 - 2.0**-50
SUBNORM = 1e-290

# Exact rational enclosures of Henon parameters a = 7/5, b = 3/10
A_LO = float(np.nextafter(1.4, -np.inf))
A_HI = float(np.nextafter(1.4, np.inf))
B_LO = float(np.nextafter(0.3, -np.inf))
B_HI = float(np.nextafter(0.3, np.inf))
TWO_A_LO = float(np.nextafter(2.8, -np.inf))
TWO_A_HI = float(np.nextafter(2.8, np.inf))
INV_A_LO = float(np.nextafter(5.0 / 7.0, -np.inf))
INV_A_HI = float(np.nextafter(5.0 / 7.0, np.inf))
INV_B_LO = float(np.nextafter(10.0 / 3.0, -np.inf))
INV_B_HI = float(np.nextafter(10.0 / 3.0, np.inf))

assert Fraction(A_LO) < Fraction(7, 5) < Fraction(A_HI)
assert Fraction(B_LO) < Fraction(3, 10) < Fraction(B_HI)
assert Fraction(TWO_A_LO) < Fraction(14, 5) < Fraction(TWO_A_HI)
assert Fraction(INV_A_LO) < Fraction(5, 7) < Fraction(INV_A_HI)
assert Fraction(INV_B_LO) < Fraction(10, 3) < Fraction(INV_B_HI)

# Exact rational verification of x-range of Henon's quadrilateral Q
Q_VERTICES = (
    (Fraction(-133, 100), Fraction(42, 100)),
    (Fraction(132, 100), Fraction(133, 1000)),
    (Fraction(1245, 1000), Fraction(-14, 100)),
    (Fraction(-106, 100), Fraction(-5, 10)),
)
X_MIN_Q = float(np.nextafter(-1.33, -np.inf))
X_MAX_Q = float(np.nextafter(1.32, np.inf))
for vx, _vy in Q_VERTICES:
    assert Fraction(X_MIN_Q) <= vx <= Fraction(X_MAX_Q)


def iv_sq(lo, hi):
    """Outward-rounded interval squaring [lo, hi]^2."""
    p1 = lo * lo
    p2 = hi * hi
    rlo = np.where((lo <= 0.0) & (hi >= 0.0), 0.0, np.minimum(p1, p2) * DN_SQ - SUBNORM)
    rhi = np.maximum(p1, p2) * UP_SQ + SUBNORM
    return np.maximum(0.0, rlo), rhi


def iv_sqrt_verified(rlo, rhi):
    """
    Outward-rounded interval square root with runtime squaring verification
    (zero trust in libm sqrt).
    """
    a = np.maximum(0.0, rlo)
    b = np.maximum(0.0, rhi)
    sa = np.sqrt(a)
    sb = np.sqrt(b)
    slo = np.maximum(0.0, sa * (1.0 - 2.0**-48) - 1e-140)
    shi = sb * (1.0 + 2.0**-48) + 1e-140
    if not (np.all(np.isfinite(slo)) and np.all(np.isfinite(shi))):
        raise RuntimeError("Non-finite sqrt enclosure")
    if not np.all(np.where(slo == 0.0, 0.0, slo * slo * UP_SQ + SUBNORM) <= a):
        raise RuntimeError("iv_sqrt_verified lower check failed")
    if not np.all(shi * shi * DN_SQ - SUBNORM >= b):
        raise RuntimeError("iv_sqrt_verified upper check failed")
    return slo, shi


def contract_open(lo, hi, signs, iters=16):
    """Rigorous outward-rounded interval contraction on open length-L sign words."""
    for _ in range(iters):
        assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
        ok = np.all(lo <= hi, axis=1)
        if not np.all(ok):
            lo, hi, signs = lo[ok], hi[ok], signs[ok]
            if len(lo) == 0:
                return lo, hi, signs
        xk_lo, xk_hi = lo[:, 1:-1], hi[:, 1:-1]
        sq_lo, sq_hi = iv_sq(xk_lo, xk_hi)

        # (1) Forward: x_{k+1} = 1 + b*x_{k-1} - a*x_k^2
        bx_lo = np.where(lo[:, :-2] >= 0.0, B_LO * lo[:, :-2], B_HI * lo[:, :-2])
        bx_hi = np.where(hi[:, :-2] >= 0.0, B_HI * hi[:, :-2], B_LO * hi[:, :-2])
        pad1 = EPS16 * (1.0 + np.abs(bx_lo) + np.abs(bx_hi) + A_HI * sq_hi) + SUBNORM
        lo[:, 2:] = np.maximum(lo[:, 2:], (1.0 + bx_lo - A_HI * sq_hi) - pad1)
        hi[:, 2:] = np.minimum(hi[:, 2:], (1.0 + bx_hi - A_LO * sq_lo) + pad1)

        # (2) Backward: x_{k-1} = (x_{k+1} + a*x_k^2 - 1) / b
        num_lo = lo[:, 2:] + A_LO * sq_lo - 1.0
        num_hi = hi[:, 2:] + A_HI * sq_hi - 1.0
        pad2 = EPS16 * (1.0 + np.abs(lo[:, 2:]) + np.abs(hi[:, 2:]) + A_HI * sq_hi) + SUBNORM
        num_lo -= pad2
        num_hi += pad2
        xm_lo = np.where(num_lo >= 0.0, num_lo * INV_B_LO, num_lo * INV_B_HI)
        xm_hi = np.where(num_hi >= 0.0, num_hi * INV_B_HI, num_hi * INV_B_LO)
        lo[:, :-2] = np.maximum(lo[:, :-2], xm_lo - EPS16 * np.abs(xm_lo) - SUBNORM)
        hi[:, :-2] = np.minimum(hi[:, :-2], xm_hi + EPS16 * np.abs(xm_hi) + SUBNORM)

        # (3) Inverse square root: x_k = s_k * sqrt((1 + b*x_{k-1} - x_{k+1}) / a)
        bx_lo = np.where(lo[:, :-2] >= 0.0, B_LO * lo[:, :-2], B_HI * lo[:, :-2])
        bx_hi = np.where(hi[:, :-2] >= 0.0, B_HI * hi[:, :-2], B_LO * hi[:, :-2])
        num_r_lo = 1.0 + bx_lo - hi[:, 2:]
        num_r_hi = 1.0 + bx_hi - lo[:, 2:]
        pad_r = EPS16 * (1.0 + np.abs(bx_lo) + np.abs(bx_hi) + np.abs(lo[:, 2:]) + np.abs(hi[:, 2:])) + SUBNORM
        num_r_lo -= pad_r
        num_r_hi += pad_r
        r_lo = np.where(num_r_lo >= 0.0, num_r_lo * INV_A_LO, num_r_lo * INV_A_HI)
        r_hi = np.where(num_r_hi >= 0.0, num_r_hi * INV_A_HI, num_r_hi * INV_A_LO)
        r_lo -= EPS16 * np.abs(r_lo) + SUBNORM
        r_hi += EPS16 * np.abs(r_hi) + SUBNORM
        s_lo, s_hi = iv_sqrt_verified(r_lo, r_hi)
        pos = signs[:, 1:-1] > 0
        xn_lo = np.where(r_hi < 0.0, 1.0, np.where(pos, s_lo, -s_hi))
        xn_hi = np.where(r_hi < 0.0, -1.0, np.where(pos, s_hi, -s_lo))
        lo[:, 1:-1] = np.maximum(lo[:, 1:-1], xn_lo)
        hi[:, 1:-1] = np.minimum(hi[:, 1:-1], xn_hi)

    assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
    ok = np.all(lo <= hi, axis=1)
    return lo[ok], hi[ok], signs[ok]


def build_L_automaton(L=18):
    """Build complete set of allowed length-L sign words and middle-coordinate enclosures."""
    t0 = time.time()
    signs = np.array([[-1], [1]], dtype=np.int8)
    lo = np.array([[X_MIN_Q], [0.0]])
    hi = np.array([[0.0], [X_MAX_Q]])
    for curL in range(2, L + 1):
        M = len(signs)
        signs = np.vstack([
            np.hstack([signs, np.full((M, 1), -1, dtype=np.int8)]),
            np.hstack([signs, np.full((M, 1),  1, dtype=np.int8)]),
        ])
        lo = np.vstack([np.hstack([lo, np.full((M, 1), X_MIN_Q)]), np.hstack([lo, np.zeros((M, 1))])])
        hi = np.vstack([np.hstack([hi, np.zeros((M, 1))]), np.hstack([hi, np.full((M, 1), X_MAX_Q)])])
        if curL >= 3:
            lo, hi, signs = contract_open(lo, hi, signs, iters=16)

    allowed = np.zeros(1 << L, dtype=np.bool_)
    mid_lo = np.full(1 << L, X_MIN_Q, dtype=np.float64)
    mid_hi = np.full(1 << L, X_MAX_Q, dtype=np.float64)
    bits = np.zeros(len(signs), dtype=np.int64)
    for k in range(L):
        bits = (bits << 1) | (signs[:, k] > 0).astype(np.int64)
    allowed[bits] = True
    mid = L // 2
    mid_lo[bits] = lo[:, mid]
    mid_hi[bits] = hi[:, mid]
    print(
        f"Built L={L} automaton ({len(signs)} allowed words) in {time.time() - t0:.2f}s",
        file=sys.stderr,
    )
    return allowed, mid_lo, mid_hi


def gen_all_necklaces(p, L, allowed, allow_k):
    """
    FKM generator of ALL binary necklaces (primitive AND non-primitive) of length p
    whose every cyclic length-L window is in `allowed`.
    """
    mask_L = (1 << L) - 1
    res = []
    a_arr = [0] * (p + 1)

    def rec(t, per, suf):
        if t > p:
            if p % per == 0:
                w = 0
                for i in range(1, p + 1):
                    w = (w << 1) | a_arr[i]
                if p >= L:
                    ww = (w << p) | w
                    for sh in range(L - 1):
                        if not allowed[(ww >> (p - L + 1 + sh)) & mask_L]:
                            return
                else:
                    rep = w
                    cl = p
                    while cl < L + p:
                        rep = (rep << p) | w
                        cl += p
                    for sh in range(p):
                        if not allowed[(rep >> sh) & mask_L]:
                            return
                res.append(w)
            return
        c = a_arr[t - per]
        a_arr[t] = c
        ns = ((suf << 1) | c) & mask_L
        if allow_k[t][ns] if t < L else allowed[ns]:
            rec(t + 1, per, ns)
        if c == 0:
            a_arr[t] = 1
            ns = ((suf << 1) | 1) & mask_L
            if allow_k[t][ns] if t < L else allowed[ns]:
                rec(t + 1, t, ns)

    rec(1, 1, 0)
    return np.array(res, dtype=np.int64)


def verify_fkm_against_bruteforce(L, allowed, allow_k):
    """Cross-check FKM necklace generator against exhaustive 2^p enumeration for p=1..12."""
    mask_L = (1 << L) - 1
    for p in range(1, 13):
        got = set(int(x) for x in gen_all_necklaces(p, L, allowed, allow_k))
        expected = set()
        mask_p = (1 << p) - 1
        for w in range(1 << p):
            # Lex-minimum rotation check
            is_min = True
            cur = w
            for _ in range(p - 1):
                cur = ((cur << 1) & mask_p) | (cur >> (p - 1))
                if cur < w:
                    is_min = False
                    break
            if not is_min:
                continue
            # All cyclic length-L windows allowed check
            rep = w
            cl = p
            while cl < L + p:
                rep = (rep << p) | w
                cl += p
            ok = True
            for sh in range(p):
                if not allowed[(rep >> sh) & mask_L]:
                    ok = False
                    break
            if ok:
                expected.add(w)
        assert got == expected, f"FKM mismatch at p={p}: {len(got)} vs {len(expected)}"


def cyclic_contract(lo, hi, signs, iters=6):
    """Rigorous cyclic interval contraction (inverse sqrt + forward Henon step)."""
    for _ in range(iters):
        lo_prev = np.roll(lo, 1, axis=1)
        hi_prev = np.roll(hi, 1, axis=1)
        lo_next = np.roll(lo, -1, axis=1)
        hi_next = np.roll(hi, -1, axis=1)

        bx_lo = np.where(lo_prev >= 0.0, B_LO * lo_prev, B_HI * lo_prev)
        bx_hi = np.where(hi_prev >= 0.0, B_HI * hi_prev, B_LO * hi_prev)
        num_r_lo = 1.0 + bx_lo - hi_next
        num_r_hi = 1.0 + bx_hi - lo_next
        pad_r = EPS16 * (1.0 + np.abs(bx_lo) + np.abs(bx_hi) + np.abs(lo_next) + np.abs(hi_next)) + SUBNORM
        num_r_lo -= pad_r
        num_r_hi += pad_r
        r_lo = np.where(num_r_lo >= 0.0, num_r_lo * INV_A_LO, num_r_lo * INV_A_HI)
        r_hi = np.where(num_r_hi >= 0.0, num_r_hi * INV_A_HI, num_r_hi * INV_A_LO)
        r_lo -= EPS16 * np.abs(r_lo) + SUBNORM
        r_hi += EPS16 * np.abs(r_hi) + SUBNORM
        s_lo, s_hi = iv_sqrt_verified(r_lo, r_hi)
        pos = signs > 0
        xn_lo = np.where(r_hi < 0.0, 1.0, np.where(pos, s_lo, -s_hi))
        xn_hi = np.where(r_hi < 0.0, -1.0, np.where(pos, s_hi, -s_lo))
        lo = np.maximum(lo, xn_lo)
        hi = np.minimum(hi, xn_hi)

        assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
        ok = np.all(lo <= hi, axis=1)
        if not np.all(ok):
            lo, hi, signs = lo[ok], hi[ok], signs[ok]
            if len(lo) == 0:
                return lo, hi, signs

        sq_lo, sq_hi = iv_sq(lo, hi)
        lo_prev = np.roll(lo, 1, axis=1)
        hi_prev = np.roll(hi, 1, axis=1)
        bx_lo = np.where(lo_prev >= 0.0, B_LO * lo_prev, B_HI * lo_prev)
        bx_hi = np.where(hi_prev >= 0.0, B_HI * hi_prev, B_LO * hi_prev)
        pad1 = EPS16 * (1.0 + np.abs(bx_lo) + np.abs(bx_hi) + A_HI * sq_hi) + SUBNORM
        lo = np.maximum(lo, np.roll((1.0 + bx_lo - A_HI * sq_hi) - pad1, 1, axis=1))
        hi = np.minimum(hi, np.roll((1.0 + bx_hi - A_LO * sq_lo) + pad1, 1, axis=1))

        assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
        ok = np.all(lo <= hi, axis=1)
        if not np.all(ok):
            lo, hi, signs = lo[ok], hi[ok], signs[ok]
            if len(lo) == 0:
                return lo, hi, signs
    return lo, hi, signs


def check_trace_nonsink(lo, hi, p, thresh_hi):
    """
    Certify |tr(DH^p(z))| > 1 + (-3/10)^p over each interval box [lo, hi]
    using outward-rounded 2x2 interval matrix multiplication.
    """
    m = len(lo)
    alo = np.ones(m); ahi = np.ones(m)
    blo = np.zeros(m); bhi = np.zeros(m)
    clo = np.zeros(m); chi = np.zeros(m)
    dlo = np.ones(m); dhi = np.ones(m)

    for k in range(p):
        xk_lo = lo[:, k]
        xk_hi = hi[:, k]
        tlo = np.where(xk_hi >= 0.0, -TWO_A_HI * xk_hi, -TWO_A_LO * xk_hi)
        thi = np.where(xk_lo >= 0.0, -TWO_A_LO * xk_lo, -TWO_A_HI * xk_lo)
        tlo -= EPS16 * np.abs(tlo) + SUBNORM
        thi += EPS16 * np.abs(thi) + SUBNORM

        p1 = tlo * alo; p2 = tlo * ahi; p3 = thi * alo; p4 = thi * ahi
        pmin = np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))
        pmax = np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))
        n_alo = pmin + clo - EPS16 * (np.abs(pmin) + np.abs(clo)) - SUBNORM
        n_ahi = pmax + chi + EPS16 * (np.abs(pmax) + np.abs(chi)) + SUBNORM

        q1 = tlo * blo; q2 = tlo * bhi; q3 = thi * blo; q4 = thi * bhi
        qmin = np.minimum(np.minimum(q1, q2), np.minimum(q3, q4))
        qmax = np.maximum(np.maximum(q1, q2), np.maximum(q3, q4))
        n_blo = qmin + dlo - EPS16 * (np.abs(qmin) + np.abs(dlo)) - SUBNORM
        n_bhi = qmax + dhi + EPS16 * (np.abs(qmax) + np.abs(dhi)) + SUBNORM

        clo = np.where(alo >= 0.0, B_LO * alo, B_HI * alo)
        chi = np.where(ahi >= 0.0, B_HI * ahi, B_LO * ahi)
        clo -= EPS16 * np.abs(clo) + SUBNORM
        chi += EPS16 * np.abs(chi) + SUBNORM

        dlo = np.where(blo >= 0.0, B_LO * blo, B_HI * blo)
        dhi = np.where(bhi >= 0.0, B_HI * bhi, B_LO * bhi)
        dlo -= EPS16 * np.abs(dlo) + SUBNORM
        dhi += EPS16 * np.abs(dhi) + SUBNORM

        alo, ahi, blo, bhi = n_alo, n_ahi, n_blo, n_bhi

    tr_lo = alo + dlo - EPS16 * (np.abs(alo) + np.abs(dlo)) - SUBNORM
    tr_hi = ahi + dhi + EPS16 * (np.abs(ahi) + np.abs(dhi)) + SUBNORM
    ok_finite = np.isfinite(tr_lo) & np.isfinite(tr_hi)
    return ok_finite & ((tr_lo > thresh_hi) | (tr_hi < -thresh_hi))


def certify_no_sink_period(p, necks, L, mid_lo, mid_hi):
    """Exhaustively certify that no fixed point of H^p in [X_MIN_Q, X_MAX_Q]^p is a sink."""
    t0 = time.time()
    M = len(necks)
    mid = L // 2
    thresh_rat = 1 + Fraction(-3, 10) ** p
    thresh_hi = float(np.nextafter(float(thresh_rat), np.inf))
    assert Fraction(thresh_hi) >= thresh_rat

    chunk = 16384
    total_empty = 0
    total_nonsink = 0
    total_splits = 0
    max_depth = 0

    for start in range(0, M, chunk):
        sub = necks[start:start + chunk]
        m = len(sub)
        shifts = np.arange(p - 1, -1, -1, dtype=np.int64)
        bits_mat = ((sub[:, None] >> shifts[None, :]) & 1).astype(np.int8)
        signs = np.where(bits_mat == 1, 1, -1).astype(np.int8)

        lo = np.empty((m, p), dtype=np.float64)
        hi = np.empty((m, p), dtype=np.float64)
        for k in range(p):
            idx_cols = (np.arange(L) + (k - mid)) % p
            win = np.zeros(m, dtype=np.int64)
            for col in idx_cols:
                win = (win << 1) | bits_mat[:, col]
            lo[:, k] = mid_lo[win]
            hi[:, k] = mid_hi[win]

        stack = [(lo, hi, signs, 0)]
        while stack:
            clo, chi, cs, depth = stack.pop()
            if len(clo) == 0:
                continue
            if depth > max_depth:
                max_depth = depth

            # Fast first pass: 6 contraction steps + trace check on narrow boxes
            n1 = len(clo)
            clo, chi, cs = cyclic_contract(clo, chi, cs, iters=6)
            total_empty += n1 - len(clo)
            if len(clo) == 0:
                continue

            widths = chi - clo
            narrow = np.max(widths, axis=1) < 0.08
            rem = np.ones(len(clo), dtype=np.bool_)
            if np.any(narrow):
                ns = check_trace_nonsink(clo[narrow], chi[narrow], p, thresh_hi)
                total_nonsink += int(ns.sum())
                rem[np.flatnonzero(narrow)[ns]] = False
            if not np.any(rem):
                continue

            # Second pass on survivors before bisecting
            clo, chi, cs = clo[rem], chi[rem], cs[rem]
            n2 = len(clo)
            clo, chi, cs = cyclic_contract(clo, chi, cs, iters=8)
            total_empty += n2 - len(clo)
            if len(clo) == 0:
                continue

            widths = chi - clo
            narrow = np.max(widths, axis=1) < 0.08
            rem = np.ones(len(clo), dtype=np.bool_)
            if np.any(narrow):
                ns = check_trace_nonsink(clo[narrow], chi[narrow], p, thresh_hi)
                total_nonsink += int(ns.sum())
                rem[np.flatnonzero(narrow)[ns]] = False
            if not np.any(rem):
                continue

            rlo, rhi, rs = clo[rem], chi[rem], cs[rem]
            rw = widths[rem]
            j_max = np.argmax(rw, axis=1)
            idx = np.arange(len(rlo))
            mid_v = 0.5 * (rlo[idx, j_max] + rhi[idx, j_max])
            if np.any((mid_v <= rlo[idx, j_max]) | (mid_v >= rhi[idx, j_max])):
                raise RuntimeError(f"Precision underflow at p={p}, depth={depth}")
            lo1, hi1 = rlo.copy(), rhi.copy()
            lo2, hi2 = rlo.copy(), rhi.copy()
            hi1[idx, j_max] = mid_v
            lo2[idx, j_max] = mid_v
            total_splits += len(rlo)
            if len(rlo) > 8192:
                stack.append((lo1, hi1, rs, depth + 1))
                stack.append((lo2, hi2, rs, depth + 1))
            else:
                stack.append((np.vstack([lo1, lo2]), np.vstack([hi1, hi2]), np.vstack([rs, rs]), depth + 1))

    print(
        f"p={p:2d}: necks={M:7d}, empty={total_empty:7d}, nonsink={total_nonsink:7d}, "
        f"splits={total_splits:6d}, max_d={max_depth:2d}, time={time.time() - t0:.2f}s",
        file=sys.stderr,
    )


def main():
    t_all = time.time()
    N_MAX = 33
    L = 17
    periods = list(range(N_MAX // 2 + 1, N_MAX + 1))  # 17..33
    # Verify exact divisibility coverage of all periods d in 1..N_MAX
    assert all(any(p % d == 0 for p in periods) for d in range(1, N_MAX + 1))
    assert min(periods) >= L

    allowed, mid_lo, mid_hi = build_L_automaton(L)
    allow_k = [None] * (L + 1)
    allow_k[L] = allowed
    for k in range(L - 1, 0, -1):
        prev = allow_k[k + 1]
        allow_k[k] = prev[0::2] | prev[1::2]

    verify_fkm_against_bruteforce(L, allowed, allow_k)

    for p in periods:
        necks = gen_all_necklaces(p, L, allowed, allow_k)
        certify_no_sink_period(p, necks, L, mid_lo, mid_hi)

    print(
        f"Certified NO sink of period <= {N_MAX} in Q; elapsed={time.time() - t_all:.2f}s",
        file=sys.stderr,
    )
    print(json.dumps({"interval": ["0", f"1/{N_MAX + 1}"]}))


if __name__ == "__main__":
    main()
