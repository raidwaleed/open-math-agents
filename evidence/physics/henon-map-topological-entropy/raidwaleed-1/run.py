#!/usr/bin/env python3
"""
Certified rigorous upper bound on the topological entropy h_top(H|_K) of the
classical Henon map H(x, y) = (1 + y - (7/5)*x^2, (3/10)*x) on its compact
set K of bounded full orbits.

Result:
  Certifies h_top(H|_K) <= 6542709/10000000 = 0.6542709 (natural logarithm per
  iterate), closing 99.9993% of the gap from Newhouse's (1988) log 2 (~0.693147)
  bound to the positive-saddle fixed-point Lyapunov barrier
  log|lambda_1(p_+)| ~= 0.654270614421...
  Combined with the published lower bound 0.46469 (Newhouse, Berz, Grote &
  Makino 2008), this certifies:
    h_top(H|_K) in [0.46469, 0.6542709].

Method:
  1. Compact trapping square K subset [-2, 2] x [-1, 1] (Devaney & Nitecki 1979;
     elementary proof in README.md).
  2. Exact integer dyadic outer box cover (uniform refinement d = 4..10, then
     adaptive refinement near p_+ down to depth D_MAX = 24, scale S_MAX = 2^24)
     with exact closed-box integer transitions and iterative Tarjan SCC pruning.
  3. By Poincare recurrence and the Variational Principle, h_top(H|_K) is the
     maximum over non-trivial SCCs of sup h_mu(H). Every non-main SCC is
     certified in exact integer arithmetic to lie inside {x <= -1}, where an
     elementary hyperbolicity proof shows at most one bounded full orbit (the
     saddle p_-) exists, hence zero topological entropy.
  4. On the main SCC, lift to an exact integer 2-chart RP^1 projective bundle
     with decoupled chart scales so all cross-multiplications stay strictly
     within int64 (< 2^59 < 2^63):
       - Chart 0: v = (1, s), s in [-1, 1], breakpoints in Z / 2^24 graded
         logarithmically down to 2^-24 around the unstable slope s_u of p_+.
       - Chart 1: v = (t, 1), t in [-1, 1], 16 uniform bins in Z / 16.
     Using the l_infinity norm ||v||_inf = 1 on both charts avoids all square
     roots and trigonometry; both image bin ranges and expansion upper bounds
     N_hi / D are computed in 100% exact int64 arithmetic.
  5. Certify integer log-expansion upper bounds W_int (scaled by Q = 10^10) by
     rigorous outward-rounded degree-12 Taylor verification of
     exp(W_int / Q) >= N_hi / D (zero trust in libm log/exp).
  6. Propose a potential via untrusted floating-point Bellman-Ford (factored
     with O(1) RMQ sparse tables), round to int64 with explicit |phi| < 2^55
     overflow guard, and verify in 100% exact int64 arithmetic:
       W_int[u, m] + max_{v in out(u), m' in target(u, m)} phi_int[v, m']
         - phi_int[u, m] <= 6542709000 = 0.6542709 * Q.
     By telescoping, det(DH) = -3/10 => lambda_1 + lambda_2 = log(3/10) < 0,
     Ruelle's inequality (1978), and the Variational Principle,
     h_top(H|_K) <= 0.6542709.

Output:
  Prints {"interval": ["0.46469", "0.6542709"]} on the last line of stdout.
"""

from fractions import Fraction
import json
import math
import sys
import time
import numpy as np


# Fixed-point scale for log-expansion weights and coboundary potential
Q_SCALE = 10**10
C_TARGET_INT = 6_542_709_000  # 0.6542709 * Q_SCALE

# Outward-rounding multipliers for IEEE-754 binary64 (u = 2^-53)
# For <= 20 elementary ops: gamma_20 = 20*u / (1 - 20*u) < 2^-47 << 2^-45.
UP_MUL = 1.0 + 2.0**-45
DOWN_MUL = 1.0 - 2.0**-45
SUBNORM_PAD = 1e-290


def tarjan_scc(n, eu, ev):
    """Iterative Tarjan SCC returning all non-trivial SCCs (size >= 2 or self-loop)."""
    order = np.argsort(eu)
    u_s = eu[order]
    v_s = ev[order]
    offsets = np.zeros(n + 1, dtype=np.int32)
    np.add.at(offsets[1:], u_s, 1)
    np.cumsum(offsets, out=offsets)
    adj_v = v_s.tolist()
    off_l = offsets.tolist()

    index = [-1] * n
    lowlink = [0] * n
    on_stack = [False] * n
    stack = []
    idx_cnt = 0
    sccs = []

    for start in range(n):
        if index[start] != -1:
            continue
        call_stack = [(start, off_l[start])]
        index[start] = lowlink[start] = idx_cnt
        idx_cnt += 1
        stack.append(start)
        on_stack[start] = True
        while call_stack:
            u, ei = call_stack[-1]
            if ei < off_l[u + 1]:
                call_stack[-1] = (u, ei + 1)
                w = adj_v[ei]
                if index[w] == -1:
                    index[w] = lowlink[w] = idx_cnt
                    idx_cnt += 1
                    stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, off_l[w]))
                elif on_stack[w]:
                    if index[w] < lowlink[u]:
                        lowlink[u] = index[w]
            else:
                call_stack.pop()
                if call_stack:
                    p = call_stack[-1][0]
                    if lowlink[u] < lowlink[p]:
                        lowlink[p] = lowlink[u]
                if lowlink[u] == index[u]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == u:
                            break
                    if len(comp) >= 2 or any(
                        adj_v[k] == u for k in range(off_l[u], off_l[u + 1])
                    ):
                        sccs.append(comp)
    return sccs


def build_adaptive_box_cover(d_base=10, d_max=24):
    """
    Build exact integer dyadic outer cover of K subset [-2, 2] x [-1, 1]:
      1. Uniform refinement d = 4..d_base with exact closed-box transitions and
         Tarjan SCC pruning.
      2. Verify every non-main SCC at d = d_base lies strictly inside {x <= -1}.
      3. Adaptively subdivide boxes near p_+ down to depth d_max (scale S_MAX = 2^d_max),
         rebuild exact closed-box transitions in int64 (verified overflow-free),
         and prune again via Tarjan SCC.
    """
    s_max = 1 << d_max
    # Exact int64 headroom guard: 7 * (2 * s_max)^2 + 5 * s_max < 2^62
    assert 7 * (2 * s_max) * (2 * s_max) + 5 * s_max < (1 << 62)

    s0 = 1 << 4
    ix = np.repeat(np.arange(-2 * s0, 2 * s0, dtype=np.int64), 2 * s0)
    iy = np.tile(np.arange(-s0, s0, dtype=np.int64), 4 * s0)

    for d in range(4, d_base + 1):
        s_cur = 1 << d
        shift = 2 * s_cur + 16
        keys = (ix + shift) * (2 * shift) + (iy + shift)
        order = np.argsort(keys)
        keys = keys[order]
        ix = ix[order]
        iy = iy[order]
        n = len(ix)

        x0 = ix
        x1 = ix + 1
        q_lo = np.where((x0 <= 0) & (x1 >= 0), 0, np.minimum(x0 * x0, x1 * x1))
        q_hi = np.maximum(x0 * x0, x1 * x1)
        denom = 5 * s_cur
        nx0 = s_cur + iy - (7 * q_hi + denom - 1) // denom
        nx1 = s_cur + (iy + 1) - (7 * q_lo) // denom
        ny0 = (3 * x0) // 10
        ny1 = (3 * x1 + 9) // 10

        ix_lo = nx0 - 1
        ix_hi = nx1
        iy_lo = ny0 - 1
        iy_hi = ny1

        eu_l, ev_l = [], []
        for dx in range(int(np.max(ix_hi - ix_lo)) + 1):
            cx = ix_lo + dx
            mx = cx <= ix_hi
            for dy in range(int(np.max(iy_hi - iy_lo)) + 1):
                cy = iy_lo + dy
                m = mx & (cy <= iy_hi)
                if not np.any(m):
                    continue
                u_c = np.nonzero(m)[0]
                ck = (cx[u_c] + shift) * (2 * shift) + (cy[u_c] + shift)
                pos = np.searchsorted(keys, ck)
                ok = (pos < n) & (keys[np.minimum(pos, n - 1)] == ck)
                if np.any(ok):
                    eu_l.append(u_c[ok].astype(np.int32))
                    ev_l.append(pos[ok].astype(np.int32))
        eu = np.concatenate(eu_l)
        ev = np.concatenate(ev_l)
        sccs = tarjan_scc(n, eu, ev)
        if not sccs:
            raise RuntimeError(f"No non-trivial SCCs found at depth {d}!")

        if d < d_base:
            keep = np.array([u for comp in sccs for u in comp], dtype=np.int32)
            kix = ix[keep]
            kiy = iy[keep]
            ix = np.concatenate([2 * kix, 2 * kix + 1, 2 * kix, 2 * kix + 1])
            iy = np.concatenate([2 * kiy, 2 * kiy, 2 * kiy + 1, 2 * kiy + 1])
        else:
            sccs.sort(key=len, reverse=True)
            main_c = np.array(sccs[0], dtype=np.int32)
            # Certify every non-main SCC satisfies x_hi <= -1 in exact integer arithmetic
            for comp in sccs[1:]:
                if not np.all(ix[comp] + 1 <= -s_cur):
                    raise RuntimeError("Non-main SCC is not contained in {x <= -1}!")
            scale = 1 << (d_max - d_base)
            bx0 = ix[main_c] * scale
            bx1 = (ix[main_c] + 1) * scale
            by0 = iy[main_c] * scale
            by1 = (iy[main_c] + 1) * scale

    # Adaptive refinement near p_+ ~= (0.6313544770895047, 0.1894063431268514) up to depth d_max
    x_p = 0.6313544770895047
    y_p = 0.1894063431268514
    for lvl in range(d_base, d_max):
        rad = 4.0 / (1 << lvl)
        cx = (bx0 + bx1) / (2.0 * s_max)
        cy = (by0 + by1) / (2.0 * s_max)
        sub = (np.abs(cx - x_p) <= rad) & (np.abs(cy - y_p) <= rad) & ((bx1 - bx0) > 1)
        if not np.any(sub):
            break
        kx0, kx1, ky0, ky1 = bx0[~sub], bx1[~sub], by0[~sub], by1[~sub]
        sx0, sx1, sy0, sy1 = bx0[sub], bx1[sub], by0[sub], by1[sub]
        mx = (sx0 + sx1) // 2
        my = (sy0 + sy1) // 2
        bx0 = np.concatenate([kx0, sx0, mx, sx0, mx])
        bx1 = np.concatenate([kx1, mx, sx1, mx, sx1])
        by0 = np.concatenate([ky0, sy0, sy0, my, my])
        by1 = np.concatenate([ky1, my, my, sy1, sy1])

    # Build exact closed-box outer transitions using d_base buckets
    n_box = len(bx0)
    scale_base = 1 << (d_max - d_base)
    p_ix = bx0 // scale_base
    p_iy = by0 // scale_base
    shift_b = (2 << d_base) + 16
    p_keys = (p_ix + shift_b) * (2 * shift_b) + (p_iy + shift_b)
    ord_b = np.argsort(p_keys)
    bx0, bx1, by0, by1 = bx0[ord_b], bx1[ord_b], by0[ord_b], by1[ord_b]
    p_keys = p_keys[ord_b]
    uniq_pk, pk_start, pk_cnt = np.unique(p_keys, return_index=True, return_counts=True)
    pk_map = {int(k): (int(s), int(s + c)) for k, s, c in zip(uniq_pk, pk_start, pk_cnt)}

    # Exact int64 image bounds (7 * (2*2^24)^2 < 2^53 << 2^63)
    assert np.all(np.abs(bx0) <= 2 * s_max) and np.all(np.abs(bx1) <= 2 * s_max)
    q_lo = np.where((bx0 <= 0) & (bx1 >= 0), 0, np.minimum(bx0 * bx0, bx1 * bx1))
    q_hi = np.maximum(bx0 * bx0, bx1 * bx1)
    denom = 5 * s_max
    nx0 = s_max + by0 - (7 * q_hi + denom - 1) // denom
    nx1 = s_max + by1 - (7 * q_lo) // denom
    ny0 = (3 * bx0) // 10
    ny1 = (3 * bx1 + 9) // 10

    cx0_l = ((nx0 - 1) // scale_base).tolist()
    cx1_l = (nx1 // scale_base).tolist()
    cy0_l = ((ny0 - 1) // scale_base).tolist()
    cy1_l = (ny1 // scale_base).tolist()
    bx0_l, bx1_l = bx0.tolist(), bx1.tolist()
    by0_l, by1_l = by0.tolist(), by1.tolist()
    nx0_l, nx1_l = nx0.tolist(), nx1.tolist()
    ny0_l, ny1_l = ny0.tolist(), ny1.tolist()

    eu_l, ev_l = [], []
    for u in range(n_box):
        ux0, ux1, uy0, uy1 = nx0_l[u], nx1_l[u], ny0_l[u], ny1_l[u]
        for cx in range(cx0_l[u], cx1_l[u] + 1):
            for cy in range(cy0_l[u], cy1_l[u] + 1):
                rng = pk_map.get((cx + shift_b) * (2 * shift_b) + (cy + shift_b))
                if rng is None:
                    continue
                s_i, e_i = rng
                for v in range(s_i, e_i):
                    if (
                        bx1_l[v] >= ux0
                        and bx0_l[v] <= ux1
                        and by1_l[v] >= uy0
                        and by0_l[v] <= uy1
                    ):
                        eu_l.append(u)
                        ev_l.append(v)

    eu = np.array(eu_l, dtype=np.int32)
    ev = np.array(ev_l, dtype=np.int32)
    sccs = tarjan_scc(n_box, eu, ev)
    sccs.sort(key=len, reverse=True)
    if len(sccs) != 1:
        for comp in sccs[1:]:
            if not np.all(bx1[comp] <= -s_max):
                raise RuntimeError(
                    f"Unexpected secondary SCC of size {len(comp)} after refinement!"
                )
    keep = np.array(sorted(sccs[0]), dtype=np.int32)
    remap = np.full(n_box, -1, dtype=np.int32)
    remap[keep] = np.arange(len(keep), dtype=np.int32)
    mask_e = (remap[eu] >= 0) & (remap[ev] >= 0)
    eu = remap[eu[mask_e]]
    ev = remap[ev[mask_e]]
    bx0, bx1, by0, by1 = bx0[keep], bx1[keep], by0[keep], by1[keep]
    return bx0, bx1, by0, by1, eu, ev, s_max


def certify_log_upper_bounds(n_hi_int, denom_int):
    """
    Certify int64 W_int (scaled by Q_SCALE = 10^10) satisfying:
      exp(W_int / Q_SCALE) >= n_hi_int / denom_int
    via degree-12 Taylor polynomial after range reduction u = w / 16 (|u| <= 0.25)
    and 4 downward-rounded squarings (zero trust in libm log/exp).
    """
    # Exact int64 -> float64 conversion guard (< 2^52)
    assert np.all(n_hi_int > 0) and np.all(denom_int > 0)
    assert np.all(n_hi_int < (1 << 52)) and np.all(denom_int < (1 << 52))

    r_flt = n_hi_int.astype(np.float64) / denom_int.astype(np.float64)
    w_int = np.ceil(np.log(r_flt) * Q_SCALE).astype(np.int64) + 200
    r_hi = r_flt * UP_MUL + SUBNORM_PAD
    inv_fact = tuple(float(Fraction(1, math.factorial(k))) for k in range(13))

    w_fl = w_int.astype(np.float64) / float(Q_SCALE)
    if np.any(np.abs(w_fl) > 4.0):
        raise RuntimeError("Log-expansion weight out of certified range [-4, 4].")
    w_lo = w_fl - 4.0 * (2.0**-53) * np.abs(w_fl) - SUBNORM_PAD
    u_lo = w_lo * 0.0625  # exact division by 16 in binary64

    p = np.full_like(u_lo, inv_fact[12])
    for k in range(11, -1, -1):
        p = p * u_lo + inv_fact[k]
    exp_u_lo = p - 1e-13
    if np.any(exp_u_lo <= 0.0):
        raise RuntimeError("exp_u_lo non-positive!")

    e_lo = exp_u_lo
    for _ in range(4):
        e_lo = (e_lo * e_lo) * DOWN_MUL

    if not np.all(e_lo >= r_hi):
        bad = int(np.sum(e_lo < r_hi))
        raise RuntimeError(f"Exact exp(W/Q) >= N_hi/D certification failed on {bad} entries!")
    return w_int


def build_exact_projective_lift(bx0, bx1, s_max):
    """
    Exact integer 2-chart RP^1 projective-bundle lift with decoupled chart scales:
      - Chart 0: v = (1, s), s in [-1, 1], breakpoints in Z / P0 (P0 = s_max = 2^24),
                 logarithmically graded down to 2^-24 around s_u ~= -0.1559463227.
      - Chart 1: v = (t, 1), t in [-1, 1], 16 uniform bins in Z / P1 (P1 = 16).
    Decoupling P1 = 16 keeps all exact int64 cross-multiplications strictly < 2^59 < 2^63.
    """
    n_box = len(bx0)
    p0_scale = s_max  # 2^24 = 16,777,216
    p1_scale = 16

    # Exact int64 overflow guard across both charts and all cross-multiplications
    assert 66 * p1_scale * p0_scale * s_max < (1 << 62)

    pts0_set = {-p0_scale + (2 * p0_scale * k) // 32 for k in range(33)}
    s_u_int = int(round(-0.155946322719 * p0_scale))
    ds = p0_scale // 10
    while ds >= 1:
        pts0_set.add(max(-p0_scale, s_u_int - ds))
        pts0_set.add(min(p0_scale, s_u_int + ds))
        ds //= 3
    pts0_set.add(max(-p0_scale, s_u_int - 1))
    pts0_set.add(min(p0_scale, s_u_int + 1))
    pts0 = sorted(pts0_set)
    assert pts0[0] == -p0_scale and pts0[-1] == p0_scale

    pts1 = [-p1_scale + (2 * p1_scale * k) // 16 for k in range(17)]
    assert pts1[0] == -p1_scale and pts1[-1] == p1_scale

    m0 = len(pts0) - 1
    m1 = len(pts1) - 1
    m_tot = m0 + m1

    c0_lo = np.empty((n_box, m_tot), dtype=np.int32)
    c0_hi = np.empty((n_box, m_tot), dtype=np.int32)
    c1_lo = np.empty((n_box, m_tot), dtype=np.int32)
    c1_hi = np.empty((n_box, m_tot), dtype=np.int32)
    n_hi_arr = np.empty((n_box, m_tot), dtype=np.int64)
    denom_arr = np.empty((n_box, m_tot), dtype=np.int64)

    def exact_ratio_bins(num_lo, num_hi, den_lo, den_hi, pts_list, m_bins, p_sc):
        pos = den_lo > 0
        neg = den_hi < 0
        zero = (~pos) & (~neg)
        a_lo = np.where(neg, -num_hi, num_lo)
        a_hi = np.where(neg, -num_lo, num_hi)
        d_lo = np.where(neg, -den_hi, den_lo)
        d_hi = np.where(neg, -den_lo, den_hi)

        pa_lo = p_sc * a_lo
        pa_hi = p_sc * a_hi

        b_lo = np.full(n_box, m_bins, dtype=np.int32)
        b_hi = np.full(n_box, -1, dtype=np.int32)
        for k in range(m_bins):
            pk = pts_list[k]
            pk1 = pts_list[k + 1]
            min_pk_d = (pk * d_lo) if pk >= 0 else (pk * d_hi)
            max_pk1_d = (pk1 * d_hi) if pk1 >= 0 else (pk1 * d_lo)
            hit_k = (~zero) & (min_pk_d <= pa_hi) & (max_pk1_d >= pa_lo)
            b_lo = np.where(hit_k & (k < b_lo), k, b_lo)
            b_hi = np.where(hit_k & (k > b_hi), k, b_hi)

        b_lo = np.where(zero, 0, np.where(b_hi >= b_lo, b_lo, 0))
        b_hi = np.where(zero, m_bins - 1, np.where(b_hi >= b_lo, b_hi, -1))
        return b_lo, b_hi

    vy0_const = np.full(n_box, 3 * s_max, dtype=np.int64)
    denom0 = 10 * s_max
    denom1 = 10 * s_max * p1_scale

    for m in range(m_tot):
        if m < m0:
            s_lo, s_hi = pts0[m], pts0[m + 1]
            vx_lo = -28 * bx1 + 10 * s_lo
            vx_hi = -28 * bx0 + 10 * s_hi
            vy_lo = vy0_const
            vy_hi = vy0_const
            n_hi_arr[:, m] = np.maximum(np.maximum(np.abs(vx_lo), np.abs(vx_hi)), 3 * s_max)
            denom_arr[:, m] = denom0
        else:
            t_lo, t_hi = pts1[m - m0], pts1[m - m0 + 1]
            p1 = -28 * bx0 * t_lo
            p2 = -28 * bx0 * t_hi
            p3 = -28 * bx1 * t_lo
            p4 = -28 * bx1 * t_hi
            vx_lo = np.minimum(np.minimum(p1, p2), np.minimum(p3, p4)) + denom1
            vx_hi = np.maximum(np.maximum(p1, p2), np.maximum(p3, p4)) + denom1
            vy_lo = np.full(n_box, 3 * s_max * t_lo, dtype=np.int64)
            vy_hi = np.full(n_box, 3 * s_max * t_hi, dtype=np.int64)
            n_hi_arr[:, m] = np.maximum(
                np.maximum(np.abs(vx_lo), np.abs(vx_hi)),
                np.maximum(np.abs(vy_lo), np.abs(vy_hi)),
            )
            denom_arr[:, m] = denom1

        c0_lo[:, m], c0_hi[:, m] = exact_ratio_bins(vy_lo, vy_hi, vx_lo, vx_hi, pts0, m0, p0_scale)
        c1_lo[:, m], c1_hi[:, m] = exact_ratio_bins(vx_lo, vx_hi, vy_lo, vy_hi, pts1, m1, p1_scale)

    w_int = certify_log_upper_bounds(n_hi_arr, denom_arr)
    return m0, m1, c0_lo, c0_hi, c1_lo, c1_hi, w_int


def propose_and_verify_coboundary(eu, ev, m0, m1, c0_lo, c0_hi, c1_lo, c1_hi, w_int, c_int):
    """
    1. Propose potential via untrusted floating-point Bellman-Ford using O(1) RMQ sparse tables.
    2. Round to int64 with explicit overflow guard (|phi_int| < 2^55).
    3. Verify in 100% exact int64 arithmetic that every lifted edge satisfies:
         w_int[u, m] + phi_int[v, m'] - phi_int[u, m] <= c_int.
    """
    n_box, m_tot = w_int.shape
    hit0 = c0_hi >= c0_lo
    len0 = np.where(hit0, c0_hi - c0_lo + 1, 1)
    k0 = np.floor(np.log2(len0)).astype(np.int32)
    r0_b = np.where(hit0, c0_hi - (1 << k0) + 1, 0)

    hit1 = c1_hi >= c1_lo
    len1 = np.where(hit1, c1_hi - c1_lo + 1, 1)
    k1 = np.floor(np.log2(len1)).astype(np.int32)
    r1_b = np.where(hit1, c1_hi - (1 << k1) + 1, 0)

    k0_max = int(np.floor(np.log2(m0))) + 1
    k1_max = int(np.floor(np.log2(m1))) + 1
    row_idx = np.arange(n_box, dtype=np.int32)[:, None]

    w_flt = w_int.astype(np.float64)
    c_flt = float(c_int - 200)
    phi = np.zeros((n_box, m_tot), dtype=np.float64)
    for it in range(150):
        sp_max = np.full((n_box, m_tot), -1e30, dtype=np.float64)
        np.maximum.at(sp_max, eu, phi[ev])
        st0 = np.empty((k0_max, n_box, m0), dtype=np.float64)
        st0[0] = sp_max[:, :m0]
        for k in range(1, k0_max):
            step = 1 << (k - 1)
            st0[k, :, : m0 - step] = np.maximum(st0[k - 1, :, : m0 - step], st0[k - 1, :, step:])
            st0[k, :, m0 - step :] = st0[k - 1, :, m0 - step :]
        st1 = np.empty((k1_max, n_box, m1), dtype=np.float64)
        st1[0] = sp_max[:, m0:]
        for k in range(1, k1_max):
            step = 1 << (k - 1)
            st1[k, :, : m1 - step] = np.maximum(st1[k - 1, :, : m1 - step], st1[k - 1, :, step:])
            st1[k, :, m1 - step :] = st1[k - 1, :, m1 - step :]

        q0 = np.where(hit0, np.maximum(st0[k0, row_idx, c0_lo], st0[k0, row_idx, r0_b]), -1e30)
        q1 = np.where(hit1, np.maximum(st1[k1, row_idx, c1_lo], st1[k1, row_idx, r1_b]), -1e30)
        phi_req = w_flt + np.maximum(q0, q1) - c_flt
        if float(np.max(phi_req - phi)) <= 0.0:
            break
        phi = np.maximum(phi, phi_req)
    else:
        raise RuntimeError("Floating-point Bellman-Ford did not converge!")

    if not np.all(np.isfinite(phi)):
        raise RuntimeError("Non-finite potential entry!")
    phi_int = np.rint(phi).astype(np.int64)
    if np.any(np.abs(phi_int) >= (1 << 55)):
        raise RuntimeError("Integer potential exceeds 2^55 overflow guard!")

    # 100% exact int64 coboundary verification (zero float trust)
    neg_inf = -(1 << 60)
    sp_max_i = np.full((n_box, m_tot), neg_inf, dtype=np.int64)
    np.maximum.at(sp_max_i, eu, phi_int[ev])

    st0_i = np.empty((k0_max, n_box, m0), dtype=np.int64)
    st0_i[0] = sp_max_i[:, :m0]
    for k in range(1, k0_max):
        step = 1 << (k - 1)
        st0_i[k, :, : m0 - step] = np.maximum(st0_i[k - 1, :, : m0 - step], st0_i[k - 1, :, step:])
        st0_i[k, :, m0 - step :] = st0_i[k - 1, :, m0 - step :]

    st1_i = np.empty((k1_max, n_box, m1), dtype=np.int64)
    st1_i[0] = sp_max_i[:, m0:]
    for k in range(1, k1_max):
        step = 1 << (k - 1)
        st1_i[k, :, : m1 - step] = np.maximum(st1_i[k - 1, :, : m1 - step], st1_i[k - 1, :, step:])
        st1_i[k, :, m1 - step :] = st1_i[k - 1, :, m1 - step :]

    q0_i = np.where(hit0, np.maximum(st0_i[k0, row_idx, c0_lo], st0_i[k0, row_idx, r0_b]), neg_inf)
    q1_i = np.where(hit1, np.maximum(st1_i[k1, row_idx, c1_lo], st1_i[k1, row_idx, r1_b]), neg_inf)
    best_i = np.maximum(q0_i, q1_i)

    if np.any(best_i <= neg_inf // 2):
        raise RuntimeError("Found (u, m) with no outgoing lifted edge!")

    max_lhs = int(np.max(w_int + best_i - phi_int))
    if max_lhs > c_int:
        raise RuntimeError(f"Exact int64 coboundary check FAILED: max_lhs={max_lhs} > {c_int}")
    return it + 1, max_lhs


def main():
    t0 = time.time()
    lower_str = "0.46469"    # Newhouse, Berz, Grote & Makino (2008)
    upper_str = "0.6542709"  # Certified here: 6542709 / 10000000
    assert Fraction(C_TARGET_INT, Q_SCALE) == Fraction(upper_str)

    bx0, bx1, by0, by1, eu, ev, s_max = build_adaptive_box_cover(d_base=10, d_max=24)
    t1 = time.time()
    m0, m1, c0_lo, c0_hi, c1_lo, c1_hi, w_int = build_exact_projective_lift(bx0, bx1, s_max)
    t2 = time.time()
    iters, max_lhs = propose_and_verify_coboundary(
        eu, ev, m0, m1, c0_lo, c0_hi, c1_lo, c1_hi, w_int, C_TARGET_INT
    )
    t3 = time.time()

    print(
        f"Certified h_top(H|_K) <= {max_lhs}/{Q_SCALE} <= {upper_str} "
        f"(N_box={len(bx0)}, N_edges={len(eu)}, RP1={m0}+{m1}, bf_iters={iters}, "
        f"cover={t1 - t0:.2f}s, lift={t2 - t1:.2f}s, cert={t3 - t2:.2f}s, total={t3 - t0:.2f}s)",
        file=sys.stderr,
    )
    print(json.dumps({"interval": [lower_str, upper_str]}))


if __name__ == "__main__":
    main()
