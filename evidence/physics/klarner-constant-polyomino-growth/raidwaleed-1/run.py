#!/usr/bin/env python3
"""Certified upper bound for Klarner's constant (square-lattice polyomino growth constant).

Proves lambda <= 4.2665 using a closed finite system of exact frontier-splitting
convolution recurrences on local (Q, D) patterns (active frontier Q and known-dead
cells D inside a finite Euclidean window up to D4 and translation symmetry), paired
with an exact arbitrary-precision integer verification of a rational supersolution
P_s(z, y) <= y_s for all s = 0, ..., M-1 at z = 10000/42665.

Paired with the refereed lower bound lambda > 4 (Barequet, Rote, and Shalah,
Commun. ACM 59(7), 2016, 88-95), this certifies lambda in [4, 4.2665].
"""
import json
import math
import time
from fractions import Fraction
import numpy as np

# Problem target: certify lambda <= HI_STR, paired with refereed lower bound LO_STR = "4"
LO_STR = "4"
HI_STR = "4.2665"

# Automaton parameters:
# - Euclidean dead-cell window radius^2 = 18 (61 cells, all within [-4, 4]^2)
# - Per-|Q| dead-cell truncation radii^2: 18 (|Q|=1), 17 (|Q|=2), 16 (|Q|=3), 13 (|Q|=4)
# - Per-|Q| active-frontier bounding radii^2: 0 (|Q|=1), 4 (|Q|=2,3), 2 (|Q|=4)
# - Maximum frontier size q_max = 4, furthest-vertex Q1 split, 1-unknown in-place expansion depth = 1
MAX_R2D = 18
R2D_BY_Q = (0, 18, 17, 16, 13)
R2Q_BY_Q = (0, 0, 4, 4, 2)
Q_MAX = 4
MAX_1UNK_DEPTH = 1

# Exact fixed polyomino counts A(1..7) (OEIS A001168) for small-n domination sanity check
KNOWN_A = (1, 2, 6, 19, 63, 216, 760)

# 13x13 bitboard covering integer coordinates x, y in [-6, 6]
B = 13
BOFF = 6
FULL_BOX = (1 << (B * B)) - 1
NOT_Y_MIN = 0
NOT_Y_MAX = 0
BORDER = 0
for _x in range(-BOFF, BOFF + 1):
    for _y in range(-BOFF, BOFF + 1):
        _bit = 1 << ((_x + BOFF) * B + (_y + BOFF))
        if _y != -BOFF:
            NOT_Y_MIN |= _bit
        if _y != BOFF:
            NOT_Y_MAX |= _bit
        if abs(_x) == BOFF or abs(_y) == BOFF:
            BORDER |= _bit

BOX_PTS = tuple((x, y) for x in range(-BOFF, BOFF + 1) for y in range(-BOFF, BOFF + 1))


def apply_sym(x: int, y: int, s: int) -> tuple[int, int]:
    """Apply the s-th element of the dihedral group D4 (0 <= s < 8) to (x, y)."""
    if s & 4:
        x, y = y, x
    if s & 1:
        x = -x
    if s & 2:
        y = -y
    return x, y


def build_automaton():
    """Programmatically construct the closed finite frontier-splitting recurrence system."""
    t0 = time.perf_counter()
    _B = B
    _BOFF = BOFF
    _FULL = FULL_BOX
    _NYMIN = NOT_Y_MIN
    _NYMAX = NOT_Y_MAX
    _BORDER = BORDER
    _BOX_PTS = BOX_PTS

    # Build finite window W = {(x, y) in Z^2 : x^2 + y^2 <= MAX_R2D} with (0,0) at index 0
    W = [(0, 0)]
    rw = int(math.isqrt(MAX_R2D))
    for x in range(-rw, rw + 1):
        for y in range(-rw, rw + 1):
            if (x != 0 or y != 0) and x * x + y * y <= MAX_R2D:
                W.append((x, y))
    nw = len(W)
    w_index = {pt: i for i, pt in enumerate(W)}
    w_box_bit = [1 << ((x + _BOFF) * _B + (y + _BOFF)) for x, y in W]

    # Precompute D4 symmetry lookup tables in 9-bit chunks
    chunk = 9
    ch_mask = (1 << chunk) - 1
    sym_map = [[w_index[apply_sym(x, y, s)] for x, y in W] for s in range(8)]
    n_chunks = (nw + chunk - 1) // chunk
    sym_chunk = []
    for s in range(8):
        s_tbl = []
        for ch in range(n_chunks):
            base = ch * chunk
            lim = min(chunk, nw - base)
            bits = [1 << sym_map[s][base + k] for k in range(lim)]
            tbl = [0] * (1 << lim)
            for m in range(1, 1 << lim):
                lsb = m & -m
                tbl[m] = tbl[m ^ lsb] | bits[lsb.bit_length() - 1]
            s_tbl.append(tbl)
        sym_chunk.append(tuple(s_tbl))
    sym_chunk = tuple(sym_chunk)

    # W-mask -> 13x13 box bitboard lookup tables
    w_chunk_to_box = []
    for ch in range(n_chunks):
        base = ch * chunk
        lim = min(chunk, nw - base)
        bits = [w_box_bit[base + k] for k in range(lim)]
        tbl = [0] * (1 << lim)
        for m in range(1, 1 << lim):
            lsb = m & -m
            tbl[m] = tbl[m ^ lsb] | bits[lsb.bit_length() - 1]
        w_chunk_to_box.append(tbl)
    w_chunk_to_box = tuple(w_chunk_to_box)

    # Relative row lookup tables for fast shifted box -> W conversion
    row_w = 2 * rw + 1
    rel_row_tbl = []
    for dx in range(-rw, rw + 1):
        bits = [0] * row_w
        for k in range(row_w):
            dy = k - rw
            wi = w_index.get((dx, dy))
            if wi is not None:
                bits[k] = 1 << wi
        tbl = [0] * (1 << row_w)
        for m in range(1, 1 << row_w):
            lsb = m & -m
            tbl[m] = tbl[m ^ lsb] | bits[lsb.bit_length() - 1]
        rel_row_tbl.append(tbl)
    rel_row_tbl = tuple(rel_row_tbl)

    shift_r = 5
    box_in_r2d_mask = {}
    box_in_r2q_mask = {}
    box_row_ops = {}
    unique_r2d = set(R2D_BY_Q[1 : Q_MAX + 1])
    unique_r2q = set(R2Q_BY_Q[1 : Q_MAX + 1])

    for tx in range(-shift_r, shift_r + 1):
        for ty in range(-shift_r, shift_r + 1):
            ops = []
            for dx in range(-rw, rw + 1):
                gx = tx + dx
                if gx < -_BOFF or gx > _BOFF:
                    continue
                gy_lo = max(-_BOFF, ty - rw)
                gy_hi = min(_BOFF, ty + rw)
                if gy_lo > gy_hi:
                    continue
                b_shift = (gx + _BOFF) * _B + (gy_lo + _BOFF)
                b_mask = (1 << (gy_hi - gy_lo + 1)) - 1
                k_shift = gy_lo - (ty - rw)
                ops.append((b_shift, b_mask, k_shift, rel_row_tbl[dx + rw]))
            box_row_ops[(tx, ty)] = tuple(ops)

            for r2lim in unique_r2d:
                mm = 0
                for bi, (x, y) in enumerate(_BOX_PTS):
                    dx, dy = x - tx, y - ty
                    if dx * dx + dy * dy <= r2lim:
                        mm |= 1 << bi
                box_in_r2d_mask[(tx, ty, r2lim)] = mm
            for r2lim in unique_r2q:
                mm = 0
                for bi, (x, y) in enumerate(_BOX_PTS):
                    dx, dy = x - tx, y - ty
                    if dx * dx + dy * dy <= r2lim:
                        mm |= 1 << bi
                box_in_r2q_mask[(tx, ty, r2lim)] = mm

    bit_nbhd = tuple(
        (((1 << bi) << 1) & _NYMIN)
        | (((1 << bi) >> 1) & _NYMAX)
        | (((1 << bi) << _B) & _FULL)
        | ((1 << bi) >> _B)
        for bi in range(_B * _B)
    )
    box_r2 = tuple(x * x + y * y for x, y in _BOX_PTS)

    def w_to_box(wm: int) -> int:
        res = 0
        for ch in range(n_chunks):
            b = (wm >> (ch * chunk)) & ch_mask
            if b:
                res |= w_chunk_to_box[ch][b]
        return res

    def canon_wd(qm: int, dm: int) -> int:
        best = (qm << nw) | dm
        q_chs = [(qm >> (ch * chunk)) & ch_mask for ch in range(n_chunks)]
        d_chs = [(dm >> (ch * chunk)) & ch_mask for ch in range(n_chunks)]
        for s in range(1, 8):
            stbl = sym_chunk[s]
            nq = 0
            nd = 0
            for ch in range(n_chunks):
                qb = q_chs[ch]
                if qb:
                    nq |= stbl[ch][qb]
                db = d_chs[ch]
                if db:
                    nd |= stbl[ch][db]
            cand = (nq << nw) | nd
            if cand < best:
                best = cand
        return best

    def box_to_w_fast(bm: int, ops) -> int:
        res = 0
        for b_shift, b_mask, k_shift, tbl in ops:
            v = (bm >> b_shift) & b_mask
            if v:
                res |= tbl[v << k_shift]
        return res

    def fits_and_canon(q_box: int, d_box: int) -> int:
        nq = q_box.bit_count()
        if nq > Q_MAX:
            return -1
        r2q_lim = R2Q_BY_Q[nq]
        r2d_lim = R2D_BY_Q[nq]

        q_pts = []
        tmp = q_box
        while tmp:
            lsb = tmp & -tmp
            q_pts.append(_BOX_PTS[lsb.bit_length() - 1])
            tmp ^= lsb

        if nq == 1:
            t = q_pts[0]
            tx, ty = t
            d_keep = d_box & box_in_r2d_mask[(tx, ty, r2d_lim)]
            return canon_wd(1, box_to_w_fast(d_keep, box_row_ops[t]))

        sx = 0
        sy = 0
        for px, py in q_pts:
            sx += px
            sy += py
        cx = int(math.floor(sx / nq + 0.5))
        cy = int(math.floor(sy / nq + 0.5))

        best_mr2 = 999
        best_dcnt = -1
        best_ts = []
        seen = set()

        for t in q_pts:
            if t in seen:
                continue
            seen.add(t)
            tx, ty = t
            if abs(tx) > shift_r or abs(ty) > shift_r:
                continue
            if q_box & ~box_in_r2q_mask[(tx, ty, r2q_lim)]:
                continue
            mr2 = 0
            for px, py in q_pts:
                r2 = (px - tx) * (px - tx) + (py - ty) * (py - ty)
                if r2 > mr2:
                    mr2 = r2
            if mr2 > best_mr2:
                continue
            d_keep = d_box & box_in_r2d_mask[(tx, ty, r2d_lim)]
            dcnt = d_keep.bit_count()
            if mr2 < best_mr2 or dcnt > best_dcnt:
                best_mr2 = mr2
                best_dcnt = dcnt
                best_ts = [(t, d_keep)]
            elif dcnt == best_dcnt:
                best_ts.append((t, d_keep))

        for dx in (-1, 0, 1):
            tx = cx + dx
            if abs(tx) > shift_r:
                continue
            for dy in (-1, 0, 1):
                ty = cy + dy
                if abs(ty) > shift_r:
                    continue
                t = (tx, ty)
                if t in seen:
                    continue
                seen.add(t)
                if q_box & ~box_in_r2q_mask[(tx, ty, r2q_lim)]:
                    continue
                mr2 = 0
                for px, py in q_pts:
                    r2 = (px - tx) * (px - tx) + (py - ty) * (py - ty)
                    if r2 > mr2:
                        mr2 = r2
                if mr2 > best_mr2:
                    continue
                d_keep = d_box & box_in_r2d_mask[(tx, ty, r2d_lim)]
                dcnt = d_keep.bit_count()
                if mr2 < best_mr2 or dcnt > best_dcnt:
                    best_mr2 = mr2
                    best_dcnt = dcnt
                    best_ts = [(t, d_keep)]
                elif dcnt == best_dcnt:
                    best_ts.append((t, d_keep))

        if not best_ts:
            return -1

        best_key = -1
        for t, d_keep in best_ts:
            ops = box_row_ops[t]
            key = canon_wd(box_to_w_fast(q_box, ops), box_to_w_fast(d_keep, ops))
            if best_key < 0 or key < best_key:
                best_key = key
        return best_key

    state_id = {}
    states = []

    def get_id(key: int) -> int:
        sid = state_id.get(key)
        if sid is None:
            sid = len(states)
            state_id[key] = sid
            states.append(key)
        return sid

    # Initial state s = 0: lex-min cell at (0,0), all W-cells with y < 0 or (y == 0 and x < 0) dead
    q0_box = 1 << (_BOFF * _B + _BOFF)
    d0_box = 0
    for i, (x, y) in enumerate(W):
        if y < 0 or (y == 0 and x < 0):
            d0_box |= w_box_bit[i]
    init_key = fits_and_canon(q0_box, d0_box)
    assert init_key >= 0
    get_id(init_key)

    def peel_free(q_box: int, d_box: int) -> tuple[int, int, int]:
        # Runtime check: Q and D stay strictly in the interior (-6, 6)^2 of the 13x13 box
        assert not ((q_box | d_box) & _BORDER), "Box boundary touched!"

        # Rule 2 (Exact enclosed-pocket filling): any cell unreachable in B \ D from Q U BORDER
        # lies in a finite component of Z^2 \ D disjoint from Q, so cannot lie in R.
        if d_box.bit_count() >= 4:
            inv_d = _FULL ^ d_box
            reach = (_BORDER | q_box) & inv_d
            while True:
                nb = ((reach << 1) & _NYMIN) | ((reach >> 1) & _NYMAX) | ((reach << _B) & _FULL) | (reach >> _B)
                nxt = reach | (nb & inv_d)
                if nxt == reach:
                    break
                reach = nxt
            d_box |= _FULL ^ reach

        # Rule 3a (Exact 0-unknown elimination): vertices of Q with all 4 neighbors in Q U D
        zadd = 0
        while q_box:
            not_known = _FULL ^ (q_box | d_box)
            tmp = q_box
            peeled = 0
            while tmp:
                lsb = tmp & -tmp
                if not (bit_nbhd[lsb.bit_length() - 1] & not_known):
                    peeled |= lsb
                tmp ^= lsb
            if not peeled:
                break
            zadd += peeled.bit_count()
            q_box ^= peeled
            d_box |= peeled
        return q_box, d_box, zadd

    def expand_node(q_box: int, d_box: int, depth1: int):
        q_box, d_box, zadd = peel_free(q_box, d_box)
        if not q_box:
            return [(zadd, ())]
        key = fits_and_canon(q_box, d_box)
        if key >= 0:
            return [(zadd, (get_id(key),))]

        # Rule 3b (Exact 1-unknown in-place expansion before splitting, up to depth 1)
        if depth1 < MAX_1UNK_DEPTH:
            not_known = _FULL ^ (q_box | d_box)
            tmp = q_box
            pick_bit = 0
            pick_u = 0
            while tmp:
                lsb = tmp & -tmp
                u = bit_nbhd[lsb.bit_length() - 1] & not_known
                if u.bit_count() == 1:
                    pick_bit = lsb
                    pick_u = u
                    break
                tmp ^= lsb
            if pick_bit:
                q_base = q_box ^ pick_bit
                d_base = d_box | pick_bit
                r0 = expand_node(q_base, d_base | pick_u, depth1 + 1)
                r1 = expand_node(q_base | pick_u, d_base, depth1 + 1)
                out = []
                for z0, c0 in r0:
                    out.append((zadd + 1 + z0, c0))
                for z1, c1 in r1:
                    out.append((zadd + 1 + z1, c1))
                return out

        # Rule 4 (Symmetric shortest-path Voronoi frontier-splitting inequality):
        # Split off the vertex furthest (max sum of squared distances) from Q as Q1, rest as Q2.
        q_bits = []
        q_pts = []
        tmp = q_box
        while tmp:
            lsb = tmp & -tmp
            q_bits.append(lsb)
            q_pts.append(_BOX_PTS[lsb.bit_length() - 1])
            tmp ^= lsb
        nq = len(q_bits)
        best_i = 0
        best_sc = -1
        for i in range(nq):
            px, py = q_pts[i]
            sc = 0
            for j in range(nq):
                dx = px - q_pts[j][0]
                dy = py - q_pts[j][1]
                sc += dx * dx + dy * dy
            if sc > best_sc:
                best_sc = sc
                best_i = i
        q1 = q_bits[best_i]
        q2 = q_box ^ q1

        nq1 = ((q1 << 1) & _NYMIN) | ((q1 >> 1) & _NYMAX) | ((q1 << _B) & _FULL) | (q1 >> _B)
        nq2 = ((q2 << 1) & _NYMIN) | ((q2 >> 1) & _NYMAX) | ((q2 << _B) & _FULL) | (q2 >> _B)
        d1 = d_box | q2 | (nq2 & ~(q1 | nq1 | q2))
        d2 = d_box | q1 | (nq1 & ~q2)

        r1 = expand_node(q1, d1, depth1)
        r2 = expand_node(q2, d2, depth1)
        out = []
        for za, ca in r1:
            for zb, cb in r2:
                out.append((zadd + za + zb, ca + cb))
        return out

    w_mask_all = (1 << nw) - 1
    trans = []
    head = 0
    while head < len(states):
        key = states[head]
        head += 1
        qm = key >> nw
        dm = key & w_mask_all
        q_box = w_to_box(qm)
        d_box = w_to_box(dm)
        not_known = _FULL ^ (q_box | d_box)

        # Rule 1 (Exact vertex expansion): pick v in Q with fewest unknown neighbors (tie: smallest r^2)
        best_bit = 0
        best_u = 0
        best_unk = 10
        best_r2 = 999
        tmp = q_box
        while tmp:
            lsb = tmp & -tmp
            bi = lsb.bit_length() - 1
            u = bit_nbhd[bi] & not_known
            unk = u.bit_count()
            r2 = box_r2[bi]
            if unk < best_unk or (unk == best_unk and r2 < best_r2):
                best_unk = unk
                best_r2 = r2
                best_bit = lsb
                best_u = u
            tmp ^= lsb

        u_bits = []
        tmp = best_u
        while tmp:
            lsb = tmp & -tmp
            u_bits.append(lsb)
            tmp ^= lsb

        nu = len(u_bits)
        q_rem = q_box ^ best_bit
        d_base = d_box | best_bit
        prods = []
        for mask in range(1 << nu):
            q2 = q_rem
            d2 = d_base
            for b in range(nu):
                if (mask >> b) & 1:
                    q2 |= u_bits[b]
                else:
                    d2 |= u_bits[b]
            for zadd, cids in expand_node(q2, d2, 0):
                prods.append((1 + zadd, cids))
        trans.append(prods)

    return len(states), trans, time.perf_counter() - t0


def check_small_n_domination(M: int, trans) -> list[int]:
    """Verify in exact integer arithmetic that c_0(n) >= A(n) for n = 1..7."""
    max_n = len(KNOWN_A)
    cnt = [[0] * M for _ in range(max_n + 1)]
    for n in range(1, max_n + 1):
        for s, prods in enumerate(trans):
            tot = 0
            for zpow, cids in prods:
                rem = n - zpow
                if rem < 0:
                    continue
                deg = len(cids)
                if deg == 0:
                    if rem == 0:
                        tot += 1
                elif deg == 1:
                    tot += cnt[rem][cids[0]]
                elif deg == 2:
                    c0, c1 = cids
                    for a in range(1, rem):
                        va = cnt[a][c0]
                        if va:
                            tot += va * cnt[rem - a][c1]
                elif deg == 3:
                    c0, c1, c2 = cids
                    for a in range(1, rem):
                        va = cnt[a][c0]
                        if not va:
                            continue
                        for b in range(1, rem - a):
                            vb = cnt[b][c1]
                            if vb:
                                tot += va * vb * cnt[rem - a - b][c2]
                elif deg == 4:
                    c0, c1, c2, c3 = cids
                    for a in range(1, rem):
                        va = cnt[a][c0]
                        if not va:
                            continue
                        for b in range(1, rem - a):
                            vab = va * cnt[b][c1]
                            if not vab:
                                continue
                            for c in range(1, rem - a - b):
                                vc = cnt[c][c2]
                                if vc:
                                    tot += vab * vc * cnt[rem - a - b - c][c3]
                else:
                    raise RuntimeError(f"Unexpected degree {deg} in small-n check")
            cnt[n][s] = tot
    c0_vals = [cnt[n][0] for n in range(1, max_n + 1)]
    for n, (got, true_a) in enumerate(zip(c0_vals, KNOWN_A), start=1):
        assert got >= true_a, f"Domination failed at n={n}: c0={got} < A={true_a}"
    return c0_vals


def find_and_certify_supersolution(M: int, trans, hi_str: str, solve_eps: float = 1e-5, D: int = 10**11):
    """Find candidate rational supersolution via untrusted float64 Picard + Perron extrapolation,
    then verify P_s(z, Y/D) <= Y_s/D for all s in 100% exact arbitrary-precision Python int arithmetic."""
    t0 = time.perf_counter()
    hi_frac = Fraction(hi_str)
    z_frac = 1 / hi_frac
    z_num, z_den = z_frac.numerator, z_frac.denominator

    # Validate structural invariants of the polynomial recurrence system
    buckets = {}
    max_zpow = 0
    max_deg = 0
    total_terms = 0
    for s, prods in enumerate(trans):
        assert len(prods) >= 1, f"Empty production list at state {s}"
        for zpow, cids in prods:
            assert zpow >= 1, f"Non-positive z power {zpow} at state {s}"
            deg = len(cids)
            total_terms += 1
            if zpow > max_zpow:
                max_zpow = zpow
            if deg > max_deg:
                max_deg = deg
            key = (zpow, deg)
            b = buckets.get(key)
            if b is None:
                b = ([], [[] for _ in range(deg)])
                buckets[key] = b
            b[0].append(s)
            for j, c in enumerate(cids):
                assert 0 <= c < M, f"Invalid state index {c}"
                b[1][j].append(c)

    np_buckets = []
    for (zpow, deg), (srcs, cols) in buckets.items():
        if deg == 0:
            np_buckets.append((zpow, 0, np.bincount(srcs, minlength=M).astype(np.float64), None))
        else:
            np_buckets.append(
                (zpow, deg, np.array(srcs, dtype=np.int32), [np.array(col, dtype=np.int32) for col in cols])
            )

    # Untrusted float64 oracle: solve at z_solve = z * (1 + solve_eps) > z for uniform relative slack
    z_solve = float(z_frac) * (1.0 + solve_eps)
    zp = [z_solve ** p for p in range(max_zpow + 1)]

    def step(y_in):
        yn = np.zeros(M, dtype=np.float64)
        for zpow, deg, srcs, cols in np_buckets:
            if deg == 0:
                yn += srcs * zp[zpow]
            else:
                val = y_in[cols[0]] * zp[zpow]
                for col in cols[1:]:
                    val *= y_in[col]
                yn += np.bincount(srcs, weights=val, minlength=M)
        return yn

    y = np.zeros(M, dtype=np.float64)
    prev_diff = None
    converged = False
    iters = 0
    for it in range(1, 3001):
        yn = step(y)
        diff = yn - y
        maxd = float(np.max(np.abs(diff)))
        iters = it
        if float(np.max(yn)) > 500.0 or not np.isfinite(maxd):
            raise RuntimeError(f"Picard diverged at iter {it}")
        if maxd < 1e-13:
            y = yn
            converged = True
            break
        if it >= 30 and it % 20 == 0 and prev_diff is not None:
            n1 = float(np.linalg.norm(prev_diff))
            n2 = float(np.linalg.norm(diff))
            if n1 > 0.0 and 0.5 < n2 / n1 < 0.9999:
                rho = n2 / n1
                cos = float(np.dot(prev_diff, diff)) / (n1 * n2)
                if cos > 0.999:
                    alpha = min(rho / (1.0 - rho), 80.0)
                    cand = yn + alpha * diff
                    if float(np.min(cand)) > 0.0 and float(np.max(cand)) < 500.0:
                        yn = cand
                        diff = None
        prev_diff = diff
        y = yn
    assert converged, f"Picard failed to converge in {iters} iterations"
    t_solve = time.perf_counter() - t0

    # --- TRUSTED EXACT ARBITRARY-PRECISION INTEGER VERIFICATION ---
    t1 = time.perf_counter()
    Y = [int(round(float(v) * D)) for v in y]
    for s, ys in enumerate(Y):
        assert ys > 0, f"Non-positive supersolution entry Y[{s}] = {ys}"

    z_pow_scale = [pow(z_num, p) * pow(z_den, max_zpow - p) for p in range(max_zpow + 1)]
    d_pow_scale = [pow(D, max_deg - d) for d in range(max_deg + 1)]
    rhs_scale = pow(z_den, max_zpow) * pow(D, max_deg - 1)

    min_rel_slack_num = None
    for s, prods in enumerate(trans):
        lhs = 0
        for zpow, cids in prods:
            p = z_pow_scale[zpow] * d_pow_scale[len(cids)]
            for c in cids:
                p *= Y[c]
            lhs += p
        rhs = rhs_scale * Y[s]
        assert lhs <= rhs, f"Exact supersolution inequality failed at state {s}: lhs={lhs} > rhs={rhs}"
        slack_ratio = (rhs - lhs) / rhs
        if min_rel_slack_num is None or slack_ratio < min_rel_slack_num:
            min_rel_slack_num = slack_ratio

    t_cert = time.perf_counter() - t1
    return {
        "M": M,
        "total_terms": total_terms,
        "max_zpow": max_zpow,
        "max_deg": max_deg,
        "D": D,
        "y0_num": Y[0],
        "iters": iters,
        "t_solve": t_solve,
        "t_cert": t_cert,
        "min_rel_slack": min_rel_slack_num,
    }


def main():
    M, trans, t_build = build_automaton()
    t_s0 = time.perf_counter()
    c0_vals = check_small_n_domination(M, trans)
    t_small = time.perf_counter() - t_s0
    info = find_and_certify_supersolution(M, trans, HI_STR, solve_eps=1e-5, D=10**11)

    print(
        f"Automaton: M={info['M']} states, {info['total_terms']} terms "
        f"(max_zpow={info['max_zpow']}, max_deg={info['max_deg']}), build={t_build:.2f}s"
    )
    print(f"Exact small-n domination c0(1..7)={c0_vals} >= A(1..7)={list(KNOWN_A)} ({t_small:.2f}s)")
    print(
        f"Exact integer supersolution certified at z=1/{HI_STR} (D={info['D']}): "
        f"y0={info['y0_num']}/{info['D']} (~{info['y0_num']/info['D']:.6f}), "
        f"min_rel_slack={info['min_rel_slack']:.3e}, "
        f"solve={info['t_solve']:.2f}s ({info['iters']} iters), cert={info['t_cert']:.2f}s"
    )
    print(json.dumps({"interval": [LO_STR, HI_STR]}))


if __name__ == "__main__":
    main()
