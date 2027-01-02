#!/usr/bin/env python3
"""
Certified rigorous enclosure for the 3D polycube (cubic lattice animal)
growth constant lambda_3 = lim_{n->inf} A_3(n)^{1/n}.

Proves:
    7.066 <= lambda_3 <= 8.878   (width = 1.812)

Zero-float-trust certification:
  1. Lower bound (lambda_3 >= 7.066):
     Unconfined 4x4 sliding x-slice transfer matrix augmented with exact 2D
     exterior L-collars L(4,4,3) + disjoint outer 1D rays AND cross-slice
     overhang attachment (components of E_x may attach to either C_x or the
     overhang C_{x-1} cap L_x of the previous core slice). The coupled
     exterior weight W_ext(rim(C_x) cup O_in cup O_out; z_LB) is rigorously
     lower-bounded by a tau-symmetric Rank-9 nonnegative factorization using
     the exact single-cell inner-overhang basis plus an exact outer-strip
     multiplier, verified in exact Python Fraction arithmetic and exact
     int64 floor DP, and certified via a single overflow-checked exact int64
     floor-divided Collatz-Wielandt pass (T(z_LB)^T V >= V, V >= 0, V != 0).
  2. Upper bound (lambda_3 <= 8.878):
     3D multi-site frontier-splitting convolutional recurrence (Rules 1-5 on
     the L1 ball of radius 6, 377 sites, with unconditional enclosed-pocket
     filling modulo O_h symmetry; q4_d544_r5432, M = 112,234 states).
     Certified via exact arbitrary-precision integer ceiling arithmetic
     showing P(Y/S; 1000/8878) <= Y/S for positive integers Y_s > 0
     (monotone Picard domination), plus exact series domination c_0(1..6) >= A_3(1..6).
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from collections import defaultdict
from fractions import Fraction
import gc
import json
import sys
import time
import numpy as np


# =============================================================================
# PART 1: CERTIFIED LOWER BOUND (lambda_3 >= 7.066)
# =============================================================================

LB_NUM = 7066
LB_DEN = 1000
# Exact rational z_LB = LB_DEN / LB_NUM = 500 / 3533
Z_LB_NUM = 500
Z_LB_DEN = 3533

W_BOX = 4
H_BOX = 4
M_BOX = W_BOX * H_BOX  # 16
COLLAR_D = 3
MAX_BFS_ROUNDS = 3
BATCH_SIZE = 131072

SHIFTS_U64 = np.arange(M_BOX - 1, -1, -1, dtype=np.uint64) * np.uint64(4)
DIAG_PERM = np.array([(p % H_BOX) * W_BOX + (p // H_BOX) for p in range(M_BOX)], dtype=np.intp)


def _pack_keys(S):
    return (S.astype(np.uint64) << SHIFTS_U64).sum(axis=1, dtype=np.uint64)


def _unpack_keys(keys):
    return ((keys[:, None] >> SHIFTS_U64[None, :]) & np.uint64(15)).astype(np.uint8)


def _canon_part_chunk(S):
    """Canonicalize partition labels (values in 0..10) for (N, 16) uint8 -> (N,) uint64."""
    N = S.shape[0]
    if N == 0:
        return np.empty(0, dtype=np.uint64)
    max_c = int(S.max())
    if max_c <= 1:
        return _pack_keys(S)
    first_pos = np.full((N, max_c + 1), M_BOX, dtype=np.uint8)
    for c in range(1, max_c + 1):
        m = (S == c)
        has = m.any(axis=1)
        fp = np.argmax(m, axis=1).astype(np.uint8)
        first_pos[:, c] = np.where(has, fp, M_BOX)
    order = np.argsort(first_pos[:, 1:], axis=1)
    lut = np.zeros((N, max_c + 1), dtype=np.uint8)
    rows = np.arange(N)[:, None]
    ranks = np.arange(1, max_c + 1, dtype=np.uint8)[None, :]
    lut[rows, order + 1] = ranks
    S_can = lut[rows, S]
    assert int(S_can.max()) <= 9, f"Unexpected >9 components in 4x4 mixed frontier: {int(S_can.max())}"
    return _pack_keys(S_can)


def canon_part_vec(S):
    N = S.shape[0]
    if N <= BATCH_SIZE:
        return _canon_part_chunk(S)
    out = np.empty(N, dtype=np.uint64)
    for i in range(0, N, BATCH_SIZE):
        j = min(i + BATCH_SIZE, N)
        out[i:j] = _canon_part_chunk(S[i:j])
    return out


def canon_diag_vec(keys):
    N = len(keys)
    out = np.empty(N, dtype=np.uint64)
    for i in range(0, N, BATCH_SIZE):
        j = min(i + BATCH_SIZE, N)
        S = _unpack_keys(keys[i:j])
        k2 = _canon_part_chunk(S[:, DIAG_PERM])
        out[i:j] = np.minimum(keys[i:j], k2)
    return out


def _rim_to_inner(rmask):
    """Map 7-bit rim mask r0..r6 ((3,0),(3,1),(3,2),(3,3),(2,3),(1,3),(0,3)) -> 8-bit inner-ring mask."""
    im = rmask & 0b1111
    if (rmask >> 3) & 1:
        im |= (1 << 4)
    im |= ((rmask >> 4) & 0b111) << 5
    return im


def _tau_in(o):
    no = 0
    for k in range(8):
        if (o >> k) & 1:
            no |= (1 << (7 - k))
    return no


def build_lcollar_automaton(W, H, D):
    cells = []
    for y in range(W):
        for z in range(H, H + D):
            cells.append((y, z))
    for y in range(W, W + D):
        for z in range(H, H + D):
            cells.append((y, z))
    for z in range(H - 1, -1, -1):
        for y in range(W, W + D):
            cells.append((y, z))

    NC = len(cells)
    idx = {c: i for i, c in enumerate(cells)}

    front = [[] for _ in range(NC + 1)]
    for i in range(NC + 1):
        for j in range(i):
            y, z = cells[j]
            for dy, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                k = idx.get((y + dy, z + dz), -1)
                if k >= i:
                    front[i].append(j)
                    break

    prev_nbrs = [[] for _ in range(NC)]
    drop_pos = [[] for _ in range(NC)]
    keep_from = [[] for _ in range(NC)]
    for i in range(NC):
        y, z = cells[i]
        fi = front[i]
        fi1 = front[i + 1]
        for a, j in enumerate(fi):
            yj, zj = cells[j]
            if abs(yj - y) + abs(zj - z) == 1:
                prev_nbrs[i].append(a)
        fi1_set = set(fi1)
        for a, j in enumerate(fi):
            if j not in fi1_set:
                drop_pos[i].append(a)
        fi_pos = {j: a for a, j in enumerate(fi)}
        for j in fi1:
            keep_from[i].append(-1 if j == i else fi_pos[j])

    def encode_f(seq):
        mp = [0] * 16
        mp[1] = 1
        nxt = 2
        key = 0
        for c in seq:
            if c >= 2:
                if mp[c] == 0:
                    mp[c] = nxt
                    nxt += 1
                c = mp[c]
            key = (key << 4) | c
        return key

    def decode_f(key, flen):
        seq = [0] * flen
        for a in range(flen - 1, -1, -1):
            seq[a] = key & 15
            key >>= 4
        return tuple(seq)

    state_lists = [[()]]
    step_trans = []
    for i in range(NC):
        st_prev = state_lists[i]
        nxt_map = {}
        nxt_list = []
        flen1 = len(front[i + 1])

        def get_nxt(key):
            vid = nxt_map.get(key)
            if vid is None:
                vid = len(nxt_list)
                nxt_map[key] = vid
                nxt_list.append(decode_f(key, flen1))
            return vid

        kfi = keep_from[i]
        dpi = drop_pos[i]
        pni = prev_nbrs[i]
        i_kept = any(f < 0 for f in kfi)

        trans_pair = []
        for touches in (0, 1):
            tlist = []
            for s in st_prev:
                ns0 = [0 if f < 0 else s[f] for f in kfi]
                kept0 = set(ns0)
                ok0 = all(not (s[d] >= 2 and s[d] not in kept0) for d in dpi)
                n0 = get_nxt(encode_f(ns0)) if ok0 else -1

                anchored = (touches == 1)
                nbrs = []
                for pn in pni:
                    c = s[pn]
                    if c == 1:
                        anchored = True
                    elif c >= 2:
                        nbrs.append(c)
                target = 1 if anchored else 15
                if nbrs:
                    nbr_set = set(nbrs)
                    ns1 = [target if f < 0 else (target if s[f] in nbr_set else s[f]) for f in kfi]
                else:
                    ns1 = [target if f < 0 else s[f] for f in kfi]
                kept1 = set(ns1)
                ok1 = True
                if not i_kept and target >= 2 and target not in kept1:
                    ok1 = False
                if ok1:
                    if nbrs:
                        for d in dpi:
                            c = s[d]
                            if c in nbr_set:
                                c = target
                            if c >= 2 and c not in kept1:
                                ok1 = False
                                break
                    else:
                        for d in dpi:
                            c = s[d]
                            if c >= 2 and c not in kept1:
                                ok1 = False
                                break
                n1 = get_nxt(encode_f(ns1)) if ok1 else -1
                tlist.append((n0, n1))
            trans_pair.append(tlist)
        step_trans.append(trans_pair)
        state_lists.append(nxt_list)

    return cells, idx, state_lists, step_trans


def compute_exact_rank9_and_mstrip(z_num, z_den):
    """Zero-float-trust exact Fraction Rank-9 factorization + exact int64 floor DP M_strip."""
    z_frac = Fraction(z_num, z_den)
    ray_mul = Fraction(1, 1) / (Fraction(1, 1) - z_frac)
    cells, idx, state_lists, step_trans = build_lcollar_automaton(W_BOX, H_BOX, COLLAR_D)
    NC = len(cells)

    inner_coords = [(4, 0), (4, 1), (4, 2), (4, 3), (3, 4), (2, 4), (1, 4), (0, 4)]
    inner_cidx = [idx[p] for p in inner_coords]
    inner_bit_of_cell = {cidx: j for j, cidx in enumerate(inner_cidx)}

    oy_coords = [(5 + (b // 4), b % 4) for b in range(8)]
    oy_cidx = [idx[p] for p in oy_coords]
    oy_bit_of_cell = {cidx: b for b, cidx in enumerate(oy_cidx)}

    cell_w_frac = []
    cell_nrays = []
    for y, z in cells:
        nr = (1 if y == W_BOX + COLLAR_D - 1 else 0) + (1 if z == H_BOX + COLLAR_D - 1 else 0)
        cell_nrays.append(nr)
        cell_w_frac.append(z_frac * (ray_mul ** nr))

    # 1. Exact Fraction W256_frac[0..255]
    zero_f = Fraction(0, 1)
    one_f = Fraction(1, 1)
    W256_frac = []
    for s_mask in range(256):
        dp = [one_f]
        for i in range(NC):
            jb = inner_bit_of_cell.get(i, -1)
            tch = 1 if (jb >= 0 and ((s_mask >> jb) & 1)) else 0
            cw = cell_w_frac[i]
            tlist = step_trans[i][tch]
            ndp = [zero_f] * len(state_lists[i + 1])
            for u, val in enumerate(dp):
                if val:
                    n0, n1 = tlist[u]
                    if n0 >= 0:
                        ndp[n0] += val
                    if n1 >= 0:
                        ndp[n1] += val * cw
            dp = ndp
        assert len(dp) == 1
        W256_frac.append(dp[0])

    for s_mask in range(256):
        assert W256_frac[s_mask] == W256_frac[_tau_in(s_mask)], f"Symmetry failed at s={s_mask}"

    # 2. Exact Rank-9 single-cell excess factorization in Python Fraction arithmetic
    Wbase_frac = [W256_frac[_rim_to_inner(r)] for r in range(128)]
    A_frac = [[zero_f] * 128 for _ in range(9)]
    B_frac = [[zero_f] * 256 for _ in range(9)]

    for r in range(128):
        A_frac[0][r] = Wbase_frac[r]
        ri = _rim_to_inner(r)
        for j in range(8):
            diff = W256_frac[ri | (1 << j)] - Wbase_frac[r]
            assert diff >= zero_f
            A_frac[j + 1][r] = diff
    for o in range(256):
        B_frac[0][o] = one_f

    beta_frac = [zero_f] * 256
    for o in range(1, 256):
        mn = None
        for r in range(128):
            ri = _rim_to_inner(r)
            denom = zero_f
            for j in range(8):
                if (o >> j) & 1:
                    denom += A_frac[j + 1][r]
            if denom > zero_f:
                val = (W256_frac[ri | o] - Wbase_frac[r]) / denom
                if mn is None or val < mn:
                    mn = val
        beta_frac[o] = mn if (mn is not None and mn > zero_f) else zero_f

    for o in range(256):
        to = _tau_in(o)
        v = min(beta_frac[o], beta_frac[to])
        beta_frac[o] = v
        beta_frac[to] = v

    for j in range(8):
        for o in range(256):
            if (o >> j) & 1:
                B_frac[j + 1][o] = beta_frac[o]

    # Exhaustive exact Fraction verification across all 128 x 256 = 32,768 pairs
    for r in range(128):
        ri = _rim_to_inner(r)
        for o in range(256):
            lhs = zero_f
            for k in range(9):
                if A_frac[k][r] and B_frac[k][o]:
                    lhs += A_frac[k][r] * B_frac[k][o]
            assert lhs <= W256_frac[ri | o], f"Rank-9 exact Fraction check FAILED at r={r}, o={o}"
            assert lhs >= zero_f

    # 3. Exact vectorized int64 FLOOR DP for M_strip_num[0..255] (denominator M_DEN = 10^9)
    S_DP = 10**12
    M_DEN = 10**9
    z_sub = z_den - z_num
    assert z_num > 0 and z_sub > 0 and z_den < 20000

    W256_hi = [
        (wf.numerator * S_DP + wf.denominator - 1) // wf.denominator
        for wf in W256_frac
    ]

    s_arr = np.arange(256, dtype=np.int32)
    inner_touch_masks = {i: ((s_arr >> jb) & 1).astype(bool) for i, jb in inner_bit_of_cell.items()}

    step_np = []
    for i in range(NC):
        n_cur = len(state_lists[i])
        n_nxt = len(state_lists[i + 1])
        pair = []
        for tch in (0, 1):
            tlist = step_trans[i][tch]
            n0 = np.array([t[0] for t in tlist], dtype=np.int32)
            n1 = np.array([t[1] for t in tlist], dtype=np.int32)
            u0 = np.nonzero(n0 >= 0)[0].astype(np.int32)
            u1 = np.nonzero(n1 >= 0)[0].astype(np.int32)
            pair.append((u0, n0[u0], u1, n1[u1]))
        step_np.append((n_cur, n_nxt, pair))

    def _floor_cell_w(arr, nr):
        mx = int(arr.max())
        if mx == 0:
            return np.zeros_like(arr)
        assert int(arr.min()) >= 0
        if nr == 0:
            assert mx * z_num < (1 << 62)
            return (arr * np.int64(z_num)) // np.int64(z_den)
        elif nr == 1:
            assert mx * z_num < (1 << 62)
            return (arr * np.int64(z_num)) // np.int64(z_sub)
        else:
            assert mx * z_num < (1 << 62)
            tmp = (arr * np.int64(z_num)) // np.int64(z_sub)
            mx2 = int(tmp.max())
            assert mx2 * z_den < (1 << 62)
            return (tmp * np.int64(z_den)) // np.int64(z_sub)

    i_oy_start = min(oy_cidx)
    dp_base = np.full((256, 1), S_DP, dtype=np.int64)
    for i in range(i_oy_start):
        n_cur, n_nxt, pair = step_np[i]
        nr = cell_nrays[i]
        ndp = np.zeros((256, n_nxt), dtype=np.int64)
        tm = inner_touch_masks.get(i, None)
        if tm is None:
            u0, d0, u1, d1 = pair[0]
            if len(u0):
                np.add.at(ndp, (slice(None), d0), dp_base[:, u0])
            if len(u1):
                np.add.at(ndp, (slice(None), d1), _floor_cell_w(dp_base[:, u1], nr))
        else:
            for tch, row_sel in ((0, ~tm), (1, tm)):
                rows = np.nonzero(row_sel)[0]
                if len(rows) == 0:
                    continue
                u0, d0, u1, d1 = pair[tch]
                sub = dp_base[rows]
                if len(u0):
                    np.add.at(ndp, (rows[:, None], d0[None, :]), sub[:, u0])
                if len(u1):
                    np.add.at(ndp, (rows[:, None], d1[None, :]), _floor_cell_w(sub[:, u1], nr))
        assert int(ndp.min()) >= 0 and int(ndp.max()) < (1 << 56)
        dp_base = ndp

    M_strip_num = np.full(256, M_DEN, dtype=np.int64)
    for oy in range(256):
        dp = dp_base
        for i in range(i_oy_start, NC):
            n_cur, n_nxt, pair = step_np[i]
            nr = cell_nrays[i]
            ndp = np.zeros((256, n_nxt), dtype=np.int64)
            ob = oy_bit_of_cell.get(i, -1)
            oy_tch = (ob >= 0 and ((oy >> ob) & 1) == 1)
            tm = inner_touch_masks.get(i, None)
            if oy_tch or tm is None:
                tch = 1 if oy_tch else 0
                u0, d0, u1, d1 = pair[tch]
                if len(u0):
                    np.add.at(ndp, (slice(None), d0), dp[:, u0])
                if len(u1):
                    np.add.at(ndp, (slice(None), d1), _floor_cell_w(dp[:, u1], nr))
            else:
                for tch, row_sel in ((0, ~tm), (1, tm)):
                    rows = np.nonzero(row_sel)[0]
                    if len(rows) == 0:
                        continue
                    u0, d0, u1, d1 = pair[tch]
                    sub = dp[rows]
                    if len(u0):
                        np.add.at(ndp, (rows[:, None], d0[None, :]), sub[:, u0])
                    if len(u1):
                        np.add.at(ndp, (rows[:, None], d1[None, :]), _floor_cell_w(sub[:, u1], nr))
            assert int(ndp.min()) >= 0 and int(ndp.max()) < (1 << 56)
            dp = ndp
        w_lo_list = dp[:, 0].tolist()
        if oy == 0:
            for s in range(256):
                assert 0 < w_lo_list[s] <= W256_hi[s], f"DP floor/ceil sanity failed at s={s}"
            M_strip_num[0] = M_DEN
        else:
            mn = M_DEN * 100
            for s in range(256):
                r_int = (w_lo_list[s] * M_DEN) // W256_hi[s]
                if r_int < mn:
                    mn = r_int
            M_strip_num[oy] = max(M_DEN, mn)

    return W256_frac, A_frac, B_frac, M_strip_num, M_DEN


def _dedup_sorted_diff(cands_list, existing):
    c = np.unique(np.concatenate(cands_list))
    if len(existing) == 0:
        return c, c
    idx = np.searchsorted(existing, c)
    in_old = (idx < len(existing)) & (existing[np.minimum(idx, len(existing) - 1)] == c)
    new_k = c[~in_old]
    if len(new_k) == 0:
        return existing, new_k
    return np.union1d(existing, new_k), new_k


def certify_lower_bound():
    t0 = time.perf_counter()
    z_frac = Fraction(Z_LB_NUM, Z_LB_DEN)
    assert z_frac == Fraction(LB_DEN, LB_NUM)

    # 1. Exact Fraction Rank-9 overhang factorization + exact int64 floor M_strip
    W256_frac, A_frac, B_frac, M_strip_num, M_DEN = compute_exact_rank9_and_mstrip(Z_LB_NUM, Z_LB_DEN)
    A_DEN = 10**9
    B_DEN = 10**9
    A_num = np.array(
        [[(af.numerator * A_DEN) // af.denominator for af in A_frac[k]] for k in range(9)],
        dtype=np.int64,
    )
    B_num = np.array(
        [[(bf.numerator * B_DEN) // bf.denominator for bf in B_frac[k]] for k in range(9)],
        dtype=np.int64,
    )
    A_f64 = A_num.astype(np.float64) / float(A_DEN)
    M_strip_f64 = M_strip_num.astype(np.float64) / float(M_DEN)
    assert int(A_num.min()) >= 0 and int(B_num.min()) >= 0 and int(M_strip_num.min()) >= M_DEN
    t_wext = time.perf_counter() - t0
    print(f"[LB] Exact Rank-9 W_ext + int64 M_strip (D={COLLAR_D}, 256 masks): "
          f"W_base=[{float(A_frac[0][0]):.4f}, {float(A_frac[0][127]):.4f}], "
          f"max M_strip={M_strip_f64.max():.4f}", flush=True)
    print(f"[LB] timing wext={t_wext:.2f}s", file=sys.stderr, flush=True)

    # 2. Single-pass state discovery + edge key recording (ZERO duplicate _canon_part_chunk!)
    s0 = np.zeros((1, M_BOX), dtype=np.uint8)
    s0[0, 0] = 1
    slice_keys = canon_diag_vec(_pack_keys(s0))
    new_slices = slice_keys.copy()
    mid_keys = [np.empty(0, dtype=np.uint64) for _ in range(M_BOX + 1)]
    new_mids = [np.empty(0, dtype=np.uint64) for _ in range(M_BOX + 1)]

    # Store discovered mid[p] -> mid[p+1] edge key pairs directly during BFS!
    rec_step0_src = [[] for _ in range(M_BOX)]
    rec_step0_dst = [[] for _ in range(M_BOX)]
    rec_step1_src = [[] for _ in range(M_BOX)]
    rec_step1_dst = [[] for _ in range(M_BOX)]

    inner_bit_of = {
        (4, 0): 0, (4, 1): 1, (4, 2): 2, (4, 3): 3,
        (3, 4): 4, (2, 4): 5, (1, 4): 6, (0, 4): 7,
    }
    shift_maps = []
    for dy in range(-(W_BOX - 1), W_BOX):
        y_src = np.arange(max(0, dy), min(W_BOX, W_BOX + dy))
        y_dst = y_src - dy
        for dz in range(-(H_BOX - 1), H_BOX):
            z_src = np.arange(max(0, dz), min(H_BOX, H_BOX + dz))
            z_dst = z_src - dz
            src_idx = (y_src[:, None] * H_BOX + z_src[None, :]).ravel()
            dst_idx = (y_dst[:, None] * H_BOX + z_dst[None, :]).ravel()
            ov_in_map, ov_y_map, ov_z_map = [], [], []
            for y0 in range(W_BOX):
                for z0 in range(H_BOX):
                    ny, nz = y0 - dy, z0 - dz
                    if 0 <= ny < W_BOX and 0 <= nz < H_BOX:
                        continue
                    cidx = y0 * H_BOX + z0
                    if (ny, nz) in inner_bit_of:
                        ov_in_map.append((cidx, np.uint8(1 << inner_bit_of[(ny, nz)])))
                    elif 5 <= ny <= 6 and 0 <= nz <= 3:
                        ov_y_map.append((cidx, np.uint8(1 << ((ny - 5) * 4 + nz))))
                    elif 5 <= nz <= 6 and 0 <= ny <= 3:
                        ov_z_map.append((cidx, np.uint8(1 << ((nz - 5) * 4 + ny))))
            shift_maps.append((src_idx, dst_idx, ov_in_map, ov_y_map, ov_z_map))

    # Also record shift edges (src_slice_key, dst_m0_key, oin, oy, oz) during BFS!
    rec_sh_src, rec_sh_dst, rec_sh_oin, rec_sh_oy, rec_sh_oz = [], [], [], [], []
    # Also record proj edges (src_mM_key, dst_slice_key, rim) during BFS!
    rec_pr_src, rec_pr_dst, rec_pr_rim = [], [], []
    rim_cell_indices = (12, 13, 14, 15, 11, 7, 3)

    rounds = 0
    while len(new_slices) > 0 and rounds < MAX_BFS_ROUNDS:
        rounds += 1
        cand_m0 = []
        for bi in range(0, len(new_slices), BATCH_SIZE):
            bj = min(bi + BATCH_SIZE, len(new_slices))
            sk_batch = new_slices[bi:bj]
            S = _unpack_keys(sk_batch)
            bits = (np.uint16(1) << S.astype(np.uint16)) & np.uint16(0xFFFE)
            all_c = np.bitwise_or.reduce(bits, axis=1)
            for src_idx, dst_idx, ov_in_map, ov_y_map, ov_z_map in shift_maps:
                kept_c = np.bitwise_or.reduce(bits[:, src_idx], axis=1)
                ok = (kept_c == all_c)
                if not ok.any():
                    continue
                S_ok = S[ok]
                nf = S_ok.shape[0]
                NS_mat = np.zeros((nf, M_BOX), dtype=np.uint8)
                NS_mat[:, dst_idx] = S_ok[:, src_idx]
                ck = _canon_part_chunk(NS_mat)
                cand_m0.append(ck)
                oin = np.zeros(nf, dtype=np.uint8)
                for cidx, bval in ov_in_map:
                    oin |= np.where(S_ok[:, cidx] > 0, bval, np.uint8(0))
                oy = np.zeros(nf, dtype=np.uint8)
                for cidx, bval in ov_y_map:
                    oy |= np.where(S_ok[:, cidx] > 0, bval, np.uint8(0))
                oz = np.zeros(nf, dtype=np.uint8)
                for cidx, bval in ov_z_map:
                    oz |= np.where(S_ok[:, cidx] > 0, bval, np.uint8(0))
                rec_sh_src.append(sk_batch[ok])
                rec_sh_dst.append(ck)
                rec_sh_oin.append(oin)
                rec_sh_oy.append(oy)
                rec_sh_oz.append(oz)
            if len(cand_m0) >= 32:
                cand_m0 = [np.unique(np.concatenate(cand_m0))]
        if cand_m0:
            mid_keys[0], new_mids[0] = _dedup_sorted_diff(cand_m0, mid_keys[0])
        else:
            new_mids[0] = np.empty(0, dtype=np.uint64)

        for p in range(M_BOX):
            cur_k = new_mids[p]
            new_mids[p] = np.empty(0, dtype=np.uint64)
            if len(cur_k) == 0:
                new_mids[p + 1] = np.empty(0, dtype=np.uint64)
                continue
            y, z = p // H_BOX, p % H_BOX
            mask_other = np.ones(M_BOX, dtype=bool)
            mask_other[p] = False
            cands = []
            for bi in range(0, len(cur_k), BATCH_SIZE):
                bj = min(bi + BATCH_SIZE, len(cur_k))
                ck_batch = cur_k[bi:bj]
                S = _unpack_keys(ck_batch)
                N = S.shape[0]
                leaving = S[:, p]
                S_other = S[:, mask_other]
                any_other = (S_other > 0).any(axis=1)
                leaving_elsewhere = (S_other == leaving[:, None]).any(axis=1)
                leaving_iso = (leaving > 0) & (~leaving_elsewhere)

                ok0 = (~leaving_iso) & any_other
                if ok0.any():
                    S0 = S[ok0].copy()
                    S0[:, p] = 0
                    dst0 = _canon_part_chunk(S0)
                    cands.append(dst0)
                    rec_step0_src[p].append(ck_batch[ok0])
                    rec_step0_dst[p].append(dst0)

                n1 = S[:, p]
                n2 = S[:, p - H_BOX] if y > 0 else np.zeros(N, dtype=np.uint8)
                n3 = S[:, p - 1] if z > 0 else np.zeros(N, dtype=np.uint8)
                saves = (n1 > 0) | ((n2 == leaving) & (leaving > 0)) | ((n3 == leaving) & (leaving > 0))
                ok1 = (~leaving_iso) | saves
                if ok1.any():
                    S1 = S[ok1].copy()
                    assert int(S1.max()) <= 9
                    a1 = n1[ok1][:, None]
                    a2 = n2[ok1][:, None]
                    a3 = n3[ok1][:, None]
                    merge = (S1 > 0) & ((S1 == a1) | (S1 == a2) | (S1 == a3))
                    S1[merge] = 10
                    S1[:, p] = 10
                    dst1 = _canon_part_chunk(S1)
                    cands.append(dst1)
                    rec_step1_src[p].append(ck_batch[ok1])
                    rec_step1_dst[p].append(dst1)
                if len(cands) >= 16:
                    cands = [np.unique(np.concatenate(cands))]
            if cands:
                mid_keys[p + 1], new_mids[p + 1] = _dedup_sorted_diff(cands, mid_keys[p + 1])
            else:
                new_mids[p + 1] = np.empty(0, dtype=np.uint64)

        cur_M = new_mids[M_BOX]
        if len(cur_M) > 0:
            cand_s = []
            for bi in range(0, len(cur_M), BATCH_SIZE):
                bj = min(bi + BATCH_SIZE, len(cur_M))
                cm_batch = cur_M[bi:bj]
                SM = _unpack_keys(cm_batch)
                okM = (SM[:, 0:H_BOX] > 0).any(axis=1) & (SM[:, 0::H_BOX] > 0).any(axis=1)
                if okM.any():
                    dk = canon_diag_vec(cm_batch[okM])
                    cand_s.append(dk)
                    SM_ok = SM[okM]
                    rm = np.zeros(SM_ok.shape[0], dtype=np.uint8)
                    for rb, cidx in enumerate(rim_cell_indices):
                        rm |= np.where(SM_ok[:, cidx] > 0, np.uint8(1 << rb), np.uint8(0))
                    rec_pr_src.append(cm_batch[okM])
                    rec_pr_dst.append(dk)
                    rec_pr_rim.append(rm)
            if cand_s:
                slice_keys, new_slices = _dedup_sorted_diff(cand_s, slice_keys)
            else:
                new_slices = np.empty(0, dtype=np.uint64)
        else:
            new_slices = np.empty(0, dtype=np.uint64)

    # Also record outgoing shift edges for the final round's newly discovered slices (so principal submatrix is full!)
    if len(new_slices) > 0:
        m0_keys = mid_keys[0]
        m0_len = len(m0_keys)
        for bi in range(0, len(new_slices), BATCH_SIZE):
            bj = min(bi + BATCH_SIZE, len(new_slices))
            sk_batch = new_slices[bi:bj]
            S = _unpack_keys(sk_batch)
            bits = (np.uint16(1) << S.astype(np.uint16)) & np.uint16(0xFFFE)
            all_c = np.bitwise_or.reduce(bits, axis=1)
            for src_idx, dst_idx, ov_in_map, ov_y_map, ov_z_map in shift_maps:
                kept_c = np.bitwise_or.reduce(bits[:, src_idx], axis=1)
                ok = (kept_c == all_c)
                if not ok.any():
                    continue
                S_ok = S[ok]
                nf = S_ok.shape[0]
                NS_mat = np.zeros((nf, M_BOX), dtype=np.uint8)
                NS_mat[:, dst_idx] = S_ok[:, src_idx]
                ck = _canon_part_chunk(NS_mat)
                di = np.searchsorted(m0_keys, ck)
                found = (di < m0_len) & (m0_keys[np.minimum(di, m0_len - 1)] == ck)
                if not found.any():
                    continue
                S_f = S_ok[found]
                nf2 = S_f.shape[0]
                oin = np.zeros(nf2, dtype=np.uint8)
                for cidx, bval in ov_in_map:
                    oin |= np.where(S_f[:, cidx] > 0, bval, np.uint8(0))
                oy = np.zeros(nf2, dtype=np.uint8)
                for cidx, bval in ov_y_map:
                    oy |= np.where(S_f[:, cidx] > 0, bval, np.uint8(0))
                oz = np.zeros(nf2, dtype=np.uint8)
                for cidx, bval in ov_z_map:
                    oz |= np.where(S_f[:, cidx] > 0, bval, np.uint8(0))
                rec_sh_src.append(sk_batch[ok][found])
                rec_sh_dst.append(ck[found])
                rec_sh_oin.append(oin)
                rec_sh_oy.append(oy)
                rec_sh_oz.append(oz)

    NS = len(slice_keys)
    mid_lens = [len(x) for x in mid_keys]
    t_disc = time.perf_counter() - t0
    print(f"[LB] Single-pass discovery complete ({rounds} rounds): slices={NS}, max_mid={max(mid_lens)}",
          flush=True)
    print(f"[LB] timing discovery={t_disc:.2f}s", file=sys.stderr, flush=True)

    # 3. Map recorded key-pairs to compact int32 indices via searchsorted (freeing mid_keys[p] as we go)
    step_valid0 = []
    step_valid1 = []
    m0_keys_saved = mid_keys[0]
    for p in range(M_BOX):
        pk = mid_keys[p]
        nk = mid_keys[p + 1]
        s0_arr = np.searchsorted(pk, np.concatenate(rec_step0_src[p])).astype(np.int32)
        d0_arr = np.searchsorted(nk, np.concatenate(rec_step0_dst[p])).astype(np.int32)
        step_valid0.append((s0_arr, d0_arr))
        rec_step0_src[p] = rec_step0_dst[p] = None
        s1_arr = np.searchsorted(pk, np.concatenate(rec_step1_src[p])).astype(np.int32)
        d1_arr = np.searchsorted(nk, np.concatenate(rec_step1_dst[p])).astype(np.int32)
        step_valid1.append((s1_arr, d1_arr))
        rec_step1_src[p] = rec_step1_dst[p] = None
        if p > 0:
            mid_keys[p] = None

    ok_proj = np.searchsorted(mid_keys[M_BOX], np.concatenate(rec_pr_src)).astype(np.int32)
    proj_t_ok = np.searchsorted(slice_keys, np.concatenate(rec_pr_dst)).astype(np.int32)
    proj_r_ok = np.concatenate(rec_pr_rim)
    del rec_pr_src, rec_pr_dst, rec_pr_rim
    mid_keys[M_BOX] = None

    # Build per-channel shift edges (k = 0..8) directly from recorded shift arrays
    sh_s_idx = np.searchsorted(slice_keys, np.concatenate(rec_sh_src)).astype(np.int32)
    sh_d_idx = np.searchsorted(m0_keys_saved, np.concatenate(rec_sh_dst)).astype(np.int32)
    sh_oin = np.concatenate(rec_sh_oin)
    sh_mout = np.maximum(M_strip_num[np.concatenate(rec_sh_oy)], M_strip_num[np.concatenate(rec_sh_oz)])
    del rec_sh_src, rec_sh_dst, rec_sh_oin, rec_sh_oy, rec_sh_oz
    del mid_keys, m0_keys_saved, new_mids, slice_keys, new_slices
    gc.collect()

    ch_shifts = []
    for k in range(9):
        bv = B_num[k][sh_oin]
        nz = bv > 0
        if not nz.any():
            ch_shifts.append((np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64)))
            continue
        b_nz = bv[nz]
        m_nz = sh_mout[nz]
        assert int(b_nz.max()) * int(m_nz.max()) < (1 << 62), "int64 overflow in shift weight"
        wn = (b_nz * m_nz) // np.int64(M_DEN)
        nz2 = wn > 0
        ch_shifts.append((sh_s_idx[nz][nz2], sh_d_idx[nz][nz2], wn[nz2]))
    del sh_s_idx, sh_d_idx, sh_oin, sh_mout
    gc.collect()

    t_tbl = time.perf_counter() - t0
    print(f"[LB] Rank-9 transition tables mapped "
          f"(ch0 edges={len(ch_shifts[0][0])}, ch1..8 avg={sum(len(ch_shifts[k][0]) for k in range(1,9))//8})",
          flush=True)
    print(f"[LB] timing tables={t_tbl:.2f}s", file=sys.stderr, flush=True)

    # 4. Fast untrusted float64 power iteration (warm-start on ch0 + polish on Rank-9)
    z_f64 = Z_LB_NUM / Z_LB_DEN
    v = np.ones(NS, dtype=np.float64)
    ch_w_f64 = [w_cat.astype(np.float64) / float(B_DEN) for _, _, w_cat in ch_shifts]

    def run_core_f64(cur):
        for p in range(M_BOX):
            u0, d0 = step_valid0[p]
            u1, d1 = step_valid1[p]
            nxt = np.bincount(d0, weights=cur[u0], minlength=mid_lens[p + 1])
            nxt += np.bincount(d1, weights=cur[u1] * z_f64, minlength=mid_lens[p + 1])
            cur = nxt
        return cur

    s0_c, d0_c, _ = ch_shifts[0]
    w0_f = ch_w_f64[0]
    a0_f = A_f64[0][proj_r_ok]
    for _ in range(18):
        cur = np.bincount(d0_c, weights=v[s0_c] * w0_f, minlength=mid_lens[0])
        cur = run_core_f64(cur)
        vn = np.bincount(proj_t_ok, weights=cur[ok_proj] * a0_f, minlength=NS)
        v = vn / float(vn.max())

    a_proj_f64 = [A_f64[k][proj_r_ok] for k in range(9)]
    lam_est = 0.0
    min_r_f64 = 0.0
    for it in range(30):
        vn = np.zeros(NS, dtype=np.float64)
        for k in range(9):
            sk, dk, _ = ch_shifts[k]
            cur = np.bincount(dk, weights=v[sk] * ch_w_f64[k], minlength=mid_lens[0])
            cur = run_core_f64(cur)
            vn += np.bincount(proj_t_ok, weights=cur[ok_proj] * a_proj_f64[k], minlength=NS)
        lam_est = float(vn.max())
        nz = v > 1e-15
        min_r_f64 = float((vn[nz] / v[nz]).min())
        v = vn / lam_est
        if it >= 8 and min_r_f64 > 1.00025:
            break
    del ch_w_f64, a_proj_f64

    t_pow = time.perf_counter() - t0
    print(f"[LB] Float64 Rank-9 witness ready (it={it+1}, lam_est={lam_est:.8f}, "
          f"min_r={min_r_f64:.8f})", flush=True)
    print(f"[LB] timing pow={t_pow:.2f}s", file=sys.stderr, flush=True)

    # 5. ZERO-FLOAT-TRUST EXACT int64 FLOOR-DIVIDED COLLATZ-WIELANDT CERTIFICATION!
    # V_SCALE = 10^13 keeps max(V) <= 10^13 so all intermediate products stay << 2^62
    # while eliminating rounding-floor dips on small entries so certification passes in 1 pass!
    V_SCALE = 10**13
    V = np.floor(v * V_SCALE).astype(np.int64)
    assert int(V.min()) >= 0 and int(V.max()) >= V_SCALE // 2

    max_indeg_ch = [int(np.bincount(dk, minlength=mid_lens[0]).max()) if len(dk) else 0
                    for _, dk, _ in ch_shifts]
    max_indeg_step0 = [int(np.bincount(d0, minlength=mid_lens[p + 1]).max()) for p, (_, d0) in enumerate(step_valid0)]
    max_indeg_step1 = [int(np.bincount(d1, minlength=mid_lens[p + 1]).max()) for p, (_, d1) in enumerate(step_valid1)]
    max_indeg_proj = int(np.bincount(proj_t_ok, minlength=NS).max())

    def exact_mul_div_floor(a, b, D):
        if len(a) == 0:
            return np.empty(0, dtype=np.int64)
        assert int(a.min()) >= 0
        q = a // D
        r = a % D
        b_max = int(b.max()) if isinstance(b, np.ndarray) else int(b)
        assert int(q.max()) * b_max < (1 << 62), "int64 overflow risk in q*b"
        assert (int(D) - 1) * b_max < (1 << 62), "int64 overflow risk in r*b"
        res = q * b + (r * b) // D
        assert int(res.min()) >= 0
        return res

    def exact_int64_matvec_floor_rank9(V_in):
        assert int(V_in.min()) >= 0
        out_total = np.zeros(NS, dtype=np.int64)
        for k in range(9):
            sk, dk, wk = ch_shifts[k]
            if len(sk) == 0:
                continue
            vals_sh = exact_mul_div_floor(V_in[sk], wk, np.int64(B_DEN))
            assert max_indeg_ch[k] * int(vals_sh.max()) < (1 << 62), f"int64 overflow in shift ch={k}"
            cur_i = np.zeros(mid_lens[0], dtype=np.int64)
            np.add.at(cur_i, dk, vals_sh)
            assert int(cur_i.min()) >= 0
            for p in range(M_BOX):
                u0, d0 = step_valid0[p]
                u1, d1 = step_valid1[p]
                c0 = cur_i[u0]
                w1 = exact_mul_div_floor(cur_i[u1], np.int64(Z_LB_NUM), np.int64(Z_LB_DEN))
                bound_p = max_indeg_step0[p] * int(c0.max()) + max_indeg_step1[p] * int(w1.max())
                assert bound_p < (1 << 62), f"int64 overflow in step p={p} ch={k}"
                nxt_i = np.zeros(mid_lens[p + 1], dtype=np.int64)
                np.add.at(nxt_i, d0, c0)
                np.add.at(nxt_i, d1, w1)
                assert int(nxt_i.min()) >= 0
                cur_i = nxt_i
            w_end = exact_mul_div_floor(cur_i[ok_proj], A_num[k][proj_r_ok], np.int64(A_DEN))
            assert max_indeg_proj * int(w_end.max()) < (1 << 62), f"int64 overflow in proj ch={k}"
            out_k = np.zeros(NS, dtype=np.int64)
            np.add.at(out_k, proj_t_ok, w_end)
            assert int(out_total.max()) + int(out_k.max()) < (1 << 62), f"int64 overflow summing ch={k}"
            out_total += out_k
            assert int(out_total.min()) >= 0
        return out_total

    vn_floor = exact_int64_matvec_floor_rank9(V)
    for _ in range(3):
        if int((vn_floor - V).min()) >= 0:
            break
        V = np.minimum(V, vn_floor)
        vn_floor = exact_int64_matvec_floor_rank9(V)

    n_pos = int((V > 0).sum())
    assert int(V.min()) >= 0 and n_pos > 0 and int(V.max()) >= V_SCALE // 4
    min_diff = int((vn_floor - V).min())
    pos_mask = V > 0
    min_ratio = float((vn_floor[pos_mask] / V[pos_mask]).min())
    assert min_diff >= 0, f"Exact Collatz-Wielandt check FAILED: min(vn_floor - V) = {min_diff}"
    t_lb = time.perf_counter() - t0
    print(f"[LB] CERTIFIED lambda_3 >= {LB_NUM}/{LB_DEN} ({LB_NUM/LB_DEN:.6f}): "
          f"n_pos={n_pos}/{NS}, min(vn_floor - V)={min_diff}, min_ratio={min_ratio:.8f}",
          flush=True)
    print(f"[LB] timing total={t_lb:.2f}s", file=sys.stderr, flush=True)

    del ch_shifts, step_valid0, step_valid1, ok_proj, proj_t_ok, proj_r_ok
    del vn_floor, V, v
    gc.collect()


# =============================================================================
# PART 2: CERTIFIED UPPER BOUND (lambda_3 <= 8.878)
# =============================================================================

UB_NUM = 8878
UB_DEN = 1000
UB_WITNESS_LAM = 8.8777


def certify_upper_bound():
    t0 = time.perf_counter()

    # Embed 3D L1 ball B_6 (377 sites) into a 14x14x14 padded bitboard (1 guard slice per axis)
    # so 3D dilation is O(1) in C via 6 bit-shifts instead of a 377-iteration Python loop!
    R_BB = 6
    GS = 14
    SX, SY, SZ = GS * GS, GS, 1  # 196, 14, 1
    DIRS3 = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))

    def enc_bb(x, y, z):
        return (x + R_BB) * SX + (y + R_BB) * SY + (z + R_BB)

    pts = []
    bb_of_idx = []
    idx_of_bb = {}
    grid_idx = {}
    ALL_MASK = 0
    BDRY_MASK = 0
    for x in range(-R_BB, R_BB + 1):
        for y in range(-R_BB, R_BB + 1):
            for z in range(-R_BB, R_BB + 1):
                if abs(x) + abs(y) + abs(z) <= R_BB:
                    idx = len(pts)
                    bpos = enc_bb(x, y, z)
                    grid_idx[(x, y, z)] = idx
                    pts.append((x, y, z))
                    bb_of_idx.append(bpos)
                    idx_of_bb[bpos] = idx
                    bit = 1 << bpos
                    ALL_MASK |= bit
                    if abs(x) + abs(y) + abs(z) == R_BB:
                        BDRY_MASK |= bit

    NV = len(pts)
    BIT_OF_IDX = [1 << bp for bp in bb_of_idx]
    NBR_MASK = [0] * NV
    for i, (x, y, z) in enumerate(pts):
        m = 0
        for dx, dy, dz in DIRS3:
            nid = grid_idx.get((x + dx, y + dy, z + dz), -1)
            if nid >= 0:
                m |= BIT_OF_IDX[nid]
        NBR_MASK[i] = m

    # Full O_h symmetry group (48 signed coordinate permutations) mapping compact idx -> bitboard bit
    PERMS6 = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
    OH_BIT = []
    for g in range(48):
        pm = PERMS6[g >> 3]
        sg = g & 7
        row = [0] * NV
        for i, c in enumerate(pts):
            nx = -c[pm[0]] if (sg & 1) else c[pm[0]]
            ny = -c[pm[1]] if (sg & 2) else c[pm[1]]
            nz = -c[pm[2]] if (sg & 4) else c[pm[2]]
            row[i] = BIT_OF_IDX[grid_idx[(nx, ny, nz)]]
        OH_BIT.append(tuple(row))

    SHIFT_IDX = []
    for q0 in range(NV):
        ox, oy, oz = pts[q0]
        SHIFT_IDX.append(tuple(grid_idx.get((x - ox, y - oy, z - oz), -1) for x, y, z in pts))

    DIST2 = [[0] * NV for _ in range(NV)]
    BALL_R2 = [[0] * 12 for _ in range(NV)]
    for i, (x1, y1, z1) in enumerate(pts):
        for j, (x2, y2, z2) in enumerate(pts):
            d2 = (x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2
            DIST2[i][j] = d2
            for r2 in range(d2, 12):
                BALL_R2[i][r2] |= BIT_OF_IDX[j]

    # Map bitboard bit position -> compact index (fast O(1) list lookup!)
    MAX_BB = max(bb_of_idx) + 1
    BB_TO_IDX = [-1] * MAX_BB
    for i, bp in enumerate(bb_of_idx):
        BB_TO_IDX[bp] = i

    def bit_list(mask):
        out = []
        b2i = BB_TO_IDX
        while mask:
            lsb = mask & -mask
            out.append(b2i[lsb.bit_length() - 1])
            mask ^= lsb
        return out

    def dilate(m):
        return ((m << 1) | (m >> 1) | (m << SY) | (m >> SY) | (m << SX) | (m >> SX)) & ALL_MASK

    def fill_pockets(Q, D):
        """
        Unconditional enclosed-pocket filling via O(1)-per-wave 6-shift bitboard flood fill.
        Every site in B_6 \\ D unreachable from (Q | BDRY_MASK) \\ D inside B_6 \\ D is
        completely enclosed by D in Z^3 and cannot belong to R.
        """
        if D.bit_count() < 6:
            return D
        allowed = ALL_MASK & ~D
        reach = (Q | BDRY_MASK) & allowed
        front = reach
        while front:
            nxt = ((front << 1) | (front >> 1) | (front << SY) | (front >> SY)
                   | (front << SX) | (front >> SX)) & allowed
            front = nxt & ~reach
            reach |= front
        return D | (allowed & ~reach)

    # Config q4_d544_r5432 on R_BB=6:
    # max |Q|=4, diam^2(Q) <= (0, 0, 5, 4, 4), dead-cell keep radius^2 = (0, 5, 4, 3, 2)
    MAX_Q = 4
    DIAM_Q = (0, 0, 5, 4, 4)
    R_D = (0, 5, 4, 3, 2)
    PRE_U = 2
    POST_U = 1

    q_cache = {}
    tf_bit_cache = {}

    def get_tf_bits(q0, g):
        key = (q0, g)
        res = tf_bit_cache.get(key)
        if res is None:
            srow = SHIFT_IDX[q0]
            ob = OH_BIT[g]
            res = tuple(ob[si] if si >= 0 else 0 for si in srow)
            tf_bit_cache[key] = res
        return res

    def get_q_best(Q):
        res = q_cache.get(Q)
        if res is not None:
            return res
        ql = bit_list(Q)
        best_q = None
        best_tfs = []
        for q0 in ql:
            srow = SHIFT_IDX[q0]
            q_sh = [srow[qi] for qi in ql]
            if -1 in q_sh:
                continue
            for g in range(48):
                ob = OH_BIT[g]
                nq = 0
                for qi in q_sh:
                    nq |= ob[qi]
                if best_q is None or nq < best_q:
                    best_q = nq
                    best_tfs = [(q0, g)]
                elif nq == best_q:
                    best_tfs.append((q0, g))
        res = (best_q, tuple(get_tf_bits(q0, g) for q0, g in best_tfs))
        q_cache[Q] = res
        return res

    def canonicalize(Q_in, D_in):
        ql = bit_list(Q_in)
        rd = R_D[len(ql)]
        keep = 0
        for q in ql:
            keep |= BALL_R2[q][rd]
        dl = bit_list(D_in & keep)
        best_q, tf_rows = get_q_best(Q_in)
        best_d = None
        for row in tf_rows:
            nd = 0
            for di in dl:
                nd |= row[di]
            if best_d is None or nd < best_d:
                best_d = nd
        return (best_q, best_d)

    def needs_split(Q):
        ql = bit_list(Q)
        k = len(ql)
        if k <= 1:
            return False
        if k > MAX_Q:
            return True
        dq = DIAM_Q[k]
        for i in range(k):
            di = DIST2[ql[i]]
            for j in range(i + 1, k):
                if di[ql[j]] > dq:
                    return True
        return bool(dilate(Q) & BDRY_MASK)

    def split_Q(Q):
        ql = bit_list(Q)
        k = len(ql)
        bi, bj, bd = 0, 1, -1
        for i in range(k):
            di = DIST2[ql[i]]
            for j in range(i + 1, k):
                d = di[ql[j]]
                if d > bd:
                    bd = d
                    bi = i
                    bj = j
        q1 = BIT_OF_IDX[ql[bi]]
        q2 = BIT_OF_IDX[ql[bj]]
        di = DIST2[ql[bi]]
        dj = DIST2[ql[bj]]
        for i in range(k):
            if i == bi or i == bj:
                continue
            v = ql[i]
            if di[v] <= dj[v]:
                q1 |= BIT_OF_IDX[v]
            else:
                q2 |= BIT_OF_IDX[v]
        return q1, q2

    orig = grid_idx[(0, 0, 0)]
    Q0 = BIT_OF_IDX[orig]
    D0 = 0
    for i, (x, y, z) in enumerate(pts):
        if z < 0 or (z == 0 and (y < 0 or (y == 0 and x < 0))):
            D0 |= BIT_OF_IDX[i]
    init = canonicalize(Q0, D0)

    sid = {init: 0}
    states = [init]
    trans = []

    def get_id(st):
        v = sid.get(st)
        if v is None:
            v = len(states)
            sid[st] = v
            states.append(st)
        return v

    def reduce_state(Q, D, zpow, u1_left, out):
        while True:
            if Q == 0:
                out.append((zpow, ()))
                return
            D = fill_pockets(Q, D)
            occ = Q | D
            ql = bit_list(Q)
            removed0 = False
            for v in ql:
                bv = BIT_OF_IDX[v]
                if bv & BDRY_MASK:
                    continue
                if (NBR_MASK[v] & ~occ) == 0:
                    Q &= ~bv
                    D |= bv
                    zpow += 1
                    removed0 = True
            if removed0:
                continue
            if u1_left > 0:
                v1 = -1
                u1_bit = 0
                for v in ql:
                    bv = BIT_OF_IDX[v]
                    if bv & BDRY_MASK:
                        continue
                    u = NBR_MASK[v] & ~occ
                    if u and (u & (u - 1)) == 0:
                        v1 = v
                        u1_bit = u
                        break
                if v1 >= 0:
                    bv1 = BIT_OF_IDX[v1]
                    Qn = Q & ~bv1
                    Dn = D | bv1
                    reduce_state(Qn, Dn | u1_bit, zpow + 1, u1_left - 1, out)
                    reduce_state(Qn | u1_bit, Dn, zpow + 1, u1_left - 1, out)
                    return
            break

        if needs_split(Q):
            Q1, Q2 = split_Q(Q)
            NQ1 = dilate(Q1)
            NQ2 = dilate(Q2)
            D1 = D | Q2 | (NQ2 & ~(Q1 | NQ1 | Q2))
            D2 = D | Q1 | (NQ1 & ~Q2)
            r1 = []
            r2 = []
            reduce_state(Q1, D1, 0, POST_U, r1)
            reduce_state(Q2, D2, 0, POST_U, r2)
            for zp1, c1 in r1:
                for zp2, c2 in r2:
                    out.append((zpow + zp1 + zp2, c1 + c2))
            return

        assert (Q & BDRY_MASK) == 0 or Q.bit_count() == 1, "Multi-site Q on BDRY_MASK reached canonicalize"
        out.append((zpow, (get_id(canonicalize(Q, D)),)))

    head = 0
    while head < len(states):
        Q, D = states[head]
        head += 1
        assert (Q & BDRY_MASK) == 0, "Canonical state Q must lie strictly inside interior of B_6"
        occ = Q | D
        ql = bit_list(Q)
        best_v = ql[0]
        best_uk = 7
        for v in ql:
            uk = (NBR_MASK[v] & ~occ).bit_count()
            if uk < best_uk:
                best_uk = uk
                best_v = v
        U = NBR_MASK[best_v] & ~occ
        ul = bit_list(U)
        k = len(ul)
        bv = BIT_OF_IDX[best_v]
        Q_base = Q & ~bv
        D_base = D | bv
        ubits = [BIT_OF_IDX[u] for u in ul]

        merged = defaultdict(int)
        for mask in range(1 << k):
            Qn = Q_base
            Dn = D_base
            for i in range(k):
                if (mask >> i) & 1:
                    Qn |= ubits[i]
                else:
                    Dn |= ubits[i]
            res = []
            reduce_state(Qn, Dn, 1, PRE_U, res)
            for zp, ch in res:
                if len(ch) > 1:
                    ch = tuple(sorted(ch))
                merged[(zp, ch)] += 1
        trans.append(list(merged.items()))

    M = len(states)
    nterms = sum(len(t) for t in trans)
    t_build = time.perf_counter() - t0
    print(f"[UB] Built Rules 1-5 system (R_BB=6, q4_d544_r5432): M={M} states, {nterms} terms",
          flush=True)
    print(f"[UB] timing build={t_build:.2f}s", file=sys.stderr, flush=True)

    del sid, states, q_cache, tf_bit_cache
    gc.collect()

    # Exact series domination check c_0(1..6) >= A_3(1..6) = [1, 3, 15, 86, 534, 3481]
    A3_EXACT = [0, 1, 3, 15, 86, 534, 3481]
    coeff = [[0] * 7 for _ in range(M)]
    for n in range(1, 7):
        for s in range(M):
            tot = 0
            for (zpow, ch), mult in trans[s]:
                rem = n - zpow
                if rem < 0:
                    continue
                deg = len(ch)
                if deg == 0:
                    if rem == 0:
                        tot += mult
                    continue
                if rem < deg:
                    continue
                dp = [0] * (rem + 1)
                dp[0] = 1
                for cid in ch:
                    ndp = [0] * (rem + 1)
                    cc = coeff[cid]
                    for a in range(rem + 1):
                        da = dp[a]
                        if da:
                            for b in range(1, rem - a + 1):
                                ndp[a + b] += da * cc[b]
                    dp = ndp
                tot += mult * dp[rem]
            coeff[s][n] = tot
    for n in range(1, 7):
        assert coeff[0][n] >= A3_EXACT[n], f"Series domination check failed at n={n}"
    print(f"[UB] Exact series domination c_0(1..6)={coeff[0][1:]} >= A_3(1..6)={A3_EXACT[1:]}",
          flush=True)
    del coeff
    gc.collect()

    # Untrusted float64 Picard witness at UB_WITNESS_LAM < UB_NUM / UB_DEN (vectorized in NumPy)
    z_wit = 1.0 / UB_WITNESS_LAM
    zp = [z_wit ** p for p in range(16)]
    t_s = []
    t_w = []
    max_deg = 0
    for s in range(M):
        for (zpow, ch), mult in trans[s]:
            t_s.append(s)
            t_w.append(zp[zpow] * mult)
            if len(ch) > max_deg:
                max_deg = len(ch)
    n_t = len(t_s)
    t_s_arr = np.array(t_s, dtype=np.int32)
    t_w_arr = np.array(t_w, dtype=np.float64)
    t_c_arr = np.full((n_t, max_deg), M, dtype=np.int32)
    idx_t = 0
    for s in range(M):
        for (zpow, ch), mult in trans[s]:
            for j, c in enumerate(ch):
                t_c_arr[idx_t, j] = c
            idx_t += 1
    del t_s, t_w

    y_ext = np.zeros(M + 1, dtype=np.float64)
    y_ext[M] = 1.0
    maxd = 1.0
    for it in range(2500):
        vals = t_w_arr.copy()
        for j in range(max_deg):
            vals *= y_ext[t_c_arr[:, j]]
        yn = np.bincount(t_s_arr, weights=vals, minlength=M)
        maxd = float(np.abs(yn - y_ext[:M]).max())
        y_ext[:M] = yn
        if maxd < 1e-11:
            break
    assert maxd < 1e-9, f"Witness Picard iteration did not converge (maxd={maxd})"
    y = y_ext[:M].tolist()
    del t_s_arr, t_w_arr, t_c_arr, y_ext
    gc.collect()

    # ZERO-FLOAT-TRUST EXACT ARBITRARY-PRECISION INTEGER CEILING CERTIFICATION
    S = 10**12
    Y = [int(v * S) + 1 for v in y]
    assert min(Y) >= 1
    ub_den_p = [UB_DEN ** p for p in range(16)]
    ub_num_p = [UB_NUM ** p for p in range(16)]
    S_p = [S ** p for p in range(10)]

    min_slack = 10**30
    for s in range(M):
        tot_up = 0
        for (zpow, ch), mult in trans[s]:
            deg = len(ch)
            num = mult * ub_den_p[zpow]
            for c in ch:
                num *= Y[c]
            if deg == 0:
                num *= S
                den = ub_num_p[zpow]
            elif deg == 1:
                den = ub_num_p[zpow]
            else:
                den = ub_num_p[zpow] * S_p[deg - 1]
            tot_up += (num + den - 1) // den
        slack = Y[s] - tot_up
        if slack < min_slack:
            min_slack = slack
        assert tot_up <= Y[s], f"Exact integer UB certification FAILED at state s={s} (slack={slack})"

    t_ub = time.perf_counter() - t0
    print(f"[UB] CERTIFIED lambda_3 <= {UB_NUM}/{UB_DEN} ({UB_NUM/UB_DEN:.6f}): "
          f"min_slack={min_slack} (scale S=1e12)", flush=True)
    print(f"[UB] timing total={t_ub:.2f}s", file=sys.stderr, flush=True)


def main():
    t_all = time.perf_counter()
    certify_lower_bound()
    certify_upper_bound()
    lo_str = "7.066"
    hi_str = "8.878"
    print(f"[ALL] Enclosure width = {Fraction(UB_NUM, UB_DEN) - Fraction(LB_NUM, LB_DEN)} = "
          f"{float(Fraction(UB_NUM, UB_DEN) - Fraction(LB_NUM, LB_DEN)):.6f}", flush=True)
    print(f"[ALL] timing total={time.perf_counter() - t_all:.2f}s", file=sys.stderr, flush=True)
    print(json.dumps({"interval": [lo_str, hi_str]}))


if __name__ == "__main__":
    main()
