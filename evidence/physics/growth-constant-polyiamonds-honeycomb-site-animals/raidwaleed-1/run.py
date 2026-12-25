"""
Certified rigorous bounds on the growth constant lambda_T of fixed polyiamonds
(site animals on the honeycomb lattice H, OEIS A001420):
    lambda_T in [2.96205, 3.1610]  (exact rationals [59241/20000, 3161/1000]).

Zero-floating-point-trust architecture (pure Python 3.12 stdlib + NumPy only):
  1. Lower bound (lambda_T >= 2.96205):
     Half-frontier twisted cylinder C_12^tw = H / Z*(12, -1) with N = 1,378,199
     active states. Covering-map spanning-tree lifting proves Z_W(n) <= n * T(n)
     for all n >= 1. Float64 power iteration is used ONLY as an untrusted oracle
     to propose a strictly positive int64 vector V in [1, 10^15]^N; certification
     checks exact int64 floor-division Collatz-Wielandt M_12(p/q) V >= V (with
     unconditional overflow guards) and exact reverse reachability to DONE across
     all N states, plus an exact OEIS A001420 T(1..7) check at W = 7.
  2. Upper bound (lambda_T <= 3.1610):
     Closed finite system of M = 34,581 multi-site frontier-splitting convolutional
     recurrences f(Q, D; n) on the honeycomb lattice using five exact/monotone
     reduction rules (exact vertex expansion, exact enclosed-pocket filling inside
     a graph-distance-13 bitboard, 0-/1-unknown elimination, symmetric shortest-path
     Voronoi frontier splitting, and union-of-balls dead-cell truncation modulo D_6
     and translations). Float64 Picard iteration is used ONLY as an untrusted oracle
     to propose positive integer numerators Y_s at denominator D = 10^11;
     certification verifies P_s(z, Y/D) <= Y_s/D for all M states in 100% exact
     Python arbitrary-precision integer arithmetic, plus exact small-n series
     domination c_up(1..8) + c_dn(1..8) >= T(1..8) (OEIS A001420).
"""

import os

for _env in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env] = "1"

import gc
import json
import time
from collections import deque
import numpy as np

# Exact OEIS A001420 fixed polyiamond counts T(1..8)
OEIS_T = (0, 2, 3, 6, 14, 36, 94, 250, 675)

# Certified rational targets
LB_P, LB_Q = 20000, 59241  # 59241 / 20000 = 2.96205
UB_P, UB_Q = 1000, 3161    # 3161 / 1000   = 3.1610
LB_STR = "2.96205"
UB_STR = "3.1610"


# =============================================================================
# PART 1: EXACT LOWER BOUND VIA COVERING-MAP TWISTED CYLINDER C_W^tw
# =============================================================================

def _canon_vec(codes: np.ndarray, width: int) -> np.ndarray:
    """Vectorized canonical relabeling of 4-bit component labels across width slots."""
    n = codes.shape[0]
    if n == 0:
        return codes
    mp = np.zeros((n, 16), dtype=np.uint8)
    nxt = np.ones(n, dtype=np.uint8)
    out = np.zeros(n, dtype=np.uint64)
    idx = np.arange(n)
    for i in range(width):
        c = ((codes >> np.uint64(4 * i)) & np.uint64(15)).astype(np.uint8)
        nz = c != 0
        if not np.any(nz):
            continue
        cur = mp[idx, c]
        need = nz & (cur == 0)
        if np.any(need):
            mp[idx[need], c[need]] = nxt[need]
            nxt[need] += 1
            cur = mp[idx, c]
        out |= cur.astype(np.uint64) << np.uint64(4 * i)
    return out


def _step_vec(codes: np.ndarray, width: int):
    """Advance half-frontier (B_{k-W}, ..., B_{k-1}) by one unit cell (B_k, A_k).

    Edges of A_k are to B_{k-W} (slot 0), B_{k-1} (slot W-1), and B_k (slot W).
    Returns 4 tuples (status, next_code) for mask m = (b << 1) | a in 0..3:
      status == 0: invalid (disconnected component died or isolated A_k)
      status == 1: DONE (single remaining component closed cleanly)
      status == 2: valid active state with canonical uint64 next_code
    """
    length = codes.shape[0]
    arr0 = np.empty((width + 1, length), dtype=np.uint8)
    for i in range(width):
        arr0[i] = ((codes >> np.uint64(4 * i)) & np.uint64(15)).astype(np.uint8)
    arr0[width] = 0

    results = []
    for m in range(4):
        b = (m >> 1) & 1
        a = m & 1
        arr = arr0.copy()
        if b:
            arr[width] = 15

        valid = np.ones(length, dtype=np.bool_)
        if a:
            c0 = arr[0]
            c1 = arr[width - 1]
            c2 = arr[width]
            m0 = np.where(c0 > 0, c0, np.uint8(255))
            m1 = np.where(c1 > 0, c1, np.uint8(255))
            m2 = np.where(c2 > 0, c2, np.uint8(255))
            mn = np.minimum(np.minimum(m0, m1), m2)
            valid &= mn < 255
            for cj in (c0, c1, c2):
                do_m = valid & (cj > 0) & (cj != mn)
                if np.any(do_m):
                    cols = np.nonzero(do_m)[0]
                    sub = arr[:, cols]
                    arr[:, cols] = np.where(
                        sub == cj[cols][None, :], mn[cols][None, :], sub
                    )

        leaving = arr[0]
        tail = arr[1:]
        any_left = np.any(tail > 0, axis=0)
        surv = np.any(tail == leaving[None, :], axis=0)

        dies = valid & (leaving > 0) & (~surv)
        is_done = dies & (~any_left)
        is_invalid = (~valid) | (dies & any_left)
        is_active = (~is_invalid) & (~is_done)

        status = np.zeros(length, dtype=np.int8)
        status[is_done] = 1
        status[is_active] = 2

        ncode = np.zeros(length, dtype=np.uint64)
        act_idx = np.nonzero(is_active)[0]
        if act_idx.size > 0:
            raw = np.zeros(act_idx.size, dtype=np.uint64)
            for i in range(width):
                raw |= tail[i, act_idx].astype(np.uint64) << np.uint64(4 * i)
            ncode[act_idx] = _canon_vec(raw, width)
        results.append((status, ncode))
    return results


def build_twisted_cylinder(width: int, chunk: int = 100000):
    """BFS-enumerate all reachable active frontier states and transitions on C_W^tw."""
    start_code = np.uint64(1 << (4 * (width - 1)))
    known = np.array([start_code], dtype=np.uint64)
    frontier = known.copy()
    while frontier.size > 0:
        new_parts = []
        for s0 in range(0, frontier.size, chunk):
            res = _step_vec(frontier[s0 : s0 + chunk], width)
            cands = [nc[st == 2] for st, nc in res if np.any(st == 2)]
            if cands:
                u = np.unique(np.concatenate(cands))
                pos = np.searchsorted(known, u)
                in_k = (pos < known.size) & (
                    known[np.minimum(pos, known.size - 1)] == u
                )
                u_new = u[~in_k]
                if u_new.size > 0:
                    new_parts.append(u_new)
        if not new_parts:
            break
        new_states = np.unique(np.concatenate(new_parts))
        del new_parts
        known = np.sort(np.concatenate([known, new_states]))
        frontier = new_states
    del frontier

    num_states = known.size
    start_idx = int(np.searchsorted(known, start_code))
    assert known[start_idx] == start_code

    to = np.full((4, num_states), -1, dtype=np.int32)
    for s0 in range(0, num_states, chunk):
        s1 = min(num_states, s0 + chunk)
        res = _step_vec(known[s0:s1], width)
        for m, (st, nc) in enumerate(res):
            arr_out = np.full(s1 - s0, -1, dtype=np.int32)
            arr_out[st == 1] = -2
            act = st == 2
            if np.any(act):
                arr_out[act] = np.searchsorted(known, nc[act]).astype(np.int32)
            to[m, s0:s1] = arr_out
    del known
    gc.collect()
    return start_idx, to


def verify_lb_small_counts():
    """Independent exact self-check: Z_7(1..7) == OEIS A001420 T(1..7)."""
    width = 7
    max_n = 7
    start_idx, to = build_twisted_cylinder(width, chunk=20000)
    num_states = to.shape[1]
    assert num_states == 1832

    # Exact Python integer DP over (state, size) for up to max_n * width + 2 steps
    dp = [dict() for _ in range(num_states)]
    done = [0] * (max_n + 1)
    done[1] += 1  # (b=0, a=1): singleton {A_0}
    dp[start_idx][1] = 1  # (b=1, a=0): {B_0}
    dp[start_idx][2] = 1  # (b=1, a=1): {B_0, A_0}

    pops = (0, 1, 1, 2)
    for _ in range(max_n * width + 2):
        ndp = [dict() for _ in range(num_states)]
        any_live = False
        for s in range(num_states):
            d_s = dp[s]
            if not d_s:
                continue
            any_live = True
            for m in range(4):
                dst = int(to[m, s])
                if dst == -1:
                    continue
                dm = pops[m]
                for sz, cnt in d_s.items():
                    nsz = sz + dm
                    if nsz > max_n:
                        continue
                    if dst == -2:
                        done[nsz] += cnt
                    else:
                        ndp[dst][nsz] = ndp[dst].get(nsz, 0) + cnt
        dp = ndp
        if not any_live:
            break

    got = tuple(done[1 : max_n + 1])
    exp = OEIS_T[1 : max_n + 1]
    assert got == exp, f"Twisted-cylinder OEIS mismatch: got {got}, expected {exp}"
    return got


def certify_lower_bound(width: int = 12, p: int = LB_P, q: int = LB_Q):
    """Build C_W^tw and certify lambda_T >= q / p via exact int64 Collatz-Wielandt."""
    t0 = time.perf_counter()
    oeis_got = verify_lb_small_counts()
    start_idx, to = build_twisted_cylinder(width, chunk=100000)
    num_states = to.shape[1]
    assert width == 12 and num_states == 1378199

    # Pad index num_states with value 0 so invalid/DONE transitions need no masks
    can_done = np.any(to == -2, axis=0)
    to0 = np.where(to[0] >= 0, to[0], num_states)
    to1 = np.where(to[1] >= 0, to[1], num_states)
    to2 = np.where(to[2] >= 0, to[2], num_states)
    to3 = np.where(to[3] >= 0, to[3], num_states)
    del to
    gc.collect()

    # Exact reverse reachability: prove every active state reaches DONE in <= L_max steps
    cd = np.zeros(num_states + 1, dtype=np.bool_)
    cd[:num_states] = can_done
    del can_done
    close_steps = 1
    while not np.all(cd[:num_states]):
        prev = int(cd[:num_states].sum())
        cd[:num_states] |= cd[to0] | cd[to1] | cd[to2] | cd[to3]
        close_steps += 1
        assert int(cd[:num_states].sum()) > prev, "Uncloseable state detected!"
    del cd
    gc.collect()

    # Untrusted float64 power-iteration oracle to propose right eigenvector
    z = p / q
    z2 = z * z
    v = np.ones(num_states + 1, dtype=np.float64)
    v[num_states] = 0.0
    nv = np.zeros(num_states + 1, dtype=np.float64)
    for it in range(1, 501):
        np.add(v[to1], v[to2], out=nv[:num_states])
        nv[:num_states] *= z
        nv[:num_states] += v[to0]
        nv[:num_states] += z2 * v[to3]
        if it % 50 == 0:
            rmin = float(np.min(nv[:num_states] / v[:num_states]))
            if rmin > 1.000008:
                v, nv = nv, v
                break
        nv[:num_states] /= nv[:num_states].max()
        v, nv = nv, v
    del nv
    gc.collect()

    # Quantize to strictly positive int64 certificate V in [1, 10^15]
    max_scale = 10**15
    assert 0 < p < q <= 10**6
    V = np.zeros(num_states + 1, dtype=np.int64)
    V[:num_states] = np.maximum(
        1, np.rint(v[:num_states] * (max_scale / float(v[:num_states].max()))).astype(np.int64)
    )
    del v
    gc.collect()

    v_min = int(V[:num_states].min())
    v_max = int(V[:num_states].max())
    assert 1 <= v_min and v_max <= max_scale
    assert int(V[num_states]) == 0

    # Exact int64 floor-division multiplication: floor((a * p) / q) without overflow.
    # Proof of no overflow: a <= 10^15, p < q <= 10^6 =>
    #   (a // q) * p <= a <= 10^15  and  (a % q) * p < q * p < 10^12,
    #   sum of 4 terms <= 4 * 10^15 < 2^52 << 2^63 - 1.
    def mul_div_floor(a: np.ndarray, pp: int, qq: int) -> np.ndarray:
        return (a // qq) * pp + ((a % qq) * pp) // qq

    lhs = (
        V[to0]
        + mul_div_floor(V[to1], p, q)
        + mul_div_floor(V[to2], p, q)
        + mul_div_floor(mul_div_floor(V[to3], p, q), p, q)
    )
    n_fail = int(np.sum(lhs < V[:num_states]))
    assert n_fail == 0, f"Exact int64 LB certificate failed on {n_fail} states!"

    dt = time.perf_counter() - t0
    del lhs, V, to0, to1, to2, to3
    gc.collect()
    return {
        "width": width,
        "states": num_states,
        "start_idx": start_idx,
        "close_steps": close_steps,
        "v_min": v_min,
        "v_max": v_max,
        "oeis_w7": oeis_got,
        "dt": dt,
    }


# =============================================================================
# PART 2: EXACT UPPER BOUND VIA MULTI-SITE FRONTIER-SPLITTING RECURRENCES
# =============================================================================

def certify_upper_bound(
    diam_q=(0, 0, 48, 48, 36),
    r_d=(0, 81, 57, 48, 36),
    pre_u: int = 2,
    post_u: int = 1,
    z_num: int = UB_P,
    z_den: int = UB_Q,
):
    """Build closed frontier-splitting system f(Q, D; n) and verify exact int supersolution."""
    t0 = time.perf_counter()

    # Unit-cell honeycomb bitboard of graph-distance <= 13 around A(0, 0):
    #   A(i, j) <-> B(i, j), B(i-1, j), B(i, j-1)
    #   B(i, j) <-> A(i, j), A(i+1, j), A(i, j+1)
    # Integer embedding (a, b): A(i, j) = (3i, 3j), B(i, j) = (3i+1, 3j+1)
    # Euclidean norm^2(a, b) = a^2 + a*b + b^2 (edge length^2 = 3).
    BOARD_GD = 13
    OFFSET = 10
    S = 21  # coords i+OFFSET, j+OFFSET in [2..18], safely padded for bit shifts
    S2M1 = 2 * S - 1

    def bit_of(i: int, j: int, sub: int) -> int:
        return 2 * ((i + OFFSET) * S + (j + OFFSET)) + sub

    def to_ab(i: int, j: int, sub: int):
        return (3 * i + sub, 3 * j + sub)

    def norm2_ab(a: int, b: int) -> int:
        return a * a + a * b + b * b

    def apply_d3_ab(a: int, b: int, g: int):
        if g >= 3:
            a, b = b, a
            g -= 3
        for _ in range(g):
            a, b = -a - b, a
        return a, b

    origin = (0, 0, 0)
    gdist = {origin: 0}
    q_bfs = deque([origin])
    while q_bfs:
        i, j, sub = q_bfs.popleft()
        d = gdist[(i, j, sub)]
        if d >= BOARD_GD:
            continue
        if sub == 0:
            nbs = ((i, j, 1), (i - 1, j, 1), (i, j - 1, 1))
        else:
            nbs = ((i, j, 0), (i + 1, j, 0), (i, j + 1, 0))
        for nb in nbs:
            if nb not in gdist:
                gdist[nb] = d + 1
                q_bfs.append(nb)

    nodes = sorted(gdist.keys(), key=lambda x: (gdist[x], x))
    assert len(nodes) == 274

    bit_to_ab = {}
    ab_to_bit = {}
    bit_to_sub = {}
    ALL_MASK = 0
    A_MASK = 0
    B_MASK = 0
    BDRY_MASK = 0
    nb_bits = {}
    for i, j, sub in nodes:
        assert -9 <= i <= 9 and -9 <= j <= 9
        b = bit_of(i, j, sub)
        a, bb = to_ab(i, j, sub)
        bit_to_ab[b] = (a, bb)
        ab_to_bit[(a, bb)] = b
        bit_to_sub[b] = sub
        bm = 1 << b
        ALL_MASK |= bm
        if sub == 0:
            A_MASK |= bm
            nbs = ((i, j, 1), (i - 1, j, 1), (i, j - 1, 1))
        else:
            B_MASK |= bm
            nbs = ((i, j, 0), (i + 1, j, 0), (i, j + 1, 0))
        nl = []
        is_b = False
        for nb in nbs:
            if nb in gdist:
                nl.append(bit_of(*nb))
            else:
                is_b = True
        nb_bits[b] = tuple(nl)
        if is_b:
            BDRY_MASK |= bm

    ORIGIN_BIT = bit_of(0, 0, 0)
    ORIGIN_MASK = 1 << ORIGIN_BIT
    all_bits = list(bit_to_ab.keys())

    # Verify 6-bit-shift dilation matches exact adjacency table on every interior vertex
    def dilate(m: int) -> int:
        a = m & A_MASK
        b = m & B_MASK
        return (
            (a << 1) | (a >> 1) | (a >> S2M1) | (b >> 1) | (b << 1) | (b << S2M1)
        ) & ALL_MASK

    for b in all_bits:
        exp_m = 0
        for nb in nb_bits[b]:
            exp_m |= 1 << nb
        assert dilate(1 << b) == exp_m

    # Precompute pairwise Euclidean norm^2, union-of-balls masks, and D_6 symmetry LUTs
    n2_pair = {}
    for b1 in all_bits:
        a1, c1 = bit_to_ab[b1]
        n2_pair[b1] = {
            b2: norm2_ab(bit_to_ab[b2][0] - a1, bit_to_ab[b2][1] - c1)
            for b2 in all_bits
        }

    unique_rd = sorted(set(r_d[1:]))
    ball_mask = {r: {} for r in unique_rd}
    for r in unique_rd:
        for b1 in all_bits:
            m = 0
            d1 = n2_pair[b1]
            for b2 in all_bits:
                if d1[b2] <= r:
                    m |= 1 << b2
            ball_mask[r][b1] = m

    MAX_BIT = max(all_bits) + 1
    sym_maps = {}
    sym_q_maps = {}
    for anc in all_bits:
        if (1 << anc) & BDRY_MASK:
            continue
        ac, bc = bit_to_ab[anc]
        sgn = 1 if bit_to_sub[anc] == 0 else -1
        gm_d = []
        gm_q = []
        for g in range(6):
            md = [0] * MAX_BIT
            mq = [-1] * MAX_BIT
            for src in all_bits:
                sa, sb = bit_to_ab[src]
                ta, tb = apply_d3_ab(sa - ac, sb - bc, g)
                if sgn < 0:
                    ta, tb = -ta, -tb
                dst = ab_to_bit.get((ta, tb), -1)
                if dst >= 0 and not ((1 << dst) & BDRY_MASK):
                    bm = 1 << dst
                    md[src] = bm
                    mq[src] = bm
            gm_d.append(md)
            gm_q.append(mq)
        sym_maps[anc] = gm_d
        sym_q_maps[anc] = gm_q

    def fill_pockets(Q: int, D: int) -> int:
        assert ((Q | D) & BDRY_MASK) == 0, "Configuration touched board boundary!"
        open_m = ALL_MASK & ~D
        reach = (Q | BDRY_MASK) & open_m
        front = reach
        while front:
            a = front & A_MASK
            b = front & B_MASK
            nxt = (
                (a << 1) | (a >> 1) | (a >> S2M1) | (b >> 1) | (b << 1) | (b << S2M1)
            ) & open_m
            front = nxt & ~reach
            reach |= front
        return D | (open_m & ~reach)

    def bits_of(m: int):
        res = []
        while m:
            lsb = m & -m
            res.append(lsb.bit_length() - 1)
            m ^= lsb
        return res

    max_Q = len(diam_q) - 1

    def canonicalize(Q: int, D_in: int):
        k = Q.bit_count()
        if k == 0 or k > max_Q:
            return None
        qlist = bits_of(Q)
        mdiam = diam_q[k]
        for i1 in range(k):
            d1 = n2_pair[qlist[i1]]
            for i2 in range(i1 + 1, k):
                if d1[qlist[i2]] > mdiam:
                    return None
        bm_r = ball_mask[r_d[k]]
        keep = 0
        for qv in qlist:
            keep |= bm_r[qv]
        D_trunc = D_in & keep
        dlist = bits_of(D_trunc)

        best_q = None
        best_d = None
        for anc in qlist:
            gm_q = sym_q_maps.get(anc)
            if gm_q is None:
                continue
            gm_d = sym_maps[anc]
            for g in range(6):
                mq = gm_q[g]
                nQ = 0
                ok = True
                for qv in qlist:
                    mv = mq[qv]
                    if mv < 0:
                        ok = False
                        break
                    nQ |= mv
                if not ok:
                    continue
                if best_q is not None and nQ > best_q:
                    continue
                md = gm_d[g]
                nD = 0
                for dv in dlist:
                    nD |= md[dv]
                if best_q is None or nQ < best_q or nD < best_d:
                    best_q = nQ
                    best_d = nD
        if best_q is None:
            return None
        best_d = fill_pockets(best_q, best_d)
        return (best_q, best_d)

    def choose_split(Q: int, D: int):
        qlist = bits_of(Q)
        k = len(qlist)
        bu, bv, bd = qlist[0], qlist[1], -1
        for i1 in range(k):
            d1 = n2_pair[qlist[i1]]
            for i2 in range(i1 + 1, k):
                dd = d1[qlist[i2]]
                if dd > bd:
                    bd = dd
                    bu, bv = qlist[i1], qlist[i2]
        Q1 = 1 << bu
        Q2 = 1 << bv
        c1 = c2 = 1
        du = n2_pair[bu]
        dv = n2_pair[bv]
        for qv in qlist:
            if qv == bu or qv == bv:
                continue
            d1, d2 = du[qv], dv[qv]
            if d1 < d2 or (d1 == d2 and c1 <= c2):
                Q1 |= 1 << qv
                c1 += 1
            else:
                Q2 |= 1 << qv
                c2 += 1
        qd = Q | D
        u1 = (dilate(Q1) & ~qd).bit_count()
        u2 = (dilate(Q2) & ~qd).bit_count()
        if u2 > u1:
            Q1, Q2 = Q2, Q1
        return Q1, Q2

    state_id = {}
    states = []

    def get_state(sk):
        sid = state_id.get(sk)
        if sid is None:
            sid = len(states)
            state_id[sk] = sid
            states.append(sk)
        return sid

    def reduce(Q: int, D: int, pre_d: int, post_d: int):
        assert ((Q | D) & BDRY_MASK) == 0, "Reduce touched board boundary!"
        D = fill_pockets(Q, D)
        p_add = 0
        while Q:
            changed = False
            qd = Q | D
            x = Q
            while x:
                lsb = x & -x
                v = lsb.bit_length() - 1
                x ^= lsb
                unk = 0
                for u in nb_bits[v]:
                    if not ((qd >> u) & 1):
                        unk += 1
                if unk == 0:
                    Q ^= lsb
                    D |= lsb
                    qd |= lsb
                    p_add += 1
                    changed = True
            if not changed:
                break
        if Q == 0:
            return [(p_add, ())]

        # Pre-canonicalize 1-unknown elimination (exact Rule 1 special case)
        if pre_d < pre_u:
            qd = Q | D
            pick_v = -1
            pick_u = -1
            x = Q
            while x:
                lsb = x & -x
                v = lsb.bit_length() - 1
                x ^= lsb
                unk = 0
                u0 = -1
                for u in nb_bits[v]:
                    if not ((qd >> u) & 1):
                        unk += 1
                        u0 = u
                if unk == 1 and not ((BDRY_MASK >> u0) & 1):
                    pick_v = v
                    pick_u = u0
                    break
            if pick_v >= 0:
                pv = 1 << pick_v
                pu = 1 << pick_u
                r1 = reduce(Q ^ pv, D | pv | pu, pre_d + 1, post_d)
                r2 = reduce((Q ^ pv) | pu, D | pv, pre_d + 1, post_d)
                dp = p_add + 1
                return [(p + dp, ch) for p, ch in r1] + [(p + dp, ch) for p, ch in r2]

        sk = canonicalize(Q, D)
        if sk is not None:
            return [(p_add, (get_state(sk),))]

        if post_d < post_u:
            qd = Q | D
            pick_v = -1
            pick_u = -1
            x = Q
            while x:
                lsb = x & -x
                v = lsb.bit_length() - 1
                x ^= lsb
                unk = 0
                u0 = -1
                for u in nb_bits[v]:
                    if not ((qd >> u) & 1):
                        unk += 1
                        u0 = u
                if unk == 1 and not ((BDRY_MASK >> u0) & 1):
                    pick_v = v
                    pick_u = u0
                    break
            if pick_v >= 0:
                pv = 1 << pick_v
                pu = 1 << pick_u
                r1 = reduce(Q ^ pv, D | pv | pu, pre_d, post_d + 1)
                r2 = reduce((Q ^ pv) | pu, D | pv, pre_d, post_d + 1)
                dp = p_add + 1
                return [(p + dp, ch) for p, ch in r1] + [(p + dp, ch) for p, ch in r2]

        # Rule 4: Symmetric shortest-path Voronoi frontier-splitting inequality
        Q1, Q2 = choose_split(Q, D)
        NQ1 = dilate(Q1)
        NQ2 = dilate(Q2)
        D1 = D | Q2 | (NQ2 & ~(Q1 | NQ1 | Q2))
        D2 = D | Q1 | (NQ1 & ~Q2)
        assert (Q1 & D1) == 0 and (Q2 & D2) == 0
        r1 = reduce(Q1, D1, pre_d, post_d)
        r2 = reduce(Q2, D2, pre_d, post_d)
        out = []
        for p1, c1 in r1:
            for p2, c2 in r2:
                out.append((p_add + p1 + p2, c1 + c2))
        return out

    # Lexicographically rooted initial states (Up-rooted and Down-rooted half-planes)
    D0_up = 0
    D0_dn = 0
    for b in all_bits:
        if b == ORIGIN_BIT or ((1 << b) & BDRY_MASK):
            continue
        a, bb = bit_to_ab[b]
        if bb < 0 or (bb == 0 and a < 0):
            D0_up |= 1 << b
        if bb > 0 or (bb == 0 and a > 0):
            D0_dn |= 1 << b

    id_up = get_state(canonicalize(ORIGIN_MASK, D0_up))
    id_dn = get_state(canonicalize(ORIGIN_MASK, D0_dn))

    # Breadth-first closure of the finite recurrence system
    trans = []
    head = 0
    while head < len(states):
        Q, D = states[head]
        head += 1
        qd = Q | D
        qlist = bits_of(Q)
        pick_v = -1
        best_unk = 99
        best_sc = 999999
        for v in qlist:
            unk = 0
            for u in nb_bits[v]:
                if not ((qd >> u) & 1):
                    unk += 1
            d_v = n2_pair[v]
            sc = -sum(d_v[w] for w in qlist)
            if unk < best_unk or (unk == best_unk and sc < best_sc):
                best_unk = unk
                best_sc = sc
                pick_v = v
        unks = [u for u in nb_bits[pick_v] if not ((qd >> u) & 1)]
        k = len(unks)
        pv = 1 << pick_v
        terms = []
        for mask in range(1 << k):
            nQ = Q ^ pv
            nD = D | pv
            for j in range(k):
                ub = 1 << unks[j]
                if (mask >> j) & 1:
                    nQ |= ub
                else:
                    nD |= ub
            for p_add, ch in reduce(nQ, nD, 0, 0):
                terms.append((1 + p_add, ch))
        trans.append(terms)

    M = len(states)
    T_terms = sum(len(tl) for tl in trans)
    max_p = 0
    max_d = 0
    for s, tl in enumerate(trans):
        assert len(tl) > 0, f"Empty transitions at state {s}"
        for p, ch in tl:
            assert p >= 1, f"Non-positive z-power {p} at state {s}"
            if p > max_p:
                max_p = p
            d = len(ch)
            if d > max_d:
                max_d = d
            for c in ch:
                assert 0 <= c < M, f"Invalid child index {c}"

    # Exact small-n formal power series self-check: c_up(n) + c_dn(n) >= T(n) for n=1..8
    NCHK = 8
    coef = [[0] * (NCHK + 1) for _ in range(M)]
    for n in range(1, NCHK + 1):
        for s, tl in enumerate(trans):
            tot = 0
            for p, ch in tl:
                rem = n - p
                if rem < 0:
                    continue
                d = len(ch)
                if d == 0:
                    if rem == 0:
                        tot += 1
                elif d == 1:
                    tot += coef[ch[0]][rem]
                elif d == 2:
                    c0, c1 = coef[ch[0]], coef[ch[1]]
                    for a in range(1, rem):
                        tot += c0[a] * c1[rem - a]
                else:
                    dp_c = [0] * (rem + 1)
                    dp_c[0] = 1
                    for c in ch:
                        cc = coef[c]
                        ndp_c = [0] * (rem + 1)
                        for a in range(rem + 1):
                            va = dp_c[a]
                            if va:
                                for b in range(1, rem - a + 1):
                                    ndp_c[a + b] += va * cc[b]
                        dp_c = ndp_c
                    tot += dp_c[rem]
            coef[s][n] = tot

    small_counts = tuple(coef[id_up][n] + coef[id_dn][n] for n in range(1, NCHK + 1))
    for n in range(1, NCHK + 1):
        assert small_counts[n - 1] >= OEIS_T[n], (
            f"Domination violated at n={n}: {small_counts[n-1]} < {OEIS_T[n]}"
        )
    assert small_counts[:6] == OEIS_T[1:7], f"Expected exact match n=1..6, got {small_counts[:6]}"

    # Untrusted float64 Picard oracle at z_solve = z * (1 + 1e-5) for uniform relative slack
    z = z_num / z_den
    z_solve = z * (1.0 + 1e-5)
    t_state = np.empty(T_terms, dtype=np.int32)
    t_zp = np.empty(T_terms, dtype=np.float64)
    t_deg = np.empty(T_terms, dtype=np.int8)
    t_c = np.zeros((max_d, T_terms), dtype=np.int32)
    zp_tab = [z_solve**k for k in range(max_p + 1)]
    idx = 0
    for s, tl in enumerate(trans):
        for p, ch in tl:
            t_state[idx] = s
            t_zp[idx] = zp_tab[p]
            d = len(ch)
            t_deg[idx] = d
            for j in range(d):
                t_c[j, idx] = ch[j]
            idx += 1

    y = np.zeros(M, dtype=np.float64)
    for _ in range(500):
        vals = t_zp.copy()
        for j in range(max_d):
            mj = t_deg > j
            if np.any(mj):
                vals[mj] *= y[t_c[j, mj]]
        yn = np.bincount(t_state, weights=vals, minlength=M)
        diff = float(np.max(np.abs(yn - y)))
        y = yn
        if diff < 1e-11:
            break

    # 100% exact arbitrary-precision Python integer supersolution verification:
    # Check P_s(z_num/z_den, Y/DEN) <= Y_s/DEN cleared by z_den^max_p * DEN^max_d.
    DEN = 10**11
    Y = [max(1, int(round(float(val) * DEN))) for val in y]
    assert all(val > 0 for val in Y)
    z_num_p = [z_num**k for k in range(max_p + 1)]
    z_den_p = [z_den**k for k in range(max_p + 1)]
    den_p = [DEN**k for k in range(max_d + 1)]
    rhs_mult = z_den_p[max_p] * den_p[max_d - 1]

    for s, tl in enumerate(trans):
        lhs = 0
        for p, ch in tl:
            prod = 1
            for c in ch:
                prod *= Y[c]
            lhs += z_num_p[p] * z_den_p[max_p - p] * den_p[max_d - len(ch)] * prod
        assert lhs <= rhs_mult * Y[s], f"Supersolution failed at state {s}"

    dt = time.perf_counter() - t0
    return {
        "states": M,
        "terms": T_terms,
        "max_p": max_p,
        "max_d": max_d,
        "small_counts": small_counts,
        "dt": dt,
    }


def main():
    t_all = time.perf_counter()
    lb_info = certify_lower_bound()
    print(
        f"[LB] C_{lb_info['width']}^tw: N={lb_info['states']:,} states, "
        f"all_done<= {lb_info['close_steps']} steps, "
        f"W=7 OEIS={list(lb_info['oeis_w7'])}, "
        f"exact int64 Collatz-Wielandt certified lambda_T >= {LB_STR} "
        f"({lb_info['dt']:.2f}s)"
    )

    ub_info = certify_upper_bound()
    print(
        f"[UB] Frontier-splitting: M={ub_info['states']:,} states, "
        f"T={ub_info['terms']:,} terms (max_p={ub_info['max_p']}, max_d={ub_info['max_d']}), "
        f"c(1..8)={list(ub_info['small_counts'])} >= T(1..8)={list(OEIS_T[1:])}, "
        f"exact int supersolution certified lambda_T <= {UB_STR} "
        f"({ub_info['dt']:.2f}s)"
    )

    print(f"[TOTAL] Certified enclosure [{LB_STR}, {UB_STR}] in {time.perf_counter() - t_all:.2f}s")
    print(json.dumps({"interval": [LB_STR, UB_STR]}))


if __name__ == "__main__":
    main()
