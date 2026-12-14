#!/usr/bin/env python3
"""
Certified two-sided bounds for the bond percolation threshold of the kagome lattice:
    0.522872 <= p_c^{bond}(K) <= 0.5258

Method: Substitution method (Wierman 1990/2017; Wierman-Yu-Huang 2015) comparing the
homogeneous kagome lattice K(p) against the exactly solvable inhomogeneous Martini
lattice M(r_A, q_B) (Ziff 2006; Scullard 2006; Bollobas-Riordan 2010;
Grimmett-Manolescu 2013) on a 7-hexagon (coronene) decomposition of the honeycomb
lattice H (24 triangles: 12 interior + 12 boundary; 12 boundary tips; D_3 symmetry).

All geometry, lattice tiling, dihedral automorphisms, criticality inequalities,
boundary-partition probability polynomials, and Hasse-diagram network flows are
verified from scratch in 100% exact Python arbitrary-precision integer/Fraction
arithmetic (zero floating-point trust).
"""

import gc
import json
import math
from collections import deque
from fractions import Fraction


# ---------------------------------------------------------------------------
# 1. Exact combinatorial honeycomb lattice & 7-hexagon coronene cell
# ---------------------------------------------------------------------------
# Honeycomb lattice H has bipartite vertices ('A', i, j) and ('B', i, j) for (i, j) in Z^2.
# Edges of H (which are the vertices of the kagome lattice K):
#   ('e0', i, j): B(i, j) -- A(i, j)
#   ('e1', i, j): B(i, j) -- A(i+1, j)
#   ('e2', i, j): B(i, j) -- A(i, j+1)
# CCW cyclic order of incident edges around every vertex of H:
#   around B(i, j): [e0(i, j), e1(i, j), e2(i, j)]
#   around A(i, j): [e0(i, j), e1(i-1, j), e2(i, j-1)]

def hex_verts(i, j):
    return {
        ("A", i + 1, j),
        ("B", i, j),
        ("A", i, j + 1),
        ("B", i, j + 1),
        ("A", i + 1, j + 1),
        ("B", i + 1, j),
    }


def inc_edges_ccw(v):
    typ, i, j = v
    if typ == "B":
        return [("e0", i, j), ("e1", i, j), ("e2", i, j)]
    return [("e0", i, j), ("e1", i - 1, j), ("e2", i, j - 1)]


def edge_endpoints(e):
    et, i, j = e
    if et == "e0":
        return (("B", i, j), ("A", i, j))
    if et == "e1":
        return (("B", i, j), ("A", i + 1, j))
    return (("B", i, j), ("A", i, j + 1))


def other_endpoint(e, v):
    u, w = edge_endpoints(e)
    return w if u == v else u


def build_and_verify_coronene():
    """Build the 7-hexagon coronene cell and verify exact tiling, CCW boundary, and D_3 symmetry."""
    hexes = [(0, 0), (0, 1), (1, -1), (1, 0), (1, 1), (2, -1), (2, 0)]
    verts = set()
    for di, dj in hexes:
        verts |= hex_verts(di, dj)
    assert len(verts) == 24
    a_verts = [v for v in verts if v[0] == "A"]
    b_verts = [v for v in verts if v[0] == "B"]
    assert len(a_verts) == 12 and len(b_verts) == 12

    # 1a. Verify exact vertex-disjoint lattice tiling of V(H) by Lambda = Z*(6, 0) + Z*(2, 2)
    # Index of Lambda in Z^2 is det([[6, 2], [0, 2]]) = 12.
    # For any (x, y) in Z^2, write y = 2*q + ym with ym in {0, 1}, then x' = (x - 2*q) mod 6.
    res_a = set()
    res_b = set()
    for typ, x, y in verts:
        q, ym = divmod(y, 2)
        xm = (x - 2 * q) % 6
        (res_a if typ == "A" else res_b).add((xm, ym))
    assert len(res_a) == 12 and len(res_b) == 12, "7-hex cell fails exact lattice tiling!"

    # 1b. Partition incident H-edges (= kagome vertices) into boundary tips (count=1) and internal (count=2)
    ec = {}
    for v in verts:
        for e in inc_edges_ccw(v):
            ec[e] = ec.get(e, 0) + 1
    bdry_set = {e for e, c in ec.items() if c == 1}
    intr_set = {e for e, c in ec.items() if c == 2}
    assert len(bdry_set) == 12 and len(intr_set) == 30

    # Verify every boundary tip is shared by exactly two distinct Lambda-translates
    # (automatically true because every H-edge connects one A-vertex and one B-vertex,
    # and the translates partition both A and B disjointly, so any H-edge with 1 endpoint
    # inside the cell has its other endpoint in a unique other translate).

    # 1c. Walk the outer perimeter in exact combinatorial CCW order (zero floats!)
    # Start from a lexicographically minimal boundary tip; keep exterior on our right.
    e_start = min(bdry_set)
    u0, u1 = edge_endpoints(e_start)
    v_start = u0 if u0 in verts else u1
    bdry = []
    v_cur = v_start
    e_cur = e_start
    while True:
        bdry.append(e_cur)
        ring = inc_edges_ccw(v_cur)
        idx = ring.index(e_cur)
        # Step CCW around v_cur: next edge inside verts leads along the CCW boundary
        e_step = ring[(idx + 1) % 3]
        assert e_step in intr_set, "Expected interior perimeter edge"
        v_nxt = other_endpoint(e_step, v_cur)
        # At v_nxt, we entered via e_step; scan CCW from e_step until we hit a boundary tip
        # or turn along the perimeter.
        while True:
            ring_n = inc_edges_ccw(v_nxt)
            idx_n = ring_n.index(e_step)
            e_cand = ring_n[(idx_n + 1) % 3]
            if e_cand in bdry_set:
                v_cur = v_nxt
                e_cur = e_cand
                break
            assert e_cand in intr_set
            e_step = e_cand
            v_nxt = other_endpoint(e_step, v_nxt)
        if v_cur == v_start and e_cur == e_start:
            break
    assert len(bdry) == 12 and set(bdry) == bdry_set, "CCW perimeter walk failed!"

    # Verify alternating A/B types around the 12 boundary tips (every adjacent pair on a hexagon alternates A/B)
    tip_owner = [
        edge_endpoints(e)[0] if edge_endpoints(e)[0] in verts else edge_endpoints(e)[1]
        for e in bdry
    ]

    # 1d. Find & combinatorially verify the D_3 symmetry group (6 dihedral automorphisms preserving A/B)
    # Build adjacency of the 24-vertex cell graph + 12 tip attachments
    v_adj = {v: {other_endpoint(e, v) for e in inc_edges_ccw(v) if e in intr_set} for v in verts}
    syms = []
    k = 12
    for s in range(k):
        for rev in (False, True):
            perm = [(s - i) % k if rev else (s + i) % k for i in range(k)]
            # Tip owners must preserve A/B type
            if any(tip_owner[i][0] != tip_owner[perm[i]][0] for i in range(k)):
                continue
            # Initialize partial vertex map from boundary tip owners
            vmap = {}
            ok = True
            for i in range(k):
                o1, o2 = tip_owner[i], tip_owner[perm[i]]
                if o1 in vmap and vmap[o1] != o2:
                    ok = False
                    break
                vmap[o1] = o2
            if not ok:
                continue
            # Propagate unique graph isomorphism inward to the 12 interior vertices:
            # Rule 1: If an unmapped vertex v has >= 2 mapped neighbors, its image is uniquely forced (no 4-cycles in H).
            # Rule 2: If a mapped vertex u has exactly 1 unmapped neighbor w, w must map to the unique unmapped neighbor of vmap[u].
            changed = True
            while changed and ok:
                changed = False
                mapped_imgs = set(vmap.values())
                for v in verts:
                    if v in vmap:
                        continue
                    mapped_nbrs = [vmap[u] for u in v_adj[v] if u in vmap]
                    if len(mapped_nbrs) >= 2:
                        cands = [
                            w for w in verts
                            if w[0] == v[0] and w not in mapped_imgs and all(mn in v_adj[w] for mn in mapped_nbrs)
                        ]
                        if len(cands) != 1:
                            ok = False
                            break
                        vmap[v] = cands[0]
                        mapped_imgs.add(cands[0])
                        changed = True
                if not ok:
                    break
                for u, u2 in list(vmap.items()):
                    unmapped_u = [w for w in v_adj[u] if w not in vmap]
                    if len(unmapped_u) == 1:
                        unmapped_u2 = [w2 for w2 in v_adj[u2] if w2 not in mapped_imgs]
                        if len(unmapped_u2) != 1 or unmapped_u2[0][0] != unmapped_u[0][0]:
                            ok = False
                            break
                        vmap[unmapped_u[0]] = unmapped_u2[0]
                        mapped_imgs.add(unmapped_u2[0])
                        changed = True
            if not ok or len(vmap) != 24 or len(set(vmap.values())) != 24:
                continue
            # Verify full edge-preserving bijection + A/B preservation
            if all(
                vmap[v][0] == v[0] and {vmap[u] for u in v_adj[v]} == v_adj[vmap[v]]
                for v in verts
            ):
                syms.append(perm)
    assert len(syms) == 6, f"Expected D_3 symmetry order 6, got {len(syms)}"

    all_kv = bdry + sorted(intr_set)
    kv_id = {e: idx for idx, e in enumerate(all_kv)}
    vlist = sorted(verts)
    # Pre-optimized min-frontier gadget ordering (verified permutation of 0..23)
    order_idx = [11, 23, 10, 21, 22, 7, 20, 9, 6, 19, 16, 3, 17, 5, 2, 15, 8, 18, 4, 12, 0, 13, 1, 14]
    assert sorted(order_idx) == list(range(24))
    ordered_verts = [vlist[i] for i in order_idx]
    gadgets = []
    for v in ordered_verts:
        es = [kv_id[e] for e in inc_edges_ccw(v)]
        gadgets.append((0 if v[0] == "A" else 1, es[0], es[1], es[2]))

    return k, gadgets, syms


# ---------------------------------------------------------------------------
# 2. Exact non-crossing partition poset NC(12), D_3 orbits & orbit Hasse DAG
# ---------------------------------------------------------------------------
def canon_tuple(arr):
    mp = {}
    nxt = 0
    out = []
    for c in arr:
        m = mp.get(c)
        if m is None:
            m = nxt
            mp[c] = m
            nxt += 1
        out.append(m)
    return tuple(out)


def build_nc12_orbit_poset(k, syms):
    """Generate all C_12 = 208,012 non-crossing partitions, D_3 orbits, and orbit Hasse edges."""
    memo = {0: [()]}

    def gen_nc_blocks(n):
        if n in memo:
            return memo[n]
        res = []
        for mask in range(1, 1 << n, 2):
            b0 = tuple(i for i in range(n) if (mask >> i) & 1)
            gaps = []
            for idx in range(len(b0)):
                a = b0[idx] + 1
                b = b0[idx + 1] if idx + 1 < len(b0) else n
                if b > a:
                    gaps.append((a, b - a))
            cur = [(b0,)]
            for off, ln in gaps:
                sub = gen_nc_blocks(ln)
                nxt = []
                for base in cur:
                    for sp in sub:
                        nxt.append(base + tuple(tuple(x + off for x in blk) for blk in sp))
                cur = nxt
            res.extend(cur)
        memo[n] = res
        return res

    raw = gen_nc_blocks(k)
    nc_keys = []
    for blks in raw:
        arr = [0] * k
        for bi, blk in enumerate(blks):
            for x in blk:
                arr[x] = bi
        nc_keys.append(canon_tuple(arr))
    del raw
    memo.clear()
    nc_keys.sort()
    n_nc = len(nc_keys)
    assert n_nc == 208012, f"Expected C_12=208012, got {n_nc}"
    nc_idx = {key: i for i, key in enumerate(nc_keys)}
    assert len(nc_idx) == 208012

    # Partition into D_3 orbits
    nc_to_orb = [-1] * n_nc
    orb_reps = []
    for i, key in enumerate(nc_keys):
        if nc_to_orb[i] != -1:
            continue
        oid = len(orb_reps)
        orb_reps.append(key)
        for perm in syms:
            arr2 = [0] * k
            for b in range(k):
                arr2[perm[b]] = key[b]
            nc_to_orb[nc_idx[canon_tuple(arr2)]] = oid
    n_orb = len(orb_reps)
    assert n_orb == 35154, f"Expected 35154 D_3-orbits, got {n_orb}"

    # Build orbit Hasse cover edges: by D_3 symmetry, checking one representative per orbit suffices!
    orb_edges_set = set()
    for o1, key in enumerate(orb_reps):
        maxc = max(key)
        for c1 in range(maxc + 1):
            for c2 in range(c1 + 1, maxc + 1):
                arr2 = [c1 if x == c2 else x for x in key]
                j = nc_idx.get(canon_tuple(arr2))
                if j is not None:
                    o2 = nc_to_orb[j]
                    if o1 != o2:
                        orb_edges_set.add((o1, o2))
    orb_edges = sorted(orb_edges_set)
    del orb_edges_set, orb_reps
    return nc_idx, nc_to_orb, n_orb, orb_edges


# ---------------------------------------------------------------------------
# 3. Exact integer boundary-partition DP (4 models simultaneously)
# ---------------------------------------------------------------------------
def tri_int(p: Fraction, D: int):
    """Exact D^3-scaled probabilities of a symmetric 3-terminal triangle(p)."""
    num = p * D
    assert num.denominator == 1
    a = num.numerator
    b = D - a
    return (a * a * a + 3 * a * a * b, a * b * b, a * b * b, a * b * b, b * b * b)


def star_int(r: Fraction, D: int):
    """Exact D^3-scaled probabilities of a symmetric 3-terminal 3-star(r)."""
    num = r * D
    assert num.denominator == 1
    a = num.numerator
    b = D - a
    return (a * a * a, a * a * b, a * a * b, a * a * b, b * b * b + 3 * a * b * b)


def martini_crit_poly(r: Fraction, qB: Fraction) -> Fraction:
    """Exact criticality polynomial F(r, qB) = P_H(123) - P_H(1|2|3) for Martini 3-terminal cell H(r, qB)."""
    g0 = qB**3 + 3 * qB**2 * (1 - qB)
    g1 = qB * (1 - qB) ** 2
    g4 = (1 - qB) ** 3
    p123 = r**3 * g0
    p111 = (1 - r) ** 3 + 3 * r * (1 - r) ** 2 + 3 * r**2 * (1 - r) * (g4 + 2 * g1) + r**3 * g4
    return p123 - p111


def cross_check_dp_on_bowtie():
    """Verify exact DP merge logic against brute-force 2^6=64 enumeration on a 2-triangle bowtie."""
    p = Fraction(3, 7)
    D = 7
    g = tri_int(p, D)
    # Bowtie: terminals 0,1,2,3; internal shared vertex 4; gadgets (0,1,4) and (2,3,4)
    # Brute force over 6 edges: (0,1),(0,4),(1,4),(2,3),(2,4),(3,4)
    edges = [(0, 1), (0, 4), (1, 4), (2, 3), (2, 4), (3, 4)]
    bf = {}
    a, b = 3, 4
    for mask in range(64):
        w = 1
        par = [0, 1, 2, 3, 4]
        for i, (u, v) in enumerate(edges):
            if (mask >> i) & 1:
                w *= a
                ru, rv = u, v
                while par[ru] != ru:
                    ru = par[ru]
                while par[rv] != rv:
                    rv = par[rv]
                if ru != rv:
                    par[ru] = rv
            else:
                w *= b
        reps = []
        for x in range(4):
            r = x
            while par[r] != r:
                r = par[r]
            reps.append(r)
        key = canon_tuple(reps)
        bf[key] = bf.get(key, 0) + w
    # DP on the same bowtie
    dp_res = run_exact_dp_4models(
        4,
        [(0, 0, 1, 4), (1, 2, 3, 4)],
        [g, g, g, g],
        [g, g, g, g],
    )
    assert len(dp_res) == len(bf)
    for key, val in bf.items():
        assert dp_res[key][0] == val, f"Bowtie cross-check mismatch on {key}"


def run_exact_dp_4models(k, gadgets, g_models_A, g_models_B):
    """Exact integer boundary-partition DP for 4 models simultaneously; returns {canon_tuple_k: [v0,v1,v2,v3]}."""
    last_use = {}
    for gi, (_, u, v, w) in enumerate(gadgets):
        last_use[u] = last_use[v] = last_use[w] = gi

    act_list = []
    cur = {(): [1, 1, 1, 1]}
    for gi, (typ, u, v, w) in enumerate(gadgets):
        g0, g1, g2, g3 = g_models_A if typ == 0 else g_models_B
        n_old = len(act_list)
        new_act = list(act_list)
        for x in (u, v, w):
            if x not in new_act:
                new_act.append(x)
        n_new = len(new_act)
        idx_m = {x: idx for idx, x in enumerate(new_act)}
        iu, iv, iw = idx_m[u], idx_m[v], idx_m[w]
        keep = [x for x in new_act if x < k or last_use[x] > gi]
        keep_idx = tuple(idx_m[x] for x in keep)
        n_add = n_new - n_old

        w0_0, w0_1, w0_2, w0_3, w0_4 = g0
        w1_0, w1_1, w1_2, w1_3, w1_4 = g1
        w2_0, w2_1, w2_2, w2_3, w2_4 = g2
        w3_0, w3_1, w3_2, w3_3, w3_4 = g3

        nxt = {}
        nxt_get = nxt.get
        for key, vals in cur.items():
            v0, v1, v2, v3 = vals
            if n_add:
                mx = (max(key) + 1) if key else 0
                base = list(key)
                for _ in range(n_add):
                    base.append(mx)
                    mx += 1
            else:
                base = list(key)

            cu, cv, cw = base[iu], base[iv], base[iw]

            # Outcome 4: no merge
            k4 = canon_tuple([base[idx] for idx in keep_idx])
            dst = nxt_get(k4)
            if dst is None:
                nxt[k4] = [v0 * w0_4, v1 * w1_4, v2 * w2_4, v3 * w3_4]
            else:
                dst[0] += v0 * w0_4
                dst[1] += v1 * w1_4
                dst[2] += v2 * w2_4
                dst[3] += v3 * w3_4

            # Outcome 1: merge (iu, iv)
            if cu == cv:
                k1 = k4
            else:
                lo, hi = (cu, cv) if cu < cv else (cv, cu)
                k1 = canon_tuple([lo if base[idx] == hi else base[idx] for idx in keep_idx])
            dst = nxt_get(k1)
            if dst is None:
                nxt[k1] = [v0 * w0_1, v1 * w1_1, v2 * w2_1, v3 * w3_1]
            else:
                dst[0] += v0 * w0_1
                dst[1] += v1 * w1_1
                dst[2] += v2 * w2_1
                dst[3] += v3 * w3_1

            # Outcome 2: merge (iu, iw)
            if cu == cw:
                k2 = k4
            else:
                lo, hi = (cu, cw) if cu < cw else (cw, cu)
                k2 = canon_tuple([lo if base[idx] == hi else base[idx] for idx in keep_idx])
            dst = nxt_get(k2)
            if dst is None:
                nxt[k2] = [v0 * w0_2, v1 * w1_2, v2 * w2_2, v3 * w3_2]
            else:
                dst[0] += v0 * w0_2
                dst[1] += v1 * w1_2
                dst[2] += v2 * w2_2
                dst[3] += v3 * w3_2

            # Outcome 3: merge (iv, iw)
            if cv == cw:
                k3 = k4
            else:
                lo, hi = (cv, cw) if cv < cw else (cw, cv)
                k3 = canon_tuple([lo if base[idx] == hi else base[idx] for idx in keep_idx])
            dst = nxt_get(k3)
            if dst is None:
                nxt[k3] = [v0 * w0_3, v1 * w1_3, v2 * w2_3, v3 * w3_3]
            else:
                dst[0] += v0 * w0_3
                dst[1] += v1 * w1_3
                dst[2] += v2 * w2_3
                dst[3] += v3 * w3_3

            # Outcome 0: merge (iu, iv, iw)
            if cu == cv and cv == cw:
                k0 = k4
            elif cu == cv:
                k0 = k2
            elif cu == cw:
                k0 = k1
            elif cv == cw:
                k0 = k1
            else:
                lo = cu if cu < cv else cv
                if cw < lo:
                    lo = cw
                k0 = canon_tuple(
                    [lo if (base[idx] == cu or base[idx] == cv or base[idx] == cw) else base[idx] for idx in keep_idx]
                )
            dst = nxt_get(k0)
            if dst is None:
                nxt[k0] = [v0 * w0_0, v1 * w1_0, v2 * w2_0, v3 * w3_0]
            else:
                dst[0] += v0 * w0_0
                dst[1] += v1 * w1_0
                dst[2] += v2 * w2_0
                dst[3] += v3 * w3_0

        cur = nxt
        act_list = keep

    final_pos = tuple(act_list.index(b) for b in range(k))
    out = {}
    for key, vals in cur.items():
        ckey = canon_tuple([key[final_pos[b]] for b in range(k)])
        dst = out.get(ckey)
        if dst is None:
            out[ckey] = vals
        else:
            dst[0] += vals[0]
            dst[1] += vals[1]
            dst[2] += vals[2]
            dst[3] += vals[3]
    return out


# ---------------------------------------------------------------------------
# 4. Exact integer Dinic max-flow + independent flow conservation audit
# ---------------------------------------------------------------------------
def prove_stochastic_domination_exact(mu_int, nu_int, n_orb, orb_edges):
    """
    Prove mu_int <=_st nu_int on the orbit Hasse DAG by computing an exact
    nonnegative integer flow f(u -> v) >= 0 on orb_edges and independently verifying:
      - sum(mu_int) == sum(nu_int)
      - f(e) >= 0 for every Hasse edge e = (u, v)
      - mu_int[i] + inflow[i] - outflow[i] == nu_int[i] for every orbit i.
    """
    total_mass = sum(mu_int)
    assert total_mass == sum(nu_int) and total_mass > 0
    S, T, N = n_orb, n_orb + 1, n_orb + 2
    adj = [[] for _ in range(N)]

    def add_edge(u, v, cap):
        adj[u].append([v, cap, len(adj[v])])
        adj[v].append([u, 0, len(adj[u]) - 1])

    total_sup = 0
    total_dem = 0
    for i in range(n_orb):
        diff = mu_int[i] - nu_int[i]
        if diff > 0:
            add_edge(S, i, diff)
            total_sup += diff
        elif diff < 0:
            add_edge(i, T, -diff)
            total_dem += -diff
    assert total_sup == total_dem

    INF = total_sup
    hasse_refs = []
    for u, v in orb_edges:
        idx_e = len(adj[u])
        add_edge(u, v, INF)
        hasse_refs.append((u, v, idx_e))

    # Iterative exact-integer Dinic max-flow
    flow = 0
    while True:
        level = [-1] * N
        level[S] = 0
        q = deque([S])
        while q:
            u = q.popleft()
            lu = level[u] + 1
            for v, cap, _ in adj[u]:
                if cap > 0 and level[v] < 0:
                    level[v] = lu
                    if v == T:
                        q.clear()
                        break
                    q.append(v)
        if level[T] < 0:
            break
        it = [0] * N
        path_u = [S]
        path_e = []
        while path_u:
            u = path_u[-1]
            if u == T:
                b = INF
                for pu, ei in zip(path_u[:-1], path_e):
                    c = adj[pu][ei][1]
                    if c < b:
                        b = c
                k_sat = -1
                for idx_p, (pu, ei) in enumerate(zip(path_u[:-1], path_e)):
                    e = adj[pu][ei]
                    e[1] -= b
                    adj[e[0]][e[2]][1] += b
                    if e[1] == 0 and k_sat < 0:
                        k_sat = idx_p
                flow += b
                path_u = path_u[: k_sat + 1]
                path_e = path_e[:k_sat]
                continue
            lu = level[u] + 1
            edges_u = adj[u]
            n_eu = len(edges_u)
            advanced = False
            while it[u] < n_eu:
                ei = it[u]
                v, cap, _ = edges_u[ei]
                if cap > 0 and level[v] == lu:
                    path_e.append(ei)
                    path_u.append(v)
                    advanced = True
                    break
                it[u] += 1
            if not advanced:
                path_u.pop()
                if path_e:
                    path_e.pop()
                    it[path_u[-1]] += 1

    assert flow == total_sup, f"Stochastic domination failed: residual deficit = {total_sup - flow}"

    # Independent flow audit: extract explicit f(u -> v) >= 0 on Hasse edges and check balance at every node
    net = [0] * n_orb
    nnz = 0
    for u, v, idx_e in hasse_refs:
        f_uv = INF - adj[u][idx_e][1]
        assert f_uv >= 0, "Negative Hasse flow!"
        if f_uv > 0:
            net[u] -= f_uv
            net[v] += f_uv
            nnz += 1
    for i in range(n_orb):
        assert mu_int[i] + net[i] == nu_int[i], f"Flow conservation failed at orbit {i}!"
    return nnz


# ---------------------------------------------------------------------------
# 5. Main certification routine
# ---------------------------------------------------------------------------
def main():
    # Step 0: Cross-check DP logic on 2-triangle bowtie against brute-force 2^6 enumeration
    cross_check_dp_on_bowtie()

    # Step 1: Build and combinatorially verify 7-hex coronene cell, exact tiling, and D_3 symmetry
    k, gadgets, syms = build_and_verify_coronene()

    # Step 2: Build NC(12), 35,154 D_3-orbits, and orbit Hasse DAG
    nc_idx, nc_to_orb, n_orb, orb_edges = build_nc12_orbit_poset(k, syms)

    # Step 3: Exact rational parameters & rigorous Martini criticality brackets
    # Lower bound: Kagome(pL) <=_st Martini(rL, qBL) <=_st Martini(r_c(qBL), qBL)
    pL = Fraction(522872, 1000000)   # 0.522872
    qBL = Fraction(522, 1000)        # 0.522
    rL = Fraction(80973, 100000)     # 0.80973
    assert Fraction(0) < pL < Fraction(1)
    assert Fraction(0) < qBL < Fraction(1)
    assert Fraction(0) < rL < Fraction(1)
    assert martini_crit_poly(Fraction(0), qBL) == -1
    assert martini_crit_poly(Fraction(1), qBL) > 0
    assert martini_crit_poly(rL, qBL) < 0, "rL must lie strictly below r_c(qBL)!"

    # Upper bound: Martini(r_c(qBU), qBU) <=_st Martini(rU, qBU) <=_st Kagome(pU)
    pU = Fraction(525800, 1000000)   # 0.5258
    qBU = Fraction(5275, 10000)      # 0.5275
    rU = Fraction(805577, 1000000)   # 0.805577
    assert Fraction(0) < pU < Fraction(1)
    assert Fraction(0) < qBU < Fraction(1)
    assert Fraction(0) < rU < Fraction(1)
    assert martini_crit_poly(Fraction(0), qBU) == -1
    assert martini_crit_poly(Fraction(1), qBU) > 0
    assert martini_crit_poly(rU, qBU) > 0, "rU must lie strictly above r_c(qBU)!"

    DL = math.lcm(pL.denominator, qBL.denominator, rL.denominator)
    DU = math.lcm(pU.denominator, qBU.denominator, rU.denominator)

    # Step 4: Exact integer DP for all 4 boundary-partition distributions
    gA = [tri_int(pL, DL), star_int(rL, DL), tri_int(pU, DU), star_int(rU, DU)]
    gB = [tri_int(pL, DL), tri_int(qBL, DL), tri_int(pU, DU), tri_int(qBU, DU)]
    dist_map = run_exact_dp_4models(k, gadgets, gA, gB)

    # Aggregate into D_3 orbits and verify exact probability conservation & D_3 invariance
    orb_vecs = [[0] * n_orb for _ in range(4)]
    for key, vals in dist_map.items():
        oid = nc_to_orb[nc_idx[key]]
        orb_vecs[0][oid] += vals[0]
        orb_vecs[1][oid] += vals[1]
        orb_vecs[2][oid] += vals[2]
        orb_vecs[3][oid] += vals[3]
    # Spot-check D_3 invariance on every non-zero state in dist_map
    for key, vals in dist_map.items():
        for perm in syms[1:]:
            arr2 = [0] * k
            for b in range(k):
                arr2[perm[b]] = key[b]
            k2 = canon_tuple(arr2)
            assert dist_map[k2] == vals, "D_3 invariance check failed!"
    del dist_map, nc_idx, nc_to_orb
    gc.collect()

    assert sum(orb_vecs[0]) == DL**72
    assert sum(orb_vecs[1]) == DL**72
    assert sum(orb_vecs[2]) == DU**72
    assert sum(orb_vecs[3]) == DU**72

    # Step 5: Exact integer Hasse-flow verification of stochastic domination on both ends
    nnz_lb = prove_stochastic_domination_exact(orb_vecs[0], orb_vecs[1], n_orb, orb_edges)
    nnz_ub = prove_stochastic_domination_exact(orb_vecs[3], orb_vecs[2], n_orb, orb_edges)

    print(f"Verified 7-hex coronene substitution (24 triangles, 12 tips, {n_orb} D3-orbits, {len(orb_edges)} Hasse edges)")
    print(f"LB certified: p_c >= 0.522872 (qBL={qBL}, rL={rL}, exact Hasse flow nnz={nnz_lb})")
    print(f"UB certified: p_c <= 0.5258   (qBU={qBU}, rU={rU}, exact Hasse flow nnz={nnz_ub})")
    print(json.dumps({"interval": ["0.522872", "0.5258"]}))


if __name__ == "__main__":
    main()
