#!/usr/bin/env python3
"""
Certified upper bound for the site percolation threshold of the square lattice Z^2:
    0.556 <= p_c^site(Z^2) <= 0.63255  (63255 / 100000).

Method:
  Two-stage vertex-disjoint 4x4 block substitution comparing Z^2(p_0) to the line graph
  L(Z^2)(q_2) at strictly supercritical q_2 = 500001/1000000 > 1/2 = p_c^site(L(Z^2)) =
  p_c^bond(Z^2), through a correlated "9-3-3-1" intermediate random subset-partition field
  M_mid that factors independently across both offset 4x4 tilings B_1 = [0,3]^2 + 4Z^2
  and B_2 = [1,4]^2 + 4Z^2.

  Every arithmetic operation uses exact arbitrary-precision Python integers / Fraction
  (zero floating-point operations). Both stochastic dominations are certified via exact
  nonnegative integer flows on explicitly verified orbit comparability edges (Strassen's
  theorem + exact Z_2 orbit-lifting). The lower endpoint 0.556 is the refereed lower bound
  of van den Berg and Ermakov (1996), permitted by the problem specification.
"""
import json
from collections import deque
from fractions import Fraction

# ---------------------------------------------------------------------------
# 1. Exact rational parameters & certified intermediate distribution (9,3,3,1)
# ---------------------------------------------------------------------------
LO_STR = "0.556"
HI_STR = "0.63255"
P0_NUM, P0_DEN = 63255, 100000         # 0.63255
Q2_NUM, Q2_DEN = 500001, 1000000       # 0.500001 > 1/2 = p_c^bond(Z^2)

D9 = 1000000000
D3 = 1000000000
D1 = 1000000000

# Nonzero diagonal-symmetry orbit weights (orbit_index, per_state_weight) on P9 (sum mult*w = D9)
W9_ORBITS = [
    (0,457443), (1,469965), (2,599804), (3,2638195), (4,481675), (5,287372),
    (6,99643), (7,1996036), (8,2925415), (9,941652), (11,1084995), (14,2091569),
    (15,1477857), (16,293640), (17,689442), (18,333165), (19,2320037), (20,4886640),
    (21,432152), (22,1035488), (23,154833), (24,299468), (25,215834), (26,310413),
    (28,75489), (29,533386), (30,226141), (31,2878256), (32,95835), (35,256543),
    (36,585602), (37,268892), (38,858570), (39,1323469), (41,2984938), (42,1487241),
    (43,1407028), (44,1577826), (45,1105769), (46,2732412), (47,2290147), (48,5848541),
    (50,3521057), (52,409215), (54,2098329), (56,121851), (58,600351), (60,21500),
    (61,205417), (62,1330862), (63,2345077), (73,63676), (76,1336639), (78,17513),
    (80,1938352), (81,1510143), (83,1246811), (84,1504465), (85,3013851), (86,4968732),
    (87,896264), (88,1142801), (89,744605), (90,885994), (91,44091), (92,326816),
    (94,6019475), (95,32573), (97,494931), (98,2209964), (99,757071), (100,2317622),
    (101,2330327), (102,2552820), (103,1127348), (104,2683128), (105,2976766), (106,7052623),
    (107,10123245), (108,3116919), (109,2086698), (110,2728933), (111,2621739), (112,599905),
    (113,734428), (114,3787613), (115,548897), (116,511290), (117,3351203), (118,2065458),
    (119,12858), (123,3164923), (124,1004669), (125,5702625), (126,2378206), (127,3256312),
    (128,4096670), (130,2377521), (131,840164), (132,1058566), (133,3470579), (134,3765841),
    (135,1781970), (136,171623), (137,2683523), (138,211172), (139,2502360), (144,3104112),
    (145,805076), (146,684536), (147,500145), (148,5757128), (149,142094), (150,257512),
    (151,594120), (154,1223227), (156,2086483), (157,2419990), (158,558752), (159,1174276),
    (160,1289531), (161,229458), (162,1040364), (163,1996726), (164,4044751), (165,4990783),
    (166,4472376), (167,914314), (168,2225061), (169,4215779), (170,2276529), (173,6368309),
    (174,1268813), (175,4018784), (176,2858496), (177,9748302), (178,3822853), (179,18797720),
    (180,1530272), (181,3067429), (182,18335), (183,3133830), (184,1465071), (185,1458962),
    (186,1073503), (188,3985295), (189,2125047), (191,3281524), (193,152148), (197,2301484),
    (198,2078936), (199,2004837), (200,6677995), (201,1539264), (202,1709715), (204,1798201),
    (206,2847723), (207,1633459), (208,913406), (209,3231484), (210,1316962), (211,81596),
    (212,2425179), (213,1066956), (214,2704569), (215,1873218), (216,500264), (217,5101060),
    (220,1243456), (221,2396620), (223,2883197), (224,1752240), (225,3104652), (226,3191987),
    (227,1038391), (228,8926146), (229,312768), (230,147547), (231,398178), (232,321728),
    (233,129870), (236,1462216), (237,792740), (239,2212800), (240,143656), (241,354024),
    (242,1006966), (243,3354979), (245,1488331), (247,3253115), (248,3716990), (249,2459416),
    (250,4235516), (252,68481), (253,234246), (255,810609), (264,651695), (268,317906),
    (269,378041), (274,329983), (276,11924), (278,792939), (279,3743485), (280,169722),
    (281,2082153), (282,1465040), (283,1312870), (284,861421), (285,2531986), (286,3613369),
    (287,9790372), (288,915182), (289,2611806), (291,497198), (292,1126432), (293,3384822),
    (296,178147), (297,3688823), (301,9368), (302,1770184), (303,7035780), (305,53),
    (310,1986567), (311,3290948), (313,2912187), (314,1576401), (315,3830546), (316,2564376),
    (317,2271933), (319,2930715), (321,449552), (322,2070864), (323,3482438), (324,2949515),
    (325,3756314), (326,3345842), (327,8719241), (328,111212), (329,1183483), (330,1912718),
    (331,5683729), (332,511836), (335,2144664), (336,5918169), (337,5705724), (338,3932697),
    (339,2069740), (340,791565), (341,483934), (342,3767121), (344,811821), (345,3986739),
    (346,9816999), (348,524589), (350,77284), (351,930346), (352,864377), (353,1106072),
    (354,4541471), (356,7484411), (357,2182568), (358,5007735), (359,15968264),
]

# Exact integer weights on the 9 subset-partition states of P3 (sum = D3)
W3 = [86210212, 106729698, 101061187, 112233421, 134095626, 137441581, 191500130, 130559772, 168373]

# Exact integer weights on P1 = {closed, open} (sum = D1)
W1 = [432026086, 567973914]

# ---------------------------------------------------------------------------
# 2. 4x4 block geometry, subset-partition poset, and diagonal symmetry sigma
# ---------------------------------------------------------------------------
# Vertices of 4x4 block [0,3]^2 indexed by vid(x, y) = x + 4*y.
# 12 boundary vertices listed CCW starting at (0,0).
BND12 = (0, 1, 2, 3, 7, 11, 15, 14, 13, 12, 8, 4)
# Action of diagonal reflection sigma(x, y) = (y, x) on BND12 positions:
SIGMA12 = (0, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1)

# 8 ring vertices of P9 = [1,3]x[1,3] (global coords mod 4, CCW) and sigma(x,y)=(y,x) action:
P9_RING = ((1, 1), (2, 1), (3, 1), (3, 2), (3, 3), (2, 3), (1, 3), (1, 2))
SIGMA9 = (0, 7, 6, 5, 4, 3, 2, 1)
P3H_COORDS = ((1, 0), (2, 0), (3, 0))
P3V_COORDS = ((0, 1), (0, 2), (0, 3))
P1_COORD = (0, 0)


def vid(x, y):
    return x + 4 * y


def canon(arr):
    mp = {}
    out = []
    nxt = 1
    for c in arr:
        if c == 0:
            out.append(0)
        else:
            m = mp.get(c)
            if m is None:
                m = nxt
                mp[c] = m
                nxt += 1
            out.append(m)
    return tuple(out)


def leq(s, t):
    """Return True iff subset-partition s <= t: open(s) <= open(t) and each block of s sits in one block of t."""
    mp = {}
    for a, b in zip(s, t):
        if a:
            if not b:
                return False
            c = mp.get(a)
            if c is None:
                mp[a] = b
            elif c != b:
                return False
    return True


def apply_sigma12(s):
    out = [0] * 12
    for i in range(12):
        out[SIGMA12[i]] = s[i]
    return canon(out)


def apply_sigma9(s):
    out = [0] * 8
    for i in range(8):
        out[SIGMA9[i]] = s[i]
    return canon(out)


def z2_edges_4x4():
    edges = []
    for y in range(4):
        for x in range(4):
            if x + 1 < 4:
                edges.append((vid(x, y), vid(x + 1, y)))
            if y + 1 < 4:
                edges.append((vid(x, y), vid(x, y + 1)))
    return edges


def both_diagonals(x, y):
    return [(vid(x, y), vid(x + 1, y + 1)), (vid(x + 1, y), vid(x, y + 1))]


def placements():
    b1 = {
        "p9": [vid(x, y) for x, y in P9_RING],
        "p3h": [vid(x, y) for x, y in P3H_COORDS],
        "p3v": [vid(x, y) for x, y in P3V_COORDS],
        "p1": vid(*P1_COORD),
    }
    b2 = {
        "p9": [vid(x - 1, y - 1) for x, y in P9_RING],
        "p3h": [vid(x - 1, y + 3) for x, y in P3H_COORDS],
        "p3v": [vid(x + 3, y - 1) for x, y in P3V_COORDS],
        "p1": vid(3, 3),
    }
    return b1, b2


def inter_piece_edges():
    # Inside B1 = [0,3]^2: Z^2 edges joining distinct pieces + diagonals of black squares (0,0),(2,0),(0,2)
    e1 = [
        (vid(0, 0), vid(1, 0)), (vid(0, 0), vid(0, 1)),
        (vid(1, 0), vid(1, 1)), (vid(2, 0), vid(2, 1)), (vid(3, 0), vid(3, 1)),
        (vid(0, 1), vid(1, 1)), (vid(0, 2), vid(1, 2)), (vid(0, 3), vid(1, 3)),
    ]
    e1 += both_diagonals(0, 0) + both_diagonals(2, 0) + both_diagonals(0, 2)
    # Inside B2 = [1,4]^2 (local = global - (1,1)): Z^2 edges joining distinct pieces
    e2 = [
        (vid(2, 0), vid(3, 0)), (vid(2, 1), vid(3, 1)), (vid(2, 2), vid(3, 2)),
        (vid(0, 2), vid(0, 3)), (vid(1, 2), vid(1, 3)), (vid(2, 2), vid(2, 3)),
        (vid(3, 2), vid(3, 3)), (vid(2, 3), vid(3, 3)),
    ]
    return e1, e2


# ---------------------------------------------------------------------------
# 3. Runtime combinatorial self-checks (8x8 torus + 2x2 Wierman benchmark)
# ---------------------------------------------------------------------------
def verify_lattice_and_tilings():
    """Verify on an 8x8 periodic torus (2x2 fundamental 4x4 periods):
      (a) Exact isomorphism L(Z^2_bond) == Z^2 + diagonals of all black unit squares (x+y even);
      (b) Exact vertex partition by (P9, P3h, P3v, P1) and both 4x4 tilings B1, B2;
      (c) Exact external and internal edge-set identities for Stage 1 and Stage 2;
      (d) Zero inter-piece edges touching P9 center vertices (4i+2, 4j+2) or within any piece.
    """
    L = 8
    verts = [(x, y) for y in range(L) for x in range(L)]
    norm = lambda u, v: (u, v) if u < v else (v, u)

    # (a) Explicit line-graph bijection on Z^2_bond:
    # Each bond-lattice vertex (u, v) has 4 incident bonds mapping to black unit square (u+v-1, u-v-1).
    # Verify on the LxL torus that the edges of Z^2 + black diagonals equal the union of K4s on black squares.
    e_z2 = set()
    for x, y in verts:
        e_z2.add(norm((x, y), ((x + 1) % L, y)))
        e_z2.add(norm((x, y), (x, (y + 1) % L)))
    e_lz2 = set(e_z2)
    black_k4_edges = set()
    n_black = 0
    for x, y in verts:
        if (x + y) % 2 == 0:
            n_black += 1
            sq = [(x, y), ((x + 1) % L, y), (x, (y + 1) % L), ((x + 1) % L, (y + 1) % L)]
            for i in range(4):
                for j in range(i + 1, 4):
                    black_k4_edges.add(norm(sq[i], sq[j]))
            e_lz2.add(norm(sq[0], sq[3]))
            e_lz2.add(norm(sq[1], sq[2]))
    assert n_black == (L * L) // 2
    assert e_lz2 == black_k4_edges, "L(Z^2) edge set != union of black K4s"
    # Every vertex belongs to exactly 2 black K4s -> degree 6 in L(Z^2)
    deg = {v: 0 for v in verts}
    for u, v in e_lz2:
        deg[u] += 1
        deg[v] += 1
    assert all(d == 6 for d in deg.values())

    # (b) Piece partition and B1/B2 tilings
    piece_of = {}
    centers = set()
    for x, y in verts:
        rx, ry = x % 4, y % 4
        bx, by = x // 4, y // 4
        if rx == 0 and ry == 0:
            piece_of[(x, y)] = ("P1", bx, by)
        elif rx > 0 and ry == 0:
            piece_of[(x, y)] = ("P3h", bx, by)
        elif rx == 0 and ry > 0:
            piece_of[(x, y)] = ("P3v", bx, by)
        else:
            piece_of[(x, y)] = ("P9", bx, by)
            if rx == 2 and ry == 2:
                centers.add((x, y))
    assert len(piece_of) == L * L and len(centers) == 4

    b1_of = {(x, y): (x // 4, y // 4) for x, y in verts}
    b2_of = {(x, y): (((x - 1) % L) // 4, ((y - 1) % L) // 4) for x, y in verts}
    # Check each B1 block and each B2 block is an exact union of 1 P9 + 1 P3h + 1 P3v + 1 P1
    for b_of in (b1_of, b2_of):
        by_blk = {}
        for v, blk in b_of.items():
            by_blk.setdefault(blk, []).append(v)
        assert len(by_blk) == 4
        for blk, vs in by_blk.items():
            assert len(vs) == 16
            kinds = sorted(piece_of[v][0] for v in vs)
            assert kinds == ["P1"] + ["P3h"] * 3 + ["P3v"] * 3 + ["P9"] * 9
            assert len({piece_of[v] for v in vs}) == 4

    # (c) Global inter-piece edge set E_inter of M_mid:
    # All Z^2 edges joining distinct pieces + diagonals of black squares (4i,4j), (4i+2,4j), (4i,4j+2).
    e_inter = {e for e in e_z2 if piece_of[e[0]] != piece_of[e[1]]}
    for bi in range(2):
        for bj in range(2):
            for ox, oy in ((0, 0), (2, 0), (0, 2)):
                gx, gy = 4 * bi + ox, 4 * bj + oy
                e_inter.add(norm((gx, gy), ((gx + 1) % L, (gy + 1) % L)))
                e_inter.add(norm(((gx + 1) % L, gy), (gx, (gy + 1) % L)))

    # (d) No edge of E_inter stays inside a single piece or touches any P9 center
    for u, v in e_inter:
        assert piece_of[u] != piece_of[v], f"Intra-piece edge in E_inter: {u}-{v}"
        assert u not in centers and v not in centers, f"Center vertex touched in E_inter: {u}-{v}"

    # Stage 1 check: external edges across B1 blocks match Z^2 exactly and touch only BND12;
    # internal inter-piece edges inside B1(0,0) match E1 exactly.
    bnd_set = set(BND12)
    ext_inter_b1 = {e for e in e_inter if b1_of[e[0]] != b1_of[e[1]]}
    ext_z2_b1 = {e for e in e_z2 if b1_of[e[0]] != b1_of[e[1]]}
    assert ext_inter_b1 == ext_z2_b1, "Stage 1 external edge mismatch!"
    for u, v in ext_inter_b1:
        assert vid(u[0] % 4, u[1] % 4) in bnd_set
        assert vid(v[0] % 4, v[1] % 4) in bnd_set

    e1_loc, e2_loc = inter_piece_edges()
    e1_norm = {norm(u, v) for u, v in e1_loc}
    e2_norm = {norm(u, v) for u, v in e2_loc}
    int_b1_00 = {
        norm(vid(u[0], u[1]), vid(v[0], v[1]))
        for u, v in e_inter
        if b1_of[u] == (0, 0) and b1_of[v] == (0, 0)
    }
    assert int_b1_00 == e1_norm, "Stage 1 internal inter-piece edge mismatch!"

    # Stage 2 check: external edges across B2 blocks match L(Z^2) exactly and touch only BND12;
    # internal inter-piece edges inside B2(0,0) match E2, and L(Z^2) inside B2(0,0) matches EL!
    ext_inter_b2 = {e for e in e_inter if b2_of[e[0]] != b2_of[e[1]]}
    ext_lz2_b2 = {e for e in e_lz2 if b2_of[e[0]] != b2_of[e[1]]}
    assert ext_inter_b2 == ext_lz2_b2, "Stage 2 external edge mismatch!"
    for u, v in ext_inter_b2:
        assert vid((u[0] - 1) % 4, (u[1] - 1) % 4) in bnd_set
        assert vid((v[0] - 1) % 4, (v[1] - 1) % 4) in bnd_set

    int_b2_00 = {
        norm(vid(u[0] - 1, u[1] - 1), vid(v[0] - 1, v[1] - 1))
        for u, v in e_inter
        if b2_of[u] == (0, 0) and b2_of[v] == (0, 0)
    }
    assert int_b2_00 == e2_norm, "Stage 2 internal inter-piece edge mismatch!"

    el_expected = {
        norm(u, v)
        for u, v in (
            z2_edges_4x4()
            + sum((both_diagonals(x, y) for x, y in ((0, 0), (2, 0), (0, 2), (2, 2), (1, 1))), [])
        )
    }
    int_lz2_b2_00 = {
        norm(vid(u[0] - 1, u[1] - 1), vid(v[0] - 1, v[1] - 1))
        for u, v in e_lz2
        if b2_of[u] == (0, 0) and b2_of[v] == (0, 0)
    }
    assert int_lz2_b2_00 == el_expected, "Stage 2 L(Z^2) internal edge mismatch!"


def verify_2x2_benchmark():
    """Cross-check exact subset-partition domination + Dinic flow on 2x2 C4 -> K4 (Wierman 1995)."""
    c4 = [(0, 1), (1, 2), (2, 3), (3, 0)]
    k4 = c4 + [(0, 2), (1, 3)]

    def dist2(edges, num, den):
        nbr = [[] for _ in range(4)]
        for u, v in edges:
            nbr[u].append(v)
            nbr[v].append(u)
        out = {}
        for mask in range(16):
            k = mask.bit_count()
            w = (num ** k) * ((den - num) ** (4 - k))
            lab = [0] * 4
            cur = 0
            for b in range(4):
                if (mask >> b) & 1 and lab[b] == 0:
                    cur += 1
                    lab[b] = cur
                    st = [b]
                    while st:
                        u = st.pop()
                        for nb in nbr[u]:
                            if (mask >> nb) & 1 and lab[nb] == 0:
                                lab[nb] = cur
                                st.append(nb)
            st_key = canon(lab)
            out[st_key] = out.get(st_key, 0) + w
        return out

    d_c4_s1 = dist2(c4, 5867, 10000)
    d_c4_fail = dist2(c4, 5866, 10000)
    d_k4_half = dist2(k4, 1, 2)
    sts = sorted(set(d_c4_s1) | set(d_k4_half))
    assert len(sts) == 18
    edges = [(i, j) for i in range(18) for j in range(18) if i != j and leq(sts[i], sts[j])]
    # 5867/10000 dominates K4(1/2); 5866/10000 does not
    mu_lo = [d_k4_half.get(s, 0) * (10000 ** 4) for s in sts]
    nu_ok = [d_c4_s1.get(s, 0) * (2 ** 4) for s in sts]
    nu_no = [d_c4_fail.get(s, 0) * (2 ** 4) for s in sts]
    ok1, _ = prove_domination_exact(mu_lo, nu_ok, 18, edges)
    ok2, _ = prove_domination_exact(mu_lo, nu_no, 18, edges)
    assert ok1 and not ok2, "2x2 Wierman benchmark sanity check failed!"


# ---------------------------------------------------------------------------
# 4. Block distributions, piece gluing, and elementary comparability DAG
# ---------------------------------------------------------------------------
def block_distribution_4x4(edges):
    nbr = [[] for _ in range(16)]
    for u, v in edges:
        nbr[u].append(v)
        nbr[v].append(u)
    res = {}
    for mask in range(1 << 16):
        lab = [0] * 16
        cur = 0
        arr = []
        for b in BND12:
            if not ((mask >> b) & 1):
                arr.append(0)
                continue
            if lab[b] == 0:
                cur += 1
                lab[b] = cur
                st = [b]
                while st:
                    u = st.pop()
                    for w in nbr[u]:
                        if ((mask >> w) & 1) and lab[w] == 0:
                            lab[w] = cur
                            st.append(w)
            arr.append(lab[b])
        key = canon(arr)
        c = res.get(key)
        if c is None:
            c = [0] * 17
            res[key] = c
        c[mask.bit_count()] += 1
    assert sum(sum(c) for c in res.values()) == (1 << 16)
    return res


def gen_p9_states():
    """All 648 subset-partitions of the 8-cycle ring with cyclically adjacent open sites merged."""
    res = set()
    for mask in range(256):
        if mask == 0:
            res.add((0,) * 8)
            continue
        if mask == 255:
            res.add((1,) * 8)
            continue
        z = 0
        while (mask >> z) & 1:
            z += 1
        runs = []
        step = 0
        while step < 8:
            i = (z + step) % 8
            if not ((mask >> i) & 1):
                step += 1
                continue
            run = []
            while step < 8 and ((mask >> ((z + step) % 8)) & 1):
                run.append((z + step) % 8)
                step += 1
            runs.append(run)
        r_cnt = len(runs)
        part = [0] * r_cnt

        def rec(idx, mx):
            if idx == r_cnt:
                arr = [0] * 8
                for r in range(r_cnt):
                    for pos in runs[r]:
                        arr[pos] = part[r]
                res.add(canon(arr))
                return
            for c in range(1, mx + 2):
                part[idx] = c
                rec(idx + 1, max(mx, c))

        rec(0, 0)
    out = sorted(res)
    assert len(out) == 648
    return out


P3_STATES = tuple(
    canon(a)
    for a in (
        (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
        (1, 1, 0), (0, 1, 1), (1, 1, 1), (1, 0, 2), (1, 0, 1),
    )
)


def glue_pieces(place, inter, s9, s3h, s3v, s1):
    par = list(range(16))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    def unite(a, b):
        a, b = find(a), find(b)
        if a != b:
            par[a] = b

    opn = [False] * 16
    for verts, st in ((place["p9"], s9), (place["p3h"], s3h), (place["p3v"], s3v)):
        first = {}
        for v, c in zip(verts, st):
            if c:
                opn[v] = True
                if c in first:
                    unite(first[c], v)
                else:
                    first[c] = v
    if s1:
        opn[place["p1"]] = True
    for u, v in inter:
        if opn[u] and opn[v]:
            unite(u, v)
    return canon([find(b) + 1 if opn[b] else 0 for b in BND12])


def build_elem_orbit_edges(reps, orb_map):
    """Build elementary upward comparability edges on the Z_2 orbit poset and verify EVERY edge."""
    edges = set()
    for u, s in enumerate(reps):
        mx = max(s)
        # Move 1: merge any two open components
        if mx >= 2:
            for c1 in range(1, mx + 1):
                for c2 in range(c1 + 1, mx + 1):
                    s2 = canon([c1 if x == c2 else x for x in s])
                    v = orb_map.get(s2)
                    if v is not None and v != u:
                        edges.add((u, v))
        # Move 2: open one closed boundary vertex (merging with adjacent open boundary neighbors,
        # and if not directly present, also optionally merging with one existing component)
        for i in range(12):
            if s[i] != 0:
                continue
            a = s[(i - 1) % 12]
            b = s[(i + 1) % 12]
            arr = list(s)
            if a == 0 and b == 0:
                nc = mx + 1
                arr[i] = nc
            elif a > 0 and b == 0:
                nc = a
                arr[i] = a
            elif a == 0 and b > 0:
                nc = b
                arr[i] = b
            else:
                nc = a
                arr[i] = a
                if b != a:
                    arr = [a if x == b else x for x in arr]
            s2 = canon(arr)
            v = orb_map.get(s2)
            if v is not None and v != u:
                edges.add((u, v))
            elif mx >= 1:
                for c in set(arr) - {0, nc}:
                    s3 = canon([c if x == nc else x for x in arr])
                    v3 = orb_map.get(s3)
                    if v3 is not None and v3 != u:
                        edges.add((u, v3))
    edges = sorted(edges)
    # Explicit audit: every edge (u, v) must satisfy rep[u] <= rep[v] or rep[u] <= sigma(rep[v])
    for u, v in edges:
        ru, rv = reps[u], reps[v]
        assert leq(ru, rv) or leq(ru, apply_sigma12(rv)), f"Invalid orbit comparability {u}->{v}"
    return edges


# ---------------------------------------------------------------------------
# 5. Exact arbitrary-precision integer Dinic max-flow + conservation audit
# ---------------------------------------------------------------------------
def prove_domination_exact(mu, nu, n, edges):
    """Prove mu <=_st nu (exact nonnegative integer masses of equal sum) by computing an
    exact nonnegative integer flow f(u -> v) >= 0 on verified comparability edges and
    independently auditing flow conservation at every node."""
    total = sum(mu)
    assert total == sum(nu) and total > 0
    S, T, N = n, n + 1, n + 2
    adj = [[] for _ in range(N)]

    def add(u, v, cap):
        adj[u].append([v, cap, len(adj[v])])
        adj[v].append([u, 0, len(adj[u]) - 1])

    sup = 0
    dem = 0
    for i in range(n):
        d = mu[i] - nu[i]
        if d > 0:
            add(S, i, d)
            sup += d
        elif d < 0:
            add(i, T, -d)
            dem += -d
    assert sup == dem
    INF = sup + 1
    refs = []
    for u, v in edges:
        refs.append((u, v, len(adj[u])))
        add(u, v, INF)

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
        pu = [S]
        pe = []
        while pu:
            u = pu[-1]
            if u == T:
                b = INF
                for a, ei in zip(pu[:-1], pe):
                    c = adj[a][ei][1]
                    if c < b:
                        b = c
                k_sat = -1
                for idx, (a, ei) in enumerate(zip(pu[:-1], pe)):
                    ed = adj[a][ei]
                    ed[1] -= b
                    adj[ed[0]][ed[2]][1] += b
                    if ed[1] == 0 and k_sat < 0:
                        k_sat = idx
                flow += b
                pu = pu[: k_sat + 1]
                pe = pe[:k_sat]
                continue
            lu = level[u] + 1
            eu = adj[u]
            n_eu = len(eu)
            adv = False
            while it[u] < n_eu:
                ei = it[u]
                v, cap, _ = eu[ei]
                if cap > 0 and level[v] == lu:
                    pe.append(ei)
                    pu.append(v)
                    adv = True
                    break
                it[u] += 1
            if not adv:
                pu.pop()
                if pe:
                    pe.pop()
                    it[pu[-1]] += 1

    if flow != sup:
        return False, sup - flow

    # Independent flow conservation audit
    net = [0] * n
    nnz = 0
    for u, v, ei in refs:
        f_uv = INF - adj[u][ei][1]
        assert f_uv >= 0, "Negative flow detected!"
        if f_uv > 0:
            net[u] -= f_uv
            net[v] += f_uv
            nnz += 1
    for i in range(n):
        assert mu[i] + net[i] == nu[i], f"Flow conservation failed at orbit {i}"
    return True, nnz


# ---------------------------------------------------------------------------
# 6. Main certification routine
# ---------------------------------------------------------------------------
def main():
    assert Fraction(Q2_NUM, Q2_DEN) > Fraction(1, 2), "q_2 must be strictly above 1/2!"
    assert Fraction(P0_NUM, P0_DEN) == Fraction(HI_STR)

    # Step 1: Combinatorial & small-block self-checks
    verify_lattice_and_tilings()
    verify_2x2_benchmark()

    # Step 2: Reconstruct P9 orbits & verify exact normalization + Z_2 invariance of (W9, W3, W1)
    p9 = gen_p9_states()
    p9_idx = {s: i for i, s in enumerate(p9)}
    p9_orbs = []
    seen = set()
    for s in p9:
        if s in seen:
            continue
        m = sorted({s, apply_sigma9(s)})
        seen.update(m)
        p9_orbs.append([p9_idx[x] for x in m])
    assert len(p9_orbs) == 360

    w9 = [0] * len(p9)
    for oid, val in W9_ORBITS:
        assert val > 0
        for i in p9_orbs[oid]:
            w9[i] = val
    assert sum(w9) == D9 and all(x >= 0 for x in w9)
    for i, s in enumerate(p9):
        assert w9[i] == w9[p9_idx[apply_sigma9(s)]], "W9 not sigma9-invariant!"
    assert len(W3) == 9 and sum(W3) == D3 and all(x >= 0 for x in W3)
    assert len(W1) == 2 and sum(W1) == D1 and all(x >= 0 for x in W1)

    # Step 3: Exact 4x4 block distributions for Z^2(p_0) and L(Z^2)(q_2)
    e_base = z2_edges_4x4()
    dz = block_distribution_4x4(e_base)
    e_lz2 = e_base + sum((both_diagonals(x, y) for x, y in ((0, 0), (2, 0), (0, 2), (2, 2), (1, 1))), [])
    dl = block_distribution_4x4(e_lz2)

    v1_full = {}
    for s, c in dz.items():
        v1_full[s] = sum(c[k] * (P0_NUM ** k) * ((P0_DEN - P0_NUM) ** (16 - k)) for k in range(17))
    v2_full = {}
    for s, c in dl.items():
        v2_full[s] = sum(c[k] * (Q2_NUM ** k) * ((Q2_DEN - Q2_NUM) ** (16 - k)) for k in range(17))
    assert sum(v1_full.values()) == P0_DEN ** 16
    assert sum(v2_full.values()) == Q2_DEN ** 16

    # Step 4: Exact glued distributions of M_mid on B1 and B2
    b1_p, b2_p = placements()
    e1_int, e2_int = inter_piece_edges()
    m1_full = {}
    m2_full = {}
    nz_p9 = [(i, w9[i], p9[i]) for i in range(len(p9)) if w9[i] > 0]
    nz_p3 = [(i, W3[i], P3_STATES[i]) for i in range(9) if W3[i] > 0]
    nz_p1 = [(i, W1[i]) for i in range(2) if W1[i] > 0]
    for _, w_9, s9 in nz_p9:
        for _, w_h, sh in nz_p3:
            w9h = w_9 * w_h
            for _, w_v, sv in nz_p3:
                w9hv = w9h * w_v
                for s1, w_1 in nz_p1:
                    w = w9hv * w_1
                    st1 = glue_pieces(b1_p, e1_int, s9, sh, sv, s1)
                    st2 = glue_pieces(b2_p, e2_int, s9, sh, sv, s1)
                    m1_full[st1] = m1_full.get(st1, 0) + w
                    m2_full[st2] = m2_full.get(st2, 0) + w

    dm = D9 * D3 * D3 * D1
    assert sum(m1_full.values()) == dm
    assert sum(m2_full.values()) == dm

    # Explicitly verify exact Z_2 symmetry on FULL state distributions before quotienting!
    for d in (v1_full, m1_full, v2_full, m2_full):
        for s, val in d.items():
            assert d.get(apply_sigma12(s), 0) == val, "Distribution not Z_2-invariant!"

    # Step 5: Build Z_2 orbit posets and verified elementary comparability edges
    st1_all = set(v1_full) | set(m1_full)
    st2_all = set(v2_full) | set(m2_full)
    reps1 = sorted({min(s, apply_sigma12(s)) for s in st1_all})
    reps2 = sorted({min(s, apply_sigma12(s)) for s in st2_all})
    o1 = {s: i for i, r in enumerate(reps1) for s in (r, apply_sigma12(r))}
    o2 = {s: i for i, r in enumerate(reps2) for s in (r, apply_sigma12(r))}

    edges1 = build_elem_orbit_edges(reps1, o1)
    edges2 = build_elem_orbit_edges(reps2, o2)

    m1_orb = [0] * len(reps1)
    v1_orb = [0] * len(reps1)
    for s, val in m1_full.items():
        m1_orb[o1[s]] += val
    for s, val in v1_full.items():
        v1_orb[o1[s]] += val

    m2_orb = [0] * len(reps2)
    v2_orb = [0] * len(reps2)
    for s, val in m2_full.items():
        m2_orb[o2[s]] += val
    for s, val in v2_full.items():
        v2_orb[o2[s]] += val

    # Step 6: Certify Stage 1 (M_mid <=_st Z^2(p_0)) and Stage 2 (L(Z^2)(q_2) <=_st M_mid)
    scale_p0 = P0_DEN ** 16
    scale_q2 = Q2_DEN ** 16
    ok1, nnz1 = prove_domination_exact(
        [m * scale_p0 for m in m1_orb], [v * dm for v in v1_orb], len(reps1), edges1
    )
    assert ok1, "Stage 1 stochastic domination failed!"

    ok2, nnz2 = prove_domination_exact(
        [v * dm for v in v2_orb], [m * scale_q2 for m in m2_orb], len(reps2), edges2
    )
    assert ok2, "Stage 2 stochastic domination failed!"

    print(
        f"Certified p_c^site(Z^2) <= {P0_NUM}/{P0_DEN} via q_2={Q2_NUM}/{Q2_DEN} > 1/2: "
        f"Stage1(orbs={len(reps1)}, edges={len(edges1)}, flow_nnz={nnz1}), "
        f"Stage2(orbs={len(reps2)}, edges={len(edges2)}, flow_nnz={nnz2})"
    )
    print(json.dumps({"interval": [LO_STR, HI_STR]}))


if __name__ == "__main__":
    main()
