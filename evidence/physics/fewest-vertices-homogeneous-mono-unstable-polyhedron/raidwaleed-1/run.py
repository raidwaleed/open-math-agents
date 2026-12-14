"""Certified bounds 9 <= V_U <= 14 for the fewest vertices of a homogeneous mono-unstable polyhedron.

This script proves BOTH ends of the interval [9, 14] from scratch using 100% exact
rational (fractions.Fraction) and outward-rounded exact integer (int64) interval
arithmetic (zero floating-point operations in any decision or proof step, zero libm
trigonometry, zero external solver certificates):

PART I — CERTIFIED UPPER BOUND (V_U <= 14):
  Constructs an explicit C_s-symmetric 14-vertex (E = 30, F = 18) convex polyhedron
  P = conv(v_0, ..., v_13) with exact rational coordinates (x, y with denominator 1000;
  9 vertices in the flat roof plane z = 0 and 5 keel vertices in z < 0 with denominator
  50000). Using pure fractions.Fraction arithmetic, verifies:
    1. Exact convex hull by supporting-plane enumeration, strict 2D polygon convexity
       of all 18 faces, twin-edge pairing across non-coplanar faces, Euler's formula
       V - E + F = 14 - 30 + 18 = 2, and rank-3 incident face normals at all 14 vertices.
    2. Positive volume and exact tetrahedral-decomposition centroid G strictly inside P.
    3. Strict nondegeneracy: (w - v) . (v - G) != 0 for every edge (v, w) of P.
    4. Unique unstable vertex: v_0 = (-1, 0, 0) is the unique vertex with
       (w - v) . (v - G) < 0 for all adjacent vertices w (and cross-checked over all w).

PART II — CERTIFIED LOWER BOUND (V_U >= 9):
  Rules out all V in {4, 5, 6, 7, 8} (all 196 unlabeled rooted spanning trees) via:
    1. Thales-Ball Spanning Tree Lemma: WLOG G = 0 and unique unstable vertex v_0 = (-1,0,0).
       Every v_i (i >= 1) is non-unstable, hence has a neighbor p(i) with (v_{p(i)} - v_i).v_i >= 0,
       implying |v_{p(i)}| > |v_i|, theta_i = angle(v_{p(i)}, v_i) in (0, pi/2), and
       |v_i| <= |v_{p(i)}| cos(theta_i). Thus p defines a spanning rooted tree T rooted at 0.
    2. All-Vertex Star-Triangulation Theorem: Starring P from any vertex v_k partitions P
       into interior-disjoint tetrahedra conv(v_k, v_a, v_b, v_c) with a,b,c != k distinct.
       Since G(P) = 0 is a positive volume-weighted average of (v_k + v_a + v_b + v_c)/4,
       for every unit vector u in S^2:
           max_{a < b < c, != k} (v_a + v_b + v_c) . u >= -v_k . u.
    3. Root-Peeling, Two-Direction (rdeg=2), and Orthogonal-Vector w_m (rdeg=1 trunk-2)
       Reductions:
       - Depth bound M_d via spherical triangle inequality & log-concavity of cos on [0, pi/2].
       - Exact leaf elimination: max_{th in [0,pi/2]} cos(th)*max(0, -cos(min(pi, L+th)))
         <= (1 - cos(min(pi, L))) / 2, and similarly for w_m.
       - Root peeling (rdeg = 1): starring from v_0 in direction w_1 = -v_1/|v_1| cancels
         cos(theta_1) and reduces T to the (V-1)-vertex subtree T_1.
       - Two-direction bound (rdeg = 2 with leaf child of v_0): combines u = +x and w_1 = -v_1/|v_1|
         using exact Thales-ball bound v_leaf . w_1 <= (1 - cos(theta_1)) / 2; for the
         8-vertex path-plus-leaf tree [0,0,1,2,3,4,5,0], splits on theta_1 + theta_2 <= pi/2
         (where Jensen log-concavity cos(th2)cos(th3) <= cos((th2+th3)/2)^2 reduces to 5D)
         vs theta_1 + theta_2 >= pi/2.
       - Trunk-2 orthogonal-vector bound (rdeg = 1 with v_0 -> v_1 -> v_2): if alpha = angle(v_0,v_2)
         <= pi/2, starring from v_1 in w_2 = -v_2/|v_2| reduces to the (V-2)-vertex subtree T_2;
         if alpha > pi/2, w_m = (-v_2_hat + cos(alpha)*v_0_hat)/sin(alpha) satisfies
         v_0.w_m = 0, v_1.w_m = (-cos(th2) + cos(alpha)*cos(th1))/sin(alpha) < 0, and
         -v_2.w_m = |v_2|*sin(alpha), yielding a third exact inequality starred from v_2.
    4. Exhaustive exact int64 interval branch-and-bound (scale S = 10^8, exact Machin pi,
       exact alternating-Taylor certified cosine lookup table) certifies every single
       unlabeled rooted tree for V = 4, 5, 6, 7, 8 impossible.
"""

from fractions import Fraction
from functools import lru_cache
import json
import numpy as np


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


# =============================================================================
# PART I: EXACT RATIONAL VERIFICATION OF V = 14 MONO-UNSTABLE POLYHEDRON
# =============================================================================

DENOM_XY = 1000
DENOM_Z = 50000
VERTICES_14_INT = [
    (-1000, 0, 0),
    (-624, 484, 0),
    (-624, -484, 0),
    (-341, 636, 0),
    (-341, -636, 0),
    (-65, 663, -148),
    (-65, -663, -148),
    (176, 592, 0),
    (176, -592, 0),
    (357, 449, -691),
    (357, -449, -691),
    (462, 267, 0),
    (462, -267, 0),
    (461, 0, -1002),
]


def vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vdot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vcross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def det3(a, b, c):
    return vdot(a, vcross(b, c))


def verify_upper_bound_14():
    pts = [
        (Fraction(x, DENOM_XY), Fraction(y, DENOM_XY), Fraction(z, DENOM_Z))
        for x, y, z in VERTICES_14_INT
    ]
    n = len(pts)
    require(n == 14, "Expected 14 vertices")
    require(len(set(pts)) == n, "Duplicate vertices")

    # 1. Exact convex hull by enumerating all supporting planes spanned by triples
    faces_map = {}
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                nu = vcross(vsub(pts[j], pts[i]), vsub(pts[k], pts[i]))
                if nu == (0, 0, 0):
                    continue
                d = vdot(nu, pts[i])
                has_pos = False
                has_neg = False
                on_plane = []
                for m in range(n):
                    val = vdot(nu, pts[m]) - d
                    if val > 0:
                        has_pos = True
                    elif val < 0:
                        has_neg = True
                    else:
                        on_plane.append(m)
                    if has_pos and has_neg:
                        break
                if has_pos and has_neg:
                    continue
                if has_pos:
                    nu = (-nu[0], -nu[1], -nu[2])
                    d = -d
                require(all(vdot(nu, pts[m]) <= d for m in range(n)), "Supporting plane violated")
                require(any(vdot(nu, pts[m]) < d for m in range(n)), "Degenerate flat hull")
                key = tuple(on_plane)
                if key not in faces_map:
                    faces_map[key] = (nu, d)

    # 2. Order face vertices strictly CCW viewed from outside (+nu)
    faces = []
    for on_plane, (nu, d) in sorted(faces_map.items()):
        on_list = list(on_plane)
        start = min(on_list, key=lambda idx: pts[idx])
        ordered = [start]
        remaining = set(on_list) - {start}
        while remaining:
            cur = ordered[-1]
            nxt = None
            for cand in sorted(remaining):
                edge = vsub(pts[cand], pts[cur])
                inward = vcross(nu, edge)
                if all(
                    vdot(inward, vsub(pts[o], pts[cur])) >= 0
                    for o in on_list
                    if o != cur and o != cand
                ):
                    collinear_between = False
                    for o in on_list:
                        if o == cur or o == cand:
                            continue
                        if vcross(edge, vsub(pts[o], pts[cur])) == (0, 0, 0):
                            t = vdot(vsub(pts[o], pts[cur]), edge)
                            if 0 < t < vdot(edge, edge):
                                collinear_between = True
                                break
                    if not collinear_between:
                        nxt = cand
                        break
            require(nxt is not None, f"Failed to wrap face {on_list}")
            ordered.append(nxt)
            remaining.remove(nxt)
        m = len(ordered)
        require(m == len(on_list), "Non-extreme vertex on face")
        for idx in range(m):
            a = pts[ordered[idx]]
            b = pts[ordered[(idx + 1) % m]]
            c = pts[ordered[(idx + 2) % m]]
            turn = vdot(nu, vcross(vsub(b, a), vsub(c, b)))
            require(turn > 0, f"Non-strict convex corner on face {ordered}")
        faces.append((ordered, nu, d))

    # 3. Verify edge graph, twin edges, rank-3 extreme vertices, and Euler's formula
    directed_edges = {}
    adj = {i: set() for i in range(n)}
    for fi, (ordered, nu, d) in enumerate(faces):
        m = len(ordered)
        for idx in range(m):
            u = ordered[idx]
            v = ordered[(idx + 1) % m]
            require((u, v) not in directed_edges, "Duplicate directed edge")
            directed_edges[(u, v)] = fi
            adj[u].add(v)
            adj[v].add(u)

    for (u, v), fi in directed_edges.items():
        require((v, u) in directed_edges, f"Missing twin edge ({u}, {v})")
        fj = directed_edges[(v, u)]
        require(fi != fj, "Self-twin edge")
        require(vcross(faces[fi][1], faces[fj][1]) != (0, 0, 0), "Coplanar adjacent faces")

    incident_faces = {i: [] for i in range(n)}
    for ordered, nu, d in faces:
        for v in ordered:
            incident_faces[v].append(nu)

    for i in range(n):
        normals = incident_faces[i]
        require(len(normals) >= 3, f"Vertex {i} has fewer than 3 incident faces")
        has_rank3 = False
        for a in range(len(normals)):
            for b in range(a + 1, len(normals)):
                for c in range(b + 1, len(normals)):
                    if det3(normals[a], normals[b], normals[c]) != 0:
                        has_rank3 = True
                        break
                if has_rank3:
                    break
            if has_rank3:
                break
        require(has_rank3, f"Vertex {i} incident normals do not span R^3")

    v_cnt = n
    f_cnt = len(faces)
    e_cnt = len(directed_edges) // 2
    require(v_cnt - e_cnt + f_cnt == 2, f"Euler check failed: {v_cnt}-{e_cnt}+{f_cnt}")

    # 4. Exact volume and centroid via oriented tetrahedral decomposition from O = pts[0]
    O = pts[0]
    vol6 = Fraction(0)
    gsum = [Fraction(0), Fraction(0), Fraction(0)]
    for ordered, nu, d in faces:
        a = vsub(pts[ordered[0]], O)
        for idx in range(1, len(ordered) - 1):
            b = vsub(pts[ordered[idx]], O)
            c = vsub(pts[ordered[idx + 1]], O)
            w = det3(a, b, c)
            require(w >= 0, "Negative oriented tetrahedron volume")
            vol6 += w
            gsum[0] += w * (a[0] + b[0] + c[0])
            gsum[1] += w * (a[1] + b[1] + c[1])
            gsum[2] += w * (a[2] + b[2] + c[2])

    require(vol6 > 0, "Zero volume")
    G = (
        O[0] + gsum[0] / (4 * vol6),
        O[1] + gsum[1] / (4 * vol6),
        O[2] + gsum[2] / (4 * vol6),
    )

    for ordered, nu, d in faces:
        require(vdot(nu, G) < d, "Centroid not strictly in interior")

    # 5. Exact unstable-vertex classification and strict nondegeneracy check
    unstable_vertices = []
    for i in range(n):
        vg = vsub(pts[i], G)
        adj_dots = [vdot(vsub(pts[j], pts[i]), vg) for j in sorted(adj[i])]
        require(all(val != 0 for val in adj_dots), f"Degenerate edge at vertex {i}")
        is_unstable_adj = all(val < 0 for val in adj_dots)
        all_dots = [vdot(vsub(pts[j], pts[i]), vg) for j in range(n) if j != i]
        is_unstable_all = all(val < 0 for val in all_dots)
        require(is_unstable_adj == is_unstable_all, f"Convexity inconsistency at vertex {i}")
        if is_unstable_adj:
            unstable_vertices.append(i)

    require(unstable_vertices == [0], f"Expected unique unstable [0], got {unstable_vertices}")

    d2_0 = vdot(vsub(pts[0], G), vsub(pts[0], G))
    for i in range(1, n):
        d2_i = vdot(vsub(pts[i], G), vsub(pts[i], G))
        require(d2_0 > d2_i, f"v_0 not strictly farthest vs v_{i}")

    print("Part I — Upper Bound V_U <= 14 (exact Fraction verification):")
    print(f"  V = {v_cnt}, E = {e_cnt}, F = {f_cnt} (V - E + F = {v_cnt - e_cnt + f_cnt})")
    print(f"  Volume = {vol6 / 6} (~{float(vol6 / 6):.8f})")
    print(f"  Centroid G = ({float(G[0]):+.8f}, {float(G[1]):+.8f}, {float(G[2]):+.8f})")
    print(f"  Unstable vertices = {unstable_vertices} (U = 1, strictly nondegenerate)")


# =============================================================================
# PART II: EXACT INT64 INTERVAL PROOF OF LOWER BOUND V_U >= 9 (ALL V <= 8)
# =============================================================================

# Fixed-point exact integer scale S = 10^8 -> S * S = 10^16 < 2^63 - 1 (exact int64)
S = 10**8


def exact_atan_inv_frac(m, terms):
    s = Fraction(0)
    for k in range(terms):
        term = Fraction(1, (2 * k + 1) * (m ** (2 * k + 1)))
        s = s + term if k % 2 == 0 else s - term
    nxt = Fraction(1, (2 * terms + 1) * (m ** (2 * terms + 1)))
    return (s, s + nxt) if terms % 2 == 0 else (s - nxt, s)


def build_exact_trig_constants():
    a5_lo, a5_hi = exact_atan_inv_frac(5, 14)
    a239_lo, a239_hi = exact_atan_inv_frac(239, 6)
    pi_lo_f = 16 * a5_lo - 4 * a239_hi
    pi_hi_f = 16 * a5_hi - 4 * a239_lo
    pi_lo = (pi_lo_f.numerator * S) // pi_lo_f.denominator
    pi_hi = (pi_hi_f.numerator * S + pi_hi_f.denominator - 1) // pi_hi_f.denominator
    require(314159264 <= pi_lo <= pi_hi <= 314159267, f"Machin pi sanity failed: {pi_lo}..{pi_hi}")
    half_pi_lo = pi_lo // 2
    half_pi_hi = (pi_hi + 1) // 2
    three_half_pi_lo = (3 * pi_lo) // 2

    h = 9587
    n_grid = (pi_hi + h - 1) // h
    xs = np.arange(n_grid + 1, dtype=np.int64) * h
    require(int(xs[-1]) >= pi_hi and int(xs[-2]) < pi_lo, "Grid boundary sanity failed")

    def cos_half_iv(x_lo, x_hi):
        def point_taylor(x):
            t_lo = np.full_like(x, S)
            t_hi = np.full_like(x, S)
            s_lo = np.full_like(x, S)
            s_hi = np.full_like(x, S)
            for k in range(1, 10):
                d = (2 * k - 1) * (2 * k)
                p_lo = (t_lo * x) // S
                p_lo = (p_lo * x) // S
                t_lo = p_lo // d

                p_hi = (t_hi * x + (S - 1)) // S
                p_hi = (p_hi * x + (S - 1)) // S
                t_hi = (p_hi + d - 1) // d

                if k % 2 == 1:
                    s_lo = s_lo - t_hi
                    s_hi = s_hi - t_lo
                else:
                    s_lo = s_lo + t_lo
                    s_hi = s_hi + t_hi
            d10 = 19 * 20
            p_hi = (t_hi * x + (S - 1)) // S
            p_hi = (p_hi * x + (S - 1)) // S
            rem_hi = (p_hi + d10 - 1) // d10
            return np.maximum(-S, s_lo), np.minimum(S, s_hi + rem_hi)

        c_lo, _ = point_taylor(x_hi)
        _, c_hi = point_taylor(x_lo)
        return c_lo, c_hi

    first = xs <= half_pi_hi
    x1 = np.where(first, xs, 0)
    c1_lo, c1_hi = cos_half_iv(x1, x1)

    y_lo = np.where(first, 0, np.maximum(0, pi_lo - xs))
    y_hi = np.where(first, 0, np.maximum(0, pi_hi - xs))
    cy_lo, cy_hi = cos_half_iv(y_lo, y_hi)

    cos_lo = np.where(first, c1_lo, -cy_hi)
    cos_hi = np.where(first, c1_hi, -cy_lo)
    cos_lo[0] = S
    cos_hi[0] = S
    cos_lo[-1] = -S
    cos_hi[-1] = cos_hi[-2]
    require(bool(np.all(cos_lo <= cos_hi)), "Cosine table interval inversion")

    # Cross-check against exact Fraction Taylor at sample grid points
    for idx in (0, n_grid // 6, n_grid // 3, n_grid // 2):
        xf = Fraction(int(xs[idx]), S)
        sf = Fraction(0)
        px = Fraction(1)
        fact = 1
        for k in range(10):
            sf = sf + px / fact if k % 2 == 0 else sf - px / fact
            px *= xf * xf
            fact *= (2 * k + 1) * (2 * k + 2)
        rem = px / fact
        require(
            Fraction(int(cos_lo[idx]), S) <= sf and sf + rem <= Fraction(int(cos_hi[idx]), S),
            f"Cosine table cross-check failed at idx={idx}",
        )

    return pi_lo, pi_hi, half_pi_lo, half_pi_hi, three_half_pi_lo, n_grid, h, cos_lo, cos_hi


(
    PI_LO,
    PI_HI,
    HALF_PI_LO,
    HALF_PI_HI,
    THREE_HALF_PI_LO,
    N_GRID,
    H,
    COS_LO_ARR,
    COS_HI_ARR,
) = build_exact_trig_constants()


def vmul_hi(a, b):
    return (a * b + (S - 1)) // S


def vdiv_hi(a, b):
    return (a * S + (b - 1)) // b


def vcos_hi(x_lo):
    idx = np.clip(x_lo // H, 0, N_GRID)
    res = COS_HI_ARR[idx]
    res = np.where(x_lo <= 0, S, res)
    res = np.where(x_lo >= PI_HI, -S, res)
    return res


def vcos_lo(x_hi):
    idx = np.clip((x_hi + (H - 1)) // H, 0, N_GRID)
    res = COS_LO_ARR[idx]
    res = np.where(x_hi <= 0, S, res)
    res = np.where(x_hi >= PI_LO, -S, res)
    return res


def vneg_cos_hi(x_hi):
    val = np.maximum(0, -vcos_lo(x_hi))
    val = np.where(x_hi <= HALF_PI_LO, 0, val)
    val = np.where(x_hi >= PI_LO, S, val)
    return val


def vleaf_g_hi(L_hi):
    val = (S - vcos_lo(L_hi) + 1) // 2
    val = np.where(L_hi <= 0, 0, val)
    val = np.where(L_hi >= PI_LO, S, val)
    return val


def vleaf_gm_hi(A_lo):
    val = (S + vcos_hi(np.maximum(0, A_lo)) + 1) // 2
    val = np.where(A_lo <= 0, S, val)
    val = np.where(A_lo >= PI_HI, 0, val)
    return val


def vsin_lo_pi2_pi(al_hi):
    arg_hi = np.maximum(0, al_hi - HALF_PI_LO)
    val = np.maximum(0, vcos_lo(arg_hi))
    val = np.where(al_hi >= PI_LO, 0, val)
    return val


def vtop3_sum(vals_list):
    M = np.stack(vals_list, axis=0)
    if M.shape[0] <= 3:
        return M.sum(axis=0)
    return np.partition(M, -3, axis=0)[-3:, :].sum(axis=0)


@lru_cache(None)
def gen_rooted_trees(n):
    if n == 1:
        return [()]
    res = []

    def gen_parts(rem, max_p, cur):
        if rem == 0:
            res.append(tuple(cur))
            return
        for p in range(min(rem, max_p), 0, -1):
            for t in gen_rooted_trees(p):
                if not cur or (p, t) <= cur[-1]:
                    gen_parts(rem - p, p, cur + [(p, t)])

    gen_parts(n - 1, n - 1, [])
    return res


def to_parents(t):
    pars = [0]

    def dfs(sub, pid):
        for _, ch in sub:
            nid = len(pars)
            pars.append(pid)
            dfs(ch, nid)

    dfs(t, 0)
    return pars


def get_depths(pars):
    d = [0] * len(pars)
    for i in range(1, len(pars)):
        d[i] = d[pars[i]] + 1
    return d


def split_batch(lo, hi):
    widths = hi - lo
    j = np.argmax(widths, axis=1)
    idx = np.arange(len(lo))
    if bool(np.any(widths[idx, j] <= 1)):
        return None, None
    mid = (lo[idx, j] + hi[idx, j]) // 2
    lo1 = lo.copy()
    hi1 = hi.copy()
    lo2 = lo.copy()
    hi2 = hi.copy()
    hi1[idx, j] = mid
    lo2[idx, j] = mid
    return np.concatenate([lo1, lo2], axis=0), np.concatenate([hi1, hi2], axis=0)


def run_bnb(eval_alive_fn, lo0, hi0, max_boxes=None):
    stack = [(lo0, hi0)]
    total = 0
    chunk = 32768
    while stack:
        lo, hi = stack.pop()
        total += len(lo)
        if max_boxes is not None and total > max_boxes:
            return False, total
        alive_mask, lo_t, hi_t = eval_alive_fn(lo, hi)
        if not bool(np.any(alive_mask)):
            continue
        lo_n, hi_n = split_batch(lo_t[alive_mask], hi_t[alive_mask])
        if lo_n is None:
            return False, total
        for start in range(0, len(lo_n), chunk):
            stack.append((lo_n[start : start + chunk], hi_n[start : start + chunk]))
    return True, total


def certify_1d_tree(pars, max_boxes=None):
    n = len(pars)
    require(pars[0] == 0 and all(0 <= pars[i] < i for i in range(1, n)), "Invalid tree")
    has_child = [False] * n
    for i in range(1, n):
        has_child[pars[i]] = True
    internal = [i for i in range(1, n) if has_child[i]]
    leaves = [i for i in range(1, n) if not has_child[i]]
    k = len(internal)
    int_idx = {node: idx for idx, node in enumerate(internal)}

    def eval_alive(lo, hi):
        B = len(lo)
        r_hi = [np.full(B, S, dtype=np.int64)] * n
        L_hi = [np.zeros(B, dtype=np.int64)] * n
        xs = []
        for node in internal:
            p = pars[node]
            idx = int_idx[node]
            r_hi[node] = vmul_hi(r_hi[p], np.maximum(0, vcos_hi(lo[:, idx])))
            L_hi[node] = L_hi[p] + hi[:, idx]
            xs.append(vmul_hi(r_hi[node], vneg_cos_hi(L_hi[node])))
        for node in leaves:
            p = pars[node]
            xs.append(vmul_hi(r_hi[p], vleaf_g_hi(L_hi[p])))
        return vtop3_sum(xs) >= S, lo, hi

    lo0 = np.zeros((1, k), dtype=np.int64)
    hi0 = np.full((1, k), HALF_PI_HI, dtype=np.int64)
    return run_bnb(eval_alive, lo0, hi0, max_boxes=max_boxes)


def certify_rdeg2_path8():
    # Case 1 (th1 + th2 <= pi/2): v2 contributes 0 to both A (+x) and B (w_1);
    # log-concavity of cos on [0, pi/2] gives cos(th2)*cos(th3) <= cos((th2+th3)/2)^2 (5D).
    def eval_c1(lo, hi):
        th1_lo, th1_hi = lo[:, 0], hi[:, 0]
        s23_lo, s23_hi = lo[:, 1], hi[:, 1]
        c1_hi = np.maximum(0, vcos_hi(th1_lo))
        c1_lo = np.maximum(0, vcos_lo(th1_hi))
        ch = np.maximum(0, vcos_hi(s23_lo // 2))
        r3 = vmul_hi(ch, ch)
        r4 = vmul_hi(r3, np.maximum(0, vcos_hi(lo[:, 2])))
        r5 = vmul_hi(r4, np.maximum(0, vcos_hi(lo[:, 3])))
        r6 = vmul_hi(r5, np.maximum(0, vcos_hi(lo[:, 4])))
        L3 = s23_hi
        L4 = L3 + hi[:, 2]
        L5 = L4 + hi[:, 3]
        L6 = L5 + hi[:, 4]
        xs = [
            vmul_hi(vmul_hi(c1_hi, r3), vneg_cos_hi(th1_hi + L3)),
            vmul_hi(vmul_hi(c1_hi, r4), vneg_cos_hi(th1_hi + L4)),
            vmul_hi(vmul_hi(c1_hi, r5), vneg_cos_hi(th1_hi + L5)),
            vmul_hi(vmul_hi(c1_hi, r6), vneg_cos_hi(th1_hi + L6)),
        ]
        alive_A = vtop3_sum(xs) >= S
        pos_c1 = c1_lo > 0
        safe_c1 = np.where(pos_c1, c1_lo, 1)
        v7_w = np.where(pos_c1, np.minimum(S, vdiv_hi((S - c1_lo + 1) // 2, safe_c1)), S)
        ws = [
            v7_w,
            vmul_hi(r3, vneg_cos_hi(L3)),
            vmul_hi(r4, vneg_cos_hi(L4)),
            vmul_hi(r5, vneg_cos_hi(L5)),
            vmul_hi(r6, vneg_cos_hi(L6)),
        ]
        alive_B = np.where(pos_c1, vtop3_sum(ws) >= S, True)
        return alive_A & alive_B, lo, hi

    lo1 = np.zeros((1, 5), dtype=np.int64)
    hi1 = np.array([[HALF_PI_HI, PI_HI, HALF_PI_HI, HALF_PI_HI, HALF_PI_HI]], dtype=np.int64)
    ok1, b1 = run_bnb(eval_c1, lo1, hi1)
    if not ok1:
        return False, b1

    # Case 2 (th1 + th2 >= HALF_PI_LO): overlaps Case 1 on [HALF_PI_LO, pi/2] (6D).
    def eval_c2(lo, hi):
        th1_lo, th1_hi = lo[:, 0], hi[:, 0]
        th2_lo, th2_hi = lo[:, 1], hi[:, 1]
        valid = (th1_hi + th2_hi) >= HALF_PI_LO
        if not bool(np.any(valid)):
            return valid, lo, hi
        lo_t = lo.copy()
        lo_t[:, 1] = np.maximum(th2_lo, HALF_PI_LO - th1_hi)
        lo_t[:, 0] = np.maximum(th1_lo, HALF_PI_LO - th2_hi)
        valid = valid & (lo_t[:, 0] <= hi[:, 0]) & (lo_t[:, 1] <= hi[:, 1])
        if not bool(np.any(valid)):
            return valid, lo_t, hi

        c1_hi = np.maximum(0, vcos_hi(lo_t[:, 0]))
        c1_lo = np.maximum(0, vcos_lo(hi[:, 0]))
        r2 = np.maximum(0, vcos_hi(lo_t[:, 1]))
        r3 = vmul_hi(r2, np.maximum(0, vcos_hi(lo_t[:, 2])))
        r4 = vmul_hi(r3, np.maximum(0, vcos_hi(lo_t[:, 3])))
        r5 = vmul_hi(r4, np.maximum(0, vcos_hi(lo_t[:, 4])))
        r6 = vmul_hi(r5, np.maximum(0, vcos_hi(lo_t[:, 5])))
        L2 = hi[:, 1]
        L3 = L2 + hi[:, 2]
        L4 = L3 + hi[:, 3]
        L5 = L4 + hi[:, 4]
        L6 = L5 + hi[:, 5]
        xs = [
            vmul_hi(vmul_hi(c1_hi, r2), vneg_cos_hi(hi[:, 0] + L2)),
            vmul_hi(vmul_hi(c1_hi, r3), vneg_cos_hi(hi[:, 0] + L3)),
            vmul_hi(vmul_hi(c1_hi, r4), vneg_cos_hi(hi[:, 0] + L4)),
            vmul_hi(vmul_hi(c1_hi, r5), vneg_cos_hi(hi[:, 0] + L5)),
            vmul_hi(vmul_hi(c1_hi, r6), vneg_cos_hi(hi[:, 0] + L6)),
        ]
        alive_A = valid & (vtop3_sum(xs) >= S)
        pos_c1 = c1_lo > 0
        safe_c1 = np.where(pos_c1, c1_lo, 1)
        v7_w = np.where(pos_c1, np.minimum(S, vdiv_hi((S - c1_lo + 1) // 2, safe_c1)), S)
        ws = [
            v7_w,
            vmul_hi(r3, vneg_cos_hi(L3)),
            vmul_hi(r4, vneg_cos_hi(L4)),
            vmul_hi(r5, vneg_cos_hi(L5)),
            vmul_hi(r6, vneg_cos_hi(L6)),
        ]
        alive_B = np.where(pos_c1, vtop3_sum(ws) >= S, True)
        return alive_A & alive_B, lo_t, hi

    lo2 = np.zeros((1, 6), dtype=np.int64)
    hi2 = np.full((1, 6), HALF_PI_HI, dtype=np.int64)
    ok2, b2 = run_bnb(eval_c2, lo2, hi2)
    return ok2, b1 + b2


def certify_rdeg2_leaf(pars, relax_leaves=True):
    n = len(pars)
    has_child = [False] * n
    for i in range(1, n):
        has_child[pars[i]] = True
    ch0 = [i for i in range(1, n) if pars[i] == 0]
    require(len(ch0) == 2, f"Expected rdeg=2, got {ch0}")
    leaf_ch0 = [i for i in ch0 if not has_child[i]]
    nonleaf_ch0 = [i for i in ch0 if has_child[i]]
    require(len(leaf_ch0) == 1 and nonleaf_ch0 == [1], f"Bad rdeg2 structure {pars}")
    leaf0 = leaf_ch0[0]
    for i in range(2, n):
        if i == leaf0:
            continue
        cur = i
        while cur > 1:
            cur = pars[cur]
        require(cur == 1, f"Node {i} not descendant of 1 in {pars}")

    if pars == [0, 0, 1, 2, 3, 4, 5, 0]:
        return certify_rdeg2_path8()

    if relax_leaves:
        internal = [i for i in range(1, n) if i != leaf0 and has_child[i]]
        leaves = [i for i in range(1, n) if i != leaf0 and not has_child[i]]
    else:
        internal = [i for i in range(1, n) if i != leaf0]
        leaves = []
    k = len(internal)
    int_idx = {node: idx for idx, node in enumerate(internal)}
    require(internal[0] == 1, "Node 1 must be first internal node")

    def eval_alive(lo, hi):
        B = len(lo)
        th1_lo, th1_hi = lo[:, 0], hi[:, 0]
        c1_hi = np.maximum(0, vcos_hi(th1_lo))
        c1_lo = np.maximum(0, vcos_lo(th1_hi))
        rt_hi = [np.full(B, S, dtype=np.int64)] * n
        L1_hi = [np.zeros(B, dtype=np.int64)] * n
        xs = []
        ws = []
        for node in internal[1:]:
            p = pars[node]
            idx = int_idx[node]
            rt_hi[node] = vmul_hi(rt_hi[p], np.maximum(0, vcos_hi(lo[:, idx])))
            L1_hi[node] = L1_hi[p] + hi[:, idx]
            xs.append(vmul_hi(vmul_hi(c1_hi, rt_hi[node]), vneg_cos_hi(th1_hi + L1_hi[node])))
            ws.append(vmul_hi(rt_hi[node], vneg_cos_hi(L1_hi[node])))
        for node in leaves:
            p = pars[node]
            xs.append(vmul_hi(vmul_hi(c1_hi, rt_hi[p]), vleaf_g_hi(th1_hi + L1_hi[p])))
            ws.append(vmul_hi(rt_hi[p], vleaf_g_hi(L1_hi[p])))
        alive = vtop3_sum(xs) >= S
        pos_c1 = c1_lo > 0
        safe_c1 = np.where(pos_c1, c1_lo, 1)
        v7_w = np.where(pos_c1, np.minimum(S, vdiv_hi((S - c1_lo + 1) // 2, safe_c1)), S)
        ws.append(v7_w)
        alive_B = np.where(pos_c1, vtop3_sum(ws) >= S, True)
        return alive & alive_B, lo, hi

    lo0 = np.zeros((1, k), dtype=np.int64)
    hi0 = np.full((1, k), HALF_PI_HI, dtype=np.int64)
    ok, b = run_bnb(eval_alive, lo0, hi0, max_boxes=50000 if relax_leaves else None)
    if not ok and relax_leaves:
        ok2, b2 = certify_rdeg2_leaf(pars, relax_leaves=False)
        return ok2, b + b2
    return ok, b


def certify_rdeg1_trunk2(pars):
    n = len(pars)
    has_child = [False] * n
    for i in range(1, n):
        has_child[pars[i]] = True
    require([i for i in range(1, n) if pars[i] == 0] == [1], f"Expected unique child 1: {pars}")
    require([i for i in range(2, n) if pars[i] == 1] == [2], f"Expected unique child 2: {pars}")
    require(all(pars[i] >= 2 for i in range(3, n)), f"Expected trunk2: {pars}")

    # Subcase alpha <= pi/2: starring from v_1 in w_2 = -v_2/|v_2| reduces to subtree T_2
    sub2 = [0] + [pars[i] - 2 for i in range(3, n)]
    ok2, b2 = certify_1d_tree(sub2)
    if not ok2:
        return False, b2

    # Subcase alpha in [HALF_PI_LO, min(PI_HI, th1 + th2)]: combine +x, w_1, and w_m
    internal = [i for i in range(1, n) if has_child[i]]
    leaves = [i for i in range(1, n) if not has_child[i]]
    k = len(internal)
    int_idx = {node: idx for idx, node in enumerate(internal)}
    require(internal[0] == 1 and internal[1] == 2, "Expected internal trunk 1, 2")

    def eval_alive(lo, hi):
        B = len(lo)
        th1_lo, th1_hi = lo[:, 0], hi[:, 0]
        th2_lo, th2_hi = lo[:, 1], hi[:, 1]
        al_lo = lo[:, k]
        al_hi = np.minimum(hi[:, k], th1_hi + th2_hi)
        valid = al_lo <= al_hi
        if not bool(np.any(valid)):
            return valid, lo, hi
        hi_t = hi.copy()
        hi_t[:, k] = np.where(valid, al_hi, al_lo)

        c1_hi = np.maximum(0, vcos_hi(th1_lo))
        c2_hi = np.maximum(0, vcos_hi(th2_lo))
        c12_hi = vmul_hi(c1_hi, c2_hi)

        rt2_hi = [np.full(B, S, dtype=np.int64)] * n
        L2_hi = [np.zeros(B, dtype=np.int64)] * n
        xs = [vmul_hi(c12_hi, vneg_cos_hi(al_hi))]
        w1s = [vmul_hi(c2_hi, vneg_cos_hi(th2_hi))]
        wms = []

        for node in internal[2:]:
            p = pars[node]
            idx = int_idx[node]
            rt2_hi[node] = vmul_hi(rt2_hi[p], np.maximum(0, vcos_hi(lo[:, idx])))
            L2_hi[node] = L2_hi[p] + hi[:, idx]
            xs.append(vmul_hi(vmul_hi(c12_hi, rt2_hi[node]), vneg_cos_hi(al_hi + L2_hi[node])))
            w1s.append(vmul_hi(vmul_hi(c2_hi, rt2_hi[node]), vneg_cos_hi(th2_hi + L2_hi[node])))
            A_lo = THREE_HALF_PI_LO - al_hi - L2_hi[node]
            wms.append(vmul_hi(rt2_hi[node], np.maximum(0, vcos_hi(np.maximum(0, A_lo)))))

        for node in leaves:
            p = pars[node]
            xs.append(vmul_hi(vmul_hi(c12_hi, rt2_hi[p]), vleaf_g_hi(al_hi + L2_hi[p])))
            w1s.append(vmul_hi(vmul_hi(c2_hi, rt2_hi[p]), vleaf_g_hi(th2_hi + L2_hi[p])))
            A_lo = THREE_HALF_PI_LO - al_hi - L2_hi[p]
            wms.append(vmul_hi(rt2_hi[p], vleaf_gm_hi(A_lo)))

        alive = valid & (vtop3_sum(xs) >= S) & (vtop3_sum(w1s) >= S)
        s_al_lo = vsin_lo_pi2_pi(al_hi)
        alive_wm = np.where(s_al_lo > 0, vtop3_sum(wms) >= s_al_lo, True)
        return alive & alive_wm, lo, hi_t

    lo0 = np.zeros((1, k + 1), dtype=np.int64)
    hi0 = np.full((1, k + 1), HALF_PI_HI, dtype=np.int64)
    lo0[0, k] = HALF_PI_LO
    hi0[0, k] = PI_HI
    ok, b = run_bnb(eval_alive, lo0, hi0)
    return ok, b + b2


def verify_lower_bound_9():
    # Precompute exact depth upper bounds M_HI[d] for d = 1..8
    m_hi = [0] * 10
    for d in range(1, 9):
        steps = 2048
        k_arr = np.arange(steps, dtype=np.int64)
        b_lo = HALF_PI_LO + (PI_HI - HALF_PI_LO) * k_arr // steps
        b_hi = HALF_PI_LO + (PI_HI - HALF_PI_LO) * (k_arr + 1) // steps + 1
        c = np.maximum(0, vcos_hi(b_lo // d))
        pw = np.full(steps, S, dtype=np.int64)
        for _ in range(d):
            pw = vmul_hi(pw, c)
        m_hi[d] = int(vmul_hi(pw, vneg_cos_hi(b_hi)).max())

    print("Part II — Lower Bound V_U >= 9 (exact int64 interval proof over all V <= 8):")
    expected_tree_counts = {4: 4, 5: 9, 6: 20, 7: 48, 8: 115}  # OEIS A000081
    total_trees = 0
    total_boxes = 0

    for V in (4, 5, 6, 7, 8):
        ts = gen_rooted_trees(V)
        require(len(ts) == expected_tree_counts[V], f"Tree count mismatch at V={V}: {len(ts)}")
        c_m = c_1d = c_p1 = c_r2 = c_r1 = 0
        v_boxes = 0
        for t in ts:
            total_trees += 1
            pars = to_parents(t)
            ds = sorted(get_depths(pars), reverse=True)
            if m_hi[ds[0]] + m_hi[ds[1]] + m_hi[ds[2]] < S:
                c_m += 1
                continue
            rdeg = sum(1 for i in range(1, V) if pars[i] == 0)
            if rdeg == 1:
                sub1 = [0] + [pars[i] - 1 for i in range(2, V)]
                ds1 = sorted(get_depths(sub1), reverse=True)
                if m_hi[ds1[0]] + m_hi[ds1[1]] + m_hi[ds1[2]] < S:
                    c_p1 += 1
                    continue
                has_trunk2 = [i for i in range(2, V) if pars[i] == 1] == [2]
                ok1, b1 = certify_1d_tree(sub1, max_boxes=8000 if has_trunk2 else None)
                v_boxes += b1
                if ok1:
                    c_p1 += 1
                    continue
                require(has_trunk2, f"Peel-1 failed on non-trunk2 V={V} pars={pars}")
                okt, bt = certify_rdeg1_trunk2(pars)
                v_boxes += bt
                require(okt, f"Trunk-2 certification failed on V={V} pars={pars}")
                c_r1 += 1
            else:
                ok, b = certify_1d_tree(pars, max_boxes=8000)
                v_boxes += b
                if ok:
                    c_1d += 1
                    continue
                has_child = [False] * V
                for i in range(1, V):
                    has_child[pars[i]] = True
                ch0 = [i for i in range(1, V) if pars[i] == 0]
                can_rdeg2 = len(ch0) == 2 and sum(1 for i in ch0 if not has_child[i]) == 1
                if not can_rdeg2:
                    ok_full, b_full = certify_1d_tree(pars, max_boxes=None)
                    v_boxes += b_full
                    require(ok_full, f"1D certification failed on V={V} pars={pars}")
                    c_1d += 1
                    continue
                ok2, b2 = certify_rdeg2_leaf(pars)
                v_boxes += b2
                require(ok2, f"rdeg2 certification failed on V={V} pars={pars}")
                c_r2 += 1
        total_boxes += v_boxes
        print(
            f"  V = {V}: all {len(ts):3d} rooted trees certified impossible "
            f"(depth={c_m}, 1D={c_1d}, peel1={c_p1}, rdeg2={c_r2}, trunk2={c_r1}; boxes={v_boxes})"
        )

    require(total_trees == 196, "Expected 196 rooted trees across V=4..8")
    print(f"  Certified V_U >= 9 across all {total_trees} rooted trees ({total_boxes} exact int64 boxes).")


def main():
    verify_upper_bound_14()
    verify_lower_bound_9()
    print(json.dumps({"interval": ["9", "14"]}))


if __name__ == "__main__":
    main()
