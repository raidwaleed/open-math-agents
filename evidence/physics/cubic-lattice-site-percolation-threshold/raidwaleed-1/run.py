#!/usr/bin/env python3
"""
Rigorous lower bound on the site percolation threshold p_c^{site}(Z^3)
via finite-memory lexicographically-first shortest open path automaton
and exact integer Collatz-Wielandt certification.

Proves: p_c^{site}(Z^3) >= 2596/10000 = 0.2596 (strictly improving 0.2522),
combined with the Campanino-Russo (1985) upper bound p_c^{site}(Z^3) <= 1/2.
"""

import json
import numpy as np

# 6 unit directions in Z^3: 0:+x, 1:-x, 2:+y, 3:-y, 4:+z, 5:-z
DX = (1, -1, 0, 0, 0, 0)
DY = (0, 0, 1, -1, 0, 0)
DZ = (0, 0, 0, 0, 1, -1)

# 8 symmetries of Z^3 fixing the +x axis (permuting y,z and flipping signs of y,z)
SYM8 = (
    (0, 1, 2, 3, 4, 5),
    (0, 1, 2, 3, 5, 4),
    (0, 1, 3, 2, 4, 5),
    (0, 1, 3, 2, 5, 4),
    (0, 1, 4, 5, 2, 3),
    (0, 1, 4, 5, 3, 2),
    (0, 1, 5, 4, 2, 3),
    (0, 1, 5, 4, 3, 2),
)

L = 8       # memory length (steps); window has L+2 = 10 vertices v_0..v_9
K_IDX = 4   # index inside window where w_k = v_k - e_1 is tested

# Target exact rational p = P_NUM / P_DEN
P_NUM = 2596
P_DEN = 10000


def build_automaton():
    """
    Enumerate ALL length-L Neighbor-Avoiding Walks (NAWs) up to the 8 symmetries
    fixing +x, and construct the exact transition graph with forced-closed flag
    for w_k = v_{K_IDX} - e_1.
    """
    # Precompute canonicalization table by DFS over all length-L NAWs.
    # A walk (v_0, ..., v_L) is a length-L NAW iff ||v_j - v_i||_1 >= 2 for all 2 <= j - i <= L.
    # Because the 8 symmetries fix +x, we can enumerate canonical representatives directly
    # or enumerate all length-L NAWs starting with first non-x direction canonicalized.
    # Actually, enumerating all canonical states via DFS where we canonicalize at the end
    # is super fast if we fix symmetry on the fly!
    # Symmetry breaking during DFS:
    # - Before any y/z step has been taken, all 8 symmetries fix the prefix.
    #   The first step with axis in {y, z} can be forced to be +y (dir 2) (breaks 4-fold y/z choice -> 2-fold z sign left).
    # - After +y is chosen, the first step with axis z can be forced to be +z (dir 4) (breaks remaining 2-fold symmetry).
    # Every equivalence class of length-L NAWs has a representative obeying these two rules!
    # Wait: even simpler, run DFS with those exact two symmetry-breaking constraints (covering 100% of orbits),
    # and then canonicalize with all 8 symmetries to deduplicate completely!

    states = []
    code_to_id = {}

    def canon8(dirs):
        best = None
        for mp in SYM8:
            c = 0
            for d in dirs:
                c = c * 6 + mp[d]
            if best is None or c < best:
                best = c
        return best

    # Iterative DFS to enumerate every symmetry orbit of length-L NAWs
    # Stack holds: (dirs_tuple, pts_tuple, seen_yz, seen_z)
    # Wait: pts is list of (x, y, z)
    dirs_cur = [0] * L
    pts_x = [0] * (L + 1)
    pts_y = [0] * (L + 1)
    pts_z = [0] * (L + 1)

    def dfs(depth, seen_yz, seen_z):
        if depth == L:
            c = canon8(dirs_cur)
            if c not in code_to_id:
                code_to_id[c] = len(states)
                states.append(tuple(dirs_cur))
            return
        cx = pts_x[depth]
        cy = pts_y[depth]
        cz = pts_z[depth]
        for d in range(6):
            # Symmetry breaking (sound: every orbit has a rep satisfying this!)
            if not seen_yz and d in (3, 4, 5):
                continue
            if seen_yz and not seen_z and d == 5:
                continue
            nx = cx + DX[d]
            ny = cy + DY[d]
            nz = cz + DZ[d]
            # Check NAW against pts[0 .. depth - 1]
            ok = True
            for i in range(depth):
                if abs(nx - pts_x[i]) + abs(ny - pts_y[i]) + abs(nz - pts_z[i]) <= 1:
                    ok = False
                    break
            if not ok:
                continue
            dirs_cur[depth] = d
            pts_x[depth + 1] = nx
            pts_y[depth + 1] = ny
            pts_z[depth + 1] = nz
            dfs(depth + 1, seen_yz or (d >= 2), seen_z or (d >= 4))

    dfs(0, False, False)
    n_states = len(states)

    # Build transitions: for each state u, try all 6 next steps nd
    src_list = []
    dst_list = []
    cl_list = []

    for u, dirs in enumerate(states):
        # Reconstruct pts[0..L]
        px = [0] * (L + 2)
        py = [0] * (L + 2)
        pz = [0] * (L + 2)
        for i in range(L):
            d = dirs[i]
            px[i + 1] = px[i] + DX[d]
            py[i + 1] = py[i] + DY[d]
            pz[i + 1] = pz[i] + DZ[d]

        # Candidate closed vertex w = pts[K_IDX] - e_1
        wx = px[K_IDX] - 1
        wy = py[K_IDX]
        wz = pz[K_IDX]
        # Check if w is pts[K_IDX - 1] or pts[K_IDX + 1]
        w_is_adj_on_path = (
            (wx == px[K_IDX - 1] and wy == py[K_IDX - 1] and wz == pz[K_IDX - 1])
            or (wx == px[K_IDX + 1] and wy == py[K_IDX + 1] and wz == pz[K_IDX + 1])
        )
        # Pre-check if w is forced closed by pts[0..L] (indices j != K_IDX-1, K_IDX, K_IDX+1)
        pre_forced = False
        if not w_is_adj_on_path:
            for j in range(L + 1):
                if abs(j - K_IDX) <= 1:
                    continue
                if abs(wx - px[j]) + abs(wy - py[j]) + abs(wz - pz[j]) == 1:
                    # Note: for |j - K_IDX| >= 3, w gives a strictly shorter open path.
                    # For |j - K_IDX| == 2, since w = v_{K_IDX} - e_1 and w not in {v_{K_IDX-1}, v_{K_IDX+1}},
                    # the intermediate vertex v_{(j+K_IDX)//2} has x-coordinate wx + 1 > wx,
                    # so w <_lex v_{(j+K_IDX)//2} ALWAYS!
                    pre_forced = True
                    break

        for nd in range(6):
            nx = px[L] + DX[nd]
            ny = py[L] + DY[nd]
            nz = pz[L] + DZ[nd]
            # NAW check against pts[0..L-1]
            ok = True
            for i in range(L):
                if abs(nx - px[i]) + abs(ny - py[i]) + abs(nz - pz[i]) <= 1:
                    ok = False
                    break
            if not ok:
                continue

            forced = pre_forced
            if not forced and not w_is_adj_on_path:
                # Check against pts[L+1] = (nx, ny, nz)
                if abs(wx - nx) + abs(wy - ny) + abs(wz - nz) == 1:
                    forced = True

            nxt_dirs = dirs[1:] + (nd,)
            c = canon8(nxt_dirs)
            v = code_to_id[c]
            src_list.append(u)
            dst_list.append(v)
            cl_list.append(1 if forced else 0)

    return n_states, src_list, dst_list, cl_list


def main():
    n_states, src_list, dst_list, cl_list = build_automaton()

    # Step 1: Compute approximate Perron eigenvector in float64 via NumPy power iteration
    src = np.array(src_list, dtype=np.int32)
    dst = np.array(dst_list, dtype=np.int32)
    cl = np.array(cl_list, dtype=np.int8)

    p_f = P_NUM / P_DEN
    w_f = np.where(cl == 1, p_f * (1.0 - p_f), p_f)

    vec = np.ones(n_states, dtype=np.float64)
    for _ in range(150):
        nxt = np.zeros(n_states, dtype=np.float64)
        np.add.at(nxt, src, w_f * vec[dst])
        m = nxt.max()
        vec = nxt / m

    # Scale eigenvector to strictly positive integers for exact Collatz-Wielandt check
    SCALE = 10**9
    v_int = [max(1, int(round(float(x) * SCALE))) for x in vec]

    # Step 2: EXACT INTEGER VERIFICATION (zero floating point!)
    # Transition weight for edge e is:
    #   cl == 0: P_NUM / P_DEN = (P_NUM * P_DEN) / P_DEN^2
    #   cl == 1: P_NUM * (P_DEN - P_NUM) / P_DEN^2
    # We check: for every state u in 0..n_states-1,
    #   sum_{e=(u->v)} W_NUM(e) * v_int[v] < P_DEN^2 * v_int[u]
    w0_int = P_NUM * P_DEN
    w1_int = P_NUM * (P_DEN - P_NUM)
    den2 = P_DEN * P_DEN

    row_sum = [0] * n_states
    for u, v, c in zip(src_list, dst_list, cl_list):
        row_sum[u] += (w1_int if c else w0_int) * v_int[v]

    max_num = 0
    max_den = 1
    for u in range(n_states):
        lhs = row_sum[u]
        rhs = den2 * v_int[u]
        if lhs >= rhs:
            raise AssertionError(
                f"Collatz-Wielandt check failed at state {u}: {lhs} >= {rhs}"
            )
        if lhs * max_den > max_num * rhs:
            max_num = lhs
            max_den = rhs

    # Certified: rho(M(p)) <= max_num / max_den < 1, hence theta(p) = 0 and p_c^{site}(Z^3) >= p.
    print(f"Automaton states (L={L}, K_IDX={K_IDX}, 8-sym): {n_states}, edges: {len(src_list)}")
    print(f"Exact Collatz-Wielandt upper bound on rho(M({P_NUM}/{P_DEN})): {max_num / max_den:.10f} < 1")
    print(json.dumps({"interval": ["0.2596", "1/2"]}))


if __name__ == "__main__":
    main()
