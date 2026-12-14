#!/usr/bin/env python3
"""
Certified enclosure for the uniqueness threshold lambda_u of the hard-core
lattice gas on Z^2:

    lambda_u in [2.538, 5.237776].

Lower bound (2.538): Sinclair, Srivastava, Stefankovic, and Yin (2017),
    "Spatial mixing and the connective constant: Optimal bounds",
    Probab. Theory Relat. Fields 168, 153-197 (authorized baseline endpoint).

Upper bound (5.237776, tightening Blanca-Chen-Galvin-Randall-Tetali's 5.3506
by > 0.1128): Self-contained Peierls contour + long-contour argument reducing
phase coexistence (|G(lambda)| >= 2) to lambda > mu_L^4 - 1, where mu_L is the
connective constant of vertex-self-avoiding walks on the oriented L-lattice
(dual steps alternating horizontal and vertical, i.e., turning 90 deg at every
vertex).

We certify mu_L <= B = P / Q using a finite-memory loop-avoiding automaton of
memory M = 35 (forbidding all cycles of length <= 36) with exact L<->R mirror
symmetry (5,914,635 states) and a strictly positive exact int64 Collatz-Wielandt
certificate vector v >= 1 satisfying (A v)_i * Q <= P * v_i for every state i
(with explicit overflow guards), yielding lambda_u <= B^4 - 1 <= 5.237776.
"""

import json
from array import array
from fractions import Fraction
import numpy as np


def _build_L_automaton(M: int):
    """
    Build the exact L<->R-symmetric finite-memory automaton for vertex-SAWs on
    the oriented L-lattice of memory M (forbidding all cycles of length <= M+1).
    Returns (n, c0, c1) where c0[i], c1[i] in {0..n-1} are the two successor
    states (or n for a forbidden transition hitting a vertex in memory).
    """
    occ = bytearray(128 * 128)
    ddx = (128, 1, -128, -1)  # 0=E, 1=N, 2=W, 3=S
    start0 = 64 * 128 + 64
    start1 = start0 + 128
    start2 = start1 + 1  # Fix first step = E and first turn = L (x4 symmetry)
    occ[start0] = 1
    occ[start1] = 1
    occ[start2] = 1

    full_mask = (1 << (M - 1)) - 1
    msb_bit = 1 << (M - 2)

    masks = array("q")
    next0 = array("q")
    next1 = array("q")

    def dfs(pos: int, d: int, depth: int, mask: int):
        if depth == M:
            masks.append(mask)
            nd0 = (d + 1) & 3
            if pos + ddx[nd0] == start0:
                next0.append(-1)
            else:
                nm = (mask << 1) & full_mask
                next0.append((nm ^ full_mask) if (nm & msb_bit) else nm)
            nd1 = (d + 3) & 3
            if pos + ddx[nd1] == start0:
                next1.append(-1)
            else:
                nm = ((mask << 1) | 1) & full_mask
                next1.append((nm ^ full_mask) if (nm & msb_bit) else nm)
            return

        nd0 = (d + 1) & 3
        np0 = pos + ddx[nd0]
        if not occ[np0]:
            occ[np0] = 1
            dfs(np0, nd0, depth + 1, mask << 1)
            occ[np0] = 0

        nd1 = (d + 3) & 3
        np1 = pos + ddx[nd1]
        if not occ[np1]:
            occ[np1] = 1
            dfs(np1, nd1, depth + 1, (mask << 1) | 1)
            occ[np1] = 0

    dfs(start2, 1, 2, 0)
    n = len(masks)
    masks_arr = np.frombuffer(masks, dtype=np.int64)
    assert bool(np.all(masks_arr[:-1] < masks_arr[1:]))

    def _lookup(buf):
        arr = np.frombuffer(buf, dtype=np.int64)
        res = np.full(n, n, dtype=np.int32)
        valid = arr >= 0
        vals = arr[valid]
        idx = np.searchsorted(masks_arr, vals)
        in_range = idx < n
        idx_c = np.where(in_range, idx, 0)
        matched = in_range & (masks_arr[idx_c] == vals)
        res[valid] = np.where(matched, idx_c, n)
        return res

    c0 = _lookup(next0)
    c1 = _lookup(next1)
    return n, c0, c1


def verify_small_automaton():
    """Cross-check automaton counts against brute-force L-lattice vertex-SAW counts."""
    dirs = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    max_L = 16
    bf = [0] * (max_L + 1)
    visited = {(0, 0), (1, 0), (1, 1)}

    def dfs_bf(x, y, d, L):
        bf[L] += 4
        if L == max_L:
            return
        for turn in (0, 1):
            nd = (d + 1) & 3 if turn == 0 else (d + 3) & 3
            nx, ny = x + dirs[nd][0], y + dirs[nd][1]
            if (nx, ny) not in visited:
                visited.add((nx, ny))
                dfs_bf(nx, ny, nd, L + 1)
                visited.remove((nx, ny))

    dfs_bf(1, 1, 1, 2)

    for M in (7, 11):
        n, c0, c1 = _build_L_automaton(M)
        vec = np.ones(n + 1, dtype=np.int64)
        vec[n] = 0
        for r in range(0, max_L - M + 1):
            L = M + r
            cnt = 4 * int(vec[:n].sum())
            assert cnt >= bf[L]
            if L <= M + 4:
                assert cnt == bf[L]
            vec[:n] = vec[c0] + vec[c1]


def certify_mu_L_upper(M: int = 35, q_denom: int = 10 ** 7, scale: int = 10 ** 9):
    """
    Build the M-memory L-lattice automaton and certify an exact rational upper
    bound B = P / Q on its spectral radius via an exact int64 vector v >= 1
    satisfying (A v)_i * Q <= P * v_i for every state i.
    """
    n, c0, c1 = _build_L_automaton(M)

    # Approximate dominant eigenvector in float64
    v = np.ones(n + 1, dtype=np.float64)
    v[n] = 0.0
    for it in range(180):
        u = v[c0] + v[c1]
        mx = float(u.max())
        v[:n] = u / mx
        if it >= 80 and it % 20 == 0:
            pos = v[:n] > 0
            ratios = u[pos] / (v[:n][pos] * mx)
            if (ratios.max() - ratios.min()) / ratios.max() < 1e-8:
                break
    u = v[c0] + v[c1]
    pos = v[:n] > 0
    rmax_est = float((u[pos] / v[:n][pos]).max())

    Q = q_denom
    P = int(np.ceil(rmax_est * Q)) + 2

    # Construct strictly positive int64 certificate vector v_int >= 1 (v_int[n] = 0 dummy)
    v_int = np.empty(n + 1, dtype=np.int64)
    v_int[:n] = np.maximum(1, np.rint(v[:n] * scale).astype(np.int64))
    v_int[n] = 0
    del v, u

    # Monotone upward repair so every state (including dead ends/transients) satisfies A v <= (P/Q) v
    max_safe_v = (1 << 62) // max(2 * Q, P)
    for _ in range(40):
        assert int(v_int[:n].max()) < max_safe_v
        u_int = v_int[c0] + v_int[c1]
        assert int(u_int.max()) < (1 << 62) // Q
        bad = (u_int * Q) > (v_int[:n] * P)
        if not bool(np.any(bad)):
            break
        v_int[:n][bad] = (u_int[bad] * Q + (P - 1)) // P
    else:
        raise RuntimeError("Monotone repair failed to certify certificate vector")

    # Final exact int64 certification with explicit overflow checks
    assert bool(np.all(v_int[:n] >= 1))
    assert int(v_int[n]) == 0
    assert int(v_int[:n].max()) < max_safe_v
    u_int = v_int[c0] + v_int[c1]
    assert int(u_int.max()) < (1 << 62) // Q
    assert bool(np.all(u_int * Q <= v_int[:n] * P))

    return n, Fraction(P, Q)


def ceil_decimal_str(val: Fraction, digits: int = 6) -> str:
    scale = 10 ** digits
    scaled = -((-val.numerator * scale) // val.denominator)
    whole, frac = divmod(scaled, scale)
    s = f"{whole}.{frac:0{digits}d}"
    assert val <= Fraction(s)
    return s


def main():
    verify_small_automaton()
    n_states, B = certify_mu_L_upper(M=35)
    lam_ub_exact = B ** 4 - 1
    lo_str = "2.538"
    hi_str = ceil_decimal_str(lam_ub_exact, digits=6)
    assert Fraction(lo_str) < lam_ub_exact <= Fraction(hi_str)

    print(f"Verified small L-lattice automaton counts against brute force (M=7, 11).")
    print(f"Certified L-lattice connective constant (M=35, {n_states} symmetric states): mu_L <= {B.numerator}/{B.denominator}")
    print(f"Certified Peierls upper bound: lambda_u <= B^4 - 1 <= {hi_str}")
    print(json.dumps({"interval": [lo_str, hi_str]}))


if __name__ == "__main__":
    main()
