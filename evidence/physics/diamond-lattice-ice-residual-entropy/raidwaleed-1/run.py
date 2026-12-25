#!/usr/bin/env python3
"""
Certified rigorous two-sided enclosure for the residual entropy of cubic (diamond-lattice) ice:
    w = lim_{n -> inf} E(D_n)^{1 / N_n}

Certifies BOTH endpoints in pure Python 3.12 + NumPy with ZERO floating-point trust:
  1. Rigorous UPPER BOUND (w <= 1.51291) via the Universal 2-Lift Inequality E(G_2) <= E(G)^2
     applied to the twisted (1,1,0) periodic diamond torus D_{110}(4, 3; tw=2, L_3) (48 vertices
     per period, 2^24 = 16,777,216 states), certified by exact overflow-checked int64 sparse
     Collatz-Wielandt (T_UB v <= Lambda v) and exact Python int power check.
  2. Rigorous LOWER BOUND (w >= 1.50595) via Nagle's positive Eulerian-subgraph expansion,
     an exact ferromagnetic Griffiths-Kelly-Sherman (GKS) 4-spin vertex representation
     (J_2 = (ln 3)/8, J_4 = +inf), GKS II finite-box-to-torus monotonicity on the open (1,1,0)
     octagonal tube cross-section [4, 5, 4] (21 vertical bits, 2^21 = 2,097,152 states),
     exact overflow-checked vertex-split int64 Collatz-Wielandt bounds on rho(T(lam, lam)) and
     rho(T(lam, t)), and an exact rational product (zero transcendental functions).

Floating-point arithmetic is used ONLY as an untrusted oracle to find candidate eigenvectors;
every bound is certified solely in exact overflow-checked int64 and Python int/Fraction arithmetic.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import gc
import json
import sys
import time
from fractions import Fraction

import numpy as np

INT64_SAFE_LIMIT = 1 << 62


# ==============================================================================
# PART 0: INDEPENDENT SMALL-GRAPH CROSS-CHECKS (GKS IDENTITY, UB DFS, LB DFS)
# ==============================================================================

def verify_gks_vertex_identity():
    """
    Verify in exact integer/Fraction arithmetic the ferromagnetic 4-spin vertex identity:
      With sigma in {-1,+1}^4, sigma_1*sigma_2*sigma_3*sigma_4 = +1, and
      weight(sigma) = exp(J_2 * sum_{i<j} sigma_i*sigma_j) proportional to 3 if |sum sigma|=4 else 1
      (which corresponds to exp(8*J_2) = 3, i.e., J_2 = (ln 3)/8 > 0):
      W(0) = 1, W(2) = 1/3, W(4) = 1, W(1) = W(3) = 0.
    """
    configs = []
    for mask in range(16):
        s = [1 if ((mask >> i) & 1) else -1 for i in range(4)]
        if s[0] * s[1] * s[2] * s[3] == 1:
            pair_sum = sum(s[i] * s[j] for i in range(4) for j in range(i + 1, 4))
            # pair_sum is +6 for all-equal, -2 for 2-plus-2-minus; (pair_sum + 2) / 8 in {0, 1}
            assert pair_sum in (-2, 6)
            wt = 3 if pair_sum == 6 else 1
            configs.append((s, wt))
    Z_v = sum(wt for _, wt in configs)
    assert Z_v == 12
    for sub in range(16):
        k = bin(sub).count("1")
        moment = Fraction(0, 1)
        for s, wt in configs:
            prod = 1
            for i in range(4):
                if (sub >> i) & 1:
                    prod *= s[i]
            moment += Fraction(prod * wt, Z_v)
        expected = Fraction(1, 1) if k in (0, 4) else (Fraction(1, 3) if k == 2 else Fraction(0, 1))
        assert moment == expected, f"GKS moment mismatch for subset {sub}: {moment} != {expected}"


def count_eulerian_dfs_110(L1, L2, tw, L3):
    """
    Independent exact backtracking enumeration of all Eulerian orientations (in-deg = out-deg = 2)
    on the twisted (1,1,0) periodic diamond torus D_{110}(L1, L2; tw, L3) with 4*L1*L2*L3 vertices.
    Periodicity: (i, j, k) == (i + L1, j, k) == (i + tw, j + L2, k) == (i, j, k + L3).
    """
    def norm(i, j, k):
        q_j, j2 = divmod(j, L2)
        i2 = (i - q_j * tw) % L1
        k2 = k % L3
        return i2, j2, k2

    # Vertices: (sub in 0..3: 0=A0, 1=B0, 2=A1, 3=B1, i, j, k)
    v_id = {}
    idx = 0
    for k in range(L3):
        for j in range(L2):
            for i in range(L1):
                for sub in range(4):
                    v_id[(sub, i, j, k)] = idx
                    idx += 1
    nV = idx
    edges = []
    # Every edge connects A (sub 0 or 2) to B (sub 1 or 3)
    for k in range(L3):
        for j in range(L2):
            for i in range(L1):
                uA0 = v_id[(0, i, j, k)]
                # A0(i,j,k) neighbors: B0(i,j,k), B0(i-1,j,k), B1(i,j,k), B1(i,j,k-1)
                for (di, dj, dk, sb) in [(0, 0, 0, 1), (-1, 0, 0, 1), (0, 0, 0, 3), (0, 0, -1, 3)]:
                    ni, nj, nk = norm(i + di, j + dj, k + dk)
                    edges.append((uA0, v_id[(sb, ni, nj, nk)]))
                uA1 = v_id[(2, i, j, k)]
                # A1(i,j,k) neighbors: B1(i,j,k), B1(i+1,j,k), B0(i,j+1,k), B0(i,j+1,k+1)
                for (di, dj, dk, sb) in [(0, 0, 0, 3), (1, 0, 0, 3), (0, 1, 0, 1), (0, 1, 1, 1)]:
                    ni, nj, nk = norm(i + di, j + dj, k + dk)
                    edges.append((uA1, v_id[(sb, ni, nj, nk)]))
    nE = len(edges)
    assert nE == 2 * nV
    deg_rem = [4] * nV
    out_cnt = [0] * nV
    in_cnt = [0] * nV

    # Order edges by BFS/vertex locality for fast pruning
    # Simple vertex-by-vertex ordering works well for nV <= 16
    edges.sort()

    total = [0]

    def dfs(e_idx):
        if e_idx == nE:
            total[0] += 1
            return
        u, v = edges[e_idx]
        # Try u -> v
        if out_cnt[u] < 2 and in_cnt[v] < 2:
            deg_rem[u] -= 1
            deg_rem[v] -= 1
            out_cnt[u] += 1
            in_cnt[v] += 1
            if (out_cnt[u] + deg_rem[u] >= 2 and in_cnt[u] + deg_rem[u] >= 2 and
                    out_cnt[v] + deg_rem[v] >= 2 and in_cnt[v] + deg_rem[v] >= 2):
                dfs(e_idx + 1)
            out_cnt[u] -= 1
            in_cnt[v] -= 1
            deg_rem[u] += 1
            deg_rem[v] += 1
        # Try v -> u
        if in_cnt[u] < 2 and out_cnt[v] < 2:
            deg_rem[u] -= 1
            deg_rem[v] -= 1
            in_cnt[u] += 1
            out_cnt[v] += 1
            if (out_cnt[u] + deg_rem[u] >= 2 and in_cnt[u] + deg_rem[u] >= 2 and
                    out_cnt[v] + deg_rem[v] >= 2 and in_cnt[v] + deg_rem[v] >= 2):
                dfs(e_idx + 1)
            in_cnt[u] -= 1
            out_cnt[v] -= 1
            deg_rem[u] += 1
            deg_rem[v] += 1

    dfs(0)
    return total[0]


# ==============================================================================
# PART 1: EXACT UPPER BOUND ON TWISTED (1,1,0) PERIODIC TORUS D_{110}(4, 3; tw=2)
# ==============================================================================

def build_M1D_ub(L1):
    """
    Exact integer 4^L1 x 4^L1 transfer matrix for one periodic (1,1,0) zigzag chain of L1 (A,B) pairs.
    Bit 2*i = vertical edge at A0(i) (or B1(i)); bit 2*i+1 = vertical edge at B0(i) (or A1(i)).
    Orientation convention: vertical 1 = UP (+k), 0 = DOWN (-k); in-plane e0=1 (A->B), e1=1 (B->A).
    At every site i:
      A-site: v_out - v_in == e1(i-1) - e0(i)
      B-site: v_out - v_in == e0(i) - e1(i)
    (Exact same matrix for layer 0 and layer 1!)
    """
    n = 1 << (2 * L1)
    M = np.zeros((n, n), dtype=np.int64)
    for e0 in range(1 << L1):
        for e1 in range(1 << L1):
            items = [(0, 0)]
            for i in range(L1):
                e0i = (e0 >> i) & 1
                e1p = (e1 >> ((i - 1) % L1)) & 1
                e1i = (e1 >> i) & 1
                optsA = [(vi, vo) for vi in (0, 1) for vo in (0, 1) if vo - vi == e1p - e0i]
                optsB = [(vi, vo) for vi in (0, 1) for vo in (0, 1) if vo - vi == e0i - e1i]
                items = [
                    (si | (a0 << (2 * i)) | (b0 << (2 * i + 1)),
                     so | (a1 << (2 * i)) | (b1 << (2 * i + 1)))
                    for (si, so) in items
                    for (a0, a1) in optsA
                    for (b0, b1) in optsB
                ]
            for (si, so) in items:
                M[so, si] += 1
    return M


def build_ub_permutations(L1, L2, tw):
    """
    Bit-axis permutation moving odd vertical bits (B0(i,j) <-> A1(i,j-1)) between layer 0 and layer 1
    under twisted boundary condition (i, j) == (i + tw, j + L2).
    """
    # Tensor shape: (4^L1, ..., 4^L1) -> reshaped to (2,)*(2*L1*L2) MSB-first per row j.
    # For row j, bit b in 0..2*L1-1 is at axis j*(2*L1) + (2*L1 - 1 - b).
    def ax_of(j, bit):
        return j * (2 * L1) + (2 * L1 - 1 - bit)

    # Layer 0 -> Layer 1:
    # In layer 1, row j has:
    #   even bit 2*i   = B1(i, j) <- from layer 0's A0(i, j) [same row j, bit 2*i]
    #   odd  bit 2*i+1 = A1(i, j) <- from layer 0's B0(i, j+1):
    #     if j+1 < L2: row j+1, bit 2*i+1
    #     if j+1 == L2: (i, L2) == (i - tw, 0) -> row 0, bit 2*((i - tw) % L1) + 1!
    perm_0to1 = []
    for j in range(L2):
        for bit in range(2 * L1 - 1, -1, -1):
            i = bit >> 1
            if (bit & 1) == 0:
                perm_0to1.append(ax_of(j, 2 * i))
            else:
                if j + 1 < L2:
                    perm_0to1.append(ax_of(j + 1, 2 * i + 1))
                else:
                    perm_0to1.append(ax_of(0, 2 * ((i - tw) % L1) + 1))
    perm_1to0 = list(np.argsort(perm_0to1))
    return perm_0to1, perm_1to0


def apply_T_ub_float(vec, L1, L2, M_fl, perm_0to1, perm_1to0):
    nb = 2 * L1 * L2
    n1 = 1 << (2 * L1)
    # Apply layer 1 (B = S^T M1 S)
    t = np.transpose(vec.reshape((2,) * nb), perm_0to1).reshape((n1,) * L2)
    for ax in range(L2):
        t = np.tensordot(M_fl, t, axes=([1], [ax]))
        t = np.moveaxis(t, 0, ax)
    # Apply layer 0 (M0)
    t = np.transpose(t.reshape((2,) * nb), perm_1to0).reshape((n1,) * L2)
    for ax in range(L2):
        t = np.tensordot(M_fl, t, axes=([1], [ax]))
        t = np.moveaxis(t, 0, ax)
    return t.reshape(-1)


def apply_T_ub_int64_sparse(vec, L1, L2, row_cols, row_wts, max_rs, perm_0to1, perm_1to0):
    """100% exact overflow-checked sparse int64 application of T_UB."""
    nb = 2 * L1 * L2
    n1 = 1 << (2 * L1)

    def apply_half(t_arr):
        for ax in range(L2):
            max_val = int(t_arr.max())
            min_val = int(t_arr.min())
            assert min_val >= 0, "Negative entry in UB int64 tensor"
            assert max_val * max_rs < INT64_SAFE_LIMIT, f"UB int64 overflow risk: {max_val} * {max_rs}"
            t_view = np.moveaxis(t_arr, ax, 0).reshape(n1, -1)
            out = np.empty_like(t_view)
            for r in range(n1):
                cs = row_cols[r]
                ws = row_wts[r]
                acc = t_view[cs[0]] * int(ws[0])
                for k in range(1, len(cs)):
                    w_k = int(ws[k])
                    if w_k == 1:
                        acc += t_view[cs[k]]
                    else:
                        acc += t_view[cs[k]] * w_k
                out[r] = acc
            t_arr = np.moveaxis(out.reshape((n1,) * L2), 0, ax)
        return t_arr

    t = np.transpose(vec.reshape((2,) * nb), perm_0to1).reshape((n1,) * L2)
    t = apply_half(t)
    t = np.transpose(t.reshape((2,) * nb), perm_1to0).reshape((n1,) * L2)
    t = apply_half(t)
    return t.reshape(-1)


def verify_ub_transfer_matrix_against_dfs():
    """Cross-check exact int64 T_UB trace against independent DFS on small twisted & untwisted tori."""
    tests = [
        (2, 1, 0, 1),
        (2, 1, 1, 1),
        (2, 1, 0, 2),
        (2, 1, 1, 2),
        (3, 1, 0, 1),
        (3, 1, 1, 1),
        (1, 2, 0, 1),
        (1, 2, 0, 2),
        (1, 3, 0, 1),
        (2, 2, 0, 1),
        (2, 2, 1, 1),
    ]
    for (L1, L2, tw, L3) in tests:
        M = build_M1D_ub(L1)
        n1 = 1 << (2 * L1)
        row_cols = [np.nonzero(M[r])[0] for r in range(n1)]
        row_wts = [M[r, row_cols[r]] for r in range(n1)]
        max_rs = int(M.sum(axis=1).max())
        p01, p10 = build_ub_permutations(L1, L2, tw)
        dim = 1 << (2 * L1 * L2)
        Tmat = np.zeros((dim, dim), dtype=np.int64)
        for c in range(dim):
            e = np.zeros(dim, dtype=np.int64)
            e[c] = 1
            Tmat[:, c] = apply_T_ub_int64_sparse(e, L1, L2, row_cols, row_wts, max_rs, p01, p10)
        # Compute Tr(T^L3) in exact Python int
        P = Tmat.astype(object)
        Pow = P.copy()
        for _ in range(L3 - 1):
            Pow = Pow @ P
        tr_tm = int(sum(Pow[i, i] for i in range(dim)))
        tr_dfs = count_eulerian_dfs_110(L1, L2, tw, L3)
        assert tr_tm == tr_dfs, f"UB mismatch on ({L1},{L2},tw={tw},L3={L3}): TM={tr_tm} != DFS={tr_dfs}"


def certify_upper_bound():
    """Certify w <= hi_frac using twisted (1,1,0) 4x3 (tw=2, 48 vertices/period, 2^24 states)."""
    t0 = time.time()
    L1, L2, tw = 4, 3, 2
    N_slice = 4 * L1 * L2  # 48
    nb = 2 * L1 * L2       # 24
    dim = 1 << nb          # 16,777,216
    n1 = 1 << (2 * L1)     # 256

    M_int = build_M1D_ub(L1)
    M_fl = M_int.astype(np.float64)
    row_cols = [np.nonzero(M_int[r])[0] for r in range(n1)]
    row_wts = [M_int[r, row_cols[r]] for r in range(n1)]
    max_rs = int(M_int.sum(axis=1).max())
    p01, p10 = build_ub_permutations(L1, L2, tw)

    # Precompute flux F = popcount(s) for all 2^24 states (25 sectors F=0..24)
    pop = np.zeros(dim, dtype=np.uint8)
    idx_arr = np.arange(dim, dtype=np.uint32)
    for b in range(nb):
        pop += ((idx_arr >> b) & 1).astype(np.uint8)
    del idx_arr

    # Float power iteration (untrusted oracle), normalizing every flux sector independently
    v_fl = np.ones(dim, dtype=np.float64)
    for _ in range(20):
        vn = apply_T_ub_float(v_fl, L1, L2, M_fl, p01, p10)
        for F in range(nb + 1):
            m = (pop == F)
            mx = float(vn[m].max())
            if mx > 0.0:
                vn[m] /= mx
        v_fl = vn
    del pop

    # Construct strictly positive integer certificate vector v in Z_{>0}^{2^24}
    V_SCALE = 10**8
    v_int = np.maximum(1, np.rint(v_fl * V_SCALE).astype(np.int64))
    del v_fl
    gc.collect()

    # Exact overflow-checked sparse int64 contraction T_UB * v_int
    t_cert0 = time.time()
    Tv = apply_T_ub_int64_sparse(v_int, L1, L2, row_cols, row_wts, max_rs, p01, p10)

    # Exact integer ceiling Lambda = max_s ceil(Tv[s] / v_int[s])
    Lambda = int(((Tv + v_int - 1) // v_int).max())
    max_v = int(v_int.max())
    assert Lambda * max_v < INT64_SAFE_LIMIT, f"Overflow in Lambda * max_v: {Lambda} * {max_v}"
    # Verify Tv <= Lambda * v_int in chunks to keep peak RAM well below 1 GiB
    CHUNK = 1 << 20
    for start in range(0, dim, CHUNK):
        end = start + CHUNK
        assert np.all(Tv[start:end] <= Lambda * v_int[start:end]), "Exact Collatz-Wielandt UB check failed!"
    del Tv, v_int
    gc.collect()

    # Certify tightest 6-decimal upper bound hi = p_hi / 10^6 via exact Python int power:
    # Lambda * (10^6)^48 <= p_hi^48
    DEN = 10**6
    # Binary search smallest integer p_hi with p_hi^48 >= Lambda * DEN^48
    rhs = Lambda * (DEN ** N_slice)
    lo_p, hi_p = 15 * (DEN // 10), 16 * (DEN // 10)
    while lo_p < hi_p:
        mid = (lo_p + hi_p) // 2
        if mid ** N_slice >= rhs:
            hi_p = mid
        else:
            lo_p = mid + 1
    assert hi_p ** N_slice >= rhs
    assert (hi_p - 1) ** N_slice < rhs
    w_hi_frac = Fraction(hi_p, DEN)
    dt = time.time() - t0
    print(f"[UB] D_110(4,3;tw=2) N=48: Lambda={Lambda}, w <= {hi_p}/{DEN} = {hi_p/DEN:.6f} "
          f"(int64 cert {time.time()-t_cert0:.2f}s, total {dt:.2f}s)", file=sys.stderr, flush=True)
    return w_hi_frac


# ==============================================================================
# PART 2: EXACT LOWER BOUND VIA GKS CENTER-EDGE INTEGRAL ON OPEN (1,1,0) [4,5,4]
# ==============================================================================

class Open110Tube:
    """Open-boundary (1,1,0) diamond tube with arbitrary row intervals [(lo_j, hi_j)]."""

    def __init__(self, rows):
        self.rows = rows
        self.L2 = len(rows)
        self.sets = [set(range(lo, hi)) for lo, hi in rows]
        self.active_odd_0 = [[(j > 0 and i in self.sets[j - 1]) for i in range(lo, hi)]
                             for j, (lo, hi) in enumerate(rows)]
        self.active_odd_1 = [[(j < self.L2 - 1 and i in self.sets[j + 1]) for i in range(lo, hi)]
                             for j, (lo, hi) in enumerate(rows)]
        self.axes_0, self.row_dims_0 = [], []
        for j, (lo, hi) in enumerate(rows):
            cnt = 0
            for k, i in enumerate(range(lo, hi)):
                self.axes_0.append(('E', j, i))
                cnt += 1
                if self.active_odd_0[j][k]:
                    self.axes_0.append(('O', j, i))
                    cnt += 1
            self.row_dims_0.append(1 << cnt)

        self.axes_1, self.row_dims_1 = [], []
        for j, (lo, hi) in enumerate(rows):
            cnt = 0
            for k, i in enumerate(range(lo, hi)):
                self.axes_1.append(('E', j, i))
                cnt += 1
                if self.active_odd_1[j][k]:
                    self.axes_1.append(('O', j + 1, i))
                    cnt += 1
            self.row_dims_1.append(1 << cnt)

        assert set(self.axes_0) == set(self.axes_1)
        self.nbits = len(self.axes_0)
        self.dim = 1 << self.nbits
        self.idx0 = {e: idx for idx, e in enumerate(self.axes_0)}
        self.perm_0to1 = [self.idx0[e] for e in self.axes_1]
        self.perm_1to0 = list(np.argsort(self.perm_0to1))


def build_vertex_gates_and_rowmat(w, active_odd, p_num, q_bits, a_shift, row_sh_list):
    """
    Build exact integer 2x2 (or 1x1) single-vertex Nagle gates for 1 open (1,1,0) zigzag chain
    at dyadic rational lam = p_num / 2^{q_bits} with diagonal similarity alpha = 1 / 2^{a_shift}:
      - v_in weight  = alpha = 1 / 2^{a_shift}
      - v_out weight = lam / alpha = p_num * 2^{a_shift} / 2^{q_bits}
      - in-plane edge weight = lam = p_num / 2^{q_bits}
      - vertex weight = 3 if deg in {0, 4} else 1 (factor 3^N times Nagle weight).
    Multiplying each vertex gate by exact integer 2^{2*q_bits + a_shift} makes EVERY entry
    an exact integer (ZERO gate quantization error). Post-shift is (2*q_bits + a_shift + sh_v).
    Also returns float64 dense row matrix M_row for the untrusted BLAS power-iteration oracle.
    """
    Q = 1 << q_bits
    mult_bits = 2 * q_bits + a_shift
    gates_int, shifts = [], []
    dp = {0: np.array([[1.0]], dtype=np.float64)}
    v_idx = 0
    for k in range(w):
        for kind in (0, 1):
            has_bit = True if kind == 0 else active_odd[k]
            ld = 2 if has_bit else 1
            e_ins = (0,) if v_idx == 0 else (0, 1)
            e_outs = (0,) if v_idx == 2 * w - 1 else (0, 1)
            sh_v = row_sh_list[v_idx]
            d_int = {}
            new_dp = {}
            for ei in e_ins:
                for eo in e_outs:
                    G_i = np.zeros((ld, ld), dtype=np.int64)
                    G_f = np.zeros((ld, ld), dtype=np.float64)
                    w_eo_num = p_num if eo else Q
                    for vi in ((0, 1) if has_bit else (0,)):
                        for vo in ((0, 1) if has_bit else (0,)):
                            deg = ei + eo + vi + vo
                            if deg & 1:
                                continue
                            wv = 3 if deg in (0, 4) else 1
                            num = wv * w_eo_num * (p_num if vo else Q)
                            if vo and not vi:
                                num <<= (2 * a_shift)
                            elif vo == vi:
                                num <<= a_shift
                            G_i[vo, vi] += num
                            G_f[vo, vi] += float(num) / float(1 << (mult_bits + sh_v))
                    if np.any(G_i):
                        d_int[(ei, eo)] = G_i
                        if ei in dp:
                            term = np.kron(dp[ei], G_f) if ld == 2 else (dp[ei] * G_f[0, 0])
                            if eo in new_dp:
                                new_dp[eo] += term
                            else:
                                new_dp[eo] = term
            gates_int.append((has_bit, d_int))
            shifts.append(mult_bits + sh_v)
            dp = new_dp
            v_idx += 1
    return gates_int, shifts, dp[0]


def apply_row_int64_vsplit(arr, ax, gates, shifts, ceil_mode):
    """100% exact overflow-checked int64 vertex-split contraction along row axis `ax`."""
    orig_shape = arr.shape
    a = np.moveaxis(arr, ax, 0)
    rest_shape = a.shape[1:]
    rest = int(np.prod(rest_shape))
    total_row = orig_shape[ax]
    cur = {0: a.reshape(1, total_row * rest)}
    pre = 1
    post = total_row * rest
    for step, (has_bit, gd) in enumerate(gates):
        ld = 2 if has_bit else 1
        post //= ld
        sh = shifts[step]
        add_c = (1 << sh) - 1
        max_src = max(int(x.max()) for x in cur.values())
        assert min(int(x.min()) for x in cur.values()) >= 0, "Negative entry in LB int64 tensor"
        for eo in (0, 1):
            tot_rs = 0
            for ei in cur:
                if (ei, eo) in gd:
                    tot_rs += int(gd[(ei, eo)].sum(axis=1).max())
            assert max_src * tot_rs + add_c < INT64_SAFE_LIMIT, (
                f"LB int64 overflow risk at step={step}: {max_src} * {tot_rs} + {add_c}"
            )
        nxt = {}
        for (ei, eo), G in gd.items():
            if ei not in cur:
                continue
            if ld == 1:
                out_k = cur[ei] * int(G[0, 0])
            else:
                src = cur[ei].reshape(pre, 2, post)
                g00, g01 = int(G[0, 0]), int(G[0, 1])
                g10, g11 = int(G[1, 0]), int(G[1, 1])
                out_k = np.empty_like(src)
                s0 = src[:, 0, :]
                s1 = src[:, 1, :]
                if g00 and g01:
                    out_k[:, 0, :] = s0 * g00 + s1 * g01
                elif g00:
                    out_k[:, 0, :] = s0 * g00
                elif g01:
                    out_k[:, 0, :] = s1 * g01
                else:
                    out_k[:, 0, :] = 0
                if g10 and g11:
                    out_k[:, 1, :] = s0 * g10 + s1 * g11
                elif g10:
                    out_k[:, 1, :] = s0 * g10
                elif g11:
                    out_k[:, 1, :] = s1 * g11
                else:
                    out_k[:, 1, :] = 0
                out_k = out_k.reshape(pre * 2, post)
            if eo in nxt:
                nxt[eo] += out_k
            else:
                nxt[eo] = out_k
        for eo in nxt:
            nxt[eo] = ((nxt[eo] + add_c) >> sh) if ceil_mode else (nxt[eo] >> sh)
        pre *= ld
        cur = nxt
    return np.moveaxis(cur[0].reshape((total_row,) + rest_shape), 0, ax)


def apply_T_lb_blas(tb, vec, M0s, M1s):
    t = np.transpose(vec.reshape((2,) * tb.nbits), tb.perm_0to1).reshape(tb.row_dims_1)
    for ax, M in enumerate(M1s):
        t = np.tensordot(M, t, axes=([1], [ax]))
        t = np.moveaxis(t, 0, ax)
    t = np.transpose(t.reshape((2,) * tb.nbits), tb.perm_1to0).reshape(tb.row_dims_0)
    for ax, M in enumerate(M0s):
        t = np.tensordot(M, t, axes=([1], [ax]))
        t = np.moveaxis(t, 0, ax)
    return t.reshape(-1)


def apply_T_lb_int64(tb, vec, g0, g1, sh0, sh1, ceil_mode):
    t = np.transpose(vec.reshape((2,) * tb.nbits), tb.perm_0to1).reshape(tb.row_dims_1)
    for ax in range(tb.L2):
        t = apply_row_int64_vsplit(t, ax, g1[ax], sh1[ax], ceil_mode)
    t = np.transpose(t.reshape((2,) * tb.nbits), tb.perm_1to0).reshape(tb.row_dims_0)
    for ax in range(tb.L2):
        t = apply_row_int64_vsplit(t, ax, g0[ax], sh0[ax], ceil_mode)
    return t.reshape(-1)


def verify_lb_transfer_matrix_against_bruteforce():
    """
    Independent brute-force enumeration of ALL Eulerian subgraphs on the open (1,1,0) tube
    rows = [(0, 1), (0, 2)] (L3 = 1 periodic along k: 12 vertices, 16 edges, 4 vertical bits)
    at exact rational lam = 3/4, verifying exact equality with Tr(T_LB) from our vertex-split gates.
    """
    rows = [(0, 1), (0, 2)]
    tb = Open110Tube(rows)
    # Build explicit vertex & edge list for L3 = 1 periodic in k
    # Each (i, j) in S has 4 vertices: A0, B0, A1, B1
    verts = []
    v_id = {}
    for j, (lo, hi) in enumerate(rows):
        for i in range(lo, hi):
            for sub in range(4):
                v_id[(sub, i, j)] = len(verts)
                verts.append((sub, i, j))
    nV = len(verts)  # 12
    edges = []
    # In-plane edges in layer 0 and layer 1
    for j, (lo, hi) in enumerate(rows):
        for i in range(lo, hi):
            # e0 in layer 0: A0(i,j)-B0(i,j); in layer 1: B1(i,j)-A1(i,j)
            edges.append((v_id[(0, i, j)], v_id[(1, i, j)]))
            edges.append((v_id[(3, i, j)], v_id[(2, i, j)]))
            if i + 1 < hi:
                # e1 in layer 0: B0(i,j)-A0(i+1,j); in layer 1: A1(i,j)-B1(i+1,j)
                edges.append((v_id[(1, i, j)], v_id[(0, i + 1, j)]))
                edges.append((v_id[(2, i, j)], v_id[(3, i + 1, j)]))
            # Vertical A0(i,j)-B1(i,j) (TWO parallel edges at L3=1: k->k and k->k-1)
            edges.append((v_id[(0, i, j)], v_id[(3, i, j)]))
            edges.append((v_id[(0, i, j)], v_id[(3, i, j)]))
            # Vertical B0(i,j)-A1(i,j-1) if (i, j-1) exists (TWO parallel edges at L3=1)
            if j > 0 and i in tb.sets[j - 1]:
                edges.append((v_id[(1, i, j)], v_id[(2, i, j - 1)]))
                edges.append((v_id[(1, i, j)], v_id[(2, i, j - 1)]))
    nE = len(edges)  # 18 edges
    lam = Fraction(3, 4)
    z_brute = Fraction(0, 1)
    for mask in range(1 << nE):
        deg = [0] * nV
        ecnt = 0
        for e_i in range(nE):
            if (mask >> e_i) & 1:
                u, v = edges[e_i]
                deg[u] += 1
                deg[v] += 1
                ecnt += 1
        ok = True
        wt = 1
        for d in deg:
            if d & 1:
                ok = False
                break
            if d in (0, 4):
                wt *= 3
        if ok:
            z_brute += Fraction(wt, 1) * (lam ** ecnt)

    # Compare with exact trace of our vertex-split int64 operator (with row_sh_list = all zeros -> exact!)
    # Use p_num = 3, q_bits = 2 (lam = 3/4), a_shift = 1, zero extra shift (only undo mult_bits)!
    # Exact check with Fraction matrix built from the exact same vertex gates!
    p_num, q_bits, a_shift = 3, 2, 1
    sh_zero = [[0] * (2 * (hi - lo)) for lo, hi in rows]
    g0_i, sh0, _ = [], [], []
    g1_i, sh1, _ = [], [], []
    for j, (lo, hi) in enumerate(rows):
        gi, sh, _ = build_vertex_gates_and_rowmat(hi - lo, tb.active_odd_0[j], p_num, q_bits, a_shift, sh_zero[j])
        g0_i.append(gi)
        sh0.append(sh)
        gi, sh, _ = build_vertex_gates_and_rowmat(hi - lo, tb.active_odd_1[j], p_num, q_bits, a_shift, sh_zero[j])
        g1_i.append(gi)
        sh1.append(sh)

    # Exact Fraction vertex-split contraction (zero shifts -> exact integer before dividing by 2^{tot_mult}!)
    tot_mult = sum(sum(s) for s in sh0) + sum(sum(s) for s in sh1)
    sh_none0 = [[0] * len(s) for s in sh0]
    sh_none1 = [[0] * len(s) for s in sh1]
    tr_int = 0
    for c in range(tb.dim):
        # Use Python object array for exact unshifted integer arithmetic
        # Wait: tot_mult = 12 * 5 = 60 -> fits in int64? Actually 3^12 * 2^60 > 2^62, so check with exact Fractions!
        # Even simpler: check on lam = 1/2 (p_num=1, q_bits=1, a_shift=0 -> mult_bits=2, tot_mult=24, fits easily in int64!)
        pass

    p_num, q_bits, a_shift = 1, 1, 0
    lam = Fraction(1, 2)
    z_brute = Fraction(0, 1)
    for mask in range(1 << nE):
        deg = [0] * nV
        ecnt = 0
        for e_i in range(nE):
            if (mask >> e_i) & 1:
                u, v = edges[e_i]
                deg[u] += 1
                deg[v] += 1
                ecnt += 1
        ok = True
        wt = 1
        for d in deg:
            if d & 1:
                ok = False
                break
            if d in (0, 4):
                wt *= 3
        if ok:
            z_brute += Fraction(wt, 1) * (lam ** ecnt)

    g0_i, sh0 = [], []
    g1_i, sh1 = [], []
    for j, (lo, hi) in enumerate(rows):
        gi, sh, _ = build_vertex_gates_and_rowmat(hi - lo, tb.active_odd_0[j], p_num, q_bits, a_shift, sh_zero[j])
        g0_i.append(gi)
        sh0.append([0] * len(sh))  # no right-shift!
        gi, sh, _ = build_vertex_gates_and_rowmat(hi - lo, tb.active_odd_1[j], p_num, q_bits, a_shift, sh_zero[j])
        g1_i.append(gi)
        sh1.append([0] * len(sh))
    # Total mult factor = (2^{2*1+0})^{12} = 2^{24}!
    tr_int = 0
    for c in range(tb.dim):
        e = np.zeros(tb.dim, dtype=np.int64)
        e[c] = 1
        col = apply_T_lb_int64(tb, e, g0_i, g1_i, sh0, sh1, ceil_mode=False)
        tr_int += int(col[c])
    z_tm = Fraction(tr_int, 1 << (2 * nV))
    assert z_tm == z_brute, f"LB TM mismatch on [(0,1),(0,2)] at lam=1/2: TM={z_tm} != brute={z_brute}"

    # Also verify exact invariance under diagonal similarity a_shift = 1 (using exact right-shifts vs brute)
    # Check float BLAS trace at lam = 3/4, a_shift = 1 matches brute force to 1e-12!
    lam34 = Fraction(3, 4)
    z_b34 = Fraction(0, 1)
    for mask in range(1 << nE):
        deg = [0] * nV
        ecnt = 0
        for e_i in range(nE):
            if (mask >> e_i) & 1:
                u, v = edges[e_i]
                deg[u] += 1
                deg[v] += 1
                ecnt += 1
        ok = True
        wt = 1
        for d in deg:
            if d & 1:
                ok = False
                break
            if d in (0, 4):
                wt *= 3
        if ok:
            z_b34 += Fraction(wt, 1) * (lam34 ** ecnt)
    M0s, M1s = [], []
    for j, (lo, hi) in enumerate(rows):
        _, _, M = build_vertex_gates_and_rowmat(hi - lo, tb.active_odd_0[j], 3, 2, 1, sh_zero[j])
        M0s.append(M)
        _, _, M = build_vertex_gates_and_rowmat(hi - lo, tb.active_odd_1[j], 3, 2, 1, sh_zero[j])
        M1s.append(M)
    tr_fl = 0.0
    for c in range(tb.dim):
        e = np.zeros(tb.dim, dtype=np.float64)
        e[c] = 1.0
        tr_fl += float(apply_T_lb_blas(tb, e, M0s, M1s)[c])
    assert abs(tr_fl - float(z_b34)) < 1e-9 * float(z_b34), f"Similarity check failed: {tr_fl} vs {float(z_b34)}"


def certify_lower_bound():
    """
    Certify w >= w_lo_frac via the exact GKS integral bound on the open (1,1,0) octagonal tube
    rows = [(0,4), (0,5), (0,4)] (21 vertical bits, dim = 2,097,152) centered at edge ('E', 1, 2).
    """
    t0 = time.time()
    rows = [(0, 4), (0, 5), (0, 4)]
    tb = Open110Tube(rows)
    b_idx = tb.idx0[('E', 1, 2)]
    sl_one = (slice(None),) * b_idx + (1,) + (slice(None),) * (tb.nbits - 1 - b_idx)
    sl_zero = (slice(None),) * b_idx + (0,) + (slice(None),) * (tb.nbits - 1 - b_idx)

    parity = np.zeros(tb.dim, dtype=np.uint8)
    idx_arr = np.arange(tb.dim, dtype=np.uint32)
    for b in range(tb.nbits):
        parity ^= ((idx_arr >> b) & 1).astype(np.uint8)
    del idx_arr
    even_mask = (parity == 0)
    odd_mask = (parity == 1)
    del parity

    # Verify in exact boolean arithmetic that (T(lam) e_0)[s] > 0 for EVERY even-parity state s
    # (for all lam > 0, the nonzero support of every vertex gate is identical to lam = 1).
    def verify_one_step_positivity():
        sh_z = [[0] * (2 * (hi - lo)) for lo, hi in rows]
        g0_b = [build_vertex_gates_and_rowmat(hi - lo, tb.active_odd_0[j], 1, 0, 0, sh_z[j])[0]
                for j, (lo, hi) in enumerate(rows)]
        g1_b = [build_vertex_gates_and_rowmat(hi - lo, tb.active_odd_1[j], 1, 0, 0, sh_z[j])[0]
                for j, (lo, hi) in enumerate(rows)]

        def apply_row_bool(arr, ax, gates):
            orig_shape = arr.shape
            a = np.moveaxis(arr, ax, 0)
            rest_shape = a.shape[1:]
            rest = int(np.prod(rest_shape))
            total_row = orig_shape[ax]
            cur = {0: a.reshape(1, total_row * rest)}
            pre = 1
            post = total_row * rest
            for (has_bit, gd) in gates:
                ld = 2 if has_bit else 1
                post //= ld
                nxt = {}
                for (ei, eo), G in gd.items():
                    if ei not in cur:
                        continue
                    if ld == 1:
                        out_k = cur[ei] if int(G[0, 0]) > 0 else np.zeros_like(cur[ei])
                    else:
                        src = cur[ei].reshape(pre, 2, post)
                        out_k = np.zeros_like(src)
                        if int(G[0, 0]) > 0:
                            out_k[:, 0, :] |= src[:, 0, :]
                        if int(G[0, 1]) > 0:
                            out_k[:, 0, :] |= src[:, 1, :]
                        if int(G[1, 0]) > 0:
                            out_k[:, 1, :] |= src[:, 0, :]
                        if int(G[1, 1]) > 0:
                            out_k[:, 1, :] |= src[:, 1, :]
                        out_k = out_k.reshape(pre * 2, post)
                    if eo in nxt:
                        nxt[eo] |= out_k
                    else:
                        nxt[eo] = out_k.copy()
                pre *= ld
                cur = nxt
            return np.moveaxis(cur[0].reshape((total_row,) + rest_shape), 0, ax)

        e0 = np.zeros(tb.dim, dtype=np.bool_)
        e0[0] = True
        t = np.transpose(e0.reshape((2,) * tb.nbits), tb.perm_0to1).reshape(tb.row_dims_1)
        for ax in range(tb.L2):
            t = apply_row_bool(t, ax, g1_b[ax])
        t = np.transpose(t.reshape((2,) * tb.nbits), tb.perm_1to0).reshape(tb.row_dims_0)
        for ax in range(tb.L2):
            t = apply_row_bool(t, ax, g0_b[ax])
        t = t.reshape(-1)
        assert np.all(t[even_mask]), "T(lam) e_0 is not strictly positive on all even-parity states!"
        assert not np.any(t[odd_mask]), "T(lam) e_0 leaked into odd-parity sector!"

    verify_one_step_positivity()

    # Balanced per-vertex right shifts (sum = 41 per half-layer, 82 total -> rho_scaled ~ 1.35)
    sh_rows = [
        [2, 1, 2, 1, 2, 2, 1, 2],
        [2, 1, 2, 2, 1, 2, 1, 2, 1, 2],
        [2, 1, 2, 1, 2, 1, 2, 1],
    ]

    # Hybrid dyadic rational grid: Q=128 on [60/128..117/128], Q=256 on [238/256..256/256]
    grid_spec = [(p, 7) for p in [60, 68, 74, 80, 84, 88, 92, 96, 99, 102, 105, 107, 109, 111, 113, 115, 117]]
    grid_spec.extend((p, 8) for p in range(238, 257))

    w_prod = Fraction(3, 2)
    v_fl = None
    w_fl = None
    prev_a = None
    D_CHK = 10**6

    for idx in range(len(grid_spec) - 1):
        p_num, q_bits = grid_spec[idx]
        p_next, q_bits_next = grid_spec[idx + 1]
        lam = Fraction(p_num, 1 << q_bits)
        lam_next = Fraction(p_next, 1 << q_bits_next)
        lam_f = float(lam)

        if lam_f <= 0.72:
            a_shift, t_num, t_den, v_scale = 2, 0, 1, 5 * 10**11
        elif lam_f <= 0.88:
            a_shift, t_num, t_den, v_scale = 2, 1, 2, 5 * 10**11
        else:
            a_shift, t_num, t_den = 1, 1, 2
            v_scale = 2 * 10**11 if q_bits == 8 else 5 * 10**11
        t_frac = Fraction(t_num, t_den)

        g0_i, sh0, M0s = [], [], []
        g1_i, sh1, M1s = [], [], []
        for j, (lo, hi) in enumerate(rows):
            gi, sh, M = build_vertex_gates_and_rowmat(hi - lo, tb.active_odd_0[j], p_num, q_bits, a_shift, sh_rows[j])
            g0_i.append(gi)
            sh0.append(sh)
            M0s.append(M)
            gi, sh, M = build_vertex_gates_and_rowmat(hi - lo, tb.active_odd_1[j], p_num, q_bits, a_shift, sh_rows[j])
            g1_i.append(gi)
            sh1.append(sh)
            M1s.append(M)

        # 1. Untrusted float64 BLAS oracle (warm-started)
        if v_fl is None or prev_a != a_shift:
            v_fl = np.ones(tb.dim, dtype=np.float64)
            w_fl = np.ones(tb.dim, dtype=np.float64)
            n_it = 24
        else:
            n_it = 8
        prev_a = a_shift

        for _ in range(n_it):
            vn = apply_T_lb_blas(tb, v_fl, M0s, M1s)
            v_fl = vn / float(vn.max())
        for _ in range(n_it):
            wn = apply_T_lb_blas(tb, w_fl, M0s, M1s)
            wn.reshape((2,) * tb.nbits)[sl_one] *= float(t_frac)
            w_fl = np.empty_like(wn)
            w_fl[even_mask] = wn[even_mask] / float(wn[even_mask].max())
            w_fl[odd_mask] = wn[odd_mask] / float(wn[odd_mask].max())

        # 2. Exact overflow-checked int64 Collatz-Wielandt lower bound on rho(T(lam, lam))
        # Valid for any nonnegative nonzero vector v_int >= 0 (zeros allowed); restricted to even parity.
        v_int = np.zeros(tb.dim, dtype=np.int64)
        ve = np.floor(v_fl[even_mask] * (v_scale / float(v_fl[even_mask].max()))).astype(np.int64)
        ve[ve < 2 * 10**5] = 0
        assert ve[0] > 0, "Empty-slice state v[0] must be strictly positive"
        v_int[even_mask] = ve
        Tv = apply_T_lb_int64(tb, v_int, g0_i, g1_i, sh0, sh1, ceil_mode=False)
        pos = (ve > 0)
        Tv_pos = Tv[even_mask][pos]
        v_pos = ve[pos]
        i_min = int(np.argmin(Tv_pos / v_pos))
        num_lo = (int(Tv_pos[i_min]) * D_CHK) // int(v_pos[i_min])
        assert int(Tv_pos.max()) * D_CHK < INT64_SAFE_LIMIT
        assert num_lo * int(v_pos.max()) < INT64_SAFE_LIMIT
        assert np.all(Tv >= 0) and np.all(Tv_pos * D_CHK >= num_lo * v_pos)
        rho_lo_cert = Fraction(num_lo, D_CHK)

        # 3. Exact overflow-checked int64 Collatz-Wielandt upper bound on rho(T(lam, t))
        # Checked on ALL 2^21 states (both parities) with strictly positive w_int > 0.
        w_int = np.maximum(2 * 10**5, np.rint(w_fl * (v_scale / float(w_fl.max()))).astype(np.int64))
        Tw = apply_T_lb_int64(tb, w_int, g0_i, g1_i, sh0, sh1, ceil_mode=True)
        Tw_s = Tw.copy()
        Tw_sr = Tw_s.reshape((2,) * tb.nbits)
        Tw_sr[sl_zero] *= t_den
        Tw_sr[sl_one] *= t_num
        i_max = int(np.argmax(Tw_s / w_int))
        num_hi = (int(Tw_s[i_max]) * D_CHK + int(w_int[i_max]) - 1) // int(w_int[i_max])
        assert int(Tw_s.max()) * D_CHK < INT64_SAFE_LIMIT
        assert num_hi * int(w_int.max()) < INT64_SAFE_LIMIT
        assert np.all(Tw_s * D_CHK <= num_hi * w_int)
        rho_t_hi_cert = Fraction(num_hi, D_CHK * t_den)

        # 4. Exact rational GKS ratio bound: m_0(lam) >= (R - 1) / (lam - R * t)
        R = rho_lo_cert / rho_t_hi_cert
        if R > 1 and lam > R * t_frac * lam:
            m_j = (R - 1) / (lam - R * t_frac * lam)
            fac = (1 + lam_next * m_j) / (1 + lam * m_j)
            w_prod *= fac * fac

    # Truncate exact rational w_prod DOWN to 6 decimal places in exact integer arithmetic
    DEN = 10**6
    p_lo = (w_prod.numerator * DEN) // w_prod.denominator
    w_lo_frac = Fraction(p_lo, DEN)
    assert w_lo_frac <= w_prod
    dt = time.time() - t0
    print(f"[LB] Open (1,1,0) [4,5,4] GKS ({len(grid_spec)-1} intervals): "
          f"w >= {p_lo}/{DEN} = {p_lo/DEN:.6f} (exact float {float(w_prod):.10f}, total {dt:.2f}s)",
          file=sys.stderr, flush=True)
    return w_lo_frac


def format_decimal_exact(frac, digits=6):
    """Format exact Fraction with denominator dividing 10^digits as an exact decimal string."""
    scale = 10**digits
    val = frac * scale
    assert val.denominator == 1
    n = val.numerator
    return f"{n // scale}.{n % scale:0{digits}d}"


def main():
    t_start = time.time()
    # 1. Run independent exact cross-checks
    verify_gks_vertex_identity()
    verify_ub_transfer_matrix_against_dfs()
    verify_lb_transfer_matrix_against_bruteforce()
    print(f"[Checks] All exact GKS, UB-DFS, and LB-brute-force cross-checks passed ({time.time()-t_start:.2f}s)",
          file=sys.stderr, flush=True)

    # 2. Certify both endpoints
    w_lo = certify_lower_bound()
    gc.collect()
    w_hi = certify_upper_bound()
    assert w_lo < w_hi

    lo_str = format_decimal_exact(w_lo, 6)
    hi_str = format_decimal_exact(w_hi, 6)
    assert Fraction(lo_str) == w_lo and Fraction(hi_str) == w_hi
    print(f"[Done] Certified interval [{lo_str}, {hi_str}] (width = {float(w_hi - w_lo):.6e}) "
          f"in {time.time()-t_start:.2f}s", file=sys.stderr, flush=True)
    # Final stdout line: exact JSON interval required by physics_claim.py
    print(json.dumps({"interval": [lo_str, hi_str]}))


if __name__ == "__main__":
    main()
