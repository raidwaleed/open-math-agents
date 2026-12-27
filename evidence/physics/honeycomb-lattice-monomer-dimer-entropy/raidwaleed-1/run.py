import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import gc
import json
import math
from fractions import Fraction
import numpy as np

# ==============================================================================
# 1. Exact 20-bit Signed Balanced Multi-Limb Fixed-Point Engine
# Value(A) = sum_{k=0}^{L-1} A[k] * BASE^(TOP - k), BASE = 2^20, HALF_B = 2^19.
# For chi <= 640 (and m = 2*chi = 1280 in Gram, L <= 16):
#   single GEMM <= 640 * (2^19)^2 = 2^47.32 < 2^53 (51x headroom)
#   sum of 16 limbs (m=1280) <= 16 * 1280 * (2^19)^2 = 2^52.32 < 2^53 (1.6x headroom)
# Every float64 BLAS dgemm on integer limbs in [-HALF_B, HALF_B] is bit-exact.
# In the certifier, all accumulations use int64 (63-bit signed) with explicit
# assertions on limb integrality, range, and dimension bounds.
# ==============================================================================
W = 20
BASE = 1 << W
HALF_B = BASE >> 1
BASE_F = float(BASE)
INV_BASE_F = 1.0 / BASE_F  # exact 2^-20 in IEEE-754 float64
TOP = 0  # limb 0 weight = 1 (range +-2^19), limb k weight = 2^(-20*k)


def norm_f64(A):
    L = A.shape[0]
    for k in range(L - 1, 0, -1):
        v = A[k]
        c = np.rint(v * INV_BASE_F)
        A[k] = v - c * BASE_F
        A[k - 1] += c
    return A


def norm_int64(A):
    L = A.shape[0]
    for k in range(L - 1, 0, -1):
        v = A[k]
        c = (v + HALF_B) >> W
        A[k] = v - (c << W)
        A[k - 1] += c
    return A


def fp_from_f64(X, L):
    limbs = np.zeros((L,) + X.shape, dtype=np.float64)
    rem = X.astype(np.float64) * (INV_BASE_F ** TOP)
    for k in range(L):
        q = np.rint(rem)
        limbs[k] = q
        rem = (rem - q) * BASE_F
    return norm_f64(limbs)


def fp_to_f64(A):
    res = np.zeros(A.shape[1:], dtype=np.float64)
    for k in range(A.shape[0]):
        w = BASE_F ** (TOP - k)
        if w == 0.0:
            break
        res = res + A[k] * w
    return res


def fp_pad_L(A, new_L):
    old_L = A.shape[0]
    if old_L == new_L:
        return A
    out = np.zeros((new_L,) + A.shape[1:], dtype=np.float64)
    k = min(old_L, new_L)
    out[:k] = A[:k]
    return out


def fp_scale_pow2(A, shift):
    if shift == 0:
        return A.copy()
    L = A.shape[0]
    out = np.zeros_like(A)
    if shift > 0:
        wsh = shift // W
        bsh = shift % W
        mul = float(1 << bsh)
        for k in range(L - wsh):
            out[k] = A[k + wsh] * mul
    else:
        s = -shift
        wsh = s // W
        bsh = s % W
        if bsh == 0:
            out[wsh:] = A[: L - wsh]
        else:
            inv_s = 1.0 / float(1 << bsh)
            mul_lo = float(1 << (W - bsh))
            for k in range(wsh, L):
                v = A[k - wsh]
                hp = np.floor(v * inv_s)
                out[k] += hp
                if k + 1 < L:
                    out[k + 1] += (v - hp * float(1 << bsh)) * mul_lo
    return norm_f64(out)


def limb_desc(M, try_lshape=True):
    nz_r = np.flatnonzero(np.any(M != 0.0, axis=1))
    if len(nz_r) == 0:
        return ("Z", 0, 0)
    rmax = int(nz_r[-1]) + 1
    nz_c = np.flatnonzero(np.any(M[:rmax] != 0.0, axis=0))
    cmax = int(nz_c[-1]) + 1
    if try_lshape and rmax > 144 and cmax > 144:
        for cut in (64, 128, 256, 384):
            if cut < rmax - 32 and cut < cmax - 32:
                if not np.any(M[cut:rmax, cut:cmax] != 0.0):
                    return ("L", cut, cut, rmax, cmax)
    return ("B", rmax, cmax)


def mul_2d_desc(Ai, Bi, sa, sb, out_s, exact_int=False):
    ta = sa[0]
    tb = sb[0]
    if ta == "Z" or tb == "Z":
        return
    if ta == "B" and tb == "B":
        ra, ca = sa[1], sa[2]
        rb, cb = sb[1], sb[2]
        k = min(ca, rb)
        if k == 0:
            return
        p = Ai[:ra, :k] @ Bi[:k, :cb]
        out_s[:ra, :cb] += p.astype(np.int64) if exact_int else p
    elif ta == "L" and tb == "B":
        _, r1, c1, ra, ca = sa
        rb, cb = sb[1], sb[2]
        k1 = min(ca, rb)
        if k1 > 0:
            p1 = Ai[:r1, :k1] @ Bi[:k1, :cb]
            out_s[:r1, :cb] += p1.astype(np.int64) if exact_int else p1
        k2 = min(c1, rb)
        if k2 > 0 and ra > r1:
            p2 = Ai[r1:ra, :k2] @ Bi[:k2, :cb]
            out_s[r1:ra, :cb] += p2.astype(np.int64) if exact_int else p2
    elif ta == "B" and tb == "L":
        ra, ca = sa[1], sa[2]
        _, r2, c2, rb, cb = sb
        k1 = min(ca, rb)
        if k1 > 0:
            p1 = Ai[:ra, :k1] @ Bi[:k1, :c2]
            out_s[:ra, :c2] += p1.astype(np.int64) if exact_int else p1
        k2 = min(ca, r2)
        if k2 > 0 and cb > c2:
            p2 = Ai[:ra, :k2] @ Bi[:k2, c2:cb]
            out_s[:ra, c2:cb] += p2.astype(np.int64) if exact_int else p2
    else:
        _, r1, c1, ra, ca = sa
        _, r2, c2, rb, cb = sb
        k = min(ca, rb)
        if k > 0:
            p = Ai[:r1, :k] @ Bi[:k, :c2]
            out_s[:r1, :c2] += p.astype(np.int64) if exact_int else p
        k = min(ca, r2)
        if k > 0 and cb > c2:
            p = Ai[:r1, :k] @ Bi[:k, c2:cb]
            out_s[:r1, c2:cb] += p.astype(np.int64) if exact_int else p
        k = min(c1, rb)
        if k > 0 and ra > r1:
            p = Ai[r1:ra, :k] @ Bi[:k, :c2]
            out_s[r1:ra, :c2] += p.astype(np.int64) if exact_int else p
        k = min(c1, r2)
        if k > 0 and ra > r1 and cb > c2:
            p = Ai[r1:ra, :k] @ Bi[:k, c2:cb]
            out_s[r1:ra, c2:cb] += p.astype(np.int64) if exact_int else p


def fp_matmul(A, B, out_L=None, exact_int_acc=False, use_lshape=True):
    La, m, p = A.shape
    Lb, _, n = B.shape
    if out_L is None:
        out_L = La
    hi = min(La + Lb - 1, out_L + TOP + (2 if exact_int_acc else 1))
    if m <= 96 and n <= 96 and p <= 96 and not exact_int_acc:
        acc = np.zeros((hi, m, n), dtype=np.float64)
        for i in range(La):
            for j in range(min(Lb, hi - i)):
                acc[i + j] += A[i] @ B[j]
        norm_f64(acc)
        for idx in range(TOP):
            acc[TOP] += acc[idx] * (BASE_F ** (TOP - idx))
        return norm_f64(acc[TOP : TOP + out_L].copy())
    sa = [limb_desc(A[i], try_lshape=use_lshape) for i in range(La)]
    sb = [limb_desc(B[j], try_lshape=use_lshape) for j in range(Lb)]
    if exact_int_acc:
        assert p * (HALF_B * HALF_B) < (1 << 52)
        assert float(np.max(np.abs(A))) <= HALF_B and float(np.max(np.abs(B))) <= HALF_B
        acc = np.zeros((hi, m, n), dtype=np.int64)
        for i in range(La):
            if sa[i][0] == "Z":
                continue
            for j in range(min(Lb, hi - i)):
                if sb[j][0] == "Z":
                    continue
                mul_2d_desc(A[i], B[j], sa[i], sb[j], acc[i + j], exact_int=True)
        norm_int64(acc)
        for idx in range(TOP):
            assert int(np.max(np.abs(acc[idx]))) * (BASE ** (TOP - idx)) < (1 << 60)
            acc[TOP] += acc[idx] * (BASE ** (TOP - idx))
        return norm_int64(acc[TOP : TOP + out_L].copy()).astype(np.float64)
    else:
        acc = np.zeros((hi, m, n), dtype=np.float64)
        for i in range(La):
            if sa[i][0] == "Z":
                continue
            for j in range(min(Lb, hi - i)):
                if sb[j][0] == "Z":
                    continue
                mul_2d_desc(A[i], B[j], sa[i], sb[j], acc[i + j], exact_int=False)
        norm_f64(acc)
        for idx in range(TOP):
            acc[TOP] += acc[idx] * (BASE_F ** (TOP - idx))
        return norm_f64(acc[TOP : TOP + out_L].copy())


def fp_gram(U):
    L, m, c = U.shape
    hi = min(2 * L - 1, L + TOP + 1)
    cols = [0] * L
    for i in range(L):
        nz = np.flatnonzero(np.any(U[i] != 0.0, axis=0))
        cols[i] = int(nz[-1]) + 1 if len(nz) else 0
    acc = np.zeros((hi, c, c), dtype=np.float64)
    for i in range(L):
        ci = cols[i]
        if ci == 0:
            continue
        UiT = U[i, :, :ci].T
        for j in range(i, min(L, hi - i)):
            cj = cols[j]
            if cj == 0:
                continue
            P = UiT @ U[j, :, :cj]
            acc[i + j, :ci, :cj] += P
            if j > i:
                acc[i + j, :cj, :ci] += P.T
    norm_f64(acc)
    for idx in range(TOP):
        acc[TOP] += acc[idx] * (BASE_F ** (TOP - idx))
    return norm_f64(acc[TOP : TOP + L].copy())


def fp_matmul_exact_full(A, B, out_acc=None):
    """100% exact integer product of A (La, m, p) and B (Lb, p, n) -> (La+Lb-1, m, n) int64."""
    La, m, p = A.shape
    Lb, _, n = B.shape
    assert p * (HALF_B * HALF_B) < (1 << 52)
    assert float(np.max(np.abs(A))) <= HALF_B and float(np.max(np.abs(B))) <= HALF_B
    sa = [limb_desc(A[i], try_lshape=True) for i in range(La)]
    sb = [limb_desc(B[j], try_lshape=True) for j in range(Lb)]
    Lh = La + Lb - 1
    acc = np.zeros((Lh, m, n), dtype=np.int64) if out_acc is None else out_acc
    for i in range(La):
        if sa[i][0] == "Z":
            continue
        for j in range(Lb):
            if sb[j][0] == "Z":
                continue
            mul_2d_desc(A[i], B[j], sa[i], sb[j], acc[i + j], exact_int=True)
    return norm_int64(acc)


def apply_col_cuts(U, col_cuts):
    L = U.shape[0]
    c = U.shape[2]
    for k, cut in col_cuts.items():
        if k < L and cut < c:
            U[k, :, cut:] = 0.0
    return U


def apply_lshape_cuts(A, cuts):
    L, m, n = A.shape
    for k, cut in cuts.items():
        if k < L and cut < m and cut < n:
            A[k, cut:, cut:] = 0.0
    return A


def canon_eigh(M):
    """Deterministic symmetric eigendecomposition sorted by decreasing |ev| with canonical signs."""
    M = 0.5 * (M + M.T)
    ev, U = np.linalg.eigh(M)
    idx = np.argsort(-np.abs(ev), kind="mergesort")
    ev = ev[idx]
    U = U[:, idx].copy()
    for j in range(U.shape[1]):
        k = int(np.argmax(np.abs(U[:, j])))
        if U[k, j] < 0.0:
            U[:, j] = -U[:, j]
    return ev, U


def fp_orth_single(V, ns_steps=2):
    L, m, c = V.shape
    Vf = fp_to_f64(V)
    Vs = np.zeros_like(V)
    for j in range(c):
        cn = float(np.linalg.norm(Vf[:, j]))
        if cn > 0.0:
            sh_b = -int(math.floor(math.log2(cn))) - 1
        else:
            nz = np.flatnonzero(np.any(V[:, :, j] != 0.0, axis=1))
            sh_b = W * max(0, int(nz[0]) - TOP) if len(nz) else 0
        if sh_b == 0:
            Vs[:, :, j] = V[:, :, j]
        else:
            Vs[:, :, j] = fp_scale_pow2(V[:, :, j : j + 1], sh_b)[:, :, 0]
    _, Rf = np.linalg.qr(fp_to_f64(Vs))
    Rinv_f = np.linalg.inv(Rf)
    U = fp_matmul(Vs, fp_from_f64(Rinv_f, min(L, 4)), out_L=L, use_lshape=False)
    I_fp = fp_from_f64(np.eye(c), L)
    for _ in range(ns_steps):
        G = fp_gram(U)
        E = norm_f64(G - I_fp)
        U = norm_f64(U - fp_scale_pow2(fp_matmul(U, E, out_L=L, use_lshape=False), -1))
    return U


def fp_orth_blocked(V, ns_steps=2, col_cuts=None, blk_size=96):
    L, m, c = V.shape
    ns_in = min(ns_steps, 2)
    if c <= blk_size:
        U = fp_orth_single(V, ns_steps=ns_steps)
        if col_cuts:
            apply_col_cuts(U, col_cuts)
        return U
    U_out = np.zeros_like(V)
    pos = 0
    while pos < c:
        end = min(c, pos + blk_size)
        Vb = V[:, :, pos:end].copy()
        if pos > 0:
            Up = U_out[:, :, :pos]
            for _ in range(2):
                proj = fp_matmul(Up.transpose(0, 2, 1), Vb, out_L=L, use_lshape=False)
                Vb -= fp_matmul(Up, proj, out_L=L, use_lshape=False)
                del proj
                norm_f64(Vb)
        Ub = fp_orth_single(Vb, ns_steps=ns_in)
        del Vb
        if pos > 0:
            Up = U_out[:, :, :pos]
            proj = fp_matmul(Up.transpose(0, 2, 1), Ub, out_L=L, use_lshape=False)
            Ub -= fp_matmul(Up, proj, out_L=L, use_lshape=False)
            del proj
            norm_f64(Ub)
            Ib = fp_from_f64(np.eye(end - pos), L)
            Eb = fp_gram(Ub)
            Eb -= Ib
            del Ib
            norm_f64(Eb)
            dUb = fp_matmul(Ub, Eb, out_L=L, use_lshape=False)
            del Eb
            Ub -= fp_scale_pow2(dUb, -1)
            del dUb
            norm_f64(Ub)
        U_out[:, :, pos:end] = Ub
        del Ub
        if col_cuts:
            apply_col_cuts(U_out, col_cuts)
        pos = end
    if ns_steps >= 3:
        Ic = fp_from_f64(np.eye(c), L)
        E = fp_gram(U_out)
        E -= Ic
        del Ic
        norm_f64(E)
        dU = fp_matmul(U_out, E, out_L=L, use_lshape=False)
        del E
        U_out -= fp_scale_pow2(dU, -1)
        del dU
        norm_f64(U_out)
    return U_out


def limbs_to_int(limbs):
    val = 0
    for x in limbs:
        val = (val << W) + int(round(float(x)))
    return val


def int_to_limbs(val, L):
    out = np.zeros(L, dtype=np.float64)
    v = int(val)
    for k in range(L - 1, 0, -1):
        rem = v & (BASE - 1)
        if rem >= HALF_B:
            rem -= BASE
        out[k] = float(rem)
        v = (v - rem) >> W
    out[0] = float(v)
    return out


def fp_scalar_mul_exact_int(s_limbs, A_f64, L):
    """Exact int64 scalar-times-matrix multiplication with hi = L + TOP + 2 (< 0.51 lsb/entry error)."""
    _, m, n = A_f64.shape
    s_i = s_limbs.astype(np.int64)
    A_i = A_f64.astype(np.int64)
    assert int(np.max(np.abs(s_i))) <= HALF_B and int(np.max(np.abs(A_i))) <= HALF_B
    hi = min(2 * L - 1, L + TOP + 2)
    acc = np.zeros((hi, m, n), dtype=np.int64)
    for i in range(L):
        si = int(s_i[i])
        if si == 0:
            continue
        for j in range(min(L, hi - i)):
            acc[i + j] += si * A_i[j]
    norm_int64(acc)
    for idx in range(TOP):
        assert int(np.max(np.abs(acc[idx]))) * (BASE ** (TOP - idx)) < (1 << 60)
        acc[TOP] += acc[idx] * (BASE ** (TOP - idx))
    return norm_int64(acc[TOP : TOP + L].copy())



def fp_sym_deflate_inplace(C_cur, Uk, CUk, Hk, blk=256):
    """In-place C_cur -= Uk @ CUk.T + CUk @ Uk.T - Uk @ Hk @ Uk.T with O(blk * n) temp RAM."""
    L_s, n, k = Uk.shape
    # W = CUk - 0.5 * (Uk @ Hk), so update is C_cur -= Uk @ W.T + W @ Uk.T
    W_mat = norm_f64(CUk - fp_scale_pow2(fp_matmul(Uk, Hk, out_L=L_s, use_lshape=False), -1))
    WT = W_mat.transpose(0, 2, 1)
    UkT = Uk.transpose(0, 2, 1)
    for r0 in range(0, n, blk):
        r1 = min(n, r0 + blk)
        B1 = fp_matmul(Uk[:, r0:r1, :], WT, out_L=L_s, use_lshape=False)
        C_cur[:, r0:r1, :] -= B1
        del B1
        B2 = fp_matmul(W_mat[:, r0:r1, :], UkT, out_L=L_s, use_lshape=False)
        C_cur[:, r0:r1, :] -= B2
        del B2
    del W_mat, WT, UkT
    norm_f64(C_cur)

def multi_stage_eigh_fp(C_in, n_keep=None, L_sub=8, step_dec=1e-6, want_diag=False, inplace_C=False):
    """Multi-stage deflated symmetric eigensolver resolving spectrum cleanly down to 1e-30."""
    L_in, n, _ = C_in.shape
    if n_keep is None:
        n_keep = n
    L_s = min(L_in, L_sub)
    C_cur = C_in[:L_s] if (inplace_C and L_s == L_in) else C_in[:L_s].copy()
    U_list = []
    ev_list = []
    taken = 0
    while taken < n_keep:
        Cf_raw = fp_to_f64(C_cur)
        mx = float(np.max(np.abs(Cf_raw)))
        if mx == 0.0:
            break
        sh_b = -int(math.floor(math.log2(mx)))
        Cf = fp_to_f64(fp_scale_pow2(C_cur, sh_b))
        ev, Q = canon_eigh(Cf)
        rem = n_keep - taken
        k_take = int(np.sum(np.abs(ev) >= step_dec * abs(ev[0])))
        k_take = max(1, min(k_take, rem))
        Uk = fp_from_f64(Q[:, :k_take], L_s)
        def proj_out_list(X_in):
            for Up in U_list:
                pr = fp_matmul(Up.transpose(0, 2, 1), X_in, out_L=L_s, use_lshape=False)
                X_in -= fp_matmul(Up, pr, out_L=L_s, use_lshape=False)
                del pr
            norm_f64(X_in)
            return X_in

        if U_list:
            for _ in range(2):
                Uk = proj_out_list(Uk)
        Uk = fp_orth_blocked(Uk, ns_steps=3)
        if taken + k_take < n:
            CU = fp_matmul(C_cur, Uk, out_L=L_s, use_lshape=False)
            del Uk
            if U_list:
                CU = proj_out_list(CU)
            Uk = fp_orth_blocked(CU, ns_steps=3)
            del CU
            if U_list:
                Uk = proj_out_list(Uk)
                Ik = fp_from_f64(np.eye(k_take), L_s)
                Ek = fp_gram(Uk)
                Ek -= Ik
                del Ik
                norm_f64(Ek)
                dUk = fp_matmul(Uk, Ek, out_L=L_s, use_lshape=False)
                del Ek
                Uk -= fp_scale_pow2(dUk, -1)
                del dUk
                norm_f64(Uk)
        CUk = fp_matmul(C_cur, Uk, out_L=L_s, use_lshape=False)
        Hk = fp_matmul(Uk.transpose(0, 2, 1), CUk, out_L=L_s, use_lshape=False)
        Hk = fp_scale_pow2(norm_f64(Hk + Hk.transpose(0, 2, 1)), -1)
        if want_diag:
            ev_k, Vk = canon_eigh(fp_to_f64(fp_scale_pow2(Hk, sh_b)))
            Vk_fp = fp_orth_blocked(fp_from_f64(Vk, L_s), ns_steps=3)
            U_list.append(fp_matmul(Uk, Vk_fp, out_L=L_s, use_lshape=False))
            del Vk_fp
            ev_list.append(ev_k * (2.0 ** (-sh_b)))
        else:
            U_list.append(Uk)
        taken += k_take
        if taken >= n_keep:
            del CUk, Hk
            break
        fp_sym_deflate_inplace(C_cur, Uk, CUk, Hk, blk=256)
        del CUk, Hk
    del C_cur
    res_U = np.concatenate(U_list, axis=2)
    del U_list
    return (np.concatenate(ev_list) if want_diag else None), res_U


def fp_diag_mul_left(d_limbs, A):
    L, m, n = A.shape
    hi = L + TOP + 1
    acc = np.zeros((hi, m, n), dtype=np.float64)
    for i in range(L):
        di = d_limbs[i]
        if not np.any(di != 0.0):
            continue
        for j in range(min(L, hi - i)):
            acc[i + j] += di[:, None] * A[j]
    norm_f64(acc)
    for idx in range(TOP):
        acc[TOP] += acc[idx] * (BASE_F ** (TOP - idx))
    return norm_f64(acc[TOP : TOP + L].copy())


def fp_diag_mul_right(A, d_limbs):
    L, m, n = A.shape
    hi = L + TOP + 1
    acc = np.zeros((hi, m, n), dtype=np.float64)
    for i in range(L):
        for j in range(min(L, hi - i)):
            dj = d_limbs[j]
            if not np.any(dj != 0.0):
                continue
            acc[i + j] += A[i] * dj[None, :]
    norm_f64(acc)
    for idx in range(TOP):
        acc[TOP] += acc[idx] * (BASE_F ** (TOP - idx))
    return norm_f64(acc[TOP : TOP + L].copy())


def scale_cols_pow2(A, shifts):
    L, m, n = A.shape
    out = np.zeros_like(A)
    for sh in np.unique(shifts):
        cols = np.flatnonzero(shifts == sh)
        if sh == 0:
            out[:, :, cols] = A[:, :, cols]
        else:
            wsh = int(sh) // W
            bsh = int(sh) % W
            mul = float(1 << bsh)
            for k in range(L - wsh):
                out[k, :, cols] = A[k + wsh, :, cols] * mul
    return norm_f64(out)


# ==============================================================================
# 2. Exact Convention, Brute-Force Graph, and MPO Identity Self-Checks
# ==============================================================================
def count_matchings_bruteforce(n_verts, edges):
    adj = [0] * n_verts
    for u, v in edges:
        adj[u] |= 1 << v
        adj[v] |= 1 << u
    memo = {}

    def rec(mask):
        if mask == 0:
            return 1
        if mask in memo:
            return memo[mask]
        lsb = mask & -mask
        u = lsb.bit_length() - 1
        rest = mask ^ lsb
        total = rec(rest)
        nbrs = adj[u] & rest
        while nbrs:
            nb = nbrs & -nbrs
            total += rec(rest ^ nb)
            nbrs ^= nb
        memo[mask] = total
        return total

    return rec((1 << n_verts) - 1)


def build_honeycomb_edges(m, n, periodic_h=False, periodic_v=False):
    edges = []
    for i in range(m):
        for j in range(n - 1):
            edges.append((i * n + j, i * n + j + 1))
        if periodic_h and n >= 2:
            edges.append((i * n + n - 1, i * n))
    for i in range(m - 1):
        for j in range(n):
            if (i + j) % 2 == 0:
                edges.append((i * n + j, (i + 1) * n + j))
    if periodic_v and m >= 2:
        for j in range(n):
            if ((m - 1) + j) % 2 == 0:
                edges.append(((m - 1) * n + j, j))
    return edges


def build_Ak_exact_int(k, periodic=True):
    N = 1 << k
    Ks = (((1, 1), (1, 0)), ((1, 0), (0, 0)))
    Wm = [[[[Ks[a][i][0] * Ks[b][0][j] + Ks[a][i][1] * Ks[b][1][j]
             for j in (0, 1)] for i in (0, 1)] for b in (0, 1)] for a in (0, 1)]
    T = [[0] * N for _ in range(N)]
    for s0 in ((0, 1) if periodic else (0,)):
        cur = [[[0]] for _ in range(2)]
        cur[s0][0][0] = 1
        for r in range(k):
            old_n = 1 << r
            new_n = 1 << (r + 1)
            nxt = [[[0] * new_n for _ in range(new_n)] for _ in range(2)]
            for i in (0, 1):
                for a in range(old_n):
                    for b in range(old_n):
                        val = cur[i][a][b]
                        if val == 0:
                            continue
                        for ab in (0, 1):
                            for bb in (0, 1):
                                for j in (0, 1):
                                    w = Wm[ab][bb][i][j]
                                    if w:
                                        nxt[j][(a << 1) | ab][(b << 1) | bb] += val * w
            cur = nxt
        for a in range(N):
            for b in range(N):
                T[a][b] += cur[s0][a][b]
    A = [[0] * N for _ in range(N)]
    for x in range(N):
        bits = [(x >> (k - 1 - r)) & 1 for r in range(k)]
        rbits = ([bits[0]] + bits[1:][::-1]) if periodic else bits[::-1]
        y = 0
        for b in rbits:
            y = (y << 1) | b
        A[x] = T[y][:]
    for x in range(N):
        for y in range(N):
            assert A[x][y] == A[y][x] and A[x][y] >= 1
    return A, T


def verify_conventions():
    assert count_matchings_bruteforce(2, build_honeycomb_edges(1, 2)) == 2
    assert count_matchings_bruteforce(6, build_honeycomb_edges(2, 3)) == 18
    assert count_matchings_bruteforce(10, build_honeycomb_edges(2, 5)) == 148
    assert count_matchings_bruteforce(16, build_honeycomb_edges(4, 4)) == 2679

    # Cross-check A_k, A_k^open, and exact MPS traces Tr(E_j^k) == <v_k|A_k^j|v_k>
    K0 = np.array([[1, 1], [1, 0]], dtype=np.int64)
    K1 = np.array([[1, 0], [0, 0]], dtype=np.int64)
    Ks = [K0, K1]
    Wm = [[Ks[a] @ Ks[b] for b in (0, 1)] for a in (0, 1)]
    M2 = [[Wm[a][0] if False else np.kron(Wm[a][0], Wm[c][0]) + np.kron(Wm[a][1], Wm[c][1])
           for c in (0, 1)] for a in (0, 1)]
    # Exact D-symmetric 2x2 integer test pair (D = diag(1, -1))
    B_tst = [np.array([[3, 2], [-2, 5]], dtype=np.int64),
             np.array([[4, -1], [1, 2]], dtype=np.int64)]
    E0_t = np.kron(B_tst[0], B_tst[0]) + np.kron(B_tst[1], B_tst[1])
    E1_t = sum(np.kron(Wm[a][b], np.kron(B_tst[a], B_tst[b])) for a in (0, 1) for b in (0, 1))
    E2_t = sum(np.kron(M2[a][c], np.kron(B_tst[a], B_tst[c])) for a in (0, 1) for c in (0, 1))

    for k in (2, 3):
        A_per, _ = build_Ak_exact_int(k, periodic=True)
        A_op, T_op = build_Ak_exact_int(k, periodic=False)
        N = 1 << k
        A2 = [[sum(A_per[i][m] * A_per[m][j] for m in range(N)) for j in range(N)] for i in range(N)]
        assert sum(A2[i][i] for i in range(N)) == count_matchings_bruteforce(
            4 * k, build_honeycomb_edges(2, 2 * k, periodic_h=True, periodic_v=True)
        )
        S_op = [[sum(T_op[m][i] * T_op[m][j] for m in range(N)) for j in range(N)] for i in range(N)]
        assert S_op[0][0] == count_matchings_bruteforce(
            4 * k, build_honeycomb_edges(2, 2 * k, periodic_h=False, periodic_v=False)
        )
        if k == 2:
            A4 = [[sum(A2[i][m] * A2[m][j] for m in range(N)) for j in range(N)] for i in range(N)]
            assert sum(A4[i][i] for i in range(N)) == count_matchings_bruteforce(
                8 * k, build_honeycomb_edges(4, 2 * k, periodic_h=True, periodic_v=True)
            )
            assert sum(S_op[0][m] * S_op[m][0] for m in range(N)) == count_matchings_bruteforce(
                8 * k, build_honeycomb_edges(4, 2 * k, periodic_h=False, periodic_v=False)
            )
        # Verify MPS trace identities for periodic & open boundary conditions!
        v_per = np.zeros(N, dtype=np.int64)
        v_op = np.zeros(N, dtype=np.int64)
        for x in range(N):
            M_prod = np.eye(2, dtype=np.int64)
            for r in range(k):
                M_prod = M_prod @ B_tst[(x >> (k - 1 - r)) & 1]
            v_per[x] = int(np.trace(M_prod))
            v_op[x] = int(M_prod[0, 0])
        A_np = np.array(A_per, dtype=np.int64)
        Aop_np = np.array(A_op, dtype=np.int64)
        assert int(v_per @ v_per) == int(np.trace(np.linalg.matrix_power(E0_t, k)))
        assert int(v_per @ (A_np @ v_per)) == int(np.trace(np.linalg.matrix_power(E1_t, k)))
        assert int(v_per @ (A_np @ (A_np @ v_per))) == int(np.trace(np.linalg.matrix_power(E2_t, k)))
        # Open-strip Rayleigh identities: <v_op|v_op> = (e0 x e0)^T E0^k (e0 x e0), <v_op|A_op|v_op> = (e0 x e0 x e0)^T E1^k (e0 x e0 x e0)
        assert int(v_op @ v_op) == int(np.linalg.matrix_power(E0_t, k)[0, 0])
        assert int(v_op @ (Aop_np @ v_op)) == int(np.linalg.matrix_power(E1_t, k)[0, 0])

    # Exact integer verification of biorthogonal intertwiners L0, L1, L2 & half-step IP identities!
    D_t = np.diag([1, -1])
    S2_t = np.kron(K0, K0) + np.kron(K1, K1)
    assert int(np.sum(S2_t * S2_t)) == 12
    # Test R0 (sym), R1 (general), R2 (Phi-symmetric: R2[i,j]^T = R2[j,i])
    R0_t = np.array([[7, 3], [3, 5]], dtype=np.int64)
    L0_t = D_t @ R0_t @ D_t
    E0R0 = B_tst[0] @ R0_t @ B_tst[0].T + B_tst[1] @ R0_t @ B_tst[1].T
    E0TL0 = B_tst[0].T @ L0_t @ B_tst[0] + B_tst[1].T @ L0_t @ B_tst[1]
    assert np.array_equal(E0TL0, D_t @ E0R0 @ D_t)
    M0t = [B_tst[a] @ R0_t for a in (0, 1)]
    assert int(np.sum(L0_t * E0R0)) == sum(int(np.trace((D_t @ M0t[a] @ D_t) @ M0t[a])) for a in (0, 1))

    R1_t = [np.array([[2, 5], [-1, 3]], dtype=np.int64), np.array([[4, -2], [7, 1]], dtype=np.int64)]
    L1_t = [D_t @ R1_t[s].T @ D_t for s in (0, 1)]
    E1R1 = (E1_t @ np.concatenate([R1_t[0].ravel(), R1_t[1].ravel()])).reshape(2, 2, 2)
    E1TL1 = (E1_t.T @ np.concatenate([L1_t[0].ravel(), L1_t[1].ravel()])).reshape(2, 2, 2)
    for s in (0, 1):
        assert np.array_equal(E1TL1[s], D_t @ E1R1[s].T @ D_t)
    Z0t = (R1_t[0] + R1_t[1]) @ B_tst[0].T + R1_t[0] @ B_tst[1].T
    Z1t = R1_t[0] @ B_tst[0].T
    assert sum(int(np.sum(L1_t[s] * E1R1[s])) for s in (0, 1)) == int(
        np.trace((D_t @ Z0t @ D_t) @ Z0t) + np.trace((D_t @ Z1t @ D_t) @ Z1t)
    )

    R2_00 = np.array([[5, 2], [2, 3]], dtype=np.int64)
    R2_01 = np.array([[1, 4], [-3, 2]], dtype=np.int64)
    R2_11 = np.array([[6, -1], [-1, 4]], dtype=np.int64)
    R2_t = [[R2_00, R2_01], [R2_01.T, R2_11]]
    P2_t = [
        [2 * R2_00 + R2_01 + R2_01.T + R2_11, R2_00 + R2_01.T],
        [R2_00 + R2_01, R2_00],
    ]
    L2_t = [[D_t @ P2_t[i][j] @ D_t for j in (0, 1)] for i in (0, 1)]
    r2_vec = np.concatenate([R2_t[i][j].ravel() for i in (0, 1) for j in (0, 1)])
    l2_vec = np.concatenate([L2_t[i][j].ravel() for i in (0, 1) for j in (0, 1)])
    E2R2 = (E2_t @ r2_vec).reshape(2, 2, 2, 2)
    E2TL2 = (E2_t.T @ l2_vec).reshape(2, 2, 2, 2)
    # Check E2^T(L2) == D (S2 E2(R2)) D
    S_E2R2 = np.tensordot(S2_t.reshape(2, 2, 2, 2), E2R2, axes=([2, 3], [0, 1]))
    for i in (0, 1):
        for j in (0, 1):
            assert np.array_equal(E2TL2[i, j], D_t @ S_E2R2[i, j] @ D_t)
    Q2_t = [
        [(P2_t[i][0] + P2_t[i][1]) @ B_tst[0].T + P2_t[i][0] @ B_tst[1].T, P2_t[i][0] @ B_tst[0].T]
        for i in (0, 1)
    ]
    assert int(l2_vec @ (E2_t @ r2_vec)) == sum(
        int(np.trace((D_t @ Q2_t[j][i] @ D_t) @ Q2_t[i][j])) for i in (0, 1) for j in (0, 1)
    )


# ==============================================================================
# 3. Solver: Progressive Zero-eigh 60-degree CTMRG -> Exact D-sym (B0, B1, R0, R1, R2)
#    (Uncertified numerical generator; every output is verified independently in Section 4.)
# ==============================================================================
def solve_mps_candidates(chi_final=640, L_final=16):
    c_half = chi_final // 2
    c_qtr = chi_final // 4
    schedule = [
        (2, 5, 2),
        (4, 5, 4),
        (8, 6, 6),
        (16, 7, 8),
        (32, 8, 10),
        (64, 9, 10),
        (c_qtr, 11, 12),
        (c_half, 10, 5),
        (c_half, 14, 6),
        # Step 0 at chi_final is exact zero-cost 2x doubling (c_half -> chi_final),
        # then 10 steps at L=14 (L_sub=8) + 4 polish steps at L=16 (L_sub=9)!
        (chi_final, 14, 11),
        (chi_final, L_final, 4),
    ]

    C = fp_from_f64(np.array([[1.0]]), 5)
    T0 = fp_from_f64(np.array([[1.0]]), 5)
    T1 = fp_from_f64(np.array([[1.0]]), 5)

    for chi_t, L_st, n_steps in schedule:
        C = fp_pad_L(C, L_st)
        T0 = fp_pad_L(T0, L_st)
        T1 = fp_pad_L(T1, L_st)
        for st in range(n_steps):
            c = C.shape[1]
            T0C = fp_matmul(T0, C)
            M00 = fp_matmul(T0C, T0.transpose(0, 2, 1))
            M01 = fp_matmul(T0C, T1.transpose(0, 2, 1))
            del T0C
            S = norm_f64(M00 + M01 + M01.transpose(0, 2, 1))
            del M01
            SM = norm_f64(S + M00)
            new_c = min(chi_t, 2 * c)
            if new_c == 2 * c:
                # Exact U = I_{2c} doubling with ZERO matmuls / eigh / orth!
                C_new = np.zeros((L_st, 2 * c, 2 * c), dtype=np.float64)
                C_new[:, :c, :c] = SM
                C_new[:, :c, c:] = S
                C_new[:, c:, :c] = S
                del M00, S, SM
                T01 = norm_f64(T0 + T1)
                T1_n = np.zeros((L_st, 2 * c, 2 * c), dtype=np.float64)
                T1_n[:, :c, :c] = T01
                T1_n[:, :c, c:] = T0
                T0_n = np.zeros((L_st, 2 * c, 2 * c), dtype=np.float64)
                T0_n[:, :c, :c] = norm_f64(T01 + T0)
                T0_n[:, :c, c:] = T0
                T0_n[:, c:, :c] = T01
                T0_n[:, c:, c:] = T0
                del T01
                C = C_new
            else:
                def apply_Cn(U_in):
                    u0 = U_in[:, :c, :]
                    u1 = U_in[:, c:, :]
                    su0 = fp_matmul(S, u0, use_lshape=True)
                    top_b = fp_matmul(S, norm_f64(u0 + u1), use_lshape=True)
                    top_b += fp_matmul(M00, u0, use_lshape=True)
                    norm_f64(top_b)
                    out = np.empty_like(U_in)
                    out[:, :c, :] = top_b
                    out[:, c:, :] = su0
                    return out

                if new_c >= 192:
                    # 3-stage deflated eigh (step_dec=1e-8, L_sub=7 => 36.1 digits, low peak RSS < 1 GiB!)
                    L_sub = min(L_st, 9 if (chi_t == chi_final and L_st == L_final) else 8)
                    del C
                    Cn_sub = np.zeros((L_sub, 2 * c, 2 * c), dtype=np.float64)
                    Cn_sub[:, :c, :c] = SM[:L_sub]
                    Cn_sub[:, :c, c:] = S[:L_sub]
                    Cn_sub[:, c:, :c] = S[:L_sub]
                    del SM
                    _, U_sub = multi_stage_eigh_fp(Cn_sub, n_keep=new_c, L_sub=L_sub, step_dec=1e-6, want_diag=False, inplace_C=True)
                    del Cn_sub
                    gc.collect()
                    U = fp_pad_L(U_sub, L_st)
                    del U_sub
                    # Refine top k_top=128 columns (|c_128|^6 ~ 1e-84 -> 1e-156 with L_sub=7!)
                    k_top = min(192, new_c // 2)
                    Ut = U[:, :, :k_top].copy()
                    n_ru = 2 if (L_st >= 14) else 1
                    for _ in range(n_ru):
                        Ut = fp_orth_blocked(apply_Cn(Ut), ns_steps=3)
                    Ub = U[:, :, k_top:]
                    pr = fp_matmul(Ut.transpose(0, 2, 1), Ub, out_L=L_st, use_lshape=False)
                    Ub -= fp_matmul(Ut, pr, out_L=L_st, use_lshape=False)
                    del pr
                    norm_f64(Ub)
                    U[:, :, :k_top] = Ut
                    del Ut, Ub
                    In = fp_from_f64(np.eye(new_c), L_st)
                    n_pol = 2 if (L_st >= 14) else 1
                    for _ in range(n_pol):
                        E = fp_gram(U)
                        E -= In
                        norm_f64(E)
                        for r0, r1 in ((0, c), (c, 2 * c)):
                            dUr = fp_matmul(U[:, r0:r1, :], E, out_L=L_st, use_lshape=False)
                            U[:, r0:r1, :] -= fp_scale_pow2(dUr, -1)
                            del dUr
                        del E
                        norm_f64(U)
                    del In
                else:
                    Sf = fp_to_f64(S)
                    SMf = fp_to_f64(SM)
                    del SM
                    Cnf = np.zeros((2 * c, 2 * c), dtype=np.float64)
                    Cnf[:c, :c] = SMf
                    Cnf[:c, c:] = Sf
                    Cnf[c:, :c] = Sf
                    _, U_a = canon_eigh(Cnf)
                    U = fp_from_f64(U_a[:, :new_c], L_st)
                    m_sub = 2 if chi_t >= 32 else 1
                    for it_m in range(m_sub):
                        U = fp_orth_blocked(apply_Cn(U), ns_steps=(2 if it_m < m_sub - 1 else 3))

                # Compute C = U^T Cn U directly without materializing (L, 2*c, c) CnU!
                u0 = U[:, :c, :]
                u1 = U[:, c:, :]
                su0 = fp_matmul(S, u0, use_lshape=True)
                C = fp_matmul(u1.transpose(0, 2, 1), su0, use_lshape=False)
                del su0
                u01 = norm_f64(u0 + u1)
                top_b = fp_matmul(S, u01, use_lshape=True)
                del u01, S
                top_b += fp_matmul(M00, u0, use_lshape=True)
                del M00
                norm_f64(top_b)
                C += fp_matmul(u0.transpose(0, 2, 1), top_b, use_lshape=False)
                del top_b, u0, u1
                C = fp_scale_pow2(norm_f64(C + C.transpose(0, 2, 1)), -1)

                U0 = U[:, :c, :]
                U1 = U[:, c:, :]
                T01 = norm_f64(T0 + T1)
                del T1
                A01 = fp_matmul(T01, U0)
                del T01
                A01 += fp_matmul(T0, U1)
                norm_f64(A01)
                T1_n = fp_matmul(U0.transpose(0, 2, 1), A01, use_lshape=False)
                U01 = norm_f64(U0 + U1)
                T0_n = fp_matmul(U01.transpose(0, 2, 1), A01, use_lshape=False)
                del A01, U01
                T0U0 = fp_matmul(T0, U0)
                del T0
                T0_n += fp_matmul(U0.transpose(0, 2, 1), T0U0, use_lshape=False)
                del T0U0
                norm_f64(T0_n)
                del U, U0, U1

            mc = float(np.max(np.abs(fp_to_f64(C))))
            C = fp_scale_pow2(C, -int(math.floor(math.log2(mc))))
            mt = float(np.max(np.abs(fp_to_f64(T0_n))))
            sh_t = -int(math.floor(math.log2(mt)))
            T0 = fp_scale_pow2(T0_n, sh_t)
            T1 = fp_scale_pow2(T1_n, sh_t)
            del T0_n, T1_n
            if chi_t >= 232:
                gc.collect()

    chi = C.shape[1]
    L = L_final
    bits_f = W * (L - 1 - TOP)

    # Multi-stage deflated diagonalization of C down to 1e-25, then Newton +/- off-block elimination
    ev_c, Q_sub = multi_stage_eigh_fp(C, n_keep=chi, L_sub=min(L, 9), step_dec=1e-6, want_diag=True)
    D_sgn = np.sign(ev_c)
    D_sgn[D_sgn == 0] = 1.0
    if D_sgn[0] < 0:
        D_sgn = -D_sgn
        C = -C
    Q_fp = fp_pad_L(Q_sub, L)
    del Q_sub
    In = fp_from_f64(np.eye(chi), L)
    for _ in range(2):
        Q_fp = norm_f64(Q_fp - fp_scale_pow2(fp_matmul(Q_fp, norm_f64(fp_gram(Q_fp) - In), use_lshape=False), -1))
    C = fp_matmul(Q_fp.transpose(0, 2, 1), fp_matmul(C, Q_fp))
    C = fp_scale_pow2(norm_f64(C + C.transpose(0, 2, 1)), -1)
    T0 = fp_matmul(Q_fp.transpose(0, 2, 1), fp_matmul(T0, Q_fp))
    T1 = fp_matmul(Q_fp.transpose(0, 2, 1), fp_matmul(T1, Q_fp))
    del Q_fp

    idx_p = np.where(D_sgn > 0)[0]
    idx_m = np.where(D_sgn < 0)[0]
    for it_bd in range(8):
        c_diag_int = [limbs_to_int(C[:, i, i]) for i in range(chi)]
        K = np.zeros((L, chi, chi), dtype=np.float64)
        C_pm_nz = np.any(C[:, idx_p][:, :, idx_m] != 0.0, axis=0)
        pi_l, mj_l = np.where(C_pm_nz)
        max_bl = 0
        for pi_k, mj_k in zip(pi_l, mj_l):
            i = int(idx_p[pi_k])
            j = int(idx_m[mj_k])
            cij = limbs_to_int(C[:, i, j])
            if cij == 0:
                continue
            kij = (cij << bits_f) // (c_diag_int[j] - c_diag_int[i])
            if kij != 0:
                bl = kij.bit_length()
                if bl > max_bl:
                    max_bl = bl
                kl = int_to_limbs(kij, L)
                K[:, i, j] = kl
                K[:, j, i] = -kl
        if max_bl < 4:
            break
        Q_rot = norm_f64(In + K + fp_scale_pow2(fp_matmul(K, K), -1))
        Q_rot = norm_f64(Q_rot - fp_scale_pow2(fp_matmul(Q_rot, norm_f64(fp_gram(Q_rot) - In), use_lshape=False), -1))
        C = fp_matmul(Q_rot.transpose(0, 2, 1), fp_matmul(C, Q_rot))
        C = fp_scale_pow2(norm_f64(C + C.transpose(0, 2, 1)), -1)
        T0 = fp_matmul(Q_rot.transpose(0, 2, 1), fp_matmul(T0, Q_rot))
        T1 = fp_matmul(Q_rot.transpose(0, 2, 1), fp_matmul(T1, Q_rot))
        del K, Q_rot
    del In

    absC = np.zeros_like(C)
    absC[:, np.ix_(idx_p, idx_p)[0], np.ix_(idx_p, idx_p)[1]] = C[
        :, np.ix_(idx_p, idx_p)[0], np.ix_(idx_p, idx_p)[1]
    ]
    absC[:, np.ix_(idx_m, idx_m)[0], np.ix_(idx_m, idx_m)[1]] = -C[
        :, np.ix_(idx_m, idx_m)[0], np.ix_(idx_m, idx_m)[1]
    ]
    del C

    S_int = []
    S_vec = np.zeros((L, chi), dtype=np.float64)
    M_inv_vec = np.zeros((L, chi), dtype=np.float64)
    S_shifts = np.zeros(chi, dtype=np.int64)
    for i in range(chi):
        iv = limbs_to_int(absC[:, i, i])
        assert iv > 0
        si = math.isqrt(iv << bits_f)
        S_int.append(si)
        S_vec[:, i] = int_to_limbs(si, L)
        bl = si.bit_length()
        S_shifts[i] = bits_f - bl + 1
        M_inv_vec[:, i] = int_to_limbs(((1 << (bits_f + bl - 1)) + (si >> 1)) // si, L)

    M = fp_from_f64(np.eye(chi), L)
    for blk in (idx_p, idx_m):
        sub_nz = np.any(absC[:, blk][:, :, blk] != 0.0, axis=0)
        ai_l, bi_l = np.where(np.triu(sub_nz, 1))
        for ak, bk in zip(ai_l, bi_l):
            i = int(blk[ak])
            j = int(blk[bk])
            cij = limbs_to_int(absC[:, i, j])
            if cij == 0:
                continue
            mij = (cij << (2 * bits_f)) // (S_int[i] * S_int[j])
            if mij != 0:
                ml = int_to_limbs(mij, L)
                M[:, i, j] = ml
                M[:, j, i] = ml
    I3 = fp_from_f64(3.0 * np.eye(chi), L)
    Minvh = fp_from_f64(np.eye(chi), L)
    for _ in range(4):
        X2 = fp_matmul(Minvh, Minvh)
        Minvh = fp_scale_pow2(fp_matmul(Minvh, norm_f64(I3 - fp_matmul(M, X2))), -1)
    Mh = fp_matmul(M, Minvh)
    del M, I3

    ST0S = scale_cols_pow2(fp_diag_mul_right(fp_diag_mul_left(S_vec, T0), M_inv_vec), S_shifts)
    del T0
    ST1S = scale_cols_pow2(fp_diag_mul_right(fp_diag_mul_left(S_vec, T1), M_inv_vec), S_shifts)
    del T1, S_vec, M_inv_vec, S_shifts
    B0 = fp_matmul(Mh, fp_matmul(ST0S, Minvh))
    del ST0S
    B1 = fp_matmul(Mh, fp_matmul(ST1S, Minvh))
    del ST1S, Minvh

    # Normalize so th0 ≈ 1.0 and enforce exact bit-for-bit D-symmetry B_a^T = D B_a D
    B0f = fp_to_f64(B0)
    B1f = fp_to_f64(B1)
    X = np.eye(chi)
    for _ in range(25):
        X = B0f @ X @ B0f.T + B1f @ X @ B1f.T
        th0_f = float(np.linalg.norm(X))
        X /= th0_f
    sc_l = fp_from_f64(np.array(1.0 / math.sqrt(th0_f)), 4)

    def sym_scale_B(Bin):
        D_mat = D_sgn[:, None] * D_sgn[None, :]
        Bs = fp_scale_pow2(norm_f64(Bin + Bin.transpose(0, 2, 1) * D_mat[None, :, :]), -1)
        acc = np.zeros((L + 4, chi, chi), dtype=np.float64)
        for i in range(L):
            for j in range(4):
                if sc_l[j] != 0.0:
                    acc[i + j] += Bs[i] * sc_l[j]
        norm_f64(acc)
        for idx in range(TOP):
            acc[TOP] += acc[idx] * (BASE_F ** (TOP - idx))
        out = norm_f64(acc[TOP : TOP + L].copy())
        if chi > 384:
            # Safe L-shape sparsity on B_a (W=20, TOP=0): |c_384|^6*2^-160 < 1e-174, |c_256|^6*2^-200 < 1e-173, |c_128|^6*2^-280 < 1e-176
            apply_lshape_cuts(out, {8: 384, 9: 384, 10: 256, 11: 256, 12: 256, 13: 256, 14: 128, 15: 128})
        elif chi > 256:
            apply_lshape_cuts(out, {7: 256, 8: 256, 9: 256, 10: 128, 11: 128, 12: 128, 13: 128})
        iu = np.triu_indices(chi, 1)
        out[:, iu[1], iu[0]] = out[:, iu[0], iu[1]] * (D_sgn[iu[0]] * D_sgn[iu[1]])[None, :]
        return out

    B0 = sym_scale_B(B0)
    B1 = sym_scale_B(B1)
    B0f = fp_to_f64(B0)
    B1f = fp_to_f64(B1)

    # Analytical CTMRG eigenvectors + low-RAM sequential R0 -> R1 -> R2 Chebyshev power iterations
    diag_absC = np.stack([absC[:, i, i] for i in range(chi)], axis=1)
    del absC
    FF = fp_matmul(Mh, fp_diag_mul_left(diag_absC, Mh))
    del Mh, diag_absC
    FF = fp_scale_pow2(norm_f64(FF + FF.transpose(0, 2, 1)), -1)
    FF2 = fp_matmul(FF, FF)
    R0 = fp_matmul(FF2, FF)

    def norm_p2(X_in):
        return fp_scale_pow2(X_in, -int(math.floor(math.log2(float(np.linalg.norm(fp_to_f64(X_in)))))))

    cen_ch, hw_ch = 0.04925, 0.04925
    cheb_shifts = [cen_ch + hw_ch * math.cos((2 * k + 1) * math.pi / 16.0) for k in range(8)]
    cheb_order = [cheb_shifts[i] for i in (0, 4, 2, 6, 1, 5, 3, 7)]

    def sub_shift(Y_in, X_in, m_int):
        if m_int == 0:
            return Y_in
        return norm_f64(Y_in - fp_scale_pow2(norm_f64(X_in * float(m_int)), -10))

    # --- R0 sequentially ---
    R0 = norm_p2(R0)
    th0_est = 1.0
    for L_it, n0 in ((min(L, 10), 7), (min(L, 13), 7), (L, 14)):
        B0s, B1s = B0[:L_it], B1[:L_it]
        B0sT, B1sT = B0s.transpose(0, 2, 1), B1s.transpose(0, 2, 1)
        R0s = R0[:L_it].copy()
        del R0
        for it in range(n0):
            Y0 = fp_matmul(fp_matmul(B0s, R0s, out_L=L_it), B0sT, out_L=L_it)
            Y0 += fp_matmul(fp_matmul(B1s, R0s, out_L=L_it), B1sT, out_L=L_it)
            norm_f64(Y0)
            Y0 = fp_scale_pow2(norm_f64(Y0 + Y0.transpose(0, 2, 1)), -1)
            m0 = int(round(cheb_order[it % 8] * th0_est * 1024.0))
            R0s = norm_p2(sub_shift(Y0, R0s, m0))
            del Y0
        R0 = fp_pad_L(R0s, L)
        del R0s
    iu = np.triu_indices(chi, 1)
    R0[:, iu[1], iu[0]] = R0[:, iu[0], iu[1]]
    gc.collect()

    # --- R1 sequentially ---
    R1s = [
        fp_matmul(fp_matmul(FF, B0.transpose(0, 2, 1)), FF2),
        fp_matmul(fp_matmul(FF, B1.transpose(0, 2, 1)), FF2),
    ]
    del FF2
    sh1 = -int(math.floor(math.log2(float(np.linalg.norm(fp_to_f64(R1s[0]))))))
    R1s = [fp_scale_pow2(R1s[0], sh1), fp_scale_pow2(R1s[1], sh1)]
    R1f0, R1f1 = fp_to_f64(R1s[0]), fp_to_f64(R1s[1])
    Z0f = (R1f0 + R1f1) @ B0f.T + R1f0 @ B1f.T
    Z1f = R1f0 @ B0f.T
    th1_est = float(np.linalg.norm(B0f @ (Z0f + Z1f) + B1f @ Z0f) / np.linalg.norm(R1f0))
    th2_est = th1_est * th1_est / th0_est
    del R1f0, R1f1, Z0f, Z1f
    for L_it, n1 in ((min(L, 10), 7), (min(L, 13), 7), (L, 14)):
        B0s, B1s = B0[:L_it], B1[:L_it]
        B0sT, B1sT = B0s.transpose(0, 2, 1), B1s.transpose(0, 2, 1)
        R1s = [R1s[0][:L_it].copy(), R1s[1][:L_it].copy()]
        for it in range(n1):
            Z0 = fp_matmul(norm_f64(R1s[0] + R1s[1]), B0sT, out_L=L_it)
            Z0 += fp_matmul(R1s[0], B1sT, out_L=L_it)
            norm_f64(Z0)
            Z1 = fp_matmul(R1s[0], B0sT, out_L=L_it)
            Y0 = fp_matmul(B0s, norm_f64(Z0 + Z1), out_L=L_it)
            del Z1
            Y0 += fp_matmul(B1s, Z0, out_L=L_it)
            norm_f64(Y0)
            Y1 = fp_matmul(B0s, Z0, out_L=L_it)
            del Z0
            m1 = int(round(cheb_order[it % 8] * th1_est * 1024.0))
            Y0 = sub_shift(Y0, R1s[0], m1)
            Y1 = sub_shift(Y1, R1s[1], m1)
            sh = -int(math.floor(math.log2(float(np.linalg.norm(fp_to_f64(Y0))))))
            R1s = [fp_scale_pow2(Y0, sh), fp_scale_pow2(Y1, sh)]
            del Y0, Y1
        R1s = [fp_pad_L(R1s[0], L), fp_pad_L(R1s[1], L)]
    R1 = np.stack(R1s)
    del R1s
    gc.collect()

    # --- R2 sequentially (exploiting Phi-symmetry R2[0,1] == R2[1,0].T -> only 3 arrays alive!) ---
    L_0 = fp_matmul(FF, fp_matmul(B0.transpose(0, 2, 1), FF))
    R2_00 = fp_matmul(L_0, fp_matmul(B0, FF))
    del L_0
    L_1 = fp_matmul(FF, fp_matmul(B1.transpose(0, 2, 1), FF))
    R2_10 = fp_matmul(L_1, fp_matmul(B0, FF))
    R2_11 = fp_matmul(L_1, fp_matmul(B1, FF))
    del L_1, FF
    gc.collect()
    sh2 = -int(math.floor(math.log2(float(np.linalg.norm(fp_to_f64(R2_00))))))
    R2_00 = fp_scale_pow2(R2_00, sh2)
    R2_10 = fp_scale_pow2(R2_10, sh2)
    R2_11 = fp_scale_pow2(R2_11, sh2)
    for L_it, n2 in ((min(L, 10), 7), (min(L, 13), 8), (L, 16)):
        B0s, B1s = B0[:L_it], B1[:L_it]
        B0sT, B1sT = B0s.transpose(0, 2, 1), B1s.transpose(0, 2, 1)
        R2_00 = R2_00[:L_it].copy()
        R2_10 = R2_10[:L_it].copy()
        R2_11 = R2_11[:L_it].copy()
        gc.collect()
        for it in range(n2):
            P01 = norm_f64(R2_00 + R2_10)
            P10 = P01.transpose(0, 2, 1)
            P00 = norm_f64(2 * R2_00 + R2_10 + R2_10.transpose(0, 2, 1) + R2_11)
            Q00 = fp_matmul(norm_f64(P00 + P01), B0sT, out_L=L_it)
            del P01
            Q00 += fp_matmul(P00, B1sT, out_L=L_it)
            norm_f64(Q00)
            Q01 = fp_matmul(P00, B0sT, out_L=L_it)
            del P00
            Q10 = fp_matmul(norm_f64(P10 + R2_00), B0sT, out_L=L_it)
            Q10 += fp_matmul(P10, B1sT, out_L=L_it)
            del P10
            norm_f64(Q10)
            Y00 = fp_matmul(B0s, norm_f64(Q00 + Q10), out_L=L_it)
            del Q10
            Y00 += fp_matmul(B1s, Q00, out_L=L_it)
            norm_f64(Y00)
            Y00 = fp_scale_pow2(norm_f64(Y00 + Y00.transpose(0, 2, 1)), -1)
            Y10 = fp_matmul(B0s, Q00, out_L=L_it)
            del Q00
            Y11 = fp_matmul(B0s, Q01, out_L=L_it)
            del Q01
            Y11 = fp_scale_pow2(norm_f64(Y11 + Y11.transpose(0, 2, 1)), -1)
            m2 = int(round(cheb_order[it % 8] * th2_est * 1024.0))
            Y00 = sub_shift(Y00, R2_00, m2)
            Y10 = sub_shift(Y10, R2_10, m2)
            Y11 = sub_shift(Y11, R2_11, m2)
            del R2_00, R2_10, R2_11
            sh = -int(math.floor(math.log2(float(np.linalg.norm(fp_to_f64(Y00))))))
            R2_00 = fp_scale_pow2(Y00, sh); del Y00
            R2_10 = fp_scale_pow2(Y10, sh); del Y10
            R2_11 = fp_scale_pow2(Y11, sh); del Y11
        R2_00 = fp_pad_L(R2_00, L)
        R2_10 = fp_pad_L(R2_10, L)
        R2_11 = fp_pad_L(R2_11, L)
        gc.collect()

    R2_00[:, iu[1], iu[0]] = R2_00[:, iu[0], iu[1]]
    R2_11[:, iu[1], iu[0]] = R2_11[:, iu[0], iu[1]]
    R2 = np.empty((2, 2, L, chi, chi), dtype=np.float64)
    R2[0, 0] = R2_00; del R2_00
    R2[1, 0] = R2_10
    R2[0, 1] = R2_10.transpose(0, 2, 1); del R2_10
    R2[1, 1] = R2_11; del R2_11
    gc.collect()
    return D_sgn, B0, B1, R0, R1, R2


# ==============================================================================
# 4. 100% Zero-Float-Trust Certification Engine
# ==============================================================================
def exact_sqrt_upper(f):
    if f == 0:
        return Fraction(0)
    assert f > 0
    S = 1 << 100
    n = (f.numerator * S * S + f.denominator - 1) // f.denominator
    rt = math.isqrt(n)
    if rt * rt < n:
        rt += 1
    return Fraction(rt, S)


def exact_ip_full_int(A_full, B_full, D_sgn=None, transpose_B=False):
    assert A_full.dtype == np.int64 and B_full.dtype == np.int64
    assert int(np.max(np.abs(A_full))) <= HALF_B and int(np.max(np.abs(B_full))) <= HALF_B
    La, m, n = A_full.shape
    Lb = B_full.shape[0]
    B_use = B_full.transpose(0, 2, 1) if transpose_B else B_full
    assert n * (HALF_B * HALF_B) < (1 << 52)
    D_mat = (D_sgn[:, None] * D_sgn[None, :]) if D_sgn is not None else None
    a_nz = [bool(np.any(A_full[k] != 0)) for k in range(La)]
    b_nz = [bool(np.any(B_use[k] != 0)) for k in range(Lb)]
    total = 0
    for k1 in range(La):
        if not a_nz[k1]:
            continue
        a1 = A_full[k1].astype(np.float64)
        if D_mat is not None:
            a1 *= D_mat
        for k2 in range(Lb):
            if not b_nz[k2]:
                continue
            b2 = B_use[k2].astype(np.float64)
            s = sum(int(x) for x in np.sum(a1 * b2, axis=1).astype(np.int64))
            if s != 0:
                total += s << (W * ((La - 1 - k1) + (Lb - 1 - k2)))
    return total


def exact_frob_norm_upper(A_int_full, scale_bits):
    sq = exact_ip_full_int(A_int_full, A_int_full, D_sgn=None, transpose_B=False)
    rt = math.isqrt(sq)
    if rt * rt < sq:
        rt += 1
    return Fraction(rt, 1 << scale_bits)


def certify_mat_norm2_higham(M_f64, eps_round_F, tau_guess):
    """Rigorous proof via Higham (2002) Thm 3.13 & Thm 10.3 that ||M_exact||_2 <= tau_cert."""
    m, n = M_f64.shape
    u = 2.0 ** -53
    G = M_f64.T @ M_f64
    G_sym = 0.5 * (G + G.T)
    nM = float(np.linalg.norm(M_f64, "fro")) * (1.0 + 1e-7)
    gamma_m = (m * u) / (1.0 - m * u)
    err_G = (gamma_m + 2.0 * u) * (nM ** 2)
    tau = float(tau_guess)
    M_fl = (tau * tau) * np.eye(n) - G_sym
    L_c = np.linalg.cholesky(M_fl)
    assert np.all(np.isfinite(M_f64)) and np.all(np.isfinite(L_c)) and np.all(np.diag(L_c) > 0.0)
    nL2 = float(np.dot(L_c.ravel(), L_c.ravel())) * (1.0 + 1e-7)
    gamma_n1 = ((n + 1) * u) / (1.0 - (n + 1) * u)
    err_c = gamma_n1 * nL2 + 2.0 * u * (tau * tau * math.sqrt(n) + nM ** 2)
    sig_hi = math.sqrt(tau * tau + err_G + err_c) * (1.0 + 1e-12)
    return Fraction.from_float(sig_hi) + eps_round_F


def rat_inv(A):
    m = len(A)
    aug = [row[:] + [Fraction(1 if i == j else 0) for j in range(m)] for i, row in enumerate(A)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(aug[r][col]))
        assert aug[piv][col] != 0
        aug[col], aug[piv] = aug[piv], aug[col]
        p = aug[col][col]
        aug[col] = [x / p for x in aug[col]]
        for r in range(m):
            if r == col:
                continue
            f = aug[r][col]
            if f != 0:
                aug[r] = [aug[r][c] - f * aug[col][c] for c in range(2 * m)]
    inv = [row[m:] for row in aug]
    for i in range(m):
        for j in range(m):
            assert sum(inv[i][k] * A[k][j] for k in range(m)) == (Fraction(1) if i == j else Fraction(0))
    return inv


def rat_mm(A, B):
    m, p, n = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(p)) for j in range(n)] for i in range(m)]


def rat_norm2_higham(A_rat):
    m, n = len(A_rat), len(A_rat[0])
    M_f = np.array([[float(x) for x in row] for row in A_rat], dtype=np.float64)
    err_sq = sum((A_rat[i][j] - Fraction.from_float(float(M_f[i, j]))) ** 2 for i in range(m) for j in range(n))
    eps_r = exact_sqrt_upper(err_sq)
    sv = float(np.linalg.norm(M_f, 2))
    if sv == 0.0:
        return eps_r
    return certify_mat_norm2_higham(M_f, eps_r, sv * 1.001 + 1e-12)


def certify_spectral_gap_and_resolvent(B0, B1, L):
    """Exact 4-block Schur-complement + Rouche certification of E0, E1, E2 spectral gaps & resolvents."""
    chi = B0.shape[1]
    bits_f = W * (L - 1 - TOP)

    # Exact rational b0, b1 and exact outward ||u0||_2, ||u1||_2
    b0 = Fraction(limbs_to_int(B0[:, 0, 0]), 1 << bits_f)
    b1 = Fraction(limbs_to_int(B1[:, 0, 0]), 1 << bits_f)
    u0_sq = sum(limbs_to_int(B0[:, 0, j]) ** 2 for j in range(1, chi))
    u1_sq = sum(limbs_to_int(B1[:, 0, j]) ** 2 for j in range(1, chi))
    u0 = Fraction(math.isqrt(u0_sq) + 1, 1 << bits_f)
    u1 = Fraction(math.isqrt(u1_sq) + 1, 1 << bits_f)

    # Certified ||C_a||_2 <= c_a via Higham Thm 10.3 on B_a[1:, 1:]
    def cert_Ca(B_a):
        Ca_limbs = B_a[:, 1:, 1:]
        Ca_f = fp_to_f64(Ca_limbs)
        # Exact rounding bound of fp_to_f64(Ca_limbs): sum of L exact power-of-2 scaled ints
        u = 2.0 ** -53
        gamma_L = (L * u) / (1.0 - L * u)
        sum_nrms = 0.0
        for k in range(L):
            w = BASE_F ** (TOP - k)
            if w > 0.0:
                sum_nrms += float(np.linalg.norm(Ca_limbs[k], "fro")) * (1.0 + 1e-7) * w
        eps_r = Fraction.from_float(gamma_L * sum_nrms * 1.01 + 1e-15)
        sv = float(np.linalg.norm(Ca_f, 2))
        return certify_mat_norm2_higham(Ca_f, eps_r, sv * 1.005 + 1e-6)

    c0 = cert_Ca(B0)
    c1 = cert_Ca(B1)

    K0 = [[Fraction(1), Fraction(1)], [Fraction(1), Fraction(0)]]
    K1 = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(0)]]
    Ks = [K0, K1]
    Wm = [[rat_mm(Ks[a], Ks[b]) for b in (0, 1)] for a in (0, 1)]

    def rat_kron(A, B):
        ma, na = len(A), len(A[0])
        mb, nb = len(B), len(B[0])
        return [[A[i // mb][j // nb] * B[i % mb][j % nb] for j in range(na * nb)] for i in range(ma * mb)]

    def rat_add(A, B):
        return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]

    M2 = [[rat_add(rat_kron(Wm[a][0], Wm[c][0]), rat_kron(Wm[a][1], Wm[c][1])) for c in (0, 1)] for a in (0, 1)]
    M_list = [
        [[[[Fraction(1)]], [[Fraction(0)]]], [[[Fraction(0)]], [[Fraction(1)]]]],
        Wm,
        M2,
    ]
    bs_ex = [b0, b1]
    bs = [abs(b0), abs(b1)]
    us = [u0, u1]
    cs = [c0, c1]

    out = []
    for j in (0, 1, 2):
        Mj = M_list[j]
        mj = len(Mj[0][0])
        w_ac = [[rat_norm2_higham(Mj[a][c]) for c in (0, 1)] for a in (0, 1)]

        p01 = sum(w_ac[a][c] * bs[a] * us[c] for a in (0, 1) for c in (0, 1))
        p10 = sum(w_ac[a][c] * us[a] * bs[c] for a in (0, 1) for c in (0, 1))
        p11 = sum(w_ac[a][c] * us[a] * us[c] for a in (0, 1) for c in (0, 1))
        e01 = exact_sqrt_upper(p01 * p01 + p10 * p10 + p11 * p11)
        e10 = e01

        n01_01 = sum(w_ac[a][c] * bs[a] * cs[c] for a in (0, 1) for c in (0, 1))
        n01_10 = p11
        n01_11 = sum(w_ac[a][c] * us[a] * cs[c] for a in (0, 1) for c in (0, 1))
        n10_10 = sum(w_ac[a][c] * cs[a] * bs[c] for a in (0, 1) for c in (0, 1))
        n10_11 = sum(w_ac[a][c] * cs[a] * us[c] for a in (0, 1) for c in (0, 1))
        n11_11 = sum(w_ac[a][c] * cs[a] * cs[c] for a in (0, 1) for c in (0, 1))
        N11_rat = [
            [n01_01, n01_10, n01_11],
            [n01_10, n10_10, n10_11],
            [n01_11, n10_11, n11_11],
        ]
        e11 = rat_norm2_higham(N11_rat)

        if mj == 1:
            mu1 = b0 * b0 + b1 * b1
            r_nrm = e01
            c_nrm = e10
            alpha = e11
            kappa_S = Fraction(1)
        else:
            E00_rat = [
                [sum(bs_ex[a] * bs_ex[c] * Mj[a][c][r][col] for a in (0, 1) for c in (0, 1)) for col in range(mj)]
                for r in range(mj)
            ]
            E00_f = np.array([[float(x) for x in row] for row in E00_rat], dtype=np.float64)
            ev00, S00 = np.linalg.eig(E00_f)
            idx0 = np.argsort(-np.abs(ev00))
            S00 = np.real(S00[:, idx0])
            S00 /= np.linalg.norm(S00, axis=0, keepdims=True)
            S_rat = [[Fraction.from_float(float(x)) for x in row] for row in S00]
            S_inv_rat = rat_inv(S_rat)
            s_hi = rat_norm2_higham(S_rat)
            si_hi = rat_norm2_higham(S_inv_rat)
            kappa_S = max(s_hi, Fraction(1)) * max(si_hi, Fraction(1))

            D00 = rat_mm(rat_mm(S_inv_rat, E00_rat), S_rat)
            mu1 = D00[0][0]
            leak_r = exact_sqrt_upper(sum(D00[0][col] ** 2 for col in range(1, mj)))
            leak_c = exact_sqrt_upper(sum(D00[r][0] ** 2 for r in range(1, mj)))
            D_sub = [[D00[r][col] for col in range(1, mj)] for r in range(1, mj)]
            dsub_nrm = rat_norm2_higham(D_sub)

            vL = [S_inv_rat[0]]
            vR = [[S_rat[r][0]] for r in range(mj)]
            SL_sub = S_inv_rat[1:]
            SR_sub = [[S_rat[r][col] for col in range(1, mj)] for r in range(mj)]

            def couple_nrm(w_m):
                q01 = sum(w_m[a][c] * bs[a] * us[c] for a in (0, 1) for c in (0, 1))
                q10 = sum(w_m[a][c] * us[a] * bs[c] for a in (0, 1) for c in (0, 1))
                q11 = sum(w_m[a][c] * us[a] * us[c] for a in (0, 1) for c in (0, 1))
                return exact_sqrt_upper(q01 * q01 + q10 * q10 + q11 * q11)

            w_r0 = [[rat_norm2_higham(rat_mm(vL, Mj[a][c])) for c in (0, 1)] for a in (0, 1)]
            w_c0 = [[rat_norm2_higham(rat_mm(Mj[a][c], vR)) for c in (0, 1)] for a in (0, 1)]
            w_b01 = [[rat_norm2_higham(rat_mm(SL_sub, Mj[a][c])) for c in (0, 1)] for a in (0, 1)]
            w_b10 = [[rat_norm2_higham(rat_mm(Mj[a][c], SR_sub)) for c in (0, 1)] for a in (0, 1)]
            r01 = couple_nrm(w_r0)
            c10 = couple_nrm(w_c0)
            b01 = couple_nrm(w_b01)
            b10 = couple_nrm(w_b10)
            r_nrm = exact_sqrt_upper(leak_r * leak_r + r01 * r01)
            c_nrm = exact_sqrt_upper(leak_c * leak_c + c10 * c10)
            alpha = rat_norm2_higham([[dsub_nrm, b01], [b10, e11]])

        rho_j = Fraction(1, 2) * mu1
        assert rho_j > alpha
        delta_j = (r_nrm * c_nrm) / (rho_j - alpha)
        assert delta_j < mu1 - rho_j
        th_lo_coarse = mu1 - delta_j
        gap_eff = th_lo_coarse - alpha
        wR_hi = c_nrm / gap_eff
        wL_hi = r_nrm / gap_eff
        prod_w = wR_hi * wL_hi
        assert prod_w < Fraction(1, 2)
        c_res_R = kappa_S * exact_sqrt_upper(1 + wL_hi * wL_hi) / (gap_eff * (1 - prod_w))
        c_res_L = kappa_S * exact_sqrt_upper(1 + wR_hi * wR_hi) / (gap_eff * (1 - prod_w))
        # Oblique projection ||I - r l^T||_2 = ||r|| ||l|| / |l^T r| in transformed norm, * kappa_S
        q_proj = kappa_S * exact_sqrt_upper(1 + wR_hi * wR_hi) * exact_sqrt_upper(1 + wL_hi * wL_hi) / (1 - prod_w)
        out.append((mu1, rho_j, delta_j, c_res_R, c_res_L, q_proj))
    return out


def apply_Ak_int(v, k):
    N = 1 << k
    out = [0] * N
    for s0 in (0, 1):
        cur0 = v[:] if s0 == 0 else [0] * N
        cur1 = v[:] if s0 == 1 else [0] * N
        for r in range(k):
            bit = 1 << (k - 1 - r)
            nxt0 = [0] * N
            nxt1 = [0] * N
            step = bit << 1
            for base in range(0, N, step):
                for off in range(bit):
                    idx0 = base + off
                    idx1 = idx0 + bit
                    c0_0, c1_0 = cur0[idx0], cur1[idx0]
                    c0_1, c1_1 = cur0[idx1], cur1[idx1]
                    nxt0[idx0] = 2 * c0_0 + c1_0 + c0_1 + c1_1
                    nxt1[idx0] = c0_0 + c1_0
                    nxt0[idx1] = c0_0 + c0_1
                    nxt1[idx1] = c0_0
            cur0, cur1 = nxt0, nxt1
        res_s = cur0 if s0 == 0 else cur1
        for x in range(N):
            out[x] += res_s[x]
    perm_out = [0] * N
    for x in range(N):
        bits = [(x >> (k - 1 - r)) & 1 for r in range(k)]
        rbits = [bits[0]] + bits[1:][::-1]
        y = 0
        for b in rbits:
            y = (y << 1) | b
        perm_out[x] = out[y]
    return perm_out


def certify_2lift_gap_A10():
    """Certify rho(A_10) <= r_max (exact int Collatz-Wielandt) and |lam_i(A_10)| <= 0.25*rho(A_10)
    for all i >= 2 via Higham Thm 10.3 Cholesky + Weyl singular-value interlacing."""
    k = 10
    N = 1 << k
    K0 = np.array([[1, 1], [1, 0]], dtype=np.int64)
    K1 = np.array([[1, 0], [0, 0]], dtype=np.int64)
    Ks = [K0, K1]
    Wm = np.array([[Ks[a] @ Ks[b] for b in (0, 1)] for a in (0, 1)], dtype=np.int64)
    T_int = np.zeros((N, N), dtype=np.int64)
    for s0 in (0, 1):
        cur = np.zeros((2, 1, 1), dtype=np.int64)
        cur[s0, 0, 0] = 1
        for r in range(k):
            nxt = np.einsum("iAB,abij->jAaBb", cur, Wm)
            m = 1 << (r + 1)
            cur = nxt.reshape(2, m, m)
        T_int += cur[s0]
    perm = np.zeros(N, dtype=int)
    for x in range(N):
        bits = [(x >> (k - 1 - r)) & 1 for r in range(k)]
        rbits = [bits[0]] + bits[1:][::-1]
        y = 0
        for b in rbits:
            y = (y << 1) | b
        perm[x] = y
    A_int = T_int[perm, :]
    assert np.array_equal(A_int, A_int.T) and int(A_int.min()) >= 1 and int(A_int.max()) < (1 << 50)
    A = A_int.astype(np.float64)

    v_f = np.ones(N) / math.sqrt(N)
    for _ in range(40):
        v_f = A @ v_f
        lam_f = float(np.linalg.norm(v_f))
        v_f /= lam_f
    S_int = 10 ** 22
    v_int = [max(1, int(round(float(x) * S_int))) for x in v_f]
    for _ in range(2):
        u_int = apply_Ak_int(v_int, k)
        mx = max(u_int)
        v_int = [max(1, (x * S_int) // mx) for x in u_int]
    u_int = apply_Ak_int(v_int, k)
    r_min = min(Fraction(u_int[i], v_int[i]) for i in range(N))
    r_max = max(Fraction(u_int[i], v_int[i]) for i in range(N))

    u_hat = v_f / float(np.linalg.norm(v_f))
    assert float(np.dot(u_hat, u_hat)) <= 1.0001
    B = A - lam_f * np.outer(u_hat, u_hat)
    tau = 0.24 * float(r_min)
    G = 0.5 * (B @ B + (B @ B).T)
    u_m = 2.0 ** -53
    normA_F = float(np.linalg.norm(A, "fro")) * (1.0 + 1e-7)
    normB_F = float(np.linalg.norm(B, "fro")) * (1.0 + 1e-7)
    err_B_F = 4.0 * u_m * (normA_F + lam_f * 1.0001)
    gamma_N = (N * u_m) / (1.0 - N * u_m)
    err_G_F = gamma_N * (normB_F ** 2) + (2.0 * normB_F + err_B_F) * err_B_F + 2.0 * u_m * (normB_F ** 2)
    M_fl = (tau * tau) * np.eye(N) - G
    L_chol = np.linalg.cholesky(M_fl)
    assert np.all(np.isfinite(L_chol)) and np.all(np.diag(L_chol) > 0.0)
    normL_sq = float(np.dot(L_chol.ravel(), L_chol.ravel())) * (1.0 + 1e-7)
    gamma_N1 = ((N + 1) * u_m) / (1.0 - (N + 1) * u_m)
    err_chol = gamma_N1 * normL_sq + 2.0 * u_m * (tau * tau * math.sqrt(N) + normB_F ** 2)
    tau_cert = math.sqrt(tau * tau + err_G_F + err_chol) * (1.0 + 1e-12)
    assert tau_cert < 0.25 * float(r_min)
    return r_min, r_max, Fraction(1, 4)


def exact_ln_bounds(r, n_terms=135):
    """Zero-libm exact rational enclosure (lo, hi) of ln(r) to < 10^-190 width."""
    assert r > 0

    def artanh_bounds(x, N_t):
        BITS = 660
        S = 1 << BITS
        x2 = x * x
        x2_lo = (x2.numerator << BITS) // x2.denominator
        x2_hi = x2_lo + 1
        ax = abs(x)
        t_lo = (ax.numerator << BITS) // ax.denominator
        t_hi = t_lo + 1
        s_lo = 0
        s_hi = 0
        for j in range(N_t):
            d = 2 * j + 1
            s_lo += t_lo // d
            s_hi += (t_hi + d - 1) // d
            t_lo = (t_lo * x2_lo) >> BITS
            t_hi = ((t_hi * x2_hi) >> BITS) + 1
        rem_hi = Fraction(t_hi, S) / ((2 * N_t + 1) * (1 - x2))
        lo_f = Fraction(s_lo, S)
        hi_f = Fraction(s_hi, S) + rem_hi
        return (-hi_f, -lo_f) if x < 0 else (lo_f, hi_f)

    ln2_lo, ln2_hi = artanh_bounds(Fraction(1, 3), 205)
    ln2_lo *= 2
    ln2_hi *= 2

    e = r.numerator.bit_length() - r.denominator.bit_length()
    m = r * Fraction(1, 1 << e) if e >= 0 else r * (1 << (-e))
    while m > Fraction(3, 2):
        m /= 2
        e += 1
    while m < Fraction(3, 4):
        m *= 2
        e -= 1
    x = (m - 1) / (m + 1)
    assert abs(x) <= Fraction(1, 5)
    am_lo, am_hi = artanh_bounds(x, n_terms)
    lo = 2 * am_lo + (e * ln2_lo if e >= 0 else e * ln2_hi)
    hi = 2 * am_hi + (e * ln2_hi if e >= 0 else e * ln2_lo)
    return lo, hi


def certify_entropy(D_sgn, B0, B1, R0, R1, R2, L=16):
    chi = B0.shape[1]
    bits_f = W * (L - 1 - TOP)
    eps_lsb = Fraction(1, 1 << bits_f)

    # 1. Exact D-symmetry, R0/R2 transpose symmetries, limb integrality, and range checks
    assert D_sgn[0] == 1.0 and np.all((D_sgn == 1.0) | (D_sgn == -1.0))
    D_mat = D_sgn[:, None] * D_sgn[None, :]
    assert np.array_equal(B0, B0.transpose(0, 2, 1) * D_mat[None, :, :])
    assert np.array_equal(B1, B1.transpose(0, 2, 1) * D_mat[None, :, :])
    assert np.array_equal(R0, R0.transpose(0, 2, 1))
    assert np.array_equal(R2[0, 0], R2[0, 0].transpose(0, 2, 1))
    assert np.array_equal(R2[1, 1], R2[1, 1].transpose(0, 2, 1))
    assert np.array_equal(R2[0, 1], R2[1, 0].transpose(0, 2, 1))
    for M in (B0, B1, R0, R1[0], R1[1], R2[0, 0], R2[0, 1], R2[1, 0], R2[1, 1]):
        assert np.all(M == np.floor(M)) and float(np.max(np.abs(M))) <= HALF_B

    # 2. Exact 4-block Schur-complement spectral gaps & deflated resolvents
    schur = certify_spectral_gap_and_resolvent(B0, B1, L)

    # Exact Frobenius norm upper bounds for truncation error accounting
    nB0 = exact_frob_norm_upper(B0.astype(np.int64), bits_f)
    nB1 = exact_frob_norm_upper(B1.astype(np.int64), bits_f)
    nR0 = exact_frob_norm_upper(R0.astype(np.int64), bits_f)
    nR1 = exact_frob_norm_upper(R1[0].astype(np.int64), bits_f) + exact_frob_norm_upper(R1[1].astype(np.int64), bits_f)
    nR2 = sum(exact_frob_norm_upper(R2[a, b].astype(np.int64), bits_f) for a in (0, 1) for b in (0, 1))

    def trunc_full(X_full):
        if TOP == 0:
            return norm_int64(X_full[:L].copy()).astype(np.float64)
        Xf = X_full[: TOP + L].copy()
        for idx in range(TOP):
            assert int(np.max(np.abs(Xf[idx]))) * (BASE ** (TOP - idx)) < (1 << 60)
            Xf[TOP] += Xf[idx] * (BASE ** (TOP - idx))
        return norm_int64(Xf[TOP : TOP + L].copy()).astype(np.float64)

    # 3. Exact 180-digit biorthogonal Rayleigh quotients & rigorous residual norms
    r0_00 = Fraction(limbs_to_int(R0[:, 0, 0]), 1 << bits_f)
    r1_00 = Fraction(limbs_to_int(R1[0][:, 0, 0]), 1 << bits_f)
    # --- E0 ---
    M0_0 = fp_matmul_exact_full(B0, R0)
    M0_1 = fp_matmul_exact_full(B1, R0)
    num0 = exact_ip_full_int(M0_0, M0_0, D_sgn, True) + exact_ip_full_int(M0_1, M0_1, D_sgn, True)
    den0_raw = exact_ip_full_int(R0.astype(np.int64), R0.astype(np.int64), D_sgn, False)
    assert den0_raw > 0
    th0_hat = Fraction(num0, den0_raw << (2 * bits_f))
    den0_val = Fraction(den0_raw, 1 << (2 * bits_f))

    Y0 = norm_int64(
        fp_matmul(trunc_full(M0_0), B0.transpose(0, 2, 1), exact_int_acc=True).astype(np.int64)
        + fp_matmul(trunc_full(M0_1), B1.transpose(0, 2, 1), exact_int_acc=True).astype(np.int64)
    )
    del M0_0, M0_1
    th0_l = int_to_limbs((th0_hat.numerator << bits_f) // th0_hat.denominator, L)
    # Exact truncation bound: trunc_full drops < 0.51*eps_lsb/entry -> Frobenius < chi*eps_lsb;
    # fp_matmul(hi=L+TOP+2) drops < 0.51*eps_lsb/entry; fp_scalar_mul_exact_int drops < 0.51*eps_lsb/entry
    eR0 = (
        exact_frob_norm_upper(
            norm_int64(Y0 - fp_scalar_mul_exact_int(th0_l, R0, L)),
            bits_f,
        )
        + chi * eps_lsb * (nB0 + nB1 + 4)
        + eps_lsb * nR0
    )
    del Y0
    eL0 = eR0  # exact since L0 = D R0 D and E0^T(L0) = D E0(R0) D

    del R0; gc.collect()
    # --- E1 ---
    Z1_0 = fp_matmul_exact_full(R1[0], B0.transpose(0, 2, 1))
    Z1_1 = fp_matmul_exact_full(R1[1], B0.transpose(0, 2, 1))
    Z1_b = fp_matmul_exact_full(R1[0], B1.transpose(0, 2, 1))
    Z0_full = norm_int64(Z1_0 + Z1_1 + Z1_b)
    del Z1_1, Z1_b
    num1 = exact_ip_full_int(Z0_full, Z0_full, D_sgn, True) + exact_ip_full_int(Z1_0, Z1_0, D_sgn, True)
    den1_raw = exact_ip_full_int(R1[0].astype(np.int64), R1[0].astype(np.int64), D_sgn, True) + exact_ip_full_int(
        R1[1].astype(np.int64), R1[1].astype(np.int64), D_sgn, True
    )
    assert den1_raw > 0
    th1_hat = Fraction(num1, den1_raw << (2 * bits_f))
    den1_val = Fraction(den1_raw, 1 << (2 * bits_f))

    Z0_L = trunc_full(Z0_full)
    Z1_L = trunc_full(Z1_0)
    del Z0_full, Z1_0
    Y1_0 = norm_int64(
        fp_matmul(B0, Z0_L, exact_int_acc=True).astype(np.int64)
        + fp_matmul(B0, Z1_L, exact_int_acc=True).astype(np.int64)
        + fp_matmul(B1, Z0_L, exact_int_acc=True).astype(np.int64)
    )
    Y1_1 = fp_matmul(B0, Z0_L, exact_int_acc=True).astype(np.int64)
    del Z0_L, Z1_L
    th1_l = int_to_limbs((th1_hat.numerator << bits_f) // th1_hat.denominator, L)
    eR1 = (
        exact_frob_norm_upper(
            norm_int64(Y1_0 - fp_scalar_mul_exact_int(th1_l, R1[0], L)),
            bits_f,
        )
        + exact_frob_norm_upper(
            norm_int64(Y1_1 - fp_scalar_mul_exact_int(th1_l, R1[1], L)),
            bits_f,
        )
        + chi * eps_lsb * (3 * nB0 + nB1 + 7)
        + eps_lsb * nR1
    )
    del Y1_0, Y1_1
    eL1 = eR1  # exact since L1 = D R1^T D and E1^T(L1) = D E1(R1)^T D

    del R1; gc.collect()
    # --- E2 ---
    # Stream P_int and Q_ij in-place to keep E2 peak memory minimal!
    B0T = B0.transpose(0, 2, 1)
    B1T = B1.transpose(0, 2, 1)
    Q_L = [[None, None], [None, None]]
    P00 = norm_int64(
        2 * R2[0, 0].astype(np.int64)
        + R2[0, 1].astype(np.int64)
        + R2[1, 0].astype(np.int64)
        + R2[1, 1].astype(np.int64)
    )
    den2_raw = exact_ip_full_int(P00, R2[0, 0].astype(np.int64), D_sgn, False)
    P00_f = P00.astype(np.float64)
    del P00
    Q01_f = fp_matmul_exact_full(P00_f, B0T)
    Q00_f = Q01_f.copy()
    fp_matmul_exact_full(P00_f, B1T, out_acc=Q00_f)
    del P00_f

    P01 = norm_int64(R2[0, 0].astype(np.int64) + R2[1, 0].astype(np.int64))
    den2_raw += exact_ip_full_int(P01, R2[0, 1].astype(np.int64), D_sgn, False)
    fp_matmul_exact_full(P01.astype(np.float64), B0T, out_acc=Q00_f)
    num2 = exact_ip_full_int(Q00_f, Q00_f, D_sgn, True)
    Q_L[0][0] = trunc_full(Q00_f)
    del Q00_f

    P10 = norm_int64(R2[0, 0].astype(np.int64) + R2[0, 1].astype(np.int64))
    del P01
    den2_raw += exact_ip_full_int(P10, R2[1, 0].astype(np.int64), D_sgn, False)
    den2_raw += exact_ip_full_int(R2[0, 0].astype(np.int64), R2[1, 1].astype(np.int64), D_sgn, False)
    assert den2_raw > 0
    P10_f = P10.astype(np.float64)
    del P10
    Q11_f = fp_matmul_exact_full(P10_f, B0T)
    num2 += exact_ip_full_int(Q11_f, Q11_f, D_sgn, True)
    Q_L[1][1] = trunc_full(Q11_f)
    Q10_f = Q11_f
    fp_matmul_exact_full(R2[0, 0], B0T, out_acc=Q10_f)
    fp_matmul_exact_full(P10_f, B1T, out_acc=Q10_f)
    del P10_f
    num2 += exact_ip_full_int(Q10_f, Q01_f, D_sgn, True)
    num2 += exact_ip_full_int(Q01_f, Q10_f, D_sgn, True)
    Q_L[0][1] = trunc_full(Q01_f)
    Q_L[1][0] = trunc_full(Q10_f)
    del Q01_f, Q10_f
    gc.collect()
    th2_hat = Fraction(num2, den2_raw << (2 * bits_f))
    den2_val = Fraction(den2_raw, 1 << (2 * bits_f))
    th2_l = int_to_limbs((th2_hat.numerator << bits_f) // th2_hat.denominator, L)
    eR2 = Fraction(0)
    for j in (0, 1):
        Y20 = norm_int64(
            fp_matmul(B0, Q_L[0][j], exact_int_acc=True).astype(np.int64)
            + fp_matmul(B0, Q_L[1][j], exact_int_acc=True).astype(np.int64)
            + fp_matmul(B1, Q_L[0][j], exact_int_acc=True).astype(np.int64)
        )
        Y21 = fp_matmul(B0, Q_L[0][j], exact_int_acc=True).astype(np.int64)
        eR2 += exact_frob_norm_upper(
            norm_int64(Y20 - fp_scalar_mul_exact_int(th2_l, R2[0, j], L)),
            bits_f,
        )
        eR2 += exact_frob_norm_upper(
            norm_int64(Y21 - fp_scalar_mul_exact_int(th2_l, R2[1, j], L)),
            bits_f,
        )
        del Y20, Y21
    del Q_L
    eR2 += chi * eps_lsb * (6 * nB0 + 2 * nB1 + 14) + eps_lsb * nR2
    # L2 = D (S R2) D => E2^T L2 - th2 L2 = D S (E2 R2 - th2 R2) D, and ||S||_2 <= ||S||_F = sqrt(12) < 4!
    eL2 = 4 * eR2

    # 4. Non-asymptotic quadratic eigenvalue enclosures [th_lo, th_hi] for j = 0, 1, 2
    ths_hat = [th0_hat, th1_hat, th2_hat]
    dens = [den0_val, den1_val, den2_val]
    eRs = [eR0, eR1, eR2]
    eLs = [eL0, eL1, eL2]
    th_lo = []
    th_hi = []
    U_bnds = []
    V_bnds = []
    for j in (0, 1, 2):
        mu1, rho_j, delta_j, cR, cL, q_proj = schur[j]
        Delta0 = abs(ths_hat[j] - mu1) + delta_j
        assert cR * Delta0 < Fraction(1, 2) and cL * Delta0 < Fraction(1, 2)
        Uj = (cR * q_proj * eRs[j]) / (1 - cR * Delta0)
        Vj = (cL * q_proj * eLs[j]) / (1 - cL * Delta0)
        assert dens[j] > Vj * Uj
        err_j = (Vj * eRs[j]) / (dens[j] - Vj * Uj)
        th_lo.append(ths_hat[j] - err_j)
        th_hi.append(ths_hat[j] + err_j)
        U_bnds.append(Uj)
        V_bnds.append(Vj)
        assert th_lo[j] > rho_j

    # 5. Lower Bound via Open-Strip Rayleigh Quotient (K -> infinity):
    # Verify strictly positive dominant overlap for e0 x e0 (E0) and e0 x e0 x e0 (E1)!
    # r0_00, r1_00 extracted before freeing R0, R1
    assert abs(r0_00) > U_bnds[0] and abs(r0_00) > V_bnds[0]
    assert abs(r1_00) > U_bnds[1] and abs(r1_00) > V_bnds[1]
    # Since L0[0,0] = R0[0,0] and L1[0,0,0] = R1[0,0,0] (D_0 = +1), both true projections have the SAME sign!
    # Therefore (e0^T r_j)(l_j^T e0) / (l_j^T r_j) > 0 strictly for j=0, 1!
    ln_lb_lo, _ = exact_ln_bounds(th_lo[1] / th_hi[0])
    h_lo = ln_lb_lo / 2

    # 6. Upper Bound via 2-Lift at k0 = 10 -> K = 2^6 * 10 = 640, 2m = 20 + Temple's Inequality!
    _, rmax_A10, gap_A10 = certify_2lift_gap_A10()
    K = 640
    r_pow = 64  # 2^6
    m2 = 20
    # Subleading trace error bounds eta_j = (d_j - 1) * (rho_j / th_lo[j])^K
    dims = [chi * chi, 2 * chi * chi, 4 * chi * chi]
    etas = []
    for j in (0, 1, 2):
        rho_j = schur[j][1]
        ratio_j = rho_j / th_lo[j]
        assert ratio_j < Fraction(55, 100)
        # Compute exact upper bound using coarse 1/2^10 ceiling of ratio_j to avoid huge denominators
        r_ceil = Fraction((ratio_j.numerator * 1024 + ratio_j.denominator - 1) // ratio_j.denominator, 1024)
        assert r_ceil < Fraction(55, 100)
        eta_j = (dims[j] - 1) * (r_ceil ** K)
        assert eta_j < Fraction(1, 10 ** 160)
        etas.append(eta_j)

    # Exact lower bound on mu_K = Tr(E1^K) / Tr(E0^K) >= (th1_lo / th0_hi)^K * (1 - eta1) / (1 + eta0)
    # Check 2-lift bound: Tr(A_10^20)^64 / (mu_K^lo)^20 - 1 <= (9/20)^20 -> proves lam_2(A_640) <= 0.45 * mu_K!
    # Avoid 640-th power of 160-digit Fractions by truncating th1_lo/th0_hi downward to 40 digits for this coarse check!
    S40 = 10 ** 40
    rat_mu = th_lo[1] / th_hi[0]
    rat_mu_lo40 = Fraction((rat_mu.numerator * S40) // rat_mu.denominator, S40)
    trA10_20_hi = (rmax_A10 ** m2) * (1 + 1023 * (gap_A10 ** m2))
    # Compare (trA10_20_hi)^64 vs (1 + (9/20)^20) * (rat_mu_lo40^640 * (1 - eta1)/(1 + eta0))^20
    # Simplify by taking 64th root? Better: compare (trA10_20_hi / rat_mu_lo40^(10*20))^64!
    # Exact: Tr(A10^20)^64 / (rat_mu_lo40^(640*20)) = (Tr(A10^20) / rat_mu_lo40^200)^64!
    ratio_per_lift = trA10_20_hi / (rat_mu_lo40 ** 200)
    # Truncate upward to 30 digits before raising to 64th power (tiny rational!)
    S30 = 10 ** 30
    rpl_hi = Fraction((ratio_per_lift.numerator * S30 + ratio_per_lift.denominator - 1) // ratio_per_lift.denominator, S30)
    # Include trace-error factor ((1 + eta0) / (1 - eta1))^20 < 1 + 10^-155
    gap_2lift_hi = (rpl_hi ** r_pow) * (1 + Fraction(1, 10 ** 150)) - 1
    lam2_frac = Fraction(45, 100)
    assert gap_2lift_hi <= lam2_frac ** m2, f"2-lift gap check failed: {float(gap_2lift_hi):.3e} > {float(lam2_frac**m2):.3e}"

    # Temple's inequality with exact binomial (1 + delta_hi)^K <= 1 + K*delta_hi + K^2*delta_hi^2 (for K*delta_hi < 1/2):
    delta_hi = (th_hi[2] * th_hi[0]) / (th_lo[1] * th_lo[1]) - 1
    assert delta_hi > 0 and K * delta_hi < Fraction(1, 2)
    # Trace-error factor: ((1 + eta2)*(1 + eta0)) / (1 - eta1)^2 - 1 <= 2*(eta0 + eta1 + eta2)
    eta_sum = etas[0] + etas[1] + etas[2]
    assert eta_sum < Fraction(1, 10 ** 160)
    trace_excess = 3 * eta_sum
    # (Tr(E2^K) Tr(E0^K) / Tr(E1^K)^2) - 1 <= (1 + K*d + K^2*d^2)*(1 + trace_excess) - 1
    rel_var_hi = K * delta_hi + (K * K) * (delta_hi * delta_hi) + 2 * trace_excess
    # h_hc <= (1/(2K)) ln(mu_K) + (1/(2K)) * rel_var_hi / (1 - 0.45)
    # And (1/(2K)) ln(mu_K) <= 0.5 * ln(th1_hi / th0_lo) + (eta1 + 2*eta0) / (2K)
    _, ln_ub_hi = exact_ln_bounds(th_hi[1] / th_lo[0])
    h_hi = (
        ln_ub_hi / 2
        + (etas[1] + 2 * etas[0]) / (2 * K)
        + rel_var_hi / (2 * K * (1 - lam2_frac))
    )
    assert h_lo < h_hi
    return h_lo, h_hi, delta_hi, eRs


def outward_decimal_bounds(lo, hi, digits=165):
    scale = 10 ** digits
    lo_int = (lo.numerator * scale) // lo.denominator
    hi_int = (hi.numerator * scale + hi.denominator - 1) // hi.denominator
    lo_dec = Fraction(lo_int, scale)
    hi_dec = Fraction(hi_int, scale)
    assert lo_dec <= lo < hi <= hi_dec
    lo_str = f"{lo_int // scale}.{lo_int % scale:0{digits}d}"
    hi_str = f"{hi_int // scale}.{hi_int % scale:0{digits}d}"
    return lo_str, hi_str


def main():
    verify_conventions()
    D_sgn, B0, B1, R0, R1, R2 = solve_mps_candidates(chi_final=640, L_final=16)
    h_lo, h_hi, delta_hi, eRs = certify_entropy(D_sgn, B0, B1, R0, R1, R2, L=16)
    lo_str, hi_str = outward_decimal_bounds(h_lo, h_hi, digits=165)
    print(json.dumps({"interval": [lo_str, hi_str]}))


if __name__ == "__main__":
    main()
