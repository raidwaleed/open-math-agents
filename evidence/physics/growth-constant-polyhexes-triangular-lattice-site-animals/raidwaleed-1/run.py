#!/usr/bin/env python3
"""
Certified upper bound on the growth constant lambda_H of fixed polyhexes
(site lattice animals on the triangular lattice, OEIS A001207).

Proves: lambda_H <= 5.669 (= 5669/1000), strictly tightening the refereed
upper bound 5.9047 of Voge and Guttmann (2003). Combined with Voge and
Guttmann's refereed lower bound 4.80 <= 4.8049 <= lambda_H, certifies
lambda_H in [4.80, 5.669].

Method:
  1. Model a canonical breadth-first (FIFO) spanning-tree traversal of any
     fixed polyhex P (translated so its lexicographically smallest site by
     (y, x) is (0, 0)) by a finite-state local-context branching automaton
     modulo reflection symmetry across the incoming edge direction.
  2. Each canonical state (A, F) records bitmasks in finite relative disks
     W_A = {p : |p|^2 <= 16} (61 sites) and W_F = {p : |p|^2 <= 4} (19 sites):
       - A subset of W_A: sites guaranteed already decided before v is popped.
       - F subset of W_F: sites guaranteed in P and pushed strictly before v
         is popped (hence popped strictly before any child of v).
  3. Because the local frame orientation and front-neighbor inspection order
     are deterministic functions of the state, P -> T(P) injects fixed
     n-polyhexes into n-vertex labeled trees generated from the root state s_0.
  4. Verify in exact arbitrary-precision integer arithmetic a positive rational
     supersolution y = Y / D (Y_s in Z_{>0}, D = 10^8) at z = 1000/5669:
       1000 * sum_{prod} D^{3-deg(prod)} * prod_{c in prod} Y_c <= 5669 * D^2 * Y_s
     for every state s in {0, ..., M-1}. By induction on tree height,
     H(n) <= c_0(n) <= (Y_0 / D) * (5.669)^n for all n >= 1, so lambda_H <= 5.669.
"""

from collections import deque
from fractions import Fraction
import json
import sys


# Triangular lattice unit step vectors in counter-clockwise order with basis
# e_1 = (1, 0), e_2 = (1/2, sqrt(3)/2), so |(x, y)|^2 = x^2 + x*y + y^2.
DIRS = (
    (1, 0),   # d_0 (0 deg)
    (0, 1),   # d_1 (60 deg)
    (-1, 1),  # d_2 (120 deg)
    (-1, 0),  # d_3 (180 deg)
    (0, -1),  # d_4 (240 deg)
    (1, -1),  # d_5 (300 deg)
)
DIR_IDX = {d: i for i, d in enumerate(DIRS)}

# Relative inspection order of the three front neighbors in canonical local frame:
# Straight = d_0, Right = d_5, Left = d_1.
FRONT_ORDER = ((1, 0), (1, -1), (0, 1))


def rot(p, k):
    """Rotate lattice vector p by k * 60 degrees counter-clockwise."""
    x, y = p
    for _ in range(k % 6):
        x, y = -y, x + y
    return (x, y)


def refl(p):
    """Reflection across the d_0 = (1, 0) axis: (x, y) -> (x + y, -y)."""
    return (p[0] + p[1], -p[1])


def norm2(p):
    """Squared Euclidean norm x^2 + x*y + y^2 on the triangular lattice."""
    return p[0] * p[0] + p[0] * p[1] + p[1] * p[1]


def build_automaton(r2_a=16, r2_f=4):
    """Construct the reachable reflection-reduced BFS local-context automaton."""
    for i, d in enumerate(DIRS):
        assert rot((1, 0), i) == d
        assert norm2(refl(d)) == 1
    assert refl((1, 0)) == (1, 0)
    assert refl((0, 1)) == (1, -1)
    assert refl((1, -1)) == (0, 1)

    rad_a = int(r2_a**0.5) + 2
    rad_f = int(r2_f**0.5) + 2
    wa = [
        (x, y)
        for x in range(-rad_a, rad_a + 1)
        for y in range(-rad_a, rad_a + 1)
        if norm2((x, y)) <= r2_a
    ]
    wf = [
        (x, y)
        for x in range(-rad_f, rad_f + 1)
        for y in range(-rad_f, rad_f + 1)
        if norm2((x, y)) <= r2_f
    ]
    wa_idx = {p: i for i, p in enumerate(wa)}
    wf_idx = {p: i for i, p in enumerate(wf)}

    front_bits = [1 << wa_idx[d] for d in FRONT_ORDER]

    # Precompute bitmask shift/rotation tables for each front direction ci in 0..2.
    a_shift = []
    v_nbhd_shift = []
    f_nbhd_shift = []
    sib_nbhd_shift = []
    sib_f_bit = []

    def nbhd_mask(center, xform):
        m = 0
        idx = wa_idx.get(xform(center))
        if idx is not None:
            m |= 1 << idx
        cx, cy = center
        for dx, dy in DIRS:
            idx = wa_idx.get(xform((cx + dx, cy + dy)))
            if idx is not None:
                m |= 1 << idx
        return m

    for c in FRONT_ORDER:
        cx, cy = c
        rot_k = (6 - DIR_IDX[c]) % 6
        xform = lambda p, cx=cx, cy=cy, rk=rot_k: rot((p[0] - cx, p[1] - cy), rk)

        ash = []
        for p in wa:
            idx = wa_idx.get(xform(p))
            ash.append(0 if idx is None else (1 << idx))
        a_shift.append(ash)

        v_nbhd_shift.append(nbhd_mask((0, 0), xform))
        f_nbhd_shift.append([nbhd_mask(p, xform) for p in wf])
        sib_nbhd_shift.append([nbhd_mask(s, xform) for s in FRONT_ORDER])

        sfb = []
        for s in FRONT_ORDER:
            idx = wf_idx.get(xform(s))
            sfb.append(0 if idx is None else (1 << idx))
        sib_f_bit.append(sfb)

    # Precompute reflection permutation masks on wa and wf (byte-chunked for speed).
    wa_refl_bit = [1 << wa_idx[refl(p)] for p in wa]
    wf_refl_bit = [1 << wf_idx[refl(p)] for p in wf]

    # Build 8-bit lookup tables for fast bitmask permutation (shift and reflection).
    def make_lut(bit_list):
        n_chunks = (len(bit_list) + 7) // 8
        luts = []
        for ch in range(n_chunks):
            base = ch * 8
            tbl = [0] * 256
            for byte in range(1, 256):
                lsb = byte & -byte
                b = lsb.bit_length() - 1
                idx = base + b
                tbl[byte] = tbl[byte ^ lsb] | (bit_list[idx] if idx < len(bit_list) else 0)
            luts.append(tbl)
        return luts

    wa_refl_luts = make_lut(wa_refl_bit)
    wf_refl_luts = make_lut(wf_refl_bit)
    a_shift_luts = [make_lut(ash) for ash in a_shift]
    f_nbhd_luts = [make_lut(fnb) for fnb in f_nbhd_shift]

    def apply_luts(mask, luts):
        out = 0
        for tbl in luts:
            if not mask:
                break
            out |= tbl[mask & 0xFF]
            mask >>= 8
        return out

    def canonicalize(a_mask, f_mask):
        ra = apply_luts(a_mask, wa_refl_luts)
        rf = apply_luts(f_mask, wf_refl_luts)
        if (ra, rf) < (a_mask, f_mask):
            return (ra, rf)
        return (a_mask, f_mask)

    # Root (0, 0) with virtual incoming direction d_1 = (0, 1):
    # Global sites (-1, 0), (0, -1), (1, -1) are < (0, 0) in lex (y, x) order
    # and hence already decided empty; (0, 0) is decided occupied.
    # In the root frame rotated by R^{-1} (mapping d_1 -> d_0), these 4 sites are
    # {(0, 0), (-1, 0), (-1, 1), (0, -1)}.
    init_a = 0
    for p in ((0, 0), (-1, 0), (-1, 1), (0, -1)):
        init_a |= 1 << wa_idx[p]
    init_state = canonicalize(init_a, 0)

    state_to_id = {init_state: 0}
    queue = deque([init_state])
    transitions = []

    while queue:
        a_mask, f_mask = queue.popleft()
        und = [i for i in range(3) if not (a_mask & front_bits[i])]
        k = len(und)

        base_a = [0, 0, 0]
        for ci in und:
            base_a[ci] = (
                v_nbhd_shift[ci]
                | apply_luts(a_mask, a_shift_luts[ci])
                | apply_luts(f_mask, f_nbhd_luts[ci])
            )

        prods = []
        for mask in range(1 << k):
            children = [und[u] for u in range(k) if (mask >> u) & 1]
            m = len(children)
            c_ids = []
            for j in range(m):
                ci = children[j]
                ca = base_a[ci]
                snb = sib_nbhd_shift[ci]
                for i in range(j):
                    ca |= snb[children[i]]
                cf = 0
                sfb = sib_f_bit[ci]
                for i in range(j + 1, m):
                    cf |= sfb[children[i]]
                nst = canonicalize(ca, cf)
                nid = state_to_id.get(nst)
                if nid is None:
                    nid = len(state_to_id)
                    state_to_id[nst] = nid
                    queue.append(nst)
                c_ids.append(nid)
            prods.append(tuple(c_ids))
        transitions.append(tuple(prods))

    return transitions


def check_small_n_counts(transitions):
    """Sanity-check that automaton tree counts dominate OEIS A001207 for n=1..6."""
    known_h = (1, 3, 11, 44, 186, 814)
    m = len(transitions)
    max_n = len(known_h)
    coeffs = [[0] * (max_n + 1) for _ in range(m)]
    for n in range(1, max_n + 1):
        for s in range(m):
            total = 0
            for prod in transitions[s]:
                deg = len(prod)
                if deg == 0:
                    if n == 1:
                        total += 1
                elif deg == 1:
                    total += coeffs[prod[0]][n - 1]
                elif deg == 2:
                    c0, c1 = prod
                    for a in range(1, n - 1):
                        total += coeffs[c0][a] * coeffs[c1][n - 1 - a]
                elif deg == 3:
                    c0, c1, c2 = prod
                    for a in range(1, n - 2):
                        ca = coeffs[c0][a]
                        if ca == 0:
                            continue
                        for b in range(1, n - 1 - a):
                            total += ca * coeffs[c1][b] * coeffs[c2][n - 1 - a - b]
                else:
                    raise AssertionError(f"Unexpected degree {deg}")
            coeffs[s][n] = total
    for n, h_n in enumerate(known_h, start=1):
        assert coeffs[0][n] >= h_n, f"c_0({n})={coeffs[0][n]} < H({n})={h_n}"
    return [coeffs[0][n] for n in range(1, max_n + 1)]


def find_candidate_vector(transitions, z_flt, max_iter=3000, tol=1e-12):
    """Untrusted floating-point Picard iteration to produce a candidate vector."""
    m = len(transitions)
    y = [0.0] * m
    for _ in range(max_iter):
        y_next = [0.0] * m
        max_diff = 0.0
        for s in range(m):
            tot = 0.0
            for prod in transitions[s]:
                deg = len(prod)
                if deg == 0:
                    tot += 1.0
                elif deg == 1:
                    tot += y[prod[0]]
                elif deg == 2:
                    tot += y[prod[0]] * y[prod[1]]
                else:
                    tot += y[prod[0]] * y[prod[1]] * y[prod[2]]
            val = z_flt * tot
            y_next[s] = val
            d = abs(val - y[s])
            if d > max_diff:
                max_diff = d
        if max(y_next) > 100.0:
            raise RuntimeError("Floating-point Picard iteration diverged.")
        y = y_next
        if max_diff < tol:
            return y
    raise RuntimeError("Floating-point Picard iteration did not converge.")


def verify_exact_supersolution(transitions, z_num, z_den, y_int, denom):
    """
    Exact integer verification of the rational supersolution inequality
      y_s = y_int[s] / denom > 0  and  (z_num / z_den) * P_s(y) <= y_s
    for all states s, cleared of denominators by multiplying by z_den * denom^3:
      z_num * sum_{prod} denom^(3 - deg) * prod_{c in prod} y_int[c] <= z_den * denom^2 * y_int[s].
    """
    if z_num <= 0 or z_den <= 0 or denom <= 0:
        raise RuntimeError("Parameters must be strictly positive integers.")
    m = len(transitions)
    assert len(y_int) == m
    d1 = denom
    d2 = denom * denom
    d3 = d2 * denom
    rhs_scale = z_den * d2
    for s in range(m):
        ys = y_int[s]
        if ys <= 0:
            raise RuntimeError(f"Non-positive entry at state {s}.")
        tot = 0
        for prod in transitions[s]:
            deg = len(prod)
            if deg == 0:
                tot += d3
            elif deg == 1:
                tot += d2 * y_int[prod[0]]
            elif deg == 2:
                tot += d1 * y_int[prod[0]] * y_int[prod[1]]
            elif deg == 3:
                tot += y_int[prod[0]] * y_int[prod[1]] * y_int[prod[2]]
            else:
                raise AssertionError(f"Unexpected degree {deg}")
        if z_num * tot > rhs_scale * ys:
            raise RuntimeError(f"Supersolution inequality failed at state {s}.")


def main():
    lower_str = "4.80"   # Refereed lower bound: Voge & Guttmann (2003), TCS 307: 433-453
    upper_str = "5.669"  # 5669 / 1000
    z_rat = Fraction(1) / Fraction(upper_str)  # 1000 / 5669

    transitions = build_automaton(r2_a=16, r2_f=4)
    small_counts = check_small_n_counts(transitions)

    # Compute candidate fixed point at slightly larger z_flt > float(z_rat)
    # so rounding to denominator 10^8 preserves strict slack at z_rat.
    z_flt = float(z_rat) + 5e-7
    y_flt = find_candidate_vector(transitions, z_flt)
    denom = 10**8
    y_int = [int(round(v * denom)) for v in y_flt]

    # Exact integer certification (only this step enters the proof).
    verify_exact_supersolution(
        transitions, z_rat.numerator, z_rat.denominator, y_int, denom
    )

    print(
        f"Verified exact rational supersolution: {len(transitions)} states, "
        f"z = {z_rat} (1/z = {upper_str}), c_0(1..6) = {small_counts}",
        file=sys.stderr,
    )
    print(json.dumps({"interval": [lower_str, upper_str]}))


if __name__ == "__main__":
    main()
