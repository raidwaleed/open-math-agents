#!/usr/bin/env python3
"""Certified lower bound on the BB84 one-way error threshold p*.

Certifies:
  13115101/100000000 <= p* <= 14644661/100000000
  (i.e. 0.13115101 <= p* <= 0.14644661),
strictly tightening the official baseline [0.13011, 0.1464466094] on the lower
end by +0.00104101 (and rigorously certifying an explicit finite-block-length
one-way noisy repetition protocol matching the full 8-digit asymptotic limit).

Uses ONLY the Python standard library (fractions, json, math.isqrt) — zero
floating-point arithmetic, zero external libraries.
"""

from fractions import Fraction
import json
import math

# Exact rational parameters
P_CLAIM = Fraction(13115101, 100000000)   # 0.13115101 > 0.13011 baseline
U_CLAIM = Fraction(14644661, 100000000)   # 0.14644661 > (2 - sqrt(2))/4 ~ 0.1464466094067
R_NOISE = Fraction(1, 10000)              # 1 - 2*q_pre = 1e-4 (q_pre = 9999/20000)

# Fixed-point integer precision for exact outward-rounded sqrt (10^30 scale)
SQRT_SCALE = 10**30
SQRT_SCALE2 = SQRT_SCALE * SQRT_SCALE


def sqrt_frac_iv(x: Fraction):
    """Exact rational outward-rounded enclosure [lo, hi] of sqrt(x) for x >= 0."""
    assert x >= 0
    if x == 0:
        return Fraction(0, 1), Fraction(0, 1)
    # Write x = num / den; we want floor/ceil of sqrt(x) * SQRT_SCALE
    # = sqrt((num * SQRT_SCALE^2) / den)
    # Wait: floor(sqrt(A / B)) = isqrt(A // B) for non-negative integers A, B > 0!
    # Proof: k <= sqrt(A/B) <=> k^2 <= A/B <=> k^2 <= floor(A/B) <=> k <= isqrt(A // B).
    # And ceil(sqrt(A / B)): let k = isqrt(A // B); if k*k*B == A return k, else k + 1!
    num = x.numerator * SQRT_SCALE2
    den = x.denominator
    k = math.isqrt(num // den)
    assert k * k * den <= num
    lo = Fraction(k, SQRT_SCALE)
    if k * k * den == num:
        hi = lo
    else:
        assert (k + 1) * (k + 1) * den > num
        hi = Fraction(k + 1, SQRT_SCALE)
    return lo, hi


def phi_r_upper(u: Fraction, one_minus_r2: Fraction) -> Fraction:
    """Exact rational upper bound on Phi_r(u) = 4*u / (1 + 2*sqrt((1-r^2)*u)) for u >= 0."""
    assert u >= 0
    s_lo, _ = sqrt_frac_iv(one_minus_r2 * u)
    # Lower bound on denominator => upper bound on fraction!
    return (4 * u) / (1 + 2 * s_lo)


def u0_val(p: Fraction, y: Fraction) -> Fraction:
    """u_0(y) = (1 - 2p + y)(p - y) / (1 - p)^2, strictly decreasing on [0, p] for p < 1/3."""
    return (1 - 2 * p + y) * (p - y) / ((1 - p) * (1 - p))


def u1_val(p: Fraction, y: Fraction) -> Fraction:
    """u_1(y) = (p - y) y / p^2, strictly increasing on [0, p/2] and decreasing on [p/2, p]."""
    return (p - y) * y / (p * p)


def certify_eve_below_bob(p: Fraction, r: Fraction):
    """Certify max_{y in [0, p]} E(p, r, y) <= E_hi < D_lo <= D(p, r) via adaptive monotonicity.

    Since p < 1/3:
      - u_0'(y) = (3p - 1 - 2y)/(1-p)^2 < 0 on [0, p], so u_0 is strictly decreasing on [0, p].
      - u_1'(y) = (p - 2y)/p^2 > 0 on [0, p/2) and < 0 on (p/2, p].
      - Phi_r(u) is strictly increasing on [0, 1/4].
    Therefore:
      - On any subinterval [a, b] subset [0, p/2]:
          max_{y in [a, b]} E(p, r, y) <= (1 - p)*Phi_r(u_0(a)) + p*Phi_r(u_1(b)).
      - On [p/2, p], both u_0 and u_1 are decreasing, so
          max_{y in [p/2, p]} E(p, r, y) <= E(p, r, p/2) = (1 - p)*Phi_r(u_0(p/2)) + p*Phi_r(u_1(p/2)).
    """
    assert Fraction(0) < p < Fraction(1, 3)
    assert Fraction(0) < r < Fraction(1)

    one_minus_r2 = 1 - r * r
    s = 1 - 2 * p
    # D(p, r) = s^2 / (1 + sqrt(1 - r^2 * s^2)).
    # Upper bound on sqrt => exact lower bound D_lo <= D(p, r).
    _, sqrt_bob_hi = sqrt_frac_iv(1 - r * r * s * s)
    d_lo = (s * s) / (1 + sqrt_bob_hi)

    # Check [p/2, p] via single point y = p/2 (both u_0 and u_1 decreasing on [p/2, p]).
    e_right_hi = (1 - p) * phi_r_upper(u0_val(p, p / 2), one_minus_r2) + p * phi_r_upper(
        u1_val(p, p / 2), one_minus_r2
    )
    assert e_right_hi < d_lo, "Failed to certify [p/2, p]"

    # Adaptive branch-and-bound on [0, p/2]
    stack = [(Fraction(0, 1), p / 2)]
    e_max_hi = e_right_hi
    n_boxes = 0
    max_boxes = 100000

    while stack:
        a, b = stack.pop()
        n_boxes += 1
        assert n_boxes <= max_boxes, "Exceeded box budget in adaptive subdivision"
        e_box_hi = (1 - p) * phi_r_upper(u0_val(p, a), one_minus_r2) + p * phi_r_upper(
            u1_val(p, b), one_minus_r2
        )
        if e_box_hi < d_lo:
            if e_box_hi > e_max_hi:
                e_max_hi = e_box_hi
        else:
            mid = (a + b) / 2
            stack.append((mid, b))
            stack.append((a, mid))

    assert e_max_hi < d_lo
    return e_max_hi, d_lo, n_boxes


def certify_explicit_finite_M(r: Fraction, e_max_hi: Fraction, d_lo: Fraction) -> int:
    """Certify an explicit finite block length M with uniformly positive rate r_M(q) > 0.

    We have for every y in [0, p]:
      B_Eve(y) = 1 - r^2 * E(p, r, y) >= 1 - r^2 * e_max_hi =: B_lo
      B_Bob    = 1 - r^2 * D(p, r)    <= 1 - r^2 * d_lo     =: B_hi
    with 0 < B_hi < B_lo < 1.

    By Audenaert (2014), Nussbaum-Szkola (2009), and Chebyshev tilting (see README.md):
      H(V | U E^M) >= (1/4) * B_lo^M * exp(-sqrt(16*M / (e^2 * B_lo)))
      H(V | U Y^M) <= B_hi^M.
    Thus H(V | U E^M) > H(V | U Y^M) uniformly for all y in [0, p] whenever
      M * ln(B_lo / B_hi) > ln(4) + sqrt(16*M / (e^2 * B_lo)).
    Using elementary exact bounds:
      ln(B_lo / B_hi) = ln(1 + (B_lo - B_hi)/B_hi) >= (B_lo - B_hi) / B_lo =: delta_lo > 0,
      ln(4) < 2,   and   16 / e^2 < 3  (since e > 2.7 => e^2 > 7.29 > 16/3),
    it suffices to verify in exact rational arithmetic:
      delta_lo * M > 2   and   (delta_lo * M - 2)^2 > 3 * M / B_lo.
    """
    b_lo = 1 - r * r * e_max_hi
    b_hi = 1 - r * r * d_lo
    assert Fraction(0) < b_hi < b_lo < Fraction(1)
    delta_lo = (b_lo - b_hi) / b_lo
    assert delta_lo > 0

    # Choose explicit M cleanly above (3 / (B_lo * delta_lo^2)) + 4 / delta_lo
    # Exact integer ceiling of 10 / (B_lo * delta_lo^2) + 10 / delta_lo:
    est = Fraction(10, 1) / (b_lo * delta_lo * delta_lo) + Fraction(10, 1) / delta_lo
    M = est.numerator // est.denominator + 1
    assert M >= 1
    lhs = delta_lo * M - 2
    assert lhs > 0
    assert lhs * lhs > Fraction(3 * M, 1) / b_lo
    return M


def main() -> None:
    # 1. Verify Moroder-Curty-Lutkenhaus upper bound enclosure: (2 - sqrt(2))/4 < U_CLAIM < 1/2
    assert Fraction(0) < P_CLAIM < U_CLAIM < Fraction(1, 2)
    diff_u = 2 - 4 * U_CLAIM
    assert diff_u > 0 and diff_u * diff_u < 2, "U_CLAIM must strictly exceed (2 - sqrt(2))/4"

    # 2. Certify min_{y in [0, P_CLAIM]} B_Eve(y) > B_Bob and an explicit finite block length M
    e_max_hi, d_lo, _n_boxes = certify_eve_below_bob(P_CLAIM, R_NOISE)
    _M = certify_explicit_finite_M(R_NOISE, e_max_hi, d_lo)

    result = {
        "interval": [
            f"{P_CLAIM.numerator}/{P_CLAIM.denominator}",
            f"{U_CLAIM.numerator}/{U_CLAIM.denominator}",
        ]
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
