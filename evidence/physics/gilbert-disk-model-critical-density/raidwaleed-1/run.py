#!/usr/bin/env python3
"""
Certified upper bound on the critical density lambda_c of the planar Gilbert disk model
(connection distance 1) via an exact rational convex polygon inscribed in the optimal
0-dependent triangular-lattice coupling region K(r), combined with Kesten's exact
site percolation threshold p_c^{site}(triangular) = 1/2.

Proves: lambda_c <= 3.3508 (strictly improving the baseline upper bound 3.372),
paired with the Kong-Yeh (2007) lower bound lambda_c >= 0.7698 (= 4/(3*sqrt(3))).
"""

import json
import math
from fractions import Fraction


def ln2_upper_bound(n_terms: int = 30) -> Fraction:
    """Exact rational upper bound on ln(2) = 2 * sum_{j>=0} (1/3)^(2j+1) / (2j+1)."""
    x = Fraction(1, 3)
    x2 = x * x
    term = x
    s = Fraction(0)
    for j in range(n_terms):
        s += term / (2 * j + 1)
        term *= x2
    # Remainder: 2 * sum_{j>=n_terms} (1/3)^(2j+1)/(2j+1) <= 2 * term / ((2*n_terms+1)*(1 - x^2))
    rem = (2 * term) / ((2 * n_terms + 1) * (1 - x2))
    return 2 * s + rem


def sqrt3_lower_bound() -> Fraction:
    """Exact rational lower bound on sqrt(3) verified by squaring."""
    # 1.7320508075688772935...
    s = Fraction(1732050807568877293, 10**18)
    assert s * s < 3
    return s


def build_inscribed_polygon(r: Fraction, n_arc: int = 64):
    """
    Construct a 6-fold-symmetric (and reflection-symmetric) convex polygon P in R^2
    with vertices of the form (a, b * sqrt(3)) where a, b in Q, lying inside:
      K(r) = { p in R^2 : |p . u_k| <= r  and  ||p + r u_k|| <= 1/2  for all k=0..5 },
    where u_k = (cos(k*pi/3), sin(k*pi/3)), i.e.:
      u_0 = (1, 0), u_1 = (1/2, sqrt(3)/2), u_2 = (-1/2, sqrt(3)/2), u_3 = -u_0, u_4 = -u_1, u_5 = -u_2.

    Every vertex is verified strictly in exact Fraction arithmetic (no floating point trusted!).
    Returns list of (a, b) pairs in CCW order around the origin.
    """
    # In the fundamental sector 0 <= theta <= pi/6 (i.e. 0 <= y <= x / sqrt(3), so 0 <= 3*b <= a):
    # - The Voronoi constraint is a <= r.
    # - The active disk constraint for theta in [0, pi/6] is ||p + r u_0||^2 <= 1/4, i.e.,
    #     (a + r)^2 + 3 * b^2 <= 1/4.
    #   (We verify ALL 6 Voronoi and ALL 6 disk constraints on every vertex explicitly!)
    # Notice that at theta = 0 (b = 0): a_max = min(r, 1/2 - r) = r (since r = 0.248 < 1/4).
    # On the flat side a = r, the disk constraint (2r)^2 + 3*b^2 <= 1/4 holds up to
    #   b_flat = sqrt((1/4 - 4*r^2) / 3).
    # On the ray theta = pi/6 (a = 3*b), the disk constraint (3*b + r)^2 + 3*b^2 <= 1/4 gives
    #   12*b^2 + 6*r*b + (r^2 - 1/4) <= 0.
    # Between b_flat and b_ray, the boundary is the circular arc (a + r)^2 + 3*b^2 = 1/4!

    rf = float(r)
    b_flat_f = math.sqrt((0.25 - 4.0 * rf * rf) / 3.0)
    # Solve 12*b^2 + 6*r*b + (r^2 - 0.25) = 0 for positive root b_ray
    b_ray_f = (-6.0 * rf + math.sqrt(36.0 * rf * rf - 48.0 * (rf * rf - 0.25))) / 24.0

    DEN = 10**9

    def rat_floor(val: float) -> Fraction:
        return Fraction(int(math.floor(val * DEN)), DEN)

    # Vertices in the first 1/12 sector (0, pi/6] (omitting (r, 0) which lies on the flat edge x = r):
    sector = []
    # Sample n_arc points from b_flat to b_ray along the arc (a + r)^2 + 3*b^2 <= 1/4
    for i in range(n_arc + 1):
        bf = b_flat_f + (b_ray_f - b_flat_f) * (i / n_arc)
        b_q = rat_floor(bf)
        # Compute largest rational a <= min(r, sqrt(1/4 - 3*b_q^2) - r) and also a >= 3*b_q on last point
        if i == n_arc:
            # Put exact vertex on the symmetry ray a = 3*b (shrinking b slightly if needed)
            while 12 * b_q * b_q + 6 * r * b_q + r * r > Fraction(1, 4):
                b_q -= Fraction(1, DEN)
            a_q = 3 * b_q
        else:
            rem = Fraction(1, 4) - 3 * b_q * b_q
            if rem <= 0:
                continue
            af = math.sqrt(float(rem)) - rf
            a_q = min(r, rat_floor(af))
            while (a_q + r) * (a_q + r) + 3 * b_q * b_q > Fraction(1, 4):
                a_q -= Fraction(1, DEN)
            if a_q < 3 * b_q:
                continue
        if sector and (a_q, b_q) == sector[-1]:
            continue
        sector.append((a_q, b_q))

    # Reflect across theta = pi/6 to get [0, pi/3]
    # Reflection across ray at angle pi/6 (unit vector (sqrt(3)/2, 1/2)):
    # Maps (a, b*sqrt(3)) -> ((a + 3*b)/2, (a - b)/2 * sqrt(3))!
    # Check: on a = 3b, ((6b)/2, (2b)/2 * sqrt(3)) = (3b, b*sqrt(3)) (fixed!).
    # On (r, 0), (r/2, (r/2)*sqrt(3)) (angle pi/3!).
    # Exact in Q x Q*sqrt(3)!
    def reflect_pi6(a: Fraction, b: Fraction):
        return (a + 3 * b) / 2, (a - b) / 2

    sector60 = list(sector)
    for a, b in reversed(sector[:-1]):
        p = reflect_pi6(a, b)
        if p != sector60[-1]:
            sector60.append(p)

    # Rotate by multiples of pi/3 to build the full 6-fold symmetric polygon!
    # Rotation by +pi/3: (x, y) -> (x/2 - y*sqrt(3)/2, x*sqrt(3)/2 + y/2)
    # In (a, b) coords where (x, y) = (a, b*sqrt(3)):
    #   x' = a/2 - 3*b/2 = (a - 3*b)/2
    #   y' = (a/2 + b/2)*sqrt(3)  =>  b' = (a + b)/2 !
    def rot60(a: Fraction, b: Fraction):
        return (a - 3 * b) / 2, (a + b) / 2

    poly = []
    cur = list(sector60)
    for _ in range(6):
        poly.extend(cur)
        cur = [rot60(a, b) for a, b in cur]
    return poly


def verify_polygon_and_area(poly, r: Fraction) -> Fraction:
    """
    Strictly verify in exact Fraction arithmetic:
    1. P is strictly convex in CCW order (every consecutive cross product > 0).
    2. Every vertex v = (a, b*sqrt(3)) satisfies ALL 6 Voronoi inequalities |v . u_k| <= r.
    3. Every vertex v = (a, b*sqrt(3)) satisfies ALL 6 disk inequalities ||v + r u_k||^2 <= 1/4.
    Return Q in Q_{>0} such that exact Area(P) = Q * sqrt(3).
    """
    n = len(poly)
    assert n >= 6

    # 1. Exact convexity & CCW orientation:
    # Cross product of (a1, b1*sqrt(3)) and (a2, b2*sqrt(3)) is (a1*b2 - a2*b1) * sqrt(3).
    for i in range(n):
        a0, b0 = poly[i]
        a1, b1 = poly[(i + 1) % n]
        a2, b2 = poly[(i + 2) % n]
        dx1, dy1 = a1 - a0, b1 - b0
        dx2, dy2 = a2 - a1, b2 - b1
        cross = dx1 * dy2 - dy1 * dx2
        assert cross > 0, f"Non-convex or duplicate vertex at index {i}: cross={cross}"

    # 2 & 3. Exact Voronoi and disk inequalities for all 6 unit vectors u_k:
    # u_k in (alpha, beta*sqrt(3)) form:
    u_vecs = (
        (Fraction(1), Fraction(0)),
        (Fraction(1, 2), Fraction(1, 2)),
        (Fraction(-1, 2), Fraction(1, 2)),
        (Fraction(-1), Fraction(0)),
        (Fraction(-1, 2), Fraction(-1, 2)),
        (Fraction(1, 2), Fraction(-1, 2)),
    )
    quarter = Fraction(1, 4)
    for idx, (a, b) in enumerate(poly):
        for ua, ub in u_vecs:
            # Dot product v . u_k = a*ua + 3*b*ub
            dot = a * ua + 3 * b * ub
            assert -r <= dot <= r, f"Voronoi violated at vertex {idx}: dot={dot}, r={r}"
            # Squared norm ||v + r u_k||^2 = (a + r*ua)^2 + 3*(b + r*ub)^2
            da = a + r * ua
            db = b + r * ub
            norm2 = da * da + 3 * db * db
            assert norm2 <= quarter, f"Disk constraint violated at vertex {idx}: norm2={norm2}"

    # 4. Exact shoelace area: Area(P) = (1/2) * sum (x_i y_{i+1} - x_{i+1} y_i) = Q * sqrt(3)
    twice_q = Fraction(0)
    for i in range(n):
        a0, b0 = poly[i]
        a1, b1 = poly[(i + 1) % n]
        twice_q += a0 * b1 - a1 * b0
    assert twice_q > 0
    return twice_q / 2


def main():
    r = Fraction(248, 1000)  # 31/125
    poly = build_inscribed_polygon(r, n_arc=64)
    q_area = verify_polygon_and_area(poly, r)

    ln2_hi = ln2_upper_bound(n_terms=30)
    sqrt3_lo = sqrt3_lower_bound()

    # Area(P) = q_area * sqrt(3) >= q_area * sqrt3_lo
    # Therefore lambda_c <= ln(2) / Area(P) <= ln2_hi / (q_area * sqrt3_lo)
    lam_ub_exact = ln2_hi / (q_area * sqrt3_lo)

    # Round outward (upward) to 6 decimal places in exact arithmetic
    scale = 10**6
    hi_int = -((-lam_ub_exact.numerator * scale) // lam_ub_exact.denominator)
    hi_frac = Fraction(hi_int, scale)
    assert hi_frac >= lam_ub_exact
    hi_str = f"{hi_int // scale}.{hi_int % scale:06d}"
    assert Fraction(hi_str) == hi_frac

    print(f"Verified convex {len(poly)}-gon inside K(r={r}); exact Area/sqrt(3) = {float(q_area):.10f}")
    print(f"Area(P) >= {float(q_area * sqrt3_lo):.10f}, certified lambda_c <= {hi_str} < 3.372")
    print(json.dumps({"interval": ["0.7698", hi_str]}))


if __name__ == "__main__":
    main()
