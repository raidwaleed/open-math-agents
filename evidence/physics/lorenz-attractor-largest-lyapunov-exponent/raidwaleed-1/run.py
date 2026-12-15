#!/usr/bin/env python3
r"""
Rigorous Computer-Assisted Enclosure of the Largest Lyapunov Exponent of the
Classical Lorenz Attractor (sigma = 10, rho = 28, beta = 8/3).

Certifies a rigorous two-sided rational interval [lo, hi] containing the SRB
largest Lyapunov exponent lambda_1 (~0.9056) of width < 0.1 via:
  [0] Thin symmetric trapping strip N_thin (w1 = 0.00085 around deg-12 midline
      c_mid), globally C^inf projection pi(u,s) = u - kt(u)*(s - c_mid(u)),
      weighted coordinate xi = Psi(q) = int w(t) dt (w(q) = exp(0.135 q - 0.027 q^2 - 0.0015 q^3))
      with certified interval Simpson quadrature (zero libm trig/log/exp calls).
  [1] Local Wazewski isolating block B0 in exact linear eigen-coordinates:
      1st & 2nd variational inequalities + 5-partial flow-saturated surface PDE
      trapping box + exact analytic logarithmic bounds on tau and phi in G_R.
  [2] First downward hit W^u(0)+ -> p0+ in int(N_R^thin).
  [3] Entry bridge G_R (d_br = 3.0e-7) -> Sigma_in (1st/2nd var + surface PDE decay).
  [4] Exit bridge Sigma_out+ -> N_R^thin (1st/2nd var + curvature invariance +
      strict weighted monotonicity of h_w on G_R).
  [5] Zero-width centerline knots + 2-stage {x = 1.0} coverage for d in [3e-7, 0.18].
  [6] Direct outer integration for d >= 0.18 on N_R+ and N_L+ + weighted Lasota-Yorke
      constants (alpha, B, C_BV_xi) on BV_0(I_xi).
  [7] Fiber-knot MVT (eps_img, eps_jac, thin-cone invariance), centerline 2nd-var pass,
      exact preimage Coarse-Fine sparse mixing bound (M_c=3200, M_med=42000), fine
      M1 = 6,000,000 Ulam density, and Weighted-Variation Perturbation L1 error e_L1.
  [8] Clipped-excess integration with independent M_lo/M_hi cutoffs + exact Fraction output.
"""
import json
import math
import os
import time
from fractions import Fraction
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
  os.environ.setdefault(_k, "1")
import numpy as np
# 1. Hardened Outward-Rounded IEEE-754 Interval Arithmetic
# Strict SIMD outward rounding: for all finite binary64 |x|<=1e300, |x|*2^-51 + 2^-1000 >= 2*ulp(x),
# so rd_up(x) >= nextafter(x, +inf) and rd_dn(x) <= nextafter(x, -inf) (eliminates scalar libm nextafter).
EPS_R = 2.0**-51
ETA_R = 2.0**-1000
def rd_up(x): return x + (abs(x) * EPS_R + ETA_R)
def rd_dn(x): return x - (abs(x) * EPS_R + ETA_R)
def _ru(x):
  if isinstance(x, np.ndarray):
    t = np.abs(x); t *= EPS_R; t += ETA_R; x += t; return x
  return x + (abs(x) * EPS_R + ETA_R)
def _rd(x):
  if isinstance(x, np.ndarray):
    t = np.abs(x); t *= EPS_R; t += ETA_R; x -= t; return x
  return x - (abs(x) * EPS_R + ETA_R)
def iv_check(a):
  assert np.all(np.isfinite(a[0])) and np.all(np.isfinite(a[1])), "Non-finite interval"
  assert np.all(a[0] <= a[1]), "Inverted interval"
  return a
def iv_add(a, b): return (_rd(a[0] + b[0]), _ru(a[1] + b[1]))
def iv_sub(a, b): return (_rd(a[0] - b[1]), _ru(a[1] - b[0]))
def iv_neg(a): return (-a[1], -a[0])
def iv_mul(a, b):
  a0, a1 = a; b0, b1 = b
  p1 = a0 * b0; p2 = a0 * b1; p3 = a1 * b0; p4 = a1 * b1
  if isinstance(p1, np.ndarray):
    lo = np.minimum(p1, p2); hi = np.maximum(p1, p2, out=p1)
    np.minimum(p3, p4, out=p2); np.maximum(p3, p4, out=p3)
    np.minimum(lo, p2, out=lo); np.maximum(hi, p3, out=hi)
    return (_rd(lo), _ru(hi))
  return (_rd(min(p1, p2, p3, p4)), _ru(max(p1, p2, p3, p4)))
def iv_mul_c(a, c):
  return (_rd(a[0] * c), _ru(a[1] * c)) if c >= 0.0 else (_rd(a[1] * c), _ru(a[0] * c))
def iv_div_c(a, c):
  return (_rd(a[0] / c), _ru(a[1] / c)) if c > 0.0 else (_rd(a[1] / c), _ru(a[0] / c))
def iv_div(a, b):
  assert np.all((b[0] > 0.0) | (b[1] < 0.0)), "Division by interval containing 0"
  return iv_mul(a, (rd_dn(1.0 / b[1]), rd_up(1.0 / b[0])))
def iv_abs(a):
  lo = np.where(a[0] >= 0.0, a[0], np.where(a[1] <= 0.0, -a[1], 0.0))
  return (lo, np.maximum(np.abs(a[0]), np.abs(a[1])))
def iv_mid(a): return 0.5 * (a[0] + a[1])
def iv_rad(a):
  m = 0.5 * (a[0] + a[1])
  return np.maximum(rd_up(a[1] - m), rd_up(m - a[0]))
def iv_hull(a, b): return (np.minimum(a[0], b[0]), np.maximum(a[1], b[1]))
def iv_sqrt(a):
  assert np.all(a[0] >= 0.0)
  lo = np.where(a[0] == 0.0, 0.0, rd_dn(np.sqrt(a[0])))
  hi = rd_up(np.sqrt(a[1]))
  lo = np.where(rd_up(lo * lo) > a[0], rd_dn(lo), lo)
  hi = np.where(rd_dn(hi * hi) < a[1], rd_up(hi), hi)
  assert np.all(rd_up(lo * lo) <= a[0]) and np.all(rd_dn(hi * hi) >= a[1])
  return (lo, hi)
def iv_exp_scalar(x_iv):
  def exp_pt(x):
    m = 0; y = float(x)
    while abs(y) > 0.25: y *= 0.5; m += 1
    y_iv = (y, y); s = (1.0, 1.0); term = (1.0, 1.0)
    for k in range(1, 17):
      term = iv_div_c(iv_mul(term, y_iv), float(k))
      s = iv_add(s, term)
    abs_y = abs(y); rem = 1.3
    for k in range(1, 18): rem = rd_up(rd_up(rem * abs_y) / float(k))
    s = (rd_dn(s[0] - rem), rd_up(s[1] + rem))
    for _ in range(m): s = iv_mul(s, s)
    return iv_check(s)
  return iv_check((exp_pt(x_iv[0])[0], exp_pt(x_iv[1])[1]))
def iv_exp_vec(x_iv):
  def exp_arr(x):
    x = np.asarray(x, dtype=np.float64)
    max_abs = float(np.max(np.abs(x))) if x.size > 0 else 0.0
    m = 0; scale = 1.0
    while max_abs * scale > 0.25: scale *= 0.5; m += 1
    y = x * scale; y_iv = (y, y)
    ones = np.ones_like(y); s = (ones.copy(), ones.copy()); term = (ones.copy(), ones.copy())
    for k in range(1, 13):
      term = iv_div_c(iv_mul(term, y_iv), float(k))
      s = iv_add(s, term)
    abs_y_max = float(np.max(np.abs(y))) if y.size > 0 else 0.0
    rem = 1.3
    for k in range(1, 14): rem = rd_up(rd_up(rem * abs_y_max) / float(k))
    s = (rd_dn(s[0] - rem), rd_up(s[1] + rem))
    for _ in range(m): s = iv_mul(s, s)
    return iv_check(s)
  return iv_check((exp_arr(x_iv[0])[0], exp_arr(x_iv[1])[1]))
def iv_log_scalar(x_iv):
  assert x_iv[0] > 0.0
  def log_m(m_val):
    t = iv_div((rd_dn(m_val - 1.0), rd_up(m_val - 1.0)),
           (rd_dn(m_val + 1.0), rd_up(m_val + 1.0)))
    t2 = iv_mul(t, t); s = t; p = t
    for k in range(1, 20):
      p = iv_mul(p, t2); s = iv_add(s, iv_div_c(p, float(2 * k + 1)))
    ta = max(abs(t[0]), abs(t[1])); tp = 1.0
    for _ in range(41): tp = rd_up(tp * ta)
    denom = rd_dn(41.0 * rd_dn(1.0 - rd_up(ta * ta)))
    rem = rd_up(2.0 * tp / denom)
    s2 = iv_mul_c(s, 2.0)
    return iv_check((rd_dn(s2[0] - rem), rd_up(s2[1] + rem)))
  ln2 = log_m(2.0)
  def log_pt(x):
    m, e = math.frexp(float(x))
    assert math.ldexp(m, e) == float(x)
    if m < 0.75: m *= 2.0; e -= 1
    lm = log_m(m)
    return lm if e == 0 else iv_check(iv_add(lm, iv_mul_c(ln2, float(e))))
  return iv_check((log_pt(x_iv[0])[0], log_pt(x_iv[1])[1]))
LN2_IV = iv_log_scalar((2.0, 2.0))
def iv_log_vec(x_iv):
  lo = np.asarray(x_iv[0], dtype=np.float64)
  hi = np.asarray(x_iv[1], dtype=np.float64)
  assert np.all(lo > 0.0)
  def log_arr(arr):
    m, e = np.frexp(arr)
    assert np.all(np.ldexp(m, e) == arr)
    adj = m < 0.75
    m = np.where(adj, m * 2.0, m)
    e = np.where(adj, e - 1, e).astype(np.float64)
    t = iv_div((rd_dn(m - 1.0), rd_up(m - 1.0)), (rd_dn(m + 1.0), rd_up(m + 1.0)))
    t2 = iv_mul(t, t); s = t; p = t
    for k in range(1, 10):
      p = iv_mul(p, t2); s = iv_add(s, iv_div_c(p, float(2 * k + 1)))
    ta = np.maximum(np.abs(t[0]), np.abs(t[1]))
    ta2 = rd_up(ta * ta); ta4 = rd_up(ta2 * ta2); ta8 = rd_up(ta4 * ta4); ta16 = rd_up(ta8 * ta8)
    tp = rd_up(rd_up(ta16 * ta4) * ta)
    denom = rd_dn(21.0 * rd_dn(1.0 - ta2))
    rem = rd_up(2.0 * tp / denom)
    s2 = iv_mul_c(s, 2.0)
    lm = (rd_dn(s2[0] - rem), rd_up(s2[1] + rem))
    ln2_arr = (np.full_like(arr, LN2_IV[0]), np.full_like(arr, LN2_IV[1]))
    return iv_check(iv_add(lm, iv_mul(ln2_arr, (e, e))))
  return iv_check((log_arr(lo)[0], log_arr(hi)[1]))
# 2. Lorenz ODE + 2-Form + 2nd-Variational QR-Lohner Engine
SIGMA = 10.0; RHO = 28.0
BETA_IV = (rd_dn(8.0 / 3.0), rd_up(8.0 / 3.0))
DIV_IV = (rd_dn(41.0 / 3.0), rd_up(41.0 / 3.0))
M11_3 = (rd_dn(-11.0 / 3.0), rd_up(-11.0 / 3.0))
M38_3 = (rd_dn(-38.0 / 3.0), rd_up(-38.0 / 3.0))
def lorenz_f_iv(x, y, z):
  return [iv_mul_c(iv_sub(y, x), SIGMA),
      iv_sub(iv_mul(x, iv_sub((RHO, RHO), z)), y),
      iv_sub(iv_mul(x, y), iv_mul(BETA_IV, z))]
def mat_vec(A, v):
  return [iv_add(iv_add(iv_mul(A[i][0], v[0]), iv_mul(A[i][1], v[1])), iv_mul(A[i][2], v[2])) for i in range(3)]
def mat_mul(A, B):
  cols = len(B[0])
  return [[iv_add(iv_add(iv_mul(A[i][0], B[0][j]), iv_mul(A[i][1], B[1][j])), iv_mul(A[i][2], B[2][j]))
       for j in range(cols)] for i in range(3)]
def mat3_inv_point(Q):
  a = iv_Q(Q)
  c00 = iv_sub(iv_mul(a[1][1], a[2][2]), iv_mul(a[1][2], a[2][1]))
  c01 = iv_sub(iv_mul(a[1][2], a[2][0]), iv_mul(a[1][0], a[2][2]))
  c02 = iv_sub(iv_mul(a[1][0], a[2][1]), iv_mul(a[1][1], a[2][0]))
  c10 = iv_sub(iv_mul(a[0][2], a[2][1]), iv_mul(a[0][1], a[2][2]))
  c11 = iv_sub(iv_mul(a[0][0], a[2][2]), iv_mul(a[0][2], a[2][0]))
  c12 = iv_sub(iv_mul(a[0][1], a[2][0]), iv_mul(a[0][0], a[2][1]))
  c20 = iv_sub(iv_mul(a[0][1], a[1][2]), iv_mul(a[0][2], a[1][1]))
  c21 = iv_sub(iv_mul(a[0][2], a[1][0]), iv_mul(a[0][0], a[1][2]))
  c22 = iv_sub(iv_mul(a[0][0], a[1][1]), iv_mul(a[0][1], a[1][0]))
  det = iv_add(iv_add(iv_mul(a[0][0], c00), iv_mul(a[0][1], c01)), iv_mul(a[0][2], c02))
  assert np.all((det[0] > 0.0) | (det[1] < 0.0))
  return [[iv_div(c00, det), iv_div(c10, det), iv_div(c20, det)],
      [iv_div(c01, det), iv_div(c11, det), iv_div(c21, det)],
      [iv_div(c02, det), iv_div(c12, det), iv_div(c22, det)]]
def mat3_cofactor(A):
  return [
    [iv_sub(iv_mul(A[1][1], A[2][2]), iv_mul(A[1][2], A[2][1])),
     iv_sub(iv_mul(A[1][2], A[2][0]), iv_mul(A[1][0], A[2][2])),
     iv_sub(iv_mul(A[1][0], A[2][1]), iv_mul(A[1][1], A[2][0]))],
    [iv_sub(iv_mul(A[0][2], A[2][1]), iv_mul(A[0][1], A[2][2])),
     iv_sub(iv_mul(A[0][0], A[2][2]), iv_mul(A[0][2], A[2][0])),
     iv_sub(iv_mul(A[0][1], A[2][0]), iv_mul(A[0][0], A[2][1]))],
    [iv_sub(iv_mul(A[0][1], A[1][2]), iv_mul(A[0][2], A[1][1])),
     iv_sub(iv_mul(A[0][2], A[1][0]), iv_mul(A[0][0], A[1][2])),
     iv_sub(iv_mul(A[0][0], A[1][1]), iv_mul(A[0][1], A[1][0]))],
  ]
def df_mul_vec(x, y, z, v):
  return [
    iv_mul_c(iv_sub(v[1], v[0]), SIGMA),
    iv_sub(iv_sub(iv_mul(iv_sub((RHO, RHO), z), v[0]), v[1]), iv_mul(x, v[2])),
    iv_sub(iv_add(iv_mul(y, v[0]), iv_mul(x, v[1])), iv_mul(BETA_IV, v[2])),
  ]
def B_mul_vec(x, y, z, w):
  return [
    iv_sub(iv_sub(iv_mul(M11_3, w[0]), iv_mul(iv_sub((RHO, RHO), z), w[1])), iv_mul(y, w[2])),
    iv_sub(iv_add(iv_mul_c(w[0], -SIGMA), iv_mul(M38_3, w[1])), iv_mul(x, w[2])),
    iv_sub(iv_mul(x, w[1]), iv_mul_c(w[2], 11.0)),
  ]
def dB_v_mul_w(v, w):
  return [
    iv_sub(iv_mul(v[2], w[1]), iv_mul(v[1], w[2])),
    iv_neg(iv_mul(v[0], w[2])),
    iv_mul(v[0], w[1]),
  ]
def taylor_coeffs_state(x0, y0, z0, order):
  xs, ys, zs = [x0], [y0], [z0]
  for k in range(order):
    dx = iv_mul_c(iv_sub(ys[k], xs[k]), SIGMA)
    xz = iv_mul(xs[0], zs[k]); xy = iv_mul(xs[0], ys[k])
    for j in range(1, k + 1):
      xz = iv_add(xz, iv_mul(xs[j], zs[k - j]))
      xy = iv_add(xy, iv_mul(xs[j], ys[k - j]))
    dy = iv_sub(iv_sub(iv_mul_c(xs[k], RHO), ys[k]), xz)
    dz = iv_sub(xy, iv_mul(BETA_IV, zs[k]))
    c = float(k + 1)
    xs.append(iv_div_c(dx, c)); ys.append(iv_div_c(dy, c)); zs.append(iv_div_c(dz, c))
  return xs, ys, zs
def taylor_coeffs_var(xs, ys, zs, order, M0=None, raw=False):
  B = xs[0][0].shape[0]
  if M0 is None:
    lo = np.zeros((3, 3, B)); hi = np.zeros((3, 3, B))
    for i in range(3): lo[i, i] = 1.0; hi[i, i] = 1.0
    m0 = [(lo[i], hi[i]) for i in range(3)]
  else:
    m0 = [(np.stack([M0[i][j][0] for j in range(3)]), np.stack([M0[i][j][1] for j in range(3)])) for i in range(3)]
  xs3 = [(x[0][None, :], x[1][None, :]) for x in xs]
  ys3 = [(y[0][None, :], y[1][None, :]) for y in ys]
  zs3 = [(z[0][None, :], z[1][None, :]) for z in zs]
  Ms = [m0]
  for k in range(order):
    c = float(k + 1); mk = Ms[k]
    dm0 = iv_mul_c(iv_sub(mk[1], mk[0]), SIGMA)
    zm0 = iv_mul(zs3[0], mk[0]); xm2 = iv_mul(xs3[0], mk[2])
    ym0 = iv_mul(ys3[0], mk[0]); xm1 = iv_mul(xs3[0], mk[1])
    for j in range(1, k + 1):
      mj = Ms[k - j]
      zm0 = iv_add(zm0, iv_mul(zs3[j], mj[0])); xm2 = iv_add(xm2, iv_mul(xs3[j], mj[2]))
      ym0 = iv_add(ym0, iv_mul(ys3[j], mj[0])); xm1 = iv_add(xm1, iv_mul(xs3[j], mj[1]))
    dm1 = iv_sub(iv_sub(iv_sub(iv_mul_c(mk[0], RHO), mk[1]), zm0), xm2)
    dm2 = iv_sub(iv_add(ym0, xm1), iv_mul(BETA_IV, mk[2]))
    Ms.append([iv_div_c(dm0, c), iv_div_c(dm1, c), iv_div_c(dm2, c)])
  if raw: return Ms
  return [[[(Ms[k][i][0][j], Ms[k][i][1][j]) for j in range(3)] for i in range(3)] for k in range(order + 1)]
def taylor_coeffs_wt(xs, ys, zs, v_list, w0, wt_list0, order):
  """Shared Taylor coeffs for w and arbitrary number (1 or 2) of (v, wt) pairs."""
  m_cnt = len(v_list)
  v0s = [(np.stack([v[i][0] for v in v_list]), np.stack([v[i][1] for v in v_list])) for i in range(3)]
  wt0s = [(np.stack([wt[i][0] for wt in wt_list0]), np.stack([wt[i][1] for wt in wt_list0])) for i in range(3)]
  xs1 = [(x[0][None, :], x[1][None, :]) for x in xs]
  ys1 = [(y[0][None, :], y[1][None, :]) for y in ys]
  zs1 = [(z[0][None, :], z[1][None, :]) for z in zs]
  ws = [w0]; ws1 = [[(w0[i][0][None, :], w0[i][1][None, :]) for i in range(3)]]
  vs = [v0s]; wts = [wt0s]
  for k in range(order):
    c = float(k + 1)
    zw1 = iv_mul(zs[0], ws[k][1]); yw2 = iv_mul(ys[0], ws[k][2])
    xw2 = iv_mul(xs[0], ws[k][2]); xw1 = iv_mul(xs[0], ws[k][1])
    for j in range(1, k + 1):
      kj = k - j
      zw1 = iv_add(zw1, iv_mul(zs[j], ws[kj][1])); yw2 = iv_add(yw2, iv_mul(ys[j], ws[kj][2]))
      xw2 = iv_add(xw2, iv_mul(xs[j], ws[kj][2])); xw1 = iv_add(xw1, iv_mul(xs[j], ws[kj][1]))
    dw0 = iv_sub(iv_add(iv_sub(iv_mul(M11_3, ws[k][0]), iv_mul_c(ws[k][1], RHO)), zw1), yw2)
    dw1 = iv_sub(iv_add(iv_mul_c(ws[k][0], -SIGMA), iv_mul(M38_3, ws[k][1])), xw2)
    dw2 = iv_sub(xw1, iv_mul_c(ws[k][2], 11.0))
    wn = [iv_div_c(dw0, c), iv_div_c(dw1, c), iv_div_c(dw2, c)]
    ws.append(wn); ws1.append([(wn[i][0][None, :], wn[i][1][None, :]) for i in range(3)])
    vmk, wtmk = vs[k], wts[k]
    dv0 = iv_mul_c(iv_sub(vmk[1], vmk[0]), SIGMA)
    zv0 = iv_mul(zs1[0], vmk[0]); xv2 = iv_mul(xs1[0], vmk[2])
    yv0 = iv_mul(ys1[0], vmk[0]); xv1 = iv_mul(xs1[0], vmk[1])
    zwt1 = iv_mul(zs1[0], wtmk[1]); ywt2 = iv_mul(ys1[0], wtmk[2])
    xwt2 = iv_mul(xs1[0], wtmk[2]); xwt1 = iv_mul(xs1[0], wtmk[1])
    vzw1 = iv_mul(vs[0][2], ws1[k][1]); vyw2 = iv_mul(vs[0][1], ws1[k][2])
    vxw2 = iv_mul(vs[0][0], ws1[k][2]); vxw1 = iv_mul(vs[0][0], ws1[k][1])
    for j in range(1, k + 1):
      kj = k - j; vkj = vs[kj]; wtkj = wts[kj]; wskj = ws1[kj]; vj = vs[j]
      zv0 = iv_add(zv0, iv_mul(zs1[j], vkj[0])); xv2 = iv_add(xv2, iv_mul(xs1[j], vkj[2]))
      yv0 = iv_add(yv0, iv_mul(ys1[j], vkj[0])); xv1 = iv_add(xv1, iv_mul(xs1[j], vkj[1]))
      zwt1 = iv_add(zwt1, iv_mul(zs1[j], wtkj[1])); ywt2 = iv_add(ywt2, iv_mul(ys1[j], wtkj[2]))
      xwt2 = iv_add(xwt2, iv_mul(xs1[j], wtkj[2])); xwt1 = iv_add(xwt1, iv_mul(xs1[j], wtkj[1]))
      vzw1 = iv_add(vzw1, iv_mul(vj[2], wskj[1])); vyw2 = iv_add(vyw2, iv_mul(vj[1], wskj[2]))
      vxw2 = iv_add(vxw2, iv_mul(vj[0], wskj[2])); vxw1 = iv_add(vxw1, iv_mul(vj[0], wskj[1]))
    dv1 = iv_sub(iv_sub(iv_sub(iv_mul_c(vmk[0], RHO), vmk[1]), zv0), xv2)
    dv2 = iv_sub(iv_add(yv0, xv1), iv_mul(BETA_IV, vmk[2]))
    dwt0 = iv_add(iv_sub(iv_add(iv_sub(iv_mul(M11_3, wtmk[0]), iv_mul_c(wtmk[1], RHO)), zwt1), ywt2), iv_sub(vzw1, vyw2))
    dwt1 = iv_sub(iv_sub(iv_add(iv_mul_c(wtmk[0], -SIGMA), iv_mul(M38_3, wtmk[1])), xwt2), vxw2)
    dwt2 = iv_add(iv_sub(xwt1, iv_mul_c(wtmk[2], 11.0)), vxw1)
    vs.append([iv_div_c(dv0, c), iv_div_c(dv1, c), iv_div_c(dv2, c)])
    wts.append([iv_div_c(dwt0, c), iv_div_c(dwt1, c), iv_div_c(dwt2, c)])
  return [[[(wts[k][i][0][m], wts[k][i][1][m]) for i in range(3)] for k in range(order + 1)] for m in range(m_cnt)]
def eval_taylor_vec(cs, h_iv, order):
  s = cs[order]
  for k in range(order - 1, -1, -1):
    s = [iv_add(cs[k][i], iv_mul(s[i], h_iv)) for i in range(3)]
  return s
def rough_enclosure_state(Y0, h_iv):
  assert np.all((h_iv[0] <= 0.0) & (h_iv[1] >= 0.0)), "0 not in h_iv"
  F0 = lorenz_f_iv(Y0[0], Y0[1], Y0[2])
  Y = [iv_add(Y0[i], iv_mul(h_iv, F0[i])) for i in range(3)]
  for i in range(3):
    rad = np.maximum(iv_rad(Y[i]), 1e-6)
    Y[i] = (rd_dn(Y[i][0] - 0.5 * rad), rd_up(Y[i][1] + 0.5 * rad))
  for _ in range(18):
    FY = lorenz_f_iv(Y[0], Y[1], Y[2])
    P = [iv_add(Y0[i], iv_mul(h_iv, FY[i])) for i in range(3)]
    ok = np.ones_like(Y0[0][0], dtype=bool)
    for i in range(3): ok &= (P[i][0] >= Y[i][0]) & (P[i][1] <= Y[i][1])
    if np.all(ok): return P
    for i in range(3):
      m = iv_mid(P[i]); rad = np.maximum(iv_rad(P[i]), 1e-6)
      Y[i] = (np.where(ok, Y[i][0], np.minimum(Y[i][0], rd_dn(m - 1.5 * rad))),
          np.where(ok, Y[i][1], np.maximum(Y[i][1], rd_up(m + 1.5 * rad))))
  raise RuntimeError("State rough enclosure failed")
def rough_enclosure_var(Yx, Yy, Yz, h_iv):
  assert np.all((h_iv[0] <= 0.0) & (h_iv[1] >= 0.0)), "0 not in h_iv"
  B = Yx[0].shape[0]
  lo_I = np.zeros((3, 3, B)); hi_I = np.zeros((3, 3, B))
  for i in range(3): lo_I[i, i] = 1.0; hi_I[i, i] = 1.0
  I3 = [(lo_I[i], hi_I[i]) for i in range(3)]
  M = [(lo_I[i] - 0.15, hi_I[i] + 0.15) for i in range(3)]
  Yx1 = (Yx[0][None, :], Yx[1][None, :]); Yy1 = (Yy[0][None, :], Yy[1][None, :])
  Yz1 = (Yz[0][None, :], Yz[1][None, :]); h1 = (h_iv[0][None, :], h_iv[1][None, :])
  for _ in range(20):
    dm = df_mul_vec(Yx1, Yy1, Yz1, M)
    P = [iv_add(I3[i], iv_mul(h1, dm[i])) for i in range(3)]
    ok = np.ones((3, B), dtype=bool)
    for i in range(3): ok &= (P[i][0] >= M[i][0]) & (P[i][1] <= M[i][1])
    ok_b = np.all(ok, axis=0)
    if np.all(ok_b):
      return [[(P[i][0][j], P[i][1][j]) for j in range(3)] for i in range(3)]
    ok3 = ok_b[None, :]
    for i in range(3):
      m = iv_mid(P[i]); rad = np.maximum(iv_rad(P[i]), 1e-5)
      M[i] = (np.where(ok3, M[i][0], np.minimum(M[i][0], rd_dn(m - 1.6 * rad))),
          np.where(ok3, M[i][1], np.maximum(M[i][1], rd_up(m + 1.6 * rad))))
  raise RuntimeError("Var rough enclosure failed")
def solve_lin_enc(B, u0, rhs_fn, h_iv, min_rad=1e-5):
  assert np.all((h_iv[0] <= 0.0) & (h_iv[1] >= 0.0)), "0 not in h_iv"
  du0 = rhs_fn(u0)
  U = [iv_add(u0[i], iv_mul(h_iv, du0[i])) for i in range(3)]
  for i in range(3):
    rad = np.maximum(iv_rad(U[i]), min_rad)
    U[i] = (rd_dn(U[i][0] - 0.5*rad), rd_up(U[i][1] + 0.5*rad))
  for _ in range(20):
    dU = rhs_fn(U)
    P = [iv_add(u0[i], iv_mul(h_iv, dU[i])) for i in range(3)]
    ok = np.ones(B, dtype=bool)
    for i in range(3): ok &= (P[i][0] >= U[i][0]) & (P[i][1] <= U[i][1])
    if np.all(ok): return P
    for i in range(3):
      m = iv_mid(P[i]); rad = np.maximum(iv_rad(P[i]), min_rad)
      U[i] = (np.where(ok, U[i][0], np.minimum(U[i][0], rd_dn(m - 1.6*rad))),
          np.where(ok, U[i][1], np.maximum(U[i][1], rd_up(m + 1.6*rad))))
  raise RuntimeError("Lin rough enclosure failed")
def m_cross_taylor4(Yr_box, Y_cross, dt_iv):
  dt_span = (np.minimum(0.0, dt_iv[0]), np.maximum(0.0, dt_iv[1]))
  xs_c, ys_c, zs_c = taylor_coeffs_state(Yr_box[0], Yr_box[1], Yr_box[2], 3)
  Ms_c = taylor_coeffs_var(xs_c, ys_c, zs_c, 3)
  M_enc = rough_enclosure_var(Y_cross[0], Y_cross[1], Y_cross[2], dt_span)
  xs_ce, ys_ce, zs_ce = taylor_coeffs_state(Y_cross[0], Y_cross[1], Y_cross[2], 3)
  Ms_ce = taylor_coeffs_var(xs_ce, ys_ce, zs_ce, 4, M0=M_enc)
  dt4 = iv_mul(iv_mul(dt_iv, dt_iv), iv_mul(dt_iv, dt_iv))
  M_out = [[None]*3 for _ in range(3)]
  for i in range(3):
    for j in range(3):
      s = Ms_c[3][i][j]
      for k in range(2, -1, -1): s = iv_add(Ms_c[k][i][j], iv_mul(s, dt_iv))
      M_out[i][j] = iv_add(s, iv_mul(Ms_ce[4][i][j], dt4))
  return M_out, M_enc
def lohner_step(st, h_arr, order=8):
  m, Q, r = st["m"], st["Q"], st["r"]
  B = m.shape[0]
  ov = 3 if st.get("Qw") is None else (5 if order <= 8 else 6)
  h_iv = (h_arr, h_arr); h_span = (np.zeros(B), h_arr)
  Q_iv = iv_Q(Q)
  Y0 = [iv_add((m[:, i], m[:, i]), mat_vec(Q_iv, r)[i]) for i in range(3)]
  Y_enc = rough_enclosure_state(Y0, h_span)
  xs_m, ys_m, zs_m = taylor_coeffs_state((m[:,0],m[:,0]), (m[:,1],m[:,1]), (m[:,2],m[:,2]), order)
  xm, ym, zm = xs_m[order], ys_m[order], zs_m[order]
  for k in range(order - 1, -1, -1):
    xm = iv_add(xs_m[k], iv_mul(xm, h_iv)); ym = iv_add(ys_m[k], iv_mul(ym, h_iv)); zm = iv_add(zs_m[k], iv_mul(zm, h_iv))
  xs_e, ys_e, zs_e = taylor_coeffs_state(Y_enc[0], Y_enc[1], Y_enc[2], order + 1)
  hp = [iv_1(B)]
  for _ in range(order + 1): hp.append(iv_mul(hp[-1], h_iv))
  h_p1 = hp[order + 1]; h_pv1 = hp[ov + 1]
  xm_full = iv_add(xm, iv_mul(xs_e[order+1], h_p1))
  ym_full = iv_add(ym, iv_mul(ys_e[order+1], h_p1))
  zm_full = iv_add(zm, iv_mul(zs_e[order+1], h_p1))
  m_next = np.stack([iv_mid(xm_full), iv_mid(ym_full), iv_mid(zm_full)], axis=1)
  z_rem = [iv_sub(xm_full, (m_next[:,0],m_next[:,0])), iv_sub(ym_full, (m_next[:,1],m_next[:,1])), iv_sub(zm_full, (m_next[:,2],m_next[:,2]))]
  xs_y, ys_y, zs_y = taylor_coeffs_state(Y0[0], Y0[1], Y0[2], ov)
  Ms_y = taylor_coeffs_var(xs_y, ys_y, zs_y, ov, raw=True)
  h1_iv = (h_arr[None, :], h_arr[None, :]); hpv1_3 = (h_pv1[0][None, :], h_pv1[1][None, :])
  J_rows = list(Ms_y[ov])
  for k in range(ov - 1, -1, -1):
    for i in range(3): J_rows[i] = iv_add(Ms_y[k][i], iv_mul(J_rows[i], h1_iv))
  M_enc = rough_enclosure_var(Y_enc[0], Y_enc[1], Y_enc[2], h_span)
  Ms_e = taylor_coeffs_var(xs_e[:ov+2], ys_e[:ov+2], zs_e[:ov+2], ov + 1, M0=M_enc, raw=True)
  for i in range(3): J_rows[i] = iv_add(J_rows[i], iv_mul(Ms_e[ov+1][i], hpv1_3))
  J_step = [[(J_rows[i][0][j], J_rows[i][1][j]) for j in range(3)] for i in range(3)]
  JQ = mat_mul(J_step, Q_iv)
  JQ_mid = np.zeros((B, 3, 3))
  for i in range(3):
    for j in range(3): JQ_mid[:, i, j] = iv_mid(JQ[i][j])
  r_rads = np.stack([iv_rad(r[j]) for j in range(3)], axis=1)
  perm = np.argsort(-(np.linalg.norm(JQ_mid, axis=1) * (r_rads + 1e-12)), axis=1)
  Q_next, _ = np.linalg.qr(np.take_along_axis(JQ_mid, perm[:, None, :], axis=2))
  Q_next_inv = mat3_inv_point(Q_next)
  Q_next_inv_JQ = mat_mul(Q_next_inv, JQ)
  r_next = [iv_add(mat_vec(Q_next_inv_JQ, r)[i], mat_vec(Q_next_inv, z_rem)[i]) for i in range(3)]
  out = {"m": m_next, "Q": Q_next, "r": r_next}
  if st.get("rc") is not None:
    out["rc"] = [iv_add(mat_vec(Q_next_inv_JQ, st["rc"])[i], mat_vec(Q_next_inv, z_rem)[i]) for i in range(3)]
  if st.get("Qw") is not None:
    Cof_J = mat3_cofactor(J_step)
    Qw = st["Qw"]; Wc = st["Wc"]
    Qw_iv = iv_Q(Qw)
    CJQw = mat_mul(Cof_J, Qw_iv)
    CJQw_m = np.zeros((B, 3, 3))
    for i in range(3):
      for j in range(3): CJQw_m[:, i, j] = iv_mid(CJQw[i][j])
    Qw_next, _ = np.linalg.qr(CJQw_m)
    Qw_next_inv = mat3_inv_point(Qw_next)
    Qw_next_inv_CJQw = mat_mul(Qw_next_inv, CJQw)
    out["Qw"] = Qw_next; out["Wc"] = mat_mul(Qw_next_inv_CJQw, Wc)
    if st.get("Qv") is not None:
      has_f = st.get("Qvf") is not None
      Qv_list = [st["Qv"]] + ([st["Qvf"]] if has_f else [])
      vc_list = [st["vc"]] + ([st["vfc"]] if has_f else [])
      wtc_list = [st["wtc"]] + ([st["wtsc"]] if has_f else [])
      v_curs = []; Qv_nexts = []; vc_nexts = []
      for Qv, vc in zip(Qv_list, vc_list):
        Qv_iv = iv_Q(Qv)
        v_curs.append(mat_vec(Qv_iv, vc))
        JQv = mat_mul(J_step, Qv_iv)
        JQv_m = np.zeros((B, 3, 3))
        for i in range(3):
          for j in range(3): JQv_m[:, i, j] = iv_mid(JQv[i][j])
        Qvn, _ = np.linalg.qr(JQv_m)
        Qv_nexts.append(Qvn)
        vc_nexts.append(mat_vec(mat_mul(mat3_inv_point(Qvn), JQv), vc))
      W0_cur = mat_mul(Qw_iv, Wc); w0_cur = [W0_cur[i][0] for i in range(3)]
      z0_vec = [iv_0(B) for _ in range(3)]
      wt_cs_list = taylor_coeffs_wt(xs_y, ys_y, zs_y, v_curs, w0_cur, [z0_vec]*len(v_curs), ov)
      V_encs = [mat_vec(M_enc, vc_) for vc_ in v_curs]
      W_enc = mat_vec(mat3_cofactor(M_enc), w0_cur)
      WT_encs = []
      for V_e in V_encs:
        forc = dB_v_mul_w(V_e, W_enc)
        WT_encs.append(solve_lin_enc(B, z0_vec, lambda U, f=forc: [iv_add(B_mul_vec(Y_enc[0],Y_enc[1],Y_enc[2],U)[i], f[i]) for i in range(3)], h_span))
      wt_e_list = taylor_coeffs_wt(xs_e[:ov+2], ys_e[:ov+2], zs_e[:ov+2], V_encs, W_enc, WT_encs, ov + 1)
      wtc_nexts = []
      for m_i in range(len(v_curs)):
        wtp = [iv_add(eval_taylor_vec(wt_cs_list[m_i], h_iv, ov)[i], iv_mul(wt_e_list[m_i][ov+1][i], h_pv1)) for i in range(3)]
        wtc_nexts.append([iv_add(mat_vec(Qw_next_inv_CJQw, wtc_list[m_i])[i], mat_vec(Qw_next_inv, wtp)[i]) for i in range(3)])
      out["Qv"] = Qv_nexts[0]; out["vc"] = vc_nexts[0]; out["wtc"] = wtc_nexts[0]
      if has_f:
        out["Qvf"] = Qv_nexts[1]; out["vfc"] = vc_nexts[1]; out["wtsc"] = wtc_nexts[1]
  return out, Y_enc
def slice_st(st, idx):
  res = {"m": st["m"][idx], "Q": st["Q"][idx], "r": [(st["r"][i][0][idx], st["r"][i][1][idx]) for i in range(3)]}
  if st.get("rc") is not None: res["rc"] = [(st["rc"][i][0][idx], st["rc"][i][1][idx]) for i in range(3)]
  if st.get("Qw") is not None:
    res["Qw"] = st["Qw"][idx]; nc = len(st["Wc"][0])
    res["Wc"] = [[(st["Wc"][i][j][0][idx], st["Wc"][i][j][1][idx]) for j in range(nc)] for i in range(3)]
  if st.get("Qv") is not None:
    res["Qv"] = st["Qv"][idx]
    res["vc"] = [(st["vc"][i][0][idx], st["vc"][i][1][idx]) for i in range(3)]
    res["wtc"] = [(st["wtc"][i][0][idx], st["wtc"][i][1][idx]) for i in range(3)]
  if st.get("Qvf") is not None:
    res["Qvf"] = st["Qvf"][idx]
    res["vfc"] = [(st["vfc"][i][0][idx], st["vfc"][i][1][idx]) for i in range(3)]
    res["wtsc"] = [(st["wtsc"][i][0][idx], st["wtsc"][i][1][idx]) for i in range(3)]
  return res
def init_qr(vec, B):
  Qq = np.zeros((B, 3, 3))
  for b in range(B):
    A = np.eye(3); A[:, 0] = [iv_mid(vec[i])[b] for i in range(3)]
    Qq[b], _ = np.linalg.qr(A)
  return Qq
def integrate_to_z_down(st0, z_tgt=27.0, must_rise_above=True, order=8, check_no_z27_after0=False, max_steps=600):
  B = st0["m"].shape[0]
  has_W = st0.get("Qw") is not None; has_2nd = st0.get("Qv") is not None
  has_fib = st0.get("Qvf") is not None; has_rc = st0.get("rc") is not None
  nc = len(st0["Wc"][0]) if has_W else 0
  st = st0; t_iv = iv_0(B)
  phase = np.zeros(B, dtype=np.int32) if must_rise_above else np.ones(B, dtype=np.int32)
  orig_idx = np.arange(B)
  def za(): return iv_0(B)
  out = {k: za() for k in ["hu","hs","tau","dt","du_off","ds_off"]}
  out.update({"u0": np.zeros(B), "s0": np.zeros(B), "mr": np.zeros((B,3)), "Qr": np.zeros((B,3,3)),
        "PU": [za() for _ in range(3)], "PS": [za() for _ in range(3)], "r": [za() for _ in range(3)],
        "Yc": [za() for _ in range(3)], "F": [za() for _ in range(3)]})
  if has_rc: out["hcu"], out["hcs"] = za(), za()
  if has_W:
    out["W"] = [[za() for _ in range(nc)] for _ in range(3)]
    out["CQw"] = [[za() for _ in range(3)] for _ in range(3)]
    out["Wc_hit"] = [[za() for _ in range(nc)] for _ in range(3)]
  if has_2nd:
    for k in ["du","ds","d2u","d2s","curv"]: out[k] = za()
    out["vhit"] = [za() for _ in range(3)]; out["W_tot"] = [za() for _ in range(3)]
    out["vh_raw"] = [za() for _ in range(3)]; out["wth_raw"] = [za() for _ in range(3)]
  if has_fib:
    out["d2u_s"], out["d2s_s"] = za(), za()
    out["wtsc_hit"] = [za() for _ in range(3)]
    out["wtp_s"] = [za() for _ in range(3)]
    out["Bh_wh"] = [za() for _ in range(3)]
    out["dtau_s"], out["dFz_s"] = za(), za()
  done_count = 0
  for step in range(max_steps):
    if len(orig_idx) == 0: break
    m, Q, r = st["m"], st["Q"], st["r"]; n_act = len(orig_idx)
    Q_iv = iv_Q(Q)
    Y_cur = [iv_add((m[:, i], m[:, i]), mat_vec(Q_iv, r)[i]) for i in range(3)]
    F_cur = lorenz_f_iv(Y_cur[0], Y_cur[1], Y_cur[2])
    if must_rise_above:
      phase = np.where((phase == 0) & (Y_cur[2][0] > z_tgt + 0.5), 1, phase)
    sp = np.sqrt(iv_mid(F_cur[0])**2 + iv_mid(F_cur[1])**2 + iv_mid(F_cur[2])**2)
    h_arr = np.clip(0.38 / np.maximum(sp, 1.0), 0.003, 0.020)
    near = (phase == 1) & (F_cur[2][1] < -0.5) & (Y_cur[2][0] - z_tgt < 2.2 * h_arr * np.abs(iv_mid(F_cur[2])))
    if np.any(near):
      ni = np.where(near)[0]; fz_mid = np.abs(iv_mid(F_cur[2])[ni])
      ready = (m[ni, 2] <= z_tgt + 0.0015 * fz_mid) & (Y_cur[2][1][ni] >= z_tgt - 0.01 * fz_mid)
      not_r = ni[~ready]
      if len(not_r) > 0:
        h_arr[not_r] = np.minimum(h_arr[not_r], np.clip((m[not_r, 2] - z_tgt)/np.abs(iv_mid(F_cur[2])[not_r]), 0.0002, 0.020))
      if np.any(ready):
        ri = ni[ready]; st_r = slice_st(st, ri); nr = len(ri)
        mr, Qr, rr = st_r["m"], st_r["Q"], st_r["r"]
        Qr_iv = iv_Q(Qr)
        Yr = [iv_add((mr[:, i], mr[:, i]), mat_vec(Qr_iv, rr)[i]) for i in range(3)]
        dt_win = np.maximum(0.001, rd_up(np.maximum(0.0, Yr[2][1]-z_tgt)/(-F_cur[2][1][ri])*1.35 + 0.001))
        dt_lo_w = np.minimum(-0.0005, rd_dn(np.minimum(0.0, Yr[2][0]-z_tgt)/(-F_cur[2][1][ri])*1.35 - 0.001))
        Y_cr = rough_enclosure_state(Yr, (dt_lo_w, dt_win))
        F_cr = lorenz_f_iv(Y_cr[0], Y_cr[1], Y_cr[2])
        assert np.all(F_cr[2][1] < 0.0), "Fz not < 0 at z_tgt"
        dt_iv = iv_div(iv_sub(Yr[2], iv_full(nr, z_tgt)), iv_neg(F_cr[2]))
        assert np.all((dt_iv[0] >= dt_lo_w) & (dt_iv[1] <= dt_win))
        dt_m = iv_mid(dt_iv).copy()
        xsm, ysm, zsm = taylor_coeffs_state((mr[:,0],mr[:,0]), (mr[:,1],mr[:,1]), (mr[:,2],mr[:,2]), 4)
        for _ in range(4):
          zv = iv_mid(zsm[4])
          for k in range(3,-1,-1): zv = iv_mid(zsm[k]) + zv*dt_m
          dzv = iv_mid(zsm[4])*4.0
          for k in range(3,0,-1): dzv = iv_mid(zsm[k])*k + dzv*dt_m
          dt_m = np.clip(dt_m - (zv - z_tgt)/dzv, dt_lo_w, dt_win)
        dt_m_iv = (dt_m, dt_m)
        xs_c, ys_c, zs_c = taylor_coeffs_state(Yr[0], Yr[1], Yr[2], 3)
        xs_ce, ys_ce, zs_ce = taylor_coeffs_state(Y_cr[0], Y_cr[1], Y_cr[2], 4)
        dt_span = (np.minimum(0.0, dt_iv[0]), np.maximum(0.0, dt_iv[1]))
        M_m, _ = m_cross_taylor4(Yr, Y_cr, dt_m_iv)
        dt4_m = iv_mul(iv_mul(dt_m_iv, dt_m_iv), iv_mul(dt_m_iv, dt_m_iv))
        xm_h = iv_add(eval_taylor_vec([[xsm[k], ysm[k], zsm[k]] for k in range(4)], dt_m_iv, 3)[0], iv_mul(xs_ce[4], dt4_m))
        ym_h = iv_add(eval_taylor_vec([[xsm[k], ysm[k], zsm[k]] for k in range(4)], dt_m_iv, 3)[1], iv_mul(ys_ce[4], dt4_m))
        zm_h = iv_add(eval_taylor_vec([[xsm[k], ysm[k], zsm[k]] for k in range(4)], dt_m_iv, 3)[2], iv_mul(zs_ce[4], dt4_m))
        MQ = mat_mul(M_m, Qr_iv)
        Ym_box = [iv_add(xm_h, mat_vec(MQ, rr)[0]), iv_add(ym_h, mat_vec(MQ, rr)[1]), iv_add(zm_h, mat_vec(MQ, rr)[2])]
        dt_rem = iv_div(iv_sub(Ym_box[2], iv_full(nr, z_tgt)), iv_neg(F_cr[2]))
        dt_iv_ref = iv_add(dt_m_iv, dt_rem)
        dt_iv = iv_check((np.maximum(dt_iv[0], dt_iv_ref[0]), np.minimum(dt_iv[1], dt_iv_ref[1])))
        dt_rem_tight = iv_sub(dt_iv, dt_m_iv)
        Y_ref = rough_enclosure_state(Ym_box, (np.minimum(0.0, dt_rem_tight[0]), np.maximum(0.0, dt_rem_tight[1])))
        F_ref = lorenz_f_iv(Y_ref[0], Y_ref[1], Y_ref[2])
        assert np.all(F_ref[2][1] < 0.0)
        M_cr, M_enc_cr = m_cross_taylor4(Yr, Y_cr, dt_iv)
        dt4 = iv_mul(iv_mul(dt_iv, dt_iv), iv_mul(dt_iv, dt_iv))
        fx_fz = iv_div(F_ref[0], F_ref[2]); fy_fz = iv_div(F_ref[1], F_ref[2])
        dz0 = iv_sub(zm_h, iv_full(nr, z_tgt))
        xh_0 = iv_sub(xm_h, iv_mul(fx_fz, dz0)); yh_0 = iv_sub(ym_h, iv_mul(fy_fz, dz0))
        u0_iv = iv_mul_c(iv_add(xh_0, yh_0), 0.5); s0_iv = iv_mul_c(iv_sub(xh_0, yh_0), 0.5)
        u0_pt = iv_mid(u0_iv); s0_pt = iv_mid(s0_iv)
        du_off = iv_sub(u0_iv, (u0_pt, u0_pt)); ds_off = iv_sub(s0_iv, (s0_pt, s0_pt))
        PU, PS = [], []; hu_iv, hs_iv = u0_iv, s0_iv
        if has_rc: rcr = st_r["rc"]; hcu_iv, hcs_iv = u0_iv, s0_iv
        for j in range(3):
          px_j = iv_sub(MQ[0][j], iv_mul(fx_fz, MQ[2][j]))
          py_j = iv_sub(MQ[1][j], iv_mul(fy_fz, MQ[2][j]))
          pu_j = iv_mul_c(iv_add(px_j, py_j), 0.5); ps_j = iv_mul_c(iv_sub(px_j, py_j), 0.5)
          PU.append(pu_j); PS.append(ps_j)
          hu_iv = iv_add(hu_iv, iv_mul(pu_j, rr[j])); hs_iv = iv_add(hs_iv, iv_mul(ps_j, rr[j]))
          if has_rc:
            hcu_iv = iv_add(hcu_iv, iv_mul(pu_j, rcr[j])); hcs_iv = iv_add(hcs_iv, iv_mul(ps_j, rcr[j]))
        xh_box = iv_add(hu_iv, hs_iv); yh_box = iv_sub(hu_iv, hs_iv); zh_box = iv_full(nr, z_tgt)
        Fh = lorenz_f_iv(xh_box, yh_box, zh_box)
        oi = orig_idx[ri]
        for k, val in [("hu",hu_iv),("hs",hs_iv),("tau",iv_add((t_iv[0][ri],t_iv[1][ri]),dt_iv)),
                 ("dt",dt_iv),("du_off",du_off),("ds_off",ds_off)]:
          out[k][0][oi], out[k][1][oi] = val
        out["u0"][oi] = u0_pt; out["s0"][oi] = s0_pt; out["mr"][oi] = mr; out["Qr"][oi] = Qr
        for j in range(3):
          out["PU"][j][0][oi], out["PU"][j][1][oi] = PU[j]
          out["PS"][j][0][oi], out["PS"][j][1][oi] = PS[j]
          out["r"][j][0][oi], out["r"][j][1][oi] = rr[j]
          out["Yc"][j][0][oi], out["Yc"][j][1][oi] = Y_cr[j]
          out["F"][j][0][oi], out["F"][j][1][oi] = Fh[j]
        if has_rc:
          out["hcu"][0][oi], out["hcu"][1][oi] = hcu_iv
          out["hcs"][0][oi], out["hcs"][1][oi] = hcs_iv
        if has_W:
          Cof_cr = mat3_cofactor(M_cr)
          Qw_r = st_r["Qw"]; Wc_r = st_r["Wc"]
          Qw_r_iv = iv_Q(Qw_r)
          CQw = mat_mul(Cof_cr, Qw_r_iv); W_hit = mat_mul(CQw, Wc_r)
          for i in range(3):
            for j in range(nc):
              out["W"][i][j][0][oi], out["W"][i][j][1][oi] = W_hit[i][j]
              out["Wc_hit"][i][j][0][oi], out["Wc_hit"][i][j][1][oi] = Wc_r[i][j]
            for j in range(3):
              out["CQw"][i][j][0][oi], out["CQw"][i][j][1][oi] = CQw[i][j]
          if has_2nd:
            Qv_list = [st_r["Qv"]] + ([st_r["Qvf"]] if has_fib else [])
            vc_list = [st_r["vc"]] + ([st_r["vfc"]] if has_fib else [])
            wtc_list = [st_r["wtc"]] + ([st_r["wtsc"]] if has_fib else [])
            vb_list = []; vh_list = []
            for Qv_, vc_ in zip(Qv_list, vc_list):
              Qv_iv_ = iv_Q(Qv_)
              vb_list.append(mat_vec(Qv_iv_, vc_))
              vh_list.append(mat_vec(mat_mul(M_cr, Qv_iv_), vc_))
            wb0 = mat_vec(Qw_r_iv, [Wc_r[i][0] for i in range(3)])
            z0_nr = [iv_0(nr) for _ in range(3)]
            wt_cs_l = taylor_coeffs_wt(xs_c, ys_c, zs_c, vb_list, wb0, [z0_nr]*len(vb_list), 3)
            V_ebs = [mat_vec(M_enc_cr, vb_) for vb_ in vb_list]
            W_eb = mat_vec(mat3_cofactor(M_enc_cr), wb0)
            WT_ebs = []
            for V_e in V_ebs:
              fc_ = dB_v_mul_w(V_e, W_eb)
              WT_ebs.append(solve_lin_enc(nr, z0_nr, lambda U, f=fc_: [iv_add(B_mul_vec(Y_cr[0],Y_cr[1],Y_cr[2],U)[i], f[i]) for i in range(3)], dt_span))
            wt_e_l = taylor_coeffs_wt(xs_ce, ys_ce, zs_ce, V_ebs, W_eb, WT_ebs, 4)
            wh = [W_hit[i][0] for i in range(3)]
            Bh_wh = B_mul_vec(xh_box, yh_box, zh_box, wh)
            du_iv = iv_div(iv_sub(wh[0], wh[1]), iv_mul_c(Fh[2], 2.0))
            ds_iv = iv_div(iv_neg(iv_add(wh[0], wh[1])), iv_mul_c(Fh[2], 2.0))
            for m_i in range(len(vb_list)):
              wtp = [iv_add(eval_taylor_vec(wt_cs_l[m_i], dt_iv, 3)[i], iv_mul(wt_e_l[m_i][4][i], dt4)) for i in range(3)]
              wth = [iv_add(mat_vec(CQw, wtc_list[m_i])[i], wtp[i]) for i in range(3)]
              dtau_i = iv_div(iv_neg(vh_list[m_i][2]), Fh[2])
              W_tot = [iv_add(wth[i], iv_mul(Bh_wh[i], dtau_i)) for i in range(3)]
              vhit = [iv_add(vh_list[m_i][i], iv_mul(Fh[i], dtau_i)) for i in range(3)]
              dFz = iv_add(iv_mul(yh_box, vhit[0]), iv_mul(xh_box, vhit[1]))
              d2u_i = iv_div(iv_sub(iv_sub(W_tot[0], W_tot[1]), iv_mul_c(iv_mul(du_iv, dFz), 2.0)), iv_mul_c(Fh[2], 2.0))
              d2s_i = iv_div(iv_sub(iv_neg(iv_add(W_tot[0], W_tot[1])), iv_mul_c(iv_mul(ds_iv, dFz), 2.0)), iv_mul_c(Fh[2], 2.0))
              if m_i == 0:
                cw0 = [Wc_r[i][0] for i in range(3)]
                cw_x_cwt = [iv_sub(iv_mul(cw0[1], wtc_list[0][2]), iv_mul(cw0[2], wtc_list[0][1])),
                      iv_sub(iv_mul(cw0[2], wtc_list[0][0]), iv_mul(cw0[0], wtc_list[0][2])),
                      iv_sub(iv_mul(cw0[0], wtc_list[0][1]), iv_mul(cw0[1], wtc_list[0][0]))]
                cross_z = iv_add(iv_add(mat_vec(mat3_cofactor(CQw), cw_x_cwt)[2],
                            iv_sub(iv_mul(wh[0], wtp[1]), iv_mul(wh[1], wtp[0]))),
                         iv_mul(dtau_i, iv_sub(iv_mul(wh[0], Bh_wh[1]), iv_mul(wh[1], Bh_wh[0]))))
                curv_iv = iv_div(iv_div(iv_neg(cross_z), iv_mul_c(iv_mul(Fh[2], Fh[2]), 2.0)),
                         iv_mul(du_iv, iv_mul(du_iv, du_iv)))
                out["du"][0][oi], out["du"][1][oi] = du_iv
                out["ds"][0][oi], out["ds"][1][oi] = ds_iv
                out["d2u"][0][oi], out["d2u"][1][oi] = d2u_i
                out["d2s"][0][oi], out["d2s"][1][oi] = d2s_i
                out["curv"][0][oi], out["curv"][1][oi] = curv_iv
                for i in range(3):
                  out["vhit"][i][0][oi], out["vhit"][i][1][oi] = vhit[i]
                  out["W_tot"][i][0][oi], out["W_tot"][i][1][oi] = W_tot[i]
                  out["vh_raw"][i][0][oi], out["vh_raw"][i][1][oi] = vh_list[0][i]
                  out["wth_raw"][i][0][oi], out["wth_raw"][i][1][oi] = wth[i]
              else:
                out["d2u_s"][0][oi], out["d2u_s"][1][oi] = d2u_i
                out["d2s_s"][0][oi], out["d2s_s"][1][oi] = d2s_i
                out["dtau_s"][0][oi], out["dtau_s"][1][oi] = dtau_i
                out["dFz_s"][0][oi], out["dFz_s"][1][oi] = dFz
                for i in range(3):
                  out["wtsc_hit"][i][0][oi], out["wtsc_hit"][i][1][oi] = wtc_list[1][i]
                  out["wtp_s"][i][0][oi], out["wtp_s"][i][1][oi] = wtp[i]
                  out["Bh_wh"][i][0][oi], out["Bh_wh"][i][1][oi] = Bh_wh[i]
        done_count += nr
        keep = np.ones(n_act, dtype=bool); keep[ri] = False
        if not np.any(keep): break
        st = slice_st(st, keep); t_iv = (t_iv[0][keep], t_iv[1][keep])
        phase = phase[keep]; orig_idx = orig_idx[keep]; h_arr = h_arr[keep]
    st, Y_enc = lohner_step(st, h_arr, order=order)
    t_iv = iv_add(t_iv, (h_arr, h_arr))
    if check_no_z27_after0 and step >= 1:
      assert np.all(Y_enc[2][1] < 27.0), "Returned to z>=27 prematurely!"
  assert done_count == B, f"Only {done_count}/{B} reached z={z_tgt}"
  return out
def integrate_to_x_up(st0, x_tgt=1.0, order=8, max_steps=600):
  """Integrate Stage A to upward crossing of {x = x_tgt} with 2-form + 2nd-var (and optional fiber 2nd-var)."""
  B = st0["m"].shape[0]; st = st0
  has_fib = "Qvf" in st0
  t_iv = iv_0(B); phase = np.zeros(B, dtype=np.int32); orig_idx = np.arange(B)
  def za(): return iv_0(B)
  out = {k: za() for k in ["hy","hz","tau","dy_off","dz_off","dz","dy","d2z","d2y","curv_x"]}
  out.update({"y0": np.zeros(B), "z0": np.zeros(B), "PY": [za() for _ in range(3)], "PZ": [za() for _ in range(3)],
        "r": [za() for _ in range(3)], "F": [za() for _ in range(3)], "W": [[za() for _ in range(2)] for _ in range(3)],
        "CQw": [[za() for _ in range(3)] for _ in range(3)], "Wc_hit": [[za() for _ in range(2)] for _ in range(3)]})
  if has_fib:
    out["d2z_s"], out["d2y_s"] = za(), za()
  done_count = 0
  for step in range(max_steps):
    if len(orig_idx) == 0: break
    m, Q, r = st["m"], st["Q"], st["r"]; n_act = len(orig_idx)
    Q_iv = iv_Q(Q)
    Y_cur = [iv_add((m[:, i], m[:, i]), mat_vec(Q_iv, r)[i]) for i in range(3)]
    F_cur = lorenz_f_iv(Y_cur[0], Y_cur[1], Y_cur[2])
    phase = np.where((phase == 0) & (Y_cur[0][1] < 0.75), 1, phase)
    sp = np.sqrt(iv_mid(F_cur[0])**2 + iv_mid(F_cur[1])**2 + iv_mid(F_cur[2])**2)
    h_arr = np.clip(0.35 / np.maximum(sp, 1.0), 0.003, 0.018)
    near = (phase == 1) & (F_cur[0][0] > 1.0) & (x_tgt - Y_cur[0][1] < 2.2 * h_arr * iv_mid(F_cur[0]))
    if np.any(near):
      ni = np.where(near)[0]; fx_mid = iv_mid(F_cur[0])[ni]
      ready = (m[ni, 0] >= x_tgt - 0.0015 * fx_mid) & (Y_cur[0][0][ni] <= x_tgt + 0.01 * fx_mid)
      not_r = ni[~ready]
      if len(not_r) > 0:
        h_arr[not_r] = np.minimum(h_arr[not_r], np.clip((x_tgt - m[not_r, 0])/iv_mid(F_cur[0])[not_r], 0.0002, 0.018))
      if np.any(ready):
        ri = ni[ready]; st_r = slice_st(st, ri); nr = len(ri)
        mr, Qr, rr = st_r["m"], st_r["Q"], st_r["r"]
        Qr_iv = iv_Q(Qr)
        Yr = [iv_add((mr[:,i], mr[:,i]), mat_vec(Qr_iv, rr)[i]) for i in range(3)]
        dt_win = np.maximum(0.001, rd_up(np.maximum(0.0, x_tgt - Yr[0][0])/F_cur[0][0][ri]*1.35 + 0.001))
        dt_lo_w = np.minimum(-0.0005, rd_dn(np.minimum(0.0, x_tgt - Yr[0][1])/F_cur[0][0][ri]*1.35 - 0.001))
        Y_cr = rough_enclosure_state(Yr, (dt_lo_w, dt_win))
        F_cr = lorenz_f_iv(Y_cr[0], Y_cr[1], Y_cr[2])
        assert np.all(F_cr[0][0] > 0.0)
        dt_iv = iv_div(iv_sub(iv_full(nr, x_tgt), Yr[0]), F_cr[0])
        assert np.all((dt_iv[0] >= dt_lo_w) & (dt_iv[1] <= dt_win))
        dt_m = iv_mid(dt_iv).copy()
        xsm, ysm, zsm = taylor_coeffs_state((mr[:,0],mr[:,0]), (mr[:,1],mr[:,1]), (mr[:,2],mr[:,2]), 4)
        for _ in range(4):
          xv = iv_mid(xsm[4])
          for k in range(3,-1,-1): xv = iv_mid(xsm[k]) + xv*dt_m
          dxv = iv_mid(xsm[4])*4.0
          for k in range(3,0,-1): dxv = iv_mid(xsm[k])*k + dxv*dt_m
          dt_m = np.clip(dt_m - (xv - x_tgt)/dxv, dt_lo_w, dt_win)
        dt_m_iv = (dt_m, dt_m)
        xs_c, ys_c, zs_c = taylor_coeffs_state(Yr[0], Yr[1], Yr[2], 3)
        xs_ce, ys_ce, zs_ce = taylor_coeffs_state(Y_cr[0], Y_cr[1], Y_cr[2], 4)
        dt_span = (np.minimum(0.0, dt_iv[0]), np.maximum(0.0, dt_iv[1]))
        M_m, _ = m_cross_taylor4(Yr, Y_cr, dt_m_iv)
        dt4_m = iv_mul(iv_mul(dt_m_iv, dt_m_iv), iv_mul(dt_m_iv, dt_m_iv))
        xm_h = iv_add(eval_taylor_vec([[xsm[k], ysm[k], zsm[k]] for k in range(4)], dt_m_iv, 3)[0], iv_mul(xs_ce[4], dt4_m))
        ym_h = iv_add(eval_taylor_vec([[xsm[k], ysm[k], zsm[k]] for k in range(4)], dt_m_iv, 3)[1], iv_mul(ys_ce[4], dt4_m))
        zm_h = iv_add(eval_taylor_vec([[xsm[k], ysm[k], zsm[k]] for k in range(4)], dt_m_iv, 3)[2], iv_mul(zs_ce[4], dt4_m))
        MQ = mat_mul(M_m, Qr_iv)
        Ym_box = [iv_add(xm_h, mat_vec(MQ, rr)[0]), iv_add(ym_h, mat_vec(MQ, rr)[1]), iv_add(zm_h, mat_vec(MQ, rr)[2])]
        dt_rem = iv_div(iv_sub(iv_full(nr, x_tgt), Ym_box[0]), F_cr[0])
        dt_iv_ref = iv_add(dt_m_iv, dt_rem)
        dt_iv = iv_check((np.maximum(dt_iv[0], dt_iv_ref[0]), np.minimum(dt_iv[1], dt_iv_ref[1])))
        dt_rem_tight = iv_sub(dt_iv, dt_m_iv)
        Y_ref = rough_enclosure_state(Ym_box, (np.minimum(0.0, dt_rem_tight[0]), np.maximum(0.0, dt_rem_tight[1])))
        F_ref = lorenz_f_iv(Y_ref[0], Y_ref[1], Y_ref[2])
        assert np.all(F_ref[0][0] > 0.0)
        M_cr, M_enc_cr = m_cross_taylor4(Yr, Y_cr, dt_iv)
        dt4 = iv_mul(iv_mul(dt_iv, dt_iv), iv_mul(dt_iv, dt_iv))
        fy_fx = iv_div(F_ref[1], F_ref[0]); fz_fx = iv_div(F_ref[2], F_ref[0])
        dx0 = iv_sub(iv_full(nr, x_tgt), xm_h)
        y0_iv = iv_add(ym_h, iv_mul(fy_fx, dx0)); z0_iv = iv_add(zm_h, iv_mul(fz_fx, dx0))
        y0_pt = iv_mid(y0_iv); z0_pt = iv_mid(z0_iv)
        PY, PZ = [], []; hy_iv, hz_iv = y0_iv, z0_iv
        for j in range(3):
          py_j = iv_sub(MQ[1][j], iv_mul(fy_fx, MQ[0][j]))
          pz_j = iv_sub(MQ[2][j], iv_mul(fz_fx, MQ[0][j]))
          PY.append(py_j); PZ.append(pz_j)
          hy_iv = iv_add(hy_iv, iv_mul(py_j, rr[j])); hz_iv = iv_add(hz_iv, iv_mul(pz_j, rr[j]))
        xh_box = iv_full(nr, x_tgt)
        Fh = lorenz_f_iv(xh_box, hy_iv, hz_iv)
        Cof_cr = mat3_cofactor(M_cr)
        Qw_r = st_r["Qw"]; Wc_r = st_r["Wc"]
        Qw_r_iv = iv_Q(Qw_r)
        CQw = mat_mul(Cof_cr, Qw_r_iv); W_hit = mat_mul(CQw, Wc_r)
        Qv_list = [st_r["Qv"]] + ([st_r["Qvf"]] if has_fib else [])
        vc_list = [st_r["vc"]] + ([st_r["vfc"]] if has_fib else [])
        wtc_list = [st_r["wtc"]] + ([st_r["wtsc"]] if has_fib else [])
        vb_list = []; vh_list = []
        for Qv_, vc_ in zip(Qv_list, vc_list):
          Qv_iv_ = iv_Q(Qv_)
          vb_list.append(mat_vec(Qv_iv_, vc_))
          vh_list.append(mat_vec(mat_mul(M_cr, Qv_iv_), vc_))
        wb0 = mat_vec(Qw_r_iv, [Wc_r[i][0] for i in range(3)])
        z0_nr = [iv_0(nr) for _ in range(3)]
        wt_cs_l = taylor_coeffs_wt(xs_c, ys_c, zs_c, vb_list, wb0, [z0_nr]*len(vb_list), 3)
        V_ebs = [mat_vec(M_enc_cr, vb_) for vb_ in vb_list]
        W_eb = mat_vec(mat3_cofactor(M_enc_cr), wb0)
        WT_ebs = []
        for V_e in V_ebs:
          fc_ = dB_v_mul_w(V_e, W_eb)
          WT_ebs.append(solve_lin_enc(nr, z0_nr, lambda U, f=fc_: [iv_add(B_mul_vec(Y_cr[0],Y_cr[1],Y_cr[2],U)[i], f[i]) for i in range(3)], dt_span))
        wt_e_l = taylor_coeffs_wt(xs_ce, ys_ce, zs_ce, V_ebs, W_eb, WT_ebs, 4)
        wh = [W_hit[i][0] for i in range(3)]
        Bh_wh = B_mul_vec(xh_box, hy_iv, hz_iv, wh)
        dz_iv = iv_div(wh[1], Fh[0]); dy_iv = iv_div(iv_neg(wh[2]), Fh[0])
        for m_i in range(len(vb_list)):
          wtp = [iv_add(eval_taylor_vec(wt_cs_l[m_i], dt_iv, 3)[i], iv_mul(wt_e_l[m_i][4][i], dt4)) for i in range(3)]
          wth = [iv_add(mat_vec(CQw, wtc_list[m_i])[i], wtp[i]) for i in range(3)]
          dtau_i = iv_div(iv_neg(vh_list[m_i][0]), Fh[0])
          W_tot = [iv_add(wth[i], iv_mul(Bh_wh[i], dtau_i)) for i in range(3)]
          vhit = [iv_add(vh_list[m_i][i], iv_mul(Fh[i], dtau_i)) for i in range(3)]
          dFx = iv_mul_c(vhit[1], SIGMA)
          d2z_i = iv_div(iv_sub(W_tot[1], iv_mul(dz_iv, dFx)), Fh[0])
          d2y_i = iv_div(iv_sub(iv_neg(W_tot[2]), iv_mul(dy_iv, dFx)), Fh[0])
          if m_i == 0:
            d2z_iv, d2y_iv = d2z_i, d2y_i
            cw0 = [Wc_r[i][0] for i in range(3)]
            cw_x_cwt = iv_cross(cw0, wtc_list[0])
            cross_x = iv_add(iv_add(mat_vec(mat3_cofactor(CQw), cw_x_cwt)[0],
                        iv_sub(iv_mul(wh[1], wtp[2]), iv_mul(wh[2], wtp[1]))),
                     iv_mul(dtau_i, iv_sub(iv_mul(wh[1], Bh_wh[2]), iv_mul(wh[2], Bh_wh[1]))))
            curv_x = iv_div(iv_div(iv_neg(cross_x), iv_mul(Fh[0], Fh[0])), iv_mul(dz_iv, iv_mul(dz_iv, dz_iv)))
          else:
            d2z_s_iv, d2y_s_iv = d2z_i, d2y_i
        oi = orig_idx[ri]
        if has_fib:
          out["d2z_s"][0][oi], out["d2z_s"][1][oi] = d2z_s_iv
          out["d2y_s"][0][oi], out["d2y_s"][1][oi] = d2y_s_iv
        for k, val in [("hy",hy_iv),("hz",hz_iv),("tau",iv_add((t_iv[0][ri],t_iv[1][ri]),dt_iv)),
                 ("dy_off",iv_sub(y0_iv,(y0_pt,y0_pt))),("dz_off",iv_sub(z0_iv,(z0_pt,z0_pt))),
                 ("dz",dz_iv),("dy",dy_iv),("d2z",d2z_iv),("d2y",d2y_iv),("curv_x",curv_x)]:
          out[k][0][oi], out[k][1][oi] = val
        out["y0"][oi] = y0_pt; out["z0"][oi] = z0_pt
        for j in range(3):
          out["PY"][j][0][oi], out["PY"][j][1][oi] = PY[j]
          out["PZ"][j][0][oi], out["PZ"][j][1][oi] = PZ[j]
          out["r"][j][0][oi], out["r"][j][1][oi] = rr[j]
          out["F"][j][0][oi], out["F"][j][1][oi] = Fh[j]
        for i in range(3):
          for j in range(2):
            out["W"][i][j][0][oi], out["W"][i][j][1][oi] = W_hit[i][j]
            out["Wc_hit"][i][j][0][oi], out["Wc_hit"][i][j][1][oi] = Wc_r[i][j]
          for j in range(3):
            out["CQw"][i][j][0][oi], out["CQw"][i][j][1][oi] = CQw[i][j]
        done_count += nr
        keep = np.ones(n_act, dtype=bool); keep[ri] = False
        if not np.any(keep): break
        st = slice_st(st, keep); t_iv = (t_iv[0][keep], t_iv[1][keep])
        phase = phase[keep]; orig_idx = orig_idx[keep]; h_arr = h_arr[keep]
    st, Y_enc = lohner_step(st, h_arr, order=order)
    t_iv = iv_add(t_iv, (h_arr, h_arr))
    if step >= 1:
      assert np.all(Y_enc[2][1] < 27.0), "Stage A returned to z>=27 prematurely!"
  assert done_count == B, f"Only {done_count}/{B} reached x={x_tgt}"
  return out
# 3. Exact Polynomial Constants, Smooth pi, and Certified Psi(q)
C_MID_POLY = [
  -4.12853446641e-12, 2.599085211e-11, 4.10255764996e-10, -2.03537087718e-09,
  -2.18437627892e-08, 1.24712382784e-07, -6.0815595304e-08, 3.79628329936e-06,
  -7.90908790446e-05, 0.00117811899992, -0.0184590558621, -0.147272241392,
  2.11784719345,
]
C_MID_IV = [(c, c) for c in C_MID_POLY]
dC_MID_IV = [iv_mul_c(C_MID_IV[i], float(len(C_MID_POLY) - 1 - i)) for i in range(len(C_MID_POLY) - 1)]
d2C_MID_IV = [iv_mul_c(dC_MID_IV[i], float(len(dC_MID_IV) - 1 - i)) for i in range(len(dC_MID_IV) - 1)]
dC_MID_MID = [iv_mid(c) for c in dC_MID_IV]
d2C_MID_MID = [iv_mid(c) for c in d2C_MID_IV]
U_GAM = 0.9351554157240494
KT_GAM = 0.4321688989021844
KT_COEFS_14 = [
  0.0303937589242, -0.0772299319588, 0.0414910259536, 0.0461689189884,
  -0.0070491110716, -0.181492571059, 0.0342963858721, 0.301179292216,
  -0.0222805921183, -0.310352027593, 0.0152473861808, 0.16276693149,
  -0.00467244106736, -0.0376122223377,
]
def eval_poly_iv(coeffs_iv, u_iv):
  B = u_iv[0].shape
  res = iv_full(B, coeffs_iv[0][0], coeffs_iv[0][1])
  for c_lo, c_hi in coeffs_iv[1:]:
    res = iv_add(iv_mul(res, u_iv), iv_full(B, c_lo, c_hi))
  return res
def eval_kt_iv(u_iv):
  B = u_iv[0].shape
  z = iv_div_c(iv_sub(u_iv, iv_full(B, U_GAM)), 7.0)
  p = iv_full(B, KT_COEFS_14[-1])
  for c in KT_COEFS_14[-2::-1]:
    p = iv_add(iv_mul(p, z), iv_full(B, c))
  kt = iv_add(iv_full(B, KT_GAM), iv_mul(p, z))
  dp = iv_full(B, 14.0 * KT_COEFS_14[-1])
  for m in range(13, 0, -1):
    c_iv = iv_mul_c((KT_COEFS_14[m - 1], KT_COEFS_14[m - 1]), float(m))
    dp = iv_add(iv_mul(dp, z), iv_full(B, c_iv[0], c_iv[1]))
  dkt = iv_div_c(dp, 7.0)
  d2p = iv_full(B, 14.0 * 13.0 * KT_COEFS_14[-1])
  for m in range(13, 1, -1):
    c_iv = iv_mul_c((KT_COEFS_14[m - 1], KT_COEFS_14[m - 1]), float(m * (m - 1)))
    d2p = iv_add(iv_mul(d2p, z), iv_full(B, c_iv[0], c_iv[1]))
  d2kt = iv_div_c(d2p, 49.0)
  return kt, dkt, d2kt
def iv_0(n): return (np.zeros(n), np.zeros(n))
def iv_1(n): return (np.ones(n), np.ones(n))
def iv_sym(n, w): return iv_full(n, -w, w)
def iv_pt(x, y=None): return (np.array([x]), np.array([x if y is None else y]))
def iv_full(n, x, y=None): return (np.full(n, x), np.full(n, x if y is None else y))
def iv_Q(Q): return [[(Q[:, i, j], Q[:, i, j]) for j in range(3)] for i in range(3)]
def iv_cross(a, b):
  return [iv_sub(iv_mul(a[1], b[2]), iv_mul(a[2], b[1])),
      iv_sub(iv_mul(a[2], b[0]), iv_mul(a[0], b[2])),
      iv_sub(iv_mul(a[0], b[1]), iv_mul(a[1], b[0]))]
def iv_cross_z0(v, F):
  return [iv_mul(v[1], F[2]), iv_neg(iv_mul(v[0], F[2])), iv_sub(iv_mul(v[0], F[1]), iv_mul(v[1], F[0]))]
def iv_wt_z0(a, v, F, Jv):
  c1, c2 = iv_cross_z0(a, F), iv_cross(v, Jv)
  return [iv_add(c1[i], c2[i]) for i in range(3)]
def iv_dot3(a, b):
  return iv_add(iv_add(iv_mul(a[0], b[0]), iv_mul(a[1], b[1])), iv_mul(a[2], b[2]))
def centered_del_iv(res):
  u0, s0, hu = res["u0"], res["s0"], res["hu"]
  u0_iv = (u0, u0)
  c0 = eval_poly_iv(C_MID_IV, u0_iv); dc0 = eval_poly_iv(dC_MID_IV, u0_iv)
  d2c = eval_poly_iv(d2C_MID_IV, iv_hull(u0_iv, hu))
  val = iv_add(iv_sub((s0, s0), c0), iv_sub(res["ds_off"], iv_mul(dc0, res["du_off"])))
  for j in range(3):
    val = iv_add(val, iv_mul(iv_sub(res["PS"][j], iv_mul(dc0, res["PU"][j])), res["r"][j]))
  du_full = iv_sub(hu, u0_iv)
  return iv_sub(val, iv_mul_c(iv_mul(d2c, iv_mul(du_full, du_full)), 0.5))
def centered_dev_s(res): return iv_abs(centered_del_iv(res))[1]
def centered_slope_iv(res):
  u0, hu, Fz, du_iv = res["u0"], res["hu"], res["F"][2], res["du"]
  B = len(u0); dc_u0 = eval_poly_iv(dC_MID_IV, (u0, u0))
  d2c_hu = eval_poly_iv(d2C_MID_IV, iv_hull((u0, u0), hu))
  a_r = iv_neg(iv_add(iv_1(B), dc_u0)); b_r = iv_neg(iv_sub(iv_1(B), dc_u0))
  CQw, Wc = res["CQw"], res["Wc_hit"]
  row = [iv_add(iv_mul(a_r, CQw[0][j]), iv_mul(b_r, CQw[1][j])) for j in range(3)]
  num = iv_add(iv_add(iv_mul(row[0], Wc[0][0]), iv_mul(row[1], Wc[1][0])), iv_mul(row[2], Wc[2][0]))
  return iv_sub(iv_div(num, iv_mul(iv_mul_c(Fz, 2.0), du_iv)), iv_mul(d2c_hu, iv_sub(hu, (u0, u0))))
def centered_slope_dev(res): return iv_abs(centered_slope_iv(res))[1]
# Weight w(q) = exp(c1*q + c2*q^2 + c3*q^3) and certified Simpson quadrature Psi(q) = int_{u_min}^q w(t) dt
W_C1, W_C2, W_C3 = 0.135, -0.027, -0.0015
def eval_w_iv(q_iv):
  q2 = iv_mul(q_iv, q_iv)
  q3 = iv_mul(q2, q_iv)
  p = iv_add(iv_add(iv_mul_c(q_iv, W_C1), iv_mul_c(q2, W_C2)), iv_mul_c(q3, W_C3))
  w = iv_exp_vec(p)
  dlogw = iv_add(iv_add((np.full_like(q_iv[0], W_C1), np.full_like(q_iv[1], W_C1)),
              iv_mul_c(q_iv, 2.0 * W_C2)), iv_mul_c(q2, 3.0 * W_C3))
  return w, dlogw
class CertifiedPsi:
  def __init__(self, u_min, u_max, n_seg=2000):
    self.u_min = u_min; self.u_max = u_max; self.n_seg = n_seg
    self.h = (u_max - u_min) / n_seg
    self.q_grid = np.linspace(u_min, u_max, n_seg + 1)
    q_mid_iv = (rd_dn(0.5 * (self.q_grid[:-1] + self.q_grid[1:])), rd_up(0.5 * (self.q_grid[:-1] + self.q_grid[1:])))
    w_e = eval_w_iv((self.q_grid, self.q_grid))[0]
    w_m = eval_w_iv(q_mid_iv)[0]
    qs_b = np.linspace(u_min, u_max, 401); qb_iv = (qs_b[:-1], qs_b[1:])
    wb_iv, p1_iv = eval_w_iv(qb_iv)
    p2_iv = iv_add(iv_full(400, 2.0*W_C2), iv_mul_c(qb_iv, 6.0*W_C3))
    p3_iv = iv_full(400, 6.0*W_C3)
    p1_2 = iv_mul(p1_iv, p1_iv); p1_4 = iv_mul(p1_2, p1_2); p2_2 = iv_mul(p2_iv, p2_iv)
    rat4 = iv_add(iv_add(p1_4, iv_mul_c(iv_mul(p1_2, p2_iv), 6.0)),
            iv_add(iv_mul_c(p2_2, 3.0), iv_mul_c(iv_mul(p1_iv, p3_iv), 4.0)))
    w4_iv = iv_mul(rat4, wb_iv)
    w_max = float(wb_iv[1].max())
    w4_max = float(iv_abs(w4_iv)[1].max())
    h_iv = (rd_dn(self.q_grid[1:] - self.q_grid[:-1]), rd_up(self.q_grid[1:] - self.q_grid[:-1]))
    h5_hi = h_iv[1]
    for _ in range(4): h5_hi = rd_up(h5_hi * h_iv[1])
    rem_seg = rd_up(rd_up(h5_hi * w4_max) / 2880.0)
    s_lo = rd_dn(rd_dn(h_iv[0] / 6.0) * rd_dn(rd_dn(w_e[0][:-1] + rd_dn(4.0 * w_m[0])) + w_e[0][1:]) - rem_seg)
    s_hi = rd_up(rd_up(h_iv[1] / 6.0) * rd_up(rd_up(w_e[1][:-1] + rd_up(4.0 * w_m[1])) + w_e[1][1:]) + rem_seg)
    xi_lo = np.zeros(n_seg + 1); xi_hi = np.zeros(n_seg + 1)
    for i in range(n_seg):
      xi_lo[i + 1] = rd_dn(xi_lo[i] + s_lo[i])
      xi_hi[i + 1] = rd_up(xi_hi[i] + s_hi[i])
    self.xi_lo = xi_lo; self.xi_hi = xi_hi
    self.xi_tot = iv_check((xi_lo[-1], xi_hi[-1]))
    self.w_max = w_max; self.w4_max = w4_max
  def eval_iv(self, q_iv):
    """Rigorous interval enclosure of Psi(q) for q in q_iv subset [u_min, u_max]."""
    def eval_pt(q_arr):
      q_c = np.clip(q_arr, self.u_min, self.u_max)
      idx = np.clip(np.searchsorted(self.q_grid, q_c, side="right") - 1, 0, self.n_seg - 1)
      q0 = self.q_grid[idx]
      dq = (rd_dn(q_c - q0), rd_up(q_c - q0))
      qm_iv = (rd_dn(0.5 * (q0 + q_c)), rd_up(0.5 * (q0 + q_c)))
      w0 = eval_w_iv((q0, q0))[0]; wm = eval_w_iv(qm_iv)[0]; w1_ = eval_w_iv((q_c, q_c))[0]
      dq5 = dq[1]
      for _ in range(4): dq5 = rd_up(dq5 * dq[1])
      rem_pt = rd_up(rd_up(dq5 * self.w4_max) / 2880.0)
      seg_lo = rd_dn(rd_dn(dq[0] / 6.0) * rd_dn(rd_dn(w0[0] + rd_dn(4.0 * wm[0])) + w1_[0]) - rem_pt)
      seg_hi = rd_up(rd_up(dq[1] / 6.0) * rd_up(rd_up(w0[1] + rd_up(4.0 * wm[1])) + w1_[1]) + rem_pt)
      return iv_check((np.maximum(0.0, rd_dn(self.xi_lo[idx] + seg_lo)), rd_up(self.xi_hi[idx] + seg_hi)))
    return iv_check((eval_pt(q_iv[0])[0], eval_pt(q_iv[1])[1]))
  def inv_iv(self, xi_arr):
    """Certified inverse enclosure Psi^{-1}(xi) for xi in [0, xi_tot_lo]."""
    q_est = self.inv_mid(xi_arr)
    for _ in range(4):
      val = self.eval_iv((q_est, q_est))
      w_val = eval_w_iv((q_est, q_est))[0]
      q_est = np.clip(q_est - (0.5*(val[0]+val[1]) - xi_arr) / (0.5*(w_val[0]+w_val[1])), self.u_min, self.u_max)
    pad = np.full_like(q_est, 1e-10)
    q_lo = np.clip(rd_dn(q_est - pad), self.u_min, self.u_max)
    q_hi = np.clip(rd_up(q_est + pad), self.u_min, self.u_max)
    for _ in range(8):
      vl = self.eval_iv((q_lo, q_lo))[1]
      vh = self.eval_iv((q_hi, q_hi))[0]
      need_l = (xi_arr > 0.0) & (vl > xi_arr)
      need_h = (xi_arr < self.xi_tot[0]) & (vh < xi_arr)
      if not (np.any(need_l) or np.any(need_h)): break
      pad = np.where(need_l | need_h, pad * 4.0, pad)
      q_lo = np.where(need_l, np.clip(rd_dn(q_est - pad), self.u_min, self.u_max), q_lo)
      q_hi = np.where(need_h, np.clip(rd_up(q_est + pad), self.u_min, self.u_max), q_hi)
    assert np.all((xi_arr <= 0.0) | (self.eval_iv((q_lo, q_lo))[1] <= xi_arr))
    assert np.all((xi_arr >= self.xi_tot[0]) | (self.eval_iv((q_hi, q_hi))[0] >= xi_arr))
    return iv_check((q_lo, q_hi))
  def inv_mid(self, xi_arr):
    xi_m = 0.5 * (self.xi_lo + self.xi_hi)
    return np.interp(xi_arr, xi_m, self.q_grid)
# Untrusted float RK4 helper ONLY for heuristic constant time-shifts alpha (exact by shift invariance).
def est_dtau_xv(X0, V0, to_x1=False, h=0.005, max_steps=2500):
  X = X0.copy(); V = V0.copy(); B = len(X)
  phase = np.zeros(B, dtype=bool); out = np.zeros(B); idx = np.arange(B)
  def deriv(X_, V_):
    x, y, z = X_[:,0], X_[:,1], X_[:,2]; vx, vy, vz = V_[:,0], V_[:,1], V_[:,2]
    return (np.stack([10.0*(y-x), x*(28.0-z)-y, x*y-(8.0/3.0)*z], axis=1),
        np.stack([10.0*(vy-vx), (28.0-z)*vx-vy-x*vz, y*vx+x*vy-(8.0/3.0)*vz], axis=1))
  for _ in range(max_steps):
    if len(idx) == 0: break
    Xp, Vp = X, V
    k1x, k1v = deriv(X, V); k2x, k2v = deriv(X+0.5*h*k1x, V+0.5*h*k1v)
    k3x, k3v = deriv(X+0.5*h*k2x, V+0.5*h*k2v); k4x, k4v = deriv(X+h*k3x, V+h*k3v)
    X = X+(h/6.0)*(k1x+2*k2x+2*k3x+k4x); V = V+(h/6.0)*(k1v+2*k2v+2*k3v+k4v)
    if to_x1:
      phase |= (X[:,0] < 0.75); hit = phase & (Xp[:,0] <= 1.0) & (X[:,0] > 1.0)
      if np.any(hit):
        hi = np.where(hit)[0]; frac = (1.0 - Xp[hi,0])/(X[hi,0] - Xp[hi,0])
        Xh = Xp[hi]+frac[:,None]*(X[hi]-Xp[hi]); Vh = Vp[hi]+frac[:,None]*(V[hi]-Vp[hi])
        out[idx[hi]] = -Vh[:,0] / (10.0*(Xh[:,1] - Xh[:,0]))
        keep = ~hit; X, V, phase, idx = X[keep], V[keep], phase[keep], idx[keep]
    else:
      phase |= (X[:,2] > 27.5); hit = phase & (Xp[:,2] >= 27.0) & (X[:,2] < 27.0)
      if np.any(hit):
        hi = np.where(hit)[0]; frac = (Xp[hi,2]-27.0)/(Xp[hi,2]-X[hi,2])
        Xh = Xp[hi]+frac[:,None]*(X[hi]-Xp[hi]); Vh = Vp[hi]+frac[:,None]*(V[hi]-Vp[hi])
        out[idx[hi]] = -Vh[:,2] / (Xh[:,0]*Xh[:,1] - (8.0/3.0)*Xh[:,2])
        keep = ~hit; X, V, phase, idx = X[keep], V[keep], phase[keep], idx[keep]
  return out
def est_dtau_vec(u_arr, is_R, vx0, vy0, to_x1=False):
  B = len(u_arr)
  s_arr = np.polyval(C_MID_POLY, u_arr) if is_R else -np.polyval(C_MID_POLY, -u_arr)
  return est_dtau_xv(np.stack([u_arr + s_arr, u_arr - s_arr, np.full(B, 27.0)], axis=1),
             np.stack([vx0, vy0, np.zeros(B)], axis=1), to_x1=to_x1, h=0.006)
def main():
  t_start = time.time()
  u_min, u_max = -6.80, 7.40
  w1 = 0.00085
  alpha_u, beta_s = 0.75, 0.72
  alpha_thin = 0.0062
  K2 = 0.95
  k_gamma = 0.4683927231399044
  u_tilde_gamma = 0.0148162904169472
  # [0] Thin Strip N_thin, Smooth Projection pi, Certified Psi(q)
  grid_u = np.linspace(u_min, u_max, 2001)
  u_segs = (grid_u[:-1], grid_u[1:]); u_m = 0.5 * (u_segs[0] + u_segs[1])
  dc_segs = eval_poly_iv(dC_MID_IV, u_segs); d2c_segs = eval_poly_iv(d2C_MID_IV, u_segs)
  c_segs = iv_add(eval_poly_iv(C_MID_IV, (u_m, u_m)), iv_mul(dc_segs, iv_sub(u_segs, (u_m, u_m))))
  assert np.all(c_segs[0] > w1 + 0.25)
  assert float(np.max(iv_abs(dc_segs)[1])) < alpha_u
  assert float(np.max(iv_abs(d2c_segs)[1])) < K2
  kt_s, dkt_s, d2kt_s = eval_kt_iv(u_segs)
  ds_band = (np.full_like(u_m, -w1), np.full_like(u_m, w1))
  dpi_du = iv_add((np.ones_like(u_m), np.ones_like(u_m)), iv_sub(iv_mul(kt_s, dc_segs), iv_mul(dkt_s, ds_band)))
  assert np.all(dpi_du[0] > 0.70)
  cs_exc = rd_up(rd_up(beta_s * 2.0 * w1) / rd_dn(1.0 - rd_up(alpha_u * beta_s)))
  pi_shift_max = rd_up(float(iv_abs(kt_s)[1].max()) * w1)
  assert pi_shift_max < cs_exc * 0.5
  psi = CertifiedPsi(u_min, u_max, n_seg=12000)
  _w_seg_iv = eval_w_iv((psi.q_grid[:-1], psi.q_grid[1:]))[0]
  _w_seg_lo, _w_seg_hi = _w_seg_iv[0], _w_seg_iv[1]
  def psi_inv_fast(xi_arr):
    xi_c = np.clip(xi_arr, 0.0, psi.xi_tot[0])
    i_l = np.clip(np.searchsorted(psi.xi_hi, xi_c, side="right") - 1, 0, psi.n_seg - 1)
    i_h = np.clip(np.searchsorted(psi.xi_lo, xi_c, side="left") - 1, 0, psi.n_seg - 1)
    assert np.all((i_l == 0) | (psi.xi_hi[i_l] <= xi_c))
    assert np.all(psi.xi_lo[i_h + 1] >= xi_c)
    ql = np.minimum(psi.q_grid[i_l + 1], rd_dn(psi.q_grid[i_l] + rd_dn(np.maximum(0.0, rd_dn(xi_c - psi.xi_hi[i_l])) / _w_seg_hi[i_l])))
    qh = np.minimum(psi.q_grid[i_h + 1], rd_up(psi.q_grid[i_h] + rd_up(np.maximum(0.0, rd_up(xi_c - psi.xi_lo[i_h])) / _w_seg_lo[i_h])))
    ql = np.where(xi_c <= 0.0, u_min, np.maximum(u_min, ql))
    qh = np.where(xi_c >= psi.xi_tot[0], u_max, np.minimum(u_max, qh))
    assert np.all(ql <= qh)
    return (ql, qh)
  xi_tot_lo, xi_tot_hi = psi.xi_tot
  print(f"[0] N_thin & Psi verified: c_mid>={c_segs[0].min():.4f}, |c'|<={iv_abs(dc_segs)[1].max():.4f}, |c''|<={iv_abs(d2c_segs)[1].max():.4f}, |I_xi|=[{xi_tot_lo:.7f},{xi_tot_hi:.7f}]")
  # [1] Local Wazewski Box B0: 1st + 2nd Var + 5-Partial Surface PDE
  Delta_iv = iv_sqrt((1201.0, 1201.0))
  l1_iv = iv_div_c(iv_add((-11.0, -11.0), Delta_iv), 2.0)
  l2_iv = (-BETA_IV[1], -BETA_IV[0])
  l3_iv = iv_div_c(iv_sub((-11.0, -11.0), Delta_iv), 2.0)
  a1_iv = iv_add((1.0, 1.0), iv_div_c(l1_iv, 10.0))
  a3_iv = iv_add((1.0, 1.0), iv_div_c(l3_iv, 10.0))
  c_eig = iv_div((10.0, 10.0), Delta_iv)
  r1, r2, r2_neg, r3 = 0.35, 1.2, 0.12, 0.007
  delta1 = 0.0135
  u1_box, u2_box, u3_box = (-r1, r1), (-r2_neg, r2), (-r3, r3)
  u1_sq = (0.0, rd_up(r1 * r1)); u3_sq = (0.0, rd_up(r3 * r3)); u1u3 = (-rd_up(r1 * r3), rd_up(r1 * r3))
  assert a1_iv[0] > 0.0
  a1m3 = iv_sub(a1_iv, a3_iv)
  nl_u2_lo_exact = iv_neg(iv_mul(iv_div(iv_mul(a1m3, a1m3), iv_mul_c(a1_iv, 4.0)), u3_sq))[0]
  nl_u2_raw = iv_add(iv_add(iv_mul(a1_iv, u1_sq), iv_mul(iv_add(a1_iv, a3_iv), u1u3)), iv_mul(a3_iv, u3_sq))
  nl_u2 = (max(nl_u2_raw[0], nl_u2_lo_exact), nl_u2_raw[1])
  assert iv_add(iv_mul_c(l2_iv, r2), nl_u2)[1] < 0.0
  assert iv_add(iv_mul_c(l2_iv, -r2_neg), nl_u2)[0] > 0.0
  assert iv_add(iv_mul_c(iv_add(l3_iv, iv_mul(c_eig, u2_box)), r3), iv_mul(iv_mul(c_eig, u2_box), u1_box))[1] < 0.0
  assert iv_sub(iv_mul_c(iv_sub(l1_iv, iv_mul(c_eig, u2_box)), r1), iv_mul(iv_mul(c_eig, u2_box), u3_box))[0] > 0.0
  c_r2_hi = iv_mul_c(c_eig, r2)[1]; eps_s = 0.08
  a1_hi, a3_hi, a13_hi = iv_abs(a1_iv)[1], iv_abs(a3_iv)[1], iv_abs(iv_add(a1_iv, a3_iv))[1]
  assert rd_dn(rd_dn(l1_iv[0] - c_r2_hi) - rd_up(c_r2_hi / eps_s)) > 0.0
  assert rd_up(rd_up(2.0 * l2_iv[1]) + rd_up(2.0 * r2 * a1_hi * eps_s * eps_s) + rd_up(r2 * a13_hi * eps_s) + rd_up(c_r2_hi * eps_s)) < 0.0
  assert rd_up(rd_up(2.0 * rd_up(l3_iv[1] + c_r2_hi)) + rd_up(2.0 * r2 * a1_hi * eps_s * eps_s) + rd_up(r2 * a13_hi * eps_s) + rd_up(2.0 * r2 * a3_hi) + rd_up(2.0 * c_r2_hi * eps_s)) < 0.0
  k2_wu, k3_wu = 0.095, 0.02
  u3_over_u1 = (-k3_wu * r1, k3_wu * r1); one_plus_r = iv_add((1.0, 1.0), u3_over_u1); u2_over_u1 = (0.0, k2_wu * r1)
  assert iv_add(iv_add(iv_mul_c(iv_sub(l2_iv, iv_mul_c(l1_iv, 2.0)), k2_wu), iv_mul(one_plus_r, iv_add(a1_iv, iv_mul(a3_iv, u3_over_u1)))), iv_mul_c(iv_mul(c_eig, one_plus_r), 2.0 * k2_wu * k2_wu * r1 * r1))[1] < 0.0
  assert iv_mul(one_plus_r, iv_add(a1_iv, iv_mul(a3_iv, u3_over_u1)))[0] > 0.0
  assert iv_add(iv_mul_c(iv_sub(l3_iv, iv_mul_c(l1_iv, 2.0)), k3_wu), iv_mul(iv_mul(c_eig, one_plus_r), iv_mul(iv_add((1.0, 1.0), (0.0, 2.0 * k3_wu * r1)), u2_over_u1)))[1] < 0.0
  assert iv_add(iv_mul_c(iv_sub(iv_mul_c(l1_iv, 2.0), l3_iv), k3_wu), iv_neg(iv_mul(iv_mul(c_eig, one_plus_r), iv_mul(iv_add((1.0, 1.0), (0.0, 2.0 * k3_wu * r1)), u2_over_u1))))[0] > 0.0
  B11 = iv_add(iv_add(l2_iv, l3_iv), iv_mul(c_eig, u2_box))
  B22 = iv_add(l1_iv, l3_iv)
  B33 = iv_sub(iv_add(l1_iv, l2_iv), iv_mul(c_eig, u2_box))
  B12_hi = iv_abs(iv_add(iv_mul(iv_mul_c(a1_iv, 2.0), u1_box), iv_mul(iv_add(a1_iv, a3_iv), u3_box)))[1]
  B13_hi = iv_abs(iv_mul(c_eig, u2_box))[1]
  B21_hi = iv_abs(iv_mul(c_eig, iv_add(u1_box, u3_box)))[1]
  B23_hi, B31_hi = B21_hi, B13_hi
  B32_hi = iv_abs(iv_add(iv_mul(iv_add(a1_iv, a3_iv), u1_box), iv_mul(iv_mul_c(a3_iv, 2.0), u3_box)))[1]
  k_d = 0.25
  DG11_lo, DG11_hi = rd_dn(l1_iv[0] - c_r2_hi), rd_up(l1_iv[1] + c_r2_hi)
  du1_off_hi = rd_up(rd_up(B21_hi + c_r2_hi) * k_d)
  du1_min_rate = rd_dn(DG11_lo - du1_off_hi)
  du1_max_rate = rd_up(DG11_hi + du1_off_hi)
  assert rd_up(rd_up(rd_up(l2_iv[1] * k_d) + B12_hi) + rd_up(B32_hi * k_d) - rd_dn(k_d * du1_min_rate)) < 0.0
  assert rd_up(rd_up(rd_up(rd_up(l3_iv[1] + c_r2_hi) * k_d) + c_r2_hi) + rd_up(B21_hi * k_d) - rd_dn(k_d * du1_min_rate)) < 0.0
  k_s_ws = 0.014
  assert rd_dn(rd_dn(rd_dn(l1_iv[0] - l3_iv[1]) - rd_up(2.0 * c_r2_hi)) * k_s_ws - rd_up(c_r2_hi * rd_up(1.0 + rd_up(eps_s * eps_s)))) > 0.0
  u1_ws_max = rd_up(k_s_ws * r3)
  ratio_lo = rd_dn(rd_dn(r1 - u1_ws_max) / rd_up(delta1 + u1_ws_max))
  T_min = rd_dn(iv_log_scalar((ratio_lo, ratio_lo))[0] / du1_max_rate)
  e_l2T = iv_exp_scalar(iv_mul_c(l2_iv, T_min))
  u2_exit_hi = rd_up(rd_up(r2 * e_l2T[1]) + rd_up(max(0.0, nl_u2[1]) / (-l2_iv[1])))
  u2_exit_lo = rd_dn(min(0.0, rd_dn(nl_u2[0] / (-l2_iv[1]))))
  l3_eff_hi = rd_up(l3_iv[1] + c_r2_hi)
  e_l3T = iv_exp_scalar((rd_dn(l3_eff_hi * T_min), rd_up(l3_eff_hi * T_min)))
  u3_exit_hi = rd_up(rd_up(r3 * e_l3T[1]) + rd_up(rd_up(c_r2_hi * r1) / (-l3_eff_hi)))
  R_init, S_init = 0.25, 2.0
  gap_u = rd_dn(rd_dn(B33[0] - max(rd_up(B11[1] + B12_hi), rd_up(B22[1] + B21_hi))) - rd_up(rd_up(B31_hi + B32_hi) * R_init))
  gap_s = rd_dn(rd_dn(B33[0] + min(rd_dn(-B11[1] - B12_hi), rd_dn(-B22[1] - B21_hi))) - rd_up(max(B13_hi, B23_hi) * S_init))
  assert gap_u > 12.0 and gap_s > 12.0
  assert rd_up(max(B13_hi, B23_hi) / gap_u) <= R_init
  assert rd_up(rd_up(B31_hi + B32_hi) / gap_s) <= S_init
  e_gu = iv_exp_scalar((-rd_up(gap_u * T_min), -rd_dn(gap_u * T_min)))
  e_gs = iv_exp_scalar((-rd_up(gap_s * T_min), -rd_dn(gap_s * T_min)))
  R_exit = rd_up(rd_up(R_init * e_gu[1]) + rd_up(max(B13_hi, B23_hi) / gap_u))
  S_entry = rd_up(rd_up(S_init * e_gs[1]) + rd_up(rd_up(B31_hi + B32_hi) / gap_s))
  w3_rate_lo = rd_dn(B33[0] - rd_up(rd_up(B31_hi + B32_hi) * R_init))
  w3_rate_hi = rd_up(B33[1] + rd_up(rd_up(B31_hi + B32_hi) * R_init))
  w3_gain_lo = iv_exp_scalar((rd_dn(w3_rate_lo * T_min), rd_up(w3_rate_lo * T_min)))[0]
  mu_vw_lo = rd_dn(du1_min_rate + w3_rate_lo)
  gam_Z = [rd_dn(mu_vw_lo - B11[1]), rd_dn(mu_vw_lo - B22[1]), rd_dn(mu_vw_lo - B33[1])]
  assert all(g > 8.0 for g in gam_Z)
  c_hi = c_eig[1]
  F1_Z = rd_up(rd_up(c_hi * k_d * R_init) + rd_up(rd_up(2.0*a1_hi + a13_hi*k_d) * R_init) + rd_up(c_hi * k_d))
  F2_Z = rd_up(c_hi * rd_up(1.0 + k_d) * rd_up(R_init + 1.0))
  F3_Z = rd_up(rd_up(c_hi * k_d * R_init) + rd_up(rd_up(a13_hi + 2.0*a3_hi*k_d) * R_init) + rd_up(c_hi * k_d))
  Zb1, Zb2, Zb3 = 0.10, 0.10, 0.15
  assert rd_up(rd_up(B12_hi * Zb2) + rd_up(B13_hi * Zb3) + F1_Z) < rd_dn(gam_Z[0] * Zb1)
  assert rd_up(rd_up(B21_hi * Zb1) + rd_up(B23_hi * Zb3) + F2_Z) < rd_dn(gam_Z[1] * Zb2)
  assert rd_up(rd_up(B31_hi * Zb1) + rd_up(B32_hi * Zb2) + F3_Z) < rd_dn(gam_Z[2] * Zb3)
  G1_exit_iv = iv_sub(iv_mul_c(l1_iv, r1), iv_mul(c_eig, iv_mul((u2_exit_lo, u2_exit_hi), (rd_dn(r1 - u3_exit_hi), rd_up(r1 + u3_exit_hi)))))
  assert G1_exit_iv[0] > 3.5
  B33_ex_lo = rd_dn(rd_dn(l1_iv[0] + l2_iv[0]) - rd_up(c_hi * u2_exit_hi))
  dom_mono_lo = rd_dn(rd_dn(B33_ex_lo - rd_up(rd_up(B31_hi + B32_hi) * R_exit)) / G1_exit_iv[1])
  G2_ex_hi = rd_up(rd_up(abs(l2_iv[0]) * max(abs(u2_exit_lo), abs(u2_exit_hi))) + max(abs(nl_u2[0]), abs(nl_u2[1])))
  G3_ex_hi = rd_up(rd_up(abs(l3_iv[0]) * u3_exit_hi) + rd_up(c_hi * u2_exit_hi * rd_up(r1 + u3_exit_hi)))
  dG1_rat_hi = rd_up(c_hi * rd_up(rd_up(rd_up(r1 + u3_exit_hi) * rd_up(k_d + rd_up(G2_ex_hi / G1_exit_iv[0]))) +
                  rd_up(u2_exit_hi * rd_up(k_d + rd_up(G3_ex_hi / G1_exit_iv[0])))) / G1_exit_iv[0])
  mono_B0_lo = rd_dn(dom_mono_lo - rd_up(Zb3 + dG1_rat_hi))
  assert mono_B0_lo > 0.5
  G11_lo_b = DG11_lo; G12_hi_b = B21_hi; G13_hi_b = c_r2_hi
  G21_hi_b = B12_hi; G23_hi_b = B32_hi; G31_hi_b = c_r2_hi; G32_hi_b = B21_hi; G33_hi_b = l3_eff_hi
  def verify_surface_pde_box(P_b, Q_b, R_b, S_b, T_b):
    rp = rd_dn(rd_dn(G11_lo_b - G33_hi_b) - rd_up(G13_hi_b * P_b) - rd_up(G23_hi_b * Q_b))
    fp = rd_up(G31_hi_b + rd_up(G21_hi_b * Q_b))
    rq = rd_dn(rd_dn(l2_iv[0] - G33_hi_b) - rd_up(G13_hi_b * P_b) - rd_up(G23_hi_b * Q_b))
    fq = rd_up(G32_hi_b + rd_up(G12_hi_b * P_b))
    rr_ = rd_dn(rd_dn(rd_dn(2.0 * G11_lo_b) - G33_hi_b) - rd_up(3.0 * G13_hi_b * P_b) - rd_up(G23_hi_b * Q_b))
    fr = rd_up(rd_up(2.0 * rd_up(G21_hi_b + rd_up(G23_hi_b * P_b)) * S_b) +
           rd_up(Q_b * rd_up(rd_up(2.0 * a1_hi) + rd_up(2.0 * a13_hi * P_b) + rd_up(2.0 * a3_hi * P_b * P_b))))
    rs = rd_dn(rd_dn(rd_dn(G11_lo_b + l2_iv[0]) - G33_hi_b) - rd_up(2.0 * G13_hi_b * P_b) - rd_up(2.0 * G23_hi_b * Q_b))
    fs = rd_up(rd_up(rd_up(G12_hi_b + rd_up(G13_hi_b * Q_b)) * R_b) +
           rd_up(rd_up(G21_hi_b + rd_up(G23_hi_b * P_b)) * T_b) +
           rd_up(c_hi * rd_up(rd_up(1.0 + P_b) * rd_up(1.0 + P_b))) +
           rd_up(rd_up(Q_b * Q_b) * rd_up(a13_hi + rd_up(2.0 * a3_hi * P_b))))
    rt = rd_dn(rd_dn(rd_dn(2.0 * l2_iv[0]) - G33_hi_b) - rd_up(G13_hi_b * P_b) - rd_up(3.0 * G23_hi_b * Q_b))
    ft = rd_up(rd_up(2.0 * rd_up(G12_hi_b + rd_up(G13_hi_b * Q_b)) * S_b) +
           rd_up(2.0 * c_hi * Q_b * rd_up(1.0 + P_b)) +
           rd_up(2.0 * a3_hi * rd_up(Q_b * rd_up(Q_b * Q_b))))
    assert rp > 10.0 and rq > 10.0 and rr_ > 10.0 and rs > 10.0 and rt > 10.0
    assert fp < rd_dn(rp * P_b) and fq < rd_dn(rq * Q_b) and fr < rd_dn(rr_ * R_b) and fs < rd_dn(rs * S_b) and ft < rd_dn(rt * T_b)
    return (rp, rq, rr_, rs, rt), (fp, fq, fr, fs, ft)
  pde_rates, _ = verify_surface_pde_box(0.5, 0.25, 4.0, 2.0, 2.0)
  print(f"[1] Local box B0 verified: T_min>={T_min:.4f}, R_exit<={R_exit:.4f}, S_entry<={S_entry:.4f}, mono_B0>={mono_B0_lo:.3f}, PDE_rt>={pde_rates[4]:.2f}")
  def scalar_to_arr(iv, B): return iv_full(B, iv[0], iv[1])
  def mat_PT(B):
    z0 = iv_0(B); o1 = iv_1(B)
    return [[o1, scalar_to_arr(a1_iv, B), z0], [z0, z0, o1], [o1, scalar_to_arr(a3_iv, B), z0]]
  def mat_PinvT_detP(B):
    z0 = iv_0(B); o1 = iv_1(B); m1 = (-np.ones(B), -np.ones(B))
    return [[scalar_to_arr(iv_neg(a3_iv), B), z0, scalar_to_arr(a1_iv, B)], [o1, z0, m1], [z0, scalar_to_arr(iv_sub(a1_iv, a3_iv), B), z0]]
  # [2] First Hit W^u(0)+ -> p0+ in int(N_R^thin)
  r1_wu = 0.01
  assert 0.0 < r1_wu <= r1
  a1_m, a3_m, a1_rad, a3_rad = iv_mid(a1_iv), iv_mid(a3_iv), iv_rad(a1_iv), iv_rad(a3_iv)
  u2_wu_e = np.linspace(0.0, rd_up(k2_wu * r1_wu * r1_wu), 9)
  u3_wu_e = np.linspace(-rd_up(k3_wu * r1_wu * r1_wu), rd_up(k3_wu * r1_wu * r1_wu), 5)
  u2_wm = np.repeat(0.5*(u2_wu_e[:-1]+u2_wu_e[1:]), 4)
  u2_wr = np.repeat(rd_up(0.5*(u2_wu_e[1:]-u2_wu_e[:-1]) + 1e-12), 4)
  u3_wm = np.tile(0.5*(u3_wu_e[:-1]+u3_wu_e[1:]), 8)
  u3_wr = np.tile(rd_up(0.5*(u3_wu_e[1:]-u3_wu_e[:-1]) + 1e-12), 8)
  n_wu = len(u2_wm)
  dy_wu_err = rd_up(a1_rad * r1_wu + a3_rad * rd_up(k3_wu * r1_wu * r1_wu) + 1e-12)
  m_wu = np.stack([r1_wu + u3_wm, a1_m * r1_wu + a3_m * u3_wm, u2_wm], axis=1)
  Q_wu = np.zeros((n_wu, 3, 3))
  Q_wu[:, 0, 0] = 1.0; Q_wu[:, 1, 0] = a3_m; Q_wu[:, 2, 1] = 1.0; Q_wu[:, 1, 2] = 1.0
  r_wu = [(-u3_wr, u3_wr), (-u2_wr, u2_wr), iv_full(n_wu, -dy_wu_err, dy_wu_err)]
  res_wu = integrate_to_z_down({"m": m_wu, "Q": Q_wu, "r": r_wu}, z_tgt=27.0, must_rise_above=True, order=9)
  dev_wu = centered_dev_s(res_wu)
  p0_u_iv = (float(res_wu["hu"][0].min()), float(res_wu["hu"][1].max()))
  kt_wu, _, _ = eval_kt_iv(res_wu["hu"])
  p0_q_iv_arr = iv_sub(res_wu["hu"], iv_mul(kt_wu, iv_sub(res_wu["hs"], eval_poly_iv(C_MID_IV, res_wu["hu"]))))
  p0_q_iv = (float(p0_q_iv_arr[0].min()), float(p0_q_iv_arr[1].max()))
  print(f"[2] First hit W^u(0)+ -> p0+ in u=[{p0_u_iv[0]:.5f},{p0_u_iv[1]:.5f}], q=[{p0_q_iv[0]:.5f},{p0_q_iv[1]:.5f}], |s-c_mid|<={dev_wu.max():.5f}")
  assert p0_u_iv[0] > u_min + cs_exc and p0_u_iv[1] < u_max - cs_exc and np.all(dev_wu < w1)
  p0_xi_iv = (float(psi.eval_iv((np.array([p0_q_iv[0]]), np.array([p0_q_iv[1]])))[0][0]),
        float(psi.eval_iv((np.array([p0_q_iv[0]]), np.array([p0_q_iv[1]])))[1][0]))
  # [3] Entry Bridge G_R -> Sigma_in = {z = r2}
  d_br = 3.0e-7
  s_gc = 1.964896
  for _ in range(10): s_gc = float(np.polyval(C_MID_POLY, u_tilde_gamma + k_gamma * s_gc))
  s_half_gr = rd_up((w1 + 1e-4) / (1.0 - 0.30 * k_gamma))
  u_gr_lo = rd_dn(rd_dn(u_tilde_gamma - d_br) + rd_dn(k_gamma * rd_dn(s_gc - s_half_gr)))
  u_gr_hi = rd_up(rd_up(u_tilde_gamma + d_br) + rd_up(k_gamma * rd_up(s_gc + s_half_gr)))
  c_gr = eval_poly_iv(C_MID_IV, iv_pt(u_gr_lo, u_gr_hi))
  assert rd_dn(c_gr[0][0] - w1) > rd_up(s_gc - s_half_gr) and rd_up(c_gr[1][0] + w1) < rd_dn(s_gc + s_half_gr)
  kt_gr_iv, dkt_gr_iv, d2kt_gr_iv = eval_kt_iv(iv_pt(u_gr_lo, u_gr_hi))
  dc_gr_iv = eval_poly_iv(dC_MID_IV, iv_pt(u_gr_lo, u_gr_hi))
  d2c_gr_iv = eval_poly_iv(d2C_MID_IV, iv_pt(u_gr_lo, u_gr_hi))
  denom_kg_gr = iv_sub((1.0, 1.0), iv_mul_c((dc_gr_iv[0][0], dc_gr_iv[1][0]), k_gamma))
  denom_kg_gr_leaf_lo = rd_dn(1.0 - rd_up(k_gamma * rd_up(dc_gr_iv[1][0] + alpha_thin)))
  denom_kg_gr_leaf_hi = rd_up(1.0 - rd_dn(k_gamma * rd_dn(dc_gr_iv[0][0] - alpha_thin)))
  assert denom_kg_gr[0] > 0.5 and denom_kg_gr_leaf_lo > 0.5
  c_ugam_iv = eval_poly_iv(C_MID_IV, iv_pt(U_GAM))
  res_ugam = iv_abs(iv_sub((U_GAM, U_GAM), iv_add((u_tilde_gamma, u_tilde_gamma), iv_mul_c((c_ugam_iv[0][0], c_ugam_iv[1][0]), k_gamma))))[1]
  q_gr_rad = rd_up(rd_up(rd_up(d_br + res_ugam) / denom_kg_gr[0]) +
           rd_up(iv_abs(iv_sub(iv_div((k_gamma, k_gamma), denom_kg_gr), (kt_gr_iv[0][0], kt_gr_iv[1][0])))[1] * w1) + 1e-12)
  n_sl = 6
  s_edges = np.linspace(s_gc - s_half_gr, s_gc + s_half_gr, n_sl + 1)
  s_mids = 0.5 * (s_edges[:-1] + s_edges[1:])
  ds_sl = rd_up(0.5 * (s_edges[1:] - s_edges[:-1]) + 1e-12)
  def build_bridge_st(ut_arr, dut_arr, sm_arr, ds_arr, with_W=False):
    B = len(ut_arr)
    um = ut_arr + k_gamma * sm_arr
    m = np.stack([um + sm_arr, um - sm_arr, np.full(B, 27.0)], axis=1)
    Q = np.zeros((B, 3, 3))
    Q[:,0,0]=1.0; Q[:,1,0]=1.0; Q[:,0,1]=k_gamma+1.0; Q[:,1,1]=k_gamma-1.0; Q[:,2,2]=1.0
    r = [(-rd_up(dut_arr+1e-12), rd_up(dut_arr+1e-12)), (-rd_up(ds_arr+1e-12), rd_up(ds_arr+1e-12)), iv_0(B)]
    st = {"m": m, "Q": Q, "r": r}
    Q_iv = iv_Q(Q)
    Y0 = [iv_add((m[:,i], m[:,i]), mat_vec(Q_iv, r)[i]) for i in range(3)]
    F0 = lorenz_f_iv(Y0[0], Y0[1], Y0[2])
    if with_W:
      km1, kp1 = k_gamma - 1.0, k_gamma + 1.0
      W0 = [[F0[2], iv_mul_c(F0[2], km1)], [iv_neg(F0[2]), iv_mul_c(F0[2], -kp1)],
          [iv_sub(F0[1], F0[0]), iv_sub(iv_mul_c(F0[1], kp1), iv_mul_c(F0[0], km1))]]
      dc_gr = eval_poly_iv(dC_MID_IV, iv_full(B, u_gr_lo, u_gr_hi))
      sp_iv = (rd_dn(dc_gr[0] - alpha_thin), rd_up(dc_gr[1] + alpha_thin))
      v0 = [iv_add(iv_1(B), sp_iv), iv_sub(iv_1(B), sp_iv), iv_0(B)]
      w0_c0 = iv_cross_z0(v0, F0)
      W0_2 = [[w0_c0[i], W0[i][1]] for i in range(3)]
      Qw2 = init_qr(w0_c0, B)
      st["Qw"] = Qw2; st["Wc"] = mat_mul(mat3_inv_point(Qw2), W0_2)
      spp_iv = iv_full(B, -K2, K2)
      Jv0 = df_mul_vec(Y0[0], Y0[1], Y0[2], v0)
      wt0 = [iv_add(iv_mul(iv_neg(spp_iv), F0[2]), iv_sub(iv_mul(v0[1], Jv0[2]), iv_mul(v0[2], Jv0[1]))),
           iv_add(iv_neg(iv_mul(spp_iv, F0[2])), iv_sub(iv_mul(v0[2], Jv0[0]), iv_mul(v0[0], Jv0[2]))),
           iv_add(iv_mul(spp_iv, iv_add(F0[1], F0[0])), iv_sub(iv_mul(v0[0], Jv0[1]), iv_mul(v0[1], Jv0[0])))]
      Qv = init_qr(v0, B)
      st["Qv"] = Qv; st["vc"] = mat_vec(mat3_inv_point(Qv), v0)
      st["wtc"] = mat_vec(mat3_inv_point(Qw2), wt0)
    return st, F0
  def hit_to_u1u3(res):
    B = len(res["u0"]); mr, Qr, rr, dt_iv, Yc = res["mr"], res["Qr"], res["r"], res["dt"], res["Yc"]
    c_a, a1_a, a3_a = scalar_to_arr(c_eig, B), scalar_to_arr(a1_iv, B), scalar_to_arr(a3_iv, B)
    u1_0 = iv_mul(c_a, iv_sub((mr[:,1],mr[:,1]), iv_mul(a3_a, (mr[:,0],mr[:,0]))))
    u3_0 = iv_mul(c_a, iv_sub(iv_mul(a1_a, (mr[:,0],mr[:,0])), (mr[:,1],mr[:,1])))
    for j in range(3):
      q0, q1 = (Qr[:,0,j], Qr[:,0,j]), (Qr[:,1,j], Qr[:,1,j])
      u1_0 = iv_add(u1_0, iv_mul(iv_mul(c_a, iv_sub(q1, iv_mul(a3_a, q0))), rr[j]))
      u3_0 = iv_add(u3_0, iv_mul(iv_mul(c_a, iv_sub(iv_mul(a1_a, q0), q1)), rr[j]))
    u1_c = iv_mul(c_a, iv_sub(Yc[1], iv_mul(a3_a, Yc[0])))
    u3_c = iv_mul(c_a, iv_sub(iv_mul(a1_a, Yc[0]), Yc[1]))
    cu2 = iv_mul(c_a, Yc[2])
    du1_dt = iv_sub(iv_mul(scalar_to_arr(l1_iv, B), u1_c), iv_mul(cu2, iv_add(u1_c, u3_c)))
    du3_dt = iv_add(iv_mul(scalar_to_arr(l3_iv, B), u3_c), iv_mul(cu2, iv_add(u1_c, u3_c)))
    return iv_add(u1_0, iv_mul(dt_iv, du1_dt)), iv_add(u3_0, iv_mul(dt_iv, du3_dt))
  stL, F0L = build_bridge_st(np.full(n_sl, u_tilde_gamma - d_br), np.zeros(n_sl), s_mids, ds_sl)
  assert np.all(F0L[2][1] < 0.0)
  resL = integrate_to_z_down(stL, z_tgt=r2, must_rise_above=False, order=9, check_no_z27_after0=True)
  assert np.all(hit_to_u1u3(resL)[0][1] < -u1_ws_max)
  stR, F0R = build_bridge_st(np.full(n_sl, u_tilde_gamma + d_br), np.zeros(n_sl), s_mids, ds_sl)
  assert np.all(F0R[2][1] < 0.0)
  resR = integrate_to_z_down(stR, z_tgt=r2, must_rise_above=False, order=9, check_no_z27_after0=True)
  assert np.all(hit_to_u1u3(resR)[0][0] > u1_ws_max)
  n_sub = 8
  ut_sub_e = np.linspace(u_tilde_gamma - d_br, u_tilde_gamma + d_br, n_sub + 1)
  ut_g_arr = np.repeat(0.5*(ut_sub_e[:-1]+ut_sub_e[1:]), n_sl)
  dut_g_arr = np.repeat(rd_up(0.5*(ut_sub_e[1:]-ut_sub_e[:-1])+1e-12), n_sl)
  stG, F0G = build_bridge_st(ut_g_arr, dut_g_arr, np.tile(s_mids, n_sub), np.tile(ds_sl, n_sub), with_W=True)
  assert np.all(F0G[2][1] < 0.0)
  resG = integrate_to_z_down(stG, z_tgt=r2, must_rise_above=False, order=9, check_no_z27_after0=True)
  uG1, uG3 = hit_to_u1u3(resG)
  assert np.all(iv_abs(uG1)[1] <= delta1) and np.all(iv_abs(uG3)[1] <= r3)
  B_G = len(ut_g_arr)
  WuG = mat_mul(mat_PT(B_G), resG["W"])
  w3_G_lo = iv_abs(WuG[2][0])[0]; assert np.all((WuG[2][0][0] > 0.0) | (WuG[2][0][1] < 0.0))
  R_in_thin = float(np.max(rd_up(np.maximum(iv_abs(WuG[0][0])[1], iv_abs(WuG[1][0])[1]) / w3_G_lo)))
  assert R_in_thin <= R_init
  c_G = scalar_to_arr(c_eig, B_G); a1_G = scalar_to_arr(a1_iv, B_G); a3_G = scalar_to_arr(a3_iv, B_G)
  vhG = resG["vhit"]
  du1_in = iv_mul(c_G, iv_sub(vhG[1], iv_mul(a3_G, vhG[0])))
  du3_in = iv_mul(c_G, iv_sub(iv_mul(a1_G, vhG[0]), vhG[1]))
  c_in_lo = float(np.min(rd_dn(iv_abs(du1_in)[0] - rd_up(k_s_ws * iv_abs(du3_in)[1]))))
  c_in_hi = float(np.max(rd_up(iv_abs(du1_in)[1] + rd_up(k_s_ws * iv_abs(du3_in)[1]))))
  assert c_in_lo > 1.0
  p0_in_hi = float(np.max(rd_up(iv_abs(du3_in)[1] / iv_abs(du1_in)[0])))
  assert p0_in_hi < k_d
  r0_in_hi = float(np.max(rd_up(rd_up(2.0 * c_hi * iv_abs(resG["curv"])[1]) *
                  rd_up(iv_abs(resG["du"])[1]**3 / rd_dn(iv_abs(du1_in)[0]**3)))))
  G2_in_lo = rd_dn(-iv_add(iv_mul_c(l2_iv, r2), nl_u2)[1])
  assert G2_in_lo > 2.5
  G1_in_hi = rd_up(rd_up(l1_iv[1] * delta1) + rd_up(c_r2_hi * rd_up(delta1 + r3)))
  G3_in_hi = rd_up(rd_up(abs(l3_iv[0]) * r3) + rd_up(c_r2_hi * rd_up(delta1 + r3)))
  q0_in_hi = rd_up(rd_up(G3_in_hi + rd_up(p0_in_hi * G1_in_hi)) / G2_in_lo)
  assert rd_up(l3_iv[1] + c_r2_hi) < l2_iv[0]
  G33m11_in_hi = rd_up(rd_up(l1_iv[1] - l3_iv[0]) + rd_up(2.0 * c_r2_hi))
  G33m22_in_hi = rd_up(rd_up(l2_iv[1] - l3_iv[0]) + c_r2_hi)
  s0_in_hi = rd_up(rd_up(G31_hi_b + rd_up(r0_in_hi * G1_in_hi) + rd_up(p0_in_hi * rd_up(G33m11_in_hi + rd_up(G13_hi_b * p0_in_hi))) +
               rd_up(q0_in_hi * rd_up(G21_hi_b + rd_up(G23_hi_b * p0_in_hi)))) / G2_in_lo)
  t0_in_hi = rd_up(rd_up(G32_hi_b + rd_up(p0_in_hi * rd_up(G12_hi_b + rd_up(G13_hi_b * q0_in_hi))) +
               rd_up(q0_in_hi * rd_up(G33m22_in_hi + rd_up(G23_hi_b * q0_in_hi))) + rd_up(G1_in_hi * s0_in_hi)) / G2_in_lo)
  P_pk = max(0.05, rd_up(p0_in_hi * 1.05)); Q_pk = max(0.05, rd_up(q0_in_hi * 1.05))
  R_pk = max(0.25, rd_up(r0_in_hi * 1.05)); S_pk = max(0.25, rd_up(s0_in_hi * 1.05)); T_pk = max(0.25, rd_up(t0_in_hi * 1.05))
  rates1, forcs1 = verify_surface_pde_box(P_pk, Q_pk, R_pk, S_pk, T_pk)
  T_half = rd_dn(0.5 * T_min)
  vals_half = [rd_up(rd_up(v0 * iv_exp_scalar((-rd_up(r_*T_half), -rd_dn(r_*T_half)))[1]) + rd_up(f_ / r_))
         for v0, r_, f_ in zip([p0_in_hi, q0_in_hi, r0_in_hi, s0_in_hi, t0_in_hi], rates1, forcs1)]
  P_h, Q_h, R_h, S_h, T_h = [max(b_min, rd_up(vh * 1.05)) for vh, b_min in zip(vals_half, [0.05, 0.02, 0.25, 0.05, 0.05])]
  rates2, forcs2 = verify_surface_pde_box(P_h, Q_h, R_h, S_h, T_h)
  vals_ex = [rd_up(rd_up(vh * iv_exp_scalar((-rd_up(r_*T_half), -rd_dn(r_*T_half)))[1]) + rd_up(f_ / r_))
         for vh, r_, f_ in zip(vals_half, rates2, forcs2)]
  q_ex_hi = min(R_exit, vals_ex[1])
  kappa_ex_hi = vals_ex[4]
  wt_u_in = mat_vec(mat_PT(B_G), resG["W_tot"])
  denom_Z0 = rd_dn(iv_abs(du1_in)[0] * iv_abs(WuG[2][0])[0])
  Z0_in = [float(np.max(rd_up(iv_abs(wt_u_in[i])[1] / denom_Z0))) for i in range(3)]
  e_gZ = [iv_exp_scalar((-rd_up(gam_Z[i]*T_min), -rd_dn(gam_Z[i]*T_min)))[1] for i in range(3)]
  Z_pk = [max(Z0_in[0], Zb1), max(Z0_in[1], Zb2), max(Z0_in[2], Zb3)]
  assert rd_up(rd_up(B12_hi * Z_pk[1]) + rd_up(B13_hi * Z_pk[2]) + F1_Z) < rd_dn(gam_Z[0] * Z_pk[0])
  assert rd_up(rd_up(B21_hi * Z_pk[0]) + rd_up(B23_hi * Z_pk[2]) + F2_Z) < rd_dn(gam_Z[1] * Z_pk[1])
  assert rd_up(rd_up(B31_hi * Z_pk[0]) + rd_up(B32_hi * Z_pk[1]) + F3_Z) < rd_dn(gam_Z[2] * Z_pk[2])
  Z_at_T = [
    rd_up(rd_up(Z0_in[0]*e_gZ[0]) + rd_up(rd_up(rd_up(B12_hi*Z_pk[1]) + rd_up(B13_hi*Z_pk[2]) + F1_Z) / gam_Z[0])),
    rd_up(rd_up(Z0_in[1]*e_gZ[1]) + rd_up(rd_up(rd_up(B21_hi*Z_pk[0]) + rd_up(B23_hi*Z_pk[2]) + F2_Z) / gam_Z[1])),
    rd_up(rd_up(Z0_in[2]*e_gZ[2]) + rd_up(rd_up(rd_up(B31_hi*Z_pk[0]) + rd_up(B32_hi*Z_pk[1]) + F3_Z) / gam_Z[2])),
  ]
  mono_B0_exact = rd_dn(dom_mono_lo - rd_up(Z_at_T[2] + dG1_rat_hi))
  assert mono_B0_exact > 0.2
  tau_in_min = float(resG["tau"][0].min()); tau_in_max = float(resG["tau"][1].max())
  w3_in_max = float(iv_abs(WuG[2][0])[1].max()); w3_in_min = float(iv_abs(WuG[2][0])[0].min())
  print(f"[3] Entry bridge G_R verified: |u1|<={iv_abs(uG1)[1].max():.5f}, c_in in [{c_in_lo:.1f},{c_in_hi:.1f}], kappa_ex<={kappa_ex_hi:.4f}, mono_B0>={mono_B0_exact:.3f}")
  # [4] Exit Bridge Sigma_out+ -> N_R^thin (with 2nd-var curvature & G_R monotonicity!)
  n_u2_ex = 130; n_sig_ex = 2; n_ex = n_u2_ex * n_sig_ex
  u2_edges = np.linspace(u2_exit_lo, u2_exit_hi, n_u2_ex + 1)
  u2_mids_1 = 0.5*(u2_edges[:-1]+u2_edges[1:]); du2_ex_1 = rd_up(0.5*(u2_edges[1:]-u2_edges[:-1]) + 1e-12)
  sig_edges = np.linspace(-q_ex_hi, q_ex_hi, n_sig_ex + 1)
  sig_lo_ex = np.tile(sig_edges[:-1], n_u2_ex); sig_hi_ex = np.tile(sig_edges[1:], n_u2_ex)
  u2_mids = np.repeat(u2_mids_1, n_sig_ex); du2_ex = np.repeat(du2_ex_1, n_sig_ex)
  dy_ex_err = rd_up(a1_rad*r1 + a3_rad*u3_exit_hi + 1e-12)
  m_ex = np.stack([np.full(n_ex, r1), np.full(n_ex, a1_m*r1), u2_mids], axis=1)
  Q_ex = np.zeros((n_ex, 3, 3)); Q_ex[:,2,0]=1.0; Q_ex[:,0,1]=1.0; Q_ex[:,1,1]=a3_m; Q_ex[:,1,2]=1.0
  r_ex = [(-du2_ex, du2_ex), iv_full(n_ex, -u3_exit_hi, u3_exit_hi), iv_full(n_ex, -dy_ex_err, dy_ex_err)]
  Q_ex_iv = iv_Q(Q_ex)
  Y_ex0 = [iv_add((m_ex[:,i], m_ex[:,i]), mat_vec(Q_ex_iv, r_ex)[i]) for i in range(3)]
  F_ex0 = lorenz_f_iv(Y_ex0[0], Y_ex0[1], Y_ex0[2])
  sig_ex_iv = (sig_lo_ex, sig_hi_ex)
  a3_ex = scalar_to_arr(a3_iv, n_ex)
  v_ex_raw = [sig_ex_iv, iv_mul(a3_ex, sig_ex_iv), iv_1(n_ex)]
  w_ex_c0 = iv_cross(v_ex_raw, F_ex0)
  w_ex_u3 = [iv_mul(a3_ex, F_ex0[2]), iv_neg(F_ex0[2]), iv_sub(F_ex0[1], iv_mul(a3_ex, F_ex0[0]))]
  detP_iv = iv_sub(a1_iv, a3_iv); PinvT_detP = mat_PinvT_detP(n_ex)
  W0_ex_P = [[iv_div(PinvT_detP[i][j], scalar_to_arr(detP_iv, n_ex)) for j in range(3)] for i in range(3)]
  W0_ex = [[w_ex_c0[i], W0_ex_P[i][0], W0_ex_P[i][1], W0_ex_P[i][2], w_ex_u3[i]] for i in range(3)]
  Qw_ex = init_qr(w_ex_c0, n_ex)
  Jv_ex0 = df_mul_vec(Y_ex0[0], Y_ex0[1], Y_ex0[2], v_ex_raw)
  wt_ex0 = iv_cross(v_ex_raw, Jv_ex0)
  V_ex_rk = np.zeros((n_ex, 3)); V_ex_rk[:, 2] = 1.0
  alpha_ex = est_dtau_xv(m_ex, V_ex_rk)
  Bw_ex0 = B_mul_vec(Y_ex0[0], Y_ex0[1], Y_ex0[2], w_ex_c0)
  v_ex0 = [iv_add(v_ex_raw[i], iv_mul((alpha_ex, alpha_ex), F_ex0[i])) for i in range(3)]
  wt_ex0 = [iv_add(wt_ex0[i], iv_mul((alpha_ex, alpha_ex), Bw_ex0[i])) for i in range(3)]
  Qv_ex = init_qr(v_ex0, n_ex)
  st_ex = {"m": m_ex, "Q": Q_ex, "r": r_ex, "Qw": Qw_ex, "Wc": mat_mul(mat3_inv_point(Qw_ex), W0_ex),
       "Qv": Qv_ex, "vc": mat_vec(mat3_inv_point(Qv_ex), v_ex0), "wtc": mat_vec(mat3_inv_point(Qw_ex), wt_ex0)}
  res_ex = integrate_to_z_down(st_ex, z_tgt=27.0, must_rise_above=True, order=8)
  dev_ex = centered_dev_s(res_ex)
  assert np.all(res_ex["hu"][0] > u_min + cs_exc) and np.all(res_ex["hu"][1] < u_max - cs_exc) and np.all(dev_ex < w1)
  exp_div_ex = iv_exp_vec(iv_neg(iv_mul(DIV_IV, res_ex["tau"])))
  det_ex_hi = rd_up(rd_up(rd_up(detP_iv[1] * G1_exit_iv[1]) / rd_dn(2.0 * iv_abs(res_ex["F"][2])[0])) * exp_div_ex[1])
  curv_ex_hi = float(np.max(rd_up(iv_abs(res_ex["curv"])[1] + rd_up(rd_up(det_ex_hi / rd_dn(iv_abs(res_ex["du"])[0]**3)) * kappa_ex_hi))))
  assert curv_ex_hi < K2, f"Exit bridge curv_ex_hi={curv_ex_hi} >= K2"
  W_ex, Fz_ex = res_ex["W"], res_ex["F"][2]
  du_ex_cols = [iv_div(iv_mul_c(iv_sub(W_ex[0][j], W_ex[1][j]), 0.5), Fz_ex) for j in [1, 2, 3]]
  r_ex_iv = iv_full(n_ex, -R_exit, R_exit)
  du_ex_tot = iv_add(du_ex_cols[2], iv_add(iv_mul(du_ex_cols[0], r_ex_iv), iv_mul(du_ex_cols[1], r_ex_iv)))
  ex_du_lo = float(iv_abs(du_ex_tot)[0].min()); ex_du_hi = float(iv_abs(du_ex_tot)[1].max())
  assert ex_du_lo > 0.0
  dc_ex_u0 = eval_poly_iv(dC_MID_IV, (res_ex["u0"], res_ex["u0"]))
  d2c_ex_hu = eval_poly_iv(d2C_MID_IV, iv_hull((res_ex["u0"], res_ex["u0"]), res_ex["hu"]))
  a_ex = iv_neg(iv_add(iv_1(n_ex), dc_ex_u0))
  b_ex = iv_neg(iv_sub(iv_1(n_ex), dc_ex_u0))
  CQw_ex, Wc_ex = res_ex["CQw"], res_ex["Wc_hit"]
  row_ex = [iv_add(iv_mul(a_ex, CQw_ex[0][j]), iv_mul(b_ex, CQw_ex[1][j])) for j in range(3)]
  wc_ex_tot = [iv_add(Wc_ex[j][3], iv_add(iv_mul(Wc_ex[j][1], r_ex_iv), iv_mul(Wc_ex[j][2], r_ex_iv))) for j in range(3)]
  num_ex = iv_dot3(row_ex, wc_ex_tot)
  sl0_ex = iv_div(num_ex, iv_mul(iv_mul_c(Fz_ex, 2.0), du_ex_tot))
  sl1_ex = iv_mul(d2c_ex_hu, iv_sub(res_ex["hu"], (res_ex["u0"], res_ex["u0"])))
  ex_sl_dev = float(np.max(iv_abs(iv_sub(sl0_ex, sl1_ex))[1]))
  assert ex_sl_dev < alpha_thin, f"Exit bridge ex_sl_dev={ex_sl_dev} >= alpha_thin"
  du_ex_u3_hi = iv_abs(iv_div(iv_mul_c(iv_sub(W_ex[0][4], W_ex[1][4]), 0.5), Fz_ex))[1]
  ex_d2_tot_hi = rd_up(iv_abs(res_ex["d2u"])[1] + rd_up(du_ex_u3_hi * kappa_ex_hi))
  ex_d2_over_d1_hi = float(np.max(rd_up(ex_d2_tot_hi / iv_abs(res_ex["du"])[0])))
  tau_ex_min = float(res_ex["tau"][0].min()); tau_ex_max = float(res_ex["tau"][1].max())
  A_tau_loc = rd_up(1.0 / du1_min_rate)
  c_in_ut_lo = rd_dn(c_in_lo / denom_kg_gr_leaf_hi)
  log_num_B0 = iv_log_scalar((rd_dn(rd_up(r1 + u1_ws_max) / c_in_ut_lo), rd_up(rd_up(r1 + u1_ws_max) / c_in_ut_lo)))[1]
  C_tau_loc = rd_up(rd_up(tau_in_max + tau_ex_max) + rd_up(A_tau_loc * log_num_B0))
  A_phi_loc = rd_up(w3_rate_hi / du1_min_rate)
  log_pref_phi = iv_log_scalar((rd_dn(ex_du_hi * w3_in_max), rd_up(ex_du_hi * w3_in_max)))[1]
  C_phi_loc = rd_up(log_pref_phi + rd_up(A_phi_loc * log_num_B0))
  df_gr_lo = rd_dn(ex_du_lo * rd_dn(w3_gain_lo * w3_in_min))
  assert df_gr_lo > 20.0
  dlogw_ex_hi = float(iv_abs(eval_w_iv(res_ex["hu"])[1])[1].max())
  dlogw_gr_in_hi = float(iv_abs(eval_w_iv(iv_pt(u_gr_lo, u_gr_hi))[1])[1].max())
  kt_ex_o, dkt_ex_o, d2kt_ex_o = eval_kt_iv(res_ex["hu"])
  d2c_ex_o = eval_poly_iv(d2C_MID_IV, res_ex["hu"])
  p2_out_ex = float(np.max(rd_up(rd_up(iv_abs(d2kt_ex_o)[1]*w1) + rd_up(2.0*iv_abs(dkt_ex_o)[1]*alpha_thin) +
                   rd_up(iv_abs(kt_ex_o)[1]*rd_up(curv_ex_hi + iv_abs(d2c_ex_o)[1])))))
  dq_du_gr_lo = rd_dn(1.0 - rd_up(float(iv_abs(dkt_gr_iv)[1][0])*w1) - rd_up(float(iv_abs(kt_gr_iv)[1][0])*alpha_thin))
  dpi_ex_lo = rd_dn(1.0 - rd_up(float(iv_abs(dkt_ex_o)[1].max())*w1) - rd_up(float(iv_abs(kt_ex_o)[1].max())*alpha_thin))
  dpi_ex_hi = rd_up(1.0 + rd_up(float(iv_abs(dkt_ex_o)[1].max())*w1) + rd_up(float(iv_abs(kt_ex_o)[1].max())*alpha_thin))
  q2_in_gr = rd_up(rd_up(float(iv_abs(d2kt_gr_iv)[1][0])*w1) + rd_up(2.0*float(iv_abs(dkt_gr_iv)[1][0])*alpha_thin) +
           rd_up(float(iv_abs(kt_gr_iv)[1][0])*rd_up(K2 + float(iv_abs(d2c_gr_iv)[1][0]))))
  exp_gap_B0 = iv_exp_scalar((rd_dn(rd_dn(du1_min_rate - w3_rate_hi) * T_min), rd_up(rd_dn(du1_min_rate - w3_rate_hi) * T_min)))[0]
  v1_over_w3_lo = rd_dn(rd_dn(c_in_lo / w3_in_max) * exp_gap_B0)
  du2_over_w3_hi = rd_up(1.0 / rd_dn(detP_iv[0] * G1_exit_iv[0]))
  ex_rate_hi = rd_up(rd_up(ex_d2_over_d1_hi * du2_over_w3_hi) +
             rd_up(rd_up(rd_up(p2_out_ex / dpi_ex_lo) + rd_up(dlogw_ex_hi * dpi_ex_hi)) * ex_du_hi))
  in_rate_hi = rd_up(rd_up(dlogw_gr_in_hi + rd_up(q2_in_gr / dq_du_gr_lo)) / rd_dn(w3_gain_lo * w3_in_min))
  gr_mono_ratio = rd_dn(rd_dn(mono_B0_exact * v1_over_w3_lo) / rd_up(ex_rate_hi + in_rate_hi))
  assert gr_mono_ratio > 2.0, f"G_R weighted monotonicity ratio={gr_mono_ratio}"
  print(f"[4] Exit bridge verified: dev<={dev_ex.max():.5f}, sl<={ex_sl_dev:.5f}, curv<={curv_ex_hi:.4f}<{K2}, d2/d1<={ex_d2_over_d1_hi:.3f}, df_GR>={df_gr_lo:.1f}, gr_mono>={gr_mono_ratio:.1f}")
  print(f"    Analytic G_R log bounds: tau <= {C_tau_loc:.3f} + {A_tau_loc:.4f}*log(1/d), phi <= {C_phi_loc:.3f} + {A_phi_loc:.4f}*log(1/d)")
  # [5] Zero-Width Centerline Points + 2-Stage {x = 1.0} Coverage
  d_mid = 0.18
  t5 = time.time()
  near_pts = {}
  for name, is_R in [("N_R+", True), ("N_L+", False)]:
    ut_g = u_tilde_gamma if is_R else -u_tilde_gamma
    ut_ab = ut_g + np.concatenate([
      np.geomspace(d_br, 0.015, 1200),
      np.geomspace(0.015, d_mid, 2200)[1:],
    ])
    u_ab = ut_ab.copy()
    for _ in range(10):
      s_ab = np.polyval(C_MID_POLY, u_ab) if is_R else -np.polyval(C_MID_POLY, -u_ab)
      u_ab = ut_ab + k_gamma * s_ab
    q_ab_end_p = float(u_ab[-1]) if is_R else float(-u_ab[-1])
    if is_R:
      q_ext = np.concatenate([
        U_GAM + np.geomspace(max(0.14, q_ab_end_p - U_GAM), 0.55, 1800)[1:],
        np.linspace(U_GAM + 0.55, U_GAM + 2.0, 2600)[1:],
        np.linspace(U_GAM + 2.0, u_max, 2200)[1:],
      ])
      u_ext = q_ext
    else:
      q_ext = np.concatenate([
        (U_GAM - np.geomspace(max(0.14, U_GAM - q_ab_end_p), 0.55, 1800))[1:],
        np.linspace(U_GAM - 0.55, U_GAM - 2.0, 2600)[1:],
        np.linspace(U_GAM - 2.0, u_min, 2200)[1:],
      ])
      u_ext = -q_ext
    u_p = np.concatenate([u_ab, u_ext])
    s_p = np.polyval(C_MID_POLY, u_p) if is_R else -np.polyval(C_MID_POLY, -u_p)
    Bp = len(u_p)
    q_p = u_p if is_R else -u_p
    c_p_iv = eval_poly_iv(C_MID_IV, (q_p, q_p))
    if not is_R: c_p_iv = iv_neg(c_p_iv)
    x_p_iv = iv_add((u_p, u_p), c_p_iv); y_p_iv = iv_sub((u_p, u_p), c_p_iv)
    rx_p = iv_rad(x_p_iv); ry_p = iv_rad(y_p_iv)
    m_p = np.stack([iv_mid(x_p_iv), iv_mid(y_p_iv), np.full(Bp, 27.0)], axis=1)
    Q_p = np.broadcast_to(np.eye(3), (Bp, 3, 3)).copy()
    r_p = [(-rx_p, rx_p), (-ry_p, ry_p), iv_0(Bp)]
    res_p = integrate_to_z_down({"m": m_p, "Q": Q_p, "r": r_p, "rc": r_p}, z_tgt=27.0, must_rise_above=True, order=8)
    hu_p = res_p["hcu"]; hs_p = res_p["hcs"]
    kt_hp, _, _ = eval_kt_iv(hu_p)
    f0_p = iv_sub(hu_p, iv_mul(kt_hp, iv_sub(hs_p, eval_poly_iv(C_MID_IV, hu_p))))
    near_pts[name] = {"q": q_p, "f0": f0_p, "tau": res_p["tau"], "u_p": u_ab}
  print(f"[5P] Zero-width centerline points ({len(near_pts['N_R+']['q'])}/side, {time.time()-t5:.2f}s): max f0 rad = {max(iv_rad(near_pts['N_R+']['f0']).max(), iv_rad(near_pts['N_L+']['f0']).max()):.3e}")
  def build_strip_st(is_R, ut_lo, ut_hi, with_fib=True, to_x1=False, ns_arr=None, only_1st=False):
    B0 = len(ut_lo); ut_m = 0.5*(ut_lo + ut_hi)
    dut = np.maximum(rd_up(ut_hi - ut_m), rd_up(ut_m - ut_lo))
    u_mc = ut_m.copy()
    for _ in range(10):
      s_mc = np.polyval(C_MID_POLY, u_mc) if is_R else -np.polyval(C_MID_POLY, -u_mc)
      u_mc = ut_m + k_gamma * s_mc
    s_mc = np.polyval(C_MID_POLY, u_mc) if is_R else -np.polyval(C_MID_POLY, -u_mc)
    dc_mc = np.polyval(dC_MID_MID, u_mc) if is_R else np.polyval(dC_MID_MID, -u_mc)
    d2c_mc = np.polyval(d2C_MID_MID, u_mc) if is_R else -np.polyval(d2C_MID_MID, -u_mc)
    u_folded = u_mc if is_R else -u_mc
    kt_mc, _, _ = eval_kt_iv((u_folded, u_folded)); kt_mv = iv_mid(kt_mc)
    k_lvl = np.full(B0, k_gamma) if to_x1 else (kt_mv / (1.0 + kt_mv * dc_mc))
    denom_p = rd_dn(1.0 - rd_up(k_gamma * dc_mc))
    denom_lvl = rd_dn(1.0 - rd_up(k_lvl * dc_mc))
    denom_lvl_hi = rd_up(1.0 - rd_dn(k_lvl * dc_mc))
    assert np.all(denom_p > 0.0) and np.all(denom_lvl > 0.0)
    xi_s_est = rd_up((w1 + 0.0005) / denom_lvl)
    xi_u_est = rd_up((dut + np.abs(k_lvl - k_gamma)*xi_s_est + (0.0 if to_x1 else 0.0002)) / denom_p)
    du_max = rd_up(xi_u_est + rd_up(np.abs(k_lvl) * xi_s_est))
    u_span = (rd_dn(u_mc - du_max), rd_up(u_mc + du_max))
    u_span_f = u_span if is_R else iv_neg(u_span)
    d2c_box = eval_poly_iv(d2C_MID_IV, u_span_f)
    dc_um = eval_poly_iv(dC_MID_IV, (u_folded, u_folded))
    res_sl = iv_abs(iv_sub((dc_mc, dc_mc), dc_um))[1]
    curv_e = rd_up(rd_up(0.5*rd_up(iv_abs(d2c_box)[1]*rd_up(du_max*du_max))) + rd_up(res_sl*du_max))
    c_um = eval_poly_iv(C_MID_IV, (u_folded, u_folded))
    if not is_R: c_um = iv_neg(c_um)
    res_s0 = iv_abs(iv_sub((s_mc, s_mc), c_um))[1]
    res_ut0 = iv_abs(iv_sub(iv_sub((u_mc, u_mc), iv_mul_c((s_mc, s_mc), k_gamma)), (ut_m, ut_m)))[1]
    xi_s_rad = rd_up(rd_up(w1 + curv_e + res_s0)/denom_lvl + 1e-11)
    xi_u_rad = rd_up(rd_up(dut + res_ut0 + rd_up(np.abs(k_lvl - k_gamma)*xi_s_rad))/denom_p + 1e-11)
    assert np.all(rd_up(xi_u_rad + rd_up(np.abs(k_lvl)*xi_s_rad)) <= du_max)
    dc_sp0 = eval_poly_iv(dC_MID_IV, u_span_f)
    kt_sp0, _, _ = eval_kt_iv(u_span_f)
    denom_kg_b = iv_sub(iv_1(B0), iv_mul_c(dc_sp0, k_gamma))
    assert np.all(denom_kg_b[0] > 0.5)
    dq_rad_b = rd_up(rd_up(rd_up(dut + res_ut0 + rd_up(k_gamma * res_s0)) / denom_kg_b[0]) +
             rd_up(iv_abs(iv_sub(iv_div(iv_full(B0, k_gamma), denom_kg_b), kt_sp0))[1] * w1) + 1e-12)
    q_span_f = (rd_dn(u_folded - dq_rad_b), rd_up(u_folded + dq_rad_b))
    if ns_arr is None:
      bin_idx = np.arange(B0); s_off = np.zeros(B0); xi_s_sub = xi_s_rad; is_ctr = np.ones(B0, dtype=bool)
    else:
      bi_l, so_l, sr_l, ic_l = [], [], [], []
      for i in range(B0):
        ns = int(ns_arr[i]); assert ns >= 1 and ns % 2 == 1
        se = np.linspace(-xi_s_rad[i], xi_s_rad[i], ns + 1)
        for j in range(ns):
          bi_l.append(i); so_l.append(0.5*(se[j]+se[j+1]))
          sr_l.append(rd_up(0.5*(se[j+1]-se[j]) + 1e-12))
          ic_l.append(j == ns // 2)
      bin_idx = np.array(bi_l, dtype=np.int32); s_off = np.array(so_l)
      xi_s_sub = np.array(sr_l); is_ctr = np.array(ic_l, dtype=bool)
    assert np.all(xi_s_sub[is_ctr] > rd_up(rd_up(curv_e + res_s0) / denom_lvl))
    B = len(bin_idx)
    u_mc_e = u_mc[bin_idx]; s_mc_e = s_mc[bin_idx]; dc_mc_e = dc_mc[bin_idx]; d2c_mc_e = d2c_mc[bin_idx]
    k_lvl_e = k_lvl[bin_idx]; xi_u_e = xi_u_rad[bin_idx]; ut_m_e = ut_m[bin_idx]
    u_span_fe = (u_span_f[0][bin_idx], u_span_f[1][bin_idx])
    q_span_fe = (q_span_f[0][bin_idx], q_span_f[1][bin_idx])
    m0 = np.stack([u_mc_e + s_mc_e + s_off*(k_lvl_e + 1.0),
             u_mc_e - s_mc_e + s_off*(k_lvl_e - 1.0), np.full(B, 27.0)], axis=1)
    Q0 = np.zeros((B,3,3))
    Q0[:,0,0]=1.0+dc_mc_e; Q0[:,1,0]=1.0-dc_mc_e; Q0[:,0,1]=k_lvl_e+1.0; Q0[:,1,1]=k_lvl_e-1.0; Q0[:,2,2]=1.0
    r0 = [(-xi_u_e, xi_u_e), (-xi_s_sub, xi_s_sub), iv_0(B)]
    rc0 = [iv_0(B) for _ in range(3)]
    Q0_iv = iv_Q(Q0)
    Y0 = [iv_add((m0[:,i], m0[:,i]), mat_vec(Q0_iv, r0)[i]) for i in range(3)]
    F0 = lorenz_f_iv(Y0[0], Y0[1], Y0[2])
    u_sub_iv = iv_mul_c(iv_add(Y0[0], Y0[1]), 0.5)
    u_span_sub = u_sub_iv if is_R else iv_neg(u_sub_iv)
    dc_box = eval_poly_iv(dC_MID_IV, u_span_sub)
    d2c_box_e = eval_poly_iv(d2C_MID_IV, u_span_sub)
    kt_b, dkt_b, d2kt_b = eval_kt_iv(u_span_sub)
    dkt_neg = dkt_b if is_R else iv_neg(dkt_b)
    d2c_neg = d2c_box_e if is_R else iv_neg(d2c_box_e)
    d_sub = iv_mul((denom_lvl[bin_idx], denom_lvl_hi[bin_idx]), (rd_dn(s_off - xi_s_sub), rd_up(s_off + xi_s_sub)))
    pad_d = rd_up(curv_e[bin_idx] + res_s0[bin_idx])
    del_iv = (np.maximum(-w1, rd_dn(d_sub[0] - pad_d)), np.minimum(w1, rd_up(d_sub[1] + pad_d)))
    assert np.all(del_iv[0] <= del_iv[1])
    Jd = iv_sub(iv_1(B), iv_mul(dkt_neg, del_iv))
    assert np.all(Jd[0] > 0.9)
    u_q_iv = iv_div(iv_1(B), Jd)
    u_d = iv_div(kt_b, Jd)
    s_d = iv_add(iv_1(B), iv_mul(dc_box, u_d))
    vd = [iv_add(u_d, s_d), iv_sub(u_d, s_d), iv_0(B)]
    sp_iv = (rd_dn(dc_box[0] - alpha_thin), rd_up(dc_box[1] + alpha_thin))
    v0_raw = [iv_add(iv_1(B), sp_iv), iv_sub(iv_1(B), sp_iv), iv_0(B)]
    w0_c0 = iv_cross_z0(v0_raw, F0)
    w0_c1 = iv_cross_z0(vd, F0)
    W0 = [[w0_c0[i], w0_c1[i]] for i in range(3)]
    Qw0 = init_qr(w0_c0, B); Wc0 = mat_mul(mat3_inv_point(Qw0), W0)
    st = {"m":m0,"Q":Q0,"r":r0,"rc":rc0,"Qw":Qw0,"Wc":Wc0}
    if not only_1st:
      a0_m = [(d2c_mc_e, d2c_mc_e), (-d2c_mc_e, -d2c_mc_e), iv_0(B)]
      Jv0 = df_mul_vec(Y0[0], Y0[1], Y0[2], v0_raw)
      wt0 = iv_wt_z0(a0_m, v0_raw, F0, Jv0)
      alphas_b0 = est_dtau_vec(u_mc, is_R, 1.0+dc_mc, 1.0-dc_mc, to_x1=to_x1)
      if to_x1: alphas_b0 = np.where(np.abs(alphas_b0) < 12.0, alphas_b0, 0.0)
      alphas = alphas_b0[bin_idx]
      Bw0 = B_mul_vec(Y0[0], Y0[1], Y0[2], w0_c0)
      v0 = [iv_add(v0_raw[i], iv_mul((alphas, alphas), F0[i])) for i in range(3)]
      wt0 = [iv_add(wt0[i], iv_mul((alphas, alphas), Bw0[i])) for i in range(3)]
      Qv0 = init_qr(v0, B); st["Qv"] = Qv0; st["vc"] = mat_vec(mat3_inv_point(Qv0), v0)
      st["wtc"] = mat_vec(mat3_inv_point(Qw0), wt0)
      if with_fib:
        u_qd_ov_uq = iv_div(iv_add(dkt_neg, iv_mul(d2kt_b, iv_mul(u_d, del_iv))), Jd)
        s_qd_ov_uq = iv_add(iv_mul(d2c_neg, u_d), iv_mul(dc_box, u_qd_ov_uq))
        at_qd = [iv_add(u_qd_ov_uq, s_qd_ov_uq), iv_sub(u_qd_ov_uq, s_qd_ov_uq), iv_0(B)]
        Jvd = df_mul_vec(Y0[0], Y0[1], Y0[2], vd)
        wts0 = iv_wt_z0(at_qd, v0_raw, F0, Jvd)
        vd_x_b0 = iv_mid(vd[0])[is_ctr]; vd_y_b0 = iv_mid(vd[1])[is_ctr]
        alphas_fb0 = est_dtau_vec(u_mc, is_R, vd_x_b0, vd_y_b0, to_x1=to_x1)
        if to_x1: alphas_fb0 = np.where(np.abs(alphas_fb0) < 12.0, alphas_fb0, 0.0)
        alphas_f = alphas_fb0[bin_idx]
        vf0 = [iv_add(vd[i], iv_mul((alphas_f, alphas_f), F0[i])) for i in range(3)]
        wts0 = [iv_add(wts0[i], iv_mul((alphas_f, alphas_f), Bw0[i])) for i in range(3)]
        Qvf0 = init_qr(vf0, B); st["Qvf"] = Qvf0; st["vfc"] = mat_vec(mat3_inv_point(Qvf0), vf0)
        st["wtsc"] = mat_vec(mat3_inv_point(Qw0), wts0)
    return st, {"ut_lo":ut_lo,"ut_hi":ut_hi,"ut_m":ut_m,"ut_m_e":ut_m_e,"u_mc":u_mc,"u_mc_e":u_mc_e,
          "u_span_f":u_span_f,"u_span_fe":u_span_fe,"q_span_f":q_span_f,"q_span_fe":q_span_fe,
          "F0":F0,"k_lvl":k_lvl_e,"dc_mc":dc_mc_e,"d2c_mc_e":d2c_mc_e,
          "d2c_neg":d2c_neg,"Jd":Jd,"u_q_iv":u_q_iv,"alphas":(alphas if not only_1st else np.zeros(B)),
          "del_iv":del_iv,"dc_box":dc_box,"bin_idx":bin_idx,"is_ctr":is_ctr,"B0":B0}
  def ftc_eps_img_xi(dfib_abs, w_out_hi, del_iv, bin_idx, B0):
    """Rigorous FTC half-strip integration of |d(Psi o pi o R)/ddelta| over [0, w1] and [-w1, 0]."""
    val_xi = rd_up(dfib_abs * w_out_hi)
    out = np.zeros(B0)
    lo_a, hi_a = del_iv[0], del_iv[1]
    order = np.argsort(bin_idx, kind="mergesort")
    s_bi = bin_idx[order]
    cuts = np.searchsorted(s_bi, np.arange(B0 + 1))
    for b in range(B0):
      idx = order[cuts[b]:cuts[b+1]]
      if len(idx) == 1:
        out[b] = rd_up(val_xi[idx[0]] * w1)
        continue
      lj = lo_a[idx]; hj = hi_a[idx]; vj = val_xi[idx]
      best_h = 0.0
      for a_h, b_h in ((0.0, w1), (-w1, 0.0)):
        pts = np.unique(np.concatenate([[a_h, b_h], np.clip(lj, a_h, b_h), np.clip(hj, a_h, b_h)]))
        acc = 0.0
        for r in range(len(pts) - 1):
          p0, p1 = float(pts[r]), float(pts[r + 1])
          if p1 <= p0: continue
          cov = (lj < p1) & (hj > p0)
          assert np.any(cov), f"FTC strip coverage gap on bin {b}: [{p0},{p1}]"
          acc = rd_up(acc + rd_up(float(vj[cov].max()) * rd_up(p1 - p0)))
        if acc > best_h: best_h = acc
      out[b] = best_h
    return out
  def abel_sum_monotone(eimg, hw_lo, hw_hi):
    s = rd_up(eimg[-1] * hw_hi[-1])
    for b in range(1, len(eimg)):
      if eimg[b - 1] >= eimg[b]:
        s = rd_up(s + rd_up(rd_up(eimg[b - 1] - eimg[b]) * min(hw_hi[b - 1], hw_hi[b])))
      else:
        s = rd_up(s - rd_dn(rd_dn(eimg[b] - eimg[b - 1]) * max(hw_lo[b - 1], hw_lo[b])))
    return max(0.0, s)
  def eval_dfib_abs(res_k):
    hu_k = res_k["hu"]; Fz_k = res_k["F"][2]; Bk_ = len(hu_k[0])
    dc_ok = eval_poly_iv(dC_MID_IV, hu_k); kt_ok, dkt_ok, _ = eval_kt_iv(hu_k)
    dpidu_k = iv_add(iv_1(Bk_), iv_sub(iv_mul(kt_ok, dc_ok), iv_mul(dkt_ok, iv_sym(Bk_, w1))))
    dpids_k = iv_neg(kt_ok)
    af_k = iv_sub(dpidu_k, dpids_k); bf_k = iv_neg(iv_add(dpidu_k, dpids_k))
    rf_k = [iv_add(iv_mul(af_k, res_k["CQw"][0][j]), iv_mul(bf_k, res_k["CQw"][1][j])) for j in range(3)]
    nf_k = iv_add(iv_add(iv_mul(rf_k[0], res_k["Wc_hit"][0][1]), iv_mul(rf_k[1], res_k["Wc_hit"][1][1])), iv_mul(rf_k[2], res_k["Wc_hit"][2][1]))
    return iv_abs(iv_div(nf_k, iv_mul_c(Fz_k, 2.0)))[1]
  # [5A] Stage A: z=27 -> x=1.0 for d in [d_br, d_mid]
  t5a = time.time()
  sA_res = {}
  z_all_lo, z_all_hi = 1e9, -1e9
  y_slope_line, y_int_line = -0.03565, 2.1565
  y_dev_max = 0.0; etaA_max = 0.0; curvA_max = 0.0
  for name, is_R in [("N_R+", True), ("N_L+", False)]:
    ut_g = u_tilde_gamma if is_R else -u_tilde_gamma
    edges_A = ut_g + np.concatenate([
      np.geomspace(d_br, 3.0e-6, 65),
      np.geomspace(3.0e-6, 6.0e-4, 160)[1:],
      np.geomspace(6.0e-4, 0.012, 145)[1:],
      np.linspace(0.012, 0.050, 185)[1:],
      np.linspace(0.050, d_mid, 225)[1:],
    ])
    d_mA = 0.5 * (edges_A[:-1] + edges_A[1:]) - ut_g
    ns_A = np.where(d_mA < 5.0e-4, 9, np.where(d_mA < 0.065, 3, 1))
    stA, metaA = build_strip_st(is_R, edges_A[:-1], edges_A[1:], with_fib=True, to_x1=True, ns_arr=ns_A)
    resA = integrate_to_x_up(stA, x_tgt=1.0, order=8)
    z_all_lo = min(z_all_lo, float(resA["hz"][0].min()))
    z_all_hi = max(z_all_hi, float(resA["hz"][1].max()))
    y_l0 = rd_dn(y_int_line + y_slope_line * (resA["z0"] - 1.0))
    val_y = iv_sub((resA["y0"], resA["y0"]), (y_l0, rd_up(y_int_line + y_slope_line*(resA["z0"]-1.0))))
    val_y = iv_add(val_y, iv_sub(resA["dy_off"], iv_mul_c(resA["dz_off"], y_slope_line)))
    for j in range(3):
      val_y = iv_add(val_y, iv_mul(iv_sub(resA["PY"][j], iv_mul_c(resA["PZ"][j], y_slope_line)), resA["r"][j]))
    y_dev_max = max(y_dev_max, float(iv_abs(val_y)[1].max()))
    assert np.all(resA["dz"][0] > 0.0) and np.all(resA["d2z"][1] < 0.0), f"Stage A {name}: min dz={resA['dz'][0].min()}, max d2z={resA['d2z'][1].max()} at j={int(np.argmax(resA['d2z'][1]))}, d={metaA['ut_m_e'][int(np.argmax(resA['d2z'][1]))]-ut_g:.3e}"
    exp_divA = iv_exp_vec(iv_neg(iv_mul(DIV_IV, resA["tau"])))
    detA_hi = iv_mul(iv_div(iv_abs(metaA["F0"][2]), iv_abs(resA["F"][0])), exp_divA)[1]
    curvA_full = rd_up(iv_abs(resA["curv_x"])[1] +
               rd_up(rd_up(detA_hi / rd_dn(resA["dz"][0]**3)) * rd_up(K2 + np.abs(metaA["d2c_mc_e"]))))
    a0_diff_A = iv_abs(iv_sub(metaA["d2c_neg"], (metaA["d2c_mc_e"], metaA["d2c_mc_e"])))[1]
    curvA_ctr = rd_up(iv_abs(resA["curv_x"])[1] +
              rd_up(rd_up(detA_hi / rd_dn(resA["dz"][0]**3)) * a0_diff_A))
    resA["curv_x_full"] = curvA_full; resA["curv_x_ctr"] = curvA_ctr
    etaA_max = max(etaA_max, float(iv_abs(iv_div(resA["dy"], resA["dz"]))[1].max()))
    curvA_max = max(curvA_max, float(curvA_full.max()))
    sA_res[name] = (resA, metaA)
  print(f"[5A] Stage A ({time.time()-t5a:.2f}s): x=1.0 z in [{z_all_lo:.4f},{z_all_hi:.4f}], |y-y_line|<={y_dev_max:.5f}, |dy/dz|<={etaA_max:.4f}, |curv_x|<={curvA_max:.4f}")
  # [5B] Stage B: x=1.0 -> z=27 per-sheet tight envelopes
  t5b = time.time()
  stageAB_boxes = {}
  devB_max_all = 0.0; curvB_max_all = 0.0; ab_M_eh_max = 0.0; ab_V_eh_tot = 0.0; eta_sl_ab_max = 0.0
  for name, is_R in [("N_R+", True), ("N_L+", False)]:
    resA, metaA = sA_res[name]
    BA = len(metaA["bin_idx"]); B0_A = metaA["B0"]
    n_zb = 480
    zB_e = np.linspace(rd_dn(float(resA["hz"][0].min()) - 1e-4), rd_up(float(resA["hz"][1].max()) + 1e-4), n_zb + 1)
    zb_m = 0.5*(zB_e[:-1] + zB_e[1:])
    dzb = rd_up(0.5*(zB_e[1:] - zB_e[:-1]) + 1e-12)
    yb_lo = np.zeros(n_zb); yb_hi = np.zeros(n_zb)
    dydz_lo = np.zeros(n_zb); dydz_hi = np.zeros(n_zb); curvA_bin = np.zeros(n_zb)
    wy_A, wz_A = resA["W"][1][0], resA["W"][2][0]
    eta0_A = -iv_mid(wz_A) / iv_mid(wy_A)
    num_A = iv_0(BA)
    for kk in range(3):
      rk = iv_sub(iv_neg(resA["CQw"][2][kk]), iv_mul((eta0_A, eta0_A), resA["CQw"][1][kk]))
      num_A = iv_add(num_A, iv_mul(rk, resA["Wc_hit"][kk][0]))
    dydz_A = iv_add((eta0_A, eta0_A), iv_div(num_A, wy_A))
    curvA_A = resA["curv_x_full"]
    for k in range(n_zb):
      ovA = np.where((resA["hz"][1] >= zB_e[k]) & (resA["hz"][0] <= zB_e[k+1]))[0]
      assert len(ovA) > 0, f"Empty Stage B z-bin {k} on {name}"
      yb_lo[k] = rd_dn(float(resA["hy"][0][ovA].min()) - 0.0006)
      yb_hi[k] = rd_up(float(resA["hy"][1][ovA].max()) + 0.0006)
      dydz_lo[k] = float(dydz_A[0][ovA].min()); dydz_hi[k] = float(dydz_A[1][ovA].max())
      curvA_bin[k] = float(curvA_A[ovA].max())
    zb_list, dzb_list, yb_list, dyb_list, b_zbin_list = [], [], [], [], []
    dydz_lo_l, dydz_hi_l, curvA_l = [], [], []
    for k in range(n_zb):
      ny = max(1, int(math.ceil(0.5 * (yb_hi[k] - yb_lo[k]) / 0.0046)))
      ye = np.linspace(yb_lo[k], yb_hi[k], ny + 1)
      for j in range(ny):
        zb_list.append(zb_m[k]); dzb_list.append(dzb[k])
        yb_list.append(0.5*(ye[j]+ye[j+1])); dyb_list.append(rd_up(0.5*(ye[j+1]-ye[j]) + 1e-12))
        b_zbin_list.append(k)
        dydz_lo_l.append(dydz_lo[k]); dydz_hi_l.append(dydz_hi[k]); curvA_l.append(curvA_bin[k])
    zb_arr = np.array(zb_list); dzb_arr = np.array(dzb_list)
    yb_arr = np.array(yb_list); dyb_arr = np.array(dyb_list); b_zbin = np.array(b_zbin_list)
    dydz_lo_a = np.array(dydz_lo_l); dydz_hi_a = np.array(dydz_hi_l); curvA_a = np.array(curvA_l)
    for i in range(BA):
      ov_bins = np.where((zB_e[1:] >= resA["hz"][0][i]) & (zB_e[:-1] <= resA["hz"][1][i]))[0]
      assert len(ov_bins) > 0
      assert zB_e[ov_bins[0]] <= resA["hz"][0][i] and zB_e[ov_bins[-1]+1] >= resA["hz"][1][i]
      assert np.all(yb_lo[ov_bins] <= resA["hy"][0][i]) and np.all(yb_hi[ov_bins] >= resA["hy"][1][i])
    n_B = len(zb_arr)
    mB = np.stack([np.ones(n_B), yb_arr, zb_arr], axis=1)
    QB = np.zeros((n_B, 3, 3)); QB[:,2,0]=1.0; QB[:,1,1]=1.0; QB[:,0,2]=1.0
    rB = [(-dzb_arr, dzb_arr), (-dyb_arr, dyb_arr), iv_0(n_B)]
    QB_iv = iv_Q(QB)
    YB0 = [iv_add((mB[:,i], mB[:,i]), mat_vec(QB_iv, rB)[i]) for i in range(3)]
    FB0 = lorenz_f_iv(YB0[0], YB0[1], YB0[2])
    dydz_iv = (dydz_lo_a, dydz_hi_a)
    vB0 = [iv_0(n_B), dydz_iv, iv_1(n_B)]
    wB_c0 = [iv_sub(iv_mul(vB0[1], FB0[2]), FB0[1]), FB0[0], iv_neg(iv_mul(vB0[1], FB0[0]))]
    wB_c1 = [FB0[2], iv_0(n_B), iv_neg(FB0[0])]
    WB0 = [[wB_c0[i], wB_c1[i]] for i in range(3)]
    JvB0 = df_mul_vec(YB0[0], YB0[1], YB0[2], vB0)
    wtB0 = [iv_sub(iv_mul(vB0[1], JvB0[2]), JvB0[1]), iv_neg(JvB0[0]), iv_sub(iv_mul(vB0[0], JvB0[1]), iv_mul(vB0[1], JvB0[0]))]
    vfB0 = [iv_0(n_B), iv_1(n_B), iv_0(n_B)]
    JvfB0 = df_mul_vec(YB0[0], YB0[1], YB0[2], vfB0)
    wtsB0 = [iv_sub(iv_mul(vB0[1], JvfB0[2]), JvfB0[1]), iv_neg(JvfB0[0]), iv_sub(iv_mul(vB0[0], JvfB0[1]), iv_mul(vB0[1], JvfB0[0]))]
    al_B = est_dtau_xv(mB, np.stack([np.zeros(n_B), 0.5*(dydz_lo_a + dydz_hi_a), np.ones(n_B)], axis=1))
    al_Bf = est_dtau_xv(mB, np.stack([np.zeros(n_B), np.ones(n_B), np.zeros(n_B)], axis=1))
    BwB0 = B_mul_vec(YB0[0], YB0[1], YB0[2], wB_c0)
    vB0_s = [iv_add(vB0[i], iv_mul((al_B, al_B), FB0[i])) for i in range(3)]
    wtB0_s = [iv_add(wtB0[i], iv_mul((al_B, al_B), BwB0[i])) for i in range(3)]
    vfB0_s = [iv_add(vfB0[i], iv_mul((al_Bf, al_Bf), FB0[i])) for i in range(3)]
    wtsB0_s = [iv_add(wtsB0[i], iv_mul((al_Bf, al_Bf), BwB0[i])) for i in range(3)]
    QwB = init_qr(wB_c0, n_B); QvB = init_qr(vB0_s, n_B); QvfB = init_qr(vfB0_s, n_B)
    stB = {"m":mB,"Q":QB,"r":rB,"Qw":QwB,"Wc":mat_mul(mat3_inv_point(QwB), WB0),
         "Qv":QvB,"vc":mat_vec(mat3_inv_point(QvB), vB0_s),"wtc":mat_vec(mat3_inv_point(QwB), wtB0_s),
         "Qvf":QvfB,"vfc":mat_vec(mat3_inv_point(QvfB), vfB0_s),"wtsc":mat_vec(mat3_inv_point(QwB), wtsB0_s)}
    resB = integrate_to_z_down(stB, z_tgt=27.0, must_rise_above=True, order=8)
    devB = centered_dev_s(resB)
    devB_max_all = max(devB_max_all, float(devB.max()))
    assert np.all(resB["hu"][0] > u_min + cs_exc) and np.all(resB["hu"][1] < u_max - cs_exc)
    assert np.all(devB < w1), f"Stage B {name} devB={devB.max()}"
    assert np.all(resB["du"][0] > 0.0)
    exp_divB = iv_exp_vec(iv_neg(iv_mul(DIV_IV, resB["tau"])))
    detB_hi = iv_mul(iv_div(iv_abs(FB0[0]), iv_abs(resB["F"][2])), exp_divB)[1]
    curvB_rad = rd_up(rd_up(detB_hi / rd_dn(resB["du"][0]**3)) * curvA_a)
    curvB_iv = (rd_dn(resB["curv"][0] - curvB_rad), rd_up(resB["curv"][1] + curvB_rad))
    curvB_abs = np.maximum(np.abs(curvB_iv[0]), np.abs(curvB_iv[1]))
    curvB_max_all = max(curvB_max_all, float(curvB_abs.max()))
    assert np.all(curvB_abs < K2), f"Stage B {name} curv={curvB_abs.max()}"
    duB_y_all = iv_div(iv_mul_c(iv_sub(resB["W"][0][1], resB["W"][1][1]), 0.5), resB["F"][2])
    dsB_y_all = iv_div(iv_mul_c(iv_neg(iv_add(resB["W"][0][1], resB["W"][1][1])), 0.5), resB["F"][2])
    def zbin_iv(iv_):
      lo_ = np.full(n_zb, np.inf); hi_ = np.full(n_zb, -np.inf)
      np.minimum.at(lo_, b_zbin, iv_[0]); np.maximum.at(hi_, b_zbin, iv_[1])
      return (lo_, hi_)
    zb_tau = zbin_iv(resB["tau"]); zb_du = zbin_iv(resB["du"]); zb_ds = zbin_iv(resB["ds"])
    zb_duy = zbin_iv(duB_y_all); zb_dsy = zbin_iv(dsB_y_all)
    zb_d2u = zbin_iv(resB["d2u"]); zb_d2s = zbin_iv(resB["d2s"])
    zb_d2us = zbin_iv(resB["d2u_s"]); zb_d2ss = zbin_iv(resB["d2s_s"])
    zb_hu = zbin_iv(resB["hu"]); zb_curv = zbin_iv(curvB_iv)
    def agg_zb(zb_arr, k0a, k1a):
      lo_ = np.empty(BA); hi_ = np.empty(BA)
      z0_, z1_ = zb_arr
      for i_ in range(BA):
        a_, b_ = k0a[i_], k1a[i_]
        lo_[i_] = z0_[a_:b_].min(); hi_[i_] = z1_[a_:b_].max()
      return (lo_, hi_)
    k0_A = np.maximum(0, np.searchsorted(zB_e, resA["hz"][0], side="left") - 1)
    k1_A = np.minimum(n_zb, np.searchsorted(zB_e, resA["hz"][1], side="right"))
    assert np.all(k1_A > k0_A) and np.all(zB_e[k0_A + 1] >= resA["hz"][0]) and np.all(zB_e[k1_A - 1] <= resA["hz"][1])
    tauB_ov = agg_zb(zb_tau, k0_A, k1_A); duB_ov = agg_zb(zb_du, k0_A, k1_A); dsB_ov = agg_zb(zb_ds, k0_A, k1_A)
    duBy_ov = agg_zb(zb_duy, k0_A, k1_A); dsBy_ov = agg_zb(zb_dsy, k0_A, k1_A)
    d2uB_ov = agg_zb(zb_d2u, k0_A, k1_A); d2sB_ov = agg_zb(zb_d2s, k0_A, k1_A)
    d2uBs_ov = agg_zb(zb_d2us, k0_A, k1_A); d2sBs_ov = agg_zb(zb_d2ss, k0_A, k1_A)
    hu_ov_v = agg_zb(zb_hu, k0_A, k1_A); curv_ov_v = agg_zb(zb_curv, k0_A, k1_A)
    tau_lo_A = rd_dn(resA["tau"][0] + tauB_ov[0]); tau_hi_A = rd_up(resA["tau"][1] + tauB_ov[1])
    duBy_hi = iv_abs(duBy_ov)[1]
    d2uB_pad = rd_up(duBy_hi * curvA_A)
    d2uB_p_iv = (rd_dn(d2uB_ov[0] - d2uB_pad), rd_up(d2uB_ov[1] + d2uB_pad))
    dzA_v = resA["dz"]; d2zA_v = resA["d2z"]
    df_v = iv_mul(duB_ov, dzA_v); ds_v = iv_mul(dsB_ov, dzA_v)
    d2u_raw_v = iv_add(iv_mul(d2uB_p_iv, iv_mul(dzA_v, dzA_v)), iv_mul(duB_ov, d2zA_v))
    assert np.all(d2u_raw_v[1] < 0.0), f"Stage A+B {name} not strictly concave: max={d2u_raw_v[1].max()}"
    w_in_v, dlogw_in_v = eval_w_iv(metaA["u_span_fe"]); w_out_v, dlogw_out_v = eval_w_iv(hu_ov_v)
    kt_in_v, dkt_in_v, d2kt_in_v = eval_kt_iv(metaA["u_span_fe"])
    kt_out_v, dkt_out_v, d2kt_out_v = eval_kt_iv(hu_ov_v)
    dc_out_v = eval_poly_iv(dC_MID_IV, hu_ov_v); d2c_out_v = eval_poly_iv(d2C_MID_IV, hu_ov_v)
    dq_du_v = iv_sub(iv_sub(iv_1(BA), iv_mul(dkt_in_v, iv_sym(BA, w1))), iv_mul(kt_in_v, iv_sym(BA, alpha_thin)))
    dpi_out_v = iv_sub(iv_sub(iv_1(BA), iv_mul(dkt_out_v, iv_sym(BA, w1))), iv_mul(kt_out_v, iv_sym(BA, alpha_thin)))
    df_dq_v = iv_div(iv_mul(dpi_out_v, df_v), dq_du_v)
    hw_v = iv_div(w_in_v, iv_mul(w_out_v, df_dq_v))
    hw_lo_A, hw_hi_A = hw_v[0], hw_v[1]
    dz_f_v = iv_div(resA["W"][1][1], resA["F"][0]); dy_f_v = iv_div(iv_neg(resA["W"][2][1]), resA["F"][0])
    du_f_v = iv_add(iv_mul(duB_ov, dz_f_v), iv_mul(duBy_ov, dy_f_v))
    ds_f_v = iv_add(iv_mul(dsB_ov, dz_f_v), iv_mul(dsBy_ov, dy_f_v))
    dpi_du_ov = iv_add(iv_1(BA), iv_sub(iv_mul(kt_out_v, dc_out_v), iv_mul(dkt_out_v, iv_sym(BA, w1))))
    dpi_ds_ov = iv_neg(kt_out_v)
    dfib_q_v = iv_add(iv_mul(dpi_du_ov, du_f_v), iv_mul(dpi_ds_ov, ds_f_v))
    dfib_q_A = iv_abs(dfib_q_v)[1]; w_out_hi_A = w_out_v[1]
    eps_img_q_v = rd_up(dfib_q_A * w1); eps_img_xi_A = rd_up(eps_img_q_v * w_out_hi_A)
    c_eta_v = rd_up(alpha_thin / rd_dn(1.0 - rd_up(iv_abs(kt_in_v)[1] * alpha_thin / rd_dn(1.0 - rd_up(iv_abs(dkt_in_v)[1] * w1)))))
    duf_hi_v = iv_abs(du_f_v)[1]; dsf_hi_v = iv_abs(ds_f_v)[1]; ds_abs_hi_v = iv_abs(ds_v)[1]
    eta_den_v = rd_dn(df_v[0] * rd_dn(df_v[0] - rd_up(c_eta_v * duf_hi_v)))
    assert np.all(eta_den_v > 0.0)
    eta_sl_ab_max = max(eta_sl_ab_max, float(np.max(rd_up(rd_up(c_eta_v * rd_up(rd_up(dsf_hi_v * df_v[1]) + rd_up(ds_abs_hi_v * duf_hi_v))) / eta_den_v))))
    a0_diff_v = iv_abs(iv_sub(metaA["d2c_neg"], (metaA["d2c_mc_e"], metaA["d2c_mc_e"])))[1]
    t_fib_v = rd_up(rd_up(K2 + np.abs(metaA["d2c_mc_e"])) * rd_up(metaA["Jd"][1] / dq_du_v[0]) * dfib_q_A)
    q2_res_v = rd_up(rd_up(iv_abs(d2kt_in_v)[1] * w1) + rd_up(2.0 * iv_abs(dkt_in_v)[1] * alpha_thin) + rd_up(iv_abs(kt_in_v)[1] * a0_diff_v))
    t_in_v = rd_up(q2_res_v * df_dq_v[1])
    curv_ov_A = iv_abs(iv_sub(curv_ov_v, d2c_out_v))[1]
    p2_out_v = rd_up(rd_up(iv_abs(d2kt_out_v)[1] * w1) + rd_up(2.0 * iv_abs(dkt_out_v)[1] * alpha_thin) + rd_up(iv_abs(kt_out_v)[1] * curv_ov_A))
    t_out_v = rd_up(p2_out_v * rd_up(df_v[1] * df_v[1]))
    g2_pad_v = rd_up(rd_up(t_fib_v + t_in_v) + t_out_v)
    d2f_dq_v = iv_div(iv_add(iv_mul(dpi_out_v, d2u_raw_v), (-g2_pad_v, g2_pad_v)), iv_mul(dq_du_v, dq_du_v))
    dlog_in_dv = dlogw_in_v[0] if is_R else -dlogw_in_v[1]
    uB_rat_v = np.where(d2uB_p_iv[1] >= 0.0, rd_up(d2uB_p_iv[1] / duB_ov[0]), rd_up(d2uB_p_iv[1] / duB_ov[1]))
    wout_t_v = rd_up(np.maximum(0.0, dlogw_out_v[1]) * rd_up(dpi_out_v[1] * duB_ov[1]))
    p2_t_v = rd_up(rd_up(p2_out_v / dpi_out_v[0]) * duB_ov[1])
    coef_zA_v = rd_up(rd_up(uB_rat_v + p2_t_v) + rd_up(wout_t_v / dq_du_v[0]))
    zA_sub_v = np.where(coef_zA_v >= 0.0, rd_up(coef_zA_v * dzA_v[1]), rd_up(coef_zA_v * dzA_v[0]))
    g2_sub_v = rd_up(rd_up(t_fib_v / rd_dn(dpi_out_v[0] * df_v[0])) + rd_up(q2_res_v / dq_du_v[0]))
    dlog_t_in = rd_dn(dlog_in_dv * np.where(dlog_in_dv >= 0.0, dq_du_v[0], dq_du_v[1]))
    mono_chk_v = rd_dn(rd_dn(rd_dn(rd_dn(-d2zA_v[1] / dzA_v[1]) - zA_sub_v) - g2_sub_v) + dlog_t_in)
    assert np.all(mono_chk_v > 0.0), f"Stage A+B {name} min mono={mono_chk_v.min():.3f} at d={metaA['ut_m_e'][int(np.argmin(mono_chk_v))]-(u_tilde_gamma if is_R else -u_tilde_gamma):.3e}"
    phi_lo_A, phi_hi_A = iv_log_vec(df_dq_v)
    df_lo_A, df_hi_A = df_dq_v[0], df_dq_v[1]; d2f_lo_A, d2f_hi_A = d2f_dq_v[0], d2f_dq_v[1]
    df0_v = iv_mul(dpi_out_v, df_v); df0_lo_A, df0_hi_A = df0_v[0], df0_v[1]
    d2uB0_pad = rd_up(duBy_hi * resA["curv_x_ctr"])
    d2uB0_v = (rd_dn(d2uB_ov[0] - d2uB0_pad), rd_up(d2uB_ov[1] + d2uB0_pad))
    d2u_raw0_v = iv_add(iv_mul(d2uB0_v, iv_mul(dzA_v, dzA_v)), iv_mul(duB_ov, d2zA_v))
    g2_pad0_v = rd_up(rd_up(a0_diff_v * metaA["Jd"][1] * dfib_q_A) + t_out_v)
    d2f0_v = iv_add(iv_mul(dpi_out_v, d2u_raw0_v), (-g2_pad0_v, g2_pad0_v))
    d2f0_lo_A, d2f0_hi_A = d2f0_v[0], d2f0_v[1]
    w_rem_yv = iv_sub(dy_f_v, iv_mul(dydz_A, dz_f_v))
    d2u_AB_v = iv_add(iv_add(iv_mul(duB_ov, resA["d2z_s"]), iv_mul(duBy_ov, resA["d2y_s"])),
            iv_mul(dzA_v, iv_add(iv_mul(d2uB_ov, dz_f_v), iv_mul(d2uBs_ov, w_rem_yv))))
    d2s_AB_v = iv_add(iv_add(iv_mul(dsB_ov, resA["d2z_s"]), iv_mul(dsBy_ov, resA["d2y_s"])),
            iv_mul(dzA_v, iv_add(iv_mul(d2sB_ov, dz_f_v), iv_mul(d2sBs_ov, w_rem_yv))))
    uq_A_v = metaA["u_q_iv"]
    termA_AB_v = iv_mul(uq_A_v, iv_add(iv_mul(dpi_du_ov, d2u_AB_v), iv_mul(dpi_ds_ov, d2s_AB_v)))
    pi_uu_v = iv_add(iv_add(iv_mul(iv_neg(d2kt_out_v), iv_sym(BA, w1)), iv_mul_c(iv_mul(dkt_out_v, dc_out_v), 2.0)), iv_mul(kt_out_v, d2c_out_v))
    du_q_AB_v = iv_mul(uq_A_v, df_v); ds_q_AB_v = iv_mul(uq_A_v, ds_v)
    termB_AB_v = iv_add(iv_mul(pi_uu_v, iv_mul(du_q_AB_v, du_f_v)), iv_mul(iv_neg(dkt_out_v), iv_add(iv_mul(du_q_AB_v, ds_f_v), iv_mul(ds_q_AB_v, du_f_v))))
    ddf_AB_A = iv_abs(iv_add(termA_AB_v, termB_AB_v))[1]
    dq_du_lo_A = dq_du_v[0]; dlogw_o_A = iv_abs(dlogw_out_v)[1]
    ej_q_v = rd_up(rd_up(rd_up(ddf_AB_A * w1) + rd_up(rd_up(alpha_thin / dq_du_lo_A) * dfib_q_A)) / df_lo_A)
    w_rat_v = iv_exp_vec((np.zeros(BA), rd_up(dlogw_o_A * eps_img_q_v)))[1]
    eps_jac_A = rd_up(rd_up(w_rat_v - 1.0) + rd_up(w_rat_v * ej_q_v))
    # Weighted-Variation Perturbation Lemma on Stage A+B (aggregated by ut-bin b=0..B0_A-1!):
    biA = metaA["bin_idx"]
    eimg_bA = ftc_eps_img_xi(dfib_q_A, w_out_hi_A, metaA["del_iv"], biA, B0_A)
    hw_hi_bA = np.zeros(B0_A); hw_lo_bA = np.full(B0_A, np.inf)
    np.maximum.at(hw_hi_bA, biA, hw_hi_A)
    np.minimum.at(hw_lo_bA, biA, hw_lo_A)
    ut_lo_bA, ut_hi_bA = metaA["ut_lo"], metaA["ut_hi"]
    d_bA = 0.5 * (ut_lo_bA + ut_hi_bA) - (u_tilde_gamma if is_R else -u_tilde_gamma)
    dir_bins = np.where((d_bA >= 0.0005) & ((rd_up(eimg_bA * hw_hi_bA) > 1.2e-7) | (eimg_bA > 2.8e-7)))[0]
    if len(dir_bins) > 0:
      ns_dir = np.where(d_bA[dir_bins] < 0.01, 5, 3)
      st_dA, meta_dA = build_strip_st(is_R, ut_lo_bA[dir_bins], ut_hi_bA[dir_bins], with_fib=False, ns_arr=ns_dir, only_1st=True)
      BdA = len(meta_dA["bin_idx"])
      res_dA = integrate_to_z_down(st_dA, z_tgt=27.0, must_rise_above=True, order=8)
      wo_dA, _ = eval_w_iv(res_dA["hu"])
      eix_dA_b = ftc_eps_img_xi(eval_dfib_abs(res_dA), wo_dA[1], meta_dA["del_iv"], meta_dA["bin_idx"], len(dir_bins))
      eimg_bA[dir_bins] = np.minimum(eimg_bA[dir_bins], eix_dA_b)
    ab_M_eh = float(np.max(rd_up(eimg_bA * hw_hi_bA)))
    ab_V_eh = abel_sum_monotone(eimg_bA, hw_lo_bA, hw_hi_bA)
    ab_M_eh_max = max(ab_M_eh_max, ab_M_eh)
    ab_V_eh_tot = rd_up(ab_V_eh_tot + ab_V_eh)
    ddf_AB_ftc = ftc_eps_img_xi(ddf_AB_A, np.ones(BA), metaA["del_iv"], biA, B0_A)
    dfib_bA = np.zeros(B0_A); np.maximum.at(dfib_bA, biA, dfib_q_A)
    dqdu_lo_bA = np.full(B0_A, np.inf); np.minimum.at(dqdu_lo_bA, biA, dq_du_lo_A)
    df_lo_bA = np.full(B0_A, np.inf); np.minimum.at(df_lo_bA, biA, df_lo_A)
    dlogw_bA = np.zeros(B0_A); np.maximum.at(dlogw_bA, biA, dlogw_o_A)
    eimg_q_bA = ftc_eps_img_xi(dfib_q_A, np.ones(BA), metaA["del_iv"], biA, B0_A)
    ej_q_ftc = rd_up(rd_up(ddf_AB_ftc + rd_up(rd_up(alpha_thin / dqdu_lo_bA) * dfib_bA)) / df_lo_bA)
    w_rat_ftc = iv_exp_vec((np.zeros(B0_A), rd_up(dlogw_bA * eimg_q_bA)))[1]
    ej_ftc_bA = rd_up(rd_up(w_rat_ftc - 1.0) + rd_up(w_rat_ftc * ej_q_ftc))
    ej_bA = np.zeros(B0_A); np.maximum.at(ej_bA, biA, eps_jac_A)
    ej_bA = np.minimum(ej_bA, ej_ftc_bA)
    j_pk_ab = int(np.argmax(eimg_bA * hw_hi_bA))
    j_ej_ab = int(np.argmax(ej_bA))
    ut_g_ab = u_tilde_gamma if is_R else -u_tilde_gamma
    near_ab_m = (metaA["ut_m_e"] - ut_g_ab) <= 2.4e-5
    z_cut_ab = float(resA["hz"][1][near_ab_m].max())
    k_cone_max = min(int(np.searchsorted(zB_e, z_cut_ab, side="right")), n_zb)
    zc_l, yc_l, dyc_l, dsl_l, dsh_l, kb_l = [], [], [], [], [], []
    for k in range(k_cone_max):
      assert rd_up(max(abs(dydz_lo[k]), abs(dydz_hi[k])) * dzb[k]) < 0.00059
      nyc = max(1, int(math.ceil(0.5 * (yb_hi[k] - yb_lo[k]) / 0.00095)))
      ye_c = np.linspace(yb_lo[k], yb_hi[k], nyc + 1)
      nsc = max(1, int(math.ceil(0.5 * (dydz_hi[k] - dydz_lo[k]) / 0.0013)))
      se_c = np.linspace(dydz_lo[k], dydz_hi[k], nsc + 1)
      for iy in range(nyc):
        ym_ = 0.5*(ye_c[iy]+ye_c[iy+1]); dym_ = rd_up(0.5*(ye_c[iy+1]-ye_c[iy])+1e-12)
        for is_ in range(nsc):
          zc_l.append(zb_m[k]); yc_l.append(ym_); dyc_l.append(dym_)
          dsl_l.append(se_c[is_]); dsh_l.append(se_c[is_+1]); kb_l.append(k)
    n_Bc = len(zc_l)
    mBc = np.stack([np.ones(n_Bc), np.array(yc_l), np.array(zc_l)], axis=1)
    QBc = np.zeros((n_Bc, 3, 3)); QBc[:,2,0]=1.0; QBc[:,1,1]=1.0; QBc[:,0,2]=1.0
    rBc = [iv_0(n_Bc), (-np.array(dyc_l), np.array(dyc_l)), iv_0(n_Bc)]
    QBc_iv = iv_Q(QBc)
    YBc = [iv_add((mBc[:,i], mBc[:,i]), mat_vec(QBc_iv, rBc)[i]) for i in range(3)]
    FBc = lorenz_f_iv(YBc[0], YBc[1], YBc[2])
    vBc = [iv_0(n_Bc), (np.array(dsl_l), np.array(dsh_l)), iv_1(n_Bc)]
    wBc0 = [iv_sub(iv_mul(vBc[1], FBc[2]), FBc[1]), FBc[0], iv_neg(iv_mul(vBc[1], FBc[0]))]
    QwBc = init_qr(wBc0, n_Bc)
    resBc = integrate_to_z_down({"m":mBc,"Q":QBc,"r":rBc,"Qw":QwBc,"Wc":mat_mul(mat3_inv_point(QwBc), [[wBc0[i]] for i in range(3)])},
                  z_tgt=27.0, must_rise_above=True, order=8)
    duBc = iv_div(iv_sub(resBc["W"][0][0], resBc["W"][1][0]), iv_mul_c(resBc["F"][2], 2.0))
    assert np.all(duBc[0] > 0.0); resBc["du"] = duBc
    sl_Bc_arr = centered_slope_dev(resBc)
    d2c_resB = eval_poly_iv(d2C_MID_IV, resB["hu"])
    cdiff_resB = iv_abs(iv_sub(curvB_iv, d2c_resB))[1]
    mvt_k = np.zeros(k_cone_max)
    for k in range(k_cone_max):
      ovk = (b_zbin == k)
      mvt_k[k] = rd_up(float(cdiff_resB[ovk].max()) * rd_up(float(resB["du"][1][ovk].max()) * dzb[k]))
    sl_Bc_max = float(np.max(rd_up(sl_Bc_arr + mvt_k[np.array(kb_l, dtype=np.int32)])))
    assert sl_Bc_max < alpha_thin, f"Stage B near-Gamma cone failed ({name}): {sl_Bc_max} >= {alpha_thin}"
    ctrA = metaA["is_ctr"]
    ddf_bA = np.zeros(B0_A); np.maximum.at(ddf_bA, biA, ddf_AB_A)
    wo_hi_bA = np.zeros(B0_A); np.maximum.at(wo_hi_bA, biA, w_out_hi_A)
    stageAB_boxes[name] = {"u_span_f":metaA["u_span_fe"],"q_span_f":metaA["q_span_fe"],
                 "q_span_ctr":(metaA["q_span_f"][0], metaA["q_span_f"][1]),
                 "tau":(tau_lo_A,tau_hi_A),"phi":(phi_lo_A,phi_hi_A),"hw_hi":hw_hi_A,
                 "df":(df_lo_A,df_hi_A),"d2f":(d2f_lo_A,d2f_hi_A),
                 "df0":(df0_lo_A[ctrA],df0_hi_A[ctrA]),"d2f0":(d2f0_lo_A[ctrA],d2f0_hi_A[ctrA]),
                 "eps_img_xi":eps_img_xi_A,"eps_jac":eps_jac_A,"eps_jac_bin":ej_bA,"curv_ov":curv_ov_A,
                 "d_bA":d_bA,"eimg_bA":eimg_bA,"hw_hi_bA":hw_hi_bA,"hw_lo_bA":hw_lo_bA,
                 "ddf_bA":ddf_bA,"wo_hi_bA":wo_hi_bA,
                 "sl_Bc_max":sl_Bc_max,"ab_M_eh":ab_M_eh,"ab_V_eh":ab_V_eh,"end_jump_fac":rd_up(float(eimg_bA[0])*float(hw_hi_bA[0]))}
  print(f"[5B] Stage B ({time.time()-t5b:.2f}s): devB<={devB_max_all:.5f}, curvB<={curvB_max_all:.4f}, hw_AB<={max(stageAB_boxes['N_R+']['hw_hi'].max(), stageAB_boxes['N_L+']['hw_hi'].max()):.4f}, ab_M_eh={ab_M_eh_max:.2e}, ab_V_eh={ab_V_eh_tot:.2e}, eta_sl_ab<={eta_sl_ab_max:.2e}")
  # [6] Direct Outer Integration for d >= d_mid on N_R+ and N_L+
  def eval_ly_bounds(res, meta, is_R, dfib_abs):
    hu, du_iv, Fz = res["hu"], res["du"], res["F"][2]
    B_ = len(du_iv[0])
    assert np.all(du_iv[0] > 0.0)
    exp_d = iv_exp_vec(iv_neg(iv_mul(DIV_IV, res["tau"])))
    det_hi = iv_mul(iv_div(iv_abs(meta["F0"][2]), iv_abs(Fz)), exp_d)[1]
    curv_s_pad = rd_up(K2 + np.abs(meta["d2c_mc_e"]))
    curv_rad = rd_up(rd_up(det_hi / rd_dn(du_iv[0]**3)) * curv_s_pad)
    curv_out_iv = iv_add(res["curv"], (-curv_rad, curv_rad))
    curv_abs = iv_abs(curv_out_iv)[1]
    d2c_o = eval_poly_iv(d2C_MID_IV, hu)
    kt_o, dkt_o, d2kt_o = eval_kt_iv(hu)
    kt_i, dkt_i, d2kt_i = eval_kt_iv(meta["u_span_fe"])
    w_in, dlogw_in = eval_w_iv(meta["u_span_fe"])
    w_out, dlogw_out = eval_w_iv(hu)
    dq_du = iv_sub(iv_sub(iv_1(B_), iv_mul(dkt_i, iv_sym(B_, w1))), iv_mul(kt_i, iv_sym(B_, alpha_thin)))
    dpi_o = iv_sub(iv_sub(iv_1(B_), iv_mul(dkt_o, iv_sym(B_, w1))), iv_mul(kt_o, iv_sym(B_, alpha_thin)))
    df_dq = iv_div(iv_mul(dpi_o, du_iv), dq_du)
    assert np.all(df_dq[0] > 0.0)
    hw = iv_div(w_in, iv_mul(w_out, df_dq))
    a0_diff = iv_abs(iv_sub(meta["d2c_neg"], (meta["d2c_mc_e"], meta["d2c_mc_e"])))[1]
    t_fib = rd_up(curv_s_pad * rd_up(meta["Jd"][1] / dq_du[0]) * dfib_abs)
    q2_res = rd_up(rd_up(iv_abs(d2kt_i)[1] * w1) + rd_up(2.0 * iv_abs(dkt_i)[1] * alpha_thin) + rd_up(iv_abs(kt_i)[1] * a0_diff))
    p2_res = rd_up(rd_up(iv_abs(d2kt_o)[1] * w1) + rd_up(2.0 * iv_abs(dkt_o)[1] * alpha_thin) + rd_up(iv_abs(kt_o)[1] * iv_abs(iv_sub(curv_out_iv, d2c_o))[1]))
    g2_pad = rd_up(rd_up(t_fib + rd_up(q2_res * df_dq[1])) + rd_up(p2_res * rd_up(du_iv[1] * du_iv[1])))
    d2u_tot = iv_div(iv_add(iv_mul(dpi_o, res["d2u"]), (-g2_pad, g2_pad)), iv_mul(dq_du, dq_du))
    d2_rp = rd_up(rd_up(t_fib / rd_dn(dpi_o[0] * rd_dn(du_iv[0] * dq_du[0]))) + rd_up(q2_res / dq_du[0]) + rd_up(rd_up(p2_res / dpi_o[0]) * rd_up(du_iv[1] / dq_du[0])))
    d2_o1 = iv_add(iv_div(res["d2u"], iv_mul(du_iv, dq_du)), (-d2_rp, d2_rp))
    dlhw = iv_sub(iv_sub(dlogw_in, iv_mul(dlogw_out, df_dq)), d2_o1) if is_R else iv_add(iv_add(dlogw_in, iv_mul(dlogw_out, df_dq)), d2_o1)
    dhw_dxi = iv_div(iv_mul(hw, dlhw), w_in)
    return curv_abs, w_in, w_out, dlogw_out, kt_i, dkt_i, kt_o, dkt_o, d2kt_o, d2c_o, dq_du, df_dq, hw, d2u_tot, dhw_dxi
  outer_res = {}
  alpha_ly = 0.0; B_out = 0.0
  max_dfib_outer = 0.0
  out_M_eh_max = 0.0; out_V_eh_tot = 0.0
  q_near_R_hi = 1e9; q_near_L_lo = -1e9
  for name, is_R in [("N_R+", True), ("N_L+", False)]:
    ut_g = u_tilde_gamma if is_R else -u_tilde_gamma
    if is_R:
      ut_end = float(rd_up(iv_sub(u_segs, iv_mul_c(iv_sub(c_segs, iv_full(len(u_m), w1)), k_gamma))[1].max() + 0.001))
      edges = np.concatenate([ut_g + np.geomspace(d_mid, 0.35, 170), ut_g + np.geomspace(0.35, 1.5, 190)[1:],
                  np.linspace(ut_g + 1.5, ut_end - 1.2, 290)[1:], np.linspace(ut_end - 1.2, ut_end, 230)[1:]])
    else:
      ut_end = float(rd_up(iv_add(iv_neg(u_segs), iv_mul_c(iv_add(c_segs, iv_full(len(u_m), w1)), k_gamma))[1].max() + 0.001))
      edges = np.concatenate([ut_g + np.geomspace(d_mid, 0.35, 170), ut_g + np.geomspace(0.35, 1.5, 190)[1:],
                  np.linspace(ut_g + 1.5, ut_end - 1.5, 290)[1:], np.linspace(ut_end - 1.5, ut_end, 210)[1:]])
    d_edges_m = 0.5 * (edges[:-1] + edges[1:]) - ut_g
    ns_arr = np.where(d_edges_m < 0.175, 7, np.where(d_edges_m < 0.30, 5, np.where((d_edges_m < 0.45) | ((not is_R) & (d_edges_m > 5.0)), 3, 1)))
    st0, meta = build_strip_st(is_R, edges[:-1], edges[1:], with_fib=True, to_x1=False, ns_arr=ns_arr)
    B = len(meta["bin_idx"]); B0 = meta["B0"]
    t6 = time.time()
    res = integrate_to_z_down(st0, z_tgt=27.0, must_rise_above=True, order=8)
    dt6 = time.time() - t6
    dev_s = centered_dev_s(res)
    hu = res["hu"]; du_iv, ds_iv = res["du"], res["ds"]; W, Fz = res["W"], res["F"][2]
    assert np.all(hu[0] > u_min + cs_exc) and np.all(hu[1] < u_max - cs_exc)
    assert np.all(dev_s < w1), f"{name} dev_s={dev_s.max()}"
    dfib_abs_6 = eval_dfib_abs(res)
    max_dfib_outer = max(max_dfib_outer, float(dfib_abs_6.max()))
    curv_abs, w_in, w_out, dlogw_out, kt_in, dkt_in, kt_out, dkt_out, d2kt_out, d2c_out_box, dq_du_iv, df_dq_iv, hw, d2u_tot, dhw_dxi = eval_ly_bounds(res, meta, is_R, dfib_abs_6)
    assert np.all(curv_abs < K2), f"{name} curv_abs={curv_abs.max()}"
    dc_out = eval_poly_iv(dC_MID_IV, hu)
    dpi_du_out = iv_add(iv_1(B), iv_sub(iv_mul(kt_out, dc_out), iv_mul(dkt_out, iv_sym(B, w1))))
    dpi_ds_out = iv_neg(kt_out)
    a_f = iv_sub(dpi_du_out, dpi_ds_out); b_f = iv_neg(iv_add(dpi_du_out, dpi_ds_out))
    CQw_6 = res["CQw"]
    row_f = [iv_add(iv_mul(a_f, CQw_6[0][j]), iv_mul(b_f, CQw_6[1][j])) for j in range(3)]
    eps_img_q = rd_up(dfib_abs_6 * w1)
    wtsc_h, wtp_s, Bh_wh, dtau_s, dFz_s = res["wtsc_hit"], res["wtp_s"], res["Bh_wh"], res["dtau_s"], res["dFz_s"]
    row_wt = iv_dot3(row_f, wtsc_h)
    rem_s = [iv_add(wtp_s[k], iv_mul(Bh_wh[k], dtau_s)) for k in range(2)]
    row_rem = iv_add(iv_mul(a_f, rem_s[0]), iv_mul(b_f, rem_s[1]))
    dpi_v0 = iv_add(iv_mul(dpi_du_out, du_iv), iv_mul(dpi_ds_out, ds_iv))
    ddf_termA = iv_mul(meta["u_q_iv"], iv_div(iv_sub(iv_add(row_wt, row_rem), iv_mul_c(iv_mul(dpi_v0, dFz_s), 2.0)), iv_mul_c(Fz, 2.0)))
    du_f_out = iv_div(iv_sub(W[0][1], W[1][1]), iv_mul_c(Fz, 2.0))
    ds_f_out = iv_div(iv_neg(iv_add(W[0][1], W[1][1])), iv_mul_c(Fz, 2.0))
    pi_uu_o = iv_add(iv_add(iv_mul(iv_neg(d2kt_out), iv_sym(B, w1)), iv_mul_c(iv_mul(dkt_out, dc_out), 2.0)), iv_mul(kt_out, d2c_out_box))
    du_q_o = iv_mul(meta["u_q_iv"], du_iv); ds_q_o = iv_mul(meta["u_q_iv"], ds_iv)
    ddf_termB = iv_add(iv_mul(pi_uu_o, iv_mul(du_q_o, du_f_out)), iv_mul(iv_neg(dkt_out), iv_add(iv_mul(du_q_o, ds_f_out), iv_mul(ds_q_o, du_f_out))))
    ddf_tot_abs = iv_abs(iv_add(ddf_termA, ddf_termB))[1]
    ej_q = rd_up(rd_up(rd_up(ddf_tot_abs * w1) + rd_up(rd_up(alpha_thin / dq_du_iv[0]) * dfib_abs_6)) / df_dq_iv[0])
    w_rat_hi = iv_exp_vec((np.zeros(B), rd_up(iv_abs(dlogw_out)[1] * eps_img_q)))[1]
    eps_jac = rd_up(rd_up(w_rat_hi - 1.0) + rd_up(w_rat_hi * ej_q))
    bi = meta["bin_idx"]
    def agg_iv(iv_):
      lo_a = np.full(B0, np.inf); hi_a = np.full(B0, -np.inf)
      np.minimum.at(lo_a, bi, iv_[0]); np.maximum.at(hi_a, bi, iv_[1])
      return (lo_a, hi_a)
    def agg_max(arr_):
      hi_a = np.full(B0, -np.inf); np.maximum.at(hi_a, bi, arr_)
      return hi_a
    hw_hi_bin = agg_max(hw[1])
    dhw_iv_bin = agg_iv(dhw_dxi)
    dhw_abs_bin = np.maximum(np.abs(dhw_iv_bin[0]), np.abs(dhw_iv_bin[1]))
    k_near = 0
    for b in range(B0):
      if edges[b + 1] - ut_g > 0.30: break
      mono_ok = (dhw_iv_bin[0][b] > 0.0) if is_R else (dhw_iv_bin[1][b] < 0.0)
      if not mono_ok or rd_up(2.0 * hw_hi_bin[b]) > 0.86: break
      k_near = b + 1
    near_b = np.arange(B0) < k_near; far_b = ~near_b
    assert np.any(far_b)
    if is_R: q_near_R_hi = min(q_near_R_hi, float(meta["q_span_f"][0][far_b].min()))
    else: q_near_L_lo = max(q_near_L_lo, float(meta["q_span_f"][1][far_b].max()))
    hw_nm_max = max(float(stageAB_boxes[name]["hw_hi"].max()), (float(hw_hi_bin[near_b].max()) if np.any(near_b) else 0.0))
    for pk_pass, (thr_hw, thr_dhw, n_sp_pk, ns_pk) in enumerate([(0.892, 1.35, 4, 3), (0.908, 1.44, 9, 5)]):
      pk_bins = np.where(far_b & ((hw_hi_bin > thr_hw) | (dhw_abs_bin > thr_dhw)))[0]
      if len(pk_bins) == 0: break
      pk_lo_l, pk_hi_l, pk_ob_l = [], [], []
      for bb in pk_bins:
        se_b = np.linspace(edges[bb], edges[bb + 1], n_sp_pk + 1)
        for ss in range(n_sp_pk):
          pk_lo_l.append(se_b[ss]); pk_hi_l.append(se_b[ss + 1]); pk_ob_l.append(bb)
      st_pk, meta_pk = build_strip_st(is_R, np.array(pk_lo_l), np.array(pk_hi_l), with_fib=False, ns_arr=np.full(len(pk_lo_l), ns_pk, dtype=np.int32), only_1st=False)
      pk_ob_arr = np.array(pk_ob_l, dtype=np.int32)[meta_pk["bin_idx"]]
      res_pk = integrate_to_z_down(st_pk, z_tgt=27.0, must_rise_above=True, order=9)
      _, _, _, _, _, _, _, _, _, _, _, _, hw_pk, _, dhw_pk = eval_ly_bounds(res_pk, meta_pk, is_R, eval_dfib_abs(res_pk))
      hw_pk_b = np.full(B0, -np.inf); dhw_pk_b = np.full(B0, -np.inf)
      np.maximum.at(hw_pk_b, pk_ob_arr, hw_pk[1]); np.maximum.at(dhw_pk_b, pk_ob_arr, iv_abs(dhw_pk)[1])
      hw_hi_bin[pk_bins] = np.minimum(hw_hi_bin[pk_bins], hw_pk_b[pk_bins])
      dhw_abs_bin[pk_bins] = np.minimum(dhw_abs_bin[pk_bins], dhw_pk_b[pk_bins])
    alpha_ly = max(alpha_ly, float(hw_hi_bin[far_b].max()), float(rd_up(2.0 * hw_nm_max)))
    B_out = max(B_out, float(dhw_abs_bin[far_b].max()))
    eps_img_bin = ftc_eps_img_xi(dfib_abs_6, w_out[1], meta["del_iv"], bi, B0)
    dut_b = rd_up(edges[1:] - edges[:-1])
    denom_kg_b_lo = rd_dn(1.0 - rd_up(k_gamma * rd_up(agg_max(meta["dc_box"][1]) + alpha_thin)))
    assert np.all(denom_kg_b_lo > 0.5)
    dxi_b_hi = rd_up(dut_b * rd_up(rd_up(agg_max(w_in[1]) * agg_max(dq_du_iv[1])) / denom_kg_b_lo))
    gam_B0 = rd_up((B0 * np.finfo(np.float64).eps * 0.5) / (1.0 - B0 * np.finfo(np.float64).eps * 0.5))
    out_M_eh = float(np.max(rd_up(eps_img_bin * hw_hi_bin)))
    out_V_eh = rd_up(float(np.sum(rd_up(eps_img_bin * rd_up(dhw_abs_bin * dxi_b_hi)))) * rd_up(1.0 + 2.0 * gam_B0))
    L_phi_e = rd_up(iv_abs(d2u_tot)[1] / df_dq_iv[0])
    L_tau_e = rd_up(iv_abs(iv_add(iv_div(iv_neg(res["vh_raw"][2]), Fz), (meta["alphas"], meta["alphas"])))[1] / dq_du_iv[0])
    c_eta_hi = rd_up(alpha_thin / rd_dn(1.0 - rd_up(iv_abs(kt_in)[1] * alpha_thin / rd_dn(1.0 - rd_up(iv_abs(dkt_in)[1] * w1)))))
    du_f_hi = iv_abs(du_f_out)[1]; ds_f_hi = iv_abs(ds_f_out)[1]
    eta_sl_den = rd_dn(du_iv[0] * rd_dn(du_iv[0] - rd_up(c_eta_hi * du_f_hi)))
    assert np.all(eta_sl_den > 0.0)
    eta_sl_pad = rd_up(rd_up(c_eta_hi * rd_up(rd_up(ds_f_hi * du_iv[1]) + rd_up(iv_abs(ds_iv)[1] * du_f_hi))) / eta_sl_den)
    outer_res[name] = {
      "q_span_f": meta["q_span_f"], "du_hi": agg_max(du_iv[1]), "curv_hi": agg_max(curv_abs),
      "L_phi": agg_max(L_phi_e), "L_tau": agg_max(L_tau_e), "eta_sl_pad": agg_max(eta_sl_pad),
      "ej_q": agg_max(ej_q), "tau": agg_iv(res["tau"]), "phi": agg_iv(iv_log_vec(df_dq_iv)),
      "eps_img_xi": eps_img_bin, "eps_jac": agg_max(eps_jac), "hw_hi_bin": hw_hi_bin,
      "dhw_abs_bin": dhw_abs_bin, "dxi_b_hi": dxi_b_hi, "gam_B0": gam_B0, "ddf_hi": agg_max(ddf_tot_abs),
      "w_out_hi": agg_max(w_out[1]), "dlogw_out_hi": agg_max(iv_abs(dlogw_out)[1]),
      "df_lo": agg_iv(df_dq_iv)[0], "dq_du_lo": agg_iv(dq_du_iv)[0], "hw_near_max": hw_nm_max,
    }
    print(f"[6] {name} ({B} boxes, {dt6:.1f}s, d1={edges[k_near]-ut_g:.3f}): dev<={dev_s.max():.5f}, curv<={curv_abs.max():.4f}, FAR hw<={hw_hi_bin[far_b].max():.4f}, |dhw/dxi|<={dhw_abs_bin[far_b].max():.4f}")
  q_gr_lo_ex = rd_dn(U_GAM - q_gr_rad); q_gr_hi_ex = rd_up(U_GAM + q_gr_rad)
  xi_gr_lo_iv = psi.eval_iv(iv_pt(q_gr_lo_ex))
  xi_gr_hi_iv = psi.eval_iv(iv_pt(q_gr_hi_ex))
  xi_gam_iv = (xi_gr_lo_iv[0], xi_gr_hi_iv[1])
  xi_nL_iv = iv_sub(xi_gr_lo_iv, psi.eval_iv(iv_pt(q_near_L_lo)))
  xi_nR_iv = iv_sub(psi.eval_iv(iv_pt(q_near_R_hi)), xi_gr_hi_iv)
  assert xi_nL_iv[0][0] > 0.10 and xi_nR_iv[0][0] > 0.10
  B_near = max(rd_up(outer_res["N_L+"]["hw_near_max"] / float(xi_nL_iv[0][0])),
         rd_up(outer_res["N_R+"]["hw_near_max"] / float(xi_nR_iv[0][0])))
  B_ly = max(B_out, B_near)
  assert alpha_ly < 0.96, f"alpha_ly={alpha_ly} too close to 1"
  C_BV_xi = rd_up(B_ly / rd_dn(1.0 - alpha_ly))
  print(f"[6-LY] Certified Lasota-Yorke: alpha={alpha_ly:.4f}, B={B_ly:.4f} (B_out={B_out:.4f}, B_near={B_near:.4f}), C_BV_xi<={C_BV_xi:.4f}")
  # [7] Certified Knots, Thin-Cone MVT, Exact Preimage Coarse P0, Fine P1
  t7 = time.time()
  N_knot = 4800
  xi_tot_m = xi_tot_lo
  xi_e0 = np.linspace(0.0, xi_tot_m, N_knot + 1)
  q_e0_iv = psi.inv_iv(xi_e0)
  q_e0_m = 0.5 * (q_e0_iv[0] + q_e0_iv[1]); q_e0_r = iv_rad(q_e0_iv)
  q_e0_m[0] = u_min; q_e0_r[0] = rd_up(q_e0_iv[1][0] - u_min)
  q_e0_m[-1] = u_max; q_e0_r[-1] = rd_up(u_max - q_e0_iv[0][-1])
  out_gr0 = (q_e0_iv[0] > q_gr_hi_ex + 1e-4) | (q_e0_iv[1] < q_gr_lo_ex - 1e-4)
  idx_d0 = np.where(out_gr0)[0]
  q_d = q_e0_m[idx_d0]; qr_d = q_e0_r[idx_d0]; isR_d = q_d > U_GAM
  Bd = len(idx_d0)
  def build_fiber_knot_st(q_arr, qr_arr, isR_arr, ns_s=1, with_fib_col=False):
    Bk0 = len(q_arr)
    u_k = np.where(isR_arr, q_arr, -q_arr)
    s_k = np.where(isR_arr, np.polyval(C_MID_POLY, u_k), -np.polyval(C_MID_POLY, -u_k))
    dc_k = np.where(isR_arr, np.polyval(dC_MID_MID, u_k), np.polyval(dC_MID_MID, -u_k))
    kt_k, dkt_k, _ = eval_kt_iv((q_arr, q_arr))
    kt_mv = iv_mid(kt_k)
    k_lvl_k = kt_mv / (1.0 + kt_mv * dc_k)
    denom_lv = rd_dn(1.0 - rd_up(k_lvl_k * dc_k))
    denom_lv_hi = rd_up(1.0 - rd_dn(k_lvl_k * dc_k))
    du_span_est = rd_up(qr_arr + rd_up((np.abs(k_lvl_k) + 0.05) * (w1 + 0.0005)))
    qf_span = (rd_dn(q_arr - du_span_est), rd_up(q_arr + du_span_est))
    d2c_k = eval_poly_iv(d2C_MID_IV, qf_span)
    dc_k_iv = eval_poly_iv(dC_MID_IV, (q_arr, q_arr))
    kt_sp, dkt_sp, _ = eval_kt_iv(qf_span)
    c_k_iv = eval_poly_iv(C_MID_IV, (q_arr, q_arr))
    c_k_iv = (np.where(isR_arr, c_k_iv[0], -c_k_iv[1]), np.where(isR_arr, c_k_iv[1], -c_k_iv[0]))
    res_s0 = iv_abs(iv_sub((s_k, s_k), c_k_iv))[1]
    res_dc = iv_abs(iv_sub((dc_k, dc_k), dc_k_iv))[1]
    curv_k = rd_up(rd_up(0.5 * rd_up(iv_abs(d2c_k)[1] * rd_up(du_span_est * du_span_est))) + rd_up(res_dc * du_span_est))
    xs_k = rd_up(rd_up(w1 + curv_k + res_s0) / denom_lv + 1e-11)
    kt_diff_k = rd_up(iv_abs(iv_sub((kt_mv, kt_mv), kt_sp))[1] + rd_up(iv_abs(dkt_sp)[1] * du_span_est))
    Jd_k_lo = rd_dn(1.0 - rd_up(iv_abs(dkt_sp)[1] * w1))
    assert np.all(Jd_k_lo > 0.9)
    xu_k = rd_up(rd_up(qr_arr + rd_up(kt_diff_k * xs_k) + rd_up(iv_abs(kt_sp)[1] * rd_up(curv_k + res_s0))) / Jd_k_lo + 1e-11)
    assert np.all(rd_up(xu_k + rd_up(np.abs(k_lvl_k) * xs_k)) <= du_span_est)
    curv_c = rd_up(rd_up(0.5 * rd_up(iv_abs(d2c_k)[1] * rd_up(qr_arr * qr_arr))) + rd_up(res_dc * qr_arr))
    ds_c = rd_up(rd_up(res_s0 + curv_c) / denom_lv + 1e-12)
    du_c = rd_up(qr_arr + rd_up(np.abs(k_lvl_k) * ds_c) + 1e-12)
    assert np.all((du_c <= xu_k) & (ds_c <= xs_k))
    if ns_s == 1:
      idx_e = np.arange(Bk0); s_off = np.zeros(Bk0); xs_sub = xs_k
    else:
      idx_e = np.repeat(np.arange(Bk0), ns_s)
      offs = np.linspace(-1.0, 1.0, ns_s + 1)
      om = 0.5*(offs[:-1] + offs[1:]); orad = rd_up(0.5*(offs[1:] - offs[:-1]))
      s_off = np.tile(om, Bk0) * xs_k[idx_e]; xs_sub = rd_up(np.tile(orad, Bk0) * xs_k[idx_e] + 1e-12)
    Bk = len(idx_e)
    u_ke, s_ke, dc_ke, kl_ke = u_k[idx_e], s_k[idx_e], dc_k[idx_e], k_lvl_k[idx_e]
    xu_ke = xu_k[idx_e]; isR_e = isR_arr[idx_e]
    m_k = np.stack([u_ke + s_ke + s_off*(kl_ke + 1.0), u_ke - s_ke + s_off*(kl_ke - 1.0), np.full(Bk, 27.0)], axis=1)
    Q_k = np.zeros((Bk, 3, 3))
    Q_k[:,0,0]=1.0+dc_ke; Q_k[:,1,0]=1.0-dc_ke; Q_k[:,0,1]=kl_ke+1.0; Q_k[:,1,1]=kl_ke-1.0; Q_k[:,2,2]=1.0
    r_k = [(-xu_ke, xu_ke), (-xs_sub, xs_sub), iv_0(Bk)]
    Qk_iv = iv_Q(Q_k)
    Yk = [iv_add((m_k[:,i], m_k[:,i]), mat_vec(Qk_iv, r_k)[i]) for i in range(3)]
    Fk = lorenz_f_iv(Yk[0], Yk[1], Yk[2])
    u_raw_k = iv_mul_c(iv_add(Yk[0], Yk[1]), 0.5)
    u_sub_k = (np.where(isR_e, u_raw_k[0], -u_raw_k[1]), np.where(isR_e, u_raw_k[1], -u_raw_k[0]))
    dc_sp = eval_poly_iv(dC_MID_IV, u_sub_k)
    v_k0 = [iv_add(iv_1(Bk), dc_sp), iv_sub(iv_1(Bk), dc_sp), iv_0(Bk)]
    w_k0 = iv_cross_z0(v_k0, Fk)
    Qw_k = init_qr(w_k0, Bk)
    if with_fib_col:
      kt_sub, dkt_sub, _ = eval_kt_iv(u_sub_k)
      d_sub = iv_mul((denom_lv[idx_e], denom_lv_hi[idx_e]), (rd_dn(s_off - xs_sub), rd_up(s_off + xs_sub)))
      pad_d = rd_up(curv_k[idx_e] + res_s0[idx_e])
      del_sub = (np.maximum(-w1, rd_dn(d_sub[0] - pad_d)), np.minimum(w1, rd_up(d_sub[1] + pad_d)))
      dkt_neg_k = (np.where(isR_e, dkt_sub[0], -dkt_sub[1]), np.where(isR_e, dkt_sub[1], -dkt_sub[0]))
      Jd_sub = iv_sub(iv_1(Bk), iv_mul(dkt_neg_k, del_sub))
      assert np.all(Jd_sub[0] > 0.9)
      u_dk = iv_div(kt_sub, Jd_sub); s_dk = iv_add(iv_1(Bk), iv_mul(dc_sp, u_dk))
      vd_k = [iv_add(u_dk, s_dk), iv_sub(u_dk, s_dk), iv_0(Bk)]
      w_k1 = iv_cross_z0(vd_k, Fk)
      Wc_k = mat_mul(mat3_inv_point(Qw_k), [[w_k0[i], w_k1[i]] for i in range(3)])
    else:
      Wc_k = mat_mul(mat3_inv_point(Qw_k), [[w_k0[i]] for i in range(3)])
      del_sub = None
    st_out = {"m": m_k, "Q": Q_k, "r": r_k, "Qw": Qw_k, "Wc": Wc_k}
    if ns_s == 1:
      st_out["rc"] = [(-du_c, du_c), (-ds_c, ds_c), iv_0(Bk)]
    return (st_out, idx_e, del_sub) if with_fib_col else st_out
  st_d0, idx_d0_e, del_d0_e = build_fiber_knot_st(q_d, qr_d, isR_d, ns_s=1, with_fib_col=True)
  res_d0 = integrate_to_z_down(st_d0, z_tgt=27.0, must_rise_above=True, order=8)
  kt_d0, _, _ = eval_kt_iv(res_d0["hcu"])
  f0_d0 = iv_sub(res_d0["hcu"], iv_mul(kt_d0, iv_sub(res_d0["hcs"], eval_poly_iv(C_MID_IV, res_d0["hcu"]))))
  f0_d0_xi = psi.eval_iv(f0_d0)
  assert np.all(f0_d0_xi[1] < xi_tot_lo)
  Fz_d0 = res_d0["F"][2]; W_d0 = res_d0["W"]
  du_d0 = iv_div(iv_sub(W_d0[0][0], W_d0[1][0]), iv_mul_c(Fz_d0, 2.0))
  assert np.all(du_d0[0] > 0.0)
  res_d0["du"] = du_d0
  sl_iv_d0 = centered_slope_iv(res_d0)
  sl_dev_d0 = iv_abs(sl_iv_d0)[1]
  del_iv_d0 = centered_del_iv(res_d0)
  kt_do_out, dkt_do_out, _ = eval_kt_iv(res_d0["hu"])
  dpi_do_c = iv_sub(iv_sub(iv_1(Bd), iv_mul(dkt_do_out, del_iv_d0)),
            iv_mul(kt_do_out, sl_iv_d0))
  assert np.all(dpi_do_c[0] > 0.5)
  df0_d0 = iv_mul(dpi_do_c, du_d0)
  assert np.all(df0_d0[0] > 0.0)
  phi_f0_d0 = iv_log_vec(df0_d0)
  tau_d0_iv = res_d0["tau"]
  # [7A-fib] Zero-q-width Fiber-Knot MVT tightening of outer AND Stage-AB eps_img_xi and eps_jac (~22s)!
  t_fib = time.time()
  dfib_d0 = eval_dfib_abs(res_d0)
  eq_d0 = rd_up(dfib_d0 * w1)
  wo_d0_hi = eval_w_iv(res_d0["hu"])[0][1]
  eix_d0 = rd_up(eq_d0 * wo_d0_hi)
  wi_d0_hi = eval_w_iv((q_d, q_d))[0][1]; wo_d0_lo = eval_w_iv(res_d0["hu"])[0][0]
  hw_est_d0 = np.minimum(1.0, rd_up(wi_d0_hi / rd_dn(wo_d0_lo * df0_d0[0])))
  for ns_f, use_eh, thr_f in [(3, False, 3.6e-7), (5, True, 2.7e-7)]:
    eix_cur = rd_up(eq_d0 * wo_d0_hi)
    crit = rd_up(eix_cur * hw_est_d0) if use_eh else eix_cur
    idx_ref = np.where((np.abs(q_d - U_GAM) >= 0.002) & (crit > thr_f))[0]
    if len(idx_ref) == 0: continue
    st_ref, idx_re, del_re = build_fiber_knot_st(q_d[idx_ref], qr_d[idx_ref], isR_d[idx_ref], ns_s=ns_f, with_fib_col=True)
    res_ref = integrate_to_z_down(st_ref, z_tgt=27.0, must_rise_above=True, order=8)
    dfib_ref = eval_dfib_abs(res_ref)
    eq_ref = ftc_eps_img_xi(dfib_ref, np.ones(len(dfib_ref)), del_re, idx_re, len(idx_ref))
    dfib_ref_max = np.zeros(len(idx_ref)); np.maximum.at(dfib_ref_max, idx_re, dfib_ref)
    eq_d0[idx_ref] = np.minimum(eq_d0[idx_ref], eq_ref)
    dfib_d0[idx_ref] = np.minimum(dfib_d0[idx_ref], dfib_ref_max)
  out_M_eh_max = 0.0; out_V_eh_tot = 0.0
  ab_M_eh_max = 0.0; ab_V_eh_tot = 0.0
  for name, is_R in [("N_R+", True), ("N_L+", False)]:
    o = outer_res[name]; ql_o, qh_o = o["q_span_f"]
    ms = (isR_d == is_R)
    qs_k = q_d[ms]; eq_k = eq_d0[ms]; dfb_k = dfib_d0[ms]
    ord_k = np.argsort(qs_k); qs_k, eq_k, dfb_k = qs_k[ord_k], eq_k[ord_k], dfb_k[ord_k]
    B0_o = len(ql_o)
    for b in range(B0_o):
      qb_lo = max(u_min, float(ql_o[b])); qb_hi = min(u_max, float(qh_o[b]))
      if qb_hi <= qb_lo: continue
      kl = max(0, int(np.searchsorted(qs_k, qb_lo, side="right") - 1))
      kr = min(len(qs_k) - 1, int(np.searchsorted(qs_k, qb_hi, side="left")))
      assert qs_k[kl] <= qb_lo and qs_k[kr] >= qb_hi and kr > kl, f"Outer bin {name} b={b} not bracketed by fiber knots!"
      hg_b = rd_up(0.5 * float(np.max(np.diff(qs_k[kl : kr + 1]))))
      ov_seg = np.where((qh_o >= qs_k[kl]) & (ql_o <= qs_k[kr]))[0]
      if len(ov_seg) > 0:
        ddf_seg = float(o["ddf_hi"][ov_seg].max())
        eq_mvt = rd_up(float(eq_k[kl : kr + 1].max()) + rd_up(hg_b * rd_up(ddf_seg * w1)))
        eix_mvt = rd_up(eq_mvt * o["w_out_hi"][b])
        if eix_mvt < o["eps_img_xi"][b]: o["eps_img_xi"][b] = eix_mvt
        dfb_mvt = rd_up(float(dfb_k[kl : kr + 1].max()) + rd_up(hg_b * ddf_seg))
        ej_q_mvt = rd_up(rd_up(rd_up(o["ddf_hi"][b] * w1) + rd_up(rd_up(alpha_thin / o["dq_du_lo"][b]) * dfb_mvt)) / o["df_lo"][b])
        w_rat_mvt = iv_exp_scalar((0.0, rd_up(o["dlogw_out_hi"][b] * eq_mvt)))[1]
        ej_mvt = rd_up(rd_up(w_rat_mvt - 1.0) + rd_up(w_rat_mvt * ej_q_mvt))
        if ej_mvt < o["eps_jac"][b]: o["eps_jac"][b] = ej_mvt
    o_M_eh = float(np.max(rd_up(o["eps_img_xi"] * o["hw_hi_bin"])))
    bad_ob = np.where(rd_up(o["eps_img_xi"] * o["hw_hi_bin"]) > 2.4e-7)[0]
    if len(bad_ob) > 0:
      mid_qs = []
      for b in bad_ob:
        qb_lo = max(u_min, float(ql_o[b])); qb_hi = min(u_max, float(qh_o[b]))
        kl = max(0, int(np.searchsorted(qs_k, qb_lo, side="right") - 1))
        kr = min(len(qs_k) - 1, int(np.searchsorted(qs_k, qb_hi, side="left")))
        for k_ in range(kl, kr): mid_qs.append(0.5 * (qs_k[k_] + qs_k[k_ + 1]))
      mid_qs = np.unique(np.array(mid_qs))
      if len(mid_qs) > 0:
        st_m, idx_me, del_me = build_fiber_knot_st(mid_qs, np.full(len(mid_qs), 1e-11), np.full(len(mid_qs), is_R, dtype=bool), ns_s=5, with_fib_col=True)
        res_m = integrate_to_z_down(st_m, z_tgt=27.0, must_rise_above=True, order=8)
        dfib_m = eval_dfib_abs(res_m)
        eq_m = ftc_eps_img_xi(dfib_m, np.ones(len(dfib_m)), del_me, idx_me, len(mid_qs))
        dfb_m = np.zeros(len(mid_qs)); np.maximum.at(dfb_m, idx_me, dfib_m)
        qs_k = np.concatenate([qs_k, mid_qs]); eq_k = np.concatenate([eq_k, eq_m]); dfb_k = np.concatenate([dfb_k, dfb_m])
        ord_k = np.argsort(qs_k); qs_k, eq_k, dfb_k = qs_k[ord_k], eq_k[ord_k], dfb_k[ord_k]
        for b in bad_ob:
          qb_lo = max(u_min, float(ql_o[b])); qb_hi = min(u_max, float(qh_o[b]))
          kl = max(0, int(np.searchsorted(qs_k, qb_lo, side="right") - 1))
          kr = min(len(qs_k) - 1, int(np.searchsorted(qs_k, qb_hi, side="left")))
          hg_b = rd_up(0.5 * float(np.max(np.diff(qs_k[kl : kr + 1]))))
          ov_seg = np.where((qh_o >= qs_k[kl]) & (ql_o <= qs_k[kr]))[0]
          ddf_seg = float(o["ddf_hi"][ov_seg].max())
          eq_mvt = rd_up(float(eq_k[kl : kr + 1].max()) + rd_up(hg_b * rd_up(ddf_seg * w1)))
          eix_mvt = rd_up(eq_mvt * o["w_out_hi"][b])
          if eix_mvt < o["eps_img_xi"][b]: o["eps_img_xi"][b] = eix_mvt
      o_M_eh = float(np.max(rd_up(o["eps_img_xi"] * o["hw_hi_bin"])))
    o_V_eh = rd_up(float(np.sum(rd_up(o["eps_img_xi"] * rd_up(o["dhw_abs_bin"] * o["dxi_b_hi"])))) * rd_up(1.0 + 2.0 * o["gam_B0"]))
    out_M_eh_max = max(out_M_eh_max, o_M_eh)
    out_V_eh_tot = rd_up(out_V_eh_tot + o_V_eh)
    ab = stageAB_boxes[name]
    ql_ab, qh_ab = ab["q_span_ctr"]; eimg_bA = ab["eimg_bA"]; d_bA = ab["d_bA"]
    ddf_bA = ab["ddf_bA"]; wo_hi_bA = ab["wo_hi_bA"]; hw_hi_bA = ab["hw_hi_bA"]; hw_lo_bA = ab["hw_lo_bA"]
    for b in range(len(ql_ab)):
      if d_bA[b] < 0.002: continue
      qb_lo = float(ql_ab[b]); qb_hi = float(qh_ab[b])
      kl = max(0, int(np.searchsorted(qs_k, qb_lo, side="right") - 1))
      kr = min(len(qs_k) - 1, int(np.searchsorted(qs_k, qb_hi, side="left")))
      if qs_k[kl] <= qb_lo and qs_k[kr] >= qb_hi and kr > kl:
        hg_b = rd_up(0.5 * float(np.max(np.diff(qs_k[kl : kr + 1]))))
        ov_ab = np.where((qh_ab >= qs_k[kl]) & (ql_ab <= qs_k[kr]))[0]
        if len(ov_ab) > 0:
          ddf_seg = float(ddf_bA[ov_ab].max())
          eq_mvt = rd_up(float(eq_k[kl : kr + 1].max()) + rd_up(hg_b * rd_up(ddf_seg * w1)))
          eix_mvt = rd_up(eq_mvt * wo_hi_bA[b])
          if eix_mvt < eimg_bA[b]: eimg_bA[b] = eix_mvt
    ab_M_eh_max = max(ab_M_eh_max, float(np.max(rd_up(eimg_bA * hw_hi_bA))))
    ab_V_eh_tot = rd_up(ab_V_eh_tot + abel_sum_monotone(eimg_bA, hw_lo_bA, hw_hi_bA))
  print(f"[7A-fib] Fiber-knot MVT ({len(idx_ref)} ns=3 knots, {time.time()-t_fib:.2f}s): out_M_eh={out_M_eh_max:.2e}, out_V_eh={out_V_eh_tot:.2e}, ab_M_eh={ab_M_eh_max:.2e}, ab_V_eh={ab_V_eh_tot:.2e}, ej mean R={outer_res['N_R+']['eps_jac'].mean():.2e}/L={outer_res['N_L+']['eps_jac'].mean():.2e}")
  # [7A-cone] 100% rigorous thin-cone invariance across ALL outer boxes + ALL Stage AB boxes + endpoint gaps!
  d2c_max_all = float(iv_abs(d2c_segs)[1].max())
  max_cone_out = 0.0; max_cone_ab = 0.0; worst_ab_info = None
  for name, is_R in [("N_R+", True), ("N_L+", False)]:
    ab_b = stageAB_boxes[name]; ql_ab, qh_ab = ab_b["q_span_f"]; cov_ab = ab_b["curv_ov"]
    max_cone_ab = max(max_cone_ab, ab_b["sl_Bc_max"])
    u_p_all = near_pts[name]["u_p"]
    q_p_all = u_p_all if is_R else -u_p_all
    d_all = np.abs(q_p_all - U_GAM)
    sel_k = d_all >= 2.0e-5
    q_p_ab = q_p_all[sel_k]; d_pa_arr = d_all[sel_k]; Bp_a = len(q_p_ab)
    assert d_pa_arr[0] <= 2.3e-5, f"Overlap gap between resBc (<=2.4e-5) and fiber knots ({d_pa_arr[0]})"
    sl_pa = np.zeros(Bp_a); hu_pa_m = np.zeros(Bp_a); hu_pa_r = np.zeros(Bp_a)
    for mask_s, ns_use in [(d_pa_arr >= 1.5e-4, 1), (d_pa_arr < 1.5e-4, 5)]:
      idx_s = np.where(mask_s)[0]
      if len(idx_s) == 0: continue
      st_s = build_fiber_knot_st(q_p_ab[idx_s], np.full(len(idx_s), 1e-12), np.full(len(idx_s), is_R, dtype=bool), ns_s=ns_use)
      res_s = integrate_to_z_down(st_s, z_tgt=27.0, must_rise_above=True, order=8)
      du_s = iv_div(iv_sub(res_s["W"][0][0], res_s["W"][1][0]), iv_mul_c(res_s["F"][2], 2.0))
      assert np.all(du_s[0] > 0.0); res_s["du"] = du_s
      sl_s = centered_slope_dev(res_s)
      sl_pa[idx_s] = sl_s.reshape(len(idx_s), ns_use).max(axis=1)
      hu_lo_s = res_s["hu"][0].reshape(len(idx_s), ns_use).min(axis=1)
      hu_hi_s = res_s["hu"][1].reshape(len(idx_s), ns_use).max(axis=1)
      hu_pa_m[idx_s] = 0.5*(hu_lo_s + hu_hi_s); hu_pa_r[idx_s] = rd_up(0.5*(hu_hi_s - hu_lo_s))
    for j in range(Bp_a - 1):
      q_seg_lo, q_seg_hi = min(q_p_ab[j], q_p_ab[j+1]), max(q_p_ab[j], q_p_ab[j+1])
      ov_ab = np.where((qh_ab >= q_seg_lo) & (ql_ab <= q_seg_hi))[0]
      assert len(ov_ab) > 0
      cv_diff_j = float(cov_ab[ov_ab].max())
      img_hg = rd_up(0.5 * rd_up(abs(hu_pa_m[j+1] - hu_pa_m[j]) + hu_pa_r[j] + hu_pa_r[j+1]))
      sl_bnd_ab = rd_up(rd_up(max(sl_pa[j], sl_pa[j+1]) + rd_up(cv_diff_j * img_hg)) + eta_sl_ab_max)
      if sl_bnd_ab > max_cone_ab:
        max_cone_ab = sl_bnd_ab
        worst_ab_info = (name, j, float(d_pa_arr[j]), float(max(sl_pa[j], sl_pa[j+1])), float(cv_diff_j*img_hg), ab_b["sl_Bc_max"])
    m_s = (isR_d == is_R) & (np.abs(q_d - U_GAM) >= d_mid - 0.02)
    qs_k = np.concatenate([[q_p_ab[-1]], q_d[m_s]])
    sl_k = np.concatenate([[sl_pa[-1]], sl_dev_d0[m_s]])
    ord_k = np.argsort(qs_k); qs_k = qs_k[ord_k]; sl_k = sl_k[ord_k]
    o = outer_res[name]; ql_o, qh_o = o["q_span_f"]
    assert qs_k[0] <= ql_o.min() + 1e-6 and qs_k[-1] >= qh_o.max() - 1e-6 or (qs_k[0] <= u_min + 1e-6 if not is_R else qs_k[-1] >= u_max - 1e-6)
    for j in range(len(qs_k) - 1):
      hg = rd_up(0.5 * (qs_k[j+1] - qs_k[j]))
      ov_o = np.where((qh_o >= qs_k[j]) & (ql_o <= qs_k[j+1]))[0]
      if len(ov_o) == 0: continue
      du_h = float(o["du_hi"][ov_o].max()); cv_h = float(o["curv_hi"][ov_o].max()); ep_h = float(o["eta_sl_pad"][ov_o].max())
      sl_bnd = rd_up(rd_up(max(sl_k[j], sl_k[j+1]) + rd_up(rd_up(cv_h + d2c_max_all) * rd_up(du_h * hg))) + ep_h)
      max_cone_out = max(max_cone_out, sl_bnd)
  assert max_cone_out < alpha_thin and max_cone_ab < alpha_thin, (max_cone_out, max_cone_ab, alpha_thin, worst_ab_info)
  print(f"[7A-cone] Certified thin-cone invariance: outer<={max_cone_out:.5f}, StageAB<={max_cone_ab:.5f} < alpha_thin={alpha_thin}")
  # [7A-ctr] Fast dedicated centerline-only (alpha_thin=0, ds=curv_e<=2e-6) 2nd-var pass on outer q (~12s):
  t_ctr = time.time()
  ctr_outer = {}
  for name, is_R in [("N_R+", True), ("N_L+", False)]:
    if is_R:
      qe_c = np.concatenate([U_GAM + np.geomspace(0.002, 0.55, 1000),
                   np.linspace(U_GAM + 0.55, U_GAM + 2.0, 950)[1:],
                   np.linspace(U_GAM + 2.0, u_max, 900)[1:]])
    else:
      qe_c = np.concatenate([np.linspace(u_min, U_GAM - 2.0, 900),
                   np.linspace(U_GAM - 2.0, U_GAM - 0.55, 950)[1:],
                   (U_GAM - np.geomspace(0.002, 0.55, 1000))[::-1][1:]])
    ql_c, qh_c = qe_c[:-1], qe_c[1:]
    qm_c = 0.5*(ql_c + qh_c); dq_c = rd_up(0.5*(qh_c - ql_c) + 1e-12)
    Bc = len(qm_c)
    u_c = qm_c if is_R else -qm_c
    s_c = np.polyval(C_MID_POLY, u_c) if is_R else -np.polyval(C_MID_POLY, -u_c)
    dc_c = np.polyval(dC_MID_MID, u_c) if is_R else np.polyval(dC_MID_MID, -u_c)
    d2c_c = np.polyval(d2C_MID_MID, u_c) if is_R else -np.polyval(d2C_MID_MID, -u_c)
    q_sp = (rd_dn(qm_c - dq_c), rd_up(qm_c + dq_c))
    d2c_sp = eval_poly_iv(d2C_MID_IV, q_sp); dc_sp = eval_poly_iv(dC_MID_IV, q_sp)
    dc_pt = eval_poly_iv(dC_MID_IV, (qm_c, qm_c))
    c_pt = eval_poly_iv(C_MID_IV, (qm_c, qm_c))
    if not is_R: c_pt = iv_neg(c_pt)
    res_s_c = iv_abs(iv_sub((s_c, s_c), c_pt))[1]
    res_dc_c = iv_abs(iv_sub((dc_c, dc_c), dc_pt))[1]
    curv_c_r = rd_up(rd_up(0.5 * rd_up(iv_abs(d2c_sp)[1] * rd_up(dq_c * dq_c))) + rd_up(res_dc_c * dq_c) + res_s_c + 1e-12)
    m_c = np.stack([u_c + s_c, u_c - s_c, np.full(Bc, 27.0)], axis=1)
    Q_c = np.zeros((Bc, 3, 3)); Q_c[:,0,0]=1.0+dc_c; Q_c[:,1,0]=1.0-dc_c; Q_c[:,0,1]=1.0; Q_c[:,1,1]=-1.0; Q_c[:,2,2]=1.0
    r_c = [(-dq_c, dq_c), (-curv_c_r, curv_c_r), iv_0(Bc)]
    Qc_iv = iv_Q(Q_c)
    Yc = [iv_add((m_c[:,i], m_c[:,i]), mat_vec(Qc_iv, r_c)[i]) for i in range(3)]
    Fc = lorenz_f_iv(Yc[0], Yc[1], Yc[2])
    vc_raw = [iv_add(iv_1(Bc), dc_sp), iv_sub(iv_1(Bc), dc_sp), iv_0(Bc)]
    wc0 = iv_cross_z0(vc_raw, Fc)
    Qwc = init_qr(wc0, Bc); Wcc = mat_mul(mat3_inv_point(Qwc), [[wc0[i]] for i in range(3)])
    ac_m = [(d2c_c, d2c_c), (-d2c_c, -d2c_c), iv_0(Bc)]
    Jvc = df_mul_vec(Yc[0], Yc[1], Yc[2], vc_raw)
    wtc0 = iv_wt_z0(ac_m, vc_raw, Fc, Jvc)
    alc = est_dtau_vec(u_c, is_R, 1.0+dc_c, 1.0-dc_c, to_x1=False)
    Bwc = B_mul_vec(Yc[0], Yc[1], Yc[2], wc0)
    vc0 = [iv_add(vc_raw[i], iv_mul((alc, alc), Fc[i])) for i in range(3)]
    wtc0 = [iv_add(wtc0[i], iv_mul((alc, alc), Bwc[i])) for i in range(3)]
    Qvc = init_qr(vc0, Bc)
    resc = integrate_to_z_down({"m":m_c,"Q":Q_c,"r":r_c,"Qw":Qwc,"Wc":Wcc,"Qv":Qvc,
                  "vc":mat_vec(mat3_inv_point(Qvc),vc0),"wtc":mat_vec(mat3_inv_point(Qwc),wtc0)},
                   z_tgt=27.0, must_rise_above=True, order=8)
    hu_c = resc["hu"]; Fz_c = resc["F"][2]; du_c_iv = resc["du"]
    assert np.all(du_c_iv[0] > 0.0)
    del_c_iv = centered_del_iv(resc); sl_c_iv = centered_slope_iv(resc)
    dev_c = iv_abs(del_c_iv)[1]; sl_c = iv_abs(sl_c_iv)[1]
    kt_oc, dkt_oc, d2kt_oc = eval_kt_iv(hu_c); d2c_oc = eval_poly_iv(d2C_MID_IV, hu_c)
    dpi_oc = iv_sub(iv_sub(iv_1(Bc), iv_mul(dkt_oc, del_c_iv)), iv_mul(kt_oc, sl_c_iv))
    assert np.all(dpi_oc[0] > 0.5)
    df0_oc = iv_mul(dpi_oc, du_c_iv)
    d2c_neg_c = d2c_sp if is_R else iv_neg(d2c_sp)
    a0_diff_c = iv_abs(iv_sub(d2c_neg_c, (d2c_c, d2c_c)))[1]
    exp_dc = iv_exp_vec(iv_neg(iv_mul(DIV_IV, resc["tau"])))
    det_c_hi = iv_mul(iv_div(iv_abs(Fc[2]), iv_abs(Fz_c)), exp_dc)[1]
    curv_oc = iv_add(resc["curv"], (-rd_up(rd_up(det_c_hi / rd_dn(du_c_iv[0]**3)) * a0_diff_c),
                    rd_up(rd_up(det_c_hi / rd_dn(du_c_iv[0]**3)) * a0_diff_c)))
    cdiff_iv_c = iv_sub(curv_oc, d2c_oc)
    p2_sig_c = iv_add(iv_add(iv_mul(d2kt_oc, del_c_iv), iv_mul_c(iv_mul(dkt_oc, sl_c_iv), 2.0)), iv_mul(kt_oc, cdiff_iv_c))
    fib_pad_c = rd_up(a0_diff_c * max_dfib_outer)
    d2f0_oc = iv_add(iv_sub(iv_mul(dpi_oc, resc["d2u"]), iv_mul(p2_sig_c, iv_mul(du_c_iv, du_c_iv))), (-fib_pad_c, fib_pad_c))
    ctr_outer[name] = {"q_span_ctr": q_sp, "df0": df0_oc, "d2f0": d2f0_oc}
  print(f"[7A-ctr] Centerline 2nd-var pass ({time.time()-t_ctr:.2f}s): N_R+ d2f0_rad med={float(np.median(iv_rad(ctr_outer['N_R+']['d2f0']))):.4f}, N_L+ med={float(np.median(iv_rad(ctr_outer['N_L+']['d2f0']))):.4f}")
  # [7A-knots] Merge certified centerline knots & quadratic-c2 bounds per side
  side_knots = {}
  for name, is_R in [("N_L+", False), ("N_R+", True)]:
    q_all = near_pts[name]["q"]
    f_lo, f_hi = near_pts[name]["f0"]
    ord_i = np.argsort(q_all)
    q_all, f_lo, f_hi = q_all[ord_i], f_lo[ord_i], f_hi[ord_i]
    keep_u = np.concatenate([[True], np.diff(q_all) > 1e-11])
    q_all, f_lo, f_hi = q_all[keep_u], f_lo[keep_u], f_hi[keep_u]
    xi_n_iv = psi.eval_iv((q_all, q_all))
    y_n_iv = psi.eval_iv((f_lo, f_hi))
    x_mid = 0.5 * (xi_n_iv[0] + xi_n_iv[1]); x_rad = iv_rad(xi_n_iv)
    y_mid = 0.5 * (y_n_iv[0] + y_n_iv[1]); y_rad = iv_rad(y_n_iv)
    if not is_R: x_mid[0] = 0.0; x_rad[0] = xi_n_iv[1][0]
    else: x_mid[-1] = xi_tot_m; x_rad[-1] = rd_up(xi_n_iv[1][-1] - xi_tot_m)
    ns_seg = len(q_all) - 1
    d2xi_lo = np.full(ns_seg, -np.inf); d2xi_hi = np.full(ns_seg, np.inf)
    dfxi_lo = np.full(ns_seg, -np.inf); dfxi_hi = np.full(ns_seg, np.inf)
    o = ctr_outer[name]; ab = stageAB_boxes[name]
    s_dir = 1.0 if is_R else -1.0
    for src in [o, ab]:
      ql_s, qh_s = src["q_span_ctr"]
      s_min, s_max = float(ql_s.min()), float(qh_s.max())
      w_in_s, dlw_in_s = eval_w_iv((ql_s, qh_s))
      df_s = src["df0"]; d2f_s = src["d2f0"]
      loc_df_lo = np.full(ns_seg, np.inf); loc_df_hi = np.full(ns_seg, -np.inf)
      loc_d2_lo = np.full(ns_seg, np.inf); loc_d2_hi = np.full(ns_seg, -np.inf)
      for b in range(len(ql_s)):
        k0_s = max(0, int(np.searchsorted(q_all, ql_s[b], side="right") - 1))
        k1_s = min(ns_seg, int(np.searchsorted(q_all, qh_s[b], side="left")))
        if k1_s <= k0_s: continue
        img_lo = np.minimum(f_lo[k0_s:k1_s], f_lo[k0_s+1:k1_s+1])
        img_hi = np.maximum(f_hi[k0_s:k1_s], f_hi[k0_s+1:k1_s+1])
        w_o_k, dlw_o_k = eval_w_iv((img_lo, img_hi))
        nk = k1_s - k0_s
        wi_k = iv_full(nk, w_in_s[0][b], w_in_s[1][b])
        dlwi_k = iv_full(nk, dlw_in_s[0][b], dlw_in_s[1][b])
        df_k = iv_full(nk, df_s[0][b], df_s[1][b])
        d2f_k = iv_full(nk, d2f_s[0][b], d2f_s[1][b])
        dfxi_k = iv_div(iv_mul(w_o_k, df_k), wi_k)
        br_k = iv_sub(iv_add(d2f_k, iv_mul(dlw_o_k, iv_mul(df_k, df_k))), iv_mul_c(iv_mul(dlwi_k, df_k), s_dir))
        d2xi_k = iv_div(iv_mul(w_o_k, br_k), iv_mul(wi_k, wi_k))
        loc_df_lo[k0_s:k1_s] = np.minimum(loc_df_lo[k0_s:k1_s], dfxi_k[0])
        loc_df_hi[k0_s:k1_s] = np.maximum(loc_df_hi[k0_s:k1_s], dfxi_k[1])
        loc_d2_lo[k0_s:k1_s] = np.minimum(loc_d2_lo[k0_s:k1_s], d2xi_k[0])
        loc_d2_hi[k0_s:k1_s] = np.maximum(loc_d2_hi[k0_s:k1_s], d2xi_k[1])
      wh = (q_all[:-1] >= s_min) & (q_all[1:] <= s_max) & np.isfinite(loc_d2_lo)
      dfxi_lo[wh] = np.maximum(dfxi_lo[wh], loc_df_lo[wh])
      dfxi_hi[wh] = np.minimum(dfxi_hi[wh], loc_df_hi[wh])
      d2xi_lo[wh] = np.maximum(d2xi_lo[wh], loc_d2_lo[wh])
      d2xi_hi[wh] = np.minimum(d2xi_hi[wh], loc_d2_hi[wh])
    assert np.all(np.isfinite(d2xi_lo)) and np.all(np.isfinite(d2xi_hi)) and np.all(d2xi_lo <= d2xi_hi) and np.all(dfxi_lo > 0.0) and np.all(dfxi_lo <= dfxi_hi), f"{name} uncovered or empty-intersection segment!"
    h_seg = x_mid[1:] - x_mid[:-1]
    h_seg_lo = rd_dn(xi_n_iv[0][1:] - xi_n_iv[1][:-1])
    h_seg_hi = rd_up(xi_n_iv[1][1:] - xi_n_iv[0][:-1])
    assert np.all(h_seg_lo > 0.0)
    c2_seg = 0.5 * (d2xi_lo + d2xi_hi)
    r2_seg = rd_up(0.5 * rd_up(d2xi_hi - d2xi_lo))
    d2_abs_seg = np.maximum(np.abs(d2xi_lo), np.abs(d2xi_hi))
    del_l = rd_up(y_rad[:-1] + rd_up(x_rad[:-1] * dfxi_hi))
    del_r = rd_up(y_rad[1:] + rd_up(x_rad[1:] * dfxi_hi))
    del_max = np.maximum(del_l, del_r)
    eps_quad_seg = rd_up(del_max + rd_up(0.125 * rd_up(r2_seg * rd_up(h_seg_hi * h_seg_hi))))
    side_knots[name] = {
      "x_mid": x_mid, "x_rad": x_rad, "xi_n_iv": xi_n_iv,
      "y_mid": y_mid, "y_rad": y_rad, "y_n_iv": y_n_iv,
      "h_seg": h_seg, "h_seg_lo": h_seg_lo, "h_seg_hi": h_seg_hi,
      "c2_seg": c2_seg, "r2_seg": r2_seg, "d2_abs_seg": d2_abs_seg,
      "dfxi_lo": dfxi_lo, "dfxi_hi": dfxi_hi, "del_l": del_l, "del_r": del_r,
      "del_max": del_max, "eps_quad_seg": eps_quad_seg, "ns_seg": ns_seg,
    }
  # [7A] EXACT Preimage-Based Coarse Ulam Matrix P0 (M0 x M0, ZERO linearity approximation!)
  xi_g_lo, xi_g_hi = float(xi_gam_iv[0][0]), float(xi_gam_iv[1][0])
  def certified_preimages(sk, is_R, y_targets):
    xm, ym, xr, yr = sk["x_mid"], sk["y_mid"], sk["x_rad"], sk["y_rad"]
    hs, c2, r2, dl_s, dr_s, dfl, dfh = sk["h_seg"], sk["c2_seg"], sk["r2_seg"], sk["del_l"], sk["del_r"], sk["dfxi_lo"], sk["dfxi_hi"]
    ns = sk["ns_seg"]
    df_adj = np.empty(ns + 1); df_adj[0] = dfh[0]; df_adj[-1] = dfh[-1]; df_adj[1:-1] = np.maximum(dfh[:-1], dfh[1:])
    del_pt = rd_up(yr + rd_up(xr * df_adj))
    y_lo_m = rd_dn(ym - del_pt); y_hi_m = rd_up(ym + del_pt)
    yt = np.asarray(y_targets, dtype=np.float64); nt = len(yt)
    x_lo_out = np.empty(nt); x_hi_out = np.empty(nt)
    if is_R:
      y_lo_mon = np.maximum.accumulate(y_lo_m); y_hi_mon = np.minimum.accumulate(y_hi_m[::-1])[::-1]
      m_lo = yt <= y_lo_mon[0]; m_hi = (~m_lo) & (yt >= y_hi_mon[-1]); act = ~(m_lo | m_hi)
      x_lo_out[m_lo] = x_hi_out[m_lo] = xm[0]; x_lo_out[m_hi] = x_hi_out[m_hi] = xm[-1]
      ya = yt[act]
      sl = np.maximum(0, np.searchsorted(y_hi_mon, ya, side="right") - 1)
      sr = np.minimum(ns, np.searchsorted(y_lo_mon, ya, side="left"))
      eq = sr <= sl
      s = np.clip(np.searchsorted(ym, ya, side="right") - 1, sl, np.maximum(sl, sr - 1))
      x_g = xm[s] + hs[s] * np.clip((ya - ym[s]) / np.maximum(ym[s + 1] - ym[s], 1e-15), 0.0, 1.0)
    else:
      y_lo_mon = np.maximum.accumulate(y_lo_m[::-1])[::-1]; y_hi_mon = np.minimum.accumulate(y_hi_m)
      y_lo_rev = y_lo_mon[::-1]; y_hi_rev = y_hi_mon[::-1]; ym_rev = ym[::-1]
      m_lo = yt <= y_lo_mon[-1]; m_hi = (~m_lo) & (yt >= y_hi_mon[0]); act = ~(m_lo | m_hi)
      x_lo_out[m_lo] = x_hi_out[m_lo] = xm[-1]; x_lo_out[m_hi] = x_hi_out[m_hi] = xm[0]
      ya = yt[act]
      idx_lo_r = np.searchsorted(y_lo_rev, ya, side="left")
      sl = np.where(idx_lo_r <= ns, np.maximum(0, ns - idx_lo_r), 0)
      idx_hi_r = np.searchsorted(y_hi_rev, ya, side="right") - 1
      sr = np.where(idx_hi_r >= 0, np.minimum(ns, ns - idx_hi_r), ns)
      eq = sr <= sl
      s = np.clip((ns - 1) - np.clip(np.searchsorted(ym_rev, ya, side="right") - 1, 0, ns - 1), sl, np.maximum(sl, sr - 1))
      x_g = xm[s] + hs[s] * np.clip((ym[s] - ya) / np.maximum(ym[s] - ym[s + 1], 1e-15), 0.0, 1.0)
    x0s, x1s, y0s, y1s, hss, c2s = xm[s], xm[s + 1], ym[s], ym[s + 1], hs[s], c2[s]
    for _ in range(4):
      t_ = (x_g - x0s) / hss
      qv = (1.0 - t_) * y0s + t_ * y1s + 0.5 * c2s * (x_g - x0s) * (x_g - x1s)
      dqv = (y1s - y0s) / hss + c2s * (x_g - 0.5 * (x0s + x1s))
      denom_n = np.maximum(dqv, 1e-12) if is_R else np.minimum(dqv, -1e-12)
      x_g = np.clip(x_g - (qv - ya) / denom_n, x0s, x1s)
    xg_iv = (x_g, x_g)
    dx_l = iv_sub(xg_iv, (x0s, x0s)); dx_r = iv_sub(xg_iv, (x1s, x1s))
    t_iv = iv_div(dx_l, (rd_dn(x1s - x0s), rd_up(x1s - x0s)))
    omt_iv = iv_sub(iv_1(len(ya)), t_iv)
    p_iv = iv_mul(dx_l, dx_r)
    q_iv = iv_add(iv_add(iv_mul(omt_iv, (y0s, y0s)), iv_mul(t_iv, (y1s, y1s))), iv_mul_c(iv_mul((c2s, c2s), p_iv), 0.5))
    eq_pt = rd_up(rd_up(rd_up(omt_iv[1] * dl_s[s]) + rd_up(t_iv[1] * dr_s[s])) + rd_up(0.5 * rd_up(r2[s] * iv_abs(p_iv)[1])))
    f_lo_g = rd_dn(q_iv[0] - eq_pt); f_hi_g = rd_up(q_iv[1] + eq_pt)
    df_min = np.array([dfl[sl[i]:sr[i]].min() if sr[i] > sl[i] else dfl[sl[i]] for i in range(len(ya))])
    if is_R:
      xl = np.where(f_hi_g <= ya, x_g, rd_dn(x_g - rd_up((f_hi_g - ya) / df_min)))
      xh = np.where(f_lo_g >= ya, x_g, rd_up(x_g + rd_up((ya - f_lo_g) / df_min)))
    else:
      xl = np.where(f_lo_g >= ya, x_g, rd_dn(x_g - rd_up((ya - f_lo_g) / df_min)))
      xh = np.where(f_hi_g <= ya, x_g, rd_up(x_g + rd_up((f_hi_g - ya) / df_min)))
    x_lo_out[act] = np.where(eq, xm[sl], np.maximum(xm[sl], xl))
    x_hi_out[act] = np.where(eq, xm[sl], np.minimum(xm[sr], xh))
    assert np.all(x_lo_out <= x_hi_out)
    return x_lo_out, x_hi_out
  M_c = 3200; M_med = 42000
  xi_em = np.linspace(0.0, xi_tot_m, M_med + 1)
  dxi_m_lo = rd_dn(xi_em[1:] - xi_em[:-1]); dxi_m_hi = rd_up(xi_em[1:] - xi_em[:-1])
  dxi_m_max = float(dxi_m_hi.max())
  max_img_xi_hi = max(rd_up(float(side_knots["N_L+"]["y_mid"][0]) + float(side_knots["N_L+"]["del_l"][0])),
            rd_up(float(side_knots["N_R+"]["y_mid"][-1]) + float(side_knots["N_R+"]["del_r"][-1])))
  k_left = int(np.searchsorted(xi_em, p0_xi_iv[0], side="left") - 1)
  k_right = int(np.searchsorted(xi_em, max_img_xi_hi, side="right"))
  assert k_left >= 1 and k_right <= M_med - 1 and xi_em[k_left] < p0_xi_iv[0] and xi_em[k_right] > max_img_xi_hi
  c_e = np.round(np.linspace(k_left, k_right, M_c + 1)).astype(np.int32)
  assert np.all(np.diff(c_e) >= 1)
  dxi_c_max = float(max(xi_em[k_left], rd_up(xi_tot_m - xi_em[k_right]), float(rd_up(xi_em[c_e[1:]] - xi_em[c_e[:-1]]).max())))
  k_b_max = int(np.diff(c_e).max())
  XR_lo, XR_hi = certified_preimages(side_knots["N_R+"], True, xi_em)
  XL_lo, XL_hi = certified_preimages(side_knots["N_L+"], False, xi_em)
  x_grL_edge = float(side_knots["N_L+"]["x_mid"][-1])
  x_grR_edge = float(side_knots["N_R+"]["x_mid"][0])
  coo_k, coo_j, coo_lo, coo_hi = [], [], [], []
  row_deg = np.zeros(M_med, dtype=np.int32)
  for k in range(M_med):
    for (a_lo, a_hi, b_lo, b_hi) in ((XR_lo[k], XR_hi[k], XR_lo[k+1], XR_hi[k+1]),
                     (XL_lo[k+1], XL_hi[k+1], XL_lo[k], XL_hi[k])):
      if b_hi > a_lo:
        j0 = max(0, int(np.searchsorted(xi_em, a_lo, side="right") - 1))
        j1 = min(M_med - 1, int(np.searchsorted(xi_em, b_hi, side="right") - 1))
        for j in range(j0, j1 + 1):
          ov_lo = max(0.0, rd_dn(min(b_lo, xi_em[j+1]) - max(a_hi, xi_em[j])))
          ov_hi = max(0.0, rd_up(min(b_hi, xi_em[j+1]) - max(a_lo, xi_em[j])))
          if ov_hi > 0.0:
            coo_k.append(k); coo_j.append(j)
            coo_lo.append(rd_dn(ov_lo / dxi_m_hi[j])); coo_hi.append(rd_up(ov_hi / dxi_m_lo[j]))
            row_deg[k] += 1
  coo_k = np.array(coo_k, dtype=np.int32); coo_j = np.array(coo_j, dtype=np.int32)
  coo_lo = np.array(coo_lo, dtype=np.float64); coo_hi = np.array(coo_hi, dtype=np.float64)
  coo_mid = 0.5 * (coo_lo + coo_hi)
  k_gr0 = max(0, int(np.searchsorted(xi_em, p0_xi_iv[0], side="right") - 1))
  gr_col_extra = np.zeros(M_med)
  col_sum_nogr = np.zeros(M_med)
  np.add.at(col_sum_nogr, coo_j, coo_mid)
  gr_rem = {}
  for j in range(M_med):
    ov_gr = max(0.0, rd_up(min(x_grR_edge, xi_em[j+1]) - max(x_grL_edge, xi_em[j])))
    if ov_gr > 0.0:
      gr_col_extra[j] = rd_up(ov_gr / dxi_m_lo[j])
      gr_rem[j] = max(0.0, 1.0 - float(col_sum_nogr[j]))
  col_sum_tot = col_sum_nogr.copy()
  for jg, rm in gr_rem.items(): col_sum_tot[jg] += rm
  assert np.all(col_sum_tot > 0.5)
  coo_m_norm = coo_mid / col_sum_tot[coo_j]
  gr_pairs = [(jg, rm / float(col_sum_tot[jg])) for jg, rm in gr_rem.items() if rm > 0.0]
  u_eps = np.finfo(np.float64).eps * 0.5
  gam_Mm = rd_up((M_med * u_eps) / (1.0 - M_med * u_eps))
  col_err_nogr = np.zeros(M_med); col_err_norm = np.zeros(M_med)
  np.add.at(col_err_nogr, coo_j, np.maximum(rd_up(coo_hi - coo_mid), rd_up(coo_mid - coo_lo)))
  np.add.at(col_err_norm, coo_j, np.abs(coo_m_norm - coo_mid))
  for jg, wg in gr_pairs: col_err_norm[jg] = rd_up(col_err_norm[jg] + wg)
  e_col = rd_up(rd_up(col_err_nogr + col_err_norm + gr_col_extra) + rd_up(4.0 * gam_Mm))
  R_max = int(row_deg.max())
  assert R_max <= 10, f"Unexpected R_max={R_max}"
  idx_row = np.zeros((R_max, M_med), dtype=np.int32)
  w_row = np.zeros((R_max, M_med), dtype=np.float64)
  row_starts = np.zeros(M_med, dtype=np.int32)
  row_starts[1:] = np.cumsum(row_deg[:-1])
  slot_idx = np.arange(len(coo_k), dtype=np.int32) - row_starts[coo_k]
  idx_row[slot_idx, coo_k] = coo_j
  w_row[slot_idx, coo_k] = coo_m_norm
  u_eps32 = float(np.finfo(np.float32).eps) * 0.5
  w_row32 = w_row.astype(np.float32)
  for r in range(R_max):
    np.add.at(e_col, idx_row[r], np.abs(w_row32[r].astype(np.float64) - w_row[r]))
  gr_pairs32 = [(jg, np.float32(wg)) for jg, wg in gr_pairs]
  for (jg, wg), (_, wg32) in zip(gr_pairs, gr_pairs32):
    e_col[jg] = rd_up(e_col[jg] + abs(float(wg32) - wg))
  e_col = rd_up(e_col + rd_up(4.0 * gam_Mm))
  gam_R32 = rd_up(((R_max + len(gr_pairs) + 2) * u_eps32) / (1.0 - (R_max + len(gr_pairs) + 2) * u_eps32))
  gam_Mm32 = rd_up((M_med * u_eps32) / (1.0 - M_med * u_eps32))
  assert gam_Mm32 < 0.05
  e_col32 = e_col.astype(np.float32)
  e_col32 = np.where(e_col32.astype(np.float64) < e_col, np.nextafter(e_col32, np.float32(np.inf)), e_col32)
  assert np.all(e_col32.astype(np.float64) >= e_col)
  def apply_P_med_vec(v):
    out = w_row[0] * v[idx_row[0]]
    for r in range(1, R_max): out += w_row[r] * v[idx_row[r]]
    for jg, wg in gr_pairs: out[k_gr0] += wg * v[jg]
    return out
  v_med = np.ones(M_med) / M_med
  for _ in range(300): v_med = apply_P_med_vec(v_med)
  v_med /= v_med.sum()
  cn_dict = {28: 0.0, 30: 0.0, 32: 0.0, 34: 0.0}
  dn_dict = {28: 0.0, 30: 0.0, 32: 0.0, 34: 0.0}; en_dict = {28: 0.0, 30: 0.0, 32: 0.0, 34: 0.0}
  e_col_max = float(e_col.max())
  blk_c = 64
  for b0 in range(0, M_c, blk_c):
    b1 = min(M_c, b0 + blk_c); nb = b1 - b0
    W = np.zeros((M_med, nb), dtype=np.float32)
    outW = np.empty_like(W)
    tmpW = np.empty_like(W)
    for j in range(nb):
      i0_b, i1_b = int(c_e[b0 + j]), int(c_e[b0 + j + 1])
      W[i0_b:i1_b, j] = np.float32(1.0 / (i1_b - i0_b))
    err_blk = np.full(nb, rd_up(4.0 * k_b_max * u_eps32))
    for step in range(1, 35):
      ecW = rd_up((e_col32 @ W).astype(np.float64) / rd_dn(1.0 - gam_Mm32) + 1e-30)
      rnd_err = rd_up(gam_R32 * rd_up(1.0 + rd_up(err_blk + ecW)) + 1e-30)
      err_blk = rd_up(err_blk + rd_up(ecW + rnd_err))
      np.take(W, idx_row[0], axis=0, out=outW)
      outW *= w_row32[0][:, None]
      for r in range(1, R_max):
        np.take(W, idx_row[r], axis=0, out=tmpW)
        tmpW *= w_row32[r][:, None]
        outW += tmpW
      for jg, wg32 in gr_pairs32: outW[k_gr0] += wg32 * W[jg]
      W, outW = outW, W
      if step in cn_dict:
        d_blk = np.sum(np.abs(W.astype(np.float64) - v_med[:, None]), axis=0)
        c_blk = rd_up(d_blk + err_blk + rd_up(rd_up(2.0 + err_blk) * rd_up(2.0 * gam_Mm)))
        cn_dict[step] = max(cn_dict[step], float(c_blk.max()))
        dn_dict[step] = max(dn_dict[step], float(d_blk.max()))
        en_dict[step] = max(en_dict[step], float(err_blk.max()))
  n_cands = []
  for n_c in (28, 30, 32, 34):
    cn = cn_dict[n_c]
    th = rd_up(cn + rd_up(rd_up(rd_up(0.5 * dxi_c_max) + rd_up(0.5 * dxi_m_max * n_c)) * C_BV_xi))
    n_cands.append((n_c, cn, th))
  print(f"[7A] Coarse-Fine M_c={M_c}/M_med={M_med} (R_max={R_max}, {time.time()-t7:.2f}s): e_col max={e_col_max:.4f}/med={float(np.median(e_col)):.2e}, " +
      ", ".join([f"n={nc}:d={dn_dict[nc]:.3f}+e={en_dict[nc]:.3f}/th={th:.4f}" for nc, cn, th in n_cands]))
  assert min(th for _, _, th in n_cands) < 0.85
  del idx_row, w_row, w_row32, coo_k, coo_j, coo_lo, coo_hi, coo_mid, coo_m_norm
  del XR_lo, XR_hi, XL_lo, XL_hi, xi_em, e_col, e_col32, v_med, near_pts, ctr_outer, res_d0, st_d0
  # [7B] Fine M1 = 6,000,000 sparse vectorized Ulam with EXACT quadratic-c2 interpolation (low-memory)
  t7b = time.time()
  M1 = 6000000; dxi1 = xi_tot_m / M1
  xi_e1 = np.linspace(0.0, xi_tot_m, M1 + 1)
  xi_g_m = 0.5 * (xi_g_lo + xi_g_hi); p0_xi_m = 0.5 * (p0_xi_iv[0] + p0_xi_iv[1])
  def build_ye1():
    ye1_ = np.zeros(M1 + 1)
    for name_, is_R_ in [("N_L+", False), ("N_R+", True)]:
      sk_ = side_knots[name_]
      xm_, ym_, hs_, c2_, ns_ = sk_["x_mid"], sk_["y_mid"], sk_["h_seg"], sk_["c2_seg"], sk_["ns_seg"]
      idx_p_ = np.where((xi_e1 > xi_g_m) if is_R_ else (xi_e1 <= xi_g_m))[0]
      for c0_ in range(0, len(idx_p_), 500_000):
        ip_ = idx_p_[c0_:c0_+500_000]; xp_ = xi_e1[ip_]
        jj_ = np.clip(np.searchsorted(xm_, xp_, side="right") - 1, 0, ns_ - 1)
        dxl_ = xp_ - xm_[jj_]; dxr_ = xp_ - xm_[jj_ + 1]
        ts_ = np.clip(dxl_ / hs_[jj_], 0.0, 1.0)
        yq_ = (1.0 - ts_) * ym_[jj_] + ts_ * ym_[jj_ + 1] + 0.5 * c2_[jj_] * dxl_ * dxr_
        if is_R_:
          yq_ = np.where(xp_ < xm_[0], p0_xi_m + (ym_[0] - p0_xi_m) * np.clip((xp_ - xi_g_m) / max(xm_[0] - xi_g_m, 1e-15), 0.0, 1.0), yq_)
        else:
          yq_ = np.where(xp_ > xm_[-1], p0_xi_m + (ym_[-1] - p0_xi_m) * np.clip((xi_g_m - xp_) / max(xi_g_m - xm_[-1], 1e-15), 0.0, 1.0), yq_)
        assert np.all((yq_ >= 0.0) & (yq_ <= xi_tot_m))
        ye1_[ip_] = yq_
    return ye1_
  ye1 = build_ye1()
  gam_M1 = rd_up((M1 * u_eps) / (1.0 - M1 * u_eps))
  def solve_P1():
    j_gam_ = int(np.searchsorted(xi_e1, xi_g_m) - 1)
    ylo1_ = np.minimum(ye1[:-1], ye1[1:]); yhi1_ = np.maximum(ye1[:-1], ye1[1:])
    ylo_s_ = np.concatenate([ylo1_[:j_gam_], [p0_xi_m, p0_xi_m], ylo1_[j_gam_+1:]])
    yhi_s_ = np.concatenate([yhi1_[:j_gam_], [ye1[j_gam_], ye1[j_gam_+1]], yhi1_[j_gam_+1:]])
    del ylo1_, yhi1_
    k0_s_ = np.clip(np.floor(ylo_s_ / dxi1).astype(np.int32), 0, M1 - 1)
    k1_s_ = np.clip(np.floor(yhi_s_ / dxi1).astype(np.int32), 0, M1 - 1)
    span_s_ = yhi_s_ - ylo_s_
    same_b_ = (k0_s_ == k1_s_) | (span_s_ <= 1e-15)
    has_mid_ = (k1_s_ >= k0_s_ + 2) & (~same_b_)
    safe_sp_ = np.where(same_b_, 1.0, span_s_); del span_s_
    ov0_ = np.where(same_b_, 1.0, (np.minimum(yhi_s_, (k0_s_ + 1)*dxi1) - ylo_s_) / safe_sp_)
    ov1_ = np.where(same_b_, 0.0, (yhi_s_ - np.maximum(ylo_s_, k1_s_*dxi1)) / safe_sp_)
    idx_m_ = np.where(has_mid_)[0].astype(np.int32)
    ov_mid_m_ = dxi1 / safe_sp_[idx_m_]
    del ylo_s_, yhi_s_, same_b_, safe_sp_, has_mid_
    src_j_ = np.concatenate([np.arange(j_gam_, dtype=np.int32), np.array([j_gam_, j_gam_], dtype=np.int32), np.arange(j_gam_ + 1, M1, dtype=np.int32)])
    wt_g0_ = (xi_g_m - xi_e1[j_gam_]) / dxi1; wt_g1_ = (xi_e1[j_gam_ + 1] - xi_g_m) / dxi1
    k0_m_ = k0_s_[idx_m_]; k1_m_ = k1_s_[idx_m_]
    def mv_p1(v_):
      vw_ = v_[src_j_]; vw_[j_gam_] *= wt_g0_; vw_[j_gam_ + 1] *= wt_g1_
      out_v_ = np.zeros(M1)
      np.add.at(out_v_, k0_s_, vw_ * ov0_)
      np.add.at(out_v_, k1_s_, vw_ * ov1_)
      if len(idx_m_) > 0:
        diff_ = np.zeros(M1 + 1)
        val_m_ = vw_[idx_m_] * ov_mid_m_
        np.add.at(diff_, k0_m_ + 1, val_m_); np.add.at(diff_, k1_m_, -val_m_)
        out_v_ += np.cumsum(diff_[:-1])
      return out_v_
    v1_ = np.ones(M1) / M1
    for it_ in range(200):
      v1_n_ = mv_p1(v1_); res_v1_ = float(np.sum(np.abs(v1_n_ - v1_))); v1_ = v1_n_
      if res_v1_ < 1e-12: break
    v1_ = np.maximum(0.0, v1_); v1_[0] = 0.0; v1_[-1] = 0.0; v1_ /= np.sum(v1_)
    assert v1_[0] == 0.0 and v1_[-1] == 0.0, f"v1 endpoints nonzero: {v1_[0]}, {v1_[-1]}"
    vw_ = v1_[src_j_]; vw_[j_gam_] *= wt_g0_; vw_[j_gam_ + 1] *= wt_g1_
    out_v_ = np.zeros(M1)
    np.add.at(out_v_, k0_s_, vw_ * ov0_)
    np.add.at(out_v_, k1_s_, vw_ * ov1_)
    if len(idx_m_) > 0:
      mid_span_m_ = k1_m_ - k0_m_ - 1
      vw_m_ = vw_[idx_m_] * ov_mid_m_
      max_direct_ = 24
      for off_ in range(1, max_direct_ + 1):
        sel_ = mid_span_m_ >= off_
        if not np.any(sel_): break
        np.add.at(out_v_, k0_m_[sel_] + off_, vw_m_[sel_])
      for ib_ in np.where(mid_span_m_ > max_direct_)[0]:
        out_v_[k0_m_[ib_] + max_direct_ + 1 : k1_m_[ib_]] += vw_m_[ib_]
    res_cert_ = rd_up(float(np.sum(np.abs(out_v_ - v1_))) + rd_up(4.0 * gam_M1))
    return v1_, res_cert_, it_
  v1, res_v1_cert, it = solve_P1()
  rho1_max_val = rd_up(float(v1.max()) / dxi1)
  var_rho1 = rd_up(rd_up(float(np.sum(np.abs(np.diff(v1)))) / dxi1) * rd_up(1.0 + 3.0 * gam_M1))
  hw_gr_hi = rd_up(psi.w_max / rd_dn(float(eval_w_iv(iv_pt(u_min, u_max))[0][0][0]) * df_gr_lo))
  var_L_rho1 = rd_up(rd_up(alpha_ly * var_rho1) + B_ly + rd_up(2.0 * hw_gr_hi * rho1_max_val))
  print(f"[7B] Fine M1={M1} ({time.time()-t7b:.2f}s, {it+1} iters): res={res_v1_cert:.2e}, max(rho1)={rho1_max_val:.5f}, Var(rho1)={var_rho1:.5f}")
  def build_eps_bins():
    ev_all_ = np.zeros(M1); ed_all_ = np.zeros(M1)
    dxi1_sq_ = rd_up(dxi1 * dxi1)
    for name_, is_R_ in [("N_L+", False), ("N_R+", True)]:
      sk_ = side_knots[name_]
      xm_, hs_, hsl_, hsh_ = sk_["x_mid"], sk_["h_seg"], sk_["h_seg_lo"], sk_["h_seg_hi"]
      c2_, r2_, d2a_ = sk_["c2_seg"], sk_["r2_seg"], sk_["d2_abs_seg"]
      dfl_, dl_, dr_, eqs_, ns_, xr_ = sk_["dfxi_lo"], sk_["del_l"], sk_["del_r"], sk_["eps_quad_seg"], sk_["ns_seg"], sk_["x_rad"]
      ev_seg_ = rd_up(eqs_ + rd_up(0.125 * rd_up(np.abs(c2_) * dxi1_sq_)))
      ed_seg_ = rd_up(rd_up(rd_up((dl_ + dr_) / hsl_) + rd_up(0.5 * rd_up(r2_ * hsh_))) + rd_up(0.5 * rd_up(np.abs(c2_) * dxi1)))
      idx_b_ = np.where((xi_e1[:-1] >= xm_[0]) & (xi_e1[1:] <= xm_[-1]))[0]
      for c0_ in range(0, len(idx_b_), 500_000):
        ib_ = idx_b_[c0_:c0_+500_000]
        x0_ = xi_e1[ib_]; x1_ = xi_e1[ib_ + 1]
        j0_ = np.clip(np.searchsorted(xm_, x0_, side="right") - 1, 0, ns_ - 1)
        j1_ = np.clip(np.searchsorted(xm_, x1_, side="right") - 1, 0, ns_ - 1)
        ev_b_ = ev_seg_[j0_].copy()
        t0_ = np.clip((x0_ - xm_[j0_]) / hs_[j0_], 0.0, 1.0)
        t1_ = np.clip((x1_ - xm_[j0_]) / hs_[j0_], 0.0, 1.0)
        p_raw_ = np.maximum(0.5 - t0_ * (1.0 - t0_), 0.5 - t1_ * (1.0 - t1_))
        p_pad_ = rd_up(2.0 * np.maximum(xr_[j0_], xr_[j0_ + 1]) / hsl_[j0_])
        peano_ = np.minimum(0.5, rd_up(p_raw_ + p_pad_))
        ed_b_ = rd_up(rd_up(rd_up(rd_up((dl_[j0_] + dr_[j0_]) / hsl_[j0_]) +
                     rd_up(peano_ * rd_up(r2_[j0_] * hsh_[j0_]))) +
                 rd_up(0.5 * rd_up(np.abs(c2_[j0_]) * dxi1))) / dfl_[j0_])
        for kk_ in np.where(j1_ > j0_)[0]:
          a_, b_ = int(j0_[kk_]), int(j1_[kk_]) + 1
          d2_m_ = float(d2a_[a_:b_].max())
          ev_b_[kk_] = rd_up(float(eqs_[a_:b_].max()) + rd_up(0.125 * rd_up(d2_m_ * dxi1_sq_)))
          ed_b_[kk_] = rd_up(rd_up(float(ed_seg_[a_:b_].max()) + rd_up(d2_m_ * dxi1)) / float(dfl_[a_:b_].min()))
        ev_all_[ib_] = ev_b_; ed_all_[ib_] = ed_b_
    return ev_all_, ed_all_
  eps_val_bin, eps_der_rel_bin = build_eps_bins()
  q_e1_lo = np.empty(M1 + 1); q_e1_hi = np.empty(M1 + 1)
  for c0_ in range(0, M1 + 1, 500_000):
    c1_ = min(M1 + 1, c0_ + 500_000)
    ql_, qh_ = psi_inv_fast(xi_e1[c0_:c1_])
    q_e1_lo[c0_:c1_] = ql_; q_e1_hi[c0_:c1_] = qh_
  eps_jac_bin = np.zeros(M1)
  phi_lo_b = np.full(M1, np.inf); phi_hi_b = np.full(M1, -np.inf)
  tau_lo_b = np.full(M1, np.inf); tau_hi_b = np.full(M1, -np.inf)
  has_L_bin = np.zeros(M1, dtype=bool)
  for name, is_R in [("N_R+", True), ("N_L+", False)]:
    o = outer_res[name]; ql_o, qh_o = o["q_span_f"]
    for b in range(len(ql_o)):
      i0 = max(0, int(np.searchsorted(q_e1_hi, ql_o[b], side="right") - 1))
      i1 = min(M1, int(np.searchsorted(q_e1_lo, qh_o[b], side="left")))
      if i1 > i0:
        tau_lo_b[i0:i1] = np.minimum(tau_lo_b[i0:i1], o["tau"][0][b])
        tau_hi_b[i0:i1] = np.maximum(tau_hi_b[i0:i1], o["tau"][1][b])
        phi_lo_b[i0:i1] = np.minimum(phi_lo_b[i0:i1], o["phi"][0][b])
        phi_hi_b[i0:i1] = np.maximum(phi_hi_b[i0:i1], o["phi"][1][b])
        eps_jac_bin[i0:i1] = np.maximum(eps_jac_bin[i0:i1], o["eps_jac"][b])
        if o["L_phi"][b] > 0.0 and o["L_tau"][b] > 0.0: has_L_bin[i0:i1] = True
    ab = stageAB_boxes[name]; ql_a, qh_a = ab["q_span_f"]
    for b in range(len(ql_a)):
      i0 = max(0, int(np.searchsorted(q_e1_hi, ql_a[b], side="right") - 1))
      i1 = min(M1, int(np.searchsorted(q_e1_lo, qh_a[b], side="left")))
      if i1 > i0:
        tau_lo_b[i0:i1] = np.minimum(tau_lo_b[i0:i1], ab["tau"][0][b])
        tau_hi_b[i0:i1] = np.maximum(tau_hi_b[i0:i1], ab["tau"][1][b])
        phi_lo_b[i0:i1] = np.minimum(phi_lo_b[i0:i1], ab["phi"][0][b])
        phi_hi_b[i0:i1] = np.maximum(phi_hi_b[i0:i1], ab["phi"][1][b])
    ql_ac, qh_ac = ab["q_span_ctr"]; ej_ab_b = ab["eps_jac_bin"]
    for b in range(len(ql_ac)):
      i0 = max(0, int(np.searchsorted(q_e1_hi, ql_ac[b], side="right") - 1))
      i1 = min(M1, int(np.searchsorted(q_e1_lo, qh_ac[b], side="left")))
      if i1 > i0:
        eps_jac_bin[i0:i1] = np.maximum(eps_jac_bin[i0:i1], ej_ab_b[b])
  for name, is_R in [("N_R+", True), ("N_L+", False)]:
    m_s = (isR_d == is_R) & (np.abs(q_d - U_GAM) >= d_mid + 0.005)
    qs_k = q_d[m_s]; pl_k = phi_f0_d0[0][m_s]; ph_k = phi_f0_d0[1][m_s]
    tl_k = tau_d0_iv[0][m_s]; th_k = tau_d0_iv[1][m_s]
    ord_k = np.argsort(qs_k)
    qs_k, pl_k, ph_k, tl_k, th_k = qs_k[ord_k], pl_k[ord_k], ph_k[ord_k], tl_k[ord_k], th_k[ord_k]
    nks = len(qs_k) - 1
    Lp_seg = np.zeros(nks); Lt_seg = np.zeros(nks); ej_seg = np.zeros(nks)
    o = outer_res[name]; ql_o, qh_o = o["q_span_f"]
    for s in range(nks):
      ov_s = np.where((qh_o >= qs_k[s]) & (ql_o <= qs_k[s+1]))[0]
      if len(ov_s) > 0:
        Lp_seg[s] = float(o["L_phi"][ov_s].max())
        Lt_seg[s] = float(o["L_tau"][ov_s].max())
        ej_seg[s] = float(o["ej_q"][ov_s].max())
    ib_all = np.where((q_e1_lo[:-1] >= qs_k[0]) & (q_e1_hi[1:] <= qs_k[-1]) & has_L_bin)[0]
    for c0_ in range(0, len(ib_all), 500_000):
      ib = ib_all[c0_:c0_+500_000]
      qm_b = 0.5 * (q_e1_lo[ib] + q_e1_hi[ib + 1])
      kk = np.clip(np.searchsorted(qs_k, qm_b) - 1, 0, nks - 1)
      wholly = (q_e1_lo[ib] >= qs_k[kk]) & (q_e1_hi[ib + 1] <= qs_k[kk + 1]) & (Lp_seg[kk] > 0.0)
      ib = ib[wholly]; kk = kk[wholly]; qm_b = qm_b[wholly]
      if len(ib) == 0: continue
      use_r = (qs_k[kk + 1] - qm_b) < (qm_b - qs_k[kk])
      kn = np.where(use_r, kk + 1, kk)
      dist_q = rd_up(np.maximum(np.abs(q_e1_hi[ib + 1] - qs_k[kn]), np.abs(qs_k[kn] - q_e1_lo[ib])))
      ej_pad = rd_up(ej_seg[kk] / rd_dn(1.0 - np.minimum(ej_seg[kk], 0.5)))
      p_rad = rd_up(rd_up(Lp_seg[kk] * dist_q) + ej_pad)
      t_rad = rd_up(Lt_seg[kk] * dist_q)
      phi_lo_b[ib] = np.maximum(phi_lo_b[ib], rd_dn(pl_k[kn] - p_rad))
      phi_hi_b[ib] = np.minimum(phi_hi_b[ib], rd_up(ph_k[kn] + p_rad))
      tau_lo_b[ib] = np.maximum(tau_lo_b[ib], rd_dn(tl_k[kn] - t_rad))
      tau_hi_b[ib] = np.minimum(tau_hi_b[ib], rd_up(th_k[kn] + t_rad))
      assert np.all(phi_lo_b[ib] <= phi_hi_b[ib]) and np.all(tau_lo_b[ib] <= tau_hi_b[ib])
  del has_L_bin
  gr_mask = (~np.isfinite(tau_hi_b)) | ((q_e1_lo[:-1] <= q_gr_hi_ex) & (q_e1_hi[1:] >= q_gr_lo_ex))
  fine_gr_mask = gr_mask | (eps_val_bin == 0.0)
  isl_all = np.where((~fine_gr_mask) & (eps_der_rel_bin < 0.25) & (eps_jac_bin < 0.25) & (np.abs(ye1[1:] - ye1[:-1]) > 0.0))[0]
  for c0_ in range(0, len(isl_all), 250_000):
    isl = isl_all[c0_:c0_+250_000]
    dxi1_iv = (rd_dn(xi_e1[isl + 1] - xi_e1[isl]), rd_up(xi_e1[isl + 1] - xi_e1[isl]))
    dy_sl = (rd_dn(np.abs(ye1[isl + 1] - ye1[isl])), rd_up(np.abs(ye1[isl + 1] - ye1[isl])))
    sl_iv = iv_div(dy_sl, dxi1_iv)
    ed_sl = eps_der_rel_bin[isl]
    dfxi_sl = (rd_dn(sl_iv[0] / rd_up(1.0 + ed_sl)), rd_up(sl_iv[1] / rd_dn(1.0 - ed_sl)))
    y_lo_sl = np.maximum(0.0, rd_dn(np.minimum(ye1[isl], ye1[isl + 1]) - eps_val_bin[isl]))
    y_hi_sl = np.minimum(xi_tot_m, rd_up(np.maximum(ye1[isl], ye1[isl + 1]) + eps_val_bin[isl]))
    qf_lo_sl = psi_inv_fast(y_lo_sl)[0]; qf_hi_sl = psi_inv_fast(y_hi_sl)[1]
    w_in_sl = eval_w_iv((q_e1_lo[isl], q_e1_hi[isl + 1]))[0]
    w_out_sl = eval_w_iv((qf_lo_sl, qf_hi_sl))[0]
    df0_q_sl = iv_mul(iv_div(w_in_sl, w_out_sl), dfxi_sl)
    phi0_sl = iv_log_vec(df0_q_sl)
    ej_sl = eps_jac_bin[isl]
    ej_p_sl = rd_up(ej_sl / rd_dn(1.0 - ej_sl))
    phi_lo_b[isl] = np.maximum(phi_lo_b[isl], rd_dn(phi0_sl[0] - ej_p_sl))
    phi_hi_b[isl] = np.minimum(phi_hi_b[isl], rd_up(phi0_sl[1] + ej_p_sl))
    assert np.all(phi_lo_b[isl] <= phi_hi_b[isl])
  del ye1, isl_all
  tau_ab_on_gr = np.where(np.isfinite(tau_hi_b[gr_mask]), tau_hi_b[gr_mask], 0.0)
  phi_ab_on_gr = np.where(np.isfinite(phi_hi_b[gr_mask]), phi_hi_b[gr_mask], 0.0)
  dkt_max_all = float(iv_abs(dkt_s)[1].max()); kt_max_all = float(iv_abs(kt_s)[1].max())
  a_coh_lo = rd_dn(1.0 - rd_up(dkt_max_all * w1) - rd_up(kt_max_all * alpha_thin))
  a_coh_hi = rd_up(1.0 + rd_up(dkt_max_all * w1) + rd_up(kt_max_all * alpha_thin))
  log_coh_pad = iv_log_scalar((rd_dn(a_coh_hi / a_coh_lo), rd_up(a_coh_hi / a_coh_lo)))[1]
  tau_gr_lo = rd_dn(tau_in_min + T_min + tau_ex_min)
  phi_gr_lo = rd_dn(iv_log_scalar((df_gr_lo, df_gr_lo))[0] - log_coh_pad)
  C_phi_gr_coh = rd_up(C_phi_loc + log_coh_pad)
  log_inv_dbr = iv_log_scalar((rd_dn(1.0/d_br), rd_up(1.0/d_br)))[1]
  tau_gr_hi = rd_up(C_tau_loc + rd_up(A_tau_loc * log_inv_dbr))
  phi_gr_hi = rd_up(C_phi_gr_coh + rd_up(A_phi_loc * log_inv_dbr))
  tau_lo_b[gr_mask] = np.where(~np.isfinite(tau_lo_b[gr_mask]), tau_gr_lo, np.minimum(tau_lo_b[gr_mask], tau_gr_lo))
  phi_lo_b[gr_mask] = np.where(~np.isfinite(phi_lo_b[gr_mask]), phi_gr_lo, np.minimum(phi_lo_b[gr_mask], phi_gr_lo))
  tau_hi_b[gr_mask] = np.where(~np.isfinite(tau_hi_b[gr_mask]), tau_gr_hi, np.maximum(tau_hi_b[gr_mask], tau_gr_hi))
  phi_hi_b[gr_mask] = np.where(~np.isfinite(phi_hi_b[gr_mask]), phi_gr_hi, np.maximum(phi_hi_b[gr_mask], phi_gr_hi))
  print(f"    G_R bin count: {int(np.sum(gr_mask))} (fine_gr={int(np.sum(fine_gr_mask))}, q width = {float(np.sum((q_e1_hi[1:]-q_e1_lo[:-1])[gr_mask])):.6f})")
  # [7C] 100% Rigorous L1 Density Error e_L1 (with EXACT Bin-by-Bin Weighted-Variation Perturbation Lemma!)
  rho_xi_inf = rd_up(0.5 * C_BV_xi)
  def eval_best_df1():
    near_mono_m_ = (q_e1_lo[:-1] < q_near_R_hi) & (q_e1_hi[1:] > q_near_L_lo)
    hw_near_tot_ = rd_up(rd_up(outer_res["N_L+"]["hw_near_max"] + outer_res["N_R+"]["hw_near_max"]) + rd_up(2.0 * B_out * dxi1))
    dq_c1_ = np.abs(0.5 * (q_e1_lo[:-1] + q_e1_hi[1:]) - U_GAM)
    near_band_cuts_ = [0.0005, 0.005, 0.03]
    hw_band_hi_ = []; hw_band_side_ = []
    for dc_ in near_band_cuts_:
      h_c_ = 0.0; h_max_s_ = 0.0
      for nm_s_, is_R_s_ in (("N_R+", True), ("N_L+", False)):
        ab_s_ = stageAB_boxes[nm_s_]
        ql_s_, qh_s_ = ab_s_["q_span_ctr"]
        m_dc_ = (ql_s_ <= U_GAM + dc_ + 1e-4) if is_R_s_ else (qh_s_ >= U_GAM - dc_ - 1e-4)
        hs_v_ = float(ab_s_["hw_hi_bA"][m_dc_].max()) if np.any(m_dc_) else float(ab_s_["hw_hi_bA"][0])
        h_c_ = rd_up(h_c_ + hs_v_); h_max_s_ = max(h_max_s_, hs_v_)
      hw_band_hi_.append(rd_up(h_c_ + rd_up(2.0 * B_out * dxi1)))
      hw_band_side_.append(rd_up(h_max_s_ + rd_up(B_out * dxi1)))
    hw_band_hi_.append(hw_near_tot_)
    hw_band_side_.append(rd_up(max(outer_res["N_L+"]["hw_near_max"], outer_res["N_R+"]["hw_near_max"]) + rd_up(B_out * dxi1)))
    near_bands_ = []
    hw_bin_ub_ = np.full(M1, alpha_ly)
    prev_dc_ = 0.0
    for bi_k_, dc_ in enumerate(near_band_cuts_ + [1e9]):
      bm_ = near_mono_m_ & (dq_c1_ >= prev_dc_) & (dq_c1_ < dc_)
      near_bands_.append((bm_, hw_band_hi_[bi_k_]))
      hw_bin_ub_ = np.where(bm_, np.minimum(hw_bin_ub_, hw_band_side_[bi_k_]), hw_bin_ub_)
      prev_dc_ = dc_
    del dq_c1_
    hw_edge_ub_ = np.maximum(hw_bin_ub_[:-1], hw_bin_ub_[1:]); del hw_bin_ub_
    best_df1_ = 1e9; best_info_ = None
    for ev_cut_, ed_cut_ in ((5.0e-5, 0.08), (2.0e-4, 0.25), (1.0e-3, 0.60)):
      fgm_ = fine_gr_mask | (eps_val_bin > ev_cut_) | (eps_der_rel_bin > ed_cut_)
      if np.all(fgm_): continue
      jump_sum_ = 0.0
      for c0_ in range(0, M1 - 1, 500_000):
        c1_ = min(M1 - 1, c0_ + 500_000)
        f_sl_ = fgm_[c0_:c1_+1]
        r_sl_ = np.where(f_sl_, 0.0, v1[c0_:c1_+1] / dxi1)
        e_sl_ = np.where(f_sl_, 0.0, eps_val_bin[c0_:c1_+1])
        jump_sum_ = rd_up(jump_sum_ + float(np.dot(rd_up(np.maximum(e_sl_[:-1], e_sl_[1:]) * hw_edge_ub_[c0_:c1_]), np.abs(np.diff(r_sl_)))))
      jump_err_ = rd_up(jump_sum_ * rd_up(1.0 + 3.0 * gam_M1))
      out_m_ = (~fgm_) & (~near_mono_m_)
      dhw_out_err_ = rd_up(rd_up(B_out * float(np.dot(v1[out_m_], eps_val_bin[out_m_]))) +
                rd_up(3.0 * gam_M1 * B_out * (float(eps_val_bin[out_m_].max()) if np.any(out_m_) else 0.0)))
      del out_m_
      dhw_near_err_ = 0.0
      for bm_, hw_b_hi_ in near_bands_:
        m_bk_ = (~fgm_) & bm_
        if np.any(m_bk_):
          dhw_near_err_ = rd_up(dhw_near_err_ + rd_up(float(eps_val_bin[m_bk_].max()) * rd_up(rho1_max_val * hw_b_hi_)))
      ev_tot_err_ = rd_up(jump_err_ + rd_up(dhw_out_err_ + dhw_near_err_))
      nfgm_ = ~fgm_
      ed_m_ = rd_up(float(np.dot(v1[nfgm_], eps_der_rel_bin[nfgm_])) + rd_up(3.0 * gam_M1 * float(eps_der_rel_bin[nfgm_].max())))
      gfm_ = rd_up(2.0 * float(np.sum(v1[fgm_])) + rd_up(4.0 * gam_M1))
      df1_c_ = rd_up(rd_up(0.5 * dxi1 * var_L_rho1) + ev_tot_err_ + ed_m_ + gfm_ + res_v1_cert)
      if df1_c_ < best_df1_:
        best_df1_ = df1_c_; best_info_ = (ev_tot_err_, ed_m_, gfm_, int(np.sum(fgm_)))
    return best_df1_, best_info_
  delta_fine_1, (eps_val_max, eps_der_mean, gr_fine_mass, n_fgm) = eval_best_df1()
  del eps_val_bin, eps_der_rel_bin, fine_gr_mask
  assert float(stageAB_boxes["N_R+"]["q_span_ctr"][0].min()) <= q_gr_hi_ex
  assert float(stageAB_boxes["N_L+"]["q_span_ctr"][1].max()) >= q_gr_lo_ex
  strict_in_gr = (q_e1_lo[:-1] >= q_gr_lo_ex) & (q_e1_hi[1:] <= q_gr_hi_ex)
  assert np.all(eps_jac_bin[~strict_in_gr] > 0.0)
  pi_gr_iv = iv_sub(xi_gr_hi_iv, xi_gr_lo_iv)
  two_nu_gr = rd_up(C_BV_xi * float(pi_gr_iv[1][0]))
  ej_non_gr = np.minimum(2.0, np.where(strict_in_gr, 0.0, eps_jac_bin))
  k_gr_idx = np.where(gr_mask)[0]
  k_n0 = max(0, int(k_gr_idx[0]) - 50); k_n1 = min(M1, int(k_gr_idx[-1]) + 51)
  near_ej_mask = np.zeros(M1, dtype=bool); near_ej_mask[k_n0:k_n1] = True
  assert np.all(near_ej_mask[gr_mask])
  assert float(outer_res["N_R+"]["q_span_f"][0].min()) > float(q_e1_hi[k_n1])
  assert float(outer_res["N_L+"]["q_span_f"][1].max()) < float(q_e1_lo[k_n0])
  atom_v_l, atom_dx_l = [], []
  for nm_s, seg_a, seg_b in (("N_L+", float(xi_e1[k_n0]), float(xi_gr_lo_iv[0][0])),
                 ("N_R+", float(xi_gr_hi_iv[1][0]), float(xi_e1[k_n1]))):
    if seg_b <= seg_a: continue
    ql_ac, qh_ac = stageAB_boxes[nm_s]["q_span_ctr"]
    ej_ab = np.minimum(2.0, stageAB_boxes[nm_s]["eps_jac_bin"])
    xib_lo, xib_hi = psi.eval_iv((ql_ac, qh_ac))
    al = np.maximum(xib_lo, seg_a); ah = np.minimum(xib_hi, seg_b)
    kp = ah > al; al_k, ah_k, ej_k = al[kp], ah[kp], ej_ab[kp]
    pts = np.unique(np.concatenate([[seg_a, seg_b], al_k, ah_k]))
    for j_ in range(len(pts) - 1):
      cov = (al_k <= pts[j_]) & (ah_k >= pts[j_ + 1])
      assert np.any(cov), f"Uncovered near-Gamma atomic interval on {nm_s}"
      atom_v_l.append(float(ej_k[cov].max())); atom_dx_l.append(rd_up(pts[j_ + 1] - pts[j_]))
  atom_v = np.array(atom_v_l, dtype=np.float64); atom_dx = np.array(atom_dx_l, dtype=np.float64)
  dxi1_hi = float(rd_up(xi_e1[1:] - xi_e1[:-1]).max())
  del xi_e1, strict_in_gr, eps_jac_bin
  end_jump_gr = rd_up(rd_up(stageAB_boxes["N_R+"]["end_jump_fac"] + stageAB_boxes["N_L+"]["end_jump_fac"]) * rho_xi_inf)
  M_eh_all = max(ab_M_eh_max, out_M_eh_max)
  V_eh_all = rd_up(ab_V_eh_tot + out_V_eh_tot)
  img_err_2d = rd_up(rd_up(rd_up(M_eh_all + rd_up(0.5 * V_eh_all)) * C_BV_xi) + end_jump_gr)
  print(f"    [7C breakdown] eps_val={eps_val_max:.2e}, eps_der={eps_der_mean:.2e}, gr_fine={gr_fine_mass:.2e} ({n_fgm} bins), df1={delta_fine_1:.2e}, img_2d={img_err_2d:.2e}, 2*nu_GR={two_nu_gr:.2e}")
  best_eL1 = 1e9; best_cfg = None
  for M_jac in (4.0e-5, 6.0e-5, 9.0e-5, 1.5e-4, 2.5e-4, 4.0e-4, 8.0e-4, 1.5e-3):
    ej_clip = np.minimum(ej_non_gr, M_jac)
    ej_ex_far = rd_up(float(np.sum(rd_up(np.maximum(0.0, ej_non_gr[~near_ej_mask] - M_jac) * dxi1_hi))) * rd_up(1.0 + 2.0 * gam_M1))
    ej_ex_near = rd_up(float(np.sum(rd_up(np.maximum(0.0, atom_v - M_jac) * atom_dx))) * rd_up(1.0 + 2.0 * gam_M1))
    ej_ex_sum = rd_up(ej_ex_far + ej_ex_near)
    ej_ex = rd_up(rho_xi_inf * ej_ex_sum)
    eps_jac_mean = rd_up(float(np.dot(v1, ej_clip)) + rd_up(3.0 * gam_M1 * M_jac) + ej_ex)
    delta_2d_1 = rd_up(img_err_2d + eps_jac_mean + two_nu_gr)
    for n_c, cn, th_c in n_cands:
      if th_c >= 0.90: continue
      a_n = 1.0; sum_aj = 0.0
      for _ in range(n_c): sum_aj = rd_up(sum_aj + a_n); a_n = rd_up(a_n * alpha_ly)
      k0_fac = rd_up(rd_up(0.5 * dxi_c_max) + rd_up(0.5 * dxi_m_max * rd_up(alpha_ly * sum_aj)))
      a_pow = 1.0
      for k0_c in range(20, 140):
        if k0_c == 20:
          for _ in range(20): a_pow = rd_up(a_pow * alpha_ly)
        else:
          a_pow = rd_up(a_pow * alpha_ly)
        N_tot_c = k0_c + n_c
        denom_c = rd_dn(1.0 - th_c - rd_up(N_tot_c * rd_up(0.5 * M_jac)))
        if denom_c <= 0.05: continue
        tk0_c = rd_up(k0_fac * a_pow * rd_up(C_BV_xi + var_rho1))
        tf_c = rd_up(N_tot_c * delta_fine_1)
        t2d_c = rd_up(N_tot_c * delta_2d_1)
        e_c = rd_up(rd_up(tk0_c + tf_c + t2d_c) / denom_c)
        if e_c < best_eL1:
          best_eL1 = e_c; best_cfg = (n_c, k0_c, th_c, denom_c, tk0_c, tf_c, t2d_c, M_jac, eps_jac_mean, ej_ex)
  assert best_cfg is not None
  del ej_non_gr, near_ej_mask
  n_opt, k0_opt, th_opt, denom_L1, term_k0, term_fine, term_2d, M_jac_opt, ej_m_opt, ej_ex_opt = best_cfg
  e_L1 = best_eL1
  print(f"[7C] Rigorous L1 error (n={n_opt}, k0={k0_opt}, th={th_opt:.4f}, M_jac={M_jac_opt:.1e}, ej={ej_m_opt:.2e}/ex={ej_ex_opt:.2e}): term_k0={term_k0:.5f}, term_fine={term_fine:.5f}, term_2d={term_2d:.5f}, denom={denom_L1:.4f} -> e_L1 <= {e_L1:.5f}")
  # [8] Clipped-Excess Rigorous Integration -> Exact [lo, hi]
  lam0 = float((0.5 * (float(np.dot(v1, phi_lo_b)) + float(np.dot(v1, phi_hi_b)))) /
         (0.5 * (float(np.dot(v1, tau_lo_b)) + float(np.dot(v1, tau_hi_b)))))
  print(f"    [8 debug] lam0={lam0:.6f}, mean(phi_w)={float(np.dot(v1, phi_hi_b) - np.dot(v1, phi_lo_b)):.5f}, mean(tau_w)={float(np.dot(v1, tau_hi_b) - np.dot(v1, tau_lo_b)):.5f}")
  rho_q_inf = rd_up(rho_xi_inf * psi.w_max)
  dq_dut_gr_hi = rd_up(a_coh_hi / denom_kg_gr_leaf_lo)
  dq1_hi = rd_up(q_e1_hi[1:] - q_e1_lo[:-1])
  del q_e1_lo, q_e1_hi
  dq_gr_bins = dq1_hi[gr_mask]
  T_lo = -1e9; T_hi = 1e9
  for M_tau in (1.4, 1.6, 1.8, 2.25):
    tau_clip_lo = np.minimum(tau_lo_b, M_tau); tau_clip_hi = np.minimum(tau_hi_b, M_tau)
    tau_min_all = float(np.min(tau_clip_lo))
    half_osc_tau = rd_up(0.5 * rd_up(M_tau - tau_min_all))
    ex_tau_non_gr = rd_up(float(np.sum(rd_up(np.maximum(0.0, tau_hi_b[~gr_mask] - M_tau) * dq1_hi[~gr_mask]))) * rd_up(1.0 + 2.0 * gam_M1))
    ex_tau_gr_pad = rd_up(float(np.sum(rd_up(np.maximum(0.0, np.maximum(tau_ab_on_gr, tau_gr_hi) - M_tau) * dq_gr_bins))) * rd_up(1.0 + 2.0 * gam_M1))
    ex_tau_gr_an = rd_up(dq_dut_gr_hi * rd_up(2.0 * d_br * rd_up(max(0.0, rd_up(C_tau_loc - M_tau)) + rd_up(A_tau_loc * rd_up(1.0 + log_inv_dbr)))))
    ex_tau_hi = rd_up(rho_q_inf * rd_up(rd_up(ex_tau_non_gr + ex_tau_gr_pad) + ex_tau_gr_an))
    T_lo = max(T_lo, rd_dn(rd_dn(float(np.dot(v1, tau_clip_lo)) - rd_up(3.0 * gam_M1 * M_tau)) - rd_up(half_osc_tau * e_L1)))
    T_hi = min(T_hi, rd_up(rd_up(float(np.dot(v1, tau_clip_hi)) + rd_up(3.0 * gam_M1 * M_tau)) + rd_up(half_osc_tau * e_L1) + ex_tau_hi))
  del tau_clip_lo, tau_clip_hi
  assert T_lo > 0.5
  psi_lo_b = rd_dn(phi_lo_b - rd_up(lam0 * tau_hi_b))
  psi_hi_b = rd_up(phi_hi_b - rd_dn(lam0 * tau_lo_b))
  psi_gr_hi_val = rd_up(phi_gr_hi - rd_dn(lam0 * tau_gr_lo))
  psi_ab_on_gr = rd_up(phi_ab_on_gr - rd_dn(lam0 * tau_lo_b[gr_mask]))
  del phi_lo_b, phi_hi_b, tau_lo_b, tau_hi_b
  best_lo = -1e9; best_hi = 1e9; best_Mc_lo = None; best_Mc_hi = None
  for M_cut in (2.0, 2.25, 2.5, 5.0, 5.25, 5.5):
    pc_lo = np.minimum(psi_lo_b, M_cut); pc_hi = np.minimum(psi_hi_b, M_cut)
    pmin = float(np.min(pc_lo))
    h_osc = rd_up(0.5 * rd_up(M_cut - pmin))
    ex_non_gr = rd_up(float(np.sum(rd_up(np.maximum(0.0, psi_hi_b[~gr_mask] - M_cut) * dq1_hi[~gr_mask]))) * rd_up(1.0 + 2.0 * gam_M1))
    ex_gr_pad = rd_up(float(np.sum(rd_up(np.maximum(0.0, np.maximum(psi_ab_on_gr, psi_gr_hi_val) - M_cut) * dq_gr_bins))) * rd_up(1.0 + 2.0 * gam_M1))
    C_psi_gr = rd_up(C_phi_gr_coh - rd_dn(lam0 * tau_gr_lo))
    ex_gr_an = rd_up(dq_dut_gr_hi * rd_up(2.0 * d_br * rd_up(max(0.0, rd_up(C_psi_gr - M_cut)) + rd_up(A_phi_loc * rd_up(1.0 + log_inv_dbr)))))
    ex_hi = rd_up(rho_q_inf * rd_up(rd_up(ex_non_gr + ex_gr_pad) + ex_gr_an))
    dot_err = rd_up(3.0 * gam_M1 * max(abs(pmin), abs(M_cut)))
    N_lo = rd_dn(rd_dn(float(np.dot(v1, pc_lo)) - dot_err) - rd_up(h_osc * e_L1))
    N_hi = rd_up(rd_up(float(np.dot(v1, pc_hi)) + dot_err) + rd_up(h_osc * e_L1) + ex_hi)
    dlam_lo = rd_dn(N_lo / (T_lo if N_lo < 0.0 else T_hi))
    dlam_hi = rd_up(N_hi / (T_lo if N_hi > 0.0 else T_hi))
    l_lo = rd_dn(lam0 + dlam_lo); l_hi = rd_up(lam0 + dlam_hi)
    if l_lo > best_lo: best_lo = l_lo; best_Mc_lo = M_cut
    if l_hi < best_hi: best_hi = l_hi; best_Mc_hi = M_cut
  assert best_lo < best_hi
  l_lo, l_hi = best_lo, best_hi
  lo_int = math.floor(l_lo * 100_000); hi_int = math.ceil(l_hi * 100_000)
  lo_str = f"{lo_int // 100_000}.{lo_int % 100_000:05d}"
  hi_str = f"{hi_int // 100_000}.{hi_int % 100_000:05d}"
  assert Fraction(lo_str) <= Fraction(l_lo) and Fraction(hi_str) >= Fraction(l_hi)
  print(f"[8] Certified Lyapunov exponent (M_lo={best_Mc_lo}, M_hi={best_Mc_hi}, T in [{T_lo:.5f},{T_hi:.5f}]): [{lo_str}, {hi_str}] (width={float(Fraction(hi_str)-Fraction(lo_str)):.5f}, elapsed={time.time()-t_start:.2f}s)")
  print(json.dumps({"interval": [lo_str, hi_str]}))
if __name__ == "__main__":
  main()
