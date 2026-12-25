#!/usr/bin/env python3
"""Certified rigorous enclosure for the 3D cubic-lattice dimer constant l_3:
  l_3 = lim_{n -> inf} (1 / n^3) log M([0, n-1]^3)  (natural logarithm).

Method (100% self-contained, zero unverified floating-point claims):
  1. LOWER BOUND (Power Double-Rayleigh-Ritz + Symmetric Trace Monotonicity):
     On the (0, 0, 1) layer-to-layer symmetric nonnegative transfer matrix T_L of
     an even L x L torus, for any nonzero D_4-symmetric nonnegative D=2 2D PEPS
     tensor A >= 0 and symmetric nonnegative 1D MPS tensor B >= 0 (chi = 12):
       - By Perron-Frobenius on real symmetric T_L >= 0,
           lambda_max(T_L)^3 >= <psi_L | T_L^3 | psi_L> / <psi_L | psi_L>.
       - Numerator: <psi_L | T_L^3 | psi_L> = Tr((M_num^{(L)})^L) >= lambda_max(M_num^{(L)})^L
         for even L (real symmetric M_num^{(L)}), and 1D MPS Rayleigh-Ritz gives
           lambda_max(M_num^{(L)}) >= Tr(E_M^L) / Tr(E_chi^L).
         Because E_{T^3} is reflection-symmetric and B^s is symmetric, E_M is real
         symmetric, so Tr(E_M^L) >= lambda_max(E_M)^L >= (w^T E_M w / w^T w)^L for
         even L (certified in exact arbitrary-precision integer arithmetic), while
         Tr(E_chi^L) <= chi^2 * Lambda_chi^L via exact integer Collatz-Wielandt on E_chi >= 0.
       - Denominator: Because E_den = sum_s A^s (x) A^s >= 0 is D_4-symmetric,
         for even L >= W = 10, real symmetry + l_p norm monotonicity give
           Z_den(L, L)^{1/L} <= Z_den(L, W)^{1/W} = Z_den(W, L)^{1/W}
                             <= (4^W)^{1/W} * rho(M_den^{(W)})^{L/W},
         so limsup (1/L^2) log <psi_L | psi_L> <= (1/W) log rho(M_den^{(W)}).
         rho(M_den^{(10)}) <= Lambda_den is certified via explicit elementwise
         upward-rounded (np.nextafter(..., +inf)) Collatz-Wielandt on exact integer E_den.
       - Combining in exact fractions.Fraction logarithm enclosures (>30-digit
         Taylor remainder bound) gives l_3 >= 0.44960265+.

  2. UPPER BOUND ((1, 1, 1) Diagonal Transfer Matrix on 5 x 5 Torus + Csikvari 2-Lift):
     On the (1, 1, 1) diagonal layer lattice L = 5 Z u_1 + 5 Z u_2 (K = 25 sites,
     min L_1 norm = 10, |Aut| = 150), every finite 2m-layer quotient torus
     G(L, 2m) = Z^3 / (L + 2m e_1 Z) (m >= 2) is simple, 6-regular, and bipartite.
     Repeated 2-lifts + Csikvari's 2-lift inequality M(G_tilde) <= M(G)^2 give
     l_3 <= (1/25) log rho(T_25).
     T_25 decomposes into 13 popcount sector pairs p <-> 25 - p (p = 0..12):
       - Sectors p = 0..8 are certified in exact int64 via exact row sums (T_25 * 1).
       - Sectors p = 9..11 (exact int32) and p = 12 (exact int64) are certified via
         Collatz-Wielandt using a row-by-row popcount-block-diagonal MPO on orbits.
       - Combining in exact fractions.Fraction logarithm enclosures (>30-digit
         Taylor remainder bound) gives l_3 <= 0.45200961-.
"""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import base64
import gc
import json
import math
import time
import zlib
from fractions import Fraction

import numpy as np


# =============================================================================
# Exact rational logarithm enclosure (pure Python stdlib, >30-digit rigor)
# =============================================================================
def _atanh_interval(t, terms=35):
    """Return exact Fraction enclosure (lo, hi) of 2 * atanh(t) = log((1+t)/(1-t)) for |t| <= 1/3."""
    assert isinstance(t, Fraction) and abs(t) <= Fraction(1, 3)
    t2 = t * t
    p = t
    s = Fraction(0, 1)
    for n in range(terms):
        s += p / (2 * n + 1)
        p *= t2
    # Remainder <= 2 * |t|^(2*terms+1) / ((2*terms+1) * (1 - t^2))
    rem = 2 * abs(p) / ((2 * terms + 1) * (1 - t2))
    val = 2 * s
    return val - rem, val + rem


LN2_LO, LN2_HI = _atanh_interval(Fraction(1, 3), terms=40)


def exact_log_interval(x):
    """Return exact Fraction enclosure (lo, hi) of log(x) for any Fraction x > 0."""
    assert isinstance(x, Fraction) and x > 0
    k = x.numerator.bit_length() - x.denominator.bit_length()
    y = x / Fraction(1 << k, 1) if k >= 0 else x * Fraction(1 << (-k), 1)
    while y > Fraction(3, 2):
        y /= 2
        k += 1
    while y < Fraction(3, 4):
        y *= 2
        k -= 1
    t = (y - 1) / (y + 1)
    ylo, yhi = _atanh_interval(t, terms=30)
    if k >= 0:
        return k * LN2_LO + ylo, k * LN2_HI + yhi
    return k * LN2_HI + ylo, k * LN2_LO + yhi

# =============================================================================
# Embedded exact integer tensors for Lower Bound (D=2 D4-PEPS, k=3, chi=12 MPS)
# =============================================================================
CA_INT = [
    [0, 30, 9811, 10000, 2025, 1398],
    [6074, 5019, 1186, 91, 0, 0],
]

B_TRI_B85 = (
    r"c-oCv33L`k60Yu^o|%8<zmosRNq}fpf)bEh3=nPv!WBh*+#pDF0W}M*0R%w;Z-GEqL0m$VMDYL&7#3u~4N5>Z1VkPJuAp+g&0-"
    r"*&?;%3m>Yn-k{1Mch_x_nqb#-;sS4UT8Fndhx3IidYEOPnHugKJ-b-XX{;XDO83~YMNEcLc@ui<%Yj6q;!EXb#Y3P7NxK9H=wXCx"
    r"7nW2$)PxiVQZcQ>T$;}1&Ci>@;IMeI<6Cs6-"
    r"d@GyYGK?(=yBKIg(q7xIqFqSuM95qroOYe6AB>5>Y$c{(po+AklJOARYf>n+j@9@OKuDM#9n3||s_HwKPcJi4iZHNICN-"
    r"85TlBw{v)L<MN69qt_fG>_Zm^=b0-"
    r"Cbv0*T@E4gG|%ydd4HTmg(zQIW5ESy$P>CM(q7wfNe;B%1O{J3hUWSl41PJ3gFEq55Q@10Cq58v3Sb-"
    r"_);c&V_+$_&={+TcZvg`5V@X1YCD*#e-"
    r"<4rB>Em!3zc4`#rbFJje`DZ5p0<n{sK&lo~PoSfk><}0FJBO;SanzYAk$AJaU)IxL|L1WxE7K7<wxc9HqJ~5K7!8<gpL9uw$0;0g"
    r"4_&DqWlDVRHj%fs4u%BcKK{K!{UR2De?-y3-*6P^($;4HBaCLu{ApkNOA<haXu1yY0N!@r3sQehY2wOLW@V2yw>P-"
    r"+9^vIULV=+9+kJ1gfOunaJG~)@qYzvAJ9C5&tz>-"
    r"rA8zSNQbA`OabLH}MOiDU|adOpF7V4Ue%@X?v<~lUm&LGt??T5?}^vs|d1mJEXEv?ibt^Dm!DFz?Il4^vCn06}%43%_>)&|E%@~i"
    r"46cWHof;vcIQW1T5Wd-"
    r"*oDt@h<09dyy_XwChGfxUG#mig@M!Fc?N}^L4XPI)s5m%db#<tLZC6Oxldx$$bZ4p7Den+PX!Mrw8uTqqf#9Vmpcq6IAN=Ax{E+3"
    r"<e!AHZuph(oZsAP)WJ2Bkn7)14zZt_bSLKwxZ}}bJrv4i-Q?d-!5g?&4>VW9o!+HOqEZ~Em10+d??v8=yktg37b*-"
    r"JXg%da!ozZZMtWOiv4>#R4Z?A;a+MCz>-"
    r"TMo9_uFAv(<QZG!dW|y$a3Y!>|dD;I9*{M4izH$0H<>w56wAsq_<GO<U0zmZT)aZ*>;yhn%-"
    r"ClPKJax+zdfn%mLU3cfX(;<t;`E*x?&$$gLOQ>D_;NyUmlyXa|*nEkahung%eVvJ;xW3WZ$%>ZY9z_M=&{Myq}3O~pDK(wtrnggX"
    r"a+HJVCH><}6UV^W~e~H;)2xUne0uMPhM&q?u48UBNqgTRB!|zWquF9Eqe5zxb%aXSX5>e?_)C;~jbRcVC7V!ZnA`NRzKuQe?{f)<"
    r"wXQO&U9qF(%xQsfQwxd?iyV+AIsd>D)ngIzUNE4l>;zTz5;1b#{f*Dxf=E6yMMjuOS+0ek3z*Wl<r(=j_$?!4D>S0pr@ot@bjHAs"
    r"YavzJeG1BHo(BH8!d>s6&p<XN;d7(!n!}k#pDN3jhF=!^EXSk>$E^9_abgq;)9;4(Yem(Fn<(#bA+mWw5DQ~dbGvSS9MbOXNxTVo"
    r"c@c%px$?vl<d7EXR!qYHTg=e;?UQdY6L$d5$`jTC8=bLO9Qj*vXPO&0Pk(m5f&g9|mS^Q<`$#_07cn-"
    r"%i9EIw1BMuSX#**~}DAFSHbUPgYXSC2><K#O9F5-FiJ{(}%ai+q_gP%Ln5xD_Y*#nX2-"
    r"EsM3N1C(FUrt4(_=ZhKd%jZQ{g=rlHE8T5C9d8O)OFM}fKqxxSA83sfxOj@>w156q9OvRg(pZSu-"
    r"2*v8bP6qEQ%h;fojBoz)rYKYfKUODX6_F=jRv!Z%e3gbWs*MO34MiHf}g<L6#F{y-j$);F+-"
    r"7bIsgDR4`x<x8@EAQSd#=%8~h(gnYb#PlV?LoR@H>njB@L*)kEQS{r4MTJ<Y_q~VGyd|w}htI_IS?nuse?5T;OmZ~A@6zScE_(qw"
    r"zGv%2-"
    r"O{#TXYHgQQc}l;6%Jo4htKhs|qh?!lwFzBK@2*=}#JCa4Jg!&MDMaYnS>GI;M1<$WW58SC+FAh{^^gr;N~*^8<2O^8O<to|v6+Qt"
    r"3VelGhj~r2sZ}f9!Mr}i_VJHoO%3U7qOjh?seTfDn-F*}*j-iWT)rDFIyzBC3jIr+?;%I6doLM9{d@_xOzGs-"
    r"pbKqk<JTV1iZ}D+)M6tS3P=)$!$7As+d*PkBFBZkOYk`qus)6oSO<?QPQ9006-1A>A^Yxf#!b`vxR=E}%l{2;7^eO@B%5pae(xT-"
    r"j-H8Gs|qB(^9s(-!x-nQkrJ*Ti_Z?D=@PGn$eCqx4~gJx%UeQS#JTWyxWs*kR38a<6<x_b#L-fk3`6nn0}Xt-5N8fFC~)7|-"
    r"62I!U_Ypqm}0>MRd}?kXClKk1|DUiGKK^lfeoH{N(B@tKdK_rR~Q0b0XT#8N)}BQK7<_JTM=Dlf2{^rK96GuEvG!9D%YP*>!rO@m"
    r"D}W|)U78yg6~brEphzAU+HV+6&#&#=4+xe{K>qC)Pvqi$(yWLxn@cFh%C_#U`;rxSVmrzAD<l0mUxf0d2{JUVH~2Nkv>Lof#@WtP"
    r"0dEBi^&U~jcPTg`hvKfXkZRTia4tO#>T}I$^GU)7Jdgqfzv`U3t{Wbh(^O_aZJF<?GhuNS4p2%V#gwITOQ$u*^+&-"
    r"qn)HBsNZYW<aMN%k(bFY<82{yHa5hbHjbOjyk`ChxhlO3&f_;rDTvb`6}5Q}`CL*<t4*HIMV;ya*<mTi?a1#deKJ-"
    r"=r##>8d`6ObZ?z-"
    r"2N@$!7rSw6xX$L%{u1BrVss{14ir0HbJWu{YuGd{CEnkhlC!keCMyw&1q@+r=Tl+`!SnP1FXw#Trc0}xu21|)k>b3_xzJ=}KFY*>"
    r"b9`e+(LNZHwrA?ThqhB(VxiaR<v>Qb9grT{kVMW&}J&6X}0~4ignMluoI!6Q=ww{Avr?x^ngZ0R-{q`ws-6-"
    r"?0vW0FL_Yl#4SWh6L>)0dT30O<<vWZ<rzLsvLqaHK7t(C3hCmfxy_v(k^hsjkw#{D%Zp&}=a85KxtsfwsMD|N54#SRs<(V|G(zr~"
    r"X=1H^rd!D{sc2K_nK5%)Vtt>}XA?IbJ0icxk@4<my`HPsfouY2C&XW>)5R853y+&Tj+oMlG@7fccT2?BTJ16=(!Jk3PDiKjV*23>"
    r"0^_APfm6&Ik!D<i1Q?3Hgu&^p+-"
    r"MMZd9JYS&9*;4LasZ?VvnuxB$ue?vUL%Nwu7}Q94MYISWwfu{=&q1DfY6qr4I$MskL!vv1=y)c8SFSookB0Rq7ZLrt9UF)HX+9kx"
    r"<Lnl!BtEPdgPkJBckyflV-d_(C$PbEmRf<dg^Ei?OPRdgi)RzGM*2+YQ>&633**+{ND0SwG(1FtN;5pAwh}L9x?r!BGXvm3St&=W"
    r"0lEwCR)fH4y6G9dmv;1|q3uVM8%mNIFgL?8D*iXJ1nZk=Ol8*n`XpJTAEIlFbj*-#s;ILAQUA-(5r&CgL^^hv+-"
    r"C%L%8qm?S);r~vUv_vu&(&`4JP{L=HyO{-o=~4ciK+Ot=4P^e;US-"
    r"9X!n!uW)m^GD=UO;x;5=r&Q+Ua66tJi^#(_wHr{x#Q7JXp&Qe0bzXNqPMMG2(jUn}%$MFoMAmL{civDG*I_PQ5jQYp9$k#9MmxVj"
    r"8-Bn|PSPyd0f~FTtLUk#ijQ=VwfUejj?6{5@2jm)On){w?4SPVGtp_OFo~>#2T<1<c1rY|ayEzlkvxr9Px*x<$=3Y{{VZ-"
    r"iz0fNsVJYIjK<S3jJ`YAXRXs)d5B*r@Sdp$XKXl~%l<QQ07mYX5V%S4VQR`x~svm7nb(C}qF5qlyc|JTTvmlfF4_a$l#s"
)


# =============================================================================
# PART 1: EXACT LOWER BOUND (D=2 NONNEG PEPS + T^3 + chi=12 MPS + W=10 RP)
# =============================================================================
def build_D4_basis_D2():
    seen = {}
    orbits = []
    for u in (0, 1):
        for d in (0, 1):
            for l in (0, 1):
                for r in (0, 1):
                    t = (u, d, l, r)
                    if t in seen:
                        continue
                    grp = set()
                    stack = [t]
                    while stack:
                        x = stack.pop()
                        if x in grp:
                            continue
                        grp.add(x)
                        uu, dd, ll, rr = x
                        stack.append((ll, rr, dd, uu))
                        stack.append((dd, uu, ll, rr))
                        stack.append((uu, dd, rr, ll))
                    oid = len(orbits)
                    orbits.append(sorted(grp))
                    for x in grp:
                        seen[x] = oid
    Phi = np.zeros((len(orbits), 2, 2, 2, 2), dtype=np.int64)
    for k, grp in enumerate(orbits):
        for (u, d, l, r) in grp:
            Phi[k, u, d, l, r] = 1
    return Phi


def decode_lb_tensors():
    Phi = build_D4_basis_D2()
    cA = np.array(CA_INT, dtype=np.int64)
    assert cA.shape == (2, 6) and np.all(cA >= 0)
    A = np.einsum("sk,kudlr->sudlr", cA, Phi).astype(np.int64)
    # Verify exact D4 invariance of A
    assert np.array_equal(A, A.transpose(0, 2, 1, 3, 4)), "A not vert-sym"
    assert np.array_equal(A, A.transpose(0, 1, 2, 4, 3)), "A not horiz-sym"
    assert np.array_equal(A, A.transpose(0, 3, 4, 2, 1)), "A not rot90-sym"

    raw = zlib.decompress(base64.b85decode(B_TRI_B85.encode("ascii")))
    B_tri = np.frombuffer(raw, dtype="<i2").reshape(32, 78).astype(np.int64)
    assert np.all(B_tri >= 0)
    chi = 12
    iu, ju = np.triu_indices(chi)
    B = np.zeros((32, chi, chi), dtype=np.int64)
    B[:, iu, ju] = B_tri
    B[:, ju, iu] = B_tri
    assert np.array_equal(B, B.transpose(0, 2, 1)), "B not symmetric"
    return A, B


def build_E_den_and_T3_exact(A):
    E_den = np.einsum("sudlr,sUDLR->uUdDlLrR", A, A).reshape(4, 4, 4, 4)
    assert np.all(E_den >= 0)
    assert np.array_equal(E_den, E_den.transpose(1, 0, 2, 3))
    assert np.array_equal(E_den, E_den.transpose(0, 1, 3, 2))
    assert np.array_equal(E_den, E_den.transpose(2, 3, 1, 0))

    W_pepo = np.zeros((2, 2, 2, 2, 2, 2), dtype=np.int64)
    W_pepo[1, 0, 0, 0, 0, 0] = 1
    W_pepo[0, 1, 0, 0, 0, 0] = 1
    W_pepo[0, 0, 1, 0, 0, 0] = 1
    W_pepo[0, 0, 0, 1, 0, 0] = 1
    W_pepo[0, 0, 0, 0, 1, 0] = 1
    W_pepo[0, 0, 0, 0, 0, 1] = 1

    AW = np.einsum("sudlr,sMUDLR->MUuDdLlRr", A, W_pepo).reshape(2, 4, 4, 4, 4)
    assert np.all(AW >= 0) and int(AW.max()) <= 10000

    E_t = np.zeros((2, 4, 4, 2, 4, 4, 2, 4, 4, 2, 4, 4), dtype=np.int64)
    A10 = np.einsum("udlr,UDLR->uUdDlLrR", AW[1], AW[0])
    A01 = np.einsum("udlr,UDLR->uUdDlLrR", AW[0], AW[1])
    A00 = np.einsum("udlr,UDLR->uUdDlLrR", AW[0], AW[0])
    E_t[0, :, :, 0, :, :, 0, :, :, 0, :, :] += A10 + A01
    E_t[1, :, :, 0, :, :, 0, :, :, 0, :, :] += A00
    E_t[0, :, :, 1, :, :, 0, :, :, 0, :, :] += A00
    E_t[0, :, :, 0, :, :, 1, :, :, 0, :, :] += A00
    E_t[0, :, :, 0, :, :, 0, :, :, 1, :, :] += A00
    E_T3 = E_t.reshape(32, 32, 32, 32)
    assert np.all(E_T3 >= 0)
    assert np.array_equal(E_T3, E_T3.transpose(1, 0, 2, 3)), "E_T3 not u<->d sym"
    assert np.array_equal(E_T3, E_T3.transpose(0, 1, 3, 2)), "E_T3 not l<->r sym"
    return E_den, E_T3


def exact_split_matmul(A_int, B_int, shift=15):
    """Exact matrix product A_int @ B_int of nonnegative int64 matrices via 2-limb split.
    Returns exact dtype=object Python int matrix; asserts every int64 intermediate < 2^60."""
    mask = (1 << shift) - 1
    A_lo = A_int & mask
    A_hi = A_int >> shift
    B_lo = B_int & mask
    B_hi = B_int >> shift
    LIM = 1 << 60
    P00 = A_lo @ B_lo
    P01 = A_lo @ B_hi
    P10 = A_hi @ B_lo
    P11 = A_hi @ B_hi
    assert int(P00.max()) < LIM and int(P01.max()) < LIM
    assert int(P10.max()) < LIM and int(P11.max()) < LIM
    s1 = 1 << shift
    s2 = 1 << (2 * shift)
    return P00.astype(object) + (P01.astype(object) + P10.astype(object)) * s1 + P11.astype(object) * s2


def certify_E_chi_ub(B):
    """Exact arbitrary-precision Collatz-Wielandt UB on rho(E_chi) for B >= 0 (chi = 12)."""
    chi = B.shape[1]
    B_obj = B.astype(object)
    E_chi_obj = np.einsum("sab,sAB->aAbB", B_obj, B_obj).reshape(chi * chi, chi * chi)
    E_chi_f = E_chi_obj.astype(np.float64)
    v = np.ones(chi * chi, dtype=np.float64)
    for _ in range(200):
        v = E_chi_f @ v
        v /= np.linalg.norm(v)
    v_int = np.maximum(1, np.round(v * 1e9)).astype(np.int64)
    v_obj = v_int.astype(object)
    w_obj = E_chi_obj @ v_obj
    lam_chi = Fraction(0, 1)
    for wi, vi in zip(w_obj.tolist(), v_obj.tolist()):
        assert vi > 0 and wi >= 0
        r = Fraction(int(wi), int(vi))
        if r > lam_chi:
            lam_chi = r
    return lam_chi


def certify_E_M_lb(E_T3, B):
    """Exact arbitrary-precision Rayleigh-Ritz LB on lambda_max(E_M) for symmetric E_M."""
    d_phys, chi, _ = B.shape
    E_ul_dr_f = E_T3.transpose(0, 2, 1, 3).reshape(d_phys * d_phys, d_phys * d_phys).astype(np.float64)
    B_f = B.astype(np.float64)
    B_b2_ra2_f = B_f.transpose(2, 0, 1).reshape(chi, d_phys * chi)
    B_a1_lb1_f = B_f.transpose(1, 0, 2).reshape(chi, d_phys * chi)

    def apply_EM_f(x):
        T1 = (x.reshape(d_phys * chi, chi) @ B_b2_ra2_f).reshape(d_phys, chi, d_phys, chi)
        T2 = (E_ul_dr_f @ T1.transpose(0, 2, 1, 3).reshape(d_phys * d_phys, chi * chi)).reshape(
            d_phys, d_phys, chi, chi
        )
        Y = (
            (B_a1_lb1_f @ T2.transpose(1, 2, 0, 3).reshape(d_phys * chi, d_phys * chi))
            .reshape(chi, d_phys, chi)
            .transpose(1, 0, 2)
        )
        return Y.reshape(-1)

    v = np.ones(d_phys * chi * chi, dtype=np.float64)
    v /= np.linalg.norm(v)
    for _ in range(200):
        v = apply_EM_f(v)
        v /= np.linalg.norm(v)

    V2_int = np.maximum(0, np.round(v * 1e6)).astype(np.int64).reshape(d_phys, chi, chi)
    assert int(V2_int.max()) > 0

    # Step 1: exact int64 T1[d, b1, r, a2] = sum_{b2} V2[d, b1, b2] * B[r, a2, b2]
    B_b2_ra2 = B.transpose(2, 0, 1).reshape(chi, d_phys * chi)
    T1 = (V2_int.reshape(d_phys * chi, chi) @ B_b2_ra2).reshape(d_phys, chi, d_phys, chi)
    assert int(T1.max()) < (1 << 45)

    # Step 2: exact object T2[u, l, b1, a2] = E_ul_dr @ T1[d, r, b1, a2] via split-limb int64!
    E_ul_dr = E_T3.transpose(0, 2, 1, 3).reshape(d_phys * d_phys, d_phys * d_phys)
    T1_mat = T1.transpose(0, 2, 1, 3).reshape(d_phys * d_phys, chi * chi)
    # E_ul_dr <= 2e8 (28 bits -> shift=14), T1_mat <= 2e11 (38 bits -> shift=19)
    maskE = (1 << 14) - 1
    maskT = (1 << 19) - 1
    E0, E1 = E_ul_dr & maskE, E_ul_dr >> 14
    T0, T1h = T1_mat & maskT, T1_mat >> 19
    LIM = 1 << 60
    P00 = E0 @ T0
    P01 = E0 @ T1h
    P10 = E1 @ T0
    P11 = E1 @ T1h
    assert max(int(P00.max()), int(P01.max()), int(P10.max()), int(P11.max())) < LIM
    T2_obj = (
        P00.astype(object)
        + P01.astype(object) * (1 << 19)
        + P10.astype(object) * (1 << 14)
        + P11.astype(object) * (1 << 33)
    ).reshape(d_phys, d_phys, chi, chi)

    # Step 3: exact object Y[u, a1, a2] = sum_{l, b1} B[l, a1, b1] * T2[u, l, b1, a2]
    B_a1_lb1_obj = B.transpose(1, 0, 2).reshape(chi, d_phys * chi).astype(object)
    T2_lb1_ua2_obj = T2_obj.transpose(1, 2, 0, 3).reshape(d_phys * chi, d_phys * chi)
    Y_obj = (B_a1_lb1_obj @ T2_lb1_ua2_obj).reshape(chi, d_phys, chi).transpose(1, 0, 2)

    num = int(np.sum(V2_int.astype(object) * Y_obj))
    den = int(np.sum(V2_int.astype(object) * V2_int.astype(object)))
    assert num > 0 and den > 0
    return Fraction(num, den)


def certify_M_den_ub(E_den_int, W=10):
    """Certified Collatz-Wielandt UB on rho(M_den^{(W)}) using explicit elementwise
    np.nextafter(..., +inf) outward rounding on exact-integer E_den_int (<= 2e8 < 2^53)."""
    assert int(E_den_int.max()) < (1 << 52)
    E = E_den_int.astype(np.float64)
    # Confirm exact representation in float64
    assert np.array_equal(E.astype(np.int64), E_den_int)

    def apply_mpo_fast(v):
        w = np.zeros_like(v)
        for b0 in range(4):
            cur = np.tensordot(E[b0], v, axes=([2], [0]))
            cur = np.moveaxis(cur, 1, -1)
            for _ in range(1, W - 1):
                cur = np.tensordot(E, cur, axes=([0, 3], [0, 1]))
                cur = np.moveaxis(cur, 1, -1)
            cur = np.tensordot(E[:, b0, :, :], cur, axes=([0, 2], [0, 1]))
            cur = np.moveaxis(cur, 0, -1)
            w += cur
        return w

    v = np.ones((4,) * W, dtype=np.float64)
    v /= np.linalg.norm(v)
    for _ in range(55):
        w = apply_mpo_fast(v)
        v = w / float(np.linalg.norm(w))
    # Guarantee strictly positive vector u
    u = np.maximum(v, 1e-12)
    assert np.all(u > 0.0) and np.all(np.isfinite(u))

    # Explicit outward-rounded verification pass (ZERO BLAS trust: every mul & add stepped up via nextafter!)
    def add_up(a, b):
        return np.nextafter(a + b, np.inf)

    def mul_up(a, b):
        return np.nextafter(a * b, np.inf)

    w_hi = np.zeros((4,) * W, dtype=np.float64)
    for b0 in range(4):
        # Site 0: E[b0, b1, l0, r0] * u[r0, r1..r_{W-1}] -> cur[b1, r1..r_{W-1}, l0]
        cur = np.zeros((4,) + (4,) * (W - 1) + (4,), dtype=np.float64)
        for b1 in range(4):
            for l0 in range(4):
                acc = np.zeros((4,) * (W - 1), dtype=np.float64)
                for r0 in range(4):
                    c = float(E[b0, b1, l0, r0])
                    if c != 0.0:
                        acc = add_up(acc, mul_up(c, u[r0]))
                cur[b1, ..., l0] = acc
        # Sites 1..W-2
        for _ in range(1, W - 1):
            # cur has shape (b_in=4, r_cur=4, rest=4^(W-2), l_done...) -> flatten rest+l_done as trailing!
            cur_f = cur.reshape(4, 4, -1)
            nxt = np.zeros((4, cur_f.shape[2], 4), dtype=np.float64)
            for b_out in range(4):
                for l_k in range(4):
                    acc = np.zeros(cur_f.shape[2], dtype=np.float64)
                    for b_in in range(4):
                        for r_k in range(4):
                            c = float(E[b_in, b_out, l_k, r_k])
                            if c != 0.0:
                                acc = add_up(acc, mul_up(c, cur_f[b_in, r_k]))
                    nxt[b_out, :, l_k] = acc
            cur = nxt.reshape((4,) + (4,) * W)
        # Site W-1: E[b_in, b0, l_{W-1}, r_{W-1}] * cur[b_in, r_{W-1}, l0..l_{W-2}] -> out[l0..l_{W-2}, l_{W-1}]
        cur_f = cur.reshape(4, 4, -1)
        branch = np.zeros((cur_f.shape[2], 4), dtype=np.float64)
        for l_last in range(4):
            acc = np.zeros(cur_f.shape[2], dtype=np.float64)
            for b_in in range(4):
                for r_last in range(4):
                    c = float(E[b_in, b0, l_last, r_last])
                    if c != 0.0:
                        acc = add_up(acc, mul_up(c, cur_f[b_in, r_last]))
            branch[:, l_last] = acc
        w_hi = add_up(w_hi, branch.reshape((4,) * W))

    assert np.all(np.isfinite(w_hi)) and np.all(w_hi > 0.0)
    ratio_hi = np.nextafter(w_hi / u, np.inf)
    lam_den_f = float(np.max(ratio_hi))
    assert np.isfinite(lam_den_f) and lam_den_f > 0.0
    return Fraction(lam_den_f)


def verify_lb_tensors_vs_bruteforce_2x2(A, E_den, E_T3):
    """Independent brute-force check on the 2x2 torus:
    Verifies exact integer equality <psi_2|psi_2> == Tr((M_den^{(2)})^2)
    and <psi_2|T_2^3|psi_2> == Tr((M_num^{(2)})^2) against direct 2D matching enumeration."""
    # Direct 2x2 torus wavefunction psi[mask] (4 sites: (0,0)=0, (0,1)=1, (1,0)=2, (1,1)=3)
    # Note: on L=2 torus, horizontal edges wrap both ways (2 parallel edges between (0,0) and (0,1), etc.),
    # matching the periodic contraction of 2x2 MPO tensors!
    psi = np.zeros(16, dtype=object)
    for mask in range(16):
        s0, s1, s2, s3 = (mask >> 0) & 1, (mask >> 1) & 1, (mask >> 2) & 1, (mask >> 3) & 1
        acc = 0
        for h01a in (0, 1):
            for h01b in (0, 1):
                for h23a in (0, 1):
                    for h23b in (0, 1):
                        for v02a in (0, 1):
                            for v02b in (0, 1):
                                for v13a in (0, 1):
                                    for v13b in (0, 1):
                                        acc += (
                                            int(A[s0, v02b, v02a, h01b, h01a])
                                            * int(A[s1, v13b, v13a, h01a, h01b])
                                            * int(A[s2, v02a, v02b, h23b, h23a])
                                            * int(A[s3, v13a, v13b, h23a, h23b])
                                        )
        psi[mask] = acc
    # Direct 2x2 dimer transfer matrix T2[s, s'] counting matchings on the 8 torus edges of (Z/2Z)^2
    edges = [(0, 1), (0, 1), (2, 3), (2, 3), (0, 2), (0, 2), (1, 3), (1, 3)]
    T2 = np.zeros((16, 16), dtype=object)
    for s in range(16):
        for sp in range(16):
            if s & sp:
                continue
            rem = 15 ^ (s | sp)
            if bin(rem).count("1") % 2 != 0:
                continue
            # Count edge subsets matching exactly `rem`
            cnt = 0
            for emask in range(256):
                deg = [0, 0, 0, 0]
                ok = True
                for ei in range(8):
                    if (emask >> ei) & 1:
                        u, v = edges[ei]
                        deg[u] += 1
                        deg[v] += 1
                        if deg[u] > 1 or deg[v] > 1:
                            ok = False
                            break
                if ok and all(deg[u] == ((rem >> u) & 1) for u in range(4)):
                    cnt += 1
            T2[s, sp] = cnt

    den_bf = int(np.sum(psi * psi))
    T3_psi = T2 @ (T2 @ (T2 @ psi))
    num_bf = int(np.sum(psi * T3_psi))

    # Compare against Tr((M^{(2)})^2) built directly from E_den and E_T3
    def trace_2x2_mpo(E_int):
        d = E_int.shape[0]
        # M^{(2)}[(l0,l1), (r0,r1)] = sum_{b0, b1} E[b0, b1, l0, r0] * E[b1, b0, l1, r1]
        Eo = E_int.astype(object)
        # Tr((M^{(2)})^2) = sum_{b0,b1,c0,c1,l0,l1,r0,r1} E[b0,b1,l0,r0] E[b1,b0,l1,r1] E[c0,c1,r0,l0] E[c1,c0,r1,l1]
        # Factor by vertical transfer: K[l0, r0, l1, r1] = sum_{b0, b1} E[b0,b1,l0,r0] E[b1,b0,l1,r1]
        # Actually use matrix M2 of size d^2 x d^2 for d=4, and trace trick for d=32:
        # For d=32: let G[b0, b1, c0, c1] = sum_{l, r} E[b0, b1, l, r] * E[c0, c1, r, l]
        # Wait: Tr((M^{(2)})^2) = sum_{b0,b1,c0,c1} G[b0,b1,c0,c1] * G[b1,b0,c1,c0] !!
        # Check!!
        #   sum_{l0,r0} E[b0,b1,l0,r0] E[c0,c1,r0,l0] = G[b0,b1,c0,c1]
        #   sum_{l1,r1} E[b1,b0,l1,r1] E[c1,c0,r1,l1] = G[b1,b0,c1,c0]
        # Pure O(d^4) = 1M ops for d=32!
        E_b_lr = Eo.reshape(d * d, d * d)
        E_b_rl = Eo.transpose(0, 1, 3, 2).reshape(d * d, d * d)
        G = (E_b_lr @ E_b_rl.T).reshape(d, d, d, d)
        return int(np.sum(G * G.transpose(1, 0, 3, 2)))

    assert trace_2x2_mpo(E_den) == den_bf, "2x2 brute-force mismatch on E_den!"
    assert trace_2x2_mpo(E_T3) == num_bf, "2x2 brute-force mismatch on E_T3!"


def certify_lower_bound():
    t0 = time.time()
    A, B = decode_lb_tensors()
    E_den, E_T3 = build_E_den_and_T3_exact(A)
    verify_lb_tensors_vs_bruteforce_2x2(A, E_den, E_T3)
    lam_chi = certify_E_chi_ub(B)
    lam_M = certify_E_M_lb(E_T3, B)
    lam_den = certify_M_den_ub(E_den, W=10)

    M_lo, _ = exact_log_interval(lam_M)
    _, chi_hi = exact_log_interval(lam_chi)
    _, den_hi = exact_log_interval(lam_den)
    lb_exact = (M_lo - chi_hi - den_hi / 10) / 3
    print(f"[LB] D=2 NONNEG PEPS T^3 chi=12 W=10 certified in {time.time() - t0:.2f}s: lb >= {float(lb_exact):.12f}")
    return lb_exact


# =============================================================================
# PART 2: EXACT UPPER BOUND ((1, 1, 1) 5x5 TORUS K=25, ALL 13 SECTORS, INT64)
# =============================================================================
POP5 = np.array([bin(x).count("1") for x in range(32)], dtype=np.int32)
POP15 = np.array([bin(x).count("1") for x in range(32768)], dtype=np.int32)


def build_5x5_row_structures():
    # Verify min L_1 norm of L = 5 Z u1 + 5 Z u2 is 10 >= 4 (simple bipartite quotient!)
    min_l1 = 999
    for m1 in range(-3, 4):
        for m2 in range(-3, 4):
            if m1 == 0 and m2 == 0:
                continue
            p, q = 5 * m1, 5 * m2
            l1 = abs(p) + abs(q - p) + abs(q)
            if l1 < min_l1:
                min_l1 = l1
    assert min_l1 == 10

    R = np.zeros((32, 32, 32), dtype=np.int64)
    for b in range(32):
        verts = [i for i in range(5) if (b >> i) & 1]

        def dfs(k, out_m, dn_m):
            if k == len(verts):
                R[b, out_m, dn_m] += 1
                return
            i = verts[k]
            im1 = (i - 1) % 5
            if not ((out_m >> i) & 1):
                dfs(k + 1, out_m | (1 << i), dn_m)
            if not ((out_m >> im1) & 1):
                dfs(k + 1, out_m | (1 << im1), dn_m)
            if not ((dn_m >> im1) & 1):
                dfs(k + 1, out_m, dn_m | (1 << im1))

        dfs(0, 0, 0)

    M = np.zeros((32, 32, 32, 32), dtype=np.int64)
    for t in range(32):
        dn = t
        while True:
            out = t ^ dn
            M[:, dn, :, t] = R[:, out, :]
            if dn == 0:
                break
            dn = (dn - 1) & t
    M2 = M.reshape(1024, 1024)
    S_row = np.array([POP5[b] + POP5[dn] for b in range(32) for dn in range(32)], dtype=np.int32)
    S_col = np.array([POP5[di] + POP5[t] for di in range(32) for t in range(32)], dtype=np.int32)

    blocks_f, blocks_i = [], []
    for S in range(11):
        ri = np.where(S_row == S)[0]
        ci = np.where(S_col == S)[0]
        blk = M2[np.ix_(ri, ci)]
        blocks_f.append((S, ri, ci, blk.astype(np.float64)))
        blocks_i.append((S, ri, ci, blk.copy()))

    last_f, last_i = {}, {}
    for d0 in range(32):
        Md = M[:, d0, :, :].reshape(32, 1024)
        p0 = int(POP5[d0])
        bf, bi = [], []
        for pb in range(6):
            S = pb + p0
            if S > 10:
                continue
            ri = np.where(POP5 == pb)[0]
            ci = np.where(S_col == S)[0]
            blk = Md[np.ix_(ri, ci)]
            if np.any(blk):
                bf.append((S, ri, ci, blk.astype(np.float64)))
                bi.append((S, ri, ci, blk.copy()))
        last_f[d0] = bf
        last_i[d0] = bi

    # Build & verify 150-element automorphism group D_3 x Z_5 x Z_5
    nbrs = []
    for j in range(5):
        for i in range(5):
            nbrs.append({j * 5 + i, j * 5 + ((i - 1) % 5), ((j - 1) % 5) * 5 + ((i - 1) % 5)})
    d3 = [(1, 0, 0, 1), (0, -1, 1, -1), (-1, 1, -1, 0), (-1, 1, 0, 1), (1, 0, 1, -1), (0, -1, -1, 0)]
    perms = []
    for m00, m01, m10, m11 in d3:
        for tj in range(5):
            for ti in range(5):
                p = [0] * 25
                for j in range(5):
                    for i in range(5):
                        ni = (m00 * i + m01 * j + ti) % 5
                        nj = (m10 * i + m11 * j + tj) % 5
                        p[j * 5 + i] = nj * 5 + ni
                perms.append(p)
    # Verify each g in G is a bipartite automorphism of B_25: there exists a translation s_g
    # so h = tau_{s_g} o g satisfies {h[v] : v in nbrs[u]} == nbrs[g[u]] for all u in 0..24,
    # and h is also in G (hence T_25 preserves G-invariant vectors!).
    perm_set = {tuple(p) for p in perms}
    assert len(perm_set) == 150
    for p in perms:
        found = False
        for sj in range(5):
            for si in range(5):
                h = [0] * 25
                for u in range(25):
                    pu = p[u]
                    h[u] = (((pu // 5) + sj) % 5) * 5 + (((pu % 5) + si) % 5)
                if all({h[v] for v in nbrs[u]} == nbrs[p[u]] for u in range(25)):
                    assert tuple(h) in perm_set
                    found = True
                    break
            if found:
                break
        assert found, "perm is not a bipartite automorphism of B_25"
    return R, blocks_f, blocks_i, last_f, last_i, perms


def exact_row_sums_int64(R):
    """Exact int64 max_{bot: |bot|=q} (T_25 * 1)[bot] for all q = 0..25."""
    U = np.zeros((32, 32, 32), dtype=np.int64)
    for dn in range(32):
        comp = 31 ^ dn
        out = comp
        while True:
            U[:, dn, :] += R[:, out, :]
            if out == 0:
                break
            out = (out - 1) & comp

    canon_b4, seen = [], set()
    for b in range(32):
        if b in seen:
            continue
        canon_b4.append(b)
        for s in range(5):
            seen.add(((b << s) | (b >> (5 - s))) & 31)

    pop20 = np.array(
        [POP5[b0] + POP5[b1] + POP5[b2] + POP5[b3]
         for b0 in range(32) for b1 in range(32) for b2 in range(32) for b3 in range(32)],
        dtype=np.int32,
    ).reshape(32, 32, 32, 32)
    max_rs = np.zeros(26, dtype=np.int64)

    for b4 in canon_b4:
        p4 = int(POP5[b4])
        acc = np.zeros((32, 32, 32, 32), dtype=np.int64)
        d4_list = np.where(np.any(R[b4] > 0, axis=0))[0]
        for d4 in d4_list:
            c0 = U[b4, :, int(d4)]
            c1 = np.einsum("bdi,i->bd", U, c0)
            c2 = np.einsum("bdi,ai->abd", U, c1)
            c3 = np.einsum("cdi,abi->abcd", U, c2)
            c4 = np.einsum("ei,abci->abce", U[:, int(d4), :], c3)
            acc += c4
        assert int(acc.max()) < (1 << 50)
        for pr in range(21):
            q = p4 + pr
            if q <= 25:
                m = int(acc[pop20 == pr].max())
                if m > max_rs[q]:
                    max_rs[q] = m
    return max_rs


def build_orbits_and_comp_reps(p, perms):
    pop13 = np.array([bin(x).count("1") for x in range(1 << 13)], dtype=np.int32)
    pop12 = pop13[: 1 << 12]
    chunks = []
    for k_hi in range(max(0, p - 13), min(12, p) + 1):
        k_lo = p - k_hi
        hi_vals = np.where(pop12 == k_hi)[0].astype(np.uint32) << 13
        lo_vals = np.where(pop13 == k_lo)[0].astype(np.uint32)
        chunks.append((hi_vals[:, None] | lo_vals[None, :]).reshape(-1))
    states = np.concatenate(chunks)
    lo = states & np.uint32(0x1FFF)
    hi = states >> np.uint32(13)

    b_lo = np.arange(1 << 13, dtype=np.uint32)
    b_hi = np.arange(1 << 12, dtype=np.uint32)
    canon = states.copy()
    luts = []
    for perm in perms:
        lut_lo = np.zeros(1 << 13, dtype=np.uint32)
        for u in range(13):
            lut_lo[((b_lo >> u) & 1) == 1] |= np.uint32(1 << perm[u])
        lut_hi = np.zeros(1 << 12, dtype=np.uint32)
        for u in range(12):
            lut_hi[((b_hi >> u) & 1) == 1] |= np.uint32(1 << perm[13 + u])
        np.minimum(canon, lut_lo[lo] | lut_hi[hi], out=canon)
        luts.append((lut_lo, lut_hi))

    reps, inv = np.unique(canon, return_inverse=True)
    full = np.uint32((1 << 25) - 1)
    comp_rep = full ^ reps
    clo = comp_rep & np.uint32(0x1FFF)
    chi = comp_rep >> np.uint32(13)
    rep_q = comp_rep.copy()
    for lut_lo, lut_hi in luts:
        np.minimum(rep_q, lut_lo[clo] | lut_hi[chi], out=rep_q)
    return states, reps, inv, rep_q


def apply_T25_sector(v_orb, q, bot_reps, st_p, inv_p, R, blocks, last_blks, use_comp_top, dtype, pop15_idx):
    V = np.zeros(1 << 25, dtype=dtype)
    if use_comp_top:
        full = np.uint32((1 << 25) - 1)
        V[full ^ st_p] = v_orb[inv_p]
    else:
        V[st_p] = v_orb[inv_p]
    V_raw = V.reshape(32, 32, 32, 32, 32)

    b4_arr = (bot_reps >> 20).astype(np.int32)
    b3_arr = ((bot_reps >> 15) & 31).astype(np.int32)
    b2_arr = ((bot_reps >> 10) & 31).astype(np.int32)
    b1_arr = ((bot_reps >> 5) & 31).astype(np.int32)
    b0_arr = (bot_reps & 31).astype(np.int32)

    w = np.zeros(len(bot_reps), dtype=dtype)
    cur = np.empty((1024, 32768), dtype=dtype)
    nxt = np.empty((1024, 32768), dtype=dtype)
    is_int = np.issubdtype(dtype, np.integer)
    LIM = (1 << 30) if dtype == np.int32 else (1 << 60)

    for b4 in np.unique(b4_arr):
        oids = np.where(b4_arr == b4)[0]
        d4_list = np.where(np.any(R[b4] > 0, axis=0))[0]
        res_acc = np.zeros((32, 32, 32, 32), dtype=dtype)
        for d4 in d4_list:
            p_rem = q - int(POP5[b4]) + int(POP5[d4])
            if p_rem < 0 or p_rem > 25:
                continue
            cur.fill(0)
            cur5 = cur.reshape(32, 32, 32, 32, 32)
            out4_list = np.where(R[b4, :, d4] > 0)[0]
            for out4 in out4_list:
                wt = int(R[b4, out4, d4])
                comp = 31 ^ int(out4)
                d0 = comp
                while True:
                    t4 = int(out4) | d0
                    sl = V_raw[t4].transpose(3, 2, 1, 0)
                    if wt == 1:
                        cur5[d0] += sl
                    else:
                        cur5[d0] += wt * sl
                    if d0 == 0:
                        break
                    d0 = (d0 - 1) & comp

            def step_M(src, dst):
                dst.fill(0)
                for S, ri, ci, blk in blocks:
                    pr = p_rem - S
                    if pr < 0 or pr > 15:
                        continue
                    cols = pop15_idx[pr]
                    if len(cols) == 0:
                        continue
                    dst[np.ix_(ri, cols)] = blk @ src[np.ix_(ci, cols)]
                if is_int:
                    assert int(dst.max()) < LIM and int(dst.min()) >= 0

            step_M(cur, nxt)
            np.copyto(cur.reshape(32, 32, 32, 32, 32), nxt.reshape(32, 32, 32, 32, 32).transpose(1, 2, 0, 3, 4))
            step_M(cur, nxt)
            np.copyto(cur.reshape(32, 32, 32, 32, 32), nxt.reshape(32, 32, 32, 32, 32).transpose(1, 3, 2, 0, 4))
            step_M(cur, nxt)
            np.copyto(cur.reshape(32, 32, 32, 32, 32), nxt.reshape(32, 32, 32, 32, 32).transpose(1, 4, 2, 3, 0))

            res = np.zeros((32, 32768), dtype=dtype)
            for S, ri, ci, blk in last_blks[int(d4)]:
                pr = p_rem - S
                if pr < 0 or pr > 15:
                    continue
                cols = pop15_idx[pr]
                if len(cols) == 0:
                    continue
                res[np.ix_(ri, cols)] = blk @ cur[np.ix_(ci, cols)]
            if is_int:
                assert int(res.max()) < LIM and int(res.min()) >= 0
            res_acc += res.reshape(32, 32, 32, 32)
        if is_int:
            assert int(res_acc.max()) < LIM
        w[oids] = res_acc[b3_arr[oids], b0_arr[oids], b1_arr[oids], b2_arr[oids]]
    del V, V_raw, cur, nxt
    return w


def certify_sector_exact_int(p, n_float_iters, R, blocks_f, blocks_i, last_f, last_i, perms, pop15_idx, max_rs):
    ts = time.time()
    q = 25 - p
    st_p, rep_p, inv_p, rep_q = build_orbits_and_comp_reps(p, perms)
    n_orb = len(rep_p)
    v = np.ones(n_orb, dtype=np.float64)
    for _ in range(n_float_iters):
        w1 = apply_T25_sector(v, p, rep_p, st_p, inv_p, R, blocks_f, last_f, False, np.float64, pop15_idx)
        w2 = apply_T25_sector(w1, q, rep_q, st_p, inv_p, R, blocks_f, last_f, True, np.float64, pop15_idx)
        v = w2 / float(w2.max())

    # Exact integer Collatz-Wielandt certification:
    #   M2 v_int = w1_int <= lam1 * u_int  and  M1 u_int = w2_int <= lam2 * v_int
    # => (M1 M2) v_int <= (lam1 * lam2) * v_int => rho(T|_{p<->q})^2 <= lam1 * lam2!
    # For p in {9, 10, 11}, scale = 1000 guarantees max(M v_int) <= max_rs[q] * 1000 < 8e8 < 2^30 (int32 overflow impossible!).
    if p == 12:
        idtype = np.int64
        scale = 1e8
        blks_use, last_use = blocks_i, last_i
    else:
        idtype = np.int32
        scale = 1000.0
        assert int(max_rs[p]) * 1000 < (1 << 30) and int(max_rs[q]) * 1000 < (1 << 30)
        blks_use = [(S, ri, ci, blk.astype(np.int32)) for S, ri, ci, blk in blocks_i]
        last_use = {d0: [(S, ri, ci, blk.astype(np.int32)) for S, ri, ci, blk in bl] for d0, bl in last_i.items()}

    v_int = np.maximum(1, np.round(v * scale)).astype(idtype)
    w1_int = apply_T25_sector(v_int, p, rep_p, st_p, inv_p, R, blks_use, last_use, False, idtype, pop15_idx)
    u_int = np.maximum(1, np.round(w1_int * (scale / float(w1_int.max())))).astype(idtype)
    w2_int = apply_T25_sector(u_int, q, rep_q, st_p, inv_p, R, blks_use, last_use, True, idtype, pop15_idx)

    # Exact rational maxima verified across ALL orbits in exact Python int
    r1_f = w1_int.astype(np.float64) / u_int.astype(np.float64)
    top1 = np.argsort(r1_f)[-16:]
    lam1 = max(Fraction(int(w1_int[i]), int(u_int[i])) for i in top1)
    num1, den1 = lam1.numerator, lam1.denominator
    for i in range(n_orb):
        if int(w1_int[i]) * den1 > num1 * int(u_int[i]):
            lam1 = Fraction(int(w1_int[i]), int(u_int[i]))
            num1, den1 = lam1.numerator, lam1.denominator

    r2_f = w2_int.astype(np.float64) / v_int.astype(np.float64)
    top2 = np.argsort(r2_f)[-16:]
    lam2 = max(Fraction(int(w2_int[i]), int(v_int[i])) for i in top2)
    num2, den2 = lam2.numerator, lam2.denominator
    for i in range(n_orb):
        if int(w2_int[i]) * den2 > num2 * int(v_int[i]):
            lam2 = Fraction(int(w2_int[i]), int(v_int[i]))
            num2, den2 = lam2.numerator, lam2.denominator

    lam_sq = lam1 * lam2
    ub_p = math.log(float(lam_sq)) / 50.0
    print(f"[UB] sector p={p:2d}<->{q:2d} (orbs={n_orb:5d}, {idtype.__name__}): l3_UB <= {ub_p:.10f} ({time.time() - ts:.2f}s)")
    return lam_sq


def verify_T25_mpo_vs_bruteforce(R, blocks_i, last_i, perms, pop15_idx):
    """Independent brute-force check on K=25 (5,0,5) sector p=2:
    Verifies exact integer equality of apply_T25_sector against direct matching DFS."""
    nbrs = []
    for j in range(5):
        for i in range(5):
            nbrs.append((j * 5 + i, j * 5 + ((i - 1) % 5), ((j - 1) % 5) * 5 + ((i - 1) % 5)))
    st2, rep2, inv2, _ = build_orbits_and_comp_reps(2, perms)
    v_orb = np.arange(1, len(rep2) + 1, dtype=np.int64)
    w_mpo = apply_T25_sector(v_orb, 2, rep2, st2, inv2, R, blocks_i, last_i, False, np.int64, pop15_idx)
    st_to_val = {int(s): int(v_orb[inv2[k]]) for k, s in enumerate(st2)}
    for oid, bot in enumerate(rep2):
        verts = [u for u in range(25) if (int(bot) >> u) & 1]
        acc = 0
        for nb0 in nbrs[verts[0]]:
            for nb1 in nbrs[verts[1]]:
                if nb1 != nb0:
                    acc += st_to_val[(1 << nb0) | (1 << nb1)]
        assert int(w_mpo[oid]) == acc, f"MPO vs DFS mismatch on p=2 oid={oid}"


def certify_upper_bound():
    t0 = time.time()
    R, blocks_f, blocks_i, last_f, last_i, perms = build_5x5_row_structures()
    pop15_idx = [np.where(POP15 == k)[0] for k in range(16)]
    verify_T25_mpo_vs_bruteforce(R, blocks_i, last_i, perms, pop15_idx)

    # Sectors p = 0..8 via exact int64 row sums (constant vector v = 1)
    max_rs = exact_row_sums_int64(R)
    lam_sq_by_p = {}
    for p in range(9):
        q = 25 - p
        lam_sq_by_p[p] = Fraction(int(max_rs[p]) * int(max_rs[q]), 1)
    ub_08 = max(math.log(float(lam_sq_by_p[p])) / 50.0 for p in range(9))
    print(f"[UB] sectors p=0..8 (exact int64 row sums): max l3_UB <= {ub_08:.10f} ({time.time() - t0:.2f}s)")

    # Sectors p = 9, 10, 11 (exact int32) and p = 12 (exact int64) Collatz-Wielandt
    for p, n_it in [(9, 0), (10, 1), (11, 1), (12, 6)]:
        lam_sq_by_p[p] = certify_sector_exact_int(p, n_it, R, blocks_f, blocks_i, last_f, last_i, perms, pop15_idx, max_rs)
        gc.collect()

    # Confirm middle sector p=12 dominates ALL other sectors p=0..11 in exact Fraction arithmetic!
    lam_sq_max = lam_sq_by_p[12]
    for p in range(12):
        assert lam_sq_by_p[p] <= lam_sq_max, f"sector p={p} exceeded p=12!"

    _, sq_hi = exact_log_interval(lam_sq_max)
    ub_exact = sq_hi / 50
    print(f"[UB] K=25 (5,0,5) all 13 sectors certified in {time.time() - t0:.2f}s: ub <= {float(ub_exact):.12f}")
    return ub_exact


def format_outward_decimal(val, places, round_up):
    assert isinstance(val, Fraction)
    ten = 10 ** places
    scaled = val * ten
    if round_up:
        n = (scaled.numerator + scaled.denominator - 1) // scaled.denominator
    else:
        n = scaled.numerator // scaled.denominator
    s = f"{n // ten}.{n % ten:0{places}d}"
    f = Fraction(s)
    if round_up:
        assert f >= val
    else:
        assert f <= val
    return s


def main():
    t_start = time.time()
    lb_exact = certify_lower_bound()
    gc.collect()
    ub_exact = certify_upper_bound()
    assert lb_exact < ub_exact
    lo_str = format_outward_decimal(lb_exact, 9, round_up=False)
    hi_str = format_outward_decimal(ub_exact, 9, round_up=True)
    assert Fraction(lo_str) < Fraction(hi_str)
    print(f"[DONE] Total elapsed: {time.time() - t_start:.2f}s, width = {float(Fraction(hi_str) - Fraction(lo_str)):.6e}")
    print(json.dumps({"interval": [lo_str, hi_str]}))


if __name__ == "__main__":
    main()
