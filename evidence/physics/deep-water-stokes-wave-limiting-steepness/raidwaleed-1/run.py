#!/usr/bin/env python3
"""Rigorous certified enclosure of the limiting deep-water Stokes wave steepness s_ext = H / lambda.

Proof architecture (100% self-contained, libm-free, outward-rounded):
  1. Limiting Nekrasov integral operator T(theta)(s) = (1/(3*pi)) int_0^pi K(s,t) (sin(theta(t))/I_theta(t)) dt
     with Kobayashi (2010) global uniqueness of the limiting wave in the positive cone.
  2. Exact dyadic rational conjugate-harmonic profile theta_0(t) = pi/6 - t/6 + sum Grant + sum Poles + sum Sines
     with exact Q-enforced slope cancellation theta_0'(0) = 0 (via exact Fraction for a_1) and IVT-certified
     Grant roots mu_1..mu_R in mpmath.iv.
  3. Near-crest analytic cap on (0, t_min]: exact interval generalized power series arithmetic in mpmath.iv
     up to degree A_cut, enclosing I_0(t_min), int_0^{t_min} ln(I_0(t)/t) dt, and the K-weighted residual.
  4. Main domain [t_min, pi]: Two-Ellipse Bootstrap Bernstein-Chebyshev verification in x = -ln(tan(t/4))
     (holomorphic on the uniform horizontal strip |Im x| < pi/2). Every Bernstein ellipse bound M_E is
     certified in mpmath.iv via elementary triangle & Law-of-Cosines identities; Chebyshev nodes are evaluated
     via exact B-bit integer ball arithmetic with rigorous outward-rounded error envelopes.
  5. Direct float64 libm-free contraction proof on theta_0 (Regimes 1 & 2, ||DT(theta)||_inf <= q_ball < 1)
     yielding ||theta* - theta_0||_inf <= r_star = delta / (1 - q_ball) by Banach's Fixed Point Theorem.
  6. Rigorous propagation into Formula B for s_ext in mpmath.iv and exact outward-rounded decimal output.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import math
import json
import zlib
import base64
import struct
from fractions import Fraction
import numpy as np
import mpmath as mp

# ============================================================================
# Certificate Parameters & Embedded Exact Dyadic Payload
# ============================================================================

A_MAX = 13.0
R_MU = 7
K_GRANT = 404
P_POLES = 1000
M_SIN = 460
B_CERT = 505
B_WORK = 585
DPS_WORK = 190
X_MAX = 36.0
D_OUT = 145
PANELS_SPEC = [(36.0, 34.6, 2.8, 3.05, 4.0, 345), (34.6, 33.2, 2.8, 3.05, 4.0, 345), (33.2, 31.8, 2.8, 3.05, 4.0, 345), (31.8, 30.4, 2.8, 3.05, 4.0, 345), (30.4, 29.0, 2.8, 3.05, 4.0, 345), (29.0, 27.6, 2.8, 3.05, 4.0, 345), (27.6, 26.2, 2.8, 3.05, 4.0, 345), (26.2, 24.8, 2.8, 3.05, 4.0, 345), (24.8, 23.4, 2.8, 3.05, 4.0, 345), (23.4, 22.0, 2.8, 3.05, 4.0, 345), (22.0, 20.6, 2.8, 3.05, 4.0, 345), (20.6, 19.2, 2.8, 3.05, 4.0, 345), (19.2, 17.8, 2.8, 3.05, 4.0, 345), (17.8, 16.4, 2.8, 3.05, 4.0, 345), (16.4, 15.0, 2.8, 3.05, 4.0, 345), (15.0, 13.6, 2.8, 3.05, 4.0, 345), (13.6, 12.2, 2.8, 3.05, 4.0, 345), (12.2, 10.8, 2.8, 3.05, 4.0, 345), (10.8, 9.4, 2.8, 3.05, 4.0, 345), (9.4, 8.0, 2.8, 3.05, 4.0, 345), (8.0, 7.285714, 3.3, 3.8, 5.0, 295), (7.285714, 6.571429, 3.3, 3.8, 5.0, 295), (6.571429, 5.857143, 3.3, 3.8, 5.0, 295), (5.857143, 5.142857, 3.3, 3.8, 5.0, 295), (5.142857, 4.428571, 3.3, 3.8, 5.0, 295), (4.428571, 3.714286, 3.3, 3.8, 5.0, 295), (3.714286, 3.0, 3.3, 3.8, 5.0, 295), (3.0, 2.5, 2.9, 3.3, 4.2, 330), (2.5, 2.0, 2.9, 3.3, 4.2, 330), (2.0, 1.5, 2.9, 3.3, 4.2, 330), (1.5, 1.25, 2.5, 2.8, 3.6, 385), (1.25, 1.0, 2.5, 2.8, 3.6, 385), (1.0, 0.75, 2.5, 2.8, 3.6, 385), (0.75, 0.5, 2.5, 2.8, 3.6, 385), (0.5, 0.25, 2.5, 2.8, 3.6, 385), (0.25, 0.0, 2.5, 2.8, 3.6, 385)]

CERT_B85 = ("""
c-jB~K>okKa_yd0kXR3SSie2y)V`T_nMN^>W>;a>Jbmv5TM3C^39VN2;GCQE-xn^t`ur!lv8s1$5k6dv7WpPuVU&bF1!y5~>|`oimxY#tFDn9XAMz$EjiiP0
<2gpdGrB$i+3791WDB)KdO|qI7`ZMQ_@%CPK%yYBQeo!PYb>I_E+7vI0><^O2RFU<Lw`FQpjv94-(QTE3dtZgF5}Dew2E`>G2>Z`o6L_!P?*=P@CDjqpUO8E
VFo~b%!Uv?q_q%nA>ehbUOM3w-hr2W?TMQ*bx_z6)kxW=+tl@ear^huIJH>x`HG4PAKozOpzdm>DE%|^4{butB;P*-R|7x5SEUQTc}uVj>^fE!lyVLYm4RMm
P79~a1-Lm7qjMfH`wLOX3-g%mPzW6NQC8rL@MYJ__=h%CVK=`Vd5eAwyEj9pGvQFY*YuS_N1*8$FVP-uHnS%BHNqpy5>*3qaXL*kjctZQyLljiRiwiaM01gK
7_?>`{U|<%qcG;WzzN{*qTV<P{`Xn2@f|SZeonh}(0oK*6Z+GY22s2CCZ)_{KPxKm?q6IS?b4_4JGX>+lc<f#O};i5x&eRE-3I&ULfc7dC-v??^0hF(>iAsL
CX)U&b&(BT$NT+)Wya9NoA0qF7|C!NVlSmmhjoEdX%<_@KE_Xlr0SMvr?L4;M{&2N9zzp<5|0|Ere-T%y)OfAibcnmkg*`bi8jYpP<F_!g=H^C!Bb0V+Vhvv
4p=}x1B}qM$`A)M)Li<ec<KYZkj0vUWA-2al|)+0gtvu<XKepqgk9Sqg8XM~GmGwnvvEZJ{L8l%;?HN)OXlvr25I<}=vXdU?Co_~Yss2!(x2KJ7|?W-X=!P#
3As)(JJ}_XRL9Ohf4LALw-?URRX0qEo6NMfp&AHv<XXQJdz<caQ<Y1GmTl)GtLT+j{8(}xPnQ>(Xjxn-#~0grErO`ja_51ZNu%UXet0&AG4Q#^q%F7Q>{`*q
q)k4>9}Y1pf&E5NP^HL6%9FztDo+cz<eK*6v#!Ta|H!Oc3M@T9Gj3#P2<yl=XEsO1M^JRyWJNE0c<xcIA-)04Ie?<~u2<}3GY}*k{Bfos3D_JfH2VDv)N6~X
NKlJKMhv_oIvay_ML5n{9KZWBTUVcQ1r9{dXpqe%zE;>Og0jVHz$Wszs`HS1`h_?6iVDSih*;BDONOOnV9V#*m&}ksdTpw`NgBpFwbin1P+%4-d^DEnQ=K_J
$^)mRW#ou%Wdp9z4D|6$OYCRIYk>im+1K9h9a?&R6qSMgRkle;KDPo}F~vV>ThtJ&+X3MKarkHX0Z6_9XJSq60VB)*R5nhEL{PUiwc=QS*nB-^p}K(6sPvh%
TD*#F1Nhw|<c<QguM<f3;#?$eu|Se3jL1l^JwF2gqE7j~uPj4Lh9)JyRY0RNk=_}@0{KW;v+paOZGbTsoE78%P%p3#$)aN~e`T2E8Fu*VDPjN49r;{<YrYHR
LB=9_g#OBX&uT@Fn?Q?ibR+D2#{$tmHX|htN1LX=jrzZlcLUfEp8~QV)_TFCWm#LyAPBFumT(rtzYp?c$O1>oaGvLq;GMX;lIW5smJ)+izNo_|(g~i6+q%40
aM}6=6tKcgYsC#@Nq~)q`9j!7p*W#qJE3fyz5)G4mq}~?ucjdtwJQa$LBY6ZUyQ(jM}E{yD(TZc%7TT&L3?}x+;hHeY6qg1M{NckO9xpEwDs562mho#;a?*$
H~b@%Mso9wG$|k-Bem<P&P4WiY7c!zzY)!Sj({}MeIm|3Hs}0Q%E;rUNXwse?N|X+ZQ?hkr+YnedvOG464uIo8Co_@@o?-Zo}9pA5~g$5e+ciYud<7r{l!6)
o)&fJL;@piVaJD>Mst?7)B|tbFSC)zz5|_!((|$~yoy!E{(d2>T8a#--#_Ipq<)s8k{cdKo*t*!c*yu+kn6iq<3qlzbGDAWG=r1YM29*d0;OxdY2>nPX!P6H
W^$4Qc#%k$-Lre3*Mui|+rJH_b88<e?%%MBNiv33f65anDQ_*e(Pu!;F*2gyoUc&$D%U-3AmqDZlSslNdMhKn^g6l*uZ45;IJ{A~Ky)Pd3DBGI%eJLnZ176|
sQ8N}Dck(^tH70>YdjrUl@eR0KE(Q%d;xP#2a{Xzr4DDtCmUCC0B0rOo~iPip-6AYKWlw0HxG_lyO5dnPxW$3iUIG9h<s4KIbbT{;V(7511iGW%VF#4$a?M&
ho&|%i$WR>hnHX<CRhxwbd0`<_6xpljwk7F#p|Azme66DbV&pvqC~?mWSPR`7$!dgn-y?{%%d;LU<9H&V>6iUUP!x%Xp+~H#&CVZC@1}_gjdYjUtb_3hp9N8
rd4+BCh6nRWC-aNr%r%JtZY3Y5c;zPQGxM4`d|^+Inl_}EYeQZcuWE*JVu_yZut>HV(U5hiMB9Nfu=wPd90GFj+r@;_Zo9i?syP*z7PDy?nG+D<WUjCxz&%o
6t~?CJHX9UC3i4>&=yLLJ1z%c!PyJ5*Tu}{HuDlWmH+5_z&8vL&x9guW3zg_1E+^z>zE~&)%U!!ZNG72(07QLOTttZQ|0j%=XWhzuv7PXlF&?J&Sydtq@Bh?
gj72TjSEl9eSO*~R=*7h8=Rdt9{O0vXfV>KP*C!<PG6vygu+6vn6?0&9GNll62r1`wl@$yDk66LYXjk>msgY=rxl5W$B>L0TRj2{w!$j~kdG3|+q@I9ePJ~|
Q>(7${$u`^@C5Tt!!xh{{c+_iVcZ8O8vF1SbTh|S8dt^~S@q^sOc*r21j<_8B@`OpHjRff9)#d(h~G=zJMRMKv{eeZ)%Up<4||+g#?@#5G969&%q6@IsY*qr
Q|BHc{g{}GjMqNy2)84!(4xvq406MYC<&y{8NfQ=J_@Y6(E8||42fdQH5n0@_3s6d8(hg_e}DB?vAjgs#sh5JV1aS@xjq3JtaA<kn#zQ^*Bc{=*uOJm9?8+e
sFbW)_hPfaYe(=IBKWfwpJ2zCgYHHXtTTH-rGPRai*!u)7vVokz6ByjVt>{w_l>RR!MtH=Fe0BEVT`$*XFufk#n~tqH#XO+SonL**#^e6ZdH3<TrMFaT$Y!*
yFCJ){z&0H2us;C-~j3-z3;_EXL4+x`QYoQyzW|p7UoW1FE0E~Fi#m<TiIF!y3a=dCErG0>AYP=HEd#y%VPLtmA-Wvd$GFz9hPE$WBU*LO&~se3N%&QFkIRf
IZbe-LTdQ-9I2C+EBDhvN7IWsF5hL;GVy*7c7o_hjMSOyJ^>`9Ur2YJ-Npo+pYlw07M)y#O~m;#Z7NN6JOmIZFkI5i$CfUYa&X{WU&!3&&uxjCGJVB=Jv}2F
SlRkMy-eF)BBgeLO6)_nhU8&oyx%`1V~u~L4M)E>_FIhKwetMASA+5Ahdv`MMnZLET3fF3?{$d?ikOv>Zr(iwyz_<+!2RR%>Xj4W7BeL(-z{1F>85n2L)5!!
v36or<eQ{d9jKE!i#VKTE)3b-W37)Gb4L-}Ex@wbz69i0YvCadPBd{Xo)KdEUkt2w^Q9GFoz*5E39k~lSVc=IfBb(SrgyAg0nFy5r@JGBuGyX0)3EVXOY#rA
)Pri_&G5;iO$NLJ{}I8^0+7}GCzIP<Du2p3)H-&)G(b_<rstJ1<nAQswPjvtSy_R0P83Sv<BE}$KLSok%ktIsF&%B(nAAZG4pLn2DCWz@fiYpDrQv4})oOIM
%7`?s$%lX0d}vj&+v8?opCMVX!A`nacSxJcJplu<<D-4;Rfe3SQ=LntCWLBiC!O0v09J#n8E!dGOJqs6QlfN-1prGyG3&=K$$sM-f$pt7An@M0I@LW~<xuMz
os+@vhO&A%eg1BgIhe*8u3XJT1hp`!e<qHW4hd`HJ9)Q6<Au|#kj?V#tJ`E><S-fZSpW^bz7qUgcfB+3J3*75x>9-0NxF%d#gzoPfaoF2MAnM3>$$8GcWyD-
nSRw%g5^%GFG|mFm(jh0>4nE?;qf)S3Vm$ROA`X|yK9U>A+cyx<&5PYM1bXm#h1Og40oN-1RWiR4>>K8betN~(G^#ucW$8Z8-g;~_X^*8@4pKG`}l~CBACKr
Z<fUryi0Vuc&Ij91e=>M>y&1?ylk0U1kx&w2Z1bw){<=?bgsMyJLHGz?(hQjc3B5ywmk*)AnxO3)1ieKe_2hQKw__2GW0l(qi}!t{@U(j1WRUAsC8n+T1Z2+
)P{DV?C0o5UV>Lu1C}$6sY1xU2g8XG0b@N_WA8z6@7%n7F_R$yS;~OH!bcquP`UHZO2+9KeG;@j+(|W657Ase&-!4nJ1RT5oij1Fii$q+%I%IiQo?Hvpg|6@
CmsR-i4dIti~EO|E#y0UC~nY>;>SINZU^+I^TnP}*s&iJlV6DY8m5{ZLLyXor9C5qHalwnNWvR|2aNJgt8l9uqoVUEg68<^CzgY3q#@=*=d|Mx55z%yRqCX!
XSxZkOFwOGO;;SHnx#!X0n)=OcT$p4enFt3GOG|&Kr5^B*d`oN+8h0!^*qWly~;VeNgaH$zp=4$LT{_6;pXe5Ib!ExGNoKA<W#*JX#6Nx#SG4IpgGoHf+H>8
vsAoKR?<&g+(zdrh}%X4f0updVVcg82?WvP=DP)Xt|?4~7IGel7-;^~z6M%qB$6e=xv&15NfuD8e7FPe)0Ylz*_g=;7wqyhpr(QnaxFZa*$mIN8?6vkH9@D=
uL|OZDDa69+%S|q8DJgad<r~~h8<aeLqnInlupq?r8Biw(}pE>iEdvN66IsoDoJz)Y<!iuAvUExD)liI)h4{tqKpdjjJ|uZI3kZ}RXeQQC_^u!*`Xo$H-g4m
237hZ>rv)b3TpX@gxI=dz}*vH1ORQN2Mx5y9X{>~u&tff_a#ZYy#hr@U}Iz*bRmK`){UJzCsrN5rJJ#YTRKmT5xUiI^h?G-j)bHs5XuIQ!MNrP7e2XBD1ZD+
1x%is9I-wD{=*QT7=h|1<Ruqa`s|_w%zDP11(bCrVtRFg9Rq0_+B+eP@~qrq%p_{Tl9gfGJEDiKhm+~e#MW)j$~-#!nkW(==2|(nEkB-?N`p%uFO$h111@dD
n~Oubz-}Q$j&`n&HzR=Nbda6pAa=k_N2yx{zYn7Kf*?M%4z2fRDpf!w?S1$7gQVJ&xQnL;`;h4KbD~qPVTN4~G*g>`H3Ge+T{UFvj5(}@pOBg4b2@2$R1zAL
J-kyb_`wsv@}vjg=9NGh%{%!Cwqz?rPM3OEla1eh#PwiJkh45c&sJQ>bf^nU%s%H9a;uZ($Sh#tr0hKsY+}JaQ*ybBY*k1x{hN!sALm+q5b*iDV<%A6XlA?Q
M^aN-ay(qqrn;<6t1=Jnh5a&MVRnE>1qApbz6NxIziQAmd~k;n=On1+0U76W3bTZSX!}t2XO~@n@3rEG=_x$5O^Kj<f(#OwZS)PRQp-Mr*?pyjV$Ha{0=G`3
hCC|iudTR@Z7Llh4%Ce*cAH!xSF&Ovw}LafoOXY!%vP3b43{H1?^$`;O5IIz$8QN*ro{>6YCi%JC~{eH7mvyg%X_Cb)aFmW0U$}$agOWyYT$|Fd<1=lC2uu4
DyQRCbwL!W3F)z7rNM_-xJ+Nw;a2G8Mm+;t5XHX|FtQ}(pSTRN%~}PA`}JkY;9Y>Ma&h2t-Vn6EkU@<H=--kul1)R2%kVsfmvD}yREdAA%h32esWLcKJ*up=
Fwl*ofO&UYVqozh$U>$7NB_^#1AvrrDiKD;FH{xwO-1Tf>p&K`!rQqqs^K&p`35t~q`nm}vt<a_@WxuxuSR|BO&XW-G1)~Q*W;SOcSoA(tg)&<5|!85(j}Mg
;opy+WI|xf|Fv5AkmmjE3L?HHy#Ys{Q!a9&VEW{kRn8Owtu?NcBZWXy1QBg%OKQBVPcIpXK2nf5sz!NnlFvxx5TkRfOEI_*xukxF2nxLuZ7U)-*4)9~ED3V@
+5Y9aqCwGLBlJbDIsRz|B@syILV?Hrjz>XWcbq+SOaJ9B4aa?szY~U%b#1_>Jg<sjJbiE60}yC;b<eO}3pf*+pdlzCksb!Q)->xBIcyBfW6Se%p-~A@o6{-s
YOI~OLL|?xIuw~Q-oFWhc>nR(3=HTSA})yhMQR6Ne^X_eY$fC13!iJAR#Sa$e^0H(aOE`V!F&5>efLhQ2_(KAB^7V3=?SJLRy_+N?#m6`BE&javpy>jg(u#r
X})s<HM2lm7TfKpWB|Lbx^Qf&lZK!q*gISHw$DJg>}p^T!DyLjFPK8U3Zg&kv)6}ck?vlR$Z!i{G1BmT9hK)-)FS*A!5g+2P8nh>B=pf_x!W_I>|<L-&hg9%
_L#f~h*rH-+r~Tsazejpln1{R{|hMR1z-wj*>G^N%-<JtG$8_qu*5K4TTj3SOgE6Z^twMZPa~G}Ll~>K?x4ye`K>8F^H0vNWpvZcv@=C2+Db6ZE$H~PInW<d
uX@wT-=jJ$rWrmXL8GBM|IB@87kXPWh<Mq{oi7Dq34#E#WYRr)--pqr-bb+pR=%h9v<`n2WNrkUtd_1lQ`AgZLyEBQuQFo)KhT8R>7$Qv^=rAiOF+?4@yT_(
dm}@7J_3lhKLk_qd>MssQr0Z#2FaYn*?%(axCAgpK@`aeqA?kRW$fx*@TchN)XL%q%EnRA6PM3^R|YZ~ZeUlvV#l(H%N^hjmpO#H=?@|-!9r}g33Jd)l%1kM
D|mN<gAB=1SO!Rp6JClO6v-FfiIi-H8|HJ=WUonHyuJrg@<eUG$0GvOhHP6p<kr4a&`y|b>bm0lq6FaosX&@czr8aI&OgO)8y^jwadl7?X&9uiTQ6|j>TjA4
yc}7^j;#!Cm@)lB2r(0*se~ayN&Z0}PazmfA9Zv(Qq1-*{S2Mwy`x8~EjJ^_)?2jW#=L4}p5{!TIz2IAW|b&v=$wRvnX`&n_}no}e#Js^@L%e#k+-cwp6wHv
<w1@sIL=CL6CPc0<1Y{|ukkG;)U#z<2cFJ61r)=a-NI}uX~fp^5x~^K$bdH`?EvoK@W0PhBWecF#M$B6_RoInQ+!}q!vH#P#ZY&g@<<fkgO=Q-zJGE0KdgKO
EivTwjnc^sYY|}fnC^EFom>1MIL1%=T%o!jtKTADWHWw1(26HF|2SG|PJ?246EUYR+JD!)3|a)wZ(BJhP<uZ~c#CZSK4oGA|4ay1G|eT+fzxgeT|PjjPdXAO
UOL+W!c+!CSn>PzFJ6r7zko#Xy$Ca)Dhr+pQGa}_dLscyp!#k@z93PCo%ktO1L3&Bfh`S=sagL8rdhd9bKc-FRQXQociyp#J!a9KbPYZN<(MY;9Tu717R1!~
(qk3%t`Tc|cr*SP0;gi47`lFlt_14x{YPJ*6Xk{1-&l7IV{p>7FI_urXEAA`m^|343_52%-<*yeVks`$2Nn1XMi@n%CYkN?lQ|6>_in@_Me^Wpy|;Ivuyb4k
D%s*^sD`83l><VOpVvOE1Ap@4RU_e?AV&T3eLclR&M4||PampOwHekr71nPLWs~ykHwuyK@s@EZGR=gymQtaZw%q*vPk*Z<xV-^1i5B?IruH9BpK!gmpjzQe
rwlE#V$uGHFtmgL;iZEo0}d{hNLWk^tghBM=f?nb4SyX9)w^|R3dSWpB|xSpq^j+!ioaoev19OgHFZI$s3S9z)60nsZL$tA>;Djs^vR8^N(g++5BV6m>jp|=
iJ(;4I2p<K@4g4r-zLxfTe5_>Q4I9{#zT}GJ@FcBew3DG{K{~1*rAJEz)yv|iYRt9PBBx19u&G?uqo*=r_QgmJ}Xl;yi4RLv{Lh?lOnw;q1c8dsvN_kv#_oM
{EiIW-)+EYge^1Yp<~}0`w3djxLGHXS=uz2jC_1$$jI{M<-G-yES=CQg=R`bvg}<H@%0$8OZ2r$ycy0uWE1!w=c~sH5ycJG4Qw3w<Gv1q(X^uNvYbhhTmP9Y
nd_H4C{)dbhT+D&AFHIm{B%r3SpFvrOnciF&M$jXx1)v;j=Vf(+w|{M*1i(To{whN^Ro9SRl|30Ccz+7KLO#v2mEY{FYM<TTe^X6l!xagIsQV0=D~QBEgQi>
hVQ$Z{B}oyfeySbqIrVgG{DpcI71%bN{-E^I8k)#JqGg5_KqH6f#5&De%sPN1J~aH$g_Y(v)>Y~l(y1IyBP=lQxPk?;6o}+a1nfe`E-FYW{$Rd`Aml0I8HtO
Db|S-&emFcl0>oU-s2-y&M?%+jj!Zj14SB}Rz=ebU)EY0#jIIZP63X!B|X-$>PDX8$HpkxagtjJJOMEChRSI-2>7}~kUNk~wjrw=Pg(&R?f)BNNFn8voTflc
nHBiE092cD4Uxa>1teG!$j0d~Ihcqk^1c?*eP09yX0`fbG4jyZ4=@#Ykit|f-g)+vO2{YR^I=9?oy&)<#pP!bS{<%}u?z)*g^Zh!!@HG!#yk6*yF06FNw2An
cjgO8wLVxn6e(C?!uGI~)@1i519JQe`@$k;2?(m&R?<?G2U)Y^w-U)K_)Kk8i7LfDy#(<R^1)8I$1yEu(_zLY_{<Hy{5?G3v`}*eLucU0!E1hpmG7zoxFx|i
Z?gymH~V6j*63%wAon@vo(a7jlM|0KXjRyd!B3;IlcZB&+1l_%iEXKfzPsmI`lxq+;X51^G7AGbOHtgQr*o1m(CY^;IDh#ic|v)tJp!o9VeU4i6UkomDQ>us
LIY2(TY3d6_NL&D75q3Y^B^X2L!#&Sj1$B|B{!(DWfmxWAaD`THqaX1sW!g|Uxj7t2S3u<Mz(UUAV`1=YOw@+3wuL<XVQLkBMbXDO!7ZyU)9&D={2goDY{FC
wfQx1?5xx(WJQ^5ztBAq7s$XfWt#tk92&)+E!M&gJOnd|9=8J}^KD>!os3gQ{PI3})!OS<mY;~o(EkSu6)~S&^AsYE%i5F|z70!aHQ2;u{>BNitQa^ZSAo*J
rTeRxfelwCz;z{bhHn`0+L`8>qMgfVv3Dq~j<zni3LQf=1$-{suEZt09l1c8rd!-hhrys<u55*HWqoaD?t;0<rx4xt5NKkI)ifPe>ajf+z7v>bVRnSUldj)X
ohGlRCR;C8JPDY2AI#qaIBY10GOr@g*+1SNl9F?G&}h)EW84kyN{fHBJy9)1tE+yu@73Fy<F2?gWeO^>u<W=f96s@Shmtk?kQ_)!ahDotQ?vylHJp(D#&!Xw
RLl%fdk{8mQ!WpWI^?n<DJ&J;iqt{7s2$11$flv^(i`6JJ^=^BZcaF5Y&AEao$IUI513N(+^q`-NB>6XS~ed%$Y@kt8rGgiHjW$|C_~*z*^o?9N0Jf7At|=I
p61j(12nL1?$G(3zWxnzUfQqanuA|lF_~_Q-mJVU!36TmoMFz2)mbb@$%v^@;<)F|w`xLhvbLmmdCAEN%m+L^t#J>!bQaW54T8H9VXovIc@z=77SN9^H<kf_
+l*DOP~8JB)A+$zxbg+*^Um-zB-8-gIzc9wjVi{y)Z$_euX;MtSMc*^8~MN4*A_j`lKVKy{3o(lR2L!EULxBCYmU~Og_H<Pt-s3$a;S|YP$Qh7l$zwfq`YB-
_r(2jja|c?GSL5d%7lZ&dVk2@%vw&CH#)8J3O2W`221*_Y^4@7%fO;lQG)y>DEEwN$*(wpNcFx587F~v7;G<T{Wi2BLpReGI7)(*!xB>t+^GWrLsTpr@!wGt
Jw=!wJK3ij9^fKPOHs#h9GVRWEWo;P7(62zDPa>XXL*oP$5mQde0S{*kR}1z_Nqz9(3-Iz!5!xY%*&Ze7m9GE7oBs&Au?cTy0rgFg;OJlnytKX$WpSm!>NTZ
-D`1_K-@-A6!k3;k>+5KSZOSKm}uR~Z|$Ag(zP=^&SBVyHT9J#pU*r`^f5Ai<ER}yPCweFV0w|66Tm4=tmAx{<&X~qh$wjO_F@L0?q+_usj4Okgr{j~GME#V
i7Zigx;!MdmnzXm|H-xb@H`Z=`5hQ9dg`C$CErXJOpGSR312NQg>36k*KkPph-P;flvvsqW~FRP6b#Sap%+HfHuD^MOeq40!rQ)qWu5V3q-&+OIZ7IR;WTic
9C*0~j3>A2!Qs&^WY(>5thOInUuW;YAM;pir93L0pEd>+<~c&35;{ntro1x6(-J!m$1D)_q)>%QQa_kO1jwUz98xU#oeZe7<gT28q~kvx!pKrGcwwWZ02mr`
KFhHwn-_3kr+>W?I@6dCmNrI?b}x7_x=AzotXyR6Zz!csiojyAuqeV{?2g1C=4R2wsIpKwr7Vu`5R2F@oB2HIUxQi?J_F1?OZxD;f<xp87FGWS&ay<3IMwkY
3=q@3{|~bd#LK5WnnfnDQ5Z$|IX;^De{;R%{#8Ga;3x!}O8}5O7DrAtWNVarNq1<IU_*)89*oXUce{#8$RD;Whi#rwZ3riDtG(#l+y<NGIS>uh9S4PD`6+V+
e1Dg>Jpt%7DItZ9|CBo*V<-_dcDNimf#U*H6emBHg0>je9L{ve+ErZQ|H-Wv?)!ZKd;DY8gIf>+m%vJ5h26Xgt+727{$FTP9y0G2=2CE5gV5?UKV!N$9m|gB
h#bBnKDjqBOSYbNklNEDIE$jib^&BcB9R;#jy-oirE#73hr{?$(yyo@Eok|v#m8W}jfy@(2%rdF!F_qdO)vk(YxYfl;Bu|WiV;NID0>!b#Y9*jmB2TLlq$Uf
yvFwUtFci83Vr9&eQ$Ru1{$&5^(GH4E{F*Ybn%qxJ1I){|H3LL_34V?v0VAZB$jx1e_oU)WPnWYJv`_5XJX)@SP)u2H?Lia`A$<b*&wL;7iSDLc_F-hhd<}B
If~q(9f5(rSvKqmO^jR{FSQz3s0I(`lT*7_*;P9U>u!A?+BfTG(gDeWd&ARf{mg&0w$uXMy|<tbW}vCw(#Z<b*1j)qBls!pj2&wim(8j{Z8*LO2fh+(vgJG-
4mn+{M`X_37;krOF@gfW#Br)1H16p(fvsOVp0C;(>*~_uJrcv$=wsX#VcE+v{vw>{1UnmA4oYEkaSsNK{Sf<Ct}1QMoHi@Lp+WT%28+RyB}nuj3ety{@hB|b
Rh0S03~X)6f)u3#+rlM}ZM^|Qf8UlmW%IcD?#pVP;{9_2c~8(i@WHQRp2d(@++6*Far+e{kmg`Mxjjg{={-#|J<N@B*4R~@-7u)V2|7KE+}HgZODu2I&TW*P
OAgw#W{TTWsS)uyll2;fNw_+_RaNU?06yn^<1(nUr$wFvg**vv7C|OQ6FjV%EMbhSfv;D;^qR>Qv53q?Y9#32)&{=vg^;~LU1xnc7N;crOo#VXDKUT7^&@MT
8}y%sIS9i#XeK`ax#<$(A#tyB*R<8*3O>`T@Td!t2_~{`^DM$vGkhO*F)u`vg4s#pUX}WW4b81KYW(5yT!_xq(n!+$h?qSKm4@ys7!&LHIK~+x0WpzIr7%3m
Z8z-IF6hgSlyu__^}5^+>90Y>!!-2_2?2R~iI0ejy@oN<4~U(ZJ^@y$60ak#o2C@N)={mD9pP37Kc{cLB;q%B+_!52lMamE`DTCKBh6TL{Dab{s13Gm+cLtq
Xyi5Olk+}20pcAOqP5-5kR^3K*xIiFS_jU$Tr^j<&?)5aW?-~P%{FPucL^aVxcylY<ZQ%RrNW$~=lMFO+I0oCJOw6;C4=xg#lpH?@Q>P#!KRXdW1=!uh`F`d
M5i+*o|7RF(Ujv;bmE%LhmJ&gyaXK__f>(bERX8eeZCk8c(Q#Vu3wTwI^J(G6CtYjkmcD0pE~$gyuMZpbgx?T4g$ZMy2TdspH^UoFVhl%C@uz$W8hIDKJ(-H
ya5C!8?BFFv7$dLY~*pcXo$=<_rRKsF>fNsokkqSX$0u<NG7Lwi{vdV)*F;-IirlVudRIaA~1@ZM7;}{jLZfg?WOq~+Xp(-t0IuILNPsxI~%+uV@l!@>$|PJ
1lyNSe<|Dx>yNEPq)b1h!e5P?Vh)|sOu}8gC{U#Q+&TV$pswM;%~S{@7HD8F4WFH^-ZLtJHQ_bCOLP#`ag+^`Q~rgLL;DL*h=-8asp4eX?~P0VY`g(@LNO9W
Hf>qKHZC?9ytb*Ee<uD{r@?+-v(841yVS6Q)o!I>fy0_$8GmNKK(^B*zo;U{UygL@Uq(F!L(zVk!YXLlcysp~BUUm4siOetFL$DZJcl=+cVkupUy<<0#Bf20
y=p(*_}Nh}B8=O%4d;o@mnbzYJOSjdV}1Z`bD#ueV+tvtD%);IVYu8$vaW!O;7xcUuG((KA(`V<G7%p6c-(6wp!OMe2i_{iXyC_JNxuhq5Mv@zVlm)!_60^=
JA!8tf&>fvATZ>#YuWr67&oR4^BMV4qlxF&F$);i`f%lyoA0Icpui4s_O!c?UOg9cpUN%)^CHyiBo;xN?8H;bK%pRANzf#>T?NhTL9F3q$9y38Amr!dGJWHH
5VZAwH2&zj_xeChQ|4yA54R`Ix66DoA#FN@z49w<HZ)8_L)52GtW>#_U@Y@>U!8f(on40+;LCCtED^)!Xm6xzT>$$`Kyu+~=(9VvH7lKmeoZ_$lDvfLk(L&-
b)1&Vc9n>;@7DdBrH)tS4`z1mUh{4D`Rs_@vQ>q<X)edCi(wf~KpVV+IMo79c#sy|aZJfvqlqQWd8;FKjGbag5ZFG^RuhJY6w@4zP^&<I!OUES))kv7#inJc
S_YS^TBN@`7ST9(|JR4)O%2i<2i9Z1dG2Ia=}fM&CrmQNK1+{69%!Y09F;oWQBMUUqKN7wPCqcv^e3IGN{MkmyLkpWZlfAOT3l}$$GH8|cX^ClW3=|)6cwq%
HenIJObQ0qaU@?;CicXk_QnR5DcpFP_`q<B$DE&TI>9OeN<@`je;(6tgKF}r`)*IY+2%rk!v~6kNt?iUshfxF>I<v15`f#GI-3Z6i7#=OO7x6OH8Em7?o&V+
{Zo}`M3#1}VVW=xN9MX%vtKD-Er;v<l$Q3U-wVzalcVumtFhVS%aUL{!_0Gz%m!A7fklIsW|KYv#ReMM&!sr@Au{n7x_o3=-pSJigN#kns``bTmVDU2@hR>0
v?4(E@?pC;cXy{N{RV5WBk|+NwUa+-xjqBazGuO*7xrTZ9QQ&mTCS(MP^P>q>s`Z+xcXsv5}P5qkr`zTN6+Mq7biQ;1<^A@tScAN&*1DTZ5~ZnJpmYq@hbg}
CbSg1D{Rbqer)X70RbSc0eKE&OwSnk<C6V*OS(g(^DPvjSlVlC1XRXC>hu+g1}4E_i`u>cZquG%rg{8`w<~Y19+9av>eux%vG?Ah4^0VZ!`nQ5292#)quru?
0c!>?b$haB;9is_j}QWUmsN4FdA$L(3Sc?A&PYfTwk6x87U}$xy*Ud@vvNM?I3x3P+OKWl81K!D;2O;B;Q><<i;<+@z*w}lXf*cbGqlXU2)FTU=xZlRZt52b
fG|`Oek;BRlm;kJCh$iFk<q&Hm#R8uCHUR<vJJ74eacgH)*lbb6S=o@EBqw+R|7nrWu1p_o6wf%1Yza_8{7jBX~c50Yqb5a?hLJRDj7oggS!K2hs-z8jxPqe
)SiYgJ!~h$o3}@u8t){%0TaB6CpGcHm4JLW#k_J(;le^Y@5g7p{U0o6r$#q8HO6tw?>8qvK>t@59Q`=>NZ>J)4Gl=S*8##fEj?~V$@iUNZ7EhMg6GZ-TyIZ2
r8bB2p@F=$vWCDRR=|9>xV|nMS|YZK+grxU;d63IOz2@!AWCjwEtA1K0paNO&-Ibku5sjes0OteNq4>J2d-B4-j}s`I|sWYCU0JSmgP`#I1Klol<+a?Efjz(
1k-^Dpbi@JJTlF;PIWkttI_m^{~B$^H19&|x|}b?W<7!S)EU2E%s|v>HxOcspNg&B7`*<0|I}$!gz5PPU*~Q;xV!pJQH;Di>(G5-&>O-z{`DRu$q}e!X<y^i
o(rV_9%R?-X{L5AUai0?r^}MXo)WH)j%z_#y<ZPtV7`JZVLn)<f8!_vA>qh57rK!x0Dw=uMEZ2JqDJQLu9WKynDer^^12v8JPL#PXI4VywL%t&@KPYiRpZ;Z
ynTW|EGLtpC|7NbJEO1y5W#lt4YB<^4;=f>ZawyS6UQpthLmkNJ|-?nLnL*Q5|h|SI*JD~(6s%1JiQ<~f@VJ5PWP~5PWZEr##{Mc0BC>x2y7SAH}pejJ0i&M
ug5oJ5o6}W1zUD2Ox!+?eTk;h>Y8={!~);D4sjPBa($K{*S8Zu-w#nh{&{Tl8MMl956?qCzVnUz(OFt@r%7&z8OacnPKL3Gw^GC?SmekV_{5?<1gpyu6vZ8m
))j_gT_t?0G;~PZ8K?+AR9}9f&|H2hYmbD2@tCi$ceN9yscD6$AF1jz`ruWo8QMp%l(ahtT$|@!7{39GdnPCt&jaZNPD~pT_$xGusBtqqQ;h6=f2g4Qq1k#A
C~94VX@5a7FkyqLnzzRX{7O7$=t!;#goPY_V_iT^X!Cx7<6-M^Up?nx?#7Uz(CY}2Q7Q6TDvLZ#g2f9E5okO7F1+!$LPzij?||4n18DxfKP*f$Sd@a>2kx2C
tSaS2cP27KqW#1$$W}LX^eEN>1HGCn9@Jle0x`$Dbtz2P;x?i3J=6}smAo<hNt<gIeZ(l@<yB9qJ*>fJYs2EW%&hW(*6-3Qz`MuJvLv^FQG4c5mpNiYw>{nJ
D<8ktW;O4psY5=VZA=x3PnD;nHpbtWVSOIk_$45dM#J_NzlS742D3g#F&w{Vou(*{B8<CRX5&s7V~hc^Mm@;hzgI1s@x27?eb=o3^6CB5-HZn+X(4CH$zQU6
1~(|nR2sfv0P=>JRC*8uiDIfdv?9n7`H2PWsp+3f7XD$rW8x+~SR2kui{<_J$h1h8bhX18Zu~xP1AETzitMtiVR%oXa?(0~YMhoJTA$XDDP18q7BfDMy@aTt
rK)$u+&f&zt(U#Gsr|aBp;qt%pRT}5=K#Pk>iX<7B8oY)p<L$aZ*PW0W~kCTBuBI7Hq@07zdjxCoKjCEaJ&JZ7~&?&Qm;v*0+)8Z6JDo+6P$*3WWsd<OE|(z
kwgEth|OCQxROJ9oPHm%E-D&JRK#LqnPWy~9uvL_5*jY7ei4gjom1fU%JT2!E(fa00y;hJn6_XcoohyrieZHW{W`Xm3^)@S6I)1{qKdbyF|puck$`?*%sYZQ
UXYaDtfc$4Ab%u^GFxvks<cS|DL29bv~v^w{%M|n<$vMXL+3p+P?|Uw@@U}thtm6c>bWFbd%XiVM-w9Zm`msFX}LD~?hGhd#FsMI;=%R>cvA@fl^O<B(SU+1
sbBKRR4n{hd`0)a1vk^ev9+Ywd6TWZ4Sd58)EguYoek5G`860xXSp~Lf9g`KW#_JP#(X5%=W?Tnwvb`E@1fab3UQ$YN>_{Uz45F*O9CgJ7rR)OAFEj=S`Ibs
uE~VU*bv^Hn2ibEd2ufNgVudvVTsg&s`&_~UJHB*&;Whyfo<&7P3|n8(HM@kRXqW@K+9U!RoB_TeS4HiAn+a3$#;8k3<R5W7W8x(9wMzLFUR6OfZbAa(4GE8
u@&W}If`Mn+({V$C`kW1Z_w6#mVj!fr$>D2a_i3On&-G#h*~Y$j10mtK1HcO)`W04agrwxhtA|*v31cwff7!ozZ*eUmy6Or0hoeJ;4m58Xe;JtR%3l012#5*
B5~EiEj|xUN>eNWL7_MTPQz?eEo_wZp9KP_M;a9J$r5{WoRy48#l!_Y5eVOdBg+4c*v#2r(uZ^eERH{hvJUo$g&t}8)){Gm@46j)2x}Zwx!!=+fLGYN9h(ls
t1ZSo5C;ANnLYupeX@?YRV?g(c?TrXpa$YLcuH{aAU^wG_ssY2gBWW{*$<sV)1F$m3i5bY*}lRi3>JY%@pJOILQlJ{J80eUoF)F9IRIGm4ey=`zwctB_g>_A
j)UaXmu7fiM{Vl^>t;nlmmAb4bf3J3y1mss^W`b$`1pCxJP8ryD;`tp`wQ(EZc)7>Kb$I)I;Moj#<7U&F!W~zPffagN#iede&R;=>l=w^bF(IQx%lr=YZ)TL
gFFpK@hnDXTvR{Q;$`;%3kQFXwVv=FXM|rmVVmvjL;v+b#G?R~L3bwr;dtnD3esJM-HD7X68RnsLeIN7N9g-dkj!;*1*eh6+S-$NG02rGGlR@O)M3ItzM7iy
Lf7RosD)8{4V=(e(wZ;PQ6mfkZg5d{1=BiMju2Xl+YFw)kqAg0Z-ir(=GWw~%+OKjt?O<25r4>v6>$~8Xf1>0Y!^8A;llmTR3HE%-(%Yg$-WrzamCz+Yb92N
;R>nEGV1sWdmC4@ll`Q}7)h6Z_>L;>`I{$Fj3_>i&yweyZ4oSxMlafdYiI-^Ci5z&yaJ<x<~x{P@bpmo#Kh>uwc-I$3BM5pK+5|<D%>RjG*w>e17sxFDF5T*
keY;JKs@ga6>Kfd=MSHB&%G6QQ9?h%w#p%+XX|?L#+U_go|`~*=FQAMzD3@fd%I~ALq+EAbUqwsF8a_8Lu@>B0g3o$O&Lptm#oRXGd;LQ;=;B&oIH<fa9@c4
@DqD;o_`fAnISs&jkDTBU=W-^mVl+$YpcT%_BnLgZbEmDAaH%RHkc)!9lBxEJ1ESxi~i%8?XuvH2>QpMvYr*t8VYg{XVk*D!iIgK8XQrCA?$eDb-gIBkf;mp
7XA)<5<h|eyay{4OgGvzQ{`2@?~Z+0fPK!0bqLkn`oJ;v^W7NK&d=*XyaubFA~(j;Y3nS{C(NOq84(riw5TZ_mpu!h_k@IIlspPA)7&+1$hPL+9NAZJ0Dv=B
F&g}j^1%K=oTE(>KbJimXw_u?&>kirScT)~PAA4;wCZU*2|le245ijx(Y{B2LemF})IN^vP3kicG`bT@cQvAdD4kdw-YpWdEwLlr7>rrS9a6(%?$&pj9ErwR
zXraa#k!wLd4;mBR%R*Of-}tC8}gQcmar$N%Z2>HUTrH|!^L+B*$97~K<Adz36S(`0Y1J}m+O-tL_gP9JstRy0!nA7K8S`L-7z~{9nAK5{M?`{%t)u3{j&FK
Yx;C3z)$KJQDSXk-HJ_B$sSwwkmX*sDeLynsN%j6<}sXF7dw8{1{!zrWWwdPyBCRA;_sgc_Qk*>6^8Evb=8-+v8N-=4YmHdX~o#8ES3<Mmj6JSgYpK8|2zYK
JucD8Ay|Nn&Gavkx8j=a68HS&-wz3Remw=9eC~4>S!pA&8tq^yp1U!kL&%z3oc!{v$FV}UP{X|eSX8{tw8oyjdEBz88pvQg5S%1k`aMblL@_4U{v!M;q3F%a
xRcxKZ&$Fz#Dk`0InUG1n?y83-la(+JSwl|wIk$vwCWbiuFX?vyP0fs5U}M<x@F;)j^jZtTvr0)g+HTL`(xU$vUAO`(bRmqOoCC^Pc1q4FuVd(t%u?laDT6K
=5l|L@>-Bso$qXf>RW6Ru18Jrq2*vkc&4_sXoakRv+#!i3r@27YQj9BTi^Yr-YPo-x#sDrk>CuBmwi$!>UMN7)?9A_WZBYI(J?F_a3Ei_=I(iaw|eY3jeYro
HUWvUrImzC(GAJ^6k|T>aR`?=B46lKbylgRyFCB7kWjKwVNjbW6uwKI64AhI>A$pdpuUY~SJln9+gclABW&<96gEOt{r*%6ojwAqAjUOQ!h7yu{t_Ahs}A8&
N23c-%Fr4{Lz4DBQ=G_Zsok!vFu~aDxC8yRf0R7|tRFnJ@B5EL6x-ZdJO^|@a)F8W>jh<@QYDN1@Q${WEJ;c&j}LkG8Lk-5#(1XDdkUkJzwEEU-nirgC#Ov8
7XnVd{olE$x;_MDLi!tq6aKq9mx;Fit%twCoVRI7OxgaW@4U?!>lFrpX*4_>FB*g{`PDBGw&a5<8h2fN<I_Q46<~5(Jp$;ojCA^qAUH^&X3IxWXsB=>E40?U
L~7pCdCRRPJ-w=p+>`tzz*}Ifo4f{VD*qO})TRy9<ny70zW=@gDy^>RcBL@4C=zityL;DK!PVRmX)$K{eVHLIl>T?%r$wBZ3cLP2cN+r_eIL3SGJcs;yK-B8
_-r7#y1fL6YDq#2>^E9vQOV)G+3j7L0ipU_PGFRH_lYHI@wVQW;?nqLkmQX`Fu8nx$X)f}esE#n!AtO3ea%R`LW-8Q)Qhs)XXq)`$PM*16$R|Glx+@8ldS{t
%9aEE7Q5WZ({FV+87W2`!z_4PwbTVrG(i0sjxcWCJTvVVV8M08D86&v*}l%Vt*Q1SjNCfo3j)+in_{Zo2^QK@B`t5N$fZ}+CU4Cwd0k6ba^dGpDEJ@kY`zIM
#V!toHL!XyVp2?(EB8Z~ITI`0Q8Dr+V?BU;$``9=_cZnU6s$?#QCkL5Vh$sTe`8c$>{dTSD;_HWJprdyl6SMbM@sKl52FV5NArf_<xPq+r03hUxJpe1BUlOk
!D8-hio=IA6$ZvpqM+NWivO0%6W2i&jbgn53@m~b*$BoUYYQGMj>sWqbHiF846Sc&TnWEH8n)|Wc>;IW&)Z3KpH%G3Kr4M?e7z5mm=h&a0+wBWI~;c^jg;v`
PH;HSmhs^Q#`fk~`3}opd2*q5xkMaweids>M6HdmSzz5w+*BMa0&t3;bj1wX4YfxFJ&-L5eq8^yV=|pct$}i*m>h{^972BS)cOd8y+U!IJm@ycPN*|wpCD43
(O4zER3&*W3a)a#_gdxsR|vZcoM7;0#cySZ#sJRCwlt_yQ0u%ta`GXe(bw2?b`F54W*8qJh^qG978>^LaAEx~?&N~CQci^<MyNaqi3=m;YZUcN00<O!9CWWK
VVs4Tm*!gMvyL9tT~bt0=`dq%nQ^xLWbo{7D6A+14eXP)4nn^I=16`#VVi&%ZeUazFR8byb0+dH9iJe{S2d3=X?zw$qW`B*c=Plhn>wS+n)$>XI+ym%(BO&n
O;Fo6WUxeKyaf0l&!^u*!GdY<4kFO#*RX$TOqIBBINKaP*(=`#7n#Bch4Qad$dJ2+ed!R^#q2L!&{;?=++(S`ZoYyl?132|%i(^rIrupE8NNtUZLm9cy8Vx6
yjf_f-mdm8l)Sa$yZ_kphq`dzj{Vx1fL=ZxhA-qKop6|?yz-;ZouxKZm)-gK`9UEOu6KaF2xD+Oo5o4n%mntng;GzPEw8ef>KdLHmPZ<$V^doSEk}tft&NbO
{=G5IBH(Zr8maokh}Q|3|A$)nU6q~f_u5vwk!@hCY!1hML(KEN0VYDK{&Xv(s|xfD&S{GQpRvFqLYld|B-5*rIl(D{7IO3mvU7Z)NEKzR+Pxfyq4_p3k{yK%
toQqfKnNGa&U7fLfbPdTPCELSG1&M5D&?`eN(ldm&zJ>3NWg30Q2Jz?srogo_TZ}l>mF2IG2Ie}nSd(JYLfQ~kah0pFpT0J<gK-2H)7;r%8SxI1%SkLmtm%Y
NEq?pFiv;}eEyzT%zw23H0qh5d)?y%Rx(JEho?7C!iAg(SfN`wCZdJm`FdIShx*qld80ckD+sfSeHI#zT|TYd9x`j1B(L?NidZDYc8<B~E&7;k=%HB2&(*jR
#Wim72^%b3PkUu^!13HjTmU@*9h-PbxxADZF9mY`{l^o+6~LF&(Ac{u!hMztrd}x=UB$e%X(tij>#MZG-C*1KxGF<r3PKC67%Gl=Jq1!gfyfFv8fd#AQ9MBU
>&d6y?bzTI>)o`tbiDQ44lyUCQy<=K5M#(GMQ$ce12E*HEooN5{9T|~6$d*Pav`oD!Rl<^at%O(D#>M|kHJSUiN2)X^=!|o?-G#THD2BJ!!!`ASD^{c1T0y)
FP^+3N#QoBR4=@V(KD&1<fb7~MN-jdJOOG0pj>Q<d#EnSM&cm?k$(d^oM=F9K>fdDdYZL3oO&V--@SaVfwQ%<93~{Y9Lyq36XqIA#joXCzd1p1uXVZ=BT0z@
(n1e5!VpwSN;$eVLeVKTIIjjUa@D2z$K{}}Gz&xhNKXttm-ajX_U5H>98GSbhX8eU)Re=nkMKWA(ha(=Qavt-?8JzAxjk9>M790ptjFZsZgY+Qoh1;i1=8>?
Gm5<jyR(EFR=C;Af-9Ak6<O)hOdX2qT{W6Lj5uHyk>);<famw@H{R1aUCmJj*cV3IX`33*d`Sn~05VZbJ$1@+Le$*Q%+#r8IxQkFmGIFzTrF$xzYTj?X!?S+
S7RJVI)qk}C*FBJzil^pYVf}}l;K69kgXSjc67TOZ(p6DIiMz(u;*ia^z>GX?gl37)eXk~m!_5NfrxklVeb>ZL}y;#-S#zG-XfYC?7!yU$<vYpk+M7i<QI+v
GOVc(_?j?Rn+9~FQ2~PE6MgV6sL*prp;Nn}%o@>AAl=2Tm9BY89+!&Ecng-1Hah28Urofk1c9bz`6WGgxOPDy9N(Z6$hO4>{Kv`x!KLDc=H-U$13hq;M>${Z
Jw%nK*mYU4dtNvj?NFjmto86xI}fv97a?DTb6grx7I8KsQJj8o%}w9_o&}&7nUEs~+ESPe{VFo{MMb=$iSS&9>@@umKrLK;>4$CVx)$htb!)7Kn|-K$<O<;O
%$8iIt$C$#^8;6%Wl+!$UIZCjX)LyINr9a)Th#WI>KA|ARv9A;Hl@413i(s&Mm|`ZCnptA#9&UGFwjB`$e?wZ;;>SPBcLmhXqnDn%6_eztil^z5U3uE&x&+n
T1#18MnfTFaJ@VMY)HMPZ`JLpZWQU;ry!!t`a;jYM{f1tzxQ@(f3b18aLyi+fqbr7l7hGW{$2JPQA2Ql4+G`5@x=4J24f+X&VjrGH{iA9N9qq~bczjjXt{<F
PD|KP=uZ@|%CQpnMk`ri2vN@A0qD&Id=p^Pv{Ss)o{fko0lgA1<=<|at(SBxH%B+`rO9sQ{YQYT$}<L@bSQ1wwf2hfYh<~ccDC{(XPK1f-(&PxeZXv<?2rx0
MZkVKDbS;{zs)i9`tX*2^@OLX#a#ehsk@D>qt-%`j|Od<<j||;-P-n^P|ef3k{hhLbrFFmkOl`_n*O{2)1X+J4#;^BYAN6o`j&;_By{pDnTrw=C%HEdRo%T`
RNif}ei-{f^iZ$n=a?3{=^1Xem1pp2p$iZ_18vPBepS5bLJ8upT*0hYR1mzB&{drkf}YZ4wwGpw1MewyV|{!7>)M>NKwx9wYt2*?QcEL*{5HC)A3Oq1-0FyA
dd6^!UJ@ZRhYkyB$%v~JHBuOn(Ld|#Ai(h;AD!ndy+S9{dQNC6<?`YW%xvI!{?IeOnwviXd=zejGOpfb_T<I?G#tKt9M@xb9o+(k;T_wy)7Z9cw6UGWXd2sW
Y&5oQ+fEug`C{|zeg3}B{cqOHHS0s*a?hIW6JNzwWT%jf@tb-lqOb)CE=5QfhPfJ#*1LGhKZ`wK;Lp?oeY5GYAP%maXMg;@HOaT;<`ah7(O>nP)%r1+Jd3RD
h6}f+Im3I&IYQvnFw|BV`q(c}==oVS0|z8r9m2S?@YF)!&<!%MmQg|i!7m5A!*<Y^xe=7>o^+&6WXCy&3i=Oi1&vX6eBbiHXY!bXYH(!M=pxx-jQ;qj{N2B6
k!pvaOSN5#C<HUl3>lgtCY2!&>@BZ!q3R_&`|j*iSgEPM=6{&4R~OzW7~R`NpF+l&vPUHwlH?@pDge%?!AU1o`&U+Qa!XH>EE#15S(SajZnsR1L^!te`vodE
jb~3@;t#>}ugRKq^Q$}(CLJE3kk9kw$2$SMobptnzZcNn6bTYK(uG<vq3G4xXmx4$f4Hz8C5L1JvQh!Msr~j%McOtBBId%G)5BY)34^v*V08Eb_}QMr|20c>
nox4`QApVFhK_xO+elGFGw@s-jWf5Cl%9Fh(FQt5jqO(uajRqgk~3I`-+QBpQFHi?+X=>MUT&(7W-CQ4AL{gLtmj9p6SOgDz=*?w`5Td3P>b>~H~D1(Ms!f*
I>3N%!E)AY<2t#gqJY2D>^DEy>e{uTA7&aD#;yC<N#iNZf4Nj1+DS1B0114m#Bj-6#^HD9yy|{a%>LDM+B4jB2CM!oQ%j`7;P!639BkcQCa!WB6?aWGA_u=P
%jbxXo@Gkell!rpK<Y14#y$^j0gW=-<eIG`&aFetFh4&d!pfs*GJ+cv(oQJVg-%~f@UIr3X^9;(mSK!>d@R$$8uEj7$>}^cKKJ^Nz{$;9o`07;cgFN~l$Sag
9vqD4L!8*=qDx)mzUV2M6`J}G*T_cw<rn=Z^~!u=3pe?p1lp##Wx)vz&Ts_YoZoj#gs(i|vcD-@EtstvqP1u25hHf$c5qvkv##Y>&Yqp6q@at0{NZXwyZsM}
^UOBo*>W>~5j(b`R!b=mdEGr-@Hyu2DET*jqUM|Iqp4mbXO|Gp`hLd=!2#3NiIIkd(o$9Yt}Y^NAFC@_U=WYZ33dg`cej+n;Bs0B<~Sv`xLFZ?3?;qgds*-!
$OFF)aHM1Di7@O`FHas6xDI6r<~DuGr!D+X&YkSk2_h5jvBFN#mQN-BR*&rCNUhei#k`kDm|HGxr*-L0%wK<7eT(_bu5dT8$C+aVG4FK>n38JHAnOX(9b<PX
1e*0Re%sD@WfYI948eXHO)9_qydFw3)&j6#2%>jf-@=_dJTZI9wXJig_1!2{lDRx>3g^i^4d-S0Yb`N4>Q?R}N)idSB+OJ}a)&QHE(vbmnOEXo1!W81{}fr)
$YvWcoGb43P@b#X<2<>X54tz2lDyxHpwTp^f7_Zmn4$kMLWa`jbn-<G!BO;wuL9l8nl;!?0E`S?cxLgC?X2HD(2L3DZe60)PXmwtv#YS^{rNoxm#f>X<XbU1
0;>a!j^@n(9XN3&+4zd8^HVO*X~)X(f3>Q9%*>T?*-J~SjZdlG<+bDlt9z_Ae7oxNb@}q!hEN^(KKi@mH56z?0hZa7_n+Vfk|;EcE<Mncea&uldrzxByBN-`
&jTCmH5P2i+q@j4F<u^uo5v5pd{e#|(r6VwjMV}@WMHr7=k~iFv?BDi@LBzR^aUw>EV(MM5_NSZm-_VWvGnU6oocw%FNsGiOnQ1uqHlv%aKv8o!#Z;X8GScZ
#;uP_EY5BYya>e-pSB6RF*XzXr>HS)iJjvHk(Okx)TH7Z*?!&3z!GSBf0n|GQJK>?`26Xyi8LV0YvZucMsBn<Amol0`MJPO*<UUIkEk#;^36M@b;V|Z%KJ)`
@mj+oQXap@-m1Oo1Nvx?J<2Etn!?#MT8WBYc8BLb-PD7(qz^<v-v5k?yTCggjCpqxm%!YmHK^Q5j=wGwbAFt`-Go-j_-Xni<gR{bBtRusI?oj{$Z=12vh60Y
kPoDdi(F)lt8@xT3Q!nVnA-LQ9pFTGyd>89*~2WohYPYQmK1M;qope&rVr;kFc7wM?eIb`J7NiKlnwQl2lpuOw|__B2dmT0o*wbwNRH}=ruo*fJ!JIr+bN#h
a6F)GcvL2?!XxpEq<@r$e7v1lunofE6FuA<R%&8VxBW$-6S~EBHE3IENZDhyX=oVC8kP4KZy%CR8Fxokrq12x5`Q4YCS-YKK@%_JRz63piSnUqGi^4W_H(I&
Vh5PUNA@?EWIgxOYAKSyG9}*{Sz2g~5JZeQlIHz2r&I{?L7X<ERK$CSmIDzi+j*7PsVc9ifduNETz>f8G18p~b4y5PbJ3sz)CR3!w{xklp}?l-Q^mEFjL)19
ZpfZIeTH~bc%F-s_}k-%3d!HG`K>Ev!|e(VKhqZvhaiGhOXDQH&Jkp4m2%NS3o=a10^%;45Up~1tci}>b@#yGR~O!_33gZNG`?EbXpE|>gpL@Q4Z^Ff{c_`p
&s{XDwRqZcIyI*4qtVxd(nic-Ma@%mHnC({F^~s3l(A8D?--vK9LLS01A4|u*4sjbAnJ9KB3d%tP)e=+|CpsPQWrqlN~5C`BsuAJ=Y0=LbHDK{*c<NE$@6CW
mC{T~;z%0uWI{Ks{;`dGCd$#yj_B?8eU6~~;NP#ce+7w*UVMa4!sl-7=jBbLq@De!RM<g{#G0#NBVf*pKQFMoaH17X{;73`PVx!R^vnmEa`(+#lMRl18zY(>
DyU3hnvPf}6$|Ysw>PlS_{MunH7V`i;rLIKG>AJ{!1wpTZ{3%^i3zf1A;{A@leQ3hQPXS|;c<jtm8lBUq$K|K{O!IFeg*mVyQ5!tsVyhhm+m#g<lK^JJBi~t
LCX1_>_S3lJ<!^MP%m$x75A)U`gF_wF3uym`t_GkTs2$}d!?1lknDo!?<laJg*5Low8J;x<Yukf@ETgRQcjvh=P=m}VBHYlg4efS)DrXI@J`2$vw?YA;PPrK
llK4c5^BXNXLKa~zHdY^vk^DOdoMNQqoq}!pJ?AeOISoT<sI{gcfo0>s211!gKXbKv<58n{a1pmQ}XA5bX%&xV?<Jj&YA4w%ASD_44VD&;IpxmRVL$Fy6}s>
Nj=#z0tLAX?B~9{2y{oy!$Zy%a^Y|A$(vTyOR>R5^&*KR;SO(pNHNId10)(z?CnIK<=yde1DUY4s5$le0BK@&K0z?TNfgvW2CLnG%2pxv?syJ?p}3X&F6WR8
eZUxEh(P^r)%n8Nw&53;M>nfho!s>&Tor!{>`$Ac6sqTLxLmvqqf{J@NGGzTzLEM+I!LIWFG08Yhtn|d){^V$m)9@+r<@64vQdt*acj<S#4@7H#smhc4Hom^
S?YoiHnU+(1`2}WT>Kf<GUXPgU@L63s~x5s!JE|3V|R5l1&X9m*DOTIsv$qhsaUP0)jd+$x7*gHPZLq+x*+tg<j@LxBD)}-KcTY$UglLB^Tn94Ug7?2`c;kI
x}sIsW||c^ihD{9(sHxQ&nVaU$<cN9)|ZLD7^FJD$)ywi`VXkUtE}dV2=FLJs2&M^DYaSu2Z?T7r*Xc_yt|ZzSnV6COSmJuyM*#S(k5X3atSd31?9+}tphoE
)RGi_?UG-=!fn@w3I{_9&`BM2EM{0NPNWNRIJh0i$&~xZ6Ppn~;RkQ4cIgoz1%MYM=THkaK$7yWjMRM(1PA!u#ieZa33v$XEmbCT|Hv$UJ#~NUMgK${O5lsQ
U=ig-d`dr`5w{)8gdiIhJG^rw>JZ6*l_&jNl*zaJl>?IlD~5b4+*)TZ<j#le&A!YynQG5|MjCJ1a{s<LSzxkp=@G63SBYQHMXUxUB|u2>8}(7jR$z{TFfQ1^
^m9J=Q!$VD5Ppl?ZZT5cL;Mzh36iArxzMCAmJNr5>Ri~^79SvUDDWK*?>~Y3m!7NvqlT2tlg{kb53x~wfV~v@n>~CVgn78+y5`>yMC?$<2Jhz8U+RR}x;JQA
8B0f4W%iju;00>@;LJ4CXWW+(K~<^X!5sHR2-Dmi2BCpxIzL4s2csfGuLZ|UGy=QJ%6b&Hnp{fg((Gy+8jfI=6P3X`k?UJpT|LK9_dY_L<={^YiEy?ECh8c_
?!gJnbJxFQQoj|ntFMRRKCWD)!tz#_liV?G5y6Krp@I!!c7S(~3kt?8KzOU`YVqa3^@KHDX@|lmI)a@YWtwZc|6AHyCTYuSx)5r*dr=Qlg63V<xX^GAvwQF&
=ng0d#MEca)vz-2|F@cEt{9}8(cJ+qlBIzfL~xz*1U1W^CweM^Q%&UtpV?Mp`7{e5BI$5j{%orBs9g%%1(r0MCVq#0RegLwj`?vP%u@@vv$;IdJ9-{}jYujD
V~ET_aWPC|SEwcm0Ygr(pDIJ|L06EPT0^W(FYc1^SkR|61B1(ZN<dc~N(h=fy;ayls$hJFe%xD@ho4-L{FN2jZvs|=9$&NaEHKz%dOwQvo;TC`nn`@s0U2E>
B-QtxC5Ts#b5$Ji7QU4vRkF`@1h9G0Sc!39)?NP;y0vAgU>cAOM;p8hUbytOX^F-^OdJvEm_F~59x0XSAsT+Zsjw|fH5khFCL+iTHiSILv0QSSy9{6t{KKS4
G=`NX!4|FpyQJMjd851ew{*d`V>1UFPtxNuD~J_=!_3<K;i}gHAlB~Cd~|Pmoj288iEZ_87XyQRPtW|{VJ)e9DOWPXjQVS^-D!6?KX}uA5V4v>P%L<Q#3=_@
iQLZHrk^ey3Fg!|ZQqILEsdnf2!X5nxjVRaz1vNc90`Vz7IV~T@W1~Y+9AJ5&Xq0{L&1zqiLMyV5H{84BQj;8q2iVxo76CKXOM@n5n@;Ffw}lrINrBA83k^?
w(09#ryqw3LCY38u(9kz5Z|Dhk9E-&ys%+s?PeQP=q=Sknd_#bn3YL0>3>ZoKGDkDO1Rp9rxol+pbP9C`oAqUi&63i*f{pigNM*dD!JKM|M3`q-6s&1QP2~K
(5B^o9ctetL1K$dc;zIDVb|wta^Jn@)8wfhmv;MJBWxlFu9q|Pdcc{dCeg`C8|hl-pe~@_b+XIBd;g<qY&+!RV*E)6Z(Ou>eW)8NYp2Z}`v~rp)H|2O=zyv|
QxGP#&uXo-xh<lbVVmu*cm#)Yytv=D`Q!hB_y6cYw#>IIA8JbaUPd0e5<v_swA7<(dN|if__fWP(jgA;Arno2+pqVdn;;F}hM!{B{$=m6f?K^ouUaV-8j_K*
!F>yFL1w9M75)~K?^d42BEBk(t&Gq{tIf+FLa*??H(wt_BF2y|hNZ{ZaXnCu0+#Aw1JlyVmtzpuA6+2r{Io<D7T_N@HkB$?c^vajBF;Z6dW6{pMi~}HG~eu2
+jJi%te5%3Bp+@bPYNj}u+jIq;lrI{rfnmtKzOP>sej>iEdD1n>tnoHIIq2oCCOB*rQ>h=1K(N#4kP7q%zI<;VIVpc^bRd)(6^woVVh-~>PC%DIN<4$^Gl6L
i2aOP(+S+W6D;qf&R!7168ZyiY7gs4b@ZV%7u}|r8P2cZ|J}~eRl^OT$WI?*mF6k$Ns?d<MR{XE#vQ|M=3vn+mfhcBGRmJVO5VD-3jw>8E|>z)#(Cbsl0s6{
fw4T|W>C74@bhd#>n3Wxr(Cb2#4h-bYvA_hek6N9r$eF+g4n*6n#Gt`MWtXeK}<-6%EQM~kW&a-!QCE5|B(Y6SD5s|{SfI8=2~gl8fOXi=D?Ww`$tXh`x|||
tNbRuPdxbO_~C?PJ9q&#>C@56sg7DD`FVvtew;m>MNks9L%8de@z1mOCpF`rRu*ndUGHxq@1?=leOQX_HwWN2kMZjr1>t3@-y<3Bn-VK4c<}F6M&SAJaM{zi
#+i-ZqP4^ieF>9|h&7<_`_?Pd$IqpSADVrGFStU{IYOxgpjzW-=CTc`D)Ng_%1z%=6xPMk|KLz>h7_tMmT_Ta9T>yC(FnJ=nXwb%)U?8m!o}V5GlbNuZ^*#7
cf#ctTYGYoCiCtfP|e*khkBuhc2@oxfQ|?dxyQOrD>Pe(jy(S|v>g-nxauMv9^BusYUW(fHTEl3f#BBxZ;_)WD2~>$!6Gmo149B+C%2i~y&f@I9d~GnvAz;F
-)-RgAdyEl#1|1^{!Qv}GK=n;Yv*UzEz}+qbV4s>bcz3)r|Dm|)X^-X#q7q*=q7_GErqt4j)j@Ek`(Sj#x?b7rBKF>w1SB})05?e{1)__Q8z-r#oY6CYU$Sm
^lIw3u3Dv^UG=JTnp%4Rqa_LMQAkY;QgHD4%^J<wh7Fy}G&h6V`q~k^s2~7IzZiR000Q}%Drc;@M^a!}z*FwqrWKMAZAuzpkKkcHu2hkA5{n^@i{D>ndNf?w
#N{8MqWDnDEY(Q!$E53p|GMB0-3ZK!h3VZ(%8<W@`IDqn89Q}1QoH0t6iK>uyS&?oVDH{b4Lvf7;LfRg8$bTDo04h_n+lH@T&0ofK>CpgP4HHa_uck_K$4h-
MB|!pRO}O%?0eQ<tR9QJFr(uaQX<HlIf?|KoE?vOriGPvn~uhuM$3<&E*uVfjY-lTg=QT-c0RAV4%VVo?{Xmn8ovuyXjs`t^}?ug^dYw5X;l7eySkE_|LkhB
OjAU8s_Od!mm~OY5@IzXmH7Lbqb!>hrU}&X!@ebAt_||b{JG7`$!!vFZCQX;T9z#A=|kM^=RNkKyy_5aam!Q->FR_^h7H;&t%YbV#rdPt@I3c7D!t@(ESlhB
=3OX<as5AqHNaav;gl*?L}q7X3RmLvvJ%9`!x6RSGuEjf)IT~@-w6gYJ38f;&bK5b$vy+^N66uAQl#+=rMzma#G7s9hy>`KFb6YX?Z6z~+ujEQO)0?m%BvyF
wg3!@`Zawo^uC(nNk}dEy!O|O_eFlgY8Qje2yzAdtlp1Jz^WoqG+~FSB|Rjzm~1p6IN4KO+H=UaqH%t4u}Z4ne?@6tQKl6x`KI}W>ng)(P@|vwi(S3;47xwu
)rX@na`pR{IM7&R#o9P2Xs|T8)M&H9(fm7DcUR|xi3gVGhcj(yoBm>_T<gfFoas)}MqfeH3jJ~BPZndKoT)jKH#gEEno88drf2xVhE|9|oc9z4GyTH~!4w|U
Q_vOiZTY_e-=b1Af=;@Of}mH_KM9Ir+{Z|X6h05lCC71OR<k+IHmwBIPh36$Y(A|3FkBHqqST83c!`Ob?}(v79I;BJ-!z~6)*_FC<d%s)ex29eh`9tsE731`
HEz8!6hcHt-Kz98tJd)diAU`-{1F1zrNR4ayiCvdt9dKhB46EK`%H1jse19}(hN*3p*FKw&-nyK0xRWC42;H%xC&Uv9*cyIk=wBh$}_$`S39~DQFik0YESu5
^*T?<Zm=w4K@n&n{!0;lsGJ)YEt`<mxtpa-lAxPVj>*6b$jVu|xD1KoD!X?c0q8pJ)9BNIfJ$!kzsFop<$_F23jT+7HUd6LwhGD2*=gr7Xp-Ji`wkdh5Ze?^
FBZ0FzkdnIlDu-DT?%lAHI3@{&WDlVR0@(|`~N&~S;!zmCqwY8kXkOZaQ=^_+IKo(-f<{7V_;7C>HT4$I@sDQd+)~>rCgZ+<Fw69Em}usGuU-&PeS%LLM#$B
BS*Psab6PjyH0`In3Cm1!vAm;9hqW@Rb36TY_|wosIP5Kj290^`Q|;7^^SX`PUBF|wIleE>C2o4R00vPvW7!Ze`6%27dwgY)SL<BNcXw?fWBd?+0Sx`kNnb}
O)DJfgs3v)k_^M%dcN-^_5O0-r{Qi}|C3?R>gMIBAVucKafG)qa!~=LK(^0|LiHcj{r27{@_}8GCTx})S$j6~@!*`bFl7ge17*A5efvhflnRFE;sZ<6P?Yl)
mI3uyNYn_NiFj{yN$bCdYv&}xHsdoM$6~q%ey9fL(@6mNwoEKEN7^v2K}#X5&eNBxvWnOO><+cLVDF{Wz#?yXO3w=N+gmKEYu(Kjdbr@2uuqysJL!VcMDCcI
l)b5Ivi4x#s|Lh--c7lcLxLk+c@KpB`fh;{732Ewu~ik^H{qrvWtMvsj#|V2;+})L@rh!;5wYe)=TEk%Y4Q5#vpf|KFX&8?#jz-HcTZ3$wbfBB>VTawC2Yzm
uD|{ajQ9EjrSdgb-w{+cjKACo$A0r3&4d=8l?Kt&jn8oDrlIkJYqBh}Uo}$w3mIRmVe2W-2-5v1bznDfT5j-V*IHTyT-=XhJ0S?Mi_L2Q0>dc}qeV7{U;THF
U}y|8^_NC|krYJi-_^wr%IBd&TlBn=7BaDe7?ZR-tGWhNbv_(x4$NLd<o9+%U$N9s4AoO5YJ}3$o>JK216pj!UvPg96nAM^UHaWPEsEsU)WrcULI5yqubttH
xJ8<c_NTRfcb#C8#0;<3nd50V$rI3}BNr<LFLc~r6`^*~<V#y8M)Xx^&8{qd)`sP$lgZ&vL)(#rqbPX#93>v2Lmpi+O`Rf+YMz;Hi%4bxb;?&e)z7oB_$*b#
M-E`jNsKQOIxLgBWU+2fr8Ol&d>emJCx1SClPq}5){n5Q>VP(?>HjqAbIDcC8o%=m5pGQi+}kLzWVd#0x~>Z?j8<EtC{Yx1nAF79axWNSI~G$rurq5I_9tJf
>0}ro4c>PU@pF5;f|xNxZl<D7z(O+;4Fr3B?lyS23u8{+E0O8)d}QMOiey2}{|sgifO*`a4MnwR0|*j$iE6`d>ivBqGq9$$Mf`i-sVv3f%cnzG`G-L(z35!l
S@Z_pql*rgsai;^G8S{ki<5r$lV}Gn0x+H|z`NmJdu7OsQ$vOvolyf<9rY$kFHUesDGL4xXV$~Nj$sm~7~h^%P!XCH_)|+4YRaT!V;P~GR&7_io)7goEuUN>
Oo$ni&2DiLYD%ib2EilixsU&CVHWcW8~U7l+P|Z=OQwt?PTM1|MT132@Sm8uE)vg}0CeFekr$Kkg{5$zXU<yY?N@r9DkN@Nk&$v{;${f*{Tv-K_bMlo2On74
+3`nqzI=RWimL`s#^nmJb|>WHy!|f)yQs#2$)@KJ%lEK_uNTA-$L5HULT){pMW3p@v5bZ49rPa4tb}$Q?K|rE!D<Vdt&u_w?$$QuEe-V+fN6T1lftH-U6R1y
pH}!G{uz9&@{Gh2#E3}gWny_E@BbnxGI~(L#PfUrQG5aLO1|#XJy3s3e|W%GyR<O<9OcNa4A=gIjf%<(etvNL0n7bOjm(&7@Zsaghl&M}BWFLndwMVJmjHG#
z^;Q}bW?n}K#=aZs&4;ev;^n-N`yOBJONg1uHElYYPT0N)8STPN$6Q)Eoo2JI{JZv1n>j(f8QBfJ8+yeZ`18fg|AJ!v2x=*6|Q=4y2Mx!JSn#*GQ3@n6F*7u
G)BVP7WX^6QcWN!AiIr78S^V{f4|pVh}ILKFD=zk%TDExNwf=K<GUn7&o<2*3ph&486owcKGF4fEL}pi2|KL*RMn&~sX>a{#j)d#wbRB^_1`M(<k-I4uk8x*
1}n$vf*cZhZcQ=&k-?^jfkf};S7k^+NhM;#D4T>&6C3GiKsx=MM~oDEEQ(XZL#Iu@h{ZiPL|4m6z#1vJ7^(wYK_0REInX=aji>g|+@2mQp5BjewV~!A@u*>K
{c%CsF7aR`?si#yp(C!6B>ThCGffwNs0w8x@m;`z=2(I2lxxFz`T)Tg?w``QhV7!#A|>2N@1JltaS6>jWck-eOw{%>(M%!#r+HO1wNoc1&gF6Da8fFMcsR4m
ti~_YZ!wt0VVVKK9@gZ#H+?@Br)hsIas-<bGG3eJ6E$~i*wQ=vNzjA0rCw&d%Dbvg3pz&WM4qLUFXyoh<JJ1Ns}sqr`P@E9rD*n!v7CvBVxp?boH<N#vG=Ib
_1ki7)17bphq?DJ-`Z`q%jh{3x(=A*PC2r7B{pXbA=Bc@7Bq%8<FMpSEW7-}p1uvt99$g$)klKB{Yt+JD|`Dc=QTS`^MrUTOqXm{20u=>w%e<>Sc%4nyJY@Q
iI9_|bXur|7_}%pk=cV|97}bCH7{IR6~d~R%aex1r6*RGcTc}PI#~@@e+SsGPwXCRk)*XVyqHT^_n{P4#$b>AdOGiEUb<d_*L@d{Oyp4d8~5=AJsd@@;#-js
L7ZE6JiBv-fzWPO=P!2JuDU(6H%TuC1wNt`J2Qn=D$fR8G?n^a8Cj*idU!$W6JPaN&60D{!Iz;nz2+88QDpaW@S=}ILXZpPXU=^iX*9x%bu7BUIb}Z}QO24X
ewaLf<t+Lt!;=q$K|8J#(Mq~8ttB-*@o7@jI!t^njP@Lvmu>y&0AmSmQ4l;tJ$5$Xx;c{i2k(9;{J<!Nc6UBh)@o7Di&C7{m=T`i_#v+n((V3_FDX4(HW~$z
?m@O$z+X?lSD2MfQY&`UK~LELnv~d!^R*aUS4^zyi=2JbK6&9}D8Hf<^2h7x@1L0(apeH;67_0GbS~(*A3{*ZH<`0B9l!U7GufHHO8Ts3)L0!tygW>CcCah`
rz|<G!f&+=hA);jG?kH0T1GroHfQ`jWqll@6o(hm1>plb71DO17>Le31g&a^@_dd*eLmlUrX1assAYT4^bG9k;mtYla@nnqIV}fcwfnyaTpT-<%!6Gr;KjQk
uBN0qQ*tpe{yp2{;cU+dlOo(Wf43qEOKl6&3yZ9Y3s@gl5+43;R-v%T+_NY#lNsunq9B~A|DN^GB;JK;TWAE;scP$KT&4!gKC=d;svC?-3h30gToT4c+NWCO
JB&Db-5RfVP5f=F@?1xmAGsBY13ki8V2V}APa*dN6IS$|m#Y)h>^LeXURcL8=_7b`7Qr%H^x#Z7ycmQQkHgStnwqr_fLh7m3{*Ch3FcL6y2E(ug7o+Oxhb`t
;`VYKz*$yxF?4|F*roOy^3R@FTW>{gCQ82(`DG+tB3uLc2`>FLTma9Sp~$3~-D5)Ba#Ii@s8Y}bc?IcUwzG*UOxbQk6)?>BP4Z{F@a}X%ig=*=@YRoRzy8Rh
uTT?rMn1)#(|NWQ644AgmR1e83jOFLQz-LQaS9fV64*%nqASw9enm=_XcN$^%o$AjTwhksIZ3uQ!sxx}ggro>_ym7Bnpj6`buGG8A~ek84{<JDkH%pjb|KzO
bXr1F*sL6zW{^WMboD9pN34Y#VJj-4e}wFRiTW;c;X<88CG@@jw;q7$+3@Fon}W!I&Ir`t#cqK!=38iY9t1!aJOmW7K>zw*WW1w=V-!GFq-2d)=!bu-%$qt>
B|M-T0qmRLqE6KfnP}L!>mm}MI|_EemDb#%D(Nh2IK2xN(1U=LE^p@WODjp*7c6N79?%n|k2u8cPS)TgzUX-^j0EUGgg}n;bnnZVV!<GXy!%7}^hCqF6P<`<
l?{GDLK1ex!U1{_(IvB$lX>&BkvBRVg4GZJz0r7?Ws!yJM_^C9UqUC!NPu1>FvY_I+3A5SHcgrtBa3JhAc{&0rGz#d^l1>(^}U9M1N0$5Ugi%Jc}yHw6v}c?
tJ=W>C$Q^!L)^KSTTFxUrM9+r1mGl6P?Tf0^Y2uB<o;LuNGlR>5~ufoi5+cMmWdf}i_$AX0rVk*-wZzn1)zJd3#da@zA5d)0{W4`NJ7gE7V9h;SnW)=qrFk#
fg8-gNE~t516Qq~-+nGdiXH-RLk?f-w748PFAyd~3>c*tM+9zi`-j{EbQfsbm)kz0eM`E?z%BdF8H-T&;vIHGFM?#TG(0R|0J+$y+`(uX>|sF!QMjDD`VF|D
fVoGo7iho%8ZlaYF%dueAmD)`l-@tT*~+Lmy0yP6wLhYTC=q}oVu%5(5z!21yMrmof)34x0U~gumBDvMiv(Pqu$|HpCcr*4Apu7dA`~^z^gp3z^UmXJ%9jH4
D1ZS}Fgh~N&Vt;Ye`qXzam=TyAx5x(L6my3ny_P7di$}vJUzT6{tW>*z#uBvn+Y2JSsxi!{M6-PHB`$UJv?xQY<tqw`1YE*wxEbT5hc@q!Gr)@5r>Uu;d4B4
;g#3&Xa3vHG?YdJuEavdzcTeH*j)YQll!+O^xNE#fUA;3&JP^5gX+y?x9TRV$cN}|WZ>FjjJaVsC#zE;`p-(Q?WRZ!6&5gr>a6#=YOk>6AGP8<*Re^t!Zrh3
(ZFD<qNFL2WiZS3?D){Z_&p%A;ea!^Ut`jSs#Kwf5x^$a3})@7*%KZ(Lp2^gO$*@y;y*^bA;3okEmf@%fHRU!OXPaRn}5O?yFv+D;m-bzH6m~(=DzX5czh}%
Lux6O7(du6?(sna&XStNY1b6*cqj%}%{|R8qh=39$iO-M^~;esu<*^UxzS#4H(pO@dmjZbgbt=%Ve49h-;<2&Ae$+|IwZJhp9KpTM(YyWo!shGUf3;RVUzI1
Mu}olhXV|wgXP5+|5jf&OCb=IJT#>7d%(HFh6nBtK}T?*iwl$*p}Jm}p2y9%CJ`r~9VT5>ri?2BJ5v|CsVS-u8`W)W6al!SvXyC@NIUm*xg#HrxF?zF-K4f6
0(WvJw9O2fy)jRH=zjvSNse*!d%%}s7+uB#XGIN$e||<o0c^b{-(irxcpMqHr}ip8uXE9JWIDs+Vcrk23!GkFq5y_5!1%w*3Am?+pu+}50{R5MVT>ABC&B_o
&<lE%t7^%WdFG5L!^XJ1a`PhEdEo#f7+^|73kwUft>sBQ0}v?W&yTP5Fz28EUfO8&EqWD6-~PWKb~gNsldhjPCGfxiWiCUxgsCgpBs+*R#iH!arz=h2ga8ci
8|+B~R?y8%sjt6?xH&c=ZN*f8hin7`YxGF*Amtg&FH{4zY+&_RM^1-}9tjxe)nuVucbT2!d|>-@x?iKIM&i<lkbyz-%Zrc_M=RKi-F<Z6`?*;ZON<N&3NVzB
C#L;IspudfickL=X7V>J+cF*(7BGsTj*<K9U;=F{*+HJ2$Q@8*XcGrk4hs2|f6k>;WE+<?_JdwZ--1NJ6rCjC0Hc^-e4*0lTB}X18%GcZE2nHQaq=yCC!hkZ
|0#T|!l^g==7lA!cPwj9<)|Q?0uL;ZaV^Cr<#)GM*!!o^szH|FL(62HN(jIL+nAWMlqO;Zc{^@wl)xuPC@d$TfQ|?(sJZa6V2wn9R{A<;fx9u}COesvvAdu`
;vnqWSSS>7dV&<?_0kyI^dR3t(S-yo{Js!^;zEOZC=#JqdI7&`kp^EsYk|jk6w@Kn+Ftvlz5ScI*9x&yKUx4je*9r33b4#6_mBx=29b`>F5@$vv8~Xe(sS^u
zyiiFjpbQ{yOAYR)C^4sA@wuo8*JmoG1ft)3703#;2-$m`0z0o6;1RjOY7A7KU+A!7#5fk%u|rgb{w_e8m@edsm69IG9DZRG(0eYTm4g4tEe(*JlCEenYv~j
`}r7icUuZdkk;hVPZNbw)d0QJ!~pJG!)yg(cS21BV1mWc_Nx%>Jr#sk=^f&9K$-4Hy?%LxM+7G1T4KB0$j}nZ#t+rPoW2XyUr$MeuoIw!-<oKjg{Pjp4(t1*
Ey9W9$NGj9G@gtEOe|c8;yU7tynfJ7eCfaJ_!`T+Jy6GNk%8$4_EYDV_vK{T3Q<86p{Tn-kuU{Mq9O_~Wg+Wl%%?Iwc=gPB{WVzBvx+<W3A;@M3mC_e{OscQ
R&)=>+Wz=*Ej7WynsvZ>b;$%J@AO<_ocRd-;*ikA<Aw2b>jaPbs1*`8VA?`cILrGG6cxEf=gz(-!hMFWIx{h<048j(@F_`FMpe26gn3Qa;A9CW8c_^pVk;qd
U;}T-@%eA{(`RihXQA>U{BVj&&qKgVZVl8RhnG{<6uo~9skDwUFn`<Et+hwVhPLuX05(`F8m9GRo`B656jB2kzmpG_?EjuBsc8^_4Y_vS>(L*xIGi+{bt1>W
DIB1A@O|!T6V&h;EcHJ26^f?dTmFWuK(DNt6e85eFlQnG8$<C{f=d6@hw%JQFB3~qB7-*$uabUUQ)FOMEO*|Lw`wBhBZOOkl6x{Q>)5_}+&kq&0k%*koS8As
#@x3w!*Ry-TCY0cQB_mf3OHE61U4UJJn0|(_ye-rJ@TeQ!DT7}3j9kObYD<2t>YW>sWQCzVYPlEctfn+8mRjq+G6(%Y875gBn15HR#mVhu38da2uWtyykD}A
zu^EAIAByHqXw_JDab6u51Hy7eeV`~I1P6GBmj6&d<b}L5SNG$yS^n05ew~9CX;z?j^Rg$1w{yrU7MhS0Y1$%=*zC>DP$$qwX$aQQ9KF+V1%mZJxVYK6q~2G
wstThT9J{B$PBRfWcGj}Tw3Bpa#i(k#`t&(SHE7NtFP4WI@PxmQ$%1y70ISPI3Mtt*7&dxoVVfoA>JGe&k?MPiUf=V2C0S|glZ3M5YgsoS*eYSaX!0<g>|Y!
pvXjeagJJ_QK9pQKZSFxPJTj1HgJ_Q%ov0WjEbs>tJX^rilNe+XXmp`0Y;Z(f%N&F>T)Q+7*KoJd;5os`6=OC^r77(DrH4dFr>9V6$utFiNl3QP7lerb@k{M
n{ww)AZhT7r#El2g5w2>IvS=s2gMz@Vmei?j=es77Oc$gi=!KR|AAr(ytW-!vf5GfH2U0Y@Lb_eI8FS`F$uc`95B9^+aKooS|_kg;3_>DHcODG<rr$vfyo^J
BQ98$cPOh(hvCe^_;BhY=jZtcoPt)<I*NrAJg|b7=fM5$)qoDROdxxtP`(UIkCD6I4#t_d1yx8h0eF_L8cWDBKPt%SzLNrhs3VqA1lR5$1Ym^`h=||&KIX~%
fTJc8D?p}pj#`E>UeOdmfC#JzTggj44YN61hkg8!v4dt6mVq6*>kb~j+Cde=Qz+P5KY;h($kuS5K})fXS@hS{Z<CH?BP3uYnM<9L7j*PCfg<^Ni-sTkCAVe$
<BsC_85tQ^IRKsv5L(#mBV|sICC+;P2~GLdMJMDVunvK$Mh?sU9zAi8-(_6HiC&+vuZ*azp5BepMi2_HM)ch04%9EwIF=W!bfLOc#>DssZ8m4Xl~Tb1rf|9E
Q`~eJB`S0-&Bc#XQzMF>;_5`U>C~QMKvgG18=E4W>ca(bvoj*bF;UNi>sGx5JP-K|RR1vB5Ov~~VnU?dC@CVPyl9IR1P(9@wvyPv0qX^AX^wEopGSH;5vlC6
jjVLH?D>zb3_=6oGn&E!^Lnct@k2iU88dhe>C6F@AGI;oqeA{(4rL4v%;2VZf^93%#0x(C7eA)WLbQ$1N!Ez9=#b_2K^bB(QB;;}{JTNrfRiKqf>=Nt0G23}
QWe?W76F){DXS0HE!(~O%P9%uNoXTg+0T}DiQw_B%3eSjZq}U?!D%M_b+O3C4T4FeAN9HiM)Sw$lW;5|Fr(BYs>2Gtiwm<x;7Bw-2#%w+QGNMG&wM)5A^|h*
i={y&n%e5ss)udje>%R<)4Kb?bW;ecp%b9|Z8#vBQ@BqWYM*5h#qx3p=|2INq)(5B%RyIUU=}7We8c?G>2*#SrkQ1e3=<T5>$Q`S$9(=pg#yfGtc3Q>IuwG?
)nYC|2QTPBAGu|6&eq<p=l?)C=hq|a6=}m=RWLlvisInp$dG(eZUnzp0FN>(U>Z-TD#pQp@3x45uO4l{X~GS;Nr9%ZjroYBx&f3;78rzyoIL6Tb(6V}QxGrq
mNtqym8J@60tn%NIddryql5YVzDs&n2dO07XOWmDWW~mYt#2y=l<%+h1#(_yf5s!iD}I+&OKLIug+BHliw*e08!+R81;87tRy*HO(ee3xV-|7&XK4|&3P}`u
DZY1x2X=5>rQr?sMhRaPIzh2AQBK&1U?M_>g@B(q$XB2aQRh}65r2Ees@$F*Yx(<ESh$B?utF?!#hJS!0<c33zTxuPqmU0U?q_%ntA?iLiI>X7L;;%AOrJm<
4x-G`IDWyKsWF=C;m!4=nkJyf@9FQr@f|`iBCsRFOJ0!41z%u@C8B)0%q$=6kf_;>Vz>U~U5bqa>{webik!cbV2dN|4n6u+|Eo=+KtHF$_>b1ry$00Do<_WW
br|qSIaKeD^BokUbG&MK-{@SEwKOOp13O2*AmN(~!d_{kT0gN$hRpMAT3|pu`g@s5&ONBBHeoWS<e~ImrFPyhaO3@PB4pk}!EjYu-SWyu0e0W0*;eiHURNk-
g&dVnk%<WBf=|-FF-(d}!*sBK8GM$FjJKDMWnxl?i`x#U5@s%>+@!v)4T#^gvEiUD@BY)PKlXS%)6#3*%X~vEYSR6R^xISJ6bJ7asJrqQPF>=hQT`XEs0|a?
s_~|uXbn~!x`meYpE4Y<Hvj@i)i->qXc#02iJhRGA;rDSGNBl#ez(uJ0XqR0`ooh^H}Za^Db2NvNKNtD@LXQ@{!da<k8N}scn~PoyV$ZTk*@x{OWPe(lJk8X
41oQ|@3Miyx|9I|;9;;UIt!DVu?<95YOrej`Gkp4mI-Q-^m<*g=m<anv8^Nsn@KWPeip%%wp9D7n!fiR=W+Q;1`2FOEC@iI)!ucLr!Uyb-Vku3PkjZ%EHtpV
v4sQ5Jf2YyfdCFZF9LGT*|nre%c$DVxSkwkP0VPGrW0%FBPj(0kVbY7Qpzk!3aj`B08zHCN~7y|6iW>Q<nmFu<VZk(1vs)7oxJQ!)^CXuOPjSUk_-u8%{5F=
ntf4h1ObxE^AoEdGfL9z+F8V&?#NUVFMK#luYdpL<t@u20|846DO9sk!cKbjw+BNvWZBZE9cr7zq~xXB1;<kmkS*X(=Tzb{T!R+OOKw@KOV&5_;FZw!@O5m}
j6nechsr-{`Qy}kEwRcP-pMMym~Ye6>hW9?F}zDV1h9Zv0y;sZ{(=Z%x5})Zdd>6e-6Z4h2;wKbD6U};9<CrDd{VeZq0@hM`l;(u{hy7>s__ll{M(vCg4#&p
EC?9=Dlnl67Kt(bTVZ!sNk&mn%WEW>=f*=#m9EMH2LuTj0HJg%&)Me}MKb2BGKsK!;>ITE55sRogNunEupxHW-HnRyl_x$ZT2gg#lmFm(%fT+<l79Oj0{kG%
5`xJwBL>Jh`#W95J|5CO6l#BTp?arYV--^7Qnp*bgTytiOV`O+;G#^5xlGqc%bd@D?5-?O40(RBnik6-0e-6Zn}Vr%kC|nVW%~CE%`1`h8YDr<$#Ogvmz^8}
P(bSIr390Xdz>HsCX+0cF|f3i60#CK&t8Oh!FlQj3FycpfwsA|u1G<WQFyz@D4z)YUlFIgBmMjWA&er3Kmj+VJtZw&Pu0!xr0+Vck!KCY_~EZQV~dlMrp4C}
63Bni2;!KeHPVgorEWBxoncFaWCM+N&^qbBIpt-MfC6jvgdP!^LS4_%Wb#^70fTV#@7xpmX^{JKNnYF%NRVb6j}%Zp;YxBSA^w8EexF0|m|1H_dXa%ug5$76
1`3wAp8}*^;=`H+)K&y9Iqh*CDo6EFvC#XfDEvP^K|)5AkcDi=K*c9kbyRJ<(ug=mnWAjtSY{jNI?D!l=b9z7^~~i-dGor7;kNiI?*E7Op`U8n+wfO<1)CKv
D+w%Mj_}(hEo*V2G=&8^YfM8+$8Rb0BlIa*(JuK$Z`olNkl^PH@~iba*XmJI;mwu!Ue5TJ+K*`gsR1v{hbe9XBz`O;Jc5NCibm94e80{*4-}u;YFU+MdhH=!
MlYv^1ByUE&0KA5jcuYnlEfKu%|Db2_y2m8%TD6Pc1$=zK%&>Alo9+DisPvcrxu_)tR=KR-*-(LK60^hGN^D26hvTzY$k#BVXSbHF!<TkmX7*I6Qzc<3%Aif
pGGUu72!eTZ|jB!L~aVN!zC(Jf@KCOGCxs3sM~niU)`SRl4cMAx0xMFd5S<qv)QlS?7mVAKc%Ie;*71RgC$7zWTHd>5{P(0n8t}Hm1o(M1a1-SVwn(LPTHz&
+ob^|ANA2>5P=fH%tpJE$Rlb<kYKbFF0AkSqlPH$S1l?SP*$0RfCwZo%{G8g*e!`POxFDyIohr!G@o*D*wB?VsMxjAsSprBQ1@rE{?5ez!6PQ)K+VsJQh=V#
cgsG{nX(x;7z~L7B&hi@z7ikJNbhpre=QO3{!vgr8aCPI;`NrC;vhK=0})&!Q=VC^{~nfg(!eb2_|EP#NJwl8&3(ZC`=Lxvii!**6m1g_&xC^p96Tddv$mO4
99x%+?HQ_&eNra1h&tII!XZ)lcOTL;08$u3EFdriu&^-9plP8ms!1$f0O(~#0TKl_cCWo;<tn$;)sGVqh{;zhJam^nz5}?qYuHHt5fE`Gh4{KhPb-S^;<Kxd
`AopAY$GLj<nAl<8{0WFV}k|E6Vdc75*LLH9-nSvR=m`XqN<?pa5}ftn_u|^z=s_Mfe62iRLP-EVdP3RL=olbHAZ!!wp$UE;J*mZ;ss^hRS@}}O10VSS*Ud9
?XpTmik$>$ha^=3cHecd(8N8o!wd%`zF<vddP*?1dTLNVUMm3#d3f<SMk$2-oU9pkXK|4r(xSp<#9u^0-(;nx%1IRH>t*R@q1iK^Btoph*AsXGB*b9wQd8$F
;k`_g&PK)ON$Ms@O#>}I0=Fa&Xcd<WS7hNqCa`&H907H@D@{4HT!DQmM=U|ZZYs$~!zU@}QoFnwWWZVaAsk6^ly^s5PftYZ*%YlJ@%o6@IQYRUj1R`~aS(t8
g5j-#S}pRkT@r3r=<gCSscA@Cf7|G8WYKGWU87_W$UvqoMGq`{Way4$Hdzy7c+3|1haVtm-M#kR(6!ym-+>Ht39}J3*)_Nj{=lZKi@^){*<i~#y0m_jPc{6L
f}$lN(7<JDOBZrvh+Q+LndXYO`x&S5kN923UrSlm_?<x6Z-Wfdfl3k-FC2t1t`srx54L#~{&Es}zzWLxN0W_~?yN2n&|t#XT5mWY8OP0a<8-Q3hOwkI>0+zb
<x#Is#845WZh{QqNtP6C9HYkl@ezxe(|EB~rgG62m7^nX4thYy@u@K~(9r&^A%GA;W7G_oQ!cl7yqvc~GoBn8u0XUJ7x|5RaSk&4kCNY&?*CM}GU#Tag9n_e
k(a>BL1U7r2v4(aos4>-0L^#4b6LQ*!mU}^_TR2rtiuS5IvtfnEl}17Z_-3u>M*c?1!Ce)ie|lLjqeU=kuz!qsfOzszfTUYKYz@sjO(D?uc(6zgCCp_9A9*4
DBAKIZfR)2lZU+Q@eA(o!FT(H&qkQPAS1l3Erb8>_eShcs14hgb<`w_7@%-w`qS~~%DFZA<sM{oW6xG1T~Cw$R7aHrSgDkRS1_FOF7iN*6okBm2M@}^0ZkD1
J{IfxTnc{-liLz;n*o1BtmE=dR6iJ+{SE$K|9p_?m=3MW>lh{dqWddP_tr8SjAf<F)cPYXgUQDGWn1zcXh^^i+wGn#NuBq!z@7BYNb>>#gI}^=DtJP0kP!Be
oD4efAmk5Ch;g5mK+hLcPbavvJJm&75GGy8!M2zG*$L*R(g8x?loh}`NaJ<wZdic`t=Vz$xKQBan7!9S53>w)AN~Xh0uVtU|J#0RXT$7WCx>nn8-$u{E!{`A
l(bGpMRD19>~0GKAxOPx5uE48Ykwx|5n&0&_)V3q(AOULgg3|Qk>%nTt~(Hd<|Zuk&6*C!1ysyM65J2B+}0(|@2-V7k`TAFA=(?6AOaEWy0>T&=0SS)1yNS}
iK9p2L>v6<@W00z7f2Qx)ga9!5JF7j&E=6#Y*)RqaucK}oPpYb75zy$^1F4N#_8W01iJzf5TTv^bN)&m6|avt_}xleheNLl^^b$=`T-`%Ty?b<j&KBo@SL66
Yp&-UytrBcT}nQ$k&NClzJ`*dOL4wUy^>JOQpi9=Nin^L6xuC0^w~i?xH?X;$n$$tz=cUch?66vbul}B420OlZ)P2Z!s&3zAi?B?JfqxFcD&chg<ZUp)bg|K
e;TQx0Fg|Cp=Ue~!kC!szCUTRhMaqa3}p>XmMCnR{c$9Z>d-$BvUsz7T?^d0T%U&h$m4;7nQ0epg&pxyTtJJ7O>n$+;)Vq*l2E#lEbxJ!P5IP|X``C*OP8L;
N4tm|H~c4skTQSP?idI{?0@PzldiFyCJ9H1Y<FZf+Hz_Pr#^B5Z=%T*&5?_5XFy2i!Ut(Xds{UG#xADv9FOyhaxtIMavffKOYQV3Mj3$=4u~uv#A5+JTn`?;
TFp$F3I=Jd)-dGG22v2xeZ6qaDdwF)DB(8?y<dGWM$aIXg6Mc3(HeA2NrBEd1^e$uo!2W>oly{)V(EYiIFTr6bsN(>P`yT*^K0fu{)9%in(E5)bEs-3g$FE>
f{_`jNhuB-jwIAUpIA*F-WvD8{Bb*}NS=Rxb<aFHhWGxzN-cb)DB3Juou;Dr-siS?t=qh~a_2R&)R_B{{~Na3XdR@$g-|3S#sD4Fu~7OY-`yb{m1hn~%JMy@
pvrOgt(W*0`4NB$;#;z)U!<YKud<y*HG{{reEEl*+8>URo0P`*a|^f){&^q;=`d52i%V!vg_8usgx`Y!M=>dKBTH?w9+VRZxd%Y^fkgx=X#R%Y=Y9-B`k~-!
x#Pfx^v4Kp+zBtZi|<BXnaFmRhb|xm+sErozs)g$p+xGOnMA#rkjxhsUunYY%F}q9r=>KwxCc^*GBtyTlbh}bBYXl8qBRg)RY3s8vki!%{+E-yD1Ui#O(dW~
<2xdaidpyfk!tfSo6u&bMF~iM_zaUFEkfW*h_QQbngA(WDhLg(2B+3&`NR$%{^kZcO!9?<rvi(u=sPsYD_P1tNo1fRn=gSl3s_FL@d$O;eEgDS75+i^M>E}N
U^*D8>TQM;ZV;rHH8r-5Dm}+M`rYvrFeL=T<waGlpfTdnPoi0FVG;P{rBHxMjJKK0zWC7aE$Z>C@Y}inIC_D}^KXjvVygnCK^e`-(MgcfizlN@=4K@p3Unn-
lM?TFARls)=VuUMPjrFZCAW;3rH2J9k&<ern7N1z{Dfe#6_8DOG`U&G^ey*i-q~5$O(ke@FZ6N&DMpI#_8U0Z$PMgBGdw$tS=OF2GyfEylVu#ikUWUtI^DZK
O6Y@uRIUZyVkPrOyXDTioI6<UEn)4%dYyZ)fj^>})&d+HQ2m&{;M#XkT8P6}^Yous`@rGed)p;C?D)c-Mxf?l1r%$6l&5v!PLnEOXImxRXU%oxIZg6<%BN|h
ygI9D7m8ip4?sCcmAf1*m<VK?s(G(%6H}Ky9Zzxi47$PWB`FYcXVuDNJbr-Ge~QfiHL`by_==vA2RX_stV(99N~qQaCJ3mC%Qis5WNE+ymdL>5;JnTYYqQf!
d<5|v16E0v>=5%e2;ZPdW;7{8OWD3bSO1@l?{N(ie~<J}oz)M8$eyzL32Sk;c~G_##hVc!96M<y2af<`;6C11{c|b!El};2Bxw1pH`bp0k3wyG#3RW`q&KBA
b$-?$2H~c$?}h7iGcrs3SP(%{4`2FKG4imNzK#*cIvtB{5Y{#UVvv(6(1|0W!e_({2F+8=|M8B+a${Uz|H(MCOAoU$ZB{~KMFcYFl1qz6O>GXwfBQ#+3qtu~
*_~C|5f7P<)amqh=6{TRa??Q!j#u}{2LXkfloqdu;?JzeC<fB85fZBR$lbPn(=Y*7gclSNkRguDMR8eJ2Pnr`cr#?L9@hPj<9ZCpvyB2c9@mp?+qP}4mTlYC
YT0YcYuU>-mfcn@+cw|le!u_zAJ282bA6DaS>>6LQmnCi0b<9V?)Cr}`mb~O_L_W7;-*oDyD-BLn>X$h5@xb*ML8uPYPxs{xbS^|;rWNJF4qo(MhC7#(X|8!
b)=3ps?98_)nV@IY~-zV!R#2KfEoER<F`ABno|iQ67&yRbJIi{JQiq7%}>%!v~@$QT*a?1e*wlahTnBJmyHZ1%PuPz9qaqy)NIA+g~uI|7k5pdcCEDgKob?r
#D0|iLUwp4E@BExyFaA~{By%-R7-U^p2C3o9o;*Pg?!*Iz;p%fnO8fAtsxo>-dx>3JBlbMVg&AZaDf&XAo`ngxK94EfFS;mlMG2oW2i}>%_;e5=f;EP1wxK?
O>8j4)1L5nEU7XBT({i;#^A;lTTWWNX@(rn-5*YK8?MHdB*qiq52?)D8Tju78ylw`U;=^JUV@yXQv?;l)!=hsBHV@gotYO)jd(jXW~5h!b2<nH9?aBI&SB6+
20?#6RZ<nW-V2_iVEz`diZM@LXsV93$7OwEQ3IIM33jshX9e#y-LcvvS)PA4`pD?rU5t1QQb(h;T1s5Rytx4TUWkjl-+_Q{m0okOWat&?tApfJhIu5r{phom
(9^a9Rdxojne~iMvTu~mp$Ptv47(IWrmLJVMIxU!;I!e|p5fVNVAI7BApTH5k_9y=u{QWh(!n}=CY3<1S<&5=_R9Ac{#pnO70rnLEQ9&&e;23NH0~VhEL@+5
>Z8a&e*a8bYW6XY@o~83Wj3RpsC1kC9B@!%gomt9sDc|LdI}U{o>~s$l72;STl%aqFQ&~BWdtoJ&<covJNk~HU1uS^AJjK*u-m=2%#^_~PSg@TAbElK6|!X(
^UIGCz`;NeDb!jHnvIQ$ESlvRD4)QK97}eNSn&LoN*14jN@y1)0DmoiC}91wX~I1dVr8n$MQx9N^dW7LYkVHidt1XAp|CIw9?^UKVh=dDa0&17oF9KO+jKCN
Sd?9^CL@Zle`HFE!~ALUdL5L_rF)$L9D=;Yl7SChAe{v)|3*nh)G2?kvQps-E*#{)44cMiv$eQXL1eH)!3r36bgdP9CF%;*j8f4WDxMl<T>MURZt_P%WuUS1
{?)h?aF`NkA2*GsO!;Nj9++e{%tBc0iwKk|a+v0muXmRTYl{l~@KC^xK+|23gXENpThZ0<wr~5IE+9rY3MT#EzqHmOLn+?0j|I=MfTMi6FVvJcbi?Y63qe+R
BP^~sc~qyX<m^*6pGis#HbQK9fkFj4cAA8ro7%V3Se&UPgjuyi#y^~|>`tX8_g6?&D>#YGB23c*0Vj!l^g)!&JCiH_y9sRtE7yS>6LQuG1iPbJTpbl{hSu5q
_A}u0<4lxo@)&=bqpi7qae%KAWdI#3V8#+_sYQ?^d5YKAA3}(NApTO2a@%S$2H6J|m&>ONk#}kwG0&C%+}XfGXN1?n{9Z{y(E=R?IEGlXZy3A0niNoW7OpDI
XH?uJAqIn*T2%iMVh3)y>Q&PaeglsGX3XQdRB$rN`-R8V|5b^VUKp|iuDt~TT|#=Qzf<;G7bOZj*r}Yn*jzwESB~ZpJ9t=?bDYZ2z$QIoFZ)S^7fIFh<?mP-
Y6H&R<}UVgueB6mI&vqG>AyBsP?r~ZDyp)z0&G~Wk<8o+%J5IXrBDhk-}ap=ST*+$&Dp~2-{<#^e=>n!MCcvMM`I1E5*+ck0NhY@N_9*6c^=P{*5rl%LXjP+
GKn8w#kJDkZoQC1?J4>g7cm5gzm$+D@Pg*q%-Ve^#WP_6H!?&eD-MU9vynzTr04o+omBe#|0YxZhfX8Y_9G|NlbqgtLK2uGStgXFRF>BcOo-jb2DqP=H!+U$
_Wy@h$Uhf(<W6;y+Z}i)L*^!;Q|pz6gC*hNFg_4hyi3UBOx%hff+1AFB6qweO!2}Bd%wY<&0gc|uAdH$r<}rh1UvcOJEDEL@8)*^LZ?mKmep!6Qp0?ofBb$6
B^MSl;2zOWTY9_1+)x?i8JN)FeG5RC<*V#pV-;fS_<}nOGfNw7t~?GJhMk-lDwZ&bN&dm{<1ZthkihUmnuq(<OQ&kiGJQDu2{+Y{c8#*IkYtIL`ug@)8wr*p
tnA|^0D=xf+iF#r;!I+kps-PuZ25oa+8oUHq&s;ZRIq{)pcA>|FA0&s5D6V#Y~UZ(-~Ei+XWXUiG>p-CekumId7+T}xn(7vnAKyxi*Nv<eIm&J3LA@BHym15
oltktgq6=Ydmx>}D4JGOxunM7MwRt?20$Df{?raU(gm9zhpERObzGjv+0iI9-wM#jj&Q^r*y8$=(wV{k+h0oJ6@sYNYJ8%19UN6DdX68f?Qcbs#D#mFPwLVR
hxk7blZC%e0+3E`_-+#}OA==5E8)whWGx)Y4vW+ozHye{s4Iwh;~+TV{!fyqV8|2N@5TyezLqxS8PT4K!~s1OPAs&zG4q)<b52O#bZ=I7%(oqY^513e-|7+n
k{Qk#&vW!F;i(GQ>>@gT?V9V;-tn!bB$}E|Bm_Y$QsT{%3^;$DPsSdqKoxljCC-Rlm<6F8x(o3)$SG`CZ>=SovFZbmJSgBwcWn^zB~6i{W6bTUiI(774gs%P
7<jJFdyRPN_rH~91CW`{uyEJdpm2V<Rf$~Phm;ro)o~J+t?@Q$()RB~mJ$Z7C1?YHLMyEkf=Z<eda_R5XBeSnzXGFLw_$WwY#yL^`R;qUf|IrMso}x!<Fg(N
a=$jtB*R*D7UMs(X?fbl!9qp6N?Yqu)gF->(uV$82LL)*Lv243R7qRfYNGyJYo!xHuboUj4Cj#UVBlBkP%W0>-@$1DU|K3pX24ozCRT&bq;O1lGN)@EM-ohi
SZM4-Vxm~Jg2jGTCL{tF{yu<s@IL*F1Qnm0wJ77+@Uz(Y(WcUp3kBsv7WXed>Wk_pMO84Qf<zkUmBNJ`&6|~>ksl?-uedFb8`E`nf+}JeQCu%nTq2o?;LrPC
+G@4dZ0LDuZ0GAzgb2Ho;PtiH<qilD9QN7Wtdy!6sg`ZHUH&h39U!fglm^qi$jI7<db404JYv*CgOzec{^3zYp=kX6IBo!vK?F;vI4GKd&7CM|>yf|hk3onV
{pLQ0eK~)!#ddxt<?cT((P`Bn<Ny-d9y}2rL3Sy7YeI@1Edue&7|&{-H~K%aBw(X8)>|?q@u|n$0TL$NZ#&O>J9%;b%z^oo2IIEDJS2;2hpoj4L!ldT8lR*n
b1Op~2`oR*Vg~o#b78#7uysQrENnD(azd?9Q^>)FRQ2%foy>Xa&AZ6e0um&8m=^Owv2&sRol#ZvYbSFZ!Bq$*i*Bd_8T$VAcn8DzeoHw9GFT!a-~B6vNz@}O
MT>bKi%RBhbM=B>BHhBsr`mgwzG-wRi%^^O0wl_mrvaWt_;6$UE3=WvNwbw(g>=wlb6bkx<I@^kFpH`Kwd>p}ATj5O9#m1CGqbOrd8i@K3DD&Y0>U&MZcl7P
V5sg;ulxH^Sh{6Vz>*-Q^m-6VBxYirbs9~6cI5GQrb;7TazQ?<VYjuX*%9K3-9}XdASuH{_tuVI(ej%cXV^)K*W)3(a49adD9bIl&2Qe0yiRI2{C-iPf+cI9
0{6N&IRSx_2Sd>=_xjhljfp~oueffU?BUstBvL+MtCg$Y04eI{aLhorY<pkj_Gz$nXXQ(gCA6^Q_+lRy=7VSKy1lFl@hLSN2x5r}o9i}du*3wxt?Ag4d;tbU
&b<G+m6F0hOE0`0e#ZJSsn>Y|P707j8q|c8cO&0UOI509Y$Rgh@aoBxH(&qqW8fc?Y(`096nqi<5e7)=ncE){wbS%V$8nJcnMsF73aEjIRf__QhsAn2=A7OP
rM~jdeSqZfiK_e18gsIdIaFF7hx@F2Y%Xz#;2oD$T!5s(oXl$RXx~8%3lEl(+VJb9=>5j;Wh|4X-GioAHb-|xMu-_l5J^{uOqp26@xEFN@_^JGE&2#OQT^H0
F4Wd_$@y2UBo}SJZeSM~?PZFYUuXq6%5ok~A|So%O&2(bh;uIJM4_(oiw|MO)SD}o==ixB%#lMUT+dy7ivQjJ0c2i~o|7^94`H=E1D4-x`^?)=K_^$Kamlzz
sLkZi_hF~hsNBnB2w*wyju-TbM?}h8Qv2u{p91gk_dw^!*W@mkD}3|RNl{7VL5gYI0W7H@2^O;C_A;5tn+8|-8X-TW;(a@Lh1Z_{CC$CC)h*tHF9#(w^{?%J
>f^HLydXP;$&E&SH3w-?-@b6GVxWiR*3_)(t6061Jz3i~g@cF)(3`O&{?ndFcFd?gpR@Z39q`H*DA~*WdkcL4UJF`}>gSY#Rh%I}p)z5kWaQtnP?4UD8QLI%
Yh#mICE_JGcpbZ&X;O@b`v`}rHx=su3hk+mH^I<cqW(RzUawvV=hV><*W%4SR=3>WF||2sdHCrD)6fDQ2~1(WC#1g-UMAU=stuC79P>&I;W5gFu|-8P5H@s(
!luDUdY!NAngR3!K~cPz5Syh8o4`_!yR%{3csmqCPwb@zqbAga^aWb?h?H&3dKW-Jg!raXQ)p@g0ZU6Q)ekkk68E2-EE-2TNQjq~mzlXZOiKU$GABj`Q-nTj
=|MLx>zsp?_-F}dvb~kjdk=G%LSxGg>|Cg3ucbe+E}*a=fTGCQqv*&g<M-hN@j#sqT!xnNnP44r5O4TCfflKjx(31|<s+510E%&D8kG%&m$qQ2PjgAl$@T7a
jVj;uuTZX8YtQ;dMd+kM&s6h|9157?<F_{ja>GH~w)>)d4zLIyQz=rtU`fmxLz%4{fBZ}*wfl%!$XW+ba!D!z=RJfSD^W^DH1qrCZ`{AjEfoUpj*Z0S&ls%+
psuisrW{C6!ITL@auk1dHGliaIKop)ce<fZGU-O?;iD;$tQs_gRZPGTy4~`Rcz_D%N5+JZq@Q`D{i!|pi|B+{krVGLc`T1wb$yGzi!zFQT=rnR_6|^GNfjP(
({@~{KDP(|pYPdeJ_+%|#uF*Xi=FY%UFr$52P~W}xdI@FWorCHR<U~Z9+iB@Sd78B3pIh%IN{)JMKWv%GXe!&)|?3>uRw!6FMyIy6+!RDEsQ2u*+AAUpJjh~
z_-cEuZ&ZW;?_!=*po1C<3w<qZ2%}!!)tz(QadX%Qf+iK58}48Q(3Lmk>*rwj?sZ)Hgw~d!Gr3W(+xlc32ykpRKHTfUT28U9eQVTcc(#}RBU}31d&bqBeGqm
h22k9406MRsS55E&DTZo*uol0E12ooA@kH!7Y%0`J%>A70*%4<XD`2xOU#=-0JWy;ap#9`kMUb06J+X$T<*#!QWO&V5H(R7bByPQFhlMz645o)3D796Zg$f_
4m$bXM96Psql&p+Z3WBMtX{;j+Fm?g<<6kN?}cL~3<8+ek8&t*Y=2G+fD><@)KiVyPJSeWPf1^G<!_bxUNFeI@a+8(q^b<iQ{IeNJ|}{K&g{O(J%M^_mtMHZ
OEm+`fU1vqu5bf?tSbg2lApns@iGl0--$RCFHKqjZ&T3jfU;NR21U<|<rt?Sl^|2TKDKm4k)60WQpL{yHai7W3Tcek(@x2Z*D^ZAteUAmJv?a@e!F%I$A?IV
B2?t=+-T2<2)0n9b4YIwoFr?w6LN?lu?OK4_OGvd_bC)lv1eO+d?l-OJE&VW3ZMVC<6msI%zRq|3xCmEUyB4^^1)v72YahDUPfy|extj^f6PE>H_`kHSm>IG
1hy^hrFPUvuFd+WzU0`Ai<o{7DmguEu|0iWKg^vy6|N7NOh{l0vz+!;JRD0Q@gpQ3ZJ!CdOTLI&@L=ZhY8R4lT45P07>`R5lt%X%upi8;+Dn}%Fw$4KG3gqZ
9j{J~9!PWbon5Im=fvlE6ZMZDty0ZU*8mH$fosR1BT9pKpd9uHLPM~vA@2Xa+9vG;S%pSms@89H^ZL%AXCQzKwumU@g>F<~9@ZUAkDpF>otE^df)BR!&6*h?
$lN+syc2?zN48DLGXRScy`r@0Gl)(jDWohH_<jx*`=L~C(`Z-C<|t)rb=c(1=EvtrCWj}$ViMkM9)xMsKlS%i{ys@DT-nlRPb`_A+2713g@gnBI>&VL(N9!0
LIGQR!pom}ZdG(4o1dfjGcUeIjm0OoQgwed@~Uae-9X5%kk6Ujy7)H$Sh8pP%xy`UL*0F5;zReFqQ8-N5Ogkd?ot~qG*joMcZn0WdgEbaET~}1r~(!CV4`#~
N|U+y8n{_RV1#h4p7RP_6jDVN1jnHvv?zTNW5<>WSiVJTKCG%(uj3@Y>eCwox76ZP-wxY-;Vffz^!mLD;{H1VZReXr7!bri8jPZ5g6p@B7O(D`+WpFksl7Yc
IfjmA-k&3bNzVi|Pb?HI2YsP~gaM1^g*o=MA|4BKRH&snwWqdE>4BxcefU}AxQ|0ifZXS;dCNOt>dYIkWEh#_+Ff3vQqT9JBXi?vELz;XD`*A&Okt4B$)R&&
XB8z)^fia|fMq~@%^1$=I6W&O_1x3>=Eb|&qP`=dy<g=Ql!Xh?fpq1|%r5}xcL`Wtydc5!p?!q)C2!miyfG_enutFa?JlE)c;+8V=UalM8cc&bxXRez!B&nb
bAs=L0@8XQxuWIk^eOVfp-4fnExHNjK|c?!>*G&1OSo8xa96+@MP&6QCK8qweLp~lxcK@pI5@^vNR~|jE$8!hI-D-Hq5NE7ixu<+!1}kh(gw`nLSxNwGMHST
%Ujk!>HNLra2h^xwqnkkdW4vo@M;S+dH`(xnYrDHC@qO3fni3K&bq$&U=_dD;-c_#IQ=fO4!rGHR#e_~m6r$t*v>68PWE<<ItG)EiV1Rcj#T9O3!8Lr4XSE=
$E3-{kIdTql3;pk5ec@mkl5%Yixr$h7br=5cY@?HQfA%6KG4eNa@c(1m=<a**#$T@5`>Oi)Bj^Tk*tJoRaI!aFnLW@X#aekx|_b}D-3lZH6RmMt&d?nbr#0*
%v=&80(i-Z@wDP2bjn&seZg#LXDo9O|L%?}QVo;Slb1?}d5ZlPUd30nGFt#c+2s$hwW3mqvyQ8N2{yB&?)i12mU)G=Ux)woQ@y=Q=n5Z|az&X<D}bSCpXMOR
4qBfLgnx*(x@?svkK)MhlnnbxPk$1seBdxu;&BxjxDY@@0%I6b1Z^&LmEt2hi!HI>Iqe2ysQmFFDuF_SFckxjeU>?mk9EZ~qs+zthBYM`ZtGu7eSWru!1&%x
z7@xj*Ta5d6+tg}kIlO7gJMvvlKxFjr4hhzu;|i-JLfMB5|;_EzBIi@j?bb{rM~R~*Q3~e2&XF;G|Z?Z#a@-j$Y2alCk-FaX~(jNj7-Nw@BhhaY)JNT6tqV@
z~eAuh_YV{d6wPPX!6Mhz=)S5`PVb#uowxAB1PY^Bop}PSGn3C83hK6n@UytdXN2mE~M<SH3tEVnj9iq%-!8tfs*9cz5eZ9q|B*?kLf)IGqftVTV3lrdno%N
?mT)I6$%(*DX8JXFpDj=5kwxq26jw*H^I9T7Qn2!__e&{3W`hlQq%vFSH>kb62Jt`>S&gC*g<xtR8=qp{Rz-n_06KvyNam+MG9kl%YXey2w`hYvS5w@OyR_Q
^?_pNOLr1NwP69h`<(XYpG*GMEk)j1-7~~OJaMdr)&py%km{&l%rw7Irah}#K92e{OmO$~f>|AuoAwS_?&1A)dQ^hxuz#f&nQl(Ls2#updVeP@=Ak37NHVcx
sUs41^oZT#lEU1w56zjkof+zOAm*#9%26S(KoBdm7|&Basimpj+8v78DUaOB|2{}8eV4mS|B?r#L$sT%N^|nyr{^7*q6lETIwT0mIm`O+q?^=-G8)7$*<2s?
K!#r5vY13{LOtnYo7G6NOzo0C1DK3BH*K|>aJd5R!dpLVXDH$9<t_HahTBAGrh}zyaQxEIcCk!z{X;i^>3dQQ=Mtjx6(_l>3u=&FKg<!QC~KB7hM{?EYi2?i
zRpk!#`+*VJpq_Uic)7tl+uSo3dYCk8uJhQg-UoaPSFmvrqU7vX2yY2|3^`gKpt;Ccrca;4gJNgs(u$eL&Jy&cPWe}X0)*}TXC^)DP$fdaOT}s=bz<1<s9J+
VExo}y>1PdKAxzCV<cXmXqlO5yKDRE{gvfR{>RUrOcy%k27f%N*;)YXb-a)vWE&DAaTc(MA>YNn%HuD?Qaj^u;x+b^*T8vhM?^M8`!*Kx1mH}Azsu<Vmex<(
5V>4Z3j!@6D2x4hXL;G)BrPMkQkV$JM0=%EL_@(3(hBXc)^M+YfyIzT?QKPCzS`khrx+P$lgC3ZbAtprC4HLpRZT^H3YE}jFs6fq-qKU9ta1M`75Ql{9Kp|7
*ayxtqeCjB&V<)W7pq3#hc*%H5GH)**#G(?UMX5vhcp=ox3)ykM~r)Eb_1bZW1|nho2+Mww^dc*tGFfUY$*yhBA^>#?Trg#!VnL|1TDX}c$`(I{9VLk++pKR
BFtpd!TO+0{7j;=79?l_Xegez2G^j2>361IabE{^Iq~7z=2ul>J5^#iCKTceG}b|ud3pJL@oH87>ou%;iJxgZoqBUyWMoQ_Dr8!mzXd(Fe@64p@Yw0y^m{Bi
pC*p;Yrg;*x*0~Ka0>D0@?esES`1~CGeF7UkESyG<JN|&3jX=*%64}EHK-WTNEr#NVWzTLXBBmg#CAh_ia@m#(&5xwuG`zj`LyUCulxiFrD<`O+XaW*U48)i
gFwcHObaAxR!B-<=<5;E7KdU{h>hfQo^tvnWE}33nU7K~!RZr3<}IK>sPoCzy(Ip{Uk(RP4J=Ng!Al#m<cw9_b{?+FV2bBxY@0^F;8Opg5;9mLIMo;GtKy}L
!{U-pv3(%^dD|nFfDx?9=CI9L{v+(f^*h&O7)>9heKDYsgNnVP7dLw8t`nA`jL&t#9W6%CPR%r9U&LRswu6cZ3ucR?9m}JcpisaX-MzyyuujJvCGGeN@8T4%
Rl!U-a!Liq=_{XtPtlUvTlL~}TEm}jf+m2*Nj#^MJH_7%S#*F2t}9bydR4Xiq2ky2`7644OfY2!Oh=7Bu`EJ%Q4gSr=^dt86(MHHenb)ru>Sbc1Mk(i&0+BY
reooLvD3<cRTNhXW(OtKj}jHEsjCf9N%;I)r77J5$PgYGMsy-kmT)I`MOK6rk!BKf5NP1Zv%f}=4Mzc*t#WmcT+@DCwB3kM)zavKzoPG|_Tvtontpe=ty@^F
=kL2@cll(l+zUX9{OghHAAMghdy|ottmtrcVcfI~!^wPkAjgaMYr3-K!MZn!LNPguWClU3(qYN3m#>oGa0h5Jh}coy(M422I`<ijOU_5Ul>a3r?ITbZ%EKSy
utBo`Gy%&o=KDfbN={f}>P4>cSO0`l|CcGB!7DAs@7)0-fBspVxO!DYcid$GntbF2>3qSQwf4O1Pljr6E{uynXuGZRv;VPBN|=VW5{){$j*y6cv-kp_8NViS
@nDn4*RA4Iq>>MNi@@^q+;m}~U{YLcIUpL3$xIb+KFV;FJ)pvaH6Qm6=kthgbA)}kZfns%;#mp1E`;X|S7vy)FPvkqYcbXpUmT#&Yp9g~E$1!i{77umG?3Ly
L$2vfW9jyFZV9TUi;Fh#L!NmB(knj#9E#MBiK%En8(KMB+LQTiwy_XljD$A#NvV=&ChEr)VHLF1z*${3S9e;y4aG@5LXH61N3T!~CDt4o5dx;;&vYX;hjQBY
Ko4sVJ&VH^(FR&cJ90zZ#qSJ8{qP82odthd@8ghd2K^GjfRU&`kd}n7dTbK}AsUMJ*aR=F6iT*iS;0M*M5YAj-_=FkrAM9CoFivy*Pn62Ikv^oAww&cyq#)G
9C&v3YbUiZmOXQ1$&$dD9ug9*R=|}-Xk?-Qsq-l`aoNluIEwmLgN;GsexHzuMhrguTaBsX;@63V|GC0`TeAsmP1555b8BV$-%BRrgwN03#bRiffikrX7FI57
1TctMZa$pEhyX8}WwVj`K#N`BG<SZNz=(%-)k931w$n{=cR-7=E^>=0Jl`H*gD$6M1#l?JA^wQ0VLO?%uV)i>=&%+PgcP#H>>noHC49Izg982elm4XQMivgJ
)c((V;zesga;<^Bm9Mn|0wdJTq841+lzW?KM3tqO4Xa$!_J7jd#YjU4-T)3AefX)s<5g3LfMi-QEXB;ELfcZQmZI|FRrVP#D|6A(lS}t{+TN3SL<tGZVdA2G
B}0e^{X5*ui87%o=vln}`8fXhk%|G%QvHPp`}bGr@W36KjC#u)fWt1j9jr0wZT=E@DWoc-ZEnYSe<d9F<1^~)(K3bo+DI2>vB~0sbMo|j4sf`z$)X@XYopH*
B!!tVx)2G*dI&g^G;tVMhTRXT)?tu&?2ro!ly30fq>#ZJz9>DoDGfdP%BqFl#iV;**@g>ZnL=AdYQAaBC-0VM!Nw!+%H!VYMk)*7NamhPN!pkT9Foo4$*n)>
2i2+nUThnNIn&H}K!khpz5c=D%jB*kc}2ScIO@Jqw&|bWBwQex8+{#Us6DqWi`wFuvjZBIuKo#T$NH6QGg+c}b3s^D6fnoKRdKS}&I>$l$oKzrw;aiT&3E9Y
=RCWpvm@Z~LUfX#!q!!Xy}_r(SqX3gwiiCRc`>8x5wiV{af)w8^6E;1zlyc=#`50`$mp#9{5FZcy)TIlC_+R9bMo&~hX0WM)&6!|)i+SVoWsI*q>nT0eMKVP
h@}iG8B1<(EF??~!!@;Y1UMtk#vKi5(#I!(`OUBy>(%UF)_WXn&*2t=^&X135<wZ}6e~w`HcF_(8G!SOc$1URabgQ*1Z3jB!T$X-A&66N^N#r`nS*rp`dcZF
lx<;-`I`AKIuQtBjUK&0Hb~r?|2@2VeRT|4PdKzT$A@(?N3zWA^@gTTGNBRl+m^W!F|9OH4d6Jxd?TiiaYBfH=08fd`R5=-PkMe-A~zae=xAB0>S|k3oj02O
jfU!N6A5r)w5dP2-*s=BTRaPhngZ!uW@`oY;$wq*rapeXgL3+9k3J^Z^p+8f9^MIXYC-?^XiAFRg=eQ7Xjx&m5Sd^oeA$`7raYb!l}*sgJU1e;Iq36B_RTH8
S*wUAE+E;_y=j7$I$s?uS62~ri0blgvZ|{k{WTiHHWy|04PYc_xqDgR!CV-g<q0~!&42T4sAg4DQP2~Lbt^S+hyMO?CyU=S!lNYANHvGl<evA&4&W-Jr%(pT
)x=Lp_^vXYWM7^Z97u8XIZ0NSs@1VYEyJ!k(hURD=By{uN&s$t&na;8mQ;t{4uwPiBX9JR#j6_GE=J{#RpW`}Jum#hwhAWfr={xH@?C%jZ}Xa1SDZu=a5B*^
;C{Q-TUOq`$uOqzi}@8ho;9KSyRMb>kSyGHO@tZ&%nOoWgpQ13rQ9<V9vo!?0*<ZZ+4K{{Shm~D^+8kNYj!qfn54?hjNkRF06s(a#X+`0Z1)CDEIyO9>yNc*
jS=M(r4#?Q!OwcDsn;vz?FPx65q+W$Wnj(#iD-yGr(ujnMRF$)p0czlkdvso;9d6wd)LxTfRrWDkZvq^$k|ZJORsqPzt?QaFQc^$dc+w2EE(XRHAC*DOiED&
^=n%E@N)1&i=TtJ7a0SbjBYk3CnDe*ehA#zPRrKfsefvBZ3IcHSUka^+|W$24SuYT9Eph$Ozl^YN)TR_ANB)06!SPG9mj5J8%Wq*nQ-!HTj*u1DRs*1Q^SC@
qcG8a?ef*-?Ln710U_qV|9)7Pj<yhY_qk8(?@_l%(AHi1zoFsxlJ6Lg{y2o3!Pc#v78ZTT(|Xk;s7PQB9iK5(^>PIJWw{(KM!RN0zeW@R`bK~J!I{u^71p%p
lEYmZA&tYSukJ=4@G#L7JC){V2A56U?N-rsAXVX}2i$j2`faYGO#VNzRC$O!2u)LVGp(0-<$#ABxhWUBejhb#JXYhA<8tTZN?x8l&V@vzQne~*;B3*oh3=#I
iRTih%J2+$IJ2FdpF&CeDa@&brKdDMQ^|PcS?P51-hPf<#-=Zc=M;5?4c=*Rr562AMh1I$2Srg!<u6nOe4i8_&Oe<Q5hB_g7i?}f{Bg}a*?Q<gDVc9bsZH94
m`C~vcqABy?q~zIaK@@2`S%CIxNOZ9F)L1<vR1>Xj51ao4llP)LtU(<UGx&Z4}eEie`;`?oMy~ZtV@RbWaMnVpWnS-V+Q{@w*B(RP1nA1^SRvF|4m%?`bG@}
>@lOZa0~}J`cm>y;Dzn2%Ae-99_sD5`K$af+WXa3--yVFqEJrJExbp*Q~(}tcTr`CibWbdxA$ze?o6Ba&Vm9Js(OzX@~4>V{LrT#&`?Kvc;7`BV8uYFU{Bgw
@gN<v(1!Jm>_>Dw+g0F!*;aSE_P(&VJXelcb=b2{H|N+m6sWU@!5Z*%_RyZ8HE6H~IJbzVA{=yQ2D(cAU9yXlH#ZryG<S{TGz<dHU*7R%=syhup40Eb1P!kp
mC|tU>#Na`cDV0n)`1+F*kB%fF4&*Y(Qux+$PEZ{IGznV*dT~?1~hZC3bWBIzp|Bu2<qB#LbCWei)Z@#TyOpGWoPq9w0^S=pSOWj6Z_dQIlyDBrh01)>dW&n
u^TqHQ^Q?aDvTmm8fmk1P`PL~mw#K{dgPst{^b>Hw;KR>f`swEDc0gsHKk7f5WDKO4ekQvrDum6GDtXMB<URAEeq0q(kUee-{tYw0iJy9WlTtBO{1Xxh$->&
$L++T2s$LJQ;q)LX{--q!x~TX4eh!WgmI#;lLvrjguuJ4o$|s|zLrGiR{2>*?kK}=TP$UyTPUchypO!9T`@nS?^}>JvQS9|5B5Cu!bxj<BOlapJX4WJdoPo+
ZDsO(qv9(oWlFP&FIZ`8t}A}kB`CS*FY5wcI=LroF4K`QAuC>)&r)vy(l?0hOzhddy%}nur>u$+0~21Qm|FDeF3ltj@H(ENLl!ZFL=xVd75o;uO;_V(;O)5T
bd#bd7P7*EeV@$6pk=UxTd!1V8t^V|)yM0NOhNL4y-cVJTsl5Q-I^uhr(a5;iG+XR@ixEWhoVba)oh}wCLtq$eZskiHrH}8lh}Z0A9i9S?<FYh+k8@zIyKio
^Dm2NO8A0Cl?5p`LZJagCBQf4l@9#UBuW+@sBO0+7|vua+Pl(A6_ObxjV>OX5Ry4}ty@Dx)q9fv92f`qz23TfZZ5RIS%2;qRrH>i+f|snOQ8+nIE$U-!*=OB
$S&TH(()mzgJIT5uxEs%CY|Diq;3dO(5PBmYUHi@Y#1NkcYjPFpmM`W^BD5B@!G@Vkf(Qe;ADr62m~H-n6br6o8<utE-@{VJO2cWr%bUKkiLKJ&EgWtC3wAq
;z_|K|B7E^$D{Rsuvp)cR)Q}I!%Hytv=J4L(vkUHBD+o`ChuMbqMRn?jSDruHMxg?$_Xz!8wj9uaEBb#kR0h}N&S%a>cX&|MtQbqse-kIgSRuQ-FPY>c0rx}
p=p}26Gc1!2anALs=allqVs3_SR{v=3!+!+RZD|9Ou4zW@u&D`!lsA+KpMXq|8ZX#upog0=%E^P)ra2%m4{xHGzkc?XX)r)irIMi0-+WEaxUTLu;U2#*RqIo
w-XKz`vL*Xs6Va6m*Pc7TbnW}jF1v~nEbuJVgH7RuNw(0yzcs8e&_znqNM5%wQIi}0)h`%(4);n`y$2jP`Z_i*l1L!P+3#|Vw~uN;nqIL2UKU|LNvktTcMWI
>p8|o1_yABwuxL;)#RPYY)<DRLUKQ194H-qde#_}K^JYDah+q_KgaJ$b4g&j^qZ`J0DfqH;+umpvDX6qq|untWaVrnW?<YJndHV~U5r*?RUi6>-yu!t6(OUQ
Nh=T_S@QpSen{jGa9SyyKnYu$TGE(M$~Vv-jgEp7#|3rb;k$H+bRl$D9t2z=qksd{rl|nPhTS_64foLPqTeUIun`@1*2ZZMD`t+l9&!ppJ4JnQ#!fCBkLkV^
K!ABnFABk3rgRhVlASRO9f}*@woMUTSu?*_YsZlL6*nQ!tW>i~)hLjy1fmlN@I^%AZfN#3jk2du(`B66(=tm_Hx!8LNGvp^2EG*9$j+f0@QG3KD1eBQa8bbl
>2s;ZQ*`=@BHYG_B64Bo=)sSdn&@Z8t)r>q4W(pcFVz73W;@Oi{@O`i4<Mk6q`c4zF<n{s)<5~t`KKG?nvAFRwOu<C>Prxs@Uoi+$0u{p)<j7%eHX+W5O8Xg
k7?czH1lwbI!nD=jY*atS-NK2^$ev%zeo!SFW0CU4|$75W2PGzJ>!EQHW<;w>UNOcc3xawbIyarZ?Y;0D1w`YO$8w=jZkm#QFnbg@~J7q9zF%2=A<bC0an_I
d}l-gmVC8KM>8#os7L<!j5{)al}~$*T!=h^_a?zft+W^pWr;bSS`ZKrpi=xz#~Egui=3WbL+4Vy96}x5Mqfd=^!c+NE-HBj*RS(5zk-^QCx66K2LxoVUo@aP
$2avI1uuMBr>8`|Q80T!AGC9ROqFhpUgoW5xW_O!J(T7gI#AjN0{Y&oXzodT^o^cV4(K_*CL@TS4Zarha>Ol4xJ5PS=Dr!VSd1ZGbTQ=AGKk^90oSt72-^Li
`zEvHRs=nSY3{4b$~^7f=1uZ_-z8|V-V^88vxw-Nh{!veS`!E)wy8anY%rv4-)-9v3VO|S&(GhW)MYN6puSh8+7#K7LN)rC2o!ele=)v|2ZB#|n@bUzS_fRU
x-%e5?-Zz;Ozcj??|o3|*>#`T^IoD-jFKaJ4XICTSkZ@pz#daC=<kFzV&wNO8o&6>TWJ@WYqL33Bs~ccvr4;v)-PCT=*Du-jC(!;q0k86;EP+TC99u##@E<m
_|hDIp$&WTQuBxDks{9H%4z+rf@IS!h-ETII!7)qMKK_#_$0qul83QFtQ{2*xM+gBZQfBH{q8T66LGlknR%iy{wh1_7Jd7g;%dn!2nZHyFNF<*{uE2bO?^RF
{YysRZTTyQevQwFIeEAXUBC}NMNesbyl7Bw{ugQ&IADUrK-e<+O&wdihd75o(u5&+L{o^be9d4o*&nbr4OP|o9bvE%miM5lB{&D~{r^HQ(wP$G?2R$~p~C2O
WH%;KJp>(Biq-F!Vj#JWeaA@BhI_$8C&{3qr6fxn5h$7%ddcz~e@nKxR9+wd(9E5%>USRByuzuyVhC|@j3f;>nMsgvy*rYDq{xo|3Ml$VLo^0%iY04^l4gs;
pDb}Q(MNNH&biZTrfQUnZ7|7&C?gB_jDPThP}#@+FFMpKicG@;H7|_D^W@cKY0a&k6e6uj1Z<&fYNjA~IIJ4*-d9<SvXXxjX<{IO3uw<zH}&*ru8T6UO6cb?
5w>nVJJlw<cxz9oqk9UA_a<^h5%*!piPaVD<k<Q^0b`6TaA4w_gM#&a4~LFI#0@)m<*Me#URow*G3V8o{6&7kjW6Rz38E$X62Bs#fQ@udN+)eNarp+7%5$iQ
0$K2|?HLJ~iH&*SSlSn~A;ySpP2+wGztQZV7Jms8AD+v?`2&5iQsjRny{lvC8Wal1A?W-eM6`VS?Ft7?nqhq-&!^_J#+9|~t|N*JE<khke@hPAPzjNr%*)dG
qa6(-{~S>6K`b_X*?YKGWj$k><Q38U_2cY-%zY;TC=hAcw$xs(M9$S^@hDZaaJr5VptB4<K(YB?e9%djkvC7JYwQUN%oLHlIuY0a3KTrWJu$eBwi(y<xWhVQ
<}xSs+weacCQkI3#(SODWqZ6|;Y6wi8_bAl?5#Lazy<o$1re>etk`};Occ4{ZPe9e(}(mO4^d9br)wAs{-B9m3wsv0EgaFRK{eMXpuh?HxCSyl#9ud)dU4>l
4jkYkh)2+GyQH3q_Yh0->3}6_owuK@_<jEFYHPU;6hy9!N#b_>m<0k{0Zi#lWsa8^fn3WGJ$lT$u7obrRxFNN6>0x!D+CD$qm=ki!3E_dqF2-#+_T*xnadQj
>eQ0?Z4Er`(h?Mt-W3XgS#_wtp8Jw^123Zuj0a~bP%zt*C+mB$In{|1RB@@nojVbM_rs6n_)3s(F(-AJt}5=hXL%@rMi{s|M3fgm!EfOabY-)5EfMQ~8AKDt
p^ZNx+jY{yHPK|^X6bWMsXyjn_|4_J(;8#LWg0CAVv`AjJSb|oOJrSB-rJE^H)3FjVq0~+v8~(8d8YdFr<326-1e}VH*0L^vb!BLIzWMQX!<yYpS@tYS8b<;
b?B|$bn^ACiRzc6IMiO_lAFs4=BUzd&v%<Q%+Fp^(Lh0T3**Kl#o>52X}Qzjt{#?up_Fk+&cLafStI=5+LlvGz3ZCcaGA)`x44(q0Tfi<851R!Q4NOBe0}#4
KIl@Pc2{+>C4Wnke^2<QJ|xZ{;SVB#ZwqIep)B>k016f{{LfG@YT`}@<m7pv$aJrbTb(gVQU^YvsMskjC;X8?=bUlljLv_W+PN{*@ZdtgqY5sLkTE(7heMnu
HruCMnW`oV{snnYlAz+TF!D5HBIhDyT!VylgZ*$=A1LH^uoty+XnjOeRy7Vd3G2z#*B<SHw+a;h?7L|pe=CRqb!<=tgGh7m3M2(nfx^(*n0s$Jq!-E(WR}Z6
qJx=fj09QI&iE>lENc0_LH%P<TR=sWiruyS$H37TP<UbUY)s7VE_V#r$z85uXA#P`N_lW0sw1ZG<39C3<kF3^++MEF%{z{;lmCN702g27&#zGfa_@d6Ab9IT
YMkfyX#II1U55PRnXeK0cTSKtqC-@tv3l*pX%h~PI8b!_#u0~Py4q()@>1@~+xLfe+x)me=00?xgOaZ~r<^>c^EE9L1%3?P@Nham5Gc+XK?wrqe*7j-f{9|m
{a4U3i^<}HDHEY*af`CCZQTm!BID_8a=-mYZX`dqg9~Oz=94pbhGkd07RiAdrW-6ID8@{tb@o8dV6pH)I8rx3ub`cM`1~DIqqvBgp{M_oz%^~y_qY*AF)ASw
89mWzT|pO4*gIrO(NkG+Awjzil$P+T1VohaaX30JCqYCY*(PQ#82MSa{t{@`Tld~|@41<x#DN%zO-)$)tC;~x4kD4z>zZB_Qm%WiF(MF1pv*-{HO8`V{8YY>
x;%z*TDfu_W8hDo_ht3s<@{2I$6hkH@Y|Fvi*~oKV?yr*5@=XYqreBPG!4Yat$OK#)rB<uvmV;eQ---pIxo|cMq><Cc)phE8tnj1Vs*j~NI)`s{yD$Io=xQE
Izzr%%EL6SgB8IP=3DAmx@CF5LtCt;L|YoYL=;S#O|M9W5|F_BrP;ZSb&~xC)h|X1<%~Vntw0uX^uyGul9!ZyngKx)mBRd8ip8@fGIz^lBn?PDkgd>UnWXhC
2fE63hLE#hQhKN5o|xc4cAVH)xj-+_L~tB?Fk=V>bDZBm1g!xHTwh5Xi2z54F<ZI#d+UR%=wY+u?=gL`sH!$gVaNe~#5)rSx5|&#8m{C$@3ZvC-~@i2*07;u
o2!uN6wW{lYl5NV01gxYwdIU|_*C|Jb?eu=y@$I49EilCk1KG}3rLXM?cpOuk@~+%`JEl0ik&x@wnbAtRl>2mVRu*@S<WS4VX`|8(z>_t?_x{)4+075&_vu<
M>*yIwa&*!IW!;5z{R)PFer|nVwzXjr}+dN>uXTq(0STD1K5ck+t?`J1oO?m%6+@$?^h;r5#d|(>MSxczrJp)GE(HY{sc-K2rF&SZ@c~k8j~)%4pd|tAi>w(
-?`ZT;++@V*l9sQl(=K#Ou$=Qg3#fNq6v-r<3Za-C48yug@-q=IwT*q14zgymi}&#vD!I^I~)GAkIxu^Xx`+_b;1MT-_u+VgESNU5L{!ZBE=BPds?^W(NVz(
UC+@ch&9=bM6Le&H)y{d&zyEM-#_XCJXKZij8@&oVFF*9Q@^iWBDje4goN7y31^*m#Bar5a=EBKJ*uSBrs3I%U9PaR6DMk)hPop{Y5R1d3QWDP5zk!g+dGK+
fkga!sf`fK2%JMI)M1<-Pt<w&pDVQx0%Sa9wnkB#XggV%Dv<I}JA06TdKZiqDhOhW8EYEac4`D9kUTbD!I6rKx*9Pk^39>ZjgmNC*G8xfL8Sf^RZfZy%1>pw
VTo7-NC+J8KzNJ0S#;T>3A&svxg43C3|BBeRojLWE(qazwcstKt!QwgI6b~H(M%sX0ttD1!xZS=mwhW6WF(4Ug0&gu*unHBmLRL>M6H$iqqZ8ty=%h)vi*J=
lX0gv7f2X#8rzeZw|K*QPwzbw3o7WJ+B~Jn+Kx-Z+v@H5l~gTPf9eN+bHlJ8T~2l_odyyfYSHMTE$jTn@~izRodMn13lBMD57Y10BgeT3r`nM)>7RJpRj^HP
RympYi=g4biPQ|U!sE9OjB{zqaXgk!zw+NQCmM)PJ%4^vRHI*!E~F@;Xb<s@Wa7Q5*kbDD1rqIm4QHD`-^|Q4Q-K!K+<kQJs%i8Z$e4^#v^12HMqxV4SgtRE
%g_F4V}idP9e~7HD0p|#AX>Q18v9jw<Bt$j-<G=to#4m;Z6Pn5<RZovZEypQ?gmm%bqJlUK>?7&M=J45Fie&qKMwAf3OV3V3CxmJ3vjB2^toec`&5)h3j}?r
TSx8hhyP7IeYy-J4e&o}h#Q?oE^m3i<#Z*jM3JAI!`^6Lt1K0Ecw%QXh$jhcY9Qt5oHU0wt=3{9fRkN@!-nfp>cm~LQ5_xmA}jF<Td&pVML{Qv8N@9&pO;GR
mAKANY_8oQW==nAmB9%MBxUy;1k5D;0T<tO_@_j!yk}2a+??>yP7RNGk`sH3Z!vfB+rCAbwjje4JEqI1{~Px>6z-yEG_#6FwZl)pex-<aiR+%+>^lzLkq(8K
N_J_?)vI%>mW3`+>azy<4gTLOeY)C-D}aC<j5ry6Po4C7X7LXPt?zJBP%YAdMrm}OwG)-S;c<0wXcuw%K0+gc8z_BJYvry@9L1=cYA3QwbG`OFxSqNx=%#@b
=Av^DGgU?F2r~wiceg>sdo*p31kgZ3%x?HxeiM;poLi^l1Vvi(ATAt+mD8n|P~4Bl+N_3O%v*t6eCqJ4F_CRmK;i#4^Wtf;!lJZO3ZZ&=$8H*rS`#%5PWOzD
2EJPcZk$NH+CysVC;~wQJ{odEaCZYh1GA;PZ>)X5(Mm|_VZXGyi&o+KsE#zwQX=l|8N^vFXZB^5eWuhg-0_*RDwtdigamFr2olGdZ9eK;WeobA8sJ6u;}vkL
u38gsh>Spl5TtTpv61tpQ?~V6e~Vw^K_pTJ8o29krA+@wN_)C+cc=n;x<Pus6zYz?C1R|kve^(F*Mxl!xMYQGm?6*At=^_GPX!tTnv_erd!Nm8A>EWJZD#h;
Py10&7JPgsTF@UaK~eRVwJenEw*wnk*NUqS?o9uH2I&spou~P)n2fdIPgL<FQl=JI+Gc7MBK9`6)a2=`6Jq?R%gYKT!#lA8)DpH3Dr9hjmLPgk?z78(rVAIr
7r0Uj-}q66`#d%}f{=`Oo&2!j-GCyZa-J=LV6oNmlHJM~Xs~IfQaxzVlc3MN7An`pxNI=yS$hsBLN*q5e5!b^6nHCoDvK!?Hg}p7_iz{w+JS};RKf9?c3m#c
L)Q}r+kht3nOYT{;df-t!dP>`F#0vLni8z+sCTU(Ss-mo5HbP^xS>dJ7N6t&Rd`QLgV={W;)zdIx{UBnw~ALdU*$c^IRDO9H&F2R#DW}wzxq{pO&4gG*w`SX
j8U=L4t|YdqRXtM*Gj-`3(HjH8bG|!?Jh0(lXE^Qry1^l+QQhAV>Yh<8ouz%GlQ1k4+=8TC%MrEm6FWdp{1(|UnrExhnK0<cu|~dM<TxpYLh7LO$~IHyaA1z
YVLGkNj%QMu35oT_d=1X;yaHcT!j05>p^<oBL%072Z`i2#ZyGGB=gY&q&f{$aAOb|0BV6n$U&EYwrQFnB@t4!NNRTt*yQn@70r`ny1F51PBd?B^e)-TVNZyN
F9#YgS7S`(u^eU=Mg^i~HkAI+t!jR>LLy_UU$C+JvjQu4D?HHNRc7+&G`QhTI{A<wh;0_?1AIok1wEDC-H5nne6;xdk6APk$JdlaId~+6{KY0`3uQK@Cw%OP
%9*^u=cg<{!xooki>E~>yAWR(`$I|FFjy7V`hHCVljMp@^4Yl4s1R#Ax&`k^@<2;uKYy9s5NJeL7bH6da8n$_4D`FwZuvezL=@(fPiumFM1Ql~oJY|j<KH-z
OXoAHC-3dwxx@jDYDH~MPU``*Z~ECk<X-(!>&Qwr$dbHwtr!}w>`_RKa#C!}+(&Qip3C{bQ`uh~Kx2hFKbc=!-u0fGk%ayuL1_$+lL{_~+T#onRM`JJc$cS`
*gIxDiwoIu4t31)?i6Uk{!OfV9e*iP#}rFQ%HH2M7?JO)EBiQEz>0b>&`~IzgCLEN$l`L9L%3(|R3JwN4{l2O!q`8ETFvDaSC>yO)K7*pVd5#fzugvo!?z+G
<lf?JiTNVu9rWJnH-q!jtU?25{u0{-!r2o*dl((gYKl8hOR%kE_B<S%pQ~GW#<o$;rWXpOP`HPC&(IsWv-wa*fg4sx%uVxQW4c+><3NmD0TH5sg2>gK!k<N1
xuJ|zEc_Wc`p;9P^;&z?9mQwp?NjZY|3{|lm-kX_Xe!1~$5fDk(a6Po!ALQGTYkU0s`+#rc3g2``YxR0(!=qLcVF4BxZnIA4ZcK8yJn)KR5&q@JH?6KD_A4A
FMcFs<hffusR@-@NU@Pq3{p>_bVu0osvFl}LI6ilGRZl@N94ED$F6BuS=`2dgTEI1EdF_L=q>~|5}T-K!2Tmlr6M-%2O*R2bvC`3<^R!f<v#NxlkfDQe^JU=
@jB!N{pvi6MVwRGc`Z?@G~b@4o5a_BtCI-KOgCn7)1o{eg6^(tijL97mhK1+$aUk<`>eWq-%AvIL?|O4^_7&wLvHwlKr$~u$0}q06i+aY;vW#fOr7U85WJw9
8Pe66xbL9fb5m{>KJKXDjJ=II^HA*;CO{jw2gJ6rp(~VGx^ZvdB7&n2%*!P7OUBb41hnscX-$UqQR#!L2G>s(LSL@M+iv(+H`=QP1>Mcz7=qk!8@={4fe7xL
b-yPl>}=2Bli9HcfnfxjW*0*DzuykapeiR6`AsYL=#N`pthS?8cRm*PKJkAAA_TVlRn(q|etabXxY)Sa?qdmY(-7ADq;*q<4(af}Z}S^#T3=+4bjaeNhm|YW
w-$g18D|`}MZUY!vCQC1wVJATT^u$EPR*W))(z%%aQOISnn`2T6~RDha=jpJ@P=y-7YQ7pO*261#UhFrIs6RY%Sv<dnuH5m#9OnD&%MMy;@2SJ*!=F&{458P
O8jS0Q%_u3ABeCsZnX;6JU1amXn&=&9;toM!`XWneJ`z^v>><t&2y)4k?*F3a`vxyNIDp2?SkY75E1suL@k%tpr;K+F{Vp0y*lO7xZnSXt;8O$x4y9?gA*Yu
sr2kSe{!Fa<0s6cGu;Cs%JM(9+4E$bDs&v8A|Lu{bcKlbtf8*+CEw~|MsTVtdTEOw3M-#5y_lX3+R~SaSdhUH^8#6^&)F{{oHu+)aoZ*BKiQWn%z0Qigg=U;
NSAR;-?G?Ti{7kB3PHg(*NeH@-asU9NZGGX);-=<>EtnZBSiev-6d7ceK;3BbjtHBxT&>@gy=Gcm({PkJlvx8KaT6EA=5Ps!*I53+qP}nO>VL|*)`d=G1<0j
vTeI2tiJUFj_W=*-i_yF@WAZ{Ala4=!QYwKKRV1Y1Kr-HsHVyB*%e>dgd&gOC1RZ(ze;_y^+gc4TAPb653r<u*dZW%BV+ZZXlPOEYuD$=0&rCPN_(20E>*NI
g0w6!Mn&clVOOqioZcP#ueH;Z<k!>)I(h))OB|7)A9cS}w94NmdKa}?9+r}73!ZH&C6l>@O$SaSX(3v)X8W`_EEHkdZ^wIB2|#&U*$bjibVf!>Hz2r-#Hs&o
y8GAktZRN|uWtJ3^xpibnRU&fr8-n5vxmQoDaZK$py>^bp9eKKGG3-3N`2zuwA1W+lu0f7azxrD#8D#SnLy9UQPgODC4m?8g*aGhKuU-}`%J*lFK%Vmc-E6i
D-7r@4_|&uJt{T7Qqa~xSSjemO@BIC?L_gB7`5_FtooHH&spUb{jW5@2L`xAi6-x&=Y3u%l%?4E>idV*Oz@Wj36G)U49w@2`!;A-eHMxQX1SCP+<^c6uUa;=
EZ0B^6nyKqKu~%l)b`U&5+mG~D?GaA;h67_96wus?eR%C)1d~%QA&ywrBOox9Wch&$riS+78Z^rylBkJdAPfuaN8TY9nWL@ENj%nsy#~;oY!5K-T+0o63{`0
HBQ$6pr*ZTFB<;LO(KO3v>Ot6%?+-BkC@Kz^+HpwX|(`CDJz4_U+8rb&_YZO^J`{Uk--3T`c*MA6(m#(zV0p0bhjI`P2*ud>Ci1iOjZRho*X@|F;~O?8|CkF
12a!KCx)PX!#83Arn`5x67NtIm$svuJG6oRnd+vx_0j)N#9jhT+9M7_oo(|R-m`Z+5j+(4Q%)yCZvTH3#99_aWFcf!e@Vr8C}a6>sHhh!(DsOEWhl_;Q9kbX
2vtWn1vZiRERbQTp=Usa1`SYm1oRgzqr%+4p6)B`)MhEeCVAVrg5tTq6dZTEK~Pc*EsaL_2JIo#o&t7U4LTqs01CwaTxlq*n54R-W_1<pJwxS$dQf`J<!$MY
8TUdXnl32Osu9i!|0p4%Ea+)afas+MK!I`<WqoZMFH21Md?g=6H7j@<OG>a<{9q;KwW;H5|KmWO*UyA%3wxacSEwXj3b9iKP+;T~^$PgS>lSx5SGLy+WwVnN
*fozopzc*3aH~Al7t*JesyB}j`c8s0o?uN<XpVOQ3S7OS{C$bib1P>6DH%l!u{BHi5>6G4!K#HltLojFO-1zHyhtC`c#}|Acsgp-3>*vQTS07wKQ$D~avnkP
f>mkP$3!wDL%}z9Pu6ChhI3ocL#RGRb6cl^fF$x!)%3ez&5I}k6x7nM32fW@^UON%{F8#8wXTXKW&ZcY=g7J_SH4?Yeg<-wQ5u{7w1%6aEXe}?*cF5U6s!@I
9Dj@QP$-CAC-v{ywzvmsOccs|z6giZ7(Di(vqLc0)OjpuG4pwiJnC(vRoXs)LMS%si{Rc&;_+3o-La$61|tJwc8oaDArM%$fJBIAXI$N~ANaRTa9>WOHE)Cz
xc?8JP}b$*qPsfA!9&QQP*$fm`tGnj!8YFP(?y5y@97for3#j(WgZ1VSp>Mk3CC&XXE|ZN6_!+OPYM{S!)Gt4wVxGF3dF!7nu&~?qkSfFuWwcuISHI4Sp%F8
uy?2Q!OiG9+p7ye5lZyfRY~zna1n+GPU;IUn+{1T<HUS!JGQQMltfpN{}M8M#VqE%BNyL+V~t)NGHC!PDrsXjV_sDOMTl-|m(!4fuS-#0g&NlBwk-MH&vFnY
1sg>Pvj-!who?iA%3fSX^m~9}J)y7L4K!}04)!_rFwk&h<co1<q?UuZO<imFfE{fTbJsHu#_?3rGc?;8cOy!`V1xTsB6}+|;OH#F{84@gy%v;}axTK3<uYcr
DHIK3US2ea2TMAohW63k7O~8y+!L}2KivRIgB>A0=DE$NPo-_{(yW&#m7&wfNFniJ{s-D1vJ5H{BMf#{ja!APRH?X&r)V}9emg+flM5R{x1uYI2b}e>Y((X_
F!HghS;?6++rg)gU|T*1u#qvgpr1up?HqCk(J?78e*sjiBG%A>xd`Hqa#=P4I(yha6T-AJb_AALjKN1~Bvo;tXt>L2GOMhw;FL^xq?n5uarkf5y2istF|KIC
fY5MkMRRbP(5O;r&8IGBr}t}X{w%hg>PE8QTxTBL%@@<46s2M^D+Zvh{4-x<D~59~O9PCFN<}B=kj@@99L*&L<aIu9Ui2fytvE{?EsV65xFVOmkpA|9EPpFz
VAjPfd-Xb`3WKxv!&D0iugIVT&d~Uknd+0*SX5qH`+)*El+ueUGMKs+DI}4cmJ?zG0E_W(Rfo7Qh2{@1Qcu1z{<35HXycOqJX%SuaV5mm$fH+84x17$6LU-M
8Dv+X8&tOgFc4tFtjyhCb!&e?fu<_>*=@=zcd?&>+{uAPO`k`?46Vu}1OpGi1zAkUCT<@Jv-^}f|7WSj!idxr>mCOIU?<zrG&xmT2jEZ*pTvAxMv<hiLX-Xr
URkQM@C5i>!X~6ZE{A)th~ErUJ8L<}K4+hm+fA_BFhS*Yo%45k&^XXo*Dn?zJq>UhnW(}O$=ED|Ecz}B3j2(D6ny{#Qy2a8(9D&KAtHd*aSB=yJ#98Vc#pTv
Af)mkrspL&ZbYc%Z3KbqV@s|z55YhCaas#t;F-blNXcVb`}|Z@az??DyiB<HY9ccsgz0^!2K~iP^`~YQ7c|+RQ0iEJz0w;MYdJxnfDV~~XPas2Im}f0%+~i0
lgc)rQGsP{uuWHl6rt9b2!&T$0yzfLhg9StYXUWQO3F(ZHRu5hM29lU@L2%dR490`-XNMLOfg*w*2@$<?KR0JZ%sX=vZ?)#;YD4JBEPl%QsAQ%m6|qyfx?yI
r4zBHNgD%u3bJ735Kod0(4DvKm{c}b8?7DY*vPX|^*-18=Wju%-o%VDvv7v~&mQ6TkO!`etRem-a-v0f$;y^Ye=!K=XY^;~k(FX8|EL$&1%b#nt|BD?HN8#r
rUPvRFmO_>xM*qHA7isQ;p@m?%f1dd&$~PkhFBT*Bl`0XrJca?1|319YT!@|%eEk0b;_N400vR*$t@#}^wv^WRnz-*kK#1vs6Be{c|SDtd!4Kn^!(<$5oS6F
k%H3EI7Rheig}F%3iLOFs<qPz@2(j(dZFtyj1vU*zfp3Q8a?#qd88lK1_c>;AYM`+j=>?%0}13A6A6S&g%$-cSVc&v151~K<2PPP0<4xh!Jv0y$Lvks5s4if
Pvgr}oK~8q>JP}i141orE+WC6h*B2-L+Gr4=v+=|`eV~%=Xn>@Tue@tLb@V`UAz?v)Vz0C3es)Zob$U^i0XaHpFnT}MN_;Kz)-pKac(TxYP#J({Z&#|Z9H<8
HFT%IgqvmzQa>=TU!hY&Que^-ou9Yg??F{O@9Iz101O)!2_~$*0;hD@)Zeo~>Wj59a<lk^+1VwmyU-9Tk7YXbB8ht%Zu6H2lIIyiHEVYYBFr}<TEJJ*!Fd^p
3cUy}W0F#~cUnJ>4fDi4ncw5d7<s55@U%@jle{GQb!IL)D=wnsq9zVtG|vOd7Pp(J@ElU3CT(z9z-e1Be<^dPBlfTkf%ZBtAXVF+&p5*m<=vWWOqe};yeWJD
j7!<6R1;(*ETT8AR6%TF_(%?>Jr{lc*y(JHQC>XHC^r8W9O2k40?uILpBwZ*t`4+D0Fyq2OOC-$XbPBd@c)=3tx9w@EBQec^zZSXHb!)si7@j=y4#DTpn(pO
Rj~<kWm!1!C4d>@BSp~+8F|EB)g&T?ZKauO=SCK&fv!bI_IWWVX{>_tg+#&5vJe_YtwW9^O5<3mQo?>SzcKdQ_|AOm5;=d`fG9S7?XLV3{{*0@y(egnpGF6g
xaF;#LYtE?_`hOzPPUia=KlNuurf1+QI@ti45UmrZXXb3Lm2ILp?<XMzaYY%5p9`kB=hYl(tWc1$zI4{`1Oe&@|Hrm0Jg<Mb>-+FRH#@PK%DJer%x_EE?Y~N
J*f^IxFJVEkas~6j$O26&)__7iVYn~!x#&``OR2>$@8Z;MaNddoJ7oWGVj#1ONs^fGzWY;-i|=a)}8mH!j6icbS8oHumj)_L#`v6ZJ_Yr04_M)ThmH1NmkzZ
uY``c2tu&69JLFTvg{pM`MBq*uKYsXh7ulo&LO@yFiu=r1162U9>9Ts!dMFF<9JMty;}2(mGfQDSl(Q;u@@B+rr?Snm(`+pP9-yzI8&PKv{tK~=_Bf5ZDjxN
Dy!JWPn6drE2O2pUr$a%NLc;Bi9mDnma!R;(Hw^rdOM+^&d%67LJyz0)Z!pzY}<DL4m5fNtc&Tsn1+Xl0$a4-?hqUI3J#rdH%x|;yOX(tLGI~K(sHPjzf$iK
`814i%D(9}8T_{cYey_p)Ap*~LwAv-k8*w4aivmi$2;@>=XU09iuv(ENBz`2@t!?dC>K&_<X~bAOXP12a1inu$>z>~<$rIGJ0oeI&gP;=?B6rPKCXvzWx*!(
BlY)0VmCW^wA>8ttlX@af{-S-{sA~BYp2PCA`r{yoHr`SU-|gL@b5eZeIB0HAVRtY;MTP;8K8s&ESj0q(d73%5|Q5iR|~HI2P-sY4^lWtz>}R2wdB74WZ#s-
+d2G#T*!fe+>cVc3A4>r2*PEXA0D$(GwdiJ!&_P;itz0ak?+KKg>rW9`|x?71IOl;^WD_Pz3oui$%hXgI1AwogOL}8a1((E{YV9Yy%%70i7tNw92&bZD4cP1
;|%tFAsLeA3L7yV`hxq30&AX)T@~BqT4OSEyW4~y)&_9DN#58m^>E{+b%4VqNtfH1_4()&#$8`TbG_}TYk4yF0^_-22PwA^R#)zoo&M@T?bY67RjFh&1>@F>
1fxOxc4R)7>KN+l{p~$gBpi29*|O`n<bP>KB5;hQ!>7iFXU~l4z@U$iCpkPYtoMvPO>5-#JOPfGfb#VL{>6__<MlZ&x4eC@dWUR&s(iSBgcIVk3M;B*^R>sk
Sv;wyG)IUfuyA>fQDXw&L|EG*zX%m)lx^e-;F5s{$}A&*%4i!dyQkByP>5owQmNV4PF0*OKMuWrc4Od}T70k}LIEAIV5qyg7f$$|IbY6d!~^LvC)SVhpBZ;?
<vTSe>8o}Td*4KyWV*fTba<5$SdCR&fr!O%0~`Tui2Oi^9U5W!uk9FD_UoZCV-^Lb6YD<ahy+gWQT0t<Rlx;Px30;JsHs}rm;hAo0aJjZn#_h1rJIM`{cEH6
?+o!=uf1D|)JU@wxFv<~-NePXhL~u&y=!M}u)<o{o7QV@>0vGo;5fPYzzRFO@HwIC;!v-fal%!Kv|=I9UMbyEA9{bcOjxyWq?fWSPX4hvw>`gR+VO7g?gBWO
c_r4*fGcrbM*+T~p-UIG1neTM1{K(!F_Bvau#}Rv*4f!V?Lzo&y@7(0Eq3L0BxBD3&dilD>$C*(mY=Z!6v$xCs~|jV%4<ophYLbMOLWuxQ)Vmd;nLUM0N;6W
p&LeYm*_?k2m0GZRQq|$EGvvUmfL}$ki_wH`g{9&1?Jo$!PP&c2?qI`-R*T1DD!HX4v4fjhGkynI9x~rTnCUFj2}8D8&oEb2d<<eW?bBsc)e(dnS1lF{YS5(
D$b9F5`=^@N9Uw0sVb6K62{{|FM#{Rzl2U7c&2idlGxlQ(dv{!M(=uEg-K2aBfRvR4bl?HOEj<YsVmI<y`8HC3E9It3IF}CdBh5=or+hf_kk%9c-zMA*$Csd
7kAH$<8_dz3+4?1>(uSf$}&BvYc|cc1zyK(?4%AUV3)Y{KV0G>MbO4&!L&1m1&u3ZKG+}p)QWHUw<vT``Di|lbRP}QqMGts#z>AN^RdK6P%4xd69wiQg81V`
zMerrOwZ_DH;|oNi;faHt4_A1FZQ-57RS6Jja}kgl7jNczN@~HN<iDkS$W{+N&q0J#rQGQ?(+GSVO0=NI6heX4+OQULuG7y-~4%?r|MB;oZ=%t-6N}wHY!y#
@TznzIB7;700b+Xvr;|24v>cYy_-iyzP7(H(Y{|`#`*5@Mu8x(1s1#e#oB1VX*JSepR-w<)8;hUKV1)i5UMm4d!BQ`ul>>(9`c=DiR;CzbJocDY!hlwWF<2t
qLFu+)ESp`ohwb&a%^vGn267QX8;J5t6FQAN3Ln*?5q;#>jW)#+`iWH8gQd*4i*R|(fxVI_BGg!RF401vSsYGIo5jY+**nh_8Y?X*GsqT6v~+UHz&_^(o4*U
^*E(D_uhHO#4DgAauAG7nP$tNFC|H1T%{7`#aeVcUNPzeAQDVDauBVE=k|5bwga8iL0Qo;i{~%5yc46zUYjWzmB7&SsP^B3-V}dzIUOPS`g7<+xzYd-eV?of
-$t$Nx1?hdrRGoX(SjD#aTt|oW0X~vQ#fsyI2ECiC9XLiT>MP9>RR}{)%OtV1pvg~oI4)byxx96V;|7__gvj}dga+L*Vc_OpzrFohlm`_La|!ZD8D_?Q(EU?
5keq+J~M_4_YJA~Zk2gCGsYr6YYb#dS?U+;`w2c3BZ#Dof(R5xRYhX-)Sv~9WLO=?^WUP!+Sx39`Sp|lkTYKej~IEXoz_}EIL?%!UdBii!MAI68$X0pi3h6u
N<Raq9(008H7sf4EjOj9uh(CbIt~D3uN3&NnQNk%N+qe;<hy|>ORzb3SB6P@=`{CuElFqc!nK1weUyk}{!rPcDGu+~+aj{h0iZ>J|7yOd92L?s%IIq+U2}Us
8zXrNG-<Amj4dMQuZNh%zBD!6Dv@2Uv72FygOB&boKRHwZy4i}bU&L^A_EdJJDPtepvit(2X5Nyq5D-&<9g?>WMG&-LXB+Rr$vYYyY~Hwp*iM`lWGEBACkLr
>4mQ^u?~nJ1PA}PzsG=!ZfvNMhj}-4yQ6I19oqP7GS+96E_WKL3Zb2ygWDH!);DAWhV&7FwDA<{3izDK5KSeP``P+Sw4)JdBmdL)kKI&ZD@hRk>vM!NYT3bI
&A%TQV&&?DT6_OXi&Q*xE3w-jQpo+M)hqSo(Saa_qx=V(P4?M2>vkXHZh3DO6l&rc$)1n*g|aaa7!Pe9)Cd51miL^}@7Lm7qD39;inZAd?_`UR9r4VP7aX6R
d-?m`Kpo6^W<d1_UO8X#6WNC5CLj#b86ZKj9g<&ulH`ceMzgE(hK|SPXR458*D7Knjm;SA3->UgZnzA?vM8KmPmq4{Z&%dWw>13f0!Yw!J`<F3%{8H;$-M3C
g?Bx>s5OLN-7~|olMG)|c=0_0A#7<b(UV^)auVgfZj7U-tNRwvh~E-yGs$6NE6H6z`J`*_Z#yCP=j>nNoqigA95a#Zy}RUxTgk^?4RVf~hZ<;Gu@;8J%Rh|9
H2@N#psp}?aT$3*=TgUeVutS$ldET%5Jes2*;)AmSnOTQZg_#$!P&6pC&y!SgraOoS%Gp*F+f7YVWSKS!V8acPJG?DS-`F^A0PSFVC;!p%PidCYl`i^pig~f
)5|LlvUyR&`5w&NNsZt<0VJHdS^sHJbbt2>+l4RZ`qfJyv8@`*{=f`V%l@74z~=Vmx_UkPqqHgVHDzT7RsBlwUI8o_6womn80%6O1H+saNl~@#1RFLGUY~^@
T4|^Ut_6@wc>?jLgX`}HY<n7B&t0~UDo!O?T~0dZ1$lr3Z(B`8u&+evy!qg{kI@*?;^pHOg|Z$Sl_h*?gzKTx@lXvXBR#uFb6S0)?P@g?eyqy3@c>B3DKK=0
O0Q`#v+XNRA^TA$){O8Os)^2{J}Or;zZjV%#e%uqvMKh<`-i4`EylRf9MtudLV$$HL*w8v4;;e6rlBe@gn@l8FZG6Aj4{9xcW@)GIUQ`DMMhh9xePVOh-TNZ
kU@(7r+$Vz3y=uz#az?Ccd62U(&eIh<H*BqKjlP;djt{~9g~-8Y(6C4YSD$1K2-R{JLUP|*za>EeKfc~021}j4rg)$r#<f`5ms22rgt=%_(~%0{i4r^*D+`p
JFkOzRw}y;V`s@xHrA7GdgpM*J~0O^^tZ&BVi6la8+AR+H*kc(IBVq01xYVBOw3WgYMnANbBCtsQACY1dfpc=Z6`)tU3a--%u>M60Z20U{Bzq2q69&EG<wJl
*Q9@ztU_NVh%HYPG~$wcY<xB)6c?)HOa+vmn`{pdMT$=Z{eQM20FpWLXNK|9sF|1lP$4ySahY0V$H9dUP?!xKy#$M_A>Tj(M+O*elL&#0Q9uH+y?w6)$3$W~
K#DriYx|pM_pv#U4&RH9NV<E`?n*0=&u;3oU+n}B-wShRG@M+=4xcVC2)IaE!nY+m3UOWlq;CCq(250}l@`(bn=mu5F!NV2dT{UreNm#YOlGveo7pi*O?3!5
i&-81I*&hN@vJZ*+#CVSxAe)ez7WEgK1kEfHgx*SU~j9U<v&{qPf_CqO!wzQFe264Lf<oXspFXc@ZEnbneBvy-N{4+Aj{=CM%JjvVCxzgFvjMBjL68Qmhl}p
NRA3yma{Sq5&r-WXlukyuecc$S1L?hTqhqdmOg|6<l$Qa7ZF9GUfRPpFK$1{A(QiI3aw3oLuWSlWbKb1>U&GP3FK~NnY7mi$O;ltDBbpfT;ZMHk{y^!h{V;}
_;)Z^s4**y;7Ek|uQeyz{lj;w51+?10%X&)#;}OZ4M8KbGd>RA>|`&I7e7tX`~PX_=9h(a1ku0j!i#>*=#6q_fx2lS$)?Z>E8*bV&)?vSP~7#wJ57HWXcb(R
>t`5~3M2O>Xkfo7h#<4O@+D8Z)XQG&dt(AcUhrRnTZ69F<twYYkTa{r7j!DQVD6KAialzd!uMq&YW|*D!C(^r1%;Dl%U7&|?~m`&X?79neV8lBfeY!u&a#yJ
Nyq(Yx+^=jX-~w&v<I@+k2hc^izC(3<Dr%fpkO58Uqj_oV>go}&-5J~`gjHzONSTjYn0~lE7}J?(F1E67)}GJRew`U%E@@a9#yJv*Qg1t04R7y^LSw;DEQ+T
-3t0Y^jQC-<#b{1^B<u{A>)zo3QZKn7PM+?7P+qFW8y*jCJ!gI<=l93XmH;YGR=+z>M=fIICtbhv^V$jJ(J~!!RbZ-Uui&=WQS!21L<bK3G-T6x6F2|HZe>_
ql1QSke@Pu!pIDnz_Co0SxKg1MdCq42IQ7JjiQibuue`%+UNe`V>Ovev{K#%)p)L!6`k(XDahue9NvlrQ1}~P(m31fLJBCx=HYmwfOHDOwW<ov;%0j<MnQyp
I5n;NcWP?X9+2M8&AAmIoYEpz`%>E(07coJR#)U9NghBjnHHfk3jYmRD9*yIGgP<T9>Nv)7Z1OQj3j;Z_NqQT!$tzcz9;HAI6;UF3I3a6$3WL&uC*uhzL-K9
7eMS3uay6tHH&Q69TwOel*tqjzH-BiZe4AO<tk(!R7GjZ&fh{4<5B@ol0^7X<ZS6gjNWT=sn&eiFg%C~-QO;CZcLP>l3>#pi*(FhI+C^0di{GfZJMnaXk{pq
o4=9)lwrufA9gQ5Yt*g$`3Xk7i_izpK{Q4wB+kJ7cy7e1I)rC+397Kx^JXYw0-Pv_Plip>^%H&#Km~=`zaKqS2-Mz8kGsr6>D>iXGw=z5kZI}gYT^NqbYp5o
mSLz`YE5NHnhu@T5~B^)={0AB2;Wpa;0AQjHE*GAFyL0M?eC3X5@MfbdHH~t(TCF3rdR_Uhv#v#Y9algw(3ZTh9`Z`5BCXNJPQDIPFP(>A7QM9C@qSo9}oJR
x&OLkWGs9OIM5PSG;N2ET4nDDq^Uwi?!Q=8*<FlDvRlxjsHg?dEHW=R1Qz8Q{A(%|v%6*T6)wk$5oDc05~>PubXor&yX*n_WY)0if~s7eg2{x(yX41A_GzyG
I=>G^oebN(av3hm{WnhS!xjPBhbz$tXUx60Uj(Iwys?#yHT>mJ7|&i%`(!{82iOIzujE<`5$Ko$7_VPC!v;C!AEEb?XoNUD1-Mnhb_=7gCqzX!8{AEy$!9ot
LVEo(=Ne;xy32%6HNJFpc}`>e|JGj<!HIuq%<q>JZ`HHnaM#Hpo(d+NWKzMDSgX<;$X$q8DMQ{L)EZECLP==im<2OF*mLfyZGZ)V$o{uLoPAWiJ){S9AWT_B
q*nGXgG@z?_OVX|W5jh%PQl43A-Ub%fV_M|$(Y4YAaR{oWF8X==!CuI;HHb9KlixdxT(*PCd9zYy^5>@-A+wKZTy!5xusXa=#-dSRgibp1mizkK~O@b&NJ2u
dm#WlU%y9*uH)Tzl-!yJF9J>%#IG<jRUFYMo7-(ADUI+Ugq$s}h@BcDBD+XAV|cF3N?MO)nzQ<*9KihdWSq}Wzr4A36s~EJKPQ6MRv-;noDmqdREE$8q&K`g
D|$oo{y=Dh(~3ufEbl4t!}DOhC;o4%f=mmSB~eQ=0s{E7J~0p4=c*%sj~rL09c<wWthtU^cpE*y#^1pspR+i6FXCI{V^{_h?z;gNL|FI{^r#sWPL?m}O(31~
`jSSAndqz`;!Cxw&uEZ=-FSPlAO<%s)qsj72iEKk6e>la*R1^vU_qe+`qNyHF81O65L}|Hq=nnQ5W??U5*i3)zD^xe8_yNh9q*8wjqCVyG`#LjiBMLdQ@rD<
V?uvhFpQyio<GLvdotXJ@Eh;}P&UmWhjjr8s_<LHKUN%9Q{lmYBFEEg6iL3kz`6COS*$!~FR4bw02Vv|ZN-_#%{b)vQ6K50USrk$%3r0LAIm=wrA5&g@1IGX
$-o6d$Yn%oP4+U};?FabQILBYOlN?Fw3yxyz@I_#8Df`YQG2m<Wuy~~gVM}rI5^=Qh2x&#EwVw|n5evjs+H)=W4A$vezKjx2o^5@Sm-BtBg2LU{2EnT2Fx)a
-(N9dK}+!Wz`a_)Jq81!S9W2*$Drbv3<-Q8dbicwRaT}<QO>?v^8gEP=6VN<X`1*`X^#&-o@v8oYY|b8nHi6dP$pqQzxcF#7FXG9qdu{GP1W`Y?+?1aC-&AE
mkKD%w?zTL*S$*iWG$@8?J#iz%cWxzY3{4$Cm16F^>Vl)63LL_om6-gsX(DUPTmqkh44e^GQITWW(Qa-))`xJC`vm+Ew1udVmxW!I>qJ=e8mFN%QD3~h*9m;
wh$XhThNl%?5|zlrU@dnJ(dT)GbBrZB?|hZMZE-e(5)p&HP+McaQ$fvx|I5>`W)U5o2Qp0`_N=`9dd%R%Nm?ttG2XT=zR2Y(jay-6JTkpCIXa8H?XsBww-JG
ZWmp%L@l+3C7}KZG~6l$CkQwtMw`MSj9S;+qCYl)g+Z1>7f&Y<6wU%HPySh;i}EAA@U}Xxnw0oat>IwpxL#C08fGj~AQs1kC#Q1ZhXBX&PJGRLdkLRLpPw=q
C674-?6*~DbOfc<>u(=n+0hC2ak+klJ5dxiGaz566YUiopZ2@<FveIcf(X5Tf5ZB`L0K@W&(sFHq2~u!t87})^duFrViM}vanFz2I5Syddl)aQUkv)alDrUn
e1UYf_>yfksJmxhbpH4lkS7+_9!+m902@;-8d|*gNrH<6<qn34mT+Q6+lOA{(d)2h4bpvFpQDW1l5O($T_6E7fprB-%plp^q*RP(p&DSjf$_|D5-kpc7^fa>
W0T(HKx_O}8yE*EH(PCP{}zV#WJIL3H5EGeLBPVkZ|Acl5*UDg;`AH?>}TCpne|$BHxDYN5-GB9&jrKhhoU3-&h_yW^4HxFWzKH0pta{^HB%Z$tvYC}!XH^Z
=Gv(q5;&j}PGEH-L(Op6`-z;Fs=Ig`-@I-&NVHH!D+_*(dA4Q6bdCyc_)rlz%4cg#*~y)4Bo^++{xUbgb%X!$m;uU3&!ARr%#t$a+-@x1{VgggpBV>m|7gI<
8S=YD!NPnD5{}To>7%<&g=@~H##fto5E(`m0E3uj50+Au(Hn{Mr}v%zsc$l2<<idEsCGjhw324{N9kNJXuM9UA-dQpw7Zn}HXo^&`r`|q&V3DlLD|%)^UwGU
30G36^a3yO)fUg|WYFFYZ#_fWg}LM=Zh&qFGZkYT<}CUREwF)%I9NeS|8n7i;=q4nFd6#sJByTn^l2f`n=H4j^Y&5ZlIg|=$KRt)bxN?Jed;%Cg2zYgSO_9+
m*jK@J)!QR{Tk8TIsgpbWdl>s>Idu0#oW5<mY)yzu7A@BHK)Qdel9>!1vkHxNM-?y?iSu%>9Vs>DZ}l$QYEjR^HQ4yz>qZ@Vqj@qUMOk7y?QrRX|br&n8j)V
Ma){(Z+|k0Fi}%lEcJXNVd>cBSjlHZz`Y3kkh1(L*S7%}Mw}roYc?%h;r*9+-&34~k}__W)GBCQyEj<qs<U-gCzuR3&3R>QR+XatK+t}pxNT&xgwUWA8NxS)
@8o?CK$f|AwWyd@fiNbKcW{MJZ%tPE=!r{|aZ-)eH#u6lt5xf>#&PZo&Y~Kyoi`|yOziq+1;8jerdaZn#=w?sDzbWZ4A2y@n=QUfhh?$#@?nfj=KL?H+X2Y9
>^4PSHam9po3@Es<^h@<uK(%)7%M`ED{r%$LvjW2)Z|c-a(ylneG(j9@!k)?upR#3pbf#f^T~|se9tP*;gqbq{|}thI`Hyug;xM3>i0)l{kZ+<Br)gkt{x#7
fxWjdXD%mX<t$;&_hdGw)^-?M%G7{o!;=UV*w2Cb5ACxN*^Ko?1o0cw4*Rl3Itb>*M-Xm)raI_i2YpJ?43?D2Pbm11R{COz|4^#^tyo}Ly!Kg-Sr8iDsaJp`
m$C%%8-RH%oQ0{w*Xfo=8}_J;-XHR$3>@**r_5-#*i2vNHCpGp*c4HBy7ygQk)jSb9l0d$%<bDDa2(eFSOH?b)xv!_K~fH^%5sm)A@rjW@dbCrHk40FAx>BJ
-yCDb-os#aQ=!a$KT*pn7-Rx(Z#%Cv1sW94DJS+99hQYOgkLgwlv*Z#t)y%Xh=^m6(zf4Dr5Gko6<(n<ur7hDPc^wi7ERkq^IB;@YbR|{&m=DZleE8cRusGF
q2VDPbA7yCcVuD~QT9L8SL;_uxyi>5LsL{}8s4FBh;wRDsH4rVgRFI_!8oBXm;x{Z=b7q13WOa(E{by8c6i*NjtU^Lh<)wHb_QZl&5INeciZVsc2-e2ZwXyc
28f#2s~qCh1#G1l0OlX-@pv}MdwMSM7OMXm7rlRy&3FSs<;b&;wo%aK`*{ivFB*kBLqV~VxrL$PE&GEdG(WG-kD~>ERS>CAnEQOq9De_qBAIpc2{5=C^|Em3
ux_DMcx@oq>XNY%EuWmD18orp(s@5r6PVStpWu4k+XZ0T6-OWHx<(2^AN;$8j88Dx;YL+2*41?pPsRo>4x2F3<qj7amG@JU>Rcj|$NLiTv;|h9H-9a7=x-cv
y7rNn*v<x_YwDpztVRjjMZ)PuG58rD)6u>AmBwJD>|Z_}VJ=-SN!w`$U2BLO09VBIn2^N{zyo5*&>Jxie0qGRhtver%s)EJ>dLsdp~|}IT>eQg8%t+*@?;&7
P|Wj-q+LlUnPeAju?NKv)|-E0E?}U4=`t~sbGO-n549u4lMah#9@I!rk&yX|&p&jpW^E^)6yS^!Xw>>|h36wJ3)D>NhQN^hQL~f&*SaRU)0)8SbBs}GoW?%+
%7)2_{37M+(nz8VpTBfMLtqym2jz=AU`ua>KUVa)!H7*gbb7HRjR*eMgNEpIiuW2P3K32gi0xsp?8~oVLY&)2FOvN|@_E=F>h$*$mNT|cOW_q3_CG`QGE7ju
!e<sh?g1L)XJ;4DkL<Wmj&-x)KI3J?f~~GL9umtSqj9nr_>(2J9=&P|Vp{QD^IQ6uovR;YDGBCvA1Euqq%hwa6l3g4A`M&N%QLE*-RsCslF6)#bwHJjQeZ=S
hR{n1DV?qFi~$kjl(L^QEMKfYUSn{o=<s~<Tn(VXw29~X#CWG;qZ!R#vfX4f59Yj;+r~!%$Gz{Hgv=9p<d+x0i=g2UOWecy<-?Qab(W_-1k$s3!vGpwH9;fh
l*+;^xdTi20THOcS@}<1O7)l)Kdce#-`g2>oyf?~lb-$Bz=7a$h=j&uHg;6i-p^#uc7TSw9KXL!My3QZucI0ECquJy*hW!;+_T@a(gB}oZ|F01ARTf&cBHvH
1N$75Yj^`^&uGqqZ~k3+1<+7utXLB6v!NG@KnS8zxDQT!pg&Dtq9woxiIP0{HfdK%ZvJXXqi1cBxIekAJi=~t;jKA|!tqR!!hUOn3){TrW-)F4>2+i0v&Amp
8FvA2F_`@}Ufuu&R(5*73!VG{v2j!PFPkV@;S)_7nw(U3+Z)MqZGeW~oqiwn*5{6Q$qI<D;J^E6feEyRyKM88Yfee<k`{|bR~No=nSLD8L}Z<mZ?f(-zcF#B
^^*cB9-#3L{Him1cWq@*j1MLC*psm^RepGj1Eup;lDaZgjt7A#mM4{D|AZzPRQ|cbQ*dEc`bh33GGR+K2GGcgt}eAjg*Q4w{+yYs6P|LaPrOCtxDY;XjHyHO
mGl{VvLi^4m&LLZxPf%}#&^2KH;L|T<zh-8aNk;F79Do^w?jCbbUGTuYbt{kd-TB7tESG-gMiF+Mf;RO-AhE*$ws&(<MMnHr(@_>&Zx2I_*s51A3y_Nn_><3
v&k1b5kmT2t>uElTyQQ3CvEEz)bxi^M#%{4G@bYQB)=Fvhz2Fb)D%qz8yZ&B>OYRV19UBnwI9g|(g32u&GpT{?o+$!iLtv?8t{H_Cb8wS><|!mP;a{DJ;ZXA
rU4f+^7H_$fG`%iX9M!aZ{6xRI_Q^lXsL2d)U)WQS7dU%N$Iwf1|i?o&<Nf!6RzC@3ahPERDxg#wV%cyl@mc;5nKf?Ew_|)`>nY_NNrf#5HtoFO8f69r8Gex
VFT2yAFum@LcGq~en3^SJ%!yLz<s<V*Wz7foWAtr2+TAOJaht+vM|8|owk9rphDwxQ7uO)Hj06sp#7n44wThpb>$+5H@Ggzt+^?H-)&vdZ;-~W#pZg>Ekgy<
zCSRm#z?olvj67XkV92BY;;xJZ+vNX7lb;=WE4ghEf=R^)9ZH5o(Xx4(h&OUK>hy4yeS(zxyW(a$2vw_jdaXC`3rS`>+tlapxP1LvyDO*iTLo);E+uTbTr|H
mqqN*s%>^_wWI@_dLdBU(aL6!@PYVqm1njE5jR|jT3M%efa`>YX#TJ+zk%>!lA7mlMKp+=o~jlY(;u)UC(oomrXS@8hg`kd>{%Tj)d*~#Y^q_cg4}D<aKV^Z
IS{_D^NpS573<%&%r~6`8&`o-^O`k!qAvMk$?wb}5yt%j4f*+q9H27pAHn=2xlLMN&iGesy>AU{BC^%%n{$VyFIHr*M><yy>Zf0WtwT!BtmTc?tGK6t`N?Q?
tj!z@Z&c>1tX<3d*9p@tUq|bJAXu^CqpkS*_I~qrU@WyRU}{ro;(GLAuw&NUC^fXlR5!xMmZFHCz9G|5nN%p50ofHD`6RQW6`G0jh<AFTTQ&a9B&lJLh(M=2
AQtcwvHHqQE+AMBABHtG4p#cuF>#bd(qwF}Qv*<@3xqM=+DLwN8R|cBOzu{RBL5L1{f^6(PLkYE{PykO<cJz>{q(;aWtY!2Wv54lh2PB77qvDBRDDg)YX3Sc
m!%P2A#=A@<4fg2R~aY%^%MBnKYtw(;T@C?xDTu1FsjinLNdwP1Usn~_M}n%f=86hq>hjuH-%t0X)*SSObpphU_Bf`orD%S%NCgO^pTm&jcym_e*n0THJeWZ
UhYA2E_q)qO-iyC(tnD>7KM|{`A|+={$p^(rwJ7{=*k~z5-G&&A9(jU0XaqUKcXT>eN;OvD4;VQ_^BGXfG-%!Dr#yRg^049Menvn;sZivKA+mtDyZ3?-V7}D
P$*I)bWfH(K}S`aR=Ab;e_WEe2-xHWzkNHwUq6w&CnA<R)6$a&<S^{f<4v05bJ{_VkDYhhT-XQ@by{8@bdmhzO$Ig*&f#NvC7=Ye&!W>Eu3dA$eet-QBk#z}
wl{EkpA6wEY)Wf|&Xo!)RN_|MuLpPS+D)@8<)?Cii}RIWdNyF&tbm79?B~BOzrIH4V*&Sbz}l7GuW(HNj$2*vX?*s1oB2;BMg%?Hg57ogR@({}6+RpQwbqqK
MJu%tnicXVco})-wImLf17>Ue_PoH><Sz6`DWPB^U;;XM;^{dM6t$>r{p*B2A{@X#*J=FQB3C6*%N`CB@+ygE0<M<ICbv}a#OE4(Ag|xgp|cK9F=~@c^DlmN
NH<GREEo63eF>i~t)dVmnCp|ISZ+9;VM`xUp&fgZ`Vf$Y-BKx<KGUOSNF4#Rz@q>-=<fo^OyryZNds+xGHv(5Z18r0<guyF8vDKd$Kuxa&!_ANsvF;2LYyp*
ASUfL9H#3O^V@ZDWS!;<q_Zi`?|}~F)e>dAVj4w=mQat*P5ahFLOJ~$wn4&1y?ausOY{T;BUsNopR7$qp{dGvkC!}40#kSm@zsC7mecl400lGx=#o+FaSI=T
h;4=$9ZE3m^*KDE_bmqvVjM5sMRLSE5W#VKl0QXG7JbqBIiE0gM=;f0k9ZnNFoxm)1*Q{d6ejM6lLBU-@}JpxD+Iv_*BC8m%<3bkOC%^4T&3?xc-VPJ_QF4j
MMvYpP1Pjn6LY^hj}zNw+`0h;cW&a9MJOzUZkM}3_x2UueFrK+<9IO=SNqC7t<yV`+s4<-zauZTxukK~4Hk!$qbb<w<Sz7t5bl`&U3?F8g2=%J07GEHFhvul
7x{+Pj!!*XG>p7fjWAw+<lT0X{|r`zn`{Cym`w*gHRma^E)4e&ME^AyWL?$zu89W&bjAms{Z`D^Bv*#VB|_wWE7My0z79SMk;qkJg<@8bn|b6iciatB!22-S
cUe6?A&ReDdg`&5bW^SpFk<{$?t7sVe$}Gic$h{8S;+ty^s-~Z{y1Qb(afFsV+h37Hm~<gw?Z7*cGC_^VT`Zu6gggt&8~(-A|XaMG%xG5$QRH+V#h{Oj&^11
g`od7AB*Fza0A87%c`ZRoRP(W^dm4VIv~2nP;5qarQNt!?VoJc^~r%nJYtDh0<#fWRxO}GL+<JP&La9!FbJ%23Um3qJM9HQyX~<Q)RI0r<bB!XkCQadxxyY8
X0TMk!HD$GTA(iF?s$-PJAL<+_a2~O4Le1q`Z+LurI4Zfd3u$Vzd<l~i*!eJC8Ao}!En4L`&_~zFJ;w8VD=hAj0p-ZwS85Z;L%KwIA~y690L~UtP6y8EP<@4
jx>H1y^M()su8?+SK4|>z$(jXUPN!4B|Hu)#k$`m3lq;Se2F&tJ=rPd0EE^vQ7ppUvjFKs=6ix4Jn_*1<i@hJ(DYc%YO|H^HRmIB<)kP@u*fUcQ-J>NkTqb=
+9NBrHsc)}+~D_bSu;6`t$eQ4ZMe7Tg))CY1%lHkI!B1GifeQx;=B6xX&A+3qC5;Iy7HXN7KdiF+FZu|kCu(SKfX&KDPEcw7t=Bj6@JCBnH_RzGBdI*fC}=?
$b(-_<^w;y2Km_Ue_I>8YFmk_Wy0As78MWUL^%(v-g@jW;)@-SyzrxpX8WJ^m+DxEkb1*wi|WpvUI8jh3_sEYPtSVPpR@M(g!XRLJjU_537i{D*B7s;vHDyo
U#q+qK<05#8*f^qbMviLK0c?;KV@Ih7(r4iLn+~a&IEuVr|e_99CmC5;>R!HGzt)bqAAL6Iwq!GugjyFK?9V_2&=Zfme%%lg)l=;kR^ruH^Vb?u<rt9ZTzHh
sf@ojx<UHhjdB7v4b-9)uh<4iE~ea-;mwk%$@1q6ub3UTv^c`ZxO3LD59oUn1h^HM24a$7L?^?LWob{tXd=%4W&%1O9r{)@NV%LTGWx>*+$J+Uf@hB!v78Id
4o@OaEl=2CzcW=yTUqV(@ZXmgMIbO2m`FNhaf+H2Be6)Oj7Kd4I?(u3-hbw|RE91p_|*@jK86{RtCe!*W%l2$;}8)l&vN|;8K0_Qv9m8!lyr$8Q)`;Tf@9ga
^a#;)oD&*WM}z<F;PeQI0lQpJp!-mz&kO&8IVpMwsc7Ac&)u0)V{{qBQwJUk<jJ3DsHCwFx$yPg7ESp)e^3EB$ajw9DHY~a`QGSGmxkpK@3z?y1Djt_^*8Xx
G1VEU&B^g@jlgEmZHkZ`-F-7u^X%@SO)o$e!Mm+eNyOMusdCt`a{)4g=x2@p-Vg+?*jPfa&jIsOkS#edSE$<ew1_1TaV99=uMiw^PV6OWI)yL9$E5L4Xbe^$
#80*uQ=iis(kXYJm@K(qJW`(f9_azA0Ug!#|5}gjX+*I2_5M6Zzjr9~wn~L=DJZiQuv21bUoF`k`{@p<_Z+q$!Wf_FvtSf+rdN1zL=Vwo%#nnG@LdAW$4Jj%
|JlRs`r{r;VM<FHHPbtSombAIv6KuZTWukrvGoNlUT$ldZm~a!`t9YN>Uk-|oc%|gl3-r^hCYb;_ec+Ui}m4v#C{C7%wzloxb5$?oVJ_T7<vi{6WHIGu#Gv-
R^Tx&fxGIYU8X6ymm^^jj`Ax}2cwZ(P8_iPAHcb3fD#*tW9+)Lj`S0QAHFPk;tcmOs?IZOw)H~Zbi)+|5vCYC@VM@Ayy#xL(`wbvWv<$3j03B$(%PC`d-zs_
5Kf!lBfY@fBuNj)Y5`F~xI;%FUaT$?IbAeHWfM4BI?hLIetEd6nDU)$%#kn~JzgQE;tw)3JwsJRd%HXjAp}13KMwp!5rNKxK;!r<EiueECJ&PBI!y$6k1&Af
DdHl3t>V#S6UVcDsu{0bt?t+FTVVWKW1Xt}!7XqHhrL1P8O(k*6gW*_IA#64(hK9Fwf~xgj<C7;7NnQRDD`Gi*f9c5J!VDe;m9;<TzcyVDWnsri)_WLlM%`t
6v^t5Z!&cndWR)j=t1Q^n{3noXd&3EU)t8A?bDzTRuJg4-+Dw|2=LK{F~uKwv^1vhXRu`5q@S_DEefrm@)+0FRpx500uf4%PB-t739poWMHl!0wCHZpASi3M
vUVt83{!@?A08JMoAwtxgjOuG8H-sH5iz2SnxHp|7QrP+IOf!fu^8zMbR`=&-DjP2Mkwvo-ExpY0i6qp^(T#-wGCJW1(I#|-0|@Uh^&5Y2Hx1<rnLsEf@Agn
YEaexI&NDJ7R&e|-8dzMZ~DOf-NX=W`lwQ<h~3iVDf7M3JHt}efHhK9OQ>LC+Zd``@IxTKQuY+KXE)&0T5|OitITutmoo_A(G32y&nPvMNOrTd8Ofo1{gMQq
&k=*8u(jj&iZF<aSWE4X@Y-S=vdRAaQyeG?Gc=*}Mn$sUmB!UaG*x#b11oZ~UOAr`c2)Gl&gzP8^0HR)ebpa14X(97>NII^>EAPbkUm-(mkM^)KcazZ|KNQd
Gs|sYM*ZDgNnh65GW=H)J#s{@QQ4a0jJs1X?TC9}QMKXmMj4c#EyZF{)r`@Sxn|M_sKI#l+j}AZjGG%4^#Gz4s?3tb2aZKTRIpX_%gK))4Kwt>Bp0Eln*Gfw
HgzVQM7RQ_z>4gMX?|GNe%JT6|De?I3{WGn#?<wRzSQlMK+rKXMuw!0lzKONAhL3=OZf)gD|Zqk#AvY4qh_O&%e9RaO3V!YR*<xjO`qp9x)yLQwycB8g9iOw
v)*;uajCu2ssj7j`-)s?g;)YCXI-=-x)LQ-D@iC$ZszBPB#(vRvOsYFzSCszc#r98ihhu6fO2?Sb>o*P!PzVDJ<|_THJ#Q?sSQ%>GFn>{u5*Dvv6FgSUYQIA
&BFA%ce;P~7N+b;ZhMg=>SAd?{kIKf9maFl!f)Z%m}Z$|*=Brqcqr@d9T6xa_Hz`_0Cw6LzH)?#gihp)=|6@Cf?aUh5TD@%x?ut|VHJp$CZCBQyw@9L?;RiX
3{3j*K={OFCEOWYdQRCBXeodm9F4yHLa%-~zeif8eBrn%6;+QCC;g97DYPDK&Y#&YKTx6F3>h{JA;P<o8iedbu4vc69iJ&0waWQPMm&bRez%<T1A0^`AKK0d
tbti6ygxZ^K~PieNlo&V_0pNSnkT{bl^#VC#aD|CihrSqDFM^oI(#w_cBT`B<=U@cMAY^mD@&V~h24Db3;;uVzSAjWA-}W4kswz{OSWU5wdSVIsrd`r2@gaA
yOdhwr(pbv9Q;CZ%gq$Gt~5c=8Q`M~`)&NQK0W2=i9!!t^nm~d=v)+3T<Ih^KO66KgQhdv6*3L4BNgMY1HC_T73+m;m}ss`w(-9GFzkSQ1b)wt5SkL)RnN*<
3g__7xr6V#G!+RU0fSB9duRa0hUg4x;2+eeX?cS8Dp}m^xm;)n0#2r*<V+{-q(8-cLdn3Zi13kxFNPtFdN_ecKjl?mu+l9>uv?PhjL0V!gPqJTKoPODpbJ~@
t?$eN7<X}n5~4kA8jf_DLYUu6_lw-s2YtQ-#T9-@;mL=4Mx3_k6u4>LAE1?yU^(rnP)bqw$E&b>1D;wyk+pxwN$mVQOBn~*&%Y$7!<Vu{_j_Y7lLSnbw8}zu
zqZ#>WVOrgLp(CBS8SgA@AF)HHb*-AE5E|DiYB0N;a->@A$Grq#DLZD>i<MLs8o_d_k|{r@A^p)9kv-6ZYA*2!ii+w1U#OGS9oEs$8O&87kHB{Y}m%N3`JKZ
H-$U$MmZZ0DtV)Lsx+d)0-X<niL<^cjv?|DHE&<Dna3!>I*6Za>yY&jRGP=H2|O>(RNZyp`izRs0zZT<hNp%JIC+r9M|(W-xEk*j_#I2jmUrMvNPaJg!Po4l
lvyZVX2hy|x%R7`FKn|!{bLQ`0aaGHDYVb6ej`VV&1|U0aBE5!-WBYmWJ_JA$@!-XHxaY2p-F;!7Zaw{)$a{xqMeQZoSfKWA*A*x(Rb>2c;pWO|2g(hg*Ykc
WDHKBI5>n34myI;fXh`TDVGYiw6<Ph4W>%M4sq}6B^Rx7-?2V}O7jQM6pcRBrB7syyg6C=Dh7I~ijC->+i>co-+lt-wU3>EEEy%^%aB@}wPUy3_Bt-TRBoIw
f8x!dpVA@6q=V>{iT<NuKj`>-X$ZJ`S#e{AAJ0jvgj3|oFtm(>-dZJ`-~}w4k09^p8g{U%=t7L{ut^@zYsM)cVWTA?#Oi7AqNI!WH2>ZnV(KF_scUAA01oI}
96Wk{8w(5#x2iKy^`3wLkM^wp<D7ME%<D~yeQ#m?>=tz>4`+cO3uKi?`Mx^kwe>K;kF0oECUMegxsr!4Y7vq0p%P2;duj+dQFyLq9bKc56SKBg+||+?-j)8i
Vn*Yb3us_yd62U%_-v<|7*(7y2yU36df&XaK&a&@M+diP2?lYeif*hq56UZ2FAh+}so#0;(m~3{cW%UypiNd&8ulRinOn`U%KlSNl~TI{f9cJXucv)EL2YMO
kHBZ~x6qfJM%iBw?5G+^SC%gF94?pHy@GK-RkfN+>pIzzh2@6-K&ex5j91J6`LIf`W|=rJu}t$3o${Zye@ie&K>n0qyXzZBkJ`=b;E(D(<-h8r=7{Je@^vP#
j<v49;epO2KyXqeQ1#ILIK~PE%Ku<nrS3I<j#4&dJ<I6?smJP>nTTk64RDV0|DDwS<%z7?<b+fH&WT(-h)jsb)(Ko<D~#htc}ylQ^1U?-;SKGdbpTXxoe<ts
NZG@#_8$lL)Sd^o1YkICY}>YN+qP{qX>8lJZQHhO+i1i6b^n3;dS*`694$$WfvM4Wan9|2X~b0y{2vhIYg@_b%Gl7^wAaTQFv<hB*j~-3^GP(vrXh^M8?&(A
a5fuNe*d~q2D2gFn(il|7sTU1jLN@7D*Wp|Dq*p9%xwwhAQ$uQ&wnLSVp2Te^hQ$XfT7v@rSQ<d)ZH;`K5$q>jX8?%$zoRIw3GGz>*9%y_~gE@a`Uf??}6_w
QcR*`=BLZ1umT=mpgDrYx!A*LX;Ml$Z{Ph3j{@-tYM5}Csd8|MUcMB@>;}><jYVN`T#^3X_Vur;0cJ){a&pN8gvk<EG@)vqSuVHWuk5!+l696Gce)==a@YM!
fizF!_zm2<FpWc>N8+J?<4@bo(z(gSc_f44b6=s?A2xG-c%Z8>U~n0)-K_KWq-GD?!!Lc6{81VvUsAb1nf~Tz5*bvO_iqn9tBp{?dMvHO;nOCj&a5gh^pZ(t
;LB-r--51II~EWJLXA%j|Nk%vu*FFo@B#|cKoHjP$zGDPDDp@ea&cM1^+H$v>Vzg2X%KIB#j(30VhI%x@$&SIm1bd%c3ln*k`nn5u%22L#hD(c_!lpRp?_tF
HW)H4EG#+BRD5a935-+yF(;Hby~?WL&!wy>ghOpp%$4ttc5sNX-MX47rQDoZ1RJhzBMkld8G>4*$WKZ$=I;WNby+G92>+GQ2~v3EQ80tS$d0I*MbXUkYi{2z
F91g@66$+gqR|?t<-S()$8n#-jk^~OjjkH(1Vg{8=p7jpi2hZIS!<d@QLDxJy?|0K`yV#u5k<hCKheev?xmTuf3{jR{fc+G@MM9r5SfgKMv`Fz%xhnJ>JE!v
!HwrK&d*v4%H7-kv`cGXM+lZ-gUK^1#`T-{gmdlRAGueO06u7_zbq$n^YyzDOGO9RucQPRY+>e-76VT#=Yv|-_9}iGH1tnF)&4~_<b|vCz^}a8Z9oGVgt;O!
;p!eed-h*08mFRv-#7o$#z6>9V>n_Dg4-r#_4j5!e`_CGan{#5Ea2Zv<iu2l%=YJBm-R*O$q_SH@6$+cWyKj|Ut?Xd*e(ztWnu=5FjZ%oG_q}0qXCd1fvzP1
C*4gr8GT_<KK+3A?2%}(M;m+|n*D)Wk6&DOJTZ&zmTnM{y4+IUiKGqPAmMHk4(Czam;Km{F^sk#reyg92e-<-HGFfF9RF$KpjMucXY}rui!H}_>;mnJDAtyf
3iy9^Gy6=efk%HyjZef9ud^rfT0u_<gKnZk8rN=|WuAz`WanuC*i#5KXF8aenM_UGUUdJpK@F&t2K3pUP+HS7WgBENnNyeYtASNMQWhgUqF;twpJp!Zb(5YL
Lmz}-vHpe}LY|Id*SyYfy-<ne^Sah?R%f=~8`x<vwhsE&hN^ZqFJb4;IQx=75xc^|GDo+K`CUF-MDN`_H)yD<dVjKqxuw%fcHPaS$JO44itOgLn_Xhb%}M>3
p$mLW6;7$QA(8aK6IJ=IjUvjFqEH$eIAMBfkFt2JP%6Dd%|RudJ*W<$H3>uD7yfEBB-(Y~@FN?D;_AVx^uYM<#i%VESmwpfkqZp04Bi#PBWd|Z9i7F0ZQ|X!
t47!A)1o?C@AMceC_>Fg^i3x-?Cb5+sx+k?z&kBa8kZ763ew)=eJX5DmC>6qp2iFO(}6Wvp(v%rgvy0~PFx4%#<t%7wf#bZF5SuUAMe>!+rauYt-N+llf#-1
Q~%<RO&7FZ^H+e!N^A|!@)^;%t&Hg`YBP9ZTVu63K}bAs{MPU{84v81(x5D*2`v&S)PHUHd%mLjJDG<tBrkdzFDqRws1Y<2qbjF@C6lnd67~IEiXCyX#cASW
O@nr)2})2*ggD5w-)hS`3B5N&%n(>Eh+r8-hp#waa{p<P-KcC{miQLSit0*YSo6-SLHy`%gE3bgi!>K_WQR%<q8BLVav+9;q~LGlR1BL<;HY@hYKkz5JSD>i
nLs*$78n$xqdTamCGP*)3f$<9(dK}17`?wUD8N@|Y&)GBBfTe-#X!RT;Gy&t(XmEbC>JOzHn}5dCmhs?RZri<N~0h=6QK|V!vGb~`NJ`&=7-OYKo$RM<LUSd
yzAfTTO0KrbSlTm;jEy)_=^HG&Ty6+mROeGC1);#1nNV_?J}r9G!jnxSB$2x3rbDpqWI$ZLD{pCvQ&YQrQmGJUxxXAnsVofOt3^SkJBTwm4!MyBE;xiMuc}j
jCZVb^^miUcHE;V*fJUCfMAfj-fudnFH8bP8j^;$i#bFgzOtp<KRMuEFFL?YOITn3Ce7tX`=pKLFZVDJIe23aq6uRLN{F82e<vIm?~p6>44;%cj6+|1Sh*bK
U@K5Kd~hgnvehvl({yd+q-;7!>-X>{X|VnXESRK*{;y5cK$YtDdO9RPR>bo?5Kh=E2x#qyPH!ow;0||9l=mV0e(Qm2h53sRc*mbWp=>kMt0i{j`uCgNbNLGt
hy`-kgCCAU&Wo71)<4a@mY$EvKxLeB`Z(;X?~K1o#hzr;*<+L_M{FX5AkEh4W@ex)Qura#m#MO1;V(FGOFIaaY96yP;g+-&`i7g_uq}{sx)gOn_<!2C55zaf
cXjQmyAdT04pgj=1ci;cTIG+bqRTH#&M$HWMM3ih8Yt?L-K9*4msec|X0iOHWR7Xf`ng4R_m)hv<#V7KxXsP4>h^z{GRO)6^jQ#+Fd_7~wX{q*sGj}+6fs)@
W`)u?r|0dEuq7U-6aeww@Os3Yp~!|o8D5p4P5+Ui8XVSx4SoB)zF1x$w{mMc=i=X_KB#4MUsM~^Yoh9*a0_g8YI<W|;Wq8{GE~{N_ptB{C9V4J=+XIyisz*h
Evj^q*3Ii2O&V-U`KxTR%g=Iwi3cQ*mr(r^7C12fX`VSZP;hhQEvYmR@ZpUJ(k?RnHfR`TaSB=-+6YJ1VUhmE+lNHEf-CN{7<Iw4By$bUAYftJ=4PZ+`>1_N
O+_C+fnHO#;BfN)Y2z&Tg}=`=V$_j!Pn2DlosAK3S?7w|8JAQni3cTkcE+fQ#A?%=S;LLpVLtbrGW;41D8pu|*;C@2ETe@MsiYUv$OzuALDrH3{%O_DBIGVL
Dz-fJaLUAAz37UhMJ_fd5*ZOfDKx2n!o0Mkd}v{?JhCQNKteg>+{HmJ29z1rya9&;dc;DTR(*trVy}eCVR7Fr|Fnu6N>M960xYoTUc&y`F!?7SQqVQ(#N<Fn
+CPDiArlv0PfBas#w#{in_`!)chc+$kM9%2MfT&(*dmJsnSa~ce%{=2zqJ*v{%KbBhj2i`3Cip{$`u&0?alDJ2JPAjNpX}2y72h$qYisvt_$luTdCQrR`9f^
OO=0uvOOZKv<<9hPLS24*CCZuNm(_O+eBiBVE@zT<l0^LZ~B**^WSe-@r+`-L)0)H5DxnQY1fxf$?0H{Aa#^(*T~JGh;mcbQ$cUtI{p|RUA`j9SWjN`j70KL
obr(H&ehx<n*TIt4%iYoA^t8${w+3|z@i&wP%MS6?&#H*zCS6AU4MQ^RDYJMe%IJE&rUsajr2;B(MQja)CQgr&yt5P(LC<`NKSeGoWXi+{&&n@OM;1}m+_@u
-+T{vnL|2DxJOwo-xn*0o23HTeVIQZ6aNq@umOt+Q6jC_#1IEgWS6x<EI8oY%M1n+>t1BrJ@(Qcr~~j(#2+U9Y0x_kW{+N?ovrQ_OqWFYj8*gFQP3=*kZFA;
wxaXc?L09?OI>*DGRS20LHLqf7EPn>YR(ONWghni5U;yQys7cIf`#l26kwom|7ozL@?<a(23NCDI;<94SBq@vOPKc{qc#HjrPQSJ{*x+9kai*qrk|08vVePH
pAMDc*pZM&i83BlqO+^}y2x$NuhFoMj1x?Oe;OQ5^z1=cC5?dPDos<b=O*F;&u|sBg8t-B>n0~`Tjc{R1S$N(4{+4QIW(S@<Tt*97)w2e92k~JI?(H$&%k|8
sDODUxh|vE|25x5zusTu0vFoQ7NW%CO>vYNLWVtu+arIwd>7+e_-ycfz1=cTFy|yUqP%2xtrOHzpc*_-iY-0~djKx=9oHF^t;KqI*NW}`*Xp<`i7tB2jH9kd
CXN+t7%>#0MffsjIG2$f_Tf7bq8uaeW}NwME_46n$!c@Ml=!{#Sc|23xxMcazC*OrpJsMq$4MeM`MmyL+giC)OKdSSd=97T=CafaN~a_k>S8_+AfFA3e_Jm)
AUMH1nIFCZmTu8i(q~0#({)OtuT%S$Cqc^T(YBYb>z=veCcUufW`qAvgNGPzo&xS$Nym9;wVmCk*e0isNxY%x*R`c<htB(%gofI7DGRskwxh~lP!gUVX_^$w
2pDbom6XcG^I%C;pCG6sGuI{}hUof#jir!HQ5iV5_t%|$I@FWVfZW~V3bzv0DYxp`YBCC2{>j;{iTwOzWBnSM%z{t*vwNQ;U32Pli6;$&ieeJpDxIj46G~Zw
U)%pR0}qZ6ooD;Ri;WiA*ppvOZ9}S`AdA~VVwfLzyz!X<nk>1Ky;lxL;uuGw4h``Q_iI}P`@d=P{TjDA&FC~pKBAHE!*WL8-v6&f$p?0jQAWcQiwsxqIoR^W
TJNRD{TUG{VH%9jcV=ej9J@ra(T8{Vykv^n5yhaq>P$O$3CnVc&O%g7i#}wcL{8-ymGSQ9L-?n)5g}1tWLp>2)v*meGv;gVL!K-AV(P3At#jFR=;u!!Y{WEr
6W^5Za(!b(L)<+Ri*RKy;<ro0wl0E)R0~%?&~0(4{))>A{J(a1<NnLXSvuaThoDCs!pSx<3~rVhszt~jCycWw`)a@4YH>OgWx-f^7af3;ziHDPiAD_`(2#j$
BK>%|zFaDDZhnhGM^Q5VPeXujoKObxE63mkJfz0?Fg>|TS+t_8mEVrc>+{UZ?`iqjJvELSyBdc4XxOnhd4a(mSQR6{Z*4UgBU>|4j&6PsYY1lg_&h*B0^LZ0
%w~n_8~uevD#u<HyWlD<m@EG)M3%kj`-iRHCrHj&?Hi7>40sw_S7g)J_f*o^6raE>v7{?PO+47ZpS;fFW#1a)m0hKuhW7v3Mi}MJT+it<XgN6L!b=(t(<`82
y0RdkzFb*NnN8Z!i+4@01z@9}<dEi%Jwi!56;sS)knmv8whwf0rvuT;xjT4rOpXJh^ndNx0VKp@>U@NY<NQ%PdRtxq5)g%7qA|)?zhc#4({XQ-dM9WkXrr{Y
OEkB=Pz*gJfE6hmbs=y5r*l0Ke2*x2SuktNcge@~|Jt4MOZKfZ%4TCqzUT<y$NLO}-g5jLR&~dXISx7)h%6!+?|}r_+1%t^1|QI=vHmRYnURJS&x<cQ1^%yz
hrg>EN_7@R{#n`o*WQ_h_bvY3cI#`Ojy>mj(&E>YSw!&eIF&;PR{gAHAm(4(lW2;*I0|*Z?o@AceFo87ddw$?{kWO0QPkjsuQ_O^TnK%s7!Li@K*3<$y^i?h
5gf`cP9?^uL=3tBCX(JVoa@X*yu>Z?zs9rV1mwRKe78@RTc&o8{X|Q}Kx9I44B89~$9QCV<poQHo^6PvW-tG*A?$BSP6UQg>yOIh(k*GNuLKi+>ewg4Y0YKr
_H-xLZKPbu6)Z|&#*g*QUiT7VOU)y5)1S9Jz@Kv%$k(h?LOzl-`RAFPBSZbuuxsD!ee8cBCCfNsVBv0$YYGO85SX-r=(XBbUF82h0N?Is1{U4QPRg2EZx)_-
kR}Zx{meWf>zOPvlS`mLQ}M!SSIF9L;Q7Bs=Bfb>GORI0aaw=%(UMKQLB2*?w>*1giDdVC#i(l=hP0lv?*PM}FvS%=L-=#bc=@OMVjh`ARX?G7TbXx-)a!DK
@u!B??Ee}gd!S?I5Lw}y98A=DNlH~CD<_g#R}lBxEs70n;N*bnByp%)D9N`X5zg2COmx&G^;QZ(x8H-9l_$OUfvyZ6lH;jiC6sR5|26JApc-i~Nv@}HPil1U
>MB}gBWES<$u05L*qpk-bfD_T>gx0w;DuD5H5PSxf0ahA9I60DbsxT61a9bL|3L~RliH}C4AIX2YhrmCmAPi~d?;043&Bwz9PiHM^YF3Sr(hJ}EUAG6?>6J)
ioTsPe1h0&!r?8bF<%$$kd2354=D7&SbI$E#G~+!b`XiuXD9#H6eVEO$5}Dd(#jbgLp(FNP_law+V%6UwU^Uv<lSX5BP`s?4Y~w&U}Q{*@S+RjM1jg7ZQ^WR
CVh}&d)1yrzWZ93aSPZbkfHx++9wuCJwHn-AIk^NO5+Ed(60ej#+JCADwgf`bKkFO`FEvQ*C)}71cQIw95iHnFp$OfK7g>m3#;~=b;|0E=O~qR(+>tEA#;tG
q6EA3j)=y$;bRs~q|Xba77sgY;L=3gAe}EgZy!J&77}<FkNoGjmd|y7$2N<0P+phR5PbLE<3P*IlyroN6y-sLCBf&n?M!iZ`p=>J(y9R9N{1!}WCXi)0o9)q
sM-{HU5&fGsNjMkkw_jmvT3vSUUw+yF?s$t>@=@IZ~{h(M+|ZESg}jv$C986ZC(zk$66t*ja}1=3cIO{$+-xUb-o^Srk<45Q&ZFXln+NSu%fC-$ocwdw(Lle
c?FdjmvJYgWP-!C!Jq?vJvyagxgL@rY{Evr$dJslm~353oY(|wUD{HVlHa6e{60r4Cr>~7<BIaLNJ=|FR$yDvqH99*d8*~~IhM__6h9#}*fa8Q)cuz~+$`uN
f#KV=QS<TOBuxQDua~o6L!*jW)U&WBxFGWl`3c$MVzSY^8<LJWu3vsVkWseYN?sb?Q+y^+5R@}}Lvy4sKBf2GC1<{(k^m_`h5I%EeploTJ8`3AZ~4q)m%ZzK
UVcx<XHg<iT)X8gsFdMz3DI3pJF@xOccV0T+yv>6B(SXS#|Kd0HdJdmM=9LC9f`@{R>T1!U03PZnlSNJ_eM%tJV=3lj<L<J3EgS_|1LJgerAol_LO8kZ$lwT
To}Cl`sl`KTQQzfV;ypDcwC1+T?XX)#}b~q!QS8_2I~WR2kqQ6%+<9HWAMA;jZ7MO%Tt+dsbb1srT9}TYv{$OKB)Z1&0#=S0e){vJ9H;PHr#7Y`;Ff&8^)UH
YZ6im5b1n1lUPT*K93uNLO|uZSKqW!(a%Ga7k<cwywtenzp}M9nwtZtA5{yvAkwooLj5OH@Zko@425J)=KPsiQzYOkE+lAyD@A+n8$Ho<$=V<kXrnp4rp#Pi
9w$Fy#^|UGN|yPDsC=V2Mo|t9(Z5<mM!-?3-RCpCSw<A|+BL_k@oi`(_`9bo%OtSTph2LtQ;Sap7lL3XVa+?|ftKL>(uxv}S!+f=-9PFzTA5yzL@}+3!<;r|
=7M}2Y(I%<OVabir3GfJ9<Z#c=GfJ0iX{+?f$A}B$<tXa6rX><T}-eBtF%&<k~ay4rZW|xQ<^Sixd~!B5t-arxCRZuav7x6CrlwrHi|Wk=zru#9LwOe)4l*r
u@X>F?re3UuWS%e7x>wt3V^=?gHr7s8467>KC;xxoNjSlDs0Ou3zSd9w<hliK{FeRKimWnfP0uPXY9E|USk!t@ifV1LkTeH_ACrkOdf<9ZS0cm&4Jq^?GJy{
Ru-qRAwHex4OKUii92sms9FrhqApqWlJhct64Bzbd}w_<CQ)Jy)B?9r-$kl~00|HbS{5&}5%GytNZFCmklN1~hL8qKLs?Cy`JwWSQA7y2|6T<%Z3~GIdhPiT
zQn$xwazsC8O2%oosaf#gYl>w^Rr{y1PQ<lD5$*YN6e@G13Z&t+R^vKTR+}7`+eyiBj;XW;EiJus(S&n0x-PYRNs;JXXh4s3-u8pW1ai7b+W5KF?8p2g=MW;
y95B1z}DYORCw@acz7b@+>IqXPU5Ue4ePeN_2ayeT{HP~gL1YRp8MRr!I70y-J$2%9DG|c)=ub~0PZgWUR>xlL*8mEzj#)io)QS8h&ZMQsV0NCUOMk9@pexJ
heAM99e7fVI%#C)$hAeJ*V3HU(gJk<asZ=h*(NxjeV|Ae1TinU(H>rZh{i{XxVBg`C`ULs9juh@04TU04Mcw5_=AjS3$t<R8XyqiFZ6C3h3{7#36e!20=5rD
xafcrC*^vZPgXGJoIKPsktuTR^o*`Jt3-btfE>n1pPkQ^xU<xF-5wtH42mT-8P-&mV2Zx<5QjbR3;<7Wq+OI{iu+rcV}(uo&njQ!HqUlB47DL$qFK*bBAPfp
|JCRhzHoSEQ#8IIFjgQ1^fbpt{SG#P>8%2c8w<*c=-JZ%f1g<|iA8h;iSX}RVn>U1OmZAgwHWn*%BJ>A!PxW5MsXxB(_N5ue7tfG<_(W1v+6UNx8@aKxpDtQ
c=v7m@Rvaa0YvVhcRp&A;OH8brlAbf#I^BR66Z<kfXZvdAa2;VReH|{acIm+#svQEJ3=RfhTJED3Q_mH#aZ;K$5d`)7Y3n(;dUhW&+z~kaKo^4E}w-ur0dGI
w`v3DOx7hMZyLWyZX|Q$mAX`Mu%#lRT~zGHrZT|okC@h!g55v{L%`FtmMQdl1B|DSy^&W!DW?yBcp$-c->u}p1$+`L_7#r!ie7lWL5hlmA>ob`%upOeS2Am(
!lj>pkjuE+%32YJSP$yN1>pLs>S<gNApz9M3dZ+I9Si5ubw6-5KbF|{0*tu~Dd(4vWyIGc7Ho6kl^~TCFAlid?VG$1ES<HVdss`tO-}|HUYZ%P)GZr}$7J-<
K5xU1vT&pExdS$Jm*qhl*{RmSl&YZJWeV_zc&iETrVJ0xT|b8r2jEpr{xSsp<(FCyFQT`=`8H|379fv+o*92rCMQU60=HV;G?v&i=xCqU6*UHA*GO34D#n`d
y(u0)_3}ceg2#bNi9se->_@Hnn<ih~<C~KsrF<7KU7&`wGW$Vp7rlhtuSQ0x9g&@$VepVMIBhJwCEGr@BwAD<*}t$JOA&ITPYYukI!$6>A*Nr8=S6GY*|{41
lY2|wDm`UVXO5<Kr3j&E#7{~&!X5FNm8HKLu!!qtXzJ)l=SrhwD-kS7#<b0X{5Gm6PI2Iz@2)4t?jf*^Zs(EmIq`QG3G&>Jw#t;gOiVMntG==gp~$vOfGbAW
r_iH8K0kBih@URsi%)I3b{XCLE_HDL>DEJi_pd76q!@v!hD`qO*z!dv0Wd=?28ZNX7*6AT;dbL}*1X#I{Ra9IpQWcJE&IjvP6~<2arWR8<8__kU~MNF*)&ro
8>$<~mh6NWG6<!Lgz&{1O9OuJnU{ae$Oy^E??UnC&7OGIq1ZB(inN_7oY@QkDxPP+O#!6Qx}=74Vou_C%Hw{-tP&Z1pM7p`pBS{Z5Z7)k<ZC@Tez2xBVjv$N
@|*PQ^IM*Z%UryNa>~0LY<A+~b}JAfC<jXf4Khqb2kuUZLt`AZrz?Sa|MCup>s(k2>~TcS(&%?|RHs0)g~KzRb{g}#!Ysl?UFQfDn0U9!N$bxFT=#fW_@O_o
4s>~#pl$TwBK1z2?2B8&R{PedNA_>0IWZ9H##UF|eu_l6=geqb@<|7QJ(`hrbbemK3cFIIh<8Z?qfeq)KzfV=!+h7}`2jb5MOV7)26X2&P=I7T+QA%j;ueS)
;8o6&R1B`QDW@?CD3EXW25twRQ;P|`z`hs;syz;xbBd>AY(1Xi^Pm#e`bw83^^iJ8GIH>mJXZX@KC`$#7j`}RLkvJ@SPJhZAw@4c7)Qm|HWeJQLnCq4+4(p?
FUAGGSiMi>V&HtTG>)cV4-qa`4~zMI{(u^3nhR3h%fU3S2R4a=jAS8N5+X>c1tT;2e#J*wY?dH*(NZ&V(3d(wey2IdYaEFn4%aHRv0(IBm+ZHAK(cHoFq9LT
VD&5}E9JeB;=Hc;`fPR~s{f&9pvNyjlJC9tQ=WE^72h-7?GEsM{t3pjK>TY^%d4e5wz(DC&Z!%0BJcpD(dK(Xo~Lwe`4-h>C=B*7IEF~VCd%$}j~yd$2AwKt
w2YIHQz$jzfh>iX_n?@1lfYuK0D}a(V}297ELSm8`ywH^B1|h#{ObK`+dQZ-r6q@)N)rm?p)X1x<Q7k;$z!;#k%uy?W1|Bli8pI1pM}-j_ciux)tUHnzku9y
1Nf!Rzce-v?>kLyY6yQXIgjAlxAFXaK@YRNSMeo^bRAQQ`yzn-bj?jymp|Z8iBP_!x<E&H$usgZy1`ywR5r4_M6Y0fa+e7m;5hSrs)kG0`D@=e9iXxlYzlsk
%;T{k3N5~(cCQhI0jQh#Qy4J`ikoT3$>_>^O0vEjkj(%IG?Wb4jfV+5gL6P_F7~m6rc(qXX!4T&p82v5jUPR7MurspB?@+onnQL*)2BZa3Y+dGI@&#l6nFHN
qEqtcG=0MM23l#lQdKcSg7hZ)K|i#4dcU<-A<z7g^*dssmi0av64PXdqE8gWP*EiQ2c<fWChmPs#U<^xZ&t<Ag&FCdp0uQOxB3;*ChaIP8twM+s0)cn!=Xys
UC}}dpLO<Rffc3CRgKg65z2`u;7){&<EMER<K~U_;ZlRR(eNZq0iye77)MFppu-uRauB$(Z2_a$Ls-o1LixOn^#g1R2Yg-uTx;AfH3jG~+ty}56oAtMd8Bm(
*^&KY@MUl5ak_QeSXk&<(^9YG8?!G19lq{jCEZy|a6C^KLtT0PQ!>T6paG`TXtjw^2VW%vP=T+s7by&ND@E<2Em~{3%On#M#ZzN@(wn45D&(yzOX7(c7)*If
#Z9B@n+yT)b?E_*EiWx4`N$MnUR>8e@Xmm%Pj+Zni0GlLY(9#F`xeaE7)k2fgXwe;25ZFc#x#wY^T*QAwjoWUnYIg;OWpwa>^NsW=1QmFEd+q0@^-?et~Bo#
3j>SCh_J~Nm0h(FW&pa>LF6Ir&~RvzD8}G?Z)ZNSzMBnzV1xDwq2~kiWy&fX1yt;R;ZG2$d?hv|J4X69V2=`V7f-e5i{J-tx}apoJtjg6{4QZTQG`NrS@^4a
S55Si{OSXV0~YJ04QrjFGM_G88v>aVwgTxpOa_N2h5ejreQvfGu+~w#B7)?)L4SL2{5uI45M&72A&?o%+OR2GomUfog|w9|bFm=lYSO{pLV0aL>TXD>Gm-;k
c$Scr$xR^ZlCRm=42IK{EduqOlg}Orpp{m854i{599}!tX6h)p$+d#wlv<}#B|B=NEb&1x89V^ex;l^=8~U(E-lvF5D|0)Nz}%|GvM@li5CLlkZnQ!br_AN%
iNj?ol2v`Qk1AiRmT3nIH3KY&KK5XCLzs4(>$bysAo>U7*D3MCq!n(wVqJ2$j><`L%pQ6nihzhk37`tU%U-T)6AzMmrvRJ-!4NnP?3mCQ)`;7J<wk5?_<=qR
44)q}*i(&clP?rQ)2NW^Tcg8a^pPF|=@GxsL;!n;=kuhj<P6&oa<XUiF`X2yUb8ql4TRhmQ1cCVnm+-?d)Zn3&zF*k82+|I7(r;%Pv9#m+=Yxx_Ub|=rq1w|
A^@bn$eukJSGZs?CK9vc5@aZd?QNR{WuD+;%q=!M&9+NJi=j>)E@ZZlaqhHt>5QHBQJ5of78LtdY8L1Q@GaE7!r5gF6k=Gy7R^xuHQth&S{%K-6vnz@&eeA?
W>2c&Y@MB?KY*F4qb8w(JVo49E{O&y*b1p$C{9FdEEBVRgtr@Et=O|oe=Dj1pLa(d#eQ?1_H%^}p+FaF#0?4sMZ60^yX$=+R&H>4DODdaUyDCgOmEuZZn2o`
>?NA#8P8Vfj&{N<jB_qykG`jJ@?XDh9ja#=5F?1LO5>1?Z*z~y3`IatW>QG)=@`mF#r~|VVj-!=CyPGbun!v=NNwbMO3)pzCkf*TNdzg?-;Ea<)E>NVHBH8_
V%~+Y!8HqY4#+e$=>OsQF#ZZTr5VBLL5eIj8ZTa3d)_X0UMZEHsh>gPGOM*i5Jqg1i;v1W#+Q3bl%oi|nMrAU^;#Q{gKSaeBL97V0&}cm{l>9VJogo<yw&up
?gu{ES0NNF>C_ww5u4laPFi3~7%IAb*a6iGELg1)lEIzH(S?8D#nepdAwDZc)T69b7c>IH+-003Isk2OjE&M#EHXv<eHDRmT>+^Do9zO};hb3*%*8B~PYe$S
JI>-!;J0N~=;eFVV9~OHZ}^Dj!$K%}H6%S8^b$iGU%+OZ*rWfAd^y4y$+$RV7d8p=Zv@*)fjVIjJl9%=r!)zE{31JVmN~Rx>1K&?A0^A~EUN&ktxmXic!zEr
FFSfvfDc+a;OltW<j*eRVTp4IR!ycb)jXnUwJ=~zeVJKD3*M9hw1M7=sRs;>Ow3w1yGb;Jqt6wgkq4-gt1UP5Bxn8(vhqp?v(`zU-W_S!Z_b<4RzC&Vhu$qp
7y$CHU=bq=m<5YLJCYbxPBs24)6_GhyUu_Kb*4-PWnm)dvld#V&!{?$X;VMZ5JY90#un6V^C#_g;fD>clxz`7*5A6;?NJ*?=D@Id9jRx)IE^}HOOc;_sE$B2
HuHgP9!)g^cFo;sOj2l;V(F=lPrB|&-agJ!Vo~z+#Wa?_7E-O6I@UBt?%3wwcA#Ofs}ek6)uimqR#3?uyMH{1fikINvJC@T{9N$N2Q`d%A3}_%L=2<c@N#?{
`nz}V<Nhkds1OwRq((YoExB!ijA!!}aehnq^x8rjsoP6M?1e8fT9$=AexM#((#Ryd9`qr(a&nrQHE}WM&Pkzhp&11(BZL#j^kn<@V4aU5Y4c+oKBblyC{HL>
e|-6@l{2{A-xo5$#5>Xc7;VYI$#{aQFxr6!s7is3-FtAHt9!v`uYyDfq3un?f!uody8hbq<vzO27IwT`5zY<&&cQoP;RF!!B0Gp3UD2&q=%*W7Q3J>S&^o4s
I~2g#)BwY951V+cBLw+cHmm1vlJ1m3{0>CbSJAL(Z0p-r%}W)mDIMVI%e8v!<lZz|kb{G(+{>dO2ihPMqtJ<SnVj3q@30UwJ`*PdhAS3Hj?m0v10x$*8XQ~I
8zs<=R!XQ2bKOLVsurhg;AC^Pe3&=@zC6knYv=4MXR^PUu)qDpmZ}`pDh}zVE(Cnh-xN?|(WX4@9q-;#XH>t^Ic%WtXQN==M0zZPu#?t8(EZhSOCGtRf?k%K
Do&A;W^zhzUlBAiRdxQnYlBw^Pyt$=D2a9@yWl6pf)Vb@0;44j6|a$q&A|(*#iwu>s8hKI7wsk$?=r(N*o5M#RTW1>&))0d#QQ)m=G?>$BKSyGD2o$1N|&?c
hUC5$>vHr^-$_44=qpD(Y&0qIJ)amjg9_$2Bc4AA7P2H&V2$PaHR50ZV`|soI_cg1;w2dIR{sS`3arJ*rW0N+$C#jT=U{)K5q&B(m&Y(eiq5vA3BixFOQPGe
!cEnZ{#y)mxg#}2D&?fOP!pI=KDka%KE?7Em%*Apm~;y!7iPV8JZvew*m9|Ly~$#rcM~dGPg|J?TPvMW{sEW9Z*lzLDqAtGVo<)WCP8#n8JERILE3)Web+JN
reHch1(&$uz};^nNxxj`5D(R4&1{0%U3^=6GJFv|?N3$|qx_MJGi6;vDCOhkKo_F1P~f8%13@g$#EjXWNx#qw-g$^h{pRAb8ySl@tA}OeoXeOy>Y6rsPi0mq
>OV+s&p}>(QW}H{MCrF(C|C-T<}x=@a)yHN{yQ+m*~0Mv(Y((P>}ev~yjcW7Jtdl%&vr1b2VCX!DIK+8p=-%zWit0>{%NHsHHjfcp%|_G+)0+30qG+_NFkW+
XTA73F`d#FqrX#Pr{95FAR$#Hsx;N~f=!S@HZYv^GU&;WJ0o>CvI^qpXEB8)CCLWoJH71UpS8}af}o9xnv+)wZfYbU9Zj?>kQ+MtinU~aj!0hOnffv8Tg=4z
x%#>BJnL!(K-5gMVK8e?^4^}VXn+tbbH2RjV+4V#-t1=!t^A|u#L@91Xp+b54#7~+8x>0Vl2ZkWifD7vGf4r=v<AB&k$rH98CPSwMMO+P-ky{G69X$_GRT5}
5MT<q0rs5RoRx4G<vJ$8@1)=i>HP0zZBrS%5&>}Wcarx&U_oy+z6<`ky!!H2EonZ|iB8{pMLjIPn%q`_9hSauS_Q4Vw|OeN^3Nsu9MPz`HENhhkd+XmL$|kO
Ul>6uGZ{}+<DRd|^G-=cYmy;g{X%v)gxbqhc-C71p8>&cLE)`^`<2DG<GAs3v6MBt{aKXT^d>8S?J%jC>Q<KA8Tm6smWBbU&e2g>&o(20&ZUep9q!pPx}(2<
geOeoU<WOtIjCT4jiGE}+K9%!%Rnj4cek=;s5RlOb2%%&UgDI^9?1dyP@nlG2P@L3hCGiAAxUjU{EdwOWzJJWx4WR^1qDUw6fpZ%9Zte6vEd0i{U^#rq>TKl
{8}zbB9PS1N4c4CN6Q01VBcH9ml6~67jxwb|Ma8)28xba{G<E5kKMBg*#iU=%2FQz{Y4f+GIUgfr?pB;0A#Uh@Lx?BH{7I9vd@GiP1QJ2j@JFk3EI%|Dmf7W
I2^rVJaWko=U*_+)J%Ipt}`uGXm$}P9aVp>+Pgl1{thdkpCwG|;WnQG9*^j@G(4?Sk7Jj%bUpusw9ab@KsZ_8^$BO9Yz^4j1!Wb&H@yfbr|)>u`v#%dxXhgp
H$nJx&1TCL{OW!}0WAt&{7}`OlY}0M5cSVSJ(NWi0OcCmg8l37MQjip*;;SQLBH)8Vu}dz*;oYzJ?uz~2Pf<!HwmWVl>kT!gkJ})xJt(V1|N?Nk$H&_;*~lO
05%8V`jT1{op$S)Ywt2&jfKlI2KD{n#5?%8m_$~DABv-^7ctZKO_EVwu*4NvzAU{z!4WM6d$}7+ysV2C0O;EHC~R|0nO#C&9faOzV=J0l4}Y@~Z~ZOUC}dtg
A{e+_ILzSN7F2ajF#iMJWKEisH+ZISFI{n`H&5HdKT@Mg>yyBSVylsd=2*)Dn^#NJVh-C`!IEct)1axcgs019Orw>{%YRwjW`y;7Qg({&!}0A&TBNt2ifoeK
kpPR<JH>cW_x;FmH?6)*+!-DnDA3b<93F+gx3AexWB6_+HB36P9GSbvQRt4lh%<5(>3F9ulZ}XreU@J!SyB$!c=J}-8)Bcr_Wom{!Ct?>2DK%lf<>f)=u=c^
JZln;Df_Mw(ADBaqzYFp&K|VH<lPybC8vhu#7_z%bFjfhZj3TDpFAGV-LV^F>-1=1DzdVxfeh1f^HpY0|0PJYcjgNNm-72?f#L7#pCjmSYa}8Xe}RH~epI`e
bE2rC>y6nPFtFo*lx0;CS)+X2V(&J$6g|2|1~ZK_G8by=x~rzX0o$Mwfrs!kWc~4PV~B^FJdIp_m?Xn`X}wjk*Ir}6Ts1o)91qFuFm2>)`z_?Z0qf_iFdLr3
1?{?$b7xIK`jI$ea27Y)#`~V`5@zlj$`kzHvF$ijSVBdu<IPC+s|>auhJToUWd|AP<BAjB`~+4VlyF~&vy*P|V3^Ps<keI`7Rb$PT4wgUk7rL64e*1sc7bGH
KjOLkK1aRaoE!B2+}WMgle5e~!{6aJooEfIG+C8UBoR7I`Rn2d2A)3TVj)}-wr-0|U6IJH$PbJyTMy@s39|DCtq?CNRwM;T8pR$olJKF9wxec`M__|_c1p_6
X9YGbzPofdPis)?z$Fa!$swzM`1Np)AHdl3JZeJX?90>?2XEYRnyo1`;&74W>#B#(^|~B(5hJuX@Os0!_$-YOfz+n&jZ66jk-mr9$ULQ1drr+)ZO`$fWxFa}
L^hs)Z!#H&K{ZP~vKG5Z2F=UOg1f}R0z&*(kIuH$%~>$w(?n~cKZly??z{%ePxJcBiO(oT^sj}L#YjrZ7+PR_zD5La8j6~_WS{$V@x4J*A8%ELr@^~QcwHCI
11L~SLj8L~*Pw)Uw<+hUe_t3M2W{hWMP`$18jhW?Pz4(jEf~bpF_2BO&ko%9$Y|&^)=#`%=s+_Ty60=dcoT#D0N+@;KH<KQAl@pD4Icq>@n(%)aD!4*7B=q~
W?s4CRI&gIf&PmwHtxmVM?DTg{?om*l;UnMH@O6tlFkHh;EY@JS-7uAXZ;u-Qeg{DVd|6xCCW(HwmT^EBR062?%3PPWt70UP6Pk4t7Kb|r)m00{VkxoHE`fH
ATn%CC#*U*@{R%AhY#w_KvhXx*Jq&jY~jwTIB63Pwe+XB^5_e91s7%zOZ)_m*U~5h1Pmyj`dj=uoua}Y1(o`ejLDTiRGEVhtiTZn2oX=jIxH11fD-l2LAoO5
19jj|>z5-lN+HPb=M;2te2@<h)F-s?Pv=mwn7Jr@W10GbBAXkl1Rn@JQTSY|I_yHj4C*i3zs9PgzcmR~cV8CGrnfT*Y+%8vy>akWS-yyQTS{F_#|2Fx%IGuV
kU@||h|lZz08<UWWK<6B!<4Bn<C-`q;8Tvq7z5m(F?IHA1MrA;G3jecylYFpDAG`)W(4gcP~hlI-v7$j*2Pe%xAOr&yqk8w@iM!C@;gPJc#Tx8)z_5gBN}eF
WF;*MyGrp5Sg~H82BWcUI~;SiybQyMt@$Fhe#@<(h^-dzCfer(va1#1Zdu-lUyB6zf$T4_6dEsH-)yde3%FAmC~1~7xe)6-Khp$0mG$OFfFm(~&zpD_atL;n
@hWFM$D#2<*^_IQX0(UyGC8pU7kESn+D{iCDZ5NH36UOg?`DBOb%PGlHGju7CQ;~bz8LF9NTDeRhVs&<e##YbLy1dFf+s^>R@R)dvt0yG4sWDz(f(3A7`OkW
gd5knL(B4%$@Ly6T`>Hu@!8ca(KG00?3c}pEgCl0szVzQXS^a`sx6EO7WQsYuhqku)1eWZ*?O=Xa1!VKoR}1%o0kKUaj=Oa3kAld1zi=!s{Pc;3qQ*kKxvur
XYd)H2QDw(nSc*al5E}Y;)VT9Xf22a;4Mw|)1YK}%X9S46X?g8II<EC{@Hi%E8FJ1=Y`ZLNZtgdYo`*EA#30rv>>H;hRn0q@6**Q%MiV<y2}|PJL#5AH9U@H
{7hQ<J^R%c05k?)1rr0*Y{CoL__xSIyrY`7&nSp9{ki;Bz?=sa<;hn^*3yh|QUqW6V#m4IAhq)j??&?imbv8H5dk~)N_P>vS95?DxWuwV_4gy&ZMzT<v3{vz
l1&eJlz7#E7TI=QI+{WMHy3c=`8t{HyBe$qIxoI}Y&cI_R|xWVVmC<(FTh9bhKMoA*djNqW`ac1a6GtUA>uTSnacr!icJrW$|59S?<GHpMN-Am$TZ$jXWuB_
Y3qkmi^5DEjb}9j<fvgE*y7tPC&udgenADFiMhBsC@t=M?a-H$VSUD(dqHK#iS4e`DMgAX9fWyqu2Aj-ekJikfyce$-M{J7Sb3pZg}!b``l_Hd{%*$i+}qx_
sci#9&C}iNbG69zs}9L?;_&(86HGS+er~?awaA}rok!$^v`}!WS>BM#@@UoP5WaW2?xWFW0|ra__ecx*B3bqyyLR_R(@&%GBDS}+ZWxCG?Ds-}zsK=(l04)z
9d`3uBOsQ#eHW_+^nyr#b)w@m73pM5>t$;O@lohQud<86@*_hjiyJE0Y~(B`)*u$?hf@O3FnQ3NcTj{2Wr0~l1P~GYrqOf-^B|j7*yiJ`yIPaqSdz$y&_2O~
j`)r%(PTJE?d~EnR$@e+HfutohIwG&Jfl5Bun_xT7smL5lll&6j-Nb+4o`altBa0`pi(U;Q_;igwIKIkFqnmYmU+su52z`GWa;~WRvz%-D<MwAx@bZ67>F#6
@j?T&yy2<z6n;&tpU;byXdu=pTl7e1>$wNl70Km~#K8u|8gwllNsR4z5gw4~dnux=c|!@)x3RrkQtw&!si)uDb7huDydn2njY#f+iyT335uyUihk`_1Lq0}9
i)bJO-SW0IWjw&dh`0@A6qu*qm#<0XHam}0jb$4eT9HQUORBn@TcOvRC{ae&@flPFcye#}ebUjqi-b=hAr@C2zB~YC19Gl;aQ>30ek9A{p0(ftn42iY<~D`K
l>qAoQ#Cv`xC1AcOEHaFNm_8q%0hsf!IG9a+4qw4C3n^Gpl&%8@8%WC(hIFq6QDE@Oh17Jy47#n)p67+{`$8XKb&?-g!#xDeq@aLHteVEgrsVcaP(^{x1oBI
;FRPAj0%)(Xk5%*j{fMG6&y+xRPfX14Ch;n=^#rvI5i6i_<g;XNT0I9gN0pm5My_$?MgW}+qYHITu4S1nB7GE>Ozh%OIO~eBDNbTm2K{^naDj&_iwXV3ZWH>
tG4ZLtNPesJ-pNOHqXui)nRUYK{WKoXVormp1GSpx#og1JVLjU*f!wvA*x2Od2F$;;Z5DpjWHD1&7ABJycg(ne>=`V8b;M^AGi@8P@_~`XLIP~g1Ne5=L)O#
oFM!+$d>#B)i;(YRVp7U1)`ef<kZMFyp>EF1|rfhvNA~FpiQ22xS_l;D1y6Ch=!ll4-lnEK4f%bLGsrWxUiBlz?XKguvG^?A@LSciu+9HIg)bz0+?(YyxeYY
uG;Ll!Q|JkA19h)2sB&JENOg;7z*p@7&{brp*xBWax?sY0X|2jT$;97eGLn5Fm15cN?^nqv7?uNEFQRl|IoHG4wu?me6jo`yOSZ*2SGk@=mC{Y*@tG1UBo?d
7>j?HqAg~*`?XXLD$2B_+2IcjP<@nLE#wANU^RQ++hs6n=g2^yRL3fn%;7{e+N4gT14(T^&&|f-L7Wigop>l-V!)n?p9pp;>_~?~r=v|%aNQK7vzRUC1vMVz
E)R23$#6xgtwh{YpIL%~6Bor5i|VezAuKhy^wEsEU)C(OIYL_2?B%_|mb-8TkMBaoVJjtPhvig{8~>yO_D<_y@G-d4Br7Hcl`a$0F~Wegy2;c|YSMqDkNlns
|3En6y!2K4!zE24rKaA@)fhoN+e(+_(QNmv!nU)zmT=_)kIqFu?x6fG^pfJ^#LTGL<<`4MsnZclrk-fUUQo(KW##t^g}f^E>zB+U;hF5mW*ddiT+_w@_ic%z
+jIQKG~Zpph&^@m_(?LjV$=6rF#2U;pRHG#F&75z+YrrxdBEoJGd*YsgcwWxHcKt9uhX1cv(4Qx!{EK?U3Y>3r}qdC#PVdUiH8d0;nLM}oNWdd><Ri(x0}!H
$~|db^SX(HP8=8u655-XWXPD;?OS=Z$uGsS+mt%nau4!g9_hf!ojKhg@IURB#9R=J_tV%^*QMs>;)&3cztV?5G-L`g+Kf?p(pFi!V-@3CVdj(wMH0^w4zChQ
-Jt|nZAL(FshcpkK!JIv><{Vj=cBeJU<!>}e8-yDwG_&42mpI2jMFjcDvSFgIp$^W?XG3>|E+jFHRvgqUpmknk_(t;l@NuzVv49Xqd1Ahx(rWFNt2(OXDd5e
oH2KoS8lxsw@+Aj!T6yEd()%-B8rHD{Af|k%GZz!z#ov8+sr<ptmrF!;rYw^-86G|cLwxOda8qIT0>Q+e0%`s)kAD{GLe)x#{M&zeo`*%$AUCHiL*h~7q~CI
LB|wm5y(cD)=N{F_yXEkn13OsyFx>QiDC!Rvg&Ee+_$YcyNq2ueKM3_!JyT2nvv7E9!BI2%k?J5TmC}I2Do9gjwc~`(izQW#cS%Z9#0pjAIXe{L}>wvoiz90
S6Vs~*DI>|EtL@``^kO1q6>svK#o>Id294i%Ph3v2s&JVc-}m)^QULZ08OS_Hm8-GdUSuuY-%sUdujDN3w(<<Cw^#JqVV=b%#3Iw(@RQ;LX&)jeV4dMis=|f
f^Zt0tak8mpGd)abzA7KkOK1lI_Xl&NB9CO4^G54UHsEnX?f28H*3q)!(n*#a9eXM2dy3+EoS_f)D_k|v_IoQphGqw=%!$c2f*43yt;;3<;<K=wx7|cRwsxR
NkCO3P4CnAikh6>D?A2)?+Q7u{*@c&Gk2Wp_5?yH8Gez*fvDr<GF<hyJn*fYU_39wsEW8|gr2lcs1j37p*9~l{eQ=cg27;%Ij@v0C)UV2+N>72#>Y;5OY-5A
saj2c(Ydw-asr<Xd8LKk?`K%IMB$?-;VGM@rFbCv1;Djy)QkQdDoXu2AEV@h-sX^ELVV2t8QpO8^AxtpmE;6umxc?zlwDs;4k6O_35ErB@<u24Iuq1m6)f9F
>_Pk(_dT|5!^rVZ%WEXooAD|P=8aQ2(@b$3ui@E+Q|2Ps>VoGS%w+rZtyYoiRSIHDV6p{hDSmCl3M1n`se|God&vZLV{Y8gI(X38)Mjw_ZlK7YSEdIFq>szF
e@7hV#1x%t{k&bEk*=O0NQ!U;fDnc8<iE2OiQ_9mG58F71{H;ptXXl0OY{eA)0iVYri5York6dfn-ZlNbQ&uO{Q1F@1?g2-_BAy2mb((mQWg)9Zht+csr(dx
dq?9SziPU+n$ie?I%slmO~Wpa<I&F9f-qcq#BLx!&z6C7(RWvqIivgm>P=$(_C0E~s+S^|!?5K*i{ehU=5hw?j%uboJyd%B06U6ya;Z>;-85&beA)YVK-{i`
yve~e7BtncLuuwuwP`bYxbASkTv@DeGQE6zF~<0<_&*h3RRN2fp!RcfKjD@um|N6Wcg?-+++R!0g^rQ){m2Hg4>*jooSbohr#aeZYvvU=S5^ybI|nj57`EQU
pB}>F2A292qBMwZ6SDcb3GoL_w@B?X?R*inpQ(t1a|&>P6t~1EW!A*rlw20X6h3!^G&h(pfXn-qm|{Lz{PnVPloCUy*h4N{iK7wdvb`2O@SI%S3x(zY29f^V
pV+7_NiV=@3<UNR4j!5k-jDupF`!I(8rzU=puS{bb1=x^BtWnW{#={J#+@Mw23^Jhz>V~FY?-<U7r&z!M!UDsSWqp>FBW2s0tU8ifC6PNfDO^6m&YynUgUDu
i=95*p>#14tCwKUfe{nw6v*&t?B=delK9PS!1va`aaOp(dllM(X<D_AqnpNRn$p@*lDB;JD9e;EC;f*GW}IEU;3O+Ci|0>>5Uvx3E9V->729dV<d>{PIig1E
F|hDR7Vk~1E9ONWm!S|8i^sV#hKB-HCOgA00mX#XC{v_hvEK2Q<6f|VNT}ag7zv46U)XH~Mdz1kjG_2c-(`op-{n`L`(F5&f2`^bJGOEMZXdQ>7D+J)FMC%&
EHbmQT@Jqr&K4VAlWtJKl<8m;Bf^LP0c+kmw1DIAIM^ZK(q=3>yk7%v$VT65Prx~YBUKC77_s43m3kkNCvE8y$vX%?UL;_ZL>A^-|6)d|ysk)Ce?3YqRh=E;
Lqj@EvYF1*oc7QX!kduNm9J6Ivu@gp8VP7oj5uj~!B#N=1*5(?uS5d%q@SQ84(EPelpWMmcA?X8$zt(oKUkp<NVF>Hkg@GqtNEDdkHnMCm^AGKk`wY!4xwWJ
w@|XpJz*g5bmb#IJFvC%-Om-Isgu|0>F}I6kJuxq`AbT=(%mUEW;}Bt88qU(wyB1VX5V2NT&u}Q+wrXTDz`j4KxGX&t<xBgK~qp6y65Iv=ysG5Pz9P2x(WWj
0F)<d*bKqWwX+*&JkS~U&2j0VL@_9|UvcF8pybduHM+2>SQV=j{2BqoEz%(PE$*Xutz+ZCxBlHy6IUHy+*M~fI*3}0vR?9Or;+*Og?K7}oxe3^fP`BQl#{k#
@chXy{eABI8T>1u5e$L0`9mV96>!L@8$=ruGVZ_Yt`!)MiE~Yi;Y?62H8?+VIT+rV9scZCRF}#!CbY4~HAq&UwU)KJ>-{H;S4DjcGr~Cf3CLuT!Lzbq697{F
=vXx#*-#>q1Ib6t7N4mhEL6T+6<&7|SzE>0>^}kgUWFYY>Wv|ky2MI~OIjhd)sG0FLw6=JH4y04kq={tN*tgx*#yR-#5W`Q#5Ayq=xJWnvpHeb`$LM&(Cg^f
5tDUKc~8D_ARQYC2kSKnLwR{~Km$=T$ciEutOL|zTfcLL=m0!p;1d}5Nn7Eo@s{hmHqQN=blNnv|MyOT_|o4SH3brG_|Hg5LYC6TKShw079M?_NFh}aEyl!3
PVUT+6OFVGWrA{Z3sc6sGTyct6<m$K?1wc1#)F7BcxCt13Y8={^Y*~#3`u-NR(7A(msD%0F9s!_w4;i_gRg}vXpn`(sv4&)DTloEH35W^DU#_C=zPB?>cEpm
^I~{H*@&)#lK@$-`;X?fr8ZR4@Hg<7NP}`CWZv%yL#!QIn%*?jVwC~<+>I?wR6QLleHEaeaaL+P%~f0UW<%7ilJKS96>S`2<_857F0V``6Le-BC1##9bOav-
hpl!pOTjhUie>UwuVhfx{2GNTgzmy*eeAk(={Ye@L_aeTPH7r0f|&i`8Sx>PG(T1^ONLT)05H(}BBo6^<y!4l>LsB6<ptrPH22{0G-R*!2QT(2X&Pi)Ii<dY
_TFSoc{C!9gur8ekK1J|x)1eQOq~KcBr$Dn>0<^AID*7MAF9o#{hHdMaSV#>OLv7;pn$r@YjiXc*T`y{U1-La4>ps6ldna3Cyw42+b~W6ki>Gvqp8@wIh#u;
`WzUiVpwbhEa4wphKWuz3Pi8n`|X<f#OuX<`rLxak67oSN1$7j-jTS-=WEi(H1<}viYGt<7KCMwjZY$OY$&erGzFKN53`hrS+9I!(rEONdhDRZ&yo8pq+8c}
%(sR)XW;RsxZF9yv~3k8M=?buj{&(^urvb;E~UGniqo9Izgr=W|A`&QEt7#}m(O>*Yz9>=qi+|_jk){#;&nL8lTXEt+Cs+0m!LEOr_y6~{phvm-#L(&IDMHG
RN9zer2P%WZhH%xc@mZ8X~FZ@4R%b<awMQb<mq`)yB>5i=3<13i1;2Dx@abjj(U>omeh)k<DZ&otgvYNGL&gs$hxd6^VqHW7V`}e%PV|aaC;szeJ8KycIW5>
T&O)A#J^>q?7hA`HLt?7y~K7i9*60pIg4r&%8t$=@-?B<^gow@O6?^xL-H>~{K$P7h$&ZSe0JNDIHwmY-ada9aEF2D^Hq=|Z&@^8MBNPs!^(MF%t3wEvKF#4
B;6YSfV-(J{ZjGk+KgXdFi@Q!8sV%dZ{L~rC?`WmjD3*|S)5=tr(q4CU+#u#fo#n)6a2G0f$Iw_+wb$?!uc163p;sig%SI^ztzs&3Nf<(FPd91pkgOy^e7wS
6r8cI5W%-I3e;r&89wcUaW^M<ycE!oqj6VpgY~*d#<J~gu(M4o#m1yy&ssPp3`+~^_9>1#II`R`1>G#^s(G!P1Ew;3F)sAST@@=^K2xlgS8KVx;!Yxx7Lk?0
?s#9+$y4@Li}J@U{ipIX11wDDR~um3^cqRfA2x+J+Zjhnlx=qGHkj*EjI(V|r=E8UanIcNylU0RXVM81tkK6a0k=O2i2)`peyJkzQX>?_uhv=TH?J<3Ro~>q
5c`>nimTg3_KkA?LS9=5q&6b^;?<5a?OTXHlC>3mvN5n?H0u5UYqi9n+WYRJ{rswerDoZVq%V@PV8LGE@ZkaWR|;FDZaFf5EO<R7vi9`IUr)OuU`DE`rkD)`
Yc-#gMwk?Oc>CR+=_)H_sS{EIX~rE2!>cv=`7%W+gTXprn1@z*+m3hJCcae9y5LC@MWhV|@FH6dUFetTGk(@$*}47N$;6nB6;`wcG9^qpfmdmx*q}${K+wz?
n=~Lv&Pohw%gpg@BOYoa&ENn8q*+<TI87??lX%Xm<|xZD6d632*E=0uZHZTALK%1NF)}VTJ?{-HU2&xShadWN=Rh8b60$a-4xboIdR$nT4gE3-(x7G`Un9V0
-w|S-ZpYDE*nTIMsk^ib*A21Q?Us&aGN0zIlbURL5n~~<A0rmV95Myc-53#S3H5z~696UNmtL;iN*6XHhT$!2PBJ?*pxR<^ehBL0HQ*22yhh`PzKC3`G6Nx{
J~kox&r}6bti!a2@&Y-QqRdbcD&U>XGu2MY4m|3Kw^Gy#YB}_dRjWWofa)VM0j|5Z{Sq4<rBf-*fYhfQ>#L7Z;2_qXGd`MTdMcd-)>Xq+aABzjfLUWvR3Nzg
RlhOkL`>RieuxH5(zHfnSc7-?%sv{v^j2Uge{qfT!E$=Y*XX;}JX7f=krbfI8EY&>F?<v0-I!_`mfy3(X-Q3qfSNTX%OQ#&Or~EmDtV0nl-cUPSc@z%1^;Zs
Li97W5S1}Pgz>mKR|6Y2{UPk$7i_qkPp<{DnQg{l&o@2K@8C2`_iOF^*9^yEfVxDkTPh4?F(aaK_wpT*m_h`Z^*6(BsN>4JvB8Bp-bJ2j+pBm)bP*9rh+i0+
Bz0F$#WTc+SspPH6D)`L-#Bp6()$=9!J$YVPkt*8hkWZOiV|x`y)ir0jfAO*Mys=tOl;sa)^*jHF$y#113#`@Q5ZZ<{998>+lue-%ZN2)u#myqT{RRIqq5aJ
qvDujO@l(rGTS(eNwqNrbM<_y@5j-`y<Okql;3x+Vo+!<YL_+KAgjizR)0B`mWbsrs6Q{eu8K66wC&`OF#_p-UL4YrFj91hb*(u2n>pV1B$wBI7OSQRo>2@j
=Bnmn-D}t)uiM^gm>H9TAd@ixjn5V9rm1%2UZSNeAED+fKk`2&l+z%pHU{CLnC+dV%8TV$YQ^_X@5`{{QE`<fFw`4Tf@UN=l#v8$lFO(c6PE=k?TklXB13(F
<iJF7%N?}p0HaoEVkp=GgEfe=#V~OIN$Zix@?r<6p!<2ix|;8328()m<G>iuyAh`U`p11mC%J?6e>;jn`t->9QD87UCn6c&@j%3Fms2vf#=a+&aYB}ZzyxJ_
&g&A+!JnsC*iX717Z<QTRgioqlCqO9AO41OxAyl1;@yKSz2FFZ8F;D3@nR(!B(z@q@DIzhxz#RipMe*F6^%JeGK#(CFcAR7hnp^%v!0$06nrwocFlYG$*Le{
blud?DTKEz)Pa?3qQP~{<?WD2U_dJ_^e_nrOLZ;g6<)JOh|P^+Z0EjVx8GI?(#9~LyA%5wZwjZ=Xqr^CPkLD)qDvU&<w`IF%065p)#xUTs+t{c=u#iKOZ)dB
&|URrU8;M0m(%A5#rcPFORYdD+S!kl%${K|0*VD6y~H8D;*Fgk60PD#F!e!Ua+v{O8IXzkRe<{L2vQrdtaH!t^=W4qW9kyDFacOas9zGZ`nB3XFu|QCA`yfD
I1<62LY3zJg_(G%^E)GEJYfRg(rD=qg4yKw<}bD_+5m0y9l5xW$5GzRFP~h3BS4>GuiyU<VbVL9t&|The~5QOH-#W2(o_Fq(l209zgkt2Ei4OdC&m%4Sh6%F
L1xJ@lV=lo{Gq@IW%~xIg^Q{3jZy_J_NYP8P%kp!Cn9?0t)4IC1HAbve$o=&Bv=X1@VLCh_X9cdYUUziYnBH~lUy$Ig|z^_sxKPaH+*thL3Pbz<u22E2jxwi
{&t#HE>xz_C~;I{(SoY|PA-?K`~=-Q(=x)T`!5bCu*Y69?paX5m~^PsYkmq3m1HwB{*x<>uRQmyS8Y|iGfob$ky6lO=5kbf^DhT=g7arg*yU$NA5E(dD0n_E
)r{kVQK^Ait_rvWW1m*!rlOq=n8pYu*u>x@i!TH11a580L4we-!jJ?LG0k6`>AM*06o@wO*%Zqd>_paCXv^64JGd$1e_tb#nlAznc!7SRMx$~S`jdM&vZ%1O
6u_UWh#aFsl*>(dc)NkMY8<W&c?opWQb2Ws7B2x6pjPQTe>t8gPW2tHV+Y0$!Ga-2wKt&rzWNAFz4ijB(){Afv;6W9GDpAMR4$RVwu`&lo~1<ch@~diSDIs5
*;$|i;521xhVR;Wqtvuh$9ASuk(!R11dg{hE=*>`gw?_VQjQ9S9u?0h@m%iydxiR-y=iS}2X1n@3Wy<nXHGwE1E++^qd{CQC<TesP!ik+H>|Vj#G13n@Lzz!
JykQxLILzlo01-WVqxx+!3_s1|5de}9v&_f@wx%mlff`aaVCR+e<~tUBC7=HqIwi`$0ir}+IN^T@|;;O5!B~@(O4RQz%B~&C!6gZboJ*2(M_)Wx3;JuYJ3L>
LbZSEm&cOLV@A11;{g$f+iMyY&-tKKE(N#_gVi)}!s~ku)_^t2Ye+L5>Zz2?-za(SeP#c)e{~1I_`GT=b@>lD-Z>R60{i69Nn-*8@cj45Wx6C6J$ZUZ-yF}m
%04tpOQ=)frk|_Ar;-mxJ@QKBt&1)Jjw@{c2cLm%*e@r&CV$D-o104_-@TiS_g3<boI@SIRjGI+EiRUx*-%C;*e%ag8o5pj%zMJWz*ldNF@q(QWV9@YJQ4>h
fgqh(C>R7-#xPv&ML3@&SqAzoYuIV|vNOark(B4=wjxLLM(X5v-fIpADkg5QK3^-$Wl?cUm(j!APN3R!)h##*0aQf15Pj=lNPXa~&|cw~`JC^mJKJ9DkEa7+
j!VfHXhbouXjyH?boqZR9Tu=cs)Iojjs?R=IR@GhPx|n9c8-ea%gLgaZ3T~Zj<8MwLV>)4#KSE4XDtsEOyz^+@>NAt_g&9KV%l=*-UMx;P?~L@WBxDS$YMUH
8Zs<nU=nE`ad#vw2ha%uO)jP|_!lw7Cd5!Jk`68e%Ngkv7QhstQ*Sl?!2jt1-pBQeKn0JF0xbjz)rcTe_vIddY0t&@7k&+#`3)(3=&?c%GmIPB;Ln|3hi*Ed
TuJ%$QPhhq0v6b4B;I3yWD5<OQN?v&>EG4`;S*Fd@#njq$1APZ@-b#gObCeQrU}1pSuFt+AMja|+H0KV3kUq+%p+N)*ox#TMN@e8JgCy;Ok>W9_%Oiq@j+_Y
$36xuj%8N+DQghOVVK>sVVv!TB$3wSd||BqZpmAME%sY1CaR?0ROW7h(f1U7EJ<0BVXoWQnK+3}ra4+DAkb1i2m4=7&mg$PY1QwJ<()LsT-!gxbm#6-jVvX-
ipG%}2XK2RRD9m};1J-Br?9u=Jr1M#wOEcO8eaN7xNjY59xBp0Fy<^1Wn{KbUQ4ca#?bh5PpYeu1O-Fzy)Pcwon`OFQi|BUbeoA_<RS1rmE-*^3H0k2g|Ld&
I{3mObF;*s__%+s4oY$Ast1$e_KL0h8`C^v;zW(`6c=KJECm|s(*&$;hF0v~q`=F3fJGq-cd>KdvIz5A1ba^K9~c%saxp^Qfz%YgK`a8DPI6pioHuQdjw}Vb
tQ3N++75rRYLLsRK?nB+QcuBs!75DT7fab~Z2T+%R$J0`7NP4>t*J5*)_`G-mxe4l!8hS-o~78n2d@W(Cxp!BrRInX1VVr-uIQ?BtfxmZ;lWKuLrbY2H@>BS
q?qQ-h9kDcp|$yJs8j2j7to}m<Ws&YSwJKdhlnmPh-48FeF)T8Kg})n;OsjhuBCrBtu;Gu;XUx}N+OHwjyO##EqqHlq$#x@qgX9n6Qsi*BUg%!iD|3n*DV$O
2aPy@>LJpMU7EPPIViO&7bf{(gL8Ccr<M}kTrNCj2B65PIIyVx*<0x41}&1*(^U4hd($RO?H!IQ3&jc_BhMMrcBn#bPB=Kg$#Wnxj>laSLLd)rY8c5(qrBkM
bRGX3*vAzs1^L1pA?Y2D15<#RZ#m`$nQisyIjr5(j2IoXJh29QVrcR)R;xMJ3Oc+i0|%{U>L-t3z{sjcq<z^InuWv|&TLGWM$X>6W2%~nAv8asfp2@G48R5}
0f^05edS7qWf|CrE^=B!v7q8K7wbN*3H^>IB^I}!jm78bjUZWk{6jS=#-}C|eir15Wl>Q0Y8{&U&ul)%>^scS%lc)aL-lmq3DR+)2riVX0q-hgRPCAkOd96v
AT$|of#IU|n6s&D5DLK+$<Hqtz4mMnkOdzb5$G)|5Gpd81Br8=e{7ics_QX?i%d2b$O(2wZeCJ`fN<d<4t-85z4FQBsQ16hDj9udttx<{^X~j|l#`c)-{`VK
-@ouf<R&CEcQH#lpOSjTvGtW2CiE974AM{w^t044noahEu-J*&4H>9@7gPX_K~$OAp*Z>6jufStz%9zBj_@i5aJuoTM`j!$GA|eYEa)TK{_i82PpX6>GJXWz
1$S)>D=`;~<{AVrD=Gs!0sF2zF{?~TAu^GDE`u~=DL5?3jI}X5h)`XpSy%YIdBo7C^lr}$DgmB7w+<j}lw-Qk#Y1(E1D=d{bN_lm7B}g8;Cqi|lsEi)ovlYE
lp*LT&oMYcl@SZ}^NZ%E=EC*+tvBwuo-?<GVi!0g!ddRopyx|G8tyu~EGcJuR7o~Wr6N@V>TKW;vp=T5Z<YE3OpV6~CcxSU{DPppAct5S?D2moGn=H7s>^7H
oHE~=<<cJzuj1$~Op_$70mv?cp(B88*b?0k;ZPr*0Vx@?77G|gv6=va7`;(*P{p^30F<h2K!wfY6L?<93CR5SbcP7DS%C2=498JRBC?!%{VzDPet*y%5}&?%
P%?tFp-vjQNGG0GRU^da%sa>obSVZ{Ay3!YRJBalCpkB|R8Yrn<ry=70ds~}6S$OI+@GJ$bkHu$;$KB610@>KLE3q5th;Vi8_b3U;xg<sAs%~94M}N^gAHXn
5!CuaMvLy&j41(*d!q_R@BsvThs*p~KN1~^ysKW1g+0)!>i9-ZDR|3%J+v8~q`nO(#OnC1W|=h8U}TXkgM^eKCt^!%+X!5t7-tQ`0YT86K{ydzy}{ZSC}Ai3
eyMjfE5Gr&AeXI=7>(2#l}sxK>Z7}>tFq{CBi?4))?j1hqbM)iz5R>0Ox-d#g82&_eM=%DN91;q!}3)<j6TTXB?U<o3y;PCk}D_|iA~&n4yqa>lC9Ee2qrJ|
sB1B|zZG?SJ1>b@Vk=>_p=|_N9vwj_3yxBH%OaJvsr*Js?$WQ7J?}RuJ%+;2eV2s3s9_l<7j8|+p4S*UC<Uq!$F~~$xAKA$|04Si2a5A%2huq@kCD!O$Xx|Y
i!II{N663I>?i`olm@J@N*BgM0GL1{LrLs)iRBVT4`=C2D~qb8brd6hJ*YD~5;`aWTB1j`FCz;0s*oOk7YQ_~TPHgw*Il1=Sf_$elNuek+w1MXI=`wXsS1A;
y3ElK1U)AP)P2EJaNnK$v>n5WEYc)N-!RSuwKkR|>J3>ZQc9H@9ADJvIJs<lbATukL*o#=>kE(ltomJQy)M8=4!Nbp@lfw4C;eM4Uf>faO32s~rKJkVy!n8_
v}4n+;kXhK>z%3F8FdyyK>_e56J_@GLT{Gyq`&23XA`;Us?qg=i3IDFHUQp(Tu(a!#viye%go9r31o@mDVjMlHv&a1`O)glTvAf{`sw+KpH{is*DEN1yWIHb
o`WhU1d1kaL2}C3R}KdD85&9OKE~+pO;WOil#{@IbV|^eT}hhN<ZLV_0x+Z-e&JJ-(yy|}{SfqRe|_@>kVo-=avE*r=8i6y(+o~ne@w_H0S)vgLakow@_`{+
^n}j1>m2LTptSWtt!<HOCD#vqcul$-4PO@~fxN*E3_ck>E{|avR08IXV}NO_aB5NryO4Fi7kLa!kgwPiv}h(iI_o9=7r-4?@6MLgC3i0JCVmEub@*QZ+%7vX
@{4$AU|(n12__xNgEMEEAiug!HYtq)7YOcU2x&D5ifh$c7}&6ymy3duo?={sCJsBn5d(K)18<}e16=?Ih+V#9cvtSh7U0V-0+IdtvOn||^$ueu2FYax$Y<e*
EoV_K_)u+HVQ(e8QgEk+9Cz6P27Fa3z3+(CocJaKI=VTxAXZ+El3c3H;5#>m3EjiI_=nN6lnto;J}tHkG`|%RBPIcel#-L=wmxEBm767f1$PQalj_&6N38<z
zT1X!O~-{9XIO5}CAtUROB0R6wE(waJq}uT`P5+py2@&vwJFqC{#4U)$8<lvt8FD$_jV6H@M!7a;v{4E!e&+Rd^)QNle74MzBN<aK1lB%?4tY*B`JZXHd-U>
yRE-rbH3(dtO28D?~ZFW3hX{8$5gnx2*jp1ctRx;im@6}wm5)0Vy_W3k~VNeDWuXJ!Y@f8M!!bkUKV{CZM&?#B?&GaZ3?!nawnXsg%k(}dQAWJ5~^QLe+$01
lesBVPeG*0NW~=tO^9sZncRDOHLVU}cEA6ohh?luykeBP@QOjjKx7XWCTZU!B?1E=i~6=bVkPHzXub`x=4RxB_2<$oV_nVa*^wxT&-@I#IAJ94R_JaE)P>nQ
8nF5(0IF~ezKGw9$7{eHF(dbd@W>n=a4e@JZ{EY;2pH2iU}3<tgiToy|32@prPG=7e4mGC)mJpF{+Y?kBs21yq{+!Ie8m6xe&?vY2NQ!GD)~G^J*pyY$2X(b
7GVLbOe7c(SWa-Xr-qRh6B;lL$F#n#)-?{g6ex3SZM?FnG%^xgU1=l>9;N|IXkH&(osbQC>ArYie+oLux422v;ml29wFR^1UHU5|1t1_%AP@381sav_se)T3
Tx3Z<Z8c1^t9tD?hz1~KoVbJ5Bm!GSdLae$ogObSJ8zeXQPFYJKImQxyX$=2qd?*)n}V&Bqa*<orOU%%N8DCvu#7Hqg5YXj$bJp3j~dNDg<&~dSj-7XzK|n+
h#?X20)s8&NWw3P0{^T*X#}b?pp7kv4!=H#$6pm1rC1|5x6Da&lr;yaUvXfYXpE+w@w>3fd9C=!#C9|+b3@pKA<!clLAzI0i4IiCxSsN-ER2N6`0{1z7-E2{
?nCvU>&5@=qckH6>0M*6n{j&cBrwO*`JfifG4#)5rOcA?(LxP<PoBtANfjdnV|lkDozr9?bb2AtDe^X%)G_G$5s2I;{t2m+Hwlnt8&M+yZbHwFq47Pv*B=xX
aF&D1vQeqgbKU~>#4&ex+sfv7Ie8-i7vG}8T@CC>zhp5VreJ%M?1|mG1xFe%C5n*1Wgk7RTj(NvfeH>x`!04D=9?*A;G@YB;46qHMb6Yv^yX1qIJH;+d?Gj-
{8I}Q=s%7CwaQ3@G4enmuM#~FYiIKS<<jD5+<CeXA{hbTJ}$L6Pvj&+Wl9&&y|wc-^#HR-uSDxU*i>75`TqwZ3miWGh;;68aB@!#Cw?Pd&~9x57Z>OZ&%g6%
r$O9qlOQ4l>y)T76k!H18a^eDA<}EIrzZqo((ggWfZq$ij|V3U^dbT)`4O=P@7Yx@rynjU2|V5sV9TF3p8|?wL7ZeD+hFsIA@r0X^u6QAufraB3!?vVjN0Z8
ca;;lH(vnLkr;_;OLrk_ISwON_#DXpP=LbLa$IT6cQfc{38_(WfDmAw6Med+AuiWN{e&(avaIS@R#%o@X=KF#6SZIvAJSJ%E*3z*9`GR)W0P%gY8xkHX0#TR
8yPe#2aJ7(!`1*4kgd!s<e$-CAqdx(Ox@ymaAA|x%)p6ab@6brrAf%?#oj}^IG!T^cPSwQ(eQnH=l2FEEYcIUkA`jr^5Ap}e%EZ)yJ@|vKl$^ZApxY?`#46@
nRZlN1UsHl+r{Ghf#%e`u2`<s7D6ykvAiI(WAp3QmZ?qUzE<Gn8xfqXYmjivWQAP@jpq-^v_BglO#qNYz(l|II|{%+j29NME6Xglt7c@%Qo6mHq4BY4ARxNu
my4=-<4*l?pgPthtF_KkDPj}^*8U*rwug78G9V4v=d*nrYhTgT$Bcf^jUdD4w>kt3?b9^>LQfI(@39~S)zX6ljtln?@d93aY+HC4g7hI*B4_wYh8q>CRt{$%
0&-uREiYlypm|GMn~AkEKy7Xn*%JoLQ>&oY?%7*HAOQtlgvyHGdELMOF>Paz|B$OQX>+_sNlR+E_Ser^K_6^`Afaz$gMZ{)|EA;H^)&^Vv5kbD>xE=}gd$G7
A0I5xVMy2XrU$lt58RG1lZmtgmVr_iydqmiP3l#2Y9A73=Jg$`270=?XkBZ|uwtlGwM~XwziUK)5MP2{UmpjA9q1deIHW08PdQR-`crn$SInM*oihRG6B4}l
`yT@g^|FevZ;$GGQx$48dBZ-*dh2$zg&VjsNj+332_FGE^2ax%=o|2vnUCImPyI~j@C0q@0+yf|-?C1cMjn19%o2AR&*}&Ucs03>{k<3_-U6+651Zl#gz0Ru
9x^HF2Z>I^ITzZWz+{3jj|%WC4ClLh78;l<Y#9z76Ux`3gn(fkFFmspr+{fm%}d{W!?xt}nrD)nq!1nlzE%%Ep7{ZHE$m=LCI;|B)DPr}Ji2;MWB;21haLj}
axLDKlDNnB6L6WibwvZ8w}g|Igz`Sv1Q#+U9swrb3_+=rT4|jk;j_hfqfa1DDQPy^;?#xah<<q;Z{GCWj;g&PloW1U7UL@!h9L7)W5|}m^znT%{~amjEU<H*
9)O|)ddT}5uZP*8I>2Ac<^e;e@!l>S4|U|O17*?ZnY}_FN25e&v@k(?tyI6Zzo;S}?HvW0?|q;v-JuC!!Sgg@ofE9FBdVp|#}$k{vwaL50sS#GoD9ZedN-?b
LfDy?ff+ho@zH(YVNYwIO&qV;d<$4-vmkr~fAVNWqr3Tr<LAI1#GF|wv4|WxlMI`lPCW%vC0^-0r-{4mE}IJgd#p3vY<Hm?5{F*~PRHUy;i>g8-N7r{9NnV4
$K9BYR3c-m90g_}9=SOd+i3v-W=4y6mlG|Y(jh!8_zk?!j2r=2IPdRMx-L4o4*@7`Nz3taqyA?p@TEFh9p)Q0VpS|t-ka!9eINjXG8=<?*%HWtOu09$x#XJ*
37or*dHYfS=K+vBfZtH*ou@@~T6JYn*1($)A=t2#pW2UMF;Mkg^pEU?+l_SnyN>e*WZatzwK6|$qi4+L%mn6frT}?%C`wf<)oPe2sq~u$flzn50+oEFS9;|Z
MQm4pEVJ7}Yl&$tJ_MTsMdB~+j%;mJqb$@*E=pSO!xRc@2(X$uzxta2jS8Iqn<*gsxPJI+ZGTEQAayK4?(FP9%1oNHjG*IQ)VO95hmG;#RkCsHBK-;JXjy2$
-kMLGoaT6b>;<-ePacz=Fjd=yP2Cnk0!*-Jnj%4V?{BU^dgAlkIpeEN`@4#)E#7z=aTbu84smF}<srzNbAbEh0Q#(6l>;f)JVe%YzDk+}``SZn*tloECXgMp
<2}`!>ko9I7)Adtdzu1p;&OldWC_uxJfYn)1l({&Q_OJOD?ET!nfqByDvygyK@AFOPH&&8P)~Yvx%J;Y8C{uU%jA^TeAJpFLoIWZYvcFpmoPc5UZy7NnI|OI
R2G3O1?_TXR47*|9T8E@3O*v-fY6x_EmM8*;@MnrHdS#n0R9fo`&cz9sMG!1nFZ0vk#E^%8Yv?<ijWUdelucmc<pa~OGudlH69>2!k&ixc$d7!uWd*`7MSMR
mMzNunA9HCqC&QVLf7Th{!NjkOYPLhe($ToBA8Ch_J-RjgY;_eyo%b~qSy%o8pgVvl{1(e`LxbvkPVwRPs$P;ChW^)#_M+%((7873XACrzIJvY)3KiJCBa%K
xzf$Ncv(1Bm;=nn{A9++M7wv6G6UBl<tAX7;Tf%lrI-O)@|t_57gn`1*FWt56OXbXqj409NavS&dk!n5DXv<eSA;X_F?BCY5eFC6X_A*J%Y5hS2%6cWGXP8;
%>kp_3ty!v`Bj$=%qabO9480Wm62;F3Zq*Xfsiek``(uY5E)9DxC<|cU}**IRsvQ0{6>oT@aLBSwz)}vKtV3oKzy`<P7dF5>)975A4isw<tOJVvo%e|@?k0;
!U2N~jZgF_%9b#r?%%&ft`AI$#2MC=yFETwP6^T@mJjTlu-3x_pQ&H5D{>RaWf=6*DLuuO1t&hXYpeQb;)0Iyk?|BUU6(><;c1ourQ+8n2m3|`f+QqPn%x-^
$EjOfy_JPX!gQf1%`67MUUrMEz7Buovkv8zDV4hd0I6>C#*R*f^Z|`mdR6I*iIoh`7<6vj%<Z8;mHt16(+$DCgeo?b1LVUZ58dCr2|M4KH_;RV$%v1WHkAP?
<Q{6sgcF2x>4}?`l?RRT$*bp-SYQm70PfenQo5hHhfM9q3W}7Alo`PMft^}gUQk3Cw27+};UkeAl9UHzsD4w#6W2RmfM|v^o{}xDG4_-K7V)KqGdry?>EMsf
8tc~T);NBXl*eMNs`#MbQSreOUfi|Y@|U!eD6s;`2`HknbJ#28&fIl(tcX#Q3h(S4zi3c1CcxdWnC55A6(;MG0^<)oRIDc)%5s7yuK^%<7fW1{zisWx4=Y>@
HRmW8SD*+a!={ojoqX<55kiFR9{~f}p~uX<43Z2O9*Vp=7y4I^XKU?1Am=`|k^=F@7Tc|0>S3&o?xy8AT?z4#vt}aBFkbG<SVOMmOtmov+mR`;8Z9LL@4gB#
F2L@>oT>7W33BZK0flfONnbvHPyb^Q*^vSj<G;Ijie;*^1s~-x>G5-ra+JTB!fwOG$Z^4RV<L6`kQd(nRYO9+AYkh_JiOvS8;}Iii-viCmJXCzHQsf!7lDuP
!4<wh1Cj5{R2Yhv7hI1mQ<zC54|d!0y9{%22kDOpHO8dP&e0mxG7`u0lx>dzZ7fAGIC1TltlvNLH<XS%rw#3QsUm@XpE`kQT#gBsv-t<jQhTM!|C`>Ojsb8c
9BMn5it_9=k-2k?GzpX!43zOEDa8_KZH)%xFE9nK0;aCyNnb#W**f;#I6&$A-=jdpj2NTJKpF39YJkY)kBkC~a&k5b^)-Cc#7&DlS|SPetV&_E6(NfR>gq3k
+C#Ql$LWe!%}}*dwRoo+35o>?h`}CY$4%Dqi8&s6K*H-+t`~^`y%T-oCZHCyhz9-W6>C;{md5AXI{
""".replace("\n", ""))

# ============================================================================
# 1. Exact IEEE-754 Float64 Outward Rounding (for Contraction Proof)
# ============================================================================

def dn(x):
    return np.nextafter(np.asarray(x, dtype=np.float64), -np.inf)

def up(x):
    return np.nextafter(np.asarray(x, dtype=np.float64), np.inf)

def dn_f(x):
    return float(math.nextafter(float(x), -math.inf))

def up_f(x):
    return float(math.nextafter(float(x), math.inf))

def iv_add(a, b): return (dn(a[0] + b[0]), up(a[1] + b[1]))
def iv_sub(a, b): return (dn(a[0] - b[1]), up(a[1] - b[0]))
def iv_mul(a, b):
    p1 = a[0] * b[0]; p2 = a[0] * b[1]; p3 = a[1] * b[0]; p4 = a[1] * b[1]
    return (dn(np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))),
            up(np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))))
def iv_div(a, b):
    assert np.all((b[0] > 0) | (b[1] < 0)), "iv_div across zero"
    return iv_mul(a, (dn(1.0 / b[1]), up(1.0 / b[0])))
def iv_sqr(a):
    lo = np.where((a[0] <= 0) & (a[1] >= 0), 0.0, dn(np.minimum(a[0] * a[0], a[1] * a[1])))
    hi = up(np.maximum(a[0] * a[0], a[1] * a[1]))
    return (lo, hi)
def iv_abs(a):
    lo = np.where((a[0] <= 0) & (a[1] >= 0), 0.0, np.minimum(np.abs(a[0]), np.abs(a[1])))
    hi = np.maximum(np.abs(a[0]), np.abs(a[1]))
    return (lo, hi)

def mp_iv_to_f64(x_iv):
    lo_m = float(mp.mpf(x_iv.a))
    hi_m = float(mp.mpf(x_iv.b))
    while mp.iv.mpf(lo_m) > x_iv.a:
        lo_m = math.nextafter(lo_m, -math.inf)
    while mp.iv.mpf(hi_m) < x_iv.b:
        hi_m = math.nextafter(hi_m, math.inf)
    return (lo_m, hi_m)

def _c_iv(num, den):
    f = Fraction(num, den); v = float(f)
    return (dn_f(v) if Fraction(v) > f else v, up_f(v) if Fraction(v) < f else v)

def iv_sin_arr(a):
    """Libm-free rigorous float64 interval sin on [0, pi]."""
    x0 = np.asarray(a[0], dtype=np.float64)
    x1 = np.asarray(a[1], dtype=np.float64)
    def sin_pt(x):
        y_lo = np.where(x <= HALF_PI_IV[0], x, np.maximum(0.0, dn(PI_IV[0] - x)))
        y_hi = np.where(x <= HALF_PI_IV[0], x, np.maximum(0.0, up(PI_IV[1] - x)))
        z = (dn(y_lo * 0.25), up(y_hi * 0.25))
        z2 = iv_sqr(z)
        p = _c_iv(-1, 39916800)
        for num, den in ((1, 362880), (-1, 5040), (1, 120), (-1, 6)):
            p = iv_add(_c_iv(num, den), iv_mul(z2, p))
        s = iv_mul(z, iv_add((1.0, 1.0), iv_mul(z2, p)))
        s = (dn(s[0] - 1.1e-15), up(s[1] + 1.1e-15))
        q = _c_iv(-1, 3628800)
        for num, den in ((1, 40320), (-1, 720), (1, 24), (-1, 2)):
            q = iv_add(_c_iv(num, den), iv_mul(z2, q))
        c = iv_add((1.0, 1.0), iv_mul(z2, q))
        c = (dn(c[0] - 3.5e-14), up(c[1] + 3.5e-14))
        s2 = iv_mul((2.0, 2.0), iv_mul(s, c))
        c2 = iv_sub(iv_sqr(c), iv_sqr(s))
        s4 = iv_mul((2.0, 2.0), iv_mul(s2, c2))
        return (np.maximum(0.0, s4[0]), np.minimum(1.0, s4[1]))
    s0 = sin_pt(x0); s1 = sin_pt(x1)
    spans = (x0 <= HALF_PI_IV[1]) & (x1 >= HALF_PI_IV[0])
    return (np.minimum(s0[0], s1[0]), np.where(spans, 1.0, np.maximum(s0[1], s1[1])))

def iv_log_arr(a):
    """Libm-free rigorous float64 interval log on positive arrays."""
    def log_pt(x):
        m, e = np.frexp(x)
        adj = m < 0.7071067811865475
        m = np.where(adj, m * 2.0, m)
        e = np.where(adj, e - 1, e)
        t = iv_div(iv_sub((m, m), (1.0, 1.0)), iv_add((m, m), (1.0, 1.0)))
        t2 = iv_sqr(t)
        p = _c_iv(1, 15)
        for den in (13, 11, 9, 7, 5, 3):
            p = iv_add(_c_iv(1, den), iv_mul(t2, p))
        lnm = iv_mul((2.0, 2.0), iv_mul(t, iv_add((1.0, 1.0), iv_mul(t2, p))))
        lnm = (dn(lnm[0] - 2.0e-14), up(lnm[1] + 2.0e-14))
        ef = e.astype(np.float64)
        return iv_add(lnm, iv_mul((ef, ef), LN2_IV))
    l0 = log_pt(np.asarray(a[0], dtype=np.float64))
    l1 = log_pt(np.asarray(a[1], dtype=np.float64))
    return (l0[0], l1[1])

# ============================================================================
# 2. Decode Exact Dyadic Certificate & Certify Grant Roots via IVT
# ============================================================================

def load_certificate():
    mp.mp.dps = DPS_WORK
    mp.iv.dps = DPS_WORK
    S = 1 << B_WORK
    invS_iv = mp.iv.mpf(1) / mp.iv.mpf(S)
    invS_f = up_f(float(mp.mpf(invS_iv.b)))

    # 1. Certify Grant roots mu_1..mu_R via strict IVT sign change in mpmath.iv!
    mus_iv = []
    s3_iv = mp.iv.sqrt(3)
    hpi_iv = mp.iv.pi / 2
    tol_m = mp.mpf(10) ** (-(DPS_WORK - 12))
    for k in range(1, R_MU + 1):
        m = mp.mpf(2 * k - 1 - 0.2 / k)
        for _ in range(45):
            arg = (mp.pi / 2) * m
            s, c = mp.sin(arg), mp.cos(arg)
            fv = s - mp.sqrt(3) * (m + 1) * c
            dfv = (mp.pi / 2) * c - mp.sqrt(3) * c + mp.sqrt(3) * (mp.pi / 2) * (m + 1) * s
            dm = fv / dfv
            m -= dm
            if abs(dm) < tol_m:
                break
        h = mp.mpf(10) ** (-(DPS_WORK - 14))
        ml, mh = m - h, m + h
        fl = mp.iv.sin(hpi_iv * ml) - s3_iv * (mp.iv.mpf(ml) + 1) * mp.iv.cos(hpi_iv * ml)
        fh = mp.iv.sin(hpi_iv * mh) - s3_iv * (mp.iv.mpf(mh) + 1) * mp.iv.cos(hpi_iv * mh)
        assert (fl.b < 0 and fh.a > 0) or (fl.a > 0 and fh.b < 0), f"IVT failed for mu_{k}"
        mus_iv.append(mp.iv.mpf([ml, mh]))

    # 2. Regenerate Grant exponent list identically (sum m_j mu_j + n <= A_MAX, sum m_j >= 1)
    g_raw = []
    cur_m = [0] * R_MU
    def rec_g(idx, cur_val, has_mu):
        if idx == R_MU:
            if has_mu:
                n = 0
                while float(mp.mpf(cur_val.mid)) + n <= A_MAX + 1e-9:
                    g_raw.append((tuple(cur_m), n, cur_val + n))
                    n += 1
            return
        m = 0
        while float(mp.mpf(cur_val.mid)) + m * float(mp.mpf(mus_iv[idx].mid)) <= A_MAX + 1e-9:
            cur_m[idx] = m
            rec_g(idx + 1, cur_val + m * mus_iv[idx], has_mu or (m > 0))
            m += 1
        cur_m[idx] = 0
    rec_g(0, mp.iv.mpf(0), False)
    g_raw.sort(key=lambda x: float(mp.mpf(x[2].mid)))
    assert len(g_raw) == K_GRANT

    # 3. Decode binary payload
    raw = zlib.decompress(base64.b85decode(CERT_B85))
    pos = 0
    def get_int():
        nonlocal pos
        hdr = raw[pos]; pos += 1
        if hdr == 0:
            return 0
        neg = bool(hdr & 0x80)
        ln = hdr & 0x7F
        val = int.from_bytes(raw[pos:pos + ln], "big"); pos += ln
        return -val if neg else val

    Sc = 1 << B_CERT
    g_ms = [x[0] for x in g_raw]
    g_ns = [x[1] for x in g_raw]
    g_als = [x[2] for x in g_raw]
    g_c_frac = [Fraction(get_int(), Sc) for _ in range(K_GRANT)]

    p_dr_frac = []; p_c_frac = []; p_sh = []
    for _ in range(P_POLES):
        mant, exp2 = struct.unpack_from("<Ib", raw, pos); pos += 5
        dr_f = Fraction(mant, 1) * (Fraction(1, 1 << (-exp2)) if exp2 < 0 else Fraction(1 << exp2, 1))
        sh = max(0, -2 * exp2 - 38)
        cp_f = Fraction(get_int(), Sc << sh)
        p_dr_frac.append(dr_f); p_c_frac.append(cp_f); p_sh.append(sh)

    s_c_frac = [Fraction(0)] + [Fraction(get_int(), Sc) for _ in range(M_SIN - 1)]
    assert pos == len(raw), f"Trailing bytes: {pos} != {len(raw)}"

    # 4. Exact linear slope cancellation in Q: -1/6 + sum c_j (1+dr_j)/dr_j^2 + sum n a_n = 0
    slope_other = Fraction(-1, 6)
    for j in range(P_POLES):
        dr_f = p_dr_frac[j]
        slope_other += p_c_frac[j] * (1 + dr_f) / (dr_f * dr_f)
    for n in range(1, M_SIN):
        slope_other += (n + 1) * s_c_frac[n]
    s_c_frac[0] = -slope_other

    # 5. Build Grant monomial parent tree
    m_to_id = {tuple([0] * R_MU): 0}
    m_nodes = [(tuple([0] * R_MU), -1, -1)]
    def ensure_m(mt):
        if mt in m_to_id: return m_to_id[mt]
        for j in range(R_MU - 1, -1, -1):
            if mt[j] > 0:
                pid = ensure_m(mt[:j] + (mt[j] - 1,) + mt[j + 1:])
                nid = len(m_nodes)
                m_nodes.append((mt, pid, j))
                m_to_id[mt] = nid
                return nid

    g_groups = {}
    max_n_int = 0
    for k in range(K_GRANT):
        mid = ensure_m(g_ms[k])
        ni = g_ns[k]
        if ni > max_n_int: max_n_int = ni
        cf = g_c_frac[k]
        c_int_B = (cf.numerator << B_WORK) // cf.denominator
        assert cf.numerator << B_WORK == c_int_B * cf.denominator
        ac_iv = g_als[k] * (mp.iv.mpf(cf.numerator) / mp.iv.mpf(cf.denominator))
        ac_mid = int(mp.nint(mp.mpf(ac_iv.mid) * S))
        ac_val = mp.iv.mpf(ac_mid) * invS_iv
        ac_err = max(abs(ac_iv.a - ac_val).b, abs(ac_iv.b - ac_val).b)
        ac_rad = up_f(float(mp.mpf(ac_err)) * 1.001 + invS_f * 1e-10)
        cf_abs = up_f(abs(float(cf)))
        ac_abs = up_f(float(mp.mpf(abs(ac_iv).b)))
        g_groups.setdefault(mid, []).append((ni, c_int_B, ac_mid, ac_rad, cf_abs, ac_abs))

    # 6. Prepare exact B_WORK-bit integers & numpy error arrays for Poles (pre-scaled by 2^{sh_j} so den_j >= 0.25!)
    pole_tuples = []
    p_dr2_f = np.empty(P_POLES, dtype=np.float64)
    p_r4_f = np.empty(P_POLES, dtype=np.float64)
    p_cpr_abs_a = np.empty(P_POLES, dtype=np.float64)
    p_d2_f = np.empty(P_POLES, dtype=np.float64)
    p_r_f = np.empty(P_POLES, dtype=np.float64)
    for j in range(P_POLES):
        dr = p_dr_frac[j]; r = 1 + dr; cp = p_c_frac[j]; sh = p_sh[j]
        fac = 1 << sh
        dr2 = dr * dr * fac; r4 = 4 * r * fac; cpr = cp * r * fac; d2 = dr * (2 + dr) * fac
        def exact_B(fr):
            num = fr.numerator * S
            q, rem = divmod(num, fr.denominator)
            assert rem == 0, f"Pole {j} not exact in B_WORK={B_WORK}"
            return q
        pole_tuples.append((exact_B(dr2), exact_B(r4), exact_B(cpr), exact_B(d2)))
        p_dr2_f[j] = dn_f(float(dr2))
        p_r4_f[j] = dn_f(float(r4))
        p_cpr_abs_a[j] = up_f(abs(float(cpr)))
        p_d2_f[j] = up_f(float(d2))
        p_r_f[j] = up_f(float(r * fac))

    # 7. Prepare Sines in B_WORK-bit int + precomputed constant Clenshaw rounding bounds!
    s_a_B = []; s_na_B = []
    s_a_err = []; s_na_err = []
    s_a_abs = []; s_na_abs = []
    for n in range(M_SIN):
        fr = s_c_frac[n]
        num = fr.numerator * S
        q, rem = divmod(num, fr.denominator)
        if 2 * rem >= fr.denominator: q += 1
        s_a_B.append(q); s_a_err.append(0.0 if rem == 0 else invS_f)
        s_a_abs.append(up_f(abs(float(fr))))
        fr_n = (n + 1) * fr
        num_n = fr_n.numerator * S
        qn, remn = divmod(num_n, fr_n.denominator)
        if 2 * remn >= fr_n.denominator: qn += 1
        s_na_B.append(qn); s_na_err.append(0.0 if remn == 0 else invS_f)
        s_na_abs.append(up_f(abs(float(fr_n))))

    # Precompute constant Clenshaw envelope: |u_{k+1}| <= sum_{j=k+1}^M (j - k) |a_j|
    # Total Clenshaw error <= two_ct_rad * C_clen_u + C_clen_u0 (constant per eval!)
    C_clen_u = 0.0; C_clen_u0 = 0.0
    C_clen_v = 0.0; C_clen_v0 = 0.0
    for k in range(1, M_SIN + 1):
        ub_u = 0.0; ub_v = 0.0
        for j in range(k + 1, M_SIN + 1):
            ub_u = up_f(ub_u + up_f((j - k) * s_a_abs[j - 1]))
            ub_v = up_f(ub_v + up_f((j - k) * s_na_abs[j - 1]))
        C_clen_u = up_f(C_clen_u + up_f(k * ub_u))
        C_clen_u0 = up_f(C_clen_u0 + up_f(k * up_f(s_a_err[k - 1] + invS_f)))
        C_clen_v = up_f(C_clen_v + up_f(k * ub_v))
        C_clen_v0 = up_f(C_clen_v0 + up_f(k * up_f(s_na_err[k - 1] + invS_f)))
    # Reversed tuples for fastest Clenshaw loop
    s_rev = list(zip(reversed(s_a_B), reversed(s_na_B)))

    return {
        "B": B_WORK, "S": S, "S2": S * S, "invS_iv": invS_iv, "invS_f": invS_f,
        "mus_iv": mus_iv, "m_nodes": m_nodes, "g_groups": g_groups, "max_n_int": max_n_int,
        "g_ms": g_ms, "g_ns": g_ns, "g_als": g_als, "g_c_frac": g_c_frac,
        "p_dr_frac": p_dr_frac, "p_c_frac": p_c_frac, "s_c_frac": s_c_frac,
        "pole_tuples": pole_tuples, "p_dr2_f": p_dr2_f, "p_r4_f": p_r4_f,
        "p_cpr_abs_a": p_cpr_abs_a, "p_d2_f": p_d2_f, "p_r_f": p_r_f,
        "s_rev": s_rev, "C_clen_u": C_clen_u, "C_clen_u0": C_clen_u0,
        "C_clen_v": C_clen_v, "C_clen_v0": C_clen_v0,
    }

# ============================================================================
# 3. Fast Rigorous Point Evaluator (Tree Grant + Vectorized-Bound Int Poles + Clenshaw)
# ============================================================================

def iv_to_int_ball(x_iv, S, invS_iv):
    m = int(mp.nint(mp.mpf(x_iv.mid) * S))
    val = mp.iv.mpf(m) * invS_iv
    err = max(abs(x_iv.a - val).b, abs(x_iv.b - val).b)
    return m, up_f(float(mp.mpf(err)) * 1.001 + float(mp.mpf(invS_iv.b)) * 1e-10)

def int_ball_to_iv(m, rad, invS_iv):
    r_iv = mp.iv.mpf(rad)
    return mp.iv.mpf(m) * invS_iv + mp.iv.mpf([-r_iv.b, r_iv.b])

def eval_theta_phi_iv(t_iv, ex_iv, ctx):
    B = ctx["B"]; S = ctx["S"]; S2 = ctx["S2"]; invS_iv = ctx["invS_iv"]; invS_f = ctx["invS_f"]
    mus_iv = ctx["mus_iv"]
    pi_iv = mp.iv.pi
    # Exact identities from tan(t/4) = ex = exp(-x):
    #   sin(t/2) = 2*ex / (1 + ex^2), cos(t/2) = (1 - ex^2) / (1 + ex^2)
    #   sin(t) = 2*sin(t/2)*cos(t/2), cos(t) = 1 - 2*sin^2(t/2)
    ex2 = ex_iv * ex_iv
    inv_1pex2 = 1 / (1 + ex2)
    sth_iv = (2 * ex_iv) * inv_1pex2
    cth_iv = (1 - ex2) * inv_1pex2
    two_sth_iv = 2 * sth_iv
    sth2_iv = sth_iv * sth_iv
    st_iv = two_sth_iv * cth_iv
    ct_iv = 1 - 2 * sth2_iv
    pimt_half = (pi_iv - t_iv) / 2

    # --- 1. Tree-factored Grant evaluation ---
    ln_two_sth = mp.iv.log(two_sth_iv)
    z1_re = []; z1_im = []; z1_rad = []; z1_abs = []
    for j in range(R_MU):
        p_iv = mp.iv.exp(mus_iv[j] * ln_two_sth)
        ang_iv = mus_iv[j] * pimt_half
        zr_iv = p_iv * mp.iv.cos(ang_iv); zi_iv = p_iv * mp.iv.sin(ang_iv)
        mr, rr = iv_to_int_ball(zr_iv, S, invS_iv)
        mi, ri = iv_to_int_ball(zi_iv, S, invS_iv)
        z1_re.append(mr); z1_im.append(mi)
        z1_rad.append(up_f((rr + ri) * 1.0001))
        z1_abs.append(up_f((float(mp.mpf(abs(zr_iv).b)) + float(mp.mpf(abs(zi_iv).b))) * 1.0001))

    m_nodes = ctx["m_nodes"]; NM = len(m_nodes)
    m_re = [0] * NM; m_im = [0] * NM; m_rad = [0.0] * NM; m_abs = [0.0] * NM
    m_re[0] = S; m_abs[0] = 1.0
    for id_ in range(1, NM):
        _, pid, j = m_nodes[id_]
        pr, pi_ = m_re[pid], m_im[pid]
        zr, zi = z1_re[j], z1_im[j]
        m_re[id_] = (pr * zr - pi_ * zi) >> B
        m_im[id_] = (pr * zi + pi_ * zr) >> B
        rp, rz = m_rad[pid], z1_rad[j]
        ap, az = m_abs[pid], z1_abs[j]
        rad_n = (ap * rz + az * rp + 2.0 * rp * rz + 2.0 * invS_f) * 1.0000001
        m_rad[id_] = rad_n
        m_abs[id_] = (ap * az + 2.0 * rad_n) * 1.0000001

    max_n = ctx["max_n_int"]
    w1r_iv = two_sth_iv * sth_iv; w1i_iv = two_sth_iv * cth_iv
    w_re = [S]; w_im = [0]; w_rad = [0.0]; w_abs = [1.0]
    wr_cur = mp.iv.mpf(1); wi_cur = mp.iv.mpf(0)
    for _ in range(max_n):
        wr_cur, wi_cur = wr_cur * w1r_iv - wi_cur * w1i_iv, wr_cur * w1i_iv + wi_cur * w1r_iv
        mr, rr = iv_to_int_ball(wr_cur, S, invS_iv)
        mi, ri = iv_to_int_ball(wi_cur, S, invS_iv)
        w_re.append(mr); w_im.append(mi)
        w_rad.append(up_f((rr + ri) * 1.0001))
        w_abs.append(up_f((float(mp.mpf(abs(wr_cur).b)) + float(mp.mpf(abs(wi_cur).b))) * 1.0001))

    g_th_int = 0; g_th_rad = 0.0
    g_ph_re_int = 0; g_ph_im_int = 0; g_ph_rad = 0.0
    F_UP = 1.0000001
    for mid, items in ctx["g_groups"].items():
        pth_r = 0; pth_i = 0; pth_rad = 0.0; pth_abs = 0.0
        pph_r = 0; pph_i = 0; pph_rad = 0.0; pph_abs = 0.0
        for ni, cB, acB, ac_rad, cf_abs, ac_abs in items:
            wr, wi, wrad, wabs = w_re[ni], w_im[ni], w_rad[ni], w_abs[ni]
            pth_r += (cB * wr) >> B
            pth_i += (cB * wi) >> B
            pth_rad = (pth_rad + cf_abs * wrad + 2.0 * invS_f) * F_UP
            pth_abs = (pth_abs + cf_abs * wabs) * F_UP
            pph_r += (acB * wr) >> B
            pph_i += (acB * wi) >> B
            pph_rad = (pph_rad + ac_abs * wrad + wabs * ac_rad + ac_rad * wrad + 2.0 * invS_f) * F_UP
            pph_abs = (pph_abs + ac_abs * wabs) * F_UP
        mr, mi, mrad, mabs = m_re[mid], m_im[mid], m_rad[mid], m_abs[mid]
        g_th_int += (mr * pth_i + mi * pth_r) >> B
        g_th_rad = (g_th_rad + mabs * pth_rad + pth_abs * mrad + 2.0 * mrad * pth_rad + 2.0 * invS_f) * F_UP
        g_ph_re_int += (mr * pph_r - mi * pph_i) >> B
        g_ph_im_int += (mr * pph_i + mi * pph_r) >> B
        g_ph_rad = (g_ph_rad + mabs * pph_rad + pph_abs * mrad + 2.0 * mrad * pph_rad + 2.0 * invS_f) * F_UP

    g_th_iv = int_ball_to_iv(g_th_int, up_f(g_th_rad * 1.01), invS_iv)
    g_ph_re_iv = int_ball_to_iv(g_ph_re_int, up_f(g_ph_rad * 1.01), invS_iv)
    g_ph_im_iv = int_ball_to_iv(g_ph_im_int, up_f(g_ph_rad * 1.01), invS_iv)
    g_ph_iv = (g_ph_re_iv * cth_iv + g_ph_im_iv * sth_iv) / two_sth_iv

    # --- 2. Poles: pure C-speed int loop + 1 vectorized numpy outward error bound ---
    sth2_B, sth2_rad = iv_to_int_ball(sth2_iv, S, invS_iv)
    p_th_int = 0; p_ph_int = 0
    for dr2_j, r4_j, cpr_j, d2_j in ctx["pole_tuples"]:
        den = dr2_j + ((r4_j * sth2_B) >> B)
        inv = S2 // den
        b = (cpr_j * inv) >> B
        p_th_int += b
        p_ph_int += (((b * inv) >> B) * d2_j) >> B

    sth2_lo_f = dn_f(float(mp.mpf(sth2_iv.a)))
    err_den_a = up(up(4.0 * ctx["p_r_f"] * sth2_rad) + invS_f)
    den_lo_a = dn(dn(ctx["p_dr2_f"] + dn(ctx["p_r4_f"] * sth2_lo_f)) - err_den_a)
    assert np.all(den_lo_a > 0.0), "Pole den underflow"
    err_inv_a = up(up(err_den_a / dn(den_lo_a * den_lo_a)) + invS_f)
    inv_hi_a = up(1.0 / den_lo_a)
    cpr_a = ctx["p_cpr_abs_a"]
    err_b_a = up(up(cpr_a * err_inv_a) + invS_f)
    b_hi_a = up(up(cpr_a * inv_hi_a) + err_b_a)
    err_bi_a = up(up(b_hi_a * err_inv_a) + up(inv_hi_a * err_b_a) + up(err_b_a * err_inv_a) + invS_f)
    err_ph_a = up(up(ctx["p_d2_f"] * err_bi_a) + invS_f)
    # Safe outward sum of P_POLES nonnegative float64s: (1 + P_POLES * 2e-15) * sum
    sfac = 1.0 + P_POLES * 2.0e-15
    p_th_rad = up_f(float(np.sum(err_b_a)) * sfac)
    p_ph_rad = up_f(float(np.sum(err_ph_a)) * sfac)
    p_th_iv = int_ball_to_iv(p_th_int, p_th_rad, invS_iv) * st_iv
    p_ph_iv = int_ball_to_iv(p_ph_int, p_ph_rad, invS_iv) * st_iv

    # --- 3. Sines: pure Clenshaw int loop + precomputed constant envelope ---
    two_ct_B, two_ct_rad = iv_to_int_ball(2 * ct_iv, S, invS_iv)
    u1 = 0; u2 = 0; v1 = 0; v2 = 0
    for a_k, na_k in ctx["s_rev"]:
        u0 = ((two_ct_B * u1) >> B) - u2 + a_k
        u2 = u1; u1 = u0
        v0 = ((two_ct_B * v1) >> B) - v2 + na_k
        v2 = v1; v1 = v0
    # Exact Clenshaw impulse-response bound: D <= (eta*C + C0) / (1 - eta*M*(M+1)/2) <= 1.01*(eta*C + C0)
    assert up_f(two_ct_rad * (M_SIN * (M_SIN + 1) * 0.5)) < 0.009
    err_u = up_f(up_f(up_f(two_ct_rad * ctx["C_clen_u"]) + ctx["C_clen_u0"]) * 1.01)
    err_v = up_f(up_f(up_f(two_ct_rad * ctx["C_clen_v"]) + ctx["C_clen_v0"]) * 1.01)
    s_th_iv = int_ball_to_iv(u1, err_u, invS_iv) * st_iv
    s_ph_iv = int_ball_to_iv(v1, err_v, invS_iv) * st_iv

    th_iv = pi_iv / 6 - t_iv / 6 + g_th_iv + p_th_iv + s_th_iv
    ph_iv = g_ph_iv + p_ph_iv + s_ph_iv
    return th_iv, ph_iv

# ============================================================================
# 4. Near-Crest Analytic Cap on (0, t_min] via Exact Generalized Power Series
# ============================================================================

def verify_crest_cap(t_min_iv, ctx):
    t_hi = mp.iv.mpf(t_min_iv.b)
    mus_iv = ctx["mus_iv"]
    pi_iv = mp.iv.pi
    A_cut = A_MAX
    exps_map = {}
    def gen_m(j, cur_m, cur_val):
        if j == R_MU:
            n = 0
            while float(mp.mpf(cur_val.a)) + n <= A_cut + 1e-9:
                exps_map[(tuple(cur_m), n)] = cur_val + n
                n += 1
            return
        m = 0
        while float(mp.mpf(cur_val.a)) + m * float(mp.mpf(mus_iv[j].a)) <= A_cut + 1e-9:
            cur_m[j] = m
            gen_m(j + 1, cur_m, cur_val + m * mus_iv[j])
            m += 1
        cur_m[j] = 0
    gen_m(0, [0] * R_MU, mp.iv.mpf(0))
    keys = sorted(exps_map.keys(), key=lambda kv: float(mp.mpf(exps_map[kv].mid)))
    key_to_idx = {k: i for i, k in enumerate(keys)}
    NE = len(keys)
    a_vals = [exps_map[k] for k in keys]
    A_iv = mp.iv.mpf(A_cut)
    D = int(A_cut)
    z_m = tuple([0] * R_MU)

    def t_pow_hi(exp_iv):
        return (t_hi ** exp_iv).b

    t_pows = [mp.iv.mpf(1)] + [t_pow_hi(a_vals[i]) for i in range(1, NE)]
    inv_tA = (mp.iv.mpf(1) / t_pow_hi(A_iv)).b
    # Precompute exact sparse multiplication table (only pairs with a_i + a_j <= A_cut!)
    # AND suffix cutoff j_cut[i] for O(NE) exact overflow remainder!
    mul_rows = []
    j_cut = [NE] * NE
    for i in range(NE):
        mi, ni = keys[i]
        row = []
        cut = NE
        for j in range(NE):
            mj, nj = keys[j]
            k = (tuple(mi[d] + mj[d] for d in range(R_MU)), ni + nj)
            if k in key_to_idx:
                row.append((j, key_to_idx[k]))
            else:
                if cut == NE:
                    cut = j
                assert a_vals[i].a + a_vals[j].a > A_cut
        assert len(row) == cut, "Non-monotone key ordering"
        mul_rows.append(row)
        j_cut[i] = cut

    def ser_zero():
        return [mp.iv.mpf(0)] * NE, mp.iv.mpf(0)

    def ser_add(s1, s2, scale=1):
        c1, r1 = s1; c2, r2 = s2
        if scale == 1:
            return [c1[i] + c2[i] for i in range(NE)], (r1 + r2).b
        sc = mp.iv.mpf(scale)
        return [c1[i] + sc * c2[i] for i in range(NE)], (r1 + abs(sc).b * r2).b

    def ser_mul(s1, s2):
        c1, r1 = s1; c2, r2 = s2
        out = [mp.iv.mpf(0)] * NE
        # Suffix sums of |c2[j]| * t_pows[j] for exact O(NE) overflow bounding!
        w2 = [(abs(c2[j]).b * t_pows[j]).b for j in range(NE)]
        suf2 = [mp.iv.mpf(0)] * (NE + 1)
        acc = mp.iv.mpf(0)
        for j in range(NE - 1, -1, -1):
            acc = (acc + w2[j]).b
            suf2[j] = acc
        sup2 = (acc + r2 * t_pow_hi(A_iv)).b
        sup1 = (r1 * t_pow_hi(A_iv)).b
        ovf = mp.iv.mpf(0)
        for i in range(NE):
            ci = c1[i]
            if ci.a == 0 and ci.b == 0: continue
            w1_i = (abs(ci).b * t_pows[i]).b
            sup1 = (sup1 + w1_i).b
            for j, target in mul_rows[i]:
                cj = c2[j]
                if cj.a != 0 or cj.b != 0:
                    out[target] += ci * cj
            # All overflow pairs (i, j) with j >= j_cut[i] (plus any non-contiguous overflow handled safely):
            # Note: since keys are sorted by a_vals, every j >= j_cut[i] is overflow; check if any j < j_cut[i] was NOT in mul_rows[i]
            if j_cut[i] < NE:
                ovf = (ovf + w1_i * suf2[j_cut[i]]).b
        rem = (ovf * inv_tA + sup1 * r2 + sup2 * r1).b
        return out, rem

    # 2 sin(t/2)/t = 1 + g(t)
    M_half = D // 2 + 2
    g_poly = [mp.iv.mpf(0)] * (D + 1)
    fact = 1
    for m in range(1, M_half + 1):
        fact *= (2 * m) * (2 * m + 1)
        deg = 2 * m
        term = ((-1) ** m) * (mp.iv.mpf(1) / (mp.iv.mpf(4) ** m * mp.iv.mpf(fact)))
        if deg <= D:
            g_poly[deg] = term
        else:
            g_rem = (abs(term).b * (t_hi ** (deg - A_cut))).b
            break
    g_err_abs = (g_rem * (t_hi ** A_cut)).b
    g_abs_hi = ((t_hi ** 2) / 24 + g_err_abs).b

    def pow_sinc_poly(alpha_iv, max_deg):
        K_bin = max_deg // 2 + 1
        res = [mp.iv.mpf(0)] * (max_deg + 1); res[0] = mp.iv.mpf(1)
        gpow = [mp.iv.mpf(0)] * (max_deg + 1); gpow[0] = mp.iv.mpf(1)
        gpow_rem = mp.iv.mpf(0); res_err = mp.iv.mpf(0)
        binom = mp.iv.mpf(1)
        for k in range(1, K_bin + 1):
            binom = binom * (alpha_iv - (k - 1)) / k
            ng = [mp.iv.mpf(0)] * (max_deg + 1); ng_err = mp.iv.mpf(0)
            for i in range(max_deg + 1):
                if gpow[i].a == 0 and gpow[i].b == 0: continue
                for j in range(2, D + 1, 2):
                    if g_poly[j].a == 0 and g_poly[j].b == 0: continue
                    if i + j <= max_deg: ng[i + j] += gpow[i] * g_poly[j]
                    else: ng_err = (ng_err + abs(gpow[i] * g_poly[j]).b * (t_hi ** (i + j))).b
            gp_sup = (g_abs_hi ** (k - 1)).b
            gpow_rem = (ng_err + gp_sup * g_err_abs + gpow_rem * g_abs_hi + gpow_rem * g_err_abs).b
            gpow = ng
            for i in range(max_deg + 1): res[i] += binom * gpow[i]
            res_err = (res_err + abs(binom).b * gpow_rem).b
        q_tail = ((1 + abs(alpha_iv).b) * g_abs_hi).b
        assert float(mp.mpf(q_tail)) < 0.1
        res_err = (res_err + (q_tail ** (K_bin + 1)) / (1 - q_tail)).b
        return res, res_err

    def trig_shift_poly(A0_iv, B_iv, max_deg, is_sin):
        s0 = mp.iv.sin(A0_iv); c0 = mp.iv.cos(A0_iv)
        res = [mp.iv.mpf(0)] * (max_deg + 1)
        Bpow = mp.iv.mpf(1); fact_l = 1
        for m in range(max_deg + 1):
            if m > 0: Bpow = Bpow * B_iv; fact_l *= m
            r = m % 4
            if is_sin: c_tr = s0 if r == 0 else (-c0 if r == 1 else (-s0 if r == 2 else c0))
            else: c_tr = c0 if r == 0 else (s0 if r == 1 else (-c0 if r == 2 else -s0))
            res[m] = c_tr * Bpow / fact_l
        rem = (((abs(B_iv).b * t_hi) ** (max_deg + 1)) / (fact_l * (max_deg + 1))).b
        return res, rem

    th_ser = ser_zero(); tph_ser = ser_zero()
    th_ser[0][key_to_idx[(z_m, 1)]] -= mp.iv.mpf(1) / 6
    inv_tA = (mp.iv.mpf(1) / t_pow_hi(A_iv)).b

    # 1. Grant terms
    for k in range(K_GRANT):
        mt = ctx["g_ms"][k]; ni = ctx["g_ns"][k]; cf = ctx["g_c_frac"][k]; alpha_iv = ctx["g_als"][k]
        c_iv = mp.iv.mpf(cf.numerator) / mp.iv.mpf(cf.denominator)
        max_d = int(math.floor(A_cut - float(mp.mpf(alpha_iv.a)) + 1e-9))
        t_al = t_pow_hi(alpha_iv)
        p1, e1 = pow_sinc_poly(alpha_iv, max_d)
        p2, e2 = trig_shift_poly(alpha_iv * pi_iv / 2, alpha_iv / 2, max_d, True)
        prod_err = mp.iv.mpf(0); p1_sup = e1; p2_sup = e2
        for i in range(max_d + 1):
            p1_sup = (p1_sup + abs(p1[i]).b * (t_hi ** i)).b
            p2_sup = (p2_sup + abs(p2[i]).b * (t_hi ** i)).b
        for i in range(max_d + 1):
            for j in range(max_d + 1):
                term = c_iv * p1[i] * p2[j]
                if i + j <= max_d: th_ser[0][key_to_idx[(mt, ni + i + j)]] += term
                else: prod_err = (prod_err + abs(term).b * (t_hi ** (i + j))).b
        th_ser = (th_ser[0], (th_ser[1] + (t_al * (prod_err + abs(c_iv).b * (p1_sup * e2 + p2_sup * e1))) * inv_tA).b)

        q1, qe1 = pow_sinc_poly(alpha_iv - 1, max_d)
        q2, qe2 = trig_shift_poly(alpha_iv * pi_iv / 2, (alpha_iv + 1) / 2, max_d, False)
        ac_iv = alpha_iv * c_iv
        qprod_err = mp.iv.mpf(0); q1_sup = qe1; q2_sup = qe2
        for i in range(max_d + 1):
            q1_sup = (q1_sup + abs(q1[i]).b * (t_hi ** i)).b
            q2_sup = (q2_sup + abs(q2[i]).b * (t_hi ** i)).b
        for i in range(max_d + 1):
            for j in range(max_d + 1):
                term = ac_iv * q1[i] * q2[j]
                if i + j <= max_d: tph_ser[0][key_to_idx[(mt, ni + i + j)]] += term
                else: qprod_err = (qprod_err + abs(term).b * (t_hi ** (i + j))).b
        tph_ser = (tph_ser[0], (tph_ser[1] + (t_al * (qprod_err + abs(ac_iv).b * (q1_sup * qe2 + q2_sup * qe1))) * inv_tA).b)

    # 2. Poles
    sin_p, sin_e = trig_shift_poly(mp.iv.mpf(0), mp.iv.mpf(-1), D, True)
    cos_p, cos_e = trig_shift_poly(mp.iv.mpf(0), mp.iv.mpf(-1), D, False)
    fsth2_p = [mp.iv.mpf(0)] * (D + 1)
    for m in range(2, D + 1, 2): fsth2_p[m] = -2 * cos_p[m]
    fsth2_e = (2 * cos_e).b
    fsth2_hi = (t_hi ** 2).b
    M_pole = D // 2
    fpows = [[mp.iv.mpf(0)] * (D + 1) for _ in range(M_pole + 1)]
    fpows[0][0] = mp.iv.mpf(1)
    fpows_err = [mp.iv.mpf(0)] * (M_pole + 1)
    for m in range(1, M_pole + 1):
        err_m = mp.iv.mpf(0)
        for i in range(D + 1):
            if fpows[m - 1][i].a == 0 and fpows[m - 1][i].b == 0: continue
            for j in range(2, D + 1, 2):
                if i + j <= D: fpows[m][i + j] += fpows[m - 1][i] * fsth2_p[j]
                else: err_m = (err_m + abs(fpows[m - 1][i] * fsth2_p[j]).b * (t_hi ** (i + j))).b
        fpows_err[m] = (err_m + (fsth2_hi ** (m - 1)) * fsth2_e + fpows_err[m - 1] * (fsth2_hi + fsth2_e)).b

    sfp = [[mp.iv.mpf(0)] * (D + 1) for _ in range(M_pole + 1)]; sfp_err = [mp.iv.mpf(0)] * (M_pole + 1)
    tsfp = [[mp.iv.mpf(0)] * (D + 1) for _ in range(M_pole + 1)]; tsfp_err = [mp.iv.mpf(0)] * (M_pole + 1)
    for m in range(M_pole + 1):
        em = mp.iv.mpf(0); tem = mp.iv.mpf(0)
        for i in range(D + 1):
            if fpows[m][i].a == 0 and fpows[m][i].b == 0: continue
            for j in range(1, D + 1, 2):
                prod = fpows[m][i] * sin_p[j]
                if i + j <= D: sfp[m][i + j] += prod
                else: em = (em + abs(prod).b * (t_hi ** (i + j))).b
                if i + j + 1 <= D: tsfp[m][i + j + 1] += prod
                else: tem = (tem + abs(prod).b * (t_hi ** (i + j + 1))).b
        sfp_err[m] = (em + (fsth2_hi ** m) * sin_e + fpows_err[m] * (t_hi + sin_e)).b
        tsfp_err[m] = (tem + t_hi * ((fsth2_hi ** m) * sin_e + fpows_err[m] * (t_hi + sin_e))).b

    pole_th_poly = [mp.iv.mpf(0)] * (D + 1); pole_th_err = mp.iv.mpf(0)
    pole_tph_poly = [mp.iv.mpf(0)] * (D + 1); pole_tph_err = mp.iv.mpf(0)
    for j in range(P_POLES):
        dr_f = ctx["p_dr_frac"][j]; cp_f = ctx["p_c_frac"][j]
        dr_iv = mp.iv.mpf(dr_f.numerator) / mp.iv.mpf(dr_f.denominator)
        r_iv = 1 + dr_iv
        cp_iv = mp.iv.mpf(cp_f.numerator) / mp.iv.mpf(cp_f.denominator)
        inv_dr2 = 1 / (dr_iv * dr_iv); q_iv = r_iv * inv_dr2
        u_max = (q_iv.b * fsth2_hi).b
        assert float(mp.mpf(u_max)) < 0.25, f"t_min too close to pole {j}"
        cpr_inv2 = cp_iv * r_iv * inv_dr2; d2_inv2 = dr_iv * (2 + dr_iv) * inv_dr2
        qpow = mp.iv.mpf(1)
        for m in range(M_pole + 1):
            w_th = cpr_inv2 * qpow; w_ph = w_th * d2_inv2 * (m + 1)
            for deg in range(1, D + 1, 2): pole_th_poly[deg] += w_th * sfp[m][deg]
            for deg in range(2, D + 1, 2): pole_tph_poly[deg] += w_ph * tsfp[m][deg]
            pole_th_err = (pole_th_err + abs(w_th).b * sfp_err[m]).b
            pole_tph_err = (pole_tph_err + abs(w_ph).b * tsfp_err[m]).b
            qpow = -qpow * q_iv
        pole_th_err = (pole_th_err + abs(cpr_inv2).b * t_hi * (u_max ** (M_pole + 1)) / (1 - u_max)).b
        pole_tph_err = (pole_tph_err + abs(cpr_inv2 * d2_inv2).b * (t_hi ** 2) * (M_pole + 2) * (u_max ** (M_pole + 1)) / ((1 - u_max) ** 2)).b
    for deg in range(1, D + 1, 2): th_ser[0][key_to_idx[(z_m, deg)]] += pole_th_poly[deg]
    for deg in range(2, D + 1, 2): tph_ser[0][key_to_idx[(z_m, deg)]] += pole_tph_poly[deg]
    th_ser = (th_ser[0], (th_ser[1] + pole_th_err * inv_tA).b)
    tph_ser = (tph_ser[0], (tph_ser[1] + pole_tph_err * inv_tA).b)

    # 3. Fourier Sines
    sin_th_err = mp.iv.mpf(0); sin_tph_err = mp.iv.mpf(0)
    a_ivs = [mp.iv.mpf(fr.numerator) / mp.iv.mpf(fr.denominator) for fr in ctx["s_c_frac"]]
    fact = 1
    for m in range(D // 2 + 1):
        deg = 2 * m + 1
        if m > 0: fact *= (2 * m) * (2 * m + 1)
        sgn = 1 if (m % 2 == 0) else -1
        if deg <= D:
            s_mom = mp.iv.mpf(0)
            for n_i, a_iv in enumerate(a_ivs): s_mom += a_iv * ((n_i + 1) ** deg)
            th_ser[0][key_to_idx[(z_m, deg)]] += sgn * s_mom / fact
        if deg + 1 <= D:
            s_mom2 = mp.iv.mpf(0)
            for n_i, a_iv in enumerate(a_ivs): s_mom2 += a_iv * ((n_i + 1) ** (deg + 1))
            tph_ser[0][key_to_idx[(z_m, deg + 1)]] += sgn * s_mom2 / fact
    deg_rem = D + 1 if (D % 2 == 0) else D + 2; fact_rem = math.factorial(deg_rem)
    deg_r2 = D if (D % 2 == 1) else D + 1; fact_r2 = math.factorial(deg_r2)
    for n_i, a_iv in enumerate(a_ivs):
        nv = n_i + 1
        sin_th_err = (sin_th_err + abs(a_iv).b * ((nv * t_hi) ** deg_rem) / fact_rem).b
        sin_tph_err = (sin_tph_err + abs(a_iv).b * nv * t_hi * ((nv * t_hi) ** deg_r2) / fact_r2).b
    th_ser = (th_ser[0], (th_ser[1] + sin_th_err * inv_tA).b)
    tph_ser = (tph_ser[0], (tph_ser[1] + sin_tph_err * inv_tA).b)

    t1_coeff = th_ser[0][key_to_idx[(z_m, 1)]]
    assert t1_coeff.a <= 0 <= t1_coeff.b, "Exact linear slope cancellation failed"

    # 4. sin(pi/6 + delta) -> J_0 -> (S - J)/J -> t*rho
    K_trig = int(math.ceil(A_cut / float(mp.mpf(mus_iv[0].a)))) + 1
    d_sup = (th_ser[1] * t_pow_hi(A_iv)).b
    for i in range(1, NE): d_sup = (d_sup + abs(th_ser[0][i]).b * t_pow_hi(a_vals[i])).b
    sin_d = ser_zero(); cos_d = ser_zero(); cos_d[0][0] = mp.iv.mpf(1)
    dpow = ser_zero(); dpow[0][0] = mp.iv.mpf(1)
    fact = 1
    for m in range(1, K_trig + 1):
        dpow = ser_mul(dpow, th_ser); fact *= m; inv_f = mp.iv.mpf(1) / fact
        sgn = 1 if ((m // 2) % 2 == 0) else -1
        if m % 2 == 1: sin_d = ser_add(sin_d, dpow, sgn * inv_f)
        else: cos_d = ser_add(cos_d, dpow, sgn * inv_f)
    tail_tr = ((d_sup ** (K_trig + 1)) / math.factorial(K_trig + 1)).b
    sin_d = (sin_d[0], (sin_d[1] + tail_tr * inv_tA).b)
    cos_d = (cos_d[0], (cos_d[1] + tail_tr * inv_tA).b)
    S_ser = ser_add(ser_add(ser_zero(), cos_d, mp.iv.mpf("0.5")), sin_d, mp.iv.sqrt(3) / 2)

    J_c = [S_ser[0][i] / (a_vals[i] + 1) for i in range(NE)]
    J_r = (S_ser[1] / (A_cut + 1)).b
    J_ser = (J_c, J_r)
    SmJ = ser_add(S_ser, J_ser, -1)
    uJ_c = [2 * J_c[i] for i in range(NE)]; uJ_c[0] = mp.iv.mpf(0)
    assert (2 * J_c[0] - 1).a <= 0 <= (2 * J_c[0] - 1).b
    uJ = (uJ_c, (2 * J_r).b)
    uJ_sup = (uJ[1] * t_pow_hi(A_iv)).b
    for i in range(1, NE): uJ_sup = (uJ_sup + abs(uJ[0][i]).b * t_pow_hi(a_vals[i])).b
    assert float(mp.mpf(uJ_sup)) < 0.1

    inv_1pu = ser_zero(); inv_1pu[0][0] = mp.iv.mpf(1)
    upow = ser_zero(); upow[0][0] = mp.iv.mpf(1)
    for m in range(1, K_trig + 1):
        upow = ser_mul(upow, uJ)
        inv_1pu = ser_add(inv_1pu, upow, (-1) ** m)
    inv_1pu = (inv_1pu[0], (inv_1pu[1] + ((uJ_sup ** (K_trig + 1)) / (1 - uJ_sup)) * inv_tA).b)
    ratio_ser = ser_mul(ser_add(ser_zero(), SmJ, 2), inv_1pu)

    # Exact Bernoulli numbers in Fraction for 1 - (t/2) cot(t/2)
    A_b = [Fraction(0)] * (D + 5); B_fr = []
    for m in range(D + 5):
        A_b[m] = Fraction(1, m + 1)
        for j in range(m, 0, -1): A_b[j - 1] = j * (A_b[j - 1] - A_b[j])
        B_fr.append(A_b[0])
    omtc_ser = ser_zero()
    for m in range(1, D // 2 + 1):
        deg = 2 * m
        bf = abs(B_fr[deg]) / math.factorial(deg)
        omtc_ser[0][key_to_idx[(z_m, deg)]] = mp.iv.mpf(bf.numerator) / mp.iv.mpf(bf.denominator)
    q_om = (t_hi / (2 * mp.iv.pi.a)).b
    omtc_ser = (omtc_ser[0], (3 * (q_om ** (2 * (D // 2 + 1))) / (1 - q_om * q_om) * inv_tA).b)

    trho_ser = ser_add(ser_add(ser_zero(), ser_add(ratio_ser, omtc_ser), mp.iv.mpf(1) / 3), tph_ser, -1)
    assert trho_ser[0][0].a == 0 and trho_ser[0][0].b == 0
    delta_crest = mp.iv.mpf(0)
    c_ge1 = mp.iv.mpf("0.562"); c_lt1 = mp.iv.mpf("3.0")
    for i in range(1, NE):
        mag = abs(trho_ser[0][i]).b
        if mag == 0: continue
        w_k = c_ge1 if float(mp.mpf(a_vals[i].a)) >= 1.0 else c_lt1
        delta_crest = (delta_crest + w_k * mag * t_pow_hi(a_vals[i])).b
    delta_crest = (delta_crest + c_ge1 * trho_ser[1] * t_pow_hi(A_iv)).b

    J_at_tmin = mp.iv.mpf(0)
    for i in range(NE):
        if J_c[i].a == 0 and J_c[i].b == 0: continue
        J_at_tmin += J_c[i] * (mp.iv.mpf(1) if i == 0 else (t_min_iv ** a_vals[i]))
    j_rem_abs = (J_r * t_pow_hi(A_iv)).b
    I_tmin_iv = t_min_iv * (J_at_tmin + mp.iv.mpf([-j_rem_abs, j_rem_abs]))

    lnJ_ser = ser_zero(); lnJ_ser[0][0] = -mp.iv.log(2)
    upow = ser_zero(); upow[0][0] = mp.iv.mpf(1)
    for m in range(1, K_trig + 1):
        upow = ser_mul(upow, uJ)
        lnJ_ser = ser_add(lnJ_ser, upow, mp.iv.mpf(1 if m % 2 == 1 else -1) / m)
    lnJ_ser = (lnJ_ser[0], (lnJ_ser[1] + ((uJ_sup ** (K_trig + 1)) / ((K_trig + 1) * (1 - uJ_sup))) * inv_tA).b)
    int_lnJ_crest = mp.iv.mpf(0)
    for i in range(NE):
        if lnJ_ser[0][i].a == 0 and lnJ_ser[0][i].b == 0: continue
        int_lnJ_crest += lnJ_ser[0][i] * (t_min_iv ** (a_vals[i] + 1)) / (a_vals[i] + 1)
    ln_rem_abs = (lnJ_ser[1] * t_pow_hi(A_iv + 1) / (A_cut + 1)).b
    int_lnJ_crest += mp.iv.mpf([-ln_rem_abs, ln_rem_abs])

    th_crest_iv = pi_iv / 6 + mp.iv.mpf([-d_sup, d_sup])
    th_c_lo, th_c_hi = mp_iv_to_f64(th_crest_iv)
    return {
        "delta_crest": delta_crest,
        "I_tmin_iv": I_tmin_iv,
        "int_lnJ_crest": int_lnJ_crest,
        "th_crest_lo": th_c_lo,
        "th_crest_hi": th_c_hi,
        "c_I_crest": mp_iv_to_f64(mp.iv.mpf("0.5") * (1 - uJ_sup))[0],
    }

# ============================================================================
# 5. Fast Exact DCT & Two-Ellipse Bootstrap Panel Verification (100% mpmath.iv!)
# ============================================================================

def precompute_cheb_table(n, ctx):
    B = ctx["B"]; S = ctx["S"]; invS_iv = ctx["invS_iv"]
    step = mp.iv.pi / (2 * n)
    cos_iv = [mp.iv.cos(m * step) for m in range(n + 1)]
    cos_B = []; cos_rad = 0.0
    for c in cos_iv:
        m, r = iv_to_int_ball(c, S, invS_iv)
        cos_B.append(m)
        if r > cos_rad: cos_rad = r
    u_iv = [cos_iv[2 * j + 1] if (2 * j + 1) <= n else -cos_iv[2 * n - (2 * j + 1)] for j in range(n)]
    half = n // 2
    def get_cos_B(m):
        m = m % (4 * n)
        if m <= n: return cos_B[m]
        if m <= 2 * n: return -cos_B[2 * n - m]
        if m <= 3 * n: return -cos_B[m - 2 * n]
        return cos_B[4 * n - m]
    C_half = [[get_cos_B(k * (2 * j + 1)) for j in range(half)] for k in range(n + 1)]
    return {"n": n, "half": half, "u_iv": u_iv, "C_half": C_half, "cos_rad": cos_rad}

def dct_cheb_iv(f_ivs, tab, ctx):
    n = tab["n"]; half = tab["half"]; C_half = tab["C_half"]; cos_rad = tab["cos_rad"]
    S = ctx["S"]; invS_iv = ctx["invS_iv"]; invS_f = ctx["invS_f"]
    f_B = []; f_rad = 0.0; f_abs_sum = 0.0
    for f in f_ivs:
        m, r = iv_to_int_ball(f, S, invS_iv)
        f_B.append(m)
        if r > f_rad: f_rad = r
        f_abs_sum = up_f(f_abs_sum + up_f(float(mp.mpf(abs(f).b))))
    fe = [f_B[j] + f_B[n - 1 - j] for j in range(half)]
    fo = [f_B[j] - f_B[n - 1 - j] for j in range(half)]
    mid_odd = (n % 2 == 1)
    f_mid = f_B[half] if mid_odd else 0
    c_rad = up_f(up_f(2.0 / n) * up_f(up_f(n * f_rad) + up_f(f_abs_sum * cos_rad) + up_f(n * invS_f)) + invS_f)
    out_iv = []
    nS = n * S
    for k in range(n):
        row = C_half[k]; acc = 0
        if k % 2 == 0:
            for j in range(half): acc += fe[j] * row[j]
            if mid_odd: acc += f_mid * (S if (k % 4 == 0) else -S)
        else:
            for j in range(half): acc += fo[j] * row[j]
        out_iv.append(int_ball_to_iv((2 * acc) // nS, c_rad, invS_iv))
    return out_iv

def eval_cheb_poly_at_nodes(G_ivs, tab, ctx):
    n = tab["n"]; half = tab["half"]; C_half = tab["C_half"]; cos_rad = tab["cos_rad"]
    B = ctx["B"]; S = ctx["S"]; invS_iv = ctx["invS_iv"]; invS_f = ctx["invS_f"]
    g_B = []; g_rad_sum = 0.0; g_abs_sum = 0.0
    for k, g in enumerate(G_ivs):
        gg = g / 2 if k == 0 else g
        m, r = iv_to_int_ball(gg, S, invS_iv)
        g_B.append(m)
        g_rad_sum = up_f(g_rad_sum + r)
        if k > 0: g_abs_sum = up_f(g_abs_sum + up_f(float(mp.mpf(abs(gg).b))))
    val_rad = up_f(g_rad_sum + up_f(g_abs_sum * cos_rad) + up_f((n + 2) * invS_f))
    out = [None] * n
    for j in range(half):
        even_s = g_B[0] * S; odd_s = 0
        for k in range(2, n + 1, 2): even_s += g_B[k] * C_half[k][j]
        for k in range(1, n + 1, 2): odd_s += g_B[k] * C_half[k][j]
        out[j] = int_ball_to_iv((even_s + odd_s) >> B, val_rad, invS_iv)
        out[n - 1 - j] = int_ball_to_iv((even_s - odd_s) >> B, val_rad, invS_iv)
    if n % 2 == 1:
        s_mid = g_B[0]
        for k in range(2, n + 1, 2): s_mid += g_B[k] if (k % 4 == 0) else -g_B[k]
        out[half] = int_ball_to_iv(s_mid, val_rad, invS_iv)
    return out

def _iv_cosh(x):
    e = mp.iv.exp(x)
    return (e + 1 / e) / 2

def _iv_sinh(x):
    e = mp.iv.exp(x)
    return (e - 1 / e) / 2

def bound_theta_phi_on_ellipse_iv(xa, xb, rho, ctx):
    """100% outward-rounded mpmath.iv triangle & Law-of-Cosines bounds M_theta, M_Phi on E_rho."""
    old_dps = mp.iv.dps
    mp.iv.dps = 30
    try:
        xa_i = mp.iv.mpf(xa); xb_i = mp.iv.mpf(xb); r_i = mp.iv.mpf(rho)
        xc = (xa_i + xb_i) / 2; hx = (xb_i - xa_i) / 2
        a_r = (r_i + 1 / r_i) / 2; b_r = (r_i - 1 / r_i) / 2
        xmin = (xc - a_r * hx).a; xmax = (xc + a_r * hx).b
        vmax = (b_r * hx).b
        assert vmax < mp.iv.mpf("1.52"), f"Ellipse hits strip: vmax={float(mp.mpf(vmax))}"
        u_abs_min = xmin if xmin > 0 else (mp.iv.mpf(0) if xmax >= 0 else (-xmax).a)
        u_abs_max = max(abs(xmin).b, abs(xmax).b)
        cos_v = mp.iv.cos(vmax).a
        assert cos_v > 0
        sh_min = _iv_sinh(u_abs_min).a
        cosh_lo = mp.iv.sqrt(sh_min * sh_min + cos_v * cos_v).a
        cosh_hi = _iv_cosh(u_abs_max).b
        S_max = (2 / cosh_lo).b
        S_min = (2 / cosh_hi).a
        Vt = (vmax * S_max).b
        if xmin >= 0:
            t_re_max = (4 * mp.iv.atan2(mp.iv.exp(-xmin), 1)).b
        else:
            t_re_max = (2 * mp.iv.pi).b
        t_max = mp.iv.sqrt(t_re_max * t_re_max + Vt * Vt).b
        M_th = (mp.iv.pi / 6 + t_max / 6).b
        M_ph = mp.iv.mpf(0)

        for k in range(K_GRANT):
            cf = ctx["g_c_frac"][k]
            if cf == 0: continue
            ca = abs(mp.iv.mpf(cf.numerator) / mp.iv.mpf(cf.denominator)).b
            al_iv = mp.iv.mpf([mp.mpf(ctx["g_als"][k].a), mp.mpf(ctx["g_als"][k].b)])
            p_th = (S_max ** al_iv).b
            M_th = (M_th + ca * p_th * _iv_cosh(al_iv * Vt / 2).b).b
            if al_iv.a >= 1:
                p_ph = (S_max ** (al_iv - 1)).b
            else:
                p_ph = (S_min ** (al_iv - 1)).b
            M_ph = (M_ph + ca * al_iv.b * p_ph * _iv_cosh((al_iv + 1) * Vt / 2).b).b

        sin_t_max = (S_max * _iv_cosh(Vt / 2)).b
        for j in range(P_POLES):
            dr_f = ctx["p_dr_frac"][j]; cp_f = ctx["p_c_frac"][j]
            if cp_f == 0: continue
            dr_i = mp.iv.mpf(dr_f.numerator) / mp.iv.mpf(dr_f.denominator)
            r_j = 1 + dr_i
            cpr = abs(mp.iv.mpf(cp_f.numerator) / mp.iv.mpf(cp_f.denominator) * r_j).b
            d2 = (dr_i * (2 + dr_i)).b
            den_lo = (cos_v * (dr_i * dr_i + r_j * S_min * S_min)).a
            tb = (cpr * sin_t_max / den_lo).b
            M_th = (M_th + tb).b
            M_ph = (M_ph + tb * d2 / den_lo).b

        for n_i, fr in enumerate(ctx["s_c_frac"]):
            if fr == 0: continue
            ca = abs(mp.iv.mpf(fr.numerator) / mp.iv.mpf(fr.denominator)).b
            nv = n_i + 1
            ch = _iv_cosh(nv * Vt).b
            M_th = (M_th + ca * ch).b
            M_ph = (M_ph + ca * nv * ch).b

        res_th = mp.mpf(M_th); res_ph = mp.mpf(M_ph)
    finally:
        mp.iv.dps = old_dps
    return mp.iv.mpf(res_th).b, mp.iv.mpf(res_ph).b

def verify_main_panels(crest_info, ctx):
    I_cur = crest_info["I_tmin_iv"]
    int_lnJ_tot = crest_info["int_lnJ_crest"]
    delta_panels = mp.iv.mpf(0)
    rho_main_max = mp.iv.mpf(0)
    tab_cache = {}
    c_I_min = crest_info["c_I_crest"]
    sin_max = mp_iv_to_f64(mp.iv.sin(mp.iv.mpf(crest_info["th_crest_hi"])))[1]

    bin_a = []; bin_b = []; bin_Ia_lo = []; bin_Ib_hi = []
    bin_sin_lo = []; bin_sin_hi = []; bin_cos_hi = []

    for p_idx, (xb, xa, rho0, rho1, rho2, n) in enumerate(PANELS_SPEC):
        if n not in tab_cache:
            tab_cache[n] = precompute_cheb_table(n, ctx)
        tab = tab_cache[n]
        u_iv = tab["u_iv"]
        xb_iv = mp.iv.mpf(xb); xa_iv = mp.iv.mpf(xa)
        xc_iv = (xb_iv + xa_iv) / 2; hx_iv = (xb_iv - xa_iv) / 2
        t_left_iv = 4 * mp.iv.atan2(mp.iv.exp(-xb_iv), 1)
        t_right_iv = mp.iv.pi if xa == 0.0 else 4 * mp.iv.atan2(mp.iv.exp(-xa_iv), 1)

        M_th2, M_ph2 = bound_theta_phi_on_ellipse_iv(xa, xb, rho2, ctx)

        t_nodes = []; dtdu_nodes = []; th_nodes = []; ph_nodes = []
        g_nodes = []; sin_nodes = []; x_nodes = []
        for j in range(n):
            xj = xc_iv - hx_iv * u_iv[j]
            ex = mp.iv.exp(-xj)
            tj = 4 * mp.iv.atan2(ex, 1)
            dtdu = 2 * hx_iv / ((ex + 1 / ex) / 2)
            thj, phj = eval_theta_phi_iv(tj, ex, ctx)
            sj = mp.iv.sin(thj)
            x_nodes.append(xj); t_nodes.append(tj); dtdu_nodes.append(dtdu)
            th_nodes.append(thj); ph_nodes.append(phj); sin_nodes.append(sj)
            g_nodes.append(sj * dtdu)

        d_th = dct_cheb_iv(th_nodes, tab, ctx)
        d_ph = dct_cheb_iv(ph_nodes, tab, ctx)

        # All Two-Ellipse Bootstrap inequalities in outward-rounded mpmath.iv!
        # Use exact truncated-degree bootstrap m <= n-1 (minimized over valid m) to avoid rho^n * eps_round amplification!
        r0_iv = mp.iv.mpf(rho0); r1_iv = mp.iv.mpf(rho1); r2_iv = mp.iv.mpf(rho2)
        def boot_radius(d_arr, mid_iv, r_in, r_out, M_out):
            best = None
            base = abs(d_arr[0] / 2 - mid_iv).b
            pref = (2 * M_out * r_out / (r_out - r_in)).b
            rat = (r_in / r_out).b
            rn = (rat ** n).b
            s_cur = base; rp = mp.iv.mpf(1)
            cands = {min(n - 1, c) for c in (20, 40, 64, 96, 140, 200, 260, n - 1)}
            for k in range(1, n):
                rp = (rp * r_in).b
                s_cur = (s_cur + abs(d_arr[k]).b * rp).b
                if k in cands:
                    val = (s_cur + pref * ((rat ** (k + 1)) + rn)).b
                    if best is None or val < best:
                        best = val
            return best

        th_mid_iv = mp.iv.mpf(mp.mpf((d_th[0] / 2).mid))
        R_th1 = boot_radius(d_th, th_mid_iv, r1_iv, r2_iv, M_th2)
        assert float(mp.mpf(R_th1)) < 4.0, f"Panel {p_idx} R_th1 too big: {float(mp.mpf(R_th1))}"

        a1 = ((r1_iv + 1 / r1_iv) / 2).b; b1 = ((r1_iv - 1 / r1_iv) / 2).b
        x1_min = (xc_iv - a1 * hx_iv).a; x1_max = (xc_iv + a1 * hx_iv).b; v1_max = (b1 * hx_iv).b
        u1_abs_min = x1_min if x1_min > 0 else (mp.iv.mpf(0) if x1_max >= 0 else (-x1_max).a)
        sh1 = _iv_sinh(u1_abs_min).a; cv1 = mp.iv.cos(v1_max).a
        cosh1_lo = mp.iv.sqrt(sh1 * sh1 + cv1 * cv1).a
        M_g1 = (_iv_cosh(R_th1) * (2 * hx_iv / cosh1_lo)).b

        d_g = dct_cheb_iv(g_nodes, tab, ctx)
        G = [mp.iv.mpf(0)] * (n + 1)
        for k in range(1, n + 1):
            c_p1 = d_g[k + 1] if (k + 1) < n else mp.iv.mpf(0)
            G[k] = (d_g[k - 1] - c_p1) / (2 * k)
        g0_half = mp.iv.mpf(0)
        for k in range(1, n + 1): g0_half -= G[k] if (k % 2 == 0) else -G[k]
        G[0] = 2 * g0_half
        E_I_real = (8 * M_g1 / ((r1_iv ** (n - 1)) * (r1_iv - 1))).b
        P_at_nodes = eval_cheb_poly_at_nodes(G, tab, ctx)
        I_nodes = [I_cur + P_at_nodes[j] + mp.iv.mpf([-E_I_real, E_I_real]) for j in range(n)]
        dI_pan = g0_half
        for k in range(1, n + 1): dI_pan += G[k]
        I_next = I_cur + dI_pan + mp.iv.mpf([-E_I_real, E_I_real])

        # Certify Re(I_0(t(z))/t(z)) >= J_lo > 0 on E_{rho0} in mpmath.iv!
        a0 = ((r0_iv + 1 / r0_iv) / 2).b; b0 = ((r0_iv - 1 / r0_iv) / 2).b
        x0_min = (xc_iv - a0 * hx_iv).a; x0_max = (xc_iv + a0 * hx_iv).b; v0_max = (b0 * hx_iv).b
        u0_abs_min = x0_min if x0_min > 0 else (mp.iv.mpf(0) if x0_max >= 0 else (-x0_max).a)
        u0_abs_max = max(abs(x0_min).b, abs(x0_max).b)
        sh0 = _iv_sinh(u0_abs_min).a; cv0 = mp.iv.cos(v0_max).a
        cosh0_lo = mp.iv.sqrt(sh0 * sh0 + cv0 * cv0).a
        S0_max = (2 / cosh0_lo).b; Vt0 = (v0_max * S0_max).b; dtdu_max_0 = (hx_iv * S0_max).b
        if x0_min >= 1:
            em = mp.iv.exp(-x0_min).b; eM = mp.iv.exp(-x0_max).a
            err_t = ((em * em) / (3 * (1 - em * em))).b
            t0_lo = (4 * eM * (1 - err_t)).a
            t0_hi = (4 * em * (1 + err_t)).b
            ang_t = (v0_max + mp.iv.atan2(err_t, mp.iv.sqrt(1 - err_t * err_t))).b
        else:
            t_re_lo = (4 * mp.iv.atan2(mp.iv.exp(-x0_max), 1)).a
            t_re_hi = (4 * mp.iv.atan2(mp.iv.exp(-x0_min), 1)).b if x0_min >= 0 else (2 * mp.iv.pi).b
            t0_lo = (t_re_lo - Vt0).a
            t0_hi = mp.iv.sqrt(t_re_hi * t_re_hi + Vt0 * Vt0).b
            ang_t = mp.iv.atan2(Vt0, t0_lo).b
        assert t0_lo > 0

        R_th0 = boot_radius(d_th, th_mid_iv, r0_iv, r2_iv, M_th2)
        sin_mid = mp.iv.sin(th_mid_iv)
        dev_left = abs(I_cur - sin_mid * t_left_iv).b
        dev_int = (_iv_sinh(R_th0) * (1 + a0) * dtdu_max_0).b
        J_lo_A = (sin_mid - (dev_left + dev_int) / t0_lo).a
        J_hi_A = (sin_mid + (dev_left + dev_int) / t0_lo).b

        # Truncated antiderivative bootstrap on E_{rho0} (degree m_I = min(n-1, 80))
        m_I = min(n - 1, 80)
        Gm = [mp.iv.mpf(0)] * (m_I + 2)
        for k in range(1, m_I + 2):
            c_p1 = d_g[k + 1] if (k + 1) <= m_I else mp.iv.mpf(0)
            Gm[k] = (d_g[k - 1] - c_p1) / (2 * k)
        gm0_half = mp.iv.mpf(0)
        for k in range(1, m_I + 2): gm0_half -= Gm[k] if (k % 2 == 0) else -Gm[k]
        E_I0 = ((1 + a0) * 2 * M_g1 * r1_iv / (r1_iv - r0_iv) * (((r0_iv / r1_iv) ** (m_I + 1)) + ((r0_iv / r1_iv) ** n))).b
        I_mid_iv = mp.iv.mpf(mp.mpf((I_cur + gm0_half).mid))
        R_I0 = (E_I0 + abs(I_cur + gm0_half - I_mid_iv).b).b
        rp = mp.iv.mpf(1)
        for k in range(1, m_I + 2):
            rp = (rp * r0_iv).b
            R_I0 = (R_I0 + abs(Gm[k]).b * rp).b
        I0_re_lo = (I_mid_iv - R_I0).a; I0_abs_hi = (abs(I_mid_iv) + R_I0).b
        J_lo_B = mp.iv.mpf(-1); J_hi_B = mp.iv.mpf(1e9)
        if I0_re_lo > 0 and R_I0 < I_mid_iv:
            rat_I = (R_I0 / I_mid_iv).b
            ang_I = mp.iv.atan2(rat_I, mp.iv.sqrt(1 - rat_I * rat_I)).b
            if (ang_I + ang_t).b < mp.iv.mpf("1.45"):
                J_lo_B = ((I0_re_lo / t0_hi) * mp.iv.cos(ang_I + ang_t)).a
                J_hi_B = (I0_abs_hi / t0_lo).b
        J_lo = J_lo_A if J_lo_A >= J_lo_B else J_lo_B
        J_hi = J_hi_B if (J_lo_B > 0 and J_hi_B < J_hi_A) else J_hi_A
        assert J_lo > mp.iv.mpf("0.02"), f"Panel {p_idx} failed J_lo > 0.02"

        M_ph0 = (abs(d_ph[0] / 2).b + boot_radius(d_ph, mp.iv.mpf(mp.mpf((d_ph[0] / 2).mid)), r0_iv, r2_iv, M_ph2)).b
        M_rho0 = (_iv_cosh(R_th0) / (3 * J_lo * t0_lo) + _iv_cosh(u0_abs_max) / 6 + M_ph0).b
        ln_b = max(abs(mp.iv.log(J_lo)).b, abs(mp.iv.log(J_hi)).b)
        M_lnJ0 = ((ln_b + mp.iv.pi / 2) * dtdu_max_0).b

        rho_nodes = []; lnJ_nodes = []
        for j in range(n):
            tj = t_nodes[j]; Ij = I_nodes[j]; Jj = Ij / tj
            ex_j = mp.iv.exp(-x_nodes[j])
            omtc_j = 1 - (tj / 2) * ((1 / ex_j - ex_j) / 2)
            rho_nodes.append(((sin_nodes[j] - Jj) / Jj + omtc_j) / (3 * tj) - ph_nodes[j])
            lnJ_nodes.append(mp.iv.log(Jj) * dtdu_nodes[j])

        d_rho = dct_cheb_iv(rho_nodes, tab, ctx)
        E_rho_real = (4 * M_rho0 / ((r0_iv ** (n - 1)) * (r0_iv - 1))).b
        rho_sup = (abs(d_rho[0] / 2).b + E_rho_real).b
        for k in range(1, n): rho_sup = (rho_sup + abs(d_rho[k]).b).b

        d_lnJ = dct_cheb_iv(lnJ_nodes, tab, ctx)
        E_lnJ_real = (8 * M_lnJ0 / ((r0_iv ** (n - 1)) * (r0_iv - 1))).b
        pan_lnJ = d_lnJ[0]
        for k in range(2, n, 2): pan_lnJ += (2 * d_lnJ[k]) / (1 - k * k)
        int_lnJ_tot += pan_lnJ + mp.iv.mpf([-E_lnJ_real, E_lnJ_real])

        if float(mp.mpf(t_right_iv.b)) < 0.1:
            delta_panels = (delta_panels + mp.iv.mpf("0.562") * t_right_iv.b * rho_sup).b
        else:
            if rho_sup > rho_main_max: rho_main_max = rho_sup

        # Certify 0 < theta_0 < 0.65 and collect float64 bin enclosures for contraction proof!
        E_th_real = (4 * M_th2 / ((r2_iv ** (n - 1)) * (r2_iv - 1))).b
        E_dth_real = (16 * M_th2 * (n * n) / ((r2_iv ** n) * ((1 - 1 / r2_iv) ** 3))).b
        dth_du_iv = E_dth_real
        for k in range(1, n): dth_du_iv = (dth_du_iv + (k * k) * abs(d_th[k]).b).b
        dth_du_max = up_f(float(mp.mpf(dth_du_iv)))
        E_th_real_f = up_f(float(mp.mpf(E_th_real)))

        is_last_monotone = False
        if xa == 0.0:
            d_th_p = [mp.iv.mpf(0)] * (n - 1)
            for k in range(n - 2, -1, -1):
                nxt = d_th_p[k + 2] if (k + 2) < (n - 1) else mp.iv.mpf(0)
                d_th_p[k] = nxt + 2 * (k + 1) * d_th[k + 1]
            dth_max_hi = ((d_th_p[0] / 2).b + E_dth_real).b
            for k in range(1, n - 1): dth_max_hi = (dth_max_hi + abs(d_th_p[k]).b).b
            assert dth_max_hi < mp.iv.mpf("-1e-4"), "Last panel not strictly decreasing"
            is_last_monotone = True

        u_inc_lo = [-1.0] + [mp_iv_to_f64(u_iv[n - 1 - m])[0] for m in range(n)] + [1.0]
        u_inc_hi = [-1.0] + [mp_iv_to_f64(u_iv[n - 1 - m])[1] for m in range(n)] + [1.0]
        stride = max(1, n // 40)
        idxs = list(range(0, n + 1, stride))
        if idxs[-1] != n + 1: idxs.append(n + 1)
        old_dps_b = mp.iv.dps
        mp.iv.dps = 20
        try:
            for m_i in range(len(idxs) - 1):
                ia, ib = idxs[m_i], idxs[m_i + 1]
                ua_lo, ub_hi = u_inc_lo[ia], u_inc_hi[ib]
                ta_f = mp_iv_to_f64(t_left_iv if ia == 0 else t_nodes[n - ia])[0]
                tb_f = mp_iv_to_f64(t_right_iv if ib == n + 1 else t_nodes[n - ib])[1]
                j_lo = max(0, n - ib); j_hi = min(n - 1, n - 1 - max(0, ia - 1))
                t_vals_lo = min(mp_iv_to_f64(th_nodes[j])[0] for j in range(j_lo, j_hi + 1))
                t_vals_hi = max(mp_iv_to_f64(th_nodes[j])[1] for j in range(j_lo, j_hi + 1))
                pad = up_f(up_f(up_f(ub_hi - ua_lo) * dth_du_max) + E_th_real_f)
                if is_last_monotone:
                    thl = 0.0 if ib == n + 1 else max(0.0, mp_iv_to_f64(th_nodes[n - ib])[0])
                    thh = up_f(t_vals_hi + pad)
                else:
                    thl = dn_f(t_vals_lo - pad); thh = up_f(t_vals_hi + pad)
                    assert thl > 0.0
                assert thh < 0.65
                Ia_l = mp_iv_to_f64(I_cur if ia == 0 else I_nodes[n - ia])[0]
                Ib_h = mp_iv_to_f64(I_next if ib == n + 1 else I_nodes[n - ib])[1]
                c_I_min = min(c_I_min, dn_f(Ia_l / tb_f))
                s_lo, s_hi = mp_iv_to_f64(mp.iv.sin(mp.iv.mpf([max(0.0, thl), thh])))
                c_hi = min(1.0, mp_iv_to_f64(mp.iv.cos(mp.iv.mpf(max(0.0, thl))))[1])
                sin_max = max(sin_max, s_hi)
                bin_a.append(ta_f); bin_b.append(tb_f)
                bin_Ia_lo.append(Ia_l); bin_Ib_hi.append(Ib_h)
                bin_sin_lo.append(max(0.0, s_lo)); bin_sin_hi.append(s_hi); bin_cos_hi.append(c_hi)
        finally:
            mp.iv.dps = old_dps_b

        I_cur = I_next

    delta_total = (crest_info["delta_crest"] + delta_panels + (mp.iv.pi.b / 2) * rho_main_max).b
    int_lnI_iv = int_lnJ_tot + mp.iv.pi * (mp.iv.log(mp.iv.pi) - 1)
    return {
        "delta": delta_total,
        "delta_crest": crest_info["delta_crest"],
        "delta_panels": delta_panels,
        "rho_main_max": rho_main_max,
        "I_pi_iv": I_cur,
        "int_lnI_iv": int_lnI_iv,
        "c_I": c_I_min,
        "sin_max": sin_max,
        "th_crest_lo": crest_info["th_crest_lo"],
        "th_crest_hi": crest_info["th_crest_hi"],
        "bin_a": np.array(bin_a, dtype=np.float64),
        "bin_b": np.array(bin_b, dtype=np.float64),
        "bin_Ia_lo": np.array(bin_Ia_lo, dtype=np.float64),
        "bin_Ib_hi": np.array(bin_Ib_hi, dtype=np.float64),
        "bin_sin_lo": np.array(bin_sin_lo, dtype=np.float64),
        "bin_sin_hi": np.array(bin_sin_hi, dtype=np.float64),
        "bin_cos_hi": np.array(bin_cos_hi, dtype=np.float64),
    }

# ============================================================================
# 6. Direct Libm-Free Float64 Contraction Proof (Regimes 1 & 2)
# ============================================================================

def verify_contraction_direct(info):
    global PI_IV, HALF_PI_IV, TWO_PI_IV, SQRT2_IV, SQRT3_IV, SQRT3_HALF_IV, LN2_IV
    PI_IV = mp_iv_to_f64(mp.iv.pi)
    HALF_PI_IV = mp_iv_to_f64(mp.iv.pi / 2)
    TWO_PI_IV = mp_iv_to_f64(2 * mp.iv.pi)
    SQRT2_IV = mp_iv_to_f64(mp.iv.sqrt(2))
    SQRT3_IV = mp_iv_to_f64(mp.iv.sqrt(3))
    SQRT3_HALF_IV = mp_iv_to_f64(mp.iv.sqrt(3) / 2)
    LN2_IV = mp_iv_to_f64(mp.iv.log(2))

    c_I = info["c_I"]
    a_fine = info["bin_a"]; b_fine = info["bin_b"]

    def coarse_bounds(u_edges):
        Nu = len(u_edges) - 1
        I_lo = np.empty(Nu); I_hi = np.empty(Nu); w_lo = np.empty(Nu); w_hi = np.empty(Nu); c_hi = np.empty(Nu)
        for j in range(1, Nu):
            ua, ub = u_edges[j], u_edges[j + 1]
            mask = (b_fine > ua) & (a_fine < ub)
            assert np.any(mask)
            Il = float(np.min(info["bin_Ia_lo"][mask]))
            Ih = float(np.max(info["bin_Ib_hi"][mask]))
            sl = max(0.0, float(np.min(info["bin_sin_lo"][mask])))
            sh = float(np.max(info["bin_sin_hi"][mask]))
            ch = min(1.0, float(np.max(info["bin_cos_hi"][mask])))
            if ub > PI_IV[0]:
                Ih = max(Ih, mp_iv_to_f64(info["I_pi_iv"])[1])
                sl = 0.0; ch = 1.0
            I_lo[j], I_hi[j] = Il, Ih
            w_lo[j] = float(dn(sl / up(Ih * Ih)))
            w_hi[j] = float(up(sh / dn(Il * Il)))
            c_hi[j] = ch
        return I_lo, I_hi, w_lo, w_hi, c_hi

    # Regime 1: s in (0, 0.005], U = 0.12
    s0 = 0.005; U = 0.12
    s_c = iv_sin_arr((np.float64(info["th_crest_lo"]), np.float64(info["th_crest_hi"])))
    t_over_I_c = iv_div((1.0, 1.0), s_c)
    eps1 = float(iv_abs(iv_sub(t_over_I_c, (2.0, 2.0)))[1])
    w_t2_c = iv_div(s_c, iv_sqr(s_c))
    eps2 = float(iv_abs(iv_sub(w_t2_c, (2.0, 2.0)))[1])
    cos_max_U = mp_iv_to_f64(mp.iv.cos(mp.iv.mpf(max(0.0, info["th_crest_lo"]))))[1]

    mask_U = a_fine < U
    t_o_I_lo = dn(a_fine[mask_U] / info["bin_Ib_hi"][mask_U])
    t_o_I_hi = up(b_fine[mask_U] / info["bin_Ia_lo"][mask_U])
    eps1 = max(eps1, float(np.max(np.maximum(np.abs(dn(t_o_I_lo - 2.0)), np.abs(up(t_o_I_hi - 2.0))))))
    wt2_lo = dn(dn(a_fine[mask_U] * a_fine[mask_U]) * np.maximum(0.0, info["bin_sin_lo"][mask_U]) / up(info["bin_Ib_hi"][mask_U] * info["bin_Ib_hi"][mask_U]))
    wt2_hi = up(up(b_fine[mask_U] * b_fine[mask_U]) * info["bin_sin_hi"][mask_U] / dn(info["bin_Ia_lo"][mask_U] * info["bin_Ia_lo"][mask_U]))
    eps2 = max(eps2, float(np.max(np.maximum(np.abs(dn(wt2_lo - 2.0)), np.abs(up(wt2_hi - 2.0))))))
    cos_max_U = max(cos_max_U, float(np.max(info["bin_cos_hi"][mask_U])))

    ln_1ps2 = mp_iv_to_f64(mp.iv.log(1 + mp.iv.sqrt(2)))
    L_flat_hi = iv_div(iv_mul((4.0, 4.0), ln_1ps2), iv_mul(SQRT3_IV, PI_IV))[1]
    flat_part = iv_mul((L_flat_hi, L_flat_hi), iv_div((cos_max_U, cos_max_U), SQRT3_HALF_IV))[1]
    three_pi = iv_mul((3.0, 3.0), PI_IV)
    cos_over_3pi = iv_div((cos_max_U, cos_max_U), three_pi)[1]
    term_a = float(up(cos_over_3pi * up(0.68 * up(s0 * U))))
    pi2_half = iv_mul(iv_sqr(PI_IV), (0.5, 0.5))
    term_b = float(iv_mul((cos_over_3pi, cos_over_3pi), iv_mul((up(eps1 + eps2), up(eps1 + eps2)), pi2_half))[1])
    r_iv = iv_div((s0, s0), (U, U))
    r_fac = float(iv_div(r_iv, iv_sub((1.0, 1.0), iv_sqr(r_iv)))[1])
    c_I_iv = (c_I, c_I)
    c_coeff = float(iv_add((2.0, 2.0), iv_div((info["sin_max"], info["sin_max"]), iv_sqr(c_I_iv)))[1])
    term_c = float(up(cos_over_3pi * up(c_coeff * r_fac)))
    tail_r1 = float(iv_div(iv_mul((2.0, 2.0), (r_fac, r_fac)), iv_mul(three_pi, c_I_iv))[1])
    q_reg1 = float(up(up(up(flat_part + term_a) + up(term_b + term_c)) + tail_r1))

    # Regime 2: s in [s0, pi]
    u_edges = np.concatenate(([0.0], np.geomspace(1e-4, 0.85, 500, endpoint=False), np.linspace(0.85, PI_IV[1], 220)))
    u_edges[-1] = PI_IV[1]
    s_edges = np.concatenate((np.geomspace(s0, 0.85, 340, endpoint=False), np.linspace(0.85, PI_IV[1], 200)))
    s_edges[-1] = PI_IV[1]
    Nu = len(u_edges) - 1; Ns = len(s_edges) - 1
    I_lo, I_hi, w_lo, w_hi, c_hi = coarse_bounds(u_edges)

    def K_iv_pt(s_arr, t_arr):
        sp_arg = iv_mul((0.5, 0.5), iv_add((s_arr, s_arr), (t_arr, t_arr)))
        sm_arg = iv_mul((0.5, 0.5), iv_abs(iv_sub((s_arr, s_arr), (t_arr, t_arr))))
        at_pi = (t_arr >= PI_IV[0]) | (s_arr >= PI_IV[0])
        sp_s = (np.where(at_pi, 1.0, sp_arg[0]), np.where(at_pi, 1.0, np.minimum(sp_arg[1], PI_IV[0])))
        sm_s = (np.where(at_pi, 0.5, np.maximum(sm_arg[0], 1e-15)), np.where(at_pi, 0.5, np.maximum(sm_arg[1], 1e-15)))
        sin_p = iv_sin_arr(sp_s); sin_m = iv_sin_arr(sm_s)
        sin_p = (np.maximum(sin_p[0], 1e-300), np.maximum(sin_p[1], 1e-300))
        sin_m = (np.maximum(sin_m[0], 1e-300), np.maximum(sin_m[1], 1e-300))
        val = iv_log_arr(iv_div(sin_p, sin_m))
        return (np.where(at_pi, 0.0, np.maximum(0.0, val[0])), np.where(at_pi, 0.0, np.maximum(0.0, val[1])))

    def F_log_iv(s_arr, t_arr):
        p = iv_add((s_arr, s_arr), (t_arr, t_arr))
        diff = iv_sub((s_arr, s_arr), (t_arr, t_arr))
        m = iv_abs(diff)
        mz = m[0] <= 0.0
        ms = (np.where(mz, 1.0, m[0]), np.where(mz, 1.0, m[1]))
        t1 = iv_mul(p, iv_log_arr(p))
        t2r = iv_mul(diff, iv_log_arr(ms))
        return iv_add(t1, (np.where(mz, 0.0, t2r[0]), np.where(mz, 0.0, t2r[1])))

    a = u_edges[1:-1]; b = u_edges[2:]
    m_hi = up(0.5 * up(a + b)); m_lo = dn(0.5 * dn(a + b))
    du_iv = iv_sub((b, b), (a, a))
    du_iv = (du_iv[0].copy(), du_iv[1].copy())
    du_iv[0][-1] = dn(PI_IV[0] - a[-1])

    sa_all = s_edges[:-1][:, None]; sb_all = s_edges[1:][:, None]
    a_row = a[None, :]; b_row = b[None, :]; m_hi_row = m_hi[None, :]; m_lo_row = m_lo[None, :]
    du_lo = du_iv[0][None, :]; du_hi = du_iv[1][None, :]

    far_right = a_row > sb_all + 1e-12
    far_left = b_row < sa_all - 1e-12
    sa_r = np.where(far_right, sa_all, 0.1); sb_r = np.where(far_right, sb_all, 0.1)
    a_r = np.where(far_right, a_row, 1.0); b_r = np.where(far_right, b_row, 1.1); m_r = np.where(far_right, m_hi_row, 1.05)
    sa_l = np.where(far_left, sa_all, 1.0); sb_l = np.where(far_left, sb_all, 1.0)
    a_l = np.where(far_left, a_row, 0.1); b_l = np.where(far_left, b_row, 0.2); m_l = np.where(far_left, m_lo_row, 0.15)

    Q_lo_r = dn(du_lo * K_iv_pt(sa_r, m_r)[0])
    Q_hi_r = np.minimum(up(0.5 * up(du_hi * up(K_iv_pt(sb_r, a_r)[1] + K_iv_pt(sb_r, b_r)[1]))),
                        iv_sub(F_log_iv(sb_r, b_r), F_log_iv(sb_r, a_r))[1])
    Q_lo_l = dn(du_lo * K_iv_pt(sb_l, m_l)[0])
    Q_hi_l = np.minimum(up(0.5 * up(du_hi * up(K_iv_pt(sa_l, a_l)[1] + K_iv_pt(sa_l, b_l)[1]))),
                        iv_sub(F_log_iv(sa_l, b_l), F_log_iv(sa_l, a_l))[1])

    S_cap_hi = np.maximum(np.minimum(up(sb_all + b_row), up(TWO_PI_IV[1] - dn(sa_all + a_row))), 1e-15)
    Q_hi_d = up(du_hi * up(iv_log_arr((S_cap_hi, S_cap_hi))[1] + up(1.0 - iv_log_arr(iv_mul((0.5, 0.5), (du_lo, du_hi)))[0])))
    sp1 = iv_mul((0.5, 0.5), iv_add((sa_all, sa_all), (a_row, a_row)))
    sp2 = iv_mul((0.5, 0.5), iv_add((sb_all, sb_all), (b_row, b_row)))
    ok_d = (sb_all + b_row) < dn(TWO_PI_IV[0] - 1e-6)
    sin_min_lo = np.minimum(iv_sin_arr((np.where(ok_d, sp1[0], 0.5), np.where(ok_d, sp1[1], 0.5)))[0],
                            iv_sin_arr((np.where(ok_d, sp2[0], 0.5), np.where(ok_d, sp2[1], 0.5)))[0])
    D_max_hi = np.maximum(np.maximum(up(sb_all - a_row), up(b_row - sa_all)), 1e-15)
    ratio_lo = dn(dn(2.0 * sin_min_lo) / D_max_hi)
    ratio_s = np.where(ok_d & (ratio_lo > 1.0), ratio_lo, 1.0)
    Q_lo_d = np.where(ok_d & (ratio_lo > 1.0), dn(du_lo * iv_log_arr((ratio_s, ratio_s))[0]), 0.0)

    Q_lo = np.maximum(0.0, np.where(far_right, Q_lo_r, np.where(far_left, Q_lo_l, Q_lo_d)))
    Q_hi = np.where(far_right, Q_hi_r, np.where(far_left, Q_hi_l, Q_hi_d))

    prod_lo = dn(Q_lo * w_lo[1:][None, :]); prod_hi = up(Q_hi * w_hi[1:][None, :])
    R_lo = np.zeros((Ns, Nu)); R_hi = np.zeros((Ns, Nu))
    acc_l = np.zeros(Ns); acc_h = np.zeros(Ns)
    for k in range(Nu - 2, -1, -1):
        acc_l = dn(acc_l + prod_lo[:, k]); acc_h = up(acc_h + prod_hi[:, k])
        R_lo[:, k] = acc_l; R_hi[:, k] = acc_h

    tri_bound = up(c_hi[1:][None, :] * up(up(Q_hi / I_lo[1:][None, :]) + up(du_hi * R_hi[:, :-1])))
    M_lo_r = dn(dn(K_iv_pt(sa_r, b_r)[0] / I_hi[1:][None, :]) - R_hi[:, :-1])
    M_hi_r = up(up(K_iv_pt(sb_r, a_r)[1] / I_lo[1:][None, :]) - R_lo[:, 1:])
    iv_r = up(du_hi * up(c_hi[1:][None, :] * np.maximum(np.abs(M_lo_r), np.abs(M_hi_r))))
    M_lo_l = dn(dn(K_iv_pt(sb_l, a_l)[0] / I_hi[1:][None, :]) - R_hi[:, :-1])
    M_hi_l = up(up(K_iv_pt(sa_l, b_l)[1] / I_lo[1:][None, :]) - R_lo[:, 1:])
    iv_l = up(du_hi * up(c_hi[1:][None, :] * np.maximum(np.abs(M_lo_l), np.abs(M_hi_l))))
    bin_bound = np.where(far_right, np.minimum(tri_bound, iv_r), np.where(far_left, np.minimum(tri_bound, iv_l), tri_bound))

    sum_bins = np.zeros(Ns)
    for k in range(Nu - 1): sum_bins = up(sum_bins + bin_bound[:, k])
    u1 = u_edges[1]; sa_1d = s_edges[:-1]
    u1_o_sa = up(u1 / sa_1d)
    k_o_u = up(2.0 / dn(sa_1d * dn(1.0 - up(u1_o_sa * u1_o_sa))))
    bin0 = up(u1 * up(up(up(k_o_u / c_I) + R_hi[:, 0]) + up(up(info["sin_max"] / dn(c_I * c_I)) * k_o_u)))
    q_reg2 = float(np.max(up(up(sum_bins + bin0) / three_pi[0])))
    return max(q_reg1, q_reg2), q_reg1, q_reg2

# ============================================================================
# 7. Main Certification Pipeline
# ============================================================================

def main():
    ctx = load_certificate()
    t_min_iv = 4 * mp.iv.atan2(mp.iv.exp(-mp.iv.mpf(X_MAX)), 1)
    crest = verify_crest_cap(t_min_iv, ctx)
    info = verify_main_panels(crest, ctx)
    q_0, q1, q2 = verify_contraction_direct(info)

    delta = info["delta"]
    assert q_0 < 0.95, f"q_0 too large: {q_0}"
    r_f = max(1e-12, float(mp.mpf((2 * delta / (1 - q_0)).b)))
    c_I = info["c_I"]
    assert r_f < dn_f(0.5 * c_I) and up_f(0.65 + r_f) < 0.66
    c_Imr = dn_f(c_I - r_f)
    C1 = up_f(1.0 / dn_f(c_I * c_Imr))
    C2 = up_f(up_f(1.0 / dn_f(c_Imr * c_Imr)) + up_f(up_f(info["sin_max"] / dn_f(c_I * c_Imr)) * up_f(up_f(1.0 / c_Imr) + up_f(1.0 / c_I))))
    cos066_lo = mp_iv_to_f64(mp.iv.cos(mp.iv.mpf("0.66")))[0]
    C_pert = up_f(up_f((PI_IV[1] / 6.0) * up_f(C1 + C2)) + up_f(q_0 / cos066_lo))
    q_ball = up_f(q_0 + up_f(C_pert * r_f))
    assert q_ball < 1.0, f"Ball contraction failed: {q_ball}"

    r_star = (delta / mp.iv.mpf(dn_f(1.0 - q_ball))).b
    assert r_star <= mp.iv.mpf(r_f)

    # Propagate ||theta* - theta_0||_inf <= r_star into Formula B for s_ext in mpmath.iv!
    r_pi = (r_star * mp.iv.pi.b).b
    I_pi_star = info["I_pi_iv"] + mp.iv.mpf([-r_pi, r_pi])
    rel_r = (r_star / mp.iv.mpf(c_I)).b
    ln_rat = mp.iv.mpf([mp.iv.log(1 - rel_r).a, mp.iv.log(1 + rel_r).b])
    exp_arg = info["int_lnI_iv"] / (3 * mp.iv.pi) + ln_rat / 3
    s_ext = (mp.iv.mpf(3) / (4 * mp.iv.pi)) * (I_pi_star ** (mp.iv.mpf(2) / 3)) * mp.iv.exp(exp_arg)

    # Exact outward-rounded D_OUT-digit decimal enclosure!
    scale = 10 ** D_OUT
    scaled = s_ext * scale
    lo_int = int(mp.floor(mp.mpf(scaled.a)))
    while mp.iv.mpf(lo_int) > scaled.a:
        lo_int -= 1
    hi_int = int(mp.ceil(mp.mpf(scaled.b)))
    while mp.iv.mpf(hi_int) < scaled.b:
        hi_int += 1
    assert mp.iv.mpf(lo_int) / scale <= s_ext.a and s_ext.b <= mp.iv.mpf(hi_int) / scale
    lo_str = f"{lo_int // scale}.{lo_int % scale:0{D_OUT}d}"
    hi_str = f"{hi_int // scale}.{hi_int % scale:0{D_OUT}d}"
    width = float(mp.mpf(hi_int - lo_int) / mp.mpf(scale))

    print(f"Residual delta  <= {float(mp.mpf(delta)):.4e} (crest={float(mp.mpf(info['delta_crest'])):.3e}, small={float(mp.mpf(info['delta_panels'])):.3e}, main={float(mp.mpf(info['rho_main_max'])):.3e})")
    print(f"Contraction q_0 <= {q_0:.6f} (Reg1={q1:.6f}, Reg2={q2:.6f}), q_ball <= {q_ball:.6f}, r_star <= {float(mp.mpf(r_star)):.4e}")
    print(f"Certified width  = {width:.4e}")
    print(json.dumps({"interval": [lo_str, hi_str]}))

if __name__ == "__main__":
    main()
