#!/usr/bin/env python3
"""
Self-contained certified computation for:
  certified-enclosure-of-the-staggered-magnetization-of-the-sp-p-0048
  (2D square-lattice spin-1/2 Heisenberg antiferromagnet staggered magnetization enclosure)

Proves rigorously (uniformly over all large even L x L tori):
  0 <= liminf_{L->inf} mu_L <= limsup_{L->inf} mu_L <= b

Three completely self-contained stages verified in exact Fraction & Higham/Weyl arithmetic:
  Stage 1: Certified thermodynamic-limit energy upper bound e_0 <= e0_UB using a 1-column
           spin-flip repeated-bulk W=6, chi=64 real MPS tiled over L_x=1500 columns
           (9000 sites/tile) + exact rational Cayley SO(4, Q) Givens 2-qubit seam gates,
           with exact Higham spectral/trace-norm GEMM bounds and an exact 8-qubit Fraction
           statevector self-test.
  Stage 2: Certified thermodynamic-limit staggered-field energy lower bound
           e_LB(h) <= liminf (1/L^2) lambda_min(H_L - h M_L) at h = 9/20 via a 4x4 (N=16)
           U(1) staggered-field zero-sum cluster dual: exact Fraction infinite-lattice
           Z^2 x D4 zero-sum orbit audit, exact D4 invariance audit, and a posteriori
           Cholesky residual Weyl certification across ALL 9 Sz sectors n_up=0..8
           (certifying all 2^16 = 65,536 states by exact rx * spinflip equivalence).
  Stage 3: Exact rational Staggered-Field Legendre Upper Bound Theorem:
             mu_bar <= (1/3) * ((e0_UB - e_LB(h)) / h)^2.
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
import lzma
import math
from fractions import Fraction
from itertools import combinations
import numpy as np

# IEEE-754 binary64 constants
U_EPS = 2.0 ** -53
ETA_SUB = 2.0 ** -1074
F0, F1, FH = Fraction(0), Fraction(1), Fraction(1, 2)

# ==================== Stage 1 Data: 1-Col Spin-Flip W=6 chi=64 MPS & Cayley Gate ====================
W_STRIP = 6
CHI = 64
SCALE_BITS = 11
N_PAIRS = 750       # L_x = 2 * N_PAIRS = 1500 columns -> 9000 sites per tile
GIVENS_T_NUM = 905
GIVENS_T_DEN = 10000

MPS_BLOB = """
{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;edaA<Xr#|J^ULI&;WdaI=raN2(>-1b(0Km55}4hw;@Z<YyELDpPct|6c-CZrag~x39PUZHx$F#^szoX
u*~TSbZy4E{KQzs_P--<l8La2QpyzBQP~hlNA+ax`Hpw^2+}&SKKEqJAXLK=zv-gl;@EWAx8MJQ#e1yR&5S-E4~(DIU8sE2YER&M2{C??wMdBG
FblN7@+0B_R|4&$s*wH?dU<63<u#h;1){4&i+n1>i(np#gX<Do;qewo&uzEY(rD5|)k-n^&v+JCYlxM%3Drum*?{dY?}hZ#3-N__;d<E_cfW@5
&LP~LDR6kkBm8Hv7wa)qVJG^{NYrfVMDkyJ?Pa!(l?QcCqN8YJ|2<-ZFlVv$%Fi|baGQGcM4pJwLpihxS%!5L3rK3W>7hb1IxDSFfmA65qdn>Z
{trUsS=gXYn+<ZxHCJVjUBJdmK}KY1ff3&M!g;*i8vCyb7Wtgb3$IcOc~Y0%+GZ1`t+$Go7Y<mLM|!Xunn#E^k=SjT+R~7G1Y0JlfRoXSpuEYx
CFt5i=y}hxG(l@MK>o&o4R#Ya|AQL2QykZ^C>Wt|6e9FX*YA6gw-nI_mJdv`W-3~=ftZrwqyd+UO-kyTL$+1vA`zWk4}t#~;4~i6q7J_h2ql(Z
LC0s44D@vR9)W9fhJpqkHIaTndGI05#ziqQAo+8U&h3q5Voal>p@HuFi12#Cz9$rhE}42<q#54>MP5JCeH17$`SMcL{TBff6mwG=T3yHolDnsn
#sLA>t|+=pOTd9N0iJ78PG!&Nlf%xiYPWi7t=6R&IU5?}Wd0K#EFk}yR*KG{GWjq<Q<T))s6AfI#UaMnKcxJqAJ4|)XNrF<;?6-2s#DkTn$e{d
h#ywO(ME1aK!;;3P=zrAQA?9CR^h<d9=h71sYK6Rn-s(wY+w=8H%zH4du;sAO7;JPRnn-i9D|Myt!twn5w#oJ&n~|)C3svR7Srkm1pSv?m`^gc
dl)y@`b5O2@EhoOg>2dp%Wx7#O-DK4YNLRgSmMmqsX?8Fb_vXOH*i-dF1)oVzNBRA9-^hItv^9uX}dm@3(;t(4Nuf%)yBQbNALQfA&_$3iBm>&
knwE*HXlsx+c$90DnD>$pWY|~<n4sM>@*a#KG~b4EDE8)vQW36V{{b~CFC|=VncxEmpD+6?5lLJM<(w6byvD(1`+eI35>*h<b97~>C36P19vTb
T}2vkT<QS-QYiYg7npQLD1T{IBuw80Q2gD8-*yU3(S#dMV8?I?B0|58!Bf;n?!?wj5#+^7zf$Lf|K5EbFw1<h<BP}1iDs%w)Tsa;e~wu#d_xsR
(N6Jsg5gIjZLC6>pfIcD3~{a?ua0G8ipq(W=9QDZpFh-1>!H+<6M?P6gRak$pqbTLq6#x!KM5^9j&5S86DbtDq(pwbUV%-oWDvTO$5$rfe{e91
iG(JdA{O@9m_kB&<RY0IL={UFI*E59rA|Y5R!eAwqIN<}t!(q0<6_L}h7z0HF*>*RqvhV^utfzL=)GvH7L%vTb4jkiujd?dvnkD2s0aW-0bP)T
y9^B~Z(gKkz1MTAIF?A$zi~#5_hF09cfUHBK(z`CH9L)!xxQhL<r%amH+Pe~u3V8sHz{1j9iRkZI)MQ*%}A0{@4RXTR~P?ZoxT?!s8p}(r)io~
Ix09=j4tNT``Pcmv+!OC4GZ=ESkNu_97Dj_#4K^#T@9(;Qv}H=?FB%DWsd0=Pm#OOBK`h8(b$=1rW!hwlV<wpYs=RAFfhy^mq8A=%xIzZw8<lb
fuGc*Zu4tvt<`ra=r#q7zh*?^5=HIHz5ide!p-o^ii<YK9I2CIE9|F$Paul-d^mT!iqt#y%gO=f;{<@!$1k?~Wh6gvk=21MOn6(0Nu~a`$s?Aw
s@mC(H-jl{D$b36;Mg%FOV39%5s>`=6a4nu3;b%glc|X%B%6~|k$46m@=m&lop^+9!?56K^+KgK#QLac-~qe!W1_W!i?1BM+J-^)xMwJVs-Km}
;g53O#xRP{=E?P#9<76Of*f%_CR!b`>`Ll@-102(Af_9tnpRd?11(7SC-{oSi1h!t!_SvEZ>kwq6Ge521ChCtPWHX`8^;U<f#3*#YtS-!W>Lvb
kO`zAneHKxEeQuX9L5#JN0cRaD>l5{+U&pztE8lQN?B>S_oFG{_@2TV_GvDAu>##KY23oy$D7Zzz+o;_S?iJNsx6IdpeaIe04OM&a)H3d6!9Y)
ZXB4>rpCz2HnQA+(Te^Cz5q+5rCaOCOf(CLG=KNo&j8=~Ld@^$##@;oY(lFse_3tnIYXQjgU6G{63<62lpJGlFlkhM7K!5s$<t;cgE`F%$Bb&k
secf5BK&X<S~hd=3!50%CPGf+`cO$Exl|%-rInJNvhe=E=S^%db<tQ`dw-ldJ9%!8gP#dRcbSu<$K(c*&dXqiQVfOhNRk~}_a@DmLt&nxcSPK*
-Q08ds`@hZ7QCaiE+Hjf_@*J+ta7OmXHl46vP_R4wPis(W6Ood*9^OGuFk$y>!k8<AplYZs?@(v?lV>PdH6{u4%_6~_wf-%;(j)u0JdPZ$593$
^#>>j@leoSvZ9qmIbiKie6%%_E!kqdJps*&x;u0TE**|LC8uX#>(9_<DhAY^KY2qoH}0@j8(E|)4NO{onR6I3?DpWBHpgohoVb~*@k<>@^V*W4
{BLWnzPfd1lR0Rb^C)7EyBl1q%Eqd9f%D$sz$dpcDVwg7C-kwt<GGrB0Zq`O!UKqz%N<Ql2lKY=WjTE6{?N%2nvyC!nJ3*1mo#OS_Gj5j6`hx0
LAET4pI8m|jM8R#`|Ph%s}$GJ%K~fAjk)=ak~O-caU?A>?LHl5biVujm5Q2{LMsXb5J1fV?!3dO(Q3fcdk)Y-<W04Ltsi08YpO@gMx3&<u7TCy
n8pV)_wt|+Z~X8Ad@{T8i_TUvev|lNya!oxO?ec9t-88+XYScj*^!^U9a8nQA(1*PxQVd7({e?Zl^Ov42eFPYSwq~S3o|pir>qAmcI9?kEL3UW
2ioz<k^z|s5r}+4;4bnl6ij@13=m)kdAB=TXb&u1#tqBDTk$AzX^y<g@=4+sG2t8d8xEju#hSwZGk||}M=gl&JH$8u_C9PanYp4JHAq4>KJj#4
QRdoahooyX1eIBMd(a9BWo@xvnlk3`W{IEO86y~GT`sk``JyEd6!X3g_z8a9G3kiDl=4j0so(QC8WyOK<|(c8Ua#~lR#hvL!9McI)O{PnkMAe8
G58et8i3{UaM0Unx=kRz-VXp`@8BR6dqH{Ui_7RdFD~}tGM+F-Gl>oZE$1*CUMMx^uDs?U&)b;JcRV#*xT<B<V(~L~&XXWn9_}E^{H2}wpEPD#
<YsWOr2l?Akk@>=C`46;^L5TT_n@&3usXTJKy2n~RfOU{wwLVQBqa&C@`Z<yj>8cj&MqfE6f#@mxdY&smEE1U9ewj9l*_8|^RgGFLF%TbQaq86
vFUS>4>Jj746YO5KLN#D;G;Z{>HO54KS|u+SM@`;ie;i%^soFe)yDAb9K$;ks~R=(V|3wc(NtErUg)B6&Uuy8V35U^HA$0F!>Ch8*p$Yxl}2x)
5DZHGqZ$9h4~mTlavEC%v38VX*ipXPy#T+M^u;t?{^NYSo(^du6rQ(rZ7(w}+}E-M2U%EL^HcBs{m#20H4kk6q>!b2C4(kQg~Tc=Mhs$G*mKc8
Rax!6T^VZ>U0kC#wi?4DpK!REnxU?=DkW(DPsry7sS^pEc1P6q4%&DEolwsBKC9AbpLfPu_wYDgYi4cj1c?pj290EoD$e>!`S4S(73TVirg*&*
^LbuH{G_svavs+z=T*?M6nQ4S!)PG-y5P@Bnxjhoy6G1N{RW~Dzu!?tby%0M<NbtiOe(2Rh6vcB8YqNN?$*ogePTu>Ka`X1AW2y59|treEbo8O
*D^5^Xi^)M?*D=vxTG7<u0Y+E6;+!lKq>!XmE4Wp)f({N6odB)wG+UKzFU*){8)ttW|rDk@pvK%j$HjNX1rSVR*=U3vXDAx_<nKg`xvzXXw?HQ
q`9ub4b9+BcrE#KP;WN#>Cg2MlQ>%Kv;U!0L!}3-u(N}zoA1%P=i$Z;!>d|%9BK?f`97IV9cyGq2}SL<96G>gzu-_5+RHq*V`o0V>WQ(%@nKTE
Mk|H@8)thV?L7fyB_#cXF`Uxsyd#?W+xLZ2IpecClP6H`Yk6%sA2BFMiXFbnJHUs{{p2M|MvM~H24&IU#-28+l20mp;`YzZo;5v0LubH>*XZgo
t>ujT{i3hTzN+TG27Ke+We!D?!DZ$e<Cn{D?}8==ig|s(Fcq=h?e0}v4As3<^ih9+KD%r(6_4u7NA=BXs7?g+qy4;gFmA)kDwWZNP<E?GA=C<m
8BQ`rdi<Ms#iMpw!{WR3ICeZ^?cgTmawnKvddEug+L~^OGEA!Q&L=!CJg>gerVVTBZm;tu@PrOqH#)UNWP~}#)N$3@|FRb7GC;S=e#;R>3kQXO
_6m74Xc!@|adpu-%#?nP>?8$71w5X^ea5Z;0D$PE^cm%13UpWa>M|u7$6*fHnuS49D`Rhh(Cw?vk@wD`0l5(oR6;rv{YVjIPD%ewLbOo-hTX9;
;;21WK=5HbkZ#-PJ<Ef+V=#pr-E*~ju}r_)#{&-&LqqCr2YjCw%C1^#WP12lh@!o*0*Xd7Uuw_c)p0e6pf|Ny^Lzj~f1W2bGWy<_9Cw-T0n-|v
I+wdGW>&9;(5~{wH^NmOh+{d=oD{K12C^J{Sfc@T`~koY`p2)=gPWX#YP)$%J5;sjDaqyT35h^&Gs|tsNFp4(!n26A3bE(aJ@7%ofx#|V>&}U5
E&(I;v0*;|?>J0K8pE)PYofv1T~a;&007<6Z1Hw1x~fnc&ZN_h@32-Fx8ESn4e0JFCAWt)hv+$4s`BUI$=wNVIYDsf^^M!{XA*T)s1pek>e@7#
)TX48a6JxB9@sH09?p>k-n1c&zA1dI(JaI&HhZ8st01UqUU_@r3N9Hf_7^(-gMmY7Ni`NBDsMpXTJ|wZ^g#Nq5woZ!r1YHvIwn<+7hLGC0A}dY
>zHT;p5J@(%kpvF1bx#ooX|1%USrA9WcLiN_ymho`WHjpRPKTTbbt!2ei`??gGbd;QW`TD%BOHyuzr`vY#~(OFo_8^++tocRUtjAi=Ub`+F~9D
L9aRg+4fxfVXV<8VJ&^|e+OU){Z^{BQ0g6^qIaiI3qXt!X6$UqsNdtRustQrH33&fHVGjq4G`#a-u-2Z7>|2+(qjc2=yVqe&U^|{AQK_VvmO=5
rVgfUh2yw2G@|xEdzxO?gdT$?#+DXI43Zcgl^11oAKSI%cywW(GEL~gC|zKEBMd&>P0O)!D7K9{jM|8ue*#wJeP)0;EuSdCP0PDsLfMa^TDkux
KY}4-gp-N)E~{>RNkMzTnOkO(F!@NJuO)qh!JnsurEx||3Kp1qSKY_q@gWFJ%yFs_W(-CI4HVo_-ffZcto5zqCLRx}J5zbQQ3XQC-7d?<7l}*8
IGW}{aH`y9NCAGr2}iuvWyS{$ZJ#TFf`t#(GYdm{I<G<I>0RwdPm%wI-&)*c!xGlQ#ph>?0H<2L?h|)SEUi|B#x-^mlC7sV0Y`u)B7aL*VbWD~
2h?wbF%U#wgq3nzqpnJ3pfaGYG@jK%Ut4xq7a0+M4~kr@F8$73E9UP<XJ(Zhm&e>oq&5L`zp+V}cwF<p5Uu)3T>UXPZ83eXqCXMa0*N&!%^kFH
0U9dmvc)J*)qf`E5VZW$I%i7lN{u&c#%t3rz%HTI*%StkJl%T3n2IH3Vyt=Ylm@p3`9thCM~edCuEy3?>i5WdI!;oDQ|o3NazgZaQUZfQG3VLa
zE<YKs81{HH&;LPriT5u<J-?p3(fcEK?pm9tE1^_*{)&Kgo0A+6#)mo#oti+{j4EdXuutSfiVZ*U51cpj+<iSs_!QP`n5*=8N~Sra&R@nN{DLb
-@_I8hr;Vp`x_L}<~cambde;>veBFq>IrL(D!Ty%pY6BDwfE3g`{y|4)yS5VPpZ=}i12bSy8&~VsR&iv8X8aI>3Lmq27uD(qJNUn!n(^RP7ib1
BzEBNrO)q=tqwx!VE0<GLm<WgN2`8B<`?HfmQQFaVp<@FZSu;Ds+Ut;xyCiUE{iAg-xVC1(f{13JdNpOUud)MrSzKpm!=-qJ%B;psB!IKFDj`<
l_+nZ%KA*H<%oyo{$)9zIuW{c)W*m0D9@O13#NA&Ry{j{rEdB3;L4Dnu?fpx9ctNfa({vg*SM?b&M|UNr^TN=`zk{N*jHA|zW#yOoM#h-WAr&2
*}oq5wDNYNy<v}cuYK*n)w0=H*n;+^$=16G@K{a13bRh99~v%>c6Y(8G%4V<zHm+wJk;^|Y;T4KlRJsS@zk|8s`fzit++Zk1RV^n;-$4n<P-r0
@%o+tLNpPtm~Ubzw%rMw;&k^?Zn$rWPh?HD!*=6?@H0qig5*7vz^&1iCG*c@VakH_7WPz?qx&nurWYHrFuT`M7uT}Vb#agigbnApB-a;E;5Ptb
X)X)x5`o#r#YBCh6hM^sZaK9fFHzp|&5~<^i|iM=A@iw5N5@y1AafHJ5)XmCdt}a+rFWsu8>u#s!zQnB73KwlHuyW>xjgbO_|75VBHMmajU7k#
^6-{)-XhI>di&5jjoR`=HQHY$A710Y6ax+LC6kFj{>TSaj?d78=V1|~8W?sKc!2Dq^yXBu-8spE-EG$k)w`yR^ACbUE1F=K!&Y{CX6?wz5&M#g
b&O!8&xJ(KY?xLFV+>CfCv?AGzK}^ps5BHD*|1%H0tkDbvE|gZ>6U2D5^^gLx%(u)MK?Q3_TfuI-1&1e{}&85VwN0S`L5Er5v_CW|NX1t63-uA
Hxn_98JmYi5zi;<o=2K)v?=BMme2a99o(xWOEMw4o?yshgS^6vknm*e(~;(Y+f7JL>TLJ)nB57yr@$DOqg_qu>GC2Uy#9GJ1C2KiLY0_*$z{t4
7YUa#%M09LL%wqC{KVBT;Br0E;-4|F3rLZiKIzzQRc+RtDp@8*xHI%k*mT4=8P~*|(cL++{4Llkd_ETAt3S?S`qqM*XAjZ}aglviX5^kNcGPfR
-f`eO#f+!ekyA6L>1d#Xgp*6DLybet*i*1r0Zf9Q%up?kyp$u`PmzyO_Ec7&Omk3aA>qc!xKZu$J+c@!{@N6O8l_and5y^yU!1w_Ve!TEDe~6_
00_Se{u9Mo?3#m=hVsv4ooXV|(eps&`+SVK(8FmQU5oA;+((Kta5fc$MuwyUu)Vh`P?s~l(HpU<lYHN^ANLQgekHx;(KT5k0DfGU6rBTqC;OYO
Vx%&;5SU!g%qiqZ)d~&&^Kwr8p5c-%mcEiKf4utL#(el*Vc>%@sw5vWQwgtriMSalJ9d=Vq*eB3`3>k@AV|6?dt1;H*v|-Be^_B|4!OfGGG~<z
77C=v7?j8^`UL1CMHQlF0JN{Qgal>0z&c86#Z4?`C#@vESPd}&ZsCG)Ie*qvS(OBWVJ!q%1}OF$RX9q1^!;~1+=|LuZSo<Ab-;iIpC*>tRZsS3
G{Q8G%gbm#y<=~ON!CQaLWEps1k`)7QsQm`;anbpP^f2H*o6Z6)GyIe4h=Z2qp12Pe|W7)gdvXUV>cG)IXFD~o8CNz=J4^13L`p|z9y0@T#T*f
CJO~{QI+!(yDYPQgG+1gU;WJv((-FWkZ4+b3*9cnCTm6zLCKm`216%nCrPA?C_p0>B!1@scX~<`B7oueVH2JVL)N?QI7k0zIGIu}2!Y_Znb2>Q
BL+!>c^E+9I+Rx)_zz?M37BgDFe=4z#M?p4x?H4OY(v7TQ#_`tP*XJS4%&zJY7O`NI#ib#o`f;fg@7KT)s?-=(UO0OZguAW@rimVUO&K>?-f;J
)Rme1p|hSddLuFA-L<XG`uU{uzcg04fZT8x>pTUD?3f7ZZHd7zDe+#4OFyOl9@d@<tT7WkqR)l5RVq%2qLQjC#Xu1Mz~AXV{Ah=VzR}EnTV-S5
RH}&q%(-e!5j8>3pcQ#@>o#b<%0>gHUx~@_-!AJFWa#u4XJnp(O>YrmjK?0>4ycD&bPg5Btl56@i$7%8E5G?vkG&m*lu(`RwSdM439Zc$jk33F
Lc))q^TQC+YIODKP?P-WmX}-<^EBy_V-k^zNkWJvD&I-cy*n064#YpgPvsL$il;*r-(Eu*luZD?w5P(&vlr-B=Db1(KLp`h?e==RsKw2SFIWIC
^oTeT14&mcEeKrnRrR0kE#yN7Q8bZL<^2JktixZ|HII>(S{WV!5vCG_fUUViFI8a6?s8UGo+y`!>`Qw{v<RHg56O-Sx~uFM5N&mc%@|;G*L>GN
ubGj8Cr9md4Y7O_PO>T|PmSXdfdgvfpNnL?FJH)wiLHakfccB-uvJ*utfax+5%f0qZ012><Oku)jdFN@HjF!w)(Ogx!Qe>YSitrG9s0p+SnoNT
n33HcB|if56;NT}Qo0m-@W=>*Ur^+<|I7LcrBvf__vExW$^Yl^Jq3~LJhCjfqt4f0TqKTJAEk4+Gu}A4@XH=^l3SVrgCLehZM2aUR^4$%8ki$$
7|qHYwK+hZfOikWq1(HTwgSFDA@#sU4*W@LB+NtX8m~<=00d<2e)1=R^7)maxKV^C+<3^z)=%YIuoFXuDW5f@!>)H5Zv><oW}6FQKt8l({5dNH
+$vDMUGS7LQIQ``;+9U%@+mVtUL?B#Q2@S4PX!?Yaz4~WmXT4Z%rw}jfK<gMG8^5ui%U(UlgQh`E`wK&#Xst=fH_>gugDm7MIiuIQhVu&x{G4T
wV3b%5GEu@SIF}lxL4tKl30aAupkJ3)|Q|gxl5RJw1z}<?Xld_{4xDUiF#Z8#cLHHBM6P+!(W<*Ii`a3hc~CI-4z0t1d0}982h&k(87|Ux$#9+
N?#q8N5vZdCj?qgI+(8A=p|Dg_42no(B?6r#^9oG-dQU9uMTqD+|iDe^biguHg^tRFc@a36e7#^{ZCe@!krEdS|1c$xmkkRPjeOdkg$szwbpcS
&}?HdEf`m;wG+w!UJKk`9)e9H-$!UFhXotb72i#FU=vrEKzO=@Ve4^ZBx)y46uIgfj6@RK6$T^{OYHQDH~Fh?3Z0t*MfNilp;#E3<SeeiZ&ta5
Ct29Lab(ZKe?#qmy=~Ryc(Xw&@1`&A+#wa7%4ko)J69KL9rRjV0k*>aV{TsAL%fACLJ6y;%yH2c@-8*(uB?wQOK$}GK?I)6w2w;2K$X~Ey;i}9
zcEc|n`q~OD+#YC7ly~0<e<T!d!CR*SXy0!HkqS=EY0X@9bVPWE3+McUa_>}>pslU<xXV05-n0uu~XALpRw~|;iNAAh@>qJnwDfrXZ4m-VXOzB
O07R)1q^gXZNe-0-3DA`vQ`l^laxetKTlNnUE!U@agy_xu0wZ(Bf08URY+=}5flf!3hkZQ9Dy<eu)J)}4aO42t1#ds<7H_W=-jW5Eenaeb`z04
X=RU_b+B{JQ=>&*WK$CO-^k=iT}?yRED4qulHPKdn|skFY$XRhg*j)#w#yGcSqrnu<DwUVVeg+Z>q;Rmq2j_Tk1bqZ6Hu5{u*BHHNoKyT!4Zl5
ioj=a!46b-)Pa>L3X3G4VBLs9&700A3qN1fV>$5cq7j#=Jit&Y^tm|$0@WI#n9TqzBXwKP%NV>}Uj>)3R6*cvdCoI42B-EG_Pgy%X@i8L9u=SG
;s_ig)Taq3^E5$sN!~@Xd88haZbZ<D7pXdQM<pt*wQ?ld<-`LMKV`%pm4yQ#bb?{RS+%anlXkM1eE;8ft%Jw_DWI@f|076Wr3P;_h(Y?m(&Ev-
m3CI7rtQ>lhSuyw#$bkpdl;`r)wmIp>DdNtb36qiM;S09wE2~pNyvud$O7iI?7YraCQT+gzQ&=xFbtA8+O2*B_Hc^;z;I~NbTM)61#g>c&C~$q
+2ua^;IXd43+yj_|HyXpM`5o=`>6-`)DpKZJH@TdkiqaU%JA+sc%kG?-Mk?~pKH*N@|3Sb1xmv~41d!UK)to^VDSGBEK1XT&7oD%8~BRYb)U*S
u~@0JE+WwM@q%N2lH%%)O>)dZoYG{`-rHFhlLZ-hbo|$5;Bx$qQ)x%fz9EytLG_aUHvSlBlHI@kz<W_YI7iG6(y=?~9F`5c0*3Ltp0NCB)o7kC
2sHmS1%W}^Cz_2BmApBTypm~^o7q;xC=H<iJcO%BE%G-V_YgX3FxSZNnB8%z;+k*zO%5X<RYHX7DF3QkFqMLi|1glp)4^k3#vIJENJ`4*)U<Q6
J#8sHHXc$6@DDu`tZzTMP?>XeHA&hX-$j;qs2jRL)e0FVMc10h&@7Vv4zGYYo>Bh5xQzOu03qQi{Z?<Bpwz|R)=&v>AkwA=ni6>D+K!a|9DVrq
+0$UyqbQ?jpvD=PCLA&U2c^eg4jazmfeFHy0HTqhonq5hn=uSiwFb8E31iwqbbOAFw%j>*X!qddGh!2r@duTpwu0vLB}euZZ%lRKOeUIRh}n^d
h$U<8=RYP@aQ#T}&|G{UQh!-1_?RQY!DIo;e4hb5x7k760{AuV!jan((&0*`*KRgJK&XoG&R821jienfwv=PBnux+J8B~J&3D#}R_B3CcezQHw
hg8=X8Nqhk#m(kyCgG60wHWCL*lzOn>Yi$~$b*%XOUFgao*N?gJRW7H6hp>I1Vg(bg(F&4GplomR~E^e(rg|cwyc9|IG<Nq_MD_EwE^QQ;wDlr
my-i&jerf*Tom$`pjW&4$a$KEVH6d_3fr6}y#u|Gu%Dj6&>So-uiGy~UUlfjcY|A96buH&*e2t|>iXF&(1u_^F|<q*i0Q=W_OFc7%+!o7Fh^<C
2<QB0Mldiup2_}M@>MBCMO56T`9C4UJZ`nC7J8%rNFZOU3Z-Wy^c8KG*aQRTCqf$}lmEpniZQoZZ!%xZiU*>##uNyby0gKf5w?8fbLj-ny3^Mi
jP@xi!ch=ZEf?hgbKS690${YOlsU^h3K&Vh<cA1+JE-xP=$c48^OH15dzB`Kod;z37s))q2~wvID@+GQJGix`aa;NTe0#e?;Z}&}Rh<?xH=tbC
V|X@T->hpe-^@Qu_WpHTbvp|QiA?^imG>ctJ$p?4BJwVJk{FEC6M~50+0wd@4_RSGr@HwP%VZR(W4UwGNu+ZddFjUrpH_oTD!z?MAG!H2{moo^
b4X*3Bs&2`(AKSc20*H`uuhd@fP*LOdF5#-x^JBXeCHs6dF|AxwFhNv29~J$&KX|@+FhohkWkg?Hf^cQ+ZE!*((qYgNkIW}UTIKZl{mtPGQ#qp
y$rCW8B<AGVks4eA-AF{>gJWv{2X~zk)DHMC&MPnubb^yQPoVaukwK7uYRBA{Ki<j%p*??8F?40L6oCz2R|!w-b@2u{Xnj%$t$QGv5dR)wEvBz
A8SXO7pSQS^F2aTW}T@hqZ$muU^sv$hgcXHly&csL-l?WCr8o??EF^Z)tI~Vhe&xvdfO9f|7*#;RPzia?DsWL|2ymFGpyB*YV*@7RiVM^<9S$@
q7=U6MAITb?sN>upgXP=Z|Hw$e1eh*Z-9(@sv#L%E^9r+l{vMJG<j$Pr<9``7|9|kg)8;bvdqUE63IZ;YqLkMvgH`agFx#HW|e%p7=t`X+_BDN
QgX}15i&LB=a9G(+qBEKB!Fb3mS_94gGav&Yc+=sV)V=dWkY^w^y3RO@>q*oL=+b!-^1V0ruF$XOnKXvP3cxRU;0;)wmG|&Vm5s__j*nfoLA5o
dbf+MIG43J5BaUiBqO0hb_Pz!)O&#>yvDkadeN6JtOg)#&~hJW(N#%vx$`$v5tt|RK{RVyW;i^JDgTCmgwWY_YrcsCnB@cyJ)6k}i+3uL>Cm52
Q{YD<Un_1})GMPxJ3^z`Fq;{<4!)-1T(+5k1juu>{?~H@hX=`48l^HGV8`&Y0G$gy1@4_TBPwG`-EOO~Z5fvYetl&*`5K*4Gm7lV7#eiW(Dw;_
-br9^iytHvU;O6E4F8Sd^h^ZUWlJ;g#UMr!-H`X;1(@H~Gvrq$ZLxWL!hs`*mP%FHnsD?#BOl8SPB`48&D~A<pLg1b!`>lZvH10xKN0;XR*I(>
kI~?5GEdAcUyb^6{0bGs>W?_)S>+^*U_p?tJ5%i`742KNtFQtt0Zvl$IqFm&UHh{DT-i}Gu^M>6jO2<*usr|sgMTU*<N7^$y}>Ha7xXyx%p;k&
-?PolvYH=%O@X|ETPd&Z`t(>a|K|+FTMLFIgA*Pl2R-+|#uMn#i6G<Y&X`||aJsmj<?WM^<cnEKn|?tqIvR?+!w#7}W=%BcFr7M%5*p~}l-}kc
9r<5gGK;}3N;lCf2b4k8)V0Oy*KEq*k89(gh%#mICM2{Ys9#IZPVHCY=x$Y)Y<ZnRZHLM)QDz^6&N58%XsS())z0W@tT88*m2~zLKt<tdoH0xH
D7PAmh0rp7)O6;6eT6a&4!gdbi|Q5<*9(jw>AI^b6v~_cg~q+4YJ?`E0HIRo5AOIK>vgtB6FKq`TMQU&6^yo%#v6F|$iUBO8hlWV?q(2V+lAHI
paCyeJFc8Aav^&ETN>!rKVJK#S3+JrL9E)mJQZQ)>bH6x$R6%3RCj~F&YZtv;jIkhs%&eOeYlAmb@2o14U6bh2;A>pd#%*$pc)-FnOL!^QM@T^
j-#~yJ=i?2!@Jn%{_|hPq$~$S96LP@-_c4O<L3&>FqbTq+!1J9!z3s(eJvvV+=N-}S4y8FZN!m3CJ-nS(XQ5bdLqq0LZWBFPR&@aaN4hUkN!ou
<M_uEHrSJ4E|m(k6{c}kZOi(0iBfS^paK4^^$R)_U@iGLW?IPalQud!XH;rgk60NF)QEkFXL2GVoHe5d7;DL#8%bb>S|Iv9c4OKu_N61cS`N0K
aZs6e!(l%{2)#~A!;En4olaeS6e{ywK<w=F;7ztx%EyBO3{hRsuz}gv2cku@qXAY#!Ge?IE=^XfOWv{fc6<H&<k<TVsjU?nI>x%JQDkEjz5Z9G
PgG8EG+clB^+@XGlBRk`c7&7t#FvgCEg=KYZDP9ri^G-8`YDR84WC81FX**cNzAHUXhE)0qET1swP~>KPF}-Pz_8C)x;*kQE*kmiR-Us~#7PBO
MS70ikO|oTA?X#J-Xw>Qd#?oa1QuE`YpUR-E!1a=<U!r^PUKNIeYYe<z3Wj?#bIt#=#fQtDZ;oy@mCLM&gyuyUN5d_!BG2xVNBmZY$Bae--B{2
42jzQyy%Y*YFt@Fp1X+IKs9o{7egY9E{1$pe;O>x_54$uWW<nNvh!&5(UV_MvuBpc{vBr_?n~C#_M1~^N+ziEsa`F9@Oav#Z^PNJ7gdn!H%IE2
C%pno;r^ro!z7*j->xz@2;y!F<?}F2cL{lGD9`OGkX({rzy&v);15Yzq70ao-2v`#)&iQTe)0zYTF}8dJ5`T&5(gG4epSmc?<BG9QD`{tDAa=C
&1l!8i^j<ixEv-gyD%}(z`M|AcdTiCuT|Ki3@H58W*4|(Eb7e+F0YcE;QnV~hu`GSdE7?^{!-=F>HPQi&b<XYCj1N-Y8sEf!pf(8Q^%ZS$VfgD
l$Qf`zSeMkdXxEurMo?8(G}LkfN@yUo<;9?!t>KYd!y<X7WLm*?6`O&EJIE6ZA>h~9Aq$=HFbbh@xNM?sE+Owpi6O^UP!upLX%X@56<R|p-)7a
F=r?<?U-EvcR2Xe<3nJ5r`bNbQm|?COi2pCaaCbT|Ji4x5z7>8`Uc;0PM=Iso?~G%Ol;e~&xPL23c9<dGlE}{0{f{AYN=Sy7v&p+x3X5{HC|VC
bGU#eGW|xd-+cC}j9hId^05X_?$#+oWhDed&ds;e8SR%3QlLdJXGP5B3hS?U$TMEjl*G`<OStYb`kLKLrahnJ_fo1pT8Ir{maJma8l4vx*P)0*
*)Wtw{R3NlOr5a{(<;?2eg?YH%;$2$<^<{Cm}G!c%WOqYl9^{8-#T$11uqcxWc6nv^H=(i+i*xR^O!(@vDMxxz0Q)_9Aw#&4MSbhd)iZkTYl{u
xmP$5iUi%sbC!qqd)Ohoek_E%z4<MpXX`-t$z{tKcdo&g?Ac;Qd^BHHufxQx6Ou${?>D$1SjS8GoA&vULJM<L^y09498hEA{p9rEp*F_wp2x5>
!(k``^m;e|?s3zq{RiroIq+U_(#V~!hT3OW-kx?=mW?UA?deUqAYlGDRJGFvrM#94`_AI6P*9ed7(_RY!(G_hy;AqclAGBVM1t#TmEo-Qk>OTb
n|w7yuHR8dFda3cPT>i{)xLmKqb0^(>wX=cKIXICB7)~+MlmMn)(Y}lduGUnz|W{_P=IXzXoJA7+85zTHWYI#ZMY-X<(>fO_Zi+N?eD;Yy;m<a
yqDL$W`ruV<TlVTN^s+k{shPoaNhBXU4XO=y1UeVg&nEeO=#De4RIkDpFF3dw#Mm9+=5>?5a}wkumU>5L0znY;=4y1H6Tv`@7J5e%gF00=RlAI
7*L`i43UXGbMn9_v#Y6>@J%DJl7C70Mghat$h$oFMA6--&lf~kvdwC{BtyIuMn!^l@1Kb$pOgNXkycA>9I$K~dIO6r<9rOqkXu1&Ej7m2H54n|
%qnZLGfmh+GFCD|g9yxqZQ?|o@PyW^zMV{Q9BdxS2qc;>Ys17*3_jJjF5H0v0~%gf@uws!miBAR%~7z2-6@;CSq!ff6sEHGurU>H=yXmoaMQ1>
Vi<B;zyHizRxWrF<xx%&{cV}omztcZnS?o4+@*l{1|+U%jN%X~o=J^0)^GD%ipUzAXsWr7utTy8DoCR`%|l92&j(tb1)s?hbK8aq+!j{SSR8@O
vnzCTid}M57tErZV;B)PVBbT1Wuvkxs}3cUbY?9I5S)<Sxrd;$?9R4q;DP|{9ak|Vt&ZJu1R6<^IpBpBeNu~|5b(UPU{r(*^#zy5xmsMsh+weI
xOLuVmpkX|P8+GAKWUeE3!>aAX9azs+vYjN!hFMneno2i|J%|Z&xYkIZR?v!UOV75N6wlSh6Kvy&3>p8JvlF56^tgk>m7$SM53z}HXB__F*%Tj
<&n@D2Q1%PlY<3C6wk-t+d|0k!RTotk66FPb8}PQnz(kln?dwEFK17b%^1($xuJM$-cUHGL=*UZcg)bkogHgE2>dc`1!SXvpp1$Ogolq|oA?x?
t`#VD5zl@s2phL`tl!(z2f3y&J$Bw7=JW*od-kt407=R@HWkfz2?x>*J2$R@=HQ@^hDu12ooIa%(yIgc6x!3SX2oKxP98a*2z=0QThC;SMnywP
b?J8iI<K-N?LW+W(NtCM@;>dLdZpHMS^lEH7(-Tpb1I0g%0la)KP)Zqs_?Inl`gl@C+x#3S{j7qdwZ-PQr3@p_V96B+URDC;$mo+-z`Eh&q19{
^U$;%^R3R=Ht=%Bp6&xJXB0}bMfIJ2J@DtN@!;BD0qpykr*ggONI&>=NxDWZVmN;#Wt|MqRII8M9*+!NR#9_@SDR(<E*_$&0hR$&d$(DN<kbt*
sM=E`E7Zeb9%FVlAHu3&Wl&3|D2yq=3pC&swi<Iqc<9Xaq#t@2z7L)qkBm*q?zxS5dhU5gbxBz@Ag^>M#yFk_wnPw$@Kf8{rFq0p=yB4+7@c@6
Rc@_-rnB1-HcBMYAsPg&obY$-GnaJU&rtPf2VGZ8jZ!qBEME24-VdBX*PJrVp9DNjX$LIOZ4GL5+63WM#i_V^;twmbp6dYb6&Hmn`(4~T>e;Eq
cDHsLfgHF=1I#%!N=tT#G4p(+{0|`jmmUBP7X5-Qk-td{tx2>O_PdbTV9d@R?Pra^8bFm4kAT*QBP#ETwQb1A`DZi2;JMVIu*0W$R-r)?*Hm(w
YIO<^vWhc*qy&UogNrJ0MZ1?(R^MgeC3EAX{>*rfq!wrkIn=Xpm2|SfiII-;Xi>HT+7El&9SfcmEg9wP@<^PUO;9N2%Fd_yPxKyPs>1XVj+3y(
q>41OY>{<}&5rGMQi2z7U&WD9^C-y0#+h1&WU<2*>>QR=KcZ8rZQpvy!z-P8HnrG0@?L@dRR7fZ79fdrIN%f|Bh&`c&|*65l89^QN6=dKz)hPi
&<St~kZGI%%`-naK&3;mSuOD(>h@2IF0>^xw-l>nq5w&JvD=bHFpey&+u`iK8pHpV^J1z`awN0<kZ#hNl4vJc-nU|z>cEdecugat_5|n3REWpR
hs<;NyX<Kv?!+Yr-^@Mr9t*G%Zb&W8>Q*m$Ku^?F9!U@W@n~<=Nwzu1br6j9UCL%=$XXYea{S>fNRAPK7=Bso*7}-k2`*4fZ3WRm7x5eI8i!C+
Z|%CCgB&ba!9Q({X8D5&%9o`jjeVuA?{+e|%5_rzz<(ANhkdP!m|m<Zw(ibeS}&9r;NmMsdM}!<aH8s{yl1WDJhtpC!PFbA=^U4^<s~3*bFNig
<A;?BamR@99ZwUrzv;yZzt0VEne5o~aUdRlgNMa`d+t}23I?n03wBHCs3!{no07Im*^SBKh2Lz%f7^?rHZ-~^Lgp>|-J(egM|M4N6q)B{Je?JM
VIner)eya$Prf0_7ZuzzxlY+Xmy3}2X=r<A?eIS~%FegWY)Z&WF2Wn%r~-8$4Fde;)8hs*1x>yu<di;WDCe<@EavmYZR*k-F)-C3%lJsFdg<05
qW;yF?o7(A*Xl4?F`Ri+g6GyxUkjeA0X$pumtXxPsl&0k0nxbj{dG5rA6dgl4>*Q9LI!3I#z{XY;#-5LTftaAwQpN!Zg~M55b1#?CaW%d`k~rG
pNUk|#coQKT+m?vOPdP&iN&&%_b540Xpi9S#C>a}yU3;B$y?6&pca=~&lk_fXEqO5h`3db*e25=`SO{DE78-dqtLjp#W2-@RvFut);NbTYx-+1
Uf4%sOMRv||C&R%WG3s5fr)9`%W!_UDHORvbSBBgXymcghAJ<jgOjI=7ppkd5z{7TrW`fIW-09TX*;kcO}4h&)mq&nZS<dg&<TmgO%elg!n$od
Ss404p=Vlm5)b4}s@VY761j7N=sBdCf>ME-GKx&Kz&H2#1oMnZbIHiTMDsR#-p{gq)=W+m)7)$%p9GRI8HN{CzB!3Zu=bAu!xoa4--7kmH3wzK
#nfJF`P92_py?-K^c;|dX(3Psc1TpSQFGd+Fih7toeld*18(IeW02YSpLCu%aqyqc`2}M$G3u*}&9CvpULUW^uM8;caxb&^E#QB6z!tb09i_`=
=6l*s++^(V^R*$GLK52~YkmF{u#%oHuB$an`H%LxTGCu(j_bQNm!p4^GL3SYOsSdx7bsNYfQ}&xQMh4@f4^0<CoB=3>=i^^1VA(d2QZydQ0scD
vt--Z^_b?gGlxhxd9Di|41@cABjpxla<SpykY;1bXy&XcHbN0ZRvC$QmB|1?I_|w<VR)%7H4!xI^?%>t8n2M2ylbq!^RH^{XW?U-{O~XsnC~ep
gDNAc7*~^e>OWla3MgTa((b~&g^G4cLfZj>?td(!X8IlmBZAMgjyqyP;;d_67}9Sh=UAIx6#4uRJvYL&y}>m3{%5$6nmz_M6LYOu$QRVcY@V=@
j8a4-&V5b&LnFc#moIst&B>y1#%I@z+xCzG{em<0I+H5(<qm9&zI|~G(}TZMuF*35cKb}*EnMa6@8l?+jiIrg%6aWV@=D6Yv<eeJDiRe7Pvcz-
CzAU10(DtVi-=)dml!a$Ps&E?8iRv2GUXd%v=rcFz#uyN1_>L5UTju+9WGepgGleXhzl?o2P{J9w#VhAMg_vOv<2X%uo~^cb5p%shEeY0g1Wkm
C{RP3*>}X?>I>Cw6u+;{AU)Yk-uAp?`HF!ES~(I`1ge7}?3%23L1}cwt!>XkP-}bL=P#?1oXQ0QTxyn$MocUhXPsDtPnw4W=DfhYw!W;<g*wjf
i=c4Z@eFfhAWWr1Hq35sHQeLiEPIW#U;{!mjl;KHWc%0JESa|>7rHDXwMVHCKN|$)McP)8>i1=97`D#uBYrhSp@K?#hlf?EU!N&1w>|nQQ<Nz!
#QvftJ+&^IsHv~<^x3I?H3^_6VacS_On*~m<<I`1x~DWuB#_;PRM8#^?c$*o&e%ZqA%IcOHZCTtNR0TC^hYkb6|-;|%{UNHWBnvtQ!t-lu=hLS
70%SfP?X#RLxqK^tGFSHSbZ_YuLPo_U?F&~zWuSIL?z8Y3*{?Tw5GS!4JylS6PWQOi@=Q?<H0-GRUEdNQt;SJecK=CR5KVj#Gv~9={rcVh3d-W
UrvuOp&Jb3ar!qwfEZ>k8S^E-%cRdrO6O3r;=10fnAyCS!bmk|P0E*7aY;{o_~(++PaJS}HhDeL3|}0L&Nay2_~MfAwURb4^=cMH{2ubd<B`Lb
XyD>jNRCjJbFSiJ`*V=E6U0^qD5SVCdzLGHdGfuLdv3(oXWi9D*To*4S@rYperZy&g~2<o6`rft(Yl8XwH<a>E8O%QHPZFkb+DmO#tGNI?a=Pg
jRZBB(3ztyNDzyDcCwc*u>a7_O4932S5#{!`qREng#v8Ej6BBg%QqZ|$V1EZrUUp38l021*`pr#V`DY6np^IkzxnUfc&jhTHH<mMa8hx*a%Inb
5yW&y_XyJyNw~icQk<92Mlk*k3U{)4g{DcdFMCbpx@o|~BZ(R^dQBP#5e5S(oVK)&B4Jlx@$D?mJ-`al$a3ma6V;Td=BBA??X6>_QkvpctarcV
*U*T4tFcwXVi25}>~U8l{s%pFt+A4*YR>%mP)2FX0jPG<WG1p|lxIolkZa1mbc~h9M^^VLJeO0tBN8ctRZpQ-n$v7ep#-bSK3<A>N*$FX6$Mia
>nte}5veu}?0Qj_R0cq-TjoH?6=s>ZWGpgiu3jn!eE9A(xE{Jj5KlrzJ!6Q!e<oBE7LX>lk<zg{97ufJXs4GnU~o??-X3l{A<H`F3P&p*V3_Aj
!TCJWZ5SfRD5x}2RIjwEbxbRS+2&<;ccf@m;(K647M!81i$8Hl?F2ru?(KkKrUEk<8mHa$zItn~B!QS&Gh%zleCq3JxvgrB<C1R`1<;`5e7^SG
VGVs{SQ%t5q0#R6h|*d($3{Eh%1gzxPoLUs*0vVpSd(tgI)dtdgSHTGv5^}wZbHX`!YTRkw8^{13-{af1EI@r7?9y&F|nX1?op{NGKeYc%B^HA
s#*9y<Y#AL;*2~7QGJr^j8=4tPUvBfhnybF=6qdPxtqrm*!Vdxr+Lvi*tg0x6q^2qj{f2j@K66p<EE|@VZ>E%yS4iye`8qOht5>g`QWTsczL?F
9<FxoK~Hd03$g_~RGA>kkg+frpfK1}R+_VvgcMj!*SLjps3*@l>)R=WF2B%G43c^w1%i(fd5~dDt1W(NuUZ3+1`)&A2DMicZ3V{}Z6pSpQ=pb`
wE9>8`*Dwu52isms~6`SbnXN3ut}S=AfxR{skt`TdBw1)o&rTbShhkDnr%r)#)J=<JYSo16uF~9c&UaH+3r7nOvT-a5n}Rlk8xluI*JDmPwt#f
fpb(PQS6Xrs3u|93DR`rU5?UamF1>jLRe!yXI)>ds7!koXURj&?tnAD(Ucrd)sZ|d_b%;V8PhMNoLcwtKT8mwj<QFl%dBcI^VplS+28jwL0emP
*|8?BK3HFjVQMN6FCj2T%#8dq6DLxvk%h5P4153W`@k=xQjuKQ%C^*>p!seUmuUj8Yx);XV0fCx@h<QwjmN0+t;9l<<Ky3RLt$>`lXwHChq^yI
t)ZGaAuzMfoAV%pq)2Yygp#~vh-NkdcuVdkSs*4+s*fXH0kcJM6CXVRpZvEIZrTkbGs>g9@!;f>yesz*;NN@PfSMDF79eVthhzm`IeNn$gd?%Z
%U+Atwe<G~`<W3gUoRNTrPu$s-7U4HqcS(hu&J!?V<7<o(rh$DE?Yw6E1P}@=!#;<4>6)3HvOqk$6*9_Gfqw8xOk;cqhpE{rInXn<m?S>9+Quf
K>vUDFv$=j4<2<-#x|!UO#N1jM~|x>W=HixiJXgpDm6|X)i%#Vlc*s=%k4Y83Fyi_8n>nv98z_*cGrJ;c8iJR*4?c8f7>pmdk#yB4~Ei<>MyEo
|L6U8sSqiOJGFs^cBfa<R=znOpStlq;H5HSgc*pplCeNq;m{b5lZk;EWouudw)`vNT+Gm;0s!j7w1XImAu*z9aEuiXzcjg#MH|coyj0!~|8`Q2
_MKZE<~iRlQ*j{~`P8E}6YyJ3UJNN651h_A;UUzxO-HZ+hsLNV?{Ri{taqw%?Jfoie_8@%atz9#T<jSDIU*@S-<>3!=>e4%@SuBpHP~|T;~Mso
r;u7`0pI8asHI=;a7dE;kfx=Jtq%yCAA}wjMY!3y;H0F#m(kqPkOpqFl=Pg|i>4gKex7^fL6?Qf#<tn=OTA;%)P6%XL%GpR6u;WZPwN|hhX?7J
<)d{PBqa0B>EDl7Xpqw%V~RSHeP;=mbXUC9Zp*Q~O}K?lbnMcF=U!`I{D~)Sy7~23h&EzGmRLkIxv$%<;7jwsN{MgI#^wF`3yV?qrfU|Ib9O;A
7<t4r%ayiUjWG~aZz}z8dm`)`U|myR#bwk=h*<KaB^cvqqW_ub`qf4$O^+kHk%}J8QG5slON8cnbDciMtFx9i9@n3!!1Z&s{L{N;ae*;gK)jX4
t%^e9)i+-DcAC_#V>j6+afRxFN2VL#rB4ym`iFsuUeCcBeG+MIpyR`3ISd1mcx+BaP3QJq_~$!bxM2UDOH-62d;Ln#Drl!MEM)@2Z80~*R`FD&
@t^h~lkvVW>O`uMp8Uw?3!tUGk41_yU0!;k7B7}ee1hX#)o7e*OQ4kpIMrVl$0g1T$kR(3MSM#)IDg%L8xKvO*MGi9A2uI949h@DnD^Y`7-$Aj
hPHD@HhQ^)f-|^~z<%ve(J;iV>mGEj9SD&+gHjLhk*udJVjyWUX2rV~a-l20XtF%fEh}gosr*kAQq&g7Ox>r2M?W*4qyz_8Dluk|r>4JJNH#rs
ARKr-_rL>l{&M6VOCvD0TT<lj@Dt7rD##7AV&R|VK)$I<y%65if#-aZP}}!t7qLcJjela4k`ks44*IGx-t582-}ANroR9sjIdYUjvABy3q5e9+
t2P{m(T{{<wz%!uuh<GM?rXosz;W&(A`q*smp8sxMe?>KW9JXvU$D+w{G%$dT#-l(V+?ygvZx_nyvCPY1Kut)Yin?ua~#;Q*NHN_LyY3uJA7<-
!yb!KV~;ko$p1%(Ua3}4!1C*f(*Bc^vtSiZ<_+Ydwu6zPMB93JP!sA*Gk$tfJ_OMN4N^p>_u9O8SH`f?_?N}wpR}KPuUh{de<lNN-Dz&v_PNL|
^sr#YcC!*uYzKgIAsAfmmxv&F$zw2IZ;kFk&dUKF=>NWl2P>QK`Cy40dBf#Gg9p)6G@{M%DED~oM@J!cB&IC*_SH`>NM{Qy*<Gdo>&uU7);d~a
D)cJE`fOK&lp}cEg)<SvHeSqWu<4-8;W;xWX+7G>s%prc!PA@bTc8%II9-JI$k)B3!5C-a+=b3C#$%Q}C@9i%wHafkAE%`$mCJA;6#nONHSZqV
4gB#^yx&`ZR!0s#r}JU(xEKGZ$dK8pLRY-xY<i|UPD+nU`Wl_Pm)U(iab^O2u`zB#+Eji)0)}PH<KGASeDJnpGKFTXi1+))A6Z>oysPH9MAbIG
58t>!pBmEB^I~ZbO9`R`6i(f_up5fS`=KqW4m4^eRI{R#Afk+oU9=j^z)-RM-wPE{jcMA0>V{V~(H}T5q!T3PX`=fl!{haU{fkCjxtQ{Ma`=Le
8gfi6Gh0WRR)4iV_Z7*6ekC6NA4Z{e3n;qTvgr7$6}h(l+}^3FLgDYoUS*oC0~OfS^~e3glyhE_tcJNj-8|~_49`(wd`CQ=m0Mt}#Arv!_e3Vo
htdfAymVS>O^Yk1&q;~4e~k~)k(n)uu3SL6IpppvinI+<`*DWM3I^n?hdk^<>tp+03;S(6Iwe^5(bL@Vq4YEEyHg7o&h6c;`C>D&s%3)Ij;!BK
aB&`^XSn;%nJ`BIAY;la@e?Ak$x=Dl+Q{Pon%V%+t|y6zScTnjz~;(C$r-MU0NWWT`ke>baH|9ww<p~@kz_7$B|bC~Qdl7(iC_>V?ss6QeLvaz
%YyxKCG(8dxdHoJepK=DxcMg<G9@PvVKsMWORSYJjaGPGO{?~@7(~&MFtA{0&!S2lC50qa3bF1s%{PE`a!(hY3w7!x5=u({`Q(1)=g|=szkWsK
t*O5DoKCVvC*&6N_l7o<8WMU?f2*41qhPBPh*Gu@&qiC-kYv;6GyxkJI`8mi6K^WS0;qAs3%<%>o_XDh?jk5%fMwrwC5nGvDV1>*U+CZq2uVQ;
fcRWFw1Q)&Nb*l7MCvS<$tMH-n8;lJQ(7VLa@8~TrCZ<ikI#MIt~`AjK2xJ~kW=Ay75@wh7^h*llj7yknBpigb2DIpsFG$1Sd`Ea>cd*h9b4Z@
tl`9NAD0lm>KWU=FyckUVcDrWz_SC_FW$R%Z9VP4SZzdD6_o-WRX&z#Zr3{_py#%eu$^Z8+_%vh(2xz3sK~%-E(ioy9&#_k=lO_4CW=H_aTYHp
3ARUC;Ip=GvDNH)tR&k3Syn3NaDpY|FFz5F<&I<yNwajST~r&%4U~>Yj=3d7TkcLRSU~%^ixOy9r=E$R<rtF!Sizv)d*dXy8{bLX8u&dD!~8*l
Ac=X)?vku~)Cj&hZ^9a^J&mLXXt$V;ai8oS8G22*qfU`Chm?&cPipUi;r+>sb0dt`vSy!3M)a5!lzVWyG5lPDmnN(KX)6$Yw=KCFRUPYCVLvHg
2V!}?LtF3=5wsG>1m@1GrvrJaAOmeAp8a=ASc{$Q=CCkPwLGLhymbIK&75q0;vQW<3KS7R<Z_#ss+XDvap_0dA4tDRa|H)D*yeX}S$giMH<GJD
MH`?zr|Y@F+u9WIW+HT7Psj5Si|`Qvx_BHHR(}|8Ey&YBru9sOzn~xf&kbls!e^vugrp6QCPu4iMB4~_gdS$`jfH7ipn^y(u(taOq{tZ^AFK42
ME4MhmXh}(N#Rs2lxBtco^~7}j8YuxdacFziddqqA*$N=3RA^xW_!-uJia&?8kM2j0o73^@*M??d9E(?SGnNq3YwaAC&E|^ofmIk2<Esid@5pW
tTr`pT~iVO)M~-{Ya)j=Gk?~PiR%FSWCHW<$T*OY0oG6mKXJyoI5LpH_Q}XLK1;xdNX!}KpWraNgRkH(rU>U-$sCw$q+rz6n4ohq+r@cjGY}16
Nk#gqd7&C%m(%49AochF00+NttL+R50yw4ziHmF-KJAZPlV;}m+mg8=(e%`#WEyy{uVCii6X$tYTwHMi(TP*^oMgXd-Z?;SuIkOcX8`hWWLsf_
PuiE;YBNam1Eep~U3fLV62xf0fS)9fej9$mCKbL0@HJzP(9?T&-xH-viK_#bBPnurlXT$%Uc05&F%gQKR_b`%&pV1XqM=gOqf9rC1r;$e?)4fI
is7E=`Pd3hkirxe?Y={ppfeqXgFV003yCKo(8V-x`Ioql=o<Oao6L-qz2pN#;NE%rL#2qtF72I6AOcqQ(a%ai3tymFi2F$p#_ZewZ1Zag*d=11
?1;1?#v7)X<SEZB(i=~aH~FXk{(-)eBix<5oJO@H;`bHJ2M*l%5KKh04|Ne<12_`O5L3!zGK}^6HhID;d2$TAC@z}4YWET~OurcqA%8!(45#Y-
#a*&!r-)C)n^X{mH)FX9NRmt8ZY(uE^s+A2Q6TqqD8Rq)_QQ2>#ru>XFEqYoEAJWNh(CbOm0(82dRs6|m8%ilbf(R|Nd{<=AQJcK^VI2*c}Ku{
3teA@ox}$J%IwJcx^OOt36a`!X_(};i(tsb+5;<U{{Pz7iy_{j7K&Qk(`y;F@4$#|(#00Dv+QSD%2)e`ijc4L2uXs2$o%0MiT(}xPE0|Omr)%(
{2?1}`E*dEN5Z1IAgosT-Z6%N0l<(#2?L7OJfBSTieT(Z#2u_cB78&M+*p86*Tdg^9W+_X-fR^~T%F%VPMT%<Nvkw|^d=cZv+%e`M=&|?vXZxN
hL~_^gJHn}?CPUztHL-};F<hMa?Ba&@3RoxNUeO$w{vFAPKT-V=F#1b;Ahpu@?B<La4ti$(M4E1C0g9RF*ZBy5AP?fhL)L&@_}Zx7$d(q3HZ$u
gv6T9;4-irPDu!cHp4QKyL65zRwZtO&m%%BkT)8Tbt^Eq%W+YFX%2ZpCKb8w;jp?U$rW{+x)bz6xm_tIsyoKD96Aq|p+=7qEW?66ODL8jSCPs(
#yP#vit$0(3g5W}3;V{rt%6}0lmnJGU=9|?zZvizm50WXeNK4fGQ*=qZESFU0^LiOckbQ@v|}rPUW7MD2h82mS5#2W)2z|D6Lhk<g&<<iY`W(!
aS*pY%_CeRR%hIg_Ol<&W+1-KE@PK>GwpKsgM8}kOnso6UqBx$WrZ1{(2*{6{?l_hZQ|MnU3@?=B;~p=$6gVczC1DoPRtnDtu$V72EOVlY)p`y
#%NF6^LmsPxSP?@yDT6U0O%GFtnE~)A7s;mpltt<-Po%M|4wvsB%^9Xb_e*!{^X!BckN*=+OFhEXU#iZ+<7h@Lc!Bn(J_a>^V59+Gn;|gyRSGF
#H3nLS`4=dQk|OXw%LiK5HyX8Hf6%Kr6a5aEJlk=sbqLlT1$VbRF#juj&)3X*JeM@ogQHZ%lI3_k|0Z4C<I`+P@d7$DmFs(=YOX|?^CP)6+3G~
BHpam$k#hi(?SnySY7Qg_l5y_Ed}$ux7d;A9zg)=@HRRBOG7+W0?x_h>CW%5I&mIsqP@(;wYe`%!ln$T-qpZT-xhs2JOv3jsWx8$QL{as3dnrf
cinNoVZ#bM#h?Cv`AuZk*Pk!Hp)|2)D)6KKU4i0MBwQQ75RNcjvZ+_+sUzGUN&jOz>!$y*fIxX=*{y9|9l;XIGR=#)0g<#gc7i(6S`=VvYrDm$
h*R6h5zF>HfEd{%rMYvCjqxp3bC!ntHs-^E+uo^GHmQkErxlAKnMNjvM531>tmT+c!Lb7OGDRwcAm@d3l<`D_UsM7%%F{?C{lIl3RgbLIh_L(K
Eoa-@5j#?ON*bUQ=!^}+;)AJ0PtI}zqm#M+EHXuX(7cTLzlgyC*ghhUxR~W77~tu8cm=I!MT>n9V1U+j_{U@R?lRuPJR!0epg_r!CeWL<Ugool
;;<N0AE;@`2&HWbFTiWxw|Xf4SRAu<LP-rA@xk5#<hQ}vVe)7Y=Mp*}jc0kSdihv1?`-IVSwd1OUOgBd>#vh|(APx$Ebms_5z;4sPlHuV2=TA~
*W2UyX8k!JMpPZSI0$$D=gY&3x((2z+)gK(9Pv`hF8_`JgOc}a+m#^+8@R&`QC_}HOk0(NI&lL|hMah^Rj=|fu*kG>Iw(3jn-NX)b0cn?Fh{<d
7{7rXz7Ms=*xZWfp(C*;OttcaQY5&qv>^aP2Sz6w9~bsOgL$*2>79-X+C7*?VC>{Q>aA<7L3=ncz0Bg?U`@y&96xC@S5)fiuq8~S<t1fC_UiO5
jXxf+o1;J5bmbibkN89ITe{c_@kdwg77f6mP8ZGz>)S^~#uIsG+`2ipcXc}{r22}TJCF9bsO?eiS;1CTjWn!qZ)4@5mF|Xi6l5D%05NWN#Uhr!
5mfkZc6VM@6KrwYz0rv_E&Lu}>wdh;dP!iq7!-B@C|v7pEb*yHsRe%=Ut(fv4diQ-rlsG`ttJ!>&no8N+mgy5yhjxv@NS%x^A)&E%sND6MKAEp
_ta_^RAEgnI;@ENEi~dMM&5oGZMdUZDKBoIUZDh#e_Ay!BTs7v3t1IqY9QsS_!UTcgPlevx>2!s(b6yNriVoAv$@gCa=c36Qu=l7-lz>*0xaAn
8LD*rDEA*#_~WZkC$vIR85j@7_Fg)yFlX@MSkgvfuPk{#9>THD@>SEVh9-Av-Dw(g>&Q?Qf0UO?;;32G_HM&kn4ATh82*CsW$2(>)Ct7=!D6Cf
J{fd;$%);qKzV7jD&@COn;ioXEWdAI`jN(b%Q_iZ`HhqrJ{e0O=u3l~nY)xC(t(KB`Iygg?2!&2B{daV6))fz!soF#92K#eyJ-y9F^|G;O`-v4
c<XM|E=nocnMgJi>v*u<2=KHMUqo`<iXi57in-_yK1jpR37uAC7y_`~Wb?3pQ>v#>1#^~Pv))_+e&lP8I<^x_Cgpt2PBcbj?wh|&YRuhQqb9Ne
US&b=gR^jjp8%_&|DSwN0q<9Qkp85kUP0}6ku{-gL7^ZQ;^HzS@q6tt>0p_)=AC7dl-f5|r^jO9q>Ixegf=3OJhVOorYg2Jx>2ob)M!~H*P3z_
*YT%_L*ZvyAkKs1o9Y1n4962}knvP>ixn>3EWd{+rSV?_?cx68Q~#B;gYJ>dO@_vE4uWWNQPAQ!6dFnn+doKzWD)DKEC&7!NBO@2cDch;O(^rh
Kp+leWjd2k_5;Og5(ip@c`D{7N~JP^rz-ys$$^8v>?suis^T*{X;)HOz$PtT@rf7e&?xhk!zs$1Q|pB8$?IoCC`a6dG(a(T6eF<X#VK0zr`y<)
QIGpuVy~;L)30ASxQ7o{zLf}BLnZ^%c4mmn;4SiV46H4ngl~~DDQTTl4hT-;LY&Qo!*v7=!Hl$(lmDA)3V}eamTW`Un06*a*ZG4nxC*dtezJnt
!HV)itd`a>B&I3)D^9k?;xHB~F;s=u^z&rkr*~w?M|}rGjzMixxq9t?T{6Zgfu#bPp#uMOtlY%U%FQ5gU(X}I^!1rX#3H|Hs)$ARBE<Or1QOMt
%BG0U1W#-;27#Ytc`!lYOE<+&buD?RrO?-Iq=7W0{|WIfezQ#rF+M3wMtrNgUxjm=P%b#XH=_L$>aBiUK^5Yix0jbMSV=6pAM0<GOY`8BHjhSU
+!}OVIOXKKNnR3$iSPla_0EZwC#be6NV$RW#qi5dcFM05aD#y*g$Wf87Z4E2?q30!DS!aTNM&!pqU#{3yi_s9p<g^JCl1(bE0dEdK>HWq1Wx0#
x_vE{3#=<I{Lb_?exndEJOS8**5RQ09@i-yV|fo%6)i--ze#xGdYzt?6r$Gc*g)fswYh3@2X`??m@{B6Cge-%-Sq8<QNhF`KbXY6b<O!8B-?*;
d;$<Sl}0M`WwyW1)Jc;F0@T}A{78q}zg%9>A*dpOZ@P|Z1uqY8(U3hb>U?$_TplIc{h>k-BS+=T>}rGXVChfp?e!VdD$qkR4q?!KzCdhW9OawO
vqT|U%-zq&+)Nh82_dZ@mCT1mk$&HKD@n!0{!p~8MDKrg2op|Ps!L|>{8T>zq#O_QfOU3<@~{!I1bc`tOt4~v@#7$JA-iH4;OG(5F3m$SQSW2q
B(c}&=^2>C;^*C9yp~Yx;AW-kwebc3%xf9~N7o~CXoc`c-9k!efdaNS&TU5<`x)jv;`Gw$>J6FDA`b*ZgQ*r%m@v-50L>;Z`&I8w(P4zBNq4fx
GDW_67&GgEoRZ=2U!3iGJwgX-$Ocd>ZQ<?Tha3t#5t;i<K0y>flb%`m2<GP@7O04*89uOlt7OelMgqPf)3_KeU}jse_|(e$M^h9SQ7hgPy`msL
%0`F*O5hd@<kja)VK;Xmq#nm-=5y5fcs-)CD8mv-0Qs7McxZ_CoMK|7q`d908YuJsu4Dj9$;6>ZHjMO5i6!q3%@TftaxUp#I8)L_5ME-9OIUZx
Wd!?`en{=udEBi!tZ3&DG7#W!1VHxWBdJw^ac-^?gDB!PS|0qZS5g!CD-Z$Vpdiz)u?zid(};h06GO-nixo^AW+XD<Rc2!PUHszktNF&JSP-)m
oEg^Hk=wGigT^>)i~19LPtKnUIUnKf>84mQ2C^=7rW8RBB`h$|x&rb@C9n9g%lz9M%ctW5!}y}xK8V#!M|kT{Q)+u;SJ0||?XaZ18*mY{8p5T1
mWtUy1ugh6K#%gDBxdQzo(r(6p5Q`V1Jp0Q(~VnR7j7Ol{-t}Bf3M;1L!R^7c?1$j!CafVAWhA2ct05P+<|A^1$aimeAtU9qWMtgj^Zfiz3xWI
ZVV8~VEY2zA?4v#)6;D9*6J4BQ~{})V|X;Q#jSj~focDO{1D>=Pd5$eTGR#8E+Ym#ySh(3q=Ra_aO{2HZIEG_vE%V&NH+-()r^q?QdQ6wk`-VF
wYN&_J4eg9oMT?q4M-3qUsN}MJjXmsXrG8`+7T?v<z(o4cDN!p?oB(N)BFW$kzy%C;`Z?eA)_Q|U*Tj?Zra>vQUf(tI^r~D?%c%%4;N%$SX&~{
=RSVfPO7&#z&m?*j)<inhLQ$6aH0eD$}#$2Tzv_w#$U)JM}-iGe#K;5V44o{O`YbEgbQ)0S^Jki1k`JtlG}ldU<~nr_AntkNoWhNy#Uw21NOBw
OuYN5C(no%L<uvXn({0LD=!7y559Ar=ylg*MFQ;qzyVRaq^cllH_1}bo7=P>^M1~B5o|hniHi~#FDD=na!|+l4Y=G-F^uXGZYUm0l4^X_=~B^!
F1>%zFQ54r-%Q&hc6ua<QepE?Xz7iG+EGAgK2?@4NZgB3o(s=Oz}(X*grJV;6@Y%FPG=HBM`wtbyj|hrkoK%z*_(>iJR#_hZ$C9&`clM7Q7$y@
fE{mvzEqFm4=wh@*i;|gBMYF*Y^{{~`{KRn8zP>_eq<T0p-9|l8<2~a+jplRK8|W(CTEkxin^Q)*D=-q#Yo_(Y*1dJ#eNB3$o!*Yn*JCP?w4;$
b_D5dSzOz&(-6|0Pe`aCMR9KK6s+4l1UlN#hpbLlAcPZF6i#UdR7_0VG6s%mEh4(IZ-7u4teo8GalK*3Kjw1o>8L#M?qZkRM$`&1sTpi4<Jhac
nw51m2>(7|TK{`+LfB&z3P#h}Y%<;xaT1neOBJ)`X;<r;y8b`b5`b24L^{Qr==wj{Z@ME5;2v8~y8sqJMud=X2ovH#Xdeqs-YdSwciKn=bz@nl
<-)t!?wfM-8ul5XqRjN9(X!-2#o2SkmNbi)IOd+V$?_T*P|BLN8K)#Yd9DINc3CJwbp_ukhOj<EV)0KoOaxu8-Ax;3B{Vu+_OfbztOm146C*pr
IT_}K-W_xL3_ZXpwItYd*{eSHt;rdM+mIx!>W&qDA!y6PUGZ?Ri1+fQ)er#ajjdcBuO$5q|4D|Q=MFCxB{(LjslR=!pz?4KC8ovCvBP*ldnb)x
5d}DtV?-<_m*NPa(_`fRC2`e3icUtG2b8V(l|noDuoJ#^9mt_LZFdY6N)Wdu;u2_FahfgmrIksxb#9kvOpi|IcC2c>7xDn#Y-bp0C;Mq#ULHEG
1{t?E&q-pAWZDpUdaiM$?>4u7(tz-1+KO>!{vxh4xr^jp2pY~<B*W^(77+>&GbZjjXT&M48xx|rqQVN&$EUf?nUqX;0Xk9+-d{r7g~SkkI9Xl)
!;pRis_+v{VfByxflp;n{dZ<xAe{_H-DMZK7LGN+va!9bz|Wb-Y-?PebKN@BqfC*mk;p~*2h%7+o40t_hyLV<_KYy$rbJ9m#TLL}DPNA#SOdWr
xD9f8%U=}5c4}o;a+x?fQ_4;=x|yqP&W1FN$|NLa2nx%6>@1?q&hqC~Xx@2=EttG_sH-|;So2w8>Kjo~E%WXcgqsK@{7$s3AI#uAxx6#2%${uK
SV$|eb?ivcJoNtL(nfW=igqOgSji7UZKQOy3#C?;cV?Vw3g}?YHi@oq@*P4!fC*VA=2-5d!A@|7$eYW6e`?ZpqR_=Q;rXVD41hv$$s%DrSE?(V
JeA?sK#?PQ=Ma0tN2JII&vcW`q-LXlNdk~$uG5$48?k}0qXJPHrB+4qzu9RK6xU3pzZ9fZ^P9NQIxcZTmQZ&@7*jhcK_^22U*xF*L0bGhJ>em+
pY2(#Pd1UUZrP-EmSnekNsq_4c#3AH*|_Dh_cTvxQ_gZdDsqRNYspP*ghy2a_0W)Wy|<~p+cA&-^8Zyfg;Ma2gsB&I!l3JLQ?#>>dFy5LKr<=l
k?1Tbu**)o4-ZDAA~OakI!!AS-)jyHs`e@p(mzR$F~3<IRH0WRx-*mo6^2GWiKzc=wDOI4JPnkJ)z;^`5Gj5ox>cx|lMpF^=z1PBMF@uN%{*^A
dK_kER^xO#1|zx#kNyQrkI@@bRpxd|sVnhoy+_~ji8y6>(B{@1Wg*xudEEnXSr60H04X!0ND~J2xx?%b{{lLtl>`O=%onJ|>CKQ*e#_t<06LcL
*Uvr3glXm{ZjM^P{v^ft@&nHL=wZd?Y*3|^9b)KyV2cx<4n;!Ug2^<##<QZ34T9fUMhlLAK1y6(GAY5Mg|QW|9zM%a5<Sx|uz8}}<M!9J_FvN4
?NAer{#L4v6Uwa|pd|mhv5(@Y$QL^ABXpj|Yj>cG%wo0pBeKO@{d#9BCUnoWS*wr(O4(V0Ev^xL6O6gUO{;R;kTvBU$*={++;xayX9+rHaan8d
)tbm2h;w~3+0YQ)WW^CUIGSv!goPlty$6iqGaPz0NSlj=?%A=u482?}X^FH>3)@c=B=oKKcoHnt!4N*sO<q|jq91q7{rN}1IVUW<1u=p(uQSiD
!!|0=u0uDXcAx=)FB`lq9e;=y+1%0~M|m8V5-;$e6XtV9-)c!b=~|369ken(EW5fPc6}ufBVIw`MPnaq{Nh$V|AA|6#H|Ve&LOMkUR2%o>FE+|
>0i!D*ELUDX%b5&4qU3-90?b+jkWB(a}n0V*ED0}?V}FQ=Qmi>c4rrkxAEoHyjm+zx@A9&&(2+-AXPK<J2<=RbI*OLHR_slhHAdJX>iJv9%;n=
+kDv<$Wbv9Ej{dg-ooR?gAUL))ZWwR{+6#iQY>!MtBeHUNA)22b_FfA#Z}-B?(nW{%Z&0yfJj|@XOU<~H+jI8L)4`;l^mui<yHAjJx0x7v*VOc
i;hX}d<HltaNF1MBSx(r*cRgm^F9m&$phN{&onw{(79=X@GG;gcZ~Hf<wy>H*0F+$%ex<VNp%;GcRp*4q8faD7d8?${vF%$0{f$5vosRuc~Xb!
g+-&$B#$a43?NJ!Vm#yUBM(#S#lUIb7-z4s1$p+u#+hMP5Arfv!`lG$L{_OvR?5eoC(ky0iG8{^_kug9WRSd5t7@9ygaaw7V=~7g4UwYBMVK1z
oE43C9Lpw}=p8)JCw8<+%IF#UaW25q9`cMi7{g^X5pD6jvn3oPiuN#EMeynSt9!3HIi)ZpQ-l33w*TeQx6m*BD7v}caEz{=LU_hr>TsSN>7N`{
`tvhx7?NdBOwHeP#7!khg>1f5@QQ4xnR!pMTBmEx(ScZE7zqVGAn&tosC4^EN#6)PD)EcLSy;zUP%x=&wv99^D1k3fRECc#V>iW<44~iHk3lCL
Muc`KT0flh6P7-ZAY9ppO#*1M9?~n#IQ%dS`wlomI=Z}Upsg}|(uXoRnaG8aE$_#a@(?|fQ~+d2D@zpjP*JP}fkRfx@!m$+DIu8s+-yk5QG>_r
SFq6Ua9!#xX`jX5b$qBQd-`oTIKFsWdEyEbnuc5KgwVey&l=)?9=%On`0(U2D)<!`dI*mXfCK=Le0a_O+b^Hpk~4kz0D;z@o>Uh&yow_sz?#;5
A)S%jkoMtX4lE#)cIG2h+jGp^ZdV5&_I&ljZyFWx5^7MF$_}oc%#Ak~2^A@Q1(Ic8S^5d^D*wdEQa(_P?4`jezOYybpCmU?4MI3YsgTDV9&9Ya
|I*<)9QX%{qx#w>j3hF+HH<!8VCZHjskz+p8Y6|g;xt+iJpL<aV0XwnFN7jg;-c_-;(1;Jr4&*FWI5&a(IObTtp)7VLmBFQD3G3mTf20TP1jNK
4<(kZoTDVA_pY_z@a_6H*x~O~ztob8ySEZ!H~uQ?<L<7=HnN??I-3<$hGye7;&A+!qBlm5VPnpx{ghy081m^Ndqte@+htrkzaXDaxsqtBuDI$D
`gYOJloD3KGs^P*`l#fw>`a4)W#uqJ#M;k-TbtyJ?Gb9R>p&d%w&+>U>$wDzp%`MyAKvY0@VwSvM0}r9I7#ld6^{*}auM=6$WxM7zd72NE{nN$
`6n$R@M5d=$TQM`AKw??R8PZ>WRg3m%g7D3mUK;LI6oOtq~J$U96n=ITw9xXgBSK4wZ*Xh9lRiyubZ|z1Xu8#0OkA499wXiVFhxa9y9GsyUs58
suQyc^ULdC&%`uN*A205edfue?@Hac>A-!aLpUXJfXN;9Bq|V;m(dZ?#}F9)E_&64eVrcM2~R@HM~or{U{N7l55hc`UTfJPuk>s@$H4+`D&y`U
&8B8#nVq-H?%}j|o?|NqGu@4uCaN4?-c9>c-)p=;1-ps6LEK|nk>8R6fp_5pnzZjYBH<JVSgg!;SoOq>qkk1_Y-g~fe;&4n15l%;?R$g-c-0Hx
tMpO1AuhNGFA=MKv;SHmoKIt<J|qua{VUedf7|owJ{qC&_GX<AZ15cI5#%Xm!vpvQN(97bfM%?yM=A$ff?h=i)UI)nIr^HmTOP<SYmzZJx%E*W
^8#k=H+k)q9pMDSfZ@?_g<iGMXT7nO$4KKU7!+nH3vPH7+8yTJVWq#dg=J*XyR}|Yeo&Q;wUbtL47N^S%$+K%BXl9oTiNS*TNnQ*r57*b2jA#j
Q>sI$)j^8S^n0P00L<3u*-KGK4+zyQ)DNttQ%_{FMKOE|Uz+#f^x&&PM$mpku?7;PPBqY<=jGDP$V24xCGTI6Zo`Rh<gNZ6;X&I-vm!;U{`Jw-
e}V1d+12`i3lZ>b^a??TCWYOt2S>P53o_K)ht^C8kO*SX=~?ji;gIN)c`do|q&AC|b%V<tzyF%Xv>j8lXZHFhKPuHettNkP)UclvveiqlMI0b`
*%4&*mVcOz)e*sSe%c8%t%~OPs?{NwQzFk;<>a#?Az=gxIpAT!SFtnxp!+?(>NF77#ju$Mn)xBeY;yo7?V31zIfF!Sk#`C%tr|@r3Yx<i*}di#
C^5K6IH8;XfeM$a1tdJ#vs14fl0S`mb}9%ethf$at#%aA)axto&7}exv;-yR&)mCROBB`aU!N|02>c~ejW0leT@x`pG4jT=Vp*AQ4#DqzJsI3D
O75l+#gDK8<vkm7wQLdHR0+06gxY(z;|a$fsOQvos-XtXJ5$|Lr^@lj{yxd}v1VkLvp|?_-IL4BEN-w65xaY))VyDvi#DP3-b>{yk32(nQv^x_
N@l*5{gX3%B5xdDVS40mwcsu^4gcMd7Vs9ySl@7dGi99d6s;KL6j&EzRITc$%XNeRRUiu<#^a?*RBZVQ*1~9<<|k6g&2ukWInN*eh;k(HROmT!
Y2(v0D6cTtroNIGuK?{Wp`bx}e-md?nDu?mU1q4&l~U(9NTyNm3&do?*aJB^0UH^z1aEJMnhKRhHq+eQ&koqFr;)*1k#L=jI&|V95V+6w=0eWu
wT%+0!&{7?Oxipn(SWC_aOf|!O8Q#=iS<UsK^&osN+RjdFK?be))n<<>i2IQRZIpmk8@C>9ofi8rG4!mC3>ZuUmkokJaF|-6TP+}#F^zqQGJih
KQ#rf<r@Cz*$C4XiOWQoXC!WD=?i<kRk9%F4-G=gstQslq$-ZGe%$-lI#WgreZfDvm3ROrs{x3R7%F!LC}*0^#%+V$@{UVZF-!(Fy46Q1;Ls@^
5af2&X&EHlrD&I~HZK0Ynv-Rx?EYe_gtt3T<fl%Q%FQSfD|n{z%IDf~Yru~9;b<vgx6!;sk4@1dI$;>uP#s9)cK@*`^~qjUls{1pErzW^hlB6+
el8V-Jd{<*FC<li0(GB=OVfSlN{}^;?*WbP08*&Z9W?t@-X!;D9R@g6v4}!19TRcatA!nWmEM~C4sUiHK0FzTsDQ1PEW@~me^wXE0E4WEa->TD
sE^+%2dg#Briq!lw1iXpW0y=VE8O+I#kh)#pr8Sj@d_nrY5rV(X{;NI1Z`F5BN%~Ox~;K9On^-3SO)6<C|T!LB7pjizyvCSL2P>|W)qYCg1`}|
pJrQTTgH4tDM#e#06ypui%N(d?E}_tm><+8X_v0YA=v1%%cV&4P=sTad$t3&zvcD}ALb9N^YCTa->&C;99wgQ?3a6Oc6F{#%`-GtlI+HNy3ZNT
OEY|UVS(>Ez8|zay$WjH5)iekV)9o(U~pJ3=b{AhY7#VhW3SUz&0972{2rkB1?_4w4e7i*fQ-EuB<zid#HEW55VaOgm^|gE<70jI6SU8DAOMBo
>H}@ZM5gnpX(vNgW>uD${_{;j6))QlLItGpa%LA5P|7G_8kzvLAoQgenS?TNwg7K5mbNMF-7;`h7NA;gu-MH!i_-f7A5QxUP$<9j{E<#r$mz*_
l}$>rG+0U#7Rg?vY5tvq=nDt1Y{7<sN3z<wo4KEZ)0p0)1JM0FihguPVHRXG$uNx9N;_^3eDDK81lBAM*A?XvfvBMS1?9Gi=L2?jzd3b`+vq?+
j#Xb`Su>`VF~j}}fG4sZ0<#r7+t+~SDJeirTozF+ZM;zCjRT1Sp_@wF=fc$LUavxkeQ0<B+hnsJ9|f=|x9V=mLT26|Wi)LP3Yc9^3E{u#xg@oD
lnao36%T`IOB;ZaTiB(UIx-*=!#i7Wy(X@W+px_Yt`44aubao)CJ%;IPH*#ogn{F2qLK;yI=gvfDw%I{0%e>6`r<LJ+qdvF08WUNdI7jBIxdXD
zH##fP|1fyGeo|!rbWEJ&?_XAv>aFBz(*komS9?;3FmPy`0+XKgGs6Q%F%HyC3zt6DQd1g*1W(fkQeY~Bgk!CQa>ykFI5nO_<}Qqb$ao6f;L5$
R2dS#mc&>?pH4PD;d_mB;6$U0zbU8Ni_j1eJyhaXlH7)Nn-J=TfRGuGU_-)o#ZeHg9=|0l;`WjxWb|QJ+%H_<b?5<cY3_7D_ofl5q2LgA{xlH1
1=oxR8W5!$?N`$hdp+&~bj876icAIE(UP5Icf?|+IL6fBTn30Me2ko%iaD3zVyRm9@-ODwov9|=F7YJaa8(mqnb~=R%rAHmS4!Y@(nUH!uXBSy
+^++plQnA@(|L;n$`{@il40+iTCmSdY2Osy+(&jFjxSZU+Y&bnWrtxJ;ssLLZ%a=L<fYc`xl~RJ-AR<dgtbOMbl?6_g{_%Q52C8l`#9{pi!W8B
7&AwN-l+s|v7E0J>Gn5HW|D&Sg{^hTgPa<##%GpVez(;gW`^s~q57PzKYEHb+VYR3DgQiXlg(b+m`00E&-5E037D}QjkOZz@hIUJcJ8S`A8eM&
*7Swi40<|&H{^pe;!Sn7ECJ=>Gn{>cha_d)<-Pt64+XiwZQ!W)TxS9u9y{a)Z&Wm$>6;z`foEVoPRC%TK|Q&nNcSHutI)+NfG}E&03sm-(3EcA
ycL6vfMxEp&d_oT8rLVqvsto`afco6GDSuoP#hoMB~gVs=Gpo!lzQl}hxV~=2`JyNf)UVBl5uFOf+QLRw~M52@;XNUnUzqQvi?5RW5;qJ!0PJn
PJs?7_N6XgbJ1L<EFu)Fm@L}glhWMUX0Bz9dg%v|`u9BYV8*kFIO%*+VFzXJ+Z7|T&*sa$iCIuB6PDVpxJ$AUHlADxrF5^AdcGU#nIznl{*l2q
$&$%YD<{%DHsl;Fw^oXG5OS_K^KT~$G{qcMgV(ndihSQ<#47J-F3_|&gP=?-IK%o;H3We{?&!`$Zm!QvO{Bn9Kn+{k$Y-U}%;D<g8zQ*tixjgn
H~Z402`W?zP$`lHgrL;S2c5}#r&S+s4fnqRfAJQ)L<sb4E$0WiDRtTnXB)bpoIhqvFM%#JL0?w^QNd5_Y$ySn+Uo$p+6<q6Ppj$x{q#HR${;@*
qa)Gm_*}YQuFF7KX4E)=9pxWRqtylwwn!{G&w*1h5`2n$BxFGmRF=KbESApd7EA6vb}^}i^c+WsLf7yv|Bqfnl#U8;)V1C7Lw%tb1}nAf%+nbU
Kg?e2_hm^eJ&C?mUV2q%^kHT@z1dRJ=iwI8M?|I+4R9u`lKc>0VwIxe@xaYEZ(s3TPH~Kg;8E*)QvD7g#)@X?Tyy)+g1_(uBza5%l^F-mmd>@3
sJv{iGjd)40i||yV~^~+s)ll4y{ML1+voD$aWwR)i8r)6h>GRO_V%psLD;!NzS&Rzb#c}r$iHDA;q8@A-dd?Oul(((bp?e$;^>f6b4pVICM+Ix
3KDNZ0x7%5ptXA>HmxzR$#QfH5G_?)Ik7NxE2?V*ytsffTq=>A?mKkv9GQWrR|5~L43$e$ocE}aWyz7>0F@Rot^48dGaXyKx}}usbu}_qIaqcT
6q;KfGM#M)h>#~WO5pvK`eU4U?8~Z!Pcng1)4g8d9ZOYHgOPb}@;kUF4gvvhmU!(wJkMb*0`U)Ob$bf#yKYu(@$tQ?(WtpUTBx1Vp@f;9=atS@
KO9I27CR2X7bsxdL`M;p^am1HM;gM<v_^5M=?HtCuu)?0r=gc1Mk|}yi?0-rPDk=I#@R&HyFXyC2*TPTJiKG;SUd7FS6{A3ri!?4aG7jD;@%7r
##?dLo$ndh7Xx23%*z~LXW3598J;0C{wDRdNho9#V$q5rlDv*qTs%+YdN0R2MqmgM@Wyl8Kdj7(o#b#3@xhK-3?ZT0OhYgWgAg%jd+o_5?i_Q3
=uB#30_iaLD0>-qWKzs>G3U!$K|`NTFzz`*+`N4(jAa2tf`6W>=iLo`naY1Dub|eeqVDwUtP?}4@d?%wgarF^zGbx!O%dbZyi2%{+0njigcz`L
f<nwQ0@PNWr^@WqKX>Ov4AQ=GP<5@^uk>*$`y7{Z)Uvc^mKoMCMiGl24z0FW>i}I&{<q~NNe*n}$B?L+9Pc4aLdUbK)|=6vpt@CvxJTv}JjDJ^
bh`d&*H8*SiPN^RfYWYRSklEveS}QdCGO1tz-qh_QQA;Ar5It(tdinm9b>2_3Xm3$%1%=^dN^S}U@4~^na>Y}@O{~-C8NE4!zSq9TRQ*rj(moW
qh2}HW&X~dM{kjDRt20uH@ogNdg}B584KY6@`p?kuF`dkTdT!qLpa7Inb3#rf%8k4LO+qAwgk)-`7388<SNiSg|0CPWBDBdnAq%#3p4jr**uxb
TD<D#EZh(aDx1e^@?->4j8{%vO0C{)c{duhMCjxl*^qq%>0-88Hzi&fP$#$Yw1P+FieRaM=NAk9Es7Xm8Z!i;91JZ3+I1#gEPf&(_ya=kIuGgw
g8rm+qdIdfvw}O$rh`JNh*-<gFoQ+s73`GgKa5kZ9{N-#&f}&prgMM&Cx|?FbeI`Lr|NhPf6Ze^8x5hruZ@Q2Sqn8s+yx^NpMln@-Dq5!yGp~(
b3BF=lnq%LL-H|!;fw-;xG-awsj3f(>54FvREX=lgM9$cws=%2Z_4OU$-F_e3%+6F$|!@$k03holgxX^ZPG9#Fa!Km?coX1W$*<|ju#DS&`wLp
yk99+YyVIcfqinqYDu~Y(Q^4FFYgiQFSN!qJsn$I{E*rczmI#42#aZkz{$)E6{k(&sO{0Cpwv#O(KpH04Pq#M4vStHQ!eecNzEbY1;o-qI}lA@
>CyR2X2fq5Z5X3?3`|luzG8*Y<lc0P6efgFnu~y9F&bLC%k((vg;-3atUrDw^z=0aDMk@I^fJegw+k&<Cq}ou>|-r<5Yz?a%XWBxzF3E#CPW+`
LKYoyIBbqj!M4^UW382R-^hzL6<tiDXW6^_yn(NRl1O>q<Gag+0p&e3nwP&&ZH7PM)_s4RSu7XJI|72U(KJ<@2*<HNF0iR8?PE>Lm^M!X492iw
V2Z}Pa-jVfW)$qU_ya`PRj~`SV(=dj=%>SzP(cnF_P@<|k||n2C@q)Oh^Rg(Ip;H>32fe*avOz|+^8cwZ81t;Lu~(8tKBfn51?JFRvrYG_w@%+
^7un~Fp5dP;Qn>d)G5WzEKu~J*f}q$AyMzgBzT=A`X!oe_5>T}uh5{&0_odu#ws15VJcqbpN1m@K#z#l5+{ySJ<TpAAs+bq)EHir25`byoaz@Y
&QdhaW!Dbaoi!{j6|Y>H07SwaBv#YKTq^UXQ7n3Q%+j|}=x`)o-qpZ$4TB~45!SA@JY5_)+y*k}tfHL!|72M7&+6d9K*UMjGsQZXHOJw<oM_3|
kC);!7W511UYvi|BSjT(6~?#rEUPK+AkCwbvBC+OEM5v!qnzIoR)vM-%rxbY>k6DwG@_t42)s4sQ-cI-S|TklDzr_(#fP4z_VyTQ1pgl}!%Of+
$BnOBXz2@GOtg7w>24$dK3FN%0GJ<`9MOkYo1W9M#$HfgH=K#at)ceJSx;`82zjZ@tsK^o>>p>B)#<@4070!LO+U@3H_c6>`>p|%1|Flxc!a!)
dU+xN!VA=$i#FMA;W82#L-|MY6y=OHdYY>tv4lQ8j@4(lhnuhrjOWZJj2QuSs4EQ7n#gGAUW8xs>YQwWi%|JX2>KU_)eW3^9hM?5izrn;hi4pu
7t!u>xhTeg?^*d?m;I<T8D~sqZgZ507r8Y7-FR!iwBTvYL>lbgq8|FrP$|6knl=Ewn}!xm;BX{39yjcDQwA2~N%x9kEn=DV`Ncmer>D89O^$-A
t;V3lTTDacQHr;P1}=d-dqkndenE*M^j;=@*h2bxq?N@8s!?(K*!*(=-sh<&fXNqAeQQfnj*I4D!LjbsUb+<%zpA~Md_dL$V_f5vG~}!5sv#g&
k8eT-2<pL(-fZ{;UF<M94wo8Z`CWZ=HkgcQ6a|sQkd0RjNaY}PuFS77QvuH@=H|RYf}i(A1U%-ndr=Z5<4u?+dh#<!E*~bIyX>{1wOT~U@csAm
S~I*J(mo!M+%fGpZdcO9f7z)v8&9`0>(>joR<=hBCau(onC!Kv+rR@4oJ8cz9Fpk!o4t0vpJ(GBo=zww3w}2cvm@xuTn4gY^Eomy!V@QxV4QU(
5ppu8!OgouH*)$CYIxkismN_V3^xGY8}lXol0RXTHPkRNW2uRt3$L}I)nbFhW5utk$Dly;iO_r^5wCDm60W9}_4`V?h%1Xy&r(e9zjP~`AU`oX
+1v~5>lZ{Ojg^DK7JkbMJ(YOzsOPl*C2DU(>_>{Q#CQ(A^Wbhr;NEZ9#l)h^*EMh<MdeRZtK(`A5otEs7?DZ|n!hS-R9g@lxuLTX={D27#5<0P
9t(2X(`U=3RufAP5wFI%dcL|xPr7+9YB`jsLk<U_eO3zM66q_#Og@9M-4xQ_6(7$3BjYA8;xQS90g&>=ndY$nqG;Gl6z{9wtLqk3mGmeUnnM}>
V$`+1cWlgka|THyO2Wg;2}KQx;{>DemRhc`j>oMFgxN}3yy$Nry?&d$iLunEcwO@tMkvC!E6c{p3oLa~BrrJ=AG4v__P&vHM`-Ern6<;h#vRdo
wq8P4@e2Q}zE0@{5WhU%0Pjvl*NFAdG`7B)L&D#2`b1eZ<2)7qXsLS(QO(*_Hj1y8-!!c)97ij_`yUBH?tYx5wmnqs2VyjiCpn#a8NLgYDliN7
!EkcM&TgZ9q;U>rgmexm1gNGNk;A>=XH!*G2dy6CQ)nHS_;y%7i%A^qI7aJUCrMkOoI61fuWz;0^a~z5KJU!3>K<V~5zBMkj+lzet>OFOJE&@s
I>w698{AayiIaLv$|#OJ`Pl2T+FBv(0Hdoamx<L_Rgc~d>kf!WRY#=HcwYf=dW@Wh_bkYv`zYI+hOiA^>vHyE;)<~e9HE6cte7Wun>1A!+H$k2
FnI6TGM~E9oz!Z{W)TacGOcbhw%7-X#a2&(U0ffYc0`M8hI)v!$|qz<I!=@$Ph1P)^MUp^%2~;jc_AKK5VGW#c2Q40Z3R{Ls<!C1aGKJ5J5JGn
o@Qw^44Woc5_1W@qO3RB$y(d}r%SH+xC3{b96qOZaYJ(DR#pS*B`U8k9Q3YJ@9B#Kx{3r~!0A^QobCU{m0BxvkaIPt_2&Mk{x_*Zl+I?T8qwyi
vXjE)ZD*zfI=vNovAbdRD5ACIT>VfY+UvlDAP*J^4NChY1~Y6hW7;lJI@>NVN{1#UA%AfG8i2|(r@y$T8}^^oOBi*!z9A5#kEr`%eFOAtvYCz)
WQ?BOdDC)d?t;^K#UBl>N!eva)bEz~_0B*XY*W?sxth)}M+9shn`H!fQix%3PcA}Kws)KxQMfzJC(~X0p-y|KrMu$gPoomHWNf-E7PemR$DXDh
6-8kA`B{^QII19Y%{zrE5Q0dD>qs!tk4vvqMkrM|Kc7*JUsw-22f3XPijeUMo*AC8@>yS2VjGM9hciY<B;ZC#85{4#2y>amnV~P8`&DU(gx;US
z8qIW-~dfEJgHYEBjk_VJ9!j6+*LJB=AJgNzEO2GViq~?ncg>QhK$rO70-f(NlZ>OgB4d0Nc`9U)Maaj;aGIJNa~E2)+Z`%a9u_3_wCZD3Yop@
^r#m8#&~;#82xtgVd(b-<%IZD1>)t~(6XpX3AQ|tNND}XzJ*xz>SStbDC}yLYxJ=cJ7ld-O=b^24_qdjJ<X+1n9ZL(@P*l4acKoe<*65MtWZ*S
nmk>=dfn;XG96Ipee1%FUTPn{_xAPb#%ESXQ%7h!f26-2n6b>BsByfr*Bq_jdQ&X-c7G(YyP^@}#Ux0+J5vjl$gDSEBtL}JmQpeo8w5JA)~2Qh
<M(cu;Z#*H!y#Th4_n}n9_iSVu}QE*nRuNA9r_hXkMj^UxxHFAK&b2bKj}v-C)$}|3$n<dTLf{YtC<i*^>k}l`{I-;&*BXv17<UxeQ`%ZjR5iz
`j+ybYLNSOtUgM@bU3yza3C&~Q*}yfDxft6$1`EQ1eq%Lr-azGoB_5rBvWtKi>C@Q`lbp-<!4GQyI|B$&zTSP|23B$od_>(jTGpH+RtD8(m)-?
!<~iC+;tP7!uASMR){JgT7EPF5k_(!=P|ohg@C?VzmSaSRPp=2$l=lQs_S0T?i=?c4l)GNtC`U>$Sry{R57fK|2IbOwE{j7yN5swN;c=)lB~I?
obFiL$c6D}Q;PvF1!mdpcMNi2u*xR0lPyA11a235VdeRw>wJVwwQ!}&Q64NWGDFtFSENu1(l+4Mv?};0wMmn2Y@F84(3X-SHRIGAn~Ofdub|M7
$P{UsasH+-_v%N;>a6ROJK%=WyKUhrHnw4!9-8$UKZOv9l=<xQ1*g<aqgHKTWD(;j$SF!VBzIXTqZ%yyr5V6eanm>S;FCtoAutFlf6n<?0ILUw
Zbr=J80!wo>G7S)+wHNGrgP9R*=*_~b1rho8jz#NyhEm}%9O2%06~xi9!XCrEHhTNdH4628_NBa>R>~&{N`abS&0kJr{F2<eYz(pw5w!JaK4@v
A54YE5E;c-QX9`?;`uSCj0Z^+!j{Q_Tn}>ed5Ak%95uOBpI&Tgbh-97+HG;=q6xBOqk~R-c-x<0Y|HfNHQM&U_PjfLOJ;l@G5VqZo^^VrI~3z{
NlO8Q@cZ21&z>t9@gv@Ce*ac~g7;S@M?v1G7aLc(41siBv{T7C3|u1|G@NB9r~k6H&?#%?Z;%bXoqjZ)?dhkCs)18`EQm0KCmYKVNar}olQW08
BF)62|9%U{HpBDmP7aC#0Q&6*{v)~mDj+N}>2UV0*IS~-?`<nOHj8av(Sxx-GRs|sWd16z7M3up1R*<zVcwSjLUopD6_|Tr;Tyn0%dT~U^rNVe
)ya&HF!P0L%W@LYk#;lS9*42Tgq8bgZ?og*8lKtYX$_gwXZ!xpu9Fqd`to=WZejocUd@*jAdd^y00Dsf0f2!9gAG%{vBYQl0ssI200dcD
"""

# ==================== Stage 2 Data: 4x4 ALL-Sz Staggered-Field Dual at h = 9/20 ====================
H_FIELD_NUM = 9
H_FIELD_DEN = 20
TH_DEN = 1000000
TH_INTS = [
    -16177, 90278, -67930, 77184, 86354, 103378, 73612, -3509, 40026, -101928,
    -232172, 112936, 51655, 36815, 16239, -83975, 0, 10013, 10013, 90590,
    50355, 63328, -23667, 0, 50355, -23667, -158022, 46433, -25625, -16195,
    23647, -29425, 2711, 45661, 46174, 86703, -11512, -188202, -36150, 134382,
    -189137, 22829, -41225, 97981, -49951, -119893, 1796, -5548, 38737, 52225,
    12615, -5073, 14773, -6360, -47162, -44699, -39323, 16048, 16048, -93370,
    -244265, 507543, -128278, 259140, 382899, -64169, -6038, -2000, -27410, -4316,
    122403, 14760, -55365, 15843, -128491, 184003, 363737, -67037, -131, -2433,
    -75286, 11101, 249388, 38834, -93900, 16764
]

# ==================== Exact Fraction Linear Algebra & Higham Error Helpers ====================

def frac_mat_mul(A, B):
    m, k, n = len(A), len(B), len(B[0])
    out = [[F0] * n for _ in range(m)]
    for i in range(m):
        rowA = A[i]
        for t in range(k):
            a = rowA[t]
            if a != 0:
                rowB = B[t]
                rowO = out[i]
                for j in range(n):
                    b = rowB[j]
                    if b != 0:
                        rowO[j] += a * b
    return out


def frac_mat_T(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def fkron(A, B):
    ma, na = len(A), len(A[0])
    mb, nb = len(B), len(B[0])
    out = [[F0] * (na * nb) for _ in range(ma * mb)]
    for i in range(ma):
        for j in range(na):
            aij = A[i][j]
            if aij == 0:
                continue
            for p in range(mb):
                for q in range(nb):
                    out[i * mb + p][j * nb + q] = aij * B[p][q]
    return out


def ftrace_prod(A, B):
    n = len(A)
    s = F0
    for i in range(n):
        rowA = A[i]
        for j in range(n):
            a = rowA[j]
            if a != 0:
                b = B[j][i]
                if b != 0:
                    s += a * b
    return s


def frob_upper(A):
    A = np.asarray(A, dtype=np.float64)
    assert np.all(np.isfinite(A))
    n = A.size
    if A.ndim == 2:
        s = float(np.einsum("ij,ij->", A, A))
    else:
        s = float(np.dot(A.ravel(), A.ravel()))
    assert (n + 1) * U_EPS < 0.01
    gamma_n = ((n + 1) * U_EPS) / (1.0 - (n + 1) * U_EPS)
    s_hi = ((s + (n + 4) * ETA_SUB) / (1.0 - gamma_n)) * (1.0 + 1e-11)
    return math.sqrt(s_hi) * (1.0 + 4.0 * U_EPS)


def matmul_with_frob_err(A, B):
    m, k = A.shape
    k2, n = B.shape
    assert k == k2 and k <= 65536
    C = A @ B
    assert np.all(np.isfinite(C)) and max(abs(float(C.min())), abs(float(C.max()))) < 1e100
    gamma_k = (k * U_EPS) / (1.0 - k * U_EPS)
    err_f = (1.0 + 1e-9) * gamma_k * frob_upper(A) * frob_upper(B) + (k * math.sqrt(m * n) + 1.0) * ETA_SUB
    return C, err_f


# ==================== Stage 1: Exact Cayley Seam Gate & MPS Energy Upper Bound ====================

I2_F = [[F1, F0], [F0, F1]]
SX_F = [[F0, FH], [FH, F0]]
ISY_F = [[F0, FH], [-FH, F0]]
SZ_F = [[FH, F0], [F0, -FH]]


def build_exact_givens_Us(t_num, t_den):
    t = Fraction(t_num, t_den)
    c = (F1 - t * t) / (F1 + t * t)
    s = (2 * t) / (F1 + t * t)
    Ue = [
        [F1, F0, F0, F0],
        [F0, c, -s, F0],
        [F0, s,  c, F0],
        [F0, F0, F0, F1],
    ]
    Uo = frac_mat_T(Ue)
    I4 = [[F1 if i == j else F0 for j in range(4)] for i in range(4)]
    assert frac_mat_mul(frac_mat_T(Ue), Ue) == I4
    assert frac_mat_mul(frac_mat_T(Uo), Uo) == I4
    return [Ue, Uo]


def exact_real_1site_basis():
    return [
        [[FH, F0], [F0, FH]],
        [[F0, F1], [F1, F0]],
        [[F1, F0], [F0, -F1]],
    ]


def exact_real_2site_basis():
    F4 = Fraction(4)
    F14 = Fraction(1, 4)
    def sc(c, M):
        return [[c * x for x in row] for row in M]
    return [
        sc(F14, fkron(I2_F, I2_F)),
        fkron(SX_F, I2_F),
        fkron(SZ_F, I2_F),
        fkron(I2_F, SX_F),
        fkron(I2_F, SZ_F),
        sc(F4, fkron(SX_F, SX_F)),
        sc(F4, fkron(SX_F, SZ_F)),
        sc(F4, fkron(SZ_F, SX_F)),
        sc(F4, fkron(SZ_F, SZ_F)),
        sc(-F4, fkron(ISY_F, ISY_F)),
    ]


def build_exact_gate_tables(Us):
    B1 = exact_real_1site_basis()
    B2 = exact_real_2site_basis()
    H_ab = [[F0] * 4 for _ in range(4)]
    for term, sgn in ((fkron(SX_F, SX_F), F1), (fkron(SZ_F, SZ_F), F1), (fkron(ISY_F, ISY_F), -F1)):
        for i in range(4):
            for j in range(4):
                H_ab[i][j] += sgn * term[i][j]

    Q_vert = []
    for s in range(2):
        U = Us[s]
        UH = frac_mat_mul(frac_mat_T(U), frac_mat_mul(H_ab, U))
        Q_vert.append([[ftrace_prod(UH, fkron(B1[p], B1[q])) for q in range(3)] for p in range(3)])

    def build_1g_table(U, mode):
        U8 = [[F0] * 8 for _ in range(8)]
        for i in range(8):
            iu, iv, ip = (i >> 2) & 1, (i >> 1) & 1, i & 1
            for j in range(8):
                ju, jv, jp = (j >> 2) & 1, (j >> 1) & 1, j & 1
                if mode == "a_v":
                    if iu == ju:
                        U8[i][j] = U[2 * iv + ip][2 * jv + jp]
                elif mode == "b_u":
                    if iv == jv:
                        U8[i][j] = U[2 * ip + iu][2 * jp + ju]
                else:
                    raise ValueError(mode)
        H8 = fkron(H_ab, I2_F)
        UH8 = frac_mat_mul(frac_mat_T(U8), frac_mat_mul(H8, U8))
        return [[ftrace_prod(UH8, fkron(B2[q], B1[r])) for q in range(10)] for r in range(3)]

    Q_1g = {
        "a_v": [build_1g_table(Us[s], "a_v") for s in range(2)],
        "b_u": [build_1g_table(Us[s], "b_u") for s in range(2)],
    }

    H_ops = {}
    for kind, (q1, q2) in (("top", (0, 1)), ("bot", (2, 3))):
        H16 = [[F0] * 16 for _ in range(16)]
        for op, sgn in ((SX_F, F1), (SZ_F, F1), (ISY_F, -F1)):
            f4 = [I2_F, I2_F, I2_F, I2_F]
            f4[q1] = op
            f4[q2] = op
            M = fkron(fkron(f4[0], f4[1]), fkron(f4[2], f4[3]))
            for i in range(16):
                for j in range(16):
                    H16[i][j] += sgn * M[i][j]
        H_ops[kind] = H16

    Q_2g = {"top": {}, "bot": {}}
    for s1 in range(2):
        s2 = 1 - s1
        U1, U2 = Us[s1], Us[s2]
        U12 = [[F0] * 16 for _ in range(16)]
        for i in range(16):
            ia1, ia2, ib1, ib2 = (i >> 3) & 1, (i >> 2) & 1, (i >> 1) & 1, i & 1
            for j in range(16):
                ja1, ja2, jb1, jb2 = (j >> 3) & 1, (j >> 2) & 1, (j >> 1) & 1, j & 1
                v1 = U1[2 * ia1 + ib1][2 * ja1 + jb1]
                if v1 != 0:
                    v2 = U2[2 * ia2 + ib2][2 * ja2 + jb2]
                    if v2 != 0:
                        U12[i][j] = v1 * v2
        U12T = frac_mat_T(U12)
        for kind in ("top", "bot"):
            UH = frac_mat_mul(U12T, frac_mat_mul(H_ops[kind], U12))
            Q_2g[kind][(s1, s2)] = [
                [ftrace_prod(UH, fkron(B2[p], B2[q])) for q in range(10)] for p in range(10)
            ]
    return Q_vert, Q_1g, Q_2g


def op_norm_transfer_bound(m0, m1):
    dl, dr = m0.shape
    g0, e0 = matmul_with_frob_err(m0.T, m0)
    g1, e1 = matmul_with_frob_err(m1.T, m1)
    G = g0 + g1
    e_G = e0 + e1 + U_EPS * frob_upper(G) + dr * ETA_SUB
    if dr == 1:
        return (abs(float(G[0, 0])) + e_G) * (1.0 + 1e-12)
    G_sym = 0.5 * (G + G.T)
    e_G = e_G + frob_upper(G - G_sym) + U_EPS * frob_upper(G_sym) + dr * ETA_SUB
    w, Q = np.linalg.eigh(G_sym)
    QtQ, e_qtq = matmul_with_frob_err(Q.T, Q)
    D_q = QtQ - np.eye(dr)
    e_Q = frob_upper(D_q) + e_qtq + U_EPS * frob_upper(D_q) + dr * ETA_SUB
    assert e_Q < 0.01
    GQ, e_gq = matmul_with_frob_err(G_sym, Q)
    QtGQ, e_qtgq = matmul_with_frob_err(Q.T, GQ)
    e_tot_gq = frob_upper(Q) * e_gq + e_qtgq
    D_w = QtGQ - np.diag(w)
    e_D = frob_upper(D_w) + e_tot_gq + U_EPS * frob_upper(D_w) + dr * ETA_SUB
    wmax = float(np.max(w))
    c_hi = ((wmax + e_D) / (1.0 - e_Q) + e_G) * (1.0 + 1e-11)
    assert c_hi > 0.0 and math.isfinite(c_hi)
    return c_hi


def step_left_spec(L_hat, err2, m0, m1, c_k, op_left="I"):
    if op_left in ("I", "Sz"):
        t0, e0a = matmul_with_frob_err(L_hat, m0)
        p0, e0b = matmul_with_frob_err(m0.T, t0)
        t1, e1a = matmul_with_frob_err(L_hat, m1)
        p1, e1b = matmul_with_frob_err(m1.T, t1)
        if op_left == "I":
            out = p0 + p1
            loc = frob_upper(m0) * e0a + e0b + frob_upper(m1) * e1a + e1b + U_EPS * frob_upper(out) + out.size * ETA_SUB
            return out, (1.0 + 1e-11) * (c_k * err2 + loc) + ETA_SUB
        diff = p0 - p1
        out = 0.5 * diff
        loc = 0.5 * (frob_upper(m0) * e0a + e0b + frob_upper(m1) * e1a + e1b + U_EPS * frob_upper(diff) + diff.size * ETA_SUB)
        return out, (1.0 + 1e-11) * (0.5 * c_k * err2 + loc) + ETA_SUB
    if op_left in ("Sx", "iSy"):
        t01, e01a = matmul_with_frob_err(L_hat, m1)
        p01, e01b = matmul_with_frob_err(m0.T, t01)
        t10, e10a = matmul_with_frob_err(L_hat, m0)
        p10, e10b = matmul_with_frob_err(m1.T, t10)
        comb = (p01 + p10) if op_left == "Sx" else (p01 - p10)
        out = 0.5 * comb
        loc = 0.5 * (frob_upper(m0) * e01a + e01b + frob_upper(m1) * e10a + e10b + U_EPS * frob_upper(comb) + comb.size * ETA_SUB)
        return out, (1.0 + 1e-11) * (c_k * err2 + loc) + ETA_SUB
    raise ValueError(op_left)


def step_right_trace(R_hat, err1, m0, m1, c_k):
    dl = m0.shape[0]
    t0, e0a = matmul_with_frob_err(m0, R_hat)
    p0, e0b = matmul_with_frob_err(t0, m0.T)
    t1, e1a = matmul_with_frob_err(m1, R_hat)
    p1, e1b = matmul_with_frob_err(t1, m1.T)
    out = p0 + p1
    loc_f = frob_upper(m0) * e0a + e0b + frob_upper(m1) * e1a + e1b + U_EPS * frob_upper(out) + out.size * ETA_SUB
    loc_1 = math.sqrt(float(dl)) * (1.0 + 4.0 * U_EPS) * loc_f
    return out, (1.0 + 1e-11) * (c_k * err1 + loc_1) + ETA_SUB


def inner_spec_trace_err(A_hat, err2_A, R_hat, err1_R):
    d = A_hat.shape[0]
    n = A_hat.size
    val_arr, e_dot = matmul_with_frob_err(A_hat.reshape(1, n), R_hat.reshape(n, 1))
    val = float(val_arr[0, 0])
    nrmA = frob_upper(A_hat)
    nrmR1 = math.sqrt(float(d)) * (1.0 + 4.0 * U_EPS) * frob_upper(R_hat)
    err = (1.0 + 1e-11) * (nrmA * err1_R + nrmR1 * err2_A + err2_A * err1_R + e_dot) + ETA_SUB
    return val, err


def run_exact_8q_self_test(Us, Q_vert, Q_1g, Q_2g):
    T_int = [
        ([[3, -1]], [[2, 4]]),
        ([[1, -2], [3, 1]], [[-1, 2], [2, -3]]),
        ([[2, 1], [-1, 3]], [[1, -2], [3, 1]]),
        ([[2], [-1]], [[-3], [2]]),
    ]
    psi = [F0] * 16
    for bits in range(16):
        s = [(bits >> (3 - k)) & 1 for k in range(4)]
        M = [[Fraction(T_int[0][s[0]][0][j], 4) for j in range(2)]]
        for k in range(1, 4):
            Ak = [[Fraction(x, 4) for x in row] for row in T_int[k][s[k]]]
            M = frac_mat_mul(M, Ak)
        psi[bits] = M[0][0]
    Z_ex = sum(x * x for x in psi)
    assert Z_ex > 0

    def ex_1(site, op):
        num = F0
        for b in range(16):
            sb = (b >> (3 - site)) & 1
            for tb in range(2):
                c = op[sb][tb]
                if c != 0:
                    num += psi[b] * c * psi[b ^ ((sb ^ tb) << (3 - site))]
        return num / Z_ex

    def ex_2(u, v, opu, opv, sgn=F1):
        num = F0
        for b in range(16):
            su, sv = (b >> (3 - u)) & 1, (b >> (3 - v)) & 1
            for tu in range(2):
                cu = opu[su][tu]
                if cu == 0:
                    continue
                for tv in range(2):
                    cv = opv[sv][tv]
                    if cv != 0:
                        b2 = b ^ ((su ^ tu) << (3 - u)) ^ ((sv ^ tv) << (3 - v))
                        num += sgn * psi[b] * cu * cv * psi[b2]
        return num / Z_ex

    get_v1 = lambda u: [F1, ex_1(u, SX_F), ex_1(u, SZ_F)]
    get_v2 = lambda u, v: [
        F1, ex_1(u, SX_F), ex_1(u, SZ_F), ex_1(v, SX_F), ex_1(v, SZ_F),
        ex_2(u, v, SX_F, SX_F), ex_2(u, v, SX_F, SZ_F),
        ex_2(u, v, SZ_F, SX_F), ex_2(u, v, SZ_F, SZ_F),
        ex_2(u, v, ISY_F, ISY_F, -F1),
    ]
    bilin = lambda x, Q, y: sum(x[i] * Q[i][j] * y[j] for i in range(len(x)) for j in range(len(y)))

    phi = [psi[i] * psi[j] for i in range(16) for j in range(16)]
    Z2 = Z_ex * Z_ex

    def apply_2q(vec, U, q1, q2):
        out = [F0] * 256
        s1, s2 = 7 - q1, 7 - q2
        for b in range(256):
            v = vec[b]
            if v == 0:
                continue
            b1, b2 = (b >> s1) & 1, (b >> s2) & 1
            col = 2 * b1 + b2
            base = b & ~((1 << s1) | (1 << s2))
            for r1 in range(2):
                for r2 in range(2):
                    c = U[2 * r1 + r2][col]
                    if c != 0:
                        out[base | (r1 << s1) | (r2 << s2)] += c * v
        return out

    phi_d = apply_2q(apply_2q(phi, Us[0], 1, 4), Us[1], 3, 6)
    assert sum(x * x for x in phi_d) == Z2

    def exact_8q_bond(q1, q2):
        s1, s2 = 7 - q1, 7 - q2
        num = F0
        for op, sgn in ((SX_F, F1), (SZ_F, F1), (ISY_F, -F1)):
            for b in range(256):
                vb = phi_d[b]
                if vb == 0:
                    continue
                b1, b2 = (b >> s1) & 1, (b >> s2) & 1
                for t1 in range(2):
                    c1 = op[b1][t1]
                    if c1 == 0:
                        continue
                    for t2 in range(2):
                        c2 = op[b2][t2]
                        if c2 != 0:
                            num += sgn * vb * c1 * c2 * phi_d[b ^ ((b1 ^ t1) << s1) ^ ((b2 ^ t2) << s2)]
        return num / Z2

    assert exact_8q_bond(1, 4) == bilin(get_v1(1), Q_vert[0], get_v1(0))
    assert exact_8q_bond(3, 6) == bilin(get_v1(3), Q_vert[1], get_v1(2))
    assert exact_8q_bond(0, 1) == bilin(get_v1(0), Q_1g["a_v"][0], get_v2(0, 1))
    assert exact_8q_bond(4, 5) == bilin(get_v1(1), Q_1g["b_u"][0], get_v2(0, 1))
    assert exact_8q_bond(1, 3) == bilin(get_v2(1, 3), Q_2g["top"][(0, 1)], get_v2(0, 2))
    assert exact_8q_bond(4, 6) == bilin(get_v2(1, 3), Q_2g["bot"][(0, 1)], get_v2(0, 2))

    A4 = [(np.array(m0, dtype=np.float64) / 4.0, np.array(m1, dtype=np.float64) / 4.0) for m0, m1 in T_int]
    c4 = [op_norm_transfer_bound(m0, m1) for m0, m1 in A4]
    L4 = [(np.ones((1, 1)), 0.0)]
    for k in range(4):
        L4.append(step_left_spec(L4[-1][0], L4[-1][1], A4[k][0], A4[k][1], c4[k], "I"))
    R4 = [None] * 5
    R4[4] = (np.ones((1, 1)), 0.0)
    for k in range(3, -1, -1):
        R4[k] = step_right_trace(R4[k + 1][0], R4[k + 1][1], A4[k][0], A4[k][1], c4[k])
    z_hat, z_err = float(L4[4][0][0, 0]), L4[4][1]
    assert Fraction(z_hat) - Fraction(z_err) <= Z_ex <= Fraction(z_hat) + Fraction(z_err)
    for op_name, op_F in (("Sx", SX_F), ("Sz", SZ_F)):
        for k in range(4):
            E_h, E_e = step_left_spec(L4[k][0], L4[k][1], A4[k][0], A4[k][1], c4[k], op_name)
            v_h, v_e = inner_spec_trace_err(E_h, E_e, R4[k + 1][0], R4[k + 1][1])
            exact_num = ex_1(k, op_F) * Z_ex
            assert Fraction(v_h) - Fraction(v_e) <= exact_num <= Fraction(v_h) + Fraction(v_e)


def decode_and_reorthogonalize_mps_1col():
    """
    Decode the quantized 1-column MPS cell and re-orthonormalize each site via QR
    so that the actual variational state evaluated has exact left-canonical transfer norm
    ||M0^T M0 + M1^T M1||_2 <= 1 + 1e-13 (keeping Higham error < 1e-9 even at L_x = 1500!).
    Note: ANY real finite MPS is a mathematically valid variational quantum state.
    """
    raw = lzma.decompress(base64.b85decode("".join(MPS_BLOB.split()).encode("ascii")))
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / float(1 << SCALE_BITS)
    cell_raw = []
    off = 0
    sz = CHI * CHI
    for _ in range(W_STRIP):
        m0 = arr[off:off + sz].reshape(CHI, CHI).copy()
        off += sz
        m1 = arr[off:off + sz].reshape(CHI, CHI).copy()
        off += sz
        cell_raw.append((m0, m1))
    v_cap = arr[off:off + CHI].reshape(CHI, 1).copy()
    assert off + CHI == arr.size

    # Re-orthonormalize sites 0..W_STRIP-1 via polar/QR (using sign-fixed QR so R ~ I!)
    cell1 = []
    R_prev = np.eye(CHI, dtype=np.float64)
    for k in range(W_STRIP):
        m0 = R_prev @ cell_raw[k][0]
        m1 = R_prev @ cell_raw[k][1]
        Q, R = np.linalg.qr(np.vstack([m0, m1]), mode="reduced")
        # Fix diagonal signs of R to be positive so R is close to +I
        sgn = np.where(np.diag(R) < 0.0, -1.0, 1.0)
        Q = Q * sgn[None, :]
        R = sgn[:, None] * R
        cell1.append((Q[:CHI, :].copy(), Q[CHI:, :].copy()))
        R_prev = R
    return cell1, v_cap


def scalar_ratio_bounds(num_hat, num_err, z_lo, z_hi):
    assert z_lo > 0.0 and z_hi >= z_lo
    n_lo = num_hat - num_err
    n_hi = num_hat + num_err
    q_lo = (n_lo / z_hi) if n_lo >= 0.0 else (n_lo / z_lo)
    q_hi = (n_hi / z_lo) if n_hi >= 0.0 else (n_hi / z_hi)
    r_lo = q_lo - 8.0 * U_EPS * abs(q_lo) - 8.0 * ETA_SUB
    r_hi = q_hi + 8.0 * U_EPS * abs(q_hi) + 8.0 * ETA_SUB
    mid = 0.5 * (r_lo + r_hi)
    rad = 0.5 * (r_hi - r_lo) + 8.0 * U_EPS * (abs(r_lo) + abs(r_hi)) + 8.0 * ETA_SUB
    return mid, rad


def eval_bilin_bound(x_hat, x_rad, Q_f, Q_abs, y_hat, y_rad):
    m, n = Q_f.shape
    Qy = Q_f @ y_hat
    val_hat = float(np.dot(x_hat, Qy))
    abs_x = np.abs(x_hat)
    abs_y = np.abs(y_hat)
    err_data = float(np.dot(x_rad, Q_abs @ abs_y) + np.dot(abs_x, Q_abs @ y_rad) + np.dot(x_rad, Q_abs @ y_rad))
    fl_err = (2.0 * (m + n + 4) * U_EPS) * float(np.dot(abs_x + x_rad, Q_abs @ (abs_y + y_rad))) + (m * n + 4) * ETA_SUB
    return val_hat, (1.0 + 1e-11) * (err_data + fl_err) + ETA_SUB


def certify_e0_upper_bound():
    Us = build_exact_givens_Us(GIVENS_T_NUM, GIVENS_T_DEN)
    Q_vert, Q_1g, Q_2g = build_exact_gate_tables(Us)
    run_exact_8q_self_test(Us, Q_vert, Q_1g, Q_2g)

    def to_f64_pair(Q):
        Qf = np.array([[float(x) for x in row] for row in Q], dtype=np.float64)
        Qerr = np.zeros_like(Qf)
        for i in range(len(Q)):
            for j in range(len(Q[0])):
                Qerr[i, j] = float(abs(Q[i][j] - Fraction(float(Qf[i, j])))) + ETA_SUB
        return Qf, np.abs(Qf) + Qerr, Qerr

    Qv_f = [to_f64_pair(Q) for Q in Q_vert]
    Q1_f = {mode: [to_f64_pair(Q) for Q in Q_1g[mode]] for mode in ("a_v", "b_u")}
    Q2_f = {kind: {k: to_f64_pair(Q) for k, Q in Q_2g[kind].items()} for kind in ("top", "bot")}

    cell1, v_cap = decode_and_reorthogonalize_mps_1col()
    cell2 = cell1 + [(m1, m0) for m0, m1 in cell1]
    L_x = 2 * N_PAIRS
    N_sites = W_STRIP * L_x

    c_cell = [op_norm_transfer_bound(m0, m1) for m0, m1 in cell2]
    A_first = (v_cap.T @ cell2[0][0], v_cap.T @ cell2[0][1])
    A_last = (cell2[-1][0] @ v_cap, cell2[-1][1] @ v_cap)
    c_first = op_norm_transfer_bound(A_first[0], A_first[1])
    c_last = op_norm_transfer_bound(A_last[0], A_last[1])

    def site_mats(k):
        if k == 0:
            return A_first[0], A_first[1], c_first
        if k == N_sites - 1:
            return A_last[0], A_last[1], c_last
        m0, m1 = cell2[k % (2 * W_STRIP)]
        return m0, m1, c_cell[k % (2 * W_STRIP)]

    # Low-memory streaming sweep: save R_env only at column boundaries (~49 MB instead of 600 MB!)
    L_cur = (np.ones((1, 1)), 0.0)
    for k in range(N_sites):
        m0, m1, ck = site_mats(k)
        L_cur = step_left_spec(L_cur[0], L_cur[1], m0, m1, ck, "I")

    z_hat = float(L_cur[0][0, 0])
    z_err = L_cur[1]
    z_lo = z_hat - z_err
    z_hi = z_hat + z_err
    assert z_lo > 0.0 and z_err / z_lo < 1e-6, f"Norm error too large: z_hat={z_hat}, z_err={z_err}"

    R_col = [None] * (L_x + 1)
    R_cur = (np.ones((1, 1)), 0.0)
    R_col[L_x] = R_cur
    for c in range(L_x - 1, -1, -1):
        for r in range(W_STRIP - 1, -1, -1):
            k = c * W_STRIP + r
            m0, m1, ck = site_mats(k)
            R_cur = step_right_trace(R_cur[0], R_cur[1], m0, m1, ck)
        R_col[c] = R_cur

    v1_hat = np.zeros((N_sites, 3), dtype=np.float64)
    v1_rad = np.zeros((N_sites, 3), dtype=np.float64)
    v1_hat[:, 0] = 1.0
    v1_done = [False] * L_x

    def add_bilin_with_qerr(x_h, x_r, Q_tup, y_h, y_r):
        Qf, Qabs, Qerr = Q_tup
        val, err = eval_bilin_bound(x_h, x_r, Qf, Qabs, y_h, y_r)
        q_extra = float(np.dot(np.abs(x_h) + x_r, Qerr @ (np.abs(y_h) + y_r)))
        return val, err + (1.0 + 1e-11) * q_extra + ETA_SUB

    E_sum_f = F0
    E_err_f = F0

    def accum(val, err):
        nonlocal E_sum_f, E_err_f
        E_sum_f += Fraction(val)
        E_err_f += Fraction(err)

    # Maintain 2-column sliding window of L_env and R_env (only <= 13 matrices live at any time!)
    L_col_start = (np.ones((1, 1)), 0.0)
    L_win = [L_col_start]
    for k in range(min(2 * W_STRIP, N_sites)):
        m0, m1, ck = site_mats(k)
        L_win.append(step_left_spec(L_win[-1][0], L_win[-1][1], m0, m1, ck, "I"))

    for c in range(L_x):
        base = c * W_STRIP
        c_end = min(c + 2, L_x)
        win_len = (c_end - c) * W_STRIP
        # Reconstruct R_win[0..win_len] backward from R_col[c_end]
        R_win = [None] * (win_len + 1)
        R_win[win_len] = R_col[c_end]
        for off in range(win_len - 1, -1, -1):
            k = base + off
            m0, m1, ck = site_mats(k)
            R_win[off] = step_right_trace(R_win[off + 1][0], R_win[off + 1][1], m0, m1, ck)

        # Ensure 1-site expectations v1_hat/v1_rad are computed for columns in window
        for cc in range(c, c_end):
            if not v1_done[cc]:
                for r in range(W_STRIP):
                    k = cc * W_STRIP + r
                    off = k - base
                    m0, m1, ck = site_mats(k)
                    Lh, Le = L_win[off]
                    Rh, Re = R_win[off + 1]
                    for idx_op, op_name in ((1, "Sx"), (2, "Sz")):
                        Eh, Ee = step_left_spec(Lh, Le, m0, m1, ck, op_name)
                        vh, ve = inner_spec_trace_err(Eh, Ee, Rh, Re)
                        mid, rad = scalar_ratio_bounds(vh, ve, z_lo, z_hi)
                        v1_hat[k, idx_op] = mid
                        v1_rad[k, idx_op] = rad
                v1_done[cc] = True

        def compute_v2_win(u, v):
            assert base <= u < v < base + win_len
            m0u, m1u, cku = site_mats(u)
            m0v, m1v, ckv = site_mats(v)
            Lu_h, Lu_e = L_win[u - base]
            Rv_h, Rv_e = R_win[v - base + 1]
            Ex_h, Ex_e = step_left_spec(Lu_h, Lu_e, m0u, m1u, cku, "Sx")
            Eiy_h, Eiy_e = step_left_spec(Lu_h, Lu_e, m0u, m1u, cku, "iSy")
            Ez_h, Ez_e = step_left_spec(Lu_h, Lu_e, m0u, m1u, cku, "Sz")
            for k in range(u + 1, v):
                m0k, m1k, ckk = site_mats(k)
                Ex_h, Ex_e = step_left_spec(Ex_h, Ex_e, m0k, m1k, ckk, "I")
                Eiy_h, Eiy_e = step_left_spec(Eiy_h, Eiy_e, m0k, m1k, ckk, "I")
                Ez_h, Ez_e = step_left_spec(Ez_h, Ez_e, m0k, m1k, ckk, "I")
            vh2 = np.zeros(10, dtype=np.float64)
            vr2 = np.zeros(10, dtype=np.float64)
            vh2[0] = 1.0
            vh2[1], vr2[1] = v1_hat[u, 1], v1_rad[u, 1]
            vh2[2], vr2[2] = v1_hat[u, 2], v1_rad[u, 2]
            vh2[3], vr2[3] = v1_hat[v, 1], v1_rad[v, 1]
            vh2[4], vr2[4] = v1_hat[v, 2], v1_rad[v, 2]
            for idx_c, (Eh, Ee, opv, sgn) in (
                (5, (Ex_h, Ex_e, "Sx", 1.0)),
                (6, (Ex_h, Ex_e, "Sz", 1.0)),
                (7, (Ez_h, Ez_e, "Sx", 1.0)),
                (8, (Ez_h, Ez_e, "Sz", 1.0)),
                (9, (Eiy_h, Eiy_e, "iSy", -1.0)),
            ):
                Fh, Fe = step_left_spec(Eh, Ee, m0v, m1v, ckv, opv)
                val_h, val_e = inner_spec_trace_err(Fh, Fe, Rv_h, Rv_e)
                mid, rad = scalar_ratio_bounds(sgn * val_h, val_e, z_lo, z_hi)
                vh2[idx_c] = mid
                vr2[idx_c] = rad
            return vh2, vr2

        # Vertical bonds in column c (including periodic wrap seam bond)
        s = c & 1
        u_top = base + (W_STRIP - 1)
        u_bot = base
        val, err = add_bilin_with_qerr(v1_hat[u_top], v1_rad[u_top], Qv_f[s], v1_hat[u_bot], v1_rad[u_bot])
        accum(val, err)
        for r in range(W_STRIP - 1):
            u = base + r
            v = u + 1
            vh2, vr2 = compute_v2_win(u, v)
            if r == 0:
                val, err = add_bilin_with_qerr(v1_hat[u_top], v1_rad[u_top], Q1_f["b_u"][s], vh2, vr2)
            elif r == W_STRIP - 2:
                val, err = add_bilin_with_qerr(v1_hat[u_bot], v1_rad[u_bot], Q1_f["a_v"][s], vh2, vr2)
            else:
                val = float(vh2[5] + vh2[8] + vh2[9])
                err = float(vr2[5] + vr2[8] + vr2[9]) + 8.0 * U_EPS * (abs(vh2[5]) + abs(vh2[8]) + abs(vh2[9])) + 4.0 * ETA_SUB
            accum(val, err)

        # Horizontal bonds between column c and column c + 1
        if c < L_x - 1:
            s1 = c & 1
            s2 = 1 - s1
            vh2_top, vr2_top = compute_v2_win(base + (W_STRIP - 1), base + W_STRIP + (W_STRIP - 1))
            vh2_bot, vr2_bot = compute_v2_win(base, base + W_STRIP)
            val_t, err_t = add_bilin_with_qerr(vh2_top, vr2_top, Q2_f["top"][(s1, s2)], vh2_bot, vr2_bot)
            val_b, err_b = add_bilin_with_qerr(vh2_top, vr2_top, Q2_f["bot"][(s1, s2)], vh2_bot, vr2_bot)
            accum(val_t, err_t)
            accum(val_b, err_b)
            for r in range(1, W_STRIP - 1):
                vh2, vr2 = compute_v2_win(base + r, base + W_STRIP + r)
                val = float(vh2[5] + vh2[8] + vh2[9])
                err = float(vr2[5] + vr2[8] + vr2[9]) + 8.0 * U_EPS * (abs(vh2[5]) + abs(vh2[8]) + abs(vh2[9])) + 4.0 * ETA_SUB
                accum(val, err)

        # Slide L_win forward by 1 column (and release R_col[c] immediately)
        R_col[c] = None
        if c < L_x - 1:
            L_win = L_win[W_STRIP:]
            if c + 2 < L_x:
                for k in range((c + 2) * W_STRIP, (c + 3) * W_STRIP):
                    m0, m1, ck = site_mats(k)
                    L_win.append(step_left_spec(L_win[-1][0], L_win[-1][1], m0, m1, ck, "I"))

    del R_col, L_win, v1_hat, v1_rad
    E_tile_hi = E_sum_f + E_err_f + Fraction(W_STRIP, 4)
    return E_tile_hi / Fraction(N_sites)


# ==================== Stage 2: 4x4 ALL-Sz Staggered-Field Lower Bound ====================

D4_MATS = [
    ( 1, 0, 0, 1), (-1, 0, 0, 1), ( 0,-1, 1, 0), ( 0,-1,-1, 0),
    (-1, 0, 0,-1), ( 1, 0, 0,-1), ( 0, 1,-1, 0), ( 0, 1, 1, 0),
]


def build_4x4_motif_terms():
    N = 16
    sites = [(x, y) for x in range(4) for y in range(4)]
    smap = {p: i for i, p in enumerate(sites)}
    stag = [1 if (x + y) % 2 == 0 else -1 for x, y in sites]
    perms = []
    for a, b, c, d in D4_MATS:
        p = [smap[(int(round(a*(x-1.5)+b*(y-1.5)+1.5)), int(round(c*(x-1.5)+d*(y-1.5)+1.5)))] for x, y in sites]
        if p not in perms:
            perms.append(p)
    assert len(perms) == 8

    def orbit_key_edges(edge_list, tag, anchor_site=None):
        best = None
        for a, b, c, d in D4_MATS:
            pts, te = [], []
            for u, v in edge_list:
                x1, y1 = sites[u]; x2, y2 = sites[v]
                p1 = (a*x1 + b*y1, c*x1 + d*y1); p2 = (a*x2 + b*y2, c*x2 + d*y2)
                pts.append(p1); pts.append(p2); te.append((p1, p2) if p1 < p2 else (p2, p1))
            ap = None
            if anchor_site is not None:
                ax, ay = sites[anchor_site]; ap = (a*ax + b*ay, c*ax + d*ay); pts.append(ap)
            tx, ty = min(pts)
            se = tuple(sorted(((p[0]-tx, p[1]-ty), (q[0]-tx, q[1]-ty)) for p, q in te))
            sa = (ap[0]-tx, ap[1]-ty) if ap is not None else None
            cand = (tag, sa, se)
            if best is None or cand < best:
                best = cand
        return best

    def sym_cls_edges(elist, anchor=None):
        return min((p[anchor] if anchor is not None else None,
                    tuple(sorted((min(p[u], p[v]), max(p[u], p[v])) for u, v in elist))) for p in perms)

    def d2(u, v):
        return (sites[u][0] - sites[v][0])**2 + (sites[u][1] - sites[v][1])**2

    nn_edges = [(u, v) for u in range(N) for v in range(u + 1, N) if d2(u, v) == 1]
    assert len(nn_edges) == 24

    by_orbit_def = {}
    s_cls = {}
    for u in range(N):
        s_cls.setdefault(min(p[u] for p in perms), []).append(u)
    for sc, ulist in sorted(s_cls.items()):
        by_orbit_def.setdefault(("F",), []).append(("F", ulist))

    sym2 = {}
    for u in range(N):
        for v in range(u + 1, N):
            sym2.setdefault(sym_cls_edges([(u, v)]), set()).add((u, v))
    for sc, eset in sorted(sym2.items()):
        elist = sorted(eset)
        by_orbit_def.setdefault(orbit_key_edges([elist[0]], "ZZ"), []).append(("ZZ", elist))
        by_orbit_def.setdefault(orbit_key_edges([elist[0]], "XY"), []).append(("XY", elist))

    sym3 = {}
    for u, v in nn_edges:
        for w in range(N):
            if w == u or w == v:
                continue
            if min(d2(w, u), d2(w, v)) <= 2:
                sym3.setdefault(sym_cls_edges([(u, v)], w), set()).add((w, (u, v)))
    for sc, tset in sorted(sym3.items()):
        tlist = sorted(tset); w0, e0 = tlist[0]
        by_orbit_def.setdefault(orbit_key_edges([e0], "3ZZ", w0), []).append(("3ZZ", tlist))
        by_orbit_def.setdefault(orbit_key_edges([e0], "3XY", w0), []).append(("3XY", tlist))

    sym4 = {}
    for i, e1 in enumerate(nn_edges):
        for j in range(i + 1, len(nn_edges)):
            e2 = nn_edges[j]
            if e1[0] in e2 or e1[1] in e2:
                continue
            if min(d2(a, b) for a in e1 for b in e2) <= 2:
                sym4.setdefault(sym_cls_edges([e1, e2]), set()).add(tuple(sorted([e1, e2])))
    for sc, qset in sorted(sym4.items()):
        qlist = sorted(qset)
        by_orbit_def.setdefault(orbit_key_edges(list(qlist[0]), "4SS"), []).append(("4SS", qlist))
        by_orbit_def.setdefault(orbit_key_edges(list(qlist[0]), "4ZZ"), []).append(("4ZZ", qlist))

    zs_defs = []
    for ok in sorted(by_orbit_def.keys()):
        lst = by_orbit_def[ok]
        if len(lst) < 2:
            continue
        for d_i in lst[1:]:
            zs_defs.append((d_i, lst[0]))
    assert len(zs_defs) == len(TH_INTS)

    h_frac = Fraction(H_FIELD_NUM, H_FIELD_DEN)
    motif_coeff = {}
    def add_group(d_item, coef):
        kind, items = d_item
        w = coef / Fraction(len(items))
        for it in items:
            key = (kind, it)
            motif_coeff[key] = motif_coeff.get(key, F0) + w

    add_group(("ZZ", nn_edges), Fraction(2))
    add_group(("XY", nn_edges), Fraction(2))
    add_group(("F", list(range(N))), h_frac)
    for k_idx, (da, db) in enumerate(zs_defs):
        th = Fraction(TH_INTS[k_idx], TH_DEN)
        if th != 0:
            add_group(da, th)
            add_group(db, -th)

    # EXACT FRACTION AUDIT 1: Infinite-lattice Z^2 x D4 orbit sums!
    orbit_sums = {}
    for (kind, it), c in motif_coeff.items():
        if c == 0:
            continue
        if kind == "F":
            ok = ("F",)
        elif kind in ("ZZ", "XY"):
            ok = orbit_key_edges([it], kind)
        elif kind in ("3ZZ", "3XY"):
            ok = orbit_key_edges([it[1]], kind, it[0])
        elif kind in ("4SS", "4ZZ"):
            ok = orbit_key_edges(list(it), kind)
        else:
            raise ValueError(kind)
        orbit_sums[ok] = orbit_sums.get(ok, F0) + c

    nn_zz_ok = orbit_key_edges([nn_edges[0]], "ZZ")
    nn_xy_ok = orbit_key_edges([nn_edges[0]], "XY")
    for ok, val in orbit_sums.items():
        if ok == nn_zz_ok or ok == nn_xy_ok:
            assert val == Fraction(2), f"NN orbit {ok} sum={val} != 2"
        elif ok == ("F",):
            assert val == h_frac, f"Field orbit sum={val} != {h_frac}"
        else:
            assert val == F0, f"Non-zero residual on orbit {ok}: {val}"
    assert orbit_sums[nn_zz_ok] == Fraction(2) and orbit_sums[nn_xy_ok] == Fraction(2) and orbit_sums[("F",)] == h_frac

    # EXACT FRACTION AUDIT 2: Exact D4 invariance of motif_coeff!
    for p in perms:
        for (kind, it), c in motif_coeff.items():
            if kind == "F":
                it2 = p[it]
            elif kind in ("ZZ", "XY"):
                it2 = (min(p[it[0]], p[it[1]]), max(p[it[0]], p[it[1]]))
            elif kind in ("3ZZ", "3XY"):
                w, (u, v) = it
                it2 = (p[w], (min(p[u], p[v]), max(p[u], p[v])))
            elif kind in ("4SS", "4ZZ"):
                (a, b), (cc, dd) = it
                e1 = (min(p[a], p[b]), max(p[a], p[b]))
                e2 = (min(p[cc], p[dd]), max(p[cc], p[dd]))
                it2 = (e1, e2) if e1 < e2 else (e2, e1)
            assert motif_coeff.get((kind, it2), F0) == c, f"D4 symmetry broken on {kind} {it}"

    terms = [(k, it, c) for (k, it), c in sorted(motif_coeff.items()) if c != 0]
    return sites, stag, terms


def build_4x4_sector_matrix_and_err(states, stag, terms):
    dim = len(states)
    diag = np.zeros(dim, dtype=np.float64)
    diag_abs = np.zeros(dim, dtype=np.float64)
    xy_terms = []
    x3_terms = []
    s4_terms = []
    tot_c_err = 0.0
    n_diag_terms = 0

    for kind, it, c_frac in terms:
        cf = float(c_frac)
        ce = float(abs(c_frac - Fraction(cf)))
        if kind == "F":
            u = it
            s = np.where((states >> u) & 1, -0.5 * stag[u], 0.5 * stag[u])
            diag += cf * s
            diag_abs += abs(cf) * 0.5
            tot_c_err += 0.5 * ce
            n_diag_terms += 1
        elif kind == "ZZ":
            u, v = it
            same = (((states >> u) & 1) == ((states >> v) & 1))
            diag += cf * np.where(same, 0.25, -0.25)
            diag_abs += abs(cf) * 0.25
            tot_c_err += 0.25 * ce
            n_diag_terms += 1
        elif kind == "3ZZ":
            w, (u, v) = it
            sw = np.where((states >> w) & 1, -0.5 * stag[w], 0.5 * stag[w])
            same = (((states >> u) & 1) == ((states >> v) & 1))
            diag += cf * (sw * np.where(same, 0.25, -0.25))
            diag_abs += abs(cf) * 0.125
            tot_c_err += 0.125 * ce
            n_diag_terms += 1
        elif kind == "4ZZ":
            (a, b), (cc, dd) = it
            s1 = np.where((((states >> a) & 1) == ((states >> b) & 1)), 0.25, -0.25)
            s2 = np.where((((states >> cc) & 1) == ((states >> dd) & 1)), 0.25, -0.25)
            diag += cf * (s1 * s2)
            diag_abs += abs(cf) * 0.0625
            tot_c_err += 0.0625 * ce
            n_diag_terms += 1
        elif kind == "XY":
            u, v = it
            xy_terms.append((u, v, cf, ce))
            tot_c_err += 0.5 * ce
        elif kind == "3XY":
            w, (u, v) = it
            x3_terms.append((w, u, v, cf, ce))
            tot_c_err += 0.25 * ce
        elif kind == "4SS":
            (a, b), (cc, dd) = it
            s1 = np.where((((states >> a) & 1) == ((states >> b) & 1)), 0.25, -0.25)
            s2 = np.where((((states >> cc) & 1) == ((states >> dd) & 1)), 0.25, -0.25)
            diag += cf * (s1 * s2)
            diag_abs += abs(cf) * 0.0625
            s4_terms.append((a, b, cc, dd, cf, ce))
            tot_c_err += 0.5625 * ce
            n_diag_terms += 1

    gamma_d = ((n_diag_terms + 2) * U_EPS) / (1.0 - (n_diag_terms + 2) * U_EPS)
    diag_err = gamma_d * float(np.max(diag_abs)) + (n_diag_terms + 2) * ETA_SUB

    elem_ops = []
    xy_by_pair = {}
    for u, v, cf, ce in xy_terms:
        xy_by_pair[(u, v)] = xy_by_pair.get((u, v), 0.0) + cf
    for (u, v), cf in sorted(xy_by_pair.items()):
        bu = (states >> u) & 1; bv = (states >> v) & 1
        di = np.nonzero(bu != bv)[0]
        if len(di) == 0:
            continue
        ci = np.searchsorted(states, states[di] ^ ((1 << u) | (1 << v)))
        elem_ops.append((di, ci, np.full(len(di), 0.5 * cf, dtype=np.float64)))

    x3_by_pair = {}
    for w, u, v, cf, ce in x3_terms:
        x3_by_pair.setdefault((u, v), []).append((w, cf))
    x3_fl_err = 0.0
    for (u, v), wlist in sorted(x3_by_pair.items()):
        bu = (states >> u) & 1; bv = (states >> v) & 1
        di = np.nonzero(bu != bv)[0]
        if len(di) == 0:
            continue
        ci = np.searchsorted(states, states[di] ^ ((1 << u) | (1 << v)))
        vals = np.zeros(len(di), dtype=np.float64)
        abs_s = 0.0
        for w, cf in wlist:
            sw = np.where((states[di] >> w) & 1, -0.5 * stag[w], 0.5 * stag[w])
            vals += (0.5 * cf) * sw
            abs_s += 0.25 * abs(cf)
        g_w = ((len(wlist) + 2) * U_EPS) / (1.0 - (len(wlist) + 2) * U_EPS)
        x3_fl_err += g_w * abs_s + (len(wlist) + 2) * ETA_SUB
        elem_ops.append((di, ci, vals))

    s4_1flip = {}
    s4_2flip = []
    for a, b, cc, dd, cf, ce in s4_terms:
        s4_1flip.setdefault((a, b), []).append((cc, dd, cf))
        s4_1flip.setdefault((cc, dd), []).append((a, b, cf))
        s4_2flip.append((a, b, cc, dd, cf))

    s4_fl_err = 0.0
    for (u, v), clist in sorted(s4_1flip.items()):
        bu = (states >> u) & 1; bv = (states >> v) & 1
        di = np.nonzero(bu != bv)[0]
        if len(di) == 0:
            continue
        ci = np.searchsorted(states, states[di] ^ ((1 << u) | (1 << v)))
        vals = np.zeros(len(di), dtype=np.float64)
        abs_s = 0.0
        for cc, dd, cf in clist:
            same = (((states[di] >> cc) & 1) == ((states[di] >> dd) & 1))
            vals += (0.5 * cf) * np.where(same, 0.25, -0.25)
            abs_s += 0.125 * abs(cf)
        g_c = ((len(clist) + 2) * U_EPS) / (1.0 - (len(clist) + 2) * U_EPS)
        s4_fl_err += g_c * abs_s + (len(clist) + 2) * ETA_SUB
        elem_ops.append((di, ci, vals))

    for a, b, cc, dd, cf in s4_2flip:
        ba = (states >> a) & 1; bb = (states >> b) & 1
        bc = (states >> cc) & 1; bd = (states >> dd) & 1
        di = np.nonzero((ba != bb) & (bc != bd))[0]
        if len(di) == 0:
            continue
        mask = (1 << a) | (1 << b) | (1 << cc) | (1 << dd)
        ci = np.searchsorted(states, states[di] ^ mask)
        elem_ops.append((di, ci, np.full(len(di), 0.25 * cf, dtype=np.float64)))

    asm_err = (1.0 + 1e-9) * (tot_c_err + diag_err + x3_fl_err + s4_fl_err) + 1e-15
    return diag, elem_ops, asm_err


def build_symmetry_blocks_sparse(states, sites, n_up):
    """
    Build sparse symmetry-irrep bases P_b and rigorously bound ||P_b^T P_b - I||_2 <= e_orth
    via exact Gershgorin bound on the block-diagonal (1x1 or 2x2 per orbit!) Gram matrix P_b^T P_b!
    """
    N = 16
    dim = len(states)
    mask_all = (1 << N) - 1
    smap = {p: i for i, p in enumerate(sites)}

    if n_up == 8:
        p_r = [smap[(3 - y, x)] for x, y in sites]
        p_f = [smap[(3 - x, y)] for x, y in sites]
        comp = lambda p, q: [p[q[i]] for i in range(N)]
        def pow_p(p, k):
            r = list(range(N))
            for _ in range(k):
                r = comp(p, r)
            return r
        elems = []
        for k in range(4):
            rk = pow_p(p_r, k)
            sf_rk = (k % 2 == 1)
            elems.append((rk, sf_rk))
            elems.append((comp(rk, p_f), not sf_rk))
        g_maps = []
        for perm, sf in elems:
            out = np.zeros(dim, dtype=np.int64)
            for i in range(N):
                out |= ((states >> i) & 1) << perm[i]
            if sf:
                out ^= mask_all
            g_maps.append(np.searchsorted(states, out))
        sectors = [
            ("n8_A1", [1, 1, 1, 1, 1, 1, 1, 1], 1),
            ("n8_A2", [1,-1, 1,-1, 1,-1, 1,-1], 1),
            ("n8_B1", [1, 1,-1,-1, 1, 1,-1,-1], 1),
            ("n8_B2", [1,-1,-1, 1, 1,-1,-1, 1], 1),
            ("n8_E+", [1, 1, 0, 0,-1,-1, 0, 0], 2),
        ]
    elif n_up >= 4:
        p_180 = [smap[(3 - x, 3 - y)] for x, y in sites]
        p_sw = [smap[(y, x)] for x, y in sites]
        p_sw2 = [p_180[p_sw[i]] for i in range(N)]
        g_maps = []
        for perm in (list(range(N)), p_180, p_sw, p_sw2):
            out = np.zeros(dim, dtype=np.int64)
            for i in range(N):
                out |= ((states >> i) & 1) << perm[i]
            g_maps.append(np.searchsorted(states, out))
        sectors = [
            (f"n{n_up}_c0", [1, 1, 1, 1], 1),
            (f"n{n_up}_c1", [1, 1,-1,-1], 1),
            (f"n{n_up}_c2", [1,-1, 1,-1], 1),
            (f"n{n_up}_c3", [1,-1,-1, 1], 1),
        ]
    else:
        return [(f"n{n_up}_full", 1, [(i, 1.0) for i in range(dim)], True, 0.0)]

    visited = np.zeros(dim, dtype=bool)
    orbits = []
    for i in range(dim):
        if visited[i]:
            continue
        orb = sorted({int(m[i]) for m in g_maps})
        for x in orb:
            visited[x] = True
        orbits.append(orb)

    blocks = []
    tot_dim = 0
    for sname, w_g, mult in sectors:
        cols_sparse = []
        max_diag_dev = 0.0
        max_off_dot = 0.0
        for orb in orbits:
            vecs = []
            reps = orb if (n_up == 8 and sname == "n8_E+") else [orb[0]]
            for rep in reps:
                acc = {}
                for m, w in zip(g_maps, w_g):
                    if w == 0:
                        continue
                    t = int(m[rep])
                    acc[t] = acc.get(t, 0.0) + w
                if sum(v * v for v in acc.values()) < 1e-12:
                    continue
                for prev in vecs:
                    dot = sum(acc.get(k, 0.0) * v for k, v in prev.items())
                    if abs(dot) > 1e-14:
                        for k, v in prev.items():
                            acc[k] = acc.get(k, 0.0) - dot * v
                acc = {k: v for k, v in acc.items() if abs(v) > 1e-12}
                n2 = sum(v * v for v in acc.values())
                if n2 > 1e-10:
                    invn = 1.0 / math.sqrt(n2)
                    vec = {k: v * invn for k, v in acc.items()}
                    vecs.append(vec)
            assert len(vecs) <= 2
            for vi in vecs:
                n2_chk = sum(v * v for v in vi.values())
                max_diag_dev = max(max_diag_dev, abs(n2_chk - 1.0))
                cols_sparse.append(sorted(vi.items()))
            if len(vecs) == 2:
                d12 = sum(vecs[0].get(k, 0.0) * v for k, v in vecs[1].items())
                max_off_dot = max(max_off_dot, abs(d12))
        if cols_sparse:
            # Exact Gershgorin bound on ||P_b^T P_b - I||_2 (each orbit block is at most 2x2 with <= 8 nonzeros!)
            e_orth = (1.0 + 1e-9) * (max_diag_dev + max_off_dot + 32.0 * U_EPS)
            assert e_orth < 1e-11, f"Orthogonality bound too large in {sname}: {e_orth}"
            blocks.append((sname, mult, cols_sparse, False, e_orth))
            tot_dim += len(cols_sparse) * mult
    assert tot_dim == dim, f"Block dim sum {tot_dim} != {dim} for n_up={n_up}"
    return blocks


def project_block_dense_and_err(dim, diag, elem_ops, cols_sparse, is_identity):
    """
    Build dense projected block M_sym = 0.5*(M + M^T) and EXACT Higham entrywise Frobenius error e_proj
    by tracking M_abs = sum |val * wa * wb| directly!
    """
    if is_identity:
        d = dim
        M = np.diag(diag.copy())
        M_abs = np.diag(np.abs(diag))
        for di, ci, vals in elem_ops:
            M[di, ci] += vals
            M_abs[di, ci] += np.abs(vals)
        M_sym = 0.5 * (M + M.T)
        n_acc = len(elem_ops) + 4
        g_acc = (n_acc * U_EPS) / (1.0 - n_acc * U_EPS)
        e_proj = (1.0 + 1e-9) * (g_acc * frob_upper(M_abs) + frob_upper(M - M_sym) + U_EPS * frob_upper(M_sym)) + d * ETA_SUB
        return M_sym, e_proj

    d = len(cols_sparse)
    state_to_cols = [[] for _ in range(dim)]
    for j, col in enumerate(cols_sparse):
        for s_idx, w in col:
            state_to_cols[s_idx].append((j, w))
    max_k = max(len(x) for x in state_to_cols)
    assert max_k <= 2

    col_arr = np.full((max_k, dim), -1, dtype=np.int32)
    w_arr = np.zeros((max_k, dim), dtype=np.float64)
    for s_idx, lst in enumerate(state_to_cols):
        for a, (j, w) in enumerate(lst):
            col_arr[a, s_idx] = j
            w_arr[a, s_idx] = w

    M = np.zeros((d, d), dtype=np.float64)
    M_abs = np.zeros((d, d), dtype=np.float64)

    for a in range(max_k):
        ca = col_arr[a]
        va = ca >= 0
        idx_a = ca[va]
        wa = w_arr[a, va]
        for b in range(max_k):
            cb = col_arr[b, va]
            vb = cb >= 0
            if not np.any(vb):
                continue
            prod = diag[va][vb] * wa[vb] * w_arr[b, va][vb]
            np.add.at(M, (idx_a[vb], cb[vb]), prod)
            np.add.at(M_abs, (idx_a[vb], cb[vb]), np.abs(prod))

    for di, ci, vals in elem_ops:
        for a in range(max_k):
            ca = col_arr[a, di]
            va = ca >= 0
            if not np.any(va):
                continue
            ca_v = ca[va]
            wa_v = w_arr[a, di[va]]
            ci_v = ci[va]
            val_v = vals[va]
            for b in range(max_k):
                cb = col_arr[b, ci_v]
                vb = cb >= 0
                if not np.any(vb):
                    continue
                prod = val_v[vb] * wa_v[vb] * w_arr[b, ci_v[vb]]
                np.add.at(M, (ca_v[vb], cb[vb]), prod)
                np.add.at(M_abs, (ca_v[vb], cb[vb]), np.abs(prod))

    frob_mabs = frob_upper(M_abs)
    del M_abs
    M_sym = M + M.T
    M_sym *= 0.5
    M -= M_sym
    frob_asym = frob_upper(M)
    del M
    # Each entry of M sums at most 8 * (len(elem_ops) + 1) products (each product has 2 muls -> +2 flops)
    n_acc = 8 * (len(elem_ops) + 1) + 4
    g_acc = (n_acc * U_EPS) / (1.0 - n_acc * U_EPS)
    e_proj = (1.0 + 1e-9) * (g_acc * frob_mabs + frob_asym + U_EPS * frob_upper(M_sym)) + d * ETA_SUB
    return M_sym, e_proj


def certify_block_min_eig_cholesky(M_sym, e_proj, asm_err, e_orth, target_lb):
    """
    Rigorous A POSTERIORI Cholesky residual Weyl lower bound on lambda_min(H|_{col(P)}):
      1. Form A = M_sym - target_lb * I (in-place to minimize RAM), factor L = cholesky(A).
      2. Since L @ L.T >= 0 mathematically for ANY real L:
           P^T H_hat P >= (target_lb - ||A - L L^T||_F - e_proj) * I.
      3. Since ||H_exact - H_hat||_2 <= asm_err and ||P^T P - I||_2 <= e_orth:
           P^T H_exact P >= (target_lb - e_res - e_proj - asm_err * (1 + e_orth)) * I =: raw_lb * I.
      4. For any nonzero y = P x in col(P), ||y||^2 = x^T P^T P x >= (1 - e_orth) ||x||^2 (and <= (1 + e_orth) ||x||^2),
         so y^T H_exact y / ||y||^2 >= raw_lb / (1 - e_orth) if raw_lb < 0 else raw_lb / (1 + e_orth)!
    """
    d = M_sym.shape[0]
    A = M_sym
    A[np.diag_indices(d)] -= target_lb
    frob_A = frob_upper(A)
    L = np.linalg.cholesky(A)
    LLT, e_llt = matmul_with_frob_err(L, L.T)
    del L
    A -= LLT
    del LLT
    e_res = frob_upper(A) + e_llt + 2.0 * U_EPS * frob_A + d * ETA_SUB
    raw_lb = target_lb - (1.0 + 1e-9) * (e_res + e_proj + asm_err * (1.0 + e_orth)) - 2.0 * ETA_SUB
    if raw_lb < 0.0:
        cert_lb = raw_lb / (1.0 - e_orth) - 8.0 * U_EPS * abs(raw_lb)
    else:
        cert_lb = raw_lb / (1.0 + e_orth) - 8.0 * U_EPS * abs(raw_lb)
    return cert_lb


def certify_e_staggered_lower_bound():
    sites, stag, terms = build_4x4_motif_terms()
    N = 16
    target_shift = -0.854925
    worst_cert_lb = 1e30

    for n_up in range(9):
        states = np.array([sum(1 << i for i in c) for c in combinations(range(N), n_up)], dtype=np.int64)
        states.sort()
        dim = len(states)
        diag, elem_ops, asm_err = build_4x4_sector_matrix_and_err(states, stag, terms)
        blocks = build_symmetry_blocks_sparse(states, sites, n_up)
        for sname, mult, cols_sparse, is_id, e_orth in blocks:
            M_sym, e_proj = project_block_dense_and_err(dim, diag, elem_ops, cols_sparse, is_id)
            lb_b = certify_block_min_eig_cholesky(M_sym, e_proj, asm_err, e_orth, target_shift)
            if lb_b < worst_cert_lb:
                worst_cert_lb = lb_b
            del M_sym

    assert worst_cert_lb > -0.8550, f"Unexpectedly loose lower bound: {worst_cert_lb}"
    return Fraction(worst_cert_lb)


def main():
    e0_ub = certify_e0_upper_bound()
    gc.collect()
    e_h_lb = certify_e_staggered_lower_bound()
    h = Fraction(H_FIELD_NUM, H_FIELD_DEN)
    assert e0_ub > e_h_lb

    m_star = (e0_ub - e_h_lb) / h
    mu_ub_exact = (m_star * m_star) / Fraction(3)

    hi_str = "0.05972"
    assert mu_ub_exact <= Fraction(hi_str), f"mu_ub_exact={float(mu_ub_exact)} > {hi_str}"

    print(f"Certified e0_UB       <= {float(e0_ub):.8f}")
    print(f"Certified e_LB(0.45)  >= {float(e_h_lb):.8f}")
    print(f"Certified m*          <= {float(m_star):.8f}")
    print(f"Certified mu_bar      <= {float(mu_ub_exact):.8f} <= {hi_str}")
    print(json.dumps({"interval": ["0", hi_str]}))


if __name__ == "__main__":
    main()
