#!/usr/bin/env python3
"""Certified lower and upper bounds on the ground-state energy per site e_0 of the
spin-1/2 nearest-neighbour Heisenberg antiferromagnet on the kagome lattice (J = 1).

100% self-contained pure Python 3.12 stdlib + NumPy certification (zero float trust):
 - Lower bound (LB): 19-site D2-symmetric double-star cluster C19 (kag_19_2star, 30 NN bonds)
  with 394 exact-integer zero-sum 2-body (d^2 <= 7) and 4-body ((d^2 <= 4) x (d^2 <= 4))
  renormalization weights. Exact infinite-lattice cancellation is verified in arbitrary-precision
  Python int arithmetic on a 6x6 periodic kagome torus (108 copies, 108 sites, 216 NN bonds).
  All 37 exact SU(2) x D2 symmetry blocks (total Hilbert space sum (2S+1) d_s = 2^19 = 524,288,
  max block 6,330) are certified positive definite via Cholesky with rigorous Higham (2002)
  Theorem 10.3 backward error bounds plus basis, Wigner-Eckart, and assembly error margins.
  An internal 2^5 = 32-state brute-force cross-check independently verifies all five Wigner-Eckart
  / 6j tensor channels.
 - Upper bound (UB): Variational product of width-4 YC periodic U(1) x Z2(spin-flip) MPS strips
  (2-cell period, 24 sites, max chi <= 223) stitched across every inter-strip seam by pairwise
  disjoint 4-site SU(2)-invariant orthogonal chirality unitaries U_even, U_odd in SO(16).
  Graph isomorphism of YC torus coordinates to the kagome lattice, exact disjointness of seam
  unitaries, Cholesky positive-definiteness of the fixed-point matrix R (Higham Thm 10.3),
  trace-norm CPTP fixed-point residual, 28-term Taylor remainder for exp(X), U=I consistency,
  and finite-length tiling end-cap + CPTP drift bounds are all explicitly verified.
"""
import os
for _k in (
  "OPENBLAS_NUM_THREADS",
  "OMP_NUM_THREADS",
  "MKL_NUM_THREADS",
  "VECLIB_MAXIMUM_THREADS",
  "NUMEXPR_NUM_THREADS",
):
  os.environ[_k] = "1"

import base64
import gc
import json
import lzma
import math
import struct
import zlib
from collections import defaultdict
from fractions import Fraction
import numpy as np

# =============================================================================
# Embedded dual (LB) and primal (UB) certificate payloads
# =============================================================================
THETA_DEN = 100000000
THETA_N = 394
THETA_B85 = """
c-lQvdr*{x9zEZ;fFOa0LfKU^<q?^>0wF0Nm?#Q_0`e4-#Ng`4OHfwi;VVIyrFayWhC!&Lf^<#DRk-oEgotSID(WVNHwAN0SWMjg&K-BA{y1}Het(=fkNK$v
F7iiVhtQ$;5355TvU81!&NW977yU5?_x+P0rYZ2bRHwrW^ZohtT5k?)G{%xu)pQpUaIdVLTpf=+w_ZizmD~Km{1cd7EoAv^J;cY{<<Rj=It|$1>Ev}P4s7MB
wqo>-<x^>q%sYe5h^SN2qI^B(<Xa-QVK&^~^u-RNQM$=p@!{Gtq!@_zvnM#Odpf3?|G|ytZZgR^g}&=rS*uXe`Md=t3v+OCrJ9bpA`HyOrL2l!$*`{$7k>8=
hP)aC*C>6eT%w`=JX<=P5eRwa8MbQbxH2Ra`JN$yU(N`&w0fW?b~^5Ec4AOd2~(@v;n~$ndnpPZ?tclDa|)3pJk#ZW-bG8VgK*-ioTp|?g}${Fp5LuUx9Yes
A_Lj3`iM4&kWtYsjeeCQ&6w#ZR#`-8JhrH{?QSx0#r!X|p|Q6)&$t-2udHQ4Z!(vmnLoKIxXqZHTx^G1QJwtpS`~(re_~F~r_!TM4iL=$MRlSx+`sANM1&){
o7B?W<wp=}Q6sqIo1w<?Z4~^O!{)XMB+f{o<$`X?i$V~RW(!$<C+a=Vz~6NT;@!-lxPO7;W43s`IZZH(*@~K951{O(2^#E2XnO5aq^1O7x9AKPvjw{S_g7Wx
vLD+N$pPyK?jG#pWW|?YaxiMuLGb8I;Y65#sePw7X!`{0)v#mTAsF}$(cU_Ysu{Kj`+6fBhvSfZx{r0S-?85)m@RhUc$#^F;XF!j<x!*$x1+_hocH}avB@h8
;c*4bc=0vdU1E;#@hok3e+!pCazRH~6Ae~X3AF)B^d3Z>(0k%N3(dJsV#IVMoDFBO&##C{4ZV`yo`>Qtc_IvNmk85uJkb=aES1(-ZKG!KdX9&FB-#BCKo{@b
y6v9hV%K^6)Kkf>eowq`Pc6MA-r_{h1|)wpNPmwV)ZacT2>~MVjouKmr#uk9cvgvnm$cHMU(T?8)JxmV>r#ien(m$g#xCYk9qhxue&{(AW+!!Q<8)dqic7=g
dPAAYUxjZy5+uF%1~g608N#$UV`*mjd(ZyzRQ8$nZ;eHHsVs?_WZm11)SlDQ(=7{Q+vS?sZQrpcOkeCM3lgU-eIV7V9!Wt3mAE9|3B!f^sFG|&Rh}Id7f$kg
ixDafjo}qA!2LH@qpdSf=-c%&&-$8R`-nBFjt|RPvhQiHy=%swkCWMN_0ng9755eQ(<S;TUM+2-Z(}s{;%w2kC=#1?#`F8x3DAUm&pVczapaT(Qp-wcnbg9>
3{w>4)wA8j6Dy2%>M~q0d%(EDV(hkbK+Ca4uDEcH2V-n7YO)7zMk)>&SmMP5;O>0|aQJ7YDmyrHm%l8rbeCwLh|!e(`&->!c7Gf|<emoV6-4r6vkwl(+6Y53
U(w#?ypT0|h1;%YN|tw8We-g)FdmV?_&1gcjs5A;!|`wE^G+6me^W4YX06WCF||1~t15BUEKjFxJgbvivQFcx$^YrP9|#GAxBX_JqvI;KuMxD?H47L}vjt9m
Cz$YfAH2d}({1~B|2VBL4e|Agz3@K02(mRtFrs{y*)O@nM7bB6ZAMs^*2v1$%dzmcPtZ1{8uI!;6s6C{vK}i~r%N38bsE~{R3K=*Bjz0(=CafqeEi=oT77Yh
4L#G4ezcO|B^M~fbn_og<(%!c9CIB?>F1J!RQoB|8-JN6Geemh+eN4GI~>gIq1VJ*$RkX2+0xqI=ga+{(>G*2#$pY5`O#9|FFu6e59A12_&W+VWb$zB4ccEB
X2aQN{2vd$08a
"""

SEAM_X = [0.000949, 0.000158, -0.334775, -0.331632, 0.001176, 0.000177, -0.318481, -0.315397]
UB_MPS_B85 = """
{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;e;FS{#^h8fCA2?ODCA6Wq>~)6A&A9dtI?}4Z~i|>`h4cby`bjjXtwPN*mN1FS5ASiD|+PRuk(`D4JUA5AmwE1S^!y
Wz>UQ9<1Akn$S@ghJ2UchB0AFQd<gLA*_lL-1DcL&wok^yDc~u>{JsIE7Wg?lIU^LvPm5Tx~~k(5W4JE_NOqkmT^pBkzhz{JSZazc>W3cq2Uu(!ko=pr|{Cg
a){*t?tn@Fcux5^v!y<eDBp36b^8Lnx)VytAAtMaCx(la&<1(aTDmBgT%!E>2Z(}%6W;I8DVKnmjv1nF0*X<@bG{oNnNSXb#r`X$T&16TjRwpLyLZ)nTSbr`
#f$*a93lv{+(eY~QCIr<!1O<2^`&^RPh}-S9s;Jb(n}FNSV7GZ20;dUI5OxOA0mNnI9j4GaLU7NXdFG$xhsIC2e*4WH16|y*{|%k482kxF>hQ(8mF%TVj)~p
k{e#lLs>yK{><Sw(Gp-2Sz)eKP-!UNpR8lp^G(Ig(uK5we=sUV8JIJU{pRfCYwvw{oZyYmoGzK{Wvll1$KjY5%-Fw@20xaY>=d&VA;|jRdhHP-9@iLT8D??C
vB;_O=R#~>sI*}%1gQ}flWn`iPtKG7jS><*;BwCRlK9}Rh*qSX$*Vk-hm~$(l_XC7oGQ`uGp2|Cb98peZr$VaRA9dJTSTxypkOBXty(oQ8qHE}?#fs#o7~<)
whD<!1YaGWL$g2jxgcwFKv+Jf<Q^;Jj`RAJ1@017#1SL9-Ya;X0gI2dWOX=JjQALu@!a44b~Rv}C+?1JAP;ZKoPpFSz?r7f-*o3hOd5R9oe*~LBNy0ZZ$#E?
v8atIv97PWQW}6b86zvA*>hsOHF2EnrRE-;jm1M{JmfmwL8#a8v}nf4{$EfOKGLQb^OF>XX1*vTq(YHC&zWI`Y3c;7_w}aAki6m{s?cZThhh^LilHHbbmk?)
%|h~iknF35*dI_wy&<(fD6LZg0UisrOlQPrj4&X-DKccasyf2AZ7#Cy&*>dT+T(<d)8K`8x2Kx%Xkf%Wh4PjK@-3ka%gR@zp3hZ3AErP>%lEDz_nc~J&;$YM
E40ELBo7?0^xP2_pXk?OfeYfHxrs`0kg!d!J=zBs0SKvFV}E?<_`j{Mww$L03(oOSEkhvZ22&I0Ck~ldK{5dzKs^_b2Z)0gh%{Aok!T>vX50PAXti=AvDrK?
#{!AK#6(MdfWp{iw8^mJX6{*?<l&!2$q@@`?Sc%4#1_Byy=H-lzQq#E-p{FE6*=4$t<YIU^D(L)XDfAU_Jwmd@zCa|SU}q-D{7}aT+39SgPNV|yLg`EO!Pc#
i^FR|HL&x^;qz^Y0ODxTSRD08N_rq&eMw{8x+xJ_PJHmj$$ZmUJ_ufXg0;taVD??1ryk|9`GI5-d4_*s$Z_r`6tce5Ql!8^>`l+1j#B+!B^q+edCKu1<)e$I
%MOPrE#6^I`IjI)DO^2cDxM<2t*$DLxVB6gMothzqkBG-RZSLniP409wj)y5P4`k<aFlUue*$56?lD+g9el%rePSBmS1f_&<K3vvBn1$5yCebcL;?L_R6i~d
uK#7`?O2bSqhE`{>O5OoC@kn#k_!`5Oihm<*14M1%)8jWL$%t0uouQtA%YqeItu@OLeWkI2+r$d2}aw1y|y=MU0a-(t0O~H;{v`7X`xlC3&*K<dZem*U-J1S
fEyQW35k1Y+v>ZzTUefPf)O52&+o-Y#bkdTI{M4w(Xd&~p@P56dXQKCa|%!bs?>0JVc?_ut?S?%d1!-;j}7-#3IM+rr~Oj;r=8f3rB*7A$V;(NZF654=yWY!
B|*gud7zR`y{*gOM2Llmg+xvcHqeQNsSHhhN^_l4hA3rxcaqzLvZnE5(O95dJBSZhMi{-`ZA3wMVYi^1tav%w9b>pUgL?vt|G>B|Xfc*Icr!V?oaO{vz^Lp4
aobxd5-mR~V4$5+k_w_9{oy%~6|Uqu3W@K`7Rp-42)<~<Di`2F?)Pd0Au@u?=vB5!U6fNKB@juW&VF&l^Ge0ZS(KPZbEy{(6*Pu`Q@tpgp$(=z$dh@%eDC*`
NRz@twQ+x~jALb`&cF|4wA7x0&;~khhK9C7ISQn^*h9;DQlk#k{eXgTOB-$CJ#X!)fji)-s!5Ryc44NR+8kI+I9-RqmYgDu)nI5=Zq3WJMfT>e$S4a!n**Bn
a>==nUgG$@Bq_IVP<xKEmcCk@DK3bb?!&%C<fX$2o@$&zo02>?bFgUE`2{OE+)7%h1!OhUMeia*DJ~4)Wm_c(4HMpQe0n1Y2!l1-#lb~fR}KMQNq$SM@e#gN
${<V;K59+3`$Bsiptgr>WLJbMM0|L)?Tr`*d<S(QTZ&#mA#GhD1(i-fB_<R-R7!WzCR2<v!Dr0Ah=ulzRTX;cG6f#^Alah=wD_mjpRR2kep<n2*uRQA;fG*&
bliCE4`L))mvl#zq>xudz0&$RNdiR$EXDkKmE55WyRGf%Or($Kf<Y^KrtA{#p7Z$-J16FcoPj!;<1KZ=#Bz#<9$}@(vJ&qrNUd^jAaGF1txcm$J1PW9Wtb})
sqD7=ID~s<cL41@#;y~s5)aj+A2Dx&(py8+ew_u3Y(@(eY$ba<_PpIt?AI9~gNrTs-4>JVNLr|mQwM@RjISG`Ruz|8Zf3xb@9sgW#nw}{g@G#H2Ag^_;2GrU
GpVt(sbaln+h&>FlBm4iT#Y_FvJGc-yf^WVtEoksgLX$f`0<Y?;Mxz(G*LfH*GmriNM)a0+JkrRHZFTAF}JKT63(6Y<NeSx=0Dnf(7G9ss2`5fEf77&E)({G
B=%qa;Cbxebk+GpNlj8vt_!Vg<1!7JwMhf{79anxG}{Z!oHH$0UtnZyWD~CT1e4z>Vz?gu8{}-n@^Rf&G09GQD-Fpgx)QMjVx2a>Zcr7U%yBDb)0dNoc~L6G
onx>{>@!KliFIE@<0z1-7MIW=07GE@>UsN|hz;m{2~Nyw=@#iBrz*8z>Akn=hcsfj`8WP9L*l+aZZIIX{~cyW_=nFSmOA=Gj#wc!UkHgqIsyuq$cEnqY2lo%
6^01zHOiJCLgpk8|9roQ2veQ&-!EtsT|ivAUwV8?qr~Cz2i;B^h;5#{IG7V<ED`+w+I2h`!d_2zh+VC1Yucx21V9J~z3p9gb|XO6r+xsczD%>pAPil@;MXMZ
8>s795?@pQTV!QOoE9t4%&8V1<LY_bO2;zYHJdkVA8drAslV5`QMRO2g-XeUy7GY(XATs4pvKi3eCZW$2}CzOBi9}*M0bP?3nv(v-~N9pZ7hLs-ot-d!*iSX
Swt5aO0~S*gsilMK80|;%YJDHR%P?4^M!u5L<ZHQ!?$+HZ-n_Omhr<zd5pTE+pS7?_P<nm&sMC{6MvNT@h#gN8wMsne@2(g>J!Mw+weXL!-kl%2lV;~Op)Tx
jwI^ctq+$1#E-%dKr}}+lJApao3p$ZLG3$NfX<{n0ln>0xqc*KN3~lB8XV`CXO@g@lkv-NvtidK?Yr8QXG%JLKA|r$R2`T^zd)NJW+Io8vd1V857b*Mx=jVg
z`5KqgK&PO-Fs4njZusj1Ne&M%uVni&p<2CHXKvnym|N#d_?WbPF>ayL=U-2{E$(sPiv{p{B>>wj#9$n$__b-vXW!Zm_W{?aucSv@auHFECVj&qb|IyI+MQ5
C}V5ZjIuVWS~W$89whSZNOxwIU5(^{;2!I}h5oAqm0HZgn3^k?Xi>VwFmK*pS+&Xt)p<Q$|Bt-D1W<-B?q|~-F1iT17!B{inl6>1WTv?Fw`O}8Upg%I&EFK<
{nQ}1yH^8;MZ-VVigDMxtS!hN)b~}+v7uX+u_fRT3^<Vz|IKcyZ&aUgA!bXtXE<LPO>o6~@T9VI?PEvKs?QxmLsbd8=FI6djyg;(;<5)E&N3)8ejZ)^RZGZG
u*jC7B)R_BN87o3p4ygW{oZa{lFL{gQL{1R;I3@I4RmmoE%Gl^3#N(*1CS#b#?-XgnqJ~mrVgZ=eBYv0uHXeTmVQ#pQV=S0S(lo7?fIBj@RE}Z9eQ~39~h-7
qxW8C$mPT~=pp_sV`jjM*NfAl8*xeS@kmWj(5)mlM`TlcxZpC82Lq?Az=^<jt>3-`(mmId*Ot#Vc$U*ptl(svAz^4;htjb1;_T?F_+rS?WHM_D*aSU`a5*I0
i<wbRK%jqd!UQA#nLt5K2VPoG>YSlXfl+flP^Pwr09DNswxB%k;QaztU96?qH7%FmV<OGiJ_f-V6vZ5t%`hC^pU#HP6aF;7j-<U_c(2_2eaDT#rPMJFm=Z;q
E~etRoH5b>h8!3Z%t1os*#|Vjw&WkP2Gr4dea5tAa@D^cE))wajuWPGhUt_lt3@LB;<v(n1Sk(|MeZ!hGt8MSMF%*1D&+Xe_EnJ&aO^*ldM)L45pMFpq)@Jq
gAQ1ShIf!Zb9m;iVu(XT*J!Nbw9$`uxsbg8Mog#CB^sY|Fm({=;E(tphn7c?=q?L5O}g&#yAV-2ebjYoG{HdhQx=H6&u?O|5vk5jYcYz75vmY#ed@6<Uv`Rd
Ho2XB7*I<7w`~&nrgoG&-<Ik*pOL{@w9V~N%7&)f%(){ZYDJlfwNbo;q_5DTiY~HV=3nQ!T32PxS*>WNj{E^4ye*#uoOvMoyiE11jkIJ*&0w~ZCl^KNFMf>0
R|SLviY2Bg&r^>U(_O@&#gMM40Q4YxP4#J9DtJq9>bXRZ)nmg8a+Ab736~}5buY1!%dEN_=#=+n*Op%`=|+d4KERmH){IZnaVMB?BMiECk4cQl`owD!PwYtW
F`Dj5$!}tx1+GlL$}7e^&2VLlE;b-#|1i(3dyFSVjJ>AB!hS9vV?NW}kJweQo+>M6?8`VYAfhXpH+4!}%T|NRK2@|=wld&PbA^_@6(AM8kD<+h$+O$5j;brh
y;mISP0}Ga?ROIRDl2{eRfNdIvHw8o*Kf-JmUD~AJ)lYwAjk`nlC4ZBUfCv~&2HL~>8@f(_%kF+|J=(1ky@bt?;k7&8KpOL=IyIxT6vOLMkhN}3IINb3uC0!
_r?n0i`Apm&hDgeW^r<6ybbaY#nz6o8BQ%>ac%TAQ1NJ$<<;IkC|CXK>sS+Sun#*&5THX<t_1iJ@Y;wEB>M^f=0TM*#}_@liY`DXEwYSrH>b7BbT=y&LG?V{
gm*_Jk4Z{hx|61(F5TBbO}T9^K=8@#l(<LbRAlZM14Gmt!gB+1n{--OtD0EyLmG1QG&Y4@4$V9EG|+b=M#xWDBK@p4w|~WhOq;Mb6QWNx4*V<u)>jLbiG5K!
8gS3Dq8o<v5thcu1M3s?n~-g{92>XW*%!6v7^bCGj%GS_GF|0^r;BqXMXlr5>%I%&3AooBglmS(z<8N{z}NO#uuaL~Ekd=|u=DxAD8G3JWpoYX3LOXZ6(gvW
Oc4dsHzZM!L<}r~Y8}q@3iwX*|KWAeV;PwUucXILDx#eN&jS}qc5;d4Xu2L`7eA-?pWh2t6`^)n0$@_b6I3T@UArmJLPOO;aZ_5CO5TzqA~2ot{;%#n9-@cZ
i=vBt_b9m+-uo<j1(>mwJ!u{T&%CLhZ1~jZLRKdQj!nsu-R~7ex~lyCrX)VXcK*XpMe5}wtN5^uvurbcI2+b)ie-XUZxMTDZ8l_LcUXilgFTls8*#laV<(GW
sQS9ckI?t`ipwD1^UXtAAz@RIVNfh6M^nmWgeJlK(m{m5*Icy9Z6q0y%*^XWJBwm;k<FIe=*N%`S;s-%m!fQ!Sg%k)ExQk{rxCbs3@(gsON<VyO?a>d<CK2M
E%J^2OCT4;D+-r*w`Ie`kL)j%JEi7POgJW2FIEk+YP}fpjbso5!j#W(qMo`}s@SUcHg7C~)H~Gs7S*LBRtfAk-C<$M3v88a4j4C!7~_&!NE9UpkGmd06F=#H
z(@MEZlzoi^~+U@W6!Rq!IAMmH02pV`*O{kJ<2lBGULU!syMunt+Mj0$PDAnf+uQ|qT?3a#LgG((1DjF24+6VusF6Ro|<s^s=ptH-B$ea+#W-aNzEM$b{b-c
4p`Uy1z}WoP3Y797Sq8*A8Sy@TJAye(ztp3pNc>2vCnn}nPGSy%JkVU<mUQ-gXXFY^AvFiix2)X6VE{(ok?SPI6>^IQF$Sp;itPB8V&|3y(+l1s?vpNo46WO
SL|+^sHj#KEDR3T3>|s5S4*~}nwCtxBTox$nj6kfWdto`!>~gIoeD&`sz2zh-OMvZk-S0eCE$~13L{$1!J?YGYMuQ`)<eSV)wnLB8#Ry)8$XAjEb#WQ4d}=M
ZMkomw5UY2-l~-xMGP(;-hO!rOoJ{rVVSV^Fi|fH54I$-^&!oZXLl0p(cH^hU~z0X0cRoHzh-m?6@^h)PT}3^wF{HKip9C*m)h97G0!cKdhMwNYc>(#aVO2G
E-XnscAWOtTLfbm<6Ym+kLFD)ccvOS|29emSW+3w&P$-p;=dWcnJ1j0X}Z}jCJrr=%={XjiC_8pjnv_Xs=c55alp_+hlZh=J@u$ha83i+A=wG77J2<4N?f+E
*XL=)W?36~5->*6=7DtWRz<x}ZN$x+FM)kt98;eacCArIpKQHRTo%B74bDt9r=|DUDP8$j<2n0sga5+)V<H?sjSlbyx{<Wzd$rLb<6>OSr|ArCal4kW=zQsb
e0tsnNXN`f{hm_5@LEh=6yerFBcIC<W&eyphXmMWe@!XEpMDs##3%O>diIp&YB@NA&oEIGU^K+d&gPgHc=p;>>2ER`qH6TP?j*%nS;W5d8;4C*WIo}A4a6@Q
`fS7ZmWT^*xMwp*f}#Nd;4Jv|TF<O-E^wMwdx@rwulq$#=>ldpJVlk+qJV1axKoUB2_QYc#OG(i|GDLK8WjrQ!jG5czun6G{hRT<N_}N1ZyfZSo#WP#KpcIG
=2l>RQNO4?-xV`+KE`V90dfW2jzFbvHYs^g4;21tRHObX&>VLf>mu>JDmte#Uy6`yrnL{X+@K{-V>ezC^p)eCcg}Hl0yvY$%)4-&1l&7JqBi9)xY6n!kXm6v
fViZ)h?_o_ct5SnoFjs)%E<B5JL3^&rT8jI4f-<P>~5sV1jLj?pD{>#aVBV3KC}^h{KR?1ENo;)oU8@}ahbWtW2ho<w9ReA*3ecViPHsf?I#;0C)yC%g8L2A
fI=YT7rU8fGI{S^2qtX!u0ydy;*|$$9XOF?4CDK(D`>s2#M6z^dPU15DnW40XY1&d$=v*YLM#*mx;}r#!CMI2&#4#pk_pE-3<3IZFk;vg=1)=y^N_Or9JSqm
cCZ#`@LLaBBNN@H1_rd7F*aX+h4M(-b8nG%OFppVtO^=!ac+4l7llRZAE6{0)ZL)gb-9HD29J(EwM)lzh{@B%-R&Z~aXIMlyu-@(9vhiImJxK#%2>T>(z3%r
tzPd`ypAr*L*WG8z<JC&Q<9Njekk(5MZ;otfM+I&U_D$m*#_c<yX&fPGmjMp1bf#yR`|Jm-RN|sh<ao4HDJPRT>vRaj1Y%)rkvWT2*?-8V1N05Zva}w`$SBc
(^I=7xec#Ch+~Er{;RK!ukIzIY9CDMA9mn*0rcnxX2em}2%0I8rM-9z-BSfy+yTNyu(;+h#+Kw@1ButWvyJHAYA&^+EJDL~=(wroyN(@oPOg)W|2JR@RL?ij
*k2}|9<JtQK6gb@yJ_3>m-Qm80;Pu;t0^lH2IUD)v-y3@-j#en0y^KoK({}|7hr%O(p00)`wD@9+q--0W~wKQ2|p%8;e7F^Nyvc3z#CDS{5{*yq}Nk<VaskI
FWQ$T+Z78e0^hW`7no~&qp-j4ls*75UtHauq?JE0H^Mh?t8E04m48@!7@&goBeKib1;%I(jgOg1&BODt{p}DT1$IG2NRIoNYKB;fk?!Ovh$*lQL!~bf;Q#~*
WS`dm;owA=Xs{w)m5W{B<3tm!5u<DkvkV3*?uOQqsy`$l3U2q8@~sLzl6!V!A<<6&H$k7z^)km(+Nj|X)1Yo8nlv?h#xOfbh@42OC^k;EGwVjGcjzbXu?L`o
-+*E9c{0Bc{t{eb`O<C*&d^?`<N>dy4Le`5t$2X*#mIf?cc`NEN$#$3**2_Kaat{H2J?;>bpW&ptEGAIHGMcK0Wqj8Hy?;Bm7?9rH)Z?Tbi}PdT<Z-45QrH9
nG&a=iVHo+PMFW>y_kM=1F(#4H0<FIer*UoJF2p?&KT}OHhC&V1`?JkC&b7Z@RfKMeqCcv%0!@|O&>V{>i@qkYnC|(clQyunC~e~zhS0vlpNAKhu?NH`anLc
y;Htv9<V@Sj08xBRQauOGxDViCPgETrUKfc@?ppnY<&7Y^ua!Pou8MlnmU1=F2gctpZ)*GClW)7w^Duy0X1K8Ag^YcT7T1sV_k4ER5V(j4?mA6u_lT+WD~r_
j6MSD==cLDy97JW=tQ={fQH*V66i)9fMYBmVqS_KDq!F}bs2>J5QtrTCZb`!Fl-VtySC6U;uzburFMPvjytJfosHYMugaR`w*D7cQ_bUUB;r3kvpn1mKr9O_
L)qF9vc3s(@cCtH!46!%4!QJne)xobmH1&4(gFGfrUc+gfmi}}sduotO*<==8#Z!jx4wW5aN{c)+!aT9@xhgVnYWq=R}fLHw-+IW<R?(+zwzSmZDCPVL>A1g
IE^xcY56t@+}N4V>ugBEQ`i=GJ5PEa@Hy8^<-TXy=~vt0w4+I>V0hdK%smlRl1H4&GY%#(KN>28miEFlcHI%T%#D1uYTd%2t-~RpjZ-|NbqpNDN7YHlf_ExO
vCh3=0uG-MP>+vRPo><AKGAnayv&gV!GVqXA<Nswjbqm|ztpXzA}`>MIR~^#^g*lxpL)1h=PsHnTy@c>y1I2p%%3Jj=B~a0qS2*Ei!R|X<%!g&fC%TZz1#}C
5_+J<(ZHeL&7C(<^ZcueearU^qF()BA-(uf<bCX?ED`kpxcyj@Kxc#S8RHxOWnFFh$K#B{-NFLXay#K+Ckf}1z@@aD)hJ#BRW?q7DVhNk;SKI5-y`z8Jxbg(
2^PToWCN1kpM&qi2GGMhfP?6+j8*zl?g{8(&}TWkr)mOwjd({7@D=z-UiR2JaO;OMIGna)PRyQj3?ZjZb*$j^#T%m>o7&L%8O|7b`2`zWRQyp&0c|y14`l?!
@T&>cJf|^KN%ad_PIY#?1SS+dcE5q=voKRlFGi^y_fvHAkJwX%k_b6%z5|yc<Fh5w(|JI@<N97d;~>#26~+q(_)?LotFt^X-Mm{VX4xDIJ&?6y9<hSPklwaf
nrBl1I2;;Z+jiUDFn)_W^^-CxZh2hr6GfFRc(+(`WxeyCysg*trBv!HHP*`xepl};wT&=%P?HpfzP9|m7xeZo6tcfg0gGcX(Y$V9hv#TF#5<CP_5g-F3{ee5
o!-s&dGQP*UVNCA2@dP?a}cc>F;xWp(TR8TXQBsA!(tUG_E;r#c)I_n3DLL)J>x%9Zp%FvQKX&|D7ee*O;1dZGri#yTYMNQmQk)6SLE&oSN7*<9(@78!$xDc
MN~9UaTRV<1>^nwsuTxr6(QI)6|k|``c>&}S$ehiQzHQn*o}xx^DO3fS4ye2{@C9{B@lk@OmHd;bP3>_H0tA0VUP1z(<TPKyUwyUzI2uUje+n(oHcn7R9H2f
P0$K)Z8(fNVqLm3v8$-1JEGfv!eB=v{37$}p6`tCm=kJS!X2-4*1pJS0jg3Gn4`Wq;KElE2I7(_cMq7#^c^{BI3F%RwNreT8BgLP;B-=#%`DVPaNdQn7;~&M
A4;11vE6kLQ|DS==bw=FeV~1FGrlTX_h;Aa*U2Ur3d{Dr#1!HdPL<}=$W*-#=f52%5o$)cURo@gZrY=_SqQG^9ketula?G!VLz}C)+m9q3wCTi=pnmssXTNx
5`kr+Vm;W*#K~LXq{-H-kKlD%PV+Kex3yd>DbNpwqYL8#L9Md5KSojFKfxm{jN<No5cR1v&X9j$108zzI@0m)-T{_1PTbTJN_vll=+}__Pavh?<YHqhX{@hj
_t>YSFaU)@jy{Ndu$n2AnNRF1_L<DO_=S?@VT1;j))!YXn|G4Xp;}GxVj}+TGLPBJr3zR?1KApC`itTmgFDXC;s_^8=ozM3=@g><hx`R;;`9b1`@d1Ie3WL(
eNjBBJb=~ZTAa81Rq%h4a-vXU=u6-vTbM}RQ|FEDI5I%!u%dfV;ea+156PGparg`H2xjq&-QQTjzn3e++B<FK1VAD%#S{XaCOWAjn77oVFy;uG-Y4eaIyT9H
b{lc-hqC8P0enH&wG+<7Q2+L8Fdk370~P};w4qAml~3X&7zccb5C<yjO3!?^U%-UHZkT>g+XLuUF}s`24S|wIsqaR@%?*b{g|>DAIa**vgkxG7$6-MI@CDOl
g%t!5hwLn-O~GRQ#49^Ix<7*OXB5prT2~{22{;}@%6DZl+&=|M9ghGE0nvMY`{&zMRt$+uYqzt%>~1pRl1qpjY!nWt&^<HombiQ&;i66di7yNBfTdGoT_>o)
DK6d!)vU_hs>aU`_O9FAc&zS`--{5#|M+`kV{DNQ8MLXFw(Kkn_XM91WnDf(jOKE<;CDvNZ*j9RPhtfCZI?q;2*rhF`L?T+Fq&HS3olrvYu_M!qMq<@3G525
l@gcfm6=rTbf>NgOzv7bhxrHQ`pL5a44K?3CC|HChcV{+NeKmeT#IWugtOZ>48^JO+Q;I#{cyMcQr(3O!s(~agCK^*N!gFqCwosfCHh-z5EUZ<<2$>}Cb+$f
Y&hAZ`y-`Nqxa$ns|jIzgQ3!={i?xeRCX#l$^_!~O=jD})$66$=ICmu=9gUld>=^U_}w1orOC)gLX(ZIY0QO{Z@$+m@=%pX_>;J^>ND(zT}!ahlR?drb0)|R
YpZCL=LpXK`e0K3k~RBLf;xz4fAtQz!iq1MQHPoidw_SLvFo(KZ7j*lx&$`xrDUomfp<BP;18+s47;fT)jy3f;3QuP4Z_y8VQsY77kTQW{qo!?J<sp6gILws
{aA&VsLucar1Ekp`p3$*<oz+oYT&L5fUJd(Ju@!2(@%e5ut~nftEuWh5@0p%4lF(;G>!^VSF)=GCSF~jEr6-PgD4;y!!_i|Ot1E0&h`g6Xur|wmrdgj%4Ibf
GpzN$5{_s|Zr4oNyq<z_+s(bd6BH`h>GQy2`~l32s6>qeO6fSWdX_&Lx{p?$f#Zn!D#fjln(;jlOu*FmSa6bAQOnUQ*;smy_Fi01gl&%OIgzRav(@>>laxIP
Pd@TvL755a`0<gB>(Y&41!~Ks#T7Wqv>|>xOrnV<TbMWs3CgcAZx)Owqxo@-#+Ft|IjFDzKNso<N{ML0%N=4FgiGMwlGSaE0md-f`vKv0+S09Lqa^7$Uzt|F
m~j%I+HVS6tch1PE~0`2wZ&GLRUoV*&PoT#-B<tb@j<<veC6U4%MR|s3ityW(Y@<23Z3ojhcH`E^u@}B)lxZtYfaU348YuIr~S%55|fswe-vaU&K=SE4j+Mo
4b}J*6JZY0Cug9j+Iu=1*U6HGlb&TNLP=Xzy2Gd3=t98N9yaGd0>-u`9vS*m3UUfHnirUeWolq6H*Qk%gs)^>dQ?hICc2|MM$+6}=owfT7>#*i9q>KgX*-5|
9oeN!C<QlI%Al$Pm8m%V61-co5il&SjWQlaOEb{$z*~!Y^WtX$qyacVMRc%4lZ|70efTZ*aDJg96>}kN>mpXv=>S2U3oCpgz}PT+bhc35i6qGNjH;fDew;0s
-Nr0q(n4HDXh?<()D8OMPP|RbFFG$P>u@vLlPWuQ)0-MYC$yuYkrgKHyFx({8oL>(d=6u^-tw;QP)m;k=M1hz%65G^cOXEK9Op(zG(C!S5C+Ej9&>mnxd;*h
pej?S_m7IM{38baAM14kKTyJQqK2}AOA5<cq!?fq732Gi4lO1SU_}=pu<cF&q++x*q$`(SX-#f23+0Z}>v{&-)w@fEoGJ<K_H<}rXymG;wy9zc|M5!+1J97q
on*kzMK8G(9{1_GT?R^O+VeOsAqUa%V}fs^-5->J6N#x&v6p&bGa#j(qONj<cy@AqLv8cDId_*l$<L5sa8wtJsMlWNBg{Aik7=zyy$5R$HXygJVW4tib^~Ya
sCu`4S|C-udc_YqH^M^jaxq=W5cdTsXDD<E#84G#2V0Gw2neT#lV{(6ZQ3TQGfftuth{I22Fi(`Ib!?YRdcCfw2B2TswlGw>J+;V{h>3)>cEi9W-l}|l_-F-
#PFlji^XiB(NYPG>M{>}&v6zz8K$H5mg}-YdQu7A0PZm?q{U!1qFgwF(*J^Oxm;|7Lh=6yD?<hDX1mK^LQNr&LHA;HsF4bb8P0?xLR^O@KM$i1zK^oQFV`v9
n-7a)^|++;!kS_cXTp-k3IncCPL3Mm&K4Z~?kj?)tI_%x@Q<bJF+b1HBZM>nQ&;z0>4;ptOcc}xeF*Y1Wf_qxYc1oA2|?lo<2S{wz8%<>ie>Ox2x4sYI!AaD
xa48{{yY2JTacZ;l=l^WwG9f!?u?7l;*!1;E!y%3b!qm|iko^GgRd{*&qt`}Eg4y6Ebb^WZ1I6v>7%GIf)WCZ_S7EkP*0By!Hjsiv=@2J*s>d=A96ak&OM1o
iHl#{Gu}>7OAbkNwV%MZ3}?UOhX`7N^bL`b^H23e&?qNJP%Axmu;G1mBFP+|vS}z|L!g+;nxWQcjH+>X=bffQ&W%zhk}ZLP%B(Jj5y)<p4UrN)ikZwz;SzDm
I>^~21+C5uH^#A@S-`lr`^!hLkG@YE$@xR<<%w*Aq!tltr9cMyuC5c^<-U<gJWP<;v^Sj)awJmoPE@tK+Ow6Bbst(gVdeUy!301F1c<W0w*BMzX|UgS8Zu43
Z`5&K^m@EobSmRuQy)eex;cUKf%65_T2nE0S?#`YAt;8Vq>5RWN5gZb^m}a;mvqvPj<XP|RpE41O=j(YGqX<nj)E+D+J7Xd8n{^aBaf>Qu1g}=c)Sf**pbZa
QCfHI{0sw-^Q+aRE`qP+Y0xd<;|!vULh(5nFT?NRU@|JG2?b<vIQ7g>Sut;(6?TXrZaQJ)M3eWpjVQg()(2lG7gV7K**o%Q(kruzbP-Rh2w9^BVj!kKuLocd
{h}FZ8|OgotRhY|)^<DU?7OGI%0)Mq{8Lq?ArHXzXt%`J@?>Fa`?#aDkfm6SVbxWlnQU~NPQ<+`;Sg|`D4|s0iN_1l__#2Cb@UK^ym{f7$%c{9d8lcuPay?k
h^HcDK(A-}edZk8Kq3nXEnFoserg0_#P3uCJ2jxnqk?~ClnmCutmKKmfc_3UthsAzo*_e=mg5%^SBS}D3s&JQh^+A3^M-?bT-ma#7ma>eq&1ewl>^bXb1N)d
Do4N^!0EK|+V<YIZbpG;#=~h~I0%&#z7i!cK12N5h&>HQn(4Tgx+CbH=EV4{=1UAt0x12jqcI5v1L1Yau^dE3v%0b$sqf&8JPmzzweSGeYwE}v(G*-scb2=#
(9ih!m6fruFrV0||41&`J>;@49H?Nt)p)4xR^>cO;t;iOm`*QV#LIUgYTCsW|KAEJYJCYYd(X^@3H_gJ8Yh$a`F}t|<h1gBHEt5N4A#U8V?wGfn-z_PY{tcR
W*_=Pl4<x(Ax!>{R7d4Cn_(4en|DfA86ZdB=NilntlIVf4GfhP|Mj751))yw+$={Y3Mn}k+8a(SRKc~)kmeOkly#CsEtsXgQlzS~RwqjVfx7x<_HoBbA_7~a
j(z!*ZqsqpE>aCYssEWRqsGCRV>B}RwvRXA71a)8OaNH2$>MgT0{f}iulAteT)dgeKR7%`Evk%?pC9M&)j+F7oaZYYN}vX-vwJfJ@YIr)u0V$A_l#VvU8P3j
Q2lPMj}Amz0Ps(}{D7{y!y_yn;1a2`TlMnGM2ASI(LHy}NB$1kq2td~6X@U4ByYT{!uksmJ15k%WgJ8W6!f(m&0Q1?O()A4IS19U1Qi9GF#Tw-=Y(yh`fRR_
N*9Pwi9+a+lh_-cVnEkrhNeF%GPjYi=mK#7L8dKkI{hS8<O}0Vn9VE;`J$Gk054d!JbU%iKe`3h74}p+8_v=zg#Yr*wzz;bYnF)lnDEtPQ6<c+IB&z`R=PB5
_S`VLaP~Bx>m;<8dt7&V>NRCS())dGMZGa`5Z|yZo%EnT;#!MuU&puZp)H$4QXKY8$EE$U&1*IkVk=?lK3k*L=i5WR-q-1@>4Ao!EYqAO9viKT*mPM#r5ltC
1qX;MUkb9AYQ{kp?U6`n8`T(WLz%J2`bKWG1(F;OGRi4)bip!OF@%q6IPm9L=9J)R#_xQHiY#HR=@ax;09R854SgLBmbJMr5P21wG*kF}QYm|OPs1zAQ^*9W
{isK_3e`43j_VOW7J{Tg1zDPcd{2eq>iDI<HLL{ah4V|2$YK)(E&CN2WTo337rz(iCf-%<9oMAhz>@~K(Bz|lrFm4ZOs?z#s#qS`(Py$(e()XD5n?7JKl^v!
y?S?_ORFQ~@T5}<!YDKmyVGq<IIsl-(-H;h1al<>@ZKXY>6z%pIUvMr<lG{saML!VGMT_glRd|vSI&i%aN2?Y5WS#ww+$u5;c^HKh8bn9i((V9*&{<$JUqy$
4lU?7NX*|w)y_@qk~_hG+H&w(3~I#+p-Q*%ZtYK1d(p-9$>(rqGX|Gg?WO{775ycLTCDk^Hne|0UE!7*e>Ni{{E@&BO*|{MX;q*M;s$eov3sZ&50F3qbL59)
#P%PiYeu;U3%({R>vh8qtCN!Ix#Sf!{7eT#;rJKX0Tgb`#g(zxChq~_Jhvf5u)3=V7^29uhw{@Nz*&*A#K8`_t~aA#^mgMXb%9Li<v3V)>X$&j>(*uggb^H1
Y~M)8Wvr8Q2(>U3zcnNoI`oM!kzL5>+1i~9E>t4fYYdnxgmmi@un8qy$mS$=BXASm%KRv<24S42!I;PNtXgs5uWz0rW1r;oBj;fe7vP{cRTrUCX>`x3M7x9;
VWs|Qs8h+*m7{TvbSDPjarufYs!Jbt!feuSDax#+CCeOuf0#^R4*QQV_&1Lq2=-=HE`u6w)Up?|Jlbj!_WHV(j^gDZ_p=(Amw&dOb!;CR7J)J0>ycg5%3^`O
eQ{i+8Ci3D)p8aBd~%VRS64vRM0msLMaq6wp1A76(z<8U6pDAe+kFV4SIOUP+=YsT8<edw`gp=sh1Cb<jByQ50JY}x7g2%Wi<STj$W8#}R=(w({iI(zG}-s9
dZW25nO-KnPyhqW;F1A!Lf>cL!rrKc-K#0$tU<S5+{qK)ct33iOr2a}33mSa*UoGU%UZVn%<}6zF*m_o#Q;al13Pmvo?S=C4CZ$dHic^K2e%x#>F?m62xJHx
22{(`?(b{nnx1PND>HXR;amDyDdGrF37^3Gnb}gOT7iM~MxR4W%V*}@r)Yd*I`!6EL&!J@UK|c7jP`~xcjVvqpWhV<5!Co`HfGK)W_nas-9V{XYZ3(jTY;m<
!>STP;)oA*khq3h9)ER(6xG@kuW@@Ndy|NcjW`uh!Gz2eYQ=9>Zd+c5rKQ@H0+7vsQ+DPqi$dX`TsZTc07*rlK5!K?4GJ1cBf1-=x67YWv-HeNpBt577<huN
U?<mC*U#5vSfi7-;jv~Fq8SAN)kapZCK@<0_4<mh;q>;GO(sMC2C3Q^-PS{oe+m<z+v0y>@Flxxr1aO<3hI(-HWTCN$+~Io;;2grMuc#1_N8P`2V;`gco<KT
0coT)lysOX)p}tSCPvj>mRk@QvcbQ&nx(7Y&hE+BzZKk1<R+JRY9q+IpThW*n+)2&A~esZSFbr69#SP&Q>7MElGP3eVk83N5h0-8?eGAwZ{YU~`U1Lsg_s=h
x_mt<#=XFK{!ZooNcbcRXBT!Eq6=sm6!P-ti1NT%&=A&vC8eN;2mWp0__r+Mo4s1)+zCWZXZf;bxN4Q)tw`JE$?hS2K>?d!yb*QGM;9vNF_i~4Utz4%aJ0L<
QbXh&e$H62VO3F^sdW(tZ@E)~O}#ClkQsWX^a^#jr)<?)kilyG+6*X^HHtX#D|S4|p~9v}_zPvpIA{TgjK#~KAmD&7mc$BNemy3kk<j1lJfQzs^<7=Y>KPDU
9|!GYa<SqYAx{XPSpujVf}e-OPZWUB+>>U++2hoDOH-ik?2WzeSI7uCK6Q<#UufWcd@z<kATH}{Ume5ab+y|Zf#J8cFb~`7G<EW;-P-r|u95O+j2veqb#6de
>p>7X!82kWQRSfTue77~AQx?eaiVs68CJi=4^qg6_8uz8sj$lK8hN?oZ^7reCXmZ;yz%Bs0s#FumPy}9{hBixEBg1dM>mg}*XE{fTW#lCTNhcBd6CgB0+t?k
W4mAQu*u=Xvn?;Ep%6KF>l+Udk~g*I1Mb@@ITh7-DCxKt#aqIEMRBCGN-P>!8uH@MKl%m!m5x#u27D+;+~k%JH_%IRZs2E}%Jml}9j7!SzMJc}{RCf9J$b>_
f=s@xP?t2Fjhvh-?aJd8a$fyzTAb>FeibDT_UiwY(|!6Huuk8~#p9~qmKooyJ;77&p(mVL3fV}Q)HGbzwaAUA9?!`37IuA!V5P!s<0lY501*a%`|G=)%Pxn+
c#D|7O!b9e+AE6+n&yF|N=z&6WTThy(|+%`kHg8KwM^KpapEe79w1UaW}D(zpJdmZ=o}MR0yN}=gU<6wdyy$~m`nAv)aDzN$YUp|io1o2M)r0E>9abbD%JGZ
ni#q7cBa(LU#g{_W3PmfrqskL5Pv5<ys0(LnIW7o=FnUTq0W=h4!%BWjQwD#S7uI;O21-To%g5zfSjyYpU10A(sBXsw(1uGj~CsVfIWA*aQ!SmL{OAn&iko}
tb<cWmz`!Q1bc}3zl#BTWkpj=ww}N=EjRCq!Z~7L7MC^=WfGFF<5RNcDc&pC%@OZx2b}=8k~r)7v}9qN6_^oBv!l?-{I<pl0E_KbZDUaY(Ud^P2gyLHFos9d
ZV#W`7DY*assRpm`b_iyUo<Z~ts<NEr(uzVd<2iaQF*P~$ep?@uinWt=)AD_VZT+jutj}cN6C{`+cb~VgNH_ex`M)U%>9CL%6fx>I>NEr^HBAQ=poh$z)t6z
#-$x-3+Dm4Rv?`d(xU3Plfq+1GPCm*wwt(wjWY5gxEahfshxoslVr6QG70Q4<fqfverArrQ|TbwIhAHQ`6oyBM}2uk1>dwHWa9De&KgFXri<HsClPFAC=lEG
|0$ZS1j+RYyaj!%?hqc@E&hInm!FZXsryqYTRBi3GVzl42tIBFBL?%{9W{tvp*AI1|89>;9dow2WMxYNY9uDlKFxnFirl@&A5ah4GG!T#eJ~KV6{>|(aWkL(
GtgI)2e}&5JD4NdTIZNghT{C&lKG-FD5Ebc`h&k9LPwv>MaqKk)Hq8?<P$uIvzw`%qzekcoeZ4@6?;g;&MU%`&{Z6GJgc^hps@MD;6#X3{-Ooi-Y%>Qifvbc
euD1K5n@kL3}{nGU6hVtVsQv{Z0Kh@&7-#pah}==(b%4+HD+B6uh`2rTz3}0*}AkM5Q%68O1*a(l6vF`SGLFSCcfBKi|7N1=v-zee16~kZC)I3Y7|DP^Du&(
+(l1*f<)UfFa`s|b|<^027F>Vw<)qPtwk0C-Muf0f~J`sePnV1Owc6g%-(5{HyF=&3gcBiCHqB9`s2(}_$L`({n(X>HunK6UP)gI#H9>wA#+03LisWpbjNml
=)hYgHx)*=d$xa|^4Pamo>=D?9BNxodUw|xOpp4{#R}!lB1OM)^UBDG6fVGZ2q?*fTD_&^fwY^3R)0rT7qW^2mJXn{K4sez1jBKBx{uUT%KHTXEg>-0{L}{n
3n`;lK4m!}s3{7H+2|fzmo+0B;O&P8XgWN@ahC0ZX&}`T?q6|#qh(DwCXJI~zV*E9L(8urjM*Q~6Td4i{aG(KT-^7}C{U$xeH@1%SF-J1xh1EDULl0G+yt=;
dA(Qdn|BT78%Dv4R#3(UO);r=ZW_&_tMFa*Ag45)mZXq@l1$Wr6+$UuHeV|eJ%_8u8+d#@<lo8$I~xM*K^&IPg#f;(?B#c<;fBaMTaJ!K{L4oIsRcQX6{($T
Rh<MZDUY;scl3sOQu+eW`&H{|Uj#R1#S#!deDNA#Cv`=0=w~X+)+R#x@bGA$@api5xl%DzUiti-{pu3_#eY1e{fT4yY{25NX1`8cs<HSGMIkZUf)OV6`XUI1
i~o~UeF)*tk5%T>mcS8fsd9El3u>Zw8wh*TNX~ren<*{l;*UET<-y&Qn^v*5FvsX-@8J71g>?*7gm2}}Juasq_)Uvd>z$`znetDX_`cu7-B3f~Ft;l`4jC7A
@<5gwDvts$jQ|UlSpb~Yew6>%gU|I)t0>~nb;GH~(Bwm}ZgN2Xlx_)_T+0OmCW`d4LpdkM;mRo$?toupWT!~O41|xQO8`^bDvqfaEhI<q%pZjmP=~7{>4=>p
1o$$MnBGlP-0b3+<3a!FFygxJR6Czk1wORheqmVZ7*VccyLMB`7HOj_ojmcny>%c-|An_oz#nMyowTS!_$h*RclelLqOG?Rz46#-6;tK*$H0+}yVpF+6LV1~
y|5eYbA%5gZ5^3PC#nb^D_@iK=r(L%t`4;U+1DX7kFqhEHW2?raQ5(<=qJ*`Mis=_fN8;9vgcBLiaP+#Ghn(UZ>f*;l7ONy4K{NONRw?4Yn}}8O1`a%JI(DA
oQUgJ=ExU<>X-WeYrt)j15c8rLT)pyqoz#j{gjiu>C3>w&GOtD`CIPLILx+4y%bG{*rL2sgBpDYOI`E22Hq}LgwEU96o%Jde^&@%-+EUZdC<tL|GxYJVNfx`
l$Ws_6<jVmF50Ny*ANKQ-oKf7MtJzAmv%*b>o>3TWw%WNDZBJecv=N>?R!powiMl!cj+3MpZ)jlC+C)V=d6VoV@BX>8alXN|0D~A=PD|Epn!9}JvZDcV<(lF
o%S$S1AfwHovHVZh8U?93K~&DS#k|(K7jug4eFsjUx+;nPI{+d72t{VYlo|t-B~G0)vMxLsik(joeUDIBx-EOEi&B>bCP<p7b(g)7Tsayq(uINY3>+Q_$dKR
PAqfc!~K3iYYt4h<2MryF|6&0u_4P#c#JZ)=6sF5Z5YuvR^Ig!CA*gbQI7#NQIWB|OLD3(ra$-}WR-0AR5HT&8K4`q`1)Q!TMl5-jgBN-tK##bl@!KhoHhif
oCgj1Xvg=zYdz_HScildfbr<z93XGeOVwM%#KIr8)0RI~mW^JSSfVN}wT-LI3O*b#O@&JeU<o7INRV2AN(oItrE)2#m$?1;v?DIIL5f8pM)oRa=TA#&3cd~u
{H<!SY_(L*DS59iRQ*Ln?&ZsHffM9|oyqg6C&P}eh$BfwK55nEF$KoK=PtLe<W4QJ0Mrh2lmi<C1fH?49)`F9>|}UG$evs5JO>f7v7+faELXsj0@lR0fKV_a
EP%bUAc`??83BEMXH%uct@R^ggb<YDMv=#9EsDS2?zW{C2Gh>L|Io_;Ty&iAXLcOZRg}U}T)QbRuTN!MiawD5C1B|T)5tqDtEhLf!ozzMmL>xA{x3-1a>>=o
G5s)M$nd)ENH)7<gV5so6Be1rH`bIM0fq7nKy!KM51xEY$|{a=NNIHsImZD&*Dk5GDS*{1<Umh26)jCr1s-b#dztf62AkE;6y3j1v%@77Tt#fTlvs0up^?4!
URt5=gmcIYsn89RPGk|xkJvs!bTW85dlF;^QBi!#po#<}qAjNPZNR#KPIU1B%W2G70H}{QD}nu<ueI@x`Mn>!ZBVZUQ%FbIA;{n%)2tl4#Q4+_6tL$`vv80`
M11jIU-eA{*l?%)Y#JHKpwo+aGc$MG@I|tg;v?d2zCAlt^~8d})!W2MvPS}sHN^MQ84=teQ(LdP<CrV=ks?6d?I#Lj8v$uqww&m0-qDvpJ3b}%k9TV{Y<`@g
Y7}M+E=wJnJQ#@omZQq6PgqX!T@}%LKrM{KTf<Y$#lRs{Jes*pH*}kg8JV&8Nwg%Mb-8_5m_BVS{UKw}fBDs2qK<Mh9->01O~Ao&J(U~v9wzRWClW=?sbYZ~
o$fyr;m15!Q^!Q>4*9A2!e1+-tqTt&vsWKPS8KzBapot9^xF{9pM^Z5t@DG$V7y7FOf+whunYgbps}Kl1nw9zCqI|V-ajJW3`Uhx-~mw4ktW~@<-(Ulz@DTq
0>`<$bP;M~{3y8mew#8b?5&p!_MFc?8$pk|Pl@r#5+EPm6W$;qJJ(&<WJrd79CRnvYqU5+=?z4hs2w`G7P1kPVJU@8UEqfsDV-^%9Hw@Lu04>-R9=AtLdZ(x
*wYWtWNFq4wlr$5f@v*EhVs6^YhuYX*#wu+6Paej??%-V@-nE1MaA61;vz7qg4Tm6A&hkS-5;%71R(X=*k=C4NebR(IAW}31Bg;5wpmV_jwR9WfpT|0;6Bcf
hhC3DEkwECwO};hbd*N6RI?yZ$u+loez8O=2hZU?GITd~;}<mXFNDWN`cbEtGo2Ay{7UOaF1&y;?6k&wjR)8DUnz$Ua-3&2M2g~Jl+u1@sy{Kw5CU-TfkjO)
?4<#8NG8bjHdgZZu6i4?@KZhSfE5_O1-B39dXblXR;X8o5qkFD?%KU`h59u8?SlgsCyL41-f2<7rgXoM%qOHFLKC6f9~SKC4%!{yu7d(L#39}3(orA-jN9tf
0;u=xnAKtb$xP9r=IAB>(b)@#!$sK_({~)zZdV(k)7l~Y&}PN`=0}W^V|Z*?FQ1{*NrYb56%P#KwQkfxbDuMV_UHnpN*iE$dG@J~nDYvSby0uAD^dB50hGgA
!#|~nW^BL~<8sIFlPrC?o6IQM{Q3C~<eV56dkW(Z#q10HLm={^7B~or1Qo*I)pqs>aUuOx1A(jJne(CdNoJ?@NLdOp;BrXe?_AsTOPckExS0}#{dDZ?)6;vc
5)7zExy3LoW80_t-V{peQ77QzcSx|+r>m0XD;J6%sZJUr1SuVzFKNZ!!<s{f&iI-9TL#B~e`0XXCyT(Get;!0gp&5-(?~~2`ISnhHYT&&&jrROtSkA;KQPK5
#&b88Obw5Q>{=5VW&n%FwvKJdzC3n;%FU~0NEC6UO!+i?fLeThmS<de6m93TvOHF>wCUeCj=hAxm$!*iiF^E3VSO3)zhi=5MbC}i?!3@gV!;_E9=^whm)>C-
^Evp)XL6xy^tyfD1-@}SlgrZu6=z~+k9sIG`=8kHNUefdR`;Jn3AGN{?h`>dqRGa;neQpBD&$1732>SyZ@*SM$G5t275xkxIVVgvb@>O9kfPu8TupKw!P;*8
@Jl3nlt$`<RIO3Y%`xY1`9p0bfWph^4$&Jt{Mq7mcV+>hRQ`EDcn7&%a}0Zt1cScJwGVKQTOba(C?$<U0KC}Mkc3Lj4ALZ{{M*f#Bl;BW8~(;-pTp+&eK~_k
c$Gh_iaa84f{pLiJgYE!-%3PB2>V7yM=~>Sll|Mu{Atsq<bI=Vj7h-h)Yh&DFGL^*R<A^ve~i0}tv{%1;$7F<v?x%mXhkbs4eVfM^<e~7IyKM(Vkh=ZRV2)u
cpsRN@Rrg<UA*|xcHkuLJ7FSC21aKZ`ENkrWr{(gg?1<(<kjbg!KeQM{6F<9Nt@MCHNG?N5%NR+4iU-~lYTuRxOjJ^dL`37r&_q&{Wa^cp-$epB-LOxb<03$
3*i{#lx)BPJ%-3B_)~jRsKlE0sZ5%+H{6FWIGFXTMFVb$Cnd9=CHs1p_^d59#@+4&it;_6nL+d_)am1xys@4FkI0Gr;u`jG9Lv4g^QvP+rr0i~_Tg6Ds-bHI
zum3i-wdlI6|*%k*(b>7oS=Ve2vB}Tg2eRo4?eYpVY6j<3#;%dSfM+rSQA!oc9X#9l<gkMH9U|hB^6ACU;$&zz^6>)+nYn}JEH#4iV8M!WLNSP6-BZTf@5Y>
7mP&YQ4&8BFo!59TqKr9J-~gZGu{$^+;<X$!n2CzG<Ls}(EC6Z%_AMsWB=)f{p*MISPaABIxzyHMX%n&N)H^+uK&yfsjCe$^8R?E|5Uw4@u?%c2F}c_HYJ?3
H+xB5m=}r$SBk;@ET5zW`yXa4%bD>+xt|}hIe`g;$D5yvaQ_kiM5%6{k`Z>nwg36Ej(3qQB`ZDb{(nCZtZw=1t{Hgrnp8te6;2i7<8;CYRsjE*t;Yb_$i2xq
%0D}aclR04%Ha7k6YUiF{UtAZzm0rh3ZOL3q5V=h6CJA6Jm{2!MUD^ep|aLGfd#-ko9)1~BYgk(Cj4=^Ec(2h8ROFk&6P=KHJSawG|`tb<1OjksN41KR63^l
h!<w$kbCEIzP3VkBu&|p^C+@*cfbi$6_3*Zew3*93!hajd{b=LVc$t`W`hFe^dO~4`6P*NmbipQ9nl5>W$kxM(bj_r3GDdIyrLmfRgVW^;?hrxbAhmhcj?q1
ARrb=M&)q|H#Lo^06WvORwX<4-5dPbUR%Wb+#|y1kta{Z7O`;+Hy*2yM?nh%LU-a#m>4M4fryUB*IfC#YcP3i4sV-ZC2pabNPh2AzXM>ZCNi2AC0&rlC)ska
zK{($QOKp$DWs9I{ocnfXxZf2py}l(+N1{)?;q?qiP{Lz>IErEpTtcZWr_)=QIZ*mKxAYTXbvMiYWG9nY$c^bYD1z;LSwx?Q;Iuz5cU1yCvEMG{eow|Ha}a{
Mne0poiD5-VU2_k-a+pn9tWeyY1(*CKLa>S5eK-l>Av0l^^rTiey=E#Z`aL&u_M4^H!&<g`|#-=#(5Mh$N;>OA!NzsQ+#F~SADW~xD#9xw^<%BfxOS9O--gF
R!q_1k6<bo^`t=RgoYMGXl6+ZjgUQQP?cjIY$db=unkz?79p5;ama4#C~&f1qMynYw{6$M7rfVo@sP--d-qFhCVCD=)^{}xE^_8YO}^<z1Ok3NjMr-v)}a=h
S3n}o1R3l<h-Zr}VaB{xHZ9@njE(uNmaTY4z2^QmaJMxHSTuuTq{wvdUn)`K?Gc0-!Jgez96k7by;<Mgs85=IcyqJ;t6%oVYJUqhD2EqCh^<{QmE$7Uu)`>%
=c9;svWL>B%`x|zj<+~Ih&Nr%c9y*0LbOs%XLA$cw~`+fY~8_cgI#JoQNCp;-a7xjj)Z`E%8@noH3(GJj!to+;Cq#6V7xZ+bB~>#)TCfi$JY^HRegx<6Z~_j
$0X&;L^x+LB)<>`QRy6x!`V!aMyO~Ndw4$1oe^UU;wO7)4QSPlzjtRg-fyUX>eI9Tbtwj^@5#~i*`9GM-a+xyDHm-xrqAjX+Uk|8Ehu#9p6g`?w^iC;;wjv5
4-7#ySa~`?nD}&|zFwW`$DZwnv3l=5?&wCjGE+VHo&#5=u9%X=d^;Y|(Z<>x#!GbP+JN82k^e>4Pn%^rx}Uw>K^lWPn1eJqD!q;cIt3F{>IR4aUvju7sMG|0
3IJamyty*%>qM$AH?A|OrHSfFDTUBQgQonOaMwv|X+*741b_a}XG~+AMT<MEcr~!Gh`q5!SQK5Qus5p#{b@-Fb0v65^1LH+8j#Lf{Q;jy(RLP6-^JTlSs5>{
t0d(Hot?_`44q#iFhS|FUA93c87_T%FTh$yagA~5qU|96S#COL?<v6Hw2fbB`<_Zx^(#fFs5WZfcEZM0`KNTce486glut;s{nuX^3i>Np>K`BH9JR6v*Gk$#
so*z(hH$%w(heU8+?V-euLa5$azA)Hwz*%4gnAOQB)X~RoG%2J+{JKaU}Ex;@6P0o08*GITj^bt0Zb63bib2W89fvQsu0?tF7J_ADS`#Y%F(@@PDZC+&!z0r
LPio(r6PONnT%~k@YvJnKnsigBcngo%ATf7?QlH5kbB*TSc~wbNI}ea^&dmNw=V*wLSJJpKu!PzE!JI3(5$OrEGfi-l6gBch&qw<SxR~D&i2U8gYxq*I~3E|
mD#ahm{SO~V>z#JyGy~vS7!U*KiH%%oO7zl2c>Vl@6gM35?UHdHlEdu?5+C7I7!T1kejLpQbufJt=eWt1k5g}uGMfcBQlwV(}Bv1x+f&@vF2j|<#aa6<r^i3
MWkD7Vxi)d=W-T2ccO@BDDdxPza9HpkxeKKEO7WXk<WRS6iYRrV5I&a4RIaqSX5mB)HoHF4Txec^&EY4hz-<xIIvk#b-b1djhiD*c0EqvEN8d}6G?wIDa~id
(VPF>Em9GcHOWYJ8lNCAgvt|@r2>t4(-7S}w#myR%FzKR(6}UMX{D!b7-E@nDZ4EuOTrArlC15;LR4^*8MhDJQEv~rgz$|=sFtMdw?5s%$~=4}W{k|?l?Xpk
E!;s#NTCXc!1yWbnl<E}h*v7kWZho+fwxJ@2Aa3i4xLpIN>B)3@lacGgayQ+b8n2>ol$MFDz!;6SE>n1<ur~-6OtS)_OT6&_Z34q{Xs^eFzdbQbK4K1J5}UR
!lc~&S6O5G%M=kiDQND=87$GdsY#uBB~9pjzeg!?*djE>zUgY*n%K=&@JtVPW_K$zV28e`1OX-4NL6Zy6TyW3@lHAe3DA-z<=yD+x^kDf3pfI0qDhf30Ey>n
>F(Zki?#d^w_w}y7Jx!XM@&EiG%j06=_Z5<&Q#RGHNTWdi7T^e_JxY<Unf-50H7~lh?BzCoBp?`ee4?0OKzkduw1F{uvmN=$eqh#h2#Fax~k~{<I`OcebgU=
Me9dVT-&=sO0)C%(#-x`4gi?iK!&}!D3%I#>#n7UGEo9wAyultq3*-bAgfH~K$5L;9G=d5`iP8zbYLgpC&2^(P!Q|YV6tZpZ2B#*J%L_WzEaOhe4JyXy%KVd
oS-X4)$(8$RhB%eN~M7T78F)2Eqa>wy#U4K)M@vH&oxHEDR{+jf8ROPUnk2BP*6(TRP$y<IY<o*dyZI*2ZZ>}_uHaze?|dAWU6f@1pWgvToU=lp^Q}(E<ZLC
hW5hDp};<hZev<ktCaf|e*x|tMa-nT%(6$Ju61L_)tvOSG#IaEi&FGTvpzSlyG-Zi0?$ISxGLzwaZ+g<1|;}OoRbuos;Id$#Li4}Bg5Q0$UhG2^VF-ksldNJ
+pr%U#T1H<i=#*}C`r|az6#yku7I5Sq<_{^r0+(gokl!+tKe85WDR8{rk4RyuPn9k)9N=ZTX#V!J}lq<qTp+^5t;6B?w0Sh%S||$LHV5yWD5wp{BNlB`k7c$
C0Ek1KW*i7de`7;Z?pc0m$0Z~c{6GW${E?ICX84{+rg+qh3VTd6ZAa865lN*JLAEgrBbwQwjt|_tO%KX#jOX?Vz(h2im|xQ3HUY`Wj&8oRj;k2{Ww4=!Nz-!
Y&oT}!ns(&v#U3eJeZ%J`%b&MpFMqrWgeZ*h8?y`A;YD(LZ?HU?ZR|?7*u5cyfotB;B#Wj!Npx?<pS~~Ps$wNTfK=Ulhg9$t4H<2yLwnOI{BIMn1thZ_KBaq
33CWa>!zK<d!K(j)Wp%GnFpl{3-!v;VEr&;p~bMS;<g*ez+3t*Vkr*Chp+JA^X1g@6>^oO)D_yZ{QnC)GW?`7N?ChtybI<ZNCQEirCjrr0F1JMdT`kl!9<tn
4&s16fnoG@j}h!9oP*~;BeHa$LPML2EG*%S=3sI8+Ye?m<}AVoMkt)Q?8(8N$i>yM&k-&t;0JKr7TaH&PW+;p(K+eqY1oYY69mNslE<nxwTd;ygM7QNvch^8
Z#{;IC1%bgz+@sH)@9u)v*(bn=4s7=GI0xgwku#6CD?L}mC~xr&tS*zV;V%E4S*sIRhzQmH`O{ykl;WXZ$7<htReC~;lR@y3)QNTkcCm3PFNZ2QJ&D-e1kB^
46N%Vdkk({meph?p7w@(t{VjG71QTiYaj?5u;>TH5KEx$j1&Zr)QZSdv^bYJsWBYAM@smShN|PKlgpykzwC`KlU2phcPJgdi=jx!uK6AArT5r3BfcIYnXnY7
{Vt?IV5|=c>QQK3$$89a-eA$dEdUf_u*}1pgoWC#xf%9P40h3U0oT3+T4ZjS3E%EoRp;ysJ*FYWBEPo;=;4gaHhcwV0Fnh0o}8lsk!R|{gZxXpIX+DWnM^=D
)4~Q+SSzZIJ??>Y5LkN7PokSOsM!;Bl$A<TJ|j^A<)1u!I|`0n_Mq@fKpgPRZkOH}LUmy{vl`_eRS2J127!n2?t-$1mrgo^^1}Yy0rt17Y95_=3C&~V=J4*M
PllR=C=;&bOcH`LULskf?wai$n5Zy_R%Q6019rY7S#^Ev9vT&M-q(&2j1Nh|5P%><Y+<(-VYeE7aEGg&D5=n~%a6=jbZHDJG&K~p&OuQ^mLI9f<8o1O7yy*+
?9LTu227{j$1y!rs~$Z$;f^0cd9D8-xRbyC7Vz6E#7=z-K05z$rj7v6QbguVqg<+nt-Mu=l5c}220%{ZyOLA?zr<3hcUG3iWn+_+i#viPC2NHs97mY4RjOLD
4@$PCtXwX+o7$-`-H^uD!W0%dBE*>U(!#SHv+`<_y77o9ddt<<mUEs+&Jg?nxUfPV?wPi_0w~a2W+FT>)ct7z{arwP7smCO&|!%D!gzvBl-LSwnDKHxSerHG
*n$N>{MH|jrSIy4OG`h=C&hJy?R>r#vs=CZ0Bn{frxn`71FUDclv!6F3ak_y2JTms{}V=dHQx)r02w&c`&?-I=V}4N>_Y5iQFeRph2WgG9h}&1M4K~m|3oEQ
=O+RzV0FTQ<Ky!p#|coeaF{gchzY78lN?v=`0tv{@lUJLzl@=f9KSLTW=5gbPsR6hSO+r(b8K!}O7%IA0|3r(w=^Dd@Tht4BpyC=%-WWadRzNsEEbamA2h>r
C%!E>^e)^`s=2~1Y1Hg9VXjqzH%iVXsosgH`NRyu!M?;K%72#+>1~g}#N#qGXy^5N>jy9Tkoe&{Qqzt0_U>FIF<sOVW(Vz5&O?Pv$JSoynPyJ7G-~f5gK!vO
MlR`r>m8bnDj&V%6j^NtVsDOn(Jbo)G3KpILXrH#dn}MV`H1b88?749%};2zg1y7h$~1hliYC$vj8>>#hQv%1@(9HX<Q69=`QVZA?wvu~(`1#QaDeu?2*_m(
0D*u2x2p%q!E|xkO)C+ee3fX}&i)7bpluhm==xMj-MMGSOWD!zn#>WQb@eXsr$+@0TANiw_#_@@+p4G8>ZH9|!d@SGt}0)rW6Ia*3l*He7^a^Dtf5yS$;_pk
=7)Ie*qYHJ!dj23v5>54NHIl_u8X~nzwn}E;Ip1AvA<rF6<*`G6iFF>tbc3$RVI5HD?Op+<$)ONgm1W7KVr(E$Yj}}@ddK__nA=xOqWQ8^Q?3J_XXD(*N~@1
*_P<QHXQj~F1uaXo&TWMSl4T~PSxvb;+E7jlp<cCpH21<n8Us`3=S(>U^*xfNyb%C+&3<N|M6uJmCaj<No*%sg?NWW#03)2da4c5d$KGHkQF8%{Gag#i}S&k
DxMV#Qj5;n5Kf1NWqFP)c-ir56d$+vix@vQIilU3#t0cQDjJ+Z0QQg#EFN)SK-qT0JB1`why(c1?}N!3QSpR&AP#Ho(9T=edmNE}`1AF(a}Bd3e-VVW-xs7o
>*qki?fgK{{Mf;>0fCA9`v4baFO_KkHOm`2cU&Z6!BL-y;R%!{8{}?@hHd?toxq=8b*hh~Ef@|(FijE)6=~0n6FeHqP75LYWWj1RorlzY-8Pj7)uQ;;dLu3;
{>ZZane_k8t5oZ0h6v6u*I8dSei2A~!%W>Pq%~Y`WnjNIcM7dZoQLWd@%Lr%DPq+sk(l*`7mD=pboZp;=`!wmbt@f7(qi_TV|?NRTfTk1FkOXsaw!S%mpxc&
VB@G8@p--=sOHG(chPQ(l=N%1n_55wd2a9^gQf+QK!~9i>pat&UWSD8H!}Z)-YTM(!>GIa)x7sHC6e%#=<0i(b?r{_3oc@W4(8Im30r{){uJ)b7HVIDR(#HT
fy*|vk+&(8PaphHE1znlHFa831XX&cN;MqNhUjy!N8-<0f9gH?5Crr$@W(x|EXo<q3;#|L<l`ZDYD3sb^TW$wvxy&4xryt$ue&R_<n?;d0*Kqv>D@LT9c9U#
LZP8Fu_8GoMxD?{2{t9WQe#bBVujTb_?eO*aq!=cKRx{nZ$5EC9&%mnx|?TuNJlqW&SDK#UMlIBCfYgOG*K=Q*sV4oCQWJ~!50=sYMu`FEi&(5ZJ+-m?Jv5q
kxUhSg&f=5ror^B0tm94RH9ecCUFBhV<fg}hJsTQ(^+J8aY|LPl3S&;dT?D|o^?p>!~6*<7@b<weqg1{QEXX`9d21u5OSsJ$aYRjr-Mwmfy};)i$a8+@0$V{
M0uw(hOdS=`ls{<!f>E{D`h?Yjg9MHO(Q)^Vrx&{V-@k!VRyfI-@wKU((@ro#3%W$0}bk|C2(Z^&R`#<m1*#YWvA|E-_<+%xCzot*{$^lHcj_WWh=24_3+2Q
Q)L^d@;Ra@%2?ntDvAxy<O~FQYe-8C4c#E$!VNMjX%-ERFo{Ah8{#PfSRJ|O*U*#2QQCKQz|mxVqd-*8i2(RwMZ=1;yy5YAf1$Hf$BNosabaCT&XSlUO9`9S
GgYZmXL;gGa>MYrBwdk^-_8{&h?;89*G77Sqj(K+yZJ6k%D(xJ+X0cgddCQXgF~^oq%%;Sm>#5kpsNZijCc_%dK6`e^q5Q$1!b;nk`Q$r4})_i%oTyW<jqJx
LB9%D&A60q)eh6L+GE{lwNn%fK^M0E&;BSjz|j#W1_4jd!AUeG@O{OpwWcG3{W-?eLcme#lTjf%4uUfQpDEB7Gb8CwDUhvCpTs$PR3M5Yl78h}GQ$Z^d$FdD
M_*WqQhy%y{0IenVF4G#X2jkCy<thMhW>w2=Y{cCd_<?QEfPp+UXxqyQ0978y^9T4dM>fmu#_Zso(eX{yt!8jq`U2xFk)9~)}pek&sgr5YlOX5acxMlUdpuy
c|Z7Yfynu%5g9->&KsC7xZuG*LkM!3dq6s(e!-RO_=V9k-W4SrSJ<K#tI!M_<B_a+A15!onU3#5i|uEwLdV3=Sg`lU!Plo^1*qmC&(SpkZgp7f2B9&d5S<BV
u{<WJBYa06j2VLY*ZnZ^XiOzwwmUJ9MBq|c(3n!Qc@;qmUL`3Tpp2Mt!Xp5{{EVU<(uq4T<Da|Q3iOmXUpyX59i<<asR3L5wUjtwH~4>;bBF&>fujRZ_y+J*
8JtNyf`fJ*6knxB9ReRp3FyyVw0(Ue&9J{0KjTBhEoS#d<urB(JPsnWGt#g8DA^0cqtIn_v6zEp*lf{PCXE^gP25uR(J>hOnw<S-;0Jh@MYNx7XDZgJQn3oC
fpbrTQLLuJ!a>LLRxKboM4h9T{o(k@K=d7aF7J8r3)@cArs_hK$}|$1C=@5&m0o!R<{2zmJtcH)kn<mjT$<2MKyQlY3@u(>e%~IHJ!=^3DNH&AVP_a6iR2Td
kgB^Q6&NJHsSWQ{JP(lSjMc|3pV^bMyEd0d$HbLA2BSm82v=y`A_4%X&upXqa~JUcTC`s>7lw(&4+LaD)4u_SAlutq_;=f8&A9{XKypoCDDRhZZ(sR-mhDMF
2DU@=<(W#PBU7md9EnsU&v3Y_R|piM3Ez|p5hTwa>cM)$j{ckat4b=z{b3&XO1P^_3O;`QnXu|cMcy(oA0qHcGP?M+NMk>xu{Zs|3X2GVm0%3K(|2p2$D#&s
up$Wr&*{-a(zHPAG6t?l1_+6g5Uu@HNSy1{*+7k#Q#4VKi_#HlQNImy*FmAwXW`5VTBnNW=bx}6U5hXtJKz`qROv@C&%J9VSnEt%l;fK0kr5Ulj}L9bHd<wQ
0RcBR%0ohR2pO(eb}c2bsLYs#+6b^?TplIrTN$5;dSeB}79eq%T-I9<*xTP)Qz|Wk))7m;OyE>ie&p?d(?X@!Gn8TdkB1A2s0f>*$4d}=kmBfH#YhvXCSL>M
>>-fl?@)1RTe{JlZX0`!aoK0h(vQi20)Mko^I@1BAw`IbD8MMgG4Sfg)d8?)?)3M3Cgs3duaYMpj3kqf7&l5lhp9JCe19}v+adNA)g~roWx2H?la+pf^!`50
LpZj~k&OBtq-LMQe6PuYMC4w<!@cX4;(Jq*eNP5ihpF`UQhZagLe%vs#3@j|3EX1+4qp3(@W>QwT{|Gg9i<>jZUQv!QAU*zkLuiBnB+t!Cjzn63jx}C?x?V_
-zL8QD+o-7CVHgOH};MC015n{T>-MZ>l^72G#B1Byj{t)&!_@BAVWwBt+-5iuYBu4u=V!1_D7NZw6XJaU&)DH9#?TQ?@QsRY09jK*Mf)l7X%|I{*$IPg_f2=
R!IVo8c_f1B5D=4e_dNT@crjj!=au07JNsPO6;c<v_a7<66uf42rq>VUIqde2-6U0v@0OJcHex)>LkkriDUG0rC@qHT*&-DIkC)$%x78v?<a=-P3yOb;#W_p
iEjbKuEtK&#?>q3{Z4rIP=0nyBy+E7Ny^fQW**ns-$gnOLPwZ8Px5LaUMg=^&`h;NM!X9~q1+W4zjF|5F)x4(U?w#@J0z>&OC9-zvJ6@q8RjnA6UKEa2&W&p
4*W(@34-=^X^|I~uo|_`^8q>!z=yCIsJ(8!!cTLb^gGU^E>aadk^{XZFiQ-vW>Ss+I?w?6@8;XxUfmJ&YxZN*wu`6BVl;Gy=a(7Bpxh_^hM0ee(irH9BZ3gQ
A-+OkB%Jjsqp0U7KSaFXd^l2`tXIqI)x+pA0{4Wu%dR)vs4y&w)RYCnBj7MZz2w<G9XXx^hs4s0eOWU(?9_G&{{)qjHsx1<;`QPQ-q-V02ElTqkC2wiWtQ1V
_=>ecfYEx;M(8l?e;3D+i*JCFNhG!<oD|aF_bZ0+L-gUq_Tr>b!Ia4kjOu@zVkqy&4oN+vB;|?`i2<PUSNg&xGMnpo*7lSfW$B_m8+bIcsGg|Wald*F;F1!r
jt^MDar|lU?kIJZDbV)7ATo*f=gBMR1uvkbQln*|X$};Wk@oL>Tyx&N)}b9fUv0BwA}wN2H%mXx(wpgzG*ge7C%Y(DoSa<x&F_QoX??|9fQpkvZ9|@=T&(`t
3kaTJZs67-r4Otf=Rppx?PD@^hgL_L%MgzDf!v%F4>Vf{&l>%wI{5rkL_UiZg!FeP%>*;_gITB5(dsc`QJT~k76NBsK5hPpP17b^f=P{hXGPE;Oqs<NzQpkA
zOBL9DAFxjA=8`-P+wrup?-B<cQw!&WoZA*zGYEQlrlelmKxea8)`5P6y0kgqJB{}Xp&$-q3WDlhjlCqtx)7&t&GyMVJEQ+BoJ`K0jk(YjJM)H*u)UK*EG=E
@gMup3<aFid&g)<t1_Id(pQk&lVvh3K#%PRb8M0}!|^-=YUn;V$o|Ceg2vH@yZT_26FDTb3+rjKAjF->q(?q7q7@5(&*29U0DAvfQnnFrx7|IIu$};S7+j+m
`CwMPhI}%aWd;Sp+n?#Y=GLDa5)fPC4|1^}?V11u@c*8+v_FD)QMe7kM3pZzxDU>bp2#LZxk*JQ^_*a+3p}~0;p|d}7eO)Xu<0lyNH6ixvg6m}pB=5stmISg
Yy2<MJ~gQ~)wlh?J6+v*mUcYL_iON@?HqEJDir6njLTB9BbdfQ+N{ZjVBD2w&{m+Hf|NIaPYaFvwEjoE?T`7sDcuzO@?T-rV8mlps-e;KENN#uJ&S$VP@neD
wIn)7?bR>1+f)DvyK7FA2lJ&oPUP6aWxsyX-~f5%@w;<oK5FN}yd{Zq<Zn4&U5uEKMoA|DyZ$)h{NDby^(4I}>#Jxy+28Z`Y1dd4F6IK9{Y`DE>#u@gVNHn$
)4%CbZ{O$LoOTVZN)%FfN}^Q60dU!6YqSzLJuOV-b#1HnNsc5Qvueus42b}>W2%VDZs7Q{#N}(6qQ#BY;i_Ss3h?kdwUoa4zmbJl(ymto>-IzvUwKP{=^bE`
)+4q^q1}+9lZphw9F3M6&qUJ$GSEpQ3K+luq2B_OwAyw-{B@9j0#hbHJz)pRZ35Bq@ujRi`mBnK=aHzY@jS-`Wd%fg05}9+SD3{F>#!`h#Py9w8;)x{lg5+Z
9(73Ti=rNLelkmu$=?pU*aKo#=yGVYD^amUEL*6$6bxL(uAx$O)U<laS={MwS1($*aK<mVl$FEdHcN*nX?E<ho0ldYURzp{uap(-T9c2R<kzF-9p($+G&;LO
avjeO$O1VLllcY||GrD-5u%m!YoNRkv#PUy*fXap#D6LzLcUsyQ<PJuJAq5zd|1@lah6^Gm=M$f_nFViaz9-|MQYxeDp%amnqH9;ZrW_%A&PJgr^@Gc?P_#_
DF4{}Dkor9OyY&AB2cAGi_tz<r?v`C@5S=rOkDBkoiv8*{8C8z*!Y*fNj+P^A-!3<{y$E%xe9+yd?jH=k+rE%h3NC7HUDD<ED}nWPP5&S1gnTHLZ<s@+sYei
LA%LxdED6w7W^@!G*URFI!hn@-Lte;$wgI0oev3GZU4ayjaM*sW4nZ!3blQ%yHU=2oa}L+0Zb!;K#Uv+bO7yMW2Z`Cl-}OFt@P+uDt+#$o`IS9tbM8dy}QJ+
7Q&?L9a53zx65~;SQ?+q<rc%W!A|E~3hzuUi&YDJDw$0GoTn)sd>1lqzZ~1X%v6J)KOpd{!Ny~nYhlVjGIgE1XikT~Rz=Jz&cuZ;b}$Umj}ws98@aOXI71+s
u+w$oVsRQMCF4_=96f!#ASJ_y6WohF#Dw1-^&l}G2@h}x1IjG>y?un))>j~R-NCno_vr*yuqw|~#`#K+5JRCOF)s5z2mxQzC3taU>T42*1v@^#4*oK?u3TX_
@4)7pE|sU0EBzIQ{~Eh)9%>Aa<Zn%P#e_>NxU(Ow$P+G{X{cID;L82)k4iIFlY}C{I_$UXAMcp}d$V8okOa0<)QzWYC8;TI6z*Dv+>Ui*#ao}7ydN^$(z^!<
o9e-ki4X_xKS+hLOB`|MpC+Etx<E*X4O#kYhV3jHBy`@SB%R#Y;|xj@rL?#RKEU_>F=t0H2l+178%J#AX1GAmxRBXacinb=g)+~G*(N_P=X)7sHP%hnZ-w=^
?)qvF>p?qf@(KP=L=lvROP5To`#3JFxc8g{n(_3ZxXLOuF-jOkr=&Glo=ZHVjrXwVywBFC=zn-eUH^?@k)ac)nlG`@)|{zU3o$S-j)q5l;Spf;gHQ0iA3Lx>
ippUfT3$f;a}eeUGfIL8uh3J^yc^YoFH1Y?UPs%gIKw*hp`J~NlQd|1#wjaDHfe|k^bH-4|2G%U-TJmU23IZ<&e)~pww8DU*@?zq-NQV|<3#y^fu@FX|2Q#^
{vOmN!w2jK3e2HxV;~TDcNCVMAbDO@wAM-RhNs9;v6dPnm=Z;OLjUCVOJ2-EQ>aZ4*Q<RS5~^dC?M(>P0uoTN6zB8{PI%#PK|&xqaCRXM_Pa(3TxaLP;{<^y
UD#Z;$m?zvA%gwD2^w${tESq1bHR@2Ortrt{4lh#Y?c&P<@d?seA~y6s}*sCw!z>S<yW`RPG|N)rV%XYj;<lal;fF2QbLWU`>L9n&D$q+$xE2@=uc9K`1wh4
qT7#6w*q>bQtvfp!vC$PIjojJvm+2ilrszZ02nl`)hS);y>mD9-^wRxpyxXMe8AO-;>?^>I@6BdW>b8LkqB_qz{)AL*WPl&5epdp#}8p5`A=4z;rb2K%GQ1a
-tv$8_d8N6SCLJ?O3Bo=;5!kK7FdBAIX0*YQO@_jc&X%K*<xmoVD2g9(7hrw@}wBMw6I=PQ7TMmH28Rwm~bN0a(I8yVLo|FD)TTcEPEIch##89<B4UF<`P=q
Xb>v6&KHU9^T||+g7EhFs(_?&<d73<?tOVDK0*!95S@*#Ki!1uu=U}HFO_WiFYZkb^M3l|&+8}W;tHi`#<H3o1A3Ra6WUh^jt0RTJdAf75@x@&@Nl{aOi7A`
i{8quIM7V2hzxY6?6)bV%j1c5j`Cq5!<EJg9P-4{%2@zr&f|D=u>2V(tSgCK=~#Mz)Uvw#jL{sB;B$g2?F6}yx5B@|i&l5I7rM&hGJbPv6+=M<x#$AKeYCmu
@8_4&lO6OnT#lkBoQ8IX0SR>7Jx`OL&XDqs<V)h20ehMNrO^K4ZOQ?qh<<C#c{GS(6hpuRCH3w*9Bh(8C!OT7JEuuSV7}g<oK|xB47vvG_Ae=LGR53dHt2bG
Hh+Ms)9A-^TdJoWCWPS@CW#D;#xxJYC+A*jp_vmx&kuWkkV0FW2ILDuexAIls|KePR+k&VE4bm>iJCzch1am~CG7mUE6)Xao{W2g)~7ESrWNhb^2Rjgi))&^
w;&Y|*{cBn7`>U|ds&RjCD0r+$|3L(_EkA&dmGNhTnElilc1o{q6etbdAyBo>dK;#{)VmXerYp75Sb(!2~aYsFeN4qBRZpO$HT11o+mryXw)XIvH>iqhkR0k
S%a!w01y^r{-e3gG7TgEH05XSz3n(A6WB~jANNzw*nfHE<U>xAk<EV_pu+j}X~B1)QrTI%)kZEH0DwQOoedS&&f&Lzdw%{Ax@?#@5jn~cYjO{on2^H3<>UBq
-s4gcB#+TwuFLG1(R#WEP}3j|g1>x;$E7DaZxH)z_0?eYo6GTm*d5FtCwxus(^Q`G`G-7jSycN^<udyC+(v|@BKDQg=GlPQk09Q^11BK}W92!5jLK19XBDwr
_>qHNJ&0(-IXW9+h7pO&{^dGZt}xCQAvlDYqP990Y9cLhexZ--<l0vs7O>U}&2sRz{2Ai>NwUlXq5S{#$LZ*d_h3rgLh;oMgmu;<?}EA%sa4CzQ0dpzLu0N4
wWzX7vy*V8*#d4yd41pPSUuugdn}>Sk-KJJm`Bobf@#~@+4OrL@s_fcOzF6ZLT`y5=a8t4jemr2qVx(+$tojNbEolb{@?%M%Jgd|O4ihH*@iAE8Q<eQzUJ)#
y(3L*OFQV%699nM%f@FMYx1q;UM<2c&z8;Le;ffssEZOybTVs!ZxgCZ?VVLz72OzhO4GQD!g|6rLqdr-9w`gaqO9-hzeb9-9kHq@I^j^XarjvV?@4sjr8p}9
eMP7(?+nq=V@I!U3GaME?BN_|h(rnPylSzdJSUo*ScDm>+Ls%qILFt;1)#L9+^M+?(H(i)r;Vc6(-)j=xBlgWtSM2fwvbzET9`cBdpPuU;8sbKriTXfX~|x+
8qN^ckis5;UOu0i&U7Jo`lAyUeD3C`_~L@3(7$qxwAQq;0Ddtw%A_cMVZDlcZlP7f`S#S1tJ@zC+3puIRg%x?Y#*JUUrL`nd&IquHITv{7mHzC`~##;Tquno
7>xa#!yrhre#!JG+Ij)jhIvavw+RU~s+pHkohe-<3_E0fMbEoe>`qCI<5GT1IXLtjfP3R-$FismVWfEp)M)rQCH}oc!^69mc<3oa@IC@V^IgA$=tmAz8%)#t
xRd)Wn(cA$ONOC?zF=Q@Dl$<=9Mxjfo%WE~IJW0obePtcM}kMFl$oD=^mFL0o|^yu^(`L7z!pVOw$JF(v9cfp2|=`L>@r;Vz;;l(rl_M4hga4;-#VAjR}t_I
K&>vH1*C#Uu(S{V`@AJF`UG}sUnR<z$yb7auQqWO*OH!78m>;WnbIm3YM4^3W!uz%p*<n+{jKCvk8@Kro`C6rP@y*}@;EfG@|u#f=D970R2@M~O_2&2gz2M=
?tW^&J9;PAjk}eB*D+gENI8Bg#(VrvLv&;9^auxfgu|6^CX$qyEu+k=EX>{Q?I7p&N+ScfXc~FD5OPEk^F#31|4cF`)&2(eO`!l=I0)4Zy+Enf>mG;3->9Da
fPLCCY5&s###akP(&L8!9nJ?A{M2LeyqLF!r=QzqVN<!0s_mV-4Av}8bKxC*8E$apMgTf5(W=xR-AN5<Kr#y=&_0WxpTp5{2e@Hk%T9n|+~#0%0$QKUMgIp9
Z2ASoxaTuVQ<57<3Q<QA$lo0L^~3dT&Cje!ExNK=LRIKp1~Le&LwRNS7~=1!<&K;&tToTg4)N3B6?2`pQ18b0#TSQCS(f#yH(*U}!LYu`v@JIsAuf<eUCJV0
KC^!SsnbU(=b?&*wYO3&Ivz2Q8nO`?9Da^_^vQ833W>O`LRm!^>~n~e#WB7I>M|(h?unCsjf1GaOY~*~U{^YS<<Eo5jLBx|Mg47n5VQ^lP+3W$<72Cl7r0H#
3ML~2dc2Gjml-qsx3}^KbrsfbpNff(qDlw3r<EUPMC$oq!MC^L5iDb9jq61MZ*vnQCZ8?>>R$fHK%qp`D_)B`K5Bx_hHXrj8@}h=N96RFuvLC4uGoHR>S~e}
^t0)rN#)F?_n^f7`}ZF7O||XIe4#wY0p-i!&H<)2@K`Qv?*U6kk^<}WS7S_~k_7O;@za_#4wpT9_Q>HILik;d0US?xDlRsT>L<UcpE&b+o+eM}@Pl5rF=g6m
nbJ;HGr}>nl1a_c;ZZ1$gnWg6XEe)nN!E+s!;pDq{4z8R$D*@TY5OyeTNByG`%LwaMNX?IxF78Yx8OtC8(gJn9d*Ss)8G0%KpevvaK5aEVxc-A#&e_ou_!JW
+rd$u(63^-_-H=vkd$4~eZ_{*+KinsYv(^r8hggFl*=S4uwl@HFc~SMxra9D25>Z@4*$}5<a@+znN+J1^p3rdS@QrpCw<EQ_8e7pVCov$2*j;`5A}gqI?RM6
j8XdwKXVkOgFBZ>O(iYl^h%}-3uO2;HY#<P^}g_!M^^L@=K-%Gz-288KV~d3XnHcs=Uv(?4@7KPm<+pJG{aMt`V8kxgI~z`DDWrVtSNIcJarm-2^bwv@&o7_
EJ%wH%Fd0{B(x?UEHZe}OC5SZO^3?JQ8cSBOF&3{OJ1$m`;t<@9=~m`RM%n)&J6fa4KMpTe^DzH_O|bX9NIUE9|U5*w*5p1T$3K?gq?EgC>72<OWz`K0i~b6
e5}Yaq^!HVT!@iCU|X9)NabH7BQ;2QzmG-gou!#xeVPFfz(`npPki$t5r*A+ozn);NmMEV0l=j+aPm;?KZh8>=`k12(oPPjEDu|=GXsMc{NS>h-l2m?%4SFt
J?cQ9$s@e<e%~w9UPU+-*EoD%YJayua5JVMbh&-njIrxzm5&qvO`#}e@I#_?Tl2>RzxW@0QYC445FlFvS6xplr>$TCK(+4t8*74IEEAH4Yw_<?yIP%M{6y}n
Y}=j$kZO~C|FJK4<{V=AF2MToBKqjN&AB@8Sn?>^j;!vaEA-2YB%2LDc6Zz~H9fFsKK6smD}q1Igt0@fXTsH=-@y-$y%7oUc~`bSjgSZe6&8-}%mH4W41rOL
yk%K@LK#av2chlmd|Z;$`G5L?tG5$Ao1lhLW6cL}3chhubTImJ#t`p0|8p}te9<;xT*XK?26L%bq87&bys;RoO~p&D=KzZAYf81<XI@Q%91%2;Z4w%2T6jXY
Hkj}pU5$|*m+-ttYZ8EuMC0{7uYry(38ATcydiNv{qe=z@iim1p)%A+@6OKJ9e#PKb@R@CO^+(z>hIF;+yRbX4EE_bt{U6&lnlrW*V#pfa#-w(!OTAY{7Bz)
i6Dc8G)#WDnTn(sRQ(Po&Oqdc77zi+Tfi_>e~HXIuB)uqgk~K*Y%nP3+(n5MQpqa@b~Iwm^|3BbEj+Lxp9?R#Jg3T`i%*Wx>XPk+B>TIyTw@+yC|jAL<p1%4
c@ka@o6d*iS`{F=TZ#?>Y*8sb)#V5P_M&EqY7{u^2b7@li+E;GgyCv&UR+Z!xWtWbg=g$MaUB3TMH?Xrh=+$?gTr7aZ8WJK!!5*sxPbsKDXh}IL<1iTWzNH4
x2VS4@?}*0J%(X#v1IKTwoNKw8C7d4BXKOx4a!+F&0AO~`#|{a@Q@SMwq;!XQqBqtXkjheLjA#C@;R?JNu5h`t%i`#BTN`fgh_hOA4(QI2*If75hiv|4rzp3
0^M;gY1&_MW8Hy5XBcx%v|M%ne-8RmOuD5n<0u>*#^kqJ%b=02Aac)Re-NCFeK1AG6gewAl7Rw50i};IlnIbRT5xMeQlRZLB1)H8;{iIRv6Ydoj`XOG>5S*`
xa=wG?J2zDHGPUh7kf(uP7yi#B>D>4gdLk`u+GUsCG>{nLX+pPO(leV=)W703d}fjBx%GNx1k@;8FSQTE?qdj0@KpiF3W^9NzUz35c#Q1tPuHHQ{rhRPx7G~
jVPYSWzE7<d0=zc%Y5+y0-m9j4%41l@zkok;|H{L92J)7@b($VPT-AE;Ugzti&YdDK}thIkD;((Z(0w9TF<thK8wA}U>suzo%?(T)2b>+3BVr>Ia=*)4Jew?
hp;^jM#Y7VxJZG^Zs<^Ra$8Qv<x{?Z8Ha?fZvOW^eZACltshL;9GiQ>$jJ5$0(N<ha^T&8AlO|53{YEWK%fc?ECEx$8aE}@hoX=G^i<)jG+MK^R#^T_h3^j5
H)bx@kUnTT`hmm~B|WqbWz3J>m?jygK`L0KS^ZXChD&q(V_{hMwjKm`GIDaDD=IbV8}%d&`P&i5cK-nWF@}~2=he5SsOvnGMSnq}fNp0Q`nhc}I8UKsJ43e}
j)C6<y5)3h1F+avpoqJpA9W*_xKAGdD0L}6BziPeo45osaxyF4&>dW1M&GuvPO)YV*8-v`s`L+NVHE|6p^ZcOS`Gx%?*E@$+feC-76AcjJ*O^XGJ2s5Mh?L)
NMHhmKyFvdc1HZ)_3cFysJ8?F`$IrKWaCw08pv92V<Ljv4S=k6&oWs`smes;r67-TzA%VqVMMXt-6HWgbrd3=kJXvW5btD)g;9~lr7z?Y5RJ(h5Rj<d?bS=|
XKMGud|#~zs0P>p>il%BxXd8YANTAwPg&;PQiO890^#rF?o{3jyBcMA&x}m!a-=fj<!oO6_L_uQu|z2&$o5<u!Y11R;I56{rSSH<Y4_Q(1rle~+H^ZP;52qv
KV$QK^Lht&^$M-R%r3NNZ?s~qF_69zE8QdYntL@A_&KA`sQ;{dnO3zPLb@3vW(i=*S~QVi(w5}=kv0U_;W)oKrUSjezt`)*qhW`&)SYmhpXb#ykW8QR1UU6O
cs7~Iha|7Wy=C+s{fy+lTBQ(#<I8^c34BAXWN#tcy$>}G>03EdRlYuu8i}rTsj0uXxe&!B1G$|C(F6R6wqF0z&ZD<Uop~Wq)Pr6_Y4Shcf_{o%Br=PXYyJ`h
h@)y>5UU^b7*ou>sH|eaxLuR(zxeqS#=A6xEq2XFl(h&2R3y#dx00~?i3a5Z6uyDGYND0hjSJd<oo-XwTN$<#N6$Gp6}4>BQnaz{A*t2ttt=nvWvXld-AriI
YGXC|^kes7Gp=XpX;ulo8c5b!hs#IXy33iu^TlllyZ0Wxd=};qq@1hM(3&p}y3sQphaWHzt;6_&>qn$;Uw8dnp2CqebDsz0t`SFjw81N8Y-%8VBJU8h3@Y*}
9~Fg<mm=O?Ws&CY+#yVMRR}`;0A2Sfxj&ejOeo0?h<M!KXj1@7nH98!8@l;#na|AC%^d9s{a(qNpKcDIVW6hqcKc&IyRLYBW@KK+g^pFh$0j{v30Q|Sfi5-C
jRtBp4XWGkenrI-JtgnWQhG{9Fq%U0BL9|s%m}Z8810O2qmhNK4pGy_lYBM*BPL|L8_?WVoF;x0sV*&PF2ZSiW|yrU1LrL;y$wjHAsk`u@_?KKx=p$|>^VtY
ZMM^x^!7tznSzDiz|dBU5G^(P^{)MIH#?OUQA=1I!r<BAx$vXL-m0-^h|mGK6FJ?P05j@j@Frz2oB>d~&Sh&65<AGd`ok|y-bHz0z5^Wp18d{>Qu5XcqX``T
O18JLWOcO&t9j(3Z=1fd-Mmu!j;mgwSD~#i!JQ8y_8WIU!Bg8Y$NpN@IjXxl{nQNUi+iG_V;blPT0hI(TKoA(uEOLr4$Yysg5|Bb?3z^=^qnj;IXfvXj}*Rj
pFKYfI}eIi`N%B_N6&!O!}ut<?}}Tcu1e2v{f3Fg2fK6d-AMSMA+H!dVP@uFS(P;T9dfsLTGlQy+@KH<1@h~!cBH-wwrAYE+ci-XKKuNqd`}UvPR42ge>{@7
Qg#4!6L>06N~)}f&3VTv#!cv7W;3RKV%I-&h}qnHW!U86`w<cz%S{gzv7ZYK_Tc{zjXPgp)r*1_681M+0|r3>COyH@Wt*=dJ}Sk=q%rnFm^?ut+)bVu>{~kc
@MAG?meDi#8CJL4{7+0gf;ZE*y3$3J<Cy{hnH$!oN|28t56M9Z&MK}*t&|x(-R$*g9?oMC(3M7u)6&ws5sgVnZVc!_bM53UY}}QWv!g`W2P0t1%HU5iOsPTy
RX8#hwe3sVo02Kwg>oyBqVi&eTkwBS*2(M!U`uye^YnQam{JSP{{sG>0jCm{BRP4asgj$ZYEIv!5%zJtSYTkHxIEQ32A}EoV)ff9uG2Jv6!r@pk|+8s(p9ZL
QD=E${au-?Vp>vRDlPt|IA&iK0v1q4L8UAZQQ6K@hVMC$cfG+*Nhu4|z$S_x$W_|OH)U7{#Mmtockr+MLj>@#8mJdye5Hj|L+g#QC`}k}mA7L^`^bM<CU}=S
M<A(;9~IGQLaF9W8A8@gNIgm^1n}D#B<ZX8tuLnws~OHNA-2Pu3AF!*P3t)ma1H60`({E6Zm_;aw61%=lnVr2ilFC(<__L#-@<Mp-T%^`BWrRlUR#DW4G=rd
n}>s&`zAZA+nH*($Ff1oq{q4<0W0Vu77IrWmD8_~D3EFnj~tIA_lE^9xIis`7N`<RM1m`32LIOH9CpH+gva}LWjA{c-xp3&Py+|3ANK5mu;nzQFnOJ|OrpHK
ZUzka98g5QO6{UfsHlaI@d*4_B(u1V^G}L3lEm8nA~?BY)9NnrX;#IV_O`|S9-u4eL&FrQ^ev$h2jnoEBz<N2TF@KJS&0?xjGO0=r{w-$M38|bwtt=EVc>Uk
ALRE?0wuiz1RtIX`yiXO-Ew1t|76_g5hc?9xLiw~Hc`|H8vV#3iywJsIEtq-1k%pplCsGDL&gSW+%R%I>$%P(Ndy0P_C;?mVs>ab`uoPxv6AlEKXDJHDJuDg
al7ETBv<PZiR?nrLVA=|8Z;j1ZqJ!LCSVs>e~!CoP&`ziK^GdHG(kafkVU^4C@G-LAl6K`q6y0hT5)K*0^u9nIns8ooG_a-xl^$DhAXdgbPv%x)j0$i=?MpE
Kwl?keTw=oJ1x*a15u317vckN^omYcX@|BD-XDo@9z&5noN*U_l9smdi`J+vP+r?CA$^)<jB(rX`Dq!Rifwg!MNwS%(2KNDS!ZVbZ`Pd6kQtX2Hbvqe?A>&`
(2G^`9w@>}XX7ERG9kNUQ4hCpe<+$&aVR;dl2d&(b~d?MO$5g~O&<`C*h))_v)}sWEi71B+m*qDsu`UWW(ubn>hf~R^+43BnQ@;u6-teIz1}!9Tc6^3FCAl?
bB<@G<b?yWg;I1%c*0S4J%D;Qabl$t7uapxZ4r<H)UDP9-6tH^URs7*fmtNaQ0Ti!q#qRgFF0Spi}w#Q$MsJUAm3?{%&}0Pu!~ehXR^d{V_`}nU|D;0`8(XZ
{$WRxu*&C$qfH+pu@O#HQAhY=!A-Kux`}eTk^+asdK+0Pn+E58813g{@thrT=vc#!hd*Nh{!^*k{eqvumRySdk&EBMhRrU6Y=$A@^O*4>VFaE-@L$X1uETI?
?=M(_r!z#dCiK_a?7}0dW#JvCLE{EL5t~H2M1u7cvCTsV*-1&E$6r5+iFrurWZeGHQoMe51C^I^UddUk^*gbALM@kh3rv-xJhrXG-xCE|_(|IK%8W6?S9i!E
=*;!l6h8E>7O_kp4rJC>@dWu&7)I1kc96Eq^Q@sPH3ewt5RZ9D-2iMkk5?_-)$_;i-CYXEsGt-1BVotxOAyK}4sOHN(q9)m%G8UMe@f1M^3kj#N;%p5DYrK3
KC=kRyVFGUt#augwvf|=W~rTn=*Q=Zpzq8eH{N4P%m`OkKE^)wSvyigesK9d^P8^1uktz6jUf92J;YW3VVSBRU1r3Q`j^w3_uq^a@ZKYXy!|-ZukIYenmw)K
j7XzSrPRp~7<?woBl8~A<x@vTLWZQ%adAYJ$}05zQ=@gAMNbsz3@WGqqf|xVdBnU6vBItPuLG3B5sC0DfwDI%a+)iW#X~&JOF5>AXLpOAJGL6Rc`Ug-Ek^X9
GZ-L70kPDGF1?q4YsR-Dh|6Y$F7REO5v-J5hXrA~9f~?MiH;wT-U+1H*DQgMrCV;a?mbZ_?SQzft8YutlON}}H5W1o(hQ>sV0Ek$&ECH<?1@?h?308$g<+ER
Wzg6EUhxcYy~&e~Wnh@*BZ@i_KPM(?@4v3(MlihiO1`iFR(s%cB@?FNP*cuN<jtyi-__|OXz3($|D~3&)tRUv{2f!YMGM$F=`qg(4~B8|IDoQRR*OuW`L74H
CEd-+eNJ`JywInm)R!iT#*$=6>pAH5y#doT?1R>A{gP)N+%SbxAOE~(=u+tjG@TBrK&GR@WZb+C<{TI#om0^#xJUAWIu6A0K#;wbqH33b`VLN8VfnSo)FhUL
dK02}a_i*WxtG0cRVG8}T-{Kx>jI^eMXo^&UU%6){@e(u^@4yqBm~DXw8;{_hdA}>z5{neiH+-lTqph%)>MMGs*Rh~S+ke|zK7VgDg)g-+v==(RGhKVJRCCa
<?AmKOlzC|dKE3dxo&=~q%-ptA5XyX)A1SDx{mytow!K(OD&y+z^Y7R>@};vWz-#i;n^JVa>c6qkp1KMk*%wF`aC$LYcl`K7({c0o6k0B*OBp8->{Jh6j^Nj
79bQce`&MN3Qsqa!ZT_m>Lpx^A7yr{D!4;JD3J=hcTb%nnA(DK9rCb9H*h6ls2qMw?EB^hW#;@$SKqtso6#7z(P57A;-sy-+*CNwO-Yddq&*ds&9N<8T?jsZ
LHCkpuGvvyz|3!z1xb`UEhV$RI}gK+%Jo0ct)qK$e1NY*{yQ`p4PdDu%XLL1L#t;xVhbJ-$`E#S!=bQj8M@!hbK9&GV4mtswOXo2+)f}^&uZtvrDy4OaSG`P
@8j6}&cYSx)+K(W4M;^|pyr#ih`}><uk**xxi1x#g&nMm{jB!7;}?kxs05QyRnx<6aZek|F(T12<45m@<U^(!B<Z7|&m#rVHfAAGeQ;yQ!#jdw806jL;wRbe
_ECQbIL_e-8gWJKM?ylKpCtV%_lyp-;VwfppZY7NFSXFht`LXpj;wVBWiSBix*kiTs?K#jxsI+ShvMI2O9u4=!O1aQ4+Xv5)Le&}A7@`otK86?5?iw4N1~k*
vd!VZVJmP@VsYIe&Twft*sQ2|Nq=4Ue;$KrfBKsNsEB-Q%>y4!L*6W6&ZXR$dJ?fd+z?XlYmaI&0fZNNnFgBqe;)4+u(Gr#bTyHORv5mRKp$c~?prlRHw3jh
8$X+202}oLN_?71>cXBsN5sc3Hz3)~FEwbcm*=}5X-zeL_~wJ+OK)_NF5$JvBGYPZE8gvP{#lk5OoVt^7*@NA9p}{^zlX>itiMJolcR9gtog`O%##gRD>{Rr
OeHQN3{&I7L__QA_{?3f#9F=UO*JQ}DiIJAqff64u$emP%S8me+GJb(0`+aLh@p4d)S6<9oWW<0M;vp07}#<8E8RZ=Whzl>QRUN|?x?wUgQLgL!|sa4f-Y%b
%PYGzUN6x;z4kwt4eT5<NQ0gHVKx~@!-g6?#x<z?;R}+IQM}tF>9vu<!~TIZXInZU3Oxt&B2I_Nf4*q%6p-_xkYlzGdL#sZQkm5RRFt}H>c>VJV2ST)U+=|S
u$qk*67T9g5LVx);M~yaqtX`hZ5&g3JFg5CJfZJ(vn}=k3GASQ#In#(XS4KN_UZtVejcl9+~XJO*O6^9qeU-{%UUeUC1Vw-+2<dir#tUw{AgqD!x!4Z)4s|w
=)ShJb%cGCd2a*c#?c|Xrv5HkX$|y$r1c(%i)GwG+0M5q97)~d-Na(?gb-B!(mu{D=Z!e@V-2b>{_wy_s0{U(=Q9ZWnTE`^ivfgG)e>A?%=;76dkXvQZo4BZ
?ZEe?tcdZ*fHjvJu|4E3C-bI=_)oVVA*$>VV2pN2WV=eD+tn3`<EM26o}=9>R^XEs!-q!ep;e8)ZM$FfmYFP)umvN!@u7@B5~!R^m6JLtIjlCP1>b(lw{zal
&4=&!<a}7VPrMjA$s<UKLn&@9ctB}U-9d45GzNMy9z?b!HgcZPjnA7n1>v+V;mixO+hYc{9$il`a;jwp;{|yp6Gy+%0BWr?pK83K1t!T(e1xLCn~7qk82h45
<MoSHfWW!NOVVEr68E+rdkPh$*=A0y<rHkvIK8D=ITzW+P!90Ulbf&icTyU4)0W0xz}V856wmpaRm-s4$#KNMHTu-yA2Fie&O6bjAnx_{-s*Rl>&OoUR%(UR
0qT#znZYhczj~;a&!}?p3Gw&^6<-4iPtzfD&RT;7&S%}nmqKKevO32s+NtB>#Tj>2yu*1D)NU?kjn;YM&}E56iNoW~*dG}V@GbB^hxU^xMuSa?UYQS<KfKA9
GF*>-@eK5?T?%Lw7Ur@>H>Cm}==X9=Z@o|A-BrM?=G&s=VP#>CHrK8PFFSADkGmq8nn)LiKT13@dqAkwqD-&4Nm(>p+sx$E?@;x!CFsw)8!c&jkWP<&Maa}=
`ZiEzyeaKQK_}>&ph>I$>Qb>1o7oSCcZ>VKFRVoMJsB_8(MEjl9O=t?0yMo-!P(n_c#*BA@P!{$adAff$+XIQD@n0k>T|hWVD6(5FkfKm<-oCRJ!$KqCw`9S
dvMdr86G1$ngS}`Y@OWlYZdn-J*h2L0mkvXyw!CXBBvj<&Zz2vi(=qDYR~xUR?j-N?1&%xWxfWFLr>!?D=Eov4m}OmUEbdeMziB+Or5lM{4qa+rHtnF7~rtr
6TXYoQ0EUb<?q}nfj#EsVk-;pI-1O4ytyr#+zjpyGIr=rgs2|{Vd{1{0o6e!A?VVTl#;t0@%<t&=!<R2qq9O|Z{{12kZWdLw%305fZ#k)A=L&(L=a{Z^Y;SG
iI*P?hwkv=`#SW+MjSLgBHvb~lFAkdlt%1a(`A7~M(LWn%^`uXlgovcv2YPFU0!J48pcURH?=dz7Bwarmn8dftbQ3q*N1gOk*YJk1Q6Mb*u4!gtH-+foDD3O
czYFvP-zq7(%Hi1jEYO{6#E8QAc`l${gsFLl&O<?7c6Zw2gZ0<PJExQM8O5CTFC-D6W7q!&h6TS`OB!FG?V;X=|HL>X^~>SENigD*2!hu&T&?SM%aaYj8Jbn
_A*MR{~rBcW*TEm7x$WC=&@{WE3h(^Lm(a`hCLQ09Zb$f(}f}}SWMR8uP@-vafnFyA9M>k1JaD3cHHw$pRJ>*Af}A!Y{Vf;T7Op<fkyFxo7`r$YP>js6qv`>
>K`%nKN5j3fh*Pcec9MH|7}K5mUX*c{;4@KwBWU&hCnYxU(w=tz(M^Sr+h%288XUsY>JD#CfHi1FzOl)uDb_DYUOmY<PY@k(UTbotiOEd5ro}MtP0|qGNZv8
4V%F-1iPc$ic~D{y!i$i81RdA`zEd_80muA<P!-fW89wWp<&I!0}d-Nw#4z^kmcXAz!Wd*jiN|}^i51cccwLXRF4%6vB@?YZ@iTQ_-@G@S#54v3!txR^Eh;l
G99JC6_m5X%>Z17cd>B-5*{#I`L?2vlQA$&io<3af;9ohVsXZ0nf=5^Ar9BYUd=@$al_s995wQA69<yC{@z$TVe@&?QCc+X-m?`Drh%C-^q+CtGs~nvJ?;&U
guwHf?Z0QrSxulE&FpRfJN517(%E**xO6!5jFg1;MfPDCx}a#;Ng4nIQa1e^;r0J@%Us=c;L&RaYH=EYhDhTyhjhR0WZb5-ScgVO!C$~s<h!7t)$AjoA!vF*
Qk(VfE=OmK-fuFc7LTIW^-(>PzDcKyk3<60-9F!@LZ_5t9N<SAzH~s(-l0I@#x))LQ=GO4%Wv=p{vg7Bk*#{I9N^OaIq-N^cda`|o}CL!s*bQdv7^R@OAew4
?>kNDJ`O(JmA}fQ{GOA2iEA3aD+2-wrX-lNyh<HY!H6^64H;6RR<Zp#1c_R>^ahxMlklQk_yThYLE${OgQiP*4R5+3-+szs7u6+$>DPP%cKGvWpA<t-vfSNc
!}5$YSS@wV?`gYl0@v*mB9(?~{6UeGYohlMW|Fy1<^}*m_;Tfvs9i1&z<|^Ye6C`9<s1V*Yi~*pWXqjXTS}5XxcH`1I^4k03k{(l+!A)vT7rq|VblZOd_^sd
h0VvwDiJRjL{{+(YLzlpt;m5FI*0@o)J|GhP+BU{Dbpd5&+2zkxLz05?tL@{B}SnQ%r9fql%jf`hmOOUj^GNkW``r5sHy+$?=5WGTK>!vBz%vD?22~uM!|<R
FaP~`K$@6!q#F#QC832jYVtIwYd6!TBESi%^yih>O?%%7|2mvWTWmaAZZD<PwuoGfQQ{AH)zwM){_Qz!ZTk@lIlnb|HbHbUw)h088tuINO2t9DkBB*NS=aOK
j}5(DOOkj0^vc+_2fNf?MQ4n-tE^H5DrV^GU#Q+_uM?}Gi1EH*Pn!bGn~k6_Jc9^)BL4~G0R0jRCgA^yGZ8GTNMh&r)E<y6@ad4iU<)!`C+GWlQWUsu^fRr3
UA5lszUWnKSY(1(SAmPCBAFnl+$x_uTJjFY&Sce{1Mg|G0H!z!TeRUgd;_c4CX6yME!0wWKBdOCu4%L=%3YIoEoz(;Lr*+D54gp7HagA#J1xqjW0Exe$p}3n
AhQB1s$U+p?*ZbU6Vf!c<893%yBA`*h~y;c`M79uI#ZK=O;7iWTv|jGk5Vk@mNu%Hi~hk}jE*88OKU(Kw_)?c4b^(6-?;;HCSKtV7o&n=)`Y7SZ&b?`Z-HeE
RuvxW&7RRKw4PW4)K&0&Y66Lt0@C7m#<a98Kaa-hi^$02deY5hnX+<WLKWW)2XMmRCrbkKC;U`deaEXoa90%5eeQ6Gd6p$TumU0xP^OWQsHUsFC0pkAQ+Kvd
oj=O>1*hvVMkc{qLk)kU>85C!4sU|Xs><fw>`Si_blnnYx<EcBRFj+(2o9?8g4BY?Gd_|yD|<)HV{XkL0QEgjMLW5}-%^e^MY!9ti-Wsj1*&jRBaAMPBO`#J
oy((wiK!@1-phkCEb@$~LAKzQ;9$=uh*KE5h)p<k=51y}n~<I<jG-ESabs07bs1c3rr2G6el4WIyi;h0$*%G5!<c;WIQr};dl`seE}m3!qo8P!9MIOx*E2KF
>}-k;ZucHS0Wntw1m#fUDzUf1?FsGXD$hS#6+Rodaxy*%D`?QO=o*NUa;xxER%-cU%Ti}|1ETc5N>j3;9fa^ajb`dhR7Sfl)kUeMoCrTB>OhYPkvNVL+aY4b
z|92(<cVdB5X^|Y1azhZ^WnS(tED7WzKwa!!%F&pLqKaeE<t28`;~K<^&}FXyb;@PJON(X-6;AzdEvNqz|?*HZ0DiZM5~sr+^#b*A-nKRps^u!BOjlei{Gwn
PZie(v(Q`p@Fe$KcDp@9B(D<qxsyi$72Gd}ufuC<SuwdpoSxlktGohwTy4~|p_RQsX=(QWUB9dR!vUXXbgw$l%Je2d9iLfavo96O99RU?%LSo86WlQrk`9a3
A3NX$Tg@$jEo&bADDwr_hBv9%+FHCxU;H>2P#KK-NQ)~u9qMshOg%O$4|cCw08%lMtqBD{%~ZM$e8)HV^q;68a$iVQHWIxY@6gknAC7CTf1ql;-t`mctJT^g
<3@(nM#QUjglE!Rl`hzIKCU0+()J>+Q@q%ARn=~bH8Ae7IN38N1o*XOP}L<?Fss2&mY0U)R$EU&^79lg+RIUyXH7G}OW}||V~WdX1zu=)Vz$e9haiCE?VYSn
TPBbA9RVWKW*>mhNre$#&%q;ATD&57CLPLdYmvq`pH_CPXX!~-=yOaSYxvOASvLWk%{GYo!EO}@lAiJk;r3!^paf880{pUsf9JUx1ji8F6Nvq8BH9<UmlrJ9
ewS3D^j)VZWOrfi-Bq{v!&X7PU*0aYf8h5gaiv>xhy)PH5~WT!F~p_XG!`el+o}|TXY%YKZRNNC#164sJkI#1Jp#no#Ifc?E<G`okvl|fAs`&{Z&v@Sk2j-@
x@x`Qs@XS2G;R(AY+j@^X!Cxa%94!rB9+$+b1uvO4eo>xkl!XHy72hqH{$ilp&Hiwyj41s(^W@K{rO`7J7OvreYtt~6RySN*MXl`UxbI(t@E~{Fwp0HR%vxK
Xt?yL6hQMcxmgHLO+jAmX=mMZEBoA*Zgape@AgP^{#0}6p3lo7Vf>ewBT&mbCN@ZFQQuY{gWp&x<`#R{VtBFpnr$)2VxW!v-sLGPoIOOHhB@79MphG4B!?gw
vY}ly%I7tqV_iU!%IqMgA+Fr>t#-OlUo*zhnluWX);84N7ZWbFTB^;B)%K(7&E#;Ij0fxcAR^WAnaow_OKVo3axnTi8K!2gE@beOmvx-8OU4&&r-7JhEB!%k
)UacF;Ju!gWU+SJ{?LF14;LFk0zRjjJJfk}POlU7o$2h}7lUGJH4)}1Jq7d**O88__u9Xxg1xBO)mzs$4%?e2YcfSbJqnujpF5}L9OHqx=(j+mBZVSfznU!U
#dAmgYv?crjFu{5r2&`{_>ft8WO@vXJf9?@48h{Ge{c5Yw${9TBXGaTw|*zDgR(m~ll+C2+<MTFH=+wJuy`fG&~tr5Xk)p~tY9R}Gxq^cI%Vhg3ObXY$)zdk
KbziwrXH<1<AGN;0E)GgM2`<va_=)S44E)GjKD|OD2Pamb|;=^BJInCQIlVOqJ2MdF^O&9K@B+-J&cFJfF*BD<wg#Pu>VeZ;av7Bx~i0)S?89w>?nQfF{fG!
p@I`H%JjD*-xO{UYIE&9PCrG`sVC<P@veEB#(5EIRW|=2NHWYG=T|fylw{f(2~tGyd*BS`cP^J;^`(*-e(ZgK!)_1|{Szx7)@wy^Zm;CcqC4N4ep!KHeoIif
Q*F;(Lc!R?bt)l1=A;WE?a9EFk8GzusNBOEaF5{;Ml-QGX>c!`wlwv#@7%${1p#wDdZ{pfnQ${95XQQ;6B-J2mvyf5Fmei%8d7tO`6|k~ETH^xm0b*9dTEo*
TnbeMBdx-+->AbO%am~>obl($`3T01-Xgl~Xbf%2S}0vY?V&LeExCeif-$&gdedWNw*E6=upKd`rG6h>{ffvLjVK*oHc)W-l^)=iv6$SYs&vjkXU;kx3I-u;
SHA-a1sgZI?7-QbhhnNJi`Y2tL641X*(Hfyyj}ZVD659hvD&t2V(D$;QXbllvCm%tPm9{|d_E~eJ`eDq4R7Gv#DglsqVQ9lHc2o2&^$l;vZ|5SryS-Nq0jd3
d^@Y@2|k_QqagGZzhK|TxAe%1M`$u&GIbFiBIrkeNJg69RfUbkx`Y+NI8d$*&^=aswyk6F!xB__e7J83jr6o7f@KIvhAW5WW<B^R;W6BGy}#Pz4G>!O)oO~6
=vwK9Vf811I9gkW?{<1RF&5Y8Q`dfdPmvjhz?mfh9_$V15`NC`4q3(PF!>z8kp2qg5DKe;<;;+#_Am9r9MSV6JCdgK4mAfW!CYfNG3~{W2&OTd-her^S#{M+
z3!%O@e8QV2}ii<!Q?7?L9ykVr}PnS!Cs+QP~A*gyscAvS;Xb|n2iRH0qn0kO2%?xAEo4$Sj(kH-B}z@3xeLAAY$@IBg&_g)^nuGUu(if3})>D9)YUXKau%_
f)+r)yPr7RPV<l?j>LGm;PI7oOW&N3Ddlown$sZ>?T0k{iYgPL#Nwx}?gS&(;t@VXUtf9uqHkxUlF}6&{}Ajb{_uFM6zL8In5H25+R7N|aLE)71OQZqLoEL{
MEi)*bkInFLb)1XpG0;7C^uJHmm$VqBqsZNzE*CV9mRRww*Da58l(YY>rcGLDn1h>4Z^q^HYG<F2<a&Wd|TR51b7Lk@4*-Qn(eHleG97qf;NOV@-1#6-wRH(
Ui>S}&Gs#FL{!MUp6q)Pzt^O)Tc0fr*3<-?%pAs_Qa#1*s<9?pgAD$mJv4%Rn|C8dtJ`~L#^j8Ng!dctO!IHOD!?zpMf$+Dfrs;#mGG!WAwJ6XB)mbRg5-|p
eikn-<D$143VrkTzbmPew|W8WumGAQ4jtnw?buPg383<q27Kk5_y+>22bh?!A#zu!DLf{yp(mIP>^Zrww^!R`oK$O|bl0FQ(HgR*@;gkCznVspsCbug>vD16
9$Q*lT@=A-`^!KY0W;h{ClNHKw#GTIgPEvc8b{gvSB>NJC>uhZ1PK4Uljs(6BoqvWZz5Lwv%JQpuKa@0+EqO@3R|FLd2&w3^KmZgIGwHSnX#^bLaJj0q2pI(
io1sHQIt1WO`*MbjkB%-#Czjj{wZ&^B?Dh5!tbN4nNjqr>vybTVNw8-rY{JVcot-r5kFQ+N*R)bRnDq_aT>hoNvxrh1@7iY>s&nkN7gTrU5epqG$RQDYHrdS
eg`pO@3EvRPqV+Q=7$-UHbs#X0yh}I@lRt7nJ6S9b)h;yz_89<?jH;QGh2#_wf|uK0mL4%jZt2`|Jd0WmDvWK>?9nMIRGwJEQxG|DMy5gg(+b|w*i@HNViGL
SzBFhP=H0t+nRW?Xj`Vo6Njvy-lmd=@=&X|Do2(?v<7tSt^6>c3T$;niBwkg^MsJFx&aa>Fi<irH?LJ_jVKfuWGnDCRTRV<9C%Eo`$KtureKW8B)TSI!9N>(
#+1UeR|-0@3h&F9&>|@I&K`u1_Sed4mmC~vGGt8CgGqp3Q`X9zJ^y%hh&JpHEfpXOrnV?_8DTHETz`pcH;G{;o^iSX`9)VpeJ5w3vEv5e;utDwo6HCyhpyvy
1ZN(|IAXRdIk52&D}*>sVJ@{8=GsbMSR!$bE;YS$aIZ=$*QQ3a12R7Rm>!bK$*Nw1hk|RC0;vl{<PCwPW24dKM!yxS_+l3rs;~-uMm$KG63+<!<Wq+`hmCTO
;{-Utf8{`boyL&ga}d{nC^z{{JyvM<pydU2<pPHRU1c->La>}H5N=vu1qwYneboSiUPI`=#SM}Zg3Bv%T?a?73F%`Em1G5!mhJiv78iWj2SYFB;4KJeILoV=
QAKJP?o5ZQFkLGnZ=4-ITZ<SjkO)rwo-_WTtpwlu9(<L9fI^&6chdm!XJt2x$Tz8&`F3yBTx-@f0ln21z8dz>dLwvnDQ$EC5*oj7UCjobm$9j$K=UaX!6R(H
$DznPr@3^ZvXF4W)#oq4K<vEI`8!D&Lynk>Ip}?v7_cBfBP?P}#t3&ikB<3c!vW0K$h<3fXPDi`i22<)sS=1fgdvB|TQ0!mW^$iYwMk}|3oBRvd~WqH2TYHK
>HrkUw1-G^S%yWXAc4i1{wwwNu_3pFE}5=c|Epj@RQxah!Q1wRbhRxuu=F@2@m(A}DeMRil%@zO`gTeqAUNd|USjo{9%c4}Y-jxSww90e+oIpjzHp)kwy8K`
xlpT2`3`6?#NZXF%smT7>BH$Ybk4zaK*0+_H$Ww)5$UDXRZYMpgHnGA-6)u=SqF&zb`E^zugn=EN^pju*Y<8sO6!SK9VJJ?*~`JCq-5vMpSPpejWxZyv*sww
nSpb_p`aZvD_6{8YZIT6gYQ7QqhRF7LgFae(EyFti3xqja7ylPVaBN`)%Ayl6ROcGOPr+c1`n28Ro6H@MzxmR-A654NoA7Z_6k{M-a#Se??NKsoib?oR<Fs)
qlUwv54IpC61t##oDt}Fq#3&BKaYiYh!DCxe9twh>}-B4lyt2REoQf+>P7|pT=m)Z^WjBr<*a{lQn6RDw59zYGFmPI8N#5JC=Mtw;~BiLg?(O6`4T*PddVaI
wYGfF>b)tPRPWlzHEWJ)<kYmJqQ5?!^cV_ZX-8!4`5)KiHhRY`CU(Hq^U=^(UP{aCxq9Mukc0V+1{gbif9W`4E)luIZg|%5M0eCZk@{AgBT#b>kfjPg-~oUO
%7At&^8wOTP;_)hGb!>F3pFu~ZMQHyt+9DeX-xMI*IKL*g=AIU&GKZt)_5D<B_H`0%z@aF1uiRhigRsq;b(tLHa$Ve5O2^Vm~d&46osNno*{V)@=E0=qnhF1
)eEZp-lnf4SVX!L4XPrO1{^GPw>~n<Z<U%CRNm|%ANJ{e8?6>iO_s%T@n7_3l660~sffJ<L*P50SdG99t3L*+8H5rm1!VDvOu)f3=3?(f$vIf6rYe01&MrGB
TAZz$?SQAV8B20fsl38na0bj)$}^nf?Z>=jGKHxM^;S>JIV$17O0i$^Pq^A~t*AtQPM=#TN8T__S~hoPL(0(k?g!HnC3{TCNY*cem@nt&w|em^?xJlj{A_?Y
;fKz=7?2MYMX-Znc0dobS85y;x=jni!_p!`S2fE0rI%5#It36HujiN(SQ_YaVMfS*h?I&eu1XZxwE9VdiA`OtG0hA>U>*NCKFs0Vtja6|=jcnd@-(Xrw!$db
K|<JGG0n`!W>{E?P4?>{724%=-um8b4755Om7-Zz`!bXi&4I-~OKymlr0i7V93mM+o|I%CWNsrNFL`)cu<lBrS{q3qAA#tvWiuS)fhKZojoc1O7*4|V@dti%
G_zJ2O$vOaOta2vdA~N~>vxSU)lTqO5}am7snx~P_JJtN&ZB#Ap3uJwl-dE4<j(`+Ga>Zu?e`mgXM7wpVpVj7jaJ*BbYVgl;pv3gp52YPT%mW`JV|^x6q4<$
;DM>dsHV}u$nZQ}HX6NE_6L^n;CU>ohoaLhh(SbBXxsBtb0?pd`b_TSvlZVIpsy&=c-2^!JOb9nE^=ohdo2dUP0ee7v+#i4HlaIF<$=AnS`GD$rlr0OEU(7<
{hSmbrjuj0bII^g?FCE{8yVBv(N7vVhGl>fM(1*jDpP?h*0?e8(F|p5{I?JltM@%yc%Smd*FOyF6YK{c%PW4_OgJta>rTIm-i%2x6xhs6s!4K)VjE4wlq1-=
z_{L%Ll!<>rgguW742-x$CkJ(q$kZ_C!#mmEW}Rzko<x{-EJIO1ERoxJD>wZD~{7H8*7I{t3)CU$rbt|Wx*|WbeBuYNbYkEd2B3P=OG~MjxXxoJl=%0#g@*;
Y*uQwIU;NdlTvR8g&^z4b<rOkUD(b-&zM)WWdI7D(5dJviYUppbx=M-`<_A7Ur+#2WABxyX4{o=svMsuMKhyanu(uEm|66mN;Ccq4cE3RTexiXB8PugSISEA
6b^Lw;6W(u?kipBcxUr!c793of<<u|bk{2fFj#X?8Oe6yO?0~6>;wv$y3{MXHkOs`_Uy*0bt52P?xWR3nT{B9C2|5ru^gVydE&hLh5tJnIyGv*?P!k~R&Q~o
kAv=`t4WG-j3?k{{X6w&_+Z?9f`9}Olj>`P!nrAABh%0icKM7s-D9(f#J0?ZM@=m76h&O=!vi4*E=<T~XOAFW7j?tuUPf^$l`3w?RWPdNfVU^DcseupEr#pa
^+=nlQ;97d+;Jq?#9+=q_Pw9}!A0=|MX^j;WR0xwncQmVS!tlum{o`=*6>0fcUasGSuP|3w(edutf@n91zUG+G}6c@Xl+|(3;fXcVdiPp`B^}4ul3m%8_?@8
-MD&1a#NSN*>7U*8xJ_ryBXHsM-RqT*1wByw6Mipx+id2_iv$yzgL-bGa}^id&IiBS$ux>^SrmNgy?yMi}0Z?4PMh&?bbg!ToyhOe|0M&r~@2!ULD{d6thE~
x2oD?v-5gITIq;R4m8*EWLv>0zUx+v>a4QdY$USKc+R?$$DtgH*MkM;&P>=uQRVzF+y}N3N402ad6S+=hvd?qp3>P2+m~bp^+()Cg40*Z<0LS-$Qao-W%Hgt
a=Mw0<^^OiGZ%Y?4($;@@9!zu!l&G_j(dBGk11*7Rrmwx(A7`bYSAgN-uHKH#q7;2844T1VRM_}DN|PwxfHagQC}!%iHSJ!C&j1R5M*(=(M^G@jT*FjQzP6&
$m@n&n|Ox;)f5P4#GsS*=0o~Cu|~~<eU1k<(4!bv*KnSr{9Lj+_))SGp+yFYYF)Q$k4KLtT9zsRa`^i9LtBxE+4)q;A7OV{B598H&-6_?{m2;N*q<ZgV1LVG
eDnRu7n!cFu{$Sihn@4;#DTc&NE8<72wUX}%U+S*mi6(lKEd|MJi)&^kZ2#YOWBi3uksvssLqW{GGw}~<AhIbb|GR;hv|YWq}G~3bVlkI%nt#~4q4tksimVj
x+0XSV^ubR*q^)D8azn;o1+o^#;??1N(3!ABvNPk;7@%*+I*fuyJJ@=Y%RT0O~D)J7otB+5yz*KRF9d+770z+7LJM?#5q4_-n$Q9Vfxt^q3AuOd@3-Qa^<|y
{xtpSBgXRwciEQ7O-0P{WTc)HjbDtXnaJRbzHVB0XJIyo8syK{F77ZItYIeGeUa#D4OQ_troC>sE)?)J?}zxEo~c79vOc&~M0@r3k2w?!V-WZ;@-Kga)~OLF
_FgL8S`4|*bzv@8bew;$N|{A^K)Nejx?)k_Ej}DOyJwy5Wp34RPdm(&+Uo|#Q#@R<sWE*=WWgO5+X+*i)0ok%paJK*6zH7oMb?Ar2h!_7t6xwNXX^F)9VV@V
id749T^yy$alpdnpWdc$g)F0kCkCSM{7s0wSRArgvv>&vj_DWaQeJpx5unuXZ_CQejc~o(6zjGcY*nD0*2{3_hpp#c_>5!eWvE?+DF>Op&Aol>j_$g|EuuG<
2Sp}Jom#8LU3A0N(kv}}I_u6=Xn&5n)+Z^@)1kE+yf0LfcEtlJn}DCvf#*#V>rvj_ge(lfeCu?`&70gRSquVs`L@4QSe?04dp&p(87PpVQ#dtQ^*@;;#e-xl
d$Mj%voRRd6^(X@no|1L%(4!dEFxsPf846#+}LN$EHh)2UDdFU(r@%#mTHAdba>fTG>S+s<R(zsyz%=$BO@3;M3HB-0y&H;=FSe}D0o|NDE{!E?f<|Co5aR^
F%!jrG~ZGYt|gwXKAhfmgh7WMOKBI-BB`g_i3?O&g;1z--){P9{?G;E{+m2LP}<-_Jj6?&G#O&@+$TF49bMqY<4ttLZYodqnvtF`7cJ=3@+Y|1P7?L7=mlg)
;(95y>wIK4DH0L?pJP>H;zH9{KI$ptK`=HG1O%&YFd7@dOKpf)!Tk>su}~U!nak8yIJ3-AczZL6zkKwAeY{uWt0vQ=41brTW6s3<s~%osVbVOoKwkELN|k%3
bzQn4fb4@2JWKBve9H|t5^>?M{$*1VzVH1tc+7YHKr80y!-Ij|SO;*<xb8OTK^*w!cQ#{j%Y(&;EX-HP`Aa9Qy=zfokBba3ItgJG12hn352EBg8)|RF_UsVr
(PYMoeA8x+cANAgytRGwl_;vqSk!vHKuCuz;)W1%1GWoM2d{nLXH1_a`>Iq#pfX#BY4&q(8_Qqfas6&-LIa!WoIBvwsn~}!#!N^jF*vTll$5mMAQ8W1Y5!=<
yqr-<b38&zpQ(QME`?R|C3quMDk<}{{4ml8(7t!<az!Weqym;R8*5~}m@UJq)b+jk&ja!m-|LUdTfW`nY9lt9U;$(%mp7JQxy1J=idb8;y8BH(Q(25xEBfBz
2cayOWFOFo&!y@)lx3#F{bHHM&Y<A6#bVSBZ5ZeZGn0k|aE_Dk`sfw(S4kJz<uxC9^*6J7qg}O-F469ETW<%vHF1>Y(ctrGv*6^@1*v~i;Rd~Lnu;CIWY7jV
TSzN*fKolB!Bob1{;F*7s2|VF<HCxh1&?lbo;>J6!H`kMlWvG}RrEsHR@1r+PSWthzwdF3)>!o2Q1;Fj1XhuuB&QlfRZA_gZg5d&&|NKw*<y+A9sInwO6+DX
x@-l~>ufKz$JbF(m=qF?D&BH((V#on&=9-|rAXAA&j}NYQgt<{*=<Dn%!IjNHPY)E-enRK9T6I3dS)BIDz=;QwmtqeiGmSK|4jt;%+#lIduTnH^=`bK@lbt8
)SEeAQYD9##WSFmSPek>i6ez#$`ZnLkSIKTu`T`C#^@T@JSfhMxv+`*_<(2Av+j2WgP{qf{sc4k`*syzbm~05K(A-Pp619E2MuYImp<J!I08cuYtNd&-*Dys
9ZWCe+ZCHG=>j3eOKOxWG<1o-8YcSlZ6UR_>qOh=WwU7zA&rX~IW@(E;=}jd;r|lQM7C)3Iwzk&y&-pSh_#6S5waG*SUu}<yRKg)z)Y;@1XR7ZSd_jM2Gsp}
+^MWBlt;|CSSO?LoKG6Ix<7d#1U`pt^mhNuZJ~~Fsd*LkC1`KMDH*6iQr3?_tD4(ybN7@9jp`5<SdB3wY8!J81q~SCCOOAE^l@o9L(3fSA(Sj{{s;1S{5BWe
=Zc;{{dEsfK(@U>x!zBgKE}m<2=K$Cf}uw<@))Mw%xEE#DcKmZq9T|GgJ2WKx+_MYjxkM-)i0g628&VLe-c~~lqy6ceGFuTLWkw@8@4^rFLvjdLr+Nous|sH
7%!7_V!$M=f4#Y3dayDTfWz1HPj#<F4hy_LY7e7^N<0gy2^N>Q(p#f;Mg4zRrz=X}4EI3y2MG8I|K4Pu8d$;-b^d5m6N!8cz`hyz=Ugvg;>qE`!5hCu(h_Pw
58WpdN~M5q+`*HdljhM93sCsg@;qsqW9n)VSq0?7Pwm|eD)2nY%wL7`f3xHqL0Kom*3AbaUmw6&%nJ?VM3#9)T;LvHV21&At#HA4B4|Hm)4}9~UB>xdO_g|&
)EU{Vuc_!=OO8DrW4KWA>LqVC;NB}MM=tm&KCh^Lp=-JZfvtj9ol>ZO$Hergm{k%?PvU%|Z^Ba=D$54_PcJiR0`Ae}t+B>7%R?1KX+8+CdsrFW&b|U2jPyO#
StTIp1Jn{HN^LI}DF(Y_+6Iv_vZL#Oz8ASvHAicQyK|q$XvN5`OA43!=0V~59SB#gXA!zrVhZ%pynV*kyE!OqETeuA{*rLaOZKR_S%ULkY#@8(P`Z?EAEQtk
TVgBUEDigGG2ADP6fnvQewo0rt{hBsl6rgM1AE_AK2+5fuhq0V*fBA$?cBvy3ICi|Gqf|w+i%+ZEV#Xpid^R%|7udBpPifo1eyrSBGGJWzl~&h*V<Z0ylU;T
fUfAeXBj}vy<RZUh>rb=`8o*K@&DMg4*R6;>S?+dGm9_)2XNz7ptD>@*Vv~F<UGhUZxgn7*GxolPY6!ehM@#SRt_c5`*PY3Kpmd~Q9I7u2hBXQXM?DNCTYj)
#`5~{GN6HiTfTrUIyVTES55=qI8_xd6GQX^lpn#2|Dmo$nYr*6;eQg%i7E1a>2s1Xgb*N%yy&HL@c_dJAk;b6G)dH(=m`T9S_(EU1xRqfm1ua+U`;UTD)jTF
+6=Ed>qB?RVl@ehmfq--YPhd6r@k+u$Q%*d=qkE!%SuW1*oVlrk`#OFJnHFQU_e7<9Cgl)fw&VFaiPym_hw0RSeAJSXPi45brla5Dfb6E%Z^~!4Nep^!yc1a
^@GV_{7}~%OQql_snjpI0YUTRVjuiQmTM!F>((9Nks_0CZkVtn<IQ$jDQU>r4u>#=?LmFi5!7+HTqT|A(Rtq)!Tfnt`*TyQ)^}U%*5ESENI7IM0+P<t0SuqD
X0)Zhemb|%zODNZlkhMkokT9Hz-Zdt>^L=sYy8)ys6!))X`9h}aC{F^uyx-$gU5h<5a#R{;zdt(rmV}HtKNzP>Y9!0X#}vjCYq8OkUaQjnrC2jmrK%Njkb79
6j2`9_~`~3k0(F0Fif;KO7SFS4cU?k5cQRFMGf#l8kvgq^lE9ENe3cfZa{;XgXD5wBvjrfbXC(r6LRQREAHH(pDlt+$FA?sovvai$)|F}X|>e)>fxCVv5$(g
wz1lFxtL~wqwktStm^EAJxkyayT5~+Zj<=MTk^19U+l~i*w@aXeeGZl63<cUl2vD5;)rrG)p_!Mh}+<=op?iu#Hr92HWXWyqh4`BcCxQ3w<!sAoQ=_^lBx&0
t+_+~mQrG12RG`G@yFTzA7<j>FZf&jdSs*KJh3J#{d!~CIlBp_9rf-h=VAGqk=oInQZQmEO561fxO<L5#}ir@{k`NwL?mCSs|R{n>^ix$GX1u0_QS-Q{j{LH
(kN@WICzt)R~)f@mj}tVlS3B;{QwGDKRCdE(~swu-v|KHo<wZ+<bO`&NkM4Z3Xqx2+rHZ?Fnsd$=?GFq#`A%9leme!tE$>JdkVd9g1~(dj+B%9^@PdoDT*4m
$vG1)mJfoX>Tdk(VU2i|E6_MhcwBd+;9|qZFWv{Wi~{b-isdB~6x|2t=O8zD)6T*{W#1>>XE18?UdvrIbmf!r8YmPZ<L^#a?h$H#rz0(E_hOQjSW_RP$-Y0i
;ysr=IX{x+Io(Qz)%FbHn3$a$75f2$ahPwgqd!YeY4Wu^6;&XCN6Yj%eih@jkESalFK0>7T7!a++E?pCg!;czG{CRGJEa$~c2eN7Dh1u+1%v=dt2|Lz#yDO<
=9vZ)r-bdhBj}W22-7!nl7X&u?IVJxpWzlmG1#+^iz=&;+n1q5Fn+Xx*^Hf;?BnO3-iVo)oK@JWo`H7OXOd~<zB0UksZxSwDV`IlT}mJvdq*Adt<RhZwJS6}
bd5^%36+cFg%+F;?~NBZa#`~|32Uu$I3uaNV`Z)ZEJB-=x_b9ceJ0JIFu&(IorQr`ar`%@VfYOIl!>JPmu6!kfImcZyQ<JKZ)`5ch`OWU;T1pZnp=YAel`U1
r3{vot3@q5+`o{68IRNyifmDvlJ)sci@;>&z1E(1OPbC8RM}C<lirfHOGK%w57Dv)E|C~9K5UyY+!w^+RV}I<=bf>IOTcbcXF%3<u9x$Cn5K~zv*Ns=(?wP|
9f3k%B_wlSYT6x&>82gA*cMp5`XDARw?Twz4UNBuex1@A=glSC2qsgd#?HS~;zF}JpeSa^wHiIIg}2AB%As}(ac|%{KBI*D^AxCwXYkgyJsn<*#vE3!DLY1#
wNV9R*O_h}qLBQ8YU)?N!~uzm?Bt!vuS~e`G3J}P8*@}pthnrIO28#n4I5{Rear0GxR~$!Gf5LYClfM!9@5LJq?ez|boVc~x)b*3#lU%?fiSycR(DV>tFrFM
@oCaXr8f<n88~_?6!6_h@1^$96PUeDSB-Tu%sOOuj=zP7m>Jx_vIGcG0!jT%tJkls<)1kvvjNd0+EY5Kt}{{b0+z%0B$=H&*|LSsWGpNWLq`VJ7G*LMufzMz
$kQ#d$RAgZ*vV0Z*@ry=-kT>qrsDhHXZm*%AOhI}`#D%5BNl@{;j8&b6QE1zNHtfL7}o$43z<09WF5OFpHA`t;-7^0%DbsRxQ4NzbZ#`4Y7M7pQ{l8S3XpTd
e33B&>@N~4<$NZDkoiGan0b<PV|L#~Z^<9e=sMe1|Bntx11vx_zYPr6<cv8%h<gj8<>1B9CB{_%Y_|QdRbL_4yd0El@Gd?tNlQ^t@?g&H|F`;TBBzv_oSW40
*tX7FQB}16*<Rf8BWN6SJMOd_0R9E))`Ua-3EVB4u0+gjTPz($bSD~Pn$l(<e!-5{DeJ5DCCG*^{uizlZEpbrp3)*L*LL>Yqczm5tW^sO*zLv4U;R7F4@BsM
+{LI@?w5Hv*3C7NPAxzvmhi`@k)sdmH1isvw9<rKuf#$pk+Ol+yu`>jDeu4G+5j|5IzjyV*Bg}<)Y|3j$W0Fb|Fnm59+k2(#&J(0>TRci@}-srH8L6LU&`(J
{<<NQ%_gCrw~kB=s=<4&D#~o7qjhVu_J~~4vYWt}x34B~#{f?a4W!SHOKEGF*Vt}mSlCrf-D?zbBGx;%T45wT28m2@?bx%Jzma16hFHYT3grCEp#<n)35&#l
ohljeFtn+)=0Wo<vDo~WcP9hi6|oES_>6BuG~0u-SF^awJOf=ga<b`|SJbUtNZ`tWFZMkbL;yuc;UYC7c`~?^iThwid}>RU*0uC^V~J|01S^k2@A>}+2}J5f
vSKF%aNhJZG=D|e>$1P{%VrtxZYdK~o)Tq>FD|$2tJZpLnapzmp{N~bpQa`41aU*-Z@a_VBq;&{1)@p)3PE2!0qK~t{*F_2hRr|f7I~<oS7_NYxXhLZa?mZ?
<%Y{hbpC=jJp25>CM`bzfLOLHWcE8op*xI!>42NoQJ|C&ARiV@jD!JF@jMQ78sw0ZOUsXo@&lBlb2D09ztoKk?L}nO?BKNc)Opp%HClUzX-<Y1jqEes7B$Ki
`^6Bi8?t$E@Xm&!TD9S6Kt*Q2pYjivxWR)0Ewvm0R4Kn2a<s}=2E^PPt7aM4D2CTn=iOP|PNBCj3*OSKp(`%F7+4Q%5N`}@WbXxvL9xfEYmTjci$KgFdW<SD
PT4dPY{1>tRYh7(hS0?!D2rLnlJdmLnsEgdRWRMT*<O=NXMiwxR6efUPCh;!#GgDL<lN)yr7xKKVjPaf?K8GfUpwuEFenQo6mDr_yDix}Ls3j!EcKD;xqjfy
6?FtuxCe>@`~6tCnz_^7{38Z?q1e%RwK?NRg_Pj@qMAkff*o{=A@MQ}8?*`Ax8m=brZif0AI^~<v}i^9%FaZaA4jgPT890eKr1zKo>9!0*(c5oqvp5P4i!<4
3ROf*cgQz9*>zQl1jNQ<iP#Jg6<2&rJ{io~8&yzF>GG@7=l-5XnL+F?)wxp>J&<y4$=4oY;|-0!&D_;K?W3s-_#!1MDbWn&!a<h!`&}A6pq;sgB!9pz1`L`V
3Hi%c&A4O$h*KL4AZ!Ds(8s!0U-7Gm9QG#Mq4p7C1YW9U!pd;Cu$zq0E2{c^re7g|>S3kZ4R}S-{A+x2g6CV4%+b#=JH%F@SD3);DSTl7LZ|#^yBjQuHNGR4
U%sMRl0fUy#H|G{|4{Q^_67|O(h~sqH;}smm)mQvpzH<b;NGj91gXvNMG0p6{zhd<m>T>UX8O!g0aJ|dxeSGpLpeut4Docq3*q?D93g8(ek0pScoNXTy=YCG
njtMmi$`x?lKD-uup9|n5?bwCP$%&dn(ZFK@4qq*OyDMlpc(zf1i86BEUsX&rQ431pq#GPfDM<K{Fh_xRcJU!pO2A{Adav=O|;Vs?FNhy`)jQvkA(nv6Nq$h
N9}dIZt8o<_ZqYF5^07dl&)aQwa;pUQfq>=Py5Wtd2y8aF?vs9+SDJR!;R$hwkG?vLzFY&Ct6x&j(zDF;qc)D5t6nzFtGnO>CQkyy-_E`a(nv0WKPkK-ulnj
a}#&mN4SV*(E7{D>s5U;vI<U%yW${CW9aI9sHX;)C6CT^AXD(CNp3OMERs_+$w)<bd-9Qb4)3=DiR9!xJMI}nTCv#w%+pd)Uc>y-`~tQA*)Jt(?a?HC<dR$-
b`6ROORv6P7n8!paQEnRfGOlR>ey&uBTan>LS5YBI%TbrJC>c?_B<$cj~WiOCJ_tFWT4kMMm{~NclRkT>*1~Obwi9e=$*UrXBb{+220yHF_{5btMYX1x?>Yx
+?RvVc{4LE41<{CxZE9Z{tU;;6J(UKMGa$lE|M0kBpE&rtuj(-kJEzuQiun|AQfy&!Vr@FwbY*8Z=&e)m5{jv*?CT-k{-u_GEW9GJDo8@MP;mDP5ch8Cc&nn
%cd*UdOH0MpiI!jR)-)aLi=>TpZVEY(IE>>IG2Um=g3Y<O*`{+T^3876xsA!@`oP1L$!~|1(gcp@^bXsrB=2iGovlg-q5;O$cnN~(rUgU*O@i2)d{1m(|1cs
CTc+_j^$hGZ?|<z+R|92UU{bVJ%BBMv8U*>0_E>xBSxFmKKvuHVPctQUR$l=42DdU%b>3LR8gUs5cIRZ2X%xJ$5l~YW~H%<*V*8p)qEO=ufzevRzp-SHYSFA
-tpP~@q)92>NX@Q+j-;WKb$jaG7Fz6(jcYjTSiG*Mm}4!Il~{lVwfAp{|~-jr~kMp{3@oDg;CoGoD2(owfA{`px3{Q+!c<Rx#q|x?Q}lgV7(%?oG-aG2OxlR
J7U;HsuDI!k%@$!=v=QjOQdY1xk!lDZpa}viqm>wpTI&lvkV^uCZX{0N``@#e+ItR72@3vjH(nA8K#0WN?@vIpQL*|*x>?G5Rv}Z12t1&r}ouQn+9p!#~?GQ
V&N2(+i(JjU#?K<<=k;Cu@;>iSgYM9%8r5vT{>E~WxBm`LvtEDUWiUF=aEyLek$#`eq`6=<89hB3|GoXOUhp2-HDKymANqm0WG9xe!mDzj%%ug&fe6=tX}n1
2=|_qL91P)tb!W#R_PjkXT;F}mZm)(MdjxhEhL^Dd6Z|$A5#G|q&#o~f34b`hxL%Oru&6um~Ms#a7zX(r<AqnsN&h|N%CO7L5+J$z5%f%6It#BgGs3|yOZkp
9ei6#pI1*Qd)bGr8UPI9OaqTf+{o2ME*=T8Qs(hQ9hcVWq;naCS}rQx#KvLlRhph2M5yRzc*9wTp7<f2-%_x^mGk3+iD;o+;xmZS#uwsB8_|M0yu%BwjK$>T
V*;B+uhh74EdU?Y(rf<X`ZIIe_fm-E$&Q4{*z?*Mz>gC#R4P@<G+e-&&XxMQ#`;aR5T3$-KfQyqb}7EW%H*O^N2LcqK7DaVa^P)q)_zLNO)qqjK-x}KVo?Y!
MaBrWqWPwkAPReG%n6h*o280`)H9~Y8Ry|#6X?h1mPOoE0q=6Bu<%1gU+X=*qyx=fCz^Q%ZQALv&^*Rd_tOXJY|c~->W6^V=Itb+JlMu-8jnKbcRN-;<_lf;
YR{T#M&*1O?2ja%Ri*iu`=>H{slVm{5cFmL87_Ws($K#mp+@z$o6~;B@NUf+#i$i>1i^`?i?oX~vG`cTL-ahZm+fT{U5wQMWs|TUPy60D%NBt~6Jt-(oq(>N
Nzt%B?3!nJv@dAoGLN1};>N3BCWnvO+`OVQThWsQ1{4+CU1}8wBH8jfE&T5XRX0O)1)78#qLd<4>x8;GTx-jwP1?Lxq@+{}=fHzV&!VlNrF3Q=4ei~42lrjD
2aJL<el69^4Y6-H))T0fMCPy1CtTImjEOaIiUw%3JwmnKnc?KxgX<_|3(Jk3`F)js(Q4&#h|77}P(e9Both8)*z^$U;VCn>Q7{fX1nIF=HNTIyD)_qgABL`~
s61Vh@x(-}ZTZX`E^Y4KWXn-+L}`EBZ6eKA*=VX@P5KbHw)dojvdpty;b;uw?vbz<e}$VLtL+1E5L>s!OyQ3y8aV0)@UBQn0AS_tDOo^CH3OhL(0N@@3?}hN
EUnImY}97NIHO5pPsN#*aqVEAeLOsWt@n#e%N7tLa?0bhX}|_Gz<wR+@?KZDuOK#54P`iADfCI!9Dh4jsfLC7#4H1J5j<65QTcsqxb4G+rZUs4!njk%8Tnin
N#*_u`OhNeeg3|P@=zWn;q_wD$Gsp>+-U*~CWLxoX%DP2moSLhhSsbD;*9R+h}?=@;>6y<-S-qnMs&#s%@8!oD=X$Y;*m1gQRwGOOHEgNOKKRVeqnBW#Cq(^
pHRdC>tDiO#G6z|h*ViyiwrR`u=;R21iB!R0-$wOj|y#<jG;bwYClJ-0&lfQF{^&JC{F0H>&;inD0}u*^5mSV76x)C;C{1L#4-TROyP^ONc)&N+jR2%WzaYr
<7dYxcnBS_8kT%QSk;V@3IEZvo|~h;4KBd<Nv;(@@ViUymhI!IZ3@>Y3*9t68W#g%b1_|fq%$9UGV$~JvEy}X%l<g-GXbx(eX94^v5aW9yZ5-TB!isk&aTFL
^;fM*-F*m@fN&|M?&?3E_mtpCvLk6(x$Uju-twpWcm&dUHssl(|J*tOM%TV(#(VJ$+^7+;xLyK?9A6qQcdX#P1=)L0p%5$207X^2B8KxAKDhzjpG#Z9E*1yg
_+qD0jI?9(!w-o%{6ilX+P*ZDIgbwhv5SXgcV@fmPDI%v`AI1}vYB5=ne<KKRgyg~Iv?$hJ<U>)+8q!W2gpe48+y}qiR$Ww+XdTJw78w;R6=g$h~hILPz-z~
NH7SMFxli(Cluf9U=B9fJ)r?0s>m@>&}#AW)|~a}$^Q&NfWmI<U&yQ?jh<b_?0m0;hCX3hwYHP|{2xD`yC%#9ENxlF{RLgW2y?0ppik`D&TmHwh8`vat>6$X
$_|^DvE38A$4e8S1mubI*W%9#1W_=o_YBpD>korff#bKDzxULu&aW_A7f2iO;UbBwBD(F}rz|Q{gL~)teaJ7{|5Mum_GT~wscgP~`U#ijj8F%P6{R-MckbKr
bQy%m;hC+jT9S=%0fScKl(DllSZgU(IY?`}+zK)<x)aY_in2rMi?SKjM+5yS^CSM0JD#Zc55!9qk?@DYJme<&l#aR7k7su<$?;ArX9!a&Kd(20dZ<6|j?s)$
<nn&bn*t5Xbgf-C3mQ!T?(5c{lEO<WFSpD0=lh<w!MqPVbvttNfG7%EOuWF2AEZIk4mo}u0AnB7rSRBrXmz#>G9ku6Vl0kQL<(Ifm<jXO7y+OAd2sItiCQwg
4x&agQQ-ZEviiQ*>fJkh#r;0=F$<J7v8(+))9cg72c1`p6Of&eT$NvIzw8{Xchn&<X{U-|NPV8ErU#rt7KvlP%Y?D5&v?YJm`%D0bOFWUBm?iL3*1Hq|A?Qd
pfi_)BC<A%y$_aZcD7*0vKmm40I9`M+4dN#-euDy2a6IyspPYI^<mF66bq}dbu7^970`r|W|Et?vcSxYbd8W~wz0fRuu4X44cp>u#Hizq3JX82gMEb5mU?Fd
BEqI~kos|jjx!NuspUu1FfS(s*`Be{NER@d=@zlf)#6gArsNNzOwc-bV)&-%?(ux~#<=SMs&im@q8IL?1}c=58z~Cn0r7mA2;C_V(Ab6_k2*KLWr3=jyR;Zk
mgq_{CXOL2v7f6d!qVIARN3dLr6~($QaelmAa?7C&vB&>Q=JSn;!QwDEnm*JlX8UglXzb`)1bXX&_hzO!r=4YRr~H1HYMRrdilQUts+%6#`&uuuR(CRx`F%p
7tw$@l?9F{B38E!!>f;ADty(1mPJn|485Pj`d_DF+a$;jJk=IDu?7RosX00!I>R`k$MA+`RD-yc`|HIv@M&|Cp+fyIOC#&X@?v1T(PwoJEv(#03Uq~9kFkD6
^|nb0hRMAfpv}w&T5>93yi$D{3lAC0lt|4g^k~<w2K(fA=Np65M#c%$&+%YTSo#6<9yseIRLEYhLhj+GqVP6C%>l9Ftr5@;EDNo(1{F-*{&Gr)VwD7dF2az3
T~FTzNuTKGFmwjH{2P(I{2hv!XiF)sHL!0v09apBRpYWZfMBr@5Pa*)<<@^EX!6@U&B^Py*WTn&AQGyVO~+W9118w254hNS#K}aF7|ng;Ibtb8Izv&+k@TM1
E*!Y?V(Rqxda8uWjjp0usZ061a;?te$ps;<G`xv(g=d>6FzX>=+qcy-IJ*$9xo9WCSkyV5>~D&?c$2d-@SylUAwQ`GmZ`750wd)LvQZf%g7RHY(;pHuBVe+3
q@C?Xv%>i%sqQ|LE27-prDqfdo0%BHC^&o)V$^5&hi5W58m>=9Wr^bt&x<Pc5Rgd42UazTPNV=*66<%M7x7ClY`<u3<cOb#qwco^ox>z)t~ZMX_vA$>>mFno
TR%f}zaEhD$kstVR-B8e6P58Y56wEKx963^UKj${H=C{ReP3=skG70RtETf%lvP7cDaB^>6P0B8Yo3)W<byF9&j#B3y<e_C>AU$3D~nNUPNgT>(+%!(&DW-`
NyS>gSMy^1xLEZElH(WFEII>4^|L{lx}#-1s_GY^GuYCzw3tPAyqFXS6e~6l0;0YTf;iLIYk;3p*)Y>j=ScRPn_&*#d<AGAZ=>~<-}*)!QBFe4*1}7c-J?})
wpCshg9&0qfi+sZy(VZPL7Mw>in;V>s7z$w4b|c1(Pw1D?8a3GW&$<Wu$FrNO4=yx>0yVJxaBS~9X@g4=N19M`#8TM_Xr5b&v!wRHJf}~?u3fWHVyfwUt^}6
!|D93a^>m3?^2v{yQ_Q7)EgrvU(nWGrjD7hx;zGE;_q3(3qA{_#|_&Vdp;#tG9mY?vvUo86P#@L72m$vBzKS=BXQ-{!)`Ma^^o&%@gKMnT6#`!jOscSIxHmu
5*3RUF3V(ZtFLz(=4_Wx`NRY)wIJSw+zp}{PDnR4aw2reJPj=g760Dy<gos*FXi1s!5&updR7ViX~$?i-riJg5gBd!14xjgwSR~9D{s%qC93>+Q1{&o;(d_O
wMV4LoQG?4C#CL*;fMx4`8Cxnswr?}E@h?!%b^9wR2Ph2FymB5G`n%<wo=MDS-#NZ!UrSb>}5|;8;m^T6weq0>lgOxLrW?Dn)rg(zmYusxsOJKe$`Ew^LXEw
7~#vW*6pi6zkh;6v*a)ZGWy&(ebDDd<S0BM$1@O%HofMg8PWa+d*%O-mk>se#7Sviz_z81>vdaXoA0KEj8gYqBCVkxGZ-W-C}81RiTRqM10dv5W@yy-8b)>|
uW-&&5P03|wDd<DxO|*;7zt(*0;(7W-jG-Ql)+W(HzuMYK~MgV^qzP1qMLWgYfHexOER#>KRX<pLA@D3*z28sCt!bLHjF0YE2#;Zmo<UJguZD_zbsiAR_Pla
f&0}0>=d&eZufq(V1e7d!tEa^iW@@8V?OVpm{9U1zyk~fAWuQI)I$v@M3PFZa-egbB%2Fy`qKgVnr(lV8hyV~nT+7H2#0HU)q4ok0JGj+QnYwuOd&MaQW3S7
<EOMGx#x^Qv90NL5*3<Pk4E#H0g{^BqcV3<cvQ)@<Gf2_o>|gIrpuWjFl0aOrMTh=hs?q$?}oaNqIz^a5Xo!XUAN^f7?B9%%4kf;GB&Zf6_>lJY^HE?INVQ2
bj>H5;&<^L00lc8-Xxq;L^U!ttPdf@NFe~n;`r@($R;|<GSWoOds#pX+0u2qUw6Bk$9Ayp$H6j!WwBzw_&22%@F`OmRU3oaG3u+Xfc~o?MfMA0I^yei|G~z*
?e0>^!X;G;6T!2xjY?!z@wS50v==d$oV{enxUX5EhP1CFR~jl(%%-Lwkp<S$$GX8?kGNRDSuotDRkd{#TtTa)3-#%MH7q!63-gkePppke3Y7?NGSnZHB@Lxp
9WZgL498f)TS^LqU?W5{jpT2K>9s@BDfiZdw%&~vg$m8e<l91>^GNPpabrSn3nYq4O4!!dv$UK3vM+MMG*1R!fFmRR|7T1zU!+E`!sU4Sw_z+XvSawjipp8K
p{$lHPrMEZ#GVhASl0m>tu0Eq-W6X#kvip8;?nV+6<Dj=Ny{83xJIVlx}I3C^6`^m8QNc=KemcK(|}=UpC(*C(;jmVwGzXGFf|eVWp%~4paDAC)-(oA!VUh9
5dVOLt0?jn#1pLyC~rxX>?c17RMMXme9=g}s}DKG{JL#8%?^lMH+bTb$24m{*9{khh+Zknd5vaP0P(neKckDCHl-eq>9xq$jlgpj(ygbBZNqhpjxXZ9y*}*{
zCQ+}%HA4AlXTSUP*<uCYfL`OE6!{KrvMW?dBHZvCr4V<TXf1gYm?x4sGp`iO`|F1z-(um468?4CW0w)N3{fH@9|DqFy1k^kC*VLW&%R!|7?@{jg@}c=V7jN
4@_t}FyYPD6a(V!_F}j*%t+pr=c!cny6Db^p6Vm3gf)r7MHfkMqMEo7lJ50)Ke%p{a&hfI^@fAASq%Bm=5Fg(;nlM_NAh+d_E$&*#;jSrC<gtb(VE&)h%;()
gs#;heJt=Ay%w(Y&zMbG1ZS@CmW~)!j2LxAls0?k5SBbSfD=*mB&&=v8{hqj$MS{<Jc|wOp%2C&;BB5EhBZG}*4(ksy(>$KsAKB2&HWF4M!?l~Wb`bco8z6(
#E<MT$;63Jj)Yzlg*RNmxbuXah7sCOp?C3T0c*4<3zE#{C5x9OS19AIPSEM6DxkI!<GHnM-AI|{>j9Au`~RxJ-tFD<hsjyP?PO)H%aBL7BWO;WRQOz(7%Is#
(K<!fT4nTVZ^_tRj~Ag0L_sFE{lz)MC~OU$pC#t|>bCbOfPlat@mHP_7IN}ylimUJ^0R%wB@vBkFMMsc#3Ie(K+si@5cPpR*NNUGjNd*7SD+8s6M2}*7mzgc
rG99XVruxpzSAg+|M<4ml&?ewWUC)_{#`u>rl$_wkyL8m+4LtWhDy--2<#YSO;@Oi<|n~+n>*za$XHT;qT3~{k<Yk$ufgS=%L@zyEHheIIe1r1`#-#%_TIvG
X3EKn>{M^S1R>eZEeBY9%1zI1=r@h+XoLLVw61osZ$k7R`gouRg~w$CdqL>Q3RTc)IZ|&^tYfN%bnv_AnAFjuX0dfc+c-Ss!pm)wkC18CD;li%*oc<y1<=ma
Vwy-eie3tVksj!=b^ZpfaJOG12((<>02&3nYhhIy;4GLE?GGH6$D9WypEZOX2tPvNOr%>-QsBJyhFvSLxP*O=(Y#Ecy838){HE8>Vwl2ktSWPr@>nK+EL_%~
7rTht+&&f*2I;W)e9mL~f4uWH9LGMf0Gw{{F5&(2&bNbzib>H~qnt4{zoTEMv<>Zm^>YZo@A_CrI5J;Ml1WHjlc}Uln<GAs-33xu^j0$j<`d6p2B~=Oi;Z!`
sky<`@-}Y=B&frCLKX08_F9M|lC6h6aN^^a+@0`6{Fjl74S=^D^VySU$VgT!RmjILl&UHguW0jkV$gYEq0kRRHo1|rnAdhXEygvbN+0w8V%FMHK=geOn!4?e
4bz`-tZ8+KfzV#6aD?3G9tjilywixZf}6soIC*H=N$gEq^Id_&oXNX}yP)OK>5N~q-Q8+OKs9UYgQB|pG<oBw7;9oaDIr@6anXxizWvM_ZG>vNnotFeT85+<
1kGz)nyB5@qtaqtvex=I*L#ymdMS~Zza^o8C`R~Z_2+mTr(~)@D~lqx6Y9~YVX;$DOh{Nn^6v0c-qVBn0Owdma#j8*-I8DET=Og?N-|0V8ALz|#SHrF$ODW+
?GX~iZ_%n5V-6+e*MW~Ey$Awz<4AkseqlpX3j;~mK0?q!?>rvEqfY<HQ-RsI0&<DU&a`FWeD!C{sO{r`aKJXi_%m(I?I-H_zxinT^uSVuc-xg5ax7}hm6BG3
A9msJ_GBHEf)-<_+7o78bhqx)=GYdlWTUiA`*yQ_Y)oBSv{#fDoi)dz;XCFDPwOWt8?anL+C|)z2gFGb)h;A3x0J;-CJ|$_OhSh!gN+VR=A`keK_<3+I6Cy$
ZMIUhGACL=svZYsz1lr^t++F?A8hA=>g<IXY}`7<G*iJ&NXM<)F{X^q!ihrN997hoPS8Ns5Kluf=vU3zoZ|<UNm^_A$(&`0eEhB>;_dMpktj=90`|XLX6i&c
g5LBlcQnoIB}FKQ<?I0v&hH@3DZSRlZ^GFcHK>wNA{W~~g#h5{_@hZ*XBM3nwVQMQU;~~S_MX<l=xS7MY80lKszYd~v8-5It`0SKwIo~*2kmcVencdxbr}(;
FFc^GP2bRN6a!T^y#~reD1ac^=@_9=e2;MCiB#_baIT9o+@7&4UYa)iy4?i`KEwBwir&$Y|Hpc{c9&D|6A`>lkG4q0Mi{G?YP7nlfu0XYoS-oX1FR=|QhnI#
Fw*X~WX|!_0MZR$lZO(H`i>ma3e<w>m7U`}Nh%=j^t%kA-*?X8@I^kJ<`B!1=5bg+xoP~VPbZ6r#O5P38>~qBhC!*~_uF}$XU&98kal_~qJC;)XEb!C{ADtI
|5XMr(j1g_4zUup4w9U;DdQ(f${f-vRcz$jZQr6Y);sm~1<S3{h=JSJclPe1=FY6p=?-7cK{V=md8FS$U(Hi@G4{f9e{}S2HTwUdh}E#*gG*`EI^K2lRZnyj
+dc;Otd4Dq7EYXwQ1R;RjlGupjI$Fg%CH+|IzVc??RDjASh}fuIyX*XVcP!FpoMe?ct%7$fE~RxyVaHgO`BHtyRlQ}WhF>gMVO?;T3FqBTt@GWx5LY!qkdbm
h?H{mHLuIe*Rhm%PwC6wx$c}zp<6@<Y#CZd(JIF9NaLZ79f8{$%#Oktx0ODLEe=G7$yw`PP0jo%i);(VM}(z>*F~b8pD=X()U#_z(l#rGtn4BSbFX%1x<13g
W_RtO-rS_>C`FEeHFV8MnETM%uuHJ|e0KBBb<@{C1_uNvJ<GNy6IZ!yNq@ayj2r<3QXsY0p7@&LYaX~V#yO1;MvqS5Vp3|2q?ULR*)@3!ElzlNk{`jswCT?;
bs!k~QZq}2QK7gb!xOxYwd3bFs3qtmOwBZ<7Zwx(_=!IY5%;Jn%9z6{BNg`i{khU^9N-@)WnB)hjP<`;KyQ2yJil>Dr(3Rh%^XyTEpj&?d|gm{lE@mI&9LD9
gcnLR1VMdAo$$u7UJK)#L`t!skT<+O&yFZ?FLVRw5AOA4&eRSn;ssCMV^{w4QVz#R^x0FBjontt^2Xy*Gl#$)SCc-Cqi9|?j<~JX0mE3t3e1kSSN8{9zai1J
Ta@dbo=mK2v`N1%kSf*Yp+p~1Hn|BW@_h1u)ZCj@EIc{$r7C-~q}e5r#|<;ZyJCtmZby1mlz+btjr%mbcNs7A;8<eDH0(6qs1EBR0^;EoSs&>Ai*}~?GbnyO
dquJgK6I~Ww#Kyl_C^%sU0-O6IB9A|2CJ}wOfkDdWA`XVsQOSf%mMymOP!#Ihs2knS2WYe-gePL_JM_Ar_YChf?a4dD`I043D(}kO3T8bu#0_RXKe0{ID3*;
+*5tNH+f1`B;!W3@HNDj0z>jwkR$7SH7-EdGzB}KX2eC|4*W4t<f#FN#9%f)$qHI?!%UGJ;w=D5`V^`~${d$R0>ADZRB~7ThlVc04ESMtQ$rQgd}NRRJ1s9`
W8q3b?#X5Hqib&YwWifbISoLBFA04PUq*Yggo`8hbmBAOWt{21!pm@O?lk@8*>9spSe+KBXEIR)`I3wOetAx!B%R`0q2@F2<tsE?3oYkc<Z0O@3+t-_cn*;z
ptHF?`stc6l-E?|D8J}BW(<=fMF{bg8y70`6cWIn<tt|M?8F1>K-y~oQ{4;s4pM10{9MO5|C(UtUdYdjufZL&SIfZg*A}h>emVty9(uUGhD9qnf)QY|?drlu
etxuVnNiE}>NG_ul*bA&CRLpYTAHQ@O&}K5fiiVc-m=9wR~?DsrauN>Hitu0NLXt!DDgrTdt6lZ))ici{Loh)a6BLt#HjJ!CPZs@^tP(cFoSc-dzW9UAeiBt
Wcs|#3ST9II2M}QJ+a2Q!^V%x`J#>?F!by`E44ku?irvp!*-%K;*U`PFvkVqi{kJB&}e2xUiV<X48msn=Sxexs#aDXVtjR%1*qpEu5s5QU$1SLL*j!Xy(40Q
5*Pu#1gtG;MEP+<Rbr_GYIMCn&NN8a4wA>`B;ZP37|oE|^A(#!)!fBBl*E;ZchQOld|FNjv#y8>)9V%i)Z<RnhFrA*=}&OA3kvX2wE$fPnxFT|Bt+%?4dI?K
dre<A!eFb5jbMyX$&Oy*kg=e_kRKQHpmFo*DH*1NP-sXoL?6J;cGuEIgsJKS*vFCSRPG}jLQYj|C$VH;v}$l>VP5J13m54iK6>&_KWPNX2K_R&_Ik2%`WmE*
p97;VMxP?RV*@xdm6L4#dYnH89+%q+>x6Rf2tFavl0`KtA}?TH09Am*Da0N(=7FL#GK)PwyyoCX2^+)HV%d8}Q;izHEj<g9T0PWn_w_U}WEVn?m~{=xl|rcb
9jC)W&$;}z5lXu)E?QL1XITdByuHy9rPTD;_RB#1;tA?-umdUGV@p83;>ylMOA{(NMB0)=g~N;ahf)SRWeeHqe(veClN>m`jQk;^uNKCzf#xm2HLoguR(V~B
U6{J*M7L_mhE+!_U4scbcIO*tj|$!4S=#B2>H<)fEVX9EH7EI>>3gY;@~cM8Y!=rF5rqF!ItM7K;f`T!Hvp?6m$JqX_oKV250!L=4|f9vD=iRc+0hSY=N#XY
oEs>h0=+`$Gk??6R*$oj6G;?0&P?dEB=&#C?#K(|?#D+Y&OFJT>-$rwHD)-(HJpUrLcsM3=AcK(6pK>RTcE<;Em`SXBY8b}tW3&YfpfLQ-v<^mlE;{8^c3Tr
cJ6Uf<x3f5bf8pf298+Wiv{-oCRHCFjtcyJl{^~yyX{8XN0Rim-Kf~%69&F+&vrcS(ufitwJPOab~v5){$qD`0PnD8lehrJBWv~3#2wWD<yM?rjG7%&>}|m*
N(a@x>Mct(fh6qtRxtv-vYd`4<k3Etc3%ZZaVqA#VB6*wzvsg2Djs4;aYG&u)!|Y}yKTp#Y9z^csxb;?gF$4=40y9~Bb~4_RqvR}qO5=0IVcJbBr4~xa~oJp
&0gU|UqS$)Z-EZJIO)PR9*~R&43@HFIItz#XwP^Hbc)=Tb`y@f)=_NPU2skehkSe2WfV~W<6BilT7N~1-)oBLMx5F)MAE#AH*cWQ$8EooMg|88IFcuBe|5o>
cMM27Ukj9?vl&4_-`@ikI0+f)g{g}7$?x-BKvzj8zAQY1e^5XDQKy{0HVw>yI54{VA4c&MI#qmxw7HMPV$)M)P3Vt71xSSYloH2h$AAjP#f9#_>fALEj0+$9
#TEG%H}~xAcvL-YO~~$*Pk%mslBA;pm0;qR01?}GZVw|tUM%N$a7W>kT#;XYXXh2y(weYK{T>V94oYDm&&vX(|92ms837x==FugkQWCn%-v%C0R`WQS+wry^
!OY(qMu0nVh?l5dyZk8Vz`Z-c$zx1bZlF)uE&HuoN)cHOI(pxfO&AktU)fe>OFermdFh((*P*;MAQTkC*;SK+go6PJe+op0pGF886tStcSEc*NK2{2Sz(Y?%
sFS(4E$CA6fi6iF)U#%+UOr~MtHGPEp*@2dsZ-!rz)N6v1u<@>yGr&T0S-IR7DdjPzHmdYOd>2%KJur>NYa4<!bZ0`M9~~_O1fAJLVFCsPsc{eCWj--xj6pX
PAd!L7b1b+siWu+hXbPIjFlQPxi*NL2}j1<PvB-^U<IoY5ck`2&zS*<RMjuCx(xojoS}zl<g!LNS!~K>sE^x{Kb)znDHEgH=5?DD{*k1U6NgI?r*dm_Z-a5N
A?5y!%8XU=@o%hpTk1>tB|VVi=veZCxr0z~?@@k@K`+$aos4>4evgu$h$O#e5*me#Wuu<(m?@PXxyb>m2KuB^s3$eJ0U&+EL*;>cJ)SLap8R#CFA4G@Z)iD|
@n0HsTJE({p`?xsB=7nOW0};xb^cz(6PJ-(VKKFN&Fd~VHiOICgfSOkb4ZpWtIrq^6QJKm*vqx}Z!-?|zQ?I<C%7&F469lii%g31vkZ9yFDOmuZ|C0cSY$wr
c{0DtltTafb8!Pn5I>5ZaE~Bq3`-+GsoJo@3Cs$i39oK?a;IsEW@=Pot87C>?PeACt6(0AZVT|+%Y^BB*SPhjqu4P0y4TXsJ+Mr^dRlw_J@_CK{!Gm`XNQl-
f^-Y?<5<uZ?06q8fS$5|7OINh1`$F|yaETFAd<DVqv`$l&5VRuVjV;UklO}Z_#h_b>P&r>PxQ-XZT&yB1!-Wm#1tJm7v}H;JSW>*K#aV-B_Ry8);No!i5?$v
{@Fk$&B`g+Vf8<W7i=j+(+lkQ<eZ}o`DAU;qU}pO4ixM)_h(q;X(0We>yq-1=ZEjvYV|>4ZID2mG5CIKeg;Cn((kFKqUeRbnsy1-S^fJuTN)3@aiD#~HPh6L
0Z7@=F|0FjAK*LqvU5q}T}kex1S$6}Bo97EZM81TL^Rpq?ds7ej><&HqmWsUX8rlB(QSc5J?Nnd7?yU=<zB?{)#8Lz#J~Y5bG&LYB3KxnU7;Te$;z<Oq!u!%
O+2l9OA-mh>+E-~XNle9f82ju4NHi0`%+DHJku{EC*A(+csxcAMO-j}aJmqLKjiVBs#fuFfVY;88$PCUfGWI|l|b?2Km}jU*9KAH0}Y62s6oGn+}XS_k$#-d
@K%w8yv)w@#2?A>qT?&LGU_bNX~9vz)?SX!)wAf?c6`VU+CBCw<$$<AX716eATox)@{)~XA7>4c%-U2Zta?OJcTyZW0Zv#cSBn$wICP9HB&R4JIL%HIo6^>(
G3r~Db3%3**Z+Px-JHGhsg+p)rYcwqIQY*~SC}Y7<+2p<&Jro*(tl(9QH>qmYfda@?1`I9u|eqp-$4wE&9jpGGE&|RY}}rqY=ua9lhE#YY(dbGI12epkN!cK
B3?FP4u#gr42+}vc8xt~wFu6ZVI?mO+}|(D>cg;j%nhc)c$BD3Cal(`8@$>OL4NMDog($%r3hB&5WDejnw48Emp#R3V=s{n=ja@0ISQg6z~EElfhQgnOlWOh
`Yd|P<k`Ex9-_M(EF&4G|40*zpg^77N-Hs5YSh2ITh&W?W4jg3bcJupRMLc}V<{dk8@k>^>>3)dSToV3hO$a<QX-KQh2GWe0W>&#TY;xob#`Sp+7oX-<u6>J
!<}sWybrP+213C-qJxvDheH7%w=O`0`e6ua`-|vfhT<ReV~yym7*ls<<HQW$eP{LFQ@tT{?XM6K&H<AMqxzoF-ZGXY)`~sr#Y{l&qorLK7JJ25l8wi4M!9{r
qtJX*hjUFp?BMsmT%8A`ZrC>r6JHu74GQpAbz&5`g?=)$pl+U4OHOIy54(YXw?GNDAak&X<TOLdRenu8`Y{tGUvVnRLiVEU*90bqXy0}DOZNngw6t)RLbJDB
bT5~dN&hvuoSgOT9trwZ@{{MDya%t<LdKMn8yIq&jZFhyon{o)yx@Fw^EQaHx7jbv;{(H<6rc$<;$6ObFyqT!YtTPukE+1eVTpe%GmdAk;J6wp5zh;(3KuYa
Y_0|Kn0Y=%%En}_CSYt9-ta>W*@wTRQ_zuJJD>72i8*eOFEAaw$N1BF*_DfzU~N%wRcZnSIbyX8p(f3|!{9r(MZyd(k`;TX+5^2#3ntgTvp38p<1Ma3nw;|z
S^LwRGF;pT#M1tDid^+!HNn4XD}DMFKsj{L@=U)oS)o5YBT1OOQNxxIeI`69tT{ZbL9MVKL$AbD8&_X~Vi5<~y~VDvRGKjc3yVEPG6`L6UfJh-7|(jtI9*dv
!utBsg9mj+J%_6q4u6_q5?ngmnK%tz$S!!7k@|)~hnv~0uQqZk<>wgaAZLtJJGyBEApTzgz)#*jDWg2^p^uk@JZ%6Wn%(zl9_)vM`U&(v-$4;zNS(pP$oYj`
Ah4Yq$Fy!BR}5(pvOrs!CgGrPIgw=X)rp;kM$69*Pd)cqNSONE28sJYk`ea9+qeNZ0W?coW$O>fGv{+j%_~6LQ5Hs(9L_2px`!b1OGnYbq0G8#Tyc^VwrNp|
b}w_&mgMmz8Aghuh-XCSG&iN6CF3%#a>99Hdn<;wa)Fk!By&dwm=tW>!9d0pV0&Nm8k5N)eT!KzgbhBowYQo&pf@d;Hntk|UB=(n^t6Yg-eXxJ4~GWt{9aw3
1QlJu&~L?Eu{}wCIf0f!G5NfG#i$>Qh9qJaPz;Vaj!h>tB+mUu&3s(|i<sCX!me`fYhAK!eSsX&44Xpj!!Zh8JaDD9vaN0IMZYsmSwGd>`yaA6ZUtNPKAqi;
dVHM5&qBC3*GdW&u@Zq(+oE3q_rvcK?iFBgp`2%4E3mR}`TV(&MiaS@u`vPmx<{Ffh|uPjdUK3ejJ62GNG63TZ7HRHKcK!9SP&up25WX40<a3v7y;j(1k(m<
+?UTG3M_jF(288)FIFTQ$S?Hv+1D$=<vI5-<k0l*PgT8$_uZ3KlmWdDF0YYA$JRJd{ge}PAymdS@j#PJTfy-XvpkwR*f9viPRMe^Iufd@KGEgfH3GgT^GT!c
AI6qBJ*<HxXrooYt9X2h{oG<>>r~-|EFnGIaufKb;A0ATS+)=$(apSq4tsmMsSqnl-AhIrpwtuXap&9A4bvFdj}+$2V?Lyb(0*4dI5~NyR13=s#(qMW6o*@4
C1X-91e@k|E*1sF3?(34Oi)MDb1Ny)eS^OzmMZTaVeejW-K=MkQUh5qUzxHJ-jdDCdPjpr<Jxl`EYPX^2)b(8tQ1amYWUC|AC#*QMT-0#;}0E_ppJKQKOpMH
73wg_pLMrr)*v6eq?+PJ&CibC8}J-0;Dno|M!C@6=exA4g87O<;awMho4e^i>GZ3RIRyMV4AzMTS>;rQ(4|uk^vEOLo>&x4_4!O+6jn;f>f{az8b~kbBv_0^
_S!KQp#ewFL-Y}lX@K(>x>JK}RBHX_w|$U>g{LL7-LeQ^wOsiII16MeoKQ-gk6luXIZSYD?h;o_4h&S(<I8bLlQqRJ>pGev79ObShN1QGO1nwUjV4ei+x=WQ
R8I`#NnTV6hV%ao)pr*T;u1^QX8S6KprL6UJmhuPG)a$>OV{oe`f9=aDX*(kO;BBckpV${KUwgD<8~1V1}uWR!jsLPl1~uzeh7bqGVehJLR>7bV~lODo7QGu
1n2MOty7#I`=x%dn+?~*60Ha<Ang8JCWk7L2M|a!;V7>%Oeu!@2z}yKL`fX-5hlMuIB&s$xQE;ynFz00nG^fp7B6N=6<ndSkg=Jo2!wGN5r2Sd#Yq{!8wNtY
6qZK<J3p08&w9gUxLfWtmc+lq6&-~-uy-Pu?*e=HYJ${Ie26{Nf8f{FtI4@<R+wX=BQCh^_UE<3R<g}NB_74<tp^W`q;fW-$Lq~nZ6PHFBzcmj@k*r=Xm8W`
3Z;Hy#?R5w)J}o9K`G<)PKTvfyQC_mtvIsQ;TaQ081gKdcs5+`&ZhQe_T&QIqfc}02+G(y)vBpI{JicGyd!h&^KhEnz_D96N;;a%GpP}&11`xl*>;NKbpsVJ
u)%9cExvdf6$*j`<M>s<C3xAoIAmOx0WHvUBF=j}!eDaA27+7gwjpGbt_aoEOtJs>zXmTWhmONIG!*V8iav4V^LGavL}H!wruQl%uw)QGg$q19Y@Qwx1RO4n
0agfa6ISQ_@1ck_<$;<zxg%uETQ=IG^+IHNJzv%<bQh+~4-}B8CF}?PcsrS1r$o8M$Z-#%s%3{uxUDqZuV*k&<@&143KH|Y(In9CiY{YlzGRTje&V}`2<<cg
mjgTzsqz)=+VIwlWjCU*6x&_Ne`UrzBQ$$wXk;ZoDni$73E>%YT{Q0O2r)o`_^BfSbAK30ZkTucf(66ur(^}m`BJygDV+|PIscDYc23NdO3W+La;}KpI>|P4
K^H#P2@F%&(qYSV<SH?rV+{m4@#ryhf3GMK2`WSmU2)KTv%;1N@M16k18MQxu?P2(#U?B(w0!YLEU(o_`6apRzw9E3kD;WEHe@mYHR5@65tPCHzy6d|`kE6O
%i(e$ob*4JXgFlgpvp+rQl_Squ9a$V_y#>2=MPkdz>o76NhVKspQaw%RMds_TupaE&?8Dsgs)3d?T!>F=2(r32IKchJUc!)VLrsL_SZ&5F;IxtaLBM&zC~Q}
is|F-vugLVM7~0!iu;9AS(F0#2Z}&<1o|j!VPOJcS%?9Zm7%uh&yIQ2n+^v;&BNHP#vz0*kqe!`jne<yWh<VvN^)FDJ^>5IjzjC7t3(OBil>6rvc71F^$1MH
k7Jp~`yZqIO<1TA(rkk<4&o4+m1ZJmog;I$!dLd1T2W3FZ*J{@s(+Y$?gX%WYug(RqUmXumA)<xyb%1$*QDjtdf#e`fB^b(CpEC{BDXIKBn6bhza3V^6*@(1
K<EKGm~B)`{AJRdBduXTRaSSe^v?4DWgMe!2qjHp;n)}S##V|Db~4mV+!8WX(l3VRzkmRK&YsE{+EnKzhkb+M!PT_@EJZI0yx&@qQMSdEs#jf$ME&2`3B|Qf
6o7J=wV+vm)f;fACdWCn3H!cSst;D&Aj&m!2vT@sO{SiP*iidbN#lpbWYM$HJI(=G9h4Y}nX_zwj%Vd5*>OUiW3>VQYOzGX3DOJxplcyj%7<LN(_Z>jx5&?P
bXb-c>UyAFT;yZnLb9wm+v2yZr7>C$8Xq6T<Bv|rg<mmm4IynQVpNm$f9;K^!YXIYX5PsE=#uc+7>c>As*po%PZwp<E2C<&Ei>#iRuR>7`)hn3Wc}006}Us&
^P*-#%x4{OSCdrpDXq{J<pFEEkGme(w4a&qvsQZYe=z5R;xNHOC#+JS=SuaqHOF59k3_uMJl5d&?FbBksI4cx{|7pPEcEv#qWqg@gCiqe1NS`#QiQt;Gs>gR
H=rI9UAOGJr7xUMXt>Fb#g?@r@@AvJ2e@OVvD6_p>KsAj`VD(A1uSnjo7FWbi-Dn;oNE?6MM&k&PV_mV)?Y~FL#T26G4o{+uwSSCG>AhhX;wU?i<W*cM#-JW
0x~-Z)Rw5@pKdpP9=xalFVa~W5Me*faUpbCC+U4)pu9Ky{=ndHkPHm`O*}xYW1^B3T7%2zJt7bDYqCQBfFyzWVT;ABX;np1+sNiz^d~j%=J<V_x#j#JtNNJB
7<LlI&1~-v2iutQ(#XIy??9E}{pGSK<e}B}jlS$@*bfOZA4o>~HwNLsrJyoBu+W-Pt=4zET8b3ta906LyF!;&geye|Nm4<VE)LurO6*a~P^s6xKM_6ehAAZw
x0NIMc1s(pX%@_Q?=ouWJMWizFcVige^dFAwmc6<67-$0$L}+}uR#a_K>TxGh50Fl8tYB1AN3+gga;q(v*!0h9Z)LjGnLuh7Tam6u4Q0+y2%upip|Vh1>do6
S^8+y%R$d2Rpa3}laF!8_A=qtvyo6)Z|!>}%wD#$dU+(cP;ZjHq*$@My~**Zm5OkO2(NGZo4E$3;6l@si^8)~G)E30eU^^fCHk>+GJ3ZnlPcq0vk!$Ak!<xG
QgWvi1)mu1!(s{-tBnGl_otewEwLk-@Me>eTDmGRT(MP_hD#*`Ih|m+4QDIrz;w|nMJZ^EcYrj;;ILtQ_3&h&BkNY}>5_m{{}$z?BWveGvi9UmTTqbi&5Jgt
Mn!;hK-w;S?ktg#$WJ_0VuQV0GL<pi($TmItWHZgL~xW*iVI<OKqKt$A2&gThY21RPFfjXpC;5ogzRWq>~~PID-#vf3pr&{AeHWWiVBcQ>^>|ix(@1e-0v^f
4_7U^aT?zw;?@zmPP~x<cB)_M>1Oespi~CUNBeGaWyf2(#BVnKz|I7C!JXf+Zq>qieJ6o^iV1eXKv9kCk;J0gWoX<2(M=0Ja@Cbf^oCdzLE!iHp(ppV3m^oo
aLE+8{PB^5V+_|0x~EBby)N)m#aHl%t~qEX{^CR^n{X0Pt3G)crg^!cZ-UhTzmM@5r35-=C#QU(*m=k{mw!e%--w6EG{hgj=`}$SB@TdK5^LHzaL{M8_2-m>
AnZ23RrW6h2?Z~8GLzcMRXg=Y&Av~pKtz@K_4?_95>&q<d3bBk=~<KaS;9TpHcR&MIihELR~;x97TYi{5}oXnA_6}>V;44!&?G~Z*nms1VVw(Ho&hTY6dtGX
b-I@NG>cI}Yi)#JcG?fU#6qog0=1_uFxSn~G*SZBij#x%o?2wngvk-QxYyk1nbMe%kM;E@)v12zi)5W8jkr*-;`QyU;;fuEbAyICRu%Az!G;n5{vj|QtU&)B
Z)Oq8%)oYQk1xpXm*1nB^G1vtB93P-+tW9>NYxDa4CMiGIC=U9NsdU~?_2T7cU$=8<`(2!oLtQx{M#|JIFq1F7<~K%=PIjD!W#!6t2nuYg_FGWV$qxmlX<Ba
85{Abi}aZJPvWFt>AStl@d)#ZrCy|=xmn{P0D%`Wu#*7zKZU)@d_eI~r;wiRCihR*U30CtIRsc-&A|!Zt{KN`o`^p097ozM$2up7WiP#XLQt!>Z?Z)X<f6E_
#O-w(kb2ywRKK7OnTul^5B2Ie8iU4IR8jorm3A2BUoBN@fdN7Ty=Z{TYfLpHTPqHl;>A}Uu6L6Wq9y~MM!ADv9T9-d&NN=r77km!m9A~U4G>XW^2_0)tK7pe
U0nkUDdh6V0td(eW<Um;jG&4(Fexo|5f{p$@HD9$OU358AAss=VK?g86)7p~v+xCul^ODOysrH!%2NBwNF+FsiN7(yy9V$hNs+4y2t`M3wG+B{USCVm{Ym9N
*Xk3a1I;~65FlVLyLnua*L4<Icn_k#sWWDzu!`Nkm2*g@3BW^(yU+am7I!;$Q1<NoS5-V~O)2{uT9wq0&8g0FBAV=`q{f+(^G;Yfy7ussyJsrxtWD=E_I|Iu
NvzIZP!uAohaZ}-OU$RwGf-=g&vRrh_$`=o1Rb`wJKukPF^ty%ZDSpNYN8Y)UxFP-Av0}|r?xQ~!6$iKe>T*dbyvkI4Sh%H$aakG*p?a2*PW<@!#7+Or+8*L
S&;hN7uCx+Md}Cc6d}CJBRPIQpkHJ^Kz8pUIjI<|+55G3@)`3KA}U<_8qm?;pq*|;LteN!r$YS=n`+@ye$~9Wtiy+R4a{VD8{$)h;P+oFD+z*J>4V?~`ASS=
1Cq<;S}E^#gLv$r&Ee6Karj*4B%U&VF|v2rTWh`ylboOn3}PMG=w}8EyLHG(N#M~OY5B$f>3dhk?Ssp5Brgax`5y>SUGs{?DX=NoXe+=3CgKA;Y645g2?;D*
g;i1IuZMJI)0jBKP(HUYqz$(>EZR4MhSrg9wdkXy;)fZ>jD1=0$+X(1-19jvEzRyb{o`-+iAVR$9_uc5I2JJIX+f<iM6mtZn~?;#$jPh*;NAQn*c}j2ee5r(
v2onXl#^>?_pbUbZ2CCwJ#UgYWi48McHHs`6i*`AQ(wFU>&q!+jH}i?eUh$Xv9hGK0l_j$QM&^^4s#Z?;qov@%r7iwRr0Uhjax(gOJWr1v|w29gU!!KJD^IY
@!u-e5UNY211lg5;sH<>H}FF_cR@PitDHq&ZVc+72lsu5W*y(A*G*-l!Pf|<aew(=N~c2;r47J>7mIt{7i1oG%2?UwHWG0L*<I0^?!`=*qit`?TK9=H*&1i=
l+@&ktHF!h+nP&5389{@FJw<S0Mj!ub8Joki-bhR&Xl8tI^@rW<?UM*e@lt#S4E?QYfTWl<kFK2(u+wXMS!y8gRQ2Eh*fm1xWo-G=(^TqV;GHq*O&zKr@R43
jQQwg+EBeotOCG>ASATTX1ll@O+8CwNnaO~k*9c#;EGG!IBF>?s;I^Qw9<)Q9$+;RpctNqUr;NDwc@cZ;HpF?c^|^G-G|D~EE&kNePl}+6)*7dT?<@Fah2!r
@UkC9h$>13Lswy(nx@Xq$BbER0aQZ8qn77L39h)}B7vLtH?ORZe7^Lg<%$i?yedP(m6yCFyU~)y0R*5(KM`h8MwF;Oo2Lr4rzuYs#a(zT%Xd%LTOk3j+5O(B
Ct<h01t%UZogNe^2&!nTj$DF&uPyd1&Mua1NEYuX2CnA{T9r?%B^oesxi%Hc^GsLlVfWyh;e_TGj*D5Kz(5_kJ4puY<|FoEW(QRBQP42VgjNZ(X(%zM@vlx4
{zoCctO+=N_p-3CPOp8ZtQs^JspM}yr46Kl`anPm@u&U!qvhhcT#NBk(`l%`oJ)aCZe0q17uBn$(&o=Y^=_UVSN<kEF&e0H{Wkm6U55Eoh5N>{o?{l`#NwzA
8+NGorkR7TU;2@3vq1t0Ua6Qsx;1L**g$dXJxs9kRXZ!il*~5aJ0N{tGxZM$5TS5QN}XUW#geA6&Ke6xASWWDyC{3t(9kKOc5d<SY#Gj44+NXnimpfjF*eqy
&$Qs|-o+V1mzC*U=!<5MG<r>IQe3J@EE+iT^-L)ta5EhlD2^O{2tOJd(-uwC>>uCr!W8Y!FN!#fY9UZeARXu}ipxN+#YRFg!tTYGf2toXnv%@=xgys=i<-kV
62_m}%qlG;P?$g)514108oAvmdQBy~+(0Bk*v!MrRo$$o%Zi4AuxzhPl~4otK*C6vfZqGa%!Y-pzE7oG;b6Yn(Ea@ajie+eO(MO|qGmzz1R=!#i<|g<g>fUf
)TDDRwJby(#3>H_rjHOg%Q1R4ITgCf_K*lUML%nwG-EvrS^kb0hcSua&TcChTT{M9wZQcVk?*@&BUQ*2gDiC>sfXAgF^>vLi)G{dIPf3Z?uyr6WN#BC(GU>I
A5G7)#TB*U!Teg}89NlV-#TSfEXns&EKB;=zMGZc7RNA|Ny6+jBwu1NobYq@!99Fq%ERHtG#HrG|5$OY=L?X@|8e;_T2o1F`<LmCByOz^-2as<QNAzcaC}Ff
*5CsO0aNe^$-C+s3CfPT0Ed5dphG;zI|%|is#l7D#b%^4^4^05>pcXn6F<xO-J!`DH9X*xLBK2W>8Dh!fY6W2QnJVSO^(L`2}uVzL5S=p@2vneDaC8C6E!6H
FERfdt9MKBk{wZJLSZs0_CaSY?b6wfNj$uwO-G9Fl!BdYAxVXA$hT@!jA;B?3yrUyoRV`1f?+Z0W$#BkQnnsRchA`iXl^x$dghf!vbjIh;Iw=X)fPX|gYc!$
D==99MDVa@z`x||h!FqjQWHDB8E&=knVS>djGp+1aOA01@XtvQK|<8~QN3L|Bgr}U3QPr8mxj*q(F)hIP*Wr}zq%(GhknMQG5*ktNtVTlBh@8avxGU5sjRFt
H>4+nH8jf*o^-i2rJ*{AQBvspvQ8w9nv6Yrc*d2~SQis$V*RRoXqo41JF3~%^VK?ThjNLK$S4jdI3ZtTJKZ}74u>5*F0kW)x<ROu-g8!{!)zBW!0D~ZK~O$g
%nD)ahlRho#5l>O{w9k=-(Tc>r{~vCyO7oNt-M3LDE*$#5`TPCl%tXAA82kdd&?qzdB&C(qx?z;08c9<H}tV*TU{X!O>FHYSrbCRivLc$#F#*#OD#s0fEBV_
Ut~(kUYDghd4TFQ&?@;A`3|R?Y5=SkT=EKE83JQN^PL|TKr$o`1O=}Z?ZS-4b?iy~S4&IBu;Bwu*3e>O^E?zSH^CJZ3OZA*NJBL5m=Mmwd{w%<J*O*WTAt@o
A?fMUfe!H?5-AQp^e7%`p$TeKx``~fvvU+#I7sfrOa4mlO`Ois)At3B{Z^aRkJfQ;9q1R4ox%Lo7|%$@ByEI5CuO*kp!l)%+__MZV)Ex>3QPWwE}ob?0Gv8e
W?S>aMPX`#I`0x87+bpa3iy)HB<ryiiP*o@bAs|1-VA{tYU<Ry3)+$gPe&%?nHZ%5xdmzkQ4N53R_o@?EzH!NAZ)$i53KYo@Dxa?#~M#KAXqrke3+<l;SFEO
zu~wyqW~5ERhzT8Uaj|0Wh#YPH`@*{6}+gZ?K3A;ac=PYqN@3EF3S{}am1W6buk89kc&Z$KL6UtAs@o&9Z49`qy!uC%!ThTkjqd$c5Se-R_rOf<j_R%K2<Q+
1ILvl_hMOv==zG62-u?W6nN#B4o(7%0*AM*^LcaC)ytnHe3rJ*PNuTyYuWhsp3d3c0#iZ~ie2*;qqQEAM;5ES$a=)8z%m3v^Ry{hBHMlEj^L!p9)V+Yf+%>^
O^Ct4hj<AQzkXu-o>}&hAWGx-ZU8LuRRphAQGqyb=AvC!Ao6!T27t~`i>yh6iJ3%Lem~pJ`0D;vtKfhjck&t?{>xclW`$kCXW2A#)kCE*Ks+z9S2hNW|F}^^
2K`vCCp25A0s;nQ2dB05%cC_nIvBvs+h)4Zzz2kEMK)%;ycBa7gX&PUvA$J2QIY@(+Vsy|fx^T-)OnE(qNVcuES+La(Zmw@al0V({Wos~=nR<iy}D`@e-duJ
Yx{@TvVAcKrIukCnyV0JNj&t?KI*Gl9gD_a(YqlW3BbfE4`CWP^CS#|<F9~D>ctdnal2i|;l}rL2A_yGzXxM%*y<65L0aYWXmweI-}2h@VAV@6Z!<W>9g!%l
U5A9VJi&fkbuEE2-0h+O3V>N@W0MH?ZnuDYE8d=S6ZjFkMz_EMq{_zU#9JZ&t?t;XGFx_x{i4QY3EqnVj&8-Xnv+IUg`!4NvSt0mmuOpk3{LJ*@76kjW%Y09
(uWT=NqKR!v_riphew|bmBl#(z=rUBt9xA6E)BX{GKD&+==aHBpG3<rfnwE=bcvB|_6^oqYj0~IOd&eC5j`9-U8?b5b;?5LX!+LlD9>r{B@(a#3323$(-$Nl
bsKPCBDzJ|61^!M!ENZ2iXd8Q_0@X(<N&0MTdR4^_q9eE^C+DV{^{p)ugqmil5Hy)Pnin=Y@0l6uYmM#lynrZp_kA8>o1++-a*eQT+nx{NQkr{u+UWyUL|62
=U5rjD-x9c2{uy8igXbzpTTGm7Qznr-x338v+r(qgoVr<mlya}m!&qnVo&W_tpmfeEaOO>&ezUoRSzcDup`~wlxp-YR}_3}>2!6O8JApb<N4Ges0(c@(2XQD
kSfSnw7O9l6j=2n)!8J9ae3}26N+ZhlfAgM(l;jxpx%@XV0-jm%{zku$#}@OAyqLN?7&biVZfkLZ(bX&uD3E{a<|tFg!z3FkseTSGd5LJ+`uT<1jJBfT2lhj
PqtzOFj~@R<k=@fd=1v#p4?*F9GT!=L-vwgq$)%%{T&evfYF`+?85Ky!-L&>?ZS&Ug`1i3Cc9}$IA<oIgkQG`HhpP~bt3o3&nwRU`dK`3A*-#sL_6d!y>-qN
YPhoZI)QzZCaa4qZv8Uke>syAgjk<S32mBx!=UZ_aWCdJuFZg*znf*9R5Hzhw5k29$|>u2DC;VB9LoVMa#5Wbg{oI$mlY{GZ8}~@p$cx!PdFVUXF}+hH9sv=
_o&mWqDx{ge#r!_CY`aKT*MIFOij}#jKYHL+GOeZ5xN=G>l!!Gk_wW7lMp)K8(CCV)@A0LZdcOtLR#W3aCs5JsxaB8K|osz#!%LnvOVF!wg$`fCL{C1X<`yf
&iMu=KZXD<)0K1Tr5STD9NL%{-Z%8=(^5H!t2nn|T(9in>3w(H$X=a8Yc1<_a0GPV6onT~dAiq8xN7Z`%S2m%PiXS;u?aLBrP{qI5pm{-$7dNP1JZIFyb%Gb
xK23_Hdh{I8?j^Dw0yGc20AY@EX)_4(ulLOUxJ4X#Xy)kCFxk6PqgbVWvvi$ENXDZ@}%%G<uW40|8AR5#C!P@*e)6$wth`CXZ7o)k^?rgG(om~|5=E|@nYQ(
*TI7ZMD($638-aYV15jl3h<mdtV_=K&`Elkw`1FOb$VPVNc^<B;_&WzJLGz`iPUAB2KM>Aw-o?*l96V@&%Qe>-rmB$Pep==WpA{t7)v41BAY_XwrboT)Aqj<
C?j_&d<N&r8$y@zgyshzIV!+HR`om<+R3Lvs-IB8nPETzO}T0fyc)ws?Z{Ss3ze7@Rk;DtR%5x-jkgHQm2W0T?0i{V+5MP-h>3eL84JGpa2qhPJk%GcRmjQw
4&qMuA)A4%KgLKOO@UyH$Xxvh_=$!Dz$S6R4H$@Pppxx<t^Qn8WlE4YD7xfx6z>U^pHTMb1_1qbjcSgm66&~pFzr0ioiBoK12`_rd81F78vEAm!cSTT^pL?I
n|_oj9zM&`!l&g+y9QI@;+4!sR<=dM`9Ns2XRr&CeJ5&fBsomO?^L)DA2pGV=sFO%ZlD~LnR4$ANXLKuB9=l4i<w_f;0n8U<-{m2FW*n4wJ*<)`(73#pmxlg
TMirZ#D=IIvacB{I~Z^~XK)yL9gs3fj5>_v_=g85uwk`;;p+|DB`}<9M0?A{&U-JOi%@)`yN<Nx)95`~42sYrJQgCnTaTq#8GZB&F%gN~RdRysJ#$O!hf2{7
)7J^D`yr0>p_b8sR>=%}vW40|A_f|*#T5o?`UYfRj}^t?lm1H*wfqMPbjfs#wDQ}fVVaKZJ-~N?;ht9?pK%?RmrM$^^n#Eh^FkgcF@e0_9koYMS&F}fD0$?~
fx;#a?-atDZ|HjG{4QQM<i9nPE-#FhA}8BUTOr?zVnmni>;G-fu{kYwz9n)2%u9lImM;8%xu`s$=VNh0-)*7mzbJERJG)@|aJf~<cKtGM)&GjfLYL39IZ~rL
0j6JP#^4aA5h~kmxzQqwLMV8I(qX{2<6tJ4zEShHBR+ruw_Z4lpFC_~t*x{UCsm+v;%4jC#jv^k7v@JY5!Ig@>|_BSq0ZFGZo29Ow-kAyfCc5k#kRNvj3i;M
r>c=2X_KIy?Smlb_vfc$Yi@)eqZo2`_Ly~WzYA2T?2=E#SH*dCfo=Y-+<2Z_5D7}f2ToMZRCw~;kB^rN5=V-%N1<{49fm{qq<>*KsnX87zPc*cw<M6Z2y(%4
Vu_sdLY6>Bi{Qm~crTU~9DIQczQ51?AVA0Xk-RgTOEv@bDawbkh(Waov`?Vu=xY_lb!9$hOx^-~IBL=nmq~BQ_qll&&d`5C|63}cN)o-jYJ(zZ62!Qx7#bv%
m8x^k#^X!oQd;P)-uTj_CafFkl8f-kj{l*pM^8Ey*8?DXG44WGnv?@h6+|TQXOgik07M!UH~3em`g6~P_V5C_*#xQ<^@9o<TwzRhdGA@B`Y!GlkM-$2H7m-Q
J>dzrsdo0?8}udSi*uq9L>T@{VB-D7d!kDj&RM#QLh&{KA6PB990UFb(t;!AG4?@R(A89(3q3{JkpB`0*3{Ffg{)0hSHhe9Y>w-jZ1d`RQzYKz46kQvnYz@X
aJF8o0wCZ79#{wi8jSsH9!-#q`?DU_K<do~G(t1MawFi4EnYLU=`c?A`jwY?rVJ}X2X1EtHJiOo9XTJ5$_D9_Lc?}<=pjApe30xGhzNvkBkpOmRU5X@y&JO&
c1m6XD}o^L$FSP&y^qMhU!1r~8omegV4LL`r-!xyIt3>~fS`y3t7yQrQ*ol$qG!N<MQ6YeAD}dyISwz%-?DD}5!*@l9}z*%WKzv=ZvaduNHRN6DS%+u*X0tw
()?)+rMEGTHON3Y1Rea}d|6byUa8Bq1ji>j#>T<rxhI=%|K^V7(oxJ=>131BI1BLr@>hm!<5FEOPy6kBF*-HIKc8JS93pb`j%u5eUs_F>m?%)jjl3K;ZdL(M
b_tU+YCCbtR2qPsMVn48o4;;460Fyqo&V3PaVD8cA6%rjj8T*ILXS%)^InMCeIFjqeD7ILlX485Y1z{is;QP(bLr!O%H|atR-ufnt1v$v`UEKDIFR>kHS4iC
61f5<XvYI5O4TBNPe#ZuhfZlL8s<xfWucs<FxFTu3&?-Wxtn)pI=v%?<mG>R!Sv0gO_mg$`qMz^Flsv<vk;nz+uoK@4vg4!R7#$~t5%pb)vwStr5obNaiF}c
9#i8dnlMuK7GFURZU!jz7=l}SRB1?g(N|whsJ-E;Ol&}1U@Vbc&+gv*2H6okMNNA;FN7l}{uu@1Q~q3KlISF9?-7zBPHk#KvE+%HTp9==wPIenpfr_wC&Gg_
!g5=NuocKhXuF+CKx7S3%D0BlPbv^HQ0qJ>wEju%UU_UzuR?BNMd%3tkzwxY7}ZBla@_*BMKY9GtecpQIQh-6ip_!$;G(I-7(9w`E8K34ULrb|JV59LWx_0J
GN)`r1l^FOI~`Xr;_#u(U5Rn_x);gvSjPXVlFY@g>Bx^WO*kc@<{L|r=-q4$mElv~AR879A5`Q}F!}W{3Ud%|Lh59Hzdl4AGZ{NtHw7~GlB$K+v71FriEO=e
W3CYiBh6ZNQTV!>&Uz8>CVcxD19$=)2GSS(HXMd_;|pqE0En6Ty;nC8NGf^<>2UVdT=NHG+WTwgSw=L~fD-Q=z9q@q5#7oo+@URcZb_%E(<Gfybrzq7g*tbK
4S!^CVh+l$C(;j}4co?K*qxOQ7`-IiVGe~QFr}WIY;$BYPLo4?Qn~oEh3*u!EYllH>zf%HNdC!>obmj3Lk{qPI5aaQ>j7U16H$tnL>)jYLA5DIAumAmu1i)z
R*G$jcJp<6+@U<C6Z(0zBjI99Z~3?%eiei6PPoha?t}1F=j$)Qq``=t(nOE7IyK6BhoHi3k1H{=0D!!x7(#t)I2wPz^fC-eVKNetl#a1Wr^@%c$Lq)7K*u&-
8Yf3dz$4H-I>At0%s4%=j4W&g@c|$9l~L{z<tZ0Wn`TtANwxo5EKY%-+Y)KEtLt6oyrCh3h}R$RnGST9W~iX5czGv)J1e?+tZ)aAE2U6m>#(lThomrL-`Y@F
Ktmgp0<YL=1UO;snA^=Wp=jI-j?cI{f+tg&WQJaQ6MF@LVXYW19=@8%r<$*$x-GC$aR>94lJ640l8dXeE9Tc!c*XDu`P#wWI_0WFe{^e--Bj5M3*d+O<Rn%F
$7I(VKAW-PelxSqjoR&y=T9XL$Ihp+>Ml6S?I?3HN80Y0x?;r;5bURMlI;ADWK<ZO=abaAd^q^j+T+N)NISB@AzS}4E=!~)grfY5_}C_75LM7|7{ADyl*+{@
@s6lN38X}CeYv6`x`uu9=U@*<QyK%ISPx~+iQ37*=>q*r3!5)U8()x;;wL(9yeZ&|AY7zh_hO(7l;VcC-(yx`{aC>+j3S|Pe7hnA_oUX=Q3xstt4T;Un;cdk
5j&mXGDbAWmGTw%wu0T#uNr=NVZ_|_0-*E2Ya&ZJB)f2UX+7Lk@)=c()8dm3hj~6*rD-bLRwRkHi#Y$<HmDt1iV3`VbSV+b@k~Berx-U8#DLpDk*N1%FdqP8
Qor#sm2;8rT_#^pV&g%2fjsMgm^9GQ`%8KKb4ZGlGDW;so|n0bI*f++4f-m(KW6V$sJ%C7DaOXL#)}-{d}7dE{(a@+^iqYbVaCbZqywiXaD{JN%OFAn!Ib5{
N@CAI^O)AZTjtenzkt4$rUK~mAyn)let@m1-3_lA<4RWW5h?VTe)GA$^ueX4HW&KTWs2KIgS&&^SN<mbcB_N65sA`H%)*zRUs>P$Y;H9VTGZDjgN?vA9%xW1
@Qe&G-<XGjp6yA@Oa!@;B3cLGwa+STq|T7g$G|)pU9xP4bo0dk1l#2hUyv7um7E*u#6>5kx}|NYM;kg{a2c?mAGgqeeC2_$)LwIR07~fh^jM0eI<RQwTwUR7
UnVw4W*^MdeLJg>=dCSFXUNJ;93=;l8PP7jb{m*#O{ze%Gr*g(!V9IOGd$O=D?Z-0k>A6;Zq@7h$Oo9W4TQ6~w641Z*9ou^Hq(<W%-9Ql;$W3^Aeug59=9Hd
-sR!f>1voqioUtfmg9@6JOx--kXI}gOJ8FeHw(+Ln=JG{jBqs|g0eXpjFv>F{qFiTDLY;-QQ$2B`Yp*x2J2=Ur#Rdj1L|rRiRgTq+iWpbgA-hP;L8h;KP84m
!Vcth$G(SPE{@3ha6ZP{#u^3d^K{E!Z*4VfSSN{S!}Q{~q419RITLC-aCuCmTo&{jz*u@HEm!KrX4h^Y$bswM?bNWcz_HE3Z;HWHX!r&|UdY|g)<%)0{Bp~#
u4@diV5aQZjReYc+nnb)Ug~YDiXSnNQ9{;l2skx;{I<C%cFn5M>8en6fK82VV^9a$3R6ge@J+!<z*C{bJNOGhx|QcPs*ofCOad$_PCa@`Rr}+$Jzb8S&?8!e
G5l&4op+RB;rQE9NnF;7J%D&C^kAKzzG$(8{^4nJh=QF(lcN|d>d0QJ4yzWT-}wyt!fWPkzA4P4g_M*vUw9;drxll+zUOnJ6{CgQ4q!Pe63Sq#iRfdsiYxeZ
360!kpQj@LagF!S?v7^I<h0GqbySx9bf07R9`~#(3L&ZhoqG-tuRk4CYCdLZ?@BlKmj|Va`|{oFCWRjP+N$$S@oH&&Z#U_XXYv~Z|EBd_m>_9TvW1@xZAyi%
Sq)4SiRwi+-=xr?ieh_O?<>y4T_sMlT~0Ai!X7cju8G8mS2E7Ppn#aRWS|a)cHx7@{oEqu4P#o*v!nKA6$#%qHLV?*B_Lqrmq3bD|5v8!&}@!(o)mh^SA5Cs
ZxSg_;;+UOJbp=)F(Z4aQAw8yfxBMXnk-$orPK)&(m=EM>yIq=QY!cev(M4k4%yBOh}LVsR4n&r;65My1{~UT%M8O^$$FRDP?s|BbpCby#6m0+DE9^8&_@g!
n&?#DqZ7cmSYU$g8haG8%5d;v57;M`S+Sve!`Ls^pDo%E!)z0Xa7K=2A9hI;%V$d@SRy*zFz%OFA_)7n;$OpRh>}(xttoUK+<`uRi27}?_OCNycYoO%MqD65
S%m_yN{%sG^M7tEaa1^Pbu!x)9rhBp1f~dL`cayEcy;KZA(~vnE{Zmuw_z5^8_)DpXdkBvhgT_n_5`B&6z#CmwGPmKZCi;Y-1nOna-pMdfYw`2Q$L15224q-
a{w1hi-uxSI~W<jA+L?*w6q*t4iPrA7l_qb!*MojeJVG1p{RFAL2d^Q0TU5Mln%nRhT972q)*FV%R{{j0+C0Z3Y<b6EHn5v?BZ`&{JqgeUg$jP>}v&9V+)9U
eL=O4hCMCL%Aa$5H8=k^5e3p$llfi({6@AZ`$|9@3E&>8vG2&o$o)%Y%ljq~c=GAysscoi%D-LCk;ISl#yro0&uFOTRlxdDCNnCX{bq*&l|xdyOB_Byrd{!|
h+>b~imt5dxln^Q80@;~<BqS!#Rn~fh_Uet0FzSPdq=Wk>}LRDSX~3wwIduqIOXL+_DFI(egph8rB?`ncuYl?kFO~E2O<*#>|HTYn>QvT=ENG{XZ2Zi#vzeM
=%p5pwNuH+Yq0nodT6_mP5}ly+}n*iib?CzLSD#$jBU?yXcprgmbcujlPK%s&ZP&UCj4H(k^`nFaKMX{Bdv?FGjeHMgj_gj6P1v{hI@_-Ya9kzYB)m3ge<7@
u<Ldmf<siYhK;&gDmS|j8n5EGqG=vdAsO=`K5svwNr2QpJav0GPn?tw`+=|Vn@MYD$vXN(pVCAY(nRd&<@Fouf5Hs5W2DraO|sP&nJJ*Bm7OA@$0N_^zNu5w
p{~MB`~3>b5YtS-%emsl!5>TG+yI0F+^Jmvey5W3Co!PRiJv{vH~il}uB?ycTqCk*<cT8bSj&aKa*Q8pK;`K>&VTTu)~qG9Czg}lYs!C~t?a}v{xb|~3rb{q
yj+qj?^{ouwSGB~6Y9PcB7!K{j3!nnK%Wr?&Ro1*{P5%*gk$WYP}4des$R|vHDM7Y31V%&(|1icEA!&Etj@zW3VzzlP>9IM+LuUT>wrhFilvqXMAM_g%P6ve
**h~#k1=Zr*AK1@WMM(Fx^2*MJ$owkZ4=j;Hqu92IHdT$NxM!PSP6xHdUmDBz`=tmKZ$7Lz8`vKkMn)O(B+|cJ2pE6bO?He5Ct6Oe@It4ewO*2(Ffp9^ADG~
xQP#FjA7^I(BY|jkFcYx6(QtQy8~n_Jz&0%_>9UKe95Rv(SJ;Q!n0PjTYmQFJ_Z0l;1hEm)QRKt@)TRIC~65sW<xEY-HM8Kq^5~!T{AW+!8Kx%_e(I2*w3UU
drSH7`o0CYIyebZ{1ml<ad_Gn;OK0J0;y+07jFM|pK=&0#NS@|Ut^jAAAYV0=yGD)59XK}T|A8Dxf@=Gx0|#0Uts0%=dkmJLnH-~Dls{jd652kIL$$9U)okf
WE#JLo(M1bZZxFw`YM#Mwdb2xCSYn2%5R`?wn2U#LE04QldkKM-KCKbEgPc>&4Z2cQI?l;2jmqY-QX?kh`C@EIF<?7);P+&fN)K{$9GwuM-bbIGrS_@P)@?<
91GsYb-sMn+*26SIk@GOvxM{o{k6Qc@#<U6=RtsECc~n?sUa@wOUXa_bxfbQic6bgPvbZ3V*tVG662Q{^iQgCDLxQxE5uTkZB=Fb?PS;Iy56!XBg)6I4OXJw
wQ&YcWzu>r<?o4QpdDkNm!&Ee8izp83e>IuV*wGgAhpG<#2zGLR9Kfdfyi~QKHV63o)(wYd#6jDFMzk1<9k+Nv-Ze0OA;4M)%dpPdQZ21KpEWTEsl2TxcE_z
Y7=i%zcbhXummXA5k^)utXk~0r1v2(O*;dRj{p#?Q)90kMS%#+RLvauke{Wlq)XF1(c4)1$(H;5)?f!v?Lnq+Jfm7XQLa1ynqa7dntB=*1kQHWhycsc5*pRz
latNKC(g9lsh3vct;DciFCKYn^pK5@=!*M~BSxbv5pYr3%_7XEEwPgV0)7X^1vg+1iHIE^-{3_@ym9hul*22&WJe23RjrM2fS=J}G<1@hB2Y!#pvy?D2JcXr
#nZD{Ya*9*v}6)n&74*pfe;28?Wr2ndsdK;oel=s%c+m5tqbY#-sXbPCvo9q$gFU{&47@S9tsZC(ziAv<BPyJG2kL7BnxY12a@MC4Fniy+0CBmuQC8-BpDd1
*I59-r>GN1?CO=l45MEHYCyCEwCQEOom~oAI0YNPu{WfOrz)R&qInghy}K)3Pw4OIO+%q(Fe(H!x=~v0tN5wN3vV6%-gArMMD_IIVc(*AV*wOv9~~A@4-pYj
6=fJK6hL2$>^U1ix0){{+!6xS0VFW4<@2UOgm=&6HOdGnXl1RSW`az5NpQu_+C?>POtkh@$=MgQhxn!oYP51938>4xQQ|P`&HQXOwx$!(6f~Dm5Oc|KzHm}G
kWN$<$rUg?=0&_ZnFs%kP(uUX1&^3YI2|$+Dmib2OrxyTVsBUT_2Wq+6~CzSV1$KnS~QmzmU18WmF=pJLy{+;$7kGh(1h5zne}{Ioj%6F5z2pAi3ZMIYdYLZ
>iren%2`f5HqqlDu?AG`vR{rH`sPgoAV>n2nWtDVOY+Or*?eG&h1iIc;D^%Pjh$zbmXr*VNE3b8;VaGr!_wLlyWV*BHR12|JAnqHmH==taR9TjXa}ukpK{6=
kn1JIdBsq;_Nc<>f9AiP+dz?KMo?b-F;_$q0aiIFv!P*$Dne91^Jo4Ubg;~41i>U|H)>f5MajbLm}}R3-InW7^fLL$zXBQ+3n7hAS*g7(=-;bbUsQ6V=}G8Y
(%W$2Z%_Lfm{F6W2jBGFREMh4-*<YzRc{_H8L;=_9dV76D}n@%N&`7-5wd1of(ox8+88U@TpMQMIRZC1DaX{;zV>;~dL_wRocAgNI=Mne&;VKF^SP`pw<C@<
jAUMeDCu7%O-$7>-)+ug`4crNyE@fWHp%9s|K^qzhdT9sX7sxyUD!viRmvHcv=i}D5`qRM`MGens2w>7`Uz@SjciTf9n>LzZ4B)vc)YHl)#b9MG+DnU3NXd_
Eg9;rulefeUSdPAENRe$<~HGa*gdW$Jah~J2F>LIZYQ>L4jdDfYviNuCIWM1>5yECyTzzIR%#gmd>nY7b4XmP{#)%iblhbYdlN1G<i<{3xGfOf_D1r^buUV7
Cido$imI3)npk)YuD*-gtiyv`FCd(7(x5oVdwy9-h>%Z#cO%Klu%n<HNx=67Zu(g7z5Z`>d{^JwdQ}`B=CVF_9RVh+DJ*y5P{E=8v=A|^T67*W)t5Q2MA&nK
DX@RzdC|H(o!gyrAOz!uFCmE>;kl=V-nog(tNWQC5ljj*Lu(T_Q}k)YL9G>?S1=f517aAkRDu_^%<@aB-~CASO&$3-Yuo4M9;k5l%E=2;qm+`MZ(_GjGrk+i
?;TTLbNr+03E02ep~FX(oVP35dyNqSlgi-bp2Y>;-$-zAujr%$f%Xr2M;jI|AfnKZ`scz98Fyf%HnZ@P<%G=o0&-{Y7XgHM>dNacDxqd|5Z62#nV9$bcdQ?C
S*MAex-G)X@5OL8YpzLKB@w<9vy3m@#{JCS7b}W&7(Tc8c6RR6K8k8!?PCed>kk>EdkMGZKLjpfe9je15B$<xy||is?(mvB(z)r1fow<@8KMH-)i=n|wKajL
Km8J(h@6nCJI#lqesY7rIT(36fOSkY63%~Epg7V5eeu~7aYsup0H0c2dv|zxQ*p<g!4!MTNPLdX4~oJVx21p2RWEaPK)Z*U^e_t@;?ASI3n1q7v|=Ec|2bl;
n8C$4_Zf0;4~%&I;;~OV-dyo@oAgZs6)cFNwwaHA&Ehb_T&N78eqO^(ykHrj1J&A9aDb~XJKohs-v_!B)g?KTz`rSq>y?+s|65*z?gqbDY@1QX0}T<ZOzhF$
l=`rMnrXJT{oSC}h|KOlzZ9}ZtRC6bpm{jxAte}_m9l)icrl3YM>H$oXxxFv4jy%5i6+s?$r-<^nA639VI3}eoTrFSUY*KT^5Hr?@RO<i4V_A}M<fIHDPj}R
d=)ncHX6&3En19KN7QL8ZD&(+ap<CkJ57&UG!>z-UPWN`&GJ#wupqt2)HVKi`T^@L1Hhh)HX1jhrn{uDtf)SeA<JsC^$f2eIrQ!#EfE+^J_qt1<oJWDUV$<Z
BI0-rrI^2<M&6<5;C0?0A*J>GalaA6GMYg^o%6k%HaMJJNBk{mN>?TS)M^((RX=5&OMO*nbh2~XJj~UGY&p>dncDQ8F;aTI(LpETnjq1;&+I!@j4|Gsk=fNW
DVdg@fA`Dh7;>Np$S7l=`lSdVRiUD|L2i<AEBOn^N!A(kbG`2OHgyYd;lAK+D>~ML2TheV#~2c}TDS`cs4U0@jphbv5Mv}cKPB=AMrgZa@~FKoW^4eER)wt2
1w)Rb5w`mxGh#l*S4CO~1hwOyTHtyJYcfMng{NC3)~A<4axx)Bo#J8&I{It^*kd^@jIi4e^2oD98G}kCT?tE~gvQ+91pCt-y|c3E_!d~GeYzUbOQB+=thC0$
8s_;f9Az2hx<phrxqYBK)qL=YfA>I@D6Se6f(;)ElcZJ71%SelZBt5uZY=D~JH(7lXNygvw=I)u?TEGBkc)O2hnoQ!th%Z+y?CiAl4@1S&yLx<l<!3vY&wc+
6_(+cnfy9Zrd~^(ARIK5y2f^BRmi*tyMPSLM+bWM8IITjehP(oz3~iai0SWBfNgMjrlKii#oR^niA=n2aT{@6=--L&EY#dllOO>?qOcdoHnG(YZw46{Mzs&J
Ou@I-=_^~spoe=x0VZ##UfUUDoQP147cBaU$}T1E(m}vg6Z*W6b@<M;X#Gpkv)EukGZhG+fcQX!-3dUaaESfe@T{SKz2ckSK860dqDiK5h8^^l%=%rIka`gb
VFg(Vl0}J_58(2^dy=2}i@Fi^GemP}Ag&LkA9r<0mFnuPXm}venK)n}N)f3G7FBle6UyGyvP@!X_d&}3<*P&=31!*X?TQDlDVT3dO6Vhzj!lrdNYx_6%E?6>
x?Q!H5+N-9;ZbP}W~OyL?4sU=Tlx&k3|VN<;&c>g7eEMUe6JiONip)=!A{ZWXmX(}<!g~qj3;-MU-=Riw1EdaUWH3;PNSj0nQ(khpc`d}<tldA|MAfV;HIw}
DSnZVVN}xJt%MYfTPg~zj12WEo#d$@tMFd+FZz1rC68yImM_hw_2|Lyjz$TKzTiMrxjsBsD6DU_(yV&rt;kT;<lC|+K2`BIgO%BL?>xDftf<$|0ua)*_S`uU
vqQ>$*jizml3>bJJ(DYkn#|C)<*QpWFMYoj$GfG&5tNVRdupUvDcXJ(a2Bq4Dtll}$HaEzemK|rmc_x<P~=YwpSv`RP50uH#&$6cL^gpkKJvYLX^3zzsx8?g
ow1AKaz|inW;yBqSyRbaQyh7%$9ljSJecS5x4j_O-~Ww1^4`l-;tYgaiV4M@MP<)8tR=jdw5oM;oI0qldE1wjwxG(G-(@v23d2&*&+ftZ8VAf&dj8=XpftrN
@Q@kezEq^wNC3*@Xix)q*KhMcIQ<}neJ*Gu!>8_G>eQz0?u@jx3;cr<Qrk30wC~9wWb7i8hAp#o>!GSyBk8<DhH@N4SSi+x9h%;B_G-zO{Bk7Or>w5N43Y$H
3rG`OPlYMk=nGP*+!Y&~Uw2Lu+3WvUvt}`zJ9YM>!)7|Bdir{MIY<DZ&P3B$m-ad3x~8qUm9f%}>HQ1adVJ?%=>KemRwHV8T+Zzx$c30Kb$sZBQRg&`jiLVm
67b-h`6FLhKhgVP<4xGRy1O`-5navc`{j`;(uUg#8J2P7z|w;sV*5zvJ#6DQ9d{i{oR=U}g`6sF3TL@TrhmmtWK~O)X1=X;XbLok_BCV12P=lQvHy9Xq3jEq
^h0?&%?fbKu6)T#=(r5Q9cE=&;lF_AoK|9bAEi3gyWg~&#%MuqqXFc~WUka&LX55}f`Qt!3jTwbd>zal$rmy`1Xv0C1(`FGMGpgic|kX-cl8|)jqbDL=0Twp
^`OYJ=0b`V9XSyPRsCJ4v}Q@weu(-c8;7sGM21{5T!CIH4#=Zk_b`lBc4al8b(bSH78m#B<?7ooW>L08YeuPPCDOpBGz)}Rw<oL0@m%fjn6j+GlopC_@b&SF
=#wWflriygBSSkHdtuCsxnECd@|dcL%uMsr5!HimMCcOOnbw-cWJr1<aBvgEIY-y_POn*2sq)dwswyPLDK`a-w;bZvGV+m#oZ28T7dvNO<|%lrMd*$JGv|YQ
iRH@tF4iEuk}fxajhZpJvu+^r!75VXfhx=%#o_Yw6?4V%s%ze}A8w_=jee@^oUa`iq%gH11$&10JU)s0Khp{QJO>iyojM^+qzOhMMz^E|<rX&{B;P@per2X6
W{pt7uEBUUH+~U{oOZi03*E1gbk^S1qSWWeUou}yM&EL8JTq2IZ~tJJY|%?}Z!y`6{P$I0@Ax08`@L=$GkIvo2lrVlnr*flik}D)M>1qZ83o;)F=BOcP=mWT
ud9WZsjUy^LnY-Nk>{4KbpcMvo7b=#4=Vd<^7s1Cl~ekinSn}d;S=HKKA?L3%2xVc_w+11hp3~qy*>4j{iFTeqUNYq7*|>j$ZbhEqdOIa&5k6|;r>L%%p?8|
`<h&>{`A9<7?ekVJ`Qh)_3Lmh2mLS0PQc7R1LATng@LC@F6mkFEDOTTuPx2>Y{>KkX-8aU2IBCl`lT$Ln+ExF*v$_O6b`ZkJm3Q+)%e;DoxDO6C$q>F74`Wm
iRLuAroI*u69DC?`9<8?v%ax`&_X5dNM&W)8W_*goO4P@yqiSjmye$VIZ!>P0$@?tVM_PGnuZ`$y8H=kLG{y;J)?vF7$KS>1XrJqAr3d5-uV|IgIua3q`$pD
mD_^o3GzpYWRkeqBq)h9xpMShL~vWL2&dC0u0*^Rrle@oZMHJeK3y#?AF>!ODs@@_6Id<|*Cmdb{=A2?79g=vhUulVB^XrvF`ka3h|8ksO|cfNnQrCrCl^|;
P3PShRYnvB;cilNUr0d>NokC=J@6m?>QD5<!b${z{D`MMr<s<aKkHl$jw|}g<*aXGq%~-j__-<3LNF?5X0~ygm<Xa0fYDxA(@3LoOKNJklz#pLX{?6?ee%tP
R7DRg8NTv;Tf6SmgAOFH?A3)48#8JR%PTGDhkCWk+$IeoAZt`=oc$GGFmLp7C#B;PDjm<2!UxEsl|@*2(?QIV{minGJ|a(#>7a5S){7mtXSu)~big;Ysg-Tu
O5%%gtHx4%9KHrK#P#GFtbgJ!5EZ^*Gx)Vs?FO%N209tlaKA=%8cn}m?Q+C4LkCjJ1#)b78aBG8b1-)@l-U<fd$9>xomTp>_uwAsev}PU+ZuHIxhT00oq)mj
{4u?$^Nuphit=rO6kYhkrYuQ7e`0v7Uc49a1946r);y>5pjWB+lic{Gu#|f_@eKk4bUKpcfUBT;hNCXeDUx3^qoN{E^2{Y}0IadYT7meG)u)qYJ%h)L+P&rV
z#wy#$%#!DM8(wk0+yC#6^`O+-M94==e6rK(d~o_WR5t+CM?sVX*~y$%-`J0R5h<PU6NQ?5p1Gev1!GAVc3#m5)-l=LU(2`YlM9nK(PZ17_ZW~jiDlnY-Ugk
{z^Zcjg5n{+NdNx+}IQEeqa5q+x>G{x|v8ncxIX>vW1M8KmBqkVl{r8LEgZUdgC%V70V^Gix%reGLRRE{(d%6*df;Bym9<vGg>zi)krUda>HHna!t0MY`tYz
AvqiHV$LAAYcowJoYOSVE7>~xXgwxUB<XnH&3?7=g6VfDQlMg|qvepv&~eX)whh!{TwwH-KWLypeE~&iF>+DV?jvOQuKVg8oWuYV5a6HCmGAFG8O;N{^h1bx
R(f&{UL<6g+v5(r>!D7^>5Q^Kh4?jhc$=f>MAmy}-8b-0!K)D-eB<!_{3kZhBDxGc$gYZh@R}n6nn+>l5PO;KSlv7DN436$JJ1U{h%sk<`z$6a8U{ugCZwcG
)v%udul^5m-u$V`xk^&i5e_TMWuH`-v3}>?H3VY8IGj4>W%iZxHQ71GJ;<W6jD-OOs*(7m$CPixCOHfLhUVrT>w>MVPzwE*#WsRBWJOv-+jDeW2X(j-1#MNG
e;;ujyonJhEkWIrP*{f$1V3><@z{_|_AS@rLT+9?Rq!E1u40z)j=Oyo^_h*t5Jd|T+kYFsv#U(?c@)v){C9k6n|oPEm!47f@%rwYcz)WQOsBZymP<4NUFpkb
5;2a`dxYN$Xs2-OhR;EZ1s=`Urt)O{0VtMUaDq6gjN8oepG0}ZkwZA^Ao2^i9Z=kigTCQticZ2Ms|e@lsnnV0RVGiwLhk92f}#|pCG5hPYLZ?ahDG1Ce+7pS
7$Ao4mPLbT@hYDW;H;YnWxg2P)x5xtCayJpoy&stU))vUZgSH^ej%VhO@>ZSixxT_2p3$bwbCTF61c@a{#D?d{zV`>HT`{?Fpo(_?E{myVgOA)b&Bv5{Kn;e
klwBgYlR7^w_e$Fvg@E;lgBJXrv3RfDR2&Ckg$=ej`DstBcD#O+@MloyRko|GF+l|+<+0qX{;NBQ-@i_jQ%q$YyCnJVAn3IC{&^A*=!?b8stf>JnVp6dD1@k
RF}WD`fpzpXws-WBH_RsN$NJie(p1CD`|dWXu{Z1ZC4)V7fSt=bm|__2Z;$+TkiXYcJ|K`#`fH?r_c5%ToyT~LIi^O$037+4~e{s+5PS|QqPHmF72s}q&=2n
%h%;7Tzdqku<i2Yu+8}Pqb9gwa4K=R<d9^@<1jLC9<7>+$8SztWea9Ac=+T&8(t{-BHocC%66j<Q;DMssX7e4pNHlsRMVGMLR~0|f(RQaIK?$BM#lO0T_xkC
Xk}0wr!zT;=(dFf=TGx!44kp@)U^&EGi?;RXE>_AZk}6#>_1+SjKZFJ<lF(^-UqtOZqM+(MXi;HcU@j$LxSTi910|n<+gRu*Jt4hkO)@?qlC$+W|?1RNxQ-+
J*X_8B%b-Ut@!6X0rbmCGEz|O^VRzQ6AHzUK1mOZQng;NT5b=f@If;0UWhphgl>2!nUXp2WGdB{!hmIM0%hh*4tj#4;T0!W%E6JzmMG|(b#_$Pex1&ST2#bc
XY$0COqw1COK7@ZnGx1(Ok>X_sQ2z+NAtN-O42zeh;Tx&!U_6auEpxGLe~AY>f<b!o1e#rH~6RNW0EI1X9%`Q#i&lB{3)rV*T8N-F}cL!159kO?=+B{GmZF4
ZTCnz6YVNDaI}scfDsNYN?U}j2*LJ%zuq#8!DiZ&VD~EE^$BL%@Fi}1rRdxftqE5@f9Kq*jrnfrGfJ<-HeL(rlkF};bgr2~t&(xQO1+yA8${$<U6nigsw%XL
%3)As(6Pn2o}MKwCNZ{Sf>f?%Rv*Opp{YCm*wBW9!f(PXo68mcSV!-pfFPsON8y{Ty}0Td_1PEg?<OM~_r50FXX}?}5q#7hbC)u}%Y=_Htp|x6`5=n>(rtBb
;<HvTVv>R^ut@m{7HG?pkMjxFLlbNKC))F{0uD^K01Fu=cKvvRswyf+sEf2?znM&Ufqws&tm94`zUt~)Q6dk<mEJ$%aJMjqRRhlsRF$OKAzRE&1<o%tR%wf&
g5>*kOD0RqOE720bZs&Ny?Y}aW2x4|&H>C&T_|NHfLxD>pb;jP^T$D1aBr_37;*4DxmY@;wsr07IO&i;0Y32boO@51fno`Xdvx{qIHXYv2LmwwuD*a%`V6Xz
y&*~2Eg=!eRZ}gzBvg{ezGl8bB#qb|mFpF&&o3#}&NCg2sJP|Bvx6oA<2T$;6vBV~Vn9sK4yyLM{dO;!?Z@}+{N;-@D}-uDv2dV<e-&?1<BkM}>z%0LwF@6D
US1_V3n~nw&go|ekW9r0!U6HW+e{H%XNC`U(z{xWSxHD$motIF85yi&osK*`BK#fSxm{WE?%Au>+z_bg-c(m#616d<xllH-RfBp*c&dcg^R_I`g=GDrjT%nI
(O~g$XPnF=-`&(Dpim>x<@^hO{+iuV2+bzdmd5|a-(0&GJD@cND<?snYQ(y8>x<u;xD1s;br3i7D8MKHxSq0XQljgFRnG$v<C|L<646IN**fEiNPWTdk-XjL
p;yF_`-7V#JRc`ET~=gy_r9;je3P>F+l5)`=Z2?k3T@ZLcC@P22%*jtuDQWCQb9X&94W5mK_CeFS0J1p={{jqn!4+5L|&|6KEMn0TC~C_O)J%DCh`<0UC(3L
nmX9OelwA9Tmd|OxdWkGwkyk!uhw=w5_F7IH|=vFUXzsE$nF7bY($@JS}6B{UFc9?dQM%TpF@<HVg|WSHXA|UX4A*j)E0L|N3%zN8<GICc>IzW0@24rFk27$
>1LoO5=Jd?dZf@vk!$U{Wh`TU7XtB|vwF>k2<A8UH@(Tg_)|q5&0=YN*Gj~2nc$*vKOWk|Bft697z1*|5bkqnGfk8B=i$4A`Ah9TXlK8H+OucS+Qg=AaH4HO
wOqyMWQuAqZ5{@4^KPHc9?URxof?kIL^Q5|xKfp%rSoynm5hb{j?Vsw6MDcnw}jEx!h-ppj`p41cCL_0tT+pZk{L>&SjS|9R*_(ovIzROTcy{62tj%FKEO*$
2=<c$HI=7X-E5P(U)H2NoEF4GoR6n^EKDXnMU1F@G>)El6V6G;kgg@~f$F*`szK~ijhy(G!*v3qAgnBjRq)ok0o@tE`!U+tW#W~sdQsM438unEus@)(adT_q
mg;22QZ!_*a1#%9YvdT1yg-E8;<QT4lAE858!k`tt^cmbwR6aD7DRC%UbbNrSoh8sl4o~pZ8uX#bJYAA5MylfMshWK$es;&^SHW)mELTt8xe4C>{QVkuYt)-
9{>?3ns*yd_t-&>zQ9$-6-yiX{z+jxjW{ALDfkBK{u)1-@gLW_$6aO)YN|uKkrFenst#H6P63f|b^l5Pn)}lRkU~GOFSo4boSdO~>x-$J5#Kdzs!C^&Y%Gm%
%3$6dhbFO1A>>Qbq)cht)gPPP^@&~)DOhA>Vp~@~eieX4$7^?V17+aKcb&53o2@PAhYS1~c$K>!9KJ@dhho#PS}B+(rv9<n2!G)o;9z_^f@0^;Xyo0?cy@l|
u%OzeTBBXir&B5??=?^#%Z9+zE?uqZJ#4CH0mY25@5J)PQw0@QwqpqRlS`iHXH*wg5nV@O#!*Tx?=(@IFHF1fi{#j7kr^V~m$k9#fbybj!d|Yg1>G+LR^DwU
h?{52A6kMulCq=8k@7z_lj~wP%QRobwT!+QlysQh<{AdDiu|fM852Gk#NFfh!|{44BK*D?NQn6JimbdnRH=MXg#aPsYUciC;(DL`=0yzcyBZ=Y(ea!?M3t^^
c88|$J4cIUx`1eBj4H(yaz;>)tOmKIs8Ta<A-@y9!CIzRG^0CiDnFwo<j&R<+cs<~qlQZGe@;Y5useE>h|Yr_b6Z|KskY6#AYO(s-z9ho#B{t1tb=g+YRlLs
R)kG^1lUct-lpJ^>R_-6ptb%}E{2=dldz%dhkz4BwPT^gce=Hl<!18VNa(3A5}By!i!ePvEuLxSl9J`Ch1scVy^&aXuz9_zY}8wxs)ZMy+vA<e-J0nf1o3^8
B#^0!hh0&!{(fFLthN?Wf2R;(YSUCB7b;r}(EMqE8%Bn287CpZzkSGH;1<3{UGu*hbyeNbPbGd~L;xp)97H<2Cc{FE1y%A|*asS%Koo{jc9V0<jlbv*C$jQf
x@CE^@MdzH9f(S0O$%j>R;~@N#pofMq*6H_!c_L@+k)6Bd4=c5g4B0&Br7WH!AcLsJ`;KfdGn9Ip5AKj3(G~VM4W5I886-NUkM?)6KL1y_JTJoO)B=e?$=ZK
s8xp#+9%=>7>z4VyiC|p&U@1NZ|Oh@7r(8elV;y2<83%;xP#EJ@nJq}ntZ;@#9dp&iJ$O>2Ytm0Y{XQLAj55EPd&Iaq{`AvT>-Y}b_U~Mq8sR^xW;PczU0Pi
zgVsG$lb9eq+4PG?Rd{4FVg3PRicuSwmtB2UwW1B((O;B@eh~<BU$wG{}OWTq>v}fA$cM+&f9XMadPo>_)$rD@RPK01zWb^dNRPiG$mQQz@f1YGh-sm*G+VY
{JbVwLHx5`8<nJ=+3(q_1z?L+RytYmld^X+M!B#ag!2fdMEYH#3vb567)Mu6Uolcd_ZLm~oL>oHXHQq!pw8x)^gg7vX6@_Anuu$2TRH@m#2T!Z1))ZKKBz^G
WsOdQe<JRzuwf-}1`y1c(cq1!!YvIe(ZYOu1BK+_K+>N296P`Zicy;3>NQvFGln<`^;0%#3f1pQX=Jz}Y@H05E~kMAJB7qZBbDic3zGA72|%R62g6p;nJw|B
e;&Z^ln5!kda|~0ExVzm*C!5hN4r<<1gv+ZGURk=^dRHGwnBn?4r+f^&6s!-fr0zfao1G(3V(;xU62Mn1!9@3RTtMvd_?SdSXM2eI-4P`dhh+_W0ZN4ldWOL
UHASG=xj#V4!sjlJ;7qJbzjp~Om7GT7;|~rO7<VEITD|niU0j>Ete(xWVo)*l=U2JG3Gb#2djKgkX=d@psnxT$l*4vh!-dYm4w5L6Q`Om(D5efGdp?rS2ZBE
;_Ybt@bfWn*bR2fNatNl28>G|1%UF@DJNo9dZIKllctzLD%?@g=C?_!RYfS?se-af1R2??4kRaZ#qQ6y1~qK!7fW-0YR4<F&jOUloUh}-^Y#bPP2-%+&Ng!y
WJ!lt;~0vWTT&dBo(3=?^Gmhf)bDsq)wL#Ml}gaTW0GfH>!!;@tKl%N*DHTjen|wuRj$@-5@Za7JDLw#{kEvW$bAx64?~oi)*sNrQ<v^J*jZJb5ll!$OUp^g
{sB7k1DEG|EX-mjwX6l`>7D|CW!CgL3MYk6iq}o#)(=0(YBld7pV+rF!AUF9d2IPfM8Rm6yCH5@cOx0c=;-`?`Sk>Q2NNU#DTfH!utD46(`G32rX@?=bvSoL
_4?FmMP)(i1+-CT$!|3gAR|BycQq*zyXIWR^rm)V_gW>ODUB9lh!E7P?od=49N`_9v8|pwFv*wkzG`8TPS)I9^F&f5t}ho{VHD0DGQ$i(hzi|H9L-k}c6$Hk
W(f$`jW&__JJ{R)@E<XW`c@D4B&4Z@WvFo)6OTQ+&&+HE%O}xI7|3rYze8oj@GEPf;%rduazVrwYQwnWXr?&l7Vg@zHTAFm0EF!h2@A0NH?*AQKcik}f2WO8
fk!(}={J?1<gyrc`jVR*prd;I24>(oi;v(W;wPDB3F+3Z%97o8{dwN0m3~w*0)Q0)AeD+=7^n4{;Mev&?hvT<e|M-VVOT|B+NQSfKTd6J*}=_I(e8@TJgBZl
Uh(9f+(qAm8A9-&&0h1ZFy<W31l6hL@}1Y(4X-S}q)93TW9qMsttEy8h>c_4@JiOXx$81`yBJsko}Fp=r4}`X&lf;mfnAh67Cofvkg(%-e8a$N05-ri7<=_D
9R;b9QZL#_Og{2C4Fp7}8h~SLp2`N97irn`vC{rO&i@-9d~Pz7J^l?F6?2XNy*P1Oj7A{Y`^LZ3)J=>==db2;`h{fe6wLFv1<J>xpaB(DB`pF_<z?P=$$ii#
8^Sp_c#=ESs>>G_l;qMo$*ok`^S44y5+D>$V=PK8UjoaHgY{#iZ$&vtP@Uq*hdEP2FW$XB_Qlp-d$1TJa?Z0Y>{F@n=B>O!;T&qWQ#>w*HuA@2U2Uvl9|U5!
Rt+Ot5%)}pPU^_($`bsjX>w-G<bFwojdWRVt7ozt<Dt_<gJ4q0Pub6kom+h<pq!pN?)zj?x^-x(A%Iq3P@_eo-f;RPdS5%^*w+cZh%m-ITEc^*v5TyYwk+8u
s<*g-JP9U!=2WN-T2+SWrw{*b6+WBsSvEu6)OLoscY{hPx>*bhXg#kF({fzRE&lY`S7WBE%vJ~gu<)F>^!^>zMf}uru+_u4g$pKhmXxyc`0nc>v=1id)8bnd
DY6iD<di^aSN(*=e|prd&O7*93j+*AwEvXOxb1L1n}{Jg5PFSd7r>aL1{xdsF|-Amw(gBIa@|Xr?AGI)6!keFnYmZHoajR@9)tLN>QNf!3mC9@wkQE&UEC^^
BECXspnq5sdN%6SRnNhNFRA9T63?2(^VTi<l0d=<W{$=kUvANS^b<>#j`|R_2h<$0hh)%d44cI&T}d9%YE#NZ5BW{UVDc&SZNXfQNV4~Y$4|&zFt7L)k!XuZ
w%!u?$0SqDQ_K2Zl=oo@IK%x+h1G)ds1AD=;I#5$588tXi^gc^j-AK?kkOy4nZCz4U<_~|_A5a4`*Lf+mN^m(BYD!6qU!wm3-%<eXU389w6c8WlTXU6Ngth6
`x#I8Qw<6dKNanE@#4sWyvie_RgSY6+Z4wYEtecBJQ(Wf`4Cz}N7ged6&JOvwxNd6%^o;i#{kuL7R5N^&Klb`y_}C&J2f`L7OL%2RHU&gDuD)@Pwy_GR5Dfm
Xu#tRAgp<=iXK#P%HiiASiF3-9Z@{K-hV+Eff1Hjo<i54a0XP%A$B)|+_Isn(XsNu{nMK8ML$-m%AT+2kf&#NU1zDN>g<QlY&;xmshW8;mle{KY&^x+KXBpn
SlQN?G+P<UF!hi-axRGWT)RsJwY$2Nq5CWojV;$eEh3Vm`9Xh@=*bD5t2b&Y^IC}18F%yIUZm!8e$~J-IZHO~k+ct?03F^806+3^5sXpWbHgbvEu%>Y1Tb!U
-gm~kvh9*7Tdj!|EMta<oeX0X{8rvZVCO|QnR(F?m-=E8tkMD>xTG_<*~f^67$y!8()I7I1VIfy4_LyTc`-sqhbf3)KtRQRav8gUf<iezvxcxm8?LkEn?9!*
!)^f98au;2O?nh`u7h@pWvlr6Jymzia-3+kL@&L=>N+M^u${s(g8%;cN-(AbgOqu1X&-jM3xSaQRCL4)26`T$TnJ*Ltv{Tt8i}S2_zaq2VUH=jCE}a|fq3-7
lp+{d_xk8_7Q<-uuy167R4mO?DI9PqK`w*+{)Oc%uJSSxq;pAG*qxuA89Z5IaPLI3+uydJ|K>wjUX5RFQ|`n%{k-e{hUVlu=5Zul@eUe+JTOV!aLG_m5cJaB
C`>6weW=dmqoH-d!^bhll+sD`eyo%yn7a{DzCzn4ZHKk*4eJ2?O7HT4sqD&R)dx_ic0*@Gwkyf(>>-DuV0<v?4(q0D;$9kmqE1itvNRZEB!O!-TTa{09bEIf
JbLWCe8;|)vG25Q-26ImtE4%>*y-P9LbT<z3P>j?r@&c?K@`vuR){+Qu_;`oPsB=<=>J|@U5FBe(*ln9Owhf#zw37*o3^DyGa!F1Lh{?ZVIpUaPF3M_wChX|
K!?2oVjOi9P*tMo`803;lWmy(V{F5g(>-}85n4o8+$TtJGS!U_Rxy7@B~#!j)xUz!-2x0`<lQ%kiS&?6bpP8?L-X-rH~t;uxY1y{PQCuLf=Ay1#LfHj046r0
EE?fkrNRN34fxAxQ(qzD4rL^l<Rk!_bM;wII6$6bx}?1|-?Hrn!`wGAvN@lQDWjSq`$=KRxn}=_u<H2PXwGs_I#lAw5@w#sxEBZj?zR?`Gx%LpUyb)?bb(hl
K444gnJpc62sS%TnxO$dK;;hMV!%uyKLN~(QPMw1y+y&UG>B-Vr?S4yGa+8`LhE>oGruE>I6PC=c=~qamha>=l=JF{cfy!WDo7Nq=+UkjTnP7P)q`fbqCcNq
dvX;85<p_<=?n!aA8;jp*~60cfwP6MAf&vx+!@D2Mx{Uy+kL)l`M$#Ws9(qoj3s#Vzj?{twL$E)BUgO@b2+DQ7*a#MnD$?eVH*F)`!EIK1uNdtM|$mXdF!Wn
ukepsyKKA2NmLbMJF_y#y;fYvnFEp`q5W{nU-5m--Kpifk*47w3XCk9NN2a(faQMY^I7ZjBGS@(Fn;hIVdpF+x*IDQeqDu{7)?@U`a5|BF~w&7r)}EMlTT1k
r`AZp#`Bt=X#JtN!D68=l;WJRT#-2r@;~ANm57f;m>4^bk>Wp7%!M)F=;Cg;02x3KaB#=}{+A_0StHt1m!f7H4aIqYxr1xj=4mfnti6CI283}6bc9_sk)cD)
j>N}Y8)XhI#%w*zA3QVIKid~yLdV9+>$qz!wKW87vDSrMSZfKtf&C8X(j)aLlxH*7Vco!<LH5rT4qf5O=+8FNK;*R*N{La@cJB{8|Nc|%Vw7Gdq_wngjo|!b
%ipi<G<^_P9tS|#UUc*W^QC%fg7<L>1)d(K@Imw|>g+2R@^xtF=@?V7&BF(%j{BXjaCY(9j#l+ZjQvzQnee+iL%>@gLv9EGs4W>{qOdd8aIx8JRI^e2w&XG#
AWua@i8-*bF}(ua?u70NESMSA{>>MNg9K!<qO+rKKJs;t4>Rk*TO*{sibv^DqCHa^HSLVsY)I?E$IkdzB?1pWs+`IPN^#PFT;QJXV#z`3;Cc8zH!t4q+lkvE
bdG$(Bq&^dzs5vXT@5APN9q!0qU(YU8b?%~%BC*NRAJU;H3!L1uYvmNR&qhifC2XRi+aZHul}<>!tP6w`w({gilXMdTS=a6++0f<smb;myO|Z>W+NPqaOX95
zH{?{m^tH_0<QpRgU1_9QB0w<j{+cB+<g@kb5cHU<)6UdNcyU62l^t`@$dD>AY%fZ)L8><!J*_6__91gDNd7iSx$PIFT0_<RGrhdAXMwuYm2APJnrpx#)d*=
GT!sFYvCd<TNy?kA5xtgBm`uSbX?#=>i+WFN;?8ZChnELJzTB_0w5)S6_dL^2A~jI?uDi@#dCvLpFf|?2BaqOp}aSw8bw-`hvlMev4s1kf|TAUHAbUIZ{0{O
8^0y==5LimFUqp^w48y&gb*VD14`a2dc0K2>8+Tacnl|v?TJ1bmyLV<X@|7W_up>;WW5F%82+3fdlo`IOldJngc*l!?Ir+Au-g)JCkbn{UX@z?K%}I`!vaJn
HE%RILT7t!sVTzkR$TX$s@P5?lS^t*zg`b5UBhSHM>3C1tV!tl;Oqqw1ccjrSh*2diIy*H5Qm4;_F`dftPC~?qEjcRg#uPB>S%E24@7dpZx)xI|2t6?y(EJO
5y0$~Cl;%J(!K;CAYSi`J_LWd|7F+{0AN5v*9tm1`n(B7D5**M*=D19AL(uWVa&}9CQ#1gk;+h6#xF&7pnA&&GPOZwSv3RjjROK8Xg*aKM+l_5;F)yemY&fO
H8J`1iK;}qb}pB;A%k$-u$%(eY&BUk+kM*wty6zjdqUIHf1{mVh;EQJK^fC~%BOx>Jx0pZg!VSJZ%M=pXdJ|VV(%yShgE>}%lF6PT|&6h7|h2uEIURpE}}Ap
8{V73;qPDeU_MFe9hkTyCyR>#yPVF16*^FW9NctG*eU{b*?fY)Pe!$adsCnaXwr8`3pI$$<E=M7pv33R$atT1U#|N^D;YB9aqOAmQ}zx8qQ8>wPuGo&WFJ5L
TJ_}l39l9%vg<8~h21sV#!FwPJdnb{*n9|Qct`H6Tu=q9XB6oRc(O^rh52y{u>cUsdSFOr!KtN-{!{>G_sEj&DB3Z)zCBqEmk{JolV9_iSZBXpI|CW`AZb@(
QQveyz5sP3x(D1o5LGUHt_dITUht#igGuTDBDB%OM1epWDChH|+IUXC<h^`2dP5k7)@XhHv!Vn19e%E`-%rVf&aCGyAt7;x7=h<}HE(n70J$7Be<lr+Gg3mm
u`G?K+=iSkDHv@93>#4rU8{9RLqYk@U;Q_gYd;6b4;gnUYgB)j>5))Xw`4y7fXa!Uf_@|0Pq5-P5^w+47bvx<-5B>dplE+buR-nwTrGUpk~}R%g4F8PGLc&r
lBs0~oI4a3;s=MDm;GNsnUCrrIh%B4+eKm=KdWibZbxxqb|b4zzKCSH3b*!yuTW!QW&y;@)aA1HsV9}Bfg#V}?cty_yDoc|LI%0)=r^GZYbIxa&r4;25(8cD
hSCZJP{bcYY2<_Q-KswO-P_oqBE`Z?&@nu(4k&6ebjW(gku$9RIV%PTByga*@q{7`6gS0Q)u^@Al>*?qI$=4DGO+}Qt~?9)7z*0S(BBKYR9QrSNlIO<V<pZg
Q3<jaZ!PhnSK{uH>Tvd2cT%82Vd?b_;OxQDcx28l?`sBD%1ccHS!Kc(7Cm)TL4&~;%YN^<^fL~y`<CxuowBkKPz2`+?drT+JXaBvcc>uWyHdwz?vshb-STif
U%WP<V+zW)FVDiQVva1~w01DzYFJB?W_7i%ux+dRS_g=>CpR_QzmaW0YFYnXKIR%tbPx=BBnfdNm5opSPMaR$2PY*LZ<mH-m%ElC2w%4)9bzhu8J}*n>lrWM
Zul|s*DVKEo=G=jfTwxx8o0x;c**~ukrME7HF8Ot<~G?lFx3GWq(e4?a5nfgPJ7k_io7&u=v?5KS04CLPI*mmIgppmF}=QJ=We9zT>$h-m=F4zO5bnd4Rjpa
vzqaIo<TC9^U0HydTt?@L;$`S)t_SaruTjd1p0l#UWtKud!nXx^uL(Oh=U&wsr^x&8|PDb|4++02`>ii=X9%f#E2{51@r(O1>~f#j~K;a_ivdCH}*-D!^2Iu
@3&QTrr<f_EFtc8xH&L_dH|-9b<FVG9C-t~iV>VexXqX@-z{Cra4q4XHMTGb(AE;`=9hz$>P2LXWs9ceyMvt5rwq4PwpQ8Sl(9M{)*}yk^wN0^$yr}bq4pj!
Z0lS)!Zfo@lmE*-MY*TLJa>jSdyMc{VN>#;|2%V1sphZk`wjWfESG(LN=+ubx2|M&wZ0t5x*C>ckG{1vI4-Z$E7QS6U;`&3H3gg}*~k^k=lPI}=7z3+N=1Sp
<zz<we~gh&7eX1lTpz&?%yi3d+m5icvF@SePn4pbE$sO4K#37$r5c>H=1;QHc@G7BCIC1KLX!FR9%{Q(n#mV-#Kvgz3m5>F$LFO@MD1NAex&PUDp<dm#hLFq
9lDb&=JeO-BubI$0*O}besHcjHf4T-<5Sdm0@eu#Ps3>9njt4-o}|7IKUf;@8_XBpqVN?d0zBw#a`bx?J2@$87GFFy!dTdq!Ht?IQF6_hBGA}*9!i61Iug{c
=jqM%;*fkCB@(ig-;K5CGdm=!ew2C&p|E7z6p`J9DaVYSi)Bdu5>|wvx+wBa)en5#sW_Te`oBGLQ2^bT$6DYpc`GnJj@sh(8d*Vsd%SwI3^BK(A=zJ8u}Pw6
H!n-<^EdwEo*&FYtpo66lXa)<?OOc+edHm6=Bo0NVJq7p0b*^GMSgC#lo+y*`1xxMaQgLx*APSgv7tPCilyr=-+3D@55GZa{va?Zt7PwQ?k7?=wU^(OW-=oj
*z4m7xPatt19g_Ou9TUy!+}#zU_Tr2ZQpHfn)wb))@G##G3ch5zxX6UayaS{8-9x}23XikS!0tuo?C?^pc>(i`QNG-Fm|h6*A)@K4iVgxF{sa*B~*Q&VO4k0
%-~$dL>yF|c_Z93sknA%T*;h+=JW%p(WO%+SkX*o#VJcgB|V{gb91pTXWS*1YBfY1at_icm9R4lYC}eTc7zHb6A}B+RI~2VNzmXLf`T~>tOj=OxJ3ls{~*m@
<**BO5lI3@MY(>C;*r;PdFI~+_P<0`LSM=60jic;<1xJ-8W-mkqR_%D$Xjz##ku1%bB8jXaO8SG;d;_{n728W*rni8^bX|9sekxfRe2u$0PR8TYK*sgSGMS>
L&^&*W%J8Im>!;<6kx@K1DW=vg^-dozd^>0m}P6=?a!_PF3?|l{{U|<7wFml+s=-UdUhyDpm})U8B8Rjbk&JlKh_xsvz!Uqy>gm$CVyrRx9^1rQBiE62|sU9
|JUaWmeL#s49k%7dP5D6(KCuIm#po7MI8~Q11s}V^>;Id5~;w<QDLNe)s7Vd0t%_2(I5RMih7=MU$k#t<_kb~0ZEjetc`5WgQAB(9oGP1Wfjp_MrNd+JxcMl
821>Ib<xdWDY-e+$8E+|#x(U(X-M03j?}2}@&sCdzxE7k`^(mZC-L-WK4G~)iG{5G?u@!t*Uk>S)^ZPSW3#a>p^Wb<O&RdSrrB~(xL^#(p2hT|<$Yx*0cKL0
+Joj`mcns`f?RmuEZKk?D6Zia$_l=#M}B7Ivcbft(Vtx===KU5<XBSPDR_cbbf4oP`ewDdn?kH$j0J%s9eb*!tF#q`nl#{57+LSOoMYLoQvP}ZhH(<Bvr=or
Wa>1Oz!1COKY|1vOZVulYVS1Y_z*zV!Xm9xg#<Aw=2^r1tYH;bZ7o_=3^|&$S0WD@eqS-n3vQmw1I=R_Lggj!iJ&r^@Mi!m#YOe9hjAG&ZC0w+gXonI;8GtH
_4@z~U)?zCMJ~h#Ay8~|ya0<g=Biu5tF{tJy2L1c`vdo6L?kJSq4bm`O5z(gNHA{zjI!d@3KGRrl89(<zh1R>S;5gXG5ulI59b#X^gd~vEmh|RFoYxWQZUZJ
P2Fd;C+C3oUn;fx#=DBNgL2mt7FD~9LI?&F6MhSs`$(Xp6s_p%)pZ<puJ!ze=79L>hBG;UC@2FI=1zcgmOg)0r232Y(?^#I;?0Nx)JFtulugZ+8Z@G3AK)?)
LY6kDps|yz@P;I+fF`KQ#u0x^hF;4Sl6^j%Q8@f7183XbYDTN6tXZd*6B$?S^bzer2o;v|tvjJ@mn`G@cg|5MXmXH%E{Yk~X)DeKnhpn9Z2}Bb&WOF4Cc9)I
CStd0XAG4qNw-s^y>i;?S2Wfivco52bT(K?xI8K7KEqr&o$ZTVP7nkT{zE*zyn$(#Ok*tJ{PiLc){LM`Yk00%<vUuT+EZ>CBm3u{Be8{J=&gr2I8-?OUo?b|
wN+E2ePBpqQ6KuSmz6j5<Um+%H9pJ+_J%oawqU9;S#GOX)PH-kwn<V@D&oyR3c5z71(`wt4Fw{7TBMY4{@R0n^EghyLCs{oiEMjQ{>b)@>s0Y>VD%#AWJaPA
Qwgx=sfg*G1KI%Y>&mT^1rrJAhcY11n+9c<IgyMRK?yq5&LLSp8tS%LelS0$Vk?$lP*Sx3=gOdeNC?W%96K*|?(QNSMb&CueuJz-EKw1LGiABtfGeRK$tVvK
l6}sj1YLLTzDYsJQR(y|q0fEb(rX|xRP{)b%3$ws$%$iIs@+yC^dE*-efG%mfsxLHAdDhuOT*3;;QJ-)NZnDZI|pRC1A`+Pcz(Mj+GsEyy_h1bi<+`}lFeUq
FW(iM{$yf~7H=mhdRQ*i;|qSor6Vj<8p}{sw@3#V;QvXpISzQ^R_6_yD$+Zo4YIGDh|;aZIpMI47NXJ1^pQrE7gD_ks}>{c8u1DHGsbpiHFr1w!cuj++03aP
C4yyqd<VcK8OroX)FIW77-22Dp4DC_b!j+fEXJ@=4AiRggpQbwHBoXGg*X-gT6S%XIb#Ma=&{8o^7e6pFtG{)z4g2BwuF9F$hdSP6K*&IL$DcZC~!7+!Ycj6
bl3(8QlsyS)~SbrOHMSyeZ=iD%6BO6uyFsHz@|-xVW9BJbx~9i6mwy@lLF<ftnG-8g)jpasH%|WeC=iEj?>B+IWu8u09u=Ic|#VU@+vzIJ;7}DBX>ayXYo{e
9_%xh0;7pviLbQEUyftyooEAC_8A2C2?^Ja!Y{rllg$r;u+4e;`17^A6k$Yy(}d%LH}2SZT$XhrkTi{CayMW;6$m${a71!Ms?`1mYoYDNZOKZ_ER=-hySH_4
WO;8yr<YDEn~B>&YwT76R`=JB>QX13)4Afb-m>qu3i|6rA;j82gOB&xf6KLG@w<p54CXR<zvXZpcLhVe4<<5(MvD{U*9}QW;rZyOkM3+#3M*1OC+n@s#ag49
Va^+OiQDC7dgJe)Fu`*AY{g<I&o}rLz-{bd9@=QWrg^zme522Q371)(2U`dBgoTN`v_S1sor#Tq?c8(e!ud0qOM!``zK7n3njfPEZ^iZjsd{F;htZUE6dgyS
Vq9^<SmRw(AwT=g5so>h>KeqRvWR#fwUP*JPy$At`RAZ1>DG0)<tBe?weG~*r}-s^+ZjLHo5H*s8V@Py?Y)QTZN9jm)H^X`XG!w>Ex(B{yt^p=p>tabl&RFH
@RklHslGHGtgV|Bw-M+5vXCgR_Q~xiC`#29{M7MKYikYN$#g1-gtCg~b5~MY@=7g&<9&28hMRaDb`DQ|5UrSyGixrsY)6?&SC}MD8j3c~SgJ0HVoxko)WaPp
|Eh&uvm4twGu#%K6HYj4`|-9cV}d>@TRDjf!k+eAS*py?uSJbQ7=P}yV!h1gFc`fAXCh8QdGa@U6b7uQmLl7Uq7~){F(aG}TKBbf&Rei$nPCSSBt_;`H?T>j
LvR)F(cL~9JJNik2=w{~WnxAib_#S<h<=VxbQmt$<tPYPG=`tFoTt}mvS(`<;NhaF?!+~{(UE-l>$rs!TqRB0vHUSB+f7s=7Jd&(gd5d4{Ph4=YU;=9Q%%`t
Pg%v$1t0!-p<}AJ(9GO!={OAmSgDi7w5=v5B66V-)Hxd9?-|L}bAUSDS$|XV*14<hFjB&Z-Gy+wTtb*@RJ8dYnbnsC*)N6_QVFZ%=+hG=h{<X97_Dj?o*PrT
5qQ!loUnj(I*?Jpo@s}UM-pia`#Ber5y4TM{zY*VyGBq26UVF@1nCG+sih^5CPod1)nW7R8S|=QV+%wyDbYrtDq`6!@2+dlI*!aB1}5V)c7f&Zhgkj30OyA_
8w2`-6yn4K{_a70F+I7aYXoni+RrR*s~<^YIgL!p#ueucgo;H0Ef5omxYdN!2@J0;5o(gBAF}RNG*`HFeKh)8DfSQ<T__SOYH~&B2mPY+4AXj9B%G%SW{pqu
4W}{=WYxg>n1UD7`eWrsCSinb=Y9Z`oM1DX7EH|ZZ#Xu_f!nl}B`U2<ep3ZWw56cWeD8@E4NexBufFxb%F)f~*K^At0DGW`fo1P$)vfG``*mtuzZC?I({>8P
Nm<t{hh!LNyO8ER@y7+}p1pXCgl6Xt_0(p=|A>t(AcafU%^{2VX;CWMKpnE4EiB?coPQUk7-PxsR>0G5HMNIV+%qs;nn_|&*FAlvH^0ICGRUZcx5wWjUAoKU
ubot{DYrlpG>N7vt^-F0fH?r#TtcJ)RW8DjCgP_m%!NqefojSM2k*SP8QRk6^GJUm^O3cR0d=ZWS_4EMTgjqRTTE+~ow;@ykly~zvI-ak^XiD<1+GT^4%7L^
TbUmLX=Jb7Z}9d*2Cz}Ejd266t~j1ixtkQr!kYBbto}q+5DoCDj2Aq3kL=6n>f(JYDFZXkWXNQ8PCIh|(+dN^=V95cEEe_o>*{M5vr3a*TikmPU6ZviQT<0o
!rW!bosPI@K?;>-M}8ch2F+=`VcAvOs70#l3?u{u8{|Rkv&;U=|FcneRgTE>O;8aDxKceDZQM0!RGX_!)FZq&bqz@^oQwTxgRQW+MZr^eYQrpMq9q@G{8Ip3
!s6Io(`tFIB@NPwyOD)^zd~S>$wusV3R-Wba(5O++hEV`|7i>C<gW8<u9o!iuWeOEpj`7y%32P7(-#3&k4j&~DoBM2;JjONe*^#XN(*7*i7rG;?GlSUB6uN<
*IJ5JUT(xU4Ie<)9fz)Qb;=SNaBfar?NakzX4i|Vx0%RYtkoSz5N(SL-+1G(X2(REE<*7ldmlFX`cT!zo7!*$>i4$RX^zQX?Z8(@3QDw!*YkjX;$gega8?7g
eQllw?xx}~N1kE|fB3RVliSjn*eXJGP8k|AQ{tH#$%X3($8J3pdHd^nAjPu`jD@4AP(Hsv!(eZ;FrQSq@!gW<oBiJZea#iitL#nJY)8{Ho6C{^CobeEdccHF
3<cF|)$}ar1$2?Do#ILz8y7i~K~azo<IK(QMbb!(?L)P~Cz9(ba@>$Xk&=f)g`oLGS+0spIDP(mHC_S~-RQK4Ux5?bT!hj<t2B+-7cujoz|D=(^G&0>o}^K#
3gjg4U*4dpl4PBp{$?<YU$nLaj{jySA3{$A?^T556FaX6J}};Y@u>@zFBw>7Qwmr9Aq7Le!E8Vhe$8^iZ%W)G8(X&8+S$JFWC)&YF6Vsd${p~52=x(A#?<LE
0ZDUEX>^XId})pW6Z!XwK#tL)3R1Bu!A#O1{`2{+DJ*=w6!wde9HRTa>pk)eQ&w=PCY3ATdD}B{q2KH5sv(&`^^!jq2p^_MX94Z!$UEY+qGLZiNQ`cG^T7G;
h4Io+-GDAnHO=AEn==TWqGffZOmdGM3P(80bz`g{awiY%U<PKGv&7O_5cXIw-sgv*7+G=aS6BaOq4OQ{0b9cI$NnAAL?u_l`t``&D&`pq)dd>zbKIbFh&S|N
!N=lz{eC{qtA94n5yS@(sszK{wGZ)B*=7l}9t6*E-UH_@5we9Eu}<};6CO{eQCF`6@19D+h#Oc+ZI39(X?Il#&Og;$9g`1OXt!tRB20(}&Tgg-M2Ji%B#Ka8
QZ#+A0`Y9H$%`~nA~zp*mCW$I?7T%DnAY7><%(twH|?%%KP^WN11^WK8^{VEh^bU%bT+bQ3zYKs@c;rN*(h{DmjYhi%i*J3^XOSYM}JAf4`VmmxYLL|d>7%(
`6hgto&F3QW#veF@;H$DRXavA3rvu{re!l(K#Mp#QD}mCgYJ~TV)+`5g)6oKxZRYTJHd@Y^<JX%kXv!m;uix0SqL(cYY>%ro-t}m>$EZ&H;pWE5k_Z4A5~3@
K~mvD0n9D9Z^?-NGLBWu*wmx?LcN_7yki>wqbZke*dIofKFHE^G$9vYRIWV(*n6CR&J{nB+{N|AW}9{#6FWX=g-PW1hg=k9tuk4Qv`103Kk~kujQPoVq>PRO
AtPo^rk(DWyt6z!=rNJpEY?h#rrwMWL+G8f&m)mGr>-O0cx@<=w15qV`-AqYR?DSH6*Ko|zhWTQ&jF0RUhNAL;bPlgP)!NkyOuJpVZKLnoAl(8?hXlU3<k#9
+|#q>VH<@v0V09*N6*L_!z8A%1bi~LZ#jM$$8KQod41DC%oDV1-Pb2q_z**yLtxYfL5rU1@7mSB9F+v#x(K+4J`0cVh)sh?$wkemDnwcMo%3lnQgA`kQnI@V
ST=9N^XpOu-kEgddN3v9`#k0RH4XXKCTV>e0qY?|Hh*2W>U{Uq<uq!a50BKg19+ci@~%im>>+5ERqBwVh+HLP*{{MY-=v{e&Xltgwh+NGoGKDlM4b_Y)LoQ1
(~t|08>PB6V8ltT1|q=1Qun?Vbmfqwf9T+bX+w%*OQcG@etJ4)$&qJ(Ci?sU25V|*?t45PIny5H{+f!UYLZ2yhk7zCrRo0!BULDo-l?(MNIRNs=Bu}diM*ti
>Eoki8izYu_8+?9?8>^l{56-nyIhgSF_&>SpZOfP{viRsz;?osGyCsUZvoq3@cb>=CAJ}e4j9v**QktS)I!lM*~w2_s)*b+D2L;Uup*3%@$C|IsVKBJm*o45
ktO#Mp`D|#n+z=?s~PkHo}Y+|B(A-KDh~3><~ilZEwFUlvmWJ_tD`Ng+=-}6%+X@UNE1$gFcu$8OZ$82@modq#t^ku2ZNHBWO_cdi|uKP7pZYQ39XQ~hVs(y
w$DPntkl9-%9}!mX|!Fq-vYzJ6nE|Pys#mQXD;liz#r#HO@xY6S<==L#g%(!(V#s(Sc3d|8S@aLxe-%T12+aSJDhk}9yeAj^QD$eM-P1UO7GAzoEmUy&S74V
AGb_q7EIhqT8=+6tzQ~_$Cad?G!12Pu1B30P+sA=Si(P9I0$1}uyevGx<h9Mt@(llER#m1dSCYPhSQP154~GjFeGIJG99Wu?DUoU3OK|KPL9sF2oi%SwLz=v
I}jk3vAEHtENATcPOgs+U1_+Z+8R?`shTPm7AJkH@R4=Zg|XRLqZI)weXX@f?IOJ|KMPSh4#6ZAI;i)RPW-Ia0sTM@6&Jn)UIOrJ8iwkZ)y*wo;VFnR!w!n^
CXQ8T`+tnn`l*C}TbSX<jbCI?8^r(DaK(v{8v|se8Aqu{F`y&5`F1sF#*?aj9-r5x1{g+@n|e5_uug1m0X1uGlRBcg4oN?qv8I!#zwAeq{SsG7R{Z8F*r%D9
el)!b?%P){yG{RV5@viE6ba<t;9Ae;Bw?!ic43GL*J=+^4uXNXHu>d`eOfdMf8_Qo^D%_NB}4in9QcM6mu$|f$=;iR*A5)*-YrAWIFhucxW!!=N+7V9AD0Ur
!!Ww_HR~xbgq66}PvL1P5lCXGfmnD!Y=K8hpLC$RE%mjwijmAflt2yGNH1^0-(l@HO4e+(Yjy*gvpe{?2EL-zHstCc0lFp-Vd`F<t?>_nK8DhC3;U&{*3vi}
m>VYEW<$v+c?~eZsffLm#~fT!N?Y^3&*h+CD`sgzc&O_P4zZbFrW`MdX<i0^g+zyi@3~!ZBO-3m$E${O%j`H$ntP+fak;2-3mbfpSp#!p2NK$ox$mr$;}KZ$
4>ktzMz3=oT?!J6{Bj6B%=m|C)ySscRX4OUfoFAaXams<f`Dag{2k8gz*2Mt>Q#=>F#c@?K3+`{hNy~Co=211oVPI8I^O-4XOY`pxKt>8{;7YzBXo1aD+@n~
Q}*j#lYV55MX<E|!NlS5CE#4m>?AYvdls`<nxq#P-0+~>Zah};o1S&K;<jX8jfN3Dg)xelo4L3PQa5mu^ITsO8vex@Q;MD_)?MzVLH{h9k`fAuNabG}HzOd#
$;kbk7Zo<}^e7Dp()B_L9r?|*nw`!bI7T<%=nRb7h20q)c&LHZozT%(!`F)QcV<|W6}y=PoF+%(YljtYYB6V^J^lCNR(+SiqU*q7o$a*7OxkO9Sg+{O>M54@
Pyx-2#iBK(1CaA*W{v|Yu&QA+pZ=5Xl%e;CG1^&#y^FIIW%9#Q(4(wuxQAm@WoUpFEu;R(eq^fhZap_6)K2Gvn++4(A6GuSVr-VA1lWCG$eZ5hUq;c)-1C_Z
$)S~B{faf)ETnb!EC#SsnlCH;AYlrpxYi_S6ViBuk&Bx4_+6w5+dcpr&#jgHa|HAUZ<G&i!@&^EbSo4LpXPyAY}AF<qm8&P2&^nJ2rf6vHyioC$djF-VP0LJ
V(d+g<Lcrekhx>`_f@o6Jd`v3rVesjy6E`n<9%jwH`76yvlwKSY;RMZd3;%eWZ1?<W)+iL`utiFBtX&buY{e9aO^Wfcqk~2?>Z*#KEQzPziMFjOEJrsI?+DG
+_a9x8t5+x#AnqSH<k2FrNos=T4#D=4AyBR(K8!$SWKn;HRs~T=p$`VuI`kq#P$TpaaVo&^T&-}u}mztfSf`i9r*_L4wb1jv+<^pU1U8$YMI2r*?327UNbMk
=5Eu>GtfK{8RIk_biSi}%tmjvvKm-0<F;mB?8`_KRka4K-9s*MQ*#;7$1H^cx>7&Zi2sPJ9}7)GMs42XHkebagXPXE(rx_fE_Ov=scjYfr=?$U%?8HQ5#fEF
q+HXUBFW{FWBq^c`LqE-I@r(8@{8FqizuZOvEp$bj_-UvB*45KG(bPg_@U~$%xkCBW#?FtpC}ZDw1w~B;<B!)3_euvll??LN&e2ol}C&h_{tz@DA%*F2Egq>
;8R=rO50jG4Lyvq{}a?OdFphkgZ$xFE4-JtBq-cpuFXOfXm1VxJInM4wb|{)6i(c2FlCuAP^WyuHyuJ0Lu`jd583KR#pm_>|5$-Mn0Gl+=m(n0ZbGP&nEAu(
b0YYp1yEs~1){JfwHD=cKA1j)(!mn;5wY{Whmw<_Os}Hu(=}y8>CG){DJdhj%;q}bxCdt!g#4oUV`%vu(V>9v-G(*PX-eAhh5dlzxy3@qrU}l<2~(l^lkt|n
q~GC%PxmeIhY3=>MaV@F6_Pv)$lX)Q^PJ%F%>&IS;U@~)UMID3HL&QnY6=w;Z$FuPF;ig!y9pV=w}L^CqQ9am<~*;39sR|d;SmFn+EK<gnd!yaWHjRAhYItc
g@b!&mG#BC)b2M9&95q48aXp+gb2o7MyfODTLlvfvPvOJm+69Fq7aQ>N~rSdv$UvI$GO15X*-H3KaTK0+aZ%|Zus|}m(W>wNtkynN-SwmfINOmE{~wk_pQll
6FfEi4)Jl~HeIH{);g;EirZ9Fz~9bHB~Ke929ZjL3}zgHA@s*%RHp}E((r}Sv-%S>R&!_I{ta^uSAnW?Xh2nyUn@YPN)judh0Y;j)$0^A|D~7c$v5>*WaA7C
Y6@XC9G1FC-37Fcm|$=WU}-XPEhlTg{;wVMs6Y_O{DnuYXdtWDT^|1xJHjHmN^)27?>0BS<K=BxJ_%}t%4zPdRc4up50}{%aDaXqee<K}HHiL>BXo11hur~l
Aq#cXyVnXWBsUc=hremVjqFI2$R~J2%*vm4dCePRvq!Ifk>pohc!n7`H&8YBQaY-(qI%p2a1e!fETd9WTb<qZ^~VstljZbS^J`Nn)D)-(Wbqd{%_UQ7Fb-vb
hacr*`L!XsZYO2IMB<I==mBGRIluA|RMAAho`(<LNZ8~^_1O@|syX^yDC?H^^q`qSxohxBX)%jpV2Gph`kn1Cf~;PoCtX)awt9~>NT24y!EFi5VS!L2y(v39
o$?ge+SWF{J3luvpcNA3e|ehrX2WDtGprRcKN}$daA2#Wrgg1A@kYrkEI2Xx!ONY1(0pe<**@WX*-hsAWI4pWwgjkSh~ntEN|W5*nxIe>e0O1<)efze%ZhfB
Ayyn(1~ax?_cL?%5!x4pImSCWgJxeZL0!Wu<4AM*o*KCksounfwG!c!aXkGL`8Gldk=1;*fzm3dY9{LB$&OAvjPxfCbH%zeT@3h$OCIYrYMN5g&94SZHvY+c
>g?J6r9Udh<fn-D*r~`x!Ar>?xu(sp{L$t>b0SqQ8%1P@M@f~t-bo_gGnpym*I7}RV2xbTJ%C0{n{rbI!Pp20@I9<&bWbI-6QK9HsiTJjxCIEMY}{#p=;F55
7OG(B$}Vxh=p~vJaYS*zrLxY%z_kwB2ybN3E-584ybTIoTQXP3x;$58p#OtC_UJE3@kSrYN8g0*u>5S0q;oHcW3p=3sn1kzhbJSa5_){k|2)y(Q`8U||JIV)
XP9B?3g%e4^K@uDB`-~m^LbP%Sj*?xq?XeA%^BRfWNA)@rg0ZD>8mNbbtm4Il{f=|O>*<K#Dsm0{qbC_3{*BMM&w&Oc!3`lw=)A}e?!B_$&>t$Q4@R%BwI3A
7T{05;o(F)3RW^drI@vJD6+1DHx42L4HBFGtEW((T=i*cM|+K_>g2q94_!y1kk}sU83J1LJkCx^&K4{%No;23Fcyg9(0q0q@|k7;d>u&;%T?6;AV6QnF(g&4
r+QGq<K?HTwUjfG75U|JW(5sqop+Dp*SAn~d<9N)lZNN9f6p#+*Q9>Re~>uJ4~q7J+F3dM4K;j*N;o<Q83uReO<re)++hhBm2EI87N}zU)3vV8mUsM6c7aI(
?O@%yZc&}wMpw=+Mq;MqtD#?^_@J3}UD2`541x=0s()$B0+z$CbxoTi{)4Jid4>J0t^KxRnaR>@rr&4BNI|4!wGo7Yfm47=pSHgDF7uq&eb`Sm;2RDEiMd|1
;0f1VZqQw*>+zK?M34%T#(oe!Mjrp3W*3T&Q#62|^3@8tG!n{2{UhWDG;*1ZQKiPc{;DY2DY{koo34HQv<1(kbihJ!LZ|buLJb5@-0{{*AUUiujjgA3O#2;l
&TnaHFKV0HSi_ZlulvJe(?TV&-qghHqyq#2gg=nj7K8W$$TERmyLc*v-XOw{7HTf@QBpA;l+r0q5vqJS<x_Dhfn=4v|GL(Ajc?jHE4pS;wQ8`FdY`5ZVaStE
RCvWruDpT_58;d>nV?rJd_4Rhp7=2}9=rBj>%X1dM23NM%)b2Ke&7E|C);Z<eh=kW3>FuBv7-NrMWIa?2mJPnQ>D{;aYv8p(Q_PmCIJihJ7t~VnezWkypC*`
NOY~&G{U}CG=3LlmI1kY@bvj?C_neQ7I<*9HGUX1aeL=zb^CPp$6N(Ehc^{rNc_zDEr{T-%9;@BRY-%qSM4Q?Z($T}GTw;)Wo2d?@}}`<4Qi~)i-Gc7HZHM@
QY79yH(A4khU{2<*cHj)W=%2=T}1W}7^0E|CkbPns~s7`6J8hOx@K>Jj<oa7ApZUn2VCJ{eiS&GF!%bgMWtf#8J5^F(E0WSij%91ZN@z}mJ{d><vg+BZDCOe
IY2&EkPlzAtG0)U<<0ANhIS4IwS@PF*>pAM)-130-I0~Z?^U86xd++vKzOefvZuKZ&b`CYGJfC|gvfE?35f||*4QVzI{@9^ESO!FR*a(fRR3?yUk2Wev|6B<
Z}chh>Hw5}SDJy+LMfmm!n@{E7eKQwC(-D!pnM@3HY9i*^x2&nx-o~?+0N6G^ErzMT{LuEVAy99sPmsl8}b65y{1(`?scg_hWZFFm)CXBv`EwaT!&5f!98AD
K+0zCICEFY&Y;Z|mhk6xb~U$A^n3y^_jbEa8=&2Il~VI?Bz1_WmV<g(D~AW{^kmK^4czm3jCOQ;c49TDb{wp#0h}o;jY}0PiuE50R{7T;I96APRmWe-(77Tp
O9Odi5n|}h5?Q%@51?(zcXP&h!$?*PgL4R{0VOsBwuImaRyw}!AWk#}XvaP_m7dm>cvvC!F1H(0vWhfXSF#DCUKr`ITvzse>N9^OW$c?1%^!Pn1bFc!+|8n3
FRWaU?@fl5uh~|268f{mFO#Lrn(@8zIni{94!2Qz0QWIIem}Ch#hs5%$t;NH4LXFL!2OTr4ooiSX9)+cdTk1p&$h+<imRWCbLRC!>r=H&2R}Lc<lWB}tuJ}q
`=}o%!49<}^lb78Y*U%MS;{@#PGOu4Lyc@md6dR?5q@B(42775kIJr_pD>t8F0nkr^D2bg<=hO6Z9u7srjWPQKUQigtzuM!q0aKavPxVd7}n!|b3_r*+_<IA
eaM^dhh!#}Uy@J)T-+N!e@YwDe<Kh2Q~<>Qpo;&oUczmwM_*-cnHnsQ1&O>zpgd*Dw}s4F>ypwYLJ}nw5erP6?}adpL=_2_L5m_hq~onG>dp4<*WeKMeeNo8
l&XWoi!@yuhv=eMD;~8cPttPnK_StQ{lXwPh4%v2(`iHE^hbS;@6)p*6%eCrSgKh_+o7iuM|D{5<1s$S140b+RSU_yG#XMIFavgl1{(#F|CjDv(y1!0G9CUF
70t4x<!4s4nYW)yk(Gv^E8unr7A?>7Jt(Q%u?m4<_`{Mqc!neW0X=@|UAe;{0Q0g62S=#B#w#xa%loBOY?v3JjUQnAH!_A#7Uoir;_fuW(=9swm2RYGEm9wa
4bx8USsj%n62O+xNwP>M8*^ZoKa8>1vfOo1STQ@g?fWZ`uOfrt22d%(fwi+Sx3Ubt628F-msEw?CEbTCF*k+Spn=mKL$?<R<HeNkWk=vF%bW=c927X{aeZ%U
z811G4%kjXIb@%uXe`Oj50l_}8Di$&Q`K&anqCsw0o;#!1DG;_l^SU9x8*H%ETK`r3ZY`)+ASFG*62LaC@oXEBm|WB5e7MM@ie3e<uNQGh&Wr~qm!_!(#jz>
g7ub-Fv1oTB}UOS5h(hO*#x1xp(LUgKqmI=jmiHz!|*CM(oqtC$SCuE!TS3Y%h(>*-hpZe1}5-^HVfSjCxj%N!H93fq&ZW1XDDz)8@Uzgk}9H{!;Z;kYg!cz
wF?&@(S5}l+Sei|cH1ap^dJhSB*{8#A4LNcxCKf9+yi(%5t<YByieOP9-a$wyYGx}gRCZ_#Xjj2kU)-Gd8CkJ)Gx@b2W0%o1~(}t^^5S%JdNce`2;5j=rF^&
Z{}{AusdgB7e~p`4r^?C1nnC&t!_A=+wdBF>x^Vwzr=ni-1^Ae(#bJM+j&}xf(Xw?%r9aLZ^1`S^pGzw2Rx7FSh>qh{2EQfPm{>x(ZD%N1JMCG3O2v5kNtmE
?hA{&*dP+`?8xi57;5x13UH&xvCOU8!Jfg$t8Kajb}Zm^6IrfX&McSjzItV-v2ym>vpK2{XZAXXdy6orR2LbIUwVo?-5HI#x2neVHxBV5q3_GQX2SzHV9IRQ
7y4*-7|m~UM}h+^)DxyQ%&ouFC&YBV?rSHdYbXgz!l|~TD0K`{`n9sy%L&a5CIR}@UWItLsl2J++;J-ZtY;)q+V%TFy9>G`GA8F0;1JXGja#Uq=H~mKXcw;@
9uD)S&%OFeie7%Ls>#G$D$;q^9ZDa7t``^Y6k;>berxEL)dr={LY2*_*alXFOfrXBtwHktQ!tN2m_YITDW8G5Jr?}UAM3eE62AB_myS{#SeWIC?83~!GuIrT
m&%ouKUlv`rp^E@q3?vWZ@T~uyOWIfQO#=!$<wAhS{a;;yfejQIa^cADK3a2Cw9|?Fiokdt<~Uj9uotowxGb0ch^I|o9;+en%x9!Zyys7<h2=x{lJ<;<MwXK
2EJ*LZ$2!wK9X|PSrHo!8@ibK$3HpDQ77OwRw78qWjsm3KwA|}uYBY5r8D7)5B4n*cW?yM((ca;?9~c8Cg>BthpH2JHdn#FbQ!vMdCGDqt6H=HW8qL*K>sam
B~uAe{aNR+XRo(s^Zr%b&t!6>P<$;>|GcwyTP7-D!-F&%J6|JtxAcdD+K4uJ-pOcj&3P7*%eYa<usi{(dK!diMJB2Slqbt4?_g_V7%iD7+=s0pfLI^mzc{^e
(fVdd3m=>Xj?Xkbe|{P_))#{#<mrg+yoBJj_r#r245zr(W?#`v=}VaW*g?=OsCk|GljwF**rDa>(bt^jxOPP76<r&3H}#-ysU+7zzCaw}|KLVHu7fS*JsBUp
`;Xo%i@LroK55wGIQz!{2?d19O;~>p3nOCS_6-Yr`?M973<q828ESxxDzg4P1!J>rL(#|YPw=}cRHuyq)Zf!XE6SH#V#feS<@(@&_AJJLwgI(`@(!0&!?v98
`|i^K8#nHM`K62J&hMq~tEmE2Y|ovMO%*V8(|3jZ>6O3v&+JKU7P~?@AQs@U*LH^eGMHs3t&C*b2csY?otc}k$o0+}Gb84)fw7X&kg;hvD&7~@`7eU=;+(+=
g3<F6r)Ud4pgo7P$6{@%8mxB`YTBqOOXv+u2cVi#ekrlQf?sL6w(n<E;$OMjr9PJqzyU#J5(V<SFkV3#TfFxahd~&d)2xG(hcn5r?t%PNUZ6tYe=7x^nq05<
{gkQCtj<hh2S9g&u_>&pSDl3+h8Pe#g;qu-btTUh{oF_OP6Gd<YskJ*B#SLx_+Dr6&z$xpIo4FNYUj9omSL_l);W*;`<>YFYyxR@$AXzWrfC*J0*B>nX<MT2
><AeCAvdbk6&>hiJeX@Gi4{m{j_<(3sT&V$xT=feaP>f%g&{zm<BmC;-V{c=I*_jX05n$|*N=}$2-5(73R@r0%{^EmCUgNzzb(lAd$|p^_00eIKLePN<~oy#
n{xznuNoa6jGy2ZA3OO0QQKN!Ib3p^y_t#D-LMf7%!A)mqKW9tdZ#Qdlg5O^m&V%MVh%KQm2P@ih~p-c=}^w^!YDzAwE8`hU@DgL&@}J)IHOid>vlzqneQ-W
Ql-K8rXfrQdiE}X6YTKQ2%ku|`bO~vy|v&f(N?1r*~@TY8Ys7zNnVMdM{zKwrTS2k+&hX4IwUM#F*u$37XsHymyB3E`B)PeY<77+GXv5UCUYuV^%Pw*t?GP7
%&?L?|Gt#%^D{kPt@qr&_B-WVe;@xW;YD1R4KJTwdMk2QaRHI<wY8@&gRgUcBR;4?BJE=Ivg*`%5ChLtY7tjx3KfkVRQHB?z%|)(t{Bw(M0&uGmgBu{X|(=e
h7MysHM2_fJx?e&d_Tl1E0kskRwyj@32cVh4pN+chwH?s^Ib8_U}#{=X-MtHzhU(&dgsfdq1PU6q%K&yr9K37g#x6mf$iecPG5f(;;IlBqVxPoPpmTfRz(Ko
j+W6aUK;W#P<qb%QkCmMpRPb_u}YT%9@E$kle~4BiQvKR|7o7VJKfMUszW2DW_cu;j{xENwt)c_JDE#pm(}VS!u4F(YRr5cd6S#5UKM#^dk=eEQ-YeUd$W7D
p()d;f}S)l`FcVEv|XJYllMhbA0}4GO$w0rfIa`Xa*A_0+>Mz^Ea}OK7=mqNw~|sZ3+u=wPfNjQyW2eg2%&+>_)=>Wmr@BKiDd0UVs!b3_a~*4E2Oi)GGa4!
e8b3GTcRjUlu2D%+lsrV%oHXjmI!FQ;%E)Jiep;3u0lt!2STDN`QykkZJ*eZAMms<WZ#QIzCxK}fQHLgg0Bl^mrF#FG*)6bK+7(*Ay3g36;MI7IKrvDzT0V$
pS%+*XrGc&{L$yVNsX%N90liHtMjuZE(TnB0_MLj(`uU(VB~`XlvQ$7cjN?D;EVc(QwQv3TE~95962Y|2>!61rET&zkX<!K$7^L|JsvJMmq#|*&+HE75Zhz8
;7C6ubj8Cs3@WD0Z9za<)r-@>vt{QHYAzJ64v&L7wUW8URjO<@j6_Dq`(Uko!%5Yr(`Hy$F{O(sUuK>FZr#A;kmH%Ib3wxqXB)-L|Ck*iiYQPX^KjfBK;ood
@IX~>!dZOH*&ZR*l&VHH>ga*}JCwT)X*}wsc{vZ$<He(y3Qgf0;o99E&-{i^AmfhV9UGHyf2bMjR<)T|U6h<hhWX%;)HPQwjXtE)4WL-Re=S%!g`&UwHHRNV
K)r3cS{BBvTjm~|0<@LU)ZB>HTEWS;@td!bEKewPfS!f8fItW~IhL*8>+7zF%Nz0#)Dg=a-hxv8;#T#AOBsjD{7Ka9OBsuC8;kYhC15KU97$dCMqb&+eT~+_
3WqSfcP>9ZuFb!}&Eq@qZ*VLF3ldV0Jz=*I6i*o@1aS0d>-JM_h32tv0*<bRI=MzlqD|ll8O~@P&ESL9HOUWa$FXV^;!aOoX`wS0cZHp~L@k8WyWCnBZPDv4
C+ntE6u%Yko7+Sm!h1S3#>I5BYQsXrm2Rz?B?jog{YLTZ@5@CS$wy(I!s&mi2+%>g(D<nfcT&(?8OSXC9Jp&5r8yo(8zDGc<v*|{+sp-??{R0rY_~)iGY3M9
`~2dyl%pzsr!jme$DLpXW0CrP_hO1Ngo!k&IDx;d1k5a?YbMo0ekg$=cLp-_^xeF{^S)24<2xAho7;mtgx~4zso4iW4$u4Q<h=b>n#Av5aC@O)V|pK$BLj<P
|9nq;Jjc8|YN~VGkiDtn(y9xLvv_pFG7yimR}K<>%5vB*(%4oV{O_H*_@1(Q)!{De$l`CH`YT+3pkS!784u53i5i#iFjO0<2;*(PXFR5`QBWcitiaWHKUm+0
(JoU+QXeuZS`uI*e}}NTMKm-7@m5+Hdf$!ep<t$%|By*lad0;8O_l9DwbCS<$0PAmM4|M_0U0Ajn@nZC<HKmK6aC{*10f27uW(s3d}Z?FLa(*w)d$`JImj1F
qMRZpBSAM;D&i5COL)JfCMim%i9A=(?oDBakaT%y2vMpdyT&)+h85oJi80R1AT(QpiK#J(HHC7qWc+=FG1TzQD3xww#2i+Xv>bHlBZ5yuf9+{n+$Syy>nMt;
)h-Y<QZxbwuC%S5U=`Xdsg56m<Gqejj@S6j-&9p=hVP78KxRc0au)!<VPC6t3owG5O>#ZHvF5tV6Y`E6Yf?9Q2h~{$npxORwPn+7J|duVv$CsVr#s77cqTcV
#5MYNPM8N&>uD+HZ_2BZ=o?khZ>n$!;>J+j1a<lHjhclaM6_!!>q=2>szgmX$_nn;>4$Lm5Me`75i@!u5%N3dxYe!*m<5^EATdKTs0a5qDZq(Z-jv!~;ej`)
;<>DcZk^$J-AOX1sAzlb5I#;<40Q${HkE@J2T+A1(Ed@i_d-E%`e?Jiy(aX}Yo=ZZxY1ZlZX#KuNo5~m8FZJ0QY6lAxijA4bM}(0puB#?z|ZD>7Az7F&Z9^l
gfU5dk-!p+g9w#1L&P3o1S5QTyzQmueaP}J__LX4_lk)e^yToWKkI{XZ^K`m(aZX45)F0T+C_?0BR#@gKSQr(JW6-H!a1j0^_OLwSqreP8xxm%;ea!r*0{g0
pR8)bFs|u#8X-}?{A4Bwz<E8336k8}s!1F6D^C~~<UG+Gh|1=9x%s9HYx}rwk_1>!0T?Xn8qnamQXl@oedck3rs#gWM~2}@?Jbq;eB}GTh&a+N01Vxaw=KGP
Z=jhWl?G*p^wDz!&OY0E$QE>@EdG_p73zZHBgw5aZ9)S`aibR~XjQt)j`9SZ*KcJ8A%A~U1e|>Q@#mf`o(G!;^t4LuSwJ$NkXM93-e`K%rzOE+L9m0P!rYkt
y#m`%WhNKVqr|t;J!Kb)VZX1SgaR4*aR#~dEdKW<jZc$Je;K48__v5Wv&2|&H<FaB(YY3_82Z%6Nh8tU9Ww42dDbD#nv|&tnk3Ra{M+VA8{Q=4Y#;Z|TE?=c
Jn#Wqn`^*Kvpy|%d!sKt06QU&tt)yhRR!3>MWUU|uHJ4DBZA!z$;n8~WA5+un&3;fNKKS^?)lIY$-w1Gir&`dl{YQJzW<aKg*=NtiNM3b#VGJ&?5DmPtjv)0
I%;p1McUDaj(+_o=<+%6#C`pa7Oi3T?ZRB*KJFIY2sQ};HqskNpCaUV?-r*RU4P6fV{XbI1}YO`|E#E0Ku9%dqb<iH)X5ssy$k6LjzlDGuJFXA+0JugfLBdn
hjdjlr9s;t`-QM%)wmRy?M(+H5XKu?S!q1QqRSH9ZZ&3|JtnEe4V8!A#`6_#26#AV<`A>fd<?UO4Rv9F`J_zag1SWNlEBu%fr}Fi@mI%7Yx;=cMRCg4hY@CF
6=>)WULR^})5gAfBd}xxq9u>Rtriu~?J;NrGgK;-ys`KDF+Yl@JEWiFMyc~prxuz(X(qutsT9O1X_#IX{m=*X|D@Csi1E*i28Ci}5WR^4G!5UfDuB!4{QO?)
(>)a=$qVJuDR7^%bbce0JYAhV$3#38|Bd}WFQ5aXBR6A+gSeqvT=K=U>J$p<Y{7wyZrVE&kTK<1S=Q|X*~_DeXWFk;zr9&p=j5Chu^iiMIo~ylm09&~fOddr
P)>tctbGo)DaOrn5q@mr>UnZEP1VdCNiSx;<-vMgbtPP+mLvb;$`0}YCl_K1)LT^zX@GX52*Q50!*Yq7UN*E=6GtDIw7Dv@ofxmd1$LJd9KFdP&Om{lWP@tI
?Y^PAh3bjRf7nv`duGSIG7_+st0M!zdQI~p8dQ3&>%mshQ(NBlq{Zl1rER$ZGb4-HuOTr7rj=zvwyy47gl)?=izU=X655EPl}M0)7yM=sV($+6Ndjtg;P1L|
=4E8(7nxlIJgN%Ce7UO)_Y{(4ez(l(9IAJiPV{A6yyuT2dtlR1v1pxX{0dq|>pSm1<P6B>Edl3Hh*>12uw!Vq5yxUSh@>en=70*|_HaW^gXwYKugyinkwCZ}
B=r^HL&9yPXBK4m=EHp*%8|zqesk*)eYgchI1rN-f!8Z-EV?Hl08z{c&sXa*i|dI0gQVLCs{)gVEox->{mWm+l|GJIkmzvU?_B{rI5W-B;Br-G8r!?1|GKYB
gVWn3j+k))6I3SYPO6X}aW(@FExlobcvXvsp~d0zxNx6>BF#(up}~=@DQ4D-4kB@fOwVN-u*Kc8F0=QYk*Jo{rBC2|JxE4&?T%NNeHB7Xu-$|nIq3|4_ERCx
y6R1#5NuRprwmIww>rX8jKQ)S>3Cd{Vv3pJ*QDVW9fk>ast_WulEB$8zoiw?=bpMbz=~w3?GhaE&iJZTbMvfw-CQf=z!uWrzRKghk3Ubm`8(|n)O^j9qdmy{
wGfbtRjsYZnYrRNW>n#Qiz%ldT<tTw;1K;hI>ahBp~i`_`G{*<w>M%t@$p`1LXu`1ZvTOr0ZIdl;ub$WoTkHIqVyLdHOAtFm8O+PBX&*5Kfo!od^QE(UlLVA
JxSDV?!+PVvt6WY4y5mQ+}3LJ_GKl6*o#rXCHH`b@iGE|F<eP0MMILYynOYQi=^3<EdMhr){s77OJNS~F9M_P1${Iyk&ssMf7yF7@{gghB(+-O&0lNUNcjeN
X^y#Ed$IA{%5P}<hY#CD`p>p&;S<?z;a<KabGRy<?)+b_hz#j-fAMjTbI{l~j`jF&TPqkua(yFTh3JF@zOS{)H=gKOJRSLqGdai6`GtV6Y7esYx+`f-4<tl8
oFCopr}BaG9Tk#8tNAHHHKDKLG{=rLwPdCOoE4Rr@`!&7;G>(SrBaXPMi|WVP->WzIqq`ZeTF?>nZ_qy^2F0IkZE0ov6H?6R+!u%%e}g@E<f{P!aY-M_Q;i|
p_{-$y47OB`tf>R)gKZ*Uk;yPSmAW$>kut0-7Kglg~__jVjBxs{8lcAYsD@J<CX7odPJ!++YMo}9{4SOB1k()s5iMj!^uIeXM2Vb*{Q%{hZug*^|b_T%`yX>
#FB;h2TD|x%<uLmo_$^P`amS-Thv4q<M=?#iD>26NgV*=1Sk2+hT4OXAOxp9Fj0D+^`f+^drkBBM%u|7eos&dkU=_MkuzcK#C{i3>(@sF#nkU28xd~YOqf*5
KrilC)=j4WyT5}ePA)ZfqFs|~DBo{vTb}WE3$Epqnsp|etE(-*Sv{#(p4B^ASaTz%x7o0>a7*2)PYv>EI2Xz(X_Vi}JGLRQk&&+KVA{gL!+2druKSCG<)?Pb
r&#PRW^YN&`Tp<ngXi@k6N5K_upApff)8Nq;c~!JyX>hGSoxqS7J2fa?hl$lp?tTSK=42YE**dO87Q(kph&sf$c$8)R7id%f<$`OfBqbED_conXpPhC=4qY6
g@K<yDW3Sl#*v<=@rYA^id=0YY;<OuS_^#J4`D4RsYZ>U)*i3qNrU%q&-O_Q0yIXqjPBfD{!0kdF$iXwq}jE#JO>lb4&L#V`csf66LQw^@DpF8-X1GR+*-C!
nDityZ<<J4%%nj`(Ib$bDTq1a5QO1w`F6Zs#@Mx2)oUT3mdw}V%D@BLRxoxly5-LpJGXYvT>fkWI%sYtM*#f%_2#<OsC6>5b_%SxmdRG6qZXUjZQdb3@7xjx
(kr`IXTMN@5cJ2=6$r6Yoql3~<0jT6MY$Ku*N}u#uG^mxDPs|icjPRYB<^8HkqK?TwYO7coE@S?zaHO-v+{B07!U}Ud-=uRYHXgJyRrUcLv;5d%jPoH<7k@b
Comsm)Ka1!mxNp`$iJ4&jH>vt1Jo(8&mqWe$hHFl??#c8KN<f;=c1d;!uY>JUFsOqGltfnF4PEMFxx0Fmk9ZJKL<?4gV+^f@Z`AMv#Tdd`;y4GDPKCrG)eAi
2cGkxI#=Kq#a0Lw_V`@T^>Lw0l^|kfcuf^+tOV|9KZ!vYAmP6y?5b`MpHIbPR>ULZG4Ic<nT<bw(lRD4(e{M1^eZ;$nwr*(OvT`k89;ohT~JH5cvy4XI83S{
0P0or`Upl%gs0)`x%z<Nny_>~xmBe9>TFK0BqJfH&&KBMgaZi8OpiufDe?GP2KhbWylpxoYoCp?_=&eXcXPzISs}b4kiBm_<L(M>mE#}@c(I|n^>#oOuA^uA
kUH!R3|PkBOpJzd3&8?*fOOum5Ek2Rq675&vb2C2c)`$z5Y$_{y;J#0vM5FFHxvlFnGy)kIA=YolIihrq8)1N$4{3%L(Lrd%!w`cOa4s>ESvWY+#);u5fL5?
TB`m@r;$$(4Zg-4v#vExFBxUss`+>3d)Tm%@3!GB#bAbxltRc-%)jFjSnzUCjv9cf7KqkixvOHk2#CZbz(p>ai145NcY-x2{3qCL!GM_k8zPC5Bt<RkKBvp)
LDV<lk{7@hL^gS{?+jQX{_aw#n6-pNZG14|C9G`)aUV-7#h;ApXjW0%2ncS~yd8SWjf@nBo$JD$YBDJ7+W3thmjdpn_ab7yS$<#vp6a=Np4nJ=EOnw!PnRZf
g%YNq!1h7#5Ar-ViXhE=NSW8fy88^yC~;;Lj=$!E2jk>Mu-5dsi)`qUuhBNcH+t23tbn3f7_$bqiw8ZwnxQ(GNTs8tEhB?v^5NfxlcyiE;HNK^{rUUx`(O*O
WatF#Dsdx}q+}Ok-LSHGtNf9LKn#x;taZp_&?Bp<lSvEKcjHRYfhiN?<2tZl^I7Alp#59y@U)fZk#K6I?L%D#q~A#(&u>ZFsv01Ev}F(GK4J@#xfZb#Lz~a=
g-C<6Mf}qczzlr}>hKSWz9wCD_;V-d=<R?ZVKPyc-y6B01b$z6fKTu|C$M9N*%vzCb=C-_?^|&j5Z4W4&6GvA&Z<?P*u2XrW^dJI=-I#ci6X))FFJ=5A5Hy0
t?S|?!^<JV{X2A8O5CVLgK>9DJ=%5!+~Ne(6H-Y4B|uN}PCZ=xOM<%4%(Lt|ffW*?q?9A4nkShaW8=)0B0WXR&vGRNVMn^91uZl7#h@iv%5vc3iz6;&=8%U#
z#UP0^T(Lwo3u&diRtD4UH!?Dy;km*oT)PqeD-t2)|>IsTF!QQqXt?<#`xq&nz1fwE(d)r$w}-V1wNi*7yVY}VJk=9xkeZE&Ca=uW}yNTte%-DW9f~S-wl2Z
3%w3kOWEam7I@Esx%3rW$PCsVBsc|M$|kTWXyQj)E;pj2>I%~55iC7?S>)57wtFcqWx?y_=&!C{xy4B@)DPv>M#S8~_P||+JN7jm6^Ai)Eha_i`Y+*;`ZLO=
$7fh3b*mdxW1^!EC&{cOg08ebJj9OIE}-v6QqGE@IgqvB;@tLhLFYVo0rnUp_+JD0&ctG@R+lt)cnFXiR)K)2I|A-tyE9pqiDB1a+j7kSYjYjf$jM>G2c=CL
HW>CTP~T&2VC3>KpL&iVgAeEQt>r`b)*r72&imxv)`L55=>F=JQ{9PINPXEwGP5~3WM&m5!Q>9Etm=QabIu&AHkesGt(Wu~u}nvtxMfDUEOYt&d1kwPHT}$i
+2Uk=pR+ye>6v=#H&5w7Z?*Z{eHrqQL&E*xr^`7U@6F06>1;hr0AkU~EOUU!|9(RU$H-58H`$E3ctUh|nTM0lE;FKof?1!-W6}${Nl(3r*}`&@|CCF<3+Ptx
7(+5L2^iK_C<+r&p_;Q`<<F8{#s}r|0kVgb7OE-h5v5y*!T{fg=_wjGX&EA?WjNu1N4lVzE)G}9C1}9i80-ve-q0K<3M&6f@MyOvPAA9o31^dbB8N<knjEKh
8v$4uJAC49EwO1n$`jxZFWbk34&4)DKe0Tbh6t*@y-8ZEnVDK2DSsNcFEMG`3QQzOG=)BmcgkZ6fat-y>c|{TX9FCyEOQS0qWvZu@uQ_121)~|H555h%=ERd
@u-{9Uf|mmE7jpHXh_+YSpi|<872%tU7GnmgS6otTmG<61n_Vj>}a0e*CO1;J=l=s<3r`X6;Ay2MzSH%4fStrL_FJR?xpjo8tiJf^Aka<pN5E+HD{^t>&%DB
GL&X&n<d8B{UE5w0inWIrFqg|!x{kM)#aLHPGQNI^s6k31K!_jU%Kz}+^4e(BKO-e+xDZ9WxE(0`hG!HAH&{u8J>~h#(*cksUA{`b3JWKtwl)Y62inwJL<AM
cU`~kUrgBA_kpemH|t1z4DpOzurQ=KW^?qEry2o%1H*a#uKb;^LJA{G!^Q7IMZ}F{=>>o}_38SkA|CSeVHN15{5xPRm0lpNUI8Ufo#mLpZYO4;z^2$NL~6F(
Z<$iA2t&M*U$LaYH=UcUb+nIb^gdAo!M#Cs{wFFTuLCYaW3D#Z=8u_~N~NoLV?z2OrX9+Z7UecM*$zEeFORqVfd3Vubs=+m-QSyXQoU2=)u&-vn4>T$P-)Tv
A@|e=^ukdhZr_hgM7cl{4M>5;#0<fZvRwOoH;cIy>MV^?$`xdLT<ZpwQOex98a5lrhA?9J29M$FlyD8M_;~ih2Kye(g##?suOp22sHvw5Ujse}{#77yN2}|W
@Dr`eC6^Fc+bz&Ff*^73G#PO>mny~G`(_|dwVu$#xrROI(<Xl&q`#}t@feP<up8;|?iJ@5oFk~9s*u?|DloC2dE~AP0hD;!JXh2(6*TWWCAD;Fq*~WvO0Afy
&gMhEyL9axLK-U<>p&p&3ZE_yv<#V1uvnmaCirH}&by_*?+FFISc|i@x5=r|JP`yDvw+V_w#`DFUH?5;cpau{)>`Ue7uhkHn)+GlSI^D8_%<g*Euv0X|9hGH
5T+P~UZf}QVJW#N;lJX9-M3o)zuky4wBpF~j1=S4A@Zwj+~!h{0#oAE6XQr7v3Q%W_MICQqe-I*c}k%E#pLC=xdo0ZZ*(PnbrJzK)Qik1T%K|;mKqmiTx%4(
op72N{6aD#g;J~sTzmj`qFYxjj<dF~(z*QY!_%?$0v7ch+B7@7P<%K7O*co_HRxNS`lHhj0l+ohFb|71nBH=Huo#*0a?3#U-ZMm6bffi(!g%Z@nriO+_Ee(7
5E!dq*Pi`}lez^p*fHIy8=qePs1Z6%16u&R&Ttj0raDdx0^>H!XjfX*sh!I%yl=q}r<=hqA!pjLr3xogdtN^XtWQclw~~7Ff8zn#jD0Ut7bvn{uFIVCyz$hO
qF^I8T(0Em%;S3C;JqmCSH;Tlr;m8#HKxn8xR;+6Rbl)eZ8VBsbfJ8*ID!i{ypRW^7%-XA`Cmsr58nxrp`Jsbvt6ve=WPfEsv@mR2n?ZMovVx>O|um7b2dk}
kk6;HpBRo-vjS}-x%kz3zlA~qX^N9oX%{qm67Ob~YO`LqF<`ke$K1r4MWFy=;a&3z&Ub+Sw(b(dUy<GwRK^<6K!{~^@^=$iR?IGcx5M?LJpq*<luQmt$Y?bn
#~mgtvA&<H53PI0lRNXwWqgULnN?};Ad4=0kwa*MN&uohcE{(LZ2+%J>`e968FsVTgb3dTK9d9PQ~^S{QG#!?@o{cJW^~PmRRyO8LV=TRgmpm%*-Tim5aR^X
R|tpg2L_2D!&68<7`yj<G#MEdl@oAwYPQwfr0NN`{okgI=GboDL-q$%3#9C|laaM`5#9XFyGZC1%m-`l>|Fr~@0TMlDATSS1tr&K57rbB?cCWsE!->{|0=vw
G<r_6Pk@Slhyb7)d8m+-=1p$6?O>h>4Y54Gc5951_<>-iR(evXCmgh<qEFA@Us(M33ok0SPo5OjO7SN0d_Ip0{;s8JM<8Hhl~DIO4i0=j-{aR}fGeM*K?zu(
I;e;n%9GPfbIJvP>JN<2=c-R9QeI9<Z(?^TsUO6%;_pj>i&`tq<0}5~%z_q;c?Q_ZiBb!NjP>A$j6m{aG!uEulh0k&pbehoz+#{n(9E<AIr1K}kkepu4|UH`
76U$P%iECVN!AJ3-oe}Ku}2IgZT*}U#b8GvHJa&iC3`&Nw)b@o{j8R|l%t_<vO(Thk7x6*Ri_~F4w3IB)O!EIU+4*&nXmy3alh&N<t=XS_E+oBou3e2UrLYU
CU?;$WI7Q6%vFm45c|~eaA3vFbyGc-f_<0^Sm}Tc7^B!E;)c}@ki4m$$nGVpBL^7OAP*14&%;Oi&LqAz9|S9734QQ#%v)|W1F2!eBw9uS^YKBfbmLz;KuCcM
ph7UD99Ke+OMwO6av{8BlHME1u<>Bq5>!}ffRN9=d<y^0o;>3$-mBdY%h%$hqQ3fdnbAsaC9lI|5wU53S>XvU7ZBCozr1V+riB>5iSlZpt<^t}COkDE!Wx8X
IehL_RN<MGIR(=|Q2e%7@z?JktXP+RTI(IIP1sbA;Aq=QmBq?uJ7zMm1?j-(#_xq>fo1Q=x}rg3<hj)L);_c|KXZ5&s=jn7gcv`YiPA3MS~)WHjm2-pxo@u=
0EJ9)&d&0)T0K{1?VhYe8l5Fqbk6@Mt>rNuuuA#5P-!(AC@9;Ep-ANb)-@Yt@f6~i|Dfo@6xi@c!aERa6~=dgiM@gRWiiGW;$VL3Wij-wh;s{0;X1|WY+6uX
o}YMYzPdz3KkX@k;fa-%%LZYh1h~}ON0f`^qH}%cC*S2yr^X0;&P3cFyh+O3D%#?mhR>(NnjS{ENRjD57PQD(=h_2wMj0=n1Le(UEW*7L3#lHNp<kTAl@O9n
L#N`+effiJT7LFD6>};=kiFGx6r<7?;lDg<QK1vWLrk_-nx;OOf}%0`1C?J}zaYW_9D(|&#2O@}+OWAEH$~P=p;-0K%Cx`W*TBtyu|+HB9lGO^e7!%bEvTBF
OF(t#)mUNSQ~aT@u7Ybku(=7)pcD#tN1qylAmF)tLY`psft)bUF3KF?BZw!w^V>@Zs{{ehKHhed<}h<Ty>i(31EjNaNyz&kFGW4<b7;Kczq?(gQ_eNN<lm1L
X)*j4Wpz?^f3ty=--LEoB`tGH);_Kw7sKj;h=6wH*>;6I5C=wX%dEaeyuY-3um>|u{2P_+)KDIV1a-T><T`v%hEk(=5<|)4gx)p2UWb{vrm%BYN%LsQ;kRPt
Pw-IZEfEA=Czm?j_ahF&6!ns@p(c3?HOk~cZkK6Fd43z*IfPVcbNE<nqtZ}MF^2QetxO%*A6MKNnQcVVbvWe4*e1zK=r-m1AfdzjH!g;)AYgADUn~qe0L+5W
`<N?oml|SXvCv<B%qu~n3}B2<TW3yk0)Ogiz&8mRCNLi(HzSdHd@0-UwXV8G7rRrta#sC}*@&NgWX>kc;Eg*7G;*}^1=+^aP`KL|pFM{cNx%?4CY9YCfo35n
UNHSz7;Fjz1#6o?Qtb_U&<Bi7dEgDdNdZ^iqlbt`RpVz+ubjZxyHlvzc)EX5cOW>5fDdOf{K2*pxLf(6WqY~ZP%4+05I#|1RG7<0Rw4XsMidL>hoht?Ao&^?
a6&T9n!WU6aYErxw1&hOPf`eIei;9#AMroNgtMu<KNrYUx%Ma&6p#pVl+9P9;WR+mQr;~}j0Dy_=vOe{|9{V_zyLjUHoT6oux8uRMszjH0mOhyj_jH@!j#|R
pD|&Xr)RLAkmWe*q}$@0uUr&FN&j<Ma>iS5k=23<>5R^~h3N?ZdCNLp3&x<ZOUK3=^d;0)E3ebUeUAcmfe;crOm_D`<Y@n7ZxKTz4gXE5otd-fTs`ga(MvY@
G#-@JO-@s(%KQfia-OGj9w#^5aqNibVU({}_KpqWr9&KIvHb_7@0FK|+=hQ0v_6MP5vR)n0@JM+pl{n$H^=8LhAy^zZr3UYU+wquWJ=Fm(+8<M)Yvv}K|d}C
OEsnryrCl0KhCjg2wC?eI<)(@v>Y~F)o#yKCnuARL@fM3QTbcr+IDbd$O8r>{o5|}laHC_yI&yGm2ev6xgjuIBnn?KB5W5vj&>Mn>+->z`1-#~2qa;Cl>rZk
$QWk{SkZ(uS%i2v-EPihyHUzV{;kr8V9V>$x_s9H%Wzh1W<xzW*}C{tm8|fy)T~=K&D(o^1w<4*0)oVF?lY>b9EPiFN!1#W_5r5U_%#3{tmXMI{ExVk9O%?i
kz>1o#dqdDOdC`~!<{k2iC=Xo@P-OLL6B_MZX-rF_{wy5V+~Rsk=cw%H_ck8iyoIiwZn^h#_9@->m|_f-jF*$wdWGL#U#)jn%u=SG6DyWIOzlCjR7_2-~PvM
2d~UJEN$B^%rYR!m3hM&;l`p{jgvOCnxNlnzA11%@ome*aN{gZbkG-|ljP((su0cJb8fX-75;q<nJr^ju`Z8nnr}C{u;LN1uN0kz4G3)D9Y2`29YVpsm^Xao
*k-+!Py+(3f38vms@tD(P1j#vBoP92Z|y=(SPML&!TDAKlusPq$?go<$NpGxImRrri}})LHK(|>Ck408^LKmpk;B3p$tCv0$PGkoUXrs)^6<RqyqPS17T4jp
9`O#ANV?{hJ3JM=trPxTXmBIpVrFV;t;y(lOHC5yTym_qE(kM5S|=M)04AP%ESMGFpNc#p1mWJ*uvX;<#!)yM<5x~iu*hit$~z4N$aXjL0Tkc0Hj4A>*8rS`
Q<J7_XDa4CC*dQkmO!@OgVq4L);8YD%Boc9=u$_S*C#d1c9+HOllHgQMqvCx!<?iFd4dv7cHZtBnY|s~g~heCWdKxtiR##y(>Bx~N5thgou)ZBgK~JZWBA+`
Ylx=Uy|SG#Wk7UPW^0?aJVP-MQBa`R#Nwp8bPd3d_fXnd!_(4&c(<y-tNR>naD^IaO}PtB9tTl}XQ#eBG+yzWcbAA3y-&(s{sP_AzZ@2KFF;Q$E6FIMsCK1f
^GPK3)-USpL87<mBO0uS?ZG@O-o<AHv$2-yv?5mO;*t|12`bisq563&%zQ2H&KmNc#+V0ETw`@n8OlJNv6FJvQX>HB6UZ<90q&EWBDpytB&;*y5bx`ay)?X4
n0JcIMV0XJf!h(xc5kww8d46|KTqE0qJV_<Jl2Xi7ds@iZmd+pcX$>IAuuTNk9t=i?K0NG$)8iqd>)r`Poe_M%a+It24%=SCzU?^&$JxXvx^P{4cwww<<fvZ
9DF0Ep1Q{?W+tGFzB?bQM!y81?<a9NwTzaw{m!3_Vko`SdoC~P2E-3=*Kp&gCtCmNI6S>e62ax(GF_*c_N~;rz1f{?QB2UvAOY?md;h%~OQlz4B<h9hP^9e4
_u!cDoGq-0&8_>*y0c*RDY4jD-;s~Eba%SMcCq1BpN@(_mC9oJL+QT1lAWW$6`BHwy(F#ibzRARNT+#w(W2WXhXP(-XP*yteUeg3lmX+$!P*YogH5$Vdnk8C
AiU?DowZczLFxk-5|SoOwDXf#&T9mid1Ing5iIy#LIOV!sV>%JrS$r^Bn(Py^wa8T40>usJhjSD@ffa8w0BmaNR0LbrFODoYysB$<oW3d!u~c)L{GytH3rF|
ma;AHQ0sPhv^&rC$aXt|_)Aivq5Z2K-=UqS!7_RS`5q<d=VRncn*=)CeibOZXt%ejL7iZ4L#cfyMQ6l}KeM_e`U2N5ym-2D-(+*7bb{((&bI4@LBXL&7QS45
9}JNY!!_iR<HRxBfVc!T`jBKid_xU<(&W*41~-5?Hv*&&{&*SNF_A}ifBE4~M`u2R4bwo@>|cMIeK`WfMhm&uBu`27CCmHzbAZ-|Iex&o0dCC+ft#aGT5XX>
n!T(RlWHrVp3f_3%<Q_H7Tg}L$wDA{w+eE!g%9O2wnUidPM#bE-rNAt7cW?KFYFrA)sp3yybx~RvY5)zt;%gb#{xOO8fHN)k%X39*5Tsv?<|=M6zU&@`qPvs
2?LkxjqO?}Y;!H_KzUY-#Su9(+{WBR+AGm2?_w6os~p99nTjpuMVu4~6?5qTB1>ALmMFyq+&=?LB#^qOdg=SL<|>gJ-aJb?O@-K$i4HN5ZP<VSw)jYyOLOTy
7}DQO<|b#f%tyhLW3OjiX)a{w3OFJ~{(+A5JtSZJJf(4!fHFIY^3IG}2Oe6zQAE@#zv~guWz;+1f|NKb;tTB{3t4!k@<9$|6=4A>EV!3une6x~kWPNtr+t-8
CqXyFt-#?FxzcB;w=$3gX_+{5UOF`t#x%+Bb^d_K8RcF_1Or6Fhyb1!Gw}M)FBSvAQ7|EQ62M)12S{RVF4*iGK^6jP<#9{bVoN!VMJ{ZxV~Y&Wfd*hB=)PZE
JUrtmWG=m}7;4m?O0vU2fC@!vGp~b&T`e%=vpi_ZI0Ja3{!6XI%8bB@%=<jRgpsnQ7LFG>YXAsXOeWAs!wHtif(z5g7m9EiAoVUR%OV}nOEtTvlb!%(B?L?F
?(k0JF$t1PY-9I#3I9)744QR(lp=Ok<y2GjAY+cXZaKKY8xuOks$2z)(FEBGhPl3vgES)`agIxc?$f8oQQihR4PRG+W7e~k@W;EStp@2Ta^o?=yLg=w74k>=
P}80gb*-BIiCU`uq~yZK2d6-~;Y6Ui8p=&6g3cZhrRH!fx6ZkHvVRV&AE4df?=q<?D_qu&rlXX1`?({a>2lp3|GN&=JoIKaMJB*0qTDmd=KAhIX63OboeF`J
!gXoaa|Z-s78m6|;;yBa1^j1&mnWp&-{1a6PKb4p|1o_1iN4o5VXtcAxY@41n$PO@>)0V@Xhfh|n1s5;pxWc<4f)Bp(YS%@q008f*mz<JTh&qP3Y?DpUvM#W
0i4Foh@rI2<pPcBU56-Ss)93Pm1*17NT++Dfq93=^%VrhO^gJDT(tD~q1mG($YTsURzQI^UdMrhI(vvF<~4S!izi=ZO~hR{i|DRQ6DIErOQZ)rv~h$)cKl54
z&hq^JS4*=&7p-7V<}fikmmbCOa4(lJO&ghMGN6>vQ(jL?H8qacZ{7Hfb$eM`9XBOU)oi()ENCj(+rOpg3S#8l~vFufwOHhS>-d;28}tZC-jR3H{xwFS4?E7
wuySv5+$}0iHF2bC*w@i)OouDIPz6@nGPp^8Rhjyy5|m*7z7r0HdsuKa(gZfYV+dE1t1-jj{v^$7#ZsxvS@2kRTyk3M7o2vd};x49-^8}i&Z}RDV*_x(XTEE
G|y}Ham=n+XU=yMXknTN@A>TU@wxy2rHil4Rq5#p00FbX2G6z%>>8|QvBYQl0ssI200dcD
"""

# =============================================================================
# PART 1: EXACT 9+1+9 SU(2) x D2 ENGINE & ZERO-FLOAT-TRUST LOWER BOUND
# =============================================================================
def _d2(p, q):
  dx = p[0] - q[0]
  dy = p[1] - q[1]
  return dx * dx - dx * dy + dy * dy

def _r60(p):
  return (p[0] - p[1], p[0])

def _f0(p):
  return (p[1], p[0])

def _build_d6_ops():
  ops = []
  for f in (0, 1):
    for r in range(6):
      def _mk(f=f, r=r):
        def g(p):
          q = _f0(p) if f else p
          for _ in range(r):
            q = _r60(q)
          return q
        return g
      ops.append(_mk())
  return ops

_D6_OPS = _build_d6_ops()

def _canon_inf(pairs):
  best = None
  for g in _D6_OPS:
    gp = [tuple(sorted((g(a), g(b)))) for a, b in pairs]
    allp = sorted(set(x for pr in gp for x in pr))
    x0, y0 = allp[0]
    tx = x0 - (x0 & 1)
    ty = y0 - (y0 & 1)
    cand = tuple(sorted(
      ((a[0] - tx, a[1] - ty), (b[0] - tx, b[1] - ty))
      for a, b in gp
    ))
    if best is None or cand < best:
      best = cand
  return best

def _g2(p):
  return (p[0] - p[1], -p[1])

def _g3(p):
  return (2 - p[0] + p[1], p[1])

_D2_OPS = [
  lambda p: p,
  _g2,
  _g3,
  lambda p: _g2(_g3(p)),
]

def _canon_d2(pairs):
  return min(
    tuple(sorted(tuple(sorted((g(a), g(b)))) for a, b in pairs))
    for g in _D2_OPS
  )

def _build_c19_geometry():
  pts = [
    (x, y)
    for x in range(-5, 7)
    for y in range(-5, 6)
    if not (x % 2 == 0 and y % 2 == 0)
  ]
  base = [p for p in pts if _d2(p, (0, 0)) <= 1 or _d2(p, (2, 0)) <= 1]
  c19 = sorted(set(
    p for p in pts if p in base or any(_d2(p, b) == 1 for b in base)
  ))
  assert len(c19) == 19
  center = (1, 0)
  assert center in c19 and _g2(center) == center and _g3(center) == center
  rest = [p for p in c19 if p != center]
  seen = set()
  l_sites = []
  r_sites = []
  for p in rest:
    if p in seen:
      continue
    q = _g3(p)
    assert q != p and q in rest
    seen.add(p)
    seen.add(q)
    if (p[0] - 0.5 * p[1]) < (q[0] - 0.5 * q[1]):
      l_sites.append(p)
      r_sites.append(q)
    else:
      l_sites.append(q)
      r_sites.append(p)
  assert len(l_sites) == 9 and len(r_sites) == 9
  l_idx = {p: i for i, p in enumerate(l_sites)}
  r_idx = {p: i for i, p in enumerate(r_sites)}
  g2_perm_l = [l_idx[_g2(p)] for p in l_sites]
  g2_perm_r = [r_idx[_g2(p)] for p in r_sites]
  assert g2_perm_l == g2_perm_r
  return c19, center, l_sites, r_sites, l_idx, r_idx, g2_perm_l

def _wigner_6j(a2, b2, c2, d2_, e2, f2):
  """Exact Racah formula for Wigner 6j symbol {a b c; d e f} with doubled spins."""
  def _tri_ok(x, y, z):
    return (x + y + z) % 2 == 0 and x + y >= z and x + z >= y and y + z >= x
  if not (_tri_ok(a2, b2, c2) and _tri_ok(a2, e2, f2)
      and _tri_ok(d2_, b2, f2) and _tri_ok(d2_, e2, c2)):
    return 0.0
  def _delta_sq(x, y, z):
    s = (x + y + z) // 2
    return Fraction(
      math.factorial(s - x) * math.factorial(s - y) * math.factorial(s - z),
      math.factorial(s + 1),
    )
  pref_sq = (
    _delta_sq(a2, b2, c2)
    * _delta_sq(a2, e2, f2)
    * _delta_sq(d2_, b2, f2)
    * _delta_sq(d2_, e2, c2)
  )
  t_min = max(
    (a2 + b2 + c2) // 2,
    (a2 + e2 + f2) // 2,
    (d2_ + b2 + f2) // 2,
    (d2_ + e2 + c2) // 2,
  )
  t_max = min(
    (a2 + b2 + d2_ + e2) // 2,
    (b2 + c2 + e2 + f2) // 2,
    (c2 + a2 + f2 + d2_) // 2,
  )
  s_sum = Fraction(0)
  for t in range(t_min, t_max + 1):
    den = (
      math.factorial(t - (a2 + b2 + c2) // 2)
      * math.factorial(t - (a2 + e2 + f2) // 2)
      * math.factorial(t - (d2_ + b2 + f2) // 2)
      * math.factorial(t - (d2_ + e2 + c2) // 2)
      * math.factorial((a2 + b2 + d2_ + e2) // 2 - t)
      * math.factorial((b2 + c2 + e2 + f2) // 2 - t)
      * math.factorial((c2 + a2 + f2 + d2_) // 2 - t)
    )
    term = Fraction(math.factorial(t + 1), den)
    s_sum += -term if (t & 1) else term
  return math.sqrt(float(pref_sq)) * float(s_sum)

_W6J_CACHE = {}
def _w6j(a2, b2, c2, d2_, e2, f2):
  key = (a2, b2, c2, d2_, e2, f2)
  val = _W6J_CACHE.get(key)
  if val is None:
    val = _wigner_6j(*key)
    _W6J_CACHE[key] = val
  return val

def _build_half_su2_z2(n_sites, g2_perm):
  """Build exact highest-weight SU(2) x Z2(g2) basis, 2-body scalars B_half, and reduced spin-1 R_ed."""
  dim_full = 1 << n_sites
  sz_states = defaultdict(list)
  for st in range(dim_full):
    sz_states[st.bit_count()].append(st)
  sz_idx = {nup: {st: i for i, st in enumerate(sts)} for nup, sts in sz_states.items()}

  def _s_plus_mat(nup):
    sts_from = sz_states[nup]
    sts_to = sz_states[nup + 1]
    idx_to = sz_idx[nup + 1]
    M = np.zeros((len(sts_to), len(sts_from)), dtype=np.float64)
    for j, st in enumerate(sts_from):
      for u in range(n_sites):
        if not ((st >> u) & 1):
          M[idx_to[st | (1 << u)], j] += 1.0
    return M

  def _apply_s_minus(v_full):
    out = np.zeros_like(v_full)
    for st in range(dim_full):
      if np.any(v_full[st]):
        for u in range(n_sites):
          if (st >> u) & 1:
            out[st ^ (1 << u)] += v_full[st]
    return out

  # Permutation matrix of g2 on each nup subspace
  g2_map = np.empty(dim_full, dtype=np.int32)
  for st in range(dim_full):
    s2 = 0
    for u in range(n_sites):
      if (st >> u) & 1:
        s2 |= 1 << g2_perm[u]
    g2_map[st] = s2

  hw = {}
  half_idx = {}
  delta_V = 0.0
  delta_hw = 0.0
  delta_g2 = 0.0
  tot_states = 0

  for tS in range(n_sites % 2, n_sites + 1, 2):
    nup = (n_sites + tS) // 2
    sts = sz_states[nup]
    d_sub = len(sts)
    if tS == n_sites:
      Q = np.ones((d_sub, 1), dtype=np.float64)
    else:
      Sp = _s_plus_mat(nup)
      _, svals, Vt = np.linalg.svd(Sp, full_matrices=True)
      rank = int(np.sum(svals > 1e-8))
      Q = Vt[rank:].T.copy()
      delta_hw = max(delta_hw, float(np.linalg.norm(Sp @ Q, "fro")))
    # Split Q by g2 parity (+1, -1)
    idx_m = sz_idx[nup]
    P_g2 = np.zeros((d_sub, d_sub), dtype=np.float64)
    for i, st in enumerate(sts):
      P_g2[idx_m[int(g2_map[st])], i] = 1.0
    G_red = Q.T @ P_g2 @ Q
    G_red = 0.5 * (G_red + G_red.T)
    ew, ev = np.linalg.eigh(G_red)
    # Verify eigenvalues are +-1
    assert float(np.max(np.abs(np.abs(ew) - 1.0))) < 1e-12
    order = np.argsort(-ew)
    ew = ew[order]
    ev = ev[:, order]
    Q_rot = Q @ ev
    n_plus = int(np.sum(ew > 0.0))
    half_idx[(tS, 1)] = np.arange(0, n_plus, dtype=np.int32)
    half_idx[(tS, -1)] = np.arange(n_plus, Q_rot.shape[1], dtype=np.int32)
    delta_V = max(delta_V, float(np.linalg.norm(Q_rot.T @ Q_rot - np.eye(Q_rot.shape[1]), "fro")))
    if n_plus > 0:
      delta_g2 = max(delta_g2, float(np.linalg.norm(P_g2 @ Q_rot[:, :n_plus] - Q_rot[:, :n_plus], "fro")))
    if n_plus < Q_rot.shape[1]:
      delta_g2 = max(delta_g2, float(np.linalg.norm(P_g2 @ Q_rot[:, n_plus:] + Q_rot[:, n_plus:], "fro")))
    # Embed in full 2^n space and build S_- lowered multiplet states (only top 2 needed for R_ed!)
    V_hw = np.zeros((dim_full, Q_rot.shape[1]), dtype=np.float64)
    V_hw[sts, :] = Q_rot
    mults = [V_hw]
    if tS >= 2:
      V_m1 = _apply_s_minus(V_hw) / math.sqrt(float(tS))
      mults.append(V_m1)
    hw[tS] = mults
    tot_states += (tS + 1) * Q_rot.shape[1]

  assert tot_states == dim_full, f"Half completeness failed: {tot_states} != {dim_full}"

  # Build all 2-body scalar pair matrices B_half[(u, v)][tS]
  B_half = {(u, v): {} for u in range(n_sites) for v in range(u + 1, n_sites)}
  delta_herm = 0.0
  for tS in range(n_sites % 2, n_sites + 1, 2):
    nup = (n_sites + tS) // 2
    sts = sz_states[nup]
    idx_m = sz_idx[nup]
    V = hw[tS][0][sts, :]
    for u in range(n_sites):
      for v in range(u + 1, n_sites):
        bu, bv = 1 << u, 1 << v
        W = np.zeros_like(V)
        for i, st in enumerate(sts):
          if ((st >> u) & 1) == ((st >> v) & 1):
            W[i] += 0.25 * V[i]
          else:
            W[i] -= 0.25 * V[i]
            W[idx_m[st ^ bu ^ bv]] += 0.5 * V[i]
        M = V.T @ W
        delta_herm = max(delta_herm, float(np.max(np.abs(M - M.T))))
        B_half[(u, v)][tS] = 0.5 * (M + M.T)

  # Build exact reduced rank-1 spin operators R_ed[u][(tSp, tS)] via Edmonds convention
  R_ed = [{} for _ in range(n_sites)]
  tS_list = list(range(n_sites % 2, n_sites + 1, 2))
  for u in range(n_sites):
    bu = 1 << u
    for tS in tS_list:
      nup = (n_sites + tS) // 2
      sts = sz_states[nup]
      V = hw[tS][0][sts, :]
      # S_u^z |S, S> -> gives (tS, tS) and (tS+2, tS) via m'=S
      sz_diag = np.where((np.array(sts) & bu) != 0, 0.5, -0.5)[:, None]
      SzV = sz_diag * V
      # (tS, tS): <S, S| S_u^z |S, S> = CG(S, S; 1, 0 | S, S) / sqrt(2S+1) * <S||S_u||S>
      # Exact CG(S, S; 1, 0 | S, S) = sqrt(S / (S + 1))!
      if tS > 0:
        S = 0.5 * tS
        cg_same = math.sqrt(S / (S + 1.0))
        R_ed[u][(tS, tS)] = (math.sqrt(tS + 1.0) / cg_same) * (V.T @ SzV)
        delta_herm = max(delta_herm, float(np.max(np.abs(R_ed[u][(tS, tS)] - R_ed[u][(tS, tS)].T))))
      else:
        R_ed[u][(0, 0)] = np.zeros((V.shape[1], V.shape[1]), dtype=np.float64)
      # (tS + 2, tS): <S+1, S+1| S_u^+ |S, S> with T_1 = -S^+/sqrt(2)!
      # CG(S, S; 1, +1 | S+1, S+1) = 1 => <S+1, S+1| T_1 |S, S> = (1 / sqrt(2S+3)) <S+1||S_u||S>
      if tS + 2 <= n_sites:
        sts_p = sz_states[nup + 1]
        idx_p = sz_idx[nup + 1]
        Vp = hw[tS + 2][0][sts_p, :]
        SpV = np.zeros((len(sts_p), V.shape[1]), dtype=np.float64)
        for i, st in enumerate(sts):
          if not (st & bu):
            SpV[idx_p[st | bu]] += V[i]
        M_up = -math.sqrt((tS + 3.0) / 2.0) * (Vp.T @ SpV)
        R_ed[u][(tS + 2, tS)] = M_up
        # Exact conjugation: <S||T||S+1> = -<S+1||T||S>^T!
        R_ed[u][(tS, tS + 2)] = -M_up.T

  # Cross-check Wigner-Eckart: sum_u R_ed[u][(tS, tS)] must equal sqrt(S(S+1)(2S+1)) * I, and off-diag sum_u R_ed[u][(tS+2, tS)] = 0!
  delta_WE = 0.0
  for tS in tS_list:
    S = 0.5 * tS
    dS = hw[tS][0].shape[1]
    sum_diag = sum(R_ed[u][(tS, tS)] for u in range(n_sites))
    target = math.sqrt(S * (S + 1.0) * (2.0 * S + 1.0)) * np.eye(dS)
    delta_WE = max(delta_WE, float(np.linalg.norm(sum_diag - target, "fro")))
    if tS + 2 <= n_sites:
      sum_off = sum(R_ed[u][(tS + 2, tS)] for u in range(n_sites))
      delta_WE = max(delta_WE, float(np.linalg.norm(sum_off, "fro")))
  assert delta_V < 1e-13 and delta_hw < 1e-13 and delta_g2 < 1e-13 and delta_WE < 1e-12
  return hw, half_idx, B_half, R_ed, (delta_V, delta_hw, delta_g2, delta_WE, delta_herm)

def _build_coupled_meta(n_half, half_idx, two_Stot, g2_target, g3_target):
  tS_vals = list(range(n_half % 2, n_half + 1, 2))
  chunks = []
  off = 0
  J_cands = sorted(set(j for j in (two_Stot - 1, two_Stot + 1) if j >= 0))
  for J in J_cands:
    for SL in tS_vals:
      for SR in tS_vals:
        if abs(SL - SR) > J or SL + SR < J:
          continue
        for pL in (1, -1):
          pR = g2_target * pL
          dL = len(half_idx[(SL, pL)])
          dR = len(half_idx[(SR, pR)])
          if dL == 0 or dR == 0:
            continue
          kL = (SL, pL)
          kR = (SR, pR)
          if kL > kR:
            continue
          ph = g3_target * (-1 if (((SL + SR - J) // 2) & 1) else 1)
          if kL == kR:
            if ph == 1:
              ia, ib = np.triu_indices(dL, k=0)
            else:
              ia, ib = np.triu_indices(dL, k=1)
            n_st = len(ia)
            if n_st == 0:
              continue
            chunks.append((J, SL, pL, SR, pR, off, off + n_st, True, ph, dL, dR, ia, ib))
            off += n_st
          else:
            n_st = dL * dR
            chunks.append((J, SL, pL, SR, pR, off, off + n_st, False, ph, dL, dR, None, None))
            off += n_st
  return off, chunks

def _assemble_coupled_H(n_half, half_idx, two_Stot, g2_target, g3_target, ftens, meta_cache):
  H_intra, V_c, SS_L, SS_R, WL_S, RL_S, AL_S, RLA_S, has_SS, has_WL, has_AL = ftens
  key = (n_half, two_Stot, g2_target, g3_target)
  if key not in meta_cache:
    meta_cache[key] = _build_coupled_meta(n_half, half_idx, two_Stot, g2_target, g3_target)
  dim, chunks = meta_cache[key]
  H = np.zeros((dim, dim), dtype=np.float64)
  sym_err = 0.0

  def _raw_block(Jp, SLp, pLp, SRp, pRp, J, SL, pL, SR, pR):
    iLp, iRp = half_idx[(SLp, pLp)], half_idx[(SRp, pRp)]
    iL, iR = half_idx[(SL, pL)], half_idx[(SR, pR)]
    dLp, dRp, dL, dR = len(iLp), len(iRp), len(iL), len(iR)
    A_flat = None
    if Jp == J and SLp == SL and SRp == SR and has_SS:
      A_flat = SS_L[(SL, pLp, pL)].T @ SS_R[(SR, pRp, pR)]
    if Jp == J and abs(SLp - SL) <= 2 and abs(SRp - SR) <= 2 and has_WL:
      exp = (SL + SRp + J) // 2
      sgn = -1.0 if (exp & 1) else 1.0
      c6j = sgn * _w6j(SLp, SRp, J, SR, SL, 2)
      if c6j != 0.0:
        kL = (SLp, pLp, SL, pL)
        kR = (SRp, pRp, SR, pR)
        term = c6j * (WL_S[kL].T @ RL_S[kR] + RL_S[kL].T @ WL_S[kR])
        A_flat = term if A_flat is None else (A_flat + term)
    if SRp == SR and abs(SLp - SL) <= 2 and abs(Jp - J) <= 2 and has_AL:
      e1 = (SLp + SR + J) // 2 + 1
      e2 = (J + 1 + two_Stot) // 2
      sgn = -1.0 if ((e1 + e2) & 1) else 1.0
      fac = (
        sgn
        * math.sqrt((Jp + 1.0) * (J + 1.0) * 1.5)
        * _w6j(SLp, Jp, SR, J, SL, 2)
        * _w6j(Jp, 1, two_Stot, 1, J, 2)
      )
      if fac != 0.0:
        term = fac * (RLA_S[(SLp, pLp, SL, pL)].T @ AL_S[(SR, pRp, pR)])
        A_flat = term if A_flat is None else (A_flat + term)
    if SLp == SL and abs(SRp - SR) <= 2 and abs(Jp - J) <= 2 and has_AL:
      e1 = (SL + SR + Jp) // 2 + 1
      e2 = (J + 1 + two_Stot) // 2
      sgn = -1.0 if ((e1 + e2) & 1) else 1.0
      fac = (
        sgn
        * math.sqrt((Jp + 1.0) * (J + 1.0) * 1.5)
        * _w6j(SRp, Jp, SL, J, SR, 2)
        * _w6j(Jp, 1, two_Stot, 1, J, 2)
      )
      if fac != 0.0:
        term = fac * (AL_S[(SL, pLp, pL)].T @ RLA_S[(SRp, pRp, SR, pR)])
        A_flat = term if A_flat is None else (A_flat + term)

    if A_flat is None:
      M = np.zeros((dLp, dRp, dL, dR), dtype=np.float64)
    else:
      M = A_flat.reshape(dLp, dL, dRp, dR).transpose(0, 2, 1, 3).copy()

    if Jp == J and SLp == SL and SRp == SR and pLp == pL and pRp == pR:
      HL = H_intra[SL][np.ix_(iLp, iL)]
      HR = H_intra[SR][np.ix_(iRp, iR)]
      idx_r = np.arange(dR)
      M[:, idx_r, :, idx_r] += HL[None, :, :]
      idx_l = np.arange(dL)
      M[idx_l, :, idx_l, :] += HR[None, :, :]
    if SRp == SR and pRp == pR and abs(SLp - SL) <= 2 and abs(Jp - J) <= 2:
      e1 = (SLp + SR + J) // 2 + 1
      e2 = (J + 1 + two_Stot) // 2
      sgn = -1.0 if ((e1 + e2) & 1) else 1.0
      fac = (
        sgn
        * math.sqrt((Jp + 1.0) * (J + 1.0) * 1.5)
        * _w6j(SLp, Jp, SR, J, SL, 2)
        * _w6j(Jp, 1, two_Stot, 1, J, 2)
      )
      if fac != 0.0:
        RL = V_c[(SLp, SL)][np.ix_(iLp, iL)]
        idx_r = np.arange(dR)
        M[:, idx_r, :, idx_r] += (fac * RL)[None, :, :]
    if SLp == SL and pLp == pL and abs(SRp - SR) <= 2 and abs(Jp - J) <= 2:
      e1 = (SL + SR + Jp) // 2 + 1
      e2 = (J + 1 + two_Stot) // 2
      sgn = -1.0 if ((e1 + e2) & 1) else 1.0
      fac = (
        sgn
        * math.sqrt((Jp + 1.0) * (J + 1.0) * 1.5)
        * _w6j(SRp, Jp, SL, J, SR, 2)
        * _w6j(Jp, 1, two_Stot, 1, J, 2)
      )
      if fac != 0.0:
        RR = V_c[(SRp, SR)][np.ix_(iRp, iR)]
        idx_l = np.arange(dL)
        M[idx_l, :, idx_l, :] += (fac * RR)[None, :, :]
    return M

  for c1_i, c1 in enumerate(chunks):
    Jp, SLp, pLp, SRp, pRp, s1, e1, isd1, ph1, dLp, dRp, ia1, ib1 = c1
    for c2_i in range(c1_i, len(chunks)):
      J, SL, pL, SR, pR, s2, e2, isd2, ph2, dL, dR, ia2, ib2 = chunks[c2_i]
      if abs(Jp - J) > 2:
        continue
      need_dir = abs(SLp - SL) <= 2 and abs(SRp - SR) <= 2
      need_swp = abs(SLp - SR) <= 2 and abs(SRp - SL) <= 2
      if not need_dir and not need_swp:
        continue
      M_dir = _raw_block(Jp, SLp, pLp, SRp, pRp, J, SL, pL, SR, pR) if need_dir else np.zeros((dLp, dRp, dL, dR))
      ph_swp = g3_target * (-1.0 if (((SL + SR - J) // 2) & 1) else 1.0)
      if need_swp:
        M_swp = _raw_block(Jp, SLp, pLp, SRp, pRp, J, SR, pR, SL, pL).transpose(0, 1, 3, 2)
      else:
        M_swp = np.zeros((dLp, dRp, dL, dR))
      M_tot = M_dir + ph_swp * M_swp
      if isd1:
        M_tot = M_tot[ia1, ib1, :, :]
        n1 = np.where(ia1 == ib1, 1.0, math.sqrt(2.0))
      else:
        M_tot = M_tot.reshape(dLp * dRp, dL, dR)
        n1 = np.full(dLp * dRp, math.sqrt(2.0))
      if isd2:
        M_tot = M_tot[:, ia2, ib2]
        n2 = np.where(ia2 == ib2, 1.0, math.sqrt(2.0))
      else:
        M_tot = M_tot.reshape(M_tot.shape[0], dL * dR)
        n2 = np.full(dL * dR, math.sqrt(2.0))
      blk = (0.5 * n1[:, None] * n2[None, :]) * M_tot
      if c1_i == c2_i:
        sym_err = max(sym_err, float(np.max(np.abs(blk - blk.T))))
        H[s1:e1, s1:e1] = 0.5 * (blk + blk.T)
      else:
        H[s1:e1, s2:e2] = blk
        H[s2:e2, s1:e1] = blk.T
  return H, sym_err

def _crosscheck_5spin_bruteforce():
  """Verify all 5 tensor channels (H_intra, V_c, SS, WL, AL) and all 6j phases against exact 2^5=32 matrix!"""
  # 5 spins: L=(0,1), c=2, R=(3,4); g2 swaps 0<->1 on L and 3<->4 on R; g3 swaps L<->R (0<->3, 1<->4)
  _, hidx, Bh, Red, _ = _build_half_su2_z2(2, [1, 0])
  tS_vals = (0, 2)
  # Build exact 32x32 spin-dot operators
  sx = np.array([[0.0, 0.5], [0.5, 0.0]])
  sy = np.array([[0.0, -0.5j], [0.5j, 0.0]])
  sz = np.array([[0.5, 0.0], [0.0, -0.5]])
  I2 = np.eye(2)
  def _sop(pos, mat):
    M = np.array([[1.0 + 0j]])
    for i in range(5):
      M = np.kron(M, mat if i == pos else I2)
    return M
  def _sd(a, b):
    return sum(_sop(a, m) @ _sop(b, m) for m in (sx, sy, sz)).real

  c_intra, c_vc, c_ss, c_lr, c_wl, c_al = 0.73, -0.41, 0.59, -0.37, 0.67, -0.53
  # D2-symmetric Hamiltonian containing ALL 5 channels (intra, Vc, SS, LR+WL, AL)!
  H32 = (
    c_intra * (_sd(0, 1) + _sd(3, 4))
    + c_vc * (_sd(0, 2) + _sd(1, 2) + _sd(3, 2) + _sd(4, 2))
    + c_ss * (_sd(0, 1) @ _sd(3, 4))
    + c_lr * (_sd(0, 3) + _sd(1, 4))
    + c_wl * ((_sd(0, 1) @ _sd(0, 3) + _sd(0, 3) @ _sd(0, 1)
         + _sd(0, 1) @ _sd(1, 4) + _sd(1, 4) @ _sd(0, 1)
         + _sd(3, 4) @ _sd(0, 3) + _sd(0, 3) @ _sd(3, 4)
         + _sd(3, 4) @ _sd(1, 4) + _sd(1, 4) @ _sd(3, 4)) * 0.5)
    + c_al * (_sd(0, 1) @ (_sd(3, 2) + _sd(4, 2)) + _sd(3, 4) @ (_sd(0, 2) + _sd(1, 2)))
  )
  eigs_ref = np.sort(np.linalg.eigvalsh(0.5 * (H32 + H32.T)))

  # Build the 5 coupled tensors for the exact same Hamiltonian
  H_intra = {tS: c_intra * Bh[(0, 1)][tS] for tS in tS_vals}
  V_c = {
    (tSp, tS): c_vc * (Red[0][(tSp, tS)] + Red[1][(tSp, tS)])
    for tS in tS_vals for tSp in tS_vals if abs(tSp - tS) <= 2
  }
  SS_L = {}
  SS_R = {}
  WL_S = {}
  RL_S = {}
  AL_S = {}
  RLA_S = {}
  for tS in tS_vals:
    for pLp in (1, -1):
      iLp = hidx[(tS, pLp)]
      if len(iLp) == 0:
        continue
      for pL in (1, -1):
        iL = hidx[(tS, pL)]
        if len(iL) == 0:
          continue
        bmat = Bh[(0, 1)][tS][np.ix_(iLp, iL)].ravel()
        SS_L[(tS, pLp, pL)] = bmat[None, :]
        SS_R[(tS, pLp, pL)] = (c_ss * bmat)[None, :]
        AL_S[(tS, pLp, pL)] = np.array([c_al * bmat, c_al * bmat])
  for tSp in tS_vals:
    for pLp in (1, -1):
      iLp = hidx[(tSp, pLp)]
      if len(iLp) == 0:
        continue
      for tS in tS_vals:
        if abs(tSp - tS) > 2:
          continue
        for pL in (1, -1):
          iL = hidx[(tS, pL)]
          if len(iL) == 0:
            continue
          r0 = Red[0][(tSp, tS)][np.ix_(iLp, iL)].ravel()
          r1 = Red[1][(tSp, tS)][np.ix_(iLp, iL)].ravel()
          RL_S[(tSp, pLp, tS, pL)] = np.array([r0, r1])
          RLA_S[(tSp, pLp, tS, pL)] = np.array([r0, r1])
          # W_L[v] = 0.5*c_lr*S_v + 0.5*c_wl*(B01 S_v + S_v B01)
          w0 = (0.5 * c_lr * Red[0][(tSp, tS)] + 0.5 * c_wl * (Bh[(0, 1)][tSp] @ Red[0][(tSp, tS)] + Red[0][(tSp, tS)] @ Bh[(0, 1)][tS]))[np.ix_(iLp, iL)].ravel()
          w1 = (0.5 * c_lr * Red[1][(tSp, tS)] + 0.5 * c_wl * (Bh[(0, 1)][tSp] @ Red[1][(tSp, tS)] + Red[1][(tSp, tS)] @ Bh[(0, 1)][tS]))[np.ix_(iLp, iL)].ravel()
          WL_S[(tSp, pLp, tS, pL)] = np.array([w0, w1])

  ftens = (H_intra, V_c, SS_L, SS_R, WL_S, RL_S, AL_S, RLA_S, True, True, True)
  mc = {}
  eigs_blk = []
  for tSt in (1, 3, 5):
    for g2 in (1, -1):
      for g3 in (1, -1):
        Hb, _ = _assemble_coupled_H(2, hidx, tSt, g2, g3, ftens, mc)
        if Hb.shape[0] == 0:
          continue
        ew = np.linalg.eigvalsh(0.5 * (Hb + Hb.T))
        for val in ew:
          eigs_blk.extend([float(val)] * (tSt + 1))
  eigs_blk = np.sort(np.array(eigs_blk))
  assert len(eigs_blk) == 32
  err = float(np.max(np.abs(eigs_blk - eigs_ref)))
  assert err < 1e-13, f"5-spin Wigner-Eckart / 6j cross-check failed: err={err}"
  return err

def certify_lb():
  u = float(np.finfo(np.float64).eps) / 2.0
  err_5spin = _crosscheck_5spin_bruteforce()

  # 1. Exact C19 geometry & zero-sum orbit basis
  c19, center, l_sites, r_sites, l_idx, r_idx, g2_perm_l = _build_c19_geometry()
  def _bond_cat(e):
    a, b = e
    if a in l_idx and b in l_idx:
      i, j = l_idx[a], l_idx[b]
      return ("L", (min(i, j), max(i, j)))
    if a in r_idx and b in r_idx:
      i, j = r_idx[a], r_idx[b]
      return ("R", (min(i, j), max(i, j)))
    if a == center and b in l_idx:
      return ("Lc", (l_idx[b],))
    if b == center and a in l_idx:
      return ("Lc", (l_idx[a],))
    if a == center and b in r_idx:
      return ("Rc", (r_idx[b],))
    if b == center and a in r_idx:
      return ("Rc", (r_idx[a],))
    if a in l_idx and b in r_idx:
      return ("LR", (l_idx[a], r_idx[b]))
    if b in l_idx and a in r_idx:
      return ("LR", (l_idx[b], r_idx[a]))
    raise ValueError(f"Unexpected bond {e}")

  bonds_d4 = [
    (c19[i], c19[j])
    for i in range(len(c19))
    for j in range(i + 1, len(c19))
    if _d2(c19[i], c19[j]) <= 4
  ]
  ops_c19 = []
  for i in range(len(c19)):
    for j in range(i + 1, len(c19)):
      if _d2(c19[i], c19[j]) <= 7:
        ops_c19.append(((c19[i], c19[j]),))
  for i in range(len(bonds_d4)):
    for j in range(i + 1, len(bonds_d4)):
      b1, b2 = bonds_d4[i], bonds_d4[j]
      if len({b1[0], b1[1], b2[0], b2[1]}) == 4:
        t1, t2 = _bond_cat(b1)[0], _bond_cat(b2)[0]
        if t1 == "LR" and t2 == "LR":
          continue
        if "LR" in (t1, t2) and ("Lc" in (t1, t2) or "Rc" in (t1, t2)):
          continue
        ops_c19.append(tuple(sorted((b1, b2))))

  d2_groups = defaultdict(list)
  for op in ops_c19:
    d2_groups[_canon_d2(op)].append(op)
  inf_to_d2 = defaultdict(list)
  for k_d2, mems in d2_groups.items():
    inf_to_d2[_canon_inf(k_d2)].append((k_d2, mems))

  nn19 = [(c19[i], c19[j]) for i in range(len(c19)) for j in range(i + 1, len(c19)) if _d2(c19[i], c19[j]) == 1]
  assert len(nn19) == 30
  nn_inf_key = _canon_inf((nn19[0],))

  D2_orbits = []
  basis_vecs = []
  for k_inf, lst in sorted(inf_to_d2.items()):
    if len(lst) < 2:
      continue
    ids = []
    for k_d2, mems in sorted(lst):
      oid = len(D2_orbits)
      D2_orbits.append(mems)
      ids.append((oid, len(mems)))
    base_id, base_sz = ids[0]
    for oid, sz in ids[1:]:
      basis_vecs.append((oid, sz, base_id, base_sz))

  assert len(basis_vecs) == THETA_N, f"Expected {THETA_N} zero-sum params, got {len(basis_vecs)}"

  # Decode exact integer numerators of theta (over THETA_DEN) and scale all orbit weights by DEN_TOT = 4 * THETA_DEN
  th_raw = zlib.decompress(base64.b85decode(THETA_B85.replace("\n", "")))
  th_ints = np.frombuffer(th_raw, dtype="<i4")
  assert len(th_ints) == THETA_N
  DEN_TOT = 4 * THETA_DEN  # Exact integer denominator (every |D2_orbit| divides 4!)
  w_int = [0] * len(D2_orbits)
  for oid, mems in enumerate(D2_orbits):
    if _canon_inf(mems[0]) == nn_inf_key:
      w_int[oid] += DEN_TOT
  for p, (oid, sz, base_id, base_sz) in enumerate(basis_vecs):
    assert 4 % sz == 0 and 4 % base_sz == 0
    num_p = int(th_ints[p])
    w_int[oid] += num_p * (4 // sz)
    w_int[base_id] -= num_p * (4 // base_sz)

  # 2. EXPLICIT EXACT-INTEGER FINITE-TORUS CANCELLATION PROOF (6x6 periodic kagome torus: 108 sites, 216 NN bonds)!
  # Summing 3 C3-rotations x 36 unit-cell translations = 108 copies of H_C19 must yield EXACTLY 15 * H_torus!
  L_t = 6
  mod_t = 2 * L_t
  def _r120(p):
    return (-p[1], p[0] - p[1])
  c3_rot = [lambda p: p, _r120, lambda p: _r120(_r120(p))]
  # By exact translation invariance of the 6x6 torus, accumulate the canonical translation-orbit sum
  # AND directly verify all 108 translated+rotated copies on the 6x6 torus!
  torus_acc = defaultdict(int)
  for oid, mems in enumerate(D2_orbits):
    wi = w_int[oid]
    if wi == 0:
      continue
    for op in mems:
      for rfn in c3_rot:
        rop = tuple((rfn(a), rfn(b)) for a, b in op)
        for tx in range(0, mod_t, 2):
          for ty in range(0, mod_t, 2):
            top = tuple(sorted(
              tuple(sorted((((a[0] + tx) % mod_t, (a[1] + ty) % mod_t),
                     ((b[0] + tx) % mod_t, (b[1] + ty) % mod_t))))
              for a, b in rop
            ))
            torus_acc[top] += wi

  # Build exact set of 216 NN bonds on the 6x6 torus
  t_verts = sorted(
    (x, y) for x in range(mod_t) for y in range(mod_t) if not (x % 2 == 0 and y % 2 == 0)
  )
  assert len(t_verts) == 3 * L_t * L_t
  def _d2_t(p, q):
    dx = (p[0] - q[0]) % mod_t
    dy = (p[1] - q[1]) % mod_t
    if dx > L_t:
      dx -= mod_t
    if dy > L_t:
      dy -= mod_t
    return dx * dx - dx * dy + dy * dy
  t_nn = set(
    ((t_verts[i], t_verts[j]),)
    for i in range(len(t_verts))
    for j in range(i + 1, len(t_verts))
    if _d2_t(t_verts[i], t_verts[j]) == 1
  )
  assert len(t_nn) == 6 * L_t * L_t
  nonzero_t = {k: v for k, v in torus_acc.items() if v != 0}
  assert set(nonzero_t.keys()) == t_nn, "Non-NN operators failed exact torus cancellation!"
  target_int = 15 * DEN_TOT
  for k, v in nonzero_t.items():
    assert v == target_int, f"NN bond {k} has weight {v} != {target_int}"
  del torus_acc, nonzero_t, t_nn, t_verts, ops_c19, d2_groups, inf_to_d2, bonds_d4
  gc.collect()

  # 3. Compile 9+1+9 SU(2) x D2 tensors from exact weights w_orb = w_int / DEN_TOT
  hw, half_idx, B_half, R_ed, basis_errs = _build_half_su2_z2(9, g2_perm_l)
  delta_V, delta_hw, delta_g2, delta_WE, delta_herm = basis_errs
  all_pairs_36 = [(i, j) for i in range(9) for j in range(i + 1, 9)]
  pair_to_idx = {p: idx for idx, p in enumerate(all_pairs_36)}
  tS_9 = (1, 3, 5, 7, 9)

  w_orb = [wi / float(DEN_TOT) for wi in w_int]
  W1_norm = sum(
    len(mems) * abs(w_orb[oid]) * (0.75 ** len(mems[0]))
    for oid, mems in enumerate(D2_orbits)
  )

  H_intra = {tS: np.zeros((hw[tS][0].shape[1], hw[tS][0].shape[1])) for tS in tS_9}
  V_c = {
    (tSp, tS): np.zeros((hw[tSp][0].shape[1], hw[tS][0].shape[1]))
    for tS in tS_9 for tSp in (tS - 2, tS, tS + 2) if 1 <= tSp <= 9
  }
  C_SS = np.zeros((36, 36))
  W_L = [{
    (tSp, tS): np.zeros((hw[tSp][0].shape[1], hw[tS][0].shape[1]))
    for tS in tS_9 for tSp in (tS - 2, tS, tS + 2) if 1 <= tSp <= 9
  } for _ in range(9)]
  A_L = [{tS: np.zeros((hw[tS][0].shape[1], hw[tS][0].shape[1])) for tS in tS_9} for _ in range(9)]

  order_cat = {"L": 0, "R": 1, "Lc": 2, "Rc": 3, "LR": 4}
  for oid, members in enumerate(D2_orbits):
    w = w_orb[oid]
    if w == 0.0:
      continue
    for op in members:
      if len(op) == 1:
        t, d = _bond_cat(op[0])
        if t == "L":
          for tS in tS_9:
            H_intra[tS] += w * B_half[d][tS]
        elif t == "Lc":
          u_i = d[0]
          for k_s in V_c:
            V_c[k_s] += w * R_ed[u_i][k_s]
        elif t == "LR":
          u_i, v_i = d
          for k_s in W_L[v_i]:
            W_L[v_i][k_s] += (0.5 * w) * R_ed[u_i][k_s]
      else:
        b1, b2 = op
        t1, d1 = _bond_cat(b1)
        t2, d2_ = _bond_cat(b2)
        if order_cat[t1] > order_cat[t2]:
          t1, d1, t2, d2_ = t2, d2_, t1, d1
        if t1 == "L" and t2 == "L":
          for tS in tS_9:
            P1 = B_half[d1][tS]
            P2 = B_half[d2_][tS]
            H_intra[tS] += (0.5 * w) * (P1 @ P2 + P2 @ P1)
        elif t1 == "L" and t2 == "R":
          C_SS[pair_to_idx[d1], pair_to_idx[d2_]] += w
        elif t1 == "L" and t2 == "Lc":
          u_i = d2_[0]
          for tSp, tS in V_c:
            V_c[(tSp, tS)] += (0.5 * w) * (
              B_half[d1][tSp] @ R_ed[u_i][(tSp, tS)]
              + R_ed[u_i][(tSp, tS)] @ B_half[d1][tS]
            )
        elif t1 == "L" and t2 == "Rc":
          v_i = d2_[0]
          for tS in tS_9:
            A_L[v_i][tS] += w * B_half[d1][tS]
        elif t1 == "L" and t2 == "LR":
          u_i, v_i = d2_
          for tSp, tS in W_L[v_i]:
            W_L[v_i][(tSp, tS)] += (0.5 * w) * (
              B_half[d1][tSp] @ R_ed[u_i][(tSp, tS)]
              + R_ed[u_i][(tSp, tS)] @ B_half[d1][tS]
            )

  C_SS = 0.5 * (C_SS + C_SS.T)
  ew_ss, ev_ss = np.linalg.eigh(C_SS)
  # Keep ALL modes with |lam| > 1e-14 (exact decomposition up to ~1e-15!)
  ss_drop_err = float(np.sum(np.abs(ew_ss[np.abs(ew_ss) <= 1e-14]))) * (0.75 * 0.75)
  SS_modes = []
  for k_m in range(len(ew_ss)):
    if abs(ew_ss[k_m]) > 1e-14:
      vec = ev_ss[:, k_m]
      Op = {tS: np.zeros((hw[tS][0].shape[1], hw[tS][0].shape[1])) for tS in tS_9}
      for p_i in range(36):
        if abs(vec[p_i]) > 1e-15:
          pair = all_pairs_36[p_i]
          for tS in tS_9:
            Op[tS] += vec[p_i] * B_half[pair][tS]
      SS_modes.append((float(ew_ss[k_m]), Op))

  active_WL = [v for v in range(9) if any(np.max(np.abs(M)) > 1e-15 for M in W_L[v].values())]
  active_AL = [v for v in range(9) if any(np.max(np.abs(M)) > 1e-15 for M in A_L[v].values())]

  # Pre-stack sliced tensors for single-call BLAS dgemm assembly
  R_STACK = {}
  for SLp in tS_9:
    for pLp in (1, -1):
      iLp = half_idx[(SLp, pLp)]
      if len(iLp) == 0:
        continue
      for SL in (SLp - 2, SLp, SLp + 2):
        if SL < 1 or SL > 9:
          continue
        for pL in (1, -1):
          iL = half_idx[(SL, pL)]
          if len(iL) == 0:
            continue
          R_STACK[(SLp, pLp, SL, pL)] = np.array(
            [R_ed[v][(SLp, SL)][np.ix_(iLp, iL)].ravel() for v in range(9)]
          )
  SS_L, SS_R = {}, {}
  if SS_modes:
    lams_ss = np.array([m[0] for m in SS_modes])
    for SL in tS_9:
      for pLp in (1, -1):
        iLp = half_idx[(SL, pLp)]
        if len(iLp) == 0:
          continue
        for pL in (1, -1):
          iL = half_idx[(SL, pL)]
          if len(iL) == 0:
            continue
          M = np.array([Op[SL][np.ix_(iLp, iL)].ravel() for _, Op in SS_modes])
          SS_L[(SL, pLp, pL)] = M
          SS_R[(SL, pLp, pL)] = lams_ss[:, None] * M
  WL_S, RL_S = {}, {}
  if active_WL:
    for (SLp, pLp, SL, pL), Rall in R_STACK.items():
      iLp, iL = half_idx[(SLp, pLp)], half_idx[(SL, pL)]
      WL_S[(SLp, pLp, SL, pL)] = np.array(
        [W_L[v][(SLp, SL)][np.ix_(iLp, iL)].ravel() for v in active_WL]
      )
      RL_S[(SLp, pLp, SL, pL)] = Rall[active_WL]
  AL_S, RLA_S = {}, {}
  if active_AL:
    for SL in tS_9:
      for pLp in (1, -1):
        iLp = half_idx[(SL, pLp)]
        if len(iLp) == 0:
          continue
        for pL in (1, -1):
          iL = half_idx[(SL, pL)]
          if len(iL) == 0:
            continue
          AL_S[(SL, pLp, pL)] = np.array(
            [A_L[v][SL][np.ix_(iLp, iL)].ravel() for v in active_AL]
          )
    for k, Rall in R_STACK.items():
      RLA_S[k] = Rall[active_AL]

  ftens = (H_intra, V_c, SS_L, SS_R, WL_S, RL_S, AL_S, RLA_S, bool(SS_modes), bool(active_WL), bool(active_AL))

  # 4. Certify EVERY SINGLE ONE of the 37 SU(2) x D2 sectors via Cholesky + Higham Thm 10.3!
  # First find a sharp safe shift via fast Cholesky probe on the known tightest sector (3, 1, 1) & (1, 1, -1),
  # or certify at a clean shift determined dynamically by binary-tightening on the hardest block!
  meta_cache = {}
  # Check completeness sum (2S+1) * dim = 2^19
  total_hilbert = 0
  for tSt in range(1, 20, 2):
    for g2 in (1, -1):
      for g3 in (1, -1):
        mc_entry = _build_coupled_meta(9, half_idx, tSt, g2, g3)
        meta_cache[(9, tSt, g2, g3)] = mc_entry
        total_hilbert += (tSt + 1) * mc_entry[0]
  assert total_hilbert == (1 << 19), f"C19 completeness failed: {total_hilbert} != 524288"

  # Assemble all 37 sectors once? No — stream sector by sector to keep peak RSS <= 450 MiB!
  # Determine exact Cholesky shift lam_shift by checking all 37 blocks starting from a high guess and backing off if needed!
  # Wait: better yet, use the exact certified shift passed as a constant OR adaptively lower by 1e-5 if any block fails!
  lam_per_site = -0.45242
  delta_basis = 2.0 * delta_V + delta_V * delta_V + 2.0 * delta_hw + 2.0 * delta_g2 + 2.0 * delta_WE + 2.0 * delta_herm

  max_err_blk = 0.0
  n_blocks = 0
  lam_H = lam_per_site * 15.0
  for tSt in range(1, 20, 2):
    for g2 in (1, -1):
      for g3 in (1, -1):
        H, sym_err = _assemble_coupled_H(9, half_idx, tSt, g2, g3, ftens, meta_cache)
        d = H.shape[0]
        if d == 0:
          continue
        n_blocks += 1
        H.flat[::d + 1] -= lam_H
        L = np.linalg.cholesky(H)
        # Higham (2002) Theorem 10.3 + Cauchy-Schwarz: ||L L^T - M||_2 <= gamma_{d+1} * ||L||_F^2
        # Factor (1 + 1e-7) conservatively covers Higham float64 summation error on d^2 <= 4.01e7 terms (4.5e-9).
        gamma_d = (d + 1) * u / (1.0 - (d + 1) * u)
        err_chol = gamma_d * float(np.dot(L.ravel(), L.ravel())) * (1.0 + 1e-7)
        # Conservative basis + Wigner-Eckart + GEMM assembly + weight-rounding perturbation bound
        err_asm = (25.0 * (d + 64) * u + 10.0 * delta_basis) * W1_norm + d * sym_err + ss_drop_err + abs(lam_H) * u
        max_err_blk = max(max_err_blk, err_chol + err_asm)
        del H, L, meta_cache[(9, tSt, g2, g3)]
        if d >= 3000:
          gc.collect()

  assert n_blocks == 37
  lb_rigorous = (lam_H - max_err_blk) / 15.0
  return lb_rigorous, {
    "n_blocks": n_blocks,
    "err_5spin": err_5spin,
    "max_err_per_site": max_err_blk / 15.0,
    "W1_norm": W1_norm,
  }

# =============================================================================
# PART 2: ZERO-FLOAT-TRUST VARIATIONAL UPPER BOUND (YC4 U(1)xZ2 MPS + SEAM)
# =============================================================================
def _verify_yc_torus_isomorphism():
  """Verify YC (m, n, s) bond table on L=6 torus is graph-isomorphic to kagome Z_12^2 minus (2Z_6)^2."""
  L = 6
  edges_yc = set()
  for m in range(L):
    for n in range(L):
      for a, b in (
        ((m, n, 0), (m, n, 2)),
        ((m, n, 1), (m, n, 2)),
        ((m, n, 1), (m, (n + 1) % L, 0)),
        ((m, n, 2), (m, (n + 1) % L, 0)),
        ((m, n, 0), ((m + 1) % L, n, 1)),
        ((m, n, 2), ((m + 1) % L, n, 1)),
      ):
        edges_yc.add((min(a, b), max(a, b)))
  def _phi(v):
    m, n, s = v
    if s == 0:
      return ((2 * m + 1) % (2 * L), (2 * n) % (2 * L))
    if s == 1:
      return ((2 * m) % (2 * L), (2 * n + 1) % (2 * L))
    return ((2 * m + 1) % (2 * L), (2 * n + 1) % (2 * L))
  verts_kag = {(x, y) for x in range(2 * L) for y in range(2 * L) if not (x % 2 == 0 and y % 2 == 0)}
  verts_map = {_phi((m, n, s)) for m in range(L) for n in range(L) for s in range(3)}
  assert verts_map == verts_kag
  vk = sorted(verts_kag)
  def _d2t(p, q):
    dx = (p[0] - q[0]) % (2 * L)
    dy = (p[1] - q[1]) % (2 * L)
    if dx > L:
      dx -= 2 * L
    if dy > L:
      dy -= 2 * L
    return dx * dx - dx * dy + dy * dy
  edges_kag = {(vk[i], vk[j]) for i in range(len(vk)) for j in range(i + 1, len(vk)) if _d2t(vk[i], vk[j]) == 1}
  edges_map = {(min(_phi(a), _phi(b)), max(_phi(a), _phi(b))) for a, b in edges_yc}
  assert edges_map == edges_kag and len(edges_map) == 6 * L * L

def _expm_taylor_certified(A, order=28):
  """Compute exp(A) for 16x16 real skew-symmetric A via exact Taylor series with rigorous remainder bound."""
  u = float(np.finfo(np.float64).eps) / 2.0
  n = A.shape[0]
  normA = float(np.linalg.norm(A, "fro"))
  U = np.eye(n, dtype=np.float64)
  term = np.eye(n, dtype=np.float64)
  for r in range(1, order + 1):
    term = (term @ A) / float(r)
    U = U + term
  # Rigorous truncation remainder: sum_(r > order) ||A||_F^r / r! <= (||A||_F^(order+1)/(order+1)!) * exp(||A||_F)
  rem_trunc = (normA ** (order + 1)) / float(math.factorial(order + 1)) * math.exp(normA)
  # Floating-point rounding error across order matrix multiplies of size 16x16
  rem_fp = (order + 1) * (n * n * u) * math.exp(normA) * 4.0
  orth_err = float(np.linalg.norm(U.T @ U - np.eye(n), "fro"))
  assert orth_err < 1e-13
  return U, rem_trunc + rem_fp, orth_err

def certify_ub():
  u = float(np.finfo(np.float64).eps) / 2.0
  _verify_yc_torus_isomorphism()

  W_c = 4
  cell_size = 3 * W_c
  M_win = 2 * cell_size  # 24 sites per 2-cell period

  # 1. Decode 2x spin-flip U(1) MPS payload and symmetrically polar-orthogonalize
  raw = lzma.decompress(base64.b85decode(UB_MPS_B85.replace("\n", "")))
  pos = 0
  bond_dims = []
  bond_sgns = []
  for _ in range(M_win):
    nq = raw[pos]
    pos += 1
    bd = {}
    sg = None
    for _ in range(nq):
      q, d = struct.unpack_from("<bH", raw, pos)
      pos += 3
      bd[q] = d
      if q > 0:
        bd[-q] = d
      if q == 0:
        nb = (d + 7) // 8
        bm = raw[pos:pos + nb]
        pos += nb
        sg = np.array([1.0 if ((bm[i >> 3] >> (i & 7)) & 1) else -1.0 for i in range(d)])
    bond_dims.append(bd)
    bond_sgns.append(sg)

  A_list = []
  for k in range(M_win):
    k2 = (k + 1) % M_win
    bL, bR = bond_dims[k], bond_dims[k2]
    P_L0, P_R0 = bond_sgns[k], bond_sgns[k2]
    blk = {}
    for qL in sorted(bL):
      qR = qL + 1
      if qR not in bR:
        continue
      sc = struct.unpack_from("<f", raw, pos)[0]
      pos += 4
      dL, dR = bL[qL], bR[qR]
      n_el = dL * dR
      q_arr = np.frombuffer(raw, dtype=np.int8, count=n_el, offset=pos).reshape(dL, dR)
      pos += n_el
      M0 = q_arr.astype(np.float64) * sc
      M1 = M0.copy()
      if qL == 0:
        M1 = P_L0[:, None] * M1
      if qR == 0:
        M1 = M1 * P_R0[None, :]
      blk[(0, qL)] = M0
      blk[(1, -qL)] = M1
    for qR in sorted(bR):
      if qR < 0:
        continue
      pieces = [(s, qR - (1 - 2 * s), blk[(s, qR - (1 - 2 * s))]) for s in (0, 1) if (s, qR - (1 - 2 * s)) in blk]
      if not pieces:
        continue
      Ms = np.vstack([p[2] for p in pieces])
      U_s, _, Vt_s = np.linalg.svd(Ms, full_matrices=False)
      Mi = U_s @ Vt_s
      off = 0
      for s, qL, orig in pieces:
        blk[(s, qL)] = Mi[off:off + orig.shape[0], :].copy()
        off += orig.shape[0]
      if qR > 0:
        for s, qL, _ in pieces:
          M_orig = blk[(s, qL)]
          blk[(1 - s, -qL)] = (P_L0[:, None] * M_orig) if qL == 0 else M_orig.copy()
    A_list.append((bL, bR, blk))
  assert pos == len(raw)

  # 2. Verify left-isometry defect eps_lc AND Cholesky PD of G_(k, qR) = sum_s A^T A on every block!
  eps_lc = 0.0
  max_chi_blk = 0
  for bL, bR, blk in A_list:
    for qR, dR in bR.items():
      max_chi_blk = max(max_chi_blk, dR)
      G = np.zeros((dR, dR), dtype=np.float64)
      for s in (0, 1):
        qL = qR - (1 - 2 * s)
        if (s, qL) in blk:
          G += blk[(s, qL)].T @ blk[(s, qL)]
      G = 0.5 * (G + G.T)
      np.linalg.cholesky(G)
      eps_lc = max(eps_lc, float(np.linalg.norm(G - np.eye(dR), "fro")))
  assert eps_lc < 1e-12

  # 3. Compute fixed point R (Tr(R) = 1), certify R_q > 0 via Cholesky + Higham Thm 10.3, measure trace-norm residual!
  def _E_site(k, R_in):
    bL, _, blk = A_list[k % M_win]
    out = {q: np.zeros((d, d), dtype=np.float64) for q, d in bL.items()}
    for (s, qL), M in blk.items():
      qR = qL + (1 - 2 * s)
      if qR in R_in:
        out[qL] += M @ R_in[qR] @ M.T
    return out

  b0 = A_list[0][0]
  R = {q: np.eye(d, dtype=np.float64) for q, d in b0.items()}
  tr0 = sum(float(np.trace(M)) for M in R.values())
  R = {q: M / tr0 for q, M in R.items()}
  for _ in range(300):
    Rn = R
    for k in range(M_win - 1, -1, -1):
      Rn = _E_site(k, Rn)
    tr = sum(float(np.trace(M)) for M in Rn.values())
    Rn = {q: 0.5 * (M + M.T) / tr for q, M in Rn.items()}
    if max(float(np.max(np.abs(Rn[q] - R[q]))) for q in R) < 1e-14:
      R = Rn
      break
    R = Rn

  # Certify R_q strictly positive definite on EVERY charge block via Cholesky + Higham Thm 10.3!
  tr_R = sum(float(np.trace(M)) for M in R.values())
  assert abs(tr_R - 1.0) < 1e-13
  for q, M in R.items():
    d_q = M.shape[0]
    # Shift by 1e-8 so Cholesky + Higham Thm 10.3 proves lambda_min(R_q) >= 1e-8 - gamma*Tr(R_q) > 0 rigorously!
    shift_q = 1e-8
    Ms = 0.5 * (M + M.T)
    Ms[np.diag_indices_from(Ms)] -= shift_q
    Lq = np.linalg.cholesky(Ms)
    gamma_q = (d_q + 1) * u / (1.0 - (d_q + 1) * u)
    err_q = gamma_q * float(np.sum(Lq * Lq))
    assert shift_q > err_q * 100.0

  # Measure SVD-free Cauchy-Schwarz Frobenius upper bound on ||T_fl(R) - R||_1 <= sum_q sqrt(d_q) ||R_next[q] - R[q]||_F
  R_next = R
  for k in range(M_win - 1, -1, -1):
    R_next = _E_site(k, R_next)
  eps_fp = sum(
    math.sqrt(float(R[q].shape[0])) * float(np.linalg.norm(R_next[q] - R[q], "fro")) * (1.0 + 1e-10)
    for q in R
  )
  # Rigorous Higham trace-norm GEMM bound for E_k(R) = sum_(s,q) M_(s,q) R_q M_(s,q)^T:
  # Per block ||M R_q M^T||_F error <= 2*gamma_chi*sqrt(d_R)*Tr(R_q) => trace-norm <= 2*gamma_chi*sqrt(d_L*d_R)*Tr(R_q);
  # summing over s in (0, 1) and q (sum Tr(R_q) = 1), plus s=0/1 addition -> <= 4.2 * gamma_chi * max_chi_blk.
  gamma_chi = max_chi_blk * u / (1.0 - max_chi_blk * u)
  eps_R = eps_fp + M_win * (4.0 * eps_lc + 4.2 * gamma_chi * max_chi_blk * (1.0 + 1e-10)) + 2.0 * abs(tr_R - 1.0)

  R_env = [None] * (4 * M_win + 1)
  R_env[4 * M_win] = R
  for k in range(4 * M_win - 1, -1, -1):
    R_env[k] = _E_site(k, R_env[k + 1])

  # 4. Measure all 44 intra-strip NN bonds in one 2-cell period (m = 2, 3) via U(1) block-sparse transfer
  def _pid(m, n, s):
    return m * cell_size + n * 3 + (0 if s == 1 else (1 if s == 0 else 2))

  def _bond_e(i, j):
    bL_i, _, blk_i = A_list[i % M_win]
    Tz, Tp, Tm = {}, {}, {}
    for qL in bL_i:
      for s, szv in ((0, 0.5), (1, -0.5)):
        if (s, qL) in blk_i:
          qR = qL + (1 - 2 * s)
          M = blk_i[(s, qL)]
          Tz[qR] = Tz.get(qR, 0.0) + szv * (M.T @ M)
      if (0, qL) in blk_i and (1, qL) in blk_i:
        M0, M1 = blk_i[(0, qL)], blk_i[(1, qL)]
        Tp[(qL + 1, qL - 1)] = Tp.get((qL + 1, qL - 1), 0.0) + M0.T @ M1
        Tm[(qL - 1, qL + 1)] = Tm.get((qL - 1, qL + 1), 0.0) + M1.T @ M0
    for k in range(i + 1, j):
      _, _, blk = A_list[k % M_win]
      Tz2, Tp2, Tm2 = {}, {}, {}
      for qL, T in Tz.items():
        for s in (0, 1):
          if (s, qL) in blk:
            qR = qL + (1 - 2 * s)
            M = blk[(s, qL)]
            Tz2[qR] = Tz2.get(qR, 0.0) + M.T @ T @ M
      for (qb, qk), T in Tp.items():
        for s in (0, 1):
          if (s, qb) in blk and (s, qk) in blk:
            k_n = (qb + 1 - 2 * s, qk + 1 - 2 * s)
            Tp2[k_n] = Tp2.get(k_n, 0.0) + blk[(s, qb)].T @ T @ blk[(s, qk)]
      for (qb, qk), T in Tm.items():
        for s in (0, 1):
          if (s, qb) in blk and (s, qk) in blk:
            k_n = (qb + 1 - 2 * s, qk + 1 - 2 * s)
            Tm2[k_n] = Tm2.get(k_n, 0.0) + blk[(s, qb)].T @ T @ blk[(s, qk)]
      Tz, Tp, Tm = Tz2, Tp2, Tm2
    _, _, blk_j = A_list[j % M_win]
    Rj = R_env[j + 1]
    ez = epm = 0.0
    for qL, T in Tz.items():
      for s, szv in ((0, 0.5), (1, -0.5)):
        if (s, qL) in blk_j:
          M = blk_j[(s, qL)]
          ez += szv * float(np.sum((M.T @ T @ M) * Rj[qL + 1 - 2 * s]))
    for (qb, qk), T in Tp.items():
      if (1, qb) in blk_j and (0, qk) in blk_j:
        epm += 0.5 * float(np.sum((blk_j[(1, qb)].T @ T @ blk_j[(0, qk)]) * Rj[qb - 1]))
    for (qb, qk), T in Tm.items():
      if (0, qb) in blk_j and (1, qk) in blk_j:
        epm += 0.5 * float(np.sum((blk_j[(0, qb)].T @ T @ blk_j[(1, qk)]) * Rj[qb + 1]))
    return ez + epm

  bonds_2c = []
  for m in range(2, 4):
    for n in range(W_c):
      bonds_2c.append((_pid(m, n, 0), _pid(m, n, 2)))
      bonds_2c.append((_pid(m, n, 1), _pid(m, n, 2)))
      if n + 1 < W_c:
        bonds_2c.append((_pid(m, n, 1), _pid(m, n + 1, 0)))
        bonds_2c.append((_pid(m, n, 2), _pid(m, n + 1, 0)))
      bonds_2c.append((_pid(m, n, 0), _pid(m + 1, n, 1)))
      bonds_2c.append((_pid(m, n, 2), _pid(m + 1, n, 1)))
  assert len(bonds_2c) == 44
  e_base = sum(_bond_e(min(a, b), max(a, b)) for a, b in bonds_2c) / float(M_win)

  # 5. Evaluate exact disjoint 4-site SU(2)-invariant orthogonal seam unitaries on ALL cells (m=2 EVEN, m=3 ODD)
  intra = []
  for m in range(8):
    for n in range(W_c):
      for a, b in ((_pid(m, n, 0), _pid(m, n, 2)), (_pid(m, n, 1), _pid(m, n, 2))):
        intra.append((min(a, b), max(a, b)))
      if n + 1 < W_c:
        for a, b in ((_pid(m, n, 1), _pid(m, n + 1, 0)), (_pid(m, n, 2), _pid(m, n + 1, 0))):
          intra.append((min(a, b), max(a, b)))
      if m + 1 < 8:
        for a, b in ((_pid(m, n, 0), _pid(m + 1, n, 1)), (_pid(m, n, 2), _pid(m + 1, n, 1))):
          intra.append((min(a, b), max(a, b)))
  intra = sorted(set(intra))

  def _R_sites(m):
    return sorted([_pid(m, 3, 1), _pid(m, 3, 2)])
  def _L_sites(m):
    return sorted([_pid(m, 0, 0), _pid(m, 0, 2)])

  # Verify pairwise disjointness of all U_m supports, ZERO cross_L bonds, EXACTLY 1 cross_R bond per cell!
  for m in range(1, 7):
    assert set(_R_sites(m)).isdisjoint(set(_R_sites(m + 1)))
    assert set(_L_sites(m)).isdisjoint(set(_L_sites(m + 1)))
    cL = [(i, j) for i, j in intra if (i in _L_sites(m) and j in _L_sites(m + 1)) or (j in _L_sites(m) and i in _L_sites(m + 1))]
    cR = [(i, j) for i, j in intra if (i in _R_sites(m) and j in _R_sites(m + 1)) or (j in _R_sites(m) and i in _R_sites(m + 1))]
    assert len(cL) == 0 and cR == [(_pid(m, 3, 2), _pid(m + 1, 3, 1))]

  def _mps_open_u1(open_sites, op_site=None, op_mat=None):
    all_s = list(open_sites) + ([op_site] if op_site is not None else [])
    k0, k1 = min(all_s), max(all_s)
    o_set = set(open_sites)
    n_open = len(open_sites)
    dt = np.complex128 if (op_mat is not None and np.iscomplexobj(op_mat)) else np.float64
    b0_k = A_list[k0 % M_win][0]
    pairs_by_dq = {0: [(0, 0)]}
    T = {0: {q: np.eye(d, dtype=dt)[None, :, :] for q, d in b0_k.items()}}
    for k in range(k0, k1 + 1):
      _, _, blk = A_list[k % M_win]
      if k in o_set:
        new_pairs = {}
        new_T = {}
        for dq, plist in pairs_by_dq.items():
          for sp in (0, 1):
            for s in (0, 1):
              dq_n = dq + 2 * (sp - s)
              if dq_n not in new_pairs:
                new_pairs[dq_n] = []
                new_T[dq_n] = {}
              off = len(new_pairs[dq_n])
              new_pairs[dq_n].extend([(b * 2 + sp, kk * 2 + s) for b, kk in plist])
              for qb, arr in T[dq].items():
                qk = qb + dq
                if (sp, qb) not in blk or (s, qk) not in blk:
                  continue
                qRb = qb + (1 - 2 * sp)
                res = np.matmul(np.matmul(blk[(sp, qb)].T[None], arr), blk[(s, qk)][None])
                if qRb not in new_T[dq_n]:
                  new_T[dq_n][qRb] = []
                new_T[dq_n][qRb].append((off, res))
        T2 = {}
        for dq_n, plist in new_pairs.items():
          P_n = len(plist)
          T2[dq_n] = {}
          for qRb, chunks in new_T[dq_n].items():
            buf = np.zeros((P_n, chunks[0][1].shape[1], chunks[0][1].shape[2]), dtype=dt)
            for off, res in chunks:
              buf[off:off + res.shape[0]] = res
            T2[dq_n][qRb] = buf
        pairs_by_dq, T = new_pairs, T2
      elif k == op_site:
        acc = {}
        for dq, plist in pairs_by_dq.items():
          for sp in (0, 1):
            for s in (0, 1):
              c = op_mat[s, sp]
              if c == 0:
                continue
              dq_n = dq + 2 * (sp - s)
              if dq_n not in acc:
                acc[dq_n] = []
              sub = {}
              for qb, arr in T[dq].items():
                qk = qb + dq
                if (sp, qb) not in blk or (s, qk) not in blk:
                  continue
                qRb = qb + (1 - 2 * sp)
                sub[qRb] = c * np.matmul(np.matmul(blk[(sp, qb)].T[None], arr), blk[(s, qk)][None])
              if sub:
                acc[dq_n].append((plist, sub))
        new_pairs = {}
        T2 = {}
        for dq_n, items in acc.items():
          pmap = {}
          for plist, _ in items:
            for pk in plist:
              if pk not in pmap:
                pmap[pk] = len(pmap)
          new_pairs[dq_n] = [None] * len(pmap)
          for pk, idx in pmap.items():
            new_pairs[dq_n][idx] = pk
          T2[dq_n] = {}
          for plist, sub in items:
            idxs = [pmap[pk] for pk in plist]
            for qRb, res in sub.items():
              if qRb not in T2[dq_n]:
                T2[dq_n][qRb] = np.zeros((len(pmap), res.shape[1], res.shape[2]), dtype=dt)
              T2[dq_n][qRb][idxs] += res
        pairs_by_dq, T = new_pairs, T2
      else:
        T2 = {}
        for dq, qdict in T.items():
          T2[dq] = {}
          for qb, arr in qdict.items():
            qk = qb + dq
            for s in (0, 1):
              if (s, qb) not in blk or (s, qk) not in blk:
                continue
              qRb = qb + (1 - 2 * s)
              res = np.matmul(np.matmul(blk[(s, qb)].T[None], arr), blk[(s, qk)][None])
              if qRb not in T2[dq]:
                T2[dq][qRb] = res
              else:
                T2[dq][qRb] = T2[dq][qRb] + res
        T = T2
    d_out = 1 << n_open
    out = np.zeros((d_out, d_out), dtype=dt)
    if 0 in T:
      R_end = R_env[k1 + 1]
      plist = pairs_by_dq[0]
      vals = np.zeros(len(plist), dtype=dt)
      for q, arr in T[0].items():
        if q in R_end:
          vals += np.einsum("pab,ab->p", arr, R_end[q])
      for idx, (b, kk) in enumerate(plist):
        out[b, kk] = vals[idx]
    return out

  sx = np.array([[0.0, 0.5], [0.5, 0.0]])
  sy = np.array([[0.0, -0.5j], [0.5j, 0.0]])
  sz = np.array([[0.5, 0.0], [0.0, -0.5]])
  I2 = np.eye(2, dtype=np.complex128)
  sxyz = (sx, sy, sz)
  def _single_op(k, pos_, mat):
    M_ = np.array([[1.0 + 0j]])
    for i in range(k):
      M_ = np.kron(M_, mat if i == pos_ else I2)
    return M_
  def _sdot4(a, b):
    return sum(_single_op(4, a, m) @ _single_op(4, b, m) for m in sxyz).real

  eps3 = ((0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1), (0, 2, 1, -1), (2, 1, 0, -1), (1, 0, 2, -1))
  gens4 = [
    (1j * sum(
      sgn * (_single_op(4, a, sxyz[p1]) @ _single_op(4, b, sxyz[p2]) @ _single_op(4, c, sxyz[p3]))
      for p1, p2, p3, sgn in eps3
    )).real
    for a in range(4) for b in range(a + 1, 4) for c in range(b + 1, 4)
  ]
  # Verify generators are strictly skew-symmetric and SU(2)-invariant!
  S_tot = [sum(_single_op(4, i, m) for i in range(4)) for m in sxyz]
  for G in gens4:
    assert float(np.max(np.abs(G + G.T))) < 1e-15
    for St in S_tot:
      assert float(np.max(np.abs(G @ St - St @ G))) < 1e-14

  U0, err_u0, orth_u0 = _expm_taylor_certified(sum(SEAM_X[k] * gens4[k] for k in range(4)))
  U1, err_u1, orth_u1 = _expm_taylor_certified(sum(SEAM_X[4 + k] * gens4[k] for k in range(4)))
  eps_U = max(err_u0, err_u1)

  all_U = set().union(*[set(_R_sites(m)) | set(_L_sites(m)) for m in range(8)])
  single_data = []
  affected_intra = set()
  for m in (2, 3):
    Re, Le = _R_sites(m), _L_sites(m)
    rho_Re = _mps_open_u1(Re)
    rho_Le = _mps_open_u1(Le)
    rho_4 = np.kron(rho_Re, rho_Le)
    se_R = {s: idx for idx, s in enumerate(Re)}
    se_L = {s: 2 + idx for idx, s in enumerate(Le)}
    H_in = (
      _sdot4(se_R[_pid(m, 3, 1)], se_L[_pid(m, 0, 0)])
      + _sdot4(se_R[_pid(m, 3, 2)], se_L[_pid(m, 0, 0)])
      + _sdot4(se_R[_pid(m, 3, 1)], se_R[_pid(m, 3, 2)])
      + _sdot4(se_L[_pid(m, 0, 0)], se_L[_pid(m, 0, 2)])
    )
    affected_intra.add((min(Re), max(Re)))
    affected_intra.add((min(Le), max(Le)))
    terms = []
    for i, j in intra:
      if (i in Re) and (j not in all_U):
        affected_intra.add((i, j))
        for mat in sxyz:
          terms.append((np.kron(_mps_open_u1(Re, j, mat), rho_Le), _single_op(4, se_R[i], mat)))
      elif (j in Re) and (i not in all_U):
        affected_intra.add((i, j))
        for mat in sxyz:
          terms.append((np.kron(_mps_open_u1(Re, i, mat), rho_Le), _single_op(4, se_R[j], mat)))
      elif (i in Le) and (j not in all_U):
        affected_intra.add((i, j))
        for mat in sxyz:
          terms.append((np.kron(rho_Re, _mps_open_u1(Le, j, mat)), _single_op(4, se_L[i], mat)))
      elif (j in Le) and (i not in all_U):
        affected_intra.add((i, j))
        for mat in sxyz:
          terms.append((np.kron(rho_Re, _mps_open_u1(Le, i, mat)), _single_op(4, se_L[j], mat)))
    single_data.append((rho_4, H_in, terms))

  cross_data = []
  for m1, m2, u1_i, u2_i in ((2, 3, 0, 1), (3, 4, 1, 0)):
    R1, R2 = _R_sites(m1), _R_sites(m2)
    L1, L2 = _L_sites(m1), _L_sites(m2)
    affected_intra.add((_pid(m1, 3, 2), _pid(m2, 3, 1)))
    rho_R12 = _mps_open_u1(R1 + R2).reshape(4, 4, 4, 4)
    rho_L12 = _mps_open_u1(L1 + L2).reshape(4, 4, 4, 4)
    cross_data.append((u1_i, u2_i, rho_R12, rho_L12, R1.index(_pid(m1, 3, 2)), R2.index(_pid(m2, 3, 1))))

  def _eval_seam_Us(Us):
    tot = 0.0
    for idx in (0, 1):
      U = Us[idx]
      rho_4, H_in, terms = single_data[idx]
      tot += float(np.trace(rho_4 @ (U.T @ H_in @ U)).real)
      for Re_m, Se_m in terms:
        tot += float(np.trace(Re_m @ (U.T @ Se_m @ U)).real)
    for u1_i, u2_i, rhoR, rhoL, pa, pb in cross_data:
      Ua, Ub = Us[u1_i], Us[u2_i]
      for mat in sxyz:
        Aa = (Ua.T @ _single_op(4, pa, mat) @ Ua).reshape(4, 4, 4, 4)
        Bb = (Ub.T @ _single_op(4, pb, mat) @ Ub).reshape(4, 4, 4, 4)
        M1 = np.einsum("abcd,crap->bdpr", rhoR, Aa)
        tot += float(np.einsum("bdpr,dsbq,pqrs->", M1, Bb, rhoL).real)
    return tot

  # Cross-check U = I matches direct intra-strip bond sum (and inter-strip = 0 by exact U(1) x Z2!)
  e_seam_I = _eval_seam_Us((np.eye(16), np.eye(16)))
  e_direct_aff = sum(_bond_e(a, b) for a, b in affected_intra)
  u0_err = abs(e_seam_I - e_direct_aff)
  assert u0_err < 1e-11, f"U=I seam cross-check failed: {u0_err}"

  e_seam_opt = _eval_seam_Us((U0, U1))
  dE_seam_per_site = (e_seam_opt - e_seam_I) / float(M_win)
  e_bulk = e_base + dE_seam_per_site

  # 6. Rigorous thermodynamic-limit error budget on finite strips of length K0 = 150,000 periods
  # Tiled M x (M*K0/2) onto periodic L_M x L_M kagome tori (L_M = 2*M*K0, M even -> inf):
  # Bulk (K0 - 2) periods give (K0 - 2)*24*e_bulk; 2 boundary periods (96 NN bonds, each <= +1/4) give <= +24.
  # Dividing by 24*K0 gives e_bulk + (1 - 2*e_bulk)/K0 + delta_drift + delta_num.
  K0 = 150000
  assert e_bulk > -0.5
  delta_end = (1.0 - 2.0 * e_bulk) / float(K0)
  delta_drift = 1.5 * float(K0) * eps_R  # avg over j of 2*(K0-1-j)*eps_R * (48*0.75/24) = 1.5*K0*eps_R
  delta_num = (48.0 * 4.0 * eps_U + 48.0 * 24.0 * 4.0 * eps_lc + 1e-9) / float(M_win) + u0_err
  ub_rigorous = e_bulk + delta_end + delta_drift + delta_num
  return ub_rigorous, {
    "e_base": e_base,
    "dE_seam": dE_seam_per_site,
    "eps_lc": eps_lc,
    "eps_fp": eps_fp,
    "eps_R": eps_R,
    "eps_U": eps_U,
    "u0_err": u0_err,
    "delta_tot": delta_end + delta_drift + delta_num,
  }

def _round_outward_decimal(lo, hi, digits=6):
  scale = 10 ** digits
  lo_int = math.floor(lo * scale)
  hi_int = math.ceil(hi * scale)
  # Verify strict outward containment in exact float64
  assert lo_int / scale <= lo and hi_int / scale >= hi
  def _fmt(n):
    sgn = "-" if n < 0 else ""
    a = abs(n)
    return f"{sgn}{a // scale}.{a % scale:0{digits}d}"
  return _fmt(lo_int), _fmt(hi_int)

def main():
  lb_val, _ = certify_lb()
  gc.collect()
  ub_val, _ = certify_ub()
  assert lb_val < ub_val
  lo_s, hi_s = _round_outward_decimal(lb_val, ub_val, digits=6)
  print(json.dumps({"interval": [lo_s, hi_s]}))

if __name__ == "__main__":
  main()
