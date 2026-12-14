#!/usr/bin/env python3
"""
Certified upper bound on the dimer-phase boundary g_d of the spin-1/2
Shastry-Sutherland model:
  H(g) = sum_{dimers} S_i . S_j + g * sum_{square} S_i . S_j,   S_i^2 = 3/4.

Method:
  1. Tile the infinite Shastry-Sutherland lattice Z^2 periodically by translates
     of the open rectangular cluster C = {1, ..., 100} x {0, ..., 5} (W = 6,
     L = 100, N = 600 sites). Because both 6 and 100 are even, translates by
     (100*a, 6*b) preserve the 2x2 dimer unit cell identically and partition Z^2.
  2. Define an explicit exact dyadic Matrix Product State (MPS) |Psi> on C of
     bond dimension chi = 48 by repeating a left-canonical 2-column (12-site)
     bulk unit cell 50 times and capping both ends with an explicit boundary
     vector v_cap. Every entry of every MPS tensor is an exact dyadic rational
     (bit-exact in IEEE-754 binary64).
  3. Placing independently SU(2)-twirled copies of |Psi><Psi| / <Psi|Psi> on
     every tile C + (100*a, 6*b) sets all inter-cluster bond expectations to 0
     identically while preserving all intra-cluster expectations, proving:
       e_0(g) <= (<Psi| H_dimer |Psi> + g * <Psi| H_sq |Psi>) / (600 * <Psi|Psi>).
  4. Certify Z = <Psi|Psi>, E_dimer = <Psi|H_dimer|Psi>, and E_sq = <Psi|H_sq|Psi>
     rigorously via Cauchy-Schwarz spectral-norm (for left environments) and
     dual trace-norm (for right environments) propagation of Higham IEEE-754
     matrix-multiplication rounding errors:
       ||E_k(X)||_2 <= c_k ||X||_2  and  ||E_k^*(Y)||_1 <= c_k ||Y||_1
     where c_k = ||M_{k,0}^T M_{k,0} + M_{k,1}^T M_{k,1}||_2 <= 1 + ||D_k||_F
     is bounded rigorously in exact int64/Frobenius arithmetic (~1.002 per site),
     completely eliminating interval wrapping across all 600 sites!
  5. Verify in exact `fractions.Fraction` arithmetic that e_0(0.702) < -3/8,
     proving g_d <= 0.702 < 0.7050.

Lower bound:
  g_d >= 1/2 (Shastry and Sutherland 1981).

Output:
  Prints {"interval": ["1/2", "0.702"]} on the last line of stdout.
"""

import base64
from fractions import Fraction
import json
import math
import sys
import zlib
import numpy as np


CHI = 48
W_WIDTH = 6
CELL_LEN = 12
N_REPS = 50
SCALE_BITS = 12

MPS_BLOB = (
    "c-m~d2b5IB_P)LAbWZ?=G~}Ff1|_RxQ4te@Ac!I&h=_uSpdyN*h!RvpQNSDsil71pBnTo%RC17<^DwEqPwnri8t?txZ>|5#nwg&N"
    "b1Llc?sxC1I#D~JaEgr89{Pfmkvl{+pX||8c|)qo1#_32(<2&@B-yIx^@OI2)dCXN{8C&ZVkC{9fO~TJengJhvNkG}<f3lYOzon#"
    "NkQpiTgvWWY2vf!O|el~6Ow<>9Lb=~COY4&w>2V%bc?o;a#CJil5N^jjg*$I(nt$SN6FS}B&7HKT1)E6dpa@bsDpK*9*_?Dni(f+"
    "w70&gB{Z%vvrT8ERfvs?WavR1V2YU4vP>qKo~D8<)g;<{TCLupY0PAfj?=$&xK@`6^x(cMqs`XUdZQd={1v2@U1~S$B0F53WZsqe"
    "WT8H2o5~w09n!AQ{%cal?w8Rr%j}XDkc%?fuk@Tgrge}?FPVWf&dV$EkgQihVj@|3nO+WRL_;kvYt1ySd&FLnUV4KqCx>i*Q{ApJ"
    "#iJ7TvbRSE$#?oeVoJ(Swsmxi&eMamRA25frKO&H!yL-WIy6yOYS3;V`J|NmrDOF2`%Uu7@OAs8E|vk>(!}*^t**;;ovk6o^)BfW"
    "e@|+J`DB{ymi&gPmHbrXw#W~rzT9gUXbEQYt2URZdO;u5<+cc~zLPIxGO{bcSR-;sSIU$6OMIR#k)4``)@Im8WPrr<bu8i`c~MT7"
    "A&JyP1<BQqb$`~#V5f951Eq1;8hz*JAw8fc=|`ka@UB*pYl1BKj$XvukwMQbk>wnF0a=ceJLNtptVeaA=GyY|s!o&}^$&T}L^LVr"
    "9BVIABs;n~tDUwA_ULh~7p#}wNabZ2VV+_%hx8@>+o4ruAG(QR0XNEZve%|1-)@)NpESw5Vh0Aj<Xg?J?U-du+hTjC%s@Sgt<AH4"
    "r7VkfPo5IJ&i-wGw@oAW$zCmOo|LtArd%UdQq2}!D{tsTy&vty=`kG(uE`wcL<-4|eAdsL*1o}c8`I+Qm}KgH{Y7_b4YR-$m$}-}"
    "q-8FMmJF8J=k;P_m9&*qq;|7BqOGKuWQ6ZC_Uo<Mw)!&iQhcHSzIj}SN|~SlW7%MT(RCU(x9BHGE(s4zXg%q!dt?%0C@JT)x80>n"
    "c-2s<UVbj9C`Dz6J}c$41-{!GuiB$OVI99|6%pS<gf_A?MaD=8xvcGVhA!1{az!Ud6i>gbJLQPnBF$tw`dY0+O|G`n>vgOtY`SS?"
    "c8Tz58Flqu`6IrAYszUE&C=)5V?jC1*qw(JVqW|7VYxOaCu6iR`peat#`S+5{VdQ;vPGw2txJ(b0WF4wb<iJ-30{uP&}FhQUNzjO"
    "KV{r$W&|^2lD=wJ2m5sdGk>1e1G$Pf9Mqe%QREIStE;rXJgUc~6?X75{m1!qvaZ+9^eOx&V7?c0H}6N~`7qT?mEFi=yMAK>`%~B?"
    "sf}()OG(-rPByP|cOm5I@F9*Lw3ZUuow3!H+x30Er)U%Dgy!PfR0e56p8>ZX#J`JhPh}+jkG2obMR#jC$uZ~E=pV5?=EkIc;a55N"
    "ldI-#(nX-?C|b`#0#SVUJ?Vva4o9O|`ik7I<Mmqfm&@lDbdBDkhqW6cO`^YjTADkWNMD;7?<rf&v-YBP56eWB*dO#8vn_F7f!kBo"
    "NF8MRAoI;n8*xzTm^L$Shcm(VJ7g%bSY`*vC+f7HjJ$U-gG^otJ)A~&=~6^G;8lb40p=3dZdgVed7rDVniA$`8GXs(v2UvLUgu+i"
    "hEHn-?FG_Et_RO&WBV)7P8uTs`MAHCx73o%?+UWJsI8;ZOavL+%rz^pvZj&J`jMua%8`Ebyr94v$sZ?Nbg{@V9pqahlOru;9B4d5"
    "zSd4=sdiv)A=21N`;{5rdc8`^7RlC;ml^q{SXFsjTB7}N`nJgo)9fZJ`?3_yX|6vf_lgfm4VZ5hBi*56bY4)_4n<b&WTuXi!L<CT"
    "I{&C{Uz4BEMls|t*1jhvxh4l$WrAl3W>^@Da#m;=$$7k}lpIBt)#Wf&w$OeWJem_Tb<9BXhgOrjoGqD4wq-EZWMftC>t>y4hsX#t"
    "kkGhYZ661{%6YpzLu*;g?FwxdMbekGAild*D|)SF(@Q(ONoFRx<=$f#B+4N5rO2Rzy=?Q_3U<0I@a>nCd!)AB$d!t$Gvqh93yCKa"
    "Im$@H&p(+vPiTzsB(SqxdYb<7fr}}yfCuFfDG(hWbWU8h_0i~3`-eRj?`S)Mw{L~6{aj+wTKRy#4VnL7O~MW?G3sor?gFteAD^6I"
    "%n>wW(SJ)~>?!YoxybEP>}Wfh=^j1JtO_xz{N`cXDy$UwL9R=<_ETk^-mSHzjkZ!3A5KWjhO}K6%Payug&=T<eMk76Dh=dk{M+>|"
    "w02(0z#O*fD%qa62^n5P{Q1<}8brbHjOd*SXT66tYL38xJ|@y1)w|^t#{a%CAbABatO8OBiH)U^R6F=kbs39q?<0;Uz=z9>VvVlF"
    "9?I(g8OXdUCsylYpj}k@1=DFoh%K-iu4$=<dA~opZ74a~&RzmvFB2CVfbW;keSWZIKe0lw(NyMDkjNQDCgs5VWz49sDX1^$KD_p2"
    "`O20tYveuGyf|yzp-;<r{hc{SX{$D`e!)76ieokbe&?e2MX<^0@34hSctjFcI$XP=HL#hB%;*v^>MA`}GxwP<<pvP-fE96F6vlg}"
    "={Jlumn$B}(<fjFCE<E0SV=yvX@oshLM{nfnLtb~&DfpiT4r(rdFCV9M(O<zZD0@J17Bzj`?yW^{<TvUYE3!Io!F<oMT9)W70HY&"
    "2YWxL+rYmwu%{eGTO9j{qsM&mH}{A<VV6Z3W*>_*HXVZR`ScdBWuSJE(fICu+2rki7T#Z8HZvC0Q`!uk@iv-G#!D}0Bie~$Rr|5|"
    "!+3laBR|Q^Qt{~wzPp(DwqWwely>H>$TZVet|K;Xw0Fym@;Lr9&bOa|^lu=xoM(Ky^n3JqJz7h}uX1QLidLP~7Ggd}Y2QV>a!Aa1"
    "e-73*MgsFu@;AYXaHtlA&pxd0%CoxJ-X|NtJlB32k!&e89i^vlbOGM53&xUPR?u2?u=_)FmxGj!Yj^LBTai^7?c+)Cs7LI*K}IY+"
    "oE9B!=F?V+eN!vJz=wggjeYxTbgwS<y2{m5^AYXjlLw@vJcqO_GK$LQ@b5CR2-&m%)n<T~CBeHx$g8FPVwxsCHTgA2{?O#e`<fZA"
    "BHx3(Z|Q9P#JAr7d|n4u??#LL@y7#j$njXqt&Cz0egCOnX?whB66kc1dp<#0#d+oIcZ4+4(A<CrypP?sWLD|1!R98Av98vYk9_;b"
    "XyL4u<(`T#(d*<6bzW8mrg4lmCL_C!e5N`|drLL!^)N9ahJ9Idv7RiYD2(@<DW3hXt*3X$l=yTa`Z%<=L+AVU1+PAVuUpS14NR;c"
    "qmRl5rXdzzp7uldMisEZV*d_N^W$;n@I1$B3vx#}{`;G`UW5bBigl&+&p@s>?KbOLFD{L_I|jEX3=`P|dVEcOazuwBuLj&%96MNr"
    "Mt&p@I)JxsBhR=1Hb+5^bZny$cCid?oX`YA+>$j&OY1cJD8sCexb}}Dhcf&<O^(tE`6yQN4}R%*#|6gqq>dp%oCIMX5~rm~^l%RL"
    "oX#u-KWT;x=YuFs&3@ZO>Y7rrAl@ZjFKKOx5B#)$5Q!DQnlsQ)4`N0sMs*x7t%X;wkxW}z?xfF9X5uABd36MdHALf0u%eobp@~cd"
    "AATSLt<nx*7c^R1_Jpew1AKf*5ogVDb$P-iWa9kQcwU?fGdPdcxHxlB|3P-=v0aCESGdYDo;dS7O+>HZq8KvzQQPVwc`rMj)6?_}"
    "-^>xu2b0m*3DE7*zn))_cwZ7(AJ*-l8QGe-mYnoSMmU)3Cc{Bb>2<KbBysssBQWX`oUb_=_)4o{0WZn-vNy3gan{?9<L?>xYOXr8"
    "JmX_y2JM&kmhzN*Bh95Ee7!NA?Qp-P$9)%p^U$*jmOPf+XaupluM{R<+hT4t>w<5iqvNjqKpaB|kcLIBnY3@2Q314&%zL-U&B*FY"
    "tnmif;5kD!pSqY4;~po`;_?g9>!gE-U+Hq*o<j%4Z52BwabHs2_ygjIlV>0<SI+Qvx~wM^+bGNE;~;7l?DP=7>+!y;5xATpRQHn~"
    "|M{8>w1|v^0qxg1W`XShPTm;~^X=!y4r9#NS>yrD^07P3Gy4GD7biMZHie`o))XVhacJ0_D}U8Cd|C|)YD?}_gjdDEnG{Cz5B~9y"
    "-Y0`#gn9AtJkm~MR0)u!89dH#=Mk>m!~d1I&T*u_(SIN8C_ji=fY`eYIqqSusboC2N=-vNv!^8jPkfg+o=<<X{j`|ZZytw=FgnM{"
    "E--_FjL+F;3S)QZUz8a|eY7mZJ4Nt{0^)LuLfo5-MDCO4WTPIpXZiFaGVS;A=fbq!```8pVG$QVpBP$mkt*arVdll)GY5(E=ZOf7"
    "K#H50V-uutj<MGgmvyD_`*SRKJ)?WTPBPn(><)5|2jr~%P?L4crKn9q4&{hhKgz?jTH5FPRbl>><v#1G3<sG}s4kvVWu{J3mt2KI"
    "U0y4a@Hs#!86a6<A=95L*22%n;vZ$?c6l6sFJ9=l{AG)pbLNWuKD<a<adh@E9J?WwScKMYVtz-Fd>e5b?mQ^vEORUE$3XU>;8zj6"
    "tQ}GOn76&f<Rcx?bU#Vg66Qx;S#YS1O_a3b%t9>;e_l#ldQxr(A2q6fp~bj9g!EsKF4%Ad=_SkQV~{vD=&U0S@B30=<|Yf-U5mAr"
    "gx$<0iu|GX>nC=-wy@7$IUDYbuLLEJ**3)Hr)00Z7BmQsddo_MV<faV))a`dnt$kJ8x}qjJ4j(pyTF|RjQ5W)m+K6zm*?}Pc=lab"
    "M%h@7T@K=O(R<~KtVUo<f@rtZ-X)chNdqKxhl%MG&tIOf$=+I>S6u+rquf81+^3*)A=kJSwi*?OFme2_5t-gjJ5H9%wejJ>Z{{6S"
    "8@+v)Jw{*AlZm#G>0#GMCZqYw{!U~Zq2KD4wg55oA5Au?$Ty)!Jo`AWeTWOk?c31?@(4)LfgEf$^Bkt{=mxTlEL|OBN4rUP<8s+&"
    "^<vIxb1M2zuqtU#&_eQ=HjHUK*xXWEGtL@P$qdHI?nAb5@8MZ+%3N4aFIy|N1Isk>st%RG_B&aE6=mvy@K3GpqkMHKnbtrYF7C3I"
    "%$?GM{;rYUdIdcXW1O3HcbJ0J6A6*<Ui{18%@^%vto~kk&0dFWobQ~#ZfnXDGD$v$4W86PW}c4F&*-J0{+2n}th1A1l_PHkrEO_+"
    ")z8GSmbiI=EXQHpa(UXi8s>3*-Xm>_43;I*-n<$AjZFMo^xhUE|DEgZmz(4`GJHsD!uBWPQO7kBZp*qYcq?gXw0+{+@JX$KREkO`"
    "`!|R-5NR*cPi;B$_kz3v+F0yeq!rPt8gh?C>wt6r=zN)?-AqYoOWQT@peN-cIb(NYfoG8AWa8H!VMT3}R3?}dq!p-Sj>?>PSs4<$"
    "Gay>(v*^1xBP>9VE@C8u5rw6vzG9w@RFb~@e~bL7h4G~>$TAlU>`2}^P)^H(v|d5KLz*XLnEfi8ob;gV4j#&Q!nQ;M6?H?rKi>7F"
    "?6sNtnf!(v6ip=4dSjU{-NO7b3NG}!_LLdS>L#$*Rj(@P7Im3iM;L7hQ-xTTf=9iC_a8Gw@ts>EBd>JP-Q@9iYVG6;@V@65_m}b|"
    "*}CJ=r_|k1TUzUQ`pMDD{O1@%9cj<#i}79qB62^h{s8z{4MZx41*OOnNiPvgt0zXqM<kv}9v^)<F*3P$Vw_!Qrr73^9+oi^@i-Sz"
    "izA_`S}n3F*ovLiz~+j{9DLz@W|xJgu7VV|!cSizill%vS$JoDscAQbJ)~%4p*D=wicb&bMzig>%pF+vQSfJ~ofGX~9Ht-lSyc*X"
    "_8s`}8=P)CmNEhh-pzPJu;Vk>QgwMl=hF6dNYG(O9c;0##Uq2m@jhl-;<M<VsjnoP<W_QxtrONJ)|ay@6XJ8f63BD0&M}|awV+cq"
    "WZDi+xk-NlOV5JeMdb!Obf@R4g+P;Rd@Ws;<jw_WH<DMb(U#^lQ!3Uh<$C!d{5DoMGFM9`UkO~r$cSSzxq3xD4(G=qoMtcWX6r<<"
    "q?O1aALA{E*PKwthE5}~EA)5?U%T5ZjsC7Bi378-#dl?I^oHoZaDdd*Amw4{8}yEiOAYYYWbSW|bsPzwk8A{i=jk?Stb2(|eSAfs"
    "f#lUu&Vj}2)G_;zo=Rd(vuL**SaZc*W`t>4Pe;Zg*ku!wE{7xOnftSfkY`-<^)VMC?k2_+<lDtKmmweW@pqNDO63Kg2~8%COl8i="
    ";;JQ?zTPF=q0H3PQ7`&P>G*%HukCHjX%*ZMG?W8&9uc~PJcx&n*I(ps+m@^L`}QBy^+f-n*p$dC`U$Vk^Id?p%8AQJb3BVW>$#iD"
    "BTLcmWwdA+Pm{zyxpVDVEf(1dlAR!fyrQLo)_U4B2pYrT-B(q~=B}=0h|VP6d{4TO*&oA#&Uu!Y%^gXMHijgNFiThGQg0=Ww=R>S"
    "(b1-_Z4)^Q&JNXO7Pgj>Y95fb!AdaAwI9O%y2)W#Webrr4J7)lwPndo($KQ2lBDC4`C$VYjNZlgGxU9k894r4K<0;6?N_EkBD6{L"
    "`v&rPETu-UFgzdjH=%DoS>|gC81O_5Z3G5fkD0WF4HhSBD#nkKeOcnE;|lq)<v++?Qb7R6v1fwz*GW_(kqntGwM|V^Pron?konSh"
    "wWuYeio8qK@-TX<Ap3Nx{s;@s(gpZ)Sy|=lmTT3u-370ofDc|F6L<AYSL=&|_KuA%WUghTy^fTLiI_eu+rwEPMI+G5eccISK12+x"
    "iDuKuaviIwLuT&u>15DEK18>di6|@eIxH}WEXmbQvUq)#-#zj4Vq6`8V{HNF8iCP67~8$_rf2_I*!eShO6n7Z4q+3siIa8hlb&&3"
    "A{sgS?nM71kVF<}b0adl>a*)8ImjRM9O2$!@_@Fo4ase;k!t2~nHwpD{kbnUhDtE%lXgG%eNDW~C)1>sz2YJgvToz~X&GiWof)O#"
    "c|CoWoZ`Jc3mxx4x}R$wbFEeh%Sxc9g2{=ZGMJ3SeSO5ePIIYP(r|eT**I2~#i&amha}HpQ?MMD<>dG42?fO2>N&<eB5Op{L`KMO"
    ";aj=_#x{V@Z^EypNOzE8rMI7L+7(?jWK1z4<BPfsE|7+IWuUp^^j3+U9YU5NCorBnC-Gkjn#nKiQwFA7C62dC4AtwA*$75f*$k7j"
    "#Iv$e!?%B4*Me#vW0Q4gVW4z`GoAr&4A?gi3_O7b4$|9k=9!HLI?QzWS^}-lH6>CS1=rX{K}~YtkI5k~=+v--9R@qBtTTLl&yw?>"
    "*R6V+G$gy;Ol!MsHg<P`yrGw`5!XllPC}Q!sqW~gDte9~rBt~;=olLt4i75Dmy@q_m5tn4$DRid56T96%*)>~SjS7taOXQ{)4-oB"
    "?Vr_eu*Iv4@^Ah>rKLfhE41n=TIzXhR33?cXm(1K;K|&s_JVy+P9zF>#@Jr&hDYb+zxnVWmn|I9g+!R1G5`%Y{^Z8+E0M;<1WPo^"
    "CT5o;<~0NBBYs^fpNtDi%4hVn%(mk0zod1nsthr|$QpP^d-Iy+)rWJKx6`4kX?}tJ|Hd*7(B~&;F$KhNRe*$+1=C&DdP<wpeq3FK"
    "`4<7?Ex9dGJN1MqCb!A**mg$tqRiFD@rcI0`suJ<eI?WJ)P%aM*1fJTqsWhX$P>B_%zF{5`xP9>;o50lyD8Y1tFBgr@f@%fq;lBW"
    "+!`w?o3s}az6Uv-Q1vUIfnRU2*n0sa+z}K`1#PnQDP&huT#X~tJESY0ZetvqVN0ouY9GjYpRdqQ(>}JHK5Pfen5;=4!_2UG5MWKd"
    "yu?Uz(8PJ4%T~eDHX#XTA1+Fr)x)0O?bPmA>Ooo#VN7}Xcsh3;fqPUm9i=sWJg++=v&|zWlGHr6dvr)*s;TCJA0y7jXEHsDDZwm`"
    "z`NB~Sofjh-?7F<e$9G=i%obyb!^tH1C_#J*XR#AQs-+w9ik7yGGmFY<g=H8Ug4c)nte<EQ-4reDuFcIihXHc4@wpnwG7-+h=(yy"
    "sUWY7uXz{dC-6FsF^&%0`IGDmw;;#I^(pgN@<d~EH)x^6Xg~hb`1=uc)#l4wy`LE7viGu*>}$Kb=<ivgNn1J0JnPb`^D#HqbneW8"
    "`K5`=D!<Za$Z47(>00)o;8ok%EV32-_#IPlJf*nAeN?}yZq;c&W8cKjKiE-YX0`?HUW|TRHhGzzO35j|>XV}lO*tKIZ#UW2%8%ht"
    "`*v^}EOe%QI#~a2eZa-;Z035&SAnAFFo`ytX0C$IXM7dxqOVP!<99oJ<1#aGtRjv6&qxdIX>A+WSL{V`YZimT+DRRfpN-d&Jp4)Z"
    "Ugj(*@H0`c=L+o~;cqeQBp)qq;kDy-hmoVJ6easv1Z1SGWVZYc%g;4ygC4eb<cs)p-4M=*UE|ki#LGF=?*njhchx@Y_f1&u8~J(v"
    "MPB{xWBW2+RoUxT{T$El1q+ysy;bAgqVVQZTHLSMo+fq$#8LN^x6YxO?e*Y(oW$~TowL?tBH*{k=sfQ<C91nsogbJ<X+~ZLo!_th"
    "Y%i>{gnXyvO-uZ(rp&WlO-Z{(N7=mkn`Pd`nL`nAJ7JvnRA*Mj;Du#j(^VPSA{m0uEe2yx>%H{pxIm__zmZ|s2Kp}C>JzxfD)~lU"
    "*0=2+@~UkoPye@mXwg{0``87)%6i(@6Ehk0Sr}Uh?m5eMR9q$Vc5!<ET<=%?+VXAobK3z1@}X{!SN*EwyLP&%!kpIGF;~l{Y|ibM"
    "R9`1arhHF^ahEJWQZqq@B=j2fNFNc0Q%QbJ*<oy5tg?VdILBZ9QWv>h9(fR6nX8SlVz<icDq!!}FEfs0oew6+M4N*|Cc@n_HGv&w"
    "zzvhVe%-pD^YE&S*R^?zxO!9Qi_5Ow<ox;vZ*|*XFveR=#LLCf!+tzriTxq}&`7R)<*nr?k$AUVmYfbUwhrEtwCLcZ3c=!p+Z&Wd"
    "6e*7HZ8r_gPr6z5koh>am`1iRh&wO9Gtc9D*D|&l>Z1KW_HRwq^ss;aZlJ|n`B*b$TI8VFW;UCO=7ijp*qwc+G>-fdp0WjH7Ll*5"
    "3}@8H)_kWe%<XbB(wfca59n$19@qCl=!NQJ*uq<VV=Zm!YjWh9%uBEoxVt`)^lJQR{QGvhLNo0nGB@c=Y+z8_9wnB24e#rYbq~XW"
    "*2xZ?V1Hp=bMW*^=&T5O`H2X6BTO)%ZYS3v*m-wZV0zl`!ou=7{G)LAL(Y9Bzr36n0BSv$IXkg3V(k0UEHd7<C;r|I*Ui=1`nq}E"
    "G?&UCYiTnQ#*hIY_!C^bgpYS7cDdZFB(hwAhIX4aGCNTiDel($vu?0S(avz`4}$l!Lh6mNO(q2n@Qbbu-<HQfqz{-yZESY5EpDbT"
    "!%_A-?E9SdlMk@n-(Vq|$xqY4rVIMBE<-9u?PNHYL$5y4D790pa9GQHmv|#=Eq#*jj1^0IH~d4M3@VzLM3J8QtX@yl{7`djc{9Uq"
    "klD5jqb(`J^b36Eej@43a3QxID)5CxvO)@*ap?TftAk)}g+SgYmh0BVI|b=vPam7JvfdU2=~^cC+aY8JuV;URHXgOPVK1(7Yq#n8"
    "Eo{1+G%(xnpCzE+G;#dr1!n#Q==FwtDo;zBtQCnXAoV6YUia!iBI^(>Ym@a6(;2&K4$|bvd-`E+mefjW9RD?_pZGp82Kg4l7k}4o"
    "ItBU9lVxVP%t2x<zgy0GH-P{j>&xW)i_L@C1{uEyOMFFUfsuEciDr=92KQ;KU9=uteNfoa_LC8bV##wNZK89s*D%`-HUkWNT{<xn"
    "x2CZQA2^Fm2`E@j9MV+9JIcupTOx>&8y3dGcVY*rk{bETz74~V%JnemJ?Qm*zOR=D!b?fz3cQm0O0<zo4667#>rmP1u`8WX<bot_"
    "cVDuPSeuDxyS0a@9bX>(L_Z5h@cxp>Iy(eR_=vmQy4&*j;7C)QZT`91D!Lb(n9V5an6cL7JariVdH7c!Q%W8Ih3=FizOLbr#GzDW"
    "=CoAX*fBwi=v#Q(E5J!}6A#KT>n%Et9BZ9E8t%)j7(Je~G5&6Bqd8`cOwp&vhFS*o$Waup>SL?Jh3_>bWucu&6xxSe{<Qs($8}`i"
    "EzrUWva5uODMZh8Y;WYB1vf0p93yg(JT~B(OW}HP8Ac&~Dx=k#bhS>4q!TC3$ZO#?osMj?u=G^M+#P<|PoG7zrR4$qttOGK0=)J#"
    "DA`7Pgnf}yadE3EMUZ+cxJeT&taa@)c^|2)B_682Z_jIQQyr@agZ<_OdB8T48jPT>xHZk<#HcIk)+sM?Z7PVei}Bx%?B?4KLGzbQ"
    "fBbSUoND5~yFY8I%LreWopxt<i&1>|Vxhw5@`PSz-e#VEVK;7d)p5xj@`)ad{whBFqh~%7V9Q4$pPK2iJLijVs1DW%wDlGCbrX8J"
    "MXuKk@B^2*@08cvij)?%FKZ-U6Xa7k-YHs|Yo@_ruVv0RGlN@+Hn)LBt)&H$cmss3C(lU1L_7OVxF>a~*^73M;URm;_AbjPonw0I"
    "kC9Gjsv?oB6aF(YQcS)wU8R`$H9jxVJ)9Wd9Zd>8w>8ZxHY(MT;vu+e2KM?GQK%sAbO(WZM4HPi^J-=sT-%IQrz6w*<qKO+e#Vv`"
    "4m+43a*s?$Cu_0cJ7l{pVRE&s9*9i0^UO=;O{tgNBZzqB@2Y$Sh>I@c*`<s0pe@c^rX;;Xc63I+B9q^S{_lxyKz8@bZ{{9s{S94+"
    "mra$L+BFzu9_Ie8(k?qQ<ve4Zr+Z`xvp$IaYWUpz0=Q8MYwQfe34PpMs<+6Z@EQ|i{NHLf_~(n-KmI4#YbAM--XA8Cy^A*wko&`Z"
    "dIK82q-TPOky$z->*=IMktKGP_BW16?d7T@u=-AMQfN#LJKEL+MbCyq?DHVuVLYs>tkyQ!=ff=U!$u<J9k3)n*ix18)C~TTX^D$y"
    "^p^PQV3WpR>pjC3=D3zH0kXaX_uj01kz@|Pi%0{IZKU0&WzDzYBHCF`?mdk8^bOw2*<c@wbhOo?A0qKg(5?k&)7Na*)g}%3)WWtV"
    ">x+?5vOLkp+$t{`)gQslQLwJAu5yHo+?sMe?CN=22n_itv{-&OV)$|_^d9Y>^L-fC0rFGypYTq-N9z%J&#B{kE_b^d7Fv^dSXNeI"
    "Ul-+?h<L`Cqfx(towrl^DiSY75BI?Qv&gT?i27Bn!FC6&?1y`~deByVMBXPSt4h|tjd<nO7Rz{s>Q*pvJi|Xpi(Q!GdB5(u8!M`W"
    "wbqrPAZ-RLYl`0=x?kP?iDF=TdT<W5*<JGE51*3-Z`TgQji?MFzmDsE?Ih(*c`R@ZuTC;2hySaz0nFFc;n%6F#O>1AwzRCa9q^qw"
    "NG+9UdD1ho;c~kjXReq}bgi7WzqlDnJNoEo8iO4fNUe!|*Iv|4CR08P19KN_)3Ng;U(-qPRqX(Kio;tR5?xl8!+gy9IetBS50Xw3"
    "x9iJgd|l)<eMB9@uO>wzjk)%e&NEAGDe!C$mS33rW3>1I5v?Rvw2^z;k#E+5W8_F@{aX4H;oJ`0_wa2OC5oEmc7mDB93PP?;C>f$"
    "HUdstMJkxf*y<InrNhmQQp%1p79CYW|88&8lf<33@!In86q0BIi+)EQmoRMN*PPSvz5e*cQ7CjvNlz@W8^Op@K}i0vKv(H3a>vcG"
    "n|XARRQ*|gwa>^R_{$$!Bj{lq+bt&#;A6jolRwbUT>VPM>1w;lx_wbDt5e+$t6Qx#HLx4Q5L{azN99%S*#t7x5r_QUv9BUh&WzD="
    "`jH)IcF3oiWO~W}`^)_ImE-@L^)_8^8>;bjIk$#hL@vntW}dkLY)X+nNT#<O&uo&|jTTBVQq@PbxVFS+{?m^7N{8_+J3S}+9e@GY"
    "T|k}yAxpq4BJ}2J<RMY6t+vs(Vew<_1o&{k)zu@Tvr1@Ny}`QGl^XJ(*0ZnsvF5eyDm0~hrNF&TLq8Gx?t8|22JfgME`N&aTjDbK"
    "eDWwV`H9SBJTlGT%42#p=oG#OlC04AyjL5$e&3$_pV1p%-*+bn+?w18bv2BW;BX~*5zKp@7%hIUpyAGEkok+qWRreLL^|g8dH$mZ"
    "K$*kxkUSC$4xS*EH<bGSZD0Hzc()hA<&Bp7!0jgZ47)s_FT=F@%VK<R5M1mFEO;VP`jHqkO1kMadLD1cM}$Z*)$H6bTd$3!<$PnO"
    "z@v9d-ui^gv9o=>%dxN<8Lz86m-SVioAHB5WC(lJ)rkrq=`Hl?_JUoDcUO`Q%<vM?=MwRAqi(arDw`9Y@cDB~ao4&0_cWMS5HzdE"
    "T)wj35+z;r!R^I~;$<g5u1rv?BWRrLS6m8v+bYMXHt7m;3KT7ggxZKP_sLrOlg<YDGPRwr**fl&pyh);_dlx3z_-G9)>g7^x5l!I"
    "7<ZXbIQ&cU@{3BQUj<4qr{Xd~AD1<Ltzw3~$*e<X=`e`ejBkzR*^g`2t+W_%l}J~eeG@64#y=~G+o_T1B~uW)uOMm2<xPLGqZa=+"
    "MvwPK)`FM$LCQTkOrvH(aL7(bS{U|`jpjeT6vY-@u9xujhauv2?7bw%)n&gw!5^Is{_6LQ<PwK#^VjXCPD86Vp^@^)Ch(_7y3kH("
    "yu{T$L^f-l?TB9sa#reUiI*AcS-&!UmAU-LZ&%q(A$uyt-KBi3-R;BOr5pW;m=eAg?y4;*yv~N*l>h@Pid*T(Yg_)U%{X+9A?>}e"
    "Ed`D1GM_);dw+vrIc~*}k$y*{*^lPWX%p!suDaL{E85S<;L7yUM(zY5*N_2LkZJ#(ZxFxN*sVpoy88+2WeajT3Gx^jC)Xh9<IJfJ"
    "S?xX|eN>u>t7z7N5gf&{SJKi6U+*qOtlWStwFck2)Atm0t5f#hl_vY|?${)8)tOA9VqxAdBCilL-N~k})nVuF=-yQ(FJn2brsQ`1"
    "wPj|R{GF<U{hsAh^l<dw-P?H@c6&2Z{q7aF8fws<tNpqPYER@?)YsRGFe0~O{5C8(3eRpXZcXAKSwtD{Ep-|HTlo7%?C2Rd&!vCm"
    "pVvpOkFky^xczLd!gZ}btucYt^Ek$Q7+Moz$3C#BuwNtG!Dk8H-$82`=<NzIe5<e9|BTEs^#dJg-i?^-%^3~sRXbRB*-vTLX)05z"
    ")6-S8|DIq<^+=MdOZ|@S3$$3??|UhVqzZcMP2zu7mHAxrs(9{1KvyZ3IVJW+@*O#E%2-`%Ymm!KMy|*8F2C3IGHB#v=PK%M=js7p"
    ")xE6S)cH%2pL0IH_La|9a~pxLaS)@lM=rNxOtF-E>F0RZ4ta0$YeTNayjXUGP8)8=&sH-!`CR_DQ`{b-17sQQtj@>g!(dhLGx_!v"
    "zbiUPTn+9D$mCXa3t*#XU@n*NkFVrWm_<&|&+m0=h%F?A6{J{BiKL%&e7Mm})`{^2xwFhYDg9-J`N|fvN$`!!wxHHAJ?#s2uf}b<"
    "xcXpAW>+1?+XSzkO`q?8V1>n1G(M0I6R(q_FVH9OnVIoAIxKric!Ty&6vh|k>q+xSv`F?*xj7hVo~5;zRxlQ6&5~25ky&TUVyT;T"
    "vh<Tz@w8#s@b~gIlHQL7Uo*$Ro2n_PxedcH#EezCCfYUH#$1YDA~!l>f3Vl*rs?=dqj0bNQO=TCR+E>A2n99OJfYRh6xm37xqjEz"
    "Eb`noG7}wKr?+C^F1sG3OYJ{eF{yCsiNtPlz2EdkGbY|uOXvI<wzgS`gYtNAG?qVj2DZIl(t=(fLy~0Mii~uIcF-N*>rG^OQM_ZZ"
    "-bdg0u&Te*Ra>4=cfRa)z1DP2+^3Q?QhR7mJrbmZrGopDm)I_*axhm0na%NHNi!4s$kIo`O^d)8e};d@^h11&98Frwhv0Y$Eq^7G"
    "LDV?eQ!|izlHc2Y$gNoG5iI4h>4d+#z2`BkDjAD@jdusgJEmadxxlSRP6c}w!+NSDuF1YJYkhQU(2bZ7f*4i8_u;lV`WRMpft>Sz"
    "ElCdo9u6mCeGk2>ejYmyOBS$Wki23G$jiEh*ca9E_F<h#F8H+k6fU+`v53n-vE+(&L~^%$4@Me`s|6&PkHeE#<d^8(?Z;fG_uFr2"
    "YZ6THW#ZBEAmu{YoHNx{058vnucH4B!Ad-Tm{})}*|w&dEDTrbtwCI?Cmxid@gdO`iE&9kr8M{Zy34wi0Q@IYU()Box#S&-^hw%Z"
    "AhU^3f9N;z5LxAO@!k0@Ys=tKtYLe&iaRIEEoO~f$OxtcV?nF|`e4!?eL!EaYXg<E=npvthCB@XJE1FJ6K;RSt+ZI$@379sr++5X"
    "7^9Vu(QDBYv3c>Aq@o;=XYupT?CmBQwsTBg@tp5Vu&Hs@IrB~O{`gw6o_0!^YGzm9Y9{WyO;2fnhOfYI=G)1{icgqNoEY8-j`lQ?"
    "e>&%_cu{!fEl6qyx$6?UJQ2s|=V)jBODaog(=mCF{%*!5J)Y7k(a~P7FWAfW3N}%UysIrtx31)~Zk_R*HpXh_!OMo~E}2eVdQoTN"
    "6Ys(qa_tG2rQ4xV6DxFa($&Lb-uo|ryA9+m*kOIC0-{zUmhViAk@EQE>#{3+&8Fy3bGM#>zhBj7K-VVV&tG;7%yfYc2Y+|@ofF5@"
    "t+@}9lE$qv=f_ue5N+J)*{iUJ<@j1xylJPpQxA{WR*dwx?z6Ake43iPM_b4@U|K5tI@HJDe}~acPjr%@_ec$V<Kv_vrnxl8P1yPP"
    "!LM>FKCoL`M8AcZ&(w@~8<^_|>8U@%(l?s3vdxakT<CT#*sgLP-g}?8n%7<E@v5#?cVeTm9KavTk|AB;bp_oWd@V6EGI5x3O;cAp"
    "n4v4RWUxw>k{KR><JZ;&GEsA+thtvkaE(3<moA$7N=_{^()Nwc)4%0i^MP@>a5B9mA=xw9S={c}<8J4@sS1PZY2P<-*vYrx_zWp7"
    "9c7~3ZUea=+ZqllY(|tjrbBHb^6SMKMn2c)L75xOQC(o?B;Lt>EX-T|a=R3xe&4)X>2NXVinb$~Tr2ajqRSxkP@+c>kmP+`4=R?&"
    "25W0;xXxAN{1Nfwu-33Qp}BnWP&iyZ(UVC#3ns!-*6o%pC4XWSTZv@F<sDjWZ^?y&zwqMEa+_jTEBK@f`2Lg*H1j~@_w-QwS~+ib"
    "N+UApW@b}r5p8NZBJXNy65r`MyTd#cos9<^Nw_t-me^PqqF#~=6&Ksr;HBjy2*==i2U84VT%jBE4r1#RB56ff$w0X)(jx4m8*L@q"
    "Rx`n$&XQ$+gPnY#Ba>ERwQcD8P|lah5u_UM;}FU*t3n{g-Y^~e7%5w1PgtBel>tY$gF|D@1anb8kb5*E9FHt-fPwBLf*g%Ls8`4W"
    "<NB1TAbrD5;XRQ$xz9$vHaDkOIHNlsRh!l`@Hxlx${SZR>w_iEHvc5te%qs<OKW*r|B#RMv~B55E7@T(1e^N{?>-VXm;Qdg%VE7m"
    "ZcNNJ<?Z<BaC=MiduU1l&o>YHT{3RJok$74rkV<R*OFcSe570Py_50Pm9FLnp9jDgOsbhe+=$9oVADD6hD?qyy5~UBBXIjS<Su;H"
    "$Y}hwpfm-~TH&dSVZ(3eQ?y!9D#Vt_d1BNG@}i^kTQt@+D1l5Sm`Yg6I())aP*&;|G*ko2aXUTY$o?e!?>9RGi|Ix?-*fjW;@no)"
    "Ty5Cb4!vmW%lp`M4O24u7}ix3<UEUob&5oj@7CktXw7d6nra~Yvv|vBxzTLU>(Kltz0Pzp+g#K$XX4+O41LxL+FK8=dK<ewjrOy="
    "Hx!iHv8no?&(ndc-kiX9Ys*m?9?VHTEq|-E+Y`&oWLYFN%q-YgE*?G&U+#<~uL)NZbMG*}XlY%VWQZzXf?Q3>pxeWn-qeXm`p%#;"
    "em&E4fur}pu2-n5%T<Z~ofrs12{bS+-Yvv3e)k#Ldfghj72Kjy-84d<%|JMJ0^|TvtqwX@BP+;4Mn9p0-g2XklTPNMy-hZNcB%f{"
    "irZ~9*vtz`CiaJ?^j<w=hFI8$_Vd|oOq=Ur(Cf0zvLERP*@KPz3PPv*(+dY_Im$bo@q_E7J>Gq<?3I_v4d;OMQE}@K4ar_kNs-`o"
    "^A0im30+R)cnV3C<F0+QKN|aOCY|(pf8O>R>8-ceD{w2vx^s}wAuMzwp8GrctqT^sqy^l14VYkkt*khaX}rE+3xo@?#*tFr3}W_Q"
    "5{KuiJ7sbwv8X!i@N*f2Y+7NN4YU!6`v3aMtDxlNmFly?3ex=Fwe-O6_j4<Y%k?`l3b$wRl0Tuk*evmT-Rp_l_f>*un&Y$l|Er+r"
    "zuC<Ht?sLr?qT@UR9{0BpC={r{^Rl~eC7l)FG2R0K+BU7?ZurtD<l{FewG46@&C<_<lo9t-m0)jd0+c<=u{pX8VlMuJ-SNi6?JFa"
    "t7=7k2&p7s2?epG5Aqd@lwjmbLCTA|S-v*k`}5HMCleP1)Sm%!r<&caxhS5Qsh{g$dR*>nD>;6(`~Z2zGcrO?N>S6^pIa#{)5C80"
    "4l=9VW~I7pax2{Zr2a=XQEw*&{C`f0CB&`f7vy&`mQ%*B=ex>rEu`Tx&|Bn3;>~&d;~Kxxo+hJh#mMjSw``ZGCd>3g+x^XpUSn=Q"
    "L{VQ^&F9ZcuU1!!sldz&U>SRL2v+qBR-4AGD*Ie$I`Lr*`1Q10M}!~id;UQ;Nq2iJd{*nnUdvfyCvoM=zM|oB_TT(oFUOq&`GRqG"
    "#yi~Us0?KN3)oT8@3$&Q1X=I*QME-Y>+tH$<R}61u7HQU2mUV9lpw!7U^`-4S@w!`qjxn>LtMJnqjIvOz+@M}Sd01<pBy}63)tcI"
    "?l~LZ$r$$XUUgr8x`Y?pO*WARW}nn`#K9x>Rof7JyiU4-VtMknzMhoN?`1ZA*F#k9<#jQ+1G$|izMRthzEbo(vde;BEcUzhi(@M#"
    "i2AP9^qe&Id;WgcdNP=Px6!8lPaV}&%G^023mQ2Nq(qz;vT$DNSZYDPkL?(Cq43dC;QShx<3=Ly<wQ$lRSA@PP>PuXaMB~@rT7VR"
    "PKVpP-D3`=cfm{CK6sZ?KY)BI$P!{q5ot#Z`<B_lb7UFZC<(^CgunZlK?F{_Or2FPP`8468NGLa8?Gj97Q*&+d#iWzzUt3cyOVv!"
    "p8-3ii<sXg7k!Y-KRO9yy`oK-`FZTJm-M9H2Xr9O{|+M4O8$;wrl(+=vq7<EK=dm9M0K9$x>}^Ggl$K*!gY=K?|PVTCGPHuZ7d<$"
    "Yy)wQ)9Xt9p3|A`%oMEa91;B>v9c8`+3iLhBu{exU9tt;@7KpY5~x23o=t|Ai~m$4hdu94WF19ExnMwbvW?eZwzaYI%H)SFv62hA"
    "74}w-5j~5=RfJ!EhaC;T7c(?MHsp4yG?c0Tj$eJ9sgOS>mkpC5bHO6_!8>aphiT-R*TFq*m-l(y3#)w;D`~^HdlIiZ;u+V{{#!)Q"
    "v-op;Sw$wa9RDuk_xI-ErrWc06>D))x>a1&vjO((>O7rvu+J*WATeh%HE5wQ*+4$f@ezGhW|14sMC%`64eQ8JuIkNlJ@__{d6qV*"
    "w&>+ri8|=6A==%8yw2#al27a4)9r%WvB`oS^+LbazuT{0-Hhd5^(!)le%ziUx3}s)7##S&7m1iD^j%Ar+Vat>rg-Fr?3=Ul$Mch|"
    "b|VUXfPKD>^<4J5)24a^X|GMhonI;MYe#XcC0!l@Q~LX7G2~ggs}Z^y>Nv47!(`Yp!FY31tYhrE__(CEV`0{5;^%P?eLi^hj4Z>h"
    "%HYr4&}dUIeiSxe2{dqfm0VQ5q_642@)A;UJHGOEc^V&;{;_RfqkUy_aIM`IDV$}(#X2W8KJ}<$km8;{@fgy*fX!S*(kGGaR`ma%"
    "xYf8;9upI=3im9G^+@fw&i=QKo#o?os9)J~WO=RO`u*^rkL)|PUeFXyTfy9&C~LMQO*3Dow6kgP7j11g^4p;CDs8FFVJ&yj@BQIK"
    "ymSQCzCoYBBHRCaj?L{|b2|nt=vN&(_*@OLy;+LsJiS3Xho$r#ILzqK#Lwq+OB!LShv|N&+H;}Xm(bcU9_AIw1zXu#oh<X2TNkXq"
    "H>@Mnyh`e6cw>IvTY`og%j4S5sNBx`H-S~(1$V+VAFyxbewOl4<ip4Vwu^p-rpKC-#Hpx!6Fxy6H`jcjRZWbXd8V($mSNug{*AB+"
    "zrQ{c|NP3=$g=HT{Y{&|!`9=0HRW^LKDtnQCst~=?7Q{3L@RMQZb4HsEJy}lN~fDrwB8Ya`US4A+5DiBq&QKzk=vDlRUPm(W+NHI"
    "id-VoLO9S+Y$d<+(98B(r23OCj_gdmD>5?iP;iRO@C&zJ*q*k>f=?2~&C_tJ>&*;U)BtxjLSAC*_efOV_h&*}%eC?AB<Umx`x+K-"
    "7X0Wzulca!$E1z9pl^`@{1m*GnG1@4=d1BYb#5?HMg<Q?z75h~TD@U{Gikdj_Su@>E#aw`CGfkOU4&`{P8TDuC_pyoc47_)c7lUl"
    "z$UjlGEIi)8nkp7T=)gFyfyNWOkivqkVH4#2MRX#>wW{|Mf0RK&AH1iCYP*b+zLWIzcZjL{fyB+W7o<$>vVDfk36j}!Y4i>-_D0@"
    "_viqaYa!x)mQJAGCb>)O%eFFcr;=}DfTYFUY4UAkdr!!H(l%Bz%s~t84DkVCQ6-pf12T@4{`^@#@|jzNtVMVF-F|6AsAVAa)%bTZ"
    "QD>OP$feHfTe-LC1>??<i2e-94bmftU(8-&dVz3qP(6_aUYz5uK43`^`2oHDq%VleR&JCFrnkN;1NrolI{bIL4-e?4IyC9-@OE&$"
    "wx&nFU?ltWZ&Q)XsDT-Re7k8{c#BO=nh+^&u0@i6`STd=ITaaNG7&JwkskNYf>Ul)^g3po7X_}$YeA^@VB5R33f{ju-{ZkMa!+!R"
    ";3%kA59VJp=GbJiER{#F$|LdF$j9yA4Ph=r@UH{ddx7W&=;R_jyLGU`u$uNrw}R|Q`~d14vp)yLz<`bB4`Az{luRD2wRJeT#Vh${"
    "lVeT~hsTPWl2X+?W?we566YDmMNod0KQ&WOOPGl=HCn{8+PlO(P30m{x{quLA0U%1D|aNm*Maft?Nt5N9+K&aowkp>t=|zzUzaYK"
    "i}k0(yLvFzS*ry}L1{9{v+7oWenSWOkitak)(?OGF9C{!8rL8X_q?(rp66MA;>dBvkSJ9SD=UG`Ci&ee$x_<$-V@}FxoE68G0&~R"
    "UC=3VbMQ}2m@kKShsyVw_j~}=>3URlkfm=1?;4U>mM5-UM55dE9`yFSDM$?27oTDF*@b$QNa>jOKUix~kZgrXvptC@Q8@I`NcWUy"
    ";{#$3g1A@B*6=^$-)&ceR&}+c_64_}Cj(uKC!N##^{9P_kyqDuHB(APm&PY+x>?|NG2ErA<!4yQyvQ=?VrmBuN%=%tQY}*`c}wIl"
    "dMIi;+Pw2qp^mb*kprEPFkCEAGgtii53J{u{X?uBKujBj|DQ<g%H3qHv-jhp_sMR!+6H{^CR5M+miQ?8j#&}ETL;9?#=F=t(pGDl"
    "9>ITdqfWZYb~ZJ&xvghAlW(<_r@^&a5`e=O>^5B??&%aW@V(<HRm`Jc(qrVLbBQQq9yX#ygIA-gf(5!V)-!t9d`lF0TZZch>zHle"
    "Prv7qqwev~;JM0tCZnrE_8OTkU)$B194vIFtrOM5gGAZ@na|7^&F9^um%X2SbWb!Z$n|?La$&>U<VAQ;XWbItqi)BU+nXQtI}b|w"
    "mF$N2jN5a5G;u;A!3Xv|?Fk;VGWP|kiRSp*2|Gkjn4O6(S*ejZu~A{Q;JL)e;3V^NCxfr(cs%$mqW%~1X2PA;xW+$spe&!c^Lt~l"
    "j#b2;Iap+m=yl2YrKOIPz2QKatH<Qk#HZm1{o9_=wu#@ve%Yzfw-afJDY^rGaY4U;)ot)k1iV>(^(&H&y*;RIUwEp2PEky6lMVJ>"
    "^CwySL*}S_E2ok-NIICaH<2a<&1u_BpCB42*G-P}OO(!;8FsXbV4TD(J?(jYAGB1S@nz{0ziZ%xx)t0?u#(UHNy|oX$DhIHXJxsL"
    "mm=WC-;vK{sA+8P@lU|1$vZnDZuf30sX!KdRQIP;PI7B(wXw6U`UzJ1t1d$By^zcmaI!PD_p(mVN6=!DOu@FA$Zb+Kh})-44f_Qa"
    "lx_P&$I3`7X}!J&QrxIT&GbkGw0SA49(g_fMv{99N+B60XZTx9a_xxVf-W)+Eo;a$DL@4M0MDN#cjC3K*7hY9d3WNTU?Z8sL-KPt"
    "5Q%)QN#<9i*jE<t>V6p#ZDAHBa%0V4K?T8w{K1-VJ#*|JuZQkQ2k-jxv&Z0>DafN2=zXneq4Rjv7Tz#K3J2x*^t4Q}HG^->>!zqZ"
    "7a0UgoIoU~r;o}9VMpCy{w7mNm6yY|x+Rzqevqggd~KTtSIJG<Y3M5sM?swW=;5S}Fcsw)eNW%#za6@SIeeiNOd+#Ln(G_3s@WNA"
    "4yRyk_sPx3cs8thiQElqZy@EuO?HJz4Q53)#;*h~$=zfxOa1EgWw5okYy}O@!MWOimhFfJX)v?-MA&A;wa@6IquDO8@SKhe?$Z_i"
    "Sq&|S>+cfvFT=Q_@|rn__v9ot+Cqtj$#MCeao^?FUvsdBGQ`|m+l09PwS5|nG67zgK!=-%M{_kMZG&0*u>D8Rny(|{WfFFEL_gQ#"
    "_GhhbX2a4xl-edPf6Jt>Q*@#IIR1kfujxqE`X^ML1;vwLjJd>_k(#Va)M5+2F_R2r5Z9J=n6$AK%q@{&W}kV~Y}co-qrpVJTC#$>"
    "?~+NT3#{S^`BO^;E0g+0SI8N=(%fkB_HQ^&o#b=uLRj#J*ib?2bad#RmG+rwfv23-wfOx~;(rl2hh+XF-Zd1r=WHR;y3U{AjHAC&"
    ";?4s$l^1Py;`H3$KeeB{9S|vgJ{i7RpkSz5?LWx)d-{B3C-ZV^<R|fbcjoL8bMA*v#q?#YAdlZVwlGqk45~@Gma|j;r+(%3Zsf<a"
    "-LCU<ejm;ESjR=Z-p$VpmW{HExUv=R=)g5^m;z|n^;Dlc^Prt?UDQ2|Z@i`Ji66c3q-dh)f7{RecmLH4`y>Ckr;(h20cCi$)e>D4"
    "0Z}T*A>C~z5vjNOvx9E`usd<K-F^?36kA5um^;A93UI_DAkiMI>_0oNLd`qnR99EpV!rm*9IUvP{CPQfZ$o*CT=*!QdAkm=7yNF4"
    "n`wCrSUXLhG3Cf3pRyb5-+Ipc<acXKwNJV;<UXHF@)bjOTGC|)f8#eN{WDg+CQID`MwO)1A9RUXCx_vc+jXnBC$2sqY36gi$Bv}0"
    "N@fU%xRm>P$;WapT=^5-8{K5e`{$eGoo=!IIh)z|!aG>2t4Fx~WV^I0?f-}_)|v_S8FHKzdV-l9K_d0dTY58ix(nNBVOKGR1I)Fq"
    ">}0G3Wn0iP{5BDI-MZRQ+-J<Yv5{hoIslu~q_5p7&tM<p$cZAp9&py?+I6}M`MrzvXW8!hQP7y#cB6&*=zE{IbD2ger9Q1U%2F@="
    "g#O<SyKH(GgXiS;)x_f1#ysrgxXy>0?T|T0c!5sBD`If^Y!G#c86;zMq!|EmyAzlvwL3C)&z?$!2kwvO?b*w#P`alEh0M3Qx*bLW"
    "3S_F=?R$>Atesr4x5x^#vrf~9(`6;^iEXda*L-QJ&0t{Z<e2UBj&LLqGJ;ea%lFa$tu`Cag-+;0<YG?xXXQ?C?m4sHx)C%*X9bNr"
    "kyck1xq2)8_Lt4}ab&X<$?uYT%^Y(31|U~{`2rU4qi&b~|NcYq`>%HTJ^J}&HXiDByKPP+(a#<@#M^k=I<UDTR@YmHlW9E$3QPr|"
    "Cup<a{zxO^cD!En^@Alu+z<X+(>DL^V~YFe?<xsyCtq)v{&i^Wb*&d%<Ll_d;j(M=RulC#-WqNt+%8Xa)oSKPc>$*Jo^kd1i0rpb"
    "ef2u8N*?=fb;YeV7V%Z4uX*=DdEER6(_IDEi(|9jXe;>t_i~MO&pYV|c0P>c&#KE8Q^Y;hGv;dqS9NuwCv%2BUyhj_+9I)2>&X_+"
    "ynkf|Zr|@IyH<msBgmG;9sB)h(G>r@j?3gDss3G8Q?BIe4N1NVnfJs$_ti_Qacwzy-)sn)XU>h+Nx38Tj*Jg_!5Uw{9xu748OW>H"
    ";6ZhJ!?yeEt&e<6?`eKNyb*Vzt}%Llo*v5~yJ{W@^6cdkt%0Y9c8*O8KFED5xmVWPiN=W^q8({tf?uC6EsM}vNj$X+W37NaX1G1W"
    "evhIXWx9Xr?pOLKk>+=p%{=|s@6gUWZTg5jj%B23J#(+lG{<6tbNgn0nKC|JgPE<Mr8KVEjK7{op11m^5xQq*WFn=z@lThL#F?Qx"
    "UwJpaQ3b0St^@svzr3%%&{laFEk|UoEI?256JznB?OHBhpG3Z3w9U|k;U=>pxI<c_iJS4R-Z02)`1^V8TIimQtpnvAQ&#@aZR&PK"
    "Hio4fRO@#DI;3$=0sBjbXfu0{{XskG(r`SS|BYzhq;omtBag`p`6E`-Za|s?!RFI)*ktK%%&f2JVJE}MM`M$9Ve$377xu#r^6JwU"
    "{aNm_$g;Gombh(Zj>um&zZ|n?%&WFi&@bhe<lD8gn#jYEUF3)-X=8!DZJy_vQu3iZV!E1H#L9HFwg>IqgUwZg&#BkBJK<7_p4@Kl"
    "z1kY|ErAualZo~*ZHcsR&wRl=tP9=VM{@Lf<}k7Q=FmMIDbw$sZ4}h9umI%T)E<_v#YKqa$fCN`ATuc9cc?k6{}UT`JM|tU%NecD"
    "k!vOCG_dtj_;=QCkv8F3eIa~2yf%D8CL*8Hdbc@)ZYM}H?O}7}hDa&@q?eL1luYGE#t7?xCuNZHx+lxH^_iEjfmdabUXtZ9nMjf#"
    "-{_^Q^@hZ=StWx*vM1~tU1VRC_Q+tY&XUUHx^s1!_Rv9zKZ(i?g+#stfvUi@@8i>h{>-s^I%^D^s)OFA+l%VFa+cYKbXGFUsI(FH"
    "JRkBgvctvU)THse?jhgUJ-$lY30&xnk*DDyU(?$GyEN&b+(0Dxk$B^(4VnIA>4e00c-?vb?B?Fs-!J+z*+l{WM7>QqM~f5FKg!M4"
    "M%q8>_KYpkZsv38Vm|}x9*w*pBjEX8n8x~Rq_|mN2B}2cQ!&e6p)1s}!DeK|>(QM%_i(=~H(Rjqz&yuiTkxbEXv&@4Zxn56ugCVD"
    "m2TmE#yv~(P<V@-CWR9F$tkV85LsgTMZ@?P_O9SgJk3R&g8rG@lj4if`aEA@NSB|qw=F`nI0LVDyU8!1BX>gZtPYYv8bsTY-#;&>"
    "wTFBXB!^%p@uXOC&2Ve@o4%sM(8L`&FH#`-ilqPhyzF^09~S7IlyV&FsRgRI=L~Jc)+3T-%STVzaoRC@FC4vQVi>#?EX+1RZf;FI"
    "YLk-cne$Q|t2vLi-7ag%MI%8~n1id`y7kW}8mt!Wgx?hMyt6;Q*TFXrpyj&eRe6J1J(1X=#S-K#vcQfGYZR!3$0VEnVUa{3eZUq*"
    "zb}g0Wtnakg?04<vs(^G;eVfJtvV>Y156+8PY<}d(@uZ-JVP4>EyX=`GMDIEO)|&?$D3vucgQ?D%CB}8j^33ZYMJ8VDy!+HDD#-$"
    ">v^Y5jo>zag4ea*LfRwc(>`vws#ZIR+2;05TL3FvAz5-;kN|ZO%;$Id@0Vz$)8%aH)8teQ$wAKRDqA1hpGW?fqnGTY$UA<I$z$-|"
    "$0J)4o5Evy#rBDf3G#Nv=Hg|GZ58QYo{%-Ryjdd=zgs<>T)DKlQTB3K#BA1)xgSJon1x}w&S7?Y@q~8p^D~KQ@XdbaUArybHEDQI"
    "G}6y>)W7V#L5)b>8g)X?;Ww+nxbsA$C>i27=>{`sDEZ7({Yu`{QPKs={Up*P=_|P}=#J**X?wi|eXa$?8tC-kyU4Ba;jw}8V7ylt"
    "!P^R&)%KAvkDDaH?WW2#I$Pc$J9!F5zE9T>wRaP3l=kc5|MxQDf|_BUi|@4G`F*gXkx3Sjv6h)BOYGvLZ*#hv;_-u#m(4hNnJn}%"
    "Y4Pttj!<XnM0gd<L*IsnyS>U~{1Y+yNkO>>Oz$P9{1X!zX^+VLFeArsPOCdJP)y#(Iy%UbXqE7j)JDl4huzejL#qK=e$MB`!I{JU"
    "I)~%#d`<#>=AK3UN9+k%7ulNiq5WNdh24~rBX$!}enrx+I?R*{f}~^i$3)zA*12*j@h6ykikQ9;CQ^p0B^1-uKfC;j{-SQJ`XBmm"
    "n0<*@cZC?x#$*PUQcFeWF}_~GY-0RLJh2thn3}stFGjwSv(X7=o&FZR(OhGX*-V>Fwl{!r6p{nvlkOyT-nsS)J|lALGjqwg;{HT$"
    "e`K&yzf81{@v-kU6`oZLR#_-~C^A4=G139~PRHL)JT7O$zwI2|AP>cd#ad$1<^3xDDL8c8Klj-A*PCv~t6y{64YMfYH9m<9Ze4g1"
    ">{)34l0J#1atw{Hw?D`q1o3oPY+Bpwu%tbk`k?Krcbd2CAiJIzunX^qX-A?$32EY=dew&*?anb(lg)l*zm25wQ%%}O4(t6S9<{Y8"
    "GMjF0w_78t<x?{&(HFlOs<rigkhFt+-{v>Z#e0yYo@eIY`#f}$_KIfebwQfnZT}qYZ%4M-%;hQK&b7>-r*zU9;k&`J#yvqlpH#yq"
    "3hKpRShS-|jntQw;X$1bYVS$>6@AI94#(K1Z56%6ybj+xr>7J3vD{DmQ)D8t7o8v15-xf%a);Sz@V4!mB{%ZPhjuSLx@zr7Z63cR"
    "QbXLc^UuYW1Y?5ou%}P(ysxE9yszFB^zpL4OtktI26(}r8_tI<X21nEse5+uGMPf0{TOW8uQi#)A25){=25*#^Vvb>MeS+dlcHe8"
    "m7t8RXK$5y+B`Bti;$nzPwo)>99Aat?IKUwp4wKA_`JgHS=j)aeU9890n7WI*tK2UvpK7Q=#P*^{1aZ*Z22Pcq`lqQw7pgD)E01;"
    "<@y;I@p*Wa?C9BWa<pLhLZI%vt^PpHx`2!`k1rOMvEXcRvxqqS0y)Fu^0L{FJx<3HD!ZC(;%D;znbE#xm#wGEbdl^Nn!coU)UDKf"
    "ZeEI9))K*ES~vQNHVP8q3|oTSx@e@TU+r``Q4jeI4%S&;(<%BEv9TiBs7)NMCPSFXqh`9KnlJ75iNW%Zd}=?@4`hRRQfq-FrQ}=N"
    "LJx-ngBhkybX9bs6bg!%cJi0BB<AMvX}1%owA`%u&0k=6Ivimx(ef~Pn8;u}yE?YD%(j!~BQKaErhf1gIqKI^O5IBKQ&L!4>erEm"
    "W~?cK$5)G&2@lwHvcq;atBsR?!awgaRq{^%Z1lT10(nuNmx}gpqFhmF<ujEeaCM@(CuJm?M%YFi&7DA#oAm>2LN2xs@48j~1WnFr"
    "!`K$A^@7dIX#!t&E{i_%o+gqeH_~Ef?D3pB)?X?z744KG`Z$jJmTdd~*!mK18_O>2^}O%i`;0i|S>~b4GDgajDMLbtlqpjvMUqNM"
    "$`C@KL8L^KjAe+-GG(6UdFG6JzwfjDd#!!=`v2?iyS_S{z2D(^)^M-&taUH$><CBneMF(-5LeCgruiBAq|$|P5_tSHCE7zNA81Y}"
    "PV-2@<RRQ8VXaGu!J1{^?LZfY@MJ&o8XgaP-jR1hZeNFI-OC@*GiEyX23Fr>hnf%lbXdu&z&CsCeAu2K4UTEWkA)vZzk$rUs4;kE"
    "PrY(b&mEHSE<Y*Dcf3aT?<giKqBVW_HQ#jtyHt*r@&&&IqJ~$1;N;v!Y8oPVs{cj5R)2mMaY2kmY1go7JGm^RvoUN`1z0Nw_Tx07"
    "a$zscfG*111mUlYgQgFmw)PSy`q?<2#+VC9m}s|Z&zj^NGBnzZ!JF@gg%yses=(sa%;)?&R&56?_)J>`k;?nfoqF~hzauOl+?w99"
    "`)mVeEAY?^o`C<o0eL=)x1Q(y<a&O$AS-hY>x2)9AnwAJT*g}5gB`j+iDo!<BL}|wA(u7Bgl~)o^OvRpaM82S_hVcJ7Uy}h+)T7H"
    "c_dav>QID@sFwd~q>XtZ@?iawGg(yPwHG*6y@F96ybG2=IOc9CU-fSLf{_X>j|Z66h;n0q_j@Zt!U|$qZYLsAkrS7(c&-rj%&eXX"
    "D2Ixiy@cp_*wy^F%Te6(nk|BuvH*5qj9m=ru7LO3i!1zwwQel@(55f!Nzkc)ofrg+P!Qj4Lels2qw^{dT!P_DhCf%IK_qxG3#V|H"
    "Talxgu{@f8+lM$+`n2c61FnOw$pXE*i&&;LowtL5$=9-Q&3#Hk{j=D)c-ZukkfbhbGP@I9t@9GB{u4eaU6e<pkAfy*Ct5-$^P2+7"
    "8QG581G5bvsW~dBkxgx?2l=UkNc3$yQ5zPfDCT#aHMr|Bet>_Nqn)Am5hGcxGRls-e$N{q^JTCSAL&GoyWE~Czz-kPE?4O;ya0`A"
    "1`BwLlWa|sYD=i^Cc0>IDpSyde{5zZNOF|X3K&OgLodL8jk5CoY04n>CUw?&5r;0>$ut^k(3G|yX8VHwG*>Cbuf+MZQlWy@%bjET"
    "&x9V)-%{jg4V<IweV5?Jk71RJKC9H;Er#7BjR8j^MwF_fHISh5&}zx^iiD*rK0gC*Dm7h0k`p4kBcad)_oG0n>A^o^XJ$e62U9(@"
    "5iweGAoYi{^{42&?NYv0dBaOUhJW$@@?XM~m>Zb#rdqZzaNdBF@xhH=!PxeZ>dL9qmJgcqv>Nsyh|hT(-IaWbIMehr#p7tEQQo{a"
    ">`)fv3JK`_q#D7~80I;OQ|7C!p(1`)lRtKVH=8HoN=@Oh2gC>L0>rniflP!GEH_ZXIef3VIiw66mw2V}DdT!9%%B%w@p1vT$r}t+"
    "K60^NGDoHxZ!_ndQr;M6NANZ0tN2sg4XaziTnK&R8p!=@?ZNJ5&cW~B1vV=WefD@8ZRCLF8j|^Y>aO*f>6*op4BAf3cnQ1FV!Y>K"
    "Ki&)SX75nAU$7QE1q*VU_c;Y(hDDw-l>_TSY5o;Y7{q6D2mHGec1XIcC6_C<bTgj^8fi*(5wHD*s3Qd)dkoiyoXA<K)M7YJL)*gd"
    "<}Tzm!9|dShWtKth}`7D;p*W}(tfbJBR&0iT&X)v1v=_T-_ULPh4a|ibWvtK0sZ|z`S~vH(u<d3^%mk?dO;)ZC~Im4<ft=H-$nMk"
    "O2EoNYKG6xvV+`30h4mlj>pE$HFsfqX2Low<*#66YB=M#7yoWMayi636>;6o@LA(&17uDri?{O<4r_0(Ai~|YgehkG*?*n;CS7xj"
    "b-1ou+8^zgOuHJpHr(B>h}CRF)uB}#@b4;A&H0%=F{y~yuJJtBhK}$Q@mvCk_ZXhP5pd08dJ;n_Zy)m~KtnIlWqQq~b6WCe{ziE9"
    "AGxjKuEw;Umq8Yeay6bFJ_F3R*~CGUdh>ecy$CQhP4wpY4XLO7+a2K__N61TE@G21R!*`d-@FKT?T9TPU0#Uf_L`F^d;MpqJ#~P;"
    "S;@0_Jz|MoHb6U_jkXe9r@OQc7W#R&PI#UFIW6GqCa2%s<_uo<@_AcqFSCc+z>4IiZ?wCUxgQUuNqiRXxE3CJF_&<fq@>s(Sl6o5"
    "9T9<WCJo~{{u2fs-Oj=aEij2ToH5OR1$#FJ&t8!ay2m4zBg^~`q0Mu#g3@hK-W1ht=mXfL!|;K-fKPCJ>gl(4LppQd6&gl|RF4W%"
    ">A2S*9r5k~JX3Y|n4KRvY}diwJrZ*iD7AF(lJ|l?6MvHddsGUZ{WMo}UsBsv9-3JIS1(V(8YuGn3y`x&)-KrRLOM(1U!LJ#guTCL"
    "g;8cg+*xYv%+%VuG=C~~>dCmc&@QKtsR5~%xH$zfI#VYJoKt3rJS6O@aa0rrY=>76@x(Uhs#JnWM`;4xOkK+v=}*94l(f@jYFNng"
    ")8OIGa7`NM4RWPNuc@hG+R_tlF&YTeejB@1jt;<ror455f=As*MMzkG`cQy}0GDTjbluQeZiDxE9lIT%1=#0QJ_)IN5}r<~%U1w>"
    "J_3tS2NqwDk4&|RBVp@X;<Un({mh*qDU*R(U%>wMgj|lp&R$29EWROyr3aI_fp%*rVV{06BVgr!B&mE6boB!w)12@<<*`;0Hx|XU"
    "v*FHDpp9i9Au?qmPWeNwW7Q^^6^I@B0}0=^ebq+23jNPPS29LY9_JtKZz+AWpPlx3$LO@_3+pRamh;G1=*eOHsU3dn(bqs^=V?FR"
    "1n3o>)`&9rr(?we!1E1wrLBscssdR%qBgM~SFzXmQN9+p+t%QPh=_mnmnmn!oAf1i?`7DVe_8sfXHy^l79yNE)F&ert3g27ePI8j"
    "3rMQDui0gM8k&(yYoQBb<<|&%HL%Q0svon53j5nbf^WX(xs-?7A$r>G&Gv;C@h$ot*fI%Nqm}*Cyz9TrV@#}eB%}i4NGEtAR*bPu"
    "hj_EH@cnM3$6UCRmIH4tuodVi^`@@$ad@k+B$KcpmEfgR2yZl+a;UExg1xH+tFo1s8z3-zw;G<|N1)CPKxRE~uc;(4-K)SgtAIQj"
    "(xZ^Eg63B)7b?L6sDl5LU23}qcKWH1vAcYO)_WJ+T8N&9D?jMZ{t`N7SKBK<lq>iQT+p-d$(6MNJTD0o^KD>R*dgq8ei|uz1gZFq"
    "$44e|KS;&|L<mpQSz8nq`4m?0iQrXg$~CAmWO^mO^9r?xTsDIY&hqB-QygVKjGl5D?Z1#YEel!ZgYGb;G8wXCDT@igHzz0$Lj9OU"
    "Jj)(niAYA;(^#b+(~n!J^CCQTQ&U7Ihn+LEv=dA8H(6t~h|brk4h>I%zY^wx`t}25!;YtdennXHIlPb`r5Pr_^JplC5ghSFU_R``"
    "uk>^Hig(6d<$1I_;}+~}B|7dc(E9dh6y#`3avQdEAKvmue%%hmQ-6RsJ12d}f75h++^(}bxsSiv+~;rLeG`Job`;IyR>2w2&eKj>"
    "qyztjof}|&P7Rq!W;L{7jIK-ULkyY$N%@|ohb=F~Td92MLB)(QGoay{?J^Uj30&AqfCPNYA2}!7ZLs6hY|rpEK83Zd>z(vx0Pzx?"
    "P5BonErEo;t{9MZCD^$tupd`7gHPD`6v*WbJXb4NCF!U6-t7x-{wdGrt%&t5m<wh%v_FO0M4kh_zDDD1TbqS<@Tc~ow-DZ{GL;U#"
    "OH%-dsskA<fW6tmlCM7sfAl!)!!70gkX}nU5y)lsP%Xa<bZ0B%EkJ#|PIxC_|EO(Om{ExA3v*XURwcUPwBr4A6+W_y=|gKg!N?J1"
    "@o<#|KzhrhqFmPNJ?O?=Jxk33j4WrDAK|U;0COFK4yG$|{8pLsn>o*z&#8vaym?GJ_R{!Idt4D|e%Q}}ki8qQoH^-&?GBIYL)V_g"
    "zT}`gYDK3|D>_L1y_tBM1lZ_RwjEYSY9h;E1K)rbEl!<*jGEItL@`r=($eW9qRD>vc9Kr%y38$f=GzR|oT;#>MG$`$0aBFHddt1&"
    "2lJH4Z${WESXt&T@xGVwE<o7kG%Qzk_Ncs>i)(kHaZ+1Oqp$`IX&kP+2G%A&?)(f1C+tERiuIP-6=4GvY%EB52bJcV<~RC+va{5{"
    "R77ksO0oKva_)~ecd=TP@xGgZeV+!dI?uxY^prk-bgr6J?rWnJ_Q&-k*x)XA^i=L!Drw|=_L)EfmRVSNO*z;MvBw|z_wZ8?=&*{;"
    "9tm?!dkQ!|8|<71ZyL@11W4)#(_nK0ncV~)^p~_-RP04}zYG0I#pw{0a#r9I%`(0=ElnfItWZ`v#JS1OU=LQpi_CysZwy?&kFVn0"
    "Uy7CKO)@R$GM*-deVx7)D?D9@#V<mSe}^9w2KpE11N?5ene06Wl>7^oa4!0<<Lck}gPnnXHnYS(K}Ad*?ASzqgqzJ7qg?ePDSCbp"
    "QfnT`tTVEl6ZZ69o~hZ9d&-V+1KQyLd7rRr`CZrY08WI?#M2<kZ!&B@VAN^Y*+N*C0raBTggwbhGHX~6Vxn?&6recmhY`K{1W(un"
    "lDrIvR@eou@OSWXY24q*>5Rhnt5bG|O)u#B5r3&4awc+4zU%*Gw?i)v`;Gl+wwX>myQ~QGmPW)8?ZHaPoQpM&*Wvz^Db_T!0h3*4"
    "7_H&6{21qj&uB%<c?E5@J^d40)9K@!<L%`6-#N*V!mu<yIfo)O@l4WHF8g;w&zi%WU%6SOj`I#r=Ob91^T52fjHA_90qDs^j^&}a"
    "zRX9B<3{ckvywyZ4JV0ea~8KlWQS7(80=4HW~2tLyplKaf4c{xJ#wDbS6sl|uOo_>Y?JvlC!)`>36|g>FTpbix77fDzsc?I=E7z>"
    "eM-Oh@3`A|LHN2(gOwh!oK%whhxw~${2FEXCS?Q4OD(8^IY2GVNRy<qmW1^r9avY+jQ09x%y4InZGyELLM!cArvR<+?s>TpJ52(v"
    "$pQ)S@xBkL#~gi!XfIV57+H|h0m^_qs?VR`=cCH#_M0;7lreX0jE%Eb>>Knx@bRyF!#_{YIDMVm@I6yt-S^;{qKO&&|MqQ0Jx#3k"
    "Xx4+*c#maQB_|?!d_vE%n%e$6*Vg8rfjpb)thNSbndyUwsU7z0l6K@s{?96c{J%ROA7m5dpW%pw59nNqXy+wSG`Dcb?%)xyvX?kc"
    "&+_qmbBM;{>IL-aqS=ykl}Y)IRG!{auUHxpp5!(9%hVC*LuEu-a;6k8GRH^ySQlgO7=HE+@X~qQa~Xd|wUm)3k;>{x&T5w4Tj6hZ"
    "=sA{7Bw3BauzAw0B);J~yJiknyfLipLA;}nnEg>)JB*!^nW+C_1)5Vil9S}yb_+MrOs@0*N|)Xrb^~xj8obket%CA0JA@@Bie%O?"
    "2|G>_bv1*yqULFC<J&U7VFODo&Ln#RvC>ubpq)s#oi@;5k_n?C;T4oOnlhQ^B_k<0L+L)2Np`}Nlt^Q_HRM9_`#q^Nq;(5VWntv1"
    "0WW=&n*!Zd0Y;W8tL@Z==0G2wg9WSw|Ckf^D+kPw!mlgy%@~u-pO(@*y_{+79!Sqi9h|KsRq=zUTc+Gb)aJ$DnT~1HcUKvEqEknu"
    "r?D##3G4ZmqZt{ajDSnD62;@)@gu!Do{gF0qy!#!e}h#UZ`<Qt2E(5kWq%Ip9Qg$3%w-N}l?f@Qdvq>%nCq*RA)V?czS`>S^RRM@"
    "XM@++V&*#+ybew{Fw4wM&WE_~IvXb~RNGC1zD|c-zRPuNHhLF6_cm{^tA#@Z`_f&z_|GCfe^Xh5guz}iZU%PnD6F&C;%T@`z|;#Q"
    "2L7U1&Y852usb5r-%*3$`}p`xXya>igrXBpti8+2c#4sE@Y0{~9WWX2g(+bq3OdMgUME<2ANSBmg0%X<HUF5msf(%aO!qHC)?~^|"
    "fcyHB%p=s@JQ~wE`Ky3T`z=QGv7X&^a?&-#rEy%xxndG<-DG8^YG<0*0Y-Qxi^3a8zv^1-PzJ~PX?`-TiZu83Q%4~4*J&GXbqfa$"
    "0Ap}uR>u3@q&TU^m<&tNgvtS5$3X9j^Iv8>2c50h-^-AyBUBP-a=WpJ_x3^ZWyaBQ76!StUS8*OGci2ajPhQ91RyTwVWF<P$?<Ku"
    "@B!f2rfG3B8Bf!c{)J6{8BhB+|77dZr{)7h+cKwqA^hDJ)S1Uy%P;DA;9bOG@j9h=x?jiX?cMSk2WPwcS!Nubu|<M|BV|0|re3j7"
    "vtZU>0h$HL+Q%1Y8cl@sw&LRaIq>>+;Pc(wk>pHyCSs7I*j35!R);L@;Z&_p$fnabB^O!)f7`{pL`ljJC{`_mSg1XJrEF6r5Z$@>"
    "-68cvw>gcT4wp!gvuNQL9>}Ylli|6cM4dh@cy=^RiHK}3<|kmWo6;oe$!FM$wA3lWzw%Q$>Fx(;@(iu8>Sm{h_wiqLIK0^i{+yoi"
    "*2nx5?n8fhPutDB!^A|sb_)k5z{efuC#ZvY6niP>3LoP6n*;BR;1A%ltJ7I;JodQ@wN-}SPC#ZA=#9t*t`eJsXZ_3lz@%{%=c=D0"
    "*v9?EZnZPr6_IVU*qiV43fwU-I(ML7kCEgfa#2tGe-$;N-kgP70ktmRQ|{H&Z*6z{eNn7YL#(FsV2=-d?|1fdaRGkHA0>L}_p+4&"
    "o6PI%ay$Pq=OoSXZkP|9%k+sii@%`0G?FC;K13?yOk*IaIkuE(i=8{cmu%kn0p=Yby!_M)ah^<08Ew6c`@ljn+fSII57`nC-@9Ww"
    "(%8sn*r$<ZhgZTI;y(j?_zKJXXA7H}mrCoby!V0s??B3qVV94@<_~Pe6%IqL#r_Bjm7Kz+@(VOM?H~tuR=_Az-fHS<yPF}@Ba#^L"
    "U`+>@S+=`vp%WZ4_`WZ5Gw&m2mb#<nhy}{>8+bFs7I?e+(3m~y<8JF5o8QeDAjNC&MD1X=UD{`R>cm%(@cQs!7Vmn2C6}<xzX>@k"
    "4KF5G;Az;$x^xou<^cBh5tEk|+b>x-_>LnM6JIJ5!ShHz1>{23uRBdgTzO3STC31j-2XfJMbXS!SdfNv5!xrLNGrTcuoK60Laj^;"
    "HCi=QnjYgBupP-fjvXVGyfQxh8NUgMhlfSf^dyfBO1HR&m?^8h0gv>idDjRg5M-3fG4^{d=6(=q9#fds@hFz*u(xrioY0&sv;^KX"
    "pJw+yV&T9mN!{?L8(cBi2okV|BX+c39G+#UJI|(KUEidBoD97Q;wtAL_1F3Nxa(ZQ9csQZEvT6-8i-B`lFAKNClTbLd|Krs91-&T"
    "PtZHikgrLqSssNK-o>Ty_Mbuf8&IOH>j`&soK6DnPYK+{{0R@UR<MTYY*Vw$l+H3(t12Yb*22v)p9j-X`#PSe2%f1Y{78PhSuIMB"
    "6oXz*4xP5SO*I;7#yHLCJzBx%5Y@#hE?$g1t_+`jB$(YiPxJkA!EJ~n4OV3XOLQtzQR3(>G<FAepd(Of1o%-Vvn)X*5yM3}#cnaB"
    "oSTs(_}}T&*<A2jneK?Br&_7nSV|qZHdhChd)6e=<8g<La3cyA#crU4LO`>XAk!Ubn{5ho@+xovb3y72O)p8aZ4w>vpTy5M1FNv_"
    "AH#-(T*rKZxc6JEM-T|(707jY%IYp*VG-y}8>uC6gy>0SHQWH%k;%D-`CIxMen{BYBaprFBsgp>pYikIr;~nR#2QQaaVqUkQAVPt"
    "g5AV3a*X?p&g$uIXQh-d5m?<Jfzh-N>r;&GE0c@N&P~9x-se}P-_j0asl7|LBLvx+fjk6H`U1y!r)(->p&=CVj@uM2VSYD>c+X#L"
    "E%y_rEFBNLW#3A#8u{Kdb!yW;{6B6*$^Rs1B~vV<RhaN4KK+f}vRU;cuRHEtg0@mQ-=WPCW1E_h?zSAQ_mA2%*p`-FgWv+oc<b?w"
    "<IVMo&<y)l=E+zzaul|QTRJ~TxJy1%#GJy<Q)w#<icO(mdFf?D7D23+@Egsvi9tE5ZOt+%;yM1712K#%G&3i>FJUL%HKPP=1Hrb!"
    "IzLWT;Sqo_AT8VZIj*n0C|md+$aVwB-ciproA_yZMzD$VJ&&-ZxGgp2OU^6d26WjPbJ{GVLFwh7%zf-yI$=lhchE1X*t~`nEKkB|"
    "_Nz{+zX@OPvaX!e(TDjpeCCcV=#{17ri}G~&(A|@uR|I>;HJS8M`q3rLmYFAJJ~XnQ>IC!@8a>0cA_4zrzL3?a9*Nj2b)nT<qL_^"
    "E{kj=)$nELW^e^?Y)5Y;f2gzNzZRY&SdjJpOkBA!J<1jNeOS<<ie9BpuvGe^z;UG6haAf3kwq=$1+7StNj|LSh(+Mbn*cjBFmrw3"
    "Za?N5Jt_Sg(zQ@nVd;uVg$1~PH>#?vfP%2+@eW!Pk^Y@S+L7}ZWTU*I)**PV?C?5O6x|ginSPnobmKjNhIS}D=f`7xUdOxk<d3mF"
    "gD4C4a8C1beDA1T!nus_%*q^z`Sg@C)(X4zlX%{<uv|rjA&bk9)J?2K{2S1GODb&9JJ8b)`~qH>UvWP61JIc>K>R(hZ{x7PjZ7lV"
    "=D%q>3vW=0a)S1TUH{39&=XzBXe45VV(2Q+z4Up=3_V9HU1V-UGN17d!AE?}4LQLR9J?svkQr|z&g@GiOn=?CB`Vo(nf8>!=?u+E"
    "g#SGsBAo#c))*<CDq?rCXbvbReSv*QN7N$IG~Z>JhxUe%o}=!OSo+uYhF$#yHoGyc^Go^SMJmEu<)YSjw|jP(Q(n18OBmtrl2foG"
    "SQnWIl}9TEUjnM$falq-6$rzzN>_LezPp(d-Qif%YQUQ-{a#KLK1+Xiec^9U*wM~fyTx8cR9@RVN(b@Y1+mLAtwPR)_v!gXg2pEC"
    "G|X0{C9u{Lp})29{D-)+`3#@f6!^jx5f)-T<+q@s<|lq8a*}u0PxuXU3>rKFKC(xoA-!O(@&d@l9*rLZT8mT+dv0|0S{l#cePpp>"
    "`GD*DV%_rqy=FlF9H)=tn=r2UJG*wSzksIL+P1GN=Rl*Vjg#Ft^n?A!Kjf7I0t7<g2icA2e_ir2`!hUcK}bP-6sG)I;UrHXy=_@_"
    "rf?9xYnbVR7^(<lnPKyvHGTb1AUZeASH_!1GV=lEA@hf17yQhbW`WGCN<o^Ec?KX;%_Wx~eTp!@N8KFDH}uaL@UQVa%8_r}(+TAn"
    "K*$mPZ)U@J*u^8AT48*zB3-66HoMjah)fAn%Mq4)N<ChpZ3mf~2zz)5>$%1s>O7`(EHZmpvU!P_`5*J29-(M2SOl7r1b^I*=i6K~"
    "!pObPYu4o`o+_Dl@C|tIUZ%O6BvL(i`egs2vxj})i9(30>X9(-Bx-%rfBRx2$10rk!hn4ZnDJGcY){(k_)TeA#4^iLBw;EL;BjZ3"
    "pUd8)(Sm|`jcMm~qd%RCW(V-cSRRH?Jx$RX0zb2chIL;^v4(Kpr|?2E&HQDb1zHR9_wW)i&`Np33C?`G+B@s#hW$TGFVR#Ecr(li"
    "r?+zmSgbfK-%-fNJ37fc>c671mgwP6a?Y8~v-~$;*H!{mh2a?lZ=GbBxE2?w$%U+RX%&V)D-GM<De!_D?-T^?kq9cJSo4BLFQhi$"
    "4)**QB;c6VNl6vZNALn7EoFfDHnE_ITqM;1iNM4%S1$p$y*%)khp6BK<ysMj$$vGD&tfLq=hQcq(EN$y&E<C|d5<+Zmo;5DaCDwk"
    "1K8<e^p#Bq;>yq+mUTR8--8UC#oD(9R;>UWa26Vo7aH0VPrrbEhG!CNm8@K@!tT41<($sd%$CQ6fR;+aiqD|$HB+6;jS%kysV*Y9"
    "J$Re$bbtmS!n)0;%rN-A2H1U>1t9V07w{uF=)Q8NCy~sz3*wy$;{9{dOwDwqaVLDcDJ1C^9>^2ndmFHDy|_SR*X>07cPaGsEYR}-"
    "Aos152CLSU_Cf}BavQ|LQ>h<TPxSm1Dq>@^t%l$J1D@d@ewV8`zMhDbRTj7Vnok!AOVV?OV)mfQSP6Qdk5O(bPnp**0AW|6=OO!&"
    "Wh$?=+P?yi9QFcsNMvVPa$1?-4y?dPDr*068%27;m(Mdl;7P7wuajsp?c((+%_U%CuW6l+{3(~7=wyS(=mTr?93S8~TbOIX9_FMW"
    "PH}D+S&$YV?&E(E${RTbMeAVddMoI8x1HUF>t#0;X&Otnq3~$V#S>b7Ur*z*(0ygZk8&3!(snEL1~cGkOPa@Jo+nqQeP)+w7tE91"
    "k)LoEIK$)eJ9+sJO19e~Mf|2b+1%pt@Fk-)-&Yjguob<4Yrm|vR=856FDayXtSj)IL35k~rWi20^xTvNx?jpa18o5P+0kBBZ>saS"
    "cfdZ+dEJX?Hm(g<;(wj7(3M+|v3&3d{poYa60=O>IiqYLVr8#r$LxK0$GUpPn$ETOWBa5LR9l=In~r$n`qr~a&RbsnbT2a2J`-FY"
    "{xGejU2L!M8_u6B%sP!}9Pg&edJZ>*#cStM?sKCR7-_Ir((^B;I=A^v8fE{m)9~{JvxlVmyrSvL*Wj|Qd*3EBcjkwigopT@oU*o{"
    "*caQ&tQUR^M9UGbiD!>BM)9^xc+IC6BoQn11J}`7#zK()>99h_&3Ae>Tgy2IEGf2O3-@!Z=3j&j;_=AX<iU26-^8@xN7HLK%nS9Y"
    "t!5_Ubqd67U4O~y3u-)qZ;sK(^AesSQSt%s(d{V(`Zxx=cm#NLfUU}{or(DV5-zFhnF#Ig2i?jIME)~3!qd$Q3Y&g**aoTRsEOF%"
    "6tL9iR%Sqjxr^(uOzbUhCLsc9VTNG6jsl6a;qH8wT51h{1b5f~KhhY{rJNPM1Y|j#>joAhGKir^9O3MjER^sI_Oy)<Ej;PZ=kw-U"
    "e#su!w>ru*VOjIjw~!%W-**uI*8~bUq<Q-s)Yg^!a!#J6%qdG?AD=eGoL(d|!+PTBB%hrJtDeD62Z~^iJ$sLrkkmOzx2M>`GCIpt"
    "_)V|j4Ps48lLU)%1Z#N~2x|y`MdK(Oe<?Buy1Lvyz+a{kZ8vqaUiTE&1s3yJSgG;@l?d;eoQg(RD&VH#-3RMAf-vS?u(hx*2WT?K"
    "n2q+BEe>ngh1$`tZibm}?#685p}akHsn^eW8xfH3<e$avmxCpfNw4>L0j|>ud(a5hT>8!n17%*}HGD_sjJY(Dzcf?eC)Uv;rXN>v"
    "jsv;80_*!%WTktZiaG_n7tBKYMZzSkT^%QPsE;yf<$$%XLlbxfWbZasyFGmazkW;4q@{;=zrNc8PR#p!hWB!LdeF~v8_y>;pcn3Y"
    "hokjUwK8YO%Fnm&Eb_nCe#8LmMwCUx$>fq_tX-n+X!L3l7k$R?hr;)+Y>ASOSPBeOjEZ}A@pm2~n2X#ka*4k(g%GjDQfHfzSTE4k"
    "O6S;%s$U5ty!2u0YAlsA^AIgZ>n(-VxDfTR&&bRly9lc`0MSTeVAV3zglgH;a6U*|1#^INn-_UgXuG}Pm!aR-I=`p&i&+YLbrO~|"
    "AFP0IknZId@ZZtg-+TujzDfP5%sseZ7Tfvk+ka*L1EjbmO9g0ESo~z35lV)hd~Bt^GY1umsTf)XJTZoExT6Eh(_Jg`hwnj4u3>Lq"
    "qiT@V!~6+wz~6QZMXkX$c+Y93u)S<=!e-~<KkR#&$(Mfq1AN7f%(%kIemcD9@3vH+QJQqne~yS?7-EYxX$(COK2gCtlYqIUpCcW%"
    "yP*}{rCZ#>3g_rac;_p?tU;~+7dEA*xVrrf9#+^m*4S<&v7}gK5BFr9-x5?-w%0T|8qcd~o!P_Z1I^9Hzy~27!V@y3MJAX34pcW*"
    "**B$XbT}-mOeLAE++>D?t@985P<sWKr8eqc;FEls8~HRLmcFOzz#qcNm<Q`~koVF>FN>ZRdEAzTf3}&j(@r4qCcP+ZW#;KZV272k"
    "m_gc0E3x*k2Wu!h{~i`LFgaHcv|kmvSjrok`VvioE%_XN^b9m&0(@zGJvF`0$89lXg}jaX{YiiFTzUe}@eU;FzVHCSigzSqERV*j"
    "$tr%6Ci-<nyVCOkft~iVW-M|#x$_{CFL6sF`cfWG{;77~C2LpHGJb<U(|Uv`Ypk#LyJD8v(j@aX66m@wlQ0EiH^6?~;uK{bXZ|5g"
    "X1q)8V-jSj3SGtpw$n*pIuz0n&9>z2{2~p7eeVSwzoNC@=O7C!fy8gyDYh}LT^V{+h-&){>>7B;X@+%5WPY7998Wc<SfFGm-V}3R"
    ";Xd}fJ;P1-kS)zCsetlb#hIP>Y+d-zYut_!l&jq55%e9j4U$E#^Isfmv6pr`ueUz03JZ#qQ{uC*GtB+%7m@GX{@%N$4wvCE@PTu="
    "16MU2_<wx89!KjGD08MtSUam^0-~X4)xs@)aMJD2G&j+-qT?*~abM<?6j%GMGjz7@O|DE2=9|PS0?Y%Pa+trcf(Gtz0pO|6+2NT$"
    "KDi)geeBz?iHkDpL37e}_?@}b14vhJat^%dR$GADz@~f$&97|NIOpjXE=tjwd8ti#orI_Ib@dtfVP9UtH=m`fEZOuBjg(#s;Me+E"
    "&+SqICp$UJ7c8@q#<0w+ZVrw32DWAxB=>``=MPaXI-~d{3w7g8_+3ku$+%?^k-kd}b^hFkRK@JZUQ6Z6Iqdj%Hkn0llE~WmCS;46"
    "W*RN_r8sk$Dm$Hdy1Bxo?XQ6mrlc9C_*7V<f@Xv8GD7AmQd3?`1L5nW%OeB0<!}2n*6dr7dVr491GY(KQ?#bF_G|vtJZ5Bm*O!pM"
    "vwml@&UB!*<`-yCf2t5}W1_KL7JNIN574X7mlKez`pPmdv0NIT<{rG!rtmyHueuH?zwHY$PoO#64)W8<8lA-`)7IaiqJabaEDICG"
    "4Zi5)XOnrZFEi2#U~TR~N(9LdBuDF7JUc>XE0u-RzHDT&Pe|DdVssjIj8<cGi`?QTfM8Cu%s6^l7>aE}&Sh#Ux)5I|ovcTpRX2GY"
    "U4m@9i@4}FmipbNXufhCAG38}XD-_qGZ$-L#u5IH<M=5nWTy_SZi=(h%ru2e3de9&=)^f-o^S0Sokx^aYk+d%8LL1h??O^?(<&f>"
    "TDa~Opvvyh_^I^0z0EbuTO5RRXLmBRGWR;<IFTO1Gu)z6UKcaRj-|rpB;+sE{t8)d@gM%)IIKX1c9Dn&egddSawgk2XC^O)Ot8<;"
    "?j?<2{KxQK!uJ`0{fo}W32H5moNeFa5N|hGDD*J%a0&779c73K!Fms-M|l?B?LLpkRb(2;HLUE1ko_SnQ>L>6r#1FBBDxW#+^jnD"
    "Dg{<-G(Qe$71rFZ-K(DP+?ve!>GiRf7ln}+a<hnn+=n*ktg&0brN3h*3gCY&plM9KAxVO@gS6d$(;S1n%msblf#;e+9T0uxf|qGQ"
    "RsA=-f&Oa``G5X|+{XjuNe1Y$9Ywc+4Kp~q&OJK|&B{famDjZ(@bFFCHvy<sI(YNi4)CVg@l78dWgitXsaza!c^><?tsJ;#AF#tz"
    "02*(J9hP{ss;OW;P`2J!*mvoH@oWS*O{#+~LAHFqv_@QuA?aW7F<(x}p2V9@!x}e*{pzf&X8U-TyV^$UQG8`EdeG}<w3E=l-WR7-"
    "-4*FUlUVDl^CaZOWWKeZ**#fCXJ!9M+iZu>Th>c{)t^g$ntWyj?|4{0<7i!4_#p$jaAIA<v#){25iY4)Qf0@|gA!0C(R-X%b6kP}"
    "=V=raOEUK;orM#!qQ8b;;6$D86}@^`xu?TgLFsEnSq67EE1|Ej(%8Y5;b&9$1h3Le>l*D^jKy8Ds9fZsrtnNN%%6Ch+NL~r;|QL&"
    "HZ+JHW)3A|m#+1_uJVCL;Hlb~JA6=i2_B>IED_x)NFiZw9DSBlmZ>|bd`l~ee$<%{!(r!_0=*`}>qRSx9L;e^Oea~g6n-!beiPqS"
    "pA=O4C3;hdg#Y3`H@DK&o63pWm3fIjpn=XbZX5pt%S6!w>6KyOi&JynYUm+D^MhS`z-S%KOvfvKZ}jg3a|9K~q+z8>QC{eeu!2wb"
    "KhYSn4y~r)W{%WNg&%Pyr<A4^5BE1lyT_xuaV;}02&+EJ{9j@0NYhU9bl8?I8X*Ohg(d-eu$tooBVkdpQak^(dnFKwc0>fQ+1{eb"
    "?*Gl7Z&g+vyi<8#mecrlS=gf=Y<Hcb^@!G)-_aPu)$Fpbna3nNjm)|&3LA6^zx@<%C?`3ocZ%5kJl*>OHuWuF#CXI*u{y!m>eS7s"
    "ZIkJ2xp2>NBt2Up8fQo=S*)HLKlpDaE=Iy2H6L#$lZ6M$Jb2s5`75EFTRo$^zldu2rMLz6aBBPYoLKXOnP{fbeRzz!+y}UeXgnf6"
    ";RWBHDLbip-6%6xB6hzwP)9Z3f*kY-Pv+MoDg~~{9T^yWC9O%!PrTasf}Z7$q1AlTZ^=FArWMxm=gc$k3}0atr2nJ?4bi!IRx8Nw"
    "s|H#1q!px|6DulAa8*gF8$YJ5W*OCW4yBjl)4|PYbHktT0@Ktj7aZ)&q$hc^ob6zBni!Xs>se(1S_WKKTUSlugc$rCX;-f>y_Z8w"
    "6rzioVLrtL;oZ;S=ErcizLC-1FzV>P72nDI+glo36S?YtZ?3^ser^U}-_Bc!r94}eWs*xT&DKlQ66M}xmA%_qpID8g|8oxPn^X{#"
    "HYH3RXkGtEC#RAdaT`QVhKgmR1wIR|F-hh{dkS`@iZcvXU2QGA<So93Ri2_%iusk@<bu|Jg|s6s5jIG=b?(ES7NQq%*LSh9LFjwP"
    "^}=%kFFEh>@6IFfm16ohAK_i+L-LpNBs<za$JKG20ze&)(G1%lbBe?TNarS<ITcd-k`uOBdP!K%k|qERp3^y%H_dsxSy?^Xd(DY*"
    "fdl0yZwTz-w|Rig>hAM@N|(;QUAWpwKBiGg99B9GSWe_eY65;{i3bbORAs?ThtG<q!HC&T!!qrqRzT*$YBPaac_&yZK-)n#g~2&l"
    "t1|>|jl=hIK@M|S(&-7V@}S@1-cEZGmfDu^s`psB>QBSY4um#7Zl2{y^c%jn2r*qFstK$%k}LaLaLt@}%PPPrY4~g(czvQ$zC3qD"
    "dORSu!c&A1f>ySpcj42P1M~NzZ)lfss4vx_7t9ny+vm+e`#L1y44y12Ei&D3)pxm&ZG+v4HRHJ%523&KKH}3DY8O+PHe!|EHp1d%"
    ";Mem)ul|M~+Ra^@6y5<ueax?hRbS2D!#_)pQ8DUoO4BSF29ME|Ry#5?<3}D!CFvP&f5xkUw_{$wXXnN)vl1bd4Tj*y<m9<55MpH#"
    "&V8BM+kifxy?h?KDtx@TsVa6LdiIlw*yk=iWkw+y{TvATp!tc$;^!MY%4^_0OFK<`!X)oJcL>DLPEMwmGPZfm)yu)Ua6LR95GYpT"
    "Peg0kAzyVghLMSjjk%`!@-!YrFLOzgij_aYSxs|1!*<BrX}`VM$Mtwcq-HY1`o$rlTS!g(^Dz(XT5ghQ<34}K&*JIVLtf;RDP8Mn"
    "(|EXIVWTMPL+WVGn=fp3t-jsQ8)zEhx#PS%X0cZV_Udo=qd(${Q4u?eh4(qH-4#4;x~qKdReK=u>;e3FJtD$y{VZJGNKRZddnbNV"
    ")YLIs_zUwY_NxlLz{dPWTY-5>IPZiu*?rvEzDtGe6>5|^*Giw#Kit$E6&@0N&L68*T;k#5Kze!TGwi~zRLUme+r`zdWTo?5%dFy3"
    "h(FH&Wlg7Mh-J27t;&&1mYExP%5O#Gtwi$!xpZv2+0J`7<Rqm>BC~^QT+ssI57^6((xX%gw)zxs{o^#yzNOwu=1LsF%2wiGc#~4F"
    "#BZ?lSl$92jo?0WxSMx}H(SXD4CG5rTts5by8L?Z@wipN#X(`pyUfA}5`cbZQA8mzQAJqn2Nln=`9nmO2Q<Sbvx@F150L|HTm|2F"
    "-@n4|YyI#ESgyyt{CFmjfakmesa@k`Ld*@#%n4hMtL$llbhhE1S@0w$`AvHjb|A0Lw;7JN$);7kjqGpAdOVYVq-ls2TxyT|Re?Ug"
    "o!K*=qIit)hG)1rl@CnD-AnTbCkMR-Z1sai>$mu>t%SXtfGF@o?xJ;vYxz7qk9hV8*yRBvw&Ei2b1Zd;P1fGk6*?0|PHS^PYMbz@"
    "eBLY$#vz6?^i8m~`I28Ur?@{)A?cneMJMSK?8k?QZ)KX;Y_6<Tj*}59T*g{WL#!@bv~q@e6R}4eEe}O|x$fyy`Y-7_e@9vccYqB7"
    "`<FMvA^{oz38-Z=boJwKt#^SaWU{7(wfxC`2EP%}6RcE3pri3#sj#Gk$V|>AyDFBGIiJiq@E+Iri{#TzGrI_pM_>Clw^eq*dz@%a"
    "xE6RI9&&nwrDA&#EFddqOjbPKT5icZ=uz_=tUzhl!bJK!JRffw50pTP*;5t2O@Qs0W3zb+$i%FIjufPiIL%$hSL_9yUsM$Kc?$0N"
    "JFH+l)r77jDIRQr)mRGq+1*x#9eo@cT9&%-Xj6kmMts<?gDmrM3eeZQ#@!caX`hdDq3hVw0VYHNSkQL<O-1vJ@6F;dG#ma|da|oh"
    "F7;nY$|PHl>KWe%<ClfczJdtulz+wwdMt%&@8({J^?pcy-mPUf+70}eUljfztQ<O<Y+lXiNEA?$mQWdU#|E??FB|;;n<^3Kb2iBw"
    "$IeRS!gyagbD~}RLui?OnO~wq*qOyF-rx%MYzP+wqT0^clLy%H&Rwpdr=_v_rUziBr$Y<=wQ^!s8|e6?9SX1aIClO=*w>9V1N+pQ"
    "2jFVwwQ?jYJ%>L}VX5k5I~Z1GAGD&d$-*P}Ip;2YM@=+$F6TWRxGbKe7NoNg-g*|Vr)TI1+5@Xm-E79XeS`H&26|oZe~owEF0)+d"
    "knLnTYoC4+KD!Az^NZ7)Cpf>+Cw6#fxHAz5&7r6#T?Sd`hx^`ze9z%;A%l6THRMq+NNxTKa<EVHTHQ$U&HW)aqj|Y$LC@Q;O$Meq"
    "NMG{PHr}iUs<{R$^fdhTwT$M@gLrNky!&*loQDWR;^YF5z9g+Z%1TeddnUm5%bw<@mHeSOjn6fsk+!bA#Oc1rZJ_siuu|Ljq+b~t"
    "E>lsm&^$lQK8U}B+p!>JQ65=gfbt&BDv|!1gUS+Z^dvTcCP9jY-{KX1-EQ{J8o{ME@b`IOM`vsOMXW|33+P8Yc^2%ft2H0#*nuZa"
    "UhL^I{H_{RzzPlL(s=u;oB&@M;S{f!PFb5o!dH_^JLF=h6D{Tw_J)6uUUqB4RtX#8_3$sY8W40)GXhEQ4dt}g?h)AaGVrES?X_9w"
    "hqa-%Od_7GH)LZRymwZ1xQa5qp63&q+quRw-KT(~8rTg$G*7`t$oxy#7Iz^<&xr3qdP@LvNiXXrdY@YXRi<(qXpW%Fnl!`Q)mnyH"
    "xaTt3V7D9AbI$ufJ~yD9ZJcNPXU*3JRtN90S#yfJxs>;hc~Jjw6~5(wq9wtO{UQ558?kAr@a!RtdSa=cxy&y@LnK2qkDoTuJ$P5+"
    "JUM>>-hh0UC#eZMZJr4h&4{H3GtgK$&#qxT#P9SZYu8a>;C4A@s02S%NoQY;!T$G0jDAyN!M^;nDFOL9#xmD-E56r5=1%ZfnGH>C"
    "B7Gv;{q+xLtephT%>v&n^%*UJ2(Ka5O5xl(e|;|WsSprDY3xP^s%t*Q-==a$YG_}x&zmIW7^{XTdm~?=xilD0(gAq%DO)BG^KkZB"
    "JXWZr=C{)M71~Ollkix`)FtTxdI77jo@JI$JguQD+Hbp^>zEAF-z?S1BQ^1+Yk?Y?aBGt8*wQ?fhq=$%2k~zrq$jKPhWPv(HH6(w"
    "AW!!&4Kc=_kpF9$zP2!YlhwJ=uXB6b!T;J33lpci?ZXr0)qcn8_|qObXszY}Zt7WdjGn?}f5<U%T=hsaD+zxi6B?JY)O%#1)|N8!"
    "=yIPFe7Yg@vtz~&kl?27oMaCOAc=NT)y$j{b2J)vGrL-R{qr7LY`V}`=wA{&t24oS06z()yv$Y^LlP-^k}Vn}p8jhyhiAiPBTlhz"
    "U}bkQJ)ABdd^nv?G8$s#v%>%1hizyBTxL~Ign6kluGB`WW5nY~ZZ-g0DEXyc^fIvJ4z7S`R(b{#on_`h_DW7_L;4P^6MW_R{eTta"
    "-qrD@A?%1m>B0r^J0cj;9GW2U==p=ZZxi@snKUKnNV4NqO~gLHZ|VGi+t-x|FZxe@lBhXB&%T^Y&LlaDpUru6^;5Nj_ByV88v2$*"
    "Z^Orwa98QcZJaPyx;wIvPF;x3wh`W?h{pRdupe>`wh3N(6Fk*zW%4OV)u3Iwbe3#bCv!{RO$v*|cLG}4PZQ%R*>8he5dn_!hCowp"
    "|EGS;p$E3Y$z&Iiw-;{BC~LA<=i-#6=Y!WY^OcMzkm<EqV6lti*;-L^lhw?JF2}*!$o#_U59{A-X7`|I+Jig3hEGbi>J04Z7kt%5"
    "S%Qw@e({?55f;N}{wG$SD-nKH@?A|J71E9H5x+?vCwFzq`IUlALkZp={)aXt@}%ibXCUo&xTj{1T&)_+gB>dd<dPM7p6lV6lg+I5"
    "`yT_6qxnITSruscd)qcW?5{CjrH9h$@XSzOJ6bDcE?{l4=$?qQdO(v>y%z+|yUj6~OyIu8zxVYlGRiX$wPqpJps4m|@Zi)EHm^D3"
    "Y;X$E?#TPVDg(J~dc9yN^BZ5X6A;-H<L>lk@GZLuGO|?rN*;j(e2%@B+Q#j$*itVnm3twrHjY(<6s-gtjL5mY8w$VVeC{8x8@ZH!"
    "f__Y0?A4Bp_D^Q)<K-+otE2cE+UR`ej5I}Xg`0{<4ge#_{>bU7pz!OE)^x3>N>?clYQOtEzU?dxpQdf$WlleDl^tq7fSvs~QpG#x"
    "9Jl|5z6_<C&3;8L=yWmf(X+e-QC>A}z)$i-=WkmK(MTV9kv_$~^e3rjkI^Y<_u!+8;T?sEERRz#u+eF6pZ1>(=C^st$EUK|JI<iU"
    "Og<gk+pY}<>1nsRn}dDC9TyQBOfU!hx>U{i!KA{cz5on29lDkqsNhAFVyR0jNHX(QkbhRH!*564F{}KEk%`>f+_X<YkEWY`foi5m"
    "%-iYDJM6ZIB-0<(wfkUQe&V0)$DW+D8)NJ@Je@|s1G#io=Wu6WjbfG6ROTRvB$s!#Qj9-@TYKmI3bwlG1q)t>cRGEXf9Nmow@}UW"
    "&B6ZOJ8n)p$bJcAmH>>N%{|3eOhKnBBI6C5LgUm1{exIjveH?!Z$@mM#3A#63f6E-w}xAgHpZ^9{e-nDGQqtDjPi*&O7(0B^By1Z"
    "R>LYZqL<=oySJ>)nl--yD@^3QKz7TOds_IurIUA^R)*ZyX`2n9Gs`%gZkfWi72dc=DAvZ?q5cBzx?e8%Jk6szlmp1MDSQ6=wnW?$"
    "&h+s5fUv%eqUO9Dwsa|;xfn%RdhheM%D5P$XjWHrYyki5Y@~ZOmGanzoET}Bo(zdROPjIRZ4pH#0FQM=^j;`D$=$~r&HC^huN-xA"
    "Ci_zY_nbyfeRJK+a|S?)UZ#(6)jZI%t=NSFSfjdFi({}G<(w(zRi0zlItv3;B4wyAV%2A$XZLJ=?oG?7BiC{Un%u!HoaUvQOW{{}"
    "KK~NPVm}S!Nq4w}S!qhrH!P>tKH~9s;rjx<OjAy@(~$U7#HR1q@!Z_|*LmM&!<v1<Qe}_<WH{Y6myC^{;2bnL=pQ%5S?nJ$6=|`T"
    "&0lC<2;59=!d;zMAV`_LEvGgWu`2W68>^A@kAJ8q6pQ%{V6<L#h4xsNfp$vvdz8IoKDYCvYs-$Mj?nx;=3jb`dwO~3gw4g1=xy#F"
    "*nYobjQE3-d^fY6#i7q=5xnXN%{C^{IY`DG{I<5tLEt|EpE%XcRl1+P5Ubb?h~X;FbGn-YW@*4U-`asjs$L7}sd{npbmp|jbK(MY"
    "!g)Dz)~|qfDa?JW@Z1@^!!_(lS!xbz*;jey3)?-Wy`P)cJ3SGT?Sq{3pyvZC{QWj)KXd*vuEyF0;nmYLuj;DR3<rKpUJ<!%+Vf3s"
    "H52c%dCZ@dG{PfgCUBI~P4wd%J6?L4U}IYFAKU@&`L&-LR;47}_9cQJ5L1r6!u`5X2m6aj;-;|rrJa6uEM&B%-_zdUqKOk}5RcGF"
    "9CH0CxW4pOOXN|E#`+V1X3t@L@0tSk7}lS>Hi*Q!(rj-o)u3&W33NQ1%}yg@n^R5mgT2d(-6pmatk6_H)t|xpy}NP!y)7n+O(J-*"
    "O+YqM@mmP^Ii8n#&zru`!0w7NCd(AejL|?`UHPwINiz&M_9=Q7n%vQrvyUUPUdtKI%0OEig4ZbJtg(yfk~2O~Ha+Uy<eW4oqFKoc"
    "JxZ<lGFh4d3vmW<-#Kn*_S#s;^IxG~Y<uZ*2!({R6LH4V?pkvW`n}fQ!XMb({A75tzr^&jS#3SKL)pz|kboTO?e6Mn%Q4mIkLYK="
    "xM>P&FCE)Ia(h_e!;wL>n-9}GZx+ksrkgy%T*NznPG8{}3ThlD^U}6BL&D!=4B|1~jf~3f0^iXSDB<JF52*^`iL=r_Cd?P@eeUDm"
    "<Gs*|#!@Ft_x+kY+^I=B&2U)Y6#V@<+uxj^U9j+dv9I0v6TV>U#&z>v3$}o@K4tUR!~p%L_CGq=IXcBTS}*>WnQniBEt9-btm1)7"
    "iWxS>T;fk4`#vJ=(I&giWukMgC9~5XJD9=cBNt3F9*Vyk3$y^FOP8=xCv9D=PcqsWoRwrc^c_VVKOn-Cxnnmp+nkD>AE#&5OSlG="
    ")T+50bY7=Hbp_Uz)7*2gqvx^S(fZSD&=!}Ds;tJ+Y5T0Q8636&-bGTsUD~Ge0!Y~qo16Ybr2Y|K3cld%;wkP#>)XBXRK?*}?*hjy"
    "kJR%m?EWC**(@enXM9KNqXXIv5rMs!L2b=gJ>y+WQlI@9?s3G7FvsCxi`bUt5@M)xeAHd;-S(3Fn|2OXV4pJZ45t3>w#Ws$mU5Wa"
    "c#fVz=hmpyXyg#5+?i!*Ds{9{Gv9+&!VAPghu<?N{jBf@&)Tp35aP2`UO_dTYV-?l@Vk3IBdR@u_^Sd{=8%~bj-mHyB-P|4Sf}#v"
    "U;_~I)&zc^L&5`{RkK%5XL5_=gqOGkJF$tMP)72iDif!GB~n<BLLTkxl4-}{*Uw@Vi<0!5N=L~5cK~@Njwal<xc0+GPj92SWW|=a"
    "Rwd18HKxB{d#@{2jGpsu#WTf1w@$H4seLeCIC{MY7&Xde8bPEZ^G9R#=ZMx)-`6gR15R&x%<h5|m9YycCy(ZKl&*XY0cvM@(Nxax"
    "V&Gw_KRj7x)m%68`Qr54#?W}~ZC~QWI?1-GB3f3~xkjdmUG4k|4_(sz)ckG+yPx@jbp$y!vW4i7d5iD5HJsT0JintcTh!i#b&^~%"
    "{8}tMXAAKn*yQ4Ra^@)$Lu0OC`}(ij5$tkBv&8A_+za1R=})4NSwe$N1$fx|f#(02o^BM6dg_bBYG20Nhxsu?8I^%tj>D5BXR=$|"
    "gLH4SHRv6;01vd6{c&~)7Y_@2)}z`lyBtrHomSCt6Cb39D<sv7(WsELr;OF_3A4pQzG*xz3+)T){LggQi?^V!t?6c@pRL5PPV>O8"
    "uEZ}ABNsON?JiRb68wfOZDp;cJ0ORix8Bt_GAb{!8#f@EX&UjxW=89-{w^bPny~D90obQ}|2bp#wF9LIY(u=(Yh30Z;R}}_hIk5|"
    "bRhk#+!MFpX=FWR7I=`P&hUcHgppifSzPH3v~mk%QRbgt<da&dAJl#(Ij=2&yBCE9ZNYx;Wr;<4a6K9X?feudW|vkZM1ZlbD@$q)"
    "*!yET8N;g9oYPoPy2qt6#8pcx`2wSBaYRo!^8y8>s7!9cck01+41#{XjrXXfcJnN!YQ?Km7vF<VSd5)6lUW@Ym&xaxs^@qK+6h8B"
    "+d4xzTcnSxG_1iPuAsFlVU6ITnO1p%uKXEn<$A6P+)@&Ma{<!dg+8IL5nud)ctTLVoFJcOLEg97)jB<ySQXN<w6HSpCs9-qCC?Ml"
    "o_AlT*eAe0+~KNt#}fEVn)05=EVNB{ssvbq{dn?wc&q&MgwAGfg15E$yNEJZ%M`^_7WS-QX6{7hpjqXAW_ZbJ*r9wt<x{jOa0lWC"
    ";WWL#@9}V~MjrZ>f56om(<)vB6p<ghQ;XW+-&sgbAEmNK>Ssx_LPZ{WMo*<GsCfaI6WIcvzRo3;=~2#_zoE^_74VC&fnmRe_oRd{"
    "!6LTLNmn$!xQlDVXhpI3KgkWnW_IDYnVwgyj>j*nkIX?sbr!GDD#TJGUPva4Cux>g{9Y>Va!b9btV@h)%tel}usN!&|C>AYAjXf{"
    "*sRLKVtEKn=Q=8b*Yvc9GOOPvv*ggy6?tZZCM9Kd2}P$Z$mgy@&%+wmr)st?pl4wLeGh{uQCO~nz`F&pE(Mj-BvsjWhLfzRaKjdY"
    "Ur7aaS)`qOvfeo~`;ek+@K;#QI--0z_F*-Q$$X3Gof*2<g0?|ZGn84-D$9qwcPSEC%c|e4M00>4q)IibK3|4Pi)dnko<l~o!ZA*#"
    "kdPt^;o)2ZxfEvX#~~r>U>8X<dsVUDTezdzpd?t9B*<-f-0_z75#N@+5IzKpl&Te9scM&8tvvJCc{n97jCZ`kEw$6tXy5Kp$Zc2p"
    "L2GuJX!TW2tur~PS+2Y4d9$kSJm6e*^<?uB4>B#xjnv7J)y^?*T--fg>h}q!=##Y6RgO->^0D$YA=M&rCvep$2ULnqxbig1715t!"
    "GQD*CLr(ZyDf4WCvp(bJ@VUTxcQri{xaz-+U6p#n!I`=tE0_*Tca}?QPWr-sP(eT~wteUa#lJ;oZbtpeWZGqOxg8^0%@g(w9?rh^"
    "2i=aV5g8V4;O`Ht<JEYk{xpf3n@8PL=ajN`-&IWZH#fuHXHj1Ih}Me;{!HcvzT9LY*~+{k)HSe=QtXF;csgX)M84r)?fJ;6ILREH"
    "#Xd{d`B7T$ei;$|!S8q__NpMT{18ZMbcG^14eUOwvh&dYL~G9CDc1h(zRABM?u~Ow&}z+4A8-ackJ*(}*WDX)Cw6Qwzv;+LSmOH1"
    "JkAV(B{=JyqKUQxe?YI$8LDC4wi{R&(Z#OG<TSCHk|oVfyCP>yXJ4kKPvrsh5&zAPQ&KRG`H>o%Kiuqrh2FENT_Wr3Qt`*;8=K8M"
    "4ZC;2^mp3WhKQdkK;u&Qu=z<@x>6B&_?b0j$y$|oAe`)tw*j}k`?tT6j_`TNbiY6+uc$MG?mN5bXt;jhLTpX0WHtf4?yx!eZ+ijp"
    "c2!f)2{`}Yu8X)FVvSwEShw_?_@??9qt+}3#RvME<>A)cAyUVG8fbK!WcF?TVB<hH^O3DZ&pQ{w>tn~mbByK^W(rB8K_PgW4!qgs"
    "c00i1z0dP_3|9OX{#~o^3S?SKk<g_)2T|%_Th`6ykFm$;w_q<@&sk;Pu{HSP@RxL!gm0*}>272FeO`-H&m4&CcbQM{ENaI8&_e!A"
    "ZBaz0fP{IVvKhFL=X=U=D5tXnsS)|K+LjOA<AF})SbT~*+5>JXzSo@Igr9nXlkJ<4-vSr7jwu&DkZxf=o~IjjwUsRQA^4z+icI2F"
    "_GS8uoU^BE?Qs!AXZvA=ckmnVwh3m1abfokvea1Br)xCJY%%K*0|d;oc%HR<kY-aps+jc!(~sL?f5+1l)66*<z5%~jO#4rmrLT57"
    "_vCfB+i3pL<bksNP3LSjE(BrDKy)&Wdcgm_%QNlI_9m5e?$~$y8CZofX0<<5SV1WmXp$D2an&zsXL+q6N&eIDtXo)~El8b6;^iCI"
    "8N7?x$Y)JCXFMOX`2r<_y}Vph5jyl5zs*Z1#_We|{AO-DUz;!7HT;J6uG#H9NsFkSSH*ml(JAIfr?Cxt&3G&<oM?M1c*{rdB&XHN"
    "Gh*+mT+j@*P5jZ^HGQ-@%x0mP)PR>`1t(#bKB2+TqQl|&&ab8<%?~zp@B1=u=wH*r+3J66-wxe!dV7-L8O1wwI@$*4cYdk_D_>E2"
    "b>u9wBCKOqlDoe~h3z<c)MT@J9I2d_-12t5Mx$NFhW+nphM(Vx&C7ys=A*1?;Uo*bD6~H2x734X72acsvyRu>{QQBD3JT#HsQ|mX"
    "79Oq@<oTP(P-;ot%}1fDK<Vj-+N7dB)(mlLMtT6BRC5F!mc&ZuRZhHclz$<3&Ac3U-92o}n>bj3xv*MN-<wmd@Xst&0(<mCWh&2h"
    "Z`;#|yvrbtoIsu7C9{Q+C}?W%`M^Q`5_0teMIzInaW5gJjG?x$DI9*q9ZC85<<#^@X|sb<O=a4v9P5G)lObzyuuF%rCoc=PhVv(#"
    "ppJA97JM&k{z*SR(B5&OYu&sxh=V=x{O$^Wo4?kdWV`ZVvbJ-?^S`oQ_<U@+KwGK3bRV<Pe)O>RVMf{g&TA+4X;_(0v0iUcY17{P"
    "&7Bdurud`akEe0SW~1+&L9kU5oR8s!*ZS4Hw*sYboj08P=9Y8X%ZQmo{oJmxd363)NY4c_xSaOU6vgx212+Ev@vr1hj_?NBX6|Em"
    "W<kEs^JlajD?ZFjqL#LSZy@X6naR#8!M5}()wj>{&-M$`KJ5tqOE1O*VtlQD3n<1;*ZD9Re8PVWG5P`yxIXaTQRrDkT4U>YPuqX|"
    "ckFlWHY?ctBdX5J={&s+%#sR({|~&)lawd*8GoJG>BRGC@48*?8lBfER}N5=8{iuMgtuwTUECbX9y1SCWGB7Jwf#+jdBEm>I%fkB"
    "W!ssF=xzz*G=vECD!$vAw%KH71*O}m!KM7MKh=&72uFWV@wMQqbE<KS=yRay4BwVP(`ldGi0ER!_lRi$Yu?2-u=CQ_Kg{oGzodIM"
    "&U{Z3A$!dc1)b(9G|+zQE#w^b9j~c#%%2OJw2MEaIndItvDTH8Z}1k--CZ84Oexv5OIc3bBtv%(nsQR3n(JH}2xt-P*lGB)H07R7"
    "Lfmo&s9a7+cEfYm*Ynj_MYPEp-%A8jkX-Y$8Kxe^<?g%@+HsU>I^)ewK25o8ITJ^%c$#_J?`}fwW%HJ42@AObS3JV4skh0(8~GQS"
    "=sarj`_a?Q3_VA?pUFHUlc56C%*e#60r1}I>9W1b4WPHT@RZ{yY_iZz?CLH`abBkdT*`kb(p>W(>)_!B(q}vdczc)q(hfJ#`s^sG"
    "h|cv1Q1le_n$9?RjyBUU(+XEC3GJ4N9#<eyhPpU!Kn5Daew;%zGKNpb2(rzoY$S$u0<W~-JKkA82A^L*FCf}^j_z2OdccoF@l3i#"
    "W!IJcL72Y|VO=GMd6su7IyM^R%Q;tG-20ry%%$;(6v$S7J>|`(NbkS#g`e5amY$jOdC@swyK9_nHBPbcQGy1q#N?pq_9@`<4z?h0"
    "%3tItCxo2r)-qo};$P3W13h&!b3PB|JBRdcL9C1HI&35tv&O8|Zj6$!)Sh+(W~G8oS*FlPbD7V$E4V1%HXD?QNWA&i{t-Kf=JScb"
    "M7x?EaAHKO^WBFm8TUA>p1KdsFw21d_rp?T)n|~Xb1FSzUNf(|)%dub=hyZ__B)e+x0mVV)#+C|%VxmW$NH_E2dBR#v&YC)dnB`b"
    "3+Xi0uMpRFGFxzmf{^X#tinRDL(TE~y<TIdsZ-QBMZ-9oBb+VLE5){>X$IfB6Z_T3|6l$mil?o1ccf$Ig!d)^>$-sn-dyq-Ym_Y^"
    "psY;q!GGp3r@TJ42zM~~+;=r5x-U#^lm|Gn7|oy;5%vF%y@feiJs?jQ)~WzGo45h={5bUlW_g4T>F?sS@^B91|84%t9|l`H*i3Xj"
    "cV!J^?sOlTtrL@K(rMcp_J0K4`?AE(($B|FXnoTSmf69M)-+{T9{y+PwB|GF0{x|FES2z(t28>X^%B-Ft6GK|S_@KuZfpONi%;Cv"
    "PTo>l6@NN2I*7_uSP^T6=KjJQ)k2Ayw?NLbWuE&-YZ=Ucm{i2)=7leR6n}aIahu1TfEy*N{u3gWEZVi2f$v+@G?CRjz#A!=#kkEG"
    "nOSP-txHu#%qV9LYdm;Q^Gm`jCp`vI+j@)pVwDyE=^o(`EVXI(lr1~o!*2DkW@>;^)$V82yjU)LPo^fzWW;#QQ)FlcQDV(x^(Toc"
    "?J<aS?rFdDRouBCV%(xK_l&#CWG~#S2%hseD>EUBhLt0kXnz}Td7kC!B5QXwGnq@Px@5&qD|cV4o+C&WPUcyKl!LZ7_I3w$Tuzhj"
    "k<{lVV@G1)%cW*vF#O7So$p*72ub)%zhgNQFAB*i3#~7xb3n3bmNs5<1(Z2A>wyN#YRcp+;l|yEKgmSO-(k-aNlv7N!#qh(z?+!T"
    "urL4Oy%KPxcv{5K9D=JEfap}!%X$tcb|#1BIwYf!sMzE%e8o~={Crq-54$AH?DZk@Ct**eQzZiJYfHQNEt<hQaPQJuUy}t=6wI7u"
    "6;fQ8#t(7=QJWvFLXk7*U->nxR94`>Quyz`T#5dmaV+<KTUnlO0lO}QO_KVzt7^le3<N>dP?3X@Sg*Yt<zh+I==FhZ3*)(F<6G%m"
    "3#+mMR`?>K*7B-x`Lt8SXvcaHNKkI=h?l%TIa;SRTBYH?L(2S{uJ!XVYH_b~yw-_d)=Hhqh&qenDXU2bFs+B?Ne${Ltl0+a!F`Tq"
    "yrh2ib!w=+Fahd~`w8Pje<0;skeJe$C#$Tv*Ep@~Dn!w#&&6~KisTLrbnpmp@^Hwy<S>@wj>lE=_Nk;7gZ4)=V^^>vg*8jQ5pr{i"
    "k8yF_i849Q<%w=-C7(pElD$05awb<E(jI|-O~uuO1v9AgOBt9wFD#DK&Bst}U_{|}sYJ7tSvDKIi_u#1<jjhf2UFgn(keQdu5~%7"
    "koujFa9?|L;weRSSy*ixBNI@h#w(<`wT(JKBd^+5(N(FJ+l9OPcMF)-GN}=9gUk;*#D$Gf1Vvhr9PMPw&^jdvtz&?Ci_+ieG1{js"
    "%-v#<E<m1Rsg5$`d&;~ZD<W27GSJFc)5(@d9c#MbX;$&)G%DQDyouixg(t~P5v^9cs~w3SQwv0@BYC9ew>{;|j)g#PN3^m8`qGo%"
    "3f$$*S|b!o%V5o~+D7i7lp;>VujEniAI@hc@GrKkZQ~z8lyL)gIIGqQJ_*ZEmpXbsVpnALu9tZNAeMHR9pvnFjQbj=*%IbO=tq6J"
    "X;XMOU#Ab8pUt?)E9osviJ0|{bPv2@;>>Axr@hCY(iml=3Id-ChhQ<Phjn}f@}1j{(TuO0(`2CylxS~+r#hw0`@GDyqT2k}|6%Jb"
    ";H|2j_u*M<pL2^Y>5@`fx<eWyL=cq}rKB5`PH90!5fD*IX{4l4N-04aq`Ujxd(K{K-e=aipx@vB)sMoBv-gTwGtbPLd4|@&zdEU6"
    "RJ6^c%BUIUR>B*>!?60D)KBIIUB?u~9H-Gv_|t18qm>qOUC5L%*CBUzd6*aFB1^{U$BZ$TbdKN#NKk6plvHKoVKlW>YdWD;!b8ub"
    "y~G8fPgOdqWZUYOyd3&6&O=vNoL#&L_@SfgdwGXj>0I<GbnFs8=x!_Io*DWfs<nSL@u{81-|=azqHusqf683YTUAusz#wmvn!}^b"
    "(9k9RB6vYnq?W3+`2#xWf^7*bxequi5&rz!v@ziq_~t}!80G3@qz?B2?C$4O(%gwU!+UV<-)FHHQtRHFe}MLrNaaEvtd=^vdX)>Q"
    "(BtO1JjQno^IQeJ($m!gJas2~13oj2zH*fdaZX?QJSaLVcI7e;<jQ;_ApLvNz-B$*ZSei~*)7yWJ;Hc?HAkT9I`}!FChFf}=IbI<"
    "h2MwgVu2}k0LNXxdH>CP3rYNfhkC*bBvq<6VJX&fd+$Q<6!3Z<T4>L30%T(^AH|=mg~384>S8J-PQnG<lDfw4_KWitKOxv2_P?+?"
    "2_2J)q#sRp;H4g+HQWSRDvN#2rY98=ufTezwXX!{@SEyq>Hy7d;F)~R1>nmHlAS{~oEZpHIuT{Zi4ay}K}*{cYSX*09(n1qUF_G_"
    "k6b^9E6^{UT~yh3nmH}ObLEoI-+L0{?FPPQ*M~yzZgWx?T0@?*ntrm|^&ndVpZStb*}bqzlA$`-Zl+>^Uu_HToLZ`GVSnM(n7-z!"
    "Dvi;|eO)$asE61?(Z=vn!w+o@Z$IUMr+%Fma3-&uFZyhOYHc&v7`p?yuA%zJwgjp@EM3d&ew9V{qMqUO`WHPEyLyv9wV9}gU)<Hv"
    "riHXTbG@{LC+%G-<iE}Z{PDU2R;P=~M_ct)Pbx2So8k5g{>OH(L7H#Q+oR9`jpcUGj`BaWWz;x29O!Eg`O&avk7<jUZPO<4>ZQRd"
    "oWOdW!rJ!c3g#1a&K?TQpcORL&rZ!$O(oUToA|am&YzIngSVp6<|@~8HDartb%f-mhh)Ca)%*oo;&pP~j&omk%W9p4$Ovz+G5r7x"
    "n;|Nd%0X?_mqF>4cZPGSNQbo4K;Iw1PZ@ymonpa((n0W{V<0I2EBFsqSl9|%Vnx<kkN<+*NFV%yTJv}I6i(TnuydzifmYH0de#06"
    ")FB<dkMcO%(1Fu3kcpGlsxmen+WHOHmkInSZ-@UpozI%H+#kDn8an<}^)eN=?IDr(xDt;HFSqsK8|H<*+zT6YnzukBH{h&z{y0_5"
    "p0mA7NjLr~kc*$xU)0@{(tTYO&2g^Fy*LYf#0jP>U&E>|miru?72~R?hT9mb4y&|`PI%F3DzxP;*pj_`2$=F?eG|TN39p`+3LV+P"
    "S*M$jg)+R#wB;*aCg9w?7;yq8#~S6KdUV+=;dv^Nd(#1(9M5e=D^)INrB$$5v-q&T+};K*?hKt%fPqYGm@8AB;1+J@|Ezy>%+?Fx"
    "qcoyll&_O}yBxpWMwhYY(J@*}+sy%+#l8g{F#$f@IMvPEu)<yc623DSyPDbafPBvL2Xuoxenvyo68_e^5%|^gw%4s-r8;zg-=U%0"
    "9G^J=tkb|N1T7QdC6tfLgmdXpiNEsKb`x;u@BFo{t(W>0sSDO)Ge$g>|KSbTgYwYZYt1qHdhjk4g+=|1+W;rmPL%T{-L0Qu#T%=V"
    "l!h15X<OFLw!rYJv)?pajy46_*nZ)15XYi?M{nitb!V3mBbn1Bpzp8naEas4K!263W7Y=R<9zO+soajg(PD$*ZFa~+TfS%y@=dw|"
    "nYX6CilbQF&-;sy+h4gu!Z3;rY=xfBNp-!W>L*vFE><cdo-Y_;B)!c2!`Eq>eK$OX-ll#$i$37aD#C{JA$09LXR&|aTwavxqpN9l"
    "I15%N4(qqb#+XEPA961J(rQp|7lBX2sg1*%o;uFD80u_iV4O`k*4D&&<)pjet4X=(!U&tu-9rrm0&J|4WBrNV<PLPkYheonCqhES"
    "v+?<;*<cEIaswUbqJo0F+B>8|G|s-x#k?9c78a}^&*h+<=JeYW7A}en7{LR6O@C=G(buY<GMHU0tIShA;(cmUnrF5n&h}N6n#Sq_"
    "?o(mM6di^xe1&QY6NOrePo}ml=o~lmR#5%mW-Hksl2MQi)<k+{=F~gYO73Jw;`!5UCVLIO@^P*doXQnV7Z%(7m1$&OOX^}9a8-E8"
    "VO7`Q)UGxI=?$K2%2Od47`RDA{J&mAW)e8k=Z!h?#$Zy8djYITZs+63jj!RdR2m3``EYoO*#xPVnho*#;$2tyl#p`cqB~iEPge5{"
    "6}jV+h))(;#YL3p^P6}|KkA^QcA%cuE2=5Q+56DHuRL4AojHvXu8@?roOhHq_<ONd0U#gI!&$KNr?JvR_qETNv3A9h#vVf-(R|KN"
    "CGk6Fc&@r;m$M*<XMDx%R`2s;J0JMq70AGXaE$#8BcAS+@SmEVehbx+W<hE)W4_yLRsPNsHpM=Wsx@4TnmGL<djB=(*50ryze5-0"
    "Rd1-AYMt`}j_4DnzNtxPYz?gbSxz5S!2YVmj-Arb7JkO?YFfn7EBpzx#RoY1-`jNb1$SfV-0%rU^uI(WCvyY%Ym!qkf@|5H>X7r<"
    "il`IjPutX=#l9ILe1Bg1!~^CsBytAz;Kuxh>K0WND<D-{muv~><zc{N2ch5JffSjfsGHPNWpLHTVn=4taWjFX;#JdDwGSxzu$stw"
    "=?L`X+g{_qBX}~cLyf&wdb~H(wl=~RBe@d??GpYTdywdEuXpe*vyq>7zRQalCU@*NAuh|8Z8O+6InNU$)5m_MzT+XVQ&;#AEuy7?"
    "Y;-Z|C$ATe3MC6)hqZs~a{E^DRW54>(OuxubwF>E?0AasYzVVJz|~mg#;KeLY<JfTa~|zz%&ME6#yj~lei`zZU6H+^p7ODTP~tuF"
    "ap-Te(eV!ngWqeElZ$Y5B{|~-Y{*XF5lQ}?bsT`HaDIycjkcsobj`2s{IYzIp4X+%Jm0bNVQow5PUbuF5C5iL4K`HmwbHvhVLVF-"
    "32jTg?N78%?c}AL-1N8cJlw5Mn4d@a8aXyhi9|Hy3xNoyP)oZ2a(Nc0VUmufuIh>v&6bPS<7aDWw!Mwtst*f&53BPA*6AP}g+=|!"
    "77VQ6DM|OtQd=HJCMo(Pc`9-P{jKSt)|t;Jil5l5u3JnDus~tQM{pNdCAnh{d*~uPDP5#WqPbVxZN)=8WrXYJ6p2fwc#$P!Sr}?1"
    "8uf*(rH5m#6Ldcpn-aE_bdHBavWg^5avtbk?gL}olQXzJI;U{jqTS!iI{!CP8!ujOEJc`lgndR>z#7<_;U&~w>RoJzXW;3#9S?A3"
    "#~2pLKM<P`bn%SGc&^-{*2CZ8fME9lFEyrrBa`Yyj?44Erw6(_j-88xZOdiKX^D4B4}k10GsJVzKyq1#+C`MkxQL+i+4dceah@c8"
    "Y<f|>@_aWUnMb2ps^1@SHR{BFTCFa?*E*^4>5IUOXYEZIOSADi-7tcblr^cA=cenG80FStxr=W+f9k(1);>qx)dXwU4chp3{B0o#"
    "i(?E4C&p{$A@o#6*uYHcGElW}*9g;2GT8hBu6oCVHhc!ZECc<QAKSR>oyb4FyN_-NjCz4T0k*z_ac5F#sJ-oh^An5rHo^N=1KU<|"
    "F?Fe_@*tTBoWjjNql-aZWg_~Ycl`GsIW^w{`)$R!`_i$sFvj#cJTZ@YcuQ3(lE~Z<=hcvlyDArFedattiOL-0|C>?zZ?%$zPN+{q"
    "br$H*zj(AA%AdQKqj<s|Jfx{6mJi#7ydGK?dI?_jJy%te%K0AqA-hXm@4x?Mt*RH#7ugW5lTxaZ7q&y-dA8!KDm@JYZYt`yasGhL"
    "%B9zE3!M2quE&?u3O#Vqkj6Nnhw%Aq|4&Zrb0&9@qN4O8KeJC%4n2gIsU_qoi<93OS~|=>aUI~#1e@75bG_JwHz$RQ2wrCC`}Yn`"
    "RTFs7`PBIoTU0HVecc!5eV0As-g3^x;;%U$#l!i(37xu@helVxE+hjQid2<yQkV8S4&hjq456DYe=u!Q=fw5lWa?#eD&}`?7Ig=x"
    "up>N%@>IYp0Sx#OSHM}4OxE<ka3}GGhE{Zaa#|6LWTC~ne3r3%!_VvY<a^<hK$;hUsWsN`8MoIS`Ov!8bT@sEJE)og^=vS-a~z$f"
    "lD1=bFHqdyJO^Ve<+2w)pq)x=X*3N`g7uO+xs-Tm<zOfOeRamZr5<xW&Piv2*X()z2BSJe<MqkV4WlV!(<YP)rH54rb49-6O*6%4"
    "gY-vo@m$H8EDx`+2)w~(yuvCMuanF)so&hADshHTwA%0Q=7V|{&(P=fb;wm$p07ulE#{t%rE*^X@P3si+%Is28`ywZXMOu8MX5aW"
    "xy$<eO&G+3Io%D$KOu?#c&?Lzre5@Ju$(>{7-bXeV&J_1u=HS^S(W#4Qd;k{%CDw+ioW-f1#X!%-ofB)-epGW@$j_YXW=8y4l7oW"
    "gs<**|1Q=l6%9>{b?o2L1EGNASeq2VYoQW$6YNZTcqqS6PqWz`(gBI(!(!LRI~!0=Jt;b!o`w}Yz%$jV&<$YVJTytQCeP{fx|GSX"
    "i<P!^`S8M<F3ffCiesvWM~05TLdF0M#nNL#HjVcXzVbmen`61Xw}AsH3fQE$&L2OR%17tNxox91vs9SpfzS6HSH)YtP&-^#`asBX"
    "gvm>8a$1q6KlQ$+wEhiS6WVqK@Of|OhWp{$7~x`j#AI?eTix*QnqY37$mwj=*x0}(j)4T-<igY++Utt+OATCL=>RoO#k-Cfk^v`q"
    "t6zHA?90Jy>b}2`ORH#{;#U4#^9m4dE+Eg9^oG;^xgf1|?OWKlZ>f!6Bw0p!4=d2ZW!p&PbTTcorGbLNJlL&II-IK<kaJktsEK}7"
    "e-ZbG2VM`l`WR=^hr$_XfMaDU8u%U0mwebXR8bXmS#nYl(2t%*#qls&OodfGGsI8eyjW2|<M-Wtjhy5Y?oE#|g0UQ;2hTRyM<x+x"
    "F&%8*@03+Z#q2F}P+RV8_o;!Lnm-3FpN@Yo@>_be&Fl@LRdzG)4}C^UfXqt(>?L=%hiM_FIbA2jRFvPbr<M1n+4;OCoHD%DvhtyS"
    "*Sosw`L-v{S7jBe2isD-!3L-;O@>EO*fz0))URqO*EYB5aVV4b5)I(i`UtefQ|JuA%v)W5`x^LL7J6v<+7n#CbPxLBmHKnu&y}oH"
    "n>@p=d$57kRatKlw6=mZU5V5ECH&_vcvxsT(AxmMVUqjjc(7@uE4!O5xlt}a-*RQF<Yul&6<}@F+5Ozb8nq_6kFKsHN-TMt0mp=%"
    "f;#Y7oV#`|C%QHe(nM+%Q;LP}F1>2v*9)hnIQ0?t#JUSlns5oFr{9y<%~DVsx@V(et1H$Sao$fsNB;z$U3C5(tYzuIn<hU{@|)1="
    "xuNB|V)nxI_E1gcSJiB+OH25x$GNROsVdl#@V&d3Jp3_#3cs+9V+4z(N7e&AeNQb?0j{A8%?<qI0Lod&&Otw|Eva_{T_?b|?@hDt"
    "snpOl!|-1f`zGu`75w=RKcE!6PRCFxwb2}bFP|UsdICBl#&NuU!rz(i)MnaXKF|x)QT>)tE?YO2MybboH`TJz8D~1DhXrj;zXEah"
    "fD~MX|9%7>e;G^oSvk&Tck&e4WOM4PWW$+&RC2?IjiRDzG`CY*d8a91zENHE;P5qP6Q%ND0e@nDG;3K{2y@dH)EshG6Mjwt|BR6p"
    "S0i}?eTI`;oNKAYRD_CB3--MSwmUEM5|eH(U+3g%KKHXhoskm4XStYu=B%3_mvr<UEmxj?&-nw}cp5DMB1lH9UDvU4IB(r~kW!RV"
    "-Lt#lEfk}ce8Q`0zt$D72KzDJl-P-?z^y;1bM~Ij;$^iGr;%93hdfeU=T10LH+UOx#{oWV%Wyx==NDBs{X|<(ea$~ceeW-p+9Ul$"
    "9apn}Vt;|%*~R1O8_GfBX)5M4&HD~s&T#*3d_FvD70`EGhjXfMM|gJyp~<IlMiqj691s8C4^vCk(AWLh;kNX;H<Ahk{|RNJrO>_2"
    "9l91awu|sW*Wirq1wx$y?bQ+ZA)UX@n*~eNDwKxvxI5E4Kw)thMNt|`byX+Ks0@{}>2zaisM$7;s;0B6Jo<^33cm9_Z@9nSF+bhq"
    "OTzI5$+bL`--aErJky@!C_lS?Cy-0s3hd#&E>ms|G`i%$O@?2-(VyV5#cyN98`7{qGT4lnluKpBe0D=`mVlj<swB^O4Kc3L*E;R)"
    "b2)fz<9L>B4}E+l{5#j?ui1CG;g?*Wyv-6-Qg4}kT#&2sMDDCR@iIM{p4z?CKJ>i~(JOSuJhdC`JYh$0=QnZ_`6vH_C(Tz&fKzXo"
    "f5Ka!2}asC_3EU)FT$qynyVQ-Y0uk7cy?iRU)_UVNNXpXMl@PyrFMaD{6jpPs@mQ-6G3|7?j3Wvd%)H>D_LnAwZkfO*0;?t=<p>`"
    "TcEuaML6OZ)_MSs=7Q=Ie5VX8w9$GA`*t#|3Qx9Kc)z{kpMsX{ZYJv*l+Wc+3m4E%NGbyfp2Hjtz|vmlbEdQ!2K-btY6ri`&)G^Z"
    "IX-F0l=z3Q1co^NPr2)xVK-AtlM4Dpy8Ok^2wT(EgFAJ>W>m{*u^JA`-yQlZ8?@di-e$)|6U~Q?sSFuh$d%)s#~&nvA-k(z7dDO~"
    "IAP1&&J=|9&H+1_8hT@@N=_d`8yvxJ%`uIFOP}=TTwX2fQA&3QD}CmUL1NR<r;w~(SgW-zZzdHy35FN(HFUxs+?>WxDX)W)+l=%y"
    "$SXx_Z90_!sJN9q&0(*$x};LjY+cj;!w-1*^-!RQoRGXCz!4KwU)9rmY~Q1E@S}PFS15-c@38bS8$#bf_tb&^S3xhbRova^FLsn|"
    "MGv*l#Z(S26+FpF`aVwLeEYs0>-7lT4Rr8)*U9V|M)tWKOhZ){`#P`Y_h2EbC9ywC4a@~d%_Lz6!urJV5tYU9B~GPB{zH4;{sftw"
    "p)yc){g;`A=LxS-QSZ9HG^$IY*!i?BU$r1KcSn;-)!_@YK(&HykHp`EU+92ix4G(SCTpwyx-GuC!sGp;G!HvRsyVe*_33ozEaWqu"
    "7y5Ss8C5r1&Y!G>FEazyCpERvan#2=;-mb#*OvC_-Y<NX<y;H)D$eClz(;{j8|WBFE~w>vR+sQ5Lwi1g&HPj^jJj&d(|+}%&2OXq"
    "<!VpV6PH_27$<ujWl$w~CmrS<x*+{!D!y<V`%nqTKO)k!#MXc;wp7A5^BU~!vT#Pd5WAH^iKeN^d17+VdRsxAqX+6>FqM`%5s9>B"
    "grvM>>qylkbj1$-&IasrpYb<7?jk^PFZvrKcrtrha-m+PC`<Yso0{ry3Kd5?C@UuqUxnnQP_V-OXtg%<*ySTgl}tH4OFzM4R^;(^"
    "3~#3x^}qeQ^$RaG3Lctr*+_q}RI^IlqqJkEdFY}Q?~vxwfyee8=p?xnjr6v=<1*#KJWXybp%G$|{C3Y}y*+bTOp%%!$%uTU<NZ!{"
    "ATOnn)Cu-@9}6G%ZPD?r%d|vtVq8z>w0K5Z+RZay^FGJdJ-ClLLcgesNu!m>PlQ2-T`p8A$KRIHA7xkb4PdfqN?3+=xSaU&uF}J!"
    "NTyU4H~w@kx2Yxl1r1yS+V~BAMw!%gv*|@-EK;@e$jy&j7DZ+{ZL8S4^sQb<-EcnJ!M`wE3A0Fa?A0Mx3+TDXl|&L!!9x9x&$oi6"
    "Dy&AUj&^WTc7yqk7q9;lk9f=v?O~j;Li8ntOf?g!_6xiGo3M*o1svC}b+ujAbpnX2ZV>1|(@p08=`W^UR5(R45}QIBeeC6h2l6Xl"
    "QJGy$UPpK)!qf~8i3-zD?#o|8TS^_^S(cg-4-)YVtCkwyE6Ab$^hbMM;Tq;hCLiJ47NH5WiQc9SUTf9UipO{ec&L`EXOAVh>t6#O"
    "NBCE-;H|}7hE+=JLK^5dqMi2g|EbT_|MOKE>2brk%v`?fxb25P{$~KSis$t<wc>(wl76?H@SBoHmf(82Me4%y^Euet3;f{!iO(pC"
    "bj6lGrLMPuy-0ohKRH?r;B}b!OG>NVHWkiUMjpml`4lY4+ew^CG0<3tF^-Kmr)Qxrw{r9U>0hss{?kd_RwOr}ClBF;>VdtXdf>cY"
    "<6No%HBo8lFinFlZlFrj9J&U}l+9JdiJjZUt6(!P@ekY%I_<ylnSXOZjkC+b(O(vNsRwU?-p`=2Lr#_h=e>i|*OsjH^-WmBeJpuy"
    "cU%or&@s%HhkZEDzdK3&@A#ir8b{c;4G={h%s3BlWghq^U)XUf4J79zjfEz=g!7T87TTIX89vTUW|sx|&_&30;r!LYZ*9bx%fLgT"
    "4)O>Z<yWxx!<ueA$_A@{7v9=B*Lg!?wsO0ooUi^hzinGu<Gjl#*O|UBbWM|_D#UXx$|@|&sqp>XuEtV7{hS}Dlipq3SXDJ!fNUPc"
    "^!2XcC%0Tx8N0~z9ecp>%&(@`)J7}pt@rWvJJJ&pXJmuZ02y4~=5%-a^qlY5qg32oh5SjO6?}+m(w$IcTB$bD8g<L`H`jPDG{ro4"
    "MqT2v>3iX2w!3Z<nCjo*mw_SHkaPzf2Rt*~vF_h+9iyV0Hp+&xAsHo2;0Ygj_7Wvn$yH5HuW&PS9g>y7mi9LLaquEH!7qA36I37W"
    "rMo1~u=f)`Pkanb?Yf~@>?F_P22R6BhWrD^BDMs(vB)mqr!G&hjFa6{K$KVT_97(RCWQ&^F~3f$P1=ON!|%FGnS1cE9z%O3bJ+Yo"
    "f5X~e^CUir+vzxb)sPw-P!!3a>;##JR5=d_HH5`EVmom!K+%n6GoRs3>XMnG2J`z~MK#!;nRu7w)DMJhvZ|%>AR(8yv^Owzj$hY4"
    "v&-RseMmR$-~KKYE8TandM(@ywdI45p~Zf+#3-Fotu+(rD}G-epni6RYU>@M8vb#v<oy=Tqbl+?wT0%|w@g^)qkU!$eHC9r4}q0z"
    "!gcjy{)*q#`)wPNr*7q|uEOC4&%+$1Q2H3{4>#Kb0Z2$1+DqN+6mPx$iaz5M-p^*g-T>rs-<yMzyCm?~oTSg;!PZLr7Wy(7uuOin"
    "1lqca{Q|mMD%J`rVeif2>S7-7CsYy7>1cBW2kSlI#PBt~V~X-jHPD94%hZH_<-e&Hw=qxb5PggGP;<4xHsYRfOVw?&39>ogFRj*w"
    "rOG-N<t52`mo8V0V38BC%RN+TDv7hbkv|U=H!+F5xU44(C1=bC@1*~jTf-CC#ua!ywAdeZjQ2fo`c`|JD=T5G*r4X{*D<pK3w^n#"
    "J?w5Sqz~V8pv>b`5@%oPQct^#{j#p(9%1L6Ii7yGF}%T-X`~mYCpip!9%owEDATzc74dkVnm^-n0~bn1`yO<L8;46hN#sba{7|}L"
    "6CG}NWTfukv>v8@^+MdwmkioH&`m42JkWklZmiDg)UX{Hd6mvVQ)nP$?l(NWgK8dC%RbUYRBL$W+wFR<Qd|RHY+@d0pZUDqMUZ1K"
    "u4HP2t`K-%HwmWzivBjd%C6zj*yoni(Ei5XsP}9K8m%h$1#A}Tf=?!s-lW2^V_Q=%{T^2ctmcEJQfvleNxI@L<V*0BQ&LWMOH!0}"
    "=uLK`cP2qt2Xn(G$sEqc4R8ud&{F%9ZrQZ3M6-jnb$j@vlH2wJcLgYrn12jCR2@R)O(&`l-BiB}A3DTqY;xBdHX7DR@YN?S>+u_S"
    "qf3F4S7Wyy@+mXXOKZZM$KBh6T_&k?H>*ZzRJ4k6Ob1t4ZsEG|LayuXc8UV|09{Z=3ZyLLXEF1jE0?)U%ECZ<Q?Ta!Xm-3XJ*I%Z"
    "S!KJMXq>|f_%!nXe=g5-{7secgvzwnpMmcuy4s@iF3OM>T1PZc8M}x*^YG~y;eh3uA?a3-A2wl}t2U032!_~y|DGD7j#0C4Z_`bU"
    "q{-A1*5VN-s>`Z7#=Vys<Gij{f6!NU3ea+D;oP-HZC4)0J8Ta-5VF&q-Xe+U1YyUIVD$4b<L)k}YBcu`y%(-+Ux&<R^{T>CTm%*N"
    "IV|M>FOw~)q?UZ4sf*Pu&JDS^9<Ls7J1Y!;OJEuQ2^XLNuyEh-AUcr5hj)!%fdpOyZq$zFu@OBsYwUH{xk2GE;iEhk=b@p?_+MeS"
    "LPDnT8ve`9qYHXE)^-in{b$|`37!Mbqc>lKh8w{RR5ZN_qb_;ng0C;|C_ZE}!zyK^Dk@fGGiRZpyKqW%KG2t?vqFASum;KXOZ3q8"
    "pc33o$GN2PGeA`};T>kSDO3SEMOSTd_+jg@chj|U4D!OWFBqVau0qWu57^rhdXp~mPxz`T@8{d_pKjAYoSX@!0iWhOsyH=-?4%=K"
    "AEuvy9L{nFtiT<--{;Z5NPXbjea2}*$}s|jlIkIT)B9o5@?wu`sAY-Qxed<#I-akpsvXb(k7zE=-FE#qch%jfGN)17xHx}k*K4Ub"
    "p9~MD2CzU5>c<nbbYUC8D<#d1@3`EH3-10{sz=6fZNISn9=K<-K5v&|*F4B%73|r3Jq@}pv+!%ud+@3sb8;@F`(tPJ&{J2LRi8@Q"
    "i#(Q7xHwxSd`9kWQvpHB9n?QK`#02fNNCvcoRo8!!-AQb=)U3kQW0h9>LBFeUFgI7_-uE(gp%0^7h^t1O1b!he1NV26+8wKem$x8"
    "dkUO_8;(0KB~`$04Wp0DEIX4f`K`=rx*hCxc6U=1N44#K$Ef7<N>xyep%Q97wNtqy7ukMi`(Q05z+yzHWbl?&aAU`C!Y(@^2J;hs"
    "fg6~^r`Xpu8hV?@nt$wdFEyUI8nfR499PvU=VgxM6nZKoy(PY*={jVsw;2hG+g3Wg@lu`wjqz0yM+3VGzo#q_jcEMai)!<)__G+j"
    "6WHi|qXpmGbpAsxoI!HFQ3Lo(Wz0;BWUaf)n29<5=?NmKPv^J~Cx`s!C(qdndB0!}!#m79$8a0vYN(8>tE)tR^IPnBOA;Q?Mb8UF"
    "7+KB&58mNH-W@f@o!#496|-uF8H`dp`BI><%1!URK+exAvI8!jmE7fAR90V`XjrW`T=(cmm5x+YkB7c#3*>MZtCPWTB@DwHKC=()"
    "hdAe%9Jj!2V9+y3{QQx=&d=}0jq6q{`Qz2iWbbQO_fw8VGxD=5ERmX<oI|}~(_xiw@=KCEZ-1t?I+q#%X*&(AA{-skALqe~JLQP~"
    "Vx4!I;CiwL=*y@!dN|g1oV&M=cPCu#+N=7D;0^!7ZSnj&uDfHpKvo(~_o%Z}n`3kjo!)Pk)GsK)tfeW^3&lD{mUQ^}G=AtW_c~E$"
    "SJN(e{laDt;vta!u!&M1^J@D{dR23ME@kuE7<EPkshX>QlZxE&T#}ymJc{`6awin$YV?G?sSdXQj?NjZuB0<U*zt8H!<*aFV*XCo"
    "RvA??tZ+r>Hs&r~Yd&L_Danh<O~Olbh2MvcBYIwY7wHHj+(kj0=S=YXr&CojwB6JS$`}O6-gC7slO=1OPn)8;IFR~%-pnna6%GL="
    "kA<kb3M;(}*89AxvirX|15!y8PU=V_a(>g*_=K>kuhRrriTB}kv#XbghhG2F)pXo;qw^hms>r}3d_BxR8~tt)6NS$a-U->|%g`cc"
    "Yz3@>$jdcO;Xe0(r-v@`cv~YF2haH|#wHQfU+~lZx-?{1*gs_TET4c!zX9XRW%JrV@N<sb<%>^eoM-m~@8Hic=S%KhG3a_|MT_Rp"
    "yYvRXx^3g_Q^K#kmk+b#7I##0bvnn%bdQVRx94#~*ya*c(m&w0HTU>=wuW_8Ffq_SdEGqkV)okAaLE1pdalY70_Su?dZ_;lLmqje"
    ">($`%5#Y|Qp6{|9kK+FuZAMtqoRmv#rB1L1kv)h=r{K^cZk3`O0~;mfct-kHFXAhZlvFCUif}9+;<VWDQ?QE*9b?4<{tj!rOY$FV"
    "J9_O|CVN=wZynP}oU7G{Fv6C1?D=8Wp&`-Lp$X?nav<;<Jdq9pZ$nG*buN$dwu7bX$VSJA_B+nOE#4Cryi<`5+ppD3nw7+9qh7>l"
    "JQvk@&NikUuTRj`E8T@ANawmIMK}}Bz+?SVWpMrEBQ?Htfg37dgsmk1UT=K-gX5M{N!=vK)f^@V0!@*$UhJ|ch3)FL75;GPAKHmF"
    "x|?F)XICp<58rJ=;TK%K-C?!IQfgHVbE)lkfu3{iDwktaKgkzY|H);N4xYj={ujp66LS_>i=#_C13q<WDnxr-wb4EP3zoSryrWe%"
    "NF%}@0OxMz2=}(UJL*NQl++xC9E0&y*8^E{o(hrh|BQtnbDh(|FZxW~V9(`-{)mw#!gtN!dg#4DJ#91{#Qcx)F7FCI=i`x{C{Nvv"
    "#<=lY$D5MIad_o+RzA-4S!9;pgFga`GAv|P>0;;@uZGe|JD0ZbdAcZ>XZZc1Bpp?sM}DH5MTtnNM2dn*_ZnfxYVG0kMX&~)pp|8}"
    ";-M*`Tr5U%eKO(vt+q{Ib#A~u-^57nxon`EQL`N5Pozg?&@l(aC23U8X_<76)9nHaTT)t*`q+yc?Rv%&wWYgQhe1HSQjb!BYVb-c"
    "T__&Fdc;wBZiz8$;s5fpMY_m^_&HB@q*~W=^_5SY{M=w+YL95Et*$R^ysOz1J{s|D(z`6b?082$iqldPFzLx%o?tWktIZJmRIjCq"
    ">XrD7M(+PIyY3zAddX$yyg*D>`3nwmJ(b9dNxB<LHQ9RXPIFg}_|R3AP2z~Wq;#h!HC@JOuz@XRmtG&bk9ke!o8bk?-{;-V?q#G0"
    "j-5LfCE9ry%}5>1Qr$0IM<U&c`_Lgf1ao`MWfV!Dyy9*ZQj7PCXS_-+x%9J1o^X?fcspiXfy;Y?yw*BD)^Y`G$wxS|)$QV_lDZm|"
    "iJoivL2Ap>L0ga{-tq;_v6Jwe)GnKw91EnNsT_FU1{+J!z?@f9zvx3i*rjNDxE^gY3xK>wtIaw$&IfZ-$l)MBo^-+f`ZXTt*9ko3"
    "w^SwI|Bjg55<I)8%aTg(kY+1upf%e<52wVARDsM?i=QcdF~j@J>To=NZjLZ?v%2c{()B3L*5gMijrRZ&UD8(eUQ$H@bG&$Nj(OiS"
    "$-}GF8uO<;h85ewM`^dphEpCz71SCYLv>sv>o{-YXmc@ffj32U3V#Tx$e=3F30p*M)s4BD*PQPA3EnNLZ2Ni{bz}RZS>$D-TwIQ?"
    "M^7+|uoi#tCg`m%X`{)i=I|?yqw^#9q-p3ST8f!9qRfFTc856-IO%dquEFd5R2j@{4Sf=x?R^to0y+B1`$jdSHr{RfDp1Zan<wrz"
    "#u82WNP5{<q!@1<FiaX~rM@J!$8p$^V>Y?VMLfomwOz+mii!l3hCg`+d)GC76#V>Gq1Oy_bF{<I!ZFh3aRGQk8QqPg<hMWO8s0{h"
    "4#5eo%J4Z;sZ_U0E#_uOLh(S8gr)F)@>8sO*FP1=;AO|DkA~OU0Dek+YHX_j_pb8}+7?*Tp>`!OVs<>|TmNEAOD`=@<W_#!<z$U?"
    "?4(j(H4u8RFEIErer9+2@0nqND1R{@)`RJ^Ev=7w30S*E^g6#sf0#Gn3zq}xzG>f3UHDK;Gu20}#7Ikfm+j@~JJ4ot!sC63Zexvh"
    "^Js@+nXABGf5XoXn{hiZUT+U3aK_M&z#XkPr%JF_cs=xOW&XtGqlvW3ycR4)jQI(B%_A<!1^t?;b})mt!jz%q^wjJMjnLxTB;z-z"
    "xB3JtDI9a9=%O89j)ixbI)N~dSDC;&YAm(jKW%OL)^6vq>V3O{^Vv=TrEl{ASf!V!0oA5mft^^Z?q+~G5!%g#%?B|B%x!v$g*_+%"
    "mLMG!b-nR!b8~p&o6R1t97$xZ5g*hiXbN_&5M49VR8d<JzuV8>Wd8!{F)VBnr>JB|7z<-5x$PTxO?6WVaRt5ZRG10?Z$~(WpYa)W"
    "!{JZy>`rhEig3O?!&(NM#UAI4gVdaJ)!B#nf#WZb_{a6cDX=d=S5JL_drI!W!(r+^=Kcyvk0t9O@SbBc66<;%a@PzRYAU}IpN#53"
    "x3#w+wFUc|0aADnPwnHkqIf%w-=Q&7ACg?t?+%1=6q4TqUeOL~Vb#jItm66D^^E%G*wmQ8SuPe9%QArW@FMtgJ~Rruo0CwWjrSh3"
    "#(IqCEbMT3nq+$bjW)LPU6;^&kljcZy|&O`v+<dweBR-Q^tAcmhuHtim|qFo$}tlhgvJ>ww_RL~<+iUERfx)IKZf7`cKBP2XB3b^"
    "A?_x5wI-AOh_2gp{I~f)MZq3_tG}}2Xda!n!>n}M!`aqZb%GiIy|F;eAaa#5A$UzeI?vHA(teuL+8=4Ljf?J~yJJn7U>!^0CuN{9"
    "CSh+A!pp>mrd7fyVvEvGbU;^tuik<rN^Wf`oS1j8K3A-Cil_|f@ZiffrLmZc)H5FEgLFUf<=`#44!u@K|D{8~<8M<H{*tnoDASjB"
    "awT}5In*>Bqc`h&b_`t=t_G|^L7Hjjd6Vp8yN4gy3$8nehNj4g_pbmlilXA!_d|AX_`}e0>{|+(CXmV0;<qS9O{c>&-`vm->4E)F"
    "T~|#ZX*KB=YU|D5jVj1<fO&`EoV`o=J-KIppYv+5<e6~J<jyS*X(RRHU8sw9gPPmilt>G3=6ldon-><lJjS+y4`5}=np%!y(eN7j"
    "+Sb5Yw8X!nNe5FkwH=7#S4eOdS`#g(FeS8V6jc|tawYwE+fW_dUbk0Qc{0WFLRFMwm9TB?=5)aO_3_F1>Ql9zq#IpRSmyM?a7g=s"
    "eID^*ZmJ3Zn@X1GTK2;K*6+l*%xgiC3H%53$DCFr_N0_tLLG5_%{geS9j^L3=tWbQ?m4!K8q^=>;6qbPHGzE;ec#npC9z{;%<6JO"
    "(vnoJ|Ly#vi=2^*c+xvAp7(JD*Nr7LbbRmVb-F(7Ow6x)0*9Z2w*LqEILz<arh$d(9Dl~=otKwf?XuS}(@hx5lfWW}-y~xGvb#AI"
    "K2fRkSZtQkO4?^ng}ztw`EB6Lfh3tJZB;yGeGk@flbN9EV-9oemoyPF*~6YN4_u8!AO4Da!DG!&d+dfJHdV<^%<d}PrIIBL{O2!p"
    "B2879XrUP%*k+}Q>PM{5E<UKH^ShGcp>pc#IA5D=H@;}kQ3E~MrlD-WiG5&e-sjek`g=6Vb@r2rs=Lr@2cgL_I=0BeG{oN2nWZNy"
    "#*xdHSoj&N*KvMg4;l+kF%5i`ly)rjQT0?$8|HFAak=zM@DyH>&d_|zevRkO#P6}|O!xp=On96t!gKw_@h4_+x5W}QzQsTB5PLT;"
    "O(#%EFV?r5Xcxh^-h}hsO^xMYo@niiBs?Aa!`FBMy{Z-fO-_HoZOj~a!9gtVd*s-fF5Bb*6BwtKyBl`le|_w_*4Bj_uAn70rEO%6"
    "Ie%dVMsZ)I^b$Q`qW&8znFvjnpKc`Gg{v1;9oof`#A|=Xoz+<L(7Uf!P{84K=}IkqazDjcJ8VB!sp)&;k@ONBLxp&QnM{kkWY7?W"
    "Vbgs`*cOKXo^!hJ3$6w^1LARyfTpZSgVo8TH%GZ>ng?4XwE?^62kPQDmSd=@bd2R@OiH{6;jz$;n;`DR^CR5RVdpWj>--l>U)uWE"
    "&oo|!06AU@iR!!pU2qy_<q~~D{qzx=g+wOmb2rtEulW^q9Q1K{7v&Kq7WIPlSW%?opK`a0cd$CCX`Py_q|fenk6e^3;5^pCbk!c>"
    "p;-TMYP`Gc^0_v=#wqHg3Avu?%2fa+!ahGqis~81tmSir0a_|~(n5dK;u_pnWiX?3gyltM_Xx<cHMGJ2+spm~TPC&FyWtCMG<nrx"
    "*q&I|S8A`jIX&U>uGIfz(0nPq!$~S9?zyOq?-){FrS$4EI7M6S$?#6dXCb`55WR;Lo9OqlM_tdP47AU2afIPR-{g*}JH8Y9Ki-$1"
    "#=BU(dKjg3KErcP(loS89kyHS4|Wg_S04j|yo&Q7nb!UJ87#2WB|e437});gt{O56kjgs8SQUu?siZub^ZYe*t3*#SQ^d=bE-nRV"
    "vD)PKGbijTwu*O<mr-M!L}Ak^1Kclt{q8uQ#b;qHdy218LsP7$KvLGm^X}IYA=t_z9ix%&GKHcX``l9=sDH$`SD4zWoU7vy36oDx"
    ";0Y?dx(D5H&8@ZY$qK)I9<1*Ib(?Jx({?0=E3qV56^UCta@@EPKBt{F7k$OjKPIo*ZsTFa|Khh;D!>K^yFPy7Wms*gXNU?#)9-YE"
    "zQ_KocJawbwu4HF5QlO8OS%}hteJ3$#k)JZVkG>1RpHaT0W15E14`<#Vre>Uw$m}6#n4AG(}lFtKIIM2ptX5rY+DztrKJAJ@?Qpw"
    "B_?S$%n=TT$9xO^>~XFMU%fro!S3CKd<AGbNj}3jj@9fsWS|B7l1029_BA=J(68!V!khUb!W7{amxx<I$2ChXnw{XX4oc87yMvWu"
    "o{?&mbX3#b-iu`1;7eGYtU%+&A^yrF`Yko&XJxo@(yDOM8>HV)VTyDD^ZwKI{3ne51jd&NC}s(EX(_YgBQtJSAF*^<5;o#z{BD%w"
    "vEQ`4Ai<ej{}lQ^IW7_OE6=Ut?v%nVH#fceStVyn<Gcd+bfhy>q)Ssr$8;?_mH^x1Io=QWPW+q)*S?6*E62_M)OCgl!e(A`UX|P?"
    "+{ey$07|}&XO)2VS<0F5?v`}O)`h>5$u7pK2)aB6Yx)Xx!E;*Z?fl>DpUCqg(QX;rCATAyKJ3Qb(!@Ki-u+CjW;?<Q_&20!fd0VU"
    "86;wrq)${V4aMpHi=X$u3%J>Ou7iCFiqyNw>WUt}1Kam1bbe{<*hI+TXv|+aqzBcn*ok@cDHm2xF{in<8-D90*#6C&nLFeB?3M1|"
    "F7r<(#rGne1;Q@BDAIR5;3~7Fw_rXR4r#p1(vR>W{NM7}YoAvEU6lpGKZM!658Yf4Z|@C1eqdAsbsRoR`bR(7T2w?wQJELK;F5`y"
    "nzq_pHk|MpP+%f&$C=OKkcH@IS+UCw>D_U>5<#cCIf*ws5{<mz(3aE%|Hy-&Z<oZE=Y`m@rcoApQ=+N0u!gVGd@2#DsFq-j$~YVF"
    "9!4CtMf9ZjskXkE;MTS%37f)a9JFsyM)!8Zm4U-=a5aqbRA^;<jIBveb+_;pjB&gD+n;EMU>_Dm{YsO8+;i}5eM0r{-h?Nm@U-II"
    "U2K02+t(Db!*TLz(fbrsQaPO97_CJfKBP;krrKvd^vmjYUMR65H;US+-sU^>VYncqynw_jP4!>}c#h|}e;~p3wioePiBR5DW&H-w"
    "6idS6yn8&JezALKIM(G?j&qFU5?8FR60I<dov<I;u(!-piFrdy^fJz5N}BIYDfnw;s8XP|uFBc<WxG;u08-09wMb-tqP}g`2HNr<"
    "JB#PQwsZnIS!9R8E2-jYZbUM2@fUW0J*o?{(Yq4X>4E+OKYKX88fU*SbM-iy2z^o}F^l&jzX?zOAoa4v%xPZWdU@>O<))afq7t~Y"
    "cNzA7kh;#Rv16T}onl-)QZ!ZKHeNv$ZHK9Jw2>Qy`^WzrTmzk={CRp2wZqf<a3xOVx1bt&2ahz_-2KmE_^Zi)A1>2HZ=4z&2-rrj"
    "Bd^1Y`IEN6yQ=SEykb!U`XUdfS0Rlaji6b9jKBmz7eU<%#37NzcD6ZvqWT8^pt2OJZ@5V3%d{OxHW$v;2hcFHpt1XStLY;i>^hci"
    "z^BhaTCd}5&5eCSji%)`J}FnPOA<r;Cy)E#q@IApo_F2V6x|4Kb3A_1aV8zb*zWL#i>o_{C+$eH9U3*IW9U`z-iEpnM(W+~I7}6f"
    "UAzgMQUJ65kaFScob=U`0qQgJCN&I>p%3jCy%y`*!L*|)Vr^*@k5U=!I4>3VqT70b3D6Fl;QZM2<gUj>MT)S`&xB^oLML%9CEq+H"
    ")}tg1!_NEyk73&5$=($+UmZ6IyZ~rwoA&s&{oW?0#?X=z>9XGy*7p_FMom#yxC%+FcbcRQ88OhEf;w{242-r2&ii#H?|1r3tx)~V"
    "``CqIbPH!FkKATqJ>obwpYv1j7I*-6=tr~1AEn+>ond#4>nHj-jpa!^$zJmx+VN&RM)Ns#CXo|VwWt#2qkzP_qx24&+7z}e?7K7{"
    "-cv(hSczOtquIO_7-P9<O?&yOolLjP(ZKI^4gBKFKqTVxoad~3&%YqKIO>9T-hS>fOgw7kpYe)tdrIk;=N6kE^)p{0-%V&HUvRc}"
    "BQW2m{JnmO=5Q_*V(A?B6VLaXhoABcx(WQT5$|7ZEAecjwWr_V)qZF77ksoFkc4F+O_OP;jocYMgXGPoAyg?S^(M(M!z!)<+;hDu"
    "e!~vFW{RqxymwVAYQ-D*Bz}4p_)i!wuX2C-K&6C^eHDInjM~EQhYe2hWUimk#TRW_0NO7Nr?Fw(i^P_^L2c;@3(8I4apM1QM@Yjl"
    "8mbnXDmJ_R4$sZ$BEPGpCpI^MmhDFmm2da^^TQcJ>+tFB{24r){h>&F%<?>5$!ASlct)8Z{af9=o%CtD2~8^<wO2!nzsCjio4`Vu"
    "flv()SAL9UDlC6)*qq^ZWlRCn*z7aE=+dyAU$JBXw$*Y9UV?;OB%?mo??ReZurRbh3*f}&z_WkhQ9w<@X&KF>rly0cZewX7Y}kJ2"
    "(mUJ^wymw2%j@`?;0~KoM@OAD_pqyZRZ||Rn!ELngU)-Z63uU13CN}n<{*|hySo(~$4wy3{h?`(<K#D^E;^le45vGdW3-f-pj5EH"
    "oiLZYx*$!8iTB@TsU4qyk!GV#4kyIoY)0yM1dV^h7qL@2d1;_JeMvtg#KE>swrQPJUXStKwb|i4<X2nyPdkuih4$EOc*8K3%33+4"
    "zPszas3+j$zU*R-S6J-lBkX7xCvG5o&vt=dIKOI(QRi3v`IwsTUpHyOKdBX_12<H4qo$~j)OY43o5OyhHk;|(9=iVo{9a*&eHVx&"
    "03<n#Z_p4M<5(^;;>~$U^497?%O={9DxUKh@q*TwBVGY+95vOR_m{$>Y@pb*<@CWl{!Z?$*(|mn*ecQs7znf-H0NeM<}lJc=<P&c"
    "?SPBaq<|($?QmQ^y#@B86n3DiO$B^Wj)unfQvJR0ToL+eH$O9j>?qElE(VLJES|L`xHr~QdexnTUR~+p8FDj}&GlqR>+sb{m(lpx"
    "^@PlabJ?78s^i$_+?eO@CLd3JHXRyaBT1C=lwC**>>qsJj!_L%T|L`-J+#Y)OdY={j|YAz3)FtjWv<rbv1*%%@T=U1UAW?q%v8r("
    "I|HYxHxN_>?iIQkNUcZfx48t)_&~ZEE~I|vs%nQ>2oL^}Ev?shb-ewU$0{2guC0b(<PWizJ@DJ9X=swqBHg>QIm|p6{_G{leKKl|"
    "b^L{z1@i?P*<1d%wA|hLU-N%9!zqe8+F|^PokyNO&rC26)P0p;>x8eWXMD!xa@8WqFq-@#GhC3i@ac<hIRM(StuOa}(a?7(=?ARS"
    "kx*6LJt~FH4J+6dzm?Th6s4u_fYfTKL4oe(I7TTQhnw;+zcGC7Ds)(Xt0H*rC1=;}J4U4-R;Vof!%_Au^vjoiK4`ASejfUp4$)KC"
    "%uBRUr}S&s59nic%yy5TWE!iByc}cf>)7$jxqc)+t6{KdH#l;BJvWEW&J+0pdz#To^hoY3r}3Ngl1|BKxwMV3b)#f&N~!(47VBFb"
    "I<A|2#;F0>lAFbNYH{F_nSl-X-rLZw1y#I>tdFoMH>DWIja)^y$7v@T9O-d|({Y^hsw4a}zFI}aY+_(M5I{NTo!uDIm(U;$%my__"
    "<)I=pg^P!}S*f3>=Bi1?CgFb%bGhX#{w(z=PWo+EF(fP<W#}~Y^lMn@^pNq}ywL9m+_DxpNPNwQ@HL+BQ0fM()LqS^KN5F3c2n&-"
    "N~QWwCzN|hoFP5jO;?n=V`6u|^)ck3gzE|<_GUk@>=T^Fms}oIq#i`N3U=cs!2>3vy1|d#O}<HDMrFq?9OKw|Bm?L!Fwc4ZSt`G1"
    "EBuKcc#7`A7u36yPJIU7<$7R`J!MK!HCWz}(05NvZYs&;)qb@=Jq?^UUAY%a58N~K3)STYO7cH%y2xsXGhj45@#a}n!IlNC`5Y?~"
    "M`hG>US{{%!G1}##N^hq)TBTTT@&-2K&jO^b=5SmGwrLU6AjnL>|MS@n^^crd)jFAr8Um`%;+Ml64m<|_~u<IjhPiw`LSB{=yl$~"
    "?Yvj`lo>&*?0H+;?@zP6lqw|^rty^8Z)kq>7pm-PDp$1CRgWY#;E&Z8ESv_<Yg1&8Q&9!H>m+tP17$QP9h14R5@(ePELy``62G<E"
    "xGAlt{;)4??0)#&k6~dh**9R<Qb4*7@z<PBW%ZV0tY`Q~o7U}b&|!#Funmud)sK6snW`_mOX*&A!PU*g;Kcn6J3lwLi<iqih;&WD"
    "X(|nm<TrlbRH8msGOK>z^yZm2&R*t{c=HOX!Oy#Q$3w~`x?Y(2sYA3F;}$u2i1Q$koL_Mw8c<ixp?+4^!)xK058w~z1a$4k)RFS3"
    "<+dNZn{8Z3{TfW^b-?=Hg*RS<x+Fy(40K5v=li8oqggsNJ%MK^6*HH)3r_hDE(hy8_UW8%swD&G7|zHxpp<+V(;V(YyQw;SgcZ>%"
    "T*OH7xZ>HeeUbl=#@Peri7fdul1mkdjmFR)E*8zMi&$>j1Z$NX?@9yho5AHM2+wRB?W7s;e*#YzrZTQBi<2@pnE&N&iOl7&>oV>`"
    "i$>uTgfOe_^qT9!E{Lm|^fyzR>|DIH9#GdIsp^wl7HE&1uK#2t&UVQ?|IUm3jYKw-i!zIzk8~lFT|dMbpwpMZhBx3ZbVb<w+0+ZW"
    "C)~|>@XnS%^t1VAyAL)>Ze$m@T%i2)CYOgUe?I!?q}r^rFY3P@I&Ro#;LW0L?Sv6;3;*HGfd)Co<FGoy+nft;`HklCHypCr{0|*3"
    "fp#5WBxB)ue|gVkUq*6)9y%srMOR&afx%LD!ed>hk=u}pZ+L{?3D4Wh!t7d-?!adLsRjbuXP`prq^r1=@s5Oq<fD}@#{Yb$kMQ$O"
    ">H!!3ewi9#ynnMW6iJjR6;?O{eZ$}3xAFiZmZnHvZ8W`2C!uriI_6-(Y>#k0Gynf^3O%pSQjWvPhqobI&cfC9lvBE%#83H}%h!D5"
    "x`qba>Lr6OP}OnrB_wr03^~pDU&)DN<Rn59HFxo&saWT%&_;9ABY4)m?OE9Ti&(F5DxZ=V)f)a4XCi^6##=a=Q@H5q99L-;=2npE"
    "?~_&~^rB|)-(1Z&*GZz0Du^?-*Y$0<1B)U3FIqsuR>I%*L5C(Y^?3<)X&BC10g}wi>n>*dI#wtHq@|;J>rs3CyIYSx-Txo4^!?0<"
    "w@*trtAsNujf>+f0-}E8exnj_T?)q;@`R<<i8=V6IOOx)ivjXD!{tKVxiYUv=t%2B?SQ@7a~AIo4Tpwlp|#E&^BZ(!A36ug`y5ZY"
    "=jvNFnfHMrXVP+Sp4|+sI22y7uv6#8IFyS)hxn522a9_Mdh3z;N>{*Jhf;AH8!P+y5!bhOLI?O;QxKmx0~`Jc?T#AB`MmBb3(nti"
    ">Py{dP-3ip7ud3)+*`tyyyUvT$!)=1yz4&a;aT2e8qR-u-v;_Zl3MYgge>M6zoVY`zxZkNr}Soc8vMr1JjK?eUEDaB3mEbVux~-{"
    "v91AqoxyerRmZ7Fq*+++RBp{;ld^fc(lWD+2b!g@o7w!tP*eIUd@HaeRFAT8Tie3CW7^xg;WYk5UIYKAiE8O3QzO(ml1|FCbTWFA"
    "iu&2%ldW(}?2V`f5EHqawam~xL2Bw1^6L0e>NIe1OWVcdr_y$CU~^0{TFkH8GxkZKAOB{Ql?dLKJca7`NA($#ACjMsuB*Awkt%S&"
    "uVebsK`zg`O+U!sEtlt&9{%Vp9<Son_udB2sEM|rr$R$$d+4jg0;(mAHqBH!U6w*-gT9k^7kaS^yy=ZLh5f<Z%lTZ7^O&QsV=L@n"
    "uLvw>OJ!iSB|q+}>)j{uvDSflCWqQ?Eu`*9ptI98TUqka4)8<z3_2ktHCMCwV}3?Y0}FxXs_6T!J7Ow&V%sJ8YRzHoJ_&yhebm))"
    "Ny*K{Q`br4Pdhj+tLo%0b~ga2Np7no?)17UAC9+qXctv^GK%thwaq?wKYjf^@O}!yn#94+|I>z409LrFo^7Y$oQ&XRz~jlC{7b)4"
    "iK9+oVZ#)5ojt&M&z#0s?yTeyb=Uv;2?geGSpCA1`SB`HXaQ~;{zmPx;tx(W259^*uCCg6x3Rm!;J1#T^sXY}5uTQg<W49jB%y}0"
    "IKp$UUH<ocytxcTtKs2gPeS%<5+<T2&^^QWS~vxL8(weDaAA@<<vsjXps%eA{d5v1{4%~Pw=t27sr@V!i1+wiccT+WTWv#ol?^rH"
    "eO}nr!ZxFK)MK6r6y8j|2h4etrmO3`(f`0K=XL4^{H&%_9GE}5s|CxXMtX0C2D@&#uTWj83hUL*yk%cYOpS9E&mX8i^s98hCa9KL"
    "G9jj6-BtmQ^rRtl+RWfD_>#RrnfWjOG`&R=%qw~oPsJ`i#BRSuLpVn53XW4!-xGjje8%(PpDzz&0{TxG7L9mIjWI_!o0_S`gK0zK"
    "`3TnRSNI#F__zx5bUT5Tu~d)D^v-a0eT8!Au2dA-*TRd4rg^~<v{5yIKe!GjWd`Pvl~VXc^$j}flj~q0_I?%jz$c{tLo94btgG}k"
    "4$WV}u2;cI9O1=4VU-;tf2^}aaU=|dg{VC>PU@7AgPP*Z7I=CIzxgK(b6WK}_9BByt>bKZeF+}JZeGW~u<&@Nq)(v3XV4hFW^eLq"
    "G)lElBjI<;J;kfQJsDuzUZaLU5v|SZTo7obkS*@7kM7MI;Frt|H`Ed9dz&i-3aUB0(DsJh3Fa(K!a0@}-oR1Y46~b!xxK>&`KEUo"
    "v&n>$kj7>C?}bfnMF(wK`1=+8wSJV{U}lE%@>-fgAsVCQ>7x1i>)y7SuB{e8;_6~G_Bl39pQXZRB`nSW-cLo;IeS<gQwLb`hQ*F="
    "$N5;pjp>#urQYMCrkYt#b)y;vn!%6x$1dlDaD;uX3~i;!{webz{L&GS-6OE)a?5>^UxL2)l;%Tsyw4qYrb<Rjv4+yeRk?n%H8Hm9"
    "esR^t>ABo?ZB$j*qD6efcEFhacB|7M$^LroexngBHBG#MJddlXgFKg3+fIq%FORT|IE_jVE85g<w69S=zG=^!_w4;(FK$39T*alF"
    "(=_hQ`}wxFmv$KCWFdkaqUeyjlg*-j;B?+1chjnYkl`)!{?J5~)?aAl{-v}1l9Q{?o_zs7SR!SmD1$z24ms8y4KFo-&j}O3n|hwh"
    "lfUPBcSOOjdjxE9fXDdH=o{Lqgyk_Kb>iW6H#A9iZ-{M6r{KR_4SYi9O)<4TYDm;%8V!kjsG6w?kWjg2>Ix}Hg>{*O)%(SDEsBRP"
    "F8!t?a({@M=qq+Guvr^FBh`Uk{+xR9I5UP;OJvh!Dt%*1NA>bnbH#AisH>(oFIVd!?bh{L9!!$akpjCR8RwDyLBb&%Ve$PF-%U%M"
    "Fo%2e6Yv<`t6I}vYM|;KJ<ew5TV_A>RBOzu2A2p{g@?M(9;aCKeK23>GtA5fcFaz>FpCFVg|Y+=I`k%$VhUJ37fCkzI7+FyW5tHs"
    "dbEjB2Zq4Qy6nxdMFV5hO4F7{do$D<oY#(_A%U}MLuk0(Z?lIF`CoBs=;sO4&oM`IaC!dseC60V3b^MBKj=e#K<ROs?(!Ual(*6Z"
    "?=Tm&0q?r48lGpr@#gYn4Wwzt+Hss#<p_UiDu(k!%>=@$MAK+JpMm`@h@EJQKfmQIieA)CMdA?TGBDD)Y^7+5^kS`yuY#~%UpqO_"
    "I2FfOIH^)XW9FuJaDx4$`)|pPtVa#h{CMN)h9WGESzWZib4=Wl>oA_~+tZlSr!3LN4!pyk!N=_%{z0I+yIg{r>*J~-F#Ap}%qPwC"
    "n29`CjdARja+{lnvchiv!>jaFx||e0kDRU`)pvIgr!f9RC6$&^Wp)nwUr{mL%@(kK+lO47q&7Moy+KRhZTt)iRGM>`6gm$+Cy~x2"
    "wp8LF`<SJY@QD4_|GEmzFFk?}^Al6q3hvH~{i-W7P}R9Qy#FP3zxO$nu>&#V)btCl2IiHxj<PjuCBGLe@q09e3Wn~G<UbAJH`Lyw"
    "{#nw?Xqsb7>C6fKQrBmt1!i2FwyO`YW;aYtoH%@CYwGO&E3^}<d<dhLefpA81%5GCO-25}_M#=>9*#p{DptQURer(mF&@tpi!#E0"
    "AEOpLk<H!lr=|7&CfZCVT(|Jtv@CE;-3OkTh@aPk-j<FzWqA#>aVc9ll)@f>y%0Td0JtDM@Oi-9(w^r?Ul{2vK7bC=4?t&iY;oY^"
    "-)(2CLNT5L^zxA!rP|RVb2!k*oHu`}4SGAz(q|zJJE=vWJxvC7)I15^$0JT5%v!dx(yo5zuJe`TF8m3P!P(A5`)p>+@O3H$f4dsc"
    "^ErEl4u|)eG<4D)q{b!{x3DV|5U$EW#kffDXLAr1PkNnNe%EHC?))~L(C;ddo4amC!jd9hP*d)vT0!eigyuZVo3Q8C;X7}Z-r6R+"
    "zQC_4&-*yA2pFa%UDX=e@j;-Dt_k}t+<J513-rhCR>9};&}{wR-q+eixKp^=gS$!nn60a66CR6bd{4X{$(m$W3!4mfIHlv=S?0Lh"
    "rN7%<Zo{eV%;-obpL_i8(-R?^c}QXz)2RmVa@b}67}qB|KeWnC?qM>(b`Ig`ko~(rm?Pm^C&Op@@&PjiYrDg7l5O`-Cwle)uyl1U"
    "@gIJh^e)FV7N=$bBz*{^If9lS0@u&v%iNp$&{&ajRTMr!M=HT@avhcml$*4G?(6Q*_g`QhZG-3hy(}3w$vK>qUnICi^1egdp7Yq-"
    "kb57`^PpF60ioBU$2P0$yg5jD=8Crgr)maCN0>oC=3nu2f2qo(F3>;fDz^{D;8bLwCK&HSS6>#%s(S~vAuLrjrZ=8_*Y#Fs$Njm@"
    "7Qq>ooWb-!aZ5sPnLM<KM`4%VhNkOD6{(QQ=-79^4%YCx*gC)h*BmmvofIFi|6$RQ8m%9JxNl?irvtHNr{AfwmzDbS5F4wa;J=rk"
    "Ro)OCz<e4~XIjN4=>ja^c2^%M*)V@OMxabo6+5|!|Cc={#=T8)9WQZ&?MayP4?#Acn0vI-%cIgkFD!*M6mL9-%SJi{9N0{MYi|KL"
    "MRHUJK>kueug}E$pU2;xb4SIvsK$MFck&3II0y@!nO1WVlKRK}@TT+H0@TED$4h<LJ1m^RzuK<$7)w`5(IO$pVoFtnN+iV}3_s6K"
    "Q%=q!*&lMp?LqcZ(JGAd45aspt?#9vF3@gLg)F|%UDx+*lldDy@*mKTSzv|c;e0&f+58pG*r24WoJfyx`CEQ^B`L?HDrWE_71FD0"
    "Z;CMup(ms9=}G*V+Mv3d5qQRYE=y7$x(<5zT?)F>^w`}_8JC%9_+MtHVAAe>;rLS`s6s4%6{-*@%hT-3IQ@4pvLErD8uTl#HG_bu"
    "2f8@pQ<hqnSl0v5x=co4qlr$+`TXxcfu!E#k}oT9Y02%%PQp8KTJ_^)YCnm8_!%_+PF|!h*mtm+$uRC5uw8~D8De4J)ND>lp0Q4<"
    "-lP|+6v>v-NvAG`1oh`sDPa>+tH0fiMRH28h49=B@S>*i2V6_{#`l&&#%xk|z3i^f<(IH>3;2|6%LDvN35}kXR9jSR%x^$RnOvpr"
    "E^bR}piNCuU&|<X)ANAkqNymCRsT3i>*9I|=5&8Q%)jAhuTe)}YT>&~M(@F6ydKwx&xb1MgXWd+vBUyYJ9LKwEX*s}X(9C2Jf}rd"
    "It2VXRfj*LAV>dj1;|rs=yc(Ts^BX1R>8V&#O`h5lJGv{HmWnu!F?OcX+nMV68cyjR!@0^G8}voWxMMCkFB?Wv$FWY$Ir}rcNbWC"
    "=?3XeNof#48U&<MLAnH$1`!aHmX=bGl<w{j>5}elcK6<Q&iOqvyZZb7LqDSK-uuSPInQ~XnKS1U<VKtqamb$bi({8xOLI!2vV}hN"
    "T2e}V9!e?|?wHhdiBQn<S@4Ee5tEkNzG(1)`*^d=R8y{n?nUSD7R$G?-q=b3rzt5<4-87snm;nHl&#J795eO+NcR=)Q;G6<y+i-_"
    "uMx3tvh7{BQEXTH7Ssvvvrw8q^Aw`Hc&b0-fZP4bMcrwq>r_(IjYACXpC7*c4jz*eo=}d~(}9@WF|UE?wvOT;#DiH<`|U06ZC6L|"
    "jYE_NGm*fZ)4vNF$VLTR-4V-t%E)4qKlDx?0S2b!aKyw+6icIcnEwl1LOhL;?J~=o5_>9a0X{Je`eBPvp7I7^lov(k<_un9r?4u4"
    "0aOMyo`*Geh0T88^jk72A%nuF`=3b%?(3hIWu~9Z;Dmf2FxQWgPSRfr(_WeubI^2DiQvCez+rFeB9y?Z0abKa$_49%MqqSo{z1r9"
    "NxdM~@vSJz>#7qIjf>7n432Wg^GylrMq^DQDjQKF@UuLFH|GaO&m8=OYS29S+U*b9(AvkZt5ZO`w%6;;2`>cHz5`D=B@2MgIl)XX"
    "xsHG~OZMOXyr01bGm<Ca6xYev=BV1;?vfbq>%id1K+3Qf;GWH{T8{DEEp204iR}eY2V>vrO*^*P!%cvnZD;`1lXGILFC1_+ECaSb"
    "k1i&2_?9<Pb%vc?lpZvnX46468VcdG<dR&0i~gsy58B{6dt#5;yPWpf!AK5QRls(7!ducLC>C1cz3~dEqEPpZz@<B?=dR9>FSmfT"
    "i`8u!VEXa}K82YYh%s*F-Sl!|L}vT8F4089fPz%QJE3w=0~H24f5eaVA9{_~0@mN0*3u&CXEM`F?_lf@iqt;_Z#tZ_9C(zP>a7Tr"
    "p=r?tskj;_>k&;VfRzSdZ9h;KGaFc31MfeR_WCXOj=becu-x^sNmbI7O@3NI?NkYgrD9M<!@MbGD19mm!k1v|%e#Id`{a3`zuyMD"
    "H%Y?P&~1+~6PW`)nWmVl6kc(%T>UAfk=Eb@TcCc<V!qx=Srx%Ev_04T5A0?zG=5La-S6C8T>@(@q;8wIN)@?iaoA`%#pNOn%QE;^"
    "GioS9WvQth`aa-eHuuU~YGtcUv8US8QJ$oHvTWlIIVv^5Q7%e9id55eX=x-$<ssb$4%Ct`J<`7etG$W&YAzqhE3N`<o|4AX-}<n>"
    "h0=0QZqEw7vK!psiFEd}^B^A0k={xft<K18cv2y&N28zPzaqSYQbir68Q?;z;aOK{aHy(_w)WIRdu~j<Xd-4VF*x8Q`q5Mhm62%k"
    "K-<%9_b@6)WdXPHUwQ4RzCIIL>)X!rJ9sTDB|`0$4pd)F)yrkHnH}<YE-dOSua=tn-~B<GH-6vsx*)L2Vo-H`xeM)~imrS6K)TIq"
    "DV44q_{6`-5xR;g!0B=QzZ_0phW7ZGnyPndzii``ybL;UA*ECY)#2d3S;HyZ>53>9hv(p}4<H^jp;6#swmNP>*xq#-iQi_S@@gN="
    "hsU;It5Yr0XegU7*D0ZROTdONfESkH3GeR93{^y__zJw?U=FtCb{bscnYn`5xeDgD7anELYd=7IIw*tnRT)a3hkvdY(^smX>lxQm"
    "hR9QYvuvjF`n80sZzZw%NFSjzdNub7Qvr%Ui(bs__Z$R=w%IA+>O+2EQiC@fR1uhwi$MLK<rGy=3%DH()0a&O$1NY2E#QZLOI{ko"
    "P0T!#mOAK#>OLPb<5cQkEq?APcLLS!Lv@!1P?6*0BDJBa-gKHybAqgQBc^|Xxb^^Jv{^Oc_87aR`YyObGMX#tRWj+U(@7sHZm#=t"
    "R5JR5yU02C$2F;|p1Jkh2-kZy7QFQsMm3>K!^oeY+GdsNN^AXLekz)b$Tn9#rOK3BO;BU>R6S2ddne_Jlm%{erarLYYEppL%ULsD"
    "Kk#3{ipSFgZ-$Iv%cCqWd<)yz3`;FZtyNXZPM=F}TI{dY7oq7Fnu$C{>H#qhs5Po56zD}BuAU&e)swGu9m&S;@!K*cN-dFN{wF#u"
    "f1=*Yr;<-kQYyY@Zc?za`mpm7VDyLav@@x^l;%2A7u>8R=kx}tOp@P(B*u)8L#CCi;T^bU49_t;{A0kqe$?0Gg363G>3NDS3eH%R"
    "s&EJM@7`~Mcs2dr)dYBtxN29sGP<1TNcx95hPwIFpt<VflTq$dM*{<?8rXGO`It)jzsM2T{4ChPc4+NIu<^?DP-?~V<{0R3tAhuL"
    "?d6xsDhDzAAyiI1+rx>{aBE${AF966G3F=~>Ms68(yBbvHuRaiQc2}K|0Z*35`U|j@=bp#=Z7Y~13x=${;h4Z6#UEf+p?V}CsJ!F"
    "Am2y=b0U-ubCQZ~VeYGfMHEAfJIB8ROa8{3MbQvC57Zk17W{x?_y$x=EftUnlFwA9q!O$Dk$>yaHp3^kO9j}~HTi<<F2rTZ3QXx8"
    "w7Ks2aK{NYf1Z=7kAZbXpzV?XOQr(7eOU>+zK#*K8TAKbKUb!*bdb(zrcUAiGUsG23fRs$;ou$VG0GA2n%b((Y_rafN(;>WV(!YV"
    ")hk&<ZGiQ*Lc<2UU15A@KB8q~X@Q8?17mwex=JsuN<HD-|JE!GBU|h06`pD_baEQ*3yW%OT7!W+#9eCxozu~wa54>{oZp(_JQtQ%"
    "9x<mKHJ0Uw(4&>sUF9!$=LSTz6+radhz=jCf6rbdf(pzIhLjv*aY&j{S~U~QXs{Vcc1@){=BFXmRhhyw$QAmF|I`Bg{19()9=352"
    "PnDZiQYS?EVQhP4ZK8s>QcHOkzcR+|ERF3!PzD^a9`tVvG}|EQCp(NixBD@E^N+k$byS}4-MWT!lVyG;DCn`^{|t0U3y!i3a}JE="
    "wE7@yp#(JHUsBBV8BIiqU8Vx#&aW}!`Q@<uP7T#GX()5(-;VQ@=sADJMX0N~$zQ4)?wrv{#DHCr0ngfq>gut&JLTq1=8;(r(5x%N"
    "sfUT{sU25m!|sdN&g9qhD)>o5vRxudknM9(5K6riB1n)P>U5!tnA4A3<@UN%!S;vYCx{i-xdvS|(bB`T_U1tc4x$O%(&?FytL9`a"
    "Cp~O3in@V4UZrUB5-hAe+gzdM(vZ8Vg|^p}c?Gt$m)D1~!M6v{1hAX0@D>*lg=XtR{DC?`A2akPm56u%8z<K%-0E(-8ftggi{pv<"
    "s}$g{%cv&5!p}dDm%NeE!FS35eOe*j><IKVEufxLL!%U@F|gKvDh_PwFPG_S-s2bMKdGci4okA90b*T7XbQ5Y2XetzzL9i10?M{9"
    "55ycL1-mcJ)2V{|U=m`~zM*`f7`9b?n;;@qpo*#=Jbay>njgytY9WmS3s}e7D1xu@nEzSVh&#Iz?rKz8_GJ4CK5#nK=G*#o4H#i7"
    "EQixq@Y%;=SH{j@W^I+3dFq%f0~^i?j`t9rHdiVlI=_zZARo7eEAsFDzr|5aS6r3Y2VzgGAD1?IqqZj}H_8*2zw(FFF}r{_kuKA2"
    "d*E}Zvk%3d99|5s-OS6PZC&3w^#AM+CGi<SVJ`Q<bNMJ5h+2joQ$=k%)?{+MG;B3|0wez&isOnsqo}*U;%Ctkv3b8WsTH{8E8gO|"
    "HvZoVUgR)HoWg%4c2zMu@GgRGff?oYMw^0eWgr&Uu0cNmO(N-vKbV^UnL@6@URSe0ea!VaMiQvGwAoumH~#1R5xdoh2zNTpc5V%a"
    "!pQ=^d<e$hFH{-~vlQ-^6tiJ#Slxjy5@nVJUN`LlJ*I%04<y(#c<3x?9hOGQaSIv$KlPI%D6R^%WpG#FJKCL%)>K`t1+$RNR?7g4"
    "h;?~VHOTgkh*afywZ0Yl8gVK;Z{`p<`d|2d7dokq%K&Mkmh=DCXIAm^Yh0d$@79B2WJcI`F5gR2YO+1y6VrZh79(S+Y;Y=`Hw$7w"
    "S<+loWsp1ODgOlIur;_gNpjWOJ+a-PdgoSGixa!bn8oe69r+9#=qFc&_$8G4H87tJbOLXXQ);X8WY1FHhJN2B-<iqKg5A7ifi<Fi"
    "j>*Y8={^6&yUn?PaWy`|T`%}(*MW?o8j3(a6sE3jjohx;&URUU{b4y-fZq@Kk<`U|q@i>)5PYegvZo?S1O}^3UOxWB`_wNC+gkyx"
    "aY<~AmAF-(WG<h}b6u$ugVo1MG$KJVTqQFi@?Be5K@EoIU4*6B6YbU$iy|I|s1v+3D)inAQlnHY=sF*f?1`*GWSZ;pQQkWh8FxC#"
    "o{+V*x|3o&_DLQYg*zMsKd|+JH{hwi1IE>IXD_T@e+3@AM9%7)a-P0dt7#o=Fj-XTz;{s3_C$Ol8u~UP^$Q)xuod###I}{C!NSmz"
    "8|8CozJ5>~f5xvW+7m86V1C*oHsyzPrWd;k{sM3F9?aC9qC1Wewq4~mOCF%S!P9>Y4)utq#cZaQu=yX}R}5bvvt&+$tsj3J9#aJd"
    "wMA@isJIiJo{Hwd&^lFQI@`|5Mcr=Z8MilBoJL{Xu7FpRBbzf|D>^;Ey|dEAcZcX_SZHbQiLpC*-<ue!784PAK%a90Wp`$(&`XCK"
    "!jtUk8+F!20zdoN5ks!ZP9SJ`+~=?yb7%CfAgbqz&(XKpgIblR$+4@wPE=LZ1?JyXEoo20nNYoOFSL|>SefM)6ER;N-Q>^Y9{2J3"
    "dR?iGw;gZN03+~J?z+zm0nT;6Q!k@a7(d&iyOs>X%<iTq-u;NM&~&;%#l2_n`;+n`xA(pXf5zoGo3c3s%T*^o)*B~NF=Mx2{WZ9r"
    "oVGi?!B#w9*;;*h!TD1FO@<-jKf)M2bSHG{A>z)VlHmnSI=O8NYRPtUQ-0=#{_Ma;e>bl38D@GXH;bsHyK@Ox)Fr#J4^3H6)yBwe"
    "rS#zy!j9R>PZ*grz|9A^@82>5eCZ6Lmt~PdLbWl!F{1Q7P7AwV&iSZ$;EDboEa)*TwV}F~aJZUB*YS;fnCq-y?v23T=Y!d<^;?E#"
    "2>t;J61H7dc2hfWlYDlE5$ZS(>`>%2SXDCE@=9Qdt)lfY#;}r<0UNsR)&LeqW|GbDtCUodtTn!nRg_%ylvGk6(R6$=4ZQcF3{eGS"
    "9`#n2!O@esGwR9Uy*XWO-EG+_17joA81>=%U9tdUT#>rN3J>s5Q_!;~j{8djz0UlNu|0u#t14MkKn+EN?qhPwB-;&>=F)je9M;j4"
    "R+Us^l@UCt8~lGS+uCtQ5Ua}ZS+g)$S-wq>PB*3MGzB=en7`tMK-jMGk$;*u0NehyyK<5UF~5`4hShG9v!1ApGM?H|HZ`A%>W|EJ"
    "SrYgvxRDmncHM&Pj=RN@S<)gnQWvBzb@S-d^ewd9HHigpV4g(_z3XljBoXZcpZFC>)Q-AHHA;w4IcMs4N#F;@p7(_w%K_GSo!h8K"
    "`0otfLc<bQxA7Dh%qYGBjayXPbMfQt{&{dnpr%?ZQ?<=WN<hUCy$4Z8dd-=+Blz<m%BwnYCLMs)jHTs3ww>as?<Frr#&)25LfedT"
    "=dW#4i2_f}4jws)Q;@CQ5R~uXl~J@W7;yU;UVP=q-O`!92X6M31mV@-U2~`f;`0Zpx%@;q)CF27-N>r6sghp5=Z6j{Y@dl<Du?bY"
    "tNgRFj4x4E#Kz-(z?2Ogg>@GN6Uj=y$S@htcfHnfN`@o4S45PYMUBBp3*dRHVvZB2-*`D?lu@QOU7`ynN^DicI6k5|iMk0jHC9ih"
    "xq-ymNLhcT9tsa!fcR!t?c0Yw4ZKue(I}lfa3B2q2jJLJ=|P#ibhMP$dvm3O>gUbl1@PcVT=ykL!)E(G6q^sR5YPQWmUA09tct7T"
    "W~It4J55Jpca`?JDwkKyNG@mwnHBn+Jn(iy?KcEwC#KoqxyYWYn4_laa5Gbv3YC%%fqsqjbGJ9hE;~C3*jaMepph@VA#@gT`YETu"
    "xV(eEWK`LKUNyo}dYQsM4DQ!ODVIJam*GDF#JJ8nIn-4TjMr*<$8VuqPT}vt^r@M`aqCMF;PW<nt%$SL#?Z$f=@ecQJt(Yc@TQ!Q"
    "qxf_`%S%J7tK(^2seaHoFXfn9@7`or$7nyTfbXZ2ttPdUG;67FXf@UF<4#)&z8eKRu=|Y-fQxH&5|vT9;a5e}Sm>EZctb||DJ&|~"
    "$Un>D^fK>|uYm$%q!sm%L*Q~J=>x@FOB$(YS&W}v5?ix=Y<#y7+x?_DwZOY9fE_la^ZWy1dF{YO-8sxw=o}$efWS++s5IvkCIj_z"
    "wKDA~k@0jE&;JQcF|pDI^EM4vtL7);m$X;!(q;dLIhOz@u`6-gF#Gc?JEM)N0;iVRrl!kxcniO6OnorQ`M_#5&6S3M4m3zMQFoe8"
    "TY~-cN`B+-H!tWk?Zi9|wRM>PyFNpStcH?KPJ0lSE@Gt4%3yDV-;HajSomyqu(DzFB`pCXs!hj$$2IA(`H9AIYE=mDGue*1{y6ZM"
    "2FQNBTuqjIHjneao*>GNl6Ji&Yz5WdBn@5QdwAMuVK-H4$_CythMMB%F;ZL>a=02r+k->s7Py+-ftkoVfMFrbKu!7rGimdXJA!S;"
    "bso2wt#=%^w|me5>We7)mpo7z_;ZQWsY7RY37AJ0a1fg--iK1?yqt$paf}(@?eT5z;5w3BwU92-5A69fNu=zlm;-drRfe`1-xD3e"
    "RKgqCwVf_hOs4QJs+La8nK5qH)J;=ad#Z`vY%a+tuYo_?jD)r+sh-OgP9T|SB!yIB?+5A4I}l+<@i>X(%<98<eQoO;l!ThOgoqz4"
    "d+`Jt=mGcRZ)Br6C66i6&kMw~`}cczgCsX2IJId?#c<X6`nCQ8ynUOD=2Yq#+%*^2=>j!GR?8$ang6Yw90t3wXXB@XReU08*=mSL"
    "b3g^Ct;F(pvb7zC22Su(8KZib%O;(=FIQ;?n8F2aBwtYpQ$q<Y(_1k<Ux-!UGid`N;J<YfY(Jl(h#}1|hPUuW1-J@g$Z|DXZI%Xz"
    "6<5IrtMP3Aj2UQpL02r+CxJdkpey&wL8Ymq%NqQc8mS!eSWnf><Q7k+h5z+eD(%j6EX18{o#c%2hib0>gyI|vt4a>5`Wttz?p+8R"
    "47HQ9CWqHs2NCNNtERBLxo*$24DG{6l#*-aB%hZ>V$4~-{a<kyTXihVb*Q)N(7owHngTo90xsPK%)(X|(lnSitCql;Z1fJ=GX(`;"
    "O@(Q@tc6;=qo4CuI-nv|YFCx?j{G9KrPF_%Ya+nf&cn0pdO!v6?CCN~*;Vh$P}1vxJ+_l}Gjo?l_&Mb_>aGgv3qXaQh*X;;0er7B"
    "l~Rf1OD-+B<Sp5J!QGtYziJBPDk_x4xF^DuELN|jPsQ$QG{igqA~vtagU(2zztCf$a??>SP70Q>5-73<O7?=R!6lw@Uv2=^)0>M("
    "b$EJia51|o86K}3ZIx16XEm{I%lXwdZh|-J<xU^9Agd-vb1Pi&&tOt>mwR!3DC(QiO@>HCPDMTBSG_|D>u4GV?AF{6%=Zpg^x`TL"
    "(SKci6p*+lB~>$3Z7`4#7@G@VaTVMNrIXZ_&v1LrPFK`0lg(9*>jbNAi?}yX9WrGoxoiymp{syFWQ70Ek#mYDt`n}U)M_hk*s43d"
    "FjC3Y7}#WOJY7$!rpl`(P)WUHHn-y%bbu49SLQ=-&EIIBDTG;VPvPJ*-PIwl4gX1x0$o&M8D`3H@AzuQzN-prBh4fDLw7KNUD6he"
    "z6_9J8Zf;-;&>)7v;f_Newd|(yPmHnfZYAT4af2xAkJ9-nqKEE(d)Q|*zA#?)C%Y+a&<@T^`A??Wx(4Sy%|-Q<sHC{mXt`UtNBs`"
    "dT=~YcP@>So_d60Xv)WQ062e5mBzO(#O{_LB?CjXHSlVJpVh@@3aU76<;9~!GS~kr6{7J`SWR{K<36X{;iul7z#y=N9+;1fh$?ku"
    "SMWzf!WX#XNof^s_hqk%J*__iPr8a$hb`cB81cCAN#e307?y8WPi*gp%+iVHQ>4laOiPS-b&J0P9=6bffsSA4Oy*<mrE<|!aGi>X"
    "4OKZgBIgUUmjY@ZP=B{sFJFeX#OH6s)q;y#K~eFYwX<U6uK*t!!LBk>G;I#q{fJt!AF<MQxLzlz!3{42)~Uz*F_`*?_}+c5k!h=o"
    "=qi*E2$9yWD~<nW^~ZC2Q?V|iKIB$29zfMu^;Mk4A<~`&;_k)ovtjNcF@jg1S_-P|ehpKF>d_crx?SmCCnU4!LGUK+QxkFD|IH2g"
    "_tY7S-IKEGez(9|7Rm^JA9%}Kv3Ue>&+rMX`!bmA8}6*u`M*mM#D$_VpDw#SmOeBM%yheiDA)h1ztz9lQi)u}iYQlyW~Dg|&1lcq"
    "K9^KZX@5Yr`^_=fQ5#_A3(U@a;Pg6p%|;rEm=Feg@Te60sPq4)`cE9*dGWo>EN+Z&Q9o{ND1qDUw%r8muHF!rDU-})s+4mz6zhUx"
    "-gg;vwqDF#*Kt8PULQBR1|uGllro44!N$G?J`Qzfu8z5Wo4u(4u5eMVLWi8;WI)2FP-cJ1yijt)kETv_SCiL)ou;0x(@X{Z#D?PQ"
    "y^`y$Wj#0-*u`sFia+mwb3R0*o9I?<G_9wv5ocb3pA6@E>H(DTe)$<VTT@5lp6|lhtfGbC4NNL!J8vYRrEYyb=vKpQJ$dc^FRu5U"
    "?Ld0a<p8Z#tz6cC0VfW3c>BiHHoAcrS00SzC&~y<uN?EO-o`2Y(k8n~L0`KS$X}>{#8vzemp9I?I_d5Bs^N)&zu-9Fm$}qw*I%kM"
    "urC?L<O{b0bw{qzpU^_J!D9PJTd$KI<EIE7HEq=uj=+<=l^N2Pa=#wJ>~wrK@aEUJ#{-w27N7}|RDBVlp!lvruMd+g^egQ42%aRJ"
    "J6RkVU!TrZYr#C`!B2~-ye{wSy4Vh%*4A=Ulh~QEOf@vWVnj9K-76`em%AOq%kL)934M*Wn4+wKJU!GZ^Qk$)_55opXDG9J#g*Ou"
    "oXwB-rGWeb&hi5D^;8aF-p+&9XQ2H4&-A6)1C<;EKJAvd>V=<_Y>%SUP-qE)C-q`8mwr}lB)#es_)FiV*3{l_7JBJ_8L>b&_iT1m"
    "D%fK-jO2O=m)~6#tYWqz46Y#ZscuQHf=M}_oCU&vMd!RM>Z0q3b{qP1r`H=?eXW`g!^(uHoil84>}sh2jTfYU^ppf9XxHw_xcRdA"
    "yQ|@OL6_;{xl^g0s~LX!bq{?8D(^Jzo}IsOxus#Qmt|&}A_L*0RS>BU%PL-Lo~dMDX4j$SzBV!bQ3^WLNJ2JSDjI%r8P9PJmXn4~"
    "vdzED42)l(q7$u+NiB2ux~Y$6&{C2*%Nm)fwn5`11zWMc7)4`vj51Q6YQQd2=wwnsZE?t$7Ei6IA*b@Dfh*33ZT-#Lzzy@7N4U}%"
    "xuiCSoln$*zLa&rKCs6A@bS4cP2O{NaN0?<6CPcJPKk!9UTdbx6vV`obd=}OVq<N@)@Zo}rB=^8H23%<JfbW<{aiY$xVrx%9p>A!"
    "hL`2j*FF?Vj8uZk2}k^#NCic!D9m>ST1bag6@H1hKUw~gV`_&sY|nLNaHp&u!EdgL?d^6MtP*S$*Z9D$@WBEa;@`I7#4edFN#7n)"
    "gD^T%!e2o%o#us9jdDT}ek-rRwv*sa36xJcR5R{DQ`nw}J0s1(C2jTmM*JJt))w%JO60*(@53{0!PeIR&4yC}_{AhS$vxinR&AoI"
    "Q9fwK{m?RPq_NzDGAc$5p{o9r_E5uT*v7C_F7Mu+^~#P>XvB%&|MTFtIp}kE!Be{H&a%bG5@@A|lv4c_X6ub6act@U*TP&p0G3aY"
    "(!>lt${FZ$cxHc|VE&=j{0@95!c{0;BHvI29xuh-CZR@9L7%CSK(D`~kn0%M8CX+U-}ELUCX}QZt_IsJZVY6YP6fk0=Y70O-XI_}"
    ")TuDTESptlI;Wd+3$Pz{*-5X#y^fhr0^MjkkJhi$7JrkUUbHUb_6BpSY<!fy*O@5`kCX+7BCq6gn}JTHWS8GLkk)L4lAJ^X!QQf9"
    "{C}0JU{*);3AIsqn9UksOyzV}uH=oD9^Mz~9N&<n^06^|!JSNPuiryUErP;crP9kuw@RPV?JUGdX?dku`I`cxC`#7TMNXtMQ75_!"
    "EG(&V1o9eNRdojROD|qYje#%cc(agN0Y+C}<x$Zt=6;D0IZQ28TRH_5HjvgLuH9E*YAkQywb6yVs(P8)6LXel23pA}zR6!fRfVZC"
    "vQ_M^WqLY<cd97W<Q~nGdAw4$R2|JZ^Q+uP<ZyfA@&g@^+_3)>h*+b^R>W(}H_4|tT*vGTpBGb)8-~^O7V2-j#PF?y(gxZnhcpB("
    "yu;kJkQK6o?RsA<{EzUS2WdW?QEQ~4i;O49>ht$dSgF9i#={SyrIQST?w`l^c&|(dY<=63*eeJXT-EylQRNxlJ10#5CwvPgo?ShZ"
    "kz5gK%649h0*70|Q{=d^J3Vpd<Bs6p_i1VHlH0AzOiR==7yFG=mTg>EHbJl1ej2;rr&HYg7lQ`efjN(Ye;tG}NkY@rY`k|C$)j)R"
    "%Ly9!v%LE9BrHywHst~O55FfAh25uZpk4u$H84}tQK+D<G8L+IrmN%pH{NYK{AU}qcw3qb4~?SpGN0d211}L2?=mohvsBmbY4V#@"
    "emzGW%E@khQT-}cWCfn3pvvj`r*_7DPl5IIg9nY0n)c)eua|vds})`Y25g4Uj>9vo0K=>8SJbokJ>QXX7_kCW)7Fdh62<pd9iy(("
    "Dm+iD<foO;S}7clNbTyT+P;)E=tsBf_#t(qscyBxRwy_u-$^q{?^O&nl6AOaKJbWD_{}A0K&Rz|%y6A}>|a&5o$VIs&S+JUldke7"
    "yA{I_X3}<<Xy`H+4$E|Khj7<@Dg@gY4r{I+Hc)S&WiBJ#RwuIES8UysXTaie^u(>bUBf?}=ngF6C;A=n;i&6S_k-#!b0syd*&SM@"
    "f>%}|-bL!iYAZ!R^-uTT>CV7!n{Tii(dPz_gtmN0_jm=3R)fu36Hb4t@7!+eE?CA|U}S*WP!=Fv9@s|)z5%a4BA<bY*Tg*6=UD%k"
    "N&5a1p!8(@k?E=ydg%k>U1#?@zyS@5o(U##m7gHOKBY7&21>rQ<5aaUOV?#TMtlV&P*V}xpUXl1Q5QhG7z~A!i;}1f5@p76Vx277"
    "=OI+VpFkf;p-{nq&1hJycF08z$tdWZ!;)T}&{=LqtiN;hOKk)#<?2d2g*qq>UHAYVFh}}^l7jPG;!NtgyyWk>y~<@eN;dfY0oi2i"
    "*|#W3t6sxaTO;B%GF8EaCrD+#r9Eq;*2~ynN*z~K)K>F<hB35#m9Ov|H3wH%s64$GDtMOe&O0%e8ftL8*Mq7clGXrA{GHzOXt5n$"
    "rUTc~$ZgYCZh+m@<_xN*I>Xa=4Q17{-MYY4$1#qG-NW1qEbJm1C7U;e5-9~gil!e-Y2aO~%%c*au23%NR0CM#Q@W!L;cnGsl^R8D"
    "5eFk}4O2P-D^4sq?b%_y-OcY6xsO>W;LgqrQdv|}#GEE(qAD!U@qEMa^e6QlP9nW&9;FEzPo1Qg?gzE9T9x2$B?<g}ubefVFcy96"
    "ykX9Mfr>7p79-x-zn-~$aB_Wv+5^1`x$2#F#ddFgB6Y~Ja$8gIG~V<&ctT3L=js|iuo(<7y?}08r2`d#UnT)-wI~$@TQ@+yO7Z7M"
    "Y`5C<R1E%>h>B7>nGswGdwPVp7m#60(9uKSCC9~9xjzQJkd~TBQ^edas5%s23Mhj7G>#isg{1bG6uOH%;EtG|l5TyhAD-o|lyf?&"
    "DJKD&-6><hT5p4^E(BthqHbV%cGn~+btPM!Ed@LyJ>tX$Nu^ST4cE2JG*ur~Vylg81HzV<k(kXNse^m|%+RmH=r<^zy!3^%G!0B*"
    "JXtPR!SqAm(IOd-2$dZ(#<1cSc#{RVUjf9_Vc_!#y*cWt{?>nmkrc_U>XOg-)n7n@0#euE+jX&=whg$1T}6LuVs!`H|30qyOfmqk"
    "dLa5N#wQkHy#A6jw195Pk5bj0_SCdp4$3ICfS>4^s+xSJ;lHXs&*Lze<_%T<R$#VSn6?X%J!Ko|RLsv(7dk4Tnuo}Dls2jt{5ky8"
    "R^j;-F)j>#eH;D~1+;o90riKUm`ba?s+ONkt)_pZwVdbdRO-L;HJ-}{w&zQ171#)O3gaDqGE-KH-8U)ZcF65I;yagTu;0}v3Zsc{"
    "hUgz<H1N~*kbDIT%jz=zAHm|@xO03Kh11|S+2A4JuKq>=yt&nj*}+L?dv)~=#P9iTSE#K!bCeO7^N%V^wr721z6U;-8&UN>l%DO6"
    "T^(F?tgF^_0E#fK<Au$7N#Q#BL?Ys)!+0OT)wTdn*GoH|!cS$rN=g}&&%I@{{DC+!95HzeSmroH=A{_1e6Zv?n$2h>vKDW)2e$W@"
    "WQ^~*_TH)57h=z{ycJusAPW3+BlKB6u+(Ad5Y2|RE<m=IUukfeHt?`Lwtkij<h(Hxg6s8it_NnjR=Oa<Jj7T%1eZt}-&-jVpC5P)"
    "SB-KNkxv3IF2i&B;NBC|7ClVGs@ZaoY#ozMc+;^M<Ju~kn@R?CG4Q2VUUsoPFIRzQz($f$L-@@s=^(k?_=LHt#kS}4JGtXdnc4no"
    ">F5tIng+nPt6)&a)MWK3o#0cPlUh+ysfDOf8oc{kspQW$v!sHz!6XCX=E5ipLM%TDMqdOo7}u#Ok?VVxz{Vf3C%+<H2aavfX+3Bg"
    "Z=||l5Z`etaHO$7nD?@YF3NmZ@OEI(YQH2i;`?~Iz)#FfJm1eUf!a|8#Iq;y=d&VR6;i8_Y&~h;MRt2Se<Px?;q8=9C6?S?Kd76E"
    "xcWMofVZnC<G`jKxO}W9x@D-GYN<wGuz$yl?|>D2qJH62@#l{`mt|+yeeA5?bag^)rwZFKD}~tni<Oc@*{a_kxbu!B;X%t`>rKI0"
    "9wM%$@gF9*VcsLQWHyJOz7kUvykRZc^FQ^U<5rhqU9ao7YBx61=(K!fZ3SMlR%|^3<2q}-a@n+Z5nn@G2|uk*Z@4(TWxEV>HK%MJ"
    "7h7995PwZS{&bbCualAzx(ucWmzkRbkvOM{<PU*z*MR(S{mYjE`Hx8*nG6lmP(`a^bjvhD1c;FcXu^Q2m@pj(n<Rc^EaX;nY;}K|"
    "SMb`^K)>%+i_hTaIpL4t;8KND6<}r|ng+BxBo|>LMe!_ofCXR3e6XQhw3kOGY=(IKseCPe>!$9U6S?Zj<dkrj8>ytOl9Xr9m%E<U"
    "HJ~q-;vEZ838?pTU~{Qq<=v?>-t#?J>uXrqWA2AhSxA4Fz2FtS)os{lWAjiZs&21Cu=ZhKQz_kf8%_39%#RqK_YooP4pwl0z6FO~"
    "i}`F1CK84?1B-EWoSw$lB(mfC3%!8awzZ?}%BG#2lK9j}@M&u+St(5I4+fx^ZiDZo_Fv-t--095)7=A&ybshC+D8Sc3x%r<(JyH;"
    "zlc2(OcNOGssHNlC&j!L!qr(?$}|2Q%pe1`mdpCPKxR6k-tlfPw^~HUp`$M8ytIY~$byJJ0#RxYWrGg8VH(S~s<3Irk0ltqp^62+"
    "(aZfV&Macwsk?i0lGCU>n8Vj#&)4wJPw=a~VY#^iT~ujw6aI{b>jkpLti?~ZQn=(Y&l9G^+uV^07_VKrq<T)xy<+N&ghJU=dT*|D"
    "3iBL3rgC{q`zfew_sv|mM~qZJbcv*;@S+_wJMdVCybpDFWOgc~wqtfHQ6DuxzBeyrFIav`U{M)4EKR5z#`cL?uhOe$d<bkf<m#4("
    "@SD>#N(zM~)cxsWey--zEx)^T!yPVT-X8H-S)L%p`_Y)GBhnM|e-tq`H!LNcEaciwUsZ$WlmMH)s+Uqhxu$okM0hsqJL%vRSEYcO"
    "V!i?I2vC%H5IUsq$!R{}qQHLnQ}T0xg!K|^3BAMrUE%anUhS8oJQTJ&jNa0(w2+R&PIgl=Xv51YXhzdr9;wP{dt%ns*S{jq)KtHg"
    "tOf`8O@(RAL7MIFq&)G;<Zt-WU-FhKs0ralTEI8^M5d(`>T6m6b~cBG$usbz+p-HD)<A-o{bFi})KGQ@!S>Z1k1L;-GCUm0w-0}("
    "htd2{CuKXA-iHs}!$>js(%<%EA~jAhm{-2r&A)O|y2T9<!L9(|{)A_(!JnT|T9rmp>dSHjn%|<x3*gadu+ACM626fNi24-__K>_$"
    "AIDc4vumOW5pA!#{<PV3mn7SvH1EQKU(k6qUi|_l_BqDCpw0N;?leh$;C^gZ7<_k@_>Eh;wn&i=_LNI{$wWkil~l)}+C#}BzS^m)"
    "gLzqRwA^+RR7*p3T&{ruU6ip>%N*xgd|qePUFnL+sH4<IxdC0HT}LZhEx2fCWyA{HIh`~GbC01*I-&ki8F#*{huUhoNOp5gY$vD1"
    "^qPBv#h<{O<PNM2#KM*|*M$9*LR{O88Tdy^2MX$CoY>`6KF9brp*3o)zlkcS_B2*^^(0iDitC|4ySsQtelaU`L$#lyRWe{z0vRfE"
    "Bp2R0AGBgJRUpt+8E+r&0tRHq9V*D*h{&h)XQny_oT~kZHcMAt<Mre}xDo%Q{#J{)Jk{|Z2P0j7f@+e<+!RC6UJAO77;E!B_pwzZ"
    "W92=tc&ZtzmIQYqrWXLa$^eUNP8n4X8t>U!gnOkIjf6iIH6_ec!!l6yH&?iW%B~wLalLR}QzX1IG1PrRaI?;mOZAhl5Z^{n&d|@X"
    "8F;!h4`^_a!cvAVL>KncQXa1ZxcFvwb|4Hs)SYSoKbO&Ll@3q0R?X&3vP~s3?ASs<HCpCj?i+J*SV}c1jBj4$mvWmvl>}b7@U5yq"
    "_z1rc_*pbh3QG|RfI-YP->8pVhIC=XPP<oI06y|oO{bomM0si_uT(o7z9y!Va)P6%DYaJb<x64SB~_(_%0>00FHoYpUKzMUGZIG0"
    "IX{7ai$3L(fms;Ezo~$>y*DmMZK@6x{+c^T8h$HH6m*L;)2&r~^)ElMSsWEzg*AH?>4iJfz^*DpGPhf0JMYB0HHsZ#PmPzrOx&^E"
    "zQpEZ+=CB|0`Ge%NfmpC!at@a3AW2jQI0=YUa$zNySnKN3$dqUV_mOzyPwobJaDu-@JU-UD*^5?lx+XYrZPerQAt-D#P&1YB<syP"
    "E=C7cS^rJMN9wZQ&5!2ljzD}$b4&wO&9rg5FheDuvb$c#BqyHzAmZhBa!RHGLwi9Po`N;>#NG3Oxkcd}-XY$7Ngt?glGil!69U@{"
    "27chel#dJW>zI2kzJKoz&^J^qApHi~$hN~rIFRCNvOQ9}0CPr)tpPp{@4Emv@D99s5ja&5AjTWu@vl-rP4sLPrt8owtyER$?=X{5"
    "(udVGas6c)_$y5X?gDHYAwz-9He)R*ID`E&7999HYZtKAEN=BO3X$MbAZaOZ%w5nyL4UPM$o(B3dq!oTKfXd_FF{#(hq@wheJM6j"
    "Tj2Ht#DS#HzxBa5zLui$kKMmFr_5G-{<__<h5l+Sqr>(`DET}lIp#Kl%Z0bqZEMgJL?ftS3L;j7sp=e*llplmPF4L5Yk7hvDhfvZ"
    "6U~<>sZ1sLAB@ID$*#Al6!Z`gat9?>r6_f%M|l50R!SYQDs<OHul$ICZ>0yYt0y9SM%9qFQ9t#aWYm5byIsq}U|?B+y^DaVpGza@"
    "hFRRMPJ#~(z;8>c8frF80WN$?$@ClZk|swdqxSOH4@HN=mX1ncd@e1GqRDD1Z;|y>lOITW{iQzR#jSsqpl_hz>>0%{SoJx+BTGY_"
    "+-}_`Hs20|xPY6;aVewfs^OANz2w|b=Ue%#A$MNm8aTp93ekD_i3WHvl-HCoXZVz#K-tl^RTDD-7n9+i&+$)vPN)W(Rc0A{xvzQy"
    "J~CEr`7LP%&mp_o)6ZO#*2<pvJA`MlwIsfV2Ui5<rlMu)ca;V#tevSVgY-LQS3&5S?Wp5&O;5=0_)Zx$SYCqxoPc6Etgfn7G+6y)"
    "{-))?)dSpA{jPgcl+G{baP@4^S^;&RHUYag%Tz8aJ5@HCVG`=1Qo$Fuu6RLgWgfeBnFY_kp0yO`^Xit2MqE0}<@g9+=R1B8==MZl"
    "5JM!7Hy^yKmpZRgQ8)Sx9*_l}K8`oI$7kVxMa*ldseJm`jsHV_=T5fRJj6iQ5w~Vtfo#=+xA?|FyPgGXdI-LEfy0#51kYhN%`n^Z"
    "<sD`7^7;{AzdP`BNhsExIEQCYcX-5Qhd=ivuH%d6s!AuN+GNj7zjbv04+1AH!OoMq{%=<>!XE(XZpkfq;@0ibQ+rwhUK=g_fO7@u"
    "9QW}1#QrV~VtWIRzfj_o{6@05&jn%04`oa!J6OY6MF00d(KcY`J*g!$SRWpQ$UhEDX(A<3*KPM0xe5ke7ig2fpUdBvc{~N|Wd^SH"
    "D>UR)aLcvv>l*=}$5L4Z?|LMUIoy20qwt*B@Wi=jtK8t!GD&iPC!ItTs);%2MK<5RFYSjGs*0cO@axc*f#Z5QyuLTxFd3ovZ&FGf"
    "w||imSd*QmBT7F(l&l8Z>ZRvf9%DN$t7z9V_6LkaZA9`Q?z9Mua1(gaeX;A~88Mn`FdKxJwO%r*P;j{y>+hC^{z17L|NIXmFT7L5"
    "*Ris=Fa<H@H$){L8n-H9NLMc!=+KKF@o|Zv!cZTtB$=zfXSHlHO00UR2;Go>poiWFsL7$coUce+{p~w0QpIICjCFVsa{X5Wc*Y5|"
    "ACYN=%aXR05udp_xv9Y=U(0pGo2e=kcKb~;&dWc@7WnaO8j2BZ3X2#?2f#?<)(_vg+%#Kv!)6LUL!`H-Qf?rcWJM&kwE{na#abS9"
    "9d>hBo=SCaX4?^@EIp^zToU$k5GdOW5n&vM!<V~3CGD1P;;Vv1i|yOx+rAs_oJ|bID=RgWu5!cADedUA%;wruUWNeszXqF3ORL#x"
    "?$j8W1{lk#7|DaGqkN%)a+f33S2P!v)ZW#_v&z&~nM?@Zu#t4Lt3hu&V!V)#G4^{@b9%*h<ut9s`|gJSY{7kV!*ADO3`<il-BKDQ"
    "I2hQkW)hS(|BhH}tGSes%M>gBo^1+q-K}hXY(dQQOR>s(I%aUCUF)EK!1;;x;5iH6ceAAv{yP=Way4{IFYZHIf?t~-)lae>Ub7Jx"
    "Q5hWbQ<W2Q7q`A)qiUF2rwN1CyvE;2G5WdbH;irpp2Kf2ceA(!V$Tv90=w@@$1qCE=nKnURAOotIHby(zCfuu@P-Mp2gp%D5~veS"
    "AKU(nK{xXDOzaD{_K+Lw`CAEBnW5QlDpBPq2akgWeh3b_OxmkI<pbITKIuVeR-++aFMX9xa0#G(THJFBouV)J4;6~<IcWQCzHq05"
    "l&kw@tK>b0UMN95#nxnK25r<q_5o>LyEU)R$!3qFby@o<U2l&l)jP1k+rnS-C9@F>rzmBX+oopx+1a=i6n0wk1KNp*q+ErcvvQm7"
    "VKhq91DY#m;8V6U*(v!(mdhlJ^g-7Hy*M497&A3Gy}y|%BEl_{hCtIXs;kaIah0j!`Xkyu&x>87)GlAgW+rBm#cHG(tkcn#(grB?"
    "8kUvGJ$D^CM$6$T!|8xof$?1jJ>6gG%65!GX`sd$StoDf^P}F$TT$_~m-4wDQeiG1@uifJS2hEakJ14CjuwN{CUMoP?GAAi*$&=|"
    "5F3;7Zmy?B(;Tiu<1y+fX&Ttr1G({E|9ZqFcMi;Rxhijg^dTvV2!8_ORTjJ|lMIxjYBGO>F<Y-vyWd%Kv2{kufPehM4Y@J?yDcw?"
    "UM!F4Q~fKR?PR?D+x6`Tw~}jZC(LD7+1e|I;bn)VA`PS;<WFA1_jw98z`N(;Q?9aq1D89q0Zg}nN~V4QCa<J-dbxZCO*lo5pvkg>"
    "hf%6f)$lFyQ2+L>EoBVsiunlIH4|l&@$hh4ecN|qXIzg7%f@$0Tt7(VI+~Kh6T2U5JD9wIkLM*@cUgc0`6*H46E!Jx+E2wJBPOe-"
    ">TRI5ehBTd6dL|Jsf_sBK<-K$Zik=~jya3Y<?5kncjhB8=K2jr?Y--2_*iy|?d+Y>os78QPIqjT@7yX&E0;x<9#O_t?aoYbYjR1Q"
    "#t(A8*uByH%_4jwFYxp%Emg6>zJ}zP>d*HPVK$g`yeZgJH#J$QJZ<w*OMP?KR=<^{W|BTE9c8PEq~3Cv7II4r$W8UPbb(&pXQL+{"
    "4?GW3eolW)Xqn1q-XOYq{-1i1f6D(s-PMa_1)l-0jaIv9iwSr`)g>v0cy|C=r#T|%m%1o5p$@RDvoepOd4(A!S!E6X%vXUC&t;H0"
    "U{+H?eLuQi#5CS+N>V#@odi62i7p>_OX1!vZ>g<-L~qnBwNy1w#o;U6=ng%VJb|MzAB5(q&Y=wQjNh8H7^lSWo=4IeF}}9TrfF?*"
    "1m4qH(?y2@6V1=`qqp7^<%O{C>5^W})g{$Dod(fo6Nk|ZHH8mKIhCJY@)tmc{?SK6nWaUj2sfwFIudia2iowEdC0@KvMLPiHiw!7"
    "vYVi{)&E`f(iglNs=Q+TmKLdDP?{;=#|>!(uJkhrkCHLeM7F}ZrUCt)aRT~HnNahHJv2}T2Y!XBexz3Fsqzac?y8zl417LX8pBra"
    "Ngt{$wK3AW6D;QavQioY6UV`7YCvC?lhGWZV!)x2sBKb&hafh0R7IV&r31sT`QbleTzc5L60l@jLoJ+a7O2h6twkTp`(WRgYUU0+"
    "eVDD52$ofzKZX_<O{>Y(f6}+q?_s&kU42`s(W_t`wZPlO_WFfr6h`t#DeV0t)71RX2xaR!J;Z$l_p-U$^<=cJ9@s0t#$4m8^ra~Y"
    "-~LKQ$~`qu9iyqiwOq*jDHUarKUoT^56mUAi3Ujz{?qkJ9w0MdN0&UNnX)vP*?dY>bW`ZCRPf2GU|i9%Uw!L;VJdsm{C-|3IW23<"
    "QvSnCl=XZnm_#0hPvGA|TV*_t#C?;<2eLs5P<o)Ct@D~2y7Zw`3_oOfV#09l2Ry7tv&?20FV!(Z88Lf_Omm%!!R(|A{}XB;-6h6L"
    "rVn`&L&fwrP_^}_J`kY}G<R9L0H17th}1^<$cGrs^N6S2D5F{#n$7RjjIfE`7t~Y@fa1-LdAJC@0q!7QP-AGlrm`mDzWIee(dT42"
    "7*SX7=ud%q0W&*hvn=IUs>DnECqS)ZoCs)s9wE!xUp?4-Nxl<UMF|3jVts!WV$^p~HK`DNGrMl00Yn|U$52w;;-v{1i`{p(-S!s3"
    "!xsR_1aV0CF6O=kH&h!`66oOM5JypD*UlTm+qSdq1)2--;(>h01th0Q$0hvU=2U1pX5a4CT?UIw2n&2B-4PSMg@P}qy6JXadHvb@"
    "M!FMht_b}tn|Y_ykO5+MnEL?FY#wb}{BDu7g8dGW`}B=hR0dGnVD3O6uYIr-tV!HSg=p7LpfLTxHoNyQaA`9b<Z78L<<&3X!}q~B"
    "?CxY9jO#Vv<k#Tv0{^p}Hde_e;JN#tZH~!CbIt1>*r`rKOH`$1lGB~t_z1e?9G?ER6vvaD1PU*si859#mrI;lMbT|@m}-ZTQY!Dd"
    "Kaj%B_rj_>+d8E-e%bW{C?9nm+-w7I>vTju=;Wr<NGi#6KIdw~9tXbLozUHQ_aJS9{ulw2EC~ExM730;_lhfr{S55St7=O{l}e(_"
    "N}zcXAbbQg=4`y%bgG7^-;X8+uLW$^j<-^m21_&7OC%ij5_b+h8RAKETy--Yl<#3*Kd6SV>K!~yt^`lfO_R~9?TzD=w1>*Fa;Mkq"
    "p3+`90PeI8So61E*^f};=yT}EH#8I$WV@BzhLvuBPPE)&2j=^P?Gz&)$w6B;oL8C7h^Q&`Z`?ZYNpMrJtvbSQWuCFhF}pj%un5m("
    "<7SLh@oEGwNG7iwWmZX4LszBxvg=xx0m?DCdy9sMj<50T8j*Y_ol;}zAOE!;FCD40_eO0smrYN^yhAQ>#{g;GVJ_$34tv4f+Qck2"
    "gCvhRr-Q0DWsy3rlXp^hvaR21Yj>WPxT=HYFlG$9`IF94NR5N%+sfk$&BXAQ)Cq5u%XKx$LiXfHQdcLjJ{^J&B?ju|(SO1t#_FWX"
    "R@_X5H%y7U<N{VUMifu2pdb)G=kWwQSwqb7WPO=qyv6jnxu#FcF?~&*nB2-%$b4t3IRKxv>py=Q9R4j;rX%3m6a6|+7)j)gt2Xn<"
    "R_k=V&4*AMc=J;5p2pNe{efsQT=l1^GS3@;=WfG;{DZo?q~tO2y(?aUZQK*9<4<FhvVtwAq+F^wp9*!db!#}xDUdgq|JU%I!88W<"
    "N<hVE6zz6dC3oa6#FA}viFZ;9Q{TI<o^l;E32#n#SG&9PtsBqglF8+penmy07j(?%z%^jy3bhV%aNBjz=>Tu|2Z+~<+ENQ}*bl)#"
    ">mpWY-0hnDftmRlWBd_3?}YS_BCZaDUCD?B4@pM0qVGe*!U>qMaj^>}sXx(ss*`|eeoR&EnMUY=f>5ioz?^@D-A$5>k{VcfS(b57"
    "jpeeGO$tkLGe`d{<!Kk}QCwH%Ti|)wpjlps{Yg5VM%|Nq%sRXGFfb!z>jS)m2V|pPpxn|?FPRUE`$sBZ^t&TMe+;YZuYOcL;G4Fi"
    "a2qo&(3+;x6>1??yC-s$pRZt?R^a_C3mhQn5Yu+R*0TEl1kVH$(sg$}#@3gzz2)9W6>yh(K!+1<&vrglLhKt03(iaF=^6gJH}L!t"
    "=3lukf3{~yay<DF*F&TZEMz(qcwwO9ia=GF9kjePqf^Prp}%Y;*ZuJJs&rN|xawJtVId!3?n_BOJn;^GuG&j4Dy9y))qi{1;XKCO"
    "h&_Aq4$(gcbm$)NkuvhmEH>i<0oT{muGB?=ufLPW?tDN&JYycrSSify=a`i$bd~F4Brj7s)fCUZfi}9nLy7V2+px}9VD3}g=K)6b"
    "38GGQ>0@5$hQT*pxT|3pi80I!q`2eO(<}?VfH+nRF{%yJ-Vm#Nao@Ytl9lR1wo}P0q5q%1RD4Y%j_(UkuGYso87;>o<hnE4bNFZF"
    "A-#ZYbOK^T!ms}Vhqn7uwui@SVDK#<W`6p=^;Q0FtyGWVdIiV*%$|CBD^>^BX4{X|_MeD`0!TrX^%I?yzVTloVm4IF1%W?b%S6oL"
    "dYKIW&PiS5fBRB<?zxRSy<@MdT_<DTWi8|&qY`;Zp!pxe18i64OVlS+A=FN8>+G1r0>FiDfEXXpNZEr~|DLwU0`nsNT#c(9;d;);"
    "btCsE?u>-JoBe4{So3PNhWeVsn7=db1nf<f)C}iEQYmy2G4-bRz1hRlsgWtkTe+4*sz@E74)}5T4{_&bLJqAX<F89@-`r|T+o5|g"
    "by7vZ9_GNa@_;k_NSD<!(*}N%Mph|%+H5!%=TE?$v&e8MFDdjY=>GT2u4l8|<Id~4=H?(<E9nB}=pWd^WyJCA82xA&tlp{j{5?Fl"
    "06gq~G@<m~$ELeVreE=6-BAjfrqYfl(?GpJKcSXt7kBnA>D->@PJ!4p<dd+>CqSjkunk)ax&)#}efVQfvbn0uD4`mOsMt!1z}mM;"
    "S@le9;dLst>Zo3-<_hyn)wv8%YKU4$CuzUxK&$j(H##riH3m^;31WD8@SwU5eTR$9CF<rn%e_K$wCe(Pb?K?h#tdboPvJq^z?r|L"
    "5AnS_7`2!D6bxrH&x99;R5q0*Y`7m+KPt?{0h_O7b1G80jEg6(>coB5rM@^uZXka9A$%x3p8qCrvl!yQ=intfi0LOvA<0#gE(<m~"
    "f^BV#lcqS(t#$nRjQ#t)tL__g(I8p8<%hdduL)_4ZV9xr-AHY>4ci0dmtYLPqYnIW#IN+Z-lIlwGbzkDskHpXYw@nL)px2mxCps("
    "B5~cQ>`tC?cxAK5?21zgXT5LaEmcvcfF2KkJl%k8w)Rt2{TsOAQ5bh(eOyLzw!oiZ`T3Fx15c0TpVbAaXZjd&>l(ItPMA9j;KNs9"
    "Tz~W!a83Jewp;4ADic`#RrviBu=aMgw-mqPU#Xudt{$0o`~g?Rye%|~=%k*Yr>a8g2+ia&y0lwK2ss~0=$<{H>s;_wBHd~7ckX2F"
    "8_BGys)f=XEUz<gH7Vw}z1c_Yp;TV0EdIAtgQIz_cOfjuOZ80GZ!?FApgQWfTfKS@Yq3>;?Jjy05IUt>`?=z}WZaMI?4b_vuVBc7"
    "5kZ13_i#Ap!)y%aIkb$&a$YVkf16|+t`e#--Yb<s<<Uzh!c@~XKE8D)XA?UWkrs+E#`WZRgP-1YIY$J&QvsMYoW7T_U|1ryc2p8r"
    "ZvZNw7HoJix8&d1o@u;k)wdc?UFoi>OQ|I8^pmaYYiBr(!!xT@?qJmKN-B5y;~`W*?RZ22gG2=Wg1!PrIF9%DN|uN{o0K2;Kggd+"
    "IU}A!A)n^YLhS-+&3u2-+ki^$7xbG-&WJUdX=EVE+auTchKzxl$t-_LOFV1b2`^jeV7J)(sT6L_E8zA{ZJqn0a>#W}O9t=R;UaPv"
    "5FiqEe1ykFc={35c^ARQWMM=p?gNDBOHa)ZnZ+qo7;xhkwx`+NiOtKp2DN2Z!R`7_$emKNnRC&&HW&xS;SYK2>XUzjS<X*Q@RQLr"
    "BX&YWB5KPYg*}x$oKhb!pCAg&R^<>Y`rGRB(uTh0AIz_6rS}W);7aTZ@T(4L8P`+ysS1C_9dX|nn$Mdg8D{7?FNGZ>ph_|hclkLs"
    "80Zj4Y_57m)m+s^9R!>Ci5o(juw=qBH^r>>^G}3rkv5#w>llavx9%XX{eC7ABlm%Hpt8Cqtx+Xqklf(D@{{VvXC%8?Opo~%5MWTm"
    "KY`v}p1>u2nsRd<%>6T<{BCY6XSj;x9CU+T>TmdZpnj;QSI^s}&&w7$qRP?&<*`Ogo~uHLW+kBuCITgXh5oxGwi{A6FysKOpeSc+"
    "cYy>~plVZ4Q37`{3FU|>tR5lO^;M;VrSxEbl};&2A5Cx>`1U^3Pm1z0RSW861~4xbb%tiHNv)-(+MzP5&QzXL(P<M#r|Ab7ET7SM"
    "=$-Abf~WR;u&k6#GEZz}wBm?4B@^CBP|m-i!ojTjgVT5C%K;q{Gl0q<7OVwRfQ^bL6X_2B3EedgbFmn6@&=w<fohwi=9Qc?sc^Nv"
    "xK~H1Zc@=H{z7VUBt@wCGK7-@BX09Y>O9`Ftkigy4IZ(G{^39QJw|Z_XOJb}^nInPyrXn3zspmD#K8BT%XWH!>x|&e;brN=z$ek7"
    "_Q7K&Nezr>10X~gWrj+c#giy1P><@+fZ&&iZH<6)B_xAAr>2ik619)-&@nm)kJ#h7C<f)Sy3U$PQC9g9EW2IUH7da!V}A1!(G-kp"
    "J1R~c$m&KTkNH=9K#ekEbc4WJz9$dONUEjFP^3EMosjIo&Qgo7O9`5(LVV49so#PalvdMdAoO(&v5_}AP#gGDE#fSqo6QC7j5xd!"
    "Of&$GJTFDPXMRZghEyxb0ex{#28Pau9>wkoZ^RquXa0az(pt(7HTVH|PaoKRDOrceecaVIvw0LB!}r4|mSe@TWUE;dy2ztlb+TH)"
    "Tz(bx1(@JRWV@Y}rhF0W-+O)~85Q=@U!a~#ZW%*UTouWG@Tpkn@2vRK?(h977xDZ{y;v}Y7GYVr0C;3N>FAZg$l1Q1hrwpPz?*Dv"
    "Ss`Whtb|H!R_DOb-q2>Q3q-gBdmAOGq!#X7S87O3sViscYuZb_^&7lvXDF#Z=sOeSLTZ55M}JRi^itSW4zgX}XX6ugP1){l_kwk9"
    "QGKNB`(Ca~XiwV%RsAg+)p>Q6*8xKlsQr>kWv3t|Q;8@wMkW=o?~!EJO>CVH(;nzsA6D>tFgO1dOda@;lE}BQ2f%s`1Fzlz9m~S1"
    "Z{nSw0y&ppjy{tql2BELMV<v~Nd;uTkKbi?)i}STSNOjH)B}<CIM2pR8XhPMrD|vZ*g!V^Iy9IY`7>N@SPsPXQnV8uSelm7H}aL-"
    "lHd5EndmPv`4WuwpHe|wce6~Eb5z9bc6V`S6GJYF7k1r2W{B<KlF|Dvcs=-$-mFd|I-NosJq4U&$Amh8^OU0BWFt6jd)y_93d(qC"
    "#x~P!iY!;hWwq&L7OIv~Nxi0^5|?MoxONfD{8^ykIyoG=8?f3Xikfi)vZHqjPZo{HmKpISA6Q#!+K#7PD8uYZnY^M;)Kb}JlIa>?"
    "7<JTRb=(x;!8DAPD{`GPHT2<osf77|3SBfQESa<qY*Zn?zFNnPVaxXSHsYRvw@!jRoWncc<f^g=RuqB%8(`I(_ZttD@3^qKz<s<)"
    "a*dC(G5_{`xg|%%?qWZeAEbY5&d>mrPI9YOfvoy_v(EMROX<{UW$1^Vz&?Afpf8Z60zBeJc>f|v#?Ps{dO>4&l$Xg|m1^*%w#L?K"
    "w5J?O!}Ef$H`|$hE!c9RP+t9W*m9E_yg0SkjuJ`SK4Nd0fzM?D-?!a03(`uA$WVIAA^J2>(ljxt<u{$ni$oNAV%`{tdY4}r?Y^A?"
    "ifOPMmI5jx_}X4RMdd>$<Tv#P+g+AIu>TxjSVdq-_LQv6>>Pw|Cxw;1r8Jy7)X~f9-GeuL&lLiRDYxI>%njPUN&!4`Mnpy1!ErnO"
    "%t4p=j+BfoVk&W7?|Ik~ZTqJtbZ0Zp@DcEe)rdsCoP$@FptdxTqGUX9_N83n3c#L=Iw}9+G9GPx$PZj@*m<y>N{E(cr6WM6I4mux"
    "zb~x2qzx?P$dKJ5vU|98*XKE~x+KP^wmb7#(dJOOdW+fdlZEiXMp8m|F)M_j)HZ9|h1+uQn{oxSW~(xcmv{adqg8Eh1pgkIY6b+B"
    "h2k`;K{VPY%gJ}S(iy-$mb*@>&0*7@fwev3L{eJnA@0scjEzyX^!s=ns_B)>q)kP3{nb`(d@3#Qq*tI7dQct2^WzffJWNqNAV?~z"
    "L7(HN(9jsy>iG70M9I(aiGk7<<C_kwr79F_XV(YA?!=uG+rz92{MfE#l%wjhS%s-+@JL_H@g7NPSa52*U15w+KBr%vfZwhMU(be-"
    "w^xr1Jy$>LX*$1Y=+B{Ka)-LARbJf8CBysXckHaCt=1uFWfe69>zJt~t94!zKf<k_Ji+?~@yzxVP8Pb2_w9rDejazt2W~yl52_FK"
    "Z)zGB<Wzb)Z44dc`_Ny>T{gvW*o}g(ByoL;8_{>Pla3<(ey-|k;}s-(PS|%HXHUB`Hnt8<n9EGEy;{%U?j=-FVE+)r`2y+ySl(hF"
    "-3GS&+peD^fVU`@$8385j|XeIXeQf?f#7~)Rg>+rVQWmJay5eN+0<81mKqT-DMq*?W`7Ysro1YkdW(UoNe7#~01X(|S;n{>@o;xy"
    "Dlz?^+OGYl>N1Q!&wDtBi>#m|Rz~3uU39bvt!%QeoKcI}O}T8bhBJ!T8kPA&WwnvBNdl$jWpiyUA#>6OE2&NWfr^aSG`xV9Fj^$)"
    "oCgTxaNg(X^S<AM>mTTB{BjQaUf%b)zt8jeyrj+8-EsT2DKe+0%0u5e4oY>*AsIC0=Pup!|36r*O#G5V4$CI0n~_`os+)BOm1`$f"
    "+f}HtRegt67%|~_ynP1jTMRbwMyy3Oa?WI%#Rc(t<B)^r`25vPe#JbR#h>at^Es^RSuKRLZkHjNK!nl?3%11}e#sooOyH}`pnM0F"
    "lmHLNc($Q5f2!RN?Q61&;uSK4>$Tx&*CSHf8?liE6pOvaRwodT?MCF12Tg5;?>UX=Dk|?J>L<aKCBd8=AnXR5)mJ@RQV#V|hB-!U"
    "*3AvM8epp)HOHryNx!}yE8u+^PTFY4<rposFG!n~;5v<5#B*)XzY#Ebr~1DUKQ|JgkjEk!_46>d(VOteSK+7Jsc<KD<9RLPHu)Tx"
    "LG|<i*7*@Lti80Jn(h6tXxq3aeoBg_W+w%w@4;EOyH|?mNu6Ok4wwfb1o@P$QVLtW1bQa0G7suJL~~jCutwQ&GcKWL;79*J_C9Xc"
    "=({?fN6c=?vq4>n6P(VjBh#JmyGfpOk7?~{kFFzO19$L%?4Vv*3IAKAVRItXXt#xmO`$oG)WbWcKhc8tFdd=>s-i-^iw_~{>GM2L"
    "?ri;p=K@&l&+T1@MF(`b9k$+~UvAPGdJ0kXYDiEqmEzZ23QNB|Nzck!8qno}{E~~s#Fz3A7eFU2!#8J{9^Zd;QC&{@G&$yluOYLu"
    "khAsc2Kf6Akr_C@)eRe8iFh;{PjU%5Iu1GCq{Grli(xCeX|6+&q80KD-9b~aTFT<<d0FTN`H1t4JKuEm#4*Tlwnr|Shdp%@X#4dC"
    "Wa@qTDP+IPqbDDSe_o9hyrKo_vYair=Nr05+I6GtqCs9u6&m3N?9T#y-QFEvM}IR@z;5IaY?J+2Niw-^oe7WpGm2+*tinI>3d9Ka"
    "!19hrC3g5py*WNExAT<bMSkXXGikopL9Mfs(q`MIw@SGU+YEWpzM_HWm_g}J_PM-zB&I0d!OfbbLuYT%T%Wy<>l(<Clj0i0%p<O!"
    "9!is@4^SOv(n(uJi$d9&q&Mkf@p`Pn?>d8jXcAS!h`*nkqEZdC%jM}~+z5|*tLH>Nk1YKy>XQce>Rvg>2a&`5DBaRUQC>*fO}?q8"
    "-)LtzGj!JTe@Wu%)4p;gezqsozsoG&x1A0dYNT>Rer_#GX%K#9m0sjpL|Uz|J1z7X9pHVu*BmC5%X;6mwM{l9)Dhor0$${xhgf{a"
    "ih491_Bd5(zBk^T&y-1}uJnwRN8qJn(BLQdFX&nc&z2mMN*_S_LWmj<=uoUydk`b7lIQFNy)MxcD4v-w>~Ve^p1b4R2;(g-V4tJ-"
    "uP#W_VXX2cJtcR-UJenPkC90}&JV$lM(L=&XY=i=TtoN9r%VZd#ns#w-W6{U^6VGvaad+-occ<}q>lO6*JWT;Tq$R$4)G51Mtu9F"
    "zAR@XlbdWI=W2z_*DG{RTH>|PtrU}E7V;OI6?>Gc{!=p#>hOFG&(2BIl((p<h;ceS!e}buHpc@sikQLm7>*#fXu*A#BNrmwV;yGg"
    "FOcX#W&IAaw$8cVYxe*D`1}hT|ES~"
)

U_EPS = 2.0 ** -53
ETA_SUB = 1e-290


def frob_upper(A):
    """Rigorous float64 upper bound on ||A||_F."""
    A = np.asarray(A, dtype=np.float64)
    assert np.all(np.isfinite(A))
    n = A.size
    s = float(np.sum(A * A))
    # Upper bound sum of squares with Higham gamma_n + subnormal guard, then sqrt * (1 + 2u)
    s_hi = (1.0 + 1e-11) * s + (n + 4) * ETA_SUB
    return math.sqrt(s_hi) * (1.0 + 4.0 * U_EPS)


def matmul_with_frob_err(A, B):
    """
    Compute C = fl(A @ B) and a rigorous upper bound on ||C - A @ B||_F.
    By Higham (2002) Eq. 3.12, |fl(AB) - AB| <= gamma_k |A||B| + k*2^-1022,
    so ||fl(AB) - AB||_F <= gamma_k || |A| |B| ||_F + k * sqrt(m*n) * 2^-1022
                        <= gamma_k ||A||_F ||B||_F + k * sqrt(m*n) * ETA_SUB.
    (Note: || |A| |B| ||_F <= ||A||_F ||B||_F by Cauchy-Schwarz on each entry!)
    """
    m, k = A.shape
    k2, n = B.shape
    assert k == k2 and k <= 65536
    C = A @ B
    assert np.all(np.isfinite(C)) and float(np.max(np.abs(C))) < 1e100
    gamma_k = (k * U_EPS) / (1.0 - k * U_EPS)
    err_f = (1.0 + 1e-9) * gamma_k * frob_upper(A) * frob_upper(B) + (k * math.sqrt(m * n) + 1.0) * ETA_SUB
    return C, err_f


def op_norm_transfer_bound(m0, m1):
    """
    Rigorous upper bound on c = ||M0^T M0 + M1^T M1||_2:
      - If dr == dl (square bulk sites): use ||M0^T M0 + M1^T M1||_2 <= 1 + ||M0^T M0 + M1^T M1 - I||_F!
      - Otherwise (boundary sites with dl=1 or dr=1): use ||M0^T M0 + M1^T M1||_F!
    Rounding error in forming G = M0^T M0 + M1^T M1 is explicitly added via matmul_with_frob_err.
    """
    dl, dr = m0.shape
    g0, e0 = matmul_with_frob_err(m0.T, m0)
    g1, e1 = matmul_with_frob_err(m1.T, m1)
    G = g0 + g1
    e_add = e0 + e1 + U_EPS * frob_upper(G) + dr * ETA_SUB
    if dl == dr:
        D = G - np.eye(dr)
        # |fl(G - I) - (G - I)| <= u * |D|
        e_sub = e_add + U_EPS * frob_upper(D) + dr * ETA_SUB
        return (1.0 + frob_upper(D) + e_sub) * (1.0 + 1e-12)
    return (frob_upper(G) + e_add) * (1.0 + 1e-12)


def step_left_spec(L_hat, err2, m0, m1, c_k, op_left="I"):
    """
    Apply single-site transfer step to (L_hat, err2) where ||L_exact - L_hat||_2 <= err2,
    returning (L_next_hat, err2_next) where ||L_next_exact - L_next_hat||_2 <= err2_next.

    By Cauchy-Schwarz:
      - For op='I':  ||M0^T dL M0 + M1^T dL M1||_2 <= c_k * ||dL||_2
      - For op='Sz': ||0.5*(M0^T dL M0 - M1^T dL M1)||_2 <= 0.5 * c_k * ||dL||_2
      - For op='Sp': ||M0^T dL M1||_2 <= ||M0||_2 ||M1||_2 ||dL||_2 <= c_k * ||dL||_2
      - For op='Sm': ||M1^T dL M0||_2 <= ||M1||_2 ||M0||_2 ||dL||_2 <= c_k * ||dL||_2
    (Since M0^T M0 <= M0^T M0 + M1^T M1 => ||M0||_2^2 <= c_k and ||M1||_2^2 <= c_k => ||M0||_2 ||M1||_2 <= c_k!)
    """
    if op_left == "I":
        t0, e0a = matmul_with_frob_err(L_hat, m0)
        p0, e0b = matmul_with_frob_err(m0.T, t0)
        t1, e1a = matmul_with_frob_err(L_hat, m1)
        p1, e1b = matmul_with_frob_err(m1.T, t1)
        out = p0 + p1
        # Local rounding error in Frobenius norm (which upper-bounds spectral norm ||.||_2!)
        loc = (
            frob_upper(m0) * e0a + e0b
            + frob_upper(m1) * e1a + e1b
            + U_EPS * frob_upper(out) + out.size * ETA_SUB
        )
        err_next = (1.0 + 1e-11) * (c_k * err2 + loc) + ETA_SUB
        return out, err_next
    if op_left == "Sz":
        t0, e0a = matmul_with_frob_err(L_hat, m0)
        p0, e0b = matmul_with_frob_err(m0.T, t0)
        t1, e1a = matmul_with_frob_err(L_hat, m1)
        p1, e1b = matmul_with_frob_err(m1.T, t1)
        diff = p0 - p1
        out = 0.5 * diff
        loc = 0.5 * (
            frob_upper(m0) * e0a + e0b
            + frob_upper(m1) * e1a + e1b
            + U_EPS * frob_upper(diff) + diff.size * ETA_SUB
        )
        err_next = (1.0 + 1e-11) * (0.5 * c_k * err2 + loc) + ETA_SUB
        return out, err_next
    if op_left == "Sp":
        t, ea = matmul_with_frob_err(L_hat, m1)
        out, eb = matmul_with_frob_err(m0.T, t)
        loc = frob_upper(m0) * ea + eb + ETA_SUB
        err_next = (1.0 + 1e-11) * (c_k * err2 + loc) + ETA_SUB
        return out, err_next
    if op_left == "Sm":
        t, ea = matmul_with_frob_err(L_hat, m0)
        out, eb = matmul_with_frob_err(m1.T, t)
        loc = frob_upper(m1) * ea + eb + ETA_SUB
        err_next = (1.0 + 1e-11) * (c_k * err2 + loc) + ETA_SUB
        return out, err_next
    raise ValueError(op_left)


def step_right_trace(R_hat, err1, m0, m1, c_k):
    """
    Apply right transfer step E_k^*(R) = M0 R M0^T + M1 R M1^T to (R_hat, err1)
    where ||R_exact - R_hat||_1 <= err1 (trace / nuclear norm).
    By duality ||E_k^*(dR)||_1 <= c_k ||dR||_1, and for any dl x dl matrix E_loc,
    ||E_loc||_1 <= sqrt(dl) * ||E_loc||_F!
    """
    dl = m0.shape[0]
    t0, e0a = matmul_with_frob_err(m0, R_hat)
    p0, e0b = matmul_with_frob_err(t0, m0.T)
    t1, e1a = matmul_with_frob_err(m1, R_hat)
    p1, e1b = matmul_with_frob_err(t1, m1.T)
    out = p0 + p1
    loc_f = (
        frob_upper(m0) * e0a + e0b
        + frob_upper(m1) * e1a + e1b
        + U_EPS * frob_upper(out) + out.size * ETA_SUB
    )
    loc_1 = math.sqrt(float(dl)) * (1.0 + 4.0 * U_EPS) * loc_f
    err_next = (1.0 + 1e-11) * (c_k * err1 + loc_1) + ETA_SUB
    return out, err_next


def inner_spec_trace_err(A_hat, err2_A, R_hat, err1_R):
    """
    Rigorous scalar enclosure of Tr(A^T R) = sum_(i,j) A[i,j] * R[i,j]
    given ||A - A_hat||_2 <= err2_A and ||R - R_hat||_1 <= err1_R!
    By Holder's inequality |Tr(X^T Y)| <= ||X||_2 * ||Y||_1:
      |Tr(A^T R) - Tr(A_hat^T R_hat)|
        <= ||A_hat||_2 * err1_R + ||R_hat||_1 * err2_A + err2_A * err1_R
        <= ||A_hat||_F * err1_R + sqrt(d) * ||R_hat||_F * err2_A + err2_A * err1_R,
    plus Higham inner-product rounding error of fl(sum A_hat * R_hat)!
    """
    d = A_hat.shape[0]
    n = A_hat.size
    a_flat = A_hat.reshape(1, n)
    r_flat = R_hat.reshape(n, 1)
    val_arr, e_dot = matmul_with_frob_err(a_flat, r_flat)
    val = float(val_arr[0, 0])
    # Note: ||R_hat||_1 <= sqrt(d) * ||R_hat||_F (tight within sqrt(48) < 7!)
    nrmA = frob_upper(A_hat)
    nrmR1 = math.sqrt(float(d)) * (1.0 + 4.0 * U_EPS) * frob_upper(R_hat)
    err = (1.0 + 1e-11) * (nrmA * err1_R + nrmR1 * err2_A + err2_A * err1_R + e_dot) + ETA_SUB
    return val, err


def is_dimer(p, q):
    x1, y1 = p
    x2, y2 = q
    if x1 > x2:
        x1, y1, x2, y2 = x2, y2, x1, y1
    if x2 - x1 == 1 and y2 - y1 == 1 and x1 % 2 == 0 and y1 % 2 == 0:
        return True
    if x2 - x1 == 1 and y2 - y1 == -1 and x1 % 2 == 1 and y1 % 2 == 0:
        return True
    return False


def verify_tiling_and_build_bonds(W, L):
    assert W % 2 == 0 and L % 2 == 0
    sites = [(1 + c, r) for c in range(L) for r in range(W)]
    assert len(set(sites)) == W * L
    for p in sites[:8]:
        for dx, dy in ((1, 1), (1, -1)):
            q = (p[0] + dx, p[1] + dy)
            assert is_dimer(p, q) == is_dimer((p[0] + L, p[1]), (q[0] + L, q[1]))
            assert is_dimer(p, q) == is_dimer((p[0], p[1] + W), (q[0], q[1] + W))

    s2i = {p: i for i, p in enumerate(sites)}
    dimer_bonds, sq_bonds = [], []
    for i, (x, y) in enumerate(sites):
        for dx, dy in ((1, 0), (0, 1)):
            if (x + dx, y + dy) in s2i:
                sq_bonds.append((i, s2i[(x + dx, y + dy)]))
        for dx, dy in ((1, 1), (1, -1)):
            if (x + dx, y + dy) in s2i and is_dimer((x, y), (x + dx, y + dy)):
                dimer_bonds.append((i, s2i[(x + dx, y + dy)]))
    return len(sites), dimer_bonds, sq_bonds


def certify_mps_energy_intervals(A, bonds):
    """
    Compute exact Fraction enclosures ((Z_lo, Z_hi), (E_lo, E_hi)) of the
    power-of-two rescaled norm Z and bond-sum energy E for an exact binary64 MPS A.
    """
    N = len(A)
    # Precompute transfer-norm contraction bounds c_k for each site (or cache by id!)
    c_cache = {}
    c_list = []
    for m0, m1 in A:
        key = (id(m0), id(m1))
        if key not in c_cache:
            c_cache[key] = op_norm_transfer_bound(m0, m1)
        c_list.append(c_cache[key])

    L_env = [(np.ones((1, 1)), 0.0)]
    exps = []
    for k in range(N):
        m0, m1 = A[k]
        Xk, ek = step_left_spec(L_env[-1][0], L_env[-1][1], m0, m1, c_list[k], "I")
        mx = float(np.max(np.abs(Xk)))
        exp2 = -int(math.floor(math.log2(mx))) if mx > 0.0 else 0
        sc = math.ldexp(1.0, exp2)
        exps.append(exp2)
        L_env.append((Xk * sc, ek * sc + ETA_SUB))

    zv, ze = float(L_env[N][0][0, 0]), float(L_env[N][1])
    z_lo = Fraction(zv) - Fraction(ze)
    z_hi = Fraction(zv) + Fraction(ze)
    assert z_lo > 0, f"Certified norm lower bound not positive: {z_lo} (zv={zv}, ze={ze})"

    R_env = [None] * (N + 1)
    R_env[N] = (np.ones((1, 1)), 0.0)
    for k in range(N - 1, -1, -1):
        m0, m1 = A[k]
        Rk, ek = step_right_trace(R_env[k + 1][0], R_env[k + 1][1], m0, m1, c_list[k])
        sc = math.ldexp(1.0, exps[k])
        R_env[k] = (Rk * sc, ek * sc + ETA_SUB)

    by_u = {}
    for u, v in bonds:
        a, b = (u, v) if u < v else (v, u)
        by_u.setdefault(a, []).append(b)

    e_lo = Fraction(0)
    e_hi = Fraction(0)
    for u, targets in by_u.items():
        max_v = max(targets)
        tset = set(targets)
        m0, m1 = A[u]
        Lu, eLu = L_env[u]
        sc_u = math.ldexp(1.0, exps[u])
        Cz, ez = step_left_spec(Lu, eLu, m0, m1, c_list[u], "Sz")
        Cz, ez = Cz * sc_u, ez * sc_u + ETA_SUB
        Cp, ep = step_left_spec(Lu, eLu, m0, m1, c_list[u], "Sp")
        Cp, ep = Cp * sc_u, ep * sc_u + ETA_SUB
        Cm, em = step_left_spec(Lu, eLu, m0, m1, c_list[u], "Sm")
        Cm, em = Cm * sc_u, em * sc_u + ETA_SUB

        for k in range(u + 1, max_v + 1):
            mk0, mk1 = A[k]
            ck = c_list[k]
            sc_k = math.ldexp(1.0, exps[k])
            if k in tset:
                Rk, eRk = R_env[k + 1]
                Az, eAz = step_left_spec(Cz, ez, mk0, mk1, ck, "Sz")
                Az, eAz = Az * sc_k, eAz * sc_k + ETA_SUB
                Apm, eApm = step_left_spec(Cp, ep, mk0, mk1, ck, "Sm")
                Apm, eApm = Apm * (0.5 * sc_k), eApm * (0.5 * sc_k) + ETA_SUB
                Amp, eAmp = step_left_spec(Cm, em, mk0, mk1, ck, "Sp")
                Amp, eAmp = Amp * (0.5 * sc_k), eAmp * (0.5 * sc_k) + ETA_SUB

                At1 = Az + Apm
                Atot = At1 + Amp
                eAtot = (1.0 + 1e-11) * (
                    eAz + eApm + eAmp
                    + U_EPS * (frob_upper(At1) + frob_upper(Atot))
                    + 2.0 * Atot.size * ETA_SUB
                ) + ETA_SUB
                bv, be = inner_spec_trace_err(Atot, eAtot, Rk, eRk)
                e_lo += Fraction(bv) - Fraction(be)
                e_hi += Fraction(bv) + Fraction(be)
            if k < max_v:
                Cz, ez = step_left_spec(Cz, ez, mk0, mk1, ck, "I")
                Cz, ez = Cz * sc_k, ez * sc_k + ETA_SUB
                Cp, ep = step_left_spec(Cp, ep, mk0, mk1, ck, "I")
                Cp, ep = Cp * sc_k, ep * sc_k + ETA_SUB
                Cm, em = step_left_spec(Cm, em, mk0, mk1, ck, "I")
                Cm, em = Cm * sc_k, em * sc_k + ETA_SUB

    return (z_lo, z_hi), (e_lo, e_hi)


def self_test_higham_vs_exact():
    """Verify spectral/trace-norm MPS enclosure strictly contains exact Fraction energy on 4 sites."""
    A = [
        (np.array([[1.0, -0.5]]), np.array([[0.25, 0.75]])),
        (np.array([[0.5, 0.25], [-0.5, 1.0]]), np.array([[0.75, -0.25], [0.25, 0.5]])),
        (np.array([[0.25, 0.5], [0.75, -0.25]]), np.array([[-0.5, 0.25], [0.5, 0.75]])),
        (np.array([[0.5], [-0.75]]), np.array([[0.25], [0.5]])),
    ]
    bonds = [(0, 1), (1, 2), (2, 3), (0, 3)]
    psi = []
    for mask in range(16):
        vec = np.array([[1.0]])
        for k in range(4):
            vec = vec @ A[k][(mask >> k) & 1]
        psi.append(Fraction(float(vec[0, 0])))
    z_ex = sum(c * c for c in psi)
    e_ex = Fraction(0)
    for u, v in bonds:
        for m in range(16):
            if ((m >> u) & 1) == ((m >> v) & 1):
                e_ex += Fraction(1, 4) * psi[m] * psi[m]
            else:
                e_ex -= Fraction(1, 4) * psi[m] * psi[m]
                e_ex += Fraction(1, 2) * psi[m] * psi[m ^ ((1 << u) | (1 << v))]
    ratio_ex = e_ex / z_ex
    (z_lo, z_hi), (e_lo, e_hi) = certify_mps_energy_intervals(A, bonds)
    r_lo = min(e_lo / z_lo, e_lo / z_hi, e_hi / z_lo, e_hi / z_hi)
    r_hi = max(e_lo / z_lo, e_lo / z_hi, e_hi / z_lo, e_hi / z_hi)
    assert r_lo <= ratio_ex <= r_hi


def unpack_bulk_mps():
    raw = zlib.decompress(base64.b85decode(MPS_BLOB))
    arr = np.frombuffer(raw, dtype="<i2")
    n_mat = CELL_LEN * 2 * CHI * CHI
    assert len(arr) == n_mat + CHI
    mats_i = arr[:n_mat].reshape(CELL_LEN, 2, CHI, CHI)
    v_i = arr[n_mat:].reshape(CHI)

    sc = math.ldexp(1.0, -SCALE_BITS)
    cell = []
    for r in range(CELL_LEN):
        m0 = mats_i[r, 0].astype(np.float64) * sc
        m1 = mats_i[r, 1].astype(np.float64) * sc
        assert np.array_equal(m0 * (1 << SCALE_BITS), mats_i[r, 0])
        assert np.array_equal(m1 * (1 << SCALE_BITS), mats_i[r, 1])
        cell.append((m0, m1))

    v_i64 = v_i.astype(np.int64)
    c0_m0_i64 = v_i64.reshape(1, CHI) @ mats_i[0, 0].astype(np.int64)
    c0_m1_i64 = v_i64.reshape(1, CHI) @ mats_i[0, 1].astype(np.int64)
    cl_m0_i64 = mats_i[-1, 0].astype(np.int64) @ v_i64.reshape(CHI, 1)
    cl_m1_i64 = mats_i[-1, 1].astype(np.int64) @ v_i64.reshape(CHI, 1)
    for mat in (c0_m0_i64, c0_m1_i64, cl_m0_i64, cl_m1_i64):
        assert int(np.max(np.abs(mat))) < (1 << 52)
    sc2 = math.ldexp(1.0, -2 * SCALE_BITS)

    A = []
    for rep in range(N_REPS):
        for r in range(CELL_LEN):
            if rep == 0 and r == 0:
                A.append((c0_m0_i64.astype(np.float64) * sc2, c0_m1_i64.astype(np.float64) * sc2))
            elif rep == N_REPS - 1 and r == CELL_LEN - 1:
                A.append((cl_m0_i64.astype(np.float64) * sc2, cl_m1_i64.astype(np.float64) * sc2))
            else:
                A.append(cell[r])
    return A


def main():
    lower_str = "1/2"
    upper_str = "0.702"
    g_rat = Fraction(upper_str)

    self_test_higham_vs_exact()
    N, dimer_bonds, sq_bonds = verify_tiling_and_build_bonds(W_WIDTH, 2 * N_REPS)
    A = unpack_bulk_mps()
    assert len(A) == N

    (z_lo, z_hi), (ed_lo, ed_hi) = certify_mps_energy_intervals(A, dimer_bonds)
    (z2_lo, z2_hi), (es_lo, es_hi) = certify_mps_energy_intervals(A, sq_bonds)
    assert z_lo == z2_lo and z_hi == z2_hi

    e_num_hi = ed_hi + g_rat * es_hi
    e_num_lo = ed_lo + g_rat * es_lo
    e_site_hi = max(
        e_num_lo / (N * z_lo),
        e_num_lo / (N * z_hi),
        e_num_hi / (N * z_lo),
        e_num_hi / (N * z_hi),
    )
    e_site_lo = min(
        e_num_lo / (N * z_lo),
        e_num_lo / (N * z_hi),
        e_num_hi / (N * z_lo),
        e_num_hi / (N * z_hi),
    )

    if not (e_site_hi < Fraction(-3, 8)):
        raise RuntimeError(
            f"Certified energy upper bound {float(e_site_hi):.10f} is not < -3/8 at g={upper_str}"
        )

    print(
        f"Certified 6x100 (N={N}, {len(dimer_bonds)} dimers, {len(sq_bonds)} sq bonds) at g={upper_str}:\n"
        f"  e_0({upper_str}) <= {float(e_site_hi):.12f} < -0.375  (width {float(e_site_hi - e_site_lo):.2e})",
        file=sys.stderr,
    )
    print(json.dumps({"interval": [lower_str, upper_str]}))


if __name__ == "__main__":
    main()
