#!/usr/bin/env python3
"""
Certified rigorous upper bound on the thermodynamic ground-state energy per site e_0
of the spin-1/2 Heisenberg antiferromagnet on the triangular lattice:
  H_L = sum_<i,j> S_i . S_j   (S_i = sigma_i / 2, J = 1, 3*L^2 bonds).

Method:
  1. Elementary Anderson triangle lower bound: each triangle has 1 bond per direction
     and lambda_min(S_1.S_2 + S_2.S_3 + S_3.S_1) = -3/4 => e_0 >= -3/4.
  2. Certified variational upper bound via an exact periodic tiling of Z^2 by open
     6 x (3*150) = 6 x 450 strips (N = 2700 sites), each carrying an explicit
     real dyadic (int16 * 2^-11) repeated-bulk MPS (18-site, chi=48) dressed by
     a depth-1 layer of pairwise-disjoint exact rational orthogonal 2-qubit seam gates
     U_s = (I - K_s)(I + K_s)^(-1) in SO(4, Q) (s = c mod 3) acting on vertical
     inter-strip pairs ((c, 5)_m, (c, 0)_{m+1}).
  3. All 1-site and 2-site MPS observables are enclosed with rigorous Cauchy-Schwarz
     spectral-norm (left env) / dual trace-norm (right env) Higham GEMM error bounds
     and exact power-of-two rescaling; all seam-gate energies are evaluated via exact
     rational bilinear forms in Fraction arithmetic; all 12 vertical inter-cluster cut
     bonds are rigorously upper-bounded by the operator norm bound S_i . S_j <= +1/4.
"""
import base64
from fractions import Fraction
import json
import math
import zlib
import numpy as np

CHI = 48
W_WIDTH = 6
CELL_COLS = 3
CELL_LEN = W_WIDTH * CELL_COLS  # 18 sites
N_REPS = 150
L_LEN = CELL_COLS * N_REPS
N_SITES = W_WIDTH * L_LEN
SCALE_BITS = 11
CAYLEY_DENOM = 10000
CAYLEY_NUMS = [[-190, 265, -94, 864, -414, 205], [521, -578, 170, 33, 429, -506], [-309, 89, -76, -897, -239, 323]]

MPS_BLOB = """
c-lmr1)LUD`}eOiyGu7L-Q6iI(jhI~4GIV%pnxC^(x9YtgGdRYgmkB*lG5F|Y|Odd@0sO!|MFqkz4yN7oO8u5X3mUd-p^I5DJ7c>mBYGG|It^PM9ynciP5YwP|oThouwmmh7^&X<enCl?(&@1zSWE((n88eZn>rpG`*CNoH9#~YemT}>EyL0kW_M0L*;^Ydf!;v>z{f+
qB(vvuRT+ragxgzeWIt-lV3EE6qCUcCMh^dC5bPeX><8fQpzQb(98OW<HzVWohiBGXC17qWsH0*P4qXtt-C^VX_wGHy<+}Dn?=^>5k0Rp<dMGD`!Yb@YGeIZuW<adl0{x>HmS!tFK9klubXs;e8RY+86k_*l1QDZd$q3gma1}#HD;5Q`dBB29Fvf!Kctr5f-y(&dOGPV
A*>~iG?Ew0s*H};!%{*1BR<(=7r)!D&9sDk%F#<R>Mq?yJTpi+@#G)fp(*69E|Sr*T-%E3G09^}c*CRS`U$<%j5vb1)n_hY@}GVq3p6j$s-)K>jl{@bI!u0->M}!H+T@0L$-f$(+`ZBYl3zM#A=xP#Z3RuGlZjmqVw_HL>hE$#hKDYdUqg-)hiX!m7)KG4LHbr#=tSA3
d$hAyZ6Qy|M{ODF^5l;-9n55Xsn7IBNhnq1w3gG-CcnAu@6<82q^TkY?H7`mm?n}$%%Oz*7TH&G%NcFO81W^7$j=~q7x-;DDJkc)i9FGGZk`e<du$vNX8ICuPmU7%O0rkmX=_u!SiiNdu#L=Gsi&7TuEdc$!Pob;v&@T0?VZrOq2FsEb6Cdtq25+$Xin%+Ez2n9Gy}1k
PKKt+ZplYo#^<%|nnE+n6;`-et4T6)*hX4PGf6KyG>@vjpcYe+hb{EML0j6c^*os;pM@B?Z~yW$dhhH=zp-qmj=M=)G8dmUp3_Ox_8)Y@44ux`Inr8^NL&4bnkXnqC6VUWU3Q&xV&)l$wMbmqLS7r%xtiG?i^{DJ<&;RwZmBK*%5`a}d#IE+(usGU(&5@$GVy1f_K>Xd
z5bx{wF>hdOm&^q!_-1?nM-$FpsTDt*LOtq9jmt5ggIsj$!N=Y)#V0rN$fS(_vS*(2-BFDe8xK)$VAB@le8y&d|glIK$%D%9^f~7be(=C{pqt)b|f)P!|}&(j11&B5$pCfG4;LP_q={GUU$d5_A={9KaaeUTK2KO&fcP9i&Ezoi28Lf<Tm~Fk93uaV8T(oL7aDMMNMSB
V(#Ph8QJ+%{#HZJCuZe|<vx`VrBQxTU2UG)d^UH?kNyU~zWq<Xpzo_l9P?U_gAuEwogQSYetfor{2-n6OS;DO%(uFVXq46>#OkokNllI?^2)qJ86lMJ>me0wLtP^yw13!t@<O8g+%~5vWb!aZTysrpXkjWRy{rQJ92zvEiUw&(YWl2hW{fEPM0V>~DyTm3|3r330uV41
6u6=NsQHnmmf1iSC&>^q$)u3IQqvCbCxS0E?RP}z4>JI~TxdnE+gW6?xBMYV^rCj6GW*cQ6^Ya_-Kq2KR%v6p>QGSZs>WzSsv({{)&qJ|vuiuarnxj(*j8<=ACbd+a@V9W`&d_IIw=aw+o~U#d0_QF;8!X0QWi^l*{7fDLh`tq*M5~xw3zJFnnXVXwfUAlh@=kQF!nfV
=yPqWYrQoxkFmSx8LcE&WxbcrK4rBnv?*C#Wt+(7@+S!L#5MyN&S+{-b2zyk4I<v8a^~u6*+WiKGX~wOz4$H@RhgH_{b$R`1JG%;+zq?v|3jZVv=vMr=C(*0o0{5}aR-A?zsWFg)zwM{DFqHhGIk#r;|2e=koI~4)G}g-O^oIOz4B10A4y)YvKW~2L(CX?;8%`bq|0T7
9jJrsANE%&;;byDr}9&wXSF)rR}`d9B#wt_(S_Zq;7Ro5ZaO<2)sqY~^g!D3jFpUNC8SpGfNQD?wWAc)0^TW&jt=o_$~r%f>A>jO;g_kJm);pqEmiWqk%h7pye}prq&RENA`ih#4>W&6S3M=Wk<{ouVi+ne-x<i4n~USvlxCR@kT8F%4fUIuF&sNmM|jcTi_Z~9*_%4R
P9|H^^b@^DPT%SzYPg6Av#F)GdB!Xw=*MW{d5fqWfmNRCT^&y+zXuT<*LY+uk<Rdv8PAsY{;*Loq2?2_(zY~D=%@U|^EX{;7BkaP%<i$)GG$~WM|rCc;dIs4%=#@6x<fu6>2>%bp)@2PDW!n?CO*HfBu8PSRo-gbC8{g=+fPOG)um+cUw-G?jQl=Sx`1H$>Es;5ysxB#
8w<)Zj++FX;gRFyXoH8~iwC!d!6eT?$8l8pB=|l=ugDWWtGOOC0#se@H!`PSgsrH95VE~a=h7L+<ZIA$HJvRmOBdo>5~gy<{EpETy%K@Sh|eqcIQ}!%mlo`O1=gI`gxb^G)y6TMh+|uCq7>5wpqMq0wwIkMSN+G*Tw9nPGL-pUA`hvxrQD~MQZnxZ{0$`ohWbeqRDCv9
CgSjP2kU)8)o#>|dfS^ImCPaA#)f!pWg)1u);2Z8O#%ruBk7KA`qa*Xg@?-~O-|*NmTzPx^Y#PW^x=RP)KaW2@u}1_RPbALL2~(qSO3-mrjzC}b-dy_B6@;kM<sNXDmqWo!YvoIj!x7lDyOD|kj0%KOjcRKY(*SGd&DR;k-84|y`rLyvziD-ysM|RAlSU0O5LEpYd<Z|
m>D&@-7J4feQjXopvaQy_ojus^CQ85vqaFC`0~W0&<3D{n}0Ns@aV?ppldXE7E1Riu~K@vIBN?Fs;Cdhe;ia8t}X0*-D9`uX*0m@V6T8;cm0y4pM7eFk-PXN0(|?NTKUdwCeAik!&^-fe4iLqW#kAEvDE5A^if6l@FiUp!unq7Vmk*^HL?Lb_(%?bSjoLef3}?_E$kvz
cgjo#tqSQH-DYO$Id%WBBJd$0Gj*Cc1bn#5EAgp>`*2Y%`GbtVV5CD@fQ)bUA4q%~V(4+$u!2_iI@#X7haRXUhh>YuJLU;-2$PKH$sHm=hTk(vG&6k7oKu0HF;r1BuRmel_uzDw{}gDfB=Wb-Ewk-(|1`R;lr&^5&+Q9cCF#v;yF^o&?RJ>i1!rbA?`=mA$sIq0Imf6&
xfp8xKQb6YH>5->y&xBvWC^i5i-z6I8mu`9n!ZQZD0BEj*J@V{XRQfDrKfC^(l)&|q?a%GucSOE=#KxM<3(}wXg+m>Imd;`QqU9eiFY!_4x^T$L8YcB<q8rmbEFsuw;XjJSJuKfqhvNpXP{XK`V=#BLFFHG3NczrH9BkvV+;>;Fz{D85LfAgBy{j2qVpU~xkW9dmqKvQ
VNC<(9?{vRj|?IbL-dWU>ebY=_6B_M&M$7KfX}ty;7c-r4obtZBpAaJmx1_1B{j2s&3crTJXNQBtFxA@;C_@|(?n!qDmhxn`){E+n@UHU9j#cxwD+bF|9v_Jx06t}p%`C^!y>~w4aav}6I)B6c&(TKSrZ0p%g<Uq!M~IO^)Bld^t0kQW}t53nX~e-x01Suh`i*B{>R+z
z~KwX!ClnSE#7JQ<6`uVIj1A1&e_Ff44>+~0osNIX!I2BI7zn8qL=e)V$)rg$q75w6fy1XJHM~|ESGheDJ65g2)n`NCay=sH%)@rxad2T6~jnj<kO=UT(vs3NI+b(kQ+DVeIj;Um#R|)Pvr#BTSD&^_X|p>HuD>rIsRU)#=kS9f?a85qb`~R(RY38ViX6Se90<8S%V+M
EGd2cPP3DzmAJfLsG!s6_;)Cndg#N+`YF6q-%jv-zrD?)`Akt8jVsD&a+#S@3AJ(V!|_A-8^$O;-20B43UP|zcZZq3^Q>2xc_Ps7HMs~U8*QW&`R)x57Be06ClyrRb$^rn#$NZEYh0aW|FSjBT>b9D@m-D`ipAl3=a!xljkshe8?PrpW8Q(SlF>t<tof2I(vRu9I7F=!
>zFOSf&}Shrk90??$gYu)Tt(iHyIyL#Yn&;E<&Mv7fSa&Qxnvx>$p#;nxw=eA)U6HZpeTS+C!%m#My7*XvMXmNy)g|QLH1hgO=4Bc8lJ$Kbw{MT-Mv#0X~>u3_r+nk^mDNCcB<}1P6qGluz{me|)O*CSzTO$&cXdKE*G6$&46HYw3B@9yPN9lsJIm{R_Ss4{N&miH(rM
Ajk6#iQIQWCf=e+L#dmL)KH>;BT_Kya8SM!X!kGub(|Rf%e<Q~Y71ONMl;W}F(YgV`_Sw}dB@_v`x+foOf)%k$Bzttjtp2CPX|^%WCiz7Urwvu<=>NF(RCbAd701bmowY!sGbez;c)$q&RV1^=$P2tx_Kw$NKpYUBoW8PPA%parxT+XD>bWeZ1JAs-Xljf$oDHy>;Vkg
NN~3J?vD7%xTcz1ke4Q}9FjlmE&0Ft@q#Qkj0*`=uhVr2iJA|hg%Y)QtSScm@jh^~>3Ka2#B+V04h+A{x@)6?`h$ZrWH^eWrZghHcXey%bE2`<uEG)Rw@J~Vtx%3{Sj8}{t7T-T%wjH=!1}*~xSZG4%%_)TlFA(a9jY=dJ&}gk_?iXQI>1q1s&jSWM7ytcK&c#}Za3JT
QpP_T8gAy;6Y%(a(CTz_e`0%&Id-%UsZ}4>S%yBhpxZR+Ha*%TKUlhvBPIYbHtQfXRv+r%HKP?n0auo5Ha!(sj($%d@1ico#I@)38?UWX^IlJ|c8UENmsJhS8i(smA~kR+PtZMWi2507t2jM2Pcx%p=70^0&|TlL)+RDQuCm5X+6zR@DwQMyuYKxeFsWn4$&SzjvOt#F
Xn&QtC*Rn=;PS-MfST_UoRdm`{#c|*sHG*$Gy_qOLTS%NOMb@cmV$yGOKY8jMm}vDvicKLMFabtL`pv!<#m&+-WU*ni9O2K^YS`$w5hA#YCF3`8pyx)8BQ;~X{LYR#gfxsnZf^;U`-)uXwpkpuw`k$OSP!7r?#kxC%@}h&7<3;9KLUuU7+1!YRF!VLP-pieNx?K@ILWd
+rxfynPqF*LGqB9jA6~Cb%rgbf5}Q>R+;|lVb0^e<LYd*V>M|<T^-Y}z~DE5S1Th6K=hUHUSe~aN?#zQ&0U+pR?+7%?_`i^C|{7d%W(PUGCi~oIVfR0ZHg+5#E<0!6Z)Hiri1luT9D<IJ#N1S1HVKSyr&M)L;4Ukd6xCLGdrKj9s2;4SA)C_lbL=VuZed8EGVN{nL$tU
He@eO@~-_y`brLyMn5(i&1OFYPhL%4+V?gAD)T0td0H=02TQdg75gpTVx>AyoSo{kddjwjCr(%&CORP1%`&NP-Z6`Cub7F_{UP~H1{nRM9YOp>51MY?ul6LYaLH8lBBTTrnwUCzgA)%2OJcMZT|1a4M1T!(r5g(PBh+UE&b+djZyVS{)W<1v)IRp+%Yu-0HmAwX+FN;h
{73TIenr3U2F~j13$nXV>r?$A=k*yb@LO{5j-Dum_DX<fiwDwIk!&U-KIIkl*;O*@&o)%{nx{DMYLd(xB`Wo8s?b^BK?WTH{{O_0$AJ`aLLU3SNOB!)Dw#y6uXuFPDmh54z0*7RwYMmooUG_CbkY^NVzm_2V-jK0&`S@!*Zys3@1Kyi+SPk#+DR_mV+PT2O?Yn?{mN`M
5&q9INLMhAg>(otsPknESQtls)~zz1?A8Gt^GaU&?}B!hlyJ%|JmU9oSIU@EXsn#XyPi$wJvR^WFP**qni4fS)0?Xqv>>d|M^D?_=7yFx9_%(9hAtjB-gD@>WS~iPP$~ko_J(m&Q|HOhQkALr*;?9sDJ9G`Z<fCD?@0wOi@$()-Z3TRvaKO=wUvIQ2c?ruE9309)I%cq
g(_N09exk)meB!Jr;!eUr{8RUA<xaE4m$NWaIg&+6Jj3g6XtZo#<kD<)_xONCv))fW3;i3H9z7^*O`wr(so5v*4EYDbB?=Im!JsUndFnqr5lXif$>(OZxW!P^MHu`Im#(Iv60mE9_in*3s-thrdfP`OcUbK6QBIOZUl2CNjeiQHMOm2>m8O=<To$JUZmUX4OC-m6vv<9
^wV3==_edXVscwu-MRJ#l9=jPfcGs9GZfTQL}Q8>YFkMYRBjtOHOfxL@sE?cCaL^DM@_c*#A)X3>Rfdl*+azpQuhzZ{FT7TXGZT_gCDcVVmh&mG~~5a@LnYTTv6aZn&FaN&&OP$?`z5qKc%-&qs7`GlE)q<-VH;d(S30_N?dsQ7yN5I>hwObi7Pq5i)*k`4%|i!BKHa;
-od+fu%>HTOsm3#dr&SFK)E*l1#K=7UPtpS7?;JK@r&s~f2r*QZr>-$nTbggD!C|`>x5Dq1ae2|FqriU+?x;l-3=}cg9+18%`;fVG+1;5DzQ3Pvma-?o=V8Azr|eC#QLdCC-Kc&zlUGS3qb`sO>!g9L;HwC11jeLF?kK&{)X~tDkWg5Ld3Td{5VJofEPztQDs)TlAOD9
7%fdvJl$bd8COrr<d{bKqm)9W+;+m5m4~7q@8}RJCJ+7nmWsN^>vx0eB3b!Ve(JBZINfrd9!Wqp8#(vOyGH3W^yVY#xv^f5tuh+!ngD{$Mpt+CL#zafHk_F3AyRYT`9$dB_<`R@Bf06dd{k&|r#isXZ1|^_!8@L7M?Cg1R6_~gIi8giGmYWG`XK5sH0E}DHRhF;M0&=<
^~52<jd9ZXaICFlC!a1zmsLhbX9cnAfOmgVm6e%CA>NgV4k-;cUL^bO+{itYZEc-qGJt}Y!TK4tt~51mLC)wHcV_PmYAr6E^t}v1@q5(gQATvvigKfSoPPV6bwARX;yg`NIP4_xf2;juD7dj%HW543sj?1)FApPLA;wqrjy<W%)Oic12*a4&Jmy~=ygR1@LF>0V90cvo
IB+-bs*ZXnMEy3D!6>{R@R`eXFDog8XFi}?WHKt@Pa+itMiwK6`|JX1iT^8V{VDT(greC;cEXAGN^OQBTd(fyQ!O-dbKda^EwM!hQ42Zf#mhR2Tz?D)uGN3(oFC!uNz$Ks$^_F!f+kxfnJw!%M;Z?e?kb=F^KF4T+KZm+5nSnM5@fR@M@bgcXIhx^i8^M8<oGYa*|^|t
a#l0}<pGZ3)$%fWF;Md#JC=w!ZxKy=41MsAj)0jK62nuhHJ%hFD%YsT%+$l*^ww!QJ|!chrGwLgb=k;Pd^Am5e*ac;QES8ad{uJPK<bj~ON{1@?*4mD#NBy^%W!R7Dt{eE+o8vaN?PJ2<mCZ<_?8(oq63H1@rgLXTjDwh4VR6a?ZY87LNiSzt|!p7yXoid8tW{aAG%HD
xEUoP8ab)(H1yRTT|-t62d@4tvwy%W2A}}PFy}912<uCUI&o*A4N;%1r_e!*V4@kss5h7}H}FT1MAJFaH~5ArV9*~#Y6vxwovxk0(f&c9HUSMzGLJUYO-VS^IgdwpdFMSYqSkJL?OD<56PU>zvYi3eJEe64e;4}U{G{P)exlfvDryU-#Nkh8Dz`8!+>a_egZml-E^Qzd
&f9!SRYY;5pS2!YFAa}02KQ1h(-PW}*V0P%z<Ir44sVFdTmBAWPMu(^WAyVi9nN^Je+%-iobm}VaOZUoXej7Ynrhz3+@BEFy;^{ZO$;twCepdcNm?qqH~k$u|49D6qwcP9lp-7}zkE*hEh3(A$@3o|Pac&1ZFN<82bENi?`}{v@nswH{Yu-jx{j!;I;^jbbSF<U$k7q_
L;_bDi=qNXgcIL~{8Sb%dw|N^iznGk-`)+*Ph^n4<RTg@Gbr#te^#e89>SXY^fBwLEED0(7~7c&*<~Ma+{GH}?wq%a;QQ2kpBQhMnuynC9pOP<qKR9kVAPbTiOcSK4{?bPHbfGkd+OBxM`Sm7@cMLqla{E4fZsKP`D<{M?HN^AkWZu}67gk~ZUp^Z|8EMSkeX4S23JF`
(67_^{ucf{A=uFnT+9|+zq~^nKb8v2r2&~b4_`+H=Wk6AA2(7$(E24mKjRoHP<Uay*G23W9p}#bZDPLFK;&|)@;NA*o|<k?7nG2q)Mi?6+_Jg~eEo~O^afpH&pw0_mz2Ef&ON*H9GMxV9Q}z}z&*RThfohkcyDp??XGSoWbS#%f?@VGKsKM5N5fF#a3$GL7E3^*x<o1V
{E0h5=DIAIxU)0`V9VUZvy+VFd&e#NwRgZeok6ZU!TyM&#3>aK-%btW;W$s|uX5DKJ#y8Bd@pAm=TIB2{=MM5!&}xLPu%sM7<E@W-;m)b+{aZ`(~oTZ%HJdOQxdXQfHhSF$F7j2SAnWO0fzg!MN5G_pNNZLUX(_&pn5`sGguz~#tZg6JSXng-Tnvd0S4y5mGwXi^+SWY
YcV0L?Fq<qmM*?b?WSeTqlt4Km?t+im7kh;sQ<CLk$7}>{Md8E?%(&|;d9pEzB>a>U#7~h;|4pSNZW#6WzdgvgF3xMo>DN*Ay)LBek@893z3gY^kjA3)gN8942+ZyXAez))1k~IwYcjFZx|^)iZ_J(-GiwPQp?Zip=@AyK318C>MkY|;HyVOwjnY6fsyJlt0(k*R#b8X
b9??_{;^St?O}KBI(~4jEj5`N#?LnbXR;SR^&Rsp35vaA{aJ7vk@WdGMy<fO-&4bP@UBzIYGD~i4hu=#565<YBh{Vv4CA{*tUNg*JOQsOk!iyiJ?W%l_};iwT^3e!n^m}TvBjC^9=No+4512>6QS(X^k?)*7HVzphx3OL#K~nj_WF)HzZXf2o>RrI;IW&`X&CXSp`)pa
2aFgOcFw_jOM;eB#QdaA7k8%bKXN{dC|z_{h8eA3%!$xqXtN11sr*E^$V>Q}2}HUcNH|~5QdR%rAjgoIbm;sLj#h?GttMK3lWoVt;jH?Ey7PnCsnAEvtQ2*Tgiju2+@vJ;6K!F7>3>nFWV;=wX+p~Ki6qo$7xS}iuWk5qM+PwVB<kU`jv&hOP|O)k2`cxl)R)3K*w&Fa
CK**zm&n97$EdoIu$R-$d!&^=6t~dAG}nw#&B52<lF9sTJK9o2_OX0so9a5dm6?A@W;SVW@-&<p@X5xoK&!4tpR}PSf1*;qVqWQSIRbK}rlZd@PDR_z-n4(~b=zI1haU2p#yr(N;9+ZBrJKz}{M-s%h~9En+XhHaDXZ<|5V3!1D@rr{7{)G%13m#VXO*vHFnAPAc4tys
zoU|#l8f8k4jb1@Ks7dxDeSF^8Ki5qkIs^{(#zkBnmJ+P%2~5lCWAf&%_}hP2za@QaXx}Wooa3?yI|mNw5hqLOW<UO^R-d*Pc((OiCR5w%G*<ZYLMxub~fAfi22W3XnSclofK2a4mK7w@?0C4DY}c<O_Lom5!GA|)z$|uaoM~<p^v10665Go68Sawytq_T4(i&6r&>xp
liN>is)8c_+K!sgEHO>|jpnW0XU}O%B5^{pf!W`n)9>31_7f2GGWGqrX=1M0(tdq8FVl(PH`b!m7f26s7cK+Q9`no<aCw$2#ZN_m;(c|cAFjR35V_)Ivn9cSZ}d}B!Hm>@O|+i1b5J(9G`sfke{fEk<F=9lIMHly@gSLs{(6VITxllbXWrR(y!*L{2j3o{F4Ccs-f1&j
vPRzqC5~wp@1<>w`z<C}%-NV5=!$XX4vw*(=CK>7qal*m^w6VJQz*Ugp4=|iO*+QrF`cEKOrhd(()};}qgsVNyg)3MvaX)e$X+C#%ls43TZ!}#@TRsg`271i#D3v#mJyni8XE;7q$D%>q>8;t=H@VyGx8&^{(|%T9k&+^Pi})zN|6hzb6HzfcXiKeEiG{wtMvdraE(ki
J#G4sfs)J|HiPxJ%-03c?M*&YMbeo9@>FV@xsny#RhVebU`^}6rg3oCS5)UNj(9>hnXPsdy;z5unhQ_$B11W333xdiHl1Kogd8=+O>ZxOjAq@xnl)NWzeOR|VGb2I=4k!QOw+$@e^yXI#@ZL^^lcU}EhROYj6O>a?stKK!s*mI{`We`UenH0-8uV*9<_(1i$B*^!0G1m
O5mPD{7eQMl%f74FCpOA2ILtd$89&cgui<SgM~;NEk}F=@5mbA@XTn+E@01FT`6<uo_mtpytcbFKB^!!DmsF?e_~77Om2USU)OIFUBOhtcjdr0UuP}us_-h_`vhflL@klH$LzD9Gm;aDHAHn27+(zs9*&mXiPGJ`SXHI583%t=0TuIuHZvI`uPnA}%n&=;&Xccgs7!%@
?wF=J+}@LoGEKVKb!L<mZ?<)sp#qiT&hnm;1m+A#e;MZePnz3}@cA|Re5rj2Vl|hz#*<>En}mR&Nn{(&VnWD4jh2dfO`<^CSN?Q~^jE+>mzmE<Ib?Rj6sge&38gGLWq9Bhqi`2BrIgLAz8zv_>nJKH(tIqZtYhUua85rw(n`0p#rzzS(InB|{I6xNpF~!eQ}VSrBN@yl
>28jy@M(9AIum>t4>qfc{yZ4?$y72APA{VGZG7EizcQQ5zqTxnGmT6(>zPY6(?P$+QMY972mOj(Ro=H(^YgouQpDsp_3dc%cO%&v?5T*P5_8HL-O90x!lh16{-;Icfn7qKwJ{HEgne(Pl8bCO(-<vA2UIpKO&7^XWsNe4$x5V@wO`x&p!xUSZD|e4j>IcfRi{o8kvR*O
-LNas89q8Dd!W7ZQ4@_=$yS?O$J;CRp)R&HWrzKO%FB+9SZxb{w-e!*+w@NvG)6O-X?9z%gjE#R5Oc^kAWmvja3wrjVyO>`9HCpzvWiCHTwhjcEs?gRRM9-z-)t~HGgIgEM#E{p>rHtrr%a^XqnG3r7!#v^nLIMaEVD`Fntg7EF#Gu6dPJbvzQWV|19N7STIklxXwL{8
OQgz5Fa5<9AUo%%)G2z9NEMWJTAcC!vDLJLS#JxN`Bc&{*=_cilpzPCknMsGZ5r$uco<}~1*`ZQPnQHgSXzETCmrH9X@aZ38+94=xg2#;N4jV&X`lnmExTA&qbv^TetIQTMwtk5_AT5$NhaENx>ze~GV7Ggt3c~K05{{pX{lLJdyx4Q9GO*)Q8NcX%0?&!r<_XY4l_n`
m|f`E{IGfvkUO5+ZR%~)Y4#x9v%=)ogm$dyYr2@iUhK7f=Tj52>O4}D4y#DSrlWqobmuBq%YEkb0(^Rf%dQG1cGoD>!FaiEwxN|gdOf`?qJk&uBm2xOx2MVSKB-|kn72gGdDE9@wlwrz1^JiW8l#48?gHDiLN%YD8jiu}smRX({n3A?LuDxbumH$h4{jf-r(vy{HZMN5
HPPJ%Mi%!bns@Yk72~cb#tqJ1r3tReej*F?3-G!pa~~uP(dNTgK^fFRbK<ZXJy;VRTVJ2UrB!9WuCPN*F4o_HI;{_r6-L(_lpEH!pGiA&Hn=Vxqp|uk4V`rpH8V|S+26F2E(LwAb9{Fe;1D&ilTVLkMHi?o4~KP=E@+SAKPl@$^SqiI-0LJ?`RxL?e-jQ*rA{r!=jSWx
_G>)k6Lrz<1`Xbc*|%hd<B0TmSS|w{QQTw>t{!JYeXr062{+DreJj7&6|xRBUk7*Bh8U0388)3(hL0ss%r-a|nHyG1E{mwaTvXv+GV@EYe<2<oV;P!YE_K>b{?=|d&pjxWN8rSE6w*!f*Eg)Wo$j$Mw7Y&qY--3(f31zN5}e(O3#){4^!HjqKIh-eRCY8PMDW0cz#MlC
{BsoZcW`P(X1qg2qML5e^|$EcuB^F-8L#*8)v3|Jo%OMu#rl?mZ_fL=-4qFe>%5nOz2|PnZVT~<!!V9=0X2UC5AcE&%t2w**Y0%TeEjGzTwo$NdlgKy4pq2F&Z2fizqa%2BwXZ!z<)V+;(TvZ;2JXXnJZv?D@KFi-I-`9g3}qvI?sS#)np}@UIY!2j90Q!SD!Px6*#=o
(piQv=Sm!51-&}j{$uMHcYL?6B7);RRd-F?ogp~MD^2*se&$*jj2jVLCvmQJD6?rvF6X1B3c=d-<t$A7v3>{E=B69k!EFP{;8uL|D;p8)mWkah;PzF-4UnsY<iJ6{r6N<H_lLsPTY@X}Q_!y=95bhs=anL4c#byb$Wu_YtMIVp%uu-s&a4I54uIAw1wQz9t1-c6pX*Cv
{epEIXAN65X>cC3g8W5}oCCT_hnC0poL6`C_&uxpnyMNsy;155HN7;j#nm%IbRxd{FqN><nh)MCe$Z#3;?5Mmh1Wxf(_6-Dh#!v&UjGbA7v{J7=#!WD+|1Oe!>rym8*8jVR=%X(FQA3r&}AiHrS4{y9{%7@!-6wRk-^T5gyMEZKEfjmMiV!r%D<o+wo6lRIt1i7LzU%|
@znhtswcOEf>=pVCEJ5Nq%El3&-qPdP_Tmj6dXPF{8c!J;xoGx(iK(s0{vc=`P8J3ze9<pmOhL&m(fy?^@r5wEnLJF5Tg}-y#_V<#?I8#x*H8U)15)((@n`t?Cu=5^XDBH>h|b8BL0c#_415YN*0mji?)QgvyQ8^hqygyhltP?K0gI~s!OMSfv-=ZHNirUj>(C>Jt*l-
VKVny5TDq+GJbFsz;UkI%@Rl4m6G%H(-wMm1}du*NH>yrQ~`&M!_e)d7waAx-2GC<oR_clUwLou1#I^WZSKzf5BzX`FD5t#9fyD28Q_$BE-tDd1dM*8<6+>fbm9Qm=U*amPd}1#RMs)nejZf*Kh$GuFfLl%)!s0wCner5j~QmCNoym)xwp{Z%0#>Xsok!RWWkxxxXkk(
qG6=DM%$;bVRL5d_R}24M@<dx)98jS+a!O&w)=Ut7+v_>{;4U+d{R@{{AmAo=0SrPr4iT1?#f+xiOt3t5W66sLW>ZqqoDN=zW;;#eyw$g)?(iI8YdY=-)2F5gi1%fPd{&!8F;9iAC7K6?EDGC(WeOZn!59z*=0v?20JZmn^$`9^%kg+fIe@<Y8z5z@%eOS`lJf)eF6r~
*4_A$<G8+~V33D8h^<c-mB?UUmpfk>2@*xH3JaR<rz;=un;|ITXZjKKI7MdRP1}L6$JH_8d6Y&5xH?kzfvFeBdolXG8gnT?eZ}HiY<wJsYOs^uRcT@v?hQX3quS4FQz=f3X9n~CWM#v7?>c^)8EyYL{^<cnQV?hu{4oNoFRbS|;sK)hzxcZqxLs;5gMC)<sP@;eN<NrA
Z?HrA5(qqk6;vhnx8a=9QdKg7(pzwi7g%p^qWc%jzX4>Q$~qc|yW0AxPLGo#qza#}Y*&*tx3{#X9gJSB%(^q8sY1{x{m~)WL9$-dWK*!UCG3`0*240+!GG6<{ixxE==?Oi?(RwQz^O;%EurK!wb4SJeXbe3&Gxj$(f1*Hygo8V^5F;*k=5fwV5F2H11ET;Cz#dC_VnG^
y=?A`IoOe1MuGSR$j1qsStOPA58k4H8E^NInWX-vuz&1Tzlz?n9sDq9tiLd?op|S&bV@F%tJ|oe9pKYa^BU%SOg^KC)J1r^5S4#YM^MFC>Gq^_#yfR;V*i3|T)lijwuXlM7xKny6mkI!Y_D(3IFkZY`-%15)rP@m+>WfVRQyr>6>fTN3*#d@2IqV-k+pw_#vZDxkW_T{
4H2(8X!_dp<yE?2y*4p3<lCs<y$t#o1Uu|+kk|e?*ylAmw5pWTM&$W7oyNSXN;P897Ny)oevoW9ib_(Gh&zVd1d_A>^}}Q)+>;46e^vjGKdA5LDCW_+DrTcMFyt<%c+Mm<?k<+Q_@b6{{nvg|T=^3G$~at9GS*y{*#3()da8Mu?e99wR$z^XskM3P?%>!5M#YipdX}}h
v&*khl5gcBn=b4zM~Ww#b%Ay@i{z&NoB4{mo-Y}wz*;ha8vTRbtZ%3JYsgY{;y(+Vm`sJg(NgNpPduU;w$SBi&7W}4x9ZNypMa}d20Ngxz`(zQOIPKBZK#9n6|kp2aeZmqq6^P?*)*QHpszu-wYmnk8)6^Y?((1Q3F=(6<>fO;po^J(Uwl+29cDIbG=Gl5qnYT>NWF*C
nva5Ps++wg_AqE1hbTTo6$%KP&|f8Kbfrdl%i*_?b^%|nQ(OJf*3;p{IE-}+&A1*vFjDu~o6^a+`wAZ8q#f!sbJu5WBKcBR>vcLUTK1U}@X&gA>xgy!@)|jAXCK5&_cD>|WZoie9Q2qwzw@>D^yD4>R0rjbYDM&(+lBoI&V0iR7fF9@=4Ug%NdnV3x-C9-krXvKHQIES
cXHl#F^h>xNnF-^`BCoJ`*eE`c(c9q)O+A`PV~TDv_u37DgoZAKDuvoaIa=|R<#IpIS$rj5_gX2G1!J81FdeO^opty=Pr6nUidfYg&HvAJ3H0xF_%!wP4RKtSVJGLt$l0Ho56UL8brOD<g^)sJ(IWTqJ(^ArxwRoRF#i(VCYCQFyu00g=<Z38@1U+Cfj(d^PH42-%xGc
V9A#{6MvTzMqGu~_O%1Zb2Cu7R^Rf|4OZs93js%B_?m<oSrwDm)Y2t3BlY<{W|f~XWTb&hQO4<UG(XXE(`+dmX%;m2T{}W9!9@4qseFOfOHbcSX5{p6KuzjyHc0=8INcD3T9{0)jMG2;gJ4k|{Ra##qmAWn!MmAj+FQr!9(rsdJeAj`*Dw>MsdSy+z%OD;a;(?%>|ULX
yLU?A0thu!Cj{4y+}$+i!K;C&jZ6B2HbC`!Z1;F2OfzjSFYExXvYo5>bt+D7vsTh-DEFsm&$cqaD-Tm<m(R>0_%Pb<q?urrvGS9Q(=Sk}<&0CF_h6*VRQW!*H!<Aw1{KxVd#0(qUj8rg$R3ydF(2t(Mr(?e&Vstkh{i82`Q)iNrw8nPe~#wU;d;<~Y)%l3_QAcdH?@Go
?!QP4_P%HSGjtWKm)VpBtEy-%;y%PoF&WM1nCW)7c@3ksMk_bNeYB(kAIKBICuv*T!rN}UX)WS@!9?m2RzFJ1gSC5u>&A{7OT$X<@%HyL1*<qokCX<XkC`*xJ6-KJ^FB78o9<eS8Jv*?_C4;ZoQy$9ys?8&gHP;TYG#HVWP6#HYNd|3ZP$Ut3-AYumQ0Rn$|y-e{|fNF
<G?1OHlF-#g@{ZR&&z7A;MNz(a(QO=QZ3Q&{6`>BLTLdDt+Jc!FQyU|)Wdvc&e*lKw(D-#HEVFk^J}od>EcI3D;#Z_Mx0j~ON@tTLH%BLn6=W(<P_g#_fzUk`zL4?j-sn!@|hzzh(B<c_e>FKqUlXMGgf|8A5~qROzpMKKPDnJ?z&@n)Rn+^wZ-jY`V!RYNVj(c3mTgA
A+ya*o7=yJ?%Qe)p>KCH^WW*x(qu9RJw4t|;i$PxD@p0y(24fFeg@XXUUzhypAk=H15Bw3vyNtky{XjEy36(^4qw`pcD)?4-`Fr&3?sj>JGG`+Nc}ETcZcOb>iV`0haqR^_clAdo|hV3A@2T#_w@aHavK*fl%GoNfZ7=ctL-LcyX>d1>jay{JL!L_S<NZq`EN`H^lXG2
fU)A3U7%HNvkOf%O^=|STGFv&?RL}7q>>{a?hkqs>?gMBJeTtT*XhJt_@aY!-Y8h>AoB`0zIMeYz1PyFr=5rz*=kdw%m<<|y1|rPVf7eopmj|HeJUTBMLGqIV5ooR-JhfNZUpyqCqotgK?K}Rmg8uVTj;aBc#$(&f^l1hPLaN3H?b*WkJ8EYO$#)`Vwi6xTC_9Ro!k`A
Bc`J4lUrtWpgzL_C7Ua_Q~I#F`?$|C=grJ$F`PNqT~k*2(z=}~MWwGd0={X9`p+cR4)P-Xt}y<1SofUv^1fmHH&Gl5ZFkgF$q!dILxQ_g++P25RE|ZHB$W-pU108hi9+DvAbP$VIQX}{V5uv(d!Y2Bg57R~shZY2Fk2*p=iz4-;v}=;Tw?UA4_7ixaQ9sjsxvN~bCu6H
uh#)JoE3evjGwBYk3AS-m|s->VWqEe4`az&Wt{O5`u>Q!{|Fv+9F<s`nQpoh-acYS2FI4*EK0n9E!|#!cQ4QaYNwf`Wz^Cfw*>6p1Fv`k)p$C%2Xnc)tGfs6ujJ>B_Jpllnv+`FtRyDMC5vf{4|tANidFya-iT1D$nABC&oL8m#Dm1WiPj@x7pdj=Qjep5E3@#^jbX&x
Wa7Bygk@iYCG+(Ht}79r@XbVyI#+X}*q2F9<7V$7^g^A748tkhrPG{h*#+}fqzCeWRMlBSGaXD6`)eKM`6;aZD^4^%qukR%rn>2eFG~jhH?>wXdoyI9e6O2vf&aUI=Y4P&c}o5~3+|#{$xjRME~j-CD4QAX`(E$Z`FQF-rH?vW*jgt@eP%KhR7b~~SK5vYqywL-n)RUX
N;xkHnRDFW{Lg)G+3mo2Os7?*F5GqG9CX!7#&)Xaxqbt>F3}g@*(aLW_QgfJb6P`noisQ9!r6UMU_IfK2WY@r`i%{>1HBDFRXT_F9Mpe8?I$Itxp1k8PzP7Z;YEHwh^m{<h+Ax^3=?-f=$X1ZELX}2u%NR|tH0UF_=X9#j8=mI58Cb0Pu-q}1>(5axzjiB*E^h?doDu?
)XF0;X(RF8$-0VA>B;18je;i<nq_p|WfW{-IjqykQWG5TKGs>$jL<3GZ_?e~(BkGR6x=hr!AP)s!`<QcRNeh9QR?=xxt*Bt$#q72Q5<q|hmPzL_^M%yJ5;jL`70$mKBQkrW7EL6T|2$aR!}j6*T_qUitVWG9^t?2|Mosa1@~DBD$m`!2AWaD#pqqPAHOgo&4xqVHH}ZC
5t+zgN|D=kAo?j;ZjRF<5A*^(S68fj29_9Vt{vU{^@n?>yx{Koc;a>nhQn&^nG|jhlDiu%1kQI?KI71Lk8~29_PNeMo0I`(=1Xt=S@xPxm@`K1$~BWkzP5>_tkf`{+J}1V!@YNIcg|ydMQl>@-Lv3%2kst1cc*t*`2~lNkPb;eM>(whg1R0E&OVYssFY4Rk{T{)Dw(9F
S#ZzCGIidypm`VYVeH*OCit2h74(i=9S`<wq@=Fh)sYCa(^(k$BvpD7w~)*%XEi&dm%6o7l{ZpT7ubHLp#9O5WXv--<nh5SWBIUm$?a}=8tjV-K|8rSb;F3$^I%usNk$9D!-u2umceQhCBJcf+Xi>F1mtO@oneQi+6vV&O=jAna^K$4MK-0kM*sM5e#Y%FjSS9(CJ;CO
xMU?Czd6M`uQTh1IJd{-xh1|ogxq{1by525m{kOfu@W7BM7qP-gS09tp(JX!IW9LY4k>nj-T&@@bZq9%GdaI>H}Gce{yUGK_JGy(v<$s>UB4s`zo1<TaJ*W2Q`SnDDG2&K*L0>oK7NFLC3o!%JxGWA-@RW}W6vWxZ=P7({hLk&MbX0_;h<8|so7)_KedwW)M#Zoc_KOP
z<S*iN6yOkQqLU38)cM{%&m`^B2B63*!$N^pi{iyJi7B^uY!AApU@HLJ$1X0FQV8kp#N{8n@2G6$6)mVT_Szxm~ZeaUu%5Eyb8i6)<w7tr`+P8w<S<0CfN5Q5+}%aWbkyG{3ym79NY0zDY_vw-L#C6ZlO)LX<D%Fdaw)g3LH=yXPTBHIrXs@zT8C=4>ML9jXi%Adu*3y
ckg4$V4RTPsRxNsMCrhX6u~u>S73TPBJ`AwIIRs?=?l$5ANOX2@4%1T;7JcS`!I3Jf|s8uNn%QcxvEa;w?}tnG!@MqnS!VO-PSXynD-YPqZi%Z13b8;`%x-+=-fMW!%J;VoNwVwoRYc7F>-_G>FFDHFQVIbS%iLn<*$^2dPttyYI@X`kG>mIU6a|5WVab^PoocuXnqq4
-elA*MC%PJosF~K%_wz2=rqh^3_Lv>9~Fs$N)5`Em%Z*>ow)O?C*?Q&D(0BIqO)Q$OLrY$n}y5@Nu!<d(KF%l+WIkGXcoS$u(`)7p4sJSxc>ULjs&wG<5=Ap{`tW*{ia}iHX=8VD%(XBol^JQnv8J3`Iz%DTY^21L;Uw%@0fU|iu{N>Of6~A2|wChXrKGw&=8H3_jJNG
W?dcB9}iFbir$W(UVc}1MWT-ul~L5CCk|=$qyBorm|0C`RK-5i!+vX;nz43k^copqciOUg)x?-grihsblN5rH_RCJ&+4j(DQr&FF;pT#8x1qOl%6nT8MvsTGOfJ*u&*WwW^;LyBip#4{HI3KEZugVQdi4EauP2_gl3irQ`%ad6OQeFStB1W>#_eN|0T)W6-XDOW5p?if
ZHC4Ol|!1vWWYOCga?Y?b@x!q?}_t5nHOB`NbUXVPo$5+%zbiwMC-*gz_)yF_QL3+WWU*I^O;b5RSqu_ho98mCps;u(_0$PjK)Rn4estsK{n=)jd2=k>Wb@@)zVycX=OBBe#xejZ5KN96uNdKEb}?<N=??%%OUS$qLJSZ_wU+*x(NKDPSIW2ZGBtJ-V<Z?$tvw_uSy#4
vDVib=*W_CTHK!Pc{Z>97CdET3a)D>^}NQk)l&K^KJU3*MFq9CrJ^@7mx!2UR?G?8hg$swR+y_Fq49G|XOlwu*%5e{U25%cBJ##w)lG5;bjl^C?GtkmH(3A$b0#=PQ9+xU$2ta$*a3&qOE0k!cW*{BR=>{-4w)ZP2q*fFO=jkz{oP&1J<zz9a2GA4uel=b873WMr{tv5
{sND3$|vSu`^HwGGdfedG4NYb<My}Cpz21VZPJ)Hrkniezx7AKG`Dq?CNdxC=aS3pH(k6GxSW*usyo!sM4Lx`L|?SFFXR?3&pjFCHgo%q)yDUx+YF{3XfV`Pvzeuc&14^t-xbtiU2|Ix*>c|2nA9@ddu1C_H|4>O-(idbwzCYNeha(n#Bf?&X<%m3yYbN+N5DLHF6Ss3
=b?I<)z0^Sg;Cd-{5o9E*u{KqAKX<91Q==;ps%bs$4E25zn!u_rnk9k=Md-8`n^{}#(_a4wTtG5BO~lhW`C0WB!Da2p25YogN>5GAlN(|Wjkm;9Z!|Nko3gpCs1b{(c5Vj>rbAMOm>vFMKYPaTHGIlW8B7CPRSY^<T22%q=xd|tk&W4Qh0E-ror(Kp)RfmyXW7-5F@oJ
_4bP-FpFgd_+B4Ad1QykN<YLK<_|C_OeXrZQb+<bNe|ew)HIG?;-kI7(5p#h628-^k~_qvIqs?`h+33herMa$U)yw_J?pQKDrDvm{g+wpNmUbW_L_A5JK`B*tH@_&kA3DFud~VP#gi=(ZNGy@vr9t!%Pl%Jjyly=m%0mwhic1UHD<kjEziJ{(fWz5vL$7L`NBry$KTm>
bjwV8RHE#E`Y$MS-Y)Zh)a-KEHnwR^5A&0mB~MUxC;hS}mDfRz+l<!flBBRsG*uZc?ZurhHjI!#{${qB^@=HL+n^!Ba48o+<dK?-UYw}mwxhYHtGr?%Q$fN(Xy<df*QACC4p5`NXmV2@lxRzB+(AD*M*kK=*=CVBFm-jwL+*c)3DS?sdapJ8aMbcA`UhTO7zmu7YA+<|
%xo(6JNu&@XN&u#LE;@+)zr3=wU(J^+vyg&6sPSN);&2Pgqi0D%U|NFo}eG!f<FJD?YC-sBG}bGBEL}z`|xlb<q1wcpLwLm%mA|)^zUK%Sf!KFgoNvHiKn<%Q$&uLqWE;TKga3*@L>08NqF>coZMwr)Q7LjWvbND7Ph4=EZgLS9d3Gp7q?KPH+3LuZh-3l!Pe11_6Uyg
7c)$+66=9zqn-9PE~cdC?iG(qWZbjtvN7Hlc)2feV(X+a{2I^fkhxUOd`W?3S!^%DvoBDBZHVEZ;K_KyVEuF`pd4nLc=YdiJ!G2FUy=HQRHVydy<=kX8zyIP^eeR%9C#a!Z3@@?tx3S`WU`Jp6+~f;Cby6DAKffB180@Zqy_QX(?fZs3s`#qK2B#dfDi?lb6uSn?4NnV
vEzfq=Q&bBUUzqeWMahj%#GX-`J7;X8d>hIK?|;+Za+m=mB5Wo(J5vV*wIG^X*u(QWHxocx<~%MeiPf>%jWG-r#IbQ1!<_xd?>z8WU|a;j?>|zgi;!1c^$raLmgz1E6nkP-Ds1W)>2mU+8=SJIphL)i;xTWy=Wb#*Ud!gy{P$4`}pIjaOc_GU7D%TOm5%3+jo4As6=Qd
?JGa(Byj%?qm@OIrDh(viO5*IKRy8M{GKe=VEm4zEB*SXrZC~?zV=dEe<4!oy-vmi&&IKQGD&c5Nl+HWC6B3uzL^a6)Pr{xpvOJQU>?c+;5mrf)ZJa~o)vUi+fYmH8Fb-r>`v(f-~T|aLuIF#07I>|5}aR3fTFPED>d;C1%pOWK^3J6_&HPy20J)^Kw<VnC#%$?zB21R
*<`oKB6-CpmNVwx)Y)i`)C6}>LQ3g1G(~YaZJgeC$xOn7bL#FK!3p$oX);@Z9FBr_QU=lgod~7F5#2)5rJ`nDgOGoc)ibO+hm;FGZ^_ul#O6F1-$?CzDr-Ktqp0BANep@*BYf!YQ|iR42kEVU(Y0T~JoWGoRjJ*rIvD3M6HJ_`1My(xVA}gS7WU1?d#1yPz4fYf&rfKl
pXz$!JeNDNyT9%liYQs2#q$vHy{L?-yyqJ-HjxgQrOVL7A^4vZtfe0abe}3NgZ^;$iuKTGAj>-4$U3Ua7_`tn*dj8h&p5$zD%_K>+?lq!Fw1l1vKK!RkBS{Cx#_ci;fH3L1YYV#=N2?6y(`v7TV9o0_|OAz(?a_z`mrwxtRAzQMr3E%X%hQ%3U{YPIuvU-2<)Eo^nj|o
4I0e?0WuK(H*k43^4C$n3C<LZLFH7{rLvkhG$6*~$XgyfUK^^Qh^dT2eFhfg7k6bZLSF>W0?i~jg0nSoSziwNbpY-*oYie0y00}Hq)aA#Wi~vNneIw1KcbY>4pztPKg*}!|Hj}Rin~;M5zul9SsNAHe-sg156?;@{b0|b^N-ox^+59RF{s^$c&^ncaC2Q500wLbu7}UY
neNgFFwr)Sa0!>PoFlgc6J0gL2MubWLSy}1NU%32nwhzMIv=_7oVdl~aGK#5L+~Um&;{dzyS<j7?l$NwIi`KJ9!mWyP~#Pjx0|fj@AQf-Z59x@M0!J(|Nr|#eX`)r?>!B64*Y`_I~qL4M}q6eZ9zh}i{hRRMz@XzJyOdmI&~YK;yv$JOLzG2T{md~d$*Q$n%6{XVbcV}
ihVwq4X%EL;T_{p|LGVbzqq@NPT@V%QiZK$GiX^4eNY4b_*sg`39TtV<3Tq|G)|>7RTp93P{Gl9g|)Y)5_;iDUVM1IiWfXj$n7$6=b7@N7~jKQ)nSBWpjBO|12X0y;&V|dM{F;7YyZ-VpvI4&rn_S(QnqUyZLhDSyUAkQe&OzN4^*vaW1kP>2j|Az6Cx86`%J<42S3>P
>pHpv5g33D8bA)tqX~b2fA3kxM<_Y?p)+`%S=_TWcj!ZV9fa6MJ@p|=^*`*7iqcq@ZG-#9(lE38T8WOhs%}5Zb|U>AjopVo?q2L)QLdd?=TV~gJryy54n2*!ODq-58-0$i_*sjZDY}I&k`HGH!U7zP7px`;S-6L8%F1uHva*U`LSBy97sZzXPw<4-S2Ken(h%o<PJ0u(
Msg8nSpuxAr8(^{>h>xoM5npfgap{^u5cy@&XeT@(<_52ZpVbXxBNcycf0t-ObYH_{s~v$u8WogEk{uMn_#SF%x48?)F@!6&sg&?sT`a;k3BzZgQv@Q!LBqD-1(7^s&@CuJw+EUV1zW}VLS7?N9E+Af@<gpGT(;&T2H5!Ll^$ZY<8&AxzBV4{Wu54iLD<SoY{yy*ZPPV
xHAeTf-3__P)8}?;8ke8i;VG%x~c(!?AC7NH%wZBiQ%#gkAIpvS{OW^>7iZV?f^j-4E=EaCq!cJopNd`I=Ii*-G`P621?J0va_C|baj8J!<xo%j7YTNFuJic3^awcJV0xl1ABJCO=rmYH2GAn*lT)HV|VAc+KD6X$;R$J-WVz~6f_DGcSSOW2#=?e+)mACY9fQUXMQ9h
a#uk4MRdqSBEC*b!2zv7hFUUSUP=S$A^UM9|9ieu>|LU<HDuwu`|dfG!Tptan12@VuOvv99yPKNUVP6x5-^Wzp!GSB@;mTkHq|~^J_+_!ra_A}HiPi=6C(5Yy>*&Q@T!@4W)aA66SUn&W^bZo-JZWetY$mMTg2?IXc_r}s!2{RJ#qK*Jt8lk(KG*X#P^`~jo=w#31R5G
;LB-kVQQL9(HBDcn@ipX=6(&g^$HBBs~4oLb=QcJORwP0?tU^vTcQsZ+V!B}F|vLSebf(C^upci4|WzoPt-&cyXR{POkImAf31c6E;f#Ijai`w{VLur|7J{LZ#&AT3_hiXq%w*4?u|BtwWfe{#qsEUz=5ow_74)yI&at$D2<lE6DZQL%9;GOD{3q|Y;>9Rca<zLouki?
jYhKB?Dc=}9@)WC-8|$o!{vmmFaxzS{h0~B{~A>@3>~wJp1!LSK-9!w#u!F<t&>5h0@9Q!IS3lHMu%_Ft6GB9pYq<sbeEE$sWgOWZ;)1IhJ0!s%Q4#&#a&k_;0mXaue!uP8M-6fWHZ^c4!UYBt|g65HT(6A9RhPNL6a3kpC5+t-ShKS1W$!Y$c(I))IS~_j^E!d$<Yk+
OjlC@o^FmtILF^G$!+6+&gbxrBlzTg;`E6rt$#7zKq{`Ueul34U1IDXvVmIq7*3zh3g3fq{i(9?k}0G~%tOsXZ#6exXbX+&Rfkg(GPAev^d#M`dvq1Ob4u>vGwy=17vZc38RR9i`DBlzH81q0-DU2hug{@buds#%RP}h<M<%0J(!=sM{Cc*l>7YMqpXfneE;@EUaZYSr
(?7XE*>f_ABh@tSxf{vwK~3!Ul1h)8!P1v`<|fB|K!I*x%UT(W7feh=-qH-_EJ&3Yewc$|NG(4|oj5J|DX)yz{9xvPx);^(jjaR%e{9x@duHBOXt>8Hh{bS6PuXhM5s6<l0lK^%RhmC|B4%|QXd<w<D^;6ThU+MN(KfoOwVWjHGxcMCfSI8`_>aYa(YyS#vVod74~xB)
ZaBz#wx!7}D>&wM9d44rJhNmf=(NUGkbSZp<n3S{z_RXM=odDnsUw9@b#Ks(r_mBKB~D0Edaa&!-xReU$!PnlIS8N3vz4fzJzz^8+bOsvxDQmDimvF(T)V)a?ymC8wjbCuo^DPP+<~zY%s#41%ud@urt4_wX<zzPO)}fme_#ukXu4|!D)*%M*>7Yn>pTCpxhq9bowM-=
-+@+b?I4&aEB>~L*=i@ktU06_$l;zq_BRMKRoao4P=~a7+V@N{9c#MUR#L=HruriBSGP<elL4MuWgL?Gc8+F3f%s;$?zVmPn0w-^9fZpdMLQ%j*X(?WFqPq>0(9I3*gOtw8ls`v3eUU1UER@=_G_(d3UZ8p{h6rAefC@2*YA23H{1!e(%SBmCw8bA2^LKNS>vL+SKF47
*hHZo{?@5pQyUW8i7oKKaA^PwHR0!7TF{;h?q2%Sk7HVTKbdMc>d`2iZFU(EKPV@O?g`lHA>Qt(EytQyYBBpYbx_#eK*y9d&m_$3F!hWE&pRwlH|*81f!?{vnj-8d>S<|Ad_SRAL%ty6zuPahxG9Xs-;DA*VJoqc+;GhZs&xhP>W_LWtw+G89`-)CcL*#zY5m}?{k!P6
xQr12jvZEaUABmsX3yI!vczAZ;-#>6>>7D#*Ju|i>|330UfM#^$aFEQP+Q-#^2TPjxdsdW2TByDHjmgO!9DpU0<O9pT$|b-JemJjBKw#=O)p<dLGPvgJR~K(Q&3vjH{Pex+<Z(&{wd9*Dh%^f(`tyF3yUVuY8*8^y;F`qcR=%>sKsocZZs=SCvK<dnc$gyGhmXrkn%47
x#kM)$ILD1Vt#Y?m4L!)G|Z#{%Z9;WP6hQbjikMKDwWMfyB<7iMP7TEC3=U|c9qfSIJd7oCo8##av6!&X@?rC?C#S=i3|zueOW=h-Ha|LuS_O$RQH=2<_G%Yk^E}hGh;GHSG!%7=ogyCo9|EHNK3%=CHASFvd`^!etr;K=Sl%Hmw~fq5U1Gx!@wGte4HFZqg?mn*sskh
Q`a5_i%O!HkIFheQw-ENqyr4t<(+^{N1$5vX*pi|PqUcp#_c(F*QS!9MZ!@y$w28U+Ky^n1{QDB=DJ7RT@Wc`lPt6;rKMeEpUC%QxDfo4%1h=IXC5c0&2+ZEc}X9SgvDyn?fJ~#+TFhR@Koch!Fh%BIHo^2UMDSzcRYhCtVxZI3!a*IOD5?gnWyD(r=6&;HS)9BiBGC3
>zv0lk8CFDwH3VmJDmB{Hg&s%Y-YyR;0dPj1BH<Tb>f~-yMcOL4&wg?&X$wb=1lN(tv_XWbd7+ud(eqj>_EM5_nW_TE)~=tm!AcGDGD1#+N@>_s8&;3*#c^VXI8kUkSTGvNk?u%m0i#>;A|1;D&4`rJ#gBej2w+pTY@9)XWrR4c5zHui80mj{W;B5yVKqOX`|67uQZF^
u~$%feW_UYTvT_DmV091UUGIDCd)5ww^1!|&v2a&k1W=OjHFuI?a4Er$!5Dxd&ou`VsDsYXy2RKSf|)|wiQQ=qHpSIh*^rG%wca4fA{oi55=8|`f&<6jQCc;@2=Hi(vxnkjmk@*w@{)D$x{gEU0K@0KkGH6Nr@iw>Ar57!aT8=^>=T(_q(}I-(FX@w=P?7caXcYC10R4
Q@~uCLAJ8Q><A3f377sFm3&!;OGo)!KGTh+uVmFdwwU?auSHE%;a&I?HF$vXffL?G{fB8`Z-8xWP6oT>lLVU9Ww;_;(4Q_i#vIeaN&^{xw7PRnV_>e2;QIaa-hTDLrUH7x-te=St+GRov!Y^hL)3TAK3^cu>{ENt7STo41W)&H*ONo3#P^`C+t+>G)iIblhLu0puca)W
`xxr;65TZeWsnH8?<FlwRaB<C#`Y;W*rQ)+X`7Vw#zzyKHZi)}ybbmjB?|5vad)W{;-@O;$MxXVU_rGJpLO~(F&l!PpMsWa!T8mKXBxP3H;GIKR#ii?*=$nSM%y3!$+A{D;`7$wqEZFV!1g2}xSpR}T&@!^)=qWLF?Y|1d5E%a6YOw(k6vrUJJzAYJ4zxm)pV9G?FK!C
=AUEoN>$Tcukcz&YPglQWrnRawb`Jt`|BjQlI)J{?!k!Wl_F9B6|o7;Gyz@w6R5WrWSv6v2cwH#YB#$Dot^^K-pt*v#|nQklcgGH@~z446@V{FN@-nS-2CHkTz3vJGp_eia5d*TaV{t2S&4JPPjod%{)Nn7%{%okqW^+gc}K_2M>`(IYrk^O-xPN@R0qj}lWHU1q6@nb
4>y0ukrC>iLYYMhGEQ+~^#CMD%}no+iSt^496q8?3V`LmXl?xEEYN9$`P59)|Ky!LW0QJ&Y(eVpH(iWID9JlMN3T!S|J}V4!A##Vd-v3xMP&Uk7<&x9OoehB4EL}yB2n8t8OZJ5p|ZZ$EnsdBaZf1eqNPlK`3!}0RtL!w>MX>rcDVfE`9&spcC~YNY3Y@s!T&=eA+GKQ
b$OB;=N9+;h|R${%^{#gbuj!GKYz=+f1+32lM`xt-^mW|bG%g<i8Mn%#MW@;|DG?c!SlVt=!0Y^6sKfDsjHW)At8NGjUMi;BS7swGLI_0jbcwPMTzvUGKpE=CVE3`RZ!%6GtIQai!3Ln+2v~B-)*p0DpBwpu1IxHp%>Qn2)1|6%YGD`UpPs2+>W5<R8kUIr8#A5aGzB*
vVIqonyk<47hr#c`HD;rzz2>bULAw;p6>icWbm9J*U2XMzW^NJ*ipgrcK@O#mB0DO?p8AB&Zka>1)H+s&e|4SuA*tE>0eBFRy5n*WKL(L3-~!js+s?t7x058<;MB2&*B|(Pb9~w_`>911U)*0vA6M=t2&pCIH6;h>;GfwOu&7rzBj)1_qyhJo~I0j%9KQz5*kPdl@f|V
GA1EHghFJFWFC_-WXv2<37N?}WS;Lmd;LFaU;Uo{(<9ft-+RtJYp?aL_uXgjwT^=v*Ra|b`l>|k3v4*nWfeQ8U67esFW>n-|Fgf<KDU+Dv|+slZHw;zlkaCmf82p@Z|CPd@vryDfV;?+GhoE+xx>Fa(Rh?)X0*XMJ?T-F`ew8Q4_$^5P8I4qMPU^&W7s7X7gm65m23-E
DT1FK=fB6nh4o~S1Ns;~xkj6ZUFN@#=YJu)*Chiz3Gc~5ybJ)pE`S*m@S~D&!vFSv-VYULt`e)35l#|awuj~l*)NUE)HZN~jACm$E8rJaf3%cz3KcK%qK2+%HvY`jP1yE%I7_YYh9ep1*g%tNd&k1w%rs$N%N5Y=l-kaj6k^rG?~|)8@x4dLk)Q$$_&dDjELb{8jnjLb
6KWUT)G?A>8~erjv8IJrUx6oO{9oN17p|W{tTvHV(6Li^H}RqD;6V0}<*W-$E>y@~?9#w&t<A{UUC2UL!w&H2%(^3AjD(@Ba-*>5Wq6*1RT+J-PMjF7DB;Y2)nLgO&Zn9F{udw2E-RVeK|E_AvRpczrXs4~zS_RwNyNF;7$^^#lp+V*l@CyL`Q*R)*wKSZ*=fSgz!dml
?odVC-Z$T4URN-eN4b9yuwfiumk2cq`jIa-g66qEreUB&aeglwS3l+xWQ%K$R_%KCs=fy16$GP>`P}g5yBbrgLN*UywQfy6lUd#-bKm4X6(lcn(+x|MXHHTJ8VEk}7S>5EYq77@T)Imfq+#ZYh1#DxbcBC4zHw}rEGOGM6wL&?SLs1%;_s0Ge_`f-zy@EqsbLrYYJ6%T
T<1xxz;{c6s0H*xvh5wbrwvHkPfqw><yCl19UV&k9H4*e&BP*6kGQtUl1Vu?(T~suXvab@f}!#;*7!`O<4dpUIxVU9eOt29P0;2FR!hztyn_-RAY);9$;4{YCu)1EcuMRP=E*y#ttiL&^s)N)OT@L-R9tz4Jm)@ur>&M*aO(c(fqGo2vh0(8r3(xqIT_|**vczpm~LwC
z7E1#vWvZI%P;Ft5Fc@6>ud4`3i3m)QB!6o&Wnai`uGWO#(#*$kwpJ6e~D)sLjJuA!rhiBa>!=_Hz)hLQc83CFTtHgAjMr@j@cVablWN*K2Lszt-(?5=qlYz+$@*!Sg%iPNW#FVj<a2=@5`gEF_vC~zfF}9x=0&4&zydWvbly%+~C*wPqhVFc87cuRr5{YVO!vw%}}m=
!M{G5i&+|vEo*bHnsP>ZNPO(GSh@RcV1J)TVK<s6X@(lP1Xqi}++x~Emy4alJBL@iEXT-aBZ%1@sPXjfc{z%Pd<d^T$aoqP*B|ijfBhnS{*=x~J=w{K0<sGgTY#@Wb!p<4OU~G7aP4_~v^M_@)SR)^AVW4?Ax}9wpI8&y?9_ddPmgoWxmty%xUb*h8`XHOH~GFuPE^NB
_-<Zu!d%Jks>QD9LA5hex!t~m3dDFVSDCxsb7fp(XZ<{Ogzi?eWW9eIXq+Yo<abocCaXVzQaI_0lfTw#j<AC?r?V<^wt9UHOqmUz>OdA;rAy)C8RLG5oyB&sa8jaPOtrR7b@5VGt7$s){~|w=C@GDH@6d+e@doZT2ZTuLuKIqu2}QNaS9ICoN9b*Ew;k4bl$psW4ap!!
^jbm=IP?#2<OVXr=g<-^7alRk5A;X1nENVLnYe9>ibxM4q;aQY6w$Rwtw&jz&<Ur%`x3Qp%%l*U{31%Nvh)GV7bn=s(Z(p8y%HCVlmf9`?w#m_+K#h&(wi83!5!qO%3*~!$XhkZ`L%3ksw+;$N*PYH@6^IN%~qsQ>ej2~aM)pbPiN>GegT<NWO0<>Q@P$`&`q)GE?L~8
sKtA5k{9_iQ>ucvSMi@2`W^A}2RR{fDai6Q;it3Q80K%2txvjRuDY}R0y#omfaE+&KYs%J`BqlDHh!%iL~Im?ucma}WS=i9b^UO7%2}d&p%#eQnZ$WIT2s1ok_$WS(7Lt?8awFcMc?ZrdC#v7RdbGD{VQ;sQ}D6<eAQdJxEp@E)c0w9*7&ygWigl4S#OHZVIOUnl~evS
YNdfz3l$R^Gs0G=q7V5=e#uDWjI<s0sKn{kSwgIu+XdL>VVLlFBKZtHzg(BPc6v3|Gs-I$lAT~qd&0#E`7+@w_*_1{J?!xQ4W*F_4{7D6+nNb8H(Otk*`aRX9`JByc*By3xTpYTXM_hFgK_+(f5+;=2407&c7S&ElrLnA`#ZWxHqY!XswX#GheLFgf^hAR80RW?5nD8o
W>~a3is>Dxtm$JTiST5hPf!l>)F~ZKo+=`p)%!EPoFqzPe?y;+I=JRK2mM+Z&NU)dl+jKHBTn+OF0xUopoOx!0@Bv^BA$==(URNk!P9N$<OTn)iwjyh3ai{V$kA4_D~H<$3)$qxxzaA19{2HygZ;*+ETc|{Ht1Si>AMh-hqSL|a--#jSk?7knd_QFz{hSSTxhC(<G&|6
R>YHUgp==A1Lwyx$&lk^9vF9BMl&DV-AUc(`b86Bvxv|ah>Y9X$=jLID*7F0+fd&|DSoUQqfKa~4EV@5WYlIvdt2~7nb_Kf?HI_;Jd}jtbi@CC2wC7f{Hde9PIM;v;;5b1{8Cs=E9{7}aL?hhXLY#$-dBi?^v|G_w&-P9sMY*0?x>Woeb9Q@efMDhd1l!8ZE{IY*uh95
dO49)5p<}J0?C5?XC^j?%Oyw1tDkE=bYnbNmX&$jLj=zTySuxeh_;e$lqPeFi8_1#RYy{xkFB2Ky>NQL>Lys9pX2(aJT6OM3G?-Ba#MbCUq9c_H;f(go05GS;az@>)i1)I?`Ss^X=Z8c_JK10z&RH)FOB5{8LYS)PE6Rzi}+C8;9o3rOs5fv1@NmC%(c}EO-|M=j0fNL
JA6l-tUroX4?gA3qxlZ%Vdi`)xwxDAJ#he<?6)W_?B)V`@}7K*Js09RxdZFWj%{8dcfXGAEgU*8E(6gYLD}_^7s)SQ@VQU$_l4S->pe<Tb(CBFvY$;nRDu(X_9y)pu~RzOH`PntM`Pq*Y!gvp>pz)b`PSXBJf4<Q{)V|)Wm!APP+P`HEABK7FZ)xrf;{yiJBMB^HjT_Z
!A*k0&5}5`4J)LDZ&q^o{d(V1X25MXOI19?>P~uiYRbSA6N!xJJXK1r*@S5Je4;TK{zaK7--xY5twlS)G_lffb*`qo3|jo8`E>@^@jaez?6+j}I@$PhB5$cTWok9ZPJ*AdH^l0fo#F3o@P(pcXqOF}6ekv502>DB7GIbdsjWZyuXLcF8r1?Bml7FSWR+}pm;G@!4NdzI
GcZ{{N5Lo6jlGW#UFQzx`1?_w#MoYPuK6X{Is=a!!R%Lp^No|oT?E%T=EuRLlaYN!x%EDU-f;UhBP{h*xfuQI-$G%`mD&DN=@xeWCkqustUjOZneRxxEDZ;H8vSKmV77tTAIN$w6|_PYpC7bM?#JjrZLeE24aj=Nmvsx>QU9*~5Ndk2lv1(5u-TaG_enedU8v=0ot2V<
WPgSl+^6*+F!3p|u8Lzpopktm0k>9u_jP>_*W1<7?{u5*AU(+wf5XjxC4QSo7VBCSZGkxr@EP^g1Lkk%gA&5EuZEK}_OAa4n@t@bs@bf8r`pNn6nM#9St?t6V^@dSsiCvAO6(dep%Z-W05d)pR=o^PwLpfuefUDs>5DiqO_4723B1fqoK))~W0j&0VWSsdE{j6{l|<05
0?{y6H!`L^+7$*l7L}1#Yr^?9>-X{=y1fnxd;()F>Fx#lqzW~RQlO>(0v+v?+!e0AiYKvZWCw!E+6U%lmTyp6wu;aRBzzpM*@@BagNJ^lC-Aspa?+K+`X@949%Jj69m2U6vyOFfJxPADeJ&UHdIi5_J4I43+8DEO1}|?Yjl`;QAJZ!0<tNzVEx!wPFw)1#A!g?ecy$45
js->j)x9#;XASmG>d$3w-mUIII+#lVp71HIbb>5e5Dd3I3ESc5>BR2(k)0v{wPyJFI#{OprSgaGs!!=><d-MWcgOsX;QMp3gg8#x|6|<}lZSmFiD8vvC;v_*Ru_9A*XarBPtn$5Re(G5iA8Xo9^hX+{nh6}^{#Wj_^oQI2~YYO{uD8?5A6Mt+1?R4idlqN&ob*4XVvs?
fI^x0dmr4Ty5tS-17^cPJUMj`9MLlH0%o^6R_w%YjY7k$biYUIGzNbD?OLNJ-}Mh$|KA7ob?t;-{Da!Js!3~p>BLsntuxROX7&XX;R3v+xwKd72l^?q^%B=z3|cKDBaM?L*z9qB_hVvd0PLs)zc<n)t)Ik&HK5e|-&O_w>q}?royYK|ys(@SAX$ufuPBLR?p@4K>ri*B
Bh22^U1NCUWWDKM$7=m}>PG&W93b{3R0p#)(EDnd-}WzD2$i7!;3>|*q<#+-bjsT<H@>$W<(mlw@gugIhpws5EPV);H<MRm@otVx^;7(QeH48E#M?e9%fBhY?vUi*!?kc0<F;Crpu3=EDaj)R!|uMDwj-ZhXf>D$$Pg_@Hdu_`_Tbtjbr3vt56u3@$Rh4#Vkoa}!xr)S
-|4mc;ZM47k~Th^!8uF*x<)Mj1)I2lw>FkhD7*u3{7G<u_GIX*{MX8TgC;5fb{@q7t+lEDM0ZB5v?qM3yC3&p{U@oumaT%?9uGTRY0+>StgyVCpC?ES!&|0yGG_x<UCup=qFP=eNA*oYLDz=g?+uICslUQ`PUw%CMaR3OYg>d_PcG{k{x6<<In+Y3bF?L`dY|44m2%Fi
?ZC^;a}3wfvOAn8ZLLG_-rk`K&@LjwIwri1m(_x+Cv&^xzw>=bJ+oqACu=5Rx)63f3=U-u{M2e<eaqEy$<VL{I7qGbQ&D2$Z~enoth5!J=V6&F-Su~0PmLc8gEi)Vus<padyF*fL`)w#lv;&^?P`_Qk8`Cn%tQXLrj#@67wt&&J;m%F0zt~iI@H_aV*L17sm?uCgIUE;
!7uUCB>N<-A=*0A?QmYrW@8`r$tT9QF5wSl@$++9l`9^Bsf^Y<WVwgY6P47?uT^2j9BQ(@&Vbbxz_uN^!sBT4rZV>)`d)V?cGXY)9#;W%P}Kb*2YfY{?N7{h9osREUycVq)5?hu@zy7`Sa|Q6mANm6zuD^3!(xg#6_z*|`1tdTZcvm?rn=LTEH>6%kF`ja)>W6+V@0H%
j&;^|bAaBEA#SN&L78O<?;b155AdtU!rIqNc-B7uv)ZniNq9y)QEt58G`5`p>YiYHZ@W_{1!G4QWsWvTHYVB6F!WivK-Ndyw4K`{EqxcUPFnG9lyx(M8J*RZjAM`9lS<OW%?_tCTZL0u6Lnyyfp>sebByOvxeil+oxs5x%IA_TF>CyEJ~dk=XnOai-i}K9_g#6JPYnHo
JxZYo#&NAjuzYe?SFG318F0w<SZrYSTgV6aR02BoSt2~YG}JO6?=tQeXYakE&tb!w?7AQ4Mnq$LCBI$E>N8r6JUE2>u@8Sm!@1AozPFRqu<vN7Ciq90fu8(vu;}WbQZbmUc||?)$6fy_2vi=9<H#Sm<yBWV@dK&i3h6X>$IGzd!mdlSG}`DskYs))vv842Ho$)u&Q%uk
59_3;sI)+>Uh=J^jU4wwLr;qf@SAS%T00+cNbPJy72^FLUFPe;yzR6{hQyZ>H5w0krEx9wrsUD_(N=WU2hmEM4P#4=jn=q7!MTZW-kT`gDscb4P{MQiFdo|v``^?QZn|6U%ktGmuJnVx%rn00s>wNN>c7z9vEN{r)BLA8BXM8iBQk(!_>56>in5^W-uE+6UB78nAECJ>
>W9pKYdo}eSeO2bc*rj)bfQbGN5G9A^a;33eyt2^e%&egZm6zxX~=h*{nLJM)IU~T_WBIq{WSkmEIIM_J*afUACDEnH|m5MHo4GH$IyJ$z>6bltNg1ppF8N%;lp$A_16Seib9CzceY{QU-dPgU7N|+*jnu#rIk;jsxGZ7sE6Dqay-f`{jqg#vA*r!=oIqgKw@{6cEB$$
`N}fNS+7vWgGILbY`U7K*aY+Wjb~WQXD*W3&V!T_WDF5EEN;AH(xEW;4%*pY(7v#<x$<Oelm8=Ht_!1|d`Ggv7=Mo6eN10K$8`+dk#B}hiPi^Xy-skALr-km5iwKBkO@!f9P;VgI)=<#SH6_l@xS=5;816y%kYvRa@40GqI%0dUt5QPVEgrX*(4QwJJeMkmyVp8U%t~X
#JK~SfM%Hi`pp1)yGUvI65Koo+fVJLq327$H7mz{_wR%5C!|!=&W(*WNBv|HUYJiydwZ+fTn|J&h|DVPV>eay!WEW+&N&&+YkJbXBkzM;FN@WgeV5#IjTsmeym&h{{R-dwNHXfmXoxn6%KM4FmK1c?T^2V?n&R7kX+f78z4nl1awXkdf7R!AmJe-zes(y?cPPO@`k9v0
4#eNf(g!cjt~1HC)3gt^YsY8nx;?SFIyIJ{Lwqh@Ep{(@&9!$|bT=r|-4z$x_gDiBHB7F;`UXb#Lhr0Q@P&zB#yssVFOU^3qjYPFb$HmOx4`gDM9g^@<`8Y5Rkc)HL6CU%{gG(bOtBVn+7Fd@eZx(cvG`9nw}{-b8`SB8-K{6iYGz=tEW;~`hbnJP@#@;-k5pvvBQP}2
Y&-+oYmbh66{XnU=ZOQo{L|5TvQ}Q$&d<I$$dZAX$|ghoe%HzMlT+@JTymcID+o4RfU(+1_kG0kNqlqyi1!0`QsUygb>ARYw8XF8kRr}{cU6X0jgL0@e`LFF2_K*52e`+hH$jNs{aD$7%6(b(YSAbbat+84df4QJFSH<1iogJmkRz-X;%az)@33EW0ePdmZWep{^$zU#
XR_Bo86v~{;^?}l%Mw?>=Yt0<(W-IvZ3f+Pa_$wZom$FCPkc9fI3YR{HS`J3G9K%dlvl+1hPEZEw?U~|UDiYL8QA_7(b_=2(2k(&2mGvh<XsE5Q}z&lm12W^Hvg9NjjUqD1+E_>e|IE~2mAB7l*l-wtF#*)dW>xSEnYd6J5>=obyFCO89;s+2E#1FNY=QY^>McdUY=E!
qDt4Jt3Hl>9u?HyzFk-o$itsMwE;eH7&W~H#b6cWZ(!|n{F$tF&b<fOeFr}97m-*W9`r00+$GK3LGBmt2lx(}UWZ_@#_kE1-L-aYiHXH{w1x^*rdG;<GuAgc9lv=Y)X2Vu*Cwb{O!^yEoldUfo!ejw4dK)S^fp-als}Ev)tBK|Dwo?FU6QADLEMDsrPw#z<4ZR-tP9(_
aAQ*6Go#kCX^eQE+xiFj``n{4Pje-_-8zaF7~3ig@{VBiE2J~t?d>G2UX9M85qioNc?tjdT_*bGsN{#j8@1$&%qrnlXAa-M|NH2EZ`G%Vz%s{!=3DUKIo$Pc{hGPS$~-M5b8ON|sO<*fRGyvAu21}~0WH_)i#$sOP`irTAG%&!-=NH)#_I>5<Y^Sn)9Bk&u$;Z<iW*WA
oUTlE9ti?{$o-Ch@Mqz)sicHEtgB!kDdjW%brB_b%TGty<(Egf%k@}N|EcTX*m-{bFJ9PCdJ$PA;Xk02{w^EQ{ZBI&gSq!RWWU;sqcfW0FMRa|@$weA@>zLBb78TY*enKWX7x3sk6!{0{rN%v?o?rS!k*A$egM4gXFDT+YOl{v-z5Khrf<j>%>6F>f0_1$UEkNqvRs>}
RiIXo@eUsNCOmJk^@AsJFJRNdVQo7u^kON<OjcmFGRSH2>KyQ97s%2M7V|Q9S*XuoufqIpGP#2CO~*Y8Nq^~MCpy&nSiKH&9IW5T@7SWPvt23W$z>zMyVzTyX2ro!UCVa=UsdZA_$%}N9UQVe&oP0V^e?f{4s~}69{V)WRuzWP!tDhUC!>R_@&9q$r#aYi%x{wVQq6Uh
S3|vuWI=Bwz&tVs4WE(UU8_CtwuVxU+1UWv<iW?sGmaO<s++V|s~==_OS{91W=L7=@fCWY8@N6W7HT`48ldln2mYTb?18W@d)GtlpH$%-Sb8wxSJ?3=u;oR@{IJY}_kPRsJg4ilaX4G>9DJs6c+WnAxcMAAk7btAp!UjO;lJd1SR1f?Kc=p)kehF!0?)%Ai^Khkz&YE)
k2b-$e;~{3)+Ic}R*-(4)WIeT;eAc5R)Wi~5eoPTvfpC3@1LR9)G3hY#Sp*uLFj+g>a+Rq7Um3@pgsJ)1v&SIz9-x8%GB;*yy9UvMm+Iw2Oodd>NSwLGZPp4vDAxN1CIQrj@G%%+OuS$JmFoD)jYB8P}a%t4?gelv_04xJma@U5v|8<uRW1{M{RdhW#Xd_9+iRnq+)*0
>UQo>S7w777s;(nz`{*j?WU#+6<QKP4WqQoYbLyFJ6OLEblZsfTcB3yx=A=0FhEBVX?4jGr{Ty&8GB{<O@@OKJIJ-xw@sv;Jj8tWg#o6LYt~U$`i1=)@siYk%B!tH?`I~SAmXc#fri5>t$&a0%uP<D{zxpxP%v}BPTNcRKBMo-pI3;w4|G15*pCQ3&J3+3k8}tp$l}88
2dmbbfn1qIY@PM0TK_InbEehSt5sS^i5@D0;w9(f0WfHM<#YVu5uQCusIs{a%YLGnL8<rAIsa(3;6MMVcdO%WJ1Nr=vyo2W4tvRAg+RLFdde@tDm&m5U0^UHQ4X)$J{K)aZk~WWCxCb<K#&~F=2Do`bDGsPlz~>~^+C;EJ6Yxf#@V^AedMnbR_iP51A3Uz|H)h|C#Tpu
l)8MPQedlp5>vfE!U6ERCE6$SQ?PSQM|BRFate`>q_1r~)z+1+gzk^F+v!d?4U&j|ZpA(e^hrq>BJN`{ZdT&+1i1V>UK)o_oYj74&oh1@aWj$6US!tmkmGj1U;pc$Zr$B%UDehatcJerr#Y_HJuIh;(pvm%jatQFuU7xJBeS2CIV~vTcrH~iSw;}a&&Xvs!g_LaN$n~_
G^sb2t&c_Fd}3y?J#bd1{~EST$y``<n3!ajvtiw(yxQt{E-d!Gwhq;dPH0Q`^EOawBo-Ql4co&Lz5+$o+9@fK2P>3zwkZNzZ>sfKON~OdJ*PEgCG%XF@jAX*f%nhA?nT9Rw_0bOqS)Ks%YCP>hcih35SI=QpNZZYCryalq`f(|Ug*LZ!c+l2FKHV7eHKKv^S`#vG>a^p
9Q$|06Q|<m(}}gK%<M)q+e2XL0=V&0T=OiR@jN)t(yaq0iv7Rt=^D;Xr3Ra_bEjJ&+N@j7TiCV)V|xL+wI>5K2A|)+&tB##tB8Oxs0HH)b<hd9WFrjOc3GyEoy^vv|IP1zRe-Dl)@4Sz2fL)^iiM>tqqbc$)}w0*9HKRO<awUmdMN$?%Qf%MgaRpvSB?ogg_mn7IN|Ti
;N0M!NjtETy2p9V9Q2p%cD%$BoK)MFQxuPUlbk_Lv>nVcU#;6~PGTXR?_XfXyNW%_e(-9(4uX$bPxh5W^6<oa@!8NR1!BLruiXxNTMv`#25TOzFSyU~_1Unht@<XPeUhiJ9+uY8EVKN{-L3A{C~WZ)cfJ|UHlJm#5&|1Z7phfjv`0F|eG^OLFDAC|h2rYUI#luzzlZBL
h-H>{xk780R(YOv5py~db~HYm#lJutb+Rhk?nnOysw*e+J{3EBMYcH12(rnKx>>E?-K6NDxKTuEygaL|<NL}GI7|yhv`WfFhh;iSY5*CaJ{q+pJY@yhI5Ux%LS{1F*Fq*x@_Q4$cU!+^)*486JYXGsBCQ<Yp5OUj{lUZ!v^%PJhVL0)P+o!Yz3JEM(`5O7qqpQsw}uRN
Q`dt#CBype7G~f)PmsbD0ypk~aqnn<w89G5`E<N`Gx217<R<fkrCc7@-*=3?=)R2=!MCRR-;&*9tb<WdDbd7V>vG1{L0V#~UPR@eegH^N3oIEyMCSGvtt$yW)E@u*0iA30y_acw?spY-)*GeR)Xw?%%w(dNydW=W`lu0Jc}c9sNDdTOQ{57kfGzFvo#7@U{4^NDul^jK
SwXTUE^w=&+J2r)73-;4*S98jyoP7**V3@r=jACfCz;;eOYDX|S)=#-Fs`{=`?`^_kNi<L&ZSD0Q{R=tu8RLwY7@0xb(#M{>SFUw(#lN-PksOqci{KWksT(Av5>XQvLVmoQqcbvc=!-FKmyr3A@Nx)7yDiBNY~gQ5cf-eF8a#99vk7GmxI0%pR%fgYjmMZfbSobVp7$8
AQgGyS^R4S`Q=|fN;|^?@^by!U~CWnyH5aP_Ji-=OBa_xPRQA~8tx-}{z`1Rz5q^l*R0w|bNNouMztDTtM#<s1Y>T<HO9$R|FYE)m+Y|Xns`>s^$jOq59tIyntOdJ))ne{IM04T9?~cEbDuHUQkYPGjiM^@jmsf3{Rd#m0?CA5&DXDDmGuXIobRo1cVr))a2uAM8m@i_
p0^o)*pB}vVDX=|t=4qUkS#6We@z^{CZB3Eeco@=t$rXV7VmzOwbCGZhDe?x6@3xcN2mBFK)&X%<s;D<ZRtC?A-c-tBksyO1^)}VN%~0GUtIz;yMs@^LgvZ=a!iYc=_k>fZYY+!Pn_LDm2c7d?gnw(#r5=y^q*w=^hviE4tGj>yV}@pB3Q9k@@ivL?=SM3Zt^K$scl1D
e(T+86?U744(+M=^kGf(pTdwo_HnL`RCHrqa_NBT>!J_2(lXT9?z&QbR`jj@n0SU6y8|8-B9?D}ts*aI5#IxDv7P5j1tOIOvkIWoCfS}-VjvaPz38&YN@?a}c1FRa$7goACE6MtaowkuYJQSG9OaT<qyAbkc3nR6UxGfrXe&JHlDzFxN`l|1f4QTYGGyv~Sm|ro1n1h1
wYH#u8p|VoCHio<AMIxAHD4dLJ<#{k+HRoC^>tD0ZS~<Oi~lUv5QTp++Ap2lHBG6e$C}6@et#ysvK4Wg)MZjl7kUrM<dt^Jv2nbneD+J95S;*{zR-?ZleryfCuXBsf|{1$vGgv3UnkGHv^raDzjan=#vKx)kK_&ah+LHKt%@CS_N>%`^|b-DYcl$uK&-m@fqN9*pMeN3
hy4bS+pqaf`aHOj0(I4d-!JG+`{~jbHGLgDKFeoxJ=|sZ%d476XZyx(GTHJrNL><sTUrwES=(c~fDHID+A6J^&YV>chi~+h@1&!<?DyIEN1xdxgC{(pW96Xqjov5XM@4<`nB~~GgsE`XLMJ(|Uq!pU?aj{=dL!2+Zzb^cN%YqDp*Poe>Owcw_oAoVEPoiDGEj%&3H`|{
^-=7HG?||8AIex?+qHB{T)AZNcH-E_lOH#Ny>&Gm{(S<=r-tRFlTX0yyLjp{(BWb7X-EA2OMeiroq%F!Dudloylpc0*G(GvDd5|3-6P3dbL}3D;tAUljqm$H?u36A)mBE{02^#(&k_Nt!uhpU#D6y!M`N<Kaq@%OoXpo4^)d>p-SX>Wzmm&8#WHPq&eJ*wZZKZEf;BI?
zua?V3Dc-+<BIw;u9?dos}tUbTV2jVWWej;q{neG>PoHPN`ke=$PbyxaiwIEPSum{BC*pzOM2^SQv{S;00a0C)KA5;uOnNWiQ4*QF!@5V$S?LcQPOeYTt^i8eZC-%>RmZSE|?Df7r@?y-Fcp1E{vuIpL<=ixp%_p>XlmAeFDxsB<X!wEg3Z?=E}jEzVTyt&Z=&xt4)sn
+U@lU%SjgA@@K~O8DJIGDe&RYt>rY#WP(<L<7bmqeudxYPiiCE3rf6{@?D6VoN`@SqK_|YO+0*+&O^gC_Jw7k)u~FX9@oa(PUrifL$#uQ6vlWRC7uyq-3p%O3o3OY82bnOc$4<_ef&JP8qHcAEKKkV<e<(5i&lWSO??)W{8_NLjl|&th4mMIC`vkaaT+dgpUnNJoRlhI
&Guud4#R5+=PQf1&C{bW=1taP42&wvTvQ~}e&I9W2Qy%DE2XfmjEcFB<ZjeCmWA0a8_R_bu>5G}g6y4JUTHzJ^+lBx#*5x!M$5@GyrnRF^dlJa7+vn)M}0c|$Ug^G?0}POg-;AXCDa6sdb$y0g!O72s8(}@6uybR=o}pOcBq0?K;FjA`Qd|>``#ii_W+@ugDcv~&0xlC
6)(r(8+D1p*Q7N5bygp9t6U>6BAsucH{?SQ|9x0b57_gs@=<Ie{+J@{e@Kmw=E0_R+N>HpX9}}Ap7^oe23^rFe{sJjU}YWP`-$2Pg#1)K)^`|B7Usxu-d4?~m%-fG`h@!e74jHarV_|=n`_<*y_yr%SU^t{UT--5av2I|+^s#Zz(>T^Q0tLP{+Wfkx&_YN=89iQAwIK`
sQLjW_pFp5%RNs9F7L|t?yi9JQ(J$y8+Hh02=#5PpQWv5Ux1PI)yK&~)^Ey#n&;Je4WH1#D9{Y@iN46Zlp~hY$TxV}O??|L%FT0rBaic`s@Q6aPJB@L!D?;TE~)8w@*3vUDm%`^UNu0lA*g{@iLPhE%q&L7?2;+EUCWAbfj_x#N42iMi?o|~$)Htvw$uJOa^H;5A1$eW
P@-Bir<A*)g7s7I%SrlWSQ)jhpVsg4IF^WUkFGKjf3AV`R-gd><eqD_zSM~_xuts4kJHNX5x;#(JGspIz9!WNP8QD8*vXyC%ta=mrz`)OAT{JO^v-IK?p@h{|LoLfK#5wRzseju>Tey-^X>72!3qbCyvxiLcSWU;FF?%fK;gKszrxh%Ei9P}f5?C*J&8}GV%({v3AR1u
UjlW~g;k~P+<ye#c8Y%=XLhUb9FO3Y&!F2k$sOOu{R<`*1@&IQR)>P}O&<0iS_gx(@Sjxh-i-W711?VIseaLKiPikf#v}Zhix&G*KWAJ$!H_v%_XPArTiDuc7}<K_uQ_o)TV}}t7~vb5RR26_@63HQU(SN39tz!1_kk44^*i$RQIIb#tl~Sg@gWpkGoGLdI6IN3xPaCu
#rPg}aq<X}z8&q-$j|ea{Xb#vhOGd_hZ^O#!``19j3{R~A(sdBGoHDut)sZ#A>wC`YN*qFSgktUQ8I2Jc?X64h4j%*dR^o7DSp}lg=v*dlj?=WLgk!P;Vr-!wHh?vgc>dj@t}q%>}Etp0Wkk-IAki&rYH0JvUCi%J2KS2{X=WxuY2?l*)7>!9=QlpPe<msB1!t!>YLdr
qE+fWL#`<Ts-4AJmc49^svx#Gqo2Z!o)oJbb&V*tlbn}BFQ9!oE$j^|23GYa3mm`?9+Oru*JmE=4Y4y+wgz-5c!^cDw@SfxvG6JWE{IARgKEjcQ&^>@Ib5qY-0OF-D)F|%ACBhIl8HCr*NgF;Oz6Q3VYM)6eZz(If%Ia12(O0@V0JdnR-?CqN!CAcp0?BS`XeLA%?RSb
<!-VIzubU-Gy@lxgLh-G;1?i?osp^{6UFqUJh*yNe{<_Wm9$E8A?(UYA=bOs`qdW41D=*aFqT1RfJVe@N*SV4K=3tcJ#-pdUl4s5pYIDE^~L+Y)|d58c)ySs)|WI?KDWx%Dda$SCu3&_uY-<<v^dtV^URBN4RKjQio)v_W95HA&TDFwfNjssIAUWa{OKYdHvpSj=dh&S
U$IbM%l0fKgfo2!VNK<jo?{lRo7FYu?=}5|Iqt|Td<r{R0;0u>b>(Qu6K>(|_jL(RTNqoVbfsV-&xqAivkF=o#vU(LBm8El_?#{51pSBENFO@huIKJoQTw*HE0=V^a=XCih}cMnx~&D@$nS14mW+67ZJQUhlirWZu>b8ZiXL>TvmTJih=Tjv<0hDSAM0mhwwn<f<)yRK
XBJQMG<RV5AEF&Ea@Ckv*StERdtWuMu`t;C4$-w<-<SX2|J`=+rIs7Pldf?Wds~tW#Iqf04}~i6`#}NgEVwfCm1qr)ui_`!LT0Lg55I=}f6(W`S?hgR@DKeX`Qvf6Dz*e>ltCuC3LsNGx#bV&TFvA(kv$GD4zC><-MyfsN-%C)-z^YM%%_yM$TnG|68L*E^h|h6?Cnn?
SG$U>^J+FfAaQ^6u4@CcOBR1XF5_qU^$l<<J$ZdHcFd~XB`$UXZ)pK8HJ3HmV2_{0UE5-dURKdsSL4fN(GJPU{6}DFTNy!nX3OhX{U`3k{ThtGYMoDyTPN+sI?XMIB~QYF*<l~~VO<})AIa{yVa_x0(_YN|HuS|Dv0iv};H=F;_OWU&$zlH682f#-%0ZR=qp=pTmhqX;
#_6S#4veb+s^8I#d}3$7u7W7C4e;(QMAB_P-nYXmmtw8?Wa>wpy*YRbpV<jA+xpgrjP9UL0KW?1FK>XPZ}|DXOKfyP0r;A&6P?v(<EE19GREvo(W6*usAln{^%Gdbw`7>h;MrrbY5KD!i1kJpVG#u47{@&vR^vA6XV~gl5WbBxkBSp74{OD^KU^=@j(PiAilO8_(DSaW
THUqw?yBz*9YT{VBoAAE((Lk`Tj+a%{Hg36aAehF%F0`s%bm3z<W_@DzLKw)e>-cNoLu*=&Wtw1$MKx+%VAmU8-<mDSKJjJ$v;vE&RWe?Ld7KD7f0Y(PiZ7Q)Uffg&X?A3iCK8-FGSxw`13eC^$6Cn>h6_g9_slT{#(?)FR9UXwd3HP(IU884Y!>5nJP00z*})|f?@M~
fB4BNtq&*tQSUM8S3$yx@;%nKmFeN3M#&t%5xXu4=z0ysmQK5ZQdjgxT`!SW{}EdIm&BRG?lL&K)#%6%H`r+VViJ=_E8JXWd^%b2gg>mKbtXCi1?Q$<kNw)z*>0T^ZV>ZW*=n>AiyO3yj9}!W+zZkT|9_jvUnhh7FKVmXGu;fm9PLK4+Fs@n($_cCW0EbdizXxv@g1b9
d);+aJImgHyjjBC1WBsGIVS19(JjWjQhSH}XcIK0F9}90m)T%_9+?z-UNX2ZnZ;$goA{g}McwzBIkrmgxi|eRl<2Bxs}9#5zJYG`L#3FW!TX;lzWWmkQ{kWkLPd!uK>0}bTHQ%B^##8%u9@73+Y)_dJ78UV(7&zBL8J81^m<%s`!td_&bo#jW`sx8dX3aVWmP1r#50zr
S{JU`9lv=Gl#9WdmXfVfN(Zvbe&0IQDwYGRt?gEWD+^+45(~-8y1{3Y8Ga8@T0@SJYwx1p3hGdwU(@(uvR6zUZX@TklFr0jGOZLk2R{QpNFKVqB;t#`iM*}&VjVe8grtpr)5Sg(x66HicDbjU!Oc}<fS)wEj`Q`wgn`lblEY8byeQ=baQF9!z-iG2%>~<<j5ZlSd`}YF
`Dv#kJbu_+Z^P~D!TvVF1IowR$lI=dY*u0sxecz_`|34#+auWJYnap~IUQy7+d!Zmng-2LD7IfO5?i(p{R6p%_IU=i;qY2JlW3<HW~i5#o_6b)^EvV!EWVFE8JiQgQ@W__6s{wcV7KGkU%snMlX|Wv*pt?m1DC97R6OkGE%_EzQV&#L;a-KG)^M><CGI(?8tOq-ki+h*
-|KfUYf<zazCYYuBI`EAFJ98JE=%lPa$j~(rw`AVC3K~~N8b5ctNFuzj7)G>qdEQy{nzjIBU}zQ+$HESJi)r}ya~F@3>oTgzHZ`2`>VvkM49Y{MmPPV*nOGxj&KE;r<m49%a;ee7Wq>$)D`d}7|~&A6gwz+VlTS&vdi0Pxcp(yt(~v2y`i_@XjYAB5wSiOUpyz9++fgb
Lb6fOm$6!C>Z3vB^x{u`EOLSja)3OaS;&ic)t%Tw<eLU4xAE}E_sB6B!mjGmY8~JoA~SsvI!;ssVK$IczL&?`vvIG<Ztt11fBe_Jo1X^jT+a+&ls}|3@iJ0Ilkp$-dv$}WMugn)zo8vZ_+QBYS7o@DP<6oG=UjlLyo5iMBf8%~YyJoxS?Ao(K%@E5C@JK=aW#pCHabnN
`j^NA`(&7Y<v#>HkHP@Hk>l96nLeqVV;+`Q%c-m2lB(Z&ye@s<3kfLd_3}{Yw6#MQ%3Z%&JIkZ)igg@|ZuxFRXkCY*ARl&%-S=P1J)aK-F$GI4k(By@U+Gqn$E;gkW^$hdWoM^2FR5v+N-)RE<Z-Z3?JPq#5Ti3W`VrSl#m)9VsjZoeLj&yh*Ca3KzCtp(dhR!UN)Cds
#lW@W@>%o++-j9{ja=vs9)-R>)>Xsy71v|@*8jboDPUOK0^K1SV|`=2ViRH9#dN7(tG(j9FT>r7gKE}~@O`c7rbr{#2i0e_Cz@+rKih5h8aQqoT;;r46|X$#lc(X4jw>6UTp(t8Xa(@&ZTU><#M;Jni3XDGzS3Uuk!#_r5d}STxZ6QQw$nQx!F%Y<p*-;fd0KBo5-Lli
l%z8l$)yCIV*BTxBKMqSwC7PG@4@6Jlld!yx6A!$ebjx9KjxMlvIL$z40P>)(kkH|hq3pNwf>U6B3*oTP^pNs{b{LTwrAj));;7^ICTNyttJe=CMfh2^HGvf)zs>4o-0N^&K7&d#k-n3>k1j@Q^7x~%1hSMPJhEk&cXEZNY&W8@)0x9Lv43ag2sh?9Jc#D1y??T5AD+G
AXEu(<0}|t4<dRReE+&{;Cq8F9b}ZRAkUFi-_l>B2_WVNu{FBVS9dG*CRe@>TX@=y3Tr>HP~F2S_@)irO|rwjl5}T{@P2k9&$S=sSrrC(PM>xT<}d~Ymer-V+R_NCf>^s4bG8^x{4V%^k!<@Vwk#3qpWF+3jBcrQ(=G{8<PEiSa=}?lWuGE)+JgYr5g`i^`zLW#5{qBb
;`%X}sXkWzp3moly*$EI-$Gr?CGWjQ^f#1NE~$P_LSX+X;TIV|%44YK^YE+jWajqF`E=}6HS~S39<OI%v~hC4pC$Guqr8g1uqML>@A&;;$8&Wz3tW6sdSQ>g54sE64v`ybeF6{TJtY`P3Hg*ibC{!jJfH3Veg<tjTk7c0&}-Gndi>w^K|Tu}{l%3(=DE`9v+fqZUyD3h
QdXl79R6r060FAa-+==i4pog`WG?KCP6ae_Hu+80NgkNvaG1c)WMezyaUQL5gTJS0cAe|D#`gOBu1svUv?U5^`1aC77s0`k^mQ!kqB%<(pVnKU_s-0)6R0LgxdScmGn_9MPqPUWdtG9&m!uQieJtZ#4o^xSn~5?W?dHL3KKG+R?9Q$Y2ve90ETQw1-6JD2dnM$iGNG$z
A+qgXq2|_Vbj~PU%qOzL!d^qS<yPx~;QdzczBRac$EP4_MrjieYO3!ff8sTR;A<nXtwmKTu6z^*zfY}}(OtEjQg^_jOyt(P+@(7CrvcAmUALYl;=Ai287LRzxF_QE4`%uYp1c#9>UQ)e*Z9%%dAQ}_P+cf4%<pXw^eVZya5&v$^^^ZbPgo@&dq1#{+5HD!eU7oumz1&3
@PRnBe&WlR;ki1B?7cXeCn;iW;d1XtdiOWzx8uS3o1L;uDYk}WEA`pK`T5_`LTMP+?%<o&yZaj6+8LGB02}qkQ%1qxTA}WblWPkS!#~5~{&rP}`#fRZkA-e(`rvGht<hVhmy}_*V-$M66(_E&7Wdz3T|UO3B~PPWMrmR0eJfNdzp6EK85w4ce68=nX}0@rL`!Y?+ppjn
YxTeGRtcd}*j=#h68@8gXSl?Zyg+U{sCK?+2%dV4+5QFfUW5#nLEhA-H4pl7l)aw;yC?bA{aW%)LpaH0IAdw|mg^hxdt9hneGA2$9ACGcs{eAo?A$+{*nY!vj6F9zY%M5UOuoQ3ZTHzRGVw8<{}aYlMq}8miQDVfx_<64Ev*yD98aJ`|Lczy!`A77?<CceI>ueIg15)W
npQ2jmww9qbD}ICBGabfK32~=4(;6`?5%$ti#-YZ-$abJB4&Rg|DsG>QvI2vj!UV-h|TiWuP;5mb4rVf?Sjrgekjg;M!{d6<MT`97S>uojvpgmqlvQWDjDDhOM9(ECjNqFw;D_%WXXg6Vo5#P<Hc&ZUncS|k-^e%kE~+59)HI^^_b(e;lzmDp*X+OluT3}l{M5VzUwgf
^+G;5h&++ZWzxso5?@@M{5O7^gR}vKuBz22w|!D}(zO8gPayKFj=&~9wSz0#j<l7;$rQD!ciF@0xOsCg9S8$n@1Met=SdE-=fh4y4gLSRh{lB~2X>O*>R{~*nK?_y2*zKmqk1t=<Cu;ko+_c5%2<tVJgOZrzKG~ABlYFH-wf}crM1J}HIe@+pj(99WyE)xJzJr(j=ERy
jXR9&09aW^tb*(NjQ(S_j(}5mw%cmEq%U*rdpeic-j3G#huNM1I?rQn=IVdekA;<PA6CX}=TEwjY4U~l+n2(LxuRlOG$j_Yj?o(xPv;q)#)F<9R+RZ!LIgf13xo_KgHS7(T~oI|AuV}oTda6u!^D;@-t<3XDx)1W0slUMjxU1N8OuEX$rEiPqL#o~3S%`xCtEd*N3&#O
t_qM#ONCuZDdB2%I`DC3=SP1nD(yC*S0B}^Zl~+!XT%QaZ?R^sUE(?C!SNsbFde8>eM;%5x5&6FWjCl%8g;%f)SIpjf3|lLbHRlhp@Q}wq36UkK4WinrbiD&W3->Nz$>oFc>knyNL&yNjXkbu{m)S<eaU}M#2p9Ek0_YpH^^_2Pp322vtW2{Vxh@;&YvgeP9fIj!)i<5
T`Sf4g2aWLz1?MaVnx4<x&29>iOc8SjOEwbv8Q#NJC|4$Jvhf7$5u6A9J!>N{0gtnE&csL7{J4tLpPI!{~|(4$slH_E9xO_I2q))&oj)_kFt+3HHzBA3cxfoxGh>)mqwl3>zd1*c9)XHgCdVfN7(Qb-G&d11^qsSO()lGDCzAw#cv5U%WDSwZ3BCKjA*~CRztoBnrXP7
j$PWJr*`^_#Oz3Xx2cqL17S)_WeECYbyUf}6t`NBxhJA6nv>t{=O4GXaPBm|u@*M87sdOiJ0owwkCtHRe?XJtVTaQtW@Ve!gI{m;-4d;WX~|Hp&~|eEtMkxOQ+1<%JsRWQh@J2yV(nx}Y*aMMjm4k$lHszWqpoQpvCv)Zt<a;)w5?~Jh8O<99db%P*NAMk*j7|^lwXWR
KO~Mu+S_;OAWdMg9pFM;b%}c~x-Reg*JGpHFNtTP<+{qXh99+n%Y5T2%072ZbGYv4);Dwj>Zdnx@(+=9L`xDK8yLY!b?z0^R!myLWw+qJXVfZyUx4Q{kxRY`v$qAm&n>InJBhDodp|sSC0Z1_CNo?f*b7+?)m8;|Qdo1k&G_3OJLxQI;7jfFQ`Fj{Qo+q2pMGgw*7Q&O
vLjyJo97!u<ex>A=Y%bG<4GIEs>Z#+Q?_=?V}H5J?knv76Bb)ZJ{#r|iR9h>1vps>*@u<Sp-wN^`Q@mW_Kkf>e$GtP7f1JORok<Z7`n%lAhLRs8?B4n6S3@3`Y3CxUG#!$EsNlX>#$=+-OoJqAj-z_<krLMs&>F*#xas3GMN8=E~_-7K1BRvho3*pY&VkU`FA}cu`9W7
5xlvrdq(%dIbRKxXoke@Xmi)VcANM&$^N#hF@vTcx|TBc*0r!es4;DwE2pD!_M*_P`SX5HbUf+{8b5&^wwP=J%4g(ry*01i_OH4^%<$Q0uAA>#x>?a#85A|fH*fl@y4zL_;bA$P<zB11X0<l#H1`q^d#N<l{_cA}1FkYKddEFM?s^2zPRA_UY1{$WpDd529E?|d9%b?0
#y-~X;}+^8zL76X%)!6i58k>1E+;Q70ww0d!K}X5k3I|OU;)-k>-Q6nGkBJkzLUSf@2$5p);w!PcU&6lW_{VEB_mEmb*=Ub{Z0Kwzm9(MZG0bB%{{GY-7YfcOW5ZJKGRBU_roYnr#0QnFqc-YvsC7;JFup8(CcmIdGWD%Qcq1^PUA`Y>R=h-x=BG4+0Vr3Px?Nd(=^I2
+hSGyC1PR#>c-AbSsYr2maZ~Shmfbwk*(&F2a17=HN?k0gdLvp+0Z+Q+D{)Qca$T49Vffa^kZd;Ov8RN<QIS6SM!bJTYXF)(WzkO6#tA`U(Z8$!JGWvNI2RXe!G4KgK7iY%Lj8CK(^cNS98S$V!g>8vA1<n2n&qTLTWu}pVA-o7ylto^&<Sb1JRZ#c0;B{wS7_9A4SAe
N`CvXuw$bfh+bV5fQX++J83}{oeM{KEqdO~)^_+(Kd!e*D-ppX<vX%UMe=(mc}It%u#fn8zJ?Zbwd0D*x3Pt>1!TX+!rQMb5_|`HWaBrcGE)~&x3}=9hH8B#Ys<=LynjO`Vy{na{e=5Qu#GCRPOWC!7<{`ZI$$HbaE@M$8b(dEi?hmIovemPc)zCnWHpQ|kMv<StSVO#
yl{|MRmx*>%axZb@Ye0bRWU~13D#bV_^PIF$}1?l&FK4aYP%;IaLuLqp?gtF#Ql}nCG4%v5_-aJ!#+j8!_C$whzw<KfvtD)C-9$hV&`7g67zL@C9yrxKQQLSM1B$NCHcsb9q@^1XsOY<UCNU0$Kd;0rLnWU`Eek=of0~QTCYT;)qtDa(qCXX-L<)1!0JEhBKM<?jeaJV
9P_KfX^lt7ikJBBSFE;FKY|I{zVi3L>zIp|7JioN!o0fhZqRCR-6ZGa<vXSa_Mvdk1+IA%`)$VCe$-J>Ki|i%lh&?;?!va#Q_MJONieEBd9tDmWF-51ynGM;|JQAh!m*zcB&@mH3Ry|+b4$yUX$SJ}>e@?Z>3ewW7;I`M9Xh+Ry2p1XBUM8ey@!=X;}Z={728P*S%Lji
kcHRbB?rj%2e9yr@NVDMuWXlgG7$L-#?(@Ol2_0w`LJ+nG{C3C!Dg+X_vJ4)UDD{=_<lJuZ7H`}{{&}p$a=Ltl7spFJ3Re#GSh3Wt(MR-aj{TyCJOIn?S1wv)bx`w8}uuLujVC(wje?d=u=p_rCzb_EqX2b7CpBf)-ah&dR?25=THryGQumwPpVLNwJLW!ph>-XW8s8+
Hh5hD*x*3v0xy^k%YFwYU5Ko78Y`61=3+hNtwMJyFt`v_Ip?cm?ZJ5U5T3wxD|g`zm%uG}kM3c{BTcG!k_cBGjQ?#@<BhS<VWg5Y$MdR^zu#m`Wp$nGCdaPTMDP8(;K{cz!ADTJY4Ne#?k%y-Hs9)tFq22%u|4>EmL{DKvbPv{dCDqy>2R+9GFNUvyjgAfltFI|;5i2A
H!_N^o@4%PH^LWi{MtNWQ&~+Oyny~l#|XygE3!#n1$Xo6OF`dRXB>Oi`7kzLD|XVqDt0YK?tPg*384elU6@$`&}f;rH<!D89P|H*b_TC5@%fx?I5V;xemey(Z%Xv{!pG~$p>TdJCGlmacXonapJ5GqpI;k&HcuP#Y~!(eHAdYK56BdH)5J?vw@8xdY<ZT9X_YF{z#cQY
*)o~0`-Ah_wGk?$GhQRXHl{Cb@vow&hm^4WZrG|cxnwko%2qji=m(zzzVtNcor7Glk*HlG&xU%riFybHZZ$w^>tixP|B@<tm{>WljWwxuX;Kd%^B>zqlc1~gH?l(MP=lsEK5FN#vdRLGqYF<xT~1iFW!UO&IN@pS?aR6+ob4%WPJGsrpNam%Frni-b5i{x4HZkR6LD#o
q}C5@5}s5UEqx9@>&_T&;O{y4`;PxadV*d#`06LI_5Va&0RODST)d~vP?~?hY8x@;J$O>}|MhhC%x}gJXX~u1EZ%Vf<jTNxsxy=Kc?#Phx{2Snm>Db|%1XKG8}i9_@ygz6{g<!6q0$pSrNsImt<-Tc^g;hD7jW*5T34oP;T`{RA}Rw2mKk1Yqo2tY@-m)-ct%qgOry{-
qoRBOTifbx5L;LLX14~c8tR^uhhZt!;pp+8PHlHr3Nc@=%oz4!pL=+wRcyPfwukZ__)~<RUM8D8Y3~Ddg7$E0iPRjhfXk>Yhd+O++k8El?;di=WwdXD|9uH!{WrU*z~X%%gjLizfJ!`$Ml@BQN;be>7V*8#Vb4)%d@L4DLUqD|*HJWQbh-6r)K4_EUWZ+e<)@oLurgTZ
^Pqp@L&e?<ctuXJnlP!ElN{vnBWn99U*lfY;7Ws01UK-2L^SSi{4|G5)|UKMdE()m{^XDAuRP7G{<h52Wx?`oLHZ=yN1?OTc}7%#3|3QifkJn}Ni#*MRbXaHg)VW&^keX-5kC1Bs^G4aan;Cq3A#y!p%1caCs&e~_?29;1fE$h>_$)8-IB(tF=C&rutwWOb{>{xJ2s4+
K8gl721b0!eKvEKN3qGbSTr*TJRDY0i&69o`|KW)d9u?NAO`v~$2Yl_gvfGX4JD1(N!Ju&H9{_1wK%ZrH=_3|X$@wl0W%tL@1Mv!-*NR(`aRZrh<hD@gFiuL9YTJxvqa<g4*DqUdrDg0NIE-pp0TCj>RAI<e}b=U-DEG3b{5}1$*2C|IfkM;cj_9((F+#+HgokG)|$^K
7wcI68P|MUUqFq|gtt_AP`$|F%PKHit<H?$Os&mrT<9ic>k4(qh8Iy}oyG28HD~9*c*_$H$HmTPTXpVp%+q<z=bp#I)@U8Pc#rmdP@gKP1AK}HdmV3vT7_2Av36i)<zPaIjCm#qTMSlpRy*K_^I(w2h>U#r^;oXHoDr1*-wwd@9|y($A;0bYU;V4Nu>P5}&U!`d{GIX)
*5w<HqBHQsR(vWC&+;b-ngRTLSL$HNtRadcu0Kqyc61q@xiJj3243)LxPH?4wWRx`4p?V-+VXB*=F3TaBJ7ab+2NF6%R%c#&GT4yfWJcSxef~4WGsgna}PNLhggrNb>Qi32Vv)X<>Brx`!=zyv5~$s9+VI&<riaQ7hxf##7;gh)fJ(y=-2$tb?bS8U+vas@a#*(q<KRX
sm1dY=jqEZgBgj_Gocpw9ocukM6%h~GexX4s?@qeRFMKYQqRLDU)LweXNi*E9U-T^4UfBtg}(w}FT*#AhQ1<qwUfQYgD;kbJ=u=me5jK$@;Sa``=Aad?7jc6F2_&K6RR<IUJJ(3xUzni)F5lTEw$Z1Si*P2qn(Y2iPe$(1KV7M5grTOAgp3vMzOb?s&8?hCUDUEAi<M(
xX2WpBlYgDhjbJ`Wi<0`!H``t-!G6^{%^c(6w16KF}g@|!Y59^@_*Ie$!i-xY};Lu7i?|H)h)8V!EcL#gJ;PtRzK$%d@mVVvXU#3cstop{JJIcURr*3k>8E~meU=HXPLvDFq-$c(g09(VAw-fCahv+#dGq8GqBsZ<7sl)7UF&!vt&I_j&ZFKddNTH>SEh1*ldJb66%e0
)tB@G*PUoPr+v`GaeS^l=vT_Uh7Oy|D6YUsCVSh%wvB9%Tr+{<>vbwmf5&H*qF8#LERRZoN;UDnme_2P|Kr{*=Kqb*-S7&TIyF3NFpOfW40D&FF}^t(Xs2fL$J}HvsJd9^bgLNm10((`>~21bYFJ9-tP0&0&hh{Inu8I1z~`^PVZTo3?Qcep!i!S53yF=<I{nG?&GC-L
SYW1<4)3XUf?cn{ymH|mcCMnNv}AUMlk=W|1>4TnAGz{+$%N96gMoFG7cGA>CwXJr5^wt2v3ZGu(d_GDH<*QH{8nwT3cFc&mTbBR-~C-1xbO7`Nszb08K_;@&MM$n;+mzy&fgj2qn4qc;Xa*DG=6ET?DD&0kGt!?Nz5+U{6OC?Hc_%-l^#UG6Z~|L7KX9T)e=$}wll*Q
grBTMt=gHo6U^~rJY`Q=fhs)czlN(Eh1(};=1_$=k>6UTKO|<=-;%wc6?_dpOU@9xLzt;)YA0Fu@YNVHYD4X#ncXzM+I{Ap_f=d|BKRkMZtVPXEP6xVCla!S9j?WR`UWVy+3>K=cvc^t>lbb6+iL+v+})Lv1ploo0H^Hjw)jl07#7d%>T5oY{3~ci+wWT+Ub_|*^E#0=
30`#6=aX?f$xfZ`n}BQ9FXB$v_nBGt$a+`M^>F3=iRksjCla@ji8I5TE)th1@r4<1@jOJ$TT)n;y4vF0X8)~E@Kann-GW}6s(rEMJfdW_^oQT44)52lgq7TQW?>{V6Yoy@bg|aaP;9m^p>v$Qv&~69ZNb=&tJNz^2g9r>Povp>KvxuZjeMNUjM7S8cUArn+ZX(tjv}^q
ljZKK^>!|de>^SUz+jH+=4b<VtnZupdszNU85~WBj%yQ5rC;Ogc9P%{$Pgz-;6S#or!}m1l2nF$zUeNZyC?ZXKVRbYHEeCWvY!Ik)?tNo@}5*?^xu;?rn$3Zjhz0PE|&6Kr6Fv*9eO1}??##VdM~(~K*sDvR3Br^Rxju$EcYb;bp!EwfVyAFQ~sP!49dtlIGxhPu#Cp&
*J+wtin`&xgqDR_)r=qJ%gY|Wp2#_ZN41BaO(uWrm(TrNl*BfDnasNZcHUi1;%{+M*I6IH!|pXVocPNT=Abp`+z#Hf%U{)7VCq4xd=jrfM{7mD6^lR1wPu4xcXTy#Q4|!Z0v2rp4X3*j(na=Rz4~zcH^}U{@X=;)-=1Rifs@|HI!4wC#Cbv{_y``A+NBKZ<$H8m!eg=N
{;(7Y>}55dEC#=v4VPnn!H;hE;|Eyz8Mj}K`HFsw_Vaml5Zuf5f@UTsULwCfjm7?fLH`ZIe+1;R&SG`I@D<?c^NITtC(1=X$mek{`LDpCCOqr2Fq8>=vMRXHidlOLb=HTge&Hs$$Ke>S;$_LuDEF~_VR-?DHXdD2T3!QBEA!Km*sd9D<FHJQ?U&zUf07Tz#l8V0uXF95
%+g9m@GJBDocv1e-UY|K>i-0vy83qFeQS3yoX@g1?s=pn{y&_2(~pr@_3K`+s*|AlD12eRoRdC8cM7SK(A%mgyX8b#4pdPsW-1T(Qae;WxXbw3bN&2``zV(G`oaG2jA0hagc_2W#q>pCP~$xi-ulXBM1%E>-SVRoPI0Fc(ReqQ*?)q3Y`v6Esl6TC2cBh<7j!td`Jun9
`{k6c9`-gQ?Q745bq<6oqxpG~c|5VHfvmEN@1ix~m~|4rjy6QO-QTgR(KQ(UHvFiTowO0F<<taR8)W-3__`XivMS1`&+FKjjovEXS}lZ(Vm-Rn5z&Xxu=&V9S*#N=?4c=KK3Qyme>d{Jqb`e5!85wKz5Y`_H9D&)d^5Fot(&;c061qa@O+vM_T56Y0~gK=qzmiI4zI|?
h?aq4g^29daLXq_z`x0{(_jG?V~1p^Z|;wKdjr2I_L1g~3d>4AQ=j#(GLDmE%?r8&9+w6FDXxjv2XC)!KmKpvXuj}{*1F(W?>b`xe==_!<THO=U(ssr4V@D$Py9|B_~iPbzVF((S5Ql~BdKoec^#;4LNsf^?yN@TcMobCTh)P-f#qc;{$}bXeFZFOOiZ5AvS7z{^5Gjq
V_y)!^j2*d>mPC3wWm*&cu2=4E|bl!f*x{BOpEA;{27K9j!-+1kW||^3z7AgjttdZjWwp_t9`J~94KJx4c`FVs-p{n|K8JgeII|xKP`obgCUH)q+g};-D8r+rDdEif^HvL7ZW)b^2`0uAIdtCoYyYQ!7F(G4Yj&arSMk?)u7*z(Xh#0TrYzg0*880+v1C05Wo4i&m@c7
LTyL}91vFfessxTsZYx!{q#ZYhveY2tx{gp1!^3A1E?4Wa?J-B4Tn?7<EZKM%=={jtJc@#{$2l^wD4cc4Ul1ow258PGtmTihOIrMC1RAgOa|82`l@wJH+7MXXI;p=rwe?35en=l{4PC=wt}<+2c|F^V|h-H2<DqwN6T^lHoiQ<I>flEuD?u^_S)K&g$<W<6XbW_Kj@33
F7v6w8b>8&c_kY0Cim?kHDp#$VY$dwdC<&9v@UkN2uJ%2{K)Ob@!U;NugTqEtw)Y->7SR1es}B#`JGs^HRb>GZ(Mi>e;P({3q*{Gy{X(mlxzl@I)gsXf+{n)!f-6!H`HLV3bz&XJ6WMsq9d+i+$n#=Wz-B}y{qeD+11hs&q&(e6$=_H1)1z0t%sG0!!@j~ac;2UePZ%7
7D~a~|EqJnosskS*H-vS3FhbtRK+Xui~rP(M@07l5v>;3P<_#D4QDHpI$zs5u2r$l1YZA3tfvIiZHL89{ffEGXfqqSc`QXIcGtYFvD9~keR48ce>l}t-_*4Rc@DS@SiZSW1-p3Or{Ug7>pvP!_hkrm`iq7dzP1K%S9gHZIf$uRc+_g0hvGU33bdBCaNb_{Sx&2)rn_RM
J?i-H<NE7M@>Z;~RMqmX4ZL=#Can&*uzTPhI3uA(iGvl}$xb^RdVu@ffukMLg3NS%7|b8cTq~E{wUaoQn{|orW|hKFzggV-v07-%ZBcW{=)RU(st;C(?}sx&SHblRTs5B9Iu_K4)$%LP3}hk0pW{DUJFHAzxJQ(|O^p8oyM9W##E!riAM<HrO^Co%-pMMz5|xtgfBHS?
1lt)#dS0!{&{2G{Sa{29yZF+=qAqBAbm9u)p*#rtDl^^#RhC~q1*ul+DBn|ix~cw5;!t<oH<V@3F28|TOsel43-#d>)K)nEAzp2#W_F&+s@@kAd)IOgoURJ`JQw<(Z`Sen*+$vvs^~eH2)7z11^pZPW$Y(1NF)6M9@Jk?_!bZLZbV$i>fl&6_RFEu-j&eJ($*FV5Kp#u
VK8=2iM4D8?KUvJ9k}0IcFRX-+s^2kBVm>98&};|bjM_`+oWlnGvkB`b3UAa6g=n@n6NDLu|Ln<tuD(7a=>@k=Z{eD`0Y?tJRcsgoB4W_QGJddPL^TB!BTwhGTgHkIqVo2{QU?0xop)WWvDNG9E{k^yxFPgU26MXY{X6)a-DLF+fEu;5BFngeaRQ9y-~1gtE=Jexuk&q
R_@6(Ut7=mU!`8Gtdj>Tl$ImY6H$A@8mOIBw>P#WLPyRLsDSDGeNe48!b6PT)-hh-S>LtYf$}Sn@GyF>J|4W=Eg*A`_N|DJMlxNK&Q2wU7`wuA<QB7$`BNe0<p|%uf#>f4?W`tD43Fv*vi?;ai#E3N*XhYs+xSF3JodbQff3e{nSLR8q&Ya5w6<h6N*?ML*&0Inu$Re&
>hs0L;<vQ%C7yB%xb}?L$(?_Q#lGP^M0K*;4LImQkx;K?jFgoD(eGr1kNiyk-`TRHGi+(OvQ<aA68f`SrE*97<^%_9RB1p@Pj=p*6^XL6+~=-d3fwO@_dm%!+u#$;!1&&<*0f|vk*5-uB>coxUUhFL9FRw_U^z1AH0|JSFupnD#ZD;j?O@IztZ`I7AnI1?Mm%hhTF-aO
dMC)&`LMs&?|G`GJZ~oE&uXSwt-jWNM%+A|54z9Mn{j=k4pPshbo>1>P38VdjE9xqAnMLURfw-w@K)<wcS|jD7RXDCrnSt)yPgfZ`#y*9o4=0(ckeTXsq&HBPh9PnMXP-&*FulR#>VA~p65B+`eJfTwz=_I1NJjhJL)bNgjvFab*FT<SSQEGkJYJQRss0TB^|;w2NUy8
@I1q?(KC#{tK^GSb%}{7nC&c*H};Dw5w{cuvm~yL7IMX0HJ@GY$_^>$vcvq=k_j8gt6~*eTA)xW>OkzZf(Yx1?KTp1levBevPBVWyN6s~%w5na(%Ef^TEg`&$>aW)s302cdv`_)yL9rVo%Tw2)irVr{Wu-t<NlATvw+vC=)(P)eGVaT=uQC<q(h`zLPC&kX%Ivj6hV}f
5CI7(DQQG$RJv0@x=T8x;ha6|{$~z;_ukJRpLovu?maVWt!F*Y-ZN{N^5Al9-D6(a6S7#pCkjQjz=ub{zq9B9uDT3`Qk7L&rBgJU_ApQJ-L#?64CWyjq&4VQP~VSurhQB**Rxd?+9q~zSR>f1C**us5GL`Dd`YBck^_=o`)UvOeh4-Zu-egh&!75-tN;O$`V#=H#O05D
@VaR+R%^SSS!mOq>QrKSvlTtH-JS{l0#y>2ePHQdsHcK5DLRuGqo1Qt9-wpQfi-hsVn4x&JL<=%ySH?&-3;$egr++VPUV(i#Nx!Tp=qnVf`R1tYxwGUd|)<yI$OUD<A;CwUV9hxC``XK=vXact$l7oW;hYmJzKYi13;bAFys9CJDPqk81D9y{UKZM=~{4tRz&zz`&<ee
R}=UZDytPZl!A=1!8WxgiMTVY^HzDwtkpy2svQ*;H0`voT>;-oLWVqKKD4dHm<N(5qMb=(y0SJC$tMfcb;i6zR{jZQF(*h#9vCgZ*d64`%FN}w7Sg;n4tUoW?Q>kNhKJ$$Gs4-%)%W>2><Ih6ZWj^7iGr85gnVr~!a&QQon2+-%tXUFb?01<=zI2jxJ^r;f7*e!8$q64
tb4Q?^P%|#mVQM34ilK`_8YkWW$kYd1`j2L{Kg8jBLj8T+l>C1qzboaGBo_JCLS2u8ojiHoEM{Y<wiJ`l=dh1x5wThf?Xzm;cDZ+`cI?YnoB(UtGN}vC7+mScDa3FFO#p1X>RS#_=?Jxpj&?XJg5i5E+tKvb1wN&7jlIkLEoRGp>{K&Ot#7NHhguTjA3N`;MAL>7IV3!
qhf+!y56(HWrwV=yJ2%fwZC!wkS}UQB4?0C;(6+-4Rw@WCK7a=<DXG~1wOSg?!@0F85V5EcedIXc_v#?(#`SNYOv?QXt+VB$^O9*)X%W6zFA>6N)6p?=h!?ZJ$|{x9wsL5*{_JjPxNQ5-w<~8nVe+&@#R;UX2#lqI@lhQZ*`#7v>!@A^9i0+PJZCpseDJ3Z89ET`h+!I
8`KY`2BCGeJyWA7{)P9IHT!gk$;mn;HFw0-7g(#)#q9t(1V8R5uCCN|JiJyoo;VsTN4auMZ1e~5a0T1UvuRC6*jPK}ank%A4z~9-r#S-Zl+)6v@oOmS!&=C+HuJPW5ZANhGkV9~!#mtA_4iCwah+1%fS;~LwGPp8;ARTgcnx0>tt`x?HvB?uX6di422*D9+%84!Uxq=9
m&B%~DWT`2vt%)4#JyoI?Yo*h(k<lg9%z~~Ak;zPv^8@n6Va0U_Lm#*itAu=M=*CM`J(|VkqZt^jyH>g2YAysSrGnd7sLGP$RK;v6oOxz4<mhj%u2-lC3XFXKOkqEBf5@~otmJrdTPgT3jQ-jm%*4{!0x}$rhMAH``Qi9ecy2j`6H}mf0nu?+J0?v>yJTpsc)`f`@VR~
71+2_UU`V7n;>{4eCY&Zeu3&eNxt51OUmuAs+pimw5g6K%bkZ~<sgf?6RcyUh5dyr&=yQ?EstYfNqO6jdo7a2HhIv;M8B?^nGr59oXnRPWW9~`x?tN2tk$P8&~+v;vvnNbjKk`8kkV$l%;%rF_}(oz@}JtyjFG0A*OZVV<dcdK$-%3^;ALl{{$#s*_il);YGeo3@8qF-
f`AHi`{{ba3^t;vU5AZ<pk<WFAP4+g&z&IaK4N3Mo|UrbJa=v@KR#4NTos{N`gYL6#&$MIiJkYdLXAMm7yisaGXF&7UtOscU{I^^+}+wJ++>=-U#8*Fr%;(Q@vIJ7)>rc>DVepUsUaVmd}g!u#k*33+2o*SSBb^FcU-4!!N-)a?cGG`2IjQ|d(T8?uGHr;f&VHeb8K~6
(l*f=GTWVC1(7QHv!|o@)MVBm4xW2ou?egog;}Tbg4p-&PQ^I&vP4U>TI#FdhD7R*+%*jvqP@1VBg5&e+&J=KV>}?6JOh)Hz!DDXzfuPr&mmoj&Ue76+VV5GbA|TQV;Z}^Jppq_gAX3|=U?)$KK<ct4d5l^Sg9LY5P#h(Wo%VD6XlY~cGpR8xNGFBFUe`k;XTP=*=0})
%d`x!d(pn5E$#0nwC<gttDX~0mg<C}zKQRbgh~BEUd@faK7*}a(Eeb?yK;<({LDmY2|E>Z{1s(f$5&u3gFdLqtlpNEpvc$EvN>7$sA`zj8n0eNqWqlKXkOGw8&=<SR4N7k_*Y#W2)81)@ZmJl73R@YKGk^I&weCt<K0Cik9O1aT%(Y-$7g?6cV^FZczPv0U)Sbz+QRh!
KEZqsy3VG|<t^4MKPvJfHaU-`$-{bd#lsfrEg1z%*kfJinjCPA)Z#2w#hre{?mN((t?=F7VIUQKcWuYf<6{x08_5ImIi8W6yjucoSI+k*a^1Ag`r4y;L6MejmmYs6p>u}7Z$^Slhrr``jA^(w1jkmX>!x?gHuBs*^!0zvlL;@v!6KzM{ux6gA0slyl9}(QtCs0@4;&|h
R5Ocp2&?i7-f~C(Mx{2FLpDDuFBSe!56(0h*4vQiEN1$6{qo8`fk-Hh|94{T3|>}*@4nLSP$BMw$8GG<9vk1#^d_qwkbLG>9j-V0Q(xEb`#9@Uf{gyaJ<rE0%fgthzJ9x}ug@?9elJsen9OictF(;ptJ(xRyQ&(a;mD6!%gG@32tCE;?hsR-GRtwk&)iHR{4{HR6brc%
6i>MOO-=W|>b);CvG4Vn5f9seD*Y5r?`oXBgZH#xPA^&0#NwW@xe76z!t?mRIQU;5FzPa1_onQ{s-@tigJEh-iLurG3|4GyA$k1-D8fJOOD*5=UnBAVt3**%P%jcYC&oY1NhQ!f4QSkwu{quNg%q@<^^CP-x4f+SReeHazpsVC(hI(RxZB_8P9M4V-dPxP4(wEm+1Dn+
KVwB#!1`T`xc%d=bOavKMrPZ*zJpF7VrsZ{MQJD2!7|r2HH)~)udK#*zP4>Kk^fcjP2hLY#P=Rm3vJShtEQ6z+&d-fl9!*l&P$salOgZs^m`>bq9;3=fAIP_;c$3OTB0j~*^j=NOdPE8r$u7>9=TH^?&))Uf6b4?Rh*5(s-z<4Y{3dC@Te`mqtKTc0W;4gRnZN7`B^{m
;w8I4zJV>5LAPJg?I6)<;w8O#>9Ia`2h$7RM=OEH3riGtW;Kt4Mh`$dS4qvi3C)WqO(rAU)b&JlZPa@qNsUIGX}a55_DiCD10H%x-5Iwc%<50SGRD_%Nza|q`sb91VMQ<T;XL@x5VBDMGQKcBx8EfTBYTFrI*$*Ql8^L05pzkZ+xD!+I_{g6Pi?fveJ7+&VAX%;Yhup<
Kk<Ja`?{|w!MQE4ghhO-4y>XW8s!md@B|e518;wX0?IEbbsFCGjJW<sd$ab}HMtord$fStLoSP6KbdiB^3?ArdZPF6Pj@2Tv6P&|N*{bXw=98G6+j)5&q4Y+vYq_zY6Uz3g+A9Sc+q)sMq<#vlj{(s2d%4P@aXlkLy_2Lly0Y&<sNs`b+LboxGF2I3*lgXlOEhVgAGy;
IqAi*)kUm#R^uvZH6;&s1mWHT{odBeWVA}K1$Xj4w!c;2@xk~vF%Ny6q)YhfE&Qdf%=hPfUNG`$=!XQb4!74e0y`H10WT1xtyrfI@rB7!-UKM+d0JPa^aAKV!Fx`u{{;R{s%~daB3}{I?R(whI^M#qM{$ovSpP8j>=JAAFP|&MUAwER#OM09f5D$LpjS?*i1iz3eDkJ>
_Zr`fKNTmwm#E7#f$va$%y(LdV!e}q$Jy|>rKq)1WYJS#TXHh^PbjLgSaB@M_qlz5zJdL7#R2j;OlX(SEwS~V#q);8zD~C5qIgZ+yOW2k!BgyTnP_;5UsmTXACY?=>&N~K=0a4QtLJr-Z}i8%SEJN7quz4rUbJW??XUm0{?99Q&$?r4t-F(Wj<>kFL6-GM!u;}Zx7=<Q
nY!nsIY5#_tlnF`kCv+#{Ux(H<adYER9E}GJt}y$7JeBSWC0D@Yw?JU=>HU`@Ev$)FYa?z-E**a<Q~@S1EV-c3{}OO3b1m^#dX5o;VTN<d|lPz8o&P+Y)_9};*c+{z$+@q#_(~RTQHf@L4VmFW;Ai67}i+>FS}+_1{q-i>lu?VgT(Rd8TyBR!t3H;0=(W;y}ys0ma&rC
@#~}7+xKwngeT7=Go96h;r;O4n2KSvd2HL-1L0#+6pfI^JkYWBL)%^A8w=0>SnByb;k&R=7noXM87h;-b*gnI%;NfvujS<~^K7ZE&uLj^UW%VA(iy=4^YYaksUFVaiY@hc__=-{1H+G{Il27;DACoPN7?QsvR0|vf$J*1ypR8%#p0*bJ*l{YwXXQ5zfp`}JBT|65ATQ1
Hr4g8vfROhXbB&Lb@d(d8-CYXPS})au8wf-#!@?Y1m?uWGB07|hfx6O<Sny7w#jHLlbcv|&m3#RC#sv>QrRZ;y(ag;Ey|!9%fTdOYfSVY%@}b78%}}|G?A({KmL)5NPAl!$VpWH3pDj_n%bn2?s(t__NA?aeyV{-WMe%>p$OaQ+HkSW9$b>*=7}vL9f-atIGc;D=WegT
t5O;dC0ZW#wU(Irkh#uuopWT8t*TqV_5JFeLMFxHDa?9X*uQc9O^?}IsEy>r)3R`Z?Hv?1Z<|agl>DsVzi_BxzN6fJF!;;xl<A`NBg>jenn?Qvd&8xA(YjuP<;^Vf!k--GZg@&^Qyt>52z9(4z5NMeS}I52T*I{j{`v*0@|$~VLX=dIsf@$zH*o4Ov8`Yyo410Z=7M~u
6NA8JFdKsjjyah5FrO&7DN!KgP|0Dp$Wime?_}%2*jB>jKOhJHPV{AhlTPxxXp%@f?%{OsLZ^OB43Tv-!q`&sK;p*yKn~qQJS-3^`>{t|G;|j|ZHt<kXrl^v^qZ0pb#qL1f>7IJt3I^@QO!wYw?7>@)z?8E2AUNY=iP(!cRMW{p!01%lLTAmhimK$8%5MLo8&UACZ4NI
3cpEacA<gR=r2U%Kl+;%!$TVCQrOZ)`w98uh&qq{(f6*M4Z|tGtm2|myGS*gLb{l@Z67;2>?9|H*{tR=?H+azm(|XK^ixbRecvqOr}dfbk1_-8x>?)d)kj$GwKkcacC}M{h4|6_{B{BNJ`z6e_7IoT$0+`-;anRPaXMILuDIQB#MEZuKU%ND)8^P0lHXiHm40lN$-5dO
N9_k-)<2Th)FT?s6Cu^)eRJL3^*f6efPt<)&{>c<(!9dztE5!qVfhPHa!&FF=ZKVHy4|?mN^xbLb$bBoX<WQ+r%B*z^fx62;41nh+GiR$_mT`UEyzTbWV?OhJ6ZkB-_L@1vn8qNVCSn1-<QH<uJX34UN$2@pchg=+n8fEyZkN7u<~#AQ&wb}?O}_f+h=K87|%1fOdPy%
xM@yo)zXAScND%;7>2zZ)QIb=xPfFcm*4J+-Y;`x2J_vmtxX*eCa0+=<7`}bX{4!S3WH(QwTWr3FVQJ^(HR**lT>_qFzC8NT@8YP_9bg{Q(gbnY~t!1pM#Cp_MK-2g$49GnC>LW3Qm2ky(A1zp@9#>1P|$Kn*;V4Us9Ti=B_`PofE`+Q;u@2oTvuZbMUr537t;dF0khy
Qat=Lgt5NF^I~8R%O#!35T~CVK$K>8%)=y>B4(?+uxZE$y+O%Cwvg1(&#=^2+FpB^8z``4DAfJZ7p6B&wwo9@StQu%-s@KaZ(P21ocsg)@lMP;@~>SKomU6yD%-`JmVrcgf2?#tQ^CaZ$`O5`t7RU%?HnU4f_ecpq?`Q&hPT9iNOp*=eCU+V96T-$Im%UuN-fi2LMySu
ZaEevl4>#Qg1WZ4erK1X;7Wt9S>Xta(JTcd1Kz)xmH!N1?_pY@!!w!f=)%BEv3X%@m;IYNMX%lWeI4Sk`c}tiWod`!<~6%v4TFPW`nl|nSprf`myE#<kZg(6H}OD^mimP@lxp~LOW0Nsou@6doH=e^=vy|u8h?Jl;9IVb*lc)xO1Xp{tiVj>fP-grG5NZ;X0Rh*B3Z&R
K~zv%Cfe$(K@@oHD(_Cf&*sW_EPqpXpn7NH9jDO-ZEPN6e0Kx41Em6)z;*a_eB&<a=m~kxRb|M)iv0>d{!(8?r;8X5e>!CsXdL}W-@s3H;RO}AM?cuSJO8slN5c-E*-@si$%kqVync=A-@iIF@SK0=AWD+L0DCg}?R+C0`Kt@wcT@X@2g1uSi|luBgkt306R?QRsD=Zq
ei^P+7X{QuV(bqf?hX_{9A8x;iD!qeKu1^6#PuP#$<Nc_C5OPAVt95NZDu3Fo@DiMy3D2{A}dLi(8ZOS9kzQA&vcisOkTK+>*hHREOWh#i*s-FZ^m8M)>rEG*t_$tF))m~u!W8Id=V5-9LARzb$cPK6!wr=wlP{Rv8W8yBjohFk`MOYLRW$onNj8^@WMLgJrwjYJXrmX
|Hr-qt+T4@6LnE{qaHHKCYV$a?m5o)d3m8pOjEGviv1&|h0ZriWTrO98d=oso-GCgjRwtDNqJ)Ps(efq*agcFzZ=0aUe{IaQ(wW%?G&hwRjzW?L!ft4Y}^%8JBC*@<C^#6SKG#Z68@^g?HO24Q(Hr`>q+y_4#E>A>nwR?GnwD*Q=%>Q{r){)qr&Yz=>y}ajDC8kuCBpO
bs2O8k&zkoa}DP91?X1A6f;qJnLO8oRczo-KUUPOVOyI=j>}cM5C2|hd&o-3;@983Iep~qa2t;p?|W%xb*HV-h*`=1DdBoaP<&Zj7ge2)HtZ$qxPLF*WaH>UGu|#Xl}%FfsTr-gh{wq`ExNBy;CN<iPvO9Kse2AOAIB2yn8|ZSUxjQK&41SbLDRuF4#Rzh$XJ-kZ{+Oj
vKM?EYueji<XgMgZZx05C*L<SgKGM-mefH~&0Kk1S16IMr{MM%eT!$fQv_~za}t!!VbEidf40<7T$O}G=9;}nevH;iIz<=39{1uEsTjc?yMdVQ3R{iB=c?QMCJ9V0_W7iHXA*do<TS0@!*Wn(@YC$%eOE&y5&UZ!cYXkV#;|(DObxO?HDb7od?jxae^YgaX(LH>PH+W9
cuLBd<&1HczkYnb%R5?KJ=(v($G2HAcL!Jf;u5ym!s@$P?fKEY<Ivq!!?2hP!q%s;Y-#-Xrfx$2_GL85Y%1-<TC^Y{3Thj_tH{3I#pHTxyXOQk<d<|(jc?!c`-@AG)m%N4>{wv{Iq3=NDiKK40>1J@4#%XFFYI0X@x0bRpH7GOy|j+8mC+CVm7n_xH_!YTmp9=7H(^$;
<6dJv^CoNJ`gl9Vy%Vqf6AfQj&e_jpn%xAlMVJDv&y~!yqs<$(s(BY=_?Byy)p7XF82zumw%aKa`z-yLuhD-A7UC*mxt@y2@XJc@%X8$}+Nj(tAmtP|Q#v?oaye{vnBHb)Om(|QHb`0`KM{Q4lG_z5r}V%2$?o}EH1-Ve&<h}3R<d$_asBIaGb7h?Fd;nXAJF@T7BLP5
=bMMH*@PhfK=Y+7W{%iZFs+jCi~aC7S8Fa&@ZZ@Q@z1UTZ;jZqc#-goJ(?C@%>V+q`4ndTANhSoStOSv16NDKf$Ni@cWAAkeRwHMW9I2l&22V-7-`J=_{|<0Tf0Sk1u0jJ{2o?*>35vE^A0C{9qhw+VMXqjTAbbUfK!K=-#4zlgRN!K$O!W^90>2LX8K7q=x{Rp*Cy9D
O%D({_Iyp~Rdwi3vAI1UuGiON(9Ch_?}@N=MDs@Oe}Jr<RXX7z-=JZhfUYHUgv>{C#52+O)f>SEX>Q!!mF_y!cVmh@y%XCd(^a2wy}R8RzdP#sCXD3{Yt%h2J?!h+mxLW0)LM+^yf%Pcgqi_8kVC&UZS|FTB4=!TY`0zEOyO3UDz#qwkN7i+A@|M1?A=+>7u@ryKcD+T
e}dVc!%O4JJ8}}PdKEPNOJDi7?deTpJaPkb8N>MV=m-#ewtip=VVl`f;q{XleSHqeuqqM0R&z>UrP_6(t-wm0^G^`Vz#%hn<u|cO9Af1$ahMpJy$y%|oS99OJ20cBrkDO|AKJp^XEchu_MX^2b(ZLN>*O+iTJBH*zE=QjaCNo}Y#<41mYfU`pH;fWI=LFm9mvz!;JR7O
Ug@tx)ODTP28-xsN}7}U-}CKQFN);Kw|%uX7iX!tZYg4T1#!EcQQzn8=Y6O2%Xm~y-&?CLdGx$~<vN?&S#XE);Av*L52u-@`+R?PeO+JZmBzA&XyzQ{cdI?XgVgtAbLVFtgCL9fU5r23Sp!{q0DMl&x+V2*DNd<-yVF}!g0!{q?cMgW{aXL4{T#c;DD=;X<NEu>V}0D&
^(Z{jS>-g>>gD%KxE0OE98&w5Ag-?ANoJUss9T7do{Im>fq9M9=FG443)dAlEf{>>7MAx}kzD2zb#EmTz(0C;zq$$PKVU^u`!k-G!QYQ`H9Y%}f7cXptwFE=*Z1si%_r{sYz*FZkNoGVrDeCPw0DqNmqxoj#6$J3Fk?`Qu^jbpLA&a|b}qOyR~w<ATI&qyga+S_Vk*bF
kJO)C=Q8q&tL)ZV^6NoV$69z;OYHlDJx!MWH%RsB<Dgq`O&aTZX@+ksV7vv5JAKnd+Oy8LiG#282aS(E+|pxkZ`U`zDl3$jEb%Tlv;!UypH<qd^})w%G6i(Lr8D6>Z%I^`C;FS17cqtPU)FCB7<m<M_?8)0!QU=3$Nt!G44$2qS<TYY=1sh#Cd$;Yru`t_UUc?7EbR6@
uV8I{c0Jf&GY^RR)bPDubzhuGF`t_JW)4|#C?4|CuksD@=SXc$T-B40WT|{0Gs(Si<X5wcocz@G!%o#uJU#UhS!kFHM_;!Enf`_4?8YC~`wAFySfgL$w}@sj>mr81vp=)B(Xma)(Qbdx5uGYule3;O%FoFxzvz!L&3pqtu1O5c<GL-Sf~{yKk~Qw?Ei7HjjKcDj<&m9A
#z@9}T<wH<@~+MCs(f%5A9sCDx9B*SSpz(5j(mnCkLd59-aaCX7&14|!DGo(#U!8RgsUYn!{A0>1;1GZzh41YEdl?`#A?3_=I4=Ju=bjg7#!VZmV`grN<kM*8Z@<uWFvUI#vH{nTG}_Hv&oN^{8>JfhM-4W&1sEHmd)lXkaRJ&nnScykR&kmnqarnWT#-6iNu}TtpkQ+
)$TCj7O<rD5tZ=X&M{|E%TJlpRXyOIwU9H~hI?40&+rvjy}A<UU0F8UN;1M8M==~>#EYb$4u@;FcN3XdRd<#zihI<>+k1ldf7z>MZ+K9C4vK_1+=(J7VD6L6|HfB)nmm%ut|R03VAXS*_+*GXTA2H~UX89I#yriddnK>tF=;`|f7D@oaTzYB<&WT${Zh`_tC2OePxuy$
ewaOG9O`5y>wK*p)a~ZEr7NVKnWjxyi6vO|itly%j<{!MU%?A5>M{G9F4R>ZQ4GI#6?XH$8LP+?V@wn2Df6PEVlvnP+5kTPd2mxYxNgVdcBf>45#52E+#{+E<Hf7Mpd?a@xTt|0{)GQNuyx3by}6%3*C+Da_6{~EC*Mj@Z1AHDl-~BaO`ylf1Shqd<Z)F}?Ff6$b_*Yo
k1J_WcyKM0*iIDZL{_<{7?aafu$`nhd2^<-wcfQiWS>7X`vBXyUg-(QMIVGA`gLM>Msn!~F}uP+VLJQ0Ehlc5;GaZ(01l-keid%}h?QDKjC2!MnI#`M*_i8<V<oPVF+1xdV%6bx0$(q)B|PdB%6OewANJLW@)))`j1gYe%_h=B5(Sg>vfTz}cw5$i5s$I(ApIiPY9h28
%zrQ{><gWXRlc-uX$td~yr%>F`}fmup7dzWz}GRT0p66>z_f{2YKm(zR`}iUov^9=BGGt9FA{1B8PDn$VYd6ZuIsm!8QpSQtD*Kfkc|eyji#cpzF{TZyR~@yaZl`%!PVY#XUAFf{=wXEoyi{NLG_o{k7M35#wOyMGnw@qI9x}t?o;BjJ9q2=lh~@i!#$h$o_gPaez*LI
<H_ncNsK@LQdV5oW|0>*k}T3&GME&mkV$Xn+B=ci>;bzTi+2@Q$2&jFW3}`~-MWsIN#rikyo^7oz<`nZmDWR93}tnG5Z7lVp12-e_ZX97CS$SvLC|L>-u`2dIHG`-4EBfVO)=XZL|(1yY$}rozjCK66#eCL#E+=V)o6r@G6|Hr3%BXQRnLIMS=7~Mj%3wS`||{@()SA@
V-0z#h=#HgtVw7}1V`-jpsncwwzaaZt8)(2$##E2xtV6t2htQSm<LoTZ&J$-($XZB^LCm%wxh&#flbZ-7Xb?&k*AVLVRhQW?KY1mNA+v@MxKQ?)qtQQZ03j)+6dlM(9~r`wxZh0n^uy}JcUIUlkDa_{BM_iTfeb4iNR1_`FE$OSfR5ZX=!rlK2W!!uV-{aT;+nMS_sCM
R|gw+V(@OvNcllWW1m-HV|fBgK1v20fyRh{Rk>>IU*omoWrBTX_kfATjq&gIL*G>+1Ce%H%fpA?mZhx1aPYqYG2R`2?`faMl(jd5mDu}vSV@Z$Z}0l^lk4DYWndAmUd<ZDG=)g{4lmzK7IUmQ(lbN1&m<+-orvgMOI~z)bJM~KGn-%Vwzc+~n90)3=CfnMhUU3xX|j=@
{$WLHFv@!7vds)GFD3hRk{qTYe)0w0W9@|3onccGUvas|4gH*Ta`kX;5ObyA1|sXY(>SRupX;YuN+ss3?ID?iqV`u=fJ)qqPkjtR)Yb>^!+$ljHEdoO@oG&+1dQ=a?HTOr4X%Ehf9m4lok7|^)SX<cLk`Ic)BFxZo=R-3u;XJIYggM<<7sEvZ@NkWV&V%>Zi<~`2Few9
O)hM=fYs|LiGrtI{W^vHh%DfqgDwPv3gWMeP@Q@F8T`^jYAG1y2-5;oJfug$LpH1CHFt>S$Y4!aEvP7O;Kh}tmg!-ap<J)niJI2@XhSXLS-;!k{ja|8wV)F-qfIc_#Grd3y!9rte1ILZ5a*v^q4Rjlckri+Fr>1u{(abWElPb#%wg$;?X8^xZ*Ubh&*@5g&##W#ACgv5
`N|2&;cIooRRBGxrTmVd+T_kjzEaG5%@O7{>%o`$W}&w6y~NyUfo@vJlqZMW*SfHc_O=(_8X(W?1hYnC`yaVIaMsuGNz3QvgLS9LDOurQUuzm)RcNx5uoq!ar)@*CPe#L7KJYu(_uvPYW2(wu=0m*TmF*jJvxoIP5PiLLV@&FIhZuhb?2+FOl9%gcA#(rp=eEhEtj-x-
PL`NTY>xnE+^LH{(Qa|^#kP!fmwm1obSjy9j~&l<XYuJC#N3bOP4nN*1h?nkDfpcHb`9z`8JgO4A95Y9j*>NMvMOh}qwAwo*)-7|ti}-O>`vU6qIw+5q%a-GS;gc{{e(GAfmyDw_g?QGi0?IqJKvPbKZ`Sd&(R$e)-82CE$@@hnn(?1lN9xRfjl+^G|5R$8KQfzT2DEq
qs%?B%Ub;Pm2JzI3z|S?7~`wYJLQ|32)ND)-C+)q;!YB}N;f%CDz1)qQJBXNnIs>}_o&Xi!BEuV2=Z588pGzku)9F@dob5y(g+r9<u|z&ZVa-&_D(@j<?|;`-e6^3qDyXJJ@;P2>JpICJ(DXbsWrds_BySWj3gU&WED2sX!8Z13uV4ZY65dm;@W~(aH6=H(Y3_&ez(3>
h<k6D)T_PIem8ft=4R$`<gtI(T@du@2PzHsBU%mXI1gGi(nLXH<NDHUlhS6jT^T&F*<?S+UBlH3mW{8qX#^f0$L}?A3jT#>T+gvU27D?LzjK|vFX89y<bd>bJ>KmykZln$`9?UzCNj^kdv5(huG@!1Sts)hKc8st!X;wQ@5DaEb?VVQxr%{>KlZ21^1<7$anCJqsE6Ds
9Y0Hs^5_n$sUvB8{bXZ4limDw8Hm}+W&s5UX?q=`OT#QW#>VcvGX5O4JH>xb6Zx9Ddtv^Sz@x4Be|$Lrv)xBdZYY1F;up(M6i5m8?Aeso9OkhdY=2@Thcw!B)r7WNa8rvAUpwHI|J6r|#7pk0tF7zyxI|;qo6OPe({Va{gFlD=5lUt$vz^F)e+7cy;`gmkP42D5iEsir
#pqzZTY@ZbNY6@r^S;RI(>v}NkW=nYea+{SzTa&Q=1~Dw?rM}}BiF<y3q;6h=H=>guY;5SsLNQP&AQ#3HSgHQL2rFmE|>;7RL8@(8p2h@`=@)l=jus2yI%K|&@+hZq<sfZa&=+q5p}=uyAD`5BmUi*yARjnu%vXd09`vrSHi$Q!hf^cgnG_ig0mkp&GaMlUv(If*bZi{
a+<5U<hroAXB`jJRs7B`?zG=eAoqT}wkp>7TZ=Ng6tV+LSCCOU&_2ZCf9guSs*IF_#RS?_uZ6Lvrvkq^?p>SpXXE0EtKFo&Bb(DN*Fc^-`Wbq*C6Ulg>f*6^$PfiltVwmc^kpP<^t!Bs`>h1Gdg&3f1NLxDVn-hOJyOQ+nsgo7W6%0sBjWCXJ~zlQZkOdFGD-}-*GlGs
d9$=P>v!5$18yTXxpF*x6ITBo7QZ0B*y&`x*8ku7MEhQTFF*(NeJ1Y^3y(A%S>~DVDz}ZhyyrWcyXT7s`P@=nk9K&92Cr$-!F^`PN?1WXEoK}l<}o#2$CqPSfj@`sV%b$dcU7_<;-QcI9)^9);i;wvrQCB2x0BGl3(byy7LlE-c?xvTVm?z(K9RNH*cQgn2%XpOf6td<
-($Eaxaar$Sao|@Z*z6`yw9m{7wuPlO^MogeMb2dk2wl+aBu216A^pWoh!<T?ay%Mj3xp2md5q4ic?3b>6<YF!uX~Fv)gEwaP2}^?o(9l4NYdgmJN)wrz~XDMTp$D_^%se(TnP8Bc#I@;-Er9Ex`N?<8yUX?=tElAby?TG#F4t>gb4=wzAMEfH+U>V|?wgcCfw8Zz#yE
dJ#N(Xlr4|Z*?1SJKeU@cg$n1(wB(73*P;~3Ln;r`VQG)IoR?RNHzn^Eri9pgA^Ndn7lA=$2}(LQMn83MYB=%x*g7@zWq+KnNwg|IxMi6jFo}hdz*D}XO0rVIEQOe{%axEok_%%WZib)!F!n1D=;g&X@-Z)B@%x|C6|1aI7k`cdJcA%q^7UzGg;*hx~YzA0wc1(V4LYB
Y&aiXlnb9(rZu&ZE+F>4h4W=ZLtpe2YmUGf6U!DNVGX%&H8$%h?%hMhh@XNfk=@BhFSVog&^uu!RA(2nPPegEcR+$_CQ8nt^}mo)DCJ4M8b&<RLnd<dH)N4@XM1zVG(03f+Tt&5Yg{d}^Zc!-KjHd^<h4~KP1wZN3cdxQ^GDCIzrmF^ps?;rIp2pgg_%vHeMin|jN1B5
D;TFwK7y^L(<ZE8Y3BD51Y870IaP2_EBFest>Et0HA-9SLQ`AT$7GDiY>Jv~dOfT!)4{DOjCzCq8uky4$`JCvKN?qm(#AG2h+%Y5_}xEttyF?dSAk3HgT<Wl@8N&fWA-c@$DNkkqMzAO`hxl9GbimyFrfvO$%U1ZMC6vH@&Q`Pm`A!P$Pu(Q?j*z!8{aGk1KsoJ7<--(
|7{~|Mih4fW5KLv;Rt-zJ-2XYXqKX(lE^We#9Sj*r-%7qQTKH{`DuL2brAPqOo<?;xu=uO9=v(A=FqobzfS)gMHBAQ4boP+nR&!-T+@(jSO!gfF1*309{Wxs=i$ja(QP;FBW++_h8u~|YBJfDlpDcfKJ#H15xi?AY6e@zmeEmq6aVNb&9#F`D6_E8cYc4}cD(zQCRf)#
y)Uuw6L>UTOA`~bz=^Rs690RuZQyh6Y0>ZI%ivK=QW<Cew6pQ(`f@GOb?Td|1GI={^m~Q25YsO})sb+`>G;bjUsYIOfcePZ1N?Ku?})QCIt`B;==b~V)ZyYP4^>CzOpdr~;bU6fuF)!XQ?Nl!g$3<LCZ26-_kzfA;1fCIsJsk^>3!?E37pU)#6U@~vJA|kg=vXWDaQKu
W~~*Cb6F=drb+lhL3<C?;&$ABEj=`|)U)}`L$iXYs%{ozt6{R+_Ow?_B6Hk)EW5<Lm};YsZAZTsGalEw4i7nlt#g>E{8u4-HjnIa{gS1>`~~I|mnd<4%(iP}nA-O)y%D`7qP-Rh4x$oMz%7cxlWGuoE%Dn;u!JSB+==*nIT(0K`O#O4t_x07v`w*?Qvj~JLp)i^I_*FW
3?u4CYai~gRVwOx%y+UGZFB3nn0eAms~Rh-VAZ#5d(CbKYiG0B3<SsG`aZU9CvE^UyF&#1?0e{zCCjV>@iWQ{yfuTgX6#FBeURs>CNkHx3km|g5NUlaqgtkbtDqfr)^$NM_=KwK3;K=QsYIsR4j(Lp56#E>VA<f{THP-#$rP@_-x;FfjJhXn-^$1Mgkc;5r4M$xV=F~W
GK0dcrj}Wz8H2<TPt0e!!KTvqW(+#@ihdw&KW{eQr!j}Dl3_4{ab$&PS4o+_S9g`wiJ9`gf>tZ74ksTji!`Y@XrEi7U0_2O!l>|m%s89C%rlKle{{iLwzRDR$~3|sWBhy5a`^H>JlE>mrZ{)ILPmYe%y#?T%IV>nQ}|pr`GwfKYCi#)N02SH;{ADTgvn>d<CSAbs^10G
gYUIjxKy*6Hd4V{Ro8#&k-AKlQg+$n;_4gJgjp<w=}Z9uQ;0iL?D{ny$Np<%4JhzPPLP>@*W=jHos8;>ozCg;pn){7+srRS+e7BM(@v8of!j;%xZ1li%5{yzU*D5vQWkVu4135)gkFbteoPF`(R?W41Tp}d{{${nu-(XOOQeAjvrv|6UAt6EnreE)uD5|qz{`>u>$z(>
f4Y7L__>PQ@Kh(e^Mr7VF|fgdL~uiKZ|gqA(pFv9tGIB^3pSl;3U;jEj$2(9L45s$76lbPG8fE684}cxUu_-}dn)~vQ^{n567Yvr+T3^Z-USD4z)YHh6r)*(*5Z^*W-{QXz9!KUblnOv(>e6<&uEH+y43t67j0u(+s=!q7Ipz;>ihoSPw@CBc*zd3|5-BkNj!2pKGag&
Uhhv?^DHR#gCK4<c^92JLl@#{`6M?CVl8vp1~ZM(Dq%T2CuwDj<O{diQSzDn9_=UoZDxFNZ(7|swc_|o4x)K5xHlA3{gb@36Si?ptBTWwTd~10bteG7kmt4&h;Rs|K3UW2HtSA954Ar?Xg?3y2UToCYyIv4ckUuCe&S9V{Q;76lNItQc;rrteGbq17hYeOXg&a+uIW!O
A3>3A0GqCWcU8#Qv&fTiOkLJ(u=FrJw2(Q3+6?VTBmQihtC5q_*G4@>ww}j|Hiqf-BZ|ji1$PFfBHCiU?#2^`p|Z~r2Q$gz3v@MEuqk<aoBSlt$Svc=ot{plt)aE&?L7H!e?kJh^OmnM8bv-FVtV6;`Fwx0)>=|rWp4L|E44UfoEo$}he!O)`W1vjxK1^nf#Rp|`?cD}
K1N^t2?u=xr6yjdL}HgXekZZpr&)|l+yGDdSXW6qJbON97Qn~45^2X_%STwH^0GwkNd%eB`M`DQj}KG^(Z}FteZcE><_MfFldtcQz-v^u1LX~I=N1m&_aDNz){-gQ-f~y#F$;NmHtU}UUgEITofb^UzunWEnOr$Hk(f`uL76p??r7jIz><WF$h{MH?~~p7pJ0A5WUncB
=mXtj59?^IoR`(_i*54|3vc?msh6}eF}0R#n;abZ1a(kcTj(R(M<;-@>CGnjhm}2Sjxo~MzHx5%zf&(4@s!Wu8i|Ouwps#9w*ePEL{)6(Z|;=P5zsy%O2&0FuEIKIV*Fo{MQ`XqBJzRX8TN*@GmTu27qC$L_>+k{$>4S+Tw^pY*YuU~x>q(!H@z*jxW~K9_pbE7HxH7>
W@Dw<*tjT|;VQNc(@&(QUeIM)S65;6zMy7BsUh|J`O|1$Gw6)()-L#-+a13Mbs4Qc5U(HM`^~Xf8Z=CV@6=Wgj@Jg%bz1fs_By4mJN+4W{kQ0b38=EqiHf>1K+E`N^6D!YKl4>YLUnd@Gbu;*oyWIEX@7jev5DiXLjf%Qr?1d)9UUKX#o6S&N%&KKq9C=nuF46q(@5|z
qc+q3^j$oV>#^R%X6_7_tFxJqHK@S%n!pGa5;c)Bh<J8y=T|b126*2IG+=4?QgL$DRkTMPW|Ntio~gOuxLxHFe?BYrgqEuh6VF%eP0YVjfuiT}g_8LH08nxno{*KRXC-FW`^rxi%a$eL8_F;8o4Srr4cs$J=GjKv*^lpZwRJUjV(lB-11Z{{D2s-(KO+BTV%8~T3Z6fP
T#%aejD&GF!OHHLYk4A|vOiz^2whPK>o@1R(cu4Otk;}-?Z96;yk4KsKV6OSCv2|cS9$S^%VbUW>?ab2x0ZVzWW`!~TyCnH{K>>LSfLpA80@R9R`C0J`ha?c<x4PN7`b)&>t{c4e9txax5wara#wL2Z;J;e{DCD7S;qm^fNk$`#bq#`bl^cXyl0X>0s5W(2(zpLLiN%r
`1d&-0p1-Wt_J$2Z?R7(-5#k&zJFF`=KDmi_zFW$QCu};0y#f|{Nj*dHFtPPPH74nWe2xjYJX<)Im~_@Kg~^qxYM5xeXpn!uTLhb?<N#OOs4Sf86scTEewd<A~KbD$qD0JjO|j$58}F#C1vH`C2K^%&c>rz=WBgbWPUz%6U3g6HfsrXw10hm&0Wu_yjT7?NeVc{4gVga
7<joH{#6>UbA4h;fpWQ|f$YcktD+q9!dM66C2pVZGvDR$s(ww371k5rZ#KF0df!iM47jdVi5UHP{_Z-)#W;?mu1>}r=DeC~rp8}ukm=?Ub%Vg^l_22&Uwy`n?=I{&nuyFT8$pTX_((4Q{3nqAx@bN19odr*VfTDZxU#U_ba>NMSjHgkw@q84Yqqi8yRhM#to~d4bDi8W
h7mPo?YnU0#^kZyau`e;_rL4A8sg9VK4llnnLMhx-dU%x_$hU{ehKmV%;o`khl%UW)dlNU1P5JDu&Y|jE5y>iYk4cYFg*y@!0)e<*XP#a_#If{qb(9Ezs=R%JDCrBCixM69RrrS8u!IyIi8WmcjueocbO#Sv$x?-S<%mbf$?ZfqGgA!`G4wH$M;MnF@EEo!zJ}+x=!mM
UnR09O8P$RYpnKFch1xGk1LH`&ywFSF~@j}Viwunb?CV0pEy<q)i-0E4`QyoTCOK$NX#DdrcEZx$S(`|WNlqTcI<%vEY#Re8|}sQ*?ohVxT@26d>!^Tu@%ghxjgsJmTxkq=U6Qx+~Wyrl1Q=#`=w{hnjotUBBtt~aH*{bcW6oms%L+&yFr~+dW`64fyL*cJCEs7azF}v
rX{L!zdVuMk_De>O;&w~uN8$89^%d)@Usi7bXuvPOKnsA&}4;~#>8}uTp2SKXUb2^9JW!?)a=F|OA(82m}7A3emV>d`jvho`$3#I=CD>XyYS;FAjutHh4!xY!~@cU50$|D+xX}<+dWK1EY{a7c4_c;WK+o#l(Bh;wZC<>L<YC5s}uLRJO{V7DwzYVv{k3-_sq?`?~V%^
KlWW{+p}IDvtrxTb@jT+=!ePyNg2emOSF41SymX8KBlH*2%m-r?IZkrK=_S5u`RTPoUkRe9(-qm4mWQ}G-Dg67h&qtOmDl%RVF3!8{v@?ZF-Yb^66LjcXhm^0a4pVdfI7W>fk!8;Wk-oM6fKZXj7W^O;MZGUe%{2jcy8#+S$^PH7O2<oS+R%FMZ40Kvk{7FT0`!T^C$e
W4VreA$469RG3yexd>k0(oVA2&J4F`R@SSP{9wB3s)!h!Efs^p_+~EMW#`C2$!4GFmzv3xBxSpEBE`**=De9@PZQ^vh~3tpQAhh3>Z}8rU=zxByACkd@V_&5HJNs<?W+Ck@3PSjh?$S=hDkY)v9?y!VKyD3J0C97^(LXM$0~Pp`GB>kWcQe6Sfr-eOSHJNAjk0j^ZGru
TdQu*c3XSemJ(Mrb35p<P+LVeAzP>vGwvk#W_}g~JA--lhE}#SZ3a^dOd3XZoG2H>y(gNXZ`*+|3CFKq!U{^mxfXMsw&09=qwqq$unq}aj{RCX!EWaHT~R4)SzBBxgwJHOS*c@9dAwn;Br@NleW#eSwh>Bw8`df(UrH<62JZ46%AtWQ!;|Y^`(I_LO(QeGgLC@1ZEicm
1d7Re{9u%O+a;I7jo{jm@H4y8X5_QG?5?o6{SGhL#dwQJD*WQGjg(g~@}9)<WDw+*d}2Oyrxb!18SZn+Gd$*{PGW8``YpMsq5R-#r)!{XZ4yauI!Z&$X!?Sm27Q}4@^?*Vas|hNEoOnFHNWV1nPSGsS?l_!)JEASG*hfWExV58@k|<+lSBC3G8AU;kUWwP4EqjMQB(qR
hivi$&wdwHmfWP5HujaY1Fc&bS7&2Q_*gQVdp53KvmK<G-Z!=69lZyF7qa`q5ysd(DB)v_-<_*3N9-LW($|3JhgrqnRLmn3`Wbm(<Jd_krVq_{tzrx4UE9b!m4znS?vzz_WY9JU^*i&q9I^wYHjy_BM&Ax^Tlu;++gv@0I_#szY)iPSk?zJ-F0Thi|IrqZ-1Z%JE*938
U%q1Qo8*T5%N#d5^`xyKC+!ql!p<U%=Q6{z9$3^_4%i{~bIq@7?HS)aRAhs$L$72p&*5#+Sgo@(b0;x^e{C!NK8$fhf%9Ehml0Y>f3O2&u4!zNfNGUZ8uKfPJP6NfX7uo0TZP<S+%z;7?Jj?={t0}1AGURU%}44`I8GZf<j-*bit<ucuolb7k-O~$S5XD7{7U{bF?Ngn
!_E(T*wMC>8AVJ++kDa$#!}Z5(GB4W7(rh&(l9VGow!<eFYu3iZpWm|2Pud7ecQju4Ku(DL_a@4Yjm~~(YPt$7a7f5nPPu1Rivy*XZnXDYzY(EGG>t7$aQ*~NxH|}47cg~L5#In(^da_0@sKlZ{!1wzJc@nXxuL9Iz(Mf*%$63pO(jCW@rn({k`5n;iopem_z)q9C4D#
ww6gI1hYrkpS6g|ZgP;j3Zb6e{)C(AcFlK{!9;XxMt)m+u-fNPdgJivsaiqbv|S}4*rbj4y98Cp6u&ZyJ)nA9-C-xNzI*kvFl)qicLK)r(dEHH@>?i*joXQ1@#tsjIx)p3n>7YMBIQ#ovY2S7B4Z_oc9D^+bOWspZn^#i`<-HEwMxogcDDV%UJUEl0s5I81}{A9s`KhL
IbiBZZT|!)89eD3ia$b1>q;VN1M?XHqHh4P_JfJ8%kFw2J3BaC%G`2qL*zs4rcG^5--%>~+%@H3#pTRSX`*|yJvcqUY_h+CuTHyM=6A08;oIcYE+Et^82LwV)u(z@TcY#~C^-ezy2YQ)7z6LQrTe6d9smcf;T@IS`)oNWm%{IKw@fhiw4-Ti3Q8ltFCoI~@Mny41=e(@
(qDkt3#16j$nAZe${ID7KgcUH`2J_`g2ra6y^J3p)u&+r(;uyvO19eN@~vjpGNyy3(g%Eds;mr~`g03!NIbtsB%}W`RNvxm(@|X=!K>ey?Ra%n*i*@Pkg+o(zXU%{Av4S@O^I&#2IMbnTrZ-MjPbm@g+5wk7uwBo+f)mjK6RB>Q}`Y-QEmsS?>1T)UwmK>V)ZYjIUeS^
2d=?~bNbBGT$9KsJa>QiFZ#5JlrYDokKJS!N`JcszgZ)1+kapq3mJbxuKWUQxkRRa<<GO71L^j&9@q4RZAwl{C)T<Xi||j@aJcqFJGMr(24LqHR{w&IL(P3GolMp6M-!t%q?(yQT)*$13dHzb?YB_~k3qGfvK;(z-4c?5LFe$7$C}ums9ECcXpfijT2&KhE8S@Jf>D3S
9b22b)-_+~Xe`-GkJ~Zwy)6+e0z>cn=Wnj#i+j^s21T=2d!d3?qY-i&cP1sVY(i14CfW|LN_oJba%4QWBdUQcH}9CqwiY_NCd#+6Jj0TkQFzboCo;+QvZLV1#@Aj=;_D|o_a}~Ahp2dx1~j^-L+v?ThDsPK?%Y97RK;<aPZ#N=1!2{_QCv<l6eo9Fan;Q<(%!Ni^`IRK
PWBUH#(8D&!q?|<pZtIktYa+q;6rWYduFrW_LFaAH!+t{euuBO0WWso{~h5iEA*he&v@qPLc2?^$vW9>*2#UZDT|vWT8<2={;7tmwwjoKC-nPh?vNus!mjQtOcyDD&PpxriF`Y8d%qLI(>tON_ra4+kP~Lg6WdL$*`3;)Y&-_PX(;P#5tCV8$zOhdzw2M05<57y@&a3@
B?@-n`JF-gm9W`_Fy(B%`lCCu{R=*uLFU0NUFE>4VA6h&{yeBtz$`(5_tx?@S~uc#RlK5fC;Qa*v~nl3T;FK7OW+(#_6KJF1YAxA)9)|SK%DJbjOa@Pds)xy*4njl&378P2$Hvu8nCA6vVj#Fjb<1J3jgrB{%QiQlLify7`|{5J7-1>W&)Q!_2*r(u%f%k`^UkpBwAKS
Fvqr1K-!sPewE);qbW=$-)pWYxoIi<DFY1QxNf)q)h7|wCW7qZx<^0N9$Y&I?9o-RPAS{Pbpwh-TYXLJw|38%^-t|5i($w|@mII&U?$$3&Lkmba?57Bjog3Rwg<t@>kdxVKSN3Q`g~1Nzvm*I{LLNSlTY9hSD3{(uJ?j${Stm&1#f8Ke}4kK<rHcO5GBg2vqQm+D&}Jl
v6in-8+(E|j^AID#GjnaAx%NYwC?>I7IB>fX2R<CVzXlMJDB~9Jnwojrh^m0EQyX>{5fpPXe!&3>mS22E^7y0tHAxw`cq$teHDuMaJZ!6dSAyyf4Yn|UfW>n?5y2Dth9z0KCSJ@J?HR{?u=zRC{cq9@uRB)<e&d+2f3zcT@>wIf4(x}fAyc;DVrz0%5iC~^|wF$GM@k6
M@BHPGPfQDvH4%%Qvr$Nciz9!U(jDYbSF${haMpBjpftdqYm5?xY)Bhu`Be{pH^~s5qsV;7ifKk{O}cs_yx00!nYhJ{t1Mdg9o+q&;G8!=ChL<i<kze(hqbFYUTsUX(qZp;;;8ciQm!aP9HftMBt-;gZP)=xL5J_e_-V2xnend$<@<$-IE)jUpEn3naDWT;RLHREvr%w
#hwtHZcYApqVvo*ub)3yzYp@6KerRlSDLv5M=y)5H~RgEXSiR4M47rW8x2wu`?Qo9tmiY(?}pYQx?2#f_nGlXP-zqh))1WP1X9TB6LOJ$r?u<1?Vgaj_Y8&ndBt1Y^II@tI=-0)f12sn-aRFB^~%zc{nwM#cAyr2Cf<_~VGFdS{-`Ih#atb2<aPBf_jLQI#_l#f!RXV2
WKq7)TN2h_9e6(rZc`Q8Ze?X$-}ej5EVV!F)*lZZt@U*STKfeN{ulS3pc%-Sf&AB>EB3@xJnr*QT{l$s#vuwk%fc1X`F<F;^h@6>rZH==i1;ml*F;G_)+Y|**r%>`K{9b%V6d)%*}1+po&3Hc<1G;9bq)GxUt`FfdWhia?tV$Z&r|q_d-nH0e-+o$uo0Om3Pf8&=J-(D
39XOtu;1~B*4Xc{=Fon6M^C+e{`TK4rg&tA8|v!VNBU~2FZ90em(<+%u37;`oFwM=`Dao8aL1;^ntOX+lvut>ByVCgW5AxtVEifRh8~&`_gGA4uDj8?XV&%1ODV<r&y}QF)XWjr*P}Vu^+Z1w_olNES+*RpTZlU!!%JKpiS_tm8X_V;e{T4_h9}fL1$SLMufc*>*ensd
!aFF)*19ITYv}d@b+dP6kKHQg$gSz|g#&2OMQG!snoo1u;f(quSIsW2qwfm+1U8(R?DG%~a6>Q1K=9%j+^elDVl){dql3j}Z*&J#c7M$hY_m0qsgBYZeSBQkqS7+)xuRwgx#5KD1Xn&pd%EZ6A4)0m*EJ%35+nW-j^<9A97hMA)>ppMV?yw+pY0n_D9*@Wzs{4RHm4~O
><0CV>qH{9A3obi`s+8awUK1_hqjxpmqIYc0obezE7n$AMW*r0eF>iX2AuV_*7Um!w}V1aZb!a!2w$2B(kN^nZk274#^lukVQTHFyUcR=)ZVmHiHEPSfjimvp3D#5Lf;M{Cys$HwbPPZ;Z3=1vrB!ye=nPPQ~rX94%7^8by;I^xgg?F#EO`>lFUr9BQ<G|8<ut%ecoJ$
*gs*d<+P&dp+9k_T`<n9l1rC>&heOw>$1|0>#UM`phZ3Ic2GCMK%3(Y?a)XyWE5;@uTBdZMIM2J&60$y&t5rd?n{i+H+`(zgEHARG|yzEZKa38+Hw)wS0{t?k~Y|*6ujj<9S8$B2D5ug-uy*x`ugkT#XZ}Yfe#ebrS^ecYR(vEvn$#(*dH#@L#$sdSXx&7C(MRb=Y%=Y
hoULXIqPZ>4v_OEgJ~&hQ^Tm{X=&XV8rWh|(5DEwzlOLy-nEG#cN*llt|GP%Xs^fxI!nr<5fl2HFj$)f5fO*c89l>ji+Z=6JubB*Tegz+<mHy2Q!W(yb{kK=lIL~<X!yh)0C(M+^?y+xw_(`xwL4t!Az3=3R5#zF$j+17KlJascI(%6CL`!<TEN0b#w?TT5=UQ}x%{S@
-yhbJSX+kj+wE#k=uj<zmOrengXd}@y(dg>xuiGMVFB?$`4n=>)-VI)Pf2KIn@2Lo_S2Fkk8P%Xq%FAKSN^s;(Ss#y6ntd8DJR|ZAa@$(_7ccWqUK}UkSrSw61%EVfeZodx`v0$71_$SD+d#T)IojuJEooeiU?5s*^YPhr-Q5Hun&!^#rMLWae5!7*v^cAVcgXMpm0&R
Yj!eZcGDgExvEwMoJ>!aTCbT+{Ghi!my4#W8KJ*0=3%z1er4QQk@~t>qiq(jV-&nN%1lFrP0*`SEi7yr+T<oFs%{h+IVIev4QuyTnA!YHoTq`!9zsK1aOa}UDfue+LED9obZU@5e<W*{)3N3ovzaTE(nxcWRoQ8mnX-D(Jhz|1T_#FO(@8g&6j(C1{4ITS7#wLF9yGzn
mesZTkG>5`HbZkIBA?{3y};wXnp+PCCG>MM-W*1yB*xbn8OS!={w$M%B6`fW$4Wcw6q^HdiUUT3cA}oMU9~-)yB+L0>EDSw<ezO|?sTr5fc%+R-!rZ^_?4K(L4P|%AK8I=4>sD})G#-+rJZ44Vap`u4QXj-nxUqq*47p_m-96^Nnn14SHzQ>b`C7sai5d$?&P5L`{ai!
ZZ|LED`_v;lBS&fD99LoV&>X%(%PnHCHtEutmsVe;V5~emaT*`dTNtsK9dk#U6mZ{o<N@?cTK^1i#@Xy*5BoJS3~(Z47rqkjS4Nnsx*yBVh@|mW`$0$2eHI>{Pwo}4Sv|ojy0X70X#Ol&a!`tVa*TPoUC&V(@$O3lAds_0~+Bg8zu!+@9255_yqk*Dw`8h-42qEH5x_t
p_Ym)jg1dm$A%V>;V;2|I?D=~Kpfl+7vmWn>?7;?O#h_qL3m>dpixem>|l22d(K9Rd#{ny_l~Lp5;tW$Rs4yInMB=fX%<nzei?Q$|LCvUK-;42R@u4Q(|!UnUX~;H(|Q>qx6Nfdq?pMmOUM>~kW1r8?AZv{!Q?%B<{hjspWHr^+4fbZf(n3s`GUCik=bF|n&ozciDbR!
!C4~lutVgsZu-DhW}Yd7tM(@>R15n&f<M=ipX8W7yWsX)y(9U-YFDjq2})!<*)_k+mpU@no`ZYGmoIG~QLaKCt5bp%&1Slx?;h(iaOb6c2WD`LyWH0p`N+8QsLxPkuCHM1erMN{Gy_px4*hqQvDem-WR$+*DxhBAeuc5h5lLm5k^3I7K2OBe^~eh@y7}iN*UZ(Opz&9d
E9fNE@V5>i>^JCI$2y(zO#@EcK~E%u%~XLCKLq!h`Yz)8Z6dv(ImzYuBG$rcmf8=|UMX~}%}*{UgP%u8eR#tj``o5eV~&KgwRx~ddXUYF`sV|Y@W2#)$NE05vjof<0-|0Z+P4rX%kUOg?eu}>32*3bX%~(Ro8bj_!XY|amV+$rwB90_;xZVDdbQ4A#wBfcv%st~=Jn|y
*Pkm2HsMs&GkXu*o(BJQyVv^h{a<`%?1ON&`dU>6!ye~qI_+btna=RFR3@uw&u`bs*C0zxzq2PR9Ce=E;Hy`^@VoLeFpFzMS!TbN+_CcM`11*Oq8L0sue)se;3l^D89&dc9r)=By9@>7dROOzxfCFNnq#33ddl9C39{GZl4>HpYp$zdc>{LoI;3S|w%vS<&l>Qn_GAZg
m+X?sShktWvJs{mn3Kr76)uDQjY9ACA;+bajWFB0=*lRQO>&vSWc?ia$~X-XpEXJfx<-lXa_P>rom97H(mi>)#d;iaRdrD$tFTC4jnY)|l93$Kq1IKyTMSPA1X@-HeeRQ87OATm-cQP!XRMO=ch7F;&mFKOq2C2@L{rLEX0#k#b=5P?-|*F{zGvttzWamg;RzR-2V2Zf
zFnYO;8WSSM}D)L)z7TEB$Bbzm3K^RUt#g}LX!I~T}jFC*~w@kdtg!{7|{d#B!_gu<8I;QQSur0>ttM~>inpLl#F<tWHnn+QAzcCdsA=2lFs5aBf!4c-s8q=HDMLAiHmN_%=TiH_5AFHe=e5E6lFYz@WZ39j`-mAF8rgDt}_3^Qcvl8v)8zDPm}c@$wmYXmm=ng4D!`b
-@y0W`_7`0Rosb`6wGEPDtI$I?lJ3>4u&^cKY@Qfka*@>aU<)7&W(TpeFe+Dtcl?qtuz^<e+&b^Yno%tPKd7Q#>KDeSC*8#kPVdnmlbmTecnNZ*Tagbr4`;(NydSG$-$bXjE(P@TC!Hg5=FnMJDpJ7{HYu99as5cDt<Z(1r*23m1S1_(@FP?Cb{2rkwWhKKJDqa!(nxu
!0O_G6XhCllhRje+NOiS#MAaB3S@@H*k!uF?3Btd_ltHKyeb|Tw@1o@N#wO4w!gW{!ts5_^e9$HxW{iGN(yPl>R(V-)9ojats^XLfu6P3r7H|%Blxrjj@}2Qk&`%?Z<~Voj)@F`ua-5<$nFDQ*M|vSpVD%*XA=8!Ay*w+0)w*1Y;4{TWw;p6X=IMue3A^6QeXa%5-8S%
*geFi1ND2EBWuDo;C2x*WdYcG6eBYJ4U+nf)UJZGRo4?Tqqt`qNxij8;io0gbSLrF16oYnvyO={!|%DSt0qxbrt4(adBRjOhs^gd#q&}SZTM2odwm-5y1!MluYmQ)U){YAKjW)NKGbgL<lc<msf9P>icQRzx)Kv_nla3E9GvziSZYTw<Ppr^JJT3$bsf|jCjZ!aR(wU{
xLn!wXfz(DUy=>ZkkKN=oj7|!M!O2LZipw%U_{&D>+_9T*RSv-YCDPf*^ZIlQ6-D9$8eZZGFZaTjAggq-yW;4V;FsmU#*0`QfnIdo3XpSYneQ^xCC=5hrdt7i^}4)$%)!Gq%|WugEHC)bDM`YNF2Bx&+pk2+Cp=fWM-GfR#uNa0~W`har)PHX5ERhO(%tX-Q;8NkP76@
N@(Uz+F!GSaPwG$t|-?p7{@rWXLVwKuH0dc-|7wfi^&4QwXs`__&q1?EmcClM^OD4r(49tzgn2zZB<u|C_9l|4g6Wg6_b&pT43{0jPbD!#)s3&2zPqJxc6CE$l-6BC$<UJYJ=y+_Gfojb$xH$4y`1<o|pKyCJvR-phPdIi;4}}m>HyIjh>@2GNRy`qXoK1d%joH?PBBq
$N5uk<A}~HVC_`zKgMU7Xn*e7a((M7UY+;3;2J+YtgG;$9U5!@0CoG5Ue?~eE?8$gIj!_22PM$!njT(UOYXrxH^Vb;Xjc8Ny1MwcFfLcd_>*jTnA<(B_&!`G2kZ4%m+NR|T#m>J#O;#p>rb=Bkw)t3=jR6vuj;#Kz^6pu3iBT0?twb~@A+`xk<|F7h7R#k!K7T@jkCV<
XF1;w{Te#qDEiv%kX@>-LkJ2C)#~0-W<~7|$8sr{buB#!0@XFsUiVjxjj+I<%60V+-A=m;%p{+GO6g9EI(8Jri0-J{AzPg_DFh!1iMnY0i<$LgRl0*j(=;y#^Rqmbi*Se)Hd2F_(XZYoc7_M;oqnQVk}i~5W|-8s#bHAS8FMaiPn%s=;NKYkZBVI*-(PmhcMVL820ozf
RKDvB|Co`vo$}9^$#HehUSrHzDP%gxG&?{y1_k5X;kreGb@=c{CIYTfoA{||TQinK<m44PRxLkS=(_LfFFMGbkHpH`!1Kk-?KE+?9e!0?)}c6Va{pV}FX&;rn$5vQoucna-{@Zh_tvp3pSl%hmP_#4kIfb-E~90E9V=6P?d`&%*tNHw*3xFCKdpBNEKcd;+SRH(4I<tq
>lY%+hGws{4mSl&b%P$4n?c9OZ@9)G?0Z8#x7kcQO-?5GK(E=8_E%j)2HDO(N#rfKXFPw3@iv_G6!D&k9GgoHYDV&BLRdy_6jwb>1Wr7VNxCV_t$6|zyS9kVZ&HSNrGhDK?h?gQH8-4T51DYSj?@u$fUR#PgC6itGGRv$Zl|vo=g_wUT<Zng@3};gG3!c2GTmVJmcaZF
t}>a(D*xzDF%i<s%$Lt>RxN7snA!GF7-`D}t#ys<Lq1;t!*M4UrVwM_f(Y^Suv{WKo`BL_bg87#MR?dF@N+**_aFV(?fBJq?Ym)H@?T|Bmsx*@M`nts8j+R=Ma9}nI!SZsG;>zt1j&N;(a5gqlj>vg%PE_{SKG=U4T$;<x|6(z#)j{@i0Gv&Or+Mu(kaLug~7v_QV+e}
fZTUVyO??~o;4<;`6FUtOg?f%E#iI;cY0xSqLaQNGgp8KRnoUX{Waoh-{mt;^mDj+FYqCmj6zY?^wm1{N?bEbR}xjzv3pf*gGb(xb#|UCHSK~y!EZqUILQ+tx1lW+zN-<Yfy~k?CWCEZM#AxigKFvIjNM|beVZA5N^W|le`tFB$j%kFXR@GK!g?&i%PX7OV9USS9~LqY
_I(pwH!mozzl0-ALD_6d1!L^H@bK?J)gE|ddU!xVB0dV`m;j9!*JOb0&kdtlmv?-PdH3XDl#Yx!L|l%99poU+8nRXiG$)?cP8;IWi6p;%9Gs7yXpiY*Q`v0Od|C`XHuV1xbtdpWRp0wx`*W|EOqqww^Gt}$L!>Clm^m_+F-0M%%wJT7W<w~Fq$p&TIkU)^%yZ^@&tCuc
+E>5-t5?OnpU*k_ti9H=o@bxE*TQ1A#MF6h8H;`x>OOFVxJxVSe~x&VCTApKH0?mlXTXtj+Ck6yEGU&c;K(95=MOOBE-snYAv5=t_k2g9`@Y2a8QRkC)zQ(XT0JVOzk_&F@t}EH*SCYMjv@BS!JfVeJ92ku3BL)2en^XJ7qIFgwz}#I$)M=I{^fu69kiM+=DWak4rwi(
bh#hs5Bo1%H9Wo*Sv`yFkPlpO|BJt;M`Q|i&c|F<1>Fmv%6jW)pHDx4Yi5??<dnI1cOAJ*o_j7-)LhNqUX$k9%OzsvD6Xa+aMg9b&hRz$C@9>XXU!lrb({V}Y)*lpci?JvLf{Xz%u=7vq=m=c@soWKS57myOS&$xq_nZxH#!S%NG9prd}$x62uGZ#Z|mQFzLtrrV&|3p
H^f|X`1%lS@AF`hepq^z6p1B-iuzZ<mBD0=m$=)0aQ!{l**mbX2R@gN<U7zOQCr9iP(G(*@_GFF=$bZ790RA?FW*OxxneG@oFku2knjC4XPLJTxOzf949vL<e)th+Q5(;;Hz{+qp*A8m+Jf~nH9x9%zYYce`-1X??Y*5F9nF*Ov2_W(@#?YYk-{zqxhfAndSCOpbJ|!I
`s(tgCe_Y4gKaWMPf1VS$R#DvhAqfp&ue@4lq~lzgZgj7)4It=l2ZSX`EtSA{)<#P)TfIz^o>D*iC}v+tsJXi8QmSk<G+LzrPi0@G_ZpFp^|elvh!8!P)OU#D5<1R5b^V2RXd^wlFKb1e|!iFya$4yxb>Fr<mU5SBjkBG6wB{cN4<Rc*lOR-Z9{M0_a77e_RcXS-eqUV
Y<2bz?WO&7Hg+s2rCcer+YapUl(z6zDXp$mmnPbJ6AiN@vujNrX$NZ-H&+t<bG~%!jJ)Wt`!;?>w9C)%yLDP*JLaR%^`bPHbdeT9v7FMM)y^j_B;K~;({-hlyy^?-8*r0v_+&3s+>2ssk=boG8+!3|qVCC9UR~$@*6Kv<+~^O#R3}7NBx!x@HhjT42UV6?+K+iDEN|Eu
KW1#SR6wJZ@eAFz`nA+!#;p#(L~y?rTrQK_gC<?C??%rOUti#1yFA>(e<q#rsQRF*gswi9!g=ZwVI3kJmNLdQo_J}@vs98o<fIQ_HUH>)QSw+1kk(k)WKH3Ilqvp4Ffgm+B->WD`kyi@8XPx3o{93In&yQ5r?w}--k)yNH87nA`lM|0O~}}#VexHbIFWt@4WGvy;FEpf
1Y=MvtI4ucVFCZs3OdE@f$cpFkC^ATqI<v8Lhb^dzLjih`xC4#?PbuT6dZXH(N<rdW!8JZ_kIIG787gV!K{W`eNL`hh*@}nZ}gI9#H!F9@oi--ylNf%DYGm_4P<nS!kXAIW-A85-60O_4A>pDdcB*pDmGiDeP9Cfbu<jBtUSip%Y$q8^iOXmlro^~zt&xR`a2@xptqfw
9mqA!<QF{*mY?*wq_{pEcQl+INy9x%TkqHB;hVoQt1Gd;on{{{t7QZX&=_J<FrpHcn1DZQg)zSctA12AFkkbqF>@_%Yh~RhP2hQ>T_r5C!GEhsy|bcFdE-i`URemdw0CK<^fj$11EreS>4c%=rRwrGHvf$bQCwF@7xG4P@~fRedCcYHH$S7ytHP~^;nmx<G4UA%ZIO~W
u>DcT!-=SdL{cZl-$Vv5$~W~bsSWOIWG1J{W)!@6!E4yzJ90!rVlFLt@k12FUc)WP?MLc&%zq!r;_`+5O>v=HkcJ){mqPvUYcRkZj6a)n1eIO`1xLcZyM`U{Kath`)OX$6<cxyS()D2uT<9u!hNpcL)>PVEBVS&_hgNA*C!w3nJ++#yx%huZa>t)~Ro{c*&(Ie@{*^kM
(Y>eMzX_Y2P9A<mo9MT0G`xB$aeYyf`w9A+yhyCHCn~KE%~)+i+&}MbJ?zYGJ+ZRkL8Taz)v;TJ-YEtL%f{H>2fH7Gi{&M9$ND$)M^}P;eFy%$hsbLVoBsh0xr2C^1j}3;I@MVHrQ?1DI4oiBn}pucC5YJjp}W`}{H-q0K(3c}(fgYjwbjFUllxvIDn5lNCCB5($qKT<
0{F$_QiUi;%b!N^$vgTITqMzN33ZWf!Gq3Yp|UWwG+`YgH=pg#GnU5>dSSCc`T~sEs*An|53DY=;I+1wZ3waaG+cHL$km3Zyo!HXx3*z$qAXfcUkUwB?frWWy!5b^3ToR<SMAdY+Kz0H5+s`>*5~IR{JJG-*H(arf%>-Mx(k(>6HR&$FB(rq?+>;v)op$;$d#Je-yGK8
lDgMRs6_TVpS12$4f%d%Y-IgvCJ+~Y$xg91_M4>_+0QzOPSM}JRW6yU_hBDx;rw<UrYjjIUUI<klB(q-)xC9L<<O!m9en5x93vNzSxtKK?{Yl%fcC+%bIB^z$yN=?>T`5GQGO7Wx=t_49P(jXFzKM%4^J-{RuLW$l?xyC=d#K(iJ;Tjum>*r!_%(S!@A!JduB3OJ~7RI
A8!ASb_$iUKNjmw&<!oyOJ0x-UiBTKtCIUm8@l><$HY+I+l4(4w*Mqe*lU!Y`M!o9?}a6<<NMYz{W0*No;=Cl29Q^3;0+_VW(jm?W)L<P9(G8dvyNzL`}@wLLo8c#lHm{cpTs?^)25-zym2C{Q}rv)Qk>se9gS`JBR<ksHd(JbznMt;#aF;06{LCS^m)k-bvyN*PXN8g
$ag+Y7vd+yAD*8|s?d`Vsz+I$xYI<F^;9g&Y(&g(9(2Q>_~q+FOB>M5_Myy^-tq*#JBpaBBai8G-dMs*I-S3*_J@g$KlIm!{$ufVAFsEy^piZpKK^?boUAWJu%GR0%t;Q+!7OY<CtgFrKaP^R%%7*Lbs(RGW%iO;Jb7b>)&xI$5W|=Bi2PSSDi-!f-3nE0PT)ty!kMY-
WQ^ot*HH<q{B`JkXE;+<RuHwb;TgAm(@?)Fh1mJ04tm(v#)7XBS;^r1^TPU%*Cdp)dc(Gt@-)`B-bUGjwW@I6j~T;RZOZk=^Y@dWTs5Bf2RMgSJAMK!a@9XZe3p<WT?XznSeE)~jI6T!SDQKM6kDpW-_fvWJAcp3wNi(-FF9p3QFck~UBW+_BAm)gDNE1@^O)&6R?miK
{TJ>!!&@!9Dn#8u{<a|aP14!NgitBK*7=ITN$mvs8SE6#-_G%wAJtZ1V*F+<cX&|;!W}z=&IaXC-ThG18Oe|LbOO)+2n^v3e0h<J|3Ck60UctJbdu2ap{5FZ?anbL`S6Q$VwJJp0c+apDy}sI3|S1`B<F53h?!3r-Jg0Tba&~=r>(wnc~pt~-wAB<{A8itt5qY*$-nuH
V-R20u))z#;l2s}dXdqz!ejryd-^j5>(E$+=eC-dKY&g7u~7=<;sX$2u}-?5FRqlf){mo?bs>6sJ)e68?l2LX+CI1njAAxi?I*ZJW;wyEzZ^X1h~5l-mI;0RKW5+zS=n~7rC_EG@~7M6Q`;@Mz_)b`lWmFp?CQq;@wLI6Ufivt9&sP>>0a>G)bb<@$13yXV|K5jzdwUf
%z!u4leh5qg6>}_U^RY-n!;et2C>!P!DNCnFo1J<*Bwpl7gr=MCTX>q%O5KfRd!b8f0*ua<20qaqQy{p17x}^<i7J@8S_Dl4~Rdr`)!TTkY$(!tJR$iG`)sj41g&#w0()p<_NdkHBFcho1rKCTzG2w#F=oJ<{C$i8zQ58E!Uk{?g#ry)WbT8xjRo@UkFRhjNS9gR$m(3
MvQ2|Q1`Gs7&{0?ag=#{5iEb8KGrhUS(hX%(~rDW9>3$#$w-;&tHQvR!gD{C&eBJ|_PbC##n1;EwVQhs3~GvJB}zqq#t#JBUbTKB+FW*^J{rm@u^Qi{nD-N5KiuzbP-4osF+Q36>|47%D9z^5(9IEh>YjMmGj65-UcYly<%?i{5B@ioaWLJ|u>`lmkCv*gj~>T9wcTOq
9(GE8AJ$rG@|h1ozk$)<gmP}Vj?mX#QE;FTT<j5_h!^zG4dkOLZn8|%v~Da)yd7F*8tgQe?Dx51PrB}Yc&MN>1$&JY+q+suE|BBe@d<G~h{>mU>Mt}U>aUG-cV&{@^&h)s{w@5g7oIp54c1V$p=^%${B8x&^jJ8z)I+|)8k^vHXmr#-F4)Ih843dBgb6Gqs~*vR$P*3a
HEjc$R*N+yJ~Hck*Cqa)$lfQ#K=t0v69?P%XTKG;b)0{M99xz#t@Dq_a>?q>`sScjb@)<B>8~Z2@22_zIeADx$PRK8Zf{-4@)J#&WDpABoWGgy6q#@vzOvn4MX!}`c_oFL={_S%uf%G9;!({Q-x7H9C(??iNCO^~lNyqm?E9@8i9W=~<Hgp0Zoz7+$ou%%&BUr;(VtQr
^*JFn#V>VB{e|d=W`#>Mvzn-SIPuTe8X~B=zDf>n1)}sM&Wl?`cXe7@-av`Rkw;hP`|<$%eJb?eORZ<%8`)6>h2SCMb!`+Sj+A=-j1+Y(U0*HWKKC_zDxc_&ps-r{?%?ADvGbH;h=LXP;tBbLC@Zab+`n+3-}FnEU2`z|c&JbJ3tVNPUhyx;0Wj-Yw8$GP-KJBb8Zt53
<TApr(!hsbhj*ptpD}V*=F2`A@AAu2+Rcw*emlS+HhHpw-|xQgBS4L6{yJ9tm&{R|NIMKz{{xP#kp%aOj)+!CKPllhy2r7^pZ=JRb1iwkA-*`M@_N|OcNM1A+>Ld2^&;HpG0Ce9;JEwY_1*MV>>FvIcCzC<yz~pWP;)ZhYT~tkwsC*^d-&tN#Bu(n|5rNdJMx(yp=F$P
YdPUgVDVneXeG(xi^~w5sgI&=A8~8R2j4SG<6SRQ%y0T{6bp4@Gcr$|$xVkseS?%T!XLqJ8pZ}jcN5FRu7RR&Yb^GdTZsi;mtUnk>U^hrRkLUseDH`=axcKj2ch_nz*!c^UZ2YqcV)>(wwKx})m3GtXQ6;RxqFnh^I!Rqz7*E#s5cYxOGVJGfh*@P^4v?{aKGW#+x!c$
ZRpM?ZTB{)IWwsefu8b{<##_&+PgDgT^x)fE6=bKJv$sFXM39m$~7$CRnIc-)1u0Ln3hEi7IXj8TE3?%jz_!=!nOg4euHJ*#~yJ~A~sDHM%Ve>GEj6oXno&LL7&EjH-gqvH4`XS6b^MypXO=)mWzIiZ=(Bs4p%xcyPFbwifr|P^I-2;nW_Vc$<(OP?acQY-R)ZtXSH1s
SYdnaeKRVH%C>&McIG`xICEW5tcLY=GDaI>VjDWV3as{w&o7VbGf~OdF@2e69jOz1KmFIIabL>o?sdF*i{wDT%!;0r>b|_BbPaT){4SeZDKNaai-Yq$2A0|m<aRQHh`X$P;e$O<beW`+79pBayACe9AL!pECm&Yptu@o%my}vg2FGf-3GQ~ZL{It;yuH(%5q96*)VEx9
E$;vEw)5nAcq_XDR+)^eTJOWYp*PSq=J%2`av#giC}->zvH3eVU0&<>%hCu0uceP`VLdH_{M#VXThh%pmrU-Wop_Rzeg)tDMy)=oy_LF+mC7*NRw;Wf5polz(MWy-XFlRHX<T72exROAoD<iND6<OjnZc_UK!?w?yp(lI;I~u#Lb>a!ySe_9ukBj7MRGats&pWqA&FJ)
UqqaI&9{onr>L)Yz~f3hpJ3}}<qf#jOn68m`QHC3Kf{2ZNAdoG&-@@o<Euy(_md{LSN$ctaW&k$Mp*r{_puiq_9n8GfbIM{PR7ACixTr)$s<){Kbg*IAMWu@wGldCjql0b*GpetAeP7oN`Rq{O77TCx?E<sg^WAi{pEJUf*p8uJ5(>auU)vqDy~)nb}$)E{3mg=jz3-0
-sp+l=+ZU5OJpZUQlUYc!y51N&6{{bU;l2nYZYza-@&7v0!7M1C&THxlwptgEf`Nu>pdV-n1_@y4TfnQA^svZX2bK^fgC+#ysUD=$m}iMFWQ}%DJWf-i=TZ?&~u~zNp8t0_hjrX?tTva`jam7|D9g=lQ}L0>(3yyVIVV6A@4{tSWT&L!l$a_A@?mJJGCcj=ST)n{vMus
AQ~;seMm0PBELwB*oVxBlgC|JMlrxY51&Zl&nZBN%*4TdthA43NsBV7EyWmfSMup05GTLDkmNTQ?Rfn}x4>&!=na1_@k1>w_5DX$OXJ)sV!pWVFT31VdK7G{i}z}%ifXH58TrS~;+25UC&%6&lK*X$p}V#Ohf|TgGx7bwc2-K`V0(6!^g~_kn#(GGLQhEz_c_dGxmF}2
?35IK4|cy1^o8BwcF^v&H>aSz=aGZj8XhB|mRDJ6hP{T8=f)Dj-}?plXeDRet~0w`eEuz;*QJ2u_dql6#VRu${zJa%?9PUrKZ#+Mg(%3t|JR`Htdm)O`0r47`Ut#g4%yaLx3l4A_uwWsP;NW)dr9Z&f*pN`_-=YYe$X7~&c?DDT>Dt-`}%G~u>Rd}dd(^V?^ipauu+W-
!x`aKw_%UfxW28qCt&Ne(p*}j2s$&a%{tQkqZN44Ib_tH{G=Qae^w(=pGF3QCm#pJZZ?VwHJ`79bzEZ+pTg{xkxPo;%UMx7jo=8`nOobfb2fBUAB(-Lv#{0dXa<|k%TuiOrfw=p1>);Zn8<WZ+FzF}RP(=29=0<YKY<57hYq}1@!Q_~ZaO*VCvf9DcA5<$&ejol<OSxx
rgnm><zN&A;DF802mP?cT&c{}<K4t?ZX}L4v^PAN<v3PO&~=OeE-srHWgC2_6+Her(e<0QLZh7G&*i|PU(p9m<$%wqH|2e)17_{=Z=zy{YDuY%)zXt;vOcW;oIGGyCb;7Duut|D8vOa7he}He?6g`Rl~-WEDZ-hfdSY*b+k!bw;8Oqkvoc(M@*Sj_TyrVJ)+y`264Oa9
*(&l-mD)~?)Yv>DcgYAc9zZ`A7wZI<()>_nqma_$K{0rEf7Dh-BD$*l>sRVW^1Kvs-|If~N3rM^nc}`6TYu@B;feF~zy9?P!v2{DT**$$*s1JHVki0P$SQ0;ikUhI9`u9fwIbG=qEt_)_1F9r-f%?UlW-bdyOL?95Ou$i;a`%Ln(@EpR+7}8%j%?<N97HfVL!8R65eg+
W&R9IV4$AGGrOURk84BpZUb3L1{h!`z5FxojDOUZadWY<_XYG_nM4*$stg<#YWF?>X<~8}&-Y}r<6*~<Ro{Dw5$2J_=oYKYo&o<nY3Kcjqvy#Mb;D|4Iqm0PL_4<!9e)p<b**}CzF_~vhbQFBF6Z@D*w1uct!HBaFu$ba#^=w4URe{!7Js7&%E$-!+<V%Y5$(YjPv}U0
o%kQ*cER78>NWQaZ0=2&D*x4=i3`<d(uZ@R*|2Z{#%>jkj)MPB%Wg*9nh|v-o}a;!F2QD|k{z<i1?I6gs9lQr&j?l(@R?EAWu%Tfq<@pmlTIfZ3Z;EmLF$@X731PzUFfpf6BS{OZ7<XBIvT54bo~IL?1T-y&%EzO{oO@LcVHBGWVqXgA1eyN6C-<q^^<nKSs#*2VXtOU
v0c8I@Xov89L_Fs+j(6HD#YU(`50v}vD{_72bK_n6J!HkwVZtR0gCy&TBq|L^}H{n*B<U)N}2`3iPYf?WNK#As;d3Xy-su8JE0TyRi34R*lDWepx#w1_bP0^3UU3k_9QRml|6w2+DXScGDWkvA0F0cjzShNq|OvPDP^d?T^QbI?@><j_xf1aYN+Q&r&Z!_*8T20bG4e7
&LD<CrNP1M?nw}&JFzzhX7E3$ssB|+l81Hf?Y+_^W*`k-m<4ai9_GXP{}f?XZ=qbWVaL&6TNN<ifo|ui7KpuF8ZMKt!khTn1R^2}v-}vGrNh1K*mR2aC0D!vsvdxS6vP*LVXX$Cx^ts2D@(Xy9)7Zu>soh|k$BR2wTgp<K<;9o=?!@4J+g~+6UZ)x2Ko4A8FcETgvE)q
Vj0~G@MD6!qGK6FT2QS%9N{qISr2P&>mSFqwxi?}dFK(?Os1cuPl#1n7z*dF$1JSonhjiKGGhT|uB`lkAKU|{D<vFGwi0hk)XJg4>Sx5{bt1K#q;iGHhQE=|YN+>_h_h4h+6&qOpIX74o04y=zOBtlCOo4Nb5TONGsawEUbUC3zTef4>PLUxzv$bNMUJ7Ta)7*>b&}ZG
+1pkLf=qJ=jIPRTCexDSL+dB^gxF5k$z-A;;6$cSXa79EyAsy@dvoP(pvXOPO?>Q#D-lhPACGou#uLnx=kdV<S`=M<IMm|lrjz^y^u{P+@+2B%lw3sNAJN-Bi`B37_2nLOy<d9k78miSykb@Svbh`J{B`%Hw3XXZHu1ICm#&As4`9Yx5KoV}7O2TIWZF?0(_vun0HVR(
_vD1j<zP<t<HNb!+{n3c++E$rS}5*3R(gWWl0u$zRhW@+sJs`YJ$!V|eXB;ZS=ah(QiXeeMjRgo4;&sf2P;+A;o4umB63ZUzpPdX$Ic=2Vy1c$R~1}GeUAHDpZgB-5}r5<8yZHQfM-4}i7qW%wSwD`@K0>4YYcZSB9pa~v-98GU5VH^p5%8}PFw4+Cd2e`vU*S1z!MiB
vz3+Q_|zt`>bX1doK|`WD>?l4F(U7b+G)Le@UP@r$v^NneBXrHRvU=;`pq}NGY^0{dvs&e!OwHc^b`3)2kHrFt<A&xtBtVp2B_K|Wc45M-=F+*phsu1_nuadznBz3Lrn0Exv%wJO7wmG{n+PxqD?F>Hkc7xtclW1KDGLm;K?$dOft9w(R%XaAg!w(hnmPkV6-{iOKM$s
8<9)P`a3!q@7~Wd<tP6yb5_|rH4)WB-_@@YN9#~~^QvoQtp3dWb=3;;wLj-Kp$;y(d^*hU)O0*eDz^`I)empJh(dWh)N1>cthp@gY|qU2tqWkJCAg2u+X=5EK1lpIHd`+Fu0+C{_+4(8)=W6{Azja(8iVn<Y-bRd;p7`KSsG^l5RAQ^bOf*0shu01A9_Wn3{`ql!gTg&
d9uU%zK&FmlKK07I<e6$v5LGVPq-Jw_R-BI`dVlz@?&dxi#fKgkgdSnGvxa#QqA?(dR#Lf9&A1An@b-M)7EwqVS@GXqw4ZM*Up#rqul%G;|y+m!v3hXe?y;j8@0Ai=1zt8C$nUMM81X;B=Rz$md?XI55NW{5qZ<`<grqg`M26rGl{heq3U5G@pf1Rj@6V{IBe$#6LX-P
hs2&BW)^wdKYIa8nSwQ~*WD32Zz#X}sf@NU_%R3l+eZ%h4p=fb{N@I;KVKhl57b!mRqU6SEZcymTI^?|6i(?rSKSTQv$1|IOJZ`^a0}w6HxWC;uVw}-VAXZx`!gU<Cw}@VBei<wkE3W!(@tQPs%TzPqs{J#(BH>S8l?B$SL1VqrG;^Ax#O?8U;Is}q2Ebrztf%MTQ`Zu
8$P>RrQP`UEF!Li+vrEb3Wvh~YRVc=-~!&5O1g&}Yx@Um9j**dI?>+NYF~F7gn<1?CN1T^j8eFCE+=Z}u)OYbgQ_3sV7HS0j|YLvk<TBI5n5ZuxZZxWAK^S%Zls??2K+75n0o-1vOIKH4}|K6=h5gDB)OJxZP2m}5^DJ>QRmnbD7iOLd2945@TQ`50YO(<R_p-hcpQAG
r9HvF-i-Nsd}|MP=@)8G-VN`hGBV5W5*eSudDg*cj^k^Ue8sr=KD9<ZyY1|W7Q5W~g#PV6*3<qKv}-mOp}j|eth4ojEM|md)VZ#*US0%qOS{KH{adSvVbvF{YfTJZ5tDK7fj-!_0hyqn_H<9jcKD0VxvlZT^mD1IpTo<uxrx$63!@+(byGFwDuNx=P`y?o;zj)o%q)l&
x6=_;VK-x7aA#o~b@069aEpBKgQmK|Z@?xu{2<A#%@T7;E^P8q^go^Jv&F_p8EuE290tOt4AoE;F*7sBklzqnX=I^p4V)@l*#B=GVSD3WTbTu-NvvD(V5{!WcVGkHdU0*#JEF|5gPG|hkI&$$$uQT@&5Ct!9f+=<;0+td#O<8-`SG<+VOSE@er#8Ge0Y<23*7iqr@>wl
^&KLvE)0ANdb)R%7~AJQ$9unZV`aV;PMo2YK;<VzQKF~t&INK#GUy-vefI&`U?hrsmL^x*KW06~t`PSb(4m<_9ivBy$R&8yTJCiXkGL+M%Tglbv#3yFhu9L`<X?5GP!ccu1NxeK6V_QzGPx0<l0X4{2lccSo<38SsP#6temJ-Amy%)~edg#Hbj#7uBcnIDrz^ViI=SAu
r2Xcfbd|M!^qGwGW8Hg_5s&zR$UZCUd~#UbzkZG@1Ai|nEB#ckpd1l<Eu4-x$Ms6$L6ZXywLKBpx#t;}SsLPhmA)b6U3s@wS4lemkxs{I`(Q|!Vdv*j#w#VCi}N42!R}D>yEvD}Pe8M-mh@_srCr#YpH2=k`a&qszfcdSnZftL(+tFoM-9veUsuRZKg#zfTTR#bJ}0?v
t{n8AMjyH#qt23AD{2?X6k7tjUFy%oK9s4hX6PO#ft#ll(-!vby)OL3=GtnY7L)JvF=lbQW_S6ugskvC64?b|MYqAvZTbbH-A|4x$G4ZlH@bxVGkM4*3FOR}GxcJXKOX@HZ(^%_;iQl$m{Os7<uwo{75b+J|IETVBS5#>@-_I}pZTjCuxKY4bSLPLpg-w9;N8=q*U@;a
zsdi1e&=qe-*OY=d;;&eqEEs1{{^@Ahk7b`h?Sv??KOE^*Z8;4MrBX|v-M@T+Zq3f&!ZJwOcuG!?kzknuk<B@uHY%wht;*D8o`f%5rxG%*Q6!hvhbVJYAb|R+5ZSp_L0mDeRsdoSNvQZjT*}5=JDx2Kxz1f>~c%E=UG(WYMmoL^UoEn{qTI5trDjIHx4r56XcpgV)<%0
`pSAkTF<3<GFJAYdeX`#dLsG*tF^@f>tvoz_35p9qvVcz3U;-F=(^;F`-%Rr?(k*8YDTh9{q-Iew;pMk`0r6HasxEI1UKHPwiD$!xZ7#&zJO2XN456UIB@=1=>*Eo)w^;ts;51i?Ly6`@pwjA7;g{k_usyd7?E@xpLAINB$=)xIc->22PqG`f1epk#$C$6Isag$uId}E
hEMNq!U;zC3gr8*h{4a@Xx}RAWBZmn{|nD;q8hT7VYKP~UD)a0aE{Pw;C_ogriFXhJB~}*U2R1q8(!6pJU>rHhP{?#BwtpJ`OQAjKdD>%r;;o79G*N*_xlIZ@}c**(DT>)@+f|tJM;<9ZT-*r-9h{;CAiv&dt3vRrhxMj`-xbas*lRE+-H}+$0t6Qt^P&dK!1#)STRuc
JO7Ma_DT9TY4<>?fTUJ|#`c3AB^FXK)8~1{X0U}6+<mw8m*L;d;UrWYu>Pb^tKa+Le7hv0y^NZ9$*SGxFWmcc{7)X%ueN;~SFqu+PzCHHUTOL4ILK@#c76e=528VBe`v%roCZy;H}n8q1_r&xtlkP$<F`jEbQ3uDtqyeWgQ5*3Y5!8vD%O2G<zhfLt2Q4eRyQmQXq1<c
-%zXjq-d})aF%goz~eH49KMSjRLf146aEFFF0F2L`{6&IqY7u>lQkdiKZ%81jt*b-VT~gLS4{qJ-$gd^!A0WPI(EGPqxv;eq<9%?T2Gq;#7hge5QT9t>Z{A)PF-C+cZf(IfL6WnaD6NatDv?wHa*s{PB|C&Sxw?9OW@j1@a*NpcG21j=`Td=j8Lg}jMUXGRyEo!MC(~)
z~5v%^ZK^_KnANNnKcO?Y-dP1MrqX(O}E(|zhq*&maJl=)!`H3tUWr+))x!$EW<(0<uK_ZYCEyBNOL*Jr>)Pi=mEb}7fU}E7tT#3g!OY<A<q1;+F1rMKAI3JF<HH&%Z&R+@|1O{%Y(;12Hz=-55Gc`oZ{-QiPhD9p6^>{=2zWrFln*8iY~A5@Z^;FP|C0q)X*q7nZwpb
u5c&Y`Dm+tg=7baWOH7T2s;n{kA!E}fTvC++h>!%yw~lz2A+CR77=qd{byY5BTYKLoOH^}vf|y~k4b0F4u!SlZ9G9Gv3?RM8FvZ3^E@^@kHY9cW~?T~YzGOM=3DG{S38guuItkhk<Xr#f=(VHkX4?y{*_7R{LY4|f@itrUHtNX=wrH_rzr?KwoZ-nLIwXLTs@;KLl@aP
^-DyJ)dgG&VjUuHjOAy;9@c(Ns=%G%;c4Cbp)X*H&|M~h`|S^J(Jx~+J2@K1{92u$8;tU_zNMR(kDZ#*jp3@x(B!kRWi6LNrfXk4?(568<b`?S7h)CMME^e@Csu`RiT;hI@8UnkukYyqQ_J9DHFD^Ap6-;|{;2|t*VgCD@Y8zX{X{YB^9Q3j5&F4VE&KCYCRRyy_}_gF
S1N9>FPH2Ut?2$yacBHJJwq(cm0ePsEK<TfPj(s)JNjB|jiVG-E{OeO_;muBAcC{Lh9^wH78SxtxV_}*#>C7Y#C0|1&rbbrm3NcB?Hl?_SZXtwBYmu*%ZIl62v50<)_51@dP$ey=}*fgqIoGC<`r<dp}i9W&nlBauVUS;{G<h3;67JhNk-0&S0`w9^6`o2^ZT!80oPt<
xkmD>d<JsPbA7#4$lDCBZHRyWjn{X?7wnzoc%Ol}8>)TLz5SS3>k2eUKfn`h=Ve;iE|bYOZNdueD!(kUm8in5dEA=`V`NS=LK8eWl4l?9euPhV2z^Mhxo+~MpRarUdKk(9X7W9}b*(mX>-1be;+e$rhp?vH(oI^M#)n0{zzo6kV13nOMN~4bp;Ynh!P@WO-~%L0+-84K
K6Y07;}zI=b24QeSl}Hk!t<nZh4|TK7x{&*q?7^y50M>miuIH`r^|`BH1NM%jKq4}_JD2ngq^N-8*%)9qJ{3O`19J@FY}Fk8=m(|)bmWgOSk$w%=jrHE)Q708q63d&&xt=x(4<50L3sApWcmcw#A<Jb%M@duBXdYe;YiqS|uA}v-CxmPC7-6qLqoK+#bp8yOSStf(f(v
bUyu=DC{jq<Wm^p*Rn*m@SAh8#V^!1<xS?v>f4ObNBu#6J)FX|3JRsex<y6*r(X=ucuC4cD?x_!zA!oE@wm-#BS3;Pngva=+Yg149n#JI53w5A&r2)vb9G6n?cB@q6_}Mv>bRHi+BjnBCfTS3xY%1(>IluRr(&Inp1i2|3XCm><Z$0}-Da+(Z-N3GDlV!SR~4O|J~lww
%3eORPg`jVn0r|nBw1y!+$Bp{H;r##)H`Lg9`;X>IpWDqR<-MG{C5Hoat52lp;FGcn0r?TxKn<6)LKjW;<2xY_UqayD({MVA2D~Xs;Iw@E+0cIUyv37dsZ<s8O8cnJVT6aM|GdXi;7?^7v8`fhB3UaFZ(f8-#I4!s^okym~3AL1$<WfxZ7&InSR8EpZUFfGPj$lHvrC$
(b=I3GSOU{zgNI>2EzNglK+o^F$Kxrx!eV?bfnC|j$2^0McrcemmB9B%gxwcbim~34S!g6gB~}@K}*DT?~idG`u+Y_IpFVjtBr9C1WY7nSA+Y#qkD;hs^q>aaOHyJ+B?1=^D|U$`sK_)3Hb3;>E$}<33)kwd~8GXO{_mQISn2rh`0T7cz+R}89bcit)9wevTH5A*;eQI
ccfUTC}nS7dW3a?vT&Gv`UcO^1T{O}s`9v}d^Kt89>n^|s@RxVeQ>F}|G{02p3@a#r?`LCKcph_QdYkA<}-F~>M!fq<p*=+U!*F?Wj#)==u)+=6IM-bhfb7X@-Cy8s8^y|+B0@Ddeg7=b)uhQnLwJOzO26QdxN~E-B$R~zhvOC{#|eU{1|MvHJS8nqP?x#PLA)&zdtbo
<7j5Ry!h5MGW>hmNiw+e{ztv&ulxUDfsXzIKZLB`B=(J;>TF-vaGl^!Nh<$(v|KO2by9<n_P*t`|Acs}g0~p=Y$8qMEvXBFd?!}>BMtVMB8%i5`N!vVZ@Ju9te?E?J4D;vXt@)e^-H9zZg2@wU9HPoJ3m;{#eNOd0CM1)|Dr9g5sOvfR<GliMTp1k{O%bd>H(I#M)sJ9
Kepq^UIR66zz(x(oc409WxLB3ElzwzPscs#ew92vjcW#ObkqmFKdRf-6Ys$gR->)=f*09kBVL`!?Nd_{YjqwNk&R4}sQs9!XYn!XNPENA)YNc|TT;U1@I9hP4@ZZ6MgN0*%`DuHGWlNQz{XC(F5%nZG`GDU%}9Q}YP+r7qxg-Tzb+z+Q9$R^b`VeHX?`LP9Kc@Z@RRxa
I$nHTy6ZJJ+sEVuMmIvU$M=qFEz8}`C@Z<=s@i+meV~B7hjOs4a;}X_6)N=QLsyupSSufE8$8-}rhK94$>7$h=5x&rYyV3dfx(x_Zcj<isHn!GG}6_N(LenIXSG#Qg%twp{Q0YHkk!QT5pBmkuiy)%;Qb#Fm#>mf_QEoGHhyANjt6NcY{%W)1^L-!aL2G*ZtdbqI@>w0
#9ODa=iJ-g_MX_AQz2(thn&m&d<YC+wps;NL!>8Aek0%x#(}<PtX}ObjP>9!R=Nd$+lXD4;N@F&BM3blem+hIyDEtiRgJUSHYs48)}OarsE1x1-ue+1E5NK2165XW#Rc5k)XOnA-_v-lRlI%#%eBL1jlpWG(U6Gh>tsE4!P-`SrY3WhVqe7U-Mj6Y&jv3u=K2miG6Qki
fT&N0uN;G2%+puNiANZFeY`EZwBR=bz|T@)UqLZ)d1trO7bT7|;{nrQ55w?@$}rpp-i7{Rm(_OL*t*0Y(u=Dkll^GpRx%6=XX7U)U>(W0=Spmo7XA^3_q>FL`&%cW{TjjFPD)4b<s-Mz*OYbojQ%Oxd_AIELJi3Kcy><ixku|@`$wcFXnsp=kA8iSVX{ocdnaL|$@oKY
o}sXGfw$F`|G}sXpK9s{k`MnYj2-%dw%=$>i;?NdhxGyLzjh;Z5>8Z$2B%+w1Nq?wKQPOmGUhm*{V6O_2Mexe#7D@VZ^1+CeZ@G&P+Z4?w++bX-T1~Do#wJL@5_i74e#3%Lv_x~<dsUHL-ake(C@x2{P>u5=Gk-0ap}YOlEcK>$!mQ6Wu9_2^U#&&Xu{m}g+G;J+!bV{
D0r2e+)@{=;sPg6hp$*|DnlFF9Y52$U!yaR^V}<l-4DQqtVB>9l;=l$=cMK!I!fX#8{i*ZP=jUV3$<=vhvkev@6U3#Mre+!K|em=`R|3DE>-czlH74N2$~kmZsU$KLv_evc2>PGu{cIL@%$_FTe$J|P`CUTQN5IZKhvIEYaO$;LyutHS>WKU@LoCbVgKb+;bg2;ZCD25
d{b(m8~!4*^(RXg4Cru!O!ql@;2)IAfq+>R8PTg?ZVCLWEl*yVD^HRVT1Df@<^MeF4}O;nkU^|wej%PU8H_s_|Nj`J@`POWw$i>RbWV@s+sE;-O^h*{e9rux2DeUu;*&I++8XT>@*FJwfbN6)_JSix(Co>{T!~s7@3;<Ic#^U7A`5rs-|>v91n6)=ZH9J}t?hd6z+-mu
y$*QNG&`%tC*NbH#^SNNK#Lloo77Est#uYl&GqcfdIe&@s=?UFucU5cP4Un|%;YWX(wm<agDq|(j*EcEnPdiIn*iHhC<Cxb79!<Q`5Ep0fllX+n@|P61pS^=<Hm&=Hz~2@Bjl%;{6*XtADN@WK_%<-YzWjF#nMe?YU|KVrld3_W26Fo7c-XI<kCX&I@!Dje%Di{$&}zf
@nQE>(n-skc>Gm7^`zQ**+s@sLWavxzEKeTuIsu;4{)qHJY<#b3#ZtsaP=Cf^|e^693!g+_Lb)OE-|8NVgE*a*k5EevNaB?J-a1zg{ms8wX^Ly$IBnb|C*Cm4ypClI|Nea6YCCn0A5xx?0~rflK!f_brk4v6F;(^0oOFCezNUex)bVi+=H3hZpV3{THB|@&3*lb>m|p&
)~)k%UCsPn$3FJH?<{eVhtaga0>6S0EwJ9FYCHdrqKn_g*OSgSxv(N&tGKp`WG9Us*Gq@rl*1z<^vq1Y^-4I4ITT-M1y=0Gzc1raS<u7_$Z1=#j&<VRuMO0?dar_Gm3+8ACl>b3*eXhT#_JzeH{ODe+a9F>{QVh57B9JA4o^r?yf70#nLt*~hh464oi!kMemMx%Sto>&
;L#6o<~Jp2?@1K)3EIAR+xv5u&pNpt)@!Vmzys`X9IsJ3;|m^Sg_A8{j4y!1lbFLL-1B)ILd56cIg83FuG>yW@SGoN(#a#6g;b$Cd-AXrk&C&0gshW+995qAeiTo9lQ~Z=soWRjs0`%9Yv9PcVRubae7-6^RgiDiLEWw3`yY`PX5knA^*8rnoj!M95_VcKEmyBkG?c>|
3Wi$3!*nW{z*dQ#Bsv@MyHR5O?5ziDCz-2@(TMgI^fm1cYW$<tee$K?{dRrx$_JsIQ*yD2g;(*_^khMMvvi8c$_1yZL2O%1j`iflf3a^_#$aoX^BDbsut(BX@vJ&~XV~#680CMJnSI!m_JH4I43)mE^7SR~(R4r_GGcAGTvPD6qrS^sn&S6yQbzjYqgjamB8;aP^F5RM
T35m{%=tGwZ!xa;|M$Py8kX%{vN}I$!+X6lV!O}|^R4FGwWwIfw`<y+DER?RH5zL)LOC5!J4w2RIIKq8&H;n7h8~~Yr6s8JT;eu)){TuC$KOua=enqMo6Cy2n1$_DX)`?kigqExFJe?y{nE~O-PW&}sYk(XJJ)+vjXiAzt8OxHWkL-i>!Es=7)d9ux)X^_;*z`CvMH+W
HoE$*ZtSF{h*fv<qrtA7ODpBwJlWu9fC6h_o5#t}zi}_CQQux{-&c8}bO^IC8)o_$7`~GyzXDnfM5X`AJXep}M}PaF_-;1&R?@}dq<P}PXhQ5)pUh|R3*<Ss#9JS<{mk}SyrY$LmnvX&S}d~|G+YixTEsJbivAx>_8147JO#$5mfyL0oUJapZHa~bS9r(Qx;n9w%N^_K
$HiXJBkpYCNa^D;x<erR1~^R_;$Vu*BlbGt1Mic4Y-Q}j;1@^rEjadJaNsiP$IhEhgY`W}M3#ZeWb`W&-;=jA75uQPc8F@ZL-@c&xAnn#7~<oS1t!%9c70o|H+o&P{Tuk#Qjnk#+`cwfzYm%>vX1gtuAz*?j)nv^$<#kHKMllou4mSTVL$pLDTjvs7Oz{OJ;49+n%6JT
U4D6Vk`c_nw=Zf|^-&$rW0Tyov&$A&uCjX>J+cdQzNEX|e)kz!5j_F&J_RB*Nu0%uRTX<%Zad*J$s1BsC+j)?bF6dh`&dKW9j(*nqJ6Raxbrj2L(;p5!dxRcBhLgX6c#&0e2pl{EgvwB%re5AR6F;2pV_#QnBGnCDP<<JIx-r7O8!J95{vuEE#+KgpXfh#&HW+oqs_#?
IaK}cMDta6fsoCP`>r~Jh}Z-Ncw9R9inePU?AR$8te+M6WTj7xw#wtt`>|!xL2gF(u+Tw0@27=bUf-dE)4Rs}rnOE_ET<*ikXUB7f!KHf3w8nZmVw-*LAla!m*RnI#pBD{{5*XbP1H~hN)O*mPeli{yiccnW5Xm{YzVQ`3Z;AqpL@YC!Bcu$M=Grs<<-SLnak`)`Nqum
O7!t6$!wK9r2%T80lxdW+WOBTwe{w_@V%`5FWDLUO}F~Bewu8>hF!#ZP8`NF?bLm7K3^H;{hjX}jfwjxO5p}YJ^T-N&~3(8&b7uHwu3`ynfGgYB6OPV#2uECAx0DLV1~Xgx!p6GMZ5W#QFgpynA9Q@4kjL3i`5t!qBUI(bm^d2VL9tF##Dcd9f``s?&=bK+{M8rcWL>M
KcAKFh~#D3U#6l=YLG!QOB-f>H*9&E&+4}k9h>A?ohZ}fAD`6?CL<J-=B_e$)&cGOhRpCkxY1E<+2seiZq9nVTNU>hII)KOrQY@rSkKKop-N{)lwvMeZ(~jF`uP=FSDHq@@C=ps#4qrMzrr4jIxwqh@{}C)cl8yi6TRbRYn#NZGApi~dlDZiNZcOvpO7!M=^sS#Zm|DX
p1UP^^dz%aNNvB{YCe-e-ZNI@*7CbHvIb^2lzGgpW6)Rk(FZO0+f6O1pSX`49v{n$qPZVE?KjCK`NXfn*Lue8fe~M02iqk(4qVy}GEYTCjKp8&_yipQE3HFx%nMaV=j+%0DeRjE3zi~kKXGj(jmwHRZj@ti-MZ3Hb7~8$mPxW=`7bmvycw@SCdtYSmldlrS($hls@w3K
L1g`RW4oelItsqDNUP~PjORr>bdG+b#qiGB*r=ZLcaIUB`Tb75Q5<FeT(l?3;8y#&#P>;J;IB}R@MW}nO0+|3u=Q2xs$alSTgWuOA^Oti0PUKA!fRl8qrt6K;J^a7N=yEfS@-zTU|m*S5|<}-$kjv(f9e~cB*(aW<oY{!>Pw7o5DF_F8UAy$N<FmoY+`00Y9$@E$_!7b
EbsF3qGYjrcvN#VL3M4Rm*pF&=hlgJbNG%iWoMi-{L|qLMV8nDwf9|_$rTOIh^N3itJb{LI{fk!+nK*@<c&X~lCd?qnLM^d`udBqLtYnC<X4ILhUgKiDt3wcWOv`otFZ*B8@ud>!;IFuC}2cRp0p#Ms{@L3mvLH?tDnc0b`k5p>sl?~W~w8L4bif(PIzcmH0hi0gARH<
tSr<*uf7HPAJf%jf|jmF)K-qT1(Myz$Um3xw#Q(@wjMJO{rZYpz2kn&N-;QgW9Io6GGn~Fh#pE7m&z5Fx13dD&m(C=H{Zrs?ng1*uuz_s6;jK6imurYaa$7Jf7zSsTOi9`Z1e}&Dmfl?5I_1ItM5{KGhR@-;2}jLRIC2PpZbT+rdt9_PbtQXdP-aD_YJn}<qEn5?s*yF
7r5shcIQnF>o8`0hySL4bM91AdRF0Jz1s5)uu3SdlAGsWk;h`4{W0=Fa<Iu(k0$Z^2Y6O(*w1cR?1@E}!=3YEB|dR$;O53BvVi`kBI}T?OTu|lyEbsM7r}#PVeA!Th-~%m%d`GlkZm}BT8mOo;l6R%Tw`!+hWBW%@3cKU<43g2pMJ7`SAOuD^uO*YSHeEE>-gUd-N49}
zyXt?)>~t>L#W-C<cLhxF|Gmloao`@AXQrL+)h`RT;AK~M4NpNhwchzSt29dVibNGSIE22T{}MPve<z|_7eT8)hewngOPoUQnGr7Z=vw=!2w<))AaB;{6a~sO+ebg<h{S}(MGb~J&6)L02ac7n8!;fw>1ynflH`@WmP9H@aa)_&S>;of9;D+ONO`qh471Qu;h)Q%k605
t{5@gQa_Dem+^6h{0Q7+n2f*%ol(kX;PKY|^dA5Bp?>(y(6e}Ic*|cZ?5R9Ow#vfa&Y@G1gCUaw+v$v_mXhm!w5x<i|0Gt~csmSn9HXr%IniyCxyn~~<7+wyM5rC!Uzh^O#`W7s1rXpid8i5~a2ZS0ljlN@ne2?e2-%@J4Dx~XtoNhQ7!F0$6c1hJr|5KdiVXD~{N$7v
Uuk7KWbttc-Ln$Wg|>>-k&G|_q<#)`8KghKlhW}74bXAc|K*pUgbL!l1F&CDX(m?N?Sz!{ufun{qvwy?`2$}LuX#$_qrN9RJfD?5?1uV{c<qn<wqcVRpfwy2PFg@FgcDU;xZg?UyE3S>RqX7co#`3{+HHn2zo=zgGnm~~yn8X8S6}<d2VkOv9k_8pS3F>LHxn!NhR%NW
1!z74+vJzWiGl0j>v6DXFZXzgxZVVxoDY&TK!@#siA<J$J|p8_<Nnl9ZYMu|2H%#49ps$Y`q&A)v>@@(5c@Zl@yy);EO3SAY>4MsZR?*voPXhL2|7}1^UUM0*Q4%P>mcb9`~>t<Zz-VbVJGkV>uUR3QU>L2y^(F7cRe!8;jji|{i!p8qEmDS_x+p9V%_a0@u&C5j_a}O
9(`VHr_d(9Mh3aTaJ`h0&wT?|N{`n6LMwzbBIZH1gDE-x{WGYi8|0e==CU}mQ&76|?3;8X<6j)q*b)4z0bT~Xbyb*~`ql$Xhih&B8_&GWpNm?$nljh_D38e754%%a74-Y)rU&?aRjzMp?iyCx$lX39Bi;{H!`p;-I7h_%tzBU#rMbe>Sm-&~B75O`pSxXh+o!-jqd={>
dPNTUq}n-2Cm>_k<aF49^8lp3uC_-Yw@gImZp9Yy<h3f2Gd$x&_}B#UNj&p2Kz6}l*AmTL-571=MxiO{NP9n6w)^#=YKseNl<{KS^$OsL=gDlhwJ1@$1CQN-5;-iD!fHVsBJ48QzYLF!5#Rg5X_6YuZXvS88ttQJeM9$g)K{<hW^z_~1^ZY9orJK9DF#E?q`R@kQLb<M
_W#gluta7MZWziacQ`?M735pRTrUBQMo4nEfmv^5J*(h66=60Yt4w6<hy8SQ|JPs1V{5As|F`B1y|ycccL-HL(lh9@LGa)L+}+;Wr(ouPB@U0uC*ZxkXSQ>k^I#qG^%tEZ3(#is{cLUQ28Oi<7plTo4Lj?PW<3pTZ`XY-&S-6C{d7FDH+K1wthR+K{;jrJby2N~n{_|1
YVYVQ;^Ymv#_Y~=b5RBxd<mHx_IJfg(*Bk^aG^ceCM|ZothQ?}2b|BUN-x#r*vP8sUxRVkIlA;=uUQxJ#u^meOK`=5n%{k_Rt5i@e?s5$fA|5Q>VLhzT&SOHXZeq!sa7+8iC~?;h^(9Xw`B4RVCix)Wiv8YX1GyKvVzsnE=`VjgP+(sRzdd?epLhX=_nh02YmOx{bNZx
yzb~xwLOCS!Bea2xPeI9hqpEf=gV)Cp>7gipMs5l2S!;a?8GYo53)+aQ*;h&aU$bd2oD|yC-41m|5bdz(JT1IL6EHg{3H#Cn+sO=FL}eN>fONy7mDpxe~p}ENMN(Pk-OXX{zfsLW|kI_eP2NbE@39tFwz$v?$1eDrGF4AB_;C7Kh;iaol@%=S0wC*%K##m0+mjqO}cX5
+gPDJNN8tVGk`T?@zlAX?`fjpe=w^YQrg`J>;Fk-2a{HT?uPd~=^2~Vg0pqs`)U;y?L5s46yRn&xDKdZ7!0||Sgq5U?TSkcif3RP!x=#feDra0P-~vxc|DSRExBs6ZyBrOhr=TmXbJAsmRZ_{Rg3F8;l%yR#J@%I9GKn)Y?3PUVO^=Vmo1~%se(#ezaE*wda7ARhfGox
FTbZ>ODuk4VhuD+7kO8zyK*jLtf*Xc#of5*XZO6Dq}RxfndE(|VJvCg9Q{;Y3#aDC$;)_+z16Uo{6#hNXLm&7USc^x$78)0@tAq>4da)%lz3Fcm{Yhk@=w&nmq4{$^}qQUGDQZcRjEoYt-#;B=-1C=8+OVi70Bnmhpr1-Z09^o*ZNZ&!#epwmH%8~Jp?O@^Rtp^tS@#y
peLd;^0&O81Ico0q^k9wkY{Bux%)DAvH6@KzmRk1`0qge6mF7q#q;yy6`RR4cD6iiSl_P3b$zH@l|^&J+G_In#qs|zp0|k6KKhsc3MG732D@6(-~2Q!qhCyH_8~7=FTXSX9Y$S2I+2C`_5Z^^U%)oULDL&V^J$n(a#Z{-FzRic>hAc%evxY@rS&7XLqFq6H*}ix0AuEp
U2g01vFCi@=mV+k^T8*V5<_3PPw@EBI#yaR=Fh;TyK<HMG?{pQ1*E<S2WU=ytc5?GC;zp<uHU*U$%isOzi5h3iTqCJb@BrkGFm_6?o-?o+THKcExxuZ?|#9WOVkkjw7vqGv?M-8h5e9)(IqvcF86&vBt0s7vELU~VIQs2F|M$laznKM%JmVH&;#x@ksLT0M)sa7>*s?o
Z~3wQu_%i>p?h2%&@Co^kquV(VpiLioYo27JVySz0E&&mtMbZFp6f#_23v3?<2LwIu?JB;o~p9zg4eHAdrNRe|0lDpCSbs&JbEhefBr8S6Z^uobdR{kF#0<3FWG+(45F)S@y4-A%4z;vjfnmk+}TW~%B)x2MZUF5s<{SkLiA0jCNW2vhW&KYRef5R|4aONqrV!xhF<fs
F1i(s0qqBqH>;qK-tnE`8)IdG$9gUvZgZ5mvNt1@WlY={zcOK(>~w#)H?+4-gUelIuCj=|b<ZZ#@YxMu&2;_DXNg&Ng^vD#AFCgupO+GOUI)ty#GAcG&j#Zt#7x!<og8epPhGj`3%lvwN8iGiD#kU8TdUStH;<d8R?(t2p7}le#k#YM)O~IyKA6&dBW2u8-@_#n+Y@AO
+b*D(t`p5a@*Ue@_l$IuJ!H|v%*H6Uo~*RZ#mC0SintdU>i{|H|0fT~s#`(o)Wq;7y2G~(HTlN*D>A~rEK|vHXRR+9{$EO-(KF$6@D|vr1Vnly>|;%fzJ66plb3f#V`Hx}XD`HGjpYZePJ`!#7<CToBSXZVA!|)U85fcJ(J^>d3SV8WyTjPJ8zbMNmGyNnw*+H}iM_$y
$)D2^%U`?PvL#l5na>sbgYosm-i;IA_Nm=&Ukwzks?DXK)&)7UNqIfs-vzx_X<=8zU6L<dN)RV6(NG?=DikucbB=2-3H>f@RjIg}3_oqEg?x;-YwkLR_tWnZ$8nNh>!3)sxrr#KZqieG$a|8`ZBeW7Qx@CI7F+kppa-Hhe!e>ZlWro9;>)%lKTmi=RYw-;K6wvsctkGC
AYYMqS*brIbcp*vK5<uc8&7bAf4hMyhqV(Pw?MiONw0CI>wc1c<?Ca~gIZTM`@j7q84}J19l=M=lQI4T5ypi21t0spMCEpTd=9$5Osrh|`>_S`kMG0G_J&1GhEpZ8PTS<V5{#^jn0|Q*Wa$&@<90}LVrfw5*BNv6-s>_mvJhTS0!~}g_mvOu=waM1B7<MoD)`xMX7w2v
LEL|D-7$#V!&sy}8f=)X!+#rU8FKdf;(Z3U(C_kZ_<U}PFXYZT>vNGNu!nraLn1!WRt88%aC9?cJZ&1s`kKcTi9VMSTHJ|_!wVO}d^3lWF~?!zNA+dY)+pU58yLZOm&(nxDokYHRuUiT_1XKbB4mWmu~#SQAlCW%9vpl&Ou3(Ab3>y(GB#FG`pS<{ZSs57fc7=yyHNe$
36QIs%*XOQWw!1j%a8M^^fUK?yXCE8?oGA6H>a7iiOhMsaMmHhCZ^}wk<0FD5f{&_C&-&RAaMv!`jKA;3iOu#l0c44OYHrQ{nMKgbXKiljSi7lLGKd}*`e*SwtXBq#5xXl5Zkr8PWww&UCn&&<=LA=kGkRU3*;GhA<FB@S#>xN<q!zJ(&{woC-AP>;apt_qWn*JLy!0m
!`|vxVE^{+`d{)^NivIdOkE0YFJaD#x~(9|1@hsc#5K_`vAnt`F;8rdKE+eL4)5Bn-9ea?ctf_py7&2hJVh?J;z9LM0cX{vUD)~mPpIG`)-jIX*9DWB;~hou^-<h&qka}ku1#a}nB5QE0J84{z3F@Td;Sgb{R!AgdwV|&1K7!^Ue|B%`AdFrs9$6|fD%H7;nT$bUVTYE
(1FbNZ{Tuu=5Gcp_jT>>bGkxNO`YtD!IGa~e0^fG{hH{QzAXotwU2oEiqZ(nuS5$JC9@vZ=H7+fQT8_JX4tK~lU(x~jBrahk!x)EjnGGEo}Yz}AM)Qzg;<}sslKgC=K7$ce+zGnH|x&md%P(gZ^;T;P8928afjK`u=-{y?0V?l9TQtKS*zx4>+$V7-0^8L_UEXF{zOn+
vgsB%BMV&&rZFRS-&cyNxD<Hq18pGR!a7WEoa1?qp=9@k${6>t%w>L>0p4XA@+^$|HnZ@PehaH>4?b-q-_<0SG?0xT-a^+kdfKgo-!+$t@*_`uQ0B`4$?3*&haI5*t2}W*Hx-WOLqD9PQ=C<?+C*^UxY~Ps<G}Z{9CvMuZuwd};Q_<7h~G)>NEN&1FK9k@+aE@4%(jlI
(MckIa5$Aa4Uc>mMVMDgNm6}s+c}UEmii@3YzvX!DD2QQ`<vFdtIZhSJXlN%`B4Ues+F+f6Fl)UFsQFS?sgIZeX+zK=JdWyfN{+ObsC5F;mICWxba*&Gssd7&#DNr)nWV%LKgap>^BVkwoR=X!cfrQ6JJJ-!4qbpcDu+@;;({R>C?D9sLC(!oX4@jyigHJ{;xu+owz#_
qG1uZZB^*o;Oq6n`?!CJ&)irx4>q>FYA4k8G!JlJk`WhZ51$oFjMf6NeV|5JKOxlT%?T0~cJi=$x`rC=H?WfJiKr{Ju*y2MK4UEz?+RT31}-CCr$d95B&R$sOI+qyJECxvE{krs_VR{14~r}e+s@+pqOw;9W&Pjz2vd>Po69<jUEo@!h{W?@EqZszr`1E1ib`U(zN*eW
3NO2i?pTHb%<jf(PXCQ>Knx}KFG_8gR5Q3tXAnRh?tX9&_c5gexvYY~W8u6*9<lRve}ImqvDzcB!$xrQ-tv+=OI}~(Q^*A=3~M{-N=l<xJI$wmNh|lIAE7V1r!+OWDXG7YgjMJ);mp7z*fd?(zhS#V<9Pl@iG**sV`i*1gUCLrZMC;g^hHrJTYY;u;pg}&vH94ke>Bjg
)^cv6jL~(VMkSY2ohPXal>?tGBc%f`O7pB5)_gYdOt;9-r9r*i64N0tgIU_k{mY$SaGzTr9^Xn{=l5r$t*)q_DQVo>K5fkEOim1Txvy4ZJ-cjIt6-cm?0Lw7(y@I~x0&~vSU)kGM6#Yb$@uJb80=g66PTQqoU~r-4g6Z-zKZ)Q_BGEkT#~s3nm(KjO*)~N0((5hT%^PL
n?rrs?BO?da{GbWdf0-n6X7p1=XJ8g18h53u1Ooe*smcIHFy1Gsef8Zf>HO>&Hy~_u7-|oE>zA*6*?RKi}i27S1yGou`{W*|1zFu*#JtL@+>TKv}IT+|4Lu?bLD6Ggh(jBU7zxUWPxl&?WB?Qve*5s+oQK0)=##zu}q;awuarfsl{+Mqu6_ie;D^^yd@7Ab(h*sg(YO1
MyT)OJnKJ1#p5W0dti43>8Ri1pVfUEx#N1Gf2@CcQVbZ%T?wlW)*1AiTBM!eN$fO>)dIH4@dvq!b;a7sbG)v%qyb~yOmrLshs%LgZBb@ZPz^7mU_Nm*-E%Ti{@Wjwv`;4u|GyK?pXSDYuB+`!%Zg`g<u2Fx`5s15f;rfN#itWL>101#+B$db;IoHijDHhFoL6nP##Ogm
J3d@}O9)<(IaE?h5!Mf`fP}Ulmn`g!ehe0p8N4kfR%>Ak-eM;Sn@Su$bO=83AnawGN#>aa_Aev*-jWotrkdhm>?XxPA~BFQ)Kl}}ELlppX-cu`%*R6oy=GW$O;~U0M0Re;XH5UBQ|roVoy;1d)K<t#`lmn2C_BqOz2TGgE+wsDJqVS6l7}5}Hy`d7x`z+vC+F|S_C-P#
GQ=(;t3lY!rcHGge65S@Ccl5lH*5M9t{-}-w|4O_!=(S4UkSS-(}hS#CKj<)FWkCeoC~`#j5o&1Q{fC|I{7yA2pGU8Z0}+dQ1df9qP09rwjPQn^j6CzS2cx;5{|_+;B&`)fn@9ChPShzFX4MB-ThEYu@ITtcFo)AJL|IgfEoV=zpAg+uj%*TVOI@9AFgp;4?VB5h@BL-
GlHGbsrlmy!Pn}?`fJJf1@01gb-DBYOYPt*#!Z&G?pdBCH<}<`9s`Zq;Gx+=K57P<pNEakgKyaRt2XH3P2{Xyfs1b=HZt({oxVBPUD0=S@5)$rKXG+JLG9)iMNQ<2pA;R{^E|;&9jB>XPkiwa#`YELD;?N5Qf`xLt!s~+drT=WsyOQ^X#MO<F;n^RhNgNEHo7@+qvr9m
<#OzuC|hi{yyYK_>#5a!XFtsqcF%(=4e*FTFv}s~eU|mY{TRD^8nRARu;~)BG7f9xfq|Sui$BM|*0t%9pDxqLZFQm-qpo0XxmYvbPOkda?v8%#dy_3INR#+IWXwu<R~@Y`tMK8Mv3xmqE7WaG$?Ux-{XnQi`h$B(4*C_~s`Z^H${bYF5zK#Hak0O&MC=MUP|uyTs)kWc
a+7tgy(2UIJXa;={ABV<D_;rZYUYY-E7u4dC?9O{hwkxH@cT)zr=>4{I-*6m$Mn$Q@x^d@|B9}Z3yIHyKJSo4UeTW!RUFZO)L-yv^yMgC)5FeQCzoB+MSSD8Sh`qcS?iAKDHwJ$7)yQq!|#vnm)nu;OgP|Et5x{PjN1Acg;yTN{;1sbSzryFViEpdL3c%mU0eA<y2B<)
#rDRQft_iXg};cbG;W_89#;poU*GEI;?L9l87&4QuOS&V=7#W0*6T1i*6FV~U{dyevxqD~`MjVhb(`;l$JdGN@(bm=*modhAHPvPl$$<-ZkOt)^b}DOcPv&^r^`HF4=wezeCXS8Ut`fz;apu&W42l_0OVf^0@fohejy*imzu=R_|x`gpFGza&Nm?JXG(AhSnoCTL~dWg
pZ8zM96aK_e&HL(uKH_|;79m;D9Btq`7M0LGxtvsC+EnM>*24*!-@3rl1%67PktaiUxax0Ojo$=Q3)7qJ^!)%s_R{E_pKj=@~-TP$y3@p?nji?K#<`Pso?8|y{pGG7y9;DP4rpu+R^CyFZE-xNphm1AL?w8e5#-MdVaj-_Xn-xpv3vBpu#cjE>+#zvHHG-U#TOdlW*WV
`d!Xy3S|X<=J<{NzCI~y{7~OLbpGptx~`8OeS)T$8qVK7jnD3q;=0x^blak2`Vv1W&g^tnJKgiFew~;aZC}=Z1vcjMEB$-2+co#=Wvs;fNtvW4iP=}Rg{w#|xFMO;_I0lWC(e^6;!xOslQBv_xANn8_U>?opGto6`nGEh(x;XYZZ&8$7PdT48%NW~QNL?3*NkgcBjVaK
w+&GVr{xr0dPPS?X~n8*wZuoSp<^n-9=ec8FZ&iS<_z3>uboWxH?Utft*yz)@Rv{=-})2&0a>J3>~Ji*9|8KC=KKj(bP9%d%Fps?(KH>Umb;-#ncLaqh^nCY#?Udk9(?2r-5M2yr!B>wZfG9jwWOT&jbxL{A&=;Oe@c3x&JMXVQ7viB6^iOd+70{c)+Ul&Gs^3}V{C(u
CyUzK%>0tp*$&hLdKOzBLoue3@~#OuTvZl>lk-8}+u+eI*8&yU)@nSuJyK6Ul1{N?Jb4N7TzCB*Om0Vv*9I+0frmroj!$F;{vfyB)`_6_T_SW1G0|N9M^-<e&q(iB4xbz}Q*ifVP_vKx>-S4~a&B{NCB^)Hc)+Kzl&-bxfUh@kPs%;{#gFIbrS*3i7A5feoZR;Yp8qw7
@w;08=qBXV<67LGCC6m@e@vYR{Ey}L|Ic-QKC-j-j_eW27HJWQsEkBpG=vl>6eUtwB`Z7GL?J|0QC4<H_LjXrpZhxh=eg+n`#*Y+&v@VWeVyx^*Ll6J`?}8YZ}DW`OA%u9dHEP7QU*=5%Wne<YZH^({Fnaes1v{0&(+YraFPeS=pvu!SIRe`c1Q$6NG6(Vg*U@i^RhW8
?zI!xH%u$K@^T>F=yv#Sa?KZK1PA!cOFGy3o{=LXnWgLeT=@${Rnxb0oBTw5(`WJn{m!s&+p5W5!Drs&>9_IpJHy-BoP578Jk2VAG?3qXJv^+muZ_0(O>OVW$IQZh)Z`jz4F4>lx%G41geHDMT4+l@0IgRDwev?<+ejUDRHl(3U};scj;&eoHpTw0i`D3^fTsEf-^eN#
T?*IIx6&29pzF&_jt#vwDyUVL7(ga33A)e6la4Us8}Orb$u3knw5~D@$x$D|YYvjftrnB1#_9S9^SX@L+yx3Qiu?P*Qdh^zK)ngyX|IdIo77QYnC)__;D$1~AL5><{A4W^rG*=5sBCOiE$5;X&cf5*KusKg8C=)Tm_f%VmuW3>;zBe)Q~xl8RnWGhbO`=;Osx*$Q>bj)
SNJINT~fN>3;A6qqIQTZiLF2NzjwQLBuGcG(>0s$rdX}c{8(n=Z}RwRqI!XUDZKBiOPp_mLtk;Pqam00*Zk{li$2c0eyAUkb<@f?o-C!TB4h0hbtUZdR2s<)4|yJI<`X-I_XGcbJ5-!I%-w2oUzn48<EQI0x(o&|PR8ixQk3WJrVqlvRNnzd%Sdy53U!><-6NHlqdH-B
Z-iBN)v4MDo9DobMv@!u16ds&upEz`i>|PfQq!dqaaV{;mdRBnvWtLuNxr=_Lc1N5@>b2zKgkpA)=cgQ__a9HzfB{y^QQpl`4%Wz6pJ5I+X44Go_ipiPfLTPR;l%0T5NkpQIL<iAN&>a=y`3W%gNgrVC~<@tEi|Jp#8_vMt>*kEWG=E+-gTzcbNyJ0UkU7oSTeKq+{j|
fk+)-Yq>%#_6p?B^ZFVX(N0%}+LMRip{qf*^Kp511#D0DnWehR%B(fg8swxq^&f2aO#0BJr~xW#9#-6IHS&V}cQD6EYMp>=1uYTo_o{X$m(9{1vJH><-W4T!y14iBRre!2Yb81Kb8^PpewN1G&hMlSy>|-WLqB1;llm3dV?BObN=-g*RV7bzz4dx5?10Gw6UZxehJ3hw
3Tv3{K0}E$fKv@6x6Ed4o`3@^CcY;!MhVro(}z<9p1J*y*t1%z&++7WrI-9jOr#2xC^G~#*;gJym;8clp3-4ts+WlQg?PY9J>%~IdEX<>w_}Zc?y}b9IV7yF-VSSIreYqIHQEPl^Rmned&+)L+Z$xc!rsQ-3#%QbR*~-l<C%rG=M}54@{0Bc`I`7^ejS!vF3bHCIQsWN
fB8^f`a<X(mq^y{4&y3nH9hgkc_8X-SaC7t=<(2})ApuhCi689{iWYRTiSW3X;Lv*ZaP`@MJ$nk3j09L;fdxysl%1cI{z@2vl!)fc+CmzgJ<o=E5GC3)`QIEaV~Rk4GvNXt!}lS^6CY@5KCN^!p>@>RbiAH)hdHOEK|_;ck0jB8reN}S2~K>`Y6x-J!3hl)yR-H!rcBF
P7YlS?+Pyv4GkH=5I))0uY}EH)Cb7%Q^3AX;mlc8Z6dbfe5ZGo?f<d!BBdm|?7@e|>!GlEm=&*IjVJw%w_XF2>{NVl846~iB5kD{&$T`qJM>qWaa+`VSt8!@MoUy&J-%~ie(&@zOAd98vy)ryMay<j^RkUFJo8Jdr)qmnTEfpSs-0f99oid+{r7=@Lnx7d;PjUzw_7eJ
u!gNZTK&H}m3!~3zNHac4T$(nJ4v~oS$|o2;VlKEUO>Uj{5%iwbw;g9jO|<Q#?@02F;Bw5=lgEtn_J|hzAih~`(8ih(|6V<ZFWt)XTw|41vIj^d5Pe|0sR%<m=pGBWGCKM@a(n4&d{Jy@ekYWo1Iu#?1nS9yNT&ElEF2D-w$JcChMK^JMONEPs`I=?Ir7TUI6Qq;Mx1*
nR&Q#b3CCR+H?x@a1F~?*S+i9wSd@e)(+B^S#9ACsI3j;gy)UW6aJk3w>}VuwV7+7R*vNYTe~VjG~LDyo#bu(6Yp89Rq^su%=+!nXKSy{h80vL`ZJ+CR_F?TcedL3)j#!3DWfg?vAgHv?(Cwu9qQSf36+sfhniJIL5hdP-fBEYt}4OIW#tY#Lmf0*>8eb8ozxVel1nq|
AB<1m2iq;;%KIbI!==1iA4%?>b4n4`-;&5TS@6?;)J{C!X2vFg12@3E()@frNTwn0mnR2Vm*Px}vxW}fX@24fr*YTa<SO%t#drJ1-C3ov3WXQ3P>RrP%ua~TfDuPLX?EiMFA(uOzfp!<aDxag9ah9w@)S+5&3GbY47uT3nD+g$0`0#ItV=EbcYZ1gK6FW~o>@9(AQ20n
fHNG15hfFBKXb3u0mW@6&vjxkw>&^}mjK5zGxh<f_2v2wJ~lw?WM2-L*DRI)J^k&lvS%IHUGSnL7-<2q_qWeVIXtu$KDixaS*XSWQiWB=5}~?XMR}Z0R3g%?Z@txs$s~i|Mz*T=-}P;+HaS$3xl`*qDV!WV&vTw2@~mdzA);!T{DPK#gik!l_qKtER>{lG-t`lEvvwQr
BztN$o+_=h)WS0Bo*$!!xO!QAEt(-etG#(FK?dB#I7X4HUqtb3mZfm>p4?|e=r?|u5v78YSgrW0YSj;t;q|A%#6H;mcdHRgR=TKG@wm7YN~nIj3Yu}R-=e*ur`*#rR*t|Vj$?~OE-$vJ3wNFBt&c$yBKCLvo@eL?f=)nn|3QA9#r$UjvC4oK4xD_Lm`p=l*FY2etnVe3
OL#fz9L<Wa`E%0AAB~?wlOOU{1GN=%dNZiwp`c`Y_(EmIV3n(9hMnqfOCM$+3!YJ#IoQf?rIC@$_Y9QjXd-O~ep=jD_lr|3lgHdU`iZOVPcx5|^<(#qR<~6OHwpeY0bH!XU1z}8wn_)aq_UG-C2l4btS2Mz>RPa{X;w86ZL$%SSBrd91i#*+IkZ?@Br&6V+rKFfyRK-a
_ZV{mIdUbxw@*h!HQi%wm463?*GBWZP0~cJx+SvKFCbG^wmtxGg{_)IUfQC~;HB0H@fLVg4s2@ctW$OWB=0+*Rx?RvH(d+3m%*me?p`waF>Oq|FLR@PR#;p{b#A8Mt5G$n#Phe%$?#Om_1EC1Q_1pk2-p!?*5!doEyG`G2JW_r96LY7+hA^H(BKF;IlcTW2gpI6`tsVy
{{-^>j8~t>3wNR?A4nLFYN_x3ReQ(!5O+QWFTCZap}<!XBR%Al&jF4l;1O4e+MH<QkF|Hg4R=OTC9n7U;j#nVH2;Q{LMJ{gE!})KH|%FUfdYBgYEQ{E*IU=>OkL<Rq15*JTv9r`w>;~=66>q^ob2}w-<r<6m*nf~>V2Q+MqJL#a0}f>=zvcCWuE3S-%&E@^C0UUeGuQz
$*68?A)O>6Try8mP?z`*<!{;IC%{d=*Y^H5>FWN8Ka~_j->%Tv@3Pt{)3^Nwa%hXB4(>V0qt}za0Q)}-d#PWM7u`O!y4<7W8?yOl#LjR((t1CtcS-sOaX8y=CkMZv{Uog`2$z_zw*SFux?4XatHM!VPRARfp^_!)tR4hd#q72B9iq0n)IX{{z|)VUuEV-K*Fk>zHXi+`
wgHWr$PsKcLF=i#qj@u`pwoSA-w~84hBjHMT|p%WV=WoqFGKyaZiE{jRgrqpcI-J@Cb?|bc{l8Pk6e_CKG|Q=>+*`euUT~rzG>akZMXeMF}{>h55>>86>`g2Pu?t8zB$pj68k@`<@90S$j@+%qkYMLxQ?!Z`vH`j&5X`K-OQE-aVi-cy7#;dyLw5j)^Tz2;dk1Gd)s-m
0@9ZZ-5aD{qjNwat43$_{Q8iGANDDT_=j|9a*McueCQWTp{T6;iTM4CeAgb%R2MbVQ0Kb>X#Yt*r>m#JjEwf*qwTiKL|NwFlA(B59a--S%69KVP31Zu=uEiZOS;aL07nl+jbx_G)F0!|HQ5z$S@GRpq_%5DR4mYJT2xno27P3y8}H8feek8fuzNq^?LjT$a>^_}9hJIJ
?ESU%b#6%}vMO{_&@LZ^{*lw<sl?;jRQ5=DH&Xw?x1W|XFxuggEY+<pht}1za#el>BZkX7Nr?rU$oqb;d@7@i3HeXuuh_V!>BrRaEhDHUR;{s#YmaiSs4i{}$FMiSUx8qk{dpPVn);l?{w=h1P57^A{t?brbJoczVs;DG-|SA2BPQz+dCcmtggP(>$OVZ+(<*ZH6mViM
F}odHs|CikO1coOCYB3oAsOTo<qhp7FM+;xhGH!obv|5WXf$8;>s+$>qbRZgE(2F;DhcS0r|{1+@XEcR#>#2NeTk<re!74NJrNzyzoStJN8wj_^&$7V{-zT_t$uh$T6Bdm?maO0XY_*mgABNxnV$_my5Wn;XMUvrURsf(j|VPhxqS$JRZ!09rSPWE&J~WqH_pXrWkN#l
xCm&|%q>AxW(+$721`1ZS$fD2w~+X$rro6pSa>3`o;n}sw|*lr-XffU1$W4v*T4?zJhB!ftW9pN1@6uVj~5ep|3r`Jzj7wJpcnAZYwn~k<#K9$?TCV^1*R2HTicyQ?!3=0iI@6*KFLSm?OS1AvQ-1P0?U3H-eYxZuJWlKu$x}!?6dfZlYu%l9)u>po&2r;I+`oRU2FY<
sMrO%ueCEeI*@U{t8eMo{tI};1n_k_+3PuP>oe9fB{{I#Li{TY_uL&iFq9`l7X!btgHW$<?{^c2M2pqB;mwc?`iaby2C^9MYDwN|f-?I6Uzz|%Y9xnv@&WEUu*0g7qzOGG4(Mk5Ck?r&2<#=h*xRN|M1%Dk-Ri$US^cRqqr-lBLI?MqjO1xs@tN1T-VU`Bj-BAZ?W8D}
a1~TMLS9}c`Td>u<39YcF1f{t&@A>IJnT$7!i<!$Gr&?i8k0~KHgHC7OFts1xr~f+qJQ(bVXmidBxxYY=k*@vbv`IO2%G;5Vtpoe_CF-T2Qw3)rhP7h)kVcPPH7o{@+@y1XBcBn9UcE3WkX->h&K4+SZqAecnQlsB+X&|gV6oWq$$6>gm|td@A~|%jJs1mBq5v+T0tCN
Aln?ls|$pFDu?m#(;(AyqL65Gm3+adq7+M*<*WHO@bqfTN^|*59w(yS<EcKE?_f=t<x3gDowqTAW|ufrxIB*SZ>aIq2k^6pd5&E$*=nJ`Nk{l*181FSFOW|kgA>h<E0c95x<%M<yk7+CYs7pmK<~eU0(e_nyGHgd+5dMwA`W$Ft#U{zIE|eOzN}WU=b~CPKO9cf{*J#Z
`QxS^=gPU|egv$)E^+*ut!P9M41Jd5aQ$SDuZucq%9Y#Q-6LW<ENrj5)sotzZO|bb_)O-|v8ot+Hj%#{<8C>nJXWaWGKZSSEy#wWw1}Sx7w_Y<1pN3GOXtu}8KrWS#Gp>^^yRfKeknp<pRLTn$xuf&J=w<2(q-dk*<fl@VdQP2k@}DxmY+eHb-K;}7I)Be(O2-$BUrCk
bjV-iNiw4fhUxwOKlcA$4b#KSWJw|*OW3#Ym{@)Cdfcb7Oh9)Z*9QJ5vG-#9rlxhZ!SQFA_h0dg_qA%|r3+s6H(6|ge&JsxLbm*W`r=L<js)htHVWb)GNJ8F{09py)!gzt_+qN8ql?A%g{I?E4P};{1|ez=NgtO%X1WCT2BV#(o8<Lya_)`0>w8hCJ#(jycy{LUDv`5W
?R-!gW;kCsGhk<)Mu#e^owQ+WDsTZFJPod%SDI-tcw(XGHVk5`wuezX274(R_UpyLL#>W`TC8mQz3lXi)#~~!?5vy}I{I3USgF>jx}JQZFZ!K2*8k!P%L#eIO?AUH$^R42fD=8<mD`c~Um}Bay<2tTzxu;>YKPdG&0>^VN6_vZaakQzqG2VhGQYFI59R*N;aMrLP9Z#Z
oqN-L;+}H#<ze{Hzj1Ho<9WiWhP~xdch^I$s&T^I?nGxp71hIPok_Cs)uQnJWGx7JQ(s2Owei+@YbSj71vf}PgpVE4ve6)SpZh`k*bXaa`>e<5c=zqy?oblWDcZRoQ^8h8tr)&o25oMBn+U3$;o7!Syd&ym8;DsCB{^Hpfk9PVZ+A3$g}Heiy)(s+^P^CRm82&T{r27S
afzW%NUWE`+R;h1PUOd#>%HjNGU2>YK4Q8FetHG(%#CME1;?+!Ql8@K)8(MA??y+Bob^(xrp@AssLi&r(N^>C?vJulI4Q+;0cGGCM?<yhTx9yA+L~G4kFD%9(i5QB2A=ach_{8m?}x#(vU!)>{u%tK2F$&bO!G(GFD@lGaOr=wReY$KZzoYrxn~6FGRq%$XE8XDoxiFW
`hk_QU7gsb4$pZ#y!En9L?zv9cii^}<A(SFQrpkds&0^+lwnTqo`1YkrN{nGOAbhVx7$?_v2)nA!+9Oo{zE5$+J6vl75GVCd0FQ3WUauW?#ys^T?;0UBC7Yo@ivgbUvUef%=+K{Itk~1qfqzPYHiu+L8}R2dnzOHWmU1t_q)PLlzgbbMOf@GD83e5QBWGG^@Ny)J~^m~
abZ`&M^UoR<d@y8&*Sc%;k4^ph2wO=OAo_|?4(paa$Rx0UaSqU)-o-O_B{^@9)Srqko&n?vQ%*$Q62l`YrO<>ZU6(FiE3(hxBr*zF|w7@JN1Qb5@+Yb8o~iE!uHOl$3mOcdR;ALl-BWcA2EG7bZ5&-p0fR)^<ZnZnpOa;@IJGv2|Mrjzy9(r*h#}~Q(Fg37tYO{0qd-b
xz)f-BUT6F=}@mA3%E9sf1d-dBlN>(V9Dby3AVk~zoe()o|4z~XRb>AuRFW#>yl7G%Jy2@iHk&7g#F(%X*qIKCG3<R-`x^=?=25?1=j0R_~cF<tRJJ1N`V&x)T)i=Wi+{ooeJ{b`lRi>vPx~q;ly-$F-C2>%B(-=g-~@j3!c@}PWEEO+o6JyjqFh9ow5}6c@TZ^tR(oZ
V99<Ri%)dq+3F`(Ofgj#O8JD9ZW9r;S6}dUa;Gdf^R_l}SW0`r*KccQuqTPU*^n$bMDt5Wu;~gOdxcC}p7=-+`np*?iPMbw2rSlW=|+C5o&Do?kH`UXVJGdDBA?%+kINvL>yC1-<;-YicaLOrBgo&Ez?sReR8&VF21nLfol>~r4!AzrfV{PuYwyz~ctbB4<z|7PV`85?
+KqF0<(Rvbc%Nq1*65B*Zaeq7qP4ZD>m`MB7gl(~l?9`1=lFNB5nFU4!?xh5pF*odM6{iGd6wB8AeG_0f50)%C@3A>6F2dt{0I7=Jmc0U{^&}=Y#PB@oxZ4xeG#sFf>|@`l;uj__!s0gY+GM%`){!HyZR<G(uA3PkXXAPJ1r!_Z|PV@Qbz{L%Wk4(O1K?YmTtOHO2=uU
l!=|>rp#f4-B1sgVBzQe`+Cgxm06%^NoT7x>rqTjo8p;2>m+#w2K|oA(8Br&u{ntR{k=XXw|su?@QS+$My8Bf`PaNLhfb~$tYT=~#>eqo=I+hJh1_GCG|;TFMcQD6z5b|g$Q4_vy>ok49|3#*A>MkUou=x?sN@^E20gbB%k9*!)b_}ghgbOId5rKfny9O^<6hO{#tD&|
2^VkVCxKWINW7bj@@+IZ$_ER6FT80jD9QeUPf12eh1NN)Pw<Qt;eT0SD-H4OKLjnU<NdRtV^KxP>MFy$Z0F8JBIz)GRv23~cRh4m!cs718{F?zSmHBLZ}&(v%Ka&S`YN(sYBK|6+-O;%LtRs?7FB~)w1fDc*O_iO7?>bi(32fuk(P5;;C0m)OG{$6BWTgr@IRpxy4fW^
8EyBI^-VuA^f&EJ22QUpXkTWil#XLGi;0ixno~<V+wJ-nDElPJ_J01Wh3ff3?S##GJa`h(ISn6QhmS9I+qr&G+e?wKMOV3drJr9AAM|VdHhl|)Iz&&CLCa}7eFlWurB9=c9(37=&l~y%S!o1Unj`026*p4e)QeFu9RS1MB;)Vw19y|->hS=)>U)0zowrrzBv+FbV8So@
Xy~Bwlv+=_pHTM=8R?Vc<}P@14X`ICF|!PoS5>P^J@-EOdzcjSH{+r@1?(R|6m-!JvRU4VdiXqO+~-|7_p*P>|IHJ8;^#`Is5X&!!zy9<hoq2O?0+Xdx`Oac^bh9U_TiM^DYt?vJ+aPQ7-Chw*!RP~J_hTL_}68CFX~32JAPnx_SmjapUtmuR?B|4o38ug&7jclevca-
U(}0e!Uw_E8$MZXi|v=m#7NJ<OmdSAJ4Ft(U4V*xOUFmfjdl;Yp)wgpyNyv#(;sA5bV#h{XUpW#QB_&({v=c8BchIm^}#tP$wtx{*7ru(Cw!3%XK&1A*zR@wzK(tozv;T7klKJLt?{l7Iz)DWwv+j)j(n%~4zRO()(`W0;=%CQoypVU{BDB1XNQx_K^rfVKjjNo4Ub*w
jWJK<$%}&j<up;}>vwA1E=Ou+e?<DA+NR2EztWcnQ#QEPL{}}M^%<#Tl`-U2(u+j+N_o=NMXBXZnD5G?3VKRaIQ<xz?-Rq0SnC_K6K3!M9I7fYSqIem5DpW$wtgHeaE+GqMd4A;fj7B>Y8?UZX)M{@pUIIw?`Os>;BejindE=){sa_QX>H-&15sBHA6JM`s}7UQm0rf<
FOi+nbC+L<%3AWMy%C9i2Wj4cmn6!5|0HwQRKN4x(C5Z(CnT447nA#e^-uaKa$ZWit^Q-lPWC+P_j}v7k)%JN=Bj}`sb#e<K^Dz`ekm_+xu5XY94-x5IM@`GX#@R;m`?#0O^L?di)x)LHFc!K?ug4T=@M$mmS_b}a#=cRFXvqp-W-<`t3sZ|y~qq6CwjjRD`183q(1n}
RzFZO5wYE|>T_5p2Q$1<A14dd0nK9F@2xg@^MoV*b1mav&{tqe+vHr_#m@@LF*$V3Xv3Aqq1Imqdv=nq8xRloOIIDO39cvcejXO^foslaf5pCI<!S$o_fi(*X&kzv-Hh{t)-&a-{|UrtCOgT&^}~MT)L|$40W`}fGF5gM{=4X)efZE;(03zx@GaSe4mhIi{RQnw9N3w`
sqp18==$;CfYp|oOjax{xwJ1fDHXjF_av*V@y7kHkO9tvnltR=AO4-4@#KT)jf8Et(zmRd7}0wzeoBAyHcvC$yZSD(l}@eqOg1^DgTUF#`U%>pug~c=Cp6ZqezJdFFNC_8*T@oz`mf7f_QL5+LDq!}mX)W;h+h!BKgv(>@0!=`_ru&$y+)?!3i3@QN7N>6&-xsA!=(6p
s3ZJRT%FIoBz58)`eHbrV!b;|JEoHDI+Xc#<o2=P>U`|*D9X1OS#+J&V-C0L{U~>Pi#7-kP7ey$no%))w>TDG$lUcH_QY+D56dqo;2uF!SWU?ohH#ia^|{g?%w`G3P!&E@9PPD-ky*#^y7G!Pj=s>$<jKA|M)&ACqNxRWa0pMfk2&~APWmyLUcZT+)_rktm)+a-Q-!?`
<rsmjg_hwSZPDMxnU=~p{3ok?F8y_>pGnM=mn;4;Ulnd@rwo7c_c?p#YkL-3;(=p)1iN}xMuE2v$@9^~u>N4|`~v@-zq<nTxt4eM9DX$o{`VQr_9M*gMX_%8KVk2`n5CxZ?xLuR4`7`i%Wm1?cWDFtM;?U14daRCk+TPD$xwMU4vaPhc8mfmKMmsk0?KvM1=5G_Y}1N(
Z6#?ht$lyIYJd!dRqf{L<4_y@bq5To6l`}X*E&c>IgV=TpabQ7mo=PUyBVtZUSWQ-iS3C#0t&qWgLq1t!)wdPR<ht~eF&A9MXKwA-1$j)UnZ$lC7P$-%1gcr+_j6$Cdbs0kL4@Bna{r~iMrCM-l?u~KGaM%Hr_O7m1NDNugP<G$z~AydC=QdoI5gx9@y}2eD@|Z+LQ5h
22Y0blucoKmE=>&NIw5kUy^mc3C}2ZtG7gwCfwyb=wLOy=I967jlA}Qc19Kc$URyI#{C1DWDN71le~Hw-ai#Div33L;RN102E58oyyfR7jkGUMbmv^b)v$tcnJeVubAOXF8-o!~z-`({1)lCP7)Cp}?0cXtW)SxUnRlxs_BR&#n%VBpZ{~BKgD9`+w|WduFN=4?a8kXy
!{r8Q?$X^J<kqR@W#a0*PQX{6A}2nAFP?$bRz!0=4V%0UlQ@On<c3ez)_4345O)%@XBAW`=s%i)d^=53JFEY5D?IxRa<HA=QMAGfu$O9N<sERB;viouqIn#CS=d=MPTSMkQ)e=&^ZGXYq7irLpl^afhxob~*Ga7>{AfOV9$kB<vrmi<SvQ~aY8YD)?fwgQtcxXg=$Cqk
%wCLm>%{ywmJjt=J>c!^bA8bBV=VqPobx#>lu<tA8aF|ORCvWJVD*Ba9plhFJtH2Ho;+`>+F3*O#nxeUwwkolO}Z0B_#iB#tq%2>;Kc=r^Xc*m+~6q4a}^fe0^fcY8@$Tzbkf<r0UGC@yC=UA?^YpB$-U0N<LvZ{)$+1EE(hQo4P-5-gbssww3HP3B7D~>b+?c{KE1OJ
gwKXbens@O8;9@VhrR$B>6yE01E%}zJ%H7sHm$w_JhIa~Iq;A}sD$2R#x`K`S@h#2Z~dU21b^zox>tvjnEg?9Q)D>VVFi9#ABFTzsFLxQ-Z|N4YZ+O2>QrR*(|p4C#K~~7tTdx)k58@SS#6KhF)gT{%UrHkglOs@)~9cl-s76+IqaF2k$%s7<dUJ%3zohz^xw2GST(RK
*v8H%rsY2A@sn(lE9?pUnLDP03r|x!aZwR3Yb}eg^CEt-kGo_5k>=x@O|jxam_ZA<*InX?H{D&CQN6RedQI<~CA=QayI$t2Tw=Z6teVyyp4!P#GHrdX+Yav^iFY(5i#>uTeL(iz3NpMd?@4*?T+clr7qDKYyY*pw*bS1*)7kpQeZ=tg&_(V?{<f9A^io5u3${Z^)ee2I
_Jw-D#br5n|A1%jfXCVns%fy=Uy1xf%uW{a&K>-*RaLL{-1aUhhnPLqgD+=@>N?EK8u;_`@;1L+9mIbGj2KKr=Ov%@&|k6q`{<s$SoVtAx$vFL=U(i#hAeugKDMoIqz;`PYz5^)*sph)`Axz{n~;O+igl+Q4azOnHTce1;_VmmXG8MYH*z2N{}I{u1a>SA4?e|QcG1p6
(EMQUI9MsA+zu;b_k<ejmgO&ME~{ywR;lP$t;ba!Q0vmrO{@mlr`Yfd{(FO&e=D50ZjaxajxEH<dW%&89DjG`RbuEVpAc%PMd5wwQL<kmIsSwmVGLzt8;F!&M#HowfcqbYN^EC9lWDN0LBw7Y6vJ=K?@(fW9JV}wC$7M!|J!{fchADdp$3jsjI<u}wnH-+Mr1pgGGV2m
_)Z<v$qsP*7}wvVOTg6m+~>=1p7bnFb44pLcRRH_ynm{`aO;gY2l#X`UL3z@=LE>9^FnX5+05KF{B}6FlMs3XoDUfSHUY}FV%)!R#d{g)Q}QwvOcyFVr3bmL;Aw`Hv$e96aLe6ntq}d|Ke~NVtTt(9xc$#uIjh^IRa{*?<p=9Pth|yDw1%fwlE&@_vA4fgA^CSHqT*V*
G2qf1u4q|fx1ZtL+k0{DnkaMPUP+Cj+))O%QJ+gb2XgI~6O!J)B5$BnSIQ+nOi#iYx05OJgid}V&`pJ4T%*Yp_sRlh>rdwRjDD=PgQPX8c%MEV>Z0w(A6B^!lhVbPu+BL@O1CE$*Bx;QeD51r;Geq99n{ril$X`&ly4#z4ubP$l~+;h1Bq`t&oK_3^EtCNk5Olm#^7&F
y!ByxFEbu{N;c@0#4Pc%?vTF@BdzPdkGJ7{Kk7Hc%}f}1H&L+TZFdt~F9HUA>YGRlbmd8WtevKCwRE8Wk(f%uxNo4%zQJ~f!J(qkiCI|yCXSFQ2@8^cO>Pis6l^1}MbW>yi7d8IOQS;4@Tpqhz{~jdMqQ7FvK5V5#OGA~ULN%C`uB*tg3L}MEb^rL#(fMDJr>q$jYHhR
!`^h;ZYMi?w_J@si@}as@bNBsk!LG}X6Pxy@sK5WOAffz82JhdueHvzezZI6Zp(-AiI&A<dPo^R#Fquz3KQog<y(J7t@^-ua!@<Q(%F@Wr}_7yT)H?e5IL0Y>-wBO<Y$m+O3M_VR|cakn@bk`(8s9hR@zK5L=C~H4$R9Ht)X*3({B2(%W?Po@HW4cZ2zRKy=w`g{w%)m
wp*2)8XtKnDZN{ZS0q{QTac``?2%VpS@L>G6x8dW%?YsMS=r%p%XQz6$hfE@$Yb@1#iz*kwzvNWt>_+vb>7d{d*FL09$!B4$+fj!oGYOexga~wc+~IorBDRpVN#`CcRfceFOlzc8d=~3c>EaAwHwwnL1r-<@1S}vg&cble96H)Oyhee+&-?5pp6qpX?eea>`~c$<L5G)
9o;lnRTlXdK$fBMthP*e7}l~*2Z19!eSR3xC}u60%>O*vda8VjuG*-zh>bmr;a+(ntcK@tpAq3Fw0QhReBN)8E##3aaW2^0R+$`^mlke~yaz_6mPe!2+6x6g$u~s<pMqly0$Ywt8(&xEYIFCf``vbJhjYr-`*bI~ZVuV#HEmD!pAY5w(tm++tR!jlL22pc#5LXbGBCd8
U)QcW(<u>lgX`BN^SmUp$h=$l<UTO73UhluUiX8%u8)ROzV=o;Tj)->U3a_JZO5HIAPqDzVVB$Hs<>wE0N%a{q--dwWRo8YUjL+5qW<wpeafn<^OVUxyF05N^8LB+_4iSOSBau$<=)UCG_}=QMs?agi)X=v){LVLR$K0G^9*mhzwm{U@{d;F8js6B81he`Q*l>Fr@IOI
w$|ViS0yX<ouT96DPVmD|BdtRjI*83*0(hkDEt=KmJy$w2RBHeo0GG---(#kvKDljtdX;QwqvCYR{d0JfuM^u*&RhiSuK*XZiDXeyZt-(%NV%RM=-`8#Liz|!K-bD@l6=DF}A}nwc64xp6*_DJ>$A$zSzH;eAqweZTFtx%x0diC!d<*m%D~87x^-k_R(eTO+Nbu3Ty<v
+Xe;Dl3X9ddW|!r#R6Yp%N*ou+g~vYg}Vd3)7uyKH4@YNB$?q8VD&!{Wqo<tBbrb5>v$M!UC6<csQTR?L~ovUgRd`RvEm~ClYcnWZ%GO}hJVsk+^x9mgw;MBtTike5uNu(TyK9?HoHP(llpSauK;zvm9ARMZMKtL`U(*{3e>ye6XZ`{ME~;t=$B;3Gely?P~A8ooOQRp
v9DsKOT^pXU~(^Qp%YOsPmm8vx^7V&|E1oNaV{I#@HHKYKHC+lJ=R1|SWoBraFYIFwb4(IVNdxN-9(-tfgE!dZn6TNdRu35{r1`%u3<exuY~Fkz4d2TPm1xg(QZfdk?fLVuDq5&(;q{ZedAL{KcJKMSS?}r>?gh<+;cMgu&n&$?o@8H8jS^DN{wX$UQrlZ)y4iF;*q)F
!uB5IcP!kEXRL-Fy~CY`=(e~ZV=Uob^(Pqp8dnWVuR}FGA&+|R3&P%ayG7xh*PY5C*YS;v_*F(&-U{aVIr)otAB-=}*EglKOW`WUJN%q@7QS`HJ*vlHACtJ(L)PVuS)KuFt?!cHiIa)7Iox@?lmHVnRFg{x^(t-WLoSeRK4_ASd(Go#x4i9)%jj~(R>f$8?;5p}cCM<=
BAbZ5&E%I$XrU*F{4>sK6*eK$%u?&gmnO=jsqXf#DJa&NHxabC=1X$l!@7WMdR8AG%MXNcOyXznt92k-7gum8WwN^r*8Cn%L&XgzYhJ`t)A~a?$tAlV!Hh@AcRBoSDHPOED(-9b0B)*vku6OWFN6i!ySc99k%o9w0@?6ia@8uoJmGWA=dWsazg{nU>$^1C>c(i{C?~A*
5BZ3EJ5&m37v}PDH#oeJwKt>^YA#*SMsT@O{Am_y!Tbu(xuMHoK66!lb{Ph<S?7EDg|dSPy?|wYj=phOWwUl8`;76U{Z>hES>Pvob&<OyweP;ac7Z#m#YU;He-Co*9<HASX1*JINsISxl!wu5C$xau54QBt2xd_kjrE+40WA;8ndEu+>VBya{mk89EV{){0R^L=<&wzj
=Ysw^4#LzS3et+5Kby%te#Af5!v)@lX?_~FM+;S8W={|$h4pW|Y%$s78D~{fOUMK6il2^J{hXgXC-+A+!s>(7ShX5h*+QqiV>$p!eSuwuGT*(`bV&jX|04OU1{ge2YvQrJw51N!cjdTdb64XLa?pJOa_;u8+nY>}p7&M-bF0_Tk6Ou8rseL%SH6bfC>(nWw(5bO-U#QB
-X&rNqI1XEnS6M~4c`&V-0S*TmupmSYV8Ei$>w5zlbp8Se~qLY>(_*xC#F@-z_o9|QXb&RUk1;u&d>AUcEfPq;9ERvyH@3?Q-Fm|yW`Va@Gk3^GFr>)RD2?{JBm-Wm(To~__B0|y*C4)CG<tkc=s)~MOt|{qgAzOg9X2p<@k=BN$N(fI}&Pg*oxx};yVM{B@aBdKe3+@
PunlG;e2D^l4ppXwQ4IQef*vE2MsztEtbxXey@mPJ5RQ;Rq=^<%QaoZ?@lMPc7l_9K%U&<e_`(PyUa4z=hfl9psv;qZj$R{-3om^8R}o~3-z@7%WF_W*3s>7Sn0b5+}i<1KF93Xnv6xjK{Q8k_)$N!-8gLw1InPo$TAI3sr6iEtkxUu_O~CPpSfy2J*u^ep7D>sPYVVA
aiK4uRryX8)=#WYyIJWRUvDG7_dxNcW`;JCM|#^DsNVL~;N5RAlE(au%u24>rY%9<&2pY-vC0P4&Fs0m)#0sncw#u?aW65v7mNK19*!qk--ktX#&-^4Ejw$JM+T{_;2qJ&bdfv)7id7<{Vi0^IHfCm9kmtfAJjUZ)`I8!ryWy-RR`Ojmc-od<LZg{(lNC+_zh$PF}Dj}
*`=?6RRbC6L9I*Nmv*1WHRVM)O_pd17FE&Lqx9|vcazb6pljrExPA(`vj^@<ILBsHQ<Bxr-L1uAZ{qo<`BzPugBMvhgB_uhrL7M1;i=m)=KGv;_HL()FREGKL%U(X*U95mK}ET{LTM`;nL-U>0cCEH|BJ!stfTc?`X&BtH4GaQ5mU+Jol$-B$=#V<HRdUUzNwSR^ZmiV
uJBCfO3GXmTQ+%9`#TMl*{t%g)xNS?c}bxsZQ4*T@{DExb?TuVj}gUtv0M@i|8KQEhtGqOgLJ#xFaO{R_qd06%GZ2lSpIY5=(O$+Jb0`8SAXfYTJ0$7ET5H8*jk5#-m#lQ-?lgSen0&lUwsue`6m`KRkaYM*dLyIM8~-|u)p=BTi~|%ui%rd{TjUa)&HF@bKz`a>QFbz
vO%s;YsR`D?kC=2?MYk=3tbSil2P_rF5!NsP*oGja`h#%x3f(1VHFM0hrPgt%0$fmyXWs**t?g4dAp94tf%fy{L<F?3Ni;N<rx_%hq!Nk8O1f9C$ldFZ>^W#e4c(5`MMzbFDp6cjJ|lce!vVqGv$9P8+YncMWODl?Ep&2pPY=Kx>!AL+n-Yu4{a+}0d)eNZCyexX*<-;
CcJBewBq;2g4UBz+83m#HsT6veS7_H_08Tg*a^k7ce^!a;a{iqw5}%-t~0L>aCNXunlqQ1iB#(_W!)ijamPn&*NWJfCxJuz;C+8c8@x9=^Y>qEu*C45CoRvPHtbBuM>JSXse)vyJVbm+{CQRA)V_<S{sMoxhby1bR^beC8@|pc?RcU`!NpJUysmPDIh-#4#jguY)J|F+
;cu%nlv%bivkBpy*sp5)euu)RO3SM7{^DtP)c0VWb<MMNz1PAy_bJxhP?s|+&og_Y<X`{l&DzojyN;Iq(n8X>>F_Zn9}UnSiJc^J-e<&`ouSWUHCMp4AzXK<btA@h%Nggxq3+!c-NyW1#W%_kiPp3BIwRT%#&z>u66YotgVnT_deKQY3+<H4?ITOhM=3PW4?&ubVfI7F
^zWi_v-pq5j2p3Sf0<-efps4-`wG69hPf%gGoL2EEz@7+A!hO~EuK6gIfq}AR9mwG68rRBa(@=LUOtgxZl_wm*i$+Vt$ZE7`BavI0O!ax526^i>jtpmCz%RrWR&coW^rdp;+i?J)njmm!hCnAdpo)Q?afg&xgvIEtt;_e18$p+totDxZa!IUuJ#4rx`79i<stn9UwxZ9
WGA<;#a2a7l^=pfEyQX7FJwmk#*)91{rZ6=)Af;rr{hubO~U)}E+S}&bvN+nUKtEC8zD=Gti{?|d+2>&bqBKEle*QNKuML+%DRx5PSD55FHN}GIsI2txL%<Sv{m*PfQP@tzh04P37;m#NvE{3d(eFZhiH#NdWy_ah-a(>l58Z>j)Li3xL<~V)Hh&2J#`p7y)Z0ki`Hdk
f3{BY(o<8q=k)=#`Um;ZFMXLQlw?Boq<8dZ-%j$O{IlYlwaDvZ^>d$w7?=m+9L($u&<A{7$xD`M4Q`evgN*PK<*++0so<Trh~)0RnN`e?cG#x5<d%|T=`qCND1Sxr`?c}El86sJki0D_D-YoBL(md)wGvD!lAZjl2HbU~toEkXH~Vj8fXgl&{d3X`kDVfGAv!bhgnVwb
FBML%WhaL(CVp<<&09gml(OyCJlM}v#ykd2vl1nH!#8#_{ExbXXYK7;gf3HdmbV`ESfwu$`TO-NvQ>KKAgy~0eN}~wtv<Kf`JLus{e!3ASG&NEU%;n@T2iOV1eDZLKhX_CA;#+CQRvd0@~NbWo{f`qkiYD6dDA+J$o~ycJ3qm2SLq@DH-5a12pHvhs#WD)%@f*M#MgSs
FITH-IbL!~dbcFbjMhBnN=AcSPFGl_y3atVqcT~lxN%a`RdTEGp}%zj%(Ez2-&Xj`gcGnLgMC@IQSJjdt+Ly3-2{)Esy{|8{paFkxOR=J#LMD^(Yd%4n&GTpr#WE04K$PNl_t#hX`jc9#(R5^ty6H7oxVC_?~Q)3ih1XG+V}C#T53BLt%GqL@TIAw)yjB_xGw%X{OGi6
<%&pW-QxP=KYRSIcCO#&&`I8Q({$FCWGh-~q+jQj!T%RBb8}#Jd0c(}wB+#<qApSu)V9iZ+wer|Y*JJUXuaq?-5k}E>2V(SQJfpDz1%$#ozZk|ra$G$#_}C{c($*r9f+=iaGu(*;3vR}SEM>wXO`j(=;rmXgHoY}V%ETaGK0l?!OQZ}GwKbGtE;&+m5UOt#1Hs1So%A(
ZD0IgqCAZ%7~tE1fEl^sKv{#0^0@BqX?fEBuK)UVd@qMQg(uhWE}-5;;@VCnpHw^Jml|}tO}6_zDVw|)O_mC1<^0a!<;~!Ok?U-H)IBHNb&T(Z5<Co+Z&zEVpG)pt=)NX1J;5wEof~$SrWM-}Y`dJUXb*fj!3~n6c%FaUt&|^<%O|w<U$|*9)>-$~bn4t|n&gY3Ahs~y
jl&M2!P3ax??#aC&*(_}F@<yzt9;Nk>=nL1j3tA^whRAPBIhu%HA0)gWY#3Dj<3ai{GXcN503ju8f<-0%HijB{_SrpX73D}5l<iLaG1$(t}qYHIY9G(e^2>(V%<26-P+!VzZmJq#K|w{%-`ZJ@*u3Xj$0s4Bvo>cxZR-7L(FbC$4ZWVoD6wY2FdGM9K@dKyQ9S~lYgtr
kN#z8=O1;}Jvj=!j$<&qCM@S9PqdS{{ZvZ93SZN2$(&V*pZ3Yy{7VV1g%cg4oK^kWNldI^zMJVpf69F;72P0T5cRiFKZ2#cLr(n*y__}FO-KjIUDGJ^>6&1x_{`EqbkO3k?=q8AiO$3$<4Mt5Zi(B<{2wOI*c-5e{vkOfpUEoURT}A8H$^Lflf~p2SnE>15iH#5UGU5d
aOIRB`8)C>cb-Qqr-pm1;!`<XUdDf)eCh}5mUugvA<2J@Cv5S%q%E3du&$T;b)M_xinuy5Ma#KeveLJK=S^_G+~tR-;ez%)+1?3Wh0Er{hnmR4;NEwjz6U3d!}W&f)7pyPc@+(oN^80r@}Ay9o+(C#%_ueXJ^9&xCT-j@^2x?{1?uTuc|Fv>y$6PL67M-1Dghl}R;Qs{
E5fqdgJ;wIdH)NV;RDH@ID+R(r6pWeciQ)M19e_}ihKPDA9+>Z@-N`s+u_oAL5W=9?Zvx6a~TuQ4424*XJsPt)`!yrd9i&r=Aj^bs*Tv`)b0u0^`=js@KyW}nBP8L6xQb7M*%nIS;m5;wdDmdc6>vI%O4<Nm9YL}%KB#5<z6Usms-NVD>C<4!@EhVHCT{4*MvQ;*OBl)
tATh(A99tn0GL+-rq&TFt#&<K&FEvl9Ur&4;|++hCZV#EtzhNhHwuM%#8&mGZK##g2`w@YEO<{I$CvNX4_!W3P<1j>DJ^ZidVCxY4!anClD2LknV<!_yOZ?vpX+j$htFOJ%0<H2oZQ4uDq?aG(Ka-&>I`I~Oi~W(cG2JPx~Jed{hZUo?pHt7-xGJ0J}#GJ<|;30Ha+eq
hMrzWV8eslOW?&an3}C7XjmJ&$hB^u4%Y?lp9~AS#Mo^=%_-2nC%ns6c*p21FfG4pA{*pXT){oyB4VeR>x;jo(1)0(+OCj`wL;VoYu9ux)P^xmZaXY81V(Oeq3iISH88P4d}Y;~JIZu^e<lq1ns$aSe#K8~5~oV6T!c^L;OYL+x1)J5%<f?SO8J#5_mev(Ym!4v)HHGc
U*7?@v##j>5YYwUuO*qK*R>Q(@P1<OBRJp(aQKRF%PFvc&#>=R$p#;?H<z<~L*Gqq5E<i%?Azq_JNm`eWh}<5qlQ%}-$mZPz+LU^;}W%MAIn0At_ISW+4)m<x}I@+Y2_Z*y8bp}a`Irb)2DO!iN@<(rJ4Ii7vrC)#n!KG1Pr%|w>hvz9L}x%!xN_ooiqOgvBxrk7R>XP
QUVT>k$9ObkNUxq$;~D&R`nUk#`F2=qBjISncPsSxv%_>zO=K|jeAfI7r=_0*t=-x9Gy#khi6z`s|>2XL{9tw_0RxK-4@&3fIp^zUFVc^(F|Ba4Nc?rND;js<le)TyI_k=npKCPEnQI48qR+ug`GMYc6w#uI{)IKvutG++Z^Q{YjurI*7h*zT+$0gkuu7PXZ#COukFjh
oLb5oAaDj|y1H05$tiw-(@=3E!gJCQW4XgVvb11FWyvenYw26HE+tku_6xW{FRYUeRj>k$P*onmf7ddXt+DE3U~v}i-x5q)EA`~MYmDD6mjCNNZsWKaP6{3&0<Q9R7VLCTzu~8U$asAMrT&#$%5SwKQs=>nccK^<`TC&LBCcMO?A|;6)K!n(BQvJu>Ze@&Fu%!R2T-<f
=E&9rQW8;_$z_GW4y%f_2Sl}VD-}WwnO*um{InBuPL9`s@V_P8VVB<H7y8W6{%E})iPwGz_8o@5-8ujAUyW%~9XG;G)yrYW$Pw~EH6q;JD$UldTAZvt6KiBbU0s#gD6pc~@;H2;lC8|?F@K0`bFaOb*MH?@GQoefTT+BoCabOjgH_uLSAeTpWaMC0_Neu!%p;TF$Q6m)
$7C9;dAF{XvZ%J<wl?8zCJ*!LaE}}DS#W4Pzf&Q8QU5!C8r`k)q``lz=FDG=#!j+b43)`_p(0DjFntZK@DKix-7UZZR*k%{yo8?}(Ltd9^S(DYz9ViI7jWf#V$}2QsZGOwJJDp`<H8%a{Nas&^<pcJAFahB_b~2m@)g+K8{GH}Ch{P&_6=HNFjiWwU->!2`#@=iTKFEO
V^uF&>;LrzPYm&z36!%{jxFH3b(yzLTy^<=5yLZ>nVlc5$N!Ij^Q&bUZ1yI&-Af*Yxh!C=yk3C^-A}SwrQ7^w`M>^IQK+JCHnKB#`}kf-?3#z4mxr-D!W}E~e^a1GLgn;nSh*&Qyo>gcg;=SS43o=}4*mKs^IAiO>hRE?J-S;%{7#LV#K3p0)6<<DarcHb%l)ACKYEZH
{5Ux-8I99a+J=sVb?}{G@-V;mD%QE_$Lc%Su!O$Cj7`<PclQ_F@gd8TR^Q%Eh~^~<l0whyZOp@2vWsEu<BT9Jd2bvxx}@*x3_S4+R{0*!vl>0NucIv7x+3cIW$o@(>Ye_28nEYjc<O>;UD(f)=hI6Gv5H_R!m8*M-OKlw0b*>D&O~efOZ*%H-|`2=H4fG>3R`Vgt3~jw
e4(AN(w+75C@=*VdL3G)z_i%&r2ZRD;Z_o>U2Pn-n4AeCTNe7FeXO=x5^+bXboo2pJQ*KOC5^#}lU9jN?j_fXT)TBxf0l^}pSjy8hyA`7to9ZvVq2&e*B|A#OrI9pn^XXOQ-hp;O|yr$h$Y0TKW7&^jcHZI_J+C$1;R<tN%*bR<{KYh*I{m%f6<SL>uS2>wDD4ZQYZUa
?qZx*JD{7-h@G2B$-Qz&2i*jxtA}SLN>9||+wufYeH{MSQL2e`!O2ISJ`0ZS6U($6<pF8n>VYArVB-_@%Y*?*qm#?YaA*Cyzm>`UhNN)0QEL_TL6;~Ed9FNC3EOuR+jCJ^tH6C8lNZ6|@z^FKI9C#GIVtQVDTA&5*5~wVc@lMe5tQr_^@%&AC?>n&%kDUMvlZVv;dZ0D
7V!H=<R{cX3J_;8_I;82_mr0<1(w?YHk89&vx(dSM4RpXKCD(9Y#v$jQ>l&L{3T1JsqgE5cULq;V)m%Av)$n7{C)bDe*|rl>_?-YztYkE3sS}d?htV{hZ)W34*Hx{=LPTjOB+i@*z`V0PqZ|bpTU$R_+TmUV+VefA#|0vq{ot<h+<~=x^#^P#0&M6sDS%9nh1}68LJ-;
XRE*TpP}iy5E+B?S9n)yx#BBJ9kRm?Fz^d~4vSgkmHgzA9omq{Ne3=2*CAM9mb<B!5~j$G=w1De(N2=8e!Ji3|BchT!LA%ycZxqlbY^ysX@d54sogs|T^3`}($d{u)K5cqw|il-56N1;0}r0$Q-e@rxN8NsLQna0z89k_EzV6KqaK&Z@lqnCZG6C;j(5a+d`qdXFX?T+
CeAFKuwN%F<{L>5E$+wZP4Msrvsp=M5V18--8;Q?g*XJRbd@n$#-Ag)oi6dIT`MyDXdN5vOe%o~oOEx*wdG;g9IiHvk+lbbrfL`0&#&TIebCue$pfiC=DuXtam=Wl`=9I2GFy{04gUVC%-0{tQUzTR>E$=*245~Jso(ie_?#o2w)?KWc>H9P5<QkqTA<T^C2LO7aef8}
o+!8Ait~L&u2jIiC4Xb9SIE=%N_)S+%}3upkG@KRD^!y{y2{(T;d*X{{046Ia{VOH_m6C)JGILsy|oD_zTbhKQ6cHfCx#Pw^IcmR>XT%@pBj&oZ^9de!f=Q0^;u%Agm#t}@bJ=Ps*ds{h&2T3H<hQ+ttsrpZE}U=DO$%hj2FgBVV{Zal%Di$Wr<JAY|qf_<jxNG#unM*
Cy_6v!Carjb2jU8m~nb}P0G7VU{-fVVyA8n>r`n2-Yp1wZj!Ye3h^DcLjLq$+v$vGq>S`eT}59-Zp#_*=+{N)#<#VXAMbX%!}6`O`cA3&QvzJI-eE=MrcZ}5s!d9055HQCPZi_S?}zHrr{yr?|I}ZJCu{boy{jg-+_vQP{u95!{i;n|C;5{(`dr&f2N>%pvYh3^Psrcj
<89U5Ua<EJxbml-0FS$J{WZi#N-3$gz=ZXBug{Fnc6I5ZU!wj}&v(}ozGYn5x6zX_UJ7b8?D?_J046O5n{&B;G$CZEpNPv2GR|igs|)#$<^>h6@!3bggPLT>W#HMLFq&GviM#}B9VSQd>f+kYEqCv`3UVvXl<=^WzyoqP1x2%KH%%7}L$BD*{PkS_78pN6zmZa*U+p^U
cCHVFK9Aerg1z(@`S65pm*T|RTmAv<=KHv>;>=Nf-&Kmb{Qg;#@)lpvt?=LYwQ))L1g)Ri<&3O`$4QVUtt?fmzWEI^dao?vnFr$UtH7(CFp*9C>|=dK-+)PXhJm-1?Qu3gP@Lc4`o?SHf7Q!LITQB;;VR=psr<6I9~!nF{M`Cxl>j+r^0fBO;VpRVIW*k6RwozFy~_Mn
lHqC$dJf9XD#)I|v*-DC{$FXIeAMriU*d8y!Ik1kGDoRhLswJV@%-h<leYKa5*gUeJHHHPX~kE^vDIV{WHa2Yz14gGS3g2!cR}f;*H>K~u&0;~(6oL!9(>e$KLN&`(QioDET5oLFUsNMMCS8L{76IB3+t;fiEL0yTA>LxV6QjvD631GTOQZ>c*R1z>I60#t#;mcAZT(N
_K;0BOQ)!;?sDUN5iJpYg*I&m7igq?{aaGSEp~C}-;|Z7?oEE4gpOVYcf^0W!d2#C1T&Bi8|6YN)x*0tN-Hob!KIZq$Xo}ti*#c?hLi25=zg)2fseyi-qNb@_e%1rv(xCO(G*uhg{KPowtmhmyx{t3eLS*ZsD_)3-^?!u_`5dV{5p3qe%MQj>sXK}t&D=}bk<Mh0sn}!
@o(vR_p@Ihvt+R34(kt>Lrsr*@&jBoGi-AcNZe0~G3QnvAR8Qi6aR0`4B30bMY4?y{4MkUiJbQPeI=gfq-2IIEs>UfoNEH+{q4%a=0DOQk%YH)X~P+$V~pd7z7@1YCvv8}7i&N?EF?M(s`WLQjgR%w=R<$Db=n=pT2nT|nQ~!+tmv}+dc%K$2fv69%=h<)j<RuB-@YfP
ciYSNq%3piz~03gd+P~cCwT|J38!m5#!*D9?#*XntM2pUs^7+QBoo(}P<uJtOY*ayi(hUc>lbvb{OeA_m{Uq|aOowOvh5g}3PxOk10Nw5@AtODuM79yBCjw<T|n7S?d%fqcu=qTx%{h*bU}YLkh1!?Kf(A)p|N+$3ob{LBf7JH{yILCHguWaV*M8augrlu%!x{~(@dq{
mnpIHQq<!gAk!Aptjx$U@?8E<rD3n%q(k|Q>8Oz>C7nBklI<#UV!QqYY;P6GtBZATm;p{tQ(_o<mn1%NFuxA}Ng)rSs-KYh<b4l5RfIKtA{QC?ajg<+jlQndIewp7pR0T>udL8J{ip7cbYYLO)phs>{2j@7&N6;GDc06~g_3RztIUHPo&aB`;$<I)+Le2BN~ra|4<D<c
v&o^2TopL-WWNqftSb}XT@ucp+8W;tymT{TUx@;}-!!w1l#Xr>OuiS{tQDTJhP;-6I8R4b@M@=9?7h|vT_MkF2bjc7O=Qlj55gj?1)J=kUxeLtN#UKcX)mj4T$qShtY31MC$U*Au;wr9bidApeYVtD;j~phy&<LDebS7GyHB2hG5n$HrKH=g@48%I?92Gl1~*d6$eo%M
N#Xs%ZagBA)1l8&PY~l6IdddPSQ>nN7Oeh*csoi|kL9<X<l5<+F@PG(YL8H_dkIV+1DSLL`l*R-&}Uq=U>B>4lo@}?gcn-f*}_<3JACH>W_2(MU?>swqkI4kr30Tka*ctEnvq$hDKbe0@ca#8s|}2*6aUTy+a7@xSLkBBQ#mIc%)JnwxAzOD_$n(oXO7yQYwHKT166ez
&pM+|^4+#*hvR6)?z%_%5q&eIiVVT)a-zU{G0yYw+QuMECphjxy|XLIPB)z(Zxq53Y51=tRwxRdHbQY7B?_z_@M<*lF*NVvXzjK<OMRI_{@<_GTgE)Q4q5a)uJsR}KB)G_?M1Ng|LS{$b>k3csjyi-KDz-6<-{J%WH)0@&)3<>puce?uODH91V%ZFyM3Xr!uz^~^A{~Z
;xf`0Z@wQUpCi;6j>8_cB>p>rr>5X16Uq5E!SVaW)XuB0?LFZCe0bJ&e&<IR#yHee5n}9$j%LQJ|He=}Z?^mb#>^xl@>-qnuzsa?YZzq+O4vLpOW3=Y5-V5@l*h;kmB=}-;h(2b45w}PrF;!G<s%ngVkG^-s*^+QeF3+6NguWG!N6z3pa1K96sz?}NEh}ZrWNZVcb2aX
g$l&Ou+N)}btN-KG^w5S>mydp@HkO14ThGP{9FR=R~YSkoJhzlUGbCq7|VbAPZGiklM5?KR>6BC^L84mTb;A&%v?$G`(|e66j)=Y0-MTcY}f<^IEL?8{m0M9&wq2(C%~B__)mH6)9<c+w^P`L{nkyvR<{d-Wtq56ZFqG~u}-38@TzmtTrH0@(Db0i_OMTDhi>INnaF3W
@#pl|s52_^BN=0r<L}n5j>0Mjs*(7yt0#n2&B}7;994uG=>Q(>fsOBHL{0Io?qsz^#Ozb3g*Ko;!w{8;@(Ny6R92GTCTmgcsC)0OoVXBW_MXJ%;2hDABlOHH0!C*P>$cFG-};v4-GJ_&Np2Q&K^f+ugV@QBQQA$aW2tsv(MI&o=P-(SFtQUW|Es=jb(d{ti*-Ui63$s>
<eC2Fr>A({$;3)sxb8`Qb33f)s<s0?(u4b1$kpe-!zE-ctKD)4-rNz7Zwd#_|G(<bK0Lj>4X_Ba-IT;FBS{XGdX5s=X|RRWm%6~5+MBo{WaD}~&sH=~Wk!=4-&sT6Im4CD>cgN?O-6iY{mNEZ?{xo)!wR3RLLUmJQuBwCxO2f)>yee243<E|<__z|%R=w2)uI1EZl123
Sg(l|c&?qbScxLLQ(xML%1ig~baombH<4zmi3Q~mvF;U(d9t;-3Qk}>46N&CAz1P#u+b`ewv(M$Wd#UZoNSRc?8<&DRO%{#KNpkw$*ohAf_cwKeoc$```kUS%LV#@tnk08RRj8szjx_-jALNvHfgn`<}tEj_~agJIga^WMc%OeWYrn#T<)4$PKWa{)<NrdyjIdCmX8WX
4WdV)7EuHERehBB?s&V}yQKPHZz@+$yQ=N=`a1N5Jd9^pKcoI~7?xQG4PJ{G`Xlr`Tdng@DIdcn9wwKJAd`PC_xgrWH<w0ch<cZtJ=wWwaO*rWIVvuLJlFEqbee91LEo>fQA%}T0ZCZlEC@7Fd;6Z@%}rV2*LG}8hI{M{?;DqE1Ae2G<a34N6GYPiJn@C7$L&XCkZzDu
sPEJMkn7?86k~_qp$G4gv7wvv63~A&vCx$#DhQI@B$F(L8SU2*aOcMOP!+~-P#>1pc>betH(y(3MP+4{y;Icu$*nb2bkXN@Mg4xP(nRZm7cok!7tuckU3IVi;uq>tBBf4L%q^7VVB1Kv&P<eCTFLH~>N{kh+-R}`#Ez}?FOuxOv_C>tKjU{rg<W=6MV7ih{R(NTSL7a-
-PezP*E&&6{O}^rI^I7IFZo)oxJ|B?TgB+tNHeXYgNfwg(g=k*Tqg3n70JR+5vP@1XZK>f!766CzP<taps;L=+9p5k5<r|9pjSqh<R?1YpIX6>kq=x=)I?wH8D{}0pHbT*cZpmx7ep)$(&fc|L&%yZbh*FZr6*5k#n<{V=1=sXpOw(lS9TX%QS`zNqNjwr=6m|?adA0>
4eoc3i@o<c<Rkuk%_k1PQ4af3Fuz0K?+19;DxN3{b5&F_yYB8${T&=^1{>@z5%&DWB_v+-)^}ub+*)%HnJfGPUo$F?Hu}@*IP0^nh4or=<=}hQ;(z@I`1+bq6*U=jn@pr`0{^UkeMR|02D``fJ5cZ~u=_8@b<`JdtrI#iXKkf|TjGE7>7q?OlU|osqmKF`wh%W)c1vMA
D6JI0P77hduVaB;{JmS7>T95A>F8GIkC+iuD2%<EGBfwMx55AZVE32W*zJ;ozAbb42id$5S3vb>y4!hR$A9Xpeh9ubM(5*OyUCM<m<2miTRB+e8veXc^19o^Xen${&;5=^bOIkU68W=quKzA>rEmD1GTY}Pzh05GzCgkORQhV|>88p$-<QmJ!oR0W{NwU~tAJ)NhvvNQ
TVadeiI>meVe`SVN?3Ug>U0_!;tWhC56C>y=LVOz!#Udf`FccN@!v~9H<qy+^zVaS|LQcU9oNu3exK{1*`<YlPG|XMvc!|gqi6Ld@jT2GlqD`RD4C@8_M@+McEgFTgN(C{JFBVu6ryB`jP)nUdRfq_fB45hw_oMAxSfphPoQEq`Nwrg?D+iWJmr^q(eHv$e<hE)gZ{7|
<gSE1l1iSfCog~$NAS>DpyDueywx7u?<e{nqy)J*QJUf#&tvDt(MaaMIY^P;Kd5i}tWic+R*I2xD)=0-1zT41ZJ6a0GC_7mwkNAHc>kLA*WIBP`Xl6>kNu-sgzsJPzcK?q!6WKunP?}o`2gAY0eLS@&+{%xPGvQy!O{=$csuj^Cfxs1Z5&nNIZwv3-FR>H+Uzv?VQl@C
P9Rt0A!GbbHeM|s_>+FC9~5`j&$Kw%u@%oXf(+I@>JB~@N?zxFmYMMfdRz(++c#volp}7d`V_LB>^NB`%8zQDtn7UDR&vN}wfzF0!;zZk*P()elRj>x{|-fQLGqIs)`4+5d^LWuQFlspH^-0A58Sup_q2Yb8<PACIFyC)4h%cHe$y5{A@sC8h_$U&{4E%W^-8&bYUwPk
(T9J_zp^;)A+7yap!B`2t2~7lj?n?y)HTzmWiWH}x%7+<NPqP1a96_ZL%(N<rbtfL4E(dshMB|rYwM4(O7DY%+za9~As3WK?`|clPS={gna@g2Pl>u~iB~m3L1vH}*yCwf^^bnDu5hookK?{pE5U8hvi?zDQS$glqFAktqV@MFCvTvF8oS~!%>po`4dlih*sKlrNrT2n
M+QqryyRh|>D@{>!|x4<Z%JuC6YICtXQHAqU!U@|w4ao7S6xkF>H@Y&MP9oNUmMA_GT}kRQK5tI$EswA0`exAbg1OeJTTAeSaY0CkzwvV^4II=f?Qh7wPoHb={tHxM)+5mm)Bi6H$-Q;9=;FE{m#y6>k(ZH-gI59tHxn0W?of>h)E3={R6JNrsZ8%{leFcQpz&CZj`<&
*Zf~#$9r(ByfDgC?omGrg*Ma|P58@Q@oS?GHNmM`w_rQXq0H6*d6zMKD?iIX{@qclhjUuh@UP2aYxnEJ+4BN0fzRZ1?IN4~AYDg{ca>@h&9L-CvO@OwR8cDM@d{XGwMZ_9eeF@`iQEG9x<Dt$F+BY>eSzz)3!T`8k;B`NLwf4-;SBmc#LtuX^#DK5_jA*Aigxz(rFnD)
%`%7Qv3}SpNn~|nu~s{L3%)T!pGBou&%>(Hj!_-a!dR}I7|Xwino7eb9tXi@>$h0D8d>09RK){w46o<~PJZFL$e(Vo#}{ORR`G2#mFoYi?L7RfDw?fbeP)Iv83rVSB0)e&N>+lBkt`r)C8|ULm25zQARv-Kl7OH{5>zlCAR>q$5+zE`InL~^`&7^Pet*Gt@9#yJIcM+Q
)m5w3>fK!xx(R2)D=xrbmc!BdF_ZU$Mqi=4Uck;f!2{zNjmd*0WR2ek8?6VXSS=#!kAp&$t$w`wfcp+~w<Gm6{5^UCw0;i;mQsHs1IT9QMv8(&Pmq(RNH^(@=CZv<n_<b%5_zAY@cxGBJP4N6Li0U{ifZKJTqRc&j+Y*<>*X@ald(T^8r-FP*ekIhsITNuKPo#TDFjzp
!!u1GhGXIxYd6Nah^zgrufz491cj_?hn-@cM2sDezOX9H+Cef95pT&7qPQXK<ymm&H<<&gOz9DAJ0Om6hpeGWhShRit_!hBC+6TsJhT{G=_X_R98P1qX*c4bNAQP+?q8n9dg&bivv(5X6Ufd*<djRRPrCJ?pR*6$v!bvI%T_}3;?JA3FD%)*KQ~4#bRdu0`l#)<ZYWRc
QmnNCj&qi5U@PA9)ae(D<Y5#+MikOYUnJDY{y6pQf}LNpJvn({r?+4qRyV?GTI51SFGcI$)MjB{#M{KiJz{;a2l7PcLO+GRa?#J?N!q~N`tjLQph_jwV;Z=mt%=&{zT07Kz&hhpk*nNcKF`wvzuXGjsKq_b`HRHP2JZX;^OFR>>7=E_dTsB;rzaA7&l1`1ioGxVUEU|d
+|aqwp6Hnqc7?>FQtk;Al(S<S$M*`$Tpa+iy$#B(!B4D{RePRkBUY?}70WPB)5%PwxZ`nREfFpM3h`FfEhVno@$dJ*xDw!<3-g;+QabqE4xKCSmD*zY?xKE*&Wy?PJe}2KfPEA3X~9LSxmc2WzevveoH^(%1-SEW>|24cXOw?^Mr^Q<jGm(3eK_}WT8jh)G>>R~A0(U}
G+uxFa!TlVzK^(D$k?rx@&z(dOx{7Q)kIN@(It$|`rNMf%(}j=ImrUk<*ZN9kG8^RnK(E6-1?KHm+!DgPW&;ee6Lms@OeBZLI<o0{jFZdgGz$F75H<K)W9B(F(<{~<Q>%NEPo5%w=7jrQ%+B5=*=7pRhDu~MzXZ^$Fg2dNAcKIWYQ7f-Z`#p)oW|>L_ee4MKXbPMTwRi
VCy4%_jC6#2)YXfwA0<h2m0!N^+{~>Ru$$_sN$PUX55M<+!A(NU4+4X2A(w|LQR2gK?B^@)r@yJR_h@%!s=E%F!nfC`$*ei!7=z%9bNFh-c2d{EHaXH<FHR*a+<Bf<wJG;8%{Z$;%+y<tApsnnjv4?iMMMy1Rq&zYXN?(ej#)GIc<YiuG0nZh$Ff&b$^IOuhmA{hxg|M
akJrnwuW<zr??I?x-WFJoGb4V%T=*YRqWpew)KqKo5f0ERmKNlnSG%@o9$6J4qo5muBQ6Gq>lfJ+R4@;VV>`(b(zm%dWYP+1FvY0(%Z-V=ipaO`AvCQCW~bU%3&72ElxZg&}^<2c$fpM&h6fX_oS?Eq*S1{-BH#nD>vgw%fGgBuNS$F?E=fi&)dka{C*qv*utEQCD*S8
qtcL5s}N7~#C)|N7U-Y_^jBY8X2?(aUv2nUsC#ZmnhERPA&wG)(v1<LNA;ypXDb)jR-PHKUE25Y{Mq=aodo{`y}XWSDa(AV*DJm}+3+&fJSTO+nu&y6zAkhMG)0r1*{u}%9$LNRgXFWUT-9~}9b)8v>3Xi2E!=MocG{}XFdsMIsFrE_lQBA>XSQfFkb3|B`iuF1bV;E{
mvtFD98f!V=#FtJbeH%y?2c$lo*W1sJqn}GLHz%%wP8!!P;Jf75b2rQ4Op!e%(gRESo6R2+vJb~Y!&oos1|jPSpDUT=zQx8X*IC!4K<8BSTj~0B(6WhhBd*xN}%q8p_jlWl>J#e`6aOXEcs(q*dgNezZJ^(kS#AWij4f%*12<q-f(;HmpWl5>nz<4>ne(Jx=ntpA|vDx
^uY1ZiTGQs4nEZh{UP54r}~j$j`~??YQ>er(ieOy(0Qf%h}=8ZSA!8`!?XWX+dtHuk<TO+s_}_Lv5rmFBeA$VAoZl3yo8^|GgA*s&M;ePh@aEUVy;l-_@bZU+a@>huY%hf-Te5{VCYM}BhS{?6_Ce?oeJpGM7O~=;HmzE<1N)WZkjBWkzBEoSYM;%U_nhRyoM;-jY@x$
@%M%i+=8zak%P$xV!5M?$yuc+PhTLq?g!xaleIp1$#$wV)W_hLugW$w>=9zWir6`d+2rDr^0aIwYd%MIxrp*Cf_3IG{#V63BM*308k`&+4fQkQJ0~v#P1C!Qv3$M>*XScX$tfp&3wYEttInr6HJ9sz^$Vf7?ELF7zZCztiROQiYue6o>vyn~S+`Zd7m125iG$&KKwgWT
b=~!P(jK_!myGRV@*!U}wj=ZquL+u7)(URAMt1s*yWA%~xkK(}JpUQAU1PG^EHXh|=47{3se@+?(hG9g+d0%O<hVrlE>G4c+7u^oLv8PsJRcjaTT$w(_@tLx{)8NI=loc-QBCwfqzznl(7i5MqL`Kdi3bt~*T95F$eI;px%_~Z$_WGQf~S?R3Yg^bUwpo30khi)U6LD2
e+=9l>rO;%$yF1y6uRycwD(Xq36v@5@7LGeQ#?U_zVBQ$wO&aIJ`9xi!0}O9N)y~4XtPAT+exDP5CwZ)tIIOj-8IzvnB+=szh8tGb|T|{uLWISU6%ZIbWy+532>eL`loM($~p{6w}YQfcUCjMiZ;?Gn6E{8$+zM8yQ8VB>fu4=@&&O<R2BTa#K)gn(w~odx;Oc39y#X=
xU8`O(TQj*R;e#`4tbTYiH6vXf7O!{ax<E$e_^Ao#F*7iTCF2oG5JP|<F5`RnN246R*lc(a=Z9%B9V1TCPhD?dt0NkE6GKd7vGr{9mj*e_r=|vsC?`Jx7DrS``_XB&&m)K-~v4I4(x0-)?Y4*&>qcWaYWu$uJ}7_dNvt!P|{l#byCnRlm*F`{Hw0HTkCF<RSWAMsEN^X
INIfZ5!>B4$6o+jSK#ws5G^m0BVH%czSgDa<S}j`+#+w-jrkn&*^2pVgPtxYO>7-do^Z=!?|_j#LF^iCtse<rSnJ;K{fNuGerxoEb%}J%{AvBy&y){h-)mFfLyd{O2tF)>N%Vv{k7suChMs>dWT>4mk0tRe+jKehc!B(a*Tp8t*U4+;GKg?aC;1irAX)4>-q}2=2yZ?l
Kf`K=fH>n&cUfh3bR2BX>u#f8j(Ou(`N&eaLdVGiQrp=Mj(6oz|A-883*;&Nz*l#B&=#Me1=6~YtVXz$Bre+}uh+)z6FubTf#;RM4cqawRX+2xQDH~G!RK_Ke=MA$|DExyhlT7X{yx*lxAPtRCoZPHNVE8lLDDZIr*=onF49fTxkB!^f1eEUjvn=&>P}zNm4Vl;*CN_n
GrC=VnDzx7?~}aNGdP_3eL&9Z4`{-EU}Ix3CI6QjE%&*(a#b3{K8~K3R{D=z2f?jp#v(ZQ+GrZNv{N)n25V#drJLUcGPMCY%fS|ZCvV2Niuk|nZ$7V9T__8z+;+o`*E^w~a}{mtJH$S5iLw0gPq?}IA)~A2W}x{B$QfsSTpLFVVVeRf40f6L=EtywqiCzQ^)Zy|czkU)
2$UR76Ko|P{K1?hSQRF}-hYKBSJd`?l+2AfV)czuUH01!p4fOl2*lZ{XJovbk&6CXUkq(GPY=r=uxYHWCLLDPe+(<!lX5+>_v5j!l5ds1t!BY$&FTh7M(2HQmx$MA(p_<@eesy}xtihMlxjS`^$lJr%X}i<(Ub8_L{~iTdbyw7efp7%*B{(LpANQjFm&xO26vw9XB7hW
qCV^BL@?)B_l(p4H4;(!_r~pYm*DhY!;QCTW<Ohw%2&QJx%#MFiJHnNDedRF?ApY=A$Me^9FN9g`6W8drJTPrE|`V9kQQ#41^;~*wEB&C`&yc4ardhnmR7Oe*r}29SKG;Z!9PTlPQr@07+V$JNWPUfU2c7q=X+90>qYm78?0G1L#T;yh5UaX*p!ZpJXYJnFLvlF`YLzH
PFywdV{}BUPOJwUbYrMBGD$OQSN(<&J%{q%M*R1U%7AEXr7#SBHTIu{^7~Yd!2oPuMFL|^gx}nRsocb;MxZMWg2Ve!IRDsrKYdzHTZKtkA2&GpI|RdRSkF^L-+ZeME-Q2$UQtvUFsm=42C~MsxPPOUWx7~@tCaVT>6w8C!U-gM*YXA9_?;*C3H%yO*4jh#WYmTF8b0zR
UiiA&`KNYpl~<&PCd*j=EC^Luo^&}SnfV?nJN$eth3a#uwKuYoWlbgR#!4?rXY~09#+U`pT?UReTHnILY4OCX(j0#9ipwP(wTn)Zi_Fn_KM*@U4}$an(Fgf#y2W)Mm)|c#@Exm(n1!g#&*<;tSrf!MjyvhdOr--qe<!Q1^vT*4UN~I}#kMno$}T6*(#XyU5S3|NS6>di
XySe#3sfWuhwDIXsgL1BDd%5om*aI}a#z@CRGy6TRX8WHUti!k#$e|LAY2{k;;y@b_;poR56_(mMhubr$#Q*A#hcY?GnH^{Tpz}L&j0H(>Hg54%QSnQQ2E*3CYK|#J;ir!!l?>jtL@r|95fVc8ml$5H|+2cGC^54f|;D<#_4j9u>f2zE3uP7_D1cb8~%4ohP!*2Lk&HP
Z=<?x1;RM^KUxs0WW}B*br3pokNydwY{!S{X<oIy;?~=61A1$(oOYA_8foG>!-g-w$`Y~C)3GPr476FiP6gQ|bmp}h9~bpn=*?0KcD#z{%Yk?N!}W{FTC7kQcHb0ye84XzmyC!#1@nt^y`&@7Tj*D)-=Dyv1aLW*^l@W+S(k^OKk96Mnua&;S;%Czm(1Sj3c2DMep;S*
%@0exg0CEeHJu>)w3ThPD?L^gZGFKH)akBy>;XLMJjhd@c>RHB|4{m9Xa7go6MQH1cQ-Yk3v4+SD%w<)y5MOx_-PSX<v46u2But1Cio@V*46P_<u~73FUi|jbFV8&ejiUX41k-x%uJm?M|pc68QYfHohYSBc>(TnE9fNarBz+7f~xIhKHgteM&rfZ$PBeYf1K~Mmb-$z
R{4oAsyea){~r!_Z?3(FoFAkMygRRZAGK%7D1E3^YCWe8shxzlt#+qRKzXZ|(HqZsi=1YCiMm;bBR=spPhFdc$;%aL!!N(o&gg-;a@^0w$NEVn_?o>@T^066C5OJwx6wHT_>SqYL>Psw4BTK2F2lGAg8KKNL9M3p?;z9*X!Wj|13UZ(c6{%)X<Ops89aH7l-CMery1Gt
gx?YBkC|pX8TP0Y7W1<hy!UUA=TfLbT#(E;h4D3$De}G!#VXdbIs@5atvpNCF5~**0ZSR-R&sHT*lWz(63`^G<VX3ZbQZHcSa<Yhu-3ywS%t7Cv|;EleT^C4i3aP%wFZNGMY!sGGQoVFb+G%3$o|B2(66z_3pze(;5K5hzS!zzQ1Bs1(bsWd_du3VBgXD^gF9s-U*8jY
?=B@Lye&__%DTdQ@-WVKnUxM$Vj%hAC;pz`%1MD(d3ikg!@nr+lV#%3PD|wd)cqB4sa1?(;jG_1V8ae{x<>_BAGWOW9vZhg&wL)HRV(zEULvc&rK|o`B4UE%aLcrpt14&w7Ut#)R7X6K_9rp(-|425E^pTT{Z3eE^&rJ+;`%&4i3>Yvs-PFM+9@IOab|u$%b(-h4Pmq`
<&s`@zY$?pNuaUojqWTQE66+)`(Jk`2{@X8Puf|hyj;ijP5r}IBakCT?A0VUJi_z+31g@vrSR3?Va{bhz_0aJZRmcE-ofj8pxL^kWAc!#y-ydaBiY!mz!8s!y|}m4c6*d23QORnc|p0|+{HThwH0Gd>(M!5uvQ`1({i-y#84BbgiMxMaEeWuo!_n^w`Yfw4G7U1AJ$6Z
P=Ilvnz60(-Gir|)S}_ER2JsCFgoO<t`A-~gr{2%kFU;CE%Z--qu(;u!}McV<X`ft+rX24BAH!#9qm)>lTyDc(v(`?##xGEYpau|`0IIn877gAOq*MJ!HKTmPcb5T3tICm=)ay!Q6Cm_FBw7PFIT{|hUeUkhU>TgTi>%2e(CX0>(RcSJMPEt<HI_~Hm%C<rofgW?6jSz
ZVQIpON^{1<MqS4=4wC2(^a~IpB1IFy9Vo<#3;M@@~QiCT&S^bv79F4`n2SLH1LyBSS%kSw_bI_f=b9FFUc4ksm;mMFYx!ZFz!CO2jo2iT680Ja-ahDk>}&xH_Ua)`saUp;4HRs1@F6;J6^)_r$C)7{QP`45nw$<Z8x+BgWy5BjQ=gxj>PpIRLOqr;6IQ!tW!o8Gbe*&
q5L;~7fyb~LYH~ZGp|*PYugEAYed`8mWlk<I(}p(`VLxuXS8K&naJlR$r>W13R$HYytN1OJ`HQVk0*U2X_5=w9Uv{Gg6|0)KH&?<kFe+xx({tP!hHx=dPEiz2T3{uHk+N9$SFU9gG)mnwPdw^c{Sxhu~qMLRv&^WJP~?@n#bcEu>B*xqn4Jfgu#`BGCIS<09;r6^tL|;
L##@cV?JCCkoir%`5M+fu6f*EbZ<|d>m1r?o|fllmr|?1+x|j(qrV=em(|{rMN?w7gC_wDKaudEYwC>a+|Z@+jJqqj@tB5I@z=eB7q#ShR$-%IaN|GqinJt)96>X5ka1+X*&wv-US6vQV1FC<L~$wN{_uT$nP>p~@g2DK9|<F1_dCdM8$reo&EI`N*G%e3Wtk|S`#pZU
=8*+>(0)e$rmsu}`U1vR7v)fZD6h}GFY;Tf`Jk}4NwSvtSm~dL70|WtzzNz=2gj$2-jdO=1Nt~Non&XktrImlptelVcgQ|Jx{>hjwPIQz6Pf2zW~3R6uQ_qwLC%0|6PWAEU~HGzo1nllbjWTW`El5yiFAm{#5#iLQy6neeaY9<hH)KzEB)I~gZnO!ap1#cUGLiBIgN<Y
d~OM`-Cw@*jqxsfdvBe#$!0v!{qh>0Z!crqkI7vbK{kHY7`}fWk+>y#*#8=pa9QKMe(ZMmV?GY{I0|+Y#}y`nkNb3r%tHOwV~hi&y?#ZU*CC!OOB$HOJhi=TMPnn>>glv_yYZFNn$NY8bMh=txG*XyuYkonq8xE8;<v#<-t|qL`NVi;^=-Y))BH~4KLAc&2fY_z`Ia!)
RsNJe2VdG3s=R%y4Sae~_%~*L0O<G-UfxEV!evJjYm=mo?@z8R>$;I8yCf8kJ?{$3d)VMT{P=0mW21fwa_`Vj^+TDg+x>o+^@IL1SmT%e25e##`Sesc<un<znZ~S~QQPZy!_S1<6@qQw)Y{g+2!HFVTl^EgrJVN*rE=VbxV_Pn`k|Zbjs=EdZ<sy})qkyWW*d};bpZT9
o9TV74bk(M9}h=+9UU?Rdu{PGQGKPk^Fh3|8wy@Mk%X2Q8(Z#*xMooe`1$j?KkBL9x$#;>e~q2S_ID*4QBaO2YZdg}8gTYru`2ORz{!_1O>Dbw<%_xFIz-<Mr>?JZzh<tD<kel0CAu8dNIHOi8BGQl3A23(8-Kv4GD%U_fSlHw*pFv!;!v;lHm75#R^fCRIcEtPEi?YJ
%zvWK$N}jc-68`1=1v>^*ZR4>;99w1QE9mCIak&1;EG96Vfny!Bv-6;ulN!$r0g=$SK&Le^(>=5p_b2mI33vomH(4lNH#o4gf7=D(eHjI3}mO)1+{F?wMG56n&1v=-Pp%*bE98lt=$UdV+;OPk^E?V(rdUfsPCzu^Bau3Fuw5{xxK$+(1RdL8#0G=4=LtukVOlUrw_U9
FtM7Tz;?-lmt6LTG@m{l{Umo|4PwoiflvJw-z$1Ux5#1{MP}Qo7yStQd>{E_GZ+^OYY!P+5#pn^yQOxn{8!j^W*FctKiKWpLd40<us3(IjCI@nk8WL*4c4C}?kK+0$qgV+Y?K^~@T~T5-Tbd^2u$^5Z>O97L5Z|t9zTVdoQX=g&aw`4???`L3r%~OoHWC-B~d%s9|Cn2
;{9#(XaAT~b1KXH6<O!schAKZ_&hF)z9{R^uVrJm-Elw6*?K@FW+4&nF&-}YEHgb9R`angKrh-Ezm@)bKZ!hbJajzhqJ8kA+J2rp0tZN^Ga}W**nR#URQDZUz+H5?ef!vDe^G1daF<fs<3h*-DZ8l4f|VonNoI1Atd>)LD0%0Uf7AcyuYlIa^hcs^1ibASQBWH^*dbjc
z007l#g6NT@ts_5dBOjRCOBg}4u+PjXHgAliSF94-A~~)KWhv9S+B#ie#Dxk{B>UsJvvTiN^AXFo`X|7!iZibpC6JY%)mc>g<enYA$y`k?WXVe?U9cPy7e*wk7^tVTqM0%efc8%_fxC!u7_ZFmwgdN@dUYdg%s28{dly_Q(D3Q3CmBAPsoBfQT6vgo=mNMr!(Xa*9e|n
$+eL6NgrsOyA<V%eJQrSZ51ZAgPR3IC*Ge_+(f@eZHL%L`VcH~r<Ni&PQ)+l4On{SCnhhTATOx(iS5FlC$U)_;(4zt66@%mmol+VehF-SQ`o(6CouC&vV{!yk^IICtRtg(vfw!GIS$Vnt2_N>^hjr7aU}8a1zM4O&OH3U9jD7K{OMUa>l=a=J#>YCi2PMl&&g}C6mDhj
Hwy$y-Q<eHu<B6M*hFk?r#3dj6B@fE{w+5YtonrrI;RDF4YK8LD6Ot|{IXED^+*4*>xq6n342rhEctly;Yh;XZCj<W?pzho9RGka^U;k~yZH$?R~K;NFS2VR?*5}6<CnqD`ss4n4$@|E2f>wVJjwmCm3*`gR`MH9mDyDzijqJM30<R;V6!)wiR|(sX!8Il^PJRxTUdYC
7HGK&@*#}I_A|f7_&#HHcQUINc)qgCOMd*RxqKSdKc5YJ??F8ly08Bkc=H|NC?~V|m)c35YT;bE@zy6pXSbi=V$-lnH}2gYZ8Zig=ueDvWJC|49y7q_GBAQ0*!V~6asbv|KQ>kFaJ@B}vNs_i)U4Qqs<U3*yTGC)Vm;YT!OJGwJ{$aGxwa!`-w*B%C8Pf7ACiIi>KZ)>
+7*=XFs+%|i|0KUPWac+LjJnj7Oo!?+jo5~oVK)g`WeDm(4E=^PEdmE`aOL6UNEIT5j#u@5Pt(1Z8rJUdo3vslWFENBLhM1oN$zE+;^PZ!uQUi`CT~srJ-k5BCNTf)J65=m#;wB#cCbXmud~N(5FOKf;`12OG#faVm%S_JvlTHR(PJ7x+t5aDSF51cP)Zve6CylIy^RI
|Idx^);g2a;v4^{?YrKI2KgAg86b8JV*vWWPOj{g4Zd@z1e+Z4YDZ@4h-P(GU8WcLC5!dj08gsJ1A3qbcLx1pXGapk`7b-ExtBTKq#ICjUuzN2|54arX`X6cP~4mJ4W8nT7T}v-fwjen-Obpu9q5!>2E%}#N1d+2+sl%Z%Y^<%=0i8sx@g;Jj-26LyH&0%#!pwnmnJbQ
W6>iS!KZ5EN$<-Oby@g?@Pu9EgkR-%__FSMa$sL6Dv2(=d(uvGxfYtTI$$*`tOM9#t2)J8&(~iVv-OEs!i;r?Lk}am_o?k!XdsWfm1=ua?2Tb_tCWt;84f#{rpLtg1$PiTIWZSbWBU`*2UTQezRHK4?zh$UWz~UKIdpCZc<L|wtPeJLgxPtP2;B&B7m{jvgr~Tw)+K8q
{IIKxfLZ?_Do@K0Fk&7^RWEdFvU59Eh`4R|_F2A>3+&&e*4<~f+J3Iz@Q@|sw6w%nHX`gCpDe6zfqb>etDWGI6?Lq2%$B#wY)csbVtH3*!3jPP!+#Aueat@{%)MZ!c4j-e4~H4~Lu=W-B>bZY{*YG^(P`U#BRPVlcQB4cD2DuSn|Rn@X0q~4Si~iLoan753;)+2N<$|z
!%wat*4el$O6@E-uwO^vhaZ5}S>?Jf#kgkhy`$Dq%|C;l-hrJ8kn#V<gNu?ero*9MBjX&?)o93+-7|6FJ(ZmjjSF3n_JDNBWP$e?+mE3ed^JAzC76E~Z~U3rsmwfF2s<_ElY<K}qGdd7aqM4*yY=O+d&t+*Q`a}FJNT7QP3SgWY+Z+{G4_2RgjGB41a2L|61(BmEp;oA
n_os@;a$x9*E%1B?MSYzL7tff6F%rS>8ohAiBc=P%}ofqf9!N__E1?RmsrKZEMdP?I^uSRz7p0UZ0~Y6JkKJ1D2NP0WHh^p#NsIGu{sTex<#(Ok9cecr~3h%^gd;M&;2igFXJUvz3Q}DMVN=B3ir$a?tcuwx6WB37;!oI9Y5&KT^^S|@a6&d)@XSd<v2sDx!TOY_t-T(
796iB{nMjR!{~NuZDu8oZeXW++}V(#C3kw2xoRnMP5puZ&&U$29cd{P%Uz!JY5j(rnkZRx5q9c>73O2h&hnT_YIk$nMV3;5(t2U+4r_47?IeAuc5nRX9(45v?L(wa#A|M%8Olp#p0I;hmYAgvfIUBx)mG?vUz&U*?!MIe$tgMBPU)Vpe(rKNbd-oghbh)iPrj@SukAoo
Uez`ztZ(@JIP!v>WV5c#r<v!682uU@1nMuvPHXvmJdt-Pb#2mx9Y)swE?wvZW^crf;vY84`|#U;iQ&7NLt2aNNUV;%tUj;sBrEhKyz6Hvh*b*WQ{Q5<_rkvHi)#DL{@efNQrF4SGoNWg-J%<KVG;Z!P1t{J{l*W1l~41pJmlkf#L!l?I_RHiPa^(jJh*|_-rq4q!y4}2
68vkIx<2MYoe9&bR@K{wb<oRL?^M`tovd?0O|o+^`g^f-De~qTewz<1vQqvfC**>cRp*HZTh}spK%{%5iEJcu_rKFU?g^CPFgM)QalbQ5_i?X{+-)zI`HLFAX-2-Rf!CD4AJ1zQu6-{Y?q0EzA-TZsns{PdsFaz8F%)KmdE`d$NN@h?zewtyJUjMLEWbNPUd$q$ZKa1e
kBj98?;l_`UeV+7C09<eHFA8mpp2G=T(u@~n+>J95EZ@(#IM2~&w&~HdHxML7?in)wZ|l7N%#c4A87}z7=5XK`!*o(D|{{sxpW0_xE3sb1}4=>tk&OFwR0ZD$h`HL>Fi>C>{M5RmsSJKPJO;Y{4RiBmBwa$+(%KLX#U-JSW{(~a-C?q-u0E_2Y<ix$F>vnV|Rh+sm}Ah
18=E@PQIy@tIreJ#o%JLuPLAO4i*3Jg3Lphh33pu26;VHcv<JRxTm5D@de!Lu`ltsw63im;Qqz;zl2jB)G{!haZ(62H4ol7Su3fXaGNFd_-_>%?aI0(n$!KIt?{^PdVz7gqSlMB1Gt_Qz4i>b?PJm88`e)8e~)Lb=YS9SK$yuo2%B!ww?VPSavgrLSvL9IWS2Jbs-A{J
jEx%;+vmHuemc{?Z+%!}J!KFG{3qVO%wGqmp2tguOYPX3cW<G&>q&E$4&@Gy_3hk2sp?wmr_p%k^?6s0jJ=il_#ST68VkJ5oNw@z@Uh0I#9es8RZzDq<FSecH^}vNrXv&c_BE*9&z<$_{W4!LzE7-KtcVoR$*zx9hR0QQ#~E3<aQfP7Eqxu<@Hrl{kTLE-<8GGX;PTsI
bvmtr(Mcj@x;}*k93EIu4wIX9qZ;o;D<7Au?kPR%<C2QH=`g1L+CSD=tv>cL`Hbw@S4+6Pcwo$x!Sfs8$<~V$boGP4mx=NnQS&ULZ;E<cPsS|h9^zRSYaaMnCpU_y`h(o{kXz**kDtrW2gPb*`JT}y($alO)_x7ND~OJ40dMF=l)@fix!2LE)pQL}vE45MMasf>4{)s{
9RX%?2Ynm<Sqk>I4%})lpTpP^qERx?myp?d6%5YnCda-foAlRLT@!NmG4caUOG>#y?q{|4hYRHmUljCtUK3p>y$MSDu-`CyK>Ey}89&9k1>(;|^^>28RnbK5Z58<!G48Txx?`yFALOd^j6DfPZUG_I;fq$A?J#I|21YT;w<G7|l?~F72+Jdus~nm45V?GSt|dQ>k@}j^
H;qd0L?zrG(PAB@cl><xR$Kj63d2eZ%R<ShJ;3h~`j&QcFYAl07@T1c874Qma}$;*LFT*x%a51+Xt_He<yhvhid1yP+#I)7O1p<NmzGHWEIR7e$XkAlo{0)#=kwsk>oV1!m(~7~{~pD60&mJ9KQNQld7_9|cbh}<q`RSO;ahi!((CwM2AOKT<Kb+t%R8DMepxl{UwzFL
@oBVFTt6R?!3(%E+Q>DLd+?v`?j<)%+UsN9-U6KlrEh_E`JI9%)5$WIne8HAQARR}?dgx_-ihRU+Y{7>Trpcqy1V{$JreuMr;97ivppumh@`uc*)8zX<!9g2y-rGc2PM(Tbwj^%FBEt){Bynk1jdm8wRSyJJIp|&{mYX)2|C8Xfmgx->PcH)P)?KHI>T7=YGz$0<J@$=
lMxMso91<oFk8K~6}+ZDev*Jcu44{&`V8cUAzFv0m<VG^6W$BN<Zw6_Z*MD;c#a2jwcqWV;^Es-dl~$1pj&r$gH-1jO)H%#_q(^5(f!iLwb81KsH(oHoBU96(XYM)oH389DDOn8!pZuCz&h)pb*wjCet5(*ISr1Tmu$YdTu$=QnCRc=nC~pZ;al6)x|*ja&m~~@g4kfF
{}s$TuXTJ~GHJ}s*6G~E>eFMR(9>2z_o*L<^E5EP7v)tDsv7)pqH7qvs84EoovN2*b~G8qGgHgDGFls!xkbB@AC|-1db^W$IvbBJ;MSp1dywDDNe?1fLI(%yO>tVS+hKN)`aSIno3V}!8SHH-jQ=TrkG|`6_)$s4vBV2H)E&}m{({!i-=)12a_`A1-`D@GZQ$+QHB+pf
+XQd19!Bw@a%uX|r%}Ov>!#h495jQR{w1T%sIS6(?3_UfX&v_`7HKZ?qMu<4-$Y$xwm<2I6S=v_A!R`6_w+fgI~tYW(zW9%X@fc~81^t_0w3yf?Pox0>zP#sOZ|(*8{j1+nbUK6)Hn3w^+&8%PaoDTzMLx}Px=>Krf6Pt9A<V^FZevnc`f-YnxH>vesA?3?n$lrU^UQ_
!}>&Kc@8Ab3U*#oTTQ=!7P;y+Mnhu5nZ@LAnrlGvt8&?wm0vZNYln?KgRwnmwYu<${(8x8mJYF%&eq4yhc(0-Aln}BAv;ghl#w(-HJk{2RP2rJXEKy$C?Zp%{JvaV6}jshxMl7oP~;o(WL3@W=IM7nCKu4}jV0Nif#d!rJ;OeqSa_eDBUH~k0`A%l$xY;fQQT#;+F6%I
AlVj1)`U+~byIbYyQ78lZ4hP$d8LWf6V{2oS~QNR=;4l&`7+DFnC*cc7WPk?Qpq6?GDo*z@kROf6QR5KE^Ko<bgt<l7v&YH<mbu)eK|HEno0yehc9gQAHflJ=@B<ty7=Dmv73cQEr8SS;wc`MgLtP^Cb-M|=9Z_JiEUwb`bzx@efSCyv7dQ(Ob(!M+sPbxU00HASHmhk
_wC`$<I#?q9M9bsyUqCWZr@$rbz|VsHGEr{pyj<wt)H1v<>oe?76&7`gI38VE3r~O>4$G_MHPL=-}Z!kj?+N7cZi|Qx*Uw0fL<*xBk`~_u8Y=|w&b5Bu+ZEnkNjbMGAZ;Tv9n(_Q48Bc{p32*1s_j`@7{o2yh^rC3oHK&W;&FgPJy2cBU;yxVePbNAt~cdz{19BIyW07
b;HA--9F8iT7M&L=o5VxTi?_df(Pxz4>pkBPQnJR;QL>Y-TDP=TgZ6!6Q>#Z%w9b!A8T!Q8IPFaTA^-M;Io5ZF~^yicA&O|y0n1>ahJ8At)1U_G<3BzeKm#nZceUSKrHWL3^}Bo7IiJTV`;epUq400-wg8S=G)Kd1MXXIdlx^&4%7V>V$7wg_vBD}V-No=#!Tc6>)p$F
s@v#@$Bds4bGfnWU2L@2v@`0eHT)?v+=@H;hm%{ycEU+JF-P?znQLtJE%D-%?r~A*9(M&!93T2?*W_PUxsvTTwjPg_nGx&Pei9utU!Qip@UV=;TPc{-bNW!Mr6x!3pp=f1C(3}O|G*BK!i--{J$n%gb)u|}hplRxy?)|njk)SHba_iM`hFO|1Jc#bhT;o#@ud?{Ww+7K
Bf_pqPV9e$QH*j^n7{ELRXKeIpLouvsF=7=|0EvI&&Ct~%UzOCfA^A&Zs|wZ<u^MMiE64x4$mPkN`A6<S~A~c7+^ZLgNQFG_rqI$kO|RR{=PxF$qoOnZu{Tv3R_i3ANH@fP>sZ9(t3Kuz@a64qcW=2_L)UI(Q~@M<3&7wKIslNtjF)}mro_5zwNvDk9CP_tMA83`>OJd
{J*m!$zg54cDN+L#;Qo#u<I)ixLRN4Nk>@7b#QyBZa_<)z>jU^;XA!3^R&1-jPJfCySdg)KZU3L0#@-3x_o%*$r_vCv|y)ok+A1zAL@aXl;`DryfguCsxGxdH_(0Dr6TJ67iOU)9`p=Yu!`JdTC@XxdBbh<)nzhVZ@oVm)@PE#+JntQc#9NzPFsbOJjB5kwUe)Q;youb
oGsKE{8FFQ-Z124zC5wz<O8(iTB+=|Gsl~l?O*&ll-*mz)-COkT3;w-btW;K^YfwaSK82NEGwgLfiL}p_RI#$wr-udgp4Rn^ksP(HuD<aX-DLY^|f4aH_e^!_2K4^`<XD5?f6kjZEP1#XGLm#<*gD^&QM3(Mtg`kEQKYn!N7VEuODHl;>2`EeCe<bf?Y4v>aeLpTFzyb
IvTk|`1k|T2yNO*UrMcCB$Cp{K7r`6eM{#wA?)=!8mj7SK)YLwyQwINzfpV7;W_E?+UHS8HBeUB#e3`JSYDR;%I-n;oBk{};ZKn!=zr&PQ@k`M*&c-%da2u*+_iAJydXZbLMOq{ipm!{Ana@S8%uw~pR33h3-Gqh+BsNr8Y60{wo~Y3nB7hNZ*Nzckm;>{QQENnlTz_J
C;oYY$jyO8`f3N}Wfq=37w&e3YnLY`GD|Oc!m5tp5iP{3u{I#GI=Ec0^bO#Jq@J3R&;j61IH8pg_KGKjRlQq`)%H<d(=1$TB|i2Td~GYwgu)NCx|cDY`jTBA0c(%@eK6rwWXJCChRxb5?Ej2~J+k%|CSy2x7{NiW2hMUM^!`jFKU#kSdv}tglf+h4UbDT2@bNu*z-Q$y
?NAMa8Igncy#)d-)2i6Hed_9uq}DG=V!WBc`6Uf|Z>*-&C9+9LuqC6|zPoHv0q%7joO@U*a^DAd*8D`}8{~-0azcinPtN!>GM}9Hj(nh1Za*ojncoM=PlND?&vlfpK^Yg97r->Dwp~-KO4HlK)@tpo)`M>cW3PZ-{(-w>5$oKUmpiRP{~g7<eo@1eOreM5ZEQ0$%|@RX
E2Y=Hox7U|pQ;b0|EvXFL$Uski*+NK{6Sr!x23L26TV*ve|elcre`M7!r>Bmf?{~e=Und}tbCVPnXMzS`M)~Sy_hyZrh<9-WTPHYI}cL}u5y5=y&t3~#y8HuSHKsrqLqwMd+%G%&Lc2`iLkEeSZ{}Z51#+cJf6_O@Ta`Q>)!BoWSr|EJ?~UXJ`+|~cX9WIJfDOPX9D-h
%k$hL)`NQ_w!cCaXwTm^fTXu{ffN9vlE91$YHzGo!o>FQuMPaGJU?4&RqUb@@|VkyT<UK2P$@q>dFxB;Xf?+TH~&Td<baW6!eev5NcO`T$-(?tNmh{MhoWY7T5W1_O-Vj&HAJjJ>0o&&bmBSb=4uW%+4n$!miEhaES@pi__=n`cevX7Qrq8^vTm^4_CrASJ7|D(+SO$T
V=i<3)A|SBXb0D7BA?3>@UZ&C=r(MdJ=Wa%9)PA#$o=|?YnZl4s5x$3TC$?#A0nF_MFl<#>J`WPI$`TleETtc>P>iW9}v#g^^N^J0vnqPE89+9-^na)B7Ry14>+oKL;nkpN*NhHM+Qe*^+Df68^jj5N3icRG6_^E&dBy~zhmU#P0~v<xncUf?}gsGqSpDiAsOo>X7pEb
+FEjaC9b^-ueOY6cw;p>E6KgFn#pBind8^^H+)C`tW+bj98fz^d6jSdiMLG*mA$X|_lef=dKPsw9R+YN$bAHVtAK9&6J=A;**WBg_)HY~jpXM^&*Qr#T~e%^`z9LU2Sojn)4AnZ(9Sk$YeslY$B>s_#4~CWQ%9u(%rQaUB{LRtR^hKUe59mI(o3=p9-q^tLjgBc!-d><
iginzso9d>kJcx>r{|JiiMFfNFYAFP6~{9w^UXx7$A&j0%Brv~@(mbml_ksK_g15Ro?e9g**m2_$q7aIMsj#-X*nc5>>XIf^OkY<`$@V~*ZJb{D|}6PUSETe6}SI)GeM3<=%x8U?svqT?Xemm%TPBJQS(ouZ9kNn#P@FI>uKiXpYV=FQoC#~)+%~D>L`WvJGa(dkT2uU
M~}Fp*3n!Jz)+f?KHgKSbJ1F_6XAIoc@{jND$lZn?6VRM9HCvZ1dNyn_Ek^qUtm?)E`etyw3&>NFWg+8KCXsViFJ<uDyc3AnUm--Kl?6J57_~}8jjgJ(k`K=vRV25&?opPtmrmZKFfTb$CkFU)ARjvpwD3);LpmMSVLJL^?g3I{#q+!Rb0PVYt8Bk=@==&bu!5;thz}*
CqqSCYd-oqhqTwXnIGHB{=8atOAm6*A-5%P<xJqZ>BpmR$%+13X(#!83%}Z5#w#b|-Cc>vzqFm}4v$NAL-4x?P%kILzNt=FDJS^$9I-XfP8PYvvcuVVwlwmUD;Ct(t)P#rkJC6UtJmZk+gs{B(M5h0wyt{jMC>>D)Fp%RC;ZdI?mX?UZ^#>{iu+M2r);m2bU~q&2iNj}
EMIfQjf{Ums3veWbj`iVtRG>1p0W2lZY&vmx<97%w60Y5-``CiJ*_*4nij+wx&y@d5UusCttEp1b@8e_ph#hun7v!S%gk8Uq_)g&5?*;%bB4LGeWAnsYcj%J=ii&8M#%EJxZYCyCQ19?Db{l}lNP`lxycg`xPL$#xU}CVpM|RYC*=&R@fWS??sqYn5q2av$r`#_Wdjcz
NN@1@h_ArUilgQ0OQQCZrb$!cX39%`u`4S@iJ|t4`!2r!9SS}dD6>NcioJ!-0~`HQ4`>@L$&)S(jLr5xSQo!5+{r5GtT7hMoPPuUCE%Asq@k-DO_k4+N6Ev!wV&jgVvQu-9p1OL3w3Oh^^{*NFEJ}^(Oxii8LJ-e`B;r}+Rp#WT>Ta^Y<_I4<R5S{nLNHxt#4#eS4U^+
BKW|Jq*k%D(qBus7h!3ad`9qV7BR65{$;15mxiA0+rX+PdG;2ml^bnWdj@P|=j0N}N*DRpa_%=y#)FPE;L1bdy2gqm^oA9eh*dyO*!%OY_~RvgR6fCPX7H~$Xo~J&VRo)*rz)D^`#yDddrI9*d*5>_^q^=P_B@xBBV@lzn%xbOZ<90mIj(!$^YOdfUu2;uoChf&JH%>r
u9R=}EpYG@8O^GmO@g^^BU8o1`qU%^|BnNM4KEH_ZEc=pH#1cn1lYu^510P#Pv6YFOKdfbrHg&4+kGZ&9d(U*Yh~ZcmBX*56LZ(}kne~G+}5$=-9OZap1bK8e+KSU7$5#NX!z~KW=;5lRk3ZuPYcPksJc6lJk@PYPVc&)4_}gLu>pQWl+PK5F2H<Lm;A(ef((+i`WuM3
5{!1C!<fC(v^sEC)VfSuBc~n;*p!#+e@!<1O#k(L<h-<YH{`B+Ai088ipA-9BE5-!*A*pm-H0wn)^E6t#E9#I#0&9-h3)DIVHLvaX`Bqq{JO@4o-fCEzN3ulNB;MNY>_0NOHTPuwQg*zpXV>=+tNF3yMHXcjJ~0N`;ugx@-mA|`7^pJJ-W4asy4MftOdylc0%E3co%Pd
x|VTYQ@uaI72n3=N9hG@^%1dD*wt}Eqk{6bc9U0_tslttd!wXK31|ZN&;zD2pXlo0Uk>|=Tv!o^3nvv%!kmwX?#|cLeCjy!vW@ImS~`PUS9P{~kC<5Hi^nz64KftQ`-hB<Y?MvnHv4#3)eFqR0Wf<w*Ru#t7d$Al*l7zFbXH8PdSoWCbKcf{yu6Hn?=RH+ZmAa2zhIvw
WRqWu$6SG_9D!+1wBDFx!&S^;N%GUnu;m8w9f+TD;vzZJZ?XC|mg(;a?|joTCfmzaf<Ifs0{;f@{{fL7=aU!xDmMkBdQI=hbiDVJtngi8fBAp(N%F@a^0R6>J?<Y!T^~r<17|A!ilzzvlgMwbhRW;L1KJ+KTK99`Wl~=4ooQ_{%wE4n`xD)>z14eJNZyZkulv68P3$ji
0-jF*zf;aH#D!BxY0z@zr63vP6bz%e<dW~ngL`!!nXxyB|0S5;L|>E7h>XKp(JgcRc)A^W+&vL1l~mq!mQgx0)Gp1dwripvh%BKudn}yt%Sx`vCfWJ-S+&m8SFH*|=v9;ltJITS)-~K+@)I?ZT6)fZ=dBl33B2=leLOnoJNQm+lQspz)4O<iA0IuU|JDCV>9B3pjcrGe
bz|F4{?A5k%|Seveti@E6$9`7V6OYh1bxI6id6(v|JMEPce3g#Sku$d05?&``;A&&?|56Mb*bm?QflnRGkU9V=R>_S+hJkV=d4znRpw1E!(j_0z}Fd|*Hm)LY0ah0$<=fGS9(5qUUE`&&DV*m@4Di574U~C|J%QjvW6IiYGEm7!On)h09iwQGE=HI_{2$l#;P656E2%e
hu<{zulVP+mtOUs!{B~&8)I4G;$!9X3zy(BM!SgEl$9Uz&K%6yov@B;)nPK=F#<2n%;>X$OLz76P=jVYoXYl?K8PRxNEX=ui?-AKFG;+Ph+UQReuu7iKl$%mAs9w4{jWb-Lg1j8c$zbyvni_huyf6Ys`Pt^x3)xn0Tk>-G)+f4J0|1c12+tj;H5ixy64=(as9}u8OYd)
T3L5s*Oa<EF6=<G3N6;V$Z}ZP5O;Q-Cp)?GklMP<F@8Hr8%cR7A^nN&s#;V(bc=mj^h9+x(B;94*0>4sto|u>Ue`<O)U~BJd?Y*ei4S#d?0n)W{+%IInm!i#sZ>DEK1d!sNABoHbd2PV`}{pFv$OLnk2Aur^;w-K=iO1A;@i5cewf_vUJ2KalayURw)^A?z8@btaAphZ
qIbhy5j($V>y;0My`shOr8HRA&Pl8Wg{Q)Hujwmrp2wMw&ow_0)>zg{q8l#%tzVgC&S*mDlz9znriDjXU35EfX6k7rsL+^P83Tt3z*#1PA^YKz)){ImJh%th`~`{kGwkiQ>k0x5@;}CUx|HfgDI+ysIUP=}#mm{StI1a4eCTaenY-`8I@U|pdWCG&VYa6Uj4X$)+@_Dg
71j}Z%UzyWWp_(+#Oyr8y{YSC$pJ@=$(>L;;~F1$`&m5IvgX~?o`?2+@+Ry%lUP-aU-`s@&}-@ip6NLl>sU>ad(^7Lbkl}@rmS==QupV?g*uBC$r-}cteakP*eRAH?EbNC2!+Eb-n?AL;XjMO)Pam9EsQOWsF*5;q!S2R4n|jt4ByFZ*G17@pK|q-6)ca9E&pcWs@M3Y
g!gaBVU5nt*}2f`#MaFkV66h-4agb%s0u&XOHQ<^$}{y_e7L0Sb!By|yd!manjyY;bUgl}q_OU<--Jci;DNogkSihiwL6j3hphV&Hn!EJ1fIm+p|-%@XRvE7MwO2ls}8??gr~m~PD|bj|9cQ0oZ#BI`h4yyDes?mrDC0;@zM3DLaeSUot#E9x=5?LSBaRXTqbZohUK0|
T{q;}#_B4#RvyU*184|i+e2p90uy~VoF^y@np+;X{hr0(0JrfF>vdJdH;LU%K9lra?5zA69f>ykzOD!v=CpRfM*ID2V!x|S=4qajf8?i7OSdG~DQh*5u<3l=jFqgTv8`IC<EMqC6drL-YY|&BbzAI{=tgXeKNXu5iBwK*DP>$Kw^xRN2=B@JaJk2c+kd?GkCA7qg8qeN
Fgfl%v`P!?^o%qGbq{m3Twve>@U7ax7uv{3Sl(cLpV+yejiQlG^i8QAw>;qwZOx}^g>}@e`hhkkVte?Wj6Q<@tkv^=4t_jYXAs5K&FV$C{Z3S&operzmL9Dm$Pszncrsolc^v)Ph{&ny#`}@lRr=r|Bitu`T(nQGy2^2#iH!mBkvRQH`ngASt?nYT?Z$(9x?z5h{O)_Y
De(DB%<l}>mN?nR)1Bsii$Jws@VX3vlitHKo<NoNV?=dbl)NOlZCqh35G{49U6)v1&FOvtGp1+_wBtRl0BE$A`B{W7RgxNDcz*1El;=34gIpn($ZRFU4&q%OI9Xfratt<j1O`7+T63QlWr9p`J)=WWZ7mo(5Y=|$qFthH5V<`)WByQ2;fXmlhigh+_>QOno8&YzYf5~+
RCag7RBS=!|AOvz-5A?--=6sxVO?WgC)*q8mf?#Y&NNc0#9xhd)dj9^TtT_%hw=RR<!gCZ254tlqNk-8jC(Ge{%vO9lFyCa`B2ND#cRsP#6)kbwaw?!!NmWUenzN-dK!Dyk#F2z`Y))qC%UW?<IYPCSJzLC7Dcw_&2}0cMK3o%iIhMW?)9yhKU*>AMcn7dtIqT1QT<*G
aeoCZ?IgPG8mtRrv9*QedWKm!4T|OVU-~Xdh2x7#x!4H5#INKkfBT|RMlyjT@2R~f{YXE7?Vdpu?uB(NAP0>i!Vkd9j}rYy$QMP(SMP%qhxH<}auT*zTkZ7dQD;@$o5g;R(R$h4@qHtWs%d?n(>kDoEg7+HPR2e>{{m5_F}Lr)I>r$pcePj;>v9mPeu$9D{IrJj)FEW{
wM2(#6=rCFE9O?Z21NLMaZO`2{HADwPY>5!tPA~Uor52J>OKa+z6z*W1PnHQc%Cd_o_r8(lbOs?8ZRA6cHNAXGLSn?!N>0C7ijftS{sgOyG1{UPDh7j<=t*RF1Et;_Gf)p-Jt7yl70jKTnHZ5l#23&T3?#q;qOa`wzJH`-|(8Zv@Du%D;V$-dA2W^vxO_6L$t4JqF2eU
&P~Ij%d}5yIAh$T_xWtGrS1jo?@FU-uAvqdn*U(q5nyc$ZyZC!=R@NR;%Pn)J%nuZ))~9I4uTJk$3oZ1-Wl8|v1&&rTz{R4606Q#@~Zj$?r4k_^smMe-FO+ulg5#wP$RInv#?;R+O{FoQ@nyEtSmc0?!)Msi#nG3Ow*~M%1;}RtdJbj_I{kZPfMVJ4ugH?G`FATDrim3
>u)BHl-tRJ-2%MM`uH7#fuGm5T={#H-W)iO?XkTI!uM0d^rFQ7eexVv%}Y)j2l^M1$E0!S?rK#5a=8;AU)s2$U}4?(Vj8FWlFPWa^kq90Cy&7MT83Wi+d=lf7;_DsBJ&ve86669If}ZfhfggdlUJ7ZXvR9^oR46yIrw{3SJ{mO^<HBJ59vn#iCzNJr$keum;BG}E;C@d
@o#)b+)3;`FRaR5B(Ihy;t#@$ALBZs<yZK|_r%VF`XsY-Lv!K}_Qt#c-nT#|!M$ed8<JJq#Rf)iMa|`=lw&+`jQ1cpvjD$cgBI*YPHu?`*n|iCg^s9&MHY~|OQW|QB@W=s+^;l>@>Lzp6*4<pE$oFx{tB&{AWu76iJYH&%vaXTQ8M0dZ`wV|u(mXjWcfly$tLN@9rnU9
jh9$Y=-GCH3?DoXt|r3&-^H(|Xis@dyOYyCfziBYCtpD052Yoe=>!5y=89=UeG*eGQFvpV$jGjMKUwj@2;|wwv*l-emqGW|)?JW!e>HRyG{$0F=@9sP73F7p05ah#_rsP3`ro1o&Z-PO9JEo|u(vo-tV;4_MrM7ytsC!V?ztG>zsy~1g}WrE6^A#s;X94O`}XXi+r}B5
^lxx+J8E^UBuOjSfB9H^thxS?kkWbiCeih$-U?OFJIfs6z8o`u6|Y_#`nP5Rjck@`g}3HIn5FH+^Fq9?hOWl;Pq-%1L5FJvctBe?TyME9wVa*&&`^8EcxS<I7IhX3_6L~=HfP1lTgeAR+9drN`xFTEEwh1kMag~f@W4@^^+fp4YBGiO{F_HMs*h60CR6-h#8eiS*ZLU;
Zksk#ge`>^&C<7JLO3aZNqfi-p$q6rX5$!l--X9nHQvX?b`05?;4=MyNZ0_&?acfYmF7h267YU3xLb{9aY0|(D#uy16@mMh_ikMEH||)N?|us|RAb&AlvzB1=LxLOa8Ahxw<;lX$*P-((|7UCN#NC8X5dXRrl#0!8Q$!J2i<~|Uq#)NK)3!4PH)izuuSU`zFX_#QyZ{x
R~UxvTeAA2M_^SC28=ijh7<|iXcxoe)4^vRMIZ0ys=K5wPvnA<OBZTWJ|fmtz8E8|L;f_jTnFuQMjz(y#Y1nN$m%+Ta|juDdegG&@$`X2UbWEM>i1B^V<AuY1X1uJ_pqHynS(~n#?w6pmUYLr1NiedwSAJ;!Va&)L}7MNY8YeuLr2OtSZ@XKlva9T<A=fbTa0-UPjwI!
u#-NswFBC4l%yz%YoUTjCBEBB2Z34FVNNeGHme!_HO%m;TCJq7xXbUb*Gu93^GyAQF+NTV$HVxo`+RP(KFSZn<>wJGrYo<7H=OChDunH%FT<!$;c?UX)NwreC(tH6HnwVzclBA~OW|5)h`Hie%c?frhL_hBTmLexYiB%Okn?g$egqxopd2JvC_dB<u@gImz`OHcV`;Qv
V(1OlfH~;Tr>#e1A$(&ExFT@iY52z_u6=;dU)DPO*-Nc@(@C`Pa_qH?Ct48dd#CJf$t0$H+sd=d6}|+1-r&xL+bzim_v5K{qSkA3feqpduZVTBn2qK75%F`w+ic5JNqnORR~`$F><=sS@nH?f-f3rGgjMiqv&JP@Mt<vTF189Z8f%`%FRX{)VtpKsEXg+uW6$EmR13W4
6fyrhF;ET0xD}M^XZ2ZA_s*D?+Q}@d;%#qlZ{st{_&0LR(b(ujc)NF&r$~Ym7a>AV@~l=5xED{o7-n$=-|Zc`$xR1it*72OVs(I~biekg7;%E1TE78D9=-=Iq-rr#o=Dq|hByeb?iBhfRwJus#~aS^lXzJD406X2W~4Hj^-a7k3BB>Towo6&LG2!PW~vm=R|fCM7wXU)
4Yh%-htoLCr4NCakBafEOl0B=MD%Yw-vLl*TIgAE2K%kX7mn#%T};k90nTM2VkE3$#DzI_cuih87fzQvgCAHO$i3QuS>A=xs->N@aM)#8lCeL+%&!g|&v#m1OOP!)o{^3W*N}UZ0ZUpi&nfkj6T%*mbYkZdb1*uq%$|(TTW##i#PtGZ;V@BuKpzg(Zs&zPqg~W?;eAQ|
suR4%>+9h(Nh@O56m}&d>YvoQIT|{T7Z5vDcP~+5YeJ>O-UjStWDiMKK6MJ4rXh-QhIg7)4W%fbI~(@i^dZ`tff~28Dm=I&)|v-eJeRsZDn6`W*~*M(WT*IheV+3)Ily{|ZPadfNh8KrktbZuUF=lrE%Nanj4Mk((-t7DRT;X5=Y9byPXQUq$%o)~%KBT%8nLZydsy?i
a4IVfKe5_N--e#!TZoSRF!OrkukK)3J^bJ&Jas!>5hIr@;&;E`k*CyF2=<eYGsyO^{^nBmFU3L?JF|z??#>@-hUKz;LioxCe8kRywUm1B!E21a6gqkq<5(ZgG(M~LhNUv7^*acg5zoyp6~m4|Nqs{ip>AtJSoJ*4?4A#+={4}M<FLb;_*yPGMSRr5b8hGgM)wKWa|tUJ
#Y=XF4jn1`hOQB(wy(4o%C~sx*)@Ah6^E~<)N#)dF!eJ3JA(x-*$F=4XIoh9eT)3`EjBvK++|_@(_o?Ec<eIn6Ce5pHwFV6i|x!@&K&>Ozut#akSR5?GmFiE^~0=a?>F(|n`Gg^JlQA^zY4f}9F(iTo$RctgKaGf^}6H3dzFaz$;H@bFdM{fx|Fk_PX7P=-~Rz`2`I1
"""

U_EPS = 2.0 ** -53
ETA_SUB = 1e-290


# ==================== Exact Rational Linear Algebra ====================

def frac_mat_mul(A, B):
    m, k = len(A), len(A[0])
    n = len(B[0])
    return [[sum(A[i][p] * B[p][j] for p in range(k)) for j in range(n)] for i in range(m)]


def frac_mat_T(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def frac_mat_inv(A):
    n = len(A)
    M = [row[:] + [Fraction(1 if i == j else 0) for j in range(n)] for i, row in enumerate(A)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        M[col] = [x / d for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col]
                M[r] = [M[r][c] - f * M[col][c] for c in range(2 * n)]
    return [row[n:] for row in M]


def build_exact_cayley_U(nums, denom):
    """Construct exact U = (I - K)(I + K)^(-1) in SO(4, Q) and verify U^T U = I exactly."""
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    K = [[Fraction(0) for _ in range(4)] for _ in range(4)]
    for (i, j), v in zip(pairs, nums):
        K[i][j] = Fraction(v, denom)
        K[j][i] = Fraction(-v, denom)
    I4 = [[Fraction(1 if i == j else 0) for j in range(4)] for i in range(4)]
    ImK = [[I4[i][j] - K[i][j] for j in range(4)] for i in range(4)]
    IpK = [[I4[i][j] + K[i][j] for j in range(4)] for i in range(4)]
    U = frac_mat_mul(ImK, frac_mat_inv(IpK))
    UtU = frac_mat_mul(frac_mat_T(U), U)
    assert UtU == I4, "Cayley gate failed exact orthogonality!"
    return U


# Exact real spin-1/2 basis operators (note: S^y = -i * (iS^y), where iS^y is real skew-symmetric!)
# Basis for 1-site real symmetric density matrices: B1 = [I/2, 2*Sx, 2*Sz]
# Real 2x2 matrices: I2, Sx, iSy, Sz
F0, F1, FH = Fraction(0), Fraction(1), Fraction(1, 2)
I2_F = [[F1, F0], [F0, F1]]
SX_F = [[F0, FH], [FH, F0]]
ISY_F = [[F0, FH], [-FH, F0]]  # i * S^y (real skew-symmetric, so (iSy)^T = -iSy and S^y otimes S^y = -(iSy otimes iSy)!)
SZ_F = [[FH, F0], [F0, -FH]]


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
    """Exact Tr(A @ B)."""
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


def exact_real_1site_basis():
    """Basis [I/2, 2*Sx, 2*Sz] such that real rho_1 = sum_p v1[p] * B1[p] for v1 = [1, <Sx>, <Sz>]."""
    return [
        [[FH, F0], [F0, FH]],
        [[F0, F1], [F1, F0]],
        [[F1, F0], [F0, -F1]],
    ]


def exact_real_2site_basis():
    """
    10-element real symmetric basis B2[0..9] such that ANY real 2-site RDM rho_{uv} equals
      rho_{uv} = sum_{p=0}^9 v2[p] * B2[p]
    for v2 = [1, <Su^x>, <Su^z>, <Sv^x>, <Sv^z>,
              <Su^x Sv^x>, <Su^x Sv^z>, <Su^z Sv^x>, <Su^z Sv^z>, <Su^y Sv^y>].
    (For real density matrices, <S^y>, <S^x S^y>, <S^z S^y>, etc. are identically 0!)
    """
    F4 = Fraction(4)
    F14 = Fraction(1, 4)
    def sc(c, M):
        return [[c * x for x in row] for row in M]
    return [
        sc(F14, fkron(I2_F, I2_F)),       # 0: 1
        fkron(SX_F, I2_F),                # 1: <Su^x>
        fkron(SZ_F, I2_F),                # 2: <Su^z>
        fkron(I2_F, SX_F),                # 3: <Sv^x>
        fkron(I2_F, SZ_F),                # 4: <Sv^z>
        sc(F4, fkron(SX_F, SX_F)),        # 5: <Su^x Sv^x>
        sc(F4, fkron(SX_F, SZ_F)),        # 6: <Su^x Sv^z>
        sc(F4, fkron(SZ_F, SX_F)),        # 7: <Su^z Sv^x>
        sc(F4, fkron(SZ_F, SZ_F)),        # 8: <Su^z Sv^z>
        sc(-F4, fkron(ISY_F, ISY_F)),     # 9: <Su^y Sv^y>  (since Sy otimes Sy = -(iSy otimes iSy)!)
    ]


def build_exact_gate_tables(Us):
    """
    Precompute ALL exact rational bilinear coefficient matrices for gates Us[0..2]:
      - Q_vert[s] (3x3):      vertical inter-strip bond (a_c, b_c) in gate s: v1(a)^T Q_vert[s] v1(b)
      - Q_1g_a_u[s] (3x10):   1-gate intra bond (u=a_s, v=interior): v1(partner b)^T Q v2(u, v)
      - Q_1g_b_u[s] (3x10):   1-gate intra bond (u=b_s, v=interior): v1(partner a)^T Q v2(u, v)
      - Q_1g_a_v[s] (3x10):   1-gate intra bond (u=interior, v=a_s): v1(partner b)^T Q v2(u, v)
      - Q_1g_b_v[s] (3x10):   1-gate intra bond (u=interior, v=b_s): v1(partner a)^T Q v2(u, v)
      - Q_2g[type][(s1,s2)] (10x10) for type in ('top', 'bot', 'diag'):
                              2-gate bond across adjacent gates (s1, s2): v2_top^T Q v2_bot
    ALL entries are exact Fractions (ZERO float error!).
    """
    B1 = exact_real_1site_basis()
    B2 = exact_real_2site_basis()

    # 2-qubit Heisenberg bond H_ab = Sx*Sx + Sz*Sz - (iSy)*(iSy)
    H_ab = [[F0] * 4 for _ in range(4)]
    for term, sgn in ((fkron(SX_F, SX_F), F1), (fkron(SZ_F, SZ_F), F1), (fkron(ISY_F, ISY_F), -F1)):
        for i in range(4):
            for j in range(4):
                H_ab[i][j] += sgn * term[i][j]

    # 1. Q_vert[s] (3 x 3)
    Q_vert = []
    for s in range(3):
        U = Us[s]
        UH = frac_mat_mul(frac_mat_T(U), frac_mat_mul(H_ab, U))
        Q = [[ftrace_prod(UH, fkron(B1[p], B1[q])) for q in range(3)] for p in range(3)]
        Q_vert.append(Q)

    # 2. 1-gate tables (3 x 10):
    # For 3-qubit operator on (u, v, partner) where gate U acts on (g1, g2) and bond is S_u . S_v:
    # Let's build the 8x8 dressed operator directly for each of the 4 orderings!
    def build_1g_table(U, mode):
        """
        Compute exact 3 x 10 matrix Q such that exact bond expectation = v1(partner)^T Q v2(u, v).
        Qubit ordering of 8x8 space is ALWAYS (u, v, p) so rho_uvp = B2[q] otimes B1[r]!
        We permute U (acting on (a, b)) into the right two slots of (u, v, p):
          mode == 'a_u': U acts on (a=u, b=p) -> slots (0, 2)
          mode == 'b_u': U acts on (a=p, b=u) -> slots (2, 0)
          mode == 'a_v': U acts on (a=v, b=p) -> slots (1, 2)
          mode == 'b_v': U acts on (a=p, b=v) -> slots (2, 1)
        """
        # Build 8x8 U_big in basis (u, v, p) = 4*u + 2*v + p
        U_big = [[F0] * 8 for _ in range(8)]
        for i in range(8):
            iu, iv, ip = (i >> 2) & 1, (i >> 1) & 1, i & 1
            for j in range(8):
                ju, jv, jp = (j >> 2) & 1, (j >> 1) & 1, j & 1
                if mode == "a_u":
                    if iv == jv:
                        U_big[i][j] = U[2 * iu + ip][2 * ju + jp]
                elif mode == "b_u":
                    if iv == jv:
                        U_big[i][j] = U[2 * ip + iu][2 * jp + ju]
                elif mode == "a_v":
                    if iu == ju:
                        U_big[i][j] = U[2 * iv + ip][2 * jv + jp]
                elif mode == "b_v":
                    if iu == ju:
                        U_big[i][j] = U[2 * ip + iv][2 * jp + jv]
        H_uv = fkron(H_ab, I2_F)  # S_u . S_v on slots (0, 1)
        UH = frac_mat_mul(frac_mat_T(U_big), frac_mat_mul(H_uv, U_big))
        return [[ftrace_prod(UH, fkron(B2[q], B1[r])) for q in range(10)] for r in range(3)]

    Q_1g = {mode: [build_1g_table(Us[s], mode) for s in range(3)]
            for mode in ("a_u", "b_u", "a_v", "b_v")}

    # 3. 2-gate tables (10 x 10) for pairs (s1, s2) in [(0,1), (1,2), (2,0)]:
    # Qubit ordering of 16x16 space is (a1, a2, b1, b2) so rho = B2_top[p] otimes B2_bot[q]!
    # Gate U1 acts on (a1, b1) = slots (0, 2); Gate U2 acts on (a2, b2) = slots (1, 3).
    Q_2g = {"top": {}, "bot": {}, "diag": {}}
    # Operators in (a1, a2, b1, b2) ordering:
    #   'top'  = S_{a1} . S_{a2}
    #   'bot'  = S_{b1} . S_{b2}
    #   'diag' = S_{a2} . S_{b1}  [diagonal inter-strip bond (c, W-1)_m -- (c-1, 0)_{m+1} where 1=c-1, 2=c!]
    H_ops = {}
    H_ops["top"] = fkron(H_ab, fkron(I2_F, I2_F))
    H_ops["bot"] = fkron(fkron(I2_F, I2_F), H_ab)
    H_diag = [[F0] * 16 for _ in range(16)]
    for S, sgn in ((SX_F, F1), (SZ_F, F1), (ISY_F, -F1)):
        # slots (1, 2) in (a1, a2, b1, b2) = I otimes S otimes S otimes I
        term = fkron(fkron(I2_F, S), fkron(S, I2_F))
        for i in range(16):
            for j in range(16):
                H_diag[i][j] += sgn * term[i][j]
    H_ops["diag"] = H_diag

    for s1 in range(3):
        s2 = (s1 + 1) % 3
        U1, U2 = Us[s1], Us[s2]
        # Build 16x16 U12 in (a1, a2, b1, b2) ordering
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
        for kind in ("top", "bot", "diag"):
            UH = frac_mat_mul(U12T, frac_mat_mul(H_ops[kind], U12))
            Q_2g[kind][(s1, s2)] = [
                [ftrace_prod(UH, fkron(B2[p], B2[q])) for q in range(10)]
                for p in range(10)
            ]
    return Q_vert, Q_1g, Q_2g


# ==================== Rigorous Spectral/Trace-Norm Higham MPS Certifier ====================

def frob_upper(A):
    A = np.asarray(A, dtype=np.float64)
    assert np.all(np.isfinite(A))
    n = A.size
    s = float(np.sum(A * A))
    s_hi = (1.0 + 1e-11) * s + (n + 4) * ETA_SUB
    return math.sqrt(s_hi) * (1.0 + 4.0 * U_EPS)


def matmul_with_frob_err(A, B):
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
    Rigorous tight float64 upper bound on c = ||M0^T M0 + M1^T M1||_2:
    Uses floating-point eigendecomposition G_hat ~ Q diag(w) Q^T and rigorously
    bounds BOTH ||Q^T Q - I||_F <= e_Q < 1 and ||Q^T G_hat Q - diag(w)||_F <= e_D
    via matmul_with_frob_err, yielding:
      ||G||_2 <= (max(w) + e_D) / (1 - e_Q) + e_G!
    """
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
    """
    Apply single-site left transfer step to (L_hat, err2) with ||L - L_hat||_2 <= err2:
      'I':   M0^T L M0 + M1^T L M1             (contraction <= c_k)
      'Sx':  0.5 * (M0^T L M1 + M1^T L M0)     (contraction <= c_k)
      'iSy': 0.5 * (M0^T L M1 - M1^T L M0)     (contraction <= c_k)
      'Sz':  0.5 * (M0^T L M0 - M1^T L M1)     (contraction <= 0.5 * c_k)
    Note: ||M0||_2^2 <= c_k and ||M1||_2^2 <= c_k => ||0.5*(M0^T dL M1 +- M1^T dL M0)||_2 <= c_k * ||dL||_2!
    """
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


# ==================== Exact Rational Self-Tests ====================

def run_exact_self_tests(Us, Q_vert, Q_1g, Q_2g):
    """
    1. Exact 8-qubit (2 strips of 2x2) brute-force statevector check:
       Verify Q_vert, Q_1g (all 4 modes), and Q_2g ('top', 'bot', 'diag') match exact
       256-dim statevector <Psi^{otimes 2} | U^dag H U | Psi^{otimes 2}> with ZERO Fraction error!
    2. Exact 4-site MPS Higham enclosure self-test:
       Verify step_left_spec + step_right_trace + inner_spec_trace_err strictly enclose exact
       Fraction values of Z, <Sx>, <Sz>, and all 5 nonzero real 2-site correlators!
    """
    # Build an explicit exact rational 4-site real MPS (representing a 2x2 strip:
    # site 0=(c=0,r=0), site 1=(c=0,r=1), site 2=(c=1,r=0), site 3=(c=1,r=1))
    # with nonzero <Sx>, <Sz>, <SxSz>, <SySy> etc.
    T_int = [
        ([[3, -1]], [[2, 4]]),
        ([[1, -2], [3, 1]], [[-1, 2], [2, -3]]),
        ([[2, 1], [-1, 3]], [[1, -2], [3, 1]]),
        ([[2], [-1]], [[-3], [2]]),
    ]
    # Exact 16-dim statevector psi[s0,s1,s2,s3] in Fraction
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

    # Helper: exact expectation of operator on 4-site state psi
    def ex_1(site, op):
        num = F0
        for b in range(16):
            sb = (b >> (3 - site)) & 1
            for tb in range(2):
                c = op[sb][tb]
                if c != 0:
                    b2 = b ^ ((sb ^ tb) << (3 - site))
                    num += psi[b] * c * psi[b2]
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
                    if cv == 0:
                        continue
                    b2 = b ^ ((su ^ tu) << (3 - u)) ^ ((sv ^ tv) << (3 - v))
                    num += sgn * psi[b] * cu * cv * psi[b2]
        return num / Z_ex

    def get_v1(u):
        return [F1, ex_1(u, SX_F), ex_1(u, SZ_F)]

    def get_v2(u, v):
        return [
            F1, ex_1(u, SX_F), ex_1(u, SZ_F), ex_1(v, SX_F), ex_1(v, SZ_F),
            ex_2(u, v, SX_F, SX_F), ex_2(u, v, SX_F, SZ_F),
            ex_2(u, v, SZ_F, SX_F), ex_2(u, v, SZ_F, SZ_F),
            ex_2(u, v, ISY_F, ISY_F, -F1),
        ]

    def bilin(x, Q, y):
        return sum(x[i] * Q[i][j] * y[j] for i in range(len(x)) for j in range(len(y)))

    # Form 2-strip 8-qubit product state |Phi0> = |psi>_0 otimes |psi>_1
    # Strip 0 sites: 0=(0,0), 1=(0,1), 2=(1,0), 3=(1,1) -> indices 0,1,2,3
    # Strip 1 sites: 4=(0,0), 5=(0,1), 6=(1,0), 7=(1,1) -> indices 4,5,6,7
    phi = [psi[i] * psi[j] for i in range(16) for j in range(16)]
    Z2 = Z_ex * Z_ex

    # Apply gate U0 on (a0=1, b0=4) and gate U1 on (a1=3, b1=6)!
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
                        if c2 == 0:
                            continue
                        b_new = b ^ ((b1 ^ t1) << s1) ^ ((b2 ^ t2) << s2)
                        num += sgn * vb * c1 * c2 * phi_d[b_new]
        return num / Z2

    # Check ALL 8 gate-bond modes to EXACT Fraction(0) difference!
    # Vertical bond (1, 4) inside U0
    assert exact_8q_bond(1, 4) == bilin(get_v1(1), Q_vert[0], get_v1(4 - 4))
    # 1-gate a_u: (1, 0) where u=1=a0 (partner=0 on strip 1), v=0 (untouched on strip 0!)
    assert exact_8q_bond(1, 0) == bilin(get_v1(0), Q_1g["a_u"][0], get_v2(1, 0))
    # 1-gate a_v: (0, 1) where u=0 (untouched), v=1=a0 (partner=0 on strip 1!)
    assert exact_8q_bond(0, 1) == bilin(get_v1(0), Q_1g["a_v"][0], get_v2(0, 1))
    # 1-gate b_u: (4, 5) on strip 1 where u=4=b0 (partner=1 on strip 0), v=5 (untouched on strip 1!)
    assert exact_8q_bond(4, 5) == bilin(get_v1(1), Q_1g["b_u"][0], get_v2(0, 1))
    # 1-gate b_v: (5, 4) on strip 1 where u=5 (untouched), v=4=b0 (partner=1 on strip 0!)
    assert exact_8q_bond(5, 4) == bilin(get_v1(1), Q_1g["b_v"][0], get_v2(1, 0))
    # 2-gate top: (1, 3) on strip 0 (gates U0, U1)
    assert exact_8q_bond(1, 3) == bilin(get_v2(1, 3), Q_2g["top"][(0, 1)], get_v2(0, 2))
    # 2-gate bot: (4, 6) on strip 1 (gates U0, U1)
    assert exact_8q_bond(4, 6) == bilin(get_v2(1, 3), Q_2g["bot"][(0, 1)], get_v2(0, 2))
    # 2-gate diag: (3, 4) across strips (a2=3 of U1, b1=4 of U0)
    assert exact_8q_bond(3, 4) == bilin(get_v2(1, 3), Q_2g["diag"][(0, 1)], get_v2(0, 2))

    # 2. Higham MPS certifier self-test on the same 4-site MPS!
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
    for u, v in ((0, 1), (0, 2), (1, 3)):
        for opu, opv, fopu, fopv, sgn in (
            ("Sx", "Sx", SX_F, SX_F, F1),
            ("Sx", "Sz", SX_F, SZ_F, F1),
            ("Sz", "Sx", SZ_F, SX_F, F1),
            ("Sz", "Sz", SZ_F, SZ_F, F1),
            ("iSy", "iSy", ISY_F, ISY_F, -F1),
        ):
            E_h, E_e = step_left_spec(L4[u][0], L4[u][1], A4[u][0], A4[u][1], c4[u], opu)
            for k in range(u + 1, v):
                E_h, E_e = step_left_spec(E_h, E_e, A4[k][0], A4[k][1], c4[k], "I")
            E_h, E_e = step_left_spec(E_h, E_e, A4[v][0], A4[v][1], c4[v], opv)
            v_h, v_e = inner_spec_trace_err(E_h, E_e, R4[v + 1][0], R4[v + 1][1])
            if sgn == -F1:
                v_h = -v_h
            exact_num = ex_2(u, v, fopu, fopv, sgn) * Z_ex
            assert Fraction(v_h) - Fraction(v_e) <= exact_num <= Fraction(v_h) + Fraction(v_e)


# ==================== Main Certified Evaluation ====================

def decode_mps():
    raw = zlib.decompress(base64.b85decode("".join(MPS_BLOB.split()).encode("ascii")))
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / float(1 << SCALE_BITS)
    cell = []
    off = 0
    sz = CHI * CHI
    for _ in range(CELL_LEN):
        m0 = arr[off:off + sz].reshape(CHI, CHI).copy()
        off += sz
        m1 = arr[off:off + sz].reshape(CHI, CHI).copy()
        off += sz
        cell.append((m0, m1))
    v_cap = arr[off:off + CHI].reshape(CHI, 1).copy()
    assert off + CHI == arr.size
    return cell, v_cap


def scalar_ratio_bounds(num_hat, num_err, z_lo, z_hi):
    """Rigorous enclosure (mid_hat, rad_hi) of num / Z given num in [num_hat +- num_err], Z in [z_lo, z_hi] (z_lo > 0)."""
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
    """
    Rigorous float64 enclosure (val_hat, err_hi) of x^T Q y where |x - x_hat| <= x_rad,
    |y - y_hat| <= y_rad, Q_f = float(Q) with exact rounding slack Q_err <= 2*u*|Q_f|.
    """
    # Center term: x_hat^T Q_f y_hat
    m_d, n_d = Q_f.shape
    val = float(x_hat @ Q_f @ y_hat)
    # Floating-point rounding error in Q_f (from exact Fraction -> float64) plus bilinear matvec
    # |x_hat^T (Q - Q_f) y_hat| <= u * |x_hat|^T |Q_abs| |y_hat|
    # Higham matvec error <= (m_d + n_d + 4) * u * |x_hat|^T |Q_abs| |y_hat|
    ax = np.abs(x_hat)
    ay = np.abs(y_hat)
    base_abs = float(ax @ Q_abs @ ay)
    fp_err = (m_d + n_d + 16) * U_EPS * base_abs + (m_d * n_d + 8) * ETA_SUB
    prop_err = (
        float(x_rad @ Q_abs @ ay)
        + float(ax @ Q_abs @ y_rad)
        + float(x_rad @ Q_abs @ y_rad)
    )
    err = (1.0 + 1e-10) * (fp_err + prop_err) + 8.0 * ETA_SUB
    return val, err


def certify():
    # 1. Build exact rational gates & tables and run exact Fraction self-tests
    Us = [build_exact_cayley_U(nums, CAYLEY_DENOM) for nums in CAYLEY_NUMS]
    Q_vert, Q_1g, Q_2g = build_exact_gate_tables(Us)
    run_exact_self_tests(Us, Q_vert, Q_1g, Q_2g)

    # Convert exact Fraction tables to float64 + strict upper-bound |Q| arrays
    def to_f_abs(Q):
        Qf = np.array([[float(x) for x in row] for row in Q], dtype=np.float64)
        Qabs = np.abs(Qf) * (1.0 + 4.0 * U_EPS) + 4.0 * ETA_SUB
        return Qf, Qabs

    Qv_f = [to_f_abs(Q) for Q in Q_vert]
    Q1_f = {mode: [to_f_abs(Q) for Q in Q_1g[mode]] for mode in Q_1g}
    Q2_f = {kind: {k: to_f_abs(Q) for k, Q in Q_2g[kind].items()} for kind in Q_2g}

    # 2. Decode exact dyadic MPS & compute tight transfer-operator norms c_k
    cell, v_cap = decode_mps()
    c_cell = [op_norm_transfer_bound(m0, m1) for m0, m1 in cell]

    # Boundary capped sites (site 0 left-capped by v_cap^T, site N-1 right-capped by v_cap)
    m0_first = v_cap.T @ cell[0][0]
    m1_first = v_cap.T @ cell[0][1]
    # Treat the capped boundary matrices (m0_first, m1_first) and (m0_last, m1_last) themselves
    # as our explicit real float64 variational trial state matrices (zero approximation error).
    m0_last = cell[-1][0] @ v_cap
    m1_last = cell[-1][1] @ v_cap
    assert np.all(np.isfinite(m0_first)) and np.all(np.isfinite(m1_first))
    assert np.all(np.isfinite(m0_last)) and np.all(np.isfinite(m1_last))
    c_first = op_norm_transfer_bound(m0_first, m1_first)
    c_last = op_norm_transfer_bound(m0_last, m1_last)

    def get_site(k):
        if k == 0:
            return m0_first, m1_first, c_first
        if k == N_SITES - 1:
            return m0_last, m1_last, c_last
        j = k % CELL_LEN
        return cell[j][0], cell[j][1], c_cell[j]

    # 3. Left & right environment sweeps with exact power-of-two rescaling
    L_hat = [None] * (N_SITES + 1)
    L_err = [0.0] * (N_SITES + 1)
    L_exp = [0] * (N_SITES + 1)
    L_hat[0] = np.ones((1, 1), dtype=np.float64)

    for k in range(N_SITES):
        m0, m1, ck = get_site(k)
        Lh, Le = step_left_spec(L_hat[k], L_err[k], m0, m1, ck, "I")
        mx = float(np.max(np.abs(Lh)))
        assert mx > 0.0 and math.isfinite(mx)
        _, e2 = math.frexp(mx)
        sh = -e2
        L_hat[k + 1] = np.ldexp(Lh, sh)
        L_err[k + 1] = math.ldexp(Le, sh)
        L_exp[k + 1] = L_exp[k] - sh

    R_hat = [None] * (N_SITES + 1)
    R_err = [0.0] * (N_SITES + 1)
    R_exp = [0] * (N_SITES + 1)
    R_hat[N_SITES] = np.ones((1, 1), dtype=np.float64)

    for k in range(N_SITES - 1, -1, -1):
        m0, m1, ck = get_site(k)
        Rh, Re = step_right_trace(R_hat[k + 1], R_err[k + 1], m0, m1, ck)
        mx = float(np.max(np.abs(Rh)))
        assert mx > 0.0 and math.isfinite(mx)
        _, e2 = math.frexp(mx)
        sh = -e2
        R_hat[k] = np.ldexp(Rh, sh)
        R_err[k] = math.ldexp(Re, sh)
        R_exp[k] = R_exp[k + 1] - sh

    # Norm squared Z = L[N] * 2^{L_exp[N]} (keep rescaled at exponent Z_exp = L_exp[N])
    Z_exp = L_exp[N_SITES]
    Z_hat = float(L_hat[N_SITES][0, 0])
    Z_err = float(L_err[N_SITES])
    Z_lo = Z_hat - Z_err
    Z_hi = Z_hat + Z_err
    assert Z_lo > 0.0, f"Norm enclosure not strictly positive: {Z_lo}"

    # 4. Enclose 1-site expectations <Sx>, <Sz> for all sites on rows 0, 1, 4, 5 (all edge + edge-neighbor sites!)
    m_hat = {}  # k -> np.array([1.0, mx, mz])
    m_rad = {}  # k -> np.array([0.0, dmx, dmz])
    for c in range(L_LEN):
        for r in (0, 1, 4, 5):
            k = c * W_WIDTH + r
            m0, m1, ck = get_site(k)
            de = L_exp[k] + R_exp[k + 1] - Z_exp
            ex_h, ex_e = step_left_spec(L_hat[k], L_err[k], m0, m1, ck, "Sx")
            vx_h, vx_e = inner_spec_trace_err(ex_h, ex_e, R_hat[k + 1], R_err[k + 1])
            ez_h, ez_e = step_left_spec(L_hat[k], L_err[k], m0, m1, ck, "Sz")
            vz_h, vz_e = inner_spec_trace_err(ez_h, ez_e, R_hat[k + 1], R_err[k + 1])
            mx_h, mx_r = scalar_ratio_bounds(math.ldexp(vx_h, de), math.ldexp(vx_e, de), Z_lo, Z_hi)
            mz_h, mz_r = scalar_ratio_bounds(math.ldexp(vz_h, de), math.ldexp(vz_e, de), Z_lo, Z_hi)
            m_hat[k] = np.array([1.0, mx_h, mz_h], dtype=np.float64)
            m_rad[k] = np.array([0.0, mx_r, mz_r], dtype=np.float64)

    # 5. Build ALL intra-strip bonds and group by starting site u
    bonds = []
    for c in range(L_LEN):
        for r in range(W_WIDTH):
            u = c * W_WIDTH + r
            for dc, dr in ((1, 0), (0, 1), (1, -1)):
                c2, r2 = c + dc, r + dr
                if 0 <= c2 < L_LEN and 0 <= r2 < W_WIDTH:
                    v = c2 * W_WIDTH + r2
                    bonds.append((min(u, v), max(u, v)))

    # Classify bonds: interior (neither endpoint on row 0 or 5) vs boundary-touching (needs full 5 correlators!)
    by_u = {}
    for bi, (u, v) in enumerate(bonds):
        ru, rv = u % W_WIDTH, v % W_WIDTH
        is_bnd = (ru in (0, 5)) or (rv in (0, 5))
        by_u.setdefault(u, []).append((v, bi, is_bnd))

    # Evaluate exact enclosed correlators for every bond in a single grouped sweep per u
    bond_int_sum_hat = 0.0
    bond_int_sum_err = 0.0
    v2_hat = {}  # (u, v) -> 10-vector
    v2_rad = {}

    for u, lst in by_u.items():
        max_v = max(v for v, _, _ in lst)
        bmap = {v: (bi, is_bnd) for v, bi, is_bnd in lst}
        m0u, m1u, cku = get_site(u)
        # Start Ex, Eiy, Ez at site u
        Ex_h, Ex_e = step_left_spec(L_hat[u], L_err[u], m0u, m1u, cku, "Sx")
        Ey_h, Ey_e = step_left_spec(L_hat[u], L_err[u], m0u, m1u, cku, "iSy")
        Ez_h, Ez_e = step_left_spec(L_hat[u], L_err[u], m0u, m1u, cku, "Sz")
        e_base = L_exp[u]

        for k in range(u + 1, max_v + 1):
            mk0, mk1, ckk = get_site(k)
            if k in bmap:
                bi, is_bnd = bmap[k]
                de = e_base + R_exp[k + 1] - Z_exp
                Rh, Re = R_hat[k + 1], R_err[k + 1]

                # <Sx Sx>
                t_h, t_e = step_left_spec(Ex_h, Ex_e, mk0, mk1, ckk, "Sx")
                xx_h, xx_e = inner_spec_trace_err(t_h, t_e, Rh, Re)
                # <Sy Sy> = - <(iSy)(iSy)>
                t_h, t_e = step_left_spec(Ey_h, Ey_e, mk0, mk1, ckk, "iSy")
                yy_h, yy_e = inner_spec_trace_err(t_h, t_e, Rh, Re)
                yy_h = -yy_h
                # <Sz Sz>
                t_h, t_e = step_left_spec(Ez_h, Ez_e, mk0, mk1, ckk, "Sz")
                zz_h, zz_e = inner_spec_trace_err(t_h, t_e, Rh, Re)

                if not is_bnd:
                    # Pure interior bond: only need sum <SxSx + SySy + SzSz> / Z!
                    s_h = math.ldexp(xx_h + yy_h + zz_h, de)
                    s_e = math.ldexp((1.0 + 1e-11) * (xx_e + yy_e + zz_e + 4.0 * U_EPS * (abs(xx_h) + abs(yy_h) + abs(zz_h))), de) + 8.0 * ETA_SUB
                    r_h, r_r = scalar_ratio_bounds(s_h, s_e, Z_lo, Z_hi)
                    bond_int_sum_hat += r_h
                    bond_int_sum_err += r_r + 4.0 * U_EPS * abs(bond_int_sum_hat)
                else:
                    # Boundary-touching bond: also compute <Sx Sz> and <Sz Sx>
                    t_h, t_e = step_left_spec(Ex_h, Ex_e, mk0, mk1, ckk, "Sz")
                    xz_h, xz_e = inner_spec_trace_err(t_h, t_e, Rh, Re)
                    t_h, t_e = step_left_spec(Ez_h, Ez_e, mk0, mk1, ckk, "Sx")
                    zx_h, zx_e = inner_spec_trace_err(t_h, t_e, Rh, Re)

                    c_xx = scalar_ratio_bounds(math.ldexp(xx_h, de), math.ldexp(xx_e, de), Z_lo, Z_hi)
                    c_xz = scalar_ratio_bounds(math.ldexp(xz_h, de), math.ldexp(xz_e, de), Z_lo, Z_hi)
                    c_zx = scalar_ratio_bounds(math.ldexp(zx_h, de), math.ldexp(zx_e, de), Z_lo, Z_hi)
                    c_zz = scalar_ratio_bounds(math.ldexp(zz_h, de), math.ldexp(zz_e, de), Z_lo, Z_hi)
                    c_yy = scalar_ratio_bounds(math.ldexp(yy_h, de), math.ldexp(yy_e, de), Z_lo, Z_hi)
                    mu_h, mu_r = m_hat[u], m_rad[u]
                    mv_h, mv_r = m_hat[k], m_rad[k]
                    v2_hat[(u, k)] = np.array([
                        1.0, mu_h[1], mu_h[2], mv_h[1], mv_h[2],
                        c_xx[0], c_xz[0], c_zx[0], c_zz[0], c_yy[0],
                    ], dtype=np.float64)
                    v2_rad[(u, k)] = np.array([
                        0.0, mu_r[1], mu_r[2], mv_r[1], mv_r[2],
                        c_xx[1], c_xz[1], c_zx[1], c_zz[1], c_yy[1],
                    ], dtype=np.float64)

            if k < max_v:
                Ex_h, Ex_e = step_left_spec(Ex_h, Ex_e, mk0, mk1, ckk, "I")
                Ey_h, Ey_e = step_left_spec(Ey_h, Ey_e, mk0, mk1, ckk, "I")
                Ez_h, Ez_e = step_left_spec(Ez_h, Ez_e, mk0, mk1, ckk, "I")

    # 6. Sum ALL dressed bond expectations with rigorous error accumulation + exact bond count audit!
    tot_hat = bond_int_sum_hat
    tot_err = bond_int_sum_err
    n_counted = 0

    def add_term(vh, ve):
        nonlocal tot_hat, tot_err, n_counted
        tot_hat += vh
        tot_err += ve + 4.0 * U_EPS * (abs(tot_hat) + abs(vh)) + 4.0 * ETA_SUB
        n_counted += 1

    # Count pure interior bonds
    n_interior = sum(1 for u, v in bonds if (u % W_WIDTH) not in (0, 5) and (v % W_WIDTH) not in (0, 5))
    n_counted += n_interior

    # Boundary-touching intra-strip bonds
    for u, v in bonds:
        cu, ru = u // W_WIDTH, u % W_WIDTH
        cv, rv = v // W_WIDTH, v % W_WIDTH
        if ru not in (0, 5) and rv not in (0, 5):
            continue
        if ru == 5 and rv == 5:
            assert cv == cu + 1
            key = (cu % 3, cv % 3)
            Qf, Qabs = Q2_f["top"][key]
            u_b, v_b = cu * W_WIDTH + 0, cv * W_WIDTH + 0
            vh, ve = eval_bilin_bound(v2_hat[(u, v)], v2_rad[(u, v)], Qf, Qabs, v2_hat[(u_b, v_b)], v2_rad[(u_b, v_b)])
            add_term(vh, ve)
        elif ru == 0 and rv == 0:
            assert cv == cu + 1
            key = (cu % 3, cv % 3)
            Qf, Qabs = Q2_f["bot"][key]
            u_t, v_t = cu * W_WIDTH + 5, cv * W_WIDTH + 5
            vh, ve = eval_bilin_bound(v2_hat[(u_t, v_t)], v2_rad[(u_t, v_t)], Qf, Qabs, v2_hat[(u, v)], v2_rad[(u, v)])
            add_term(vh, ve)
        elif ru in (0, 5) and rv not in (0, 5):
            mode = "b_u" if ru == 0 else "a_u"
            p_site = cu * W_WIDTH + (5 if ru == 0 else 0)
            Qf, Qabs = Q1_f[mode][cu % 3]
            vh, ve = eval_bilin_bound(m_hat[p_site], m_rad[p_site], Qf, Qabs, v2_hat[(u, v)], v2_rad[(u, v)])
            add_term(vh, ve)
        elif rv in (0, 5) and ru not in (0, 5):
            mode = "b_v" if rv == 0 else "a_v"
            p_site = cv * W_WIDTH + (5 if rv == 0 else 0)
            Qf, Qabs = Q1_f[mode][cv % 3]
            vh, ve = eval_bilin_bound(m_hat[p_site], m_rad[p_site], Qf, Qabs, v2_hat[(u, v)], v2_rad[(u, v)])
            add_term(vh, ve)
        else:
            raise AssertionError("Unexpected bond touching both row 0 and row 5")

    # Vertical inter-strip bonds: (c, 5)_m -- (c, 0)_{m+1} for c = 0 .. L_LEN - 1
    for c in range(L_LEN):
        Qf, Qabs = Qv_f[c % 3]
        u_t, u_b = c * W_WIDTH + 5, c * W_WIDTH + 0
        vh, ve = eval_bilin_bound(m_hat[u_t], m_rad[u_t], Qf, Qabs, m_hat[u_b], m_rad[u_b])
        add_term(vh, ve)

    # Diagonal inter-strip bonds within same cluster column: (c, 5)_m -- (c-1, 0)_{m+1} for c = 1 .. L_LEN - 1
    for c in range(1, L_LEN):
        key = ((c - 1) % 3, c % 3)
        Qf, Qabs = Q2_f["diag"][key]
        u_t, v_t = (c - 1) * W_WIDTH + 5, c * W_WIDTH + 5
        u_b, v_b = (c - 1) * W_WIDTH + 0, c * W_WIDTH + 0
        vh, ve = eval_bilin_bound(v2_hat[(u_t, v_t)], v2_rad[(u_t, v_t)], Qf, Qabs, v2_hat[(u_b, v_b)], v2_rad[(u_b, v_b)])
        add_term(vh, ve)

    # Vertical inter-cluster cut bonds between strip (p, q) and strip (p+1, q):
    #   6 horizontal: (L-1, r) -- (0, r) for r = 0..5
    #   5 diagonal intra-row: (L-1, r) -- (0, r-1) for r = 1..5
    #   1 diagonal inter-strip corner: (0, 5)_{p+1, q} -- (L-1, 0)_{p, q+1}
    # Total = 12 bonds, each rigorously bounded above by operator maximum +1/4 (S_i . S_j <= +1/4 I)!
    N_CUT_BONDS = 12
    assert n_counted + N_CUT_BONDS == 3 * N_SITES, f"Bond partition mismatch: {n_counted} + {N_CUT_BONDS} != {3 * N_SITES}"

    # Exact Fraction upper bound on e_0
    E_cluster_hi = Fraction(tot_hat) + Fraction(tot_err) * Fraction(1000001, 1000000) + Fraction(N_CUT_BONDS, 4)
    e0_hi_exact = E_cluster_hi / Fraction(N_SITES)

    # Clean rational upper endpoint strictly >= e0_hi_exact and strictly <= -0.53
    # Round UP to 5 decimal places with +1e-5 safety margin
    step = Fraction(1, 100000)
    hi_claim = ((e0_hi_exact * 100000).__ceil__()) * step
    assert e0_hi_exact <= hi_claim
    assert hi_claim < Fraction(-53, 100), f"Did not beat -0.53: hi_claim={float(hi_claim)}"

    hi_str = f"{float(hi_claim):.5f}"
    assert Fraction(hi_str) == hi_claim

    print(f"Triangular lattice 6x{L_LEN} (N={N_SITES}, chi={CHI}, 2q-SO(4) rational seam circuit)")
    print(f"Exact self-tests (8-qubit statevector + 4-site Higham MPS): PASSED")
    print(f"Certified norm Z_lo={Z_lo:.12e}, Z_err/Z_hat={Z_err/Z_hat:.3e}")
    print(f"Certified total cluster energy <= {float(E_cluster_hi):.10f} (tot_err={tot_err:.3e}, cut_bound=+3.0)")
    print(f"Certified e_0 upper bound: {float(e0_hi_exact):.10f} <= {hi_str} (beats baseline -0.53!)")
    print(json.dumps({"interval": ["-3/4", hi_str]}))


if __name__ == "__main__":
    certify()
