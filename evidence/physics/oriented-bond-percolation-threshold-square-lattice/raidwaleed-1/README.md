# Certified Enclosure for the Critical Probability of 2D Oriented Bond Percolation

## Claimed Enclosure
$$p_c \in \left[0.6375,\ \frac{2}{3}\right]$$
This strictly improves the best known rigorous lower bound $p_c \ge 0.636893$ (Couronné, arXiv:2308.11259, 2023) by $+0.000607$ (and beats Belitsky–Ritchie 2006's $0.63328$ by $+0.00422$). The upper endpoint $2/3$ is the theorem of Liggett (*Ann. Appl. Probab.* 5, 1995).

## Mathematical Proof of the Lower Bound

Work in the rotated $(1+1)$-dimensional diagonal square lattice with vertices $\{(x, t) \in \mathbb{Z} \times \mathbb{Z}_{\ge 0} : x + t \text{ even}\}$ and directed edges $(x, t) \to (x \pm 1, t + 1)$, each open independently with probability $p \in (0, 1)$. Let $A_t \subset \mathbb{Z}$ be the set of wet sites at time $t$ reachable by open directed paths from $A_0 = \{0\}$.

### Step 1: Graphical Coupling and True-Wall Depth-$K$ Upper-Truncated Right-Edge Process
On the same probability space of i.i.d. Bernoulli($p$) directed edges:
- Let $B_t$ be the set of wet sites at time $t$ reachable from the left half-line $B_0 = \{0, -2, -4, \dots\}$, with right edge $r_t := \max B_t$.
- Let $C_t$ be the set of wet sites at time $t$ reachable from the right half-line $C_0 = \{0, 2, 4, \dots\}$, with left edge $\ell_t := \min C_t$.

By monotonicity of directed percolation, $A_t \subseteq B_t \cap C_t$ for all $t \ge 0$, so every $x \in A_t$ satisfies $\ell_t \le x \le r_t$.

Now fix $K = 16$ and define the **True-Wall depth-$K$ upper-truncated process** $(B_t^{(K)})_{t \ge 0}$ coupled on the same i.i.d. bond realization:
- Start from $B_0^{(K)} = \{0, -2, -4, \dots\}$ (with $r_0^{(K)} = 0$).
- Given $B_t^{(K)}$ with right edge $r_t^{(K)} = \max B_t^{(K)}$ and all sites $\le r_t^{(K)} - 2(K + 1)$ wet, advance **one exact step** of oriented bond percolation using the fresh level-$t$ directed edges to obtain the exact successor set $\widetilde{B}_{t+1} \subset \mathbb{Z}$, with right edge $r_{t+1}^{(K)} := \max \widetilde{B}_{t+1}$.
- Then form $B_{t+1}^{(K)}$ from $\widetilde{B}_{t+1}$ by forcibly declaring all parity-matched sites $x \le r_{t+1}^{(K)} - 2(K + 1)$ to be wet.

Because every step only adds wet sites after applying the exact percolation transition, induction on $t$ yields
$$B_t \subseteq B_t^{(K)} \quad \text{and hence} \quad r_t \le r_t^{(K)} \qquad \text{for all } t \ge 0.$$

Let $Y_t^{(K)} = (b_1, \dots, b_K) \in \{0, 1\}^K$ record the $K$ sites immediately behind $r_t^{(K)}$:
$$b_i := \mathbf{1}\{r_t^{(K)} - 2i \in B_t^{(K)}\} \quad (1 \le i \le K), \qquad b_0 \equiv 1, \quad b_j \equiv 1 \text{ for all } j \ge K + 1.$$
Because the directed edges from time $t$ to $t+1$ are fresh and independent, the indicators $c_j := \mathbf{1}\{r_t^{(K)} + 1 - 2j \in \widetilde{B}_{t+1}\}$ ($j \ge 0$) are **conditionally independent** given $Y_t^{(K)} = s$:
- $c_0 \sim \mathrm{Bernoulli}(p)$ (single parent $b_0 = 1$).
- For $1 \le j \le K$, $c_j \sim \mathrm{Bernoulli}(q(b_{j-1} + b_j))$ where $q(0) = 0$, $q(1) = p$, $q(2) = p_2 := 2p - p^2$.
- For $j = K + 1$, $c_{K+1} \sim \mathrm{Bernoulli}(q(b_K + 1))$ (since $b_{K+1} = 1$).
- For **all** $j \ge K + 2$, both parents $b_{j-1} = b_j = 1$ are wet, so $(c_j)_{j \ge K+2}$ are **i.i.d. $\mathrm{Bernoulli}(p_2)$**, completely independent of $(c_0, \dots, c_{K+1})$ and the past.

Let $j^* := \min\{j \ge 0 : c_j = 1\}$. Then:
- The right edge jumps by $\Delta r_{t+1} := r_{t+1}^{(K)} - r_t^{(K)} = 1 - 2 j^*$.
- The next state is $Y_{t+1}^{(K)} = (c_{j^*+1}, \dots, c_{j^*+K}) \in \{0, 1\}^K$.
  - **Case A** ($c_0, \dots, c_{K+1}$ not all zero): $j^* \in \{0, \dots, K+1\}$. If $j^* = 0$, $Y_{t+1}^{(K)} = (c_1, \dots, c_K)$ deterministically. If $j^* \ge 1$, the lowest $K + 1 - j^*$ bits of $Y_{t+1}^{(K)}$ are $(c_{j^*+1}, \dots, c_{K+1})$, and the remaining $j^* - 1$ bits are i.i.d. $\mathrm{Bernoulli}(p_2)$.
  - **Case B** ($c_0 = \dots = c_{K+1} = 0$): $j^* - (K + 2) \sim \mathrm{Geometric}(p_2)$ on $\{0, 1, 2, \dots\}$ with mean $(1 - p_2)/p_2$, so $\mathbb{E}[\Delta r_{t+1} \mid \text{Case B}] = -(2K + 3) - 2(1 - p_2)/p_2$, and all $K$ bits of $Y_{t+1}^{(K)}$ are i.i.d. $\mathrm{Bernoulli}(p_2)$.

Thus $(Y_t^{(K)})_{t \ge 0}$ is a finite, irreducible, aperiodic Markov chain on $S = \{0, 1\}^K$ ($|S| = 2^{16} = 65{,}536$) with transition matrix $P$ and expected one-step drift vector $d(s) = \mathbb{E}[\Delta r_{t+1} \mid Y_t^{(K)} = s]$.

### Step 2: Exact Supermartingale Drift Certificate
Let $\pi$ be the unique stationary distribution of $P$ ($\pi^T P = \pi^T$). By the ergodic theorem for finite-state Markov chains,
$$\lim_{t \to \infty} \frac{r_t^{(K)}}{t} = \alpha^{(K)}(p) := \sum_{s \in S} \pi(s)\, d(s) \qquad \text{a.s.}$$
If there exists $h \in \mathbb{Q}^S$ and $\epsilon > 0$ such that
$$(P h)(s) - h(s) + d(s) \le -\epsilon < 0 \qquad \text{for every } s \in S,$$
then multiplying by $\pi(s) > 0$, summing over $s \in S$, and using $\pi^T (P - I) h = 0$ gives $\alpha^{(K)}(p) \le -\epsilon < 0$. Hence $r_t \le r_t^{(K)} \to -\infty$ a.s., and by left–right symmetry $\ell_t \to +\infty$ a.s. Therefore $r_t < \ell_t$ eventually a.s., forcing $A_t = \emptyset$ eventually a.s. Thus $\theta(p) = 0$ and $p_c \ge p$.

## Exact Verification & Error Analysis
For $K = 16$ and $p = 51/80 = 0.6375$ ($p_2 = 5559/6400$), `run.py` factors the transition operator $P$ into $K + 2$ exact bit-by-bit conditional expectation steps of complexity $O(K \cdot 2^{K+2})$. After computing an approximate potential $h$ via float64 BiCGSTAB and rounding to exact integers $h_{\mathrm{int}} \in \mathbb{Z}^{65536}$ (scale $10^8$), `run.py` executes the entire backward operator $(P h_{\mathrm{int}} + d)$ in **100% exact unbounded Python arbitrary-precision integers** (`dtype=object` arrays, common denominator $10^8 \cdot 5559 \cdot 6400^{34}$) and verifies
$$(P h_{\mathrm{int}})(s) + d(s) - h_{\mathrm{int}}(s) < 0 \qquad \text{for every } s \in \{0, \dots, 65535\}.$$
Zero floating-point arithmetic is used in the certification step.
