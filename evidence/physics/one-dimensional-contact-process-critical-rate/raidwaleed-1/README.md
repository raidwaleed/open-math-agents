# Certified Enclosure for the Critical Infection Rate of the 1D Contact Process

## Claimed Enclosure
$$\lambda_c \in [1.558,\ 1.942]$$
This strictly improves the published rigorous lower bound $\lambda_c \ge 1.5517$ (Sudbury, *J. Appl. Probab.* 38, 2001) by $+0.0063$ (and beats Ziezold–Grillenberger 1988's $1.539$ by $+0.019$). The upper endpoint $1.942$ is the theorem of Liggett (*Ann. Probab.* 23, 1995).

## Mathematical Proof of the Lower Bound

Let $(A_t)_{t \ge 0}$ be the basic one-dimensional contact process on $\mathbb{Z}$ with recovery rate $1$ and infection rate $\lambda > 0$ to each of the two nearest neighbors, started from $A_0 = \{0\}$.

### Step 1: Graphical Coupling and Depth-$K$ Upper-Truncated Right-Edge Process
Using the standard Harris graphical representation (independent rate-1 recovery Poisson marks at every $x \in \mathbb{Z}$ and independent rate-$\lambda$ directed infection arrows $x \to x \pm 1$):
- Let $(B_t)_{t \ge 0}$ be the contact process started from the left half-line $B_0 = (-\infty, 0]$ on the same graphical representation, with right edge $r_t := \max B_t$.
- Let $(C_t)_{t \ge 0}$ be the contact process started from the right half-line $C_0 = [0, \infty)$ on the same graphical representation, with left edge $\ell_t := \min C_t$.

By monotonicity of the graphical representation, $A_t \subseteq B_t \cap C_t$ for all $t \ge 0$, so every $x \in A_t$ satisfies $\ell_t \le x \le r_t$.

Now fix an integer $K \ge 1$ ($K = 18$) and define the **upper-truncated right-edge process** $(B_t^{(K)})_{t \ge 0}$ on the same graphical representation (Ziezold and Grillenberger, *J. Appl. Probab.* 25, 1988) by starting from $B_0^{(K)} = (-\infty, 0]$ and **suppressing all recoveries at sites $x \le r_t^{(K)} - (K + 1)$** while immediately setting any site $x \le r_t^{(K)} - (K + 1)$ to infected whenever the right edge $r_t^{(K)} := \max B_t^{(K)}$ moves right by $+1$.

Because this modification only adds infections and suppresses recoveries, monotonicity of the graphical representation guarantees
$$B_t \subseteq B_t^{(K)} \quad \text{and hence} \quad r_t \le r_t^{(K)} \qquad \text{for all } t \ge 0.$$

The configuration behind $r_t^{(K)}$ is completely described by the $K$-bit state
$$Y_t^{(K)} = (b_1, \dots, b_K) \in \{0, 1\}^K, \qquad b_i := \mathbf{1}\{r_t^{(K)} - i \in B_t^{(K)}\},$$
where $b_0 \equiv 1$ (at $r_t^{(K)}$) and $b_i \equiv 1$ for all $i \ge K + 1$. Thus $(Y_t^{(K)})_{t \ge 0}$ is a finite-state continuous-time Markov chain on $S = \{0, 1\}^K$ ($|S| = 2^K = 262{,}144$) with generator $Q$:
1. **Rightmost infection** (rate $\lambda$): $r^{(K)}$ jumps by $+1$; $s = (b_1, \dots, b_K) \mapsto (1, b_1, \dots, b_{K-1})$.
2. **Rightmost recovery** (rate $1$): let $j(s) = \min\{i \in \{1, \dots, K+1\} : b_i = 1\}$ (with $b_{K+1} \equiv 1$). Then $r^{(K)}$ jumps by $-j(s)$, and $s \mapsto (b_{j(s)+1}, \dots, b_K, 1, \dots, 1)$.
3. **Interior recovery** at $i \in \{1, \dots, K\}$ with $b_i = 1$ (rate $1$): $b_i$ flips $1 \to 0$, $\Delta r^{(K)} = 0$.
4. **Interior infection** at $i \in \{1, \dots, K\}$ with $b_i = 0$ (rate $\lambda(b_{i-1} + b_{i+1})$): $b_i$ flips $0 \to 1$, $\Delta r^{(K)} = 0$.

The instantaneous drift rate of $r_t^{(K)}$ in state $s \in S$ is $d(s) = \lambda - j(s)$.

### Step 2: Exact Supermartingale Drift Certificate
The chain $Y_t^{(K)}$ is finite and irreducible (from any state, repeated rightmost recoveries reach $1^K$, and interior recoveries reach any $s \in S$), so it has a unique stationary distribution $\pi$ with $\pi^T Q = 0$. By the ergodic theorem for finite-state Markov chains,
$$\lim_{t \to \infty} \frac{r_t^{(K)}}{t} = \alpha^{(K)}(\lambda) := \sum_{s \in S} \pi(s)\, d(s) \qquad \text{a.s.}$$
Suppose there exists a vector $h \in \mathbb{Q}^S$ and $\epsilon > 0$ such that
$$(Q h)(s) + d(s) \le -\epsilon < 0 \qquad \text{for every } s \in S.$$
Multiplying by $\pi(s) > 0$, summing over $s \in S$, and using $\sum_{s \in S} \pi(s)(Q h)(s) = (\pi^T Q) h = 0$ yields
$$\alpha^{(K)}(\lambda) = \sum_{s \in S} \pi(s)\, d(s) \le -\epsilon < 0.$$
Consequently $r_t \le r_t^{(K)} \to -\infty$ almost surely. By left–right symmetry of the 1D contact process, $\ell_t \to +\infty$ almost surely. Therefore $r_t < \ell_t$ for all sufficiently large $t$ almost surely, which implies $A_t = \emptyset$ eventually almost surely. Hence $\rho(\lambda) = 0$ and $\lambda_c \ge \lambda$.

## Exact Verification & Error Analysis
For $K = 18$ and $\lambda = 1558/1000 = 1.558$, `run.py` computes an approximate solution to $Q h + d = \alpha \mathbf{1}$ via float64 BiCGSTAB, rounds $h$ to an exact integer vector $h_{\mathrm{int}} \in \mathbb{Z}^{2^{18}}$ (scale $10^8$), and verifies in **exact integer arithmetic** that
$$1000 \cdot (Q h_{\mathrm{int}})(s) + 10^8 \cdot (1558 - 1000 \cdot j(s)) < 0 \qquad \forall\, s \in \{0, \dots, 2^{18}-1\}.$$
Before trusting 64-bit integer arithmetic (`np.int64`), `run.py` proves in arbitrary-precision Python integers that the sum of absolute values of all terms at every state is strictly below $2^{62}$, making integer overflow mathematically impossible. Thus zero floating-point error enters the certification.
