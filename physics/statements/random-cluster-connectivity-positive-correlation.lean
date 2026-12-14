import Mathlib.Combinatorics.SimpleGraph.Basic
import Mathlib.Combinatorics.SimpleGraph.Connectivity.Connected
import Mathlib.Data.Finset.Powerset
import Mathlib.Data.Real.Basic
import Mathlib.SetTheory.Cardinal.Finite

open scoped BigOperators

namespace Phys.random_cluster_connectivity_positive_correlation

/-- The spanning subgraph `(V, A)` determined by a subset `A` of edges. -/
def spanningSubgraph {V : Type*} (A : Finset (Sym2 V)) : SimpleGraph V :=
  SimpleGraph.fromEdgeSet (A : Set (Sym2 V))

/-- The number of connected components `k(A)` of the spanning subgraph `(V, A)`,
including isolated vertices. -/
noncomputable def numComponents {V : Type*} (A : Finset (Sym2 V)) : ℕ :=
  Nat.card (spanningSubgraph A).ConnectedComponent

/-- The random-cluster weight `w(A) = q^{k(A)} ∏_{e ∈ A} z_e`. -/
noncomputable def rcWeight {V : Type*} (q : ℝ) (z : Sym2 V → ℝ) (A : Finset (Sym2 V)) : ℝ :=
  q ^ (numComponents A) * ∏ e ∈ A, z e

/-- Partition function `Z(B) = ∑_{A ∈ B} w(A)` restricted to an event `B ⊆ 2^E`. -/
noncomputable def partitionFun {V : Type*} [DecidableEq V] (q : ℝ) (z : Sym2 V → ℝ)
    (E : Finset (Sym2 V)) (P : Finset (Sym2 V) → Prop) : ℝ :=
  ∑ A ∈ E.powerset, by
    classical exact if P A then rcWeight q z A else 0

/-- Conjecture (Çiçeksiz and Ravichandran, arXiv:2610.00549, Conjecture 6.3):
For every finite simple undirected graph `G = (V, E)`, every `0 < q < 1`, every positive
real edge activity function `z`, and any four distinct vertices `a, b, c, d ∈ V`, the
connectivity events `B_{ab}` and `B_{cd}` are positively correlated:
`Z(B_{ab} ∩ B_{cd}) * Z ≥ Z(B_{ab}) * Z(B_{cd})`. -/
theorem statement :
    ∀ (V : Type) [Fintype V] [DecidableEq V]
      (G : SimpleGraph V) [DecidableRel G.Adj]
      (q : ℝ) (z : Sym2 V → ℝ) (a b c d : V),
      0 < q → q < 1 →
      (∀ e ∈ G.edgeFinset, 0 < z e) →
      a ≠ b → a ≠ c → a ≠ d → b ≠ c → b ≠ d → c ≠ d →
      partitionFun q z G.edgeFinset
          (fun A => (spanningSubgraph A).Reachable a b ∧ (spanningSubgraph A).Reachable c d) *
        partitionFun q z G.edgeFinset (fun _ => True) ≥
      partitionFun q z G.edgeFinset (fun A => (spanningSubgraph A).Reachable a b) *
        partitionFun q z G.edgeFinset (fun A => (spanningSubgraph A).Reachable c d) := by
  sorry

end Phys.random_cluster_connectivity_positive_correlation
