import Mathlib.Data.Complex.Basic
import Mathlib.Data.Fintype.Prod
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

open scoped BigOperators ComplexConjugate

namespace Phys.three_ququart_genuinely_unextendible_product_basis

/-- Standard Hermitian inner product `⟨u, v⟩ = ∑ i, conj (u i) * v i` on `ℂ⁴`. -/
def inner4 (u v : Fin 4 → ℂ) : ℂ :=
  ∑ i : Fin 4, conj (u i) * v i

/-- Standard Hermitian inner product on `ℂ⁴ ⊗ ℂ⁴`, indexed by `Fin 4 × Fin 4`. -/
def inner16 (w z : Fin 4 × Fin 4 → ℂ) : ℂ :=
  ∑ p : Fin 4 × Fin 4, conj (w p) * z p

/-- Tensor product of two vectors in `ℂ⁴` as a vector in `ℂ⁴ ⊗ ℂ⁴`. -/
def tensor2 (y z : Fin 4 → ℂ) : Fin 4 × Fin 4 → ℂ :=
  fun p => y p.1 * z p.2

/-- Unextendibility across a single bipartition `X | YZ`: for every nonzero `u ∈ ℂ⁴` and every
nonzero `w ∈ ℂ⁴ ⊗ ℂ⁴`, there exists an index `i : Fin 24` with `⟨u, x_i⟩ ⟨w, y_i ⊗ z_i⟩ ≠ 0`. -/
def UnextendibleAcrossCut (x y z : Fin 24 → Fin 4 → ℂ) : Prop :=
  ∀ (u : Fin 4 → ℂ) (w : Fin 4 × Fin 4 → ℂ),
    u ≠ 0 → w ≠ 0 →
    ∃ i : Fin 24, inner4 u (x i) * inner16 w (tensor2 (y i) (z i)) ≠ 0

/-- A family of 24 product vectors `a_i ⊗ b_i ⊗ c_i` in `(ℂ⁴)⊗³` is a genuinely unextendible
product basis (GUPB) if all 24 vectors are nonzero and pairwise orthogonal, and their common
orthogonal complement contains no nonzero vector that is product across any of the three
bipartitions `A|BC`, `B|CA`, or `C|AB`. -/
def IsGUPB24 (a b c : Fin 24 → Fin 4 → ℂ) : Prop :=
  (∀ i : Fin 24, a i ≠ 0 ∧ b i ≠ 0 ∧ c i ≠ 0) ∧
  (∀ i j : Fin 24, i ≠ j → inner4 (a i) (a j) * inner4 (b i) (b j) * inner4 (c i) (c j) = 0) ∧
  UnextendibleAcrossCut a b c ∧
  UnextendibleAcrossCut b c a ∧
  UnextendibleAcrossCut c a b

/-- Question (Demianowicz, QIP 25, 67, 2026):
Does `(ℂ⁴)⊗³` contain a genuinely unextendible product basis of size 24? -/
theorem statement :
    ∃ a b c : Fin 24 → Fin 4 → ℂ, IsGUPB24 a b c := by
  sorry

end Phys.three_ququart_genuinely_unextendible_product_basis
