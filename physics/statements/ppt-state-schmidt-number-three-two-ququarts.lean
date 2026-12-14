import Mathlib.Data.Complex.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.LinearAlgebra.Matrix.Rank

open scoped BigOperators Matrix ComplexConjugate ComplexOrder

namespace Phys.ppt_state_schmidt_number_three_two_ququarts

/-- Basis index for two ququarts `ℂ⁴ ⊗ ℂ⁴`. -/
abbrev Ququart2 := Fin 4 × Fin 4

/-- Partial transpose on the second ququart: `⟨i,j| ρ^Γ |k,l⟩ = ⟨i,l| ρ |k,j⟩`. -/
def partialTranspose (ρ : Matrix Ququart2 Ququart2 ℂ) : Matrix Ququart2 Ququart2 ℂ :=
  Matrix.of fun p q => ρ (p.1, q.2) (q.1, p.2)

/-- A density matrix on `ℂ⁴ ⊗ ℂ⁴` is positive partial transpose (PPT) if `ρ` and `ρ^Γ` are
positive semidefinite and `Tr(ρ) = 1`. -/
def IsPPTDensityMatrix (ρ : Matrix Ququart2 Ququart2 ℂ) : Prop :=
  ρ.PosSemidef ∧
  Matrix.trace ρ = 1 ∧
  (partialTranspose ρ).PosSemidef

/-- The `4 × 4` coefficient matrix `(c_{i,j})` of a vector `ψ = ∑ c_{i,j} e_i ⊗ e_j ∈ ℂ⁴ ⊗ ℂ⁴`. -/
def coeffMatrix (ψ : Ququart2 → ℂ) : Matrix (Fin 4) (Fin 4) ℂ :=
  Matrix.of fun i j => ψ (i, j)

/-- A unit vector in `ℂ⁴ ⊗ ℂ⁴`. -/
def IsUnitVec16 (ψ : Ququart2 → ℂ) : Prop :=
  ∑ p : Ququart2, Complex.normSq (ψ p) = 1

/-- The pure-state projector `|ψ⟩⟨ψ|` on `ℂ⁴ ⊗ ℂ⁴`. -/
def pureProjector (ψ : Ququart2 → ℂ) : Matrix Ququart2 Ququart2 ℂ :=
  Matrix.of fun p q => ψ p * conj (ψ q)

/-- A density matrix on `ℂ⁴ ⊗ ℂ⁴` has Schmidt number at most 2 if it is a finite convex
combination of projectors `|ψ_m⟩⟨ψ_m|` onto unit vectors `ψ_m` of Schmidt rank at most 2. -/
def HasSchmidtNumberLeTwo (ρ : Matrix Ququart2 Ququart2 ℂ) : Prop :=
  ∃ (L : ℕ) (_ : 0 < L) (p : Fin L → ℝ) (ψ : Fin L → Ququart2 → ℂ),
    (∀ m : Fin L, 0 ≤ p m) ∧
    (∑ m : Fin L, p m = 1) ∧
    (∀ m : Fin L, IsUnitVec16 (ψ m) ∧ (coeffMatrix (ψ m)).rank ≤ 2) ∧
    ρ = ∑ m : Fin L, (p m : ℂ) • pureProjector (ψ m)

/-- Open question (Krebs and Gachechiladze 2024; Johnston and Lovitz 2026):
Does there exist a PPT density matrix on `ℂ⁴ ⊗ ℂ⁴` with Schmidt number at least 3,
i.e., not a finite convex combination of projectors onto unit vectors of Schmidt rank at most 2? -/
theorem statement :
    ∃ ρ : Matrix Ququart2 Ququart2 ℂ,
      IsPPTDensityMatrix ρ ∧ ¬ HasSchmidtNumberLeTwo ρ := by
  sorry

end Phys.ppt_state_schmidt_number_three_two_ququarts
