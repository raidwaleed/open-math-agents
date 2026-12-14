import Mathlib.Data.Complex.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Analysis.SpecialFunctions.Sqrt

open scoped BigOperators Matrix ComplexConjugate ComplexOrder

namespace Phys.rank_four_ppt_white_noise

/-- Index type for the computational product basis `{0, 1}³` of `(ℂ²)⊗³`. -/
abbrev Qubit3 := Fin 2 × Fin 2 × Fin 2

/-- Partial transpose of a three-qubit matrix on qubit `r ∈ {0, 1, 2}` (corresponding to qubits 1, 2, 3). -/
def partialTranspose (r : Fin 3) (ρ : Matrix Qubit3 Qubit3 ℂ) : Matrix Qubit3 Qubit3 ℂ :=
  Matrix.of fun i j =>
    match r with
    | ⟨0, _⟩ => ρ (j.1, i.2.1, i.2.2) (i.1, j.2.1, j.2.2)
    | ⟨1, _⟩ => ρ (i.1, j.2.1, i.2.2) (j.1, i.2.1, j.2.2)
    | ⟨2, _⟩ => ρ (i.1, i.2.1, j.2.2) (j.1, j.2.1, i.2.2)

/-- A three-qubit density matrix is PPT across all three cuts if `ρ` and all three
single-qubit partial transposes `ρ^{Γ_r}` are positive semidefinite and `Tr(ρ) = 1`. -/
def IsPPTDensityMatrix (ρ : Matrix Qubit3 Qubit3 ℂ) : Prop :=
  ρ.PosSemidef ∧
  Matrix.trace ρ = 1 ∧
  ∀ r : Fin 3, (partialTranspose r ρ).PosSemidef

/-- A unit vector in `ℂ²`. -/
def IsUnitVec2 (v : Fin 2 → ℂ) : Prop :=
  ∑ i : Fin 2, Complex.normSq (v i) = 1

/-- The pure three-qubit product projector `|a ⊗ b ⊗ c⟩⟨a ⊗ b ⊗ c|`. -/
def prodProjector (a b c : Fin 2 → ℂ) : Matrix Qubit3 Qubit3 ℂ :=
  Matrix.of fun i j =>
    (a i.1 * b i.2.1 * c i.2.2) * conj (a j.1 * b j.2.1 * c j.2.2)

/-- A three-qubit matrix is fully separable if it is a finite convex combination of
pure product projectors `|a ⊗ b ⊗ c⟩⟨a ⊗ b ⊗ c|` with unit vectors `a, b, c ∈ ℂ²`. -/
def IsFullySeparable (σ : Matrix Qubit3 Qubit3 ℂ) : Prop :=
  ∃ (L : ℕ) (_ : 0 < L) (p : Fin L → ℝ)
    (a b c : Fin L → Fin 2 → ℂ),
    (∀ k : Fin L, 0 ≤ p k) ∧
    (∑ k : Fin L, p k = 1) ∧
    (∀ k : Fin L, IsUnitVec2 (a k) ∧ IsUnitVec2 (b k) ∧ IsUnitVec2 (c k)) ∧
    σ = ∑ k : Fin L, (p k : ℂ) • prodProjector (a k) (b k) (c k)

/-- The threshold white-noise parameter `λ₀ = 1 - 1 / √2`. -/
noncomputable def lambda0 : ℝ :=
  1 - 1 / Real.sqrt 2

/-- Conjecture (Qian and Zhang, arXiv:2611.24473, 2026):
For every three-qubit PPT density matrix `ρ` of rank exactly four, the white-noise mixture
`(1 - λ₀) ρ + λ₀ I₈ / 8` at `λ₀ = 1 - 1 / √2` is fully separable. -/
theorem statement :
    ∀ ρ : Matrix Qubit3 Qubit3 ℂ,
      IsPPTDensityMatrix ρ →
      ρ.rank = 4 →
      IsFullySeparable
        (((1 - lambda0 : ℝ) : ℂ) • ρ + ((lambda0 / 8 : ℝ) : ℂ) • (1 : Matrix Qubit3 Qubit3 ℂ)) := by
  sorry

end Phys.rank_four_ppt_white_noise
