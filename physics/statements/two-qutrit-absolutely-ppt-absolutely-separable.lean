import Mathlib.Data.Complex.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.Trace

open scoped BigOperators Matrix ComplexConjugate ComplexOrder

namespace Phys.two_qutrit_absolutely_ppt_absolutely_separable

/-- Basis index for two qutrits `ℂ³ ⊗ ℂ³`. -/
abbrev Qutrit2 := Fin 3 × Fin 3

/-- Partial transpose on the second qutrit: `(ρ^Γ)_{(i,j),(k,l)} = ρ_{(i,l),(k,j)}`. -/
def partialTranspose (ρ : Matrix Qutrit2 Qutrit2 ℂ) : Matrix Qutrit2 Qutrit2 ℂ :=
  Matrix.of fun p q => ρ (p.1, q.2) (q.1, p.2)

/-- A density matrix on `ℂ³ ⊗ ℂ³` is positive semidefinite with trace 1. -/
def IsDensityMatrix (ρ : Matrix Qutrit2 Qutrit2 ℂ) : Prop :=
  ρ.PosSemidef ∧ Matrix.trace ρ = 1

/-- A unitary matrix on `ℂ³ ⊗ ℂ³`. -/
def IsUnitary9 (U : Matrix Qutrit2 Qutrit2 ℂ) : Prop :=
  U * Uᴴ = 1 ∧ Uᴴ * U = 1

/-- A unit vector in `ℂ³`. -/
def IsUnitVec3 (v : Fin 3 → ℂ) : Prop :=
  ∑ i : Fin 3, Complex.normSq (v i) = 1

/-- Pure two-qutrit product projector `|a ⊗ b⟩⟨a ⊗ b|`. -/
def prodProjector (a b : Fin 3 → ℂ) : Matrix Qutrit2 Qutrit2 ℂ :=
  Matrix.of fun p q => (a p.1 * b p.2) * conj (a q.1 * b q.2)

/-- A two-qutrit state is separable if it is a finite convex combination of pure product
projectors `|a ⊗ b⟩⟨a ⊗ b|` with unit vectors `a, b ∈ ℂ³`. -/
def IsSeparable (σ : Matrix Qutrit2 Qutrit2 ℂ) : Prop :=
  ∃ (L : ℕ) (_ : 0 < L) (p : Fin L → ℝ) (a b : Fin L → Fin 3 → ℂ),
    (∀ k : Fin L, 0 ≤ p k) ∧
    (∑ k : Fin L, p k = 1) ∧
    (∀ k : Fin L, IsUnitVec3 (a k) ∧ IsUnitVec3 (b k)) ∧
    σ = ∑ k : Fin L, (p k : ℂ) • prodProjector (a k) (b k)

/-- A two-qutrit density matrix `ρ` is absolutely PPT if `U ρ U†` has positive partial
transpose for every unitary `U` on `ℂ⁹`. -/
def IsAbsolutelyPPT (ρ : Matrix Qutrit2 Qutrit2 ℂ) : Prop :=
  ∀ U : Matrix Qutrit2 Qutrit2 ℂ, IsUnitary9 U → (partialTranspose (U * ρ * Uᴴ)).PosSemidef

/-- A two-qutrit density matrix `ρ` is absolutely separable if `U ρ U†` is separable
for every unitary `U` on `ℂ⁹`. -/
def IsAbsolutelySeparable (ρ : Matrix Qutrit2 Qutrit2 ℂ) : Prop :=
  ∀ U : Matrix Qutrit2 Qutrit2 ℂ, IsUnitary9 U → IsSeparable (U * ρ * Uᴴ)

/-- Conjecture (Hildebrand 2007; Physics Commons Problem 70):
Every absolutely PPT density matrix on `ℂ³ ⊗ ℂ³` is absolutely separable. -/
theorem statement :
    ∀ ρ : Matrix Qutrit2 Qutrit2 ℂ,
      IsDensityMatrix ρ →
      IsAbsolutelyPPT ρ →
      IsAbsolutelySeparable ρ := by
  sorry

end Phys.two_qutrit_absolutely_ppt_absolutely_separable
