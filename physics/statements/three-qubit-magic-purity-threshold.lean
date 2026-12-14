import Mathlib.Analysis.Complex.Order
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.Trace

open scoped BigOperators ComplexOrder

namespace Phys.three_qubit_magic_purity_threshold

/-- Single-qubit Hermitian Pauli matrices indexed by `0 = I, 1 = X, 2 = Y, 3 = Z`. -/
def pauli1 (k : Fin 4) : Matrix (Fin 2) (Fin 2) ℂ :=
  match k with
  | ⟨0, _⟩ => !![1, 0; 0, 1]
  | ⟨1, _⟩ => !![0, 1; 1, 0]
  | ⟨2, _⟩ => !![0, -Complex.I; Complex.I, 0]
  | ⟨3, _⟩ => !![1, 0; 0, -1]

/-- Three-qubit Hermitian Pauli tensor product `P_a ⊗ P_b ⊗ P_c` on `ℂ⁸`. -/
def pauli3 (a b c : Fin 4) : Matrix (Fin 8) (Fin 8) ℂ :=
  Matrix.of fun i j =>
    pauli1 a ⟨i.val / 4, by omega⟩ ⟨j.val / 4, by omega⟩ *
    pauli1 b ⟨(i.val / 2) % 2, by omega⟩ ⟨(j.val / 2) % 2, by omega⟩ *
    pauli1 c ⟨i.val % 2, by omega⟩ ⟨j.val % 2, by omega⟩

/-- Signed Hermitian three-qubit Pauli operator `±(P_a ⊗ P_b ⊗ P_c)`. -/
def IsSignedPauli3 (g : Matrix (Fin 8) (Fin 8) ℂ) : Prop :=
  ∃ (s : ℤ) (a b c : Fin 4), (s = 1 ∨ s = -1) ∧ g = (s : ℂ) • pauli3 a b c

/-- Rank-one projector onto a pure three-qubit stabilizer state: the unique simultaneous `+1`
eigenprojector `((I + g₁)(I + g₂)(I + g₃)) / 8` of three independent commuting signed Hermitian
Pauli operators whose generated group does not contain `-I`. -/
def IsStab3Projector (S : Matrix (Fin 8) (Fin 8) ℂ) : Prop :=
  ∃ g₁ g₂ g₃ : Matrix (Fin 8) (Fin 8) ℂ,
    IsSignedPauli3 g₁ ∧ IsSignedPauli3 g₂ ∧ IsSignedPauli3 g₃ ∧
    g₁ * g₂ = g₂ * g₁ ∧ g₁ * g₃ = g₃ * g₁ ∧ g₂ * g₃ = g₃ * g₂ ∧
    (∀ e₁ e₂ e₃ : Fin 2,
      g₁ ^ e₁.val * g₂ ^ e₂.val * g₃ ^ e₃.val ≠ -(1 : Matrix (Fin 8) (Fin 8) ℂ)) ∧
    (∀ e₁ e₂ e₃ : Fin 2, (e₁.val ≠ 0 ∨ e₂.val ≠ 0 ∨ e₃.val ≠ 0) →
      g₁ ^ e₁.val * g₂ ^ e₂.val * g₃ ^ e₃.val ≠ (1 : Matrix (Fin 8) (Fin 8) ℂ)) ∧
    S = ((1 : ℂ) / 8) • ((1 + g₁) * (1 + g₂) * (1 + g₃))

/-- Membership in the three-qubit stabilizer polytope `STAB₃ = conv(𝒮₃)`. -/
def InStab3 (ρ : Matrix (Fin 8) (Fin 8) ℂ) : Prop :=
  ∃ (m : ℕ) (p : Fin m → ℝ) (S : Fin m → Matrix (Fin 8) (Fin 8) ℂ),
    (∀ i, 0 ≤ p i) ∧
    (∑ i : Fin m, p i = 1) ∧
    (∀ i, IsStab3Projector (S i)) ∧
    ρ = ∑ i : Fin m, (p i : ℂ) • S i

/-- Conjecture (Liu–Haug–Ye–Liu–Roth, 3-qubit case): every three-qubit density matrix with
purity `Tr(ρ²) ≤ 2/15` lies in the three-qubit stabilizer polytope `STAB₃`. -/
theorem statement :
    ∀ ρ : Matrix (Fin 8) (Fin 8) ℂ,
      ρ.PosSemidef →
      Matrix.trace ρ = 1 →
      (Matrix.trace (ρ * ρ)).re ≤ (2 : ℝ) / 15 →
      InStab3 ρ := by
  sorry

end Phys.three_qubit_magic_purity_threshold
