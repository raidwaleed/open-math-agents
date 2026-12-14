import Mathlib.Data.Complex.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Order.Bounds.Defs

open scoped BigOperators Matrix ComplexOrder

namespace Phys.exact_two_copy_quantum_cloning_game

/-- Basis index for Alice's registers `A₁ ⊗ A₂ ⊗ E_A`. -/
abbrev AliceIdx (dA : ℕ) := Fin 2 × Fin 2 × Fin dA

/-- Basis index for Bob's registers `B₁ ⊗ B₂ ⊗ E_B`. -/
abbrev BobIdx (dB : ℕ) := Fin 2 × Fin 2 × Fin dB

/-- Basis index for the joint system `(R₁ ⊗ R₂) ⊗ (A₁ ⊗ A₂ ⊗ E_A) ⊗ (B₁ ⊗ B₂ ⊗ E_B)`. -/
abbrev TotalIdx (dA dB : ℕ) := (Fin 2 × Fin 2) × AliceIdx dA × BobIdx dB

/-- Matrix entry `⟨i, j | Φ⁺⟩⟨Φ⁺ | i', j'⟩` of the two-qubit Bell projector onto
`|Φ⁺⟩ = (|00⟩ + |11⟩) / √2`. -/
noncomputable def bellEntry (i j i' j' : Fin 2) : ℂ :=
  if i = j ∧ i' = j' then (1 / 2 : ℂ) else 0

/-- Challenge projector `P_x` projecting `(R₁, Q_{x₁,1})` and `(R₂, Q_{x₂,2})` onto `|Φ⁺⟩`
(with `Q_{0,j} = A_j`, `Q_{1,j} = B_j`) and acting as the identity on all other registers. -/
noncomputable def bellProj {dA dB : ℕ} (x : Fin 2 × Fin 2) :
    Matrix (TotalIdx dA dB) (TotalIdx dA dB) ℂ :=
  Matrix.of fun p q =>
    let pair1 : ℂ :=
      if x.1 = 0 then
        bellEntry p.1.1 p.2.1.1 q.1.1 q.2.1.1 * (if p.2.2.1 = q.2.2.1 then 1 else 0)
      else
        bellEntry p.1.1 p.2.2.1 q.1.1 q.2.2.1 * (if p.2.1.1 = q.2.1.1 then 1 else 0)
    let pair2 : ℂ :=
      if x.2 = 0 then
        bellEntry p.1.2 p.2.1.2.1 q.1.2 q.2.1.2.1 * (if p.2.2.2.1 = q.2.2.2.1 then 1 else 0)
      else
        bellEntry p.1.2 p.2.2.2.1 q.1.2 q.2.2.2.1 * (if p.2.1.2.1 = q.2.1.2.1 then 1 else 0)
    let env : ℂ :=
      (if p.2.1.2.2 = q.2.1.2.2 then 1 else 0) * (if p.2.2.2.2 = q.2.2.2.2 then 1 else 0)
    pair1 * pair2 * env

/-- The global response unitary `W_x = I_{R₁R₂} ⊗ U_x ⊗ V_x`. -/
def localUnitary {dA dB : ℕ}
    (U : Matrix (AliceIdx dA) (AliceIdx dA) ℂ)
    (V : Matrix (BobIdx dB) (BobIdx dB) ℂ) :
    Matrix (TotalIdx dA dB) (TotalIdx dA dB) ℂ :=
  Matrix.of fun p q =>
    (if p.1 = q.1 then 1 else 0) * U p.2.1 q.2.1 * V p.2.2 q.2.2

/-- A square complex matrix is unitary. -/
def IsUnitary {ι : Type*} [Fintype ι] [DecidableEq ι] (U : Matrix ι ι ℂ) : Prop :=
  U * Uᴴ = 1 ∧ Uᴴ * U = 1

/-- Winning probability of a strategy `(dA, dB, ρ, U, V)` averaged uniformly over all
four challenges `x ∈ {0, 1}²`. -/
noncomputable def gameScore {dA dB : ℕ}
    (ρ : Matrix (TotalIdx dA dB) (TotalIdx dA dB) ℂ)
    (U : Fin 2 × Fin 2 → Matrix (AliceIdx dA) (AliceIdx dA) ℂ)
    (V : Fin 2 × Fin 2 → Matrix (BobIdx dB) (BobIdx dB) ℂ) : ℝ :=
  (1 / 4 : ℝ) * ∑ x : Fin 2 × Fin 2,
    (Matrix.trace (bellProj x * localUnitary (U x) (V x) * ρ * (localUnitary (U x) (V x))ᴴ)).re

/-- The set of all winning probabilities achievable over arbitrary positive finite private
register dimensions `dA, dB`, initial density matrices `ρ`, and local unitary response families. -/
def cloningScores : Set ℝ :=
  {s : ℝ | ∃ (dA dB : ℕ) (_ : 0 < dA) (_ : 0 < dB)
    (ρ : Matrix (TotalIdx dA dB) (TotalIdx dA dB) ℂ)
    (U : Fin 2 × Fin 2 → Matrix (AliceIdx dA) (AliceIdx dA) ℂ)
    (V : Fin 2 × Fin 2 → Matrix (BobIdx dB) (BobIdx dB) ℂ),
    ρ.PosSemidef ∧
    Matrix.trace ρ = 1 ∧
    (∀ x : Fin 2 × Fin 2, IsUnitary (U x) ∧ IsUnitary (V x)) ∧
    s = gameScore ρ U V}

/-- Placeholder for the unknown exact two-copy quantum cloning game value
(Naig and Fenner, arXiv:2608.00930, Section 6; value-determination placeholder convention). -/
noncomputable def exactValue : ℝ :=
  sorry

/-- Open problem (Naig and Fenner, arXiv:2608.00930, 2026):
Determine the exact supremum (`IsLUB`) of the two-copy unrestricted quantum cloning game
over all finite private-register dimensions, initial states, and local response unitaries. -/
theorem statement :
    IsLUB cloningScores exactValue := by
  sorry

end Phys.exact_two_copy_quantum_cloning_game
