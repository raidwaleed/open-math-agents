import Mathlib.Data.Complex.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Fintype.Pi
import Mathlib.GroupTheory.Perm.Basic

open scoped BigOperators

namespace Phys.minimum_symmetric_qubit_code_three_errors

/-- Standard Hermitian inner product on `(ℂ²)⊗ⁿ`. -/
def innerQ {n : ℕ} (u v : (Fin n → Bool) → ℂ) : ℂ :=
  ∑ x : Fin n → Bool, starRingEnd ℂ (u x) * v x

/-- Single-qubit Pauli phase on basis state `|b⟩`: `0=I, 1=X, 2=Y, 3=Z`. -/
def pauliPhase (p : Fin 4) (b : Bool) : ℂ :=
  match p with
  | ⟨0, _⟩ => 1
  | ⟨1, _⟩ => 1
  | ⟨2, _⟩ => if b then -Complex.I else Complex.I
  | ⟨3, _⟩ => if b then -1 else 1

/-- Whether single-qubit Pauli `p` flips the computational basis bit (`X` or `Y`). -/
def pauliFlips (p : Fin 4) : Bool :=
  p.val == 1 || p.val == 2

/-- Action of a Pauli string `P = P₁ ⊗ ⋯ ⊗ Pₙ` on a state `v : (Fin n → Bool) → ℂ`. -/
def applyPauliString {n : ℕ} (P : Fin n → Fin 4) (v : (Fin n → Bool) → ℂ) :
    (Fin n → Bool) → ℂ :=
  fun y =>
    let x : Fin n → Bool := fun i => xor (y i) (pauliFlips (P i))
    (∏ i : Fin n, pauliPhase (P i) (x i)) * v x

/-- Number of non-identity tensor factors in a Pauli string. -/
def pauliWeight {n : ℕ} (P : Fin n → Fin 4) : ℕ :=
  (Finset.univ.filter fun i : Fin n => P i ≠ 0).card

/-- Permutation invariance of an `n`-qubit state vector. -/
def IsPermInvariant {n : ℕ} (c : (Fin n → Bool) → ℂ) : Prop :=
  ∀ (σ : Equiv.Perm (Fin n)) (x : Fin n → Bool), c (x ∘ σ) = c x

/-- Existence of a fully permutation-invariant `n`-qubit code encoding one logical qubit and
correcting all errors on up to three qubits (Knill–Laflamme for weight `≤ 6` Paulis). -/
def HasPI3ErrorCode (n : ℕ) : Prop :=
  ∃ c₀ c₁ : (Fin n → Bool) → ℂ,
    IsPermInvariant c₀ ∧ IsPermInvariant c₁ ∧
    innerQ c₀ c₀ = 1 ∧ innerQ c₁ c₁ = 1 ∧ innerQ c₀ c₁ = 0 ∧
    ∀ P : Fin n → Fin 4, pauliWeight P ≤ 6 →
      ∃ lam : ℂ,
        innerQ c₀ (applyPauliString P c₀) = lam ∧
        innerQ c₁ (applyPauliString P c₁) = lam ∧
        innerQ c₀ (applyPauliString P c₁) = 0 ∧
        innerQ c₁ (applyPauliString P c₀) = 0

/-- Conjecture (Bond–Minář–Ozols–Safavi-Naini–Visnevskyi, `t = 3`): `n = 37` is the least
number of physical qubits admitting a permutation-invariant 3-error-correcting qubit code. -/
theorem statement :
    HasPI3ErrorCode 37 ∧ ∀ n : ℕ, HasPI3ErrorCode n → 37 ≤ n := by
  sorry

end Phys.minimum_symmetric_qubit_code_three_errors
