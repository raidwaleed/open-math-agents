import Mathlib.Data.Complex.Basic
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Order.Bounds.Defs

namespace Phys.maximum_seven_qubit_distance_two_code

/-- Basis index for 7-qubit space `(ℂ²)⊗⁷`. -/
abbrev Q7 := Fin 7 → Fin 2

/-- Single-qubit non-identity Pauli matrices: `0 = X`, `1 = Y`, `2 = Z`. -/
def pauliXYZ (a : Fin 3) : Matrix (Fin 2) (Fin 2) ℂ :=
  match a with
  | ⟨0, _⟩ => !![0, 1; 1, 0]
  | ⟨1, _⟩ => !![0, -Complex.I; Complex.I, 0]
  | ⟨2, _⟩ => !![1, 0; 0, -1]

/-- Single-qubit Pauli operator `A_j` acting as `pauliXYZ a` on qubit `j` and identity elsewhere. -/
def singleQubitPauli (j : Fin 7) (a : Fin 3) : Matrix Q7 Q7 ℂ :=
  Matrix.of fun x y =>
    if ∀ k : Fin 7, k ≠ j → x k = y k then pauliXYZ a (x j) (y j) else 0

/-- An orthogonal projector `P` on `(ℂ²)⊗⁷` whose image detects all single-qubit errors. -/
def IsDist2Code7 (P : Matrix Q7 Q7 ℂ) : Prop :=
  P.conjTranspose = P ∧
  P * P = P ∧
  ∀ (j : Fin 7) (a : Fin 3), ∃ c : ℂ, P * singleQubitPauli j a * P = c • P

/-- Open question (Open Quantum Problems A49): determine the maximum rank of a 7-qubit
distance-2 quantum code (known bounds: `24 ≤ K ≤ 26`). Formalized for the candidate maximum `24`. -/
theorem statement :
    IsGreatest {r : ℕ | ∃ P : Matrix Q7 Q7 ℂ, IsDist2Code7 P ∧ P.rank = r} 24 := by
  sorry

end Phys.maximum_seven_qubit_distance_two_code
