import Mathlib.Data.Complex.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Analysis.SpecialFunctions.Sqrt

open scoped BigOperators Matrix ComplexConjugate ComplexOrder

namespace Phys.flagged_hesse_ququart_projective_simulability

/-- A finite-outcome positive operator-valued measure (POVM) with `N ≥ 1` outcomes on `ℂ⁴`. -/
def IsPOVM {N : ℕ} (hN : 0 < N) (E : Fin N → Matrix (Fin 4) (Fin 4) ℂ) : Prop :=
  (∀ a : Fin N, (E a).PosSemidef) ∧ (∑ a : Fin N, E a = 1)

/-- The depolarized POVM `D_v(E)` at visibility `v ∈ [0, 1]`, defined by
`D_v(E)_a = v E_a + (1 - v) (Tr(E_a) / 4) I_4`. -/
noncomputable def depolarize {N : ℕ} (v : ℝ) (E : Fin N → Matrix (Fin 4) (Fin 4) ℂ) :
    Fin N → Matrix (Fin 4) (Fin 4) ℂ :=
  fun a => (v : ℂ) • E a + (((1 - v : ℝ) : ℂ) * (Matrix.trace (E a) / 4)) • (1 : Matrix (Fin 4) (Fin 4) ℂ)

/-- A family of `N` matrices on `ℂ⁴` is a projective measurement (PVM), allowing zero projectors. -/
def IsPVM {N : ℕ} (P : Fin N → Matrix (Fin 4) (Fin 4) ℂ) : Prop :=
  (∀ a : Fin N, P a = (P a)ᴴ ∧ P a = P a * P a) ∧
  (∀ a b : Fin N, a ≠ b → P a * P b = 0) ∧
  (∑ a : Fin N, P a = 1)

/-- A POVM `M` on `ℂ⁴` is projective-simulable if it is a finite convex combination of
`N`-outcome projective measurements on `ℂ⁴`. -/
def IsProjectiveSimulable {N : ℕ} (M : Fin N → Matrix (Fin 4) (Fin 4) ℂ) : Prop :=
  ∃ (L : ℕ) (_ : 0 < L) (p : Fin L → ℝ) (P : Fin L → Fin N → Matrix (Fin 4) (Fin 4) ℂ),
    (∀ j : Fin L, 0 ≤ p j) ∧
    (∑ j : Fin L, p j = 1) ∧
    (∀ j : Fin L, IsPVM (P j)) ∧
    (∀ a : Fin N, M a = ∑ j : Fin L, (p j : ℂ) • P j a)

/-- The primitive cube root of unity `ω = (-1 + i √3) / 2`. -/
noncomputable def omega : ℂ :=
  ⟨-1 / 2, Real.sqrt 3 / 2⟩

/-- The nine Hesse vectors `z_{r,k} = e_{(r+1) mod 3} - ω^k e_{(r+2) mod 3}` embedded in `ℂ⁴`
for `r, k ∈ {0, 1, 2}`. -/
noncomputable def hesseVec (r k : Fin 3) : Fin 4 → ℂ :=
  fun i =>
    if i.val = (r.val + 1) % 3 then 1
    else if i.val = (r.val + 2) % 3 then -(omega ^ k.val)
    else 0

/-- The rank-one outer product `|z⟩⟨z|` as a `4 × 4` complex matrix. -/
def outerProd (z : Fin 4 → ℂ) : Matrix (Fin 4) (Fin 4) ℂ :=
  Matrix.of fun i j => z i * conj (z j)

/-- The ten-outcome flagged Hesse POVM `F` on `ℂ⁴`: the nine Hesse effects `z_{r,k} z_{r,k}† / 6`
(indexed by `0..8` via `r = a / 3`, `k = a % 3`) and the tenth flag effect `e_3 e_3†`. -/
noncomputable def flaggedHessePOVM : Fin 10 → Matrix (Fin 4) (Fin 4) ℂ :=
  fun a =>
    if h : a.val < 9 then
      ((1 / 6 : ℝ) : ℂ) • outerProd (hesseVec ⟨a.val / 3, by omega⟩ ⟨a.val % 3, by omega⟩)
    else
      outerProd (fun i => if i = (3 : Fin 4) then 1 else 0)

/-- Conjecture (Cobucci et al., PRL 136, 060201, 2026):
For every visibility `v ∈ [0, 1]`, if the depolarized flagged Hesse POVM `D_v(F)` is
projective-simulable on `ℂ⁴`, then `D_v(E)` is projective-simulable on `ℂ⁴` for every
finite-outcome ququart POVM `E`. -/
theorem statement :
    ∀ v : ℝ, 0 ≤ v → v ≤ 1 →
      IsProjectiveSimulable (depolarize v flaggedHessePOVM) →
      ∀ (N : ℕ) (hN : 0 < N) (E : Fin N → Matrix (Fin 4) (Fin 4) ℂ),
        IsPOVM hN E →
        IsProjectiveSimulable (depolarize v E) := by
  sorry

end Phys.flagged_hesse_ququart_projective_simulability
