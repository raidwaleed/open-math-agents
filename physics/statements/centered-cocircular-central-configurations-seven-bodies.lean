import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

open scoped BigOperators

namespace Phys.centered_cocircular_central_configurations_seven_bodies

/-- A centered co-circular central configuration of seven positive masses on the unit circle in `ℝ²`. -/
def IsCenteredCocircularCC7 (m : Fin 7 → ℝ) (q : Fin 7 → EuclideanSpace ℝ (Fin 2)) : Prop :=
  (∀ i, 0 < m i) ∧
  (∀ i, ‖q i‖ = 1) ∧
  Function.Injective q ∧
  (∑ i : Fin 7, m i • q i = 0) ∧
  ∃ lam : ℝ, ∀ i : Fin 7,
    ∑ j ∈ Finset.univ.erase i,
      (m j / ‖q j - q i‖ ^ 3) • (q j - q i) = (-lam) • q i

/-- The configuration has equal masses placed at the vertices of a regular heptagon
(up to rotation and relabelling of the seven bodies). -/
def IsEqualMassRegularHeptagon (m : Fin 7 → ℝ) (q : Fin 7 → EuclideanSpace ℝ (Fin 2)) : Prop :=
  (∀ i j : Fin 7, m i = m j) ∧
  ∃ (θ₀ : ℝ) (σ : Equiv.Perm (Fin 7)),
    ∀ i : Fin 7,
      q (σ i) =
        WithLp.toLp 2 ![Real.cos (θ₀ + 2 * Real.pi * (i.val : ℝ) / 7),
                        Real.sin (θ₀ + 2 * Real.pi * (i.val : ℝ) / 7)]

/-- Chenciner's question for `n = 7`: every centered co-circular central configuration of seven
bodies has equal masses at the vertices of a regular heptagon. -/
theorem statement :
    ∀ (m : Fin 7 → ℝ) (q : Fin 7 → EuclideanSpace ℝ (Fin 2)),
      IsCenteredCocircularCC7 m q → IsEqualMassRegularHeptagon m q := by
  sorry

end Phys.centered_cocircular_central_configurations_seven_bodies
