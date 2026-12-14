import Mathlib.Data.ZMod.Basic
import Mathlib.Analysis.SpecialFunctions.Complex.Log

open scoped BigOperators

namespace Phys.two_ququint_maximal_stabilizer_entropy

/-- Primitive fifth root of unity `ω = exp(2πi / 5)`. -/
noncomputable def omega : ℂ :=
  Complex.exp (2 * Real.pi * Complex.I / 5)

/-- Dot product modulo 5 on `(ℤ/5ℤ)²`, lifted to `ℕ` for exponentiating `ω`. -/
def dotMod5 (v x : ZMod 5 × ZMod 5) : ℕ :=
  (v.1 * x.1 + v.2 * x.2).val

/-- Stabilizer purity `P(ψ)` for a two-ququint state `ψ : (ℤ/5ℤ)² → ℂ`. -/
noncomputable def stabilizerPurity (ψ : (ZMod 5 × ZMod 5) → ℂ) : ℝ :=
  (1 / 25 : ℝ) *
    ∑ u : ZMod 5 × ZMod 5, ∑ v : ZMod 5 × ZMod 5,
      (Complex.normSq
        (∑ x : ZMod 5 × ZMod 5,
          starRingEnd ℂ (ψ (x.1 + u.1, x.2 + u.2)) * (omega ^ dotMod5 v x) * ψ x)) ^ 2

/-- Conjecture: every normalized pure state of two ququints has stabilizer purity at least `49 / 625`. -/
theorem statement :
    ∀ ψ : (ZMod 5 × ZMod 5) → ℂ,
      (∑ x : ZMod 5 × ZMod 5, Complex.normSq (ψ x) = 1) →
      (49 : ℝ) / 625 ≤ stabilizerPurity ψ := by
  sorry

end Phys.two_ququint_maximal_stabilizer_entropy
