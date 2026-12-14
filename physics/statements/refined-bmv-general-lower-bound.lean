import Mathlib.Data.Complex.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Finset.Powerset
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Analysis.Normed.Algebra.MatrixExponential

open scoped BigOperators Matrix

namespace Phys.refined_bmv_general_lower_bound

/-- Ordered matrix product of a formal word of length `n + m` with `A` at positions in `S`
and `B` at positions outside `S`. -/
def wordProd {d n m : ℕ} (A B : Matrix (Fin d) (Fin d) ℂ) (S : Finset (Fin (n + m))) :
    Matrix (Fin d) (Fin d) ℂ :=
  (List.finRange (n + m)).foldl (fun acc i => acc * if i ∈ S then A else B) 1

/-- The average real trace `𝒜_{n,m}(A, B)` over all `C(n+m, n)` formal words consisting of
`n` copies of `A` and `m` copies of `B`. -/
noncomputable def wordTraceAvg {d : ℕ} (n m : ℕ) (A B : Matrix (Fin d) (Fin d) ℂ) : ℝ :=
  (1 / (Nat.choose (n + m) n : ℝ)) *
    ∑ S ∈ (Finset.univ : Finset (Fin (n + m))).powersetCard n,
      (Matrix.trace (wordProd A B S)).re

/-- Conjecture (Daniel Hägele, Refined BMV Lower Bound; Open Quantum Problems M14):
For all positive integers `d, n, m` and all Hermitian matrices `H, K ∈ M_d(ℂ)`,
`𝒜_{n,m}(e^H, e^K) ≥ Re Tr(e^{nH + mK})`. -/
theorem statement :
    ∀ (d n m : ℕ), 0 < d → 0 < n → 0 < m →
      ∀ (H K : Matrix (Fin d) (Fin d) ℂ),
        H.IsHermitian → K.IsHermitian →
        wordTraceAvg n m (NormedSpace.exp H) (NormedSpace.exp K) ≥
          (Matrix.trace (NormedSpace.exp ((n : ℂ) • H + (m : ℂ) • K))).re := by
  sorry

end Phys.refined_bmv_general_lower_bound
