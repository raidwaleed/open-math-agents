import Mathlib.Data.Complex.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.Analysis.SpecialFunctions.Log.Basic

open scoped BigOperators Matrix ComplexOrder

namespace Phys.quantum_zhang_yeung_inequality_von_neumann_entropy

/-- Four-party computational basis index for `H_A ⊗ H_B ⊗ H_C ⊗ H_D`. -/
abbrev State4 (dA dB dC dD : ℕ) := Fin dA × Fin dB × Fin dC × Fin dD

/-- The scalar entropy function `η(x) = -x log x` for `x > 0` and `0` for `x ≤ 0`. -/
noncomputable def eta (x : ℝ) : ℝ :=
  if x ≤ 0 then 0 else -(x * Real.log x)

/-- Von Neumann entropy `S(M) = ∑_i η(λ_i)` of a finite Hermitian matrix `M`, computed via
its real spectrum `Matrix.IsHermitian.eigenvalues` (and `0` if not Hermitian). -/
noncomputable def vnEntropy {ι : Type*} [Fintype ι] [DecidableEq ι] (M : Matrix ι ι ℂ) : ℝ :=
  if h : M.IsHermitian then ∑ i : ι, eta (h.eigenvalues i) else 0

/-- Marginal density matrix on subsystem `A`. -/
def ptraceA {dA dB dC dD : ℕ} (ρ : Matrix (State4 dA dB dC dD) (State4 dA dB dC dD) ℂ) :
    Matrix (Fin dA) (Fin dA) ℂ :=
  Matrix.of fun a a' =>
    ∑ b : Fin dB, ∑ c : Fin dC, ∑ d : Fin dD, ρ (a, b, c, d) (a', b, c, d)

/-- Marginal density matrix on subsystem `B`. -/
def ptraceB {dA dB dC dD : ℕ} (ρ : Matrix (State4 dA dB dC dD) (State4 dA dB dC dD) ℂ) :
    Matrix (Fin dB) (Fin dB) ℂ :=
  Matrix.of fun b b' =>
    ∑ a : Fin dA, ∑ c : Fin dC, ∑ d : Fin dD, ρ (a, b, c, d) (a, b', c, d)

/-- Marginal density matrix on subsystem `C`. -/
def ptraceC {dA dB dC dD : ℕ} (ρ : Matrix (State4 dA dB dC dD) (State4 dA dB dC dD) ℂ) :
    Matrix (Fin dC) (Fin dC) ℂ :=
  Matrix.of fun c c' =>
    ∑ a : Fin dA, ∑ b : Fin dB, ∑ d : Fin dD, ρ (a, b, c, d) (a, b, c', d)

/-- Marginal density matrix on subsystem `D`. -/
def ptraceD {dA dB dC dD : ℕ} (ρ : Matrix (State4 dA dB dC dD) (State4 dA dB dC dD) ℂ) :
    Matrix (Fin dD) (Fin dD) ℂ :=
  Matrix.of fun d d' =>
    ∑ a : Fin dA, ∑ b : Fin dB, ∑ c : Fin dC, ρ (a, b, c, d) (a, b, c, d')

/-- Marginal density matrix on subsystem `AB`. -/
def ptraceAB {dA dB dC dD : ℕ} (ρ : Matrix (State4 dA dB dC dD) (State4 dA dB dC dD) ℂ) :
    Matrix (Fin dA × Fin dB) (Fin dA × Fin dB) ℂ :=
  Matrix.of fun p p' =>
    ∑ c : Fin dC, ∑ d : Fin dD, ρ (p.1, p.2, c, d) (p'.1, p'.2, c, d)

/-- Marginal density matrix on subsystem `AC`. -/
def ptraceAC {dA dB dC dD : ℕ} (ρ : Matrix (State4 dA dB dC dD) (State4 dA dB dC dD) ℂ) :
    Matrix (Fin dA × Fin dC) (Fin dA × Fin dC) ℂ :=
  Matrix.of fun p p' =>
    ∑ b : Fin dB, ∑ d : Fin dD, ρ (p.1, b, p.2, d) (p'.1, b, p'.2, d)

/-- Marginal density matrix on subsystem `AD`. -/
def ptraceAD {dA dB dC dD : ℕ} (ρ : Matrix (State4 dA dB dC dD) (State4 dA dB dC dD) ℂ) :
    Matrix (Fin dA × Fin dD) (Fin dA × Fin dD) ℂ :=
  Matrix.of fun p p' =>
    ∑ b : Fin dB, ∑ c : Fin dC, ρ (p.1, b, c, p.2) (p'.1, b, c, p'.2)

/-- Marginal density matrix on subsystem `BC`. -/
def ptraceBC {dA dB dC dD : ℕ} (ρ : Matrix (State4 dA dB dC dD) (State4 dA dB dC dD) ℂ) :
    Matrix (Fin dB × Fin dC) (Fin dB × Fin dC) ℂ :=
  Matrix.of fun p p' =>
    ∑ a : Fin dA, ∑ d : Fin dD, ρ (a, p.1, p.2, d) (a, p'.1, p'.2, d)

/-- Marginal density matrix on subsystem `BD`. -/
def ptraceBD {dA dB dC dD : ℕ} (ρ : Matrix (State4 dA dB dC dD) (State4 dA dB dC dD) ℂ) :
    Matrix (Fin dB × Fin dD) (Fin dB × Fin dD) ℂ :=
  Matrix.of fun p p' =>
    ∑ a : Fin dA, ∑ c : Fin dC, ρ (a, p.1, c, p.2) (a, p'.1, c, p'.2)

/-- Marginal density matrix on subsystem `CD`. -/
def ptraceCD {dA dB dC dD : ℕ} (ρ : Matrix (State4 dA dB dC dD) (State4 dA dB dC dD) ℂ) :
    Matrix (Fin dC × Fin dD) (Fin dC × Fin dD) ℂ :=
  Matrix.of fun p p' =>
    ∑ a : Fin dA, ∑ b : Fin dB, ρ (a, b, p.1, p.2) (a, b, p'.1, p'.2)

/-- Marginal density matrix on subsystem `ACD`. -/
def ptraceACD {dA dB dC dD : ℕ} (ρ : Matrix (State4 dA dB dC dD) (State4 dA dB dC dD) ℂ) :
    Matrix (Fin dA × Fin dC × Fin dD) (Fin dA × Fin dC × Fin dD) ℂ :=
  Matrix.of fun p p' =>
    ∑ b : Fin dB, ρ (p.1, b, p.2.1, p.2.2) (p'.1, b, p'.2.1, p'.2.2)

/-- Marginal density matrix on subsystem `BCD`. -/
def ptraceBCD {dA dB dC dD : ℕ} (ρ : Matrix (State4 dA dB dC dD) (State4 dA dB dC dD) ℂ) :
    Matrix (Fin dB × Fin dC × Fin dD) (Fin dB × Fin dC × Fin dD) ℂ :=
  Matrix.of fun p p' =>
    ∑ a : Fin dA, ρ (a, p.1, p.2.1, p.2.2) (a, p'.1, p'.2.1, p'.2.2)

/-- Quantum Zhang–Yeung inequality (Linden and Winter 2005; Bao et al. 2015; Physics Commons PC-296):
For every four-party finite-dimensional quantum state `ρ` on `H_A ⊗ H_B ⊗ H_C ⊗ H_D`,
`2 I(C:D) ≤ I(A:B) + I(A:CD) + 3 I(C:D|A) + I(C:D|B)`,
where `I(X:Y) = S(X) + S(Y) - S(XY)` and `I(X:Y|Z) = S(XZ) + S(YZ) - S(XYZ) - S(Z)`. -/
theorem statement :
    ∀ (dA dB dC dD : ℕ), 0 < dA → 0 < dB → 0 < dC → 0 < dD →
      ∀ (ρ : Matrix (State4 dA dB dC dD) (State4 dA dB dC dD) ℂ),
        ρ.PosSemidef →
        Matrix.trace ρ = 1 →
        let sA := vnEntropy (ptraceA ρ)
        let sB := vnEntropy (ptraceB ρ)
        let sC := vnEntropy (ptraceC ρ)
        let sD := vnEntropy (ptraceD ρ)
        let sAB := vnEntropy (ptraceAB ρ)
        let sAC := vnEntropy (ptraceAC ρ)
        let sAD := vnEntropy (ptraceAD ρ)
        let sBC := vnEntropy (ptraceBC ρ)
        let sBD := vnEntropy (ptraceBD ρ)
        let sCD := vnEntropy (ptraceCD ρ)
        let sACD := vnEntropy (ptraceACD ρ)
        let sBCD := vnEntropy (ptraceBCD ρ)
        let iCD := sC + sD - sCD
        let iAB := sA + sB - sAB
        let iACD := sA + sCD - sACD
        let iCD_A := sAC + sAD - sACD - sA
        let iCD_B := sBC + sBD - sBCD - sB
        2 * iCD ≤ iAB + iACD + 3 * iCD_A + iCD_B := by
  sorry

end Phys.quantum_zhang_yeung_inequality_von_neumann_entropy
