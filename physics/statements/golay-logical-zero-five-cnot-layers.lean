import Mathlib.Data.Complex.Basic
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.Complex.Norm

namespace Phys.golay_logical_zero_five_cnot_layers

/-- 23-qubit pure state vector indexed by computational basis bitstrings `Fin 23 → Bool`. -/
abbrev State23 := (Fin 23 → Bool) → ℂ

/-- Generator polynomial `g(x) = 1 + x² + x⁴ + x⁵ + x⁶ + x¹⁰ + x¹¹` of the cyclic binary Golay code. -/
def golayGenPoly (i : Fin 23) : Bool :=
  i.val == 0 || i.val == 2 || i.val == 4 || i.val == 5 ||
  i.val == 6 || i.val == 10 || i.val == 11

/-- Coefficient vector of `x^j * g(x)` for `0 ≤ j ≤ 11`. -/
def golayShift (j : Fin 12) (i : Fin 23) : Bool :=
  if h : j.val ≤ i.val then golayGenPoly ⟨i.val - j.val, by omega⟩ else false

/-- Binary dot product modulo 2 on `𝔽₂²³`. -/
def dotF2 (a b : Fin 23 → Bool) : Bool :=
  (List.finRange 23).foldl (fun acc i => xor acc (a i && b i)) false

/-- Membership in the dual Golay code `C⊥` under the binary dot product. -/
def inGolayDual (c : Fin 23 → Bool) : Bool :=
  (List.finRange 12).all fun j => !(dotF2 (golayShift j) c)

/-- Target logical zero state `|0_G⟩ = 2^{-11/2} ∑_{c ∈ C⊥} |c⟩`. -/
noncomputable def golayLogicalZero : State23 :=
  fun c => if inGolayDual c then ((Real.sqrt (2 ^ 11 : ℝ) : ℝ) : ℂ)⁻¹ else 0

/-- Initial computational basis state `|0⟩^{⊗ 23}`. -/
def ketZero23 : State23 :=
  fun c => if (List.finRange 23).all (fun i => !(c i)) then 1 else 0

/-- Single-qubit Clifford generators `H` and `S = diag(1, i)` on a specified wire. -/
inductive SingleCliffordGate where
  | H (q : Fin 23)
  | S (q : Fin 23)

/-- Action of a single-qubit `H` or `S` gate on a 23-qubit state. -/
noncomputable def applySingleGate (g : SingleCliffordGate) (ψ : State23) : State23 :=
  match g with
  | .H q => fun c =>
      ((Real.sqrt 2 : ℝ) : ℂ)⁻¹ *
        (ψ (Function.update c q false) + (if c q then (-1 : ℂ) else 1) * ψ (Function.update c q true))
  | .S q => fun c => (if c q then Complex.I else 1) * ψ c

/-- Apply a list of single-qubit Clifford gates in order (head first). -/
noncomputable def applySingleLayer (gs : List SingleCliffordGate) (ψ : State23) : State23 :=
  gs.foldl (fun st g => applySingleGate g st) ψ

/-- Action of a CNOT gate with control `ctrl` and target `targ`. -/
def applyCNOT (ctrl targ : Fin 23) (ψ : State23) : State23 :=
  fun c => ψ (Function.update c targ (xor (c targ) (c ctrl)))

/-- Apply a layer of CNOT gates (pairwise disjoint wires, so order within the layer is immaterial). -/
def applyCNOTLayer (L : List (Fin 23 × Fin 23)) (ψ : State23) : State23 :=
  L.foldl (fun st p => applyCNOT p.1 p.2 st) ψ

/-- A valid two-qubit layer consists of CNOTs on pairwise disjoint pairs of distinct wires. -/
def IsValidCNOTLayer (L : List (Fin 23 × Fin 23)) : Prop :=
  (∀ p ∈ L, p.1 ≠ p.2) ∧ (L.flatMap fun p => [p.1, p.2]).Nodup

/-- Existence of a 5-layer Clifford circuit on 23 qubits with at most 44 CNOTs preparing `|0_G⟩`
up to global phase. -/
theorem statement :
    ∃ (s₀ s₁ s₂ s₃ s₄ s₅ : List SingleCliffordGate)
      (L₁ L₂ L₃ L₄ L₅ : List (Fin 23 × Fin 23))
      (θ : ℂ),
      IsValidCNOTLayer L₁ ∧ IsValidCNOTLayer L₂ ∧ IsValidCNOTLayer L₃ ∧
      IsValidCNOTLayer L₄ ∧ IsValidCNOTLayer L₅ ∧
      L₁.length + L₂.length + L₃.length + L₄.length + L₅.length ≤ 44 ∧
      ‖θ‖ = 1 ∧
      applySingleLayer s₅
        (applyCNOTLayer L₅
          (applySingleLayer s₄
            (applyCNOTLayer L₄
              (applySingleLayer s₃
                (applyCNOTLayer L₃
                  (applySingleLayer s₂
                    (applyCNOTLayer L₂
                      (applySingleLayer s₁
                        (applyCNOTLayer L₁
                          (applySingleLayer s₀ ketZero23)))))))))) =
        fun c => θ * golayLogicalZero c := by
  sorry

end Phys.golay_logical_zero_five_cnot_layers
