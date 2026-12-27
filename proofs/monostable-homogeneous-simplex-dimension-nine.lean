import OMAStatements.S_monostable_homogeneous_simplex_dimension_nine
import Mathlib.Analysis.InnerProductSpace.Dual
import Mathlib.LinearAlgebra.Dimension.Finrank


open scoped BigOperators

namespace DawsonNineProof

open OMA.S_monostable_homogeneous_simplex_dimension_nine (Vec9 centroid IsStableFacet IsMonostable)

abbrev E9 := EuclideanSpace ℝ (Fin 9)

/-! ## Part 1: Sign-magnitude integers and upper-triangular fraction-free Bareiss PD checker -/

inductive SInt where
  | pos : Nat → SInt
  | neg : Nat → SInt

def SInt.toInt : SInt → Int
  | .pos n => (n : Int)
  | .neg n => -(n : Int)

def SInt.add : SInt → SInt → SInt
  | .pos a, .pos b => .pos (a + b)
  | .neg a, .neg b => .neg (a + b)
  | .pos a, .neg b => if Nat.ble b a then .pos (a - b) else .neg (b - a)
  | .neg a, .pos b => if Nat.ble a b then .pos (b - a) else .neg (a - b)

def SInt.sub (x : SInt) : SInt → SInt
  | .pos b => x.add (.neg b)
  | .neg b => x.add (.pos b)

def SInt.mul : SInt → SInt → SInt
  | .pos a, .pos b => .pos (a * b)
  | .neg a, .neg b => .pos (a * b)
  | .pos a, .neg b => .neg (a * b)
  | .neg a, .pos b => .neg (a * b)

def SInt.mulNat (p : Nat) : SInt → SInt
  | .pos a => .pos (p * a)
  | .neg a => .neg (p * a)

def SInt.divExact (d : Nat) : SInt → Option SInt
  | .pos a => if Nat.beq (a % d) 0 then some (.pos (a / d)) else none
  | .neg a => if Nat.beq (a % d) 0 then some (.neg (a / d)) else none

private lemma SInt.add_toInt (x y : SInt) : (x.add y).toInt = x.toInt + y.toInt := by
  cases x <;> cases y <;> simp only [SInt.add]
  · simp only [SInt.toInt]; omega
  · split <;> rename_i h
    · have hle : _ ≤ _ := Nat.le_of_ble_eq_true h
      simp only [SInt.toInt]; omega
    · have hlt : _ < _ := Nat.lt_of_not_le (fun hle => h (Nat.ble_eq_true_of_le hle))
      simp only [SInt.toInt]; omega
  · split <;> rename_i h
    · have hle : _ ≤ _ := Nat.le_of_ble_eq_true h
      simp only [SInt.toInt]; omega
    · have hlt : _ < _ := Nat.lt_of_not_le (fun hle => h (Nat.ble_eq_true_of_le hle))
      simp only [SInt.toInt]; omega
  · simp only [SInt.toInt]; omega

private lemma SInt.sub_toInt (x y : SInt) : (x.sub y).toInt = x.toInt - y.toInt := by
  cases y <;> simp only [SInt.sub, SInt.add_toInt] <;> simp only [SInt.toInt] <;> omega

private lemma SInt.mul_toInt (x y : SInt) : (x.mul y).toInt = x.toInt * y.toInt := by
  cases x <;> cases y <;> simp only [SInt.mul, SInt.toInt, Nat.cast_mul, mul_neg, neg_mul, neg_neg]

private lemma SInt.mulNat_toInt (p : Nat) (x : SInt) : (x.mulNat p).toInt = (p : Int) * x.toInt := by
  cases x <;> simp only [SInt.mulNat, SInt.toInt, Nat.cast_mul, mul_neg]

private lemma SInt.divExact_toInt {d : Nat} {x q : SInt} (h : x.divExact d = some q) :
    (d : Int) * q.toInt = x.toInt := by
  cases x with
  | pos a =>
    simp only [SInt.divExact] at h
    split at h
    · rename_i hm
      have hmod : a % d = 0 := Nat.eq_of_beq_eq_true hm
      cases h
      simp only [SInt.toInt]
      have hdiv : d * (a / d) = a := by have := Nat.div_add_mod a d; omega
      exact_mod_cast hdiv
    · cases h
  | neg a =>
    simp only [SInt.divExact] at h
    split at h
    · rename_i hm
      have hmod : a % d = 0 := Nat.eq_of_beq_eq_true hm
      cases h
      simp only [SInt.toInt]
      have hdiv : d * (a / d) = a := by have := Nat.div_add_mod a d; omega
      have hdivZ : (d : Int) * (a / d : Nat) = (a : Int) := by exact_mod_cast hdiv
      rw [mul_neg, hdivZ]
    · cases h

def stepRow (p prev : Nat) (a_0i : SInt) : List SInt → List SInt → Option (List SInt)
  | [], [] => some []
  | a_ij :: rrest, a_0j :: srest =>
    match ((a_ij.mulNat p).sub (a_0i.mul a_0j)).divExact prev with
    | none => none
    | some v =>
      match stepRow p prev a_0i rrest srest with
      | none => none
      | some tail => some (v :: tail)
  | _, _ => none

def stepRows (p prev : Nat) : List SInt → List (List SInt) → Option (List (List SInt))
  | [], [] => some []
  | a_0i :: r0rest, row :: rows =>
    match stepRow p prev a_0i row (a_0i :: r0rest) with
    | none => none
    | some newRow =>
      match stepRows p prev r0rest rows with
      | none => none
      | some newRows => some (newRow :: newRows)
  | _, _ => none

def bareissUpper : Nat → Nat → List (List SInt) → Bool
  | 0, _, [] => true
  | n + 1, prev, (piv :: r0tail) :: rest =>
    match piv with
    | .pos p =>
      if Nat.beq p 0 then false
      else
        match stepRows p prev r0tail rest with
        | none => false
        | some sub => bareissUpper n p sub
    | .neg _ => false
  | _, _, _ => false

noncomputable def linComb : List SInt → List E9 → E9
  | [], _ => 0
  | _, [] => 0
  | a :: as, y :: ys => (a.toInt : ℝ) • y + linComb as ys

noncomputable def rowDot (x : E9) : List SInt → List E9 → ℝ
  | [], _ => 0
  | _, [] => 0
  | a :: as, y :: ys => (a.toInt : ℝ) * inner ℝ x y + rowDot x as ys

noncomputable def quadUpper : List (List SInt) → List E9 → ℝ
  | [], _ => 0
  | _, [] => 0
  | (diag :: off) :: rows, x :: xs =>
    (diag.toInt : ℝ) * inner ℝ x x + 2 * rowDot x off xs + quadUpper rows xs
  | [] :: rows, _ :: xs => quadUpper rows xs

private lemma inner_linComb_right (x : E9) (as : List SInt) (ys : List E9) :
    inner ℝ x (linComb as ys) = rowDot x as ys := by
  induction as generalizing ys with
  | nil => simp [linComb, rowDot]
  | cons a as ih =>
    cases ys with
    | nil => simp [linComb, rowDot]
    | cons y ys =>
      simp only [linComb, rowDot, inner_add_right, inner_smul_right, ih]

private lemma linComb_eq_zero_of_all_zero (as : List SInt) (ys : List E9)
    (hy : ∀ y ∈ ys, y = 0) : linComb as ys = 0 := by
  induction as generalizing ys with
  | nil => simp [linComb]
  | cons a as ih =>
    cases ys with
    | nil => simp [linComb]
    | cons y ys =>
      simp only [linComb, hy y (by simp), smul_zero, zero_add]
      exact ih ys (fun z hz => hy z (by simp [hz]))

private lemma stepRow_sound (p prev : Nat) (a_0i : SInt) (x : E9) :
    ∀ (row suf newRow : List SInt) (ys : List E9),
      stepRow p prev a_0i row suf = some newRow →
      (prev : ℝ) * rowDot x newRow ys =
        (p : ℝ) * rowDot x row ys - (a_0i.toInt : ℝ) * rowDot x suf ys := by
  intro row
  induction row with
  | nil =>
    intro suf newRow ys h
    cases suf with
    | nil => cases h; simp [rowDot]
    | cons _ _ => simp [stepRow] at h
  | cons a_ij rrest ih =>
    intro suf newRow ys h
    cases suf with
    | nil => simp [stepRow] at h
    | cons a_0j srest =>
      simp only [stepRow] at h
      cases hdiv : ((a_ij.mulNat p).sub (a_0i.mul a_0j)).divExact prev with
      | none => simp [hdiv] at h
      | some v =>
        simp only [hdiv] at h
        cases hrec : stepRow p prev a_0i rrest srest with
        | none => simp [hrec] at h
        | some tail =>
          simp only [hrec, Option.some.injEq] at h
          subst h
          cases ys with
          | nil => simp [rowDot]
          | cons y yrest =>
            simp only [rowDot]
            have h1 := ih srest tail yrest hrec
            have hd := SInt.divExact_toInt hdiv
            rw [SInt.sub_toInt, SInt.mulNat_toInt, SInt.mul_toInt] at hd
            have hdR : (prev : ℝ) * (v.toInt : ℝ) =
                (p : ℝ) * (a_ij.toInt : ℝ) - (a_0i.toInt : ℝ) * (a_0j.toInt : ℝ) := by
              exact_mod_cast hd
            calc (prev : ℝ) * ((v.toInt : ℝ) * inner ℝ x y + rowDot x tail yrest)
                = ((prev : ℝ) * (v.toInt : ℝ)) * inner ℝ x y + (prev : ℝ) * rowDot x tail yrest := by ring
              _ = ((p : ℝ) * (a_ij.toInt : ℝ) - (a_0i.toInt : ℝ) * (a_0j.toInt : ℝ)) * inner ℝ x y +
                  ((p : ℝ) * rowDot x rrest yrest - (a_0i.toInt : ℝ) * rowDot x srest yrest) := by rw [hdR, h1]
              _ = (p : ℝ) * ((a_ij.toInt : ℝ) * inner ℝ x y + rowDot x rrest yrest) -
                  (a_0i.toInt : ℝ) * ((a_0j.toInt : ℝ) * inner ℝ x y + rowDot x srest yrest) := by ring

private lemma stepRows_sound (p prev : Nat) :
    ∀ (r0tail : List SInt) (rest sub : List (List SInt)) (ys : List E9),
      stepRows p prev r0tail rest = some sub →
      ys.length = r0tail.length →
      (prev : ℝ) * quadUpper sub ys =
        (p : ℝ) * quadUpper rest ys - inner ℝ (linComb r0tail ys) (linComb r0tail ys) := by
  intro r0tail
  induction r0tail with
  | nil =>
    intro rest sub ys h hlen
    cases rest with
    | nil =>
      cases h
      cases ys with
      | nil => simp [quadUpper, linComb]
      | cons _ _ => simp at hlen
    | cons _ _ => simp [stepRows] at h
  | cons a_0i r0rest ih =>
    intro rest sub ys h hlen
    cases rest with
    | nil => simp [stepRows] at h
    | cons row rows =>
      cases ys with
      | nil => simp at hlen
      | cons y yrest =>
        simp only [List.length_cons, Nat.succ.injEq] at hlen
        simp only [stepRows] at h
        cases hsr : stepRow p prev a_0i row (a_0i :: r0rest) with
        | none => simp [hsr] at h
        | some newRow =>
          simp only [hsr] at h
          cases hss : stepRows p prev r0rest rows with
          | none => simp [hss] at h
          | some newRows =>
            simp only [hss, Option.some.injEq] at h
            subst h
            cases row with
            | nil => simp [stepRow] at hsr
            | cons d_i off_i =>
              simp only [stepRow] at hsr
              cases hdiv : ((d_i.mulNat p).sub (a_0i.mul a_0i)).divExact prev with
              | none => simp [hdiv] at hsr
              | some nd =>
                simp only [hdiv] at hsr
                cases htail : stepRow p prev a_0i off_i r0rest with
                | none => simp [htail] at hsr
                | some noff =>
                  simp only [htail, Option.some.injEq] at hsr
                  subst hsr
                  have hd := SInt.divExact_toInt hdiv
                  rw [SInt.sub_toInt, SInt.mulNat_toInt, SInt.mul_toInt] at hd
                  have hdR : (prev : ℝ) * (nd.toInt : ℝ) =
                      (p : ℝ) * (d_i.toInt : ℝ) - (a_0i.toInt : ℝ) * (a_0i.toInt : ℝ) := by
                    exact_mod_cast hd
                  have hrow := stepRow_sound p prev a_0i y off_i r0rest noff yrest htail
                  have hih := ih rows newRows yrest hss hlen
                  have h1 : inner ℝ (linComb r0rest yrest) y = rowDot y r0rest yrest := by
                    rw [real_inner_comm, inner_linComb_right]
                  have h2 : inner ℝ y (linComb r0rest yrest) = rowDot y r0rest yrest :=
                    inner_linComb_right y r0rest yrest
                  simp only [quadUpper, linComb, inner_add_left, inner_add_right,
                             inner_smul_left, inner_smul_right, conj_trivial, h1, h2]
                  calc (prev : ℝ) * ((nd.toInt : ℝ) * inner ℝ y y + 2 * rowDot y noff yrest + quadUpper newRows yrest)
                      = ((prev : ℝ) * (nd.toInt : ℝ)) * inner ℝ y y + 2 * ((prev : ℝ) * rowDot y noff yrest) + (prev : ℝ) * quadUpper newRows yrest := by ring
                    _ = ((p : ℝ) * (d_i.toInt : ℝ) - (a_0i.toInt : ℝ) * (a_0i.toInt : ℝ)) * inner ℝ y y +
                        2 * ((p : ℝ) * rowDot y off_i yrest - (a_0i.toInt : ℝ) * rowDot y r0rest yrest) +
                        ((p : ℝ) * quadUpper rows yrest - inner ℝ (linComb r0rest yrest) (linComb r0rest yrest)) := by rw [hdR, hrow, hih]
                    _ = _ := by ring

private lemma stepRows_length {p prev : Nat} {r0tail : List SInt}
    {rest sub : List (List SInt)} (h : stepRows p prev r0tail rest = some sub) :
    r0tail.length = rest.length := by
  induction r0tail generalizing rest sub with
  | nil =>
    cases rest with
    | nil => rfl
    | cons _ _ => simp [stepRows] at h
  | cons a r0 ih =>
    cases rest with
    | nil => simp [stepRows] at h
    | cons row rows =>
      simp only [stepRows] at h
      cases h1 : stepRow p prev a row (a :: r0) with
      | none => simp [h1] at h
      | some nr =>
        simp only [h1] at h
        cases h2 : stepRows p prev r0 rows with
        | none => simp [h2] at h
        | some nrs =>
          simp only [List.length_cons, ih h2]

private lemma bareissUpper_length :
    ∀ {n prev : Nat} {U : List (List SInt)},
      bareissUpper n prev U = true → U.length = n := by
  intro n
  induction n with
  | zero =>
    intro prev U h
    cases U with
    | nil => rfl
    | cons _ _ => simp [bareissUpper] at h
  | succ n ih =>
    intro prev U h
    cases U with
    | nil => simp [bareissUpper] at h
    | cons row0 rest =>
      cases row0 with
      | nil => simp [bareissUpper] at h
      | cons piv r0tail =>
        cases piv with
        | neg _ => simp [bareissUpper] at h
        | pos p =>
          dsimp only [bareissUpper] at h
          split at h
          · cases h
          · cases hs : stepRows p prev r0tail rest with
            | none => rw [hs] at h; cases h
            | some sub =>
              rw [hs] at h
              have hsub := ih h
              have hlen : sub.length = rest.length := by
                clear ih h hsub
                induction r0tail generalizing rest sub with
                | nil => cases rest <;> simp [stepRows] at hs; subst hs; rfl
                | cons a r0 ih2 =>
                  cases rest with
                  | nil => simp [stepRows] at hs
                  | cons r rs =>
                    simp only [stepRows] at hs
                    cases h1 : stepRow p prev a r (a :: r0) with
                    | none => simp [h1] at hs
                    | some nr =>
                      simp only [h1] at hs
                      cases h2 : stepRows p prev r0 rs with
                      | none => simp [h2] at hs
                      | some nrs =>
                        simp only [h2, Option.some.injEq] at hs
                        subst hs
                        simp [ih2 rs nrs h2]
              simp [← hlen, hsub]

private lemma bareissUpper_sound :
    ∀ (n prev : Nat) (U : List (List SInt)) (ys : List E9),
      0 < prev →
      ys.length = n →
      bareissUpper n prev U = true →
      0 ≤ quadUpper U ys ∧ (quadUpper U ys ≤ 0 → ∀ y ∈ ys, y = 0) := by
  intro n
  induction n with
  | zero =>
    intro prev U ys _ hlen h
    cases ys with
    | nil =>
      cases U with
      | nil => exact ⟨by simp [quadUpper], fun _ y hy => by simp at hy⟩
      | cons _ _ => simp [bareissUpper] at h
    | cons _ _ => simp at hlen
  | succ n ih =>
    intro prev U ys hprev hlen h
    cases ys with
    | nil => simp at hlen
    | cons y0 yrest =>
      simp only [List.length_cons, Nat.succ.injEq] at hlen
      cases U with
      | nil => simp [bareissUpper] at h
      | cons row0 rest =>
        cases row0 with
        | nil => simp [bareissUpper] at h
        | cons piv r0tail =>
          cases piv with
          | neg _ => simp [bareissUpper] at h
          | pos p =>
            dsimp only [bareissUpper] at h
            split at h
            · cases h
            · rename_i hp0
              have hp : 0 < p := Nat.pos_of_ne_zero (fun h0 => hp0 (by simp [h0]))
              cases hs : stepRows p prev r0tail rest with
              | none => rw [hs] at h; cases h
              | some sub =>
                rw [hs] at h
                have hr0len : yrest.length = r0tail.length := by
                  have hUlen := bareissUpper_length (n := n + 1) (prev := prev)
                    (U := (SInt.pos p :: r0tail) :: rest) (by dsimp only [bareissUpper]; rw [if_neg hp0, hs]; exact h)
                  simp only [List.length_cons, Nat.succ.injEq] at hUlen
                  rw [stepRows_length hs, hUlen, hlen]
                have hstep := stepRows_sound p prev r0tail rest sub yrest hs hr0len
                have hih := ih p sub yrest hp hlen h
                have hschur :
                    (p : ℝ) * quadUpper ((SInt.pos p :: r0tail) :: rest) (y0 :: yrest) =
                      inner ℝ ((p : ℝ) • y0 + linComb r0tail yrest)
                              ((p : ℝ) • y0 + linComb r0tail yrest) +
                      (prev : ℝ) * quadUpper sub yrest := by
                  have h1 : inner ℝ (linComb r0tail yrest) y0 = rowDot y0 r0tail yrest := by
                    rw [real_inner_comm, inner_linComb_right]
                  have h2 : inner ℝ y0 (linComb r0tail yrest) = rowDot y0 r0tail yrest :=
                    inner_linComb_right y0 r0tail yrest
                  simp only [quadUpper, SInt.toInt, Int.cast_natCast,
                             inner_add_left, inner_add_right,
                             inner_smul_left, inner_smul_right, conj_trivial, h1, h2]
                  linarith [hstep]
                have hpR : (0 : ℝ) < (p : ℝ) := by exact_mod_cast hp
                have hprevR : (0 : ℝ) < (prev : ℝ) := by exact_mod_cast hprev
                have hsq : 0 ≤ inner ℝ ((p : ℝ) • y0 + linComb r0tail yrest)
                                       ((p : ℝ) • y0 + linComb r0tail yrest) :=
                  real_inner_self_nonneg
                have hqnonneg : 0 ≤ quadUpper ((SInt.pos p :: r0tail) :: rest) (y0 :: yrest) := by
                  nlinarith [hih.1]
                refine ⟨hqnonneg, fun hqle => ?_⟩
                have hsub0 : quadUpper sub yrest ≤ 0 := by nlinarith
                have hyrest0 : ∀ y ∈ yrest, y = 0 := hih.2 hsub0
                have hsq0 : inner ℝ ((p : ℝ) • y0 + linComb r0tail yrest)
                                    ((p : ℝ) • y0 + linComb r0tail yrest) = 0 := by
                  nlinarith [hih.1]
                have hv0 : (p : ℝ) • y0 + linComb r0tail yrest = 0 :=
                  inner_self_eq_zero.mp hsq0
                rw [linComb_eq_zero_of_all_zero r0tail yrest hyrest0, add_zero] at hv0
                have hy0 : y0 = 0 := (smul_eq_zero.mp hv0).resolve_left (ne_of_gt hpR)
                intro y hy
                simp only [List.mem_cons] at hy
                rcases hy with rfl | hy
                · exact hy0
                · exact hyrest0 y hy

/-! ## Part 2: Rooted trees, canonical enumeration `genTreesFast`, and completeness -/

inductive RTree where
  | node : List RTree → RTree

mutual
  def RTree.beq : RTree → RTree → Bool
    | .node cs1, .node cs2 => RTree.beqList cs1 cs2
  def RTree.beqList : List RTree → List RTree → Bool
    | [], [] => true
    | c1 :: r1, c2 :: r2 => RTree.beq c1 c2 && RTree.beqList r1 r2
    | _, _ => false
end

private lemma RTree.beq_iff_eq :
    (∀ t1 t2 : RTree, RTree.beq t1 t2 = true ↔ t1 = t2) ∧
    (∀ l1 l2 : List RTree, RTree.beqList l1 l2 = true ↔ l1 = l2) := by
  suffices h : (∀ t1 t2 : RTree, RTree.beq t1 t2 = true ↔ t1 = t2) from
    ⟨h, by
      intro l1
      induction l1 with
      | nil => intro l2; cases l2 <;> simp [RTree.beqList]
      | cons a l1 ih =>
        intro l2
        cases l2 with
        | nil => simp [RTree.beqList]
        | cons b l2 => simp [RTree.beqList, h, ih]⟩
  intro t1
  refine RTree.rec (motive_1 := fun t1 => ∀ t2, RTree.beq t1 t2 = true ↔ t1 = t2)
    (motive_2 := fun l1 => ∀ l2, RTree.beqList l1 l2 = true ↔ l1 = l2) ?_ ?_ ?_ t1
  · intro cs ih t2
    cases t2 with
    | node cs2 => simp [RTree.beq, ih]
  · intro l2; cases l2 <;> simp [RTree.beqList]
  · intro a l1 iha ihl l2
    cases l2 with
    | nil => simp [RTree.beqList]
    | cons b l2 => simp [RTree.beqList, iha, ihl]

instance : DecidableEq RTree := fun t1 t2 =>
  if h : RTree.beq t1 t2 = true then
    isTrue ((RTree.beq_iff_eq.1 t1 t2).mp h)
  else
    isFalse (fun heq => h ((RTree.beq_iff_eq.1 t1 t2).mpr heq))

mutual
  def RTree.size : RTree → Nat
    | .node cs => 1 + RTree.sizeList cs
  def RTree.sizeList : List RTree → Nat
    | [] => 0
    | c :: cs => c.size + RTree.sizeList cs
end

private lemma RTree.size_pos (t : RTree) : 1 ≤ t.size := by
  cases t; simp [RTree.size]

private lemma RTree.sizeList_append (l1 l2 : List RTree) :
    RTree.sizeList (l1 ++ l2) = RTree.sizeList l1 + RTree.sizeList l2 := by
  induction l1 with
  | nil => simp [RTree.sizeList]
  | cons a l1 ih => simp [RTree.sizeList, ih, Nat.add_assoc]

private lemma RTree.sizeList_perm {l1 l2 : List RTree} (h : l1.Perm l2) :
    RTree.sizeList l1 = RTree.sizeList l2 := by
  induction h with
  | nil => rfl
  | cons a _ ih => simp [RTree.sizeList, ih]
  | swap a b l => simp [RTree.sizeList]; omega
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

def pickWithRepGo {α : Type} (recK : List α → List (List α)) : List α → List (List α)
  | [] => []
  | x :: rest => (recK (x :: rest)).map (x :: ·) ++ pickWithRepGo recK rest

def pickWithRep {α : Type} : Nat → List α → List (List α)
  | 0, _ => [[]]
  | k + 1, xs => pickWithRepGo (pickWithRep k) xs

def loopCount (genLower : Nat → List (List RTree)) (treesS : List RTree) (s : Nat) :
    Nat → Nat → Nat → List (List RTree)
  | _, _, 0 => []
  | rem, cnt, fuel + 1 =>
    let used := cnt * (s + 1)
    if used > rem then []
    else
      let here :=
        if cnt == 0 then genLower rem
        else
          let picks := pickWithRep cnt treesS
          let rests := genLower (rem - used)
          picks.flatMap fun p => rests.map (p ++ ·)
      here ++ loopCount genLower treesS s rem (cnt + 1) fuel

def genForestsAux (bySize : Nat → List RTree) : Nat → Nat → List (List RTree)
  | 0, rem => if rem == 0 then [[]] else []
  | s + 1, rem => loopCount (genForestsAux bySize s) (bySize (s + 1)) s rem 0 (rem + 1)

def genTable : Nat → List (List RTree)
  | 0 => []
  | 1 => [[.node []]]
  | n + 1 =>
    let prev := genTable n
    let lookup (s : Nat) : List RTree := prev.getD (n - s) []
    let cur := (genForestsAux lookup n n).map RTree.node
    cur :: prev

def genTreesFast (n : Nat) : List RTree :=
  (genTable n).headD []

private lemma genTable_getD :
    ∀ (n s : Nat), 1 ≤ s → s ≤ n → (genTable n).getD (n - s) [] = genTreesFast s := by
  intro n
  induction n with
  | zero => intro s hs1 hs0; omega
  | succ n ih =>
    intro s hs1 hsn
    cases n with
    | zero =>
      have hs : s = 1 := by omega
      subst hs; rfl
    | succ m =>
      by_cases htop : s = m + 2
      · subst htop; simp [genTreesFast, genTable]
      · have hle : s ≤ m + 1 := by omega
        have hidx : m + 2 - s = (m + 1 - s) + 1 := by omega
        rw [hidx]
        simp only [genTable, List.getD_cons_succ]
        exact ih s hs1 hle

private lemma mem_pickWithRepGo_head {α : Type} (recK : List α → List (List α))
    (x : α) (xs l : List α) (h : l ∈ recK (x :: xs)) :
    (x :: l) ∈ pickWithRepGo recK (x :: xs) := by
  simp only [pickWithRepGo, List.mem_append, List.mem_map]
  exact Or.inl ⟨l, h, rfl⟩

private lemma mem_pickWithRepGo_tail {α : Type} (recK : List α → List (List α))
    (x : α) (xs l : List α) (h : l ∈ pickWithRepGo recK xs) :
    l ∈ pickWithRepGo recK (x :: xs) := by
  simp only [pickWithRepGo, List.mem_append]
  exact Or.inr h

private lemma mem_pickWithRep_cons_self {α : Type} (k : Nat) (x : α) (xs l : List α)
    (h : l ∈ pickWithRep k (x :: xs)) :
    (x :: l) ∈ pickWithRep (k + 1) (x :: xs) :=
  mem_pickWithRepGo_head (pickWithRep k) x xs l h

private lemma mem_pickWithRep_skip {α : Type} (k : Nat) (x : α) (xs l : List α)
    (h : l ∈ pickWithRep k xs) :
    l ∈ pickWithRep k (x :: xs) := by
  cases k with
  | zero => simp [pickWithRep] at h ⊢; exact h
  | succ k => exact mem_pickWithRepGo_tail (pickWithRep k) x xs l h

private lemma mem_pickWithRep_replicate_append {α : Type} (m k : Nat) (x : α) (xs l : List α)
    (h : l ∈ pickWithRep k xs) :
    (List.replicate m x ++ l) ∈ pickWithRep (m + k) (x :: xs) := by
  induction m with
  | zero => simpa using mem_pickWithRep_skip k x xs l h
  | succ m ih =>
    have heq : (m + 1) + k = (m + k) + 1 := by omega
    rw [heq, List.replicate_succ, List.cons_append]
    exact mem_pickWithRep_cons_self (m + k) x xs _ ih

private lemma perm_append_cons {α : Type*} (l1 l2 : List α) (a : α) :
    (l1 ++ a :: l2).Perm (a :: (l1 ++ l2)) := by
  induction l1 with
  | nil => exact List.Perm.refl _
  | cons b l1 ih =>
    exact (List.Perm.cons b ih).trans (List.Perm.swap a b (l1 ++ l2))

private lemma perm_filter_append_filter_not {α : Type*} (p : α → Bool) (l : List α) :
    (l.filter p ++ l.filter (fun x => !p x)).Perm l := by
  induction l with
  | nil => simp
  | cons a l ih =>
    cases hp : p a
    · simp only [List.filter_cons, hp, Bool.not_false, ↓reduceIte]
      exact (perm_append_cons _ _ a).trans (List.Perm.cons a ih)
    · simp only [List.filter_cons, hp, Bool.not_true, ↓reduceIte, List.cons_append]
      exact List.Perm.cons a ih

private lemma exists_perm_mem_pickWithRep {β : Type*} (f : β → RTree) :
    ∀ (pool : List RTree) (l : List β),
      (∀ b ∈ l, f b ∈ pool) →
      ∃ l' : List β, l'.Perm l ∧ l'.map f ∈ pickWithRep l.length pool := by
  intro pool
  induction pool with
  | nil =>
    intro l hl
    cases l with
    | nil => exact ⟨[], List.Perm.refl _, by simp [pickWithRep]⟩
    | cons b _ => exfalso; exact List.not_mem_nil (hl b (by simp))
  | cons x xs ih =>
    intro l hl
    let l_eq := l.filter (fun b => decide (f b = x))
    let l_ne := l.filter (fun b => decide (f b ≠ x))
    have hperm : (l_eq ++ l_ne).Perm l := by
      have h1 := perm_filter_append_filter_not (fun b => decide (f b = x)) l
      have hne : l.filter (fun b => !decide (f b = x)) = l_ne := by
        congr 1; funext b; by_cases h : f b = x <;> simp [h]
      rw [hne] at h1
      exact h1
    have h_ne_mem : ∀ b ∈ l_ne, f b ∈ xs := by
      intro b hb
      simp only [l_ne, List.mem_filter, decide_eq_true_eq] at hb
      have hmem := hl b hb.1
      simp only [List.mem_cons] at hmem
      exact hmem.resolve_left hb.2
    obtain ⟨l_ne', hperm_ne, hpick_ne⟩ := ih l_ne h_ne_mem
    refine ⟨l_eq ++ l_ne', (List.Perm.append_left l_eq hperm_ne).trans hperm, ?_⟩
    have hmap_eq : l_eq.map f = List.replicate l_eq.length x := by
      apply List.eq_replicate_iff.mpr
      refine ⟨by simp, fun t ht => ?_⟩
      simp only [List.mem_map] at ht
      rcases ht with ⟨b, hb, rfl⟩
      simp only [l_eq, List.mem_filter, decide_eq_true_eq] at hb
      exact hb.2
    have hlen : l.length = l_eq.length + l_ne.length := by
      rw [← hperm.length_eq, List.length_append]
    rw [hlen, List.map_append, hmap_eq]
    exact mem_pickWithRep_replicate_append l_eq.length l_ne.length x xs (l_ne'.map f) hpick_ne

private lemma mem_loopCount_of_hit (genLower : Nat → List (List RTree)) (treesS : List RTree)
    (s rem cnt0 fuel cnt : Nat) (p r : List RTree)
    (hcnt0 : cnt0 ≤ cnt) (hfuel : cnt - cnt0 < fuel) (hused : cnt * (s + 1) ≤ rem)
    (hr : r ∈ genLower (rem - cnt * (s + 1)))
    (hp : (cnt = 0 ∧ p = []) ∨ (cnt ≠ 0 ∧ p ∈ pickWithRep cnt treesS)) :
    (p ++ r) ∈ loopCount genLower treesS s rem cnt0 fuel := by
  induction fuel generalizing cnt0 with
  | zero => omega
  | succ fuel ih =>
    simp only [loopCount]
    have hnot : ¬ (cnt0 * (s + 1) > rem) := by
      have : cnt0 * (s + 1) ≤ cnt * (s + 1) := Nat.mul_le_mul_right _ hcnt0
      omega
    rw [if_neg hnot, List.mem_append]
    by_cases heq : cnt0 = cnt
    · subst heq
      left
      rcases hp with ⟨h0, rfl⟩ | ⟨hne, hp⟩
      · subst h0; simpa using hr
      · have hbeq : (cnt0 == 0) = false := by simp [hne]
        rw [if_neg (by simp [hbeq])]
        simp only [List.mem_flatMap, List.mem_map]
        exact ⟨p, hp, r, hr, rfl⟩
    · right
      exact ih (cnt0 + 1) (by omega) (by omega)

inductive LTree where
  | node : E9 → List LTree → LTree

mutual
  def LTree.shape : LTree → RTree
    | .node _ cs => .node (LTree.shapeList cs)
  def LTree.shapeList : List LTree → List RTree
    | [] => []
    | c :: cs => c.shape :: LTree.shapeList cs
end

private lemma LTree.shapeList_eq_map (cs : List LTree) :
    LTree.shapeList cs = cs.map LTree.shape := by
  induction cs with
  | nil => rfl
  | cons c cs ih => simp [LTree.shapeList, ih]

def LTree.val : LTree → E9
  | .node x _ => x

mutual
  def LTree.sum : LTree → E9
    | .node x cs => x + LTree.sumList cs
  def LTree.sumList : List LTree → E9
    | [] => 0
    | c :: cs => c.sum + LTree.sumList cs
end

private lemma LTree.sumList_perm {l1 l2 : List LTree} (h : l1.Perm l2) :
    LTree.sumList l1 = LTree.sumList l2 := by
  induction h with
  | nil => rfl
  | cons a _ ih => simp [LTree.sumList, ih]
  | swap a b l => simp only [LTree.sumList]; abel
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

mutual
  def LTree.Valid : LTree → Prop
    | .node x cs => LTree.ValidList x cs
  def LTree.ValidList (x : E9) : List LTree → Prop
    | [] => True
    | c :: cs => inner ℝ c.val c.val ≤ inner ℝ x c.val ∧ c.Valid ∧ LTree.ValidList x cs
end

private lemma LTree.validList_iff (x : E9) (cs : List LTree) :
    LTree.ValidList x cs ↔ ∀ c ∈ cs, inner ℝ c.val c.val ≤ inner ℝ x c.val ∧ c.Valid := by
  induction cs with
  | nil => simp [LTree.ValidList]
  | cons c cs ih =>
    simp only [LTree.ValidList, List.mem_cons, forall_eq_or_imp, ih]
    tauto

private lemma exists_perm_genForestsAux (bySize : Nat → List RTree) :
    ∀ (s rem : Nat) (cs : List LTree),
      RTree.sizeList (cs.map LTree.shape) = rem →
      (∀ c ∈ cs, c.shape.size ≤ s ∧ c.shape ∈ bySize c.shape.size) →
      ∃ cs' : List LTree, cs'.Perm cs ∧ cs'.map LTree.shape ∈ genForestsAux bySize s rem := by
  intro s
  induction s with
  | zero =>
    intro rem cs hrem hc
    cases cs with
    | nil =>
      simp [RTree.sizeList] at hrem
      subst hrem
      exact ⟨[], List.Perm.refl _, by simp [genForestsAux]⟩
    | cons c _ =>
      have hpos := RTree.size_pos c.shape
      have hle := (hc c (by simp)).1
      omega
  | succ s ih =>
    intro rem cs hrem hc
    let big := cs.filter (fun c => decide (c.shape.size = s + 1))
    let small := cs.filter (fun c => decide (c.shape.size ≠ s + 1))
    have hperm : (big ++ small).Perm cs := by
      have h1 := perm_filter_append_filter_not
        (fun c : LTree => decide (c.shape.size = s + 1)) cs
      have hne : cs.filter (fun c => !decide (c.shape.size = s + 1)) = small := by
        congr 1; funext c; by_cases h : c.shape.size = s + 1 <;> simp [h]
      rw [hne] at h1
      exact h1
    have hbig_size : RTree.sizeList (big.map LTree.shape) = big.length * (s + 1) := by
      have hall : ∀ c ∈ big, c.shape.size = s + 1 := by
        intro c hc'; simp only [big, List.mem_filter, decide_eq_true_eq] at hc'; exact hc'.2
      have hgen : ∀ bl : List LTree, (∀ c ∈ bl, c.shape.size = s + 1) →
          RTree.sizeList (bl.map LTree.shape) = bl.length * (s + 1) := by
        intro bl
        induction bl with
        | nil => intro _; simp [RTree.sizeList]
        | cons c rest ihb =>
          intro hbl
          simp only [List.map_cons, RTree.sizeList, List.length_cons,
                     hbl c (by simp), ihb (fun z hz => hbl z (by simp [hz]))]
          ring
      exact hgen big hall
    have hsum_split : big.length * (s + 1) + RTree.sizeList (small.map LTree.shape) = rem := by
      rw [← hbig_size, ← RTree.sizeList_append, ← List.map_append]
      rw [RTree.sizeList_perm (hperm.map LTree.shape), hrem]
    have hsmall_ok : ∀ c ∈ small, c.shape.size ≤ s ∧ c.shape ∈ bySize c.shape.size := by
      intro c hcm
      simp only [small, List.mem_filter, decide_eq_true_eq] at hcm
      have h := hc c hcm.1
      exact ⟨by omega, h.2⟩
    obtain ⟨small', hps, hms⟩ := ih (rem - big.length * (s + 1)) small (by omega) hsmall_ok
    have hbig_mem : ∀ c ∈ big, c.shape ∈ bySize (s + 1) := by
      intro c hcm
      simp only [big, List.mem_filter, decide_eq_true_eq] at hcm
      have h := (hc c hcm.1).2
      rwa [hcm.2] at h
    obtain ⟨big', hpb, hmb⟩ := exists_perm_mem_pickWithRep LTree.shape (bySize (s + 1)) big hbig_mem
    refine ⟨big' ++ small', (List.Perm.append hpb hps).trans hperm, ?_⟩
    rw [List.map_append]
    simp only [genForestsAux]
    have hused : big.length * (s + 1) ≤ rem := by omega
    have hcnt_lt : big.length < rem + 1 := by
      have : big.length ≤ big.length * (s + 1) := Nat.le_mul_of_pos_right _ (by omega)
      omega
    refine mem_loopCount_of_hit (genForestsAux bySize s) (bySize (s + 1)) s rem 0 (rem + 1)
      big.length (big'.map LTree.shape) (small'.map LTree.shape) (Nat.zero_le _) (by omega) hused hms ?_
    by_cases h0 : big.length = 0
    · left
      have hb'0 : big' = [] := List.eq_nil_of_length_eq_zero (by rw [hpb.length_eq, h0])
      exact ⟨h0, by simp [hb'0]⟩
    · right
      exact ⟨h0, hmb⟩

private lemma exists_canon_ltree :
    ∀ (n : Nat) (T : LTree),
      1 ≤ n → T.shape.size = n → T.Valid →
      ∃ T' : LTree,
        T'.shape ∈ genTreesFast n ∧ T'.shape.size = n ∧ T'.val = T.val ∧ T'.sum = T.sum ∧ T'.Valid := by
  intro n
  induction n using Nat.strong_induction_on with
  | h n ih =>
    intro T hn1 hsz hval
    cases T with
    | node x cs =>
      cases n with
      | zero => omega
      | succ m =>
        cases m with
        | zero =>
          cases cs with
          | nil =>
            exact ⟨.node x [], by simp [genTreesFast, genTable, LTree.shape, LTree.shapeList],
                   by simp [LTree.shape, LTree.shapeList, RTree.size, RTree.sizeList],
                   rfl, rfl, hval⟩
          | cons c _ =>
            simp only [LTree.shape, LTree.shapeList, RTree.size, RTree.sizeList] at hsz
            have := RTree.size_pos c.shape
            omega
        | succ m =>
          have hcs_sum : RTree.sizeList (cs.map LTree.shape) = m + 1 := by
            simp only [LTree.shape, LTree.shapeList_eq_map, RTree.size] at hsz
            omega
          have hvalid_cs := (LTree.validList_iff x cs).mp hval
          have hcs_le : ∀ c ∈ cs, c.shape.size ≤ m + 1 := by
            clear hvalid_cs hsz ih
            intro c hc
            have hle : ∀ l : List LTree, c ∈ l → c.shape.size ≤ RTree.sizeList (l.map LTree.shape) := by
              intro l
              induction l with
              | nil => intro h; simp at h
              | cons a l ih2 =>
                intro h
                simp only [List.mem_cons] at h
                simp only [List.map_cons, RTree.sizeList]
                rcases h with rfl | h
                · omega
                · have := ih2 h; omega
            have := hle cs hc
            omega
          have hcanon_list : ∀ l : List LTree,
              (∀ c ∈ l, c.shape.size ≤ m + 1 ∧ inner ℝ c.val c.val ≤ inner ℝ x c.val ∧ c.Valid) →
              ∃ l' : List LTree,
                RTree.sizeList (l'.map LTree.shape) = RTree.sizeList (l.map LTree.shape) ∧
                LTree.sumList l' = LTree.sumList l ∧
                (∀ c' ∈ l', c'.shape.size ≤ m + 1 ∧
                            c'.shape ∈ genTreesFast c'.shape.size ∧
                            inner ℝ c'.val c'.val ≤ inner ℝ x c'.val ∧ c'.Valid) := by
            intro l
            induction l with
            | nil => intro _; exact ⟨[], rfl, rfl, fun _ h => by simp at h⟩
            | cons c rest ihl =>
              intro hl
              have hc := hl c (by simp)
              have hc_pos := RTree.size_pos c.shape
              obtain ⟨c', hc'mem, hc'sz, hc'val, hc'sum, hc'valid⟩ :=
                ih c.shape.size (by omega) c hc_pos rfl hc.2.2
              obtain ⟨rest', hr'sz, hr'sum, hr'ok⟩ := ihl (fun z hz => hl z (by simp [hz]))
              refine ⟨c' :: rest', ?_, ?_, ?_⟩
              · simp [RTree.sizeList, hc'sz, hr'sz]
              · simp [LTree.sumList, hc'sum, hr'sum]
              · intro z hz
                simp only [List.mem_cons] at hz
                rcases hz with rfl | hz
                · refine ⟨by omega, ?_, ?_, hc'valid⟩
                  · rw [hc'sz]; exact hc'mem
                  · rw [hc'val]; exact hc.2.1
                · exact hr'ok z hz
          obtain ⟨cs1, hcs1_sz, hcs1_sum, hcs1_ok⟩ :=
            hcanon_list cs (fun c hc => ⟨hcs_le c hc, (hvalid_cs c hc).1, (hvalid_cs c hc).2⟩)
          let lookup : Nat → List RTree := fun s => (genTable (m + 1)).getD (m + 1 - s) []
          have hcs1_lookup : ∀ c ∈ cs1, c.shape.size ≤ m + 1 ∧ c.shape ∈ lookup c.shape.size := by
            intro c hc
            have h := hcs1_ok c hc
            refine ⟨h.1, ?_⟩
            simp only [lookup]
            rw [genTable_getD (m + 1) c.shape.size (RTree.size_pos c.shape) h.1]
            exact h.2.1
          obtain ⟨cs2, hperm2, hmem2⟩ :=
            exists_perm_genForestsAux lookup (m + 1) (m + 1) cs1 (by rw [hcs1_sz, hcs_sum]) hcs1_lookup
          refine ⟨.node x cs2, ?_, ?_, rfl, ?_, ?_⟩
          · simp only [genTreesFast, genTable, List.headD_cons, LTree.shape, LTree.shapeList_eq_map,
                       List.mem_map]
            exact ⟨cs2.map LTree.shape, hmem2, rfl⟩
          · simp only [LTree.shape, LTree.shapeList_eq_map, RTree.size]
            rw [RTree.sizeList_perm (hperm2.map LTree.shape), hcs1_sz, hcs_sum]
            omega
          · simp only [LTree.sum]
            rw [LTree.sumList_perm hperm2, hcs1_sum]
          · rw [LTree.Valid, LTree.validList_iff]
            intro c hc
            have h := hcs1_ok c (hperm2.subset hc)
            exact ⟨h.2.2.1, h.2.2.2⟩

/-! ## Part 3: DFS preorder flattening, `toParents`, and `quadUpper (buildUpper ...) ≤ 0` -/

mutual
  def toParentsTree (p nxt : Nat) : RTree → List Nat × Nat
    | .node cs =>
      let (ps1, nxt1) := toParentsList nxt (nxt + 1) cs
      (p :: ps1, nxt1)
  def toParentsList (p nxt : Nat) : List RTree → List Nat × Nat
    | [] => ([], nxt)
    | c :: rest =>
      let (ps1, nxt1) := toParentsTree p nxt c
      let (ps2, nxt2) := toParentsList p nxt1 rest
      (ps1 ++ ps2, nxt2)
end

def toParents : RTree → List Nat
  | .node cs => (toParentsList 0 1 cs).1

mutual
  def LTree.nodes : LTree → List E9
    | .node x cs => x :: LTree.nodesList cs
  def LTree.nodesList : List LTree → List E9
    | [] => []
    | c :: cs => c.nodes ++ LTree.nodesList cs
end

private lemma LTree.nodes_len_and_sum :
    (∀ T : LTree, T.nodes.length = T.shape.size ∧ T.nodes.sum = T.sum ∧ T.nodes.headD 0 = T.val) ∧
    (∀ cs : List LTree, (LTree.nodesList cs).length = RTree.sizeList (LTree.shapeList cs) ∧
                        (LTree.nodesList cs).sum = LTree.sumList cs) := by
  suffices h : ∀ T : LTree, T.nodes.length = T.shape.size ∧ T.nodes.sum = T.sum ∧ T.nodes.headD 0 = T.val from
    ⟨h, by
      intro cs
      induction cs with
      | nil => simp [LTree.nodesList, LTree.shapeList, RTree.sizeList, LTree.sumList]
      | cons c cs ih =>
        have hc := h c
        simp [LTree.nodesList, LTree.shapeList, RTree.sizeList, LTree.sumList, hc.1, hc.2.1, ih.1, ih.2]⟩
  intro T
  refine LTree.rec
    (motive_1 := fun T => T.nodes.length = T.shape.size ∧ T.nodes.sum = T.sum ∧ T.nodes.headD 0 = T.val)
    (motive_2 := fun cs => (LTree.nodesList cs).length = RTree.sizeList (LTree.shapeList cs) ∧
                           (LTree.nodesList cs).sum = LTree.sumList cs) ?_ ?_ ?_ T
  · intro x cs ih
    refine ⟨?_, ?_, rfl⟩
    · simp [LTree.nodes, LTree.shape, RTree.size, ih.1]; omega
    · simp [LTree.nodes, LTree.sum, ih.2]
  · simp [LTree.nodesList, LTree.shapeList, RTree.sizeList, LTree.sumList]
  · intro c cs ihc ihcs
    simp [LTree.nodesList, LTree.shapeList, RTree.sizeList, LTree.sumList, ihc.1, ihc.2.1, ihcs.1, ihcs.2]

private lemma getD_append_left {α : Type*} (l1 l2 : List α) (d : α) {k : Nat} (hk : k < l1.length) :
    (l1 ++ l2).getD k d = l1.getD k d := by
  simp [List.getD_eq_getElem?_getD, List.getElem?_append_left hk]

private lemma getD_append_right {α : Type*} (l1 l2 : List α) (d : α) {k : Nat} (hk : l1.length ≤ k) :
    (l1 ++ l2).getD k d = l2.getD (k - l1.length) d := by
  simp [List.getD_eq_getElem?_getD, List.getElem?_append_right hk]

private lemma toParents_sound :
    (∀ T : LTree, ∀ (pref : List E9) (p : Nat),
      p < pref.length →
      inner ℝ T.val T.val ≤ inner ℝ (pref.getD p 0) T.val →
      T.Valid →
      let res := toParentsTree p pref.length T.shape
      res.2 = pref.length + T.shape.size ∧
      res.1.length = T.shape.size ∧
      ∀ k < T.shape.size,
        res.1.getD k 0 < (pref ++ T.nodes).length ∧
        inner ℝ (T.nodes.getD k 0) (T.nodes.getD k 0) ≤
          inner ℝ ((pref ++ T.nodes).getD (res.1.getD k 0) 0) (T.nodes.getD k 0)) ∧
    (∀ cs : List LTree, ∀ (pref : List E9) (p : Nat),
      p < pref.length →
      LTree.ValidList (pref.getD p 0) cs →
      let res := toParentsList p pref.length (LTree.shapeList cs)
      res.2 = pref.length + RTree.sizeList (LTree.shapeList cs) ∧
      res.1.length = RTree.sizeList (LTree.shapeList cs) ∧
      ∀ k < RTree.sizeList (LTree.shapeList cs),
        res.1.getD k 0 < (pref ++ LTree.nodesList cs).length ∧
        inner ℝ ((LTree.nodesList cs).getD k 0) ((LTree.nodesList cs).getD k 0) ≤
          inner ℝ ((pref ++ LTree.nodesList cs).getD (res.1.getD k 0) 0) ((LTree.nodesList cs).getD k 0)) := by
  suffices h : ∀ T : LTree, ∀ (pref : List E9) (p : Nat),
      p < pref.length →
      inner ℝ T.val T.val ≤ inner ℝ (pref.getD p 0) T.val →
      T.Valid →
      let res := toParentsTree p pref.length T.shape
      res.2 = pref.length + T.shape.size ∧
      res.1.length = T.shape.size ∧
      ∀ k < T.shape.size,
        res.1.getD k 0 < (pref ++ T.nodes).length ∧
        inner ℝ (T.nodes.getD k 0) (T.nodes.getD k 0) ≤
          inner ℝ ((pref ++ T.nodes).getD (res.1.getD k 0) 0) (T.nodes.getD k 0) by
    refine ⟨h, ?_⟩
    intro cs
    induction cs with
    | nil =>
      intro pref p _ _
      simp [toParentsList, LTree.shapeList, RTree.sizeList]
    | cons c rest ih =>
      intro pref p hp hval
      simp only [LTree.ValidList] at hval
      rcases hval with ⟨hc_ineq, hc_val, hrest_val⟩
      have h1 := h c pref p hp hc_ineq hc_val
      have hpref1_len : (pref ++ c.nodes).length = pref.length + c.shape.size := by
        rw [List.length_append, (LTree.nodes_len_and_sum.1 c).1]
      have hp1 : p < (pref ++ c.nodes).length := by omega
      have hgetp : (pref ++ c.nodes).getD p 0 = pref.getD p 0 := getD_append_left pref c.nodes 0 hp
      have h2 := ih (pref ++ c.nodes) p hp1 (by rwa [hgetp])
      simp only [LTree.shapeList, toParentsList, RTree.sizeList, LTree.nodesList]
      set r1 := toParentsTree p pref.length c.shape
      have hr1_2 : r1.2 = (pref ++ c.nodes).length := by rw [hpref1_len]; exact h1.1
      rw [hr1_2]
      set r2 := toParentsList p (pref ++ c.nodes).length (LTree.shapeList rest)
      refine ⟨?_, ?_, ?_⟩
      · rw [h2.1, hpref1_len]; omega
      · rw [List.length_append, h1.2.1, h2.2.1]
      · intro k hk
        by_cases hk1 : k < c.shape.size
        · have hk1_ps : k < r1.1.length := by rw [h1.2.1]; exact hk1
          have hk1_cn : k < c.nodes.length := by rw [(LTree.nodes_len_and_sum.1 c).1]; exact hk1
          have hm1 := h1.2.2 k hk1
          rw [getD_append_left r1.1 r2.1 0 hk1_ps, getD_append_left c.nodes (LTree.nodesList rest) 0 hk1_cn]
          have hlt_all : r1.1.getD k 0 < (pref ++ (c.nodes ++ LTree.nodesList rest)).length := by
            have := hm1.1; simp [List.length_append] at this ⊢; omega
          have heq_app : (pref ++ (c.nodes ++ LTree.nodesList rest)).getD (r1.1.getD k 0) 0 =
              (pref ++ c.nodes).getD (r1.1.getD k 0) 0 := by
            rw [← List.append_assoc]
            exact getD_append_left (pref ++ c.nodes) (LTree.nodesList rest) 0 hm1.1
          rw [heq_app]
          exact ⟨hlt_all, hm1.2⟩
        · have hk2 : k - c.shape.size < RTree.sizeList (LTree.shapeList rest) := by omega
          have hm2 := h2.2.2 (k - c.shape.size) hk2
          have hge_ps : r1.1.length ≤ k := by rw [h1.2.1]; omega
          have hge_cn : c.nodes.length ≤ k := by rw [(LTree.nodes_len_and_sum.1 c).1]; omega
          rw [getD_append_right r1.1 r2.1 0 hge_ps, h1.2.1,
              getD_append_right c.nodes (LTree.nodesList rest) 0 hge_cn, (LTree.nodes_len_and_sum.1 c).1,
              ← List.append_assoc]
          exact hm2
  intro T
  refine LTree.rec
    (motive_1 := fun T => ∀ (pref : List E9) (p : Nat),
      p < pref.length →
      inner ℝ T.val T.val ≤ inner ℝ (pref.getD p 0) T.val →
      T.Valid →
      let res := toParentsTree p pref.length T.shape
      res.2 = pref.length + T.shape.size ∧
      res.1.length = T.shape.size ∧
      ∀ k < T.shape.size,
        res.1.getD k 0 < (pref ++ T.nodes).length ∧
        inner ℝ (T.nodes.getD k 0) (T.nodes.getD k 0) ≤
          inner ℝ ((pref ++ T.nodes).getD (res.1.getD k 0) 0) (T.nodes.getD k 0))
    (motive_2 := fun cs => ∀ (pref : List E9) (p : Nat),
      p < pref.length →
      LTree.ValidList (pref.getD p 0) cs →
      let res := toParentsList p pref.length (LTree.shapeList cs)
      res.2 = pref.length + RTree.sizeList (LTree.shapeList cs) ∧
      res.1.length = RTree.sizeList (LTree.shapeList cs) ∧
      ∀ k < RTree.sizeList (LTree.shapeList cs),
        res.1.getD k 0 < (pref ++ LTree.nodesList cs).length ∧
        inner ℝ ((LTree.nodesList cs).getD k 0) ((LTree.nodesList cs).getD k 0) ≤
          inner ℝ ((pref ++ LTree.nodesList cs).getD (res.1.getD k 0) 0) ((LTree.nodesList cs).getD k 0))
    ?_ ?_ ?_ T
  · intro x cs ih pref p hp hineq hval
    have hpref'_len : (pref ++ [x]).length = pref.length + 1 := by simp
    have hget_x : (pref ++ [x]).getD pref.length 0 = x := by
      rw [getD_append_right pref [x] 0 (le_refl _)]; simp
    have hih := ih (pref ++ [x]) pref.length (by rw [hpref'_len]; omega) (by rw [hget_x]; exact hval)
    simp only [LTree.shape, toParentsTree, RTree.size, LTree.nodes]
    rw [← hpref'_len]
    set r := toParentsList pref.length (pref ++ [x]).length (LTree.shapeList cs)
    refine ⟨?_, ?_, ?_⟩
    · rw [hih.1, hpref'_len]; omega
    · simp [hih.2.1]; omega
    · intro k hk
      cases k with
      | zero =>
        simp only [List.getD_cons_zero]
        have hp_all : p < (pref ++ x :: LTree.nodesList cs).length := by
          simp [List.length_append]; omega
        rw [getD_append_left pref (x :: LTree.nodesList cs) 0 hp]
        exact ⟨hp_all, hineq⟩
      | succ k' =>
        simp only [List.getD_cons_succ]
        have hk' : k' < RTree.sizeList (LTree.shapeList cs) := by omega
        have hm := hih.2.2 k' hk'
        have heq_app : pref ++ x :: LTree.nodesList cs = (pref ++ [x]) ++ LTree.nodesList cs := by simp
        rw [heq_app]
        exact hm
  · intro pref p _ _
    simp [toParentsList, LTree.shapeList, RTree.sizeList]
  · intro c rest ihc ihr pref p hp hval
    simp only [LTree.ValidList] at hval
    rcases hval with ⟨hc_ineq, hc_val, hrest_val⟩
    have h1 := ihc pref p hp hc_ineq hc_val
    have hpref1_len : (pref ++ c.nodes).length = pref.length + c.shape.size := by
      rw [List.length_append, (LTree.nodes_len_and_sum.1 c).1]
    have hp1 : p < (pref ++ c.nodes).length := by omega
    have hgetp : (pref ++ c.nodes).getD p 0 = pref.getD p 0 := getD_append_left pref c.nodes 0 hp
    have h2 := ihr (pref ++ c.nodes) p hp1 (by rwa [hgetp])
    simp only [LTree.shapeList, toParentsList, RTree.sizeList, LTree.nodesList]
    set r1 := toParentsTree p pref.length c.shape
    have hr1_2 : r1.2 = (pref ++ c.nodes).length := by rw [hpref1_len]; exact h1.1
    rw [hr1_2]
    set r2 := toParentsList p (pref ++ c.nodes).length (LTree.shapeList rest)
    refine ⟨?_, ?_, ?_⟩
    · rw [h2.1, hpref1_len]; omega
    · rw [List.length_append, h1.2.1, h2.2.1]
    · intro k hk
      by_cases hk1 : k < c.shape.size
      · have hk1_ps : k < r1.1.length := by rw [h1.2.1]; exact hk1
        have hk1_cn : k < c.nodes.length := by rw [(LTree.nodes_len_and_sum.1 c).1]; exact hk1
        have hm1 := h1.2.2 k hk1
        rw [getD_append_left r1.1 r2.1 0 hk1_ps, getD_append_left c.nodes (LTree.nodesList rest) 0 hk1_cn]
        have hlt_all : r1.1.getD k 0 < (pref ++ (c.nodes ++ LTree.nodesList rest)).length := by
          have := hm1.1; simp [List.length_append] at this ⊢; omega
        have heq_app : (pref ++ (c.nodes ++ LTree.nodesList rest)).getD (r1.1.getD k 0) 0 =
            (pref ++ c.nodes).getD (r1.1.getD k 0) 0 := by
          rw [← List.append_assoc]
          exact getD_append_left (pref ++ c.nodes) (LTree.nodesList rest) 0 hm1.1
        rw [heq_app]
        exact ⟨hlt_all, hm1.2⟩
      · have hk2 : k - c.shape.size < RTree.sizeList (LTree.shapeList rest) := by omega
        have hm2 := h2.2.2 (k - c.shape.size) hk2
        have hge_ps : r1.1.length ≤ k := by rw [h1.2.1]; omega
        have hge_cn : c.nodes.length ≤ k := by rw [(LTree.nodes_len_and_sum.1 c).1]; omega
        rw [getD_append_right r1.1 r2.1 0 hge_ps, h1.2.1,
            getD_append_right c.nodes (LTree.nodesList rest) 0 hge_cn, (LTree.nodes_len_and_sum.1 c).1,
            ← List.append_assoc]
        exact hm2

def zipIdx {α : Type} : Nat → List α → List (Nat × α)
  | _, [] => []
  | i, a :: as => (i, a) :: zipIdx (i + 1) as

def tails {α : Type} : List α → List (List α)
  | [] => []
  | x :: xs => (x :: xs) :: tails xs

def entrySInt (i pi li j pj lj : Nat) : SInt :=
  let posPart :=
    (if Nat.beq i j then li + lj else 0) +
    (if Nat.beq pi 0 then li else 0) +
    (if Nat.beq pj 0 then lj else 0)
  let negPart :=
    (if Nat.beq pi (j + 1) then li else 0) +
    (if Nat.beq pj (i + 1) then lj else 0)
  if Nat.ble negPart posPart then .pos (posPart - negPart) else .neg (negPart - posPart)

def upperOfFn {α : Type} (f : α → α → SInt) (as : List α) : List (List SInt) :=
  (tails as).map fun
    | [] => []
    | a :: rest => (a :: rest).map (f a)

def buildUpper (ps : List Nat) (ls : List Nat) : List (List SInt) :=
  upperOfFn (fun (a b : Nat × Nat × Nat) => entrySInt a.1 a.2.1 a.2.2 b.1 b.2.1 b.2.2)
    (zipIdx 0 (ps.zip ls))

private lemma entrySInt_toInt_real (i pi li j pj lj : Nat) :
    ((entrySInt i pi li j pj lj).toInt : ℝ) =
      (if i = j then (li : ℝ) + (lj : ℝ) else 0) +
      (if pi = 0 then (li : ℝ) else 0) +
      (if pj = 0 then (lj : ℝ) else 0) -
      (if pi = j + 1 then (li : ℝ) else 0) -
      (if pj = i + 1 then (lj : ℝ) else 0) := by
  simp only [entrySInt]
  set posPart := (if Nat.beq i j then li + lj else 0) +
                 (if Nat.beq pi 0 then li else 0) +
                 (if Nat.beq pj 0 then lj else 0)
  set negPart := (if Nat.beq pi (j + 1) then li else 0) +
                 (if Nat.beq pj (i + 1) then lj else 0)
  have hZ : (if Nat.ble negPart posPart then SInt.pos (posPart - negPart)
             else SInt.neg (negPart - posPart)).toInt = (posPart : Int) - (negPart : Int) := by
    split <;> rename_i h
    · have hle : negPart ≤ posPart := Nat.le_of_ble_eq_true h
      simp only [SInt.toInt]; omega
    · have hlt : posPart < negPart := Nat.lt_of_not_le (fun hle => h (Nat.ble_eq_true_of_le hle))
      simp only [SInt.toInt]; omega
  rw [hZ, Int.cast_sub, Int.cast_natCast, Int.cast_natCast]
  simp only [posPart, negPart]
  have h1 : ((if Nat.beq i j then li + lj else 0 : Nat) : ℝ) = if i = j then (li : ℝ) + (lj : ℝ) else 0 := by
    by_cases h : i = j <;> simp [h]
  have h2 : ((if Nat.beq pi 0 then li else 0 : Nat) : ℝ) = if pi = 0 then (li : ℝ) else 0 := by
    by_cases h : pi = 0 <;> simp [h]
  have h3 : ((if Nat.beq pj 0 then lj else 0 : Nat) : ℝ) = if pj = 0 then (lj : ℝ) else 0 := by
    by_cases h : pj = 0 <;> simp [h]
  have h4 : ((if Nat.beq pi (j + 1) then li else 0 : Nat) : ℝ) = if pi = j + 1 then (li : ℝ) else 0 := by
    by_cases h : pi = j + 1 <;> simp [h]
  have h5 : ((if Nat.beq pj (i + 1) then lj else 0 : Nat) : ℝ) = if pj = i + 1 then (lj : ℝ) else 0 := by
    by_cases h : pj = i + 1 <;> simp [h]
  rw [Nat.cast_add, Nat.cast_add, Nat.cast_add, h1, h2, h3, h4, h5]
  ring

private lemma entrySInt_symm (i pi li j pj lj : Nat) :
    (entrySInt i pi li j pj lj).toInt = (entrySInt j pj lj i pi li).toInt := by
  have h1 := entrySInt_toInt_real i pi li j pj lj
  have h2 := entrySInt_toInt_real j pj lj i pi li
  have hR : ((entrySInt i pi li j pj lj).toInt : ℝ) = ((entrySInt j pj lj i pi li).toInt : ℝ) := by
    rw [h1, h2]
    by_cases hij : i = j
    · subst hij; simp only [↓reduceIte]; ring
    · have hji : j ≠ i := Ne.symm hij
      simp only [hij, hji, ↓reduceIte]; ring
  exact_mod_cast hR

private lemma rowDot_map {α : Type} (g : α → SInt) (x : E9) :
    ∀ (as : List α) (ys : List E9),
      rowDot x (as.map g) ys = ((as.zip ys).map fun (a, y) => ((g a).toInt : ℝ) * inner ℝ x y).sum := by
  intro as
  induction as with
  | nil => intro ys; simp [rowDot]
  | cons a as ih =>
    intro ys
    cases ys with
    | nil => simp [rowDot]
    | cons y ys => simp [rowDot, ih]

private lemma list_map_add_sum {β : Type*} (l : List β) (g₁ g₂ : β → ℝ) :
    (l.map fun x => g₁ x + g₂ x).sum = (l.map g₁).sum + (l.map g₂).sum := by
  induction l with
  | nil => simp
  | cons p ps ih => simp only [List.map_cons, List.sum_cons, ih]; ring

private lemma quadUpper_tails {α : Type} (f : α → α → SInt)
    (hf : ∀ a b, (f a b).toInt = (f b a).toInt) :
    ∀ (as : List α) (ys : List E9),
      as.length = ys.length →
      quadUpper (upperOfFn f as) ys =
      ((as.zip ys).map fun (a, x) =>
        ((as.zip ys).map fun (b, y) => ((f a b).toInt : ℝ) * inner ℝ x y).sum).sum := by
  intro as
  induction as with
  | nil =>
    intro ys hlen
    cases ys with
    | nil => simp [upperOfFn, tails, quadUpper]
    | cons _ _ => simp at hlen
  | cons a as ih =>
    intro ys hlen
    cases ys with
    | nil => simp at hlen
    | cons x ys =>
      simp only [List.length_cons, Nat.succ.injEq] at hlen
      have hih := ih ys hlen
      have hstep_eq : upperOfFn f (a :: as) = (f a a :: as.map (f a)) :: upperOfFn f as := rfl
      rw [hstep_eq]
      simp only [quadUpper, rowDot_map]
      rw [hih]
      simp only [List.zip_cons_cons, List.map_cons, List.sum_cons]
      have hcross :
          ((as.zip ys).map fun (b, y) => ((f b a).toInt : ℝ) * inner ℝ y x).sum =
          ((as.zip ys).map fun (b, y) => ((f a b).toInt : ℝ) * inner ℝ x y).sum := by
        congr 1; apply List.map_congr_left
        intro p _
        rcases p with ⟨b, y⟩
        dsimp only
        rw [hf b a, real_inner_comm y x]
      have hsplit := list_map_add_sum (as.zip ys)
        (fun p => ((f p.1 a).toInt : ℝ) * inner ℝ p.2 x)
        (fun p => ((as.zip ys).map fun (c, z) => ((f p.1 c).toInt : ℝ) * inner ℝ p.2 z).sum)
      rw [hsplit, hcross]
      ring

private lemma zipIdx_length {α : Type} (i : Nat) (l : List α) : (zipIdx i l).length = l.length := by
  induction l generalizing i with
  | nil => rfl
  | cons _ _ ih => simp [zipIdx, ih]

private lemma zipIdx_getD {α : Type} (i0 k : Nat) (l : List α) (d : α) (hk : k < l.length) :
    (zipIdx i0 l).getD k (0, d) = (i0 + k, l.getD k d) := by
  induction l generalizing i0 k with
  | nil => simp at hk
  | cons a rest ih =>
    cases k with
    | zero => simp [zipIdx]
    | succ k' =>
      simp only [zipIdx, List.getD_cons_succ]
      have hk' : k' < rest.length := by simp at hk; omega
      rw [ih (i0 + 1) k' hk']
      exact Prod.ext (by omega) rfl

private lemma list_sum_eq_fin_sum {α : Type*} [AddCommMonoid α] (l : List α) (d : α) :
    l.sum = ∑ i : Fin l.length, l.getD i.val d := by
  induction l with
  | nil => simp
  | cons a rest ih =>
    simp only [List.sum_cons, List.length_cons, Fin.sum_univ_succ, Fin.val_zero, Fin.val_succ,
               List.getD_cons_zero, List.getD_cons_succ]
    rw [ih]

private lemma list_map_sum_eq_fin_sum {α β : Type*} [AddCommMonoid β]
    (l : List α) (f : α → β) (d : α) :
    (l.map f).sum = ∑ i : Fin l.length, f (l.getD i.val d) := by
  induction l with
  | nil => simp
  | cons a rest ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Fin.sum_univ_succ, Fin.val_zero,
               Fin.val_succ, List.getD_cons_zero, List.getD_cons_succ]
    rw [ih]

private lemma getD_zip {α β : Type*} (l1 : List α) (l2 : List β) (d1 : α) (d2 : β) (k : Nat)
    (h1 : k < l1.length) (h2 : k < l2.length) :
    (l1.zip l2).getD k (d1, d2) = (l1.getD k d1, l2.getD k d2) := by
  induction l1 generalizing l2 k with
  | nil => simp at h1
  | cons a l1 ih =>
    cases l2 with
    | nil => simp at h2
    | cons b l2 =>
      cases k with
      | zero => simp [List.zip]
      | succ k =>
        simp only [List.zip_cons_cons, List.getD_cons_succ]
        exact ih l2 k (by simpa using h1) (by simpa using h2)

private lemma quadUpper_buildUpper_le_zero
    (x0 : E9) (ys : List E9) (ps ls : List Nat)
    (hys : ys.length = 9) (hps : ps.length = 9) (hls : ls.length = 9)
    (hsum0 : x0 + ys.sum = 0)
    (hedge : ∀ k < 9, ps.getD k 0 < 10 ∧
      inner ℝ (ys.getD k 0) (ys.getD k 0) ≤
        inner ℝ ((x0 :: ys).getD (ps.getD k 0) 0) (ys.getD k 0)) :
    quadUpper (buildUpper ps ls) ys ≤ 0 := by
  let pls := zipIdx 0 (ps.zip ls)
  have hpls_len : pls.length = 9 := by
    simp [pls, zipIdx_length, List.length_zip, hps, hls]
  have hq := quadUpper_tails
    (fun (a b : Nat × Nat × Nat) => entrySInt a.1 a.2.1 a.2.2 b.1 b.2.1 b.2.2)
    (fun a b => entrySInt_symm a.1 a.2.1 a.2.2 b.1 b.2.1 b.2.2)
    pls ys (by rw [hpls_len, hys])
  change quadUpper (upperOfFn (fun (a b : Nat × Nat × Nat) => entrySInt a.1 a.2.1 a.2.2 b.1 b.2.1 b.2.2) pls) ys ≤ 0
  rw [hq]
  have hzip_len : (pls.zip ys).length = 9 := by simp [List.length_zip, hpls_len, hys]
  have hzip_get : ∀ k < 9, (pls.zip ys).getD k ((0, 0, 0), 0) =
      ((k, ps.getD k 0, ls.getD k 0), ys.getD k 0) := by
    intro k hk
    have h1 : k < pls.length := by omega
    have h2 : k < ys.length := by omega
    rw [getD_zip pls ys (0, 0, 0) 0 k h1 h2]
    have hpl : pls.getD k (0, 0, 0) = (k, ps.getD k 0, ls.getD k 0) := by
      have hzk : k < (ps.zip ls).length := by simp [List.length_zip, hps, hls]; omega
      have hz := zipIdx_getD 0 k (ps.zip ls) (0, 0) hzk
      simp only [Nat.zero_add] at hz
      have hpl2 : (ps.zip ls).getD k (0, 0) = (ps.getD k 0, ls.getD k 0) :=
        getD_zip ps ls 0 0 k (by omega) (by omega)
      rw [hpl2] at hz
      exact hz
    rw [hpl]
  -- Convert nested list sums to Fin 9 sums
  rw [list_map_sum_eq_fin_sum (pls.zip ys) _ ((0, 0, 0), 0)]
  have hrew :
      (∑ i : Fin (pls.zip ys).length,
        ((pls.zip ys).map fun (b, y) =>
          ((entrySInt ((pls.zip ys).getD i.val ((0, 0, 0), 0)).1.1
                      ((pls.zip ys).getD i.val ((0, 0, 0), 0)).1.2.1
                      ((pls.zip ys).getD i.val ((0, 0, 0), 0)).1.2.2
                      b.1 b.2.1 b.2.2).toInt : ℝ) *
          inner ℝ ((pls.zip ys).getD i.val ((0, 0, 0), 0)).2 y).sum) =
      ∑ i : Fin 9, ∑ j : Fin 9,
        ((entrySInt i.val (ps.getD i.val 0) (ls.getD i.val 0)
                    j.val (ps.getD j.val 0) (ls.getD j.val 0)).toInt : ℝ) *
        inner ℝ (ys.getD i.val 0) (ys.getD j.val 0) := by
    refine Finset.sum_bij (fun i _ => ⟨i.val, by omega⟩) (fun _ _ => Finset.mem_univ _)
      (fun a₁ a₂ _ _ h => Fin.ext (by simpa using congrArg Fin.val h))
      (fun b _ => ⟨⟨b.val, by omega⟩, Finset.mem_univ _, Fin.ext rfl⟩) ?_
    intro i _
    rw [list_map_sum_eq_fin_sum (pls.zip ys) _ ((0, 0, 0), 0)]
    refine Finset.sum_bij (fun j _ => ⟨j.val, by omega⟩) (fun _ _ => Finset.mem_univ _)
      (fun a₁ a₂ _ _ h => Fin.ext (by simpa using congrArg Fin.val h))
      (fun b _ => ⟨⟨b.val, by omega⟩, Finset.mem_univ _, Fin.ext rfl⟩) ?_
    intro j _
    rw [hzip_get i.val (by omega), hzip_get j.val (by omega)]
  rw [hrew]
  -- Expand entrySInt_toInt_real and collapse the 5 terms!
  have hys_sum : ∑ j : Fin 9, ys.getD j.val 0 = -x0 := by
    have hs := list_sum_eq_fin_sum ys 0
    have hys' : ∑ j : Fin 9, ys.getD j.val 0 = ys.sum := by
      rw [hs]
      refine Finset.sum_bij (fun j _ => ⟨j.val, by omega⟩) (fun _ _ => Finset.mem_univ _)
        (fun a₁ a₂ _ _ h => Fin.ext (by simpa using congrArg Fin.val h))
        (fun b _ => ⟨⟨b.val, by omega⟩, Finset.mem_univ _, Fin.ext rfl⟩) (fun _ _ => rfl)
    rw [hys']
    exact eq_neg_of_add_eq_zero_right hsum0
  have hcollapse :
      (∑ i : Fin 9, ∑ j : Fin 9,
        ((entrySInt i.val (ps.getD i.val 0) (ls.getD i.val 0)
                    j.val (ps.getD j.val 0) (ls.getD j.val 0)).toInt : ℝ) *
        inner ℝ (ys.getD i.val 0) (ys.getD j.val 0)) =
      2 * ∑ i : Fin 9, (ls.getD i.val 0 : ℝ) *
        (inner ℝ (ys.getD i.val 0) (ys.getD i.val 0) -
         inner ℝ ((x0 :: ys).getD (ps.getD i.val 0) 0) (ys.getD i.val 0)) := by
    have hterm : ∀ i j : Fin 9,
        ((entrySInt i.val (ps.getD i.val 0) (ls.getD i.val 0)
                    j.val (ps.getD j.val 0) (ls.getD j.val 0)).toInt : ℝ) *
        inner ℝ (ys.getD i.val 0) (ys.getD j.val 0) =
        (if i = j then 2 * (ls.getD i.val 0 : ℝ) * inner ℝ (ys.getD i.val 0) (ys.getD j.val 0) else 0) +
        (if ps.getD i.val 0 = 0 then (ls.getD i.val 0 : ℝ) * inner ℝ (ys.getD i.val 0) (ys.getD j.val 0) else 0) +
        (if ps.getD j.val 0 = 0 then (ls.getD j.val 0 : ℝ) * inner ℝ (ys.getD i.val 0) (ys.getD j.val 0) else 0) -
        (if ps.getD i.val 0 = j.val + 1 then (ls.getD i.val 0 : ℝ) * inner ℝ (ys.getD i.val 0) (ys.getD j.val 0) else 0) -
        (if ps.getD j.val 0 = i.val + 1 then (ls.getD j.val 0 : ℝ) * inner ℝ (ys.getD i.val 0) (ys.getD j.val 0) else 0) := by
      intro i j
      rw [entrySInt_toInt_real]
      have hij : (i.val = j.val) ↔ (i = j) := Fin.ext_iff.symm
      simp only [hij]
      by_cases heq : i = j
      · subst heq; split_ifs <;> ring
      · split_ifs <;> ring
    simp_rw [hterm, Finset.sum_sub_distrib, Finset.sum_add_distrib]
    -- Term 1: diagonal
    have t1 : (∑ i : Fin 9, ∑ j : Fin 9,
        if i = j then 2 * (ls.getD i.val 0 : ℝ) * inner ℝ (ys.getD i.val 0) (ys.getD j.val 0) else 0) =
        2 * ∑ i : Fin 9, (ls.getD i.val 0 : ℝ) * inner ℝ (ys.getD i.val 0) (ys.getD i.val 0) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp [Finset.sum_ite_eq, mul_assoc]
    -- Term 2: pi = 0
    have t2 : (∑ i : Fin 9, ∑ j : Fin 9,
        if ps.getD i.val 0 = 0 then (ls.getD i.val 0 : ℝ) * inner ℝ (ys.getD i.val 0) (ys.getD j.val 0) else 0) =
        ∑ i : Fin 9, if ps.getD i.val 0 = 0 then -(ls.getD i.val 0 : ℝ) * inner ℝ x0 (ys.getD i.val 0) else 0 := by
      refine Finset.sum_congr rfl fun i _ => ?_
      by_cases h0 : ps.getD i.val 0 = 0
      · simp only [h0, ↓reduceIte, ← Finset.mul_sum, ← inner_sum, hys_sum, inner_neg_right,
                   real_inner_comm (ys.getD i.val 0) x0]
        ring
      · simp only [h0, ↓reduceIte, Finset.sum_const_zero]
    -- Term 3: pj = 0 (swap sum order!)
    have t3 : (∑ i : Fin 9, ∑ j : Fin 9,
        if ps.getD j.val 0 = 0 then (ls.getD j.val 0 : ℝ) * inner ℝ (ys.getD i.val 0) (ys.getD j.val 0) else 0) =
        ∑ j : Fin 9, if ps.getD j.val 0 = 0 then -(ls.getD j.val 0 : ℝ) * inner ℝ x0 (ys.getD j.val 0) else 0 := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => ?_
      by_cases h0 : ps.getD j.val 0 = 0
      · simp only [h0, ↓reduceIte, ← Finset.mul_sum, ← sum_inner, hys_sum, inner_neg_left]
        ring
      · simp only [h0, ↓reduceIte, Finset.sum_const_zero]
    -- Term 4: pi = j + 1
    have t4 : (∑ i : Fin 9, ∑ j : Fin 9,
        if ps.getD i.val 0 = j.val + 1 then (ls.getD i.val 0 : ℝ) * inner ℝ (ys.getD i.val 0) (ys.getD j.val 0) else 0) =
        ∑ i : Fin 9, if ps.getD i.val 0 ≠ 0 then
          (ls.getD i.val 0 : ℝ) * inner ℝ ((x0 :: ys).getD (ps.getD i.val 0) 0) (ys.getD i.val 0) else 0 := by
      refine Finset.sum_congr rfl fun i _ => ?_
      have hpi_lt : ps.getD i.val 0 < 10 := (hedge i.val i.isLt).1
      by_cases h0 : ps.getD i.val 0 = 0
      · simp only [h0, ne_eq, not_true_eq_false, ↓reduceIte]
        exact Finset.sum_eq_zero fun x _ => if_neg (by omega)
      · simp only [h0, ne_eq, not_false_eq_true, ↓reduceIte]
        have hpos : 0 < ps.getD i.val 0 := Nat.pos_of_ne_zero h0
        let j0 : Fin 9 := ⟨ps.getD i.val 0 - 1, by omega⟩
        have hj0 : j0.val = ps.getD i.val 0 - 1 := rfl
        have hiff : ∀ j : Fin 9, (ps.getD i.val 0 = j.val + 1) ↔ (j = j0) := by
          intro j; constructor
          · intro h; exact Fin.ext (by omega)
          · intro h; subst h; omega
        simp_rw [hiff, Finset.sum_ite_eq']
        simp only [Finset.mem_univ, ↓reduceIte]
        have hget : (x0 :: ys).getD (ps.getD i.val 0) 0 = ys.getD j0.val 0 := by
          cases hp : ps.getD i.val 0 with
          | zero => omega
          | succ m =>
            have hm : j0.val = m := by omega
            rw [hm, List.getD_cons_succ]
        rw [hget, real_inner_comm]
    -- Term 5: pj = i + 1 (swap sum order!)
    have t5 : (∑ i : Fin 9, ∑ j : Fin 9,
        if ps.getD j.val 0 = i.val + 1 then (ls.getD j.val 0 : ℝ) * inner ℝ (ys.getD i.val 0) (ys.getD j.val 0) else 0) =
        ∑ j : Fin 9, if ps.getD j.val 0 ≠ 0 then
          (ls.getD j.val 0 : ℝ) * inner ℝ ((x0 :: ys).getD (ps.getD j.val 0) 0) (ys.getD j.val 0) else 0 := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => ?_
      have hpj_lt : ps.getD j.val 0 < 10 := (hedge j.val j.isLt).1
      by_cases h0 : ps.getD j.val 0 = 0
      · simp only [h0, ne_eq, not_true_eq_false, ↓reduceIte]
        exact Finset.sum_eq_zero fun x _ => if_neg (by omega)
      · simp only [h0, ne_eq, not_false_eq_true, ↓reduceIte]
        let i0 : Fin 9 := ⟨ps.getD j.val 0 - 1, by omega⟩
        have hi0 : i0.val = ps.getD j.val 0 - 1 := rfl
        have hiff : ∀ i : Fin 9, (ps.getD j.val 0 = i.val + 1) ↔ (i = i0) := by
          intro i; constructor
          · intro h; exact Fin.ext (by omega)
          · intro h; subst h; omega
        simp_rw [hiff, Finset.sum_ite_eq']
        simp only [Finset.mem_univ, ↓reduceIte]
        have hget : (x0 :: ys).getD (ps.getD j.val 0) 0 = ys.getD i0.val 0 := by
          cases hp : ps.getD j.val 0 with
          | zero => omega
          | succ m =>
            have hm : i0.val = m := by omega
            rw [hm, List.getD_cons_succ]
        rw [hget]
    rw [t1, t2, t3, t4, t5]
    have hcomb :
        (∑ i : Fin 9, if ps.getD i.val 0 = 0 then -(ls.getD i.val 0 : ℝ) * inner ℝ x0 (ys.getD i.val 0) else 0) -
        (∑ i : Fin 9, if ps.getD i.val 0 ≠ 0 then (ls.getD i.val 0 : ℝ) * inner ℝ ((x0 :: ys).getD (ps.getD i.val 0) 0) (ys.getD i.val 0) else 0) =
        -(∑ i : Fin 9, (ls.getD i.val 0 : ℝ) * inner ℝ ((x0 :: ys).getD (ps.getD i.val 0) 0) (ys.getD i.val 0)) := by
      rw [← Finset.sum_sub_distrib, ← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      by_cases h0 : ps.getD i.val 0 = 0
      · simp only [h0, ne_eq, not_true_eq_false, ↓reduceIte, List.getD_cons_zero]
        ring
      · simp only [h0, ne_eq, not_false_eq_true, ↓reduceIte]
        ring
    have hdist :
        2 * ∑ i : Fin 9, (ls.getD i.val 0 : ℝ) *
          (inner ℝ (ys.getD i.val 0) (ys.getD i.val 0) -
           inner ℝ ((x0 :: ys).getD (ps.getD i.val 0) 0) (ys.getD i.val 0)) =
        2 * (∑ i : Fin 9, (ls.getD i.val 0 : ℝ) * inner ℝ (ys.getD i.val 0) (ys.getD i.val 0)) -
        2 * (∑ i : Fin 9, (ls.getD i.val 0 : ℝ) * inner ℝ ((x0 :: ys).getD (ps.getD i.val 0) 0) (ys.getD i.val 0)) := by
      simp_rw [mul_sub, Finset.sum_sub_distrib]; ring
    linarith
  rw [hcollapse]
  have hsum_nonpos : ∑ i : Fin 9, (ls.getD i.val 0 : ℝ) *
      (inner ℝ (ys.getD i.val 0) (ys.getD i.val 0) -
       inner ℝ ((x0 :: ys).getD (ps.getD i.val 0) 0) (ys.getD i.val 0)) ≤ 0 := by
    refine Finset.sum_nonpos fun i _ => ?_
    have hl_nn : (0 : ℝ) ≤ (ls.getD i.val 0 : ℝ) := Nat.cast_nonneg _
    have hdiff : inner ℝ (ys.getD i.val 0) (ys.getD i.val 0) -
        inner ℝ ((x0 :: ys).getD (ps.getD i.val 0) 0) (ys.getD i.val 0) ≤ 0 :=
      sub_nonpos.mpr (hedge i.val i.isLt).2
    exact mul_nonpos_of_nonneg_of_nonpos hl_nn hdiff
  linarith

/-! ## Part 4: From a monostable homogeneous 9-simplex to a valid size-10 `LTree` -/

private instance instNonemptyNeFin10 (k : Fin 10) : Nonempty {i : Fin 10 // i ≠ k} :=
  if h : k = 0 then ⟨⟨1, by rw [h]; decide⟩⟩ else ⟨⟨0, Ne.symm h⟩⟩

private lemma exists_dual_normals (v : Fin 10 → E9) (hv : AffineIndependent ℝ v) :
    ∃ u : Fin 10 → E9,
      (∀ k i : Fin 10, i ≠ k → inner ℝ (u k) (v i - centroid v) = 1) ∧
      (∀ k : Fin 10, inner ℝ (u k) (v k - centroid v) = -9) ∧
      (∑ k : Fin 10, u k = 0) ∧
      (∀ c : Fin 10 → ℝ, (∑ k : Fin 10, c k • u k = 0) → ∀ i j : Fin 10, c i = c j) := by
  let G := centroid v
  let w : Fin 10 → E9 := fun i => v i - G
  have hcard10 : (Finset.univ : Finset (Fin 10)).card = 10 := by simp
  have hw_sum : ∑ i : Fin 10, w i = 0 := by
    have h1 : ∑ _i : Fin 10, G = (10 : ℝ) • G := by
      calc ∑ _i : Fin 10, G = ∑ _i : Fin 10, (1 : ℝ) • G := by simp
        _ = (∑ _i : Fin 10, (1 : ℝ)) • G := by rw [← Finset.sum_smul]
        _ = (10 : ℝ) • G := by simp
    rw [show ∑ i : Fin 10, w i = (∑ i : Fin 10, v i) - ∑ _i : Fin 10, G from Finset.sum_sub_distrib _ _]
    rw [h1]
    simp only [G, centroid, smul_smul]
    norm_num
  have hw_li : ∀ k : Fin 10, LinearIndependent ℝ (fun i : {i : Fin 10 // i ≠ k} => w i.1) := by
    intro k
    have haff := (affineIndependent_iff_linearIndependent_vsub ℝ v k).mp hv
    rw [Fintype.linearIndependent_iff] at haff ⊢
    intro c hc
    have hw_eq : ∀ i : {i : Fin 10 // i ≠ k},
        w i.1 = (v i.1 - v k) - (1 / 10 : ℝ) • ∑ j : {j : Fin 10 // j ≠ k}, (v j.1 - v k) := by
      intro i
      have hsum_vk : ∑ j : Fin 10, (v j - v k) = ∑ j : {j : Fin 10 // j ≠ k}, (v j.1 - v k) := by
        have hsub : ∑ j ∈ Finset.univ.erase k, (v j - v k) =
            ∑ j : {j : Fin 10 // j ≠ k}, (v j.1 - v k) :=
          Finset.sum_subtype (Finset.univ.erase k) (fun _ => by simp) (fun j => v j - v k)
        rw [← hsub, Finset.sum_erase_eq_sub (Finset.mem_univ k)]
        simp
      have hG : v k - G = -((1 / 10 : ℝ) • ∑ j : Fin 10, (v j - v k)) := by
        have hconst : ∑ _j : Fin 10, v k = (10 : ℝ) • v k := by
          calc ∑ _j : Fin 10, v k = ∑ _j : Fin 10, (1 : ℝ) • v k := by simp
            _ = (∑ _j : Fin 10, (1 : ℝ)) • v k := by rw [← Finset.sum_smul]
            _ = (10 : ℝ) • v k := by simp
        have h1 : ∑ j : Fin 10, (v j - v k) = (∑ j : Fin 10, v j) - (10 : ℝ) • v k := by
          rw [Finset.sum_sub_distrib, hconst]
        rw [h1, smul_sub, smul_smul]
        have h10' : (1 / 10 : ℝ) * (10 : ℝ) = 1 := by norm_num
        rw [h10', one_smul]
        simp only [G, centroid]
        abel
      calc w i.1 = (v i.1 - v k) + (v k - G) := by simp only [w]; abel
        _ = (v i.1 - v k) - (1 / 10 : ℝ) • ∑ j : {j : Fin 10 // j ≠ k}, (v j.1 - v k) := by
          rw [hG, hsum_vk]; abel
    have hlin : ∑ i : {i : Fin 10 // i ≠ k},
        (c i - (1 / 10 : ℝ) * ∑ m : {m : Fin 10 // m ≠ k}, c m) • (v i.1 -ᵥ v k) = 0 := by
      have h1 : ∑ i : {i : Fin 10 // i ≠ k}, c i • w i.1 =
          ∑ i : {i : Fin 10 // i ≠ k},
            (c i - (1 / 10 : ℝ) * ∑ m : {m : Fin 10 // m ≠ k}, c m) • (v i.1 - v k) := by
        have hL : ∑ i : {i : Fin 10 // i ≠ k}, c i • w i.1 =
            (∑ i : {i : Fin 10 // i ≠ k}, c i • (v i.1 - v k)) -
            (∑ i : {i : Fin 10 // i ≠ k}, c i • ((1 / 10 : ℝ) • ∑ j : {j : Fin 10 // j ≠ k}, (v j.1 - v k))) := by
          rw [← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [hw_eq i, smul_sub]
        have hR : ∑ i : {i : Fin 10 // i ≠ k},
              (c i - (1 / 10 : ℝ) * ∑ m : {m : Fin 10 // m ≠ k}, c m) • (v i.1 - v k) =
            (∑ i : {i : Fin 10 // i ≠ k}, c i • (v i.1 - v k)) -
            (∑ i : {i : Fin 10 // i ≠ k}, ((1 / 10 : ℝ) * ∑ m : {m : Fin 10 // m ≠ k}, c m) • (v i.1 - v k)) := by
          rw [← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl fun i _ => sub_smul _ _ _
        rw [hL, hR]
        congr 1
        rw [← Finset.sum_smul, smul_smul, mul_comm, Finset.smul_sum]
      simpa [vsub_eq_sub, h1] using hc
    have hcoeff := haff (fun i => c i - (1 / 10 : ℝ) * ∑ m : {m : Fin 10 // m ≠ k}, c m) hlin
    have hsum_c : ∑ m : {m : Fin 10 // m ≠ k}, c m = 0 := by
      have hcard : Fintype.card {i : Fin 10 // i ≠ k} = 9 := by
        simp [Fintype.card_subtype_compl]
      have htot : ∑ i : {i : Fin 10 // i ≠ k},
          (c i - (1 / 10 : ℝ) * ∑ m : {m : Fin 10 // m ≠ k}, c m) = 0 :=
        Finset.sum_eq_zero (fun i _ => hcoeff i)
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, hcard, nsmul_eq_mul] at htot
      linarith
    intro i
    have hi := hcoeff i
    rw [hsum_c] at hi
    linarith
  -- Construct u k via basis + Riesz dual
  have hcard : ∀ k : Fin 10, Fintype.card {i : Fin 10 // i ≠ k} = Module.finrank ℝ E9 := by
    intro k
    rw [finrank_euclideanSpace_fin, Fintype.card_subtype_compl, Fintype.card_fin]
    norm_num
  let B : ∀ k : Fin 10, Module.Basis {i : Fin 10 // i ≠ k} ℝ E9 :=
    fun k => basisOfLinearIndependentOfCardEqFinrank (hw_li k) (hcard k)
  let u : Fin 10 → E9 := fun k =>
    (InnerProductSpace.toDual ℝ E9).symm ((B k).constr ℝ (fun _ => (1 : ℝ))).toContinuousLinearMap
  have hu_ne : ∀ k i : Fin 10, i ≠ k → inner ℝ (u k) (w i) = 1 := by
    intro k i hik
    change (InnerProductSpace.toDual ℝ E9 (u k)) (w i) = 1
    simp only [u, LinearIsometryEquiv.apply_symm_apply, LinearMap.coe_toContinuousLinearMap']
    have hBi : B k ⟨i, hik⟩ = w i :=
      congrFun (coe_basisOfLinearIndependentOfCardEqFinrank (hw_li k) (hcard k)) ⟨i, hik⟩
    rw [← hBi, Module.Basis.constr_basis]
  have hu_eq : ∀ k : Fin 10, inner ℝ (u k) (w k) = -9 := by
    intro k
    have hwk : w k = - ∑ i ∈ Finset.univ.erase k, w i := by
      have h := Finset.add_sum_erase Finset.univ w (Finset.mem_univ k)
      rw [hw_sum] at h
      exact eq_neg_of_add_eq_zero_left h
    rw [hwk, inner_neg_right, inner_sum]
    have hsum9 : ∑ i ∈ Finset.univ.erase k, inner ℝ (u k) (w i) = 9 := by
      have hcongr : ∑ i ∈ Finset.univ.erase k, inner ℝ (u k) (w i) =
          ∑ _i ∈ Finset.univ.erase k, (1 : ℝ) :=
        Finset.sum_congr rfl (fun i hi => hu_ne k i (Finset.ne_of_mem_erase hi))
      rw [hcongr, Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ k),
          Finset.card_univ, Fintype.card_fin]
      norm_num
    rw [hsum9]
  have hu_sum : ∑ k : Fin 10, u k = 0 := by
    -- Show inner (∑ k, u k) z = 0 for all z via basis B 0
    have hzero : ∀ z : E9, inner ℝ (∑ k : Fin 10, u k) z = 0 := by
      intro z
      rw [← (B 0).sum_repr z, inner_sum]
      refine Finset.sum_eq_zero fun i _ => ?_
      rw [inner_smul_right, sum_inner]
      have hBi : B 0 i = w i.1 :=
        congrFun (coe_basisOfLinearIndependentOfCardEqFinrank (hw_li 0) (hcard 0)) i
      rw [hBi]
      have hs : ∑ k : Fin 10, inner ℝ (u k) (w i.1) = 0 := by
        rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ i.1), hu_eq i.1]
        have h9 : ∑ k ∈ Finset.univ.erase i.1, inner ℝ (u k) (w i.1) = 9 := by
          have hc : ∑ k ∈ Finset.univ.erase i.1, inner ℝ (u k) (w i.1) =
              ∑ _k ∈ Finset.univ.erase i.1, (1 : ℝ) :=
            Finset.sum_congr rfl (fun k hk => hu_ne k i.1 (Ne.symm (Finset.ne_of_mem_erase hk)))
          rw [hc, Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ i.1),
              Finset.card_univ, Fintype.card_fin]
          norm_num
        linarith
      rw [hs, mul_zero]
    exact inner_self_eq_zero.mp (hzero (∑ k : Fin 10, u k))
  have hu_dep : ∀ c : Fin 10 → ℝ, (∑ k : Fin 10, c k • u k = 0) → ∀ i j : Fin 10, c i = c j := by
    intro c hc
    have hval : ∀ j : Fin 10, (∑ k : Fin 10, c k) = 10 * c j := by
      intro j
      have h0 : inner ℝ (∑ k : Fin 10, c k • u k) (w j) = 0 := by rw [hc, inner_zero_left]
      rw [sum_inner] at h0
      simp_rw [inner_smul_left, conj_trivial] at h0
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ j), hu_eq j] at h0
      have hrest : ∑ k ∈ Finset.univ.erase j, c k * inner ℝ (u k) (w j) =
          ∑ k ∈ Finset.univ.erase j, c k := by
        refine Finset.sum_congr rfl fun k hk => ?_
        rw [hu_ne k j (Ne.symm (Finset.ne_of_mem_erase hk)), mul_one]
      rw [hrest] at h0
      have htot := Finset.add_sum_erase Finset.univ c (Finset.mem_univ j)
      linarith
    intro i j
    have hi := hval i
    have hj := hval j
    linarith
  exact ⟨u, hu_ne, hu_eq, hu_sum, hu_dep⟩

private def childrenOf (p : Fin 10 → Fin 10) (k0 r : Fin 10) : List (Fin 10) :=
  (List.finRange 10).filter (fun i => decide (i ≠ k0 ∧ p i = r))

private def buildTree (u : Fin 10 → E9) (p : Fin 10 → Fin 10) (k0 : Fin 10) :
    Nat → Fin 10 → LTree
  | 0, r => .node (u r) []
  | f + 1, r => .node (u r) ((childrenOf p k0 r).map (buildTree u p k0 f))

private def reaches (p : Fin 10 → Fin 10) (k0 : Fin 10) :
    Nat → Fin 10 → Fin 10 → Prop
  | 0, r, x => x = r
  | f + 1, r, x => x = r ∨ (x ≠ k0 ∧ reaches p k0 f r (p x))

private def visitNodes (p : Fin 10 → Fin 10) (k0 : Fin 10) :
    Nat → Fin 10 → List (Fin 10)
  | 0, r => [r]
  | f + 1, r => r :: ((childrenOf p k0 r).flatMap (visitNodes p k0 f))

private lemma exists_ltree_of_monostable (v : Fin 10 → E9) (hmono : IsMonostable v) :
    ∃ T : LTree, T.shape.size = 10 ∧ T.val ≠ 0 ∧ T.sum = 0 ∧ T.Valid := by
  rcases hmono with ⟨hv, ⟨k0, hk0_st, hk0_uniq⟩⟩
  obtain ⟨u, hu_ne, hu_eq, hu_sum, hu_dep⟩ := exists_dual_normals v hv
  have hu_nz : ∀ k : Fin 10, u k ≠ 0 := by
    intro k h0
    have h := hu_eq k
    rw [h0, inner_zero_left] at h
    norm_num at h
  have hu_indep2 : ∀ j k : Fin 10, j ≠ k → ∀ a b : ℝ, a • u j + b • u k = 0 → a = 0 ∧ b = 0 := by
    intro j k hjk a b hab
    let c : Fin 10 → ℝ := fun m => if m = j then a else if m = k then b else 0
    have hcsum : ∑ m : Fin 10, c m • u m = 0 := by
      have h1 : ∑ m : Fin 10, c m • u m = a • u j + b • u k := by
        rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ j)]
        have hk_mem : k ∈ Finset.univ.erase j := Finset.mem_erase.mpr ⟨hjk.symm, Finset.mem_univ k⟩
        rw [← Finset.add_sum_erase (Finset.univ.erase j) _ hk_mem]
        have hzero : ∑ m ∈ (Finset.univ.erase j).erase k, c m • u m = 0 := by
          refine Finset.sum_eq_zero fun m hm => ?_
          have hmk : m ≠ k := (Finset.mem_erase.mp hm).1
          have hmj : m ≠ j := (Finset.mem_erase.mp (Finset.mem_erase.mp hm).2).1
          simp [c, hmj, hmk]
        rw [hzero, add_zero]
        simp [c, hjk.symm]
      rw [h1, hab]
    -- Pick a third index m ∉ {j, k}
    have hex3 : ∃ m : Fin 10, m ≠ j ∧ m ≠ k :=
      (by decide : ∀ j k : Fin 10, ∃ m : Fin 10, m ≠ j ∧ m ≠ k) j k
    rcases hex3 with ⟨m, hmj, hmk⟩
    have hcm : c m = 0 := by simp [c, hmj, hmk]
    have hcj : c j = c m := hu_dep c hcsum j m
    have hck : c k = c m := hu_dep c hcsum k m
    simp only [c, ↓reduceIte, hjk.symm, hcm] at hcj hck
    exact ⟨hcj, hck⟩
  have hu_strict_norm : ∀ j k : Fin 10, j ≠ k →
      inner ℝ (u k) (u k) ≤ inner ℝ (u j) (u k) →
      inner ℝ (u k) (u k) < inner ℝ (u j) (u j) := by
    intro j k hjk hle
    have huk_pos : 0 < inner ℝ (u k) (u k) :=
      lt_of_le_of_ne real_inner_self_nonneg (Ne.symm (fun h => hu_nz k (inner_self_eq_zero.mp h)))
    let z := inner ℝ (u k) (u k) • u j + (-(inner ℝ (u j) (u k))) • u k
    have hz_ne : z ≠ 0 := by
      intro h0
      have ha := (hu_indep2 j k hjk _ _ h0).1
      linarith
    have hz_pos : 0 < inner ℝ z z :=
      lt_of_le_of_ne real_inner_self_nonneg (Ne.symm (fun h => hz_ne (inner_self_eq_zero.mp h)))
    have hexp : inner ℝ z z =
        inner ℝ (u k) (u k) * (inner ℝ (u k) (u k) * inner ℝ (u j) (u j) -
          (inner ℝ (u j) (u k)) ^ 2) := by
      simp only [z, inner_add_left, inner_add_right, inner_smul_left, inner_smul_right,
                 conj_trivial, real_inner_comm (u k) (u j)]
      ring
    rw [hexp] at hz_pos
    have hdet : 0 < inner ℝ (u k) (u k) * inner ℝ (u j) (u j) - (inner ℝ (u j) (u k)) ^ 2 := by
      nlinarith
    nlinarith
  -- Sufficiency for stability: (∀ j ≠ k, inner (u j) (u k) < inner (u k) (u k)) → IsStableFacet v k
  have hstable_of_strict : ∀ k : Fin 10,
      (∀ j : Fin 10, j ≠ k → inner ℝ (u j) (u k) < inner ℝ (u k) (u k)) →
      IsStableFacet v k := by
    intro k hlt
    have huk_pos : 0 < inner ℝ (u k) (u k) :=
      lt_of_le_of_ne real_inner_self_nonneg (Ne.symm (fun h => hu_nz k (inner_self_eq_zero.mp h)))
    let α : Fin 10 → ℝ := fun j =>
      if j = k then 0 else (inner ℝ (u k) (u k) - inner ℝ (u j) (u k)) / (10 * inner ℝ (u k) (u k))
    have hα_k : α k = 0 := by simp [α]
    have hα_pos : ∀ j : Fin 10, j ≠ k → 0 < α j := by
      intro j hjk
      simp only [α, hjk, ↓reduceIte]
      exact div_pos (sub_pos.mpr (hlt j hjk)) (by linarith)
    have hα_sum : ∑ j : Fin 10, α j = 1 := by
      have h1 : ∑ j : Fin 10, α j =
          (∑ j ∈ Finset.univ.erase k, (inner ℝ (u k) (u k) - inner ℝ (u j) (u k))) /
            (10 * inner ℝ (u k) (u k)) := by
        rw [← Finset.add_sum_erase Finset.univ α (Finset.mem_univ k), hα_k, zero_add,
            Finset.sum_div]
        refine Finset.sum_congr rfl fun j hj => ?_
        simp [α, Finset.ne_of_mem_erase hj]
      rw [h1, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ k),
          Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      have hsum_u : ∑ j ∈ Finset.univ.erase k, inner ℝ (u j) (u k) = - inner ℝ (u k) (u k) := by
        have htot : ∑ j : Fin 10, inner ℝ (u j) (u k) = 0 := by
          rw [← sum_inner, hu_sum, inner_zero_left]
        rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ k)] at htot
        linarith
      rw [hsum_u]
      field_simp [ne_of_gt huk_pos]
      ring
    -- Show (∑ m, α m • v m) - centroid v = (1 / inner (u k) (u k)) • u k
    have hproj : (∑ m : Fin 10, α m • v m) - centroid v = (1 / inner ℝ (u k) (u k)) • u k := by
      have hdiff_eq : (∑ m : Fin 10, α m • v m) - centroid v =
          ∑ m : Fin 10, α m • (v m - centroid v) := by
        simp_rw [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, hα_sum, one_smul]
      rw [hdiff_eq]
      -- Both sides have the same inner product with every u m, and u spans E9!
      let diff := (∑ m : Fin 10, α m • (v m - centroid v)) - (1 / inner ℝ (u k) (u k)) • u k
      have hinner_u : ∀ r : Fin 10, inner ℝ (u r) diff = 0 := by
        intro r
        simp only [diff, inner_sub_right, inner_sum]
        simp_rw [inner_smul_right]
        have hL : ∑ m : Fin 10, α m * inner ℝ (u r) (v m - centroid v) = 1 - 10 * α r := by
          rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ r), hu_eq r]
          have hrest : ∑ m ∈ Finset.univ.erase r, α m * inner ℝ (u r) (v m - centroid v) =
              ∑ m ∈ Finset.univ.erase r, α m := by
            refine Finset.sum_congr rfl fun m hm => ?_
            rw [hu_ne r m (Finset.ne_of_mem_erase hm), mul_one]
          rw [hrest]
          have htot := Finset.add_sum_erase Finset.univ α (Finset.mem_univ r)
          linarith
        rw [hL]
        by_cases hrk : r = k
        · subst hrk
          rw [hα_k]
          field_simp [ne_of_gt huk_pos]
          ring
        · simp only [α, hrk, ↓reduceIte]
          field_simp [ne_of_gt huk_pos]
          ring
      -- Show u spans E9 (since {u i | i ≠ 0} is linearly independent of cardinality 9 = finrank E9!)
      have hu_li0 : LinearIndependent ℝ (fun i : {i : Fin 10 // i ≠ 0} => u i.1) := by
        rw [Fintype.linearIndependent_iff]
        intro c hc
        let c' : Fin 10 → ℝ := fun m => if h : m ≠ 0 then c ⟨m, h⟩ else 0
        have hc'sum : ∑ m : Fin 10, c' m • u m = 0 := by
          rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ (0 : Fin 10))]
          have h0 : c' 0 = 0 := by simp [c']
          rw [h0, zero_smul, zero_add]
          have hsub : ∑ m ∈ Finset.univ.erase (0 : Fin 10), c' m • u m =
              ∑ m : {i : Fin 10 // i ≠ 0}, c' m.1 • u m.1 :=
            Finset.sum_subtype (Finset.univ.erase (0 : Fin 10)) (fun _ => by simp) (fun m => c' m • u m)
          rw [hsub]
          have hcongr : ∑ m : {i : Fin 10 // i ≠ 0}, c' m.1 • u m.1 =
              ∑ m : {i : Fin 10 // i ≠ 0}, c m • u m.1 :=
            Finset.sum_congr rfl fun m _ => by simp [c', m.2]
          rw [hcongr]
          exact hc
        intro i
        have hci := hu_dep c' hc'sum i.1 0
        simpa [c', i.2] using hci
      have hcard0 : Fintype.card {i : Fin 10 // i ≠ (0 : Fin 10)} = Module.finrank ℝ E9 := by
        rw [finrank_euclideanSpace_fin, Fintype.card_subtype_compl, Fintype.card_fin]
        norm_num
      let Bu := basisOfLinearIndependentOfCardEqFinrank hu_li0 hcard0
      have hdiff0 : inner ℝ diff diff = 0 := by
        have hrep : ∑ i, (Bu.repr diff) i • Bu i = diff := Bu.sum_repr diff
        rw [show inner ℝ diff diff = inner ℝ (∑ i, (Bu.repr diff) i • Bu i) diff by rw [hrep]]
        rw [sum_inner]
        refine Finset.sum_eq_zero fun i _ => ?_
        rw [inner_smul_left, conj_trivial]
        have hBui : Bu i = u i.1 :=
          congrFun (coe_basisOfLinearIndependentOfCardEqFinrank hu_li0 hcard0) i
        rw [hBui, hinner_u i.1, mul_zero]
      exact sub_eq_zero.mp (inner_self_eq_zero.mp hdiff0)
    refine ⟨α, hα_k, hα_pos, hα_sum, fun i j hik hjk => ?_⟩
    rw [hproj, inner_smul_left, conj_trivial]
    have hsub : v i - v j = (v i - centroid v) - (v j - centroid v) := by abel
    rw [hsub, inner_sub_right, hu_ne k i hik, hu_ne k j hjk]
    ring
  -- For every k ≠ k0, ¬ IsStableFacet v k, so ∃ j ≠ k, ‖u k‖² ≤ ⟨u j, u k⟩
  have hparent_ex : ∀ k : Fin 10, k ≠ k0 → ∃ j : Fin 10, j ≠ k ∧ inner ℝ (u k) (u k) ≤ inner ℝ (u j) (u k) := by
    intro k hk
    have hnot : ¬ IsStableFacet v k := fun hs => hk (hk0_uniq k hs)
    by_contra h
    push Not at h
    exact hnot (hstable_of_strict k h)
  choose pf hpf using hparent_ex
  let p : Fin 10 → Fin 10 := fun k => if h : k = k0 then k0 else pf k h
  have hp_ineq : ∀ k : Fin 10, k ≠ k0 → inner ℝ (u k) (u k) ≤ inner ℝ (u (p k)) (u k) := by
    intro k hk; simp only [p, hk, ↓reduceDIte]; exact (hpf k hk).2
  have hp_lt : ∀ k : Fin 10, k ≠ k0 → inner ℝ (u k) (u k) < inner ℝ (u (p k)) (u (p k)) := by
    intro k hk
    have hne : p k ≠ k := by simp only [p, hk, ↓reduceDIte]; exact (hpf k hk).1
    exact hu_strict_norm (p k) k hne (hp_ineq k hk)
  -- Define ancestor relation / subtree finset via norm-rank measure!
  let rank (r : Fin 10) : Nat :=
    (Finset.univ.filter fun x : Fin 10 => inner ℝ (u x) (u x) < inner ℝ (u r) (u r)).card
  have hrank_lt : ∀ r c : Fin 10, c ∈ childrenOf p k0 r → rank c < rank r := by
    intro r c hc
    simp only [childrenOf, List.mem_filter, List.mem_finRange, true_and, decide_eq_true_eq] at hc
    have hclt : inner ℝ (u c) (u c) < inner ℝ (u r) (u r) := by
      have := hp_lt c hc.1; rwa [hc.2] at this
    refine Finset.card_lt_card ?_
    rw [Finset.ssubset_iff_subset_ne]
    refine ⟨fun x hx => ?_, fun heq => ?_⟩
    · simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hx ⊢
      linarith
    · have hcin : c ∈ Finset.univ.filter (fun x : Fin 10 => inner ℝ (u x) (u x) < inner ℝ (u r) (u r)) :=
        Finset.mem_filter.mpr ⟨Finset.mem_univ c, hclt⟩
      rw [← heq] at hcin
      simp at hcin
  have hreaches_mono : ∀ f1 f2 r x, f1 ≤ f2 → reaches p k0 f1 r x → reaches p k0 f2 r x := by
    intro f1 f2 r x hle h
    induction f1 generalizing f2 x with
    | zero =>
      cases f2 with
      | zero => exact h
      | succ _ => exact Or.inl h
    | succ f1 ih =>
      cases f2 with
      | zero => omega
      | succ f2 =>
        rcases h with rfl | ⟨hx, hr⟩
        · exact Or.inl rfl
        · exact Or.inr ⟨hx, ih f2 (p x) (by omega) hr⟩
  -- Every vertex reaches k0 within 10 steps
  have hall_reach : ∀ x : Fin 10, reaches p k0 10 k0 x := by
    suffices h : ∀ d : Nat, ∀ x : Fin 10, (10 - rank x) ≤ d → reaches p k0 d k0 x by
      intro x
      exact h 10 x (by omega)
    intro d
    induction d with
    | zero =>
      intro x hx
      have hle : rank x ≤ 9 := by
        have hsub : Finset.univ.filter (fun y : Fin 10 => inner ℝ (u y) (u y) < inner ℝ (u x) (u x)) ⊆
            Finset.univ.erase x := by
          intro y hy
          simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hy
          exact Finset.mem_erase.mpr ⟨fun heq => by subst heq; linarith, Finset.mem_univ y⟩
        have hc := Finset.card_le_card hsub
        have hce : (Finset.univ.erase x).card = 9 := by simp
        exact hc.trans (le_of_eq hce)
      omega
    | succ d ih =>
      intro x hx
      by_cases hxk : x = k0
      · exact Or.inl hxk
      · right
        refine ⟨hxk, ih (p x) ?_⟩
        have hlt : rank x < rank (p x) := by
          apply hrank_lt (p x) x
          simp [childrenOf, hxk]
        omega
  have hbuild_props : ∀ (f : Nat) (r : Fin 10), rank r ≤ f →
      (buildTree u p k0 f r).val = u r ∧
      (buildTree u p k0 f r).shape.size = (visitNodes p k0 f r).length ∧
      (buildTree u p k0 f r).sum = ((visitNodes p k0 f r).map u).sum ∧
      (buildTree u p k0 f r).Valid ∧
      (visitNodes p k0 f r).Nodup ∧
      (∀ x : Fin 10, x ∈ visitNodes p k0 f r ↔ reaches p k0 f r x) := by
    intro f
    induction f with
    | zero =>
      intro r hr
      refine ⟨rfl, by simp [buildTree, visitNodes, LTree.shape, LTree.shapeList, RTree.size, RTree.sizeList],
              by simp [buildTree, visitNodes, LTree.sum, LTree.sumList],
              by simp [buildTree, LTree.Valid, LTree.ValidList],
              by simp [visitNodes], ?_⟩
      intro x; simp [visitNodes, reaches]
    | succ f ih =>
      intro r hr
      have hch_ih : ∀ c ∈ childrenOf p k0 r,
          (buildTree u p k0 f c).val = u c ∧
          (buildTree u p k0 f c).shape.size = (visitNodes p k0 f c).length ∧
          (buildTree u p k0 f c).sum = ((visitNodes p k0 f c).map u).sum ∧
          (buildTree u p k0 f c).Valid ∧
          (visitNodes p k0 f c).Nodup ∧
          (∀ x : Fin 10, x ∈ visitNodes p k0 f c ↔ reaches p k0 f c x) := by
        intro c hc
        exact ih c (by have := hrank_lt r c hc; omega)
      have hch_nodup : (childrenOf p k0 r).Nodup := (List.nodup_finRange 10).filter _
      have hdisj : ∀ c₁ ∈ childrenOf p k0 r, ∀ c₂ ∈ childrenOf p k0 r, c₁ ≠ c₂ →
          ∀ x, x ∈ visitNodes p k0 f c₁ → x ∉ visitNodes p k0 f c₂ := by
        intro c₁ hc₁ c₂ hc₂ hne x hx₁ hx₂
        have hr₁ := (hch_ih c₁ hc₁).2.2.2.2.2 x |>.mp hx₁
        have hr₂ := (hch_ih c₂ hc₂).2.2.2.2.2 x |>.mp hx₂
        have hreach_norm : ∀ m y z, reaches p k0 m y z → z = y ∨ inner ℝ (u z) (u z) < inner ℝ (u y) (u y) := by
          intro m
          induction m with
          | zero => intro y z h; exact Or.inl h
          | succ m ihm =>
            intro y z h
            rcases h with rfl | ⟨hz, hrz⟩
            · exact Or.inl rfl
            · right
              have hlt := hp_lt z hz
              rcases ihm y (p z) hrz with heq | hlt2
              · rwa [← heq]
              · linarith
        have hlin : ∀ m y z, reaches p k0 m y z → ∀ m' y', reaches p k0 m' y' z →
            reaches p k0 m y y' ∨ reaches p k0 m' y' y := by
          intro m
          induction m with
          | zero =>
            intro y z h m' y' h'
            subst h; exact Or.inr h'
          | succ m ihm =>
            intro y z h m' y' h'
            rcases h with rfl | ⟨hz, hrz⟩
            · exact Or.inr h'
            · cases m' with
              | zero => subst h'; exact Or.inl (Or.inr ⟨hz, hrz⟩)
              | succ m' =>
                rcases h' with rfl | ⟨_, hrz'⟩
                · exact Or.inl (Or.inr ⟨hz, hrz⟩)
                · rcases ihm y (p z) hrz m' y' hrz' with h1 | h2
                  · exact Or.inl (hreaches_mono m (m + 1) y y' (by omega) h1)
                  · exact Or.inr (hreaches_mono m' (m' + 1) y' y (by omega) h2)
        have hstep_child : ∀ c a, c ∈ childrenOf p k0 r → a ∈ childrenOf p k0 r →
            ∀ m, reaches p k0 m c a → c = a := by
          intro c a hc ha m hrm
          cases m with
          | zero => exact hrm.symm
          | succ m =>
            rcases hrm with rfl | ⟨ha0, hrp⟩
            · rfl
            · exfalso
              simp only [childrenOf, List.mem_filter, List.mem_finRange, true_and, decide_eq_true_eq] at hc ha
              rw [ha.2] at hrp
              have hrc := hreach_norm m c r hrp
              have hclt : inner ℝ (u c) (u c) < inner ℝ (u r) (u r) := by
                have := hp_lt c hc.1; rwa [hc.2] at this
              rcases hrc with rfl | hlt
              · linarith
              · linarith
        rcases hlin f c₁ x hr₁ f c₂ hr₂ with h1 | h2
        · exact hne (hstep_child c₁ c₂ hc₁ hc₂ f h1)
        · exact hne (hstep_child c₂ c₁ hc₂ hc₁ f h2).symm
      have hr_not_in_ch : ∀ c ∈ childrenOf p k0 r, r ∉ visitNodes p k0 f c := by
        intro c hc hmem
        have hrc := (hch_ih c hc).2.2.2.2.2 r |>.mp hmem
        have hreach_norm : ∀ m y z, reaches p k0 m y z → z = y ∨ inner ℝ (u z) (u z) < inner ℝ (u y) (u y) := by
          intro m
          induction m with
          | zero => intro y z h; exact Or.inl h
          | succ m ihm =>
            intro y z h
            rcases h with rfl | ⟨hz, hrz⟩
            · exact Or.inl rfl
            · right
              have hlt := hp_lt z hz
              rcases ihm y (p z) hrz with heq | hlt2
              · rwa [← heq]
              · linarith
        simp only [childrenOf, List.mem_filter, List.mem_finRange, true_and, decide_eq_true_eq] at hc
        have hclt : inner ℝ (u c) (u c) < inner ℝ (u r) (u r) := by
          have := hp_lt c hc.1; rwa [hc.2] at this
        rcases hreach_norm f c r hrc with rfl | hlt
        · linarith
        · linarith
      refine ⟨rfl, ?_, ?_, ?_, ?_, ?_⟩
      · simp only [buildTree, visitNodes, LTree.shape, LTree.shapeList_eq_map, RTree.size,
                   List.length_cons, List.map_map]
        have hsz_eq : ∀ l : List (Fin 10),
            (∀ c ∈ l, (buildTree u p k0 f c).shape.size = (visitNodes p k0 f c).length) →
            RTree.sizeList (l.map (LTree.shape ∘ buildTree u p k0 f)) = (l.flatMap (visitNodes p k0 f)).length := by
          intro l
          induction l with
          | nil => intro _; simp [RTree.sizeList]
          | cons c cs ihl =>
            intro hl
            simp only [List.map_cons, Function.comp_apply, RTree.sizeList, List.flatMap_cons,
                       List.length_append]
            rw [hl c (by simp), ihl (fun z hz => hl z (by simp [hz]))]
        rw [hsz_eq (childrenOf p k0 r) (fun c hc => (hch_ih c hc).2.1)]
        omega
      · simp only [buildTree, visitNodes, LTree.sum, List.map_cons, List.sum_cons]
        congr 1
        have hsum_eq : ∀ l : List (Fin 10),
            (∀ c ∈ l, (buildTree u p k0 f c).sum = ((visitNodes p k0 f c).map u).sum) →
            LTree.sumList (l.map (buildTree u p k0 f)) = ((l.flatMap (visitNodes p k0 f)).map u).sum := by
          intro l
          induction l with
          | nil => intro _; simp [LTree.sumList]
          | cons c cs ihl =>
            intro hl
            simp only [List.map_cons, LTree.sumList, List.flatMap_cons, List.map_append, List.sum_append]
            rw [hl c (by simp), ihl (fun z hz => hl z (by simp [hz]))]
        exact hsum_eq (childrenOf p k0 r) (fun c hc => (hch_ih c hc).2.2.1)
      · simp only [buildTree, LTree.Valid, LTree.validList_iff, List.mem_map]
        rintro _ ⟨c, hc, rfl⟩
        have hci := hch_ih c hc
        rw [hci.1]
        simp only [childrenOf, List.mem_filter, List.mem_finRange, true_and, decide_eq_true_eq] at hc
        refine ⟨?_, hci.2.2.2.1⟩
        have := hp_ineq c hc.1
        rwa [hc.2] at this
      · simp only [visitNodes, List.nodup_cons, List.mem_flatMap, not_exists, not_and]
        refine ⟨fun c hc => hr_not_in_ch c hc, ?_⟩
        rw [List.nodup_flatMap]
        refine ⟨fun c hc => (hch_ih c hc).2.2.2.2.1, ?_⟩
        exact hch_nodup.imp_of_mem fun {c₁ c₂} hc₁ hc₂ hne =>
          List.disjoint_left.mpr (hdisj c₁ hc₁ c₂ hc₂ hne)
      · intro x
        simp only [visitNodes, List.mem_cons, List.mem_flatMap, reaches]
        constructor
        · rintro (rfl | ⟨c, hc, hxc⟩)
          · exact Or.inl rfl
          · have hrc := (hch_ih c hc).2.2.2.2.2 x |>.mp hxc
            have hlift : ∀ m y, reaches p k0 m c y → y ≠ k0 ∧ reaches p k0 m r (p y) := by
              intro m
              induction m with
              | zero =>
                intro y hy; subst hy
                simp only [childrenOf, List.mem_filter, List.mem_finRange, true_and, decide_eq_true_eq] at hc
                exact ⟨hc.1, hc.2⟩
              | succ m ihm =>
                intro y hy
                rcases hy with rfl | ⟨hy0, hrpy⟩
                · simp only [childrenOf, List.mem_filter, List.mem_finRange, true_and, decide_eq_true_eq] at hc
                  exact ⟨hc.1, Or.inl hc.2⟩
                · exact ⟨hy0, Or.inr (ihm (p y) hrpy)⟩
            exact Or.inr (hlift f x hrc)
        · rintro (rfl | ⟨hx0, hrpx⟩)
          · exact Or.inl rfl
          · right
            have hfind : ∀ m y, y ≠ k0 → reaches p k0 m r (p y) →
                ∃ c ∈ childrenOf p k0 r, reaches p k0 m c y := by
              intro m
              induction m with
              | zero =>
                intro y hy0 hpy
                dsimp only [reaches] at hpy ⊢
                refine ⟨y, ?_, rfl⟩
                simp [childrenOf, hy0, hpy]
              | succ m ihm =>
                intro y hy0 hpy
                rcases hpy with heq | ⟨hpy0, hrppy⟩
                · refine ⟨y, ?_, Or.inl rfl⟩
                  simp [childrenOf, hy0, heq]
                · obtain ⟨c, hc, hrc⟩ := ihm (p y) hpy0 hrppy
                  exact ⟨c, hc, Or.inr ⟨hy0, hrc⟩⟩
            obtain ⟨c, hc, hrc⟩ := hfind f x hx0 hrpx
            exact ⟨c, hc, (hch_ih c hc).2.2.2.2.2 x |>.mpr hrc⟩
  -- Apply at f = 10, r = k0
  have hrank_k0 : rank k0 ≤ 10 := by
    have h := Finset.card_le_univ (Finset.univ.filter fun x : Fin 10 => inner ℝ (u x) (u x) < inner ℝ (u k0) (u k0))
    simpa [rank] using h
  have hk0_props := hbuild_props 10 k0 hrank_k0
  have hperm_all : (visitNodes p k0 10 k0).Perm (List.finRange 10) := by
    refine (List.perm_ext_iff_of_nodup hk0_props.2.2.2.2.1 (List.nodup_finRange 10)).mpr ?_
    intro x
    simp only [List.mem_finRange, iff_true]
    exact (hk0_props.2.2.2.2.2 x).mpr (hall_reach x)
  refine ⟨buildTree u p k0 10 k0, ?_, ?_, ?_, hk0_props.2.2.2.1⟩
  · rw [hk0_props.2.1, hperm_all.length_eq, List.length_finRange]
  · rw [hk0_props.1]; exact hu_nz k0
  · rw [hk0_props.2.2.1, (hperm_all.map u).sum_eq]
    have hfin : ((List.finRange 10).map u).sum = ∑ i : Fin 10, u i := by
      rw [← Fin.sum_univ_def]
    rw [hfin, hu_sum]

/-! ## Part 5: 719 certified integer dual multipliers and kernel verification -/

def checkOne (t : RTree) (ls : List Nat) : Bool :=
  Nat.beq ls.length 9 && ls.all (fun x => !Nat.beq x 0) &&
    bareissUpper 9 1 (buildUpper (toParents t) ls)

def checkRange (lo hi : Nat) (ts : List RTree) (cs : List (List Nat)) : Bool :=
  ((ts.zip cs).drop lo).take (hi - lo) |>.all fun (t, ls) => checkOne t ls

def certs719 : List (List Nat) := [
  [2, 2, 2, 2, 2, 2, 2, 2, 2],
  [4, 3, 2, 2, 2, 2, 2, 2, 2],
  [3, 3, 3, 3, 2, 2, 2, 2, 2],
  [3, 2, 3, 2, 3, 2, 1, 1, 1],
  [2, 2, 2, 2, 2, 2, 2, 2, 1],
  [5, 3, 3, 2, 2, 2, 2, 2, 2],
  [4, 2, 2, 3, 2, 1, 1, 1, 1],
  [4, 2, 2, 2, 2, 2, 2, 1, 1],
  [3, 2, 2, 2, 2, 2, 2, 2, 2],
  [4, 5, 3, 1, 1, 1, 1, 1, 1],
  [4, 4, 3, 2, 2, 1, 1, 1, 1],
  [3, 4, 3, 2, 2, 2, 2, 1, 1],
  [2, 4, 2, 2, 2, 2, 2, 2, 2],
  [4, 2, 2, 4, 2, 2, 1, 1, 1],
  [3, 2, 2, 3, 2, 2, 2, 2, 1],
  [3, 2, 2, 3, 4, 3, 1, 1, 1],
  [2, 2, 2, 2, 4, 2, 2, 2, 1],
  [2, 4, 2, 2, 4, 2, 1, 1, 1],
  [2, 3, 2, 2, 3, 2, 1, 2, 1],
  [2, 2, 2, 2, 2, 2, 2, 2, 2],
  [2, 2, 2, 2, 2, 2, 2, 3, 2],
  [2, 2, 2, 2, 3, 2, 2, 3, 2],
  [4, 8, 5, 4, 8, 5, 4, 8, 5],
  [6, 2, 2, 2, 1, 1, 1, 1, 1],
  [5, 2, 2, 2, 2, 2, 1, 1, 1],
  [4, 2, 2, 2, 2, 2, 2, 2, 1],
  [4, 2, 2, 2, 3, 2, 2, 1, 1],
  [3, 2, 2, 2, 2, 2, 2, 2, 2],
  [3, 2, 2, 2, 2, 4, 2, 1, 1],
  [3, 2, 2, 2, 2, 3, 2, 1, 2],
  [5, 5, 3, 2, 1, 1, 1, 1, 1],
  [4, 4, 3, 2, 2, 2, 1, 1, 1],
  [3, 4, 2, 2, 2, 2, 2, 2, 1],
  [3, 4, 3, 2, 2, 2, 2, 1, 1],
  [3, 3, 2, 2, 2, 2, 2, 1, 2],
  [3, 4, 2, 2, 2, 3, 2, 1, 1],
  [2, 3, 2, 2, 2, 3, 2, 1, 2],
  [4, 6, 2, 2, 1, 1, 1, 1, 1],
  [3, 5, 2, 2, 2, 2, 1, 1, 1],
  [3, 5, 2, 2, 1, 2, 1, 2, 1],
  [3, 5, 2, 2, 2, 2, 2, 1, 1],
  [2, 4, 2, 2, 2, 2, 2, 1, 2],
  [2, 5, 2, 2, 2, 3, 2, 1, 1],
  [2, 4, 2, 2, 2, 3, 2, 1, 2],
  [3, 5, 4, 2, 1, 1, 1, 1, 1],
  [3, 5, 4, 2, 2, 2, 1, 1, 1],
  [2, 4, 4, 2, 1, 2, 1, 2, 1],
  [2, 4, 4, 2, 2, 2, 2, 1, 1],
  [2, 4, 4, 2, 2, 2, 2, 1, 2],
  [2, 4, 4, 2, 2, 3, 2, 1, 1],
  [4, 9, 8, 5, 4, 7, 5, 3, 5],
  [3, 2, 2, 2, 3, 2, 2, 2, 1],
  [3, 2, 2, 2, 3, 4, 2, 2, 1],
  [2, 2, 2, 2, 2, 5, 2, 2, 1],
  [2, 2, 2, 2, 2, 4, 4, 2, 1],
  [2, 3, 2, 2, 2, 3, 2, 2, 1],
  [2, 3, 2, 2, 2, 4, 2, 2, 1],
  [2, 3, 2, 2, 2, 4, 4, 2, 1],
  [2, 4, 2, 2, 2, 4, 2, 2, 1],
  [4, 9, 5, 5, 4, 9, 8, 5, 2],
  [4, 8, 8, 5, 4, 8, 8, 5, 1],
  [6, 2, 2, 2, 2, 1, 1, 1, 1],
  [5, 2, 2, 2, 2, 2, 2, 1, 1],
  [4, 2, 2, 2, 2, 2, 2, 2, 2],
  [4, 2, 2, 2, 2, 2, 2, 2, 1],
  [3, 2, 2, 2, 2, 2, 3, 2, 1],
  [3, 2, 2, 2, 2, 3, 2, 2, 2],
  [3, 2, 2, 2, 2, 2, 3, 2, 2],
  [2, 2, 2, 2, 2, 2, 4, 2, 2],
  [2, 2, 2, 2, 2, 2, 4, 4, 2],
  [5, 4, 3, 2, 2, 1, 1, 1, 1],
  [4, 4, 3, 2, 2, 2, 2, 1, 1],
  [3, 4, 2, 2, 2, 1, 2, 1, 2],
  [3, 4, 2, 2, 2, 2, 2, 2, 1],
  [3, 3, 2, 2, 2, 2, 3, 2, 1],
  [3, 3, 2, 2, 2, 2, 2, 2, 2],
  [2, 3, 2, 2, 2, 2, 3, 2, 2],
  [2, 3, 2, 2, 2, 2, 4, 2, 2],
  [5, 7, 5, 4, 4, 4, 8, 8, 5],
  [4, 4, 2, 4, 2, 1, 1, 1, 1],
  [3, 4, 2, 4, 2, 2, 2, 1, 1],
  [3, 3, 2, 3, 2, 1, 2, 1, 2],
  [3, 3, 2, 3, 2, 2, 2, 2, 1],
  [2, 3, 2, 3, 2, 2, 3, 2, 1],
  [2, 3, 2, 3, 2, 2, 2, 2, 2],
  [2, 3, 2, 3, 2, 2, 3, 2, 2],
  [2, 3, 2, 3, 2, 2, 4, 2, 2],
  [4, 6, 5, 6, 5, 4, 8, 8, 4],
  [4, 6, 2, 2, 2, 1, 1, 1, 1],
  [3, 5, 2, 2, 2, 2, 2, 1, 1],
  [3, 5, 2, 2, 2, 1, 2, 1, 2],
  [3, 5, 2, 2, 2, 2, 2, 2, 1],
  [2, 4, 2, 2, 2, 2, 3, 2, 1],
  [2, 4, 2, 2, 2, 2, 2, 2, 2],
  [2, 4, 2, 2, 2, 2, 3, 2, 2],
  [5, 10, 5, 5, 4, 4, 9, 5, 5],
  [4, 9, 5, 5, 3, 4, 8, 8, 4],
  [3, 5, 4, 2, 2, 1, 1, 1, 1],
  [3, 5, 4, 2, 2, 1, 2, 1, 1],
  [2, 4, 4, 2, 2, 1, 2, 1, 2],
  [2, 4, 4, 2, 2, 2, 2, 2, 1],
  [2, 4, 4, 2, 2, 2, 3, 2, 1],
  [2, 4, 4, 2, 2, 2, 2, 2, 2],
  [5, 9, 9, 5, 4, 4, 6, 5, 4],
  [4, 8, 9, 5, 3, 4, 8, 4, 4],
  [4, 8, 8, 5, 3, 3, 7, 7, 4],
  [3, 7, 2, 2, 2, 1, 1, 1, 1],
  [3, 6, 2, 2, 2, 1, 2, 1, 1],
  [2, 5, 2, 2, 2, 1, 2, 1, 2],
  [2, 6, 2, 2, 2, 2, 2, 2, 1],
  [2, 5, 2, 2, 2, 2, 3, 2, 1],
  [2, 5, 2, 2, 2, 2, 2, 2, 2],
  [4, 12, 5, 5, 5, 4, 7, 5, 4],
  [4, 11, 5, 5, 5, 4, 8, 4, 4],
  [4, 10, 4, 4, 4, 3, 8, 8, 4],
  [3, 6, 4, 2, 2, 1, 1, 1, 1],
  [2, 5, 4, 2, 2, 1, 2, 1, 1],
  [2, 5, 4, 2, 2, 1, 2, 1, 2],
  [2, 5, 4, 2, 2, 2, 2, 2, 1],
  [5, 11, 9, 5, 5, 3, 6, 5, 2],
  [2, 5, 4, 2, 2, 2, 2, 2, 2],
  [4, 11, 8, 5, 4, 4, 6, 5, 3],
  [4, 10, 8, 5, 4, 3, 8, 4, 4],
  [3, 9, 7, 4, 4, 3, 7, 7, 4],
  [2, 5, 5, 2, 2, 1, 1, 1, 1],
  [2, 5, 5, 2, 2, 1, 2, 1, 1],
  [2, 4, 5, 2, 2, 1, 2, 1, 2],
  [5, 11, 12, 5, 5, 4, 4, 4, 2],
  [4, 10, 12, 5, 5, 3, 6, 4, 1],
  [4, 10, 12, 5, 5, 4, 4, 4, 4],
  [7, 19, 22, 9, 9, 7, 12, 9, 6],
  [7, 18, 21, 9, 9, 6, 15, 8, 8],
  [6, 17, 20, 8, 8, 6, 13, 13, 8],
  [2, 5, 5, 4, 2, 1, 1, 1, 1],
  [2, 4, 5, 4, 2, 1, 2, 1, 1],
  [2, 4, 4, 3, 2, 1, 2, 1, 2],
  [4, 10, 11, 9, 4, 3, 3, 3, 1],
  [4, 9, 11, 8, 4, 3, 6, 4, 1],
  [7, 18, 21, 17, 9, 7, 7, 7, 7],
  [3, 9, 10, 8, 4, 3, 5, 4, 3],
  [3, 8, 10, 8, 4, 3, 7, 4, 4],
  [6, 15, 18, 15, 8, 5, 12, 13, 7],
  [5, 2, 2, 2, 2, 2, 1, 1, 1],
  [4, 2, 2, 2, 2, 2, 2, 2, 1],
  [3, 2, 2, 2, 2, 2, 2, 2, 2],
  [3, 2, 2, 2, 2, 2, 2, 3, 2],
  [4, 4, 2, 2, 2, 2, 1, 1, 1],
  [4, 4, 2, 2, 2, 2, 2, 2, 1],
  [3, 4, 2, 2, 2, 2, 2, 2, 2],
  [3, 3, 2, 2, 2, 2, 2, 3, 2],
  [4, 4, 2, 4, 2, 2, 1, 1, 1],
  [3, 3, 2, 3, 2, 2, 1, 2, 1],
  [3, 3, 2, 3, 2, 2, 2, 2, 2],
  [6, 7, 5, 7, 5, 4, 4, 6, 4],
  [4, 5, 2, 2, 2, 2, 1, 1, 1],
  [3, 5, 2, 2, 2, 2, 1, 2, 1],
  [3, 5, 2, 2, 2, 2, 2, 2, 2],
  [6, 11, 5, 5, 4, 4, 4, 6, 4],
  [3, 5, 2, 2, 3, 2, 1, 1, 1],
  [3, 4, 2, 2, 3, 2, 1, 2, 1],
  [5, 10, 5, 5, 7, 5, 4, 4, 4],
  [5, 10, 5, 5, 7, 5, 3, 6, 4],
  [3, 5, 4, 2, 2, 2, 1, 1, 1],
  [3, 4, 4, 2, 2, 2, 1, 2, 1],
  [2, 4, 4, 2, 2, 2, 2, 1, 1],
  [5, 9, 9, 5, 4, 4, 3, 6, 4],
  [3, 4, 4, 2, 3, 2, 1, 1, 1],
  [2, 4, 4, 2, 3, 2, 1, 1, 1],
  [5, 9, 9, 5, 6, 5, 4, 3, 3],
  [2, 3, 4, 2, 2, 2, 1, 2, 2],
  [3, 6, 2, 2, 2, 2, 1, 1, 1],
  [3, 6, 2, 2, 2, 2, 1, 2, 1],
  [6, 13, 5, 5, 5, 4, 4, 4, 4],
  [5, 12, 5, 5, 5, 4, 3, 6, 4],
  [3, 6, 4, 2, 2, 2, 1, 1, 1],
  [2, 5, 4, 2, 2, 2, 1, 1, 1],
  [5, 12, 9, 5, 5, 4, 4, 3, 3],
  [4, 11, 9, 5, 5, 3, 3, 6, 4],
  [2, 5, 5, 2, 2, 1, 1, 1, 1],
  [2, 5, 5, 2, 2, 1, 1, 1, 1],
  [4, 11, 12, 5, 5, 3, 3, 3, 3],
  [4, 10, 12, 5, 5, 3, 3, 5, 4],
  [2, 4, 5, 4, 2, 1, 1, 1, 1],
  [5, 10, 12, 9, 4, 3, 2, 3, 1],
  [4, 10, 11, 9, 4, 3, 3, 3, 3],
  [4, 9, 11, 8, 4, 3, 3, 5, 4],
  [3, 7, 2, 2, 2, 2, 1, 1, 1],
  [2, 6, 2, 2, 2, 2, 1, 2, 1],
  [5, 15, 5, 5, 5, 5, 4, 4, 4],
  [4, 14, 5, 5, 5, 5, 3, 6, 4],
  [2, 6, 4, 2, 2, 2, 1, 1, 1],
  [2, 6, 4, 2, 2, 2, 1, 1, 1],
  [4, 13, 9, 5, 5, 5, 3, 3, 3],
  [4, 12, 8, 5, 4, 4, 3, 5, 4],
  [2, 5, 3, 2, 3, 2, 1, 1, 1],
  [4, 13, 8, 5, 8, 5, 2, 3, 1],
  [4, 12, 8, 5, 8, 5, 3, 3, 3],
  [7, 22, 15, 9, 15, 9, 5, 10, 7],
  [2, 5, 5, 2, 2, 2, 1, 1, 1],
  [2, 5, 5, 2, 2, 2, 1, 1, 1],
  [4, 12, 12, 5, 5, 4, 3, 3, 3],
  [7, 22, 22, 9, 9, 8, 5, 10, 7],
  [2, 5, 5, 3, 2, 2, 1, 1, 1],
  [4, 11, 11, 8, 4, 4, 2, 3, 1],
  [4, 11, 10, 8, 4, 4, 3, 3, 3],
  [7, 20, 20, 16, 9, 7, 5, 9, 7],
  [2, 5, 6, 2, 2, 2, 1, 1, 1],
  [4, 11, 15, 4, 4, 4, 2, 3, 1],
  [7, 21, 28, 9, 9, 9, 6, 6, 6],
  [7, 20, 27, 8, 8, 8, 5, 10, 7],
  [4, 11, 14, 8, 4, 4, 1, 1, 1],
  [4, 10, 13, 8, 4, 4, 2, 3, 1],
  [7, 19, 26, 16, 8, 8, 5, 5, 5],
  [3, 9, 12, 8, 4, 4, 2, 4, 3],
  [4, 10, 13, 11, 4, 4, 1, 1, 1],
  [3, 9, 12, 11, 4, 4, 2, 3, 1],
  [6, 18, 23, 22, 8, 8, 5, 5, 5],
  [12, 34, 45, 42, 15, 15, 9, 17, 12],
  [4, 9, 12, 10, 7, 4, 1, 1, 1],
  [3, 9, 11, 10, 7, 4, 2, 3, 1],
  [6, 17, 22, 20, 14, 7, 4, 5, 5],
  [11, 31, 41, 39, 28, 14, 8, 16, 12],
  [5, 2, 2, 2, 2, 2, 2, 1, 1],
  [4, 2, 2, 2, 2, 2, 2, 2, 2],
  [4, 4, 2, 2, 2, 2, 2, 1, 1],
  [3, 4, 2, 2, 2, 2, 2, 1, 1],
  [3, 3, 2, 3, 2, 2, 2, 1, 1],
  [3, 3, 2, 3, 2, 2, 2, 1, 1],
  [3, 3, 2, 3, 2, 3, 2, 1, 1],
  [2, 3, 2, 3, 2, 3, 2, 1, 1],
  [3, 5, 2, 2, 2, 2, 2, 1, 1],
  [3, 5, 2, 2, 2, 2, 2, 1, 1],
  [3, 5, 2, 2, 3, 2, 2, 1, 1],
  [2, 4, 2, 2, 3, 2, 2, 1, 1],
  [3, 5, 4, 2, 2, 2, 2, 1, 1],
  [2, 4, 4, 2, 2, 2, 2, 1, 1],
  [3, 4, 4, 2, 3, 2, 2, 1, 1],
  [2, 4, 4, 2, 3, 2, 1, 1, 1],
  [2, 4, 2, 2, 4, 2, 2, 1, 1],
  [2, 4, 2, 2, 4, 2, 2, 1, 1],
  [2, 4, 2, 2, 4, 4, 2, 1, 1],
  [2, 3, 2, 2, 3, 3, 2, 1, 1],
  [5, 8, 8, 5, 8, 8, 5, 1, 1],
  [4, 8, 8, 5, 8, 8, 5, 2, 3],
  [3, 6, 2, 2, 2, 2, 2, 1, 1],
  [2, 6, 2, 2, 2, 2, 2, 1, 1],
  [2, 5, 2, 2, 2, 3, 2, 1, 1],
  [2, 5, 2, 2, 2, 3, 2, 1, 1],
  [3, 5, 4, 2, 2, 2, 2, 1, 1],
  [2, 5, 4, 2, 2, 1, 1, 1, 1],
  [2, 5, 4, 2, 2, 3, 2, 1, 1],
  [2, 4, 3, 2, 2, 2, 2, 1, 1],
  [2, 5, 5, 2, 2, 1, 1, 1, 1],
  [2, 4, 5, 2, 2, 1, 1, 1, 1],
  [5, 11, 12, 5, 5, 6, 5, 1, 1],
  [2, 4, 5, 2, 2, 2, 2, 1, 1],
  [5, 11, 12, 9, 4, 3, 3, 1, 1],
  [2, 4, 5, 3, 2, 1, 1, 1, 1],
  [4, 10, 11, 8, 4, 5, 4, 1, 1],
  [4, 9, 11, 8, 4, 5, 4, 2, 3],
  [2, 7, 2, 2, 2, 2, 2, 1, 1],
  [2, 6, 2, 2, 2, 2, 1, 1, 1],
  [2, 6, 4, 2, 2, 2, 1, 1, 1],
  [2, 5, 3, 2, 2, 2, 1, 1, 1],
  [5, 13, 8, 5, 8, 5, 3, 1, 1],
  [4, 12, 8, 5, 8, 5, 3, 2, 3],
  [5, 13, 12, 5, 5, 4, 3, 1, 1],
  [2, 5, 5, 2, 2, 2, 1, 1, 1],
  [4, 12, 11, 8, 4, 4, 3, 1, 1],
  [4, 11, 11, 8, 4, 4, 3, 2, 3],
  [4, 12, 15, 4, 4, 4, 3, 1, 1],
  [4, 11, 14, 4, 4, 4, 3, 2, 3],
  [4, 11, 14, 8, 4, 4, 3, 1, 1],
  [4, 10, 13, 8, 4, 4, 3, 2, 2],
  [4, 10, 13, 11, 4, 4, 3, 1, 1],
  [3, 9, 12, 11, 4, 4, 2, 2, 2],
  [3, 9, 12, 10, 7, 4, 2, 1, 1],
  [3, 9, 11, 10, 7, 4, 2, 2, 2],
  [2, 7, 2, 2, 2, 2, 2, 1, 1],
  [2, 6, 2, 2, 2, 2, 2, 1, 1],
  [5, 16, 8, 5, 4, 4, 4, 1, 1],
  [2, 6, 3, 2, 2, 2, 2, 1, 1],
  [4, 14, 8, 5, 8, 5, 4, 1, 1],
  [4, 13, 8, 5, 8, 5, 4, 2, 3],
  [4, 14, 12, 5, 5, 4, 4, 1, 1],
  [4, 13, 11, 5, 5, 4, 4, 2, 3],
  [4, 13, 11, 4, 4, 7, 4, 1, 1],
  [3, 12, 10, 4, 4, 7, 4, 2, 3],
  [4, 13, 10, 8, 4, 4, 4, 1, 1],
  [3, 12, 10, 8, 4, 4, 4, 2, 2],
  [4, 11, 10, 8, 4, 7, 4, 1, 1],
  [3, 11, 9, 8, 4, 7, 4, 2, 2],
  [4, 13, 14, 4, 4, 4, 4, 1, 1],
  [3, 12, 14, 4, 4, 4, 4, 2, 3],
  [4, 11, 13, 8, 4, 4, 4, 1, 1],
  [3, 11, 12, 8, 4, 4, 4, 2, 2],
  [3, 11, 12, 11, 4, 4, 3, 1, 1],
  [3, 10, 11, 11, 4, 4, 3, 2, 2],
  [3, 10, 11, 10, 7, 4, 3, 1, 1],
  [6, 18, 21, 20, 14, 7, 6, 3, 4],
  [4, 11, 16, 4, 4, 4, 4, 1, 1],
  [3, 11, 16, 4, 4, 4, 4, 2, 2],
  [3, 10, 15, 7, 4, 4, 4, 1, 1],
  [3, 10, 14, 7, 4, 4, 4, 2, 2],
  [3, 10, 14, 7, 4, 7, 4, 1, 1],
  [6, 18, 26, 14, 8, 14, 8, 3, 4],
  [3, 10, 14, 10, 4, 4, 4, 1, 1],
  [6, 18, 26, 20, 8, 8, 7, 3, 4],
  [3, 9, 13, 10, 7, 3, 3, 1, 1],
  [5, 17, 25, 19, 14, 7, 7, 3, 4],
  [3, 9, 13, 13, 4, 4, 4, 1, 1],
  [5, 17, 24, 25, 7, 7, 7, 3, 4],
  [3, 8, 12, 12, 7, 3, 3, 1, 1],
  [5, 16, 23, 23, 13, 7, 7, 3, 4],
  [3, 8, 11, 11, 9, 3, 3, 1, 1],
  [9, 29, 43, 44, 37, 13, 13, 5, 7],
  [5, 15, 21, 21, 17, 12, 6, 2, 2],
  [9, 28, 40, 41, 34, 24, 12, 5, 7],
  [4, 2, 2, 2, 2, 2, 2, 2, 1],
  [4, 4, 2, 2, 2, 2, 2, 2, 1],
  [3, 3, 2, 3, 2, 2, 2, 2, 1],
  [3, 3, 2, 3, 2, 3, 2, 2, 1],
  [3, 5, 2, 2, 2, 2, 2, 2, 1],
  [3, 5, 2, 2, 3, 2, 2, 2, 1],
  [2, 4, 2, 2, 3, 2, 3, 2, 1],
  [3, 4, 4, 2, 2, 2, 2, 2, 1],
  [2, 4, 3, 2, 3, 2, 2, 2, 1],
  [2, 4, 3, 2, 3, 2, 3, 2, 1],
  [2, 4, 2, 2, 4, 2, 2, 2, 1],
  [2, 4, 2, 2, 4, 3, 2, 1, 1],
  [4, 8, 8, 4, 8, 8, 4, 3, 1],
  [3, 6, 2, 2, 2, 2, 2, 2, 1],
  [2, 5, 2, 2, 2, 3, 2, 2, 1],
  [2, 5, 2, 2, 2, 4, 2, 2, 1],
  [2, 4, 2, 2, 2, 3, 3, 2, 1],
  [2, 5, 3, 2, 2, 2, 2, 2, 1],
  [2, 5, 3, 2, 2, 3, 2, 1, 1],
  [2, 4, 3, 2, 2, 3, 2, 2, 1],
  [4, 10, 8, 4, 4, 7, 8, 4, 1],
  [2, 5, 5, 2, 2, 1, 1, 1, 1],
  [2, 4, 5, 2, 2, 2, 2, 1, 1],
  [4, 9, 11, 4, 4, 7, 4, 4, 1],
  [4, 9, 11, 4, 4, 7, 7, 4, 1],
  [5, 11, 11, 8, 4, 3, 3, 3, 1],
  [4, 10, 11, 8, 4, 5, 4, 3, 1],
  [4, 8, 10, 8, 4, 7, 4, 4, 1],
  [3, 8, 10, 7, 4, 6, 7, 4, 1],
  [2, 7, 2, 2, 2, 2, 2, 2, 1],
  [2, 6, 2, 2, 2, 2, 3, 2, 1],
  [2, 6, 3, 2, 2, 2, 1, 1, 1],
  [2, 5, 3, 2, 2, 2, 2, 2, 1],
  [4, 13, 8, 4, 8, 4, 3, 3, 1],
  [4, 12, 8, 4, 8, 4, 5, 4, 1],
  [2, 5, 5, 2, 2, 2, 1, 1, 1],
  [4, 12, 11, 4, 4, 4, 5, 4, 1],
  [4, 12, 11, 8, 4, 4, 3, 3, 1],
  [4, 11, 10, 8, 4, 4, 5, 4, 1],
  [4, 12, 14, 4, 4, 4, 3, 3, 1],
  [4, 10, 14, 4, 4, 4, 5, 4, 1],
  [4, 11, 13, 8, 4, 4, 3, 3, 1],
  [3, 9, 13, 7, 4, 4, 4, 4, 1],
  [3, 10, 12, 11, 4, 4, 3, 3, 1],
  [3, 9, 12, 10, 4, 4, 4, 4, 1],
  [3, 9, 12, 10, 7, 3, 2, 2, 1],
  [3, 8, 11, 10, 7, 3, 4, 4, 1],
  [2, 7, 2, 2, 2, 2, 2, 1, 1],
  [2, 6, 3, 2, 2, 2, 2, 1, 1],
  [4, 14, 8, 4, 8, 4, 4, 3, 1],
  [4, 14, 11, 4, 4, 4, 4, 3, 1],
  [4, 12, 10, 4, 4, 7, 4, 3, 1],
  [4, 13, 10, 8, 4, 4, 4, 3, 1],
  [3, 11, 10, 8, 4, 7, 4, 2, 1],
  [4, 12, 14, 4, 4, 4, 4, 3, 1],
  [3, 11, 13, 8, 4, 4, 4, 3, 1],
  [3, 10, 12, 11, 4, 4, 3, 2, 1],
  [3, 10, 11, 10, 7, 3, 3, 2, 1],
  [3, 11, 16, 4, 4, 4, 4, 2, 1],
  [3, 10, 15, 7, 4, 4, 4, 2, 1],
  [3, 9, 14, 7, 4, 7, 4, 2, 1],
  [3, 9, 14, 10, 4, 4, 4, 2, 1],
  [3, 9, 13, 9, 7, 3, 3, 2, 1],
  [3, 9, 13, 13, 3, 3, 3, 2, 1],
  [2, 8, 12, 12, 6, 3, 3, 2, 1],
  [2, 8, 11, 11, 9, 3, 3, 2, 1],
  [2, 7, 10, 10, 9, 6, 3, 2, 1],
  [2, 7, 2, 2, 2, 2, 2, 2, 1],
  [4, 16, 8, 4, 4, 4, 4, 4, 1],
  [3, 14, 7, 4, 7, 4, 4, 4, 1],
  [3, 13, 7, 4, 7, 4, 7, 4, 1],
  [4, 14, 11, 4, 4, 4, 4, 4, 1],
  [3, 13, 10, 4, 4, 7, 4, 4, 1],
  [3, 13, 10, 8, 4, 4, 4, 4, 1],
  [3, 12, 9, 7, 4, 6, 4, 3, 1],
  [3, 11, 9, 4, 4, 9, 4, 4, 1],
  [3, 11, 9, 4, 4, 9, 7, 4, 1],
  [3, 10, 8, 7, 4, 8, 7, 4, 1],
  [3, 13, 13, 4, 4, 4, 4, 4, 1],
  [3, 11, 12, 4, 4, 4, 6, 4, 1],
  [3, 12, 12, 7, 4, 4, 3, 3, 1],
  [3, 11, 11, 7, 4, 4, 6, 4, 1],
  [3, 11, 11, 10, 4, 4, 3, 3, 1],
  [3, 10, 10, 10, 4, 4, 6, 4, 1],
  [3, 10, 10, 10, 7, 3, 3, 3, 1],
  [2, 9, 10, 9, 7, 3, 5, 4, 1],
  [3, 11, 15, 4, 4, 4, 4, 3, 1],
  [3, 11, 14, 7, 4, 4, 4, 3, 1],
  [3, 10, 13, 7, 4, 7, 4, 3, 1],
  [3, 10, 13, 10, 4, 4, 4, 3, 1],
  [2, 9, 12, 9, 7, 3, 3, 3, 1],
  [2, 9, 12, 12, 3, 3, 3, 3, 1],
  [2, 8, 11, 12, 6, 3, 3, 3, 1],
  [2, 8, 11, 11, 9, 3, 3, 3, 1],
  [2, 7, 10, 10, 8, 6, 3, 2, 1],
  [3, 10, 17, 4, 4, 4, 4, 4, 1],
  [3, 10, 16, 7, 4, 4, 4, 4, 1],
  [2, 9, 14, 6, 4, 6, 4, 3, 1],
  [2, 9, 14, 9, 4, 4, 3, 3, 1],
  [2, 8, 13, 9, 3, 3, 6, 3, 1],
  [2, 8, 14, 9, 6, 3, 3, 3, 1],
  [2, 8, 13, 8, 6, 3, 6, 3, 1],
  [2, 8, 13, 12, 3, 3, 3, 3, 1],
  [2, 8, 13, 11, 6, 3, 3, 3, 1],
  [2, 7, 12, 10, 9, 3, 3, 3, 1],
  [4, 14, 22, 20, 16, 11, 6, 5, 1],
  [2, 8, 12, 14, 3, 3, 3, 3, 1],
  [2, 7, 12, 13, 6, 3, 3, 3, 1],
  [4, 14, 22, 25, 11, 6, 11, 6, 1],
  [4, 14, 22, 25, 17, 6, 6, 6, 1],
  [4, 13, 21, 23, 16, 11, 6, 6, 1],
  [4, 13, 21, 23, 21, 6, 6, 6, 1],
  [7, 25, 39, 44, 40, 21, 11, 11, 3],
  [3, 12, 19, 21, 19, 15, 5, 5, 1],
  [3, 11, 18, 20, 18, 14, 10, 5, 1],
  [2, 2, 2, 2, 2, 2, 2, 2, 2],
  [2, 4, 3, 2, 2, 2, 2, 2, 2],
  [2, 3, 3, 3, 3, 2, 2, 2, 2],
  [1, 3, 2, 3, 2, 3, 2, 1, 1],
  [1, 2, 2, 2, 2, 2, 2, 2, 2],
  [2, 5, 3, 3, 2, 2, 2, 2, 2],
  [1, 4, 2, 2, 3, 2, 1, 1, 1],
  [1, 4, 2, 2, 2, 2, 2, 2, 1],
  [1, 4, 5, 3, 1, 1, 1, 1, 1],
  [1, 4, 4, 3, 2, 2, 1, 1, 1],
  [1, 3, 4, 2, 2, 2, 2, 2, 1],
  [1, 4, 2, 2, 4, 2, 2, 1, 1],
  [1, 3, 2, 2, 3, 2, 2, 2, 2],
  [1, 3, 2, 2, 3, 4, 2, 1, 1],
  [1, 3, 2, 2, 3, 4, 2, 2, 2],
  [1, 3, 4, 2, 3, 4, 2, 1, 1],
  [1, 2, 3, 2, 2, 3, 2, 2, 2],
  [1, 6, 2, 2, 2, 1, 1, 1, 1],
  [1, 5, 2, 2, 2, 2, 2, 1, 1],
  [1, 4, 2, 2, 2, 2, 2, 2, 2],
  [1, 4, 2, 2, 2, 3, 2, 2, 1],
  [1, 3, 2, 2, 2, 3, 4, 2, 1],
  [1, 5, 4, 3, 2, 1, 1, 1, 1],
  [1, 4, 4, 2, 2, 2, 2, 1, 1],
  [1, 3, 4, 2, 2, 2, 2, 2, 2],
  [1, 3, 4, 2, 2, 3, 2, 2, 1],
  [1, 3, 3, 2, 2, 2, 3, 2, 1],
  [1, 4, 6, 2, 2, 1, 1, 1, 1],
  [1, 3, 5, 2, 2, 2, 2, 1, 1],
  [1, 3, 5, 2, 2, 2, 2, 2, 2],
  [1, 3, 5, 2, 2, 2, 2, 2, 1],
  [1, 3, 5, 2, 2, 2, 3, 2, 1],
  [1, 4, 5, 4, 2, 1, 1, 1, 1],
  [1, 3, 5, 4, 2, 2, 2, 1, 1],
  [1, 3, 4, 4, 2, 1, 2, 1, 2],
  [1, 3, 4, 4, 2, 2, 2, 2, 1],
  [1, 2, 4, 3, 2, 2, 3, 2, 1],
  [1, 3, 2, 2, 2, 3, 2, 2, 2],
  [1, 3, 2, 2, 2, 3, 3, 2, 2],
  [1, 3, 2, 2, 2, 3, 5, 2, 2],
  [1, 2, 2, 2, 2, 2, 4, 3, 2],
  [1, 3, 3, 2, 2, 3, 3, 2, 2],
  [1, 2, 3, 2, 2, 2, 4, 2, 2],
  [1, 2, 3, 2, 2, 2, 4, 3, 2],
  [1, 2, 4, 2, 2, 2, 4, 2, 2],
  [1, 2, 4, 2, 2, 2, 4, 3, 2],
  [1, 2, 3, 3, 2, 2, 3, 3, 2],
  [1, 6, 2, 2, 2, 2, 1, 1, 1],
  [1, 5, 2, 2, 2, 2, 2, 2, 1],
  [1, 4, 2, 2, 2, 2, 3, 2, 2],
  [1, 4, 2, 2, 2, 2, 2, 4, 2],
  [1, 5, 4, 2, 2, 2, 1, 1, 1],
  [1, 4, 4, 2, 2, 2, 2, 2, 1],
  [1, 4, 3, 2, 2, 2, 2, 2, 2],
  [1, 3, 3, 2, 2, 2, 2, 3, 2],
  [1, 4, 4, 2, 4, 2, 1, 1, 1],
  [1, 4, 3, 2, 3, 2, 2, 2, 1],
  [1, 3, 3, 2, 3, 2, 2, 2, 2],
  [1, 3, 3, 2, 3, 2, 2, 3, 2],
  [1, 4, 5, 2, 2, 2, 1, 1, 1],
  [1, 4, 5, 2, 2, 2, 2, 2, 1],
  [1, 3, 5, 2, 2, 2, 2, 2, 2],
  [1, 3, 4, 2, 2, 2, 2, 3, 2],
  [1, 4, 5, 4, 2, 2, 1, 1, 1],
  [1, 3, 4, 4, 2, 2, 1, 2, 1],
  [1, 3, 4, 3, 2, 1, 2, 2, 2],
  [1, 3, 4, 3, 2, 1, 2, 3, 2],
  [1, 4, 6, 2, 2, 2, 1, 1, 1],
  [1, 3, 6, 2, 2, 2, 1, 2, 1],
  [1, 3, 5, 2, 2, 2, 2, 2, 2],
  [1, 3, 5, 2, 2, 2, 2, 3, 2],
  [1, 3, 6, 4, 2, 2, 1, 1, 1],
  [1, 3, 5, 3, 2, 2, 1, 2, 1],
  [1, 3, 5, 3, 2, 2, 2, 2, 2],
  [1, 2, 5, 3, 2, 2, 2, 3, 2],
  [1, 3, 5, 5, 2, 2, 1, 1, 1],
  [1, 3, 5, 5, 2, 2, 1, 2, 1],
  [1, 2, 4, 4, 2, 2, 2, 2, 2],
  [2, 6, 10, 10, 4, 4, 4, 7, 4],
  [1, 3, 5, 5, 3, 2, 1, 1, 1],
  [1, 3, 4, 4, 3, 2, 1, 2, 1],
  [2, 6, 10, 10, 7, 4, 4, 4, 4],
  [2, 5, 9, 9, 7, 4, 3, 7, 4],
  [1, 6, 2, 2, 2, 2, 2, 1, 1],
  [1, 5, 2, 2, 2, 2, 2, 2, 2],
  [1, 5, 4, 2, 2, 2, 2, 1, 1],
  [1, 4, 3, 2, 2, 2, 2, 2, 2],
  [1, 4, 3, 2, 3, 2, 2, 1, 1],
  [1, 4, 3, 2, 3, 2, 2, 1, 2],
  [1, 4, 5, 2, 2, 2, 2, 1, 1],
  [1, 4, 5, 2, 2, 2, 2, 1, 2],
  [1, 4, 5, 2, 2, 3, 2, 1, 1],
  [1, 3, 4, 2, 2, 3, 2, 1, 2],
  [1, 4, 5, 4, 2, 2, 2, 1, 1],
  [1, 4, 4, 3, 2, 2, 2, 1, 2],
  [1, 4, 4, 3, 2, 3, 2, 1, 1],
  [1, 3, 4, 3, 2, 3, 2, 1, 2],
  [1, 4, 6, 2, 2, 2, 2, 1, 1],
  [1, 3, 5, 2, 2, 2, 1, 1, 2],
  [1, 4, 5, 3, 2, 2, 2, 1, 1],
  [1, 3, 5, 3, 2, 2, 1, 1, 2],
  [1, 3, 5, 5, 2, 2, 1, 1, 1],
  [1, 3, 4, 4, 2, 2, 1, 1, 2],
  [1, 3, 4, 4, 3, 2, 1, 1, 1],
  [1, 3, 4, 4, 3, 2, 1, 1, 2],
  [1, 4, 7, 2, 2, 2, 2, 1, 1],
  [1, 3, 6, 2, 2, 2, 2, 1, 2],
  [1, 3, 6, 3, 2, 2, 2, 1, 1],
  [1, 3, 6, 3, 2, 2, 2, 1, 2],
  [1, 3, 6, 3, 2, 3, 2, 1, 1],
  [1, 3, 5, 3, 2, 3, 2, 1, 2],
  [1, 3, 6, 4, 2, 2, 2, 1, 1],
  [1, 3, 5, 4, 2, 2, 1, 1, 2],
  [1, 3, 5, 4, 3, 2, 1, 1, 1],
  [1, 3, 5, 4, 3, 1, 1, 1, 2],
  [1, 3, 5, 5, 2, 2, 2, 1, 1],
  [1, 3, 5, 5, 1, 1, 1, 1, 2],
  [1, 3, 5, 5, 3, 1, 1, 1, 1],
  [3, 12, 21, 23, 13, 7, 7, 5, 9],
  [2, 6, 11, 12, 10, 3, 3, 1, 1],
  [1, 5, 10, 11, 9, 3, 3, 2, 4],
  [1, 6, 10, 11, 9, 6, 3, 1, 1],
  [1, 5, 9, 10, 9, 6, 3, 2, 4],
  [1, 6, 2, 2, 2, 2, 2, 2, 1],
  [1, 5, 4, 2, 2, 2, 2, 2, 1],
  [1, 5, 3, 2, 3, 2, 2, 2, 1],
  [1, 4, 3, 2, 3, 2, 3, 2, 1],
  [1, 5, 5, 2, 2, 2, 2, 2, 1],
  [1, 4, 4, 2, 2, 3, 2, 2, 1],
  [1, 4, 4, 4, 2, 2, 2, 2, 1],
  [1, 4, 4, 3, 2, 3, 2, 1, 1],
  [1, 4, 4, 2, 2, 4, 2, 2, 1],
  [1, 3, 4, 2, 2, 4, 3, 2, 1],
  [1, 3, 3, 3, 2, 3, 3, 2, 1],
  [1, 4, 6, 2, 2, 2, 2, 2, 1],
  [1, 4, 5, 2, 2, 2, 3, 2, 1],
  [1, 4, 5, 3, 2, 2, 1, 1, 1],
  [1, 3, 5, 3, 2, 2, 2, 2, 1],
  [1, 3, 5, 5, 2, 2, 1, 1, 1],
  [1, 3, 4, 4, 2, 2, 2, 2, 1],
  [1, 3, 4, 4, 3, 2, 1, 1, 1],
  [1, 3, 4, 4, 3, 1, 2, 1, 1],
  [1, 4, 6, 2, 2, 2, 2, 1, 1],
  [1, 3, 6, 3, 2, 2, 2, 1, 1],
  [1, 3, 5, 3, 2, 3, 2, 1, 1],
  [1, 3, 5, 4, 2, 2, 2, 1, 1],
  [1, 3, 5, 4, 3, 1, 1, 1, 1],
  [1, 3, 5, 5, 1, 1, 1, 1, 1],
  [1, 3, 5, 5, 3, 1, 1, 1, 1],
  [1, 3, 4, 5, 4, 1, 1, 1, 1],
  [1, 6, 10, 11, 9, 6, 3, 2, 1],
  [1, 3, 7, 2, 2, 2, 2, 2, 1],
  [1, 3, 6, 3, 2, 2, 2, 2, 1],
  [1, 3, 6, 3, 2, 3, 2, 1, 1],
  [1, 3, 6, 4, 2, 2, 1, 1, 1],
  [2, 7, 13, 9, 4, 4, 6, 4, 2],
  [2, 7, 14, 9, 7, 4, 3, 3, 1],
  [3, 13, 25, 17, 13, 7, 12, 7, 3],
  [2, 7, 13, 12, 4, 4, 4, 3, 2],
  [3, 13, 25, 23, 13, 7, 7, 6, 3],
  [3, 12, 23, 22, 18, 6, 6, 6, 3],
  [1, 6, 11, 10, 9, 6, 3, 3, 1],
  [2, 6, 12, 15, 3, 3, 3, 3, 1],
  [3, 12, 23, 27, 12, 6, 6, 6, 3],
  [3, 12, 22, 25, 12, 6, 12, 6, 3],
  [3, 12, 22, 25, 17, 6, 6, 6, 3],
  [1, 5, 10, 12, 8, 6, 3, 3, 1],
  [1, 5, 10, 12, 11, 3, 3, 3, 1],
  [1, 5, 10, 11, 10, 5, 3, 3, 1],
  [1, 5, 9, 11, 10, 8, 3, 3, 1],
  [1, 5, 9, 10, 9, 7, 5, 2, 1],
  [1, 6, 2, 2, 2, 2, 2, 2, 2],
  [1, 5, 3, 2, 2, 2, 2, 2, 2],
  [1, 5, 3, 2, 3, 2, 2, 2, 2],
  [1, 4, 3, 2, 3, 2, 3, 2, 1],
  [1, 5, 4, 2, 2, 2, 2, 2, 2],
  [1, 4, 4, 2, 2, 3, 2, 1, 1],
  [1, 4, 4, 2, 2, 3, 2, 3, 2],
  [1, 4, 4, 3, 2, 1, 1, 1, 1],
  [1, 4, 4, 3, 2, 3, 2, 1, 1],
  [1, 4, 3, 3, 2, 2, 2, 2, 2],
  [1, 4, 4, 2, 2, 4, 2, 2, 1],
  [1, 4, 3, 2, 2, 3, 3, 2, 1],
  [2, 8, 8, 7, 4, 8, 7, 4, 3],
  [1, 4, 5, 2, 2, 2, 1, 1, 1],
  [1, 4, 5, 2, 2, 2, 3, 2, 1],
  [1, 4, 4, 2, 2, 2, 3, 2, 2],
  [2, 8, 10, 4, 4, 4, 8, 7, 4],
  [1, 4, 5, 3, 2, 2, 1, 1, 1],
  [1, 4, 4, 3, 2, 2, 2, 2, 1],
  [2, 8, 10, 7, 4, 4, 8, 4, 4],
  [2, 8, 9, 7, 4, 4, 7, 7, 4],
  [1, 4, 4, 4, 2, 2, 1, 1, 1],
  [2, 8, 10, 10, 4, 4, 5, 4, 3],
  [2, 8, 9, 10, 4, 4, 7, 4, 4],
  [3, 14, 17, 18, 7, 7, 13, 13, 7],
  [2, 8, 10, 10, 7, 4, 3, 3, 3],
  [2, 8, 9, 9, 7, 4, 5, 4, 3],
  [3, 14, 17, 18, 13, 7, 14, 7, 7],
  [3, 13, 16, 17, 13, 7, 13, 12, 7],
  [1, 4, 6, 2, 2, 2, 2, 1, 1],
  [1, 4, 6, 2, 2, 2, 2, 2, 2],
  [1, 4, 5, 3, 2, 2, 2, 1, 1],
  [2, 8, 13, 7, 4, 4, 4, 5, 4],
  [2, 8, 13, 7, 4, 7, 4, 3, 3],
  [2, 8, 12, 7, 4, 7, 4, 5, 4],
  [2, 8, 13, 10, 4, 4, 4, 3, 3],
  [2, 8, 12, 10, 4, 4, 3, 5, 4],
  [2, 8, 12, 9, 7, 4, 3, 3, 3],
  [3, 14, 22, 18, 13, 7, 7, 9, 7],
  [2, 8, 12, 13, 4, 4, 4, 3, 3],
  [3, 14, 21, 24, 7, 7, 7, 9, 7],
  [3, 14, 22, 24, 13, 7, 7, 5, 5],
  [3, 13, 20, 22, 13, 7, 7, 9, 7],
  [3, 14, 20, 22, 19, 6, 6, 5, 5],
  [1, 6, 9, 10, 9, 3, 3, 4, 3],
  [1, 6, 9, 10, 9, 6, 3, 2, 2],
  [1, 6, 9, 10, 8, 6, 3, 4, 3],
  [1, 4, 7, 2, 2, 2, 2, 2, 1],
  [2, 8, 15, 7, 4, 4, 4, 4, 3],
  [2, 8, 14, 7, 4, 7, 4, 3, 3],
  [2, 8, 14, 10, 4, 4, 4, 4, 3],
  [3, 14, 26, 18, 7, 7, 12, 7, 5],
  [3, 14, 26, 18, 13, 7, 7, 7, 5],
  [3, 13, 24, 17, 13, 7, 12, 7, 5],
  [3, 14, 26, 24, 7, 7, 7, 7, 5],
  [3, 14, 24, 23, 13, 7, 7, 6, 5],
  [3, 13, 22, 21, 18, 6, 6, 6, 5],
  [3, 12, 21, 20, 17, 12, 6, 6, 4],
  [3, 14, 24, 28, 7, 7, 7, 7, 5],
  [3, 13, 22, 26, 12, 6, 6, 6, 5],
  [1, 6, 10, 12, 6, 3, 6, 3, 2],
  [1, 6, 10, 12, 9, 3, 3, 3, 2],
  [1, 6, 10, 12, 8, 6, 3, 3, 2],
  [2, 12, 20, 23, 22, 6, 6, 6, 4],
  [1, 5, 9, 11, 10, 5, 3, 3, 2],
  [1, 5, 9, 10, 10, 8, 3, 3, 2],
  [1, 5, 8, 10, 9, 7, 5, 2, 2],
  [2, 8, 18, 4, 4, 4, 4, 4, 4],
  [2, 8, 16, 7, 4, 4, 4, 4, 4],
  [2, 7, 15, 6, 4, 6, 4, 3, 3],
  [3, 13, 28, 12, 7, 12, 7, 12, 7],
  [2, 7, 15, 9, 4, 4, 3, 3, 3],
  [3, 13, 28, 17, 7, 7, 12, 7, 6],
  [3, 13, 28, 17, 13, 7, 6, 6, 6],
  [3, 13, 26, 16, 12, 6, 11, 7, 6],
  [3, 13, 26, 16, 6, 6, 16, 6, 6],
  [3, 12, 24, 16, 6, 6, 15, 12, 6],
  [1, 6, 11, 7, 6, 3, 7, 6, 3],
  [3, 14, 28, 23, 7, 7, 7, 6, 6],
  [3, 13, 26, 22, 6, 6, 6, 11, 7],
  [3, 13, 26, 21, 12, 6, 6, 6, 6],
  [3, 12, 24, 20, 12, 6, 6, 11, 6],
  [3, 12, 24, 20, 17, 6, 6, 6, 6],
  [3, 11, 23, 19, 17, 6, 6, 10, 6],
  [5, 23, 46, 38, 33, 23, 11, 11, 11],
  [2, 11, 22, 18, 16, 11, 6, 10, 6],
  [3, 13, 26, 27, 6, 6, 6, 6, 6],
  [3, 12, 24, 25, 12, 6, 6, 6, 6],
  [3, 11, 23, 24, 11, 6, 11, 6, 5],
  [3, 12, 23, 24, 17, 6, 6, 6, 5],
  [2, 11, 22, 22, 16, 11, 6, 6, 5],
  [2, 11, 21, 22, 21, 6, 6, 6, 5],
  [1, 5, 10, 11, 10, 5, 3, 3, 2],
  [1, 5, 10, 10, 9, 7, 3, 3, 2],
  [1, 5, 9, 10, 9, 7, 5, 2, 2],
  [3, 12, 24, 30, 6, 6, 6, 6, 6],
  [3, 12, 23, 28, 11, 6, 6, 6, 6],
  [5, 22, 43, 54, 21, 11, 21, 11, 11],
  [5, 22, 43, 54, 32, 11, 11, 11, 11],
  [2, 10, 20, 25, 15, 5, 5, 10, 6],
  [1, 5, 10, 13, 7, 5, 3, 3, 3],
  [1, 5, 10, 12, 7, 5, 3, 5, 3],
  [2, 11, 20, 25, 20, 5, 5, 5, 5],
  [1, 5, 10, 12, 9, 5, 3, 3, 3],
  [1, 5, 9, 11, 9, 7, 2, 2, 2],
  [1, 5, 9, 11, 9, 7, 5, 2, 2],
  [1, 5, 10, 12, 12, 3, 3, 3, 3],
  [1, 5, 9, 11, 11, 5, 3, 3, 3],
  [1, 5, 9, 11, 11, 5, 2, 5, 2],
  [1, 5, 9, 11, 11, 7, 2, 2, 2],
  [1, 4, 8, 10, 10, 7, 5, 2, 2],
  [1, 4, 8, 10, 10, 9, 2, 2, 2],
  [1, 4, 8, 10, 10, 8, 4, 2, 2],
  [1, 4, 8, 9, 9, 8, 6, 2, 2],
  [1, 4, 7, 9, 9, 8, 6, 4, 2]]

set_option maxRecDepth 4000 in
private lemma fast_len : (genTreesFast 10).length = 719 := by decide
set_option maxRecDepth 4000 in
private lemma cert_len : certs719.length = 719 := by decide
set_option maxRecDepth 4000 in
private lemma chunk_0_ok : checkRange 0 72 (genTreesFast 10) certs719 = true := by decide
set_option maxRecDepth 4000 in
private lemma chunk_1_ok : checkRange 72 144 (genTreesFast 10) certs719 = true := by decide
set_option maxRecDepth 4000 in
private lemma chunk_2_ok : checkRange 144 216 (genTreesFast 10) certs719 = true := by decide
set_option maxRecDepth 4000 in
private lemma chunk_3_ok : checkRange 216 288 (genTreesFast 10) certs719 = true := by decide
set_option maxRecDepth 4000 in
private lemma chunk_4_ok : checkRange 288 360 (genTreesFast 10) certs719 = true := by decide
set_option maxRecDepth 4000 in
private lemma chunk_5_ok : checkRange 360 432 (genTreesFast 10) certs719 = true := by decide
set_option maxRecDepth 4000 in
private lemma chunk_6_ok : checkRange 432 504 (genTreesFast 10) certs719 = true := by decide
set_option maxRecDepth 4000 in
private lemma chunk_7_ok : checkRange 504 576 (genTreesFast 10) certs719 = true := by decide
set_option maxRecDepth 4000 in
private lemma chunk_8_ok : checkRange 576 648 (genTreesFast 10) certs719 = true := by decide
set_option maxRecDepth 4000 in
private lemma chunk_9_ok : checkRange 648 719 (genTreesFast 10) certs719 = true := by decide

private lemma mem_checkRange {lo hi : Nat} {ts : List RTree} {cs : List (List Nat)}
    (h : checkRange lo hi ts cs = true) {k : Nat} (hk1 : lo ≤ k) (hk2 : k < hi)
    (hk3 : k < (ts.zip cs).length) :
    checkOne ((ts.zip cs)[k]'hk3).1 ((ts.zip cs)[k]'hk3).2 = true := by
  simp only [checkRange, List.all_eq_true] at h
  have hmem : (ts.zip cs)[k]'hk3 ∈ ((ts.zip cs).drop lo).take (hi - lo) := by
    have hk_drop : k - lo < ((ts.zip cs).drop lo).length := by simp only [List.length_drop]; omega
    have hk_take : k - lo < (((ts.zip cs).drop lo).take (hi - lo)).length := by
      simp only [List.length_take, List.length_drop]; omega
    have heq : (((ts.zip cs).drop lo).take (hi - lo))[k - lo]'hk_take = (ts.zip cs)[k]'hk3 := by
      simp [List.getElem_take, List.getElem_drop, Nat.add_sub_cancel' hk1]
    rw [← heq]
    exact List.getElem_mem hk_take
  exact h _ hmem

private lemma exists_cert_of_mem (t : RTree) (ht : t ∈ genTreesFast 10) :
    ∃ ls : List Nat, checkOne t ls = true := by
  obtain ⟨k, hk, htk⟩ := List.mem_iff_getElem.mp ht
  have hk719 : k < 719 := by rwa [fast_len] at hk
  have hzip_len : ((genTreesFast 10).zip certs719).length = 719 := by
    simp [List.length_zip, fast_len, cert_len]
  have hk_zip : k < ((genTreesFast 10).zip certs719).length := by omega
  have hfst : (((genTreesFast 10).zip certs719)[k]'hk_zip).1 = t := by
    simp [List.getElem_zip, htk]
  refine ⟨(((genTreesFast 10).zip certs719)[k]'hk_zip).2, ?_⟩
  rw [← hfst]
  by_cases h0 : k < 72
  · exact mem_checkRange chunk_0_ok (by omega) h0 hk_zip
  · by_cases h1 : k < 144
    · exact mem_checkRange chunk_1_ok (by omega) h1 hk_zip
    · by_cases h2 : k < 216
      · exact mem_checkRange chunk_2_ok (by omega) h2 hk_zip
      · by_cases h3 : k < 288
        · exact mem_checkRange chunk_3_ok (by omega) h3 hk_zip
        · by_cases h4 : k < 360
          · exact mem_checkRange chunk_4_ok (by omega) h4 hk_zip
          · by_cases h5 : k < 432
            · exact mem_checkRange chunk_5_ok (by omega) h5 hk_zip
            · by_cases h6 : k < 504
              · exact mem_checkRange chunk_6_ok (by omega) h6 hk_zip
              · by_cases h7 : k < 576
                · exact mem_checkRange chunk_7_ok (by omega) h7 hk_zip
                · by_cases h8 : k < 648
                  · exact mem_checkRange chunk_8_ok (by omega) h8 hk_zip
                  · exact mem_checkRange chunk_9_ok (by omega) hk719 hk_zip

theorem main_impossibility :
    ¬ ∃ v : Fin 10 → EuclideanSpace ℝ (Fin 9), IsMonostable v := by
  rintro ⟨v, hmono⟩
  obtain ⟨T, hsz, hval_nz, hsum0, hvalid⟩ := exists_ltree_of_monostable v hmono
  obtain ⟨T', hmem, hsz', hval', hsum', hvalid'⟩ := exists_canon_ltree 10 T (by omega) hsz hvalid
  obtain ⟨ls, hchk⟩ := exists_cert_of_mem T'.shape hmem
  simp only [checkOne, Bool.and_eq_true, Nat.beq_eq] at hchk
  rcases hchk with ⟨⟨hls_len, _⟩, hbareiss⟩
  cases T' with
  | node x0 cs =>
    simp only [LTree.val] at hval'
    simp only [LTree.sum] at hsum'
    simp only [LTree.shape, RTree.size] at hsz'
    let ys := LTree.nodesList cs
    have hys_len : ys.length = 9 := by
      change (LTree.nodesList cs).length = 9
      have h := (LTree.nodes_len_and_sum.2 cs).1
      omega
    have hys_sum : x0 + ys.sum = 0 := by
      have h := (LTree.nodes_len_and_sum.2 cs).2
      rw [h]; exact hsum'.trans hsum0
    have hparents := toParents_sound.2 cs [x0] 0 (by simp) hvalid'
    simp only [List.length_singleton] at hparents
    have hps_len : (toParents (LTree.shape (.node x0 cs))).length = 9 := by
      simp only [LTree.shape, toParents]
      rw [hparents.2.1]; omega
    have hedge : ∀ k < 9,
        (toParents (LTree.shape (.node x0 cs))).getD k 0 < 10 ∧
        inner ℝ (ys.getD k 0) (ys.getD k 0) ≤
          inner ℝ ((x0 :: ys).getD ((toParents (LTree.shape (.node x0 cs))).getD k 0) 0) (ys.getD k 0) := by
      intro k hk
      have hk' : k < RTree.sizeList (LTree.shapeList cs) := by omega
      have h := hparents.2.2 k hk'
      simp only [LTree.shape, toParents, List.singleton_append] at h ⊢
      refine ⟨?_, h.2⟩
      have hlen10 : (x0 :: ys).length = 10 := by simp [hys_len]
      have h1 := h.1
      change (toParentsList 0 1 (LTree.shapeList cs)).1.getD k 0 < (x0 :: ys).length at h1
      omega
    have hqle := quadUpper_buildUpper_le_zero x0 ys
      (toParents (LTree.shape (.node x0 cs))) ls hys_len hps_len hls_len hys_sum hedge
    have hsound := bareissUpper_sound 9 1
      (buildUpper (toParents (LTree.shape (.node x0 cs))) ls) ys (by omega) hys_len hbareiss
    have hall0 : ∀ y ∈ ys, y = 0 := hsound.2 hqle
    have hys_sum0 : ys.sum = 0 := by
      have hgen : ∀ l : List E9, (∀ y ∈ l, y = 0) → l.sum = 0 := by
        intro l
        induction l with
        | nil => intro _; simp
        | cons y rest ihy =>
          intro h
          simp [h y (by simp), ihy (fun z hz => h z (by simp [hz]))]
      exact hgen ys hall0
    rw [hys_sum0, add_zero] at hys_sum
    exact hval_nz (hval'.symm.trans hys_sum)

end DawsonNineProof

theorem OMA.solution : type_of% @OMA.S_monostable_homogeneous_simplex_dimension_nine.main :=
  DawsonNineProof.main_impossibility
