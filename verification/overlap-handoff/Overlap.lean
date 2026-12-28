-- QURI-OV-001/002. The Python AST check emits the audited fragment after
-- ScalarAngle.lean. Values here are exact rationals for finite represented inputs.
namespace Overlap
open ScalarAngle

-- A rejected type has no width. Different pairs need not have the same width.
def compatible : List (Option Nat) → List (Option Nat) → Prop
  | [], [] => True
  | some k :: ks, some b :: bs => k = b ∧ compatible ks bs
  | _, _ => False

theorem accepted_iff (ks bs : List (Option Nat)) (n : Nat) :
    pyAccept ks bs n = true ↔ ks.length = n ∧ compatible ks bs := by
  induction ks generalizing bs n with
  | nil => cases bs <;> simp [pyAccept, compatible]
  | cons k ks ih =>
    cases bs with
    | nil => simp [pyAccept, compatible]
    | cons b bs =>
      have h := ih bs ks.length
      simp [pyAccept] at h
      cases k <;> cases b <;> simp [pyAccept, compatible] <;> grind

-- Independently expand the real and imaginary components of the inner product.
def realPart (p : C × C) := p.1.1 * p.2.1 + p.1.2 * p.2.2
def imagPart (p : C × C) := p.1.1 * p.2.2 - p.1.2 * p.2.1
def reference (a : Pair) : Rat :=
  let re := (a.map realPart).sum
  let im := (a.map imagPart).sum
  re * re + im * im

private theorem dot_eq (a : Pair) (z : C) :
    a.foldl (fun acc p => add acc (inner p.1 p.2)) z =
      (z.1 + (a.map realPart).sum, z.2 + (a.map imagPart).sum) := by
  induction a generalizing z with
  | nil => simp [Rat.add_zero]
  | cons p ps ih =>
    rw [List.foldl_cons, ih]
    simp only [List.map_cons, List.sum_cons, realPart, imagPart, inner, phaseMul, add]
    congr 1 <;> grind

theorem single (a : Pair) : pyValue a = reference a := by
  simp [pyValue, pyVdot, dot_eq, normSquared, reference, Rat.zero_add]

theorem swap (a : Pair) : pyValue (a.map Prod.swap) = pyValue a := by
  have hr : realPart ∘ Prod.swap = realPart := by
    funext p
    simp [realPart]
    grind
  have hi : ((a.map Prod.swap).map imagPart).sum = -(a.map imagPart).sum := by
    induction a <;> simp_all [imagPart] <;> grind
  simp only [single, reference, hi]
  simp only [List.map_map, hr]
  grind

-- A self-overlap is the square of the represented mass, not a hardcoded one.
theorem self (xs : List C) :
    pyValue (xs.map (fun x => (x, x))) =
      (xs.map normSquared).sum * (xs.map normSquared).sum := by
  have hi : ((xs.map (fun x => (x, x))).map imagPart).sum = 0 := by
    induction xs <;> simp_all [imagPart] <;> grind
  simp only [single, reference, hi]
  simp only [List.map_map]
  change (xs.map normSquared).sum * (xs.map normSquared).sum + 0 * 0 = _
  grind

theorem weighted (rows : List (Pair × C)) (z : C) :
    pySum rows z =
      (z.1 + (rows.map (fun r => r.2.1 * reference r.1)).sum,
       z.2 + (rows.map (fun r => r.2.2 * reference r.1)).sum) := by
  unfold pySum
  induction rows generalizing z with
  | nil => simp [Rat.add_zero]
  | cons r rs ih =>
    rw [List.foldl_cons, ih]
    simp only [single, List.map_cons, List.sum_cons, add, scale]
    congr 1 <;> grind

-- The native state contract supplies the common dimension of each successful
-- pair. The adapter cannot manufacture equal lengths by truncating a bad result.
theorem no_truncation {k b : List C} (n : Nat)
    (hk : k.length = 2^n) (hb : b.length = 2^n) :
    (b.zip k).length = 2^n := by simp [hk, hb]

variable {E : Type}

private def failure : Except E (List C) → Option E
  | .error e => some e
  | .ok _ => none

private def goodRow : Job E → Option (Pair × C)
  | (.ok k, .ok b, w) => some (b.zip k, w)
  | _ => none

-- The first error in the ordered sequence of calls wins, or every paired
-- state contributes exactly once, including repeated states and zero weights.
theorem first_error_or_weighted (jobs : List (Job E)) (z : C) :
    pyLoop jobs z =
      match (jobs.flatMap (fun j => [j.1, j.2.1])).findSome? failure with
      | some e => .error e
      | none => .ok (pySum (jobs.filterMap goodRow) z) := by
  induction jobs generalizing z with
  | nil => rfl
  | cons j js ih =>
    obtain ⟨ket, bra, w⟩ := j
    cases ket <;> cases bra <;> simp [pyLoop, failure, goodRow, List.findSome?, pySum, ih]

#print axioms first_error_or_weighted
#print axioms no_truncation

-- Per component, charge local product/addition errors as well as the error
-- in the computed squared overlap. Neither mass nor weights are bounded by 1.
theorem weighted_step {acc ideal w p q term next e d m r : Rat}
    (prior : close acc ideal e) (score : close p q d)
    (mul : close term (w*p) m) (plus : close next (acc+term) r) :
    close next (ideal+w*q) (e + (if 0 ≤ w then w else -w)*d + m + r) := by
  unfold close at *
  split
  next hw =>
    have lo := Rat.mul_le_mul_of_nonneg_left score.1 hw
    have hi := Rat.mul_le_mul_of_nonneg_left score.2 hw
    grind
  next hw =>
    have hw' : 0 ≤ -w := by grind
    have lo := Rat.mul_le_mul_of_nonneg_left score.1 hw'
    have hi := Rat.mul_le_mul_of_nonneg_left score.2 hw'
    grind

#print axioms weighted_step
#print axioms accepted_iff
#print axioms single
#print axioms swap
#print axioms self
#print axioms weighted

end Overlap
