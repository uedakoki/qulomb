namespace QuriBasis
open Measurement ScalarAngle Marginal

-- A validated local table. The phase belongs to the destination row.
structure Table (width : Nat) where
  perm : Fin (2^width) → Fin (2^width)
  injective : ∀ i j, perm i = perm j → i = j
  phase : Fin (2^width) → Rat × Rat
  unit : ∀ j, normSquared (phase j) = 1

def destination (qs : List Nat) (t : Table qs.length) (x : Nat) :=
  t.perm ⟨pack x qs, pack_lt x qs⟩

def applyBasis (qs controls : List Nat) (expected : Nat) (t : Table qs.length)
    (x : Nat) (a : Rat × Rat) : Nat × (Rat × Rat) :=
  if pack x controls = expected then
    let j := destination qs t x
    ((x ^^^ write (pack x qs) qs) ||| write j.val qs, phaseMul (t.phase j) a)
  else (x, a)

theorem control_miss (qs cs : List Nat) (v x : Nat) (t : Table qs.length) (a : Rat × Rat)
    (miss : pack x cs ≠ v) : applyBasis qs cs v t x a = (x, a) := by
  simp [applyBasis, miss]

theorem control_hit (qs cs : List Nat) (v x : Nat) (t : Table qs.length) (a : Rat × Rat)
    (valid : qs.Nodup) (hit : pack x cs = v) :
    let result := applyBasis qs cs v t x a
    let j := destination qs t x
    (∀ k (h : k < qs.length), result.1.testBit qs[k] = j.val.testBit k) ∧
      (∀ q ∉ qs, result.1.testBit q = x.testBit q) ∧
      result.2 = phaseMul (t.phase j) a ∧ normSquared result.2 = normSquared a := by
  simp only [applyBasis, hit, ite_true, phase_product_norm, t.unit, Rat.one_mul, and_true]
  constructor
  · intro k h
    rw [Nat.testBit_or, Nat.testBit_xor, paired_bit _ _ _ valid rfl k h,
      written_bit _ _ valid k h]
    simp
  · intro q h
    simp [Nat.testBit_or, Nat.testBit_xor, unwritten _ _ _ h]

-- The same packed control word describes the event for a partial measurement.
def partialMass (weights : Weights) (qs : List Nat) (v : Nat) : Rat :=
  ((weights.filter fun w => w.1 &&& selectedMask qs == write v qs).map Prod.snd).sum

theorem partial_bin (weights : Weights) (qs : List Nat) (v : Nat)
    (valid : qs.Nodup) (bound : v < 2^qs.length) :
    partialMass weights qs v = reference (fun x => pack x qs) weights v := by
  unfold partialMass reference
  congr 2
  apply List.filter_congr
  intro w _
  apply Bool.eq_iff_iff.mpr
  simp [selected_iff_pack qs valid w.1 v bound]

theorem empty_mass (weights : Weights) :
    partialMass weights [] 0 = (weights.map Prod.snd).sum := by
  rw [partial_bin weights [] 0 (by simp) (by decide)]
  simp [reference, pack, List.filter_eq_self.mpr]

end QuriBasis
