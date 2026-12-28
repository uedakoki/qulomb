
namespace FusedMetal

theorem captured_is_tensor (a b : Bool) (ma mb : Matrix) (s : Bool → Bool → C) :
    let take := fun p q => mul (coefficients ma mb a b (a ^^ p) (b ^^ q)) (s (a ^^ p) (b ^^ q))
    captured a b ma mb s = add (add (add (take false false) (take true false))
        (take false true)) (take true true) := by
  cases a <;> cases b <;> apply Prod.ext <;> simp [captured, coefficients, mul, add] <;> grind

theorem captured_acts_in_sequence (aq bq : Nat) (ne : aq ≠ bq)
    (ma mb : Matrix) (j : Nat) (state : Nat → C) :
    captured (decide ((j >>> aq) &&& 1 = 1)) (decide ((j >>> bq) &&& 1 = 1))
      ma mb (fun a b => state (set (set j aq a) bq b)) =
      applyAt mb bq (applyAt ma aq state) j := by
  simp only [kernel_row_bits, Bool.toNat_eq_one, Bool.decide_eq_true]
  rw [captured_is_tensor, ← tensor_is_sequence ne]
  simp only [kernelSum, kernelTerm, flip_select, set_other ne]

/-- info: 'FusedMetal.captured_acts_in_sequence' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms captured_acts_in_sequence

end FusedMetal
