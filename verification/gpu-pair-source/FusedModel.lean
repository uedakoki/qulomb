import U32Geometry


namespace FusedMetal

abbrev C := Rat × Rat
abbrev Matrix := Bool → Bool → C

def add (x y : C) : C := (x.1+y.1,x.2+y.2)
def mul (x y : C) : C := (x.1*y.1-x.2*y.2,x.1*y.2+x.2*y.1)

def set (j : Nat) (q : Nat) (b : Bool) : Nat :=
  j ^^^ (if j.testBit q ^^ b then 1 <<< q else 0)

def applyAt (matrix : Matrix) (q : Nat) (s : Nat → C) (j : Nat) : C :=
  add (mul (matrix (j.testBit q) false) (s (set j q false)))
      (mul (matrix (j.testBit q) true) (s (set j q true)))

def flipAt (j q : Nat) (flip : Bool) : Nat :=
  j ^^^ (if flip then 1 <<< q else 0)

theorem flip_bounded {j q n : Nat} (h : j < 2^n) (qOK : q < n) (flip : Bool) :
    flipAt j q flip < 2^n := by
  apply Nat.xor_lt_two_pow h
  cases flip
  · exact Nat.two_pow_pos _
  · simpa [Nat.one_shiftLeft] using Nat.pow_lt_pow_right (by decide : 1 < 2) qOK

theorem test_flip {j q k : Nat} (flip : Bool) :
    (flipAt j q flip).testBit k = (j.testBit k ^^ (flip && decide (q = k))) := by
  rw [flipAt, Nat.testBit_xor]
  cases flip <;> simp [Nat.one_shiftLeft, Nat.testBit_two_pow]

theorem flip_bit_selection (j q : Nat) (flip : Bool) :
    (flipAt j q flip).testBit q = (j.testBit q ^^ flip) := by
  simp [test_flip]

theorem set_selection (j q : Nat) (b : Bool) : (set j q b).testBit q = b := by
  change (flipAt j q (j.testBit q ^^ b)).testBit q = b
  rw [flip_bit_selection]
  cases j.testBit q <;> cases b <;> decide

theorem set_other {j q k : Nat} (ne : q ≠ k) (b : Bool) :
    (set j q b).testBit k = j.testBit k := by
  change (flipAt j q (j.testBit q ^^ b)).testBit k = j.testBit k
  simp [test_flip, ne]

theorem set_swap {q r : Nat} (ne : q ≠ r) (j : Nat) (a b : Bool) :
    set (set j q a) r b = set (set j r b) q a := by
  apply Nat.eq_of_testBit_eq
  intro k
  by_cases qk : q = k
  · subst k
    simp [set_selection, set_other (Ne.symm ne)]
  by_cases rk : r = k
  · subst k
    simp [set_selection, set_other ne]
  simp [set_other qk, set_other rk]

theorem flip_select (j q : Nat) (b : Bool) : flipAt j q b = set j q (j.testBit q ^^ b) := by
  unfold flipAt set
  cases j.testBit q <;> cases b <;> rfl

theorem kernel_row_bits (j q : Nat) : ((j >>> q) &&& 1) = (j.testBit q).toNat := by
  rw [Nat.and_one_is_mod]
  have one := Nat.mod_two_eq_one_iff_testBit_zero (x := j >>> q)
  rw [Nat.testBit_shiftRight, Nat.add_zero] at one
  cases bit : j.testBit q
  · simp [bit] at one
    rcases Nat.mod_two_eq_zero_or_one (j >>> q) with z | o
    · exact z
    · omega
  · exact one.mpr bit

-- An abstract tensor element: aq/bq are the MSL target-lane order, not sorted.
def coefficients (a b : Matrix) (rowA rowB colA colB : Bool) : C :=
  mul (a rowA colA) (b rowB colB)

def kernelTerm (a b : Matrix) (aq bq j : Nat) (s : Nat → C) (f g : Bool) : C :=
  let ra := j.testBit aq
  let rb := j.testBit bq
  mul (coefficients a b ra rb (ra ^^ f) (rb ^^ g)) (s (flipAt (flipAt j aq f) bq g))

-- Arrival order in the captured loop is 00,10,01,11, with a as the low bit.
def kernelSum (a b : Matrix) (aq bq j : Nat) (s : Nat → C) : C :=
  let term := kernelTerm a b aq bq j s
  add (add (add (term false false) (term true false)) (term false true)) (term true true)

theorem tensor_is_sequence {aq bq : Nat} (ne : aq ≠ bq) (a b : Matrix) (j : Nat) (s : Nat → C) :
    kernelSum a b aq bq j s = applyAt b bq (applyAt a aq s) j := by
  simp only [kernelSum, kernelTerm, coefficients, applyAt, flip_select, set_other (Ne.symm ne),
    set_other ne, set_swap ne j]
  cases j.testBit aq <;> cases j.testBit bq <;> simp <;>
    apply Prod.ext <;> simp [add, mul] <;> grind


-- In this captured U32 and 1D configuration, integer casts and arithmetic
-- preserve the admitted lane and memory indices. They do not run for
-- out-of-range lanes, which the source decoder checks separately.
theorem captured_integer_geometry {b l n a q hiA hiB : Nat}
    (block : b < 2^27) (lane : l < 32) (width : n ≤ 31)
    (validA : a < n) (validQ : q < n) (inside : b*32 + l < 2^n)
    (flipA flipB : Bool) :
    let j := CapturedU32.u32 (CapturedU32.u32 (b*32) + l)
    let ta := CapturedU32.mslStride a hiA
    let tb := CapturedU32.mslStride q hiB
    let input := flipAt (flipAt j ta flipA) tb flipB
    j = b*32 + l ∧ ta = a ∧ tb = q ∧ input < 2^n ∧ 4*input + 4 ≤ 4 * 2^n := by
  have hj : b*32 + l < 2^32 := by omega
  have hta : a < 2^32 := by omega
  have htb : q < 2^32 := by omega
  have hr : flipAt (flipAt (b*32 + l) a flipA) q flipB < 2^n :=
    flip_bounded (flip_bounded inside validA _) validQ _
  simp [CapturedU32.u32, Nat.mod_eq_of_lt hj, Nat.mod_eq_of_lt (show b*32 < 2^32 by omega),
    CapturedU32.msl_stride_low hta, CapturedU32.msl_stride_low htb, hr]
  omega

theorem different_combinations {a b j : Nat} (hne : a ≠ b) (f g f' g' : Bool)
    (hsame : flipAt (flipAt j a f) b g = flipAt (flipAt j a f') b g') : f = f' ∧ g = g' := by
  have first := congrArg (fun x : Nat => x.testBit a) hsame
  have second := congrArg (fun x : Nat => x.testBit b) hsame
  simp [test_flip, Ne.symm hne] at first
  simp [test_flip, hne] at second
  exact ⟨by cases j.testBit a <;> simp_all, by cases j.testBit b <;> simp_all⟩

/-- info: 'FusedMetal.captured_integer_geometry' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms captured_integer_geometry

/-- info: 'FusedMetal.different_combinations' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms different_combinations

end FusedMetal
