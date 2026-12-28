namespace SequentialShots

open Measurement

/-- A realized sequence of target measurements retains exactly the
    compatible basis indices. Scalar renormalization is handled separately. -/
def surviving (chosen : Nat) (basis : Nat) : List Nat → Bool
  | [] => true
  | q :: qs => (basis.testBit q == chosen.testBit q) && surviving chosen basis qs

theorem packed_projection (chosen basis : Nat) (qs : List Nat) :
    surviving chosen basis qs = true ↔ pack basis qs = pack chosen qs := by
  induction qs with
  | nil => simp [surviving, pack]
  | cons q qs ih =>
    simp only [surviving, Bool.and_eq_true, beq_iff_eq, ih, pack]
    cases basis.testBit q <;> cases chosen.testBit q <;> simp <;> omega

/-- Later single-bit writes supersede even a non-contiguous measurement
    of the same destination. Untouched destinations retain the original bit. -/
theorem after_writes (basis : Nat) (qs cs : List Nat) (unique : cs.Nodup)
    (width : qs.length = cs.length) (i : Nat) (hi : i < qs.length)
    (later : List (Nat × Bool)) :
    let c := cs[i]'(width ▸ hi)
    applyClassicalWrites (write (pack basis qs) cs).testBit later c =
      ((later.reverse.find? (fun w => w.1 == c)).map Prod.snd).getD (basis.testBit qs[i]) := by
  dsimp only
  rw [classical_last_write_wins, paired_bit basis qs cs unique width i hi]

#print axioms packed_projection
#print axioms after_writes

end SequentialShots
