import PairIndex

namespace GpuPairReceipt

def slot (q j : Nat) (m : Fin 2) : PairIndex.Coord q :=
  (j / 2^q, m, ⟨j % 2^q, Nat.mod_lt _ (Nat.two_pow_pos q)⟩)

def offset (q j : Nat) (m : Fin 2) : Nat :=
  (j / 2^q) * (2^q * 2) + (j % 2^q) + m.val * 2^q

theorem offset_is_encode (q j : Nat) (m : Fin 2) :
    offset q j m = PairIndex.encode (slot q j m) := by
  simp [offset, PairIndex.encode, slot, Nat.mul_add]
  ac_rfl

theorem guarded_pair (n q j : Nat) (target : q < n) (guard : j < 2^(n-1)) :
    offset q j 0 < 2^n ∧ offset q j 1 < 2^n ∧
    offset q j 0 ^^^ 2^q = offset q j 1 := by
  have hb : j / 2^q < 2^(n-(q+1)) := by
    apply (Nat.div_lt_iff_lt_mul (Nat.two_pow_pos q)).2
    have exp : n - 1 = n - (q+1) + q := by omega
    rw [← Nat.pow_add, ← exp]
    exact guard
  simpa [offset_is_encode, slot] using
    PairIndex.pair_spec target hb ⟨j % 2^q, Nat.mod_lt _ (Nat.two_pow_pos q)⟩

theorem disjoint_pair (q j k : Nat) (m r : Fin 2)
    (same : offset q j m = offset q k r) : j = k ∧ m = r := by
  rw [offset_is_encode, offset_is_encode] at same
  have coords := congrArg (PairIndex.decode q) same
  rw [PairIndex.decode_encode, PairIndex.decode_encode] at coords
  have blocks := congrArg Prod.fst coords
  have members := congrArg (fun c : PairIndex.Coord q => c.2.1) coords
  have offsets := congrArg (fun c : PairIndex.Coord q => c.2.2.val) coords
  simp only [slot] at blocks members offsets
  refine ⟨?_, members⟩
  rw [← Nat.mod_add_div j (2^q), ← Nat.mod_add_div k (2^q), blocks, offsets]

theorem coverage (n q i : Nat) (target : q < n) (valid : i < 2^n) :
    ∃ j : Nat, j < 2^(n-1) ∧ ∃ m : Fin 2, offset q j m = i := by
  obtain ⟨⟨b, m, r⟩, hb, encode, _⟩ := PairIndex.unique_coord target valid
  refine ⟨r.val + 2^q * b, ?_, m, ?_⟩
  · have exp : n - 1 = n - (q+1) + q := by omega
    rw [exp, Nat.pow_add, Nat.mul_comm (2^(n-(q+1))) (2^q)]
    have rlt : r.val < 2^q := r.isLt
    have lift : 2^q * (b+1) ≤ 2^q * 2^(n-(q+1)) := Nat.mul_le_mul_left _ (by omega)
    rw [Nat.mul_succ] at lift
    omega
  · rw [offset_is_encode, ← encode]
    congr 1
    simp [slot, Nat.add_mul_div_left _ _ (Nat.two_pow_pos q), Nat.div_eq_of_lt r.isLt,
          Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt r.isLt]

/-- info: 'GpuPairReceipt.guarded_pair' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms guarded_pair
/-- info: 'GpuPairReceipt.disjoint_pair' depends on axioms: [propext] -/
#guard_msgs in
#print axioms disjoint_pair
/-- info: 'GpuPairReceipt.coverage' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms coverage

end GpuPairReceipt
