-- SV-001: block number, pair member (low/high), offset within the half-block.
namespace PairIndex

abbrev Coord (target : Nat) := Nat × Fin 2 × Fin (2 ^ target)

def decode (target i : Nat) : Coord target :=
  let s := 2 ^ target
  (i / s / 2, ⟨i / s % 2, Nat.mod_lt _ (by decide)⟩,
    ⟨i % s, Nat.mod_lt _ (Nat.two_pow_pos target)⟩)

def encode {target : Nat} (c : Coord target) : Nat :=
  c.2.2.val + 2 ^ target * (c.2.1.val + 2 * c.1)

theorem encode_decode (target i : Nat) : encode (decode target i) = i := by
  simp only [encode, decode, Nat.mod_add_div]

theorem decode_encode (target : Nat) (c : Coord target) : decode target (encode c) = c := by
  obtain ⟨block, member, offset⟩ := c
  simp [encode, decode, Nat.add_mul_div_left _ _ (Nat.two_pow_pos target),
    Nat.add_mul_div_left _ _ (by decide : 0 < 2), Nat.div_eq_of_lt offset.isLt,
    Nat.div_eq_of_lt member.isLt, Nat.add_mul_mod_self_left,
    Nat.mod_eq_of_lt offset.isLt, Nat.mod_eq_of_lt member.isLt]

-- A whole block fits exactly when its number is below the block count.
theorem encode_lt_iff {n q : Nat} (hq : q < n) (c : Coord q) :
    encode c < 2 ^ n ↔ c.1 < 2 ^ (n - (q + 1)) := by
  have size : 2 ^ n = 2 ^ (n - (q + 1)) * 2 * 2 ^ q := by
    rw [← Nat.pow_succ, ← Nat.pow_add, Nat.succ_add, ← Nat.add_succ,
        Nat.sub_add_cancel hq]
  conv => rhs; rw [← decode_encode q c]
  simp only [decode, Nat.div_lt_iff_lt_mul (by decide : 0 < 2),
    Nat.div_lt_iff_lt_mul (Nat.two_pow_pos q), size]

theorem unique_coord {n q i : Nat} (hq : q < n) (hi : i < 2 ^ n) :
    ∃ c : Coord q, c.1 < 2 ^ (n - (q + 1)) ∧ encode c = i ∧
      ∀ d : Coord q, encode d = i → d = c := by
  refine ⟨decode q i, (encode_lt_iff hq _).mp ?_, encode_decode q i, ?_⟩
  · rwa [encode_decode]
  · intro d hd
    rw [← hd, decode_encode]

-- Both members are in range and differ in exactly the target bit.
theorem pair_spec {n q b : Nat} (hq : q < n) (hb : b < 2 ^ (n - (q + 1))) (r : Fin (2 ^ q)) :
    let lo := encode (target := q) (b, 0, r)
    let hi := encode (target := q) (b, 1, r)
    lo < 2 ^ n ∧ hi < 2 ^ n ∧ lo ^^^ 2 ^ q = hi := by
  refine ⟨(encode_lt_iff hq _).mpr hb, (encode_lt_iff hq _).mpr hb, ?_⟩
  refine (encode_decode q _).symm.trans (congrArg encode ?_)
  simp [Fin.ext_iff, decode, encode, Nat.xor_mod_two_pow, Nat.xor_div_two_pow, Nat.xor_div_two,
    Nat.div_self (Nat.two_pow_pos q), Nat.add_mul_mod_self_left,
    Nat.add_mul_div_left _ _ (Nat.two_pow_pos q), Nat.div_eq_of_lt r.isLt,
    Nat.mod_eq_of_lt r.isLt]

example : decode 2 13 = (1, 1, 1) := by decide
example : decode 2 9 = (1, 0, 1) := by decide

/-- info: 'PairIndex.encode_decode' depends on axioms: [propext] -/
#guard_msgs in
#print axioms encode_decode
/-- info: 'PairIndex.decode_encode' depends on axioms: [propext] -/
#guard_msgs in
#print axioms decode_encode
/-- info: 'PairIndex.encode_lt_iff' depends on axioms: [propext] -/
#guard_msgs in
#print axioms encode_lt_iff
/-- info: 'PairIndex.unique_coord' depends on axioms: [propext] -/
#guard_msgs in
#print axioms unique_coord
/-- info: 'PairIndex.pair_spec' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms pair_spec

end PairIndex
