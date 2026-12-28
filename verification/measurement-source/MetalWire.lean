namespace MetalWire

-- Each pair of native u32 lanes carries one logical 64-bit digit in low/high order.
theorem word_is_exact (lo hi : Nat) (low : lo < 2^32) :
    wireJoin lo hi = lo + 2^32 * hi := by
  rw [wireJoin, show wireShift = 32 by rfl, concat_eq_add hi lo 32 low, Nat.add_comm]

theorem word_is_in_range (lo hi : Nat) (low : lo < 2^32) (high : hi < 2^32) :
    wireJoin lo hi < 2^64 := by
  rw [word_is_exact lo hi low]
  have rhs := Nat.mul_le_mul_left (2^32) (Nat.succ_le_of_lt high)
  rw [Nat.mul_succ] at rhs
  have limit : 2^32 * 2^32 = 2^64 := by decide
  omega

-- Independently define the observable number as positional base-2^32 digits.
def positional32 : List (Nat × Nat) → Nat
  | [] => 0
  | (lo,hi) :: tail => lo + 2^32 * (hi + 2^32 * positional32 tail)

theorem actual_words_to_public_key (rows : List (Nat × Nat))
    (valid : ∀ pair ∈ rows, pair.1 < 2^32 ∧ pair.2 < 2^32) :
    sourceKey 0 0 (rows.map (fun (lo,hi) => wireJoin lo hi)) = positional32 rows := by
  have size : ∀ x ∈ rows.map (fun (lo,hi) => wireJoin lo hi), x < 2^64 := by
    intro x hx
    obtain ⟨⟨lo,hi⟩,hr,rfl⟩ := List.mem_map.mp hx
    exact word_is_in_range lo hi (valid _ hr).1 (valid _ hr).2
  rw [python_count_key_eq_positional _ size]
  induction rows with
  | nil => rfl
  | cons pair tail ih =>
    obtain ⟨lo,hi⟩ := pair
    have hx := valid (lo,hi) (by simp)
    have ht := ih (fun pair hp => valid _ (by simp [hp]))
    have sizeTail : ∀ x ∈ tail.map (fun (lo,hi) => wireJoin lo hi), x < 2^64 := by
      intro x hm
      exact size x (by simp [hm])
    -- The induction hypothesis may carry the bound introduced before generalization.
    simp only [List.map_cons, positional, positional32]
    rw [word_is_exact lo hi hx.1]
    rw [ht sizeTail, Nat.mul_add, ← Nat.mul_assoc]
    have limit : 2^32 * 2^32 = 2^64 := by decide
    rw [limit]
    exact Nat.add_assoc _ _ _

theorem destination_matches_logical_bit (c : Nat) :
    gpuWord c = wireWordsPerLimb * (c / 64) + (c % 64) / 32 ∧
    gpuBit c = (c % 64) % 32 := by
  simp only [gpuWord, gpuBit, wireWordsPerLimb]
  omega

theorem validated_destination_does_not_escape_shot (c width shot shots : Nat)
    (cValid : c < width) (sValid : shot < shots) :
    shot * (wireWordsPerLimb * ((width+63)/64)) + gpuWord c <
      shots * (wireWordsPerLimb * ((width+63)/64)) := by
  have within : gpuWord c < wireWordsPerLimb * ((width+63)/64) := by
    simp only [gpuWord, wireWordsPerLimb]
    omega
  have next := Nat.mul_le_mul_right (wireWordsPerLimb * ((width+63)/64))
    (Nat.succ_le_of_lt sValid)
  rw [Nat.succ_mul] at next
  omega

#print axioms actual_words_to_public_key
#print axioms destination_matches_logical_bit
#print axioms validated_destination_does_not_escape_shot
end MetalWire
