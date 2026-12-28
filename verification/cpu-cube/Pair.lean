namespace CpuCube

open GpuPairReceipt

theorem typed (device : Device) :
    precision device = (match device with | .cpu64 | .cuda64 | .vulkan64 => 64 | _ => 32) := by
  cases device <;> rfl

theorem active (device : Device) (n q : Nat) (target : q < n) :
    work device (2^n) = 2^(n-1) := by
  have width : 2^n = 2^(n-1) * 2 := by
    rw [← Nat.pow_succ, Nat.succ_eq_add_one, Nat.sub_add_cancel (by omega : 1 ≤ n)]
  rw [width]
  cases device <;> exact Nat.mul_div_cancel _ (by decide : 0 < 2)

theorem restore_exact {v : Nat} (bounded : v < 2^64) : restore v = v := by
  have high : v / 2^32 < 2^32 := by
    rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos 32), ← Nat.pow_add]
    exact bounded
  rw [restore, Nat.shiftRight_eq_div_pow, Nat.mod_eq_of_lt high, Nat.shiftLeft_eq,
    Nat.mul_comm (v / 2^32), Nat.or_comm, ← Nat.two_pow_add_eq_or_of_lt
      (Nat.mod_lt v (Nat.two_pow_pos 32)), Nat.div_add_mod]

theorem slot (target lane : Nat) (member : Fin 2) (width : target < 64) :
    address target lane member = offset target lane member := by
  have mask := restore_exact (Nat.pow_lt_pow_right (by decide : 1 < 2) width)
  rcases member with ⟨_ | _ | i, h⟩
  · simp [address, mask, offset]
  · simp [address, mask, offset]
  · omega

theorem in_range (device : Device) (n q lane : Nat) (target : q < n)
    (width : q < 64) (live : lane < work device (2^n)) :
    address q lane 0 < 2^n ∧ address q lane 1 < 2^n ∧
      address q lane 0 ^^^ 2^q = address q lane 1 := by
  rw [active device n q target] at live
  simpa only [slot q lane _ width] using guarded_pair n q lane target live

theorem unique_writer (device : Device) (n q i : Nat) (target : q < n)
    (width : q < 64) (valid : i < 2^n) :
    ∃ lane : Nat, lane < work device (2^n) ∧ ∃ member : Fin 2,
      address q lane member = i ∧
      ∀ other part, address q other part = i → lane = other ∧ member = part := by
  obtain ⟨lane, live, member, write⟩ := coverage n q i target valid
  rw [active device n q target]
  refine ⟨lane, live, member, by rw [slot q lane member width, write], ?_⟩
  intro other part same
  rw [slot q other part width] at same
  exact disjoint_pair q lane other member part (write.trans same.symm)

variable {A : Type} [Add A] [Sub A] [Mul A]

-- Scalar operations are arbitrary. The tree includes the order of every complex product.
def row (m a : Nat → A) (base : Nat) : A × A :=
  (m base * a 0 - m (base+1) * a 1 + m (base+2) * a 2 - m (base+3) * a 3,
   m base * a 1 + m (base+1) * a 0 + m (base+2) * a 3 + m (base+3) * a 2)

theorem complex_pair (device : Device) (m a : Nat → A) :
    action device m a = (row m a 0, row m a 4) := by
  cases device <;> rfl

#print axioms typed
#print axioms active
#print axioms restore_exact
#print axioms slot
#print axioms in_range
#print axioms unique_writer
#print axioms complex_pair

end CpuCube
