import Mathlib.Tactic.Ring
namespace TrajectoryBits

private theorem no_carry (x y : Nat) (disjoint : ∀ i, (x.testBit i && y.testBit i) = false) :
    x+y = x ||| y := by
  induction y using Nat.div2Induction generalizing x with
  | ind y ih =>
    obtain rfl | positive := Nat.eq_zero_or_pos y
    · simp
    have halves : ∀ i, ((x/2).testBit i && (y/2).testBit i) = false := by
      intro i
      rw [← Nat.testBit_add_one, ← Nat.testBit_add_one]
      exact disjoint (i+1)
    have induction_result := ih positive (x := x/2) halves
    have low := disjoint 0
    rcases Nat.mod_two_eq_zero_or_one x with hx | hx <;>
      rcases Nat.mod_two_eq_zero_or_one y with hy | hy
    all_goals
      simp [Nat.testBit, hx, hy] at low
    all_goals
      have h := Nat.mod_add_div (x ||| y) 2
      rw [Nat.or_mod_two, Nat.or_div_two] at h
      simp [hx, hy, ← induction_result] at h
      have hx' := Nat.mod_add_div x 2
      have hy' := Nat.mod_add_div y 2
      omega

private theorem add_bit (value q : Nat) (clear : value.testBit q = false) :
    value+2^q = value ^^^ (2^q) := by
  have exactAdd := no_carry value (2^q) (fun i => by
    by_cases e : q = i
    · subst i; simp [clear]
    · simp [e])
  rw [exactAdd]; clear exactAdd
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_or, Nat.testBit_xor, Nat.testBit_two_pow]
  by_cases e : q = i
  · subst i; simp [clear]
  · simp [e]

private theorem sub_bit (value q : Nat) (set : value.testBit q = true) :
    2^q ≤ value ∧ value-2^q = value ^^^ (2^q) := by
  have nowClear : (value ^^^ (2^q)).testBit q = false := by simp [set]
  have restore := add_bit _ _ nowClear
  rw [Nat.xor_assoc,Nat.xor_self,Nat.xor_zero] at restore
  omega

-- Pointwise semantics of the subtraction loop. The input bit comes from
-- the original output basis, not the changing accumulator.
def clear (original : Nat) (targets : List Nat) (acc : Nat) :=
  targets.foldl (fun a q => a - (original.testBit q).toNat * 2^q) acc

theorem clear_bits (original : Nat) (targets : List Nat) (acc k : Nat)
    (unique : targets.Nodup) (same : ∀ q ∈ targets, acc.testBit q = original.testBit q) :
    (clear original targets acc).testBit k = if k ∈ targets then false else acc.testBit k := by
  induction targets generalizing acc with
  | nil => simp [clear]
  | cons q rest ih =>
    have head := same q (by simp)
    obtain ⟨absent, uniqueTail⟩ := List.nodup_cons.mp unique
    have step (j : Nat) :
        (acc-(original.testBit q).toNat*2^q).testBit j =
          if j = q then false else acc.testBit j := by
      cases h : original.testBit q
      · simp only [Bool.toNat_false, Nat.zero_mul, Nat.sub_zero]
        split
        · rename_i eq; subst j; simp [head,h]
        · rfl
      · have eq := (sub_bit acc q (head.trans h)).2
        simp only [Bool.toNat_true,Nat.one_mul,eq,Nat.testBit_xor,Nat.testBit_two_pow]
        split
        · rename_i eq; subst j; simp [head,h]
        · rename_i eq; simp [Ne.symm eq]
    simp only [clear,List.foldl_cons]
    rw [show rest.foldl (fun a q => a-(original.testBit q).toNat*2^q)
        (acc-(original.testBit q).toNat*2^q) =
        clear original rest (acc-(original.testBit q).toNat*2^q) by rfl]
    rw [ih _ uniqueTail (fun j hm => by rw [step,ite_eq_right]; exact same j (by simp [hm]);
                                         exact fun e => absent (e ▸ hm))]
    rw [step]
    by_cases h : k = q
    · subst k; simp [absent]
    · by_cases m : k ∈ rest <;> simp [h,m]

def insert (localIndex : Nat) (targets : List Nat) (start acc : Nat) :=
  (targets.zipIdx start).foldl (fun a (q,j) => a + (localIndex.testBit j).toNat*2^q) acc

theorem insert_other (localIndex : Nat) (targets : List Nat) (start acc k : Nat)
    (unique : targets.Nodup) (zero : ∀ q ∈ targets, acc.testBit q = false)
    (unused : k ∉ targets) :
    (insert localIndex targets start acc).testBit k = acc.testBit k := by
  induction targets generalizing acc start with
  | nil => simp [insert]
  | cons q rest ih =>
    obtain ⟨absent,nodup⟩ := List.nodup_cons.mp unique
    have old := zero q (by simp)
    have step (j : Nat) (different : j ≠ q) :
        (acc+(localIndex.testBit start).toNat*2^q).testBit j = acc.testBit j := by
      cases h : localIndex.testBit start
      · simp
      · simp [add_bit _ _ old,Ne.symm different]
    have restZero (j : Nat) (m : j ∈ rest) :
        (acc+(localIndex.testBit start).toNat*2^q).testBit j = false :=
      (step j (show j ≠ q from fun eq => absent (eq ▸ m))).trans (zero j (by simp [m]))
    rw [show insert localIndex (q::rest) start acc = insert localIndex rest (start+1)
      (acc+(localIndex.testBit start).toNat*2^q) by simp [insert,List.zipIdx_cons]]
    rw [ih _ _ nodup restZero (fun m => unused (by simp [m]))]
    exact step k (fun p => unused (by simp [p]))

theorem insert_selected (localIndex : Nat) (targets : List Nat) (start acc : Nat)
    (unique : targets.Nodup) (zero : ∀ q ∈ targets, acc.testBit q = false)
    (j : Fin targets.length) :
    (insert localIndex targets start acc).testBit targets[j.val] = localIndex.testBit (start+j.val) := by
  induction targets generalizing acc start with
  | nil => exact Fin.elim0 j
  | cons q rest ih =>
    obtain ⟨absent,nodup⟩ := List.nodup_cons.mp unique
    have old := zero q (by simp)
    have step (k : Nat) :
        (acc+(localIndex.testBit start).toNat*2^q).testBit k =
          if k = q then localIndex.testBit start else acc.testBit k := by
      cases h : localIndex.testBit start
      · by_cases e : k = q <;> simp [e,old]
      · by_cases e : k = q
        · subst k; simp [add_bit _ _ old,old]
        · simp [e,add_bit _ _ old,Ne.symm e]
    have restZero (k : Nat) (m : k ∈ rest) :
        (acc+(localIndex.testBit start).toNat*2^q).testBit k = false := by
      rw [step,ite_eq_right (show k ≠ q from fun eq => absent (eq ▸ m))]
      exact zero k (by simp [m])
    rw [show insert localIndex (q::rest) start acc = insert localIndex rest (start+1)
      (acc+(localIndex.testBit start).toNat*2^q) by simp [insert,List.zipIdx_cons]]
    obtain ⟨j,hj⟩ := j
    cases j with
    | zero =>
      simp only [List.getElem_cons_zero,Nat.add_zero]
      rw [insert_other _ _ _ _ _ nodup restZero absent,step,ite_eq_left rfl]
    | succ i =>
      simp only [List.getElem_cons_succ]
      exact (ih _ _ nodup restZero ⟨i,by simpa using hj⟩).trans
        (by change localIndex.testBit (start+1+i) = localIndex.testBit (start+(i+1)); congr 1; omega)

end TrajectoryBits
