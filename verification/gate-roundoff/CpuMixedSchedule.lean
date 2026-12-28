import GateRoundoff
import Permutation
import Mathlib.Data.Fintype.BigOperators

/-! Independent finite-coordinate comparison for successful CPU schedules.
No assumption of identical bits, identical rounding, or preserved norm for
the represented matrices. An exact barrier reads the same complex plane
at its inverse bit-permuted basis. No FFI, driver or effectful-failure claim. -/
namespace CpuMixedSchedule

open scoped BigOperators

abbrev Basis (n : Nat) := Fin (2^n)
abbrev Cell (n : Nat) := Basis n × Bool
abbrev State (n : Nat) := Cell n → ℚ

-- Here the high/low pairing arithmetic is the equivalent encoding of
-- BasisPermutation.controlledBit / swapBit, not a host layout description.
def controlledX {n : Nat} (cs : List Nat) (target : Fin n)
    (apart : target.val ∉ cs) : Basis n ≃ Basis n where
  toFun x := ⟨BasisPermutation.controlled cs target.val x.val,
    BasisPermutation.controlled_in_range target.isLt x.isLt⟩
  invFun x := ⟨BasisPermutation.controlled cs target.val x.val,
    BasisPermutation.controlled_in_range target.isLt x.isLt⟩
  left_inv x := Fin.ext (BasisPermutation.controlled_involutive apart x.val)
  right_inv x := Fin.ext (BasisPermutation.controlled_involutive apart x.val)

def cnot {n : Nat} (control target : Fin n)
    (different : target.val ≠ control.val) : Basis n ≃ Basis n :=
  controlledX [control.val] target (by simp [different])

def swap {n : Nat} (a b : Fin n)
    (different : a.val ≠ b.val) : Basis n ≃ Basis n where
  toFun x := ⟨BasisPermutation.swap a.val b.val x.val,
    BasisPermutation.swap_in_range a.isLt b.isLt x.isLt⟩
  invFun x := ⟨BasisPermutation.swap a.val b.val x.val,
    BasisPermutation.swap_in_range a.isLt b.isLt x.isLt⟩
  left_inv x := Fin.ext (BasisPermutation.swap_involutive different x.val)
  right_inv x := Fin.ext (BasisPermutation.swap_involutive different x.val)

def barrier {n : Nat} (perm : Basis n ≃ Basis n) : Cell n → Cell n → ℚ :=
  fun output input => if input = (perm.symm output.1, output.2) then 1 else 0

theorem barrier_reads_same_plane {n : Nat} (perm : Basis n ≃ Basis n)
    (input : State n) (output : Cell n) :
    GateRoundoff.act (barrier perm) input output = input (perm.symm output.1, output.2) := by
  simp [GateRoundoff.act, barrier, ite_mul]

theorem barrier_gain_is_one {n : Nat} (perm : Basis n ≃ Basis n) (output : Cell n) :
    ∑ i, |barrier perm output i| = 1 := by
  simp [barrier, apply_ite (fun x : ℚ => |x|)]

theorem cnot_bit {n : Nat} (c t : Fin n)
    (different : t.val ≠ c.val) (x : Basis n) (k : Nat) :
    (cnot c t different x).val.testBit k =
      BasisPermutation.controlledBit (fun y => y.testBit c.val) t.val x.val k := by
  have control : BasisPermutation.enabled [c.val] = fun y => y.testBit c.val := by
    funext y
    simp [BasisPermutation.enabled]
  rw [← control]
  exact BasisPermutation.controlled_bit_semantics [c.val] t.val x.val k

theorem swap_bit {n : Nat} (a b : Fin n)
    (different : a.val ≠ b.val) (x : Basis n) (k : Nat) :
    (swap a b different x).val.testBit k = BasisPermutation.swapBit a.val b.val x.val k :=
  BasisPermutation.swap_bit_semantics different x.val k

-- The recognized CPU ownership predicates use shifted low bits and the
-- peer formulas use OR (CNOT) or XOR (SWAP). These arithmetic lemmas do
-- not by themselves prove that the live slice loops run or store twice.
def cpuCnotOwner (c t x : Nat) : Bool :=
  decide (((x >>> c) &&& 1) = 1) && !decide (((x >>> t) &&& 1) = 1)

def cpuSwapOwner (a b x : Nat) : Bool :=
  !decide (((x >>> a) &&& 1) = 1) && decide (((x >>> b) &&& 1) = 1)

theorem cpu_cnot_owner (c t x : Nat) :
    cpuCnotOwner c t x = BasisPermutation.owner [c] t x := by
  simp [cpuCnotOwner, BasisPermutation.owner,
    BasisPermutation.enabled]

theorem cpu_swap_owner (a b x : Nat) :
    cpuSwapOwner a b x = BasisPermutation.swapOwner a b x := by
  simp [cpuSwapOwner, BasisPermutation.swapOwner]

theorem owned_cnot_peer (c t x : Nat) (selected : cpuCnotOwner c t x = true) :
    x ||| (2^t) = BasisPermutation.controlled [c] t x :=
  BasisPermutation.controlled_owned_peer (by simpa [cpu_cnot_owner] using selected)

theorem owned_swap_peer (a b x : Nat) (selected : cpuSwapOwner a b x = true) :
    x ^^^ ((2^a) ||| (2^b)) = BasisPermutation.swap a b x :=
  BasisPermutation.swap_owned_peer (by simpa [cpu_swap_owner] using selected)

def diagonalRows {n : Nat} (phases : Basis n → ℚ × ℚ) : Cell n → Cell n → ℚ :=
  fun output input =>
    if input.1 = output.1 then
      if input.2 = output.2 then (phases output.1).1
      else if output.2 then (phases output.1).2 else -(phases output.1).2
    else 0

theorem diagonal_row_action {n : Nat} (phases : Basis n → ℚ × ℚ)
    (input : State n) (basis : Basis n) (imag : Bool) :
    GateRoundoff.act (diagonalRows phases) input (basis, imag) =
      if imag then (phases basis).2 * input (basis,false) + (phases basis).1 * input (basis,true)
      else (phases basis).1 * input (basis,false) - (phases basis).2 * input (basis,true) := by
  unfold GateRoundoff.act
  rw [Fintype.sum_prod_type]
  cases imag <;> simp [diagonalRows, ite_mul, Finset.sum_ite_irrel, Fintype.univ_bool] <;> ring

theorem diagonal_row_gain {n : Nat} (phases : Basis n → ℚ × ℚ) (basis : Basis n) (imag : Bool) :
    ∑ i, |diagonalRows phases (basis,imag) i| = |(phases basis).1| + |(phases basis).2| := by
  rw [Fintype.sum_prod_type]
  cases imag <;> simp [diagonalRows, apply_ite (fun x : ℚ => |x|),
    Finset.sum_ite_irrel, Fintype.univ_bool, add_comm]

-- Each native owner calls slice.swap with the same pair on the two
-- distinct writable planes. Model one plane: the identical proof can be
-- observed independently for either arbitrary data plane.
def pairStore {I V : Type*} [DecidableEq I] (peer : I → I) (owner : I → Bool)
    (memory : I → V) (index output : I) : V :=
  if owner index then
    if output = index then memory (peer index)
    else if output = peer index then memory index
    else memory output
  else memory output

theorem loop_reads_owned_peer {I V : Type*} [DecidableEq I] (peer : I → I) (owner : I → Bool)
    (undo : ∀ i, peer (peer i) = i)
    (exclusive : ∀ i, owner i = true → owner (peer i) = false)
    (indices : List I) (unique : indices.Nodup) (memory : I → V) (output : I) :
    indices.foldl (pairStore peer owner) memory output =
      if (output ∈ indices ∧ owner output = true) ∨
          (peer output ∈ indices ∧ owner (peer output) = true)
      then memory (peer output) else memory output := by
  induction indices generalizing memory output with
  | nil => simp
  | cons next rest ih =>
    have ⟨fresh, eachOnce⟩ := List.nodup_cons.mp unique
    rw [List.foldl_cons, ih eachOnce]
    by_cases selected : owner next = true
    · have other := exclusive next selected
      have distinct : peer next ≠ next := by
        intro equal
        rw [equal, selected] at other
        cases other
      by_cases atHead : output = next
      · subst output
        simp [fresh, selected, other, distinct, pairStore]
      · by_cases atPeer : output = peer next
        · subst output
          simp [fresh, selected, other, distinct, undo, pairStore]
        · have inverseDifferent : peer output ≠ next := by
            intro bad
            apply atPeer
            rw [← bad, undo]
          have inverseOther : peer output ≠ peer next := by
            intro bad
            apply atHead
            simpa only [undo] using congrArg peer bad
          simp [List.mem_cons, atHead, inverseDifferent, atPeer, inverseOther,
            selected, pairStore]
    · have inactive : owner next = false := by
        cases h : owner next <;> simp_all
      by_cases atHead : output = next
      · subst output
        have mate : peer next = next ∨ peer next ≠ next := em _
        rcases mate with equal | different <;>
          simp_all [List.mem_cons, pairStore]
      · by_cases atPeer : peer output = next
        · simp [List.mem_cons, atHead, atPeer, inactive, pairStore]
        · simp [List.mem_cons, atHead, atPeer, inactive, pairStore]

theorem complete_loop_permutation {I V : Type*} [DecidableEq I] (peer : I → I) (owner : I → Bool)
    (undo : ∀ i, peer (peer i) = i)
    (exclusive : ∀ i, owner i = true → owner (peer i) = false)
    (covers : ∀ i, peer i ≠ i → owner i = true ∨ owner (peer i) = true)
    (indices : List I) (unique : indices.Nodup) (all : ∀ i, i ∈ indices)
    (memory : I → V) (output : I) :
    indices.foldl (pairStore peer owner) memory output = memory (peer output) := by
  rw [loop_reads_owned_peer peer owner undo exclusive indices unique]
  by_cases fixed : peer output = output
  · rw [fixed]
    split <;> rfl
  · have affected := covers output fixed
    simp [all, affected]

theorem full_controlled_loop {n : Nat} (cs : List Nat) (t : Fin n) (apart : t.val ∉ cs)
    (memory : Basis n → V) (output : Basis n) :
    (List.finRange (2^n)).foldl
      (pairStore (controlledX cs t apart) (fun x => BasisPermutation.owner cs t.val x.val))
      memory output = memory (controlledX cs t apart output) := by
  apply complete_loop_permutation
  · intro i
    exact Fin.ext (BasisPermutation.controlled_involutive apart i.val)
  · intro i selected
    have enabled : BasisPermutation.enabled cs i.val = true := by
      cases h : BasisPermutation.enabled cs i.val <;> simp_all [BasisPermutation.owner]
    have owners := BasisPermutation.controlled_unique_owner (x := i.val) apart
    simpa [controlledX, enabled, selected] using owners
  · intro i moves
    have natural : BasisPermutation.controlled cs t.val i.val ≠ i.val :=
      fun same => moves (Fin.ext same)
    exact BasisPermutation.controlled_cover apart natural
  · exact List.nodup_finRange _
  · exact List.mem_finRange

theorem full_cnot_loop {n : Nat} (c t : Fin n) (different : t.val ≠ c.val)
    (memory : Basis n → V) (output : Basis n) :
    (List.finRange (2^n)).foldl
      (pairStore (cnot c t different) (fun x => cpuCnotOwner c.val t.val x.val)) memory output =
      memory (cnot c t different output) := by
  simp only [cpu_cnot_owner, cnot]
  exact full_controlled_loop _ _ _ memory output

theorem full_swap_loop {n : Nat} (a b : Fin n) (different : a.val ≠ b.val)
    (memory : Basis n → V) (output : Basis n) :
    (List.finRange (2^n)).foldl
      (pairStore (swap a b different) (fun x => cpuSwapOwner a.val b.val x.val)) memory output =
      memory (swap a b different output) := by
  apply complete_loop_permutation
  · intro i
    exact Fin.ext (BasisPermutation.swap_involutive different i.val)
  · intro i selected
    rw [cpu_swap_owner] at selected ⊢
    have bits : i.val.testBit a.val = false ∧ i.val.testBit b.val = true := by
      simpa [BasisPermutation.swapOwner] using selected
    have owners := BasisPermutation.swap_unique_owner (x := i.val) different
    simpa [swap, bits.1, bits.2, selected] using owners
  · intro i moves
    have natural : BasisPermutation.swap a.val b.val i.val ≠ i.val :=
      fun same => moves (Fin.ext same)
    simpa [cpu_swap_owner, swap] using BasisPermutation.swap_cover different natural
  · exact List.nodup_finRange _
  · exact List.mem_finRange

-- A numerical premise is only checked at states that are visited. A
-- uniformly quantified rounding bound for arbitrary input states would
-- hide finite headroom and might be vacuous out of the certified domain.
def ReachedBounds {A : Type*} {n : Nat}
    (matrix : A → Cell n → Cell n → ℚ) (step : State n → A → State n)
    (gain : A → ℚ) (localBudget : State n → A → ℚ) :
    List A → State n → Prop
  | [], _ => True
  | a :: rest, stored =>
      0 ≤ gain a ∧ 0 ≤ localBudget stored a ∧
      (∀ i, ∑ j, |matrix a i j| ≤ gain a) ∧
      (∀ i, |step stored a i - GateRoundoff.act (matrix a) stored i| ≤ localBudget stored a) ∧
      ReachedBounds matrix step gain localBudget rest (step stored a)

def reachedBudget {A : Type*} {n : Nat} (step : State n → A → State n)
    (gain : A → ℚ) (localBudget : State n → A → ℚ) :
    List A → State n → ℚ → ℚ
  | [], _, err => err
  | a :: rest, stored, err =>
      reachedBudget step gain localBudget rest (step stored a)
        (gain a*err + localBudget stored a)

theorem compare_reached {A : Type*} {n : Nat}
    (matrix : A → Cell n → Cell n → ℚ) (step : State n → A → State n)
    (gain : A → ℚ) (localBudget : State n → A → ℚ)
    (segments : List A) (stored ideal : State n) (error : ℚ)
    (nonnegative : 0 ≤ error) (initial : ∀ i, |stored i - ideal i| ≤ error)
    (localSteps : ReachedBounds matrix step gain localBudget segments stored) :
    ∀ i, |(segments.foldl step stored) i -
      (segments.foldl (fun x a => GateRoundoff.act (matrix a) x) ideal) i| ≤
        reachedBudget step gain localBudget segments stored error := by
  induction segments generalizing stored ideal error with
  | nil => simpa [reachedBudget] using initial
  | cons a rest ih =>
    obtain ⟨gain₀, local₀, mass, roundoff, tail⟩ := localSteps
    have nextNonneg := add_nonneg (mul_nonneg gain₀ nonnegative) local₀
    have propagation := GateRoundoff.row_gain (matrix a) ideal stored nonnegative mass initial
    apply ih (step stored a) (GateRoundoff.act (matrix a) ideal) _ nextNonneg _ tail
    intro i
    calc
      |step stored a i - GateRoundoff.act (matrix a) ideal i| =
          |(step stored a i - GateRoundoff.act (matrix a) stored i) +
            (GateRoundoff.act (matrix a) stored i - GateRoundoff.act (matrix a) ideal i)| := by
        ring_nf
      _ ≤ |step stored a i - GateRoundoff.act (matrix a) stored i| +
          |GateRoundoff.act (matrix a) stored i - GateRoundoff.act (matrix a) ideal i| :=
        abs_add_le _ _
      _ ≤ _ := (add_le_add (roundoff i) (propagation i)).trans_eq (add_comm _ _)

#print axioms barrier_reads_same_plane
#print axioms barrier_gain_is_one
#print axioms cnot_bit
#print axioms swap_bit
#print axioms owned_cnot_peer
#print axioms owned_swap_peer
#print axioms complete_loop_permutation
#print axioms full_cnot_loop
#print axioms full_swap_loop
#print axioms diagonal_row_action
#print axioms diagonal_row_gain
#print axioms compare_reached

end CpuMixedSchedule
