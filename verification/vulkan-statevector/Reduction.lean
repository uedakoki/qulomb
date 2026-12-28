import Std.Tactic.BVDecide

namespace VulkanReduction

-- Mathematical sum in basis-index order, independent of the device tree.
def sumRange (f : Nat → Rat) : Nat → Rat
  | 0 => 0
  | n+1 => sumRange f n + f n

private theorem sum_append (f : Nat → Rat) (a b : Nat) :
    sumRange f (a+b) = sumRange f a + sumRange (fun i => f (a+i)) b := by
  induction b with
  | zero => simp [sumRange, Rat.add_zero]
  | succ n ih =>
    rw [Nat.add_succ]
    simp only [sumRange, ih]
    rw [Rat.add_assoc]

private theorem sum_split (a b : Nat → Rat) (sz : Nat) :
    sumRange (fun i => a i+b i) sz = sumRange a sz + sumRange b sz := by
  induction sz with
  | zero => simp [sumRange, Rat.add_zero]
  | succ n ih =>
    simp only [sumRange, ih]
    ac_rfl

-- One launch writes only the lower half and reads the corresponding upper half.
def halfStage (stride : Nat) (f : Nat → Rat) (i : Nat) : Rat :=
  f i + f (i+stride)

-- Host starts at len/2 and runs successive halves down to the scalar copy.
def sourceReduction : Nat → (Nat → Rat) → Rat
  | 0, f => f 0
  | n+1, f => sourceReduction n (halfStage (2^n) f)

theorem reduction_exact (n : Nat) (f : Nat → Rat) :
    sourceReduction n f = sumRange f (2^n) := by
  induction n generalizing f with
  | zero => simp [sourceReduction, sumRange, Rat.zero_add]
  | succ n ih =>
    rw [sourceReduction, ih, Nat.pow_succ, Nat.mul_two, sum_append]
    change sumRange (fun i => f i + f (i+2^n)) (2^n) = _
    rw [sum_split]
    simp only [Nat.add_comm]

-- All concurrent reads from the right are outside the destinations, and the
-- barrier between steps is a stream/runtime premise, not an arithmetic fact.
theorem stage_disjoint {stride i j : Nat} (ai : i < stride) (aj : j < stride) :
    i+stride < 2*stride ∧ j+stride < 2*stride ∧ i+stride ≠ j ∧ j+stride ≠ i := by
  omega

-- Vulkan uses 64×1×1. Rounding up covers every active invocation, while the
-- last group has fewer than 64 excess lanes, including the 1-element case.
theorem dispatch_cover (items : Nat) :
    items ≤ 64*((items+63)/64) ∧ 64*((items+63)/64) < items+64 := by
  omega

theorem dispatch_bound {items maxBlocks : Nat} (budget : 4*items ≤ 256*maxBlocks) :
    (items+63)/64 ≤ maxBlocks := by omega

theorem u32_admission (n : Nat) : 2^n ≤ 2^32-1 ↔ n < 32 := by
  constructor
  · intro good
    by_cases small : n < 32
    · exact small
    have wide : 32 ≤ n := by omega
    have big : 2^32 ≤ 2^n := Nat.pow_le_pow_right (by decide) wide
    omega
  · intro small
    have big : 2^n < 2^32 := Nat.pow_lt_pow_right (by decide) small
    omega

def probability (re im : Rat) : Rat := re*re + im*im

def signedProbability (bit : Bool) (re im : Rat) : Rat :=
  if bit then -probability re im else probability re im

theorem z_expectation_under_exact_arithmetic (n target : Nat) (re im : Nat → Rat) :
    sourceReduction n (fun i => signedProbability (i.testBit target) (re i) (im i)) =
    sumRange (fun i => (if i.testBit target then -1 else 1)*probability (re i) (im i))
      (2^n) := by
  rw [reduction_exact]
  congr 1
  funext i
  cases i.testBit target <;> simp [signedProbability, Rat.neg_mul]

-- This is the actual 32-bit xor shift fold with both upper words zero.
def foldedParity (word : BitVec 32) : BitVec 32 :=
  let a := word ^^^ (word >>> 16)
  let b := a ^^^ (a >>> 8)
  let c := b ^^^ (b >>> 4)
  let d := c ^^^ (c >>> 2)
  let e := d ^^^ (d >>> 1)
  e &&& 1

theorem z_single_mask (index target : BitVec 32) :
    foldedParity (index &&& (1#32 <<< target)) = ((index >>> target) &&& 1) := by
  unfold foldedParity
  bv_decide

#print axioms reduction_exact
#print axioms z_single_mask
#print axioms stage_disjoint
#print axioms dispatch_cover
#print axioms dispatch_bound
#print axioms u32_admission
#print axioms z_expectation_under_exact_arithmetic
end VulkanReduction
