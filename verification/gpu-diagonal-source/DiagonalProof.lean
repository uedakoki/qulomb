import NativeDiagonal

namespace DiagonalProof
open NativeDiagonal

inductive Op (G B : Type) where
  | run : List G → Op G B
  | barrier : B → Op G B

-- The actual producer filters non-diagonal steps and keeps runs in traversal order.
def upload : List (Op G B) → List G
  | [] => []
  | .run gs :: tail => gs ++ upload tail
  | .barrier _ :: tail => upload tail

def dispatch (table : List G) (base : Nat) : List (Op G B) → List (Op G B)
  | [] => []
  | .run gs :: tail =>
      .run ((table.drop base).take gs.length) :: dispatch table (next base gs.length) tail
  | .barrier b :: tail => .barrier b :: dispatch table base tail

theorem host_dispatch_exact (ops : List (Op G B)) (sent : List G) :
    dispatch (sent ++ upload ops) sent.length ops = ops := by
  induction ops generalizing sent with
  | nil => rfl
  | cons op tail ih =>
    cases op with
    | barrier b => simp [dispatch, upload, ih sent]
    | run gs =>
      simp only [dispatch, upload,List.drop_left,List.take_left,next]
      rw [← List.append_assoc, ← List.length_append]
      rw [ih (sent ++ gs)]

-- The encoder's one-hot mask must refer to the requested bit, not
-- a renamed bit. Out-of-width requests never yield a selector word.
theorem requested_mask (q : Nat) :
    qubitMask q = if q < 64 then some (BitVec.ofNat 64 (2^q)) else none := by
  by_cases h : q < 64
  · simp only [qubitMask,h,↓reduceIte,Option.some.injEq]
    apply BitVec.eq_of_toNat_eq
    simp [Nat.shiftLeft_eq]
  · simp [qubitMask,h]

theorem requested_mask_bit (q j : Nat) (h : q < 64) :
    (qubitMask q).map (fun word => word.getLsbD j) = some (decide (q = j)) := by
  rw [requested_mask]
  simp only [h,↓reduceIte,Option.map_some,BitVec.getLsbD_ofNat,Nat.testBit_two_pow]
  by_cases bound : j < 64
  · simp [bound]
  · have distinct : q ≠ j := by omega
    simp [bound,distinct]

-- Bounds for actual checked arithmetic (before address-type conversion).
theorem plane_indices (start count total step slot word : Nat)
    (live : step < count) (span : start + count ≤ total)
    (phase : slot < 4) (field : word < 7) :
    descriptorIndex (start + step) + word < total * 7 ∧
      phaseIndex (start + step) slot < total * 4 := by
  unfold phaseIndex descriptorIndex
  omega

private theorem join_eq {a b c d : BitVec 32} : a ++ b = c ++ d ↔ a = c ∧ b = d := by
  constructor
  · intro h
    constructor
    · simpa only [BitVec.extractLsb'_append_eq_left] using
        congrArg (fun x : BitVec 64 => x.extractLsb' 32 32) h
    · simpa only [BitVec.extractLsb'_append_eq_right] using
        congrArg (fun x : BitVec 64 => x.extractLsb' 0 32) h
  · rintro ⟨rfl,rfl⟩
    rfl

-- Independent 64-bit join (MSB word followed by LSB word). The equality
-- of the source's two tests is the single full-width subset predicate.
theorem check_controls (lo hi c d : BitVec 32) :
    admitted lo hi c d = ((((hi ++ lo) &&& (d ++ c)) == (d ++ c))) := by
  apply Bool.eq_iff_iff.mpr
  rw [BitVec.and_append]
  simp [admitted,join_eq,and_comm]

theorem selector_matches (lo hi c d : BitVec 32) :
    selected lo hi c d = ((((hi ++ lo) &&& (d ++ c)) != (0 : BitVec 64))) := by
  apply Bool.eq_iff_iff.mpr
  rw [BitVec.and_append]
  rw [show (0 : BitVec 64) = (0 : BitVec 32) ++ (0 : BitVec 32) from by decide]
  simp only [selected, Bool.or_eq_true, bne_iff_ne, ne_eq, join_eq]
  by_cases a : lo &&& c = 0#32 <;> by_cases b : hi &&& d = 0#32 <;> simp [a,b]

def phaseSlot (lo hi s0 s1 t0 t1 : BitVec 32) : Nat :=
  (selected lo hi s0 s1).toNat + 2 * (selected lo hi t0 t1).toNat

theorem two_targets_order (lo hi s0 s1 t0 t1 : BitVec 32) :
    phaseSlot lo hi s0 s1 t0 t1 =
      ((((hi ++ lo) &&& (s1 ++ s0)) != (0 : BitVec 64))).toNat +
      2 * ((((hi ++ lo) &&& (t1 ++ t0)) != (0 : BitVec 64))).toNat := by
  simp [phaseSlot,selector_matches]

local instance : Std.Commutative (fun (a b : Bool) => a ^^ b) := ⟨Bool.xor_comm⟩

def popxor (lo hi : BitVec 32) : Bool :=
  ((List.range 32).foldl (fun b i => b ^^ lo.getLsbD i) false) ^^
  ((List.range 32).foldl (fun b i => b ^^ hi.getLsbD i) false)
set_option maxRecDepth 5000 in
theorem actual_parity (lo hi a b : BitVec 32) :
    foldParity lo hi a b = popxor (lo &&& a) (hi &&& b) := by
  simp only [popxor, show List.range 32 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31] from by decide,
    List.foldl_cons, List.foldl_nil]
  unfold foldParity
  simp only [BitVec.getLsbD_xor,BitVec.getLsbD_and,BitVec.getLsbD_ushiftRight,
    Nat.reduceAdd, Bool.false_xor]
  ac_rfl

theorem lookup_exact (kind : Nat) (lo hi a b c d p q : BitVec 32) :
    lookup kind lo hi a b c d p q =
      (if (((hi ++ lo) &&& (q ++ p)) == (q ++ p)) then
        some (if kind = 1
              then (popxor (lo &&& a) (hi &&& b)).toNat
              else ((hi ++ lo &&& b ++ a) != (0 : BitVec 64)).toNat +
                2 * ((hi ++ lo &&& d ++ c) != (0 : BitVec 64)).toNat)
      else none) := by
  simp [lookup,slot,check_controls,selector_matches,actual_parity]

theorem multiply_projection {R : Type} [Lean.Grind.CommSemiring R] (re im : R → Rat)
    (real_mul : ∀ a b, re (a*b) = re a * re b - im a * im b)
    (imag_mul : ∀ a b, im (a*b) = re a * im b + im a * re b) (a b : R) :
    multiply (·+·) (·-·) (·*·) (re a,im a) (re b,im b) = (re (a*b),im (a*b)) := by
  simp [multiply,real_mul,imag_mul]

open Lean.Grind in
theorem source_run_matches_sequential {R : Type} [CommSemiring R] (factors : List R) (v : R) :
    factors.foldl (·*·) 1 * v = factors.foldl (fun acc phase => phase * acc) v := by
  have fusion : ∀ xs : List R, ∀ a x : R,
      xs.foldl (·*·) a * x = xs.foldl (·*·) (a*x) := by
    intro xs
    induction xs with
    | nil => intro a x; rfl
    | cons b tail ih =>
      intro a x
      simp only [List.foldl_cons,ih]
      rw [Semiring.mul_assoc, CommSemiring.mul_comm b x, ← Semiring.mul_assoc]
  rw [fusion, Semiring.one_mul]
  have same (x : R) : ∀ xs : List R, ∀ v,
      xs.foldl (·*·) v = xs.foldl (fun acc phase => phase * acc) v := by
    intro xs
    induction xs with
    | nil => intro v; rfl
    | cons b t ih => intro v; simp only [List.foldl_cons, CommSemiring.mul_comm v b, ih]
  exact same v factors v

def apply (mul : F → F → F) (one : F) (coefficient : G → Nat → F)
    (barrier : B → (Nat → F) → Nat → F) (state : Nat → F)
    (ops : List (Op G B)) : Nat → F :=
  ops.foldl (fun old op => match op with
      | .run gates => fun index =>
          mul (gates.foldl (fun acc g => mul acc (coefficient g index)) one) (old index)
      | .barrier b => barrier b old) state

theorem source_state (ops : List (Op G B)) (mul : F → F → F) (one : F)
    (coefficient : G → Nat → F) (barrier : B → (Nat → F) → Nat → F) (start : Nat → F) :
    apply mul one coefficient barrier start (dispatch (upload ops) 0 ops) =
      apply mul one coefficient barrier start ops := by
  have h := host_dispatch_exact ops []
  simp at h
  rw [h]

end DiagonalProof
