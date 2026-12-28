import Permutation
import NativeControlled

namespace ControlledMatrix

-- The API refers to a list of distinct logical controls, not a machine mask.
abbrev enabled := BasisPermutation.enabled

def controlMask : List Nat → Nat
  | [] => 0
  | q :: qs => (2^q) ||| controlMask qs

theorem mask_bit (controls : List Nat) (bit : Nat) :
    (controlMask controls).testBit bit = controls.contains bit := by
  induction controls with
  | nil => simp [controlMask]
  | cons q qs ih =>
    simp [controlMask, Nat.testBit_or, Nat.testBit_two_pow, ih, eq_comm]

theorem mask_in_range {controls : List Nat} {n : Nat} (range : ∀ q ∈ controls, q < n) :
    controlMask controls < 2^n := by
  induction controls with
  | nil => exact Nat.two_pow_pos _
  | cons q qs ih =>
    apply Nat.or_lt_two_pow
    · exact Nat.pow_lt_pow_right (by decide) (range _ (by simp))
    · exact ih (fun r m => range r (List.mem_cons_of_mem _ m))

theorem subset_is_all (controls : List Nat) (index : Nat) :
    decide ((index &&& controlMask controls) = controlMask controls) = enabled controls index := by
  apply Bool.eq_iff_iff.mpr
  simp only [decide_eq_true_eq, BasisPermutation.enabled, List.all_eq_true]
  constructor
  · intro equal q present
    have bit := congrArg (fun x => Nat.testBit x q) equal
    have one : (controlMask controls).testBit q = true := by simpa [mask_bit] using present
    simpa [Nat.testBit_and, one] using bit
  · intro all
    apply Nat.eq_of_testBit_eq
    intro q
    rw [Nat.testBit_and, mask_bit]
    by_cases present : q ∈ controls
    · simp [present, all q present]
    · simp [present]

abbrev Number := Rat × Rat
abbrev Matrix := Fin 2 → Fin 2 → Number

def add (a b : Number) : Number := (a.1 + b.1, a.2 + b.2)
def times (a b : Number) : Number :=
  (a.1*b.1 - a.2*b.2, a.1*b.2 + a.2*b.1)

-- Abstract block operator: identity on a disabled basis block, and an
-- ordinary row-major 2x2 complex product on the enabled blocks.
def rowValue (m : Matrix) (row : Fin 2) (zero one : Number) : Number :=
  add (times (m row 0) zero) (times (m row 1) one)

def blockResult (m : Matrix) (controls : List Nat) (target : Nat)
    (input : Nat → Number) (index : Nat) : Number :=
  if enabled controls index then
    if index.testBit target then
      rowValue m 1 (input (index ^^^ 2^target)) (input index)
    else
      rowValue m 0 (input index) (input (index ^^^ 2^target))
  else input index

-- One GPU lane owns both target slots; an index with target one receives
-- the second row from its owner. The old inputs are snapshots, not a
-- first-row result read back by the second-row store.
def owner (cs : List Nat) (q x : Nat) : Bool :=
  decide ((x &&& controlMask cs) = controlMask cs) && !x.testBit q

def fromOwner (forRow : Fin 2 → Number → Number → Number) (cs : List Nat) (q : Nat)
    (input : Nat → Number) (x : Nat) : Number :=
  if owner cs q x then forRow 0 (input x) (input (x ||| 2^q))
  else if owner cs q (x ^^^ 2^q) then forRow 1 (input (x ^^^ 2^q)) (input x)
  else input x

theorem unique_pair {cs : List Nat} {q i j : Nat}
    (distinctTarget : q ∉ cs) (oi : owner cs q i = true) (oj : owner cs q j = true)
    (distinct : i ≠ j) :
    i ≠ (j ||| 2^q) ∧ (i ||| 2^q) ≠ j ∧ (i ||| 2^q) ≠ (j ||| 2^q) := by
  simp only [owner, subset_is_all] at oi oj
  have first : BasisPermutation.owner cs q i = true := oi
  have second : BasisPermutation.owner cs q j = true := oj
  rw [BasisPermutation.controlled_owned_peer first, BasisPermutation.controlled_owned_peer second]
  apply BasisPermutation.owner_pairs_disjoint (BasisPermutation.controlled cs q)
    (BasisPermutation.owner cs q) (BasisPermutation.controlled_involutive distinctTarget)
    (fun x h => ?_) first second distinct
  have e : BasisPermutation.enabled cs x = true := by
    exact (show BasisPermutation.enabled cs x = true ∧ x.testBit q = false from by
      simpa [BasisPermutation.owner] using h).1
  have hh := BasisPermutation.controlled_unique_owner (x := x) distinctTarget
  simpa [e,h] using hh

theorem actual_writes {cs : List Nat} {q : Nat} (distinctTarget : q ∉ cs)
    (m : Matrix) (input : Nat → Number) (x : Nat) :
    fromOwner (rowValue m) cs q input x = blockResult m cs q input x := by
  have ctrl : enabled cs (x ^^^ 2^q) = enabled cs x :=
    BasisPermutation.toggling_preserves_controls distinctTarget x
  cases on : enabled cs x <;> cases bit : x.testBit q
  · simp [fromOwner, owner, subset_is_all, ctrl, on, bit, blockResult]
  · simp [fromOwner, owner, subset_is_all, ctrl, on, bit, blockResult]
  · have peer := BasisPermutation.controlled_owned_peer (cs := cs) (q := q) (x := x)
      (show BasisPermutation.owner cs q x = true from by
        simp [BasisPermutation.owner, on, bit])
    simp [BasisPermutation.controlled,on] at peer
    simp [fromOwner, owner, subset_is_all, on, bit, blockResult,peer]
  · simp [fromOwner, owner, subset_is_all, ctrl, on, bit, blockResult, Nat.testBit_xor]

theorem actual_guard (cs : List Nat) (q x : Nat) :
    NativeControlled.active x (controlMask cs) q = owner cs q x := rfl

theorem actual_rows (m : Matrix) (a b : Number) :
    NativeControlled.metal m a b = (rowValue m 0 a b, rowValue m 1 a b) ∧
    NativeControlled.cpu32 m a b = (rowValue m 0 a b, rowValue m 1 a b) ∧
    NativeControlled.cpu64 m a b = (rowValue m 0 a b, rowValue m 1 a b) := by
  simp only [NativeControlled.metal, NativeControlled.cpu32, NativeControlled.cpu64,
    NativeControlled.cpu, rowValue, times, add, Prod.mk.injEq]
  grind

private theorem fin2 (k : Fin 2) : k = 0 ∨ k = 1 := by
  have bounded := k.isLt
  have zero_or_one : k.val = 0 ∨ k.val = 1 := by omega
  exact zero_or_one.imp Fin.ext Fin.ext

theorem cuda_rows (m : Matrix) (a b : Number) :
    NativeControlled.cuda m a b = (rowValue m 0 a b, rowValue m 1 a b) := by
  have packed : (fun r c : Fin 2 =>
    if r = 0 then
      if c = 0 then ((m 0 0).1, (m 0 0).2) else ((m 0 1).1, (m 0 1).2)
    else if c = 0 then ((m 1 0).1, (m 1 0).2) else ((m 1 1).1, (m 1 1).2)) = m := by
    funext r c
    rcases fin2 r with rfl | rfl <;> rcases fin2 c with rfl | rfl <;> simp
  unfold NativeControlled.cuda
  rw [packed]
  exact (actual_rows m a b).1

def atRow (pair : Number × Number) (row : Fin 2) : Number :=
  if row = 0 then pair.1 else pair.2

theorem source_output {cs : List Nat} {q : Nat} (disjoint : q ∉ cs)
    (m : Matrix) (input : Nat → Number) (x : Nat)
    (arith : Matrix → Number → Number → Number × Number)
    (checked : ∀ a b, arith m a b = (rowValue m 0 a b,rowValue m 1 a b)) :
    fromOwner (fun row a b => atRow (arith m a b) row) cs q input x =
      blockResult m cs q input x := by
  simpa [fromOwner, atRow, checked] using actual_writes disjoint m input x

theorem source_routes {cs : List Nat} {q : Nat} (disjoint : q ∉ cs)
    (m : Matrix) (input : Nat → Number) (x : Nat) :
    (∀ i, NativeControlled.active i (controlMask cs) q = owner cs q i) ∧
    (∀ arith ∈ [NativeControlled.metal, NativeControlled.cpu32, NativeControlled.cpu64, NativeControlled.cuda],
      fromOwner (fun row a b => atRow (arith m a b) row) cs q input x =
        blockResult m cs q input x) := by
  refine ⟨fun i => actual_guard cs q i, ?_⟩
  intro arith h
  rcases List.mem_cons.mp h with rfl | h
  · exact source_output disjoint m input x _ (fun a b => (actual_rows m a b).1)
  rcases List.mem_cons.mp h with rfl | h
  · exact source_output disjoint m input x _ (fun a b => (actual_rows m a b).2.1)
  rcases List.mem_cons.mp h with rfl | h
  · exact source_output disjoint m input x _ (fun a b => (actual_rows m a b).2.2)
  rcases List.mem_cons.mp h with rfl | no
  · exact source_output disjoint m input x _ (cuda_rows m)
  · simp at no


-- Both rows use the four saved input components. The loop theorem works
-- for arbitrary arithmetic, including a caller's rounded pair operation.
def storePair (op : Number → Number → Number × Number) (cs : List Nat) (q : Nat)
    (mem : Nat → Number) (i x : Nat) : Number :=
  if owner cs q i then
    let j := i ||| 2^q
    let pair := op (mem i) (mem j)
    if x = i then pair.1 else if x = j then pair.2 else mem x
  else mem x

private theorem saved_pair {cs : List Nat} {q i : Nat} (apart : q ∉ cs)
    (active : owner cs q i = true) (op : Number → Number → Number × Number)
    (indices : List Nat) (once : indices.Nodup) (mem : Nat → Number) :
    let final := indices.foldl (storePair op cs q) mem
    (final i, final (i ||| 2^q)) =
      if i ∈ indices then op (mem i) (mem (i ||| 2^q)) else (mem i, mem (i ||| 2^q)) := by
  induction indices generalizing mem with
  | nil => simp
  | cons j rest ih =>
    obtain ⟨fresh, tail⟩ := List.nodup_cons.mp once
    simp only [List.foldl_cons]
    rw [ih tail]
    by_cases same : i = j
    · subst j
      have low : i.testBit q = false := by simpa [owner] using (Bool.and_eq_true _ _ |>.mp active).2
      have ne : (i ||| 2^q) ≠ i := by
        intro eq
        have h := congrArg (fun v : Nat => v.testBit q) eq
        simp [Nat.testBit_or, low] at h
      simp [fresh, storePair, active, ne]
    · cases other : owner cs q j with
      | false => simp [storePair, other, same]
      | true =>
        obtain ⟨a,b,c⟩ := unique_pair apart active other same
        simp [storePair, other, same, a, b, c]

theorem controlled_loop {cs : List Nat} {q n : Nat} (apart : q ∉ cs) (target : q < n)
    (op : Number → Number → Number × Number) (mem : Nat → Number) (x : Nat) (inside : x < 2^n) :
    (List.range (2^n)).foldl (storePair op cs q) mem x =
      fromOwner (fun r a b => atRow (op a b) r) cs q mem x := by
  unfold fromOwner
  cases low : owner cs q x with
  | true =>
    have pair := saved_pair apart low op _ (List.nodup_range (n := 2^n)) mem
    simpa [inside, atRow] using congrArg Prod.fst pair
  | false =>
    cases high : owner cs q (x ^^^ 2^q) with
    | true =>
      have fits := Nat.xor_lt_two_pow inside (Nat.pow_lt_pow_right (by decide : 1 < 2) target)
      have peer : ((x ^^^ 2^q) ||| 2^q) = x := by
        simp only [owner, subset_is_all] at high
        have h : BasisPermutation.owner cs q (x ^^^ 2^q) = true := high
        rw [BasisPermutation.controlled_owned_peer h]
        have on := (Bool.and_eq_true _ _ |>.mp high).1
        simp [BasisPermutation.controlled, enabled] at on ⊢
        simp [on, Nat.xor_assoc]
      have pair := saved_pair apart high op _ (List.nodup_range (n := 2^n)) mem
      simpa [fits, peer, atRow] using congrArg Prod.snd pair
    | false =>
      have keep (i : Nat) (m : Nat → Number) : storePair op cs q m i x = m x := by
        by_cases active : owner cs q i = true
        · have diff : x ≠ i := by intro e; subst i; simp [low] at active
          have notPeer : x ≠ (i ||| 2^q) := by
            intro eq
            have h : BasisPermutation.owner cs q i = true := by
              simpa only [owner, subset_is_all, BasisPermutation.owner, enabled] using active
            have on := (Bool.and_eq_true _ _ |>.mp h).1
            rw [eq, BasisPermutation.controlled_owned_peer h] at high
            simp [BasisPermutation.controlled, on, Nat.xor_assoc, active] at high
          simp [storePair, active, diff, notPeer]
        · simp [storePair, active]
      have unchanged (is : List Nat) (m : Nat → Number) :
          is.foldl (storePair op cs q) m x = m x := by
        induction is generalizing m with
        | nil => rfl
        | cons i is ih => rw [List.foldl_cons, ih, keep]
      exact unchanged _ _

theorem cpu_controlled {cs : List Nat} {q n : Nat} (apart : q ∉ cs) (target : q < n)
    (m : Matrix) (mem : Nat → Number) (x : Nat) (inside : x < 2^n)
    (arith : Matrix → Number → Number → Number × Number)
    (cpu : arith = NativeControlled.cpu32 ∨ arith = NativeControlled.cpu64) :
    (List.range (2^n)).foldl (storePair (arith m) cs q) mem x = blockResult m cs q mem x := by
  rw [controlled_loop apart target _ _ _ inside]
  exact (source_routes apart m mem x).2 arith (by rcases cpu with rfl | rfl <;> simp)

end ControlledMatrix
