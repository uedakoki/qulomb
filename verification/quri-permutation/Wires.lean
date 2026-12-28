namespace QuriBasis
open Measurement ScalarAngle Marginal
variable {n : Nat}

abbrev Word (n : Nat) := Fin (2 ^ n)

abbrev wires (x : Word n) (i : Fin n) := x.val.testBit i.val

def readWires : {n : Nat} → (Fin n → Bool) → Nat
  | 0, _ => 0
  | _ + 1, x => (x 0).toNat + 2 * readWires (fun i => x i.succ)

theorem read_wires (x : Word n) : readWires (wires x) = x.val := by
  induction n with
  | zero => simp [readWires]
  | succ n ih =>
    let y : Word n := ⟨x.val / 2, (Nat.div_lt_iff_lt_mul (by decide : 0 < 2)).mpr
      (by rw [← Nat.pow_succ]; exact x.isLt)⟩
    have tail : (fun i : Fin n => wires x i.succ) = wires y := by
      funext i; exact Nat.testBit_succ x.val i.val
    rw [readWires, tail, ih]
    simp only [wires, Fin.val_zero, Nat.testBit_zero, y]
    by_cases h : x.val % 2 = 1 <;> simp [h] <;> omega

theorem wires_eq (x y : Word n) : wires x = wires y ↔ x = y := by
  exact ⟨fun h => Fin.ext (by rw [← read_wires x, h, read_wires]), congrArg wires⟩

theorem target_order (qs : List Nat) (x : Nat) (i : Fin qs.length) :
    wires (n := qs.length) ⟨pack x qs, pack_lt x qs⟩ i = x.testBit qs[i.val] :=
  packed_bit x qs i.val i.isLt

theorem xor_nonzero (l r : Word n) (ne : l ≠ r) : l.val ^^^ r.val ≠ 0 := by
  intro eq
  apply ne
  apply Fin.ext
  have h := congrArg (fun a => a ^^^ r.val) eq
  simpa [Nat.xor_assoc] using h

def pivot (l r : Word n) (ne : l ≠ r) : Fin n :=
  ⟨(l.val ^^^ r.val).log2, (Nat.log2_lt (xor_nonzero l r ne)).mpr
    (Nat.xor_lt_two_pow l.isLt r.isLt)⟩

theorem pivot_spec (l r : Word n) (ne : l ≠ r) :
    wires l (pivot l r ne) ≠ wires r (pivot l r ne) ∧
    ∀ i, pivot l r ne < i → wires l i = wires r i := by
  constructor
  · have h := Nat.testBit_log2 (xor_nonzero l r ne)
    rw [Nat.testBit_xor] at h
    intro e
    change l.val.testBit _ = r.val.testBit _ at e
    simp only [pivot] at e
    rw [e] at h
    simp at h
  · intro i hi
    have h := Nat.testBit_lt_two_pow ((Nat.log2_lt (xor_nonzero l r ne)).mp
      (show (l.val ^^^ r.val).log2 < i.val from hi))
    rw [Nat.testBit_xor] at h
    unfold wires
    cases hl : l.val.testBit i.val <;> cases hr : r.val.testBit i.val <;> simp_all

theorem source_prepare (undo : Bool) (l r : Word n) (k : Fin n) :
    sourcePrepare undo l r k = prepare (wires l) (wires r) k := by
  have extract (x i : Nat) : (x >>> i &&& 1 != 0) = x.testBit i := by
    rw [Nat.and_comm]; rfl
  have zero (x i : Nat) : (x >>> i &&& 1 == 0) = !x.testBit i := by
    rw [← extract]; exact (Bool.not_not _).symm
  funext x i
  have common (b : Bool) : (if b then wires r else wires l) i =
      (if b then r.val else l.val).testBit i.val := by cases b <;> rfl
  simp only [sourcePrepare, extract, zero, Nat.testBit_xor, prepare, wires]
  have bits (a b : Bool) : (a ^^ b) = (a != b) := by cases a <;> cases b <;> rfl
  simp only [bits, Bool.not_eq_true']
  rw [common]
  cases undo
  · rfl
  · simp only [ite_true]
    split <;> split <;> cases x i <;> cases x k <;> simp_all

def sourcePair (l r : Word n) (k : Fin n) (x : Fin n → Bool) :=
  let before := sourcePrepare false l r k x
  let after := if ∀ i, i ≠ k → before i = true then
    fun i => if i = k then !before i else before i
    else before
  sourcePrepare true l r k after

theorem source_pair (l r : Word n) (k : Fin n) (x : Fin n → Bool) :
    sourcePair l r k x = pairX (wires l) (wires r) k x := by
  simp only [sourcePair, source_prepare, pairX]

def wireSwaps (l : Word n) : List (Word n) → (Fin n → Bool) → (Fin n → Bool)
  | [], x => x
  | r :: rest, x =>
    if h : l = r then wireSwaps l rest x
    else wireSwaps l rest (sourcePair l r (pivot l r h) x)

theorem wire_swaps (l : Word n) (tail : List (Word n)) (x : Word n) :
    wireSwaps l tail (wires x) = wires (swaps l tail x) := by
  classical
  induction tail generalizing x with
  | nil => rfl
  | cons r rest ih =>
    rw [wireSwaps, swaps]
    by_cases ne : l = r
    · subst r; by_cases e : x = l <;> simp [e, ih]
    obtain ⟨different, above⟩ := pivot_spec l r ne
    rw [dite_eq_right ne, source_pair, pair_swap _ _ _ different above, wires_eq, wires_eq]
    split
    · rw [ih]
    split <;> rw [ih]

def wireCycles : Cycles n → (Fin n → Bool) → (Fin n → Bool)
  | [], x => x
  | (l, tail) :: rest, x => wireCycles rest (wireSwaps l tail x)

theorem wire_cycles (cycles : Cycles n) (x : Word n) :
    wireCycles cycles (wires x) = wires (runCycles cycles x) := by
  induction cycles generalizing x with
  | nil => rfl
  | cons head rest ih =>
    obtain ⟨l, tail⟩ := head
    rw [wireCycles, wire_swaps, runCycles, ih]

-- Consecutive even and odd labels have the same high bits. Their controlled
-- diagonal therefore uses bit zero without changing the label.
theorem diagonal_select (l r j : Word n) (m : Nat)
    (lo : l.val = 2*m) (hi : r.val = 2*m+1) (ne : l ≠ r) :
    let k := pivot l r ne
    k.val = 0 ∧
    ((∀ i, i ≠ k → sourcePrepare false l r k (wires j) i = true) ↔ j.val / 2 = m) ∧
    sourcePrepare false l r k (wires j) k = j.val.testBit 0 ∧
    sourcePrepare true l r k (sourcePrepare false l r k (wires j)) = wires j := by
  obtain ⟨different, above⟩ := pivot_spec l r ne
  have k0 : (pivot l r ne).val = 0 := by
    unfold wires at different
    cases h : (pivot l r ne).val with
    | zero => rfl
    | succ i =>
      rw [h, Nat.testBit_succ, Nat.testBit_succ, show l.val / 2 = r.val / 2 by omega] at different
      exact False.elim (different rfl)
  simp only [source_prepare, undo, prepare_pivot, selected_pair _ _ _ different above,
    wires_eq, Fin.ext_iff, k0, wires, true_and, and_true]
  omega

-- The diagonal is emitted in ascending pairs. Only one of them can act.
def phasePairs (d : Nat → Rat × Rat) (j : Nat) (a : Rat × Rat) : Nat → Rat × Rat
  | 0 => a
  | m + 1 =>
    let before := phasePairs d j a m
    if j / 2 = m then
      let row := if j.testBit 0 then 2*m+1 else 2*m
      phaseMul (d row) before
    else before

theorem phase_pairs (d : Nat → Rat × Rat) (j : Nat) (a : Rat × Rat) (m : Nat) :
    phasePairs d j a m = if j / 2 < m then phaseMul (d j) a else a := by
  induction m with
  | zero => simp [phasePairs]
  | succ m ih =>
    rw [phasePairs, ih]
    by_cases h : j / 2 = m
    · have row : (if j.testBit 0 then 2*m+1 else 2*m) = j := by
        rw [Nat.testBit_zero]
        split <;> simp_all <;> omega
      simp only [row, h]; simp
    · simp [h, show (j / 2 < m + 1) = (j / 2 < m) by apply propext; omega]

def emitted (qs cs : List Nat) (v : Word cs.length) (t : Table qs.length)
    (x : Nat) (a : Rat × Rat) :=
  let input : Word qs.length := ⟨pack x qs, pack_lt x qs⟩
  let control : Word cs.length := ⟨pack x cs, pack_lt x cs⟩
  if ∀ i, (if wires v i then wires control i else !(wires control i)) = true then
    let cycles := scan t.perm (2^qs.length) (List.finRange _)
    let j := readWires (wireCycles cycles (wires input))
    let d := fun i => if h : i < 2 ^ qs.length then t.phase ⟨i,h⟩ else (1, 0)
    ((x ^^^ write input.val qs) ||| write j qs, phasePairs d j a (2^qs.length / 2))
  else (x, a)

theorem emitted_basis (qs cs : List Nat) (nonempty : qs ≠ []) (v : Word cs.length)
    (t : Table qs.length) (x : Nat) (a : Rat × Rat) :
    emitted qs cs v t x a = applyBasis qs cs v.val t x a := by
  rw [← from_table]
  simp only [emitted, negative_controls, wires_eq, Fin.ext_iff, wire_cycles, read_wires,
    phase_pairs, execute]
  have bound (j : Word qs.length) : j.val / 2 < 2 ^ qs.length / 2 := by
    have h := j.isLt
    have size : 2 ^ qs.length = 2 ^ (qs.length - 1) * 2 := by
      rw [← Nat.pow_succ]
      congr 1
      have := List.length_pos_iff.mpr nonempty
      omega
    omega
  simp [bound]

#print axioms target_order
#print axioms diagonal_select
#print axioms emitted_basis
end QuriBasis
