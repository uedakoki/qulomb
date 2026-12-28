-- M-001: one measurement of a basis state into a zeroed classical register.
namespace Measurement

-- The low bit comes from the first target, not the lowest numbered target.
def pack (basis : Nat) : List Nat → Nat
  | [] => 0
  | q :: qs => (basis.testBit q).toNat + 2 * pack basis qs

theorem packed_bit (basis : Nat) (qs : List Nat) (i : Nat) (hi : i < qs.length) :
    (pack basis qs).testBit i = basis.testBit qs[i] := by
  induction qs generalizing i with
  | nil => simp at hi
  | cons q qs ih =>
    cases i with
    | zero => cases h : basis.testBit q <;> simp [pack, h]
    | succ i =>
      rw [pack, Nat.testBit_succ, Nat.add_mul_div_left _ _ (by decide : 0 < 2)]
      cases basis.testBit q <;> simp [ih i (by simpa using hi)]

-- In natural qubit order every bit stays at its original position.
theorem full_basis_bit (basis n q : Nat) (hq : q < n) :
    (pack basis (List.range n)).testBit q = basis.testBit q := by
  rw [packed_bit basis _ q (by simpa using hq), List.getElem_range]

-- Scatter the packed low bits into the specified classical positions.
def write (outcome : Nat) : List Nat → Nat
  | [] => 0
  | c :: cs => (if outcome.testBit 0 then 2 ^ c else 0) ||| write (outcome / 2) cs

theorem unwritten (outcome c : Nat) (cs : List Nat) (hc : c ∉ cs) :
    (write outcome cs).testBit c = false := by
  induction cs generalizing outcome with
  | nil => simp [write]
  | cons d ds ih =>
    simp only [List.mem_cons, not_or] at hc
    rw [write, Nat.testBit_or, ih _ hc.2]
    split <;> simp [Ne.symm hc.1]

theorem written_bit (outcome : Nat) (cs : List Nat) (hd : cs.Nodup)
    (i : Nat) (hi : i < cs.length) :
    (write outcome cs).testBit cs[i] = outcome.testBit i := by
  induction cs generalizing i outcome with
  | nil => simp at hi
  | cons c cs ih =>
    obtain ⟨hc, hd⟩ := List.nodup_cons.mp hd
    rw [write, Nat.testBit_or]
    cases i with
    | zero =>
      rw [List.getElem_cons_zero, unwritten _ _ _ hc]
      split <;> simp_all
    | succ i =>
      have hi' : i < cs.length := by simpa using hi
      have hne : c ≠ cs[i] := fun h => hc (h.symm ▸ List.getElem_mem hi')
      rw [List.getElem_cons_succ, ih _ hd i hi', Nat.testBit_succ]
      split <;> simp [hne]

theorem paired_bit (basis : Nat) (qs cs : List Nat) (hd : cs.Nodup)
    (h : qs.length = cs.length) (i : Nat) (hi : i < qs.length) :
    (write (pack basis qs) cs).testBit (cs[i]'(h ▸ hi)) = basis.testBit qs[i] := by
  rw [written_bit _ _ hd, packed_bit]

-- M-011: writes are in execution order; each replaces exactly one bit.
def applyClassicalWrites (initial : Nat → Bool) (writes : List (Nat × Bool)) : Nat → Bool :=
  writes.foldl (fun bits (dest, value) i => if dest == i then value else bits i) initial

theorem classical_last_write_wins (initial : Nat → Bool) (writes : List (Nat × Bool))
    (i : Nat) :
    applyClassicalWrites initial writes i =
      ((writes.reverse.find? (fun w => w.1 == i)).map Prod.snd).getD (initial i) := by
  induction writes generalizing initial with
  | nil => rfl
  | cons w ws ih =>
    rcases w with ⟨dest, value⟩
    rw [applyClassicalWrites, List.foldl_cons, ← applyClassicalWrites, ih,
      List.reverse_cons, List.find?_append]
    cases ws.reverse.find? (fun w => w.1 == i) with
    | none => cases h : (dest == i) <;> simp [h]
    | some _ => rfl

/-- info: 'Measurement.classical_last_write_wins' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms classical_last_write_wins

-- QURI-TS-001. Before the common normalization, paired amplitudes
-- a, i*b become a, b after S† and (a+b), (a-b) after an unscaled H.
-- CNOT permutes the upper half. Conjugating the input swaps the weights.
def terminalPair (n low mask : Nat) (a b : Rat) : (Nat × Rat) × (Nat × Rat) :=
  ((low, (a+b)*(a+b)), (2^n + (low ^^^ mask), (a-b)*(a-b)))

theorem terminal_sampler (n low mask : Nat) (valid : low < 2^n) (target : mask < 2^n) (a b : Rat) :
    let p := terminalPair n low mask a b
    let q := terminalPair n low mask a (-b)
    p.1.1 = low ∧ 2^n ≤ p.2.1 ∧ p.2.1 < 2^(n+1) ∧ ((p.2.1 - 2^n) ^^^ mask) = low ∧
      p.1.2 + p.2.2 = 2*(a*a + b*b) ∧ p.1.2 = q.2.2 ∧ p.2.2 = q.1.2 := by
  have upper := Nat.xor_lt_two_pow valid target
  simp only [terminalPair, Nat.add_sub_cancel_left, Nat.xor_assoc, Nat.xor_self,
    Nat.xor_zero, Nat.pow_succ]
  grind

#print axioms terminal_sampler

/-- info: 'Measurement.full_basis_bit' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms full_basis_bit
/-- info: 'Measurement.unwritten' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms unwritten
/-- info: 'Measurement.paired_bit' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms paired_bit

-- M-013: the quotient-and-remainder expression checked in CPU production
-- gives the least whole-word capacity for any natural bit width.
theorem classical_word_capacity (width : Nat) :
    let words := width / 64 + (if width % 64 = 0 then 0 else 1)
    width ≤ 64 * words ∧ ∀ other : Nat, width ≤ 64 * other → words ≤ other := by
  dsimp only
  split <;> constructor <;> (try intro other h) <;> omega

end Measurement
