import CpuSeedMass
import EmittedKey
import SeededMass
import Mathlib.Tactic.NormNum

namespace CpuHadamard

open CpuShotTrace

inductive Precision where | f32 | f64

-- Independent IEEE rounding cells for one finite family, not an emulator.
-- Binary32 widens before squaring. All subsequent operations are binary64
-- until the selected f32 amplitude is cast back.
def h64 : ℚ := 6369051672525773 / 2^53
def h : Precision → ℚ
  | .f32 => 11863283 / 2^24
  | .f64 => h64
def mass : Precision → ℚ
  | .f32 => 140737483538089 / 2^48
  | .f64 => 4503599627370497 / 2^53
def inv : Precision → ℚ
  | .f32 => 4503599781522149 / 2^51
  | .f64 => 4503599627370495 / 2^51
def root : Precision → ℚ
  | .f32 => 6369051781527451 / 2^52
  | .f64 => 1592262918131443 / 2^50
def massUlp : Precision → ℚ
  | .f32 => 1 / 2^54
  | .f64 => 1 / 2^53
def invUlp : Precision → ℚ
  | .f32 => 1 / 2^51
  | .f64 => 1 / 2^52

def inCell (v down up exact : ℚ) : Prop :=
  v - down / 2 < exact ∧ exact < v + up / 2

-- Strict midpoints avoid all tie-mode ambiguities in the coefficient and
-- normalizing scale. The square inequalities locate the positive roots.
theorem numeric_cells (p : Precision) :
    (h64 - 1 / 2^54)^2 < (1 : ℚ)/2 ∧ (1 : ℚ)/2 < (h64 + 1 / 2^54)^2 ∧
    (p = .f32 → inCell (h p) (1 / 2^24) (1 / 2^24) h64) ∧
    0 < h p ∧ 0 < mass p ∧
    inCell (mass p) (massUlp p) (massUlp p) ((h p)^2) ∧
    inCell (inv p) (invUlp p) (invUlp p) (1 / mass p) ∧
    0 < root p - 1 / 2^53 ∧
    (root p - 1 / 2^53)^2 < inv p ∧ inv p < (root p + 1 / 2^53)^2 ∧
    inCell 1 (1 / 2^53) (1 / 2^52) (h p * root p) := by
  cases p <;> norm_num [h64, h, mass, inv, root, massUlp, invUlp, inCell]

def nearest (finite : ℚ → Prop) (x y : ℚ) : Prop :=
  finite y ∧ ∀ z, finite z → |x-y| ≤ |x-z|

-- For every one of the 53-bit ticks: even the largest grid point below
-- 1/2 is strictly below the preceding binary64 midpoint, while the point
-- at 1/2 gives the representable weight exactly. Compare in the real
-- selector's strict order. Two positive bins ensure the other result is
-- 1 even when only the rounded-tail fallback is available.
theorem rounded_threshold (p : Precision) (q : Nat) (y : ℚ)
    (finite : ℚ → Prop) (high : finite (mass p)) (low : finite (mass p - massUlp p))
    (rounds : nearest finite ((q : ℚ) / 2^53 * (2 * mass p)) y) :
    y < mass p ↔ q < 2^52 := by
  have factor : 0 < 2 * mass p := by cases p <;> norm_num [mass]
  have gap : 0 < massUlp p := by cases p <;> norm_num [massUlp]
  have strict : ((2^52 - 1 : ℚ) / 2^53) * (2 * mass p) <
      mass p - massUlp p / 2 := by cases p <;> norm_num [mass, massUlp]
  have half : ((2^52 : ℚ) / 2^53) * (2 * mass p) = mass p := by
    norm_num
    ring
  let x : ℚ := (q : ℚ) / 2^53 * (2 * mass p)
  change nearest finite x y at rounds
  by_cases cut : q < 2^52
  · have maxQ : (q : ℚ) ≤ 2^52 - 1 := by
      norm_num at cut ⊢
      exact_mod_cast (Nat.le_of_lt_succ cut)
    have below : x < mass p - massUlp p / 2 :=
      (mul_le_mul_of_nonneg_right
        (div_le_div_of_nonneg_right maxQ (by positivity)) factor.le).trans_lt strict
    refine iff_of_true ?_ cut
    by_contra! no
    have r := rounds.2 _ low
    rw [abs_of_nonpos (show x-y ≤ 0 by linarith)] at r
    rcases le_or_gt (x-(mass p-massUlp p)) 0 with sign | sign
    · rw [abs_of_nonpos sign] at r
      linarith
    · rw [abs_of_pos sign] at r
      linarith
  · have minQ : (2^52 : ℚ) ≤ q := by exact_mod_cast Nat.le_of_not_gt cut
    have above : mass p ≤ x :=
      half ▸ mul_le_mul_of_nonneg_right
        (div_le_div_of_nonneg_right minQ (by positivity)) factor.le
    refine iff_of_false ?_ cut
    intro tooLow
    have r := rounds.2 _ high
    rw [abs_of_nonneg (show 0 ≤ x-y by linarith),
      abs_of_nonneg (show 0 ≤ x-mass p by linarith)] at r
    linarith

def choice (s : Cursor) : Bool := decide (2^52 ≤ sourceTick s)

theorem choice_is_upper_half (s : Cursor) :
    choice s = decide (2^63 ≤ (sourceAdvance s).toNat) := by
  have threshold : 2^52 ≤ (sourceAdvance s).toNat / 2048 ↔
      2^63 ≤ (sourceAdvance s).toNat := Nat.le_div_iff_mul_le (by decide)
  simp only [choice, CpuSeedMass.source_tick, CpuSeedMass.tick, threshold]

-- Sign of H_{next,current}: only the lower-right entry is negative.
structure Basis where
  bit : Bool
  negative : Bool

def afterCollapse (state : Basis) (next : Bool) : Basis :=
  ⟨next, xor state.negative (state.bit && next)⟩

-- Preparation is distinct from the basis state used by the next round.
inductive Leaf where
  | basis (state : Basis)
  | split (previous : Basis)

def circuit (start : Nat) : Nat → List (Command Unit)
  | 0 => []
  | n+1 => .gate () :: .measure [0] [start] :: circuit (start+1) n

def writes (seed : Cursor) (start : Nat) : Nat → List (Nat × Bool)
  | 0 => []
  | n+1 => (start, choice seed) :: writes (sourceAdvance seed) (start+1) n

def store (key : Key) (bit : Nat) (value : Bool) : Key :=
  (PackedBitBridge.writeOne (key.map (BitVec.ofNat 64)) (bit,value)).map BitVec.toNat

def unsigned (key : Key) : Prop := ∀ w ∈ key, w < 2^64

theorem store_unsigned (key : Key) (bit : Nat) (value : Bool) :
    unsigned (store key bit value) := by
  intro w appears
  obtain ⟨w', _, rfl⟩ := List.mem_map.mp appears
  exact w'.isLt

@[simp] theorem store_length (key : Key) (bit : Nat) (value : Bool) :
    (store key bit value).length = key.length := by
  simp [store, PackedBitBridge.writeOne]

-- The handles represent the actual two stored planes for the selected
-- precision. Their leaf correspondence is checked outside this recurrence.
structure Leaves (ops : Ops Unit Leaf E) : Prop where
  gate : ∀ a, ops.gate (.basis a) () = .ok (.split a)
  -- The two positive bins mean a miss on the first always selects the
  -- second, either by crossing or by the last-positive fallback.
  bins : ∃ (p : Precision) (finite : ℚ → Prop), finite (mass p) ∧
    finite (mass p - massUlp p) ∧ ∀ a s, ∃ y,
      nearest finite ((sourceTick s : ℚ) / 2^53 * (2 * mass p)) y ∧
      ops.select (.split a) [0] s =
        .ok ((if y < mass p then 0 else 1), sourceAdvance s)
  collapse : ∀ a (b : Bool), ops.collapse (.split a) [0] b.toNat =
    .ok (.basis (afterCollapse a b))
  write : ∀ key i (b : Bool), unsigned key → i / 64 < key.length →
    ops.write key [i] b.toNat = .ok (store key i b)

theorem Leaves.select {ops : Ops Unit Leaf E} (leaf : Leaves ops) (a : Basis) (s : Cursor) :
    ops.select (.split a) [0] s = .ok ((choice s).toNat, sourceAdvance s) := by
  obtain ⟨p, finite, high, low, bins⟩ := leaf.bins
  obtain ⟨y, rounds, result⟩ := bins a s
  simp only [result, rounded_threshold p (sourceTick s) y finite high low rounds]
  rcases lt_or_ge (sourceTick s) (2^52) with below | above
  · rw [ite_eq_left below, choice, decide_eq_false (Nat.not_le_of_lt below)]; rfl
  · rw [ite_eq_right (Nat.not_lt_of_ge above), choice, decide_eq_true above]; rfl

theorem repeated (ops : Ops Unit Leaf E) (leaf : Leaves ops)
    (n start : Nat) (state : Basis) (key : Key) (seed : Cursor)
    (words : unsigned key) (fits : start + n ≤ key.length * 64) :
    commands ops (.basis state) key seed (circuit start n) =
      .ok ((writes seed start n).foldl (fun k w => store k w.1 w.2) key,
        afterDraws sourceAdvance n seed) := by
  induction n generalizing start state key seed with
  | zero => rfl
  | succ n ih =>
    have room : start < key.length * 64 :=
      (Nat.lt_succ_of_le (Nat.le_add_right start n)).trans_le fits
    have address : start / 64 < key.length := (Nat.div_lt_iff_lt_mul (by decide)).2 room
    have inv := store_unsigned key start (choice seed)
    have fits' : start + 1 + n ≤ (store key start (choice seed)).length * 64 := by
      simpa only [store_length, Nat.add_assoc, Nat.add_comm 1 n] using fits
    rw [circuit, commands, leaf.gate, Except.bind]
    rw [commands, leaf.select, Except.bind]
    dsimp only
    rw [leaf.collapse, Except.bind,
      leaf.write key start (choice seed) words address, Except.bind]
    rw [writes, List.foldl_cons, afterDraws]
    exact ih (start + 1) (afterCollapse state (choice seed))
      (store key start (choice seed)) (sourceAdvance seed) inv fits'

def foldedKey (seed : Cursor) (n width : Nat) : Key :=
  (writes seed 0 n).foldl (fun k w => store k w.1 w.2) (List.replicate width 0)

theorem one_shot (ops : Ops Unit Leaf E) (leaf : Leaves ops)
    (n width : Nat) (seed : Cursor)
    (words : ops.newWords = .ok (List.replicate width 0))
    (state : ops.newState = .ok (.basis ⟨false, false⟩))
    (fits : n ≤ width * 64) :
    next ops (circuit 0 n) seed =
      .ok (foldedKey seed n width, afterDraws sourceAdvance n seed) := by
  have room : 0 + n ≤ (List.replicate width (0 : Nat)).length * 64 := by simpa using fits
  have zeroWords : unsigned (List.replicate width 0) := by
    intro w mem
    have same : w = 0 := (List.mem_replicate.mp mem).2
    rw [same]
    decide
  simpa only [next, words, state, Except.bind, foldedKey] using
    repeated ops leaf n 0 ⟨false, false⟩ (List.replicate width 0) seed zeroWords room

theorem public_one_shot (ops : Ops Unit Leaf E) (leaf : Leaves ops)
    (n width : Nat) (seed : Cursor)
    (words : ops.newWords = .ok (List.replicate width 0))
    (state : ops.newState = .ok (.basis ⟨false, false⟩))
    (fits : n ≤ width * 64)
    (commit : ops.commit [] (foldedKey seed n width) = .ok ())
    (validate : ops.validate [(foldedKey seed n width, 1)] = .ok ()) :
    (run ops (circuit 0 n) 1 [] seed).map (List.map ActualHistogram.encodeRow) =
      .ok [(sourceKey 0 0 (foldedKey seed n width), 1)] := by
  rw [run, one_shot ops leaf n width seed words state fits]
  simp only [Except.bind, commit, run, ShotHistogram.record, validate, Except.map,
    List.map_cons, List.map_nil, ActualHistogram.encodeRow]

local instance wordFintype (n : Nat) : Fintype (BitVec n) :=
  Fintype.ofEquiv (Fin (2^n)) ⟨BitVec.ofFin, BitVec.toFin, BitVec.toFin_ofFin, BitVec.ofFin_toFin⟩

private theorem wordCard (n : Nat) : Fintype.card (BitVec n) = 2^n :=
  (Fintype.card_congr (show BitVec n ≃ Fin (2^n) from
    ⟨BitVec.toFin, BitVec.ofFin, BitVec.ofFin_toFin, BitVec.toFin_ofFin⟩)).trans (Fintype.card_fin _)

def outcome65 (ops : Ops Unit Leaf E) (seed : Cursor) : Option (BitVec 65) :=
  match next ops (circuit 0 65) seed with
  | .error _ => none
  | .ok (key, _) => some (BitVec.ofNat 65 (sourceKey 0 0 key))

/-- The integer's 65 measured positions are a deterministic function of
    the 64-bit seed. A failure atom, if present, cannot fill a missing key.
    This is a bound versus independent fair bits, not an IID claim. -/
theorem finite_seed_gap (ops : Ops Unit Leaf E) (p ideal : Option (BitVec 65) → ℚ)
    (sameMass : (∑ k, p k) = ∑ k, ideal k)
    (supported : ∀ k, some k ∉ Finset.univ.image (outcome65 ops) → p (some k) = 0)
    (fair : ∀ k, ideal (some k) = 1 / 2^65) :
    1 / 2 ≤ SeededMass.tv p ideal := by
  classical
  let absent := (Finset.univ : Finset (BitVec 65)).filter fun k =>
    some k ∉ Finset.univ.image (outcome65 ops)
  have count := SeededMass.missing_keys (outcome65 ops)
  change absent.card + Fintype.card (BitVec 64) ≥ Fintype.card (BitVec 65) at count
  rw [wordCard 64, wordCard 65] at count
  have many : 2^64 ≤ absent.card := by omega
  have mass := SeededMass.uniform_absence absent p ideal (1 / 2^65) (by positivity)
    sameMass (fun k hk => supported k (Finset.mem_filter.mp hk).2) fair
  have bound : ((2 : ℚ)^64) ≤ absent.card := by exact_mod_cast many
  calc
    (1 : ℚ) / 2 = 2^64 * (1 / 2^65) := by norm_num
    _ ≤ (absent.card : ℚ) * (1 / 2^65) :=
      mul_le_mul_of_nonneg_right bound (by positivity)
    _ ≤ _ := mass

#print axioms numeric_cells
#print axioms rounded_threshold
#print axioms choice_is_upper_half
#print axioms Leaves.select
#print axioms repeated
#print axioms one_shot
#print axioms public_one_shot
#print axioms finite_seed_gap
end CpuHadamard
