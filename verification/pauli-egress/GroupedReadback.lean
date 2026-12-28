namespace GroupedEstimator
open ScalarAngle

abbrev C := Rat × Rat

def plus (a b : C) : C := (a.1 + b.1, a.2 + b.2)
def zSign (odd : Bool) : Rat :=
  if odd then -1 else 1

theorem parity_product (bits : List Bool) :
    zSign (bits.foldl (· ^^ ·) false) = (bits.map zSign).prod := by
  have step (bit acc : Bool) : zSign (acc ^^ bit) = zSign acc * zSign bit := by
    cases bit <;> cases acc <;> decide +kernel
  have loop (bits : List Bool) (acc : Bool) :
      zSign (bits.foldl (· ^^ ·) acc) = zSign acc * (bits.map zSign).prod := by
    induction bits generalizing acc with
    | nil => simp [Rat.mul_one]
    | cons b tail ih =>
      simp only [List.foldl_cons, List.map_cons, List.prod_cons]
      rw [ih, step, Rat.mul_assoc]
  simpa [zSign, Rat.one_mul] using loop bits false

-- Unnormalised source matrices: H has norm factor 2 in its Gram form.
-- Y uses H S† as selected by the extracted measurement circuit.
inductive Axis where
  | x | y | z

structure Site where
  axis : Axis
  measured : Bool
  left : Bool
  right : Bool

def rotation (axis : Axis) (row col : Bool) : C :=
  match axis with
  | .z => (if row = col then 1 else 0, 0)
  | .x => (zSign (row && col), 0)
  | .y => phaseMul (zSign (row && col), 0) (if col then sourceYPhase else (1, 0))

def normaliser (axis : Axis) : Rat :=
  match axis with
  | .z => 1
  | _ => 2

-- Independently specify the original Pauli matrix (or spectator identity).
def pauliEntry (s : Site) : C :=
  if !s.measured then (if s.left = s.right then 1 else 0, 0)
  else match s.axis with
  | .z => (if s.left = s.right then zSign s.left else 0, 0)
  | .x => (if s.left = s.right then 0 else 1, 0)
  | .y => (0, if s.left = s.right then 0 else if s.left then 1 else -1)

def elem (s : Site) (bit : Bool) : C :=
  scale (zSign (s.measured && bit)) (inner (rotation s.axis bit s.left) (rotation s.axis bit s.right))

theorem local_gram (s : Site) :
    plus (elem s false) (elem s true) = scale (normaliser s.axis) (pauliEntry s) := by
  rcases s with ⟨a, m, l, r⟩
  cases a <;> cases m <;> cases l <;> cases r <;> decide +kernel

def sumC : List C → C
  | [] => (0,0)
  | x :: xs => plus x (sumC xs)

private theorem sumC_append (a b : List C) : sumC (a ++ b) = plus (sumC a) (sumC b) := by
  induction a with
  | nil => simp [sumC, plus, Rat.zero_add]
  | cons x xs ih =>
    simp only [List.cons_append, sumC, ih, plus, Rat.add_assoc]

private theorem sumC_mul (a : C) (bs : List C) :
    sumC (bs.map (phaseMul a)) = phaseMul a (sumC bs) := by
  induction bs with
  | nil =>
    rcases a with ⟨ar, ai⟩
    simp only [List.map_nil, sumC, phaseMul, Rat.mul_zero, Rat.zero_add]
    decide +kernel
  | cons b bs ih =>
    obtain ⟨ar, ai⟩ := a
    obtain ⟨br, bi⟩ := b
    simp only [List.map_cons, sumC, ih, plus, phaseMul]
    congr 1 <;> grind

def choices : Nat → List (List Bool)
  | 0 => [[]]
  | n+1 => (choices n).map (false :: ·) ++ (choices n).map (true :: ·)

def entryProduct : List Site → List Bool → C
  | site :: sites, bit :: bits => phaseMul (elem site bit) (entryProduct sites bits)
  | _, _ => (1,0)

def tensorPauli : List Site → C
  | [] => (1,0)
  | s :: ss => phaseMul (pauliEntry s) (tensorPauli ss)

def factor : List Site → Rat
  | [] => 1
  | s :: ss => normaliser s.axis * factor ss

theorem factor_pos (sites : List Site) : 0 < factor sites := by
  induction sites with
  | nil => decide
  | cons s ss ih =>
    have axis : 0 < normaliser s.axis := by
      cases s.axis <;> decide
    exact Rat.mul_pos axis ih

private theorem scale_mul (a b : C) (r t : Rat) :
    phaseMul (scale r a) (scale t b) = scale (r * t) (phaseMul a b) := by
  rcases a with ⟨ar, ai⟩
  rcases b with ⟨br, bi⟩
  simp only [phaseMul, scale]
  congr 1 <;> grind

-- Sum the product of local rotation/conjugation/parity entries over the
-- whole computational basis. Each site of "sites" specifies the input
-- matrix row and column separately, not a product-state restriction.
theorem tensor_gram (sites : List Site) :
    sumC ((choices sites.length).map (entryProduct sites)) =
      scale (factor sites) (tensorPauli sites) := by
  induction sites with
  | nil => decide +kernel
  | cons s ss ih =>
    simp only [List.length_cons, choices, List.map_append, List.map_map, Function.comp_def,
      entryProduct, sumC_append]
    have lift (a : C) :
        sumC ((choices ss.length).map fun b => phaseMul a (entryProduct ss b)) =
          phaseMul a (sumC ((choices ss.length).map (entryProduct ss))) := by
      simpa only [List.map_map, Function.comp_def] using
        sumC_mul a ((choices ss.length).map (entryProduct ss))
    rw [lift, lift, ih]
    -- Distribute the left factor without assuming a real-valued amplitude.
    have split (a b c : C) : plus (phaseMul a c) (phaseMul b c) = phaseMul (plus a b) c := by
      rcases a with ⟨ar, ai⟩
      rcases b with ⟨br, bi⟩
      rcases c with ⟨cr, ci⟩
      simp only [phaseMul, plus]
      congr 1 <;> grind
    rw [split, local_gram]
    rw [scale_mul]
    rfl

private theorem sum_terms (rows : List (Rat × Nat)) (sign : Nat → Rat) (acc : Rat) :
    rows.foldl (fun total p => total + p.1 * sign p.2) acc =
      acc + (rows.map (fun p => p.1 * sign p.2)).sum := by
  induction rows generalizing acc with
  | nil => simp [Rat.add_zero]
  | cons p ps ih =>
    simp only [List.foldl_cons, ih, List.map_cons, List.sum_cons, Rat.add_assoc]

theorem ordered_probability_sum (probabilities : List Rat) (reconstruct : Nat → Rat) :
    sourceExpectation probabilities reconstruct =
      (probabilities.zipIdx.map (fun p => p.1 * reconstruct p.2)).sum := by
  simpa [sourceExpectation, Rat.zero_add] using sum_terms probabilities.zipIdx reconstruct 0

-- Per-slot reference; insensitive to group presentation order when a
-- label is covered exactly once, and indifferent to unrelated labels.
def expectedSlot (scores : List (Nat × Rat)) (slot : Nat × Option Rat) :
    Nat × Option Rat :=
  (slot.1, scores.foldl (fun old (label, score) => if label = slot.1 then some score else old) slot.2)

theorem source_original_slots (scores : List (Nat × Rat)) (slots : List (Nat × Option Rat)) :
    scores.foldl sourceWrite slots = slots.map (expectedSlot scores) := by
  induction scores generalizing slots with
  | nil =>
    change slots = slots.map id
    simp
  | cons score tail ih =>
    rw [List.foldl_cons, ih]
    simp only [sourceWrite, List.map_map, Function.comp_def, expectedSlot]
    apply List.map_congr_left
    intro i _
    rcases score with ⟨label, value⟩
    dsimp only
    split <;> simp_all [expectedSlot]

theorem original_slot_at (scores : List (Nat × Rat)) (slots : List (Nat × Option Rat)) (i : Nat) :
    (scores.foldl sourceWrite slots)[i]? = (slots[i]?).map (expectedSlot scores) := by
  rw [source_original_slots, List.getElem?_map]

private theorem unrelated_scores (scores : List (Nat × Rat)) (label : Nat) (prior : Option Rat)
    (unrelated : ∀ row ∈ scores, row.1 ≠ label) :
    (scores.foldl (fun old (key, value) => if key = label then some value else old) prior) = prior := by
  induction scores with
  | nil => rfl
  | cons head tail ih =>
    have h := unrelated head List.mem_cons_self
    have ht : ∀ row ∈ tail, row.1 ≠ label := fun row mem =>
      unrelated row (List.mem_cons_of_mem head mem)
    simp only [List.foldl_cons, h, ite_false]
    exact ih ht

-- Arbitrary grouping order, conditional on the upstream partition
-- containing this canonical label exactly once. Other labels cannot
-- change this slot, even when the original request repeats this label.
theorem covered_once (before after : List (Nat × Rat)) (label : Nat) (value : Rat)
    (prior : Option Rat)
    (right : ∀ row ∈ after, row.1 ≠ label) :
    expectedSlot (before ++ (label, value) :: after) (label, prior) =
      (label, some value) := by
  simp only [expectedSlot, List.foldl_append, List.foldl_cons, ite_true]
  rw [unrelated_scores after label (some value) right]

theorem identity_slot (identity : Nat) :
    sourceInitial identity [identity] = [(identity, some 1)] := by
  simp [sourceInitial]

theorem finish_some (xs : List Rat) : sourceFinish (xs.map some) = some xs := by
  induction xs <;> simp_all [sourceFinish, List.mapM_cons]

theorem missing_slot_fails {α : Type} (done rest : List (Option α)) :
    sourceFinish (done ++ none :: rest) = none := by
  unfold sourceFinish
  rw [List.mapM_append, List.mapM_cons]
  cases done.mapM id <;> rfl

theorem source_weighted_sum (values : List Rat) (weights : List C) :
    sourceWeighted values weights = sumC ((values.zip weights).map fun (v,w) => scale v w) := by
  have acc (pairs : List (Rat × C)) (total : C) :
      pairs.foldl (fun (r, i) (v, cr, ci) => (r + cr*v, i + ci*v)) total =
        plus total (sumC (pairs.map fun (v,w) => scale v w)) := by
    induction pairs generalizing total with
    | nil => simp [sumC, plus, Rat.add_zero]
    | cons head rest ih =>
      obtain ⟨v,cr,ci⟩ := head
      rw [List.foldl_cons, ih]
      simp only [List.map_cons, sumC, plus, scale]
      congr 1 <;> grind
  simpa [sourceWeighted, plus, Rat.zero_add] using acc (values.zip weights) (0,0)

end GroupedEstimator
