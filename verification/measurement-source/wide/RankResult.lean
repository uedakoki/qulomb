import Rank
import WideProbability
import GpuShotHandoff
import ShotOutcomeWidth
import Lean.Elab.Command
import Lean.Util.CollectAxioms

namespace WideRank
open ShotOutcomeWidth

-- Host packing is little-endian; a missing odd upper word is zero.
def registerPairs (words : List (BitVec 32)) : List (Nat × Nat) :=
  (List.range ((words.length + 1) / 2)).map fun i =>
    ((words[2*i]?.getD 0).toNat, (words[2*i+1]?.getD 0).toNat)

def sourceWidePair (x : Nat) : Nat × Nat :=
  (x % radix, (x >>> ActualWideRank.wireShift) % radix)

def nativeLimbs (words : List (BitVec 32)) : List Nat :=
  (registerPairs words).map fun (lo, hi) => wireJoin lo hi

def publicKey (words : List (BitVec 32)) : Nat := sourceKey 0 0 (nativeLimbs words)

-- Status is checked even though the device writes deterministic data for
-- a failed shot. The existing fence and readback contract interprets the
-- actual executed commands; this definition does not simulate a driver.
def completeWide {E : Type} (launch fence status : Except E Unit)
    (words : List (BitVec 32)) : Except E Nat := do
  launch
  GpuShotHandoff.deliver fence status (.ok (publicKey words))

open ActualWideRank in
theorem actual_dispatch_and_level (arity level row start child : Nat)
    (inside : child < (2^arity >>> (levelShift * level))) :
    launchBindings.map Prod.fst =
      ["probabilities_kernel", "leaf_kernel", "parent_kernel", "select_write_kernel"] ∧
    let count := 2^arity / tileSize^level
    let nativeStart := start + count - (2^arity >>> (levelShift * level))
    ((row + nativeStart + child) * (limbs + 1)) = (row + start + child) * (limbs + 1) ∧
      child < count :=
  ⟨congrArg (List.map Prod.fst) same_tree_and_wide_route.1,
    source_previous_level arity level row start child inside⟩

theorem public_rank_same_selected (tree : Blocks) (raw : Nat) (cbits : List Nat)
    (prior : List (BitVec 32)) (q : Nat)
    (width : 33 ≤ cbits.length ∧ cbits.length < 64)
    (outcomes : tree.binsInOrder.length = 2^cbits.length)
    (bins : ∀ w ∈ tree.binsInOrder, w < 2^277)
    (pos : 0 < tree.binsInOrder.sum) (draw : raw < 2^64)
    (destFits : ∀ c ∈ cbits, c / 32 < prior.length) :
    let choice := scanTree tree (threshold (records tree) raw)
    let writes := MidMeasurement.shotWrites [(choice, cbits)]
    let final := writes.foldl MidMeasurement.writeRegister prior
    (∀ pre weight post, tree.binsInOrder = pre ++ weight :: post →
      (choice = pre.length ↔ pre.sum * 2^64 ≤ raw * tree.binsInOrder.sum ∧
        raw * tree.binsInOrder.sum < (pre.sum + weight) * 2^64)) ∧
    sourceWideRead (sourceWidePair choice).1 (sourceWidePair choice).2 = choice ∧
    (∀ shot projected,
      collapseBin shot cbits.length projected (sourceWidePair choice).1 (sourceWidePair choice).2 =
        if projected = choice then some (shot * 2^cbits.length + choice) else none) ∧
    MidMeasurement.wordBit final q =
      ((writes.reverse.find? (fun w => w.1 == q)).map Prod.snd).getD
        (MidMeasurement.wordBit prior q) ∧
    publicKey final = MetalWire.positional32 (registerPairs final) ∧
    (∀ (E : Type) (e : E) (fence status : Except E Unit),
      completeWide (.error e) fence status final = .error e ∧
      completeWide (.ok ()) (.error e) status final = .error e ∧
      completeWide (.ok ()) (.ok ()) (.error e) final = .error e) := by
  let choice := scanTree tree (threshold (records tree) raw)
  let writes := MidMeasurement.shotWrites [(choice, cbits)]
  let final := writes.foldl MidMeasurement.writeRegister prior
  have cardinal : tree.binsInOrder.length ≤ 2^63 := by
    rw [outcomes]
    exact Nat.pow_le_pow_right (by decide) (by omega)
  obtain ⟨selectedIn, cut⟩ := actual_wide_rank tree raw cardinal bins pos draw
  have bounded : choice < 2^64 := Nat.lt_of_lt_of_le selectedIn (by omega)
  have widths : sourceWidePair choice = sourceWideWrite choice := rfl
  have roundtrip : sourceWideRead (sourceWidePair choice).1 (sourceWidePair choice).2 = choice := by
    rw [widths, ShotOutcomeWidth.wide_result_roundtrip choice bounded]
  have fit : ∀ d ∈ writes, d.1 / 32 < prior.length := by
    intro d hd
    obtain ⟨entry, hin, origin⟩ : ∃ entry ∈ cbits.zipIdx,
        (entry.1, MidMeasurement.sourceSetBit choice entry.2) = d := by
      simpa [writes, MidMeasurement.shotWrites, List.mem_map] using hd
    have member : entry.1 ∈ cbits := by
      have projected := List.mem_map_of_mem hin (f := Prod.fst)
      simpa using projected
    rw [← origin]
    exact destFits _ member
  have pairs : ∀ pair ∈ registerPairs final, pair.1 < 2^32 ∧ pair.2 < 2^32 := by
    intro pair h
    obtain ⟨i, _, rfl⟩ := List.mem_map.mp h
    exact ⟨BitVec.isLt _, BitVec.isLt _⟩
  refine ⟨cut, roundtrip, ?_,
    MidMeasurement.measured_last_bit [(choice, cbits)] prior q fit,
    MetalWire.actual_words_to_public_key _ pairs, fun _ _ _ _ => ⟨rfl, rfl, rfl⟩⟩
  intro shot projected
  rw [source_collapse_reads_selected]
  change (if projected = sourceWideRead (sourceWidePair choice).1 (sourceWidePair choice).2
    then some (shot * 2^cbits.length + sourceWideRead (sourceWidePair choice).1 (sourceWidePair choice).2)
    else none) = _
  rw [roundtrip]

-- Once the checked fence and status have passed, these are the limbs of
-- the very same register consumed above, not the selected index by itself.
theorem public_wide_histogram (registers : List (List (BitVec 32))) (codes : List Nat)
    (width : Nat) (size : registers.length ≤ 2^64-1) (oneCode : registers.length = codes.length)
    (sameWidth : ∀ row ∈ registers, (registerPairs row).length = width)
    (accepted : MidMeasurement.sourceMetalOk (codes.foldl MidMeasurement.sourceMetalStatus 0) = true) :
    let keys := registers.map nativeLimbs
    let rows := ShotHistogram.aggregate keys
    keys.foldl (fun table key => MidMeasurement.sourceMetalRow key table) [] = rows ∧
    keys.foldl (fun table key => MidMeasurement.sourceCudaRow key table) [] = rows ∧
    (rows.map (fun row => sourceKey 0 0 row.1)).Nodup ∧
    ∀ key, ShotHistogram.lookup key rows = (keys.filter (· = key)).length := by
  let keys := registers.map nativeLimbs
  have shape : ∀ key ∈ keys, key.length = width ∧ ∀ w ∈ key, w < 2^64 := by
    intro key member
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp member
    refine ⟨by simpa [nativeLimbs] using sameWidth row hr, ?_⟩
    intro w hw
    obtain ⟨⟨lo, hi⟩, hpair, rfl⟩ := List.mem_map.mp hw
    obtain ⟨_, _, pairEq⟩ := List.mem_map.mp hpair
    injection pairEq with loEq hiEq
    exact MetalWire.word_is_in_range _ _ (by rw [← loEq]; exact BitVec.isLt _)
      (by rw [← hiEq]; exact BitVec.isLt _)
  have count : keys.length ≤ 2^64-1 := by simpa [keys] using size
  have len : keys.length = codes.length := by simpa [keys] using oneCode
  have metal := MidMeasurement.source_metal_rows keys width (fun k hk => (shape k hk).1) count
  have same := MidMeasurement.source_shot_tables keys width (fun k hk => (shape k hk).1) count
  have spec := MidMeasurement.public_shot_histogram codes keys width len shape accepted
  exact ⟨metal, same.symm.trans metal, spec.2.2.1, spec.2.2.2⟩

-- The independent strict cut identifies the norm and the public register,
-- not just the wide integer decoded from the selected words.
theorem public_rank_at_cut (tree : Blocks) (raw : Nat) (cbits : List Nat)
    (prior : List (BitVec 32)) (pre : List Nat) (weight : Nat) (post : List Nat)
    (width : 33 ≤ cbits.length ∧ cbits.length < 64)
    (outcomes : tree.binsInOrder.length = 2^cbits.length)
    (bins : ∀ w ∈ tree.binsInOrder, w < 2^277)
    (pos : 0 < tree.binsInOrder.sum) (draw : raw < 2^64)
    (destFits : ∀ c ∈ cbits, c / 32 < prior.length)
    (split : tree.binsInOrder = pre ++ weight :: post)
    (cut : pre.sum * 2^64 ≤ raw * tree.binsInOrder.sum ∧
      raw * tree.binsInOrder.sum < (pre.sum + weight) * 2^64) :
    let selected := sourceWidePair (scanTree tree (threshold (records tree) raw))
    let final := (MidMeasurement.shotWrites [(pre.length, cbits)]).foldl
      MidMeasurement.writeRegister prior
    (∀ shot projected,
      collapseBin shot cbits.length projected selected.1 selected.2 =
        if projected = pre.length then some (shot * 2^cbits.length + pre.length) else none) ∧
    (∀ (E : Type) (e : E) (fence status : Except E Unit),
      completeWide (.ok ()) (.ok ()) (.ok ()) final =
        (.ok (MetalWire.positional32 (registerPairs final)) : Except E Nat) ∧
      completeWide (.error e) fence status final = .error e ∧
      completeWide (.ok ()) (.error e) status final = .error e ∧
      completeWide (.ok ()) (.ok ()) (.error e) final = .error e) := by
  have link := public_rank_same_selected tree raw cbits prior 0 width outcomes bins pos draw destFits
  have same := (link.1 pre weight post split).2 cut
  dsimp only
  rw [← same]
  refine ⟨link.2.2.1, ?_⟩
  intro E e fence status
  refine ⟨?_, link.2.2.2.2.2 E e fence status⟩
  change Except.ok (publicKey _) = _
  exact congrArg Except.ok link.2.2.2.2.1


theorem same_active_born_buffers :
    ActualWideRank.metalBornHost =
      ["state_re", "state_im", "&buffers.probabilities", "&measurement.targets",
        "state_len", "state_len", "target_count", "outcome_count"] ∧
    ActualWideRank.cudaBornHost = ActualWideRank.metalBornHost :=
  ⟨rfl, rfl⟩

-- The same absolute slot is the producer's store and the leaf/selector's
-- row base plus bin. An out-of-range absolute lane performs no write.
def writeBornBin (fma : WideProbability.Fma) (re im : Nat → BitVec 32) (w n : Nat)
    (targets : List Nat) (rows stride index : Nat) : Option (BitVec 32) :=
  let outcomes := 2^targets.length
  if index < rows * outcomes then
    some (WideProbability.foldRow fma re im ((index / outcomes) * stride)
      (WideProbability.bases ActualWideRank.reverseOutcomeBits w n targets (index % outcomes)))
  else none

-- With the captured two fused instructions, this is the reference rounded
-- result for the arbitrary ordered descriptor, not an ideal exact-real mass.
noncomputable def conditionedBin (fma : WideProbability.Fma) (re im : Nat → BitVec 32)
    (n : Nat) (targets : List Nat) (stride shot outcome : Nat) : BitVec 32 :=
  WideProbability.foldPairValues fma ((WideProbability.conditioned n targets outcome).map
    fun basis => let lane := shot * stride + basis; (re lane, im lane))

-- This is a property of the same store attempt, even with no active
-- shots: padded work is not a store of the zero f32 word.
theorem inactive_born_lane_does_not_store (fma : WideProbability.Fma)
    (re im : Nat → BitVec 32) (w n : Nat) (targets : List Nat) (rows stride i : Nat)
    (outside : rows * 2^targets.length ≤ i) :
    writeBornBin fma re im w n targets rows stride i = none := by
  simp [writeBornBin, Nat.not_lt_of_ge outside]

theorem born_store_in_exact_slot (fma : WideProbability.Fma) (re im : Nat → BitVec 32)
    (w n rows stride shot outcome : Nat) (targets : List Nat) (wide : n ≤ w)
    (targetsFit : ∀ t ∈ targets, t < n) (unique : targets.Nodup)
    (row : shot < rows) (bin : outcome < 2^targets.length) (strideFit : 2^n ≤ stride) :
    writeBornBin fma re im w n targets rows stride (shot * 2^targets.length + outcome) =
      some (conditionedBin fma re im n targets stride shot outcome) ∧
    (∀ i, rows * 2^targets.length ≤ i → writeBornBin fma re im w n targets rows stride i = none) ∧
    (let mask := WideProbability.complement n targets
    ∀ part ∈ WideProbability.walk w mask 0, part ≠ mask →
      ((BitVec.ofNat w part - BitVec.ofNat w mask) &&& BitVec.ofNat w mask).toNat =
        WideProbability.next w mask part) ∧
    ∀ basis < 2^n, basis ∈ WideProbability.bases ActualWideRank.reverseOutcomeBits w n targets outcome ↔
      outcome = WideProbability.orderedKey basis targets := by
  obtain ⟨active, recoveredShot, recoveredBin, _⟩ := WideProbability.lane_and_writer
    rows (2^targets.length) stride (2^n) shot outcome 0 row bin (Nat.two_pow_pos n) strideFit
  constructor
  · simp only [writeBornBin, active, ite_eq_left, recoveredShot, recoveredBin, conditionedBin]
    rw [WideProbability.both_planes_use_selected_origin,
      WideProbability.active_bases_eq_conditioned _ _ _ _ wide targetsFit unique]
  · refine ⟨inactive_born_lane_does_not_store _ _ _ _ _ _ _ _,
      WideProbability.source_subtraction_on_reached_parts _ _ _ wide targetsFit, ?_⟩
    · intro basis inState
      exact (WideProbability.real_probability_partition _ _ _ _ wide targetsFit unique inState).2 outcome bin

def Blocks.atStoredBins (fetch : Nat → Nat) : Blocks → Blocks
  | .bins indices => .bins (indices.map fetch)
  | .split lo hi => .split (lo.atStoredBins fetch) (hi.atStoredBins fetch)

theorem Blocks.storedInOrder (layout : Blocks) (fetch : Nat → Nat) :
    (layout.atStoredBins fetch).binsInOrder = layout.binsInOrder.map fetch := by
  induction layout with
  | bins indices => rfl
  | split lo hi low high => simp [Blocks.atStoredBins, Blocks.binsInOrder, low, high]

-- The integer value placed in the existing radix representation is exactly
-- the decoded finite bin. The failure of decoding is not made into mass 0.
def sourceBinMass (word : BitVec 32) : Option Nat :=
  let mag := word.toNat % 2^31
  let exponent := mag / 2^23
  let digits := mag % 2^23
  if mag = 0 then some 0
  else if word.toNat ≥ 2^31 ∨ exponent = 255 then none
  else if exponent = 0 then some (insertMass digits 0)
  else some (insertMass (digits + 2^23) (exponent-1))

theorem sourceBinMass_exact (word : BitVec 32) : sourceBinMass word = WideProbability.dyadic word := by
  simp only [sourceBinMass, WideProbability.dyadic, insert_mass_value, Nat.pow_zero, Nat.mul_one]
  rw [Nat.add_comm (_ % 2^23)]

def evaluatedMass (write : Nat → Option (BitVec 32)) (rowBase outcome : Nat) : Option Nat :=
  (write (rowBase + outcome)).bind sourceBinMass

-- Exactly the stored bins of this row supply the addresses in the tree.
-- No hypothesis ties two unrelated arrays or supplies the selected key.
theorem reached_leaf_has_its_rounded_mass (fma : WideProbability.Fma) (re im : Nat → BitVec 32)
    (w n rows stride shot outcome : Nat) (targets : List Nat) (wide : n ≤ w)
    (targetsFit : ∀ t ∈ targets, t < n) (unique : targets.Nodup)
    (row : shot < rows) (bin : outcome < 2^targets.length) (strideFit : 2^n ≤ stride) :
    evaluatedMass (writeBornBin fma re im w n targets rows stride) (shot * 2^targets.length) outcome =
      WideProbability.dyadic (conditionedBin fma re im n targets stride shot outcome) := by
  rw [evaluatedMass, (born_store_in_exact_slot _ _ _ _ _ _ _ _ _ _ wide targetsFit unique row bin strideFit).1]
  exact sourceBinMass_exact _

-- One admitted shot from the actual addressed pair: independent conditioned
-- mass list and strict cut determine the selected norm and full public key.
-- Layout names leaf indices only; their contents come from the writer above.
noncomputable def roundedRow (fma : WideProbability.Fma) (re im : Nat → BitVec 32)
    (n stride shot : Nat) (targets : List Nat) : List Nat :=
  (List.range (2^targets.length)).map fun q =>
    (WideProbability.dyadic (conditionedBin fma re im n targets stride shot q)).getD 0

theorem public_rank_from_born_row (fma : WideProbability.Fma) (re im : Nat → BitVec 32)
    (w n rows stride shot raw : Nat) (targets cbits : List Nat) (prior : List (BitVec 32))
    (indices : Blocks) (wide : n ≤ w) (targetsFit : ∀ t ∈ targets, t < n)
    (unique : targets.Nodup) (row : shot < rows) (strideFit : 2^n ≤ stride)
    (sameArity : cbits.length = targets.length) (width : 33 ≤ cbits.length ∧ cbits.length < 64)
    (layout : indices.binsInOrder = List.range (2^targets.length))
    (finite : ∀ q < 2^targets.length, ∃ mass,
      WideProbability.dyadic (conditionedBin fma re im n targets stride shot q) = some mass)
    (pre : List Nat) (weight : Nat) (post : List Nat)
    (split : roundedRow fma re im n stride shot targets = pre ++ weight :: post)
    (positive : 0 < (pre ++ weight :: post).sum) (draw : raw < 2^64)
    (destFits : ∀ c ∈ cbits, c / 32 < prior.length)
    (cut : pre.sum * 2^64 ≤ raw * (pre ++ weight :: post).sum ∧
      raw * (pre ++ weight :: post).sum < (pre.sum + weight) * 2^64) :
    let tree := indices.atStoredBins (fun q => (evaluatedMass
      (writeBornBin fma re im w n targets rows stride) (shot * 2^targets.length) q).getD 0)
    let chosen := sourceWidePair (scanTree tree (threshold (records tree) raw))
    let final := (MidMeasurement.shotWrites [(pre.length, cbits)]).foldl
      MidMeasurement.writeRegister prior
    collapseBin shot cbits.length pre.length chosen.1 chosen.2 =
      some (shot * 2^cbits.length + pre.length) ∧
    (∀ (E : Type) (first : E) (fence status : Except E Unit),
      completeWide (.ok ()) (.ok ()) (.ok ()) final =
        (.ok (MetalWire.positional32 (registerPairs final)) : Except E Nat) ∧
      completeWide (.error first) fence status final = .error first ∧
      completeWide (.ok ()) (.error first) status final = .error first ∧
      completeWide (.ok ()) (.ok ()) (.error first) final = .error first) := by
  dsimp only
  let tree := indices.atStoredBins (fun q => (evaluatedMass
    (writeBornBin fma re im w n targets rows stride) (shot * 2^targets.length) q).getD 0)
  have same : tree.binsInOrder = roundedRow fma re im n stride shot targets := by
    rw [Blocks.storedInOrder, layout, roundedRow]
    apply List.map_congr_left
    intro q h
    rw [reached_leaf_has_its_rounded_mass _ _ _ _ _ _ _ _ _ _ wide targetsFit unique row
      (List.mem_range.mp h) strideFit]
  have length : tree.binsInOrder.length = 2^cbits.length := by simp [same, roundedRow, sameArity]
  have sizes : ∀ mass ∈ tree.binsInOrder, mass < 2^277 := by
    rw [same, roundedRow]
    intro mass member
    obtain ⟨q, h, rfl⟩ := List.mem_map.mp member
    obtain ⟨value, decodes⟩ := finite q (List.mem_range.mp h)
    rw [decodes]
    exact WideProbability.dyadic_fits _ _ decodes
  have prep := public_rank_at_cut tree raw cbits prior pre weight post width length sizes
    (by rwa [same, split]) draw destFits (same.trans split) (by rwa [same, split])
  dsimp only at prep
  have chosen := prep.1 shot pre.length
  simp only [ite_true] at chosen
  exact ⟨chosen, prep.2⟩


def storedBornRow (fma : WideProbability.Fma) (re im : Nat → BitVec 32)
    (w n rows stride shot : Nat) (targets : List Nat) : List (Option Nat) :=
  (List.range (2^targets.length)).map
    (evaluatedMass (writeBornBin fma re im w n targets rows stride) (shot * 2^targets.length))

theorem stored_born_row_exact (fma : WideProbability.Fma) (re im : Nat → BitVec 32)
    (w n rows stride shot : Nat) (targets : List Nat) (wide : n ≤ w)
    (targetsFit : ∀ t ∈ targets, t < n) (unique : targets.Nodup)
    (row : shot < rows) (strideFit : 2^n ≤ stride) :
    storedBornRow fma re im w n rows stride shot targets =
      (List.range (2^targets.length)).map fun q =>
        WideProbability.dyadic (conditionedBin fma re im n targets stride shot q) := by
  apply List.map_congr_left
  intro q h
  exact reached_leaf_has_its_rounded_mass _ _ _ _ _ _ _ _ _ _ wide targetsFit unique row
    (List.mem_range.mp h) strideFit

-- Decode the low invalid bit of the actual leaf/parent OR, independently
-- of the overflow bit. Status 1 has priority when both bits are present.
def invalidProbabilityBit (decoded : List (Option Nat)) : Bool :=
  decoded.foldl (fun flags mass => flags || mass.isNone) false

private theorem invalid_bit_iff (decoded : List (Option Nat)) (prior : Bool) :
    decoded.foldl (fun flags mass => flags || mass.isNone) prior = true ↔
      prior = true ∨ (none : Option Nat) ∈ decoded := by
  induction decoded generalizing prior with
  | nil => simp
  | cons mass rest ih =>
    cases mass <;> cases prior <;> simp [List.foldl_cons, ih]

-- A pre-existing status wins; otherwise an invalid row is 1 and a zero
-- total is 5. This endpoint only interprets the invalid bit and zero total;
-- overflow and a failed positive-rank search retain the previous checker.
def wideBornStatus (prior : Nat) (decoded : List (Option Nat)) : Nat :=
  if prior ≠ 0 then prior
  else if invalidProbabilityBit decoded then 1
  else if (decoded.map (·.getD 0)).sum = 0 then 5
  else 0

theorem rejected_born_row (E : Type) (statusError : Nat → E) (prior : Nat)
    (decoded : List (Option Nat)) (words : List (BitVec 32))
    (launch fence : Except E Unit) :
    let finish := fun code => completeWide launch fence (.error (statusError code)) words
    (prior ≠ 0 → wideBornStatus prior decoded = prior ∧
      finish (wideBornStatus prior decoded) = (do launch; fence; .error (statusError prior))) ∧
    (prior = 0 → (none : Option Nat) ∈ decoded → wideBornStatus prior decoded = 1 ∧
      finish (wideBornStatus prior decoded) = (do launch; fence; .error (statusError 1))) ∧
    (prior = 0 → (none : Option Nat) ∉ decoded → (decoded.map (·.getD 0)).sum = 0 →
      wideBornStatus prior decoded = 5 ∧
      finish (wideBornStatus prior decoded) = (do launch; fence; .error (statusError 5))) := by
  refine ⟨fun nonzero => ?_, fun noPrior bad => ?_, fun noPrior good zero => ?_⟩
  · simp [wideBornStatus, nonzero]
    cases launch <;> cases fence <;> rfl
  · have set : invalidProbabilityBit decoded = true := by
      exact (invalid_bit_iff decoded false).mpr (Or.inr bad)
    simp [wideBornStatus, noPrior, set]
    cases launch <;> cases fence <;> rfl
  · have clear : invalidProbabilityBit decoded = false := by
      cases bit : invalidProbabilityBit decoded with
      | false => rfl
      | true => exact False.elim (good (by simpa [invalidProbabilityBit, invalid_bit_iff] using bit))
    simp [wideBornStatus, noPrior, clear, zero]
    cases launch <;> cases fence <;> rfl

-- This is the invalid-probability path on the very storage supplied by
-- the writer, regardless of what key/words the failing device left behind.
theorem invalid_born_bin_prevents_result (fma : WideProbability.Fma) (re im : Nat → BitVec 32)
    (w n rows stride shot outcome : Nat) (targets : List Nat) (wide : n ≤ w)
    (targetsFit : ∀ t ∈ targets, t < n) (unique : targets.Nodup)
    (row : shot < rows) (strideFit : 2^n ≤ stride) (bin : outcome < 2^targets.length)
    (invalid : WideProbability.dyadic (conditionedBin fma re im n targets stride shot outcome) = none)
    (E : Type) (statusError : Nat → E) (words : List (BitVec 32)) (launch fence : Except E Unit) :
    let code := wideBornStatus 0 (storedBornRow fma re im w n rows stride shot targets)
    code = 1 ∧ completeWide launch fence (.error (statusError code)) words =
      (do launch; fence; .error (statusError 1)) := by
  have member : none ∈ storedBornRow fma re im w n rows stride shot targets := by
    rw [stored_born_row_exact _ _ _ _ _ _ _ _ _ wide targetsFit unique row strideFit]
    exact List.mem_map.mpr ⟨outcome, List.mem_range.mpr bin, invalid⟩
  exact (rejected_born_row E statusError 0 _ words launch fence).2.1 rfl member

-- Keep a typed consumer of the public theorem, rather than treating its
-- name's presence or axiom listing as evidence of the claimed result.
section
variable (fma : WideProbability.Fma) (re im : Nat → BitVec 32)
    (w n rows stride shot raw : Nat) (targets cbits : List Nat) (prior : List (BitVec 32))
    (indices : Blocks) (wide : n ≤ w) (targetsFit : ∀ t ∈ targets, t < n)
    (unique : targets.Nodup) (row : shot < rows) (strideFit : 2^n ≤ stride)
    (sameArity : cbits.length = targets.length) (width : 33 ≤ cbits.length ∧ cbits.length < 64)
    (layout : indices.binsInOrder = List.range (2^targets.length))
    (finite : ∀ q < 2^targets.length, ∃ mass,
      WideProbability.dyadic (conditionedBin fma re im n targets stride shot q) = some mass)
    (pre : List Nat) (weight : Nat) (post : List Nat)
    (split : roundedRow fma re im n stride shot targets = pre ++ weight :: post)
    (positive : 0 < (pre ++ weight :: post).sum) (draw : raw < 2^64)
    (destFits : ∀ c ∈ cbits, c / 32 < prior.length)
    (cut : pre.sum * 2^64 ≤ raw * (pre ++ weight :: post).sum ∧
      raw * (pre ++ weight :: post).sum < (pre.sum + weight) * 2^64)

include wide targetsFit unique row strideFit sameArity width layout finite split positive draw destFits cut in
theorem consume_born_result (E : Type) (first : E) :
    let tree := indices.atStoredBins (fun q => (evaluatedMass
      (writeBornBin fma re im w n targets rows stride) (shot * 2^targets.length) q).getD 0)
    let choice := sourceWidePair (scanTree tree (threshold (records tree) raw))
    let final := (MidMeasurement.shotWrites [(pre.length, cbits)]).foldl MidMeasurement.writeRegister prior
    collapseBin shot cbits.length pre.length choice.1 choice.2 =
      some (shot * 2^cbits.length + pre.length) ∧
    completeWide (.ok ()) (.ok ()) (.ok ()) final =
      (.ok (MetalWire.positional32 (registerPairs final)) : Except E Nat) ∧
    completeWide (.ok ()) (.ok ()) (.error first) final = .error first ∧
    ActualWideRank.metalBornHost.take 4 = ["state_re", "state_im", "&buffers.probabilities", "&measurement.targets"] ∧
    ActualWideRank.cudaBornHost.take 4 =
      ["state_re", "state_im", "&buffers.probabilities", "&measurement.targets"] ∧
    (∀ i, rows * 2^targets.length ≤ i → writeBornBin fma re im w n targets rows stride i = none) := by
  have checked := public_rank_from_born_row fma re im w n rows stride shot raw targets cbits
    prior indices wide targetsFit unique row strideFit sameArity width layout finite _ _ _ split
    positive draw destFits cut
  have observed := checked.2 E first (.ok ()) (.ok ())
  exact ⟨checked.1, observed.1, observed.2.2.2,
    congrArg (·.take 4) same_active_born_buffers.1,
    congrArg (·.take 4) same_active_born_buffers.2,
    inactive_born_lane_does_not_store _ _ _ _ _ _ _ _⟩

end

run_cmd do
  let allowed : Array Lean.Name := #[``propext, ``Classical.choice, ``Quot.sound]
  for theoremName in [``actual_dispatch_and_level, ``public_rank_same_selected,
      ``public_wide_histogram, ``public_rank_at_cut, ``same_active_born_buffers, ``born_store_in_exact_slot,
      ``inactive_born_lane_does_not_store, ``reached_leaf_has_its_rounded_mass,
      ``public_rank_from_born_row,
      ``rejected_born_row, ``invalid_born_bin_prevents_result, ``consume_born_result] do
    let names ← Lean.collectAxioms theoremName
    let extra := names.filter (fun ax => !allowed.contains ax)
    if !extra.isEmpty then
      Lean.throwError m!"unexpected axiom in {theoremName}: {extra.toList}"
    Lean.logInfo m!"GPU wide rank and publication: {theoremName} axiom allowlist checked {names.toList}"

end WideRank
