import RankResult
import GpuShotTrajectory

/- The physical event is a restriction of the basis to a target set, not
the integer used by either instruction's wire order. -/
namespace GpuMeasurementReplay

theorem pack_eq_iff_same_bits (basis anchor : Nat) (targets : List Nat) :
    Measurement.pack basis targets = Measurement.pack anchor targets ↔
      ∀ t ∈ targets, basis.testBit t = anchor.testBit t := by
  constructor
  · intro eq t ht
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ht
    rw [← Measurement.packed_bit basis targets i hi,
      ← Measurement.packed_bit anchor targets i hi, eq]
  · induction targets with
    | nil => intro; rfl
    | cons t rest ih =>
      intro bits
      simp only [Measurement.pack]
      rw [bits t (by simp), ih (fun q h => bits q (by simp [h]))]

theorem same_physical_event (basis anchor : Nat) (first second : List Nat)
    (same : first.Perm second) :
    Measurement.pack basis first = Measurement.pack anchor first ↔
      Measurement.pack basis second = Measurement.pack anchor second := by
  rw [pack_eq_iff_same_bits, pack_eq_iff_same_bits]
  exact ⟨fun h t ht => h t ((same.mem_iff).mpr ht),
    fun h t ht => h t ((same.mem_iff).mp ht)⟩

private theorem wide_key_eq_pack (basis : Nat) (targets : List Nat) :
    WideProbability.orderedKey basis targets = Measurement.pack basis targets := by
  induction targets with
  | nil => rfl
  | cons t rest ih =>
    simp only [WideProbability.orderedKey, Measurement.pack, ih]
    cases basis.testBit t <;> rfl

-- Each collapse store consumes the same selected norm primitive. It
-- writes both active planes in place, and explicitly zeroes dead lanes;
-- the true ordering/visibility and primitive operations are external.
abbrev Plane := Nat → BitVec 32

def collapsePlane (scale : BitVec 32 → BitVec 32) (plane : Plane)
    (targets : List Nat) (selected base stateLen : Nat) : Plane :=
  fun address =>
    if base ≤ address ∧ address < base + stateLen then
      if MidMeasurement.sourceDead
          (MidMeasurement.foldPack (MidMeasurement.sourceCollapseBit (address-base)) targets 0 0)
          selected then 0 else scale (plane address)
    else plane address

theorem collapsed_slot_is_reindexed (scale : BitVec 32 → BitVec 32) (plane : Plane)
    (first second : List Nat) (anchor base stateLen basis : Nat)
    (same : first.Perm second) (active : basis < stateLen) :
    collapsePlane scale plane first (Measurement.pack anchor first) base stateLen (base+basis) =
      if Measurement.pack basis second = Measurement.pack anchor second
      then scale (plane (base+basis)) else 0 := by
  unfold collapsePlane
  have within : base ≤ base+basis ∧ base+basis < base+stateLen := by omega
  rw [ite_eq_left within, show base+basis-base = basis by omega]
  rw [(MidMeasurement.source_both_ordered_projections basis first).2]
  simp only [MidMeasurement.sourceDead, decide_eq_true_eq]
  have reindex := same_physical_event basis anchor first second same
  by_cases on : Measurement.pack basis first = Measurement.pack anchor first
  · simp [on, reindex.mp on]
  · have off := mt reindex.mpr on
    simp [on, off]

-- The second producer reads the address of each physical lane in this
-- very fold, not an arbitrary post-collapse bin list.
theorem off_fiber_after_stored_collapse
    (fma : WideProbability.Fma) (zero : fma 0 0 0 = 0)
    (scale : BitVec 32 → BitVec 32) (re im : Plane)
    (first second : List Nat) (anchor n stride shot outcome : Nat)
    (same : first.Perm second) (valid : outcome < 2^second.length)
    (outside : outcome ≠ Measurement.pack anchor second) :
    let post := fun plane =>
      collapsePlane scale plane first (Measurement.pack anchor first) (shot*stride) (2^n)
    WideRank.conditionedBin fma (post re) (post im) n second stride shot outcome = 0 := by
  dsimp only [WideRank.conditionedBin]
  unfold WideProbability.foldPairValues
  rw [List.foldl_map]
  generalize orderEq : WideProbability.conditioned n second outcome = order
  have atBasis : ∀ b ∈ order, b < 2^n ∧ Measurement.pack b second = outcome := by
    intro b member
    rw [← orderEq, WideProbability.conditioned] at member
    simp only [List.mem_filter, List.mem_range, decide_eq_true_eq] at member
    exact ⟨member.1, (wide_key_eq_pack _ _).symm ▸
      (WideProbability.fiber_key _ _ _ valid).mp member.2⟩
  have allZero : ∀ b ∈ order, ∀ plane,
      collapsePlane scale plane first (Measurement.pack anchor first) (shot*stride) (2^n)
        (shot*stride+b) = 0 := by
    intro b member plane
    obtain ⟨active, key⟩ := atBasis b member
    rw [collapsed_slot_is_reindexed _ _ _ _ _ _ _ _ same active, key]
    simp [outside]
  clear atBasis orderEq
  induction order with
  | nil => rfl
  | cons b bs ih =>
    have rest := ih (fun q h => allZero q (List.mem_cons_of_mem _ h))
    rw [List.foldl_cons, allZero b (by simp) re, allZero b (by simp) im]
    simp only [zero]
    exact rest

private theorem range_map_one {n pos weight : Nat} (fits : pos < n) (f : Nat → Nat)
    (inside : f pos = weight) (outside : ∀ i < n, i ≠ pos → f i = 0) :
    (List.range n).map f = List.replicate pos 0 ++ weight :: List.replicate (n-pos-1) 0 := by
  apply List.ext_getElem
  · simp
    omega
  · intro i a b
    rw [List.getElem_map, List.getElem_range]
    have hi : i < n := by simpa using a
    by_cases before : i < pos
    · rw [List.getElem_append_left (by simpa using before), List.getElem_replicate]
      exact outside i hi (by omega)
    · rw [List.getElem_append_right (by simpa using Nat.le_of_not_gt before)]
      by_cases atPos : i = pos
      · subst i
        simpa using inside
      · have delta : i - (List.replicate pos (0 : Nat)).length = (i-pos-1)+1 := by
          simp only [List.length_replicate]
          omega
        simp only [delta, List.getElem_cons_succ, List.getElem_replicate]
        exact outside i hi atPos

-- The source guard precedes this accepted descriptor projection. It
-- does not prove validation or allocation succeeds.
theorem builder_keeps_measurement_order
    (preceding : List (List Nat × List Nat)) (first second dst₁ dst₂ : List Nat) :
    ActualWideRank.sourceAppendMeasurement
      (ActualWideRank.sourceAppendMeasurement preceding first dst₁) second dst₂ =
      preceding ++ [(first, dst₁), (second, dst₂)] := by
  simp [ActualWideRank.sourceAppendMeasurement, ActualWideRank.sourceMeasurementDescriptor,
    List.append_assoc]

private def observeRegister (prior : List (BitVec 32)) (first : Nat)
    (firstDest secondDest : List Nat) (second : Nat) : List (BitVec 32) :=
  (MidMeasurement.shotWrites [(first, firstDest), (second, secondDest)]).foldl
    MidMeasurement.writeRegister prior

def replayRegisters (anchor : Nat) (first second dst₁ dst₂ : List Nat)
    (prior : List (BitVec 32)) : List (BitVec 32) :=
  let stored := ActualWideRank.sourceAppendMeasurement
    (ActualWideRank.sourceAppendMeasurement [] first dst₁) second dst₂
  let a := stored[0]?.getD ([], [])
  let b := stored[1]?.getD ([], [])
  observeRegister prior (Measurement.pack anchor a.1) a.2 b.2 (Measurement.pack anchor b.1)

-- The raw 64-bit draw produces a strict cut at the one live bin. The
-- premise concerns a rounded weight computed from these stores (not a
-- supplied rank, final row, key, or successful replay).
open WideRank in
theorem wide_replay_selects_from_live_planes
    (fma : WideProbability.Fma) (zero : fma 0 0 0 = 0)
    (scale : BitVec 32 → BitVec 32) (re im : Plane)
    (first second cbits : List Nat) (anchor w n rows stride shot raw weight : Nat)
    (prior : List (BitVec 32)) (indices : Blocks)
    (same : first.Perm second) (wide : n ≤ w) (valid : ∀ t ∈ second, t < n)
    (unique : second.Nodup) (row : shot < rows) (strideFit : 2^n ≤ stride)
    (arity : cbits.length = second.length) (width : 33 ≤ cbits.length ∧ cbits.length < 64)
    (layout : indices.binsInOrder = List.range (2^second.length))
    (draw : raw < 2^64) (destFits : ∀ c ∈ cbits, c / 32 < prior.length)
    (positive : 0 < weight)
    (survivor :
      let post := fun plane =>
        collapsePlane scale plane first (Measurement.pack anchor first) (shot*stride) (2^n)
      WideProbability.dyadic (conditionedBin fma (post re) (post im) n second stride shot
        (Measurement.pack anchor second)) = some weight) :
    let post := fun plane => collapsePlane scale plane first
      (Measurement.pack anchor first) (shot*stride) (2^n)
    let choice := Measurement.pack anchor second
    let tree := indices.atStoredBins (fun q => (evaluatedMass
      (writeBornBin fma (post re) (post im) w n second rows stride) (shot * 2^second.length) q).getD 0)
    let selected := sourceWidePair (scanTree tree (threshold (records tree) raw))
    ShotOutcomeWidth.sourceWideRead selected.1 selected.2 = choice ∧
    collapseBin shot cbits.length choice selected.1 selected.2 =
      some (shot * 2^cbits.length + choice) ∧
    ∀ firstDest,
      observeRegister prior (Measurement.pack anchor first) firstDest cbits
          (ShotOutcomeWidth.sourceWideRead selected.1 selected.2) =
        replayRegisters anchor first second firstDest cbits prior := by
  dsimp only at survivor ⊢
  let post := fun plane => collapsePlane scale plane first
    (Measurement.pack anchor first) (shot*stride) (2^n)
  let choice := Measurement.pack anchor second
  change WideProbability.dyadic (conditionedBin fma (post re) (post im) n second stride shot choice) = some weight at survivor
  have inRange : choice < 2^second.length := MidMeasurement.pack_fits _ _
  have noWeight (q : Nat) (hq : q < 2^second.length) (other : q ≠ choice) :
      WideProbability.dyadic (conditionedBin fma (post re) (post im) n second stride shot q) = some 0 := by
    rw [off_fiber_after_stored_collapse fma zero scale re im first second anchor n stride shot q
      same hq other]
    rfl
  have finite (q : Nat) (hq : q < 2^second.length) :
      ∃ mass, WideProbability.dyadic (conditionedBin fma (post re) (post im) n second stride shot q) = some mass := by
    by_cases h : q = choice
    · exact ⟨weight, h ▸ survivor⟩
    · exact ⟨0, noWeight q hq h⟩
  let pre := List.replicate choice 0
  let tail := List.replicate (2^second.length-choice-1) 0
  have split : roundedRow fma (post re) (post im) n stride shot second = pre ++ weight :: tail := by
    apply range_map_one inRange
    · rw [survivor]; rfl
    · intro q hq other
      simp [noWeight q hq other]
  have sum : (pre ++ weight :: tail).sum = weight := by
    simp [pre, tail, List.sum_replicate_nat]
  have preSum : pre.sum = 0 := by simp [pre, List.sum_replicate_nat]
  have cut : pre.sum * 2^64 ≤ raw * (pre ++ weight :: tail).sum ∧
      raw * (pre ++ weight :: tail).sum < (pre.sum + weight) * 2^64 := by
    rw [preSum, sum, Nat.zero_mul, Nat.zero_add, Nat.mul_comm weight]
    exact ⟨Nat.zero_le _, Nat.mul_lt_mul_of_pos_right draw positive⟩
  have h := public_rank_from_born_row fma (post re) (post im) w n rows stride shot raw
    second cbits prior indices wide valid unique row strideFit arity width layout finite
    pre weight tail split (sum.symm ▸ positive) draw destFits cut
  have sameNorm := h.1
  simp only [pre, List.length_replicate] at sameNorm
  let tree := indices.atStoredBins (fun q => (evaluatedMass
    (writeBornBin fma (post re) (post im) w n second rows stride) (shot * 2^second.length) q).getD 0)
  let selected := sourceWidePair (scanTree tree (threshold (records tree) raw))
  have decoded : ShotOutcomeWidth.sourceWideRead selected.1 selected.2 = choice := by
    change collapseBin shot cbits.length choice selected.1 selected.2 =
      some (shot * 2^cbits.length + choice) at sameNorm
    rw [source_collapse_reads_selected] at sameNorm
    split at sameNorm
    next equal => exact equal.symm
    next => contradiction
  refine ⟨decoded, sameNorm, fun firstDest => ?_⟩
  change observeRegister prior (Measurement.pack anchor first) firstDest cbits
    (ShotOutcomeWidth.sourceWideRead selected.1 selected.2) = _
  rw [decoded]
  rfl

def narrowComponents (magnitude : BitVec 32 → Nat) (re im : Plane)
    (targets : List Nat) (n stride shot outcome : Nat) : List (Nat × Nat) :=
  ((List.range (2^n)).filter
    (fun b => MidMeasurement.foldPack (MidMeasurement.sourcePartition b) targets 0 0 == outcome)).map
      fun b => (magnitude (re (shot*stride+b)), magnitude (im (shot*stride+b)))

private theorem narrow_off_fiber (round : Nat → Nat) (law : MidFloat.MassRound round)
    (mag : BitVec 32 → Nat) (zero : mag 0 = 0)
    (scale : BitVec 32 → BitVec 32) (re im : Plane)
    (first second : List Nat) (anchor n stride shot outcome : Nat)
    (same : first.Perm second) (outside : outcome ≠ Measurement.pack anchor second) :
    let post := fun plane => collapsePlane scale plane first
      (Measurement.pack anchor first) (shot*stride) (2^n)
    MidFloat.mass round (MidFloat.squares (narrowComponents mag (post re) (post im)
      second n stride shot outcome)) = 0 := by
  dsimp only
  rw [MidFloat.mass_eq_serial_fma]
  unfold narrowComponents
  rw [List.foldl_map]
  generalize eq : (List.range (2^n)).filter
    (fun b => MidMeasurement.foldPack (MidMeasurement.sourcePartition b) second 0 0 == outcome) = order
  have zeroLane (b : Nat) (member : b ∈ order) (p : Plane) :
      mag (collapsePlane scale p first (Measurement.pack anchor first) (shot*stride) (2^n)
        (shot*stride+b)) = 0 := by
    rw [← eq] at member
    obtain ⟨bound, key⟩ := List.mem_filter.mp member
    have event : Measurement.pack b second = outcome := by
      rw [(MidMeasurement.source_both_ordered_projections b second).1] at key
      exact beq_iff_eq.mp key
    rw [collapsed_slot_is_reindexed _ _ _ _ _ _ _ _ same (List.mem_range.mp bound), event]
    rw [ite_eq_right outside]
    exact zero
  clear eq
  induction order with
  | nil => rfl
  | cons b bs ih =>
    have tail := ih (fun q mem => zeroLane q (List.mem_cons_of_mem _ mem))
    simp only [List.foldl_cons, zeroLane b (by simp) re, zeroLane b (by simp) im, Nat.zero_mul,
      Nat.add_zero, law.tinyZero 0 (by decide)]
    exact tail

-- The arithmetic hypotheses apply to the concrete components from the two
-- reached row addresses before/after the same collapse. They do not
-- pre-supply the replay bin list, integer outcome, or success discriminator.
theorem narrow_replay_selects_from_live_planes
    (round : Nat → Nat) (law : MidFloat.MassRound round)
    (mag : BitVec 32 → Nat) (zero : mag 0 = 0)
    (scale : BitVec 32 → BitVec 32) (re im : Plane) (first second : List Nat)
    (anchor n stride shot x z root inv e m exactProduct rawThreshold threshold : Nat)
    (same : first.Perm second) (width : second.length ≤ 32)
    :
    let old := narrowComponents mag re im first n stride shot (Measurement.pack anchor first)
    let post := fun plane => collapsePlane scale plane first (Measurement.pack anchor first) (shot*stride) (2^n)
    let kept := narrowComponents mag (post re) (post im) second n stride shot (Measurement.pack anchor second)
    let mass := fun values => MidFloat.mass round (MidFloat.squares values)
    (largest : x ∈ MidFloat.squares old ∧ ∀ w ∈ MidFloat.squares old, w ≤ x) →
    (oldMass : 0 < mass old ∧ mass old < 2^426) →
    (scaledLargest : z ∈ MidFloat.squares kept ∧ ∀ w ∈ MidFloat.squares kept, w ≤ z) →
    (sqrtBounds : 7 * mass old ≤ 8 * root ∧ 8 * root ≤ 9 * mass old) →
    (recipBounds : 7 * 2^298 * 2^298 ≤ 8 * inv * root ∧ 8 * inv * root ≤ 9 * 2^298 * 2^298) →
    (productBounds : 7 * x * inv ≤ 8 * 2^298 * z ∧ 8 * 2^298 * z ≤ 9 * x * inv) →
    (encoding : mass kept = MidFloat.normal e m ∧ 172 ≤ e ∧ 2^23 ≤ m ∧ m < 2^24) →
    (cap : 2^24 * exactProduct ≤ (2^24 - 1) * mass kept) →
    (nearest : MidFloat.distance exactProduct rawThreshold ≤
      MidFloat.distance exactProduct (MidFloat.normal e m - MidFloat.lowerSpacing e m)) →
    (onlyFlush : threshold ≤ rawThreshold) →
    let choice := Measurement.pack anchor second
    let bins := (List.range (2^second.length)).map fun q =>
      mass (narrowComponents mag (post re) (post im) second n stride shot q)
    MidFloat.scan round threshold 0 0 bins = some choice ∧
      2^270 ≤ mass kept ∧ mass kept ≤ 2^325 ∧ MidMeasurement.sourceSelected choice = choice ∧
      ∀ prior firstDest secondDest,
        (MidFloat.scan round threshold 0 0 bins).map
            (fun selected => observeRegister prior (Measurement.pack anchor first)
              firstDest secondDest (MidMeasurement.sourceSelected selected)) =
          some (replayRegisters anchor first second firstDest secondDest prior) := by
  dsimp only
  intro largest oldMass scaledLargest sqrtBounds recipBounds productBounds encoding cap nearest onlyFlush
  let choice := Measurement.pack anchor second
  let after := 2^second.length-choice-1
  have inRange : choice < 2^second.length := MidMeasurement.pack_fits _ _
  have bins := range_map_one inRange
    (fun q => MidFloat.mass round (MidFloat.squares (narrowComponents mag
      (collapsePlane scale re first (Measurement.pack anchor first) (shot*stride) (2^n))
      (collapsePlane scale im first (Measurement.pack anchor first) (shot*stride) (2^n))
      second n stride shot q))) rfl
    (fun q _ h => narrow_off_fiber round law mag zero scale re im first second anchor n stride shot q same h)
  rw [bins]
  have check := MidFloat.replay_after_valid_collapse round law _ _ x z root inv choice after e m
    exactProduct rawThreshold threshold largest oldMass scaledLargest sqrtBounds recipBounds
    productBounds encoding cap nearest onlyFlush
  have stored := MidMeasurement.source_result_word _ _ inRange (Nat.pow_le_pow_right (by decide) width)
  refine ⟨check.2.2.2, check.2.1, check.2.2.1, stored, fun prior firstDest secondDest => ?_⟩
  rw [check.2.2.2]
  simp only [Option.map_some, stored]
  rfl

-- Pair destinations with physical qubits, not with the previous
-- descriptor's numeric outcome. Last-write behavior is independent of the
-- descriptor orders and can clear an earlier high destination.
def physicalWrites (anchor : Nat) (targets cbits : List Nat) : List (Nat × Bool) :=
  (cbits.zip targets).map fun (c, t) => (c, anchor.testBit t)

theorem writes_from_this_descriptor (anchor : Nat) (targets cbits : List Nat)
    (arity : cbits.length = targets.length) :
    MidMeasurement.shotWrites [(Measurement.pack anchor targets, cbits)] =
      physicalWrites anchor targets cbits := by
  simp only [MidMeasurement.shotWrites, List.flatMap_cons, List.flatMap_nil, List.append_nil,
    physicalWrites]
  apply List.ext_getElem
  · simp [List.length_zip, arity]
  · intro i x y
    rw [List.getElem_map, List.getElem_map, List.getElem_zipIdx, List.getElem_zip]
    dsimp only
    rw [Nat.zero_add, MidMeasurement.source_bit_matches_selection, Measurement.packed_bit]

private theorem replay_writes (anchor : Nat) (first second dst₁ dst₂ : List Nat)
    (arity₁ : dst₁.length = first.length) (arity₂ : dst₂.length = second.length) :
    MidMeasurement.shotWrites [(Measurement.pack anchor first, dst₁),
      (Measurement.pack anchor second, dst₂)] =
      physicalWrites anchor first dst₁ ++ physicalWrites anchor second dst₂ := by
  change _ ++ MidMeasurement.shotWrites [(Measurement.pack anchor second, dst₂)] = _
  rw [← writes_from_this_descriptor anchor first dst₁ arity₁,
    writes_from_this_descriptor anchor second dst₂ arity₂]
  simp [MidMeasurement.shotWrites]

private theorem returned_register_folds_original (anchor : Nat) (first second dst₁ dst₂ : List Nat)
    (prior : List (BitVec 32))
    (arity₁ : dst₁.length = first.length) (arity₂ : dst₂.length = second.length) :
    replayRegisters anchor first second dst₁ dst₂ prior =
      (physicalWrites anchor first dst₁ ++ physicalWrites anchor second dst₂).foldl
        MidMeasurement.writeRegister prior := by
  unfold replayRegisters
  rw [builder_keeps_measurement_order]
  change (MidMeasurement.shotWrites [(Measurement.pack anchor first, dst₁),
    (Measurement.pack anchor second, dst₂)]).foldl MidMeasurement.writeRegister prior = _
  rw [replay_writes anchor first second dst₁ dst₂ arity₁ arity₂]

theorem replay_last_write (anchor q : Nat) (first second dst₁ dst₂ : List Nat)
    (prior : List (BitVec 32))
    (arity₁ : dst₁.length = first.length) (arity₂ : dst₂.length = second.length)
    (fits : ∀ write ∈ physicalWrites anchor first dst₁ ++ physicalWrites anchor second dst₂,
      write.1 / 32 < prior.length) :
    let observed := MidMeasurement.wordBit (replayRegisters anchor first second dst₁ dst₂ prior)
    let spec := physicalWrites anchor first dst₁ ++ physicalWrites anchor second dst₂
    observed q = ((spec.reverse.find? (fun w => w.1 == q)).map Prod.snd).getD
      (MidMeasurement.wordBit prior q) := by
  dsimp only
  rw [returned_register_folds_original anchor first second dst₁ dst₂ prior arity₁ arity₂]
  have w := replay_writes anchor first second dst₁ dst₂ arity₁ arity₂
  exact w ▸ MidMeasurement.measured_last_bit _ prior q (fun item h => fits item (w ▸ h))

-- No intermediate state-changing operation can pick a new backing.
-- This is the source-bound owner model from the actual Metal/CUDA callers.
open GpuShotTrajectory in
theorem live_collapse_pair
    (backend : Backend) (s : Shot Plane (List (BitVec 32)))
    (scale : BitVec 32 → BitVec 32) (first dst : List Nat)
    (anchor n stride shot : Nat) (owners : s.reOwner = s.imOwner) :
    let post := fun plane => collapsePlane scale plane first
      (Measurement.pack anchor first) (shot*stride) (2^n)
    let words := (MidMeasurement.shotWrites [(Measurement.pack anchor first, dst)]).foldl
      MidMeasurement.writeRegister s.classical
    let next := commit s (nativeRoute backend .collapse)
      ((post s.read.1.1, post s.read.1.2), words)
    next.read = ((post s.read.1.1, post s.read.1.2), words) ∧
      next.reOwner = next.imOwner ∧
      ActualGpuShotTrajectory.metalProbability = ["re", "im", "bins", "targets"] ∧
      ActualGpuShotTrajectory.cudaProbability = ActualGpuShotTrajectory.metalProbability ∧
      ActualGpuShotTrajectory.wideProbability = ActualGpuShotTrajectory.metalProbability := by
  dsimp only
  exact ⟨(commit_feeds_next_measurement backend .collapse s _ owners).1,
    (commit_feeds_next_measurement backend .collapse s _ owners).2,
    both_measurement_widths_observe_the_active_pair.1,
    both_measurement_widths_observe_the_active_pair.2.1, both_measurement_widths_observe_the_active_pair.2.2.1⟩

-- The physical readback is a separate effect. Never return a part of a
-- replay batch on a failed launch, fence, or status. The collapse has no
-- independent status output; it cannot invent an early failure.
def replayPublish {E : Type} (launch fence status : Except E Unit)
    (registers : List (List (BitVec 32))) :
    Except E (List (List Nat × Nat)) := do
  launch
  GpuShotHandoff.deliver fence status (.ok (ShotHistogram.aggregate (registers.map WideRank.nativeLimbs)))

theorem replay_batch_observed {E : Type} (failure : E)
    (fence status : Except E Unit) (shots : List (Nat × List (BitVec 32))) (codes : List Nat)
    (first second dst₁ dst₂ : List Nat) (arity₁ : dst₁.length = first.length)
    (arity₂ : dst₂.length = second.length) (width : Nat)
    (size : shots.length ≤ 2^64-1) (oneCode : shots.length = codes.length)
    (sameWidth : ∀ (shot : Nat × List (BitVec 32)), shot ∈ shots →
      (WideRank.registerPairs shot.2).length = width)
    (accepted : MidMeasurement.sourceMetalOk (codes.foldl MidMeasurement.sourceMetalStatus 0) = true) :
    let registers := shots.map fun (anchor, prior) => replayRegisters anchor first second dst₁ dst₂ prior
    let reference := shots.map fun (anchor, prior) =>
      (physicalWrites anchor first dst₁ ++ physicalWrites anchor second dst₂).foldl
        MidMeasurement.writeRegister prior
    let keys := reference.map WideRank.nativeLimbs
    let rows := ShotHistogram.aggregate keys
    registers = reference ∧
    keys.foldl (fun table key => MidMeasurement.sourceMetalRow key table) [] = rows ∧
    keys.foldl (fun table key => MidMeasurement.sourceCudaRow key table) [] = rows ∧
    (rows.map (fun row => sourceKey 0 0 row.1)).Nodup ∧
    (∀ key, ShotHistogram.lookup key rows = (keys.filter (· = key)).length) ∧
    replayPublish (.ok ()) (.ok ()) (.ok ()) registers = (.ok rows : Except E _) ∧
    replayPublish (.error failure) fence status registers = .error failure ∧
    replayPublish (.ok ()) (.error failure) status registers = .error failure ∧
    replayPublish (.ok ()) (.ok ()) (.error failure) registers = .error failure := by
  dsimp only
  have same : shots.map (fun (a, p) => replayRegisters a first second dst₁ dst₂ p) =
      shots.map (fun (a, p) => (physicalWrites a first dst₁ ++ physicalWrites a second dst₂)
        |>.foldl MidMeasurement.writeRegister p) := by
    apply List.map_congr_left
    rintro ⟨a, p⟩ _
    exact returned_register_folds_original a first second dst₁ dst₂ p arity₁ arity₂
  rw [same]
  have words (writes : List (Nat × Bool)) (prior : List (BitVec 32)) :
      (writes.foldl MidMeasurement.writeRegister prior).length = prior.length := by
    induction writes generalizing prior with
    | nil => rfl
    | cons w ws ih => simp [List.foldl_cons, ih, MidMeasurement.writeRegister]
  have sameWidth' : ∀ row ∈ shots.map (fun (anchor, prior) =>
      (physicalWrites anchor first dst₁ ++ physicalWrites anchor second dst₂).foldl
        MidMeasurement.writeRegister prior), (WideRank.registerPairs row).length = width := by
    intro row mem
    obtain ⟨⟨a, p⟩, member, rfl⟩ := List.mem_map.mp mem
    simpa [WideRank.registerPairs, words] using sameWidth (a, p) member
  have counted := WideRank.public_wide_histogram _ codes width (by simpa using size)
    (by simpa using oneCode) sameWidth' accepted
  exact ⟨rfl, counted.1, counted.2.1, counted.2.2.1, counted.2.2.2, rfl, rfl, rfl, rfl⟩

-- Metadata-only controls: the result words differ when descriptor slots
-- differ, even though the sampled physical assignment does not change.
example :
    Measurement.pack 1 [0, 2] = 1 ∧ Measurement.pack 1 [2, 0] = 2 ∧
      Measurement.pack 1 (List.range 33) = 1 ∧
      Measurement.pack 1 (List.range 33).reverse = 2^32 ∧
      MidMeasurement.wordBit (replayRegisters 1 [0, 2] [2, 0] [65, 1] [65, 1] [0, 0, 0]) 65 = false ∧
      MidMeasurement.wordBit (replayRegisters 1 [0, 2] [2, 0] [65, 1] [65, 1] [0, 0, 0]) 1 = true := by
  decide

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in [``same_physical_event, ``collapsed_slot_is_reindexed, ``off_fiber_after_stored_collapse,
      ``wide_replay_selects_from_live_planes, ``narrow_replay_selects_from_live_planes,
      ``builder_keeps_measurement_order, ``replay_last_write, ``live_collapse_pair, ``replay_batch_observed] do
    let extra := (← Lean.collectAxioms name).filter (fun axiomName => !allowed.contains axiomName)
    unless extra.isEmpty do
      Lean.throwError m!"unexpected axiom in {name}: {extra.toList}"
  Lean.logInfo "actual repeat-measurement endpoints: foundation axiom allowlist checked"

end GpuMeasurementReplay
