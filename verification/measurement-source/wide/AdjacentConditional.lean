import MixedReplay

namespace GpuAdjacentConditional

open GpuMeasurementReplay

-- Descriptor order matters; shared physical qubits can occupy different slots.
def agreeOnShared (first second : List Nat) (picked bin : Nat) : Prop :=
  ∀ i (hi : i < first.length) j (hj : j < second.length),
    first[i] = second[j] → picked.testBit i = bin.testBit j

theorem agrees_of_basis (first second : List Nat) (basis picked bin : Nat)
    (a : Measurement.pack basis first = picked)
    (b : Measurement.pack basis second = bin) : agreeOnShared first second picked bin := by
  intro i hi j hj shared
  rw [← a, ← b, Measurement.packed_bit _ _ _ hi, Measurement.packed_bit _ _ _ hj, shared]

def secondFiber (n : Nat) (targets : List Nat) (bin : Nat) : List Nat :=
  (List.range (2^n)).filter fun basis => Measurement.pack basis targets == bin

-- Keep the actual B basis order, including zeroed lanes. No reassociation of
-- rounded sums or equality with ideal conditional Born weights is assumed.
def conditionalComponents {A : Type} (read : BitVec 32 → A)
    (scale : BitVec 32 → BitVec 32) (re im : Plane)
    (first second : List Nat) (n stride shot picked bin : Nat) : List (A × A) :=
  (secondFiber n second bin).map fun basis =>
    if Measurement.pack basis first = picked then
      (read (scale (re (shot*stride+basis))), read (scale (im (shot*stride+basis))))
    else (read 0, read 0)

private theorem storedLane (scale : BitVec 32 → BitVec 32) (plane : Plane)
    (first : List Nat) (picked base stateLen basis : Nat) (active : basis < stateLen) :
    collapsePlane scale plane first picked base stateLen (base+basis) =
      if Measurement.pack basis first = picked then scale (plane (base+basis)) else 0 := by
  unfold collapsePlane
  have within : base ≤ base+basis ∧ base+basis < base+stateLen := by omega
  rw [ite_eq_left within, show base+basis-base = basis by omega,
    (MidMeasurement.source_both_ordered_projections basis first).2]
  by_cases kept : Measurement.pack basis first = picked <;>
    simp [MidMeasurement.sourceDead, kept]

private theorem readCollapsedOnFiber {A : Type} (read : BitVec 32 → A)
    (scale : BitVec 32 → BitVec 32) (re im : Plane)
    (first second : List Nat) (n stride shot picked bin : Nat) :
    let post := fun plane => collapsePlane scale plane first picked (shot*stride) (2^n)
    ((secondFiber n second bin).map fun basis =>
      (read (post re (shot*stride+basis)), read (post im (shot*stride+basis)))) =
      conditionalComponents read scale re im first second n stride shot picked bin := by
  dsimp only [conditionalComponents]
  apply List.map_congr_left
  intro basis member
  have active : basis < 2^n := by
    simpa [secondFiber] using (List.mem_filter.mp member).1
  rw [storedLane _ _ _ _ _ _ _ active, storedLane _ _ _ _ _ _ _ active]
  by_cases kept : Measurement.pack basis first = picked <;> simp [kept]

theorem narrowSecondComponents (read : BitVec 32 → Nat) (scale : BitVec 32 → BitVec 32)
    (re im : Plane) (first second : List Nat) (n stride shot picked bin : Nat) :
    let post := fun plane => collapsePlane scale plane first picked (shot*stride) (2^n)
    narrowComponents read (post re) (post im) second n stride shot bin =
      conditionalComponents read scale re im first second n stride shot picked bin := by
  have fiber :
      ((List.range (2^n)).filter fun b =>
        MidMeasurement.foldPack (MidMeasurement.sourcePartition b) second 0 0 == bin) =
      secondFiber n second bin := by
    unfold secondFiber
    apply List.filter_congr
    intro basis _
    rw [(MidMeasurement.source_both_ordered_projections basis second).1]
  unfold narrowComponents
  rw [fiber]
  exact readCollapsedOnFiber read scale re im first second n stride shot picked bin

private theorem wideOrderedKey (basis : Nat) (targets : List Nat) :
    WideProbability.orderedKey basis targets = Measurement.pack basis targets := by
  induction targets with
  | nil => rfl
  | cons t rest ih =>
    simp only [WideProbability.orderedKey, Measurement.pack, ih]
    cases basis.testBit t <;> rfl

theorem wideSecondBin (fma : WideProbability.Fma) (scale : BitVec 32 → BitVec 32)
    (re im : Plane) (first second : List Nat) (n stride shot picked bin : Nat)
    (valid : bin < 2^second.length) :
    let post := fun plane => collapsePlane scale plane first picked (shot*stride) (2^n)
    WideRank.conditionedBin fma (post re) (post im) n second stride shot bin =
      WideProbability.foldPairValues fma
        (conditionalComponents id scale re im first second n stride shot picked bin) := by
  have fiber : WideProbability.conditioned n second bin = secondFiber n second bin := by
    unfold WideProbability.conditioned secondFiber
    apply List.filter_congr
    intro basis _
    rw [WideProbability.fiber_key _ _ _ valid, wideOrderedKey]
    by_cases same : Measurement.pack basis second = bin <;> simp [same]
  unfold WideRank.conditionedBin
  rw [fiber]
  exact congrArg (WideProbability.foldPairValues fma)
    (readCollapsedOnFiber id scale re im first second n stride shot picked bin)

-- A conflicting shared bit makes every input zero, even if A and B are not
-- permutations. Compatible bins need not be positive or unique.
theorem incompatibleComponentsZero {A : Type} (read : BitVec 32 → A)
    (scale : BitVec 32 → BitVec 32) (re im : Plane)
    (first second : List Nat) (n stride shot picked bin : Nat)
    (incompatible : ¬ agreeOnShared first second picked bin) :
    ∀ cell ∈ conditionalComponents read scale re im first second n stride shot picked bin,
      cell = (read 0, read 0) := by
  intro cell member
  obtain ⟨basis, atBin, rfl⟩ := List.mem_map.mp member
  have b : Measurement.pack basis second = bin := by
    simpa [secondFiber] using (List.mem_filter.mp atBin).2
  have excluded : Measurement.pack basis first ≠ picked :=
    fun a => incompatible (agrees_of_basis first second basis picked bin a b)
  simp [excluded]


open GpuShotTrajectory GpuMixedReplay

-- Draw thresholds/ranks are supplied by the reached shot. Do not replace
-- rounded narrow arithmetic or wide dyadic mass with ideal real weights.
structure Cut where
  round : Nat → Nat
  magnitude : BitVec 32 → Nat
  narrowThreshold : Nat → Nat
  fma : WideProbability.Fma
  wideDraw : BitVec 64

structure Layout where
  addressBits : Nat
  n : Nat
  shots : Nat
  stride : Nat
  shot : Nat

def Layout.Admitted (layout : Layout) (targets : List Nat) : Prop :=
  layout.n ≤ layout.addressBits ∧ layout.shot < layout.shots ∧
    2^layout.n ≤ layout.stride ∧ (∀ t ∈ targets, t < layout.n) ∧ targets.Nodup

def reachedBin (cut : Cut) (re im : Plane) (l : Layout)
    (targets : List Nat) (bin : Nat) : Option Nat :=
  if targets.length ≤ 32 then
    some (MidFloat.mass cut.round
      (MidFloat.squares (narrowComponents cut.magnitude re im targets l.n l.stride l.shot bin)))
  else
    WideRank.evaluatedMass
      (WideRank.writeBornBin cut.fma re im l.addressBits l.n targets l.shots l.stride)
      (l.shot * 2^targets.length) bin

def referenceBin (cut : Cut) (scale : BitVec 32 → BitVec 32) (re im : Plane)
    (first second : List Nat) (l : Layout) (picked bin : Nat) : Option Nat :=
  if second.length ≤ 32 then
    some (MidFloat.mass cut.round (MidFloat.squares
      (conditionalComponents cut.magnitude scale re im first second l.n l.stride l.shot picked bin)))
  else
    WideProbability.dyadic (WideProbability.foldPairValues cut.fma
      (conditionalComponents id scale re im first second l.n l.stride l.shot picked bin))

private theorem reachedBin_after_first (cut : Cut) (scale : BitVec 32 → BitVec 32)
    (re im : Plane) (first second : List Nat) (l : Layout) (picked bin : Nat)
    (layout : l.Admitted second) (valid : bin < 2^second.length) :
    let post := fun plane => collapsePlane scale plane first picked (l.shot*l.stride) (2^l.n)
    reachedBin cut (post re) (post im) l second bin =
      referenceBin cut scale re im first second l picked bin := by
  dsimp only
  by_cases narrow : second.length ≤ 32
  · simp only [reachedBin, referenceBin, ite_eq_left narrow, narrowSecondComponents]
  · simp only [reachedBin, referenceBin, ite_eq_right narrow]
    rw [WideRank.reached_leaf_has_its_rounded_mass _ _ _ _ _ _ _ _ _ _ layout.1 layout.2.2.2.1
        layout.2.2.2.2 layout.2.1 valid layout.2.2.1,
      wideSecondBin _ _ _ _ _ _ _ _ _ _ _ valid]

def wideChoice (raw : BitVec 64) (weights : List Nat) : Option Nat :=
  let rank := raw.toNat * weights.sum / 2^64
  if rank < weights.sum then some (CDF.select weights rank) else none

-- An admitted tree and its linear leaf order agree at the same actual
-- 64-bit draw. This is an exact integer cut of the represented bins.
theorem same_wide_tree_choice (raw : BitVec 64) (tree : WideRank.Blocks)
    (bounded : tree.binsInOrder.sum < WideRank.radix^ActualWideRank.limbs)
    (positive : 0 < tree.binsInOrder.sum) :
    wideChoice raw tree.binsInOrder =
      some (WideRank.scanTree tree (WideRank.threshold (WideRank.records tree) raw.toNat)) := by
  obtain ⟨_, valid, total⟩ := WideRank.tree_records tree bounded
  have rank : raw.toNat * tree.binsInOrder.sum / 2^64 < tree.binsInOrder.sum := by
    rw [WideGrid.strictCut, Nat.mul_comm tree.binsInOrder.sum]
    exact Nat.mul_lt_mul_of_pos_right (BitVec.isLt raw) positive
  have fits := Nat.lt_trans rank bounded
  rw [wideChoice, ite_eq_left rank, WideRank.threshold_value _ _ (BitVec.isLt raw) valid,
    total, WideRank.scan_tree _ _ fits bounded, WideRank.select_ordered]

private def narrowChoice (cut : Cut) (weights : List Nat) : Option Nat :=
  MidFloat.scan cut.round (cut.narrowThreshold (weights.foldl (MidFloat.addWeight cut.round) 0)) 0 0 weights

-- Invalid decoded bins cannot reach this selector: the ordinary leaf status
-- comes from the same mass function, and the observed host failure is separate.
def wideFromStored (raw : BitVec 64) (indices : WideRank.Blocks)
    (bins : Nat → Option Nat) (weights : List Nat) : Option Nat :=
  if weights.sum = 0 then none
  else
    let tree := indices.atStoredBins (fun q => (bins q).getD 0)
    some (WideRank.scanTree tree (WideRank.threshold (WideRank.records tree) raw.toNat))

theorem decoded_row (bins : Nat → Option Nat) (keys weights : List Nat)
    (decoded : keys.mapM bins = some weights) :
    keys.map (fun q => (bins q).getD 0) = weights ∧
      ∀ mass ∈ weights, ∃ q ∈ keys, bins q = some mass := by
  induction keys generalizing weights with
  | nil => cases weights <;> simp_all
  | cons q rest ih =>
    cases here : bins q <;> cases tail : rest.mapM bins <;>
      simp [List.mapM_cons, here, tail, Bind.bind, Option.bind, Pure.pure] at decoded
    subst weights
    obtain ⟨same, support⟩ := ih _ tail
    refine ⟨by simp [here, same], ?_⟩
    intro mass member
    rcases List.mem_cons.mp member with rfl | later
    · exact ⟨q, by simp, here⟩
    · obtain ⟨key, present, atMass⟩ := support mass later
      exact ⟨key, List.mem_cons_of_mem _ present, atMass⟩

theorem same_reached_tree (raw : BitVec 64) (indices : WideRank.Blocks)
    (bins : Nat → Option Nat) (weights : List Nat) (decoded : indices.binsInOrder.mapM bins = some weights)
    (cap : weights.sum < WideRank.radix^ActualWideRank.limbs) :
    wideFromStored raw indices bins weights = wideChoice raw weights := by
  have stored : (indices.atStoredBins (fun q => (bins q).getD 0)).binsInOrder = weights :=
    (WideRank.Blocks.storedInOrder _ _).trans (decoded_row _ _ _ decoded).1
  by_cases zero : weights.sum = 0
  · simp [wideFromStored, wideChoice, zero]
  · unfold wideFromStored
    rw [ite_eq_right zero]
    have same := same_wide_tree_choice raw (indices.atStoredBins (fun q => (bins q).getD 0))
      (by rwa [stored]) (by rw [stored]; omega)
    rw [stored] at same
    exact same.symm

-- Same admitted input shape, but only the actual side uses native leaf
-- indexing and tree descent. The reference uses the full-A B-fibre sum in
-- positional order and the independent integer/rounded cut.
private def chooseReached (cut : Cut) (width : Nat) (indices : WideRank.Blocks)
    (bins : Nat → Option Nat) : Option Nat :=
  ((List.range (2^width)).mapM bins).bind fun weights =>
    if width ≤ 32 then narrowChoice cut weights else wideFromStored cut.wideDraw indices bins weights

private def chooseReference (cut : Cut) (width : Nat) (bins : Nat → Option Nat) : Option Nat :=
  ((List.range (2^width)).mapM bins).bind fun weights =>
    if width ≤ 32 then narrowChoice cut weights else wideChoice cut.wideDraw weights

set_option exponentiation.threshold 512 in
private theorem same_bin_selection (cut : Cut) (scale : BitVec 32 → BitVec 32)
    (re im : Plane) (first second : List Nat) (l : Layout) (picked : Nat) (indices : WideRank.Blocks)
    (layout : l.Admitted second) (width : second.length < 64)
    (orderedLeaves : 32 < second.length → indices.binsInOrder = List.range (2^second.length)) :
    let post := fun plane => collapsePlane scale plane first picked (l.shot*l.stride) (2^l.n)
    chooseReached cut second.length indices (reachedBin cut (post re) (post im) l second) =
      chooseReference cut second.length (referenceBin cut scale re im first second l picked) := by
  dsimp only
  let post := fun plane => collapsePlane scale plane first picked (l.shot*l.stride) (2^l.n)
  let actual := reachedBin cut (post re) (post im) l second
  let expected := referenceBin cut scale re im first second l picked
  have same (items : List Nat) (valid : ∀ q ∈ items, q < 2^second.length) :
      items.mapM actual = items.mapM expected := by
    induction items with
    | nil => rfl
    | cons q rest ih =>
      have head : actual q = expected q :=
        reachedBin_after_first cut scale re im first second l picked q layout (valid q (by simp))
      rw [List.mapM_cons, List.mapM_cons, head, ih (fun b h => valid b (by simp [h]))]
  change chooseReached cut second.length indices actual = chooseReference cut second.length expected
  unfold chooseReached chooseReference
  rw [← same _ (fun _ => List.mem_range.mp)]
  cases decoded : (List.range (2^second.length)).mapM actual with
  | none => rfl
  | some weights =>
    simp only [Option.bind_some]
    by_cases narrow : second.length ≤ 32
    · simp [narrow]
    · simp only [ite_eq_right narrow]
      have ordered := orderedLeaves (by omega)
      have sourceFinite : ∀ mass ∈ weights, mass < 2^277 := by
        intro mass member
        obtain ⟨bin, inRow, atMass⟩ := (decoded_row _ _ _ decoded).2 mass member
        rw [show actual bin = expected bin from reachedBin_after_first _ _ _ _ _ _ _ _ _
          layout (List.mem_range.mp inRow)] at atMass
        exact WideProbability.dyadic_fits _ _ (by simpa [expected, referenceBin, narrow] using atMass)
      have cardinal : weights.length ≤ 2^63 := by
        have len := congrArg List.length (decoded_row _ _ _ decoded).1
        simp only [List.length_map, List.length_range] at len
        rw [← len]
        exact Nat.pow_le_pow_right (by decide) (by omega)
      apply same_reached_tree cut.wideDraw indices actual weights (by rwa [ordered])
      have exactCapacity : WideRank.radix^ActualWideRank.limbs = 2^352 := rfl
      rw [exactCapacity]
      exact WideGrid.massWordsFit _ cardinal sourceFinite

-- A representative is a mathematical witness for the selected rank, not
-- another source of randomness or an extra device scan of the amplitudes.
private def representative (n : Nat) (targets : List Nat) (rank : Option Nat) : Option Nat :=
  rank.bind fun bin => (secondFiber n targets bin).head?

structure Adjacent (E : Type) where
  first : GpuShotDescriptor.Descriptor
  second : GpuShotDescriptor.Descriptor
  start : Shot Plane Register
  layout : Layout
  firstBasis : Nat
  firstScale : BitVec 32 → BitVec 32
  secondScale : Nat → BitVec 32 → BitVec 32
  cut : Cut
  treeIndices : WideRank.Blocks
  staleFirst : Nat
  staleSecond : Nat
  unavailable : E

def Adjacent.at (job : Adjacent E) : Location := ⟨job.layout.shot * job.layout.stride, 2^job.layout.n⟩

private def selectedAnchor (job : Adjacent E) (planes : Plane × Plane)
    (targets : List Nat) : Option Nat :=
  representative job.layout.n targets
    (chooseReached job.cut targets.length job.treeIndices
      (reachedBin job.cut planes.1 planes.2 job.layout targets))

private def expectedRank (job : Adjacent E) : Option Nat :=
  chooseReference job.cut job.second.1.length
    (referenceBin job.cut job.firstScale job.start.read.1.1 job.start.read.1.2
      job.first.1 job.second.1 job.layout (Measurement.pack job.firstBasis job.first.1))

private def expectedAnchor (job : Adjacent E) : Option Nat :=
  representative job.layout.n job.second.1 (expectedRank job)

private def rankWrites (destinations : List Nat) (bin : Nat) : List (Nat × Bool) :=
  destinations.zipIdx.map fun (c, i) => (c, bin.testBit i)

private theorem rank_writes_original (basis bin n : Nat) (d : GpuShotDescriptor.Descriptor)
    (arity : d.2.length = d.1.length)
    (witness : (secondFiber n d.1 bin).head? = some basis) :
    physicalWrites basis d.1 d.2 = rankWrites d.2 bin := by
  have selected : Measurement.pack basis d.1 = bin := by
    simpa [secondFiber] using (List.mem_filter.mp (List.mem_of_head? witness)).2
  unfold rankWrites physicalWrites
  apply List.ext_getElem
  · simp [List.length_zip, arity]
  · intro i a b
    rw [List.getElem_map, List.getElem_map, List.getElem_zip, List.getElem_zipIdx]
    dsimp only
    have fit : i < d.1.length := by simpa [List.length_zip, arity] using a
    have bit : basis.testBit d.1[i] = bin.testBit i := by
      rw [← selected, Measurement.packed_bit _ _ _ fit]
    simp only [Nat.zero_add, bit]

private def eventList (job : Adjacent E) : List (Event E) :=
  [.measure job.first (fun _ _ => .ok (job.firstBasis, job.firstScale)) job.staleFirst,
   .measure job.second (fun planes targets =>
     match selectedAnchor job planes targets with
     | none => .error job.unavailable
     | some basis => .ok (basis, job.secondScale (Measurement.pack basis targets))) job.staleSecond]

def committedRegister (job : Adjacent E) : Except E Register :=
  (run .metal job.at job.unavailable (eventList job) job.start).map Prod.snd

def referenceRegister (job : Adjacent E) : Option Register :=
  (expectedRank job).bind fun bin =>
    ((secondFiber job.layout.n job.second.1 bin).head?).map fun _ =>
      (physicalWrites job.firstBasis job.first.1 job.first.2 ++ rankWrites job.second.2 bin
        ).foldl MidMeasurement.writeRegister job.start.classical

-- Full A projection occurs before producing B bins from the very same
-- committed re/im pair. B's original positional write sees that selection.
def Adjacent.Ready (job : Adjacent E) : Prop :=
  job.start.reOwner = job.start.imOwner ∧ Accepted job.first ∧ Accepted job.second ∧
    job.layout.Admitted job.second.1 ∧
    (32 < job.second.1.length → job.treeIndices.binsInOrder = List.range (2^job.second.1.length))

theorem same_adjacent_register (job : Adjacent E) (ready : job.Ready) :
    (committedRegister job).toOption = referenceRegister job := by
  obtain ⟨paired, first, second, layout, orderedLeaves⟩ := ready
  have admitted : ∀ event ∈ eventList job, GpuMixedReplay.admitted event := by
    intro event h
    simp only [eventList, List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with rfl | rfl <;> assumption
  unfold committedRegister
  rw [actual_prefix_feeds_next .metal _ _ _ _ paired admitted]
  have same : selectedAnchor job
      (collapsePlane job.firstScale job.start.read.1.1 job.first.1
        (Measurement.pack job.firstBasis job.first.1) (job.layout.shot*job.layout.stride) (2^job.layout.n),
       collapsePlane job.firstScale job.start.read.1.2 job.first.1
        (Measurement.pack job.firstBasis job.first.1) (job.layout.shot*job.layout.stride) (2^job.layout.n))
      job.second.1 = expectedAnchor job := by
    unfold selectedAnchor expectedAnchor expectedRank
    dsimp only
    rw [same_bin_selection _ _ _ _ _ _ _ _ _ layout second.2.1 orderedLeaves]
  simp only [eventList, List.foldlM_cons, List.foldlM_nil, expectedStep, reference, Adjacent.at,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [same]
  unfold expectedAnchor representative referenceRegister
  cases h : expectedRank job with
  | none => rfl
  | some bin =>
    simp only [Option.bind_some]
    cases witness : (secondFiber job.layout.n job.second.1 bin).head? with
    | none => rfl
    | some basis =>
      simp [Except.map, Except.toOption, List.foldl_append, Shot.read,
        rank_writes_original _ _ _ _ second.2.2 witness]



open GpuShotPublication

abbrev Counts := List (Nat × Nat)

def fromNative (rows : List (List Nat × Nat)) : Counts :=
  rows.map (fun (key, count) => (sourceKey 0 0 key, count))

def regsToKeys (registers : List Register) : List (List Nat) :=
  registers.map WideRank.nativeLimbs

private theorem pair_fits (words : Register) (pair : Nat × Nat)
    (member : pair ∈ WideRank.registerPairs words) : pair.1 < 2^32 ∧ pair.2 < 2^32 := by
  obtain ⟨_, _, rfl⟩ := List.mem_map.mp member
  exact ⟨BitVec.isLt _, BitVec.isLt _⟩

theorem positional_key (row : Register) :
    WideRank.publicKey row = MetalWire.positional32 (WideRank.registerPairs row) :=
  MetalWire.actual_words_to_public_key _ (pair_fits row)

-- In the accumulated table, each limb still belongs to an actual returned
-- register. Check the returned Python integer against mathematical base
-- 2^64 arithmetic, leaving the original count and row order unchanged.
theorem sparse_public_positions (words : List Register) :
    let raw := ShotHistogram.aggregate (regsToKeys words)
    fromNative raw = raw.map (fun (key, count) => (positional key, count)) := by
  have keyFits (key : List Nat) (member : key ∈ regsToKeys words) :
      ∀ limb ∈ key, limb < 2^64 := by
    obtain ⟨row, _, rfl⟩ := List.mem_map.mp member
    intro limb present
    obtain ⟨⟨lo, hi⟩, atRow, rfl⟩ := List.mem_map.mp present
    exact MetalWire.word_is_in_range lo hi (pair_fits row (lo, hi) atRow).1
      (pair_fits row (lo, hi) atRow).2
  unfold fromNative
  apply List.map_congr_left
  rintro ⟨key, count⟩ member
  have fit := ShotHistogram.aggregate_valid_keys _ (regsToKeys words) keyFits key
    (List.mem_map_of_mem member)
  change (sourceKey 0 0 key, count) = (positional key, count)
  rw [python_count_key_eq_positional key fit]

private theorem same_batch (jobs : List (Adjacent E))
    (ready : ∀ j ∈ jobs, j.Ready) :
    (jobs.mapM committedRegister).toOption = jobs.mapM referenceRegister := by
  induction jobs with
  | nil => rfl
  | cons j tail ih =>
    have current := same_adjacent_register j (ready j (by simp))
    have rest := ih (fun next h => ready next (by simp [h]))
    rw [List.mapM_cons, List.mapM_cons, ← current, ← rest]
    cases committedRegister j <;> cases List.mapM committedRegister tail <;>
      rfl

-- A host failure is authoritative even when no local success model exists.
-- None means the local premises do not establish a success, not that an
-- empty result or a new public error should be picked.
def adjacentPublic (effect : Effects) (codes : List Nat) (jobs : List (Adjacent E)) :
    Option (Except ErrorView Counts) :=
  match (metalPublish effect codes ([] : Counts)) with
  | .error fault => some (.error fault)
  | .ok _ => (jobs.mapM committedRegister).toOption.map fun words =>
      .ok (fromNative ((regsToKeys words).foldl (fun acc key => MidMeasurement.sourceMetalRow key acc) []))

theorem public_after_adjacent (effect : Effects) (codes : List Nat) (jobs : List (Adjacent E))
    (words : List Register) (width : Nat)
    (ready : ∀ j ∈ jobs, j.Ready)
    (reached : jobs.mapM referenceRegister = some words)
    (size : words.length ≤ 2^64-1) (oneCode : words.length = codes.length)
    (sameWidth : ∀ row ∈ words, (WideRank.registerPairs row).length = width)
    (checks : metalPublish effect codes ([] : Counts) = .ok [])
    (accepted : MidMeasurement.sourceMetalOk (codes.foldl MidMeasurement.sourceMetalStatus 0) = true) :
    let raw := ShotHistogram.aggregate (regsToKeys words)
    adjacentPublic effect codes jobs = some (.ok (raw.map (fun (key, count) => (positional key, count)))) ∧
    (words.map WideRank.publicKey) = words.map (fun r => MetalWire.positional32 (WideRank.registerPairs r)) ∧
    (raw.map (fun row => sourceKey 0 0 row.1)).Nodup ∧
    ∀ key, ShotHistogram.lookup key raw = ((regsToKeys words).filter (· = key)).length := by
  have counted := WideRank.public_wide_histogram words codes width size oneCode sameWidth accepted
  refine ⟨?_, List.map_congr_left fun row _ => positional_key row, counted.2.2⟩
  unfold adjacentPublic
  rw [checks, same_batch _ ready, reached]
  simp only [Option.map_some, regsToKeys]
  rw [counted.1]
  exact congrArg (fun rows => some (Except.ok rows)) (sparse_public_positions words)

theorem adjacent_first_observed_error (effect : Effects) (codes : List Nat)
    (jobs : List (Adjacent E)) (before after : List String) (phase : String) (fault : Fault)
    (order : ActualGpuShotPublication.metalStages = before ++ phase :: after)
    (passed : ∀ step ∈ before, checkStatus effect (firstStatus codes) step = .ok ())
    (failed : checkStatus effect (firstStatus codes) phase = .error fault) :
    adjacentPublic effect codes jobs = some (.error (publicError fault)) := by
  unfold adjacentPublic
  rw [metal_public_first_failure effect codes [] before after phase fault order passed failed]

-- Consume the separately source-projected active narrow/wide probability
-- and collapse slots along with the arbitrary-length Metal host order.
example :
    ActualGpuShotTrajectory.metalProbability = ["re", "im", "bins", "targets"] ∧
    ActualGpuShotTrajectory.wideProbability = ["re", "im", "bins", "targets"] ∧
    ActualGpuShotHandoff.metalCollapse = ["re", "im", "choice", "bins", "targets"] ∧
    MidMeasurement.sourceMetalSteps = [.probability, .chooseAndWrite, .collapse] :=
  ⟨rfl, rfl, rfl, rfl⟩

-- A four-leaf executable control of the wide arithmetic, not a simulated
-- 33-qubit allocation. Rotating the values under the same leaf indices
-- preserves total 8 and source-tree shape, but moves the reached bin.
private def treeProbe : WideRank.Blocks := .split (.bins [0, 1]) (.bins [2, 3])

private def treeMass (q : Nat) : Option Nat := ([0, 1, 7, 0] : List Nat)[q]?

set_option maxRecDepth 4096 in
example : wideFromStored (2^63) treeProbe treeMass [0, 1, 7, 0] = some 2 := by
  rw [same_reached_tree _ _ _ _ rfl (by decide +kernel)]
  rfl

-- Executable model only. The two surviving B bins have masses 4 and 4.
-- Keeping just the shared qubit lets in 111 and changes them to 4 and 12,
-- without changing either the admitted geometry or the set of nonzero bins.
private def sampleRow : Shot Plane Register :=
  ⟨false, false, fun _ i => if i = 1 ∨ i = 7 then 2 else 0,
    fun _ i => if i = 5 ∨ i = 7 then 2 else 0, [0, 0, 0]⟩

private def sampleJob : Adjacent Unit where
  first := ([0, 1], [3, 4])
  second := ([2, 0], [65, 0])
  start := sampleRow
  layout := ⟨64, 3, 1, 8, 0⟩
  firstBasis := 1
  firstScale := id
  secondScale := fun _ => id
  cut := ⟨id, BitVec.toNat, fun total => total * 3 / 8, fun a x y => a + x*y, 0⟩
  treeIndices := .bins [] -- unreachable in the admitted narrow example
  staleFirst := 0
  staleSecond := 2^32-1
  unavailable := ()

example :
    adjacentPublic (fun _ => .ok ()) [0] [sampleJob] = some (.ok [(9, 1)]) := by
  let row : Register := [9, 0, 0]
  have accepted : ∀ j ∈ [sampleJob], j.Ready := by
    intro j member
    obtain rfl : j = sampleJob := List.mem_singleton.mp member
    refine ⟨rfl, ⟨?_, by decide, rfl⟩, ⟨?_, by decide, rfl⟩, ?_, by decide⟩
    · constructor <;> simp [sampleJob] <;> decide
    · constructor <;> simp [sampleJob] <;> decide
    · refine ⟨by decide, by decide, by decide, ?_, by decide⟩
      intro t h
      simp [sampleJob] at h
      rcases h with rfl | rfl <;> decide
  have count : (ShotHistogram.aggregate (regsToKeys [row])).map
      (fun (key, count) => (positional key, count)) = [(9, 1)] := by decide +kernel
  rw [← count]
  exact (public_after_adjacent (fun _ => .ok ()) [0] [sampleJob] [row] 2 accepted rfl
    (by decide) rfl (fun _ member => by rw [List.mem_singleton.mp member]; decide +kernel) rfl rfl).1

-- The same admissible descriptors now select the other surviving B bin.
-- Only the high position of the published key changes, not the count.
private def sampleHigh : Adjacent Unit :=
  { sampleJob with cut := { sampleJob.cut with narrowThreshold := fun total => total * 3 / 4 } }

set_option maxRecDepth 4096 in
example :
    (adjacentPublic (fun _ => .ok ()) [0] [sampleHigh]).bind Except.toOption =
      some [(9 + 2^65, 1)] := by decide +kernel

-- Keep the mutation's independently derived key on the same total count:
-- it cannot pass by checking only shared bits or positivity.
example :
    (committedRegister {sampleJob with first := ([0], [3])}).toOption.map WideRank.publicKey =
      some (9 + 2^65) := rfl

-- A later status fault does not supersede the reached fence error. No
-- partial count survives and no completed numeric row is assumed.
example :
    adjacentPublic (fun phase => if phase = "fence" then .error (.allocation 42) else .ok ())
      [6] [sampleJob] = some (.error ⟨"resource_allocation_failed", "resource", some 42, none⟩) := by
  apply adjacent_first_observed_error _ _ _ ["gates", "aggregate"]
    ["metadata", "metadataShape", "status", "prefix", "rowsRead", "rowsShape", "decode"]
    "fence" (.allocation 42) rfl _ rfl
  intro step member
  simp only [List.mem_cons, List.not_mem_nil, or_false] at member
  rcases member with rfl | rfl <;> rfl

run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in [``incompatibleComponentsZero, ``same_wide_tree_choice, ``same_reached_tree, ``same_adjacent_register, ``public_after_adjacent,
      ``adjacent_first_observed_error, ``sparse_public_positions] do
    let extra := (← Lean.collectAxioms name).filter (fun ax => !allowed.contains ax)
    unless extra.isEmpty do
      Lean.throwError m!"unexpected adjacent Metal measurement axiom in {name}: {extra.toList}"
  Lean.logInfo "adjacent Metal measurement: foundation axiom allowlist checked"

end GpuAdjacentConditional
