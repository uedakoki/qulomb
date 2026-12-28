import Std
import MidMeasurementSource
import ActualShotOutcomeWidth

namespace ShotOutcomeWidth

-- Address arity is not result arity. A 2^32-element array needs U64
-- addresses, but the largest possible *selected value* still fits u32.
def addressU64 (len : Nat) (indices : List Nat) :=
  2^32 - 1 < len ∨ ∃ i ∈ indices, 2^32 - 1 < i

def shotWidths (stateLen outcomeCount classicalWords targets : Nat) :
    Prop × Prop × Prop :=
  (addressU64 (max outcomeCount stateLen) [targets],
    addressU64 (max (max (max 1 outcomeCount) classicalWords) targets) [],
    addressU64 stateLen [])

def retainedWidth (arity : Nat) : Prop := ∀ outcome < 2^arity, outcome < 2^32

theorem exact_result_arity (arity : Nat) : retainedWidth arity ↔ arity ≤ 32 := by
  unfold retainedWidth
  constructor
  · intro fits
    by_cases h : arity ≤ 32
    · exact h
    · have lt : (2 : Nat)^32 < 2^arity :=
        Nat.pow_lt_pow_right (by decide) (by omega)
      exact False.elim ((Nat.lt_irrefl _) (fits _ lt))
  · intro h outcome o
    exact Nat.lt_of_lt_of_le o (Nat.pow_le_pow_right (by decide) h)

theorem large_measurement_addresses (qubits arity words : Nat) (ordered : arity ≤ qubits)
    (large : 32 ≤ arity) :
    let (prob, sample, collapse) := shotWidths (2^qubits) (2^arity) words arity
    prob ∧ sample ∧ collapse := by
  have workMin : (2:Nat)^32 ≤ 2^arity := Nat.pow_le_pow_right (by decide) large
  have stateMin : (2:Nat)^32 ≤ 2^qubits :=
    Nat.pow_le_pow_right (by decide) (Nat.le_trans large ordered)
  dsimp [shotWidths, addressU64]
  exact ⟨.inl (Nat.lt_of_lt_of_le (by decide)
    (Nat.le_trans workMin (Nat.le_max_left ..))),
    .inl (Nat.lt_of_lt_of_le (by decide)
      (Nat.le_trans workMin (Nat.le_trans (Nat.le_max_right ..)
        (Nat.le_trans (Nat.le_max_left ..) (Nat.le_max_left ..))))),
    .inl (Nat.lt_of_lt_of_le (by decide) stateMin)⟩

theorem narrower_address_when_extents_fit (stateLen outcomeCount classicalWords targets : Nat)
    (stateFits : stateLen < 2^32) (outcomesFit : outcomeCount < 2^32)
    (registerFits : classicalWords < 2^32) (targetsFit : targets < 2^32) :
    let (prob, sample, collapse) := shotWidths stateLen outcomeCount classicalWords targets
    ¬prob ∧ ¬sample ∧ ¬collapse := by
  dsimp [shotWidths, addressU64]
  simp only [List.mem_singleton, exists_eq_left, List.not_mem_nil, false_and, exists_false,
    or_false]
  omega

def componentBytes (qubits : Nat) := 4 * 2^qubits
def probabilityBytes (arity : Nat) := 4 * 2^arity
def classicalWords (n : Nat) := (n + 31) / 32
def classicalLimbs (n : Nat) := (n + 63) / 64

theorem register_access_fits (bit width : Nat) (valid : bit < width) :
    bit / 32 < classicalWords width ∧ bit / 64 < classicalLimbs width ∧
      bit / 32 / 2 = bit / 64 := by
  unfold classicalWords classicalLimbs
  omega

theorem plan_resource_lower_bound {qubits arity limit : Nat}
    (fitsOneStateComponent : componentBytes qubits ≤ limit)
    (fitsProbabilities : probabilityBytes arity ≤ limit) :
    4 * max (2^qubits) (2^arity) ≤ limit := by
  simp only [componentBytes, probabilityBytes] at *
  omega

-- Match sample's u32 result transport to the proof of the independent
-- Born projection. The theorem applies for any *chosen* result, before
-- any claim that floating point finds that result.
theorem collapse_keeps_exact_chosen_before_width (projected selected : Nat)
    (arity : Nat) (supported : arity ≤ 32) (selectedBound : selected < 2^arity) :
    (MidMeasurement.sourceDead projected (MidMeasurement.sourceSelected selected) = false ↔
      projected = selected) := by
  have bits := Nat.pow_le_pow_right (by decide : (0:Nat) < 2) supported
  rw [MidMeasurement.source_result_word _ _ selectedBound bits]
  simp [MidMeasurement.sourceDead]

theorem legacy_narrow_counterexample_exists (arity : Nat) (wide : 32 < arity) :
    ∃ chosen < 2^arity,
      MidMeasurement.sourceSelected chosen = 0 ∧
      MidMeasurement.sourceDead chosen (MidMeasurement.sourceSelected chosen) = true := by
  refine ⟨2^32, Nat.pow_lt_pow_right (by decide) wide, ?_, ?_⟩
  · decide
  · decide


-- A validator that accepts distinct in-range qubit indices cannot
-- admit an arity wider than the state's logical basis label.
theorem admitted_targets_fit_state (targets : List Nat) (qubits : Nat)
    (unique : targets.Nodup) (inRange : ∀ t ∈ targets, t < qubits) :
    targets.length ≤ qubits := by
  have covers : targets ⊆ List.range qubits := fun _ member =>
    List.mem_range.mpr (inRange _ member)
  simpa using unique.length_le_of_subset covers

theorem cuda_plan_outcomes (arity : Nat) (metadataArity : arity < 64) :
    sourceCudaOutcomes arity = some (2^arity) := by
  simp [sourceCudaOutcomes, metadataArity]

theorem cuda_plan_register (n bit : Nat) (inRange : bit < n) :
    bit / 32 < sourceCudaWords n ∧ bit / 64 < sourceCudaLimbs n ∧
      bit / 32 / 2 = bit / 64 := by
  exact register_access_fits bit n inRange

-- A row that fits U32 can still require U64 when the backend binds a
-- packed buffer or rounds up the grid. The largest live index is included.
theorem packed_address_width (work rows width lastLane : Nat) :
    sourceBatchU64 work (rows * width) lastLane ↔
      2^32 ≤ work ∨ 2^32 ≤ rows * width ∨ 2^32 ≤ lastLane := by
  simp only [sourceBatchU64, sourceAddressU64, List.not_mem_nil, false_and, exists_false,
    or_false]
  omega

example : sourceBatchU64 2 (2 * 2^31) 255 ∧ ¬sourceBatchU64 1 (1 * 2^31) 255 := by
  rw [packed_address_width, packed_address_width]
  decide

#print axioms packed_address_width

theorem cuda_launch_widths :
    sourceShotWidths = shotWidths := rfl

theorem cuda_rng_limit (shots : Nat) :
    sourceCudaShotIndexFits shots ↔ shots ≤ 2^32 := by
  unfold sourceCudaShotIndexFits
  omega

theorem cuda_rng_needed_only_for_measurements (measurements shots : Nat) :
    sourceCudaShotPreflight measurements shots ↔ measurements = 0 ∨ shots ≤ 2^32 := by
  simp only [sourceCudaShotPreflight, cuda_rng_limit]

#print axioms cuda_rng_needed_only_for_measurements

-- At most one observation is added per visited shot. A count before
-- any permitted increment cannot overflow a 64-bit host counter.
theorem cuda_count_has_capacity (count visited shots : Nat)
    (issued : sourceCudaShotIndexFits shots) (present : count ≤ visited)
    (notLast : visited < shots) :
    MidMeasurement.sourceCudaCounter count < 2^64 := by
  have h := (cuda_rng_limit shots).mp issued
  simp only [MidMeasurement.sourceCudaCounter]
  omega

theorem narrow_mode_iff (arity : Nat) :
    sourceOutcomeWords (2^arity) = 1 ↔ arity ≤ 32 := by
  have eq : sourceOutcomeWords (2^arity) = 1 ↔ 2^arity - 1 < 2^32 := by
    unfold sourceOutcomeWords
    by_cases fit : 2^arity - 1 < 2^32 <;> simp [fit]
  rw [eq]
  have pow : 0 < (2:Nat)^arity := Nat.pow_pos (by decide)
  constructor
  · intro h
    by_cases valid : arity ≤ 32
    · exact valid
    · have bad := Nat.pow_lt_pow_right (by decide : (1:Nat) < 2)
        (show 32 < arity by omega)
      omega
  · intro h
    have good := Nat.pow_le_pow_right (by decide : (0:Nat) < 2) h
    omega

theorem allocation_limit_33 (limit totalMemory : Nat)
    (cubeclLimit : limit = totalMemory / 4) :
    sourceAllocFits (componentBytes 33) limit ↔ 2^37 ≤ totalMemory := by
  unfold sourceAllocFits componentBytes
  omega

-- No shrinking of the state or allocation is done in this argument. It
-- separates (a) checked metadata, (b) requested address widths, and
-- (c) actual recovery of the selected branch from the stored word.
theorem cuda_32_33_boundary (arity : Nat) (window : arity = 32 ∨ arity = 33)
    (words : Nat) :
    sourceCudaOutcomes arity = some (2^arity) ∧
    (let (prob, sample, collapse) := sourceShotWidths (2^arity) (2^arity) words arity
     prob ∧ sample ∧ collapse) ∧
    (retainedWidth arity ↔ arity = 32) := by
  have aLow : 32 ≤ arity := by omega
  have aHigh : arity < 64 := by omega
  exact ⟨cuda_plan_outcomes arity aHigh,
    large_measurement_addresses arity arity words (Nat.le_refl _) aLow,
    (exact_result_arity arity).trans (by omega)⟩

-- The case is symbolic in the size of the *basis*; this constructs no
-- state vector. In sequential wire order, the low 33 bits of the basis
-- label 1<<32 are exactly those bits of the first measurement outcome.
theorem legacy_narrow_bit32_truncated_on_33 :
    Measurement.pack (2^32) (List.range 33) = 2^32 ∧
    MidMeasurement.sourceSelected (2^32) = 0 ∧
    MidMeasurement.sourceDead (2^32) (MidMeasurement.sourceSelected (2^32)) = true := by
  -- The list is just the 33 target descriptors, not the exponential state.
  decide

-- Collapse kills all support when the initial state is supported on the
-- actual selected outcome and the stored outcome aliases away from it.
-- For a coordinate outside that support, zero remains zero in the
-- zeroing or scaling arm, regardless of the modeled scale.
theorem legacy_aliased_collapse_zero (projected chosen : Nat) (re im scale : Rat)
    (singleBranch : projected ≠ chosen → re = 0 ∧ im = 0)
    (loss : MidMeasurement.sourceSelected chosen ≠ chosen) :
    (if MidMeasurement.sourceDead projected (MidMeasurement.sourceSelected chosen)
     then (0, 0) else MidMeasurement.sourceScale re im scale) = (0, 0) := by
  rw [MidMeasurement.source_keeps_phase]
  by_cases keep : projected = MidMeasurement.sourceSelected chosen
  · have zero := singleBranch (keep.symm ▸ loss)
    simp [keep, zero.1, zero.2, Rat.zero_mul]
  · simp [keep]

-- Invalid total is latched before absence/invalid-norm checks. The
-- exact Rust status dispatch rejects before the row/key aggregation.
theorem zero_second_total_rejects :
    MidMeasurement.sourceCudaOk
      (MidMeasurement.sourceAbsent (MidMeasurement.sourceMetalStatus 0 5)) = false ∧
      sourceCudaResourceCode = "resource_limit_exceeded" ∧
      sourceCudaRuntimeCode = "backend_execution_failed" := by decide

-- Bind the symbolic single-support state to the regular scan law. The
-- statement quantifies over functions, without constructing a device
-- table or evaluating the large list; actual rounding is conditional.
theorem legacy_narrow_33_selected_branch_and_alias (bins : Nat → Rat) (threshold : Rat)
    (fits : threshold < bins (2^32)) (positive : 0 < bins (2^32))
    (supported : ∀ i, i ≠ 2^32 → bins i = 0) :
    MidMeasurement.scan threshold 0 0 ((List.range (2^33)).map bins) = some (2^32) ∧
    MidMeasurement.sourceSelected (2^32) = 0 :=
  ⟨MidMeasurement.reselect_same_branch _ _ _ _ (by decide) fits positive supported,
    legacy_narrow_bit32_truncated_on_33.2.1⟩

-- These operations concern the slice for one logical shot (one shot in
-- each CUDA launch; pitched by the active width on Metal). A narrow
-- launch never reads a stale high slot.
def storeOutcome (outcomes selected staleHigh : Nat) : Nat × Nat :=
  if sourceOutcomeWords outcomes = 1 then
    (MidMeasurement.sourceSelected selected, staleHigh)
  else sourceWideWrite selected

def loadOutcome (outcomes : Nat) (slot : Nat × Nat) : Nat :=
  if sourceOutcomeWords outcomes = 1 then slot.1 else sourceWideRead slot.1 slot.2

theorem wide_result_roundtrip (selected : Nat) (representable : selected < 2^64) :
    sourceWideRead (sourceWideWrite selected).1 (sourceWideWrite selected).2 = selected := by
  have hi : selected / 2^32 < 2^32 := by omega
  have lo : selected % 2^32 < 2^32 := Nat.mod_lt _ (by decide)
  have join : ∀ l h, (l ||| (h <<< 32)) = wireJoin l h := by intros; rfl
  simp only [sourceWideRead, sourceWideWrite, Nat.shiftRight_eq_div_pow,
    Nat.mod_eq_of_lt hi]
  rw [join, MetalWire.word_is_exact _ _ lo]
  have eq := Nat.mod_add_div selected (2^32)
  rw [eq, Nat.mod_eq_of_lt representable]

theorem outcome_mode_monotone (outcomes maxOutcomes : Nat) (included : outcomes ≤ maxOutcomes) :
    sourceOutcomeWords outcomes ≤ sourceOutcomeWords maxOutcomes := by
  unfold sourceOutcomeWords
  split <;> split <;> omega

theorem outcome_storage_covers_lane (outcomes maxOutcomes lane : Nat)
    (included : outcomes ≤ maxOutcomes) (used : lane < sourceOutcomeWords outcomes) :
    4 * lane + 4 ≤ 4 * sourceOutcomeWords maxOutcomes := by
  have width := outcome_mode_monotone outcomes maxOutcomes included
  omega

theorem metal_slots_disjoint_and_in_capacity (outcomes maxOutcomes shots shot lane next : Nat)
    (included : outcomes ≤ maxOutcomes) (active : shot < shots) (later : shot < next)
    (readLane : lane < sourceOutcomeWords outcomes) :
    shot * sourceOutcomeWords outcomes + lane < shots * sourceOutcomeWords maxOutcomes ∧
    shot * sourceOutcomeWords outcomes + lane < next * sourceOutcomeWords outcomes := by
  have width := outcome_mode_monotone outcomes maxOutcomes included
  have before (n : Nat) (h : shot < n) :
      shot * sourceOutcomeWords outcomes + lane < n * sourceOutcomeWords outcomes := by
    calc
      _ < shot * sourceOutcomeWords outcomes + sourceOutcomeWords outcomes :=
        Nat.add_lt_add_left readLane _
      _ = (shot + 1) * sourceOutcomeWords outcomes := by rw [Nat.add_mul, Nat.one_mul]
      _ ≤ _ := Nat.mul_le_mul_right _ (Nat.succ_le_of_lt h)
  exact ⟨Nat.lt_of_lt_of_le (before shots active) (Nat.mul_le_mul_left shots width),
    before next later⟩

theorem metal_rng_limit (shots : Nat) :
    sourceMetalShotIndexFits shots ↔ shots ≤ 2^32 := by
  unfold sourceMetalShotIndexFits
  omega

theorem native_result_roundtrip (arity selected staleHigh : Nat)
    (metadataArity : arity < 64) (selectedBound : selected < 2^arity) :
    loadOutcome (2^arity) (storeOutcome (2^arity) selected staleHigh) = selected := by
  by_cases narrow : sourceOutcomeWords (2^arity) = 1
  · simp [loadOutcome, storeOutcome, narrow]
    have bits := Nat.pow_le_pow_right (by decide : (0:Nat) < 2) ((narrow_mode_iff arity).mp narrow)
    exact MidMeasurement.source_result_word _ _ selectedBound bits
  · simp [loadOutcome, storeOutcome, narrow]
    exact wide_result_roundtrip selected
      (Nat.lt_of_lt_of_le selectedBound (Nat.pow_le_pow_right (by decide) (by omega)))

-- Both directions of reuse for arbitrary widths and values, not just
-- the boundary: the new result does not depend on previous high data.
theorem native_reused_outcome_is_current (previousArity previous nextArity next staleHigh : Nat)
    (metadataArity : nextArity < 64) (selectedBound : next < 2^nextArity) :
    loadOutcome (2^nextArity)
        (storeOutcome (2^nextArity) next (storeOutcome (2^previousArity) previous staleHigh).2)
      = next :=
  native_result_roundtrip nextArity next _ metadataArity selectedBound

theorem native_collapse_uses_selected (arity projected selected staleHigh : Nat)
    (metadataArity : arity < 64) (selectedBound : selected < 2^arity) :
    (MidMeasurement.sourceDead projected
        (loadOutcome (2^arity) (storeOutcome (2^arity) selected staleHigh)) = false)
      ↔ projected = selected := by
  rw [native_result_roundtrip _ _ _ metadataArity selectedBound]
  simp [MidMeasurement.sourceDead]

-- Compose the real outcome transport and extracted component stores with
-- a repeat measurement OR one arbitrary next linear output row.
open MidMeasurement in
theorem native_collapse_observed (targets : List Nat) (selected staleHigh : Nat)
    (arityFits : targets.length < 64) (selectedFits : selected < 2^targets.length)
    (scale : Rat) (state : List (Nat × Complex)) (coefficient : Nat → Complex)
    (normalized : scale * scale * mass (fun b => Measurement.pack b targets) state selected = 1) :
    let packed := fun b => Measurement.pack b targets
    let live := loadOutcome (2^targets.length)
      (storeOutcome (2^targets.length) selected staleHigh)
    let collapsed := state.map fun (b, re, im) =>
      (b, if sourceDead (foldPack (sourceCollapseBit b) targets 0 0) live
        then (0, 0) else sourceScale re im scale)
    (∀ outcome, mass packed collapsed outcome = if outcome = selected then 1 else 0) ∧
      mass packed state selected * norm (nextRow coefficient collapsed) =
        norm (nextRow coefficient (project packed selected 1 state)) := by
  dsimp only
  rw [native_result_roundtrip _ _ _ arityFits selectedFits]
  have row : ∀ (entry : Nat × Complex),
      (let (b, re, im) := entry
       (b, if sourceDead (foldPack (sourceCollapseBit b) targets 0 0) selected
        then (0, 0) else sourceScale re im scale)) =
      (let (b, z) := entry
       (b, if Measurement.pack b targets = selected
        then (z.1 * scale, z.2 * scale) else (0, 0))) := by
    rintro ⟨b, re, im⟩
    dsimp only
    rw [(source_both_ordered_projections b targets).2, source_keeps_phase]
  have projEq := congrArg (fun f => state.map f) (funext row)
  rw [projEq]
  exact ⟨repeat_projected _ _ _ _ normalized, nextRow_conditioned _ _ _ _ _ normalized⟩

theorem wide_target32_survives :
    loadOutcome (2^33) (storeOutcome (2^33) (2^32) 0) = 2^32 ∧
    MidMeasurement.sourceDead (2^32) (loadOutcome (2^33) (storeOutcome (2^33) (2^32) 0)) =
      false := by decide

-- Even a basis with the same low word is not the selected branch.
theorem wide_late_projection_does_not_match_low_alias :
    MidMeasurement.sourceDead 1 (loadOutcome (2^33) (storeOutcome (2^33) (2^32 + 1) 0)) =
      true := by decide

theorem grid_typical_boundary :
    sourceGridFits (2^33) 32 ∧ ¬sourceGridFits (2^37) 32 ∧ sourceGridFits (2^37) 256 := by
  unfold sourceGridFits sourceGpuGroups
  decide

#print axioms wide_result_roundtrip
#print axioms outcome_storage_covers_lane
#print axioms metal_slots_disjoint_and_in_capacity
#print axioms native_reused_outcome_is_current
#print axioms native_collapse_uses_selected
#print axioms native_collapse_observed
#print axioms wide_target32_survives
#print axioms wide_late_projection_does_not_match_low_alias
#print axioms grid_typical_boundary
#print axioms legacy_narrow_33_selected_branch_and_alias
#print axioms admitted_targets_fit_state
#print axioms cuda_count_has_capacity
#print axioms cuda_32_33_boundary
#print axioms legacy_aliased_collapse_zero
end ShotOutcomeWidth
