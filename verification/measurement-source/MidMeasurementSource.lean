import ActualMidMeasurement
import ShotCountKey
import MetalRaceHash
import MidSamplingLaw

namespace MidMeasurement

theorem source_projection_bit (basis target : Nat) :
    sourcePartition basis target = (basis.testBit target).toNat ∧
      sourceCollapseBit basis target = (basis.testBit target).toNat := by
  have h : (basis >>> target) &&& 1 = (basis.testBit target).toNat := by
    rw [Nat.and_one_is_mod]
    unfold Nat.testBit
    rw [Nat.and_comm, Nat.and_one_is_mod]
    by_cases z : (basis >>> target) % 2 = 0
    · simp [z]
    · have one : (basis >>> target) % 2 = 1 := by omega
      simp [one]
  exact ⟨h, h⟩

theorem source_crossing (threshold cumulative : Rat) :
    sourceCrossing threshold cumulative = true ↔ threshold < cumulative := by
  simp [sourceCrossing]

theorem source_overtakes_none (reported : Nat) :
    sourceAbsent reported = firstStatus reported 6 := by
  rfl

theorem source_keeps_phase (projected selected : Nat) (re im scale : Rat) :
    (if sourceDead projected selected then (0, 0) else sourceScale re im scale) =
      (if projected = selected then (re * scale, im * scale) else (0, 0)) := by
  by_cases h : projected = selected <;> simp [sourceDead, sourceScale, h]

theorem source_result_word (selected candidates : Nat) (inRange : selected < candidates)
    (fits : candidates ≤ 2^32) :
    sourceSelected selected = selected := result_word selected candidates inRange fits

theorem source_both_ordered_projections (basis : Nat) (targets : List Nat) :
    foldPack (sourcePartition basis) targets 0 0 = Measurement.pack basis targets ∧
      foldPack (sourceCollapseBit basis) targets 0 0 = Measurement.pack basis targets := by
  have p : sourcePartition basis = fun target => (basis.testBit target).toNat :=
    funext fun target => (source_projection_bit basis target).1
  have c : sourceCollapseBit basis = fun target => (basis.testBit target).toNat :=
    funext fun target => (source_projection_bit basis target).2
  have h : packLoop basis targets 0 0 = Measurement.pack basis targets := by
    simpa using packLoop_eq basis targets 0 0
  rw [p, c]
  exact ⟨h, h⟩

-- Connect the generated word width, both ordered projection loops, and the
-- component writes. Scale here is interpreted in exact arithmetic; this is
-- not a bound for fma, sqrt, division, or FTZ.
theorem source_selection_to_projection (basis selected : Nat) (targets : List Nat)
    (fits : 2^targets.length ≤ 2^32) (valid : selected < 2^targets.length)
    (re im scale : Rat) :
    let outcome := sourceSelected selected
    let projected := foldPack (sourceCollapseBit basis) targets 0 0
    outcome = selected ∧
      (if sourceDead projected outcome then (0, 0) else sourceScale re im scale) =
      (if Measurement.pack basis targets = selected then (re * scale, im * scale) else (0, 0)) := by
  dsimp only
  rw [source_result_word selected _ valid fits, (source_both_ordered_projections basis targets).2]
  exact ⟨rfl, source_keeps_phase _ _ _ _ _⟩

theorem source_status (codes : List Nat) :
    sourceMetalOk (codes.foldl sourceMetalStatus 0) = true ↔
      ∀ code ∈ codes, sourceCudaOk code = true := by
  have eq : sourceMetalStatus = firstStatus := by
    funext old code
    by_cases o : old = 0 <;> by_cases n : code = 0 <;> simp [sourceMetalStatus, firstStatus, o, n]
  rw [eq]
  simp only [sourceMetalOk, sourceCudaOk, decide_eq_true_eq]
  simpa using reported_success_iff codes 0

-- The count arithmetic does not depend on whether grouping occurred in
-- device rows (Metal) or host rows (CUDA). This is about the extracted
-- increment's meaning; matching and row-allocation assumptions are separate.
theorem source_counter_carry (low high : Nat) (lo : low < 2^32) (hi : high < 2^32)
    (before : low + 2^32 * high < 2^64 - 1) :
    let next := sourceMetalCounter low high
    next.1 + 2^32 * next.2 = sourceCudaCounter (low + 2^32 * high) := by
  dsimp only [sourceMetalCounter, sourceCudaCounter]
  by_cases carry : low + 1 < 2^32
  · rw [Nat.mod_eq_of_lt carry, ite_eq_right (by omega : low + 1 ≠ 0)]
    omega
  · have lowFull : low + 1 = 2^32 := by omega
    have highRoom : high + 1 < 2^32 := by omega
    rw [lowFull, Nat.mod_self, ite_eq_left rfl, Nat.mod_eq_of_lt highRoom]
    omega

theorem source_cuda_wire (words : List Nat) (index lo hi : Nat)
    (loFits : lo < 2^32) (absent : words[index + 1]? = none) :
    sourceCudaHigh words index = 0 ∧
    sourceCudaJoin lo hi = wireJoin lo hi ∧
    sourceCudaJoin lo hi = lo + 2^32 * hi := by
  have wire : sourceCudaJoin lo hi = wireJoin lo hi := rfl
  exact ⟨by simp [sourceCudaHigh, absent], wire, wire.trans (MetalWire.word_is_exact lo hi loFits)⟩

-- Abstract the indexed loop only after assuming valid, equally wide rows
-- and that the two buffer views denote the intended row words.
theorem source_metal_equal_rows (prior candidate : List Nat) (sameWidth : prior.length = candidate.length) :
    ((prior.zip candidate).all fun (a,b) => !sourceMetalWordMismatch a b) = true ↔ prior = candidate := by
  induction prior generalizing candidate with
  | nil => cases candidate <;> simp_all
  | cons a as ih =>
    cases candidate with
    | nil => simp at sameWidth
    | cons b bs =>
      simp only [List.length_cons, Nat.add_right_cancel_iff] at sameWidth
      simp only [List.zip_cons_cons, List.all_cons, Bool.and_eq_true, ih _ sameWidth, List.cons.injEq]
      simp [sourceMetalWordMismatch]

-- The decoded successful update, using the compared words in row order.
-- Allocation, payload validation, and the unexecuted failure stores are not
-- implemented by this model. Reusing ShotHistogram.record interprets a
-- missing comparison as appending a count of one.
def sourceMetalRow (key : List Nat) : List (List Nat × Nat) → List (List Nat × Nat)
  | [] => [(key, 1)]
  | (prior, count) :: tail =>
    if ((prior.zip key).all fun (a,b) => !sourceMetalWordMismatch a b) then
      let (lo, hi) := sourceMetalCounter (count % 2^32) (count / 2^32)
      (prior, lo + 2^32 * hi) :: tail
    else (prior, count) :: sourceMetalRow key tail

theorem source_metal_row (key : List Nat) (rows : List (List Nat × Nat))
    (width : ∀ row ∈ rows, row.1.length = key.length)
    (room : (rows.map Prod.snd).sum < 2^64-1) :
    sourceMetalRow key rows = ShotHistogram.record key rows := by
  induction rows with
  | nil => rfl
  | cons row tail ih =>
    obtain ⟨prior, count⟩ := row
    have w := width (prior,count) (by simp)
    have dec : ((prior.zip key).all fun (a,b) => !sourceMetalWordMismatch a b) =
        decide (prior = key) := by
      apply Bool.eq_iff_iff.mpr
      exact (source_metal_equal_rows prior key w).trans (Iff.of_eq decide_eq_true_eq.symm)
    have total : count + (tail.map Prod.snd).sum < 2^64-1 := room
    by_cases eq : prior = key
    · have hi : count / 2^32 < 2^32 := (Nat.div_lt_iff_lt_mul (by decide)).mpr (by omega)
      have lo : count % 2^32 < 2^32 := Nat.mod_lt _ (by decide)
      have join : count % 2^32 + 2^32 * (count / 2^32) = count := Nat.mod_add_div _ _
      have step := source_counter_carry _ _ lo hi (by rw [join]; omega)
      rw [sourceMetalRow, ShotHistogram.record, dec]
      simp only [eq, decide_true, ↓reduceIte]
      simpa [join, sourceCudaCounter] using congrArg (fun n => (key, n) :: tail) step
    · rw [sourceMetalRow, ShotHistogram.record, dec]
      simp only [eq, decide_false, Bool.false_eq_true, ↓reduceIte]
      rw [ih (fun row hr => width row (by simp [hr])) (by omega)]

theorem source_metal_rows (keys : List (List Nat)) (wordCount : Nat)
    (width : ∀ key ∈ keys, key.length = wordCount) (limit : keys.length ≤ 2^64-1) :
    keys.foldl (fun rows key => sourceMetalRow key rows) [] = ShotHistogram.aggregate keys := by
  have loop (todo : List (List Nat)) (rows : List (List Nat × Nat))
      (validTodo : ∀ key ∈ todo, key.length = wordCount)
      (validRows : ∀ row ∈ rows, row.1.length = wordCount)
      (limit : (rows.map Prod.snd).sum + todo.length ≤ 2^64-1) :
      todo.foldl (fun rs key => sourceMetalRow key rs) rows =
        todo.foldl (fun rs key => ShotHistogram.record key rs) rows := by
    induction todo generalizing rows with
    | nil => rfl
    | cons key tail ih =>
      have wider : ∀ row ∈ rows, row.1.length = key.length := fun row hr =>
        (validRows row hr).trans (validTodo key (by simp)).symm
      rw [List.foldl_cons, List.foldl_cons, source_metal_row key rows wider (by simp at limit; omega)]
      apply ih
      · intro k h
        exact validTodo k (by simp [h])
      · intro r hr
        have known := (ShotHistogram.record_has_key key r.1 rows).mp (List.mem_map_of_mem hr)
        rcases known with eq | old
        · exact eq ▸ validTodo key (by simp)
        · obtain ⟨row, h, eq⟩ := List.mem_map.mp old
          exact eq ▸ validRows row h
      · rw [ShotHistogram.total_record]
        simp at limit
        omega
  exact loop keys [] width (by simp) (by simpa using limit)

def sourceCudaRow (key : List Nat) : List (List Nat × Nat) → List (List Nat × Nat)
  | [] => [(key, 1)]
  | (prior, count) :: tail =>
    if prior = key then (prior, sourceCudaCounter count) :: tail
    else (prior, count) :: sourceCudaRow key tail

theorem source_cuda_row (key : List Nat) (rows : List (List Nat × Nat)) :
    sourceCudaRow key rows = ShotHistogram.record key rows := by
  induction rows with
  | nil => rfl
  | cons row tail ih =>
    obtain ⟨prior, count⟩ := row
    by_cases eq : prior = key <;> simp [sourceCudaRow, ShotHistogram.record, eq, sourceCudaCounter, ih]

theorem source_shot_tables (keys : List (List Nat)) (wordCount : Nat)
    (validShape : ∀ key ∈ keys, key.length = wordCount)
    (size : keys.length ≤ 2^64-1) :
    keys.foldl (fun rows key => sourceMetalRow key rows) [] =
      keys.foldl (fun rows key => sourceCudaRow key rows) [] := by
  rw [source_metal_rows keys wordCount validShape size]
  have step : (fun rows key => sourceCudaRow key rows) = fun rows key => ShotHistogram.record key rows :=
    funext fun rows => funext fun key => source_cuda_row key rows
  rw [step]
  rfl

theorem public_shot_histogram (codes : List Nat) (words : List (List Nat))
    (width : Nat) (len : words.length = codes.length)
    (valid : ∀ row ∈ words, row.length = width ∧ ∀ word ∈ row, word < 2^64)
    (accepted : sourceMetalOk (codes.foldl sourceMetalStatus 0) = true) :
    let rows := ShotHistogram.aggregate words
    (∀ code ∈ codes, sourceCudaOk code = true) ∧
    (rows.map Prod.snd).sum = codes.length ∧
    (rows.map (fun row => sourceKey 0 0 row.1)).Nodup ∧
    ∀ key, ShotHistogram.lookup key rows = (words.filter (· = key)).length := by
  intro rows
  exact ⟨(source_status codes).mp accepted, (ShotHistogram.all_shots words).trans len,
    (by simpa [rows, List.map_map, Function.comp_def] using python_histogram_keys_unique words width valid), fun key => ShotHistogram.count_shots key words⟩

-- The QURI closure performs its input/seed checks before any actions
-- shown here. This checks the stage order from the real host call sites;
-- the code-generation and runtime dependency order remain separate.
theorem source_dispatch (shots : Nat) :
    sourceQuriActions shots = (if shots = 0 then [] else [.convert, .nativeRun]) ∧
      sourceMetalSteps = [.probability, .chooseAndWrite, .collapse] ∧
      sourceCudaSteps = sourceMetalSteps := ⟨rfl, rfl, rfl⟩

open MetalRaceHash in
private theorem source_mix_injective {x y : Lane} (h : sourceMix x = sourceMix y) : x = y := by
  change mix x = mix y at h
  simpa only [mix_inverse] using congrArg unmix h

open MetalRaceHash in
private theorem unstep {a b s d : Lane}
    (same : sourceMix (a ^^^ b ^^^ s) = sourceMix (a ^^^ d ^^^ s)) : b = d :=
  (BitVec.xor_right_inj a).mp ((BitVec.xor_left_inj s).mp (source_mix_injective same))

-- Fixing three coordinates prevents two codes agreeing when only the
-- fourth coordinate changes. This does not imply IID uniform draws:
-- the two seed halves together already exceed the result's bit width.
open MetalRaceHash in
theorem source_stream_one_lane (lo hi shot ordinal new : Lane) :
    (sourceStream lo hi shot ordinal = sourceStream lo hi shot new ↔ ordinal = new) ∧
    (sourceStream lo hi shot ordinal = sourceStream lo hi new ordinal ↔ shot = new) ∧
    (sourceStream lo hi shot ordinal = sourceStream lo new shot ordinal ↔ hi = new) ∧
    (sourceStream lo hi shot ordinal = sourceStream new hi shot ordinal ↔ lo = new) := by
  unfold sourceStream
  refine ⟨⟨unstep, by rintro rfl; rfl⟩,
    ⟨?_, by rintro rfl; rfl⟩, ⟨?_, by rintro rfl; rfl⟩, ⟨?_, by rintro rfl; rfl⟩⟩
  · intro eq
    exact unstep (source_mix_injective eq |> (BitVec.xor_left_inj _).mp |> (BitVec.xor_left_inj _).mp)
  · intro eq
    have q := source_mix_injective eq |> (BitVec.xor_left_inj _).mp |> (BitVec.xor_left_inj _).mp
    exact unstep (source_mix_injective q |> (BitVec.xor_left_inj _).mp |> (BitVec.xor_left_inj _).mp)
  · intro eq
    have q := source_mix_injective eq |> (BitVec.xor_left_inj _).mp |> (BitVec.xor_left_inj _).mp
    have q := source_mix_injective q |> (BitVec.xor_left_inj _).mp |> (BitVec.xor_left_inj _).mp
    have q := source_mix_injective q |> (BitVec.xor_left_inj _).mp |> (BitVec.xor_left_inj _).mp
    exact (BitVec.xor_left_inj _).mp (source_mix_injective q)

-- Coefficients 2^-24 and 2^-32 checked at the live source and emitted
-- draw operations are in the ratio 256:1. This is the exact tick *before*
-- the audited nearest rounding and upper-edge clamp.
theorem source_ticks (raw : Nat) : sourceRawTicks raw = raw := by
  unfold sourceRawTicks
  rw [Nat.shiftRight_eq_div_pow, show (255 : Nat) = 2^8 - 1 by decide,
    Nat.and_two_pow_sub_one_eq_mod]
  change MidSamplingLaw.wordDraw raw = raw
  exact MidSamplingLaw.wordDraw_exact raw

-- Replacing one seed word traverses each raw tick exactly once, for a
-- fixed shot, ordinal, other word and entering state. In particular this
-- counts either branch predicate across the grid; it does not sample or
-- assume independence between shots.
def SeedGrid (stream : BitVec 32 → BitVec 32 → BitVec 32 → BitVec 32 → BitVec 32) : Prop :=
    ∀ (lo hi shot ordinal : BitVec 32) (hit : Nat → Bool),
    MidSamplingLaw.gridCount MidSamplingLaw.rngSize
      (fun q => hit (stream (BitVec.ofNat 32 q) hi shot ordinal).toNat) =
        MidSamplingLaw.gridCount MidSamplingLaw.rngSize hit ∧
    MidSamplingLaw.gridCount MidSamplingLaw.rngSize
      (fun q => hit (stream lo (BitVec.ofNat 32 q) shot ordinal).toNat) =
        MidSamplingLaw.gridCount MidSamplingLaw.rngSize hit

theorem source_seed_grid_count_of_eq (stream : BitVec 32 → BitVec 32 → BitVec 32 →
    BitVec 32 → BitVec 32) (actual : stream = sourceStream) : SeedGrid stream := by
  intro lo hi shot ordinal hit
  subst stream
  constructor <;> apply MidSamplingLaw.gridCount_reindex
  · intro n _
    exact BitVec.isLt _
  · intro a b aIn bIn eq
    change a < 2^32 at aIn
    change b < 2^32 at bIn
    have words := (source_stream_one_lane
      (BitVec.ofNat 32 a) hi shot ordinal (BitVec.ofNat 32 b)).2.2.2.mp
      (BitVec.eq_of_toNat_eq eq)
    simpa only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt aIn, Nat.mod_eq_of_lt bIn] using
      congrArg BitVec.toNat words
  · intro n _
    exact BitVec.isLt _
  · intro a b aIn bIn eq
    change a < 2^32 at aIn
    change b < 2^32 at bIn
    have words := (source_stream_one_lane
      lo (BitVec.ofNat 32 a) shot ordinal (BitVec.ofNat 32 b)).2.2.1.mp
      (BitVec.eq_of_toNat_eq eq)
    simpa only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt aIn, Nat.mod_eq_of_lt bIn] using
      congrArg BitVec.toNat words

-- Bit refinement follows the existing CPU writeLimb_bit argument, using
-- the extracted GPU clear-then-set operation in a 32-bit word.
theorem source_write_word_bit (old : BitVec 32) (offset j : Nat) (valid : j < 32) (on : Bool) :
    (sourceWriteWord old offset on).getLsbD j =
      if offset = j then on else old.getLsbD j := by
  have maskBit : (((1 : BitVec 32) <<< offset).getLsbD j) = decide (offset = j) := by
    rw [BitVec.getLsbD_shiftLeft]
    by_cases eq : offset = j
    · subst j
      simp [valid]
    · have off : ¬(offset ≤ j ∧ j - offset = 0) := by omega
      rw [decide_eq_false eq]
      by_cases lower : offset ≤ j <;> simp_all
  have ones : (0xffffffff : BitVec 32).getLsbD j = true := by
    rw [show (0xffffffff : BitVec 32) = BitVec.allOnes 32 by decide]
    simp only [BitVec.getLsbD_allOnes, valid, decide_true]
  unfold sourceWriteWord
  cases on <;>
    simp only [Bool.false_eq_true, ↓reduceIte, BitVec.getLsbD_or, BitVec.getLsbD_and,
      BitVec.getLsbD_xor, maskBit, ones] <;> by_cases eq : offset = j <;> simp [eq]

def wordBit (words : List (BitVec 32)) (i : Nat) : Bool :=
  (words[i / 32]?.getD 0).getLsbD (i % 32)

def writeRegister (words : List (BitVec 32)) (write : Nat × Bool) : List (BitVec 32) :=
  let (word, bit) := sourceWriterIndex 0 0 write.1
  words.set word (sourceWriteWord (words[word]?.getD 0) bit write.2)

theorem writeRegister_bit (words : List (BitVec 32)) (write : Nat × Bool) (q : Nat)
    (fits : write.1 / 32 < words.length) :
    wordBit (writeRegister words write) q = if write.1 = q then write.2 else wordBit words q := by
  unfold wordBit writeRegister sourceWriterIndex
  simp only [Nat.zero_mul, Nat.zero_add]
  by_cases sameWord : write.1 / 32 = q / 32
  · have hi : q / 32 < words.length := sameWord ▸ fits
    have rem : write.1 % 32 = q % 32 ↔ write.1 = q := by omega
    simp only [List.getElem?_set, sameWord, hi, ↓reduceIte, Option.getD_some]
    rw [source_write_word_bit _ _ _ (Nat.mod_lt _ (by decide : 0 < 32))]
    simp only [rem]
  · have ne : write.1 ≠ q := fun h => sameWord (congrArg (· / 32) h)
    simp [sameWord, ne]

theorem gpu_last_write (writes : List (Nat × Bool)) (words : List (BitVec 32)) (q : Nat)
    (fits : ∀ dest ∈ writes, dest.1 / 32 < words.length) :
    wordBit (writes.foldl writeRegister words) q =
      Measurement.applyClassicalWrites (wordBit words) writes q := by
  induction writes generalizing words with
  | nil => rfl
  | cons w ws ih =>
    have same : (writeRegister words w).length = words.length := by
      simp [writeRegister, sourceWriterIndex]
    have tail : ∀ dest ∈ ws, dest.1 / 32 < (writeRegister words w).length :=
      fun dest hd => same.symm ▸ fits dest (by simp [hd])
    rw [List.foldl_cons, ih _ tail]
    have one : wordBit (writeRegister words w) =
        fun i => if w.1 == i then w.2 else wordBit words i := by
      funext i
      simpa using writeRegister_bit words w i (fits w (by simp))
    rw [one]
    rfl

theorem source_bit_matches_selection (selected slot : Nat) :
    sourceSetBit selected slot = selected.testBit slot := by
  unfold sourceSetBit Nat.testBit
  rw [Nat.and_comm]

def shotWrites (measurements : List (Nat × List Nat)) : List (Nat × Bool) :=
  measurements.flatMap fun (selected, cbits) =>
    cbits.zipIdx.map fun (dest, slot) => (dest, sourceSetBit selected slot)

theorem measured_last_bit (measurements : List (Nat × List Nat))
    (words : List (BitVec 32)) (q : Nat)
    (fits : ∀ dest ∈ shotWrites measurements, dest.1 / 32 < words.length) :
    let writes := shotWrites measurements
    wordBit (writes.foldl writeRegister words) q =
      ((writes.reverse.find? (fun w => w.1 == q)).map Prod.snd).getD (wordBit words q) := by
  dsimp only
  rw [gpu_last_write _ _ _ fits, Measurement.classical_last_write_wins]

#print axioms source_projection_bit
#print axioms source_crossing
#print axioms source_overtakes_none
#print axioms source_keeps_phase
#print axioms source_result_word
#print axioms source_selection_to_projection
#print axioms source_status
#print axioms source_counter_carry
#print axioms source_cuda_wire
#print axioms source_metal_equal_rows
#print axioms source_metal_row
#print axioms source_metal_rows
#print axioms source_shot_tables
#print axioms public_shot_histogram
#print axioms source_stream_one_lane
#print axioms source_seed_grid_count_of_eq
#print axioms source_ticks
#print axioms source_dispatch
#print axioms gpu_last_write
#print axioms source_bit_matches_selection
#print axioms measured_last_bit
end MidMeasurement
