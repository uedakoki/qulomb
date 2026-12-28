import CpuShotTrace
import ActualAccumulator
import ScanMathConnection
import WriterProof

namespace CpuMultiTarget

open CpuShotTrace FloatingCDF Aeneas Aeneas.Std
open QulombScan.simulator.cpu.measurement

-- Stored binary64 values are decoded in common dyadic units. The per-cell
-- multiply/add, the per-bin +=, and the compensated total are distinct.
def binWeight (round : Int → Int) (weight : A → Int) (targets : List Nat)
    (outcome : Nat) (state : List (Nat × A)) : Int :=
  (state.filter fun p => Measurement.pack p.1 targets == outcome).foldl
    (fun sum p => round (sum + weight p.2)) 0

-- The live loop visits basis addresses once in increasing order and updates
-- only the indexed bin. A fixed-bin view may filter the other iterations
-- without reassociating or changing the rounding of any addition.
def accumulate (round : Int → Int) (weight : A → Int) (targets : List Nat)
    (state : List (Nat × A)) (i : Nat) : Int :=
  state.foldl (fun table p k =>
    if Measurement.pack p.1 targets = k then round (table k + weight p.2) else table k)
    (fun _ => 0) i

theorem accumulated_bin (round : Int → Int) (weight : A → Int) (targets : List Nat)
    (state : List (Nat × A)) (i : Nat) :
    accumulate round weight targets state i = binWeight round weight targets i state := by
  suffices ∀ start : Nat → Int,
      state.foldl (fun table p k =>
        if Measurement.pack p.1 targets = k then round (table k + weight p.2) else table k) start i =
      (state.filter fun p => Measurement.pack p.1 targets == i).foldl
        (fun sum p => round (sum + weight p.2)) (start i) by
    exact this _
  induction state with
  | nil => intro; rfl
  | cons p rest ih =>
    intro start
    rw [List.foldl_cons, ih]
    by_cases eq : Measurement.pack p.1 targets = i <;> simp [eq]

def bins (round : Int → Int) (weight : A → Int) (targets : List Nat)
    (state : List (Nat × A)) : List Bin :=
  (List.range (2^targets.length)).map
    (fun i => ⟨0, binWeight round weight targets i state, 0, 0⟩)

-- The selector in this file reads only stored fields; no exact/ideal weights
-- or error radii are inferred from the represented bins.
theorem bins_get (round : Int → Int) (weight : A → Int) (targets : List Nat)
    (state : List (Nat × A)) (i : Nat) :
    (bins round weight targets state)[i]? =
      if i < 2^targets.length then some ⟨0, binWeight round weight targets i state, 0, 0⟩
      else none := by
  simp [bins]
  split <;> simp_all

-- Finite ordinary addition of nonnegative represented operands neither
-- creates positive mass from zero nor erases a positive operand. The premise
-- is on each reached machine addition, not the collapse or selector result.
def Addition (round : Int → Int) : Prop :=
  ∀ s w, 0 ≤ s → 0 ≤ w → 0 ≤ round (s+w) ∧ (0 < round (s+w) ↔ 0 < s ∨ 0 < w)

private theorem fold_positive (round : Int → Int) (add : Addition round)
    (xs : List (Nat × A)) (weight : A → Int) (nonneg : ∀ a, 0 ≤ weight a)
    (acc : Int) (valid : 0 ≤ acc) :
    0 < xs.foldl (fun s p => round (s + weight p.2)) acc ↔
      0 < acc ∨ ∃ p ∈ xs, 0 < weight p.2 := by
  induction xs generalizing acc with
  | nil => simp
  | cons p ps ih =>
    have step := add acc (weight p.2) valid (nonneg p.2)
    rw [List.foldl_cons, ih _ step.1, step.2]
    simp only [List.mem_cons]
    constructor
    · rintro ((h | h) | ⟨q, hq, hw⟩)
      · exact Or.inl h
      · exact Or.inr ⟨p, Or.inl rfl, h⟩
      · exact Or.inr ⟨q, Or.inr hq, hw⟩
    · rintro (h | ⟨q, rfl | hq, hw⟩)
      · exact Or.inl (Or.inl h)
      · exact Or.inl (Or.inr hw)
      · exact Or.inr ⟨q, hq, hw⟩

theorem bin_positive (round : Int → Int) (add : Addition round) (weight : A → Int)
    (nonneg : ∀ a, 0 ≤ weight a) (targets : List Nat) (i : Nat)
    (state : List (Nat × A)) :
    0 < binWeight round weight targets i state ↔
      ∃ p ∈ state, Measurement.pack p.1 targets = i ∧ 0 < weight p.2 := by
  rw [binWeight, fold_positive round add _ weight nonneg _ (by decide)]
  simp only [lt_irrefl, false_or, List.mem_filter, beq_iff_eq]
  constructor
  · rintro ⟨p, ⟨hp, eq⟩, pos⟩
    exact ⟨p, hp, eq, pos⟩
  · rintro ⟨p, hp, eq, pos⟩
    exact ⟨p, ⟨hp, eq⟩, pos⟩

theorem pack_fits (basis : Nat) (targets : List Nat) :
    Measurement.pack basis targets < 2^targets.length := by
  induction targets with
  | nil => simp [Measurement.pack]
  | cons q rest ih =>
    cases h : basis.testBit q <;>
      simp only [Measurement.pack, h, Bool.toNat_false, Bool.toNat_true,
        List.length_cons, Nat.pow_succ] <;> omega

private theorem same_bits (a b : Nat) (targets : List Nat) :
    Measurement.pack a targets = Measurement.pack b targets ↔
      ∀ q ∈ targets, a.testBit q = b.testBit q := by
  constructor
  · intro eq q h
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp h
    simpa only [Measurement.packed_bit a targets i hi, Measurement.packed_bit b targets i hi]
      using congrArg (fun x => Nat.testBit x i) eq
  · intro bits
    induction targets with
    | nil => rfl
    | cons q qs ih =>
      simp only [Measurement.pack, bits q (by simp), ih (fun p hp => bits p (by simp [hp]))]

theorem same_projection (targets replay : List Nat)
    (same : ∀ q, q ∈ targets ↔ q ∈ replay) (a b : Nat) :
    Measurement.pack a targets = Measurement.pack b targets ↔
      Measurement.pack a replay = Measurement.pack b replay := by
  rw [same_bits, same_bits]
  exact ⟨fun f q h => f q ((same q).mpr h), fun f q h => f q ((same q).mp h)⟩

def collapse (zero : A) (scale : A → A) (targets : List Nat) (outcome : Nat) :
    List (Nat × A) → List (Nat × A) :=
  List.map fun (basis, a) =>
    (basis, if Measurement.pack basis targets = outcome then scale a else zero)

-- Remapping changes the packed integer, not which physical basis states
-- survive. Underflow may erase components, but must not erase every one.
theorem replay_bin_positive (round : Int → Int) (add : Addition round) (weight : A → Int)
    (nonneg : ∀ a, 0 ≤ weight a) (zero : A) (hz : weight zero = 0) (scale : A → A)
    (targets replay : List Nat) (same : ∀ q, q ∈ targets ↔ q ∈ replay)
    (state : List (Nat × A)) (basis : Nat) (a : A) (survivor : (basis, a) ∈ state)
    (positive : 0 < weight (scale a)) (i : Nat) :
    0 < binWeight round weight replay i (collapse zero scale targets (Measurement.pack basis targets) state) ↔
      i = Measurement.pack basis replay := by
  rw [bin_positive round add weight nonneg]
  constructor
  · rintro ⟨p, hp, dest, w⟩
    unfold collapse at hp
    obtain ⟨⟨b, v⟩, _, rfl⟩ := List.mem_map.mp hp
    dsimp only at dest w
    by_cases eq : Measurement.pack b targets = Measurement.pack basis targets
    · exact dest.symm.trans ((same_projection targets replay same b basis).mp eq)
    · simp [eq, hz] at w
  · intro eq
    subst i
    exact ⟨(basis, scale a), List.mem_map.mpr ⟨(basis, a), survivor, by simp⟩, rfl, positive⟩

-- The integer model consumes the actual compensator, rather than using the
-- unrounded sum of represented weights or normalizing them to one.
def threshold (round : Int → Int) (roundProduct : Rat → Int) (seed : Cursor) (bs : List Bin) : Int :=
  let input := bs.map fun b => (⟨0, b.stored, 0, 0, 0, 0⟩ : Accumulation.Contribution)
  let storedTotal := Accumulation.sourceFinish round
    (input.foldl (Accumulation.sourceStep round) ⟨0, 0⟩)
  roundProduct (sourceThreshold ((sourceTick seed : Rat) / 2^53) storedTotal)

def pick (round : Int → Int) (roundProduct : Rat → Int) (seed : Cursor) (bs : List Bin) : Option Nat :=
  selectStored round bs (threshold round roundProduct seed bs)

theorem generated_pick {G : Type} (inst : core.ops.function.FnMut Int G (Option Bool))
    (decode : G → Int) (round : Int → Int) (roundProduct : Rat → Int)
    (leaf : ∀ s g, inst.call_mut s g = .ok (SourceScan.fpAction round s (decode g)))
    (weights : Slice G) (seed : Cursor) (bs : List Bin)
    (stored : weights.val.map decode = bs.map Bin.stored) :
    scan_distribution inst weights (threshold round roundProduct seed bs)
      ⦃ out => out.1.map (fun (i : Usize) => i.val) = pick round roundProduct seed bs ⦄ :=
  SourceScan.generated_scan_on_bins inst round decode leaf weights _ bs stored

theorem pick_support (round : Int → Int) (roundProduct : Rat → Int) (seed : Cursor) (bs : List Bin)
    (outcome : Nat) (picked : pick round roundProduct seed bs = some outcome) :
    ∃ b, bs[outcome]? = some b ∧ 0 < b.stored :=
  by
    unfold pick selectStored at picked
    cases hf : firstStored round bs (threshold round roundProduct seed bs) with
    | none => exact lastSupported_support bs (by simpa [hf] using picked)
    | some i =>
      have eq : i = outcome := by simpa [hf] using picked
      subst i
      exact firstStored_support round bs _ hf

theorem pick_exists (round : Int → Int) (roundProduct : Rat → Int) (seed : Cursor)
    (bs : List Bin) (positive : ∃ b ∈ bs, 0 < b.stored) :
    ∃ i, pick round roundProduct seed bs = some i := by
  obtain ⟨last, fallback⟩ := lastSupported_exists bs positive
  unfold pick selectStored
  cases h : firstStored round bs (threshold round roundProduct seed bs) with
  | none => exact ⟨last, by simp [fallback]⟩
  | some i => exact ⟨i, by simp⟩

-- The new positions are obtained from the same target's old position, not
-- by sorting descriptors or keeping the old packed integer.
def reorder (first : List Nat) (outcome : Nat) : List Nat → Nat
  | [] => 0
  | q :: rest => (outcome.testBit (first.idxOf q)).toNat + 2 * reorder first outcome rest

theorem reorder_pack (first replay : List Nat) (fits : ∀ q ∈ replay, q ∈ first) (basis : Nat) :
    reorder first (Measurement.pack basis first) replay = Measurement.pack basis replay := by
  induction replay with
  | nil => rfl
  | cons q rest ih =>
    have member := fits q (by simp)
    have pos := List.idxOf_lt_length_of_mem member
    rw [reorder, Measurement.packed_bit _ _ _ pos, List.getElem_idxOf,
      ih (fun t ht => fits t (by simp [ht])), Measurement.pack]

open QulombM011.M011 in
def keyAfter (key : Key) (cbits : List Nat) (outcome : Nat) : Key :=
  (cbits.zipIdx.foldl
    (fun k p => PackedBitBridge.writeOne k (p.1, outcome.testBit p.2))
    (key.map (BitVec.ofNat 64))).map BitVec.toNat

open QulombM011 QulombM011.M011 in
theorem generated_write_key (initial : Slice U64) (cbits : Slice Usize) (outcome : Usize)
    (width : cbits.val.length < Usize.numBits)
    (fits : ∀ c ∈ cbits.val, c.val / 64 < initial.val.length) :
    QulombM011.simulator.cpu.measurement.write_measurement_outcome initial cbits outcome
      ⦃ out => out.1 = .Ok () ∧ (payload out.2).map BitVec.toNat =
        keyAfter ((payload initial).map BitVec.toNat) (cbits.val.map (·.val)) outcome.val ⦄ := by
  unfold QulombM011.simulator.cpu.measurement.write_measurement_outcome
  apply WP.spec_mono (writer_generated_loop_prefix cbits outcome initial initial 0#usize width fits
    (by simp) rfl (by simp))
  rintro out ⟨ok, _, data⟩
  refine ⟨ok, ?_⟩
  rw [data]
  simp [keyAfter, encodedWrites, List.zipIdx_map, List.foldl_map, Function.comp_def]

theorem keyAfter_length (key : Key) (cbits : List Nat) (outcome : Nat) :
    (keyAfter key cbits outcome).length = key.length := by
  simp only [keyAfter, List.length_map]
  suffices ∀ entries : List (Nat × Nat), ∀ k : List (BitVec 64),
      (entries.foldl (fun acc p => PackedBitBridge.writeOne acc (p.1, outcome.testBit p.2)) k).length =
        k.length by
    rw [this, List.length_map]
  intro entries
  induction entries with
  | nil => simp
  | cons p rest ih => intro k; rw [List.foldl_cons, ih]; simp [PackedBitBridge.writeOne]

def predictKey (width : Nat) (firstDest replayDest first replay : List Nat) (outcome : Nat) : Key :=
  let written := keyAfter (List.replicate width 0) firstDest outcome
  keyAfter written replayDest (reorder first outcome replay)

theorem predictKey_shape (width : Nat) (firstDest replayDest first replay : List Nat) (outcome : Nat) :
    let key := predictKey width firstDest replayDest first replay outcome
    key.length = width ∧ ∀ limb ∈ key, limb < 2^64 := by
  intro key
  constructor
  · simp [key, predictKey, keyAfter_length]
  · intro limb h
    unfold key predictKey keyAfter at h
    obtain ⟨w, _, rfl⟩ := List.mem_map.mp h
    exact w.isLt


theorem replay_pick (round : Int → Int) (add : Addition round) (weight : A → Int)
    (nonneg : ∀ a, 0 ≤ weight a) (zero : A) (hz : weight zero = 0) (scale : A → A)
    (targets replay : List Nat) (same : ∀ q, q ∈ targets ↔ q ∈ replay)
    (state : List (Nat × A)) (basis : Nat) (a : A) (survivor : (basis, a) ∈ state)
    (positive : 0 < weight (scale a)) (seed : Cursor) (roundProduct : Rat → Int) :
    let replayed := Measurement.pack basis replay
    let bs := bins round weight replay (collapse zero scale targets (Measurement.pack basis targets) state)
    pick round roundProduct seed bs = some replayed := by
  intro replayed bs
  have support := replay_bin_positive round add weight nonneg zero hz scale targets replay same
    state basis a survivor positive
  apply unique_supported_scan
  · refine ⟨⟨0, binWeight round weight replay replayed
        (collapse zero scale targets (Measurement.pack basis targets) state), 0, 0⟩, ?_, ?_⟩
    · simp [bs, bins_get, replayed, pack_fits]
    · exact (support replayed).mpr rfl
  · intro i b hi hp
    change (bins round weight replay
      (collapse zero scale targets (Measurement.pack basis targets) state))[i]? = some b at hi
    rw [bins_get] at hi
    split at hi
    · cases hi
      exact (support i).mp hp
    · contradiction

-- The exposed callback equality is precisely the seam still interpreted
-- outside Lean: the compiled CPU planes, binary64 operations, valid scratch /
-- totals, and a successful generated_scan result are connected to Ops.select.
-- It does not mention a chosen literal branch or how the controller continues.
def Selects (ops : Ops G (List (Nat × A)) E) (round : Int → Int) (weight : A → Int)
    (roundProduct : Rat → Int) (state : List (Nat × A)) (targets : List Nat) : Prop :=
  ∀ seed i, pick round roundProduct seed (bins round weight targets state) = some i →
    ops.select state targets seed = .ok (i, sourceAdvance seed)

def circuit (prepare : List G) (first replay firstDest replayDest : List Nat) : List (Command G) :=
  prepare.map Command.gate ++ [.measure first firstDest, .measure replay replayDest]

private theorem commands_after_gates (ops : Ops G A E) (prepare : List G)
    (initial state : A) (key : Key) (seed : Cursor) (rest : List (Command G))
    (prepared : prepare.foldlM ops.gate initial = .ok state) :
    commands ops initial key seed (prepare.map Command.gate ++ rest) =
      commands ops state key seed rest := by
  induction prepare generalizing initial with
  | nil =>
    change Except.ok initial = Except.ok state at prepared
    cases prepared
    rfl
  | cons g gs ih =>
    cases step : ops.gate initial g with
    | error e =>
      simp only [List.foldlM_cons, step] at prepared
      change Except.error e = Except.ok state at prepared
      contradiction
    | ok after =>
      simp only [List.foldlM_cons, step] at prepared
      simp only [List.map_cons, List.cons_append, commands, step, Except.bind]
      exact ih after prepared

theorem next_reordered (ops : Ops G (List (Nat × A)) E)
    (round : Int → Int) (roundProduct : Rat → Int) (weight : A → Int)
    (add : Addition round) (nonneg : ∀ a, 0 ≤ weight a) (zero : A) (hz : weight zero = 0)
    (scale : A → A) (prepare : List G) (initial state : List (Nat × A))
    (first replay firstDest replayDest : List Nat) (same : ∀ q, q ∈ first ↔ q ∈ replay)
    (width : Nat) (seed : Cursor) (basis : Nat) (a : A) (survivor : (basis, a) ∈ state)
    (positive : 0 < weight (scale a))
    (firstChoice : pick round roundProduct seed (bins round weight first state) =
      some (Measurement.pack basis first))
    (words : ops.newWords = .ok (List.replicate width 0))
    (allocate : ops.newState = .ok initial) (gate : prepare.foldlM ops.gate initial = .ok state)
    (selectFirst : Selects ops round weight roundProduct state first)
    (collapseFirst : ops.collapse state first (Measurement.pack basis first) =
      .ok (collapse zero scale first (Measurement.pack basis first) state))
    (selectReplay : Selects ops round weight roundProduct
      (collapse zero scale first (Measurement.pack basis first) state) replay)
    (collapseReplay : ∃ output, ops.collapse
      (collapse zero scale first (Measurement.pack basis first) state) replay
      (Measurement.pack basis replay) = .ok output)
    (writeFirst : ops.write (List.replicate width 0) firstDest (Measurement.pack basis first) =
      .ok (keyAfter (List.replicate width 0) firstDest (Measurement.pack basis first)))
    (writeReplay :
      let before := keyAfter (List.replicate width 0) firstDest (Measurement.pack basis first)
      ops.write before replayDest (Measurement.pack basis replay) =
        .ok (keyAfter before replayDest (Measurement.pack basis replay))) :
    next ops (circuit prepare first replay firstDest replayDest) seed =
      .ok (predictKey width firstDest replayDest first replay (Measurement.pack basis first),
        sourceAdvance (sourceAdvance seed)) := by
  obtain ⟨output, projected⟩ := collapseReplay
  have again := replay_pick round add weight nonneg zero hz scale first replay same
    state basis a survivor positive (sourceAdvance seed) roundProduct
  have hfirst := selectFirst seed _ firstChoice
  have hreplay := selectReplay (sourceAdvance seed) _ again
  simp only [next, words, allocate, circuit, Except.bind,
    commands_after_gates ops prepare initial state _ _ _ gate, commands, hfirst, hreplay,
    collapseFirst, projected, writeFirst, writeReplay, predictKey, reorder_pack first replay
      (fun q h => (same q).mpr h) basis]

-- A seed is never reset between shots, including at the deterministic
-- second draw; each handoff skips exactly the two executed measurements.
def keys (key : Cursor → Key) : Nat → Cursor → List Key
  | 0, _ => []
  | n+1, seed => key seed :: keys key n (sourceAdvance (sourceAdvance seed))

theorem public_reordered_counts (ops : Ops G A E) (gates : List (Command G))
    (shots width : Nat) (seed : Cursor) (key : Cursor → Key)
    (one : ∀ s, next ops gates s = .ok (key s, sourceAdvance (sourceAdvance s)))
    (shape : ∀ s, (key s).length = width ∧ ∀ limb ∈ key s, limb < 2^64)
    (commit : ∀ prior s, prior.length < shots → (∀ k ∈ prior, ∃ old, k = key old) →
      ops.commit (ShotHistogram.aggregate prior) (key s) = .ok ())
    (validate : ops.validate (ShotHistogram.aggregate (keys key shots seed)) = .ok ()) :
    (run ops gates shots [] seed).map (List.map ActualHistogram.encodeRow) =
      .ok (ShotHistogram.aggregate ((keys key shots seed).map (sourceKey 0 0))) := by
  have trace (n : Nat) (prior : List Key) (s : Cursor) (room : prior.length + n ≤ shots)
      (seen : ∀ k ∈ prior, ∃ old, k = key old) :
      ∃ final, Complete ops gates (ShotHistogram.aggregate prior) s (keys key n s) final := by
    induction n generalizing prior s with
    | zero => exact ⟨s, .done⟩
    | succ n ih =>
      obtain ⟨final, rest⟩ := ih (prior ++ [key s])
        (sourceAdvance (sourceAdvance s)) (by simp; omega) (by
          intro k h
          rcases List.mem_append.mp h with priorMem | last
          · exact seen k priorMem
          · exact ⟨s, by simpa using last⟩)
      have data : ShotHistogram.aggregate (prior ++ [key s]) =
        ShotHistogram.record (key s) (ShotHistogram.aggregate prior) := by
        simp [ShotHistogram.aggregate, List.foldl_append]
      rw [data] at rest
      exact ⟨final, .step (one s) (commit prior s (by omega) seen) rest⟩
  have len (n : Nat) (s : Cursor) : (keys key n s).length = n := by
    induction n generalizing s with
    | zero => rfl
    | succ n ih => simp [keys, ih]
  have hasShape (n : Nat) (s : Cursor) :
      ∀ k ∈ keys key n s, k.length = width ∧ ∀ limb ∈ k, limb < 2^64 := by
    induction n generalizing s with
    | zero => simp [keys]
    | succ n ih =>
      intro k h
      rcases List.mem_cons.mp h with rfl | more
      · exact shape s
      · exact ih _ k more
  obtain ⟨_, proof⟩ := trace shots [] seed (by simp) (by simp)
  exact (by simpa only [len] using
    public_counts_of_trace proof validate width (hasShape shots seed))

-- Compose the input preparation, actual represented pick, ordered collapse,
-- both writes, seed handoff and sparse public counts. The callback/validation
-- obligations are explicit; this does not assume a Complete trace.
theorem public_from_bins (ops : Ops G (List (Nat × A)) E)
    (round : Int → Int) (roundProduct : Rat → Int) (weight : A → Int)
    (add : Addition round) (nonneg : ∀ a, 0 ≤ weight a) (zero : A) (hz : weight zero = 0)
    (scale : Nat → A → A) (prepare : List G) (initial state : List (Nat × A))
    (first replay firstDest replayDest : List Nat) (same : ∀ q, q ∈ first ↔ q ∈ replay)
    (shots width : Nat) (seed : Cursor)
    (nonzero : ∃ p ∈ state, 0 < weight p.2)
    (words : ops.newWords = .ok (List.replicate width 0))
    (allocate : ops.newState = .ok initial) (gate : prepare.foldlM ops.gate initial = .ok state)
    (selectFirst : Selects ops round weight roundProduct state first)
    (project : ∀ i, 0 < binWeight round weight first i state →
      ops.collapse state first i = .ok (collapse zero (scale i) first i state) ∧
      ∃ p ∈ state, Measurement.pack p.1 first = i ∧ 0 < weight (scale i p.2))
    (selectReplay : ∀ i, 0 < binWeight round weight first i state →
      Selects ops round weight roundProduct (collapse zero (scale i) first i state) replay)
    (collapseReplay : ∀ i, 0 < binWeight round weight first i state → ∃ output, ops.collapse
      (collapse zero (scale i) first i state) replay (reorder first i replay) = .ok output)
    (write : ∀ i, 0 < binWeight round weight first i state →
      let before := keyAfter (List.replicate width 0) firstDest i
      ops.write (List.replicate width 0) firstDest i = .ok before ∧
      ops.write before replayDest (reorder first i replay) =
        .ok (keyAfter before replayDest (reorder first i replay))) :
    let firstPick := fun s =>
      (pick round roundProduct s (bins round weight first state)).getD 0
    let key := fun s => predictKey width firstDest replayDest first replay (firstPick s)
    (∀ prior s, prior.length < shots → (∀ k ∈ prior, ∃ old, k = key old) →
      ops.commit (ShotHistogram.aggregate prior) (key s) = .ok ()) →
    ops.validate (ShotHistogram.aggregate (keys key shots seed)) = .ok () →
    (run ops (circuit prepare first replay firstDest replayDest) shots [] seed).map
      (List.map ActualHistogram.encodeRow) =
      .ok (ShotHistogram.aggregate ((keys key shots seed).map (sourceKey 0 0))) := by
  intro firstPick key commit validate
  have support : ∃ b ∈ bins round weight first state, 0 < b.stored := by
    obtain ⟨⟨basis, value⟩, h, positive⟩ := nonzero
    let i := Measurement.pack basis first
    have p := (bin_positive round add weight nonneg first i state).mpr
      ⟨(basis, value), h, rfl, positive⟩
    refine ⟨⟨0, _, 0, 0⟩, List.mem_of_getElem? (i := i) ?_, p⟩
    rw [bins_get, ite_eq_left (pack_fits basis first)]; rfl
  apply public_reordered_counts ops _ shots width seed key
  · intro s
    obtain ⟨i, chosen⟩ := pick_exists round roundProduct s _ support
    obtain ⟨b, h, positive⟩ := pick_support round roundProduct s _ i chosen
    rw [bins_get] at h
    split at h
    · cases h
      have ⟨projected, ⟨⟨basis, value⟩, hb, pack, survives⟩⟩ := project i positive
      have projected' := collapseReplay i positive
      have ⟨firstWrite, replayWrite⟩ := write i positive
      change Measurement.pack basis first = i at pack
      subst i
      rw [reorder_pack first replay (fun q hq => (same q).mpr hq)] at projected' replayWrite
      simpa [key, firstPick, chosen] using
        next_reordered ops round roundProduct weight add nonneg zero hz
          (scale (Measurement.pack basis first)) prepare initial state first replay firstDest replayDest
          same width s basis value hb survives chosen words allocate gate selectFirst projected
          (selectReplay _ positive) projected' firstWrite replayWrite
    · contradiction
  · intro s
    exact predictKey_shape width firstDest replayDest first replay (firstPick s)
  · exact commit
  · exact validate

#print axioms generated_pick
#print axioms generated_write_key
#print axioms next_reordered
#print axioms public_from_bins

end CpuMultiTarget
