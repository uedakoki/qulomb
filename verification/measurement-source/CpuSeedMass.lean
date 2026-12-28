import CpuShotTrace
import MeasurementSeed
import ScanDistributionProof
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.Field.Rat
import Mathlib.Logic.Equiv.Basic

open scoped BigOperators

namespace CpuSeedMass

open CpuShotTrace Aeneas Aeneas.Std QulombScan.simulator.cpu.measurement

local instance : Fintype Cursor :=
  Fintype.ofEquiv (Fin (2^64)) ⟨BitVec.ofFin, BitVec.toFin, BitVec.toFin_ofFin, BitVec.ofFin_toFin⟩

theorem full_seed_count : Fintype.card Cursor = 2^64 := by
  exact (Fintype.card_congr (show Cursor ≃ Fin (2^64) from
    ⟨BitVec.toFin, BitVec.ofFin, BitVec.ofFin_toFin, BitVec.toFin_ofFin⟩)).trans (Fintype.card_fin _)

def tick (cursor : Cursor) : Nat := cursor.toNat / 2048

-- The literal update and the high-bit projection are lowered from the complete
-- actual Rust update/store/return. The word remaining in the cursor is not just the tick.
theorem source_tick (s : Cursor) : sourceTick s = tick (sourceAdvance s) := rfl

theorem source_update (seed : Cursor) : sourceAdvance seed = MeasurementSeed.advance seed := by
  change seed * (6364136223846793005 : Cursor) + 1 = 6364136223846793005 * seed + 1
  rw [BitVec.mul_comm seed]

-- The stored first weight and its predecessor are adjacent finite binary64
-- values. The caller supplies the actual RNE result, not a Born weight.
theorem before_rounded_first (finite even : ℚ → Prop) (predecessorBits : BitVec 64)
    (lo hi x y : ℚ) (gap : lo < hi) (loFinite : finite lo) (hiFinite : finite hi)
    (adjacent : ∀ z, finite z → z < hi → z ≤ lo)
    (nearest : finite y ∧ ∀ z, finite z → |y-x| ≤ |z-x|)
    (lowParity : even lo ↔ predecessorBits.toNat % 2 = 0)
    (highParity : even hi ↔ predecessorBits.toNat % 2 ≠ 0)
    (evenAtTie : x = (lo+hi)/2 → even y) :
    y < hi ↔ x < (lo+hi)/2 ∨ (x = (lo+hi)/2 ∧ predecessorBits.toNat % 2 = 0) := by
  rcases lt_trichotomy x ((lo+hi)/2) with below | tie | above
  · refine iff_of_true ?_ (Or.inl below)
    by_contra! h
    have near := nearest.2 lo loFinite
    rw [abs_of_nonneg (show 0 ≤ y-x by linarith)] at near
    rcases le_or_gt 0 (lo-x) with sign | sign
    · rw [abs_of_nonneg sign] at near
      linarith
    · rw [abs_of_neg sign] at near
      linarith
  · rw [tie] at nearest ⊢
    have nearLow := nearest.2 lo loFinite
    have nearHigh := nearest.2 hi hiFinite
    rw [abs_of_nonpos (show lo-(lo+hi)/2 ≤ 0 by linarith)] at nearLow
    rw [abs_of_nonneg (show 0 ≤ hi-(lo+hi)/2 by linarith)] at nearHigh
    by_cases below : y < hi
    · have equal : y = lo := by
        have upper := adjacent y nearest.1 below
        have bound := (abs_le.mp nearLow).1
        linarith
      have actual := evenAtTie tie
      rw [equal] at actual
      simp [below, lowParity.mp actual]
    · have equal : y = hi := by
        have bound := (abs_le.mp nearHigh).2
        linarith
      have actual := evenAtTie tie
      rw [equal] at actual
      simp [below, highParity.mp actual]
  · have out : ¬ y < hi := by
      intro h
      have upper := adjacent y nearest.1 h
      have near := nearest.2 hi hiFinite
      rw [abs_of_nonpos (show y-x ≤ 0 by linarith)] at near
      rcases le_or_gt 0 (hi-x) with sign | sign
      · rw [abs_of_nonneg sign] at near
        linarith
      · rw [abs_of_neg sign] at near
        linarith
    simp [out, above.not_gt, (ne_of_gt above)]

-- Mirrors the fixed advance_distribution callback. The second supported
-- bin wins either by crossing or by the generated scan's fallback.
def sourceAction (round : ℚ → ℚ) (threshold weight : ℚ) : Option Bool × ℚ :=
  if 0 < weight ∧ sourceCrosses threshold weight = true then (some true, threshold)
  else (if 0 < weight then some false else none, round (threshold-weight))

theorem generated_two_positive_bins (inst : core.ops.function.FnMut ℚ ℚ (Option Bool))
    (subtractRound : ℚ → ℚ)
    (leaf : ∀ s w, inst.call_mut s w = .ok (sourceAction subtractRound s w))
    (weights : Slice ℚ) (first second rounded : ℚ)
    (stored : weights.val = [first, second]) (positive₀ : 0 < first) (positive₁ : 0 < second) :
    scan_distribution inst weights rounded
      ⦃ out => out.1.map (fun (i : Usize) => i.val) =
        some (if rounded < first then 0 else 1) ⦄ := by
  apply WP.spec_mono (SourceScan.generated_scan inst (sourceAction subtractRound) leaf weights rounded)
  intro out spec
  have front : out.1.map (fun (i : Usize) => i.val) = _ := congrArg Prod.fst spec
  rw [front, stored]
  by_cases firstHit : rounded < first
  · simp [SourceScan.visit, sourceAction, sourceCrosses, positive₀, firstHit]
  · by_cases secondHit : subtractRound (rounded-first) < second <;>
      simp [SourceScan.visit, sourceAction, sourceCrosses, positive₀, positive₁, firstHit, secondHit]

-- Exact seed-by-seed predictor for a supported two-bin measurement. The
-- supplied total is the actual compensated result, never first + second.
theorem generated_two_bin_seed (inst : core.ops.function.FnMut ℚ ℚ (Option Bool))
    (subtractRound : ℚ → ℚ)
    (leaf : ∀ s w, inst.call_mut s w = .ok (sourceAction subtractRound s w))
    (weights : Slice ℚ) (finite even : ℚ → Prop) (predecessorBits : BitVec 64)
    (seed : Cursor) (lo first second total rounded : ℚ)
    (stored : weights.val = [first, second]) (positive₀ : 0 < first) (positive₁ : 0 < second)
    (gap : lo < first) (loFinite : finite lo) (hiFinite : finite first)
    (adjacent : ∀ z, finite z → z < first → z ≤ lo)
    (nearest : let x := sourceThreshold ((sourceTick seed : ℚ) / 2^53) total
      finite rounded ∧ ∀ z, finite z → |rounded-x| ≤ |z-x|)
    (lowParity : even lo ↔ predecessorBits.toNat % 2 = 0)
    (highParity : even first ↔ predecessorBits.toNat % 2 ≠ 0)
    (evenAtTie : sourceThreshold ((sourceTick seed : ℚ) / 2^53) total =
      (lo+first)/2 → even rounded) :
    scan_distribution inst weights rounded
      ⦃ out => out.1.map (fun (i : Usize) => i.val) =
        some (if let x := ((sourceTick seed : ℚ) / 2^53) * total
                 x < (lo+first)/2 ∨ (x = (lo+first)/2 ∧ predecessorBits.toNat % 2 = 0)
               then 0 else 1) ⦄ := by
  have crossing := before_rounded_first finite even predecessorBits lo first
    (sourceThreshold ((sourceTick seed : ℚ) / 2^53) total) rounded gap
    loFinite hiFinite adjacent nearest lowParity highParity evenAtTie
  apply WP.spec_mono (generated_two_positive_bins inst subtractRound leaf weights first second
    rounded stored positive₀ positive₁)
  intro out same
  simp only [sourceThreshold] at crossing
  simpa only [crossing] using same

def afterFirst (q : Nat) (r : Fin 2048) : Cursor :=
  BitVec.ofNat 64 (r.val + 2048*q)

def firstSeed (q : Nat) (r : Fin 2048) : Cursor :=
  MeasurementSeed.seedForTick q r

private theorem first_cursor (q : Nat) (r : Fin 2048) :
    sourceAdvance (firstSeed q r) = afterFirst q r := by
  rw [source_update]
  exact MeasurementSeed.advance_previous _

/-- Count the actual conditional fibre in the eleven remaining bits, not in
    a fresh independent grid. The branch predicate can depend on this history. -/
theorem first_tick_branch_count (q : Nat) (valid : q < 2^53) (branch : Nat → Bool) :
    ((Finset.univ : Finset Cursor).filter (fun seed =>
      sourceTick seed = q ∧ branch (sourceTick (sourceAdvance seed)) = true)).card =
    ((Finset.univ : Finset (Fin 2048)).filter (fun r =>
      branch (sourceTick (afterFirst q r)) = true)).card := by
  classical
  symm
  apply Finset.card_bij (fun r _ => firstSeed q r)
  · intro r hr
    have chosen := (Finset.mem_filter.mp hr).2
    have q' := (MeasurementSeed.grid_seed q r valid r.isLt).1
    refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_, ?_⟩
    · simpa only [source_tick, tick, firstSeed, source_update] using q'
    · rw [first_cursor]
      exact chosen
  · intro r _ t _ eq
    apply Fin.ext
    have same := congrArg (fun seed => (MeasurementSeed.advance seed).toNat % 2048) eq
    simpa only [firstSeed, (MeasurementSeed.grid_seed q r valid r.isLt).2,
      (MeasurementSeed.grid_seed q t valid t.isLt).2] using same
  · intro seed hseed
    have h' := (Finset.mem_filter.mp hseed).2
    let r : Fin 2048 := ⟨(sourceAdvance seed).toNat % 2048, Nat.mod_lt _ (by decide)⟩
    have inverse : firstSeed q r = seed := by
      change MeasurementSeed.seedForTick q ((sourceAdvance seed).toNat % 2048) = seed
      rw [source_update]
      exact MeasurementSeed.all_seeds_for_tick q seed (by
        simpa only [source_tick, tick, source_update] using h'.1)
    have after : afterFirst q r = sourceAdvance seed := by
      rw [← first_cursor, inverse]
    refine ⟨r, Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩, inverse⟩
    simpa only [after] using h'.2

theorem first_tick_fibre_size (q : Nat) (valid : q < 2^53) :
    ((Finset.univ : Finset Cursor).filter (fun seed => sourceTick seed = q)).card =
      2048 := by
  simpa using first_tick_branch_count q valid (fun _ => true)

/-- Under an explicit uniform draw of the seed, divide by the actual
    nonempty parent fibre of this first tick. An arbitrary public branch
    history cannot be substituted for this event. -/
theorem first_tick_conditional (q : Nat) (valid : q < 2^53)
    (observed : Cursor → Bool) (branch : Nat → Bool)
    (fixed : ∀ seed, sourceTick seed = q →
      observed (sourceAdvance seed) = branch (sourceTick (sourceAdvance seed))) :
    (((Finset.univ : Finset Cursor).filter (fun seed =>
      sourceTick seed = q ∧ observed (sourceAdvance seed) = true)).card : ℚ) /
    (((Finset.univ : Finset Cursor).filter (fun seed => sourceTick seed = q)).card : ℚ) =
    (((Finset.univ : Finset (Fin 2048)).filter (fun r =>
      branch (sourceTick (afterFirst q r)) = true)).card : ℚ) / 2048 := by
  have equal :
      (Finset.univ : Finset Cursor).filter (fun seed =>
        sourceTick seed = q ∧ observed (sourceAdvance seed) = true) =
      (Finset.univ : Finset Cursor).filter (fun seed =>
        sourceTick seed = q ∧ branch (sourceTick (sourceAdvance seed)) = true) := by
    apply Finset.filter_congr
    intro seed _
    by_cases h : sourceTick seed = q
    · rw [fixed seed h]
    · simp [h]
  rw [equal, first_tick_branch_count q valid branch, first_tick_fibre_size q valid]
  rfl

private theorem after_eq_iterate (n : Nat) (s : Cursor) :
    afterDraws sourceAdvance n s = sourceAdvance^[n] s := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih => rw [afterDraws, ih, Function.iterate_succ_apply]

private def advancePerm : Cursor ≃ Cursor where
  toFun := sourceAdvance
  invFun := MeasurementSeed.previous
  left_inv s := by rw [source_update, MeasurementSeed.previous_advance]
  right_inv s := by rw [source_update, MeasurementSeed.advance_previous]

private noncomputable def cursorPerm (n : Nat) : Cursor ≃ Cursor :=
  Equiv.ofBijective (sourceAdvance^[n]) (advancePerm.bijective.iterate n)

private theorem cursorPerm_apply (n : Nat) (s : Cursor) :
    cursorPerm n s = afterDraws sourceAdvance n s :=
  (after_eq_iterate n s).symm

def publicHit (ops : Ops G A E) (gates : List (Command G)) (wanted : Nat)
    (seed : Cursor) : Nat :=
  match next ops gates seed with
  | .error _ => 0
  | .ok (key, _) => if sourceKey 0 0 key = wanted then 1 else 0

private theorem trace_count
    {ops : Ops G A E} {gates : List (Command G)}
    {rows : Rows} {seed final : Cursor} {keys : List Key}
    (run : Complete ops gates rows seed keys final)
    (draw : ∀ a targets cursor picked nextRng,
      ops.select a targets cursor = .ok (picked, nextRng) → nextRng = sourceAdvance cursor)
    (wanted : Nat) :
    ((keys.map (sourceKey 0 0)).filter (· = wanted)).length =
      ∑ j ∈ Finset.range keys.length,
        publicHit ops gates wanted (afterDraws sourceAdvance (j * measurementCount gates) seed) := by
  induction run with
  | done => simp
  | @step seed key seed' rows keys final first commit tail ih =>
    have shift := trace_carries_seed
      (Complete.step first commit (Complete.done : Complete ops gates (ShotHistogram.record key rows) seed' [] seed')) draw
    simp only [List.length_singleton, Nat.one_mul] at shift
    simp only [List.length_cons, List.map_cons]
    have sums :
        (∑ j ∈ Finset.range keys.length,
          publicHit ops gates wanted (afterDraws sourceAdvance ((j + 1) * measurementCount gates) seed)) =
        ∑ j ∈ Finset.range keys.length,
          publicHit ops gates wanted (afterDraws sourceAdvance (j * measurementCount gates) seed') := by
      apply Finset.sum_congr rfl
      intro j _
      rw [shift, after_eq_iterate, after_eq_iterate, after_eq_iterate, Nat.succ_mul, Function.iterate_add_apply]
    rw [Finset.sum_range_succ', sums, ← ih]
    by_cases equal : sourceKey 0 0 key = wanted <;>
      simp [publicHit, first, equal, afterDraws, Nat.add_comm]

/-- Success for every seed is an explicit premise, including any
    preflight, count allocation and finalization. Failure is not conditioning. -/
theorem public_count_expectation
    (ops : Ops G A E) (gates : List (Command G))
    (n width wanted : Nat) (keys : Cursor → List Key) (last : Cursor → Cursor)
    (draw : ∀ a targets cursor picked nextRng,
      ops.select a targets cursor = .ok (picked, nextRng) → nextRng = sourceAdvance cursor)
    (trace : ∀ seed, Complete ops gates [] seed (keys seed) (last seed))
    (shots : ∀ seed, (keys seed).length = n)
    (valid : ∀ seed, ops.validate (ShotHistogram.aggregate (keys seed)) = .ok ())
    (shape : ∀ seed k, k ∈ keys seed → k.length = width ∧ ∀ limb ∈ k, limb < 2^64) :
    ∃ published : Cursor → List (Nat × Nat),
      (∀ seed, (run ops gates n [] seed).map (List.map ActualHistogram.encodeRow) =
        .ok (published seed)) ∧
      (∑ seed : Cursor, (ShotHistogram.lookup wanted (published seed) : ℚ)) / (Fintype.card Cursor : ℚ) =
        (n : ℚ) * ((∑ seed : Cursor, (publicHit ops gates wanted seed : ℚ)) / (Fintype.card Cursor : ℚ)) := by
  let published := fun seed => ShotHistogram.aggregate ((keys seed).map (sourceKey 0 0))
  refine ⟨published, ?_, ?_⟩
  · intro seed
    simpa only [shots seed] using
      public_counts_of_trace (trace seed) (valid seed) width (shape seed)
  have count :
      (∑ seed : Cursor, ShotHistogram.lookup wanted (published seed)) =
        n * ∑ seed : Cursor, publicHit ops gates wanted seed := by
    calc
      _ = ∑ seed : Cursor, ∑ j ∈ Finset.range n,
            publicHit ops gates wanted (afterDraws sourceAdvance (j * measurementCount gates) seed) := by
        apply Finset.sum_congr rfl
        intro seed _
        simp only [published, ShotHistogram.count_shots]
        simpa only [shots seed] using trace_count (trace seed) draw wanted
      _ = _ := by
        rw [Finset.sum_comm]
        simp_rw [← cursorPerm_apply, Equiv.sum_comp]
        simp
  have rationalCount := congrArg (Nat.cast : Nat → ℚ) count
  push_cast at rationalCount
  rw [rationalCount, mul_div_assoc]

#print axioms generated_two_bin_seed
#print axioms source_tick
#print axioms full_seed_count
#print axioms first_tick_conditional
#print axioms public_count_expectation

end CpuSeedMass
