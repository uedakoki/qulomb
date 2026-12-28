import FloatSourceLink
import ScanMathConnection
import WriterProof
import ActualSourceKey

open Aeneas Aeneas.Std
open QulombScan.simulator.cpu.measurement
open QulombM011.M011

namespace MeasurementConnection

def render (words : List (BitVec 64)) : Nat := sourceKey 0 0 (words.map BitVec.toNat)

theorem render_bit (words : List (BitVec 64)) (bit : Nat)
    (hasWord : bit / 64 < words.length) :
    (render words).testBit bit = PackedBitBridge.bit words bit := by
  have lim : ∀ value ∈ words.map BitVec.toNat, value < 2^64 := by
    intro x hx
    obtain ⟨b, _, rfl⟩ := List.mem_map.mp hx
    exact b.isLt
  have hi : bit / 64 < (words.map BitVec.toNat).length := by simpa using hasWord
  have j := python_count_key_testBit _ lim (bit / 64) (bit % 64) hi (Nat.mod_lt _ (by decide))
  have h := Nat.div_add_mod bit 64
  unfold render PackedBitBridge.bit
  simpa [h, BitVec.testBit_toNat, List.getElem?_eq_getElem hasWord] using j

-- Connect calls to the generated source scan and writer and the extracted
-- Python key function. The actual shot macro dispatches them around collapse.
-- No claim that a combined Rust/PyO3 caller is translated, or about failed
-- collapse, allocations, or multiple-shot row aggregation, is made here.
def oneMeasurement {G : Type} (inst : core.ops.function.FnMut Int G (Option Bool))
    (weights : Slice G) (threshold : Int) (collapse : Usize → Result Unit)
    (dest : Slice Usize) (old : Slice U64) : Result (Option (Nat × Nat)) := do
  let (chosen, _) ← scan_distribution inst weights threshold
  match chosen with
  | none => .ok none
  | some value =>
    let _ ← collapse value
    let (status, final) ← replayGeneratedWriter [(dest, value)] old
    match status with
    | .Err _ => .ok none
    | .Ok () => .ok (some (value.val, render (payload final)))

def writesAt (dest : Slice Usize) (outcome : Nat) : List (Nat × Bool) :=
  dest.val.zipIdx.map (fun (place, b) => (place.val, outcome.testBit b))

theorem selected_tag_yields_emitted_key {G : Type}
    (inst : core.ops.function.FnMut Int G (Option Bool)) (weights : Slice G)
    (threshold : Int) (collapse : Usize → Result Unit) (dest : Slice Usize)
    (old : Slice U64) (outcome : Nat)
    (scan : scan_distribution inst weights threshold
      ⦃ out => out.1.map (fun (u : Usize) => u.val) = some outcome ⦄)
    (successfulCollapse : ∀ u : Usize, u.val = outcome → collapse u ⦃ _ => True ⦄)
    (writeWidth : dest.val.length < Usize.numBits)
    (writeCapacity : ∀ target ∈ dest.val, target.val / 64 < old.val.length) :
    oneMeasurement inst weights threshold collapse dest old
      ⦃ out => out = some (outcome, render
        ((writesAt dest outcome).foldl PackedBitBridge.writeOne (payload old))) ⦄ := by
  unfold oneMeasurement
  apply WP.spec_bind scan
  rintro ⟨chosen, state⟩ hchosen
  cases chosen with
  | none => simp at hchosen
  | some value =>
    have he : value.val = outcome := by simpa using hchosen
    apply WP.spec_bind (successfulCollapse value he)
    intro ack _
    have valid : ∀ t ∈ [(dest, value)], CallValid old.val.length t := by
      intro t ht
      simp only [List.mem_singleton] at ht
      subst t
      exact ⟨writeWidth, writeCapacity⟩
    apply WP.spec_bind (replay_generated_writer_payload [(dest, value)] old valid)
    rintro ⟨status, final⟩ ⟨hstatus, _, hw⟩
    change status = .Ok () at hstatus
    subst status
    change payload final = _ at hw
    change (Result.ok (some (value.val, render (payload final)))) ⦃ _ ⦄
    rw [WP.spec_ok, hw, he]
    simp [traceWrites, encodedWrites, writesAt, he]

theorem scanned_measurement_key_outside_band {G : Type}
    (inst : core.ops.function.FnMut Int G (Option Bool))
    (round : Int → Int) (decode : G → Int)
    (leaf : ∀ state g, inst.call_mut state g = .ok (SourceScan.fpAction round state (decode g)))
    (weights : Slice G) (bins : List FloatingCDF.Bin)
    (stored : weights.val.map decode = bins.map FloatingCDF.Bin.stored)
    (s t r : Int) (start : MeasurementRoundoff.within s t r) (ready : FloatingCDF.adequate round bins t r)
    (nonnegative : ∀ b ∈ bins, 0 ≤ b.exact) (lower : 0 ≤ t)
    (upper : t < (bins.map FloatingCDF.Bin.exact).sum)
    (collapse : Usize → Result Unit) (dest : Slice Usize) (old : Slice U64) (outcome : Nat)
    (ideal : FloatingCDF.firstExact bins t = some outcome)
    (successfulCollapse : ∀ u : Usize, u.val = outcome → collapse u ⦃ _ => True ⦄)
    (writeWidth : dest.val.length < Usize.numBits)
    (writeCapacity : ∀ target ∈ dest.val, target.val / 64 < old.val.length) :
    oneMeasurement inst weights s collapse dest old
      ⦃ out => out = some (outcome, render
        ((writesAt dest outcome).foldl PackedBitBridge.writeOne (payload old))) ⦄ := by
  apply selected_tag_yields_emitted_key inst weights s collapse dest old outcome
  · apply WP.spec_mono (SourceScan.generated_scan_agrees_outside_band inst round decode leaf
      weights bins stored s t r start ready nonnegative lower upper)
    intro out h
    exact h.1.trans ideal
  · exact successfulCollapse
  · exact writeWidth
  · exact writeCapacity

theorem emitted_key_after_generated_total {G : Type}
    (inst : core.ops.function.FnMut Int G (Option Bool))
    (round : Int → Int) (decode : G → Int)
    (leaf : ∀ state g, inst.call_mut state g = .ok (SourceScan.fpAction round state (decode g)))
    (weights : Slice G) (bins : List FloatingCDF.Bin)
    (stored : weights.val.map decode = bins.map FloatingCDF.Bin.stored)
    (contributions : List Accumulation.Contribution)
    (sameBins : contributions.map (fun p => (p.exact, p.stored)) =
      bins.map (fun p => (p.exact, p.stored)))
    (bound : Accumulation.traceBound round contributions ⟨0, 0⟩)
    (finalError drawError machineThreshold idealThreshold q d : Int)
    (ready : FloatingCDF.adequate round bins idealThreshold
      (Accumulation.errorTotal contributions + finalError + drawError))
    (actualFinish : let state := contributions.foldl (Accumulation.sourceStep round) ⟨0, 0⟩
      MeasurementRoundoff.within (Accumulation.sourceFinish round state)
        (state.main + state.correction) finalError)
    (actualDraw : let state := contributions.foldl (Accumulation.sourceStep round) ⟨0, 0⟩
      MeasurementRoundoff.within (d * machineThreshold) (q * Accumulation.sourceFinish round state) (d * drawError))
    (hq : 0 ≤ q) (hqd : q < d)
    (idealDraw : d * idealThreshold = q * (bins.map FloatingCDF.Bin.exact).sum)
    (positive : 0 < (bins.map FloatingCDF.Bin.exact).sum)
    (weightsNonnegative : ∀ b ∈ bins, 0 ≤ b.exact)
    (collapse : Usize → Result Unit) (dest : Slice Usize) (old : Slice U64)
    (outcome : Nat) (ideal : FloatingCDF.firstExact bins idealThreshold = some outcome)
    (successfulCollapse : ∀ u : Usize, u.val = outcome → collapse u ⦃ _ => True ⦄)
    (writeWidth : dest.val.length < Usize.numBits)
    (writeCapacity : ∀ target ∈ dest.val, target.val / 64 < old.val.length) :
    oneMeasurement inst weights machineThreshold collapse dest old
      ⦃ out => out = some (outcome, render
        ((writesAt dest outcome).foldl PackedBitBridge.writeOne (payload old))) ⦄ := by
  obtain ⟨i, actual, oracle⟩ := select_after_generated_total round bins contributions sameBins bound
    finalError drawError machineThreshold idealThreshold q d ready actualFinish actualDraw hq hqd
    idealDraw positive weightsNonnegative
  have hi : i = outcome := Option.some.inj (oracle.symm.trans ideal)
  apply selected_tag_yields_emitted_key inst weights machineThreshold collapse dest old outcome
  · apply WP.spec_mono (SourceScan.generated_scan_on_bins inst round decode leaf weights machineThreshold bins stored)
    intro out ho
    exact ho.trans (hi ▸ actual)
  · exact successfulCollapse
  · exact writeWidth
  · exact writeCapacity

#print axioms emitted_key_after_generated_total
#print axioms render_bit
#print axioms scanned_measurement_key_outside_band
end MeasurementConnection
