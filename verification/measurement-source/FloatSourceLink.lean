import ActualAccumulator

namespace Accumulation

open MeasurementRoundoff (within)

theorem sourceStep_eq (round : Int → Int) (old : Sum) (p : Contribution) :
    sourceStep round old p = step round old p := by
  unfold sourceStep step operands
  by_cases h : old.main.natAbs ≥ p.stored.natAbs <;> simp [h]

theorem generated_finish_error (round : Int → Int) (ps : List Contribution)
    (bounds : traceBound round ps ⟨0, 0⟩) (finishRadius : Int)
    (finish : let output := ps.foldl (sourceStep round) ⟨0, 0⟩
      within (sourceFinish round output) (output.main + output.correction) finishRadius) :
    within (sourceFinish round (ps.foldl (sourceStep round) ⟨0, 0⟩))
      (exactTotal ps) (errorTotal ps + finishRadius) := by
  have same : sourceStep round = step round := by
    funext old p
    exact sourceStep_eq round old p
  rw [same] at finish ⊢
  simpa [sourceFinish] using finish_error round ps bounds finishRadius finish

#print axioms generated_finish_error
end Accumulation
namespace MeasurementConnection

-- The accumulator and selector use one total error radius, not independent
-- numeric oracles. Inputs supplied by the source which has different machine
-- and exact bin weights must carry their agreement just once.
theorem select_after_generated_total
    (round : Int → Int) (bins : List FloatingCDF.Bin) (contributions : List Accumulation.Contribution)
    (sameBins : contributions.map (fun p => (p.exact, p.stored)) =
      bins.map (fun p => (p.exact, p.stored)))
    (bound : Accumulation.traceBound round contributions ⟨0, 0⟩)
    (finalError drawError machineThreshold idealThreshold q d : Int)
    (ready : FloatingCDF.adequate round bins idealThreshold
      (Accumulation.errorTotal contributions + finalError + drawError))
    (actualFinish : let output := contributions.foldl (Accumulation.sourceStep round) ⟨0, 0⟩
      MeasurementRoundoff.within (Accumulation.sourceFinish round output)
        (output.main + output.correction) finalError)
    (actualDraw : let state := contributions.foldl (Accumulation.sourceStep round) ⟨0, 0⟩
      MeasurementRoundoff.within (d * machineThreshold) (q * Accumulation.sourceFinish round state) (d * drawError))
    (hq : 0 ≤ q) (hqd : q < d)
    (idealDraw : d * idealThreshold = q * (bins.map FloatingCDF.Bin.exact).sum)
    (positive : 0 < (bins.map FloatingCDF.Bin.exact).sum)
    (weightsNonnegative : ∀ b ∈ bins, 0 ≤ b.exact) :
    ∃ i, FloatingCDF.selectStored round bins machineThreshold = some i ∧
      FloatingCDF.firstExact bins idealThreshold = some i := by
  let total := Accumulation.sourceFinish round
    (contributions.foldl (Accumulation.sourceStep round) ⟨0, 0⟩)
  let exact := (bins.map FloatingCDF.Bin.exact).sum
  let r := Accumulation.errorTotal contributions + finalError
  have sameExact : Accumulation.exactTotal contributions = (bins.map FloatingCDF.Bin.exact).sum := by
    have h := congrArg (fun xs : List (Int × Int) => (xs.map Prod.fst).sum) sameBins
    simpa [List.map_map, Function.comp_def, Accumulation.exactTotal] using h
  have hc : MeasurementRoundoff.within total exact r := by
    change MeasurementRoundoff.within total (bins.map FloatingCDF.Bin.exact).sum r
    rw [← sameExact]
    exact Accumulation.generated_finish_error round contributions bound finalError actualFinish
  have hm : MeasurementRoundoff.within (d * machineThreshold) (q * total) (d * drawError) := actualDraw
  have hd : 0 < d := by omega
  have hqd' : q ≤ d := Int.le_of_lt hqd
  have hj := MeasurementRoundoff.initial_threshold hq hqd' hc hm
  have hscaled : MeasurementRoundoff.within (d * machineThreshold) (d * idealThreshold)
      (d * (r + drawError)) := by
    change MeasurementRoundoff.within (d * machineThreshold) (d * idealThreshold) (d * (r + drawError))
    rw [idealDraw, Int.mul_add]
    exact hj
  have hstart : MeasurementRoundoff.within machineThreshold idealThreshold (r + drawError) := by
    unfold MeasurementRoundoff.within at *
    rw [← Int.mul_sub, ← Int.mul_add] at hscaled
    exact ⟨(Int.mul_le_mul_left hd).mp hscaled.1, (Int.mul_le_mul_left hd).mp hscaled.2⟩
  have hlo : 0 ≤ idealThreshold := by
    have hpos : 0 ≤ d * idealThreshold := by rw [idealDraw]; exact Int.mul_nonneg hq (Int.le_of_lt positive)
    exact (Int.mul_le_mul_left hd).mp (by simpa using hpos)
  have hhi : idealThreshold < exact := by
    apply (Int.mul_lt_mul_left hd).mp
    rw [idealDraw]
    exact Int.mul_lt_mul_of_pos_right hqd positive
  exact FloatingCDF.selectStored_agrees_without_fallback round bins hstart ready weightsNonnegative hlo hhi

#print axioms select_after_generated_total
end MeasurementConnection
