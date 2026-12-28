import DiagonalProof
import FloatSourceLink
open Aeneas Aeneas.Std Block.simulator.density
open MeasurementRoundoff (within)

namespace NoiseDiagonal

private theorem trace_fold {E : Type} (round : Int → Int) (read : Nat → Accumulation.Contribution)
    (is : List Nat) (s : Accumulation.Sum) :
    readUntil (E := E) read (fun old c => (.Ok (), Accumulation.sourceStep round old c)) s is =
      (.Ok (), (is.map read).foldl (Accumulation.sourceStep round) s) := by
  induction is generalizing s with
  | nil => rfl
  | cons i xs ih => simpa [readUntil] using ih (Accumulation.sourceStep round s (read i))

-- This connects the ordered, bounded row-major diagonal reads to the shared
-- compensated trace. The supplied finite dyadic values and local error
-- budgets are obligations of the actual numeric path, not consequences of
-- accepting a Gram matrix with a tolerance.
theorem actual_raw_trace_bound {E : Type}
    (visit : core.ops.function.FnMut Accumulation.Sum Accumulation.Contribution
      (core.result.Result Unit E))
    (round : Int → Int)
    (leaf : ∀ s x, visit.call_mut s x = .ok (.Ok (), Accumulation.sourceStep round s x))
    (len : Usize) (matrix : Slice Accumulation.Contribution)
    (read : Nat → Accumulation.Contribution)
    (adequate : len.val * len.val ≤ matrix.val.length)
    (layout : ∀ i, i < len.val → matrix.val[i*len.val+i]? = some (read i))
    (terms : List Accumulation.Contribution) (diagonal : terms = (List.range' 0 len.val).map read)
    (bounds : Accumulation.traceBound round terms ⟨0,0⟩) (last : Int)
    (final : let state := terms.foldl (Accumulation.sourceStep round) ⟨0,0⟩
      within (Accumulation.sourceFinish round state) (state.main+state.correction) last) :
    visit_diagonal visit matrix len ⟨0,0⟩ ⦃ out =>
      out.1 = .Ok () ∧
      within (Accumulation.sourceFinish round out.2)
        (Accumulation.exactTotal terms) (Accumulation.errorTotal terms + last) ⦄ := by
  apply WP.spec_mono
    (actual_prefix visit (fun old c => (.Ok (), Accumulation.sourceStep round old c))
      leaf matrix len ⟨0,0⟩ adequate read layout)
  intro out h
  rw [h,trace_fold,← diagonal]
  exact ⟨rfl,Accumulation.generated_finish_error round terms bounds last final⟩

/-- info: 'NoiseDiagonal.actual_raw_trace_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms actual_raw_trace_bound
end NoiseDiagonal
