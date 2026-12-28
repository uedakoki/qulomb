import ScanDistributionProof
import FloatMeasurement

open Aeneas Aeneas.Std
open QulombScan.simulator.cpu.measurement

namespace SourceScan

def fpAction (round : Int → Int) (threshold weight : Int) : Option Bool × Int :=
  if 0 < weight ∧ threshold < weight then (some true, threshold)
  else (if 0 < weight then some false else none, round (threshold - weight))

theorem visit_map {G F S : Type} (action : S → F → Option Bool × S) (decode : G → F)
    (weights : List G) (state : S) (index : Nat) (last : Option Nat) :
    visit (fun s g => action s (decode g)) state index last weights =
      visit action state index last (weights.map decode) := by
  induction weights generalizing state index last with
  | nil => rfl
  | cons h r ih =>
    cases ha : action state (decode h) with
    | mk mark next =>
      cases mark with
      | none => simp [visit, ha, ih]
      | some b =>
        cases b <;> simp [visit, ha, ih]

def off (index : Nat) (p : Option Nat) : Option Nat := p.map (index + ·)

theorem visit_fp (round : Int → Int) (bins : List FloatingCDF.Bin)
    (threshold : Int) (index : Nat) (last : Option Nat) :
    (visit (fpAction round) threshold index last (bins.map FloatingCDF.Bin.stored)).1 =
      (off index (FloatingCDF.selectStored round bins threshold)).orElse (fun _ => last) := by
  induction bins generalizing threshold index last with
  | nil => simp [visit, off, FloatingCDF.selectStored, FloatingCDF.firstStored, FloatingCDF.lastSupported]
  | cons b rest ih =>
    by_cases hp : 0 < b.stored
    · by_cases hc : threshold < b.stored
      · simp [visit, fpAction, hp, hc, off, FloatingCDF.selectStored, FloatingCDF.firstStored]
      · simp only [List.map_cons, visit, fpAction, hp, hc, true_and, ↓reduceIte]
        rw [ih]
        cases h : FloatingCDF.firstStored round rest (round (threshold - b.stored)) <;>
          cases j : FloatingCDF.lastSupported rest <;>
          simp [FloatingCDF.selectStored, FloatingCDF.firstStored, FloatingCDF.lastSupported,
            hp, hc, h, j, off, Nat.add_assoc] <;> omega
    · simp only [List.map_cons, visit, fpAction, hp, false_and, ↓reduceIte]
      rw [ih]
      cases h : FloatingCDF.firstStored round rest (round (threshold - b.stored)) <;>
        cases j : FloatingCDF.lastSupported rest <;>
        simp [FloatingCDF.selectStored, FloatingCDF.firstStored, FloatingCDF.lastSupported,
          hp, h, j, off, Nat.add_assoc] <;> omega

-- Decode only the actual stored operand, never the exact oracle weight from
-- a machine value. Distinct exact weights may round to the same binary64.
theorem generated_scan_on_bins {G : Type}
    (inst : core.ops.function.FnMut Int G (Option Bool))
    (round : Int → Int) (decode : G → Int)
    (leaf : ∀ state g, inst.call_mut state g = .ok (fpAction round state (decode g)))
    (weights : Slice G) (threshold : Int) (bins : List FloatingCDF.Bin)
    (same : weights.val.map decode = bins.map FloatingCDF.Bin.stored) :
    scan_distribution inst weights threshold
      ⦃ out => out.1.map (fun (u : Usize) => u.val) = FloatingCDF.selectStored round bins threshold ⦄ := by
  apply WP.spec_mono (generated_scan inst (fun s g => fpAction round s (decode g)) leaf weights threshold)
  intro out hout
  have first := congrArg Prod.fst hout
  rw [visit_map, same, visit_fp] at first
  simpa [off] using first

theorem generated_scan_agrees_outside_band {G : Type}
    (inst : core.ops.function.FnMut Int G (Option Bool))
    (round : Int → Int) (decode : G → Int)
    (leaf : ∀ state g, inst.call_mut state g = .ok (fpAction round state (decode g)))
    (weights : Slice G) (bins : List FloatingCDF.Bin)
    (stored : weights.val.map decode = bins.map FloatingCDF.Bin.stored)
    (s t r : Int) (start : MeasurementRoundoff.within s t r) (ready : FloatingCDF.adequate round bins t r)
    (nonnegative : ∀ b ∈ bins, 0 ≤ b.exact) (lower : 0 ≤ t)
    (upper : t < (bins.map FloatingCDF.Bin.exact).sum) :
    scan_distribution inst weights s
      ⦃ out => out.1.map (fun (u : Usize) => u.val) = FloatingCDF.firstExact bins t ∧
        ∃ i, out.1.map (fun (u : Usize) => u.val) = some i ⦄ := by
  have ⟨i, h1, h2⟩ :=
    FloatingCDF.selectStored_agrees_without_fallback round bins start ready nonnegative lower upper
  apply WP.spec_mono (generated_scan_on_bins inst round decode leaf weights s bins stored)
  intro out hout
  exact ⟨hout.trans (h1.trans h2.symm), ⟨i, hout.trans h1⟩⟩

#print axioms generated_scan_agrees_outside_band
end SourceScan

namespace SourceScan

theorem generated_scan_repeats_unique_supported_bin {G : Type}
    (inst : core.ops.function.FnMut Int G (Option Bool))
    (round : Int → Int) (decode : G → Int)
    (leaf : ∀ state g, inst.call_mut state g = .ok (fpAction round state (decode g)))
    (weights : Slice G) (bins : List FloatingCDF.Bin)
    (stored : weights.val.map decode = bins.map FloatingCDF.Bin.stored)
    (threshold : Int) (chosen : Nat)
    (witness : ∃ b, bins[chosen]? = some b ∧ 0 < b.stored)
    (unique : ∀ i b, bins[i]? = some b → 0 < b.stored → i = chosen) :
    scan_distribution inst weights threshold
      ⦃ out => out.1.map (fun (u : Usize) => u.val) = some chosen ⦄ := by
  apply WP.spec_mono (generated_scan_on_bins inst round decode leaf weights threshold bins stored)
  intro out h
  exact h.trans (FloatingCDF.unique_supported_scan round bins threshold chosen witness unique)

#print axioms generated_scan_repeats_unique_supported_bin
end SourceScan
