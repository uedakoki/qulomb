import CpuKrausWeight
import Lean.Util.CollectAxioms
import Lean.Elab.Command

namespace CpuKrausWeightCheck

open Accumulation NativeCpuKrausWeight

-- Floating-point order is not the permutation of the exact ideal sum.
-- Require the actual contributions to be visited by increasing masked
-- base, then increasing local row, and passed to the left fold as-is.
theorem ordered_fold (len dim : Nat) (targets : List Nat) (place : Nat → Nat → Nat)
    (leaf : Nat → Contribution) (round : Int → Int) :
    let expected := (List.range len).flatMap fun base =>
      if targets.any (fun target => base.testBit target) then []
      else (List.range dim).map fun row => leaf (place base row)
    terms len dim targets place leaf = expected ∧
      reduce round (terms len dim targets place leaf) =
        sourceFinish round (expected.foldl (sourceStep round) ⟨0,0⟩) := by
  dsimp only
  have order : terms len dim targets place leaf = (List.range len).flatMap (fun base =>
      if targets.any (fun target => base.testBit target) then []
      else (List.range dim).map fun row => leaf (place base row)) := by
    unfold terms addresses
    rw [List.map_flatMap]
    congr 1
    funext base
    split <;> simp [Function.comp_def]
  exact ⟨order, by rw [order]; rfl⟩

theorem f32_contribution {W V : Type} (mul64 add64 : V → V → V) (widen : W → V)
    (decode : V → Int) (read : Nat → W × W) (budget : Nat → Contribution)
    (i : Nat) :
    (fromLeaf (fun j => decode (leaf32 mul64 add64 widen (read j).1 (read j).2)) budget i).stored =
      decode (add64 (mul64 (widen (read i).1) (widen (read i).1))
                    (mul64 (widen (read i).2) (widen (read i).2))) := rfl

theorem f64_contribution {V : Type} (mul64 add64 : V → V → V) (decode : V → Int)
    (read : Nat → V × V) (budget : Nat → Contribution) (i : Nat) :
    (fromLeaf (fun j => decode (leaf64 mul64 add64 (read j).1 (read j).2)) budget i).stored =
      decode (add64 (mul64 (read i).1 (read i).1) (mul64 (read i).2 (read i).2)) := rfl

open Aeneas Aeneas.Std NoiseActualSplit KrausAdmissionLayout

theorem native_placement {n : Nat} (targets : Slice Usize) (fits : ∀ q ∈ targets.val, q.val < n)
    (nBound : n ≤ WordWidth) (targetBound : targets.val.length ≤ WordWidth)
    (unique : targets.val.Nodup) (base row : Usize) (inRange : base.val < 2^n)
    (clean : (targetIndices targets).any (fun q => base.val.testBit q) = false) :
    Noise.simulator.density.embed_local base row targets ⦃ r =>
      r.val = place targets fits base.val row.val ⦄ :=
  actual_placement targets fits nBound targetBound unique base row inRange clean

theorem admitted_coverage {n : Nat} (targets : Slice Usize) (fits : ∀ q ∈ targets.val, q.val < n)
    (nBound : n ≤ WordWidth) (targetBound : targets.val.length ≤ WordWidth)
    (unique : targets.val.Nodup) :
    (addresses (2^n) (2^targets.val.length) (targetIndices targets) (place targets fits)).Perm
      (List.range (2^n)) :=
  admitted_visit_permutation targets fits nBound targetBound unique

theorem first_invalid_preview {E : Type} (error : E) (p : Option Int)
    (invalid : p = none ∨ ∃ w < 0, p = some w) : preview error p = .error error :=
  CpuKrausWeightLink.preview_invalid error p invalid

theorem admitted_scale {n : Nat} (targets : Slice Usize) (fits : ∀ q ∈ targets.val, q.val < n) {F E : Type} [Field F] [LinearOrder F] [IsStrictOrderedRing F]
    (nFits : n < WordWidth) (unique : targets.val.Nodup)
    (read : Nat → Accumulation.Contribution) (ideal : Nat → F) (unit leafErr : F)
    (round : Int → Int) (last : Int)
    (unitPositive : 0 < unit)
    (leaf : ∀ i < 2^n, |unit * ((read i).exact : F) - ideal i| ≤ leafErr)
    (trace : let rows := terms (2^n) (2^targets.val.length) (targetIndices targets) (place targets fits) read
      Accumulation.traceBound round rows ⟨0,0⟩)
    (finish : let rows := terms (2^n) (2^targets.val.length) (targetIndices targets) (place targets fits) read
      let s := rows.foldl (Accumulation.sourceStep round) ⟨0,0⟩
      MeasurementRoundoff.within (Accumulation.sourceFinish round s) (s.main+s.correction) last)
    (error : E) (floor p q root scale sqrtErr reciprocalErr : F)
    (rootIdeal : p^2 = ((List.range (2^n)).map ideal).sum)
    (rootRounded : let rows := terms (2^n) (2^targets.val.length) (targetIndices targets) (place targets fits) read
      q^2 = unit * (reduce round rows : F))
    (pNonneg : 0 ≤ p) (qNonneg : 0 ≤ q)
    (floorPositive : 0 < floor)
    (margin : let rows := terms (2^n) (2^targets.val.length) (targetIndices targets) (place targets fits) read
      floor^2 + (unit * ((Accumulation.errorTotal rows+last : Int) : F) +
        ((2^n : Nat) : F)*leafErr) ≤ ((List.range (2^n)).map ideal).sum)
    (sqrtLocal : |root-q| ≤ sqrtErr) (sqrtRoom : sqrtErr ≤ floor/2)
    (recipLocal : |scale-1/root| ≤ reciprocalErr) :
    let rows := terms (2^n) (2^targets.val.length) (targetIndices targets) (place targets fits) read
    let weight := reduce round rows
    preview error (some weight) = .ok weight ∧ 0 < weight ∧
      floor ≤ p ∧ floor ≤ q ∧ 0 < root ∧
      |scale-1/q| ≤ reciprocalErr + 2*sqrtErr/floor^2 :=
  admitted_preview_to_scale targets fits nFits unique read ideal unit leafErr round last
    unitPositive leaf trace finish error floor p q root scale sqrtErr reciprocalErr rootIdeal
    rootRounded pNonneg qNonneg floorPositive margin sqrtLocal sqrtRoom recipLocal

run_cmd do
  let allowed := #[`propext, `Classical.choice, `Quot.sound]
  for checked in #[``ordered_fold, ``f32_contribution, ``f64_contribution, ``native_placement,
      ``admitted_coverage, ``first_invalid_preview, ``admitted_scale] do
    let extra := (← Lean.collectAxioms checked).filter (fun ax => !allowed.contains ax)
    unless extra.isEmpty do
      Lean.throwError m!"unexpected axiom in CPU Kraus weight endpoint {checked}: {extra.toList}"

end CpuKrausWeightCheck
