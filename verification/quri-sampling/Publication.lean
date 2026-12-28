import Measurement
import TerminalPayload
import ConcurrentSampler

namespace QuriSampling
open Measurement TerminalRoutes TerminalPayload

-- A reached basis is supplied by the collapse implementation, not chosen here.
structure Readout where
  basis : Nat
  targets : List Nat
  cbits : List Nat
  distinct : cbits.Nodup
  aligned : targets.length = cbits.length

def placed (r : Readout) : List (Nat × Bool) :=
  let mask := write (pack r.basis r.targets) r.cbits
  r.cbits.map fun c => (c, mask.testBit c)

def direct (r : Readout) : List (Nat × Bool) :=
  (r.cbits.zip r.targets).map fun (c, q) => (c, r.basis.testBit q)

theorem same_pairs (r : Readout) : placed r = direct r := by
  apply List.ext_getElem
  · simp [placed, direct, r.aligned]
  · intro i hi hj
    have inside : i < r.targets.length := by simpa [placed, r.aligned] using hi
    simp only [placed, direct, List.getElem_map, List.getElem_zip]
    exact congrArg (Prod.mk _) (paired_bit r.basis r.targets r.cbits r.distinct r.aligned i inside)

-- The bound on q is deliberately absent. Untouched bits above bit 63 also read zero.
theorem public_bit (observations : List Readout) (q : Nat) :
    applyClassicalWrites (fun _ => false) (observations.flatMap placed) q =
      (((observations.flatMap direct).reverse.find? (fun w => w.1 == q)).map Prod.snd).getD false := by
  rw [funext same_pairs]
  exact classical_last_write_wins _ _ _

-- Linux GPU probabilities keep their device. Both precisions use the host
-- draw, whereas the ideal path consumes no draw or native seed.
theorem linux_gpu (d : String) (gpu : d = "cuda" ∨ d = "vulkan")
    (f64 : Bool) (shots : Nat) (positive : 0 < shots) (fits : shots ≤ 2^63 - 1)
    (reply : Reply) :
    sourceStandard d f64 shots reply = [.convert, .probability, .multinomial] ∧
    sourceIdeal d shots = [.convert, .probability, .hostWeights] := by
  have nz : shots ≠ 0 := by omega
  have h : ¬ shots > hostLimit := Nat.not_lt_of_ge fits
  rcases gpu with rfl | rfl <;> simp [sourceStandard, sourceIdeal, sourceNativeDevices, nz, h]

-- For the same accepted host probabilities, preserve both representations.
theorem result_mass (xs : List Rat) (total : Rat) (shots : Nat)
    (mass : xs.sum = total) (positive : 0 < total)
    (nonnegative : ∀ p ∈ normalize xs total, 0 ≤ p)
    (draw : List Rat → List Nat)
    (shape : (draw (normalize xs total)).length = (normalize xs total).length)
    (drawMass : (draw (normalize xs total)).sum = shots) :
    ∃ counts weights,
      standard (.ok (normalize xs total)) draw = .ok counts ∧
      ideal (.ok (normalize xs total)) shots = .ok weights ∧
      (counts.map Prod.snd).sum = shots ∧ (weights.map Prod.snd).sum = (shots : Rat) := by
  obtain ⟨counts, countOK, _, countSum, _⟩ := standard_public _ draw shots shape drawMass
  obtain ⟨weights, weightOK, weightSum⟩ :=
    ideal_expected_mass xs total shots mass positive nonnegative
  exact ⟨counts, weights, countOK, weightOK, countSum, weightSum⟩

run_cmd do
  for name in [``same_pairs, ``public_bit, ``linux_gpu, ``result_mass,
      ``ConcurrentSampler.public_commit, ``ConcurrentSampler.first_public_error,
      ``ConcurrentSampler.public_resume, ``TerminalPayload.ideal_public] do
    let extra := (← Lean.collectAxioms name).filter fun a =>
      ![``propext, ``Classical.choice, ``Quot.sound].contains a
    unless extra.isEmpty do Lean.throwError m!"unexpected axioms in {name}: {extra}"
    Lean.logInfo m!"checked {name}"

end QuriSampling
