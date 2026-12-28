import ScanMathConnection

namespace NoiseBranch
open Aeneas Aeneas.Std
open QulombScan.simulator.cpu.measurement
open SourceScan

-- The previous trajectory loop remembers a positive branch, returns on the
-- first strict crossing, and otherwise subtracts once. The caller-supplied
-- finite machine values and subtraction are the same on both sides.
def previous (round : Int → Int) (threshold : Int) (index : Nat)
    (last : Option Nat) : List Int → Option Nat
  | [] => last
  | p :: ps =>
    if 0 < p then
      if threshold < p then some index
      else previous round (round (threshold-p)) (index+1) (some index) ps
    else previous round (round (threshold-p)) (index+1) last ps

theorem shared_visit (round : Int → Int) (weights : List Int) (threshold : Int)
    (index : Nat) (last : Option Nat) :
    (visit (fpAction round) threshold index last weights).1 =
      previous round threshold index last weights := by
  induction weights generalizing threshold index last with
  | nil => rfl
  | cons p ps ih =>
    by_cases h : 0 < p
    · by_cases hi : threshold < p <;> simp [visit,fpAction,previous,h,hi,ih]
    · simp [visit,fpAction,previous,h,ih]

theorem actual_retains_scan {G : Type}
    (inst : core.ops.function.FnMut Int G (Option Bool))
    (round : Int → Int) (decode : G → Int)
    (leaf : ∀ t p, inst.call_mut t p = .ok (fpAction round t (decode p)))
    (weights : Slice G) (threshold : Int) :
    scan_distribution inst weights threshold ⦃ out =>
      out.1.map (fun (u : Usize) => u.val) =
        previous round threshold 0 none (weights.val.map decode) ⦄ := by
  apply WP.spec_mono (generated_scan inst (fun t v => fpAction round t (decode v)) leaf weights threshold)
  intro out h
  have left := congrArg Prod.fst h
  rw [visit_map, shared_visit] at left
  exact left

/-- info: 'NoiseBranch.actual_retains_scan' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms actual_retains_scan
end NoiseBranch
