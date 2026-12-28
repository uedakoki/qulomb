import ScanMathConnection
import MeasurementProbability
import ActualAccumulator

open Aeneas Aeneas.Std

namespace CpuExactGrid

-- Data are in common positive dyadic units. This is one bounded class
-- of the selector contract, not an alternate selector implementation.
def event (residual weight : Nat) : Option Bool × Nat :=
  if 0 < weight ∧ residual < weight then (some true,residual)
  else ((if 0 < weight then some false else none),residual-weight)

theorem strict_scan_hits (weights : List Nat) (residual index : Nat)
    (last : Option Nat) (inside : residual < weights.sum) :
    (SourceScan.visit event residual index last weights).1 =
      some (index + CDF.select weights residual) := by
  induction weights generalizing residual index last with
  | nil => simp at inside
  | cons w ws ih =>
    by_cases hit : residual < w
    · have hp : 0 < w := by omega
      simp [SourceScan.visit,event,CDF.select,hit,hp]
    · have hr : residual-w < ws.sum := by simp only [List.sum_cons] at inside; omega
      by_cases hp : 0 < w
      · simp [SourceScan.visit,event,CDF.select,hit,hp, ih _ _ _ hr,Nat.add_comm,Nat.add_left_comm]
      · simp [SourceScan.visit,event,CDF.select,hit,hp, ih _ _ _ hr,Nat.add_comm,Nat.add_left_comm]

theorem compiled_strict_scan_returns_native_index {W : Type}
    (inst : core.ops.function.FnMut Nat W (Option Bool)) (decode : W → Nat)
    (emittedEvent : ∀ residue w, inst.call_mut residue w = .ok (event residue (decode w)))
    (weights : Slice W) (tick : Nat) (inside : tick < (weights.val.map decode).sum) :
    QulombScan.simulator.cpu.measurement.scan_distribution inst weights tick ⦃ out =>
      ∃ slot : Usize, out.1 = some slot ∧
        slot.val = CDF.select (weights.val.map decode) tick ∧ slot.val < weights.val.length ⦄ := by
  apply WP.spec_mono (SourceScan.generated_scan inst (fun r w => event r (decode w)) emittedEvent weights tick)
  intro out good
  have pick := congrArg Prod.fst good
  rw [SourceScan.visit_map, strict_scan_hits _ _ _ _ inside, Nat.zero_add] at pick
  cases chosen : out.1 with
  | none => simp [chosen] at pick
  | some slot =>
    simp [chosen] at pick
    have within := (CDF.in_range (weights.val.map decode) tick).2 inside
    exact ⟨slot, rfl, pick, by simpa [pick] using within⟩

theorem returned_half_open {W : Type} (weights : Slice W) (decode : W → Nat) (tick : Nat)
    (pre post : List Nat) (w : Nat) (path : weights.val.map decode = pre ++ w :: post)
    (slot : Usize) (chosen : slot.val = CDF.select (weights.val.map decode) tick) :
    slot.val = pre.length ↔ pre.sum ≤ tick ∧ tick < pre.sum+w := by
  rw [chosen,path,CDF.interval]

-- The ordinary gate checks the half-open interval on the same slot
-- returned by the generated scan, not on an independently supplied index.
theorem compiled_scan_returns_half_open_slot {W : Type}
    (inst : core.ops.function.FnMut Nat W (Option Bool)) (decode : W → Nat)
    (emittedEvent : ∀ residue w, inst.call_mut residue w = .ok (event residue (decode w)))
    (weights : Slice W) (tick : Nat) (inside : tick < (weights.val.map decode).sum)
    (pre post : List Nat) (w : Nat) (path : weights.val.map decode = pre ++ w :: post) :
    QulombScan.simulator.cpu.measurement.scan_distribution inst weights tick ⦃ out =>
      ∃ slot : Usize, out.1 = some slot ∧
        slot.val = CDF.select (weights.val.map decode) tick ∧ slot.val < weights.val.length ∧
        (slot.val = pre.length ↔ pre.sum ≤ tick ∧ tick < pre.sum+w) ⦄ := by
  apply WP.spec_mono
    (compiled_strict_scan_returns_native_index inst decode emittedEvent weights tick inside)
  rintro out ⟨slot, actual, chosen, within⟩
  exact ⟨slot, actual, chosen, within, returned_half_open weights decode tick pre post w path slot chosen⟩

-- All reached integer partial sums and residuals stay in the exact
-- significand envelope when the total is 2^53 ticks.
theorem prefix_subtraction_exact_domain (prior weight residual total : Nat)
    (atMost : prior+weight ≤ total) (upper : total ≤ 2^53)
    (reachedSub : weight ≤ residual) (residue : residual < total) :
    prior+weight ≤ 2^53 ∧
      (Int.ofNat prior - Int.ofNat (prior+weight)).natAbs ≤ 2^53 ∧
      (Int.ofNat weight - Int.ofNat (prior+weight)).natAbs ≤ 2^53 ∧
      residual-weight < 2^53 := by
  have sub1 : (Int.ofNat prior - Int.ofNat (prior+weight)).natAbs = weight := by simp
  have sub2 : (Int.ofNat weight - Int.ofNat (prior+weight)).natAbs = prior := by simp
  rw [sub1,sub2]
  omega

-- Ordinary integer significands are < 2^53. The endpoint 2^53 is exactly
-- 2^52 at one larger exponent (not a 54-significant-bit mantissa).
theorem bounded_grid_significand (n : Nat) (e : Int)
    (bound : n ≤ 2^53) (exponent : -1074 ≤ e ∧ e ≤ 970) :
    ∃ m : Nat, ∃ shift : Nat, shift ≤ 1 ∧ m < 2^53 ∧
      n = m*2^shift ∧ (-1074 ≤ e+shift ∧ e+shift ≤ 971) := by
  by_cases fit : n < 2^53
  · exact ⟨n,0,by decide,fit,by simp,by simpa using And.intro exponent.1 (show e ≤ 971 by omega)⟩
  · refine ⟨2^52,1,by decide,by decide,?_,?_⟩
    · have endpoint : n = 2^53 := by omega
      rw [endpoint]
      decide
    · constructor <;> omega

-- The same ordered compiled accumulator settles at exact prefix mass and
-- zero correction; this is derived, not an assumed total oracle.
def integralContribution (w : Nat) : Accumulation.Contribution :=
  ⟨w,w,0,0,0,0⟩

theorem generated_compensated_exact (round : Int → Int)
    (exactRound : ∀ i : Int, i.natAbs ≤ 2^53 → round i = i)
    (weights : List Nat) (prior : Nat) (bounded : prior+weights.sum ≤ 2^53) :
    (weights.map integralContribution).foldl (Accumulation.sourceStep round) ⟨prior,0⟩ =
      ⟨(prior+weights.sum : Nat),0⟩ := by
  induction weights generalizing prior with
  | nil => simp
  | cons w ws ih =>
    have hsum : prior+w ≤ 2^53 := by simp only [List.sum_cons] at bounded; omega
    have hw : w ≤ 2^53 := by omega
    have hp : prior ≤ 2^53 := by omega
    have rn : round ((prior : Int)+(w : Int)) = (prior : Int)+(w : Int) :=
      exactRound _ (by simpa only [← Int.natCast_add, Int.natAbs_natCast] using hsum)
    have rs : round (-(prior : Int)) = -(prior : Int) := exactRound _ (by simpa using hp)
    have rw' : round (-(w : Int)) = -(w : Int) := exactRound _ (by simpa using hw)
    have rz : round 0 = 0 := exactRound _ (by decide)
    have left : (prior : Int) - ((prior : Int)+(w : Int)) = -(w : Int) := by omega
    have right : (w : Int) - ((prior : Int)+(w : Int)) = -(prior : Int) := by omega
    have one : Accumulation.sourceStep round ⟨prior,0⟩ (integralContribution w) =
        ⟨(prior+w : Nat),0⟩ := by
      simp [Accumulation.sourceStep, integralContribution, rn, left, right, rs, rw', rz]
    rw [List.map_cons,List.foldl_cons,one]
    simpa [Nat.add_assoc] using ih (prior+w) (by simp only [List.sum_cons] at bounded; omega)

theorem generated_total_exact (round : Int → Int)
    (exactRound : ∀ i : Int, i.natAbs ≤ 2^53 → round i = i)
    (weights : List Nat) (bounded : weights.sum ≤ 2^53) :
    Accumulation.sourceFinish round
      ((weights.map integralContribution).foldl (Accumulation.sourceStep round) ⟨0,0⟩)
      = (weights.sum : Int) := by
  have result := generated_compensated_exact round exactRound weights 0 (by simpa using bounded)
  simp only [Nat.zero_add,Int.natCast_zero] at result
  rw [result]
  unfold Accumulation.sourceFinish
  simpa only [Int.add_zero] using exactRound (weights.sum : Int) (by simpa only [Int.natAbs_natCast] using bounded)

theorem dyadic_threshold_grid (unit : ℚ) (tick : Nat) :
    ((tick : ℚ) / (2^53 : ℚ)) * ((2^53 : ℚ)*unit) = (tick : ℚ)*unit := by
  norm_num [div_eq_mul_inv]; ring

theorem exact_grid_compare (unit : ℚ) (positive : 0 < unit) (r w : Nat) :
    (r : ℚ)*unit < (w : ℚ)*unit ↔ r < w := by
  simpa using (mul_lt_mul_iff_of_pos_right positive :
    (r : ℚ)*unit < (w : ℚ)*unit ↔ (r : ℚ) < (w : ℚ))

theorem exact_grid_residual (unit : ℚ) (r w : Nat) (keep : w ≤ r) :
    (r : ℚ)*unit - (w : ℚ)*unit = ((r-w : Nat) : ℚ)*unit := by
  rw [Nat.cast_sub keep,sub_mul]

#print axioms dyadic_threshold_grid
#print axioms exact_grid_compare
#print axioms exact_grid_residual
#print axioms generated_total_exact
#print axioms strict_scan_hits
#print axioms compiled_strict_scan_returns_native_index
#print axioms returned_half_open
#print axioms compiled_scan_returns_half_open_slot
#print axioms prefix_subtraction_exact_domain
#print axioms bounded_grid_significand

end CpuExactGrid
