import KrausInput
import GramTraceLink
import AdmissionBudget
import PublicTolerance

namespace DistributionMass
open DistributionBranches TrajectoryBatch
open CpuDensityEstimateRun (Z)
open TrajectorySpec (mass born)
local notation "adj" => CpuDensityEstimateRun.star
variable {n : Nat}

def gram (op : Op n ℚ) :=
  NoiseGramTraceLink.gram (List.finRange n) adj ((operators op).map matrix)

-- Keep the computed residual separate from the exact converted coefficient.
-- The comparison error includes the subtraction of the diagonal identity.
theorem checked_component {f32 : Bool} {x y g r e : ℚ}
    (ok : |r| ≤ publicTolerance f32) (err : |x-g| + |g-y-r| ≤ e) :
    |x-y| ≤ publicTolerance f32 + e := by
  have b := NoiseAdmissionBudget.component x g y r _ _ _ ok le_rfl le_rfl
  rw [add_assoc] at b
  exact b.trans (add_le_add_right err _)

def residual (op : Op n ℚ) (i j : Fin n) :=
  let g := gram op i j
  max |g.re - (if i = j then 1 else 0)| |g.im|

private def largest (f : Fin n → ℚ) :=
  (List.finRange n).foldr (fun i b => max (f i) b) 0

private theorem largest_le (f : Fin n → ℚ) (b : ℚ) :
    largest f ≤ b ↔ 0 ≤ b ∧ ∀ i, f i ≤ b := by
  have aux (xs : List (Fin n)) :
      xs.foldr (fun i z => max (f i) z) 0 ≤ b ↔ 0 ≤ b ∧ ∀ i ∈ xs, f i ≤ b := by
    induction xs with
    | nil => simp
    | cons i xs ih => simp only [List.foldr_cons,max_le_iff,ih,List.forall_mem_cons]; tauto
  simpa [largest] using aux (List.finRange n)

-- Exact a posteriori certificate, even outside the rounded admission tolerance.
def peak (op : Op n ℚ) := largest fun i => largest (residual op i)

theorem peak_le (op : Op n ℚ) (b : ℚ) :
    peak op ≤ b ↔ 0 ≤ b ∧ ∀ i j, residual op i j ≤ b := by
  simp only [peak,largest_le]
  exact ⟨fun h => ⟨h.1,fun i => (h.2 i).2⟩,fun h => ⟨h.1,fun i => ⟨h.1,h.2 i⟩⟩⟩

-- Apply only to channels. Gates retain their own measured Gram defect.
theorem checked_channel {f32 : Bool} (ks : List (TrajectorySpec.Matrix n ℚ))
    (stored : Fin n → Fin n → Z) (sub : Fin n → Fin n → ℚ) (e : ℚ) (pos : 0 ≤ e)
    (ok : ∀ i j, |sub i j| ≤ publicTolerance f32 ∧ |(stored i j).im| ≤ publicTolerance f32)
    (err : ∀ i j, let g := gram (.inr ks) i j
                  let d : ℚ := if i = j then 1 else 0
                  |g.re - (stored i j).re| + |(stored i j).re - d - sub i j| ≤ e ∧
                  |g.im - (stored i j).im| ≤ e) :
    peak (.inr ks) ≤ publicTolerance f32 + e := by
  apply (peak_le _ _).mpr
  refine ⟨add_nonneg (by cases f32 <;> norm_num [publicTolerance]) pos,?_⟩
  intro i j
  apply max_le
  · exact checked_component (ok i j).1 (err i j).1
  · have h := (abs_sub_abs_le_abs_sub _ _).trans (err i j).2
    exact (sub_le_iff_le_add.mp h).trans (by rw [add_comm]; exact add_le_add_left (ok i j).2 _)

def total (vs : List (V n ℚ)) := (vs.map mass).sum

private theorem re_sum {A : Type} (xs : List A) (f : A → Z) :
    (Kraus.total xs f).re = (xs.map fun i => (f i).re).sum := by
  induction xs with
  | nil => rfl
  | cons x xs ih => change (f x).re + (Kraus.total xs f).re = _; rw [ih]; rfl

theorem trace_total (ops : List (Op n ℚ)) (v : V n ℚ) :
    (Kraus.trace (List.finRange n) (density ops v)).re = total (ops.foldl advance [v]) := by
  simp only [Kraus.trace,re_sum,diagonal]
  generalize ops.foldl advance [v] = vs
  induction vs with
  | nil => simp [total]
  | cons x xs ih =>
    simp only [List.map_cons,List.sum_cons,List.sum_map_add,ih]
    simp [total,mass,List.ofFn_eq_map]

private theorem fin_total (f : Fin n → ℚ) :
    Kraus.total (List.finRange n) f = ∑ i, f i := by
  rw [← List.toFinset_finRange, List.sum_toFinset _ (List.nodup_finRange n)]
  generalize List.finRange n = xs
  induction xs with
  | nil => rfl
  | cons x xs ih => change f x + Kraus.total xs f = _; rw [ih]; rfl

def factor (op : Op n ℚ) := 2 * peak op * n

theorem one (op : Op n ℚ) (v : V n ℚ) :
    |total (advance [v] op) - mass v| ≤ factor op * mass v := by
  have defect := NoiseGramTraceLink.trace_defect_reads_gram (List.finRange n)
    (List.nodup_finRange n) adj ((operators op).map matrix) (vector v)
    Z.re Z.im rfl (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl)
    (fun _ => rfl) (fun _ => rfl)
  change (Kraus.trace _ (density [op] v)).re - (Kraus.trace _ (density [] v)).re = _ at defect
  rw [trace_total,trace_total] at defect
  simp only [List.foldl_cons,List.foldl_nil,fin_total] at defect
  rw [show total [v] = mass v by simp [total]] at defect
  rw [defect]
  have b := NoiseGramError.complex_entry_trace_budget (Finset.univ : Finset (Fin n))
    (fun i j => (gram op i j).re - if i = j then 1 else 0)
    (fun i j => (gram op i j).im) (fun i => (vector v i).re) (fun i => (vector v i).im)
    (peak op) ((peak_le op _).mp le_rfl).1 (by
      intro i _ j _
      exact max_le_iff.mp (((peak_le op _).mp le_rfl).2 i j))
  have expand : born v = fun i => (v i).1 ^ 2 + (v i).2 ^ 2 := rfl
  simpa only [expand,factor,gram,Finset.card_univ,Fintype.card_fin,mass,List.ofFn_eq_map,
    ← List.sum_toFinset _ (List.nodup_finRange n),List.toFinset_finRange,vector,
    CpuDensityEstimateRun.pack] using b

private theorem split_total (op : Op n ℚ) (v : V n ℚ) (vs : List (V n ℚ)) :
    total (advance (v::vs) op) = total (advance [v] op) + total (advance vs op) := by
  unfold total advance
  induction operators op with
  | nil => simp
  | cons k ks ih =>
    simp only [List.map_cons,List.map_nil] at ih
    simp only [List.flatMap_cons,List.map_append,List.sum_append,List.map_cons,
      List.sum_cons,List.map_nil,List.sum_nil,ih]
    ring

theorem layer (op : Op n ℚ) (vs : List (V n ℚ)) :
    |total (advance vs op) - total vs| ≤ factor op * total vs := by
  induction vs with
  | nil =>
    simp [total,advance]
    induction operators op <;> simp_all
  | cons v vs ih =>
    rw [split_total,show total (v::vs) = mass v + total vs from rfl,
      add_sub_add_comm,mul_add]
    exact (abs_add_le _ _).trans (add_le_add (one op v) ih)

-- Substitute a checked component bound at this occurrence only.
theorem bounded_layer (op : Op n ℚ) (vs : List (V n ℚ)) {b : ℚ} (h : peak op ≤ b) :
    |total (advance vs op) - total vs| ≤ 2 * b * n * total vs := by
  have nn : 0 ≤ total vs := by
    apply List.sum_nonneg
    intro x hx
    obtain ⟨v,_,rfl⟩ := List.mem_map.mp hx
    exact TrajectorySpec.mass_nonnegative _
  exact (layer op vs).trans (mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h (by decide))
      (Nat.cast_nonneg _)) nn)

-- Charge every occurrence at the incoming unnormalised mass.
def drift : List (V n ℚ) → List (Op n ℚ) → ℚ
  | _, [] => 0
  | vs, k::ks => factor k * total vs + drift (advance vs k) ks

theorem sequence_bound (ops : List (Op n ℚ)) (vs : List (V n ℚ)) :
    |total (ops.foldl advance vs) - total vs| ≤ drift vs ops := by
  induction ops generalizing vs with
  | nil => simp [drift]
  | cons k ks ih =>
    rw [List.foldl_cons,drift,add_comm]
    exact (abs_sub_le _ (total (advance vs k)) _).trans
      (add_le_add (ih _)
        (layer k vs))

theorem submitted (r : Request n ℚ) (apps : List (QuriTrajectoryBridge.Application ℚ)) :
    let ops := orderedPlan DistributionInput.embed r (fun i => apps[i]?)
    let v := start r
    let vs := ops.foldl advance [v]
    let bins := fun i => (vs.map fun x => born x i).sum
    |(List.ofFn bins).sum - mass v| ≤ drift [v] ops := by
  intro ops v vs bins
  rw [(DistributionBranches.submitted DistributionInput.embed r apps).2.1,trace_total]
  simpa only [total,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,add_zero]
    using sequence_bound ops [v]

-- Rescaling the same nonnegative bins costs exactly the absolute trace drift.
theorem normalize (xs : List ℚ) (m : ℚ) (nonneg : ∀ x ∈ xs, 0 ≤ x) (pos : 0 < xs.sum) :
    (xs.map fun x => |m * (x / xs.sum) - x|).sum = |xs.sum - m| := by
  have same : (xs.map fun x => |m * (x / xs.sum) - x|) =
      xs.map fun x => |m / xs.sum - 1| * x := by
    apply List.map_congr_left
    intro x hx
    rw [show m * (x / xs.sum) - x = (m / xs.sum - 1) * x by ring,
      abs_mul, abs_of_nonneg (nonneg x hx)]
  rw [same,List.sum_map_mul_left xs (fun x => x)]
  rw [show (xs.map fun x => x) = xs by exact List.map_id xs]
  calc
    _ = |(m / xs.sum - 1) * xs.sum| := by rw [abs_mul,abs_of_pos pos]
    _ = _ := by rw [sub_mul,div_mul_cancel₀ _ pos.ne',one_mul,abs_sub_comm]

theorem normalized (r : Request n ℚ) (apps : List (QuriTrajectoryBridge.Application ℚ)) :
    let ops := orderedPlan DistributionInput.embed r (fun i => apps[i]?)
    let v := start r
    let vs := ops.foldl advance [v]
    let xs := List.ofFn fun i => (vs.map fun x => born x i).sum
    0 < xs.sum → (xs.map fun x => |mass v * (x / xs.sum) - x|).sum ≤ drift [v] ops := by
  intro ops v vs xs pos
  have nn : ∀ x ∈ xs, 0 ≤ x := by
    intro x hx
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hx
    apply List.sum_nonneg
    intro y hy
    obtain ⟨u,_,rfl⟩ := List.mem_map.mp hy
    exact add_nonneg (sq_nonneg _) (sq_nonneg _)
  rw [normalize xs (mass v) nn pos]
  exact submitted r apps

#print axioms normalized
#print axioms submitted
#print axioms checked_channel
#print axioms bounded_layer
end DistributionMass
