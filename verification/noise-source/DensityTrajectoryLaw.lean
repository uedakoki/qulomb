import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Rat.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace DensityTrajectoryLaw

/-- Along a positive reached path, the next unnormalized mass is accompanied
    by the current prefix's total outgoing mass divided by its own mass.
    The terminal mass is the squared magnitude at the requested basis key. -/
def pathProbability (parent : ℚ) (terminal : ℚ) : List (ℚ × ℚ) → ℚ
  | [] => terminal / parent
  | (next, relativeTotal) :: rest =>
    (next / (parent * relativeTotal)) * pathProbability next terminal rest

def pathTotal (steps : List (ℚ × ℚ)) : ℚ := (steps.map Prod.snd).prod

private theorem pathTotalPositive (steps : List (ℚ × ℚ))
    (pos : ∀ pair ∈ steps, 0 < pair.2) : 0 < pathTotal steps := by
  induction steps with
  | nil => simp [pathTotal]
  | cons step rest ih =>
    exact mul_pos (pos step (by simp)) (ih fun pair member => pos pair (by simp [member]))

/-- The path-dependent factors do not telescope away when a channel's total
    is not precisely its incoming mass. Zero-mass paths are omitted. -/
theorem path_probability (parent terminal : ℚ) (steps : List (ℚ × ℚ))
    (root : 0 < parent) (reached : ∀ step ∈ steps, 0 < step.1 ∧ 0 < step.2) :
    pathProbability parent terminal steps = terminal / (parent * pathTotal steps) := by
  induction steps generalizing parent with
  | nil => simp [pathProbability, pathTotal]
  | cons step rest ih =>
    obtain ⟨next, relativeTotal⟩ := step
    have positive := reached (next, relativeTotal) (by simp)
    have tail (step : ℚ × ℚ) (h : step ∈ rest) := reached step (by simp [h])
    have total := pathTotalPositive rest fun pair h => (tail pair h).2
    change (next / (parent * relativeTotal)) * pathProbability next terminal rest =
      terminal / (parent * (relativeTotal * pathTotal rest))
    rw [ih next positive.1 tail]
    simp only [div_eq_mul_inv, mul_inv_rev]
    calc
      _ = terminal * (pathTotal rest)⁻¹ * relativeTotal⁻¹ * parent⁻¹ *
          (next * next⁻¹) := by ring
      _ = _ := by rw [mul_inv_cancel₀ (ne_of_gt positive.1), mul_one]; ring

def lowerTotal (errors : List ℚ) : ℚ := (errors.map (1 - ·)).prod
def upperTotal (errors : List ℚ) : ℚ := (errors.map (1 + ·)).prod

theorem total_bounds (steps : List (ℚ × ℚ)) (errors : List ℚ)
    (aligned : List.Forall₂
      (fun step e => 0 ≤ e ∧ e < 1 ∧ 1 - e ≤ step.2 ∧ step.2 ≤ 1 + e) steps errors) :
    0 < lowerTotal errors ∧ lowerTotal errors ≤ pathTotal steps ∧
      pathTotal steps ≤ upperTotal errors := by
  induction aligned with
  | nil => simp [lowerTotal, upperTotal, pathTotal]
  | @cons step e rest tail bounds _ ih =>
    obtain ⟨e0, e1, lo, hi⟩ := bounds
    have lowPos : 0 < 1 - e := sub_pos.mpr e1
    have stepPos := lowPos.trans_le lo
    change 0 < (1 - e) * lowerTotal tail ∧
      (1 - e) * lowerTotal tail ≤ step.2 * pathTotal rest ∧
      step.2 * pathTotal rest ≤ (1 + e) * upperTotal tail
    exact ⟨mul_pos lowPos ih.1,
      mul_le_mul lo ih.2.1 ih.1.le stepPos.le,
      mul_le_mul hi ih.2.2 (ih.1.trans_le ih.2.1).le (by linarith)⟩

/-- Sum a joint mass over histories while keeping the public basis key. -/
def marginal {H K : Type} (paths : Finset H) (mass : H → K → ℚ) (key : K) : ℚ :=
  ∑ path ∈ paths, mass path key

set_option maxHeartbeats 600000 in
/-- Raw two-sided channel composition gives one joint mass before a single
    global division. The locally normalized law instead divides each path
    by its own product. No actual PRNG distribution is asserted here. -/
theorem terminal_gap {H K : Type} (paths : Finset H) (keys : Finset K)
    (raw : H → K → ℚ) (totals : H → ℚ) {L U : ℚ} (positive : 0 < L)
    (ranges : ∀ p ∈ paths, L ≤ totals p ∧ totals p ≤ U)
    (rawNonnegative : ∀ p ∈ paths, ∀ k ∈ keys, 0 ≤ raw p k)
    (unit : ∑ k ∈ keys, ∑ p ∈ paths, raw p k / totals p = 1) :
    let Z := ∑ k ∈ keys, marginal paths raw k
    L ≤ Z ∧ Z ≤ U ∧
    (∑ k ∈ keys, |marginal paths raw k / Z -
        marginal paths (fun p j => raw p j / totals p) k|) ≤ (U - L) / L := by
  let q : H → K → ℚ := fun p k => raw p k / totals p
  let Z := ∑ k ∈ keys, marginal paths raw k
  have q0 p (hp : p ∈ paths) k (hk : k ∈ keys) : 0 ≤ q p k :=
    div_nonneg (rawNonnegative p hp k hk) (positive.trans_le (ranges p hp).1).le
  have factor p (hp : p ∈ paths) k : raw p k = totals p * q p k := by
    dsimp [q]
    rw [div_eq_mul_inv]
    symm
    calc
      _ = (totals p * (totals p)⁻¹) * raw p k := by ring
      _ = _ := by rw [mul_inv_cancel₀ (ne_of_gt (positive.trans_le (ranges p hp).1)), one_mul]
  have weighted (b : ℚ) : (∑ k ∈ keys, ∑ p ∈ paths, b * q p k) = b := by
    simp only [← Finset.mul_sum, show (∑ k ∈ keys, ∑ p ∈ paths, q p k) = 1 from unit, mul_one]
  have lo : L ≤ Z := by
    rw [← weighted L]
    exact Finset.sum_le_sum fun k hk => Finset.sum_le_sum fun p hp =>
      (mul_le_mul_of_nonneg_right (ranges p hp).1 (q0 p hp k hk)).trans_eq (factor p hp k).symm
  have hi : Z ≤ U := by
    rw [← weighted U]
    exact Finset.sum_le_sum fun k hk => Finset.sum_le_sum fun p hp =>
      (factor p hp k).le.trans (mul_le_mul_of_nonneg_right (ranges p hp).2 (q0 p hp k hk))
  have z0 := positive.trans_le lo
  change L ≤ Z ∧ Z ≤ U ∧ (∑ k ∈ keys, |marginal paths raw k / Z - marginal paths q k|) ≤ _
  refine ⟨lo, hi, ?_⟩
  have each p (hp : p ∈ paths) k (hk : k ∈ keys) :
      |raw p k / Z - q p k| ≤ ((U - L) / L) * q p k := by
    have cancel : Z * Z⁻¹ = 1 := mul_inv_cancel₀ (ne_of_gt z0)
    have split : totals p * q p k / Z - q p k = ((totals p - Z) / Z) * q p k := by
      calc
        _ = ((totals p - Z) / Z) * q p k + (Z * Z⁻¹ - 1) * q p k := by
          simp only [div_eq_mul_inv]
          ring
        _ = _ := by rw [cancel, sub_self, zero_mul, add_zero]
    rw [factor p hp k, split, abs_mul,
      abs_of_nonneg (q0 p hp k hk)]
    rw [div_eq_mul_inv (totals p - Z), abs_mul, abs_of_nonneg (inv_nonneg.mpr z0.le)]
    change |totals p - Z| / Z * q p k ≤ _
    apply mul_le_mul_of_nonneg_right _ (q0 p hp k hk)
    have bounds := ranges p hp
    have num : |totals p - Z| ≤ U - L := abs_le.mpr ⟨by linarith, by linarith⟩
    exact (div_le_div_of_nonneg_right num z0.le).trans
      (div_le_div_of_nonneg_left (sub_nonneg.mpr (lo.trans hi)) positive lo)
  calc
    _ ≤ ∑ k ∈ keys, ∑ p ∈ paths, |raw p k / Z - q p k| := by
      apply Finset.sum_le_sum
      intro k _
      simp only [marginal, div_eq_mul_inv, Finset.sum_mul]
      rw [← Finset.sum_sub_distrib]
      exact Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ k ∈ keys, ∑ p ∈ paths, ((U - L) / L) * q p k :=
      Finset.sum_le_sum fun k hk => Finset.sum_le_sum fun p hp => each p hp k hk
    _ = _ := weighted ((U - L) / L)

theorem exactly_preserving {H K : Type} (paths : Finset H) (keys : Finset K)
    (raw : H → K → ℚ) (totals : H → ℚ)
    (tp : ∀ p ∈ paths, totals p = 1)
    (unit : ∑ k ∈ keys, ∑ p ∈ paths, raw p k / totals p = 1) :
    ∀ k ∈ keys, marginal paths raw k / (∑ j ∈ keys, marginal paths raw j) =
      marginal paths (fun p j => raw p j / totals p) k := by
  have eq k : marginal paths (fun p j => raw p j / totals p) k = marginal paths raw k :=
    Finset.sum_congr rfl fun p hp => by
      change raw p k / totals p = raw p k
      rw [tp p hp, div_one]
  have Z : ∑ k ∈ keys, marginal paths raw k = 1 := by
    change (∑ k ∈ keys, marginal paths (fun p j => raw p j / totals p) k) = 1 at unit
    simpa only [eq] using unit
  intro k _
  rw [Z, div_one]
  exact (eq k).symm

end DensityTrajectoryLaw
