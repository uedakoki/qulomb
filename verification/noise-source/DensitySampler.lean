import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Rat.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace NoiseDensitySampler

/-- Projection of a finite CPU diagonal cell. The native rejection guard and
    the GPU raw bit-preserving readback are separate from this value rule. -/
theorem clamp_nonexpansive (x expected : ℚ) (nonnegative : 0 ≤ expected) :
    |max 0 x - expected| ≤ |x - expected| := by
  by_cases hx : 0 ≤ x
  · rw [max_eq_right hx]
  · have hx' : x ≤ 0 := le_of_not_ge hx
    rw [max_eq_left hx', abs_of_nonpos (sub_nonpos.mpr nonnegative),
      abs_of_nonpos (sub_nonpos.mpr (hx'.trans nonnegative))]
    linarith

theorem backend_cells {I : Type*} (bins : Finset I) (p read : I → ℚ)
    (cpu : Bool) (positive : ∀ i ∈ bins, 0 ≤ p i) :
    (∑ i ∈ bins, |(if cpu then max 0 (read i) else read i) - p i|) ≤
      ∑ i ∈ bins, |read i - p i| := by
  apply Finset.sum_le_sum
  intro i hi
  cases cpu
  · simp
  · simpa using clamp_nonexpansive (read i) (p i) (positive i hi)

theorem mass_error {I : Type*} (bins : Finset I) (p x : I → ℚ) :
    |(∑ i ∈ bins, x i) - (∑ i ∈ bins, p i)| ≤ ∑ i ∈ bins, |x i - p i| := by
  rw [← Finset.sum_sub_distrib]
  exact Finset.abs_sum_le_sum_abs _ _

/-- p is the diagonal after exact evolution with the stored coefficients.
    Its mass M need not be 1; q is that diagonal normalized. x is the accepted,
    backend-specific diagonal. t is the f64 sum used for division, not the
    separately read trace. The division residual is scaled by t, so for t > 0
    this gives a bound on the L¹ error of the returned vector y. -/
theorem normalized_l1 {I : Type*} (bins : Finset I) (p q x y : I → ℚ)
    {M t e roundSum divisionResidual : ℚ}
    (nonnegative : ∀ i ∈ bins, 0 ≤ q i)
    (normalized : ∑ i ∈ bins, q i = 1)
    (scale : ∀ i ∈ bins, p i = M * q i)
    (divisorPositive : 0 < t)
    (cells : ∑ i ∈ bins, |x i - p i| ≤ e)
    (summation : |t - ∑ i ∈ bins, x i| ≤ roundSum)
    (division : ∑ i ∈ bins, |t * y i - x i| ≤ divisionResidual) :
    t * (∑ i ∈ bins, |y i - q i|) ≤ divisionResidual + 2 * e + roundSum := by
  have idealMass : ∑ i ∈ bins, p i = M := by
    calc
      _ = ∑ i ∈ bins, M * q i := Finset.sum_congr rfl scale
      _ = _ := by rw [← Finset.mul_sum, normalized, mul_one]
  have hm := (mass_error bins p x).trans cells
  rw [idealMass] at hm
  have mass : |M - t| ≤ e + roundSum := by
    rw [abs_sub_comm M t, show t - M =
      (t - ∑ i ∈ bins, x i) + ((∑ i ∈ bins, x i) - M) by ring]
    exact (abs_add_le _ _).trans ((add_le_add summation hm).trans_eq (add_comm _ _))
  have each (i : I) (hi : i ∈ bins) :
      t * |y i - q i| ≤ |t * y i - x i| + |x i - p i| + |M - t| * q i := by
    have split : t * (y i - q i) =
        (t * y i - x i) + (x i - p i) + (M - t) * q i := by
      rw [scale i hi]
      ring
    have transported : t * |y i - q i| = |t * (y i - q i)| := by
      rw [abs_mul, abs_of_nonneg divisorPositive.le]
    rw [transported, split]
    let a := t * y i - x i
    let b := x i - p i
    let c := (M - t) * q i
    have hc : |c| = |M - t| * q i := by
      dsimp [c]
      rw [abs_mul, abs_of_nonneg (nonnegative i hi)]
    change |a + b + c| ≤ |a| + |b| + |M - t| * q i
    rw [← hc]
    exact (abs_add_le (a + b) c).trans (add_le_add (abs_add_le a b) le_rfl)
  calc
    _ ≤ ∑ i ∈ bins, (|t * y i - x i| + |x i - p i| + |M - t| * q i) := by
      rw [Finset.mul_sum]
      exact Finset.sum_le_sum each
    _ = (∑ i ∈ bins, |t * y i - x i|) + (∑ i ∈ bins, |x i - p i|) + |M - t| := by
      simp only [Finset.sum_add_distrib, ← Finset.mul_sum, normalized, mul_one]
    _ ≤ _ := by linarith

/-- If the native cell and f64 summation error bounds fit strictly inside a
    mass band, there is no normalization rejection from the mass predicate.
    Shape, finite/nonnegative cells and comparator arithmetic are separate. -/
theorem quality_band {M m t cellError sumError comparisonError measured band : ℚ}
    (cells : |m - M| ≤ cellError) (summation : |t - m| ≤ sumError)
    (comparison : |measured - (t - 1)| ≤ comparisonError)
    (fits : |M - 1| + cellError + sumError + comparisonError ≤ band) :
    |measured| ≤ band := by
  have h : |t - 1| ≤ |M - 1| + cellError + sumError := by
    rw [show t - 1 = (M - 1) + (m - M) + (t - m) by ring]
    exact (abs_add_le _ _).trans
      (add_le_add ((abs_add_le _ _).trans (add_le_add le_rfl cells)) summation)
  rw [show measured = (t - 1) + (measured - (t - 1)) by ring]
  exact (abs_add_le _ _).trans ((add_le_add h comparison).trans fits)

/-- Conversely an out-of-band exact mass cannot be hidden by normalization
    when every upstream and comparison error fits inside the measured gap. -/
theorem quality_reject {M m t cellError sumError comparisonError measured band : ℚ}
    (cells : |m - M| ≤ cellError) (summation : |t - m| ≤ sumError)
    (comparison : |measured - (t - 1)| ≤ comparisonError)
    (outside : band + cellError + sumError + comparisonError < |M - 1|) :
    band < |measured| := by
  have split : M - 1 =
      measured + (M - m) + (m - t) + ((t - 1) - measured) := by ring
  have h : |M - 1| ≤ |measured| + cellError + sumError + comparisonError := by
    rw [split]
    exact (abs_add_le _ _).trans (add_le_add
      ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans
        (add_le_add le_rfl (by rwa [abs_sub_comm]))) (by rwa [abs_sub_comm])))
      (by rwa [abs_sub_comm]))
  linarith

end NoiseDensitySampler

#check NoiseDensitySampler.backend_cells
#check NoiseDensitySampler.normalized_l1
#check NoiseDensitySampler.quality_band
#check NoiseDensitySampler.quality_reject
#print axioms NoiseDensitySampler.normalized_l1
