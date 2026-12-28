import CpuDenseRoundoff
import NativeRotationStage

namespace RotationStage

open CpuDenseRoundoff
def minF64 : ℚ := quantum .f64 (-1022)

private theorem minF64_pos : 0 < minF64 := zpow_pos (by norm_num) _

private theorem one_binade_down (k : Int) :
    quantum .f64 (k - 1) = quantum .f64 k / 2 := by
  unfold quantum
  rw [show k - 1 - (fractionBits .f64 : Int) =
    (k - (fractionBits .f64 : Int)) + (-1) by omega,
    zpow_add₀ (by norm_num : (2 : ℚ) ≠ 0)]
  norm_num
  ring

theorem exact_half_above_bottom (x : ℚ) (k : Int) (m : Nat)
    (above : -1022 < k) (high : k ≤ 1023) (width : m < 2^53)
    (rep : |x| = m * quantum .f64 k) : finite .f64 (x / 2) := by
  refine ⟨k - 1, m, ?_, ?_, width, ?_⟩
  · change -1022 ≤ k - 1; omega
  · change k - 1 ≤ 1023; omega
  · rw [div_eq_mul_inv, abs_mul, abs_of_nonneg (by norm_num : 0 ≤ (2 : ℚ)⁻¹), rep, one_binade_down]
    ring

-- At the common subnormal lattice, m even gives the exact half.
-- At a tie, an even output cell is the IEEE tie rule, not a property of libm.
def minHalfCell (m : Nat) : Nat := m / 2 + if m % 4 = 3 then 1 else 0

def TieEvenHalf (m n : Nat) : Prop :=
  2*n ≤ m+1 ∧ m ≤ 2*n+1 ∧ (m % 2 = 1 → n % 2 = 0)

theorem min_half_ties_even (m : Nat) : TieEvenHalf m (minHalfCell m) := by
  unfold minHalfCell TieEvenHalf
  split <;> omega

theorem min_half_unique (m n : Nat) (ieee : TieEvenHalf m n) :
    n = minHalfCell m := by
  have certified := min_half_ties_even m
  unfold TieEvenHalf at ieee certified
  by_cases odd : m % 2 = 1
  · have a := ieee.2.2 odd
    have b := certified.2.2 odd
    omega
  · omega

theorem three_min_units_tie : minHalfCell 3 = 2 := rfl

theorem staged_half_witness (x : ℚ) (input : finite .f64 x) :
    ∃ z, finite .f64 z ∧ |z - x / 2| ≤ minF64 / 2 := by
  obtain ⟨k, m, low, high, width, rep⟩ := input
  change -1022 ≤ k at low
  change k ≤ 1023 at high
  change m < 2^53 at width
  by_cases above : -1022 < k
  · exact ⟨x/2, exact_half_above_bottom x k m above high width rep,
      by simp; exact div_nonneg minF64_pos.le (by norm_num)⟩
  · have bottom : k = -1022 := by omega
    subst k
    let n := minHalfCell m
    have reach := min_half_ties_even m
    have nwidth : n < 2^53 := by
      unfold TieEvenHalf at reach
      omega
    let mag : ℚ := n * minF64
    let z := if 0 ≤ x then mag else -mag
    have nonnegative : 0 ≤ mag := mul_nonneg (by positivity) minF64_pos.le
    have rz : finite .f64 z := by
      refine ⟨-1022, n, by decide, by decide, nwidth, ?_⟩
      by_cases hx : 0 ≤ x
      · rw [show z = mag by simp [z, hx], abs_of_nonneg nonnegative]
        rfl
      · rw [show z = -mag by simp [z, hx], abs_neg, abs_of_nonneg nonnegative]
        rfl
    have rm : |x| = m * minF64 := rep
    have localBound : |(n : ℚ) - (m : ℚ)/2| ≤ 1/2 := by
      apply abs_le.mpr
      have l : (2 : ℚ) * n ≤ (m : ℚ) + 1 := by exact_mod_cast reach.1
      have u : (m : ℚ) ≤ 2 * (n : ℚ) + 1 := by exact_mod_cast reach.2.1
      constructor <;> linarith
    have unsigned : |(mag - |x|/2)| ≤ minF64 / 2 := by
      have scaled := mul_le_mul_of_nonneg_right localBound minF64_pos.le
      rw [rm, show mag - (m : ℚ)*minF64/2 =
        ((n : ℚ) - (m : ℚ)/2) * minF64 by unfold mag; ring]
      rw [abs_mul, abs_of_nonneg minF64_pos.le]
      linarith
    refine ⟨z, rz, ?_⟩
    by_cases hx : 0 ≤ x
    · simpa [z, hx, abs_of_nonneg hx] using unsigned
    · have hx' : x ≤ 0 := le_of_not_ge hx
      have eq : z - x/2 = -(mag - |x|/2) := by
        simp [z, hx, abs_of_nonpos hx']; ring
      rwa [eq, abs_neg]

-- Overflow is not needed for the half stage: the input is already finite.
theorem half_in_range (x : ℚ) (input : finite .f64 x) : |x / 2| ≤ radius .f64 1023 := by
  obtain ⟨k, m, _, hk, hm, rep⟩ := input
  change k ≤ 1023 at hk
  change m < 2^53 at hm
  have qu : quantum .f64 k ≤ quantum .f64 1023 := by
    apply zpow_le_zpow_right₀ (by norm_num)
    omega
  have pos : 0 ≤ quantum .f64 k := (zpow_pos (by norm_num) _).le
  have limit : (m : ℚ) ≤ (2 : ℚ)^53 := by exact_mod_cast hm.le
  have scaled := mul_le_mul limit qu pos (by positivity : 0 ≤ (2 : ℚ)^53)
  rw [div_eq_mul_inv, abs_mul, abs_of_nonneg (by norm_num : 0 ≤ (2 : ℚ)⁻¹), rep]
  unfold radius
  norm_num [fractionBits] at scaled ⊢
  linarith

theorem staged_half_error (r : ℚ → Option ℚ) (ieee : Nearest .f64 r (radius .f64 1023))
    (x : ℚ) (input : finite .f64 x) :
    ∃ y, r (x/2) = some y ∧ |y-x/2| ≤ minF64/2 := by
  obtain ⟨z, hz, hdist⟩ := staged_half_witness x input
  obtain ⟨y, hy, _, nearest⟩ := ieee (x/2) (half_in_range x input)
  exact ⟨y, hy, (nearest z hz).trans hdist⟩

open NativeRotationStage in
theorem half_source (axis : Axis) (r : ℚ → Option ℚ) (input : ℚ) :
    half axis r input = r (input/2) := by
  cases axis <;> change r _ = r _ <;> congr 1 <;> ring

open NativeRotationStage in
theorem certified_source_half (axis : Axis) (r : ℚ → Option ℚ)
    (ieee : Nearest .f64 r (radius .f64 1023)) (x : ℚ) (entry : finite .f64 x) :
    ∃ h, half axis r x = some h ∧ |h-x/2| ≤ minF64/2 := by
  rw [half_source]
  exact staged_half_error r ieee x entry

open NativeRotationStage in
theorem source_half_exact_above_bottom (axis : Axis) (r : ℚ → Option ℚ)
    (ieee : Nearest .f64 r (radius .f64 1023)) (x : ℚ) (k : Int) (m : Nat)
    (above : -1022 < k) (high : k ≤ 1023) (width : m < 2^53)
    (rep : |x| = m * quantum .f64 k) : half axis r x = some (x/2) := by
  have format : finite .f64 x := ⟨k,m,by change -1022 ≤ k; omega,high,width,rep⟩
  obtain ⟨y, hy, _, nearest⟩ := ieee (x/2) (half_in_range x format)
  have exactRep := exact_half_above_bottom x k m above high width rep
  have zero : |y - x/2| ≤ 0 := by simpa using nearest (x/2) exactRep
  obtain ⟨lo, hi⟩ := abs_le.mp zero
  have same : y = x/2 := by linarith
  simpa [half_source, same] using hy

open NativeRotationStage in
/-- For a nonnegative bottom-binade input, link the source operation to the
    selected integer cell. The primitive supplies its finite decoded cell and
    the IEEE tie rule; the nearest-error theorem supplies the neighbor test. -/
theorem bottom_source_selects_even (axis : Axis) (r : ℚ → Option ℚ)
    (ieee : Nearest .f64 r (radius .f64 1023)) (m n : Nat) (width : m < 2^53)
    (decoded : half axis r ((m : ℚ) * minF64) = some ((n : ℚ) * minF64))
    (tieEven : m % 2 = 1 → n % 2 = 0) :
    n = minHalfCell m := by
  have source : finite .f64 ((m : ℚ) * minF64) := by
    refine ⟨-1022,m,by decide,by decide,width,?_⟩
    exact abs_of_nonneg (mul_nonneg (by positivity) minF64_pos.le)
  obtain ⟨y, hy, error⟩ := certified_source_half axis r ieee _ source
  rw [decoded] at hy
  cases hy
  have norm : |((n : ℚ) * minF64 - (m : ℚ)*minF64/2)| =
      |((n : ℚ) - (m : ℚ)/2)| * minF64 := by
    rw [show (n : ℚ)*minF64 - (m : ℚ)*minF64/2 =
      ((n : ℚ) - (m : ℚ)/2) * minF64 by ring, abs_mul, abs_of_nonneg minF64_pos.le]
  rw [norm] at error
  have nearCell : |((n : ℚ) - (m : ℚ)/2)| ≤ 1/2 := by
    apply (mul_le_mul_iff_right₀ minF64_pos).mp
    linarith
  obtain ⟨lo,hi⟩ := abs_le.mp nearCell
  have a : (2 : ℚ)*n ≤ (m : ℚ)+1 := by linarith
  have b : (m : ℚ) ≤ (2 : ℚ)*n+1 := by linarith
  exact min_half_unique m n ⟨by exact_mod_cast a, by exact_mod_cast b, tieEven⟩

-- Independent axis conventions exp(-i θ P / 2). Rz keeps the two evaluations
-- distinct; we never use odd/even identities as if a platform libm proved them.
open NativeRotationStage in
def axisSpec (axis : Axis) (trig : ℚ → ℚ × ℚ) (h : ℚ) :
    List ℚ × List ℚ :=
  let (s,c) := trig h
  match axis with
  | .rx => ([c,0,0,c], [0,-s,-s,0])
  | .ry => ([c,-s,s,c], [0,0,0,0])
  | .rz => ([(trig (-h)).2,0,0,c], [(trig (-h)).1,0,0,s])

open NativeRotationStage in
theorem coefficient_source (axis : Axis) (trig : ℚ → ℚ × ℚ) (h : ℚ) :
    source64 axis trig h = axisSpec axis trig h := by
  cases axis <;> rfl

open NativeRotationStage in
theorem staged_coefficients (axis : Axis) (r : ℚ → Option ℚ)
    (ieee : Nearest .f64 r (radius .f64 1023)) (trig : ℚ → ℚ × ℚ)
    (x : ℚ) (entry : finite .f64 x) :
    ∃ h, |h-x/2| ≤ minF64/2 ∧
      (half axis r x).map (source64 axis trig) = some (axisSpec axis trig h) := by
  obtain ⟨h, rounded, budget⟩ := certified_source_half axis r ieee x entry
  exact ⟨h, budget, by rw [rounded]; simp [coefficient_source]⟩

open NativeRotationStage in
theorem narrowing_keeps_planes (cast : ℚ → ℚ) (planes : List ℚ × List ℚ) :
    source32 cast planes = (planes.1.map cast, planes.2.map cast) := rfl

-- The f32 primitive is a separate condition at the value returned by libm.
-- Its fixed radius B=1 is an explicit premise, not inferred from its API.
theorem certified_coefficient_cast (r : ℚ → Option ℚ)
    (ieee : Nearest .f32 r (radius .f32 0)) (raw : ℚ) (fits : |raw| ≤ 1) :
    ∃ rounded, r raw = some rounded ∧ |rounded - raw| ≤ (2 : ℚ)^(-24 : Int) := by
  have hfit : |raw| ≤ radius .f32 0 := by rwa [radius_power, zpow_zero]
  have answer := finite_nearest_envelope .f32 0 (by decide) (by decide) r ieee raw hfit
  norm_num [quantum, fractionBits] at answer ⊢
  exact answer

-- A supplied reference may account separately for moving from the exact to
-- the staged angle. The theorem supplies no libm accuracy/argument reduction.
theorem coefficient_budget (stored evaluated atStaged atIdeal η ε shift : ℚ)
    (narrowing : |stored - evaluated| ≤ η)
    (library : |evaluated - atStaged| ≤ ε)
    (argument : |atStaged - atIdeal| ≤ shift) :
    |stored - atIdeal| ≤ η + ε + shift := by
  rw [show stored - atIdeal = (stored-evaluated)+(evaluated-atStaged)+(atStaged-atIdeal) by ring]
  exact (abs_add_le _ _).trans
    (add_le_add ((abs_add_le _ _).trans (add_le_add narrowing library)) argument)

#print axioms exact_half_above_bottom
#print axioms min_half_ties_even
#print axioms min_half_unique
#print axioms three_min_units_tie
#print axioms certified_source_half
#print axioms source_half_exact_above_bottom
#print axioms bottom_source_selects_even
#print axioms coefficient_source
#print axioms staged_coefficients
#print axioms narrowing_keeps_planes
#print axioms certified_coefficient_cast
#print axioms coefficient_budget

end RotationStage
