import Std

namespace NoiseTrace

def scale (a : Nat → Rat) : Nat → Rat
  | 0 => 1
  | n + 1 => a n * scale a n

-- Given certified one-step bounds for the raw trace, carry them across the
-- entire accepted sequence. These bounds do not modify any returned values.
theorem repeated (trace lo hi : Nat → Rat)
    (lowerNonneg : ∀ n, 0 ≤ lo n) (upperNonneg : ∀ n, 0 ≤ hi n)
    (step : ∀ n, lo n * trace n ≤ trace (n+1) ∧ trace (n+1) ≤ hi n * trace n) :
    ∀ n, scale lo n * trace 0 ≤ trace n ∧ trace n ≤ scale hi n * trace 0 := by
  intro n
  induction n with
  | zero => simp [scale]
  | succ n ih =>
    simp only [scale,Rat.mul_assoc]
    exact ⟨Rat.le_trans (Rat.mul_le_mul_of_nonneg_left ih.1 (lowerNonneg n)) (step n).1,
      Rat.le_trans (step n).2 (Rat.mul_le_mul_of_nonneg_left ih.2 (upperNonneg n))⟩

-- A fair computational-basis branch followed by a state-dependent gain w
-- leaves the trajectory weights unchanged; global normalization does not.
theorem unequal_normalizations (w : Rat) (h : 1 < w) :
    (1:Rat)/2 < w/(w+1) := by
  have pos : (0:Rat) < w+1 := by grind
  apply (Rat.lt_div_iff pos).2
  grind

/-- info: 'NoiseTrace.unequal_normalizations' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms unequal_normalizations

/-- info: 'NoiseTrace.repeated' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms repeated
end NoiseTrace
