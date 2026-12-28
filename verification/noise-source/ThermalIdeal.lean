import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace ThermalIdeal

variable {K : Type} [Field K]

-- Exact shape, before any floating representation. If a = exp(-t/T1)
-- and c = exp(-t/T2), then c² <= a follows mathematically from T2 <= 2*T1
-- for nonnegative gate time. The transcendental evaluation itself is not covered.
def ground (p e : K) := 1-e*p
def excited (p e : K) := 1-(1-e)*p

section Ordered
variable [LinearOrder K] [IsStrictOrderedRing K]

theorem block_determinant (p e c : K)
    (ep : 0 ≤ e) (ee : e ≤ 1) (decay : c^2 ≤ 1-p) :
    0 ≤ ground p e * excited p e - c^2 := by
  have pos := mul_nonneg (mul_nonneg ep (sub_nonneg.mpr ee)) (sq_nonneg p)
  have form : ground p e * excited p e = 1-p+e*(1-e)*p^2 := by
    unfold ground excited; ring
  rw [form]
  linarith

-- The real Choi quadratic; its complex form is the sum of this expression for
-- the real and imaginary parts. No NumPy eigensolver property is assumed.
def choiQuadratic (p e c x u v y : K) :=
  ground p e*x^2 + 2*c*x*y + excited p e*y^2 + (e*p)*u^2 + ((1-e)*p)*v^2

theorem choi_nonnegative (p e c x u v y : K) (hp : 0 ≤ p) (pp : p ≤ 1)
    (he : 0 ≤ e) (ee : e ≤ 1) (decay : c^2 ≤ 1-p) :
    0 ≤ choiQuadratic p e c x u v y := by
  have a : 0 ≤ ground p e := by
    unfold ground
    have h := mul_le_mul_of_nonneg_right ee hp
    linarith
  have d : 0 ≤ excited p e := by
    unfold excited
    have h := mul_le_mul_of_nonneg_right (show 1-e ≤ 1 by linarith) hp
    linarith
  have det := block_determinant p e c he ee decay
  have blocks : 0 ≤ ground p e*x^2 + 2*c*x*y + excited p e*y^2 := by
    rcases lt_or_eq_of_le a with ap | az
    · have form : ground p e * (ground p e*x^2+2*c*x*y+excited p e*y^2) =
          (ground p e*x+c*y)^2 + (ground p e*excited p e-c^2)*y^2 := by ring
      apply nonneg_of_mul_nonneg_right ?_ ap
      rw [form]
      exact add_nonneg (sq_nonneg _) (mul_nonneg det (sq_nonneg _))
    · rw [← az,zero_mul,zero_sub] at det
      have cz : c = 0 := by nlinarith [sq_nonneg c]
      rw [← az,cz]
      simpa using mul_nonneg d (sq_nonneg y)
  unfold choiQuadratic
  exact add_nonneg (add_nonneg blocks (mul_nonneg (mul_nonneg he hp) (sq_nonneg u)))
    (mul_nonneg (mul_nonneg (sub_nonneg.mpr ee) hp) (sq_nonneg v))

end Ordered

-- Contract Choi indices as (input, output), which is the orientation checked
-- against the live upstream source and its transpose of the reshaped columns.
def populations (p e d0 d1 : K) : K × K :=
  (ground p e*d0+(1-e)*p*d1, e*p*d0+excited p e*d1)

theorem partial_trace_identity (p e d0 d1 : K) :
    (populations p e d0 d1).1 + (populations p e d0 d1).2 = d0 + d1 := by
  unfold populations ground excited
  ring

theorem population_recurrence (p e d0 d1 : K) :
    (populations p e d0 d1).2 = (1-p)*d1+e*p*(d0+d1) := by
  unfold populations excited
  ring

theorem repeated_trace (p e : K) (d : K × K) (n : Nat) :
    ((List.range n).foldl (fun d _ => populations p e d.1 d.2) d).1 +
    ((List.range n).foldl (fun d _ => populations p e d.1 d.2) d).2 = d.1+d.2 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ, List.foldl_append]
    simp only [List.foldl_cons,List.foldl_nil]
    rw [partial_trace_identity]
    exact ih

#print axioms choi_nonnegative
#print axioms repeated_trace
end ThermalIdeal
